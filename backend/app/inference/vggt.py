from collections.abc import Sequence
from datetime import datetime, timezone
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from app.inference.base import ModelUnavailableError
from app.inference.memory import (
    is_cuda_oom,
    move_to_device,
    offload_to_cpu,
    resolve_device,
)
from app.reconstruction.base import VideoReconstructor
from app.reconstruction.conventions import (
    map_model_intrinsics,
    unproject_depth_to_world,
    w2c_to_c2w,
)
from app.reconstruction.models import (
    KeyframeReconstructionData,
    PreprocessTransform,
    ReconstructionError,
    ReconstructionFramePose,
    VideoReconstructionMetadata,
    VideoReconstructionResult,
)
from app.reconstruction.submap_ba import (
    SubmapResult,
    merge_aligned_submaps,
    plan_overlapping_submaps,
)


def normalize_confidence_map(raw_conf: np.ndarray) -> np.ndarray:
    """Normalize backend confidence maps into [0, 1] without collapsing compressed VGGT logits."""
    arr = np.asarray(raw_conf, dtype=np.float32)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    if arr.size == 0:
        return arr
    if float(np.max(arr)) > 1.0:
        shifted = np.maximum(arr - 1.0, 0.0)
        # Normal expp1 range (e.g. [1, 2, 5]) keeps exact (arr - 1) / arr mapping.
        p95 = float(np.quantile(shifted, 0.95)) if shifted.size > 16 else float(np.max(shifted))
        if p95 >= 0.25 or shifted.size <= 16:
            denom = np.maximum(arr, 1.0)
            return np.clip(shifted / denom, 0.0, 1.0).astype(np.float32)
        # Compressed expp1 range (e.g. 1.0..1.15 on indoor walls): scale log1p(arr - 1) smoothly
        # relative to p95 so sky/edge low-confidence outliers stay low without wiping valid geometry.
        log_pos = np.log1p(shifted)
        ref = max(float(np.quantile(log_pos, 0.95)), 1e-6)
        return np.clip(log_pos / (ref * 1.15), 0.0, 0.98).astype(np.float32)
    max_val = float(np.max(arr))
    if 0.0 < max_val < 0.25 and arr.size > 16:
        ref = max(float(np.quantile(np.maximum(arr, 0.0), 0.95)), 1e-6)
        return np.clip(np.maximum(arr, 0.0) / (ref * 1.15), 0.0, 0.98).astype(np.float32)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def _compute_aspect_preserving_hw(src_w: int, src_h: int, target_size: int) -> tuple[int, int]:
    """Compute patch-aligned (multiple of 14) output dimensions preserving source aspect ratio."""
    if src_w >= src_h:
        model_w = target_size
        scaled_h = src_h * (float(target_size) / float(src_w))
        model_h = max(14, min(target_size, int(round(scaled_h / 14.0)) * 14))
    else:
        model_h = target_size
        scaled_w = src_w * (float(target_size) / float(src_h))
        model_w = max(14, min(target_size, int(round(scaled_w / 14.0)) * 14))
    return model_w, model_h


def preprocess_rgb_frames_for_vggt(
    frames_rgb: Sequence[np.ndarray],
    target_size: int = 518,
) -> tuple[torch.Tensor, list[PreprocessTransform]]:
    """Resize RGB frames to patch-aligned aspect-preserving tensors [S, 3, H_p, W_p] in [0, 1]."""
    if not frames_rgb:
        raise ReconstructionError("At least one keyframe is required for VGGT reconstruction.")
    if target_size <= 0 or target_size % 14 != 0:
        raise ReconstructionError("VGGT process_size must be a positive multiple of 14.")

    resized_dims: list[tuple[int, int, int, int]] = []
    max_w = 0
    max_h = 0
    for rgb in frames_rgb:
        src_h, src_w = rgb.shape[:2]
        if src_w <= 0 or src_h <= 0:
            raise ReconstructionError("Invalid empty keyframe image.")
        model_w, model_h = _compute_aspect_preserving_hw(src_w, src_h, target_size)
        resized_dims.append((src_w, src_h, model_w, model_h))
        max_w = max(max_w, model_w)
        max_h = max(max_h, model_h)

    tensors: list[torch.Tensor] = []
    transforms: list[PreprocessTransform] = []

    for rgb, (src_w, src_h, model_w, model_h) in zip(frames_rgb, resized_dims):
        pil_img = Image.fromarray(rgb, mode="RGB")
        resized = pil_img.resize((model_w, model_h), Image.Resampling.BICUBIC)

        if model_w != max_w or model_h != max_h:
            # Pad heterogeneous aspect ratios symmetrically with black so tensor batching holds.
            canvas = Image.new("RGB", (max_w, max_h), (0, 0, 0))
            offset_x = (max_w - model_w) // 2
            offset_y = (max_h - model_h) // 2
            canvas.paste(resized, (offset_x, offset_y))
            batch_pil = canvas
        else:
            offset_x = 0
            offset_y = 0
            batch_pil = resized

        arr = np.asarray(batch_pil, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        tensors.append(tensor)

        transforms.append(
            PreprocessTransform(
                source_width=src_w,
                source_height=src_h,
                model_width=max_w,
                model_height=max_h,
                crop_x1=float(offset_x),
                crop_y1=float(offset_y),
                crop_x2=float(offset_x + model_w),
                crop_y2=float(offset_y + model_h),
            )
        )

    return torch.stack(tensors, dim=0), transforms


class VGGTReconstructor(VideoReconstructor):
    backend_name = "vggt"

    def __init__(
        self,
        *,
        backend_name: str = "vggt",
        model_id: str = "facebook/VGGT-1B-Commercial",
        repo_dir: Path | None = None,
        device: str = "auto",
        process_size: int = 518,
        max_keyframes: int = 0,
        submap_size: int = 10,
        submap_overlap: int = 3,
        enable_bundle_adjustment: bool = True,
        lazy_load: bool = True,
    ) -> None:
        self.backend_name = backend_name
        self.model_id = model_id
        self.repo_dir = repo_dir
        self.device_pref = device
        self.process_size = process_size
        self.max_keyframes = 0 if int(max_keyframes) <= 0 else max(2, int(max_keyframes))
        self.submap_size = max(2, int(submap_size))
        self.submap_overlap = max(1, min(self.submap_size - 1, int(submap_overlap)))
        self.enable_bundle_adjustment = bool(enable_bundle_adjustment)
        self._model: torch.nn.Module | None = None
        self._active_device = torch.device("cpu")
        if not lazy_load:
            self._ensure_loaded()

    def _import_vggt(self):
        try:
            from vggt.models.vggt import VGGT
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri

            return VGGT, pose_encoding_to_extri_intri
        except ImportError as exc:
            if self.repo_dir is not None and (self.repo_dir / "vggt" / "models" / "vggt.py").is_file():
                repo_str = str(self.repo_dir)
                if repo_str not in sys.path:
                    sys.path.insert(0, repo_str)
                try:
                    from vggt.models.vggt import VGGT
                    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

                    return VGGT, pose_encoding_to_extri_intri
                except ImportError as inner_exc:
                    raise ModelUnavailableError(
                        f"Failed to import VGGT from {self.repo_dir}: {inner_exc}"
                    ) from inner_exc
            raise ModelUnavailableError(
                "VGGT is not installed. Install with: pip install --no-deps "
                "git+https://github.com/facebookresearch/vggt.git and pip install -e '.[vggt]'."
            ) from exc

    def is_available(self) -> tuple[bool, str | None]:
        try:
            self._import_vggt()
        except ModelUnavailableError as exc:
            return False, str(exc)
        return True, None

    def unavailable_reason(self) -> str | None:
        ok, reason = self.is_available()
        return None if ok else reason

    def _target_device(self) -> torch.device:
        return resolve_device(self.device_pref)

    def _ensure_loaded(self) -> torch.nn.Module:
        if self._model is not None:
            return self._model
        VGGT, _ = self._import_vggt()
        try:
            model = VGGT.from_pretrained(self.model_id)
        except Exception as exc:
            msg = str(exc)
            lower = msg.lower()
            if any(tok in lower for tok in ("401", "403", "gated", "authorized", "token", "access to model")):
                raise ModelUnavailableError(
                    f"VGGT weights ({self.model_id}) require Hugging Face authentication and license "
                    f"acceptance. Run `huggingface-cli login` after accepting terms on "
                    f"https://huggingface.co/{self.model_id}, or switch to the non-commercial "
                    f"`vggt-nc` (`facebook/VGGT-1B`) backend which downloads without login. "
                    f"Original error: {msg}"
                ) from exc
            raise ModelUnavailableError(
                f"Failed to load VGGT weights ({self.model_id}): {msg}"
            ) from exc
        model.eval()
        self._model = model
        self._active_device = torch.device("cpu")
        return model

    def activate_device(self) -> None:
        if self._model is None:
            self._ensure_loaded()
        target = self._target_device()
        self._active_device = move_to_device(self._model, self._active_device, target)

    def offload_to_cpu(self) -> None:
        self._active_device = offload_to_cpu(self._model, self._active_device)

    def _run_single_window(
        self,
        frames: Sequence[tuple[int, float, np.ndarray]],
        *,
        submap_index: int = 0,
    ) -> SubmapResult:
        _, pose_encoding_to_extri_intri = self._import_vggt()
        model = self._ensure_loaded()
        self.activate_device()

        rgb_list = [rgb for _, _, rgb in frames]
        batch_images, transforms = preprocess_rgb_frames_for_vggt(
            rgb_list,
            target_size=self.process_size,
        )

        batch_h = int(batch_images.shape[-2])
        batch_w = int(batch_images.shape[-1])
        device = self._active_device
        images_dev = batch_images.unsqueeze(0).to(device=device, dtype=torch.float32)

        try:
            with torch.inference_mode():
                if device.type == "cuda":
                    major, _ = torch.cuda.get_device_capability(device)
                    amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        predictions = model(images_dev)
                else:
                    predictions = model(images_dev)

            pose_enc = predictions["pose_enc"]
            extrinsics_t, intrinsics_t = pose_encoding_to_extri_intri(
                pose_enc,
                (batch_h, batch_w),
            )
            extri_np = extrinsics_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
            intri_np = intrinsics_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
            depth_np = (
                predictions["depth"].squeeze(0).squeeze(-1).detach().cpu().numpy().astype(np.float32)
            )
            raw_conf = predictions.get("depth_conf")
            if raw_conf is None:
                raw_conf = predictions.get("world_points_conf")
            if raw_conf is None:
                conf_np = np.ones_like(depth_np, dtype=np.float32)
            else:
                conf_np = raw_conf.squeeze(0).detach().cpu().numpy().astype(np.float32)
        except Exception as exc:
            if is_cuda_oom(exc):
                self.offload_to_cpu()
                raise ReconstructionError(
                    "GPU ran out of memory during VGGT reconstruction. Reduce submap size or process size."
                ) from exc
            raise ReconstructionError(f"VGGT inference failed: {exc}") from exc
        finally:
            del images_dev
            if device.type == "cuda":
                torch.cuda.empty_cache()

        keyframes_data: list[KeyframeReconstructionData] = []
        keyframe_poses: list[ReconstructionFramePose] = []

        for i, (frame_idx, ts_sec, src_rgb) in enumerate(frames):
            tf = transforms[i]
            x1 = max(0, min(batch_w - 1, int(round(tf.crop_x1))))
            y1 = max(0, min(batch_h - 1, int(round(tf.crop_y1))))
            x2 = max(x1 + 1, min(batch_w, int(round(tf.crop_x2))))
            y2 = max(y1 + 1, min(batch_h, int(round(tf.crop_y2))))

            depth_crop = np.ascontiguousarray(depth_np[i, y1:y2, x1:x2], dtype=np.float32)
            conf_crop = normalize_confidence_map(conf_np[i, y1:y2, x1:x2])

            crop_h, crop_w = depth_crop.shape
            rgb_crop = cv2.resize(
                src_rgb,
                (crop_w, crop_h),
                interpolation=cv2.INTER_AREA,
            )

            frame_intrinsics = map_model_intrinsics(
                intri_np[i],
                float(x1),
                float(y1),
                float(x2),
                float(y2),
            )
            c2w = w2c_to_c2w(extri_np[i])
            w2c = np.eye(4, dtype=np.float32)
            w2c[:3, :4] = extri_np[i]

            points_world = unproject_depth_to_world(depth_crop, frame_intrinsics, c2w)

            keyframes_data.append(
                KeyframeReconstructionData(
                    frame_index=frame_idx,
                    timestamp_sec=ts_sec,
                    depth=depth_crop,
                    confidence=conf_crop,
                    points_world=points_world,
                    rgb=np.ascontiguousarray(rgb_crop, dtype=np.uint8),
                    intrinsics=frame_intrinsics,
                    camera_to_world=c2w,
                    preprocess=tf,
                )
            )
            keyframe_poses.append(
                ReconstructionFramePose(
                    frame_index=frame_idx,
                    timestamp_sec=ts_sec,
                    is_keyframe=True,
                    provenance="measured",
                    camera_to_world=c2w,
                    world_to_camera=w2c,
                    intrinsics=frame_intrinsics,
                    confidence=float(np.mean(conf_crop)) if conf_crop.size > 0 else 1.0,
                )
            )

        return SubmapResult(
            submap_index=submap_index,
            keyframes=tuple(keyframes_data),
            poses=tuple(keyframe_poses),
        )

    def reconstruct_keyframes(
        self,
        video_id: str,
        frames: Sequence[tuple[int, float, np.ndarray]],
        *,
        reconstruction_id: str,
    ) -> VideoReconstructionResult:
        if not frames:
            raise ReconstructionError("No keyframes supplied for VGGT reconstruction.")
        if self.max_keyframes > 0 and len(frames) > self.max_keyframes:
            raise ReconstructionError(
                f"VGGT keyframe limit exceeded: got {len(frames)} keyframes, "
                f"max allowed is {self.max_keyframes}."
            )

        windows = plan_overlapping_submaps(
            len(frames),
            window_size=self.submap_size,
            overlap=self.submap_overlap,
        )
        submap_results = [
            self._run_single_window(
                [frames[pos] for pos in win.frame_positions],
                submap_index=win.submap_index,
            )
            for win in windows
        ]

        if len(submap_results) == 1:
            single = submap_results[0]
            final_keyframes = single.keyframes
            final_poses = single.poses
            loop_edge_count = 0
            ba_applied = False
        else:
            merged = merge_aligned_submaps(
                submap_results,
                enable_bundle_adjustment=self.enable_bundle_adjustment,
            )
            final_keyframes = merged.keyframes
            final_poses = merged.poses
            loop_edge_count = merged.loop_edge_count
            ba_applied = merged.ba_applied

        map_h, map_w = final_keyframes[0].depth.shape
        metadata = VideoReconstructionMetadata(
            reconstruction_id=reconstruction_id,
            video_id=video_id,
            backend=self.backend_name,
            model_id=self.model_id,
            created_at_iso=datetime.now(timezone.utc).isoformat(),
            camera_convention="opencv",
            depth_convention="camera_z",
            scale_unit="arbitrary",
            point_count=0,
            map_width=map_w,
            map_height=map_h,
            keyframe_indices=tuple(k.frame_index for k in final_keyframes),
            poses=final_poses,
            submap_count=len(windows),
            loop_edge_count=loop_edge_count,
            ba_applied=ba_applied,
        )
        return VideoReconstructionResult(
            metadata=metadata,
            keyframes=final_keyframes,
        )
