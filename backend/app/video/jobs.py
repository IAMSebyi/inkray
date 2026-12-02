from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import threading
import uuid

import cv2
import numpy as np

from app.cache.geometry_cache import InferenceParams
from app.cache.storage import is_valid_cache_id
from app.geometry.normal_refinement import refine_depth_with_normals
from app.geometry.normals import NormalMap
from app.geometry.result import GeometryResult
from app.geometry.smoothing import smooth_geometry
from app.geometry.transforms import compute_inference_size
from app.inference.base import InferenceModel, ModelUnavailableError
from app.inference.memory import prepare_model_for_inference
from app.reconstruction.alignment import DepthAlignmentError, align_geometry_to_reference
from app.reconstruction.base import VideoReconstructor
from app.reconstruction.cache import (
    ReconstructionCache,
    build_fusion_cache_key,
    build_occlusion_cache_key,
    build_reconstruction_cache_key,
)
from app.reconstruction.depth_fusion import (
    AlignedViewInput,
    DepthFusionConfig,
    fuse_aligned_depth_maps,
)
from app.reconstruction.dynamic_occlusion import (
    DynamicOcclusionConfig,
    run_dynamic_occlusion_pass,
)
from app.reconstruction.models import (
    PoseMode,
    ReconstructionError,
    ReconstructionFramePose,
    VideoReconstructionResult,
)
from app.reconstruction.pointcloud_projection import project_pointcloud_to_depth_confidence
from app.reconstruction.service import _load_reference_depth
from app.reconstruction.trajectory import (
    interpolate_camera_trajectory,
    refine_intermediate_poses_with_tracking,
)
from app.video.decoder import PyAVVideoDecoder
from app.video.keyframe_selector import AdaptiveKeyframeSelector
from app.video.models import (
    KeyframeSelectionConfig,
    VideoDecodeError,
    VideoValidationError,
)
from app.video.storage import VideoStore


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ReconstructionJobRunner:
    def __init__(
        self,
        *,
        video_store: VideoStore,
        recon_cache: ReconstructionCache,
        decoder: PyAVVideoDecoder,
        selector: AdaptiveKeyframeSelector,
        reconstructors: dict[str, VideoReconstructor],
        inference_lock: threading.Lock,
        get_models: Callable[[], tuple[object, ...]],
        offload_inactive: bool,
        process_size: int = 518,
        get_geometry_models: Callable[[], dict[str, tuple[InferenceModel[object, GeometryResult], InferenceParams]]] | None = None,
        get_normal_models: Callable[[], dict[str, InferenceModel[object, NormalMap]]] | None = None,
        get_default_geometry_model: Callable[[], str] | None = None,
        get_default_normal_model: Callable[[], str] | None = None,
    ) -> None:
        self.video_store = video_store
        self.recon_cache = recon_cache
        self.decoder = decoder
        self.selector = selector
        self.reconstructors = reconstructors
        self.inference_lock = inference_lock
        self.get_models = get_models
        self.offload_inactive = offload_inactive
        self.process_size = process_size
        self.get_geometry_models = get_geometry_models
        self.get_normal_models = get_normal_models
        self.get_default_geometry_model = get_default_geometry_model
        self.get_default_normal_model = get_default_normal_model
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inkray-recon")
        self._state_lock = threading.Lock()
        self._jobs: dict[str, dict[str, object]] = {}
        self._active_by_signature: dict[str, str] = {}

    def _update_job(self, job_id: str, **updates: object) -> dict[str, object]:
        with self._state_lock:
            current = dict(self._jobs.get(job_id) or {})
            current.update(updates)
            current["updated_at_iso"] = _utc_now()
            self._jobs[job_id] = current
            snapshot = dict(current)
        self.recon_cache.save_job_status(job_id, snapshot)
        return snapshot

    def get_job(self, job_id: str) -> dict[str, object] | None:
        if not is_valid_cache_id(job_id):
            return None
        with self._state_lock:
            mem = self._jobs.get(job_id)
            if mem is not None:
                return dict(mem)
        return self.recon_cache.load_job_status(job_id)

    def submit(
        self,
        video_id: str,
        *,
        backend: str = "vggt",
        target_keyframes: int = 8,
        keyframe_indices: Sequence[int] | None = None,
        refine_poses: bool = True,
        pose_mode: PoseMode = "pnp_refined",
    ) -> dict[str, object]:
        video_meta = self.video_store.get_metadata(video_id)
        source_path = self.video_store.get_source_path(video_id)
        if video_meta is None or source_path is None:
            raise VideoValidationError("Video not found.")

        reconstructor = self.reconstructors.get(backend)
        if reconstructor is None:
            raise VideoValidationError(f"Unknown reconstruction backend {backend!r}.")

        ok, reason = reconstructor.is_available()
        if not ok:
            raise ModelUnavailableError(reason or f"Backend {backend!r} is unavailable.")

        effective_pose_mode: PoseMode = "slerp" if pose_mode == "slerp" or not refine_poses else "pnp_refined"

        validated_indices: tuple[int, ...] | None = None
        if keyframe_indices is not None:
            unique_sorted = tuple(sorted({int(i) for i in keyframe_indices}))
            if not unique_sorted:
                raise VideoValidationError("At least one keyframe index is required.")
            for idx in unique_sorted:
                if idx < 0 or idx >= video_meta.frame_count:
                    raise VideoValidationError(
                        f"Keyframe index {idx} out of range [0, {video_meta.frame_count - 1}]."
                    )
            validated_indices = unique_sorted

        sig = hashlib.sha256(
            json.dumps(
                {
                    "video_id": video_id,
                    "backend": backend,
                    "target_keyframes": target_keyframes,
                    "keyframe_indices": validated_indices,
                    "pose_mode": effective_pose_mode,
                    "process_size": self.process_size,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

        with self._state_lock:
            existing_id = self._active_by_signature.get(sig)
            if existing_id is not None:
                existing = self._jobs.get(existing_id)
                if existing is not None and existing.get("status") in ("queued", "running"):
                    return dict(existing)

            job_id = uuid.uuid4().hex
            now = _utc_now()
            initial: dict[str, object] = {
                "job_id": job_id,
                "video_id": video_id,
                "backend": backend,
                "status": "queued",
                "progress": 0.0,
                "stage": "queued",
                "error": None,
                "reconstruction_id": None,
                "fusion_id": None,
                "created_at_iso": now,
                "updated_at_iso": now,
            }
            self._jobs[job_id] = initial
            self._active_by_signature[sig] = job_id

        self.recon_cache.save_job_status(job_id, initial)
        self._executor.submit(
            self._execute_job,
            job_id,
            sig,
            video_id,
            backend,
            target_keyframes,
            validated_indices,
            effective_pose_mode,
        )
        return dict(initial)

    def _execute_job(
        self,
        job_id: str,
        sig: str,
        video_id: str,
        backend: str,
        target_keyframes: int,
        explicit_keyframes: tuple[int, ...] | None,
        pose_mode: PoseMode,
    ) -> None:
        try:
            video_meta = self.video_store.get_metadata(video_id)
            source_path = self.video_store.get_source_path(video_id)
            reconstructor = self.reconstructors.get(backend)
            if video_meta is None or source_path is None or reconstructor is None:
                raise ReconstructionError("Missing video or reconstructor during job execution.")

            self._update_job(
                job_id,
                status="running",
                stage="selecting_keyframes",
                progress=0.1,
            )

            if explicit_keyframes is not None:
                kf_indices = explicit_keyframes
            else:
                raw_cap = int(getattr(reconstructor, "max_keyframes", 0) or 0)
                max_kf = (
                    video_meta.frame_count
                    if raw_cap <= 0
                    else min(max(2, raw_cap), video_meta.frame_count)
                )
                min_kf = 1 if video_meta.frame_count == 1 else 2
                sel_cfg = KeyframeSelectionConfig(
                    target_count=max(min_kf, min(target_keyframes, max_kf)),
                    min_count=min_kf,
                    max_count=max(min_kf, max_kf),
                )
                sel = self.selector.select(source_path, video_meta, self.decoder, sel_cfg)
                kf_indices = tuple(item.frame_index for item in sel.selected)
                if not kf_indices:
                    raise ReconstructionError("Keyframe selector produced zero keyframes.")

            recon_id = build_reconstruction_cache_key(
                video_id=video_id,
                backend=backend,
                model_id=reconstructor.model_id,
                keyframe_indices=kf_indices,
                process_size=getattr(reconstructor, "process_size", self.process_size),
                pose_mode=pose_mode,
                submap_size=getattr(reconstructor, "submap_size", 10),
                submap_overlap=getattr(reconstructor, "submap_overlap", 3),
            )
            cached = self.recon_cache.get_metadata(recon_id)
            if cached is not None:
                self._update_job(
                    job_id,
                    status="completed",
                    stage="completed",
                    progress=1.0,
                    reconstruction_id=cached.reconstruction_id,
                    error=None,
                )
                return

            self._update_job(
                job_id,
                stage="decoding_keyframes",
                progress=0.22,
            )
            needed = set(kf_indices)
            decoded_map: dict[int, tuple[float, object]] = {}
            for idx, rgb in self.decoder.iter_decoded_frames(
                source_path,
                video_meta,
                target_size=(video_meta.processing_width, video_meta.processing_height),
                indices=needed,
            ):
                decoded_map[idx] = (video_meta.frames[idx].timestamp_sec, rgb)

            frame_inputs = [
                (idx, decoded_map[idx][0], decoded_map[idx][1])  # type: ignore[misc]
                for idx in kf_indices
                if idx in decoded_map
            ]
            if len(frame_inputs) != len(kf_indices):
                raise ReconstructionError("Failed to decode all selected keyframes.")

            self._update_job(
                job_id,
                stage=f"running_{backend}",
                progress=0.35,
            )
            with self.inference_lock:
                prepare_model_for_inference(
                    reconstructor,
                    self.get_models(),
                    self.offload_inactive,
                )
                raw_result = reconstructor.reconstruct_video(
                    video_id,
                    source_path,
                    frame_inputs,
                    reconstruction_id=recon_id,
                    video_meta=video_meta,
                )

            self._update_job(
                job_id,
                stage="estimating_trajectory",
                progress=0.75,
            )
            baseline_poses = interpolate_camera_trajectory(
                video_meta.frames,
                raw_result.metadata.poses,
            )
            if pose_mode == "pnp_refined" and len(video_meta.frames) > len(kf_indices):
                final_poses = refine_intermediate_poses_with_tracking(
                    self.decoder.iter_decoded_frames(
                        source_path,
                        video_meta,
                        target_size=(
                            raw_result.metadata.map_width,
                            raw_result.metadata.map_height,
                        ),
                    ),
                    raw_result.keyframes,
                    baseline_poses,
                )
            else:
                final_poses = baseline_poses

            self._update_job(
                job_id,
                stage="caching_result",
                progress=0.9,
            )
            full_meta = replace(raw_result.metadata, poses=final_poses, pose_mode=pose_mode)
            stored_meta = self.recon_cache.put(
                VideoReconstructionResult(
                    metadata=full_meta,
                    keyframes=raw_result.keyframes,
                )
            )
            self._update_job(
                job_id,
                status="completed",
                stage="completed",
                progress=1.0,
                reconstruction_id=stored_meta.reconstruction_id,
                error=None,
            )
        except (
            ReconstructionError,
            ModelUnavailableError,
            VideoValidationError,
            VideoDecodeError,
        ) as exc:
            self._update_job(
                job_id,
                status="failed",
                stage="failed",
                progress=1.0,
                error=str(exc),
            )
        except Exception as exc:
            self._update_job(
                job_id,
                status="failed",
                stage="failed",
                progress=1.0,
                error=f"Unexpected reconstruction error: {exc}",
            )
        finally:
            with self._state_lock:
                if self._active_by_signature.get(sig) == job_id:
                    self._active_by_signature.pop(sig, None)

    def submit_fusion_job(
        self,
        reconstruction_id: str,
        config: DepthFusionConfig,
    ) -> dict[str, object]:
        recon_meta = self.recon_cache.get_metadata(reconstruction_id)
        if recon_meta is None:
            raise VideoValidationError("Reconstruction not found.")

        geo_models = self.get_geometry_models() if self.get_geometry_models else {}
        model_name = config.geometry_model or (
            self.get_default_geometry_model() if self.get_default_geometry_model else "moge-3"
        )
        selection = geo_models.get(model_name)
        if selection is None:
            raise VideoValidationError(f"Unknown geometry model {model_name!r}.")

        normal_model_inst = None
        if config.refine_normals:
            nrm_models = self.get_normal_models() if self.get_normal_models else {}
            nrm_name = config.normal_model or (
                self.get_default_normal_model()
                if self.get_default_normal_model
                else "marigold-normals"
            )
            normal_model_inst = nrm_models.get(nrm_name)
            if normal_model_inst is None:
                raise VideoValidationError(f"Unknown normal model {nrm_name!r}.")

        valid_frames = [p.frame_index for p in recon_meta.poses if p.provenance != "invalid"]
        keyframe_frames = [
            p.frame_index
            for p in recon_meta.poses
            if p.is_keyframe and p.provenance != "invalid"
        ]
        stride = max(1, int(config.frame_stride))
        if config.keyframes_only and len(keyframe_frames) >= 2:
            target_frames = keyframe_frames
            effective_stride = 1
        else:
            target_frames = valid_frames[::stride]
            effective_stride = stride
        if len(target_frames) < 2:
            target_frames = valid_frames
        if len(target_frames) < 2:
            raise VideoValidationError("Depth fusion requires at least 2 valid posed frames.")

        eff_config = replace(config, geometry_model=model_name, frame_stride=effective_stride)
        fusion_id = build_fusion_cache_key(reconstruction_id, eff_config, target_frames)

        sig = hashlib.sha256(f"fusion:{reconstruction_id}:{fusion_id}".encode("utf-8")).hexdigest()
        with self._state_lock:
            existing_id = self._active_by_signature.get(sig)
            if existing_id is not None:
                existing = self._jobs.get(existing_id)
                if existing is not None and existing.get("status") in ("queued", "running"):
                    return dict(existing)

            job_id = uuid.uuid4().hex
            now = _utc_now()
            initial: dict[str, object] = {
                "job_id": job_id,
                "video_id": recon_meta.video_id,
                "backend": f"fusion:{model_name}",
                "status": "queued",
                "progress": 0.0,
                "stage": "queued",
                "error": None,
                "reconstruction_id": reconstruction_id,
                "fusion_id": fusion_id,
                "created_at_iso": now,
                "updated_at_iso": now,
            }
            self._jobs[job_id] = initial
            self._active_by_signature[sig] = job_id

        self.recon_cache.save_job_status(job_id, initial)
        self._executor.submit(
            self._execute_fusion_job,
            job_id,
            sig,
            reconstruction_id,
            fusion_id,
            eff_config,
            target_frames,
            selection,
            normal_model_inst,
        )
        return dict(initial)

    def _execute_fusion_job(
        self,
        job_id: str,
        sig: str,
        reconstruction_id: str,
        fusion_id: str,
        config: DepthFusionConfig,
        target_frames: list[int],
        selection: tuple[InferenceModel[object, GeometryResult], InferenceParams],
        normal_model_inst: InferenceModel[object, NormalMap] | None,
    ) -> None:
        try:
            existing = self.recon_cache.get_fusion_metadata(reconstruction_id, fusion_id)
            if existing is not None:
                self._update_job(
                    job_id,
                    status="completed",
                    stage="completed",
                    progress=1.0,
                    reconstruction_id=reconstruction_id,
                    fusion_id=fusion_id,
                    error=None,
                )
                return

            recon_meta = self.recon_cache.get_metadata(reconstruction_id)
            if recon_meta is None:
                raise ReconstructionError("Reconstruction metadata disappeared.")
            video_meta = self.video_store.get_metadata(recon_meta.video_id)
            source_path = self.video_store.get_source_path(recon_meta.video_id)
            if video_meta is None or source_path is None:
                raise ReconstructionError("Missing video asset for depth fusion.")

            pc_bundle = self.recon_cache.load_pointcloud_bundle(reconstruction_id)
            pose_by_idx = {p.frame_index: p for p in recon_meta.poses}
            geo_model, geo_params = selection
            target_size = compute_inference_size(
                video_meta.width,
                video_meta.height,
                geo_params.max_image_size,
            )

            self._update_job(
                job_id,
                status="running",
                stage="inferring_frame_depths",
                progress=0.1,
            )

            decoded_frames = {
                idx: rgb
                for idx, rgb in self.decoder.iter_decoded_frames(
                    source_path,
                    video_meta,
                    target_size=target_size,
                    indices=set(target_frames),
                )
            }

            aligned_views: list[AlignedViewInput] = []
            valid_targets = [
                (frame_idx, decoded_frames[frame_idx], pose_by_idx[frame_idx])
                for frame_idx in target_frames
                if frame_idx in decoded_frames
                and frame_idx in pose_by_idx
                and pose_by_idx[frame_idx].provenance != "invalid"
            ]
            total = max(1, len(valid_targets))
            models = self.get_models()

            # Batch depth model inference together before optional normal model pass to avoid
            # repeated CPU<->GPU model offloading on every frame.
            mono_results: list[tuple[int, np.ndarray, ReconstructionFramePose, GeometryResult]] = []
            with self.inference_lock:
                prepare_model_for_inference(geo_model, models, self.offload_inactive)
                for step_i, (frame_idx, rgb, pose) in enumerate(valid_targets):
                    mono = geo_model.run(rgb)
                    mono_results.append((frame_idx, rgb, pose, mono))
                    self._update_job(
                        job_id,
                        stage="inferring_frame_depths",
                        progress=0.1 + (0.35 if normal_model_inst else 0.6) * ((step_i + 1) / total),
                    )

                if normal_model_inst is not None and mono_results:
                    prepare_model_for_inference(normal_model_inst, models, self.offload_inactive)
                    for step_i, (frame_idx, rgb, pose, mono) in enumerate(mono_results):
                        refined = refine_depth_with_normals(mono, normal_model_inst.run(rgb))
                        mono_results[step_i] = (frame_idx, rgb, pose, refined)
                        self._update_job(
                            job_id,
                            stage="inferring_frame_normals",
                            progress=0.45 + 0.25 * ((step_i + 1) / total),
                        )

            for frame_idx, rgb, pose, mono in mono_results:
                if pc_bundle is None and not pose.is_keyframe:
                    continue
                if pose.is_keyframe:
                    ref_d, ref_c = _load_reference_depth(
                        self.recon_cache,
                        recon_meta,
                        pose,
                        width=mono.width,
                        height=mono.height,
                    )
                else:
                    assert pc_bundle is not None
                    ref_d, ref_c = project_pointcloud_to_depth_confidence(
                        pc_bundle[0],
                        pose.world_to_camera,
                        pose.intrinsics,
                        mono.width,
                        mono.height,
                        confidence=pc_bundle[2],
                    )

                try:
                    aligned = align_geometry_to_reference(
                        mono,
                        ref_d,
                        pose.intrinsics,
                        reference_confidence=ref_c,
                    )
                except DepthAlignmentError:
                    continue

                final_geom = (
                    smooth_geometry(aligned.geometry, iterations=config.smooth_iterations)
                    if config.smooth_iterations > 0
                    else aligned.geometry
                )

                rgb_aligned = (
                    rgb
                    if (rgb.shape[1] == final_geom.width and rgb.shape[0] == final_geom.height)
                    else cv2.resize(rgb, (final_geom.width, final_geom.height), interpolation=cv2.INTER_AREA)
                )
                aligned_views.append(
                    AlignedViewInput(
                        frame_index=frame_idx,
                        pose=pose,
                        depth=final_geom.depth.data,
                        mask=final_geom.mask.data,
                        rgb=rgb_aligned,
                        normals=final_geom.normals.data if final_geom.normals is not None else None,
                    )
                )

            self._update_job(
                job_id,
                stage="fusing_depth",
                progress=0.82,
            )
            fusion_out = fuse_aligned_depth_maps(
                aligned_views,
                recon_meta.poses,
                config,
                fusion_id=fusion_id,
            )
            self.recon_cache.put_fusion(reconstruction_id, fusion_out)
            self._update_job(
                job_id,
                status="completed",
                stage="completed",
                progress=1.0,
                reconstruction_id=reconstruction_id,
                fusion_id=fusion_id,
                error=None,
            )
        except (
            ReconstructionError,
            ModelUnavailableError,
            VideoValidationError,
            VideoDecodeError,
        ) as exc:
            self._update_job(
                job_id,
                status="failed",
                stage="failed",
                progress=1.0,
                error=str(exc),
            )
        except Exception as exc:
            self._update_job(
                job_id,
                status="failed",
                stage="failed",
                progress=1.0,
                error=f"Unexpected fusion error: {exc}",
            )
        finally:
            with self._state_lock:
                if self._active_by_signature.get(sig) == job_id:
                    self._active_by_signature.pop(sig, None)

    def submit_occlusion_job(
        self,
        reconstruction_id: str,
        config: DynamicOcclusionConfig,
        *,
        fusion_id: str | None = None,
    ) -> dict[str, object]:
        recon_meta = self.recon_cache.get_metadata(reconstruction_id)
        if recon_meta is None:
            raise VideoValidationError("Reconstruction not found.")

        geo_models = self.get_geometry_models() if self.get_geometry_models else {}
        model_name = config.geometry_model or (
            self.get_default_geometry_model() if self.get_default_geometry_model else "moge-3"
        )
        selection = geo_models.get(model_name)
        if selection is None:
            raise VideoValidationError(f"Unknown geometry model {model_name!r}.")

        valid_frames = [p.frame_index for p in recon_meta.poses if p.provenance != "invalid"]
        stride = max(1, int(config.frame_stride))
        target_frames = valid_frames[::stride]
        if not target_frames:
            raise VideoValidationError("Dynamic occlusion requires at least one valid posed frame.")

        eff_config = replace(config, geometry_model=model_name, frame_stride=stride)
        occlusion_id = build_occlusion_cache_key(
            reconstruction_id,
            eff_config,
            target_frames,
            fusion_id=fusion_id,
        )

        sig = hashlib.sha256(
            f"occlusion:{reconstruction_id}:{occlusion_id}".encode("utf-8")
        ).hexdigest()
        with self._state_lock:
            existing_id = self._active_by_signature.get(sig)
            if existing_id is not None:
                existing = self._jobs.get(existing_id)
                if existing is not None and existing.get("status") in ("queued", "running"):
                    return dict(existing)

            job_id = uuid.uuid4().hex
            now = _utc_now()
            initial: dict[str, object] = {
                "job_id": job_id,
                "video_id": recon_meta.video_id,
                "backend": f"occlusion:{model_name}",
                "status": "queued",
                "progress": 0.0,
                "stage": "queued",
                "error": None,
                "reconstruction_id": reconstruction_id,
                "fusion_id": fusion_id,
                "occlusion_id": occlusion_id,
                "created_at_iso": now,
                "updated_at_iso": now,
            }
            self._jobs[job_id] = initial
            self._active_by_signature[sig] = job_id

        self.recon_cache.save_job_status(job_id, initial)
        self._executor.submit(
            self._execute_occlusion_job,
            job_id,
            sig,
            reconstruction_id,
            occlusion_id,
            eff_config,
            target_frames,
            selection,
            fusion_id,
        )
        return dict(initial)

    def _execute_occlusion_job(
        self,
        job_id: str,
        sig: str,
        reconstruction_id: str,
        occlusion_id: str,
        config: DynamicOcclusionConfig,
        target_frames: list[int],
        selection: tuple[InferenceModel[object, GeometryResult], InferenceParams],
        fusion_id: str | None,
    ) -> None:
        try:
            existing = self.recon_cache.get_occlusion_metadata(reconstruction_id, occlusion_id)
            if existing is not None:
                self._update_job(
                    job_id,
                    status="completed",
                    stage="completed",
                    progress=1.0,
                    reconstruction_id=reconstruction_id,
                    occlusion_id=occlusion_id,
                    error=None,
                )
                return

            recon_meta = self.recon_cache.get_metadata(reconstruction_id)
            if recon_meta is None:
                raise ReconstructionError("Reconstruction metadata disappeared.")
            video_meta = self.video_store.get_metadata(recon_meta.video_id)
            source_path = self.video_store.get_source_path(recon_meta.video_id)
            if video_meta is None or source_path is None:
                raise ReconstructionError("Missing video asset for dynamic occlusion pass.")

            pc_bundle = self.recon_cache.load_pointcloud_bundle(reconstruction_id)
            pose_by_idx = {p.frame_index: p for p in recon_meta.poses}
            geo_model, geo_params = selection
            decode_w, decode_h = compute_inference_size(
                video_meta.width,
                video_meta.height,
                max(config.max_width, min(518, geo_params.max_image_size)),
            )

            self._update_job(
                job_id,
                status="running",
                stage="decoding_frames",
                progress=0.1,
            )

            decoded = {
                idx: rgb
                for idx, rgb in self.decoder.iter_decoded_frames(
                    source_path,
                    video_meta,
                    target_size=(decode_w, decode_h),
                    indices=set(target_frames),
                )
            }

            inputs = []
            for frame_idx in target_frames:
                rgb = decoded.get(frame_idx)
                pose = pose_by_idx.get(frame_idx)
                if rgb is None or pose is None or pose.provenance == "invalid":
                    continue
                if pc_bundle is None and not pose.is_keyframe and fusion_id is None:
                    continue
                ref_d, ref_c = _load_reference_depth(
                    self.recon_cache,
                    recon_meta,
                    pose,
                    width=decode_w,
                    height=decode_h,
                    fusion_id=fusion_id,
                )
                inputs.append((frame_idx, rgb, pose, ref_d, ref_c))

            models = self.get_models()

            def _on_progress(done: int, total: int) -> None:
                self._update_job(
                    job_id,
                    stage="inferring_dynamic_depths",
                    progress=0.15 + 0.75 * (done / max(1, total)),
                )

            with self.inference_lock:
                occ_res = run_dynamic_occlusion_pass(
                    occlusion_id=occlusion_id,
                    reconstruction_id=reconstruction_id,
                    config=config,
                    frames_with_poses=inputs,
                    geo_model=geo_model,
                    geo_params=geo_params,
                    prepare_fn=lambda: prepare_model_for_inference(
                        geo_model, models, self.offload_inactive
                    ),
                    progress_cb=_on_progress,
                )

            self.recon_cache.put_occlusion(occ_res)
            self._update_job(
                job_id,
                status="completed",
                stage="completed",
                progress=1.0,
                reconstruction_id=reconstruction_id,
                occlusion_id=occlusion_id,
                error=None,
            )
        except (
            ReconstructionError,
            ModelUnavailableError,
            VideoValidationError,
            VideoDecodeError,
        ) as exc:
            self._update_job(
                job_id,
                status="failed",
                stage="failed",
                progress=1.0,
                error=str(exc),
            )
        except Exception as exc:
            self._update_job(
                job_id,
                status="failed",
                stage="failed",
                progress=1.0,
                error=f"Unexpected dynamic occlusion error: {exc}",
            )
        finally:
            with self._state_lock:
                if self._active_by_signature.get(sig) == job_id:
                    self._active_by_signature.pop(sig, None)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
