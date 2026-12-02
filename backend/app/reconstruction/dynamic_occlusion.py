from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from app.geometry.smoothing import smooth_geometry
from app.geometry.transforms import compute_inference_size
from app.inference.base import InferenceModel
from app.geometry.result import GeometryResult
from app.cache.geometry_cache import InferenceParams
from app.reconstruction.alignment import DepthAlignmentError, align_geometry_to_reference
from app.reconstruction.models import ReconstructionError, ReconstructionFramePose


@dataclass(frozen=True)
class DynamicOcclusionConfig:
    geometry_model: str = "moge-3"
    max_width: int = 384
    frame_stride: int = 1
    smooth_iterations: int = 1
    exclusion_boxes_norm: tuple[tuple[float, float, float, float], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "geometry_model": self.geometry_model,
            "max_width": int(self.max_width),
            "frame_stride": int(self.frame_stride),
            "smooth_iterations": int(self.smooth_iterations),
            "exclusion_boxes_norm": [
                [round(float(x), 4) for x in box] for box in self.exclusion_boxes_norm
            ],
        }


@dataclass(frozen=True)
class DynamicOcclusionResult:
    occlusion_id: str
    reconstruction_id: str
    geometry_model: str
    width: int
    height: int
    depth_max: float
    frame_indices: tuple[int, ...]
    depths_u16: np.ndarray


def build_background_alignment_mask(
    ref_confidence: np.ndarray,
    exclusion_boxes_norm: Sequence[tuple[float, float, float, float]],
) -> np.ndarray:
    """Zero out alignment weights inside dynamic foreground boxes before RANSAC scale+shift fitting."""
    weights = np.asarray(ref_confidence, dtype=np.float32).copy()
    h, w = weights.shape[:2]
    for box in exclusion_boxes_norm:
        u0, v0, u1, v1 = box
        x0 = max(0, min(w, int(np.floor(min(u0, u1) * w))))
        x1 = max(0, min(w, int(np.ceil(max(u0, u1) * w))))
        y0 = max(0, min(h, int(np.floor(min(v0, v1) * h))))
        y1 = max(0, min(h, int(np.ceil(max(v0, v1) * h))))
        if x1 > x0 and y1 > y0:
            weights[y0:y1, x0:x1] = 0.0
    return weights


def encode_quantized_occlusion_depths(
    aligned_depths: Sequence[np.ndarray],
    *,
    target_width: int,
    target_height: int,
) -> tuple[np.ndarray, float]:
    """Quantize aligned depth frames into [F, H, W] uint16 over [0, depth_max] (0 reserved for invalid)."""
    if not aligned_depths:
        raise ReconstructionError("No aligned depth frames produced for dynamic occlusion.")

    resized: list[np.ndarray] = []
    max_vals: list[float] = []
    for d in aligned_depths:
        arr = (
            d
            if (d.shape[1] == target_width and d.shape[0] == target_height)
            else cv2.resize(
                d.astype(np.float32),
                (target_width, target_height),
                interpolation=cv2.INTER_NEAREST,
            )
        )
        valid = np.isfinite(arr) & (arr > 1e-4)
        if np.any(valid):
            max_vals.append(float(np.percentile(arr[valid], 99.5)))
        resized.append(arr.astype(np.float32))

    depth_max = max(max_vals) * 1.15 if max_vals else 10.0
    depth_max = max(1.0, min(500.0, float(depth_max)))

    out = np.zeros((len(resized), target_height, target_width), dtype=np.uint16)
    scale = 65535.0 / depth_max
    for i, arr in enumerate(resized):
        valid = np.isfinite(arr) & (arr > 1e-4) & (arr <= depth_max)
        q = np.clip(np.round(np.where(valid, arr, 0.0) * scale), 1.0, 65535.0)
        out[i] = np.where(valid, q.astype(np.uint16), 0)

    return out, round(depth_max, 4)


def run_dynamic_occlusion_pass(
    *,
    occlusion_id: str,
    reconstruction_id: str,
    config: DynamicOcclusionConfig,
    frames_with_poses: Sequence[tuple[int, np.ndarray, ReconstructionFramePose, np.ndarray, np.ndarray]],
    geo_model: InferenceModel[np.ndarray, GeometryResult],
    geo_params: InferenceParams,
    prepare_fn: Callable[[], None],
    progress_cb: Callable[[int, int], None] | None = None,
) -> DynamicOcclusionResult:
    """Align per-frame monocular depths to static background geometry for dynamic foreground occlusion."""
    if not frames_with_poses:
        raise ReconstructionError("No posed frames available for dynamic occlusion pass.")

    first_rgb = frames_with_poses[0][1]
    out_w, out_h = compute_inference_size(first_rgb.shape[1], first_rgb.shape[0], config.max_width)
    total = len(frames_with_poses)

    aligned_list: list[np.ndarray] = []
    out_indices: list[int] = []

    prepare_fn()
    for step_i, (frame_idx, rgb, pose, ref_depth, ref_conf) in enumerate(frames_with_poses):
        if pose.provenance == "invalid":
            if progress_cb:
                progress_cb(step_i + 1, total)
            continue

        mono_in = (
            rgb
            if max(rgb.shape[0], rgb.shape[1]) <= geo_params.max_image_size
            else cv2.resize(
                rgb,
                compute_inference_size(rgb.shape[1], rgb.shape[0], geo_params.max_image_size),
                interpolation=cv2.INTER_AREA,
            )
        )
        mono = geo_model.run(mono_in)
        bg_conf = build_background_alignment_mask(ref_conf, config.exclusion_boxes_norm)
        # Fallback cleanly to unmasked reference confidence if exclusion covers the whole frame.
        if not np.any(bg_conf > 0.05):
            bg_conf = ref_conf

        try:
            aligned = align_geometry_to_reference(
                mono,
                ref_depth,
                pose.intrinsics,
                reference_confidence=bg_conf,
            )
        except DepthAlignmentError:
            if progress_cb:
                progress_cb(step_i + 1, total)
            continue

        geom = (
            smooth_geometry(aligned.geometry, iterations=config.smooth_iterations)
            if config.smooth_iterations > 0
            else aligned.geometry
        )
        depth_valid = np.where(geom.mask.data == 1, geom.depth.data, 0.0).astype(np.float32)
        aligned_list.append(depth_valid)
        out_indices.append(frame_idx)
        if progress_cb:
            progress_cb(step_i + 1, total)

    depths_u16, depth_max = encode_quantized_occlusion_depths(
        aligned_list,
        target_width=out_w,
        target_height=out_h,
    )
    return DynamicOcclusionResult(
        occlusion_id=occlusion_id,
        reconstruction_id=reconstruction_id,
        geometry_model=config.geometry_model,
        width=out_w,
        height=out_h,
        depth_max=depth_max,
        frame_indices=tuple(out_indices),
        depths_u16=depths_u16,
    )
