from dataclasses import dataclass
import cv2
import numpy as np

from app.geometry.depth import DepthMap
from app.geometry.intrinsics import CameraIntrinsics
from app.geometry.mask import ValidMask
from app.geometry.normals import NormalMap
from app.geometry.points import Points3D
from app.geometry.result import GeometryResult


class DepthAlignmentError(RuntimeError):
    pass


@dataclass(frozen=True)
class DepthAlignmentMetrics:
    scale: float
    shift: float
    used_scale_only: bool
    inlier_count: int
    total_pairs: int
    inlier_ratio: float
    median_abs_rel_error: float
    rmse: float

    def to_dict(self) -> dict[str, object]:
        return {
            "scale": float(self.scale),
            "shift": float(self.shift),
            "used_scale_only": bool(self.used_scale_only),
            "inlier_count": int(self.inlier_count),
            "total_pairs": int(self.total_pairs),
            "inlier_ratio": float(self.inlier_ratio),
            "median_abs_rel_error": float(self.median_abs_rel_error),
            "rmse": float(self.rmse),
        }


@dataclass(frozen=True)
class DepthAlignmentResult:
    geometry: GeometryResult
    metrics: DepthAlignmentMetrics


def resize_depth_and_confidence(
    depth: np.ndarray,
    confidence: np.ndarray | None,
    target_width: int,
    target_height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Resize depth and confidence using nearest neighbor to preserve occlusion boundaries."""
    d_in = np.asarray(depth, dtype=np.float32)
    h_in, w_in = d_in.shape[:2]
    if confidence is None:
        c_in = np.where(np.isfinite(d_in) & (d_in > 0), 1.0, 0.0).astype(np.float32)
    else:
        c_in = np.asarray(confidence, dtype=np.float32)

    if w_in == target_width and h_in == target_height:
        return d_in.copy(), c_in.copy()

    d_out = cv2.resize(d_in, (target_width, target_height), interpolation=cv2.INTER_NEAREST)
    c_out = cv2.resize(c_in, (target_width, target_height), interpolation=cv2.INTER_NEAREST)
    return d_out.astype(np.float32), c_out.astype(np.float32)


def _fit_irls_scale_only(d_mono: np.ndarray, d_ref: np.ndarray, weights: np.ndarray) -> float:
    log_ratio = np.log(np.maximum(d_ref, 1e-5)) - np.log(np.maximum(d_mono, 1e-5))
    w = weights.astype(np.float64).copy()
    w = w / np.maximum(np.sum(w), 1e-12)
    est = float(np.median(log_ratio))
    for _ in range(5):
        res = log_ratio - est
        mad = float(np.median(np.abs(res))) * 1.4826
        scale_r = max(mad, 0.02)
        huber = np.where(np.abs(res) <= scale_r, 1.0, scale_r / np.maximum(np.abs(res), 1e-8))
        eff_w = weights * huber
        denom = float(np.sum(eff_w))
        if denom > 1e-12:
            est = float(np.sum(eff_w * log_ratio) / denom)
    return float(np.exp(np.clip(est, -12.0, 12.0)))


def _fit_robust_scale_shift(
    d_mono: np.ndarray,
    d_ref: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float, bool, np.ndarray]:
    n = len(d_mono)
    med_m = float(np.median(d_mono))
    std_m = float(np.std(d_mono))
    rel_spread = std_m / max(med_m, 1e-5)

    if n < 16 or rel_spread < 0.04:
        scale_only = _fit_irls_scale_only(d_mono, d_ref, weights)
        pred = scale_only * d_mono
        inliers = np.abs(pred - d_ref) / np.maximum(d_ref, 1e-4) <= 0.25
        return scale_only, 0.0, True, inliers

    rng = np.random.default_rng(0)
    num_trials = min(256, max(128, n // 4))
    idx_a = rng.integers(0, n, size=num_trials)
    idx_b = rng.integers(0, n, size=num_trials)

    best_scale = 1.0
    best_shift = 0.0
    best_score = -1.0
    min_delta = 0.04 * med_m

    for i_a, i_b in zip(idx_a, idx_b, strict=False):
        dm = float(d_mono[i_b] - d_mono[i_a])
        if abs(dm) < min_delta:
            continue
        s_cand = float(d_ref[i_b] - d_ref[i_a]) / dm
        if not np.isfinite(s_cand) or s_cand <= 1e-4 or s_cand > 1e4:
            continue
        b_cand = float(d_ref[i_a]) - s_cand * float(d_mono[i_a])
        pred = s_cand * d_mono + b_cand
        if np.mean(pred > 1e-4) < 0.85:
            continue
        rel_err = np.abs(pred - d_ref) / np.maximum(d_ref, 1e-4)
        score = float(np.sum(weights[rel_err <= 0.25]))
        if score > best_score:
            best_score = score
            best_scale = s_cand
            best_shift = b_cand

    if best_score <= 0.0:
        scale_only = _fit_irls_scale_only(d_mono, d_ref, weights)
        pred = scale_only * d_mono
        inliers = np.abs(pred - d_ref) / np.maximum(d_ref, 1e-4) <= 0.30
        return scale_only, 0.0, True, inliers

    s = best_scale
    b = best_shift
    for _ in range(6):
        pred = s * d_mono + b
        res = pred - d_ref
        rel = np.abs(res) / np.maximum(d_ref, 1e-4)
        inliers = (rel <= 0.30) & (pred > 1e-4)
        if int(np.count_nonzero(inliers)) < 12:
            break
        mad = float(np.median(np.abs(res[inliers]))) * 1.4826
        delta = max(mad, 0.02 * float(np.median(d_ref)))
        huber = np.where(np.abs(res) <= delta, 1.0, delta / np.maximum(np.abs(res), 1e-8))
        eff_w = np.where(inliers, weights * huber, 0.0)
        sw = float(np.sum(eff_w))
        if sw <= 1e-12:
            break
        xm = float(np.sum(eff_w * d_mono) / sw)
        ym = float(np.sum(eff_w * d_ref) / sw)
        dx = d_mono - xm
        dy = d_ref - ym
        var_x = float(np.sum(eff_w * dx * dx))
        if var_x <= 1e-12:
            break
        s_next = float(np.sum(eff_w * dx * dy) / var_x)
        b_next = ym - s_next * xm
        if s_next <= 1e-4:
            break
        s, b = s_next, b_next

    final_pred = s * d_mono + b
    min_safe = 0.02 * float(np.median(d_ref))
    if (
        s <= 1e-4
        or float(np.mean(final_pred <= 1e-4)) > 0.02
        or float(np.mean(final_pred <= min_safe)) > 0.12
    ):
        scale_only = _fit_irls_scale_only(d_mono, d_ref, weights)
        pred = scale_only * d_mono
        inliers = np.abs(pred - d_ref) / np.maximum(d_ref, 1e-4) <= 0.30
        return scale_only, 0.0, True, inliers

    inliers = (np.abs(final_pred - d_ref) / np.maximum(d_ref, 1e-4) <= 0.30) & (
        final_pred > 1e-4
    )
    if int(np.count_nonzero(inliers)) < max(8, int(0.1 * n)):
        scale_only = _fit_irls_scale_only(d_mono, d_ref, weights)
        pred = scale_only * d_mono
        inliers = np.abs(pred - d_ref) / np.maximum(d_ref, 1e-4) <= 0.30
        return scale_only, 0.0, True, inliers

    return float(s), float(b), False, inliers


def align_geometry_to_reference(
    monocular: GeometryResult,
    reference_depth: np.ndarray,
    target_intrinsics: CameraIntrinsics,
    reference_confidence: np.ndarray | None = None,
    *,
    min_confidence: float = 0.05,
) -> DepthAlignmentResult:
    """Align monocular camera-space depth into reconstruction world scale/shift and intrinsics."""
    h, w = monocular.shape
    ref_d, ref_c = resize_depth_and_confidence(reference_depth, reference_confidence, w, h)

    mono_d = monocular.depth.data
    valid_mono = monocular.mask.data & np.isfinite(mono_d) & (mono_d > 1e-4)
    base_ref = np.isfinite(ref_d) & (ref_d > 1e-4) & np.isfinite(ref_c)
    shared = valid_mono & base_ref & (ref_c >= min_confidence)
    pair_count = int(np.count_nonzero(shared))
    if pair_count < 16:
        for fallback_conf in (0.01, 1e-6):
            cand = valid_mono & base_ref & (ref_c >= fallback_conf)
            if int(np.count_nonzero(cand)) > pair_count:
                shared = cand
                pair_count = int(np.count_nonzero(shared))
            if pair_count >= 16:
                break

    if pair_count < 4:
        raise DepthAlignmentError(
            "Insufficient overlap between frame reconstruction depth and monocular geometry."
        )

    dm_all = mono_d[shared].astype(np.float64)
    dr_all = ref_d[shared].astype(np.float64)
    w_all = np.clip(ref_c[shared].astype(np.float64), 0.05, 1.0)

    if pair_count > 12_000:
        step = max(1, pair_count // 12_000)
        dm_fit = dm_all[::step]
        dr_fit = dr_all[::step]
        w_fit = w_all[::step]
    else:
        dm_fit = dm_all
        dr_fit = dr_all
        w_fit = w_all

    scale, shift, used_scale_only, _ = _fit_robust_scale_shift(dm_fit, dr_fit, w_fit)

    pred_all = np.maximum(scale * dm_all + shift, 1e-4)
    rel_err_all = np.abs(pred_all - dr_all) / np.maximum(dr_all, 1e-4)
    inliers_all = rel_err_all <= 0.25
    inlier_count = int(np.count_nonzero(inliers_all))
    eval_errors = rel_err_all[inliers_all] if inlier_count > 0 else rel_err_all
    sq_errors = (pred_all[inliers_all] - dr_all[inliers_all]) ** 2 if inlier_count > 0 else (pred_all - dr_all) ** 2

    aligned_depth = np.where(valid_mono, np.maximum(scale * mono_d + shift, 1e-4), np.nan).astype(
        np.float32
    )
    out_mask = ValidMask(valid_mono & np.isfinite(aligned_depth) & (aligned_depth > 1e-4))
    unproj_depth = np.where(out_mask.data, aligned_depth, np.nan)
    points = target_intrinsics.unproject_depth(unproj_depth)
    normals = NormalMap.from_points(points)

    metrics = DepthAlignmentMetrics(
        scale=scale,
        shift=shift,
        used_scale_only=used_scale_only,
        inlier_count=inlier_count,
        total_pairs=pair_count,
        inlier_ratio=float(inlier_count / max(1, pair_count)),
        median_abs_rel_error=float(np.median(eval_errors)) if eval_errors.size > 0 else 0.0,
        rmse=float(np.sqrt(np.mean(sq_errors))) if sq_errors.size > 0 else 0.0,
    )

    return DepthAlignmentResult(
        geometry=GeometryResult(
            depth=DepthMap(aligned_depth),
            normals=normals,
            points=Points3D(points),
            intrinsics=target_intrinsics,
            mask=out_mask,
        ),
        metrics=metrics,
    )
