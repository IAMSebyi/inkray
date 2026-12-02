from collections.abc import Sequence
from dataclasses import dataclass, replace
import math

import cv2
import numpy as np
from scipy.linalg import expm, rq
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from app.geometry.intrinsics import CameraIntrinsics
from app.reconstruction.conventions import (
    c2w_to_w2c,
    unproject_depth_to_world,
    w2c_to_c2w,
)
from app.reconstruction.models import (
    KeyframeReconstructionData,
    ReconstructionError,
    ReconstructionFramePose,
)


@dataclass(frozen=True)
class SubmapWindow:
    submap_index: int
    frame_positions: tuple[int, ...]


@dataclass(frozen=True)
class Sim3Transform:
    """Similarity transform mapping X_dst = scale * (rotation @ X_src) + translation."""

    scale: float
    rotation: np.ndarray
    translation: np.ndarray

    @classmethod
    def identity(cls) -> "Sim3Transform":
        return cls(
            scale=1.0,
            rotation=np.eye(3, dtype=np.float64),
            translation=np.zeros(3, dtype=np.float64),
        )

    def inverse(self) -> "Sim3Transform":
        inv_s = 1.0 / max(self.scale, 1e-12)
        rot_t = self.rotation.T
        trans = -inv_s * (rot_t @ self.translation)
        return Sim3Transform(scale=inv_s, rotation=rot_t, translation=trans)

    def compose(self, other: "Sim3Transform") -> "Sim3Transform":
        return Sim3Transform(
            scale=self.scale * other.scale,
            rotation=self.rotation @ other.rotation,
            translation=self.scale * (self.rotation @ other.translation) + self.translation,
        )

    def transform_points(self, pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts, dtype=np.float64)
        return self.scale * (arr @ self.rotation.T) + self.translation

    def transform_c2w(self, c2w: np.ndarray) -> np.ndarray:
        arr = np.asarray(c2w, dtype=np.float64)
        out = np.eye(4, dtype=np.float32)
        out[:3, :3] = (self.rotation @ arr[:3, :3]).astype(np.float32)
        out[:3, 3] = (self.scale * (self.rotation @ arr[:3, 3]) + self.translation).astype(
            np.float32
        )
        return out

    def to_tangent(self) -> np.ndarray:
        rotvec = Rotation.from_matrix(self.rotation).as_rotvec()
        return np.concatenate(
            [
                self.translation.astype(np.float64),
                rotvec.astype(np.float64),
                np.array([math.log(max(self.scale, 1e-8))], dtype=np.float64),
            ]
        )

    @classmethod
    def from_tangent(cls, vec: np.ndarray) -> "Sim3Transform":
        v = np.asarray(vec, dtype=np.float64)
        rot = Rotation.from_rotvec(v[3:6]).as_matrix()
        scale = float(math.exp(np.clip(v[6], -8.0, 8.0)))
        return cls(scale=scale, rotation=rot, translation=v[:3].copy())

    def to_sl4(self) -> "HomographySL4":
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = self.scale * self.rotation
        mat[:3, 3] = self.translation
        return HomographySL4.from_matrix(mat)


def _sl4_generators() -> np.ndarray:
    """Orthonormal 15-element basis of the traceless Lie algebra sl(4)."""
    gens = np.zeros((15, 4, 4), dtype=np.float64)
    idx = 0
    for r in range(4):
        for c in range(4):
            if r != c:
                gens[idx, r, c] = 1.0
                idx += 1
    gens[12] = np.diag([1.0, -1.0, 0.0, 0.0]) / math.sqrt(2.0)
    gens[13] = np.diag([1.0, 1.0, -2.0, 0.0]) / math.sqrt(6.0)
    gens[14] = np.diag([1.0, 1.0, 1.0, -3.0]) / math.sqrt(12.0)
    return gens


_SL4_BASIS = _sl4_generators()


def _normalize_sl4_matrix(mat: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        return None
    det_val = float(np.linalg.det(arr))
    if not math.isfinite(det_val) or det_val <= 1e-12:
        return None
    normed = arr / (det_val ** 0.25)
    return normed if np.all(np.isfinite(normed)) else None


@dataclass(frozen=True)
class HomographySL4:
    """Projective SL(4) homography (det = 1) mapping homogeneous 3D points X_dst ~ H @ X_src."""

    matrix: np.ndarray

    @classmethod
    def identity(cls) -> "HomographySL4":
        return cls(matrix=np.eye(4, dtype=np.float64))

    @classmethod
    def from_matrix(cls, mat: np.ndarray) -> "HomographySL4":
        normed = _normalize_sl4_matrix(mat)
        if normed is None:
            raise ReconstructionError("Invalid singular or reflected SL(4) matrix.")
        return cls(matrix=normed)

    def inverse(self) -> "HomographySL4":
        return HomographySL4.from_matrix(np.linalg.inv(self.matrix))

    def compose(self, other: "HomographySL4") -> "HomographySL4":
        return HomographySL4.from_matrix(self.matrix @ other.matrix)

    @classmethod
    def exp_tangent(cls, vec15: np.ndarray) -> "HomographySL4":
        v = np.clip(np.asarray(vec15, dtype=np.float64), -2.5, 2.5)
        xi = np.tensordot(v, _SL4_BASIS, axes=(0, 0))
        return cls.from_matrix(expm(xi))

    def transform_points(self, pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts, dtype=np.float64)
        h = self.matrix
        numer = arr @ h[:3, :3].T + h[:3, 3]
        denom = arr @ h[3, :3] + h[3, 3]
        sign = 1.0 if h[3, 3] >= 0.0 else -1.0
        safe_denom = np.where(np.abs(denom) > 1e-8, denom, sign * 1e-8)
        return numer / safe_denom[:, None]

    def denominators(self, pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts, dtype=np.float64)
        return arr @ self.matrix[3, :3] + self.matrix[3, 3]

    def transform_camera_and_intrinsics(
        self,
        c2w: np.ndarray,
        intrinsics: CameraIntrinsics,
        width: int,
        height: int,
    ) -> tuple[np.ndarray, CameraIntrinsics, bool]:
        """Map SE(3) camera pose and normalized intrinsics exactly under world warp X_glob = H X_loc."""
        w2c_loc = c2w_to_w2c(c2w).astype(np.float64)
        k_loc_px = intrinsics.to_pixel_matrix(width, height).astype(np.float64)
        p_loc = k_loc_px @ w2c_loc[:3, :4]
        try:
            h_inv = np.linalg.inv(self.matrix)
        except np.linalg.LinAlgError:
            return np.asarray(c2w, dtype=np.float32), intrinsics, False

        p_glob = p_loc @ h_inv
        k_raw, r_raw = rq(p_glob[:, :3])
        diag_signs = np.where(np.diag(k_raw) < 0.0, -1.0, 1.0)
        k_pos = k_raw * diag_signs[None, :]
        r_pos = r_raw * diag_signs[:, None]

        if float(np.linalg.det(r_pos)) < 0.0:
            r_pos = -r_pos
            p_signed = -p_glob
        else:
            p_signed = p_glob

        k22 = float(k_pos[2, 2])
        if not math.isfinite(k22) or abs(k22) <= 1e-9:
            return np.asarray(c2w, dtype=np.float32), intrinsics, False

        k_px_new = k_pos / k22
        k_px_new[1, 0] = 0.0
        k_px_new[2, 0] = 0.0
        k_px_new[2, 1] = 0.0
        k_px_new[2, 2] = 1.0

        fx_new, fy_new = float(k_px_new[0, 0]), float(k_px_new[1, 1])
        fx_old, fy_old = float(k_loc_px[0, 0]), float(k_loc_px[1, 1])
        if (
            not math.isfinite(fx_new)
            or not math.isfinite(fy_new)
            or fx_new <= 1.0
            or fy_new <= 1.0
            or abs(float(k_px_new[0, 1])) / max(fx_new, 1e-6) > 0.15
            or fx_new / max(fx_old, 1e-6) < 0.35
            or fx_new / max(fx_old, 1e-6) > 2.8
            or fy_new / max(fy_old, 1e-6) < 0.35
            or fy_new / max(fy_old, 1e-6) > 2.8
        ):
            return np.asarray(c2w, dtype=np.float32), intrinsics, False

        try:
            t_new = np.linalg.solve(k_pos, p_signed[:, 3])
        except np.linalg.LinAlgError:
            return np.asarray(c2w, dtype=np.float32), intrinsics, False

        if not (np.all(np.isfinite(r_pos)) and np.all(np.isfinite(t_new))):
            return np.asarray(c2w, dtype=np.float32), intrinsics, False

        # Verify positive chirality on a point 1 unit in front of the local camera.
        c2w_f = np.asarray(c2w, dtype=np.float64)
        denom_cam = float(self.matrix[3, :3] @ c2w_f[:3, 3] + self.matrix[3, 3])
        front_loc = c2w_f[:3, 3] + c2w_f[:3, 2]
        denom_front = float(self.matrix[3, :3] @ front_loc + self.matrix[3, 3])
        if abs(denom_cam) <= 1e-8 or abs(denom_front) <= 1e-8 or denom_front * denom_cam <= 0.0:
            return np.asarray(c2w, dtype=np.float32), intrinsics, False
        front_glob = self.transform_points(front_loc[None, :])[0]
        if float((r_pos @ front_glob + t_new)[2]) <= 1e-5:
            return np.asarray(c2w, dtype=np.float32), intrinsics, False

        w2c_new = np.eye(4, dtype=np.float32)
        w2c_new[:3, :3] = r_pos.astype(np.float32)
        w2c_new[:3, 3] = t_new.astype(np.float32)
        c2w_new = w2c_to_c2w(w2c_new)
        intr_new = CameraIntrinsics.from_pixel_matrix(k_px_new.astype(np.float32), width, height)
        return c2w_new, intr_new, True


@dataclass(frozen=True)
class SubmapResult:
    submap_index: int
    keyframes: tuple[KeyframeReconstructionData, ...]
    poses: tuple[ReconstructionFramePose, ...]


@dataclass(frozen=True)
class SubmapEdge:
    dst_submap: int
    src_submap: int
    rel_dst_from_src: Sim3Transform
    weight: float
    inlier_count: int
    is_loop: bool
    rel_sl4_dst_from_src: HomographySL4 | None = None
    anchor_points_src: np.ndarray | None = None


@dataclass(frozen=True)
class SubmapMergeResult:
    keyframes: tuple[KeyframeReconstructionData, ...]
    poses: tuple[ReconstructionFramePose, ...]
    submap_transforms: tuple[Sim3Transform, ...]
    loop_edge_count: int
    ba_track_count: int
    ba_applied: bool
    mean_reprojection_error_px: float | None
    sl4_transforms: tuple[HomographySL4, ...] = ()
    alignment_group: str = "sim3"


def plan_overlapping_submaps(
    total_keyframes: int,
    window_size: int = 10,
    overlap: int = 3,
) -> tuple[SubmapWindow, ...]:
    """Partition keyframe indices into contiguous overlapping windows."""
    if total_keyframes <= 0:
        raise ReconstructionError("At least one keyframe is required for submap planning.")
    if window_size < 2:
        raise ReconstructionError("submap_size must be at least 2 keyframes.")
    if overlap < 1 or overlap >= window_size:
        raise ReconstructionError("submap_overlap must satisfy 1 <= submap_overlap < submap_size.")

    if total_keyframes <= window_size:
        return (SubmapWindow(0, tuple(range(total_keyframes))),)

    windows: list[SubmapWindow] = []
    start = 0
    idx = 0
    while True:
        end = min(total_keyframes, start + window_size)
        windows.append(SubmapWindow(idx, tuple(range(start, end))))
        if end >= total_keyframes:
            break
        start = end - overlap
        idx += 1
    return tuple(windows)


def _rotation_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    rel = np.asarray(rot_a, dtype=np.float64).T @ np.asarray(rot_b, dtype=np.float64)
    cos_val = max(-1.0, min(1.0, 0.5 * (float(np.trace(rel)) - 1.0)))
    return math.degrees(math.acos(cos_val))


def _average_rotations(rotations: Sequence[np.ndarray]) -> np.ndarray:
    mat_sum = np.zeros((3, 3), dtype=np.float64)
    for rot in rotations:
        mat_sum += np.asarray(rot, dtype=np.float64)
    u, _s, vt = np.linalg.svd(mat_sum)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def estimate_sim3_umeyama(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    weights: np.ndarray | None = None,
) -> Sim3Transform | None:
    """Compute weighted closed-form Umeyama Sim(3) mapping src_pts -> dst_pts."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or len(src) < 3:
        return None

    finite = np.all(np.isfinite(src), axis=1) & np.all(np.isfinite(dst), axis=1)
    if int(np.sum(finite)) < 3:
        return None
    src = src[finite]
    dst = dst[finite]

    if weights is None:
        w = np.ones(len(src), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)[finite]
        w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    sum_w = float(np.sum(w))
    if sum_w <= 1e-12:
        return None
    w_norm = w / sum_w

    mu_s = np.sum(src * w_norm[:, None], axis=0)
    mu_d = np.sum(dst * w_norm[:, None], axis=0)
    x = src - mu_s
    y = dst - mu_d

    var_s = float(np.sum(w_norm * np.sum(x * x, axis=1)))
    if var_s <= 1e-10:
        return None

    cov = (y * w_norm[:, None]).T @ x
    u, singular_vals, vt = np.linalg.svd(cov)
    sign_det = -1.0 if np.linalg.det(u) * np.linalg.det(vt) < 0.0 else 1.0
    d_diag = np.diag([1.0, 1.0, sign_det])
    rot = u @ d_diag @ vt
    scale = float(np.sum(singular_vals * np.array([1.0, 1.0, sign_det]))) / var_s
    if not math.isfinite(scale) or scale <= 1e-4 or scale >= 1e4:
        return None

    trans = mu_d - scale * (rot @ mu_s)
    if not np.all(np.isfinite(trans)):
        return None
    return Sim3Transform(scale=scale, rotation=rot, translation=trans)


def estimate_sim3_ransac(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    min_inliers: int = 12,
    max_trials: int = 160,
    seed: int = 42,
) -> tuple[Sim3Transform, np.ndarray, float] | None:
    """Estimate robust Sim(3) transformation src -> dst via RANSAC and IRLS refinement."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    n = len(src)
    if n < max(4, min_inliers):
        return None

    finite = np.all(np.isfinite(src), axis=1) & np.all(np.isfinite(dst), axis=1)
    if int(np.sum(finite)) < max(4, min_inliers):
        return None
    src_v = src[finite]
    dst_v = dst[finite]
    w_v = (
        np.ones(len(src_v), dtype=np.float64)
        if weights is None
        else np.maximum(np.asarray(weights, dtype=np.float64)[finite], 1e-4)
    )

    dst_med = np.median(dst_v, axis=0)
    dst_radii = np.linalg.norm(dst_v - dst_med, axis=1)
    dst_spread = max(float(np.percentile(dst_radii, 75)), 1e-3)
    inlier_thresh = max(0.05 * dst_spread, 1e-3)

    rng = np.random.default_rng(seed)
    sample_size = min(4, len(src_v))
    best_sim3: Sim3Transform | None = None
    best_inliers: np.ndarray | None = None
    best_score = -1.0

    for _ in range(max_trials):
        idx = rng.choice(len(src_v), size=sample_size, replace=False)
        cand = estimate_sim3_umeyama(src_v[idx], dst_v[idx])
        if cand is None:
            continue
        pred = cand.transform_points(src_v)
        errs = np.linalg.norm(pred - dst_v, axis=1)
        inliers = errs <= inlier_thresh
        inlier_count = int(np.sum(inliers))
        if inlier_count < min_inliers:
            continue
        score = float(np.sum(w_v[inliers] * (1.0 - errs[inliers] / (2.0 * inlier_thresh))))
        if score > best_score:
            best_score = score
            best_inliers = inliers
            best_sim3 = cand

    if best_sim3 is None or best_inliers is None:
        return None

    inliers = best_inliers
    refined = best_sim3
    for _ in range(3):
        if int(np.sum(inliers)) < min_inliers:
            break
        pred = refined.transform_points(src_v[inliers])
        res = np.linalg.norm(pred - dst_v[inliers], axis=1)
        huber = np.where(res <= inlier_thresh, 1.0, inlier_thresh / np.maximum(res, 1e-6))
        cand_ref = estimate_sim3_umeyama(src_v[inliers], dst_v[inliers], weights=w_v[inliers] * huber)
        if cand_ref is None:
            break
        refined = cand_ref
        all_errs = np.linalg.norm(refined.transform_points(src_v) - dst_v, axis=1)
        updated_inliers = all_errs <= inlier_thresh * 1.1
        if int(np.sum(updated_inliers)) >= min_inliers:
            inliers = updated_inliers

    final_errs = np.linalg.norm(refined.transform_points(src_v[inliers]) - dst_v[inliers], axis=1)
    median_err = float(np.median(final_errs))
    full_mask = np.zeros(n, dtype=bool)
    full_mask[np.flatnonzero(finite)] = inliers
    return refined, full_mask, median_err


def _sample_shared_point_pairs(
    kf_a: KeyframeReconstructionData,
    kf_b: KeyframeReconstructionData,
    *,
    max_pairs: int = 750,
    min_confidence: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if kf_a.depth.shape != kf_b.depth.shape:
        h = min(kf_a.depth.shape[0], kf_b.depth.shape[0])
        w = min(kf_a.depth.shape[1], kf_b.depth.shape[1])
        pts_a = cv2.resize(kf_a.points_world, (w, h), interpolation=cv2.INTER_NEAREST)
        pts_b = cv2.resize(kf_b.points_world, (w, h), interpolation=cv2.INTER_NEAREST)
        depth_a = cv2.resize(kf_a.depth, (w, h), interpolation=cv2.INTER_NEAREST)
        depth_b = cv2.resize(kf_b.depth, (w, h), interpolation=cv2.INTER_NEAREST)
        conf_a = cv2.resize(kf_a.confidence, (w, h), interpolation=cv2.INTER_NEAREST)
        conf_b = cv2.resize(kf_b.confidence, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        pts_a, pts_b = kf_a.points_world, kf_b.points_world
        depth_a, depth_b = kf_a.depth, kf_b.depth
        conf_a, conf_b = kf_a.confidence, kf_b.confidence

    h, w = depth_a.shape
    stride = max(1, int(math.ceil(math.sqrt((h * w) / max(max_pairs * 2, 1)))))
    pa = pts_a[::stride, ::stride].reshape(-1, 3)
    pb = pts_b[::stride, ::stride].reshape(-1, 3)
    da = depth_a[::stride, ::stride].reshape(-1)
    db = depth_b[::stride, ::stride].reshape(-1)
    ca = conf_a[::stride, ::stride].reshape(-1)
    cb = conf_b[::stride, ::stride].reshape(-1)

    geom_ok = (
        np.isfinite(da)
        & np.isfinite(db)
        & (da > 1e-4)
        & (db > 1e-4)
        & np.all(np.isfinite(pa), axis=1)
        & np.all(np.isfinite(pb), axis=1)
    )
    conf_ok = geom_ok & (ca >= min_confidence) & (cb >= min_confidence)
    if int(np.sum(conf_ok)) >= 32:
        mask = conf_ok
    else:
        relaxed = geom_ok & (ca >= 0.05) & (cb >= 0.05)
        mask = relaxed if int(np.sum(relaxed)) >= 16 else geom_ok

    if not np.any(mask):
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
        )
    pa_v = pa[mask].astype(np.float64)
    pb_v = pb[mask].astype(np.float64)
    wt_v = np.minimum(ca[mask], cb[mask]).astype(np.float64)
    if len(pa_v) > max_pairs:
        step = max(1, len(pa_v) // max_pairs)
        pa_v = pa_v[::step][:max_pairs]
        pb_v = pb_v[::step][:max_pairs]
        wt_v = wt_v[::step][:max_pairs]
    return pb_v, pa_v, wt_v


def _pose_fallback_sim3(
    shared_pairs: Sequence[tuple[KeyframeReconstructionData, KeyframeReconstructionData]],
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
) -> Sim3Transform:
    rot = _average_rotations(
        [kf_a.camera_to_world[:3, :3] @ kf_b.camera_to_world[:3, :3].T for kf_a, kf_b in shared_pairs]
    )
    scales: list[float] = []
    if len(src_pts) >= 3:
        da = np.linalg.norm(dst_pts - dst_pts.mean(axis=0), axis=1)
        db = np.linalg.norm(src_pts - src_pts.mean(axis=0), axis=1)
        valid = db > 1e-4
        if np.any(valid):
            scales.append(float(np.median(da[valid] / db[valid])))
    scale = float(np.median(scales)) if scales else 1.0
    scale = max(1e-3, min(1e3, scale))
    trans_list = [
        kf_a.camera_to_world[:3, 3].astype(np.float64)
        - scale * (rot @ kf_b.camera_to_world[:3, 3].astype(np.float64))
        for kf_a, kf_b in shared_pairs
    ]
    trans = np.mean(np.stack(trans_list, axis=0), axis=0)
    return Sim3Transform(scale=scale, rotation=rot, translation=trans)


def _hartley_similarity_3d(pts: np.ndarray) -> tuple[np.ndarray, float]:
    """Build a 4x4 normalization matrix centering points and scaling RMS radius to sqrt(3)."""
    arr = np.asarray(pts, dtype=np.float64)
    mean = np.mean(arr, axis=0)
    centered = arr - mean[None, :]
    rms = max(float(np.sqrt(np.mean(np.sum(centered * centered, axis=1)))), 1e-6)
    scale = math.sqrt(3.0) / rms
    norm = np.eye(4, dtype=np.float64)
    norm[:3, :3] *= scale
    norm[:3, 3] = -scale * mean
    return norm, rms


def _is_valid_sl4_for_points(sl4: HomographySL4, pts: np.ndarray) -> bool:
    if len(pts) == 0:
        return True
    denoms = sl4.denominators(pts)
    if not np.all(np.isfinite(denoms)):
        return False
    med = float(np.median(denoms))
    if abs(med) <= 1e-8:
        return False
    signed = denoms * (1.0 if med > 0.0 else -1.0)
    abs_med = abs(med)
    if float(np.min(signed)) <= 0.25 * abs_med:
        return False
    rel_var = float(np.max(np.abs(signed - abs_med))) / abs_med
    return rel_var <= 0.45


def _has_3d_rank(pts: np.ndarray, *, min_ratio: float = 0.03) -> bool:
    if len(pts) < 16:
        return False
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    sv = np.linalg.svd(centered, compute_uv=False)
    return len(sv) >= 3 and float(sv[0]) > 1e-8 and float(sv[2] / sv[0]) >= min_ratio


def estimate_sl4_dlt(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    weights: np.ndarray | None = None,
) -> HomographySL4 | None:
    """Compute weighted normalized 3D DLT projective homography in SL(4)."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or len(src) < 12:
        return None
    finite = np.all(np.isfinite(src), axis=1) & np.all(np.isfinite(dst), axis=1)
    if int(np.sum(finite)) < 12:
        return None
    src = src[finite]
    dst = dst[finite]
    if not _has_3d_rank(src):
        return None

    w = (
        np.ones(len(src), dtype=np.float64)
        if weights is None
        else np.maximum(np.asarray(weights, dtype=np.float64)[finite], 1e-4)
    )
    sqrt_w = np.sqrt(w)

    n_src, _ = _hartley_similarity_3d(src)
    n_dst, _ = _hartley_similarity_3d(dst)
    src_n = (src @ n_src[:3, :3].T) + n_src[:3, 3]
    dst_n = (dst @ n_dst[:3, :3].T) + n_dst[:3, 3]
    src_h = np.concatenate([src_n, np.ones((len(src_n), 1), dtype=np.float64)], axis=1)

    m = len(src_h)
    a_mat = np.zeros((3 * m, 16), dtype=np.float64)
    a_mat[0::3, 0:4] = src_h * sqrt_w[:, None]
    a_mat[0::3, 12:16] = -(dst_n[:, 0:1] * src_h) * sqrt_w[:, None]
    a_mat[1::3, 4:8] = src_h * sqrt_w[:, None]
    a_mat[1::3, 12:16] = -(dst_n[:, 1:2] * src_h) * sqrt_w[:, None]
    a_mat[2::3, 8:12] = src_h * sqrt_w[:, None]
    a_mat[2::3, 12:16] = -(dst_n[:, 2:3] * src_h) * sqrt_w[:, None]

    _, _, vt = np.linalg.svd(a_mat, full_matrices=False)
    h_norm = vt[-1].reshape(4, 4)
    try:
        h_raw = np.linalg.inv(n_dst) @ h_norm @ n_src
    except np.linalg.LinAlgError:
        return None

    normed = _normalize_sl4_matrix(h_raw)
    if normed is None:
        return None
    sl4 = HomographySL4(matrix=normed)
    if not _is_valid_sl4_for_points(sl4, src):
        return None
    return sl4


def estimate_sl4_ransac(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    min_inliers: int = 12,
    base_sim3_result: tuple[Sim3Transform, np.ndarray, float] | None = None,
) -> tuple[Sim3Transform, HomographySL4 | None, np.ndarray, float] | None:
    """Estimate robust alignment and upgrade to SL(4) when 3D projective warp improves fit."""
    sim_out = base_sim3_result or estimate_sim3_ransac(
        src_pts,
        dst_pts,
        weights=weights,
        min_inliers=min_inliers,
    )
    if sim_out is None:
        return None
    sim3, inliers, med_sim3 = sim_out
    src_arr = np.asarray(src_pts, dtype=np.float64)
    dst_arr = np.asarray(dst_pts, dtype=np.float64)
    finite = np.all(np.isfinite(src_arr), axis=1) & np.all(np.isfinite(dst_arr), axis=1)
    src_in = src_arr[inliers]
    dst_in = dst_arr[inliers]
    if len(src_in) < max(20, min_inliers) or not _has_3d_rank(src_arr[finite]):
        return sim3, None, inliers, med_sim3

    w_full = (
        np.ones(len(src_arr), dtype=np.float64)
        if weights is None
        else np.maximum(np.asarray(weights, dtype=np.float64), 1e-4)
    )
    dst_spread = max(
        float(np.percentile(np.linalg.norm(dst_arr[finite] - np.median(dst_arr[finite], axis=0), axis=1), 75)),
        1e-3,
    )
    inlier_thresh = max(0.05 * dst_spread, 1e-3)

    # Expand initial working support beyond Sim(3)'s strict band so smooth projective warp can grow.
    all_sim_errs = np.linalg.norm(sim3.transform_points(src_arr[finite]) - dst_arr[finite], axis=1)
    finite_idx = np.flatnonzero(finite)
    wide_thresh = max(0.28 * dst_spread, 4.5 * med_sim3, 0.05)
    work_mask = np.zeros(len(src_arr), dtype=bool)
    work_mask[finite_idx[all_sim_errs <= wide_thresh]] = True
    if int(np.sum(work_mask)) < max(24, len(src_in)):
        work_mask = inliers.copy()

    # Iterative reweighted normalized 3D DLT over the expanded support, plus small DLT RANSAC fallback.
    best_cand: HomographySL4 | None = None
    best_score = float(np.sum(w_full[inliers] * (1.0 - np.linalg.norm(sim3.transform_points(src_in) - dst_in, axis=1) / (2.0 * inlier_thresh))))
    cur_mask = work_mask
    for step_mult in (2.5, 1.5, 1.0):
        step_thresh = max(inlier_thresh * step_mult, 1e-3)
        sub_s = src_arr[cur_mask]
        sub_d = dst_arr[cur_mask]
        sub_w = w_full[cur_mask]
        if len(sub_s) < max(16, min_inliers):
            break
        cand_dlt = estimate_sl4_dlt(sub_s, sub_d, weights=sub_w)
        if cand_dlt is None:
            break
        errs_all = np.linalg.norm(cand_dlt.transform_points(src_arr[finite]) - dst_arr[finite], axis=1)
        next_in = finite_idx[errs_all <= step_thresh]
        if len(next_in) < min_inliers:
            break
        next_mask = np.zeros(len(src_arr), dtype=bool)
        next_mask[next_in] = True
        if not _is_valid_sl4_for_points(cand_dlt, src_arr[next_mask]):
            break
        best_cand = cand_dlt
        cur_mask = next_mask

    # If wide IRLS didn't sweep past Sim(3) (e.g. mixed outliers inside wide_thresh), run lightweight 12-pt DLT RANSAC.
    if int(np.sum(cur_mask)) <= int(1.05 * np.sum(inliers)) and len(finite_idx) >= 32:
        rng = np.random.default_rng(137)
        pool = finite_idx[all_sim_errs <= max(wide_thresh * 1.5, 0.35 * dst_spread)]
        if len(pool) < 20:
            pool = finite_idx
        sample_k = min(12, len(pool))
        for _ in range(48):
            pick = rng.choice(pool, size=sample_k, replace=False)
            c_dlt = estimate_sl4_dlt(src_arr[pick], dst_arr[pick], weights=w_full[pick])
            if c_dlt is None:
                continue
            errs_all = np.linalg.norm(c_dlt.transform_points(src_arr[finite]) - dst_arr[finite], axis=1)
            ok_mask_fin = errs_all <= inlier_thresh
            ok_idx = finite_idx[ok_mask_fin]
            if len(ok_idx) < min_inliers:
                continue
            sc = float(np.sum(w_full[ok_idx] * (1.0 - errs_all[ok_mask_fin] / (2.0 * inlier_thresh))))
            if sc > best_score and _is_valid_sl4_for_points(c_dlt, src_arr[ok_idx]):
                best_score = sc
                best_cand = c_dlt
                cur_mask = np.zeros(len(src_arr), dtype=bool)
                cur_mask[ok_idx] = True

    fit_mask = cur_mask if int(np.sum(cur_mask)) >= max(20, min_inliers) else inliers
    fit_src = src_arr[fit_mask]
    fit_dst = dst_arr[fit_mask]
    if not _has_3d_rank(fit_src):
        return sim3, None, inliers, med_sim3
    fit_w = w_full[fit_mask]
    sqrt_w = np.sqrt(fit_w)
    src_span = max(float(np.percentile(np.linalg.norm(fit_src - np.mean(fit_src, axis=0), axis=1), 75)), 1e-3)
    seed_sl4 = best_cand if best_cand is not None else sim3.to_sl4()

    # Optimize 15-DoF right tangent update in sl(4) with light projective stabilizer.
    def _residuals(xi: np.ndarray) -> np.ndarray:
        try:
            cand = seed_sl4.compose(HomographySL4.exp_tangent(xi))
        except ReconstructionError:
            return np.full(len(fit_src) * 3 + 3, 1e3, dtype=np.float64)
        if not _is_valid_sl4_for_points(cand, fit_src):
            return np.full(len(fit_src) * 3 + 3, 1e2, dtype=np.float64)
        diff = ((cand.transform_points(fit_src) - fit_dst) / dst_spread) * sqrt_w[:, None]
        tail = cand.matrix[3, :3] * (src_span / max(abs(float(cand.matrix[3, 3])), 1e-4))
        reg = 0.002 * tail
        return np.concatenate([diff.reshape(-1), reg], axis=0)

    solved = least_squares(
        _residuals,
        np.zeros(15, dtype=np.float64),
        method="trf",
        loss="soft_l1",
        f_scale=0.04,
        max_nfev=45,
    )
    try:
        sl4_opt = seed_sl4.compose(HomographySL4.exp_tangent(solved.x))
    except ReconstructionError:
        return sim3, None, inliers, med_sim3

    errs_opt_all = np.linalg.norm(sl4_opt.transform_points(src_arr[finite]) - dst_arr[finite], axis=1)
    sl4_mask = np.zeros(len(src_arr), dtype=bool)
    sl4_mask[finite_idx[errs_opt_all <= inlier_thresh]] = True
    if int(np.sum(sl4_mask)) < max(20, min_inliers):
        return sim3, None, inliers, med_sim3
    if not _is_valid_sl4_for_points(sl4_opt, src_arr[sl4_mask]):
        return sim3, None, inliers, med_sim3

    sl4_errs = np.linalg.norm(sl4_opt.transform_points(src_arr[sl4_mask]) - dst_arr[sl4_mask], axis=1)
    med_sl4 = float(np.median(sl4_errs))
    sim_on_sl4_med = float(np.median(np.linalg.norm(sim3.transform_points(src_arr[sl4_mask]) - dst_arr[sl4_mask], axis=1)))
    expanded_support = int(np.sum(sl4_mask)) >= max(min_inliers, int(1.12 * int(np.sum(inliers))))
    if expanded_support or med_sl4 < min(med_sim3, sim_on_sl4_med) * 0.92:
        return sim3, sl4_opt, sl4_mask, med_sl4
    return sim3, None, inliers, med_sim3


def _sample_anchor_points(pts: np.ndarray, *, max_anchors: int = 24) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) <= max_anchors:
        return np.ascontiguousarray(arr, dtype=np.float64)
    step = max(1, len(arr) // max_anchors)
    return np.ascontiguousarray(arr[::step][:max_anchors], dtype=np.float64)


def estimate_overlap_edge(
    sub_a: SubmapResult,
    sub_b: SubmapResult,
    *,
    use_sl4: bool = True,
) -> SubmapEdge | None:
    """Estimate relative Sim(3) (and optional SL(4) upgrade) mapping sub_b into sub_a."""
    map_a = {kf.frame_index: kf for kf in sub_a.keyframes}
    map_b = {kf.frame_index: kf for kf in sub_b.keyframes}
    shared_indices = sorted(set(map_a).intersection(map_b))
    if not shared_indices:
        return None

    shared_pairs = [(map_a[idx], map_b[idx]) for idx in shared_indices]
    per_frame_budget = max(250, 1800 // len(shared_pairs))
    src_chunks: list[np.ndarray] = []
    dst_chunks: list[np.ndarray] = []
    w_chunks: list[np.ndarray] = []

    for kf_a, kf_b in shared_pairs:
        pb, pa, wt = _sample_shared_point_pairs(kf_a, kf_b, max_pairs=per_frame_budget)
        if len(pb) > 0:
            src_chunks.append(pb)
            dst_chunks.append(pa)
            w_chunks.append(wt)

    src_all = np.concatenate(src_chunks, axis=0) if src_chunks else np.empty((0, 3), dtype=np.float64)
    dst_all = np.concatenate(dst_chunks, axis=0) if dst_chunks else np.empty((0, 3), dtype=np.float64)
    w_all = np.concatenate(w_chunks, axis=0) if w_chunks else np.empty((0,), dtype=np.float64)

    pose_rot = _average_rotations(
        [kf_a.camera_to_world[:3, :3] @ kf_b.camera_to_world[:3, :3].T for kf_a, kf_b in shared_pairs]
    )

    sim_out = estimate_sim3_ransac(src_all, dst_all, weights=w_all, min_inliers=12)
    if sim_out is not None:
        cand, inliers, _med_err = sim_out
        if _rotation_angle_deg(cand.rotation, pose_rot) <= 35.0:
            sl4_cand: HomographySL4 | None = None
            if use_sl4:
                upgraded = estimate_sl4_ransac(
                    src_all,
                    dst_all,
                    weights=w_all,
                    min_inliers=12,
                    base_sim3_result=sim_out,
                )
                if upgraded is not None:
                    sl4_cand = upgraded[1]
                    inliers = upgraded[2]
            anchors = _sample_anchor_points(src_all[inliers])
            return SubmapEdge(
                dst_submap=sub_a.submap_index,
                src_submap=sub_b.submap_index,
                rel_dst_from_src=cand,
                weight=min(10.0, max(1.0, float(np.sum(inliers)) / 120.0)),
                inlier_count=int(np.sum(inliers)),
                is_loop=False,
                rel_sl4_dst_from_src=sl4_cand,
                anchor_points_src=anchors,
            )

    fallback = _pose_fallback_sim3(shared_pairs, src_all, dst_all)
    anchors = _sample_anchor_points(src_all) if len(src_all) > 0 else None
    return SubmapEdge(
        dst_submap=sub_a.submap_index,
        src_submap=sub_b.submap_index,
        rel_dst_from_src=fallback,
        weight=1.0,
        inlier_count=len(shared_pairs),
        is_loop=False,
        rel_sl4_dst_from_src=None,
        anchor_points_src=anchors,
    )


def estimate_overlap_sim3_edge(
    sub_a: SubmapResult,
    sub_b: SubmapResult,
) -> SubmapEdge | None:
    """Backward-compatible wrapper returning relative submap overlap edge."""
    return estimate_overlap_edge(sub_a, sub_b, use_sl4=False)


def _canonical_edge_anchors() -> np.ndarray:
    """Fallback 3D probe cube when an edge has no attached scene anchor points."""
    return np.array(
        [
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [-1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, -1.0, 3.0],
            [1.0, -1.0, 3.0],
            [-1.0, 1.0, 3.0],
            [1.0, 1.0, 3.0],
        ],
        dtype=np.float64,
    )


def optimize_submap_pose_graph_sl4(
    num_submaps: int,
    initial_transforms: Sequence[HomographySL4],
    edges: Sequence[SubmapEdge],
) -> tuple[HomographySL4, ...]:
    """Optimize global SL(4) submap homographies H_k using point-transfer pose-graph residuals."""
    if num_submaps <= 1 or len(edges) <= num_submaps - 1:
        return tuple(initial_transforms)

    edge_probes: list[tuple[SubmapEdge, HomographySL4, np.ndarray, np.ndarray]] = []
    all_probe_world: list[np.ndarray] = []
    for edge in edges:
        rel_h = edge.rel_sl4_dst_from_src or edge.rel_dst_from_src.to_sl4()
        anchors_src = (
            edge.anchor_points_src
            if edge.anchor_points_src is not None and len(edge.anchor_points_src) >= 4
            else _canonical_edge_anchors()
        )
        anchors_dst = rel_h.transform_points(anchors_src)
        all_probe_world.append(initial_transforms[edge.src_submap].transform_points(anchors_src))
        all_probe_world.append(initial_transforms[edge.dst_submap].transform_points(anchors_dst))
        edge_probes.append((edge, rel_h, anchors_src, anchors_dst))

    world_pts = np.concatenate(all_probe_world, axis=0)
    span = max(float(np.linalg.norm(np.ptp(world_pts, axis=0))), 1.0)
    x0 = np.zeros((num_submaps - 1) * 15, dtype=np.float64)

    def _unpack(x: np.ndarray) -> list[HomographySL4]:
        out = [initial_transforms[0]]
        for idx in range(num_submaps - 1):
            delta = HomographySL4.exp_tangent(x[idx * 15 : (idx + 1) * 15])
            out.append(initial_transforms[idx + 1].compose(delta))
        return out

    def _residuals(x: np.ndarray) -> np.ndarray:
        try:
            transforms = _unpack(x)
        except ReconstructionError:
            return np.full(sum(len(p[2]) * 3 for p in edge_probes) + (num_submaps - 1) * 3, 1e3)
        res_blocks: list[np.ndarray] = []
        for edge, _rel_h, pts_src, pts_dst in edge_probes:
            t_dst = transforms[edge.dst_submap]
            t_src = transforms[edge.src_submap]
            if not (_is_valid_sl4_for_points(t_src, pts_src) and _is_valid_sl4_for_points(t_dst, pts_dst)):
                res_blocks.append(np.full(len(pts_src) * 3, 50.0, dtype=np.float64))
                continue
            p_via_dst = t_dst.transform_points(pts_dst)
            p_via_src = t_src.transform_points(pts_src)
            scale_wt = math.sqrt(max(edge.weight, 0.1))
            loop_boost = 1.35 if edge.is_loop else 1.0
            res_blocks.append(((p_via_dst - p_via_src) / span).reshape(-1) * (scale_wt * loop_boost))
        # Soft regularization on projective tail delta to keep unexcited DoF well-conditioned.
        tail_deltas = x.reshape(num_submaps - 1, 15)[:, 9:12]
        res_blocks.append((0.05 * tail_deltas).reshape(-1))
        return np.concatenate(res_blocks, axis=0)

    solved = least_squares(
        _residuals,
        x0,
        method="trf",
        loss="soft_l1",
        f_scale=0.05,
        max_nfev=80,
    )
    if not solved.success and solved.cost > 1e6:
        return tuple(initial_transforms)
    try:
        return tuple(_unpack(solved.x))
    except ReconstructionError:
        return tuple(initial_transforms)


def optimize_submap_pose_graph(
    num_submaps: int,
    initial_transforms: Sequence[Sim3Transform],
    edges: Sequence[SubmapEdge],
) -> tuple[Sim3Transform, ...]:
    """Optimize global Sim(3) transforms T_k mapping submap k -> global coordinate frame 0."""
    if num_submaps <= 1 or len(edges) <= num_submaps - 1:
        return tuple(initial_transforms)

    centers = [t.translation for t in initial_transforms]
    span = max(float(np.linalg.norm(np.ptp(np.stack(centers, axis=0), axis=0))), 1.0)
    x0 = np.concatenate([t.to_tangent() for t in initial_transforms[1:]], axis=0)

    def _unpack(x: np.ndarray) -> list[Sim3Transform]:
        out = [initial_transforms[0]]
        for idx in range(num_submaps - 1):
            out.append(Sim3Transform.from_tangent(x[idx * 7 : (idx + 1) * 7]))
        return out

    def _residuals(x: np.ndarray) -> np.ndarray:
        transforms = _unpack(x)
        res_blocks: list[np.ndarray] = []
        for edge in edges:
            t_dst = transforms[edge.dst_submap]
            t_src = transforms[edge.src_submap]
            # Measured edge: T_dst * rel_dst_from_src ~= T_src
            pred_src = t_dst.compose(edge.rel_dst_from_src)
            err_tf = t_src.inverse().compose(pred_src)
            tang = err_tf.to_tangent()
            tang[:3] /= span
            scale_wt = math.sqrt(max(edge.weight, 0.1))
            loop_boost = 1.35 if edge.is_loop else 1.0
            res_blocks.append(tang * (scale_wt * loop_boost))
        return np.concatenate(res_blocks, axis=0)

    solved = least_squares(
        _residuals,
        x0,
        method="trf",
        loss="soft_l1",
        f_scale=0.05,
        max_nfev=80,
    )
    if not solved.success and solved.cost > 1e6:
        return tuple(initial_transforms)
    return tuple(_unpack(solved.x))


@dataclass(frozen=True)
class _KeyframeFeatures:
    frame_index: int
    keypoints_cv: np.ndarray
    descriptors: np.ndarray
    pts_3d: np.ndarray
    depths: np.ndarray
    confs: np.ndarray
    thumb: np.ndarray


def _sample_kf_world_and_depth(
    kf: KeyframeReconstructionData,
    fx: float,
    fy: float,
) -> tuple[np.ndarray, float, float, bool] | None:
    """Sample continuous 3D world coordinate and camera depth at OpenCV subpixel (fx, fy)."""
    h, w = kf.depth.shape
    col = int(round(fx))
    row = int(round(fy))
    if col < 1 or col >= w - 1 or row < 1 or row >= h - 1:
        return None
    d_val = float(kf.depth[row, col])
    c_val = float(kf.confidence[row, col])
    if (
        not math.isfinite(d_val)
        or d_val <= 1e-4
        or not math.isfinite(c_val)
        or c_val < 0.05
    ):
        return None

    patch = kf.depth[row - 1 : row + 2, col - 1 : col + 2]
    valid_patch = patch[np.isfinite(patch) & (patch > 1e-4)]
    if valid_patch.size != 9 or float(valid_patch.max() - valid_patch.min()) > 0.10 * d_val:
        return None

    x0 = max(0, min(w - 2, int(math.floor(fx))))
    y0 = max(0, min(h - 2, int(math.floor(fy))))
    x1 = x0 + 1
    y1 = y0 + 1
    wx = max(0.0, min(1.0, fx - x0))
    wy = max(0.0, min(1.0, fy - y0))

    weights = np.array(
        [(1.0 - wx) * (1.0 - wy), wx * (1.0 - wy), (1.0 - wx) * wy, wx * wy],
        dtype=np.float64,
    )
    corners = np.stack(
        [
            kf.points_world[y0, x0],
            kf.points_world[y0, x1],
            kf.points_world[y1, x0],
            kf.points_world[y1, x1],
        ],
        axis=0,
    ).astype(np.float64)
    depths = np.array(
        [
            kf.depth[y0, x0],
            kf.depth[y0, x1],
            kf.depth[y1, x0],
            kf.depth[y1, x1],
        ],
        dtype=np.float64,
    )
    if not (np.all(np.isfinite(corners)) and np.all(np.isfinite(depths)) and np.all(depths > 1e-4)):
        return None

    pt3 = weights @ corners
    depth_interp = float(weights @ depths)
    return pt3, depth_interp, c_val, True


def _extract_valid_keyframe_features(
    kf: KeyframeReconstructionData,
    detector: cv2.Feature2D,
) -> _KeyframeFeatures | None:
    gray = cv2.cvtColor(kf.rgb, cv2.COLOR_RGB2GRAY)
    thumb = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
    thumb_mean = float(thumb.mean())
    thumb_std = float(thumb.std())
    thumb_norm = (thumb - thumb_mean) / max(thumb_std, 1e-3)

    kps, desc = detector.detectAndCompute(gray, None)
    if not kps or desc is None or len(kps) < 8:
        return None

    pts_cv: list[list[float]] = []
    desc_rows: list[np.ndarray] = []
    pts3_list: list[np.ndarray] = []
    depth_list: list[float] = []
    conf_list: list[float] = []

    for i, kp in enumerate(kps):
        fx, fy = float(kp.pt[0]), float(kp.pt[1])
        sampled = _sample_kf_world_and_depth(kf, fx, fy)
        if sampled is None:
            continue
        p3, d_val, c_val, _ = sampled
        pts_cv.append([fx, fy])
        desc_rows.append(desc[i])
        pts3_list.append(p3)
        depth_list.append(d_val)
        conf_list.append(c_val)

    if len(pts_cv) < 8:
        return None
    return _KeyframeFeatures(
        frame_index=kf.frame_index,
        keypoints_cv=np.asarray(pts_cv, dtype=np.float64),
        descriptors=np.asarray(desc_rows),
        pts_3d=np.asarray(pts3_list, dtype=np.float64),
        depths=np.asarray(depth_list, dtype=np.float64),
        confs=np.asarray(conf_list, dtype=np.float64),
        thumb=thumb_norm,
    )


def _match_feature_descriptors(
    feat_a: _KeyframeFeatures,
    feat_b: _KeyframeFeatures,
    *,
    is_binary: bool,
) -> list[tuple[int, int]]:
    if len(feat_a.descriptors) < 8 or len(feat_b.descriptors) < 8:
        return []
    norm = cv2.NORM_HAMMING if is_binary else cv2.NORM_L2
    matcher = cv2.BFMatcher(norm, crossCheck=False)
    knn_ab = matcher.knnMatch(feat_a.descriptors, feat_b.descriptors, k=2)
    knn_ba = matcher.knnMatch(feat_b.descriptors, feat_a.descriptors, k=2)

    best_ba: dict[int, int] = {}
    for pair in knn_ba:
        if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
            best_ba[pair[0].queryIdx] = pair[0].trainIdx
        elif len(pair) == 1:
            best_ba[pair[0].queryIdx] = pair[0].trainIdx

    matches: list[tuple[int, int]] = []
    for pair in knn_ab:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance and best_ba.get(m.trainIdx) == m.queryIdx:
            matches.append((m.queryIdx, m.trainIdx))
    if len(matches) < 12:
        return []

    pts_a = feat_a.keypoints_cv[[ia for ia, _ in matches]]
    pts_b = feat_b.keypoints_cv[[ib for _, ib in matches]]
    _mat, mask = cv2.findFundamentalMat(pts_a, pts_b, cv2.FM_RANSAC, 2.5, 0.99)
    if mask is None:
        return []
    mask_flat = mask.reshape(-1) > 0
    return [pair for pair, keep in zip(matches, mask_flat) if keep]


def _create_feature_detector() -> tuple[cv2.Feature2D, bool]:
    if hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(nfeatures=650), False
    return cv2.ORB_create(nfeatures=650), True


def _detect_loop_edges(
    aligned_submaps: Sequence[SubmapResult],
    *,
    use_sl4: bool = True,
) -> list[SubmapEdge]:
    if len(aligned_submaps) < 3:
        return []
    detector, is_binary = _create_feature_detector()
    feat_cache: dict[tuple[int, int], _KeyframeFeatures | None] = {}

    def _get_feat(sub_idx: int, kf: KeyframeReconstructionData) -> _KeyframeFeatures | None:
        key = (sub_idx, kf.frame_index)
        if key not in feat_cache:
            feat_cache[key] = _extract_valid_keyframe_features(kf, detector)
        return feat_cache[key]

    loop_edges: list[SubmapEdge] = []
    for dst_sub in range(len(aligned_submaps)):
        for src_sub in range(dst_sub + 2, len(aligned_submaps)):
            best_edge: SubmapEdge | None = None
            for kf_a in aligned_submaps[dst_sub].keyframes:
                fa = _get_feat(dst_sub, kf_a)
                if fa is None:
                    continue
                for kf_b in aligned_submaps[src_sub].keyframes:
                    if kf_a.frame_index == kf_b.frame_index:
                        continue
                    fb = _get_feat(src_sub, kf_b)
                    if fb is None:
                        continue
                    thumb_corr = float(np.mean(fa.thumb * fb.thumb))
                    if thumb_corr < 0.45:
                        continue
                    matches = _match_feature_descriptors(fa, fb, is_binary=is_binary)
                    if len(matches) < 20:
                        continue
                    pts3_a = fa.pts_3d[[ia for ia, _ in matches]]
                    pts3_b = fb.pts_3d[[ib for _, ib in matches]]
                    wts = np.minimum(
                        fa.confs[[ia for ia, _ in matches]],
                        fb.confs[[ib for _, ib in matches]],
                    )
                    sim_out = estimate_sim3_ransac(pts3_b, pts3_a, weights=wts, min_inliers=16)
                    if sim_out is None:
                        continue
                    rel_sim3, inliers, _med = sim_out
                    sl4_rel: HomographySL4 | None = None
                    if use_sl4:
                        upgraded = estimate_sl4_ransac(
                            pts3_b,
                            pts3_a,
                            weights=wts,
                            min_inliers=16,
                            base_sim3_result=sim_out,
                        )
                        if upgraded is not None:
                            sl4_rel = upgraded[1]
                            inliers = upgraded[2]
                    inlier_count = int(np.sum(inliers))
                    if best_edge is None or inlier_count > best_edge.inlier_count:
                        best_edge = SubmapEdge(
                            dst_submap=dst_sub,
                            src_submap=src_sub,
                            rel_dst_from_src=rel_sim3,
                            weight=min(6.0, max(1.0, inlier_count / 30.0)),
                            inlier_count=inlier_count,
                            is_loop=True,
                            rel_sl4_dst_from_src=sl4_rel,
                            anchor_points_src=_sample_anchor_points(pts3_b[inliers]),
                        )
            if best_edge is not None:
                loop_edges.append(best_edge)
    return loop_edges


def _merge_overlapping_keyframes(
    aligned_submaps: Sequence[SubmapResult],
) -> tuple[tuple[KeyframeReconstructionData, ...], tuple[ReconstructionFramePose, ...]]:
    grouped_kfs: dict[int, list[KeyframeReconstructionData]] = {}
    grouped_poses: dict[int, list[ReconstructionFramePose]] = {}
    for sub in aligned_submaps:
        for kf, pose in zip(sub.keyframes, sub.poses):
            grouped_kfs.setdefault(kf.frame_index, []).append(kf)
            grouped_poses.setdefault(kf.frame_index, []).append(pose)

    merged_kfs: list[KeyframeReconstructionData] = []
    merged_poses: list[ReconstructionFramePose] = []

    for frame_idx in sorted(grouped_kfs):
        kfs = grouped_kfs[frame_idx]
        poses = grouped_poses[frame_idx]
        if len(kfs) == 1:
            merged_kfs.append(kfs[0])
            merged_poses.append(poses[0])
            continue

        weights = np.array(
            [max(float(np.mean(kf.confidence)), 1e-3) for kf in kfs],
            dtype=np.float64,
        )
        weights /= float(np.sum(weights))

        k_sum = np.zeros((3, 3), dtype=np.float64)
        rot_list = [kf.camera_to_world[:3, :3] for kf in kfs]
        trans_sum = np.zeros(3, dtype=np.float64)
        for wt, kf in zip(weights, kfs):
            k_sum += wt * kf.intrinsics.matrix.astype(np.float64)
            trans_sum += wt * kf.camera_to_world[:3, 3].astype(np.float64)
        k_sum[2, :] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        merged_intrinsics = CameraIntrinsics(k_sum.astype(np.float32))

        merged_c2w = np.eye(4, dtype=np.float32)
        merged_c2w[:3, :3] = _average_rotations(rot_list).astype(np.float32)
        merged_c2w[:3, 3] = trans_sum.astype(np.float32)
        merged_w2c = c2w_to_w2c(merged_c2w)

        base = kfs[0]
        h, w = base.depth.shape
        depths = []
        confs = []
        for kf in kfs:
            if kf.depth.shape == (h, w):
                depths.append(kf.depth.astype(np.float32))
                confs.append(kf.confidence.astype(np.float32))
            else:
                depths.append(cv2.resize(kf.depth, (w, h), interpolation=cv2.INTER_NEAREST))
                confs.append(cv2.resize(kf.confidence, (w, h), interpolation=cv2.INTER_NEAREST))

        depth_stack = np.stack(depths, axis=0)
        conf_stack = np.stack(confs, axis=0)
        best_idx = np.argmax(conf_stack, axis=0)
        best_depth = np.take_along_axis(depth_stack, best_idx[None, ...], axis=0)[0]
        best_conf = np.take_along_axis(conf_stack, best_idx[None, ...], axis=0)[0]

        valid_stack = np.isfinite(depth_stack) & (depth_stack > 1e-4)
        agree_mask = valid_stack & (
            np.abs(depth_stack - best_depth[None, ...]) <= 0.08 * np.maximum(best_depth[None, ...], 1e-3)
        )
        w_blend = np.where(agree_mask, np.maximum(conf_stack, 1e-4), 0.0)
        w_sum = np.sum(w_blend, axis=0)
        merged_depth = np.where(
            w_sum > 0.0,
            np.sum(w_blend * np.where(agree_mask, depth_stack, 0.0), axis=0) / np.maximum(w_sum, 1e-6),
            best_depth,
        ).astype(np.float32)
        merged_conf = best_conf.astype(np.float32)
        merged_world = unproject_depth_to_world(merged_depth, merged_intrinsics, merged_c2w)

        merged_kfs.append(
            replace(
                base,
                depth=merged_depth,
                confidence=merged_conf,
                points_world=merged_world,
                intrinsics=merged_intrinsics,
                camera_to_world=merged_c2w,
            )
        )
        merged_poses.append(
            replace(
                poses[0],
                camera_to_world=merged_c2w,
                world_to_camera=merged_w2c,
                intrinsics=merged_intrinsics,
                confidence=float(np.mean(merged_conf)) if merged_conf.size > 0 else poses[0].confidence,
            )
        )

    return tuple(merged_kfs), tuple(merged_poses)


def optimize_keyframes_bundle_adjustment(
    keyframes: Sequence[KeyframeReconstructionData],
    poses: Sequence[ReconstructionFramePose],
    *,
    max_tracks: int = 550,
    max_nfev: int = 65,
) -> tuple[
    tuple[KeyframeReconstructionData, ...],
    tuple[ReconstructionFramePose, ...],
    int,
    bool,
    float | None,
]:
    """Refine global keyframe SE(3) poses and sparse 3D landmarks with depth-consistent BA."""
    if len(keyframes) < 2:
        return tuple(keyframes), tuple(poses), 0, False, None

    kf_list = list(keyframes)
    pose_list = list(poses)
    num_kfs = len(kf_list)
    detector, is_binary = _create_feature_detector()
    feats = [_extract_valid_keyframe_features(kf, detector) for kf in kf_list]

    # Build sparse correspondence graph across consecutive neighbors and visual revisits.
    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def _find(node: tuple[int, int]) -> tuple[int, int]:
        while parent.get(node, node) != node:
            parent[node] = parent.get(parent[node], parent[node])
            node = parent[node]
        return node

    def _union(a: tuple[int, int], b: tuple[int, int]) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    pair_candidates: set[tuple[int, int]] = set()
    for i in range(num_kfs):
        if i + 1 < num_kfs:
            pair_candidates.add((i, i + 1))
        if i + 2 < num_kfs:
            pair_candidates.add((i, i + 2))
        fi = feats[i]
        if fi is None:
            continue
        for j in range(i + 3, num_kfs):
            fj = feats[j]
            if fj is None:
                continue
            if float(np.mean(fi.thumb * fj.thumb)) >= 0.45:
                pair_candidates.add((i, j))

    for i, j in sorted(pair_candidates):
        fi, fj = feats[i], feats[j]
        if fi is None or fj is None:
            continue
        matched = _match_feature_descriptors(fi, fj, is_binary=is_binary)
        for ia, ib in matched:
            d_pair = max(0.5 * (float(fi.depths[ia]) + float(fj.depths[ib])), 0.1)
            if float(np.linalg.norm(fi.pts_3d[ia] - fj.pts_3d[ib])) > max(0.20 * d_pair, 0.25):
                continue
            na, nb = (i, ia), (j, ib)
            parent.setdefault(na, na)
            parent.setdefault(nb, nb)
            _union(na, nb)

    clusters: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for node in parent:
        clusters.setdefault(_find(node), []).append(node)

    # Reject tracks with duplicate observations inside the same keyframe and compute initial 3D points.
    raw_tracks: list[tuple[np.ndarray, list[tuple[int, float, float, float, float]]]] = []
    k_px_list = [
        kf.intrinsics.to_pixel_matrix(kf.depth.shape[1], kf.depth.shape[0]).astype(np.float64)
        for kf in kf_list
    ]
    w2c_init = [c2w_to_w2c(kf.camera_to_world).astype(np.float64) for kf in kf_list]

    for nodes in clusters.values():
        per_kf: dict[int, int] = {}
        duplicate = False
        for kf_i, feat_i in nodes:
            if kf_i in per_kf:
                duplicate = True
                break
            per_kf[kf_i] = feat_i
        if duplicate or len(per_kf) < 2:
            continue

        obs_pts3 = np.stack([feats[kf_i].pts_3d[feat_i] for kf_i, feat_i in per_kf.items()], axis=0)  # type: ignore[union-attr]
        pt3_init = np.median(obs_pts3, axis=0)
        mean_d_track = max(
            float(np.median([feats[kf_i].depths[feat_i] for kf_i, feat_i in per_kf.items()])),  # type: ignore[union-attr]
            0.1,
        )
        max_3d_spread = max(0.15 * mean_d_track, 0.15)
        obs_list: list[tuple[int, float, float, float, float]] = []
        ok_obs = 0
        for kf_i, feat_i in sorted(per_kf.items()):
            f_obj = feats[kf_i]
            assert f_obj is not None
            if float(np.linalg.norm(f_obj.pts_3d[feat_i] - pt3_init)) > max_3d_spread:
                continue
            uv_cv = f_obj.keypoints_cv[feat_i]
            u_obs = float(uv_cv[0] + 0.5)
            v_obs = float(uv_cv[1] + 0.5)
            d_obs = float(f_obj.depths[feat_i])
            conf_obs = float(f_obj.confs[feat_i])
            p_cam = w2c_init[kf_i][:3, :3] @ pt3_init + w2c_init[kf_i][:3, 3]
            if p_cam[2] <= 0.05:
                continue
            k_px = k_px_list[kf_i]
            u_p = k_px[0, 0] * (p_cam[0] / p_cam[2]) + k_px[0, 2]
            v_p = k_px[1, 1] * (p_cam[1] / p_cam[2]) + k_px[1, 2]
            if math.hypot(u_p - u_obs, v_p - v_obs) <= 10.0:
                obs_list.append((kf_i, u_obs, v_obs, d_obs, conf_obs))
                ok_obs += 1
        if ok_obs >= 2:
            raw_tracks.append((pt3_init, obs_list))

    if len(raw_tracks) < 12:
        return tuple(kf_list), tuple(pose_list), len(raw_tracks), False, None

    raw_tracks.sort(key=lambda item: len(item[1]), reverse=True)
    tracks = raw_tracks[:max_tracks]
    num_pts = len(tracks)

    obs_cam: list[int] = []
    obs_pt: list[int] = []
    obs_uv: list[list[float]] = []
    obs_d: list[float] = []
    obs_w: list[float] = []

    for pt_idx, (_p3, obs_list) in enumerate(tracks):
        for kf_i, u_obs, v_obs, d_obs, conf_obs in obs_list:
            obs_cam.append(kf_i)
            obs_pt.append(pt_idx)
            obs_uv.append([u_obs, v_obs])
            obs_d.append(d_obs)
            obs_w.append(max(0.25, min(1.0, conf_obs)))

    obs_cam_arr = np.asarray(obs_cam, dtype=np.int32)
    obs_pt_arr = np.asarray(obs_pt, dtype=np.int32)
    obs_uv_arr = np.asarray(obs_uv, dtype=np.float64)
    obs_d_arr = np.asarray(obs_d, dtype=np.float64)
    obs_w_arr = np.asarray(obs_w, dtype=np.float64)
    obs_sqrt_w = np.sqrt(obs_w_arr)

    k_arr = np.stack(k_px_list, axis=0)
    r_init = np.stack([w[:3, :3] for w in w2c_init], axis=0)
    t_init = np.stack([w[:3, 3] for w in w2c_init], axis=0)
    scene_depth = max(float(np.median(obs_d_arr)), 0.5)

    # Parameterize all N cameras symmetrically with soft gauge regularization (frame 0 anchored 2x tighter)
    # so detector noise on frame 0 cannot pivot the entire trajectory as a cantilever lever arm.
    n_cam_vars = num_kfs * 6
    n_obs = len(obs_cam_arr)
    n_res = n_obs * 4 + num_kfs * 6
    n_vars = n_cam_vars + num_pts * 3

    sparsity = lil_matrix((n_res, n_vars), dtype=int)
    for m in range(n_obs):
        c_i = int(obs_cam_arr[m])
        p_i = int(obs_pt_arr[m])
        pt_col = n_cam_vars + p_i * 3
        cam_col = c_i * 6
        row_u = m * 4
        sparsity[row_u : row_u + 4, pt_col : pt_col + 3] = 1
        sparsity[row_u : row_u + 4, cam_col : cam_col + 6] = 1
    reg_start = n_obs * 4
    for c_i in range(num_kfs):
        cam_col = c_i * 6
        row_reg = reg_start + c_i * 6
        sparsity[row_reg : row_reg + 6, cam_col : cam_col + 6] = 1

    x0 = np.concatenate(
        [
            np.zeros(n_cam_vars, dtype=np.float64),
            np.stack([p3 for p3, _ in tracks], axis=0).reshape(-1),
        ]
    )

    def _unpack_cams(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cam_deltas = x[:n_cam_vars].reshape(num_kfs, 6)
        delta_rots = Rotation.from_rotvec(cam_deltas[:, :3]).as_matrix()
        r_mats = np.einsum("nij,njk->nik", delta_rots, r_init)
        t_vecs = t_init + cam_deltas[:, 3:]
        return r_mats, t_vecs

    def _compute_reproj(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r_mats, t_vecs = _unpack_cams(x)
        pts3 = x[n_cam_vars:].reshape(num_pts, 3)
        r_obs = r_mats[obs_cam_arr]
        t_obs = t_vecs[obs_cam_arr]
        p_obs = pts3[obs_pt_arr]
        p_cam = np.einsum("nij,nj->ni", r_obs, p_obs) + t_obs
        z = p_cam[:, 2]
        z_safe = np.maximum(z, 0.05)
        k_obs = k_arr[obs_cam_arr]
        u_proj = k_obs[:, 0, 0] * (p_cam[:, 0] / z_safe) + k_obs[:, 0, 1] * (p_cam[:, 1] / z_safe) + k_obs[:, 0, 2]
        v_proj = k_obs[:, 1, 1] * (p_cam[:, 1] / z_safe) + k_obs[:, 1, 2]
        uv_proj = np.stack([u_proj, v_proj], axis=1)
        return uv_proj, z

    def _residuals(x: np.ndarray) -> np.ndarray:
        uv_proj, z = _compute_reproj(x)
        z_safe = np.maximum(z, 0.05)
        reproj_err = (uv_proj - obs_uv_arr) * obs_sqrt_w[:, None]
        depth_prior = 0.65 * obs_sqrt_w * np.log(z_safe / np.maximum(obs_d_arr, 0.05))
        neg_z_barrier = 40.0 * np.maximum(0.0, 0.05 - z)
        obs_block = np.column_stack(
            [reproj_err[:, 0], reproj_err[:, 1], depth_prior, neg_z_barrier]
        ).reshape(-1)

        cam_deltas = x[:n_cam_vars].reshape(num_kfs, 6)
        cam_reg_scales = np.ones((num_kfs, 1), dtype=np.float64)
        cam_reg_scales[0, 0] = 2.0
        reg_rot = 2.0 * cam_reg_scales * cam_deltas[:, :3]
        reg_trans = (2.0 / scene_depth) * cam_reg_scales * cam_deltas[:, 3:]
        reg_block = np.concatenate([reg_rot, reg_trans], axis=1).reshape(-1)
        return np.concatenate([obs_block, reg_block], axis=0)

    uv_before, _z_before = _compute_reproj(x0)
    median_before = float(np.median(np.linalg.norm(uv_before - obs_uv_arr, axis=1)))
    if not math.isfinite(median_before):
        return tuple(kf_list), tuple(pose_list), num_pts, False, None
    if median_before <= 0.35:
        return tuple(kf_list), tuple(pose_list), num_pts, False, round(median_before, 4)

    solved = least_squares(
        _residuals,
        x0,
        method="trf",
        jac="2-point",
        jac_sparsity=sparsity,
        loss="soft_l1",
        f_scale=2.0,
        max_nfev=max_nfev,
    )

    uv_after, z_after = _compute_reproj(solved.x)
    reproj_dists = np.linalg.norm(uv_after - obs_uv_arr, axis=1)
    median_after = float(np.median(reproj_dists))
    if (
        not math.isfinite(median_after)
        or median_after > max(1.5, median_before * 0.96)
        or (median_before <= 1.5 and median_after > median_before * 0.98)
    ):
        return tuple(kf_list), tuple(pose_list), num_pts, False, round(median_before, 4)

    r_opt, t_opt = _unpack_cams(solved.x)
    updated_kfs: list[KeyframeReconstructionData] = []
    updated_poses: list[ReconstructionFramePose] = []

    for i, (kf, pose) in enumerate(zip(kf_list, pose_list)):
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = r_opt[i].astype(np.float32)
        w2c[:3, 3] = t_opt[i].astype(np.float32)
        c2w = w2c_to_c2w(w2c)

        rot_shift = _rotation_angle_deg(c2w[:3, :3], kf.camera_to_world[:3, :3])
        if rot_shift > 25.0:
            return tuple(kf_list), tuple(pose_list), num_pts, False, round(median_before, 4)

        mask_i = (obs_cam_arr == i) & (z_after > 0.05) & (reproj_dists < 4.0)
        depth_i = kf.depth
        if int(np.sum(mask_i)) >= 12:
            ratio = float(np.median(z_after[mask_i] / np.maximum(obs_d_arr[mask_i], 1e-4)))
            if math.isfinite(ratio) and 0.75 <= ratio <= 1.35:
                depth_i = (kf.depth * np.float32(ratio)).astype(np.float32)

        frame_err = float(np.median(reproj_dists[obs_cam_arr == i])) if np.any(obs_cam_arr == i) else median_after
        points_world_i = unproject_depth_to_world(depth_i, kf.intrinsics, c2w)
        updated_kfs.append(
            replace(
                kf,
                depth=depth_i,
                points_world=points_world_i,
                camera_to_world=c2w,
            )
        )
        updated_poses.append(
            replace(
                pose,
                camera_to_world=c2w,
                world_to_camera=w2c,
                median_reprojection_error_px=round(frame_err, 4),
            )
        )

    return tuple(updated_kfs), tuple(updated_poses), num_pts, True, round(median_after, 4)


def merge_aligned_submaps(
    submaps: Sequence[SubmapResult],
    *,
    enable_bundle_adjustment: bool = True,
    use_sl4: bool = True,
) -> SubmapMergeResult:
    """Align overlapping submaps via SL(4)/Sim(3) pose graph + loop closure and refine with sparse BA."""
    if not submaps:
        raise ReconstructionError("At least one submap is required to merge.")
    if len(submaps) == 1:
        sub0 = submaps[0]
        return SubmapMergeResult(
            keyframes=sub0.keyframes,
            poses=sub0.poses,
            submap_transforms=(Sim3Transform.identity(),),
            loop_edge_count=0,
            ba_track_count=0,
            ba_applied=False,
            mean_reprojection_error_px=None,
            sl4_transforms=(HomographySL4.identity(),),
            alignment_group="sl4" if use_sl4 else "sim3",
        )

    ordered = sorted(submaps, key=lambda s: s.submap_index)
    chained_sim3: list[Sim3Transform] = [Sim3Transform.identity()]
    chained_sl4: list[HomographySL4] = [HomographySL4.identity()]
    seq_edges: list[SubmapEdge] = []

    for idx in range(1, len(ordered)):
        edge = estimate_overlap_edge(ordered[idx - 1], ordered[idx], use_sl4=use_sl4)
        if edge is None:
            raise ReconstructionError(
                f"Submaps {idx - 1} and {idx} do not share an overlapping keyframe."
            )
        seq_edges.append(edge)
        chained_sim3.append(chained_sim3[idx - 1].compose(edge.rel_dst_from_src))
        rel_h = edge.rel_sl4_dst_from_src or edge.rel_dst_from_src.to_sl4()
        chained_sl4.append(chained_sl4[idx - 1].compose(rel_h))

    if use_sl4:
        aligned_initial = [
            _apply_sl4_to_submap(sub, sl4, sim3)
            for sub, sl4, sim3 in zip(ordered, chained_sl4, chained_sim3)
        ]
    else:
        aligned_initial = [_apply_sim3_to_submap(sub, sim3) for sub, sim3 in zip(ordered, chained_sim3)]

    loop_edges = _detect_loop_edges(aligned_initial, use_sl4=use_sl4)
    if loop_edges:
        all_edges = list(seq_edges)
        for le in loop_edges:
            local_sim3 = chained_sim3[le.dst_submap].inverse().compose(
                le.rel_dst_from_src.compose(chained_sim3[le.src_submap])
            )
            le_rel_sl4 = le.rel_sl4_dst_from_src or le.rel_dst_from_src.to_sl4()
            local_sl4 = chained_sl4[le.dst_submap].inverse().compose(
                le_rel_sl4.compose(chained_sl4[le.src_submap])
            )
            local_anchors = (
                chained_sl4[le.src_submap].inverse().transform_points(le.anchor_points_src)
                if le.anchor_points_src is not None and len(le.anchor_points_src) > 0
                else None
            )
            all_edges.append(
                replace(
                    le,
                    rel_dst_from_src=local_sim3,
                    rel_sl4_dst_from_src=local_sl4,
                    anchor_points_src=local_anchors,
                )
            )
        global_sim3 = optimize_submap_pose_graph(len(ordered), chained_sim3, all_edges)
        global_sl4 = (
            optimize_submap_pose_graph_sl4(len(ordered), chained_sl4, all_edges)
            if use_sl4
            else tuple(t.to_sl4() for t in global_sim3)
        )
    else:
        global_sim3 = tuple(chained_sim3)
        global_sl4 = tuple(chained_sl4)

    if use_sl4:
        aligned_submaps = tuple(
            _apply_sl4_to_submap(sub, sl4, sim3)
            for sub, sl4, sim3 in zip(ordered, global_sl4, global_sim3)
        )
    else:
        aligned_submaps = tuple(
            _apply_sim3_to_submap(sub, sim3)
            for sub, sim3 in zip(ordered, global_sim3)
        )
    merged_kfs, merged_poses = _merge_overlapping_keyframes(aligned_submaps)

    if enable_bundle_adjustment:
        ba_kfs, ba_poses, track_count, ba_applied, reproj_err = optimize_keyframes_bundle_adjustment(
            merged_kfs,
            merged_poses,
        )
    else:
        ba_kfs, ba_poses, track_count, ba_applied, reproj_err = (
            merged_kfs,
            merged_poses,
            0,
            False,
            None,
        )

    return SubmapMergeResult(
        keyframes=ba_kfs,
        poses=ba_poses,
        submap_transforms=global_sim3,
        loop_edge_count=len(loop_edges),
        ba_track_count=track_count,
        ba_applied=ba_applied,
        mean_reprojection_error_px=reproj_err,
        sl4_transforms=global_sl4,
        alignment_group="sl4" if use_sl4 else "sim3",
    )


def _apply_sim3_to_submap(submap: SubmapResult, sim3: Sim3Transform) -> SubmapResult:
    if (
        abs(sim3.scale - 1.0) <= 1e-7
        and np.allclose(sim3.rotation, np.eye(3), atol=1e-7)
        and np.allclose(sim3.translation, 0.0, atol=1e-7)
    ):
        return submap

    new_kfs: list[KeyframeReconstructionData] = []
    new_poses: list[ReconstructionFramePose] = []
    scale_f32 = np.float32(sim3.scale)

    for kf, pose in zip(submap.keyframes, submap.poses):
        c2w = sim3.transform_c2w(kf.camera_to_world)
        w2c = c2w_to_w2c(c2w)
        depth = (kf.depth * scale_f32).astype(np.float32)
        points_world = unproject_depth_to_world(depth, kf.intrinsics, c2w)
        new_kfs.append(
            replace(
                kf,
                depth=depth,
                points_world=points_world,
                camera_to_world=c2w,
            )
        )
        new_poses.append(
            replace(
                pose,
                camera_to_world=c2w,
                world_to_camera=w2c,
            )
        )

    return SubmapResult(
        submap_index=submap.submap_index,
        keyframes=tuple(new_kfs),
        poses=tuple(new_poses),
    )


def _apply_sl4_to_submap(
    submap: SubmapResult,
    sl4: HomographySL4,
    fallback_sim3: Sim3Transform,
) -> SubmapResult:
    """Apply an SL(4) world homography consistently across points, cameras, intrinsics, and depths."""
    if np.allclose(sl4.matrix, np.eye(4), atol=1e-7):
        return submap
    if float(np.linalg.norm(sl4.matrix[3, :3])) <= 1e-7 and abs(float(sl4.matrix[3, 3])) > 1e-6:
        # Pure similarity/affine tail: check if matrix matches Sim(3) fast-path cleanly.
        m = sl4.matrix / sl4.matrix[3, 3]
        s_cubed = float(np.linalg.det(m[:3, :3]))
        if s_cubed > 1e-9:
            s = s_cubed ** (1.0 / 3.0)
            rot = m[:3, :3] / s
            if np.allclose(rot.T @ rot, np.eye(3), atol=1e-5):
                return _apply_sim3_to_submap(
                    submap,
                    Sim3Transform(scale=s, rotation=rot, translation=m[:3, 3]),
                )

    new_kfs: list[KeyframeReconstructionData] = []
    new_poses: list[ReconstructionFramePose] = []

    for kf, pose in zip(submap.keyframes, submap.poses):
        h, w = kf.depth.shape
        c2w_new, intr_new, ok = sl4.transform_camera_and_intrinsics(
            kf.camera_to_world,
            kf.intrinsics,
            w,
            h,
        )
        if not ok:
            c2w_new = fallback_sim3.transform_c2w(kf.camera_to_world)
            w2c_new = c2w_to_w2c(c2w_new)
            depth_new = (kf.depth * np.float32(fallback_sim3.scale)).astype(np.float32)
            points_world_new = unproject_depth_to_world(depth_new, kf.intrinsics, c2w_new)
            intr_new = kf.intrinsics
        else:
            w2c_new = c2w_to_w2c(c2w_new)
            valid = np.isfinite(kf.depth) & (kf.depth > 1e-4) & np.all(np.isfinite(kf.points_world), axis=-1)
            depth_new = np.zeros_like(kf.depth, dtype=np.float32)
            if np.any(valid):
                pts_loc = kf.points_world[valid]
                denoms = sl4.denominators(pts_loc)
                med_den = float(np.median(denoms))
                sign = 1.0 if med_den >= 0.0 else -1.0
                pos_den = (denoms * sign) > 1e-5 * max(abs(med_den), 1.0)
                if np.any(pos_den):
                    pts_glob = sl4.transform_points(pts_loc[pos_den])
                    w2c_f = w2c_new.astype(np.float64)
                    z_new = (pts_glob @ w2c_f[2, :3]) + w2c_f[2, 3]
                    z_vals = np.where(np.isfinite(z_new) & (z_new > 1e-4), z_new, 0.0).astype(np.float32)
                    depth_sub = np.zeros((len(pts_loc),), dtype=np.float32)
                    depth_sub[pos_den] = z_vals
                    depth_new[valid] = depth_sub
            points_world_new = unproject_depth_to_world(depth_new, intr_new, c2w_new)

        new_kfs.append(
            replace(
                kf,
                depth=depth_new,
                points_world=points_world_new,
                intrinsics=intr_new,
                camera_to_world=c2w_new,
            )
        )
        new_poses.append(
            replace(
                pose,
                camera_to_world=c2w_new,
                world_to_camera=w2c_new,
                intrinsics=intr_new,
            )
        )

    return SubmapResult(
        submap_index=submap.submap_index,
        keyframes=tuple(new_kfs),
        poses=tuple(new_poses),
    )
