from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Literal

import cv2
import numpy as np

from app.geometry.intrinsics import CameraIntrinsics
from app.reconstruction.conventions import c2w_to_w2c, slerp_c2w_poses, w2c_to_c2w
from app.reconstruction.models import ReconstructionError, ReconstructionFramePose
from app.reconstruction.point_tracker import PointTrackResult

SurfaceTrackMode = Literal["static_stabilize", "dynamic_object"]


@dataclass(frozen=True)
class SurfaceTrackResult:
    track_id: str
    mode: SurfaceTrackMode
    tracker_used: str
    anchor_frame_index: int
    frame_indices: tuple[int, ...]
    matrices_world: np.ndarray
    confidences: np.ndarray
    inlier_counts: np.ndarray
    mean_inliers: float


def _rotation_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    rel = np.asarray(rot_a, dtype=np.float64).T @ np.asarray(rot_b, dtype=np.float64)
    cos_v = max(-1.0, min(1.0, 0.5 * (float(np.trace(rel)) - 1.0)))
    return math.degrees(math.acos(cos_v))


def _average_rotations(rotations: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    mat_sum = np.zeros((3, 3), dtype=np.float64)
    for rot, wt in zip(rotations, weights):
        mat_sum += float(wt) * np.asarray(rot, dtype=np.float64)
    u, _s, vt = np.linalg.svd(mat_sum)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def _estimate_se3_kabsch(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray | None:
    """Compute rigid SE(3) matrix mapping dst = R @ src + t via weighted SVD."""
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
        w = np.where(np.isfinite(weights[finite]) & (weights[finite] > 0.0), weights[finite], 0.0)
    sum_w = float(np.sum(w))
    if sum_w <= 1e-12:
        return None
    wn = w / sum_w

    mu_s = np.sum(src * wn[:, None], axis=0)
    mu_d = np.sum(dst * wn[:, None], axis=0)
    x = src - mu_s
    y = dst - mu_d
    cov = (y * wn[:, None]).T @ x
    u, _s, vt = np.linalg.svd(cov)
    sign_det = -1.0 if np.linalg.det(u) * np.linalg.det(vt) < 0.0 else 1.0
    rot = u @ np.diag([1.0, 1.0, sign_det]) @ vt
    trans = mu_d - rot @ mu_s

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = trans
    return mat if np.all(np.isfinite(mat)) else None


def _estimate_se3_ransac(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    *,
    min_inliers: int = 4,
    max_trials: int = 120,
    seed: int = 17,
) -> tuple[np.ndarray, int, float] | None:
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if len(src) < max(3, min_inliers):
        return None

    med = np.median(dst, axis=0)
    spread = max(float(np.percentile(np.linalg.norm(dst - med, axis=1), 75)), 0.05)
    thresh = max(0.06 * spread, 0.025)
    rng = np.random.default_rng(seed)
    sample_n = min(4, len(src))

    best_mat: np.ndarray | None = None
    best_inliers: np.ndarray | None = None
    best_score = -1.0

    for _ in range(max_trials):
        idx = rng.choice(len(src), size=sample_n, replace=False)
        cand = _estimate_se3_kabsch(src[idx], dst[idx])
        if cand is None:
            continue
        pred = src @ cand[:3, :3].T + cand[:3, 3]
        errs = np.linalg.norm(pred - dst, axis=1)
        inliers = errs <= thresh
        cnt = int(np.sum(inliers))
        if cnt < min_inliers:
            continue
        score = float(np.sum(1.0 - errs[inliers] / (2.0 * thresh)))
        if score > best_score:
            best_score = score
            best_inliers = inliers
            best_mat = cand

    if best_mat is None or best_inliers is None:
        return None

    inliers = best_inliers
    refined = best_mat
    for _ in range(3):
        if int(np.sum(inliers)) < min_inliers:
            break
        pred = src[inliers] @ refined[:3, :3].T + refined[:3, 3]
        res = np.linalg.norm(pred - dst[inliers], axis=1)
        huber = np.where(res <= thresh, 1.0, thresh / np.maximum(res, 1e-6))
        cand_ref = _estimate_se3_kabsch(src[inliers], dst[inliers], weights=huber)
        if cand_ref is None:
            break
        refined = cand_ref
    final_errs = np.linalg.norm((src[inliers] @ refined[:3, :3].T + refined[:3, 3]) - dst[inliers], axis=1)
    return refined.astype(np.float32), int(np.sum(inliers)), float(np.median(final_errs))


def _solve_pnp_from_guess(
    pts_3d_world: np.ndarray,
    uv_norm: np.ndarray,
    w2c_guess: np.ndarray,
    intrinsics: CameraIntrinsics,
    width: int,
    height: int,
    *,
    reproj_threshold_px: float = 2.5,
) -> tuple[np.ndarray, int, float] | None:
    if len(pts_3d_world) < 4:
        return None

    pts_3d = np.asarray(pts_3d_world, dtype=np.float64).reshape(-1, 1, 3)
    pts_2d = np.column_stack(
        [
            uv_norm[:, 0].astype(np.float64) * float(width),
            uv_norm[:, 1].astype(np.float64) * float(height),
        ]
    ).reshape(-1, 1, 2)
    k_px = intrinsics.to_pixel_matrix(width, height).astype(np.float64)

    rvec_init, _ = cv2.Rodrigues(np.asarray(w2c_guess[:3, :3], dtype=np.float64))
    tvec_init = np.asarray(w2c_guess[:3, 3], dtype=np.float64).reshape(3, 1)

    if len(pts_3d_world) >= 5:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            objectPoints=pts_3d,
            imagePoints=pts_2d,
            cameraMatrix=k_px,
            distCoeffs=None,
            rvec=rvec_init.copy(),
            tvec=tvec_init.copy(),
            useExtrinsicGuess=True,
            iterationsCount=120,
            reprojectionError=reproj_threshold_px,
            confidence=0.99,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok or inliers is None or len(inliers) < 4:
            return None
        inlier_idx = inliers.reshape(-1)
    else:
        ok, rvec, tvec = cv2.solvePnP(
            objectPoints=pts_3d,
            imagePoints=pts_2d,
            cameraMatrix=k_px,
            distCoeffs=None,
            rvec=rvec_init.copy(),
            tvec=tvec_init.copy(),
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return None
        inlier_idx = np.arange(len(pts_3d_world))

    inlier_3d = pts_3d[inlier_idx]
    inlier_2d = pts_2d[inlier_idx]
    rvec_ref, tvec_ref = cv2.solvePnPRefineLM(
        objectPoints=inlier_3d,
        imagePoints=inlier_2d,
        cameraMatrix=k_px,
        distCoeffs=None,
        rvec=rvec,
        tvec=tvec,
    )
    projected, _ = cv2.projectPoints(inlier_3d, rvec_ref, tvec_ref, k_px, None)
    errs = np.linalg.norm(projected.reshape(-1, 2) - inlier_2d.reshape(-1, 2), axis=1)
    med_err = float(np.median(errs))
    if not math.isfinite(med_err) or med_err > reproj_threshold_px * 1.4:
        return None

    rot_w2c, _ = cv2.Rodrigues(rvec_ref)
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = rot_w2c.astype(np.float32)
    w2c[:3, 3] = tvec_ref.reshape(3).astype(np.float32)
    return w2c, int(len(inlier_idx)), med_err


def _interpolate_missing_world_matrices(
    matrices: list[np.ndarray],
    valid_flags: list[bool],
    *,
    smooth_static: bool,
) -> np.ndarray:
    num = len(matrices)
    out = [m.copy() for m in matrices]

    valid_positions = [i for i, ok in enumerate(valid_flags) if ok]
    if not valid_positions:
        return np.stack([np.eye(4, dtype=np.float32) for _ in range(num)], axis=0)

    first_valid = valid_positions[0]
    for i in range(0, first_valid):
        out[i] = out[first_valid].copy()
    last_valid = valid_positions[-1]
    for i in range(last_valid + 1, num):
        out[i] = out[last_valid].copy()

    for left, right in zip(valid_positions, valid_positions[1:]):
        gap = right - left
        if gap <= 1:
            continue
        for mid in range(left + 1, right):
            alpha = (mid - left) / float(gap)
            out[mid] = slerp_c2w_poses(out[left], out[right], alpha)

    if not smooth_static or num < 3:
        return np.stack(out, axis=0).astype(np.float32)

    smoothed: list[np.ndarray] = []
    for i in range(num):
        if not valid_flags[i]:
            smoothed.append(out[i])
            continue
        neighbors = [j for j in (i - 1, i, i + 1) if 0 <= j < num]
        wts = [0.25 if j != i else 0.5 for j in neighbors]
        rot = _average_rotations([out[j][:3, :3] for j in neighbors], wts)
        trans = sum(w * out[j][:3, 3].astype(np.float64) for w, j in zip(wts, neighbors))
        mat = np.eye(4, dtype=np.float32)
        mat[:3, :3] = rot.astype(np.float32)
        mat[:3, 3] = trans.astype(np.float32)
        smoothed.append(mat)
    return np.stack(smoothed, axis=0).astype(np.float32)


def _sample_depth_at_norm_uv(
    depth_map: np.ndarray,
    u_norm: float,
    v_norm: float,
) -> float | None:
    h, w = depth_map.shape
    fx = u_norm * float(w) - 0.5
    fy = v_norm * float(h) - 0.5
    col = int(round(fx))
    row = int(round(fy))
    if col < 0 or col >= w or row < 0 or row >= h:
        return None
    val = float(depth_map[row, col])
    if not math.isfinite(val) or val <= 1e-4:
        return None
    return val


def compute_static_surface_stabilization(
    *,
    track_id: str,
    anchor_pos: int,
    poses: Sequence[ReconstructionFramePose],
    world_points_3d: np.ndarray,
    track_result: PointTrackResult,
    frame_width: int,
    frame_height: int,
) -> SurfaceTrackResult:
    """Compute per-frame residual world transform M_t correcting 1-3px camera jitter on rigid surfaces."""
    num_frames = len(poses)
    if num_frames != len(track_result.frame_indices):
        raise ReconstructionError("Pose count does not match tracked frame count.")

    pts3 = np.asarray(world_points_3d, dtype=np.float64).reshape(-1, 3)
    if len(pts3) < 4:
        raise ReconstructionError("At least 4 valid 3D anchor points are required for stabilization.")

    anchor_pose = poses[anchor_pos]
    anchor_depth = float(
        np.median(
            np.linalg.norm(
                pts3 - anchor_pose.camera_to_world[:3, 3].astype(np.float64),
                axis=1,
            )
        )
    )
    max_shift = max(0.20 * anchor_depth, 0.25)

    matrices: list[np.ndarray] = [np.eye(4, dtype=np.float32) for _ in range(num_frames)]
    valid_flags = [False] * num_frames
    confidences = np.zeros((num_frames,), dtype=np.float32)
    inliers_arr = np.zeros((num_frames,), dtype=np.int32)

    valid_flags[anchor_pos] = True
    confidences[anchor_pos] = 1.0
    inliers_arr[anchor_pos] = len(pts3)

    for t_i, pose in enumerate(poses):
        if t_i == anchor_pos or pose.provenance == "invalid":
            continue
        vis_t = track_result.visibility[t_i] >= 0.45
        uv_t = track_result.tracks_norm[t_i]
        in_bounds = (
            vis_t
            & (uv_t[:, 0] >= 0.0)
            & (uv_t[:, 0] <= 1.0)
            & (uv_t[:, 1] >= 0.0)
            & (uv_t[:, 1] <= 1.0)
        )
        if int(np.sum(in_bounds)) < 4:
            continue

        solved = _solve_pnp_from_guess(
            pts3[in_bounds],
            uv_t[in_bounds],
            pose.world_to_camera,
            pose.intrinsics,
            frame_width,
            frame_height,
            reproj_threshold_px=2.5,
        )
        if solved is None:
            continue

        w2c_refined, inlier_cnt, med_err = solved
        c2w_refined = w2c_to_c2w(w2c_refined)
        rot_diff = _rotation_angle_deg(c2w_refined[:3, :3], pose.camera_to_world[:3, :3])
        trans_diff = float(np.linalg.norm(c2w_refined[:3, 3] - pose.camera_to_world[:3, 3]))
        if rot_diff > 12.0 or trans_diff > max_shift:
            continue

        # Frame-t world vertex X' = c2w_t * w2c_refined * X projects through w2c_t identically
        # to how original X projects through w2c_refined.
        m_world = (pose.camera_to_world.astype(np.float64) @ w2c_refined.astype(np.float64)).astype(
            np.float32
        )
        matrices[t_i] = m_world
        valid_flags[t_i] = True
        inliers_arr[t_i] = inlier_cnt
        confidences[t_i] = round(
            float(np.clip(min(1.0, inlier_cnt / max(len(pts3) * 0.6, 4.0)) * (1.0 - med_err / 4.0), 0.25, 0.99)),
            4,
        )

    final_matrices = _interpolate_missing_world_matrices(
        matrices,
        valid_flags,
        smooth_static=False,
    )
    final_matrices[anchor_pos] = np.eye(4, dtype=np.float32)
    tracked_inliers = inliers_arr[valid_flags]
    mean_inl = float(np.mean(tracked_inliers)) if len(tracked_inliers) > 0 else 0.0

    return SurfaceTrackResult(
        track_id=track_id,
        mode="static_stabilize",
        tracker_used=track_result.backend_used,
        anchor_frame_index=poses[anchor_pos].frame_index,
        frame_indices=track_result.frame_indices,
        matrices_world=final_matrices,
        confidences=confidences,
        inlier_counts=inliers_arr,
        mean_inliers=round(mean_inl, 2),
    )


def track_dynamic_rigid_object(
    *,
    track_id: str,
    anchor_pos: int,
    poses: Sequence[ReconstructionFramePose],
    object_points_world_t0: np.ndarray,
    track_result: PointTrackResult,
    frame_width: int,
    frame_height: int,
    frame_depths: dict[int, tuple[np.ndarray, CameraIntrinsics]] | None = None,
) -> SurfaceTrackResult:
    """Estimate per-frame rigid SE(3) object motion M_obj(t) via 3D SE(3) RANSAC + temporal PnP."""
    num_frames = len(poses)
    if num_frames != len(track_result.frame_indices):
        raise ReconstructionError("Pose count does not match tracked frame count.")

    pts_obj = np.asarray(object_points_world_t0, dtype=np.float64).reshape(-1, 3)
    if len(pts_obj) < 4:
        raise ReconstructionError("At least 4 valid 3D points are required to track a dynamic object.")

    matrices: list[np.ndarray] = [np.eye(4, dtype=np.float32) for _ in range(num_frames)]
    valid_flags = [False] * num_frames
    confidences = np.zeros((num_frames,), dtype=np.float32)
    inliers_arr = np.zeros((num_frames,), dtype=np.int32)

    valid_flags[anchor_pos] = True
    confidences[anchor_pos] = 1.0
    inliers_arr[anchor_pos] = len(pts_obj)

    def _sweep(indices: Sequence[int]) -> None:
        prev_m_obj = np.eye(4, dtype=np.float64)
        for t_i in indices:
            pose = poses[t_i]
            if pose.provenance == "invalid":
                continue

            vis_t = track_result.visibility[t_i] >= 0.45
            uv_t = track_result.tracks_norm[t_i]
            in_bounds = (
                vis_t
                & (uv_t[:, 0] >= 0.0)
                & (uv_t[:, 0] <= 1.0)
                & (uv_t[:, 1] >= 0.0)
                & (uv_t[:, 1] <= 1.0)
            )
            if int(np.sum(in_bounds)) < 4:
                continue

            active_idx = np.flatnonzero(in_bounds)
            m_est: np.ndarray | None = None
            inl_cnt = 0
            score = 0.0

            # Use 3D SE(3) RANSAC directly when an aligned frame depth map is available.
            if frame_depths is not None and pose.frame_index in frame_depths:
                d_map, d_intr = frame_depths[pose.frame_index]
                src_list: list[np.ndarray] = []
                dst_list: list[np.ndarray] = []
                for k_idx in active_idx:
                    d_val = _sample_depth_at_norm_uv(
                        d_map,
                        float(uv_t[k_idx, 0]),
                        float(uv_t[k_idx, 1]),
                    )
                    if d_val is None:
                        continue
                    ray = d_intr.unproject(
                        float(uv_t[k_idx, 0]) * float(d_map.shape[1]),
                        float(uv_t[k_idx, 1]) * float(d_map.shape[0]),
                        d_val,
                        d_map.shape[1],
                        d_map.shape[0],
                    ).astype(np.float64)
                    pt_w = pose.camera_to_world[:3, :3].astype(np.float64) @ ray + pose.camera_to_world[:3, 3].astype(np.float64)
                    src_list.append(pts_obj[k_idx])
                    dst_list.append(pt_w)

                if len(src_list) >= 4:
                    se3_res = _estimate_se3_ransac(
                        np.stack(src_list, axis=0),
                        np.stack(dst_list, axis=0),
                        min_inliers=4,
                    )
                    if se3_res is not None:
                        m_est = se3_res[0].astype(np.float64)
                        inl_cnt = se3_res[1]
                        score = max(0.35, 1.0 - se3_res[2] * 2.0)

            # Temporal PnP tracking recovers full 6-DoF rigid object motion on frames without dense depth.
            if m_est is None:
                # Predict w2c_rel_t = w2c_t @ prev_m_obj as warm start for smooth motion continuity.
                w2c_guess = pose.world_to_camera.astype(np.float64) @ prev_m_obj
                solved = _solve_pnp_from_guess(
                    pts_obj[active_idx],
                    uv_t[active_idx],
                    w2c_guess,
                    pose.intrinsics,
                    frame_width,
                    frame_height,
                    reproj_threshold_px=3.5,
                )
                if solved is not None:
                    w2c_rel, inl_cnt, med_err = solved
                    m_est = pose.camera_to_world.astype(np.float64) @ w2c_rel.astype(np.float64)
                    score = max(0.25, 1.0 - med_err / 5.0)

            if m_est is None:
                continue

            if _rotation_angle_deg(m_est[:3, :3], prev_m_obj[:3, :3]) > 45.0:
                continue

            prev_m_obj = m_est
            matrices[t_i] = m_est.astype(np.float32)
            valid_flags[t_i] = True
            inliers_arr[t_i] = inl_cnt
            inlier_frac = min(1.0, inl_cnt / max(len(pts_obj) * 0.5, 4.0))
            confidences[t_i] = round(float(np.clip(score * inlier_frac, 0.25, 0.99)), 4)

    if anchor_pos < num_frames - 1:
        _sweep(range(anchor_pos + 1, num_frames))
    if anchor_pos > 0:
        _sweep(range(anchor_pos - 1, -1, -1))

    final_matrices = _interpolate_missing_world_matrices(
        matrices,
        valid_flags,
        smooth_static=False,
    )
    tracked_inliers = inliers_arr[valid_flags]
    mean_inl = float(np.mean(tracked_inliers)) if len(tracked_inliers) > 0 else 0.0

    return SurfaceTrackResult(
        track_id=track_id,
        mode="dynamic_object",
        tracker_used=track_result.backend_used,
        anchor_frame_index=poses[anchor_pos].frame_index,
        frame_indices=track_result.frame_indices,
        matrices_world=final_matrices,
        confidences=confidences,
        inlier_counts=inliers_arr,
        mean_inliers=round(mean_inl, 2),
    )


def sample_surface_anchor_world_grid(
    *,
    world_position: Sequence[float],
    axis_u: Sequence[float],
    axis_v: Sequence[float],
    offset_u: float,
    offset_v: float,
    width_world: float,
    height_world: float,
    rotation_rad: float,
    anchor_pose: ReconstructionFramePose,
    anchor_depth_map: np.ndarray | None = None,
    grid_size: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a (N, 3) 3D surface grid and matching (N, 2) normalized anchor image coordinates."""
    origin = np.asarray(world_position, dtype=np.float64)
    au = np.asarray(axis_u, dtype=np.float64)
    av = np.asarray(axis_v, dtype=np.float64)
    cos_r = math.cos(rotation_rad)
    sin_r = math.sin(rotation_rad)
    hw = max(1e-4, float(width_world) * 0.5)
    hh = max(1e-4, float(height_world) * 0.5)

    # Expand sampling slightly beyond strict artwork quad so surrounding surface texture anchors PnP cleanly.
    extent_scale = 1.25
    pts_w: list[np.ndarray] = []
    uvs: list[list[float]] = []
    w2c = anchor_pose.world_to_camera.astype(np.float64)
    intr = anchor_pose.intrinsics

    coords = np.linspace(-1.0, 1.0, max(3, grid_size))
    for vy in coords:
        for ux in coords:
            lx = ux * hw * extent_scale
            ly = vy * hh * extent_scale
            u_local = float(offset_u) + lx * cos_r - ly * sin_r
            v_local = float(offset_v) + lx * sin_r + ly * cos_r
            pw = origin + u_local * au + v_local * av
            p_cam = w2c[:3, :3] @ pw + w2c[:3, 3]
            if p_cam[2] <= 0.05:
                continue
            uv_px = intr.project(p_cam.astype(np.float32), 1000, 1000)
            un = float(uv_px[0] / 1000.0)
            vn = float(uv_px[1] / 1000.0)
            if un < 0.02 or un > 0.98 or vn < 0.02 or vn > 0.98:
                continue
            if anchor_depth_map is not None:
                d_sample = _sample_depth_at_norm_uv(anchor_depth_map, un, vn)
                if d_sample is not None and abs(d_sample - float(p_cam[2])) <= 0.15 * float(p_cam[2]):
                    ray = intr.unproject(
                        un * float(anchor_depth_map.shape[1]),
                        vn * float(anchor_depth_map.shape[0]),
                        d_sample,
                        anchor_depth_map.shape[1],
                        anchor_depth_map.shape[0],
                    ).astype(np.float64)
                    pw = (
                        anchor_pose.camera_to_world[:3, :3].astype(np.float64) @ ray
                        + anchor_pose.camera_to_world[:3, 3].astype(np.float64)
                    )
            pts_w.append(pw)
            uvs.append([un, vn])

    if len(pts_w) < 4:
        raise ReconstructionError(
            "Surface anchor lies partially outside camera bounds at the selected anchor frame."
        )
    return np.stack(pts_w, axis=0).astype(np.float64), np.asarray(uvs, dtype=np.float32)
