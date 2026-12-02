from collections import deque
from collections.abc import Iterable, Sequence
import math

import cv2
import numpy as np

from app.reconstruction.conventions import (
    c2w_to_w2c,
    slerp_c2w_poses,
    w2c_to_c2w,
)
from app.reconstruction.models import (
    KeyframeReconstructionData,
    ReconstructionFramePose,
)
from app.video.models import VideoFrameInfo


def interpolate_camera_trajectory(
    frames: Sequence[VideoFrameInfo],
    keyframe_poses: Sequence[ReconstructionFramePose],
) -> tuple[ReconstructionFramePose, ...]:
    """Build per-frame poses over the full timeline using SLERP + center linear interpolation."""
    if not frames or not keyframe_poses:
        return ()

    valid_poses = [p for p in keyframe_poses if p.provenance != "invalid"]
    pool = valid_poses if valid_poses else list(keyframe_poses)
    pose_by_index = {p.frame_index: p for p in pool}
    anchor_pool = [p for p in pool if p.is_keyframe] or pool
    sorted_kfs = sorted(anchor_pool, key=lambda p: p.frame_index)
    kf_indices = [kf.frame_index for kf in sorted_kfs]

    result: list[ReconstructionFramePose] = []
    right_pos = 0

    for frame in frames:
        exact = pose_by_index.get(frame.index)
        if exact is not None:
            result.append(
                ReconstructionFramePose(
                    frame_index=exact.frame_index,
                    timestamp_sec=frame.timestamp_sec,
                    is_keyframe=exact.is_keyframe,
                    provenance=(
                        "measured"
                        if exact.is_keyframe and exact.provenance == "invalid"
                        else exact.provenance
                    ),
                    camera_to_world=exact.camera_to_world.copy(),
                    world_to_camera=exact.world_to_camera.copy(),
                    intrinsics=exact.intrinsics,
                    confidence=exact.confidence,
                    tracked_inliers=exact.tracked_inliers,
                    median_reprojection_error_px=exact.median_reprojection_error_px,
                )
            )
            continue

        while right_pos < len(sorted_kfs) and kf_indices[right_pos] < frame.index:
            right_pos += 1

        if right_pos == 0:
            anchor = sorted_kfs[0]
            result.append(
                ReconstructionFramePose(
                    frame_index=frame.index,
                    timestamp_sec=frame.timestamp_sec,
                    is_keyframe=False,
                    provenance="interpolated",
                    camera_to_world=anchor.camera_to_world.copy(),
                    world_to_camera=anchor.world_to_camera.copy(),
                    intrinsics=anchor.intrinsics,
                    confidence=max(0.1, round(anchor.confidence * 0.5, 4)),
                )
            )
            continue

        if right_pos >= len(sorted_kfs):
            anchor = sorted_kfs[-1]
            result.append(
                ReconstructionFramePose(
                    frame_index=frame.index,
                    timestamp_sec=frame.timestamp_sec,
                    is_keyframe=False,
                    provenance="interpolated",
                    camera_to_world=anchor.camera_to_world.copy(),
                    world_to_camera=anchor.world_to_camera.copy(),
                    intrinsics=anchor.intrinsics,
                    confidence=max(0.1, round(anchor.confidence * 0.5, 4)),
                )
            )
            continue

        left_kf = sorted_kfs[right_pos - 1]
        right_kf = sorted_kfs[right_pos]
        dt = right_kf.timestamp_sec - left_kf.timestamp_sec
        if dt > 1e-6:
            alpha = (frame.timestamp_sec - left_kf.timestamp_sec) / dt
        else:
            span = max(1, right_kf.frame_index - left_kf.frame_index)
            alpha = (frame.index - left_kf.frame_index) / span
        alpha = float(np.clip(alpha, 0.0, 1.0))

        c2w = slerp_c2w_poses(left_kf.camera_to_world, right_kf.camera_to_world, alpha)
        w2c = c2w_to_w2c(c2w)
        k_interp = (
            (1.0 - alpha) * left_kf.intrinsics.matrix
            + alpha * right_kf.intrinsics.matrix
        ).astype(np.float32)
        intrinsics = type(left_kf.intrinsics)(matrix=k_interp)
        conf = max(0.15, round(min(left_kf.confidence, right_kf.confidence) * 0.65, 4))

        result.append(
            ReconstructionFramePose(
                frame_index=frame.index,
                timestamp_sec=frame.timestamp_sec,
                is_keyframe=False,
                provenance="interpolated",
                camera_to_world=c2w,
                world_to_camera=w2c,
                intrinsics=intrinsics,
                confidence=conf,
            )
        )

    return tuple(result)


def _rotation_angle_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    trace = float(np.trace(r_a.T @ r_b))
    cos_theta = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    return math.degrees(math.acos(cos_theta))


def _sample_world_point(
    kf_data: KeyframeReconstructionData,
    x: float,
    y: float,
    depth_val: float,
) -> np.ndarray | None:
    """Bilinearly interpolate a continuous 3D point when all four neighbors sit on the same surface."""
    h, w = kf_data.depth.shape
    x_clamped = max(0.0, min(float(w - 1), x))
    y_clamped = max(0.0, min(float(h - 1), y))
    x0 = int(math.floor(x_clamped))
    y0 = int(math.floor(y_clamped))
    x1 = min(w - 1, x0 + 1)
    y1 = min(h - 1, y0 + 1)
    wx = x_clamped - x0
    wy = y_clamped - y0

    depths = np.array(
        [
            kf_data.depth[y0, x0],
            kf_data.depth[y0, x1],
            kf_data.depth[y1, x0],
            kf_data.depth[y1, x1],
        ],
        dtype=np.float64,
    )
    corners = np.stack(
        [
            kf_data.points_world[y0, x0],
            kf_data.points_world[y0, x1],
            kf_data.points_world[y1, x0],
            kf_data.points_world[y1, x1],
        ],
        axis=0,
    ).astype(np.float64)

    if np.all(np.isfinite(depths)) and np.all(depths > 1e-4) and np.all(np.isfinite(corners)):
        if float(depths.max() - depths.min()) <= 0.10 * depth_val:
            weights = np.array(
                [(1.0 - wx) * (1.0 - wy), wx * (1.0 - wy), (1.0 - wx) * wy, wx * wy],
                dtype=np.float64,
            )
            return weights @ corners

    row = int(round(y_clamped))
    col = int(round(x_clamped))
    pt3 = kf_data.points_world[row, col].astype(np.float64)
    return pt3 if np.all(np.isfinite(pt3)) else None


def _seed_keyframe_tracks(
    gray_kf: np.ndarray,
    kf_data: KeyframeReconstructionData,
    *,
    max_corners: int = 512,
    min_confidence: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect spatially stratified corners + textured grid samples grounded on valid keyframe 3D points."""
    h, w = kf_data.depth.shape
    raw_points: list[tuple[float, float]] = []

    # Stratified 4x4 tiling keeps tracks distributed across walls, floors, and foreground edges.
    grid_rows, grid_cols = 4, 4
    per_tile = max(24, max_corners // (grid_rows * grid_cols))
    tile_h = max(1, h // grid_rows)
    tile_w = max(1, w // grid_cols)
    for gy in range(grid_rows):
        y0 = gy * tile_h
        y1 = h if gy == grid_rows - 1 else (gy + 1) * tile_h
        for gx in range(grid_cols):
            x0 = gx * tile_w
            x1 = w if gx == grid_cols - 1 else (gx + 1) * tile_w
            roi = gray_kf[y0:y1, x0:x1]
            if roi.size < 64:
                continue
            tile_corners = cv2.goodFeaturesToTrack(
                roi,
                maxCorners=per_tile,
                qualityLevel=0.008,
                minDistance=5,
                blockSize=5,
            )
            if tile_corners is not None:
                for pt in tile_corners.reshape(-1, 2):
                    raw_points.append((float(pt[0]) + x0, float(pt[1]) + y0))

    # Top up low-corner smooth surfaces with gradient-verified dense grid anchors.
    if len(raw_points) < max_corners // 2:
        gx_grad = cv2.Sobel(gray_kf, cv2.CV_32F, 1, 0, ksize=3)
        gy_grad = cv2.Sobel(gray_kf, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.hypot(gx_grad, gy_grad)
        step = max(8, min(w, h) // 22)
        for row in range(step // 2, h - 2, step):
            for col in range(step // 2, w - 2, step):
                if float(grad_mag[row, col]) >= 12.0:
                    raw_points.append((float(col), float(row)))

    if not raw_points:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 3), dtype=np.float64)

    pts_arr = np.asarray(raw_points, dtype=np.float32).reshape(-1, 1, 2)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 16, 0.02)
    pts_refined = cv2.cornerSubPix(gray_kf, pts_arr, (3, 3), (-1, -1), criteria).reshape(-1, 2)

    preferred_conf = max(min_confidence, 0.15)
    candidates: list[tuple[list[float], np.ndarray, float, bool]] = []
    seen_cells: set[tuple[int, int]] = set()
    for x, y in pts_refined:
        fx = float(x)
        fy = float(y)
        col = int(round(fx))
        row = int(round(fy))
        if col < 1 or col >= w - 1 or row < 1 or row >= h - 1:
            continue
        cell = (row // 4, col // 4)
        if cell in seen_cells:
            continue
        depth_val = float(kf_data.depth[row, col])
        conf_val = float(kf_data.confidence[row, col])
        if not math.isfinite(depth_val) or depth_val <= 1e-4 or not math.isfinite(conf_val):
            continue
        if conf_val < min_confidence:
            continue

        pt3 = _sample_world_point(kf_data, fx, fy, depth_val)
        if pt3 is None:
            continue

        patch = kf_data.depth[row - 1 : row + 2, col - 1 : col + 2]
        valid_patch = patch[np.isfinite(patch) & (patch > 1e-4)]
        smooth = bool(
            valid_patch.size > 0
            and float(valid_patch.max() - valid_patch.min()) <= 0.12 * depth_val
        )
        seen_cells.add(cell)
        candidates.append(([fx, fy], pt3, conf_val, smooth))
        if len(candidates) >= max_corners:
            break

    strict = [(uv, p3) for uv, p3, conf, smooth in candidates if smooth and conf >= preferred_conf]
    if len(strict) >= 24:
        selected = strict
    else:
        conf_only = [(uv, p3) for uv, p3, conf, _ in candidates if conf >= preferred_conf]
        if len(conf_only) >= 16:
            selected = conf_only
        else:
            selected = [(uv, p3) for uv, p3, _, _ in candidates]

    if not selected:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 3), dtype=np.float64)
    return (
        np.asarray([uv for uv, _ in selected], dtype=np.float32),
        np.asarray([p3 for _, p3 in selected], dtype=np.float64),
    )


def _solve_pnp_pose(
    pts_3d: np.ndarray,
    pts_2d_cv: np.ndarray,
    baseline_pose: ReconstructionFramePose,
    map_width: int,
    map_height: int,
    *,
    max_center_deviation: float,
    max_rotation_deviation_deg: float,
) -> tuple[np.ndarray, np.ndarray, int, float] | None:
    if len(pts_3d) < 12:
        return None

    # OpenCV LK corner (col, row) corresponds to pixel-center coordinate (col + 0.5, row + 0.5).
    pts_2d_centered = np.asarray(pts_2d_cv, dtype=np.float64) + 0.5
    k_px = baseline_pose.intrinsics.to_pixel_matrix(map_width, map_height).astype(np.float64)

    ok = False
    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)
    inliers: np.ndarray | None = None
    for reproj_thresh in (2.0, 3.0):
        ok, rvec_try, tvec_try, inliers_try = cv2.solvePnPRansac(
            objectPoints=pts_3d.reshape(-1, 1, 3),
            imagePoints=pts_2d_centered.reshape(-1, 1, 2),
            cameraMatrix=k_px,
            distCoeffs=None,
            iterationsCount=200,
            reprojectionError=reproj_thresh,
            confidence=0.99,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if ok and inliers_try is not None and len(inliers_try) >= 12:
            rvec, tvec, inliers = rvec_try, tvec_try, inliers_try
            break

    if not ok or inliers is None or len(inliers) < 12:
        return None

    inlier_idx = inliers.reshape(-1)
    if len(inlier_idx) < max(12, int(0.25 * len(pts_3d))):
        return None

    inlier_3d = pts_3d[inlier_idx]
    inlier_2d = pts_2d_centered[inlier_idx]

    rvec_ref, tvec_ref = cv2.solvePnPRefineLM(
        objectPoints=inlier_3d.reshape(-1, 1, 3),
        imagePoints=inlier_2d.reshape(-1, 1, 2),
        cameraMatrix=k_px,
        distCoeffs=None,
        rvec=rvec,
        tvec=tvec,
    )
    rot_w2c, _ = cv2.Rodrigues(rvec_ref)
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = rot_w2c.astype(np.float32)
    w2c[:3, 3] = tvec_ref.reshape(3).astype(np.float32)
    c2w = w2c_to_c2w(w2c)

    projected, _ = cv2.projectPoints(
        inlier_3d.reshape(-1, 1, 3),
        rvec_ref,
        tvec_ref,
        k_px,
        None,
    )
    errors = np.linalg.norm(projected.reshape(-1, 2) - inlier_2d, axis=1)
    median_err = float(np.median(errors))
    if not math.isfinite(median_err) or median_err > 3.0:
        return None

    rot_diff = _rotation_angle_deg(c2w[:3, :3], baseline_pose.camera_to_world[:3, :3])
    center_diff = float(np.linalg.norm(c2w[:3, 3] - baseline_pose.camera_to_world[:3, 3]))
    if rot_diff > max_rotation_deviation_deg or center_diff > max_center_deviation:
        return None

    return c2w, w2c, int(len(inlier_idx)), median_err


def _track_lk_step(
    prev_gray: np.ndarray,
    prev_pts2d: np.ndarray,
    prev_pts3d: np.ndarray,
    next_gray: np.ndarray,
    map_w: int,
    map_h: int,
    max_fb_error_px: float,
    *,
    init_next_pts2d: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    if len(prev_pts2d) < 12:
        return None
    if float(np.std(next_gray)) < 1.5:
        return None

    prev_pts = prev_pts2d.reshape(-1, 1, 2).astype(np.float32)
    if init_next_pts2d is not None and len(init_next_pts2d) == len(prev_pts2d):
        init_arr = init_next_pts2d.reshape(-1, 1, 2).astype(np.float32)
        next_pts, fwd_status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            next_gray,
            prev_pts,
            init_arr,
            winSize=(21, 21),
            maxLevel=3,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        )
    else:
        next_pts, fwd_status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            next_gray,
            prev_pts,
            None,
            winSize=(21, 21),
            maxLevel=4,
        )
    if next_pts is None or fwd_status is None:
        return None

    back_pts, bwd_status, _ = cv2.calcOpticalFlowPyrLK(
        next_gray,
        prev_gray,
        next_pts,
        prev_pts.copy(),
        winSize=(21, 21),
        maxLevel=4,
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    )
    if back_pts is None or bwd_status is None:
        return None

    fb_err = np.linalg.norm(prev_pts.reshape(-1, 2) - back_pts.reshape(-1, 2), axis=1)
    in_bounds = (
        (next_pts[:, 0, 0] >= 0.0)
        & (next_pts[:, 0, 0] < map_w)
        & (next_pts[:, 0, 1] >= 0.0)
        & (next_pts[:, 0, 1] < map_h)
    )
    valid = (
        (fwd_status.reshape(-1) == 1)
        & (bwd_status.reshape(-1) == 1)
        & (fb_err <= max_fb_error_px)
        & in_bounds
    )
    if int(np.sum(valid)) < 12:
        return None
    return next_pts.reshape(-1, 2)[valid], prev_pts3d[valid]


def _replenish_tracks_via_projection(
    anchor_gray: np.ndarray,
    seed_pts2d: np.ndarray,
    seed_pts3d: np.ndarray,
    curr_gray: np.ndarray,
    pose_hint: ReconstructionFramePose,
    map_w: int,
    map_h: int,
    max_fb_error_px: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Re-anchor dropped tracks directly from the sharp keyframe using pose-guided LK flow."""
    if len(seed_pts3d) < 12 or float(np.std(curr_gray)) < 1.5:
        return None
    w2c = np.asarray(pose_hint.world_to_camera, dtype=np.float64)
    cam_pts = (w2c[:3, :3] @ seed_pts3d.T).T + w2c[:3, 3]
    z = cam_pts[:, 2]
    k_px = pose_hint.intrinsics.to_pixel_matrix(map_w, map_h).astype(np.float64)
    z_safe = np.where(z > 0.05, z, 1.0)
    xn = cam_pts[:, 0] / z_safe
    yn = cam_pts[:, 1] / z_safe
    # Subtract 0.5 to convert Inkray pixel-center projection back into OpenCV corner coordinates.
    u_cv = k_px[0, 0] * xn + k_px[0, 1] * yn + k_px[0, 2] - 0.5
    v_cv = k_px[1, 1] * yn + k_px[1, 2] - 0.5

    vis = (
        (z > 0.05)
        & (u_cv >= 2.0)
        & (u_cv < map_w - 2.0)
        & (v_cv >= 2.0)
        & (v_cv < map_h - 2.0)
    )
    if int(np.sum(vis)) < 12:
        return None
    return _track_lk_step(
        anchor_gray,
        seed_pts2d[vis],
        seed_pts3d[vis],
        curr_gray,
        map_w,
        map_h,
        max(max_fb_error_px, 2.0),
        init_next_pts2d=np.stack([u_cv[vis], v_cv[vis]], axis=1),
    )


def _merge_unique_tracks(
    base_2d: np.ndarray,
    base_3d: np.ndarray,
    extra_2d: np.ndarray,
    extra_3d: np.ndarray,
    *,
    min_sep_px: float = 4.0,
    max_total: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    if len(base_2d) == 0:
        return extra_2d[:max_total], extra_3d[:max_total]
    if len(extra_2d) == 0 or len(base_2d) >= max_total:
        return base_2d[:max_total], base_3d[:max_total]

    d2 = np.sum((extra_2d[:, None, :] - base_2d[None, :, :]) ** 2, axis=-1)
    keep = np.min(d2, axis=1) >= (min_sep_px * min_sep_px)
    if not np.any(keep):
        return base_2d, base_3d
    merged_2d = np.concatenate([base_2d, extra_2d[keep]], axis=0)[:max_total]
    merged_3d = np.concatenate([base_3d, extra_3d[keep]], axis=0)[:max_total]
    return merged_2d, merged_3d


def _track_sequence_from_anchor(
    anchor_gray: np.ndarray,
    anchor_kf: KeyframeReconstructionData,
    frames_in_order: Sequence[tuple[int, np.ndarray]],
    poses: Sequence[ReconstructionFramePose],
    pose_idx_by_frame: dict[int, int],
    *,
    map_w: int,
    map_h: int,
    max_fb_error_px: float,
    max_center_dev: float,
) -> dict[int, tuple[np.ndarray, np.ndarray, int, float]]:
    if not frames_in_order:
        return {}
    seed_pts2d, seed_pts3d = _seed_keyframe_tracks(anchor_gray, anchor_kf)
    if len(seed_pts2d) < 12:
        return {}

    pts2d = seed_pts2d
    pts3d = seed_pts3d
    prev_gray = anchor_gray
    last_good_pose: ReconstructionFramePose | None = None
    consecutive_misses = 0
    results: dict[int, tuple[np.ndarray, np.ndarray, int, float]] = {}

    for frame_index, gray in frames_in_order:
        pos = pose_idx_by_frame.get(frame_index)
        stepped = _track_lk_step(
            prev_gray,
            pts2d,
            pts3d,
            gray,
            map_w,
            map_h,
            max_fb_error_px,
        )

        # Replenish directly from the anchor keyframe when incremental flow decays or blanks out.
        if (stepped is None or len(stepped[0]) < 48) and float(np.std(gray)) >= 1.5:
            hint_pose = last_good_pose or (poses[pos] if pos is not None else None)
            if hint_pose is not None:
                repl = _replenish_tracks_via_projection(
                    anchor_gray,
                    seed_pts2d,
                    seed_pts3d,
                    gray,
                    hint_pose,
                    map_w,
                    map_h,
                    max_fb_error_px,
                )
                if repl is not None:
                    if stepped is None:
                        stepped = repl
                    else:
                        stepped = _merge_unique_tracks(stepped[0], stepped[1], repl[0], repl[1])

        if stepped is None:
            consecutive_misses += 1
            if consecutive_misses >= 3 and len(pts2d) < 12:
                break
            continue

        consecutive_misses = 0
        pts2d, pts3d = stepped
        prev_gray = gray

        if pos is None or poses[pos].is_keyframe:
            continue
        solved = _solve_pnp_pose(
            pts3d,
            pts2d,
            poses[pos],
            map_w,
            map_h,
            max_center_deviation=max_center_dev,
            max_rotation_deviation_deg=20.0,
        )
        if solved is not None:
            results[frame_index] = solved
            last_good_pose = ReconstructionFramePose(
                frame_index=frame_index,
                timestamp_sec=poses[pos].timestamp_sec,
                is_keyframe=False,
                provenance="tracked",
                camera_to_world=solved[0],
                world_to_camera=solved[1],
                intrinsics=poses[pos].intrinsics,
                confidence=poses[pos].confidence,
            )

    return results


def _build_tracked_pose(
    baseline: ReconstructionFramePose,
    c2w: np.ndarray,
    w2c: np.ndarray,
    inlier_count: int,
    median_err: float,
    anchor_conf: float,
) -> ReconstructionFramePose:
    inlier_ratio = min(1.0, inlier_count / 60.0)
    err_score = max(0.0, 1.0 - (median_err / 4.0))
    track_conf = round(
        float(np.clip(0.5 + 0.5 * (0.6 * inlier_ratio + 0.4 * err_score), 0.35, 0.98))
        * max(0.5, min(1.0, anchor_conf)),
        4,
    )
    return ReconstructionFramePose(
        frame_index=baseline.frame_index,
        timestamp_sec=baseline.timestamp_sec,
        is_keyframe=False,
        provenance="tracked",
        camera_to_world=c2w,
        world_to_camera=w2c,
        intrinsics=baseline.intrinsics,
        confidence=track_conf,
        tracked_inliers=inlier_count,
        median_reprojection_error_px=round(median_err, 4),
    )


_MAX_TRACKED_SIDE_FRAMES = 240


def _refine_bracket_interval(
    left_kf: tuple[KeyframeReconstructionData, np.ndarray] | None,
    right_kf: tuple[KeyframeReconstructionData, np.ndarray] | None,
    intermediate_frames: Sequence[tuple[int, np.ndarray]],
    poses: list[ReconstructionFramePose],
    pose_idx_by_frame: dict[int, int],
    *,
    map_w: int,
    map_h: int,
    max_fb_error_px: float,
    max_center_dev: float,
    tail_frames: Sequence[tuple[int, np.ndarray]] | None = None,
) -> None:
    if not intermediate_frames and not tail_frames:
        return

    fwd_map: dict[int, tuple[np.ndarray, np.ndarray, int, float]] = {}
    bwd_map: dict[int, tuple[np.ndarray, np.ndarray, int, float]] = {}
    left_conf = 1.0
    right_conf = 1.0
    bwd_source = tail_frames if tail_frames is not None else intermediate_frames
    all_frames = (
        list(intermediate_frames) + list(tail_frames)
        if tail_frames is not None
        else intermediate_frames
    )

    if left_kf is not None and intermediate_frames:
        kf_l, gray_l = left_kf
        left_conf = float(np.mean(kf_l.confidence)) if kf_l.confidence.size > 0 else 1.0
        fwd_map = _track_sequence_from_anchor(
            gray_l,
            kf_l,
            intermediate_frames,
            poses,
            pose_idx_by_frame,
            map_w=map_w,
            map_h=map_h,
            max_fb_error_px=max_fb_error_px,
            max_center_dev=max_center_dev,
        )

    if right_kf is not None and bwd_source:
        kf_r, gray_r = right_kf
        right_conf = float(np.mean(kf_r.confidence)) if kf_r.confidence.size > 0 else 1.0
        bwd_map = _track_sequence_from_anchor(
            gray_r,
            kf_r,
            list(reversed(bwd_source)),
            poses,
            pose_idx_by_frame,
            map_w=map_w,
            map_h=map_h,
            max_fb_error_px=max_fb_error_px,
            max_center_dev=max_center_dev,
        )

    has_bracket = left_kf is not None and right_kf is not None
    span = (
        float(max(1, right_kf[0].frame_index - left_kf[0].frame_index))
        if has_bracket
        else 1.0
    )

    for frame_index, _ in all_frames:
        pos = pose_idx_by_frame.get(frame_index)
        if pos is None or poses[pos].is_keyframe:
            continue
        fwd = fwd_map.get(frame_index)
        bwd = bwd_map.get(frame_index)
        if fwd is None and bwd is None:
            continue

        baseline = poses[pos]
        alpha = (
            float(np.clip((frame_index - left_kf[0].frame_index) / span, 0.0, 1.0))
            if has_bracket and left_kf is not None
            else (0.0 if fwd is not None else 1.0)
        )

        if fwd is not None and bwd is not None:
            c2w = slerp_c2w_poses(fwd[0], bwd[0], alpha)
            w2c = c2w_to_w2c(c2w)
            inliers = fwd[2] + bwd[2]
            median_err = 0.5 * (fwd[3] + bwd[3])
            anchor_conf = (1.0 - alpha) * left_conf + alpha * right_conf
        elif fwd is not None:
            c2w, w2c, inliers, median_err = fwd
            anchor_conf = left_conf
            if has_bracket and alpha > 0.7:
                blend = ((alpha - 0.7) / 0.3) ** 2 * 0.65
                c2w = slerp_c2w_poses(c2w, baseline.camera_to_world, blend)
                w2c = c2w_to_w2c(c2w)
        else:
            assert bwd is not None
            c2w, w2c, inliers, median_err = bwd
            anchor_conf = right_conf
            if has_bracket and alpha < 0.3:
                blend = ((0.3 - alpha) / 0.3) ** 2 * 0.65
                c2w = slerp_c2w_poses(c2w, baseline.camera_to_world, blend)
                w2c = c2w_to_w2c(c2w)

        poses[pos] = _build_tracked_pose(
            baseline,
            c2w,
            w2c,
            inliers,
            median_err,
            anchor_conf,
        )


def _smooth_tracked_poses(poses: list[ReconstructionFramePose]) -> list[ReconstructionFramePose]:
    """Damp single-frame PnP jitter on tracked frames while keeping measured keyframes fixed."""
    if len(poses) < 3:
        return poses

    smoothed = list(poses)
    centers = [p.camera_to_world[:3, 3].astype(np.float64) for p in poses]
    step_dists = [
        float(np.linalg.norm(centers[i + 1] - centers[i]))
        for i in range(len(centers) - 1)
    ]
    med_step = max(float(np.median(step_dists)) if step_dists else 0.0, 1e-3)

    for i in range(1, len(poses) - 1):
        cur = poses[i]
        if cur.is_keyframe or cur.provenance != "tracked":
            continue
        prev_p = poses[i - 1]
        next_p = poses[i + 1]
        if prev_p.provenance not in ("measured", "tracked") or next_p.provenance not in (
            "measured",
            "tracked",
        ):
            continue

        dt = next_p.timestamp_sec - prev_p.timestamp_sec
        if dt > 1e-6:
            alpha = float(np.clip((cur.timestamp_sec - prev_p.timestamp_sec) / dt, 0.0, 1.0))
        else:
            span = max(1, next_p.frame_index - prev_p.frame_index)
            alpha = float(np.clip((cur.frame_index - prev_p.frame_index) / span, 0.0, 1.0))

        chord_c2w = slerp_c2w_poses(prev_p.camera_to_world, next_p.camera_to_world, alpha)
        dev = float(np.linalg.norm(cur.camera_to_world[:3, 3] - chord_c2w[:3, 3]))
        # Pull isolated PnP spikes strongly back to the chord, apply gentle damping otherwise.
        blend = 0.72 if dev > max(3.0 * med_step, 0.05) else 0.22
        blended_c2w = slerp_c2w_poses(cur.camera_to_world, chord_c2w, blend)
        blended_w2c = c2w_to_w2c(blended_c2w)
        smoothed[i] = ReconstructionFramePose(
            frame_index=cur.frame_index,
            timestamp_sec=cur.timestamp_sec,
            is_keyframe=False,
            provenance=cur.provenance,
            camera_to_world=blended_c2w,
            world_to_camera=blended_w2c,
            intrinsics=cur.intrinsics,
            confidence=cur.confidence,
            tracked_inliers=cur.tracked_inliers,
            median_reprojection_error_px=cur.median_reprojection_error_px,
        )
    return smoothed


def refine_intermediate_poses_with_tracking(
    frame_stream: Iterable[tuple[int, np.ndarray]],
    keyframes: Sequence[KeyframeReconstructionData],
    baseline_poses: Sequence[ReconstructionFramePose],
    *,
    max_fb_error_px: float = 1.5,
) -> tuple[ReconstructionFramePose, ...]:
    """Refine non-keyframe poses via interval-wise bidirectional LK optical flow + PnP."""
    if not baseline_poses or not keyframes:
        return tuple(baseline_poses)
    if not any(p.provenance == "interpolated" for p in baseline_poses):
        return tuple(baseline_poses)

    kf_map = {kf.frame_index: kf for kf in sorted(keyframes, key=lambda k: k.frame_index)}
    ordered_kfs = sorted(keyframes, key=lambda k: k.frame_index)
    map_h, map_w = ordered_kfs[0].depth.shape

    centers = np.stack([kf.camera_to_world[:3, 3] for kf in ordered_kfs], axis=0)
    scene_span = float(np.linalg.norm(centers.max(axis=0) - centers.min(axis=0)))
    max_center_dev = max(0.35 * scene_span, 0.25)

    poses = list(baseline_poses)
    pose_idx_by_frame = {p.frame_index: i for i, p in enumerate(poses)}

    left_anchor: tuple[KeyframeReconstructionData, np.ndarray] | None = None
    head_frames: list[tuple[int, np.ndarray]] = []
    tail_frames: deque[tuple[int, np.ndarray]] = deque(maxlen=_MAX_TRACKED_SIDE_FRAMES)
    interval_dropped = False

    def _flush(right_anchor: tuple[KeyframeReconstructionData, np.ndarray] | None) -> None:
        if interval_dropped:
            fwd_part = head_frames
            bwd_part: list[tuple[int, np.ndarray]] | None = list(tail_frames)
        else:
            fwd_part = head_frames + list(tail_frames)
            bwd_part = None
        _refine_bracket_interval(
            left_anchor,
            right_anchor,
            fwd_part,
            poses,
            pose_idx_by_frame,
            map_w=map_w,
            map_h=map_h,
            max_fb_error_px=max_fb_error_px,
            max_center_dev=max_center_dev,
            tail_frames=bwd_part,
        )

    for frame_index, rgb in frame_stream:
        resized = (
            rgb
            if (rgb.shape[1] == map_w and rgb.shape[0] == map_h)
            else cv2.resize(rgb, (map_w, map_h), interpolation=cv2.INTER_AREA)
        )
        gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

        if frame_index in kf_map:
            right_anchor = (kf_map[frame_index], gray)
            _flush(right_anchor)
            left_anchor = right_anchor
            head_frames = []
            tail_frames.clear()
            interval_dropped = False
        else:
            if left_anchor is not None and len(head_frames) < _MAX_TRACKED_SIDE_FRAMES:
                head_frames.append((frame_index, gray))
            else:
                if len(tail_frames) == _MAX_TRACKED_SIDE_FRAMES:
                    interval_dropped = True
                tail_frames.append((frame_index, gray))

    _flush(None)

    return tuple(_smooth_tracked_poses(poses))
