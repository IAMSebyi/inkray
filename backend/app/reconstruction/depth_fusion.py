from collections.abc import Sequence
from dataclasses import dataclass
import math
import numpy as np

from app.geometry.intrinsics import CameraIntrinsics
from app.reconstruction.conventions import project_world_points, unproject_depth_to_world
from app.reconstruction.models import ReconstructionError, ReconstructionFramePose


@dataclass(frozen=True)
class DepthFusionConfig:
    geometry_model: str = "moge-3"
    refine_normals: bool = False
    normal_model: str | None = None
    smooth_iterations: int = 0
    keyframes_only: bool = True
    frame_stride: int = 1
    source_views: int = 8
    min_valid_views: int = 1
    max_reproj_error_px: float = 3.5
    max_3d_dist_ratio: float = 0.12
    voxel_merge_ratio: float = 0.004

    def to_dict(self) -> dict[str, object]:
        return {
            "geometry_model": self.geometry_model,
            "refine_normals": bool(self.refine_normals),
            "normal_model": self.normal_model,
            "smooth_iterations": int(self.smooth_iterations),
            "keyframes_only": bool(self.keyframes_only),
            "frame_stride": int(self.frame_stride),
            "source_views": int(self.source_views),
            "min_valid_views": int(self.min_valid_views),
            "max_reproj_error_px": float(self.max_reproj_error_px),
            "max_3d_dist_ratio": float(self.max_3d_dist_ratio),
            "voxel_merge_ratio": float(self.voxel_merge_ratio),
        }


@dataclass(frozen=True)
class AlignedViewInput:
    frame_index: int
    pose: ReconstructionFramePose
    depth: np.ndarray
    mask: np.ndarray
    rgb: np.ndarray
    normals: np.ndarray | None = None


@dataclass(frozen=True)
class FusedViewResult:
    frame_index: int
    depth: np.ndarray
    confidence: np.ndarray
    points_world: np.ndarray
    consistent_views: np.ndarray
    valid_mask: np.ndarray


@dataclass(frozen=True)
class DepthFusionOutput:
    fusion_id: str
    config: DepthFusionConfig
    mean_camera_distance: float
    max_3d_distance: float
    points_world: np.ndarray
    colors: np.ndarray
    normals_world: np.ndarray
    confidence: np.ndarray
    views: tuple[FusedViewResult, ...]


def compute_mean_camera_distance(poses: Sequence[ReconstructionFramePose]) -> float:
    """Compute mean pairwise Euclidean distance among valid camera centers."""
    centers = [
        np.asarray(p.camera_to_world[:3, 3], dtype=np.float64)
        for p in poses
        if p.provenance != "invalid"
    ]
    if len(centers) < 2:
        return 1.0
    if len(centers) > 160:
        idx = np.linspace(0, len(centers) - 1, 160, dtype=int)
        centers = [centers[i] for i in idx]

    pts = np.stack(centers, axis=0)
    diffs = pts[:, None, :] - pts[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    tri_mask = np.triu(np.ones((len(pts), len(pts)), dtype=bool), k=1)
    pair_dists = dists[tri_mask]
    positive = pair_dists[np.isfinite(pair_dists) & (pair_dists > 1e-6)]
    if positive.size == 0:
        return 1.0
    return float(np.mean(positive))


def select_covisible_source_views(
    ref_view: AlignedViewInput,
    all_views: Sequence[AlignedViewInput],
    max_sources: int,
) -> list[AlignedViewInput]:
    """Select nearby forward-facing source views for geometric consistency checking."""
    ref_center = np.asarray(ref_view.pose.camera_to_world[:3, 3], dtype=np.float64)
    ref_fwd = np.asarray(ref_view.pose.camera_to_world[:3, 2], dtype=np.float64)
    ref_norm = float(np.linalg.norm(ref_fwd))
    if ref_norm > 1e-6:
        ref_fwd = ref_fwd / ref_norm

    scored: list[tuple[float, AlignedViewInput]] = []
    for candidate in all_views:
        if candidate.frame_index == ref_view.frame_index or candidate.pose.provenance == "invalid":
            continue
        cand_fwd = np.asarray(candidate.pose.camera_to_world[:3, 2], dtype=np.float64)
        cand_norm = float(np.linalg.norm(cand_fwd))
        if cand_norm > 1e-6:
            cand_fwd = cand_fwd / cand_norm
        if float(np.dot(ref_fwd, cand_fwd)) < 0.25:
            continue
        cand_center = np.asarray(candidate.pose.camera_to_world[:3, 3], dtype=np.float64)
        baseline = float(np.linalg.norm(cand_center - ref_center))
        frame_gap = abs(candidate.frame_index - ref_view.frame_index)
        score = float(frame_gap) - (0.05 if baseline > 1e-4 else 0.0)
        scored.append((score, candidate))

    scored.sort(key=lambda item: item[0])
    return [item[1] for item in scored[: max(0, max_sources)]]


def _sample_depth_edge_safe(
    depth_src: np.ndarray,
    mask_src: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly sample source depth while rejecting interpolation across foreground/background edges."""
    h, w = depth_src.shape
    uc = u - 0.5
    vc = v - 0.5
    in_bounds = np.isfinite(uc) & np.isfinite(vc) & (uc >= 0.0) & (uc <= w - 1) & (vc >= 0.0) & (vc <= h - 1)

    x0 = np.clip(np.floor(np.where(in_bounds, uc, 0.0)).astype(np.int32), 0, w - 1)
    y0 = np.clip(np.floor(np.where(in_bounds, vc, 0.0)).astype(np.int32), 0, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = np.clip(np.where(in_bounds, uc, 0.0) - x0, 0.0, 1.0)
    wy = np.clip(np.where(in_bounds, vc, 0.0) - y0, 0.0, 1.0)

    d00 = depth_src[y0, x0]
    d10 = depth_src[y0, x1]
    d01 = depth_src[y1, x0]
    d11 = depth_src[y1, x1]

    v00 = mask_src[y0, x0] & np.isfinite(d00) & (d00 > 1e-4)
    v10 = mask_src[y0, x1] & np.isfinite(d10) & (d10 > 1e-4)
    v01 = mask_src[y1, x0] & np.isfinite(d01) & (d01 > 1e-4)
    v11 = mask_src[y1, x1] & np.isfinite(d11) & (d11 > 1e-4)

    all_ok = in_bounds & v00 & v10 & v01 & v11
    d00_c = np.where(all_ok, d00, 1.0)
    d10_c = np.where(all_ok, d10, 1.0)
    d01_c = np.where(all_ok, d01, 1.0)
    d11_c = np.where(all_ok, d11, 1.0)
    d_min = np.minimum(np.minimum(d00_c, d10_c), np.minimum(d01_c, d11_c))
    d_max = np.maximum(np.maximum(d00_c, d10_c), np.maximum(d01_c, d11_c))
    continuous = all_ok & (d_min > 1e-4) & (d_max <= d_min * 1.12)

    d_bilerp = (
        d00 * (1.0 - wx) * (1.0 - wy)
        + d10 * wx * (1.0 - wy)
        + d01 * (1.0 - wx) * wy
        + d11 * wx * wy
    )

    nr = np.clip(np.round(np.where(in_bounds, vc, 0.0)).astype(np.int32), 0, h - 1)
    nc = np.clip(np.round(np.where(in_bounds, uc, 0.0)).astype(np.int32), 0, w - 1)
    d_nearest = depth_src[nr, nc]
    valid_nearest = in_bounds & mask_src[nr, nc] & np.isfinite(d_nearest) & (d_nearest > 1e-4)

    sampled = np.where(continuous, d_bilerp, np.where(valid_nearest, d_nearest, 0.0))
    ok = continuous | valid_nearest
    return sampled.astype(np.float32), ok


def _compute_world_normals(
    depth: np.ndarray,
    mask: np.ndarray,
    intrinsics: CameraIntrinsics,
    c2w: np.ndarray,
) -> np.ndarray:
    from app.geometry.normals import NormalMap

    cam_pts = intrinsics.unproject_depth(np.where(mask, depth, np.nan))
    cam_n = NormalMap.from_points(cam_pts).data
    rot = np.asarray(c2w[:3, :3], dtype=np.float32)
    return (cam_n.reshape(-1, 3) @ rot.T).reshape(depth.shape[0], depth.shape[1], 3)


def _deduplicate_pointcloud_voxel(
    points: np.ndarray,
    colors: np.ndarray,
    normals: np.ndarray,
    confidence: np.ndarray,
    voxel_size: float,
    *,
    max_points: int = 900_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(points) == 0:
        return points, colors, normals, confidence
    if voxel_size <= 1e-6:
        if len(points) <= max_points:
            return points, colors, normals, confidence
        step = max(1, len(points) // max_points)
        return points[::step][:max_points], colors[::step][:max_points], normals[::step][:max_points], confidence[::step][:max_points]

    coords = np.floor(points.astype(np.float64) / voxel_size).astype(np.int64)
    shifted = coords - coords.min(axis=0)
    dims = shifted.max(axis=0) + 1
    stride_y = int(dims[2])
    stride_x = int(dims[1]) * stride_y
    keys = shifted[:, 0] * stride_x + shifted[:, 1] * stride_y + shifted[:, 2]

    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    _, first_idx, counts = np.unique(keys_s, return_index=True, return_counts=True)

    w = np.maximum(confidence[order].astype(np.float64), 1e-3)
    pts_w = points[order].astype(np.float64) * w[:, None]
    cols_w = colors[order].astype(np.float64) * w[:, None]
    nrm_s = normals[order].astype(np.float64)
    nrm_valid = np.all(np.isfinite(nrm_s), axis=1)
    nrm_w = np.where(nrm_valid[:, None], nrm_s * w[:, None], 0.0)

    w_sum = np.add.reduceat(w, first_idx)
    pts_avg = (np.add.reduceat(pts_w, first_idx, axis=0) / w_sum[:, None]).astype(np.float32)
    cols_avg = np.clip(
        np.round(np.add.reduceat(cols_w, first_idx, axis=0) / w_sum[:, None]),
        0,
        255,
    ).astype(np.uint8)
    nrm_sum = np.add.reduceat(nrm_w, first_idx, axis=0)
    nrm_len = np.linalg.norm(nrm_sum, axis=1, keepdims=True)
    nrm_avg = np.divide(
        nrm_sum,
        np.maximum(nrm_len, 1e-8),
        out=np.zeros_like(nrm_sum),
        where=nrm_len > 1e-8,
    ).astype(np.float32)
    conf_max = np.maximum.reduceat(confidence[order], first_idx).astype(np.float32)
    conf_boost = np.clip(conf_max + 0.05 * np.log1p(counts - 1.0), 0.0, 1.0).astype(np.float32)

    if len(pts_avg) > max_points:
        step = max(1, len(pts_avg) // max_points)
        return (
            pts_avg[::step][:max_points],
            cols_avg[::step][:max_points],
            nrm_avg[::step][:max_points],
            conf_boost[::step][:max_points],
        )
    return pts_avg, cols_avg, nrm_avg, conf_boost


def fuse_aligned_depth_maps(
    views: Sequence[AlignedViewInput],
    poses_for_baseline: Sequence[ReconstructionFramePose],
    config: DepthFusionConfig,
    *,
    fusion_id: str = "",
) -> DepthFusionOutput:
    """Perform Gipuma/COLMAP-style geometric consistency depth fusion across posed frames."""
    if len(views) < 2:
        raise ReconstructionError("Depth fusion requires at least 2 valid posed frames.")

    mean_baseline = compute_mean_camera_distance(poses_for_baseline)
    max_3d_distance = max(1e-4, config.max_3d_dist_ratio * mean_baseline)

    view_world_normals = {
        v.frame_index: (
            (
                v.normals.reshape(-1, 3)
                @ np.asarray(v.pose.camera_to_world[:3, :3], dtype=np.float32).T
            ).reshape(v.depth.shape[0], v.depth.shape[1], 3)
            if v.normals is not None
            else _compute_world_normals(v.depth, v.mask, v.pose.intrinsics, v.pose.camera_to_world)
        )
        for v in views
    }

    fused_views: list[FusedViewResult] = []
    pc_pts: list[np.ndarray] = []
    pc_cols: list[np.ndarray] = []
    pc_nrms: list[np.ndarray] = []
    pc_conf: list[np.ndarray] = []

    for ref in views:
        if ref.pose.provenance == "invalid":
            continue
        h, w = ref.depth.shape
        valid_ref = ref.mask & np.isfinite(ref.depth) & (ref.depth > 1e-4)
        if not np.any(valid_ref):
            continue

        grid_u = np.broadcast_to((np.arange(w, dtype=np.float32) + 0.5)[None, :], (h, w))
        grid_v = np.broadcast_to((np.arange(h, dtype=np.float32) + 0.5)[:, None], (h, w))
        x_ref = unproject_depth_to_world(
            np.where(valid_ref, ref.depth, 0.0),
            ref.pose.intrinsics,
            ref.pose.camera_to_world,
        )

        ref_rows, ref_cols = np.nonzero(valid_ref)
        u_ref_flat = grid_u[ref_rows, ref_cols]
        v_ref_flat = grid_v[ref_rows, ref_cols]
        d_ref_flat = ref.depth[ref_rows, ref_cols].astype(np.float64)
        x_ref_flat = x_ref[ref_rows, ref_cols]

        consistent_counts = np.zeros((len(ref_rows),), dtype=np.int32)
        sum_world = np.zeros((len(ref_rows), 3), dtype=np.float64)
        sum_norm = np.zeros((len(ref_rows), 3), dtype=np.float64)

        sources = select_covisible_source_views(ref, views, config.source_views)
        for src in sources:
            sh, sw = src.depth.shape
            uv_src, z_src_proj = project_world_points(
                x_ref_flat,
                src.pose.world_to_camera,
                src.pose.intrinsics,
                sw,
                sh,
            )
            front_src = np.isfinite(z_src_proj) & (z_src_proj > 1e-4)
            u_s = uv_src[:, 0]
            v_s = uv_src[:, 1]
            d_sampled, d_ok = _sample_depth_edge_safe(
                src.depth,
                src.mask,
                np.where(front_src, u_s, -1.0),
                np.where(front_src, v_s, -1.0),
            )
            ok_idx = np.nonzero(front_src & d_ok)[0]
            if len(ok_idx) == 0:
                continue

            u_ok = u_s[ok_idx]
            v_ok = v_s[ok_idx]
            d_ok_vals = d_sampled[ok_idx]

            k_px = src.pose.intrinsics.to_pixel_matrix(sw, sh).astype(np.float64)
            fx, fy = float(k_px[0, 0]), float(k_px[1, 1])
            skew, cx, cy = float(k_px[0, 1]), float(k_px[0, 2]), float(k_px[1, 2])
            y_n = (v_ok.astype(np.float64) - cy) / fy
            x_n = (u_ok.astype(np.float64) - cx - skew * y_n) / fx
            pts_cam_s = np.stack([x_n * d_ok_vals, y_n * d_ok_vals, d_ok_vals], axis=-1)
            c2w_s = np.asarray(src.pose.camera_to_world, dtype=np.float64)
            x_src_w = (pts_cam_s @ c2w_s[:3, :3].T + c2w_s[:3, 3]).astype(np.float64)

            uv_back, z_back = project_world_points(
                x_src_w.astype(np.float32),
                ref.pose.world_to_camera,
                ref.pose.intrinsics,
                w,
                h,
            )
            reproj_err = np.hypot(
                uv_back[:, 0] - u_ref_flat[ok_idx],
                uv_back[:, 1] - v_ref_flat[ok_idx],
            )
            dist_3d = np.linalg.norm(x_src_w - x_ref_flat[ok_idx], axis=1)
            z_ok = d_ref_flat[ok_idx]
            # Depth uncertainty scales with scene depth as well as camera baseline, so floor the
            # baseline-based cutoff smoothly against relative depth tolerance without passing outliers.
            depth_floor = config.max_3d_dist_ratio * np.minimum(
                0.45 * z_ok,
                np.maximum(mean_baseline, 0.35 * z_ok),
            )
            eff_max_3d = np.maximum(max_3d_distance, depth_floor)

            match = (
                np.isfinite(z_back)
                & (z_back > 1e-4)
                & (reproj_err <= config.max_reproj_error_px)
                & (dist_3d <= eff_max_3d)
            )
            if not np.any(match):
                continue

            m_idx = ok_idx[match]
            consistent_counts[m_idx] += 1
            sum_world[m_idx] += x_src_w[match]

            sr = np.clip(np.round(v_ok[match] - 0.5).astype(np.int32), 0, sh - 1)
            sc = np.clip(np.round(u_ok[match] - 0.5).astype(np.int32), 0, sw - 1)
            n_src = view_world_normals[src.frame_index][sr, sc]
            n_ok = np.all(np.isfinite(n_src), axis=1)
            if np.any(n_ok):
                sum_norm[m_idx[n_ok]] += n_src[n_ok]

        accepted_flat = consistent_counts >= config.min_valid_views
        cnt_grid = np.zeros((h, w), dtype=np.int32)
        cnt_grid[ref_rows, ref_cols] = consistent_counts
        acc_grid = np.zeros((h, w), dtype=bool)
        acc_grid[ref_rows[accepted_flat], ref_cols[accepted_flat]] = True

        x_fused_grid = np.full((h, w, 3), np.nan, dtype=np.float32)
        depth_fused_grid = np.zeros((h, w), dtype=np.float32)
        conf_fused_grid = np.zeros((h, w), dtype=np.float32)

        if np.any(accepted_flat):
            acc_rows = ref_rows[accepted_flat]
            acc_cols = ref_cols[accepted_flat]
            denom = (1 + consistent_counts[accepted_flat])[:, None].astype(np.float64)
            fused_xyz = ((x_ref_flat[accepted_flat] + sum_world[accepted_flat]) / denom).astype(
                np.float32
            )
            x_fused_grid[acc_rows, acc_cols] = fused_xyz

            w2c_r = np.asarray(ref.pose.world_to_camera, dtype=np.float64)
            cam_fused = fused_xyz.astype(np.float64) @ w2c_r[:3, :3].T + w2c_r[:3, 3]
            depth_fused_grid[acc_rows, acc_cols] = np.maximum(cam_fused[:, 2], 1e-4).astype(
                np.float32
            )
            conf_vals = np.clip(
                consistent_counts[accepted_flat] / float(max(1, config.source_views)),
                0.2,
                1.0,
            ).astype(np.float32)
            conf_fused_grid[acc_rows, acc_cols] = conf_vals

            n_ref_acc = view_world_normals[ref.frame_index][acc_rows, acc_cols].astype(np.float64)
            n_ref_valid = np.all(np.isfinite(n_ref_acc), axis=1)
            n_tot = sum_norm[accepted_flat] + np.where(n_ref_valid[:, None], n_ref_acc, 0.0)
            n_len = np.linalg.norm(n_tot, axis=1, keepdims=True)
            n_fused = np.divide(
                n_tot,
                np.maximum(n_len, 1e-8),
                out=np.zeros_like(n_tot),
                where=n_len > 1e-8,
            ).astype(np.float32)

            pc_pts.append(fused_xyz)
            pc_cols.append(ref.rgb[acc_rows, acc_cols].astype(np.uint8))
            pc_nrms.append(n_fused)
            pc_conf.append(conf_vals)

        fused_views.append(
            FusedViewResult(
                frame_index=ref.frame_index,
                depth=depth_fused_grid,
                confidence=conf_fused_grid,
                points_world=x_fused_grid,
                consistent_views=cnt_grid,
                valid_mask=acc_grid,
            )
        )

    if not pc_pts:
        raise ReconstructionError(
            "Multi-view depth fusion filtered out all points. Try increasing Max Reprojection Error "
            "or Max 3D Distance %, or reducing Min Valid Views."
        )

    merged_pts = np.concatenate(pc_pts, axis=0)
    merged_cols = np.concatenate(pc_cols, axis=0)
    merged_nrms = np.concatenate(pc_nrms, axis=0)
    merged_conf = np.concatenate(pc_conf, axis=0)
    dedup_voxel = max(0.0, config.voxel_merge_ratio * mean_baseline)

    pts_out, cols_out, nrms_out, conf_out = _deduplicate_pointcloud_voxel(
        merged_pts,
        merged_cols,
        merged_nrms,
        merged_conf,
        dedup_voxel,
    )

    return DepthFusionOutput(
        fusion_id=fusion_id,
        config=config,
        mean_camera_distance=mean_baseline,
        max_3d_distance=max_3d_distance,
        points_world=np.ascontiguousarray(pts_out, dtype=np.float32),
        colors=np.ascontiguousarray(cols_out, dtype=np.uint8),
        normals_world=np.ascontiguousarray(nrms_out, dtype=np.float32),
        confidence=np.ascontiguousarray(conf_out, dtype=np.float32),
        views=tuple(fused_views),
    )
