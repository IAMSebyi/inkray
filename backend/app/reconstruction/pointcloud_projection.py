import numpy as np

from app.geometry.depth import DepthMap
from app.geometry.intrinsics import CameraIntrinsics
from app.geometry.mask import ValidMask
from app.geometry.normals import NormalMap
from app.geometry.points import Points3D
from app.geometry.result import GeometryResult
from app.reconstruction.models import ReconstructionError, ReconstructionFramePose


def _smooth_continuous_depth_for_normals(
    depth: np.ndarray,
    valid: np.ndarray,
    passes: int = 2,
    max_rel_diff: float = 1.08,
) -> np.ndarray:
    """Smooth quantized splatted depth inside continuous patches so finite-diff normals stay accurate."""
    cur = np.where(valid, depth, 0.0).astype(np.float32)
    h, w = cur.shape
    if h < 3 or w < 3:
        return cur
    for _ in range(max(0, passes)):
        acc = cur.copy()
        w_sum = valid.astype(np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ys = slice(max(0, -dy), h + min(0, -dy))
            xs = slice(max(0, -dx), w + min(0, -dx))
            yn = slice(max(0, dy), h + min(0, dy))
            xn = slice(max(0, dx), w + min(0, dx))

            v_n = valid[yn, xn]
            d_n = cur[yn, xn]
            d_c = cur[ys, xs]
            ratio_ok = np.where(
                v_n & valid[ys, xs] & (d_n > 1e-4) & (d_c > 1e-4),
                np.maximum(d_n, d_c) / np.maximum(np.minimum(d_n, d_c), 1e-4) <= max_rel_diff,
                False,
            )
            acc[ys, xs] += np.where(ratio_ok, d_n, 0.0)
            w_sum[ys, xs] += ratio_ok.astype(np.float32)
        cur = np.where(valid, acc / np.maximum(w_sum, 1.0), 0.0)
    return cur


def project_pointcloud_to_depth_confidence(
    points_world: np.ndarray,
    world_to_camera: np.ndarray,
    intrinsics: CameraIntrinsics,
    width: int,
    height: int,
    *,
    confidence: np.ndarray | None = None,
    min_confidence: float = 0.15,
    splat_radius: int = 1,
    gap_fill_passes: int = 1,
    max_gap_jump_ratio: float = 1.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Project world 3D points into a frame Z-buffer with optional splatting and edge-safe hole fill."""
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros((height, width), dtype=np.float32), np.zeros((height, width), dtype=np.float32)

    if confidence is not None:
        conf = np.asarray(confidence, dtype=np.float32).reshape(-1)
    else:
        conf = np.ones((len(pts),), dtype=np.float32)

    w2c = np.asarray(world_to_camera, dtype=np.float64)
    cam_pts = pts @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam_pts[:, 2]

    keep = np.isfinite(z) & (z > 1e-3) & np.all(np.isfinite(cam_pts), axis=1) & (conf >= min_confidence)
    if not np.any(keep):
        return np.zeros((height, width), dtype=np.float32), np.zeros((height, width), dtype=np.float32)

    cam_valid = cam_pts[keep]
    z_valid = z[keep].astype(np.float32)
    conf_valid = conf[keep].astype(np.float32)

    uv = intrinsics.project(cam_valid.astype(np.float32), width, height)
    cols = np.round(uv[:, 0] - 0.5).astype(np.int32)
    rows = np.round(uv[:, 1] - 0.5).astype(np.int32)
    in_bounds = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    if not np.any(in_bounds):
        return np.zeros((height, width), dtype=np.float32), np.zeros((height, width), dtype=np.float32)

    cols = cols[in_bounds]
    rows = rows[in_bounds]
    z_valid = z_valid[in_bounds]
    conf_valid = conf_valid[in_bounds]

    # Sort descending by depth so closer points overwrite farther points.
    order = np.argsort(-z_valid, kind="mergesort")
    cols_s = cols[order]
    rows_s = rows[order]
    z_s = z_valid[order]
    c_s = conf_valid[order]

    depth_buf = np.full((height, width), np.inf, dtype=np.float32)
    conf_buf = np.zeros((height, width), dtype=np.float32)

    if splat_radius > 0:
        for dy in range(-splat_radius, splat_radius + 1):
            for dx in range(-splat_radius, splat_radius + 1):
                if dy == 0 and dx == 0:
                    continue
                nr = rows_s + dy
                nc = cols_s + dx
                ok = (nr >= 0) & (nr < height) & (nc >= 0) & (nc < width)
                if np.any(ok):
                    nr_ok = nr[ok]
                    nc_ok = nc[ok]
                    z_ok = z_s[ok]
                    c_ok = c_s[ok]
                    closer = z_ok < depth_buf[nr_ok, nc_ok]
                    if np.any(closer):
                        depth_buf[nr_ok[closer], nc_ok[closer]] = z_ok[closer]
                        conf_buf[nr_ok[closer], nc_ok[closer]] = c_ok[closer] * 0.9

    depth_buf[rows_s, cols_s] = z_s
    conf_buf[rows_s, cols_s] = c_s

    valid = np.isfinite(depth_buf) & (depth_buf > 0)
    depth_out = np.where(valid, depth_buf, 0.0).astype(np.float32)

    for _ in range(max(0, gap_fill_passes)):
        if height < 3 or width < 3:
            break
        holes = ~valid
        if not np.any(holes):
            break
        sum_z = np.zeros((height, width), dtype=np.float32)
        sum_c = np.zeros((height, width), dtype=np.float32)
        cnt = np.zeros((height, width), dtype=np.int32)
        min_z = np.full((height, width), np.inf, dtype=np.float32)
        max_z = np.zeros((height, width), dtype=np.float32)

        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ys = slice(max(0, -dy), height + min(0, -dy))
            xs = slice(max(0, -dx), width + min(0, -dx))
            yn = slice(max(0, dy), height + min(0, dy))
            xn = slice(max(0, dx), width + min(0, dx))
            v_n = valid[yn, xn]
            d_n = depth_out[yn, xn]
            c_n = conf_buf[yn, xn]
            sum_z[ys, xs] += np.where(v_n, d_n, 0.0)
            sum_c[ys, xs] += np.where(v_n, c_n, 0.0)
            cnt[ys, xs] += v_n.astype(np.int32)
            min_z[ys, xs] = np.minimum(min_z[ys, xs], np.where(v_n, d_n, np.inf))
            max_z[ys, xs] = np.maximum(max_z[ys, xs], np.where(v_n, d_n, 0.0))

        fill = (
            holes
            & (cnt >= 3)
            & np.isfinite(min_z)
            & (min_z > 1e-4)
            & (max_z <= min_z * max_gap_jump_ratio)
        )
        if not np.any(fill):
            break
        depth_out = np.where(fill, sum_z / np.maximum(cnt, 1), depth_out)
        conf_buf = np.where(fill, sum_c / np.maximum(cnt, 1), conf_buf)
        valid = valid | fill

    return depth_out, conf_buf


def project_pointcloud_to_geometry(
    points_world: np.ndarray,
    pose: ReconstructionFramePose,
    width: int,
    height: int,
    *,
    confidence: np.ndarray | None = None,
    min_confidence: float = 0.15,
    splat_radius: int = 1,
    gap_fill_passes: int = 2,
) -> GeometryResult:
    """Project a world point cloud into a posed camera frame as standard inkray GeometryResult."""
    if pose.provenance == "invalid":
        raise ReconstructionError(
            f"Frame {pose.frame_index + 1} has an invalid pose and cannot project geometry."
        )
    if width <= 0 or height <= 0:
        raise ValueError("Target frame dimensions must be positive.")

    depth, _conf = project_pointcloud_to_depth_confidence(
        points_world,
        pose.world_to_camera,
        pose.intrinsics,
        width,
        height,
        confidence=confidence,
        min_confidence=min_confidence,
        splat_radius=splat_radius,
        gap_fill_passes=gap_fill_passes,
    )
    valid = np.isfinite(depth) & (depth > 1e-4)
    if not np.any(valid):
        raise ReconstructionError(
            f"Projected reconstruction point cloud does not cover frame {pose.frame_index + 1}."
        )

    smooth_d = _smooth_continuous_depth_for_normals(
        depth,
        valid,
        passes=2 if splat_radius > 0 else 0,
    )
    mask = ValidMask(valid)
    depth_clean = np.where(valid, smooth_d, np.nan).astype(np.float32)
    points = pose.intrinsics.unproject_depth(depth_clean)
    normals = NormalMap.from_points(points)
    return GeometryResult(
        depth=DepthMap(depth_clean),
        normals=normals,
        points=Points3D(points),
        intrinsics=pose.intrinsics,
        mask=mask,
    )


def project_mesh_to_geometry(
    vertices_world: np.ndarray,
    faces: np.ndarray,
    pose: ReconstructionFramePose,
    width: int,
    height: int,
    *,
    vertex_normals_world: np.ndarray | None = None,
) -> GeometryResult:
    """Rasterize a global 3D triangle mesh directly into a posed frame via perspective-correct Z-buffer."""
    if pose.provenance == "invalid":
        raise ReconstructionError(
            f"Frame {pose.frame_index + 1} has an invalid pose and cannot project mesh geometry."
        )
    if width <= 0 or height <= 0:
        raise ValueError("Target frame dimensions must be positive.")

    verts = np.asarray(vertices_world, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(verts) == 0 or len(tris) == 0:
        raise ReconstructionError("3D mesh contains no triangles to project.")

    w2c = np.asarray(pose.world_to_camera, dtype=np.float64)
    rot_w2c = w2c[:3, :3]
    cam_verts = verts @ rot_w2c.T + w2c[:3, 3]
    uv_all = pose.intrinsics.project(cam_verts.astype(np.float32), width, height).astype(np.float64)

    if vertex_normals_world is not None and len(vertex_normals_world) == len(verts):
        cam_vnorm = np.asarray(vertex_normals_world, dtype=np.float64).reshape(-1, 3) @ rot_w2c.T
    else:
        cam_vnorm = None

    i0 = tris[:, 0]
    i1 = tris[:, 1]
    i2 = tris[:, 2]

    z0 = cam_verts[i0, 2]
    z1 = cam_verts[i1, 2]
    z2 = cam_verts[i2, 2]
    in_front = np.isfinite(z0) & np.isfinite(z1) & np.isfinite(z2) & (z0 > 1e-3) & (z1 > 1e-3) & (z2 > 1e-3)
    if not np.any(in_front):
        raise ReconstructionError(
            f"3D mesh does not fall in front of camera at frame {pose.frame_index + 1}."
        )

    i0, i1, i2 = i0[in_front], i1[in_front], i2[in_front]
    u0, v0 = uv_all[i0, 0], uv_all[i0, 1]
    u1, v1 = uv_all[i1, 0], uv_all[i1, 1]
    u2, v2 = uv_all[i2, 0], uv_all[i2, 1]

    area2 = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0)
    c0 = np.maximum(0, np.floor(np.minimum(np.minimum(u0, u1), u2)).astype(np.int64))
    c1 = np.minimum(width - 1, np.ceil(np.maximum(np.maximum(u0, u1), u2)).astype(np.int64))
    r0 = np.maximum(0, np.floor(np.minimum(np.minimum(v0, v1), v2)).astype(np.int64))
    r1 = np.minimum(height - 1, np.ceil(np.maximum(np.maximum(v0, v1), v2)).astype(np.int64))

    vis = (
        np.isfinite(area2)
        & (np.abs(area2) > 1e-3)
        & (c1 >= c0)
        & (r1 >= r0)
    )
    if not np.any(vis):
        raise ReconstructionError(
            f"3D mesh projection covers zero pixels at frame {pose.frame_index + 1}."
        )

    i0, i1, i2 = i0[vis], i1[vis], i2[vis]
    u0, v0 = u0[vis], v0[vis]
    u1, v1 = u1[vis], v1[vis]
    u2, v2 = u2[vis], v2[vis]
    z0, z1, z2 = cam_verts[i0, 2], cam_verts[i1, 2], cam_verts[i2, 2]
    area2 = area2[vis]
    c0, c1, r0, r1 = c0[vis], c1[vis], r0[vis], r1[vis]

    # Precompute per-triangle camera face normal when vertex normals are absent.
    p0_cam = cam_verts[i0]
    p1_cam = cam_verts[i1]
    p2_cam = cam_verts[i2]
    face_n_cam = np.cross(p1_cam - p0_cam, p2_cam - p0_cam)
    fn_len = np.linalg.norm(face_n_cam, axis=1, keepdims=True)
    face_n_cam = np.divide(
        face_n_cam,
        np.maximum(fn_len, 1e-8),
        out=np.zeros_like(face_n_cam),
        where=fn_len > 1e-8,
    )
    # Orient face normal consistently toward camera origin so surface selection/painting faces front.
    face_dot = np.sum(face_n_cam * (-p0_cam), axis=1)
    face_n_cam[face_dot < 0.0] *= -1.0

    bw = c1 - c0 + 1
    bh = r1 - r0 + 1
    box_areas = bw * bh

    total_pixels = width * height
    depth_buf = np.full(total_pixels, np.inf, dtype=np.float32)
    norm_buf = np.zeros((total_pixels, 3), dtype=np.float32)

    # Chunk rasterization by bbox-pixel budget (~1.5M candidates per batch) to cap peak RAM.
    max_batch_pix = 1_500_000
    num_vis = len(i0)
    start = 0
    while start < num_vis:
        cum = np.cumsum(box_areas[start:], dtype=np.int64)
        count = int(np.searchsorted(cum, max_batch_pix, side="right"))
        if count <= 0:
            count = 1
        end = min(num_vis, start + count)

        sl = slice(start, end)
        areas_b = box_areas[sl]
        tri_local = np.arange(end - start, dtype=np.int64)
        starts = np.cumsum(areas_b, dtype=np.int64) - areas_b
        rep_tri = np.repeat(tri_local, areas_b)
        pix_offset = np.arange(len(rep_tri), dtype=np.int64) - np.repeat(starts, areas_b)

        bw_b = bw[sl][rep_tri]
        c_col = c0[sl][rep_tri] + (pix_offset % bw_b)
        r_row = r0[sl][rep_tri] + (pix_offset // bw_b)
        px = c_col.astype(np.float64) + 0.5
        py = r_row.astype(np.float64) + 0.5

        tu0, tv0 = u0[sl][rep_tri], v0[sl][rep_tri]
        tu1, tv1 = u1[sl][rep_tri], v1[sl][rep_tri]
        tu2, tv2 = u2[sl][rep_tri], v2[sl][rep_tri]
        inv_a = 1.0 / area2[sl][rep_tri]

        w0 = ((tu1 - px) * (tv2 - py) - (tu2 - px) * (tv1 - py)) * inv_a
        w1 = ((tu2 - px) * (tv0 - py) - (tu0 - px) * (tv2 - py)) * inv_a
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if np.any(inside):
            rt_in = rep_tri[inside]
            w0_in = np.clip(w0[inside], 0.0, 1.0)
            w1_in = np.clip(w1[inside], 0.0, 1.0)
            w2_in = np.clip(w2[inside], 0.0, 1.0)

            iz0 = 1.0 / z0[sl][rt_in]
            iz1 = 1.0 / z1[sl][rt_in]
            iz2 = 1.0 / z2[sl][rt_in]
            inv_z = w0_in * iz0 + w1_in * iz1 + w2_in * iz2
            z_pix = (1.0 / np.maximum(inv_z, 1e-6)).astype(np.float32)

            if cam_vnorm is not None:
                n0_t = cam_vnorm[i0[sl]][rt_in]
                n1_t = cam_vnorm[i1[sl]][rt_in]
                n2_t = cam_vnorm[i2[sl]][rt_in]
                p_w0 = (w0_in * iz0)[:, None]
                p_w1 = (w1_in * iz1)[:, None]
                p_w2 = (w2_in * iz2)[:, None]
                n_interp = n0_t * p_w0 + n1_t * p_w1 + n2_t * p_w2
                nl = np.linalg.norm(n_interp, axis=1, keepdims=True)
                n_pix = np.divide(
                    n_interp,
                    np.maximum(nl, 1e-8),
                    out=face_n_cam[sl][rt_in].copy(),
                    where=nl > 1e-8,
                ).astype(np.float32)
            else:
                n_pix = face_n_cam[sl][rt_in].astype(np.float32)

            flat_pix = r_row[inside] * width + c_col[inside]
            # Sort descending so nearest pixel overwrites farther triangles at the same pixel.
            order = np.argsort(-z_pix, kind="mergesort")
            fp_s = flat_pix[order]
            zp_s = z_pix[order]
            np_s = n_pix[order]

            closer = zp_s < depth_buf[fp_s]
            if np.any(closer):
                fp_win = fp_s[closer]
                depth_buf[fp_win] = zp_s[closer]
                norm_buf[fp_win] = np_s[closer]

        start = end

    valid_grid = (np.isfinite(depth_buf) & (depth_buf > 1e-4)).reshape(height, width)
    if not np.any(valid_grid):
        raise ReconstructionError(
            f"3D mesh projection did not intersect frame {pose.frame_index + 1}."
        )

    depth_grid = np.where(valid_grid, depth_buf.reshape(height, width), np.nan).astype(np.float32)
    points_grid = pose.intrinsics.unproject_depth(depth_grid)
    normals_grid = norm_buf.reshape(height, width, 3)

    # Ensure every valid normal points toward the camera ray rather than away.
    ray_dirs = points_grid.reshape(-1, 3)
    norm_flat = normals_grid.reshape(-1, 3)
    valid_flat = valid_grid.reshape(-1)
    away = valid_flat & (np.sum(norm_flat * ray_dirs, axis=1) > 0.0)
    if np.any(away):
        norm_flat[away] *= -1.0
    norm_flat[~valid_flat] = np.nan

    return GeometryResult(
        depth=DepthMap(depth_grid),
        normals=NormalMap(normals_grid.astype(np.float32)),
        points=Points3D(points_grid),
        intrinsics=pose.intrinsics,
        mask=ValidMask(valid_grid),
    )
