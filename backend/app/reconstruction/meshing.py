from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
import importlib
import io
import math
from typing import Literal

import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from app.geometry.intrinsics import CameraIntrinsics
from app.reconstruction.models import ReconstructionError

MeshMethod = Literal["tsdf_marching_cubes", "poisson", "marching_cubes"]
MeshEngine = Literal["auto", "native", "open3d"]

VALID_MESH_METHODS: tuple[MeshMethod, ...] = (
    "tsdf_marching_cubes",
    "poisson",
    "marching_cubes",
)
VALID_MESH_ENGINES: tuple[MeshEngine, ...] = ("auto", "native", "open3d")

MAX_GRID_VOXELS = 4_500_000


@dataclass(frozen=True)
class MeshingConfig:
    method: MeshMethod = "poisson"
    engine: MeshEngine = "auto"
    target_grid_dim: int = 144
    voxel_size: float = 0.0
    sdf_trunc_voxels: float = 3.0
    min_tsdf_weight: float = 1.0
    poisson_depth: int = 8
    screening_lambda: float = 0.02
    density_trim_quantile: float = 0.03
    k_neighbors: int = 8
    max_support_voxels: float = 2.5

    def to_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "engine": self.engine,
            "target_grid_dim": int(self.target_grid_dim),
            "voxel_size": float(self.voxel_size),
            "sdf_trunc_voxels": float(self.sdf_trunc_voxels),
            "min_tsdf_weight": float(self.min_tsdf_weight),
            "poisson_depth": int(self.poisson_depth),
            "screening_lambda": float(self.screening_lambda),
            "density_trim_quantile": float(self.density_trim_quantile),
            "k_neighbors": int(self.k_neighbors),
            "max_support_voxels": float(self.max_support_voxels),
        }


@dataclass(frozen=True)
class MeshViewInput:
    frame_index: int
    depth: np.ndarray
    rgb: np.ndarray
    intrinsics: CameraIntrinsics
    world_to_camera: np.ndarray
    mask: np.ndarray | None = None


@dataclass(frozen=True)
class MeshPointCloudInput:
    points: np.ndarray
    colors: np.ndarray | None = None
    normals: np.ndarray | None = None
    camera_centers: np.ndarray | None = None


@dataclass(frozen=True)
class ReconstructedMesh:
    mesh_id: str
    method: MeshMethod
    engine_used: str
    vertices: np.ndarray
    faces: np.ndarray
    vertex_normals: np.ndarray
    vertex_colors: np.ndarray
    parameters: dict[str, object]

    @property
    def vertex_count(self) -> int:
        return int(len(self.vertices))

    @property
    def face_count(self) -> int:
        return int(len(self.faces))


def is_open3d_available() -> bool:
    try:
        importlib.import_module("open3d")
        return True
    except (ImportError, OSError):
        return False


def _resolve_voxel_grid(
    points: np.ndarray,
    *,
    requested_voxel_size: float,
    target_grid_dim: int,
    padding_ratio: float = 0.08,
    cap_voxels: bool = True,
) -> tuple[np.ndarray, float, tuple[int, int, int]]:
    finite = points[np.all(np.isfinite(points), axis=1)]
    if len(finite) == 0:
        raise ReconstructionError("No finite 3D points available for surface meshing.")

    lo = np.quantile(finite, 0.01, axis=0)
    hi = np.quantile(finite, 0.99, axis=0)
    span = np.maximum(hi - lo, 1e-4)
    pad = np.maximum(span * padding_ratio, float(np.max(span)) * 0.03)
    origin = (lo - pad).astype(np.float64)
    upper = (hi + pad).astype(np.float64)
    extent = np.maximum(upper - origin, 1e-4)

    max_extent = float(np.max(extent))
    dim = max(16, int(target_grid_dim))
    vs = float(requested_voxel_size) if requested_voxel_size > 1e-6 else max_extent / float(dim)

    dims = np.maximum(np.ceil(extent / vs).astype(np.int64) + 1, 8)
    total = int(dims[0]) * int(dims[1]) * int(dims[2])
    if cap_voxels and total > MAX_GRID_VOXELS:
        scale = (total / float(MAX_GRID_VOXELS)) ** (1.0 / 3.0)
        vs *= scale
        dims = np.maximum(np.ceil(extent / vs).astype(np.int64) + 1, 8)

    return origin, float(vs), (int(dims[0]), int(dims[1]), int(dims[2]))


def _compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    if len(vertices) == 0:
        return np.empty((0, 3), dtype=np.float32)
    normals = np.zeros((len(vertices), 3), dtype=np.float64)
    if len(faces) == 0:
        normals[:, 2] = -1.0
        return normals.astype(np.float32)

    v0 = vertices[faces[:, 0]].astype(np.float64)
    v1 = vertices[faces[:, 1]].astype(np.float64)
    v2 = vertices[faces[:, 2]].astype(np.float64)
    face_normals = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, faces[:, 0], face_normals)
    np.add.at(normals, faces[:, 1], face_normals)
    np.add.at(normals, faces[:, 2], face_normals)

    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    out = np.divide(normals, np.maximum(lens, 1e-8), out=np.zeros_like(normals), where=lens > 1e-8)
    zero_mask = lens[:, 0] <= 1e-8
    if np.any(zero_mask):
        out[zero_mask] = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return np.ascontiguousarray(out, dtype=np.float32)


def _orient_faces_toward_normals(
    vertices: np.ndarray,
    faces: np.ndarray,
    ref_points: np.ndarray,
    ref_normals: np.ndarray,
) -> np.ndarray:
    if len(faces) == 0 or len(ref_points) == 0:
        return faces
    tri_centers = (
        vertices[faces[:, 0]] + vertices[faces[:, 1]] + vertices[faces[:, 2]]
    ) / 3.0
    v0 = vertices[faces[:, 0]].astype(np.float64)
    v1 = vertices[faces[:, 1]].astype(np.float64)
    v2 = vertices[faces[:, 2]].astype(np.float64)
    tri_norms = np.cross(v1 - v0, v2 - v0)
    tree = cKDTree(ref_points)
    _, nn = tree.query(tri_centers, k=1)
    dots = np.sum(tri_norms * ref_normals[nn], axis=1)
    if float(np.median(dots)) < 0.0:
        return np.ascontiguousarray(faces[:, [0, 2, 1]], dtype=np.uint32)
    return faces


def _estimate_and_orient_point_normals(
    points: np.ndarray,
    camera_centers: np.ndarray | None,
    *,
    k: int = 12,
) -> np.ndarray:
    n = len(points)
    if n < 3:
        return np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), (n, 1))

    sample = points if n <= 60_000 else points[:: max(1, n // 60_000)]
    tree = cKDTree(sample)
    kk = min(k, len(sample))
    _, idxs = tree.query(points, k=kk)
    if kk == 1:
        idxs = idxs[:, None]

    nbrs = sample[idxs]
    centered = nbrs - np.mean(nbrs, axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centered, centered) / float(max(1, kk))
    _, eigvecs = np.linalg.eigh(cov)
    normals = eigvecs[:, :, 0].astype(np.float64)

    if camera_centers is not None and len(camera_centers) > 0:
        mean_cam = np.mean(camera_centers.astype(np.float64), axis=0)
        to_cam = mean_cam[None, :] - points.astype(np.float64)
        flip = np.sum(normals * to_cam, axis=1) < 0.0
        normals[flip] *= -1.0
    else:
        center = np.mean(points.astype(np.float64), axis=0)
        outward = points.astype(np.float64) - center[None, :]
        if float(np.mean(np.sum(normals * outward, axis=1))) < 0.0:
            normals = -normals

    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.divide(normals, np.maximum(lens, 1e-8)).astype(np.float32)


def _transfer_colors_from_cloud(
    vertices: np.ndarray,
    cloud_points: np.ndarray,
    cloud_colors: np.ndarray | None,
) -> np.ndarray:
    if len(vertices) == 0:
        return np.empty((0, 3), dtype=np.uint8)
    if cloud_colors is None or len(cloud_colors) != len(cloud_points):
        return np.full((len(vertices), 3), 205, dtype=np.uint8)
    tree = cKDTree(cloud_points.astype(np.float64))
    _, nn = tree.query(vertices.astype(np.float64), k=1)
    return np.ascontiguousarray(cloud_colors[nn], dtype=np.uint8)


def _run_marching_cubes_volume(
    scalar_field: np.ndarray,
    origin: np.ndarray,
    voxel_size: float,
    *,
    level: float = 0.0,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if not np.any(mask) if mask is not None else False:
        raise ReconstructionError("No supported voxels remain to extract surface mesh.")
    try:
        verts_grid, faces, _normals, _vals = marching_cubes(
            scalar_field.astype(np.float32),
            level=float(level),
            spacing=(voxel_size, voxel_size, voxel_size),
            mask=mask,
            allow_degenerate=False,
        )
    except (ValueError, RuntimeError) as exc:
        raise ReconstructionError(f"Marching cubes found no valid zero-crossing surface: {exc}") from exc

    if len(verts_grid) == 0 or len(faces) == 0:
        raise ReconstructionError("Marching cubes extracted an empty mesh.")

    vertices = (verts_grid + origin[None, :]).astype(np.float32)
    return np.ascontiguousarray(vertices), np.ascontiguousarray(faces, dtype=np.uint32)


class SurfaceMesher(ABC):
    method: MeshMethod

    @abstractmethod
    def build(
        self,
        *,
        cloud: MeshPointCloudInput,
        views: Sequence[MeshViewInput],
        config: MeshingConfig,
        mesh_id: str,
    ) -> ReconstructedMesh:
        ...


class TSDFMarchingCubesMesher(SurfaceMesher):
    method: MeshMethod = "tsdf_marching_cubes"

    def build(
        self,
        *,
        cloud: MeshPointCloudInput,
        views: Sequence[MeshViewInput],
        config: MeshingConfig,
        mesh_id: str,
    ) -> ReconstructedMesh:
        if not views:
            raise ReconstructionError("TSDF + Marching Cubes requires at least one posed depth view.")

        use_open3d = config.engine == "open3d" or (config.engine == "auto" and is_open3d_available())
        if use_open3d:
            try:
                return self._build_open3d(cloud=cloud, views=views, config=config, mesh_id=mesh_id)
            except ImportError:
                if config.engine == "open3d":
                    raise

        return self._build_native(cloud=cloud, views=views, config=config, mesh_id=mesh_id)

    def _build_open3d(
        self,
        *,
        cloud: MeshPointCloudInput,
        views: Sequence[MeshViewInput],
        config: MeshingConfig,
        mesh_id: str,
    ) -> ReconstructedMesh:
        o3d = importlib.import_module("open3d")
        origin, vs, dims = _resolve_voxel_grid(
            cloud.points,
            requested_voxel_size=config.voxel_size,
            target_grid_dim=config.target_grid_dim,
            cap_voxels=False,
        )
        del origin, dims
        sdf_trunc = max(vs * max(config.sdf_trunc_voxels, 2.0), 1e-4)
        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=float(vs),
            sdf_trunc=float(sdf_trunc),
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )
        for v in views:
            h, w = v.depth.shape
            depth_clean = np.where(
                (v.mask if v.mask is not None else True) & np.isfinite(v.depth) & (v.depth > 1e-4),
                v.depth,
                0.0,
            ).astype(np.float32)
            pos_d = depth_clean[depth_clean > 1e-4]
            if pos_d.size == 0:
                continue
            d_trunc = float(np.quantile(pos_d, 0.995) * 1.15 + 0.5)
            color_u8 = np.ascontiguousarray(v.rgb, dtype=np.uint8)
            color_o3d = o3d.geometry.Image(color_u8)
            depth_o3d = o3d.geometry.Image(depth_clean)
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color_o3d,
                depth_o3d,
                depth_scale=1.0,
                depth_trunc=d_trunc,
                convert_rgb_to_intensity=False,
            )
            k_px = v.intrinsics.to_pixel_matrix(w, h).astype(np.float64)
            intr_o3d = o3d.camera.PinholeCameraIntrinsic(
                w,
                h,
                float(k_px[0, 0]),
                float(k_px[1, 1]),
                float(k_px[0, 2]),
                float(k_px[1, 2]),
            )
            volume.integrate(rgbd, intr_o3d, np.asarray(v.world_to_camera, dtype=np.float64))

        mesh_o3d = volume.extract_triangle_mesh()
        mesh_o3d.compute_vertex_normals()
        verts = np.asarray(mesh_o3d.vertices, dtype=np.float32)
        faces = np.asarray(mesh_o3d.triangles, dtype=np.uint32)
        if len(verts) == 0 or len(faces) == 0:
            raise ReconstructionError("Open3D TSDF integration produced an empty mesh.")
        norms = np.asarray(mesh_o3d.vertex_normals, dtype=np.float32)
        cols = np.clip(np.round(np.asarray(mesh_o3d.vertex_colors) * 255.0), 0, 255).astype(np.uint8)
        return ReconstructedMesh(
            mesh_id=mesh_id,
            method=self.method,
            engine_used="open3d",
            vertices=np.ascontiguousarray(verts),
            faces=np.ascontiguousarray(faces),
            vertex_normals=np.ascontiguousarray(norms),
            vertex_colors=np.ascontiguousarray(cols),
            parameters={**config.to_dict(), "resolved_voxel_size": vs, "resolved_sdf_trunc": sdf_trunc},
        )

    def _build_native(
        self,
        *,
        cloud: MeshPointCloudInput,
        views: Sequence[MeshViewInput],
        config: MeshingConfig,
        mesh_id: str,
    ) -> ReconstructedMesh:
        origin, vs, (nx, ny, nz) = _resolve_voxel_grid(
            cloud.points,
            requested_voxel_size=config.voxel_size,
            target_grid_dim=config.target_grid_dim,
        )
        sdf_trunc = max(vs * max(config.sdf_trunc_voxels, 2.2), 1e-4)

        tsdf_sum = np.zeros((nx, ny, nz), dtype=np.float32)
        weight_sum = np.zeros((nx, ny, nz), dtype=np.float32)
        color_sum = np.zeros((nx, ny, nz, 3), dtype=np.float32)

        xs = origin[0] + np.arange(nx, dtype=np.float64) * vs
        ys = origin[1] + np.arange(ny, dtype=np.float64) * vs
        zs = origin[2] + np.arange(nz, dtype=np.float64) * vs
        yy, zz = np.meshgrid(ys, zs, indexing="ij")
        yy_f = yy.reshape(-1)
        zz_f = zz.reshape(-1)

        for view in views:
            h, w = view.depth.shape
            depth = np.asarray(view.depth, dtype=np.float32)
            valid_d = np.isfinite(depth) & (depth > 1e-4)
            if view.mask is not None:
                valid_d = valid_d & np.asarray(view.mask, dtype=bool)
            if not np.any(valid_d):
                continue

            w2c = np.asarray(view.world_to_camera, dtype=np.float64)
            k_px = view.intrinsics.to_pixel_matrix(w, h).astype(np.float64)
            fx, fy = float(k_px[0, 0]), float(k_px[1, 1])
            skew, cx, cy = float(k_px[0, 1]), float(k_px[0, 2]), float(k_px[1, 2])
            r0, r1, r2 = w2c[0, :3], w2c[1, :3], w2c[2, :3]
            t0, t1, t2 = float(w2c[0, 3]), float(w2c[1, 3]), float(w2c[2, 3])

            base_cx = yy_f * r0[1] + zz_f * r0[2] + t0
            base_cy = yy_f * r1[1] + zz_f * r1[2] + t1
            base_cz = yy_f * r2[1] + zz_f * r2[2] + t2

            for ix, x_val in enumerate(xs):
                cam_z = base_cz + x_val * r2[0]
                in_front = cam_z > 1e-3
                if not np.any(in_front):
                    continue
                cam_y = base_cy + x_val * r1[0]
                cam_x = base_cx + x_val * r0[0]

                inv_z = np.where(in_front, 1.0 / np.maximum(cam_z, 1e-3), 0.0)
                xn = cam_x * inv_z
                yn = cam_y * inv_z
                u = fx * xn + skew * yn + cx
                v = fy * yn + cy

                cols = np.round(u - 0.5).astype(np.int32)
                rows = np.round(v - 0.5).astype(np.int32)
                in_img = in_front & (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
                if not np.any(in_img):
                    continue

                flat_idx = np.nonzero(in_img)[0]
                c_ok = cols[flat_idx]
                r_ok = rows[flat_idx]
                obs_ok = valid_d[r_ok, c_ok]
                if not np.any(obs_ok):
                    continue

                flat_ok = flat_idx[obs_ok]
                c_hit = c_ok[obs_ok]
                r_hit = r_ok[obs_ok]
                d_obs = depth[r_hit, c_hit].astype(np.float64)
                sdf = d_obs - cam_z[flat_ok]

                in_band = sdf >= -sdf_trunc
                if not np.any(in_band):
                    continue

                flat_b = flat_ok[in_band]
                sdf_n = np.clip(sdf[in_band] / sdf_trunc, -1.0, 1.0).astype(np.float32)
                iy_b = flat_b // nz
                iz_b = flat_b % nz

                tsdf_sum[ix, iy_b, iz_b] += sdf_n
                weight_sum[ix, iy_b, iz_b] += 1.0
                color_sum[ix, iy_b, iz_b] += view.rgb[r_hit[in_band], c_hit[in_band]].astype(
                    np.float32
                )

        has_weight = weight_sum >= config.min_tsdf_weight
        tsdf_vol = np.divide(
            tsdf_sum,
            np.maximum(weight_sum, 1.0),
            out=np.ones_like(tsdf_sum),
            where=weight_sum > 0,
        )

        # Require both negative (behind surface) and positive (in front of surface) regions when sparse.
        vertices, faces = _run_marching_cubes_volume(
            tsdf_vol,
            origin,
            vs,
            level=0.0,
            mask=has_weight,
        )

        if cloud.normals is not None:
            faces = _orient_faces_toward_normals(vertices, faces, cloud.points, cloud.normals)

        v_idx = np.clip(np.round((vertices - origin[None, :]) / vs).astype(np.int32), 0, [nx - 1, ny - 1, nz - 1])
        v_w = weight_sum[v_idx[:, 0], v_idx[:, 1], v_idx[:, 2]]
        v_col_raw = color_sum[v_idx[:, 0], v_idx[:, 1], v_idx[:, 2]]
        has_vc = v_w > 0
        vertex_colors = np.zeros((len(vertices), 3), dtype=np.uint8)
        if np.any(has_vc):
            vertex_colors[has_vc] = np.clip(
                np.round(v_col_raw[has_vc] / v_w[has_vc, None]),
                0,
                255,
            ).astype(np.uint8)
        if np.any(~has_vc):
            vertex_colors[~has_vc] = _transfer_colors_from_cloud(
                vertices[~has_vc],
                cloud.points,
                cloud.colors,
            )

        vertex_normals = _compute_vertex_normals(vertices, faces)
        return ReconstructedMesh(
            mesh_id=mesh_id,
            method=self.method,
            engine_used="native",
            vertices=vertices,
            faces=faces,
            vertex_normals=vertex_normals,
            vertex_colors=vertex_colors,
            parameters={
                **config.to_dict(),
                "resolved_voxel_size": vs,
                "resolved_sdf_trunc": sdf_trunc,
                "grid_shape": [nx, ny, nz],
            },
        )


class ScreenedPoissonMesher(SurfaceMesher):
    method: MeshMethod = "poisson"

    def build(
        self,
        *,
        cloud: MeshPointCloudInput,
        views: Sequence[MeshViewInput],
        config: MeshingConfig,
        mesh_id: str,
    ) -> ReconstructedMesh:
        del views
        use_open3d = config.engine == "open3d" or (config.engine == "auto" and is_open3d_available())
        if use_open3d:
            try:
                return self._build_open3d(cloud=cloud, config=config, mesh_id=mesh_id)
            except ImportError:
                if config.engine == "open3d":
                    raise
        return self._build_native(cloud=cloud, config=config, mesh_id=mesh_id)

    def _build_open3d(
        self,
        *,
        cloud: MeshPointCloudInput,
        config: MeshingConfig,
        mesh_id: str,
    ) -> ReconstructedMesh:
        o3d = importlib.import_module("open3d")
        pts_in = np.asarray(cloud.points, dtype=np.float64)
        finite_pts = np.all(np.isfinite(pts_in), axis=1)
        pts_clean = pts_in[finite_pts]
        cols_clean = (
            np.asarray(cloud.colors, dtype=np.float64)[finite_pts]
            if cloud.colors is not None and len(cloud.colors) == len(pts_in)
            else None
        )

        normals_clean: np.ndarray | None = None
        if cloud.normals is not None and len(cloud.normals) == len(pts_in):
            nrms_sub = np.asarray(cloud.normals, dtype=np.float64)[finite_pts]
            nrm_len = np.linalg.norm(nrms_sub, axis=1)
            nrm_ok = np.all(np.isfinite(nrms_sub), axis=1) & (nrm_len > 1e-4)
            if float(np.mean(nrm_ok)) >= 0.8:
                pts_clean = pts_clean[nrm_ok]
                if cols_clean is not None:
                    cols_clean = cols_clean[nrm_ok]
                normals_clean = nrms_sub[nrm_ok] / nrm_len[nrm_ok, None]
        if normals_clean is None:
            normals_clean = _estimate_and_orient_point_normals(
                pts_clean,
                cloud.camera_centers,
            ).astype(np.float64)

        if len(pts_clean) < 16:
            raise ReconstructionError("Poisson reconstruction requires at least 16 oriented points.")

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_clean)
        pcd.normals = o3d.utility.Vector3dVector(normals_clean)
        if cols_clean is not None:
            pcd.colors = o3d.utility.Vector3dVector(cols_clean / 255.0)

        mesh_o3d, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd,
            depth=int(max(4, min(11, config.poisson_depth))),
            scale=1.1,
            linear_fit=False,
        )
        dens_np = np.asarray(densities, dtype=np.float64)
        if config.density_trim_quantile > 0 and len(dens_np) > 0:
            threshold = float(np.quantile(dens_np, min(0.5, max(0.0, config.density_trim_quantile))))
            remove_mask = dens_np < threshold
            if int(np.count_nonzero(~remove_mask)) >= 12:
                trimmed = o3d.geometry.TriangleMesh(mesh_o3d)
                trimmed.remove_vertices_by_mask(remove_mask)
                if len(trimmed.triangles) > 0:
                    mesh_o3d = trimmed
        mesh_o3d.compute_vertex_normals()

        verts = np.asarray(mesh_o3d.vertices, dtype=np.float32)
        faces = np.asarray(mesh_o3d.triangles, dtype=np.uint32)
        if len(verts) == 0 or len(faces) == 0:
            raise ReconstructionError("Open3D Poisson reconstruction produced an empty mesh.")
        v_norms = np.asarray(mesh_o3d.vertex_normals, dtype=np.float32)
        v_cols = (
            np.clip(np.round(np.asarray(mesh_o3d.vertex_colors) * 255.0), 0, 255).astype(np.uint8)
            if mesh_o3d.has_vertex_colors()
            else _transfer_colors_from_cloud(verts, cloud.points, cloud.colors)
        )
        return ReconstructedMesh(
            mesh_id=mesh_id,
            method=self.method,
            engine_used="open3d",
            vertices=np.ascontiguousarray(verts),
            faces=np.ascontiguousarray(faces),
            vertex_normals=np.ascontiguousarray(v_norms),
            vertex_colors=np.ascontiguousarray(v_cols),
            parameters=config.to_dict(),
        )

    def _build_native(
        self,
        *,
        cloud: MeshPointCloudInput,
        config: MeshingConfig,
        mesh_id: str,
    ) -> ReconstructedMesh:
        points = np.asarray(cloud.points, dtype=np.float32)
        normals = (
            np.asarray(cloud.normals, dtype=np.float32)
            if cloud.normals is not None
            else _estimate_and_orient_point_normals(points, cloud.camera_centers)
        )
        valid = np.all(np.isfinite(points), axis=1) & np.all(np.isfinite(normals), axis=1)
        pts_v = points[valid]
        nrm_v = normals[valid]
        if len(pts_v) < 16:
            raise ReconstructionError("Poisson reconstruction requires at least 16 oriented points.")

        origin, vs, (nx, ny, nz) = _resolve_voxel_grid(
            pts_v,
            requested_voxel_size=config.voxel_size,
            target_grid_dim=min(160, max(24, config.target_grid_dim)),
            padding_ratio=0.14,
        )

        # Trilinearly splat oriented point normals into vector field V on the regular lattice.
        vx = np.zeros((nx, ny, nz), dtype=np.float32)
        vy = np.zeros((nx, ny, nz), dtype=np.float32)
        vz = np.zeros((nx, ny, nz), dtype=np.float32)

        rel = (pts_v.astype(np.float64) - origin[None, :]) / vs
        ix0 = np.floor(rel[:, 0]).astype(np.int32)
        iy0 = np.floor(rel[:, 1]).astype(np.int32)
        iz0 = np.floor(rel[:, 2]).astype(np.int32)
        in_grid = (ix0 >= 0) & (ix0 < nx - 1) & (iy0 >= 0) & (iy0 < ny - 1) & (iz0 >= 0) & (iz0 < nz - 1)
        ix0, iy0, iz0 = ix0[in_grid], iy0[in_grid], iz0[in_grid]
        f = rel[in_grid] - np.stack([ix0, iy0, iz0], axis=1)
        nv = nrm_v[in_grid]

        for ox in (0, 1):
            wx = f[:, 0] if ox else (1.0 - f[:, 0])
            for oy in (0, 1):
                wxy = wx * (f[:, 1] if oy else (1.0 - f[:, 1]))
                for oz in (0, 1):
                    w = (wxy * (f[:, 2] if oz else (1.0 - f[:, 2]))).astype(np.float32)
                    tx, ty, tz = ix0 + ox, iy0 + oy, iz0 + oz
                    np.add.at(vx, (tx, ty, tz), nv[:, 0] * w)
                    np.add.at(vy, (tx, ty, tz), nv[:, 1] * w)
                    np.add.at(vz, (tx, ty, tz), nv[:, 2] * w)

        vx = gaussian_filter(vx, sigma=0.9)
        vy = gaussian_filter(vy, sigma=0.9)
        vz = gaussian_filter(vz, sigma=0.9)

        # Solve (lambda - Laplacian) chi = div(V) with Neumann BCs via orthonormal 3D DCT.
        div = (
            np.gradient(vx, vs, axis=0)
            + np.gradient(vy, vs, axis=1)
            + np.gradient(vz, vs, axis=2)
        )
        kx = np.arange(nx, dtype=np.float64)[:, None, None]
        ky = np.arange(ny, dtype=np.float64)[None, :, None]
        kz = np.arange(nz, dtype=np.float64)[None, None, :]
        eig = (2.0 / (vs * vs)) * (
            3.0
            - np.cos(math.pi * kx / float(nx))
            - np.cos(math.pi * ky / float(ny))
            - np.cos(math.pi * kz / float(nz))
        )
        # Positive screening term pins DC mode and stabilizes open surfaces.
        scr = max(1e-4, float(config.screening_lambda)) / (vs * vs + 1e-4)
        rhs_hat = dctn(div.astype(np.float64), type=2, norm="ortho")
        chi_hat = -rhs_hat / (eig + scr)
        chi = idctn(chi_hat, type=2, norm="ortho").astype(np.float32)

        sample_idx = np.clip(np.round(rel[in_grid]).astype(np.int32), 0, [nx - 1, ny - 1, nz - 1])
        iso_level = float(np.median(chi[sample_idx[:, 0], sample_idx[:, 1], sample_idx[:, 2]]))

        # Trim low-support balloon regions far from point observations.
        tree = cKDTree(pts_v.astype(np.float64))
        gx = origin[0] + np.arange(nx, dtype=np.float64) * vs
        gy = origin[1] + np.arange(ny, dtype=np.float64) * vs
        gz = origin[2] + np.arange(nz, dtype=np.float64) * vs
        mgx, mgy, mgz = np.meshgrid(gx, gy, gz, indexing="ij")
        grid_pts = np.stack([mgx.ravel(), mgy.ravel(), mgz.ravel()], axis=1)
        dists, _ = tree.query(grid_pts, k=1)
        max_dist = max(vs * max(config.max_support_voxels * 1.4, 2.8), float(np.quantile(dists, 0.25)) + vs)
        if config.density_trim_quantile > 0.0:
            max_dist *= max(0.45, 1.0 - config.density_trim_quantile * 2.0)
        support_mask = (dists.reshape(nx, ny, nz) <= max_dist)

        vertices, faces = _run_marching_cubes_volume(
            chi - iso_level,
            origin,
            vs,
            level=0.0,
            mask=support_mask,
        )
        faces = _orient_faces_toward_normals(vertices, faces, pts_v, nrm_v)
        v_colors = _transfer_colors_from_cloud(
            vertices,
            cloud.points,
            cloud.colors,
        )
        v_normals = _compute_vertex_normals(vertices, faces)
        return ReconstructedMesh(
            mesh_id=mesh_id,
            method=self.method,
            engine_used="native_spectral",
            vertices=vertices,
            faces=faces,
            vertex_normals=v_normals,
            vertex_colors=v_colors,
            parameters={**config.to_dict(), "resolved_voxel_size": vs, "grid_shape": [nx, ny, nz]},
        )


class PointCloudMarchingCubesMesher(SurfaceMesher):
    method: MeshMethod = "marching_cubes"

    def build(
        self,
        *,
        cloud: MeshPointCloudInput,
        views: Sequence[MeshViewInput],
        config: MeshingConfig,
        mesh_id: str,
    ) -> ReconstructedMesh:
        del views
        points = np.asarray(cloud.points, dtype=np.float32)
        normals = (
            np.asarray(cloud.normals, dtype=np.float32)
            if cloud.normals is not None
            else _estimate_and_orient_point_normals(points, cloud.camera_centers)
        )
        valid = np.all(np.isfinite(points), axis=1) & np.all(np.isfinite(normals), axis=1)
        pts_v = points[valid]
        nrm_v = normals[valid]
        if len(pts_v) < 12:
            raise ReconstructionError("Marching cubes requires at least 12 valid 3D points.")

        origin, vs, (nx, ny, nz) = _resolve_voxel_grid(
            pts_v,
            requested_voxel_size=config.voxel_size,
            target_grid_dim=min(160, max(24, config.target_grid_dim)),
        )

        tree = cKDTree(pts_v.astype(np.float64))
        gx = origin[0] + np.arange(nx, dtype=np.float64) * vs
        gy = origin[1] + np.arange(ny, dtype=np.float64) * vs
        gz = origin[2] + np.arange(nz, dtype=np.float64) * vs
        mgx, mgy, mgz = np.meshgrid(gx, gy, gz, indexing="ij")
        grid_pts = np.stack([mgx.ravel(), mgy.ravel(), mgz.ravel()], axis=1)

        kk = min(max(1, config.k_neighbors), len(pts_v))
        dists, nn_idx = tree.query(grid_pts, k=kk)
        if kk == 1:
            dists = dists[:, None]
            nn_idx = nn_idx[:, None]

        # Hoppe-style local tangent-plane weighted SDF restricted to point cloud support band.
        sigma_w = max(vs * 1.25, 1e-5)
        weights = np.exp(-0.5 * (dists / sigma_w) ** 2)
        w_sum = np.maximum(np.sum(weights, axis=1), 1e-12)
        delta = grid_pts[:, None, :] - pts_v[nn_idx].astype(np.float64)
        proj_sdf = np.sum(delta * nrm_v[nn_idx].astype(np.float64), axis=2)
        sdf_flat = np.sum(weights * proj_sdf, axis=1) / w_sum

        sdf_vol = gaussian_filter(sdf_flat.reshape(nx, ny, nz).astype(np.float32), sigma=0.6)
        min_d = dists[:, 0].reshape(nx, ny, nz)
        support_mask = min_d <= max(vs * config.max_support_voxels, vs * 1.6)

        vertices, faces = _run_marching_cubes_volume(
            sdf_vol,
            origin,
            vs,
            level=0.0,
            mask=support_mask,
        )
        faces = _orient_faces_toward_normals(vertices, faces, pts_v, nrm_v)
        v_colors = _transfer_colors_from_cloud(vertices, cloud.points, cloud.colors)
        v_normals = _compute_vertex_normals(vertices, faces)

        return ReconstructedMesh(
            mesh_id=mesh_id,
            method=self.method,
            engine_used="native",
            vertices=vertices,
            faces=faces,
            vertex_normals=v_normals,
            vertex_colors=v_colors,
            parameters={**config.to_dict(), "resolved_voxel_size": vs, "grid_shape": [nx, ny, nz]},
        )


_MESHERS: dict[MeshMethod, SurfaceMesher] = {
    "tsdf_marching_cubes": TSDFMarchingCubesMesher(),
    "poisson": ScreenedPoissonMesher(),
    "marching_cubes": PointCloudMarchingCubesMesher(),
}


def reconstruct_mesh(
    *,
    cloud: MeshPointCloudInput,
    views: Sequence[MeshViewInput],
    config: MeshingConfig,
    mesh_id: str,
) -> ReconstructedMesh:
    mesher = _MESHERS.get(config.method)
    if mesher is None:
        raise ValueError(f"Unsupported meshing method {config.method!r}.")
    return mesher.build(cloud=cloud, views=views, config=config, mesh_id=mesh_id)


def mesh_to_ply_bytes(mesh: ReconstructedMesh) -> bytes:
    """Serialize mesh into a binary little-endian PLY document with normals and RGB colors."""
    buf = io.BytesIO()
    header = "\n".join(
        [
            "ply",
            "format binary_little_endian 1.0",
            f"comment Inkray mesh ({mesh.method}, engine={mesh.engine_used})",
            f"element vertex {mesh.vertex_count}",
            "property float x",
            "property float y",
            "property float z",
            "property float nx",
            "property float ny",
            "property float nz",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            f"element face {mesh.face_count}",
            "property list uchar int vertex_indices",
            "end_header\n",
        ]
    ).encode("ascii")
    buf.write(header)

    if mesh.vertex_count > 0:
        v_dtype = np.dtype(
            [
                ("x", "<f4"),
                ("y", "<f4"),
                ("z", "<f4"),
                ("nx", "<f4"),
                ("ny", "<f4"),
                ("nz", "<f4"),
                ("r", "u1"),
                ("g", "u1"),
                ("b", "u1"),
            ]
        )
        v_rec = np.empty(mesh.vertex_count, dtype=v_dtype)
        v_rec["x"] = mesh.vertices[:, 0]
        v_rec["y"] = mesh.vertices[:, 1]
        v_rec["z"] = mesh.vertices[:, 2]
        v_rec["nx"] = mesh.vertex_normals[:, 0]
        v_rec["ny"] = mesh.vertex_normals[:, 1]
        v_rec["nz"] = mesh.vertex_normals[:, 2]
        v_rec["r"] = mesh.vertex_colors[:, 0]
        v_rec["g"] = mesh.vertex_colors[:, 1]
        v_rec["b"] = mesh.vertex_colors[:, 2]
        buf.write(v_rec.tobytes())

    if mesh.face_count > 0:
        f_dtype = np.dtype([("count", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
        f_rec = np.empty(mesh.face_count, dtype=f_dtype)
        f_rec["count"] = 3
        f_rec["i0"] = mesh.faces[:, 0].astype(np.int32)
        f_rec["i1"] = mesh.faces[:, 1].astype(np.int32)
        f_rec["i2"] = mesh.faces[:, 2].astype(np.int32)
        buf.write(f_rec.tobytes())

    return buf.getvalue()
