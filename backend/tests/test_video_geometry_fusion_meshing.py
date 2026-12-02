import numpy as np
import pytest

from app.geometry.depth import DepthMap
from app.geometry.intrinsics import CameraIntrinsics
from app.geometry.mask import ValidMask
from app.geometry.normals import NormalMap
from app.geometry.points import Points3D
from app.geometry.result import GeometryResult
from app.reconstruction.alignment import DepthAlignmentError, align_geometry_to_reference
from app.reconstruction.conventions import c2w_to_w2c, slerp_c2w_poses
from app.reconstruction.depth_fusion import (
    AlignedViewInput,
    DepthFusionConfig,
    compute_mean_camera_distance,
    fuse_aligned_depth_maps,
)
from app.reconstruction.meshing import (
    MeshPointCloudInput,
    MeshViewInput,
    MeshingConfig,
    mesh_to_ply_bytes,
    reconstruct_mesh,
)
from app.reconstruction.models import ReconstructionError, ReconstructionFramePose
from app.reconstruction.pointcloud_projection import (
    project_mesh_to_geometry,
    project_pointcloud_to_geometry,
)


def _make_intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        np.array([[1.1, 0.0, 0.5], [0.0, 1.1, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    )


def _make_pose(frame_index: int, cam_pos: tuple[float, float, float], yaw: float = 0.0) -> ReconstructionFramePose:
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    c2w = np.eye(4, dtype=np.float32)
    c2w[0, 0], c2w[0, 2] = c, s
    c2w[2, 0], c2w[2, 2] = -s, c
    c2w[:3, 3] = np.array(cam_pos, dtype=np.float32)
    return ReconstructionFramePose(
        frame_index=frame_index,
        timestamp_sec=frame_index * 0.1,
        is_keyframe=frame_index % 2 == 0,
        provenance="measured",
        camera_to_world=c2w,
        world_to_camera=c2w_to_w2c(c2w),
        intrinsics=_make_intrinsics(),
        confidence=0.95,
    )


def _ray_sphere_depth(
    pose: ReconstructionFramePose,
    width: int,
    height: int,
    center: tuple[float, float, float] = (0.0, 0.0, 2.5),
    radius: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render analytic camera-Z depth & world points for a sphere across camera viewpoints."""
    rays = pose.intrinsics.pixel_rays(width, height).astype(np.float64)
    rot_c2w = pose.camera_to_world[:3, :3].astype(np.float64)
    cam_origin = pose.camera_to_world[:3, 3].astype(np.float64)

    rays_w = rays @ rot_c2w.T
    ray_norms = np.linalg.norm(rays_w, axis=-1, keepdims=True)
    dirs_w = rays_w / np.maximum(ray_norms, 1e-8)

    oc = cam_origin - np.array(center, dtype=np.float64)
    b = np.sum(dirs_w * oc[None, None, :], axis=-1)
    c_term = float(np.dot(oc, oc) - radius * radius)
    disc = b * b - c_term
    hit = disc > 0.0

    t = np.where(hit, -b - np.sqrt(np.maximum(disc, 0.0)), np.nan)
    valid = hit & (t > 0.1)
    pts_w = cam_origin[None, None, :] + dirs_w * np.where(valid, t, 0.0)[..., None]
    w2c = pose.world_to_camera.astype(np.float64)
    pts_cam = pts_w @ w2c[:3, :3].T + w2c[:3, 3]
    depth = np.where(valid, pts_cam[..., 2], np.nan).astype(np.float32)
    return depth, valid, pts_w.astype(np.float32)


def test_align_geometry_recovers_scale_shift_with_outliers_and_flat_fallback() -> None:
    intr = _make_intrinsics()
    h, w = 36, 48
    uu = (np.arange(w, dtype=np.float32) + 0.5) / w
    vv = (np.arange(h, dtype=np.float32) + 0.5) / h
    gx, gy = np.meshgrid(uu, vv)
    mono_d = (1.2 + 0.8 * gx + 0.4 * gy).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    pts = intr.unproject_depth(mono_d)
    mono = GeometryResult(
        depth=DepthMap(mono_d),
        normals=NormalMap.from_points(pts),
        points=Points3D(pts),
        intrinsics=intr,
        mask=ValidMask(mask),
    )

    true_scale, true_shift = 2.4, 0.35
    ref_d = (true_scale * mono_d + true_shift).astype(np.float32)
    # Corrupt 10% with strong foreground/background outliers
    ref_d[2:6, 2:10] = 0.25
    ref_d[25:30, 30:40] = 28.0
    conf = np.full((h, w), 0.9, dtype=np.float32)

    aligned = align_geometry_to_reference(mono, ref_d, intr, reference_confidence=conf)
    assert not aligned.metrics.used_scale_only
    assert abs(aligned.metrics.scale - true_scale) < 0.06
    assert abs(aligned.metrics.shift - true_shift) < 0.1
    assert aligned.metrics.median_abs_rel_error < 0.015

    # Flat constant depth must fall back safely to scale-only without singular fit
    flat_d = np.full((h, w), 1.5, dtype=np.float32)
    flat_pts = intr.unproject_depth(flat_d)
    flat_mono = GeometryResult(
        depth=DepthMap(flat_d),
        normals=NormalMap.from_points(flat_pts),
        points=Points3D(flat_pts),
        intrinsics=intr,
        mask=ValidMask(mask),
    )
    flat_aligned = align_geometry_to_reference(flat_mono, np.full((h, w), 4.5, dtype=np.float32), intr)
    assert flat_aligned.metrics.used_scale_only
    assert abs(flat_aligned.metrics.scale - 3.0) < 1e-3
    assert np.allclose(flat_aligned.geometry.depth.data, 4.5, atol=1e-2)

    with pytest.raises(DepthAlignmentError):
        align_geometry_to_reference(mono, np.zeros((h, w), dtype=np.float32), intr)


def test_pointcloud_projection_resolves_occlusion_and_rejects_invalid_pose() -> None:
    pose = _make_pose(0, (0.0, 0.0, 0.0))
    xs, ys = np.meshgrid(np.linspace(-0.8, 0.8, 40), np.linspace(-0.8, 0.8, 40))
    wall_pts = np.stack([xs.ravel(), ys.ravel(), np.full(1600, 3.0)], axis=1).astype(np.float32)
    fg_xs, fg_ys = np.meshgrid(np.linspace(-0.15, 0.15, 16), np.linspace(-0.15, 0.15, 16))
    fg_pts = np.stack([fg_xs.ravel(), fg_ys.ravel(), np.full(256, 1.2)], axis=1).astype(np.float32)
    cloud = np.concatenate([wall_pts, fg_pts], axis=0)

    geom = project_pointcloud_to_geometry(cloud, pose, 64, 64)
    center_d = geom.depth.at_pixel(32, 32, geom.mask)
    outer_d = geom.depth.at_pixel(12, 12, geom.mask)
    assert center_d is not None and abs(center_d - 1.2) < 0.08
    assert outer_d is not None and abs(outer_d - 3.0) < 0.12

    invalid_pose = ReconstructionFramePose(
        frame_index=1,
        timestamp_sec=0.1,
        is_keyframe=False,
        provenance="invalid",
        camera_to_world=pose.camera_to_world,
        world_to_camera=pose.world_to_camera,
        intrinsics=pose.intrinsics,
        confidence=0.0,
    )
    with pytest.raises(ReconstructionError):
        project_pointcloud_to_geometry(cloud, invalid_pose, 64, 64)


def test_multiview_depth_fusion_consistency_filters_outliers_and_denoises() -> None:
    angles = [-0.25, -0.15, -0.05, 0.05, 0.15, 0.25]
    poses = [
        _make_pose(idx, (float(np.sin(a) * 0.9), 0.0, 2.5 - float(np.cos(a) * 2.5)), yaw=-a * 0.3)
        for idx, a in enumerate(angles)
    ]
    baseline = compute_mean_camera_distance(poses)
    assert baseline > 0.1

    w, h = 48, 36
    rng = np.random.default_rng(7)
    views: list[AlignedViewInput] = []
    for i, pose in enumerate(poses):
        d_true, valid, _ = _ray_sphere_depth(pose, w, h)
        noise = rng.normal(0.0, 0.004, size=(h, w)).astype(np.float32)
        d_noisy = np.where(valid, d_true + noise, np.nan).astype(np.float32)
        if i == 0:
            # Inject an isolated gross outlier patch in view 0 only -> must be filtered out
            d_noisy[h // 2 - 2 : h // 2 + 2, w // 2 - 2 : w // 2 + 2] = 0.7
        rgb = np.full((h, w, 3), 180, dtype=np.uint8)
        views.append(AlignedViewInput(frame_index=pose.frame_index, pose=pose, depth=d_noisy, mask=valid, rgb=rgb))

    cfg = DepthFusionConfig(
        source_views=5,
        min_valid_views=2,
        max_reproj_error_px=2.0,
        max_3d_dist_ratio=0.08,
    )
    out = fuse_aligned_depth_maps(views, poses, cfg, fusion_id="fusion_test")
    assert len(out.points_world) > 100
    assert out.normals_world.shape == out.points_world.shape

    # Check fused sphere points lie close to radius 0.85 around center (0, 0, 2.5)
    radii = np.linalg.norm(out.points_world - np.array([0.0, 0.0, 2.5], dtype=np.float32), axis=1)
    assert abs(float(np.median(radii)) - 0.85) < 0.03
    # Outlier at z=0.7 in view 0 must be rejected from fused view 0 depth
    assert views[0].depth[h // 2, w // 2] == pytest.approx(0.7, abs=1e-3)
    assert out.views[0].depth[h // 2, w // 2] == 0.0

    # Strict threshold rejects when no source view passes
    with pytest.raises(ReconstructionError):
        fuse_aligned_depth_maps(
            views,
            poses,
            DepthFusionConfig(source_views=5, min_valid_views=5, max_reproj_error_px=0.001, max_3d_dist_ratio=0.0001),
        )

    # Tight-baseline distant scene (baseline ~0.12, depth ~6.0) with ~1.5% noise must fuse cleanly with defaults
    far_poses = [_make_pose(idx, (0.04 * idx, 0.0, 0.0), yaw=0.0) for idx in range(4)]
    far_views = []
    for pose in far_poses:
        d_f, v_f, _ = _ray_sphere_depth(pose, w, h, center=(0.05, 0.0, 6.0), radius=1.5)
        noise_f = rng.normal(0.0, 0.04, size=(h, w)).astype(np.float32)
        far_views.append(
            AlignedViewInput(
                frame_index=pose.frame_index,
                pose=pose,
                depth=np.where(v_f, d_f + noise_f, np.nan).astype(np.float32),
                mask=v_f,
                rgb=np.full((h, w, 3), 180, dtype=np.uint8),
            )
        )
    far_out = fuse_aligned_depth_maps(far_views, far_poses, DepthFusionConfig(), fusion_id="far_default")
    assert len(far_out.points_world) > 400


def test_meshing_suite_tsdf_poisson_and_marching_cubes_reconstruct_sphere() -> None:
    # Full 6-sided view rig around sphere centered at (0, 0, 2.5) so all methods produce complete surfaces
    center = np.array([0.0, 0.0, 2.5], dtype=np.float32)
    radius = 0.85
    w, h = 48, 48
    mesh_views: list[MeshViewInput] = []
    pts_list: list[np.ndarray] = []
    norms_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    cam_centers: list[np.ndarray] = []

    yaws = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    for idx, yaw in enumerate(yaws):
        cam_pos = center + np.array([np.sin(yaw) * 2.2, 0.0, -np.cos(yaw) * 2.2], dtype=np.float32)
        pose = _make_pose(idx, (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])), yaw=-float(yaw))
        d, valid, pts_w = _ray_sphere_depth(pose, w, h, center=(0.0, 0.0, 2.5), radius=radius)
        rgb = np.full((h, w, 3), 200, dtype=np.uint8)
        mesh_views.append(
            MeshViewInput(
                frame_index=idx,
                depth=np.where(valid, d, 0.0).astype(np.float32),
                rgb=rgb,
                intrinsics=pose.intrinsics,
                world_to_camera=pose.world_to_camera,
                mask=valid,
            )
        )
        p_ok = pts_w[valid]
        n_ok = p_ok - center[None, :]
        n_ok = n_ok / np.maximum(np.linalg.norm(n_ok, axis=1, keepdims=True), 1e-6)
        pts_list.append(p_ok)
        norms_list.append(n_ok.astype(np.float32))
        cols_list.append(np.full((len(p_ok), 3), 200, dtype=np.uint8))
        cam_centers.append(cam_pos)

    cloud = MeshPointCloudInput(
        points=np.concatenate(pts_list, axis=0),
        colors=np.concatenate(cols_list, axis=0),
        normals=np.concatenate(norms_list, axis=0),
        camera_centers=np.stack(cam_centers, axis=0),
    )

    for method in ("tsdf_marching_cubes", "poisson", "marching_cubes"):
        cfg = MeshingConfig(method=method, engine="native", target_grid_dim=40)
        mesh = reconstruct_mesh(cloud=cloud, views=mesh_views, config=cfg, mesh_id=f"mesh_{method}")
        assert mesh.vertex_count > 40
        assert mesh.face_count > 40
        assert mesh.vertex_normals.shape == (mesh.vertex_count, 3)
        assert mesh.vertex_colors.shape == (mesh.vertex_count, 3)

        radii = np.linalg.norm(mesh.vertices - center[None, :], axis=1)
        assert abs(float(np.median(radii)) - radius) < 0.14

        ply = mesh_to_ply_bytes(mesh)
        assert ply.startswith(b"ply\nformat binary_little_endian 1.0")
        assert b"element vertex " in ply
        assert b"element face " in ply

        # Rasterizing the reconstructed 3D mesh into view 0 yields continuous hole-free depth & normals.
        cam0_pose = _make_pose(0, (0.0, 0.0, 0.3), yaw=0.0)
        proj_mesh_geom = project_mesh_to_geometry(
            mesh.vertices,
            mesh.faces,
            cam0_pose,
            64,
            64,
            vertex_normals_world=mesh.vertex_normals,
        )
        center_d = proj_mesh_geom.depth.at_pixel(32, 32, proj_mesh_geom.mask)
        assert center_d is not None
        # Front surface of sphere at z=2.5 with r=0.85 viewed from z=0.3 sits at depth ~1.35.
        assert abs(center_d - 1.35) < 0.15
        assert proj_mesh_geom.normals is not None
        center_n = proj_mesh_geom.normals.data[32, 32]
        assert np.all(np.isfinite(center_n))
        assert float(center_n[2]) < -0.5


def test_project_mesh_z_buffer_order_independence_and_mask_bounds() -> None:
    pose = _make_pose(0, (0.0, 0.0, 0.0), yaw=0.0)
    # Two overlapping quads covering center pixels: far plane at z=3.2 and near plane at z=1.5
    verts = np.array(
        [
            [-1.2, -1.2, 3.2],
            [1.2, -1.2, 3.2],
            [1.2, 1.2, 3.2],
            [-1.2, 1.2, 3.2],
            [-0.2, -0.2, 1.5],
            [0.2, -0.2, 1.5],
            [0.2, 0.2, 1.5],
            [-0.2, 0.2, 1.5],
        ],
        dtype=np.float32,
    )
    far_then_near = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.uint32)
    near_then_far = np.array([[4, 5, 6], [4, 6, 7], [0, 1, 2], [0, 2, 3]], dtype=np.uint32)

    g1 = project_mesh_to_geometry(verts, far_then_near, pose, 40, 40)
    g2 = project_mesh_to_geometry(verts, near_then_far, pose, 40, 40)

    d1 = g1.depth.at_pixel(20, 20, g1.mask)
    d2 = g2.depth.at_pixel(20, 20, g2.mask)
    assert d1 == pytest.approx(1.5, abs=1e-3)
    assert d2 == pytest.approx(1.5, abs=1e-3)

    # Outer region covered only by far quad keeps z=3.2; extreme corner outside [-1.2, 1.2] @ 3.2?
    # At z=3.2 and fx=1.1, pixel (34, 20) sees x_cam=(34.5/40 - 0.5)*3.2/1.1 = +1.05 -> hits far quad.
    far_d = g1.depth.at_pixel(34, 20, g1.mask)
    assert far_d == pytest.approx(3.2, abs=1e-3)

    from dataclasses import replace as dc_replace

    invalid_pose = dc_replace(_make_pose(1, (0.0, 0.0, 0.0)), provenance="invalid")
    with pytest.raises(ReconstructionError):
        project_mesh_to_geometry(verts, far_then_near, invalid_pose, 40, 40)


def test_build_reconstruction_mesh_skips_frame_decoding_for_poisson(tmp_path) -> None:
    from types import SimpleNamespace
    from app.reconstruction.cache import ReconstructionCache
    from app.reconstruction.models import (
        KeyframeReconstructionData,
        PreprocessTransform,
        VideoReconstructionMetadata,
        VideoReconstructionResult,
    )
    from app.reconstruction.service import build_reconstruction_mesh

    recon_cache = ReconstructionCache(tmp_path / "recon")
    w, h = 24, 24
    pose = _make_pose(0, (0.0, 0.0, 0.0), yaw=0.0)
    # Build a thick hemispherical shell so Screened Poisson has >= 16 points
    rng = np.random.default_rng(7)
    phi = rng.uniform(0.0, np.pi, (h, w)).astype(np.float32)
    theta = rng.uniform(0.0, 2.0 * np.pi, (h, w)).astype(np.float32)
    pts_w = np.stack(
        [
            0.5 * np.sin(phi) * np.cos(theta),
            0.5 * np.sin(phi) * np.sin(theta),
            2.0 + 0.5 * np.cos(phi),
        ],
        axis=-1,
    ).astype(np.float32)
    depth = np.full((h, w), 2.0, dtype=np.float32)
    conf = np.ones((h, w), dtype=np.float32)
    rgb = np.full((h, w, 3), 180, dtype=np.uint8)

    recon_id = "f" * 64
    vid_id = "e" * 64
    meta = VideoReconstructionMetadata(
        reconstruction_id=recon_id,
        video_id=vid_id,
        backend="vggt",
        model_id="stub/vggt",
        created_at_iso="2026-11-22T00:00:00Z",
        camera_convention="opencv",
        depth_convention="camera_z",
        scale_unit="arbitrary",
        point_count=h * w,
        map_width=w,
        map_height=h,
        keyframe_indices=(0,),
        poses=(pose,),
    )
    recon_cache.put(
        VideoReconstructionResult(
            metadata=meta,
            keyframes=(
                KeyframeReconstructionData(
                    frame_index=0,
                    timestamp_sec=pose.timestamp_sec,
                    depth=depth,
                    confidence=conf,
                    points_world=pts_w,
                    rgb=rgb,
                    intrinsics=pose.intrinsics,
                    camera_to_world=pose.camera_to_world,
                    preprocess=PreprocessTransform(w, h, w, h, 0.0, 0.0, float(w), float(h)),
                ),
            ),
        )
    )

    class FailingDecoder:
        def iter_decoded_frames(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            raise AssertionError("Poisson meshing must not decode video frames.")

    dummy_video_store = SimpleNamespace(
        decoder=FailingDecoder(),
        get_metadata=lambda _vid: SimpleNamespace(width=w, height=h),
        get_source_path=lambda _vid: tmp_path / "dummy.mp4",
    )

    stored, cached = build_reconstruction_mesh(
        recon_cache=recon_cache,
        video_store=dummy_video_store,  # type: ignore[arg-type]
        reconstruction_id=recon_id,
        config=MeshingConfig(method="poisson", engine="native", target_grid_dim=28),
    )
    assert cached is False
    assert int(stored["face_count"]) > 20  # type: ignore[arg-type]


def test_fusion_job_runner_keyframes_only_and_batched_inference(tmp_path) -> None:
    import threading
    from types import SimpleNamespace
    from dataclasses import replace as dc_replace
    from app.cache.geometry_cache import InferenceParams
    from app.geometry.points import Points3D
    from app.reconstruction.cache import ReconstructionCache
    from app.reconstruction.models import (
        KeyframeReconstructionData,
        PreprocessTransform,
        VideoReconstructionMetadata,
        VideoReconstructionResult,
    )
    from app.video.jobs import ReconstructionJobRunner

    recon_cache = ReconstructionCache(tmp_path / "recon")
    w, h = 24, 24
    # Frame 0 and Frame 2 are keyframes; Frame 1 is interpolated (not keyframe).
    yaws = [0.0, 0.25, 0.5]
    poses = tuple(
        dc_replace(
            _make_pose(i, (float(np.sin(y) * 2.2), 0.0, float(-np.cos(y) * 2.2 + 2.5)), yaw=-y),
            is_keyframe=(i in (0, 2)),
            provenance="measured" if i in (0, 2) else "tracked",
        )
        for i, y in enumerate(yaws)
    )

    kfs = []
    for p in poses:
        if not p.is_keyframe:
            continue
        d, valid, pts_w = _ray_sphere_depth(p, w, h, center=(0.0, 0.0, 2.5), radius=0.85)
        kfs.append(
            KeyframeReconstructionData(
                frame_index=p.frame_index,
                timestamp_sec=p.timestamp_sec,
                depth=np.where(valid, d, np.nan).astype(np.float32),
                confidence=np.where(valid, 0.95, 0.0).astype(np.float32),
                points_world=pts_w,
                rgb=np.full((h, w, 3), 200, dtype=np.uint8),
                intrinsics=p.intrinsics,
                camera_to_world=p.camera_to_world,
                preprocess=PreprocessTransform(w, h, w, h, 0.0, 0.0, float(w), float(h)),
            )
        )

    recon_id = "a" * 64
    vid_id = "b" * 64
    meta = VideoReconstructionMetadata(
        reconstruction_id=recon_id,
        video_id=vid_id,
        backend="vggt",
        model_id="stub/vggt",
        created_at_iso="2026-11-22T00:00:00Z",
        camera_convention="opencv",
        depth_convention="camera_z",
        scale_unit="arbitrary",
        point_count=sum(int(np.isfinite(k.depth).sum()) for k in kfs),
        map_width=w,
        map_height=h,
        keyframe_indices=(0, 2),
        poses=poses,
    )
    recon_cache.put(VideoReconstructionResult(metadata=meta, keyframes=tuple(kfs)))

    call_log: list[tuple[str, int]] = []

    class StubDepthModel:
        model_id = "stub/moge-3"
        is_loaded = True

        def load(self) -> None:
            self.is_loaded = True

        def offload(self) -> None:
            self.is_loaded = False

        def run(self, rgb: np.ndarray) -> GeometryResult:
            frame_tag = int(rgb[0, 0, 0])
            call_log.append(("depth", frame_tag))
            p = poses[frame_tag]
            d, valid, _ = _ray_sphere_depth(p, w, h, center=(0.0, 0.0, 2.5), radius=0.85)
            d_clean = np.where(valid, d, np.nan).astype(np.float32)
            pts_cam = p.intrinsics.unproject_depth(d_clean)
            nrms = NormalMap.from_points(pts_cam)
            return GeometryResult(
                depth=DepthMap(d_clean),
                normals=nrms,
                points=Points3D(pts_cam),
                intrinsics=p.intrinsics,
                mask=ValidMask(valid),
            )

    class StubNormalModel:
        model_id = "stub/normals"
        is_loaded = True

        def load(self) -> None:
            self.is_loaded = True

        def offload(self) -> None:
            self.is_loaded = False

        def run(self, rgb: np.ndarray) -> NormalMap:
            frame_tag = int(rgb[0, 0, 0])
            call_log.append(("normal", frame_tag))
            n_arr = np.zeros((h, w, 3), dtype=np.float32)
            n_arr[..., 2] = -1.0
            return NormalMap(n_arr)

    class TaggedDecoder:
        def iter_decoded_frames(self, _path, _vmeta, *, target_size, indices):  # type: ignore[no-untyped-def]
            del target_size
            for idx in sorted(indices):
                # Encode frame index into pixel [0, 0, 0] to verify exact frames decoded
                yield idx, np.full((h, w, 3), idx, dtype=np.uint8)

    depth_model = StubDepthModel()
    normal_model = StubNormalModel()
    decoder = TaggedDecoder()
    video_store = SimpleNamespace(
        get_metadata=lambda _vid: SimpleNamespace(width=w, height=h),
        get_source_path=lambda _vid: tmp_path / "stub.mp4",
    )

    runner = ReconstructionJobRunner(
        video_store=video_store,  # type: ignore[arg-type]
        recon_cache=recon_cache,
        decoder=decoder,  # type: ignore[arg-type]
        selector=SimpleNamespace(),  # type: ignore[arg-type]
        reconstructors={},
        inference_lock=threading.Lock(),
        get_models=lambda: (depth_model, normal_model),
        offload_inactive=True,
        get_geometry_models=lambda: {"moge-3": (depth_model, InferenceParams(model_id="stub/moge-3"))},  # type: ignore[dict-item]
        get_normal_models=lambda: {"marigold-normals": normal_model},  # type: ignore[dict-item]
        get_default_geometry_model=lambda: "moge-3",
        get_default_normal_model=lambda: "marigold-normals",
    )
    try:
        job1 = runner.submit_fusion_job(
            recon_id,
            DepthFusionConfig(
                geometry_model="moge-3",
                refine_normals=True,
                normal_model="marigold-normals",
                keyframes_only=True,
                frame_stride=1,
                source_views=2,
                min_valid_views=1,
                max_reproj_error_px=3.0,
                max_3d_dist_ratio=0.15,
            ),
        )
        # Wait briefly for single-worker executor to finish
        for _ in range(100):
            st = runner.get_job(str(job1["job_id"]))
            if st and st["status"] in ("completed", "failed"):
                break
            threading.Event().wait(0.02)
        final1 = runner.get_job(str(job1["job_id"]))
        assert final1 is not None and final1["status"] == "completed"

        # keyframes_only=True skipped interpolated frame 1 and ran depth pass BEFORE normal pass
        assert call_log == [("depth", 0), ("depth", 2), ("normal", 0), ("normal", 2)]

        # Changing frame_stride when keyframes_only=True yields identical fusion_id
        job2 = runner.submit_fusion_job(
            recon_id,
            DepthFusionConfig(
                geometry_model="moge-3",
                refine_normals=True,
                normal_model="marigold-normals",
                keyframes_only=True,
                frame_stride=5,
                source_views=2,
                min_valid_views=1,
                max_reproj_error_px=3.0,
                max_3d_dist_ratio=0.15,
            ),
        )
        assert job2["fusion_id"] == job1["fusion_id"]
    finally:
        runner.shutdown()
