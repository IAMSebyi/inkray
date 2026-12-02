from pathlib import Path

import cv2
import numpy as np
import pytest

from app.geometry.intrinsics import CameraIntrinsics
from app.geometry.transforms import opencv_points_to_threejs
from app.inference.vggt import (
    normalize_confidence_map,
    preprocess_rgb_frames_for_vggt,
)
from app.reconstruction.cache import (
    ReconstructionCache,
    build_merged_pointcloud,
    build_reconstruction_cache_key,
)
from app.reconstruction.conventions import (
    c2w_to_w2c,
    map_model_intrinsics,
    opencv_c2w_to_threejs,
    project_world_points,
    slerp_c2w_poses,
    unproject_depth_to_world,
    w2c_to_c2w,
)
from app.reconstruction.models import (
    KeyframeReconstructionData,
    PreprocessTransform,
    ReconstructionFramePose,
    VideoReconstructionMetadata,
    VideoReconstructionResult,
)
from app.reconstruction.trajectory import (
    interpolate_camera_trajectory,
    refine_intermediate_poses_with_tracking,
)
from app.video.models import VideoFrameInfo


def _make_pose_c2w(yaw_rad: float, tx: float, tz: float) -> np.ndarray:
    c = np.cos(yaw_rad)
    s = np.sin(yaw_rad)
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    mat[:3, 3] = np.array([tx, 0.0, tz], dtype=np.float32)
    return mat


def test_pose_conversions_and_threejs_alignment() -> None:
    c2w = _make_pose_c2w(0.35, 1.2, -0.4)
    w2c = c2w_to_w2c(c2w)
    rebuilt = w2c_to_c2w(w2c)
    assert np.allclose(rebuilt, c2w, atol=1e-5)

    three = opencv_c2w_to_threejs(c2w)
    assert np.linalg.det(three[:3, :3]) == pytest.approx(1.0, abs=1e-5)

    # Local forward in OpenCV (+Z) matches local forward in Three.js (-Z)
    fwd_cv = c2w[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=np.float32)
    fwd_three = three[:3, :3] @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
    expected_three = opencv_points_to_threejs(fwd_cv)
    assert np.allclose(fwd_three, expected_three, atol=1e-5)

    # Slerp halfway should sit smoothly at midpoint angle & center
    c2w_end = _make_pose_c2w(0.85, 2.2, 0.6)
    mid = slerp_c2w_poses(c2w, c2w_end, 0.5)
    assert np.allclose(mid[:3, 3], np.array([1.7, 0.0, 0.1], dtype=np.float32), atol=1e-5)


def test_vggt_preprocess_unpad_and_reprojection_consistency() -> None:
    rgb = np.full((90, 160, 3), 120, dtype=np.uint8)
    batch, transforms = preprocess_rgb_frames_for_vggt([rgb], target_size=518)
    # 16:9 aspect-preserving tensor: 518 width, round((90 * 518 / 160) / 14) * 14 = 294 height
    assert batch.shape == (1, 3, 294, 518)
    tf = transforms[0]
    assert tf.source_width == 160
    assert tf.source_height == 90
    assert tf.model_width == 518
    assert tf.model_height == 294
    assert tf.crop_x1 == pytest.approx(0.0, abs=1e-4)
    assert tf.crop_y1 == pytest.approx(0.0, abs=1e-4)
    assert tf.crop_x2 == pytest.approx(518.0, abs=1e-4)
    assert tf.crop_y2 == pytest.approx(294.0, abs=1e-4)

    # Synthetic VGGT model-space K matching 518x294 with centered principal point
    k_model = np.array(
        [[260.0, 0.0, 259.0], [0.0, 260.0, 147.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    x1 = int(round(tf.crop_x1))
    y1 = int(round(tf.crop_y1))
    x2 = int(round(tf.crop_x2))
    y2 = int(round(tf.crop_y2))
    crop_w = x2 - x1
    crop_h = y2 - y1

    intrinsics = map_model_intrinsics(k_model, float(x1), float(y1), float(x2), float(y2))
    assert intrinsics.matrix[0, 2] == pytest.approx(0.5, abs=0.01)
    assert intrinsics.matrix[1, 2] == pytest.approx(0.5, abs=0.01)

    c2w = _make_pose_c2w(0.2, 0.5, -0.3)
    w2c = c2w_to_w2c(c2w)
    depth = np.full((crop_h, crop_w), 3.2, dtype=np.float32)
    world = unproject_depth_to_world(depth, intrinsics, c2w)

    r_idx, c_idx = 25, 40
    uv, proj_z = project_world_points(world[r_idx : r_idx + 1, c_idx], w2c, intrinsics, crop_w, crop_h)
    assert proj_z[0] == pytest.approx(3.2, abs=1e-4)
    assert uv[0, 0] == pytest.approx(c_idx + 0.5, abs=1e-3)
    assert uv[0, 1] == pytest.approx(r_idx + 0.5, abs=1e-3)

    # Mixed landscape + portrait aspect ratios pad symmetrically with black borders (0.0)
    portrait = np.full((160, 90, 3), 180, dtype=np.uint8)
    mixed_batch, mixed_tfs = preprocess_rgb_frames_for_vggt([rgb, portrait], target_size=518)
    assert mixed_batch.shape == (2, 3, 518, 518)
    assert float(mixed_batch[0, :, 0, 0].max()) == 0.0
    assert mixed_tfs[0].crop_y1 == pytest.approx(112.0, abs=1e-4)
    assert mixed_tfs[0].crop_y2 == pytest.approx(406.0, abs=1e-4)

    conf = normalize_confidence_map(np.array([[1.0, 2.0, 5.0]], dtype=np.float32))
    assert np.allclose(conf, np.array([[0.0, 0.5, 0.8]], dtype=np.float32), atol=1e-4)

    # Compressed VGGT expp1 logits (e.g. 1.000..1.08 on walls) stay usable instead of wiping to 0
    compressed = np.linspace(1.0001, 1.08, 64, dtype=np.float32).reshape(8, 8)
    norm_comp = normalize_confidence_map(compressed)
    assert float(np.median(norm_comp)) > 0.35
    assert float(norm_comp[0, 0]) < float(norm_comp[-1, -1])


def test_trajectory_interpolation_and_synthetic_pnp_tracking() -> None:
    w, h = 128, 96
    intrinsics = CameraIntrinsics(
        np.array([[1.1, 0.0, 0.5], [0.0, 1.1 * (w / h), 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    )
    k_px = intrinsics.to_pixel_matrix(w, h).astype(np.float64)

    # Rich textured world plane with grid + circles at Z = 3.0m
    rng = np.random.default_rng(7)
    pts3d = np.column_stack(
        [
            rng.uniform(-1.1, 1.1, size=180),
            rng.uniform(-0.8, 0.8, size=180),
            rng.uniform(2.5, 4.0, size=180),
        ]
    ).astype(np.float64)
    colors = rng.integers(60, 255, size=(180, 3), dtype=np.uint8)

    c2w_poses = [_make_pose_c2w(i * 0.03, i * 0.04, 0.0) for i in range(6)]
    frames_info = [
        VideoFrameInfo(index=i, timestamp_sec=i * 0.1, pts=i, duration_sec=0.1, is_keyframe=(i == 0))
        for i in range(6)
    ]

    rendered: list[np.ndarray] = []
    for c2w in c2w_poses:
        img = np.full((h, w, 3), 25, dtype=np.uint8)
        w2c = c2w_to_w2c(c2w)
        uv, z = project_world_points(pts3d, w2c, intrinsics, w, h)
        for p_idx in np.argsort(-z):
            if z[p_idx] <= 0.5:
                continue
            cx = int(round(uv[p_idx, 0] - 0.5))
            cy = int(round(uv[p_idx, 1] - 0.5))
            if 2 <= cx < w - 2 and 2 <= cy < h - 2:
                cv2.circle(img, (cx, cy), 2, tuple(int(c) for c in colors[p_idx]), -1)
        rendered.append(img)

    # Keyframe 0 and 5 carry exact depth & points maps
    def _kf_data(kf_idx: int) -> KeyframeReconstructionData:
        depth = np.full((h, w), 3.25, dtype=np.float32)
        w2c = c2w_to_w2c(c2w_poses[kf_idx])
        uv, z = project_world_points(pts3d, w2c, intrinsics, w, h)
        for p_idx in range(len(pts3d)):
            if z[p_idx] <= 0.5:
                continue
            cx = int(round(uv[p_idx, 0] - 0.5))
            cy = int(round(uv[p_idx, 1] - 0.5))
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        depth[ny, nx] = float(z[p_idx])
        world_map = unproject_depth_to_world(depth, intrinsics, c2w_poses[kf_idx])
        return KeyframeReconstructionData(
            frame_index=kf_idx,
            timestamp_sec=frames_info[kf_idx].timestamp_sec,
            depth=depth,
            confidence=np.ones((h, w), dtype=np.float32),
            points_world=world_map,
            rgb=rendered[kf_idx],
            intrinsics=intrinsics,
            camera_to_world=c2w_poses[kf_idx],
            preprocess=PreprocessTransform(w, h, 518, 518, 0.0, 64.0, 518.0, 454.0),
        )

    kf0 = _kf_data(0)
    kf5 = _kf_data(5)
    kf_poses = [
        ReconstructionFramePose(
            frame_index=0,
            timestamp_sec=0.0,
            is_keyframe=True,
            provenance="measured",
            camera_to_world=c2w_poses[0],
            world_to_camera=c2w_to_w2c(c2w_poses[0]),
            intrinsics=intrinsics,
            confidence=1.0,
        ),
        ReconstructionFramePose(
            frame_index=5,
            timestamp_sec=0.5,
            is_keyframe=True,
            provenance="measured",
            camera_to_world=c2w_poses[5],
            world_to_camera=c2w_to_w2c(c2w_poses[5]),
            intrinsics=intrinsics,
            confidence=1.0,
        ),
    ]

    baseline = interpolate_camera_trajectory(frames_info, kf_poses)
    assert len(baseline) == 6
    assert baseline[0].provenance == "measured"
    assert baseline[5].provenance == "measured"
    assert baseline[2].provenance == "interpolated"

    refined = refine_intermediate_poses_with_tracking(
        [(i, img) for i, img in enumerate(rendered)],
        [kf0, kf5],
        baseline,
    )
    assert refined[0].provenance == "measured"
    assert refined[5].provenance == "measured"
    # Frame 1 near kf0 and Frame 4 near kf5 must both track smoothly via bidirectional PnP
    assert refined[1].provenance == "tracked"
    assert refined[1].tracked_inliers >= 12
    assert np.allclose(refined[1].camera_to_world[:3, 3], c2w_poses[1][:3, 3], atol=0.10)
    assert refined[4].provenance == "tracked"
    assert refined[4].tracked_inliers >= 12
    assert np.allclose(refined[4].camera_to_world[:3, 3], c2w_poses[4][:3, 3], atol=0.10)

    # Blank/occluded frame must fall back to interpolated rather than producing fake tracked pose,
    # while non-blank subsequent frames recover via guided replenishment and backward tracking.
    occluded = [rendered[0], np.zeros_like(rendered[1]), *rendered[2:]]
    fallback = refine_intermediate_poses_with_tracking(
        [(i, img) for i, img in enumerate(occluded)],
        [kf0, kf5],
        baseline,
    )
    assert fallback[1].provenance == "interpolated"
    assert fallback[1].tracked_inliers == 0
    assert fallback[2].provenance == "tracked"
    assert fallback[4].provenance == "tracked"
    _ = k_px


def test_reconstruction_cache_roundtrip_and_corruption_recovery(tmp_path: Path) -> None:
    cache = ReconstructionCache(tmp_path / "recon_cache")
    video_id = "c" * 64
    rec_id = build_reconstruction_cache_key(video_id, "vggt", "facebook/VGGT-1B", [0, 3], 518)
    intrinsics = CameraIntrinsics(np.eye(3, dtype=np.float32))
    c2w = np.eye(4, dtype=np.float32)

    depth = np.full((16, 24), 2.0, dtype=np.float32)
    conf = np.full((16, 24), 0.8, dtype=np.float32)
    world = unproject_depth_to_world(depth, intrinsics, c2w)
    rgb = np.full((16, 24, 3), 200, dtype=np.uint8)
    tf = PreprocessTransform(24, 16, 518, 518, 0.0, 86.0, 518.0, 432.0)

    kfs = (
        KeyframeReconstructionData(0, 0.0, depth, conf, world, rgb, intrinsics, c2w, tf),
        KeyframeReconstructionData(3, 0.3, depth, conf, world, rgb, intrinsics, c2w, tf),
    )
    poses = tuple(
        ReconstructionFramePose(
            frame_index=k.frame_index,
            timestamp_sec=k.timestamp_sec,
            is_keyframe=True,
            provenance="measured",
            camera_to_world=c2w,
            world_to_camera=c2w_to_w2c(c2w),
            intrinsics=intrinsics,
            confidence=0.8,
        )
        for k in kfs
    )
    meta = VideoReconstructionMetadata(
        reconstruction_id=rec_id,
        video_id=video_id,
        backend="vggt",
        model_id="facebook/VGGT-1B",
        created_at_iso="2026-11-20T00:00:00+00:00",
        camera_convention="opencv",
        depth_convention="camera_z",
        scale_unit="arbitrary",
        point_count=0,
        map_width=24,
        map_height=16,
        keyframe_indices=(0, 3),
        poses=poses,
        submap_count=4,
        loop_edge_count=2,
        ba_applied=True,
    )
    stored = cache.put(VideoReconstructionResult(metadata=meta, keyframes=kfs))
    assert stored.point_count > 0
    assert stored.submap_count == 4
    assert stored.loop_edge_count == 2
    assert stored.ba_applied is True
    assert cache.get_metadata(rec_id) is not None
    assert cache.get_metadata("../escape") is None

    pc = cache.load_pointcloud_array(rec_id, "points")
    assert pc is not None
    _, shape, dtype = pc
    assert shape[1] == 3 and dtype == "float32"

    kf_depth = cache.load_keyframe_map_array(rec_id, 3, "depth")
    assert kf_depth is not None
    assert kf_depth[1] == (16, 24)

    # Corrupt keyframe npz on disk -> load rejects safely instead of crashing
    (tmp_path / "recon_cache" / rec_id / "keyframes" / "f_000003.npz").write_bytes(b"corrupt")
    assert cache.load_keyframe_map_array(rec_id, 3, "depth") is None


def test_merged_pointcloud_filters_low_confidence_outliers() -> None:
    intrinsics = CameraIntrinsics(np.eye(3, dtype=np.float32))
    c2w = np.eye(4, dtype=np.float32)
    h, w = 24, 24
    depth = np.full((h, w), 2.0, dtype=np.float32)
    conf = np.full((h, w), 0.85, dtype=np.float32)
    # Mark top rows as low-confidence sky outliers at extreme depth
    depth[:8, :] = 900.0
    conf[:8, :] = 0.05
    world = unproject_depth_to_world(depth, intrinsics, c2w)
    rgb = np.full((h, w, 3), 128, dtype=np.uint8)
    tf = PreprocessTransform(w, h, 28, 28, 0.0, 0.0, 28.0, 28.0)

    kf = KeyframeReconstructionData(0, 0.0, depth, conf, world, rgb, intrinsics, c2w, tf)
    pts, cols, out_conf = build_merged_pointcloud([kf])
    assert len(pts) == 16 * 24
    assert len(cols) == len(pts)
    assert float(pts[:, 2].max()) < 5.0
    assert float(out_conf.min()) >= 0.2


def test_unbounded_keyframe_caps_and_vggt_nc_backend_name() -> None:
    from app.inference.vggt import VGGTReconstructor
    from app.reconstruction.colmap import ColmapReconstructor
    from app.reconstruction.vipe import VipeReconstructor

    nc = VGGTReconstructor(backend_name="vggt-nc", model_id="facebook/VGGT-1B", max_keyframes=0)
    assert nc.backend_name == "vggt-nc"
    assert nc.max_keyframes == 0
    assert ColmapReconstructor(max_keyframes=0).max_keyframes == 0
    assert VipeReconstructor(max_keyframes=0).max_keyframes == 0


def test_refine_intermediate_poses_bounds_huge_interval_memory() -> None:
    h, w = 24, 32
    intrinsics = CameraIntrinsics(
        np.array([[1.0, 0.0, 0.5], [0.0, 1.0 * (w / h), 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    )
    yy, xx = np.mgrid[0:h, 0:w]
    base_pattern = (((xx // 4) % 2) * 110 + ((yy // 4) % 2) * 90 + 30).astype(np.uint8)
    rgb = np.stack([base_pattern, base_pattern, base_pattern], axis=-1)
    depth = np.full((h, w), 2.5, dtype=np.float32)
    conf = np.full((h, w), 0.9, dtype=np.float32)
    tf = PreprocessTransform(w, h, w, h, 0.0, 0.0, float(w), float(h))

    c2w_0 = _make_pose_c2w(0.0, 0.0, 0.0)
    c2w_end = _make_pose_c2w(0.0, 0.2, 0.0)
    kfs = [
        KeyframeReconstructionData(
            0,
            0.0,
            depth,
            conf,
            unproject_depth_to_world(depth, intrinsics, c2w_0),
            rgb,
            intrinsics,
            c2w_0,
            tf,
        ),
        KeyframeReconstructionData(
            560,
            560 / 24.0,
            depth,
            conf,
            unproject_depth_to_world(depth, intrinsics, c2w_end),
            rgb,
            intrinsics,
            c2w_end,
            tf,
        ),
    ]
    frames = [
        VideoFrameInfo(
            index=i,
            timestamp_sec=i / 24.0,
            pts=i,
            duration_sec=1.0 / 24.0,
            is_keyframe=(i in (0, 560)),
        )
        for i in range(561)
    ]
    anchor_poses = [
        ReconstructionFramePose(
            frame_index=0,
            timestamp_sec=0.0,
            is_keyframe=True,
            provenance="measured",
            camera_to_world=c2w_0,
            world_to_camera=c2w_to_w2c(c2w_0),
            intrinsics=intrinsics,
            confidence=0.9,
        ),
        ReconstructionFramePose(
            frame_index=560,
            timestamp_sec=560 / 24.0,
            is_keyframe=True,
            provenance="measured",
            camera_to_world=c2w_end,
            world_to_camera=c2w_to_w2c(c2w_end),
            intrinsics=intrinsics,
            confidence=0.9,
        ),
    ]
    baseline = interpolate_camera_trajectory(frames, anchor_poses)

    def _stream() -> list[tuple[int, np.ndarray]] | object:
        for idx in range(561):
            yield idx, rgb

    refined = refine_intermediate_poses_with_tracking(_stream(), kfs, baseline)
    assert len(refined) == 561
    assert refined[0].is_keyframe and refined[560].is_keyframe
    assert all(p.provenance in ("measured", "tracked", "interpolated") for p in refined)
