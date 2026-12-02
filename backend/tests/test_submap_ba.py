from collections.abc import Sequence
import math

import cv2
import numpy as np
import pytest

from app.geometry.intrinsics import CameraIntrinsics
from app.inference.vggt import VGGTReconstructor
from app.reconstruction.conventions import (
    c2w_to_w2c,
    project_world_points,
    unproject_depth_to_world,
)
from app.reconstruction.models import (
    KeyframeReconstructionData,
    PreprocessTransform,
    ReconstructionError,
    ReconstructionFramePose,
)
from app.reconstruction.submap_ba import (
    HomographySL4,
    Sim3Transform,
    SubmapEdge,
    SubmapResult,
    estimate_sim3_ransac,
    estimate_sim3_umeyama,
    estimate_sl4_dlt,
    estimate_sl4_ransac,
    merge_aligned_submaps,
    optimize_keyframes_bundle_adjustment,
    optimize_submap_pose_graph,
    optimize_submap_pose_graph_sl4,
    plan_overlapping_submaps,
)


def _rot_euler(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    ry = np.array([[np.cos(y), 0.0, np.sin(y)], [0.0, 1.0, 0.0], [-np.sin(y), 0.0, np.cos(y)]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(p), -np.sin(p)], [0.0, np.sin(p), np.cos(p)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0.0], [np.sin(r), np.cos(r), 0.0], [0.0, 0.0, 1.0]])
    return (ry @ rx @ rz).astype(np.float64)


def _make_c2w(yaw_deg: float, pitch_deg: float, tx: float, ty: float, tz: float) -> np.ndarray:
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = _rot_euler(yaw_deg, pitch_deg, 0.0).astype(np.float32)
    mat[:3, 3] = np.array([tx, ty, tz], dtype=np.float32)
    return mat


def _rot_err_deg(a: np.ndarray, b: np.ndarray) -> float:
    rel = a[:3, :3].astype(np.float64).T @ b[:3, :3].astype(np.float64)
    cos_v = max(-1.0, min(1.0, 0.5 * (float(np.trace(rel)) - 1.0)))
    return math.degrees(math.acos(cos_v))


def _make_texture_atlas(size: int = 512) -> np.ndarray:
    """Build a non-repeating multi-scale RGB texture atlas for continuous raycast scenes."""
    rng = np.random.default_rng(123)
    atlas = np.full((size, size, 3), 40, dtype=np.uint8)
    for _ in range(90):
        x0 = int(rng.integers(0, size - 48))
        y0 = int(rng.integers(0, size - 48))
        w0 = int(rng.integers(24, 96))
        h0 = int(rng.integers(24, 96))
        col = tuple(int(c) for c in rng.integers(50, 240, size=3))
        cv2.rectangle(atlas, (x0, y0), (x0 + w0, y0 + h0), col, -1)
    for _ in range(320):
        cx = int(rng.integers(12, size - 12))
        cy = int(rng.integers(12, size - 12))
        rad = int(rng.integers(3, 18))
        col = tuple(int(c) for c in rng.integers(30, 250, size=3))
        cv2.circle(atlas, (cx, cy), rad, col, -1, lineType=cv2.LINE_AA)
    return atlas


def _render_synthetic_scene(
    c2w_list: Sequence[np.ndarray],
    width: int = 240,
    height: int = 180,
) -> tuple[list[np.ndarray], list[np.ndarray], CameraIntrinsics]:
    """Ray-cast textured tilted planes and foreground panels at exact pixel centers."""
    intrinsics = CameraIntrinsics(
        np.array([[1.0, 0.0, 0.5], [0.0, width / float(height), 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    )
    atlas = _make_texture_atlas(512)
    rays_cam = intrinsics.pixel_rays(width, height).astype(np.float64)

    rgbs: list[np.ndarray] = []
    depths: list[np.ndarray] = []

    for c2w in c2w_list:
        rot = c2w[:3, :3].astype(np.float64)
        origin = c2w[:3, 3].astype(np.float64)
        rays_w = rays_cam @ rot.T

        # Slanted background wall: Z = 3.8 + 0.14 * X - 0.08 * Y
        denom_bg = rays_w[..., 2] - 0.14 * rays_w[..., 0] + 0.08 * rays_w[..., 1]
        num_bg = 3.8 + 0.14 * origin[0] - 0.08 * origin[1] - origin[2]
        t_best = np.where(denom_bg > 1e-4, num_bg / np.maximum(denom_bg, 1e-4), 10.0)
        p_bg = origin + t_best[..., None] * rays_w
        map_x = np.clip((p_bg[..., 0] + 2.6) * 72.0, 2.0, 509.0)
        map_y = np.clip((p_bg[..., 1] + 1.8) * 140.0, 2.0, 509.0)

        # Foreground panel 1: Z = 2.45 + 0.08 * X
        denom_1 = rays_w[..., 2] - 0.08 * rays_w[..., 0]
        num_1 = 2.45 + 0.08 * origin[0] - origin[2]
        t_1 = np.where(denom_1 > 1e-4, num_1 / np.maximum(denom_1, 1e-4), 1e6)
        p_1 = origin + t_1[..., None] * rays_w
        hit_1 = (
            (t_1 > 0.2)
            & (t_1 < t_best)
            & (p_1[..., 0] >= -0.75)
            & (p_1[..., 0] <= 0.10)
            & (p_1[..., 1] >= -0.45)
            & (p_1[..., 1] <= 0.45)
        )
        t_best = np.where(hit_1, t_1, t_best)
        map_x = np.where(hit_1, np.clip((p_1[..., 0] + 1.1) * 210.0, 2.0, 509.0), map_x)
        map_y = np.where(hit_1, np.clip((p_1[..., 1] + 0.6) * 200.0 + 230.0, 2.0, 509.0), map_y)

        # Foreground panel 2: Z = 2.75 - 0.10 * X
        denom_2 = rays_w[..., 2] + 0.10 * rays_w[..., 0]
        num_2 = 2.75 - 0.10 * origin[0] - origin[2]
        t_2 = np.where(denom_2 > 1e-4, num_2 / np.maximum(denom_2, 1e-4), 1e6)
        p_2 = origin + t_2[..., None] * rays_w
        hit_2 = (
            (t_2 > 0.2)
            & (t_2 < t_best)
            & (p_2[..., 0] >= 0.35)
            & (p_2[..., 0] <= 1.25)
            & (p_2[..., 1] >= -0.40)
            & (p_2[..., 1] <= 0.50)
        )
        t_best = np.where(hit_2, t_2, t_best)
        map_x = np.where(hit_2, np.clip(p_2[..., 0] * 210.0 + 60.0, 2.0, 509.0), map_x)
        map_y = np.where(hit_2, np.clip(p_2[..., 1] * 210.0 + 240.0, 2.0, 509.0), map_y)

        img = cv2.remap(
            atlas,
            map_x.astype(np.float32),
            map_y.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        rgbs.append(img)
        depths.append(t_best.astype(np.float32))

    return rgbs, depths, intrinsics


def test_plan_overlapping_submaps_invariants() -> None:
    single = plan_overlapping_submaps(8, window_size=10, overlap=3)
    assert len(single) == 1
    assert single[0].frame_positions == tuple(range(8))

    multi = plan_overlapping_submaps(18, window_size=10, overlap=3)
    assert [w.frame_positions for w in multi] == [
        tuple(range(0, 10)),
        tuple(range(7, 17)),
        tuple(range(14, 18)),
    ]
    for a, b in zip(multi, multi[1:]):
        assert len(set(a.frame_positions).intersection(b.frame_positions)) == 3

    tail_edge = plan_overlapping_submaps(11, window_size=10, overlap=3)
    assert [w.frame_positions for w in tail_edge] == [
        tuple(range(0, 10)),
        (7, 8, 9, 10),
    ]

    with pytest.raises(ReconstructionError):
        plan_overlapping_submaps(0, window_size=10, overlap=3)
    with pytest.raises(ReconstructionError):
        plan_overlapping_submaps(10, window_size=1, overlap=1)
    with pytest.raises(ReconstructionError):
        plan_overlapping_submaps(10, window_size=6, overlap=6)


def test_sim3_umeyama_and_ransac_with_outliers() -> None:
    rng = np.random.default_rng(77)
    src = rng.uniform(-3.0, 3.0, size=(300, 3))
    gt_sim3 = Sim3Transform(
        scale=2.35,
        rotation=_rot_euler(22.0, -34.0, 11.0),
        translation=np.array([1.8, -0.7, 3.1], dtype=np.float64),
    )
    dst = gt_sim3.transform_points(src) + rng.normal(0.0, 0.003, size=src.shape)

    clean = estimate_sim3_umeyama(src, dst)
    assert clean is not None
    assert clean.scale == pytest.approx(2.35, abs=0.01)
    assert np.allclose(clean.translation, gt_sim3.translation, atol=0.02)

    # Inject 30% gross outliers
    corrupted = dst.copy()
    corrupted[:90] += rng.uniform(6.0, 22.0, size=(90, 3))
    ransac = estimate_sim3_ransac(src, corrupted, min_inliers=20)
    assert ransac is not None
    est, inliers, med_err = ransac
    assert est.scale == pytest.approx(2.35, abs=0.03)
    assert np.allclose(est.translation, gt_sim3.translation, atol=0.05)
    assert np.allclose(est.rotation, gt_sim3.rotation, atol=0.02)
    assert int(np.sum(inliers[90:])) >= 200
    assert int(np.sum(inliers[:90])) == 0
    assert med_err < 0.02


def test_submap_pose_graph_loop_closure_removes_cumulative_drift() -> None:
    # Build 4 chained submaps with cumulative drift of (+4% scale, +3.5 deg yaw) per hop,
    # plus a loop closure tying submap 3 back to submap 0 at exact identity.
    true_transforms = [Sim3Transform.identity() for _ in range(4)]
    drift_step = Sim3Transform(
        scale=1.04,
        rotation=_rot_euler(3.5, 0.0, 0.0),
        translation=np.array([0.05, 0.0, -0.02], dtype=np.float64),
    )

    chained: list[Sim3Transform] = [Sim3Transform.identity()]
    seq_edges: list[SubmapEdge] = []
    for k in range(1, 4):
        seq_edges.append(
            SubmapEdge(
                dst_submap=k - 1,
                src_submap=k,
                rel_dst_from_src=drift_step,
                weight=1.0,
                inlier_count=100,
                is_loop=False,
            )
        )
        chained.append(chained[-1].compose(drift_step))

    # Ground truth loop edge asserts T_0^-1 * T_3 = I in global coordinates -> local_rel = T_0^-1 * I * T_3_gt = I
    # Since chained[3] drifted to drift_step^3 while true T_3 is Identity, the local relative measurement
    # between submap 0 and submap 3 (which should have been Identity) captures the negative of accumulated drift.
    assert chained[3].scale == pytest.approx(1.04**3, abs=1e-4)
    loop_edge = SubmapEdge(
        dst_submap=0,
        src_submap=3,
        rel_dst_from_src=true_transforms[3],
        weight=6.0,
        inlier_count=240,
        is_loop=True,
    )

    optimized = optimize_submap_pose_graph(4, chained, [*seq_edges, loop_edge])
    assert optimized[3].scale == pytest.approx(1.0, abs=0.02)
    loop_rot_err = math.degrees(
        math.acos(max(-1.0, min(1.0, 0.5 * (float(np.trace(optimized[3].rotation)) - 1.0))))
    )
    assert loop_rot_err < 1.5
    assert float(np.linalg.norm(optimized[3].translation)) < 0.04


def test_sparse_bundle_adjustment_recovers_perturbed_trajectory() -> None:
    gt_poses = [_make_c2w(i * 1.4, 0.0, i * 0.14, 0.0, 0.0) for i in range(8)]
    rgbs, depths, intr = _render_synthetic_scene(gt_poses)
    h, w = depths[0].shape
    tf = PreprocessTransform(w, h, 294, 210, 0.0, 0.0, 294.0, 210.0)

    # Perturb poses 1..7 and scale depths to simulate inter-submap misalignment
    rng = np.random.default_rng(11)
    kfs: list[KeyframeReconstructionData] = []
    pose_objs: list[ReconstructionFramePose] = []
    pre_trans_errs: list[float] = []

    for i, (gt_c2w, rgb, d_gt) in enumerate(zip(gt_poses, rgbs, depths)):
        if i == 0:
            c2w_noisy = gt_c2w.copy()
            d_noisy = d_gt.copy()
        else:
            delta_rot = _rot_euler(
                float(rng.uniform(-2.2, 2.2)),
                float(rng.uniform(-1.5, 1.5)),
                float(rng.uniform(-1.0, 1.0)),
            )
            c2w_noisy = gt_c2w.copy()
            c2w_noisy[:3, :3] = (gt_c2w[:3, :3].astype(np.float64) @ delta_rot).astype(np.float32)
            c2w_noisy[:3, 3] += rng.uniform(-0.04, 0.04, size=3).astype(np.float32)
            d_scale = float(rng.uniform(0.95, 1.05))
            d_noisy = (d_gt * np.float32(d_scale)).astype(np.float32)
            pre_trans_errs.append(float(np.linalg.norm(c2w_noisy[:3, 3] - gt_c2w[:3, 3])))

        conf = np.ones((h, w), dtype=np.float32)
        world = unproject_depth_to_world(d_noisy, intr, c2w_noisy)
        kfs.append(
            KeyframeReconstructionData(
                frame_index=i * 3,
                timestamp_sec=i * 0.1,
                depth=d_noisy,
                confidence=conf,
                points_world=world,
                rgb=rgb,
                intrinsics=intr,
                camera_to_world=c2w_noisy,
                preprocess=tf,
            )
        )
        pose_objs.append(
            ReconstructionFramePose(
                frame_index=i * 3,
                timestamp_sec=i * 0.1,
                is_keyframe=True,
                provenance="measured",
                camera_to_world=c2w_noisy,
                world_to_camera=c2w_to_w2c(c2w_noisy),
                intrinsics=intr,
                confidence=1.0,
            )
        )

    opt_kfs, opt_poses, track_count, ba_applied, reproj_err = optimize_keyframes_bundle_adjustment(
        kfs,
        pose_objs,
    )
    assert ba_applied is True
    assert track_count >= 25
    assert reproj_err is not None and reproj_err < 1.2

    # Symmetrical soft-gauge BA may shift global frame 0 slightly while tightly preserving internal structure.
    assert float(np.linalg.norm(opt_poses[0].camera_to_world[:3, 3] - gt_poses[0][:3, 3])) < 0.15

    opt_centers = np.stack([p.camera_to_world[:3, 3] for p in opt_poses], axis=0).astype(np.float64)
    gt_centers = np.stack([g[:3, 3] for g in gt_poses], axis=0).astype(np.float64)
    gauge_align = estimate_sim3_umeyama(opt_centers, gt_centers)
    assert gauge_align is not None
    assert 0.92 <= gauge_align.scale <= 1.08
    aligned_centers = gauge_align.transform_points(opt_centers)
    aligned_trans_errs = np.linalg.norm(aligned_centers - gt_centers, axis=1)

    rel_rot_errs = [
        _rot_err_deg(
            np.linalg.inv(opt_poses[0].camera_to_world) @ opt_poses[i].camera_to_world,
            np.linalg.inv(gt_poses[0]) @ gt_poses[i],
        )
        for i in range(1, len(gt_poses))
    ]
    assert float(np.mean(aligned_trans_errs)) < float(np.mean(pre_trans_errs)) * 0.65
    assert float(np.mean(rel_rot_errs)) < 1.0
    assert len(opt_kfs) == len(gt_poses)

    # Blank frames without visual tracks must gracefully bypass BA without altering poses
    blank_kfs = [
        KeyframeReconstructionData(
            frame_index=k.frame_index,
            timestamp_sec=k.timestamp_sec,
            depth=k.depth,
            confidence=k.confidence,
            points_world=k.points_world,
            rgb=np.zeros_like(k.rgb),
            intrinsics=k.intrinsics,
            camera_to_world=k.camera_to_world,
            preprocess=k.preprocess,
        )
        for k in kfs
    ]
    _, _, no_tracks, no_ba, _ = optimize_keyframes_bundle_adjustment(blank_kfs, pose_objs)
    assert no_tracks == 0
    assert no_ba is False


def test_vggt_reconstructor_submaps_align_arbitrary_local_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    gt_poses = [_make_c2w(i * 1.2, 0.0, i * 0.12, 0.0, 0.0) for i in range(14)]
    rgbs, depths, intr = _render_synthetic_scene(gt_poses, width=240, height=180)
    h, w = depths[0].shape
    tf = PreprocessTransform(w, h, 280, 210, 0.0, 0.0, 280.0, 210.0)

    # Distinct local Sim(3) gauge frames per submap (simulating independent VGGT windows)
    window_gauges = [
        Sim3Transform.identity(),
        Sim3Transform(
            scale=0.68,
            rotation=_rot_euler(18.0, -7.0, 4.0),
            translation=np.array([1.2, -0.5, 0.9], dtype=np.float64),
        ),
        Sim3Transform(
            scale=1.42,
            rotation=_rot_euler(-22.0, 9.0, -6.0),
            translation=np.array([-2.1, 0.8, -1.4], dtype=np.float64),
        ),
    ]

    reconstructor = VGGTReconstructor(
        max_keyframes=32,
        submap_size=6,
        submap_overlap=2,
        enable_bundle_adjustment=True,
    )

    def _fake_single_window(
        frames: Sequence[tuple[int, float, np.ndarray]],
        *,
        submap_index: int = 0,
    ) -> SubmapResult:
        gauge = window_gauges[submap_index]
        kfs_out: list[KeyframeReconstructionData] = []
        poses_out: list[ReconstructionFramePose] = []
        for frame_idx, ts_sec, _rgb in frames:
            pos = frame_idx // 2
            local_c2w = gauge.transform_c2w(gt_poses[pos])
            local_w2c = c2w_to_w2c(local_c2w)
            local_depth = (depths[pos] * np.float32(gauge.scale)).astype(np.float32)
            local_world = unproject_depth_to_world(local_depth, intr, local_c2w)
            conf = np.ones((h, w), dtype=np.float32) * 0.9
            kfs_out.append(
                KeyframeReconstructionData(
                    frame_index=frame_idx,
                    timestamp_sec=ts_sec,
                    depth=local_depth,
                    confidence=conf,
                    points_world=local_world,
                    rgb=rgbs[pos],
                    intrinsics=intr,
                    camera_to_world=local_c2w,
                    preprocess=tf,
                )
            )
            poses_out.append(
                ReconstructionFramePose(
                    frame_index=frame_idx,
                    timestamp_sec=ts_sec,
                    is_keyframe=True,
                    provenance="measured",
                    camera_to_world=local_c2w,
                    world_to_camera=local_w2c,
                    intrinsics=intr,
                    confidence=0.9,
                )
            )
        return SubmapResult(
            submap_index=submap_index,
            keyframes=tuple(kfs_out),
            poses=tuple(poses_out),
        )

    monkeypatch.setattr(reconstructor, "_run_single_window", _fake_single_window)

    inputs = [(i * 2, i * 0.1, rgbs[i]) for i in range(14)]
    result = reconstructor.reconstruct_keyframes(
        "d" * 64,
        inputs,
        reconstruction_id="e" * 64,
    )

    assert result.metadata.submap_count == 3
    assert result.metadata.keyframe_indices == tuple(i * 2 for i in range(14))
    assert len(result.keyframes) == 14
    assert len(result.metadata.poses) == 14

    for i, pose in enumerate(result.metadata.poses):
        assert float(np.linalg.norm(pose.camera_to_world[:3, 3] - gt_poses[i][:3, 3])) < 0.04
        assert _rot_err_deg(pose.camera_to_world, gt_poses[i]) < 1.5


def test_sl4_dlt_ransac_and_camera_projection_invariance() -> None:
    rng = np.random.default_rng(109)
    src = np.column_stack(
        [
            rng.uniform(-1.5, 1.5, size=240),
            rng.uniform(-1.1, 1.1, size=240),
            rng.uniform(2.0, 4.8, size=240),
        ]
    )
    h_raw = np.eye(4, dtype=np.float64)
    h_raw[:3, :3] = 1.12 * _rot_euler(8.0, -5.0, 3.0)
    h_raw[:3, 3] = np.array([0.25, -0.15, 0.3], dtype=np.float64)
    h_raw[3, :3] = np.array([0.04, -0.025, 0.055], dtype=np.float64)
    gt_sl4 = HomographySL4.from_matrix(h_raw)

    dst = gt_sl4.transform_points(src)
    dlt = estimate_sl4_dlt(src, dst)
    assert dlt is not None
    assert float(np.max(np.linalg.norm(dlt.transform_points(src) - dst, axis=1))) < 1e-6

    # Verify Sim(3) alone cannot remove projective focal/depth shear, while SL(4) upgrade does.
    dst_noisy = dst + rng.normal(0.0, 0.001, size=dst.shape)
    dst_noisy[:24] += rng.uniform(5.0, 12.0, size=(24, 3))
    sim_only = estimate_sim3_ransac(src, dst_noisy, min_inliers=24)
    assert sim_only is not None
    upgraded = estimate_sl4_ransac(src, dst_noisy, min_inliers=24, base_sim3_result=sim_only)
    assert upgraded is not None
    _, est_sl4, inliers, med_sl4 = upgraded
    assert est_sl4 is not None
    assert int(np.sum(inliers[24:])) >= 190
    assert int(np.sum(inliers[:24])) == 0
    assert med_sl4 < sim_only[2] * 0.5

    # Pure planar points must not overfit 15-DoF SL(4).
    planar_src = np.column_stack(
        [rng.uniform(-1.0, 1.0, size=60), rng.uniform(-1.0, 1.0, size=60), np.full(60, 2.5)]
    )
    assert estimate_sl4_dlt(planar_src, planar_src) is None

    # Exact camera projection invariance under SL(4) world transform + RQ camera update.
    c2w_loc = _make_c2w(4.0, -3.0, 0.1, -0.05, 0.15)
    intr_loc = CameraIntrinsics(
        np.array([[1.05, 0.0, 0.5], [0.0, 1.4, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    )
    c2w_new, intr_new, ok = gt_sl4.transform_camera_and_intrinsics(c2w_loc, intr_loc, 240, 180)
    assert ok is True
    uv_loc, z_loc = project_world_points(src, c2w_to_w2c(c2w_loc), intr_loc, 240, 180)
    uv_glob, z_glob = project_world_points(dst, c2w_to_w2c(c2w_new), intr_new, 240, 180)
    mask_vis = (z_loc > 0.2) & (z_glob > 0.2)
    assert np.allclose(uv_glob[mask_vis], uv_loc[mask_vis], atol=1e-2)


def test_sl4_submap_merge_corrects_projective_focal_drift() -> None:
    gt_poses = [_make_c2w(i * 1.5, 0.0, i * 0.14, 0.0, 0.0) for i in range(10)]
    rgbs, depths, intr = _render_synthetic_scene(gt_poses, width=240, height=180)
    h, w = depths[0].shape
    tf = PreprocessTransform(w, h, 280, 210, 0.0, 0.0, 280.0, 210.0)

    # Apply a non-rigid projective warp inside submap 1 local coordinates (focal/depth skew).
    h_warp = np.eye(4, dtype=np.float64)
    h_warp[:3, :3] = 1.08 * _rot_euler(6.0, -4.0, 2.0)
    h_warp[:3, 3] = np.array([0.18, -0.1, 0.25], dtype=np.float64)
    h_warp[3, :3] = np.array([0.035, -0.02, 0.045], dtype=np.float64)
    gt_glob_from_loc1 = HomographySL4.from_matrix(h_warp)
    loc1_from_glob = gt_glob_from_loc1.inverse()

    def _build_submap(indices: Sequence[int], *, sub_idx: int, warp: HomographySL4 | None) -> SubmapResult:
        kfs_out: list[KeyframeReconstructionData] = []
        poses_out: list[ReconstructionFramePose] = []
        for idx in indices:
            gt_world = unproject_depth_to_world(depths[idx], intr, gt_poses[idx])
            if warp is None:
                c2w_l, intr_l, d_l, world_l = gt_poses[idx], intr, depths[idx], gt_world
            else:
                c2w_l, intr_l, ok = warp.transform_camera_and_intrinsics(gt_poses[idx], intr, w, h)
                assert ok
                w2c_l = c2w_to_w2c(c2w_l).astype(np.float64)
                pts_l = warp.transform_points(gt_world.reshape(-1, 3)).reshape(h, w, 3)
                d_l = ((pts_l @ w2c_l[2, :3]) + w2c_l[2, 3]).astype(np.float32)
                world_l = unproject_depth_to_world(d_l, intr_l, c2w_l)
            kfs_out.append(
                KeyframeReconstructionData(
                    frame_index=idx * 2,
                    timestamp_sec=idx * 0.1,
                    depth=d_l,
                    confidence=np.ones((h, w), dtype=np.float32) * 0.9,
                    points_world=world_l,
                    rgb=rgbs[idx],
                    intrinsics=intr_l,
                    camera_to_world=c2w_l,
                    preprocess=tf,
                )
            )
            poses_out.append(
                ReconstructionFramePose(
                    frame_index=idx * 2,
                    timestamp_sec=idx * 0.1,
                    is_keyframe=True,
                    provenance="measured",
                    camera_to_world=c2w_l,
                    world_to_camera=c2w_to_w2c(c2w_l),
                    intrinsics=intr_l,
                    confidence=0.9,
                )
            )
        return SubmapResult(sub_idx, tuple(kfs_out), tuple(poses_out))

    sub0 = _build_submap(range(0, 6), sub_idx=0, warp=None)
    sub1 = _build_submap(range(3, 10), sub_idx=1, warp=loc1_from_glob)

    merged_sim3 = merge_aligned_submaps([sub0, sub1], enable_bundle_adjustment=False, use_sl4=False)
    merged_sl4 = merge_aligned_submaps([sub0, sub1], enable_bundle_adjustment=False, use_sl4=True)
    assert merged_sl4.alignment_group == "sl4"

    err_sim3 = max(
        float(np.linalg.norm(p.camera_to_world[:3, 3] - gt_poses[i][:3, 3]))
        for i, p in enumerate(merged_sim3.poses)
    )
    err_sl4 = max(
        float(np.linalg.norm(p.camera_to_world[:3, 3] - gt_poses[i][:3, 3]))
        for i, p in enumerate(merged_sl4.poses)
    )
    assert err_sl4 < 0.02
    assert err_sl4 < err_sim3 * 0.25


def test_sl4_pose_graph_loop_closure_removes_projective_drift() -> None:
    h_step = np.eye(4, dtype=np.float64)
    h_step[:3, :3] = 1.03 * _rot_euler(2.5, -1.0, 0.5)
    h_step[:3, 3] = np.array([0.04, -0.02, 0.03], dtype=np.float64)
    h_step[3, :3] = np.array([0.015, -0.01, 0.02], dtype=np.float64)
    drift_sl4 = HomographySL4.from_matrix(h_step)
    drift_sim3 = Sim3Transform(1.03, _rot_euler(2.5, -1.0, 0.5), np.array([0.04, -0.02, 0.03]))

    chained_sl4 = [HomographySL4.identity()]
    seq_edges: list[SubmapEdge] = []
    for k in range(1, 4):
        seq_edges.append(
            SubmapEdge(
                dst_submap=k - 1,
                src_submap=k,
                rel_dst_from_src=drift_sim3,
                weight=1.0,
                inlier_count=120,
                is_loop=False,
                rel_sl4_dst_from_src=drift_sl4,
            )
        )
        chained_sl4.append(chained_sl4[-1].compose(drift_sl4))

    loop_edge = SubmapEdge(
        dst_submap=0,
        src_submap=3,
        rel_dst_from_src=Sim3Transform.identity(),
        weight=6.0,
        inlier_count=260,
        is_loop=True,
        rel_sl4_dst_from_src=HomographySL4.identity(),
    )
    opt_sl4 = optimize_submap_pose_graph_sl4(4, chained_sl4, [*seq_edges, loop_edge])

    probe = np.array([[-0.8, -0.6, 1.5], [0.9, 0.7, 2.8], [0.0, 0.2, 2.2]], dtype=np.float64)
    before_err = float(np.max(np.linalg.norm(chained_sl4[3].transform_points(probe) - probe, axis=1)))
    after_err = float(np.max(np.linalg.norm(opt_sl4[3].transform_points(probe) - probe, axis=1)))
    assert before_err > 0.2
    assert after_err < 0.06
