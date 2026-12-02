import hashlib
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import cv2
from fastapi import FastAPI
import numpy as np
import pytest
import torch
from torch import nn

from app.api.reconstructions import (
    DynamicOcclusionRequest,
    TrackSurfaceRequest,
    compute_dynamic_occlusions,
    get_occlusion_depths,
    get_occlusion_metadata,
    router as reconstructions_router,
)
from app.api.videos import router as videos_router
from app.cache.geometry_cache import InferenceParams
from app.config import Settings
from app.geometry.depth import DepthMap
from app.geometry.intrinsics import CameraIntrinsics
from app.geometry.mask import ValidMask
from app.geometry.points import Points3D
from app.geometry.result import GeometryResult
from app.inference.base import InferenceModel, ModelUnavailableError
from app.reconstruction.cache import ReconstructionCache
from app.reconstruction.conventions import c2w_to_w2c, project_world_points, unproject_depth_to_world
from app.reconstruction.dynamic_occlusion import (
    DynamicOcclusionConfig,
    build_background_alignment_mask,
    encode_quantized_occlusion_depths,
    run_dynamic_occlusion_pass,
)
from app.reconstruction.models import (
    KeyframeReconstructionData,
    PreprocessTransform,
    ReconstructionFramePose,
    VideoReconstructionMetadata,
    VideoReconstructionResult,
)
from app.reconstruction.point_tracker import (
    OpticalFlowLKTracker,
    PointTrackResult,
    TapNextPPTracker,
    create_point_tracker,
)
from app.reconstruction.service import run_surface_tracking
from app.reconstruction.surface_tracking import (
    compute_static_surface_stabilization,
    sample_surface_anchor_world_grid,
    track_dynamic_rigid_object,
)
from app.video.decoder import PyAVVideoDecoder
from app.video.jobs import ReconstructionJobRunner
from app.video.keyframe_selector import AdaptiveKeyframeSelector
from app.video.storage import VideoStore
from tests.test_video_pipeline import _encode_mp4_bytes, _make_textured_frame


def _make_intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    )


def _make_pose(frame_index: int, c2w: np.ndarray, intr: CameraIntrinsics) -> ReconstructionFramePose:
    c2w_f = np.asarray(c2w, dtype=np.float32)
    return ReconstructionFramePose(
        frame_index=frame_index,
        timestamp_sec=frame_index * 0.1,
        is_keyframe=frame_index == 0,
        provenance="measured",
        camera_to_world=c2w_f,
        world_to_camera=c2w_to_w2c(c2w_f),
        intrinsics=intr,
        confidence=1.0,
        tracked_inliers=100,
    )


def _make_rig_matrix(yaw_rad: float = 0.0, roll_rad: float = 0.0, t: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
    cr, sr = np.cos(roll_rad), np.sin(roll_rad)
    r_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    r_z = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = r_y @ r_z
    mat[:3, 3] = np.array(t, dtype=np.float64)
    return mat


def test_lk_tracker_bidirectional_tracks_textured_motion() -> None:
    rng = np.random.default_rng(7)
    base = np.zeros((160, 200), dtype=np.uint8)
    for y in range(0, 160, 8):
        for x in range(0, 200, 8):
            base[y : y + 8, x : x + 8] = int(rng.integers(40, 230))
    base = cv2.GaussianBlur(base, (5, 5), 1.1)

    dx_per_frame, dy_per_frame = 2.5, -1.5
    anchor_pos = 2
    frames: list[tuple[int, np.ndarray]] = []
    for f_i in range(5):
        m = np.float32([[1, 0, (f_i - anchor_pos) * dx_per_frame], [0, 1, (f_i - anchor_pos) * dy_per_frame]])
        warped = cv2.warpAffine(base, m, (200, 160), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        rgb = np.stack([warped, warped, warped], axis=-1)
        frames.append((f_i, rgb))

    queries_norm = np.array([[0.45, 0.50], [0.55, 0.45], [0.50, 0.55]], dtype=np.float32)
    tracker = OpticalFlowLKTracker(max_fb_error_px=2.0)
    res = tracker.track_points(frames, anchor_pos=anchor_pos, queries_norm=queries_norm)

    assert res.frame_indices == (0, 1, 2, 3, 4)
    assert res.tracks_norm.shape == (5, 3, 2)
    assert np.allclose(res.tracks_norm[anchor_pos], queries_norm, atol=1e-5)

    for f_i in range(5):
        exp_u = queries_norm[:, 0] + (f_i - anchor_pos) * dx_per_frame / 200.0
        exp_v = queries_norm[:, 1] + (f_i - anchor_pos) * dy_per_frame / 160.0
        assert np.all(res.visibility[f_i] > 0.8)
        assert np.allclose(res.tracks_norm[f_i, :, 0], exp_u, atol=0.01)
        assert np.allclose(res.tracks_norm[f_i, :, 1], exp_v, atol=0.01)


class _FakeOnlineTapNextPP(nn.Module):
    """Fake model matching TAPNextPP.track_frame returning (y, x) to exercise runtime swap guard."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def track_frame(
        self,
        bgr: np.ndarray,
        query_points_xy: np.ndarray | None = None,
        state: dict[str, object] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
        if state is None:
            assert query_points_xy is not None
            init_xy = np.asarray(query_points_xy, dtype=np.float32).copy()
            step = 0
        else:
            init_xy = np.asarray(state["init_xy"], dtype=np.float32)
            step = int(state["step"]) + 1  # type: ignore[arg-type]

        shift = np.array([step * 2.0, -step * 1.0], dtype=np.float32)
        pos_xy = init_xy + shift
        # Deliberately emit (y, x) on every step so TapNextPPTracker swaps axes back cleanly.
        pos_yx = pos_xy[:, ::-1].copy()
        vis = np.ones((len(pos_xy),), dtype=np.float32) * 0.95
        return torch.from_numpy(pos_yx), torch.from_numpy(vis), {"init_xy": init_xy, "step": step}


class _FakeBatchTapNext(nn.Module):
    """Fake core TAPNext forward(video, query_points) model returning (y, x) in process_size units."""

    def __init__(self, process_size: int) -> None:
        super().__init__()
        self.s = float(process_size)
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, *, video: torch.Tensor, query_points: torch.Tensor) -> tuple[torch.Tensor, None, torch.Tensor]:
        assert video.min().item() >= -1.01 and video.max().item() <= 1.01
        bsz, t_len, _, _, ch = video.shape
        assert bsz == 1 and ch == 3
        n_pts = query_points.shape[1]
        qy = query_points[0, :, 1]
        qx = query_points[0, :, 2]

        tracks = torch.zeros((1, t_len, n_pts, 2), dtype=torch.float32)
        vis_logits = torch.full((1, t_len, n_pts), 3.0, dtype=torch.float32)
        for ti in range(t_len):
            tracks[0, ti, :, 0] = qy - float(ti) * 1.0
            tracks[0, ti, :, 1] = qx + float(ti) * 2.0
        return tracks, None, vis_logits


def test_tapnextpp_tracker_bidirectional_online_and_batch() -> None:
    frames = [
        (i, np.full((80, 100, 3), 120, dtype=np.uint8))
        for i in range(5)
    ]
    queries = np.array([[0.20, 0.70], [0.75, 0.25]], dtype=np.float32)

    tracker_online = TapNextPPTracker(device="cpu", process_size=64)
    tracker_online._model = _FakeOnlineTapNextPP()
    tracker_online._model_kind = "tapnextpp"
    res_online = tracker_online.track_points(frames, anchor_pos=2, queries_norm=queries)

    assert res_online.backend_used == "tapnextpp"
    assert res_online.tracks_norm.shape == (5, 2, 2)
    assert np.allclose(res_online.tracks_norm[2], queries, atol=1e-5)
    # Forward step +2 shifts x by +4 px (= +0.04 norm), backward step -1 also runs forward in reversed sweep (+2 px).
    assert np.allclose(res_online.tracks_norm[4, 0], [0.24, 0.675], atol=1e-4)
    assert np.allclose(res_online.tracks_norm[0, 0], [0.24, 0.675], atol=1e-4)

    tracker_batch = TapNextPPTracker(device="cpu", process_size=128)
    tracker_batch._model = _FakeBatchTapNext(process_size=128)
    tracker_batch._model_kind = "tapnext_core"
    res_batch = tracker_batch.track_points(frames, anchor_pos=1, queries_norm=queries)
    assert np.allclose(res_batch.tracks_norm[1], queries, atol=1e-5)
    assert res_batch.tracks_norm[3, 0, 0] == pytest.approx(0.20 + 4.0 / 128.0, abs=1e-4)
    assert res_batch.tracks_norm[3, 0, 1] == pytest.approx(0.70 - 2.0 / 128.0, abs=1e-4)


def test_create_point_tracker_fallback_and_strict_error() -> None:
    lk = OpticalFlowLKTracker()

    class _UnavailableTap(TapNextPPTracker):
        def is_available(self) -> tuple[bool, str | None]:
            return False, "tapnet not installed"

    tap = _UnavailableTap(device="cpu")
    auto_selected = create_point_tracker("auto", tapnext_tracker=tap, lk_tracker=lk)
    assert auto_selected is lk

    with pytest.raises(ModelUnavailableError):
        create_point_tracker("tapnextpp", tapnext_tracker=tap, lk_tracker=lk)


def test_static_surface_stabilization_removes_camera_jitter_and_rejects_outliers() -> None:
    intr = _make_intrinsics()
    width, height = 640, 480

    # Anchor plane at z = 2.0 in OpenCV world coordinates.
    true_c2ws = [np.eye(4, dtype=np.float64) for _ in range(5)]
    poses_gt = [_make_pose(i, true_c2ws[i], intr) for i in range(5)]

    pts3, uvs_anchor = sample_surface_anchor_world_grid(
        world_position=[0.0, 0.0, 2.0],
        axis_u=[1.0, 0.0, 0.0],
        axis_v=[0.0, 1.0, 0.0],
        offset_u=0.0,
        offset_v=0.0,
        width_world=0.6,
        height_world=0.6,
        rotation_rad=0.0,
        anchor_pose=poses_gt[0],
        grid_size=5,
    )
    assert len(pts3) == 25

    tracks_norm = np.repeat(uvs_anchor[None, :, :], 5, axis=0).astype(np.float32)
    vis = np.ones((5, len(pts3)), dtype=np.float32)
    # Corrupt frame 4 with extreme out-of-frame outlier points -> stabilization should guard & fill cleanly.
    tracks_norm[4, :, 0] += 0.45
    tracks_norm[4, :, 1] -= 0.40

    # Inject 2-3 px jitter into poses 1 and 3 (shift camera center and small roll).
    jittered_poses = [
        poses_gt[0],
        _make_pose(1, _make_rig_matrix(yaw_rad=0.0025, roll_rad=0.004, t=(0.006, -0.005, 0.0)), intr),
        poses_gt[2],
        _make_pose(3, _make_rig_matrix(yaw_rad=-0.003, roll_rad=-0.003, t=(-0.005, 0.004, 0.0)), intr),
        poses_gt[4],
    ]

    track_res = PointTrackResult(
        frame_indices=(0, 1, 2, 3, 4),
        tracks_norm=tracks_norm,
        visibility=vis,
        backend_used="lk",
    )
    stab = compute_static_surface_stabilization(
        track_id="trk-stab",
        anchor_pos=0,
        poses=jittered_poses,
        world_points_3d=pts3,
        track_result=track_res,
        frame_width=width,
        frame_height=height,
    )
    assert stab.mode == "static_stabilize"
    assert np.allclose(stab.matrices_world[0], np.eye(4), atol=1e-5)

    # Check stabilized vertices project through jittered pose w2c_t onto ground-truth pixels (<0.6 px error).
    for check_i in (1, 3):
        m_w = stab.matrices_world[check_i].astype(np.float64)
        moved_pts = (m_w[:3, :3] @ pts3.T).T + m_w[:3, 3]
        uv_px, _ = project_world_points(moved_pts, jittered_poses[check_i].world_to_camera, intr, width, height)
        err_px = np.hypot(uv_px[:, 0] - uvs_anchor[:, 0] * width, uv_px[:, 1] - uvs_anchor[:, 1] * height)
        assert float(np.median(err_px)) < 0.6


def test_track_dynamic_rigid_object_se3_and_pnp_bridge() -> None:
    intr = _make_intrinsics()
    width, height = 640, 480
    poses = [_make_pose(i, np.eye(4, dtype=np.float32), intr) for i in range(5)]

    # Build a small 3D rigid grid (non-planar slight Z offset helps PnP conditioning + coplanar fallback).
    pts_obj_list: list[list[float]] = []
    for vy in np.linspace(-0.2, 0.2, 5):
        for ux in np.linspace(-0.2, 0.2, 5):
            z_off = 0.04 * np.sin(ux * 10.0) * np.cos(vy * 10.0)
            pts_obj_list.append([float(ux), float(vy), float(2.0 + z_off)])
    pts_obj = np.array(pts_obj_list, dtype=np.float64)

    anchor_pos = 2
    # Define smooth rigid SE(3) trajectory relative to anchor frame 2.
    gt_mats = [
        _make_rig_matrix(yaw_rad=(i - anchor_pos) * 0.08, t=((i - anchor_pos) * 0.06, (i - anchor_pos) * -0.03, 0.0))
        for i in range(5)
    ]

    tracks_norm = np.zeros((5, len(pts_obj), 2), dtype=np.float32)
    vis = np.ones((5, len(pts_obj)), dtype=np.float32)
    frame_depths: dict[int, tuple[np.ndarray, CameraIntrinsics]] = {}

    for t_i in range(5):
        pts_moved = (gt_mats[t_i][:3, :3] @ pts_obj.T).T + gt_mats[t_i][:3, 3]
        uv_px, z_t = project_world_points(pts_moved, poses[t_i].world_to_camera, intr, width, height)
        assert np.all(z_t > 0.1)
        uv_t = np.column_stack([uv_px[:, 0] / float(width), uv_px[:, 1] / float(height)]).astype(np.float32)
        tracks_norm[t_i] = uv_t

        # Provide frame depths only on frames (0, 2, 4); frames (1, 3) test temporal PnP bridging!
        if t_i in (0, 2, 4):
            d_map = np.zeros((height, width), dtype=np.float32)
            for pt_m, (px_f, py_f) in zip(pts_moved, uv_px, strict=True):
                px = int(round(float(px_f)))
                py = int(round(float(py_f)))
                cv2.circle(d_map, (px, py), 3, float(pt_m[2]), -1)
            frame_depths[t_i] = (d_map, intr)

    track_res = PointTrackResult(
        frame_indices=(0, 1, 2, 3, 4),
        tracks_norm=tracks_norm,
        visibility=vis,
        backend_used="tapnextpp",
    )
    res = track_dynamic_rigid_object(
        track_id="trk-dyn",
        anchor_pos=anchor_pos,
        poses=poses,
        object_points_world_t0=pts_obj,
        track_result=track_res,
        frame_width=width,
        frame_height=height,
        frame_depths=frame_depths,
    )

    assert res.mode == "dynamic_object"
    assert res.mean_inliers >= 20.0
    for t_i in range(5):
        m_est = res.matrices_world[t_i].astype(np.float64)
        pts_pred = (m_est[:3, :3] @ pts_obj.T).T + m_est[:3, 3]
        pts_gt = (gt_mats[t_i][:3, :3] @ pts_obj.T).T + gt_mats[t_i][:3, 3]
        mean_3d_err = float(np.mean(np.linalg.norm(pts_pred - pts_gt, axis=1)))
        assert mean_3d_err < 0.02


class _FakeGeoModel(InferenceModel[np.ndarray, GeometryResult]):
    def __init__(self, intr: CameraIntrinsics, fg_box: tuple[float, float, float, float]) -> None:
        self.intr = intr
        self.fg_box = fg_box

    def run(self, rgb: np.ndarray) -> GeometryResult:
        h, w = rgb.shape[:2]
        # Background linear ramp in Z [3.5 .. 4.5] so RANSAC recovers true scale + shift unambiguously.
        ys = np.linspace(3.5, 4.5, h, dtype=np.float32)[:, None]
        xs = np.linspace(-0.3, 0.3, w, dtype=np.float32)[None, :]
        z_true = np.broadcast_to(ys + xs, (h, w)).copy()

        # Unknown affine monocular scale=0.5, shift=1.0: z_mono = (z_true - 1.0) / 0.5
        z_mono = (z_true - 1.0) / 0.5

        # Moving foreground occluder inside exclusion box (should be masked out of alignment!).
        u0, v0, u1, v1 = self.fg_box
        x0, x1 = int(u0 * w), int(u1 * w)
        y0, y1 = int(v0 * h), int(v1 * h)
        # In aligned scale (0.5 * z_mono + 1.0), z_mono = 1.0 -> z_aligned = 1.5 (well in front of wall ~4.0!).
        z_mono[y0:y1, x0:x1] = 1.0

        pts = np.zeros((h, w, 3), dtype=np.float32)
        pts[..., 2] = z_mono
        mask = ValidMask(np.ones((h, w), dtype=bool))
        return GeometryResult(
            depth=DepthMap(z_mono),
            normals=None,
            points=Points3D(pts),
            intrinsics=self.intr,
            mask=mask,
        )


def test_dynamic_occlusion_mask_excludes_foreground_and_quantizes_roundtrip() -> None:
    intr = _make_intrinsics()
    h, w = 96, 128
    ys = np.linspace(3.5, 4.5, h, dtype=np.float32)[:, None]
    xs = np.linspace(-0.3, 0.3, w, dtype=np.float32)[None, :]
    ref_depth = np.broadcast_to(ys + xs, (h, w)).copy()
    ref_conf = np.ones((h, w), dtype=np.float32)
    fg_box = (0.35, 0.25, 0.65, 0.75)

    bg_weights = build_background_alignment_mask(ref_conf, [fg_box])
    assert np.all(bg_weights[int(0.35 * h) : int(0.65 * h), int(0.40 * w) : int(0.60 * w)] == 0.0)
    assert np.all(bg_weights[0:10, 0:10] == 1.0)

    poses = [_make_pose(i, np.eye(4, dtype=np.float32), intr) for i in range(2)]
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    frames_with_poses = [
        (0, rgb, poses[0], ref_depth, ref_conf),
        (1, rgb, poses[1], ref_depth, ref_conf),
    ]

    result = run_dynamic_occlusion_pass(
        occlusion_id="occ-1",
        reconstruction_id="rec-1",
        config=DynamicOcclusionConfig(
            geometry_model="moge-3",
            max_width=128,
            frame_stride=1,
            smooth_iterations=0,
            exclusion_boxes_norm=(fg_box,),
        ),
        frames_with_poses=frames_with_poses,
        geo_model=_FakeGeoModel(intr, fg_box),
        geo_params=InferenceParams(model_id="moge-3", max_image_size=128),
        prepare_fn=lambda: None,
    )

    assert result.frame_indices == (0, 1)
    assert result.depths_u16.shape == (2, h, w)
    decoded = result.depths_u16[0].astype(np.float32) * (result.depth_max / 65535.0)
    # Background aligns accurately to ~ref_depth while center foreground remains < 1.8m (< artwork depth).
    bg_err = float(np.median(np.abs(decoded[5:15, 5:20] - ref_depth[5:15, 5:20])))
    assert bg_err < 0.02
    assert float(decoded[h // 2, w // 2]) == pytest.approx(1.5, abs=0.05)

    # Check invalid-pixel encoding edge case
    arr = np.array([[[0.0, 2.5], [5.0, np.nan]]][0], dtype=np.float32)
    q, dmax = encode_quantized_occlusion_depths([arr], target_width=2, target_height=2)
    assert int(q[0, 0, 0]) == 0
    assert int(q[0, 1, 1]) == 0
    assert float(q[0, 0, 1]) * (dmax / 65535.0) == pytest.approx(2.5, abs=0.01)


def test_track_surface_and_dynamic_occlusion_api_endpoints(tmp_path: Path) -> None:
    intr = _make_intrinsics()
    fg_box = (0.35, 0.25, 0.65, 0.75)

    app = FastAPI()
    app.include_router(videos_router)
    app.include_router(reconstructions_router)
    route_paths = set(app.openapi()["paths"].keys())
    assert "/api/reconstructions/{reconstruction_id}/track-surface" in route_paths
    assert "/api/reconstructions/{reconstruction_id}/dynamic-occlusion" in route_paths
    assert "/api/reconstructions/{reconstruction_id}/occlusions/{occlusion_id}/depths" in route_paths

    decoder = PyAVVideoDecoder()
    video_store = VideoStore(tmp_path / "videos", decoder=decoder)
    recon_cache = ReconstructionCache(tmp_path / "recons")

    class _UnavailableTap(TapNextPPTracker):
        def is_available(self) -> tuple[bool, str | None]:
            return False, "tapnet not installed in test"

    lk_tracker = OpticalFlowLKTracker()
    tap_tracker = _UnavailableTap(device="cpu")
    geo_model = _FakeGeoModel(intr, fg_box)
    geo_params = InferenceParams(model_id="moge-3", max_image_size=128)
    inference_lock = threading.Lock()

    app.state.settings = Settings()
    app.state.video_store = video_store
    app.state.reconstruction_cache = recon_cache
    app.state.keyframe_selector = AdaptiveKeyframeSelector()
    app.state.inference_lock = inference_lock
    app.state.models = (geo_model,)
    app.state.default_geometry_model = "moge-3"
    app.state.geometry_models = {"moge-3": (geo_model, geo_params)}
    app.state.normal_models = {}
    app.state.point_trackers = {"tapnextpp": tap_tracker, "lk": lk_tracker}
    job_runner = ReconstructionJobRunner(
        video_store=video_store,
        recon_cache=recon_cache,
        decoder=decoder,
        selector=app.state.keyframe_selector,
        reconstructors={},
        inference_lock=inference_lock,
        get_models=lambda: app.state.models,
        offload_inactive=False,
        get_geometry_models=lambda: app.state.geometry_models,
        get_normal_models=lambda: app.state.normal_models,
        get_default_geometry_model=lambda: "moge-3",
        get_default_normal_model=lambda: "marigold-normals",
    )
    app.state.reconstruction_jobs = job_runner
    fake_req = SimpleNamespace(app=app)

    try:
        frames = [_make_textured_frame(128, 96, shift_x=i * 3) for i in range(5)]
        mp4_bytes = _encode_mp4_bytes(frames)
        fd, staged_path = video_store.create_staging_file(".mp4")
        try:
            os.write(fd, mp4_bytes)
        finally:
            os.close(fd)
        vid = hashlib.sha256(mp4_bytes).hexdigest()
        vmeta = video_store.finalize_staged_file(staged_path, vid, "track.mp4", "video/mp4")
        vid = vmeta.video_id

        recon_id = "0123456789abcdef0123456789abcdef"
        map_w, map_h = 64, 48
        ys = np.linspace(3.5, 4.5, map_h, dtype=np.float32)[:, None]
        xs = np.linspace(-0.3, 0.3, map_w, dtype=np.float32)[None, :]
        ref_depth = np.broadcast_to(ys + xs, (map_h, map_w)).copy()
        ref_conf = np.ones((map_h, map_w), dtype=np.float32)

        poses = tuple(_make_pose(i, np.eye(4, dtype=np.float32), intr) for i in range(5))
        c2w_id = np.eye(4, dtype=np.float32)
        world_pts = unproject_depth_to_world(ref_depth, intr, c2w_id)
        resized_rgb = cv2.resize(frames[0], (map_w, map_h), interpolation=cv2.INTER_AREA)
        tf = PreprocessTransform(128, 96, map_w, map_h, 0.0, 0.0, float(map_w), float(map_h))
        kf0 = KeyframeReconstructionData(
            frame_index=0,
            timestamp_sec=0.0,
            depth=ref_depth,
            confidence=ref_conf,
            points_world=world_pts,
            rgb=resized_rgb,
            intrinsics=intr,
            camera_to_world=c2w_id,
            preprocess=tf,
        )
        meta = VideoReconstructionMetadata(
            reconstruction_id=recon_id,
            video_id=vid,
            backend="vggt",
            model_id="stub/vggt",
            created_at_iso="2026-11-24T00:00:00+00:00",
            camera_convention="opencv",
            depth_convention="camera_z",
            scale_unit="arbitrary",
            point_count=map_w * map_h,
            map_width=map_w,
            map_height=map_h,
            keyframe_indices=(0,),
            poses=poses,
        )
        recon_cache.put(VideoReconstructionResult(metadata=meta, keyframes=(kf0,)))

        # 1. Dynamic occlusion async job + uint16 binary route handler
        occ_req = DynamicOcclusionRequest(
            geometry_model="moge-3",
            max_width=128,
            frame_stride=1,
            smooth_iterations=0,
            exclusion_boxes_norm=[list(fg_box)],
        )
        occ_job = compute_dynamic_occlusions(fake_req, recon_id, occ_req)  # type: ignore[arg-type]
        job_id = str(occ_job["job_id"])

        deadline = time.monotonic() + 15.0
        final_job: dict[str, object] = {}
        while time.monotonic() < deadline:
            polled = job_runner.get_job(job_id)
            assert polled is not None
            final_job = polled
            if final_job.get("status") in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert final_job.get("status") == "completed", final_job
        occlusion_id = str(final_job["occlusion_id"])

        occ_meta = get_occlusion_metadata(fake_req, recon_id, occlusion_id)  # type: ignore[arg-type]
        assert occ_meta["frame_indices"] == [0, 1, 2, 3, 4]
        w_out = int(occ_meta["width"])  # type: ignore[arg-type]
        h_out = int(occ_meta["height"])  # type: ignore[arg-type]
        d_max = float(occ_meta["depth_max"])  # type: ignore[arg-type]

        occ_bin_resp = get_occlusion_depths(fake_req, recon_id, occlusion_id)  # type: ignore[arg-type]
        depths_u16 = np.frombuffer(occ_bin_resp.body, dtype=np.uint16).reshape((5, h_out, w_out))
        center_depth = float(depths_u16[2, h_out // 2, w_out // 2]) * (d_max / 65535.0)
        assert center_depth == pytest.approx(1.5, abs=0.05)

        # 2. Static stabilization (auto fallback to lk) + cache roundtrip
        stab_req = TrackSurfaceRequest(
            anchor_frame_index=0,
            mode="static_stabilize",
            tracker_backend="auto",
            world_position=[0.0, 0.0, 4.0],
            axis_u=[1.0, 0.0, 0.0],
            axis_v=[0.0, 1.0, 0.0],
            offset_u=0.0,
            offset_v=0.0,
            width_world=1.2,
            height_world=0.9,
            rotation_rad=0.0,
        )
        stab_res, stab_cached_flag = run_surface_tracking(
            recon_cache=recon_cache,
            video_store=video_store,
            inference_lock=inference_lock,
            get_models=lambda: app.state.models,
            offload_inactive=False,
            tapnext_tracker=tap_tracker,
            lk_tracker=lk_tracker,
            reconstruction_id=recon_id,
            anchor_frame_index=stab_req.anchor_frame_index,
            mode=stab_req.mode,
            tracker_backend=stab_req.tracker_backend,
            world_position=stab_req.world_position,
            axis_u=stab_req.axis_u,
            axis_v=stab_req.axis_v,
            offset_u=stab_req.offset_u,
            offset_v=stab_req.offset_v,
            width_world=stab_req.width_world,
            height_world=stab_req.height_world,
            rotation_rad=stab_req.rotation_rad,
        )
        assert stab_cached_flag is False
        assert stab_res["tracker_used"] == "lk"
        assert len(stab_res["matrices_world"]) == 5  # type: ignore[arg-type]

        stab_res2, stab_cached_flag2 = run_surface_tracking(
            recon_cache=recon_cache,
            video_store=video_store,
            inference_lock=inference_lock,
            get_models=lambda: app.state.models,
            offload_inactive=False,
            tapnext_tracker=tap_tracker,
            lk_tracker=lk_tracker,
            reconstruction_id=recon_id,
            anchor_frame_index=stab_req.anchor_frame_index,
            mode=stab_req.mode,
            tracker_backend=stab_req.tracker_backend,
            world_position=stab_req.world_position,
            axis_u=stab_req.axis_u,
            axis_v=stab_req.axis_v,
            offset_u=stab_req.offset_u,
            offset_v=stab_req.offset_v,
            width_world=stab_req.width_world,
            height_world=stab_req.height_world,
            rotation_rad=stab_req.rotation_rad,
        )
        assert stab_cached_flag2 is True
        assert stab_res2["track_id"] == stab_res["track_id"]

        # 3. Dynamic object tracking leveraging computed occlusion_id depths
        dyn_res, _ = run_surface_tracking(
            recon_cache=recon_cache,
            video_store=video_store,
            inference_lock=inference_lock,
            get_models=lambda: app.state.models,
            offload_inactive=False,
            tapnext_tracker=tap_tracker,
            lk_tracker=lk_tracker,
            reconstruction_id=recon_id,
            anchor_frame_index=0,
            mode="dynamic_object",
            tracker_backend="auto",
            world_position=[0.0, 0.0, 4.0],
            axis_u=[1.0, 0.0, 0.0],
            axis_v=[0.0, 1.0, 0.0],
            offset_u=0.0,
            offset_v=0.0,
            width_world=1.2,
            height_world=0.9,
            rotation_rad=0.0,
            occlusion_id=occlusion_id,
        )
        assert dyn_res["mode"] == "dynamic_object"
        assert len(dyn_res["matrices_world"]) == 5  # type: ignore[arg-type]

        # 4. Strict tapnextpp request when unavailable raises ModelUnavailableError (mapped to HTTP 503)
        with pytest.raises(ModelUnavailableError):
            run_surface_tracking(
                recon_cache=recon_cache,
                video_store=video_store,
                inference_lock=inference_lock,
                get_models=lambda: app.state.models,
                offload_inactive=False,
                tapnext_tracker=tap_tracker,
                lk_tracker=lk_tracker,
                reconstruction_id=recon_id,
                anchor_frame_index=0,
                mode="static_stabilize",
                tracker_backend="tapnextpp",
                world_position=[0.0, 0.0, 4.0],
                axis_u=[1.0, 0.0, 0.0],
                axis_v=[0.0, 1.0, 0.0],
            )
    finally:
        job_runner.shutdown()

