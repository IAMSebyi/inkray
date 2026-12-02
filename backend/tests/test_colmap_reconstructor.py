from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from app.cache.geometry_cache import InferenceParams
from app.geometry.depth import DepthMap
from app.geometry.intrinsics import CameraIntrinsics
from app.geometry.mask import ValidMask
from app.geometry.points import Points3D
from app.geometry.result import GeometryResult
from app.inference.base import InferenceModel, ModelUnavailableError
from app.reconstruction.colmap import (
    ColmapReconstructor,
    extract_filtered_sparse_points,
    project_sparse_points_to_reference_depth,
)
from app.reconstruction.conventions import c2w_to_w2c
from app.reconstruction.models import ReconstructionError


@dataclass
class _FakeTrackElement:
    image_id: int
    point2d_idx: int


@dataclass
class _FakeTrack:
    elements: list[_FakeTrackElement]


@dataclass
class _FakePoint3D:
    xyz: np.ndarray
    error: float
    track: _FakeTrack


class _FakeRigid3d:
    def __init__(self, mat_3x4: np.ndarray) -> None:
        self._mat = np.asarray(mat_3x4, dtype=np.float64)

    def matrix(self) -> np.ndarray:
        return self._mat


class _FakePoint2D:
    def __init__(self, pt_id: int) -> None:
        self._pt_id = pt_id

    def has_point3D(self) -> bool:
        return self._pt_id > 0


class _FakeCamera:
    def __init__(self, width: int, height: int, fx: float, fy: float, cx: float, cy: float) -> None:
        self.model = "PINHOLE"
        self.width = width
        self.height = height
        self.params = [fx, fy, cx, cy]
        self.focal_length_x = fx
        self.focal_length_y = fy
        self.principal_point_x = cx
        self.principal_point_y = cy


class _FakeImage:
    def __init__(
        self,
        name: str,
        camera_id: int,
        w2c_3x4: np.ndarray,
        obs_count: int = 12,
        *,
        registered: bool = True,
    ) -> None:
        self.name = name
        self.camera_id = camera_id
        self._cfw = _FakeRigid3d(w2c_3x4)
        self._registered = registered
        self.points2D = [_FakePoint2D(i + 1) for i in range(obs_count)]

    def has_pose(self) -> bool:
        return self._registered

    def cam_from_world(self) -> _FakeRigid3d:
        return self._cfw


class _FakeReconstruction:
    def __init__(self, cameras: dict[int, _FakeCamera], images: dict[int, _FakeImage], points3D: dict[int, _FakePoint3D]) -> None:
        self.cameras = cameras
        self.images = images
        self.points3D = points3D

    def num_reg_images(self) -> int:
        return sum(1 for im in self.images.values() if im.has_pose())

    def num_points3D(self) -> int:
        return len(self.points3D)


def test_colmap_reconstructor_reports_unavailable_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pycolmap", None)
    rec = ColmapReconstructor()
    ok, reason = rec.is_available()
    assert not ok
    assert reason is not None and "pycolmap" in reason.lower()

    rgb = np.zeros((64, 80, 3), dtype=np.uint8)
    with pytest.raises(ModelUnavailableError):
        rec.reconstruct_keyframes("vid1", [(0, 0.0, rgb), (1, 0.1, rgb)], reconstruction_id="a" * 32)


def test_extract_filtered_sparse_points_filters_short_tracks_and_high_errors() -> None:
    pts: dict[int, _FakePoint3D] = {}
    pid = 1
    # 30 strong points: long track (4-6 obs), small reprojection error (< 0.8 px)
    for i in range(30):
        pts[pid] = _FakePoint3D(
            xyz=np.array([float(i) * 0.05, 0.0, 2.5], dtype=np.float64),
            error=0.4 + 0.01 * i,
            track=_FakeTrack([_FakeTrackElement(k, i) for k in range(1, 6)]),
        )
        pid += 1

    # 10 short-track points (length 2) -> filtered out because >= 24 strict points exist
    for i in range(10):
        pts[pid] = _FakePoint3D(
            xyz=np.array([9.0, float(i), 2.5], dtype=np.float64),
            error=0.5,
            track=_FakeTrack([_FakeTrackElement(1, i), _FakeTrackElement(2, i)]),
        )
        pid += 1

    # 10 high-error outlier points (error = 6.0 px)
    for i in range(10):
        pts[pid] = _FakePoint3D(
            xyz=np.array([0.0, 0.0, 50.0], dtype=np.float64),
            error=6.0,
            track=_FakeTrack([_FakeTrackElement(k, i) for k in range(1, 6)]),
        )
        pid += 1

    fake_rec = _FakeReconstruction({}, {}, pts)
    filtered = extract_filtered_sparse_points(
        fake_rec,
        min_track_length=3,
        max_reproj_error_px=1.5,
    )
    assert filtered.raw_count == 50
    assert len(filtered.xyz_world) == 30
    assert np.all(filtered.track_lengths >= 3)
    assert np.all(filtered.reproj_errors <= 1.5)

    # Tiny scene with only length-2 points should fall back cleanly instead of returning empty
    pts_short = {
        i + 1: _FakePoint3D(
            xyz=np.array([0.1 * i, 0.0, 3.0], dtype=np.float64),
            error=0.5,
            track=_FakeTrack([_FakeTrackElement(1, i), _FakeTrackElement(2, i)]),
        )
        for i in range(6)
    }
    filtered_short = extract_filtered_sparse_points(
        _FakeReconstruction({}, {}, pts_short),
        min_track_length=3,
        max_reproj_error_px=1.5,
    )
    assert len(filtered_short.xyz_world) == 6


def test_project_sparse_points_to_reference_depth_zbuffer_and_splat() -> None:
    intr = CameraIntrinsics(
        np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    )
    w2c = np.eye(4, dtype=np.float32)
    # Two points project onto exact same pixel center (50, 50); nearer z=2.0 must win z=6.0.
    # Behind-camera point (z=-1.0) must be ignored.
    xyz = np.array(
        [
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 6.0],
            [0.2, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    weights = np.array([0.9, 0.9, 0.9], dtype=np.float32)

    d_map, c_map = project_sparse_points_to_reference_depth(
        xyz,
        weights,
        w2c,
        intr,
        100,
        100,
        splat_radius=1,
    )
    assert d_map[50, 50] == pytest.approx(2.0, abs=1e-4)
    assert c_map[50, 50] == pytest.approx(0.9, abs=1e-4)
    # 1px neighborhood splat retains depth while preserving non-zero weight above alignment cutoff
    assert d_map[51, 51] == pytest.approx(2.0, abs=1e-4)
    assert 0.12 <= float(c_map[51, 51]) < float(c_map[50, 50])


class _AffineSkewedGeoModel(InferenceModel[np.ndarray, GeometryResult]):
    """Emits true planar/sloped scene depth distorted by an arbitrary affine scale+shift."""

    def __init__(self, intr: CameraIntrinsics, scale: float, shift: float) -> None:
        self.intr = intr
        self.scale = scale
        self.shift = shift
        self.calls = 0

    def run(self, rgb: np.ndarray) -> GeometryResult:
        self.calls += 1
        h, w = rgb.shape[:2]
        ys = np.linspace(2.2, 3.8, h, dtype=np.float32)[:, None]
        xs = np.linspace(-0.4, 0.4, w, dtype=np.float32)[None, :]
        z_true = np.broadcast_to(ys + xs, (h, w)).copy()
        z_mono = ((z_true - self.shift) / self.scale).astype(np.float32)
        pts = self.intr.unproject_depth(z_mono)
        return GeometryResult(
            depth=DepthMap(z_mono),
            normals=None,
            points=Points3D(pts),
            intrinsics=self.intr,
            mask=ValidMask(np.ones((h, w), dtype=bool)),
        )


def test_colmap_reconstructor_e2e_vocab_global_incremental_and_ransac_alignment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: dict[str, int] = {
        "extract": 0,
        "exhaustive": 0,
        "sequential": 0,
        "vocabtree": 0,
        "calibrate": 0,
        "global": 0,
        "incremental": 0,
    }

    w, h = 160, 120
    intr = CameraIntrinsics(
        np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    )
    true_scale, true_shift = 1.75, 0.45

    class _CameraMode(Enum):
        SINGLE = 1

    class _ReaderOpts:
        def __init__(self, camera_model: str = "SIMPLE_PINHOLE") -> None:
            self.camera_model = camera_model

    class _SeqOpts:
        quadratic_overlap: bool = False

        def __init__(
            self,
            overlap: int = 10,
            loop_detection: bool = False,
            vocab_tree_path: str = "",
            quadratic_overlap: bool = False,
        ) -> None:
            self.overlap = overlap
            self.loop_detection = loop_detection
            self.vocab_tree_path = vocab_tree_path
            self.quadratic_overlap = quadratic_overlap

    class _VocabOpts:
        def __init__(self, vocab_tree_path: str = "") -> None:
            self.vocab_tree_path = vocab_tree_path

    # Dense sparse grid sampled right from true depth function for frames 0..3.
    # For simplicity in the synthetic test, camera extrinsics are identity at frame 0 and translated along X cleanly,
    # while sparse points lie on true frame-0 world geometry at matching Z depths.
    ys_grid = np.linspace(-0.35, 0.35, 6)
    xs_grid = np.linspace(-0.45, 0.45, 8)
    pts3d: dict[int, _FakePoint3D] = {}
    pid = 1
    for vy in ys_grid:
        for ux in xs_grid:
            # Project approximate ray onto depth ~ 2.2 + 1.6*(0.5 + vy) + 0.8*ux so depth matches z_true!
            u_norm = 0.5 + ux * 0.4
            v_norm = 0.5 + vy * 0.4
            z_true_pt = (2.2 + 1.6 * v_norm) + (-0.4 + 0.8 * u_norm)
            xyz = np.array([(u_norm - 0.5) * z_true_pt, (v_norm - 0.5) * z_true_pt, z_true_pt], dtype=np.float64)
            pts3d[pid] = _FakePoint3D(
                xyz=xyz,
                error=0.35,
                track=_FakeTrack([_FakeTrackElement(k + 1, pid) for k in range(4)]),
            )
            pid += 1

    cams = {1: _FakeCamera(w, h, float(w), float(h), w * 0.5, h * 0.5)}
    # Notice frame 2 intentionally unregistered so we test graceful partial registration skipping!
    imgs = {
        1: _FakeImage("frame_000000.png", 1, np.eye(4, dtype=np.float32)[:3, :4], registered=True),
        2: _FakeImage("frame_000001.png", 1, c2w_to_w2c(np.eye(4, dtype=np.float32))[:3, :4], registered=True),
        3: _FakeImage("frame_000002.png", 1, np.eye(4, dtype=np.float32)[:3, :4], registered=False),
        4: _FakeImage("frame_000003.png", 1, np.eye(4, dtype=np.float32)[:3, :4], registered=True),
    }
    full_rec = _FakeReconstruction(cams, imgs, pts3d)

    def _extract_features(**kwargs) -> None:
        assert "reader_options" in kwargs
        assert kwargs["reader_options"].camera_model in ("SIMPLE_PINHOLE", "PINHOLE")
        assert "camera_model" not in kwargs
        calls["extract"] += 1

    def _match_exhaustive(**_kwargs) -> None:
        calls["exhaustive"] += 1

    seq_loop_flags: list[bool] = []

    def _match_sequential(**kwargs) -> None:
        seq_loop_flags.append(bool(kwargs["pairing_options"].loop_detection))
        calls["sequential"] += 1

    def _match_vocabtree(**kwargs) -> None:
        assert "pairing_options" in kwargs
        calls["vocabtree"] += 1

    def _calibrate(_db: str) -> None:
        calls["calibrate"] += 1

    def _global_mapping(**_kwargs) -> dict[int, _FakeReconstruction]:
        calls["global"] += 1
        # Simulate global returning fewer frames so 'auto' would fall back if tried, or direct success when >= threshold
        return {0: full_rec}

    def _incremental_mapping(**_kwargs) -> dict[int, _FakeReconstruction]:
        calls["incremental"] += 1
        return {0: full_rec}

    fake_pycolmap = SimpleNamespace(
        CameraMode=_CameraMode,
        ImageReaderOptions=_ReaderOpts,
        SequentialPairingOptions=_SeqOpts,
        VocabTreePairingOptions=_VocabOpts,
        extract_features=_extract_features,
        match_exhaustive=_match_exhaustive,
        match_sequential=_match_sequential,
        match_vocabtree=_match_vocabtree,
        calibrate_view_graph=_calibrate,
        global_mapping=_global_mapping,
        incremental_mapping=_incremental_mapping,
    )
    monkeypatch.setitem(sys.modules, "pycolmap", fake_pycolmap)

    geo_model = _AffineSkewedGeoModel(intr, scale=true_scale, shift=true_shift)
    geo_params = InferenceParams(model_id="moge-3", max_image_size=160)
    prepared: list[object] = []

    frames_in = [(i * 2, i * 0.2, np.full((h, w, 3), 100, dtype=np.uint8)) for i in range(4)]

    local_tree = tmp_path / "dummy_tree.bin"
    local_tree.write_bytes(b"vt")

    # 1. Test vocab_tree + global_mapping path explicitly with local vocab tree
    rec_global = ColmapReconstructor(
        matcher_mode="vocab_tree",
        mapper_mode="global",
        vocab_tree_path=str(local_tree),
        process_size=320,
        min_track_length=3,
        max_reproj_error_px=1.5,
        get_geometry_model=lambda: (geo_model, geo_params),
        prepare_geometry_model=lambda m: prepared.append(m),
    )
    out_global = rec_global.reconstruct_keyframes("vid1", frames_in, reconstruction_id="b" * 32)
    assert calls["vocabtree"] == 1
    assert calls["calibrate"] == 1
    assert calls["global"] == 1
    assert prepared == [geo_model]
    assert out_global.metadata.backend == "colmap"
    assert out_global.metadata.ba_applied is True
    # Only frames 0, 1, 3 (indices 0, 2, 6) were registered
    assert out_global.metadata.keyframe_indices == (0, 2, 6)
    assert len(out_global.keyframes) == 3

    # Verify RANSAC aligned depth recovers true scale+shift within tight tolerance
    ys_true = np.linspace(2.2, 3.8, h, dtype=np.float32)[:, None]
    xs_true = np.linspace(-0.4, 0.4, w, dtype=np.float32)[None, :]
    z_expected = np.broadcast_to(ys_true + xs_true, (h, w))
    err = float(np.median(np.abs(out_global.keyframes[0].depth - z_expected)))
    assert err < 0.03

    # 2. Test incremental + exhaustive path
    rec_incr = ColmapReconstructor(
        matcher_mode="auto",
        mapper_mode="incremental",
        get_geometry_model=lambda: (geo_model, geo_params),
    )
    out_incr = rec_incr.reconstruct_keyframes("vid1", frames_in, reconstruction_id="c" * 32)
    assert calls["exhaustive"] == 1
    assert calls["incremental"] == 1
    assert len(out_incr.keyframes) == 3

    # 3. Missing vocab_tree must safely fall back without enabling C++ loop detection
    rec_seq_no_tree = ColmapReconstructor(
        matcher_mode="sequential",
        mapper_mode="incremental",
        vocab_tree_path=str(tmp_path / "missing_tree.bin"),
        get_geometry_model=lambda: (geo_model, geo_params),
    )
    out_seq = rec_seq_no_tree.reconstruct_keyframes("vid1", frames_in, reconstruction_id="e" * 32)
    assert calls["sequential"] == 1
    assert seq_loop_flags == [False]
    assert len(out_seq.keyframes) == 3

    # 4. Insufficient registered images (< 2) must raise clear ReconstructionError
    imgs_sparse_only_one = {1: imgs[1], 2: _FakeImage("frame_000001.png", 1, np.eye(4, dtype=np.float32)[:3, :4], registered=False)}
    fake_pycolmap.incremental_mapping = lambda **_k: {0: _FakeReconstruction(cams, imgs_sparse_only_one, pts3d)}
    with pytest.raises(ReconstructionError):
        rec_incr.reconstruct_keyframes("vid1", frames_in[:2], reconstruction_id="d" * 32)
