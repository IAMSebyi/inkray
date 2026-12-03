from __future__ import annotations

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
from app.reconstruction.conventions import c2w_to_w2c
from app.reconstruction.models import ReconstructionError
from app.reconstruction.trajectory import (
    interpolate_camera_trajectory,
    refine_intermediate_poses_with_tracking,
)
from app.reconstruction.vipe import (
    VipeReconstructor,
    _to_runner_path,
    load_vipe_artifacts,
    resolve_vipe_runner,
)
from app.video.models import VideoFrameInfo
from tests.test_submap_ba import _make_c2w, _render_synthetic_scene


class _SkewedMoGeStub(InferenceModel[np.ndarray, GeometryResult]):
    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        gt_depths: dict[tuple[int, int, int], np.ndarray],
        *,
        scale: float = 0.55,
        shift: float = -0.25,
    ) -> None:
        self.intrinsics = intrinsics
        self.gt_depths = gt_depths
        self.scale = scale
        self.shift = shift
        self.calls = 0

    def run(self, input_data: np.ndarray) -> GeometryResult:
        sig = (int(input_data[20, 20, 0]), int(input_data[40, 60, 1]), int(input_data[80, 120, 2]))
        z_true = self.gt_depths[sig]
        z_mono = ((z_true - self.shift) / self.scale).astype(np.float32)
        self.calls += 1
        pts = self.intrinsics.unproject_depth(z_mono)
        h, w = z_mono.shape
        return GeometryResult(
            depth=DepthMap(z_mono),
            normals=None,
            points=Points3D(pts),
            intrinsics=self.intrinsics,
            mask=ValidMask(np.ones((h, w), dtype=bool)),
        )


def test_vipe_runner_resolution_and_wsl_path_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.reconstruction.vipe.shutil.which", lambda _name: None)
    monkeypatch.setattr("app.reconstruction.vipe.importlib.util.find_spec", lambda _name: None)

    assert resolve_vipe_runner("") is None
    rec = VipeReconstructor(command_override="")
    ok, reason = rec.is_available()
    assert not ok
    assert reason is not None and "INKRAY_VIPE_COMMAND" in reason

    rgb = np.zeros((48, 64, 3), dtype=np.uint8)
    with pytest.raises(ModelUnavailableError):
        rec.reconstruct_keyframes("v" * 64, [(0, 0.0, rgb), (1, 0.1, rgb)], reconstruction_id="r" * 64)

    monkeypatch.setattr(
        "app.reconstruction.vipe.shutil.which",
        lambda name: r"C:\Windows\System32\wsl.exe" if "wsl" in name else None,
    )
    runner = resolve_vipe_runner("wsl -d Ubuntu -- conda run -n vipe vipe")
    assert runner is not None
    mapped = _to_runner_path(runner, Path("D:/inkray/backend/clip.mp4"))
    assert mapped == "/mnt/d/inkray/backend/clip.mp4"
    assert (
        _to_runner_path([r"C:\Windows\System32\wsl.exe", "vipe"], Path("C:\\work\\clip.mp4"))
        == "/mnt/c/work/clip.mp4"
    )


def test_load_vipe_artifacts_parses_pose_and_intrinsics_shapes(tmp_path: Path) -> None:
    out_dir = tmp_path / "vipe_out"
    (out_dir / "pose").mkdir(parents=True)
    (out_dir / "intrinsics").mkdir(parents=True)

    c2w0 = _make_c2w(0.0, 0.0, 0.0, 0.0, 0.0)
    c2w1 = _make_c2w(5.0, 0.0, 0.2, 0.0, 0.0)
    np.savez(
        out_dir / "pose" / "sample.npz",
        data=np.stack([c2w0, c2w1], axis=0),
        inds=np.array([0, 4], dtype=np.int64),
    )
    # GeoCalib [fx, fy, cx, cy] pixel format
    np.savez(
        out_dir / "intrinsics" / "sample.npz",
        data=np.array([[240.0, 240.0, 120.0, 90.0], [240.0, 240.0, 120.0, 90.0]], dtype=np.float32),
        inds=np.array([0, 4], dtype=np.int64),
    )

    loaded = load_vipe_artifacts(out_dir, "sample", fallback_width=240, fallback_height=180)
    assert sorted(loaded.frames.keys()) == [0, 4]
    assert loaded.frames[4].intrinsics.fx_norm == pytest.approx(1.0, abs=1e-5)
    assert loaded.frames[4].intrinsics.fy_norm == pytest.approx(240.0 / 180.0, abs=1e-5)
    assert loaded.frames[4].intrinsics.cx_norm == pytest.approx(0.5, abs=1e-5)
    assert np.allclose(loaded.frames[4].camera_to_world, c2w1, atol=1e-5)

    # Also test missing pose file fails with clear ReconstructionError
    (out_dir / "pose" / "sample.npz").unlink()
    with pytest.raises(ReconstructionError):
        load_vipe_artifacts(out_dir, "sample", fallback_width=240, fallback_height=180)


def test_vipe_reconstructor_e2e_triangulation_moge_alignment_and_full_poses(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    gt_poses = [_make_c2w(i * 1.8, 0.0, i * 0.20, 0.0, 0.0) for i in range(8)]
    rgbs, depths, intr = _render_synthetic_scene(gt_poses, width=240, height=180)
    h, w = depths[0].shape
    k_px = intr.to_pixel_matrix(w, h)
    gt_lookup = {
        (int(rgb[20, 20, 0]), int(rgb[40, 60, 1]), int(rgb[80, 120, 2])): d
        for rgb, d in zip(rgbs, depths)
    }
    mono_stub = _SkewedMoGeStub(intr, gt_lookup, scale=0.55, shift=-0.25)

    source_mp4 = tmp_path / "clip.mp4"
    source_mp4.write_bytes(b"mock_mp4_header")

    monkeypatch.setattr("app.reconstruction.vipe.resolve_vipe_runner", lambda _cmd="": ["vipe"])

    recorded_cmds: list[list[str]] = []

    def _fake_subprocess_run(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        recorded_cmds.append(list(cmd))
        out_flag_idx = cmd.index("--output") + 1
        out_dir = Path(cmd[out_flag_idx])
        (out_dir / "pose").mkdir(parents=True, exist_ok=True)
        (out_dir / "intrinsics").mkdir(parents=True, exist_ok=True)
        np.savez(
            out_dir / "pose" / "clip.npz",
            data=np.stack(gt_poses, axis=0),
            inds=np.arange(len(gt_poses), dtype=np.int64),
        )
        intr_rows = np.tile(
            np.array([[k_px[0, 0], k_px[1, 1], k_px[0, 2], k_px[1, 2]]], dtype=np.float32),
            (len(gt_poses), 1),
        )
        np.savez(
            out_dir / "intrinsics" / "clip.npz",
            data=intr_rows,
            inds=np.arange(len(gt_poses), dtype=np.int64),
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("app.reconstruction.vipe.subprocess.run", _fake_subprocess_run)

    frames_meta = [
        VideoFrameInfo(index=i, timestamp_sec=i * 0.1, pts=i, duration_sec=0.1, is_keyframe=(i in (0, 3, 7)))
        for i in range(8)
    ]
    video_meta = SimpleNamespace(
        width=w,
        height=h,
        processing_width=w,
        processing_height=h,
        rotation_deg=0,
        is_vfr=False,
        fps_nominal=10.0,
        frames=frames_meta,
    )

    reconstructor = VipeReconstructor(
        pipeline="pose_only_long",
        get_geometry_model=lambda: (
            mono_stub,
            InferenceParams(model_id="Ruicheng/moge-3-vitl", max_image_size=1024),
        ),
    )
    selected_keyframes = [(i, i * 0.1, rgbs[i]) for i in (0, 3, 7)]
    res = reconstructor.reconstruct_video(
        "v" * 64,
        source_mp4,
        selected_keyframes,
        reconstruction_id="r" * 64,
        video_meta=video_meta,
    )

    assert len(recorded_cmds) == 1
    assert "--pipeline" in recorded_cmds[0] and "pose_only_long" in recorded_cmds[0]
    assert res.metadata.backend == "vipe"
    assert res.metadata.keyframe_indices == (0, 3, 7)
    assert len(res.keyframes) == 3
    assert mono_stub.calls == 3

    # Triangulated ViPE poses align MoGe-3 back to true depth scale cleanly
    for pos, kf_idx in enumerate((0, 3, 7)):
        kf = res.keyframes[pos]
        valid = kf.depth > 1e-4
        med_err = float(np.median(np.abs(kf.depth[valid] - depths[kf_idx][valid])))
        assert med_err < 0.04

    # Full-timeline poses from ViPE preserve measured keyframes + tracked intermediate frames
    assert len(res.metadata.poses) == 8
    interp = interpolate_camera_trajectory(frames_meta, res.metadata.poses)
    assert [p.provenance for p in interp] == [
        "measured",
        "tracked",
        "tracked",
        "measured",
        "tracked",
        "tracked",
        "tracked",
        "measured",
    ]
    refined = refine_intermediate_poses_with_tracking([], res.keyframes, interp)
    assert all(
        np.allclose(refined[i].camera_to_world, gt_poses[i], atol=1e-4)
        for i in range(8)
    )
