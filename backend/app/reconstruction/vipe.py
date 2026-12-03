from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
import importlib.util
import math
import os
from pathlib import Path, PureWindowsPath
import shlex
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import av
import cv2
import numpy as np

from app.cache.geometry_cache import InferenceParams
from app.geometry.intrinsics import CameraIntrinsics
from app.geometry.result import GeometryResult
from app.geometry.transforms import compute_inference_size
from app.inference.base import InferenceModel, ModelUnavailableError
from app.reconstruction.base import VideoReconstructor
from app.reconstruction.colmap import (
    FilteredSparsePoints,
    align_monocular_keyframe_to_sparse,
)
from app.reconstruction.conventions import c2w_to_w2c, unproject_depth_to_world
from app.reconstruction.models import (
    KeyframeReconstructionData,
    PreprocessTransform,
    ReconstructionError,
    ReconstructionFramePose,
    VideoReconstructionMetadata,
    VideoReconstructionResult,
)


@dataclass(frozen=True)
class VipeFrameAnnotation:
    frame_index: int
    camera_to_world: np.ndarray
    world_to_camera: np.ndarray
    intrinsics: CameraIntrinsics


@dataclass(frozen=True)
class VipeArtifacts:
    frames: dict[int, VipeFrameAnnotation]


def _orthonormalize_c2w(mat: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        return None
    u, _, vt = np.linalg.svd(arr[:3, :3])
    rot = u @ vt
    if float(np.linalg.det(rot)) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    out = np.eye(4, dtype=np.float32)
    out[:3, :3] = rot.astype(np.float32)
    out[:3, 3] = arr[:3, 3].astype(np.float32)
    return out


def _intrinsics_from_vipe_entry(
    entry: np.ndarray,
    ref_width: int,
    ref_height: int,
) -> CameraIntrinsics | None:
    arr = np.asarray(entry, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(arr)):
        return None

    if arr.size == 4:
        fx, fy, cx, cy = (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))
        skew = 0.0
    elif arr.size == 9:
        mat = arr.reshape(3, 3)
        fx, fy, cx, cy = (
            float(mat[0, 0]),
            float(mat[1, 1]),
            float(mat[0, 2]),
            float(mat[1, 2]),
        )
        skew = float(mat[0, 1])
    else:
        return None

    if fx <= 1e-4 or fy <= 1e-4:
        return None

    # Already normalized if focal lengths and center sit in normalized image units.
    if fx <= 4.0 and fy <= 4.0 and 0.05 <= cx <= 0.95 and 0.05 <= cy <= 0.95:
        k_norm = np.array(
            [[fx, skew, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        return CameraIntrinsics(matrix=k_norm)

    eff_w = float(max(1, ref_width))
    eff_h = float(max(1, ref_height))
    # Fallback if ViPE wrote intrinsics at a scaled internal frame size instead of input pixels.
    if not (0.20 * eff_w <= cx <= 0.80 * eff_w and 0.20 * eff_h <= cy <= 0.80 * eff_h):
        if cx > 8.0 and cy > 8.0:
            eff_w = 2.0 * cx
            eff_h = 2.0 * cy

    k_norm = np.array(
        [
            [fx / eff_w, skew / eff_w, cx / eff_w],
            [0.0, fy / eff_h, cy / eff_h],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return CameraIntrinsics(matrix=k_norm)


def resolve_vipe_runner(command_override: str = "") -> list[str] | None:
    """Resolve CLI command prefix for NVIDIA ViPE without launching slow probes."""
    raw = command_override.strip()
    if raw:
        tokens = [
            tok.strip().strip('"').strip("'")
            for tok in shlex.split(raw, posix=(os.name != "nt"))
            if tok.strip()
        ]
        if not tokens:
            return None
        head = tokens[0]
        if shutil.which(head) is not None or Path(head).is_file():
            return tokens
        return None

    which_cli = shutil.which("vipe")
    if which_cli:
        return [which_cli]
    if importlib.util.find_spec("vipe") is not None:
        return [sys.executable, "-m", "vipe.cli.main"]
    return None


def _uses_wsl(runner: Sequence[str]) -> bool:
    if not runner:
        return False
    head = runner[0]
    return PureWindowsPath(head).stem.lower() == "wsl" or Path(head).stem.lower() == "wsl"


def _to_runner_path(runner: Sequence[str], path: Path) -> str:
    raw = str(path)
    win = PureWindowsPath(raw)
    if win.drive:
        if _uses_wsl(runner):
            drive = win.drive.rstrip(":").lower()
            tail = win.as_posix()[len(win.drive) :]
            if not tail.startswith("/"):
                tail = f"/{tail}"
            return f"/mnt/{drive}{tail}"
        return raw

    resolved = path.resolve()
    if _uses_wsl(runner):
        drive = resolved.drive.rstrip(":").lower()
        if drive:
            tail = resolved.as_posix()[len(resolved.drive) :]
            return f"/mnt/{drive}{tail}"
    return str(resolved)


def _find_vipe_archive(root: Path, bucket: str, stem: str) -> Path | None:
    exact = root / bucket / f"{stem}.npz"
    if exact.is_file():
        return exact
    direct_dir = root / bucket
    if direct_dir.is_dir():
        candidates = sorted(direct_dir.glob("*.npz"))
        if candidates:
            return candidates[0]
    for candidate in sorted(root.rglob("*.npz")):
        if candidate.parent.name == bucket or candidate.stem == bucket:
            return candidate
    return None


def load_vipe_artifacts(
    output_dir: Path,
    stem: str,
    *,
    fallback_width: int,
    fallback_height: int,
) -> VipeArtifacts:
    """Load camera-to-world poses and GeoCalib pinhole intrinsics emitted by NVIDIA ViPE."""
    pose_path = _find_vipe_archive(output_dir, "pose", stem)
    intr_path = _find_vipe_archive(output_dir, "intrinsics", stem)
    if pose_path is None:
        raise ReconstructionError(
            f"NVIDIA ViPE produced no pose artifact in {output_dir}."
        )
    if intr_path is None:
        raise ReconstructionError(
            f"NVIDIA ViPE produced no intrinsics artifact in {output_dir}."
        )

    with np.load(pose_path, allow_pickle=False) as pose_npz:
        if "data" not in pose_npz.files:
            raise ReconstructionError(f"Missing 'data' array in ViPE pose file {pose_path.name}.")
        pose_data = np.asarray(pose_npz["data"], dtype=np.float64)
        pose_inds = (
            np.asarray(pose_npz["inds"], dtype=np.int64).reshape(-1)
            if "inds" in pose_npz.files
            else np.arange(len(pose_data), dtype=np.int64)
        )

    with np.load(intr_path, allow_pickle=False) as intr_npz:
        if "data" not in intr_npz.files:
            raise ReconstructionError(
                f"Missing 'data' array in ViPE intrinsics file {intr_path.name}."
            )
        intr_data = np.asarray(intr_npz["data"], dtype=np.float64)
        intr_inds = (
            np.asarray(intr_npz["inds"], dtype=np.int64).reshape(-1)
            if "inds" in intr_npz.files
            else np.arange(len(intr_data), dtype=np.int64)
        )

    if pose_data.ndim != 3 or pose_data.shape[1:] != (4, 4) or len(pose_data) == 0:
        raise ReconstructionError(
            f"Unexpected ViPE pose array shape {pose_data.shape}; expected (F, 4, 4)."
        )
    if len(pose_inds) != len(pose_data) or len(intr_inds) != len(intr_data):
        raise ReconstructionError("Mismatched ViPE frame index and data lengths.")

    parsed_intr: dict[int, CameraIntrinsics] = {}
    for f_idx, row in zip(intr_inds.tolist(), intr_data):
        k_obj = _intrinsics_from_vipe_entry(row, fallback_width, fallback_height)
        if k_obj is not None:
            parsed_intr[int(f_idx)] = k_obj

    if not parsed_intr:
        raise ReconstructionError("NVIDIA ViPE produced no valid pinhole intrinsics.")

    sorted_intr_keys = sorted(parsed_intr)
    default_intr = parsed_intr[sorted_intr_keys[0]]

    def _nearest_intr(frame_idx: int) -> CameraIntrinsics:
        exact = parsed_intr.get(frame_idx)
        if exact is not None:
            return exact
        if len(sorted_intr_keys) == 1:
            return default_intr
        best_key = min(sorted_intr_keys, key=lambda k: abs(k - frame_idx))
        return parsed_intr[best_key]

    frames: dict[int, VipeFrameAnnotation] = {}
    for f_idx, mat in zip(pose_inds.tolist(), pose_data):
        c2w = _orthonormalize_c2w(mat)
        if c2w is None:
            continue
        idx_i = int(f_idx)
        frames[idx_i] = VipeFrameAnnotation(
            frame_index=idx_i,
            camera_to_world=c2w,
            world_to_camera=c2w_to_w2c(c2w),
            intrinsics=_nearest_intr(idx_i),
        )

    if len(frames) < 2:
        raise ReconstructionError(
            "NVIDIA ViPE recovered fewer than 2 valid camera poses for this video."
        )
    return VipeArtifacts(frames=frames)


def _write_rgb_mp4(
    mp4_path: Path,
    frames_rgb: Iterable[np.ndarray],
    *,
    fps: float = 24.0,
) -> tuple[int, int]:
    """Encode an iterable of RGB frames into a constant-frame-rate MP4 using O(1) memory."""
    rate = Fraction(max(1, int(round(fps))), 1)
    even_w = 0
    even_h = 0
    with av.open(str(mp4_path), mode="w", format="mp4") as container:
        stream = None
        for idx, rgb in enumerate(frames_rgb):
            if stream is None:
                h, w = rgb.shape[:2]
                even_w = max(2, w - (w % 2))
                even_h = max(2, h - (h % 2))
                stream = container.add_stream("mpeg4", rate=rate)
                stream.width = even_w
                stream.height = even_h
                stream.pix_fmt = "yuv420p"
                stream.bit_rate = max(4_000_000, even_w * even_h * 4)
            img = (
                rgb[:even_h, :even_w]
                if rgb.shape[1] >= even_w and rgb.shape[0] >= even_h
                else cv2.resize(rgb, (even_w, even_h), interpolation=cv2.INTER_AREA)
            )
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(img, dtype=np.uint8), format="rgb24")
            frame.pts = idx
            for pkt in stream.encode(frame):
                container.mux(pkt)
        if stream is None:
            raise ReconstructionError("Cannot write an empty video for ViPE inference.")
        for pkt in stream.encode():
            container.mux(pkt)
    return even_w, even_h


def triangulate_sparse_points_from_poses(
    keyframe_rgbs: Sequence[tuple[int, np.ndarray]],
    poses_by_frame: dict[int, VipeFrameAnnotation],
    *,
    max_reproj_error_px: float = 2.5,
    min_parallax_deg: float = 1.0,
) -> FilteredSparsePoints:
    """Triangulate multi-view SIFT/ORB landmarks from known ViPE/GeoCalib camera poses."""
    if len(keyframe_rgbs) < 2:
        return FilteredSparsePoints(
            xyz_world=np.empty((0, 3), dtype=np.float64),
            weights=np.empty((0,), dtype=np.float32),
            track_lengths=np.empty((0,), dtype=np.int32),
            reproj_errors=np.empty((0,), dtype=np.float32),
            raw_count=0,
        )

    is_binary = not hasattr(cv2, "SIFT_create")
    detector = cv2.ORB_create(nfeatures=900) if is_binary else cv2.SIFT_create(nfeatures=900)
    norm_type = cv2.NORM_HAMMING if is_binary else cv2.NORM_L2
    matcher = cv2.BFMatcher(norm_type, crossCheck=False)

    feats: list[tuple[int, np.ndarray, np.ndarray, VipeFrameAnnotation, int, int] | None] = []
    for f_idx, rgb in keyframe_rgbs:
        pose = poses_by_frame.get(f_idx)
        if pose is None:
            feats.append(None)
            continue
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        kps, desc = detector.detectAndCompute(gray, None)
        if not kps or desc is None or len(kps) < 8:
            feats.append(None)
            continue
        pts_cv = np.asarray([kp.pt for kp in kps], dtype=np.float64)
        feats.append((f_idx, pts_cv, desc, pose, rgb.shape[1], rgb.shape[0]))

    min_cos_parallax = math.cos(math.radians(min_parallax_deg))
    xyz_list: list[np.ndarray] = []
    wt_list: list[float] = []
    err_list: list[float] = []

    for i in range(len(feats)):
        fa = feats[i]
        if fa is None:
            continue
        _, pts_a_all, desc_a, pose_a, wa, ha = fa
        k_a = pose_a.intrinsics.to_pixel_matrix(wa, ha).astype(np.float64)
        p_a = k_a @ pose_a.world_to_camera[:3, :4].astype(np.float64)
        cam_a = pose_a.camera_to_world[:3, 3].astype(np.float64)

        for gap in (1, 2):
            j = i + gap
            if j >= len(feats) or feats[j] is None:
                continue
            fb = feats[j]
            assert fb is not None
            _, pts_b_all, desc_b, pose_b, wb, hb = fb
            knn = matcher.knnMatch(desc_a, desc_b, k=2)
            good = [
                pair[0]
                for pair in knn
                if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
            ]
            if len(good) < 12:
                continue

            pts_a = pts_a_all[[m.queryIdx for m in good]]
            pts_b = pts_b_all[[m.trainIdx for m in good]]
            _fmat, mask = cv2.findFundamentalMat(pts_a, pts_b, cv2.FM_RANSAC, 2.5, 0.99)
            if mask is None:
                continue
            keep = mask.reshape(-1) > 0
            if int(np.count_nonzero(keep)) < 8:
                continue

            # Shift OpenCV corner lattice by +0.5 to align with Inkray pixel-center intrinsics.
            ua = (pts_a[keep] + 0.5).T
            ub = (pts_b[keep] + 0.5).T
            k_b = pose_b.intrinsics.to_pixel_matrix(wb, hb).astype(np.float64)
            p_b = k_b @ pose_b.world_to_camera[:3, :4].astype(np.float64)
            cam_b = pose_b.camera_to_world[:3, 3].astype(np.float64)

            hom4 = cv2.triangulatePoints(p_a, p_b, ua, ub)
            w_h = hom4[3]
            valid_w = np.abs(w_h) > 1e-8
            if not np.any(valid_w):
                continue
            pts3 = (hom4[:3, valid_w] / w_h[valid_w]).T
            ua_v = ua[:, valid_w].T
            ub_v = ub[:, valid_w].T

            w2c_a = pose_a.world_to_camera.astype(np.float64)
            w2c_b = pose_b.world_to_camera.astype(np.float64)
            ca = (w2c_a[:3, :3] @ pts3.T).T + w2c_a[:3, 3]
            cb = (w2c_b[:3, :3] @ pts3.T).T + w2c_b[:3, 3]
            front = (ca[:, 2] > 0.05) & (cb[:, 2] > 0.05) & np.all(np.isfinite(pts3), axis=1)
            if not np.any(front):
                continue

            pts3 = pts3[front]
            ca = ca[front]
            cb = cb[front]
            ua_v = ua_v[front]
            ub_v = ub_v[front]

            proj_a = np.column_stack(
                [
                    k_a[0, 0] * (ca[:, 0] / ca[:, 2]) + k_a[0, 1] * (ca[:, 1] / ca[:, 2]) + k_a[0, 2],
                    k_a[1, 1] * (ca[:, 1] / ca[:, 2]) + k_a[1, 2],
                ]
            )
            proj_b = np.column_stack(
                [
                    k_b[0, 0] * (cb[:, 0] / cb[:, 2]) + k_b[0, 1] * (cb[:, 1] / cb[:, 2]) + k_b[0, 2],
                    k_b[1, 1] * (cb[:, 1] / cb[:, 2]) + k_b[1, 2],
                ]
            )
            err_a = np.linalg.norm(proj_a - ua_v, axis=1)
            err_b = np.linalg.norm(proj_b - ub_v, axis=1)
            err_sym = 0.5 * (err_a + err_b)

            ray_a = pts3 - cam_a[None, :]
            ray_b = pts3 - cam_b[None, :]
            ray_a /= np.maximum(np.linalg.norm(ray_a, axis=1, keepdims=True), 1e-8)
            ray_b /= np.maximum(np.linalg.norm(ray_b, axis=1, keepdims=True), 1e-8)
            cos_p = np.sum(ray_a * ray_b, axis=1)

            good_pts = (err_sym <= max_reproj_error_px) & (cos_p <= min_cos_parallax)
            for p3, err_val in zip(pts3[good_pts], err_sym[good_pts]):
                xyz_list.append(p3)
                err_list.append(float(err_val))
                wt_list.append(float(max(0.2, math.exp(-0.5 * (err_val / max_reproj_error_px) ** 2))))

    if not xyz_list:
        return FilteredSparsePoints(
            xyz_world=np.empty((0, 3), dtype=np.float64),
            weights=np.empty((0,), dtype=np.float32),
            track_lengths=np.empty((0,), dtype=np.int32),
            reproj_errors=np.empty((0,), dtype=np.float32),
            raw_count=0,
        )

    return FilteredSparsePoints(
        xyz_world=np.stack(xyz_list, axis=0),
        weights=np.asarray(wt_list, dtype=np.float32),
        track_lengths=np.full((len(xyz_list),), 2, dtype=np.int32),
        reproj_errors=np.asarray(err_list, dtype=np.float32),
        raw_count=len(xyz_list),
    )


class VipeReconstructor(VideoReconstructor):
    """NVIDIA ViPE + GeoCalib pose/intrinsics reconstructor paired with MIT MoGe-3 depth."""

    backend_name = "vipe"

    def __init__(
        self,
        *,
        command_override: str = "",
        pipeline: str = "pose_only_long",
        max_keyframes: int = 0,
        timeout_sec: int = 600,
        process_size: int = 960,
        sparse_splat_radius: int = 2,
        get_geometry_model: Callable[[], tuple[InferenceModel[np.ndarray, GeometryResult], InferenceParams]] | None = None,
        prepare_geometry_model: Callable[[object], None] | None = None,
    ) -> None:
        self.command_override = command_override.strip()
        self.pipeline = pipeline.strip() or "pose_only_long"
        self.max_keyframes = 0 if int(max_keyframes) <= 0 else max(2, int(max_keyframes))
        self.timeout_sec = max(30, int(timeout_sec))
        self.process_size = max(320, int(process_size))
        self.sparse_splat_radius = max(0, int(sparse_splat_radius))
        self.get_geometry_model = get_geometry_model
        self.prepare_geometry_model = prepare_geometry_model
        self.submap_size = 64
        self.submap_overlap = 0
        self.model_id = f"nvidia-vipe/{self.pipeline}+geocalib+moge3"

    def is_available(self) -> tuple[bool, str | None]:
        runner = resolve_vipe_runner(self.command_override)
        if runner is not None:
            return True, None
        if self.command_override:
            return False, (
                f"Configured INKRAY_VIPE_COMMAND ({self.command_override!r}) executable was not found."
            )
        return False, (
            "NVIDIA ViPE is not installed in this environment. Install nvidia-vipe (with "
            "pose_only_long / GeoCalib), or on Windows install inside WSL2 and set "
            "INKRAY_VIPE_COMMAND='wsl -d Ubuntu -- conda run -n vipe vipe'."
        )

    def unavailable_reason(self) -> str | None:
        ok, reason = self.is_available()
        return None if ok else reason

    def _resolve_geo(self) -> tuple[InferenceModel[np.ndarray, GeometryResult], InferenceParams]:
        if self.get_geometry_model is None:
            raise ModelUnavailableError(
                "No monocular geometry model (MoGe-3 / Depth Pro) configured for ViPE depth alignment."
            )
        return self.get_geometry_model()

    def _run_vipe_cli(
        self,
        video_path: Path,
        output_dir: Path,
    ) -> None:
        runner = resolve_vipe_runner(self.command_override)
        if runner is None:
            raise ModelUnavailableError(self.unavailable_reason() or "NVIDIA ViPE is unavailable.")

        cmd = [
            *runner,
            "infer",
            _to_runner_path(runner, video_path),
            "--pipeline",
            self.pipeline,
            "--output",
            _to_runner_path(runner, output_dir),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                check=False,
            )
        except OSError as exc:
            raise ReconstructionError(f"Failed to launch NVIDIA ViPE process: {exc}") from exc
        except subprocess.TimeoutExpired as exc:
            raise ReconstructionError(
                f"NVIDIA ViPE timed out after {self.timeout_sec}s on {video_path.name}."
            ) from exc

        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
            raise ReconstructionError(
                f"NVIDIA ViPE failed (exit {proc.returncode}): {err_tail or 'unknown error'}"
            )

    def _reconstruct_from_video_path(
        self,
        video_id: str,
        frames: Sequence[tuple[int, float, np.ndarray]],
        *,
        reconstruction_id: str,
        source_path: Path | None,
        video_meta: Any | None,
    ) -> VideoReconstructionResult:
        if not frames:
            raise ReconstructionError("No keyframes supplied for ViPE reconstruction.")
        if self.max_keyframes > 0 and len(frames) > self.max_keyframes:
            raise ReconstructionError(
                f"ViPE keyframe limit exceeded: got {len(frames)} keyframes, max allowed is {self.max_keyframes}."
            )

        ok, reason = self.is_available()
        if not ok:
            raise ModelUnavailableError(reason or "NVIDIA ViPE is unavailable.")

        geo_model, geo_params = self._resolve_geo()
        src_h, src_w = frames[0][2].shape[:2]

        with tempfile.TemporaryDirectory(prefix="inkray_vipe_") as tmp_root:
            root = Path(tmp_root)
            out_dir = root / "vipe_out"
            out_dir.mkdir(parents=True, exist_ok=True)

            use_direct = (
                source_path is not None
                and source_path.is_file()
                and (
                    video_meta is None
                    or (int(getattr(video_meta, "rotation_deg", 0)) == 0 and not bool(getattr(video_meta, "is_vfr", False)))
                )
            )
            if use_direct and source_path is not None:
                input_video = source_path
                stem = source_path.stem
                ref_w = int(getattr(video_meta, "width", src_w) or src_w)
                ref_h = int(getattr(video_meta, "height", src_h) or src_h)
            else:
                input_video = root / "input.mp4"
                stem = "input"
                if source_path is not None and source_path.is_file() and video_meta is not None:
                    # Normalize rotated/VFR videos into upright CFR frames so indices match video_meta.frames.
                    from app.video.decoder import PyAVVideoDecoder

                    dec = PyAVVideoDecoder()
                    fps = max(1.0, float(getattr(video_meta, "fps_nominal", 24.0) or 24.0))
                    ref_w, ref_h = _write_rgb_mp4(
                        input_video,
                        (
                            rgb
                            for _, rgb in dec.iter_decoded_frames(
                                source_path,
                                video_meta,
                                target_size=(video_meta.processing_width, video_meta.processing_height),
                            )
                        ),
                        fps=fps,
                    )
                else:
                    ref_w, ref_h = _write_rgb_mp4(
                        input_video,
                        (rgb for _, _, rgb in frames),
                        fps=12.0,
                    )

            self._run_vipe_cli(input_video, out_dir)
            artifacts = load_vipe_artifacts(
                out_dir,
                stem,
                fallback_width=ref_w,
                fallback_height=ref_h,
            )

        # Remap synthetic 0..K-1 staging indices when no continuous source video was used.
        poses_by_frame = dict(artifacts.frames)
        if not (source_path is not None and source_path.is_file()):
            remapped: dict[int, VipeFrameAnnotation] = {}
            for pos, (orig_idx, _, _) in enumerate(frames):
                ann = poses_by_frame.get(pos)
                if ann is not None:
                    remapped[orig_idx] = VipeFrameAnnotation(
                        frame_index=orig_idx,
                        camera_to_world=ann.camera_to_world,
                        world_to_camera=ann.world_to_camera,
                        intrinsics=ann.intrinsics,
                    )
            poses_by_frame = remapped

        valid_kf_tuples = [
            (idx, ts, rgb) for idx, ts, rgb in frames if idx in poses_by_frame
        ]
        if len(valid_kf_tuples) < 2:
            raise ReconstructionError(
                "NVIDIA ViPE returned fewer than 2 valid poses aligned with selected keyframes."
            )

        sparse_tri = triangulate_sparse_points_from_poses(
            [(idx, rgb) for idx, _, rgb in valid_kf_tuples],
            poses_by_frame,
        )

        if self.prepare_geometry_model is not None:
            self.prepare_geometry_model(geo_model)

        keyframes_data: list[KeyframeReconstructionData] = []
        target_map_size: tuple[int, int] | None = None
        fallback_cloud_xyz: list[np.ndarray] = []
        fallback_cloud_wt: list[np.ndarray] = []
        fallback_total = 0

        def _append_fallback_anchors(geom: GeometryResult, pose_ann: VipeFrameAnnotation, budget: int) -> None:
            nonlocal fallback_total
            if fallback_total >= 12_000:
                return
            d_valid = geom.mask.data & np.isfinite(geom.depth.data) & (geom.depth.data > 1e-4)
            if not np.any(d_valid):
                return
            pts_w = unproject_depth_to_world(
                np.where(d_valid, geom.depth.data, 0.0).astype(np.float32),
                pose_ann.intrinsics,
                pose_ann.camera_to_world,
            )
            pts_flat = pts_w[d_valid].astype(np.float64)
            step = max(1, len(pts_flat) // max(1, budget))
            sampled = pts_flat[::step][: max(0, 12_000 - fallback_total)]
            if len(sampled) > 0:
                fallback_cloud_xyz.append(sampled)
                fallback_cloud_wt.append(np.full((len(sampled),), 0.75, dtype=np.float32))
                fallback_total += len(sampled)

        for frame_idx, ts_sec, src_rgb in valid_kf_tuples:
            ann = poses_by_frame[frame_idx]
            kh, kw = src_rgb.shape[:2]
            if len(sparse_tri.xyz_world) >= 8:
                aligned_geom = align_monocular_keyframe_to_sparse(
                    src_rgb=src_rgb,
                    xyz_world=sparse_tri.xyz_world,
                    weights=sparse_tri.weights,
                    w2c=ann.world_to_camera,
                    intrinsics=ann.intrinsics,
                    geo_model=geo_model,
                    geo_params=geo_params,
                    splat_radius=self.sparse_splat_radius,
                )
            elif not fallback_cloud_xyz:
                # Minimal-motion fallback: anchor MoGe-3 keyframe 0 directly and chain subsequent frames.
                if geo_params.max_image_size > 0 and max(kw, kh) > geo_params.max_image_size:
                    tw, th = compute_inference_size(kw, kh, geo_params.max_image_size)
                    mono_in = cv2.resize(src_rgb, (tw, th), interpolation=cv2.INTER_AREA)
                else:
                    mono_in = src_rgb
                mono = geo_model.run(mono_in)
                aligned_geom = GeometryResult(
                    depth=mono.depth,
                    normals=mono.normals,
                    points=mono.points,
                    intrinsics=ann.intrinsics,
                    mask=mono.mask,
                )
                _append_fallback_anchors(aligned_geom, ann, 4000)
            else:
                aligned_geom = align_monocular_keyframe_to_sparse(
                    src_rgb=src_rgb,
                    xyz_world=np.concatenate(fallback_cloud_xyz, axis=0),
                    weights=np.concatenate(fallback_cloud_wt, axis=0),
                    w2c=ann.world_to_camera,
                    intrinsics=ann.intrinsics,
                    geo_model=geo_model,
                    geo_params=geo_params,
                    splat_radius=self.sparse_splat_radius,
                )
                _append_fallback_anchors(aligned_geom, ann, 1500)

            depth_arr = np.where(
                aligned_geom.mask.data & np.isfinite(aligned_geom.depth.data),
                aligned_geom.depth.data,
                0.0,
            ).astype(np.float32)

            if target_map_size is None:
                target_map_size = (depth_arr.shape[1], depth_arr.shape[0])
            elif (depth_arr.shape[1], depth_arr.shape[0]) != target_map_size:
                depth_arr = cv2.resize(
                    depth_arr,
                    target_map_size,
                    interpolation=cv2.INTER_NEAREST,
                ).astype(np.float32)

            map_w, map_h = target_map_size
            conf_arr = np.where(depth_arr > 1e-4, 0.85, 0.0).astype(np.float32)
            rgb_crop = cv2.resize(src_rgb, (map_w, map_h), interpolation=cv2.INTER_AREA)
            points_world = unproject_depth_to_world(depth_arr, ann.intrinsics, ann.camera_to_world)

            keyframes_data.append(
                KeyframeReconstructionData(
                    frame_index=frame_idx,
                    timestamp_sec=ts_sec,
                    depth=np.ascontiguousarray(depth_arr, dtype=np.float32),
                    confidence=conf_arr,
                    points_world=points_world,
                    rgb=np.ascontiguousarray(rgb_crop, dtype=np.uint8),
                    intrinsics=ann.intrinsics,
                    camera_to_world=ann.camera_to_world,
                    preprocess=PreprocessTransform(
                        source_width=kw,
                        source_height=kh,
                        model_width=map_w,
                        model_height=map_h,
                        crop_x1=0.0,
                        crop_y1=0.0,
                        crop_x2=float(map_w),
                        crop_y2=float(map_h),
                    ),
                )
            )

        kf_set = {kf.frame_index for kf in keyframes_data}
        mean_err = (
            float(np.mean(sparse_tri.reproj_errors))
            if len(sparse_tri.reproj_errors) > 0
            else None
        )
        ts_by_frame: dict[int, float] = {}
        if video_meta is not None and hasattr(video_meta, "frames"):
            ts_by_frame = {int(f.index): float(f.timestamp_sec) for f in video_meta.frames}
        for idx, ts_sec, _ in valid_kf_tuples:
            ts_by_frame.setdefault(idx, ts_sec)

        all_poses: list[ReconstructionFramePose] = []
        for f_idx in sorted(poses_by_frame):
            ann = poses_by_frame[f_idx]
            is_kf = f_idx in kf_set
            all_poses.append(
                ReconstructionFramePose(
                    frame_index=f_idx,
                    timestamp_sec=ts_by_frame.get(f_idx, float(f_idx) / 24.0),
                    is_keyframe=is_kf,
                    provenance="measured" if is_kf else "tracked",
                    camera_to_world=ann.camera_to_world,
                    world_to_camera=ann.world_to_camera,
                    intrinsics=ann.intrinsics,
                    confidence=0.92 if is_kf else 0.85,
                    tracked_inliers=len(sparse_tri.xyz_world) if is_kf else 0,
                    median_reprojection_error_px=mean_err if is_kf else None,
                )
            )

        map_w, map_h = target_map_size or (keyframes_data[0].depth.shape[1], keyframes_data[0].depth.shape[0])
        meta = VideoReconstructionMetadata(
            reconstruction_id=reconstruction_id,
            video_id=video_id,
            backend=self.backend_name,
            model_id=self.model_id,
            created_at_iso=datetime.now(timezone.utc).isoformat(),
            camera_convention="opencv",
            depth_convention="camera_z",
            scale_unit="arbitrary",
            point_count=0,
            map_width=map_w,
            map_height=map_h,
            keyframe_indices=tuple(kf.frame_index for kf in keyframes_data),
            poses=tuple(all_poses),
            submap_count=1,
            loop_edge_count=0,
            ba_applied=True,
        )
        return VideoReconstructionResult(metadata=meta, keyframes=tuple(keyframes_data))

    def reconstruct_keyframes(
        self,
        video_id: str,
        frames: Sequence[tuple[int, float, np.ndarray]],
        *,
        reconstruction_id: str,
    ) -> VideoReconstructionResult:
        return self._reconstruct_from_video_path(
            video_id,
            frames,
            reconstruction_id=reconstruction_id,
            source_path=None,
            video_meta=None,
        )

    def reconstruct_video(
        self,
        video_id: str,
        source_path: Path,
        frames: Sequence[tuple[int, float, np.ndarray]],
        *,
        reconstruction_id: str,
        video_meta: Any | None = None,
    ) -> VideoReconstructionResult:
        return self._reconstruct_from_video_path(
            video_id,
            frames,
            reconstruction_id=reconstruction_id,
            source_path=source_path,
            video_meta=video_meta,
        )
