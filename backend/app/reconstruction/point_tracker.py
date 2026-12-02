from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from app.inference.base import ModelUnavailableError
from app.inference.memory import move_to_device, offload_to_cpu, resolve_device
from app.reconstruction.models import ReconstructionError


@dataclass(frozen=True)
class PointTrackResult:
    """Bidirectional normalized 2D point trajectories and visibilities over video frames."""

    frame_indices: tuple[int, ...]
    tracks_norm: np.ndarray
    visibility: np.ndarray
    backend_used: str


class PointTracker(ABC):
    backend_name: str
    model_id: str

    @abstractmethod
    def is_available(self) -> tuple[bool, str | None]:
        ...

    @abstractmethod
    def track_points(
        self,
        frames_rgb: Sequence[tuple[int, np.ndarray]],
        *,
        anchor_pos: int,
        queries_norm: np.ndarray,
    ) -> PointTrackResult:
        ...


class OpticalFlowLKTracker(PointTracker):
    """Pure OpenCV bidirectional pyramidal Lucas-Kanade tracker with FB-error filtering."""

    backend_name = "lk"
    model_id = "opencv-pyr-lk"

    def __init__(self, *, max_fb_error_px: float = 2.0) -> None:
        self.max_fb_error_px = max_fb_error_px

    def is_available(self) -> tuple[bool, str | None]:
        return True, None

    def _sweep_direction(
        self,
        grays: Sequence[np.ndarray],
        positions: Sequence[int],
        init_pts_px: np.ndarray,
        width: int,
        height: int,
        tracks_px: np.ndarray,
        vis_out: np.ndarray,
    ) -> None:
        prev_gray = grays[positions[0]]
        cur_pts = init_pts_px.copy()
        alive = np.ones((len(init_pts_px),), dtype=bool)

        for pos in positions[1:]:
            if not np.any(alive):
                break
            curr_gray = grays[pos]
            active_idx = np.flatnonzero(alive)
            pts_in = cur_pts[active_idx].reshape(-1, 1, 2).astype(np.float32)

            next_pts, fwd_status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray,
                curr_gray,
                pts_in,
                None,
                winSize=(21, 21),
                maxLevel=3,
            )
            if next_pts is None or fwd_status is None:
                alive[:] = False
                break

            back_pts, bwd_status, _ = cv2.calcOpticalFlowPyrLK(
                curr_gray,
                prev_gray,
                next_pts,
                None,
                winSize=(21, 21),
                maxLevel=3,
            )
            if back_pts is None or bwd_status is None:
                alive[:] = False
                break

            fb_err = np.linalg.norm(
                pts_in.reshape(-1, 2) - back_pts.reshape(-1, 2),
                axis=1,
            )
            nx = next_pts[:, 0, 0]
            ny = next_pts[:, 0, 1]
            ok = (
                (fwd_status.reshape(-1) == 1)
                & (bwd_status.reshape(-1) == 1)
                & (fb_err <= self.max_fb_error_px)
                & (nx >= 0.0)
                & (nx < float(width))
                & (ny >= 0.0)
                & (ny < float(height))
            )
            for local_i, global_i in enumerate(active_idx):
                if ok[local_i]:
                    px_val = np.array([nx[local_i], ny[local_i]], dtype=np.float32)
                    cur_pts[global_i] = px_val
                    tracks_px[pos, global_i] = px_val
                    vis_out[pos, global_i] = max(
                        0.3,
                        float(1.0 - (fb_err[local_i] / max(self.max_fb_error_px * 1.5, 1e-3))),
                    )
                else:
                    alive[global_i] = False
            prev_gray = curr_gray

    def track_points(
        self,
        frames_rgb: Sequence[tuple[int, np.ndarray]],
        *,
        anchor_pos: int,
        queries_norm: np.ndarray,
    ) -> PointTrackResult:
        if not frames_rgb:
            raise ReconstructionError("At least one frame is required for point tracking.")
        if anchor_pos < 0 or anchor_pos >= len(frames_rgb):
            raise ReconstructionError("Invalid anchor frame position for point tracking.")

        q = np.asarray(queries_norm, dtype=np.float32).reshape(-1, 2)
        if len(q) == 0:
            raise ReconstructionError("At least one query point is required.")

        h, w = frames_rgb[0][1].shape[:2]
        grays = [cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for _idx, rgb in frames_rgb]
        num_frames = len(frames_rgb)
        num_pts = len(q)

        # Inkray normalized [0, 1] maps to OpenCV corner lattice (u*w - 0.5, v*h - 0.5).
        init_px = np.column_stack(
            [
                np.clip(q[:, 0] * float(w) - 0.5, 0.0, float(max(0, w - 1))),
                np.clip(q[:, 1] * float(h) - 0.5, 0.0, float(max(0, h - 1))),
            ]
        ).astype(np.float32)

        tracks_px = np.zeros((num_frames, num_pts, 2), dtype=np.float32)
        vis_out = np.zeros((num_frames, num_pts), dtype=np.float32)
        tracks_px[anchor_pos] = init_px
        vis_out[anchor_pos] = 1.0

        if anchor_pos < num_frames - 1:
            fwd_positions = list(range(anchor_pos, num_frames))
            self._sweep_direction(grays, fwd_positions, init_px, w, h, tracks_px, vis_out)

        if anchor_pos > 0:
            bwd_positions = list(range(anchor_pos, -1, -1))
            self._sweep_direction(grays, bwd_positions, init_px, w, h, tracks_px, vis_out)

        tracks_norm = np.empty_like(tracks_px)
        tracks_norm[..., 0] = (tracks_px[..., 0] + 0.5) / float(max(1, w))
        tracks_norm[..., 1] = (tracks_px[..., 1] + 0.5) / float(max(1, h))
        return PointTrackResult(
            frame_indices=tuple(idx for idx, _rgb in frames_rgb),
            tracks_norm=tracks_norm,
            visibility=vis_out,
            backend_used=self.backend_name,
        )


class TapNextPPTracker(PointTracker):
    """Google DeepMind TAPNext++ / TAPNext causal bidirectional point tracker wrapper."""

    backend_name = "tapnextpp"

    def __init__(
        self,
        *,
        checkpoint_path: str = "",
        repo_id: str = "google/tapnet",
        filename: str = "tapnextpp_512.ckpt",
        process_size: int = 512,
        device: str = "auto",
        lazy_load: bool = True,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.repo_id = repo_id
        self.filename = filename
        self.model_id = f"{repo_id}/{filename}"
        self.process_size = max(128, int(process_size))
        self.device_pref = device
        self._model: torch.nn.Module | None = None
        self._model_kind: str = "tapnextpp"
        self._active_device = torch.device("cpu")
        if not lazy_load:
            self._ensure_loaded()

    def _import_tapnet(self):
        try:
            from tapnet.tapnextpp.votsp2026.model import TAPNextPP

            return "tapnextpp", TAPNextPP
        except ImportError:
            pass
        try:
            from tapnet.tapnext.tapnext_torch import TAPNext
            from tapnet.tapnext.tapnext_torch_utils import restore_model_from_jax_checkpoint

            return "tapnext", (TAPNext, restore_model_from_jax_checkpoint)
        except ImportError as exc:
            raise ModelUnavailableError(
                "Google TAPNext++ is not installed. Install with: "
                "pip install \"tapnet[torch] @ git+https://github.com/google-deepmind/tapnet.git\"."
            ) from exc

    def is_available(self) -> tuple[bool, str | None]:
        try:
            self._import_tapnet()
        except ModelUnavailableError as exc:
            return False, str(exc)
        return True, None

    def unavailable_reason(self) -> str | None:
        ok, reason = self.is_available()
        return None if ok else reason

    def _resolve_checkpoint(self, kind: str) -> str:
        if self.checkpoint_path:
            local = Path(self.checkpoint_path)
            if not local.is_file():
                raise ModelUnavailableError(f"TAPNext++ checkpoint not found at {local}.")
            return str(local)
        try:
            from huggingface_hub import hf_hub_download

            return str(hf_hub_download(repo_id=self.repo_id, filename=self.filename))
        except Exception as exc:
            if kind == "tapnextpp":
                # TAPNextPP.from_checkpoint handles built-in GCS fallback caching by filename.
                return self.filename
            raise ModelUnavailableError(
                f"Failed to download TAPNext++ weights ({self.repo_id}/{self.filename}): {exc}"
            ) from exc

    def _ensure_loaded(self) -> torch.nn.Module:
        if self._model is not None:
            return self._model
        kind, imported = self._import_tapnet()
        ckpt = self._resolve_checkpoint(kind)
        target_dev = resolve_device(self.device_pref)

        try:
            if kind == "tapnextpp":
                TAPNextPP = imported
                model = TAPNextPP.from_checkpoint(
                    ckpt,
                    device=str(target_dev),
                    input_resolution=self.process_size,
                )
                self._active_device = target_dev
            else:
                TAPNext, restore_fn = imported
                model = TAPNext(image_size=(self.process_size, self.process_size))
                restore_fn(model, ckpt)
                self._active_device = torch.device("cpu")
        except Exception as exc:
            raise ModelUnavailableError(f"Failed to load TAPNext++ model: {exc}") from exc

        model.eval()
        self._model = model
        self._model_kind = kind
        return model

    def activate_device(self) -> None:
        if self._model is None:
            self._ensure_loaded()
        target = resolve_device(self.device_pref)
        self._active_device = move_to_device(self._model, self._active_device, target)

    def offload_to_cpu(self) -> None:
        self._active_device = offload_to_cpu(self._model, self._active_device)

    def _prepare_sweep_tensors(
        self,
        rgb_seq: Sequence[np.ndarray],
        queries_norm: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.process_size
        frames_proc = [
            cv2.resize(rgb, (s, s), interpolation=cv2.INTER_AREA)
            if rgb.shape[0] != s or rgb.shape[1] != s
            else rgb
            for rgb in rgb_seq
        ]
        # TAPNet expects video [1, T, H, W, 3] scaled to [-1, 1] and query_points [1, N, 3] in (t, y, x).
        arr = (np.stack(frames_proc, axis=0).astype(np.float32) / 127.5) - 1.0
        video_t = torch.from_numpy(arr).unsqueeze(0).to(device=self._active_device, dtype=torch.float32)

        q = np.asarray(queries_norm, dtype=np.float32).reshape(-1, 2)
        qy = np.clip(q[:, 1] * float(s), 0.0, float(s - 1))
        qx = np.clip(q[:, 0] * float(s), 0.0, float(s - 1))
        qt = np.zeros_like(qx)
        query_np = np.stack([qt, qy, qx], axis=-1)[None, ...]
        query_t = torch.from_numpy(query_np).to(device=self._active_device, dtype=torch.float32)
        return video_t, query_t

    def _run_sweep(
        self,
        rgb_seq: Sequence[np.ndarray],
        queries_norm: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        model = self._ensure_loaded()
        self.activate_device()
        s = self.process_size
        num_frames = len(rgb_seq)
        num_pts = len(queries_norm)

        if self._model_kind == "tapnextpp" and hasattr(model, "track_frame"):
            q = np.asarray(queries_norm, dtype=np.float32).reshape(-1, 2)
            # VOTSP2026 TAPNextPP.track_frame uses BGR uint8 frames resized internally and (x, y) queries.
            first_h, first_w = rgb_seq[0].shape[:2]
            q_xy = np.column_stack([q[:, 0] * float(first_w), q[:, 1] * float(first_h)]).astype(np.float32)
            tracks_norm = np.zeros((num_frames, num_pts, 2), dtype=np.float32)
            vis = np.zeros((num_frames, num_pts), dtype=np.float32)
            state = None
            with torch.inference_mode():
                swap_yx: bool | None = None
                for t_i, rgb in enumerate(rgb_seq):
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    if t_i == 0:
                        pos, v_mask, state = model.track_frame(bgr, query_points_xy=q_xy)  # type: ignore[operator]
                    else:
                        pos, v_mask, state = model.track_frame(bgr, state=state)  # type: ignore[operator]
                    pos_np = np.asarray(
                        pos.detach().cpu() if torch.is_tensor(pos) else pos,
                        dtype=np.float32,
                    ).reshape(-1, 2)
                    if swap_yx is None and t_i == 0 and len(pos_np) > 0:
                        err_xy = float(np.mean(np.linalg.norm(pos_np - q_xy, axis=1)))
                        err_yx = float(np.mean(np.linalg.norm(pos_np[:, ::-1] - q_xy, axis=1)))
                        swap_yx = err_yx + 4.0 < err_xy
                    if swap_yx:
                        pos_np = pos_np[:, ::-1]
                    v_raw = (
                        v_mask.detach().cpu().numpy()
                        if torch.is_tensor(v_mask)
                        else np.asarray(v_mask)
                    )
                    if v_raw.dtype == bool:
                        vis_np = v_raw.astype(np.float32).reshape(-1)
                    else:
                        vis_np = v_raw.astype(np.float32).reshape(-1)
                        if np.any((vis_np < -0.05) | (vis_np > 1.05)):
                            vis_np = 1.0 / (1.0 + np.exp(-np.clip(vis_np, -20.0, 20.0)))
                    fh, fw = rgb.shape[:2]
                    tracks_norm[t_i, :, 0] = np.clip(pos_np[:, 0] / float(max(1, fw)), 0.0, 1.0)
                    tracks_norm[t_i, :, 1] = np.clip(pos_np[:, 1] / float(max(1, fh)), 0.0, 1.0)
                    vis[t_i] = np.clip(vis_np, 0.0, 1.0)
            return tracks_norm, vis

        video_t, query_t = self._prepare_sweep_tensors(rgb_seq, queries_norm)
        try:
            with torch.inference_mode():
                outputs = model(video=video_t, query_points=query_t)
        finally:
            del video_t, query_t
            if self._active_device.type == "cuda":
                torch.cuda.empty_cache()

        pred_tracks = outputs[0] if isinstance(outputs, (tuple, list)) else outputs["tracks"]
        visible_logits = outputs[2] if isinstance(outputs, (tuple, list)) and len(outputs) > 2 else None
        pts = pred_tracks.squeeze(0).detach().cpu().numpy().astype(np.float32)
        if pts.shape[0] != num_frames and pts.shape[1] == num_frames:
            pts = np.transpose(pts, (1, 0, 2))

        tracks_norm = np.empty((num_frames, num_pts, 2), dtype=np.float32)
        # Core TAPNext outputs coordinates ordered as (y, x) in model resolution [0, s].
        tracks_norm[..., 0] = np.clip(pts[..., 1] / float(s), 0.0, 1.0)
        tracks_norm[..., 1] = np.clip(pts[..., 0] / float(s), 0.0, 1.0)

        if visible_logits is not None:
            v_prob = torch.sigmoid(visible_logits).squeeze(0).detach().cpu().numpy().astype(np.float32)
            if v_prob.ndim == 3:
                v_prob = v_prob[..., 0]
            if v_prob.shape[0] != num_frames and v_prob.shape[1] == num_frames:
                v_prob = v_prob.T
            vis = np.clip(v_prob, 0.0, 1.0)
        else:
            vis = np.ones((num_frames, num_pts), dtype=np.float32)

        return tracks_norm, vis

    def track_points(
        self,
        frames_rgb: Sequence[tuple[int, np.ndarray]],
        *,
        anchor_pos: int,
        queries_norm: np.ndarray,
    ) -> PointTrackResult:
        if not frames_rgb:
            raise ReconstructionError("At least one frame is required for point tracking.")
        if anchor_pos < 0 or anchor_pos >= len(frames_rgb):
            raise ReconstructionError("Invalid anchor frame position for point tracking.")

        q = np.asarray(queries_norm, dtype=np.float32).reshape(-1, 2)
        if len(q) == 0:
            raise ReconstructionError("At least one query point is required.")

        rgbs = [rgb for _idx, rgb in frames_rgb]
        num_frames = len(rgbs)
        num_pts = len(q)
        tracks_norm = np.zeros((num_frames, num_pts, 2), dtype=np.float32)
        vis = np.zeros((num_frames, num_pts), dtype=np.float32)

        fwd_tracks, fwd_vis = self._run_sweep(rgbs[anchor_pos:], q)
        tracks_norm[anchor_pos:] = fwd_tracks
        vis[anchor_pos:] = fwd_vis

        if anchor_pos > 0:
            bwd_tracks, bwd_vis = self._run_sweep(list(reversed(rgbs[: anchor_pos + 1])), q)
            tracks_norm[:anchor_pos] = bwd_tracks[:0:-1]
            vis[:anchor_pos] = bwd_vis[:0:-1]

        tracks_norm[anchor_pos] = q
        vis[anchor_pos] = 1.0

        return PointTrackResult(
            frame_indices=tuple(idx for idx, _rgb in frames_rgb),
            tracks_norm=tracks_norm,
            visibility=vis,
            backend_used=self.backend_name,
        )


def create_point_tracker(
    requested_backend: str,
    *,
    tapnext_tracker: TapNextPPTracker | None,
    lk_tracker: OpticalFlowLKTracker,
) -> PointTracker:
    backend = requested_backend.strip().lower()
    if backend == "lk":
        return lk_tracker
    if backend == "tapnextpp":
        if tapnext_tracker is None:
            raise ModelUnavailableError("TAPNext++ tracker is not configured.")
        ok, reason = tapnext_tracker.is_available()
        if not ok:
            raise ModelUnavailableError(reason or "TAPNext++ tracker is unavailable.")
        return tapnext_tracker
    if backend == "auto":
        if tapnext_tracker is not None:
            ok, _reason = tapnext_tracker.is_available()
            if ok:
                return tapnext_tracker
        return lk_tracker
    raise ReconstructionError(f"Unknown point tracker backend {requested_backend!r}.")
