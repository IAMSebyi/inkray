from collections.abc import Sequence
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Literal
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np

from app.cache.storage import is_valid_cache_id
from app.reconstruction.depth_fusion import DepthFusionConfig, DepthFusionOutput
from app.reconstruction.dynamic_occlusion import DynamicOcclusionConfig, DynamicOcclusionResult
from app.reconstruction.meshing import MeshingConfig, ReconstructedMesh
from app.reconstruction.models import (
    KeyframeReconstructionData,
    PoseMode,
    VideoReconstructionMetadata,
    VideoReconstructionResult,
)
from app.reconstruction.surface_tracking import SurfaceTrackResult

RECONSTRUCTION_CACHE_VERSION = 2
PointCloudKind = Literal["points", "colors", "confidence"]
FusionCloudKind = Literal["points", "colors", "normals", "confidence"]
MeshArrayKind = Literal["vertices", "faces", "normals", "colors"]
KeyframeMapKind = Literal["depth", "confidence", "points"]
VALID_POINTCLOUD_KINDS: tuple[PointCloudKind, ...] = ("points", "colors", "confidence")
VALID_FUSION_CLOUD_KINDS: tuple[FusionCloudKind, ...] = ("points", "colors", "normals", "confidence")
VALID_MESH_ARRAY_KINDS: tuple[MeshArrayKind, ...] = ("vertices", "faces", "normals", "colors")
VALID_KEYFRAME_MAP_KINDS: tuple[KeyframeMapKind, ...] = ("depth", "confidence", "points")


def build_reconstruction_cache_key(
    video_id: str,
    backend: str,
    model_id: str,
    keyframe_indices: Sequence[int],
    process_size: int,
    pose_mode: PoseMode = "pnp_refined",
    submap_size: int = 10,
    submap_overlap: int = 3,
) -> str:
    body: dict[str, object] = {
        "version": RECONSTRUCTION_CACHE_VERSION,
        "video_id": video_id,
        "backend": backend,
        "model_id": model_id,
        "keyframe_indices": [int(i) for i in keyframe_indices],
        "process_size": int(process_size),
    }
    if pose_mode != "pnp_refined":
        body["pose_mode"] = pose_mode
    if len(keyframe_indices) > submap_size:
        body["submap_size"] = int(submap_size)
        body["submap_overlap"] = int(submap_overlap)
    payload = json.dumps(
        body,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_fusion_cache_key(
    reconstruction_id: str,
    config: DepthFusionConfig,
    frame_indices: Sequence[int],
) -> str:
    payload = json.dumps(
        {
            "version": RECONSTRUCTION_CACHE_VERSION,
            "reconstruction_id": reconstruction_id,
            "config": config.to_dict(),
            "frame_indices": [int(i) for i in frame_indices],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:32]


def build_mesh_cache_key(
    reconstruction_id: str,
    fusion_id: str | None,
    config: MeshingConfig,
) -> str:
    payload = json.dumps(
        {
            "version": RECONSTRUCTION_CACHE_VERSION,
            "reconstruction_id": reconstruction_id,
            "fusion_id": fusion_id,
            "config": config.to_dict(),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:32]


def build_surface_track_cache_key(
    reconstruction_id: str,
    signature_payload: dict[str, object],
) -> str:
    payload = json.dumps(
        {
            "version": RECONSTRUCTION_CACHE_VERSION,
            "reconstruction_id": reconstruction_id,
            "params": signature_payload,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:32]


def build_occlusion_cache_key(
    reconstruction_id: str,
    config: DynamicOcclusionConfig,
    frame_indices: Sequence[int],
    fusion_id: str | None = None,
) -> str:
    payload = json.dumps(
        {
            "version": RECONSTRUCTION_CACHE_VERSION,
            "reconstruction_id": reconstruction_id,
            "fusion_id": fusion_id,
            "config": config.to_dict(),
            "frame_indices": [int(i) for i in frame_indices],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:32]


def build_merged_pointcloud(
    keyframes: Sequence[KeyframeReconstructionData],
    *,
    max_points: int = 300_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not keyframes:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint8),
            np.empty((0,), dtype=np.float32),
        )

    per_kf_budget = max(1, max_points // len(keyframes))
    all_pts: list[np.ndarray] = []
    all_cols: list[np.ndarray] = []
    all_confs: list[np.ndarray] = []

    for kf in keyframes:
        h, w = kf.depth.shape
        total = h * w
        stride = max(1, int(np.ceil(np.sqrt(total / per_kf_budget)))) if total > per_kf_budget else 1

        pts_sub = kf.points_world[::stride, ::stride].reshape(-1, 3)
        depth_sub = kf.depth[::stride, ::stride].reshape(-1)
        conf_sub = kf.confidence[::stride, ::stride].reshape(-1)
        rgb_sub = kf.rgb[::stride, ::stride].reshape(-1, 3)

        geom_valid = (
            np.isfinite(depth_sub)
            & (depth_sub > 1e-4)
            & np.isfinite(conf_sub)
            & np.all(np.isfinite(pts_sub), axis=1)
        )
        conf_valid = geom_valid & (conf_sub >= 0.2)
        if int(np.sum(conf_valid)) >= 64:
            valid = conf_valid
        else:
            fallback_valid = geom_valid & (conf_sub >= 0.05)
            valid = fallback_valid if int(np.sum(fallback_valid)) >= 16 else geom_valid
        if np.any(valid):
            all_pts.append(pts_sub[valid].astype(np.float32))
            all_cols.append(rgb_sub[valid].astype(np.uint8))
            all_confs.append(conf_sub[valid].astype(np.float32))

    if not all_pts:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint8),
            np.empty((0,), dtype=np.float32),
        )

    points = np.concatenate(all_pts, axis=0)
    colors = np.concatenate(all_cols, axis=0)
    confidence = np.concatenate(all_confs, axis=0)

    if len(points) > max_points:
        step = max(1, len(points) // max_points)
        points = points[::step][:max_points]
        colors = colors[::step][:max_points]
        confidence = confidence[::step][:max_points]

    return (
        np.ascontiguousarray(points, dtype=np.float32),
        np.ascontiguousarray(colors, dtype=np.uint8),
        np.ascontiguousarray(confidence, dtype=np.float32),
    )


@lru_cache(maxsize=32)
def _load_meta_checked(
    meta_path: Path,
    pointcloud_path: Path,
    fingerprint: tuple[int, int, int, int],
) -> VideoReconstructionMetadata | None:
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("cache_version") != RECONSTRUCTION_CACHE_VERSION:
            return None
        meta = VideoReconstructionMetadata.from_dict(raw)
        rec_dir = meta_path.parent
        with np.load(pointcloud_path, allow_pickle=False) as archive:
            if not set(VALID_POINTCLOUD_KINDS).issubset(archive.files):
                return None
        for kf_idx in meta.keyframe_indices:
            kf_file = rec_dir / "keyframes" / f"f_{kf_idx:06d}.npz"
            if not kf_file.is_file():
                return None
        return meta
    except (
        OSError,
        json.JSONDecodeError,
        UnicodeDecodeError,
        BadZipFile,
        ZlibError,
        EOFError,
        ValueError,
        KeyError,
        TypeError,
    ):
        return None


class ReconstructionCache:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir

    def _record_dir(self, reconstruction_id: str) -> Path | None:
        if not is_valid_cache_id(reconstruction_id):
            return None
        root = self.cache_dir.resolve()
        candidate = (root / reconstruction_id).resolve()
        if candidate.parent != root:
            return None
        return candidate

    def get_metadata(self, reconstruction_id: str) -> VideoReconstructionMetadata | None:
        rec_dir = self._record_dir(reconstruction_id)
        if rec_dir is None:
            return None
        meta_path = rec_dir / "metadata.json"
        pc_path = rec_dir / "pointcloud.npz"
        try:
            ms = meta_path.stat()
            ps = pc_path.stat()
        except FileNotFoundError:
            return None
        return _load_meta_checked(
            meta_path,
            pc_path,
            (ms.st_mtime_ns, ms.st_size, ps.st_mtime_ns, ps.st_size),
        )

    def put(
        self,
        result: VideoReconstructionResult,
        *,
        max_preview_points: int = 300_000,
    ) -> VideoReconstructionMetadata:
        meta = result.metadata
        if not is_valid_cache_id(meta.reconstruction_id):
            raise ValueError("Invalid reconstruction ID.")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target_dir = self._record_dir(meta.reconstruction_id)
        assert target_dir is not None

        existing = self.get_metadata(meta.reconstruction_id)
        if existing is not None:
            return existing

        points, colors, point_conf = build_merged_pointcloud(
            result.keyframes,
            max_points=max_preview_points,
        )
        updated_meta = VideoReconstructionMetadata(
            reconstruction_id=meta.reconstruction_id,
            video_id=meta.video_id,
            backend=meta.backend,
            model_id=meta.model_id,
            created_at_iso=meta.created_at_iso,
            camera_convention=meta.camera_convention,
            depth_convention=meta.depth_convention,
            scale_unit=meta.scale_unit,
            point_count=int(len(points)),
            map_width=meta.map_width,
            map_height=meta.map_height,
            keyframe_indices=meta.keyframe_indices,
            poses=meta.poses,
            pose_mode=meta.pose_mode,
            submap_count=meta.submap_count,
            loop_edge_count=meta.loop_edge_count,
            ba_applied=meta.ba_applied,
        )

        staging_dir = Path(
            tempfile.mkdtemp(
                dir=self.cache_dir,
                prefix=f".stage_{meta.reconstruction_id[:12]}_",
            )
        )
        try:
            kf_dir = staging_dir / "keyframes"
            kf_dir.mkdir(parents=True, exist_ok=True)

            with (staging_dir / "pointcloud.npz").open("wb") as f:
                np.savez_compressed(
                    f,
                    points=points,
                    colors=colors,
                    confidence=point_conf,
                )

            for kf in result.keyframes:
                kf_path = kf_dir / f"f_{kf.frame_index:06d}.npz"
                with kf_path.open("wb") as f:
                    np.savez_compressed(
                        f,
                        depth=kf.depth.astype(np.float32),
                        confidence=kf.confidence.astype(np.float32),
                        points=kf.points_world.astype(np.float32),
                    )

            meta_payload = {
                **updated_meta.to_dict(),
                "cache_version": RECONSTRUCTION_CACHE_VERSION,
            }
            (staging_dir / "metadata.json").write_text(
                json.dumps(meta_payload, separators=(",", ":")),
                encoding="utf-8",
            )

            try:
                os.replace(staging_dir, target_dir)
            except OSError:
                existing_after = self.get_metadata(meta.reconstruction_id)
                if existing_after is not None:
                    return existing_after
                raise
            return updated_meta
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

    def load_pointcloud_array(
        self,
        reconstruction_id: str,
        kind: PointCloudKind,
    ) -> tuple[bytes, tuple[int, ...], str] | None:
        if kind not in VALID_POINTCLOUD_KINDS:
            return None
        meta = self.get_metadata(reconstruction_id)
        rec_dir = self._record_dir(reconstruction_id)
        if meta is None or rec_dir is None:
            return None
        pc_path = rec_dir / "pointcloud.npz"
        try:
            with np.load(pc_path, allow_pickle=False) as archive:
                arr = np.ascontiguousarray(archive[kind])
                return arr.tobytes(), arr.shape, arr.dtype.name
        except (OSError, BadZipFile, ZlibError, KeyError, ValueError):
            return None

    def load_keyframe_map_array(
        self,
        reconstruction_id: str,
        frame_index: int,
        kind: KeyframeMapKind,
    ) -> tuple[bytes, tuple[int, ...], str] | None:
        if kind not in VALID_KEYFRAME_MAP_KINDS:
            return None
        meta = self.get_metadata(reconstruction_id)
        rec_dir = self._record_dir(reconstruction_id)
        if meta is None or rec_dir is None:
            return None
        if frame_index not in meta.keyframe_indices:
            return None
        kf_path = rec_dir / "keyframes" / f"f_{frame_index:06d}.npz"
        if not kf_path.is_file():
            return None
        try:
            with np.load(kf_path, allow_pickle=False) as archive:
                arr = np.ascontiguousarray(archive[kind])
                return arr.tobytes(), arr.shape, arr.dtype.name
        except (OSError, BadZipFile, ZlibError, KeyError, ValueError):
            return None

    def save_job_status(self, job_id: str, payload: dict[str, object]) -> None:
        if not is_valid_cache_id(job_id):
            return
        jobs_dir = self.cache_dir / "jobs"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        target = jobs_dir / f"{job_id}.json"
        fd, tmp_path = tempfile.mkstemp(dir=jobs_dir, prefix=f".{job_id}_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, separators=(",", ":"))
            os.replace(tmp_path, target)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    def load_job_status(self, job_id: str) -> dict[str, object] | None:
        if not is_valid_cache_id(job_id):
            return None
        target = (self.cache_dir / "jobs" / f"{job_id}.json").resolve()
        jobs_root = (self.cache_dir / "jobs").resolve()
        if target.parent != jobs_root or not target.is_file():
            return None
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else None
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return None

    def load_pointcloud_bundle(
        self,
        reconstruction_id: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        meta = self.get_metadata(reconstruction_id)
        rec_dir = self._record_dir(reconstruction_id)
        if meta is None or rec_dir is None:
            return None
        pc_path = rec_dir / "pointcloud.npz"
        try:
            with np.load(pc_path, allow_pickle=False) as archive:
                return (
                    np.ascontiguousarray(archive["points"], dtype=np.float32),
                    np.ascontiguousarray(archive["colors"], dtype=np.uint8),
                    np.ascontiguousarray(archive["confidence"], dtype=np.float32),
                )
        except (OSError, BadZipFile, ZlibError, KeyError, ValueError):
            return None

    def load_keyframe_maps(
        self,
        reconstruction_id: str,
        frame_index: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        meta = self.get_metadata(reconstruction_id)
        rec_dir = self._record_dir(reconstruction_id)
        if meta is None or rec_dir is None or frame_index not in meta.keyframe_indices:
            return None
        kf_path = rec_dir / "keyframes" / f"f_{frame_index:06d}.npz"
        if not kf_path.is_file():
            return None
        try:
            with np.load(kf_path, allow_pickle=False) as archive:
                return (
                    np.ascontiguousarray(archive["depth"], dtype=np.float32),
                    np.ascontiguousarray(archive["confidence"], dtype=np.float32),
                    np.ascontiguousarray(archive["points"], dtype=np.float32),
                )
        except (OSError, BadZipFile, ZlibError, KeyError, ValueError):
            return None

    def _subrecord_dir(self, reconstruction_id: str, bucket: str, sub_id: str) -> Path | None:
        if not is_valid_cache_id(sub_id):
            return None
        rec_dir = self._record_dir(reconstruction_id)
        if rec_dir is None:
            return None
        root = (rec_dir / bucket).resolve()
        candidate = (root / sub_id).resolve()
        if candidate.parent != root:
            return None
        return candidate

    def get_fusion_metadata(
        self,
        reconstruction_id: str,
        fusion_id: str,
    ) -> dict[str, object] | None:
        target = self._subrecord_dir(reconstruction_id, "fusions", fusion_id)
        if target is None or not (target / "metadata.json").is_file() or not (target / "cloud.npz").is_file():
            return None
        try:
            raw = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else None
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return None

    def put_fusion(self, reconstruction_id: str, output: DepthFusionOutput) -> dict[str, object]:
        rec_dir = self._record_dir(reconstruction_id)
        target_dir = self._subrecord_dir(reconstruction_id, "fusions", output.fusion_id)
        if rec_dir is None or target_dir is None:
            raise ValueError("Invalid reconstruction or fusion ID.")
        existing = self.get_fusion_metadata(reconstruction_id, output.fusion_id)
        if existing is not None:
            return existing

        fusions_root = rec_dir / "fusions"
        fusions_root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(dir=fusions_root, prefix=f".stage_{output.fusion_id[:10]}_"))
        try:
            frames_dir = staging / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            with (staging / "cloud.npz").open("wb") as f:
                np.savez_compressed(
                    f,
                    points=output.points_world.astype(np.float32),
                    colors=output.colors.astype(np.uint8),
                    normals=output.normals_world.astype(np.float32),
                    confidence=output.confidence.astype(np.float32),
                )
            frame_indices: list[int] = []
            for view in output.views:
                frame_indices.append(int(view.frame_index))
                with (frames_dir / f"f_{view.frame_index:06d}.npz").open("wb") as f:
                    np.savez_compressed(
                        f,
                        depth=view.depth.astype(np.float32),
                        confidence=view.confidence.astype(np.float32),
                        points=view.points_world.astype(np.float32),
                    )
            meta_payload: dict[str, object] = {
                "cache_version": RECONSTRUCTION_CACHE_VERSION,
                "fusion_id": output.fusion_id,
                "reconstruction_id": reconstruction_id,
                "config": output.config.to_dict(),
                "mean_camera_distance": float(output.mean_camera_distance),
                "max_3d_distance": float(output.max_3d_distance),
                "point_count": int(len(output.points_world)),
                "frame_indices": frame_indices,
            }
            (staging / "metadata.json").write_text(
                json.dumps(meta_payload, separators=(",", ":")),
                encoding="utf-8",
            )
            try:
                os.replace(staging, target_dir)
            except OSError:
                after = self.get_fusion_metadata(reconstruction_id, output.fusion_id)
                if after is not None:
                    return after
                raise
            return meta_payload
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    def load_fusion_cloud_bundle(
        self,
        reconstruction_id: str,
        fusion_id: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        target = self._subrecord_dir(reconstruction_id, "fusions", fusion_id)
        if target is None or not (target / "cloud.npz").is_file():
            return None
        try:
            with np.load(target / "cloud.npz", allow_pickle=False) as archive:
                return (
                    np.ascontiguousarray(archive["points"], dtype=np.float32),
                    np.ascontiguousarray(archive["colors"], dtype=np.uint8),
                    np.ascontiguousarray(archive["normals"], dtype=np.float32),
                    np.ascontiguousarray(archive["confidence"], dtype=np.float32),
                )
        except (OSError, BadZipFile, ZlibError, KeyError, ValueError):
            return None

    def load_fusion_cloud_array(
        self,
        reconstruction_id: str,
        fusion_id: str,
        kind: FusionCloudKind,
    ) -> tuple[bytes, tuple[int, ...], str] | None:
        if kind not in VALID_FUSION_CLOUD_KINDS:
            return None
        target = self._subrecord_dir(reconstruction_id, "fusions", fusion_id)
        if target is None or not (target / "cloud.npz").is_file():
            return None
        try:
            with np.load(target / "cloud.npz", allow_pickle=False) as archive:
                arr = np.ascontiguousarray(archive[kind])
                return arr.tobytes(), arr.shape, arr.dtype.name
        except (OSError, BadZipFile, ZlibError, KeyError, ValueError):
            return None

    def load_fusion_frame_maps(
        self,
        reconstruction_id: str,
        fusion_id: str,
        frame_index: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        target = self._subrecord_dir(reconstruction_id, "fusions", fusion_id)
        if target is None:
            return None
        fp = target / "frames" / f"f_{frame_index:06d}.npz"
        if not fp.is_file():
            return None
        try:
            with np.load(fp, allow_pickle=False) as archive:
                return (
                    np.ascontiguousarray(archive["depth"], dtype=np.float32),
                    np.ascontiguousarray(archive["confidence"], dtype=np.float32),
                    np.ascontiguousarray(archive["points"], dtype=np.float32),
                )
        except (OSError, BadZipFile, ZlibError, KeyError, ValueError):
            return None

    def load_fusion_frame_map_array(
        self,
        reconstruction_id: str,
        fusion_id: str,
        frame_index: int,
        kind: KeyframeMapKind,
    ) -> tuple[bytes, tuple[int, ...], str] | None:
        if kind not in VALID_KEYFRAME_MAP_KINDS:
            return None
        target = self._subrecord_dir(reconstruction_id, "fusions", fusion_id)
        if target is None:
            return None
        fp = target / "frames" / f"f_{frame_index:06d}.npz"
        if not fp.is_file():
            return None
        try:
            with np.load(fp, allow_pickle=False) as archive:
                arr = np.ascontiguousarray(archive[kind])
                return arr.tobytes(), arr.shape, arr.dtype.name
        except (OSError, BadZipFile, ZlibError, KeyError, ValueError):
            return None

    def get_mesh_metadata(self, reconstruction_id: str, mesh_id: str) -> dict[str, object] | None:
        target = self._subrecord_dir(reconstruction_id, "meshes", mesh_id)
        if target is None or not (target / "metadata.json").is_file() or not (target / "mesh.npz").is_file():
            return None
        try:
            raw = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else None
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return None

    def put_mesh(
        self,
        reconstruction_id: str,
        mesh: ReconstructedMesh,
        *,
        fusion_id: str | None = None,
    ) -> dict[str, object]:
        rec_dir = self._record_dir(reconstruction_id)
        target_dir = self._subrecord_dir(reconstruction_id, "meshes", mesh.mesh_id)
        if rec_dir is None or target_dir is None:
            raise ValueError("Invalid reconstruction or mesh ID.")
        existing = self.get_mesh_metadata(reconstruction_id, mesh.mesh_id)
        if existing is not None:
            return existing

        meshes_root = rec_dir / "meshes"
        meshes_root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(dir=meshes_root, prefix=f".stage_{mesh.mesh_id[:10]}_"))
        try:
            with (staging / "mesh.npz").open("wb") as f:
                np.savez_compressed(
                    f,
                    vertices=mesh.vertices.astype(np.float32),
                    faces=mesh.faces.astype(np.uint32),
                    normals=mesh.vertex_normals.astype(np.float32),
                    colors=mesh.vertex_colors.astype(np.uint8),
                )
            meta_payload: dict[str, object] = {
                "cache_version": RECONSTRUCTION_CACHE_VERSION,
                "mesh_id": mesh.mesh_id,
                "reconstruction_id": reconstruction_id,
                "fusion_id": fusion_id,
                "method": mesh.method,
                "engine_used": mesh.engine_used,
                "vertex_count": mesh.vertex_count,
                "face_count": mesh.face_count,
                "parameters": mesh.parameters,
            }
            (staging / "metadata.json").write_text(
                json.dumps(meta_payload, separators=(",", ":")),
                encoding="utf-8",
            )
            try:
                os.replace(staging, target_dir)
            except OSError:
                after = self.get_mesh_metadata(reconstruction_id, mesh.mesh_id)
                if after is not None:
                    return after
                raise
            return meta_payload
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    def load_mesh_array(
        self,
        reconstruction_id: str,
        mesh_id: str,
        kind: MeshArrayKind,
    ) -> tuple[bytes, tuple[int, ...], str] | None:
        if kind not in VALID_MESH_ARRAY_KINDS:
            return None
        target = self._subrecord_dir(reconstruction_id, "meshes", mesh_id)
        if target is None or not (target / "mesh.npz").is_file():
            return None
        try:
            with np.load(target / "mesh.npz", allow_pickle=False) as archive:
                arr = np.ascontiguousarray(archive[kind])
                return arr.tobytes(), arr.shape, arr.dtype.name
        except (OSError, BadZipFile, ZlibError, KeyError, ValueError):
            return None

    def load_mesh(self, reconstruction_id: str, mesh_id: str) -> ReconstructedMesh | None:
        meta = self.get_mesh_metadata(reconstruction_id, mesh_id)
        target = self._subrecord_dir(reconstruction_id, "meshes", mesh_id)
        if meta is None or target is None or not (target / "mesh.npz").is_file():
            return None
        try:
            with np.load(target / "mesh.npz", allow_pickle=False) as archive:
                return ReconstructedMesh(
                    mesh_id=mesh_id,
                    method=str(meta["method"]),  # type: ignore[arg-type]
                    engine_used=str(meta["engine_used"]),
                    vertices=np.ascontiguousarray(archive["vertices"], dtype=np.float32),
                    faces=np.ascontiguousarray(archive["faces"], dtype=np.uint32),
                    vertex_normals=np.ascontiguousarray(archive["normals"], dtype=np.float32),
                    vertex_colors=np.ascontiguousarray(archive["colors"], dtype=np.uint8),
                    parameters=dict(meta.get("parameters", {})),  # type: ignore[arg-type]
                )
        except (OSError, BadZipFile, ZlibError, KeyError, ValueError, TypeError):
            return None

    def get_surface_track(self, reconstruction_id: str, track_id: str) -> dict[str, object] | None:
        target = self._subrecord_dir(reconstruction_id, "tracks", track_id)
        if target is None or not (target / "track.json").is_file():
            return None
        try:
            raw = json.loads((target / "track.json").read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else None
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return None

    def put_surface_track(
        self,
        reconstruction_id: str,
        result: SurfaceTrackResult,
    ) -> dict[str, object]:
        rec_dir = self._record_dir(reconstruction_id)
        target_dir = self._subrecord_dir(reconstruction_id, "tracks", result.track_id)
        if rec_dir is None or target_dir is None:
            raise ValueError("Invalid reconstruction or track ID.")
        existing = self.get_surface_track(reconstruction_id, result.track_id)
        if existing is not None:
            return existing

        payload: dict[str, object] = {
            "track_id": result.track_id,
            "reconstruction_id": reconstruction_id,
            "mode": result.mode,
            "tracker_used": result.tracker_used,
            "anchor_frame_index": int(result.anchor_frame_index),
            "frame_indices": [int(i) for i in result.frame_indices],
            "matrices_world": result.matrices_world.astype(float).tolist(),
            "confidences": result.confidences.astype(float).tolist(),
            "inlier_counts": [int(c) for c in result.inlier_counts],
            "mean_inliers": float(result.mean_inliers),
        }
        tracks_root = rec_dir / "tracks"
        tracks_root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(dir=tracks_root, prefix=f".stage_{result.track_id[:10]}_"))
        try:
            (staging / "track.json").write_text(
                json.dumps(payload, separators=(",", ":")),
                encoding="utf-8",
            )
            try:
                os.replace(staging, target_dir)
            except OSError:
                after = self.get_surface_track(reconstruction_id, result.track_id)
                if after is not None:
                    return after
                raise
            return payload
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    def get_occlusion_metadata(self, reconstruction_id: str, occlusion_id: str) -> dict[str, object] | None:
        target = self._subrecord_dir(reconstruction_id, "occlusions", occlusion_id)
        if target is None or not (target / "metadata.json").is_file() or not (target / "depths.npz").is_file():
            return None
        try:
            raw = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else None
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return None

    def put_occlusion(self, result: DynamicOcclusionResult) -> dict[str, object]:
        rec_dir = self._record_dir(result.reconstruction_id)
        target_dir = self._subrecord_dir(result.reconstruction_id, "occlusions", result.occlusion_id)
        if rec_dir is None or target_dir is None:
            raise ValueError("Invalid reconstruction or occlusion ID.")
        existing = self.get_occlusion_metadata(result.reconstruction_id, result.occlusion_id)
        if existing is not None:
            return existing

        occ_root = rec_dir / "occlusions"
        occ_root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(dir=occ_root, prefix=f".stage_{result.occlusion_id[:10]}_"))
        try:
            with (staging / "depths.npz").open("wb") as f:
                np.savez_compressed(f, depths=result.depths_u16.astype(np.uint16))
            meta_payload: dict[str, object] = {
                "cache_version": RECONSTRUCTION_CACHE_VERSION,
                "occlusion_id": result.occlusion_id,
                "reconstruction_id": result.reconstruction_id,
                "geometry_model": result.geometry_model,
                "width": int(result.width),
                "height": int(result.height),
                "depth_max": float(result.depth_max),
                "frame_indices": [int(i) for i in result.frame_indices],
            }
            (staging / "metadata.json").write_text(
                json.dumps(meta_payload, separators=(",", ":")),
                encoding="utf-8",
            )
            try:
                os.replace(staging, target_dir)
            except OSError:
                after = self.get_occlusion_metadata(result.reconstruction_id, result.occlusion_id)
                if after is not None:
                    return after
                raise
            return meta_payload
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    def load_occlusion_depths_u16(
        self,
        reconstruction_id: str,
        occlusion_id: str,
    ) -> tuple[bytes, tuple[int, ...], str] | None:
        target = self._subrecord_dir(reconstruction_id, "occlusions", occlusion_id)
        if target is None or not (target / "depths.npz").is_file():
            return None
        try:
            with np.load(target / "depths.npz", allow_pickle=False) as archive:
                arr = np.ascontiguousarray(archive["depths"], dtype=np.uint16)
                return arr.tobytes(), arr.shape, arr.dtype.name
        except (OSError, BadZipFile, ZlibError, KeyError, ValueError):
            return None

    def load_occlusion_bundle(
        self,
        reconstruction_id: str,
        occlusion_id: str,
    ) -> tuple[dict[str, object], np.ndarray] | None:
        meta = self.get_occlusion_metadata(reconstruction_id, occlusion_id)
        target = self._subrecord_dir(reconstruction_id, "occlusions", occlusion_id)
        if meta is None or target is None or not (target / "depths.npz").is_file():
            return None
        try:
            with np.load(target / "depths.npz", allow_pickle=False) as archive:
                arr = np.ascontiguousarray(archive["depths"], dtype=np.uint16)
                return meta, arr
        except (OSError, BadZipFile, ZlibError, KeyError, ValueError):
            return None
