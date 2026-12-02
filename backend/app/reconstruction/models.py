from dataclasses import dataclass
from typing import Literal

import numpy as np

from app.geometry.intrinsics import CameraIntrinsics

PoseProvenance = Literal["measured", "tracked", "interpolated", "invalid"]
PoseMode = Literal["pnp_refined", "slerp"]


class ReconstructionError(RuntimeError):
    pass


@dataclass(frozen=True)
class PreprocessTransform:
    source_width: int
    source_height: int
    model_width: int
    model_height: int
    crop_x1: float
    crop_y1: float
    crop_x2: float
    crop_y2: float

    def to_dict(self) -> dict[str, object]:
        return {
            "source_width": self.source_width,
            "source_height": self.source_height,
            "model_width": self.model_width,
            "model_height": self.model_height,
            "crop_x1": self.crop_x1,
            "crop_y1": self.crop_y1,
            "crop_x2": self.crop_x2,
            "crop_y2": self.crop_y2,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> "PreprocessTransform":
        return cls(
            source_width=int(raw["source_width"]),
            source_height=int(raw["source_height"]),
            model_width=int(raw["model_width"]),
            model_height=int(raw["model_height"]),
            crop_x1=float(raw["crop_x1"]),
            crop_y1=float(raw["crop_y1"]),
            crop_x2=float(raw["crop_x2"]),
            crop_y2=float(raw["crop_y2"]),
        )


@dataclass(frozen=True)
class ReconstructionFramePose:
    frame_index: int
    timestamp_sec: float
    is_keyframe: bool
    provenance: PoseProvenance
    camera_to_world: np.ndarray
    world_to_camera: np.ndarray
    intrinsics: CameraIntrinsics
    confidence: float
    tracked_inliers: int = 0
    median_reprojection_error_px: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "frame_index": self.frame_index,
            "timestamp_sec": self.timestamp_sec,
            "is_keyframe": self.is_keyframe,
            "provenance": self.provenance,
            "camera_to_world": self.camera_to_world.astype(float).tolist(),
            "world_to_camera": self.world_to_camera.astype(float).tolist(),
            "intrinsics": self.intrinsics.matrix.astype(float).tolist(),
            "confidence": float(self.confidence),
            "tracked_inliers": int(self.tracked_inliers),
            "median_reprojection_error_px": (
                float(self.median_reprojection_error_px)
                if self.median_reprojection_error_px is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> "ReconstructionFramePose":
        c2w = np.asarray(raw["camera_to_world"], dtype=np.float32)
        w2c = np.asarray(raw["world_to_camera"], dtype=np.float32)
        k = np.asarray(raw["intrinsics"], dtype=np.float32)
        if c2w.shape != (4, 4) or w2c.shape != (4, 4) or k.shape != (3, 3):
            raise ValueError("Invalid pose matrix shape in reconstruction metadata.")
        err = raw.get("median_reprojection_error_px")
        return cls(
            frame_index=int(raw["frame_index"]),
            timestamp_sec=float(raw["timestamp_sec"]),
            is_keyframe=bool(raw["is_keyframe"]),
            provenance=str(raw["provenance"]),  # type: ignore[arg-type]
            camera_to_world=c2w,
            world_to_camera=w2c,
            intrinsics=CameraIntrinsics(matrix=k),
            confidence=float(raw["confidence"]),
            tracked_inliers=int(raw.get("tracked_inliers", 0)),
            median_reprojection_error_px=float(err) if err is not None else None,
        )


@dataclass(frozen=True)
class KeyframeReconstructionData:
    frame_index: int
    timestamp_sec: float
    depth: np.ndarray
    confidence: np.ndarray
    points_world: np.ndarray
    rgb: np.ndarray
    intrinsics: CameraIntrinsics
    camera_to_world: np.ndarray
    preprocess: PreprocessTransform


@dataclass(frozen=True)
class VideoReconstructionMetadata:
    reconstruction_id: str
    video_id: str
    backend: str
    model_id: str
    created_at_iso: str
    camera_convention: str
    depth_convention: str
    scale_unit: str
    point_count: int
    map_width: int
    map_height: int
    keyframe_indices: tuple[int, ...]
    poses: tuple[ReconstructionFramePose, ...]
    pose_mode: PoseMode = "pnp_refined"
    submap_count: int = 1
    loop_edge_count: int = 0
    ba_applied: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "reconstruction_id": self.reconstruction_id,
            "video_id": self.video_id,
            "backend": self.backend,
            "model_id": self.model_id,
            "created_at_iso": self.created_at_iso,
            "camera_convention": self.camera_convention,
            "depth_convention": self.depth_convention,
            "scale_unit": self.scale_unit,
            "point_count": int(self.point_count),
            "map_width": int(self.map_width),
            "map_height": int(self.map_height),
            "keyframe_indices": [int(i) for i in self.keyframe_indices],
            "pose_mode": self.pose_mode,
            "submap_count": int(self.submap_count),
            "loop_edge_count": int(self.loop_edge_count),
            "ba_applied": bool(self.ba_applied),
            "poses": [p.to_dict() for p in self.poses],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> "VideoReconstructionMetadata":
        raw_poses = raw["poses"]
        raw_kf = raw["keyframe_indices"]
        if not isinstance(raw_poses, list) or not isinstance(raw_kf, list):
            raise ValueError("Invalid reconstruction metadata lists.")
        raw_pose_mode = str(raw.get("pose_mode", "pnp_refined"))
        pose_mode: PoseMode = "slerp" if raw_pose_mode == "slerp" else "pnp_refined"
        return cls(
            reconstruction_id=str(raw["reconstruction_id"]),
            video_id=str(raw["video_id"]),
            backend=str(raw["backend"]),
            model_id=str(raw["model_id"]),
            created_at_iso=str(raw["created_at_iso"]),
            camera_convention=str(raw["camera_convention"]),
            depth_convention=str(raw["depth_convention"]),
            scale_unit=str(raw["scale_unit"]),
            point_count=int(raw["point_count"]),
            map_width=int(raw["map_width"]),
            map_height=int(raw["map_height"]),
            keyframe_indices=tuple(int(i) for i in raw_kf),
            poses=tuple(ReconstructionFramePose.from_dict(p) for p in raw_poses),
            pose_mode=pose_mode,
            submap_count=int(raw.get("submap_count", 1)),
            loop_edge_count=int(raw.get("loop_edge_count", 0)),
            ba_applied=bool(raw.get("ba_applied", False)),
        )


@dataclass(frozen=True)
class VideoReconstructionResult:
    metadata: VideoReconstructionMetadata
    keyframes: tuple[KeyframeReconstructionData, ...]
