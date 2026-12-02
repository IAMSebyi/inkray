from dataclasses import dataclass


class VideoValidationError(ValueError):
    pass


class VideoDecodeError(RuntimeError):
    pass


@dataclass(frozen=True)
class VideoFrameInfo:
    index: int
    timestamp_sec: float
    pts: int | None
    duration_sec: float | None
    is_keyframe: bool


@dataclass(frozen=True)
class VideoMetadata:
    video_id: str
    filename: str
    mime_type: str
    container_format: str
    codec_name: str
    width: int
    height: int
    processing_width: int
    processing_height: int
    rotation_deg: int
    duration_sec: float
    nominal_fps: float
    is_vfr: bool
    frame_count: int
    file_size_bytes: int
    frames: tuple[VideoFrameInfo, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "video_id": self.video_id,
            "filename": self.filename,
            "mime_type": self.mime_type,
            "container_format": self.container_format,
            "codec_name": self.codec_name,
            "width": self.width,
            "height": self.height,
            "processing_width": self.processing_width,
            "processing_height": self.processing_height,
            "rotation_deg": self.rotation_deg,
            "duration_sec": self.duration_sec,
            "nominal_fps": self.nominal_fps,
            "is_vfr": self.is_vfr,
            "frame_count": self.frame_count,
            "file_size_bytes": self.file_size_bytes,
            "frames": [
                {
                    "index": f.index,
                    "timestamp_sec": f.timestamp_sec,
                    "pts": f.pts,
                    "duration_sec": f.duration_sec,
                    "is_keyframe": f.is_keyframe,
                }
                for f in self.frames
            ],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> "VideoMetadata":
        raw_frames = raw["frames"]
        if not isinstance(raw_frames, list):
            raise ValueError("Invalid video metadata: frames must be a list")
        frames = tuple(
            VideoFrameInfo(
                index=int(item["index"]),
                timestamp_sec=float(item["timestamp_sec"]),
                pts=int(item["pts"]) if item.get("pts") is not None else None,
                duration_sec=(
                    float(item["duration_sec"])
                    if item.get("duration_sec") is not None
                    else None
                ),
                is_keyframe=bool(item.get("is_keyframe", False)),
            )
            for item in raw_frames
        )
        return cls(
            video_id=str(raw["video_id"]),
            filename=str(raw["filename"]),
            mime_type=str(raw["mime_type"]),
            container_format=str(raw["container_format"]),
            codec_name=str(raw["codec_name"]),
            width=int(raw["width"]),
            height=int(raw["height"]),
            processing_width=int(raw["processing_width"]),
            processing_height=int(raw["processing_height"]),
            rotation_deg=int(raw.get("rotation_deg", 0)),
            duration_sec=float(raw["duration_sec"]),
            nominal_fps=float(raw["nominal_fps"]),
            is_vfr=bool(raw["is_vfr"]),
            frame_count=int(raw["frame_count"]),
            file_size_bytes=int(raw["file_size_bytes"]),
            frames=frames,
        )


@dataclass(frozen=True)
class KeyframeSelectionConfig:
    target_count: int = 8
    min_count: int = 2
    max_count: int = 12
    min_temporal_gap_sec: float = 0.25
    similarity_threshold: float = 0.96
    cut_threshold: float = 0.45
    analysis_max_width: int = 320


@dataclass(frozen=True)
class KeyframeCandidate:
    frame_index: int
    timestamp_sec: float
    sharpness: float
    motion_score: float
    visual_change: float
    score: float
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "frame_index": self.frame_index,
            "timestamp_sec": self.timestamp_sec,
            "sharpness": self.sharpness,
            "motion_score": self.motion_score,
            "visual_change": self.visual_change,
            "score": self.score,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class KeyframeSelectionResult:
    selected: tuple[KeyframeCandidate, ...]
    is_static_scene: bool
    analyzed_frame_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "selected": [item.to_dict() for item in self.selected],
            "is_static_scene": self.is_static_scene,
            "analyzed_frame_count": self.analyzed_frame_count,
        }
