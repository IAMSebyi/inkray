import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import cv2

from app.cache.storage import is_valid_cache_id
from app.geometry.transforms import compute_inference_size
from app.video.decoder import PyAVVideoDecoder
from app.video.models import VideoMetadata, VideoValidationError

ALLOWED_VIDEO_EXTENSIONS: dict[str, str] = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
}


def normalize_video_extension(filename: str, content_type: str | None) -> tuple[str, str]:
    suffix = Path(filename).suffix.lower()
    if suffix in ALLOWED_VIDEO_EXTENSIONS:
        return suffix, ALLOWED_VIDEO_EXTENSIONS[suffix]
    if content_type:
        ct = content_type.split(";")[0].strip().lower()
        for ext, mime in ALLOWED_VIDEO_EXTENSIONS.items():
            if mime == ct:
                return ext, mime
    raise VideoValidationError(
        "Unsupported video format. Upload MP4 (primary) or MOV/WebM/MKV."
    )


class VideoStore:
    def __init__(
        self,
        cache_dir: Path,
        decoder: PyAVVideoDecoder | None = None,
        *,
        max_upload_bytes: int = 250 * 1024 * 1024,
        max_duration_sec: float = 120.0,
        max_frames: int = 3600,
        max_dimension: int = 1920,
    ) -> None:
        self.cache_dir = cache_dir
        self.decoder = decoder or PyAVVideoDecoder()
        self.max_upload_bytes = max_upload_bytes
        self.max_duration_sec = max_duration_sec
        self.max_frames = max_frames
        self.max_dimension = max_dimension

    def _video_dir(self, video_id: str) -> Path:
        if not is_valid_cache_id(video_id):
            raise VideoValidationError("Invalid video ID.")
        resolved_root = self.cache_dir.resolve()
        candidate = (resolved_root / video_id).resolve()
        if candidate.parent != resolved_root:
            raise VideoValidationError("Invalid video path.")
        return candidate

    def create_staging_file(self, suffix: str) -> tuple[int, Path]:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=self.cache_dir,
            prefix=".upload_",
            suffix=suffix,
        )
        return fd, Path(tmp_path)

    def finalize_staged_file(
        self,
        staged_path: Path,
        video_id: str,
        filename: str,
        content_type: str | None,
    ) -> VideoMetadata:
        suffix, mime_type = normalize_video_extension(filename, content_type)
        if not is_valid_cache_id(video_id):
            staged_path.unlink(missing_ok=True)
            raise VideoValidationError("Invalid content digest.")

        existing = self.get_metadata(video_id)
        if existing is not None:
            staged_path.unlink(missing_ok=True)
            return existing

        try:
            metadata = self.decoder.inspect(
                staged_path,
                video_id=video_id,
                filename=Path(filename).name or f"{video_id}{suffix}",
                mime_type=mime_type,
                max_duration_sec=self.max_duration_sec,
                max_frames=self.max_frames,
                max_dimension=self.max_dimension,
            )
            video_dir = self._video_dir(video_id)
            staging_dir = Path(
                tempfile.mkdtemp(dir=self.cache_dir, prefix=f".stage_{video_id[:12]}_")
            )
            try:
                target_source = staging_dir / f"source{suffix}"
                shutil.move(str(staged_path), str(target_source))
                meta_path = staging_dir / "metadata.json"
                meta_path.write_text(
                    json.dumps(metadata.to_dict(), separators=(",", ":")),
                    encoding="utf-8",
                )
                (staging_dir / "frames").mkdir(exist_ok=True)
                try:
                    os.replace(staging_dir, video_dir)
                except OSError:
                    # Another concurrent ingest of the same video_id may have completed first.
                    existing_after = self.get_metadata(video_id)
                    if existing_after is not None:
                        return existing_after
                    raise
                return metadata
            except Exception:
                shutil.rmtree(staging_dir, ignore_errors=True)
                raise
        finally:
            staged_path.unlink(missing_ok=True)

    def ingest_bytes(
        self,
        data: bytes,
        filename: str,
        content_type: str | None = None,
    ) -> VideoMetadata:
        if len(data) == 0:
            raise VideoValidationError("Uploaded video file is empty.")
        if self.max_upload_bytes > 0 and len(data) > self.max_upload_bytes:
            raise VideoValidationError(
                f"Video exceeds upload limit of {self.max_upload_bytes // (1024 * 1024)} MB."
            )
        suffix, _ = normalize_video_extension(filename, content_type)
        fd, staged_path = self.create_staging_file(suffix)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
        except Exception:
            staged_path.unlink(missing_ok=True)
            raise
        video_id = hashlib.sha256(data).hexdigest()
        return self.finalize_staged_file(staged_path, video_id, filename, content_type)

    def get_metadata(self, video_id: str) -> VideoMetadata | None:
        if not is_valid_cache_id(video_id):
            return None
        video_dir = self._video_dir(video_id)
        meta_path = video_dir / "metadata.json"
        if not meta_path.is_file():
            return None
        source = self.get_source_path(video_id)
        if source is None:
            return None
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return None
            return VideoMetadata.from_dict(raw)
        except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError):
            return None

    def get_source_path(self, video_id: str) -> Path | None:
        if not is_valid_cache_id(video_id):
            return None
        video_dir = self._video_dir(video_id)
        if not video_dir.is_dir():
            return None
        for ext in ALLOWED_VIDEO_EXTENSIONS:
            candidate = video_dir / f"source{ext}"
            if candidate.is_file():
                return candidate
        return None

    def get_frame_jpeg(
        self,
        video_id: str,
        frame_index: int,
        max_width: int | None = None,
    ) -> tuple[bytes, int, int] | None:
        metadata = self.get_metadata(video_id)
        source_path = self.get_source_path(video_id)
        if metadata is None or source_path is None:
            return None
        if frame_index < 0 or frame_index >= metadata.frame_count:
            raise VideoValidationError(
                f"Frame index {frame_index} out of range [0, {metadata.frame_count - 1}]."
            )

        if max_width is not None and max_width > 0:
            target_w, target_h = compute_inference_size(
                metadata.width,
                metadata.height,
                max_width,
            )
        else:
            target_w = metadata.processing_width
            target_h = metadata.processing_height

        frames_dir = self._video_dir(video_id) / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        cache_file = frames_dir / f"f_{frame_index:06d}_{target_w}x{target_h}.jpg"
        if cache_file.is_file():
            return cache_file.read_bytes(), target_w, target_h

        rgb = self.decoder.decode_single_frame(
            source_path,
            metadata,
            frame_index,
            target_size=(target_w, target_h),
        )
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise VideoValidationError("Failed to encode decoded frame to JPEG.")
        payload = encoded.tobytes()

        fd, tmp_file = tempfile.mkstemp(
            dir=frames_dir,
            prefix=f".f_{frame_index:06d}_",
            suffix=".jpg",
        )
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(payload)
            os.replace(tmp_file, cache_file)
        except Exception:
            if os.path.exists(tmp_file):
                os.unlink(tmp_file)
            raise

        return payload, target_w, target_h
