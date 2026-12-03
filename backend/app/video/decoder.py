from collections.abc import Iterator
import math
from pathlib import Path
import struct

import av
from av.error import FFmpegError
import cv2
import numpy as np

from app.geometry.transforms import compute_inference_size
from app.video.models import (
    VideoDecodeError,
    VideoFrameInfo,
    VideoMetadata,
    VideoValidationError,
)


def _rotation_from_display_matrix_bytes(raw: bytes) -> int | None:
    if len(raw) != 36:
        return None
    a, _b, _, c, _d, _, _, _, _ = struct.unpack("9i", raw)
    if math.hypot(a, c) <= 0:
        return None
    deg = round(math.degrees(math.atan2(c, a)))
    return int((round(deg / 90.0) * 90) % 360)


def _extract_side_data_pairs(side_data: object) -> list[tuple[object, object]]:
    if side_data is None:
        return []
    if isinstance(side_data, dict):
        return list(side_data.items())
    # PyAV < 16 SideDataContainer yields SideData values from __iter__, so Mapping.items() raises KeyError.
    if hasattr(side_data, "__iter__"):
        pairs: list[tuple[object, object]] = []
        for entry in side_data:
            if hasattr(entry, "buffer_size") or isinstance(entry, (bytes, bytearray, memoryview)):
                pairs.append((getattr(entry, "type", ""), entry))
            elif hasattr(side_data, "__getitem__"):
                try:
                    pairs.append((entry, side_data[entry]))
                except (KeyError, TypeError):
                    continue
        if pairs:
            return pairs
    if hasattr(side_data, "items"):
        try:
            return list(side_data.items())
        except (KeyError, TypeError):
            return []
    return []


def _rotation_from_side_data_mapping(side_data: object) -> int | None:
    for key, val in _extract_side_data_pairs(side_data):
        key_name = getattr(key, "name", None) or str(key)
        normalized = key_name.lower().replace("_", "").replace(" ", "")
        if "displaymatrix" not in normalized:
            continue
        try:
            raw = bytes(memoryview(val)) if not isinstance(val, (bytes, bytearray)) else bytes(val)
        except (TypeError, BufferError):
            try:
                raw = bytes(val)
            except TypeError:
                raw = b""
        rot = _rotation_from_display_matrix_bytes(raw)
        if rot is not None:
            return rot
    return None


def _extract_stream_rotation_deg(stream: av.video.stream.VideoStream) -> int:
    for candidate in (
        getattr(getattr(stream, "codec_context", None), "coded_side_data", None),
        getattr(stream, "side_data", None),
    ):
        rot = _rotation_from_side_data_mapping(candidate)
        if rot is not None:
            return rot

    rotate_tag = stream.metadata.get("rotate")
    if rotate_tag is not None:
        try:
            deg = float(rotate_tag)
            return int((round(deg / 90.0) * 90) % 360)
        except ValueError:
            pass

    return 0


def _probe_first_frame_rotation(path: Path) -> int:
    try:
        with av.open(str(path)) as container:
            video_streams = [s for s in container.streams if s.type == "video"]
            if not video_streams:
                return 0
            stream = video_streams[0]
            frame = next(container.decode(stream))
            rot = _rotation_from_side_data_mapping(getattr(frame, "side_data", None))
            if rot is not None:
                return rot
            frame_rot = getattr(frame, "rotation", None)
            if isinstance(frame_rot, (int, float)) and not math.isnan(float(frame_rot)):
                return int((round(float(frame_rot) / 90.0) * 90) % 360)
    except (FFmpegError, OSError, StopIteration):
        return 0
    return 0


def _apply_rotation(rgb: np.ndarray, rotation_deg: int) -> np.ndarray:
    k = (rotation_deg // 90) % 4
    if k == 0:
        return rgb
    return np.ascontiguousarray(np.rot90(rgb, k=k))


def _resize_rgb(rgb: np.ndarray, target_size: tuple[int, int] | None) -> np.ndarray:
    if target_size is None:
        return rgb
    target_w, target_h = target_size
    height, width = rgb.shape[:2]
    if width == target_w and height == target_h:
        return rgb
    interp = (
        cv2.INTER_AREA
        if target_w < width or target_h < height
        else cv2.INTER_LINEAR
    )
    return cv2.resize(rgb, (target_w, target_h), interpolation=interp)


def _compute_is_vfr(timestamps: list[float]) -> bool:
    if len(timestamps) < 3:
        return False
    deltas = np.diff(np.asarray(timestamps, dtype=np.float64))
    positive = deltas[deltas > 1e-6]
    if positive.size < 2:
        return False
    median_dt = float(np.median(positive))
    spread = float(np.max(positive) - np.min(positive))
    return spread > max(0.002, 0.05 * median_dt)


def _read_packet_timing(
    container: av.container.InputContainer,
    stream: av.video.stream.VideoStream,
) -> list[tuple[int, int | None, bool]] | None:
    entries: list[tuple[int, int | None, bool]] = []
    for order, packet in enumerate(container.demux(stream)):
        if packet.size == 0 or (packet.pts is None and packet.dts is None):
            continue
        if packet.pts is None:
            return None
        duration = int(packet.duration) if packet.duration and packet.duration > 0 else None
        entries.append((int(packet.pts), duration, bool(packet.is_keyframe), order))

    if not entries:
        return None
    entries.sort(key=lambda item: (item[0], item[3]))
    return [(pts, duration, is_kf) for pts, duration, is_kf, _ in entries]


def _read_decoded_timing(
    container: av.container.InputContainer,
    stream: av.video.stream.VideoStream,
    fallback_fps: float,
) -> list[tuple[int | None, int | None, bool]]:
    entries: list[tuple[int | None, int | None, bool]] = []
    time_base = float(stream.time_base) if stream.time_base else 1.0 / fallback_fps
    default_ticks = max(1, round((1.0 / fallback_fps) / time_base)) if time_base > 0 else 1

    for idx, frame in enumerate(container.decode(stream)):
        pts = int(frame.pts) if frame.pts is not None else idx * default_ticks
        duration = (
            int(frame.duration)
            if getattr(frame, "duration", None) and frame.duration > 0
            else None
        )
        entries.append((pts, duration, bool(frame.key_frame)))
    return entries


class PyAVVideoDecoder:
    def inspect(
        self,
        path: Path,
        video_id: str,
        filename: str,
        mime_type: str,
        *,
        max_duration_sec: float,
        max_frames: int,
        max_dimension: int,
    ) -> VideoMetadata:
        file_size = path.stat().st_size
        try:
            with av.open(str(path)) as container:
                video_streams = [s for s in container.streams if s.type == "video"]
                if not video_streams:
                    raise VideoValidationError("File contains no video stream.")
                stream = video_streams[0]
                coded_w = int(stream.codec_context.width or 0)
                coded_h = int(stream.codec_context.height or 0)
                if coded_w <= 0 or coded_h <= 0:
                    raise VideoValidationError("Video stream has invalid dimensions.")

                rotation_deg = _extract_stream_rotation_deg(stream)

                time_base = float(stream.time_base) if stream.time_base else 0.0
                avg_rate = float(stream.average_rate) if stream.average_rate else 30.0
                if avg_rate <= 0:
                    avg_rate = 30.0

                container_format = container.format.name.split(",")[0]
                codec_name = stream.codec_context.name or "unknown"
                raw_timing = _read_packet_timing(container, stream)
        except (FFmpegError, OSError) as exc:
            raise VideoDecodeError(f"Failed to inspect video: {exc}") from exc

        if rotation_deg == 0:
            rotation_deg = _probe_first_frame_rotation(path)

        display_w, display_h = (
            (coded_h, coded_w)
            if rotation_deg in (90, 270)
            else (coded_w, coded_h)
        )
        proc_w, proc_h = compute_inference_size(
            display_w,
            display_h,
            max_dimension,
        )

        if raw_timing is None:
            try:
                with av.open(str(path)) as container:
                    stream = next(s for s in container.streams if s.type == "video")
                    raw_timing = _read_decoded_timing(container, stream, avg_rate)
            except (FFmpegError, OSError, StopIteration) as exc:
                raise VideoDecodeError(f"Failed to decode video timestamps: {exc}") from exc

        if not raw_timing:
            raise VideoValidationError("Video stream contains no decodable frames.")

        if max_frames > 0 and len(raw_timing) > max_frames:
            raise VideoValidationError(
                f"Video has {len(raw_timing)} frames, exceeding limit of {max_frames}."
            )

        origin_pts = raw_timing[0][0]
        frames: list[VideoFrameInfo] = []
        timestamps: list[float] = []
        last_dur_sec: float | None = None

        for idx, (pts, dur_ticks, is_kf) in enumerate(raw_timing):
            if pts is not None and origin_pts is not None and time_base > 0:
                ts = max(0.0, float((pts - origin_pts) * time_base))
            else:
                ts = idx / avg_rate
            if timestamps and ts < timestamps[-1]:
                ts = timestamps[-1]
            dur_sec = (
                float(dur_ticks * time_base)
                if dur_ticks is not None and time_base > 0
                else None
            )
            if dur_sec is not None:
                last_dur_sec = dur_sec
            timestamps.append(ts)
            frames.append(
                VideoFrameInfo(
                    index=idx,
                    timestamp_sec=round(ts, 6),
                    pts=pts,
                    duration_sec=round(dur_sec, 6) if dur_sec is not None else None,
                    is_keyframe=is_kf,
                )
            )

        if last_dur_sec is None:
            deltas = np.diff(np.asarray(timestamps, dtype=np.float64))
            positive = deltas[deltas > 1e-6]
            last_dur_sec = float(np.median(positive)) if positive.size > 0 else 1.0 / avg_rate

        duration_sec = round(max(timestamps[-1] + last_dur_sec, 0.0), 6)
        if max_duration_sec > 0 and duration_sec > max_duration_sec:
            raise VideoValidationError(
                f"Video duration {duration_sec:.1f}s exceeds limit of {max_duration_sec:.1f}s."
            )

        nominal_fps = (
            len(frames) / duration_sec
            if duration_sec > 0 and len(frames) > 1
            else avg_rate
        )
        if avg_rate > 0 and not _compute_is_vfr(timestamps):
            nominal_fps = avg_rate

        return VideoMetadata(
            video_id=video_id,
            filename=filename,
            mime_type=mime_type,
            container_format=container_format,
            codec_name=codec_name,
            width=display_w,
            height=display_h,
            processing_width=proc_w,
            processing_height=proc_h,
            rotation_deg=rotation_deg,
            duration_sec=duration_sec,
            nominal_fps=round(float(nominal_fps), 3),
            is_vfr=_compute_is_vfr(timestamps),
            frame_count=len(frames),
            file_size_bytes=file_size,
            frames=tuple(frames),
        )

    def iter_decoded_frames(
        self,
        path: Path,
        metadata: VideoMetadata,
        *,
        target_size: tuple[int, int] | None = None,
        indices: set[int] | None = None,
    ) -> Iterator[tuple[int, np.ndarray]]:
        if indices is not None and not indices:
            return
        max_index = max(indices) if indices is not None else metadata.frame_count - 1
        try:
            with av.open(str(path)) as container:
                stream = next(s for s in container.streams if s.type == "video")
                stream.thread_type = "AUTO"
                for idx, frame in enumerate(container.decode(stream)):
                    if idx > max_index:
                        break
                    if indices is not None and idx not in indices:
                        continue
                    rgb = frame.to_ndarray(format="rgb24")
                    oriented = _apply_rotation(rgb, metadata.rotation_deg)
                    yield idx, _resize_rgb(oriented, target_size)
        except (FFmpegError, OSError, StopIteration) as exc:
            raise VideoDecodeError(f"Failed while streaming video frames: {exc}") from exc

    def decode_single_frame(
        self,
        path: Path,
        metadata: VideoMetadata,
        frame_index: int,
        *,
        target_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        if frame_index < 0 or frame_index >= metadata.frame_count:
            raise VideoValidationError(
                f"Frame index {frame_index} out of range [0, {metadata.frame_count - 1}]."
            )

        target_info = metadata.frames[frame_index]
        target_pts = target_info.pts

        if target_pts is not None:
            try:
                with av.open(str(path)) as container:
                    stream = next(s for s in container.streams if s.type == "video")
                    container.seek(target_pts, backward=True, any_frame=False, stream=stream)
                    for frame in container.decode(stream):
                        if frame.pts is not None and frame.pts < target_pts:
                            continue
                        if frame.pts is not None and frame.pts == target_pts:
                            rgb = frame.to_ndarray(format="rgb24")
                            oriented = _apply_rotation(rgb, metadata.rotation_deg)
                            return _resize_rgb(oriented, target_size)
                        if frame.pts is not None and frame.pts > target_pts:
                            break
            except (FFmpegError, OSError, StopIteration):
                pass

        for idx, rgb in self.iter_decoded_frames(
            path,
            metadata,
            target_size=target_size,
            indices={frame_index},
        ):
            if idx == frame_index:
                return rgb

        raise VideoDecodeError(f"Frame {frame_index} could not be decoded from video.")
