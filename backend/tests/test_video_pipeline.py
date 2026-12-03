from fractions import Fraction
import io
from pathlib import Path
import struct

import av
import numpy as np
import pytest

from app.video.decoder import PyAVVideoDecoder
from app.video.keyframe_selector import AdaptiveKeyframeSelector
from app.video.models import (
    KeyframeSelectionConfig,
    VideoDecodeError,
    VideoValidationError,
)
from app.video.storage import VideoStore


def _make_textured_frame(
    width: int,
    height: int,
    shift_x: int = 0,
    tag_color: tuple[int, int, int] = (240, 30, 30),
    blur_step: int = 0,
    solid_color: tuple[int, int, int] | None = None,
) -> np.ndarray:
    if solid_color is not None:
        return np.full((height, width, 3), solid_color, dtype=np.uint8)

    yy, xx = np.mgrid[0:height, 0:width]
    grid = (
        (((xx + shift_x) // 8) % 2) * 80
        + ((yy // 8) % 2) * 80
        + (((xx + shift_x + yy) // 4) % 2) * 40
    ).astype(np.uint8)
    rgb = np.stack([grid, np.roll(grid, 3, axis=1), 220 - grid // 2], axis=-1)

    if blur_step > 0:
        # Box blur via strided mean for synthetic motion-blur simulation
        k = blur_step
        acc = rgb.astype(np.float32)
        for dx in range(1, k):
            acc += np.roll(rgb, dx, axis=1).astype(np.float32)
        rgb = np.clip(acc / k, 0, 255).astype(np.uint8)

    # Distinct top-left marker for orientation and frame verification
    rgb[:12, :12] = tag_color
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def _patch_mp4_display_rotation(raw_mp4: bytes, rotation_deg: int) -> bytes:
    """Rewrite the MP4 tkhd 3x3 matrix atom so PyAV decodes authentic display_matrix side data."""
    k = (rotation_deg // 90) % 4
    if k == 0:
        return raw_mp4
    matrices = {
        1: (0, -65536, 0, 65536, 0, 0, 0, 0, 1073741824),
        2: (-65536, 0, 0, 0, -65536, 0, 0, 0, 1073741824),
        3: (0, 65536, 0, -65536, 0, 0, 0, 0, 1073741824),
    }
    data = bytearray(raw_mp4)
    ident = struct.pack(">9i", 65536, 0, 0, 0, 65536, 0, 0, 0, 1073741824)
    tkhd_pos = data.find(b"tkhd")
    if tkhd_pos < 0:
        raise ValueError("Missing tkhd atom in MP4 payload.")
    matrix_pos = data.find(ident, tkhd_pos)
    if matrix_pos < 0:
        raise ValueError("Missing identity display matrix in MP4 tkhd atom.")
    data[matrix_pos : matrix_pos + 36] = struct.pack(">9i", *matrices[k])
    return bytes(data)


def _encode_mp4_bytes(
    frames_rgb: list[np.ndarray],
    pts_list: list[int] | None = None,
    time_base: Fraction = Fraction(1, 30),
    rotate_deg: int = 0,
) -> bytes:
    buf = io.BytesIO()
    rate = Fraction(time_base.denominator, time_base.numerator)
    with av.open(buf, mode="w", format="mp4") as container:
        h, w = frames_rgb[0].shape[:2]
        stream = container.add_stream("mpeg4", rate=min(rate, Fraction(1000, 1)))
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.time_base = time_base

        for idx, rgb in enumerate(frames_rgb):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = pts_list[idx] if pts_list is not None else idx
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    raw = buf.getvalue()
    return _patch_mp4_display_rotation(raw, rotate_deg) if rotate_deg else raw


def test_decoder_cfr_metadata_and_single_frame_seek(tmp_path: Path) -> None:
    frames = [
        _make_textured_frame(96, 64, shift_x=i * 4, tag_color=(240 if i == 5 else 20, 40, 200))
        for i in range(10)
    ]
    data = _encode_mp4_bytes(frames, time_base=Fraction(1, 10))
    mp4_path = tmp_path / "cfr.mp4"
    mp4_path.write_bytes(data)

    decoder = PyAVVideoDecoder()
    meta = decoder.inspect(
        mp4_path,
        video_id="a" * 64,
        filename="cfr.mp4",
        mime_type="video/mp4",
        max_duration_sec=60.0,
        max_frames=100,
        max_dimension=1920,
    )

    assert meta.width == 96
    assert meta.height == 64
    assert meta.rotation_deg == 0
    assert meta.frame_count == 10
    assert meta.is_vfr is False
    assert meta.frames[0].timestamp_sec == 0.0
    assert meta.frames[5].timestamp_sec == pytest.approx(0.5, abs=0.02)

    decoded = decoder.decode_single_frame(mp4_path, meta, 5)
    assert decoded.shape == (64, 96, 3)
    # Top-left tag on frame 5 is red-dominant (240, 40, 200), unlike blue-dominant neighbors
    assert int(decoded[4, 4, 0]) > 180
    decoded_zero = decoder.decode_single_frame(mp4_path, meta, 0)
    assert int(decoded_zero[4, 4, 0]) < 80


def test_decoder_vfr_timestamps_and_display_rotation(tmp_path: Path) -> None:
    coded_w, coded_h = 80, 60
    frames = [_make_textured_frame(coded_w, coded_h, shift_x=i * 2) for i in range(6)]
    pts_ticks = [0, 100, 350, 450, 900, 1000]
    vfr_bytes = _encode_mp4_bytes(
        frames,
        pts_list=pts_ticks,
        time_base=Fraction(1, 1000),
        rotate_deg=90,
    )
    mp4_path = tmp_path / "vfr_rot90.mp4"
    mp4_path.write_bytes(vfr_bytes)

    decoder = PyAVVideoDecoder()
    meta = decoder.inspect(
        mp4_path,
        video_id="b" * 64,
        filename="vfr_rot90.mp4",
        mime_type="video/mp4",
        max_duration_sec=60.0,
        max_frames=100,
        max_dimension=1920,
    )

    assert meta.is_vfr is True
    assert meta.rotation_deg == 90
    assert meta.width == coded_h
    assert meta.height == coded_w
    assert meta.frames[2].timestamp_sec == pytest.approx(0.35, abs=0.01)
    assert meta.frames[4].timestamp_sec == pytest.approx(0.90, abs=0.01)

    decoded = decoder.decode_single_frame(mp4_path, meta, 0)
    assert decoded.shape == (coded_w, coded_h, 3)
    # 90-degree CCW rotation moves top-left red square into bottom-left corner
    bl_red_excess = int(decoded[-4, 4, 0]) - int(decoded[-4, 4, 2])
    tr_red_excess = int(decoded[4, -4, 0]) - int(decoded[4, -4, 2])
    assert bl_red_excess > 120
    assert tr_red_excess < 80


def test_video_store_validation_and_traversal_safety(tmp_path: Path) -> None:
    store = VideoStore(
        tmp_path / "videos",
        max_upload_bytes=1024 * 1024,
        max_duration_sec=2.0,
        max_frames=10,
    )

    with pytest.raises(VideoValidationError):
        store.ingest_bytes(b"", "empty.mp4")

    with pytest.raises(VideoValidationError):
        store.ingest_bytes(b"not a video", "bad.txt")

    with pytest.raises(VideoDecodeError):
        store.ingest_bytes(b"\x00\x00\x00\x18ftypmp42truncated", "corrupt.mp4")

    # Staging temp uploads must not leave stale files on failed ingest
    assert [p for p in (tmp_path / "videos").iterdir() if p.name.startswith(".upload_")] == []

    # Path traversal checks
    assert store.get_metadata("../etc/passwd") is None
    assert store.get_source_path("deadbeef" + "../x") is None

    too_many = [_make_textured_frame(64, 48, shift_x=i) for i in range(15)]
    over_limit = _encode_mp4_bytes(too_many)
    with pytest.raises(VideoValidationError, match="frames"):
        store.ingest_bytes(over_limit, "too_many.mp4")

    valid_bytes = _encode_mp4_bytes(too_many[:5])
    meta = store.ingest_bytes(valid_bytes, "valid.mp4")
    cached_meta = store.ingest_bytes(valid_bytes, "valid_copy.mp4")
    assert cached_meta.video_id == meta.video_id


def test_keyframe_selector_dynamic_static_and_cut(tmp_path: Path) -> None:
    decoder = PyAVVideoDecoder()
    store = VideoStore(tmp_path / "videos", decoder=decoder)
    selector = AdaptiveKeyframeSelector()

    # Dynamic panning sequence with blurred frames at index 4, 5
    pan_frames = [
        _make_textured_frame(
            128,
            96,
            shift_x=i * 6,
            blur_step=7 if i in (4, 5) else 0,
        )
        for i in range(16)
    ]
    pan_meta = store.ingest_bytes(_encode_mp4_bytes(pan_frames), "pan.mp4")
    pan_src = store.get_source_path(pan_meta.video_id)
    assert pan_src is not None

    cfg = KeyframeSelectionConfig(target_count=5, min_count=2, max_count=8, min_temporal_gap_sec=0.05)
    sel1 = selector.select(pan_src, pan_meta, decoder, cfg)
    sel2 = selector.select(pan_src, pan_meta, decoder, cfg)
    assert sel1 == sel2
    assert sel1.is_static_scene is False
    selected_indices = [item.frame_index for item in sel1.selected]
    assert 2 <= len(selected_indices) <= 5
    assert selected_indices == sorted(selected_indices)
    # Blurred frames should be disfavored
    assert 4 not in selected_indices or len(selected_indices) < 4

    # Static tripod sequence
    static_frame = _make_textured_frame(96, 64, shift_x=0)
    static_meta = store.ingest_bytes(_encode_mp4_bytes([static_frame] * 14), "static.mp4")
    static_src = store.get_source_path(static_meta.video_id)
    assert static_src is not None
    static_sel = selector.select(static_src, static_meta, decoder, cfg)
    assert static_sel.is_static_scene is True
    assert len(static_sel.selected) == cfg.min_count

    # Scene cut sequence
    scene_a = _make_textured_frame(96, 64, solid_color=(20, 40, 200))
    scene_b = _make_textured_frame(96, 64, solid_color=(230, 190, 20))
    cut_frames = [scene_a] * 6 + [scene_b] * 6
    cut_meta = store.ingest_bytes(_encode_mp4_bytes(cut_frames), "cut.mp4")
    cut_src = store.get_source_path(cut_meta.video_id)
    assert cut_src is not None
    cut_sel = selector.select(
        cut_src,
        cut_meta,
        decoder,
        KeyframeSelectionConfig(target_count=5, min_count=2, max_count=6, min_temporal_gap_sec=0.05),
    )
    assert any(item.reason == "scene_cut" for item in cut_sel.selected)


def test_video_store_and_decoder_zero_caps_allow_unbounded_inputs(tmp_path: Path) -> None:
    frames = [_make_textured_frame(64, 48, shift_x=i * 3) for i in range(6)]
    raw_mp4 = _encode_mp4_bytes(frames, time_base=Fraction(1, 24))
    decoder = PyAVVideoDecoder()
    store = VideoStore(
        tmp_path / "unbounded_store",
        decoder=decoder,
        max_upload_bytes=0,
        max_duration_sec=0.0,
        max_frames=0,
    )
    meta = store.ingest_bytes(raw_mp4, "long_ok.mp4")
    assert meta.frame_count == 6
    assert store.get_metadata(meta.video_id) is not None

    capped_store = VideoStore(
        tmp_path / "capped_store",
        decoder=decoder,
        max_upload_bytes=len(raw_mp4) + 1024,
        max_duration_sec=10.0,
        max_frames=4,
    )
    with pytest.raises(VideoValidationError):
        capped_store.ingest_bytes(raw_mp4, "too_many_frames.mp4")


def test_stream_rotation_supports_uppercase_and_empty_coded_side_data() -> None:
    from collections.abc import Mapping
    from types import SimpleNamespace

    from app.video.decoder import _extract_stream_rotation_deg, _rotation_from_side_data_mapping

    mat90 = struct.pack("9i", 0, -65536, 0, 65536, 0, 0, 0, 0, 1073741824)
    stream_upper = SimpleNamespace(
        codec_context=SimpleNamespace(coded_side_data={}),
        side_data={"DISPLAYMATRIX": mat90},
        metadata={},
    )
    assert _extract_stream_rotation_deg(stream_upper) == 90  # type: ignore[arg-type]

    stream_meta = SimpleNamespace(
        codec_context=SimpleNamespace(coded_side_data={}),
        side_data=None,
        metadata={"rotate": "270"},
    )
    assert _extract_stream_rotation_deg(stream_meta) == 270  # type: ignore[arg-type]

    # Reproduce PyAV < 16 SideDataContainer where __iter__ yields SideData values while __getitem__ expects type key.
    class _FakeSideDataItem:
        type = "DISPLAYMATRIX"
        buffer_size = 36

        def __bytes__(self) -> bytes:
            return mat90

    class _FakeLegacySideDataContainer(Mapping[object, object]):
        def __init__(self) -> None:
            self._item = _FakeSideDataItem()

        def __getitem__(self, key: object) -> object:
            if key == "DISPLAYMATRIX":
                return self._item
            raise KeyError(key)

        def __iter__(self):  # type: ignore[override]
            return iter([self._item])

        def __len__(self) -> int:
            return 1

    assert _rotation_from_side_data_mapping(_FakeLegacySideDataContainer()) == 90
