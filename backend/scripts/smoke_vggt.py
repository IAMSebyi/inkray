"""Optional end-to-end CLI smoke check running real VGGT reconstruction on an MP4 clip."""

import argparse
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.inference.vggt import VGGTReconstructor
from app.reconstruction.cache import ReconstructionCache, build_reconstruction_cache_key
from app.reconstruction.trajectory import interpolate_camera_trajectory
from app.video.decoder import PyAVVideoDecoder
from app.video.keyframe_selector import AdaptiveKeyframeSelector
from app.video.models import KeyframeSelectionConfig
from app.video.storage import VideoStore


def main() -> int:
    parser = argparse.ArgumentParser(description="Run VGGT smoke reconstruction on a video file.")
    parser.add_argument("video_path", type=Path, help="Input video file (e.g. MP4)")
    parser.add_argument("--keyframes", type=int, default=6, help="Target keyframe count")
    parser.add_argument("--device", type=str, default="auto", help="Torch device (auto, cuda, cpu)")
    args = parser.parse_args()

    settings = Settings()
    reconstructor = VGGTReconstructor(
        model_id=settings.vggt_model_id,
        repo_dir=settings.vggt_repo_dir,
        device=args.device,
        process_size=settings.vggt_process_size,
        max_keyframes=settings.vggt_max_keyframes,
    )
    ok, reason = reconstructor.is_available()
    if not ok:
        print(f"VGGT unavailable: {reason}")
        return 1

    with tempfile.TemporaryDirectory(prefix="inkray_vggt_smoke_") as tmp:
        root = Path(tmp)
        decoder = PyAVVideoDecoder()
        store = VideoStore(root / "videos", decoder=decoder)
        recon_cache = ReconstructionCache(root / "reconstructions")

        raw = args.video_path.read_bytes()
        meta = store.ingest_bytes(raw, args.video_path.name)
        src = store.get_source_path(meta.video_id)
        assert src is not None

        selector = AdaptiveKeyframeSelector()
        sel = selector.select(
            src,
            meta,
            decoder,
            KeyframeSelectionConfig(target_count=args.keyframes, max_count=settings.vggt_max_keyframes),
        )
        kf_indices = [k.frame_index for k in sel.selected]
        frames = [
            (idx, meta.frames[idx].timestamp_sec, rgb)
            for idx, rgb in decoder.iter_decoded_frames(
                src,
                meta,
                target_size=(meta.processing_width, meta.processing_height),
                indices=set(kf_indices),
            )
        ]

        rec_id = build_reconstruction_cache_key(
            meta.video_id,
            reconstructor.backend_name,
            reconstructor.model_id,
            kf_indices,
            reconstructor.process_size,
        )
        result = reconstructor.reconstruct_keyframes(meta.video_id, frames, reconstruction_id=rec_id)
        poses = interpolate_camera_trajectory(meta.frames, result.metadata.poses)
        stored = recon_cache.put(result)
        print(
            f"Video {meta.video_id[:12]} ({meta.width}x{meta.height}, {meta.frame_count} frames, "
            f"rotation={meta.rotation_deg}deg, vfr={meta.is_vfr})"
        )
        print(
            f"Selected {len(kf_indices)} keyframes {kf_indices} -> reconstructed "
            f"{stored.point_count} points, {len(poses)} trajectory poses."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
