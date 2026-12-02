from dataclasses import dataclass, field
import os
from pathlib import Path


MODELS_DIR = Path(__file__).resolve().parents[1] / ".cache" / "models"


@dataclass(frozen=True)
class Settings:
    max_upload_bytes: int = int(os.getenv("INKRAY_MAX_UPLOAD_BYTES", "33554432"))
    max_image_pixels: int = int(os.getenv("INKRAY_MAX_IMAGE_PIXELS", "64000000"))
    model_id: str = os.getenv("INKRAY_MOGE_MODEL_ID", "Ruicheng/moge-3-vitl")
    device: str = os.getenv("INKRAY_DEVICE", "auto")
    use_fp16: bool = os.getenv("INKRAY_MOGE_FP16", "true").lower() in ("1", "true", "yes")
    resolution_level: int = int(os.getenv("INKRAY_MOGE_RESOLUTION_LEVEL", "9"))
    refine_steps: int = int(os.getenv("INKRAY_MOGE_REFINE_STEPS", "3"))
    max_image_size: int = int(os.getenv("INKRAY_MAX_IMAGE_SIZE", "1024"))
    appearance_model_id: str = os.getenv(
        "INKRAY_APPEARANCE_MODEL_ID", "prs-eth/marigold-iid-lighting-v1-1"
    )
    appearance_use_fp16: bool = os.getenv("INKRAY_APPEARANCE_FP16", "true").lower() in (
        "1",
        "true",
        "yes",
    )
    appearance_denoising_steps: int = int(os.getenv("INKRAY_APPEARANCE_STEPS", "4"))
    appearance_processing_resolution: int = int(os.getenv("INKRAY_APPEARANCE_RES", "768"))
    appearance_ensemble_size: int = int(os.getenv("INKRAY_APPEARANCE_ENSEMBLE", "1"))
    appearance_seed: int = int(os.getenv("INKRAY_APPEARANCE_SEED", "42"))
    appearance_max_image_size: int = int(os.getenv("INKRAY_APPEARANCE_MAX_IMAGE_SIZE", "1024"))
    normal_model_id: str = os.getenv(
        "INKRAY_NORMALS_MODEL_ID", "prs-eth/marigold-normals-v1-1"
    )
    normal_use_fp16: bool = os.getenv("INKRAY_NORMALS_FP16", "true").lower() in (
        "1",
        "true",
        "yes",
    )
    normal_denoising_steps: int = int(os.getenv("INKRAY_NORMALS_STEPS", "4"))
    normal_processing_resolution: int = int(os.getenv("INKRAY_NORMALS_RES", "768"))
    normal_ensemble_size: int = int(os.getenv("INKRAY_NORMALS_ENSEMBLE", "1"))
    normal_seed: int = int(os.getenv("INKRAY_NORMALS_SEED", "42"))
    marigold_v2_repo: str = field(default_factory=lambda: os.getenv(
        "INKRAY_MARIGOLD_V2_REPO", "",
    ))
    marigold_v2_python: str = field(default_factory=lambda: os.getenv(
        "INKRAY_MARIGOLD_V2_PYTHON", "",
    ))
    latent_intrinsics_repo: str = field(default_factory=lambda: os.getenv(
        "INKRAY_LATENT_INTRINSICS_REPO", str(MODELS_DIR / "latent-intrinsics"),
    ))
    latent_intrinsics_checkpoint: str = field(default_factory=lambda: os.getenv(
        "INKRAY_LATENT_INTRINSICS_CHECKPOINT", "",
    ))
    iid_in_the_wild_weights: str = field(default_factory=lambda: os.getenv(
        "INKRAY_IID_IN_THE_WILD_WEIGHTS", "v2",
    ))
    iid_in_the_wild_base_size: int = int(os.getenv("INKRAY_IID_IN_THE_WILD_BASE_SIZE", "384"))
    offload_inactive_models: bool = os.getenv("INKRAY_OFFLOAD_INACTIVE_MODELS", "true").lower() in (
        "1",
        "true",
        "yes",
    )
    cache_dir: Path = Path(
        os.getenv(
            "INKRAY_CACHE_DIR",
            str(Path(__file__).resolve().parents[1] / ".cache" / "geometry"),
        )
    )
    appearance_cache_dir: Path = Path(
        os.getenv(
            "INKRAY_APPEARANCE_CACHE_DIR",
            str(Path(__file__).resolve().parents[1] / ".cache" / "appearance"),
        )
    )
    video_cache_dir: Path = Path(
        os.getenv(
            "INKRAY_VIDEO_CACHE_DIR",
            str(Path(__file__).resolve().parents[1] / ".cache" / "videos"),
        )
    )
    reconstruction_cache_dir: Path = Path(
        os.getenv(
            "INKRAY_RECONSTRUCTION_CACHE_DIR",
            str(Path(__file__).resolve().parents[1] / ".cache" / "reconstructions"),
        )
    )
    vggt_model_id: str = os.getenv("INKRAY_VGGT_MODEL_ID", "facebook/VGGT-1B-Commercial")
    vggt_nc_model_id: str = os.getenv("INKRAY_VGGT_NC_MODEL_ID", "facebook/VGGT-1B")
    vggt_repo_dir: Path = Path(os.getenv("INKRAY_VGGT_REPO", str(MODELS_DIR / "vggt")))
    vggt_max_keyframes: int = int(os.getenv("INKRAY_VGGT_MAX_KEYFRAMES", "0"))
    vggt_submap_size: int = int(os.getenv("INKRAY_VGGT_SUBMAP_SIZE", "10"))
    vggt_submap_overlap: int = int(os.getenv("INKRAY_VGGT_SUBMAP_OVERLAP", "3"))
    vggt_process_size: int = int(os.getenv("INKRAY_VGGT_PROCESS_SIZE", "518"))
    tapnext_checkpoint: str = os.getenv("INKRAY_TAPNEXT_CHECKPOINT", "")
    tapnext_repo_id: str = os.getenv("INKRAY_TAPNEXT_REPO_ID", "google/tapnet")
    tapnext_filename: str = os.getenv("INKRAY_TAPNEXT_FILENAME", "tapnextpp_512.ckpt")
    tapnext_process_size: int = int(os.getenv("INKRAY_TAPNEXT_PROCESS_SIZE", "512"))
    colmap_camera_model: str = os.getenv("INKRAY_COLMAP_CAMERA_MODEL", "SIMPLE_PINHOLE")
    colmap_matcher: str = os.getenv("INKRAY_COLMAP_MATCHER", "auto")
    colmap_mapper: str = os.getenv("INKRAY_COLMAP_MAPPER", "auto")
    colmap_vocab_tree_path: str = os.getenv("INKRAY_COLMAP_VOCAB_TREE_PATH", "")
    colmap_process_size: int = int(os.getenv("INKRAY_COLMAP_PROCESS_SIZE", "960"))
    colmap_max_keyframes: int = int(os.getenv("INKRAY_COLMAP_MAX_KEYFRAMES", "0"))
    colmap_min_track_length: int = int(os.getenv("INKRAY_COLMAP_MIN_TRACK_LENGTH", "3"))
    colmap_max_reproj_error_px: float = float(os.getenv("INKRAY_COLMAP_MAX_REPROJ_ERROR_PX", "2.0"))
    colmap_sparse_splat_radius: int = int(os.getenv("INKRAY_COLMAP_SPARSE_SPLAT_RADIUS", "2"))
    vipe_command: str = os.getenv("INKRAY_VIPE_COMMAND", "")
    vipe_pipeline: str = os.getenv("INKRAY_VIPE_PIPELINE", "pose_only_long")
    vipe_max_keyframes: int = int(os.getenv("INKRAY_VIPE_MAX_KEYFRAMES", "0"))
    vipe_timeout_sec: int = int(os.getenv("INKRAY_VIPE_TIMEOUT_SEC", "600"))
    video_max_upload_bytes: int = int(
        os.getenv("INKRAY_VIDEO_MAX_UPLOAD_BYTES", "0")
    )
    video_max_duration_sec: float = float(
        os.getenv("INKRAY_VIDEO_MAX_DURATION_SEC", "0")
    )
    video_max_frames: int = int(os.getenv("INKRAY_VIDEO_MAX_FRAMES", "0"))
    video_max_dimension: int = int(os.getenv("INKRAY_VIDEO_MAX_DIMENSION", "1920"))
    cors_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv(
            "INKRAY_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    )
