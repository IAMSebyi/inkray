from contextlib import asynccontextmanager
import threading
from typing import AsyncIterator
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import numpy as np

from .api.appearance import router as appearance_router
from .api.geometry import router as geometry_router
from .api.reconstructions import router as reconstructions_router
from .api.videos import router as videos_router
from .appearance.result import AppearanceResult
from .cache.appearance_cache import AppearanceCache, AppearanceInferenceParams
from .cache.geometry_cache import GeometryCache, InferenceParams
from .config import Settings
from .geometry.result import GeometryResult
from .inference.base import InferenceModel, ModelUnavailableError
from .inference.memory import prepare_model_for_inference
from .reconstruction.base import VideoReconstructor
from .reconstruction.cache import ReconstructionCache
from .reconstruction.meshing import is_open3d_available
from .reconstruction.point_tracker import OpticalFlowLKTracker, TapNextPPTracker
from .video.decoder import PyAVVideoDecoder
from .video.jobs import ReconstructionJobRunner
from .video.keyframe_selector import AdaptiveKeyframeSelector
from .video.storage import VideoStore


def create_app(
    settings: Settings | None = None,
    inference_model: InferenceModel[np.ndarray, GeometryResult] | None = None,
    appearance_model: InferenceModel[np.ndarray, AppearanceResult] | None = None,
    video_reconstructor: VideoReconstructor | None = None,
) -> FastAPI:
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        from .inference.depth_pro import DepthProInference
        from .inference.iid_in_the_wild import IidInTheWildInference
        from .inference.latent_intrinsics import LatentIntrinsicsInference
        from .inference.marigold import MarigoldInference, MarigoldNormalsInference
        from .inference.marigold_v2 import (
            MarigoldV2Inference,
            MarigoldV2NormalsInference,
            MarigoldV2Runner,
        )
        from .inference.vggt import VGGTReconstructor
        from .reconstruction.colmap import ColmapReconstructor
        from .reconstruction.vipe import VipeReconstructor

        fastapi_app.state.settings = cfg
        fastapi_app.state.geometry_cache = GeometryCache(cfg.cache_dir)
        fastapi_app.state.appearance_cache = AppearanceCache(cfg.appearance_cache_dir)
        fastapi_app.state.reconstruction_cache = ReconstructionCache(cfg.reconstruction_cache_dir)
        video_decoder = PyAVVideoDecoder()
        video_store = VideoStore(
            cfg.video_cache_dir,
            decoder=video_decoder,
            max_upload_bytes=cfg.video_max_upload_bytes,
            max_duration_sec=cfg.video_max_duration_sec,
            max_frames=cfg.video_max_frames,
            max_dimension=cfg.video_max_dimension,
        )
        fastapi_app.state.video_store = video_store
        fastapi_app.state.keyframe_selector = AdaptiveKeyframeSelector()
        fastapi_app.state.inference_lock = threading.Lock()
        fastapi_app.state.last_loaded_geometry = None

        moge = inference_model
        moge_unavailable = None
        if moge is None:
            from .inference.moge import MoGeInference

            moge = MoGeInference(
                model_id=cfg.model_id,
                device=cfg.device,
                resolution_level=cfg.resolution_level,
                refine_steps=cfg.refine_steps,
                use_fp16=cfg.use_fp16,
                lazy_load=True,
            )
            moge_unavailable = moge.unavailable_reason()

        marigold = appearance_model
        if marigold is None:
            marigold = MarigoldInference(
                model_id=cfg.appearance_model_id,
                device=cfg.device,
                use_fp16=cfg.appearance_use_fp16,
                denoising_steps=cfg.appearance_denoising_steps,
                processing_resolution=cfg.appearance_processing_resolution,
                ensemble_size=cfg.appearance_ensemble_size,
                seed=cfg.appearance_seed,
                lazy_load=True,
            )

        depth_pro = DepthProInference(device=cfg.device)
        marigold_normals = MarigoldNormalsInference(
            model_id=cfg.normal_model_id,
            device=cfg.device,
            use_fp16=cfg.normal_use_fp16,
            denoising_steps=cfg.normal_denoising_steps,
            processing_resolution=cfg.normal_processing_resolution,
            ensemble_size=cfg.normal_ensemble_size,
            seed=cfg.normal_seed,
            lazy_load=True,
        )
        marigold_v2 = MarigoldV2Runner(cfg.marigold_v2_repo, cfg.marigold_v2_python, cfg.device)
        albedo = MarigoldV2Inference(marigold_v2)
        marigold_v2_normals = MarigoldV2NormalsInference(marigold_v2)
        latent = LatentIntrinsicsInference(
            cfg.latent_intrinsics_repo, cfg.latent_intrinsics_checkpoint, cfg.device,
        )
        iid_in_the_wild = IidInTheWildInference(
            weights=cfg.iid_in_the_wild_weights,
            base_size=cfg.iid_in_the_wild_base_size,
            device=cfg.device,
        )
        vggt = video_reconstructor or VGGTReconstructor(
            backend_name="vggt",
            model_id=cfg.vggt_model_id,
            repo_dir=cfg.vggt_repo_dir,
            device=cfg.device,
            process_size=cfg.vggt_process_size,
            max_keyframes=cfg.vggt_max_keyframes,
            submap_size=cfg.vggt_submap_size,
            submap_overlap=cfg.vggt_submap_overlap,
            lazy_load=True,
        )
        _, vggt_unavailable = vggt.is_available()
        vggt_nc = VGGTReconstructor(
            backend_name="vggt-nc",
            model_id=cfg.vggt_nc_model_id,
            repo_dir=cfg.vggt_repo_dir,
            device=cfg.device,
            process_size=cfg.vggt_process_size,
            max_keyframes=cfg.vggt_max_keyframes,
            submap_size=cfg.vggt_submap_size,
            submap_overlap=cfg.vggt_submap_overlap,
            lazy_load=True,
        )
        _, vggt_nc_unavailable = vggt_nc.is_available()
        tapnext_tracker = TapNextPPTracker(
            checkpoint_path=cfg.tapnext_checkpoint,
            repo_id=cfg.tapnext_repo_id,
            filename=cfg.tapnext_filename,
            process_size=cfg.tapnext_process_size,
            device=cfg.device,
            lazy_load=True,
        )
        lk_tracker = OpticalFlowLKTracker()
        fastapi_app.state.point_trackers = {
            "tapnextpp": tapnext_tracker,
            "lk": lk_tracker,
        }
        fastapi_app.state.normal_models = {
            "marigold-normals": marigold_normals,
            "marigold-v2": marigold_v2_normals,
        }
        def _resolve_geo(prefer_name: str | None = None):
            geo_name = prefer_name if prefer_name and prefer_name in fastapi_app.state.geometry_models and not fastapi_app.state.unavailable_models.get(prefer_name) else getattr(fastapi_app.state, "default_geometry_model", "moge-3")
            selected = fastapi_app.state.geometry_models.get(geo_name)
            if selected is None:
                raise ModelUnavailableError(f"Default geometry model {geo_name!r} is unavailable.")
            geo_reason = fastapi_app.state.unavailable_models.get(geo_name)
            if geo_reason:
                raise ModelUnavailableError(
                    f"Depth alignment needs geometry model {geo_name}: {geo_reason}"
                )
            return selected

        def _prepare_geo_model(model: object) -> None:
            prepare_model_for_inference(
                model,
                fastapi_app.state.models,
                cfg.offload_inactive_models,
            )

        colmap_reconstructor = ColmapReconstructor(
            camera_model=cfg.colmap_camera_model,
            matcher_mode=cfg.colmap_matcher,  # type: ignore[arg-type]
            mapper_mode=cfg.colmap_mapper,  # type: ignore[arg-type]
            vocab_tree_path=cfg.colmap_vocab_tree_path,
            process_size=cfg.colmap_process_size,
            max_keyframes=cfg.colmap_max_keyframes,
            min_track_length=cfg.colmap_min_track_length,
            max_reproj_error_px=cfg.colmap_max_reproj_error_px,
            sparse_splat_radius=cfg.colmap_sparse_splat_radius,
            get_geometry_model=lambda: _resolve_geo(),
            prepare_geometry_model=_prepare_geo_model,
        )
        _, colmap_unavailable = colmap_reconstructor.is_available()
        vipe_reconstructor = VipeReconstructor(
            command_override=cfg.vipe_command,
            pipeline=cfg.vipe_pipeline,
            max_keyframes=cfg.vipe_max_keyframes,
            timeout_sec=cfg.vipe_timeout_sec,
            process_size=cfg.colmap_process_size,
            sparse_splat_radius=cfg.colmap_sparse_splat_radius,
            get_geometry_model=lambda: _resolve_geo("moge-3"),
            prepare_geometry_model=_prepare_geo_model,
        )
        _, vipe_unavailable = vipe_reconstructor.is_available()
        fastapi_app.state.video_reconstructors = {
            "vggt": vggt,
            "vggt-nc": vggt_nc,
            "colmap": colmap_reconstructor,
            "vipe": vipe_reconstructor,
        }
        fastapi_app.state.default_geometry_model = "depth-pro" if moge_unavailable else "moge-3"
        fastapi_app.state.default_normal_model = "marigold-normals"
        fastapi_app.state.unavailable_models = {
            name: reason
            for name, reason in (
                ("moge-3", moge_unavailable),
                ("marigold-v2", marigold_v2.unavailable_reason()),
                ("latent-intrinsics", latent.unavailable_reason()),
                ("iid-in-the-wild", iid_in_the_wild.unavailable_reason()),
                ("vggt", vggt_unavailable),
                ("vggt-nc", vggt_nc_unavailable),
                ("colmap", colmap_unavailable),
                ("vipe", vipe_unavailable),
                ("tapnextpp", tapnext_tracker.unavailable_reason()),
            )
            if reason
        }
        fastapi_app.state.geometry_models = {
            "moge-3": (
                moge,
                InferenceParams(
                    model_id=cfg.model_id,
                    resolution_level=cfg.resolution_level,
                    refine_steps=cfg.refine_steps,
                    use_fp16=cfg.use_fp16,
                    max_image_size=cfg.max_image_size,
                ),
            ),
            "depth-pro": (
                depth_pro,
                InferenceParams(
                    model_id=depth_pro.model_id,
                    use_fp16=depth_pro.use_fp16,
                    max_image_size=cfg.max_image_size,
                ),
            ),
        }
        fastapi_app.state.appearance_models = {
            "marigold-iid": (
                marigold,
                AppearanceInferenceParams(
                    model_id=cfg.appearance_model_id,
                    denoising_steps=cfg.appearance_denoising_steps,
                    processing_resolution=cfg.appearance_processing_resolution,
                    ensemble_size=cfg.appearance_ensemble_size,
                    seed=cfg.appearance_seed,
                    use_fp16=cfg.appearance_use_fp16,
                    max_image_size=cfg.appearance_max_image_size,
                ),
            ),
            "marigold-v2": (
                albedo,
                AppearanceInferenceParams(
                    model_id=albedo.model_id,
                    denoising_steps=1,
                    seed=albedo.seed,
                    max_image_size=cfg.appearance_max_image_size,
                ),
            ),
            "latent-intrinsics": (
                latent,
                AppearanceInferenceParams(
                    model_id=latent.model_id,
                    processing_resolution=latent.patch_size,
                    max_image_size=cfg.appearance_max_image_size,
                    cache_variant=latent.cache_variant(),
                ),
            ),
            "iid-in-the-wild": (
                iid_in_the_wild,
                AppearanceInferenceParams(
                    model_id=iid_in_the_wild.model_id,
                    processing_resolution=iid_in_the_wild.base_size,
                    max_image_size=cfg.appearance_max_image_size,
                    cache_variant=iid_in_the_wild.weights,
                ),
            ),
        }
        fastapi_app.state.models = tuple(
            dict.fromkeys([
                *(model for model, _ in fastapi_app.state.geometry_models.values()),
                *(model for model, _ in fastapi_app.state.appearance_models.values()),
                *fastapi_app.state.normal_models.values(),
                *fastapi_app.state.video_reconstructors.values(),
                tapnext_tracker,
            ])
        )
        job_runner = ReconstructionJobRunner(
            video_store=video_store,
            recon_cache=fastapi_app.state.reconstruction_cache,
            decoder=video_decoder,
            selector=fastapi_app.state.keyframe_selector,
            reconstructors=fastapi_app.state.video_reconstructors,
            inference_lock=fastapi_app.state.inference_lock,
            get_models=lambda: fastapi_app.state.models,
            offload_inactive=cfg.offload_inactive_models,
            process_size=cfg.vggt_process_size,
            get_geometry_models=lambda: fastapi_app.state.geometry_models,
            get_normal_models=lambda: fastapi_app.state.normal_models,
            get_default_geometry_model=lambda: fastapi_app.state.default_geometry_model,
            get_default_normal_model=lambda: fastapi_app.state.default_normal_model,
        )
        fastapi_app.state.reconstruction_jobs = job_runner
        fastapi_app.state.open3d_available = is_open3d_available()

        try:
            yield
        finally:
            job_runner.shutdown()

    fastapi_app = FastAPI(title="Inkray Backend", lifespan=lifespan)
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Array-Shape", "X-Array-Dtype", "X-Frame-Width", "X-Frame-Height"],
    )
    fastapi_app.include_router(geometry_router)
    fastapi_app.include_router(appearance_router)
    fastapi_app.include_router(videos_router)
    fastapi_app.include_router(reconstructions_router)

    @fastapi_app.get("/api/models")
    def get_models() -> dict[str, object]:
        return {
            "default_geometry": fastapi_app.state.default_geometry_model,
            "default_normal": fastapi_app.state.default_normal_model,
            "unavailable": fastapi_app.state.unavailable_models,
            "video_backends": list(fastapi_app.state.video_reconstructors.keys()),
            "point_trackers": list(fastapi_app.state.point_trackers.keys()),
            "open3d_available": bool(getattr(fastapi_app.state, "open3d_available", False)),
        }

    return fastapi_app


app = create_app()
