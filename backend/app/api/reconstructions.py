from dataclasses import replace
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.cache.geometry_cache import GeometryCache
from app.cache.storage import is_valid_cache_id
from app.config import Settings
from app.inference.base import ModelUnavailableError
from app.inference.memory import is_cuda_oom
from app.reconstruction.alignment import DepthAlignmentError
from app.reconstruction.cache import (
    ReconstructionCache,
    VALID_FUSION_CLOUD_KINDS,
    VALID_KEYFRAME_MAP_KINDS,
    VALID_MESH_ARRAY_KINDS,
    VALID_POINTCLOUD_KINDS,
)
from app.reconstruction.depth_fusion import DepthFusionConfig
from app.reconstruction.dynamic_occlusion import DynamicOcclusionConfig
from app.reconstruction.meshing import (
    MeshEngine,
    MeshMethod,
    MeshingConfig,
    mesh_to_ply_bytes,
)
from app.reconstruction.models import ReconstructionError
from app.reconstruction.service import (
    align_still_frame_geometry,
    build_reconstruction_mesh,
    project_reconstruction_frame_geometry,
    run_surface_tracking,
)
from app.reconstruction.surface_tracking import SurfaceTrackMode
from app.video.jobs import ReconstructionJobRunner
from app.video.models import VideoDecodeError, VideoValidationError
from app.video.storage import VideoStore

router = APIRouter(prefix="/api/reconstructions", tags=["reconstructions"])


class ProjectFrameGeometryRequest(BaseModel):
    fusion_id: str | None = None
    mesh_id: str | None = None
    max_width: int = Field(default=1024, ge=64, le=1920)


class AlignFrameGeometryRequest(BaseModel):
    model: str | None = None
    refine_normals: bool = False
    normal_model: str | None = None
    smooth_iterations: int = Field(default=0, ge=0, le=10)
    fusion_id: str | None = None


class FuseDepthRequest(BaseModel):
    geometry_model: str | None = None
    refine_normals: bool = False
    normal_model: str | None = None
    smooth_iterations: int = Field(default=0, ge=0, le=10)
    keyframes_only: bool = True
    frame_stride: int = Field(default=1, ge=1, le=30)
    source_views: int = Field(default=8, ge=2, le=16)
    min_valid_views: int = Field(default=1, ge=1, le=16)
    max_reproj_error_px: float = Field(default=3.5, gt=0.0, le=20.0)
    max_3d_dist_ratio: float = Field(default=0.12, gt=0.001, le=1.0)


class BuildMeshRequest(BaseModel):
    method: MeshMethod = "poisson"
    engine: MeshEngine = "auto"
    fusion_id: str | None = None
    target_grid_dim: int = Field(default=144, ge=24, le=256)
    voxel_size: float = Field(default=0.0, ge=0.0, le=10.0)
    sdf_trunc_voxels: float = Field(default=3.0, ge=1.0, le=10.0)
    poisson_depth: int = Field(default=8, ge=4, le=11)
    density_trim_quantile: float = Field(default=0.03, ge=0.0, le=0.45)
    k_neighbors: int = Field(default=8, ge=3, le=32)


class TrackSurfaceRequest(BaseModel):
    anchor_frame_index: int = Field(..., ge=0)
    mode: SurfaceTrackMode = "static_stabilize"
    tracker_backend: str = "auto"
    queries_norm: list[list[float]] | None = None
    world_points: list[list[float]] | None = None
    world_position: list[float] | None = None
    axis_u: list[float] | None = None
    axis_v: list[float] | None = None
    offset_u: float = 0.0
    offset_v: float = 0.0
    width_world: float = Field(default=0.5, gt=0.0)
    height_world: float = Field(default=0.5, gt=0.0)
    rotation_rad: float = 0.0
    fusion_id: str | None = None
    occlusion_id: str | None = None


class DynamicOcclusionRequest(BaseModel):
    geometry_model: str | None = None
    max_width: int = Field(default=384, ge=128, le=768)
    frame_stride: int = Field(default=1, ge=1, le=12)
    smooth_iterations: int = Field(default=1, ge=0, le=5)
    fusion_id: str | None = None
    exclusion_boxes_norm: list[list[float]] = Field(default_factory=list)


def _binary_array_response(raw_bytes: bytes, shape: tuple[int, ...], dtype: str) -> Response:
    return Response(
        content=raw_bytes,
        media_type="application/octet-stream",
        headers={
            "X-Array-Shape": ",".join(str(dim) for dim in shape),
            "X-Array-Dtype": dtype,
            "Cache-Control": "public, max-age=31536000, immutable",
        },
    )


@router.get("/jobs/{job_id}")
def get_reconstruction_job(request: Request, job_id: str) -> dict[str, object]:
    if not is_valid_cache_id(job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID.")
    runner: ReconstructionJobRunner = request.app.state.reconstruction_jobs
    job = runner.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Reconstruction job not found.")
    return job


@router.get("/{reconstruction_id}")
def get_reconstruction_metadata(
    request: Request,
    reconstruction_id: str,
) -> dict[str, object]:
    if not is_valid_cache_id(reconstruction_id):
        raise HTTPException(status_code=400, detail="Invalid reconstruction ID.")
    cache: ReconstructionCache = request.app.state.reconstruction_cache
    metadata = cache.get_metadata(reconstruction_id)
    if metadata is None:
        raise HTTPException(status_code=404, detail="Reconstruction record not found.")
    return {**metadata.to_dict(), "cached": True}


@router.get("/{reconstruction_id}/pointcloud/maps/{kind}")
def get_reconstruction_pointcloud_map(
    request: Request,
    reconstruction_id: str,
    kind: str,
) -> Response:
    if not is_valid_cache_id(reconstruction_id):
        raise HTTPException(status_code=400, detail="Invalid reconstruction ID.")
    if kind not in VALID_POINTCLOUD_KINDS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported point cloud array {kind!r}. "
                f"Expected one of: {', '.join(VALID_POINTCLOUD_KINDS)}."
            ),
        )
    cache: ReconstructionCache = request.app.state.reconstruction_cache
    payload = cache.load_pointcloud_array(reconstruction_id, kind)  # type: ignore[arg-type]
    if payload is None:
        raise HTTPException(status_code=404, detail="Reconstruction point cloud not found.")
    return _binary_array_response(*payload)


@router.get("/{reconstruction_id}/frames/{frame_index}/maps/{kind}")
def get_reconstruction_frame_map(
    request: Request,
    reconstruction_id: str,
    frame_index: int,
    kind: str,
) -> Response:
    if not is_valid_cache_id(reconstruction_id):
        raise HTTPException(status_code=400, detail="Invalid reconstruction ID.")
    if kind not in VALID_KEYFRAME_MAP_KINDS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported map kind {kind!r}. "
                f"Expected one of: {', '.join(VALID_KEYFRAME_MAP_KINDS)}."
            ),
        )
    cache: ReconstructionCache = request.app.state.reconstruction_cache
    payload = cache.load_keyframe_map_array(
        reconstruction_id,
        frame_index,
        kind,  # type: ignore[arg-type]
    )
    if payload is None:
        raise HTTPException(status_code=404, detail="Keyframe map not found.")
    return _binary_array_response(*payload)


@router.post("/{reconstruction_id}/frames/{frame_index}/project-geometry")
async def project_frame_geometry(
    request: Request,
    reconstruction_id: str,
    frame_index: int,
    body: ProjectFrameGeometryRequest | None = None,
) -> dict[str, object]:
    if not is_valid_cache_id(reconstruction_id):
        raise HTTPException(status_code=400, detail="Invalid reconstruction ID.")
    req = body or ProjectFrameGeometryRequest()
    if req.fusion_id is not None and not is_valid_cache_id(req.fusion_id):
        raise HTTPException(status_code=400, detail="Invalid fusion ID.")
    if req.mesh_id is not None and not is_valid_cache_id(req.mesh_id):
        raise HTTPException(status_code=400, detail="Invalid mesh ID.")

    recon_cache: ReconstructionCache = request.app.state.reconstruction_cache
    geometry_cache: GeometryCache = request.app.state.geometry_cache
    video_store: VideoStore = request.app.state.video_store
    try:
        meta_dict, was_cached = await run_in_threadpool(
            project_reconstruction_frame_geometry,
            recon_cache=recon_cache,
            geometry_cache=geometry_cache,
            video_store=video_store,
            reconstruction_id=reconstruction_id,
            frame_index=frame_index,
            fusion_id=req.fusion_id,
            mesh_id=req.mesh_id,
            max_width=req.max_width,
        )
    except (ReconstructionError, ValueError) as exc:
        status = 404 if "not found" in str(exc).lower() else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc

    return {**meta_dict, "cached": was_cached}


@router.post("/{reconstruction_id}/frames/{frame_index}/align-geometry")
async def align_frame_geometry(
    request: Request,
    reconstruction_id: str,
    frame_index: int,
    body: AlignFrameGeometryRequest | None = None,
) -> dict[str, object]:
    if not is_valid_cache_id(reconstruction_id):
        raise HTTPException(status_code=400, detail="Invalid reconstruction ID.")
    req = body or AlignFrameGeometryRequest()
    if req.fusion_id is not None and not is_valid_cache_id(req.fusion_id):
        raise HTTPException(status_code=400, detail="Invalid fusion ID.")

    model_name = req.model or request.app.state.default_geometry_model
    selection = request.app.state.geometry_models.get(model_name)
    if selection is None:
        raise HTTPException(status_code=400, detail=f"Unknown geometry model {model_name!r}.")
    geometry_model, base_params = selection

    normal_model_inst = None
    if req.refine_normals:
        normal_name = req.normal_model or request.app.state.default_normal_model
        normal_model_inst = request.app.state.normal_models.get(normal_name)
        if normal_model_inst is None:
            raise HTTPException(status_code=400, detail=f"Unknown normal model {normal_name!r}.")
        base_params = replace(base_params, normal_model_id=normal_model_inst.model_id)

    settings: Settings = request.app.state.settings
    try:
        meta_dict, metrics, was_cached = await run_in_threadpool(
            align_still_frame_geometry,
            recon_cache=request.app.state.reconstruction_cache,
            geometry_cache=request.app.state.geometry_cache,
            video_store=request.app.state.video_store,
            inference_lock=request.app.state.inference_lock,
            get_models=lambda: request.app.state.models,
            offload_inactive=settings.offload_inactive_models,
            reconstruction_id=reconstruction_id,
            frame_index=frame_index,
            model_name=model_name,
            geometry_model=geometry_model,
            params=base_params,
            normal_model=normal_model_inst,
            smooth_iterations=req.smooth_iterations,
            fusion_id=req.fusion_id,
        )
    except (ReconstructionError, DepthAlignmentError, VideoValidationError, VideoDecodeError) as exc:
        status = 404 if "not found" in str(exc).lower() else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        if is_cuda_oom(exc):
            raise HTTPException(
                status_code=503,
                detail="GPU out of memory during aligned frame geometry inference.",
            ) from exc
        raise

    return {**meta_dict, "cached": was_cached, "alignment": metrics.to_dict()}


@router.post("/{reconstruction_id}/fuse-depth", status_code=202)
def fuse_reconstruction_depth(
    request: Request,
    reconstruction_id: str,
    body: FuseDepthRequest | None = None,
) -> dict[str, object]:
    if not is_valid_cache_id(reconstruction_id):
        raise HTTPException(status_code=400, detail="Invalid reconstruction ID.")
    req = body or FuseDepthRequest()
    if req.min_valid_views > req.source_views:
        raise HTTPException(
            status_code=400,
            detail="min_valid_views cannot exceed source_views.",
        )

    runner: ReconstructionJobRunner = request.app.state.reconstruction_jobs
    config = DepthFusionConfig(
        geometry_model=req.geometry_model or request.app.state.default_geometry_model,
        refine_normals=req.refine_normals,
        normal_model=req.normal_model,
        smooth_iterations=req.smooth_iterations,
        keyframes_only=req.keyframes_only,
        frame_stride=req.frame_stride,
        source_views=req.source_views,
        min_valid_views=req.min_valid_views,
        max_reproj_error_px=req.max_reproj_error_px,
        max_3d_dist_ratio=req.max_3d_dist_ratio,
    )
    try:
        return runner.submit_fusion_job(reconstruction_id, config)
    except VideoValidationError as exc:
        status = 404 if "not found" in str(exc).lower() else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/{reconstruction_id}/fusions/{fusion_id}")
def get_fusion_metadata(
    request: Request,
    reconstruction_id: str,
    fusion_id: str,
) -> dict[str, object]:
    if not is_valid_cache_id(reconstruction_id) or not is_valid_cache_id(fusion_id):
        raise HTTPException(status_code=400, detail="Invalid cache identifier.")
    cache: ReconstructionCache = request.app.state.reconstruction_cache
    meta = cache.get_fusion_metadata(reconstruction_id, fusion_id)
    if meta is None:
        raise HTTPException(status_code=404, detail="Depth fusion record not found.")
    return {**meta, "cached": True}


@router.get("/{reconstruction_id}/fusions/{fusion_id}/pointcloud/maps/{kind}")
def get_fusion_pointcloud_map(
    request: Request,
    reconstruction_id: str,
    fusion_id: str,
    kind: str,
) -> Response:
    if not is_valid_cache_id(reconstruction_id) or not is_valid_cache_id(fusion_id):
        raise HTTPException(status_code=400, detail="Invalid cache identifier.")
    if kind not in VALID_FUSION_CLOUD_KINDS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported fusion cloud kind {kind!r}.",
        )
    cache: ReconstructionCache = request.app.state.reconstruction_cache
    payload = cache.load_fusion_cloud_array(reconstruction_id, fusion_id, kind)  # type: ignore[arg-type]
    if payload is None:
        raise HTTPException(status_code=404, detail="Fusion point cloud not found.")
    return _binary_array_response(*payload)


@router.get("/{reconstruction_id}/fusions/{fusion_id}/frames/{frame_index}/maps/{kind}")
def get_fusion_frame_map(
    request: Request,
    reconstruction_id: str,
    fusion_id: str,
    frame_index: int,
    kind: str,
) -> Response:
    if not is_valid_cache_id(reconstruction_id) or not is_valid_cache_id(fusion_id):
        raise HTTPException(status_code=400, detail="Invalid cache identifier.")
    if kind not in VALID_KEYFRAME_MAP_KINDS:
        raise HTTPException(status_code=400, detail=f"Unsupported map kind {kind!r}.")
    cache: ReconstructionCache = request.app.state.reconstruction_cache
    payload = cache.load_fusion_frame_map_array(
        reconstruction_id,
        fusion_id,
        frame_index,
        kind,  # type: ignore[arg-type]
    )
    if payload is None:
        raise HTTPException(status_code=404, detail="Fusion frame map not found.")
    return _binary_array_response(*payload)


@router.post("/{reconstruction_id}/mesh")
async def build_mesh_for_reconstruction(
    request: Request,
    reconstruction_id: str,
    body: BuildMeshRequest | None = None,
) -> dict[str, object]:
    if not is_valid_cache_id(reconstruction_id):
        raise HTTPException(status_code=400, detail="Invalid reconstruction ID.")
    req = body or BuildMeshRequest()
    if req.fusion_id is not None and not is_valid_cache_id(req.fusion_id):
        raise HTTPException(status_code=400, detail="Invalid fusion ID.")

    config = MeshingConfig(
        method=req.method,
        engine=req.engine,
        target_grid_dim=req.target_grid_dim,
        voxel_size=req.voxel_size,
        sdf_trunc_voxels=req.sdf_trunc_voxels,
        poisson_depth=req.poisson_depth,
        density_trim_quantile=req.density_trim_quantile,
        k_neighbors=req.k_neighbors,
    )
    try:
        meta_dict, _was_cached = await run_in_threadpool(
            build_reconstruction_mesh,
            recon_cache=request.app.state.reconstruction_cache,
            video_store=request.app.state.video_store,
            reconstruction_id=reconstruction_id,
            config=config,
            fusion_id=req.fusion_id,
        )
    except (ReconstructionError, ValueError) as exc:
        status = 404 if "not found" in str(exc).lower() else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Requested meshing engine is unavailable: {exc}",
        ) from exc

    return meta_dict


@router.get("/{reconstruction_id}/meshes/{mesh_id}")
def get_mesh_metadata(
    request: Request,
    reconstruction_id: str,
    mesh_id: str,
) -> dict[str, object]:
    if not is_valid_cache_id(reconstruction_id) or not is_valid_cache_id(mesh_id):
        raise HTTPException(status_code=400, detail="Invalid cache identifier.")
    cache: ReconstructionCache = request.app.state.reconstruction_cache
    meta = cache.get_mesh_metadata(reconstruction_id, mesh_id)
    if meta is None:
        raise HTTPException(status_code=404, detail="Mesh record not found.")
    return {**meta, "cached": True}


@router.get("/{reconstruction_id}/meshes/{mesh_id}/maps/{kind}")
def get_mesh_map(
    request: Request,
    reconstruction_id: str,
    mesh_id: str,
    kind: str,
) -> Response:
    if not is_valid_cache_id(reconstruction_id) or not is_valid_cache_id(mesh_id):
        raise HTTPException(status_code=400, detail="Invalid cache identifier.")
    if kind not in VALID_MESH_ARRAY_KINDS:
        raise HTTPException(status_code=400, detail=f"Unsupported mesh array {kind!r}.")
    cache: ReconstructionCache = request.app.state.reconstruction_cache
    payload = cache.load_mesh_array(reconstruction_id, mesh_id, kind)  # type: ignore[arg-type]
    if payload is None:
        raise HTTPException(status_code=404, detail="Mesh array not found.")
    return _binary_array_response(*payload)


@router.get("/{reconstruction_id}/meshes/{mesh_id}/export.ply")
def export_mesh_ply(
    request: Request,
    reconstruction_id: str,
    mesh_id: str,
) -> Response:
    if not is_valid_cache_id(reconstruction_id) or not is_valid_cache_id(mesh_id):
        raise HTTPException(status_code=400, detail="Invalid cache identifier.")
    cache: ReconstructionCache = request.app.state.reconstruction_cache
    mesh = cache.load_mesh(reconstruction_id, mesh_id)
    if mesh is None:
        raise HTTPException(status_code=404, detail="Mesh record not found.")
    ply_bytes = mesh_to_ply_bytes(mesh)
    return Response(
        content=ply_bytes,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="inkray-{mesh.method}-{mesh_id[:8]}.ply"',
        },
    )


@router.post("/{reconstruction_id}/track-surface")
async def track_surface_across_video(
    request: Request,
    reconstruction_id: str,
    body: TrackSurfaceRequest,
) -> dict[str, object]:
    if not is_valid_cache_id(reconstruction_id):
        raise HTTPException(status_code=400, detail="Invalid reconstruction ID.")
    if body.fusion_id is not None and not is_valid_cache_id(body.fusion_id):
        raise HTTPException(status_code=400, detail="Invalid fusion ID.")
    if body.occlusion_id is not None and not is_valid_cache_id(body.occlusion_id):
        raise HTTPException(status_code=400, detail="Invalid occlusion ID.")

    settings: Settings = request.app.state.settings
    trackers = getattr(request.app.state, "point_trackers", {})
    tapnext = trackers.get("tapnextpp")
    lk = trackers.get("lk")
    if lk is None:
        from app.reconstruction.point_tracker import OpticalFlowLKTracker

        lk = OpticalFlowLKTracker()

    try:
        result, _cached = await run_in_threadpool(
            run_surface_tracking,
            recon_cache=request.app.state.reconstruction_cache,
            video_store=request.app.state.video_store,
            inference_lock=request.app.state.inference_lock,
            get_models=lambda: request.app.state.models,
            offload_inactive=settings.offload_inactive_models,
            tapnext_tracker=tapnext,
            lk_tracker=lk,
            reconstruction_id=reconstruction_id,
            anchor_frame_index=body.anchor_frame_index,
            mode=body.mode,
            tracker_backend=body.tracker_backend,
            queries_norm=body.queries_norm,
            world_points=body.world_points,
            world_position=body.world_position,
            axis_u=body.axis_u,
            axis_v=body.axis_v,
            offset_u=body.offset_u,
            offset_v=body.offset_v,
            width_world=body.width_world,
            height_world=body.height_world,
            rotation_rad=body.rotation_rad,
            fusion_id=body.fusion_id,
            occlusion_id=body.occlusion_id,
        )
    except (ReconstructionError, VideoValidationError, VideoDecodeError, ValueError) as exc:
        status = 404 if "not found" in str(exc).lower() else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        if is_cuda_oom(exc):
            raise HTTPException(
                status_code=503,
                detail="GPU out of memory during surface tracking.",
            ) from exc
        raise

    return result


@router.post("/{reconstruction_id}/dynamic-occlusion", status_code=202)
def compute_dynamic_occlusions(
    request: Request,
    reconstruction_id: str,
    body: DynamicOcclusionRequest | None = None,
) -> dict[str, object]:
    if not is_valid_cache_id(reconstruction_id):
        raise HTTPException(status_code=400, detail="Invalid reconstruction ID.")
    req = body or DynamicOcclusionRequest()
    if req.fusion_id is not None and not is_valid_cache_id(req.fusion_id):
        raise HTTPException(status_code=400, detail="Invalid fusion ID.")

    boxes: list[tuple[float, float, float, float]] = []
    for raw_box in req.exclusion_boxes_norm:
        if len(raw_box) != 4:
            raise HTTPException(status_code=400, detail="Each exclusion box must have 4 coordinates.")
        boxes.append((float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3])))

    runner: ReconstructionJobRunner = request.app.state.reconstruction_jobs
    config = DynamicOcclusionConfig(
        geometry_model=req.geometry_model or request.app.state.default_geometry_model,
        max_width=req.max_width,
        frame_stride=req.frame_stride,
        smooth_iterations=req.smooth_iterations,
        exclusion_boxes_norm=tuple(boxes),
    )
    try:
        return runner.submit_occlusion_job(
            reconstruction_id,
            config,
            fusion_id=req.fusion_id,
        )
    except VideoValidationError as exc:
        status = 404 if "not found" in str(exc).lower() else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/{reconstruction_id}/occlusions/{occlusion_id}")
def get_occlusion_metadata(
    request: Request,
    reconstruction_id: str,
    occlusion_id: str,
) -> dict[str, object]:
    if not is_valid_cache_id(reconstruction_id) or not is_valid_cache_id(occlusion_id):
        raise HTTPException(status_code=400, detail="Invalid cache identifier.")
    cache: ReconstructionCache = request.app.state.reconstruction_cache
    meta = cache.get_occlusion_metadata(reconstruction_id, occlusion_id)
    if meta is None:
        raise HTTPException(status_code=404, detail="Dynamic occlusion record not found.")
    return {**meta, "cached": True}


@router.get("/{reconstruction_id}/occlusions/{occlusion_id}/depths")
def get_occlusion_depths(
    request: Request,
    reconstruction_id: str,
    occlusion_id: str,
) -> Response:
    if not is_valid_cache_id(reconstruction_id) or not is_valid_cache_id(occlusion_id):
        raise HTTPException(status_code=400, detail="Invalid cache identifier.")
    cache: ReconstructionCache = request.app.state.reconstruction_cache
    payload = cache.load_occlusion_depths_u16(reconstruction_id, occlusion_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Dynamic occlusion depth buffer not found.")
    return _binary_array_response(*payload)
