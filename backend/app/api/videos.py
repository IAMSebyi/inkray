import hashlib
import os
from fastapi import APIRouter, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.cache.storage import is_valid_cache_id
from app.config import Settings
from app.inference.base import ModelUnavailableError
from app.reconstruction.models import PoseMode
from app.video.jobs import ReconstructionJobRunner
from app.video.keyframe_selector import AdaptiveKeyframeSelector
from app.video.models import (
    KeyframeSelectionConfig,
    VideoDecodeError,
    VideoValidationError,
)
from app.video.storage import VideoStore, normalize_video_extension

router = APIRouter(prefix="/api/videos", tags=["videos"])


class KeyframePreviewRequest(BaseModel):
    target_count: int = Field(default=8, ge=1)
    min_count: int = Field(default=2, ge=1)
    max_count: int = Field(default=16, ge=1)


class ReconstructVideoRequest(BaseModel):
    backend: str = "vggt"
    target_keyframes: int = Field(default=8, ge=1)
    keyframe_indices: list[int] | None = None
    refine_poses: bool = True
    pose_mode: PoseMode = "pnp_refined"


@router.post("/import")
async def import_video(
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, object]:
    settings: Settings = request.app.state.settings
    store: VideoStore = request.app.state.video_store
    filename = file.filename or "video.mp4"

    try:
        suffix, _ = normalize_video_extension(filename, file.content_type)
    except VideoValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    fd, staged_path = store.create_staging_file(suffix)
    hasher = hashlib.sha256()
    total_bytes = 0

    try:
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if settings.video_max_upload_bytes > 0 and total_bytes > settings.video_max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "Video exceeds maximum upload size of "
                            f"{settings.video_max_upload_bytes // (1024 * 1024)} MB."
                        ),
                    )
                hasher.update(chunk)
                out.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

        video_id = hasher.hexdigest()
        metadata = await run_in_threadpool(
            store.finalize_staged_file,
            staged_path,
            video_id,
            filename,
            file.content_type,
        )
    except HTTPException:
        staged_path.unlink(missing_ok=True)
        raise
    except (VideoValidationError, VideoDecodeError) as exc:
        staged_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        staged_path.unlink(missing_ok=True)
        raise

    return metadata.to_dict()


@router.get("/{video_id}")
def get_video_metadata(request: Request, video_id: str) -> dict[str, object]:
    if not is_valid_cache_id(video_id):
        raise HTTPException(status_code=400, detail="Invalid video ID.")
    store: VideoStore = request.app.state.video_store
    metadata = store.get_metadata(video_id)
    if metadata is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    return metadata.to_dict()


@router.get("/{video_id}/stream")
def stream_video(request: Request, video_id: str) -> FileResponse:
    if not is_valid_cache_id(video_id):
        raise HTTPException(status_code=400, detail="Invalid video ID.")
    store: VideoStore = request.app.state.video_store
    metadata = store.get_metadata(video_id)
    source_path = store.get_source_path(video_id)
    if metadata is None or source_path is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    return FileResponse(
        path=source_path,
        media_type=metadata.mime_type,
        filename=metadata.filename,
    )


@router.get("/{video_id}/frames/{frame_index}")
async def get_video_frame(
    request: Request,
    video_id: str,
    frame_index: int,
    max_width: int | None = Query(default=None, ge=32, le=1920),
) -> Response:
    if not is_valid_cache_id(video_id):
        raise HTTPException(status_code=400, detail="Invalid video ID.")
    store: VideoStore = request.app.state.video_store
    try:
        payload = await run_in_threadpool(
            store.get_frame_jpeg,
            video_id,
            frame_index,
            max_width,
        )
    except VideoValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except VideoDecodeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if payload is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    jpeg_bytes, w, h = payload
    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={
            "X-Frame-Width": str(w),
            "X-Frame-Height": str(h),
            "Cache-Control": "public, max-age=31536000, immutable",
        },
    )


@router.post("/{video_id}/keyframes/preview")
async def preview_keyframes(
    request: Request,
    video_id: str,
    body: KeyframePreviewRequest | None = None,
) -> dict[str, object]:
    if not is_valid_cache_id(video_id):
        raise HTTPException(status_code=400, detail="Invalid video ID.")
    store: VideoStore = request.app.state.video_store
    metadata = store.get_metadata(video_id)
    source_path = store.get_source_path(video_id)
    if metadata is None or source_path is None:
        raise HTTPException(status_code=404, detail="Video not found.")

    settings: Settings = request.app.state.settings
    selector: AdaptiveKeyframeSelector = request.app.state.keyframe_selector
    req = body or KeyframePreviewRequest()
    max_allowed = settings.vggt_max_keyframes
    min_count = 1 if metadata.frame_count == 1 else min(req.min_count, req.target_count)
    if max_allowed > 0:
        target_count = min(req.target_count, max_allowed, metadata.frame_count)
        max_count = min(req.max_count, max_allowed, metadata.frame_count)
    else:
        target_count = min(req.target_count, metadata.frame_count)
        max_count = min(req.max_count, metadata.frame_count)
    cfg = KeyframeSelectionConfig(
        target_count=max(min_count, target_count),
        min_count=min_count,
        max_count=max(min_count, max_count),
    )

    try:
        result = await run_in_threadpool(
            selector.select,
            source_path,
            metadata,
            store.decoder,
            cfg,
        )
    except VideoDecodeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result.to_dict()


@router.post("/{video_id}/reconstruct", status_code=202)
def reconstruct_video(
    request: Request,
    video_id: str,
    body: ReconstructVideoRequest | None = None,
) -> dict[str, object]:
    if not is_valid_cache_id(video_id):
        raise HTTPException(status_code=400, detail="Invalid video ID.")
    req = body or ReconstructVideoRequest()
    runner: ReconstructionJobRunner = request.app.state.reconstruction_jobs
    try:
        return runner.submit(
            video_id,
            backend=req.backend,
            target_keyframes=req.target_keyframes,
            keyframe_indices=req.keyframe_indices,
            refine_poses=req.refine_poses,
            pose_mode=req.pose_mode,
        )
    except VideoValidationError as exc:
        status = 404 if str(exc) == "Video not found." else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
