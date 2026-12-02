from dataclasses import asdict
import hashlib
import json
import threading
from typing import Callable

import cv2
import numpy as np
from scipy.spatial import cKDTree

from app.cache.geometry_cache import GeometryCache, InferenceParams, build_metadata
from app.geometry.intrinsics import CameraIntrinsics
from app.geometry.normal_refinement import refine_depth_with_normals
from app.geometry.normals import NormalMap
from app.geometry.result import GeometryResult
from app.geometry.smoothing import smooth_geometry
from app.geometry.transforms import compute_inference_size
from app.inference.base import InferenceModel
from app.inference.memory import prepare_model_for_inference
from app.reconstruction.alignment import DepthAlignmentMetrics, align_geometry_to_reference
from app.reconstruction.cache import (
    ReconstructionCache,
    build_mesh_cache_key,
    build_surface_track_cache_key,
)
from app.reconstruction.meshing import (
    MeshPointCloudInput,
    MeshViewInput,
    MeshingConfig,
    reconstruct_mesh,
)
from app.reconstruction.models import ReconstructionError, ReconstructionFramePose, VideoReconstructionMetadata
from app.reconstruction.point_tracker import (
    OpticalFlowLKTracker,
    TapNextPPTracker,
    create_point_tracker,
)
from app.reconstruction.pointcloud_projection import (
    project_mesh_to_geometry,
    project_pointcloud_to_depth_confidence,
    project_pointcloud_to_geometry,
)
from app.reconstruction.surface_tracking import (
    SurfaceTrackMode,
    compute_static_surface_stabilization,
    sample_surface_anchor_world_grid,
    track_dynamic_rigid_object,
)
from app.video.storage import VideoStore


def _hash_key(payload: dict[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


def _resolve_pose(meta: VideoReconstructionMetadata, frame_index: int) -> ReconstructionFramePose:
    for pose in meta.poses:
        if pose.frame_index == frame_index:
            return pose
    raise ReconstructionError(f"Frame {frame_index + 1} has no pose in this reconstruction.")


def _load_reference_depth(
    recon_cache: ReconstructionCache,
    meta: VideoReconstructionMetadata,
    pose: ReconstructionFramePose,
    *,
    width: int,
    height: int,
    fusion_id: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if fusion_id is not None:
        fusion_frame = recon_cache.load_fusion_frame_maps(meta.reconstruction_id, fusion_id, pose.frame_index)
        if fusion_frame is not None:
            return fusion_frame[0], fusion_frame[1]
        fusion_cloud = recon_cache.load_fusion_cloud_bundle(meta.reconstruction_id, fusion_id)
        if fusion_cloud is not None:
            return project_pointcloud_to_depth_confidence(
                fusion_cloud[0],
                pose.world_to_camera,
                pose.intrinsics,
                width,
                height,
                confidence=fusion_cloud[3],
                splat_radius=1,
                gap_fill_passes=1,
            )

    if pose.is_keyframe:
        kf = recon_cache.load_keyframe_maps(meta.reconstruction_id, pose.frame_index)
        if kf is not None:
            return kf[0], kf[1]

    pc = recon_cache.load_pointcloud_bundle(meta.reconstruction_id)
    if pc is None:
        raise ReconstructionError("Reconstruction point cloud is unavailable.")
    return project_pointcloud_to_depth_confidence(
        pc[0],
        pose.world_to_camera,
        pose.intrinsics,
        width,
        height,
        confidence=pc[2],
        splat_radius=1,
        gap_fill_passes=2,
    )


def project_reconstruction_frame_geometry(
    *,
    recon_cache: ReconstructionCache,
    geometry_cache: GeometryCache,
    video_store: VideoStore,
    reconstruction_id: str,
    frame_index: int,
    fusion_id: str | None = None,
    mesh_id: str | None = None,
    max_width: int = 1024,
) -> tuple[dict[str, object], bool]:
    meta = recon_cache.get_metadata(reconstruction_id)
    if meta is None:
        raise ReconstructionError("Reconstruction not found.")
    video_meta = video_store.get_metadata(meta.video_id)
    if video_meta is None:
        raise ReconstructionError("Source video not found.")
    pose = _resolve_pose(meta, frame_index)

    target_w, target_h = compute_inference_size(video_meta.width, video_meta.height, max_width)
    cache_id = _hash_key(
        {
            "kind": "projected_pc",
            "reconstruction_id": reconstruction_id,
            "fusion_id": fusion_id,
            "mesh_id": mesh_id,
            "frame_index": frame_index,
            "target_w": target_w,
            "target_h": target_h,
        }
    )
    model_tag = (
        "mesh-projection"
        if mesh_id
        else ("fused-projection" if fusion_id else "vggt-projection")
    )
    existing = geometry_cache.get_metadata(cache_id)
    if existing is not None:
        return {**asdict(existing), "model": model_tag}, True

    if mesh_id is not None:
        mesh_obj = recon_cache.load_mesh(reconstruction_id, mesh_id)
        if mesh_obj is None:
            raise ReconstructionError("Requested 3D mesh was not found.")
        result = project_mesh_to_geometry(
            mesh_obj.vertices,
            mesh_obj.faces,
            pose,
            target_w,
            target_h,
            vertex_normals_world=mesh_obj.vertex_normals,
        )
        model_id = f"mesh:{mesh_obj.method}:{mesh_id[:8]}"
    elif fusion_id is not None:
        fusion_cloud = recon_cache.load_fusion_cloud_bundle(reconstruction_id, fusion_id)
        if fusion_cloud is None:
            raise ReconstructionError("Requested fusion record was not found.")
        points_world, _cols, _nrms, confidence = fusion_cloud
        result = project_pointcloud_to_geometry(
            points_world,
            pose,
            target_w,
            target_h,
            confidence=confidence,
            splat_radius=1 if max(target_w, target_h) <= 720 else 2,
            gap_fill_passes=2,
        )
        model_id = f"fusion:{fusion_id[:8]}"
    else:
        pc = recon_cache.load_pointcloud_bundle(reconstruction_id)
        if pc is None:
            raise ReconstructionError("Reconstruction point cloud not found.")
        points_world, _cols, confidence = pc
        result = project_pointcloud_to_geometry(
            points_world,
            pose,
            target_w,
            target_h,
            confidence=confidence,
            splat_radius=1 if max(target_w, target_h) <= 720 else 2,
            gap_fill_passes=2,
        )
        model_id = f"{meta.backend}:{meta.model_id}"

    params = InferenceParams(
        model_id=model_id,
        max_image_size=max_width,
        cache_variant=f"proj_f{frame_index}",
    )
    geom_meta = build_metadata(
        cache_id,
        f"video:{meta.video_id}:f{frame_index}",
        params,
        (video_meta.width, video_meta.height),
        result,
    )
    geometry_cache.put(cache_id, geom_meta, result)
    return {
        **asdict(geom_meta),
        "model": model_tag,
    }, False


def align_still_frame_geometry(
    *,
    recon_cache: ReconstructionCache,
    geometry_cache: GeometryCache,
    video_store: VideoStore,
    inference_lock: threading.Lock,
    get_models: Callable[[], tuple[object, ...]],
    offload_inactive: bool,
    reconstruction_id: str,
    frame_index: int,
    model_name: str,
    geometry_model: InferenceModel[np.ndarray, GeometryResult],
    params: InferenceParams,
    normal_model: InferenceModel[np.ndarray, NormalMap] | None = None,
    smooth_iterations: int = 0,
    fusion_id: str | None = None,
) -> tuple[dict[str, object], DepthAlignmentMetrics, bool]:
    meta = recon_cache.get_metadata(reconstruction_id)
    if meta is None:
        raise ReconstructionError("Reconstruction not found.")
    video_meta = video_store.get_metadata(meta.video_id)
    source_path = video_store.get_source_path(meta.video_id)
    if video_meta is None or source_path is None:
        raise ReconstructionError("Source video not found.")
    pose = _resolve_pose(meta, frame_index)
    if pose.provenance == "invalid":
        raise ReconstructionError(
            f"Frame {frame_index + 1} has an invalid pose; cannot align geometry to world space."
        )

    cache_id = _hash_key(
        {
            "kind": "aligned_mono",
            "reconstruction_id": reconstruction_id,
            "fusion_id": fusion_id,
            "frame_index": frame_index,
            "model_id": params.model_id,
            "normal_model_id": normal_model.model_id if normal_model is not None else None,
            "smooth_iterations": int(smooth_iterations),
            "max_image_size": int(params.max_image_size),
        }
    )
    existing = geometry_cache.get_metadata(cache_id)
    if existing is not None:
        align_meta_path = geometry_cache.cache_dir / f"{cache_id}.align.json"
        if align_meta_path.is_file():
            raw_metrics = json.loads(align_meta_path.read_text(encoding="utf-8"))
            metrics = DepthAlignmentMetrics(
                scale=float(raw_metrics["scale"]),
                shift=float(raw_metrics["shift"]),
                used_scale_only=bool(raw_metrics["used_scale_only"]),
                inlier_count=int(raw_metrics["inlier_count"]),
                total_pairs=int(raw_metrics["total_pairs"]),
                inlier_ratio=float(raw_metrics["inlier_ratio"]),
                median_abs_rel_error=float(raw_metrics["median_abs_rel_error"]),
                rmse=float(raw_metrics["rmse"]),
            )
            return {**asdict(existing), "model": model_name}, metrics, True

    target_size = compute_inference_size(video_meta.width, video_meta.height, params.max_image_size)
    rgb = video_store.decoder.decode_single_frame(
        source_path,
        video_meta,
        frame_index,
        target_size=target_size,
    )

    with inference_lock:
        models = get_models()
        prepare_model_for_inference(geometry_model, models, offload_inactive)
        mono = geometry_model.run(rgb)
        if normal_model is not None:
            prepare_model_for_inference(normal_model, models, offload_inactive)
            mono = refine_depth_with_normals(mono, normal_model.run(rgb))

    ref_depth, ref_conf = _load_reference_depth(
        recon_cache,
        meta,
        pose,
        width=mono.width,
        height=mono.height,
        fusion_id=fusion_id,
    )
    aligned = align_geometry_to_reference(
        mono,
        ref_depth,
        pose.intrinsics,
        reference_confidence=ref_conf,
    )
    final_geom = (
        smooth_geometry(aligned.geometry, iterations=smooth_iterations)
        if smooth_iterations > 0
        else aligned.geometry
    )
    eff_params = InferenceParams(
        model_id=params.model_id,
        resolution_level=params.resolution_level,
        refine_steps=params.refine_steps,
        use_fp16=params.use_fp16,
        max_image_size=params.max_image_size,
        cache_variant=f"aligned_{reconstruction_id[:8]}_f{frame_index}",
        normal_model_id=normal_model.model_id if normal_model is not None else None,
        smooth_iterations=smooth_iterations,
    )
    geom_meta = build_metadata(
        cache_id,
        f"video:{meta.video_id}:f{frame_index}",
        eff_params,
        (video_meta.width, video_meta.height),
        final_geom,
    )
    geometry_cache.put(cache_id, geom_meta, final_geom)
    (geometry_cache.cache_dir / f"{cache_id}.align.json").write_text(
        json.dumps(aligned.metrics.to_dict(), separators=(",", ":")),
        encoding="utf-8",
    )
    return {**asdict(geom_meta), "model": model_name}, aligned.metrics, False


def _adaptive_depth_mask(
    depth_arr: np.ndarray,
    conf_arr: np.ndarray,
    *,
    preferred_min: float = 0.15,
) -> np.ndarray:
    valid_d = np.isfinite(depth_arr) & (depth_arr > 1e-4)
    total_d = int(np.count_nonzero(valid_d))
    if total_d == 0:
        return valid_d
    pref = valid_d & np.isfinite(conf_arr) & (conf_arr >= preferred_min)
    if int(np.count_nonzero(pref)) >= max(64, int(0.15 * total_d)):
        return pref
    pos_c = valid_d & np.isfinite(conf_arr) & (conf_arr > 0.0)
    if int(np.count_nonzero(pos_c)) >= max(32, int(0.08 * total_d)):
        return pos_c
    return valid_d


def _build_dense_keyframe_cloud(
    *,
    recon_cache: ReconstructionCache,
    meta: VideoReconstructionMetadata,
    pc_fallback: tuple[np.ndarray, np.ndarray, np.ndarray],
    cam_centers: np.ndarray | None,
    max_points: int = 900_000,
) -> MeshPointCloudInput:
    """Build dense oriented surface points from cached keyframe maps without video decoding."""
    kf_indices = list(meta.keyframe_indices)
    if not kf_indices:
        return MeshPointCloudInput(
            points=pc_fallback[0],
            colors=pc_fallback[1],
            normals=None,
            camera_centers=cam_centers,
        )

    pose_by_idx = {p.frame_index: p for p in meta.poses}
    per_kf_budget = max(1, max_points // len(kf_indices))
    pts_chunks: list[np.ndarray] = []
    nrm_chunks: list[np.ndarray] = []
    use_analytical_normals = True

    for kf_idx in kf_indices:
        kf_maps = recon_cache.load_keyframe_maps(meta.reconstruction_id, kf_idx)
        pose = pose_by_idx.get(kf_idx)
        if kf_maps is None or pose is None or pose.provenance == "invalid":
            continue
        depth_arr, conf_arr, pts_world_grid = kf_maps
        h, w = depth_arr.shape
        mask = (
            _adaptive_depth_mask(depth_arr, conf_arr, preferred_min=0.15)
            & np.all(np.isfinite(pts_world_grid), axis=-1)
        )
        valid_count = int(np.count_nonzero(mask))
        if valid_count < 16:
            continue

        stride = (
            max(1, int(np.ceil(np.sqrt(valid_count / per_kf_budget))))
            if valid_count > per_kf_budget
            else 1
        )
        m_sub = mask[::stride, ::stride]
        p_sub = pts_world_grid[::stride, ::stride]
        if not np.any(m_sub):
            continue

        # Compute clean surface normals on the subsampled regular grid in camera coordinates.
        w2c = np.asarray(pose.world_to_camera, dtype=np.float32)
        c2w_rot = np.asarray(pose.camera_to_world[:3, :3], dtype=np.float32)
        p_cam_sub = (p_sub.reshape(-1, 3) @ w2c[:3, :3].T + w2c[:3, 3]).reshape(p_sub.shape)
        p_cam_clean = np.where(m_sub[..., None], p_cam_sub, np.nan).astype(np.float32)
        n_cam = NormalMap.from_points(p_cam_clean).data
        n_world = (n_cam.reshape(-1, 3) @ c2w_rot.T).reshape(n_cam.shape)
        n_ok = m_sub & np.all(np.isfinite(n_world), axis=-1) & (np.linalg.norm(n_world, axis=-1) > 1e-4)

        if int(np.count_nonzero(n_ok)) < int(0.5 * int(np.count_nonzero(m_sub))):
            use_analytical_normals = False

        pts_chunks.append(p_sub[m_sub].astype(np.float32))
        nrm_chunks.append(n_world[m_sub].astype(np.float32))

    if not pts_chunks:
        return MeshPointCloudInput(
            points=pc_fallback[0],
            colors=pc_fallback[1],
            normals=None,
            camera_centers=cam_centers,
        )

    dense_pts = np.concatenate(pts_chunks, axis=0)
    dense_nrms = np.concatenate(nrm_chunks, axis=0)
    if len(dense_pts) > max_points:
        step = max(1, len(dense_pts) // max_points)
        dense_pts = dense_pts[::step][:max_points]
        dense_nrms = dense_nrms[::step][:max_points]

    if use_analytical_normals:
        nrm_valid = (
            np.all(np.isfinite(dense_nrms), axis=1)
            & (np.linalg.norm(dense_nrms, axis=1) > 1e-4)
        )
        if int(np.count_nonzero(nrm_valid)) >= max(16, int(0.6 * len(dense_pts))):
            dense_pts = dense_pts[nrm_valid]
            dense_nrms = dense_nrms[nrm_valid]
            dense_nrms = (
                dense_nrms / np.maximum(np.linalg.norm(dense_nrms, axis=1, keepdims=True), 1e-8)
            ).astype(np.float32)
        else:
            dense_nrms = None  # type: ignore[assignment]
    else:
        dense_nrms = None  # type: ignore[assignment]

    if len(dense_pts) < len(pc_fallback[0]) * 0.9:
        return MeshPointCloudInput(
            points=pc_fallback[0],
            colors=pc_fallback[1],
            normals=None,
            camera_centers=cam_centers,
        )

    dense_cols: np.ndarray | None = None
    if len(pc_fallback[0]) > 0 and len(pc_fallback[1]) == len(pc_fallback[0]):
        tree = cKDTree(pc_fallback[0].astype(np.float64))
        _, nn = tree.query(dense_pts.astype(np.float64), k=1)
        dense_cols = np.ascontiguousarray(pc_fallback[1][nn], dtype=np.uint8)

    return MeshPointCloudInput(
        points=np.ascontiguousarray(dense_pts, dtype=np.float32),
        colors=dense_cols,
        normals=dense_nrms,
        camera_centers=cam_centers,
    )


def build_reconstruction_mesh(
    *,
    recon_cache: ReconstructionCache,
    video_store: VideoStore,
    reconstruction_id: str,
    config: MeshingConfig,
    fusion_id: str | None = None,
) -> tuple[dict[str, object], bool]:
    meta = recon_cache.get_metadata(reconstruction_id)
    if meta is None:
        raise ReconstructionError("Reconstruction not found.")

    mesh_id = build_mesh_cache_key(reconstruction_id, fusion_id, config)
    existing = recon_cache.get_mesh_metadata(reconstruction_id, mesh_id)
    if existing is not None:
        return {**existing, "cached": True}, True

    video_meta = video_store.get_metadata(meta.video_id)
    source_path = video_store.get_source_path(meta.video_id)
    if video_meta is None or source_path is None:
        raise ReconstructionError("Source video not found.")

    cam_centers = np.stack(
        [p.camera_to_world[:3, 3] for p in meta.poses if p.provenance != "invalid"],
        axis=0,
    ) if any(p.provenance != "invalid" for p in meta.poses) else None

    views: list[MeshViewInput] = []
    pose_by_idx = {p.frame_index: p for p in meta.poses}
    needs_tsdf_views = config.method == "tsdf_marching_cubes"

    if fusion_id is not None:
        f_meta = recon_cache.get_fusion_metadata(reconstruction_id, fusion_id)
        f_cloud = recon_cache.load_fusion_cloud_bundle(reconstruction_id, fusion_id)
        if f_meta is None or f_cloud is None:
            raise ReconstructionError("Requested fusion record was not found.")
        cloud = MeshPointCloudInput(
            points=f_cloud[0],
            colors=f_cloud[1],
            normals=f_cloud[2],
            camera_centers=cam_centers,
        )
        frame_indices = [int(i) for i in f_meta.get("frame_indices", [])]  # type: ignore[union-attr]
        if needs_tsdf_views and frame_indices:
            first_maps = recon_cache.load_fusion_frame_maps(reconstruction_id, fusion_id, frame_indices[0])
            if first_maps is not None:
                vh, vw = first_maps[0].shape
                decoded = {
                    idx: rgb
                    for idx, rgb in video_store.decoder.iter_decoded_frames(
                        source_path,
                        video_meta,
                        target_size=(vw, vh),
                        indices=set(frame_indices),
                    )
                }
                for f_idx in frame_indices:
                    f_maps = recon_cache.load_fusion_frame_maps(reconstruction_id, fusion_id, f_idx)
                    pose = pose_by_idx.get(f_idx)
                    rgb = decoded.get(f_idx)
                    if f_maps is None or pose is None or rgb is None:
                        continue
                    f_mask = np.isfinite(f_maps[0]) & (f_maps[0] > 1e-4) & (f_maps[1] > 0)
                    f_depth = f_maps[0]
                    # Fall back to dense aligned keyframe depth when strict fusion left < 5% pixels.
                    if float(np.mean(f_mask)) < 0.05 and pose.is_keyframe:
                        kf_maps = recon_cache.load_keyframe_maps(reconstruction_id, f_idx)
                        if kf_maps is not None:
                            kd = (
                                kf_maps[0]
                                if kf_maps[0].shape == (vh, vw)
                                else cv2.resize(kf_maps[0], (vw, vh), interpolation=cv2.INTER_NEAREST)
                            )
                            kc = (
                                kf_maps[1]
                                if kf_maps[1].shape == (vh, vw)
                                else cv2.resize(kf_maps[1], (vw, vh), interpolation=cv2.INTER_NEAREST)
                            )
                            k_mask = _adaptive_depth_mask(kd, kc, preferred_min=0.1)
                            f_depth = np.where(f_mask, f_depth, np.where(k_mask, kd, 0.0)).astype(np.float32)
                            f_mask = f_mask | k_mask
                    views.append(
                        MeshViewInput(
                            frame_index=f_idx,
                            depth=f_depth,
                            rgb=rgb,
                            intrinsics=pose.intrinsics,
                            world_to_camera=pose.world_to_camera,
                            mask=f_mask,
                        )
                    )
    else:
        pc = recon_cache.load_pointcloud_bundle(reconstruction_id)
        if pc is None:
            raise ReconstructionError("Reconstruction point cloud not found.")
        if needs_tsdf_views:
            cloud = MeshPointCloudInput(
                points=pc[0],
                colors=pc[1],
                normals=None,
                camera_centers=cam_centers,
            )
            kf_set = set(meta.keyframe_indices)
            decoded = {
                idx: rgb
                for idx, rgb in video_store.decoder.iter_decoded_frames(
                    source_path,
                    video_meta,
                    target_size=(meta.map_width, meta.map_height),
                    indices=kf_set,
                )
            }
            for kf_idx in meta.keyframe_indices:
                kf_maps = recon_cache.load_keyframe_maps(reconstruction_id, kf_idx)
                pose = pose_by_idx.get(kf_idx)
                rgb = decoded.get(kf_idx)
                if kf_maps is not None and pose is not None and rgb is not None:
                    rgb_resized = (
                        rgb
                        if (rgb.shape[1] == kf_maps[0].shape[1] and rgb.shape[0] == kf_maps[0].shape[0])
                        else cv2.resize(rgb, (kf_maps[0].shape[1], kf_maps[0].shape[0]), interpolation=cv2.INTER_AREA)
                    )
                    views.append(
                        MeshViewInput(
                            frame_index=kf_idx,
                            depth=kf_maps[0],
                            rgb=rgb_resized,
                            intrinsics=pose.intrinsics,
                            world_to_camera=pose.world_to_camera,
                            mask=_adaptive_depth_mask(kf_maps[0], kf_maps[1], preferred_min=0.15),
                        )
                    )
        else:
            cloud = _build_dense_keyframe_cloud(
                recon_cache=recon_cache,
                meta=meta,
                pc_fallback=pc,
                cam_centers=cam_centers,
            )

    mesh = reconstruct_mesh(cloud=cloud, views=views, config=config, mesh_id=mesh_id)
    stored = recon_cache.put_mesh(reconstruction_id, mesh, fusion_id=fusion_id)
    return {**stored, "cached": False}, False


def run_surface_tracking(
    *,
    recon_cache: ReconstructionCache,
    video_store: VideoStore,
    inference_lock: threading.Lock,
    get_models: Callable[[], tuple[object, ...]],
    offload_inactive: bool,
    tapnext_tracker: TapNextPPTracker | None,
    lk_tracker: OpticalFlowLKTracker,
    reconstruction_id: str,
    anchor_frame_index: int,
    mode: SurfaceTrackMode,
    tracker_backend: str = "auto",
    queries_norm: list[list[float]] | None = None,
    world_points: list[list[float]] | None = None,
    world_position: list[float] | None = None,
    axis_u: list[float] | None = None,
    axis_v: list[float] | None = None,
    offset_u: float = 0.0,
    offset_v: float = 0.0,
    width_world: float = 0.5,
    height_world: float = 0.5,
    rotation_rad: float = 0.0,
    fusion_id: str | None = None,
    occlusion_id: str | None = None,
) -> tuple[dict[str, object], bool]:
    meta = recon_cache.get_metadata(reconstruction_id)
    if meta is None:
        raise ReconstructionError("Reconstruction not found.")
    video_meta = video_store.get_metadata(meta.video_id)
    source_path = video_store.get_source_path(meta.video_id)
    if video_meta is None or source_path is None:
        raise ReconstructionError("Source video not found.")

    anchor_pose = _resolve_pose(meta, anchor_frame_index)
    if anchor_pose.provenance == "invalid":
        raise ReconstructionError(
            f"Anchor frame {anchor_frame_index + 1} has an invalid camera pose."
        )

    tracker = create_point_tracker(
        tracker_backend,
        tapnext_tracker=tapnext_tracker,
        lk_tracker=lk_tracker,
    )

    sig_payload: dict[str, object] = {
        "mode": mode,
        "tracker_backend": tracker.backend_name,
        "tracker_model_id": tracker.model_id,
        "anchor_frame_index": int(anchor_frame_index),
        "fusion_id": fusion_id,
        "occlusion_id": occlusion_id,
    }
    if queries_norm is not None and world_points is not None:
        sig_payload["queries_norm"] = [[round(float(v), 5) for v in pt] for pt in queries_norm]
        sig_payload["world_points"] = [[round(float(v), 5) for v in pt] for pt in world_points]
    else:
        sig_payload["plane"] = {
            "pos": [round(float(v), 5) for v in (world_position or [0.0, 0.0, 2.0])],
            "au": [round(float(v), 5) for v in (axis_u or [1.0, 0.0, 0.0])],
            "av": [round(float(v), 5) for v in (axis_v or [0.0, 1.0, 0.0])],
            "ou": round(float(offset_u), 5),
            "ov": round(float(offset_v), 5),
            "w": round(float(width_world), 5),
            "h": round(float(height_world), 5),
            "r": round(float(rotation_rad), 5),
        }

    track_id = build_surface_track_cache_key(reconstruction_id, sig_payload)
    existing = recon_cache.get_surface_track(reconstruction_id, track_id)
    if existing is not None:
        return {**existing, "cached": True}, True

    anchor_depth_map: np.ndarray | None = None
    if fusion_id is not None:
        f_maps = recon_cache.load_fusion_frame_maps(reconstruction_id, fusion_id, anchor_frame_index)
        if f_maps is not None:
            anchor_depth_map = f_maps[0]
    if anchor_depth_map is None and anchor_pose.is_keyframe:
        kf_maps = recon_cache.load_keyframe_maps(reconstruction_id, anchor_frame_index)
        if kf_maps is not None:
            anchor_depth_map = kf_maps[0]

    if queries_norm is not None and world_points is not None:
        pts3 = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
        q_uv = np.asarray(queries_norm, dtype=np.float32).reshape(-1, 2)
        if len(pts3) != len(q_uv) or len(pts3) < 4:
            raise ReconstructionError("queries_norm and world_points must have matching lengths >= 4.")
    else:
        if world_position is None or axis_u is None or axis_v is None:
            raise ReconstructionError("Surface anchor frame definition is required for point tracking.")
        pts3, q_uv = sample_surface_anchor_world_grid(
            world_position=world_position,
            axis_u=axis_u,
            axis_v=axis_v,
            offset_u=offset_u,
            offset_v=offset_v,
            width_world=width_world,
            height_world=height_world,
            rotation_rad=rotation_rad,
            anchor_pose=anchor_pose,
            anchor_depth_map=anchor_depth_map,
            grid_size=5,
        )

    track_w, track_h = compute_inference_size(video_meta.width, video_meta.height, 640)
    ordered_poses = sorted(meta.poses, key=lambda p: p.frame_index)
    anchor_pos_candidates = [i for i, p in enumerate(ordered_poses) if p.frame_index == anchor_frame_index]
    if not anchor_pos_candidates:
        raise ReconstructionError(f"Anchor frame {anchor_frame_index + 1} missing in pose sequence.")
    anchor_pos = anchor_pos_candidates[0]

    decoded_frames = list(
        video_store.decoder.iter_decoded_frames(
            source_path,
            video_meta,
            target_size=(track_w, track_h),
        )
    )
    if len(decoded_frames) != len(ordered_poses):
        pose_map = {p.frame_index: p for p in ordered_poses}
        decoded_frames = [(idx, rgb) for idx, rgb in decoded_frames if idx in pose_map]
        ordered_poses = [pose_map[idx] for idx, _ in decoded_frames]
        anchor_pos = next(i for i, p in enumerate(ordered_poses) if p.frame_index == anchor_frame_index)

    if isinstance(tracker, TapNextPPTracker):
        with inference_lock:
            prepare_model_for_inference(tracker, get_models(), offload_inactive)
            track_res = tracker.track_points(
                decoded_frames,
                anchor_pos=anchor_pos,
                queries_norm=q_uv,
            )
    else:
        track_res = tracker.track_points(
            decoded_frames,
            anchor_pos=anchor_pos,
            queries_norm=q_uv,
        )

    if mode == "static_stabilize":
        result = compute_static_surface_stabilization(
            track_id=track_id,
            anchor_pos=anchor_pos,
            poses=ordered_poses,
            world_points_3d=pts3,
            track_result=track_res,
            frame_width=track_w,
            frame_height=track_h,
        )
    else:
        frame_depths: dict[int, tuple[np.ndarray, CameraIntrinsics]] = {}
        pose_by_idx = {p.frame_index: p for p in ordered_poses}
        for kf_idx in meta.keyframe_indices:
            kf_maps = recon_cache.load_keyframe_maps(reconstruction_id, kf_idx)
            if kf_maps is not None and kf_idx in pose_by_idx:
                frame_depths[kf_idx] = (kf_maps[0], pose_by_idx[kf_idx].intrinsics)
        if fusion_id is not None:
            f_meta = recon_cache.get_fusion_metadata(reconstruction_id, fusion_id)
            if f_meta is not None:
                for raw_idx in f_meta.get("frame_indices", []):  # type: ignore[union-attr]
                    f_idx = int(raw_idx)
                    f_maps = recon_cache.load_fusion_frame_maps(reconstruction_id, fusion_id, f_idx)
                    if f_maps is not None and f_idx in pose_by_idx:
                        frame_depths[f_idx] = (f_maps[0], pose_by_idx[f_idx].intrinsics)
        if occlusion_id is not None:
            occ_bundle = recon_cache.load_occlusion_bundle(reconstruction_id, occlusion_id)
            if occ_bundle is not None:
                occ_meta, occ_arr = occ_bundle
                d_max = float(occ_meta["depth_max"])  # type: ignore[arg-type]
                occ_indices = [int(i) for i in occ_meta.get("frame_indices", [])]  # type: ignore[union-attr]
                for row_i, f_idx in enumerate(occ_indices):
                    if f_idx in pose_by_idx and row_i < len(occ_arr):
                        d_m = (occ_arr[row_i].astype(np.float32) / 65535.0) * d_max
                        frame_depths[f_idx] = (d_m, pose_by_idx[f_idx].intrinsics)

        result = track_dynamic_rigid_object(
            track_id=track_id,
            anchor_pos=anchor_pos,
            poses=ordered_poses,
            object_points_world_t0=pts3,
            track_result=track_res,
            frame_width=track_w,
            frame_height=track_h,
            frame_depths=frame_depths,
        )

    stored = recon_cache.put_surface_track(reconstruction_id, result)
    return {**stored, "cached": False}, False
