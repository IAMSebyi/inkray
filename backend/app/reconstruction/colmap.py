from collections.abc import Callable, Sequence
from dataclasses import dataclass
import inspect
import logging
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Literal

import cv2
import numpy as np

from app.cache.geometry_cache import InferenceParams
from app.geometry.depth import DepthMap
from app.geometry.intrinsics import CameraIntrinsics
from app.geometry.result import GeometryResult
from app.geometry.smoothing import smooth_geometry
from app.geometry.transforms import compute_inference_size
from app.inference.base import InferenceModel, ModelUnavailableError
from app.reconstruction.alignment import DepthAlignmentError, align_geometry_to_reference
from app.reconstruction.base import VideoReconstructor
from app.reconstruction.conventions import unproject_depth_to_world, w2c_to_c2w
from app.reconstruction.models import (
    KeyframeReconstructionData,
    PreprocessTransform,
    ReconstructionError,
    ReconstructionFramePose,
    VideoReconstructionMetadata,
    VideoReconstructionResult,
)

logger = logging.getLogger(__name__)

ColmapMatcherMode = Literal["auto", "vocab_tree", "sequential", "exhaustive"]
ColmapMapperMode = Literal["auto", "global", "incremental"]


@dataclass(frozen=True)
class FilteredSparsePoints:
    xyz_world: np.ndarray
    weights: np.ndarray
    track_lengths: np.ndarray
    reproj_errors: np.ndarray
    raw_count: int


def extract_filtered_sparse_points(
    reconstruction: Any,
    *,
    min_track_length: int = 3,
    max_reproj_error_px: float = 2.0,
    min_points_target: int = 24,
) -> FilteredSparsePoints:
    """Extract well-constrained COLMAP sparse 3D points filtered by track length and reprojection error."""
    pts_dict = getattr(reconstruction, "points3D", {})
    raw_xyz: list[np.ndarray] = []
    raw_len: list[int] = []
    raw_err: list[float] = []

    for pt in pts_dict.values():
        xyz = np.asarray(pt.xyz, dtype=np.float64).reshape(-1)
        if xyz.shape != (3,) or not np.all(np.isfinite(xyz)):
            continue
        err = float(getattr(pt, "error", 0.0))
        if not math.isfinite(err) or err < 0.0:
            continue
        track = getattr(pt, "track", None)
        elements = getattr(track, "elements", ()) if track is not None else ()
        t_len = len(elements)
        if t_len < 2:
            continue
        raw_xyz.append(xyz)
        raw_len.append(t_len)
        raw_err.append(err)

    raw_count = len(raw_xyz)
    if raw_count == 0:
        return FilteredSparsePoints(
            xyz_world=np.empty((0, 3), dtype=np.float64),
            weights=np.empty((0,), dtype=np.float32),
            track_lengths=np.empty((0,), dtype=np.int32),
            reproj_errors=np.empty((0,), dtype=np.float32),
            raw_count=0,
        )

    xyz_arr = np.stack(raw_xyz, axis=0)
    len_arr = np.asarray(raw_len, dtype=np.int32)
    err_arr = np.asarray(raw_err, dtype=np.float32)

    req_len = max(2, int(min_track_length))
    req_err = max(0.25, float(max_reproj_error_px))

    mask = (len_arr >= req_len) & (err_arr <= req_err)
    if int(np.count_nonzero(mask)) < min_points_target and req_len > 2:
        mask = (len_arr >= 2) & (err_arr <= req_err)
    if int(np.count_nonzero(mask)) < 8:
        mask = (len_arr >= 2) & (err_arr <= max(req_err * 2.5, 5.0))
    if int(np.count_nonzero(mask)) < 4:
        mask = np.ones((raw_count,), dtype=bool)

    sel_xyz = xyz_arr[mask]
    sel_len = len_arr[mask]
    sel_err = err_arr[mask]

    len_score = np.clip(sel_len.astype(np.float32) / max(float(req_len) * 2.0, 4.0), 0.25, 1.0)
    err_score = np.exp(-0.5 * (sel_err / req_err) ** 2).astype(np.float32)
    weights = np.clip(len_score * err_score, 0.2, 1.0).astype(np.float32)

    return FilteredSparsePoints(
        xyz_world=sel_xyz,
        weights=weights,
        track_lengths=sel_len,
        reproj_errors=sel_err,
        raw_count=raw_count,
    )


def project_sparse_points_to_reference_depth(
    xyz_world: np.ndarray,
    weights: np.ndarray,
    world_to_camera: np.ndarray,
    intrinsics: CameraIntrinsics,
    width: int,
    height: int,
    *,
    splat_radius: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Project sparse SfM 3D points into an OpenCV z-buffered reference depth and confidence map."""
    depth_map = np.zeros((height, width), dtype=np.float32)
    conf_map = np.zeros((height, width), dtype=np.float32)
    if len(xyz_world) == 0 or width <= 0 or height <= 0:
        return depth_map, conf_map

    pts = np.asarray(xyz_world, dtype=np.float64).reshape(-1, 3)
    w_arr = np.asarray(weights, dtype=np.float32).reshape(-1)
    w2c = np.asarray(world_to_camera, dtype=np.float64)
    cam_pts = (w2c[:3, :3] @ pts.T).T + w2c[:3, 3]
    z = cam_pts[:, 2]
    valid_z = np.isfinite(z) & (z > 0.05)
    if not np.any(valid_z):
        return depth_map, conf_map

    cam_v = cam_pts[valid_z]
    z_v = z[valid_z]
    w_v = w_arr[valid_z]

    xn = cam_v[:, 0] / z_v
    yn = cam_v[:, 1] / z_v
    u_px = (intrinsics.fx_norm * xn + intrinsics.cx_norm + intrinsics.matrix[0, 1] * yn) * float(width)
    v_px = (intrinsics.fy_norm * yn + intrinsics.cy_norm) * float(height)

    ix = np.round(u_px - 0.5).astype(np.int32)
    iy = np.round(v_px - 0.5).astype(np.int32)
    in_bounds = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    if not np.any(in_bounds):
        return depth_map, conf_map

    ix = ix[in_bounds]
    iy = iy[in_bounds]
    z_b = z_v[in_bounds].astype(np.float32)
    w_b = np.clip(w_v[in_bounds], 0.15, 1.0).astype(np.float32)

    # Paint farthest-to-nearest so front sparse points win depth collisions.
    order = np.argsort(-z_b, kind="mergesort")
    ix = ix[order]
    iy = iy[order]
    z_b = z_b[order]
    w_b = w_b[order]

    depth_map[iy, ix] = z_b
    conf_map[iy, ix] = w_b

    rad = max(0, int(splat_radius))
    if rad > 0:
        for dy in range(-rad, rad + 1):
            for dx in range(-rad, rad + 1):
                if dx == 0 and dy == 0:
                    continue
                nx = ix + dx
                ny = iy + dy
                ok = (nx >= 0) & (nx < width) & (ny >= 0) & (ny < height)
                nx_o = nx[ok]
                ny_o = ny[ok]
                empty = depth_map[ny_o, nx_o] <= 0.0
                if np.any(empty):
                    depth_map[ny_o[empty], nx_o[empty]] = z_b[ok][empty]
                    conf_map[ny_o[empty], nx_o[empty]] = np.maximum(
                        0.12,
                        w_b[ok][empty] * 0.6,
                    )

    return depth_map, conf_map


def extract_normalized_camera_intrinsics(
    camera: Any,
    fallback_width: int,
    fallback_height: int,
) -> CameraIntrinsics:
    """Convert a pycolmap Camera object into Inkray normalized OpenCV intrinsics."""
    w = max(1, int(getattr(camera, "width", fallback_width) or fallback_width))
    h = max(1, int(getattr(camera, "height", fallback_height) or fallback_height))

    fx: float | None = None
    fy: float | None = None
    cx: float | None = None
    cy: float | None = None

    if (
        hasattr(camera, "focal_length_x")
        and hasattr(camera, "focal_length_y")
        and hasattr(camera, "principal_point_x")
        and hasattr(camera, "principal_point_y")
    ):
        fx = float(camera.focal_length_x)
        fy = float(camera.focal_length_y)
        cx = float(camera.principal_point_x)
        cy = float(camera.principal_point_y)
    else:
        params = [float(v) for v in getattr(camera, "params", ())]
        raw_model = getattr(camera, "model", "")
        model_name = str(getattr(raw_model, "name", raw_model)).upper()
        if any(tag in model_name for tag in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL")):
            if len(params) >= 3:
                fx = fy = params[0]
                cx, cy = params[1], params[2]
        elif len(params) >= 4:
            fx, fy, cx, cy = params[0], params[1], params[2], params[3]

    if fx is None or fy is None or cx is None or cy is None:
        focal = max(float(w), float(h)) * 0.9
        fx = fy = focal
        cx = float(w) * 0.5
        cy = float(h) * 0.5

    mat = np.array(
        [
            [max(fx, 1e-3) / float(w), 0.0, cx / float(w)],
            [0.0, max(fy, 1e-3) / float(h), cy / float(h)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return CameraIntrinsics(matrix=mat)


def extract_camera_world_matrices(image: Any) -> tuple[np.ndarray, np.ndarray]:
    """Read (camera_to_world, world_to_camera) 4x4 float32 matrices from a pycolmap Image."""
    raw_cfw = image.cam_from_world() if callable(image.cam_from_world) else image.cam_from_world
    mat_3x4 = np.asarray(raw_cfw.matrix(), dtype=np.float32)
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :4] = mat_3x4
    c2w = w2c_to_c2w(w2c)
    return c2w, w2c


def _filter_kwargs_for_callable(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


_DEFAULT_VOCAB_TREE_FILENAME = "vocab_tree_faiss_flickr100K_words256K.bin"


def _resolve_local_vocab_tree(vocab_tree_path: str) -> str | None:
    """Return an existing local vocab tree file path, or None to prevent C++ download abort()."""
    if vocab_tree_path.strip():
        explicit = Path(vocab_tree_path).expanduser()
        if explicit.is_file() and explicit.stat().st_size > 0:
            return str(explicit)
        return None

    candidates = [
        Path.home() / ".cache" / "colmap" / _DEFAULT_VOCAB_TREE_FILENAME,
    ]
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        candidates.append(Path(local_app_data) / "colmap" / _DEFAULT_VOCAB_TREE_FILENAME)
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return str(candidate)
    return None


def _match_sift_database(
    pycolmap_mod: Any,
    database_path: Path,
    *,
    num_images: int,
    matcher_mode: ColmapMatcherMode,
    vocab_tree_path: str,
) -> None:
    resolved_vocab_tree = _resolve_local_vocab_tree(vocab_tree_path)
    mode = matcher_mode
    if mode == "auto":
        mode = "exhaustive" if num_images <= 24 else "sequential"

    if mode == "exhaustive":
        pycolmap_mod.match_exhaustive(database_path=str(database_path))
        return

    if mode == "vocab_tree":
        match_vt = getattr(pycolmap_mod, "match_vocabtree", None) or getattr(
            pycolmap_mod,
            "match_vocab_tree",
            None,
        )
        if match_vt is not None and resolved_vocab_tree is not None:
            pair_cls = getattr(pycolmap_mod, "VocabTreePairingOptions", None) or getattr(
                pycolmap_mod,
                "VocabTreeMatchingOptions",
                None,
            )
            kwargs: dict[str, Any] = {"database_path": str(database_path)}
            if pair_cls is not None:
                pair_kwargs = {"vocab_tree_path": resolved_vocab_tree}
                pair_opts = pair_cls(**_filter_kwargs_for_callable(pair_cls, pair_kwargs))
                if hasattr(pycolmap_mod, "VocabTreePairingOptions"):
                    kwargs["pairing_options"] = pair_opts
                else:
                    kwargs["matching_options"] = pair_opts
            try:
                match_vt(**kwargs)
                return
            except Exception as exc:
                logger.warning("pycolmap vocab_tree matching failed (%s); falling back.", exc)
        elif resolved_vocab_tree is None:
            logger.warning(
                "COLMAP vocab_tree requested without a local vocab tree file; "
                "falling back to %s matching to avoid pycolmap download abort.",
                "exhaustive" if num_images <= 24 else "sequential",
            )
            if num_images <= 24:
                pycolmap_mod.match_exhaustive(database_path=str(database_path))
                return
        mode = "sequential"

    seq_pair_cls = getattr(pycolmap_mod, "SequentialPairingOptions", None) or getattr(
        pycolmap_mod,
        "SequentialMatchingOptions",
        None,
    )
    seq_fn = pycolmap_mod.match_sequential
    overlap = min(14, max(4, num_images // 2))
    uses_pairing_kw = hasattr(pycolmap_mod, "SequentialPairingOptions")

    def _call_seq(loop_detection: bool) -> None:
        if seq_pair_cls is None:
            seq_fn(database_path=str(database_path))
            return
        pair_kwargs: dict[str, Any] = {"overlap": overlap, "loop_detection": loop_detection}
        if hasattr(seq_pair_cls, "quadratic_overlap"):
            pair_kwargs["quadratic_overlap"] = True
        if loop_detection and resolved_vocab_tree is not None:
            pair_kwargs["vocab_tree_path"] = resolved_vocab_tree
        opts = (
            seq_pair_cls(**pair_kwargs)
            if uses_pairing_kw
            else seq_pair_cls(**_filter_kwargs_for_callable(seq_pair_cls, pair_kwargs))
        )
        if uses_pairing_kw:
            seq_fn(database_path=str(database_path), pairing_options=opts)
        else:
            seq_fn(**_filter_kwargs_for_callable(seq_fn, {
                "database_path": str(database_path),
                "matching_options": opts,
                "sequential_options": opts,
            }))

    # Only enable C++ loop detection when a local vocab tree exists; missing trees trigger C++ LOG(FATAL) when offline.
    if resolved_vocab_tree is not None:
        try:
            _call_seq(loop_detection=True)
            return
        except Exception as exc:
            logger.warning(
                "Sequential matching with loop detection failed (%s); retrying without loop tree.",
                exc,
            )

    try:
        _call_seq(loop_detection=False)
        return
    except Exception as exc:
        logger.warning("Sequential matching failed (%s); falling back to exhaustive.", exc)

    pycolmap_mod.match_exhaustive(database_path=str(database_path))


def _run_colmap_mapper(
    pycolmap_mod: Any,
    database_path: Path,
    image_dir: Path,
    sparse_dir: Path,
    *,
    num_images: int,
    mapper_mode: ColmapMapperMode,
) -> Any:
    global_fn = getattr(pycolmap_mod, "global_mapping", None)
    calibrate_fn = getattr(pycolmap_mod, "calibrate_view_graph", None)
    incr_fn = getattr(pycolmap_mod, "incremental_mapping", None)

    def _pick_best(recons: dict[int, Any] | None) -> Any | None:
        if not recons:
            return None
        return max(
            recons.values(),
            key=lambda r: (int(r.num_reg_images()), int(r.num_points3D())),
        )

    best_global: Any | None = None
    try_global = mapper_mode == "global" or (
        mapper_mode == "auto" and num_images >= 20 and global_fn is not None and calibrate_fn is not None
    )
    if mapper_mode == "global" and (global_fn is None or calibrate_fn is None):
        raise ReconstructionError(
            "Installed pycolmap version does not expose global_mapping; switch COLMAP mapper to 'incremental' or 'auto'."
        )

    if try_global and global_fn is not None and calibrate_fn is not None:
        global_out = sparse_dir / "global"
        global_out.mkdir(parents=True, exist_ok=True)
        try:
            calibrate_fn(str(database_path))
            global_kwargs: dict[str, Any] = {
                "database_path": str(database_path),
                "image_path": str(image_dir),
                "output_path": str(global_out),
            }
            global_opts_cls = getattr(pycolmap_mod, "GlobalPipelineOptions", None)
            if global_opts_cls is not None:
                g_opts = global_opts_cls()
                g_opts.min_model_size = 2
                g_opts.min_num_matches = 12
                global_kwargs["options"] = g_opts
            maps = global_fn(**global_kwargs)
            best_global = _pick_best(maps)
            if mapper_mode == "global":
                return best_global
            if best_global is not None and best_global.num_reg_images() >= max(2, int(0.6 * num_images)):
                return best_global
        except Exception as exc:
            if mapper_mode == "global":
                raise ReconstructionError(f"COLMAP global_mapping failed: {exc}") from exc
            logger.warning("COLMAP global_mapping fell back to incremental_mapping (%s).", exc)

    if incr_fn is None:
        return best_global

    incr_out = sparse_dir / "incremental"
    incr_out.mkdir(parents=True, exist_ok=True)
    incr_kwargs: dict[str, Any] = {
        "database_path": str(database_path),
        "image_path": str(image_dir),
        "output_path": str(incr_out),
    }
    incr_opts_cls = getattr(pycolmap_mod, "IncrementalPipelineOptions", None)
    if incr_opts_cls is not None:
        i_opts = incr_opts_cls()
        i_opts.min_model_size = 2
        i_opts.min_num_matches = 12
        mapper_opts = getattr(i_opts, "mapper", None)
        if mapper_opts is not None:
            mapper_opts.init_min_tri_angle = 4.0
            mapper_opts.init_min_num_inliers = 35
            mapper_opts.abs_pose_min_num_inliers = 15
            mapper_opts.abs_pose_min_inlier_ratio = 0.15
        incr_kwargs["options"] = i_opts

    maps_inc = incr_fn(**incr_kwargs)
    best_inc = _pick_best(maps_inc)
    if best_global is None:
        return best_inc
    if best_inc is None:
        return best_global
    return (
        best_inc
        if (int(best_inc.num_reg_images()), int(best_inc.num_points3D()))
        >= (int(best_global.num_reg_images()), int(best_global.num_points3D()))
        else best_global
    )


def align_monocular_keyframe_to_sparse(
    *,
    src_rgb: np.ndarray,
    xyz_world: np.ndarray,
    weights: np.ndarray,
    w2c: np.ndarray,
    intrinsics: CameraIntrinsics,
    geo_model: InferenceModel[np.ndarray, GeometryResult],
    geo_params: InferenceParams,
    splat_radius: int = 2,
) -> GeometryResult:
    """Infer monocular depth/normals for a keyframe and RANSAC-align them to sparse 3D points."""
    src_h, src_w = src_rgb.shape[:2]
    if geo_params.max_image_size > 0 and max(src_w, src_h) > geo_params.max_image_size:
        tw, th = compute_inference_size(src_w, src_h, geo_params.max_image_size)
        mono_in = cv2.resize(src_rgb, (tw, th), interpolation=cv2.INTER_AREA)
    else:
        mono_in = src_rgb

    mono = geo_model.run(mono_in)
    mh, mw = mono.shape
    ref_depth, ref_conf = project_sparse_points_to_reference_depth(
        xyz_world,
        weights,
        w2c,
        intrinsics,
        mw,
        mh,
        splat_radius=splat_radius,
    )
    try:
        aligned = align_geometry_to_reference(
            mono,
            ref_depth,
            intrinsics,
            reference_confidence=ref_conf,
            min_confidence=0.1,
        )
        geom = aligned.geometry
    except DepthAlignmentError:
        ref_depth_wide, ref_conf_wide = project_sparse_points_to_reference_depth(
            xyz_world,
            weights,
            w2c,
            intrinsics,
            mw,
            mh,
            splat_radius=max(4, splat_radius + 2),
        )
        try:
            aligned = align_geometry_to_reference(
                mono,
                ref_depth_wide,
                intrinsics,
                reference_confidence=ref_conf_wide,
                min_confidence=0.1,
            )
            geom = aligned.geometry
        except DepthAlignmentError:
            shared = (
                mono.mask.data
                & np.isfinite(mono.depth.data)
                & (mono.depth.data > 1e-4)
                & (ref_depth_wide > 1e-4)
            )
            if int(np.count_nonzero(shared)) < 1:
                raise
            ratio = float(
                np.median(
                    ref_depth_wide[shared].astype(np.float64)
                    / mono.depth.data[shared].astype(np.float64)
                )
            )
            scale = float(np.clip(ratio, 1e-3, 1e3)) if math.isfinite(ratio) else 1.0
            scaled_depth = DepthMap(
                np.where(mono.mask.data, mono.depth.data * scale, 0.0).astype(np.float32)
            )
            pts3 = intrinsics.unproject_depth(scaled_depth.data)
            from app.geometry.points import Points3D

            geom = GeometryResult(
                depth=scaled_depth,
                normals=mono.normals,
                points=Points3D(pts3),
                intrinsics=intrinsics,
                mask=mono.mask,
            )

    if geo_params.smooth_iterations > 0:
        geom = smooth_geometry(geom, iterations=geo_params.smooth_iterations)
    return geom


class ColmapReconstructor(VideoReconstructor):
    """COLMAP SfM camera pose reconstructor paired with RANSAC-aligned monocular keyframe depths."""

    backend_name = "colmap"

    def __init__(
        self,
        *,
        camera_model: str = "SIMPLE_PINHOLE",
        matcher_mode: ColmapMatcherMode = "auto",
        mapper_mode: ColmapMapperMode = "auto",
        vocab_tree_path: str = "",
        process_size: int = 960,
        max_keyframes: int = 0,
        min_track_length: int = 3,
        max_reproj_error_px: float = 2.0,
        sparse_splat_radius: int = 2,
        get_geometry_model: Callable[[], tuple[InferenceModel[np.ndarray, GeometryResult], InferenceParams]] | None = None,
        prepare_geometry_model: Callable[[object], None] | None = None,
    ) -> None:
        self.camera_model = camera_model
        self.matcher_mode: ColmapMatcherMode = matcher_mode
        self.mapper_mode: ColmapMapperMode = mapper_mode
        self.vocab_tree_path = vocab_tree_path
        self.process_size = max(320, int(process_size))
        self.max_keyframes = 0 if int(max_keyframes) <= 0 else max(2, int(max_keyframes))
        self.min_track_length = max(2, int(min_track_length))
        self.max_reproj_error_px = max(0.5, float(max_reproj_error_px))
        self.sparse_splat_radius = max(0, int(sparse_splat_radius))
        self.get_geometry_model = get_geometry_model
        self.prepare_geometry_model = prepare_geometry_model
        self.submap_size = 64
        self.submap_overlap = 0
        self.model_id = (
            f"pycolmap/{self.camera_model.lower()}-{self.matcher_mode}-{self.mapper_mode}"
            f"-t{self.min_track_length}-e{self.max_reproj_error_px:.1f}"
        )

    def _import_pycolmap(self) -> Any:
        try:
            import pycolmap

            return pycolmap
        except ImportError as exc:
            raise ModelUnavailableError(
                'PyCOLMAP is not installed. Install with: pip install "pycolmap>=3.11.0" or pip install -e ".[colmap]".'
            ) from exc

    def is_available(self) -> tuple[bool, str | None]:
        try:
            self._import_pycolmap()
        except ModelUnavailableError as exc:
            return False, str(exc)
        return True, None

    def unavailable_reason(self) -> str | None:
        ok, reason = self.is_available()
        return None if ok else reason

    def _resolve_geo(
        self,
    ) -> tuple[InferenceModel[np.ndarray, GeometryResult], InferenceParams]:
        if self.get_geometry_model is None:
            raise ModelUnavailableError(
                "No monocular geometry model configured for COLMAP RANSAC depth alignment."
            )
        return self.get_geometry_model()

    def _align_monocular_keyframe_to_sparse(
        self,
        *,
        src_rgb: np.ndarray,
        xyz_world: np.ndarray,
        weights: np.ndarray,
        w2c: np.ndarray,
        intrinsics: CameraIntrinsics,
        geo_model: InferenceModel[np.ndarray, GeometryResult],
        geo_params: InferenceParams,
    ) -> GeometryResult:
        return align_monocular_keyframe_to_sparse(
            src_rgb=src_rgb,
            xyz_world=xyz_world,
            weights=weights,
            w2c=w2c,
            intrinsics=intrinsics,
            geo_model=geo_model,
            geo_params=geo_params,
            splat_radius=self.sparse_splat_radius,
        )

    def _run_sfm_pipeline(
        self,
        pycolmap_mod: Any,
        frames: Sequence[tuple[int, float, np.ndarray]],
    ) -> Any:
        with tempfile.TemporaryDirectory(prefix="inkray_colmap_") as tmp_root:
            root = Path(tmp_root)
            img_dir = root / "images"
            sparse_dir = root / "sparse"
            img_dir.mkdir(parents=True, exist_ok=True)
            sparse_dir.mkdir(parents=True, exist_ok=True)
            db_path = root / "database.db"

            for k, (_f_idx, _ts, rgb) in enumerate(frames):
                h, w = rgb.shape[:2]
                if max(w, h) > self.process_size:
                    tw, th = compute_inference_size(w, h, self.process_size)
                    img_resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
                else:
                    img_resized = rgb
                bgr = cv2.cvtColor(img_resized, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(img_dir / f"frame_{k:06d}.png"), bgr)

            extract_fn = pycolmap_mod.extract_features
            reader_cls = getattr(pycolmap_mod, "ImageReaderOptions", None)
            if reader_cls is not None:
                reader_opts = reader_cls(camera_model=self.camera_model)
                extract_fn(
                    database_path=str(db_path),
                    image_path=str(img_dir),
                    camera_mode=pycolmap_mod.CameraMode.SINGLE,
                    reader_options=reader_opts,
                )
            else:
                extract_fn(
                    **_filter_kwargs_for_callable(
                        extract_fn,
                        {
                            "database_path": str(db_path),
                            "image_path": str(img_dir),
                            "camera_mode": pycolmap_mod.CameraMode.SINGLE,
                            "camera_model": self.camera_model,
                        },
                    )
                )

            _match_sift_database(
                pycolmap_mod,
                db_path,
                num_images=len(frames),
                matcher_mode=self.matcher_mode,
                vocab_tree_path=self.vocab_tree_path,
            )

            reconstruction = _run_colmap_mapper(
                pycolmap_mod,
                db_path,
                img_dir,
                sparse_dir,
                num_images=len(frames),
                mapper_mode=self.mapper_mode,
            )
            if reconstruction is None or int(reconstruction.num_reg_images()) < 2:
                raise ReconstructionError(
                    "COLMAP SfM could not register at least 2 keyframes (insufficient parallax or texture). Try selecting more frames with lateral camera motion or use VGGT."
                )
            return reconstruction

    def reconstruct_keyframes(
        self,
        video_id: str,
        frames: Sequence[tuple[int, float, np.ndarray]],
        *,
        reconstruction_id: str,
    ) -> VideoReconstructionResult:
        if not frames:
            raise ReconstructionError("No keyframes supplied for COLMAP reconstruction.")
        if self.max_keyframes > 0 and len(frames) > self.max_keyframes:
            raise ReconstructionError(
                f"COLMAP keyframe limit exceeded: got {len(frames)} keyframes, max allowed is {self.max_keyframes}."
            )

        pycolmap_mod = self._import_pycolmap()
        geo_model, geo_params = self._resolve_geo()

        reconstruction = self._run_sfm_pipeline(pycolmap_mod, frames)
        sparse_filtered = extract_filtered_sparse_points(
            reconstruction,
            min_track_length=self.min_track_length,
            max_reproj_error_px=self.max_reproj_error_px,
        )
        if len(sparse_filtered.xyz_world) < 4:
            raise ReconstructionError(
                "COLMAP reconstructed fewer than 4 valid sparse 3D points after track-length / reprojection filtering."
            )

        if self.prepare_geometry_model is not None:
            self.prepare_geometry_model(geo_model)

        image_by_name: dict[str, Any] = {}
        for img in reconstruction.images.values():
            has_pose = img.has_pose() if callable(getattr(img, "has_pose", True)) else bool(getattr(img, "has_pose", True))
            if has_pose:
                image_by_name[str(img.name)] = img

        keyframes_data: list[KeyframeReconstructionData] = []
        keyframe_poses: list[ReconstructionFramePose] = []
        target_map_size: tuple[int, int] | None = None

        for k, (frame_idx, ts_sec, src_rgb) in enumerate(frames):
            img_obj = image_by_name.get(f"frame_{k:06d}.png")
            if img_obj is None:
                continue

            src_h, src_w = src_rgb.shape[:2]
            cam_obj = reconstruction.cameras[img_obj.camera_id]
            intrinsics = extract_normalized_camera_intrinsics(cam_obj, src_w, src_h)
            c2w, w2c = extract_camera_world_matrices(img_obj)

            aligned_geom = self._align_monocular_keyframe_to_sparse(
                src_rgb=src_rgb,
                xyz_world=sparse_filtered.xyz_world,
                weights=sparse_filtered.weights,
                w2c=w2c,
                intrinsics=intrinsics,
                geo_model=geo_model,
                geo_params=geo_params,
            )

            depth_arr = np.where(
                aligned_geom.mask.data & np.isfinite(aligned_geom.depth.data),
                aligned_geom.depth.data,
                0.0,
            ).astype(np.float32)

            if target_map_size is None:
                target_map_size = (depth_arr.shape[1], depth_arr.shape[0])
            elif (depth_arr.shape[1], depth_arr.shape[0]) != target_map_size:
                depth_arr = cv2.resize(
                    depth_arr,
                    target_map_size,
                    interpolation=cv2.INTER_NEAREST,
                ).astype(np.float32)

            map_w, map_h = target_map_size
            conf_arr = np.where(depth_arr > 1e-4, 0.85, 0.0).astype(np.float32)
            rgb_crop = cv2.resize(src_rgb, (map_w, map_h), interpolation=cv2.INTER_AREA)
            points_world = unproject_depth_to_world(depth_arr, intrinsics, c2w)

            obs_count = int(sum(1 for p in getattr(img_obj, "points2D", ()) if p.has_point3D()))
            mean_pt_err = (
                float(np.mean(sparse_filtered.reproj_errors))
                if len(sparse_filtered.reproj_errors) > 0
                else None
            )

            keyframes_data.append(
                KeyframeReconstructionData(
                    frame_index=frame_idx,
                    timestamp_sec=ts_sec,
                    depth=np.ascontiguousarray(depth_arr, dtype=np.float32),
                    confidence=conf_arr,
                    points_world=points_world,
                    rgb=np.ascontiguousarray(rgb_crop, dtype=np.uint8),
                    intrinsics=intrinsics,
                    camera_to_world=c2w,
                    preprocess=PreprocessTransform(
                        source_width=src_w,
                        source_height=src_h,
                        model_width=map_w,
                        model_height=map_h,
                        crop_x1=0.0,
                        crop_y1=0.0,
                        crop_x2=float(map_w),
                        crop_y2=float(map_h),
                    ),
                )
            )
            keyframe_poses.append(
                ReconstructionFramePose(
                    frame_index=frame_idx,
                    timestamp_sec=ts_sec,
                    is_keyframe=True,
                    provenance="measured",
                    camera_to_world=c2w,
                    world_to_camera=w2c,
                    intrinsics=intrinsics,
                    confidence=0.9,
                    tracked_inliers=obs_count,
                    median_reprojection_error_px=mean_pt_err,
                )
            )

        if len(keyframes_data) < 2:
            raise ReconstructionError(
                "COLMAP reconstructed fewer than 2 keyframes after alignment."
            )

        from datetime import datetime, timezone

        map_w, map_h = target_map_size or (keyframes_data[0].depth.shape[1], keyframes_data[0].depth.shape[0])
        meta = VideoReconstructionMetadata(
            reconstruction_id=reconstruction_id,
            video_id=video_id,
            backend=self.backend_name,
            model_id=self.model_id,
            created_at_iso=datetime.now(timezone.utc).isoformat(),
            camera_convention="opencv",
            depth_convention="camera_z",
            scale_unit="arbitrary",
            point_count=0,
            map_width=map_w,
            map_height=map_h,
            keyframe_indices=tuple(kf.frame_index for kf in keyframes_data),
            poses=tuple(keyframe_poses),
            submap_count=1,
            loop_edge_count=0,
            ba_applied=True,
        )
        return VideoReconstructionResult(
            metadata=meta,
            keyframes=tuple(keyframes_data),
        )
