import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from app.geometry.intrinsics import CameraIntrinsics
from app.geometry.transforms import OPENCV_TO_THREEJS


def _orthonormalize_rotation(rot: np.ndarray) -> np.ndarray:
    mat = np.asarray(rot, dtype=np.float64)
    u, _s, vt = np.linalg.svd(mat)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def w2c_to_c2w(w2c: np.ndarray) -> np.ndarray:
    """Convert an OpenCV world-to-camera matrix (3x4 or 4x4) to a 4x4 camera-to-world SE(3) matrix."""
    arr = np.asarray(w2c, dtype=np.float64)
    rot = arr[:3, :3]
    if abs(np.linalg.det(rot) - 1.0) > 1e-4 or np.linalg.norm(rot.T @ rot - np.eye(3)) > 1e-4:
        rot = _orthonormalize_rotation(rot)
    trans = arr[:3, 3]
    rot_inv = rot.T
    center = -rot_inv @ trans
    out = np.eye(4, dtype=np.float32)
    out[:3, :3] = rot_inv.astype(np.float32)
    out[:3, 3] = center.astype(np.float32)
    return out


def c2w_to_w2c(c2w: np.ndarray) -> np.ndarray:
    """Convert a 4x4 camera-to-world SE(3) matrix to a 4x4 OpenCV world-to-camera matrix."""
    arr = np.asarray(c2w, dtype=np.float64)
    rot_c2w = arr[:3, :3]
    if abs(np.linalg.det(rot_c2w) - 1.0) > 1e-4:
        rot_c2w = _orthonormalize_rotation(rot_c2w)
    center = arr[:3, 3]
    rot_w2c = rot_c2w.T
    trans = -rot_w2c @ center
    out = np.eye(4, dtype=np.float32)
    out[:3, :3] = rot_w2c.astype(np.float32)
    out[:3, 3] = trans.astype(np.float32)
    return out


def camera_center_from_c2w(c2w: np.ndarray) -> np.ndarray:
    return np.asarray(c2w[:3, 3], dtype=np.float32)


def slerp_c2w_poses(
    pose_a: np.ndarray,
    pose_b: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Interpolate two 4x4 camera-to-world poses via rotation SLERP and world-center linear blend."""
    t = float(np.clip(alpha, 0.0, 1.0))
    if t <= 0.0:
        return np.asarray(pose_a, dtype=np.float32).copy()
    if t >= 1.0:
        return np.asarray(pose_b, dtype=np.float32).copy()

    r_a = _orthonormalize_rotation(pose_a[:3, :3])
    r_b = _orthonormalize_rotation(pose_b[:3, :3])
    rots = Rotation.from_matrix(np.stack([r_a, r_b], axis=0))
    slerp = Slerp([0.0, 1.0], rots)
    r_interp = slerp([t]).as_matrix()[0]

    c_a = np.asarray(pose_a[:3, 3], dtype=np.float64)
    c_b = np.asarray(pose_b[:3, 3], dtype=np.float64)
    c_interp = (1.0 - t) * c_a + t * c_b

    out = np.eye(4, dtype=np.float32)
    out[:3, :3] = r_interp.astype(np.float32)
    out[:3, 3] = c_interp.astype(np.float32)
    return out


def opencv_c2w_to_threejs(c2w: np.ndarray) -> np.ndarray:
    """Conjugate an OpenCV c2w matrix by diag(1, -1, -1) into Three.js camera-to-world (+Y up, -Z forward)."""
    flip = OPENCV_TO_THREEJS.astype(np.float64)
    arr = np.asarray(c2w, dtype=np.float64)
    out = np.eye(4, dtype=np.float32)
    out[:3, :3] = (flip @ arr[:3, :3] @ flip).astype(np.float32)
    out[:3, 3] = (flip @ arr[:3, 3]).astype(np.float32)
    return out


def map_model_intrinsics(
    k_model_px: np.ndarray,
    crop_x1: float,
    crop_y1: float,
    crop_x2: float,
    crop_y2: float,
) -> CameraIntrinsics:
    """Map padded model pixel intrinsics onto normalized CameraIntrinsics of the unpadded image."""
    crop_w = max(float(crop_x2 - crop_x1), 1.0)
    crop_h = max(float(crop_y2 - crop_y1), 1.0)
    k = np.asarray(k_model_px, dtype=np.float64)
    normalized = np.array(
        [
            [k[0, 0] / crop_w, k[0, 1] / crop_w, (k[0, 2] - crop_x1) / crop_w],
            [0.0, k[1, 1] / crop_h, (k[1, 2] - crop_y1) / crop_h],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return CameraIntrinsics(matrix=normalized)


def unproject_depth_to_world(
    depth: np.ndarray,
    intrinsics: CameraIntrinsics,
    camera_to_world: np.ndarray,
) -> np.ndarray:
    """Unproject an OpenCV camera-z depth map (H, W) into OpenCV world coordinates (H, W, 3)."""
    cam_points = intrinsics.unproject_depth(depth)
    flat = cam_points.reshape(-1, 3).astype(np.float64)
    rot = np.asarray(camera_to_world[:3, :3], dtype=np.float64)
    trans = np.asarray(camera_to_world[:3, 3], dtype=np.float64)
    world = (flat @ rot.T + trans).astype(np.float32)
    return world.reshape(depth.shape[0], depth.shape[1], 3)


def project_world_points(
    points_world: np.ndarray,
    world_to_camera: np.ndarray,
    intrinsics: CameraIntrinsics,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) OpenCV world points into pixel-center (u, v) coordinates and camera-Z depth."""
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    w2c = np.asarray(world_to_camera, dtype=np.float64)
    cam_pts = pts @ w2c[:3, :3].T + w2c[:3, 3]
    uv = intrinsics.project(cam_pts.astype(np.float32), width, height)
    return uv, cam_pts[:, 2].astype(np.float32)
