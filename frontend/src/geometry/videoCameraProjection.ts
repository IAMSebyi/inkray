import * as THREE from 'three';
import type { ReconstructionFramePose, VideoPlacementTracking } from '../types/video';
import type { Point2D, Size2D } from '../types/editor';
import {
  type ParsedIntrinsics,
  type Vec3Tuple,
  normalizedUvToRayOpenCV,
  parseNormalizedIntrinsics,
  projectOpenCvPointToImage,
  vecNormalize,
} from './geometryAccess';
import { opencvC2wToThreejsMatrix } from './cameraConventions';
import { PlaneFrame } from './planeFrame';

export function transformOpenCvPoint(
  point: readonly [number, number, number],
  matrix4x4: readonly (readonly number[])[],
): Vec3Tuple {
  const r0 = matrix4x4[0];
  const r1 = matrix4x4[1];
  const r2 = matrix4x4[2];
  const x = point[0];
  const y = point[1];
  const z = point[2];
  return [
    (r0?.[0] ?? 1) * x + (r0?.[1] ?? 0) * y + (r0?.[2] ?? 0) * z + (r0?.[3] ?? 0),
    (r1?.[0] ?? 0) * x + (r1?.[1] ?? 1) * y + (r1?.[2] ?? 0) * z + (r1?.[3] ?? 0),
    (r2?.[0] ?? 0) * x + (r2?.[1] ?? 0) * y + (r2?.[2] ?? 1) * z + (r2?.[3] ?? 0),
  ];
}

export function transformOpenCvVector(
  vec: readonly [number, number, number],
  matrix4x4: readonly (readonly number[])[],
): Vec3Tuple {
  const r0 = matrix4x4[0];
  const r1 = matrix4x4[1];
  const r2 = matrix4x4[2];
  const x = vec[0];
  const y = vec[1];
  const z = vec[2];
  const raw: Vec3Tuple = [
    (r0?.[0] ?? 1) * x + (r0?.[1] ?? 0) * y + (r0?.[2] ?? 0) * z,
    (r1?.[0] ?? 0) * x + (r1?.[1] ?? 1) * y + (r1?.[2] ?? 0) * z,
    (r2?.[0] ?? 0) * x + (r2?.[1] ?? 0) * y + (r2?.[2] ?? 1) * z,
  ];
  return vecNormalize(raw) ?? raw;
}

export function transformPlaneFrame(
  frame: PlaneFrame,
  matrix4x4: readonly (readonly number[])[],
): PlaneFrame {
  return new PlaneFrame(
    transformOpenCvPoint(frame.origin, matrix4x4),
    transformOpenCvVector(frame.normal, matrix4x4),
    transformOpenCvVector(frame.uAxis, matrix4x4),
    transformOpenCvVector(frame.vAxis, matrix4x4),
  );
}

export function projectWorldPointToImage(
  worldPoint: readonly [number, number, number],
  worldToCamera: readonly (readonly number[])[],
  intrinsics: ParsedIntrinsics,
  imageSize: Size2D,
): { point: Point2D; depth: number } | null {
  const camPt = transformOpenCvPoint(worldPoint, worldToCamera);
  if (!Number.isFinite(camPt[2]) || camPt[2] <= 1e-4) {
    return null;
  }
  const point = projectOpenCvPointToImage(camPt, intrinsics, imageSize);
  if (!point) {
    return null;
  }
  return { point, depth: camPt[2] };
}

export function unprojectNormalizedUvToWorld(
  normUv: Point2D,
  cameraZDepth: number,
  intrinsics: ParsedIntrinsics,
  cameraToWorld: readonly (readonly number[])[],
): Vec3Tuple {
  const ray = normalizedUvToRayOpenCV(normUv, intrinsics, false);
  const camPt: Vec3Tuple = [ray[0] * cameraZDepth, ray[1] * cameraZDepth, cameraZDepth];
  return transformOpenCvPoint(camPt, cameraToWorld);
}

/**
 * Build a Three.js generalized pinhole projection matrix matching OpenCV normalized
 * intrinsics (fx, fy, skew, cx, cy) across WebGL NDC [-1..1] with -Z camera forward.
 */
export function buildThreejsProjectionMatrix(
  intrinsicsMatrix: readonly (readonly number[])[],
  near: number,
  far: number,
): THREE.Matrix4 {
  const intr = parseNormalizedIntrinsics(intrinsicsMatrix as number[][]);
  const span = Math.max(far - near, 1e-4);
  const c = -(far + near) / span;
  const d = -(2 * far * near) / span;

  const proj = new THREE.Matrix4();
  proj.set(
    2 * intr.fx,
    -2 * intr.skew,
    1 - 2 * intr.cx,
    0,
    0,
    2 * intr.fy,
    2 * intr.cy - 1,
    0,
    0,
    0,
    c,
    d,
    0,
    0,
    -1,
    0,
  );
  return proj;
}

export function applyPoseToThreejsCamera(
  camera: THREE.PerspectiveCamera,
  pose: ReconstructionFramePose,
  near: number,
  far: number,
): void {
  camera.matrixAutoUpdate = false;
  camera.near = near;
  camera.far = far;
  camera.matrixWorld.copy(opencvC2wToThreejsMatrix(pose.camera_to_world));
  camera.matrixWorldInverse.copy(camera.matrixWorld).invert();
  camera.projectionMatrix.copy(buildThreejsProjectionMatrix(pose.intrinsics, near, far));
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}

function matrixRowsToThreeMat4(m: readonly (readonly number[])[]): THREE.Matrix4 {
  const out = new THREE.Matrix4();
  const r0 = m[0];
  const r1 = m[1];
  const r2 = m[2];
  out.set(
    r0?.[0] ?? 1,
    r0?.[1] ?? 0,
    r0?.[2] ?? 0,
    0,
    r1?.[0] ?? 0,
    r1?.[1] ?? 1,
    r1?.[2] ?? 0,
    0,
    r2?.[0] ?? 0,
    r2?.[1] ?? 0,
    r2?.[2] ?? 1,
    0,
    0,
    0,
    0,
    1,
  );
  return out;
}

function c2wFromQuaternionAndCenter(q: THREE.Quaternion, center: Vec3Tuple): number[][] {
  const rotMat = new THREE.Matrix4().makeRotationFromQuaternion(q);
  const e = rotMat.elements;
  return [
    [e[0], e[4], e[8], center[0]],
    [e[1], e[5], e[9], center[1]],
    [e[2], e[6], e[10], center[2]],
    [0, 0, 0, 1],
  ];
}

export function invertRigidMatrix4(c2w: readonly (readonly number[])[]): number[][] {
  const r0 = c2w[0];
  const r1 = c2w[1];
  const r2 = c2w[2];
  const tx = r0?.[3] ?? 0;
  const ty = r1?.[3] ?? 0;
  const tz = r2?.[3] ?? 0;

  const r00 = r0?.[0] ?? 1;
  const r01 = r0?.[1] ?? 0;
  const r02 = r0?.[2] ?? 0;
  const r10 = r1?.[0] ?? 0;
  const r11 = r1?.[1] ?? 1;
  const r12 = r1?.[2] ?? 0;
  const r20 = r2?.[0] ?? 0;
  const r21 = r2?.[1] ?? 0;
  const r22 = r2?.[2] ?? 1;

  return [
    [r00, r10, r20, -(r00 * tx + r10 * ty + r20 * tz)],
    [r01, r11, r21, -(r01 * tx + r11 * ty + r21 * tz)],
    [r02, r12, r22, -(r02 * tx + r12 * ty + r22 * tz)],
    [0, 0, 0, 1],
  ];
}

/**
 * Resolve pose at exact presentation timestamp using quaternion SLERP + camera-center lerp
 * between adjacent valid poses while snapping exactly on keyframe/frame timestamps.
 */
export function resolveFramePoseAtTime(
  poses: readonly ReconstructionFramePose[],
  timestampSec: number,
): ReconstructionFramePose | null {
  if (poses.length === 0) return null;
  const first = poses[0];
  const last = poses[poses.length - 1];
  if (!first || !last) return null;

  if (timestampSec <= first.timestamp_sec) return first;
  if (timestampSec >= last.timestamp_sec) return last;

  let lo = 0;
  let hi = poses.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    const item = poses[mid];
    if (item && item.timestamp_sec <= timestampSec) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  const a = poses[lo];
  const b = poses[hi];
  if (!a) return b ?? null;
  if (!b) return a;

  const dt = b.timestamp_sec - a.timestamp_sec;
  if (dt <= 1e-6 || Math.abs(timestampSec - a.timestamp_sec) <= 1e-4) {
    return a;
  }
  if (Math.abs(timestampSec - b.timestamp_sec) <= 1e-4) {
    return b;
  }

  const alpha = Math.max(0, Math.min(1, (timestampSec - a.timestamp_sec) / dt));
  if (a.provenance === 'invalid' || b.provenance === 'invalid') {
    return alpha < 0.5 ? a : b;
  }

  const qA = new THREE.Quaternion().setFromRotationMatrix(matrixRowsToThreeMat4(a.camera_to_world));
  const qB = new THREE.Quaternion().setFromRotationMatrix(matrixRowsToThreeMat4(b.camera_to_world));
  const qOut = new THREE.Quaternion().slerpQuaternions(qA, qB, alpha);

  const centerOut: Vec3Tuple = [
    (a.camera_to_world[0]?.[3] ?? 0) * (1 - alpha) + (b.camera_to_world[0]?.[3] ?? 0) * alpha,
    (a.camera_to_world[1]?.[3] ?? 0) * (1 - alpha) + (b.camera_to_world[1]?.[3] ?? 0) * alpha,
    (a.camera_to_world[2]?.[3] ?? 0) * (1 - alpha) + (b.camera_to_world[2]?.[3] ?? 0) * alpha,
  ];
  const c2w = c2wFromQuaternionAndCenter(qOut, centerOut);
  const w2c = invertRigidMatrix4(c2w);

  const intrinsics = a.intrinsics.map((row, r) =>
    row.map((val, c) => val * (1 - alpha) + (b.intrinsics[r]?.[c] ?? val) * alpha),
  );

  return {
    frame_index: alpha < 0.5 ? a.frame_index : b.frame_index,
    timestamp_sec: timestampSec,
    is_keyframe: false,
    provenance:
      a.provenance === 'measured' && b.provenance === 'measured' ? 'interpolated' : a.provenance,
    camera_to_world: c2w,
    world_to_camera: w2c,
    intrinsics,
    confidence: Math.min(a.confidence, b.confidence),
    tracked_inliers: 0,
    median_reprojection_error_px: null,
  };
}

/**
 * Convert a row-major 4x4 OpenCV homogeneous world transform into a Three.js Matrix4
 * via similarity conjugation F * M_cv * F where F = diag(1, -1, -1, 1).
 */
export function opencvMatrixToThreejs(mCv: readonly (readonly number[])[]): THREE.Matrix4 {
  const r0 = mCv[0];
  const r1 = mCv[1];
  const r2 = mCv[2];
  const r3 = mCv[3];
  const out = new THREE.Matrix4();
  out.set(
    r0?.[0] ?? 1,
    -(r0?.[1] ?? 0),
    -(r0?.[2] ?? 0),
    r0?.[3] ?? 0,
    -(r1?.[0] ?? 0),
    r1?.[1] ?? 1,
    r1?.[2] ?? 0,
    -(r1?.[3] ?? 0),
    -(r2?.[0] ?? 0),
    r2?.[1] ?? 0,
    r2?.[2] ?? 1,
    -(r2?.[3] ?? 0),
    r3?.[0] ?? 0,
    -(r3?.[1] ?? 0),
    -(r3?.[2] ?? 0),
    r3?.[3] ?? 1,
  );
  return out;
}

export function multiplyMatrix4RowMajor(
  a: readonly (readonly number[])[],
  b: readonly (readonly number[])[],
): number[][] {
  const out: number[][] = [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 1],
  ];
  for (let r = 0; r < 4; r++) {
    const aRow = a[r];
    const outRow = out[r];
    if (!aRow || !outRow) continue;
    for (let c = 0; c < 4; c++) {
      outRow[c] =
        (aRow[0] ?? 0) * (b[0]?.[c] ?? 0) +
        (aRow[1] ?? 0) * (b[1]?.[c] ?? 0) +
        (aRow[2] ?? 0) * (b[2]?.[c] ?? 0) +
        (aRow[3] ?? 0) * (b[3]?.[c] ?? 0);
    }
  }
  return out;
}

function flatEntryToMatrixRows(arr: Float32Array, entryIdx: number): number[][] {
  const base = entryIdx * 16;
  return [
    [arr[base] ?? 1, arr[base + 1] ?? 0, arr[base + 2] ?? 0, arr[base + 3] ?? 0],
    [arr[base + 4] ?? 0, arr[base + 5] ?? 1, arr[base + 6] ?? 0, arr[base + 7] ?? 0],
    [arr[base + 8] ?? 0, arr[base + 9] ?? 0, arr[base + 10] ?? 1, arr[base + 11] ?? 0],
    [arr[base + 12] ?? 0, arr[base + 13] ?? 0, arr[base + 14] ?? 0, arr[base + 15] ?? 1],
  ];
}

export function resolveTrackedOpenCvMatrixAtFrame(
  tracking: VideoPlacementTracking,
  frameFloat: number,
): number[][] | null {
  const { frameIndices, frameMatricesWorld } = tracking;
  const count = frameIndices.length;
  if (count === 0 || frameMatricesWorld.length < count * 16) return null;

  const firstFrame = frameIndices[0];
  const lastFrame = frameIndices[count - 1];
  if (firstFrame === undefined || lastFrame === undefined) return null;

  if (count === 1 || frameFloat <= firstFrame) {
    return flatEntryToMatrixRows(frameMatricesWorld, 0);
  }
  if (frameFloat >= lastFrame) {
    return flatEntryToMatrixRows(frameMatricesWorld, count - 1);
  }

  let lo = 0;
  let hi = count - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    const midFrame = frameIndices[mid];
    if (midFrame !== undefined && midFrame <= frameFloat) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  const fa = frameIndices[lo] ?? firstFrame;
  const fb = frameIndices[hi] ?? lastFrame;
  const span = fb - fa;
  if (span <= 1e-6 || Math.abs(frameFloat - fa) <= 1e-4) {
    return flatEntryToMatrixRows(frameMatricesWorld, lo);
  }
  if (Math.abs(frameFloat - fb) <= 1e-4) {
    return flatEntryToMatrixRows(frameMatricesWorld, hi);
  }

  const alpha = Math.max(0, Math.min(1, (frameFloat - fa) / span));
  const mA = flatEntryToMatrixRows(frameMatricesWorld, lo);
  const mB = flatEntryToMatrixRows(frameMatricesWorld, hi);
  const qA = new THREE.Quaternion().setFromRotationMatrix(matrixRowsToThreeMat4(mA));
  const qB = new THREE.Quaternion().setFromRotationMatrix(matrixRowsToThreeMat4(mB));
  const qOut = new THREE.Quaternion().slerpQuaternions(qA, qB, alpha);
  const centerOut: Vec3Tuple = [
    (mA[0]?.[3] ?? 0) * (1 - alpha) + (mB[0]?.[3] ?? 0) * alpha,
    (mA[1]?.[3] ?? 0) * (1 - alpha) + (mB[1]?.[3] ?? 0) * alpha,
    (mA[2]?.[3] ?? 0) * (1 - alpha) + (mB[2]?.[3] ?? 0) * alpha,
  ];
  return c2wFromQuaternionAndCenter(qOut, centerOut);
}

export function resolveFrameFloatAtTime(
  poses: readonly ReconstructionFramePose[],
  timestampSec: number,
): number {
  if (poses.length === 0) return 0;
  const first = poses[0];
  const last = poses[poses.length - 1];
  if (!first || !last) return 0;
  if (timestampSec <= first.timestamp_sec) return first.frame_index;
  if (timestampSec >= last.timestamp_sec) return last.frame_index;

  let lo = 0;
  let hi = poses.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    const item = poses[mid];
    if (item && item.timestamp_sec <= timestampSec) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const a = poses[lo];
  const b = poses[hi];
  if (!a) return b?.frame_index ?? 0;
  if (!b) return a.frame_index;
  const dt = b.timestamp_sec - a.timestamp_sec;
  if (dt <= 1e-6) return a.frame_index;
  const alpha = Math.max(0, Math.min(1, (timestampSec - a.timestamp_sec) / dt));
  return a.frame_index + (b.frame_index - a.frame_index) * alpha;
}

/** Map WebGL NDC (-1..+1, +Y top) to top-down DataTexture UVs (flipY=false, v=0 top). */
export function ndcToVideoTexUv(ndcX: number, ndcY: number): [number, number] {
  return [ndcX * 0.5 + 0.5, 0.5 - ndcY * 0.5];
}
