import * as THREE from 'three';
import { opencvPointToThreejs } from '../editor/pointCloudBuilder';
import type { ReconstructionFramePose, VideoPointCloudData } from '../types/video';

/** Convert row-major 4x4 OpenCV c2w matrix into Three.js Matrix4 (+Y up, -Z forward). */
export function opencvC2wToThreejsMatrix(c2w: readonly (readonly number[])[]): THREE.Matrix4 {
  const r0 = c2w[0];
  const r1 = c2w[1];
  const r2 = c2w[2];
  if (!r0 || !r1 || !r2 || r0.length < 4 || r1.length < 4 || r2.length < 4) {
    throw new Error('Invalid 4x4 camera_to_world pose matrix.');
  }

  const m = new THREE.Matrix4();
  m.set(
    r0[0] ?? 1,
    -(r0[1] ?? 0),
    -(r0[2] ?? 0),
    r0[3] ?? 0,
    -(r1[0] ?? 0),
    r1[1] ?? 1,
    r1[2] ?? 0,
    -(r1[3] ?? 0),
    -(r2[0] ?? 0),
    r2[1] ?? 0,
    r2[2] ?? 1,
    -(r2[3] ?? 0),
    0,
    0,
    0,
    1,
  );
  return m;
}

export function extractCameraPositionThreejs(
  c2w: readonly (readonly number[])[],
): [number, number, number] {
  const x = c2w[0]?.[3] ?? 0;
  const y = c2w[1]?.[3] ?? 0;
  const z = c2w[2]?.[3] ?? 0;
  return opencvPointToThreejs(x, y, z);
}

/** Build local camera frustum LineSegments positions in Three.js camera coords (-Z forward, +Y up). */
export function buildFrustumLineSegments(
  intrinsics: readonly (readonly number[])[],
  depth: number,
): Float32Array {
  const fx = Math.max(intrinsics[0]?.[0] ?? 0.9, 0.25);
  const fy = Math.max(intrinsics[1]?.[1] ?? 0.9, 0.25);
  const cx = intrinsics[0]?.[2] ?? 0.5;
  const cy = intrinsics[1]?.[2] ?? 0.5;

  const projectCorner = (u: number, v: number): [number, number, number] => [
    ((u - cx) / fx) * depth,
    -((v - cy) / fy) * depth,
    -depth,
  ];

  const tl = projectCorner(0, 0);
  const tr = projectCorner(1, 0);
  const br = projectCorner(1, 1);
  const bl = projectCorner(0, 1);

  const notchMidX = (tl[0] + tr[0]) * 0.5;
  const notchY = tl[1] + depth * 0.14;
  const notchZ = -depth;

  return new Float32Array([
    // Rays from apex to image corners
    0,
    0,
    0,
    tl[0],
    tl[1],
    tl[2],
    0,
    0,
    0,
    tr[0],
    tr[1],
    tr[2],
    0,
    0,
    0,
    br[0],
    br[1],
    br[2],
    0,
    0,
    0,
    bl[0],
    bl[1],
    bl[2],
    // Image plane rectangle
    tl[0],
    tl[1],
    tl[2],
    tr[0],
    tr[1],
    tr[2],
    tr[0],
    tr[1],
    tr[2],
    br[0],
    br[1],
    br[2],
    br[0],
    br[1],
    br[2],
    bl[0],
    bl[1],
    bl[2],
    bl[0],
    bl[1],
    bl[2],
    tl[0],
    tl[1],
    tl[2],
    // Top orientation triangle
    tl[0],
    tl[1],
    tl[2],
    notchMidX,
    notchY,
    notchZ,
    tr[0],
    tr[1],
    tr[2],
    notchMidX,
    notchY,
    notchZ,
  ]);
}

export interface FilteredReconstructionCloud {
  positions: Float32Array;
  colors: Float32Array;
  pointCount: number;
  center: [number, number, number];
  boundingRadius: number;
}

export function buildFilteredReconstructionCloud(
  pointCloud: VideoPointCloudData,
  minConfidence: number,
  poses?: readonly ReconstructionFramePose[],
): FilteredReconstructionCloud {
  const total = pointCloud.pointCount;
  const posScratch = new Float32Array(total * 3);
  const colScratch = new Float32Array(total * 3);

  let count = 0;
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;

  for (let i = 0; i < total; i++) {
    const conf = pointCloud.confidence[i] ?? 0;
    if (!Number.isFinite(conf) || conf < minConfidence) {
      continue;
    }

    const base = i * 3;
    const ox = pointCloud.points[base];
    const oy = pointCloud.points[base + 1];
    const oz = pointCloud.points[base + 2];
    if (
      ox === undefined ||
      oy === undefined ||
      oz === undefined ||
      !Number.isFinite(ox) ||
      !Number.isFinite(oy) ||
      !Number.isFinite(oz)
    ) {
      continue;
    }

    const [tx, ty, tz] = opencvPointToThreejs(ox, oy, oz);
    const out = count * 3;
    posScratch[out] = tx;
    posScratch[out + 1] = ty;
    posScratch[out + 2] = tz;

    colScratch[out] = (pointCloud.colors[base] ?? 0) / 255;
    colScratch[out + 1] = (pointCloud.colors[base + 1] ?? 0) / 255;
    colScratch[out + 2] = (pointCloud.colors[base + 2] ?? 0) / 255;

    if (tx < minX) minX = tx;
    if (ty < minY) minY = ty;
    if (tz < minZ) minZ = tz;
    if (tx > maxX) maxX = tx;
    if (ty > maxY) maxY = ty;
    if (tz > maxZ) maxZ = tz;
    count++;
  }

  if (poses) {
    for (const pose of poses) {
      if (pose.provenance === 'invalid') continue;
      const [cx, cy, cz] = extractCameraPositionThreejs(pose.camera_to_world);
      if (!Number.isFinite(cx) || !Number.isFinite(cy) || !Number.isFinite(cz)) continue;
      if (cx < minX) minX = cx;
      if (cy < minY) minY = cy;
      if (cz < minZ) minZ = cz;
      if (cx > maxX) maxX = cx;
      if (cy > maxY) maxY = cy;
      if (cz > maxZ) maxZ = cz;
    }
  }

  if (!Number.isFinite(minX)) {
    return {
      positions: new Float32Array(0),
      colors: new Float32Array(0),
      pointCount: 0,
      center: [0, 0, -2],
      boundingRadius: 1,
    };
  }

  const center: [number, number, number] = [
    (minX + maxX) * 0.5,
    (minY + maxY) * 0.5,
    (minZ + maxZ) * 0.5,
  ];
  const halfDiag = Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.5;

  return {
    positions: posScratch.subarray(0, count * 3),
    colors: colScratch.subarray(0, count * 3),
    pointCount: count,
    center,
    boundingRadius: Math.max(halfDiag, 0.25),
  };
}

export function findNearestKeyframeIndex(
  frameIndex: number,
  keyframeIndices: readonly number[],
): number | null {
  if (keyframeIndices.length === 0) return null;
  let best = keyframeIndices[0] ?? 0;
  let bestDist = Math.abs(frameIndex - best);
  for (const kf of keyframeIndices) {
    const dist = Math.abs(frameIndex - kf);
    if (dist < bestDist) {
      best = kf;
      bestDist = dist;
    }
  }
  return best;
}
