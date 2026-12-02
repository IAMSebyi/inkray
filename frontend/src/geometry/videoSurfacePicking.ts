import type { Point2D, Size2D } from '../types/editor';
import type {
  ReconstructionFramePose,
  VideoCurvedPatchMesh,
  VideoKeyframeGeometry,
  VideoReconstructionMetadata,
  VideoSurfaceAnchor,
} from '../types/video';
import { clamp } from '../editor/viewportTransforms';
import {
  collectLocalContinuousPatch,
  fitPlaneOnPointList,
  isPlanarPatch,
} from './autoSurfaceAnchor';
import {
  vecCross,
  vecDot,
  vecNormalize,
  parseNormalizedIntrinsics,
  projectOpenCvPointToImage,
  type GeometryInput,
  type Vec3Tuple,
} from './geometryAccess';
import { PlaneFrame } from './planeFrame';
import { getSurfaceGridIndex, pickSurfaceHit } from './surfacePicking';
import {
  transformOpenCvPoint,
  transformOpenCvVector,
  transformPlaneFrame,
} from './videoCameraProjection';

const MIN_PICK_CONFIDENCE = 0.15;
const MAX_KEYFRAME_TEMPORAL_GAP_SEC = 3.0;
const CURVED_GRID_SIZE = 19;

export interface VideoFrameGeometryView {
  frameIndex: number;
  isDirectKeyframe: boolean;
  sourceKeyframesUsed: number[];
  pose: ReconstructionFramePose;
  geometry: GeometryInput;
  confidence: Float32Array;
}

export type FrameGeometryViewOutcome =
  { ok: true; view: VideoFrameGeometryView } | { ok: false; reason: string };

export interface VideoSurfacePreview {
  valid: boolean;
  imagePoint: Point2D;
  point3DWorld: Vec3Tuple | null;
  normalWorld: Vec3Tuple | null;
  confidence: number;
  isCurvedCandidate: boolean;
  ellipsePointsImage: Point2D[] | null;
  reason?: string;
}

export type VideoSurfacePickOutcome =
  { ok: true; anchor: VideoSurfaceAnchor } | { ok: false; reason: string };

function deriveCameraSpaceNormals(
  points: Float32Array,
  mask: Uint8Array,
  width: number,
  height: number,
): Float32Array {
  const normals = new Float32Array(width * height * 3);
  for (let row = 0; row < height; row++) {
    for (let col = 0; col < width; col++) {
      const idx = row * width + col;
      if (mask[idx] === 0) continue;

      const cLeft = col > 0 ? idx - 1 : idx;
      const cRight = col + 1 < width ? idx + 1 : idx;
      const rUp = row > 0 ? idx - width : idx;
      const rDown = row + 1 < height ? idx + width : idx;

      const leftIdx = mask[cLeft] === 1 ? cLeft : idx;
      const rightIdx = mask[cRight] === 1 ? cRight : idx;
      const upIdx = mask[rUp] === 1 ? rUp : idx;
      const downIdx = mask[rDown] === 1 ? rDown : idx;

      if (leftIdx === rightIdx || upIdx === downIdx) {
        const z = points[idx * 3 + 2] ?? 1;
        const n = vecNormalize([-(points[idx * 3] ?? 0), -(points[idx * 3 + 1] ?? 0), -z]) ?? [
          0, 0, -1,
        ];
        normals[idx * 3] = n[0];
        normals[idx * 3 + 1] = n[1];
        normals[idx * 3 + 2] = n[2];
        continue;
      }

      const dX: Vec3Tuple = [
        (points[rightIdx * 3] ?? 0) - (points[leftIdx * 3] ?? 0),
        (points[rightIdx * 3 + 1] ?? 0) - (points[leftIdx * 3 + 1] ?? 0),
        (points[rightIdx * 3 + 2] ?? 0) - (points[leftIdx * 3 + 2] ?? 0),
      ];
      const dY: Vec3Tuple = [
        (points[downIdx * 3] ?? 0) - (points[upIdx * 3] ?? 0),
        (points[downIdx * 3 + 1] ?? 0) - (points[upIdx * 3 + 1] ?? 0),
        (points[downIdx * 3 + 2] ?? 0) - (points[upIdx * 3 + 2] ?? 0),
      ];
      // Check against relative depth jump before accepting cross product.
      const centerZ = Math.max(0.05, points[idx * 3 + 2] ?? 1);
      if (Math.abs(dX[2]) > centerZ * 0.25 || Math.abs(dY[2]) > centerZ * 0.25) {
        normals[idx * 3] = 0;
        normals[idx * 3 + 1] = 0;
        normals[idx * 3 + 2] = -1;
        continue;
      }
      let n = vecNormalize(vecCross(dY, dX)) ?? [0, 0, -1];
      const toCam: Vec3Tuple = [
        -(points[idx * 3] ?? 0),
        -(points[idx * 3 + 1] ?? 0),
        -(points[idx * 3 + 2] ?? 1),
      ];
      if (vecDot(n, toCam) < 0) {
        n = [-n[0], -n[1], -n[2]];
      }
      normals[idx * 3] = n[0];
      normals[idx * 3 + 1] = n[1];
      normals[idx * 3 + 2] = n[2];
    }
  }
  return normals;
}

function buildDirectKeyframeGeometry(
  kfGeom: VideoKeyframeGeometry,
  pose: ReconstructionFramePose,
  minConfidence: number,
): VideoFrameGeometryView {
  const { width, height } = kfGeom;
  const total = width * height;
  const camPoints = new Float32Array(total * 3);
  const camDepth = new Float32Array(total);
  const mask = new Uint8Array(total);
  const confOut = new Float32Array(total);

  for (let i = 0; i < total; i++) {
    const c = kfGeom.confidence[i] ?? 0;
    const d = kfGeom.depth[i] ?? 0;
    confOut[i] = c;
    if (!Number.isFinite(c) || c < minConfidence || !Number.isFinite(d) || d <= 1e-4) {
      continue;
    }
    const base = i * 3;
    const wx = kfGeom.pointsWorld[base];
    const wy = kfGeom.pointsWorld[base + 1];
    const wz = kfGeom.pointsWorld[base + 2];
    if (wx === undefined || wy === undefined || wz === undefined || !Number.isFinite(wx)) {
      continue;
    }
    const camPt = transformOpenCvPoint([wx, wy, wz], pose.world_to_camera);
    if (!Number.isFinite(camPt[2]) || camPt[2] <= 1e-4) {
      continue;
    }
    camPoints[base] = camPt[0];
    camPoints[base + 1] = camPt[1];
    camPoints[base + 2] = camPt[2];
    camDepth[i] = camPt[2];
    mask[i] = 1;
  }

  const normals = deriveCameraSpaceNormals(camPoints, mask, width, height);
  return {
    frameIndex: kfGeom.frameIndex,
    isDirectKeyframe: true,
    sourceKeyframesUsed: [kfGeom.frameIndex],
    pose,
    confidence: confOut,
    geometry: {
      metadata: {
        inference_width: width,
        inference_height: height,
        intrinsics: pose.intrinsics,
      },
      depth: camDepth,
      points: camPoints,
      mask,
      normals,
    },
  };
}

/**
 * Reproject temporally adjacent keyframe geometry into a non-keyframe camera view using
 * a front-most Z-buffer with a single conservative gap-fill pass so foreground objects
 * win cleanly and unsupported disoccluded gaps stay empty.
 */
function reprojectNearbyKeyframesToFrame(
  frameIndex: number,
  pose: ReconstructionFramePose,
  nearbyKeyframes: readonly VideoKeyframeGeometry[],
  minConfidence: number,
): VideoFrameGeometryView | null {
  const first = nearbyKeyframes[0];
  if (!first) return null;

  const width = first.width;
  const height = first.height;
  const total = width * height;
  const intr = parseNormalizedIntrinsics(pose.intrinsics);

  const depthBuf = new Float32Array(total).fill(Number.POSITIVE_INFINITY);
  const camPoints = new Float32Array(total * 3);
  const confBuf = new Float32Array(total);
  const mask = new Uint8Array(total);
  const mapSize: Size2D = { width, height };
  let projectedCount = 0;

  for (const kf of nearbyKeyframes) {
    const kfTotal = kf.width * kf.height;
    for (let i = 0; i < kfTotal; i++) {
      const c = kf.confidence[i] ?? 0;
      const d = kf.depth[i] ?? 0;
      if (!Number.isFinite(c) || c < minConfidence || !Number.isFinite(d) || d <= 1e-4) {
        continue;
      }
      const base = i * 3;
      const wx = kf.pointsWorld[base];
      const wy = kf.pointsWorld[base + 1];
      const wz = kf.pointsWorld[base + 2];
      if (wx === undefined || wy === undefined || wz === undefined || !Number.isFinite(wx)) {
        continue;
      }
      const camPt = transformOpenCvPoint([wx, wy, wz], pose.world_to_camera);
      if (!Number.isFinite(camPt[2]) || camPt[2] <= 0.05) {
        continue;
      }
      const imgPt = projectOpenCvPointToImage(camPt, intr, mapSize);
      if (!imgPt) continue;
      const col = Math.round(imgPt.x - 0.5);
      const row = Math.round(imgPt.y - 0.5);
      if (col < 0 || col >= width || row < 0 || row >= height) continue;

      const outIdx = row * width + col;
      if (camPt[2] < (depthBuf[outIdx] ?? Infinity)) {
        if (mask[outIdx] === 0) projectedCount++;
        depthBuf[outIdx] = camPt[2];
        camPoints[outIdx * 3] = camPt[0];
        camPoints[outIdx * 3 + 1] = camPt[1];
        camPoints[outIdx * 3 + 2] = camPt[2];
        confBuf[outIdx] = c;
        mask[outIdx] = 1;
      }
    }
  }

  if (projectedCount < 20) {
    return null;
  }

  // Fill isolated 1-pixel sparse gaps when >= 3 cardinal neighbors agree cleanly in depth.
  const filledMask = mask.slice();
  const filledDepth = depthBuf.slice();
  const filledPoints = camPoints.slice();
  const filledConf = confBuf.slice();

  for (let row = 1; row < height - 1; row++) {
    for (let col = 1; col < width - 1; col++) {
      const idx = row * width + col;
      if (mask[idx] === 1) continue;

      const neighbors = [idx - 1, idx + 1, idx - width, idx + width];
      let validCount = 0;
      let sumZ = 0;
      let minZ = Infinity;
      let maxZ = 0;
      let sx = 0;
      let sy = 0;
      let sc = 0;

      for (const nIdx of neighbors) {
        if (mask[nIdx] !== 1) continue;
        const nz = depthBuf[nIdx] ?? 0;
        validCount++;
        sumZ += nz;
        if (nz < minZ) minZ = nz;
        if (nz > maxZ) maxZ = nz;
        sx += camPoints[nIdx * 3] ?? 0;
        sy += camPoints[nIdx * 3 + 1] ?? 0;
        sc += confBuf[nIdx] ?? 0;
      }

      if (validCount >= 3 && maxZ - minZ <= 0.06 * minZ) {
        filledMask[idx] = 1;
        filledDepth[idx] = sumZ / validCount;
        filledPoints[idx * 3] = sx / validCount;
        filledPoints[idx * 3 + 1] = sy / validCount;
        filledPoints[idx * 3 + 2] = sumZ / validCount;
        filledConf[idx] = sc / validCount;
      }
    }
  }

  for (let i = 0; i < total; i++) {
    if (filledMask[i] === 0) {
      filledDepth[i] = 0;
    }
  }

  const normals = deriveCameraSpaceNormals(filledPoints, filledMask, width, height);
  return {
    frameIndex,
    isDirectKeyframe: false,
    sourceKeyframesUsed: nearbyKeyframes.map((k) => k.frameIndex),
    pose,
    confidence: filledConf,
    geometry: {
      metadata: {
        inference_width: width,
        inference_height: height,
        intrinsics: pose.intrinsics,
      },
      depth: filledDepth,
      points: filledPoints,
      mask: filledMask,
      normals,
    },
  };
}

export function buildVideoFrameGeometryView(params: {
  reconstruction: VideoReconstructionMetadata;
  frameIndex: number;
  keyframeGeometries: Record<number, VideoKeyframeGeometry>;
  maxTemporalGapSec?: number;
  minConfidence?: number;
}): FrameGeometryViewOutcome {
  const {
    reconstruction,
    frameIndex,
    keyframeGeometries,
    maxTemporalGapSec = MAX_KEYFRAME_TEMPORAL_GAP_SEC,
    minConfidence = MIN_PICK_CONFIDENCE,
  } = params;

  const pose =
    reconstruction.poses.find((p) => p.frame_index === frameIndex) ??
    reconstruction.poses[frameIndex];
  if (!pose) {
    return {
      ok: false,
      reason: `Frame ${frameIndex + 1} has no pose in this reconstruction.`,
    };
  }
  if (pose.provenance === 'invalid') {
    return {
      ok: false,
      reason: `Camera pose at frame ${frameIndex + 1} is invalid. Scrub to a tracked or keyframe frame.`,
    };
  }

  const direct = keyframeGeometries[frameIndex];
  if (direct && direct.reconstructionId === reconstruction.reconstruction_id) {
    return {
      ok: true,
      view: buildDirectKeyframeGeometry(direct, pose, minConfidence),
    };
  }

  const poseByKf = new Map<number, ReconstructionFramePose>();
  for (const p of reconstruction.poses) {
    poseByKf.set(p.frame_index, p);
  }

  const candidates = Object.values(keyframeGeometries)
    .filter((kf) => kf.reconstructionId === reconstruction.reconstruction_id)
    .map((kf) => {
      const kfPose = poseByKf.get(kf.frameIndex);
      const dt = kfPose ? Math.abs(kfPose.timestamp_sec - pose.timestamp_sec) : Infinity;
      return { kf, dt };
    })
    .filter((item) => item.dt <= maxTemporalGapSec)
    .sort((a, b) => a.dt - b.dt)
    .slice(0, 2)
    .map((item) => item.kf);

  if (candidates.length === 0) {
    return {
      ok: false,
      reason: `No nearby reconstructed keyframe within ${maxTemporalGapSec.toFixed(1)}s of frame ${frameIndex + 1}.`,
    };
  }

  const view = reprojectNearbyKeyframesToFrame(frameIndex, pose, candidates, minConfidence);
  if (!view) {
    return {
      ok: false,
      reason: `Nearby keyframes do not overlap frame ${frameIndex + 1} sufficiently for surface picking.`,
    };
  }

  return { ok: true, view };
}

function buildCurvedPatchMeshWorld(params: {
  worldFrame: PlaneFrame;
  patchIndices: readonly number[];
  geometry: GeometryInput;
  cameraToWorld: readonly (readonly number[])[];
  patchSpan: number;
}): VideoCurvedPatchMesh | null {
  const { worldFrame, patchIndices, geometry, cameraToWorld, patchSpan } = params;
  const halfExtent = clamp(patchSpan * 0.85, 0.08, 3.0);
  const cols = CURVED_GRID_SIZE;
  const rows = CURVED_GRID_SIZE;
  const minU = -halfExtent;
  const maxU = halfExtent;
  const minV = -halfExtent;
  const maxV = halfExtent;

  const sampleUV: Array<{ u: number; v: number; pW: Vec3Tuple; nW: Vec3Tuple }> = [];
  for (const idx of patchIndices) {
    const base = idx * 3;
    const cx = geometry.points[base];
    const cy = geometry.points[base + 1];
    const cz = geometry.points[base + 2];
    if (cx === undefined || cy === undefined || cz === undefined || !Number.isFinite(cz)) continue;

    const pW = transformOpenCvPoint([cx, cy, cz], cameraToWorld);
    const local = worldFrame.worldToLocal(pW);
    if (
      local[0] < minU * 1.2 ||
      local[0] > maxU * 1.2 ||
      local[1] < minV * 1.2 ||
      local[1] > maxV * 1.2
    ) {
      continue;
    }
    const nx = geometry.normals?.[base] ?? 0;
    const ny = geometry.normals?.[base + 1] ?? 0;
    const nz = geometry.normals?.[base + 2] ?? -1;
    const nW = transformOpenCvVector([nx, ny, nz], cameraToWorld);
    sampleUV.push({ u: local[0], v: local[1], pW, nW });
  }

  if (sampleUV.length < 8) {
    return null;
  }

  const pointsWorld = new Float32Array(cols * rows * 3);
  const normalsWorld = new Float32Array(cols * rows * 3);
  const cellRadius = (halfExtent * 2) / Math.max(1, cols - 1);
  const supportSq = Math.pow(cellRadius * 2.4, 2);
  let validCells = 0;

  for (let r = 0; r < rows; r++) {
    const v = minV + (r / (rows - 1)) * (maxV - minV);
    for (let c = 0; c < cols; c++) {
      const u = minU + (c / (cols - 1)) * (maxU - minU);
      let wSum = 0;
      let px = 0;
      let py = 0;
      let pz = 0;
      let nx = 0;
      let ny = 0;
      let nz = 0;

      for (const s of sampleUV) {
        const du = s.u - u;
        const dv = s.v - v;
        const dSq = du * du + dv * dv;
        if (dSq > supportSq) continue;
        const w = 1 / (dSq + cellRadius * cellRadius * 0.25);
        wSum += w;
        px += s.pW[0] * w;
        py += s.pW[1] * w;
        pz += s.pW[2] * w;
        nx += s.nW[0] * w;
        ny += s.nW[1] * w;
        nz += s.nW[2] * w;
      }

      const out = (r * cols + c) * 3;
      if (wSum > 0) {
        const unitN = vecNormalize([nx / wSum, ny / wSum, nz / wSum]) ?? worldFrame.normal;
        pointsWorld[out] = px / wSum;
        pointsWorld[out + 1] = py / wSum;
        pointsWorld[out + 2] = pz / wSum;
        normalsWorld[out] = unitN[0];
        normalsWorld[out + 1] = unitN[1];
        normalsWorld[out + 2] = unitN[2];
        validCells++;
      } else {
        const fallbackPt = worldFrame.localToWorld(u, v);
        pointsWorld[out] = fallbackPt[0];
        pointsWorld[out + 1] = fallbackPt[1];
        pointsWorld[out + 2] = fallbackPt[2];
        normalsWorld[out] = worldFrame.normal[0];
        normalsWorld[out + 1] = worldFrame.normal[1];
        normalsWorld[out + 2] = worldFrame.normal[2];
      }
    }
  }

  if (validCells < 6) {
    return null;
  }

  return { cols, rows, minU, maxU, minV, maxV, pointsWorld, normalsWorld };
}

export function previewVideoSurfaceAtPoint(params: {
  frameView: VideoFrameGeometryView;
  imagePoint: Point2D;
  videoSize: Size2D;
}): VideoSurfacePreview {
  const { frameView, imagePoint, videoSize } = params;
  const hit = pickSurfaceHit(frameView.geometry, imagePoint, videoSize);
  if (!hit.valid || !hit.pixel || !hit.point3D || !hit.depth) {
    return {
      valid: false,
      imagePoint,
      point3DWorld: null,
      normalWorld: null,
      confidence: 0,
      isCurvedCandidate: false,
      ellipsePointsImage: null,
      reason: 'No valid depth at cursor.',
    };
  }

  const mapW = frameView.geometry.metadata.inference_width;
  const conf = frameView.confidence[hit.pixel.y * mapW + hit.pixel.x] ?? 0;
  if (conf < MIN_PICK_CONFIDENCE) {
    return {
      valid: false,
      imagePoint,
      point3DWorld: null,
      normalWorld: null,
      confidence: conf,
      isCurvedCandidate: false,
      ellipsePointsImage: null,
      reason: 'Low reconstruction confidence.',
    };
  }

  const gridIndex = getSurfaceGridIndex(frameView.geometry);
  const windowRadius = clamp(Math.round(Math.min(mapW, gridIndex.height) * 0.08), 5, 32);
  const patchIndices = collectLocalContinuousPatch(
    gridIndex,
    hit.pixel.x,
    hit.pixel.y,
    windowRadius,
  );
  if (patchIndices.length < 4) {
    return {
      valid: false,
      imagePoint,
      point3DWorld: null,
      normalWorld: null,
      confidence: conf,
      isCurvedCandidate: false,
      ellipsePointsImage: null,
      reason: 'Disconnected or edge geometry.',
    };
  }

  const fit = fitPlaneOnPointList(
    frameView.geometry.points,
    patchIndices,
    frameView.geometry.normals,
    hit.point3D,
  );
  const camNormal = fit?.plane.normal ?? hit.normal ?? [0, 0, -1];
  const worldNormal = transformOpenCvVector(camNormal, frameView.pose.camera_to_world);
  const worldPt = transformOpenCvPoint(hit.point3D, frameView.pose.camera_to_world);

  const intr = parseNormalizedIntrinsics(frameView.geometry.metadata.intrinsics);
  const previewFrame = PlaneFrame.fromPlane(
    { origin: hit.point3D, normal: camNormal },
    hit.point3D,
  );
  const ringRadiusWorld = Math.max(0.02, (hit.depth / intr.fx) * 0.04);
  const ring: Point2D[] = [];
  for (let i = 0; i < 20; i++) {
    const a = (i / 20) * Math.PI * 2;
    const ptCam = previewFrame.localToWorld(
      Math.cos(a) * ringRadiusWorld,
      Math.sin(a) * ringRadiusWorld,
    );
    const proj = ptCam[2] > 0.05 ? projectOpenCvPointToImage(ptCam, intr, videoSize) : null;
    if (proj) ring.push(proj);
  }

  const isCurvedCandidate =
    fit !== null && fit.patchSpan > 1e-6 && !isPlanarPatch(fit, hit.depth, true);

  return {
    valid: true,
    imagePoint,
    point3DWorld: worldPt,
    normalWorld: worldNormal,
    confidence: conf,
    isCurvedCandidate,
    ellipsePointsImage: ring.length >= 6 ? ring : null,
  };
}

export function pickVideoSurfaceAnchor(params: {
  reconstructionId: string;
  frameView: VideoFrameGeometryView;
  imagePoint: Point2D;
  videoSize: Size2D;
}): VideoSurfacePickOutcome {
  const { reconstructionId, frameView, imagePoint, videoSize } = params;
  const { pose, geometry } = frameView;
  if (pose.provenance === 'invalid') {
    return {
      ok: false,
      reason: `Frame ${frameView.frameIndex + 1} has an invalid camera pose.`,
    };
  }

  const hit = pickSurfaceHit(geometry, imagePoint, videoSize);
  if (!hit.valid || !hit.pixel || !hit.point3D || !hit.depth) {
    return {
      ok: false,
      reason: frameView.isDirectKeyframe
        ? 'No reconstructed surface depth at the clicked pixel.'
        : `No reprojected keyframe surface depth covers this area at frame ${frameView.frameIndex + 1}. Try clicking a visible object or scrubbing closer to a keyframe.`,
    };
  }

  const infW = geometry.metadata.inference_width;
  const infH = geometry.metadata.inference_height;
  const seedConf = frameView.confidence[hit.pixel.y * infW + hit.pixel.x] ?? 0;
  if (seedConf < MIN_PICK_CONFIDENCE) {
    return {
      ok: false,
      reason:
        'Selected region has low reconstruction confidence; choose a clearer textured surface.',
    };
  }

  const gridIndex = getSurfaceGridIndex(geometry);
  const windowRadius = clamp(Math.round(Math.min(infW, infH) * 0.14), 8, 64);
  const patchIndices = collectLocalContinuousPatch(
    gridIndex,
    hit.pixel.x,
    hit.pixel.y,
    windowRadius,
  );
  if (patchIndices.length < 6) {
    return {
      ok: false,
      reason: 'Surface neighborhood is too small or fragmented for reliable artwork anchoring.',
    };
  }

  const fit = fitPlaneOnPointList(geometry.points, patchIndices, geometry.normals, hit.point3D);
  if (!fit || fit.patchSpan <= 1e-6) {
    return {
      ok: false,
      reason: 'Could not estimate a stable local surface frame from nearby depth samples.',
    };
  }

  const viewDir = vecNormalize(hit.point3D) ?? [0, 0, 1];
  if (Math.abs(vecDot(fit.plane.normal, viewDir)) < 0.1) {
    return {
      ok: false,
      reason: 'Surface is at an extreme grazing angle; click more directly on the face.',
    };
  }

  const camFrame = PlaneFrame.fromPlane(fit.plane, hit.point3D);
  const worldFrame = transformPlaneFrame(camFrame, pose.camera_to_world);
  const worldPosition = worldFrame.origin;
  const worldNormal = worldFrame.normal;

  let confSum = 0;
  for (const idx of patchIndices) {
    confSum += frameView.confidence[idx] ?? 0;
  }
  const patchConf = confSum / patchIndices.length;

  const intr = parseNormalizedIntrinsics(pose.intrinsics);
  const baseWidthWorld = Math.max(1e-4, (hit.depth / intr.fx) * 0.24);

  const isPlanar =
    isPlanarPatch(fit, hit.depth, geometry.normals !== null) &&
    fit.rmsError / fit.patchSpan <= 0.03;

  let kind: 'planar' | 'curved' = isPlanar ? 'planar' : 'curved';
  let curvedPatch: VideoCurvedPatchMesh | null = null;
  if (kind === 'curved') {
    curvedPatch = buildCurvedPatchMeshWorld({
      worldFrame,
      patchIndices,
      geometry,
      cameraToWorld: pose.camera_to_world,
      patchSpan: fit.patchSpan,
    });
    if (!curvedPatch) {
      // Allow bounded planar fallback only when RMS error stays modest relative to camera depth.
      if (fit.rmsError <= 0.04 * hit.depth) {
        kind = 'planar';
      } else {
        return {
          ok: false,
          reason: 'Surface geometry around this point is too irregular for reliable 3D placement.',
        };
      }
    }
  }

  return {
    ok: true,
    anchor: {
      reconstructionId,
      referenceFrameIndex: frameView.frameIndex,
      referenceTimestampSec: pose.timestamp_sec,
      sourceImagePoint: imagePoint,
      worldPosition,
      worldNormal,
      frame: worldFrame,
      kind,
      curvedPatch,
      rmsError: fit.rmsError,
      confidence: patchConf,
      localOffsetU: 0,
      localOffsetV: 0,
      baseWidthWorld,
      baseHeightWorld: baseWidthWorld,
      occlusionEnabled: true,
    },
  };
}

export function computeWorldPositionForAnchor(
  anchor: VideoSurfaceAnchor,
  localU = anchor.localOffsetU,
  localV = anchor.localOffsetV,
): { position: Vec3Tuple; normal: Vec3Tuple } {
  if (anchor.kind === 'curved' && anchor.curvedPatch) {
    const p = anchor.curvedPatch;
    const nu = clamp((localU - p.minU) / Math.max(1e-6, p.maxU - p.minU), 0, 1) * (p.cols - 1);
    const nv = clamp((localV - p.minV) / Math.max(1e-6, p.maxV - p.minV), 0, 1) * (p.rows - 1);
    const c0 = Math.min(p.cols - 2, Math.floor(nu));
    const r0 = Math.min(p.rows - 2, Math.floor(nv));
    const tx = nu - c0;
    const ty = nv - r0;

    const readVec = (arr: Float32Array, row: number, col: number): Vec3Tuple => {
      const b = (row * p.cols + col) * 3;
      return [arr[b] ?? 0, arr[b + 1] ?? 0, arr[b + 2] ?? 0];
    };
    const bilerp = (arr: Float32Array): Vec3Tuple => {
      const a00 = readVec(arr, r0, c0);
      const a10 = readVec(arr, r0, c0 + 1);
      const a01 = readVec(arr, r0 + 1, c0);
      const a11 = readVec(arr, r0 + 1, c0 + 1);
      const w00 = (1 - tx) * (1 - ty);
      const w10 = tx * (1 - ty);
      const w01 = (1 - tx) * ty;
      const w11 = tx * ty;
      return [
        a00[0] * w00 + a10[0] * w10 + a01[0] * w01 + a11[0] * w11,
        a00[1] * w00 + a10[1] * w10 + a01[1] * w01 + a11[1] * w11,
        a00[2] * w00 + a10[2] * w10 + a01[2] * w01 + a11[2] * w11,
      ];
    };

    const pos = bilerp(p.pointsWorld);
    const norm = vecNormalize(bilerp(p.normalsWorld)) ?? anchor.worldNormal;
    const clampedU = clamp(localU, p.minU, p.maxU);
    const clampedV = clamp(localV, p.minV, p.maxV);
    const du = localU - clampedU;
    const dv = localV - clampedV;
    if (du !== 0 || dv !== 0) {
      const uDot = vecDot(anchor.frame.uAxis, norm);
      const vDot = vecDot(anchor.frame.vAxis, norm);
      const tanU =
        vecNormalize([
          anchor.frame.uAxis[0] - norm[0] * uDot,
          anchor.frame.uAxis[1] - norm[1] * uDot,
          anchor.frame.uAxis[2] - norm[2] * uDot,
        ]) ?? anchor.frame.uAxis;
      const tanV =
        vecNormalize([
          anchor.frame.vAxis[0] - norm[0] * vDot,
          anchor.frame.vAxis[1] - norm[1] * vDot,
          anchor.frame.vAxis[2] - norm[2] * vDot,
        ]) ?? anchor.frame.vAxis;
      pos[0] += tanU[0] * du + tanV[0] * dv;
      pos[1] += tanU[1] * du + tanV[1] * dv;
      pos[2] += tanU[2] * du + tanV[2] * dv;
    }
    return { position: pos, normal: norm };
  }

  return {
    position: anchor.frame.localToWorld(localU, localV),
    normal: anchor.frame.normal,
  };
}
