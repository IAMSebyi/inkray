import * as THREE from 'three';
import { opencvPointToThreejs } from '../editor/pointCloudBuilder';
import { clamp } from '../editor/viewportTransforms';
import {
  parseNormalizedIntrinsics,
  projectOpenCvPointToImage,
  type Vec3Tuple,
} from '../geometry/geometryAccess';
import { computeWorldPositionForAnchor } from '../geometry/videoSurfacePicking';
import {
  multiplyMatrix4RowMajor,
  projectWorldPointToImage,
  resolveTrackedOpenCvMatrixAtFrame,
  transformPlaneFrame,
} from '../geometry/videoCameraProjection';
import type { Point2D, Size2D } from '../types/editor';
import type {
  ReconstructionFramePose,
  VideoArtworkPlacement,
  VideoSurfaceAnchor,
} from '../types/video';
import type { Artwork } from './artwork';
import {
  MAX_PLACEMENT_SCALE,
  MIN_PLACEMENT_SCALE,
  type PlacementImageQuad,
  normalizeAngleRad,
} from './artworkPlacement';

let nextVideoPlacementSeq = 1;

export function createVideoArtworkPlacement(params: {
  artwork: Artwork;
  anchor: VideoSurfaceAnchor;
  label?: string;
  scale?: number;
  rotationRad?: number;
  opacity?: number;
}): VideoArtworkPlacement {
  const { artwork, anchor, label, scale = 1.0, rotationRad = 0, opacity = 1.0 } = params;
  const aspect = Math.max(1, artwork.height) / Math.max(1, artwork.width);
  const seq = nextVideoPlacementSeq++;

  return {
    id: `vplacement-${seq}`,
    label: label ?? `${artwork.name} #${seq}`,
    artworkId: artwork.id,
    visible: true,
    scale: clamp(scale, MIN_PLACEMENT_SCALE, MAX_PLACEMENT_SCALE),
    rotationRad: normalizeAngleRad(rotationRad),
    opacity: clamp(opacity, 0.05, 1.0),
    anchor: {
      ...anchor,
      baseHeightWorld: anchor.baseWidthWorld * aspect,
    },
  };
}

export function reanchorVideoPlacement(
  placement: VideoArtworkPlacement,
  artwork: Artwork,
  nextAnchor: VideoSurfaceAnchor,
): VideoArtworkPlacement {
  const aspect = Math.max(1, artwork.height) / Math.max(1, artwork.width);
  return {
    ...placement,
    tracking: null,
    anchor: {
      ...nextAnchor,
      baseHeightWorld: nextAnchor.baseWidthWorld * aspect,
      occlusionEnabled: placement.anchor.occlusionEnabled,
    },
  };
}

function getEffectiveWorldToCamera(
  placement: VideoArtworkPlacement,
  pose: ReconstructionFramePose,
  frameFloat?: number,
): readonly (readonly number[])[] {
  if (!placement.tracking) {
    return pose.world_to_camera;
  }
  const trackedMat = resolveTrackedOpenCvMatrixAtFrame(
    placement.tracking,
    frameFloat ?? pose.frame_index,
  );
  if (!trackedMat) {
    return pose.world_to_camera;
  }
  return multiplyMatrix4RowMajor(pose.world_to_camera, trackedMat);
}

export function moveVideoPlacementByImagePoints(
  placement: VideoArtworkPlacement,
  prevImagePoint: Point2D,
  nextImagePoint: Point2D,
  videoSize: Size2D,
  pose: ReconstructionFramePose,
): VideoArtworkPlacement {
  if (pose.provenance === 'invalid') return placement;

  const w2c = getEffectiveWorldToCamera(placement, pose);
  const camFrame = transformPlaneFrame(placement.anchor.frame, w2c);
  const intr = parseNormalizedIntrinsics(pose.intrinsics);
  const prevHit = camFrame.imagePointToPlane(prevImagePoint, videoSize, intr);
  const nextHit = camFrame.imagePointToPlane(nextImagePoint, videoSize, intr);
  if (!prevHit || !nextHit || prevHit.depth <= 0.05 || nextHit.depth <= 0.05) {
    return placement;
  }

  let nextU = placement.anchor.localOffsetU + (nextHit.u - prevHit.u);
  let nextV = placement.anchor.localOffsetV + (nextHit.v - prevHit.v);
  if (placement.anchor.kind === 'curved' && placement.anchor.curvedPatch) {
    const p = placement.anchor.curvedPatch;
    nextU = clamp(nextU, p.minU, p.maxU);
    nextV = clamp(nextV, p.minV, p.maxV);
  }

  const nextWorld = computeWorldPositionForAnchor(placement.anchor, nextU, nextV);
  return {
    ...placement,
    anchor: {
      ...placement.anchor,
      localOffsetU: nextU,
      localOffsetV: nextV,
      worldPosition: nextWorld.position,
      worldNormal: nextWorld.normal,
    },
  };
}

export function scaleVideoPlacementFromImagePoint(
  placement: VideoArtworkPlacement,
  dragImagePoint: Point2D,
  videoSize: Size2D,
  pose: ReconstructionFramePose,
): VideoArtworkPlacement {
  if (pose.provenance === 'invalid') return placement;

  const w2c = getEffectiveWorldToCamera(placement, pose);
  const camFrame = transformPlaneFrame(placement.anchor.frame, w2c);
  const intr = parseNormalizedIntrinsics(pose.intrinsics);
  const hit = camFrame.imagePointToPlane(dragImagePoint, videoSize, intr);

  let nextScale: number;
  if (!hit || hit.depth <= 0.05) {
    const quad = computeVideoPlacementQuad(placement, videoSize, pose);
    if (!quad) return placement;
    const baseSpan = Math.max(
      1,
      Math.hypot(quad.corners[1].x - quad.corners[0].x, quad.corners[1].y - quad.corners[0].y) /
        Math.max(MIN_PLACEMENT_SCALE, placement.scale),
    );
    nextScale =
      (Math.hypot(dragImagePoint.x - quad.center.x, dragImagePoint.y - quad.center.y) * 2) /
      (baseSpan * Math.SQRT2);
  } else {
    const cosR = Math.cos(placement.rotationRad);
    const sinR = Math.sin(placement.rotationRad);
    const du = hit.u - placement.anchor.localOffsetU;
    const dv = hit.v - placement.anchor.localOffsetV;
    const lx = du * cosR + dv * sinR;
    const ly = -du * sinR + dv * cosR;
    const halfW = Math.max(1e-5, placement.anchor.baseWidthWorld * 0.5);
    const halfH = Math.max(1e-5, placement.anchor.baseHeightWorld * 0.5);
    nextScale = Math.hypot(lx / halfW, ly / halfH) / Math.SQRT2;
  }

  return {
    ...placement,
    scale: clamp(nextScale, MIN_PLACEMENT_SCALE, MAX_PLACEMENT_SCALE),
  };
}

export function rotateVideoPlacementFromImagePoint(
  placement: VideoArtworkPlacement,
  dragImagePoint: Point2D,
  videoSize: Size2D,
  pose: ReconstructionFramePose,
): VideoArtworkPlacement {
  if (pose.provenance === 'invalid') return placement;

  const w2c = getEffectiveWorldToCamera(placement, pose);
  const camFrame = transformPlaneFrame(placement.anchor.frame, w2c);
  const intr = parseNormalizedIntrinsics(pose.intrinsics);
  const hit = camFrame.imagePointToPlane(dragImagePoint, videoSize, intr);
  if (!hit || hit.depth <= 0.05) {
    const quad = computeVideoPlacementQuad(placement, videoSize, pose);
    if (!quad) return placement;
    const dx = dragImagePoint.x - quad.center.x;
    const dy = dragImagePoint.y - quad.center.y;
    if (Math.hypot(dx, dy) < 1e-3) return placement;
    return {
      ...placement,
      rotationRad: normalizeAngleRad(Math.atan2(dy, dx) + Math.PI * 0.5),
    };
  }

  const du = hit.u - placement.anchor.localOffsetU;
  const dv = hit.v - placement.anchor.localOffsetV;
  if (Math.hypot(du, dv) < 1e-6) return placement;
  return {
    ...placement,
    rotationRad: normalizeAngleRad(Math.atan2(dv, du) + Math.PI * 0.5),
  };
}

export function computeVideoPlacementQuad(
  placement: VideoArtworkPlacement,
  videoSize: Size2D,
  pose: ReconstructionFramePose,
  frameFloat?: number,
): PlacementImageQuad | null {
  if (pose.provenance === 'invalid') return null;

  const intr = parseNormalizedIntrinsics(pose.intrinsics);
  const w2c = getEffectiveWorldToCamera(placement, pose, frameFloat);
  const camFrame = transformPlaneFrame(placement.anchor.frame, w2c);
  const cosR = Math.cos(placement.rotationRad);
  const sinR = Math.sin(placement.rotationRad);
  const hw = placement.anchor.baseWidthWorld * placement.scale * 0.5;
  const hh = placement.anchor.baseHeightWorld * placement.scale * 0.5;

  const evalWorldAtLocal = (lx: number, ly: number): Vec3Tuple => {
    const u = placement.anchor.localOffsetU + lx * cosR - ly * sinR;
    const v = placement.anchor.localOffsetV + lx * sinR + ly * cosR;
    return computeWorldPositionForAnchor(placement.anchor, u, v).position;
  };

  const projectLocal = (lx: number, ly: number): Point2D | null => {
    if (placement.anchor.kind === 'curved') {
      const worldPt = evalWorldAtLocal(lx, ly);
      const res = projectWorldPointToImage(worldPt, w2c, intr, videoSize);
      return res?.point ?? null;
    }
    const u = placement.anchor.localOffsetU + lx * cosR - ly * sinR;
    const v = placement.anchor.localOffsetV + lx * sinR + ly * cosR;
    const camPt = camFrame.localToWorld(u, v);
    if (camPt[2] <= 0.05) return null;
    return projectOpenCvPointToImage(camPt, intr, videoSize);
  };

  const c0 = projectLocal(-hw, -hh);
  const c1 = projectLocal(hw, -hh);
  const c2 = projectLocal(hw, hh);
  const c3 = projectLocal(-hw, hh);
  const center = projectLocal(0, 0);
  const topMid = projectLocal(0, -hh);
  if (!c0 || !c1 || !c2 || !c3 || !center || !topMid) {
    return null;
  }

  let outlinePolygon: Point2D[] | undefined;
  if (placement.anchor.kind === 'curved') {
    const poly: Point2D[] = [];
    const steps = 7;
    const addEdge = (x0: number, y0: number, x1: number, y1: number) => {
      for (let i = 0; i < steps; i++) {
        const t = i / steps;
        const pt = projectLocal(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t);
        if (pt) poly.push(pt);
      }
    };
    addEdge(-hw, -hh, hw, -hh);
    addEdge(hw, -hh, hw, hh);
    addEdge(hw, hh, -hw, hh);
    addEdge(-hw, hh, -hw, -hh);
    if (poly.length >= 4) outlinePolygon = poly;
  }

  return {
    corners: [c0, c1, c2, c3],
    center,
    topMid,
    outlinePolygon,
  };
}

export function hitTestVideoPlacements(
  placements: readonly VideoArtworkPlacement[],
  imagePoint: Point2D,
  videoSize: Size2D,
  pose: ReconstructionFramePose,
  frameFloat?: number,
): VideoArtworkPlacement | null {
  if (pose.provenance === 'invalid') return null;

  const intr = parseNormalizedIntrinsics(pose.intrinsics);
  for (let i = 0; i < placements.length; i++) {
    const placement = placements[i];
    if (!placement || !placement.visible || placement.opacity <= 0.001) continue;

    const w2c = getEffectiveWorldToCamera(placement, pose, frameFloat);
    const camFrame = transformPlaneFrame(placement.anchor.frame, w2c);
    const hit = camFrame.imagePointToPlane(imagePoint, videoSize, intr);
    if (!hit || hit.depth <= 0.05) continue;

    const du = hit.u - placement.anchor.localOffsetU;
    const dv = hit.v - placement.anchor.localOffsetV;
    const cosR = Math.cos(placement.rotationRad);
    const sinR = Math.sin(placement.rotationRad);
    const lx = du * cosR + dv * sinR;
    const ly = -du * sinR + dv * cosR;
    const hw = placement.anchor.baseWidthWorld * placement.scale * 0.5;
    const hh = placement.anchor.baseHeightWorld * placement.scale * 0.5;
    if (Math.abs(lx) <= hw && Math.abs(ly) <= hh) {
      return placement;
    }
  }
  return null;
}

/**
 * Build a Three.js BufferGeometry in Three.js world space with DataTexture UVs
 * (flipY = false: v=0 maps to artwork top edge, v=1 maps to artwork bottom edge).
 */
export function buildVideoPlacementWorldGeometry(
  placement: VideoArtworkPlacement,
): THREE.BufferGeometry {
  const isCurved = placement.anchor.kind === 'curved' && placement.anchor.curvedPatch !== null;
  const segs = isCurved ? 12 : 2;
  const cols = segs + 1;
  const rows = segs + 1;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);

  const hw = placement.anchor.baseWidthWorld * placement.scale * 0.5;
  const hh = placement.anchor.baseHeightWorld * placement.scale * 0.5;
  const cosR = Math.cos(placement.rotationRad);
  const sinR = Math.sin(placement.rotationRad);
  const surfaceBias = clamp(Math.min(hw, hh) * 0.015, 0.002, 0.012);

  for (let r = 0; r < rows; r++) {
    const tv = r / segs;
    const ly = -hh + tv * hh * 2;
    for (let c = 0; c < cols; c++) {
      const tu = c / segs;
      const lx = -hw + tu * hw * 2;
      const u = placement.anchor.localOffsetU + lx * cosR - ly * sinR;
      const v = placement.anchor.localOffsetV + lx * sinR + ly * cosR;

      const sample = computeWorldPositionForAnchor(placement.anchor, u, v);
      const px = sample.position[0] + sample.normal[0] * surfaceBias;
      const py = sample.position[1] + sample.normal[1] * surfaceBias;
      const pz = sample.position[2] + sample.normal[2] * surfaceBias;
      const [tx, ty, tz] = opencvPointToThreejs(px, py, pz);

      const vIdx = r * cols + c;
      positions[vIdx * 3] = tx;
      positions[vIdx * 3 + 1] = ty;
      positions[vIdx * 3 + 2] = tz;
      uvs[vIdx * 2] = tu;
      uvs[vIdx * 2 + 1] = tv;
    }
  }

  const indices: number[] = [];
  for (let r = 0; r < segs; r++) {
    for (let c = 0; c < segs; c++) {
      const a = r * cols + c;
      const b = a + 1;
      const d = (r + 1) * cols + c;
      const e = d + 1;
      indices.push(a, d, b, b, d, e);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geom.setIndex(indices);
  geom.computeBoundingSphere();
  return geom;
}
