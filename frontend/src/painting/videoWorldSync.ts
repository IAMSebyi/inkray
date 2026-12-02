import {
  isValidGridPixel,
  normalizedUvToRayOpenCV,
  parseNormalizedIntrinsics,
  type Vec3Tuple,
} from '../geometry/geometryAccess';
import { PlaneFrame } from '../geometry/planeFrame';
import {
  projectWorldPointToImage,
  transformOpenCvPoint,
  transformPlaneFrame,
} from '../geometry/videoCameraProjection';
import { opencvPointToThreejs } from '../editor/pointCloudBuilder';
import type { GeometryData, Size2D } from '../types/editor';
import type {
  ReconstructionFramePose,
  VideoFrameEditSession,
  WorldBakedLayer,
  WorldBakedMeshLayer,
  WorldBakedQuadLayer,
} from '../types/video';
import { type Artwork, rasterizeArtworkRgba, toPremultipliedRgba } from './artwork';
import type { ArtworkPlacement } from './artworkPlacement';
import { rebuildSurfaceDecalRgba } from './brushEngine';
import { computeImagePaintSpec, rebuildImageLayerRgba } from './imageSpacePaint';
import { PaintDocument, type PaintDocumentState } from './paintDocument';
import { computeDecalTextureSpec, getEffectiveFootprint } from './planarDecal';

function computeMedianValidDepth(geometry: GeometryData | null, fallbackDepth = 2.5): number {
  if (!geometry) return fallbackDepth;
  const samples: number[] = [];
  const step = Math.max(1, Math.floor(geometry.depth.length / 512));
  for (let i = 0; i < geometry.depth.length; i += step) {
    const d = geometry.depth[i];
    if (geometry.mask[i] === 1 && d !== undefined && Number.isFinite(d) && d > 0.05) {
      samples.push(d);
    }
  }
  if (samples.length === 0) return fallbackDepth;
  samples.sort((a, b) => a - b);
  return samples[Math.floor(samples.length * 0.5)] ?? fallbackDepth;
}

function compileArtworkPlacementToWorldLayer(params: {
  placement: ArtworkPlacement;
  artwork: Artwork;
  pose: ReconstructionFramePose;
  frameIndex: number;
  geometry: GeometryData | null;
  imageSize: Size2D;
}): WorldBakedLayer | null {
  const { placement, artwork, pose, frameIndex, geometry, imageSize } = params;
  if (!placement.visible || pose.provenance === 'invalid') {
    return null;
  }

  const straightRgba = rasterizeArtworkRgba(artwork);
  const rgbaPremul = toPremultipliedRgba(straightRgba);
  const revisionKey = `art:${artwork.id}:r${artwork.revision}:${artwork.width}x${artwork.height}`;
  const mapping = placement.mapping;

  if (mapping.type === 'planar') {
    const worldFrame = transformPlaneFrame(mapping.frame, pose.camera_to_world);
    const layer: WorldBakedQuadLayer = {
      kind: 'quad',
      id: `f${frameIndex}:${placement.id}`,
      sourceFrameIndex: frameIndex,
      label: `${placement.label} (F${frameIndex + 1})`,
      frame: worldFrame,
      offsetU: mapping.centerU,
      offsetV: mapping.centerV,
      widthWorld: mapping.baseWidthWorld * placement.scale,
      heightWorld: mapping.baseHeightWorld * placement.scale,
      rotationRad: placement.rotationRad,
      rgbaPremul,
      texWidth: artwork.width,
      texHeight: artwork.height,
      revisionKey,
      opacity: placement.opacity,
      visible: true,
      occlusionEnabled: true,
    };
    return layer;
  }

  if (mapping.type === 'curved') {
    const sm = mapping.surfaceMapping;
    const vertsCam = sm.vertexPoints3D;
    const sUvs = sm.vertexSurfaceUvs;
    const tris = sm.triangleIndices;
    const cosR = Math.cos(placement.rotationRad);
    const sinR = Math.sin(placement.rotationRad);
    const wWorld = Math.max(1e-5, mapping.baseWidthWorld * placement.scale);
    const hWorld = Math.max(1e-5, mapping.baseHeightWorld * placement.scale);

    const vCount = Math.floor(vertsCam.length / 3);
    const uvAll = new Float32Array(vCount * 2);
    for (let i = 0; i < vCount; i++) {
      const su = sUvs[i * 2] ?? 0;
      const sv = sUvs[i * 2 + 1] ?? 0;
      const du = su - mapping.centerU;
      const dv = sv - mapping.centerV;
      const lx = du * cosR + dv * sinR;
      const ly = -du * sinR + dv * cosR;
      uvAll[i * 2] = lx / wWorld + 0.5;
      uvAll[i * 2 + 1] = ly / hWorld + 0.5;
    }

    const filteredTris: number[] = [];
    const usedVerts = new Int32Array(vCount).fill(-1);
    const compactedVerts: number[] = [];
    for (let i = 0; i + 2 < tris.length; i += 3) {
      const a = tris[i] ?? 0;
      const b = tris[i + 1] ?? 0;
      const c = tris[i + 2] ?? 0;
      const ua = uvAll[a * 2] ?? -10;
      const va = uvAll[a * 2 + 1] ?? -10;
      const ub = uvAll[b * 2] ?? -10;
      const vb = uvAll[b * 2 + 1] ?? -10;
      const uc = uvAll[c * 2] ?? -10;
      const vc = uvAll[c * 2 + 1] ?? -10;
      const minU = Math.min(ua, ub, uc);
      const maxU = Math.max(ua, ub, uc);
      const minV = Math.min(va, vb, vc);
      const maxV = Math.max(va, vb, vc);
      if (maxU < -0.05 || minU > 1.05 || maxV < -0.05 || minV > 1.05) {
        continue;
      }
      for (const idx of [a, b, c]) {
        if (usedVerts[idx] === -1) {
          usedVerts[idx] = compactedVerts.length;
          compactedVerts.push(idx);
        }
        filteredTris.push(usedVerts[idx] ?? 0);
      }
    }

    if (filteredTris.length === 0) {
      return null;
    }

    const camNormal = sm.anchorFrame.normal;
    const bias = Math.min(0.01, Math.max(0.002, Math.min(wWorld, hWorld) * 0.015));
    const verticesThreejs = new Float32Array(compactedVerts.length * 3);
    const uvs = new Float32Array(compactedVerts.length * 2);

    for (let k = 0; k < compactedVerts.length; k++) {
      const srcIdx = compactedVerts[k] ?? 0;
      const cx = (vertsCam[srcIdx * 3] ?? 0) + camNormal[0] * bias;
      const cy = (vertsCam[srcIdx * 3 + 1] ?? 0) + camNormal[1] * bias;
      const cz = (vertsCam[srcIdx * 3 + 2] ?? 0) + camNormal[2] * bias;
      const wp = transformOpenCvPoint([cx, cy, cz], pose.camera_to_world);
      const [tx, ty, tz] = opencvPointToThreejs(wp[0], wp[1], wp[2]);
      verticesThreejs[k * 3] = tx;
      verticesThreejs[k * 3 + 1] = ty;
      verticesThreejs[k * 3 + 2] = tz;
      uvs[k * 2] = uvAll[srcIdx * 2] ?? 0;
      uvs[k * 2 + 1] = uvAll[srcIdx * 2 + 1] ?? 0;
    }

    const meshLayer: WorldBakedMeshLayer = {
      kind: 'mesh',
      id: `f${frameIndex}:${placement.id}`,
      sourceFrameIndex: frameIndex,
      label: `${placement.label} (F${frameIndex + 1})`,
      verticesThreejs,
      uvs,
      indices: new Uint32Array(filteredTris),
      rgbaPremul,
      texWidth: artwork.width,
      texHeight: artwork.height,
      revisionKey,
      opacity: placement.opacity,
      visible: true,
      occlusionEnabled: true,
    };
    return meshLayer;
  }

  // Fallback 2D placement anchored onto a camera-facing world plane at representative depth.
  const intr = parseNormalizedIntrinsics(pose.intrinsics);
  const depth = computeMedianValidDepth(geometry, 2.5);
  const uvNorm = {
    x: mapping.centerX / Math.max(1, imageSize.width),
    y: mapping.centerY / Math.max(1, imageSize.height),
  };
  const ray = normalizedUvToRayOpenCV(uvNorm, intr, false);
  const originCam: Vec3Tuple = [ray[0] * depth, ray[1] * depth, depth];
  const camFrame = new PlaneFrame(originCam, [0, 0, -1], [1, 0, 0], [0, 1, 0]);
  const worldFrame = transformPlaneFrame(camFrame, pose.camera_to_world);
  const pxW = Math.max(1, imageSize.width);
  const pxH = Math.max(1, imageSize.height);
  const worldW = (mapping.baseWidthPx / (intr.fx * pxW)) * depth * placement.scale;
  const worldH = (mapping.baseHeightPx / (intr.fy * pxH)) * depth * placement.scale;

  return {
    kind: 'quad',
    id: `f${frameIndex}:${placement.id}`,
    sourceFrameIndex: frameIndex,
    label: `${placement.label} (F${frameIndex + 1})`,
    frame: worldFrame,
    offsetU: 0,
    offsetV: 0,
    widthWorld: worldW,
    heightWorld: worldH,
    rotationRad: placement.rotationRad,
    rgbaPremul,
    texWidth: artwork.width,
    texHeight: artwork.height,
    revisionKey,
    opacity: placement.opacity,
    visible: true,
    occlusionEnabled: false,
  };
}

function isWorldStrokeEdgeContinuous(
  points: Float32Array,
  ia: number,
  ib: number,
  maxRelDiff: number,
): boolean {
  const za = points[ia * 3 + 2] ?? 0;
  const zb = points[ib * 3 + 2] ?? 0;
  const minZ = Math.min(za, zb);
  if (!Number.isFinite(minZ) || minZ <= 1e-3) return false;
  return Math.abs(za - zb) <= maxRelDiff * minZ;
}

function buildCroppedCurvedStrokeWorldMesh(params: {
  geometry: GeometryData;
  pose: ReconstructionFramePose;
  uMin: number;
  uMax: number;
  vMin: number;
  vMax: number;
}): {
  verticesThreejs: Float32Array;
  uvs: Float32Array;
  indices: Uint32Array;
} | null {
  const { geometry, pose, uMin, uMax, vMin, vMax } = params;
  const gw = geometry.metadata.inference_width;
  const gh = geometry.metadata.inference_height;
  if (gw < 2 || gh < 2) return null;

  const colMin = Math.max(0, Math.floor(uMin * gw) - 1);
  const colMax = Math.min(gw - 1, Math.ceil(uMax * gw) + 1);
  const rowMin = Math.max(0, Math.floor(vMin * gh) - 1);
  const rowMax = Math.min(gh - 1, Math.ceil(vMax * gh) + 1);
  if (colMax <= colMin || rowMax <= rowMin) return null;

  const spanC = colMax - colMin + 1;
  const spanR = rowMax - rowMin + 1;
  const stride = spanC * spanR > 160_000 ? 2 : 1;
  const maxRelDiff = 0.08 * stride;

  const remap = new Int32Array(gw * gh).fill(-1);
  const usedGridIndices: number[] = [];
  const rawTris: number[] = [];

  const checkEdge = (a: number, b: number) =>
    isWorldStrokeEdgeContinuous(geometry.points, a, b, maxRelDiff);

  for (let r = rowMin; r + stride <= rowMax; r += stride) {
    for (let c = colMin; c + stride <= colMax; c += stride) {
      const i00 = r * gw + c;
      const i10 = r * gw + (c + stride);
      const i01 = (r + stride) * gw + c;
      const i11 = (r + stride) * gw + (c + stride);

      const v00 = isValidGridPixel(geometry, i00);
      const v10 = isValidGridPixel(geometry, i10);
      const v01 = isValidGridPixel(geometry, i01);
      const v11 = isValidGridPixel(geometry, i11);

      const addTri = (a: number, b: number, cc: number) => {
        for (const idx of [a, b, cc]) {
          if (remap[idx] === -1) {
            remap[idx] = usedGridIndices.length;
            usedGridIndices.push(idx);
          }
          rawTris.push(remap[idx] ?? 0);
        }
      };

      if (v00 && v10 && v01 && checkEdge(i00, i10) && checkEdge(i10, i01) && checkEdge(i01, i00)) {
        addTri(i00, i01, i10);
      }
      if (v10 && v11 && v01 && checkEdge(i10, i11) && checkEdge(i11, i01) && checkEdge(i01, i10)) {
        addTri(i10, i01, i11);
      }
    }
  }

  if (rawTris.length < 3 || usedGridIndices.length === 0) {
    return null;
  }

  const verticesThreejs = new Float32Array(usedGridIndices.length * 3);
  const uvs = new Float32Array(usedGridIndices.length * 2);

  for (let k = 0; k < usedGridIndices.length; k++) {
    const gridIdx = usedGridIndices[k] ?? 0;
    const row = Math.floor(gridIdx / gw);
    const col = gridIdx - row * gw;
    const pBase = gridIdx * 3;
    const cx = geometry.points[pBase] ?? 0;
    const cy = geometry.points[pBase + 1] ?? 0;
    const cz = geometry.points[pBase + 2] ?? 0;
    const scaleBias = cz > 0.1 ? Math.max(0.985, 1.0 - 0.005 / cz) : 1.0;
    const wp = transformOpenCvPoint(
      [cx * scaleBias, cy * scaleBias, cz * scaleBias],
      pose.camera_to_world,
    );
    const [tx, ty, tz] = opencvPointToThreejs(wp[0], wp[1], wp[2]);
    verticesThreejs[k * 3] = tx;
    verticesThreejs[k * 3 + 1] = ty;
    verticesThreejs[k * 3 + 2] = tz;
    uvs[k * 2] = (col + 0.5) / gw;
    uvs[k * 2 + 1] = (row + 0.5) / gh;
  }

  return {
    verticesThreejs,
    uvs,
    indices: new Uint32Array(rawTris),
  };
}

function compileBrushObjectToWorldLayers(params: {
  paint: PaintDocumentState;
  brushObjectId: string;
  brushLabel: string;
  pose: ReconstructionFramePose;
  frameIndex: number;
  geometry: GeometryData | null;
  imageSize: Size2D;
}): WorldBakedLayer[] {
  const { paint, brushObjectId, brushLabel, pose, frameIndex, geometry, imageSize } = params;
  const brushObj = paint.brushObjects.find((b) => b.id === brushObjectId);
  if (!brushObj || !brushObj.visible || pose.provenance === 'invalid') {
    return [];
  }

  const layers: WorldBakedLayer[] = [];
  const defaultBrushId = paint.brushObjects[0]?.id;

  // 1. Planar brushstrokes anchored per surface PlaneFrame.
  for (const surface of paint.surfaces) {
    const strokes = paint.strokes.filter(
      (s) => s.surfaceId === surface.id && (s.brushObjectId ?? defaultBrushId) === brushObjectId,
    );
    if (strokes.length === 0) continue;

    const footprint = getEffectiveFootprint(surface);
    const spec = computeDecalTextureSpec(footprint, 768, 256);
    const straight = rebuildSurfaceDecalRgba(strokes, footprint, spec);
    const premul = toPremultipliedRgba(straight);
    const worldFrame = transformPlaneFrame(surface.frame, pose.camera_to_world);
    const centerU = 0.5 * (footprint.minU + footprint.maxU);
    const centerV = 0.5 * (footprint.minV + footprint.maxV);
    const widthWorld = Math.max(1e-4, footprint.maxU - footprint.minU);
    const heightWorld = Math.max(1e-4, footprint.maxV - footprint.minV);

    const lastStrokeId = strokes[strokes.length - 1]?.id ?? '0';
    const layer: WorldBakedQuadLayer = {
      kind: 'quad',
      id: `f${frameIndex}:${brushObjectId}:${surface.id}`,
      sourceFrameIndex: frameIndex,
      label: `${brushLabel} (${surface.label})`,
      frame: worldFrame,
      offsetU: centerU,
      offsetV: centerV,
      widthWorld,
      heightWorld,
      rotationRad: 0,
      rgbaPremul: premul,
      texWidth: spec.width,
      texHeight: spec.height,
      revisionKey: `brush:${frameIndex}:${brushObjectId}:${surface.id}:${strokes.length}:${lastStrokeId}:${spec.width}x${spec.height}`,
      opacity: 1,
      visible: true,
      occlusionEnabled: true,
    };
    layers.push(layer);
  }

  // 2. Curved & fallback-2D brushstrokes wrapped onto camera frame geometry mesh.
  const imgStrokes = paint.imageStrokes.filter(
    (s) => (s.brushObjectId ?? defaultBrushId) === brushObjectId,
  );
  if (imgStrokes.length > 0) {
    const spec = computeImagePaintSpec(imageSize, 1024);
    const straight = rebuildImageLayerRgba(imgStrokes, spec);
    let minX = spec.width;
    let minY = spec.height;
    let maxX = -1;
    let maxY = -1;
    for (let y = 0; y < spec.height; y++) {
      for (let x = 0; x < spec.width; x++) {
        if ((straight[(y * spec.width + x) * 4 + 3] ?? 0) > 0) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    if (maxX >= minX && maxY >= minY) {
      const premul = toPremultipliedRgba(straight);
      const lastImgStrokeId = imgStrokes[imgStrokes.length - 1]?.id ?? '0';
      const rev = `imgbrush:${frameIndex}:${brushObjectId}:${imgStrokes.length}:${lastImgStrokeId}:${spec.width}x${spec.height}`;

      if (geometry) {
        const uMin = Math.max(0, minX / spec.width - 0.02);
        const uMax = Math.min(1, (maxX + 1) / spec.width + 0.02);
        const vMin = Math.max(0, minY / spec.height - 0.02);
        const vMax = Math.min(1, (maxY + 1) / spec.height + 0.02);
        const built = buildCroppedCurvedStrokeWorldMesh({
          geometry,
          pose,
          uMin,
          uMax,
          vMin,
          vMax,
        });
        if (built) {
          layers.push({
            kind: 'mesh',
            id: `f${frameIndex}:${brushObjectId}:curved`,
            sourceFrameIndex: frameIndex,
            label: `${brushLabel} (Curved)`,
            verticesThreejs: built.verticesThreejs,
            uvs: built.uvs,
            indices: built.indices,
            rgbaPremul: premul,
            texWidth: spec.width,
            texHeight: spec.height,
            revisionKey: rev,
            opacity: 1,
            visible: true,
            occlusionEnabled: true,
          });
        }
      } else {
        const intr = parseNormalizedIntrinsics(pose.intrinsics);
        const d = 2.5;
        const centerCam = normalizedUvToRayOpenCV({ x: 0.5, y: 0.5 }, intr, false);
        const camFrame = new PlaneFrame(
          [centerCam[0] * d, centerCam[1] * d, d],
          [0, 0, -1],
          [1, 0, 0],
          [0, 1, 0],
        );
        const worldFrame = transformPlaneFrame(camFrame, pose.camera_to_world);
        layers.push({
          kind: 'quad',
          id: `f${frameIndex}:${brushObjectId}:2d`,
          sourceFrameIndex: frameIndex,
          label: `${brushLabel} (2D)`,
          frame: worldFrame,
          offsetU: 0,
          offsetV: 0,
          widthWorld: d / Math.max(1e-3, intr.fx),
          heightWorld: d / Math.max(1e-3, intr.fy),
          rotationRad: 0,
          rgbaPremul: premul,
          texWidth: spec.width,
          texHeight: spec.height,
          revisionKey: rev,
          opacity: 1,
          visible: true,
          occlusionEnabled: false,
        });
      }
    }
  }

  return layers;
}

export function compileFrameSessionToWorldLayers(
  session: VideoFrameEditSession,
  imageSize: Size2D,
): WorldBakedLayer[] {
  const { paint, pose, frameIndex, geometry } = session;
  if (pose.provenance === 'invalid') {
    return [];
  }

  const out: WorldBakedLayer[] = [];
  const seenBrush = new Set<string>();
  const seenPlacements = new Set<string>();

  // Compile bottom-to-top so #1 (top of Scene Objects list) appends last and renders in front.
  for (let i = paint.sceneOrder.length - 1; i >= 0; i--) {
    const ref = paint.sceneOrder[i];
    if (!ref) continue;
    if (ref.kind === 'artwork') {
      seenPlacements.add(ref.id);
      const pl = paint.artworkPlacements.find((p) => p.id === ref.id);
      const art = pl ? PaintDocument.getArtworkById(paint, pl.artworkId) : null;
      if (pl && art) {
        const compiled = compileArtworkPlacementToWorldLayer({
          placement: pl,
          artwork: art,
          pose,
          frameIndex,
          geometry,
          imageSize,
        });
        if (compiled) out.push(compiled);
      }
    } else {
      seenBrush.add(ref.id);
      const bObj = paint.brushObjects.find((b) => b.id === ref.id);
      if (bObj) {
        out.push(
          ...compileBrushObjectToWorldLayers({
            paint,
            brushObjectId: bObj.id,
            brushLabel: bObj.label,
            pose,
            frameIndex,
            geometry,
            imageSize,
          }),
        );
      }
    }
  }

  for (const pl of paint.artworkPlacements) {
    if (seenPlacements.has(pl.id)) continue;
    const art = PaintDocument.getArtworkById(paint, pl.artworkId);
    if (!art) continue;
    const compiled = compileArtworkPlacementToWorldLayer({
      placement: pl,
      artwork: art,
      pose,
      frameIndex,
      geometry,
      imageSize,
    });
    if (compiled) out.push(compiled);
  }

  for (const bObj of paint.brushObjects) {
    if (seenBrush.has(bObj.id)) continue;
    out.push(
      ...compileBrushObjectToWorldLayers({
        paint,
        brushObjectId: bObj.id,
        brushLabel: bObj.label,
        pose,
        frameIndex,
        geometry,
        imageSize,
      }),
    );
  }

  return out;
}

export function compileAllFrameSessionsToWorldLayers(
  sessions: Record<number, VideoFrameEditSession>,
  fallbackImageSize: Size2D,
  currentArtworks?: readonly Artwork[],
): WorldBakedLayer[] {
  const orderedFrames = Object.keys(sessions)
    .map((k) => Number.parseInt(k, 10))
    .filter((n) => Number.isFinite(n))
    .sort((a, b) => a - b);

  const layers: WorldBakedLayer[] = [];
  for (const frameIdx of orderedFrames) {
    const rawSession = sessions[frameIdx];
    if (!rawSession) continue;
    const session: VideoFrameEditSession =
      currentArtworks !== undefined
        ? {
            ...rawSession,
            paint: {
              ...rawSession.paint,
              artworks: [...currentArtworks],
            },
          }
        : rawSession;
    layers.push(
      ...compileFrameSessionToWorldLayers(session, session.imageSize ?? fallbackImageSize),
    );
  }
  return layers;
}

export function hasAnyPaintOrPlacementEdits(paint: PaintDocumentState): boolean {
  return (
    paint.strokes.length > 0 || paint.imageStrokes.length > 0 || paint.artworkPlacements.length > 0
  );
}

/** Resolve any frame placement quad / center for quick debug or inspection if needed. */
export function projectWorldPointForFrame(
  worldPos: Vec3Tuple,
  pose: ReconstructionFramePose,
  size: Size2D,
) {
  return projectWorldPointToImage(
    worldPos,
    pose.world_to_camera,
    parseNormalizedIntrinsics(pose.intrinsics),
    size,
  );
}
