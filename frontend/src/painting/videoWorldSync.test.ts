import { describe, expect, it } from 'vitest';
import { PlaneFrame } from '../geometry/planeFrame';
import { createSyntheticPlanarScene } from '../geometry/testFixtures';
import type { GeometryData } from '../types/editor';
import type { ReconstructionFramePose, VideoFrameEditSession } from '../types/video';
import { ArtworkModel } from './artwork';
import { createAutomaticArtworkPlacement } from './artworkPlacement';
import type { BrushStroke } from './brushEngine';
import { cropMaskToBounds, type ImageSpaceStroke } from './imageSpacePaint';
import { PaintDocument } from './paintDocument';
import type { PlanarDecalSurface } from './planarDecal';
import {
  compileAllFrameSessionsToWorldLayers,
  compileFrameSessionToWorldLayers,
} from './videoWorldSync';

function createTranslatedPose(frameIndex: number, camX: number): ReconstructionFramePose {
  return {
    frame_index: frameIndex,
    timestamp_sec: frameIndex * 0.25,
    is_keyframe: true,
    provenance: 'measured',
    camera_to_world: [
      [1, 0, 0, camX],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ],
    world_to_camera: [
      [1, 0, 0, -camX],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ],
    intrinsics: [
      [1, 0, 0.5],
      [0, 1, 0.5],
      [0, 0, 1],
    ],
    confidence: 0.95,
    tracked_inliers: 0,
    median_reprojection_error_px: null,
  };
}

function toGeometryData(width: number, height: number, camZ = 3.0): GeometryData {
  const scene = createSyntheticPlanarScene({
    width,
    height,
    planeOrigin: [0, 0, camZ],
    planeNormal: [0, 0, -1],
  });
  return {
    imageId: 'frame_img_1',
    metadata: {
      ...scene.geometry.metadata,
      id: 'geom_frame_1',
      cache_version: 1,
      image_sha256: 'deadbeef',
      model_id: 'vggt-projection',
      resolution_level: 9,
      refine_steps: 0,
      use_fp16: false,
      max_image_size: 1024,
      original_width: width,
      original_height: height,
      coordinate_system: 'opencv',
      intrinsics_convention: 'normalized',
      depth_range: [camZ, camZ],
      valid_pixel_count: width * height,
      has_normals: true,
      cached: false,
      arrays: {},
    },
    depth: scene.geometry.depth,
    points: scene.geometry.points,
    mask: scene.geometry.mask,
    normals: scene.geometry.normals,
    colors: scene.colors,
    previews: {
      depth: {} as HTMLCanvasElement,
      normals: {} as HTMLCanvasElement,
      mask: {} as HTMLCanvasElement,
    },
  };
}

describe('videoWorldSync', () => {
  it('compiles planar brush strokes and artwork placements in bottom-to-top world order', () => {
    const geom = toGeometryData(32, 24, 3.0);
    const artwork = ArtworkModel.createBlank({ name: 'Badge', width: 64, height: 64 });
    const paintedArt = ArtworkModel.commitDrawnStroke(artwork, {
      id: 'art_s1',
      surfaceId: artwork.id,
      brush: { diameter: 24, color: '#22c55e', opacity: 1, hardness: 1 },
      points: [{ u: 32, v: 32 }],
    });

    const surface: PlanarDecalSurface = {
      id: 'surf_wall',
      label: 'Surface 1',
      colorIndex: 0,
      frame: new PlaneFrame([0, 0, 3.0], [0, 0, -1], [1, 0, 0], [0, 1, 0]),
      baseFootprint: { minU: -0.6, maxU: 0.6, minV: -0.6, maxV: 0.6 },
      extentScale: 1,
      supportMask: new Uint8Array(32 * 24).fill(1),
      inlierCount: 200,
      rmsError: 0.001,
      referenceBrushDiameter: 0.2,
    };

    const stroke: BrushStroke = {
      id: 'stroke_1',
      surfaceId: surface.id,
      brushObjectId: 'brush_obj_1',
      brush: { diameter: 0.25, color: '#ef4444', opacity: 1, hardness: 1 },
      points: [
        { u: -0.1, v: 0 },
        { u: 0.1, v: 0 },
      ],
    };

    let paint = PaintDocument.createInitial(undefined, 'flat', 0.5, [paintedArt], paintedArt.id, 2);
    paint = PaintDocument.commitAutoStroke(paint, {
      anchorMode: 'planar',
      newPlanarSurface: surface,
      planarStroke: stroke,
    });
    const placement = createAutomaticArtworkPlacement({
      artwork: paintedArt,
      imagePoint: { x: 16, y: 12 },
      imageSize: { width: 32, height: 24 },
      geometry: geom,
      label: 'Badge #1',
    });
    paint = PaintDocument.addPlacement(paint, placement);

    // Artwork placement #1 sits at sceneOrder[0], brush object sits at sceneOrder[1].
    const brushObjId = paint.brushObjects[0]?.id ?? '';
    expect(paint.sceneOrder[0]?.kind).toBe('artwork');
    expect(paint.sceneOrder[1]?.kind).toBe('brush');

    const pose = createTranslatedPose(4, 1.25);
    const session: VideoFrameEditSession = {
      frameIndex: 4,
      timestampSec: pose.timestamp_sec,
      imageSize: { width: 32, height: 24 },
      pose,
      paint,
      geometry: geom,
      appearance: null,
      geometrySource: 'projected',
      alignmentInfo: null,
    };

    const layers = compileFrameSessionToWorldLayers(session, { width: 32, height: 24 });
    // Bottom-to-top compilation emits brush layer first, top-priority artwork layer last.
    expect(layers).toHaveLength(2);
    expect(layers[0]?.id).toContain(brushObjId);
    expect(layers[1]?.id).toContain(placement.id);

    const artLayer = layers[1];
    expect(artLayer?.kind).toBe('quad');
    if (artLayer && artLayer.kind === 'quad') {
      expect(artLayer.frame.origin[0]).toBeCloseTo(1.25, 4);
      expect(artLayer.frame.origin[2]).toBeCloseTo(3.0, 4);
    }

    // Hidden brush object must be omitted from compiled output.
    const hiddenSession: VideoFrameEditSession = {
      ...session,
      paint: PaintDocument.toggleBrushObjectVisibility(paint, brushObjId),
    };
    const afterHide = compileFrameSessionToWorldLayers(hiddenSession, { width: 32, height: 24 });
    expect(afterHide).toHaveLength(1);
    expect(afterHide[0]?.id).toContain(placement.id);
  });

  it('compiles curved brush meshes and propagates updated artwork strokes across sessions', () => {
    const geom = toGeometryData(32, 24, 2.5);
    const art = ArtworkModel.createBlank({ name: 'Tag', width: 32, height: 32 });
    const placement = createAutomaticArtworkPlacement({
      artwork: art,
      imagePoint: { x: 16, y: 12 },
      imageSize: { width: 32, height: 24 },
      geometry: geom,
      label: 'Tag #1',
    });

    const fullMask = new Uint8Array(32 * 24);
    for (let y = 9; y <= 14; y++) {
      for (let x = 12; x <= 20; x++) {
        fullMask[y * 32 + x] = 220;
      }
    }
    const bounds = { minX: 12, minY: 9, maxX: 20, maxY: 14 };

    const curvedStroke: ImageSpaceStroke = {
      id: 'img_s1',
      layer: 'curved',
      brushObjectId: 'brush-1',
      mode: 'paint',
      brush: { diameter: 10, color: '#3b82f6', opacity: 1, hardness: 1 },
      layerWidth: 32,
      layerHeight: 24,
      bounds,
      alphaMask: cropMaskToBounds(fullMask, 32, bounds),
    };

    let paint = PaintDocument.createInitial(undefined, 'flat', 0.5, [art], art.id, 2);
    paint = PaintDocument.commitAutoStroke(paint, {
      anchorMode: 'curved',
      imageStroke: curvedStroke,
    });
    paint = PaintDocument.addPlacement(paint, placement);

    const session: VideoFrameEditSession = {
      frameIndex: 0,
      timestampSec: 0,
      imageSize: { width: 32, height: 24 },
      pose: createTranslatedPose(0, 0.5),
      paint,
      geometry: geom,
      appearance: null,
      geometrySource: 'aligned_mono',
      alignmentInfo: null,
    };

    const editedArt = ArtworkModel.commitDrawnStroke(art, {
      id: 'art_update_1',
      surfaceId: art.id,
      brush: { diameter: 20, color: '#f59e0b', opacity: 1, hardness: 1 },
      points: [{ u: 16, v: 16 }],
    });

    const compiled = compileAllFrameSessionsToWorldLayers(
      { 0: session },
      { width: 32, height: 24 },
      [editedArt],
    );
    expect(compiled.length).toBe(2);
    const meshBrushLayer = compiled.find((l) => l.kind === 'mesh');
    expect(meshBrushLayer).toBeDefined();
    if (meshBrushLayer) {
      expect(meshBrushLayer.indices.length).toBeGreaterThanOrEqual(3);
      expect(meshBrushLayer.verticesThreejs.length).toBeGreaterThan(0);
      // Cropped stride-1 stroke tessellation preserves localized vertices for close-up camera interpolation
      const cropW = bounds.maxX - bounds.minX + 6;
      const cropH = bounds.maxY - bounds.minY + 6;
      expect(meshBrushLayer.verticesThreejs.length).toBeGreaterThanOrEqual(
        (bounds.maxX - bounds.minX) * (bounds.maxY - bounds.minY) * 3,
      );
      expect(meshBrushLayer.verticesThreejs.length).toBeLessThanOrEqual(cropW * cropH * 3);
    }

    const updatedArtLayer = compiled.find((l) => l.id.includes(placement.id));
    expect(updatedArtLayer?.revisionKey).toContain(`r${editedArt.revision}`);
    if (updatedArtLayer) {
      const centerAlpha =
        updatedArtLayer.rgbaPremul[(16 * updatedArtLayer.texWidth + 16) * 4 + 3] ?? 0;
      expect(centerAlpha).toBeGreaterThan(200);
    }
  });

  it('skips frame sessions with invalid camera poses cleanly', () => {
    const geom = toGeometryData(16, 12, 2.0);
    const invalidPose: ReconstructionFramePose = {
      ...createTranslatedPose(1, 0),
      provenance: 'invalid',
      confidence: 0,
    };
    const art = ArtworkModel.createBlank({ name: 'Dot', width: 32, height: 32 });
    let paint = PaintDocument.createInitial(undefined, 'flat', 0.5, [art], art.id, 2);
    paint = PaintDocument.addPlacement(
      paint,
      createAutomaticArtworkPlacement({
        artwork: art,
        imagePoint: { x: 8, y: 6 },
        imageSize: { width: 16, height: 12 },
        geometry: geom,
        label: 'Dot #1',
      }),
    );
    const compiled = compileAllFrameSessionsToWorldLayers(
      {
        1: {
          frameIndex: 1,
          timestampSec: 0.25,
          imageSize: { width: 16, height: 12 },
          pose: invalidPose,
          paint,
          geometry: geom,
          appearance: null,
          geometrySource: 'projected',
          alignmentInfo: null,
        },
      },
      { width: 16, height: 12 },
    );
    expect(compiled).toHaveLength(0);
  });
});
