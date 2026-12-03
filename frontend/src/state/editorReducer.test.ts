import { describe, expect, it } from 'vitest';
import {
  buildSyntheticSurfaceSelection,
  createSyntheticPlanarScene,
} from '../geometry/testFixtures';
import { PlaneFrame } from '../geometry/planeFrame';
import { ArtworkModel } from '../painting/artwork';
import { createAutomaticArtworkPlacement } from '../painting/artworkPlacement';
import type { BrushStroke } from '../painting/brushEngine';
import type { AppearanceData, GeometryData, LoadedImage } from '../types/editor';
import type { LoadedVideo, VideoReconstructionData } from '../types/video';
import { editorReducer, initialEditorState } from './editorReducer';

function createStubImage(id: string, width: number, height: number): LoadedImage {
  return {
    id,
    metadata: {
      name: `${id}.png`,
      width,
      height,
      fileSize: 1024,
      mimeType: 'image/png',
      formatLabel: 'PNG',
    },
    element: {} as HTMLImageElement,
    sourceFile: {} as File,
    objectUrl: `blob:${id}`,
    getPixelData: () => ({}) as ImageData,
    dispose: () => {},
  };
}

function createStubGeometry(imageId: string, withNormals = true): GeometryData {
  return {
    imageId,
    metadata: {
      id: 'abc123',
      cache_version: 1,
      image_sha256: 'deadbeef',
      model_id: 'Ruicheng/moge-3-vitl',
      resolution_level: 9,
      refine_steps: 3,
      use_fp16: true,
      max_image_size: 1024,
      original_width: 100,
      original_height: 100,
      inference_width: 100,
      inference_height: 100,
      coordinate_system: 'opencv',
      intrinsics_convention: 'normalized',
      intrinsics: [
        [0.9, 0, 0.5],
        [0, 0.9, 0.5],
        [0, 0, 1],
      ],
      depth_range: [1, 5],
      valid_pixel_count: 10000,
      has_normals: withNormals,
      cached: false,
      arrays: {},
    },
    depth: new Float32Array(0),
    points: new Float32Array(0),
    mask: new Uint8Array(0),
    normals: withNormals ? new Float32Array(0) : null,
    colors: new Uint8ClampedArray(0),
    previews: {
      depth: {} as HTMLCanvasElement,
      normals: withNormals ? ({} as HTMLCanvasElement) : null,
      mask: {} as HTMLCanvasElement,
    },
  };
}

function createStubAppearance(imageId: string): AppearanceData {
  return {
    imageId,
    metadata: {
      id: 'app123',
      cache_version: 1,
      image_sha256: 'deadbeef',
      model_id: 'prs-eth/marigold-iid-lighting-v1-1',
      denoising_steps: 4,
      processing_resolution: 768,
      ensemble_size: 1,
      seed: 42,
      use_fp16: true,
      max_image_size: 1024,
      original_width: 100,
      original_height: 100,
      appearance_width: 100,
      appearance_height: 100,
      prediction_space: 'linear',
      scale_conventions: {
        albedo: 'bounded_0_1',
        shading: 'up_to_scale',
        residual: 'up_to_scale',
      },
      albedo_range: [0.1, 0.9],
      shading_range: [0.2, 0.95],
      residual_range: [0, 0.2],
      cached: false,
      arrays: {},
    },
    albedo: new Float32Array(0),
    shading: new Float32Array(0),
    residual: new Float32Array(0),
    linearReference: new Float32Array(0),
    previews: {
      albedo: {} as HTMLCanvasElement,
      shading: {} as HTMLCanvasElement,
      residual: {} as HTMLCanvasElement,
    },
  };
}

describe('editorReducer', () => {
  it('keeps albedo available when an appearance result has no lighting maps', () => {
    const image = createStubImage('scene', 24, 24);
    const previous = createStubAppearance(image.id);
    const data = {
      ...previous,
      shading: null,
      residual: null,
      previews: { ...previous.previews, shading: null, residual: null },
    };
    let state = editorReducer(initialEditorState, { type: 'IMPORT_SUCCESS', image });
    state = editorReducer(state, { type: 'APPEARANCE_SUCCESS', data: previous });
    state = editorReducer(state, { type: 'APPEARANCE_START' });
    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'shading' });
    state = editorReducer(state, { type: 'APPEARANCE_SUCCESS', data });
    expect(state.viewMode).toBe('rgb');
    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'albedo' });
    expect(state.viewMode).toBe('albedo');
    expect(editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'residual' })).toBe(state);
  });

  it('keeps the active geometry until the user accepts a compared result', () => {
    const image = createStubImage('scene', 24, 24);
    const active = createStubGeometry(image.id);
    const candidate = { ...active, metadata: { ...active.metadata, id: 'depth-pro' } };
    let state = editorReducer(initialEditorState, { type: 'IMPORT_SUCCESS', image });
    state = editorReducer(state, { type: 'GEOMETRY_SUCCESS', data: active });
    state = editorReducer(state, { type: 'GEOMETRY_SUCCESS', data: candidate });
    expect(state.geometry.data).toBe(active);
    expect(state.comparisonGeometryId).toBe(candidate.metadata.id);
    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'depth-difference' });
    expect(state.viewMode).toBe('depth-difference');
    state = editorReducer(state, { type: 'ACTIVATE_GEOMETRY', id: candidate.metadata.id });
    expect(state.geometry.data).toBe(candidate);
    expect(state.comparisonGeometryId).toBe(active.metadata.id);
    expect(state.viewMode).toBe('rgb');
  });

  it('fits and centers newly imported images and replaces cleanly', () => {
    let state = editorReducer(initialEditorState, {
      type: 'SET_VIEWPORT_SIZE',
      size: { width: 1000, height: 800 },
    });

    const first = createStubImage('first', 2000, 1000);
    state = editorReducer(state, { type: 'IMPORT_START' });
    expect(state.isLoading).toBe(true);

    state = editorReducer(state, { type: 'IMPORT_SUCCESS', image: first });
    expect(state.image).toBe(first);
    expect(state.isLoading).toBe(false);
    expect(state.zoomMode).toBe('fit');
    expect(state.transform.zoom).toBeCloseTo((1000 - 64) / 2000, 8);

    // Zoom in manually, then replace with a second image
    state = editorReducer(state, { type: 'ZOOM_ACTUAL_SIZE' });
    expect(state.zoomMode).toBe('custom');
    expect(state.transform.zoom).toBe(1);

    const second = createStubImage('second', 1000, 2000);
    state = editorReducer(state, { type: 'IMPORT_SUCCESS', image: second });
    expect(state.image).toBe(second);
    expect(state.zoomMode).toBe('fit');
    expect(state.transform.zoom).toBeCloseTo((800 - 64) / 2000, 8);
  });

  it('preserves existing loaded image when a subsequent import fails', () => {
    let state = editorReducer(initialEditorState, {
      type: 'SET_VIEWPORT_SIZE',
      size: { width: 800, height: 600 },
    });
    const first = createStubImage('valid', 800, 600);
    state = editorReducer(state, { type: 'IMPORT_SUCCESS', image: first });
    const prevTransform = state.transform;

    state = editorReducer(state, { type: 'IMPORT_START' });
    state = editorReducer(state, { type: 'IMPORT_ERROR', message: 'Corrupted image' });

    expect(state.image).toBe(first);
    expect(state.transform).toBe(prevTransform);
    expect(state.isLoading).toBe(false);
    expect(state.error).toBe('Corrupted image');
  });

  it('updates transform appropriately on resize in fit and custom modes', () => {
    let state = editorReducer(initialEditorState, {
      type: 'SET_VIEWPORT_SIZE',
      size: { width: 1000, height: 800 },
    });
    const img = createStubImage('photo', 4000, 3000);
    state = editorReducer(state, { type: 'IMPORT_SUCCESS', image: img });

    state = editorReducer(state, {
      type: 'SET_VIEWPORT_SIZE',
      size: { width: 500, height: 400 },
    });
    expect(state.zoomMode).toBe('fit');
    expect(state.transform.zoom).toBeCloseTo(Math.min((500 - 64) / 4000, (400 - 64) / 3000), 8);

    state = editorReducer(state, { type: 'ZOOM_STEP', direction: 'in' });
    const zoomedValue = state.transform.zoom;
    expect(state.zoomMode).toBe('custom');

    state = editorReducer(state, {
      type: 'SET_VIEWPORT_SIZE',
      size: { width: 900, height: 700 },
    });
    expect(state.transform.zoom).toBe(zoomedValue);
  });

  it('manages geometry lifecycle, view modes, and drops stale results on image replace', () => {
    const img1 = createStubImage('img-1', 800, 600);
    const img2 = createStubImage('img-2', 800, 600);

    let state = editorReducer(initialEditorState, { type: 'IMPORT_SUCCESS', image: img1 });
    // Cannot enter geometry view modes before geometry is ready.
    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'depth' });
    expect(state.viewMode).toBe('rgb');

    state = editorReducer(state, { type: 'GEOMETRY_START' });
    expect(state.geometry.status).toBe('loading');

    // Replace image mid-inference, then deliver stale img-1 result.
    state = editorReducer(state, { type: 'IMPORT_SUCCESS', image: img2 });
    expect(state.geometry.status).toBe('idle');
    expect(state.viewMode).toBe('rgb');

    state = editorReducer(state, {
      type: 'GEOMETRY_SUCCESS',
      data: createStubGeometry('img-1'),
    });
    expect(state.geometry.status).toBe('idle');
    expect(state.geometry.data).toBeNull();

    // Deliver matching img-2 geometry.
    const geom2 = createStubGeometry('img-2', false);
    state = editorReducer(state, { type: 'GEOMETRY_START' });
    state = editorReducer(state, { type: 'GEOMETRY_SUCCESS', data: geom2 });
    expect(state.geometry.status).toBe('ready');

    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'pointcloud' });
    expect(state.viewMode).toBe('pointcloud');

    // Normals mode stays blocked if normals preview is absent.
    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'normals' });
    expect(state.viewMode).toBe('pointcloud');

    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'rgb' });
    expect(state.viewMode).toBe('rgb');
  });

  it('gates surface/brush tools cleanly, tracks paint undo/redo/export, and resets on image replacement', () => {
    const img1 = createStubImage('wall-1', 24, 24);
    const geom1 = createStubGeometry('wall-1');
    const scene = createSyntheticPlanarScene({
      width: 24,
      height: 24,
      planeOrigin: [0, 0, 3.0],
      planeNormal: [0, 0, -1],
    });
    const selection1 = buildSyntheticSurfaceSelection(scene, 10, 12);
    const selection2 = buildSyntheticSurfaceSelection(scene, 14, 12);

    // Surface selection still requires geometry, while Brush & Eraser work immediately once an image is loaded.
    let state = editorReducer(initialEditorState, { type: 'SET_ACTIVE_TOOL', tool: 'brush' });
    expect(state.activeTool).toBe('pointer');

    state = editorReducer(initialEditorState, { type: 'IMPORT_SUCCESS', image: img1 });
    state = editorReducer(state, { type: 'SET_ACTIVE_TOOL', tool: 'select-surface' });
    expect(state.activeTool).toBe('pointer');

    state = editorReducer(state, { type: 'SET_ACTIVE_TOOL', tool: 'brush' });
    expect(state.activeTool).toBe('brush');
    state = editorReducer(state, { type: 'SET_ACTIVE_TOOL', tool: 'eraser' });
    expect(state.activeTool).toBe('eraser');

    state = editorReducer(state, { type: 'GEOMETRY_START' });
    expect(state.activeTool).toBe('eraser');
    state = editorReducer(state, { type: 'GEOMETRY_SUCCESS', data: geom1 });

    // Selecting surfaces manually remains functional internally.
    state = editorReducer(state, { type: 'SET_ACTIVE_TOOL', tool: 'select-surface' });
    state = editorReducer(state, { type: 'PAINT_SELECT_SURFACE_START' });
    expect(state.paint.isSelectingSurface).toBe(true);

    state = editorReducer(state, { type: 'PAINT_SELECT_SURFACE', selection: selection1 });
    expect(state.paint.isSelectingSurface).toBe(false);
    expect(state.activeTool).toBe('select-surface');
    state = editorReducer(state, { type: 'PAINT_SELECT_SURFACE', selection: selection2 });
    expect(state.paint.surfaces.length).toBe(2);
    expect(state.activeTool).toBe('select-surface');

    const surface1Id = state.paint.surfaces[0]?.id;
    const surface2Id = state.paint.surfaces[1]?.id;
    if (!surface1Id || !surface2Id) {
      throw new Error('Expected two selected surfaces');
    }

    // Manual switch to brush/eraser transitions viewMode to rgb.
    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'depth' });
    state = editorReducer(state, { type: 'SET_ACTIVE_TOOL', tool: 'brush' });
    expect(state.activeTool).toBe('brush');
    expect(state.viewMode).toBe('rgb');
    state = editorReducer(state, { type: 'SET_ACTIVE_TOOL', tool: 'eraser' });
    expect(state.activeTool).toBe('eraser');

    // Commit multi-surface stroke batch + priority reorder + undo/redo + export state flags.
    const stroke: BrushStroke = {
      id: 'test-stroke-1',
      surfaceId: surface1Id,
      mode: 'paint',
      brush: { diameter: 0.2, color: '#ff4d4d', opacity: 0.9, hardness: 0.8 },
      points: [{ u: 0, v: 0 }],
    };
    state = editorReducer(state, { type: 'PAINT_COMMIT_STROKES', strokes: [stroke] });
    expect(state.paint.strokes.length).toBe(1);

    state = editorReducer(state, { type: 'PAINT_REORDER_SURFACES', fromIndex: 1, toIndex: 0 });
    expect(state.paint.surfaces[0]?.id).toBe(surface2Id);

    state = editorReducer(state, { type: 'PAINT_UNDO' });
    expect(state.paint.surfaces[0]?.id).toBe(surface1Id);
    state = editorReducer(state, { type: 'PAINT_UNDO' });
    expect(state.paint.strokes.length).toBe(0);

    state = editorReducer(state, { type: 'PAINT_REDO' });
    expect(state.paint.strokes.length).toBe(1);

    state = editorReducer(state, { type: 'PAINT_EXPORT_START' });
    expect(state.isExporting).toBe(true);
    state = editorReducer(state, { type: 'PAINT_EXPORT_DONE', error: 'Export failed' });
    expect(state.isExporting).toBe(false);
    expect(state.error).toBe('Export failed');

    // Replacing image clears paint document and resets tool to pointer.
    const img2 = createStubImage('wall-2', 24, 24);
    state = editorReducer(state, { type: 'IMPORT_SUCCESS', image: img2 });
    expect(state.paint.surfaces.length).toBe(0);
    expect(state.paint.activeSurfaceId).toBeNull();
    expect(state.activeTool).toBe('pointer');
  });

  it('manages appearance lifecycle, ignores stale completions, and supports lighting paint modes across undo/redo', () => {
    const img1 = createStubImage('scene-1', 24, 24);
    const img2 = createStubImage('scene-2', 24, 24);
    const geom1 = createStubGeometry('scene-1');
    const app1 = createStubAppearance('scene-1');

    let state = editorReducer(initialEditorState, { type: 'IMPORT_SUCCESS', image: img1 });
    state = editorReducer(state, { type: 'GEOMETRY_START' });
    state = editorReducer(state, { type: 'GEOMETRY_SUCCESS', data: geom1 });

    // Appearance views stay gated before inference completes.
    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'albedo' });
    expect(state.viewMode).toBe('rgb');

    state = editorReducer(state, { type: 'APPEARANCE_START' });
    expect(state.appearance.status).toBe('loading');

    // Stale completion for scene-1 after switching to scene-2 must be ignored.
    let staleState = editorReducer(state, { type: 'IMPORT_SUCCESS', image: img2 });
    staleState = editorReducer(staleState, { type: 'APPEARANCE_SUCCESS', data: app1 });
    expect(staleState.appearance.status).toBe('idle');
    expect(staleState.appearance.data).toBeNull();

    // Valid completion unlocks albedo/shading/residual view modes while preserving geometry.
    state = editorReducer(state, { type: 'APPEARANCE_SUCCESS', data: app1 });
    expect(state.appearance.status).toBe('ready');
    expect(state.geometry.status).toBe('ready');

    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'shading' });
    expect(state.viewMode).toBe('shading');
    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'residual' });
    expect(state.viewMode).toBe('residual');
    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'mesh' });
    expect(state.viewMode).toBe('mesh');
    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'rgb' });
    expect(state.viewMode).toBe('rgb');

    // Clean preview toggle hides overlays without erasing checkbox preferences.
    state = editorReducer(state, {
      type: 'PAINT_SET_OVERLAY_OPTIONS',
      patch: { showSupportOverlay: true, cleanPreview: true },
    });
    expect(state.paint.cleanPreview).toBe(true);
    expect(state.paint.showSupportOverlay).toBe(true);
    expect(state.paint.showFootprintPreview).toBe(false);

    // Switching compositing modes & texture strength works independently of stroke undo history.
    state = editorReducer(state, { type: 'PAINT_SET_MODE', mode: 'texture' });
    state = editorReducer(state, { type: 'PAINT_SET_TEXTURE_PRESERVATION', value: 0.4 });
    expect(state.paint.paintMode).toBe('texture');
    expect(state.paint.texturePreservation).toBeCloseTo(0.4, 5);

    const scene = createSyntheticPlanarScene({
      width: 24,
      height: 24,
      planeOrigin: [0, 0, 3.0],
      planeNormal: [0, 0, -1],
    });
    state = editorReducer(state, {
      type: 'PAINT_SELECT_SURFACE',
      selection: buildSyntheticSurfaceSelection(scene, 12, 12),
    });
    const surfId = state.paint.surfaces[0]?.id;
    if (!surfId) throw new Error('Expected surface');

    state = editorReducer(state, {
      type: 'PAINT_COMMIT_STROKE',
      stroke: {
        id: 'lit-stroke-1',
        surfaceId: surfId,
        mode: 'paint',
        brush: { diameter: 0.2, color: '#22aaee', opacity: 0.9, hardness: 0.8 },
        points: [{ u: 0, v: 0 }],
      },
    });
    expect(state.paint.strokes.length).toBe(1);

    state = editorReducer(state, { type: 'PAINT_SET_MODE', mode: 'flat' });
    expect(state.paint.paintMode).toBe('flat');
    state = editorReducer(state, { type: 'PAINT_UNDO' });
    expect(state.paint.strokes.length).toBe(0);
    state = editorReducer(state, { type: 'PAINT_REDO' });
    expect(state.paint.strokes.length).toBe(1);

    // Cancelling retains the last valid appearance and returns to RGB.
    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'albedo' });
    state = editorReducer(state, { type: 'APPEARANCE_CANCEL' });
    expect(state.appearance.status).toBe('ready');
    expect(state.appearance.data).toBe(app1);
    expect(state.viewMode).toBe('rgb');
  });

  it('allows immediate 2D brush painting on import and commits auto strokes cleanly across geometry transitions', () => {
    const img = createStubImage('auto-photo', 32, 32);
    const geom = createStubGeometry('auto-photo');

    let state = editorReducer(initialEditorState, { type: 'IMPORT_SUCCESS', image: img });
    state = editorReducer(state, { type: 'SET_ACTIVE_TOOL', tool: 'brush' });
    expect(state.activeTool).toBe('brush');

    state = editorReducer(state, {
      type: 'PAINT_COMMIT_AUTO_STROKE',
      anchorMode: 'fallback-2d',
      imageStroke: {
        id: 'pre-geom-2d',
        layer: 'fallback-2d',
        mode: 'paint',
        brush: { diameter: 20, color: '#ff5500', opacity: 0.9, hardness: 0.8 },
        layerWidth: 32,
        layerHeight: 32,
        bounds: { minX: 4, minY: 4, maxX: 8, maxY: 8 },
        alphaMask: new Uint8Array(25).fill(255),
      },
    });
    expect(state.paint.lastAnchorMode).toBe('fallback-2d');
    expect(state.paint.imageStrokes.length).toBe(1);

    // Running geometry preserves brush tool and existing 2D paint!
    state = editorReducer(state, { type: 'GEOMETRY_START' });
    expect(state.activeTool).toBe('brush');
    expect(state.paint.imageStrokes.length).toBe(1);
    state = editorReducer(state, { type: 'GEOMETRY_SUCCESS', data: geom });
    expect(state.activeTool).toBe('brush');

    // Undo works consistently back through auto strokes while keeping Brush active.
    state = editorReducer(state, { type: 'PAINT_UNDO' });
    expect(state.paint.imageStrokes.length).toBe(0);
    expect(state.activeTool).toBe('brush');
  });

  it('manages independent artwork canvas editing, placements, and preserves artworks across photo replacement', () => {
    const photoA = createStubImage('photo-a', 400, 300);
    const photoB = createStubImage('photo-b', 640, 480);

    // Create a blank drawn artwork and open canvas even before importing a photo.
    const art = ArtworkModel.createBlank({ name: 'Badge', width: 256, height: 256 });
    let state = editorReducer(initialEditorState, {
      type: 'ARTWORK_ADD',
      artwork: art,
      openCanvas: true,
    });
    expect(state.workspaceMode).toBe('artwork');
    expect(state.activeTool).toBe('brush');

    // Draw stroke, undo/redo on drawn artwork directly in reducer.
    state = editorReducer(state, {
      type: 'ARTWORK_COMMIT_STROKE',
      stroke: {
        id: 'badge-s1',
        surfaceId: art.id,
        mode: 'paint',
        brush: { diameter: 16, color: '#ff00aa', opacity: 1, hardness: 0.9 },
        points: [{ u: 128, v: 128 }],
      },
    });
    expect(
      state.paint.artworks[0]?.kind === 'drawn' && state.paint.artworks[0].strokes.length,
    ).toBe(1);
    state = editorReducer(state, { type: 'ARTWORK_UNDO' });
    expect(
      state.paint.artworks[0]?.kind === 'drawn' && state.paint.artworks[0].strokes.length,
    ).toBe(0);
    state = editorReducer(state, { type: 'ARTWORK_REDO' });
    expect(
      state.paint.artworks[0]?.kind === 'drawn' && state.paint.artworks[0].strokes.length,
    ).toBe(1);

    // Import photoA and place artwork onto photoA.
    state = editorReducer(state, { type: 'IMPORT_SUCCESS', image: photoA });
    expect(state.workspaceMode).toBe('photo');
    expect(state.paint.artworks.length).toBe(1);

    const activeArt = state.paint.artworks[0];
    if (!activeArt) throw new Error('Expected preserved artwork');
    const placement = createAutomaticArtworkPlacement({
      artwork: activeArt,
      imagePoint: { x: 200, y: 150 },
      imageSize: { width: 400, height: 300 },
      geometry: null,
    });
    state = editorReducer(state, { type: 'PLACEMENT_ADD', placement });
    expect(state.paint.artworkPlacements.length).toBe(1);
    expect(state.paint.activePlacementId).toBe(placement.id);

    // Replacing photoA with photoB resets photoA placements while preserving the artwork asset.
    state = editorReducer(state, { type: 'IMPORT_SUCCESS', image: photoB });
    expect(state.paint.artworkPlacements.length).toBe(0);
    expect(state.paint.artworks.length).toBe(1);
    expect(state.paint.artworks[0]?.id).toBe(art.id);
  });

  it('creates brush objects, switches to brush tool, and reorders unified scene objects across undo/redo', () => {
    const photo = createStubImage('scene', 400, 300);
    const art = ArtworkModel.createBlank({ name: 'Sticker', width: 128, height: 128 });
    let state = editorReducer(initialEditorState, { type: 'IMPORT_SUCCESS', image: photo });
    state = editorReducer(state, { type: 'ARTWORK_ADD', artwork: art, openCanvas: false });

    const placement = createAutomaticArtworkPlacement({
      artwork: art,
      imagePoint: { x: 200, y: 150 },
      imageSize: { width: 400, height: 300 },
      geometry: null,
    });
    state = editorReducer(state, { type: 'PLACEMENT_ADD', placement });
    expect(state.activeTool).toBe('pointer');
    expect(state.paint.sceneOrder).toEqual([{ kind: 'artwork', id: placement.id }]);

    // Creating a new brush object puts it frontmost, clears placement selection, and activates brush tool.
    state = editorReducer(state, { type: 'PAINT_CREATE_BRUSH_OBJECT', label: 'Highlights' });
    expect(state.activeTool).toBe('brush');
    expect(state.paint.activePlacementId).toBeNull();
    const brushId = state.paint.activeBrushObjectId;
    if (!brushId) throw new Error('Expected active brush object');
    expect(state.paint.sceneOrder).toEqual([
      { kind: 'brush', id: brushId },
      { kind: 'artwork', id: placement.id },
    ]);

    // Reordering a brush object behind artwork, toggling visibility, selecting, removing, and undoing.
    state = editorReducer(state, { type: 'PAINT_REORDER_SCENE_OBJECT', fromIndex: 0, toIndex: 1 });
    expect(state.paint.sceneOrder).toEqual([
      { kind: 'artwork', id: placement.id },
      { kind: 'brush', id: brushId },
    ]);
    state = editorReducer(state, { type: 'PAINT_TOGGLE_BRUSH_VISIBILITY', brushObjectId: brushId });
    expect(state.paint.brushObjects[0]?.visible).toBe(false);

    state = editorReducer(state, {
      type: 'PLACEMENT_TOGGLE_VISIBILITY',
      placementId: placement.id,
    });
    expect(state.paint.artworkPlacements[0]?.visible).toBe(false);

    state = editorReducer(state, { type: 'PAINT_UNDO' });
    expect(state.paint.artworkPlacements[0]?.visible).toBe(true);
    state = editorReducer(state, { type: 'PAINT_UNDO' });
    expect(state.paint.brushObjects[0]?.visible).toBe(true);
  });
});

describe('inference retries', () => {
  it('retains valid maps while loading, after cancellation and after an error', () => {
    const image = createStubImage('retry', 100, 100);
    const geometry = createStubGeometry(image.id);
    const appearance = createStubAppearance(image.id);
    let state = editorReducer(initialEditorState, { type: 'IMPORT_SUCCESS', image });
    state = editorReducer(state, { type: 'GEOMETRY_SUCCESS', data: geometry });
    state = editorReducer(state, { type: 'APPEARANCE_SUCCESS', data: appearance });
    state = editorReducer(state, { type: 'GEOMETRY_START' });
    state = editorReducer(state, { type: 'APPEARANCE_START' });
    expect(state.geometry.data).toBe(geometry);
    expect(state.appearance.data).toBe(appearance);
    state = editorReducer(state, { type: 'GEOMETRY_CANCEL' });
    state = editorReducer(state, { type: 'APPEARANCE_CANCEL' });
    expect(state.geometry.status).toBe('ready');
    expect(state.appearance.status).toBe('ready');
    state = editorReducer(state, {
      type: 'GEOMETRY_ERROR',
      imageId: image.id,
      message: 'Unavailable',
    });
    state = editorReducer(state, {
      type: 'APPEARANCE_ERROR',
      imageId: image.id,
      message: 'Unavailable',
    });
    expect(state.geometry.data).toBe(geometry);
    expect(state.appearance.data).toBe(appearance);
  });
});

it('keeps the geometry used by existing surface edits when reconstruction settings change', () => {
  const image = createStubImage('anchored', 100, 100);
  const geometry = createStubGeometry(image.id);
  let state = editorReducer(initialEditorState, { type: 'IMPORT_SUCCESS', image });
  state = editorReducer(state, { type: 'GEOMETRY_SUCCESS', data: geometry });
  const scene = createSyntheticPlanarScene({
    width: 24,
    height: 24,
    planeOrigin: [0, 0, 3],
    planeNormal: [0, 0, -1],
  });
  state = editorReducer(state, {
    type: 'PAINT_SELECT_SURFACE',
    selection: buildSyntheticSurfaceSelection(scene, 12, 12),
  });
  state = editorReducer(state, { type: 'GEOMETRY_START' });
  state = editorReducer(state, {
    type: 'GEOMETRY_SUCCESS',
    data: { ...geometry, metadata: { ...geometry.metadata, id: 'different' } },
  });
  expect(state.geometry.data).toBe(geometry);
  expect(state.geometry.error).toBeNull();
  state = editorReducer(state, { type: 'ACTIVATE_GEOMETRY', id: 'different' });
  expect(state.geometry.data).toBe(geometry);
  expect(state.geometry.error).toContain('Existing surface edits');
});

describe('video and reconstruction state transitions', () => {
  function createStubVideo(id: string): LoadedVideo {
    return {
      id,
      sourceFile: {} as File,
      streamUrl: `/api/videos/${id}/stream`,
      metadata: {
        video_id: id,
        filename: `${id}.mp4`,
        mime_type: 'video/mp4',
        container_format: 'mov',
        codec_name: 'h264',
        width: 640,
        height: 360,
        processing_width: 640,
        processing_height: 360,
        rotation_deg: 0,
        duration_sec: 2.0,
        nominal_fps: 30,
        is_vfr: false,
        frame_count: 10,
        file_size_bytes: 102400,
        frames: Array.from({ length: 10 }, (_, idx) => ({
          index: idx,
          timestamp_sec: idx * 0.2,
          pts: idx,
          duration_sec: 0.2,
          is_keyframe: idx % 5 === 0,
        })),
      },
    };
  }

  function createStubReconstruction(videoId: string): VideoReconstructionData {
    const id4 = [
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ];
    const k = [
      [1, 0, 0.5],
      [0, 1, 0.5],
      [0, 0, 1],
    ];
    return {
      metadata: {
        reconstruction_id: 'recon_1',
        video_id: videoId,
        backend: 'vggt',
        model_id: 'facebook/VGGT-1B',
        created_at_iso: '2026-11-20T00:00:00Z',
        camera_convention: 'opencv',
        depth_convention: 'camera_z',
        scale_unit: 'arbitrary',
        point_count: 2,
        map_width: 32,
        map_height: 24,
        keyframe_indices: [0, 5],
        poses: [
          {
            frame_index: 0,
            timestamp_sec: 0,
            is_keyframe: true,
            provenance: 'measured',
            camera_to_world: id4,
            world_to_camera: id4,
            intrinsics: k,
            confidence: 0.9,
            tracked_inliers: 0,
            median_reprojection_error_px: null,
          },
        ],
      },
      pointCloud: {
        points: new Float32Array([0, 0, 2, 1, 0, 2]),
        colors: new Uint8Array([255, 255, 255, 255, 255, 255]),
        confidence: new Float32Array([0.9, 0.9]),
        pointCount: 2,
      },
    };
  }

  it('imports video cleanly, clears prior image state, and clamps frame index', () => {
    const image = createStubImage('img_1', 100, 100);
    const video = createStubVideo('vid_1');
    let state = editorReducer(initialEditorState, { type: 'IMPORT_SUCCESS', image });
    state = editorReducer(state, { type: 'VIDEO_IMPORT_SUCCESS', video });

    expect(state.image).toBeNull();
    expect(state.video.data?.id).toBe('vid_1');
    expect(state.video.activeFrameIndex).toBe(0);

    state = editorReducer(state, { type: 'VIDEO_SET_FRAME_INDEX', frameIndex: 99 });
    expect(state.video.activeFrameIndex).toBe(9);
    state = editorReducer(state, { type: 'VIDEO_SET_FRAME_INDEX', frameIndex: -5 });
    expect(state.video.activeFrameIndex).toBe(0);
  });

  it('gates 3D and depth modes until reconstruction completes and ignores stale results', () => {
    const video = createStubVideo('vid_1');
    let state = editorReducer(initialEditorState, { type: 'VIDEO_IMPORT_SUCCESS', video });
    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'pointcloud' });
    expect(state.viewMode).toBe('rgb');

    // Stale reconstruction for another video must be ignored
    const staleRecon = createStubReconstruction('vid_other');
    state = editorReducer(state, {
      type: 'VIDEO_RECON_SUCCESS',
      videoId: 'vid_other',
      data: staleRecon,
    });
    expect(state.video.reconstruction).toBeNull();

    const recon = createStubReconstruction('vid_1');
    state = editorReducer(state, { type: 'VIDEO_RECON_SUCCESS', videoId: 'vid_1', data: recon });
    expect(state.video.reconstruction).toBe(recon);

    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'pointcloud' });
    expect(state.viewMode).toBe('pointcloud');
    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'depth' });
    expect(state.viewMode).toBe('depth');
  });

  it('manages video surface selection, anchored placements, undo/redo, and source switching', () => {
    const video = createStubVideo('vid_1');
    const recon = createStubReconstruction('vid_1');
    const art = ArtworkModel.createBlank({ name: 'Sticker', width: 128, height: 128 });

    let state = editorReducer(initialEditorState, { type: 'VIDEO_IMPORT_SUCCESS', video });
    state = editorReducer(state, { type: 'ARTWORK_ADD', artwork: art, openCanvas: false });

    // Surface selection gated until reconstruction is ready
    state = editorReducer(state, { type: 'SET_ACTIVE_TOOL', tool: 'select-surface' });
    expect(state.activeTool).toBe('pointer');

    state = editorReducer(state, { type: 'VIDEO_RECON_SUCCESS', videoId: 'vid_1', data: recon });
    state = editorReducer(state, { type: 'VIDEO_SET_PLAYING', playing: true });
    state = editorReducer(state, { type: 'SET_ACTIVE_TOOL', tool: 'select-surface' });
    expect(state.activeTool).toBe('select-surface');
    expect(state.video.isPlaying).toBe(false);

    const anchor = {
      reconstructionId: 'recon_1',
      referenceFrameIndex: 0,
      referenceTimestampSec: 0,
      sourceImagePoint: { x: 320, y: 180 },
      worldPosition: [0, 0, 2] as [number, number, number],
      worldNormal: [0, 0, -1] as [number, number, number],
      frame: new PlaneFrame([0, 0, 2], [0, 0, -1], [1, 0, 0], [0, 1, 0]),
      kind: 'planar' as const,
      curvedPatch: null,
      rmsError: 0.002,
      confidence: 0.9,
      localOffsetU: 0,
      localOffsetV: 0,
      baseWidthWorld: 0.5,
      baseHeightWorld: 0.5,
      occlusionEnabled: true,
    };
    state = editorReducer(state, { type: 'VIDEO_SELECT_SURFACE_SUCCESS', anchor });
    expect(state.video.selectedSurface?.reconstructionId).toBe('recon_1');

    const placement = {
      id: 'vp_1',
      label: 'Sticker #1',
      artworkId: art.id,
      visible: true,
      scale: 1,
      rotationRad: 0,
      opacity: 1,
      anchor,
    };
    state = editorReducer(state, { type: 'VIDEO_PLACEMENT_ADD', placement });
    expect(state.video.placements).toHaveLength(1);
    expect(state.video.activePlacementId).toBe('vp_1');
    expect(state.video.selectedSurface).toBeNull();
    expect(state.activeTool).toBe('pointer');

    const placement2 = {
      ...placement,
      id: 'vp_2',
      label: 'Sticker #2',
    };
    state = editorReducer(state, { type: 'VIDEO_PLACEMENT_ADD', placement: placement2 });
    expect(state.video.placements.map((p) => p.id)).toEqual(['vp_2', 'vp_1']);

    // Reorder stacking priority and verify undo/redo restores order
    state = editorReducer(state, { type: 'VIDEO_PLACEMENT_REORDER', fromIndex: 0, toIndex: 1 });
    expect(state.video.placements.map((p) => p.id)).toEqual(['vp_1', 'vp_2']);
    state = editorReducer(state, { type: 'VIDEO_PLACEMENT_UNDO' });
    expect(state.video.placements.map((p) => p.id)).toEqual(['vp_2', 'vp_1']);

    const updated = { ...placement, scale: 1.8 };
    state = editorReducer(state, {
      type: 'VIDEO_PLACEMENT_UPDATE',
      placement: updated,
      recordHistory: true,
    });
    expect(state.video.placements[1]?.scale).toBe(1.8);

    state = editorReducer(state, { type: 'VIDEO_PLACEMENT_UNDO' });
    expect(state.video.placements[1]?.scale).toBe(1);
    state = editorReducer(state, { type: 'VIDEO_PLACEMENT_REDO' });
    expect(state.video.placements[1]?.scale).toBe(1.8);

    // Resizing artwork updates video placement baseHeightWorld proportionally
    const resizedArt = ArtworkModel.resizeDrawn(art, 256, 512);
    state = editorReducer(state, { type: 'ARTWORK_UPDATE', artwork: resizedArt });
    expect(state.video.placements[1]?.anchor.baseHeightWorld).toBeCloseTo(1.0, 5);

    // Removing artwork cascades to video placements
    state = editorReducer(state, { type: 'ARTWORK_REMOVE', artworkId: art.id });
    expect(state.video.placements).toHaveLength(0);

    // Switching back to image resets video state without breaking artwork library
    const img = createStubImage('img_after', 100, 100);
    state = editorReducer(state, { type: 'IMPORT_SUCCESS', image: img });
    expect(state.video.data).toBeNull();
    expect(state.video.placements).toHaveLength(0);
    expect(state.image?.id).toBe('img_after');
  });

  it('manages SLERP pose mode, depth fusion parameters, 3D mesh state, and paused still-frame edit round-trips', () => {
    const video = createStubVideo('vid_still');
    const recon = {
      ...createStubReconstruction('vid_still'),
      metadata: {
        ...createStubReconstruction('vid_still').metadata,
        pose_mode: 'slerp' as const,
      },
    };
    const frame0Img = createStubImage('vid_still_f0', 640, 360);
    const frame2Img = createStubImage('vid_still_f2', 640, 360);
    const frame0Geom = createStubGeometry('vid_still_f0');
    const frame2Geom = createStubGeometry('vid_still_f2');
    const art = ArtworkModel.createBlank({ name: 'Logo', width: 64, height: 64 });

    let state = editorReducer(initialEditorState, { type: 'VIDEO_IMPORT_SUCCESS', video });
    state = editorReducer(state, { type: 'ARTWORK_ADD', artwork: art, openCanvas: false });
    state = editorReducer(state, { type: 'VIDEO_SET_POSE_MODE', poseMode: 'slerp' });
    expect(state.video.poseMode).toBe('slerp');

    state = editorReducer(state, {
      type: 'VIDEO_RECON_SUCCESS',
      videoId: 'vid_still',
      data: recon,
    });
    expect(state.video.poseMode).toBe('slerp');

    // Multi-view depth fusion parameters & completion
    state = editorReducer(state, {
      type: 'VIDEO_SET_FUSION_PARAMS',
      patch: { sourceViews: 6, minValidViews: 2, maxReprojErrorPx: 1.5, max3dDistPct: 4.5 },
    });
    expect(state.video.fusionParams.sourceViews).toBe(6);
    expect(state.video.fusionParams.max3dDistPct).toBe(4.5);

    state = editorReducer(state, { type: 'VIDEO_FUSION_START', reconstructionId: 'recon_1' });
    expect(state.video.fusionStatus).toBe('loading');
    state = editorReducer(state, {
      type: 'VIDEO_FUSION_SUCCESS',
      reconstructionId: 'recon_1',
      fusion: {
        fusionId: 'fusion_1',
        reconstructionId: 'recon_1',
        meanCameraDistance: 0.25,
        max3dDistance: 0.0125,
        pointCount: 512,
        frameIndices: [0, 1, 2],
        pointCloud: {
          points: new Float32Array(512 * 3),
          colors: new Uint8Array(512 * 3),
          normals: new Float32Array(512 * 3),
          confidence: new Float32Array(512).fill(0.9),
          pointCount: 512,
        },
      },
    });
    expect(state.video.fusionStatus).toBe('ready');
    expect(state.video.fusion?.pointCount).toBe(512);

    // Build 3D mesh and switch into Mesh view mode
    state = editorReducer(state, {
      type: 'VIDEO_SET_MESH_PARAMS',
      patch: { method: 'poisson', poissonDepth: 6 },
    });
    state = editorReducer(state, { type: 'VIDEO_MESH_START', reconstructionId: 'recon_1' });
    state = editorReducer(state, {
      type: 'VIDEO_MESH_SUCCESS',
      reconstructionId: 'recon_1',
      mesh: {
        meshId: 'mesh_1',
        reconstructionId: 'recon_1',
        fusionId: 'fusion_1',
        method: 'poisson',
        engineUsed: 'native',
        vertexCount: 4,
        faceCount: 2,
        vertices: new Float32Array(12),
        faces: new Uint32Array([0, 1, 2, 0, 2, 3]),
        normals: new Float32Array(12),
        colors: new Uint8Array(12),
      },
    });
    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'mesh' });
    expect(state.viewMode).toBe('mesh');

    // Enter paused still-frame editing at frame 0 and draw an identical still-image brush stroke
    state = editorReducer(state, {
      type: 'VIDEO_ENTER_STILL_FRAME',
      frameIndex: 0,
      image: frame0Img,
      geometry: frame0Geom,
      activateTool: 'brush',
    });
    expect(state.video.isEditingStillFrame).toBe(true);
    expect(state.image?.id).toBe('vid_still_f0');
    expect(state.activeTool).toBe('brush');
    expect(state.viewMode).toBe('rgb');

    const surface = buildSyntheticSurfaceSelection(
      createSyntheticPlanarScene({
        width: 32,
        height: 24,
        planeOrigin: [0, 0, 2],
        planeNormal: [0, 0, -1],
      }),
      16,
      12,
    );
    const stroke: BrushStroke = {
      id: 'still_stroke_1',
      surfaceId: 'surf_1',
      brush: { diameter: 0.2, color: '#38bdf8', opacity: 1, hardness: 1 },
      points: [{ u: 0, v: 0 }],
    };
    state = editorReducer(state, {
      type: 'PAINT_COMMIT_AUTO_STROKE',
      anchorMode: 'planar',
      newPlanarSurface: {
        id: 'surf_1',
        label: 'Surface 1',
        colorIndex: 0,
        frame: surface.frame,
        baseFootprint: surface.suggestedFootprint,
        extentScale: 1,
        supportMask: surface.supportMask,
        inlierCount: surface.inlierCount,
        rmsError: surface.rmsError,
        referenceBrushDiameter: surface.referenceBrushDiameter,
      },
      planarStroke: stroke,
    });
    expect(state.paint.strokes).toHaveLength(1);

    // Switch to frame 2 -> frame 0 edits snapshot and frame 2 opens blank
    state = editorReducer(state, {
      type: 'VIDEO_ENTER_STILL_FRAME',
      frameIndex: 2,
      image: frame2Img,
      geometry: frame2Geom,
    });
    expect(state.video.activeFrameIndex).toBe(2);
    expect(state.paint.strokes).toHaveLength(0);
    expect(state.video.frameEditSessions[0]?.paint.strokes).toHaveLength(1);

    // Returning to frame 0 restores the exact paused session edits and geometry
    state = editorReducer(state, {
      type: 'VIDEO_ENTER_STILL_FRAME',
      frameIndex: 0,
      image: frame0Img,
    });
    expect(state.paint.strokes).toHaveLength(1);
    expect(state.geometry.data?.imageId).toBe('vid_still_f0');

    // Starting playback exits still-frame edit, preserves frameEditSessions + global artworks
    state = editorReducer(state, { type: 'VIDEO_SET_PLAYING', playing: true });
    expect(state.video.isPlaying).toBe(true);
    expect(state.video.isEditingStillFrame).toBe(false);
    expect(state.image).toBeNull();
    expect(state.paint.strokes).toHaveLength(0);
    expect(state.paint.artworks).toHaveLength(1);
    expect(state.video.frameEditSessions[0]?.paint.strokes).toHaveLength(1);

    // Defaults reflect keyframe-first fusion and Screened Poisson mesh
    expect(initialEditorState.video.fusionParams.keyframesOnly).toBe(true);
    expect(initialEditorState.video.meshParams.method).toBe('poisson');

    // Re-enter frame 0, then remove frame 0 session -> clears active frame paint and session
    state = editorReducer(state, {
      type: 'VIDEO_ENTER_STILL_FRAME',
      frameIndex: 0,
      image: frame0Img,
    });
    expect(state.paint.strokes).toHaveLength(1);
    state = editorReducer(state, {
      type: 'VIDEO_SET_COMPILED_LAYERS',
      layers: [
        {
          id: 'layer_f0',
          sourceFrameIndex: 0,
          label: 'Brush 1',
          kind: 'mesh',
          revisionKey: 'r1',
          opacity: 1,
          visible: true,
          verticesThreejs: new Float32Array(0),
          uvs: new Float32Array(0),
          indices: new Uint32Array(0),
          texWidth: 1,
          texHeight: 1,
          rgbaPremul: new Uint8Array(4),
          occlusionEnabled: true,
        },
      ],
    });
    state = editorReducer(state, { type: 'VIDEO_REMOVE_FRAME_SESSION', frameIndex: 0 });
    expect(state.video.frameEditSessions[0]).toBeUndefined();
    expect(state.video.compiledWorldLayers).toHaveLength(0);
    expect(state.paint.strokes).toHaveLength(0);
    expect(state.paint.artworks).toHaveLength(1);
  });

  it('recovers loading flags, rejects stale image responses, pauses playback for artwork, and exits stale still sessions', () => {
    const imgA = createStubImage('photo_a', 100, 80);
    const imgB = createStubImage('photo_b', 120, 90);
    const geomA = createStubGeometry('photo_a');
    const appA = createStubAppearance('photo_a');

    // Photo multi-step menu navigation + image replacement with late/stale async results
    let state = editorReducer(initialEditorState, { type: 'IMPORT_SUCCESS', image: imgA });
    state = editorReducer(state, { type: 'GEOMETRY_START' });
    state = editorReducer(state, { type: 'GEOMETRY_SUCCESS', data: geomA });
    state = editorReducer(state, { type: 'SET_VIEW_MODE', mode: 'normals' });
    expect(state.viewMode).toBe('normals');
    state = editorReducer(state, { type: 'SET_ACTIVE_TOOL', tool: 'select-surface' });
    expect(state.viewMode).toBe('rgb');

    // Start new geometry + appearance inference, then trigger replace import that fails
    state = editorReducer(state, { type: 'GEOMETRY_START' });
    state = editorReducer(state, { type: 'APPEARANCE_START' });
    state = editorReducer(state, { type: 'IMPORT_START' });
    expect(state.geometry.status).toBe('ready');
    expect(state.appearance.status).toBe('idle');
    state = editorReducer(state, { type: 'IMPORT_ERROR', message: 'Corrupt upload' });
    expect(state.isLoading).toBe(false);
    expect(state.image).toBe(imgA);

    // Replace photoA with photoB -> late responses for photoA must be ignored
    state = editorReducer(state, { type: 'IMPORT_SUCCESS', image: imgB });
    state = editorReducer(state, { type: 'GEOMETRY_SUCCESS', data: geomA });
    state = editorReducer(state, { type: 'APPEARANCE_SUCCESS', data: appA });
    expect(state.geometry.data).toBeNull();
    expect(state.appearance.data).toBeNull();

    // Video playback -> open artwork pauses video; cancel keyframe loading recovers status
    const video = createStubVideo('vid_nav');
    const reconA = createStubReconstruction('vid_nav');
    const reconB = {
      ...reconA,
      metadata: { ...reconA.metadata, reconstruction_id: 'recon_2' },
    };
    state = editorReducer(state, { type: 'VIDEO_IMPORT_SUCCESS', video });
    state = editorReducer(state, {
      type: 'VIDEO_RECON_SUCCESS',
      videoId: 'vid_nav',
      data: reconA,
    });
    state = editorReducer(state, { type: 'VIDEO_KF_GEOMETRY_START' });
    expect(state.video.keyframeGeometryStatus).toBe('loading');
    state = editorReducer(state, {
      type: 'VIDEO_KF_GEOMETRY_CANCEL',
      reconstructionId: reconA.metadata.reconstruction_id,
    });
    expect(state.video.keyframeGeometryStatus).toBe('idle');

    state = editorReducer(state, { type: 'VIDEO_SET_PLAYING', playing: true });
    expect(state.video.isPlaying).toBe(true);
    state = editorReducer(state, { type: 'SET_WORKSPACE_MODE', mode: 'artwork' });
    expect(state.video.isPlaying).toBe(false);

    // Re-running VGGT reconstruction to a new reconId while paused exits stale still frame
    const frame0Img = createStubImage('vid_nav_f0', 640, 360);
    state = editorReducer(state, { type: 'SET_WORKSPACE_MODE', mode: 'photo' });
    state = editorReducer(state, {
      type: 'VIDEO_ENTER_STILL_FRAME',
      frameIndex: 0,
      image: frame0Img,
      geometry: createStubGeometry('vid_nav_f0'),
    });
    expect(state.video.isEditingStillFrame).toBe(true);
    state = editorReducer(state, {
      type: 'VIDEO_RECON_SUCCESS',
      videoId: 'vid_nav',
      data: reconB,
    });
    expect(state.video.isEditingStillFrame).toBe(false);
    expect(state.image).toBeNull();
    expect(state.geometry.data).toBeNull();

    // Switching reconstruction backend and toggling dynamic occlusion preserve valid state.
    state = editorReducer(state, { type: 'VIDEO_SET_BACKEND', backend: 'vggt-nc' });
    expect(state.video.backend).toBe('vggt-nc');
    state = editorReducer(state, { type: 'VIDEO_SET_BACKEND', backend: 'vipe' });
    expect(state.video.backend).toBe('vipe');
    state = editorReducer(state, { type: 'VIDEO_SET_BACKEND', backend: 'colmap' });
    expect(state.video.backend).toBe('colmap');
    state = editorReducer(state, { type: 'VIDEO_OCCLUSION_TOGGLE', enabled: false });
    expect(state.video.occlusionEnabled).toBe(false);

    // Starting mesh generation and cancelling resets meshStatus cleanly; starting recon clears stale sub-job busy flags
    const reconId = reconB.metadata.reconstruction_id;
    state = editorReducer(state, { type: 'VIDEO_MESH_START', reconstructionId: reconId });
    expect(state.video.meshStatus).toBe('loading');
    state = editorReducer(state, { type: 'VIDEO_MESH_CANCEL' });
    expect(state.video.meshStatus).toBe('idle');

    state = editorReducer(state, { type: 'VIDEO_FUSION_START', reconstructionId: reconId });
    state = editorReducer(state, { type: 'VIDEO_OCCLUSION_START', reconstructionId: reconId });
    state = editorReducer(state, { type: 'VIDEO_RECON_START', videoId: 'vid_nav' });
    expect(state.video.reconstructionStatus).toBe('loading');
    expect(state.video.fusionStatus).toBe('idle');
    expect(state.video.occlusionStatus).toBe('idle');
  });
});
