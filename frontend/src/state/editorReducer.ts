import {
  IDENTITY_TRANSFORM,
  ZOOM_STEP_FACTOR,
  computeActualSizeTransform,
  computeFitTransform,
  getEffectiveZoomBounds,
  reconcileTransformOnResize,
  zoomAtPoint,
} from '../editor/viewportTransforms';
import type { AutoAnchorMode } from '../geometry/autoSurfaceAnchor';
import type { SurfaceSelectionResult } from '../geometry/planeFrame';
import { type Artwork, ArtworkModel } from '../painting/artwork';
import type { ArtworkPlacement } from '../painting/artworkPlacement';
import type { BrushStroke } from '../painting/brushEngine';
import type { ImageSpaceStroke } from '../painting/imageSpacePaint';
import type { PlanarDecalSurface } from '../painting/planarDecal';
import {
  type BrushUiConfig,
  PaintDocument,
  type PaintDocumentState,
} from '../painting/paintDocument';
import type {
  AppearanceData,
  AppearanceState,
  EditorTool,
  GeometryData,
  GeometryState,
  LoadedImage,
  PaintMode,
  Point2D,
  Size2D,
  VideoModel,
  ViewMode,
  ViewportTransform,
  WorkspaceMode,
  ZoomMode,
} from '../types/editor';
import type {
  DepthAlignmentInfo,
  DepthFusionData,
  DepthFusionParams,
  DynamicOcclusionData,
  KeyframePreviewResult,
  LoadedVideo,
  MeshBuildParams,
  PoseMode,
  ReconstructionJob,
  VideoArtworkPlacement,
  VideoFrameEditSession,
  VideoGeometryMode,
  VideoKeyframeDepthPreview,
  VideoKeyframeGeometry,
  VideoPlacementHistorySnapshot,
  VideoPlacementTracking,
  VideoReconstructedMesh,
  VideoReconstructionData,
  VideoState,
  VideoSurfaceAnchor,
  WorldBakedLayer,
} from '../types/video';

export interface EditorState {
  image: LoadedImage | null;
  video: VideoState;
  isLoading: boolean;
  isExporting: boolean;
  error: string | null;
  transform: ViewportTransform;
  zoomMode: ZoomMode;
  viewportSize: Size2D;
  workspaceMode: WorkspaceMode;
  activeTool: EditorTool;
  viewMode: ViewMode;
  geometry: GeometryState;
  geometryResults: GeometryData[];
  comparisonGeometryId: string | null;
  appearance: AppearanceState;
  paint: PaintDocumentState;
}

export type EditorAction =
  | { type: 'IMPORT_START' }
  | { type: 'IMPORT_SUCCESS'; image: LoadedImage }
  | { type: 'IMPORT_ERROR'; message: string }
  | { type: 'CLEAR_ERROR' }
  | { type: 'SET_VIEWPORT_SIZE'; size: Size2D }
  | { type: 'SET_TRANSFORM'; transform: ViewportTransform; zoomMode?: ZoomMode }
  | { type: 'FIT_TO_SCREEN' }
  | { type: 'ZOOM_ACTUAL_SIZE' }
  | { type: 'ZOOM_STEP'; direction: 'in' | 'out'; anchor?: Point2D }
  | { type: 'SET_ACTIVE_TOOL'; tool: EditorTool }
  | { type: 'SET_VIEW_MODE'; mode: ViewMode }
  | { type: 'GEOMETRY_START' }
  | { type: 'GEOMETRY_SUCCESS'; data: GeometryData }
  | { type: 'GEOMETRY_ERROR'; imageId: string; message: string }
  | { type: 'GEOMETRY_CANCEL' }
  | { type: 'SET_GEOMETRY_COMPARISON'; id: string }
  | { type: 'ACTIVATE_GEOMETRY'; id: string }
  | { type: 'APPEARANCE_START' }
  | { type: 'APPEARANCE_SUCCESS'; data: AppearanceData }
  | { type: 'APPEARANCE_ERROR'; imageId: string; message: string }
  | { type: 'APPEARANCE_CANCEL' }
  | { type: 'PAINT_SELECT_SURFACE_START' }
  | { type: 'PAINT_SELECT_SURFACE'; selection: SurfaceSelectionResult }
  | { type: 'PAINT_SELECT_SURFACE_ERROR'; reason: string }
  | { type: 'PAINT_SET_ACTIVE_SURFACE'; surfaceId: string }
  | { type: 'PAINT_REMOVE_SURFACE'; surfaceId: string }
  | { type: 'PAINT_REORDER_SURFACES'; fromIndex: number; toIndex: number }
  | { type: 'PAINT_SET_FOOTPRINT_EXTENT'; surfaceId: string; extentScale: number }
  | { type: 'PAINT_SET_BRUSH_CONFIG'; patch: Partial<BrushUiConfig> }
  | { type: 'PAINT_SET_MODE'; mode: PaintMode }
  | { type: 'PAINT_SET_TEXTURE_PRESERVATION'; value: number }
  | {
      type: 'PAINT_SET_OVERLAY_OPTIONS';
      patch: {
        showSupportOverlay?: boolean;
        showFootprintPreview?: boolean;
        cleanPreview?: boolean;
      };
    }
  | { type: 'PAINT_COMMIT_STROKE'; stroke: BrushStroke }
  | { type: 'PAINT_COMMIT_STROKES'; strokes: BrushStroke[] }
  | {
      type: 'PAINT_COMMIT_AUTO_STROKE';
      anchorMode: AutoAnchorMode;
      newPlanarSurface?: PlanarDecalSurface | null;
      planarStroke?: BrushStroke | null;
      imageStroke?: ImageSpaceStroke | null;
    }
  | { type: 'PAINT_UNDO' }
  | { type: 'PAINT_REDO' }
  | { type: 'PAINT_EXPORT_START' }
  | { type: 'PAINT_EXPORT_DONE'; error?: string }
  | { type: 'SET_WORKSPACE_MODE'; mode: WorkspaceMode; artworkId?: string | null }
  | { type: 'ARTWORK_ADD'; artwork: Artwork; openCanvas?: boolean }
  | { type: 'ARTWORK_UPDATE'; artwork: Artwork }
  | { type: 'ARTWORK_SET_ACTIVE'; artworkId: string | null }
  | { type: 'ARTWORK_REMOVE'; artworkId: string }
  | { type: 'ARTWORK_COMMIT_STROKE'; stroke: BrushStroke }
  | { type: 'ARTWORK_CLEAR' }
  | { type: 'ARTWORK_UNDO' }
  | { type: 'ARTWORK_REDO' }
  | { type: 'PLACEMENT_ADD'; placement: ArtworkPlacement }
  | { type: 'PLACEMENT_UPDATE'; placement: ArtworkPlacement; recordHistory?: boolean }
  | { type: 'PLACEMENT_SET_ACTIVE'; placementId: string | null }
  | { type: 'PLACEMENT_TOGGLE_VISIBILITY'; placementId: string }
  | { type: 'PLACEMENT_REMOVE'; placementId: string }
  | { type: 'PAINT_CREATE_BRUSH_OBJECT'; label?: string }
  | { type: 'PAINT_SET_ACTIVE_BRUSH_OBJECT'; brushObjectId: string | null }
  | { type: 'PAINT_TOGGLE_BRUSH_VISIBILITY'; brushObjectId: string }
  | { type: 'PAINT_REMOVE_BRUSH_OBJECT'; brushObjectId: string }
  | { type: 'PAINT_REORDER_SCENE_OBJECT'; fromIndex: number; toIndex: number }
  | { type: 'VIDEO_IMPORT_START' }
  | { type: 'VIDEO_IMPORT_SUCCESS'; video: LoadedVideo }
  | { type: 'VIDEO_IMPORT_ERROR'; message: string }
  | { type: 'VIDEO_SET_FRAME_INDEX'; frameIndex: number }
  | { type: 'VIDEO_SET_PLAYING'; playing: boolean }
  | { type: 'VIDEO_KEYFRAME_PREVIEW_START'; videoId: string }
  | { type: 'VIDEO_KEYFRAME_PREVIEW_SUCCESS'; videoId: string; preview: KeyframePreviewResult }
  | { type: 'VIDEO_KEYFRAME_PREVIEW_ERROR'; videoId: string; message: string }
  | { type: 'VIDEO_RECON_START'; videoId: string }
  | { type: 'VIDEO_RECON_JOB_UPDATE'; videoId: string; job: ReconstructionJob }
  | { type: 'VIDEO_RECON_SUCCESS'; videoId: string; data: VideoReconstructionData }
  | { type: 'VIDEO_RECON_ERROR'; videoId: string; message: string }
  | { type: 'VIDEO_RECON_CANCEL' }
  | { type: 'VIDEO_DEPTH_PREVIEW_START'; reconstructionId: string }
  | {
      type: 'VIDEO_DEPTH_PREVIEW_SUCCESS';
      reconstructionId: string;
      preview: VideoKeyframeDepthPreview;
    }
  | { type: 'VIDEO_DEPTH_PREVIEW_ERROR'; reconstructionId: string }
  | { type: 'VIDEO_KF_GEOMETRY_START' }
  | {
      type: 'VIDEO_KF_GEOMETRY_LOADED';
      reconstructionId: string;
      geometries: VideoKeyframeGeometry[];
    }
  | { type: 'VIDEO_KF_GEOMETRY_ERROR'; reconstructionId: string }
  | { type: 'VIDEO_KF_GEOMETRY_CANCEL'; reconstructionId: string }
  | { type: 'VIDEO_SELECT_SURFACE_SUCCESS'; anchor: VideoSurfaceAnchor }
  | { type: 'VIDEO_SELECT_SURFACE_ERROR'; reason: string }
  | { type: 'VIDEO_CLEAR_SELECTED_SURFACE' }
  | { type: 'VIDEO_PLACEMENT_ADD'; placement: VideoArtworkPlacement }
  | {
      type: 'VIDEO_PLACEMENT_UPDATE';
      placement: VideoArtworkPlacement;
      recordHistory?: boolean;
    }
  | { type: 'VIDEO_PLACEMENT_SET_ACTIVE'; placementId: string | null }
  | { type: 'VIDEO_PLACEMENT_TOGGLE_VISIBILITY'; placementId: string }
  | { type: 'VIDEO_PLACEMENT_REMOVE'; placementId: string }
  | { type: 'VIDEO_PLACEMENT_REORDER'; fromIndex: number; toIndex: number }
  | { type: 'VIDEO_PLACEMENT_UNDO' }
  | { type: 'VIDEO_PLACEMENT_REDO' }
  | { type: 'VIDEO_SET_BACKEND'; backend: VideoModel }
  | { type: 'VIDEO_SET_POSE_MODE'; poseMode: PoseMode }
  | { type: 'VIDEO_SET_GEOMETRY_MODE'; geometryMode: VideoGeometryMode }
  | { type: 'VIDEO_SET_FUSION_PARAMS'; patch: Partial<DepthFusionParams> }
  | { type: 'VIDEO_FUSION_START'; reconstructionId: string }
  | { type: 'VIDEO_FUSION_JOB_UPDATE'; reconstructionId: string; job: ReconstructionJob }
  | { type: 'VIDEO_FUSION_SUCCESS'; reconstructionId: string; fusion: DepthFusionData }
  | { type: 'VIDEO_FUSION_ERROR'; reconstructionId: string; message: string }
  | { type: 'VIDEO_FUSION_CANCEL' }
  | { type: 'VIDEO_SET_MESH_PARAMS'; patch: Partial<MeshBuildParams> }
  | { type: 'VIDEO_MESH_START'; reconstructionId: string }
  | { type: 'VIDEO_MESH_SUCCESS'; reconstructionId: string; mesh: VideoReconstructedMesh }
  | { type: 'VIDEO_MESH_ERROR'; reconstructionId: string; message: string }
  | { type: 'VIDEO_MESH_CANCEL' }
  | { type: 'VIDEO_TRACKING_START'; placementId: string }
  | { type: 'VIDEO_TRACKING_SUCCESS'; placementId: string; tracking: VideoPlacementTracking }
  | { type: 'VIDEO_TRACKING_ERROR'; placementId: string; message: string }
  | { type: 'VIDEO_PLACEMENT_CLEAR_TRACKING'; placementId: string }
  | { type: 'VIDEO_OCCLUSION_START'; reconstructionId: string }
  | { type: 'VIDEO_OCCLUSION_JOB_UPDATE'; reconstructionId: string; job: ReconstructionJob }
  | { type: 'VIDEO_OCCLUSION_SUCCESS'; reconstructionId: string; occlusion: DynamicOcclusionData }
  | { type: 'VIDEO_OCCLUSION_ERROR'; reconstructionId: string; message: string }
  | { type: 'VIDEO_OCCLUSION_CANCEL' }
  | { type: 'VIDEO_OCCLUSION_TOGGLE'; enabled: boolean }
  | { type: 'VIDEO_FRAME_ALIGNMENT_SET'; alignment: DepthAlignmentInfo | null }
  | {
      type: 'VIDEO_ENTER_STILL_FRAME';
      frameIndex: number;
      image: LoadedImage;
      geometry?: GeometryData | null;
      geometryResults?: GeometryData[];
      appearance?: AppearanceData | null;
      alignment?: DepthAlignmentInfo | null;
      activateTool?: EditorTool;
    }
  | { type: 'VIDEO_SNAPSHOT_STILL_SESSION' }
  | { type: 'VIDEO_EXIT_STILL_TO_PLAYBACK'; playAfter?: boolean }
  | { type: 'VIDEO_REMOVE_FRAME_SESSION'; frameIndex: number }
  | { type: 'VIDEO_SET_COMPILED_LAYERS'; layers: WorldBakedLayer[] };

const IDLE_GEOMETRY: GeometryState = {
  status: 'idle',
  data: null,
  error: null,
};

export function hasGeometryDependentEdits(paint: PaintDocumentState): boolean {
  return [paint, ...paint.undoStack, ...paint.redoStack].some(
    (snapshot) =>
      snapshot.surfaces.length > 0 ||
      snapshot.imageStrokes.some((stroke) => stroke.layer === 'curved') ||
      snapshot.artworkPlacements.some((placement) => placement.mapping.type !== 'image-2d'),
  );
}

const IDLE_APPEARANCE: AppearanceState = {
  status: 'idle',
  data: null,
  error: null,
};

export const DEFAULT_DEPTH_FUSION_PARAMS: DepthFusionParams = {
  geometryModel: 'moge-3',
  refineNormals: false,
  normalModel: 'marigold-normals',
  smoothIterations: 0,
  keyframesOnly: true,
  frameStride: 1,
  sourceViews: 8,
  minValidViews: 1,
  maxReprojErrorPx: 3.5,
  max3dDistPct: 12,
};

export const DEFAULT_MESH_BUILD_PARAMS: MeshBuildParams = {
  method: 'poisson',
  engine: 'auto',
  targetGridDim: 144,
  voxelSize: 0,
  sdfTruncVoxels: 3.0,
  poissonDepth: 8,
  densityTrimQuantile: 0.03,
  kNeighbors: 8,
};

export const IDLE_VIDEO: VideoState = {
  status: 'idle',
  data: null,
  error: null,
  activeFrameIndex: 0,
  isPlaying: false,
  isEditingStillFrame: false,
  backend: 'vggt',
  poseMode: 'pnp_refined',
  geometryMode: 'projected',
  fusionParams: DEFAULT_DEPTH_FUSION_PARAMS,
  fusionJob: null,
  fusionStatus: 'idle',
  fusionError: null,
  fusion: null,
  meshParams: DEFAULT_MESH_BUILD_PARAMS,
  meshStatus: 'idle',
  meshError: null,
  mesh: null,
  keyframePreview: null,
  keyframePreviewStatus: 'idle',
  keyframePreviewError: null,
  job: null,
  reconstructionStatus: 'idle',
  reconstruction: null,
  reconstructionError: null,
  activeKeyframeDepth: null,
  depthPreviewStatus: 'idle',
  keyframeGeometries: {},
  keyframeGeometryStatus: 'idle',
  selectedSurface: null,
  surfaceSelectionError: null,
  placements: [],
  activePlacementId: null,
  nextPlacementNumber: 1,
  undoStack: [],
  redoStack: [],
  frameEditSessions: {},
  compiledWorldLayers: [],
  activeFrameAlignment: null,
  trackingStatus: 'idle',
  trackingPlacementId: null,
  trackingError: null,
  occlusionJob: null,
  occlusionStatus: 'idle',
  occlusionError: null,
  occlusion: null,
  occlusionEnabled: true,
};

const MAX_VIDEO_UNDO = 100;

function createFreshPaintPreservingGlobals(paint: PaintDocumentState): PaintDocumentState {
  return PaintDocument.createInitial(
    paint.brushConfig,
    paint.paintMode,
    paint.texturePreservation,
    paint.artworks,
    paint.activeArtworkId,
    paint.nextArtworkNumber,
  );
}

function snapshotStillFrameSession(state: EditorState): Record<number, VideoFrameEditSession> {
  const { video, image, paint, geometry, appearance } = state;
  if (!video.isEditingStillFrame || !image || !video.data || !video.reconstruction) {
    return video.frameEditSessions;
  }
  const frameIndex = video.activeFrameIndex;
  const pose = video.reconstruction.metadata.poses.find((p) => p.frame_index === frameIndex);
  if (!pose) {
    return video.frameEditSessions;
  }
  const next = { ...video.frameEditSessions };
  const hasEdits =
    paint.strokes.length > 0 || paint.imageStrokes.length > 0 || paint.artworkPlacements.length > 0;
  const hasRichData = hasEdits || appearance.data !== null || video.activeFrameAlignment !== null;

  if (!hasRichData) {
    return Object.fromEntries(Object.entries(next).filter(([key]) => Number(key) !== frameIndex));
  }

  next[frameIndex] = {
    frameIndex,
    timestampSec: pose.timestamp_sec,
    imageSize: getImageSize(image),
    pose,
    paint,
    geometry: geometry.data,
    appearance: appearance.data,
    geometrySource: video.geometryMode,
    alignmentInfo: video.activeFrameAlignment,
  };
  return next;
}

function pushVideoUndoSnapshot(video: VideoState): VideoPlacementHistorySnapshot[] {
  const snapshot: VideoPlacementHistorySnapshot = {
    placements: video.placements,
    activePlacementId: video.activePlacementId,
  };
  const next = [...video.undoStack, snapshot];
  return next.length > MAX_VIDEO_UNDO ? next.slice(next.length - MAX_VIDEO_UNDO) : next;
}

export const initialEditorState: EditorState = {
  image: null,
  video: IDLE_VIDEO,
  isLoading: false,
  isExporting: false,
  error: null,
  transform: IDENTITY_TRANSFORM,
  zoomMode: 'fit',
  viewportSize: { width: 0, height: 0 },
  workspaceMode: 'photo',
  activeTool: 'pointer',
  viewMode: 'rgb',
  geometry: IDLE_GEOMETRY,
  geometryResults: [],
  comparisonGeometryId: null,
  appearance: IDLE_APPEARANCE,
  paint: PaintDocument.createInitial(),
};

function getImageSize(image: LoadedImage): Size2D {
  return {
    width: image.metadata.width,
    height: image.metadata.height,
  };
}

function resetPaintToolOnReset(tool: EditorTool): EditorTool {
  if (tool === 'select-surface' || tool === 'brush' || tool === 'eraser') {
    return 'pointer';
  }
  return tool;
}

function resetGeometrySelectionTool(tool: EditorTool): EditorTool {
  return tool === 'select-surface' ? 'pointer' : tool;
}

function resetStatusFromLoading(status: 'idle' | 'loading' | 'ready' | 'error', hasData: boolean) {
  if (status !== 'loading') return status;
  return hasData ? 'ready' : 'idle';
}

export function editorReducer(state: EditorState, action: EditorAction): EditorState {
  switch (action.type) {
    case 'IMPORT_START':
      return {
        ...state,
        isLoading: true,
        error: null,
        geometry:
          state.geometry.status === 'loading'
            ? {
                status: state.geometry.data ? 'ready' : 'idle',
                data: state.geometry.data,
                error: null,
              }
            : state.geometry,
        appearance:
          state.appearance.status === 'loading'
            ? {
                status: state.appearance.data ? 'ready' : 'idle',
                data: state.appearance.data,
                error: null,
              }
            : state.appearance,
        video: state.video.data
          ? {
              ...state.video,
              keyframePreviewStatus: resetStatusFromLoading(
                state.video.keyframePreviewStatus,
                state.video.keyframePreview !== null,
              ),
              reconstructionStatus: resetStatusFromLoading(
                state.video.reconstructionStatus,
                state.video.reconstruction !== null,
              ),
              depthPreviewStatus: resetStatusFromLoading(
                state.video.depthPreviewStatus,
                state.video.activeKeyframeDepth !== null,
              ),
              keyframeGeometryStatus: resetStatusFromLoading(
                state.video.keyframeGeometryStatus,
                Object.keys(state.video.keyframeGeometries).length > 0,
              ),
              fusionStatus: resetStatusFromLoading(
                state.video.fusionStatus,
                state.video.fusion !== null,
              ),
              meshStatus: resetStatusFromLoading(state.video.meshStatus, state.video.mesh !== null),
              trackingStatus:
                state.video.trackingStatus === 'loading' ? 'idle' : state.video.trackingStatus,
              occlusionStatus: resetStatusFromLoading(
                state.video.occlusionStatus,
                state.video.occlusion !== null,
              ),
            }
          : state.video,
      };

    case 'IMPORT_SUCCESS': {
      const imageSize = getImageSize(action.image);
      const transform = computeFitTransform(state.viewportSize, imageSize);
      return {
        ...state,
        image: action.image,
        video: IDLE_VIDEO,
        isLoading: false,
        error: null,
        zoomMode: 'fit',
        transform,
        workspaceMode: 'photo',
        activeTool: resetPaintToolOnReset(state.activeTool),
        viewMode: 'rgb',
        geometry: IDLE_GEOMETRY,
        geometryResults: [],
        comparisonGeometryId: null,
        appearance: IDLE_APPEARANCE,
        paint: PaintDocument.createInitial(
          state.paint.brushConfig,
          state.paint.paintMode,
          state.paint.texturePreservation,
          state.paint.artworks,
          state.paint.activeArtworkId,
          state.paint.nextArtworkNumber,
        ),
      };
    }

    case 'IMPORT_ERROR':
      return {
        ...state,
        isLoading: false,
        error: action.message,
      };

    case 'CLEAR_ERROR':
      if (state.error === null) {
        return state;
      }
      return {
        ...state,
        error: null,
      };

    case 'SET_VIEWPORT_SIZE': {
      const { width, height } = action.size;
      if (width === state.viewportSize.width && height === state.viewportSize.height) {
        return state;
      }

      if (!state.image) {
        return {
          ...state,
          viewportSize: action.size,
        };
      }

      const nextTransform = reconcileTransformOnResize(
        state.transform,
        state.viewportSize,
        action.size,
        getImageSize(state.image),
        state.zoomMode,
      );

      return {
        ...state,
        viewportSize: action.size,
        transform: nextTransform,
      };
    }

    case 'SET_TRANSFORM':
      return {
        ...state,
        transform: action.transform,
        zoomMode: action.zoomMode ?? 'custom',
      };

    case 'FIT_TO_SCREEN': {
      if (!state.image) {
        return state;
      }
      return {
        ...state,
        zoomMode: 'fit',
        transform: computeFitTransform(state.viewportSize, getImageSize(state.image)),
      };
    }

    case 'ZOOM_ACTUAL_SIZE': {
      if (!state.image) {
        return state;
      }
      return {
        ...state,
        zoomMode: 'custom',
        transform: computeActualSizeTransform(
          state.viewportSize,
          getImageSize(state.image),
          state.transform,
        ),
      };
    }

    case 'ZOOM_STEP': {
      if (!state.image) {
        return state;
      }
      const imageSize = getImageSize(state.image);
      const bounds = getEffectiveZoomBounds(state.viewportSize, imageSize);
      const targetZoom =
        action.direction === 'in'
          ? state.transform.zoom * ZOOM_STEP_FACTOR
          : state.transform.zoom / ZOOM_STEP_FACTOR;
      const anchor = action.anchor ?? {
        x: state.viewportSize.width / 2,
        y: state.viewportSize.height / 2,
      };
      return {
        ...state,
        zoomMode: 'custom',
        transform: zoomAtPoint(state.transform, anchor, targetZoom, bounds),
      };
    }

    case 'SET_ACTIVE_TOOL': {
      if (state.activeTool === action.tool) {
        return state;
      }
      const isVideoMode = state.video.data !== null && state.image === null;
      if (
        action.tool === 'select-surface' &&
        state.geometry.status !== 'ready' &&
        !(isVideoMode && state.video.reconstruction !== null)
      ) {
        return state;
      }
      if (
        (action.tool === 'brush' || action.tool === 'eraser') &&
        !state.image &&
        state.workspaceMode !== 'artwork'
      ) {
        return state;
      }
      if (isVideoMode && state.workspaceMode !== 'artwork' && action.tool === 'hand') {
        return state;
      }
      let nextPaint = state.paint;
      if (
        (action.tool === 'brush' || action.tool === 'eraser') &&
        nextPaint.activeSurfaceId === null &&
        nextPaint.surfaces[0]
      ) {
        nextPaint = PaintDocument.setActiveSurface(nextPaint, nextPaint.surfaces[0].id);
      }
      const nextViewMode =
        action.tool === 'brush' ||
        action.tool === 'eraser' ||
        (action.tool === 'select-surface' && state.viewMode !== 'rgb')
          ? 'rgb'
          : state.viewMode;
      const nextVideo =
        isVideoMode && action.tool === 'select-surface'
          ? {
              ...state.video,
              isPlaying: false,
              surfaceSelectionError: null,
            }
          : state.video;
      return {
        ...state,
        activeTool: action.tool,
        viewMode: nextViewMode,
        paint: nextPaint,
        video: nextVideo,
      };
    }

    case 'SET_VIEW_MODE': {
      if (action.mode === 'rgb') {
        return state.viewMode === 'rgb' ? state : { ...state, viewMode: 'rgb' };
      }
      if (state.video.data && !state.image) {
        if (
          ((action.mode === 'pointcloud' || action.mode === 'depth') &&
            state.video.reconstruction !== null) ||
          (action.mode === 'mesh' && state.video.mesh !== null)
        ) {
          return { ...state, viewMode: action.mode };
        }
        return state;
      }
      if (
        state.video.data &&
        state.video.isEditingStillFrame &&
        ((action.mode === 'pointcloud' && state.video.reconstruction !== null) ||
          (action.mode === 'mesh' && (state.video.mesh !== null || state.geometry.data !== null)))
      ) {
        return { ...state, viewMode: action.mode };
      }
      if (action.mode === 'albedo' || action.mode === 'shading' || action.mode === 'residual') {
        const readyAppearance = state.appearance.data;
        if (!readyAppearance?.previews[action.mode]) {
          return state;
        }
        return {
          ...state,
          viewMode: action.mode,
        };
      }
      const readyData = state.geometry.data;
      if (!readyData) {
        return state;
      }
      if (action.mode === 'depth-difference' && !state.comparisonGeometryId) {
        return state;
      }
      if (action.mode === 'normals' && !readyData.previews.normals) {
        return state;
      }
      return {
        ...state,
        viewMode: action.mode,
      };
    }

    case 'GEOMETRY_START': {
      if (!state.image) {
        return state;
      }
      return {
        ...state,
        activeTool: resetGeometrySelectionTool(state.activeTool),
        viewMode: 'rgb',
        geometry: {
          status: 'loading',
          data: state.geometry.data,
          error: null,
        },
      };
    }

    case 'GEOMETRY_SUCCESS': {
      // Ignore stale responses if the user replaced the image before completion.
      if (!state.image || state.image.id !== action.data.imageId) {
        return state;
      }
      const id = action.data.metadata.id;
      const active = state.geometry.data;
      return {
        ...state,
        geometryResults: [
          ...state.geometryResults.filter((data) => data.metadata.id !== id),
          action.data,
        ],
        comparisonGeometryId: active && active.metadata.id !== id ? id : state.comparisonGeometryId,
        geometry: {
          status: 'ready',
          data: !active || active.metadata.id === id ? action.data : active,
          error: null,
        },
      };
    }

    case 'SET_GEOMETRY_COMPARISON': {
      if (
        action.id === state.geometry.data?.metadata.id ||
        !state.geometryResults.some((data) => data.metadata.id === action.id)
      ) {
        return state;
      }
      return { ...state, comparisonGeometryId: action.id };
    }

    case 'ACTIVATE_GEOMETRY': {
      const active = state.geometry.data;
      const candidate = state.geometryResults.find((data) => data.metadata.id === action.id);
      if (state.geometry.status === 'loading' || !candidate || candidate === active) {
        return state;
      }
      if (active && hasGeometryDependentEdits(state.paint)) {
        return {
          ...state,
          geometry: {
            ...state.geometry,
            error:
              'Existing surface edits use the active reconstruction. Reimport the photo to start new surface edits.',
          },
        };
      }
      return {
        ...state,
        activeTool: resetGeometrySelectionTool(state.activeTool),
        viewMode: 'rgb',
        comparisonGeometryId: active?.metadata.id ?? null,
        geometry: {
          status: 'ready',
          data: candidate,
          error: null,
        },
      };
    }

    case 'GEOMETRY_ERROR':
      if (!state.image || state.image.id !== action.imageId) {
        return state;
      }
      return {
        ...state,
        geometry: {
          status: state.geometry.data ? 'ready' : 'error',
          data: state.geometry.data,
          error: action.message,
        },
      };

    case 'GEOMETRY_CANCEL': {
      return {
        ...state,
        activeTool: resetGeometrySelectionTool(state.activeTool),
        viewMode: 'rgb',
        geometry: state.geometry.data
          ? { status: 'ready', data: state.geometry.data, error: null }
          : IDLE_GEOMETRY,
      };
    }

    case 'APPEARANCE_START': {
      if (!state.image) {
        return state;
      }
      const resetView =
        state.viewMode === 'albedo' ||
        state.viewMode === 'shading' ||
        state.viewMode === 'residual';
      return {
        ...state,
        viewMode: resetView ? 'rgb' : state.viewMode,
        appearance: {
          status: 'loading',
          data: state.appearance.data,
          error: null,
        },
      };
    }

    case 'APPEARANCE_SUCCESS':
      if (!state.image || state.image.id !== action.data.imageId) {
        return state;
      }
      return {
        ...state,
        viewMode:
          (state.viewMode === 'shading' || state.viewMode === 'residual') &&
          !action.data.previews[state.viewMode]
            ? 'rgb'
            : state.viewMode,
        appearance: {
          status: 'ready',
          data: action.data,
          error: null,
        },
      };

    case 'APPEARANCE_ERROR':
      if (!state.image || state.image.id !== action.imageId) {
        return state;
      }
      return {
        ...state,
        appearance: {
          status: 'error',
          data: state.appearance.data,
          error: action.message,
        },
      };

    case 'APPEARANCE_CANCEL': {
      const resetView =
        state.viewMode === 'albedo' ||
        state.viewMode === 'shading' ||
        state.viewMode === 'residual';
      return {
        ...state,
        viewMode: resetView ? 'rgb' : state.viewMode,
        appearance: state.appearance.data
          ? { status: 'ready', data: state.appearance.data, error: null }
          : IDLE_APPEARANCE,
      };
    }

    case 'PAINT_SELECT_SURFACE_START':
      if (state.geometry.status !== 'ready') {
        return state;
      }
      return {
        ...state,
        paint: PaintDocument.setSelectingSurface(state.paint, true),
      };

    case 'PAINT_SELECT_SURFACE':
      if (state.geometry.status !== 'ready') {
        return state;
      }
      return {
        ...state,
        viewMode:
          state.viewMode === 'pointcloud' || state.viewMode === 'mesh' ? 'rgb' : state.viewMode,
        paint: PaintDocument.selectSurface(state.paint, action.selection),
      };

    case 'PAINT_SELECT_SURFACE_ERROR':
      return {
        ...state,
        paint: PaintDocument.setSelectionFailed(state.paint, action.reason),
      };

    case 'PAINT_SET_ACTIVE_SURFACE':
      return {
        ...state,
        paint: PaintDocument.setActiveSurface(state.paint, action.surfaceId),
      };

    case 'PAINT_REMOVE_SURFACE': {
      const nextPaint = PaintDocument.removeSurface(state.paint, action.surfaceId);
      return {
        ...state,
        paint: nextPaint,
      };
    }

    case 'PAINT_REORDER_SURFACES':
      return {
        ...state,
        paint: PaintDocument.reorderSurfaces(state.paint, action.fromIndex, action.toIndex),
      };

    case 'PAINT_SET_FOOTPRINT_EXTENT':
      return {
        ...state,
        paint: PaintDocument.setSurfaceExtent(state.paint, action.surfaceId, action.extentScale),
      };

    case 'PAINT_SET_BRUSH_CONFIG':
      return {
        ...state,
        paint: PaintDocument.setBrushConfig(state.paint, action.patch),
      };

    case 'PAINT_SET_MODE':
      return {
        ...state,
        paint: PaintDocument.setPaintMode(state.paint, action.mode),
      };

    case 'PAINT_SET_TEXTURE_PRESERVATION':
      return {
        ...state,
        paint: PaintDocument.setTexturePreservation(state.paint, action.value),
      };

    case 'PAINT_SET_OVERLAY_OPTIONS':
      return {
        ...state,
        paint: PaintDocument.setOverlayOptions(state.paint, action.patch),
      };

    case 'PAINT_COMMIT_STROKE':
      return {
        ...state,
        paint: PaintDocument.commitStroke(state.paint, action.stroke),
      };

    case 'PAINT_COMMIT_STROKES':
      return {
        ...state,
        paint: PaintDocument.commitStrokes(state.paint, action.strokes),
      };

    case 'PAINT_COMMIT_AUTO_STROKE':
      return {
        ...state,
        paint: PaintDocument.commitAutoStroke(state.paint, {
          anchorMode: action.anchorMode,
          newPlanarSurface: action.newPlanarSurface,
          planarStroke: action.planarStroke,
          imageStroke: action.imageStroke,
        }),
      };

    case 'PAINT_UNDO': {
      const nextPaint = PaintDocument.undo(state.paint);
      return {
        ...state,
        paint: nextPaint,
      };
    }

    case 'PAINT_REDO':
      return {
        ...state,
        paint: PaintDocument.redo(state.paint),
      };

    case 'PAINT_EXPORT_START':
      return {
        ...state,
        isExporting: true,
        error: null,
      };

    case 'PAINT_EXPORT_DONE':
      return {
        ...state,
        isExporting: false,
        error: action.error ?? state.error,
      };

    case 'SET_WORKSPACE_MODE': {
      let nextPaint = state.paint;
      if (action.artworkId !== undefined) {
        nextPaint = PaintDocument.setActiveArtwork(nextPaint, action.artworkId);
      }
      const nextTool: EditorTool =
        action.mode === 'artwork'
          ? state.activeTool === 'eraser'
            ? 'eraser'
            : 'brush'
          : state.image
            ? state.activeTool === 'brush' || state.activeTool === 'eraser'
              ? state.activeTool
              : 'pointer'
            : 'pointer';
      return {
        ...state,
        workspaceMode: action.mode,
        viewMode: action.mode === 'artwork' ? 'rgb' : state.viewMode,
        activeTool: nextTool,
        paint: nextPaint,
        video:
          action.mode === 'artwork' && state.video.isPlaying
            ? { ...state.video, isPlaying: false }
            : state.video,
      };
    }

    case 'ARTWORK_ADD': {
      const nextPaint = PaintDocument.addArtwork(state.paint, action.artwork);
      if (!action.openCanvas) {
        return {
          ...state,
          paint: nextPaint,
        };
      }
      return {
        ...state,
        workspaceMode: 'artwork',
        viewMode: 'rgb',
        activeTool: action.artwork.kind === 'drawn' ? 'brush' : 'pointer',
        paint: nextPaint,
        video: state.video.isPlaying ? { ...state.video, isPlaying: false } : state.video,
      };
    }

    case 'ARTWORK_UPDATE': {
      const nextPaint = PaintDocument.updateArtwork(state.paint, action.artwork);
      const nextAspect = Math.max(1, action.artwork.height) / Math.max(1, action.artwork.width);
      const hasMatchingVideo = state.video.placements.some(
        (p) => p.artworkId === action.artwork.id,
      );
      return {
        ...state,
        paint: nextPaint,
        video: hasMatchingVideo
          ? {
              ...state.video,
              placements: state.video.placements.map((p) =>
                p.artworkId === action.artwork.id
                  ? {
                      ...p,
                      anchor: {
                        ...p.anchor,
                        baseHeightWorld: p.anchor.baseWidthWorld * nextAspect,
                      },
                    }
                  : p,
              ),
            }
          : state.video,
      };
    }

    case 'ARTWORK_SET_ACTIVE':
      return {
        ...state,
        paint: PaintDocument.setActiveArtwork(state.paint, action.artworkId),
      };

    case 'ARTWORK_REMOVE': {
      const nextPlacements = state.video.placements.filter((p) => p.artworkId !== action.artworkId);
      const removedAny = nextPlacements.length !== state.video.placements.length;
      return {
        ...state,
        paint: PaintDocument.removeArtwork(state.paint, action.artworkId),
        video: removedAny
          ? {
              ...state.video,
              placements: nextPlacements,
              activePlacementId: nextPlacements.some((p) => p.id === state.video.activePlacementId)
                ? state.video.activePlacementId
                : (nextPlacements[0]?.id ?? null),
              undoStack: pushVideoUndoSnapshot(state.video),
              redoStack: [],
            }
          : state.video,
      };
    }

    case 'ARTWORK_COMMIT_STROKE': {
      const activeArt = PaintDocument.getActiveArtwork(state.paint);
      if (!activeArt || activeArt.kind !== 'drawn') {
        return state;
      }
      const updated = ArtworkModel.commitDrawnStroke(activeArt, action.stroke);
      if (updated === activeArt) {
        return state;
      }
      return {
        ...state,
        paint: PaintDocument.updateArtwork(state.paint, updated),
      };
    }

    case 'ARTWORK_CLEAR': {
      const activeArt = PaintDocument.getActiveArtwork(state.paint);
      if (!activeArt || activeArt.kind !== 'drawn') {
        return state;
      }
      const updated = ArtworkModel.clearDrawn(activeArt);
      return updated === activeArt
        ? state
        : { ...state, paint: PaintDocument.updateArtwork(state.paint, updated) };
    }

    case 'ARTWORK_UNDO': {
      const activeArt = PaintDocument.getActiveArtwork(state.paint);
      if (!activeArt || activeArt.kind !== 'drawn') {
        return state;
      }
      const updated = ArtworkModel.undoDrawn(activeArt);
      return updated === activeArt
        ? state
        : { ...state, paint: PaintDocument.updateArtwork(state.paint, updated) };
    }

    case 'ARTWORK_REDO': {
      const activeArt = PaintDocument.getActiveArtwork(state.paint);
      if (!activeArt || activeArt.kind !== 'drawn') {
        return state;
      }
      const updated = ArtworkModel.redoDrawn(activeArt);
      return updated === activeArt
        ? state
        : { ...state, paint: PaintDocument.updateArtwork(state.paint, updated) };
    }

    case 'PLACEMENT_ADD':
      return {
        ...state,
        workspaceMode: 'photo',
        viewMode: 'rgb',
        activeTool: 'pointer',
        paint: PaintDocument.addPlacement(state.paint, action.placement),
      };

    case 'PLACEMENT_UPDATE':
      return {
        ...state,
        paint: PaintDocument.updatePlacement(
          state.paint,
          action.placement,
          action.recordHistory ?? true,
        ),
      };

    case 'PLACEMENT_SET_ACTIVE':
      return {
        ...state,
        paint: PaintDocument.setActivePlacement(state.paint, action.placementId),
      };

    case 'PLACEMENT_TOGGLE_VISIBILITY':
      return {
        ...state,
        paint: PaintDocument.togglePlacementVisibility(state.paint, action.placementId),
      };

    case 'PLACEMENT_REMOVE':
      return {
        ...state,
        paint: PaintDocument.removePlacement(state.paint, action.placementId),
      };

    case 'PAINT_CREATE_BRUSH_OBJECT':
      return {
        ...state,
        workspaceMode: 'photo',
        viewMode: 'rgb',
        activeTool: state.activeTool === 'eraser' ? 'eraser' : 'brush',
        paint: {
          ...PaintDocument.createBrushObject(state.paint, action.label),
          activePlacementId: null,
        },
      };

    case 'PAINT_SET_ACTIVE_BRUSH_OBJECT': {
      const nextPaint = PaintDocument.setActiveBrushObject(state.paint, action.brushObjectId);
      if (action.brushObjectId !== null && nextPaint.activePlacementId !== null) {
        return {
          ...state,
          paint: { ...nextPaint, activePlacementId: null },
        };
      }
      return {
        ...state,
        paint: nextPaint,
      };
    }

    case 'PAINT_TOGGLE_BRUSH_VISIBILITY':
      return {
        ...state,
        paint: PaintDocument.toggleBrushObjectVisibility(state.paint, action.brushObjectId),
      };

    case 'PAINT_REMOVE_BRUSH_OBJECT':
      return {
        ...state,
        paint: PaintDocument.removeBrushObject(state.paint, action.brushObjectId),
      };

    case 'PAINT_REORDER_SCENE_OBJECT':
      return {
        ...state,
        paint: PaintDocument.reorderSceneObject(state.paint, action.fromIndex, action.toIndex),
      };

    case 'VIDEO_IMPORT_START':
      return {
        ...state,
        isLoading: true,
        error: null,
        video: {
          ...IDLE_VIDEO,
          status: 'loading',
        },
      };

    case 'VIDEO_IMPORT_SUCCESS':
      return {
        ...state,
        image: null,
        isLoading: false,
        error: null,
        zoomMode: 'fit',
        transform: IDENTITY_TRANSFORM,
        workspaceMode: 'photo',
        activeTool: 'pointer',
        viewMode: 'rgb',
        geometry: IDLE_GEOMETRY,
        geometryResults: [],
        comparisonGeometryId: null,
        appearance: IDLE_APPEARANCE,
        paint: PaintDocument.createInitial(
          state.paint.brushConfig,
          state.paint.paintMode,
          state.paint.texturePreservation,
          state.paint.artworks,
          state.paint.activeArtworkId,
          state.paint.nextArtworkNumber,
        ),
        video: {
          ...IDLE_VIDEO,
          status: 'ready',
          data: action.video,
          activeFrameIndex: 0,
        },
      };

    case 'VIDEO_IMPORT_ERROR':
      return {
        ...state,
        isLoading: false,
        error: action.message,
        video: {
          ...state.video,
          status: state.video.data ? 'ready' : 'error',
          error: action.message,
        },
      };

    case 'VIDEO_SET_FRAME_INDEX': {
      const total = state.video.data?.metadata.frame_count ?? 0;
      if (total <= 0) return state;
      const clamped = Math.max(0, Math.min(total - 1, Math.round(action.frameIndex)));
      if (clamped === state.video.activeFrameIndex) return state;
      return {
        ...state,
        video: {
          ...state.video,
          activeFrameIndex: clamped,
        },
      };
    }

    case 'VIDEO_SET_PLAYING': {
      if (!state.video.data) return state;
      if (action.playing && state.video.isEditingStillFrame) {
        const frameEditSessions = snapshotStillFrameSession(state);
        return {
          ...state,
          image: null,
          activeTool: resetPaintToolOnReset(state.activeTool),
          viewMode: 'rgb',
          geometry: IDLE_GEOMETRY,
          geometryResults: [],
          comparisonGeometryId: null,
          appearance: IDLE_APPEARANCE,
          paint: createFreshPaintPreservingGlobals(state.paint),
          video: {
            ...state.video,
            isPlaying: true,
            isEditingStillFrame: false,
            activeFrameAlignment: null,
            frameEditSessions,
          },
        };
      }
      if (state.video.isPlaying === action.playing) return state;
      return {
        ...state,
        video: {
          ...state.video,
          isPlaying: action.playing,
        },
      };
    }

    case 'VIDEO_KEYFRAME_PREVIEW_START':
      if (!state.video.data || state.video.data.id !== action.videoId) return state;
      return {
        ...state,
        video: {
          ...state.video,
          keyframePreviewStatus: 'loading',
          keyframePreviewError: null,
        },
      };

    case 'VIDEO_KEYFRAME_PREVIEW_SUCCESS':
      if (!state.video.data || state.video.data.id !== action.videoId) return state;
      return {
        ...state,
        video: {
          ...state.video,
          keyframePreviewStatus: 'ready',
          keyframePreview: action.preview,
          keyframePreviewError: null,
        },
      };

    case 'VIDEO_KEYFRAME_PREVIEW_ERROR':
      if (!state.video.data || state.video.data.id !== action.videoId) return state;
      return {
        ...state,
        video: {
          ...state.video,
          keyframePreviewStatus: 'error',
          keyframePreviewError: action.message,
        },
      };

    case 'VIDEO_RECON_START':
      if (!state.video.data || state.video.data.id !== action.videoId) return state;
      return {
        ...state,
        video: {
          ...state.video,
          reconstructionStatus: 'loading',
          reconstructionError: null,
          job: null,
          keyframePreviewStatus: state.video.keyframePreview ? 'ready' : 'idle',
          keyframePreviewError: null,
          fusionStatus: state.video.fusion ? 'ready' : 'idle',
          fusionJob: null,
          fusionError: null,
          meshStatus: state.video.mesh ? 'ready' : 'idle',
          meshError: null,
          occlusionStatus: state.video.occlusion ? 'ready' : 'idle',
          occlusionJob: null,
          occlusionError: null,
          trackingStatus: 'idle',
          trackingPlacementId: null,
          trackingError: null,
        },
      };

    case 'VIDEO_RECON_JOB_UPDATE':
      if (!state.video.data || state.video.data.id !== action.videoId) return state;
      return {
        ...state,
        video: {
          ...state.video,
          job: action.job,
        },
      };

    case 'VIDEO_RECON_SUCCESS': {
      if (!state.video.data || state.video.data.id !== action.videoId) return state;
      const oldReconId = state.video.reconstruction?.metadata.reconstruction_id ?? null;
      const newReconId = action.data.metadata.reconstruction_id;
      const changed = oldReconId !== null && oldReconId !== newReconId;
      const exitStill = changed && (state.video.isEditingStillFrame || state.image !== null);
      return {
        ...state,
        image: exitStill ? null : state.image,
        transform: exitStill ? IDENTITY_TRANSFORM : state.transform,
        zoomMode: exitStill ? 'fit' : state.zoomMode,
        viewMode: exitStill ? 'rgb' : state.viewMode,
        activeTool: exitStill ? resetPaintToolOnReset(state.activeTool) : state.activeTool,
        geometry: exitStill ? IDLE_GEOMETRY : state.geometry,
        geometryResults: exitStill ? [] : state.geometryResults,
        comparisonGeometryId: exitStill ? null : state.comparisonGeometryId,
        appearance: exitStill ? IDLE_APPEARANCE : state.appearance,
        paint: exitStill ? createFreshPaintPreservingGlobals(state.paint) : state.paint,
        video: {
          ...state.video,
          isEditingStillFrame: exitStill ? false : state.video.isEditingStillFrame,
          isPlaying: exitStill ? false : state.video.isPlaying,
          reconstructionStatus: 'ready',
          reconstruction: action.data,
          reconstructionError: null,
          activeKeyframeDepth: null,
          depthPreviewStatus: 'idle',
          poseMode: action.data.metadata.pose_mode ?? state.video.poseMode,
          fusionJob: changed ? null : state.video.fusionJob,
          fusionStatus: changed ? 'idle' : state.video.fusionStatus,
          fusionError: changed ? null : state.video.fusionError,
          fusion: changed ? null : state.video.fusion,
          meshStatus: changed ? 'idle' : state.video.meshStatus,
          meshError: changed ? null : state.video.meshError,
          mesh: changed ? null : state.video.mesh,
          trackingStatus: changed ? 'idle' : state.video.trackingStatus,
          trackingPlacementId: changed ? null : state.video.trackingPlacementId,
          trackingError: changed ? null : state.video.trackingError,
          occlusionJob: changed ? null : state.video.occlusionJob,
          occlusionStatus: changed ? 'idle' : state.video.occlusionStatus,
          occlusionError: changed ? null : state.video.occlusionError,
          occlusion: changed ? null : state.video.occlusion,
          keyframeGeometries: changed ? {} : state.video.keyframeGeometries,
          keyframeGeometryStatus: changed ? 'idle' : state.video.keyframeGeometryStatus,
          selectedSurface: changed ? null : state.video.selectedSurface,
          surfaceSelectionError: null,
          placements: changed ? [] : state.video.placements,
          activePlacementId: changed ? null : state.video.activePlacementId,
          undoStack: changed ? [] : state.video.undoStack,
          redoStack: changed ? [] : state.video.redoStack,
          frameEditSessions: changed ? {} : state.video.frameEditSessions,
          compiledWorldLayers: changed ? [] : state.video.compiledWorldLayers,
          activeFrameAlignment: changed ? null : state.video.activeFrameAlignment,
        },
      };
    }

    case 'VIDEO_RECON_ERROR':
      if (!state.video.data || state.video.data.id !== action.videoId) return state;
      return {
        ...state,
        video: {
          ...state.video,
          reconstructionStatus: state.video.reconstruction ? 'ready' : 'error',
          reconstructionError: action.message,
        },
      };

    case 'VIDEO_RECON_CANCEL':
      return {
        ...state,
        video: {
          ...state.video,
          reconstructionStatus: state.video.reconstruction ? 'ready' : 'idle',
          reconstructionError: null,
        },
      };

    case 'VIDEO_DEPTH_PREVIEW_START':
      if (state.video.reconstruction?.metadata.reconstruction_id !== action.reconstructionId) {
        return state;
      }
      return {
        ...state,
        video: {
          ...state.video,
          depthPreviewStatus: 'loading',
        },
      };

    case 'VIDEO_DEPTH_PREVIEW_SUCCESS':
      if (state.video.reconstruction?.metadata.reconstruction_id !== action.reconstructionId) {
        return state;
      }
      return {
        ...state,
        video: {
          ...state.video,
          depthPreviewStatus: 'ready',
          activeKeyframeDepth: action.preview,
        },
      };

    case 'VIDEO_DEPTH_PREVIEW_ERROR':
      if (state.video.reconstruction?.metadata.reconstruction_id !== action.reconstructionId) {
        return state;
      }
      return {
        ...state,
        video: {
          ...state.video,
          depthPreviewStatus: 'error',
        },
      };

    case 'VIDEO_KF_GEOMETRY_START':
      if (!state.video.reconstruction) return state;
      return {
        ...state,
        video: {
          ...state.video,
          keyframeGeometryStatus: 'loading',
        },
      };

    case 'VIDEO_KF_GEOMETRY_LOADED': {
      if (state.video.reconstruction?.metadata.reconstruction_id !== action.reconstructionId) {
        return state;
      }
      const nextGeoms = { ...state.video.keyframeGeometries };
      for (const geom of action.geometries) {
        nextGeoms[geom.frameIndex] = geom;
      }
      return {
        ...state,
        video: {
          ...state.video,
          keyframeGeometries: nextGeoms,
          keyframeGeometryStatus: 'ready',
        },
      };
    }

    case 'VIDEO_KF_GEOMETRY_ERROR':
      if (state.video.reconstruction?.metadata.reconstruction_id !== action.reconstructionId) {
        return state;
      }
      return {
        ...state,
        video: {
          ...state.video,
          keyframeGeometryStatus: 'error',
        },
      };

    case 'VIDEO_KF_GEOMETRY_CANCEL':
      if (state.video.reconstruction?.metadata.reconstruction_id !== action.reconstructionId) {
        return state;
      }
      if (state.video.keyframeGeometryStatus !== 'loading') {
        return state;
      }
      return {
        ...state,
        video: {
          ...state.video,
          keyframeGeometryStatus:
            Object.keys(state.video.keyframeGeometries).length > 0 ? 'ready' : 'idle',
        },
      };

    case 'VIDEO_SELECT_SURFACE_SUCCESS':
      if (
        state.video.reconstruction?.metadata.reconstruction_id !== action.anchor.reconstructionId
      ) {
        return state;
      }
      return {
        ...state,
        video: {
          ...state.video,
          isPlaying: false,
          selectedSurface: action.anchor,
          surfaceSelectionError: null,
        },
      };

    case 'VIDEO_SELECT_SURFACE_ERROR':
      return {
        ...state,
        video: {
          ...state.video,
          isPlaying: false,
          surfaceSelectionError: action.reason,
        },
      };

    case 'VIDEO_CLEAR_SELECTED_SURFACE':
      if (!state.video.selectedSurface && !state.video.surfaceSelectionError) return state;
      return {
        ...state,
        video: {
          ...state.video,
          selectedSurface: null,
          surfaceSelectionError: null,
        },
      };

    case 'VIDEO_PLACEMENT_ADD':
      if (
        state.video.reconstruction?.metadata.reconstruction_id !==
        action.placement.anchor.reconstructionId
      ) {
        return state;
      }
      return {
        ...state,
        activeTool: 'pointer',
        video: {
          ...state.video,
          isPlaying: false,
          selectedSurface: null,
          surfaceSelectionError: null,
          placements: [action.placement, ...state.video.placements],
          activePlacementId: action.placement.id,
          nextPlacementNumber: state.video.nextPlacementNumber + 1,
          undoStack: pushVideoUndoSnapshot(state.video),
          redoStack: [],
        },
      };

    case 'VIDEO_PLACEMENT_UPDATE': {
      const idx = state.video.placements.findIndex((p) => p.id === action.placement.id);
      if (idx < 0) return state;
      const nextPlacements = state.video.placements.map((p) =>
        p.id === action.placement.id ? action.placement : p,
      );
      const record = action.recordHistory ?? true;
      return {
        ...state,
        video: {
          ...state.video,
          placements: nextPlacements,
          undoStack: record ? pushVideoUndoSnapshot(state.video) : state.video.undoStack,
          redoStack: record ? [] : state.video.redoStack,
        },
      };
    }

    case 'VIDEO_PLACEMENT_SET_ACTIVE':
      if (
        action.placementId !== null &&
        !state.video.placements.some((p) => p.id === action.placementId)
      ) {
        return state;
      }
      return {
        ...state,
        activeTool: action.placementId !== null ? 'pointer' : state.activeTool,
        video: {
          ...state.video,
          activePlacementId: action.placementId,
        },
      };

    case 'VIDEO_PLACEMENT_TOGGLE_VISIBILITY': {
      if (!state.video.placements.some((p) => p.id === action.placementId)) return state;
      return {
        ...state,
        video: {
          ...state.video,
          placements: state.video.placements.map((p) =>
            p.id === action.placementId ? { ...p, visible: !p.visible } : p,
          ),
          undoStack: pushVideoUndoSnapshot(state.video),
          redoStack: [],
        },
      };
    }

    case 'VIDEO_PLACEMENT_REMOVE': {
      if (!state.video.placements.some((p) => p.id === action.placementId)) return state;
      const nextPlacements = state.video.placements.filter((p) => p.id !== action.placementId);
      const nextActive =
        state.video.activePlacementId === action.placementId
          ? (nextPlacements[nextPlacements.length - 1]?.id ?? null)
          : state.video.activePlacementId;
      return {
        ...state,
        video: {
          ...state.video,
          placements: nextPlacements,
          activePlacementId: nextActive,
          undoStack: pushVideoUndoSnapshot(state.video),
          redoStack: [],
        },
      };
    }

    case 'VIDEO_PLACEMENT_REORDER': {
      const { fromIndex, toIndex } = action;
      const len = state.video.placements.length;
      if (
        fromIndex < 0 ||
        fromIndex >= len ||
        toIndex < 0 ||
        toIndex >= len ||
        fromIndex === toIndex
      ) {
        return state;
      }
      const next = [...state.video.placements];
      const [moved] = next.splice(fromIndex, 1);
      if (!moved) return state;
      next.splice(toIndex, 0, moved);
      return {
        ...state,
        video: {
          ...state.video,
          placements: next,
          undoStack: pushVideoUndoSnapshot(state.video),
          redoStack: [],
        },
      };
    }

    case 'VIDEO_PLACEMENT_UNDO': {
      if (state.video.undoStack.length === 0) return state;
      const prev = state.video.undoStack[state.video.undoStack.length - 1];
      if (!prev) return state;
      const currentSnapshot: VideoPlacementHistorySnapshot = {
        placements: state.video.placements,
        activePlacementId: state.video.activePlacementId,
      };
      return {
        ...state,
        video: {
          ...state.video,
          placements: prev.placements,
          activePlacementId: prev.activePlacementId,
          undoStack: state.video.undoStack.slice(0, -1),
          redoStack: [...state.video.redoStack, currentSnapshot],
        },
      };
    }

    case 'VIDEO_PLACEMENT_REDO': {
      if (state.video.redoStack.length === 0) return state;
      const next = state.video.redoStack[state.video.redoStack.length - 1];
      if (!next) return state;
      const currentSnapshot: VideoPlacementHistorySnapshot = {
        placements: state.video.placements,
        activePlacementId: state.video.activePlacementId,
      };
      return {
        ...state,
        video: {
          ...state.video,
          placements: next.placements,
          activePlacementId: next.activePlacementId,
          undoStack: [...state.video.undoStack, currentSnapshot],
          redoStack: state.video.redoStack.slice(0, -1),
        },
      };
    }

    case 'VIDEO_SET_BACKEND':
      return {
        ...state,
        video: {
          ...state.video,
          backend: action.backend,
        },
      };

    case 'VIDEO_SET_POSE_MODE':
      return {
        ...state,
        video: {
          ...state.video,
          poseMode: action.poseMode,
        },
      };

    case 'VIDEO_SET_GEOMETRY_MODE':
      return {
        ...state,
        video: {
          ...state.video,
          geometryMode: action.geometryMode,
        },
      };

    case 'VIDEO_SET_FUSION_PARAMS':
      return {
        ...state,
        video: {
          ...state.video,
          fusionParams: {
            ...state.video.fusionParams,
            ...action.patch,
          },
        },
      };

    case 'VIDEO_FUSION_START':
      if (state.video.reconstruction?.metadata.reconstruction_id !== action.reconstructionId) {
        return state;
      }
      return {
        ...state,
        video: {
          ...state.video,
          fusionStatus: 'loading',
          fusionError: null,
          fusionJob: null,
        },
      };

    case 'VIDEO_FUSION_JOB_UPDATE':
      if (state.video.reconstruction?.metadata.reconstruction_id !== action.reconstructionId) {
        return state;
      }
      return {
        ...state,
        video: {
          ...state.video,
          fusionJob: action.job,
        },
      };

    case 'VIDEO_FUSION_SUCCESS':
      if (state.video.reconstruction?.metadata.reconstruction_id !== action.reconstructionId) {
        return state;
      }
      return {
        ...state,
        video: {
          ...state.video,
          fusionStatus: 'ready',
          fusion: action.fusion,
          fusionError: null,
        },
      };

    case 'VIDEO_FUSION_ERROR':
      if (state.video.reconstruction?.metadata.reconstruction_id !== action.reconstructionId) {
        return state;
      }
      return {
        ...state,
        video: {
          ...state.video,
          fusionStatus: state.video.fusion ? 'ready' : 'error',
          fusionError: action.message,
        },
      };

    case 'VIDEO_FUSION_CANCEL':
      return {
        ...state,
        video: {
          ...state.video,
          fusionStatus: state.video.fusion ? 'ready' : 'idle',
          fusionError: null,
        },
      };

    case 'VIDEO_SET_MESH_PARAMS':
      return {
        ...state,
        video: {
          ...state.video,
          meshParams: {
            ...state.video.meshParams,
            ...action.patch,
          },
        },
      };

    case 'VIDEO_MESH_START':
      if (state.video.reconstruction?.metadata.reconstruction_id !== action.reconstructionId) {
        return state;
      }
      return {
        ...state,
        video: {
          ...state.video,
          meshStatus: 'loading',
          meshError: null,
        },
      };

    case 'VIDEO_MESH_SUCCESS':
      if (state.video.reconstruction?.metadata.reconstruction_id !== action.reconstructionId) {
        return state;
      }
      return {
        ...state,
        video: {
          ...state.video,
          meshStatus: 'ready',
          mesh: action.mesh,
          meshError: null,
        },
      };

    case 'VIDEO_MESH_ERROR':
      if (state.video.reconstruction?.metadata.reconstruction_id !== action.reconstructionId) {
        return state;
      }
      return {
        ...state,
        video: {
          ...state.video,
          meshStatus: state.video.mesh ? 'ready' : 'error',
          meshError: action.message,
        },
      };

    case 'VIDEO_MESH_CANCEL':
      return {
        ...state,
        video: {
          ...state.video,
          meshStatus: state.video.mesh ? 'ready' : 'idle',
          meshError: null,
        },
      };

    case 'VIDEO_TRACKING_START':
      return {
        ...state,
        video: {
          ...state.video,
          trackingStatus: 'loading',
          trackingPlacementId: action.placementId,
          trackingError: null,
        },
      };

    case 'VIDEO_TRACKING_SUCCESS': {
      const nextPlacements = state.video.placements.map((p) =>
        p.id === action.placementId ? { ...p, tracking: action.tracking } : p,
      );
      return {
        ...state,
        video: {
          ...state.video,
          placements: nextPlacements,
          trackingStatus: 'idle',
          trackingPlacementId: null,
          trackingError: null,
        },
      };
    }

    case 'VIDEO_TRACKING_ERROR':
      return {
        ...state,
        video: {
          ...state.video,
          trackingStatus: 'error',
          trackingPlacementId: action.placementId,
          trackingError: action.message,
        },
      };

    case 'VIDEO_PLACEMENT_CLEAR_TRACKING': {
      const nextPlacements = state.video.placements.map((p) =>
        p.id === action.placementId ? { ...p, tracking: null } : p,
      );
      return {
        ...state,
        video: {
          ...state.video,
          placements: nextPlacements,
          trackingError: null,
        },
      };
    }

    case 'VIDEO_OCCLUSION_START':
      if (state.video.reconstruction?.metadata.reconstruction_id !== action.reconstructionId) {
        return state;
      }
      return {
        ...state,
        video: {
          ...state.video,
          occlusionStatus: 'loading',
          occlusionError: null,
          occlusionJob: null,
        },
      };

    case 'VIDEO_OCCLUSION_JOB_UPDATE':
      if (state.video.reconstruction?.metadata.reconstruction_id !== action.reconstructionId) {
        return state;
      }
      return {
        ...state,
        video: {
          ...state.video,
          occlusionJob: action.job,
        },
      };

    case 'VIDEO_OCCLUSION_SUCCESS':
      if (state.video.reconstruction?.metadata.reconstruction_id !== action.reconstructionId) {
        return state;
      }
      return {
        ...state,
        video: {
          ...state.video,
          occlusionStatus: 'ready',
          occlusion: action.occlusion,
          occlusionError: null,
          occlusionEnabled: true,
        },
      };

    case 'VIDEO_OCCLUSION_ERROR':
      if (state.video.reconstruction?.metadata.reconstruction_id !== action.reconstructionId) {
        return state;
      }
      return {
        ...state,
        video: {
          ...state.video,
          occlusionStatus: state.video.occlusion ? 'ready' : 'error',
          occlusionError: action.message,
        },
      };

    case 'VIDEO_OCCLUSION_CANCEL':
      return {
        ...state,
        video: {
          ...state.video,
          occlusionStatus: state.video.occlusion ? 'ready' : 'idle',
          occlusionError: null,
        },
      };

    case 'VIDEO_OCCLUSION_TOGGLE':
      return {
        ...state,
        video: {
          ...state.video,
          occlusionEnabled: action.enabled,
        },
      };

    case 'VIDEO_FRAME_ALIGNMENT_SET':
      return {
        ...state,
        video: {
          ...state.video,
          activeFrameAlignment: action.alignment,
        },
      };

    case 'VIDEO_ENTER_STILL_FRAME': {
      const videoData = state.video.data;
      if (!videoData) return state;
      const total = videoData.metadata.frame_count;
      const frameIndex = Math.max(0, Math.min(Math.max(0, total - 1), action.frameIndex));
      const frameEditSessions = snapshotStillFrameSession(state);
      const restored = frameEditSessions[frameIndex] ?? null;

      const resolvedGeometryData =
        action.geometry !== undefined ? action.geometry : (restored?.geometry ?? null);
      const resolvedResults =
        action.geometryResults ?? (resolvedGeometryData ? [resolvedGeometryData] : []);
      const resolvedAppearanceData =
        action.appearance !== undefined ? action.appearance : (restored?.appearance ?? null);
      const resolvedAlignment =
        action.alignment !== undefined ? action.alignment : (restored?.alignmentInfo ?? null);

      const nextPaint: PaintDocumentState = restored
        ? {
            ...restored.paint,
            artworks: state.paint.artworks,
            activeArtworkId: state.paint.activeArtworkId,
            nextArtworkNumber: state.paint.nextArtworkNumber,
            brushConfig: state.paint.brushConfig,
            paintMode: state.paint.paintMode,
            texturePreservation: state.paint.texturePreservation,
          }
        : createFreshPaintPreservingGlobals(state.paint);

      const sameImage = state.image?.id === action.image.id;
      const nextTransform =
        sameImage && state.video.isEditingStillFrame
          ? state.transform
          : computeFitTransform(state.viewportSize, getImageSize(action.image));

      let nextTool = action.activateTool ?? state.activeTool;
      if (nextTool === 'select-surface') {
        nextTool = 'pointer';
      }

      return {
        ...state,
        image: action.image,
        transform: nextTransform,
        zoomMode: sameImage && state.video.isEditingStillFrame ? state.zoomMode : 'fit',
        workspaceMode: 'photo',
        viewMode: 'rgb',
        activeTool: nextTool,
        geometry: {
          status: resolvedGeometryData ? 'ready' : 'idle',
          data: resolvedGeometryData,
          error: null,
        },
        geometryResults: resolvedResults,
        comparisonGeometryId:
          resolvedResults.length > 1 ? (resolvedResults[1]?.metadata.id ?? null) : null,
        appearance: {
          status: resolvedAppearanceData ? 'ready' : 'idle',
          data: resolvedAppearanceData,
          error: null,
        },
        paint: nextPaint,
        video: {
          ...state.video,
          activeFrameIndex: frameIndex,
          isPlaying: false,
          isEditingStillFrame: true,
          selectedSurface: null,
          surfaceSelectionError: null,
          activePlacementId: null,
          frameEditSessions,
          activeFrameAlignment: resolvedAlignment,
        },
      };
    }

    case 'VIDEO_SNAPSHOT_STILL_SESSION': {
      const frameEditSessions = snapshotStillFrameSession(state);
      if (frameEditSessions === state.video.frameEditSessions) {
        return state;
      }
      return {
        ...state,
        video: {
          ...state.video,
          frameEditSessions,
        },
      };
    }

    case 'VIDEO_EXIT_STILL_TO_PLAYBACK': {
      if (!state.video.isEditingStillFrame && !state.image) {
        return state;
      }
      const frameEditSessions = snapshotStillFrameSession(state);
      return {
        ...state,
        image: null,
        transform: IDENTITY_TRANSFORM,
        zoomMode: 'fit',
        viewMode:
          state.viewMode === 'pointcloud' || state.viewMode === 'mesh' || state.viewMode === 'depth'
            ? state.viewMode
            : 'rgb',
        activeTool: resetPaintToolOnReset(state.activeTool),
        geometry: IDLE_GEOMETRY,
        geometryResults: [],
        comparisonGeometryId: null,
        appearance: IDLE_APPEARANCE,
        paint: createFreshPaintPreservingGlobals(state.paint),
        video: {
          ...state.video,
          isPlaying: action.playAfter ?? false,
          isEditingStillFrame: false,
          activeFrameAlignment: null,
          frameEditSessions,
        },
      };
    }

    case 'VIDEO_REMOVE_FRAME_SESSION': {
      const frameEditSessions = Object.fromEntries(
        Object.entries(state.video.frameEditSessions).filter(
          ([key]) => Number(key) !== action.frameIndex,
        ),
      );
      const compiledWorldLayers = state.video.compiledWorldLayers.filter(
        (layer) => layer.sourceFrameIndex !== action.frameIndex,
      );
      const isEditingTarget =
        state.video.isEditingStillFrame && state.video.activeFrameIndex === action.frameIndex;
      return {
        ...state,
        paint: isEditingTarget ? createFreshPaintPreservingGlobals(state.paint) : state.paint,
        video: {
          ...state.video,
          frameEditSessions,
          compiledWorldLayers,
        },
      };
    }

    case 'VIDEO_SET_COMPILED_LAYERS':
      return {
        ...state,
        video: {
          ...state.video,
          compiledWorldLayers: action.layers,
        },
      };
  }
}
