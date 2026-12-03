import { createContext } from 'react';
import type { ModelAvailability } from '../api/backend';
import type { AutoAnchorMode } from '../geometry/autoSurfaceAnchor';
import type { DepthComparison } from '../geometry/depthComparison';
import type { ArtworkPlacement } from '../painting/artworkPlacement';
import type { BrushEngine, BrushStroke } from '../painting/brushEngine';
import type { ImageSpaceBrushEngine, ImageSpaceStroke } from '../painting/imageSpacePaint';
import type { BrushUiConfig } from '../painting/paintDocument';
import type { PlanarDecalSurface } from '../painting/planarDecal';
import type { PlanarPaintRenderer } from '../painting/planarPaintRenderer';
import type {
  AppearanceModel,
  EditorTool,
  GeometryModel,
  NormalModel,
  PaintMode,
  Point2D,
  Size2D,
  VideoModel,
  ViewMode,
  ViewportTransform,
  ZoomMode,
} from '../types/editor';
import type {
  DepthFusionParams,
  MeshBuildParams,
  PoseMode,
  VideoArtworkPlacement,
  VideoGeometryMode,
  VideoSurfaceAnchor,
} from '../types/video';
import type { CursorStore } from './cursorStore';
import type { EditorState } from './editorReducer';

export interface EditorContextValue {
  state: EditorState;
  cursorStore: CursorStore;
  fileInputRef: React.RefObject<HTMLInputElement | null>;
  videoFileInputRef: React.RefObject<HTMLInputElement | null>;
  artworkFileInputRef: React.RefObject<HTMLInputElement | null>;
  brushEngineRef: React.RefObject<BrushEngine>;
  imageBrushEngineRef: React.RefObject<ImageSpaceBrushEngine>;
  paintRendererRef: React.RefObject<PlanarPaintRenderer | null>;
  openFilePicker: () => void;
  openVideoFilePicker: () => void;
  openArtworkFilePicker: () => void;
  importFile: (file: File) => Promise<void>;
  importVideo: (file: File) => Promise<void>;
  importArtworkFile: (file: File) => Promise<void>;
  clearError: () => void;
  setViewportSize: (size: Size2D) => void;
  setTransform: (transform: ViewportTransform, zoomMode?: ZoomMode) => void;
  fitToScreen: () => void;
  zoomToActualSize: () => void;
  zoomIn: () => void;
  zoomOut: () => void;
  setActiveTool: (tool: EditorTool) => void;
  setViewMode: (mode: ViewMode) => void;
  openArtworkEditor: (artworkId?: string) => void;
  createBlankArtwork: (width?: number, height?: number) => void;
  returnToPhoto: () => void;
  resizeActiveArtwork: (width: number, height: number) => void;
  commitArtworkStroke: (stroke: BrushStroke) => void;
  clearActiveArtwork: () => void;
  setActiveArtwork: (artworkId: string | null) => void;
  removeArtwork: (artworkId: string) => void;
  placeArtworkAtImagePoint: (artworkId: string, imagePoint?: Point2D) => void;
  updatePlacement: (placement: ArtworkPlacement, recordHistory?: boolean) => void;
  setActivePlacement: (placementId: string | null) => void;
  togglePlacementVisibility: (placementId: string) => void;
  removePlacement: (placementId: string) => void;
  reanchorPlacement: (placementId: string, imagePoint?: Point2D) => void;
  createBrushObject: (label?: string) => void;
  setActiveBrushObject: (brushObjectId: string | null) => void;
  toggleBrushObjectVisibility: (brushObjectId: string) => void;
  removeBrushObject: (brushObjectId: string) => void;
  reorderSceneObject: (fromIndex: number, toIndex: number) => void;
  geometryModel: GeometryModel;
  setGeometryModel: (model: GeometryModel) => void;
  modelAvailability: ModelAvailability | null;
  refineGeometryNormals: boolean;
  setRefineGeometryNormals: (enabled: boolean) => void;
  normalModel: NormalModel;
  setNormalModel: (model: NormalModel) => void;
  smoothGeometry: boolean;
  setSmoothGeometry: (enabled: boolean) => void;
  smoothingPasses: number;
  setSmoothingPasses: (passes: number) => void;
  geometryComparison: (DepthComparison & { preview: HTMLCanvasElement }) | null;
  setGeometryComparison: (id: string) => void;
  activateGeometry: (id: string) => void;
  generateGeometry: () => Promise<void>;
  cancelGeometry: () => void;
  appearanceModel: AppearanceModel;
  setAppearanceModel: (model: AppearanceModel) => void;
  generateAppearance: () => Promise<void>;
  cancelAppearance: () => void;
  selectSurfaceAtImagePoint: (imagePoint: Point2D) => Promise<void>;
  setActiveSurface: (surfaceId: string) => void;
  removeSurface: (surfaceId: string) => void;
  reorderSurfaces: (fromIndex: number, toIndex: number) => void;
  setFootprintExtent: (surfaceId: string, extentScale: number) => void;
  setBrushConfig: (patch: Partial<BrushUiConfig>) => void;
  setPaintMode: (mode: PaintMode) => void;
  setTexturePreservation: (value: number) => void;
  setPaintOverlayOptions: (patch: {
    showSupportOverlay?: boolean;
    showFootprintPreview?: boolean;
    cleanPreview?: boolean;
  }) => void;
  commitBrushStroke: (stroke: BrushStroke) => void;
  commitBrushStrokeBatch: (strokes: BrushStroke[]) => void;
  commitAutoStroke: (payload: {
    anchorMode: AutoAnchorMode;
    newPlanarSurface?: PlanarDecalSurface | null;
    planarStroke?: BrushStroke | null;
    imageStroke?: ImageSpaceStroke | null;
  }) => void;
  undoPaint: () => void;
  redoPaint: () => void;
  exportPng: () => Promise<void>;
  setVideoFrameIndex: (frameIndex: number) => void;
  setVideoPlaying: (playing: boolean) => void;
  previewVideoKeyframes: (targetCount?: number) => Promise<void>;
  reconstructVideo: (
    targetKeyframes?: number,
    poseMode?: PoseMode | boolean,
    backend?: VideoModel,
  ) => Promise<void>;
  cancelVideoReconstruction: () => void;
  setVideoBackend: (backend: VideoModel) => void;
  setVideoPoseMode: (poseMode: PoseMode) => void;
  setVideoGeometryMode: (mode: VideoGeometryMode) => void;
  isPreparingStillFrame: boolean;
  enterVideoStillFrame: (
    frameIndex?: number,
    options?: { activateTool?: EditorTool; preferAlignedMono?: boolean },
  ) => Promise<void>;
  exitVideoStillToPlayback: (playAfter?: boolean) => void;
  removeVideoFrameSession: (frameIndex: number) => void;
  runAlignedFrameGeometry: () => Promise<void>;
  setFusionParams: (patch: Partial<DepthFusionParams>) => void;
  runVideoDepthFusion: () => Promise<void>;
  cancelVideoDepthFusion: () => void;
  setMeshParams: (patch: Partial<MeshBuildParams>) => void;
  buildVideoMesh: () => Promise<void>;
  cancelVideoMesh: () => void;
  loadVideoKeyframeDepth: (frameIndex: number) => Promise<void>;
  selectVideoSurfaceAtPoint: (imagePoint: Point2D) => Promise<void>;
  clearVideoSurfaceSelection: () => void;
  placeArtworkOnVideoSurface: (
    artworkId: string,
    options?: { anchor?: VideoSurfaceAnchor; imagePoint?: Point2D },
  ) => Promise<void>;
  updateVideoPlacement: (placement: VideoArtworkPlacement, recordHistory?: boolean) => void;
  setActiveVideoPlacement: (placementId: string | null) => void;
  toggleVideoPlacementVisibility: (placementId: string) => void;
  removeVideoPlacement: (placementId: string) => void;
  reanchorVideoPlacementAtPoint: (placementId: string, imagePoint: Point2D) => Promise<void>;
  reorderVideoPlacements: (fromIndex: number, toIndex: number) => void;
  trackVideoPlacementSurface: (
    placementId: string,
    mode: 'static_stabilize' | 'dynamic_object',
    trackerBackend?: 'auto' | 'tapnextpp' | 'lk',
  ) => Promise<void>;
  clearVideoPlacementTracking: (placementId: string) => void;
  runVideoDynamicOcclusion: (options?: {
    frameStride?: number;
    maxWidth?: number;
  }) => Promise<void>;
  cancelVideoDynamicOcclusion: () => void;
  setVideoOcclusionEnabled: (enabled: boolean) => void;
}

export const EditorContext = createContext<EditorContextValue | null>(null);
