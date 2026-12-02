import type { Vec3Tuple } from '../geometry/geometryAccess';
import type { PlaneFrame } from '../geometry/planeFrame';
import type { PaintDocumentState } from '../painting/paintDocument';
import type {
  AppearanceData,
  GeometryData,
  GeometryModel,
  NormalModel,
  Point2D,
  Size2D,
  VideoModel,
} from './editor';

export type SourceKind = 'image' | 'video';
export type PoseMode = 'pnp_refined' | 'slerp';
export type VideoGeometryMode = 'projected' | 'aligned_mono' | 'fused' | 'mesh';
export type MeshMethod = 'tsdf_marching_cubes' | 'poisson' | 'marching_cubes';
export type MeshEngine = 'auto' | 'native' | 'open3d';

export interface VideoFrameInfo {
  index: number;
  timestamp_sec: number;
  pts: number | null;
  duration_sec: number | null;
  is_keyframe: boolean;
}

export interface VideoMetadata {
  video_id: string;
  filename: string;
  mime_type: string;
  container_format: string;
  codec_name: string;
  width: number;
  height: number;
  processing_width: number;
  processing_height: number;
  rotation_deg: number;
  duration_sec: number;
  nominal_fps: number;
  is_vfr: boolean;
  frame_count: number;
  file_size_bytes: number;
  frames: VideoFrameInfo[];
}

export interface KeyframeCandidate {
  frame_index: number;
  timestamp_sec: number;
  sharpness: number;
  motion_score: number;
  visual_change: number;
  score: number;
  reason: string;
}

export interface KeyframePreviewResult {
  selected: KeyframeCandidate[];
  is_static_scene: boolean;
  analyzed_frame_count: number;
}

export type PoseProvenance = 'measured' | 'tracked' | 'interpolated' | 'invalid';

export interface ReconstructionFramePose {
  frame_index: number;
  timestamp_sec: number;
  is_keyframe: boolean;
  provenance: PoseProvenance;
  camera_to_world: number[][];
  world_to_camera: number[][];
  intrinsics: number[][];
  confidence: number;
  tracked_inliers: number;
  median_reprojection_error_px: number | null;
}

export interface VideoReconstructionMetadata {
  reconstruction_id: string;
  video_id: string;
  backend: string;
  model_id: string;
  created_at_iso: string;
  camera_convention: 'opencv';
  depth_convention: 'camera_z';
  scale_unit: 'arbitrary';
  point_count: number;
  map_width: number;
  map_height: number;
  keyframe_indices: number[];
  pose_mode?: PoseMode;
  submap_count?: number;
  loop_edge_count?: number;
  ba_applied?: boolean;
  poses: ReconstructionFramePose[];
  cached?: boolean;
}

export type ReconstructionJobStatus = 'queued' | 'running' | 'completed' | 'failed';

export interface ReconstructionJob {
  job_id: string;
  video_id: string;
  backend: string;
  status: ReconstructionJobStatus;
  progress: number;
  stage: string;
  error: string | null;
  reconstruction_id: string | null;
  fusion_id?: string | null;
  occlusion_id?: string | null;
  created_at_iso: string;
  updated_at_iso: string;
}

export interface VideoPointCloudData {
  points: Float32Array;
  colors: Uint8Array;
  confidence: Float32Array;
  pointCount: number;
}

export interface VideoReconstructionData {
  metadata: VideoReconstructionMetadata;
  pointCloud: VideoPointCloudData;
}

export interface VideoKeyframeDepthPreview {
  reconstructionId: string;
  frameIndex: number;
  width: number;
  height: number;
  canvas: HTMLCanvasElement;
}

export interface LoadedVideo {
  id: string;
  sourceFile: File;
  streamUrl: string;
  metadata: VideoMetadata;
}

export interface VideoKeyframeGeometry {
  reconstructionId: string;
  frameIndex: number;
  width: number;
  height: number;
  depth: Float32Array;
  confidence: Float32Array;
  pointsWorld: Float32Array;
}

export interface VideoCurvedPatchMesh {
  cols: number;
  rows: number;
  minU: number;
  maxU: number;
  minV: number;
  maxV: number;
  pointsWorld: Float32Array;
  normalsWorld: Float32Array;
}

export interface VideoSurfaceAnchor {
  reconstructionId: string;
  referenceFrameIndex: number;
  referenceTimestampSec: number;
  sourceImagePoint: Point2D;
  worldPosition: Vec3Tuple;
  worldNormal: Vec3Tuple;
  frame: PlaneFrame;
  kind: 'planar' | 'curved';
  curvedPatch: VideoCurvedPatchMesh | null;
  rmsError: number;
  confidence: number;
  localOffsetU: number;
  localOffsetV: number;
  baseWidthWorld: number;
  baseHeightWorld: number;
  occlusionEnabled: boolean;
}

export type SurfaceTrackMode = 'static_stabilize' | 'dynamic_object';
export type PointTrackerBackend = 'auto' | 'tapnextpp' | 'lk';

export interface VideoPlacementTracking {
  trackId: string;
  mode: SurfaceTrackMode;
  trackerUsed: string;
  anchorFrameIndex: number;
  frameIndices: number[];
  /** Flattened 4x4 row-major OpenCV delta matrices, 16 floats per frame index. */
  frameMatricesWorld: Float32Array;
  confidences: number[];
  meanInliers: number;
  cached: boolean;
}

export interface DynamicOcclusionData {
  occlusionId: string;
  reconstructionId: string;
  geometryModel: string;
  width: number;
  height: number;
  depthMax: number;
  frameIndices: number[];
  depthsU16: Uint16Array;
  cached: boolean;
}

export interface VideoArtworkPlacement {
  id: string;
  label: string;
  artworkId: string;
  visible: boolean;
  scale: number;
  rotationRad: number;
  opacity: number;
  anchor: VideoSurfaceAnchor;
  tracking?: VideoPlacementTracking | null;
}

export interface VideoPlacementHistorySnapshot {
  placements: VideoArtworkPlacement[];
  activePlacementId: string | null;
}

export interface DepthFusionParams {
  geometryModel: GeometryModel;
  refineNormals: boolean;
  normalModel: NormalModel;
  smoothIterations: number;
  keyframesOnly: boolean;
  frameStride: number;
  sourceViews: number;
  minValidViews: number;
  maxReprojErrorPx: number;
  max3dDistPct: number;
}

export interface DepthFusionData {
  fusionId: string;
  reconstructionId: string;
  meanCameraDistance: number;
  max3dDistance: number;
  pointCount: number;
  frameIndices: number[];
  pointCloud: VideoPointCloudData & { normals: Float32Array };
}

export interface DepthAlignmentInfo {
  scale: number;
  shift: number;
  usedScaleOnly: boolean;
  inlierCount: number;
  totalPairs: number;
  inlierRatio: number;
  medianAbsRelError: number;
  rmse: number;
}

export interface MeshBuildParams {
  method: MeshMethod;
  engine: MeshEngine;
  targetGridDim: number;
  voxelSize: number;
  sdfTruncVoxels: number;
  poissonDepth: number;
  densityTrimQuantile: number;
  kNeighbors: number;
}

export interface VideoReconstructedMesh {
  meshId: string;
  reconstructionId: string;
  fusionId: string | null;
  method: MeshMethod;
  engineUsed: string;
  vertexCount: number;
  faceCount: number;
  vertices: Float32Array;
  faces: Uint32Array;
  normals: Float32Array;
  colors: Uint8Array;
}

export interface VideoFrameEditSession {
  frameIndex: number;
  timestampSec: number;
  imageSize?: Size2D;
  pose: ReconstructionFramePose;
  paint: PaintDocumentState;
  geometry: GeometryData | null;
  appearance: AppearanceData | null;
  geometrySource: VideoGeometryMode | null;
  alignmentInfo: DepthAlignmentInfo | null;
}

export interface WorldBakedQuadLayer {
  kind: 'quad';
  id: string;
  sourceFrameIndex: number;
  label: string;
  frame: PlaneFrame;
  offsetU: number;
  offsetV: number;
  widthWorld: number;
  heightWorld: number;
  rotationRad: number;
  rgbaPremul: Uint8Array;
  texWidth: number;
  texHeight: number;
  revisionKey: string;
  opacity: number;
  visible: boolean;
  occlusionEnabled: boolean;
  curvedPatch?: VideoCurvedPatchMesh | null;
}

export interface WorldBakedMeshLayer {
  kind: 'mesh';
  id: string;
  sourceFrameIndex: number;
  label: string;
  verticesThreejs: Float32Array;
  uvs: Float32Array;
  indices: Uint32Array;
  rgbaPremul: Uint8Array;
  texWidth: number;
  texHeight: number;
  revisionKey: string;
  opacity: number;
  visible: boolean;
  occlusionEnabled: boolean;
}

export type WorldBakedLayer = WorldBakedQuadLayer | WorldBakedMeshLayer;

export interface VideoState {
  status: 'idle' | 'loading' | 'ready' | 'error';
  data: LoadedVideo | null;
  error: string | null;
  activeFrameIndex: number;
  isPlaying: boolean;
  isEditingStillFrame: boolean;
  backend: VideoModel;
  poseMode: PoseMode;
  geometryMode: VideoGeometryMode;
  fusionParams: DepthFusionParams;
  fusionJob: ReconstructionJob | null;
  fusionStatus: 'idle' | 'loading' | 'ready' | 'error';
  fusionError: string | null;
  fusion: DepthFusionData | null;
  meshParams: MeshBuildParams;
  meshStatus: 'idle' | 'loading' | 'ready' | 'error';
  meshError: string | null;
  mesh: VideoReconstructedMesh | null;
  keyframePreview: KeyframePreviewResult | null;
  keyframePreviewStatus: 'idle' | 'loading' | 'ready' | 'error';
  keyframePreviewError: string | null;
  job: ReconstructionJob | null;
  reconstructionStatus: 'idle' | 'loading' | 'ready' | 'error';
  reconstruction: VideoReconstructionData | null;
  reconstructionError: string | null;
  activeKeyframeDepth: VideoKeyframeDepthPreview | null;
  depthPreviewStatus: 'idle' | 'loading' | 'ready' | 'error';
  keyframeGeometries: Record<number, VideoKeyframeGeometry>;
  keyframeGeometryStatus: 'idle' | 'loading' | 'ready' | 'error';
  selectedSurface: VideoSurfaceAnchor | null;
  surfaceSelectionError: string | null;
  placements: VideoArtworkPlacement[];
  activePlacementId: string | null;
  nextPlacementNumber: number;
  undoStack: VideoPlacementHistorySnapshot[];
  redoStack: VideoPlacementHistorySnapshot[];
  frameEditSessions: Record<number, VideoFrameEditSession>;
  compiledWorldLayers: WorldBakedLayer[];
  activeFrameAlignment: DepthAlignmentInfo | null;
  trackingStatus: 'idle' | 'loading' | 'error';
  trackingPlacementId: string | null;
  trackingError: string | null;
  occlusionJob: ReconstructionJob | null;
  occlusionStatus: 'idle' | 'loading' | 'ready' | 'error';
  occlusionError: string | null;
  occlusion: DynamicOcclusionData | null;
  occlusionEnabled: boolean;
}
