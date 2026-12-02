import { createDepthPreviewCanvas } from '../editor/geometryVisualizations';
import type {
  GeometryData,
  GeometryMetadata,
  GeometryModel,
  LoadedImage,
  NormalModel,
} from '../types/editor';
import type {
  DepthAlignmentInfo,
  DepthFusionData,
  DepthFusionParams,
  DynamicOcclusionData,
  MeshBuildParams,
  MeshMethod,
  PointTrackerBackend,
  ReconstructionJob,
  SurfaceTrackMode,
  VideoKeyframeDepthPreview,
  VideoKeyframeGeometry,
  VideoPlacementTracking,
  VideoReconstructedMesh,
  VideoReconstructionData,
  VideoReconstructionMetadata,
} from '../types/video';
import { API_BASE, parseErrorMessage } from './backend';
import { hydrateGeometryDataFromMetadata } from './geometryClient';

function assertFinitePoseMatrix(matrix: unknown, expectedRows: number, expectedCols: number): void {
  if (!Array.isArray(matrix) || matrix.length !== expectedRows) {
    throw new Error(`Invalid camera matrix row count: expected ${expectedRows}.`);
  }
  for (const row of matrix) {
    if (!Array.isArray(row) || row.length !== expectedCols) {
      throw new Error(`Invalid camera matrix column count: expected ${expectedCols}.`);
    }
    for (const val of row) {
      if (typeof val !== 'number' || !Number.isFinite(val)) {
        throw new Error('Reconstruction metadata contains non-finite matrix entries.');
      }
    }
  }
}

export function validateReconstructionMetadata(raw: unknown): VideoReconstructionMetadata {
  if (!raw || typeof raw !== 'object') {
    throw new Error('Reconstruction metadata response is malformed.');
  }
  const meta = raw as Partial<VideoReconstructionMetadata>;
  if (
    typeof meta.reconstruction_id !== 'string' ||
    typeof meta.video_id !== 'string' ||
    !Array.isArray(meta.keyframe_indices) ||
    !Array.isArray(meta.poses) ||
    typeof meta.map_width !== 'number' ||
    typeof meta.map_height !== 'number' ||
    meta.map_width <= 0 ||
    meta.map_height <= 0
  ) {
    throw new Error('Reconstruction metadata is missing required fields.');
  }

  for (const rawPose of meta.poses as unknown[]) {
    if (!rawPose || typeof rawPose !== 'object') {
      throw new Error('Reconstruction pose entry is malformed.');
    }
    const pose = rawPose as Record<string, unknown>;
    assertFinitePoseMatrix(pose.camera_to_world, 4, 4);
    assertFinitePoseMatrix(pose.world_to_camera, 4, 4);
    assertFinitePoseMatrix(pose.intrinsics, 3, 3);
  }
  return meta as VideoReconstructionMetadata;
}

export async function fetchReconstructionJob(
  jobId: string,
  signal?: AbortSignal,
): Promise<ReconstructionJob> {
  const response = await fetch(
    `${API_BASE}/api/reconstructions/jobs/${encodeURIComponent(jobId)}`,
    { signal },
  );
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as ReconstructionJob;
}

async function fetchBinaryArray(url: string, signal?: AbortSignal): Promise<ArrayBuffer> {
  const response = await fetch(url, { signal });
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return response.arrayBuffer();
}

export async function fetchReconstructionData(
  reconstructionId: string,
  signal?: AbortSignal,
): Promise<VideoReconstructionData> {
  const encodedId = encodeURIComponent(reconstructionId);
  const metaResp = await fetch(`${API_BASE}/api/reconstructions/${encodedId}`, { signal });
  if (!metaResp.ok) {
    throw new Error(await parseErrorMessage(metaResp));
  }
  const metadata = validateReconstructionMetadata(await metaResp.json());

  const [pointsBuf, colorsBuf, confBuf] = await Promise.all([
    fetchBinaryArray(`${API_BASE}/api/reconstructions/${encodedId}/pointcloud/maps/points`, signal),
    fetchBinaryArray(`${API_BASE}/api/reconstructions/${encodedId}/pointcloud/maps/colors`, signal),
    fetchBinaryArray(
      `${API_BASE}/api/reconstructions/${encodedId}/pointcloud/maps/confidence`,
      signal,
    ),
  ]);

  const points = new Float32Array(pointsBuf);
  const colors = new Uint8Array(colorsBuf);
  const confidence = new Float32Array(confBuf);
  const pointCount = confidence.length;

  if (points.length !== pointCount * 3 || colors.length !== pointCount * 3) {
    throw new Error(
      `Point cloud buffer mismatch: received ${points.length} point coords, ${colors.length} color channels for ${pointCount} points.`,
    );
  }

  return {
    metadata,
    pointCloud: {
      points,
      colors,
      confidence,
      pointCount,
    },
  };
}

export async function fetchKeyframeDepthPreview(
  reconstructionId: string,
  frameIndex: number,
  width: number,
  height: number,
  signal?: AbortSignal,
): Promise<VideoKeyframeDepthPreview> {
  const encodedId = encodeURIComponent(reconstructionId);
  const [depthBuf, confBuf] = await Promise.all([
    fetchBinaryArray(
      `${API_BASE}/api/reconstructions/${encodedId}/frames/${frameIndex}/maps/depth`,
      signal,
    ),
    fetchBinaryArray(
      `${API_BASE}/api/reconstructions/${encodedId}/frames/${frameIndex}/maps/confidence`,
      signal,
    ),
  ]);

  const depth = new Float32Array(depthBuf);
  const conf = new Float32Array(confBuf);
  const expected = width * height;
  if (depth.length !== expected || conf.length !== expected) {
    throw new Error(`Keyframe depth dimensions mismatch: expected ${expected} pixels.`);
  }

  const mask = new Uint8Array(expected);
  for (let i = 0; i < expected; i++) {
    const d = depth[i];
    const c = conf[i];
    mask[i] = d !== undefined && Number.isFinite(d) && d > 0 && c !== undefined && c > 0 ? 1 : 0;
  }

  const canvas = createDepthPreviewCanvas(depth, mask, width, height);
  return {
    reconstructionId,
    frameIndex,
    width,
    height,
    canvas,
  };
}

export async function fetchKeyframeGeometryMaps(
  reconstructionId: string,
  frameIndex: number,
  width: number,
  height: number,
  signal?: AbortSignal,
): Promise<VideoKeyframeGeometry> {
  const encodedId = encodeURIComponent(reconstructionId);
  const [depthBuf, confBuf, pointsBuf] = await Promise.all([
    fetchBinaryArray(
      `${API_BASE}/api/reconstructions/${encodedId}/frames/${frameIndex}/maps/depth`,
      signal,
    ),
    fetchBinaryArray(
      `${API_BASE}/api/reconstructions/${encodedId}/frames/${frameIndex}/maps/confidence`,
      signal,
    ),
    fetchBinaryArray(
      `${API_BASE}/api/reconstructions/${encodedId}/frames/${frameIndex}/maps/points`,
      signal,
    ),
  ]);

  const depth = new Float32Array(depthBuf);
  const confidence = new Float32Array(confBuf);
  const pointsWorld = new Float32Array(pointsBuf);
  const expected = width * height;
  if (
    depth.length !== expected ||
    confidence.length !== expected ||
    pointsWorld.length !== expected * 3
  ) {
    throw new Error(
      `Keyframe geometry mismatch at frame ${frameIndex}: expected ${expected} pixels.`,
    );
  }

  return {
    reconstructionId,
    frameIndex,
    width,
    height,
    depth,
    confidence,
    pointsWorld,
  };
}

export async function fetchProjectedFrameGeometry(
  reconstructionId: string,
  frameImage: LoadedImage,
  frameIndex: number,
  options: { fusionId?: string | null; meshId?: string | null; maxWidth?: number } = {},
  signal?: AbortSignal,
): Promise<GeometryData> {
  const response = await fetch(
    `${API_BASE}/api/reconstructions/${encodeURIComponent(reconstructionId)}/frames/${frameIndex}/project-geometry`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        fusion_id: options.fusionId ?? null,
        mesh_id: options.meshId ?? null,
        max_width: options.maxWidth ?? 1024,
      }),
      signal,
    },
  );
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  const metadata = (await response.json()) as GeometryMetadata;
  return hydrateGeometryDataFromMetadata(frameImage, metadata, signal);
}

interface AlignGeometryResponse extends GeometryMetadata {
  alignment?: {
    scale: number;
    shift: number;
    used_scale_only: boolean;
    inlier_count: number;
    total_pairs: number;
    inlier_ratio: number;
    median_abs_rel_error: number;
    rmse: number;
  };
}

export async function fetchAlignedFrameGeometry(
  reconstructionId: string,
  frameImage: LoadedImage,
  frameIndex: number,
  options: {
    model?: GeometryModel;
    refineNormals?: boolean;
    normalModel?: NormalModel;
    smoothIterations?: number;
    fusionId?: string | null;
  } = {},
  signal?: AbortSignal,
): Promise<{ geometry: GeometryData; alignment: DepthAlignmentInfo | null }> {
  const response = await fetch(
    `${API_BASE}/api/reconstructions/${encodeURIComponent(reconstructionId)}/frames/${frameIndex}/align-geometry`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: options.model ?? null,
        refine_normals: options.refineNormals ?? false,
        normal_model: options.refineNormals ? (options.normalModel ?? null) : null,
        smooth_iterations: options.smoothIterations ?? 0,
        fusion_id: options.fusionId ?? null,
      }),
      signal,
    },
  );
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  const payload = (await response.json()) as AlignGeometryResponse;
  const geometry = await hydrateGeometryDataFromMetadata(
    frameImage,
    payload,
    signal,
    options.model,
  );
  const raw = payload.alignment;
  const alignment: DepthAlignmentInfo | null = raw
    ? {
        scale: raw.scale,
        shift: raw.shift,
        usedScaleOnly: raw.used_scale_only,
        inlierCount: raw.inlier_count,
        totalPairs: raw.total_pairs,
        inlierRatio: raw.inlier_ratio,
        medianAbsRelError: raw.median_abs_rel_error,
        rmse: raw.rmse,
      }
    : null;
  return { geometry, alignment };
}

export async function startDepthFusionJob(
  reconstructionId: string,
  params: DepthFusionParams,
  signal?: AbortSignal,
): Promise<ReconstructionJob> {
  const response = await fetch(
    `${API_BASE}/api/reconstructions/${encodeURIComponent(reconstructionId)}/fuse-depth`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        geometry_model: params.geometryModel,
        refine_normals: params.refineNormals,
        normal_model: params.refineNormals ? params.normalModel : null,
        smooth_iterations: params.smoothIterations,
        keyframes_only: params.keyframesOnly,
        frame_stride: params.frameStride,
        source_views: params.sourceViews,
        min_valid_views: params.minValidViews,
        max_reproj_error_px: params.maxReprojErrorPx,
        max_3d_dist_ratio: params.max3dDistPct / 100.0,
      }),
      signal,
    },
  );
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as ReconstructionJob;
}

interface RawFusionMetadata {
  fusion_id: string;
  reconstruction_id: string;
  mean_camera_distance: number;
  max_3d_distance: number;
  point_count: number;
  frame_indices: number[];
}

export async function fetchDepthFusionData(
  reconstructionId: string,
  fusionId: string,
  signal?: AbortSignal,
): Promise<DepthFusionData> {
  const rEnc = encodeURIComponent(reconstructionId);
  const fEnc = encodeURIComponent(fusionId);
  const metaResp = await fetch(`${API_BASE}/api/reconstructions/${rEnc}/fusions/${fEnc}`, {
    signal,
  });
  if (!metaResp.ok) {
    throw new Error(await parseErrorMessage(metaResp));
  }
  const meta = (await metaResp.json()) as RawFusionMetadata;

  const [ptsBuf, colBuf, nrmBuf, confBuf] = await Promise.all([
    fetchBinaryArray(
      `${API_BASE}/api/reconstructions/${rEnc}/fusions/${fEnc}/pointcloud/maps/points`,
      signal,
    ),
    fetchBinaryArray(
      `${API_BASE}/api/reconstructions/${rEnc}/fusions/${fEnc}/pointcloud/maps/colors`,
      signal,
    ),
    fetchBinaryArray(
      `${API_BASE}/api/reconstructions/${rEnc}/fusions/${fEnc}/pointcloud/maps/normals`,
      signal,
    ),
    fetchBinaryArray(
      `${API_BASE}/api/reconstructions/${rEnc}/fusions/${fEnc}/pointcloud/maps/confidence`,
      signal,
    ),
  ]);

  const points = new Float32Array(ptsBuf);
  const colors = new Uint8Array(colBuf);
  const normals = new Float32Array(nrmBuf);
  const confidence = new Float32Array(confBuf);
  const pointCount = confidence.length;

  return {
    fusionId: meta.fusion_id,
    reconstructionId: meta.reconstruction_id,
    meanCameraDistance: meta.mean_camera_distance,
    max3dDistance: meta.max_3d_distance,
    pointCount,
    frameIndices: meta.frame_indices,
    pointCloud: { points, colors, normals, confidence, pointCount },
  };
}

interface RawMeshMetadata {
  mesh_id: string;
  reconstruction_id: string;
  fusion_id: string | null;
  method: MeshMethod;
  engine_used: string;
  vertex_count: number;
  face_count: number;
}

export async function buildReconstructionMesh(
  reconstructionId: string,
  params: MeshBuildParams,
  fusionId: string | null,
  signal?: AbortSignal,
): Promise<VideoReconstructedMesh> {
  const rEnc = encodeURIComponent(reconstructionId);
  const resp = await fetch(`${API_BASE}/api/reconstructions/${rEnc}/mesh`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      method: params.method,
      engine: params.engine,
      fusion_id: fusionId,
      target_grid_dim: params.targetGridDim,
      voxel_size: params.voxelSize,
      sdf_trunc_voxels: params.sdfTruncVoxels,
      poisson_depth: params.poissonDepth,
      density_trim_quantile: params.densityTrimQuantile,
      k_neighbors: params.kNeighbors,
    }),
    signal,
  });
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp));
  }
  const meta = (await resp.json()) as RawMeshMetadata;
  const mEnc = encodeURIComponent(meta.mesh_id);

  const [vBuf, fBuf, nBuf, cBuf] = await Promise.all([
    fetchBinaryArray(
      `${API_BASE}/api/reconstructions/${rEnc}/meshes/${mEnc}/maps/vertices`,
      signal,
    ),
    fetchBinaryArray(`${API_BASE}/api/reconstructions/${rEnc}/meshes/${mEnc}/maps/faces`, signal),
    fetchBinaryArray(`${API_BASE}/api/reconstructions/${rEnc}/meshes/${mEnc}/maps/normals`, signal),
    fetchBinaryArray(`${API_BASE}/api/reconstructions/${rEnc}/meshes/${mEnc}/maps/colors`, signal),
  ]);

  return {
    meshId: meta.mesh_id,
    reconstructionId: meta.reconstruction_id,
    fusionId: meta.fusion_id,
    method: meta.method,
    engineUsed: meta.engine_used,
    vertexCount: meta.vertex_count,
    faceCount: meta.face_count,
    vertices: new Float32Array(vBuf),
    faces: new Uint32Array(fBuf),
    normals: new Float32Array(nBuf),
    colors: new Uint8Array(cBuf),
  };
}

export function buildMeshPlyDownloadUrl(reconstructionId: string, meshId: string): string {
  return `${API_BASE}/api/reconstructions/${encodeURIComponent(reconstructionId)}/meshes/${encodeURIComponent(meshId)}/export.ply`;
}

export interface TrackSurfaceParams {
  anchorFrameIndex: number;
  mode: SurfaceTrackMode;
  trackerBackend: PointTrackerBackend;
  worldPosition: readonly [number, number, number];
  axisU: readonly [number, number, number];
  axisV: readonly [number, number, number];
  offsetU: number;
  offsetV: number;
  widthWorld: number;
  heightWorld: number;
  rotationRad: number;
  fusionId?: string | null;
  occlusionId?: string | null;
}

interface RawTrackSurfaceResponse {
  track_id: string;
  reconstruction_id: string;
  mode: SurfaceTrackMode;
  tracker_used: string;
  anchor_frame_index: number;
  frame_indices: number[];
  matrices_world: number[][][];
  confidences: number[];
  inlier_counts: number[];
  mean_inliers: number;
  cached: boolean;
}

export async function trackVideoSurface(
  reconstructionId: string,
  params: TrackSurfaceParams,
  signal?: AbortSignal,
): Promise<VideoPlacementTracking> {
  const rEnc = encodeURIComponent(reconstructionId);
  const resp = await fetch(`${API_BASE}/api/reconstructions/${rEnc}/track-surface`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      anchor_frame_index: params.anchorFrameIndex,
      mode: params.mode,
      tracker_backend: params.trackerBackend,
      world_position: params.worldPosition,
      axis_u: params.axisU,
      axis_v: params.axisV,
      offset_u: params.offsetU,
      offset_v: params.offsetV,
      width_world: params.widthWorld,
      height_world: params.heightWorld,
      rotation_rad: params.rotationRad,
      fusion_id: params.fusionId ?? null,
      occlusion_id: params.occlusionId ?? null,
    }),
    signal,
  });
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp));
  }
  const raw = (await resp.json()) as RawTrackSurfaceResponse;
  const count = raw.frame_indices.length;
  if (!Array.isArray(raw.matrices_world) || raw.matrices_world.length !== count) {
    throw new Error('Surface tracking response has mismatched frame matrices count.');
  }
  const frameMatricesWorld = new Float32Array(count * 16);
  for (let i = 0; i < count; i++) {
    const mat = raw.matrices_world[i];
    assertFinitePoseMatrix(mat, 4, 4);
    const matArr = mat as number[][];
    const base = i * 16;
    for (let r = 0; r < 4; r++) {
      const row = matArr[r];
      for (let c = 0; c < 4; c++) {
        frameMatricesWorld[base + r * 4 + c] = row?.[c] ?? 0;
      }
    }
  }
  return {
    trackId: raw.track_id,
    mode: raw.mode,
    trackerUsed: raw.tracker_used,
    anchorFrameIndex: raw.anchor_frame_index,
    frameIndices: raw.frame_indices,
    frameMatricesWorld,
    confidences: raw.confidences,
    meanInliers: raw.mean_inliers,
    cached: raw.cached,
  };
}

export interface DynamicOcclusionParams {
  geometryModel: GeometryModel;
  maxWidth?: number;
  frameStride?: number;
  smoothIterations?: number;
  fusionId?: string | null;
  exclusionBoxesNorm?: number[][];
}

export async function startDynamicOcclusionJob(
  reconstructionId: string,
  params: DynamicOcclusionParams,
  signal?: AbortSignal,
): Promise<ReconstructionJob> {
  const rEnc = encodeURIComponent(reconstructionId);
  const resp = await fetch(`${API_BASE}/api/reconstructions/${rEnc}/dynamic-occlusion`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      geometry_model: params.geometryModel,
      max_width: params.maxWidth ?? 384,
      frame_stride: params.frameStride ?? 1,
      smooth_iterations: params.smoothIterations ?? 1,
      fusion_id: params.fusionId ?? null,
      exclusion_boxes_norm: params.exclusionBoxesNorm ?? [],
    }),
    signal,
  });
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp));
  }
  return (await resp.json()) as ReconstructionJob;
}

interface RawDynamicOcclusionMetadata {
  occlusion_id: string;
  reconstruction_id: string;
  geometry_model: string;
  width: number;
  height: number;
  depth_max: number;
  frame_indices: number[];
  cached?: boolean;
}

export async function fetchDynamicOcclusionData(
  reconstructionId: string,
  occlusionId: string,
  signal?: AbortSignal,
): Promise<DynamicOcclusionData> {
  const rEnc = encodeURIComponent(reconstructionId);
  const oEnc = encodeURIComponent(occlusionId);
  const metaResp = await fetch(`${API_BASE}/api/reconstructions/${rEnc}/occlusions/${oEnc}`, {
    signal,
  });
  if (!metaResp.ok) {
    throw new Error(await parseErrorMessage(metaResp));
  }
  const meta = (await metaResp.json()) as RawDynamicOcclusionMetadata;
  const depthsBuf = await fetchBinaryArray(
    `${API_BASE}/api/reconstructions/${rEnc}/occlusions/${oEnc}/depths`,
    signal,
  );
  const depthsU16 = new Uint16Array(depthsBuf);
  const expectedLen = meta.frame_indices.length * meta.width * meta.height;
  if (depthsU16.length !== expectedLen) {
    throw new Error(
      `Dynamic occlusion depth buffer length mismatch: expected ${expectedLen}, got ${depthsU16.length}.`,
    );
  }
  return {
    occlusionId: meta.occlusion_id,
    reconstructionId: meta.reconstruction_id,
    geometryModel: meta.geometry_model,
    width: meta.width,
    height: meta.height,
    depthMax: meta.depth_max,
    frameIndices: meta.frame_indices,
    depthsU16,
    cached: Boolean(meta.cached),
  };
}
