import {
  Box,
  Crosshair,
  Download,
  Film,
  Layers,
  Paintbrush,
  Play,
  Sparkles,
  X,
} from 'lucide-react';
import { useId, useState } from 'react';
import { buildMeshPlyDownloadUrl } from '../api/reconstructionClient';
import { useEditor } from '../hooks/useEditor';
import { GEOMETRY_MODELS, NORMAL_MODELS, VIDEO_MODELS } from '../types/editor';
import type { MeshEngine, MeshMethod, PoseMode, VideoGeometryMode } from '../types/video';
import { formatDimensions, formatFileSize } from '../utils/format';
import { ModelSelect } from './ModelSelect';

function formatBackendTitle(backend: string): string {
  if (backend === 'colmap') return 'COLMAP';
  if (backend === 'vipe') return 'ViPE';
  if (backend === 'vggt-nc') return 'VGGT (NC)';
  return 'VGGT';
}

function formatBackendSummary(backend: string): string {
  if (backend === 'colmap') {
    return 'COLMAP SIFT + Vocab-Tree / Global & Incremental SfM poses aligned with RANSAC monocular depth.';
  }
  if (backend === 'vipe') {
    return 'NVIDIA ViPE SLAM + GeoCalib lens calibration across the video, aligned with triangulated MoGe-3 (MIT) depths.';
  }
  const licenseNote =
    backend === 'vggt-nc'
      ? 'public non-commercial VGGT-1B weights (no HF login)'
      : 'Meta VGGT-1B-Commercial weights';
  return `Overlapping 10-frame VGGT submaps (${licenseNote}) keep VRAM bounded while SL(4)/Sim(3) alignment and bundle adjustment fuse arbitrary keyframe counts.`;
}

function formatActiveGeometryLabel(
  mode: VideoGeometryMode,
  hasMesh: boolean,
  hasFusion: boolean,
): string {
  if (mode === 'aligned_mono') return 'Frame Aligned';
  if (mode === 'mesh' || (mode === 'projected' && hasMesh)) return '3D Mesh';
  if (mode === 'fused' || hasFusion) return 'Fused Cloud';
  return 'Sparse Cloud';
}

export function SceneVideoSection() {
  const {
    state,
    modelAvailability,
    isPreparingStillFrame,
    geometryModel,
    setGeometryModel,
    refineGeometryNormals,
    setRefineGeometryNormals,
    normalModel,
    setNormalModel,
    smoothGeometry,
    setSmoothGeometry,
    smoothingPasses,
    setSmoothingPasses,
    previewVideoKeyframes,
    reconstructVideo,
    cancelVideoReconstruction,
    setVideoBackend,
    setVideoPoseMode,
    setVideoGeometryMode,
    enterVideoStillFrame,
    exitVideoStillToPlayback,
    runAlignedFrameGeometry,
    cancelGeometry,
    setFusionParams,
    runVideoDepthFusion,
    cancelVideoDepthFusion,
    setMeshParams,
    buildVideoMesh,
    cancelVideoMesh,
    runVideoDynamicOcclusion,
    cancelVideoDynamicOcclusion,
    setVideoOcclusionEnabled,
    setVideoFrameIndex,
    setVideoPlaying,
    setViewMode,
    setActiveTool,
    clearVideoSurfaceSelection,
  } = useEditor();

  const targetKeyframesInputId = useId();
  const [targetKeyframes, setTargetKeyframes] = useState(8);
  const [keyframeDraft, setKeyframeDraft] = useState<{ videoId: string; text: string } | null>(
    null,
  );
  const [occlusionStride, setOcclusionStride] = useState(1);

  const {
    data: video,
    activeFrameIndex,
    isEditingStillFrame,
    backend,
    poseMode,
    geometryMode,
    fusionParams,
    fusionJob,
    fusionStatus,
    fusionError,
    fusion,
    meshParams,
    meshStatus,
    meshError,
    mesh,
    occlusionJob,
    occlusionStatus,
    occlusionError,
    occlusion,
    occlusionEnabled,
    trackingStatus,
    keyframePreview,
    keyframePreviewStatus,
    keyframePreviewError,
    job,
    reconstructionStatus,
    reconstruction,
    reconstructionError,
    keyframeGeometryStatus,
    selectedSurface,
    surfaceSelectionError,
    frameEditSessions,
    compiledWorldLayers,
    activeFrameAlignment,
  } = state.video;

  if (!video) return null;

  const { metadata } = video;
  const backendUnavailableReason = modelAvailability?.unavailable[backend];
  const open3dAvailable = Boolean(modelAvailability?.open3d_available);
  const isRunning = reconstructionStatus === 'loading';
  const isFusing = fusionStatus === 'loading';
  const isMeshing = meshStatus === 'loading';
  const isOccluding = occlusionStatus === 'loading';
  const isTracking = trackingStatus === 'loading';
  const isAligning = state.geometry.status === 'loading' || isPreparingStillFrame;
  const isScenePipelineBusy = isRunning || isFusing || isMeshing || isOccluding || isAligning;
  const isSelectingSurface = state.activeTool === 'select-surface';
  const isFastFrameMode = geometryMode === 'aligned_mono';
  const editedFrameCount = Object.keys(frameEditSessions).length;
  const minSelectableKeyframes = metadata.frame_count <= 1 ? 1 : 2;
  const maxSelectableKeyframes = Math.max(minSelectableKeyframes, metadata.frame_count);
  const clampedTargetKeyframes = Math.max(
    minSelectableKeyframes,
    Math.min(targetKeyframes, maxSelectableKeyframes),
  );
  const activeKeyframeDraftText =
    keyframeDraft?.videoId === video.id ? keyframeDraft.text : String(clampedTargetKeyframes);
  const isKeyframeControlDisabled =
    isScenePipelineBusy || isTracking || keyframePreviewStatus === 'loading';

  const resolveTargetKeyframes = (rawValue?: string): number => {
    const text = rawValue ?? (keyframeDraft?.videoId === video.id ? keyframeDraft.text : null);
    if (text === null) return clampedTargetKeyframes;
    const parsed = Number.parseInt(text, 10);
    return Number.isFinite(parsed)
      ? Math.max(minSelectableKeyframes, Math.min(maxSelectableKeyframes, parsed))
      : clampedTargetKeyframes;
  };

  const commitKeyframeDraft = (rawValue?: string) => {
    const text = rawValue ?? (keyframeDraft?.videoId === video.id ? keyframeDraft.text : null);
    setKeyframeDraft(null);
    if (text === null) return;
    setTargetKeyframes(resolveTargetKeyframes(text));
  };
  const selectedUiMeshMethod: 'poisson' | 'tsdf_marching_cubes' =
    meshParams.method === 'tsdf_marching_cubes' ? 'tsdf_marching_cubes' : 'poisson';
  const activePose = reconstruction?.metadata.poses.find(
    (pose) => pose.frame_index === activeFrameIndex,
  );
  const activeGeometryLabel = formatActiveGeometryLabel(
    geometryMode,
    mesh !== null,
    fusion !== null,
  );

  const renderCameraTrackingControls = () => (
    <div className="inspector-controls-stack">
      <ModelSelect
        label="Reconstruction Backend"
        models={VIDEO_MODELS}
        value={backend}
        unavailable={modelAvailability?.unavailable}
        disabled={isScenePipelineBusy || isTracking}
        onChange={(m) => setVideoBackend(m)}
      />

      <div className="inspector-control-row">
        <span className="inspector-control-header">
          <label htmlFor={targetKeyframesInputId}>Target Keyframes</label>
          <input
            id={targetKeyframesInputId}
            type="number"
            className="inspector-number-input mono"
            aria-label="Target Keyframes"
            min={minSelectableKeyframes}
            max={maxSelectableKeyframes}
            step={1}
            value={activeKeyframeDraftText}
            disabled={isKeyframeControlDisabled}
            onChange={(e) => {
              const raw = e.target.value;
              setKeyframeDraft({ videoId: video.id, text: raw });
              const parsed = Number.parseInt(raw, 10);
              if (
                Number.isFinite(parsed) &&
                parsed >= minSelectableKeyframes &&
                parsed <= maxSelectableKeyframes
              ) {
                setTargetKeyframes(parsed);
              }
            }}
            onBlur={() => commitKeyframeDraft()}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                commitKeyframeDraft(e.currentTarget.value);
                e.currentTarget.blur();
              }
            }}
          />
        </span>
        <input
          type="range"
          className="inspector-range"
          aria-label="Target Keyframes slider"
          min={minSelectableKeyframes}
          max={maxSelectableKeyframes}
          step={1}
          value={clampedTargetKeyframes}
          disabled={isKeyframeControlDisabled}
          onChange={(e) => {
            setKeyframeDraft(null);
            const next = Number.parseInt(e.target.value, 10);
            if (Number.isFinite(next)) {
              setTargetKeyframes(next);
            }
          }}
        />
        <span className="inspector-empty-note">{formatBackendSummary(backend)}</span>
      </div>

      <label className="inspector-control-row">
        <span className="inspector-control-header">
          <span>Between-Frame Tracking</span>
          <span className="mono">{poseMode === 'slerp' ? 'SLERP' : 'PnP + SLERP'}</span>
        </span>
        <select
          className="inspector-select"
          value={poseMode}
          disabled={isScenePipelineBusy || isTracking}
          onChange={(e) => setVideoPoseMode(e.target.value as PoseMode)}
        >
          <option value="pnp_refined">Optical-Flow PnP + SLERP (Recommended)</option>
          <option value="slerp">Fast SLERP Interpolation Only</option>
        </select>
      </label>

      <button
        type="button"
        className="sidebar-action-button"
        disabled={isScenePipelineBusy || isTracking || keyframePreviewStatus === 'loading'}
        onClick={() => void previewVideoKeyframes(resolveTargetKeyframes())}
      >
        <Sparkles size={13} strokeWidth={1.75} />
        <span>
          {keyframePreviewStatus === 'loading' ? 'Analyzing Keyframes...' : 'Select Keyframes'}
        </span>
      </button>

      {keyframePreviewError && (
        <p className="inspector-error-note" role="alert">
          {keyframePreviewError}
        </p>
      )}

      {keyframePreview && (
        <div className="inspector-result">
          <p className="inspector-empty-note">
            Picked {keyframePreview.selected.length} keyframes
            {keyframePreview.is_static_scene ? ' (static scene)' : ''}.
          </p>
          <div className="video-kf-chip-list">
            {keyframePreview.selected.map((kf) => (
              <button
                key={kf.frame_index}
                type="button"
                className={`video-kf-chip mono ${
                  kf.frame_index === activeFrameIndex ? 'is-active' : ''
                }`}
                title={`Frame ${kf.frame_index + 1} (${kf.reason})`}
                onClick={() => {
                  setVideoPlaying(false);
                  setVideoFrameIndex(kf.frame_index);
                }}
              >
                #{kf.frame_index + 1}
              </button>
            ))}
          </div>
        </div>
      )}

      {isRunning ? (
        <button
          type="button"
          className="sidebar-action-button toolbar-button-busy"
          onClick={cancelVideoReconstruction}
        >
          <X size={13} strokeWidth={1.75} />
          <span>Stop Waiting</span>
        </button>
      ) : (
        <button
          type="button"
          className="sidebar-action-button"
          disabled={Boolean(backendUnavailableReason) || isScenePipelineBusy || isTracking}
          onClick={() => void reconstructVideo(resolveTargetKeyframes(), poseMode, backend)}
        >
          <Film size={13} strokeWidth={1.75} />
          <span>
            {reconstruction
              ? `Re-run ${formatBackendTitle(backend)} Reconstruction`
              : `Run ${formatBackendTitle(backend)} Reconstruction`}
          </span>
        </button>
      )}

      {isRunning && (
        <p className="inspector-empty-note" role="status">
          Stage: {job?.stage ?? 'starting'} ({Math.round((job?.progress ?? 0) * 100)}%)
        </p>
      )}
    </div>
  );

  const renderFastFramePanel = () => (
    <div className="studio-substep-panel">
      <div className="studio-substep-badge">Single Still Frame Alignment</div>
      <p className="inspector-empty-note">
        Predicts depth on frame #{activeFrameIndex + 1} and aligns scale + shift with RANSAC against
        reconstructed 3D points so still-frame paint tracks smoothly across the clip.
      </p>

      <ModelSelect
        label="Depth Model"
        models={GEOMETRY_MODELS}
        value={geometryModel}
        unavailable={modelAvailability?.unavailable}
        disabled={isScenePipelineBusy}
        onChange={setGeometryModel}
      />

      <label className="inspector-checkbox-row">
        <input
          type="checkbox"
          checked={refineGeometryNormals}
          disabled={isScenePipelineBusy}
          onChange={(e) => setRefineGeometryNormals(e.target.checked)}
        />
        Refine depth with normals
      </label>

      {refineGeometryNormals && (
        <ModelSelect
          label="Normal Model"
          models={NORMAL_MODELS}
          value={normalModel}
          unavailable={modelAvailability?.unavailable}
          disabled={isScenePipelineBusy}
          onChange={setNormalModel}
        />
      )}

      <label className="inspector-checkbox-row">
        <input
          type="checkbox"
          checked={smoothGeometry}
          disabled={isScenePipelineBusy}
          onChange={(e) => setSmoothGeometry(e.target.checked)}
        />
        Smooth depth &amp; normals
      </label>

      {smoothGeometry && (
        <label className="inspector-control-row">
          <span className="inspector-control-header">
            <span>Smoothing Passes</span>
            <span className="mono">{smoothingPasses}</span>
          </span>
          <input
            type="range"
            className="inspector-range"
            min={1}
            max={10}
            step={1}
            value={smoothingPasses}
            disabled={isScenePipelineBusy}
            onChange={(e) => setSmoothingPasses(parseInt(e.target.value, 10))}
          />
        </label>
      )}

      {isAligning ? (
        <button
          type="button"
          className="sidebar-action-button toolbar-button-busy"
          onClick={cancelGeometry}
        >
          <X size={13} strokeWidth={1.75} />
          <span>Stop Waiting</span>
        </button>
      ) : (
        <button
          type="button"
          className="sidebar-action-button"
          disabled={isScenePipelineBusy}
          onClick={() => void runAlignedFrameGeometry()}
          title="Run monocular depth on the active frame and RANSAC-align scale and shift to the scene"
        >
          <Box size={13} strokeWidth={1.75} />
          <span>{`Align Frame #${activeFrameIndex + 1} Depth`}</span>
        </button>
      )}

      {isAligning && (
        <p className="inspector-empty-note" role="status">
          Aligning frame #{activeFrameIndex + 1} depth on backend...
        </p>
      )}

      {state.geometry.error && (
        <p className="inspector-error-note" role="alert">
          {state.geometry.error}
        </p>
      )}

      {activeFrameAlignment && (
        <dl className="metadata-grid">
          <dt>Scale / Shift</dt>
          <dd className="mono">
            {activeFrameAlignment.scale.toFixed(3)}x / {activeFrameAlignment.shift >= 0 ? '+' : ''}
            {activeFrameAlignment.shift.toFixed(3)}
          </dd>
          <dt>RANSAC Inliers</dt>
          <dd className="mono">
            {Math.round(activeFrameAlignment.inlierRatio * 100)}% (rel{' '}
            {(activeFrameAlignment.medianAbsRelError * 100).toFixed(1)}%)
          </dd>
        </dl>
      )}
    </div>
  );

  const renderFullSceneMeshPanel = () => (
    <div className="inspector-controls-stack">
      <div className="studio-substep-panel">
        <div className="studio-substep-badge">2A. Fuse Trusted Keyframes</div>
        <p className="inspector-empty-note">
          Aligns your depth model per keyframe, filters outliers via multi-view reprojection, and
          merges consistent 3D points.
        </p>

        <ModelSelect
          label="Depth Model"
          models={GEOMETRY_MODELS}
          value={fusionParams.geometryModel}
          unavailable={modelAvailability?.unavailable}
          disabled={isScenePipelineBusy}
          onChange={(m) => setFusionParams({ geometryModel: m })}
        />

        <label className="inspector-checkbox-row">
          <input
            type="checkbox"
            checked={fusionParams.keyframesOnly}
            disabled={isScenePipelineBusy}
            onChange={(e) => setFusionParams({ keyframesOnly: e.target.checked })}
          />
          Fuse trusted keyframes only (Recommended)
        </label>

        {!fusionParams.keyframesOnly && (
          <label className="inspector-control-row">
            <span className="inspector-control-header">
              <span>All-Frame Stride</span>
              <span className="mono">{fusionParams.frameStride}</span>
            </span>
            <input
              type="range"
              className="inspector-range"
              min={1}
              max={8}
              step={1}
              value={fusionParams.frameStride}
              disabled={isScenePipelineBusy}
              onChange={(e) => setFusionParams({ frameStride: parseInt(e.target.value, 10) })}
            />
          </label>
        )}

        <details className="studio-details-group">
          <summary>Fusion thresholds &amp; refinement</summary>
          <div className="studio-details-body">
            <label className="inspector-control-row">
              <span className="inspector-control-header">
                <span>Source Views</span>
                <span className="mono">{fusionParams.sourceViews}</span>
              </span>
              <input
                type="range"
                className="inspector-range"
                min={2}
                max={12}
                step={1}
                value={fusionParams.sourceViews}
                disabled={isScenePipelineBusy}
                onChange={(e) => {
                  const sourceViews = parseInt(e.target.value, 10);
                  setFusionParams({
                    sourceViews,
                    minValidViews: Math.min(fusionParams.minValidViews, sourceViews),
                  });
                }}
              />
            </label>

            <label className="inspector-control-row">
              <span className="inspector-control-header">
                <span>Min Valid Views</span>
                <span className="mono">{fusionParams.minValidViews}</span>
              </span>
              <input
                type="range"
                className="inspector-range"
                min={1}
                max={fusionParams.sourceViews}
                step={1}
                value={fusionParams.minValidViews}
                disabled={isScenePipelineBusy}
                onChange={(e) => setFusionParams({ minValidViews: parseInt(e.target.value, 10) })}
              />
            </label>

            <label className="inspector-control-row">
              <span className="inspector-control-header">
                <span>Max Reproj Error</span>
                <span className="mono">{fusionParams.maxReprojErrorPx.toFixed(1)} px</span>
              </span>
              <input
                type="range"
                className="inspector-range"
                min={0.5}
                max={8}
                step={0.25}
                value={fusionParams.maxReprojErrorPx}
                disabled={isScenePipelineBusy}
                onChange={(e) => setFusionParams({ maxReprojErrorPx: parseFloat(e.target.value) })}
              />
            </label>

            <label className="inspector-control-row">
              <span className="inspector-control-header">
                <span>Max 3D Dist (% baseline)</span>
                <span className="mono">{fusionParams.max3dDistPct.toFixed(1)}%</span>
              </span>
              <input
                type="range"
                className="inspector-range"
                min={1}
                max={25}
                step={0.5}
                value={fusionParams.max3dDistPct}
                disabled={isScenePipelineBusy}
                onChange={(e) => setFusionParams({ max3dDistPct: parseFloat(e.target.value) })}
              />
            </label>

            <label className="inspector-checkbox-row">
              <input
                type="checkbox"
                checked={fusionParams.refineNormals}
                disabled={isScenePipelineBusy}
                onChange={(e) => setFusionParams({ refineNormals: e.target.checked })}
              />
              Refine per-frame normals
            </label>

            {fusionParams.refineNormals && (
              <ModelSelect
                label="Normal Model"
                models={NORMAL_MODELS}
                value={fusionParams.normalModel}
                unavailable={modelAvailability?.unavailable}
                disabled={isScenePipelineBusy}
                onChange={(m) => setFusionParams({ normalModel: m })}
              />
            )}

            <label className="inspector-control-row">
              <span className="inspector-control-header">
                <span>Smoothing Passes</span>
                <span className="mono">{fusionParams.smoothIterations}</span>
              </span>
              <input
                type="range"
                className="inspector-range"
                min={0}
                max={10}
                step={1}
                value={fusionParams.smoothIterations}
                disabled={isScenePipelineBusy}
                onChange={(e) =>
                  setFusionParams({ smoothIterations: parseInt(e.target.value, 10) })
                }
              />
            </label>
          </div>
        </details>

        {isFusing ? (
          <button
            type="button"
            className="sidebar-action-button toolbar-button-busy"
            onClick={cancelVideoDepthFusion}
          >
            <X size={13} strokeWidth={1.75} />
            <span>Stop Waiting</span>
          </button>
        ) : (
          <button
            type="button"
            className="sidebar-action-button"
            disabled={isScenePipelineBusy}
            onClick={() => void runVideoDepthFusion()}
          >
            <Layers size={13} strokeWidth={1.75} />
            <span>{fusion ? 'Re-fuse Keyframe Depths' : 'Fuse Keyframe Depths'}</span>
          </button>
        )}

        {isFusing && (
          <p className="inspector-empty-note" role="status">
            Stage: {fusionJob?.stage ?? 'starting'} ({Math.round((fusionJob?.progress ?? 0) * 100)}
            %)
          </p>
        )}

        {fusionError && (
          <p className="inspector-error-note" role="alert">
            {fusionError}
          </p>
        )}

        {fusion && (
          <dl className="metadata-grid">
            <dt>Fused Cloud</dt>
            <dd className="mono">{fusion.pointCount.toLocaleString()} pts</dd>
            <dt>Mean Baseline</dt>
            <dd className="mono">{fusion.meanCameraDistance.toFixed(4)} u</dd>
            <dt>Max 3D Gap</dt>
            <dd className="mono">{fusion.max3dDistance.toFixed(4)} u</dd>
          </dl>
        )}
      </div>

      <div className="studio-substep-panel">
        <div className="studio-substep-badge">2B. Build Global 3D Mesh</div>
        <p className="inspector-empty-note">
          Builds a continuous surface projected directly onto paused still frames for clean normals
          and 3D playback occlusion.
        </p>

        <label className="inspector-control-row">
          <span className="inspector-control-header">
            <span>Meshing Method</span>
          </span>
          <select
            className="inspector-select"
            value={selectedUiMeshMethod}
            disabled={isScenePipelineBusy}
            onChange={(e) => setMeshParams({ method: e.target.value as MeshMethod })}
          >
            <option value="poisson">Screened Poisson (Recommended)</option>
            <option value="tsdf_marching_cubes">TSDF Volume Fusion</option>
          </select>
        </label>

        <details className="studio-details-group">
          <summary>Mesh solver settings</summary>
          <div className="studio-details-body">
            <label className="inspector-control-row">
              <span className="inspector-control-header">
                <span>Engine</span>
                <span className="mono">{open3dAvailable ? 'Open3D ready' : 'Native'}</span>
              </span>
              <select
                className="inspector-select"
                value={meshParams.engine}
                disabled={isScenePipelineBusy}
                onChange={(e) => setMeshParams({ engine: e.target.value as MeshEngine })}
              >
                <option value="auto">Auto</option>
                <option value="native">Native (NumPy / SciPy)</option>
                <option value="open3d" disabled={!open3dAvailable}>
                  {open3dAvailable ? 'Open3D' : 'Open3D (not installed)'}
                </option>
              </select>
            </label>

            <label className="inspector-control-row">
              <span className="inspector-control-header">
                <span>Grid Resolution</span>
                <span className="mono">{meshParams.targetGridDim}</span>
              </span>
              <input
                type="range"
                className="inspector-range"
                min={48}
                max={256}
                step={16}
                value={meshParams.targetGridDim}
                disabled={isScenePipelineBusy}
                onChange={(e) => setMeshParams({ targetGridDim: parseInt(e.target.value, 10) })}
              />
            </label>

            {selectedUiMeshMethod === 'tsdf_marching_cubes' ? (
              <label className="inspector-control-row">
                <span className="inspector-control-header">
                  <span>SDF Truncation</span>
                  <span className="mono">{meshParams.sdfTruncVoxels.toFixed(1)} vox</span>
                </span>
                <input
                  type="range"
                  className="inspector-range"
                  min={2.0}
                  max={6.0}
                  step={0.5}
                  value={meshParams.sdfTruncVoxels}
                  disabled={isScenePipelineBusy}
                  onChange={(e) => setMeshParams({ sdfTruncVoxels: parseFloat(e.target.value) })}
                />
              </label>
            ) : (
              <>
                <label className="inspector-control-row">
                  <span className="inspector-control-header">
                    <span>Poisson Depth</span>
                    <span className="mono">{meshParams.poissonDepth}</span>
                  </span>
                  <input
                    type="range"
                    className="inspector-range"
                    min={5}
                    max={10}
                    step={1}
                    value={meshParams.poissonDepth}
                    disabled={isScenePipelineBusy}
                    onChange={(e) => setMeshParams({ poissonDepth: parseInt(e.target.value, 10) })}
                  />
                </label>
                <label className="inspector-control-row">
                  <span className="inspector-control-header">
                    <span>Density Trim</span>
                    <span className="mono">
                      {Math.round(meshParams.densityTrimQuantile * 100)}%
                    </span>
                  </span>
                  <input
                    type="range"
                    className="inspector-range"
                    min={0}
                    max={0.3}
                    step={0.02}
                    value={meshParams.densityTrimQuantile}
                    disabled={isScenePipelineBusy}
                    onChange={(e) =>
                      setMeshParams({ densityTrimQuantile: parseFloat(e.target.value) })
                    }
                  />
                </label>
              </>
            )}
          </div>
        </details>

        {isMeshing ? (
          <button
            type="button"
            className="sidebar-action-button toolbar-button-busy"
            onClick={cancelVideoMesh}
          >
            <X size={13} strokeWidth={1.75} />
            <span>Stop Waiting</span>
          </button>
        ) : (
          <button
            type="button"
            className="sidebar-action-button"
            disabled={isScenePipelineBusy}
            onClick={() => void buildVideoMesh()}
          >
            <Box size={13} strokeWidth={1.75} />
            <span>Build 3D Mesh</span>
          </button>
        )}

        {isMeshing && (
          <p className="inspector-empty-note" role="status">
            Building 3D mesh on backend...
          </p>
        )}

        {meshError && (
          <p className="inspector-error-note" role="alert">
            {meshError}
          </p>
        )}

        {mesh && (
          <div className="inspector-result">
            <dl className="metadata-grid">
              <dt>Triangles</dt>
              <dd className="mono">{mesh.faceCount.toLocaleString()}</dd>
              <dt>Vertices</dt>
              <dd className="mono">{mesh.vertexCount.toLocaleString()}</dd>
              <dt>Engine</dt>
              <dd className="mono">{mesh.engineUsed}</dd>
            </dl>
            <div className="inspector-action-row">
              <button
                type="button"
                className="sidebar-action-button"
                onClick={() => setViewMode('mesh')}
              >
                View 3D Mesh
              </button>
              <a
                className="sidebar-action-button"
                href={buildMeshPlyDownloadUrl(mesh.reconstructionId, mesh.meshId)}
                download={`inkray-mesh-${mesh.meshId.slice(0, 8)}.ply`}
              >
                <Download size={13} strokeWidth={1.75} />
                <span>.PLY</span>
              </a>
            </div>
          </div>
        )}
      </div>
    </div>
  );

  return (
    <section className="inspector-section" aria-label="Video scene">
      <div className="inspector-header">
        <h2 className="inspector-title">
          <Film size={13} strokeWidth={1.75} />
          Video Scene
        </h2>
        <span className={`badge ${reconstruction ? 'badge-ready' : ''}`}>
          {isEditingStillFrame
            ? `Editing F${activeFrameIndex + 1}`
            : mesh
              ? 'Mesh Ready'
              : reconstruction
                ? 'Ready'
                : isRunning
                  ? 'Running'
                  : 'Clip Loaded'}
        </span>
      </div>

      <div className="inspector-content">
        <dl className="metadata-grid">
          <dt>Clip</dt>
          <dd className="metadata-filename" title={metadata.filename}>
            {metadata.filename}
          </dd>
          <dt>Display</dt>
          <dd className="mono">{formatDimensions(metadata.width, metadata.height)}</dd>
          <dt>Timeline</dt>
          <dd className="mono">
            {metadata.frame_count} frames @ {metadata.nominal_fps.toFixed(1)} fps
          </dd>
        </dl>

        {!reconstruction ? (
          <div className="studio-step-card">
            <div className="studio-step-header">
              <span className="studio-step-title">
                <span className="studio-step-num">1</span>
                <span>Track Camera &amp; Poses</span>
              </span>
            </div>
            {renderCameraTrackingControls()}
          </div>
        ) : (
          <div className="inspector-controls-stack">
            <div className="studio-step-card">
              <div className="studio-step-header">
                <span className="studio-step-title">
                  <span className="studio-step-num">1</span>
                  <span>{isEditingStillFrame ? 'Still-Frame Editor' : 'Paint & Anchor'}</span>
                </span>
                <span className="mono" style={{ fontSize: 10 }}>
                  F{activeFrameIndex + 1}/{metadata.frame_count}
                </span>
              </div>

              {isEditingStillFrame ? (
                <div className="studio-inline-actions">
                  <button
                    type="button"
                    className="sidebar-action-button"
                    onClick={() => exitVideoStillToPlayback(false)}
                    title="Commit edits for this frame and return to video player"
                  >
                    <Film size={13} strokeWidth={1.75} />
                    <span>Back to Video</span>
                  </button>
                  <button
                    type="button"
                    className="sidebar-action-button is-active"
                    onClick={() => exitVideoStillToPlayback(true)}
                    title="Play full video with world-projected brush and artwork layers"
                  >
                    <Play size={13} strokeWidth={1.75} />
                    <span>Play Composite</span>
                  </button>
                </div>
              ) : (
                <>
                  <button
                    type="button"
                    className="sidebar-action-button is-active"
                    disabled={isScenePipelineBusy}
                    onClick={() => void enterVideoStillFrame(activeFrameIndex)}
                    title="Pause on current frame to use photo Brush, Eraser, Artwork, and Lighting"
                  >
                    <Paintbrush size={13} strokeWidth={1.75} />
                    <span>
                      {isPreparingStillFrame
                        ? 'Loading Paused Frame...'
                        : 'Edit Paused Frame (Brush & Art)'}
                    </span>
                  </button>

                  <button
                    type="button"
                    className={`sidebar-action-button ${isSelectingSurface ? 'is-active' : ''}`}
                    onClick={() => setActiveTool(isSelectingSurface ? 'pointer' : 'select-surface')}
                    aria-pressed={isSelectingSurface}
                    title="Click a visible surface in the video frame to anchor artwork (S)"
                  >
                    <Crosshair size={13} strokeWidth={1.75} />
                    <span>
                      {isSelectingSurface
                        ? 'Selecting Surface (Esc to Cancel)'
                        : 'Select Surface (S)'}
                    </span>
                  </button>
                </>
              )}

              {!isEditingStillFrame && keyframeGeometryStatus === 'loading' && (
                <p className="inspector-empty-note" role="status">
                  Loading keyframe depth maps for surface picking...
                </p>
              )}

              {!isEditingStillFrame && surfaceSelectionError && (
                <p className="inspector-error-note" role="alert">
                  {surfaceSelectionError}
                </p>
              )}

              {!isEditingStillFrame && selectedSurface && (
                <div className="inspector-result">
                  <div className="inspector-control-header">
                    <span className="mono">
                      Surface anchored ({selectedSurface.kind}, F
                      {selectedSurface.referenceFrameIndex + 1})
                    </span>
                    <button
                      type="button"
                      className="surface-icon-button"
                      onClick={clearVideoSurfaceSelection}
                      title="Clear surface selection"
                      aria-label="Clear surface selection"
                    >
                      <X size={12} strokeWidth={1.75} />
                    </button>
                  </div>
                  <p className="inspector-empty-note">
                    Click + on any Artwork below or drag it onto the video to place here.
                  </p>
                </div>
              )}
            </div>

            <div className="studio-step-card">
              <div className="studio-step-header">
                <span className="studio-step-title">
                  <span className="studio-step-num">2</span>
                  <span>Scene Geometry</span>
                </span>
                <span className="badge mono">{activeGeometryLabel}</span>
              </div>

              <div className="studio-mode-grid" role="tablist" aria-label="Geometry workflow mode">
                <button
                  type="button"
                  role="tab"
                  aria-selected={isFastFrameMode}
                  disabled={isScenePipelineBusy}
                  className={`studio-mode-card ${isFastFrameMode ? 'is-active' : ''}`}
                  onClick={() => setVideoGeometryMode('aligned_mono')}
                >
                  <span className="studio-mode-title">Fast Frame Depth</span>
                  <span className="studio-mode-sub">Align paused frame</span>
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={!isFastFrameMode}
                  disabled={isScenePipelineBusy}
                  className={`studio-mode-card ${!isFastFrameMode ? 'is-active' : ''}`}
                  onClick={() =>
                    setVideoGeometryMode(mesh ? 'mesh' : fusion ? 'fused' : 'projected')
                  }
                >
                  <span className="studio-mode-title">Full Scene Mesh</span>
                  <span className="studio-mode-sub">Fuse keyframes + mesh</span>
                </button>
              </div>

              {isFastFrameMode ? renderFastFramePanel() : renderFullSceneMeshPanel()}
            </div>

            <div className="studio-step-card">
              <div className="studio-step-header">
                <span className="studio-step-title">
                  <span className="studio-step-num">3</span>
                  <span>Dynamic Occlusions</span>
                </span>
                <span className={`badge mono ${occlusion ? 'badge-ready' : ''}`}>
                  {occlusionStatus === 'loading'
                    ? 'Running'
                    : occlusion
                      ? `${occlusion.frameIndices.length}F`
                      : 'Optional'}
                </span>
              </div>

              <p className="inspector-empty-note">
                Aligns per-frame monocular depths so moving foreground objects naturally mask placed
                artwork during video playback.
              </p>

              <label className="inspector-control-row">
                <span className="inspector-control-header">
                  <span>Frame Stride</span>
                  <span className="mono">{occlusionStride}x</span>
                </span>
                <select
                  className="inspector-select"
                  value={occlusionStride}
                  disabled={isScenePipelineBusy}
                  onChange={(e) => setOcclusionStride(parseInt(e.target.value, 10))}
                >
                  <option value={1}>Every frame (highest quality)</option>
                  <option value={2}>Every 2nd frame (2x faster)</option>
                  <option value={4}>Every 4th frame (fast preview)</option>
                </select>
              </label>

              {isOccluding ? (
                <button
                  type="button"
                  className="sidebar-action-button toolbar-button-busy"
                  onClick={cancelVideoDynamicOcclusion}
                >
                  <X size={13} strokeWidth={1.75} />
                  <span>Stop Waiting</span>
                </button>
              ) : (
                <button
                  type="button"
                  className="sidebar-action-button"
                  disabled={isScenePipelineBusy}
                  onClick={() =>
                    void runVideoDynamicOcclusion({ frameStride: occlusionStride, maxWidth: 384 })
                  }
                >
                  <Sparkles size={13} strokeWidth={1.75} />
                  <span>
                    {occlusion ? 'Recompute Foreground Mask' : 'Compute Dynamic Occlusions'}
                  </span>
                </button>
              )}

              {occlusionStatus === 'loading' && (
                <p className="inspector-empty-note" role="status">
                  Stage: {occlusionJob?.stage ?? 'starting'} (
                  {Math.round((occlusionJob?.progress ?? 0) * 100)}%)
                </p>
              )}

              {occlusionError && (
                <p className="inspector-error-note" role="alert">
                  {occlusionError}
                </p>
              )}

              {occlusion && (
                <div className="inspector-controls-stack">
                  <label className="inspector-checkbox-row">
                    <input
                      type="checkbox"
                      checked={occlusionEnabled}
                      onChange={(e) => setVideoOcclusionEnabled(e.target.checked)}
                    />
                    Enable dynamic foreground occlusion
                  </label>
                  <dl className="metadata-grid">
                    <dt>Depth Mask</dt>
                    <dd className="mono">
                      {occlusion.width}x{occlusion.height} ({occlusion.frameIndices.length}F)
                    </dd>
                    <dt>Model</dt>
                    <dd className="mono">{occlusion.geometryModel}</dd>
                  </dl>
                </div>
              )}
            </div>

            <details className="inspector-details">
              <summary>Scene info &amp; re-track</summary>
              <div className="inspector-controls-stack">
                <dl className="metadata-grid">
                  <dt>Size</dt>
                  <dd className="mono">{formatFileSize(metadata.file_size_bytes)}</dd>
                  <dt>Points</dt>
                  <dd className="mono">{reconstruction.pointCloud.pointCount.toLocaleString()}</dd>
                  <dt>Keyframes</dt>
                  <dd className="mono">{reconstruction.metadata.keyframe_indices.length}</dd>
                  {(reconstruction.metadata.submap_count ?? 1) > 1 && (
                    <>
                      <dt>Submaps</dt>
                      <dd className="mono">
                        {reconstruction.metadata.submap_count}
                        {reconstruction.metadata.ba_applied ? ' (SL4/Sim3 + BA)' : ' (SL4/Sim3)'}
                      </dd>
                    </>
                  )}
                  <dt>Backend</dt>
                  <dd className="mono">{reconstruction.metadata.backend}</dd>
                  <dt>Pose Mode</dt>
                  <dd className="mono">{reconstruction.metadata.pose_mode ?? poseMode}</dd>
                  <dt>Still Edits</dt>
                  <dd className="mono">
                    {editedFrameCount} frames ({compiledWorldLayers.length} layers)
                  </dd>
                  {activePose && (
                    <>
                      <dt>Frame Pose</dt>
                      <dd className="mono">
                        {activePose.provenance} ({Math.round(activePose.confidence * 100)}%)
                      </dd>
                    </>
                  )}
                </dl>
                <div className="inspector-action-row">
                  <button
                    type="button"
                    className="sidebar-action-button"
                    onClick={() => setViewMode('pointcloud')}
                  >
                    3D Scene
                  </button>
                  <button
                    type="button"
                    className="sidebar-action-button"
                    onClick={() => setViewMode('depth')}
                  >
                    Keyframe Depth
                  </button>
                </div>
                {renderCameraTrackingControls()}
              </div>
            </details>
          </div>
        )}

        {reconstructionError && (
          <p className="inspector-error-note" role="alert">
            {reconstructionError}
          </p>
        )}
      </div>
    </section>
  );
}
