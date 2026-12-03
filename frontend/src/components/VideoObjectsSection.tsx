import {
  Anchor,
  Crosshair,
  Eye,
  EyeOff,
  GripVertical,
  ImagePlus,
  Layers,
  Pencil,
  RotateCcw,
  Shield,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { useRef, useState } from 'react';
import { computeVideoPlacementQuad } from '../painting/videoPlacement';
import { useEditor } from '../hooks/useEditor';
import { normalizeAngleRad } from '../painting/artworkPlacement';
import type { PointTrackerBackend, VideoArtworkPlacement } from '../types/video';

const VIDEO_OBJECT_DRAG_MIME = 'application/x-inkray-video-placement-index';

export function VideoObjectsSection() {
  const {
    state,
    modelAvailability,
    isPreparingStillFrame,
    openArtworkEditor,
    enterVideoStillFrame,
    removeVideoFrameSession,
    updateVideoPlacement,
    setActiveVideoPlacement,
    toggleVideoPlacementVisibility,
    removeVideoPlacement,
    reorderVideoPlacements,
    trackVideoPlacementSurface,
    clearVideoPlacementTracking,
    setActiveTool,
    setVideoFrameIndex,
    setVideoPlaying,
  } = useEditor();

  const [dragIndex, setDragIndex] = useState<number | null>(null);
  const [dropTargetIndex, setDropTargetIndex] = useState<number | null>(null);
  const [trackerBackend, setTrackerBackend] = useState<PointTrackerBackend>('auto');
  const sliderStartRef = useRef<VideoArtworkPlacement | null>(null);

  const {
    data: video,
    reconstruction,
    reconstructionStatus,
    fusionStatus,
    meshStatus,
    occlusionStatus,
    placements,
    activePlacementId,
    activeFrameIndex,
    isEditingStillFrame,
    keyframeGeometries,
    occlusion,
    frameEditSessions,
    trackingStatus,
    trackingPlacementId,
    trackingError,
  } = state.video;

  if (!video || !reconstruction) {
    return null;
  }

  const isSceneBusy =
    reconstructionStatus === 'loading' ||
    fusionStatus === 'loading' ||
    meshStatus === 'loading' ||
    occlusionStatus === 'loading' ||
    state.geometry.status === 'loading' ||
    isPreparingStillFrame;

  const sessions = Object.values(frameEditSessions).sort((a, b) => a.frameIndex - b.frameIndex);
  const totalCount = placements.length + sessions.length;

  const activePlacement = placements.find((p) => p.id === activePlacementId) ?? null;
  const activePose = reconstruction.metadata.poses.find((p) => p.frame_index === activeFrameIndex);
  const hasOccluders = Object.keys(keyframeGeometries).length > 0;
  const hasAnyOcclusionSource = hasOccluders || occlusion !== null;
  const tapnextAvailable = modelAvailability?.point_trackers?.includes('tapnextpp') ?? false;
  const isTrackingActive =
    activePlacement !== null &&
    trackingStatus === 'loading' &&
    trackingPlacementId === activePlacement.id;
  const activeTrackError =
    activePlacement !== null && trackingPlacementId === activePlacement.id ? trackingError : null;
  const inViewQuad =
    activePlacement && activePose
      ? computeVideoPlacementQuad(
          activePlacement,
          { width: video.metadata.width, height: video.metadata.height },
          activePose,
        )
      : null;

  const isVisibleInViewport =
    inViewQuad !== null &&
    inViewQuad.corners.some(
      (c) => c.x >= 0 && c.x <= video.metadata.width && c.y >= 0 && c.y <= video.metadata.height,
    );

  const updateControl = (next: VideoArtworkPlacement) => {
    if (!sliderStartRef.current && activePlacement) {
      sliderStartRef.current = activePlacement;
    }
    updateVideoPlacement(next, false);
  };

  const finishControlEdit = () => {
    const start = sliderStartRef.current;
    sliderStartRef.current = null;
    if (!start || !activePlacement || start === activePlacement) {
      return;
    }
    // Restore initial snapshot before committing final change so undo restores pre-drag state.
    updateVideoPlacement(start, false);
    updateVideoPlacement(activePlacement, true);
  };

  return (
    <section className="inspector-section" aria-label="Scene objects">
      <div className="inspector-header">
        <h2 className="inspector-title">
          <Layers size={13} strokeWidth={1.75} />
          <span>Scene Objects</span>
        </h2>
        <span className="inspector-badge mono">{totalCount}</span>
      </div>

      {totalCount === 0 ? (
        <p className="inspector-empty-note">
          Use Select Surface (S) to anchor artwork in video mode, or pause and Edit Frame for Brush
          &amp; Artwork.
        </p>
      ) : (
        <div className="inspector-content">
          {placements.length > 1 && (
            <p className="inspector-empty-note">
              Top renders in front. Drag rows to change display order.
            </p>
          )}
          {placements.length > 0 && (
            <div className="surface-priority-list" role="list" aria-label="Placed video artworks">
              {placements.map((pl, index) => {
                const isSelected = pl.id === activePlacement?.id;
                const isDragging = dragIndex === index;
                const isDropTarget =
                  dropTargetIndex === index && dragIndex !== null && dragIndex !== index;
                return (
                  <div
                    key={pl.id}
                    role="listitem"
                    draggable
                    onDragStart={(e) => {
                      e.dataTransfer.setData(VIDEO_OBJECT_DRAG_MIME, String(index));
                      e.dataTransfer.effectAllowed = 'move';
                      setDragIndex(index);
                    }}
                    onDragOver={(e) => {
                      if (
                        dragIndex === null &&
                        !Array.from(e.dataTransfer.types).includes(VIDEO_OBJECT_DRAG_MIME)
                      ) {
                        return;
                      }
                      e.preventDefault();
                      if (dropTargetIndex !== index) setDropTargetIndex(index);
                    }}
                    onDrop={(e) => {
                      e.preventDefault();
                      const raw = e.dataTransfer.getData(VIDEO_OBJECT_DRAG_MIME);
                      const fromIdx = raw ? Number.parseInt(raw, 10) : dragIndex;
                      if (fromIdx !== null && Number.isFinite(fromIdx) && fromIdx !== index) {
                        reorderVideoPlacements(fromIdx, index);
                      }
                      setDragIndex(null);
                      setDropTargetIndex(null);
                    }}
                    onDragEnd={() => {
                      setDragIndex(null);
                      setDropTargetIndex(null);
                    }}
                    onClick={() => setActiveVideoPlacement(pl.id)}
                    className={`surface-priority-item ${isSelected ? 'is-active' : ''} ${isDragging ? 'is-dragging' : ''} ${isDropTarget ? 'is-drop-target' : ''} ${!pl.visible ? 'is-hidden' : ''}`}
                  >
                    <span className="surface-drag-grip" aria-hidden="true">
                      <GripVertical size={12} strokeWidth={1.75} />
                    </span>
                    <span className="scene-object-icon" aria-hidden="true">
                      <ImagePlus size={12} strokeWidth={1.75} />
                    </span>
                    <div className="surface-priority-meta">
                      <div className="surface-priority-title-row">
                        <span className="surface-priority-rank mono">#{index + 1}</span>
                        <span className="surface-priority-label">{pl.label}</span>
                      </div>
                      <span className="surface-priority-sub mono">
                        {pl.anchor.kind === 'curved' ? 'Curved' : 'Planar'} | F
                        {pl.anchor.referenceFrameIndex + 1}
                      </span>
                    </div>
                    <div className="surface-item-actions">
                      <button
                        type="button"
                        className="surface-icon-button"
                        onClick={(e) => {
                          e.stopPropagation();
                          setVideoPlaying(false);
                          setVideoFrameIndex(pl.anchor.referenceFrameIndex);
                        }}
                        title={`Jump to anchor frame ${pl.anchor.referenceFrameIndex + 1}`}
                        aria-label={`Jump to frame ${pl.anchor.referenceFrameIndex + 1}`}
                      >
                        <Crosshair size={12} strokeWidth={1.75} />
                      </button>
                      <button
                        type="button"
                        className="surface-icon-button"
                        onClick={(e) => {
                          e.stopPropagation();
                          toggleVideoPlacementVisibility(pl.id);
                        }}
                        title={pl.visible ? 'Hide artwork' : 'Show artwork'}
                        aria-label={pl.visible ? `Hide ${pl.label}` : `Show ${pl.label}`}
                      >
                        {pl.visible ? (
                          <Eye size={12} strokeWidth={1.75} />
                        ) : (
                          <EyeOff size={12} strokeWidth={1.75} />
                        )}
                      </button>
                      <button
                        type="button"
                        className="surface-icon-button surface-delete-button"
                        onClick={(e) => {
                          e.stopPropagation();
                          removeVideoPlacement(pl.id);
                        }}
                        title="Delete placement"
                        aria-label={`Delete ${pl.label}`}
                      >
                        <Trash2 size={12} strokeWidth={1.75} />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {activePlacement && (
            <div className="placement-inspector">
              <label className="inspector-control-row">
                <span className="inspector-control-header">
                  <span>Scale</span>
                  <span className="mono">{Math.round(activePlacement.scale * 100)}%</span>
                </span>
                <input
                  type="range"
                  className="inspector-range"
                  min={0.1}
                  max={4.0}
                  step={0.05}
                  value={Math.min(4.0, Math.max(0.1, activePlacement.scale))}
                  onPointerUp={finishControlEdit}
                  onPointerCancel={finishControlEdit}
                  onKeyUp={finishControlEdit}
                  onBlur={finishControlEdit}
                  onChange={(e) =>
                    updateControl({
                      ...activePlacement,
                      scale: parseFloat(e.target.value),
                    })
                  }
                />
              </label>

              <label className="inspector-control-row">
                <span className="inspector-control-header">
                  <span>Rotation</span>
                  <span className="mono">
                    {Math.round((activePlacement.rotationRad * 180) / Math.PI)} deg
                  </span>
                </span>
                <input
                  type="range"
                  className="inspector-range"
                  min={-180}
                  max={180}
                  step={1}
                  value={Math.round((activePlacement.rotationRad * 180) / Math.PI)}
                  onPointerUp={finishControlEdit}
                  onPointerCancel={finishControlEdit}
                  onKeyUp={finishControlEdit}
                  onBlur={finishControlEdit}
                  onChange={(e) =>
                    updateControl({
                      ...activePlacement,
                      rotationRad: normalizeAngleRad((parseFloat(e.target.value) * Math.PI) / 180),
                    })
                  }
                />
              </label>

              <label className="inspector-control-row">
                <span className="inspector-control-header">
                  <span>Opacity</span>
                  <span className="mono">{Math.round(activePlacement.opacity * 100)}%</span>
                </span>
                <input
                  type="range"
                  className="inspector-range"
                  min={0.05}
                  max={1.0}
                  step={0.05}
                  value={activePlacement.opacity}
                  onPointerUp={finishControlEdit}
                  onPointerCancel={finishControlEdit}
                  onKeyUp={finishControlEdit}
                  onBlur={finishControlEdit}
                  onChange={(e) =>
                    updateControl({
                      ...activePlacement,
                      opacity: parseFloat(e.target.value),
                    })
                  }
                />
              </label>

              <label className="inspector-checkbox-row">
                <input
                  type="checkbox"
                  checked={activePlacement.anchor.occlusionEnabled}
                  disabled={!hasAnyOcclusionSource}
                  onChange={(e) =>
                    updateVideoPlacement(
                      {
                        ...activePlacement,
                        anchor: {
                          ...activePlacement.anchor,
                          occlusionEnabled: e.target.checked,
                        },
                      },
                      true,
                    )
                  }
                />
                Depth occlusion
              </label>

              {!hasAnyOcclusionSource && (
                <p className="inspector-empty-note" role="status">
                  Compute keyframe or dynamic occlusion depth to mask behind foreground objects.
                </p>
              )}

              <div className="inspector-controls-stack">
                <label className="inspector-control-row">
                  <span className="inspector-control-header">
                    <span>Point Tracker</span>
                    <span className="mono">{tapnextAvailable ? 'TAPNext++' : 'LK Fallback'}</span>
                  </span>
                  <select
                    className="inspector-select"
                    value={trackerBackend}
                    disabled={isTrackingActive || isSceneBusy}
                    onChange={(e) => setTrackerBackend(e.target.value as PointTrackerBackend)}
                  >
                    <option value="auto">
                      {tapnextAvailable ? 'Auto (TAPNext++)' : 'Auto (LK fallback)'}
                    </option>
                    <option value="tapnextpp" disabled={!tapnextAvailable}>
                      {tapnextAvailable ? 'TAPNext++' : 'TAPNext++ (not installed)'}
                    </option>
                    <option value="lk">Lucas-Kanade (Fast)</option>
                  </select>
                </label>

                <div className="inspector-action-row">
                  <button
                    type="button"
                    className="sidebar-action-button"
                    disabled={isTrackingActive || isSceneBusy}
                    onClick={() =>
                      void trackVideoPlacementSurface(
                        activePlacement.id,
                        'static_stabilize',
                        trackerBackend,
                      )
                    }
                    title="Refine local per-frame pose around artwork to eliminate 1-3px drift"
                  >
                    <Shield size={12} strokeWidth={1.75} />
                    <span>{isTrackingActive ? 'Tracking...' : 'Stabilize'}</span>
                  </button>
                  <button
                    type="button"
                    className="sidebar-action-button"
                    disabled={isTrackingActive || isSceneBusy}
                    onClick={() =>
                      void trackVideoPlacementSurface(
                        activePlacement.id,
                        'dynamic_object',
                        trackerBackend,
                      )
                    }
                    title="Follow a moving rigid object using 3D SE(3) / PnP alignment"
                  >
                    <Sparkles size={12} strokeWidth={1.75} />
                    <span>{isTrackingActive ? 'Tracking...' : 'Track Object'}</span>
                  </button>
                </div>

                {activePlacement.tracking && (
                  <div className="inspector-action-row">
                    <span className="inspector-empty-note" style={{ flex: 1 }}>
                      {activePlacement.tracking.mode === 'dynamic_object'
                        ? 'Moving Object'
                        : 'Stabilized'}{' '}
                      ({activePlacement.tracking.trackerUsed},{' '}
                      {Math.round(activePlacement.tracking.meanInliers)} inliers)
                    </span>
                    <button
                      type="button"
                      className="surface-icon-button"
                      disabled={isTrackingActive || isSceneBusy}
                      onClick={() => clearVideoPlacementTracking(activePlacement.id)}
                      title="Reset surface motion tracking"
                      aria-label="Reset surface motion tracking"
                    >
                      <RotateCcw size={12} strokeWidth={1.75} />
                    </button>
                  </div>
                )}

                {activeTrackError && (
                  <p className="inspector-error-note" role="alert">
                    {activeTrackError}
                  </p>
                )}
              </div>

              {activePose?.provenance === 'invalid' && (
                <p className="inspector-empty-note" role="status">
                  Frame {activeFrameIndex + 1} has an invalid pose; artwork hidden on this frame.
                </p>
              )}

              {activePose && activePose.provenance !== 'invalid' && !isVisibleInViewport && (
                <p className="inspector-empty-note" role="status">
                  Artwork sits outside the camera view at frame {activeFrameIndex + 1}.
                </p>
              )}

              <div className="inspector-action-row">
                <button
                  type="button"
                  className="sidebar-action-button"
                  onClick={() => openArtworkEditor(activePlacement.artworkId)}
                  title="Edit or inspect source artwork"
                >
                  <Pencil size={12} strokeWidth={1.75} />
                  <span>Edit Art</span>
                </button>
                <button
                  type="button"
                  className="sidebar-action-button"
                  onClick={() => setActiveTool('select-surface')}
                  title="Pick a new surface anchor on the video"
                >
                  <Anchor size={12} strokeWidth={1.75} />
                  <span>Re-anchor</span>
                </button>
              </div>
            </div>
          )}

          {sessions.length > 0 && (
            <div className="surface-priority-list" role="list" aria-label="Edited video frames">
              {sessions.map((session) => {
                const isActiveSession =
                  isEditingStillFrame && session.frameIndex === activeFrameIndex;
                const strokeCount =
                  session.paint.strokes.length + session.paint.imageStrokes.length;
                const artCount = session.paint.artworkPlacements.length;
                const detailParts: string[] = [];
                if (strokeCount > 0) {
                  detailParts.push(`${strokeCount} stroke${strokeCount === 1 ? '' : 's'}`);
                }
                if (artCount > 0) {
                  detailParts.push(`${artCount} art`);
                }
                const summary =
                  detailParts.length > 0 ? detailParts.join(', ') : 'Geometry prepared';
                return (
                  <div
                    key={session.frameIndex}
                    role="listitem"
                    className={`surface-priority-item ${isActiveSession ? 'is-active' : ''}`}
                  >
                    <span className="scene-object-icon" aria-hidden="true">
                      <Layers size={12} strokeWidth={1.75} />
                    </span>
                    <div className="surface-priority-meta">
                      <div className="surface-priority-title-row">
                        <span className="surface-priority-rank mono">
                          F{session.frameIndex + 1}
                        </span>
                        <span className="surface-priority-label">
                          {isActiveSession ? 'Editing Now' : summary}
                        </span>
                      </div>
                      <span className="surface-priority-sub mono">{summary}</span>
                    </div>
                    <div className="surface-priority-actions">
                      <button
                        type="button"
                        className="surface-icon-button"
                        disabled={isSceneBusy}
                        onClick={() => void enterVideoStillFrame(session.frameIndex)}
                        title={`Edit frame ${session.frameIndex + 1}`}
                        aria-label={`Edit frame ${session.frameIndex + 1}`}
                      >
                        <Pencil size={12} strokeWidth={1.75} />
                      </button>
                      <button
                        type="button"
                        className="surface-icon-button danger"
                        onClick={() => removeVideoFrameSession(session.frameIndex)}
                        title={`Remove frame ${session.frameIndex + 1} edits`}
                        aria-label={`Remove frame ${session.frameIndex + 1} edits`}
                      >
                        <Trash2 size={12} strokeWidth={1.75} />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
