import { ChevronLeft, ChevronRight, Paintbrush, Pause, Play, Sparkles } from 'lucide-react';
import { useEditor } from '../hooks/useEditor';

function formatTimestamp(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '00:00.00';
  const mins = Math.floor(sec / 60);
  const rem = sec - mins * 60;
  return `${String(mins).padStart(2, '0')}:${rem.toFixed(2).padStart(5, '0')}`;
}

export function VideoTimelineBar() {
  const {
    state,
    isPreparingStillFrame,
    setVideoFrameIndex,
    setVideoPlaying,
    enterVideoStillFrame,
    exitVideoStillToPlayback,
  } = useEditor();
  const {
    data: video,
    activeFrameIndex,
    isPlaying,
    isEditingStillFrame,
    keyframePreview,
    reconstruction,
    reconstructionStatus,
    fusionStatus,
    meshStatus,
    occlusionStatus,
    frameEditSessions,
  } = state.video;
  if (!video) return null;

  const isVideoBusy =
    reconstructionStatus === 'loading' ||
    fusionStatus === 'loading' ||
    meshStatus === 'loading' ||
    occlusionStatus === 'loading' ||
    state.geometry.status === 'loading' ||
    isPreparingStillFrame;

  const { frames, frame_count: frameCount, duration_sec: durationSec } = video.metadata;
  const maxIndex = Math.max(0, frameCount - 1);
  const currentInfo = frames[activeFrameIndex];
  const currentTime = currentInfo?.timestamp_sec ?? 0;

  const keyframeSet = new Set<number>(
    reconstruction
      ? reconstruction.metadata.keyframe_indices
      : (keyframePreview?.selected.map((k) => k.frame_index) ?? []),
  );
  const keyframeList = [...keyframeSet].sort((a, b) => a - b);
  const placementFrames = Array.from(
    new Set([
      ...state.video.placements.map((p) => p.anchor.referenceFrameIndex),
      ...Object.keys(frameEditSessions)
        .map((k) => Number.parseInt(k, 10))
        .filter((n) => Number.isFinite(n)),
    ]),
  ).sort((a, b) => a - b);
  const isCurrentKeyframe = keyframeSet.has(activeFrameIndex);
  const activePose = reconstruction?.metadata.poses.find((p) => p.frame_index === activeFrameIndex);

  return (
    <div className="video-timeline-bar" aria-label="Video frame timeline">
      <div className="video-timeline-controls">
        <button
          type="button"
          className="toolbar-icon-button"
          onClick={() => {
            setVideoPlaying(false);
            setVideoFrameIndex(Math.max(0, activeFrameIndex - 1));
          }}
          disabled={activeFrameIndex <= 0}
          title="Previous frame"
          aria-label="Previous frame"
        >
          <ChevronLeft size={14} strokeWidth={1.8} />
        </button>

        <button
          type="button"
          className="toolbar-icon-button"
          onClick={() => setVideoPlaying(!isPlaying)}
          disabled={frameCount <= 1}
          title={isPlaying ? 'Pause video' : 'Play video'}
          aria-label={isPlaying ? 'Pause video' : 'Play video'}
        >
          {isPlaying ? <Pause size={13} strokeWidth={1.8} /> : <Play size={13} strokeWidth={1.8} />}
        </button>

        <button
          type="button"
          className="toolbar-icon-button"
          onClick={() => {
            setVideoPlaying(false);
            setVideoFrameIndex(Math.min(maxIndex, activeFrameIndex + 1));
          }}
          disabled={activeFrameIndex >= maxIndex}
          title="Next frame"
          aria-label="Next frame"
        >
          <ChevronRight size={14} strokeWidth={1.8} />
        </button>

        <span className="video-time-readout mono">
          F{activeFrameIndex + 1}/{frameCount} ({formatTimestamp(currentTime)} /{' '}
          {formatTimestamp(durationSec)})
        </span>

        {isCurrentKeyframe && (
          <span className="badge badge-ready" title="Selected reconstruction keyframe">
            <Sparkles size={10} />
            <span>KF</span>
          </span>
        )}

        {activePose && (
          <span className="badge" title={`Pose provenance: ${activePose.provenance}`}>
            {activePose.provenance}
          </span>
        )}

        {isEditingStillFrame ? (
          <button
            type="button"
            className="toolbar-button is-active"
            onClick={() => exitVideoStillToPlayback(false)}
            title="Commit paused frame edits and return to video player"
          >
            <span>Back to Video</span>
          </button>
        ) : (
          <button
            type="button"
            className="toolbar-button"
            disabled={isVideoBusy}
            onClick={() => void enterVideoStillFrame(activeFrameIndex)}
            title="Open paused frame with full photo Brush, Artwork, and Lighting tools"
          >
            <Paintbrush size={12} strokeWidth={1.75} />
            <span>{isPreparingStillFrame ? 'Loading Frame...' : 'Edit Frame'}</span>
          </button>
        )}
      </div>

      <div className="video-scrubber-track-wrap">
        <input
          type="range"
          className="video-scrubber-input"
          min={0}
          max={maxIndex}
          step={1}
          value={activeFrameIndex}
          aria-label="Frame scrubber"
          onChange={(e) => {
            setVideoPlaying(false);
            setVideoFrameIndex(parseInt(e.target.value, 10));
          }}
        />
        {maxIndex > 0 && (keyframeList.length > 0 || placementFrames.length > 0) && (
          <div className="video-keyframe-markers" aria-hidden="true">
            {keyframeList.map((kfIdx) => {
              const pct = (kfIdx / maxIndex) * 100;
              return (
                <button
                  key={`kf-${kfIdx}`}
                  type="button"
                  className={`video-keyframe-dot ${kfIdx === activeFrameIndex ? 'is-active' : ''}`}
                  style={{ left: `${pct}%` }}
                  tabIndex={-1}
                  title={`Jump to keyframe ${kfIdx + 1}`}
                  onClick={() => {
                    setVideoPlaying(false);
                    setVideoFrameIndex(kfIdx);
                  }}
                />
              );
            })}
            {placementFrames.map((pfIdx) => {
              const pct = (pfIdx / maxIndex) * 100;
              return (
                <button
                  key={`pl-${pfIdx}`}
                  type="button"
                  className="video-placement-dot"
                  style={{ left: `${pct}%` }}
                  tabIndex={-1}
                  title={`Jump to artwork anchor frame ${pfIdx + 1}`}
                  onClick={() => {
                    setVideoPlaying(false);
                    setVideoFrameIndex(pfIdx);
                  }}
                />
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
