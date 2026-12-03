import {
  Box,
  Download,
  Eye,
  EyeOff,
  Film,
  FolderOpen,
  ImagePlus,
  Maximize2,
  Minus,
  Plus,
  Redo2,
  SunMedium,
  Undo2,
  X,
} from 'lucide-react';
import { useEditor } from '../hooks/useEditor';
import { ArtworkModel } from '../painting/artwork';
import { PaintDocument } from '../painting/paintDocument';
import { APPEARANCE_MODELS, GEOMETRY_MODELS, type ViewMode } from '../types/editor';
import { formatZoomPercent } from '../utils/format';

const VIEW_MODE_OPTIONS: Array<{ mode: ViewMode; label: string; title: string }> = [
  { mode: 'rgb', label: 'RGB', title: 'Original color image' },
  { mode: 'depth', label: 'Depth', title: 'Inferred depth map' },
  { mode: 'depth-difference', label: 'Diff', title: 'Scale-aligned depth difference' },
  { mode: 'normals', label: 'Normals', title: 'Inferred surface normals' },
  { mode: 'mask', label: 'Mask', title: 'Valid geometry mask' },
  { mode: 'pointcloud', label: '3D', title: 'Interactive 3D point cloud' },
  { mode: 'mesh', label: 'Mesh', title: 'Interactive 2.5D triangle mesh' },
  { mode: 'albedo', label: 'Albedo', title: 'Intrinsic surface reflectance' },
  { mode: 'shading', label: 'Shading', title: 'Diffuse shading map (preview-calibrated)' },
  { mode: 'residual', label: 'Residual', title: 'Non-diffuse appearance residual' },
];

function InkrayMark() {
  return (
    <svg
      width="18"
      height="18"
      viewBox="0 0 20 20"
      fill="none"
      aria-hidden="true"
      className="brand-mark"
    >
      <path
        d="M10 2.5L17 6.5V13.5L10 17.5L3 13.5V6.5L10 2.5Z"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      <path
        d="M10 2.5V10M10 10L17 6.5M10 10L3 6.5M10 10V17.5"
        stroke="currentColor"
        strokeWidth="1.25"
        strokeOpacity="0.65"
        strokeLinejoin="round"
      />
      <circle cx="10" cy="10" r="1.75" fill="#4c8dff" />
    </svg>
  );
}

export function TopToolbar() {
  const {
    state,
    isPreparingStillFrame,
    openFilePicker,
    openVideoFilePicker,
    openArtworkEditor,
    returnToPhoto,
    fitToScreen,
    zoomToActualSize,
    zoomIn,
    zoomOut,
    setViewMode,
    geometryModel,
    geometryComparison,
    generateGeometry,
    cancelGeometry,
    appearanceModel,
    generateAppearance,
    cancelAppearance,
    setPaintOverlayOptions,
    undoPaint,
    redoPaint,
    exportPng,
  } = useEditor();

  const hasImage = state.image !== null;
  const hasVideoSession = state.video.data !== null;
  const isVideoPlayback = hasVideoSession && !hasImage;
  const hasVideoRecon = hasVideoSession && state.video.reconstruction !== null;
  const isArtworkMode = state.workspaceMode === 'artwork';
  const activeArtwork = PaintDocument.getActiveArtwork(state.paint);
  const geometryData = state.geometry.data;
  const hasGeometry = geometryData !== null;
  const isGeneratingGeometry =
    state.geometry.status === 'loading' ||
    (state.video.isEditingStillFrame && isPreparingStillFrame);
  const isVideoPipelineBusy =
    state.video.isEditingStillFrame &&
    (state.video.reconstructionStatus === 'loading' ||
      state.video.fusionStatus === 'loading' ||
      state.video.meshStatus === 'loading' ||
      state.video.occlusionStatus === 'loading');
  const appearanceData = state.appearance.data;
  const hasAppearance = appearanceData !== null;
  const isGeneratingAppearance = state.appearance.status === 'loading';
  const isPointCloudMode =
    !isArtworkMode &&
    (state.viewMode === 'pointcloud' || state.viewMode === 'mesh') &&
    (geometryData !== null || hasVideoRecon || state.video.mesh !== null);
  const hasOverlays =
    state.paint.surfaces.length > 0 ||
    state.paint.imageStrokes.length > 0 ||
    state.paint.artworkPlacements.length > 0 ||
    state.video.placements.length > 0 ||
    state.video.selectedSurface !== null;
  const isCleanPreview = state.paint.cleanPreview;
  const zoomDisabled = isArtworkMode || !hasImage || isPointCloudMode;
  const canUndo = isArtworkMode
    ? ArtworkModel.canUndo(activeArtwork)
    : isVideoPlayback
      ? state.video.undoStack.length > 0
      : PaintDocument.canUndo(state.paint);
  const canRedo = isArtworkMode
    ? ArtworkModel.canRedo(activeArtwork)
    : isVideoPlayback
      ? state.video.redoStack.length > 0
      : PaintDocument.canRedo(state.paint);
  const canExport = hasImage && !state.isExporting;
  const zoomLabel = isArtworkMode
    ? 'Art'
    : !hasImage
      ? '—'
      : isPointCloudMode
        ? '3D'
        : formatZoomPercent(state.transform.zoom);

  const blurAfterAction = (event: React.MouseEvent<HTMLButtonElement>, action: () => void) => {
    event.currentTarget.blur();
    action();
  };

  return (
    <header className="top-toolbar" aria-label="Editor toolbar">
      <div className="toolbar-group toolbar-brand-group">
        <div className="brand-identity">
          <InkrayMark />
          <span className="brand-name">Inkray</span>
          <span className="brand-tagline">Paint beyond pixels</span>
        </div>

        <div className="toolbar-divider" aria-hidden="true" />

        <button
          type="button"
          className="toolbar-button toolbar-button-primary"
          onClick={(e) => blurAfterAction(e, openFilePicker)}
          title={hasImage ? 'Replace current image (O)' : 'Import JPEG or PNG image (O)'}
          disabled={state.isLoading}
        >
          <FolderOpen size={14} strokeWidth={1.75} />
          <span>{hasImage ? 'Replace Image' : 'Import Image'}</span>
        </button>

        <button
          type="button"
          className="toolbar-button"
          onClick={(e) => blurAfterAction(e, openVideoFilePicker)}
          title={hasVideoSession ? 'Replace loaded video clip' : 'Import MP4 / MOV / WebM video'}
          disabled={state.isLoading}
        >
          <Film size={14} strokeWidth={1.75} />
          <span>{hasVideoSession ? 'Replace Video' : 'Import Video'}</span>
        </button>

        {isGeneratingGeometry ? (
          <button
            type="button"
            className="toolbar-button toolbar-button-busy"
            onClick={(e) => blurAfterAction(e, cancelGeometry)}
            title="Stop waiting for geometry; backend inference continues"
          >
            <X size={14} strokeWidth={1.75} />
            <span>Stop Waiting</span>
          </button>
        ) : (
          <button
            type="button"
            className={`toolbar-button ${hasGeometry ? 'is-completed' : ''}`}
            onClick={(e) =>
              blurAfterAction(e, () => {
                void generateGeometry();
              })
            }
            disabled={!hasImage || state.isLoading || isVideoPipelineBusy}
            title={`Infer 3D geometry with ${GEOMETRY_MODELS[geometryModel]}`}
          >
            <Box size={14} strokeWidth={1.75} />
            <span>
              {state.geometry.status === 'error' ? 'Retry Geometry' : 'Generate Geometry'}
            </span>
          </button>
        )}

        {isGeneratingAppearance ? (
          <button
            type="button"
            className="toolbar-button toolbar-button-busy"
            onClick={(e) => blurAfterAction(e, cancelAppearance)}
            title="Stop waiting for appearance; backend inference continues"
          >
            <X size={14} strokeWidth={1.75} />
            <span>Stop Waiting</span>
          </button>
        ) : (
          <button
            type="button"
            className={`toolbar-button ${hasAppearance ? 'is-completed' : ''}`}
            onClick={(e) =>
              blurAfterAction(e, () => {
                void generateAppearance();
              })
            }
            disabled={!hasImage || state.isLoading || isVideoPipelineBusy}
            title={`Estimate appearance with ${APPEARANCE_MODELS[appearanceModel]}`}
          >
            <SunMedium size={14} strokeWidth={1.75} />
            <span>
              {state.appearance.status === 'error' ? 'Retry Appearance' : 'Generate Appearance'}
            </span>
          </button>
        )}

        <div className="toolbar-divider" aria-hidden="true" />

        <div className="segmented-control" role="group" aria-label="Paint history">
          <button
            type="button"
            className="toolbar-icon-button"
            onClick={(e) => blurAfterAction(e, undoPaint)}
            disabled={!canUndo}
            aria-label="Undo paint stroke"
            title="Undo paint stroke (Ctrl/Cmd+Z)"
          >
            <Undo2 size={14} strokeWidth={1.75} />
          </button>

          <button
            type="button"
            className="toolbar-icon-button"
            onClick={(e) => blurAfterAction(e, redoPaint)}
            disabled={!canRedo}
            aria-label="Redo paint stroke"
            title="Redo paint stroke (Ctrl/Cmd+Shift+Z)"
          >
            <Redo2 size={14} strokeWidth={1.75} />
          </button>
        </div>

        <button
          type="button"
          className={`toolbar-button ${isArtworkMode ? 'is-active' : ''}`}
          onClick={(e) =>
            blurAfterAction(e, () => {
              if (isArtworkMode) {
                returnToPhoto();
              } else {
                openArtworkEditor();
              }
            })
          }
          aria-pressed={isArtworkMode}
          title={
            isArtworkMode
              ? isVideoPlayback
                ? 'Return to video viewport'
                : hasVideoSession
                  ? 'Return to paused video frame'
                  : 'Return to photograph viewport'
              : 'Open 2D transparent artwork canvas'
          }
        >
          <ImagePlus size={14} strokeWidth={1.75} />
          <span>{isArtworkMode ? (hasVideoSession ? 'Video View' : 'Photo View') : 'Artwork'}</span>
        </button>

        <button
          type="button"
          className={`toolbar-button ${hasOverlays && isCleanPreview ? 'is-active' : ''}`}
          onClick={(e) =>
            blurAfterAction(e, () => setPaintOverlayOptions({ cleanPreview: !isCleanPreview }))
          }
          disabled={isArtworkMode || !hasOverlays}
          aria-pressed={hasOverlays && isCleanPreview}
          aria-label="Toggle clean final preview"
          title="Hide or show overlays and artwork handles to inspect the final image (P)"
        >
          {isCleanPreview ? (
            <Eye size={14} strokeWidth={1.75} />
          ) : (
            <EyeOff size={14} strokeWidth={1.75} />
          )}
          <span>{isCleanPreview ? 'Show Guides' : 'Final View'}</span>
        </button>

        <button
          type="button"
          className="toolbar-button"
          onClick={(e) =>
            blurAfterAction(e, () => {
              void exportPng();
            })
          }
          disabled={!canExport}
          aria-label="Export composited PNG"
          title="Choose export location and save composited PNG"
        >
          <Download size={14} strokeWidth={1.75} />
          <span>{state.isExporting ? 'Exporting...' : 'Export PNG'}</span>
        </button>
      </div>

      <div className="toolbar-group toolbar-viewport-controls">
        <div className="segmented-control view-mode-control" role="group" aria-label="View mode">
          {VIEW_MODE_OPTIONS.map((option) => {
            const { mode } = option;
            const isAppearanceMode = mode === 'albedo' || mode === 'shading' || mode === 'residual';
            const optionDisabled = isArtworkMode
              ? true
              : isVideoPlayback
                ? !(
                    mode === 'rgb' ||
                    ((mode === 'pointcloud' || mode === 'depth') && hasVideoRecon) ||
                    (mode === 'mesh' && state.video.mesh !== null)
                  )
                : !hasImage ||
                  (isAppearanceMode
                    ? !appearanceData?.previews[mode]
                    : mode === 'mesh'
                      ? !hasGeometry && state.video.mesh === null
                      : mode === 'pointcloud'
                        ? !hasGeometry && !hasVideoRecon
                        : mode !== 'rgb' && !hasGeometry) ||
                  (mode === 'normals' && !geometryData?.previews.normals);
            const comparisonUnavailable = mode === 'depth-difference' && !geometryComparison;
            const label = isVideoPlayback && mode === 'rgb' ? 'Video' : option.label;

            return (
              <button
                key={option.mode}
                type="button"
                className={`view-mode-button ${state.viewMode === option.mode ? 'is-active' : ''}`}
                onClick={(e) => blurAfterAction(e, () => setViewMode(option.mode))}
                disabled={optionDisabled || comparisonUnavailable}
                aria-pressed={state.viewMode === option.mode}
                title={option.title}
              >
                {label}
              </button>
            );
          })}
        </div>

        <div className="toolbar-divider" aria-hidden="true" />

        <div className="segmented-control" role="group" aria-label="Zoom controls">
          <button
            type="button"
            className="toolbar-icon-button"
            onClick={(e) => blurAfterAction(e, zoomOut)}
            disabled={zoomDisabled}
            aria-label="Zoom out"
            title="Zoom out (-)"
          >
            <Minus size={14} strokeWidth={1.75} />
          </button>

          <span className="zoom-readout" aria-label="Current zoom level">
            {zoomLabel}
          </span>

          <button
            type="button"
            className="toolbar-icon-button"
            onClick={(e) => blurAfterAction(e, zoomIn)}
            disabled={zoomDisabled}
            aria-label="Zoom in"
            title="Zoom in (+)"
          >
            <Plus size={14} strokeWidth={1.75} />
          </button>
        </div>

        <button
          type="button"
          className={`toolbar-button ${hasImage && !isPointCloudMode && state.zoomMode === 'fit' ? 'is-active' : ''}`}
          onClick={(e) => blurAfterAction(e, fitToScreen)}
          disabled={zoomDisabled}
          aria-label="Fit to screen"
          title="Fit image to viewport (F or 0)"
        >
          <Maximize2 size={13} strokeWidth={1.75} />
          <span>Fit</span>
        </button>

        <button
          type="button"
          className={`toolbar-button ${
            hasImage && !isPointCloudMode && Math.abs(state.transform.zoom - 1) < 0.0005
              ? 'is-active'
              : ''
          }`}
          onClick={(e) => blurAfterAction(e, zoomToActualSize)}
          disabled={zoomDisabled}
          aria-label="100% zoom"
          title="100% actual pixels (1)"
        >
          <span>100%</span>
        </button>
      </div>
    </header>
  );
}
