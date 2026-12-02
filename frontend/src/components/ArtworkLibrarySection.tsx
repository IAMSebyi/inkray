import { FolderOpen, ImagePlus, Pencil, Plus, Trash2 } from 'lucide-react';
import { useEffect, useRef } from 'react';
import { getCheckerboardTileCanvas } from '../editor/canvasRenderer';
import { useEditor } from '../hooks/useEditor';
import { ARTWORK_DRAG_MIME, type Artwork, rasterizeArtworkRgba } from '../painting/artwork';
import { PaintDocument } from '../painting/paintDocument';

function ArtworkMiniThumb({ artwork }: { artwork: Artwork }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      return;
    }
    const size = 28;
    if (canvas.width !== size) canvas.width = size;
    if (canvas.height !== size) canvas.height = size;
    ctx.clearRect(0, 0, size, size);
    const pattern = ctx.createPattern(getCheckerboardTileCanvas(), 'repeat');
    if (pattern) {
      ctx.fillStyle = pattern;
      ctx.fillRect(0, 0, size, size);
    }
    const rgba = rasterizeArtworkRgba(artwork);
    const tmp = document.createElement('canvas');
    tmp.width = artwork.width;
    tmp.height = artwork.height;
    const tmpCtx = tmp.getContext('2d');
    if (tmpCtx) {
      tmpCtx.putImageData(
        new ImageData(new Uint8ClampedArray(rgba), artwork.width, artwork.height),
        0,
        0,
      );
      const scale = Math.min((size - 2) / artwork.width, (size - 2) / artwork.height);
      const w = artwork.width * scale;
      const h = artwork.height * scale;
      ctx.drawImage(tmp, (size - w) * 0.5, (size - h) * 0.5, w, h);
    }
  }, [artwork]);

  return <canvas ref={canvasRef} className="artwork-thumb-canvas" />;
}

export function ArtworkLibrarySection() {
  const {
    state,
    createBlankArtwork,
    openArtworkFilePicker,
    openArtworkEditor,
    placeArtworkAtImagePoint,
    placeArtworkOnVideoSurface,
    removeArtwork,
  } = useEditor();

  const { artworks } = state.paint;
  const activeArtwork = PaintDocument.getActiveArtwork(state.paint);
  const isVideoMode = state.video.data !== null && state.image === null;
  const canPlace = state.image !== null || (isVideoMode && state.video.reconstruction !== null);

  return (
    <section className="inspector-section">
      <div className="inspector-header">
        <h2 className="inspector-title">
          <ImagePlus size={13} strokeWidth={1.75} />
          <span>Artwork</span>
        </h2>
        <span className="inspector-badge mono">{artworks.length}</span>
      </div>

      <div className="inspector-content">
        <div className="inspector-action-row">
          <button
            type="button"
            className="sidebar-action-button"
            onClick={(e) => {
              e.currentTarget.blur();
              createBlankArtwork();
            }}
            title="Open a blank transparent 2D canvas to draw artwork"
          >
            <Plus size={13} strokeWidth={1.75} />
            <span>New Canvas</span>
          </button>
          <button
            type="button"
            className="sidebar-action-button"
            onClick={(e) => {
              e.currentTarget.blur();
              openArtworkFilePicker();
            }}
            title="Import PNG or JPEG artwork preserving alpha"
          >
            <FolderOpen size={13} strokeWidth={1.75} />
            <span>Import Art</span>
          </button>
        </div>

        {artworks.length === 0 ? (
          <p className="inspector-empty-note">
            Create a transparent 2D drawing or import a PNG/JPEG to place onto the scene.
          </p>
        ) : (
          <div className="artwork-asset-list">
            {artworks.map((art) => (
              <div
                key={art.id}
                draggable
                onDragStart={(e) => {
                  e.dataTransfer.setData(ARTWORK_DRAG_MIME, art.id);
                  e.dataTransfer.effectAllowed = 'copy';
                }}
                className={`artwork-asset-item ${art.id === activeArtwork?.id ? 'is-selected' : ''}`}
                title="Drag onto viewport to place automatically"
              >
                <ArtworkMiniThumb artwork={art} />
                <div className="artwork-asset-meta">
                  <span className="artwork-asset-name">{art.name}</span>
                  <span className="mono artwork-asset-dims">
                    {art.width}x{art.height} |{' '}
                    {art.kind === 'drawn' ? `${art.strokes.length} str` : 'PNG/JPG'}
                  </span>
                </div>
                <div className="artwork-asset-actions">
                  <button
                    type="button"
                    className="surface-icon-button"
                    onClick={() => openArtworkEditor(art.id)}
                    title={art.kind === 'drawn' ? 'Edit artwork canvas' : 'Inspect artwork'}
                    aria-label={`Open ${art.name}`}
                  >
                    <Pencil size={12} strokeWidth={1.75} />
                  </button>
                  <button
                    type="button"
                    className="surface-icon-button"
                    disabled={!canPlace}
                    onClick={() => {
                      if (isVideoMode) {
                        void placeArtworkOnVideoSurface(art.id);
                      } else {
                        placeArtworkAtImagePoint(art.id);
                      }
                    }}
                    title={
                      !canPlace
                        ? isVideoMode
                          ? 'Reconstruct video scene first'
                          : 'Import a photo first'
                        : isVideoMode
                          ? state.video.selectedSurface
                            ? 'Place on selected surface'
                            : 'Place on surface at frame center'
                          : 'Place artwork on photo center'
                    }
                    aria-label={`Place ${art.name}`}
                  >
                    <Plus size={12} strokeWidth={1.75} />
                  </button>
                  <button
                    type="button"
                    className="surface-icon-button surface-delete-button"
                    onClick={() => removeArtwork(art.id)}
                    title="Delete artwork"
                    aria-label={`Delete ${art.name}`}
                  >
                    <Trash2 size={12} strokeWidth={1.75} />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
