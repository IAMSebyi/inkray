import { Film, ImagePlus } from 'lucide-react';
import { useEditor } from '../hooks/useEditor';

export function EmptyViewportState() {
  const { openFilePicker, openVideoFilePicker } = useEditor();

  return (
    <div className="empty-viewport-state">
      <div className="empty-state-panel">
        <div className="empty-state-icon" aria-hidden="true">
          <ImagePlus size={22} strokeWidth={1.6} />
        </div>
        <h1 className="empty-state-title">Open a photograph or video to begin</h1>
        <p className="empty-state-description">
          Drag and drop an image or MP4 clip into the viewport, or browse from your computer.
        </p>
        <div className="empty-state-actions">
          <button
            type="button"
            className="toolbar-button toolbar-button-primary"
            onClick={(e) => {
              e.currentTarget.blur();
              openFilePicker();
            }}
          >
            <ImagePlus size={14} strokeWidth={1.75} />
            <span>Import Image</span>
          </button>
          <button
            type="button"
            className="toolbar-button"
            onClick={(e) => {
              e.currentTarget.blur();
              openVideoFilePicker();
            }}
          >
            <Film size={14} strokeWidth={1.75} />
            <span>Import Video</span>
          </button>
          <span className="empty-state-formats">JPEG, PNG, MP4, MOV, WebM</span>
        </div>
      </div>
    </div>
  );
}
