import { loadImageFromFile } from '../editor/imageLoader';
import type { LoadedImage } from '../types/editor';
import type {
  KeyframePreviewResult,
  LoadedVideo,
  PoseMode,
  ReconstructionJob,
  VideoMetadata,
} from '../types/video';
import { API_BASE, parseErrorMessage } from './backend';

export function buildVideoStreamUrl(videoId: string): string {
  return `${API_BASE}/api/videos/${encodeURIComponent(videoId)}/stream`;
}

export function buildVideoFrameUrl(videoId: string, frameIndex: number, maxWidth?: number): string {
  const query = maxWidth ? `?max_width=${Math.round(maxWidth)}` : '';
  return `${API_BASE}/api/videos/${encodeURIComponent(videoId)}/frames/${frameIndex}${query}`;
}

export async function importVideoFile(file: File, signal?: AbortSignal): Promise<LoadedVideo> {
  const formData = new FormData();
  formData.append('file', file);

  const response = await fetch(`${API_BASE}/api/videos/import`, {
    method: 'POST',
    body: formData,
    signal,
  });
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  const metadata = (await response.json()) as VideoMetadata;
  return {
    id: metadata.video_id,
    sourceFile: file,
    streamUrl: buildVideoStreamUrl(metadata.video_id),
    metadata,
  };
}

export async function fetchKeyframePreview(
  videoId: string,
  options: { targetCount?: number; minCount?: number; maxCount?: number } = {},
  signal?: AbortSignal,
): Promise<KeyframePreviewResult> {
  const response = await fetch(
    `${API_BASE}/api/videos/${encodeURIComponent(videoId)}/keyframes/preview`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        target_count: options.targetCount ?? 8,
        min_count: options.minCount ?? 2,
        max_count: options.maxCount ?? Math.max(16, options.targetCount ?? 8),
      }),
      signal,
    },
  );
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as KeyframePreviewResult;
}

export async function startVideoReconstruction(
  videoId: string,
  options: {
    backend?: string;
    targetKeyframes?: number;
    keyframeIndices?: number[];
    refinePoses?: boolean;
    poseMode?: PoseMode;
  } = {},
  signal?: AbortSignal,
): Promise<ReconstructionJob> {
  const poseMode: PoseMode =
    options.poseMode ?? (options.refinePoses === false ? 'slerp' : 'pnp_refined');
  const response = await fetch(
    `${API_BASE}/api/videos/${encodeURIComponent(videoId)}/reconstruct`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        backend: options.backend ?? 'vggt',
        target_keyframes: options.targetKeyframes ?? 8,
        keyframe_indices: options.keyframeIndices ?? null,
        refine_poses: poseMode !== 'slerp',
        pose_mode: poseMode,
      }),
      signal,
    },
  );
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  return (await response.json()) as ReconstructionJob;
}

export async function fetchVideoFrameAsLoadedImage(
  video: LoadedVideo,
  frameIndex: number,
  signal?: AbortSignal,
): Promise<LoadedImage> {
  const maxWidth = Math.min(1920, Math.max(32, video.metadata.width));
  const url = buildVideoFrameUrl(video.id, frameIndex, maxWidth);
  const response = await fetch(url, { signal });
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  const blob = await response.blob();
  const baseName = video.metadata.filename.replace(/\.[^/.]+$/, '').trim() || 'frame';
  const frameFile = new File([blob], `${baseName}_f${frameIndex + 1}.jpg`, {
    type: blob.type || 'image/jpeg',
  });
  return loadImageFromFile(frameFile, signal);
}
