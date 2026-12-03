import {
  useCallback,
  useEffect,
  useMemo,
  useReducer,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import { fetchAppearanceForImage } from '../api/appearanceClient';
import { getModelAvailability, type ModelAvailability } from '../api/backend';
import { fetchGeometryForImage, selectSurfaceForGeometry } from '../api/geometryClient';
import {
  buildReconstructionMesh,
  fetchAlignedFrameGeometry,
  fetchDepthFusionData,
  fetchDynamicOcclusionData,
  fetchKeyframeDepthPreview,
  fetchKeyframeGeometryMaps,
  fetchProjectedFrameGeometry,
  fetchReconstructionData,
  fetchReconstructionJob,
  startDepthFusionJob,
  startDynamicOcclusionJob,
  trackVideoSurface,
} from '../api/reconstructionClient';
import {
  fetchKeyframePreview,
  fetchVideoFrameAsLoadedImage,
  importVideoFile,
  startVideoReconstruction,
} from '../api/videoClient';
import { createDepthDifferenceCanvas } from '../editor/geometryVisualizations';
import { ImageLoadError, loadImageFromFile } from '../editor/imageLoader';
import type { AutoAnchorMode } from '../geometry/autoSurfaceAnchor';
import { findNearestKeyframeIndex } from '../geometry/cameraConventions';
import { compareDepth } from '../geometry/depthComparison';
import {
  buildVideoFrameGeometryView,
  pickVideoSurfaceAnchor,
} from '../geometry/videoSurfacePicking';
import { ArtworkModel } from '../painting/artwork';
import { createVideoArtworkPlacement, reanchorVideoPlacement } from '../painting/videoPlacement';
import {
  type ArtworkPlacement,
  createAutomaticArtworkPlacement,
  estimatePlacementImageCenter,
  reanchorArtworkPlacement,
} from '../painting/artworkPlacement';
import { BrushEngine, type BrushStroke } from '../painting/brushEngine';
import { ImageSpaceBrushEngine, type ImageSpaceStroke } from '../painting/imageSpacePaint';
import { PaintDocument, type BrushUiConfig } from '../painting/paintDocument';
import type { PlanarDecalSurface } from '../painting/planarDecal';
import type { PlanarPaintRenderer } from '../painting/planarPaintRenderer';
import { compileFrameSessionToWorldLayers } from '../painting/videoWorldSync';
import type {
  AppearanceModel,
  EditorTool,
  GeometryData,
  GeometryModel,
  LoadedImage,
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
  DepthAlignmentInfo,
  DepthFusionParams,
  LoadedVideo,
  MeshBuildParams,
  PointTrackerBackend,
  PoseMode,
  SurfaceTrackMode,
  VideoArtworkPlacement,
  VideoGeometryMode,
  VideoKeyframeGeometry,
  VideoSurfaceAnchor,
  VideoFrameEditSession,
  WorldBakedLayer,
} from '../types/video';
import { validateVideoFile } from '../utils/fileValidation';
import { createCursorStore, type CursorStore } from './cursorStore';
import { EditorContext, type EditorContextValue } from './editorContextValue';
import { editorReducer, hasGeometryDependentEdits, initialEditorState } from './editorReducer';

interface SaveFileWritable {
  write: (data: Blob) => Promise<void>;
  close: () => Promise<void>;
}

interface SaveFileHandle {
  createWritable: () => Promise<SaveFileWritable>;
}

interface SaveFilePickerWindow extends Window {
  showSaveFilePicker?: (options?: {
    suggestedName?: string;
    types?: Array<{ description?: string; accept: Record<string, string[]> }>;
  }) => Promise<SaveFileHandle>;
}

function buildExportFilename(sourceName: string): string {
  const stem = sourceName.replace(/\.[^/.]+$/, '').trim() || 'image';
  return `${stem}-inkray.png`;
}

function isSignalAborted(signal: AbortSignal): boolean {
  return signal.aborted;
}

function readCurrentImageId(ref: React.RefObject<LoadedImage | null>): string | null {
  return ref.current?.id ?? null;
}

function readCurrentVideoId(
  ref: React.RefObject<{ video: { data: LoadedVideo | null } }>,
): string | null {
  return ref.current.video.data?.id ?? null;
}

export function EditorProvider({ children }: { children: ReactNode }) {
  const [state, dispatch] = useReducer(editorReducer, initialEditorState);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const videoFileInputRef = useRef<HTMLInputElement | null>(null);
  const artworkFileInputRef = useRef<HTMLInputElement | null>(null);
  const importedArtImagesRef = useRef<Set<LoadedImage>>(new Set());
  const cursorStoreRef = useRef<CursorStore | null>(null);
  if (cursorStoreRef.current === null) {
    cursorStoreRef.current = createCursorStore();
  }
  const cursorStore = cursorStoreRef.current;

  const brushEngineRef = useRef<BrushEngine>(new BrushEngine());
  const imageBrushEngineRef = useRef<ImageSpaceBrushEngine>(new ImageSpaceBrushEngine());
  const paintRendererRef = useRef<PlanarPaintRenderer | null>(null);

  const cancelActiveStrokes = useCallback(() => {
    brushEngineRef.current.cancelStroke();
    imageBrushEngineRef.current.cancelStroke();
  }, []);

  const activeAbortRef = useRef<AbortController | null>(null);
  const geometryAbortRef = useRef<AbortController | null>(null);
  const appearanceAbortRef = useRef<AbortController | null>(null);
  const surfaceSelectAbortRef = useRef<AbortController | null>(null);
  const videoAbortRef = useRef<AbortController | null>(null);
  const videoKeyframesAbortRef = useRef<AbortController | null>(null);
  const videoPreviewTargetRef = useRef<{ videoId: string; targetCount: number } | null>(null);
  const videoReconAbortRef = useRef<AbortController | null>(null);
  const videoDepthAbortRef = useRef<AbortController | null>(null);
  const videoKfGeomAbortRef = useRef<AbortController | null>(null);
  const videoStillEnterAbortRef = useRef<AbortController | null>(null);
  const videoAlignedMonoAbortRef = useRef<AbortController | null>(null);
  const videoModeProjectAbortRef = useRef<AbortController | null>(null);
  const videoFusionAbortRef = useRef<AbortController | null>(null);
  const videoMeshAbortRef = useRef<AbortController | null>(null);
  const videoTrackSurfaceAbortRef = useRef<AbortController | null>(null);
  const videoOcclusionAbortRef = useRef<AbortController | null>(null);
  const videoScrubTimerRef = useRef<number | null>(null);
  const videoFrameImageCacheRef = useRef<Map<string, LoadedImage>>(new Map());
  const videoKfGeomInFlightRef = useRef<{
    reconId: string;
    controller: AbortController;
    promise: Promise<Record<number, VideoKeyframeGeometry> | null>;
  } | null>(null);
  const [isPreparingStillFrame, setIsPreparingStillFrame] = useState(false);
  const geometryInFlightRef = useRef(false);
  const appearanceInFlightRef = useRef(false);
  const videoReconInFlightRef = useRef(false);
  const videoFusionInFlightRef = useRef(false);
  const videoMeshInFlightRef = useRef(false);
  const videoOcclusionInFlightRef = useRef(false);
  const videoAlignedMonoInFlightRef = useRef(false);
  const videoStillPreparingRef = useRef(false);
  const videoTrackSurfaceInFlightRef = useRef(false);
  const hasConflictingVideoSceneTask = useCallback(
    () =>
      videoReconInFlightRef.current ||
      videoFusionInFlightRef.current ||
      videoMeshInFlightRef.current ||
      videoOcclusionInFlightRef.current ||
      videoAlignedMonoInFlightRef.current ||
      videoStillPreparingRef.current ||
      geometryInFlightRef.current,
    [],
  );
  const activeImageRef = useRef<LoadedImage | null>(null);
  const compiledSessionCacheRef = useRef<
    Map<
      number,
      { session: VideoFrameEditSession; artworkRevKey: string; layers: WorldBakedLayer[] }
    >
  >(new Map());
  const stateRef = useRef(state);
  stateRef.current = state;

  const abortAllMediaTasks = useCallback((options?: { keepImportAbort?: boolean }) => {
    if (!options?.keepImportAbort) {
      activeAbortRef.current?.abort();
      activeAbortRef.current = null;
      videoAbortRef.current?.abort();
      videoAbortRef.current = null;
    }
    geometryAbortRef.current?.abort();
    geometryAbortRef.current = null;
    geometryInFlightRef.current = false;
    appearanceAbortRef.current?.abort();
    appearanceAbortRef.current = null;
    appearanceInFlightRef.current = false;
    surfaceSelectAbortRef.current?.abort();
    surfaceSelectAbortRef.current = null;
    videoKeyframesAbortRef.current?.abort();
    videoKeyframesAbortRef.current = null;
    videoReconAbortRef.current?.abort();
    videoReconAbortRef.current = null;
    videoReconInFlightRef.current = false;
    videoDepthAbortRef.current?.abort();
    videoDepthAbortRef.current = null;
    videoKfGeomAbortRef.current?.abort();
    videoKfGeomAbortRef.current = null;
    videoKfGeomInFlightRef.current?.controller.abort();
    videoKfGeomInFlightRef.current = null;
    videoStillEnterAbortRef.current?.abort();
    videoStillEnterAbortRef.current = null;
    videoStillPreparingRef.current = false;
    setIsPreparingStillFrame(false);
    videoAlignedMonoAbortRef.current?.abort();
    videoAlignedMonoAbortRef.current = null;
    videoAlignedMonoInFlightRef.current = false;
    videoModeProjectAbortRef.current?.abort();
    videoModeProjectAbortRef.current = null;
    videoFusionAbortRef.current?.abort();
    videoFusionAbortRef.current = null;
    videoFusionInFlightRef.current = false;
    videoMeshAbortRef.current?.abort();
    videoMeshAbortRef.current = null;
    videoMeshInFlightRef.current = false;
    videoTrackSurfaceAbortRef.current?.abort();
    videoTrackSurfaceAbortRef.current = null;
    videoTrackSurfaceInFlightRef.current = false;
    videoOcclusionAbortRef.current?.abort();
    videoOcclusionAbortRef.current = null;
    videoOcclusionInFlightRef.current = false;
    if (videoScrubTimerRef.current !== null) {
      window.clearTimeout(videoScrubTimerRef.current);
      videoScrubTimerRef.current = null;
    }
  }, []);

  const disposeVideoFrameCache = useCallback(() => {
    const cache = videoFrameImageCacheRef.current;
    for (const img of cache.values()) {
      img.dispose();
    }
    cache.clear();
  }, []);

  useEffect(() => {
    activeImageRef.current = state.image;
  }, [state.image]);

  useEffect(() => {
    const importedImages = importedArtImagesRef.current;
    const frameCache = videoFrameImageCacheRef.current;
    const compiledCache = compiledSessionCacheRef.current;
    return () => {
      abortAllMediaTasks();
      compiledCache.clear();
      const cachedSet = new Set(frameCache.values());
      const active = activeImageRef.current;
      for (const img of frameCache.values()) {
        img.dispose();
      }
      frameCache.clear();
      if (active && !cachedSet.has(active)) {
        active.dispose();
      }
      for (const artImg of importedImages) {
        artImg.dispose();
      }
      importedImages.clear();
    };
  }, [abortAllMediaTasks]);

  useEffect(() => {
    const retainedImages = new Set<LoadedImage>();
    for (const snapshot of [state.paint, ...state.paint.undoStack, ...state.paint.redoStack]) {
      for (const artwork of snapshot.artworks) {
        if (artwork.kind === 'imported') retainedImages.add(artwork.image);
      }
    }
    for (const image of importedArtImagesRef.current) {
      if (!retainedImages.has(image)) {
        image.dispose();
        importedArtImagesRef.current.delete(image);
      }
    }
  }, [state.paint]);

  const openFilePicker = useCallback(() => {
    fileInputRef.current?.click();
  }, []);

  const openVideoFilePicker = useCallback(() => {
    videoFileInputRef.current?.click();
  }, []);

  const openArtworkFilePicker = useCallback(() => {
    artworkFileInputRef.current?.click();
  }, []);

  const previewVideoKeyframes = useCallback(async (targetCount = 8) => {
    const activeVideo = stateRef.current.video.data;
    if (!activeVideo) return;
    videoKeyframesAbortRef.current?.abort();
    const controller = new AbortController();
    videoKeyframesAbortRef.current = controller;
    dispatch({ type: 'VIDEO_KEYFRAME_PREVIEW_START', videoId: activeVideo.id });
    try {
      const preview = await fetchKeyframePreview(
        activeVideo.id,
        { targetCount },
        controller.signal,
      );
      if (controller.signal.aborted) return;
      videoPreviewTargetRef.current = { videoId: activeVideo.id, targetCount };
      dispatch({
        type: 'VIDEO_KEYFRAME_PREVIEW_SUCCESS',
        videoId: activeVideo.id,
        preview,
      });
    } catch (error) {
      if (controller.signal.aborted) return;
      const message = error instanceof Error ? error.message : 'Failed to preview video keyframes.';
      dispatch({ type: 'VIDEO_KEYFRAME_PREVIEW_ERROR', videoId: activeVideo.id, message });
    }
  }, []);

  const importFile = useCallback(
    async (file: File) => {
      activeAbortRef.current?.abort();
      videoAbortRef.current?.abort();
      abortAllMediaTasks({ keepImportAbort: true });
      cancelActiveStrokes();
      const abortController = new AbortController();
      activeAbortRef.current = abortController;

      dispatch({ type: 'IMPORT_START' });

      try {
        const nextImage = await loadImageFromFile(file, abortController.signal);
        if (abortController.signal.aborted) {
          nextImage.dispose();
          return;
        }

        const cachedVideoImgs = new Set(videoFrameImageCacheRef.current.values());
        disposeVideoFrameCache();
        compiledSessionCacheRef.current.clear();
        const previousImage = activeImageRef.current;
        activeImageRef.current = nextImage;
        cancelActiveStrokes();
        dispatch({ type: 'IMPORT_SUCCESS', image: nextImage });
        cursorStore.setSample(null);

        if (previousImage && previousImage !== nextImage && !cachedVideoImgs.has(previousImage)) {
          previousImage.dispose();
        }
      } catch (error) {
        if (
          isSignalAborted(abortController.signal) ||
          (error instanceof DOMException && error.name === 'AbortError')
        ) {
          return;
        }
        const message =
          error instanceof ImageLoadError
            ? error.message
            : error instanceof Error
              ? error.message
              : 'An unexpected error occurred while loading the image.';
        dispatch({ type: 'IMPORT_ERROR', message });
      } finally {
        if (activeAbortRef.current === abortController) {
          activeAbortRef.current = null;
        }
      }
    },
    [abortAllMediaTasks, cursorStore, cancelActiveStrokes, disposeVideoFrameCache],
  );

  const importVideo = useCallback(
    async (file: File) => {
      const validation = validateVideoFile(file);
      if (!validation.valid) {
        dispatch({ type: 'VIDEO_IMPORT_ERROR', message: validation.error });
        return;
      }

      activeAbortRef.current?.abort();
      videoAbortRef.current?.abort();
      abortAllMediaTasks({ keepImportAbort: true });

      const abortController = new AbortController();
      videoAbortRef.current = abortController;
      cancelActiveStrokes();
      dispatch({ type: 'VIDEO_IMPORT_START' });

      try {
        const video = await importVideoFile(file, abortController.signal);
        if (abortController.signal.aborted) {
          return;
        }
        const cachedVideoImgs = new Set(videoFrameImageCacheRef.current.values());
        disposeVideoFrameCache();
        compiledSessionCacheRef.current.clear();
        const previousImage = activeImageRef.current;
        activeImageRef.current = null;
        dispatch({ type: 'VIDEO_IMPORT_SUCCESS', video });
        cursorStore.setSample(null);
        if (previousImage && !cachedVideoImgs.has(previousImage)) {
          previousImage.dispose();
        }
        void previewVideoKeyframes(8);
      } catch (error) {
        if (
          isSignalAborted(abortController.signal) ||
          (error instanceof DOMException && error.name === 'AbortError')
        ) {
          return;
        }
        const message =
          error instanceof Error ? error.message : 'Failed to import video from backend.';
        dispatch({ type: 'VIDEO_IMPORT_ERROR', message });
      } finally {
        if (videoAbortRef.current === abortController) {
          videoAbortRef.current = null;
        }
      }
    },
    [
      abortAllMediaTasks,
      cancelActiveStrokes,
      cursorStore,
      disposeVideoFrameCache,
      previewVideoKeyframes,
    ],
  );

  const [geometryChoice, setGeometryModel] = useState<GeometryModel>();
  const [refineGeometryNormals, setRefineGeometryNormals] = useState(false);
  const [normalChoice, setNormalModel] = useState<NormalModel>();
  const [smoothGeometry, setSmoothGeometry] = useState(false);
  const [smoothingPasses, setSmoothingPasses] = useState(3);
  const [appearanceModel, setAppearanceModel] = useState<AppearanceModel>('marigold-iid');
  const [modelAvailability, setModelAvailability] = useState<ModelAvailability | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    void getModelAvailability(controller.signal)
      .then((models) => {
        if (!controller.signal.aborted && models) {
          setModelAvailability(models);
          const cur = stateRef.current.video.backend;
          if (models.unavailable[cur]) {
            const alt = (['vipe', 'colmap', 'vggt', 'vggt-nc'] as const).find(
              (b) => models.video_backends?.includes(b) && !models.unavailable[b],
            );
            if (alt) {
              dispatch({ type: 'VIDEO_SET_BACKEND', backend: alt });
            }
          }
        }
      })
      .catch(() => {});
    return () => controller.abort();
  }, []);
  const requestedGeometry =
    geometryChoice && !modelAvailability?.unavailable[geometryChoice]
      ? geometryChoice
      : modelAvailability?.default_geometry;
  const geometryModel = requestedGeometry ?? 'moge-3';
  const defaultNormal = modelAvailability?.default_normal ?? 'marigold-normals';
  const normalModel =
    normalChoice && !modelAvailability?.unavailable[normalChoice] ? normalChoice : defaultNormal;

  const loadCachedVideoFrameImage = useCallback(
    async (video: LoadedVideo, frameIndex: number, signal?: AbortSignal): Promise<LoadedImage> => {
      const cacheKey = `${video.id}:${frameIndex}`;
      const cached = videoFrameImageCacheRef.current.get(cacheKey);
      if (cached) {
        return cached;
      }
      const loaded = await fetchVideoFrameAsLoadedImage(video, frameIndex, signal);
      if (signal?.aborted || stateRef.current.video.data?.id !== video.id) {
        loaded.dispose();
        throw new DOMException('Aborted', 'AbortError');
      }
      const raceHit = videoFrameImageCacheRef.current.get(cacheKey);
      if (raceHit) {
        loaded.dispose();
        return raceHit;
      }
      videoFrameImageCacheRef.current.set(cacheKey, loaded);
      return loaded;
    },
    [],
  );

  const enterVideoStillFrame = useCallback(
    async (
      targetFrameIndex?: number,
      options: { activateTool?: EditorTool; preferAlignedMono?: boolean } = {},
    ) => {
      const current = stateRef.current;
      const video = current.video.data;
      if (
        !video ||
        videoReconInFlightRef.current ||
        videoFusionInFlightRef.current ||
        videoMeshInFlightRef.current ||
        videoOcclusionInFlightRef.current
      ) {
        return;
      }

      const total = video.metadata.frame_count;
      const frameIndex = Math.max(
        0,
        Math.min(
          Math.max(0, total - 1),
          Math.round(targetFrameIndex ?? current.video.activeFrameIndex),
        ),
      );

      videoStillEnterAbortRef.current?.abort();
      videoAlignedMonoAbortRef.current?.abort();
      videoAlignedMonoAbortRef.current = null;
      videoAlignedMonoInFlightRef.current = false;
      videoModeProjectAbortRef.current?.abort();
      videoModeProjectAbortRef.current = null;
      const controller = new AbortController();
      videoStillEnterAbortRef.current = controller;
      videoStillPreparingRef.current = true;
      setIsPreparingStillFrame(true);

      cancelActiveStrokes();
      dispatch({ type: 'VIDEO_SNAPSHOT_STILL_SESSION' });

      try {
        const frameImage = await loadCachedVideoFrameImage(video, frameIndex, controller.signal);
        if (isSignalAborted(controller.signal) || readCurrentVideoId(stateRef) !== video.id) {
          return;
        }

        const latest = stateRef.current;
        const recon = latest.video.reconstruction;
        const isResumingCurrent =
          frameIndex === latest.video.activeFrameIndex && latest.video.isEditingStillFrame;
        const existingSession = isResumingCurrent
          ? {
              geometry: latest.geometry.data,
              appearance: latest.appearance.data,
              geometrySource: latest.video.geometryMode,
              alignmentInfo: latest.video.activeFrameAlignment,
              paint: latest.paint,
            }
          : latest.video.frameEditSessions[frameIndex];

        let geometry: GeometryData | null = existingSession?.geometry ?? null;
        let alignment: DepthAlignmentInfo | null = existingSession?.alignmentInfo ?? null;
        let geometryResults: GeometryData[] | undefined;
        let alignErrorMessage: string | null = null;

        const targetMode: VideoGeometryMode =
          options.preferAlignedMono || latest.video.geometryMode === 'aligned_mono'
            ? 'aligned_mono'
            : latest.video.geometryMode === 'fused'
              ? 'fused'
              : latest.video.mesh
                ? 'mesh'
                : latest.video.fusion
                  ? 'fused'
                  : 'projected';

        if (
          geometry &&
          recon &&
          !hasGeometryDependentEdits(existingSession?.paint ?? latest.paint)
        ) {
          const expectedModelId =
            targetMode === 'mesh' && latest.video.mesh
              ? `mesh:${latest.video.mesh.method}:${latest.video.mesh.meshId.slice(0, 8)}`
              : targetMode === 'fused' && latest.video.fusion
                ? `fusion:${latest.video.fusion.fusionId.slice(0, 8)}`
                : null;
          const sourceMismatch =
            existingSession?.geometrySource !== undefined &&
            existingSession.geometrySource !== null &&
            existingSession.geometrySource !== targetMode;
          const modelMismatch =
            expectedModelId !== null && geometry.metadata.model_id !== expectedModelId;
          if (sourceMismatch || modelMismatch) {
            geometry = null;
            alignment = null;
          }
        }

        if (!geometry && recon) {
          const reconId = recon.metadata.reconstruction_id;
          const fusionId = latest.video.fusion?.fusionId ?? null;
          const meshId = targetMode === 'fused' ? null : (latest.video.mesh?.meshId ?? null);
          const wantAligned = targetMode === 'aligned_mono';

          try {
            const projected = await fetchProjectedFrameGeometry(
              reconId,
              frameImage,
              frameIndex,
              { fusionId, meshId },
              controller.signal,
            );
            geometry = projected;
            geometryResults = [projected];
          } catch (projErr) {
            if (projErr instanceof DOMException && projErr.name === 'AbortError') {
              throw projErr;
            }
          }

          if (wantAligned) {
            try {
              const alignedRes = await fetchAlignedFrameGeometry(
                reconId,
                frameImage,
                frameIndex,
                {
                  model: requestedGeometry,
                  refineNormals: refineGeometryNormals,
                  normalModel,
                  smoothIterations: smoothGeometry ? smoothingPasses : 0,
                  fusionId,
                },
                controller.signal,
              );
              geometryResults = geometry ? [geometry, alignedRes.geometry] : [alignedRes.geometry];
              geometry = alignedRes.geometry;
              alignment = alignedRes.alignment;
            } catch (alignErr) {
              if (alignErr instanceof DOMException && alignErr.name === 'AbortError') {
                throw alignErr;
              }
              if (options.preferAlignedMono) {
                alignErrorMessage =
                  alignErr instanceof Error
                    ? alignErr.message
                    : 'Failed to align monocular frame geometry.';
              }
            }
          }
        } else if (geometry) {
          geometryResults = [geometry];
        }

        if (isSignalAborted(controller.signal) || readCurrentVideoId(stateRef) !== video.id) {
          return;
        }

        activeImageRef.current = frameImage;
        dispatch({
          type: 'VIDEO_ENTER_STILL_FRAME',
          frameIndex,
          image: frameImage,
          geometry,
          geometryResults,
          appearance: existingSession?.appearance ?? null,
          alignment,
          activateTool: options.activateTool,
        });
        if (alignErrorMessage !== null) {
          dispatch({ type: 'GEOMETRY_ERROR', imageId: frameImage.id, message: alignErrorMessage });
        } else if (options.preferAlignedMono && alignment !== null) {
          dispatch({ type: 'VIDEO_SET_GEOMETRY_MODE', geometryMode: 'aligned_mono' });
        }
        cursorStore.setSample(null);
      } catch (error) {
        if (error instanceof DOMException && error.name === 'AbortError') {
          return;
        }
        if (stateRef.current.geometry.status === 'loading') {
          dispatch({ type: 'GEOMETRY_CANCEL' });
        }
        const message =
          error instanceof Error ? error.message : 'Failed to decode paused video frame.';
        dispatch({ type: 'IMPORT_ERROR', message });
      } finally {
        if (videoStillEnterAbortRef.current === controller) {
          videoStillEnterAbortRef.current = null;
          videoStillPreparingRef.current = false;
          setIsPreparingStillFrame(false);
        }
      }
    },
    [
      cancelActiveStrokes,
      cursorStore,
      loadCachedVideoFrameImage,
      normalModel,
      refineGeometryNormals,
      requestedGeometry,
      smoothGeometry,
      smoothingPasses,
    ],
  );

  const exitVideoStillToPlayback = useCallback(
    (playAfter = false) => {
      if (videoScrubTimerRef.current !== null) {
        window.clearTimeout(videoScrubTimerRef.current);
        videoScrubTimerRef.current = null;
      }
      videoStillEnterAbortRef.current?.abort();
      videoStillEnterAbortRef.current = null;
      videoStillPreparingRef.current = false;
      setIsPreparingStillFrame(false);
      videoAlignedMonoAbortRef.current?.abort();
      videoAlignedMonoAbortRef.current = null;
      videoAlignedMonoInFlightRef.current = false;
      videoModeProjectAbortRef.current?.abort();
      videoModeProjectAbortRef.current = null;
      cancelActiveStrokes();
      activeImageRef.current = null;
      dispatch({ type: 'VIDEO_EXIT_STILL_TO_PLAYBACK', playAfter });
    },
    [cancelActiveStrokes],
  );

  const removeVideoFrameSession = useCallback(
    (frameIndex: number) => {
      const current = stateRef.current;
      if (current.video.isEditingStillFrame && current.video.activeFrameIndex === frameIndex) {
        cancelActiveStrokes();
      }
      dispatch({ type: 'VIDEO_REMOVE_FRAME_SESSION', frameIndex });
    },
    [cancelActiveStrokes],
  );

  const setVideoFrameIndex = useCallback(
    (frameIndex: number) => {
      dispatch({ type: 'VIDEO_SET_FRAME_INDEX', frameIndex });
      const current = stateRef.current;
      const total = current.video.data?.metadata.frame_count ?? 0;
      if (total <= 0) return;
      const clamped = Math.max(0, Math.min(total - 1, Math.round(frameIndex)));
      if (current.video.isEditingStillFrame && !current.video.isPlaying) {
        if (videoScrubTimerRef.current !== null) {
          window.clearTimeout(videoScrubTimerRef.current);
        }
        videoScrubTimerRef.current = window.setTimeout(() => {
          videoScrubTimerRef.current = null;
          if (stateRef.current.video.isEditingStillFrame && !stateRef.current.video.isPlaying) {
            void enterVideoStillFrame(clamped);
          }
        }, 70);
      }
    },
    [enterVideoStillFrame],
  );

  const setVideoPlaying = useCallback(
    (playing: boolean) => {
      const current = stateRef.current;
      const wasPlaying = current.video.isPlaying;
      if (playing) {
        if (videoScrubTimerRef.current !== null) {
          window.clearTimeout(videoScrubTimerRef.current);
          videoScrubTimerRef.current = null;
        }
        videoStillEnterAbortRef.current?.abort();
        videoStillEnterAbortRef.current = null;
        videoStillPreparingRef.current = false;
        setIsPreparingStillFrame(false);
        videoAlignedMonoAbortRef.current?.abort();
        videoAlignedMonoAbortRef.current = null;
        videoAlignedMonoInFlightRef.current = false;
        videoModeProjectAbortRef.current?.abort();
        videoModeProjectAbortRef.current = null;
        cancelActiveStrokes();
        activeImageRef.current = null;
        dispatch({ type: 'VIDEO_SET_PLAYING', playing: true });
        return;
      }
      dispatch({ type: 'VIDEO_SET_PLAYING', playing: false });
      if (
        wasPlaying &&
        current.video.reconstruction !== null &&
        current.viewMode === 'rgb' &&
        !current.video.isEditingStillFrame
      ) {
        void enterVideoStillFrame(current.video.activeFrameIndex);
      }
    },
    [cancelActiveStrokes, enterVideoStillFrame],
  );

  const setVideoBackend = useCallback((backend: VideoModel) => {
    dispatch({ type: 'VIDEO_SET_BACKEND', backend });
  }, []);

  const setVideoPoseMode = useCallback((poseMode: PoseMode) => {
    dispatch({ type: 'VIDEO_SET_POSE_MODE', poseMode });
  }, []);

  const setVideoGeometryMode = useCallback(
    (geometryMode: VideoGeometryMode) => {
      if (hasConflictingVideoSceneTask()) return;
      videoModeProjectAbortRef.current?.abort();
      videoModeProjectAbortRef.current = null;
      dispatch({ type: 'VIDEO_SET_GEOMETRY_MODE', geometryMode });
      const current = stateRef.current;
      const recon = current.video.reconstruction;
      const frameImg = activeImageRef.current;
      if (
        !current.video.isEditingStillFrame ||
        !recon ||
        !frameImg ||
        geometryMode === 'aligned_mono' ||
        hasGeometryDependentEdits(current.paint) ||
        videoAlignedMonoInFlightRef.current
      ) {
        return;
      }
      const meshId =
        geometryMode === 'mesh' || (geometryMode === 'projected' && current.video.mesh)
          ? (current.video.mesh?.meshId ?? null)
          : null;
      const fusionId =
        geometryMode === 'fused' || (!meshId && current.video.fusion)
          ? (current.video.fusion?.fusionId ?? null)
          : null;
      const reconId = recon.metadata.reconstruction_id;
      const frameIndex = current.video.activeFrameIndex;
      const controller = new AbortController();
      videoModeProjectAbortRef.current = controller;
      void fetchProjectedFrameGeometry(
        reconId,
        frameImg,
        frameIndex,
        { fusionId, meshId },
        controller.signal,
      )
        .then((projected) => {
          if (
            !isSignalAborted(controller.signal) &&
            readCurrentImageId(activeImageRef) === frameImg.id &&
            stateRef.current.video.isEditingStillFrame &&
            stateRef.current.video.reconstruction?.metadata.reconstruction_id === reconId &&
            stateRef.current.video.activeFrameIndex === frameIndex &&
            stateRef.current.video.geometryMode === geometryMode &&
            !videoAlignedMonoInFlightRef.current &&
            !hasGeometryDependentEdits(stateRef.current.paint)
          ) {
            dispatch({ type: 'GEOMETRY_SUCCESS', data: projected });
            dispatch({ type: 'ACTIVATE_GEOMETRY', id: projected.metadata.id });
          }
        })
        .catch(() => {})
        .finally(() => {
          if (videoModeProjectAbortRef.current === controller) {
            videoModeProjectAbortRef.current = null;
          }
        });
    },
    [hasConflictingVideoSceneTask],
  );

  const reconstructVideo = useCallback(
    async (
      targetKeyframes = 8,
      poseModeOrRefinePoses?: PoseMode | boolean,
      backendOverride?: VideoModel,
    ) => {
      const activeVideo = stateRef.current.video.data;
      if (!activeVideo) return;
      if (
        videoReconInFlightRef.current ||
        videoFusionInFlightRef.current ||
        videoMeshInFlightRef.current ||
        videoOcclusionInFlightRef.current ||
        videoAlignedMonoInFlightRef.current ||
        videoStillPreparingRef.current ||
        videoTrackSurfaceInFlightRef.current
      ) {
        return;
      }

      const resolvedBackend = backendOverride ?? stateRef.current.video.backend;
      const resolvedPoseMode: PoseMode =
        typeof poseModeOrRefinePoses === 'string'
          ? poseModeOrRefinePoses
          : typeof poseModeOrRefinePoses === 'boolean'
            ? poseModeOrRefinePoses
              ? 'pnp_refined'
              : 'slerp'
            : stateRef.current.video.poseMode;

      videoKeyframesAbortRef.current?.abort();
      videoKeyframesAbortRef.current = null;
      videoStillEnterAbortRef.current?.abort();
      videoStillEnterAbortRef.current = null;
      videoStillPreparingRef.current = false;
      setIsPreparingStillFrame(false);
      videoModeProjectAbortRef.current?.abort();
      videoModeProjectAbortRef.current = null;
      videoAlignedMonoAbortRef.current?.abort();
      videoAlignedMonoAbortRef.current = null;
      videoFusionAbortRef.current?.abort();
      videoFusionAbortRef.current = null;
      videoMeshAbortRef.current?.abort();
      videoMeshAbortRef.current = null;
      videoOcclusionAbortRef.current?.abort();
      videoOcclusionAbortRef.current = null;
      videoTrackSurfaceAbortRef.current?.abort();
      videoTrackSurfaceAbortRef.current = null;
      videoReconAbortRef.current?.abort();
      const controller = new AbortController();
      videoReconAbortRef.current = controller;
      videoReconInFlightRef.current = true;
      dispatch({ type: 'VIDEO_RECON_START', videoId: activeVideo.id });

      try {
        const selectedIndices = stateRef.current.video.keyframePreview?.selected.map(
          (item) => item.frame_index,
        );
        const previewTarget = videoPreviewTargetRef.current;
        const matchesPreviewTarget =
          previewTarget !== null &&
          previewTarget.videoId === activeVideo.id &&
          previewTarget.targetCount === targetKeyframes;
        let job = await startVideoReconstruction(
          activeVideo.id,
          {
            backend: resolvedBackend,
            targetKeyframes,
            keyframeIndices:
              matchesPreviewTarget && selectedIndices && selectedIndices.length > 0
                ? selectedIndices
                : undefined,
            poseMode: resolvedPoseMode,
          },
          controller.signal,
        );
        dispatch({ type: 'VIDEO_RECON_JOB_UPDATE', videoId: activeVideo.id, job });

        while (job.status === 'queued' || job.status === 'running') {
          await new Promise<void>((resolve, reject) => {
            const timeoutId = window.setTimeout(resolve, 600);
            controller.signal.addEventListener(
              'abort',
              () => {
                window.clearTimeout(timeoutId);
                reject(new DOMException('Aborted', 'AbortError'));
              },
              { once: true },
            );
          });
          job = await fetchReconstructionJob(job.job_id, controller.signal);
          dispatch({ type: 'VIDEO_RECON_JOB_UPDATE', videoId: activeVideo.id, job });
        }

        if (job.status === 'failed' || !job.reconstruction_id) {
          throw new Error(job.error ?? 'Video reconstruction failed.');
        }

        const data = await fetchReconstructionData(job.reconstruction_id, controller.signal);
        dispatch({ type: 'VIDEO_RECON_SUCCESS', videoId: activeVideo.id, data });
      } catch (error) {
        if (error instanceof DOMException && error.name === 'AbortError') {
          return;
        }
        if (controller.signal.aborted) return;
        const message =
          error instanceof Error ? error.message : 'Failed to reconstruct video scene.';
        dispatch({ type: 'VIDEO_RECON_ERROR', videoId: activeVideo.id, message });
      } finally {
        if (videoReconAbortRef.current === controller) {
          videoReconAbortRef.current = null;
          videoReconInFlightRef.current = false;
        }
      }
    },
    [],
  );

  const runAlignedFrameGeometry = useCallback(async () => {
    const current = stateRef.current;
    const video = current.video.data;
    const recon = current.video.reconstruction;
    if (!video || !recon || hasConflictingVideoSceneTask()) return;

    if (!current.video.isEditingStillFrame || !activeImageRef.current) {
      await enterVideoStillFrame(current.video.activeFrameIndex, { preferAlignedMono: true });
      return;
    }

    const targetImage = activeImageRef.current;
    const frameIndex = current.video.activeFrameIndex;
    const fusionId = current.video.fusion?.fusionId ?? null;
    videoModeProjectAbortRef.current?.abort();
    videoModeProjectAbortRef.current = null;
    videoAlignedMonoAbortRef.current?.abort();
    const controller = new AbortController();
    videoAlignedMonoAbortRef.current = controller;
    videoAlignedMonoInFlightRef.current = true;
    cancelActiveStrokes();
    dispatch({ type: 'GEOMETRY_START' });

    try {
      const aligned = await fetchAlignedFrameGeometry(
        recon.metadata.reconstruction_id,
        targetImage,
        frameIndex,
        {
          model: requestedGeometry,
          refineNormals: refineGeometryNormals,
          normalModel,
          smoothIterations: smoothGeometry ? smoothingPasses : 0,
          fusionId,
        },
        controller.signal,
      );
      if (
        isSignalAborted(controller.signal) ||
        readCurrentImageId(activeImageRef) !== targetImage.id
      ) {
        return;
      }
      dispatch({ type: 'GEOMETRY_SUCCESS', data: aligned.geometry });
      dispatch({ type: 'ACTIVATE_GEOMETRY', id: aligned.geometry.metadata.id });
      dispatch({ type: 'VIDEO_FRAME_ALIGNMENT_SET', alignment: aligned.alignment });
      dispatch({ type: 'VIDEO_SET_GEOMETRY_MODE', geometryMode: 'aligned_mono' });
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        return;
      }
      if (readCurrentImageId(activeImageRef) !== targetImage.id) {
        return;
      }
      const message =
        error instanceof Error ? error.message : 'Failed to align monocular frame geometry.';
      dispatch({ type: 'GEOMETRY_ERROR', imageId: targetImage.id, message });
    } finally {
      if (videoAlignedMonoAbortRef.current === controller) {
        videoAlignedMonoAbortRef.current = null;
        videoAlignedMonoInFlightRef.current = false;
      }
    }
  }, [
    cancelActiveStrokes,
    enterVideoStillFrame,
    hasConflictingVideoSceneTask,
    normalModel,
    refineGeometryNormals,
    requestedGeometry,
    smoothGeometry,
    smoothingPasses,
  ]);

  const setFusionParams = useCallback((patch: Partial<DepthFusionParams>) => {
    dispatch({ type: 'VIDEO_SET_FUSION_PARAMS', patch });
  }, []);

  const runVideoDepthFusion = useCallback(async () => {
    const recon = stateRef.current.video.reconstruction;
    if (!recon || hasConflictingVideoSceneTask()) return;
    const reconId = recon.metadata.reconstruction_id;
    const params = stateRef.current.video.fusionParams;

    videoFusionAbortRef.current?.abort();
    const controller = new AbortController();
    videoFusionAbortRef.current = controller;
    videoFusionInFlightRef.current = true;
    dispatch({ type: 'VIDEO_FUSION_START', reconstructionId: reconId });

    try {
      let job = await startDepthFusionJob(reconId, params, controller.signal);
      dispatch({ type: 'VIDEO_FUSION_JOB_UPDATE', reconstructionId: reconId, job });

      while (job.status === 'queued' || job.status === 'running') {
        await new Promise<void>((resolve, reject) => {
          const timeoutId = window.setTimeout(resolve, 600);
          controller.signal.addEventListener(
            'abort',
            () => {
              window.clearTimeout(timeoutId);
              reject(new DOMException('Aborted', 'AbortError'));
            },
            { once: true },
          );
        });
        job = await fetchReconstructionJob(job.job_id, controller.signal);
        dispatch({ type: 'VIDEO_FUSION_JOB_UPDATE', reconstructionId: reconId, job });
      }

      if (job.status === 'failed' || !job.fusion_id) {
        throw new Error(job.error ?? 'Multi-view depth fusion failed.');
      }

      const fusion = await fetchDepthFusionData(reconId, job.fusion_id, controller.signal);
      if (controller.signal.aborted) return;
      videoModeProjectAbortRef.current?.abort();
      videoModeProjectAbortRef.current = null;
      dispatch({ type: 'VIDEO_FUSION_SUCCESS', reconstructionId: reconId, fusion });
      dispatch({ type: 'VIDEO_SET_GEOMETRY_MODE', geometryMode: 'fused' });

      const preProjVideo = stateRef.current.video;
      if (preProjVideo.isEditingStillFrame && activeImageRef.current) {
        const frameImg = activeImageRef.current;
        const targetFrameIndex = preProjVideo.activeFrameIndex;
        const projected = await fetchProjectedFrameGeometry(
          reconId,
          frameImg,
          targetFrameIndex,
          { fusionId: fusion.fusionId },
          controller.signal,
        );
        const postProj = stateRef.current;
        if (
          !isSignalAborted(controller.signal) &&
          postProj.video.isEditingStillFrame &&
          postProj.video.reconstruction?.metadata.reconstruction_id === reconId &&
          postProj.video.activeFrameIndex === targetFrameIndex &&
          readCurrentImageId(activeImageRef) === frameImg.id
        ) {
          dispatch({ type: 'GEOMETRY_SUCCESS', data: projected });
          if (!hasGeometryDependentEdits(postProj.paint)) {
            dispatch({ type: 'ACTIVATE_GEOMETRY', id: projected.metadata.id });
          }
        }
      }
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        return;
      }
      if (controller.signal.aborted) return;
      const message = error instanceof Error ? error.message : 'Depth fusion failed.';
      dispatch({ type: 'VIDEO_FUSION_ERROR', reconstructionId: reconId, message });
    } finally {
      if (videoFusionAbortRef.current === controller) {
        videoFusionAbortRef.current = null;
        videoFusionInFlightRef.current = false;
      }
    }
  }, [hasConflictingVideoSceneTask]);

  const cancelVideoDepthFusion = useCallback(() => {
    videoFusionAbortRef.current?.abort();
    videoFusionAbortRef.current = null;
    videoFusionInFlightRef.current = false;
    dispatch({ type: 'VIDEO_FUSION_CANCEL' });
  }, []);

  const setMeshParams = useCallback((patch: Partial<MeshBuildParams>) => {
    dispatch({ type: 'VIDEO_SET_MESH_PARAMS', patch });
  }, []);

  const buildVideoMesh = useCallback(async () => {
    const recon = stateRef.current.video.reconstruction;
    if (!recon || hasConflictingVideoSceneTask()) return;
    const reconId = recon.metadata.reconstruction_id;
    const fusionId = stateRef.current.video.fusion?.fusionId ?? null;
    const params = stateRef.current.video.meshParams;

    videoMeshAbortRef.current?.abort();
    const controller = new AbortController();
    videoMeshAbortRef.current = controller;
    videoMeshInFlightRef.current = true;
    dispatch({ type: 'VIDEO_MESH_START', reconstructionId: reconId });

    try {
      const mesh = await buildReconstructionMesh(reconId, params, fusionId, controller.signal);
      if (isSignalAborted(controller.signal)) return;
      videoModeProjectAbortRef.current?.abort();
      videoModeProjectAbortRef.current = null;
      dispatch({ type: 'VIDEO_MESH_SUCCESS', reconstructionId: reconId, mesh });
      dispatch({ type: 'VIDEO_SET_GEOMETRY_MODE', geometryMode: 'mesh' });

      const currentState = stateRef.current;
      const frameImg = activeImageRef.current;
      const targetFrameIndex = currentState.video.activeFrameIndex;
      if (currentState.video.isEditingStillFrame && frameImg && currentState.video.data) {
        try {
          const projected = await fetchProjectedFrameGeometry(
            reconId,
            frameImg,
            targetFrameIndex,
            { meshId: mesh.meshId },
            controller.signal,
          );
          if (
            !isSignalAborted(controller.signal) &&
            stateRef.current.video.isEditingStillFrame &&
            stateRef.current.video.reconstruction?.metadata.reconstruction_id === reconId &&
            stateRef.current.video.activeFrameIndex === targetFrameIndex &&
            readCurrentImageId(activeImageRef) === frameImg.id
          ) {
            dispatch({ type: 'GEOMETRY_SUCCESS', data: projected });
            if (!hasGeometryDependentEdits(stateRef.current.paint)) {
              dispatch({ type: 'ACTIVATE_GEOMETRY', id: projected.metadata.id });
            }
          }
        } catch (projErr) {
          if (projErr instanceof DOMException && projErr.name === 'AbortError') {
            return;
          }
        }
      }
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        return;
      }
      if (controller.signal.aborted) return;
      const message = error instanceof Error ? error.message : 'Failed to reconstruct 3D mesh.';
      dispatch({ type: 'VIDEO_MESH_ERROR', reconstructionId: reconId, message });
    } finally {
      if (videoMeshAbortRef.current === controller) {
        videoMeshAbortRef.current = null;
        videoMeshInFlightRef.current = false;
      }
    }
  }, [hasConflictingVideoSceneTask]);

  const cancelVideoMesh = useCallback(() => {
    videoMeshAbortRef.current?.abort();
    videoMeshAbortRef.current = null;
    videoMeshInFlightRef.current = false;
    dispatch({ type: 'VIDEO_MESH_CANCEL' });
  }, []);

  useEffect(() => {
    const video = state.video.data;
    const cache = compiledSessionCacheRef.current;
    if (!video) {
      cache.clear();
      return;
    }
    const sessions = state.video.frameEditSessions;
    const orderedFrames = Object.keys(sessions)
      .map((k) => Number.parseInt(k, 10))
      .filter((n) => Number.isFinite(n))
      .sort((a, b) => a - b);

    if (orderedFrames.length === 0) {
      cache.clear();
      if (stateRef.current.video.compiledWorldLayers.length > 0) {
        dispatch({ type: 'VIDEO_SET_COMPILED_LAYERS', layers: [] });
      }
      return;
    }

    const activeFrames = new Set(orderedFrames);
    for (const cachedFrame of cache.keys()) {
      if (!activeFrames.has(cachedFrame)) {
        cache.delete(cachedFrame);
      }
    }

    const artworkRevMap = new Map(
      state.paint.artworks.map((a) => [a.id, `${a.revision}:${a.width}x${a.height}`]),
    );
    const fallbackSize = { width: video.metadata.width, height: video.metadata.height };
    const layers: WorldBakedLayer[] = [];

    for (const frameIdx of orderedFrames) {
      const rawSession = sessions[frameIdx];
      if (!rawSession) continue;
      const artworkRevKey = rawSession.paint.artworkPlacements
        .map((p) => `${p.artworkId}@${artworkRevMap.get(p.artworkId) ?? 'missing'}`)
        .join('|');
      const hit = cache.get(frameIdx);
      if (hit && hit.session === rawSession && hit.artworkRevKey === artworkRevKey) {
        layers.push(...hit.layers);
        continue;
      }
      const hydrated: VideoFrameEditSession = {
        ...rawSession,
        paint: {
          ...rawSession.paint,
          artworks: [...state.paint.artworks],
        },
      };
      const compiled = compileFrameSessionToWorldLayers(
        hydrated,
        hydrated.imageSize ?? fallbackSize,
      );
      cache.set(frameIdx, { session: rawSession, artworkRevKey, layers: compiled });
      layers.push(...compiled);
    }

    dispatch({ type: 'VIDEO_SET_COMPILED_LAYERS', layers });
  }, [state.video.data, state.video.frameEditSessions, state.paint.artworks]);

  const cancelVideoReconstruction = useCallback(() => {
    videoReconAbortRef.current?.abort();
    videoReconAbortRef.current = null;
    videoReconInFlightRef.current = false;
    dispatch({ type: 'VIDEO_RECON_CANCEL' });
  }, []);

  const loadVideoKeyframeDepth = useCallback(async (frameIndex: number) => {
    const reconstruction = stateRef.current.video.reconstruction;
    if (!reconstruction) return;
    const kfIdx = findNearestKeyframeIndex(frameIndex, reconstruction.metadata.keyframe_indices);
    if (kfIdx === null) return;

    const current = stateRef.current.video.activeKeyframeDepth;
    if (
      current &&
      current.reconstructionId === reconstruction.metadata.reconstruction_id &&
      current.frameIndex === kfIdx
    ) {
      return;
    }

    videoDepthAbortRef.current?.abort();
    const controller = new AbortController();
    videoDepthAbortRef.current = controller;
    const recId = reconstruction.metadata.reconstruction_id;
    dispatch({ type: 'VIDEO_DEPTH_PREVIEW_START', reconstructionId: recId });
    try {
      const preview = await fetchKeyframeDepthPreview(
        recId,
        kfIdx,
        reconstruction.metadata.map_width,
        reconstruction.metadata.map_height,
        controller.signal,
      );
      if (controller.signal.aborted) return;
      dispatch({ type: 'VIDEO_DEPTH_PREVIEW_SUCCESS', reconstructionId: recId, preview });
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') return;
      dispatch({ type: 'VIDEO_DEPTH_PREVIEW_ERROR', reconstructionId: recId });
    }
  }, []);

  useEffect(() => {
    if (
      state.viewMode === 'depth' &&
      state.video.reconstruction &&
      state.video.data &&
      !state.image
    ) {
      void loadVideoKeyframeDepth(state.video.activeFrameIndex);
    }
  }, [
    state.viewMode,
    state.video.reconstruction,
    state.video.data,
    state.video.activeFrameIndex,
    state.image,
    loadVideoKeyframeDepth,
  ]);

  const ensureVideoKeyframeGeometries = useCallback(async () => {
    const recon = stateRef.current.video.reconstruction;
    if (!recon) return null;
    const recMeta = recon.metadata;
    const existing = stateRef.current.video.keyframeGeometries;
    const missing = recMeta.keyframe_indices.filter((kfIdx) => {
      const g = existing[kfIdx];
      return !g || g.reconstructionId !== recMeta.reconstruction_id;
    });
    if (missing.length === 0) {
      return existing;
    }

    const inFlight = videoKfGeomInFlightRef.current;
    if (
      inFlight &&
      inFlight.reconId === recMeta.reconstruction_id &&
      !inFlight.controller.signal.aborted
    ) {
      return inFlight.promise;
    }

    videoKfGeomAbortRef.current?.abort();
    const controller = new AbortController();
    videoKfGeomAbortRef.current = controller;
    dispatch({ type: 'VIDEO_KF_GEOMETRY_START' });

    const promise = Promise.all(
      missing.map((kfIdx) =>
        fetchKeyframeGeometryMaps(
          recMeta.reconstruction_id,
          kfIdx,
          recMeta.map_width,
          recMeta.map_height,
          controller.signal,
        ),
      ),
    )
      .then((loaded) => {
        if (controller.signal.aborted) {
          dispatch({
            type: 'VIDEO_KF_GEOMETRY_CANCEL',
            reconstructionId: recMeta.reconstruction_id,
          });
          return null;
        }
        const merged = { ...stateRef.current.video.keyframeGeometries };
        for (const g of loaded) {
          merged[g.frameIndex] = g;
        }
        dispatch({
          type: 'VIDEO_KF_GEOMETRY_LOADED',
          reconstructionId: recMeta.reconstruction_id,
          geometries: loaded,
        });
        return merged;
      })
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === 'AbortError') {
          dispatch({
            type: 'VIDEO_KF_GEOMETRY_CANCEL',
            reconstructionId: recMeta.reconstruction_id,
          });
          return null;
        }
        if (!controller.signal.aborted) {
          dispatch({
            type: 'VIDEO_KF_GEOMETRY_ERROR',
            reconstructionId: recMeta.reconstruction_id,
          });
        } else {
          dispatch({
            type: 'VIDEO_KF_GEOMETRY_CANCEL',
            reconstructionId: recMeta.reconstruction_id,
          });
        }
        throw error;
      })
      .finally(() => {
        if (videoKfGeomInFlightRef.current?.promise === promise) {
          videoKfGeomInFlightRef.current = null;
        }
        if (videoKfGeomAbortRef.current === controller) {
          videoKfGeomAbortRef.current = null;
        }
      });

    videoKfGeomInFlightRef.current = { reconId: recMeta.reconstruction_id, controller, promise };
    return promise;
  }, []);

  const activeVideoReconId = state.video.reconstruction?.metadata.reconstruction_id ?? null;

  useEffect(() => {
    if (!activeVideoReconId) {
      return;
    }
    void ensureVideoKeyframeGeometries().catch(() => {});
    return () => {
      videoKfGeomAbortRef.current?.abort();
    };
  }, [activeVideoReconId, ensureVideoKeyframeGeometries]);

  const pickVideoSurfaceInternal = useCallback(
    async (imagePoint: Point2D) => {
      const current = stateRef.current;
      const video = current.video.data;
      const recon = current.video.reconstruction;
      if (!video || !recon) {
        return {
          ok: false as const,
          reason: 'Run video reconstruction before selecting a surface.',
        };
      }
      let geoms: Record<number, VideoKeyframeGeometry> | null;
      try {
        geoms = await ensureVideoKeyframeGeometries();
      } catch (error) {
        return {
          ok: false as const,
          reason:
            error instanceof Error
              ? error.message
              : 'Failed to load keyframe depth maps from backend.',
        };
      }
      if (!geoms) {
        return { ok: false as const, reason: 'Reconstruction geometry is unavailable.' };
      }

      const viewOutcome = buildVideoFrameGeometryView({
        reconstruction: recon.metadata,
        frameIndex: stateRef.current.video.activeFrameIndex,
        keyframeGeometries: geoms,
      });
      if (!viewOutcome.ok) {
        return { ok: false as const, reason: viewOutcome.reason };
      }

      return pickVideoSurfaceAnchor({
        reconstructionId: recon.metadata.reconstruction_id,
        frameView: viewOutcome.view,
        imagePoint,
        videoSize: { width: video.metadata.width, height: video.metadata.height },
      });
    },
    [ensureVideoKeyframeGeometries],
  );

  const selectVideoSurfaceAtPoint = useCallback(
    async (imagePoint: Point2D) => {
      const outcome = await pickVideoSurfaceInternal(imagePoint);
      if (outcome.ok) {
        dispatch({ type: 'VIDEO_SELECT_SURFACE_SUCCESS', anchor: outcome.anchor });
      } else {
        dispatch({ type: 'VIDEO_SELECT_SURFACE_ERROR', reason: outcome.reason });
      }
    },
    [pickVideoSurfaceInternal],
  );

  const clearVideoSurfaceSelection = useCallback(() => {
    dispatch({ type: 'VIDEO_CLEAR_SELECTED_SURFACE' });
  }, []);

  const placeArtworkOnVideoSurface = useCallback(
    async (artworkId: string, options?: { anchor?: VideoSurfaceAnchor; imagePoint?: Point2D }) => {
      const current = stateRef.current;
      const video = current.video.data;
      const recon = current.video.reconstruction;
      const artwork = PaintDocument.getArtworkById(current.paint, artworkId);
      if (!video || !artwork) return;

      if (!recon) {
        dispatch({
          type: 'VIDEO_SELECT_SURFACE_ERROR',
          reason: 'Reconstruct the video scene before placing world-anchored artwork.',
        });
        return;
      }

      let anchor = options?.anchor ?? current.video.selectedSurface;
      if (!anchor || anchor.reconstructionId !== recon.metadata.reconstruction_id) {
        const targetPt = options?.imagePoint ?? {
          x: video.metadata.width * 0.5,
          y: video.metadata.height * 0.5,
        };
        const outcome = await pickVideoSurfaceInternal(targetPt);
        if (!outcome.ok) {
          dispatch({ type: 'VIDEO_SELECT_SURFACE_ERROR', reason: outcome.reason });
          return;
        }
        anchor = outcome.anchor;
      }

      const seq = stateRef.current.video.nextPlacementNumber;
      const placement = createVideoArtworkPlacement({
        artwork,
        anchor,
        label: `${artwork.name} #${seq}`,
      });
      dispatch({ type: 'VIDEO_PLACEMENT_ADD', placement });
    },
    [pickVideoSurfaceInternal],
  );

  const updateVideoPlacement = useCallback(
    (placement: VideoArtworkPlacement, recordHistory = true) => {
      dispatch({ type: 'VIDEO_PLACEMENT_UPDATE', placement, recordHistory });
    },
    [],
  );

  const setActiveVideoPlacement = useCallback((placementId: string | null) => {
    dispatch({ type: 'VIDEO_PLACEMENT_SET_ACTIVE', placementId });
  }, []);

  const toggleVideoPlacementVisibility = useCallback((placementId: string) => {
    dispatch({ type: 'VIDEO_PLACEMENT_TOGGLE_VISIBILITY', placementId });
  }, []);

  const removeVideoPlacement = useCallback((placementId: string) => {
    dispatch({ type: 'VIDEO_PLACEMENT_REMOVE', placementId });
  }, []);

  const reanchorVideoPlacementAtPoint = useCallback(
    async (placementId: string, imagePoint: Point2D) => {
      const current = stateRef.current;
      const existing = current.video.placements.find((p) => p.id === placementId);
      const artwork = existing
        ? PaintDocument.getArtworkById(current.paint, existing.artworkId)
        : null;
      if (!existing || !artwork) return;

      const outcome = await pickVideoSurfaceInternal(imagePoint);
      if (!outcome.ok) {
        dispatch({ type: 'VIDEO_SELECT_SURFACE_ERROR', reason: outcome.reason });
        return;
      }
      const next = reanchorVideoPlacement(existing, artwork, outcome.anchor);
      dispatch({ type: 'VIDEO_PLACEMENT_UPDATE', placement: next, recordHistory: true });
    },
    [pickVideoSurfaceInternal],
  );

  const reorderVideoPlacements = useCallback((fromIndex: number, toIndex: number) => {
    dispatch({ type: 'VIDEO_PLACEMENT_REORDER', fromIndex, toIndex });
  }, []);

  const trackVideoPlacementSurface = useCallback(
    async (
      placementId: string,
      mode: SurfaceTrackMode,
      trackerBackend: PointTrackerBackend = 'auto',
    ) => {
      const current = stateRef.current;
      const recon = current.video.reconstruction;
      const placement = current.video.placements.find((p) => p.id === placementId);
      if (
        !recon ||
        !placement ||
        videoTrackSurfaceInFlightRef.current ||
        hasConflictingVideoSceneTask()
      ) {
        return;
      }

      const reconId = recon.metadata.reconstruction_id;
      videoTrackSurfaceAbortRef.current?.abort();
      const controller = new AbortController();
      videoTrackSurfaceAbortRef.current = controller;
      videoTrackSurfaceInFlightRef.current = true;
      dispatch({ type: 'VIDEO_TRACKING_START', placementId });

      try {
        const tracking = await trackVideoSurface(
          reconId,
          {
            anchorFrameIndex: placement.anchor.referenceFrameIndex,
            mode,
            trackerBackend,
            worldPosition: placement.anchor.frame.origin,
            axisU: placement.anchor.frame.uAxis,
            axisV: placement.anchor.frame.vAxis,
            offsetU: placement.anchor.localOffsetU,
            offsetV: placement.anchor.localOffsetV,
            widthWorld: placement.anchor.baseWidthWorld * placement.scale,
            heightWorld: placement.anchor.baseHeightWorld * placement.scale,
            rotationRad: placement.rotationRad,
            fusionId: current.video.fusion?.fusionId ?? null,
            occlusionId: current.video.occlusion?.occlusionId ?? null,
          },
          controller.signal,
        );
        if (controller.signal.aborted) return;
        dispatch({ type: 'VIDEO_TRACKING_SUCCESS', placementId, tracking });
      } catch (error) {
        if (error instanceof DOMException && error.name === 'AbortError') {
          return;
        }
        if (controller.signal.aborted) return;
        const message = error instanceof Error ? error.message : 'Surface tracking failed.';
        dispatch({ type: 'VIDEO_TRACKING_ERROR', placementId, message });
      } finally {
        if (videoTrackSurfaceAbortRef.current === controller) {
          videoTrackSurfaceAbortRef.current = null;
          videoTrackSurfaceInFlightRef.current = false;
        }
      }
    },
    [hasConflictingVideoSceneTask],
  );

  const clearVideoPlacementTracking = useCallback((placementId: string) => {
    dispatch({ type: 'VIDEO_PLACEMENT_CLEAR_TRACKING', placementId });
  }, []);

  const runVideoDynamicOcclusion = useCallback(
    async (options?: { frameStride?: number; maxWidth?: number }) => {
      const recon = stateRef.current.video.reconstruction;
      if (!recon || hasConflictingVideoSceneTask()) return;
      const reconId = recon.metadata.reconstruction_id;
      const activeGeoModel = stateRef.current.video.fusionParams.geometryModel;

      videoOcclusionAbortRef.current?.abort();
      const controller = new AbortController();
      videoOcclusionAbortRef.current = controller;
      videoOcclusionInFlightRef.current = true;
      dispatch({ type: 'VIDEO_OCCLUSION_START', reconstructionId: reconId });

      try {
        let job = await startDynamicOcclusionJob(
          reconId,
          {
            geometryModel: activeGeoModel,
            frameStride: options?.frameStride ?? 1,
            maxWidth: options?.maxWidth ?? 384,
            smoothIterations: 1,
            fusionId: stateRef.current.video.fusion?.fusionId ?? null,
          },
          controller.signal,
        );
        dispatch({ type: 'VIDEO_OCCLUSION_JOB_UPDATE', reconstructionId: reconId, job });

        while (job.status === 'queued' || job.status === 'running') {
          await new Promise<void>((resolve, reject) => {
            const timeoutId = window.setTimeout(resolve, 600);
            controller.signal.addEventListener(
              'abort',
              () => {
                window.clearTimeout(timeoutId);
                reject(new DOMException('Aborted', 'AbortError'));
              },
              { once: true },
            );
          });
          job = await fetchReconstructionJob(job.job_id, controller.signal);
          dispatch({ type: 'VIDEO_OCCLUSION_JOB_UPDATE', reconstructionId: reconId, job });
        }

        if (job.status === 'failed' || !job.occlusion_id) {
          throw new Error(job.error ?? 'Dynamic occlusion computation failed.');
        }

        const occlusion = await fetchDynamicOcclusionData(
          reconId,
          job.occlusion_id,
          controller.signal,
        );
        if (controller.signal.aborted) return;
        dispatch({ type: 'VIDEO_OCCLUSION_SUCCESS', reconstructionId: reconId, occlusion });
      } catch (error) {
        if (error instanceof DOMException && error.name === 'AbortError') {
          return;
        }
        if (controller.signal.aborted) return;
        const message = error instanceof Error ? error.message : 'Dynamic occlusion pass failed.';
        dispatch({ type: 'VIDEO_OCCLUSION_ERROR', reconstructionId: reconId, message });
      } finally {
        if (videoOcclusionAbortRef.current === controller) {
          videoOcclusionAbortRef.current = null;
          videoOcclusionInFlightRef.current = false;
        }
      }
    },
    [hasConflictingVideoSceneTask],
  );

  const cancelVideoDynamicOcclusion = useCallback(() => {
    videoOcclusionAbortRef.current?.abort();
    videoOcclusionAbortRef.current = null;
    videoOcclusionInFlightRef.current = false;
    dispatch({ type: 'VIDEO_OCCLUSION_CANCEL' });
  }, []);

  const setVideoOcclusionEnabled = useCallback((enabled: boolean) => {
    dispatch({ type: 'VIDEO_OCCLUSION_TOGGLE', enabled });
  }, []);

  const activeGeometry = state.geometry.data;
  const comparedGeometry = state.geometryResults.find(
    (result) => result.metadata.id === state.comparisonGeometryId,
  );
  const geometryComparison = useMemo(() => {
    if (!activeGeometry || !comparedGeometry) return null;
    const comparison = compareDepth(activeGeometry, comparedGeometry);
    return comparison && { ...comparison, preview: createDepthDifferenceCanvas(comparison) };
  }, [activeGeometry, comparedGeometry]);

  useEffect(() => {
    if (state.viewMode === 'depth-difference' && !geometryComparison) {
      dispatch({ type: 'SET_VIEW_MODE', mode: 'rgb' });
    }
  }, [state.viewMode, geometryComparison]);

  const setGeometryComparison = useCallback((id: string) => {
    dispatch({ type: 'SET_GEOMETRY_COMPARISON', id });
  }, []);

  const activateGeometry = useCallback(
    (id: string) => {
      surfaceSelectAbortRef.current?.abort();
      surfaceSelectAbortRef.current = null;
      cancelActiveStrokes();
      dispatch({ type: 'ACTIVATE_GEOMETRY', id });
    },
    [cancelActiveStrokes],
  );

  const generateGeometry = useCallback(async () => {
    const current = stateRef.current;
    if (current.video.isEditingStillFrame && current.video.reconstruction !== null) {
      await runAlignedFrameGeometry();
      return;
    }

    const targetImage = activeImageRef.current;
    if (!targetImage || geometryInFlightRef.current) {
      return;
    }

    geometryInFlightRef.current = true;
    surfaceSelectAbortRef.current?.abort();
    surfaceSelectAbortRef.current = null;
    const abortController = new AbortController();
    geometryAbortRef.current = abortController;
    cancelActiveStrokes();
    dispatch({ type: 'GEOMETRY_START' });

    try {
      const data = await fetchGeometryForImage(
        targetImage,
        requestedGeometry,
        abortController.signal,
        {
          normalModel: refineGeometryNormals ? normalModel : undefined,
          smoothIterations: smoothGeometry ? smoothingPasses : 0,
        },
      );
      if (abortController.signal.aborted || activeImageRef.current?.id !== targetImage.id) {
        return;
      }
      dispatch({ type: 'GEOMETRY_SUCCESS', data });
    } catch (error) {
      if (abortController.signal.aborted) {
        return;
      }
      if (activeImageRef.current?.id !== targetImage.id) {
        return;
      }
      const message =
        error instanceof Error ? error.message : 'Failed to generate geometry from backend.';
      dispatch({ type: 'GEOMETRY_ERROR', imageId: targetImage.id, message });
    } finally {
      if (geometryAbortRef.current === abortController) {
        geometryAbortRef.current = null;
        geometryInFlightRef.current = false;
      }
    }
  }, [
    cancelActiveStrokes,
    requestedGeometry,
    refineGeometryNormals,
    normalModel,
    smoothGeometry,
    smoothingPasses,
    runAlignedFrameGeometry,
  ]);

  const cancelGeometry = useCallback(() => {
    geometryAbortRef.current?.abort();
    geometryAbortRef.current = null;
    videoStillEnterAbortRef.current?.abort();
    videoStillEnterAbortRef.current = null;
    videoStillPreparingRef.current = false;
    setIsPreparingStillFrame(false);
    videoAlignedMonoAbortRef.current?.abort();
    videoAlignedMonoAbortRef.current = null;
    videoAlignedMonoInFlightRef.current = false;
    videoModeProjectAbortRef.current?.abort();
    videoModeProjectAbortRef.current = null;
    geometryInFlightRef.current = false;
    surfaceSelectAbortRef.current?.abort();
    surfaceSelectAbortRef.current = null;
    cancelActiveStrokes();
    dispatch({ type: 'GEOMETRY_CANCEL' });
  }, [cancelActiveStrokes]);

  const generateAppearance = useCallback(async () => {
    const targetImage = activeImageRef.current;
    if (!targetImage || appearanceInFlightRef.current) {
      return;
    }

    appearanceInFlightRef.current = true;
    const abortController = new AbortController();
    appearanceAbortRef.current = abortController;
    dispatch({ type: 'APPEARANCE_START' });

    try {
      const data = await fetchAppearanceForImage(
        targetImage,
        appearanceModel,
        abortController.signal,
      );
      if (abortController.signal.aborted || activeImageRef.current?.id !== targetImage.id) {
        return;
      }
      dispatch({ type: 'APPEARANCE_SUCCESS', data });
    } catch (error) {
      if (abortController.signal.aborted) {
        return;
      }
      if (activeImageRef.current?.id !== targetImage.id) {
        return;
      }
      const message =
        error instanceof Error ? error.message : 'Failed to generate appearance from backend.';
      dispatch({ type: 'APPEARANCE_ERROR', imageId: targetImage.id, message });
    } finally {
      if (appearanceAbortRef.current === abortController) {
        appearanceAbortRef.current = null;
        appearanceInFlightRef.current = false;
      }
    }
  }, [appearanceModel]);

  const cancelAppearance = useCallback(() => {
    appearanceAbortRef.current?.abort();
    appearanceAbortRef.current = null;
    appearanceInFlightRef.current = false;
    dispatch({ type: 'APPEARANCE_CANCEL' });
  }, []);

  const selectSurfaceAtImagePoint = useCallback(
    async (imagePoint: Point2D) => {
      const current = stateRef.current;
      const targetImage = current.image;
      const targetGeometry = current.geometry.data;
      if (!targetImage || !targetGeometry || current.geometry.status !== 'ready') {
        return;
      }

      surfaceSelectAbortRef.current?.abort();
      const abortController = new AbortController();
      surfaceSelectAbortRef.current = abortController;

      cancelActiveStrokes();
      dispatch({ type: 'PAINT_SELECT_SURFACE_START' });

      try {
        const outcome = await selectSurfaceForGeometry(
          targetGeometry.metadata.id,
          imagePoint,
          abortController.signal,
        );
        if (
          abortController.signal.aborted ||
          activeImageRef.current?.id !== targetImage.id ||
          stateRef.current.geometry.data?.metadata.id !== targetGeometry.metadata.id
        ) {
          return;
        }

        if (outcome.ok) {
          dispatch({ type: 'PAINT_SELECT_SURFACE', selection: outcome.selection });
        } else {
          dispatch({ type: 'PAINT_SELECT_SURFACE_ERROR', reason: outcome.reason });
        }
      } catch (error) {
        if (error instanceof DOMException && error.name === 'AbortError') {
          return;
        }
        if (
          abortController.signal.aborted ||
          activeImageRef.current?.id !== targetImage.id ||
          stateRef.current.geometry.data?.metadata.id !== targetGeometry.metadata.id
        ) {
          return;
        }
        const reason =
          error instanceof Error ? error.message : 'Failed to select planar surface on backend.';
        dispatch({ type: 'PAINT_SELECT_SURFACE_ERROR', reason });
      } finally {
        if (surfaceSelectAbortRef.current === abortController) {
          surfaceSelectAbortRef.current = null;
        }
      }
    },
    [cancelActiveStrokes],
  );

  const setActiveSurface = useCallback(
    (surfaceId: string) => {
      cancelActiveStrokes();
      dispatch({ type: 'PAINT_SET_ACTIVE_SURFACE', surfaceId });
    },
    [cancelActiveStrokes],
  );

  const removeSurface = useCallback(
    (surfaceId: string) => {
      cancelActiveStrokes();
      dispatch({ type: 'PAINT_REMOVE_SURFACE', surfaceId });
    },
    [cancelActiveStrokes],
  );

  const reorderSurfaces = useCallback(
    (fromIndex: number, toIndex: number) => {
      cancelActiveStrokes();
      dispatch({ type: 'PAINT_REORDER_SURFACES', fromIndex, toIndex });
    },
    [cancelActiveStrokes],
  );

  const setFootprintExtent = useCallback((surfaceId: string, extentScale: number) => {
    dispatch({ type: 'PAINT_SET_FOOTPRINT_EXTENT', surfaceId, extentScale });
  }, []);

  const setBrushConfig = useCallback((patch: Partial<BrushUiConfig>) => {
    dispatch({ type: 'PAINT_SET_BRUSH_CONFIG', patch });
  }, []);

  const setPaintMode = useCallback((mode: PaintMode) => {
    dispatch({ type: 'PAINT_SET_MODE', mode });
  }, []);

  const setTexturePreservation = useCallback((value: number) => {
    dispatch({ type: 'PAINT_SET_TEXTURE_PRESERVATION', value });
  }, []);

  const setPaintOverlayOptions = useCallback(
    (patch: {
      showSupportOverlay?: boolean;
      showFootprintPreview?: boolean;
      cleanPreview?: boolean;
    }) => {
      dispatch({ type: 'PAINT_SET_OVERLAY_OPTIONS', patch });
    },
    [],
  );

  const commitBrushStroke = useCallback((stroke: BrushStroke) => {
    dispatch({ type: 'PAINT_COMMIT_STROKE', stroke });
  }, []);

  const commitBrushStrokeBatch = useCallback((strokes: BrushStroke[]) => {
    dispatch({ type: 'PAINT_COMMIT_STROKES', strokes });
  }, []);

  const commitAutoStroke = useCallback(
    (payload: {
      anchorMode: AutoAnchorMode;
      newPlanarSurface?: PlanarDecalSurface | null;
      planarStroke?: BrushStroke | null;
      imageStroke?: ImageSpaceStroke | null;
    }) => {
      dispatch({ type: 'PAINT_COMMIT_AUTO_STROKE', ...payload });
    },
    [],
  );

  const undoPaint = useCallback(() => {
    cancelActiveStrokes();
    const current = stateRef.current;
    if (current.workspaceMode === 'artwork') {
      dispatch({ type: 'ARTWORK_UNDO' });
      return;
    }
    if (current.video.data && !current.image) {
      dispatch({ type: 'VIDEO_PLACEMENT_UNDO' });
      return;
    }
    dispatch({ type: 'PAINT_UNDO' });
  }, [cancelActiveStrokes]);

  const redoPaint = useCallback(() => {
    cancelActiveStrokes();
    const current = stateRef.current;
    if (current.workspaceMode === 'artwork') {
      dispatch({ type: 'ARTWORK_REDO' });
      return;
    }
    if (current.video.data && !current.image) {
      dispatch({ type: 'VIDEO_PLACEMENT_REDO' });
      return;
    }
    dispatch({ type: 'PAINT_REDO' });
  }, [cancelActiveStrokes]);

  const createBlankArtwork = useCallback(
    (width?: number, height?: number) => {
      cancelActiveStrokes();
      const seq = stateRef.current.paint.nextArtworkNumber;
      const artwork = ArtworkModel.createBlank({
        name: `Artwork ${seq}`,
        width,
        height,
      });
      dispatch({ type: 'ARTWORK_ADD', artwork, openCanvas: true });
    },
    [cancelActiveStrokes],
  );

  const openArtworkEditor = useCallback(
    (artworkId?: string) => {
      cancelActiveStrokes();
      const targetId = artworkId ?? stateRef.current.paint.activeArtworkId;
      if (targetId && PaintDocument.getArtworkById(stateRef.current.paint, targetId)) {
        dispatch({ type: 'SET_WORKSPACE_MODE', mode: 'artwork', artworkId: targetId });
        return;
      }
      createBlankArtwork();
    },
    [cancelActiveStrokes, createBlankArtwork],
  );

  const returnToPhoto = useCallback(() => {
    cancelActiveStrokes();
    dispatch({ type: 'SET_WORKSPACE_MODE', mode: 'photo' });
  }, [cancelActiveStrokes]);

  const importArtworkFile = useCallback(
    async (file: File) => {
      try {
        const loaded = await loadImageFromFile(file);
        importedArtImagesRef.current.add(loaded);
        const artwork = ArtworkModel.createFromImage(loaded);
        cancelActiveStrokes();
        dispatch({
          type: 'ARTWORK_ADD',
          artwork,
          openCanvas: stateRef.current.workspaceMode === 'artwork',
        });
      } catch (error) {
        const message =
          error instanceof ImageLoadError
            ? error.message
            : error instanceof Error
              ? error.message
              : 'Failed to import artwork image.';
        dispatch({ type: 'IMPORT_ERROR', message });
      }
    },
    [cancelActiveStrokes],
  );

  const resizeActiveArtwork = useCallback(
    (width: number, height: number) => {
      const active = PaintDocument.getActiveArtwork(stateRef.current.paint);
      if (!active || active.kind !== 'drawn') {
        return;
      }
      cancelActiveStrokes();
      const next = ArtworkModel.resizeDrawn(active, width, height);
      if (next !== active) {
        dispatch({ type: 'ARTWORK_UPDATE', artwork: next });
      }
    },
    [cancelActiveStrokes],
  );

  const commitArtworkStroke = useCallback((stroke: BrushStroke) => {
    dispatch({ type: 'ARTWORK_COMMIT_STROKE', stroke });
  }, []);

  const clearActiveArtwork = useCallback(() => {
    cancelActiveStrokes();
    dispatch({ type: 'ARTWORK_CLEAR' });
  }, [cancelActiveStrokes]);

  const setActiveArtwork = useCallback(
    (artworkId: string | null) => {
      cancelActiveStrokes();
      dispatch({ type: 'ARTWORK_SET_ACTIVE', artworkId });
    },
    [cancelActiveStrokes],
  );

  const removeArtwork = useCallback(
    (artworkId: string) => {
      cancelActiveStrokes();
      dispatch({ type: 'ARTWORK_REMOVE', artworkId });
    },
    [cancelActiveStrokes],
  );

  const placeArtworkAtImagePoint = useCallback((artworkId: string, imagePoint?: Point2D) => {
    const current = stateRef.current;
    const image = current.image;
    const artwork = PaintDocument.getArtworkById(current.paint, artworkId);
    if (!image || !artwork) {
      return;
    }
    const imageSize = { width: image.metadata.width, height: image.metadata.height };
    const anchorPoint = imagePoint ?? {
      x: imageSize.width * 0.5,
      y: imageSize.height * 0.5,
    };
    const seq = current.paint.nextPlacementNumber;
    const placement = createAutomaticArtworkPlacement({
      artwork,
      imagePoint: anchorPoint,
      imageSize,
      geometry: current.geometry.data,
      label: `${artwork.name} #${seq}`,
    });
    dispatch({ type: 'PLACEMENT_ADD', placement });
  }, []);

  const updatePlacement = useCallback((placement: ArtworkPlacement, recordHistory = true) => {
    dispatch({ type: 'PLACEMENT_UPDATE', placement, recordHistory });
  }, []);

  const setActivePlacement = useCallback((placementId: string | null) => {
    dispatch({ type: 'PLACEMENT_SET_ACTIVE', placementId });
  }, []);

  const togglePlacementVisibility = useCallback((placementId: string) => {
    dispatch({ type: 'PLACEMENT_TOGGLE_VISIBILITY', placementId });
  }, []);

  const removePlacement = useCallback((placementId: string) => {
    dispatch({ type: 'PLACEMENT_REMOVE', placementId });
  }, []);

  const createBrushObject = useCallback(
    (label?: string) => {
      cancelActiveStrokes();
      dispatch({ type: 'PAINT_CREATE_BRUSH_OBJECT', label });
    },
    [cancelActiveStrokes],
  );

  const setActiveBrushObject = useCallback(
    (brushObjectId: string | null) => {
      cancelActiveStrokes();
      dispatch({ type: 'PAINT_SET_ACTIVE_BRUSH_OBJECT', brushObjectId });
    },
    [cancelActiveStrokes],
  );

  const toggleBrushObjectVisibility = useCallback(
    (brushObjectId: string) => {
      cancelActiveStrokes();
      dispatch({ type: 'PAINT_TOGGLE_BRUSH_VISIBILITY', brushObjectId });
    },
    [cancelActiveStrokes],
  );

  const removeBrushObject = useCallback(
    (brushObjectId: string) => {
      cancelActiveStrokes();
      dispatch({ type: 'PAINT_REMOVE_BRUSH_OBJECT', brushObjectId });
    },
    [cancelActiveStrokes],
  );

  const reorderSceneObject = useCallback(
    (fromIndex: number, toIndex: number) => {
      cancelActiveStrokes();
      dispatch({ type: 'PAINT_REORDER_SCENE_OBJECT', fromIndex, toIndex });
    },
    [cancelActiveStrokes],
  );

  const reanchorPlacement = useCallback((placementId: string, imagePoint?: Point2D) => {
    const current = stateRef.current;
    const image = current.image;
    const existing = current.paint.artworkPlacements.find((p) => p.id === placementId);
    const artwork = existing
      ? PaintDocument.getArtworkById(current.paint, existing.artworkId)
      : null;
    if (!image || !existing || !artwork) {
      return;
    }
    const imageSize = { width: image.metadata.width, height: image.metadata.height };
    const anchorPoint = imagePoint ??
      estimatePlacementImageCenter(existing, imageSize, current.geometry.data) ?? {
        x: imageSize.width * 0.5,
        y: imageSize.height * 0.5,
      };
    const next = reanchorArtworkPlacement({
      placement: existing,
      artwork,
      imagePoint: anchorPoint,
      imageSize,
      geometry: current.geometry.data,
    });
    dispatch({ type: 'PLACEMENT_UPDATE', placement: next, recordHistory: true });
  }, []);

  const exportPng = useCallback(async () => {
    const current = stateRef.current;
    const image = current.image;
    const geometry = current.geometry.data;
    const renderer = paintRendererRef.current;

    if (!image || !renderer) {
      dispatch({
        type: 'PAINT_EXPORT_DONE',
        error: image
          ? 'The image renderer is unavailable. Reload the viewport and try again.'
          : 'Load an image before exporting.',
      });
      return;
    }

    const suggestedName = buildExportFilename(image.metadata.name);
    const picker = (window as SaveFilePickerWindow).showSaveFilePicker;
    let fileHandle: SaveFileHandle | null = null;

    if (picker) {
      try {
        fileHandle = await picker.call(window, {
          suggestedName,
          types: [{ description: 'PNG Image', accept: { 'image/png': ['.png'] } }],
        });
      } catch (error) {
        if (error instanceof DOMException && error.name === 'AbortError') {
          return;
        }
        // Fallback to direct browser download when save dialog API is unavailable in this context.
        fileHandle = null;
      }
    }

    dispatch({ type: 'PAINT_EXPORT_START' });
    try {
      const latest = stateRef.current;
      const exportImage = latest.image ?? image;
      const exportGeometry = latest.geometry.data ?? geometry;
      const blob = await renderer.exportPngBlob({
        image: exportImage,
        geometry: exportGeometry,
        appearance: latest.appearance.data,
        paintDoc: latest.paint,
      });

      if (fileHandle) {
        const writable = await fileHandle.createWritable();
        await writable.write(blob);
        await writable.close();
      } else {
        const url = URL.createObjectURL(blob);
        const anchor = document.createElement('a');
        anchor.href = url;
        anchor.download = suggestedName;
        document.body.appendChild(anchor);
        anchor.click();
        document.body.removeChild(anchor);
        window.setTimeout(() => {
          URL.revokeObjectURL(url);
        }, 1000);
      }
      dispatch({ type: 'PAINT_EXPORT_DONE' });
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to export PNG image.';
      dispatch({ type: 'PAINT_EXPORT_DONE', error: message });
    }
  }, []);

  const clearError = useCallback(() => {
    dispatch({ type: 'CLEAR_ERROR' });
  }, []);

  const setViewportSize = useCallback((size: Size2D) => {
    dispatch({ type: 'SET_VIEWPORT_SIZE', size });
  }, []);

  const setTransform = useCallback((transform: ViewportTransform, zoomMode?: ZoomMode) => {
    dispatch({ type: 'SET_TRANSFORM', transform, zoomMode });
  }, []);

  const fitToScreen = useCallback(() => {
    dispatch({ type: 'FIT_TO_SCREEN' });
  }, []);

  const zoomToActualSize = useCallback(() => {
    dispatch({ type: 'ZOOM_ACTUAL_SIZE' });
  }, []);

  const zoomIn = useCallback(() => {
    dispatch({ type: 'ZOOM_STEP', direction: 'in' });
  }, []);

  const zoomOut = useCallback(() => {
    dispatch({ type: 'ZOOM_STEP', direction: 'out' });
  }, []);

  const setActiveTool = useCallback(
    (tool: EditorTool) => {
      const current = stateRef.current;
      if (
        current.video.data !== null &&
        !current.image &&
        current.workspaceMode !== 'artwork' &&
        (tool === 'brush' || tool === 'eraser')
      ) {
        void enterVideoStillFrame(current.video.activeFrameIndex, { activateTool: tool });
        return;
      }
      if (tool !== 'brush' && tool !== 'eraser') {
        cancelActiveStrokes();
      }
      dispatch({ type: 'SET_ACTIVE_TOOL', tool });
    },
    [cancelActiveStrokes, enterVideoStillFrame],
  );

  const setViewMode = useCallback(
    (mode: ViewMode) => {
      if (mode !== 'rgb') {
        cancelActiveStrokes();
      }
      dispatch({ type: 'SET_VIEW_MODE', mode });
    },
    [cancelActiveStrokes],
  );

  const value = useMemo<EditorContextValue>(
    () => ({
      state,
      cursorStore,
      fileInputRef,
      videoFileInputRef,
      artworkFileInputRef,
      brushEngineRef,
      imageBrushEngineRef,
      paintRendererRef,
      openFilePicker,
      openVideoFilePicker,
      openArtworkFilePicker,
      importFile,
      importVideo,
      importArtworkFile,
      clearError,
      setViewportSize,
      setTransform,
      fitToScreen,
      zoomToActualSize,
      zoomIn,
      zoomOut,
      setActiveTool,
      setViewMode,
      openArtworkEditor,
      createBlankArtwork,
      returnToPhoto,
      resizeActiveArtwork,
      commitArtworkStroke,
      clearActiveArtwork,
      setActiveArtwork,
      removeArtwork,
      placeArtworkAtImagePoint,
      updatePlacement,
      setActivePlacement,
      togglePlacementVisibility,
      removePlacement,
      reanchorPlacement,
      createBrushObject,
      setActiveBrushObject,
      toggleBrushObjectVisibility,
      removeBrushObject,
      reorderSceneObject,
      geometryModel,
      setGeometryModel,
      modelAvailability,
      refineGeometryNormals,
      setRefineGeometryNormals,
      normalModel,
      setNormalModel,
      smoothGeometry,
      setSmoothGeometry,
      smoothingPasses,
      setSmoothingPasses,
      geometryComparison,
      setGeometryComparison,
      activateGeometry,
      generateGeometry,
      cancelGeometry,
      appearanceModel,
      setAppearanceModel,
      generateAppearance,
      cancelAppearance,
      selectSurfaceAtImagePoint,
      setActiveSurface,
      removeSurface,
      reorderSurfaces,
      setFootprintExtent,
      setBrushConfig,
      setPaintMode,
      setTexturePreservation,
      setPaintOverlayOptions,
      commitBrushStroke,
      commitBrushStrokeBatch,
      commitAutoStroke,
      undoPaint,
      redoPaint,
      exportPng,
      setVideoFrameIndex,
      setVideoPlaying,
      previewVideoKeyframes,
      reconstructVideo,
      cancelVideoReconstruction,
      setVideoBackend,
      setVideoPoseMode,
      setVideoGeometryMode,
      isPreparingStillFrame,
      enterVideoStillFrame,
      exitVideoStillToPlayback,
      removeVideoFrameSession,
      runAlignedFrameGeometry,
      setFusionParams,
      runVideoDepthFusion,
      cancelVideoDepthFusion,
      setMeshParams,
      buildVideoMesh,
      cancelVideoMesh,
      loadVideoKeyframeDepth,
      selectVideoSurfaceAtPoint,
      clearVideoSurfaceSelection,
      placeArtworkOnVideoSurface,
      updateVideoPlacement,
      setActiveVideoPlacement,
      toggleVideoPlacementVisibility,
      removeVideoPlacement,
      reanchorVideoPlacementAtPoint,
      reorderVideoPlacements,
      trackVideoPlacementSurface,
      clearVideoPlacementTracking,
      runVideoDynamicOcclusion,
      cancelVideoDynamicOcclusion,
      setVideoOcclusionEnabled,
    }),
    [
      state,
      cursorStore,
      openFilePicker,
      openVideoFilePicker,
      openArtworkFilePicker,
      importFile,
      importVideo,
      importArtworkFile,
      clearError,
      setViewportSize,
      setTransform,
      fitToScreen,
      zoomToActualSize,
      zoomIn,
      zoomOut,
      setActiveTool,
      setViewMode,
      openArtworkEditor,
      createBlankArtwork,
      returnToPhoto,
      resizeActiveArtwork,
      commitArtworkStroke,
      clearActiveArtwork,
      setActiveArtwork,
      removeArtwork,
      placeArtworkAtImagePoint,
      updatePlacement,
      setActivePlacement,
      togglePlacementVisibility,
      removePlacement,
      reanchorPlacement,
      createBrushObject,
      setActiveBrushObject,
      toggleBrushObjectVisibility,
      removeBrushObject,
      reorderSceneObject,
      geometryModel,
      modelAvailability,
      refineGeometryNormals,
      normalModel,
      smoothGeometry,
      smoothingPasses,
      geometryComparison,
      setGeometryComparison,
      activateGeometry,
      generateGeometry,
      cancelGeometry,
      appearanceModel,
      generateAppearance,
      cancelAppearance,
      selectSurfaceAtImagePoint,
      setActiveSurface,
      removeSurface,
      reorderSurfaces,
      setFootprintExtent,
      setBrushConfig,
      setPaintMode,
      setTexturePreservation,
      setPaintOverlayOptions,
      commitBrushStroke,
      commitBrushStrokeBatch,
      commitAutoStroke,
      undoPaint,
      redoPaint,
      exportPng,
      setVideoFrameIndex,
      setVideoPlaying,
      previewVideoKeyframes,
      reconstructVideo,
      cancelVideoReconstruction,
      setVideoBackend,
      setVideoPoseMode,
      setVideoGeometryMode,
      isPreparingStillFrame,
      enterVideoStillFrame,
      exitVideoStillToPlayback,
      removeVideoFrameSession,
      runAlignedFrameGeometry,
      setFusionParams,
      runVideoDepthFusion,
      cancelVideoDepthFusion,
      setMeshParams,
      buildVideoMesh,
      cancelVideoMesh,
      loadVideoKeyframeDepth,
      selectVideoSurfaceAtPoint,
      clearVideoSurfaceSelection,
      placeArtworkOnVideoSurface,
      updateVideoPlacement,
      setActiveVideoPlacement,
      toggleVideoPlacementVisibility,
      removeVideoPlacement,
      reanchorVideoPlacementAtPoint,
      reorderVideoPlacements,
      trackVideoPlacementSurface,
      clearVideoPlacementTracking,
      runVideoDynamicOcclusion,
      cancelVideoDynamicOcclusion,
      setVideoOcclusionEnabled,
    ],
  );

  return <EditorContext.Provider value={value}>{children}</EditorContext.Provider>;
}
