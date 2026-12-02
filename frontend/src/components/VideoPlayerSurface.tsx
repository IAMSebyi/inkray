import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { buildVideoFrameUrl } from '../api/videoClient';
import { VideoArtworkRenderer } from '../editor/VideoArtworkRenderer';
import { parseNormalizedIntrinsics } from '../geometry/geometryAccess';
import {
  projectWorldPointToImage,
  resolveFrameFloatAtTime,
  resolveFramePoseAtTime,
} from '../geometry/videoCameraProjection';
import {
  type VideoFrameGeometryView,
  type VideoSurfacePreview,
  buildVideoFrameGeometryView,
  previewVideoSurfaceAtPoint,
} from '../geometry/videoSurfacePicking';
import { useDevicePixelRatio } from '../hooks/useDevicePixelRatio';
import { useEditor } from '../hooks/useEditor';
import { ARTWORK_DRAG_MIME } from '../painting/artwork';
import { PaintDocument } from '../painting/paintDocument';
import {
  computeVideoPlacementQuad,
  hitTestVideoPlacements,
  moveVideoPlacementByImagePoints,
  reanchorVideoPlacement,
  rotateVideoPlacementFromImagePoint,
  scaleVideoPlacementFromImagePoint,
} from '../painting/videoPlacement';
import type { Point2D, Size2D } from '../types/editor';
import type { VideoArtworkPlacement, VideoFrameInfo } from '../types/video';

type DragMode = 'move' | 'scale' | 'rotate';

interface VideoDragSession {
  active: boolean;
  mode: DragMode;
  pointerId: number | null;
  initialPlacement: VideoArtworkPlacement | null;
  previewPlacement: VideoArtworkPlacement | null;
  lastVideoPoint: Point2D | null;
}

type VideoWithFrameCallback = HTMLVideoElement & {
  requestVideoFrameCallback?: (
    callback: (now: number, metadata: { mediaTime: number }) => void,
  ) => number;
  cancelVideoFrameCallback?: (handle: number) => void;
};

function findFrameIndexForTime(frames: readonly VideoFrameInfo[], timeSec: number): number {
  if (frames.length === 0) return 0;
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    const item = frames[mid];
    if (item && item.timestamp_sec <= timeSec + 0.005) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

export function VideoPlayerSurface() {
  const {
    state,
    setVideoFrameIndex,
    setVideoPlaying,
    selectVideoSurfaceAtPoint,
    clearVideoSurfaceSelection,
    placeArtworkOnVideoSurface,
    updateVideoPlacement,
    setActiveVideoPlacement,
  } = useEditor();

  const {
    data: video,
    activeFrameIndex,
    isPlaying,
    activeKeyframeDepth,
    depthPreviewStatus,
    reconstruction,
    keyframeGeometries,
    selectedSurface,
    placements,
    compiledWorldLayers,
    mesh: reconstructedMesh,
    activePlacementId,
    occlusion,
    occlusionEnabled,
  } = state.video;
  const viewMode = state.viewMode;
  const activeTool = state.activeTool;
  const cleanPreview = state.paint.cleanPreview;
  const artworks = state.paint.artworks;
  const activeArtwork = PaintDocument.getActiveArtwork(state.paint);
  const dpr = useDevicePixelRatio();

  const occlusionRef = useRef(occlusion);
  occlusionRef.current = occlusion;
  const occlusionEnabledRef = useRef(occlusionEnabled);
  occlusionEnabledRef.current = occlusionEnabled;

  const stageRef = useRef<HTMLDivElement | null>(null);
  const frameBoxRef = useRef<HTMLDivElement | null>(null);
  const webglHostRef = useRef<HTMLDivElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoElRef = useRef<HTMLVideoElement | null>(null);
  const depthCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<VideoArtworkRenderer | null>(null);
  const lastEmittedFrameRef = useRef<number>(activeFrameIndex);
  const hoverPreviewRef = useRef<VideoSurfacePreview | null>(null);
  const frameViewCacheRef = useRef<{ key: string; view: VideoFrameGeometryView | null }>({
    key: '',
    view: null,
  });

  const dragSessionRef = useRef<VideoDragSession>({
    active: false,
    mode: 'move',
    pointerId: null,
    initialPlacement: null,
    previewPlacement: null,
    lastVideoPoint: null,
  });

  const [fallbackToFrames, setFallbackToFrames] = useState(false);
  const [stageSize, setStageSize] = useState<Size2D>({ width: 640, height: 360 });

  useEffect(() => {
    setFallbackToFrames(false);
    hoverPreviewRef.current = null;
    frameViewCacheRef.current = { key: '', view: null };
  }, [video?.id]);

  // Measure available stage area to fit exact source video aspect without letterbox offset
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const updateSize = () => {
      setStageSize({
        width: Math.max(64, el.clientWidth),
        height: Math.max(64, el.clientHeight),
      });
    };
    updateSize();
    const obs = new ResizeObserver(updateSize);
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  const boxSize = useMemo<Size2D>(() => {
    if (!video) return { width: 320, height: 180 };
    const availW = Math.max(32, stageSize.width - 24);
    const availH = Math.max(32, stageSize.height - 24);
    const vw = Math.max(1, video.metadata.width);
    const vh = Math.max(1, video.metadata.height);
    const scale = Math.min(availW / vw, availH / vh);
    return {
      width: Math.max(1, Math.round(vw * scale)),
      height: Math.max(1, Math.round(vh * scale)),
    };
  }, [video, stageSize]);

  // Own WebGL2 Temporal Artwork Renderer lifecycle
  const reconstructionId = reconstruction?.metadata.reconstruction_id ?? null;
  useEffect(() => {
    const host = webglHostRef.current;
    if (!host || viewMode !== 'rgb' || !reconstructionId) {
      return;
    }
    const renderer = new VideoArtworkRenderer(host);
    rendererRef.current = renderer;
    return () => {
      if (rendererRef.current === renderer) {
        rendererRef.current = null;
      }
      renderer.dispose();
    };
  }, [viewMode, reconstructionId]);

  useEffect(() => {
    rendererRef.current?.setSize(boxSize.width, boxSize.height);
  }, [boxSize.width, boxSize.height]);

  const currentTimestampSec = useMemo(() => {
    if (!video) return 0;
    return video.metadata.frames[activeFrameIndex]?.timestamp_sec ?? 0;
  }, [video, activeFrameIndex]);

  const activePose = useMemo(() => {
    if (!reconstruction) return null;
    return resolveFramePoseAtTime(reconstruction.metadata.poses, currentTimestampSec);
  }, [reconstruction, currentTimestampSec]);

  const drawOverlay = useCallback(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const targetW = Math.max(1, Math.round(boxSize.width * dpr));
    const targetH = Math.max(1, Math.round(boxSize.height * dpr));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, boxSize.width, boxSize.height);

    if (!video || !reconstruction || cleanPreview || isPlaying) {
      return;
    }

    const videoW = Math.max(1, video.metadata.width);
    const videoH = Math.max(1, video.metadata.height);
    const toCss = (pt: Point2D): Point2D => ({
      x: (pt.x / videoW) * boxSize.width,
      y: (pt.y / videoH) * boxSize.height,
    });

    const pose = activePose;
    const preview = hoverPreviewRef.current;

    if (activeTool === 'select-surface' && preview) {
      const cursorCss = toCss(preview.imagePoint);
      if (preview.valid && preview.ellipsePointsImage && preview.ellipsePointsImage.length >= 6) {
        ctx.save();
        ctx.beginPath();
        preview.ellipsePointsImage.forEach((pt, idx) => {
          const cssPt = toCss(pt);
          if (idx === 0) ctx.moveTo(cssPt.x, cssPt.y);
          else ctx.lineTo(cssPt.x, cssPt.y);
        });
        ctx.closePath();
        ctx.fillStyle = 'rgba(56, 189, 248, 0.16)';
        ctx.fill();
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 1.6;
        ctx.stroke();

        ctx.fillStyle = '#e0f2fe';
        ctx.beginPath();
        ctx.arc(cursorCss.x, cursorCss.y, 3.5, 0, Math.PI * 2);
        ctx.fill();

        const tag = preview.isCurvedCandidate ? 'Curved surface' : 'Planar surface';
        ctx.font = '11px system-ui, -apple-system, sans-serif';
        const tw = ctx.measureText(tag).width + 12;
        const bx = Math.min(boxSize.width - tw - 6, cursorCss.x + 12);
        const by = Math.max(22, cursorCss.y - 10);
        ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
        ctx.fillRect(bx, by - 14, tw, 18);
        ctx.fillStyle = '#bae6fd';
        ctx.fillText(tag, bx + 6, by - 1);
        ctx.restore();
      } else {
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.8)';
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(cursorCss.x, cursorCss.y, 12, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }
    }

    if (selectedSurface && pose && pose.provenance !== 'invalid') {
      const intr = parseNormalizedIntrinsics(pose.intrinsics);
      const proj = projectWorldPointToImage(
        selectedSurface.worldPosition,
        pose.world_to_camera,
        intr,
        { width: videoW, height: videoH },
      );
      if (proj) {
        const css = toCss(proj.point);
        ctx.save();
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(css.x, css.y, 9, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = '#38bdf8';
        ctx.beginPath();
        ctx.arc(css.x, css.y, 3.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    }

    const activePlacement =
      dragSessionRef.current.active && dragSessionRef.current.previewPlacement
        ? dragSessionRef.current.previewPlacement
        : (placements.find((p) => p.id === activePlacementId) ?? null);

    if (activePlacement && activePlacement.visible && pose && pose.provenance !== 'invalid') {
      const frameFloat = resolveFrameFloatAtTime(
        reconstruction.metadata.poses,
        currentTimestampSec,
      );
      const quad = computeVideoPlacementQuad(
        activePlacement,
        { width: videoW, height: videoH },
        pose,
        frameFloat,
      );
      if (quad) {
        const corners = quad.corners.map(toCss);
        const topMid = toCss(quad.topMid);
        const center = toCss(quad.center);
        const dx = topMid.x - center.x;
        const dy = topMid.y - center.y;
        const len = Math.hypot(dx, dy);
        const rotHandle: Point2D = {
          x: topMid.x + (len > 1e-3 ? dx / len : 0) * 24,
          y: topMid.y + (len > 1e-3 ? dy / len : -1) * 24,
        };

        ctx.save();
        ctx.strokeStyle = activePlacement.anchor.kind === 'curved' ? '#38bdf8' : '#4c8dff';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        if (quad.outlinePolygon && quad.outlinePolygon.length >= 4) {
          quad.outlinePolygon.forEach((pt, idx) => {
            const cPt = toCss(pt);
            if (idx === 0) ctx.moveTo(cPt.x, cPt.y);
            else ctx.lineTo(cPt.x, cPt.y);
          });
        } else {
          corners.forEach((cPt, idx) => {
            if (idx === 0) ctx.moveTo(cPt.x, cPt.y);
            else ctx.lineTo(cPt.x, cPt.y);
          });
        }
        ctx.closePath();
        ctx.stroke();

        // Top rotation knob stem
        ctx.beginPath();
        ctx.moveTo(topMid.x, topMid.y);
        ctx.lineTo(rotHandle.x, rotHandle.y);
        ctx.stroke();

        ctx.fillStyle = '#0f172a';
        ctx.beginPath();
        ctx.arc(rotHandle.x, rotHandle.y, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        // 4 corner handles
        for (const cPt of corners) {
          ctx.fillStyle = '#f8fafc';
          ctx.fillRect(cPt.x - 4, cPt.y - 4, 8, 8);
          ctx.strokeRect(cPt.x - 4, cPt.y - 4, 8, 8);
        }
        ctx.restore();
      }
    }
  }, [
    boxSize,
    dpr,
    video,
    reconstruction,
    currentTimestampSec,
    cleanPreview,
    isPlaying,
    activeTool,
    selectedSurface,
    activePose,
    placements,
    activePlacementId,
  ]);

  // Sync WebGL meshes + textures + occluders and draw frame at paused state
  useEffect(() => {
    const renderer = rendererRef.current;
    if (!renderer || viewMode !== 'rgb' || !reconstruction) {
      drawOverlay();
      return;
    }

    const activePlacements =
      dragSessionRef.current.active && dragSessionRef.current.previewPlacement
        ? placements.map((p) =>
            p.id === dragSessionRef.current.previewPlacement?.id
              ? dragSessionRef.current.previewPlacement
              : p,
          )
        : placements;

    renderer.syncSceneResources({
      placements: activePlacements,
      bakedLayers: compiledWorldLayers,
      artworks,
      keyframeGeometries,
      reconstructedMesh,
      reconstructionId: reconstruction.metadata.reconstruction_id,
    });

    if (!isPlaying) {
      renderer.renderAtTimestamp(currentTimestampSec, reconstruction.metadata, {
        occlusion,
        occlusionEnabled,
      });
      drawOverlay();
    }
  }, [
    viewMode,
    reconstruction,
    placements,
    compiledWorldLayers,
    artworks,
    keyframeGeometries,
    reconstructedMesh,
    isPlaying,
    currentTimestampSec,
    boxSize,
    drawOverlay,
    occlusion,
    occlusionEnabled,
  ]);

  // Keep <video> element play/pause state aligned without re-invoking play() on every frame tick
  const activeFrameIndexRef = useRef(activeFrameIndex);
  activeFrameIndexRef.current = activeFrameIndex;

  useEffect(() => {
    const el = videoElRef.current;
    if (!el || fallbackToFrames || viewMode !== 'rgb' || !video) {
      return;
    }
    if (isPlaying) {
      if (activeFrameIndexRef.current >= video.metadata.frame_count - 1) {
        el.currentTime = 0;
        lastEmittedFrameRef.current = 0;
        setVideoFrameIndex(0);
      }
      void el.play().catch(() => {
        setVideoPlaying(false);
      });
    } else {
      el.pause();
    }
  }, [isPlaying, fallbackToFrames, viewMode, video, setVideoFrameIndex, setVideoPlaying]);

  // Scrub <video> when paused
  useEffect(() => {
    const el = videoElRef.current;
    if (!el || !video || fallbackToFrames || viewMode !== 'rgb' || isPlaying) {
      return;
    }
    if (lastEmittedFrameRef.current === activeFrameIndex) {
      return;
    }
    lastEmittedFrameRef.current = activeFrameIndex;
    const target = video.metadata.frames[activeFrameIndex];
    if (target) {
      el.currentTime = target.timestamp_sec;
    }
  }, [activeFrameIndex, isPlaying, video, fallbackToFrames, viewMode]);

  // Frame-accurate playback synchronization using requestVideoFrameCallback with rAF fallback
  useEffect(() => {
    if (!isPlaying || !video || fallbackToFrames || viewMode !== 'rgb') {
      return;
    }
    const rawEl = videoElRef.current;
    if (!rawEl) return;
    const el: VideoWithFrameCallback = rawEl;

    let cancelled = false;
    let rvfcId = 0;
    let rafId = 0;

    const handleTime = (mediaTime: number) => {
      if (cancelled) return;
      if (reconstruction) {
        rendererRef.current?.renderAtTimestamp(mediaTime, reconstruction.metadata, {
          occlusion: occlusionRef.current,
          occlusionEnabled: occlusionEnabledRef.current,
        });
      }
      const nextIdx = findFrameIndexForTime(video.metadata.frames, mediaTime);
      if (nextIdx !== lastEmittedFrameRef.current) {
        lastEmittedFrameRef.current = nextIdx;
        setVideoFrameIndex(nextIdx);
      }
    };

    const videoElWithRvfc: {
      requestVideoFrameCallback?: HTMLVideoElement['requestVideoFrameCallback'];
      cancelVideoFrameCallback?: HTMLVideoElement['cancelVideoFrameCallback'];
    } = el;
    const requestRvfc = videoElWithRvfc.requestVideoFrameCallback?.bind(el);
    const cancelRvfc = videoElWithRvfc.cancelVideoFrameCallback?.bind(el);

    if (requestRvfc) {
      const onFrame = (_now: number, meta: { mediaTime: number }) => {
        handleTime(meta.mediaTime);
        if (!cancelled && !el.paused && !el.ended) {
          rvfcId = requestRvfc(onFrame);
        }
      };
      rvfcId = requestRvfc(onFrame);
    } else {
      const tick = () => {
        handleTime(el.currentTime);
        if (!cancelled && !el.paused && !el.ended) {
          rafId = window.requestAnimationFrame(tick);
        }
      };
      rafId = window.requestAnimationFrame(tick);
    }

    return () => {
      cancelled = true;
      if (rvfcId && cancelRvfc) {
        cancelRvfc(rvfcId);
      }
      if (rafId) {
        window.cancelAnimationFrame(rafId);
      }
    };
  }, [isPlaying, video, fallbackToFrames, viewMode, reconstruction, setVideoFrameIndex]);

  // Fallback timer playback when browser cannot decode source video natively
  useEffect(() => {
    if (!isPlaying || !video || !fallbackToFrames || viewMode !== 'rgb') {
      return;
    }
    const intervalMs = Math.max(16, Math.round(1000 / Math.max(1, video.metadata.nominal_fps)));
    const timer = window.setInterval(() => {
      const next = activeFrameIndexRef.current + 1;
      if (next >= video.metadata.frame_count) {
        setVideoPlaying(false);
      } else {
        activeFrameIndexRef.current = next;
        setVideoFrameIndex(next);
      }
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [isPlaying, video, fallbackToFrames, viewMode, setVideoFrameIndex, setVideoPlaying]);

  useEffect(() => {
    const canvas = depthCanvasRef.current;
    if (!canvas || viewMode !== 'depth' || !activeKeyframeDepth) return;
    canvas.width = activeKeyframeDepth.width;
    canvas.height = activeKeyframeDepth.height;
    const ctx = canvas.getContext('2d');
    ctx?.drawImage(activeKeyframeDepth.canvas, 0, 0);
  }, [viewMode, activeKeyframeDepth]);

  const clientToPoints = useCallback(
    (clientX: number, clientY: number): { cssPoint: Point2D; videoPoint: Point2D } | null => {
      const frameEl = frameBoxRef.current;
      if (!frameEl || !video) return null;
      const rect = frameEl.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      const cssX = clientX - rect.left;
      const cssY = clientY - rect.top;
      return {
        cssPoint: { x: cssX, y: cssY },
        videoPoint: {
          x: (cssX / rect.width) * video.metadata.width,
          y: (cssY / rect.height) * video.metadata.height,
        },
      };
    },
    [video],
  );

  const resolveCachedFrameView = useCallback((): VideoFrameGeometryView | null => {
    if (!reconstruction) return null;
    const cacheKey = `${reconstruction.metadata.reconstruction_id}:${activeFrameIndex}:${Object.keys(keyframeGeometries).length}`;
    if (frameViewCacheRef.current.key === cacheKey) {
      return frameViewCacheRef.current.view;
    }
    const outcome = buildVideoFrameGeometryView({
      reconstruction: reconstruction.metadata,
      frameIndex: activeFrameIndex,
      keyframeGeometries,
    });
    const view = outcome.ok ? outcome.view : null;
    frameViewCacheRef.current = { key: cacheKey, view };
    return view;
  }, [reconstruction, activeFrameIndex, keyframeGeometries]);

  const handlePointerDown = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (event.button !== 0 || !video) return;
    const coords = clientToPoints(event.clientX, event.clientY);
    if (!coords) return;

    if (activeTool === 'select-surface') {
      if (isPlaying) setVideoPlaying(false);
      void selectVideoSurfaceAtPoint(coords.videoPoint);
      return;
    }

    if (!reconstruction || !activePose || activePose.provenance === 'invalid') {
      if (activePlacementId) {
        setActiveVideoPlacement(null);
      } else {
        setVideoPlaying(!isPlaying);
      }
      return;
    }

    const videoSize = { width: video.metadata.width, height: video.metadata.height };
    const activePlacement = placements.find((p) => p.id === activePlacementId) ?? null;

    const activeFrameFloat = resolveFrameFloatAtTime(
      reconstruction.metadata.poses,
      currentTimestampSec,
    );

    if (activePlacement && activePlacement.visible && !cleanPreview && !isPlaying) {
      const quad = computeVideoPlacementQuad(
        activePlacement,
        videoSize,
        activePose,
        activeFrameFloat,
      );
      if (quad) {
        const toCss = (pt: Point2D): Point2D => ({
          x: (pt.x / videoSize.width) * boxSize.width,
          y: (pt.y / videoSize.height) * boxSize.height,
        });
        const topMid = toCss(quad.topMid);
        const center = toCss(quad.center);
        const dx = topMid.x - center.x;
        const dy = topMid.y - center.y;
        const len = Math.hypot(dx, dy);
        const rotHandle: Point2D = {
          x: topMid.x + (len > 1e-3 ? dx / len : 0) * 24,
          y: topMid.y + (len > 1e-3 ? dy / len : -1) * 24,
        };

        let hitMode: DragMode | null = null;
        if (Math.hypot(coords.cssPoint.x - rotHandle.x, coords.cssPoint.y - rotHandle.y) <= 13) {
          hitMode = 'rotate';
        } else if (
          quad.corners.some((corner) => {
            const cCss = toCss(corner);
            return Math.hypot(coords.cssPoint.x - cCss.x, coords.cssPoint.y - cCss.y) <= 11;
          })
        ) {
          hitMode = 'scale';
        }

        if (hitMode) {
          event.currentTarget.setPointerCapture(event.pointerId);
          dragSessionRef.current = {
            active: true,
            mode: hitMode,
            pointerId: event.pointerId,
            initialPlacement: activePlacement,
            previewPlacement: activePlacement,
            lastVideoPoint: coords.videoPoint,
          };
          return;
        }
      }
    }

    const hitPlacement = hitTestVideoPlacements(
      placements,
      coords.videoPoint,
      videoSize,
      activePose,
      activeFrameFloat,
    );
    if (hitPlacement) {
      if (isPlaying) setVideoPlaying(false);
      setActiveVideoPlacement(hitPlacement.id);
      event.currentTarget.setPointerCapture(event.pointerId);
      dragSessionRef.current = {
        active: true,
        mode: 'move',
        pointerId: event.pointerId,
        initialPlacement: hitPlacement,
        previewPlacement: hitPlacement,
        lastVideoPoint: coords.videoPoint,
      };
      return;
    }

    if (activePlacementId) {
      setActiveVideoPlacement(null);
      return;
    }

    setVideoPlaying(!isPlaying);
  };

  const handlePointerMove = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (!video) return;
    const coords = clientToPoints(event.clientX, event.clientY);
    if (!coords) return;

    const drag = dragSessionRef.current;
    if (drag.active && drag.pointerId === event.pointerId && drag.previewPlacement && activePose) {
      const videoSize = { width: video.metadata.width, height: video.metadata.height };
      let next = drag.previewPlacement;
      if (drag.mode === 'move' && drag.lastVideoPoint) {
        next = moveVideoPlacementByImagePoints(
          next,
          drag.lastVideoPoint,
          coords.videoPoint,
          videoSize,
          activePose,
        );
      } else if (drag.mode === 'scale') {
        next = scaleVideoPlacementFromImagePoint(next, coords.videoPoint, videoSize, activePose);
      } else if (drag.mode === 'rotate') {
        next = rotateVideoPlacementFromImagePoint(next, coords.videoPoint, videoSize, activePose);
      }
      drag.previewPlacement = next;
      drag.lastVideoPoint = coords.videoPoint;

      const renderer = rendererRef.current;
      if (renderer && reconstruction) {
        renderer.syncSceneResources({
          placements: placements.map((p) => (p.id === next.id ? next : p)),
          artworks,
          keyframeGeometries,
          reconstructedMesh,
          reconstructionId: reconstruction.metadata.reconstruction_id,
        });
        renderer.renderAtPose(activePose, { occlusion, occlusionEnabled });
      }
      drawOverlay();
      return;
    }

    if (activeTool === 'select-surface' && reconstruction && !isPlaying) {
      const view = resolveCachedFrameView();
      if (view) {
        hoverPreviewRef.current = previewVideoSurfaceAtPoint({
          frameView: view,
          imagePoint: coords.videoPoint,
          videoSize: { width: video.metadata.width, height: video.metadata.height },
        });
        drawOverlay();
      }
    }
  };

  const endDrag = (event: React.PointerEvent<HTMLCanvasElement>, cancelled: boolean) => {
    const drag = dragSessionRef.current;
    if (!drag.active || drag.pointerId !== event.pointerId) return;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    const { initialPlacement, previewPlacement } = drag;
    dragSessionRef.current = {
      active: false,
      mode: 'move',
      pointerId: null,
      initialPlacement: null,
      previewPlacement: null,
      lastVideoPoint: null,
    };

    if (
      !cancelled &&
      previewPlacement &&
      initialPlacement &&
      previewPlacement !== initialPlacement
    ) {
      updateVideoPlacement(previewPlacement, true);
    } else if (rendererRef.current && reconstruction) {
      rendererRef.current.syncSceneResources({
        placements,
        artworks,
        keyframeGeometries,
        reconstructedMesh,
        reconstructionId: reconstruction.metadata.reconstruction_id,
      });
      rendererRef.current.renderAtTimestamp(currentTimestampSec, reconstruction.metadata, {
        occlusion,
        occlusionEnabled,
      });
      drawOverlay();
    }
  };

  const handlePointerLeave = () => {
    if (hoverPreviewRef.current) {
      hoverPreviewRef.current = null;
      drawOverlay();
    }
  };

  const handleDragOver = (event: React.DragEvent<HTMLCanvasElement>) => {
    if (!Array.from(event.dataTransfer.types).includes(ARTWORK_DRAG_MIME)) return;
    event.preventDefault();
    event.stopPropagation();
    event.dataTransfer.dropEffect = 'copy';
  };

  const handleDrop = (event: React.DragEvent<HTMLCanvasElement>) => {
    if (!Array.from(event.dataTransfer.types).includes(ARTWORK_DRAG_MIME)) return;
    event.preventDefault();
    event.stopPropagation();
    const artworkId = event.dataTransfer.getData(ARTWORK_DRAG_MIME);
    const coords = clientToPoints(event.clientX, event.clientY);
    if (artworkId && coords) {
      if (isPlaying) setVideoPlaying(false);
      void placeArtworkOnVideoSurface(artworkId, { imagePoint: coords.videoPoint });
    }
  };

  if (!video) return null;

  if (viewMode === 'depth') {
    return (
      <div className="video-stage">
        {activeKeyframeDepth ? (
          <div className="video-depth-stage">
            <canvas ref={depthCanvasRef} className="video-depth-canvas" />
            <div className="video-depth-badge mono">
              Keyframe #{activeKeyframeDepth.frameIndex + 1} depth ({activeKeyframeDepth.width}x
              {activeKeyframeDepth.height})
            </div>
          </div>
        ) : (
          <div className="loading-pill">
            {depthPreviewStatus === 'loading'
              ? 'Loading keyframe depth map...'
              : 'Keyframe depth map unavailable.'}
          </div>
        )}
      </div>
    );
  }

  const activePlacement = placements.find((p) => p.id === activePlacementId) ?? null;

  return (
    <div ref={stageRef} className="video-stage">
      <div
        ref={frameBoxRef}
        className="video-composition-frame"
        style={{ width: boxSize.width, height: boxSize.height }}
      >
        {fallbackToFrames ? (
          <img
            src={buildVideoFrameUrl(video.id, activeFrameIndex, video.metadata.processing_width)}
            alt={`${video.metadata.filename} frame ${activeFrameIndex + 1}`}
            className="video-stage-media"
            draggable={false}
          />
        ) : (
          <video
            ref={videoElRef}
            src={video.streamUrl}
            className="video-stage-media"
            playsInline
            muted
            preload="auto"
            onEnded={() => setVideoPlaying(false)}
            onError={() => setFallbackToFrames(true)}
          />
        )}

        <div ref={webglHostRef} className="video-webgl-host" aria-hidden="true" />

        <canvas
          ref={overlayCanvasRef}
          className={`video-overlay-canvas ${
            activeTool === 'select-surface' ? 'is-crosshair' : ''
          }`}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={(e) => endDrag(e, false)}
          onPointerCancel={(e) => endDrag(e, true)}
          onPointerLeave={handlePointerLeave}
          onDragOver={handleDragOver}
          onDrop={handleDrop}
        />

        {selectedSurface && !cleanPreview && !isPlaying && (
          <div
            className="video-surface-action-pill"
            role="region"
            aria-label="Surface selection actions"
          >
            <span className="mono">
              Surface locked ({selectedSurface.kind}, F{selectedSurface.referenceFrameIndex + 1})
            </span>
            {activeArtwork && (
              <button
                type="button"
                className="toolbar-button toolbar-button-primary"
                onClick={() =>
                  void placeArtworkOnVideoSurface(activeArtwork.id, { anchor: selectedSurface })
                }
              >
                Place {activeArtwork.name}
              </button>
            )}
            {activePlacement && (
              <button
                type="button"
                className="toolbar-button"
                onClick={() => {
                  const art = artworks.find((a) => a.id === activePlacement.artworkId);
                  if (art) {
                    updateVideoPlacement(
                      reanchorVideoPlacement(activePlacement, art, selectedSurface),
                      true,
                    );
                    clearVideoSurfaceSelection();
                  }
                }}
              >
                Move {activePlacement.label}
              </button>
            )}
            <button type="button" className="toolbar-button" onClick={clearVideoSurfaceSelection}>
              Cancel
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
