import { RotateCcw } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { buildFilteredReconstructionCloud } from '../geometry/cameraConventions';
import { ImageMeshBuilder } from '../geometry/imageMeshBuilder';
import type { GeometryData } from '../types/editor';
import type {
  DepthFusionData,
  VideoReconstructedMesh,
  VideoReconstructionData,
} from '../types/video';
import { type CameraTrajectoryHandle, createCameraTrajectoryGroup } from './cameraTrajectoryGroup';
import {
  DEFAULT_POINT_BUDGET,
  buildPointCloudAttributes,
  computeInitialCameraPose,
  computePointCloudStride,
  opencvPointToThreejs,
} from './pointCloudBuilder';
import { pickPointInObject3D } from './pointCloudPicking';

interface PivotMarkerHandle {
  group: THREE.Group;
  dispose: () => void;
}

function createPivotMarker(): PivotMarkerHandle {
  const group = new THREE.Group();
  group.visible = false;
  group.renderOrder = 10;

  const sphereGeom = new THREE.SphereGeometry(0.18, 12, 10);
  const sphereMat = new THREE.MeshBasicMaterial({ color: 0xfef3c7, depthTest: false });
  const centerDot = new THREE.Mesh(sphereGeom, sphereMat);
  centerDot.renderOrder = 10;

  const axesGeom = new THREE.BufferGeometry();
  axesGeom.setAttribute(
    'position',
    new THREE.Float32BufferAttribute([-1, 0, 0, 1, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, -1, 0, 0, 1], 3),
  );
  axesGeom.setAttribute(
    'color',
    new THREE.Float32BufferAttribute(
      [
        0.94, 0.27, 0.27, 0.94, 0.27, 0.27, 0.13, 0.77, 0.37, 0.13, 0.77, 0.37, 0.23, 0.51, 0.96,
        0.23, 0.51, 0.96,
      ],
      3,
    ),
  );
  const axesMat = new THREE.LineBasicMaterial({ vertexColors: true, depthTest: false });
  const axes = new THREE.LineSegments(axesGeom, axesMat);
  axes.renderOrder = 10;

  group.add(axes, centerDot);
  return {
    group,
    dispose: () => {
      sphereGeom.dispose();
      sphereMat.dispose();
      axesGeom.dispose();
      axesMat.dispose();
    },
  };
}

interface PointCloudViewerProps {
  geometry?: GeometryData | null;
  reconstruction?: VideoReconstructionData | null;
  fusion?: DepthFusionData | null;
  reconstructedMesh?: VideoReconstructedMesh | null;
  activeFrameIndex?: number;
  mode?: ViewMode3D;
  onModeChange?: (mode: ViewMode3D) => void;
}

type DensityMode = 'auto' | 'full';
type ViewMode3D = 'points' | 'mesh';
type CloudSource = 'fused' | 'vggt';
type MeshSource = 'scene_3d' | 'frame_25d';

const DEFAULT_INTRINSICS: number[][] = [
  [1, 0, 0.5],
  [0, 1, 0.5],
  [0, 0, 1],
];

function buildReconstructedMeshGeometry(mesh: VideoReconstructedMesh): THREE.BufferGeometry {
  const vertexCount = mesh.vertexCount;
  const positions = new Float32Array(vertexCount * 3);
  const normals = new Float32Array(vertexCount * 3);
  const colors = new Float32Array(vertexCount * 3);

  for (let i = 0; i < vertexCount; i++) {
    const b = i * 3;
    const [tx, ty, tz] = opencvPointToThreejs(
      mesh.vertices[b] ?? 0,
      mesh.vertices[b + 1] ?? 0,
      mesh.vertices[b + 2] ?? 0,
    );
    positions[b] = tx;
    positions[b + 1] = ty;
    positions[b + 2] = tz;

    const [nx, ny, nz] = opencvPointToThreejs(
      mesh.normals[b] ?? 0,
      mesh.normals[b + 1] ?? 0,
      mesh.normals[b + 2] ?? 1,
    );
    normals[b] = nx;
    normals[b + 1] = ny;
    normals[b + 2] = nz;

    colors[b] = (mesh.colors[b] ?? 180) / 255;
    colors[b + 1] = (mesh.colors[b + 1] ?? 180) / 255;
    colors[b + 2] = (mesh.colors[b + 2] ?? 180) / 255;
  }

  const bufferGeom = new THREE.BufferGeometry();
  bufferGeom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  bufferGeom.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  bufferGeom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  bufferGeom.setIndex(new THREE.BufferAttribute(mesh.faces, 1));
  bufferGeom.computeBoundingSphere();
  return bufferGeom;
}

export function PointCloudViewer({
  geometry = null,
  reconstruction = null,
  fusion = null,
  reconstructedMesh = null,
  activeFrameIndex = 0,
  mode = 'points',
  onModeChange,
}: PointCloudViewerProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const materialRef = useRef<THREE.PointsMaterial | null>(null);
  const activeObjectRef = useRef<THREE.Object3D | null>(null);
  const pivotMarkerRef = useRef<PivotMarkerHandle | null>(null);
  const trajectoryRef = useRef<CameraTrajectoryHandle | null>(null);
  const scheduleRenderRef = useRef<(() => void) | null>(null);

  const sourceId =
    geometry?.metadata.id ??
    reconstructedMesh?.meshId ??
    fusion?.fusionId ??
    reconstruction?.metadata.reconstruction_id ??
    'empty';
  const [densityMode, setDensityMode] = useState<DensityMode>('auto');
  const [minConfidence, setMinConfidence] = useState<number>(0.05);
  const [cloudSource, setCloudSource] = useState<CloudSource>('fused');
  const [meshSource, setMeshSource] = useState<MeshSource>('scene_3d');
  const [wireframe, setWireframe] = useState<boolean>(false);
  const [pivotGeometryId, setPivotGeometryId] = useState<string | null>(null);
  const geometryIdRef = useRef(sourceId);
  geometryIdRef.current = sourceId;
  const hasCustomPivot = pivotGeometryId === sourceId;
  const [internalMode, setInternalMode] = useState<ViewMode3D>(mode);
  const isReconstruction = reconstruction !== null && geometry === null;
  const canToggleMeshTab = !isReconstruction || reconstructedMesh !== null;
  const viewMode3d =
    isReconstruction && reconstructedMesh === null ? 'points' : onModeChange ? mode : internalMode;
  const setViewMode3d = (next: ViewMode3D) => {
    if (!canToggleMeshTab && next === 'mesh') return;
    if (onModeChange) {
      onModeChange(next);
    } else {
      setInternalMode(next);
    }
  };
  const [pointSize, setPointSize] = useState<number>(2);
  const pointSizeRef = useRef(pointSize);
  pointSizeRef.current = pointSize;
  const activeFrameRef = useRef(activeFrameIndex);
  activeFrameRef.current = activeFrameIndex;

  const activeSceneCloud =
    fusion && (cloudSource === 'fused' || !reconstruction)
      ? fusion.pointCloud
      : (reconstruction?.pointCloud ?? null);

  const width = geometry?.metadata.inference_width ?? 0;
  const height = geometry?.metadata.inference_height ?? 0;
  const intrinsics = geometry?.metadata.intrinsics ?? DEFAULT_INTRINSICS;
  const autoStride = useMemo(
    () => (geometry ? computePointCloudStride(width, height, DEFAULT_POINT_BUDGET) : 1),
    [geometry, width, height],
  );
  const stride = densityMode === 'full' ? 1 : autoStride;

  // Keep camera bounds stable across mode/density/confidence toggles using a single initial pass.
  const sceneBounds = useMemo(() => {
    if (reconstruction && !geometry) {
      const baseCloud = fusion?.pointCloud ?? reconstruction.pointCloud;
      const base = buildFilteredReconstructionCloud(baseCloud, 0.05, reconstruction.metadata.poses);
      return {
        center: base.center,
        boundingRadius: base.boundingRadius,
        autoSample: null,
      };
    }
    if (!geometry) {
      return {
        center: [0, 0, -2] as [number, number, number],
        boundingRadius: 1,
        autoSample: null,
      };
    }
    const sample = buildPointCloudAttributes({
      points: geometry.points,
      colors: geometry.colors,
      mask: geometry.mask,
      width,
      height,
      stride: autoStride,
    });
    return {
      center: sample.center,
      boundingRadius: sample.boundingRadius,
      autoSample: sample,
    };
  }, [geometry, reconstruction, fusion, width, height, autoStride]);

  const cloudData = useMemo(() => {
    if (viewMode3d !== 'points') {
      return null;
    }
    if (reconstruction && !geometry && activeSceneCloud) {
      const filtered = buildFilteredReconstructionCloud(
        activeSceneCloud,
        minConfidence,
        reconstruction.metadata.poses,
      );
      return {
        positions: filtered.positions,
        colors: filtered.colors,
        pointCount: filtered.pointCount,
      };
    }
    if (!geometry) {
      return null;
    }
    if (stride === autoStride && sceneBounds.autoSample) {
      return sceneBounds.autoSample;
    }
    return buildPointCloudAttributes({
      points: geometry.points,
      colors: geometry.colors,
      mask: geometry.mask,
      width,
      height,
      stride,
    });
  }, [
    viewMode3d,
    reconstruction,
    activeSceneCloud,
    minConfidence,
    geometry,
    stride,
    autoStride,
    sceneBounds.autoSample,
    width,
    height,
  ]);

  const meshData = useMemo(() => {
    if (viewMode3d !== 'mesh') {
      return null;
    }
    if (reconstructedMesh !== null && (meshSource === 'scene_3d' || geometry === null)) {
      const built = buildReconstructedMeshGeometry(reconstructedMesh);
      return {
        geometry: built,
        triangleCount: reconstructedMesh.faceCount,
        isLitSceneMesh: true,
      };
    }
    if (!geometry) {
      return null;
    }
    const built = ImageMeshBuilder.build(geometry, {
      coordinateSystem: 'threejs',
      colors: geometry.colors,
      stride,
    });
    const index = built.getIndex();
    const triangleCount = index ? Math.floor(index.count / 3) : 0;
    return { geometry: built, triangleCount, isLitSceneMesh: false };
  }, [viewMode3d, geometry, stride, reconstructedMesh, meshSource]);

  useEffect(() => {
    const built = meshData?.geometry;
    return () => {
      built?.dispose();
    };
  }, [meshData]);

  const initialPose = useMemo(
    () => computeInitialCameraPose(sceneBounds.center, sceneBounds.boundingRadius, intrinsics),
    [sceneBounds.center, sceneBounds.boundingRadius, intrinsics],
  );

  const resetCamera = useCallback(() => {
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!camera || !controls) {
      return;
    }
    camera.position.set(...initialPose.position);
    camera.up.set(0, 1, 0);
    controls.target.set(...initialPose.target);
    if (pivotMarkerRef.current) {
      pivotMarkerRef.current.group.visible = false;
    }
    setPivotGeometryId(null);
    controls.update();
    scheduleRenderRef.current?.();
  }, [initialPose]);

  // Persistent WebGLRenderer + OrbitControls lifecycle (survives Points <-> Mesh and density toggles).
  useEffect(() => {
    const host = hostRef.current;
    if (!host) {
      return;
    }

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#121316');
    const hemiLight = new THREE.HemisphereLight(0xf8fafc, 0x334155, 1.15);
    const keyLight = new THREE.DirectionalLight(0xffffff, 0.85);
    keyLight.position.set(1.5, 2.5, 2.0);
    const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.35);
    fillLight.position.set(-2.0, -1.0, -1.5);
    scene.add(hemiLight, keyLight, fillLight);
    sceneRef.current = scene;

    const pivotMarker = createPivotMarker();
    scene.add(pivotMarker.group);
    pivotMarkerRef.current = pivotMarker;

    const initialWidth = Math.max(1, host.clientWidth);
    const initialHeight = Math.max(1, host.clientHeight);
    const nearClip = Math.max(0.01, sceneBounds.boundingRadius * 0.002);
    const farClip = Math.max(200, sceneBounds.boundingRadius * 20);

    const camera = new THREE.PerspectiveCamera(
      initialPose.fovDeg,
      initialWidth / initialHeight,
      nearClip,
      farClip,
    );
    camera.position.set(...initialPose.position);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(initialWidth, initialHeight, false);
    renderer.domElement.className = 'pointcloud-canvas';
    host.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(...initialPose.target);
    controls.update();
    controlsRef.current = controls;

    let rafId = 0;
    let isUpdatingControls = false;

    const scheduleRender = () => {
      if (rafId !== 0) {
        return;
      }
      rafId = window.requestAnimationFrame(() => {
        rafId = 0;
        isUpdatingControls = true;
        const moved = controls.update();
        isUpdatingControls = false;
        if (pivotMarker.group.visible) {
          const markerScale = Math.max(
            sceneBounds.boundingRadius * 0.005,
            camera.position.distanceTo(pivotMarker.group.position) * 0.02,
          );
          pivotMarker.group.scale.setScalar(markerScale);
        }
        renderer.render(scene, camera);
        if (moved) {
          scheduleRender();
        }
      });
    };
    scheduleRenderRef.current = scheduleRender;

    const handleCanvasDoubleClick = (event: MouseEvent) => {
      const targetObject = activeObjectRef.current;
      if (!targetObject) {
        return;
      }
      const rect = renderer.domElement.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) {
        return;
      }
      const ndcX = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      const ndcY = -(((event.clientY - rect.top) / rect.height) * 2 - 1);
      const hit = pickPointInObject3D({
        object: targetObject,
        camera,
        ndcX,
        ndcY,
        viewportWidth: rect.width,
        viewportHeight: rect.height,
        pointSize: pointSizeRef.current,
      });
      if (!hit) {
        return;
      }
      controls.target.copy(hit);
      pivotMarker.group.position.copy(hit);
      pivotMarker.group.visible = true;
      setPivotGeometryId(geometryIdRef.current);
      controls.update();
      scheduleRender();
    };
    renderer.domElement.addEventListener('dblclick', handleCanvasDoubleClick);

    const onControlsChange = () => {
      if (!isUpdatingControls) {
        scheduleRender();
      }
    };
    controls.addEventListener('change', onControlsChange);

    const resizeObserver = new ResizeObserver((entries) => {
      const entry = entries[0];
      const nextWidth = Math.max(1, Math.round(entry ? entry.contentRect.width : host.clientWidth));
      const nextHeight = Math.max(
        1,
        Math.round(entry ? entry.contentRect.height : host.clientHeight),
      );
      camera.aspect = nextWidth / nextHeight;
      camera.updateProjectionMatrix();
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setSize(nextWidth, nextHeight, false);
      scheduleRender();
    });
    resizeObserver.observe(host);

    scheduleRender();

    return () => {
      window.cancelAnimationFrame(rafId);
      rafId = 0;
      scheduleRenderRef.current = null;
      renderer.domElement.removeEventListener('dblclick', handleCanvasDoubleClick);
      controls.removeEventListener('change', onControlsChange);
      resizeObserver.disconnect();
      controls.dispose();
      pivotMarker.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === host) {
        host.removeChild(renderer.domElement);
      }
      sceneRef.current = null;
      cameraRef.current = null;
      controlsRef.current = null;
      materialRef.current = null;
      activeObjectRef.current = null;
      pivotMarkerRef.current = null;
    };
  }, [sceneBounds.boundingRadius, initialPose]);

  // Swap the active Points or Mesh object without recreating the WebGL context or resetting camera.
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) {
      return;
    }

    let ownedGeometry: THREE.BufferGeometry | null = null;
    let activeMaterial: THREE.Material;
    let nextObject: THREE.Object3D;

    if (viewMode3d === 'mesh' && meshData) {
      const hasVertexColors = meshData.geometry.hasAttribute('color');
      const meshMaterial = meshData.isLitSceneMesh
        ? new THREE.MeshStandardMaterial({
            vertexColors: hasVertexColors,
            color: 0xffffff,
            roughness: 0.72,
            metalness: 0.04,
            side: THREE.DoubleSide,
            wireframe,
          })
        : new THREE.MeshBasicMaterial({
            vertexColors: hasVertexColors,
            color: 0xffffff,
            side: THREE.DoubleSide,
            wireframe,
          });
      nextObject = new THREE.Mesh(meshData.geometry, meshMaterial);
      activeMaterial = meshMaterial;
      materialRef.current = null;
    } else if (cloudData) {
      const bufferGeometry = new THREE.BufferGeometry();
      bufferGeometry.setAttribute('position', new THREE.BufferAttribute(cloudData.positions, 3));
      bufferGeometry.setAttribute('color', new THREE.BufferAttribute(cloudData.colors, 3));
      bufferGeometry.computeBoundingSphere();
      ownedGeometry = bufferGeometry;

      const pointsMaterial = new THREE.PointsMaterial({
        size: pointSizeRef.current,
        sizeAttenuation: false,
        vertexColors: true,
      });
      materialRef.current = pointsMaterial;
      nextObject = new THREE.Points(bufferGeometry, pointsMaterial);
      activeMaterial = pointsMaterial;
    } else {
      return;
    }

    scene.add(nextObject);
    activeObjectRef.current = nextObject;
    scheduleRenderRef.current?.();

    return () => {
      scene.remove(nextObject);
      if (activeObjectRef.current === nextObject) {
        activeObjectRef.current = null;
      }
      ownedGeometry?.dispose();
      activeMaterial.dispose();
      if (materialRef.current === activeMaterial) {
        materialRef.current = null;
      }
    };
  }, [viewMode3d, meshData, cloudData, wireframe]);

  useEffect(() => {
    const scene = sceneRef.current;
    if (
      !scene ||
      !reconstruction ||
      (geometry && !(viewMode3d === 'mesh' && meshData?.isLitSceneMesh))
    ) {
      return;
    }
    const handle = createCameraTrajectoryGroup(
      reconstruction.metadata.poses,
      sceneBounds.boundingRadius,
      activeFrameRef.current,
    );
    scene.add(handle.group);
    trajectoryRef.current = handle;
    scheduleRenderRef.current?.();
    return () => {
      scene.remove(handle.group);
      if (trajectoryRef.current === handle) {
        trajectoryRef.current = null;
      }
      handle.dispose();
    };
  }, [reconstruction, geometry, viewMode3d, meshData?.isLitSceneMesh, sceneBounds.boundingRadius]);

  useEffect(() => {
    if (trajectoryRef.current) {
      trajectoryRef.current.updateActiveFrame(activeFrameIndex);
      scheduleRenderRef.current?.();
    }
  }, [activeFrameIndex]);

  useEffect(() => {
    if (materialRef.current && viewMode3d === 'points') {
      materialRef.current.size = pointSize;
      scheduleRenderRef.current?.();
    }
  }, [pointSize, viewMode3d]);

  return (
    <div className={`pointcloud-viewer ${reconstruction !== null ? 'is-reconstruction' : ''}`}>
      <div
        ref={hostRef}
        className="pointcloud-canvas-host"
        title="Double-click a point or surface to set the orbit origin"
      />

      <div className="pointcloud-overlay-bar">
        {canToggleMeshTab && (
          <div className="segmented-control" role="group" aria-label="3D representation">
            <button
              type="button"
              className={`view-mode-button ${viewMode3d === 'points' ? 'is-active' : ''}`}
              onClick={() => setViewMode3d('points')}
              aria-pressed={viewMode3d === 'points'}
              title="View inferred 3D points"
            >
              Points
            </button>
            <button
              type="button"
              className={`view-mode-button ${viewMode3d === 'mesh' ? 'is-active' : ''}`}
              onClick={() => setViewMode3d('mesh')}
              aria-pressed={viewMode3d === 'mesh'}
              title={
                reconstructedMesh
                  ? 'View reconstructed 3D surface mesh'
                  : 'View 2.5D discontinuity-filtered surface mesh'
              }
            >
              {reconstructedMesh && (isReconstruction || meshSource === 'scene_3d')
                ? '3D Mesh'
                : '2.5D Mesh'}
            </button>
          </div>
        )}

        {viewMode3d === 'points' && isReconstruction && fusion && (
          <div className="segmented-control" role="group" aria-label="Point cloud source">
            <button
              type="button"
              className={`view-mode-button ${cloudSource === 'fused' ? 'is-active' : ''}`}
              onClick={() => setCloudSource('fused')}
              title="Display dense multi-view fused point cloud"
            >
              Fused
            </button>
            <button
              type="button"
              className={`view-mode-button ${cloudSource === 'vggt' ? 'is-active' : ''}`}
              onClick={() => setCloudSource('vggt')}
              title="Display base keyframe point cloud"
            >
              Base
            </button>
          </div>
        )}

        {viewMode3d === 'mesh' && reconstructedMesh && geometry && (
          <div className="segmented-control" role="group" aria-label="Mesh source">
            <button
              type="button"
              className={`view-mode-button ${meshSource === 'scene_3d' ? 'is-active' : ''}`}
              onClick={() => setMeshSource('scene_3d')}
            >
              Scene 3D
            </button>
            <button
              type="button"
              className={`view-mode-button ${meshSource === 'frame_25d' ? 'is-active' : ''}`}
              onClick={() => setMeshSource('frame_25d')}
            >
              Frame 2.5D
            </button>
          </div>
        )}

        <span className="pointcloud-stat mono">
          {viewMode3d === 'mesh'
            ? `${(meshData?.triangleCount ?? 0).toLocaleString()} tris${!meshData?.isLitSceneMesh && stride > 1 ? ` (stride ${stride}x)` : ''}`
            : `${(cloudData?.pointCount ?? 0).toLocaleString()} pts${!isReconstruction && stride > 1 ? ` (stride ${stride}x)` : ''}`}
        </span>

        {viewMode3d === 'mesh' && meshData && (
          <button
            type="button"
            className={`toolbar-button ${wireframe ? 'is-active' : ''}`}
            onClick={() => setWireframe((prev) => !prev)}
            aria-pressed={wireframe}
            title="Toggle triangle wireframe overlay"
          >
            <span>Wire</span>
          </button>
        )}

        {isReconstruction && (
          <label className="pointcloud-conf-control" title="Filter 3D points below confidence">
            <span className="mono">Conf {Math.round(minConfidence * 100)}%</span>
            <input
              type="range"
              min={0}
              max={0.95}
              step={0.05}
              value={minConfidence}
              onChange={(e) => setMinConfidence(parseFloat(e.target.value))}
            />
          </label>
        )}

        {!isReconstruction && autoStride > 1 && (
          <button
            type="button"
            className="toolbar-button"
            onClick={() => setDensityMode((prev) => (prev === 'auto' ? 'full' : 'auto'))}
            title="Toggle between interactive budget and full inference resolution"
          >
            <span>{densityMode === 'full' ? 'Full Res' : 'Auto Density'}</span>
          </button>
        )}

        {viewMode3d === 'points' && (
          <div className="segmented-control" role="group" aria-label="Point size">
            <button
              type="button"
              className="toolbar-icon-button"
              onClick={() => setPointSize((s) => Math.max(1, s - 1))}
              aria-label="Decrease point size"
              title="Smaller points"
            >
              -
            </button>
            <span className="point-size-readout mono">{pointSize}px</span>
            <button
              type="button"
              className="toolbar-icon-button"
              onClick={() => setPointSize((s) => Math.min(6, s + 1))}
              aria-label="Increase point size"
              title="Larger points"
            >
              +
            </button>
          </div>
        )}

        <button
          type="button"
          className="toolbar-button"
          onClick={resetCamera}
          title="Reset 3D camera and rotation origin"
        >
          <RotateCcw size={13} strokeWidth={1.75} />
          <span>{hasCustomPivot ? 'Reset Pivot' : 'Reset Camera'}</span>
        </button>
      </div>
    </div>
  );
}
