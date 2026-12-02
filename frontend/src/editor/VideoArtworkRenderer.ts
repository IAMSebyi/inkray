import * as THREE from 'three';
import { clamp } from './viewportTransforms';
import { opencvPointToThreejs } from './pointCloudBuilder';
import {
  applyPoseToThreejsCamera,
  opencvMatrixToThreejs,
  resolveFrameFloatAtTime,
  resolveFramePoseAtTime,
  resolveTrackedOpenCvMatrixAtFrame,
} from '../geometry/videoCameraProjection';
import { type Artwork, rasterizeArtworkRgba, toPremultipliedRgba } from '../painting/artwork';
import {
  buildMeshOccluderGeometry,
  buildVideoOccluderGeometry,
  createVideoOccluderMaterial,
} from '../painting/videoOccluderBuilder';
import { buildVideoPlacementWorldGeometry } from '../painting/videoPlacement';
import type {
  DynamicOcclusionData,
  ReconstructionFramePose,
  VideoArtworkPlacement,
  VideoKeyframeGeometry,
  VideoPlacementTracking,
  VideoReconstructedMesh,
  VideoReconstructionMetadata,
  WorldBakedLayer,
  WorldBakedQuadLayer,
} from '../types/video';

export interface DynamicOcclusionRenderOptions {
  occlusion?: DynamicOcclusionData | null;
  occlusionEnabled?: boolean;
}

interface CachedTextureEntry {
  revisionKey: string;
  width: number;
  height: number;
  texture: THREE.DataTexture;
}

interface CachedLayerMesh {
  geometrySig: string;
  mesh: THREE.Mesh;
  geometry: THREE.BufferGeometry;
  material: THREE.ShaderMaterial;
  tracking: VideoPlacementTracking | null;
}

const LAYER_VERTEX_SHADER = `
varying vec2 vUv;
varying vec4 vClipPos;
varying float vCamZ;
void main() {
  vUv = uv;
  vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
  vCamZ = -mvPosition.z;
  vClipPos = projectionMatrix * mvPosition;
  gl_Position = vClipPos;
}
`;

const LAYER_FRAGMENT_SHADER = `
uniform sampler2D uMap;
uniform float uOpacity;
uniform float uClipUvBounds;
uniform float uAllowDynamicOcclusion;
uniform float uHasDynamicDepth;
uniform sampler2D uDynamicDepthMap;
uniform vec2 uDynamicDepthSize;
uniform float uDynamicDepthMax;

varying vec2 vUv;
varying vec4 vClipPos;
varying float vCamZ;

void sampleDepthTexel(vec2 texelCoord, out float depthVal, out float validFlag) {
  vec2 uv = (texelCoord + 0.5) / uDynamicDepthSize;
  vec4 t = texture2D(uDynamicDepthMap, uv);
  if (t.b <= 0.5) {
    depthVal = 0.0;
    validFlag = 0.0;
    return;
  }
  float q = floor(t.r * 255.0 + 0.5) * 256.0 + floor(t.g * 255.0 + 0.5);
  depthVal = (q / 65535.0) * uDynamicDepthMax;
  validFlag = depthVal > 0.0 ? 1.0 : 0.0;
}

float sampleDynamicSceneDepth(vec2 screenUv) {
  vec2 maxIdx = max(uDynamicDepthSize - 1.0, vec2(0.0));
  vec2 coord = clamp(screenUv * uDynamicDepthSize - 0.5, vec2(0.0), maxIdx);
  vec2 i0 = floor(coord);
  vec2 f = coord - i0;
  vec2 i1 = min(i0 + 1.0, maxIdx);

  float d00;
  float v00;
  float d10;
  float v10;
  float d01;
  float v01;
  float d11;
  float v11;
  sampleDepthTexel(vec2(i0.x, i0.y), d00, v00);
  sampleDepthTexel(vec2(i1.x, i0.y), d10, v10);
  sampleDepthTexel(vec2(i0.x, i1.y), d01, v01);
  sampleDepthTexel(vec2(i1.x, i1.y), d11, v11);

  float w00 = (1.0 - f.x) * (1.0 - f.y) * v00;
  float w10 = f.x * (1.0 - f.y) * v10;
  float w01 = (1.0 - f.x) * f.y * v01;
  float w11 = f.x * f.y * v11;
  float wSum = w00 + w10 + w01 + w11;
  if (wSum <= 1e-4) {
    return 0.0;
  }
  return (d00 * w00 + d10 * w10 + d01 * w01 + d11 * w11) / wSum;
}

void main() {
  if (uClipUvBounds > 0.5 && (vUv.x < 0.0 || vUv.x > 1.0 || vUv.y < 0.0 || vUv.y > 1.0)) {
    discard;
  }
  vec4 texel = texture2D(uMap, vUv);
  if (texel.a <= 0.001) {
    discard;
  }
  float occAlpha = 1.0;
  if (uHasDynamicDepth > 0.5 && uAllowDynamicOcclusion > 0.5 && vClipPos.w > 1e-5) {
    vec2 ndc = vClipPos.xy / vClipPos.w;
    vec2 screenUv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (screenUv.x >= 0.0 && screenUv.x <= 1.0 && screenUv.y >= 0.0 && screenUv.y <= 1.0) {
      float sceneZ = sampleDynamicSceneDepth(screenUv);
      if (sceneZ > 1e-4) {
        float tol = max(0.015, sceneZ * 0.03);
        occAlpha = 1.0 - smoothstep(sceneZ + tol * 0.4, sceneZ + tol * 1.4, vCamZ);
        if (occAlpha <= 0.001) {
          discard;
        }
      }
    }
  }
  gl_FragColor = texel * (uOpacity * occAlpha);
}
`;

function buildQuadWorldGeometry(layer: WorldBakedQuadLayer): THREE.BufferGeometry {
  const segs = 2;
  const cols = segs + 1;
  const rows = segs + 1;
  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);

  const hw = layer.widthWorld * 0.5;
  const hh = layer.heightWorld * 0.5;
  const cosR = Math.cos(layer.rotationRad);
  const sinR = Math.sin(layer.rotationRad);
  const surfaceBias = clamp(Math.min(hw, hh) * 0.015, 0.002, 0.012);

  for (let r = 0; r < rows; r++) {
    const tv = r / segs;
    const ly = -hh + tv * hh * 2;
    for (let c = 0; c < cols; c++) {
      const tu = c / segs;
      const lx = -hw + tu * hw * 2;
      const u = layer.offsetU + lx * cosR - ly * sinR;
      const v = layer.offsetV + lx * sinR + ly * cosR;

      const worldPt = layer.frame.localToWorld(u, v);
      const px = worldPt[0] + layer.frame.normal[0] * surfaceBias;
      const py = worldPt[1] + layer.frame.normal[1] * surfaceBias;
      const pz = worldPt[2] + layer.frame.normal[2] * surfaceBias;
      const [tx, ty, tz] = opencvPointToThreejs(px, py, pz);

      const vIdx = r * cols + c;
      positions[vIdx * 3] = tx;
      positions[vIdx * 3 + 1] = ty;
      positions[vIdx * 3 + 2] = tz;
      uvs[vIdx * 2] = tu;
      uvs[vIdx * 2 + 1] = tv;
    }
  }

  const indices: number[] = [];
  for (let r = 0; r < segs; r++) {
    for (let c = 0; c < segs; c++) {
      const a = r * cols + c;
      const b = a + 1;
      const d = (r + 1) * cols + c;
      const e = d + 1;
      indices.push(a, d, b, b, d, e);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geom.setIndex(indices);
  geom.computeBoundingSphere();
  return geom;
}

function buildPlacementGeometrySignature(placement: VideoArtworkPlacement): string {
  const a = placement.anchor;
  return [
    a.reconstructionId,
    a.referenceFrameIndex,
    a.kind,
    a.worldPosition[0].toFixed(5),
    a.worldPosition[1].toFixed(5),
    a.worldPosition[2].toFixed(5),
    a.worldNormal[0].toFixed(4),
    a.worldNormal[1].toFixed(4),
    a.worldNormal[2].toFixed(4),
    a.localOffsetU.toFixed(6),
    a.localOffsetV.toFixed(6),
    a.baseWidthWorld.toFixed(6),
    a.baseHeightWorld.toFixed(6),
    placement.scale.toFixed(6),
    placement.rotationRad.toFixed(6),
  ].join(':');
}

function estimateClipRange(keyframeGeometries: readonly VideoKeyframeGeometry[]): {
  near: number;
  far: number;
} {
  let minPositiveDepth = Infinity;
  let maxDepth = 0;

  for (const kf of keyframeGeometries) {
    const step = Math.max(1, Math.floor(kf.depth.length / 4096));
    for (let i = 0; i < kf.depth.length; i += step) {
      const d = kf.depth[i];
      if (d !== undefined && Number.isFinite(d) && d > 1e-4) {
        if (d < minPositiveDepth) minPositiveDepth = d;
        if (d > maxDepth) maxDepth = d;
      }
    }
  }

  if (!Number.isFinite(minPositiveDepth) || maxDepth <= 0) {
    return { near: 0.02, far: 250 };
  }
  return {
    near: clamp(minPositiveDepth * 0.08, 0.005, 0.25),
    far: Math.max(200, maxDepth * 4),
  };
}

function findNearestOcclusionSlice(frameIndices: readonly number[], targetFrame: number): number {
  const n = frameIndices.length;
  if (n === 0) return -1;
  const first = frameIndices[0];
  const last = frameIndices[n - 1];
  if (first === undefined || last === undefined) return -1;
  if (targetFrame <= first) return 0;
  if (targetFrame >= last) return n - 1;

  let lo = 0;
  let hi = n - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    const val = frameIndices[mid];
    if (val !== undefined && val <= targetFrame) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const fa = frameIndices[lo] ?? first;
  const fb = frameIndices[hi] ?? last;
  return Math.abs(targetFrame - fa) <= Math.abs(fb - targetFrame) ? lo : hi;
}

export class VideoArtworkRenderer {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly occluderGroup: THREE.Group;
  private readonly artworkGroup: THREE.Group;
  private readonly occluderMaterial: THREE.ShaderMaterial;
  private readonly textureCache = new Map<string, CachedTextureEntry>();
  private readonly layerCache = new Map<string, CachedLayerMesh>();
  private readonly dummyDepthTex: THREE.DataTexture;

  private dynamicDepthTex: THREE.DataTexture | null = null;
  private dynamicDepthBytes: Uint8Array | null = null;
  private dynamicDepthMetaSig: string | null = null;
  private dynamicDepthSliceSig: string | null = null;
  private hasActiveDynamicDepth = false;
  private activeDynamicDepthMax = 10.0;
  private activeDynamicDepthWidth = 1;
  private activeDynamicDepthHeight = 1;

  private occluderSig: string | null = null;
  private occluderMesh: THREE.Mesh | null = null;
  private occluderGeom: THREE.BufferGeometry | null = null;
  private hasOccluders = false;
  private clipRange = { near: 0.02, far: 250 };
  private disposed = false;

  constructor(host: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({
      alpha: true,
      antialias: true,
      premultipliedAlpha: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.domElement.className = 'video-webgl-canvas';
    host.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.02, 250);
    this.camera.matrixAutoUpdate = false;

    this.occluderGroup = new THREE.Group();
    this.occluderGroup.renderOrder = 0;
    this.artworkGroup = new THREE.Group();
    this.artworkGroup.renderOrder = 10;
    this.scene.add(this.occluderGroup, this.artworkGroup);

    this.occluderMaterial = createVideoOccluderMaterial();

    this.dummyDepthTex = new THREE.DataTexture(
      new Uint8Array([0, 0, 0, 255]),
      1,
      1,
      THREE.RGBAFormat,
      THREE.UnsignedByteType,
    );
    this.dummyDepthTex.colorSpace = THREE.NoColorSpace;
    this.dummyDepthTex.minFilter = THREE.NearestFilter;
    this.dummyDepthTex.magFilter = THREE.NearestFilter;
    this.dummyDepthTex.wrapS = THREE.ClampToEdgeWrapping;
    this.dummyDepthTex.wrapT = THREE.ClampToEdgeWrapping;
    this.dummyDepthTex.generateMipmaps = false;
    this.dummyDepthTex.flipY = false;
    this.dummyDepthTex.needsUpdate = true;
  }

  setSize(width: number, height: number): void {
    if (this.disposed) return;
    const w = Math.max(1, Math.round(width));
    const h = Math.max(1, Math.round(height));
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h, false);
  }

  hasOccluderGeometry(): boolean {
    return this.hasOccluders;
  }

  private getOrCreateTexture(
    key: string,
    revisionKey: string,
    width: number,
    height: number,
    premulProvider: () => Uint8Array,
  ): THREE.DataTexture {
    const existing = this.textureCache.get(key);
    if (
      existing &&
      existing.revisionKey === revisionKey &&
      existing.width === width &&
      existing.height === height
    ) {
      return existing.texture;
    }
    if (existing) {
      existing.texture.dispose();
    }
    const tex = new THREE.DataTexture(
      premulProvider(),
      width,
      height,
      THREE.RGBAFormat,
      THREE.UnsignedByteType,
    );
    tex.colorSpace = THREE.NoColorSpace;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.generateMipmaps = false;
    tex.flipY = false;
    tex.needsUpdate = true;
    this.textureCache.set(key, { revisionKey, width, height, texture: tex });
    return tex;
  }

  private upsertMeshEntry(params: {
    cacheId: string;
    geometrySig: string;
    buildGeometry: () => THREE.BufferGeometry;
    tex: THREE.DataTexture;
    opacity: number;
    useDepth: boolean;
    allowDynamicOcclusion: boolean;
    visible: boolean;
    renderOrder: number;
    clipUvBounds: boolean;
    tracking: VideoPlacementTracking | null;
  }): void {
    const {
      cacheId,
      geometrySig,
      buildGeometry,
      tex,
      opacity,
      useDepth,
      allowDynamicOcclusion,
      visible,
      renderOrder,
      clipUvBounds,
      tracking,
    } = params;
    const activeDynTex = this.dynamicDepthTex ?? this.dummyDepthTex;
    const existing = this.layerCache.get(cacheId);
    if (existing) {
      if (existing.geometrySig !== geometrySig) {
        existing.geometry.dispose();
        existing.geometry = buildGeometry();
        existing.mesh.geometry = existing.geometry;
        existing.geometrySig = geometrySig;
      }
      const uniforms = existing.material.uniforms;
      if (uniforms.uMap && uniforms.uMap.value !== tex) uniforms.uMap.value = tex;
      if (uniforms.uOpacity) uniforms.uOpacity.value = opacity;
      if (uniforms.uClipUvBounds) uniforms.uClipUvBounds.value = clipUvBounds ? 1.0 : 0.0;
      if (uniforms.uAllowDynamicOcclusion) {
        uniforms.uAllowDynamicOcclusion.value = allowDynamicOcclusion ? 1.0 : 0.0;
      }
      if (uniforms.uHasDynamicDepth) {
        uniforms.uHasDynamicDepth.value = this.hasActiveDynamicDepth ? 1.0 : 0.0;
      }
      if (uniforms.uDynamicDepthMap) {
        uniforms.uDynamicDepthMap.value = activeDynTex;
      }
      if (uniforms.uDynamicDepthSize) {
        (uniforms.uDynamicDepthSize.value as THREE.Vector2).set(
          this.activeDynamicDepthWidth,
          this.activeDynamicDepthHeight,
        );
      }
      if (uniforms.uDynamicDepthMax) {
        uniforms.uDynamicDepthMax.value = this.activeDynamicDepthMax;
      }
      existing.tracking = tracking;
      existing.material.depthTest = useDepth;
      existing.mesh.visible = visible;
      existing.mesh.renderOrder = renderOrder;
      return;
    }

    const geometry = buildGeometry();
    const material = new THREE.ShaderMaterial({
      vertexShader: LAYER_VERTEX_SHADER,
      fragmentShader: LAYER_FRAGMENT_SHADER,
      uniforms: {
        uMap: { value: tex },
        uOpacity: { value: opacity },
        uClipUvBounds: { value: clipUvBounds ? 1.0 : 0.0 },
        uAllowDynamicOcclusion: { value: allowDynamicOcclusion ? 1.0 : 0.0 },
        uHasDynamicDepth: { value: this.hasActiveDynamicDepth ? 1.0 : 0.0 },
        uDynamicDepthMap: { value: activeDynTex },
        uDynamicDepthSize: {
          value: new THREE.Vector2(this.activeDynamicDepthWidth, this.activeDynamicDepthHeight),
        },
        uDynamicDepthMax: { value: this.activeDynamicDepthMax },
      },
      transparent: true,
      blending: THREE.CustomBlending,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.OneMinusSrcAlphaFactor,
      blendSrcAlpha: THREE.OneFactor,
      blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
      depthTest: useDepth,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(geometry, material);
    mesh.matrixAutoUpdate = false;
    mesh.matrix.identity();
    mesh.visible = visible;
    mesh.renderOrder = renderOrder;
    this.artworkGroup.add(mesh);
    this.layerCache.set(cacheId, { geometrySig, mesh, geometry, material, tracking });
  }

  syncSceneResources(params: {
    placements: readonly VideoArtworkPlacement[];
    bakedLayers?: readonly WorldBakedLayer[];
    artworks: readonly Artwork[];
    keyframeGeometries: Record<number, VideoKeyframeGeometry>;
    reconstructedMesh?: VideoReconstructedMesh | null;
    reconstructionId: string | null;
  }): void {
    if (this.disposed) return;
    const {
      placements,
      bakedLayers = [],
      artworks,
      keyframeGeometries,
      reconstructedMesh = null,
      reconstructionId,
    } = params;

    const kfEntries = Object.values(keyframeGeometries)
      .filter((k) => !reconstructionId || k.reconstructionId === reconstructionId)
      .sort((a, b) => a.frameIndex - b.frameIndex);

    const meshSig = reconstructedMesh ? `mesh:${reconstructedMesh.meshId}` : '';
    const nextOccSig = reconstructionId
      ? `${reconstructionId}:${meshSig}:${kfEntries.map((k) => k.frameIndex).join(',')}`
      : null;

    if (nextOccSig !== this.occluderSig) {
      this.clearOccluder();
      this.occluderSig = nextOccSig;
      if (reconstructedMesh && reconstructedMesh.faceCount > 0) {
        if (kfEntries.length > 0) {
          this.clipRange = estimateClipRange(kfEntries);
        }
        const geom = buildMeshOccluderGeometry(reconstructedMesh);
        if (geom.getAttribute('position').count > 0) {
          this.occluderGeom = geom;
          this.occluderMesh = new THREE.Mesh(geom, this.occluderMaterial);
          this.occluderMesh.renderOrder = 0;
          this.occluderGroup.add(this.occluderMesh);
          this.hasOccluders = true;
        } else {
          geom.dispose();
        }
      } else if (kfEntries.length > 0) {
        this.clipRange = estimateClipRange(kfEntries);
        const geom = buildVideoOccluderGeometry(kfEntries);
        if (geom.getAttribute('position').count > 0) {
          this.occluderGeom = geom;
          this.occluderMesh = new THREE.Mesh(geom, this.occluderMaterial);
          this.occluderMesh.renderOrder = 0;
          this.occluderGroup.add(this.occluderMesh);
          this.hasOccluders = true;
        } else {
          geom.dispose();
        }
      }
    }

    const artworkById = new Map<string, Artwork>();
    for (const art of artworks) {
      artworkById.set(art.id, art);
    }

    const activeTexKeys = new Set<string>();
    const activeLayerIds = new Set<string>();
    let anyNeedsOcclusion = false;

    // 1. Render compiled world layers exported from paused still-frame PaintDocuments (bottom-to-top).
    for (let i = 0; i < bakedLayers.length; i++) {
      const layer = bakedLayers[i];
      if (!layer) continue;
      const cacheId = `baked:${layer.id}`;
      const texKey = `tex:${layer.id}`;
      activeLayerIds.add(cacheId);
      activeTexKeys.add(texKey);

      const tex = this.getOrCreateTexture(
        texKey,
        layer.revisionKey,
        layer.texWidth,
        layer.texHeight,
        () => layer.rgbaPremul,
      );
      const useDepth = this.hasOccluders && layer.occlusionEnabled;
      if (layer.visible && useDepth) {
        anyNeedsOcclusion = true;
      }

      if (layer.kind === 'quad') {
        const sig = [
          layer.revisionKey,
          layer.offsetU.toFixed(6),
          layer.offsetV.toFixed(6),
          layer.widthWorld.toFixed(6),
          layer.heightWorld.toFixed(6),
          layer.rotationRad.toFixed(6),
        ].join(':');
        this.upsertMeshEntry({
          cacheId,
          geometrySig: sig,
          buildGeometry: () => buildQuadWorldGeometry(layer),
          tex,
          opacity: layer.opacity,
          useDepth,
          allowDynamicOcclusion: layer.occlusionEnabled,
          visible: layer.visible,
          renderOrder: 10 + i,
          clipUvBounds: false,
          tracking: null,
        });
      } else {
        this.upsertMeshEntry({
          cacheId,
          geometrySig: `${layer.revisionKey}:${layer.indices.length}`,
          buildGeometry: () => {
            const g = new THREE.BufferGeometry();
            g.setAttribute('position', new THREE.BufferAttribute(layer.verticesThreejs, 3));
            g.setAttribute('uv', new THREE.BufferAttribute(layer.uvs, 2));
            g.setIndex(new THREE.BufferAttribute(layer.indices, 1));
            g.computeBoundingSphere();
            return g;
          },
          tex,
          opacity: layer.opacity,
          useDepth,
          allowDynamicOcclusion: layer.occlusionEnabled,
          visible: layer.visible,
          renderOrder: 10 + i,
          clipUvBounds: true,
          tracking: null,
        });
      }
    }

    // 2. Render direct 3D surface-anchored video placements (index 0 renders in front).
    const basePlacementOrder = 10 + bakedLayers.length;
    for (let idx = 0; idx < placements.length; idx++) {
      const pl = placements[idx];
      if (!pl) continue;
      const artwork = artworkById.get(pl.artworkId);
      if (!artwork) continue;

      const cacheId = `pl:${pl.id}`;
      const texKey = `art:${artwork.id}`;
      activeLayerIds.add(cacheId);
      activeTexKeys.add(texKey);

      const tex = this.getOrCreateTexture(
        texKey,
        `r${artwork.revision}`,
        artwork.width,
        artwork.height,
        () => toPremultipliedRgba(rasterizeArtworkRgba(artwork)),
      );
      const useDepth = this.hasOccluders && pl.anchor.occlusionEnabled;
      if (pl.visible && useDepth) {
        anyNeedsOcclusion = true;
      }

      this.upsertMeshEntry({
        cacheId,
        geometrySig: buildPlacementGeometrySignature(pl),
        buildGeometry: () => buildVideoPlacementWorldGeometry(pl),
        tex,
        opacity: pl.opacity,
        useDepth,
        allowDynamicOcclusion: pl.anchor.occlusionEnabled,
        visible: pl.visible,
        renderOrder: basePlacementOrder + (placements.length - 1 - idx),
        clipUvBounds: false,
        tracking: pl.tracking ?? null,
      });
    }

    for (const [id, entry] of this.textureCache) {
      if (!activeTexKeys.has(id)) {
        entry.texture.dispose();
        this.textureCache.delete(id);
      }
    }

    for (const [id, entry] of this.layerCache) {
      if (!activeLayerIds.has(id)) {
        this.artworkGroup.remove(entry.mesh);
        entry.geometry.dispose();
        entry.material.dispose();
        this.layerCache.delete(id);
      }
    }

    this.occluderGroup.visible = anyNeedsOcclusion;
  }

  private updateDynamicOcclusionState(
    targetFrame: number,
    options?: DynamicOcclusionRenderOptions,
  ): void {
    const occ = options?.occlusion ?? null;
    if (!options?.occlusionEnabled || !occ || occ.frameIndices.length === 0) {
      if (this.hasActiveDynamicDepth) {
        this.hasActiveDynamicDepth = false;
        this.syncDynamicUniformsOnLayers();
      }
      return;
    }

    const metaSig = `${occ.occlusionId}:${occ.width}x${occ.height}`;
    if (metaSig !== this.dynamicDepthMetaSig || !this.dynamicDepthTex || !this.dynamicDepthBytes) {
      if (this.dynamicDepthTex) {
        this.dynamicDepthTex.dispose();
      }
      this.dynamicDepthBytes = new Uint8Array(occ.width * occ.height * 4);
      const tex = new THREE.DataTexture(
        this.dynamicDepthBytes,
        occ.width,
        occ.height,
        THREE.RGBAFormat,
        THREE.UnsignedByteType,
      );
      tex.colorSpace = THREE.NoColorSpace;
      tex.minFilter = THREE.NearestFilter;
      tex.magFilter = THREE.NearestFilter;
      tex.wrapS = THREE.ClampToEdgeWrapping;
      tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.generateMipmaps = false;
      tex.flipY = false;
      this.dynamicDepthTex = tex;
      this.dynamicDepthMetaSig = metaSig;
      this.dynamicDepthSliceSig = null;
    }

    const sliceIdx = findNearestOcclusionSlice(occ.frameIndices, targetFrame);
    if (sliceIdx < 0) {
      this.hasActiveDynamicDepth = false;
      this.syncDynamicUniformsOnLayers();
      return;
    }

    const sliceSig = `${metaSig}:${sliceIdx}`;
    if (sliceSig !== this.dynamicDepthSliceSig) {
      const pixelCount = occ.width * occ.height;
      const offset = sliceIdx * pixelCount;
      const bytes = this.dynamicDepthBytes;
      const src = occ.depthsU16;
      for (let i = 0; i < pixelCount; i++) {
        const q = src[offset + i] ?? 0;
        const p = i * 4;
        bytes[p] = (q >> 8) & 0xff;
        bytes[p + 1] = q & 0xff;
        bytes[p + 2] = q > 0 ? 255 : 0;
        bytes[p + 3] = 255;
      }
      this.dynamicDepthTex.needsUpdate = true;
      this.dynamicDepthSliceSig = sliceSig;
    }

    this.hasActiveDynamicDepth = true;
    this.activeDynamicDepthWidth = occ.width;
    this.activeDynamicDepthHeight = occ.height;
    this.activeDynamicDepthMax = occ.depthMax;
    this.syncDynamicUniformsOnLayers();
  }

  private syncDynamicUniformsOnLayers(): void {
    const dynTex = this.dynamicDepthTex ?? this.dummyDepthTex;
    for (const entry of this.layerCache.values()) {
      const uniforms = entry.material.uniforms;
      if (uniforms.uHasDynamicDepth) {
        uniforms.uHasDynamicDepth.value = this.hasActiveDynamicDepth ? 1.0 : 0.0;
      }
      if (uniforms.uDynamicDepthMap) {
        uniforms.uDynamicDepthMap.value = dynTex;
      }
      if (uniforms.uDynamicDepthSize) {
        (uniforms.uDynamicDepthSize.value as THREE.Vector2).set(
          this.activeDynamicDepthWidth,
          this.activeDynamicDepthHeight,
        );
      }
      if (uniforms.uDynamicDepthMax) {
        uniforms.uDynamicDepthMax.value = this.activeDynamicDepthMax;
      }
    }
  }

  private applyTrackedMatrices(frameFloat: number): void {
    for (const entry of this.layerCache.values()) {
      if (!entry.tracking) {
        entry.mesh.matrix.identity();
        entry.mesh.matrixWorldNeedsUpdate = true;
        continue;
      }
      const mCv = resolveTrackedOpenCvMatrixAtFrame(entry.tracking, frameFloat);
      if (!mCv) {
        entry.mesh.matrix.identity();
      } else {
        entry.mesh.matrix.copy(opencvMatrixToThreejs(mCv));
      }
      entry.mesh.matrixWorldNeedsUpdate = true;
    }
  }

  renderAtPose(
    pose: ReconstructionFramePose | null,
    options?: DynamicOcclusionRenderOptions,
  ): void {
    if (this.disposed) return;
    if (!pose || pose.provenance === 'invalid') {
      this.artworkGroup.visible = false;
      this.renderer.clear();
      return;
    }
    this.artworkGroup.visible = true;
    this.applyTrackedMatrices(pose.frame_index);
    this.updateDynamicOcclusionState(pose.frame_index, options);
    applyPoseToThreejsCamera(this.camera, pose, this.clipRange.near, this.clipRange.far);
    this.renderer.render(this.scene, this.camera);
  }

  renderAtTimestamp(
    timestampSec: number,
    reconstruction: VideoReconstructionMetadata,
    options?: DynamicOcclusionRenderOptions,
  ): ReconstructionFramePose | null {
    const pose = resolveFramePoseAtTime(reconstruction.poses, timestampSec);
    if (this.disposed) return pose;
    if (!pose || pose.provenance === 'invalid') {
      this.artworkGroup.visible = false;
      this.renderer.clear();
      return pose;
    }
    const frameFloat = resolveFrameFloatAtTime(reconstruction.poses, timestampSec);
    this.artworkGroup.visible = true;
    this.applyTrackedMatrices(frameFloat);
    this.updateDynamicOcclusionState(Math.round(frameFloat), options);
    applyPoseToThreejsCamera(this.camera, pose, this.clipRange.near, this.clipRange.far);
    this.renderer.render(this.scene, this.camera);
    return pose;
  }

  private clearOccluder(): void {
    if (this.occluderMesh) {
      this.occluderGroup.remove(this.occluderMesh);
      this.occluderMesh = null;
    }
    if (this.occluderGeom) {
      this.occluderGeom.dispose();
      this.occluderGeom = null;
    }
    this.hasOccluders = false;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.clearOccluder();
    this.occluderMaterial.dispose();
    if (this.dynamicDepthTex) {
      this.dynamicDepthTex.dispose();
      this.dynamicDepthTex = null;
    }
    this.dummyDepthTex.dispose();
    for (const entry of this.layerCache.values()) {
      this.artworkGroup.remove(entry.mesh);
      entry.geometry.dispose();
      entry.material.dispose();
    }
    this.layerCache.clear();
    for (const texEntry of this.textureCache.values()) {
      texEntry.texture.dispose();
    }
    this.textureCache.clear();
    this.renderer.dispose();
    const dom = this.renderer.domElement;
    if (dom.parentNode) {
      dom.parentNode.removeChild(dom);
    }
  }
}
