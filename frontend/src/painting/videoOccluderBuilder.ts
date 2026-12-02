import * as THREE from 'three';
import { opencvPointToThreejs } from '../editor/pointCloudBuilder';
import type { VideoKeyframeGeometry, VideoReconstructedMesh } from '../types/video';

const MAX_OCCLUDER_KEYFRAMES = 8;

const OCCLUDER_VERTEX_SHADER = `
void main() {
  vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
  float dist = max(-mvPos.z, 0.05);
  // Push occluder vertices away from the camera by a scale-aware tolerance so supporting
  // surfaces do not self-occlude artworks while closer static foreground objects still mask them.
  float tol = max(0.045 * dist, 0.02);
  vec4 biasedMv = vec4(mvPos.xyz * ((dist + tol) / dist), 1.0);
  gl_Position = projectionMatrix * biasedMv;
}
`;

const OCCLUDER_FRAGMENT_SHADER = `
void main() {
  gl_FragColor = vec4(0.0);
}
`;

function isTriangleContinuous(
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  cx: number,
  cy: number,
  cz: number,
  da: number,
  db: number,
  dc: number,
): boolean {
  const minD = Math.min(da, db, dc);
  const maxD = Math.max(da, db, dc);
  if (minD <= 1e-4 || maxD / minD > 1.08) {
    return false;
  }
  const edgeLimit = 0.14 * minD;
  const dab = Math.hypot(ax - bx, ay - by, az - bz);
  const dbc = Math.hypot(bx - cx, by - cy, bz - cz);
  const dca = Math.hypot(cx - ax, cy - ay, cz - az);
  return dab <= edgeLimit && dbc <= edgeLimit && dca <= edgeLimit;
}

/**
 * Build a continuity-filtered depth-only static occluder geometry in Three.js world coordinates
 * from reliable keyframe reconstructions. Rejects low-confidence regions and depth jumps.
 */
export function buildVideoOccluderGeometry(
  keyframeGeometries: readonly VideoKeyframeGeometry[],
  options: { stride?: number; minConfidence?: number } = {},
): THREE.BufferGeometry {
  const stride = Math.max(1, options.stride ?? 3);
  const explicitMinConf = options.minConfidence;
  const minConfidence = explicitMinConf ?? 0.2;

  const selectedKfs =
    keyframeGeometries.length <= MAX_OCCLUDER_KEYFRAMES
      ? keyframeGeometries
      : keyframeGeometries.filter(
          (_, idx) => idx % Math.ceil(keyframeGeometries.length / MAX_OCCLUDER_KEYFRAMES) === 0,
        );

  const collectWithThreshold = (confThresh: number): number[] => {
    const out: number[] = [];

    for (const kf of selectedKfs) {
      const { width, height, depth, confidence, pointsWorld } = kf;

      const readValid = (row: number, col: number) => {
        const idx = row * width + col;
        const d = depth[idx] ?? 0;
        const c = confidence[idx] ?? 0;
        if (!Number.isFinite(d) || d <= 1e-4 || !Number.isFinite(c) || c < confThresh) {
          return null;
        }
        const b = idx * 3;
        const x = pointsWorld[b];
        const y = pointsWorld[b + 1];
        const z = pointsWorld[b + 2];
        if (
          x === undefined ||
          y === undefined ||
          z === undefined ||
          !Number.isFinite(x) ||
          !Number.isFinite(y) ||
          !Number.isFinite(z)
        ) {
          return null;
        }
        return { x, y, z, d };
      };

      for (let row = 0; row + stride < height; row += stride) {
        for (let col = 0; col + stride < width; col += stride) {
          const p00 = readValid(row, col);
          const p10 = readValid(row, col + stride);
          const p01 = readValid(row + stride, col);
          const p11 = readValid(row + stride, col + stride);

          if (
            p00 &&
            p10 &&
            p01 &&
            isTriangleContinuous(
              p00.x,
              p00.y,
              p00.z,
              p10.x,
              p10.y,
              p10.z,
              p01.x,
              p01.y,
              p01.z,
              p00.d,
              p10.d,
              p01.d,
            )
          ) {
            const [t0x, t0y, t0z] = opencvPointToThreejs(p00.x, p00.y, p00.z);
            const [t1x, t1y, t1z] = opencvPointToThreejs(p01.x, p01.y, p01.z);
            const [t2x, t2y, t2z] = opencvPointToThreejs(p10.x, p10.y, p10.z);
            out.push(t0x, t0y, t0z, t1x, t1y, t1z, t2x, t2y, t2z);
          }

          if (
            p10 &&
            p11 &&
            p01 &&
            isTriangleContinuous(
              p10.x,
              p10.y,
              p10.z,
              p11.x,
              p11.y,
              p11.z,
              p01.x,
              p01.y,
              p01.z,
              p10.d,
              p11.d,
              p01.d,
            )
          ) {
            const [t0x, t0y, t0z] = opencvPointToThreejs(p10.x, p10.y, p10.z);
            const [t1x, t1y, t1z] = opencvPointToThreejs(p01.x, p01.y, p01.z);
            const [t2x, t2y, t2z] = opencvPointToThreejs(p11.x, p11.y, p11.z);
            out.push(t0x, t0y, t0z, t1x, t1y, t1z, t2x, t2y, t2z);
          }
        }
      }
    }
    return out;
  };

  let positionsList = collectWithThreshold(minConfidence);
  if (positionsList.length === 0 && explicitMinConf === undefined) {
    positionsList = collectWithThreshold(0.0);
  }

  const geom = new THREE.BufferGeometry();
  const attr = new Float32Array(positionsList);
  geom.setAttribute('position', new THREE.BufferAttribute(attr, 3));
  if (attr.length > 0) {
    geom.computeBoundingSphere();
  }
  return geom;
}

export function buildMeshOccluderGeometry(mesh: VideoReconstructedMesh): THREE.BufferGeometry {
  const vCount = mesh.vertexCount;
  const positions = new Float32Array(vCount * 3);
  for (let i = 0; i < vCount; i++) {
    const b = i * 3;
    const [tx, ty, tz] = opencvPointToThreejs(
      mesh.vertices[b] ?? 0,
      mesh.vertices[b + 1] ?? 0,
      mesh.vertices[b + 2] ?? 0,
    );
    positions[b] = tx;
    positions[b + 1] = ty;
    positions[b + 2] = tz;
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setIndex(new THREE.BufferAttribute(mesh.faces, 1));
  if (vCount > 0) {
    geom.computeBoundingSphere();
  }
  return geom;
}

export function createVideoOccluderMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    vertexShader: OCCLUDER_VERTEX_SHADER,
    fragmentShader: OCCLUDER_FRAGMENT_SHADER,
    colorWrite: false,
    depthWrite: true,
    depthTest: true,
    side: THREE.DoubleSide,
  });
}
