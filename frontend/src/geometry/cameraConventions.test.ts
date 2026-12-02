import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import {
  buildFilteredReconstructionCloud,
  buildFrustumLineSegments,
  extractCameraPositionThreejs,
  findNearestKeyframeIndex,
  opencvC2wToThreejsMatrix,
} from './cameraConventions';

describe('cameraConventions', () => {
  it('converts OpenCV c2w into right-handed Three.js camera-to-world transform', () => {
    const yaw = 0.4;
    const c = Math.cos(yaw);
    const s = Math.sin(yaw);
    const opencvC2w = [
      [c, 0, s, 1.5],
      [0, 1, 0, -0.5],
      [-s, 0, c, 2.0],
      [0, 0, 0, 1],
    ];

    const mat = opencvC2wToThreejsMatrix(opencvC2w);
    expect(mat.determinant()).toBeCloseTo(1, 5);

    // Three.js camera looks down local -Z; world direction should match diag(1,-1,-1) * opencv +Z
    const forwardThree = new THREE.Vector3(0, 0, -1).applyMatrix4(mat);
    const posThree = extractCameraPositionThreejs(opencvC2w);
    const lookDir = forwardThree.sub(new THREE.Vector3(...posThree));
    expect(lookDir.x).toBeCloseTo(s, 5);
    expect(lookDir.y).toBeCloseTo(0, 5);
    expect(lookDir.z).toBeCloseTo(-c, 5);

    expect(posThree).toEqual([1.5, 0.5, -2.0]);
  });

  it('builds finite camera frustum line segments', () => {
    const verts = buildFrustumLineSegments(
      [
        [1, 0, 0.5],
        [0, 1, 0.5],
        [0, 0, 1],
      ],
      0.5,
    );
    expect(verts.length).toBe(60);
    for (const v of verts) {
      expect(Number.isFinite(v)).toBe(true);
    }
  });

  it('filters low-confidence points and preserves negative world_z coordinates', () => {
    const filtered = buildFilteredReconstructionCloud(
      {
        points: new Float32Array([1, 2, -3, 4, 5, 6, Number.NaN, 0, 1]),
        colors: new Uint8Array([255, 0, 0, 0, 255, 0, 0, 0, 255]),
        confidence: new Float32Array([0.8, 0.2, 0.9]),
        pointCount: 3,
      },
      0.5,
    );

    expect(filtered.pointCount).toBe(1);
    expect(Array.from(filtered.positions)).toEqual([1, -2, 3]);
    expect(filtered.colors[0]).toBeCloseTo(1, 5);
  });

  it('finds the nearest keyframe index cleanly', () => {
    expect(findNearestKeyframeIndex(4, [0, 5, 12])).toBe(5);
    expect(findNearestKeyframeIndex(0, [2, 8])).toBe(2);
    expect(findNearestKeyframeIndex(0, [])).toBeNull();
  });
});
