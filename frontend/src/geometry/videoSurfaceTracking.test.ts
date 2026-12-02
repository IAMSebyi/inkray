import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { opencvPointToThreejs } from '../editor/pointCloudBuilder';
import { ArtworkModel } from '../painting/artwork';
import {
  computeVideoPlacementQuad,
  createVideoArtworkPlacement,
  hitTestVideoPlacements,
} from '../painting/videoPlacement';
import type { ReconstructionFramePose, VideoSurfaceAnchor } from '../types/video';
import { PlaneFrame } from './planeFrame';
import {
  ndcToVideoTexUv,
  opencvMatrixToThreejs,
  resolveFrameFloatAtTime,
  resolveTrackedOpenCvMatrixAtFrame,
  transformOpenCvPoint,
} from './videoCameraProjection';

function makeIdentityPose(frameIndex: number, timestampSec: number): ReconstructionFramePose {
  return {
    frame_index: frameIndex,
    timestamp_sec: timestampSec,
    is_keyframe: frameIndex === 0,
    provenance: 'measured',
    camera_to_world: [
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ],
    world_to_camera: [
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ],
    intrinsics: [
      [1.0, 0, 0.5],
      [0, 1.0, 0.5],
      [0, 0, 1],
    ],
    confidence: 1.0,
    tracked_inliers: 100,
    median_reprojection_error_px: 0.2,
  };
}

describe('videoSurfaceTracking math and projection', () => {
  it('conjugates OpenCV 4x4 matrices into Three.js world space consistently', () => {
    const yaw = 0.42;
    const c = Math.cos(yaw);
    const s = Math.sin(yaw);
    const mCv = [
      [c, 0, s, 0.35],
      [0, 1, 0, -0.25],
      [-s, 0, c, 0.8],
      [0, 0, 0, 1],
    ];
    const pCv: [number, number, number] = [0.4, -0.7, 2.3];
    const pMovedCv = transformOpenCvPoint(pCv, mCv);
    const expectedThree = opencvPointToThreejs(pMovedCv[0], pMovedCv[1], pMovedCv[2]);

    const mThree = opencvMatrixToThreejs(mCv);
    const [tx, ty, tz] = opencvPointToThreejs(pCv[0], pCv[1], pCv[2]);
    const pThree = new THREE.Vector3(tx, ty, tz).applyMatrix4(mThree);

    expect(pThree.x).toBeCloseTo(expectedThree[0], 5);
    expect(pThree.y).toBeCloseTo(expectedThree[1], 5);
    expect(pThree.z).toBeCloseTo(expectedThree[2], 5);
  });

  it('interpolates tracked rigid transforms via quaternion SLERP and maps timestamps to frame indices', () => {
    const halfPi = Math.PI * 0.5;
    const m0 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    const m1 = [
      Math.cos(halfPi),
      -Math.sin(halfPi),
      0,
      1.0,
      Math.sin(halfPi),
      Math.cos(halfPi),
      0,
      0.0,
      0,
      0,
      1,
      0.0,
      0,
      0,
      0,
      1,
    ];
    const tracking = {
      trackId: 'trk-1',
      mode: 'dynamic_object' as const,
      trackerUsed: 'tapnextpp',
      anchorFrameIndex: 0,
      frameIndices: [0, 2],
      frameMatricesWorld: new Float32Array([...m0, ...m1]),
      confidences: [1, 1],
      meanInliers: 24,
      cached: false,
    };

    const poses = [makeIdentityPose(0, 0.0), makeIdentityPose(1, 0.5), makeIdentityPose(2, 1.0)];
    const midFrame = resolveFrameFloatAtTime(poses, 0.5);
    expect(midFrame).toBeCloseTo(1.0, 5);

    const midMat = resolveTrackedOpenCvMatrixAtFrame(tracking, midFrame);
    expect(midMat).not.toBeNull();
    expect(midMat?.[0]?.[3]).toBeCloseTo(0.5, 5);
    const sqHalf = Math.SQRT1_2;
    expect(midMat?.[0]?.[0]).toBeCloseTo(sqHalf, 4);
    expect(midMat?.[1]?.[0]).toBeCloseTo(sqHalf, 4);
  });

  it('maps WebGL NDC screen coordinates to top-down DataTexture UVs cleanly', () => {
    expect(ndcToVideoTexUv(-1, 1)).toEqual([0, 0]);
    expect(ndcToVideoTexUv(1, -1)).toEqual([1, 1]);
    expect(ndcToVideoTexUv(0, 0)).toEqual([0.5, 0.5]);
  });

  it('projects tracked placement quads and hit-tests at the tracked screen position', () => {
    const artwork = ArtworkModel.createBlank({ name: 'Test', width: 100, height: 100 });
    const frame = new PlaneFrame([0, 0, 2], [0, 0, -1], [1, 0, 0], [0, 1, 0]);
    const anchor: VideoSurfaceAnchor = {
      reconstructionId: 'rec-1',
      referenceFrameIndex: 0,
      referenceTimestampSec: 0,
      sourceImagePoint: { x: 500, y: 500 },
      worldPosition: [0, 0, 2],
      worldNormal: [0, 0, -1],
      frame,
      kind: 'planar',
      curvedPatch: null,
      rmsError: 0.001,
      confidence: 1,
      localOffsetU: 0,
      localOffsetV: 0,
      baseWidthWorld: 0.4,
      baseHeightWorld: 0.4,
      occlusionEnabled: true,
    };
    const basePlacement = createVideoArtworkPlacement({ artwork, anchor });
    const m0 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    // Translate +0.5m right (+X) at z = 2 -> normalized x shifts from 0.5 to 0.5 + 0.5/2 = 0.75 (750px).
    const m1 = [1, 0, 0, 0.5, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    const trackedPlacement = {
      ...basePlacement,
      tracking: {
        trackId: 'trk-2',
        mode: 'dynamic_object' as const,
        trackerUsed: 'lk',
        anchorFrameIndex: 0,
        frameIndices: [0, 1],
        frameMatricesWorld: new Float32Array([...m0, ...m1]),
        confidences: [1, 0.95],
        meanInliers: 20,
        cached: false,
      },
    };

    const pose1 = makeIdentityPose(1, 0.5);
    const size = { width: 1000, height: 1000 };
    const quad = computeVideoPlacementQuad(trackedPlacement, size, pose1);
    expect(quad).not.toBeNull();
    expect(quad?.center.x).toBeCloseTo(750, 1);
    expect(quad?.center.y).toBeCloseTo(500, 1);

    const hitMoved = hitTestVideoPlacements([trackedPlacement], { x: 750, y: 500 }, size, pose1);
    expect(hitMoved?.id).toBe(trackedPlacement.id);

    const hitOld = hitTestVideoPlacements([trackedPlacement], { x: 500, y: 500 }, size, pose1);
    expect(hitOld).toBeNull();
  });
});
