import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { opencvPointToThreejs } from '../editor/pointCloudBuilder';
import { parseNormalizedIntrinsics } from '../geometry/geometryAccess';
import { ArtworkModel } from '../painting/artwork';
import { buildVideoOccluderGeometry } from '../painting/videoOccluderBuilder';
import {
  buildVideoPlacementWorldGeometry,
  computeVideoPlacementQuad,
  createVideoArtworkPlacement,
  hitTestVideoPlacements,
  moveVideoPlacementByImagePoints,
  rotateVideoPlacementFromImagePoint,
  scaleVideoPlacementFromImagePoint,
} from '../painting/videoPlacement';
import type {
  ReconstructionFramePose,
  VideoKeyframeGeometry,
  VideoReconstructionMetadata,
} from '../types/video';
import {
  applyPoseToThreejsCamera,
  invertRigidMatrix4,
  projectWorldPointToImage,
  resolveFramePoseAtTime,
  unprojectNormalizedUvToWorld,
} from './videoCameraProjection';
import {
  buildVideoFrameGeometryView,
  computeWorldPositionForAnchor,
  pickVideoSurfaceAnchor,
} from './videoSurfacePicking';

function makePose(
  frameIndex: number,
  timestampSec: number,
  camX: number,
  yawRad: number,
  intrinsics: number[][],
  isKeyframe: boolean,
  provenance: ReconstructionFramePose['provenance'] = isKeyframe ? 'measured' : 'tracked',
): ReconstructionFramePose {
  const c = Math.cos(yawRad);
  const s = Math.sin(yawRad);
  const c2w = [
    [c, 0, s, camX],
    [0, 1, 0, 0],
    [-s, 0, c, 0],
    [0, 0, 0, 1],
  ];
  return {
    frame_index: frameIndex,
    timestamp_sec: timestampSec,
    is_keyframe: isKeyframe,
    provenance,
    camera_to_world: c2w,
    world_to_camera: invertRigidMatrix4(c2w),
    intrinsics,
    confidence: 0.9,
    tracked_inliers: isKeyframe ? 0 : 40,
    median_reprojection_error_px: isKeyframe ? null : 0.6,
  };
}

function buildPlanarWallKeyframeGeometry(
  reconId: string,
  pose: ReconstructionFramePose,
  width: number,
  height: number,
  options: { emptyRightMarginCols?: number; pillarBlock?: boolean } = {},
): VideoKeyframeGeometry {
  const intr = parseNormalizedIntrinsics(pose.intrinsics);
  const total = width * height;
  const depth = new Float32Array(total);
  const confidence = new Float32Array(total);
  const pointsWorld = new Float32Array(total * 3);

  // World plane: z = 3.2 + 0.1 * x
  const planeNorm = [0.1, 0, -1] as const;
  const planeOrigin = [0, 0, 3.2] as const;
  const denomOrigin = planeNorm[0] * planeOrigin[0] + planeNorm[2] * planeOrigin[2];

  const cutCol = width - (options.emptyRightMarginCols ?? 0);

  for (let r = 0; r < height; r++) {
    for (let c = 0; c < width; c++) {
      const idx = r * width + c;
      if (c >= cutCol) {
        depth[idx] = 0;
        confidence[idx] = 0.05;
        continue;
      }

      const u = (c + 0.5) / width;
      const v = (r + 0.5) / height;

      const camRayX = (u - intr.cx) / intr.fx;
      const camRayY = (v - intr.cy) / intr.fy;
      const camRay = [camRayX, camRayY, 1] as const;
      const r0 = pose.camera_to_world[0];
      const r1 = pose.camera_to_world[1];
      const r2 = pose.camera_to_world[2];
      const worldRay = [
        (r0?.[0] ?? 1) * camRay[0] + (r0?.[1] ?? 0) * camRay[1] + (r0?.[2] ?? 0) * camRay[2],
        (r1?.[0] ?? 0) * camRay[0] + (r1?.[1] ?? 1) * camRay[1] + (r1?.[2] ?? 0) * camRay[2],
        (r2?.[0] ?? 0) * camRay[0] + (r2?.[1] ?? 0) * camRay[1] + (r2?.[2] ?? 1) * camRay[2],
      ] as const;
      const camCenter = [r0?.[3] ?? 0, r1?.[3] ?? 0, r2?.[3] ?? 0] as const;

      const num = denomOrigin - (planeNorm[0] * camCenter[0] + planeNorm[2] * camCenter[2]);
      const den = planeNorm[0] * worldRay[0] + planeNorm[2] * worldRay[2];
      let t = num / den;

      // Optional foreground static pillar sitting closer at z = 1.6 on the left quadrant
      if (options.pillarBlock && c >= 4 && c <= 12 && r >= 10 && r <= 30) {
        t = 1.6;
      }

      const wPt = unprojectNormalizedUvToWorld({ x: u, y: v }, t, intr, pose.camera_to_world);
      depth[idx] = t;
      confidence[idx] = 0.92;
      pointsWorld[idx * 3] = wPt[0];
      pointsWorld[idx * 3 + 1] = wPt[1];
      pointsWorld[idx * 3 + 2] = wPt[2];
    }
  }

  return {
    reconstructionId: reconId,
    frameIndex: pose.frame_index,
    width,
    height,
    depth,
    confidence,
    pointsWorld,
  };
}

describe('video camera projection, surface anchoring, and occlusion', () => {
  it('matches Three.js generalized pinhole camera projection to OpenCV intrinsics projection', () => {
    const skewedIntrinsics = [
      [1.15, 0, 0.62],
      [0, 0.85, 0.38],
      [0, 0, 1],
    ];
    const pose = makePose(0, 0, 0.45, -0.2, skewedIntrinsics, true);
    const camera = new THREE.PerspectiveCamera();
    applyPoseToThreejsCamera(camera, pose, 0.05, 100);

    const worldPt = [0.6, -0.25, 3.4] as const;
    const videoSize = { width: 800, height: 600 };
    const intr = parseNormalizedIntrinsics(skewedIntrinsics);
    const cvProj = projectWorldPointToImage(worldPt, pose.world_to_camera, intr, videoSize);
    expect(cvProj).not.toBeNull();

    const [tx, ty, tz] = opencvPointToThreejs(...worldPt);
    const ndc = new THREE.Vector3(tx, ty, tz).project(camera);
    const threePxX = (ndc.x * 0.5 + 0.5) * videoSize.width;
    const threePxY = (0.5 - ndc.y * 0.5) * videoSize.height;

    expect(threePxX).toBeCloseTo(cvProj?.point.x ?? 0, 3);
    expect(threePxY).toBeCloseTo(cvProj?.point.y ?? 0, 3);
  });

  it('keeps anchored artwork attached to world plane across keyframe and intermediate views', () => {
    const k = [
      [1.0, 0, 0.5],
      [0, 1.0, 0.5],
      [0, 0, 1],
    ];
    const pose0 = makePose(0, 0.0, 0.0, 0.0, k, true);
    const pose1 = makePose(1, 0.1, 0.35, -0.05, k, false, 'tracked');
    const pose2 = makePose(2, 0.2, 0.7, -0.1, k, true);
    const poses = [pose0, pose1, pose2];
    const reconMeta: VideoReconstructionMetadata = {
      reconstruction_id: 'rec-wall',
      video_id: 'vid-1',
      backend: 'vggt',
      model_id: 'stub',
      created_at_iso: '2026-11-20T00:00:00Z',
      camera_convention: 'opencv',
      depth_convention: 'camera_z',
      scale_unit: 'arbitrary',
      point_count: 1000,
      map_width: 48,
      map_height: 36,
      keyframe_indices: [0, 2],
      poses,
    };

    const kfGeoms: Record<number, VideoKeyframeGeometry> = {
      0: buildPlanarWallKeyframeGeometry('rec-wall', pose0, 48, 36),
      2: buildPlanarWallKeyframeGeometry('rec-wall', pose2, 48, 36),
    };

    const videoSize = { width: 640, height: 480 };
    const view0 = buildVideoFrameGeometryView({
      reconstruction: reconMeta,
      frameIndex: 0,
      keyframeGeometries: kfGeoms,
    });
    expect(view0.ok).toBe(true);
    if (!view0.ok) return;

    const pickOutcome = pickVideoSurfaceAnchor({
      reconstructionId: 'rec-wall',
      frameView: view0.view,
      imagePoint: { x: 320, y: 240 },
      videoSize,
    });
    expect(pickOutcome.ok).toBe(true);
    if (!pickOutcome.ok) return;
    expect(pickOutcome.anchor.kind).toBe('planar');

    const artwork = ArtworkModel.createBlank({ name: 'Logo', width: 200, height: 100 });
    const placement = createVideoArtworkPlacement({ artwork, anchor: pickOutcome.anchor });

    const quad0 = computeVideoPlacementQuad(placement, videoSize, pose0);
    const quad1 = computeVideoPlacementQuad(placement, videoSize, pose1);
    const quad2 = computeVideoPlacementQuad(placement, videoSize, pose2);
    expect(quad0).not.toBeNull();
    expect(quad1).not.toBeNull();
    expect(quad2).not.toBeNull();
    if (!quad0 || !quad1 || !quad2) return;

    // Camera translates right -> stationary world target shifts left in image coordinates
    expect(quad1.center.x).toBeLessThan(quad0.center.x);
    expect(quad2.center.x).toBeLessThan(quad1.center.x);

    // Three.js world mesh center converts cleanly back into frame 1 OpenCV screen position
    const threeGeom = buildVideoPlacementWorldGeometry(placement);
    const posAttr = threeGeom.getAttribute('position');
    expect(posAttr.count).toBe(9);
    const intr = parseNormalizedIntrinsics(pose1.intrinsics);
    const hitF1 = hitTestVideoPlacements([placement], quad1.center, videoSize, pose1);
    expect(hitF1?.id).toBe(placement.id);

    // Manipulate on intermediate frame 1 and check consistent update across frames 0 and 2
    const moved = moveVideoPlacementByImagePoints(
      placement,
      quad1.center,
      { x: quad1.center.x + 25, y: quad1.center.y - 10 },
      videoSize,
      pose1,
    );
    expect(moved.anchor.localOffsetU).toBeGreaterThan(0.01);
    const movedQuad = computeVideoPlacementQuad(moved, videoSize, pose1);
    expect(movedQuad).not.toBeNull();
    if (!movedQuad) return;
    const scaled = scaleVideoPlacementFromImagePoint(
      moved,
      { x: movedQuad.corners[1].x + 30, y: movedQuad.corners[1].y - 15 },
      videoSize,
      pose1,
    );
    expect(scaled.scale).toBeGreaterThan(placement.scale);
    const rotated = rotateVideoPlacementFromImagePoint(
      scaled,
      { x: movedQuad.center.x + 40, y: movedQuad.center.y },
      videoSize,
      pose1,
    );
    expect(Math.abs(rotated.rotationRad)).toBeGreaterThan(0.2);

    const movedProjF0 = projectWorldPointToImage(
      rotated.anchor.worldPosition,
      pose0.world_to_camera,
      intr,
      videoSize,
    );
    expect(movedProjF0).not.toBeNull();
    threeGeom.dispose();
  });

  it('picks non-keyframe surfaces via reprojection and rejects invalid/uncovered pixels', () => {
    const k = [
      [1.0, 0, 0.5],
      [0, 1.0, 0.5],
      [0, 0, 1],
    ];
    const pose0 = makePose(0, 0.0, 0.0, 0.0, k, true);
    const pose1 = makePose(1, 0.1, 0.12, 0.0, k, false, 'tracked');
    const pose2 = makePose(2, 0.2, 0.25, 0.0, k, true);
    const pose3 = makePose(3, 0.3, 0.4, 0.0, k, false, 'invalid');
    const poses = [pose0, pose1, pose2, pose3];
    const reconMeta: VideoReconstructionMetadata = {
      reconstruction_id: 'rec-reproj',
      video_id: 'vid-2',
      backend: 'vggt',
      model_id: 'stub',
      created_at_iso: '2026-11-20T00:00:00Z',
      camera_convention: 'opencv',
      depth_convention: 'camera_z',
      scale_unit: 'arbitrary',
      point_count: 1000,
      map_width: 48,
      map_height: 36,
      keyframe_indices: [0, 2],
      poses,
    };

    const kfGeoms: Record<number, VideoKeyframeGeometry> = {
      0: buildPlanarWallKeyframeGeometry('rec-reproj', pose0, 48, 36, {
        emptyRightMarginCols: 14,
      }),
      2: buildPlanarWallKeyframeGeometry('rec-reproj', pose2, 48, 36, {
        emptyRightMarginCols: 14,
      }),
    };

    // Frame 1 is non-keyframe: valid textured left side should succeed via reprojection
    const view1 = buildVideoFrameGeometryView({
      reconstruction: reconMeta,
      frameIndex: 1,
      keyframeGeometries: kfGeoms,
    });
    expect(view1.ok).toBe(true);
    if (!view1.ok) return;
    expect(view1.view.isDirectKeyframe).toBe(false);

    const pickValid = pickVideoSurfaceAnchor({
      reconstructionId: 'rec-reproj',
      frameView: view1.view,
      imagePoint: { x: 180, y: 240 },
      videoSize: { width: 640, height: 480 },
    });
    expect(pickValid.ok).toBe(true);

    // Right uncovered margin must reject cleanly instead of inventing an anchor
    const pickMissing = pickVideoSurfaceAnchor({
      reconstructionId: 'rec-reproj',
      frameView: view1.view,
      imagePoint: { x: 615, y: 240 },
      videoSize: { width: 640, height: 480 },
    });
    expect(pickMissing.ok).toBe(false);

    // Invalid pose frame must reject cleanly
    const viewInvalid = buildVideoFrameGeometryView({
      reconstruction: reconMeta,
      frameIndex: 3,
      keyframeGeometries: kfGeoms,
    });
    expect(viewInvalid.ok).toBe(false);

    // Temporally unrelated gap (> maxTemporalGapSec) must reject cleanly
    const viewTooFar = buildVideoFrameGeometryView({
      reconstruction: reconMeta,
      frameIndex: 1,
      keyframeGeometries: kfGeoms,
      maxTemporalGapSec: 0.01,
    });
    expect(viewTooFar.ok).toBe(false);
  });

  it('builds local curved surface patch and discontinuity-filtered static occluders', () => {
    const k = [
      [1.0, 0, 0.5],
      [0, 1.0, 0.5],
      [0, 0, 1],
    ];
    const pose0 = makePose(0, 0, 0, 0, k, true);
    const w = 48;
    const h = 36;
    const intr = parseNormalizedIntrinsics(k);

    // Curved cylindrical shell in center
    const depth = new Float32Array(w * h);
    const conf = new Float32Array(w * h).fill(0.95);
    const pts = new Float32Array(w * h * 3);
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        const idx = r * w + c;
        const u = (c + 0.5) / w;
        const v = (r + 0.5) / h;
        const rx = (u - 0.5) / intr.fx;
        const z = 2.4 - 0.9 * Math.sqrt(Math.max(0.05, 0.45 - rx * rx * 2.2));
        const worldPt = unprojectNormalizedUvToWorld(
          { x: u, y: v },
          z,
          intr,
          pose0.camera_to_world,
        );
        depth[idx] = z;
        pts[idx * 3] = worldPt[0];
        pts[idx * 3 + 1] = worldPt[1];
        pts[idx * 3 + 2] = worldPt[2];
      }
    }

    const curvedKf: VideoKeyframeGeometry = {
      reconstructionId: 'rec-curve',
      frameIndex: 0,
      width: w,
      height: h,
      depth,
      confidence: conf,
      pointsWorld: pts,
    };
    const reconMeta: VideoReconstructionMetadata = {
      reconstruction_id: 'rec-curve',
      video_id: 'vid-3',
      backend: 'vggt',
      model_id: 'stub',
      created_at_iso: '2026-11-20T00:00:00Z',
      camera_convention: 'opencv',
      depth_convention: 'camera_z',
      scale_unit: 'arbitrary',
      point_count: w * h,
      map_width: w,
      map_height: h,
      keyframe_indices: [0],
      poses: [pose0],
    };

    const view = buildVideoFrameGeometryView({
      reconstruction: reconMeta,
      frameIndex: 0,
      keyframeGeometries: { 0: curvedKf },
    });
    expect(view.ok).toBe(true);
    if (!view.ok) return;

    const pickedCurve = pickVideoSurfaceAnchor({
      reconstructionId: 'rec-curve',
      frameView: view.view,
      imagePoint: { x: 320, y: 240 },
      videoSize: { width: 640, height: 480 },
    });
    expect(pickedCurve.ok).toBe(true);
    if (!pickedCurve.ok) return;
    expect(pickedCurve.anchor.kind).toBe('curved');
    expect(pickedCurve.anchor.curvedPatch).not.toBeNull();
    const curvedPatch = pickedCurve.anchor.curvedPatch;
    if (!curvedPatch) return;

    // Curved geometry uses subdivided 12x12 grid (13x13 vertices) and curved outline polygon
    const curveArt = ArtworkModel.createBlank({ name: 'Wrap', width: 120, height: 120 });
    const curvePlacement = createVideoArtworkPlacement({
      artwork: curveArt,
      anchor: pickedCurve.anchor,
      scale: 2.8,
    });
    const curvedGeom = buildVideoPlacementWorldGeometry(curvePlacement);
    expect(curvedGeom.getAttribute('position').count).toBe(169);
    const curvedQuad = computeVideoPlacementQuad(
      curvePlacement,
      { width: 640, height: 480 },
      pose0,
    );
    expect(curvedQuad?.outlinePolygon?.length).toBe(28);
    curvedGeom.dispose();

    // Tangent continuation beyond curved patch boundaries avoids clamping edges onto one line
    const edgePt = computeWorldPositionForAnchor(pickedCurve.anchor, curvedPatch.maxU, 0).position;
    const outerPt = computeWorldPositionForAnchor(
      pickedCurve.anchor,
      curvedPatch.maxU + 0.5,
      0,
    ).position;
    expect(
      Math.hypot(outerPt[0] - edgePt[0], outerPt[1] - edgePt[1], outerPt[2] - edgePt[2]),
    ).toBeGreaterThan(0.4);

    // Occluder test: wall with foreground pillar block at z=1.6
    const pillarKf = buildPlanarWallKeyframeGeometry('rec-occ', pose0, 48, 36, {
      pillarBlock: true,
    });
    // Mark one pillar pixel low-confidence to confirm low-confidence filtering
    pillarKf.confidence[15 * 48 + 9] = 0.1;
    const occGeom = buildVideoOccluderGeometry([pillarKf], { stride: 1, minConfidence: 0.35 });
    const occAttr = occGeom.getAttribute('position');
    expect(occAttr.count).toBeGreaterThan(0);

    // Ensure no triangle bridges depth discontinuity between pillar (z=1.6) and wall (z=3.2)
    for (let t = 0; t < occAttr.count; t += 3) {
      const z0 = -occAttr.getZ(t);
      const z1 = -occAttr.getZ(t + 1);
      const z2 = -occAttr.getZ(t + 2);
      const span = Math.max(z0, z1, z2) - Math.min(z0, z1, z2);
      expect(span).toBeLessThan(0.5);
    }
    occGeom.dispose();

    // Reprojected Z-buffer must keep closer foreground depth (1.6) even when listed first
    const reprojRecon: VideoReconstructionMetadata = {
      ...reconMeta,
      reconstruction_id: 'rec-zbuf',
      keyframe_indices: [0, 2],
      poses: [
        makePose(0, 0.0, 0.0, 0.0, k, true),
        makePose(1, 0.1, 0.0, 0.0, k, false, 'tracked'),
        makePose(2, 0.2, 0.0, 0.0, k, true),
      ],
    };
    const zbufPillarKf = buildPlanarWallKeyframeGeometry('rec-zbuf', pose0, w, h, {
      pillarBlock: true,
    });
    const reprojView = buildVideoFrameGeometryView({
      reconstruction: reprojRecon,
      frameIndex: 1,
      keyframeGeometries: {
        0: zbufPillarKf,
        2: buildPlanarWallKeyframeGeometry('rec-zbuf', makePose(2, 0.2, 0.0, 0.0, k, true), w, h),
      },
    });
    expect(reprojView.ok).toBe(true);
    if (!reprojView.ok) return;
    const pillarDepthAt8_20 = reprojView.view.geometry.depth[20 * w + 8];
    expect(pillarDepthAt8_20).toBeCloseTo(1.6, 1);

    // Front-to-back hit-testing chooses [0] first when two placements overlap
    const wallPick = pickVideoSurfaceAnchor({
      reconstructionId: 'rec-zbuf',
      frameView: reprojView.view,
      imagePoint: { x: 320, y: 240 },
      videoSize: { width: 640, height: 480 },
    });
    expect(wallPick.ok).toBe(true);
    if (!wallPick.ok) return;
    const front = createVideoArtworkPlacement({
      artwork: curveArt,
      anchor: wallPick.anchor,
      label: 'Front',
    });
    const back = createVideoArtworkPlacement({
      artwork: curveArt,
      anchor: wallPick.anchor,
      label: 'Back',
    });
    expect(
      hitTestVideoPlacements([front, back], { x: 320, y: 240 }, { width: 640, height: 480 }, pose0)
        ?.id,
    ).toBe(front.id);
    expect(
      hitTestVideoPlacements(
        [{ ...front, visible: false }, back],
        { x: 320, y: 240 },
        { width: 640, height: 480 },
        pose0,
      )?.id,
    ).toBe(back.id);

    // Reject low-confidence seed click
    const lowConfKf = buildPlanarWallKeyframeGeometry('rec-lowconf', pose0, w, h);
    lowConfKf.confidence[18 * w + 24] = 0.05;
    const lowView = buildVideoFrameGeometryView({
      reconstruction: { ...reconMeta, reconstruction_id: 'rec-lowconf', poses: [pose0] },
      frameIndex: 0,
      keyframeGeometries: { 0: lowConfKf },
    });
    if (lowView.ok) {
      const rejected = pickVideoSurfaceAnchor({
        reconstructionId: 'rec-lowconf',
        frameView: lowView.view,
        imagePoint: { x: 325, y: 245 },
        videoSize: { width: 640, height: 480 },
      });
      expect(rejected.ok).toBe(false);
    }

    // SLERP trajectory check: translation + 90 deg yaw midpoint (sin(45 deg) ~ 0.7071)
    const pStart = makePose(0, 0.0, 0.0, 0.0, k, true);
    const pEnd = makePose(2, 1.0, 1.0, Math.PI * 0.5, k, true);
    const pInvalid = makePose(1, 0.5, 0.5, 0.0, k, false, 'invalid');
    const interpPose = resolveFramePoseAtTime([pStart, pEnd], 0.5);
    expect(interpPose?.camera_to_world[0]?.[3]).toBeCloseTo(0.5, 4);
    expect(interpPose?.camera_to_world[0]?.[2]).toBeCloseTo(Math.SQRT1_2, 3);
    expect(resolveFramePoseAtTime([pStart, pEnd], -0.2)).toBe(pStart);
    expect(resolveFramePoseAtTime([pStart, pEnd], 1.5)).toBe(pEnd);
    expect(resolveFramePoseAtTime([pStart, pInvalid], 0.2)?.frame_index).toBe(0);
    expect(resolveFramePoseAtTime([pStart, pInvalid], 0.4)?.provenance).toBe('invalid');
  });
});
