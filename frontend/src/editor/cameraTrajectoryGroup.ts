import * as THREE from 'three';
import {
  buildFrustumLineSegments,
  extractCameraPositionThreejs,
  opencvC2wToThreejsMatrix,
} from '../geometry/cameraConventions';
import type { ReconstructionFramePose } from '../types/video';

export interface CameraTrajectoryHandle {
  group: THREE.Group;
  updateActiveFrame: (activeFrameIndex: number) => void;
  dispose: () => void;
}

export function createCameraTrajectoryGroup(
  poses: readonly ReconstructionFramePose[],
  sceneRadius: number,
  initialActiveFrameIndex: number,
): CameraTrajectoryHandle {
  const group = new THREE.Group();
  const frustumDepth = Math.max(0.08, sceneRadius * 0.08);
  const disposables: Array<{ dispose: () => void }> = [];

  const validPoses = poses.filter((p) => p.provenance !== 'invalid');
  const poseByFrame = new Map<number, ReconstructionFramePose>();
  for (const pose of validPoses) {
    poseByFrame.set(pose.frame_index, pose);
  }

  // Camera center trajectory curve
  if (validPoses.length >= 2) {
    const pathCoords = new Float32Array(validPoses.length * 3);
    for (let i = 0; i < validPoses.length; i++) {
      const pose = validPoses[i];
      if (!pose) continue;
      const [x, y, z] = extractCameraPositionThreejs(pose.camera_to_world);
      const base = i * 3;
      pathCoords[base] = x;
      pathCoords[base + 1] = y;
      pathCoords[base + 2] = z;
    }
    const pathGeom = new THREE.BufferGeometry();
    pathGeom.setAttribute('position', new THREE.BufferAttribute(pathCoords, 3));
    const pathMat = new THREE.LineBasicMaterial({ color: 0x94a3b8 });
    const pathLine = new THREE.Line(pathGeom, pathMat);
    group.add(pathLine);
    disposables.push(pathGeom, pathMat);
  }

  // Render keyframe frustums (measured cameras) in cyan
  const keyframeMat = new THREE.LineBasicMaterial({ color: 0x38bdf8 });
  disposables.push(keyframeMat);
  for (const pose of validPoses) {
    if (!pose.is_keyframe) continue;
    const geom = new THREE.BufferGeometry();
    geom.setAttribute(
      'position',
      new THREE.BufferAttribute(buildFrustumLineSegments(pose.intrinsics, frustumDepth), 3),
    );
    const frustum = new THREE.LineSegments(geom, keyframeMat);
    frustum.applyMatrix4(opencvC2wToThreejsMatrix(pose.camera_to_world));
    group.add(frustum);
    disposables.push(geom);
  }

  // Active scrubbed frame highlight frustum in amber (slightly larger than keyframes)
  const fallbackPose = validPoses[0];
  const activeMat = new THREE.LineBasicMaterial({ color: 0xf59e0b });
  const activeGeom = new THREE.BufferGeometry();
  activeGeom.setAttribute(
    'position',
    new THREE.BufferAttribute(
      buildFrustumLineSegments(
        fallbackPose?.intrinsics ?? [
          [1, 0, 0.5],
          [0, 1, 0.5],
          [0, 0, 1],
        ],
        frustumDepth * 1.35,
      ),
      3,
    ),
  );
  const activeFrustum = new THREE.LineSegments(activeGeom, activeMat);
  activeFrustum.matrixAutoUpdate = false;
  activeFrustum.renderOrder = 6;
  group.add(activeFrustum);
  disposables.push(activeGeom, activeMat);

  const updateActiveFrame = (frameIndex: number) => {
    const pose = poseByFrame.get(frameIndex) ?? fallbackPose;
    if (!pose) {
      activeFrustum.visible = false;
      return;
    }
    activeFrustum.visible = true;
    activeFrustum.matrix.copy(opencvC2wToThreejsMatrix(pose.camera_to_world));
    activeFrustum.matrixWorldNeedsUpdate = true;
  };

  updateActiveFrame(initialActiveFrameIndex);

  return {
    group,
    updateActiveFrame,
    dispose: () => {
      for (const item of disposables) {
        item.dispose();
      }
    },
  };
}
