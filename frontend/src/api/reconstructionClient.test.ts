import { describe, expect, it } from 'vitest';
import { buildMeshPlyDownloadUrl, validateReconstructionMetadata } from './reconstructionClient';

describe('validateReconstructionMetadata', () => {
  it('accepts well-formed OpenCV reconstruction metadata including pose_mode', () => {
    const valid = validateReconstructionMetadata({
      reconstruction_id: 'abcd1234',
      video_id: 'ef567890',
      backend: 'vggt',
      model_id: 'facebook/VGGT-1B',
      created_at_iso: '2026-11-20T00:00:00Z',
      camera_convention: 'opencv',
      depth_convention: 'camera_z',
      scale_unit: 'arbitrary',
      point_count: 100,
      map_width: 320,
      map_height: 180,
      keyframe_indices: [0, 5],
      pose_mode: 'slerp',
      poses: [
        {
          frame_index: 0,
          timestamp_sec: 0,
          is_keyframe: true,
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
            [1, 0, 0.5],
            [0, 1, 0.5],
            [0, 0, 1],
          ],
          confidence: 0.9,
          tracked_inliers: 0,
          median_reprojection_error_px: null,
        },
      ],
    });
    expect(valid.reconstruction_id).toBe('abcd1234');
    expect(valid.pose_mode).toBe('slerp');
    expect(valid.poses).toHaveLength(1);
    expect(buildMeshPlyDownloadUrl('rec_1', 'mesh_2')).toBe(
      '/api/reconstructions/rec_1/meshes/mesh_2/export.ply',
    );
  });

  it('rejects incomplete or non-finite reconstruction metadata', () => {
    expect(() => validateReconstructionMetadata(null)).toThrow(/malformed/);
    expect(() =>
      validateReconstructionMetadata({
        reconstruction_id: 'a',
        video_id: 'b',
        map_width: 0,
        map_height: 10,
        keyframe_indices: [],
        poses: [],
      }),
    ).toThrow(/missing required fields/);

    expect(() =>
      validateReconstructionMetadata({
        reconstruction_id: 'a',
        video_id: 'b',
        map_width: 32,
        map_height: 32,
        keyframe_indices: [0],
        poses: [
          {
            frame_index: 0,
            timestamp_sec: 0,
            is_keyframe: true,
            provenance: 'measured',
            camera_to_world: [
              [Number.NaN, 0, 0, 0],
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
              [1, 0, 0.5],
              [0, 1, 0.5],
              [0, 0, 1],
            ],
            confidence: 0.9,
            tracked_inliers: 0,
            median_reprojection_error_px: null,
          },
        ],
      }),
    ).toThrow(/non-finite/);
  });
});
