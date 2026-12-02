import { expect, test } from '@playwright/test';

function makeMatrixRowArray(arr: number[][]): number[][] {
  return arr;
}

function buildSyntheticKeyframeMaps(
  camX: number,
  width: number,
  height: number,
): { depth: Buffer; confidence: Buffer; points: Buffer } {
  const count = width * height;
  const depth = new Float32Array(count);
  const confidence = new Float32Array(count);
  const points = new Float32Array(count * 3);

  for (let r = 0; r < height; r++) {
    for (let c = 0; c < width; c++) {
      const idx = r * width + c;
      const u = (c + 0.5) / width;
      const v = (r + 0.5) / height;
      const z = 3.0;
      const xCam = (u - 0.5) * z;
      const yCam = (v - 0.5) * z;
      depth[idx] = z;
      confidence[idx] = 0.92;
      points[idx * 3] = camX + xCam;
      points[idx * 3 + 1] = yCam;
      points[idx * 3 + 2] = z;
    }
  }

  return {
    depth: Buffer.from(depth.buffer),
    confidence: Buffer.from(confidence.buffer),
    points: Buffer.from(points.buffer),
  };
}

test('runs video surface selection, artwork anchoring, timeline scrubbing, and controls without VGGT', async ({
  page,
}) => {
  const width = 12;
  const height = 8;
  const videoId = 'a'.repeat(64);
  const reconId = 'b'.repeat(64);
  const jobId = 'c'.repeat(32);

  const pose0 = {
    frame_index: 0,
    timestamp_sec: 0,
    is_keyframe: true,
    provenance: 'measured',
    camera_to_world: makeMatrixRowArray([
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ]),
    world_to_camera: makeMatrixRowArray([
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ]),
    intrinsics: makeMatrixRowArray([
      [1, 0, 0.5],
      [0, 1, 0.5],
      [0, 0, 1],
    ]),
    confidence: 0.92,
    tracked_inliers: 0,
    median_reprojection_error_px: null,
  };

  const pose1 = {
    ...pose0,
    frame_index: 1,
    timestamp_sec: 0.25,
    is_keyframe: false,
    provenance: 'tracked',
    camera_to_world: makeMatrixRowArray([
      [1, 0, 0, 0.2],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ]),
    world_to_camera: makeMatrixRowArray([
      [1, 0, 0, -0.2],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ]),
    tracked_inliers: 36,
    median_reprojection_error_px: 0.4,
  };

  const pose2 = {
    ...pose0,
    frame_index: 2,
    timestamp_sec: 0.5,
    is_keyframe: true,
    camera_to_world: makeMatrixRowArray([
      [1, 0, 0, 0.4],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ]),
    world_to_camera: makeMatrixRowArray([
      [1, 0, 0, -0.4],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ]),
  };

  const kf0Maps = buildSyntheticKeyframeMaps(0, width, height);
  const kf2Maps = buildSyntheticKeyframeMaps(0.4, width, height);

  await page.route('**/api/models', (route) =>
    route.fulfill({
      json: { default_geometry: 'depth-pro', unavailable: {}, video_backends: ['vggt'] },
    }),
  );

  await page.route('**/api/videos/**', async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname.endsWith('/import')) {
      await route.fulfill({
        json: {
          video_id: videoId,
          filename: 'scene.mp4',
          mime_type: 'video/mp4',
          container_format: 'mov',
          codec_name: 'h264',
          width: 320,
          height: 240,
          processing_width: 320,
          processing_height: 240,
          rotation_deg: 0,
          duration_sec: 0.75,
          nominal_fps: 4,
          is_vfr: false,
          frame_count: 3,
          file_size_bytes: 4096,
          frames: [
            { index: 0, timestamp_sec: 0, pts: 0, duration_sec: 0.25, is_keyframe: true },
            { index: 1, timestamp_sec: 0.25, pts: 1, duration_sec: 0.25, is_keyframe: false },
            { index: 2, timestamp_sec: 0.5, pts: 2, duration_sec: 0.25, is_keyframe: true },
          ],
        },
      });
      return;
    }
    if (url.pathname.endsWith('/keyframes/preview')) {
      await route.fulfill({
        json: {
          selected: [
            {
              frame_index: 0,
              timestamp_sec: 0,
              sharpness: 120,
              motion_score: 0,
              visual_change: 0,
              score: 1,
              reason: 'anchor_start',
            },
            {
              frame_index: 2,
              timestamp_sec: 0.5,
              sharpness: 118,
              motion_score: 0.05,
              visual_change: 0.2,
              score: 0.95,
              reason: 'anchor_end',
            },
          ],
          is_static_scene: false,
          analyzed_frame_count: 3,
        },
      });
      return;
    }
    if (url.pathname.endsWith('/reconstruct')) {
      await route.fulfill({
        status: 202,
        json: {
          job_id: jobId,
          video_id: videoId,
          backend: 'vggt',
          status: 'queued',
          progress: 0,
          stage: 'queued',
          error: null,
          reconstruction_id: null,
          created_at_iso: '2026-11-20T00:00:00Z',
          updated_at_iso: '2026-11-20T00:00:00Z',
        },
      });
      return;
    }
    if (url.pathname.endsWith('/stream')) {
      // Force browser video fallback to JPEG/PNG frame endpoint for deterministic headless tests
      await route.abort();
      return;
    }
    if (url.pathname.includes('/frames/')) {
      await route.fulfill({
        status: 200,
        contentType: 'image/png',
        body: Buffer.from(
          'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
          'base64',
        ),
      });
      return;
    }
    await route.abort();
  });

  await page.route('**/api/reconstructions/**', async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname.endsWith(`/jobs/${jobId}`)) {
      await route.fulfill({
        json: {
          job_id: jobId,
          video_id: videoId,
          backend: 'vggt',
          status: 'completed',
          progress: 1,
          stage: 'completed',
          error: null,
          reconstruction_id: reconId,
          created_at_iso: '2026-11-20T00:00:00Z',
          updated_at_iso: '2026-11-20T00:00:00Z',
        },
      });
      return;
    }
    if (url.pathname === `/api/reconstructions/${reconId}`) {
      await route.fulfill({
        json: {
          reconstruction_id: reconId,
          video_id: videoId,
          backend: 'vggt',
          model_id: 'stub/vggt',
          created_at_iso: '2026-11-20T00:00:00Z',
          camera_convention: 'opencv',
          depth_convention: 'camera_z',
          scale_unit: 'arbitrary',
          point_count: 2,
          map_width: width,
          map_height: height,
          keyframe_indices: [0, 2],
          poses: [pose0, pose1, pose2],
        },
      });
      return;
    }
    if (url.pathname.endsWith('/pointcloud/maps/points')) {
      await route.fulfill({
        status: 200,
        contentType: 'application/octet-stream',
        body: Buffer.from(new Float32Array([0, 0, 3, 0.2, 0, 3]).buffer),
      });
      return;
    }
    if (url.pathname.endsWith('/pointcloud/maps/colors')) {
      await route.fulfill({
        status: 200,
        contentType: 'application/octet-stream',
        body: Buffer.from(new Uint8Array([255, 255, 255, 255, 255, 255]).buffer),
      });
      return;
    }
    if (url.pathname.endsWith('/pointcloud/maps/confidence')) {
      await route.fulfill({
        status: 200,
        contentType: 'application/octet-stream',
        body: Buffer.from(new Float32Array([0.9, 0.9]).buffer),
      });
      return;
    }
    if (url.pathname.includes('/frames/0/maps/')) {
      const kind = url.pathname.split('/').pop() as 'depth' | 'confidence' | 'points';
      await route.fulfill({
        status: 200,
        contentType: 'application/octet-stream',
        body: kf0Maps[kind],
      });
      return;
    }
    if (url.pathname.includes('/frames/2/maps/')) {
      const kind = url.pathname.split('/').pop() as 'depth' | 'confidence' | 'points';
      await route.fulfill({
        status: 200,
        contentType: 'application/octet-stream',
        body: kf2Maps[kind],
      });
      return;
    }
    await route.abort();
  });

  await page.goto('/');
  await page.locator('input[accept*="video/mp4"]').setInputFiles({
    name: 'scene.mp4',
    mimeType: 'video/mp4',
    buffer: Buffer.from('synthetic-mp4'),
  });

  await expect(page.getByText('scene.mp4', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Run VGGT Reconstruction' }).click();
  const selectSurfaceButton = page.getByRole('button', { name: 'Select Surface (S)' });
  await expect(selectSurfaceButton).toBeEnabled();

  // Create artwork canvas and place back onto selected surface
  await page.getByRole('button', { name: 'New Canvas' }).click();
  await page.getByRole('button', { name: 'Return to Video' }).click();

  await expect(page.getByText('Loading keyframe depth maps for surface picking...')).toBeHidden();
  await selectSurfaceButton.click();
  const overlayCanvas = page.locator('.video-overlay-canvas');
  await expect(overlayCanvas).toBeVisible();
  const box = await overlayCanvas.boundingBox();
  if (!box) throw new Error('Video overlay canvas missing');
  await page.mouse.click(box.x + box.width * 0.5, box.y + box.height * 0.5);

  await expect(page.getByText(/Surface anchored/i)).toBeVisible();
  await page.getByRole('button', { name: /Place Artwork 1/i }).first().click();

  // Artwork appears cleanly in Scene Objects and inspector controls are visible
  await expect(page.getByLabel('Placed video artworks')).toContainText('Artwork 1 #1');
  await expect(page.getByRole('checkbox', { name: 'Static depth occlusion' })).toBeChecked();

  // Scrub timeline forward onto intermediate frame 2 and verify placement stays active
  await page.getByRole('button', { name: 'Next frame' }).click();
  await expect(page.locator('.video-time-readout')).toContainText('F2/3');
  await expect(page.getByLabel('Placed video artworks')).toContainText('Artwork 1 #1');
});
