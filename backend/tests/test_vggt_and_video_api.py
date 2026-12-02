from collections.abc import Sequence
from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np

from app.appearance.result import AppearanceResult
from app.config import Settings
from app.geometry.depth import DepthMap
from app.geometry.intrinsics import CameraIntrinsics
from app.geometry.mask import ValidMask
from app.geometry.normals import NormalMap
from app.geometry.points import Points3D
from app.geometry.result import GeometryResult
from app.inference.base import InferenceModel
from app.main import create_app
from app.reconstruction.base import VideoReconstructor
from app.reconstruction.conventions import c2w_to_w2c, unproject_depth_to_world
from app.reconstruction.models import (
    KeyframeReconstructionData,
    PreprocessTransform,
    ReconstructionError,
    ReconstructionFramePose,
    VideoReconstructionMetadata,
    VideoReconstructionResult,
)
from tests.test_video_pipeline import _encode_mp4_bytes, _make_textured_frame


class _NoopGeoModel(InferenceModel[np.ndarray, GeometryResult]):
    def run(self, input_data: np.ndarray) -> GeometryResult:
        raise AssertionError("Geometry inference unused in video API test.")


class _NoopAppModel(InferenceModel[np.ndarray, AppearanceResult]):
    def run(self, input_data: np.ndarray) -> AppearanceResult:
        raise AssertionError("Appearance inference unused in video API test.")


class StubVideoReconstructor(VideoReconstructor):
    backend_name = "vggt"
    model_id = "stub/vggt"

    def __init__(self, *, available: bool = True, fail_error: str | None = None) -> None:
        self.available = available
        self.fail_error = fail_error
        self.calls = 0
        self.process_size = 518
        self.max_keyframes = 12

    def is_available(self) -> tuple[bool, str | None]:
        return (True, None) if self.available else (False, "VGGT unavailable in test.")

    def reconstruct_keyframes(
        self,
        video_id: str,
        frames: Sequence[tuple[int, float, np.ndarray]],
        *,
        reconstruction_id: str,
    ) -> VideoReconstructionResult:
        self.calls += 1
        if self.fail_error is not None:
            raise ReconstructionError(self.fail_error)

        intrinsics = CameraIntrinsics(
            np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
        )
        map_w, map_h = 48, 36
        kfs: list[KeyframeReconstructionData] = []
        poses: list[ReconstructionFramePose] = []

        for idx, (frame_idx, ts_sec, rgb) in enumerate(frames):
            c2w = np.eye(4, dtype=np.float32)
            c2w[0, 3] = idx * 0.25
            depth = np.full((map_h, map_w), 2.5, dtype=np.float32)
            conf = np.full((map_h, map_w), 0.9, dtype=np.float32)
            world = unproject_depth_to_world(depth, intrinsics, c2w)
            import cv2

            resized_rgb = cv2.resize(rgb, (map_w, map_h), interpolation=cv2.INTER_AREA)
            tf = PreprocessTransform(rgb.shape[1], rgb.shape[0], 518, 518, 0.0, 64.0, 518.0, 454.0)
            kfs.append(
                KeyframeReconstructionData(
                    frame_index=frame_idx,
                    timestamp_sec=ts_sec,
                    depth=depth,
                    confidence=conf,
                    points_world=world,
                    rgb=resized_rgb,
                    intrinsics=intrinsics,
                    camera_to_world=c2w,
                    preprocess=tf,
                )
            )
            poses.append(
                ReconstructionFramePose(
                    frame_index=frame_idx,
                    timestamp_sec=ts_sec,
                    is_keyframe=True,
                    provenance="measured",
                    camera_to_world=c2w,
                    world_to_camera=c2w_to_w2c(c2w),
                    intrinsics=intrinsics,
                    confidence=0.9,
                )
            )

        meta = VideoReconstructionMetadata(
            reconstruction_id=reconstruction_id,
            video_id=video_id,
            backend=self.backend_name,
            model_id=self.model_id,
            created_at_iso="2026-11-20T00:00:00+00:00",
            camera_convention="opencv",
            depth_convention="camera_z",
            scale_unit="arbitrary",
            point_count=0,
            map_width=map_w,
            map_height=map_h,
            keyframe_indices=tuple(k.frame_index for k in kfs),
            poses=tuple(poses),
        )
        return VideoReconstructionResult(metadata=meta, keyframes=tuple(kfs))


def _poll_job(client: TestClient, job_id: str) -> dict[str, object]:
    for _ in range(50):
        resp = client.get(f"/api/reconstructions/jobs/{job_id}")
        assert resp.status_code == 200
        payload = resp.json()
        if payload["status"] in ("completed", "failed"):
            return payload
        time.sleep(0.05)
    raise AssertionError("Reconstruction job did not finish in time.")


def test_video_import_keyframes_reconstruct_and_stream_endpoints(tmp_path: Path) -> None:
    stub = StubVideoReconstructor()
    settings = Settings(
        cache_dir=tmp_path / "geom",
        appearance_cache_dir=tmp_path / "app",
        video_cache_dir=tmp_path / "videos",
        reconstruction_cache_dir=tmp_path / "recon",
    )
    app = create_app(
        settings=settings,
        inference_model=_NoopGeoModel(),
        appearance_model=_NoopAppModel(),
        video_reconstructor=stub,
    )

    frames = [_make_textured_frame(96, 64, shift_x=i * 5) for i in range(8)]
    mp4_bytes = _encode_mp4_bytes(frames)

    with TestClient(app) as client:
        models_resp = client.get("/api/models")
        assert models_resp.status_code == 200
        assert "vggt" in models_resp.json()["video_backends"]

        imp = client.post(
            "/api/videos/import",
            files={"file": ("clip.mp4", mp4_bytes, "video/mp4")},
        )
        assert imp.status_code == 200
        vmeta = imp.json()
        vid = vmeta["video_id"]
        assert vmeta["frame_count"] == 8
        assert vmeta["width"] == 96
        assert vmeta["height"] == 64

        assert client.get(f"/api/videos/{vid}").status_code == 200
        stream_resp = client.get(f"/api/videos/{vid}/stream")
        assert stream_resp.status_code == 200
        assert len(stream_resp.content) == len(mp4_bytes)

        frame_resp = client.get(f"/api/videos/{vid}/frames/3")
        assert frame_resp.status_code == 200
        assert frame_resp.headers["content-type"] == "image/jpeg"

        assert client.get(f"/api/videos/{vid}/frames/999").status_code == 400
        assert client.get("/api/videos/not-a-valid-hex/frames/0").status_code == 400

        kf_resp = client.post(
            f"/api/videos/{vid}/keyframes/preview",
            json={"target_count": 4, "min_count": 2, "max_count": 8},
        )
        assert kf_resp.status_code == 200
        kf_payload = kf_resp.json()
        assert 2 <= len(kf_payload["selected"]) <= 4

        job_resp = client.post(
            f"/api/videos/{vid}/reconstruct",
            json={"backend": "vggt", "target_keyframes": 4, "refine_poses": False},
        )
        assert job_resp.status_code == 202
        job_id = job_resp.json()["job_id"]
        final_job = _poll_job(client, job_id)
        assert final_job["status"] == "completed"
        recon_id = final_job["reconstruction_id"]
        assert isinstance(recon_id, str)
        assert stub.calls == 1

        # Second identical reconstruction hits cache without running VGGT again
        job_resp2 = client.post(
            f"/api/videos/{vid}/reconstruct",
            json={"backend": "vggt", "target_keyframes": 4, "refine_poses": False},
        )
        assert job_resp2.status_code == 202
        final_job2 = _poll_job(client, job_resp2.json()["job_id"])
        assert final_job2["status"] == "completed"
        assert final_job2["reconstruction_id"] == recon_id
        assert stub.calls == 1

        rec_meta = client.get(f"/api/reconstructions/{recon_id}")
        assert rec_meta.status_code == 200
        rec_json = rec_meta.json()
        assert len(rec_json["poses"]) == 8
        assert rec_json["camera_convention"] == "opencv"
        assert rec_json["depth_convention"] == "camera_z"

        pts_resp = client.get(f"/api/reconstructions/{recon_id}/pointcloud/maps/points")
        assert pts_resp.status_code == 200
        assert pts_resp.headers["X-Array-Dtype"] == "float32"

        first_kf = rec_json["keyframe_indices"][0]
        kf_depth_resp = client.get(
            f"/api/reconstructions/{recon_id}/frames/{first_kf}/maps/depth"
        )
        assert kf_depth_resp.status_code == 200
        assert kf_depth_resp.headers["X-Array-Shape"] == "36,48"


class _StubMonoGeoModel(InferenceModel[np.ndarray, GeometryResult]):
    model_id = "stub/moge-3"

    def run(self, input_data: np.ndarray) -> GeometryResult:
        h, w = input_data.shape[:2]
        intr = CameraIntrinsics(
            np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
        )
        # Emit deliberately half-scale monocular depth so alignment must recover true scale ~2.0.
        uu = (np.arange(w, dtype=np.float32) + 0.5) / w
        depth = np.broadcast_to((1.15 + 0.2 * uu)[None, :], (h, w)).astype(np.float32)
        pts = intr.unproject_depth(depth)
        return GeometryResult(
            depth=DepthMap(depth),
            normals=NormalMap.from_points(pts),
            points=Points3D(pts),
            intrinsics=intr,
            mask=ValidMask(np.ones((h, w), dtype=bool)),
        )


def test_video_reconstruction_unavailable_and_job_failure_handling(tmp_path: Path) -> None:
    unavail = StubVideoReconstructor(available=False)
    settings = Settings(
        video_cache_dir=tmp_path / "videos",
        reconstruction_cache_dir=tmp_path / "recon",
    )
    app = create_app(
        settings=settings,
        inference_model=_NoopGeoModel(),
        appearance_model=_NoopAppModel(),
        video_reconstructor=unavail,
    )
    mp4_bytes = _encode_mp4_bytes([_make_textured_frame(64, 48, shift_x=i) for i in range(4)])

    with TestClient(app) as client:
        models_resp = client.get("/api/models")
        assert "vggt" in models_resp.json()["unavailable"]
        vid = client.post(
            "/api/videos/import",
            files={"file": ("clip.mp4", mp4_bytes, "video/mp4")},
        ).json()["video_id"]
        resp = client.post(f"/api/videos/{vid}/reconstruct", json={"backend": "vggt"})
        assert resp.status_code == 503

    failing = StubVideoReconstructor(available=True, fail_error="VRAM exhausted")
    app2 = create_app(
        settings=settings,
        inference_model=_NoopGeoModel(),
        appearance_model=_NoopAppModel(),
        video_reconstructor=failing,
    )
    with TestClient(app2) as client2:
        job_resp = client2.post(f"/api/videos/{vid}/reconstruct", json={"backend": "vggt"})
        assert job_resp.status_code == 202
        final = _poll_job(client2, job_resp.json()["job_id"])
        assert final["status"] == "failed"
        assert "VRAM exhausted" in str(final["error"])


def test_video_projection_alignment_depth_fusion_and_meshing_endpoints(tmp_path: Path) -> None:
    stub = StubVideoReconstructor()
    settings = Settings(
        cache_dir=tmp_path / "geom",
        appearance_cache_dir=tmp_path / "app",
        video_cache_dir=tmp_path / "videos",
        reconstruction_cache_dir=tmp_path / "recon",
    )
    app = create_app(
        settings=settings,
        inference_model=_StubMonoGeoModel(),
        appearance_model=_NoopAppModel(),
        video_reconstructor=stub,
    )
    frames = [_make_textured_frame(96, 64, shift_x=i * 4) for i in range(6)]
    mp4_bytes = _encode_mp4_bytes(frames)

    with TestClient(app) as client:
        vid = client.post(
            "/api/videos/import",
            files={"file": ("clip.mp4", mp4_bytes, "video/mp4")},
        ).json()["video_id"]

        recon_job = client.post(
            f"/api/videos/{vid}/reconstruct",
            json={"backend": "vggt", "target_keyframes": 3, "pose_mode": "slerp"},
        )
        assert recon_job.status_code == 202
        final_recon = _poll_job(client, recon_job.json()["job_id"])
        assert final_recon["status"] == "completed"
        recon_id = final_recon["reconstruction_id"]
        assert isinstance(recon_id, str)
        meta = client.get(f"/api/reconstructions/{recon_id}").json()
        assert meta["pose_mode"] == "slerp"

        # Base: Project VGGT point cloud to a frame as standard GeometryMetadata
        proj = client.post(f"/api/reconstructions/{recon_id}/frames/2/project-geometry")
        assert proj.status_code == 200
        proj_meta = proj.json()
        proj_depth = client.get(f"/api/geometry/{proj_meta['id']}/maps/depth")
        assert proj_depth.status_code == 200
        assert proj_depth.headers["X-Array-Shape"] == "64,96"

        # Fast Frame Depth: Single-frame monocular inference + RANSAC world alignment
        aligned = client.post(
            f"/api/reconstructions/{recon_id}/frames/2/align-geometry",
            json={"model": "moge-3"},
        )
        assert aligned.status_code == 200
        aligned_json = aligned.json()
        assert aligned_json["alignment"]["scale"] > 1.5
        d_bytes = client.get(f"/api/geometry/{aligned_json['id']}/maps/depth").content
        d_arr = np.frombuffer(d_bytes, dtype=np.float32)
        assert abs(float(np.median(d_arr)) - 2.5) < 0.25

        # Multi-view keyframe depth fusion job
        fuse_job = client.post(
            f"/api/reconstructions/{recon_id}/fuse-depth",
            json={
                "geometry_model": "moge-3",
                "keyframes_only": True,
                "frame_stride": 2,
                "source_views": 4,
                "min_valid_views": 1,
                "max_reproj_error_px": 2.5,
                "max_3d_dist_ratio": 0.15,
            },
        )
        assert fuse_job.status_code == 202
        final_fuse = _poll_job(client, fuse_job.json()["job_id"])
        assert final_fuse["status"] == "completed"
        fusion_id = final_fuse["fusion_id"]
        assert isinstance(fusion_id, str)

        f_meta = client.get(f"/api/reconstructions/{recon_id}/fusions/{fusion_id}")
        assert f_meta.status_code == 200
        assert f_meta.json()["point_count"] > 10
        f_pts = client.get(
            f"/api/reconstructions/{recon_id}/fusions/{fusion_id}/pointcloud/maps/points"
        )
        assert f_pts.status_code == 200

        # 3D meshing (TSDF, Screened Poisson, legacy MC) + PLY + mesh projection
        mesh_id_for_proj: str | None = None
        for method in ("tsdf_marching_cubes", "poisson", "marching_cubes"):
            m_resp = client.post(
                f"/api/reconstructions/{recon_id}/mesh",
                json={
                    "method": method,
                    "engine": "native",
                    "fusion_id": fusion_id,
                    "target_grid_dim": 28,
                },
            )
            assert m_resp.status_code == 200
            m_json = m_resp.json()
            assert m_json["vertex_count"] > 0
            assert m_json["face_count"] > 0
            mesh_id = m_json["mesh_id"]
            if method == "poisson":
                mesh_id_for_proj = str(mesh_id)
            assert (
                client.get(
                    f"/api/reconstructions/{recon_id}/meshes/{mesh_id}/maps/vertices"
                ).status_code
                == 200
            )
            ply_resp = client.get(
                f"/api/reconstructions/{recon_id}/meshes/{mesh_id}/export.ply"
            )
            assert ply_resp.status_code == 200
            assert ply_resp.content.startswith(b"ply\n")

        assert mesh_id_for_proj is not None
        proj_mesh = client.post(
            f"/api/reconstructions/{recon_id}/frames/2/project-geometry",
            json={"mesh_id": mesh_id_for_proj},
        )
        assert proj_mesh.status_code == 200
        assert proj_mesh.json()["model"] == "mesh-projection"
