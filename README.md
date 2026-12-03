# Inkray

> **Paint beyond pixels.**

Inkray is an open-source, geometry- and lighting-aware photo and video scene editor inspired by Adobe's Project Deep Brush. Instead of editing images solely in flat screen coordinates, Inkray reconstructs 3D geometry and intrinsic lighting layers once per photograph, then runs real-time perspective painting, curved-surface artwork wrapping, layered object compositing, foreground occlusion, and illumination-aware shading directly on the GPU.

Inkray also includes an **experimental multi-view 3D video reconstruction and video inpainting workspace** for anchoring brushstrokes and artwork in 3D space across camera motion.

> [!NOTE]
> **Experimental Video Editing:** Video inpainting, multi-view camera tracking, depth fusion, 3D meshing, rigid-object tracking, and dynamic foreground occlusions are experimental and still under active development. Results can vary with camera motion, texture, lighting shifts, GPU VRAM, and external weight setup. Single-image 3D editing (`Photo` workspace) is the primary stable workflow.

![Surface-aware painting and artwork placement in Inkray](assets/inkray-demo.gif)

*Demo recorded in Inkray v0.1 (single-image 3D painting, curved wrapping, and relighting).*

---

## Contents

- [Capabilities](#capabilities)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Backend Configuration](#backend-configuration)
- [Inference Models](#inference-models)
- [Workflow & Shortcuts](#workflow--shortcuts)
- [API Endpoints](#api-endpoints)
- [Development & Verification](#development--verification)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License & Model Attribution](#license--model-attribution)

---

## Capabilities

- **Automatic 3D Surface-Aware Painting:** Pick **Brush** (`B`) or **Eraser** (`E`) and paint directly on photographs using deterministic local PCA planar projection, curved intrinsic geodesic projection, or clean 2D fallback without manual plane selection.
- **Layered Objects & Artwork Canvas:** Group strokes into **Brush Objects**, draw or import transparent PNG/JPEG **Artworks**, wrap them onto curved or planar surfaces with **Foreground Occlusion**, and drag rows in **Scene Objects** to control z-priority.
- **Lighting-Aware Compositing:** Paint in GPU-accelerated **Flat**, **Shading**, or **Texture** modes using `Albedo`, `Shading`, and `Residual` layers, plus full-resolution PNG export, depth comparisons (**Diff**), **Final View** (`P`), and 3D point/mesh inspection.
- **Experimental 3D Video Reconstruction & Tracking:** Four camera reconstruction backends (`vggt`, public no-login `vggt-nc`, commercial-safe `vipe`, and BSD `colmap`), `SL(4)` / `Sim(3)` submap BA, bounded-memory Lucas-Kanade / PnP tracking, multi-view depth fusion, Screened Poisson / TSDF meshing (`.ply`), rigid object tracking (`TAPNext++` / LK), and dynamic per-frame occlusions.

---

## Architecture

Inkray splits heavy ML inference from interactive editing so painting, surface unwrapping, transforms, and compositing run interactively in the browser without per-frame server roundtrips:

```mermaid
flowchart LR
  User["User Viewport<br/>(React + Canvas / WebGL2)"] -->|"POST /api/geometry/infer<br/>POST /api/videos/import"| API["FastAPI Backend"]
  API -->|"Geometry / Video / Recon"| Cache["Disk Cache<br/>(.npz + JSON metadata)"]
  Cache -->|"Depth, Points, Normals, Poses, Meshes"| User
  User -->|"Planar / Geodesic / Intrinsic UV<br/>Layered Compositing Shader"| GPU["Three.js WebGL2 Renderer<br/>& Full-Res Export"]
```

- **Backend (`backend/`):** FastAPI inference and reconstruction service with PyAV streaming video ingestion, SHA-256 disk caches, background job runner, and optional CUDA offloading.
- **Frontend (`frontend/`):** React 19 + strict TypeScript + Vite + Three.js application with decoupled geometry and shader compositing inside `src/geometry/` and `src/painting/`.

---

## Quick Start

**Prerequisites:** Linux, Windows, or macOS (Apple Silicon), Python 3.10+, Node.js 20+ (CI uses Node 22), and a WebGL2 browser (NVIDIA GPU recommended on Linux/Windows).

```bash
# 1. Start the backend (on Windows PowerShell activate with .\.venv\Scripts\Activate.ps1)
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```bash
# 2. Start the frontend (in a second terminal)
cd frontend
npm install
npm run dev
```

Vite serves the editor at `http://127.0.0.1:5173` and proxies `/api/*` requests to `http://127.0.0.1:8000`. The base install includes **Depth Pro**, **Marigold Normals v1.1**, **Marigold IID Lighting**, and **native 3D meshing**.

<details>
<summary><strong>Optional CUDA &amp; video extras installation</strong></summary>

Install matching CUDA `torch` and `torchvision` wheels via the [PyTorch installer](https://pytorch.org/get-started/locally/) before adding extras in the same environment:

```bash
# Single-image MoGe-3 (Linux/Windows CUDA; on Windows also install triton-windows)
python -m pip install -e ".[moge]"

# Video reconstruction & tracking extras
python -m pip install -e ".[vggt,colmap]"
python -m pip install -e ".[tapnext]"       # Google TAPNext++ point tracker
```

</details>

---

## Backend Configuration

All runtime options live in `backend/app/config.py`. For video upload and keyframe caps, `0` removes the hard limit (default).

<details>
<summary><strong>Single-Image &amp; Runtime Environment Variables</strong></summary>

| Variable | Default | Description |
| --- | --- | --- |
| `INKRAY_MOGE_MODEL_ID` | `Ruicheng/moge-3-vitl` | Hugging Face MoGe-3 checkpoint ID |
| `INKRAY_APPEARANCE_MODEL_ID` | `prs-eth/marigold-iid-lighting-v1-1` | Hugging Face Marigold IID Lighting checkpoint ID |
| `INKRAY_NORMALS_MODEL_ID` | `prs-eth/marigold-normals-v1-1` | Hugging Face Marigold Normals checkpoint ID |
| `INKRAY_DEVICE` | `auto` | `auto`, `cuda`, or `cpu` |
| `INKRAY_MAX_UPLOAD_BYTES` | `33554432` | Maximum uploaded image size in bytes (32 MiB) |
| `INKRAY_MAX_IMAGE_PIXELS` | `64000000` | Maximum source image pixel count before decoding |
| `INKRAY_MAX_IMAGE_SIZE` | `1024` | Maximum image edge sent to the geometry model |
| `INKRAY_APPEARANCE_MAX_IMAGE_SIZE` | `1024` | Maximum image edge sent to the appearance model |
| `INKRAY_MOGE_RESOLUTION_LEVEL` | `9` | MoGe-3 inference resolution level |
| `INKRAY_MOGE_REFINE_STEPS` | `3` | MoGe-3 iterative refinement steps |
| `INKRAY_MOGE_FP16` | `true` | Run MoGe-3 refinement in half precision on CUDA |
| `INKRAY_APPEARANCE_FP16` | `true` | Load fp16 Marigold IID variant on CUDA |
| `INKRAY_APPEARANCE_STEPS` | `4` | Marigold IID LCM denoising steps |
| `INKRAY_APPEARANCE_RES` | `768` | Marigold IID internal processing resolution |
| `INKRAY_APPEARANCE_ENSEMBLE` | `1` | Marigold IID prediction ensemble size |
| `INKRAY_APPEARANCE_SEED` | `42` | Deterministic Marigold IID diffusion seed |
| `INKRAY_NORMALS_FP16` | `true` | Load fp16 Marigold Normals variant on CUDA |
| `INKRAY_NORMALS_STEPS` | `4` | Marigold Normals LCM denoising steps |
| `INKRAY_NORMALS_RES` | `768` | Marigold Normals internal processing resolution |
| `INKRAY_NORMALS_ENSEMBLE` | `1` | Marigold Normals prediction ensemble size |
| `INKRAY_NORMALS_SEED` | `42` | Deterministic Marigold Normals diffusion seed |
| `INKRAY_OFFLOAD_INACTIVE_MODELS` | `true` | Move inactive model weights to CPU before switching on CUDA |
| `INKRAY_IID_IN_THE_WILD_WEIGHTS` | `v2` | IID-in-the-Wild release tag (`v2` or `v2.1`) |
| `INKRAY_IID_IN_THE_WILD_BASE_SIZE` | `384` | IID-in-the-Wild base ordinal resolution |
| `INKRAY_CACHE_DIR` | `backend/.cache/geometry` | Disk cache directory for inferred geometry |
| `INKRAY_APPEARANCE_CACHE_DIR` | `backend/.cache/appearance` | Disk cache directory for inferred appearance layers |

</details>

<details>
<summary><strong>Video, Reconstruction &amp; Tracking Environment Variables</strong></summary>

| Variable | Default | Description |
| --- | --- | --- |
| `INKRAY_VGGT_MODEL_ID` | `facebook/VGGT-1B-Commercial` | Commercial VGGT checkpoint (`vggt`) |
| `INKRAY_VGGT_NC_MODEL_ID` | `facebook/VGGT-1B` | Public non-commercial VGGT checkpoint (`vggt-nc`, no HF login) |
| `INKRAY_VGGT_MAX_KEYFRAMES` | `0` | Max keyframes for VGGT / VGGT-NC (`0` = unlimited) |
| `INKRAY_VGGT_SUBMAP_SIZE` | `10` | Keyframes per VGGT submap window |
| `INKRAY_VGGT_SUBMAP_OVERLAP` | `3` | Overlapping keyframes between adjacent submaps |
| `INKRAY_VGGT_PROCESS_SIZE` | `518` | VGGT model processing size (multiple of patch size) |
| `INKRAY_VIPE_COMMAND` | `""` | Local `vipe` CLI path or `wsl.exe -e ...` command |
| `INKRAY_VIPE_PIPELINE` | `pose_only_long` | NVIDIA ViPE pipeline preset |
| `INKRAY_VIPE_MAX_KEYFRAMES` | `0` | Max keyframes for ViPE backend (`0` = unlimited) |
| `INKRAY_VIPE_TIMEOUT_SEC` | `600` | Subprocess timeout for ViPE CLI runs |
| `INKRAY_COLMAP_CAMERA_MODEL` | `SIMPLE_PINHOLE` | pycolmap camera model |
| `INKRAY_COLMAP_MATCHER` | `auto` | Feature matching mode (`auto`, vocab-tree, sequential, exhaustive) |
| `INKRAY_COLMAP_MAPPER` | `auto` | SfM mapping mode (`auto`, global, incremental) |
| `INKRAY_COLMAP_VOCAB_TREE_PATH` | `""` | Optional COLMAP vocabulary tree binary path |
| `INKRAY_COLMAP_PROCESS_SIZE` | `960` | Max image edge for COLMAP feature extraction |
| `INKRAY_COLMAP_MAX_KEYFRAMES` | `0` | Max keyframes for COLMAP backend (`0` = unlimited) |
| `INKRAY_COLMAP_MIN_TRACK_LENGTH` | `3` | Min track length for sparse alignment points |
| `INKRAY_COLMAP_MAX_REPROJ_ERROR_PX` | `2.0` | Max reprojection error (px) for sparse alignment |
| `INKRAY_VIDEO_MAX_UPLOAD_BYTES` | `0` | Max video upload size in bytes (`0` = unlimited) |
| `INKRAY_VIDEO_MAX_DURATION_SEC` | `0` | Max video duration in seconds (`0` = unlimited) |
| `INKRAY_VIDEO_MAX_FRAMES` | `0` | Max decoded video frames (`0` = unlimited) |
| `INKRAY_VIDEO_MAX_DIMENSION` | `1920` | Max decoded frame long edge (pixels) |
| `INKRAY_TAPNEXT_CHECKPOINT` | `""` | Optional local TAPNext++ checkpoint path |

</details>

---

## Inference Models

Model selectors in the UI display backend availability and flag non-commercial models automatically.

| Model / Backend | Scope | Commercial Status | Setup / Notes |
| --- | --- | --- | --- |
| **MoGe-3** | Photo depth + intrinsics | Commercial (MIT) | `.[moge]` extra (Linux/Windows CUDA) |
| **Apple Depth Pro** | Photo depth + FOV | Commercial (Apple AMLR) | Base install (CPU / CUDA) |
| **Marigold Normals / IID v1.1** | Photo normals & lighting | Commercial (Open RAIL++-M) | Base install (CPU / CUDA) |
| **Marigold V2** | Photo albedo & normals | Commercial (Apache 2.0) | `.[marigold-v2]` (Linux CUDA) |
| **Latent Intrinsics** | Photo albedo | Non-commercial (CC BY-NC-SA 4.0) | External clone |
| **IID-in-the-Wild** | Photo albedo / shading / residual | Non-commercial / Academic | `.[iid-in-the-wild]` extra |
| **VGGT-1B (Commercial)** | Video poses + depth (`vggt`) | Commercial (non-military) | `huggingface-cli login` required |
| **VGGT-1B (Non-Commercial)** | Video poses + depth (`vggt-nc`) | Non-commercial research | Public HF download, no login |
| **NVIDIA ViPE + GeoCalib + MoGe-3** | Video SLAM + depth (`vipe`) | Commercial (Apache 2.0 / CC-BY-4.0 / MIT) | Local CLI or WSL2 bridge |
| **COLMAP SfM + RANSAC Depth** | Video SfM + aligned depth (`colmap`) | Commercial (BSD-3-Clause) | `.[colmap]` (`pycolmap`) |

<details>
<summary><strong>Optional Single-Image Model Setup (Marigold V2, Latent Intrinsics, IID-in-the-Wild)</strong></summary>

- **Marigold V2 (Linux CUDA):** Install `python -m pip install -e ".[marigold-v2]"` with CUDA PyTorch ready. The first run downloads ~43 GB (Qwen transformer/VAE + adapter) into `backend/.cache/models/marigold-v2/assets` (~17 GB VRAM at 1024x1024).
- **Latent Intrinsics (Non-commercial):** Clone externally into `backend/.cache/models/latent-intrinsics`:
  ```bash
  mkdir -p .cache/models
  git clone https://github.com/xiao7199/Latent_Intrinsics.git .cache/models/latent-intrinsics
  git -C .cache/models/latent-intrinsics checkout --detach dcc4385e20f536a03d6a5520c3652b35fc438cc2
  ```
- **IID-in-the-Wild (Non-commercial):** Install `python -m pip install -e ".[iid-in-the-wild]"` inside `backend/`.

</details>

<details>
<summary><strong>NVIDIA ViPE + GeoCalib in WSL2 (Windows Setup &amp; CUDA Mismatch Fix)</strong></summary>

On Windows, NVIDIA ViPE (`nvidia-vipe`) runs cleanly inside **WSL2 Ubuntu** via `INKRAY_VIPE_COMMAND`. If `pip install nvidia-vipe` inside a fresh conda environment fails with:

```text
RuntimeError: ('The detected CUDA version (%s) mismatches the version that was used to compilePyTorch (%s). Please make sure to use the same CUDA versions.', '12.4', '13.2')
```

isolated PEP 517 build environments pulled a CUDA 13.2 PyTorch wheel against your system CUDA 12.4 `nvcc`. Use either fix inside WSL2:

**Option A - Match your WSL `nvcc` CUDA version and disable build isolation:**

```bash
nvcc --version  # e.g. CUDA 12.4 -> cu124
conda create -n vipe python=3.11 -y
conda activate vipe

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install setuptools wheel ninja packaging
pip install --no-build-isolation nvidia-vipe
pip install geocalib
vipe --help
```

**Option B - Official `nv-tlabs/vipe` conda environment:**

```bash
git clone https://github.com/nv-tlabs/vipe.git
cd vipe
conda env create -f envs/cu128.yml
conda activate vipe
pip install --no-build-isolation -e .
vipe --help
```

Then expose `INKRAY_VIPE_COMMAND` in PowerShell before starting the backend:

```powershell
$env:INKRAY_VIPE_COMMAND = "wsl.exe -e /home/<your-wsl-user>/miniconda3/envs/vipe/bin/vipe"
```

</details>

---

## Workflow & Shortcuts

<details>
<summary><strong>Photo Editing Tutorial</strong></summary>

1. **Load a Photograph:** Click **Import Image** (`O`) or drop a JPEG/PNG into the viewport. Click **Generate Geometry** before painting so strokes follow scene surfaces. Inspect depth, normals, or the 3D **Points** / **2.5D Mesh** viewport (double-click any surface point to set orbit origin).
2. **Paint on the Photo:** Select **Brush** (`B`) or **Eraser** (`E`), adjust **Color**, **Size**, **Opacity**, and **Hardness**, and paint. Use `Space + Drag` to pan, wheel to zoom, and `F` to fit.
3. **Match the Lighting:** Click **Generate Appearance**, then choose **Flat**, **Shading**, or **Texture** (**Texture Detail** controls preserved surface grain).
4. **Add Artwork:** Use **New Canvas** or **Import Art**, return with **Photo View**, then drag artwork onto the photo.
5. **Arrange & Compare:** Reorder **Scene Objects** (`#1` is in front), use **Compare against active** + **View Depth Difference** to inspect geometry models, then click **Final View** (`P`) and **Export PNG**.

</details>

<details>
<summary><strong>Video Scene Editing Workflow (Experimental)</strong></summary>

1. **Import Video & Reconstruct Poses:** Drop an MP4/MOV/WebM/MKV clip, optionally click **Select Keyframes**, pick a backend (`vggt`, `vggt-nc` with no login, `vipe`, or `colmap`) and tracking mode (`pnp_refined` or `slerp`), then run reconstruction.
2. **Anchor Artwork or Paint on Paused Frames:** Use **Select Surface (S)** directly on playback to anchor artwork onto a plane or curved region, or pause and click **Edit Paused Frame** for full Brush/Artwork tools.
3. **Geometry Refinement & Occlusions:** Under **Scene Geometry**, run **Fast Frame Depth** for quick single-frame RANSAC alignment or **Full Scene Mesh** (`Fuse Keyframe Depths` -> `Build 3D Mesh`) for continuous multi-view geometry and `.ply` export. Optionally run **Compute Dynamic Occlusions** or per-artwork **Stabilize** / **Track Object**.

</details>

<details>
<summary><strong>Keyboard Shortcuts</strong></summary>

| Shortcut | Action |
| --- | --- |
| `O` or `Ctrl/Cmd + O` | Import or replace source photograph |
| `Space + Left-Drag` / `Middle-Drag` | Pan viewport |
| `Wheel` / `Trackpad Pinch` | Zoom anchored at cursor |
| `V` | Pointer tool (select and transform artwork placements) |
| `H` | Hand tool (pan viewport) |
| `B` | Brush tool |
| `E` | Eraser tool |
| `S` | Select 3D surface in video playback mode |
| `[` / `]` | Decrease / increase brush size |
| `P` | Toggle **Final View** (hide/show guides & handles) |
| `Delete` / `Backspace` | Remove selected artwork placement |
| `Ctrl/Cmd + Z` | Undo stroke, priority reorder, or placement action |
| `Ctrl/Cmd + Shift + Z` or `Ctrl/Cmd + Y` | Redo |
| `F`, `0`, or `Ctrl/Cmd + 0` | Fit image to viewport |
| `1` or `Ctrl/Cmd + 1` | Zoom to 100% (`1 source px = 1 CSS px`) |
| `+` / `-` | Zoom in / out |

</details>

---

## API Endpoints

<details>
<summary><strong>FastAPI Routes Reference (/api/*)</strong></summary>

- `GET /api/models` -- Report default geometry/normal models, available video backends (`vggt`, `vggt-nc`, `colmap`, `vipe`), point trackers, Open3D availability, and unavailable reasons.
- `POST /api/geometry/infer`, `GET /api/geometry/{geometry_id}`, `GET /api/geometry/{geometry_id}/maps/{kind}`, `POST /api/geometry/{geometry_id}/surface/select` -- Single-image geometry inference, binary map streaming, and server-side surface fitting.
- `POST /api/appearance/infer`, `GET /api/appearance/{appearance_id}`, `GET /api/appearance/{appearance_id}/maps/{kind}` -- Intrinsic appearance decomposition (`albedo`, `shading`, `residual`).
- `POST /api/videos/import`, `GET /api/videos/{video_id}`, `GET /api/videos/{video_id}/stream`, `GET /api/videos/{video_id}/frames/{frame_index}`, `POST /api/videos/{video_id}/keyframes/preview`, `POST /api/videos/{video_id}/reconstruct` -- Video ingestion, frame seeking, adaptive keyframe selection, and background 3D reconstruction jobs.
- `GET /api/reconstructions/jobs/{job_id}`, `GET /api/reconstructions/{reconstruction_id}/...` -- Job polling, point clouds, keyframe maps, aligned mono depth, multi-view depth fusion, 3D meshing + `.ply` export, dynamic surface tracking, and per-frame dynamic occlusion masks.

</details>

---

## Development & Verification

<details>
<summary><strong>Frontend &amp; Backend Verification Commands</strong></summary>

```bash
# Frontend (frontend/)
cd frontend
npm run typecheck      # Strict TypeScript check (tsc -b --noEmit)
npm run lint           # ESLint check
npm run format:check   # Prettier style check
npm test               # Vitest unit & synthetic geometry suite
npm run build          # Production typecheck + Vite bundle
npx playwright install chromium
npm run test:e2e       # End-to-end workflows in Chromium

# Backend (backend/)
cd ../backend
pytest -v                                     # API, geometry, appearance, video & cache tests
python scripts/smoke_moge.py                  # Real MoGe-3 CUDA + disk cache smoke test
python scripts/smoke_marigold.py --with-moge  # Marigold CUDA + MoGe memory-swap check
python scripts/smoke_vggt.py                  # VGGT / submap reconstruction smoke test
python scripts/evaluate_appearance.py         # Synthetic shading calibration evaluation
```

</details>

---

## Project Structure

<details>
<summary><strong>Repository Directory Tree</strong></summary>

```text
inkray/
|-- assets/
|   \-- inkray-demo.gif     # Inkray v0.1 demo showcase
|-- frontend/
|   |-- e2e/                # Playwright end-to-end tests
|   |-- src/
|   |   |-- api/            # Binary array & job HTTP clients
|   |   |-- components/     # Toolbars, video scene controls, artwork canvas, inspector
|   |   |-- editor/         # Canvas renderer, 3D point/mesh viewer, video overlays
|   |   |-- geometry/       # OpenCV math, plane fitting, geodesic, video projection
|   |   |-- hooks/          # Resize observer, DPR, import, keyboard shortcuts
|   |   |-- painting/       # Brush engine, lighting calibration, WebGL2 & video layers
|   |   |-- state/          # Immutable editor reducer & context provider
|   |   |-- styles/         # Theme tokens, global CSS, and editor layout styles
|   |   |-- types/          # Shared photo & video TypeScript interfaces
|   |   \-- utils/          # File validation and display formatters
|   \-- package.json
|-- backend/
|   |-- app/
|   |   |-- api/            # FastAPI routers (/api/geometry, /api/appearance, /api/videos, /api/reconstructions)
|   |   |-- appearance/     # Albedo/shading/residual transforms & calibration
|   |   |-- cache/          # SHA-256 disk caches for inferred maps
|   |   |-- geometry/       # Depth/normals/points, RANSAC plane fitter, smoothing
|   |   |-- inference/      # Depth, normal, appearance & VGGT/VGGT-NC adapters
|   |   |-- reconstruction/ # SL(4)/Sim(3) submap BA, trajectory, COLMAP, ViPE, fusion, meshing, tracking, occlusion
|   |   |-- video/          # PyAV decoder, storage, keyframe selector, reconstruction jobs
|   |   |-- config.py       # Environment configuration (INKRAY_*)
|   |   \-- main.py         # FastAPI app entrypoint & model lifespan
|   |-- scripts/            # Standalone CUDA smoke & evaluation utilities
|   |-- tests/              # Pytest suite
|   \-- pyproject.toml
|-- CONTRIBUTING.md
|-- LICENSE
\-- README.md
```

</details>

---

## Contributing

Bug reports, feature proposals, and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution workflow and pre-PR checks.

---

## License & Model Attribution

Inkray's source code is released under the [MIT License](LICENSE) (Copyright (c) 2026 Iorga Sebastian-George). Upstream model terms apply separately.

<details>
<summary><strong>Third-Party Model &amp; Backend Licenses</strong></summary>

| Model / Backend | License or release terms |
| --- | --- |
| MoGe-3 | MIT for [MoGe code](https://github.com/microsoft/MoGe/blob/main/LICENSE) and [checkpoint](https://huggingface.co/Ruicheng/moge-3-vitl); DINOv2 backbone is Apache 2.0. |
| Apple Depth Pro | [apple/DepthPro-hf](https://huggingface.co/apple/DepthPro-hf) under Apple AMLR terms. See [apple/ml-depth-pro](https://github.com/apple-aiml-research/ml-depth-pro/blob/main/LICENSE). |
| Marigold IID Lighting & Normals v1.1 | [CreativeML Open RAIL++-M](https://huggingface.co/prs-eth/marigold-iid-lighting-v1-1) for weights; Apache 2.0 for Diffusers. |
| Marigold V2 Albedo & Normals | Apache 2.0 for [code](https://github.com/huawei-bayerlab/marigold-v2/blob/main/LICENSE), [adapters](https://huggingface.co/huawei-bayerlab/marigold-v2-0), and [Qwen backbone](https://huggingface.co/Qwen/Qwen-Image-Edit-2509). |
| Latent Intrinsics | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) notice on [upstream `unets.py`](https://github.com/xiao7199/Latent_Intrinsics/blob/dcc4385e20f536a03d6a5520c3652b35fc438cc2/unets.py); confirm commercial rights for code and weights. |
| IID-in-the-Wild | [compphoto/Intrinsic](https://github.com/compphoto/Intrinsic) academic / non-commercial use only; patent pending. |
| VGGT-1B (Commercial) | Meta VGGT-1B-Commercial terms (commercial allowed, non-military). |
| VGGT-1B (Non-Commercial) | VGGT License v1 (`facebook/VGGT-1B`, non-commercial research use only). |
| NVIDIA ViPE & GeoCalib | NVIDIA ViPE (`nv-tlabs/vipe`) Apache 2.0; GeoCalib CC-BY-4.0. |
| COLMAP / pycolmap | BSD-3-Clause License (`colmap/colmap`). |

</details>
