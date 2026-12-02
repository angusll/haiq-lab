# HaiQ Lab — Baseline Set, Hit & Serve-Receive Studio

> Short for *Haikyū* (Japanese for volleyball) and "High IQ," **HaiQ Lab** is where court intelligence meets data-driven training.

A local, GPU-accelerated volleyball training and match analyser that breaks down set-and-hit mechanics, serve distribution, and serve-receive quality from single-camera stationary court video—supporting short clips, uncut practices, and full match recordings from baseline, corner, or elevated vantage points.

## Features

- **Unified 3D Camera Calibration (Shared Across Both Tabs):**
  - **One Calibration per Video:** Calibrate once and share perspective-correct 3D geometry automatically across **Set & Hit Studio** and **Serve Distribution**. Works from centered baseline tripods, corner/diagonal angles, and elevated bleachers/balconies without requiring the baseline in frame.
  - **Guided 6-Point Solver + Drag-to-Adjust:** Place 6 always-visible landmarks (2 net antenna tops + 4 near-3m floor corners, plus optional far-3m or baseline corners) with Men's (`2.43 m`) / Women's (`2.24 m`) net height selection. Solves a 7-DOF pinhole camera model (`f, R, t`) via OpenCV PnP + SciPy nonlinear least squares to derive exact net-plane (`y = 0`) and floor (`z = 0`) homographies.
  - **Live 3D Wireframe & Loupe:** Refine any landmark by dragging handles with a magnified crosshair loupe, live 3D court+net wireframe overlay, reprojection error readout, and camera pose telemetry (height, lateral angle, vertical pitch).
  - **Mandatory Gate & Instant Recalibration:** New videos require calibration before running Set & Hit analysis or Serve auto-detection. Adjusting calibration later recomputes Set & Hit metrics from cached tracks and ball detections without re-running GPU inference.
- **Two-Pass GPU Vision Pipeline (`YOLO11` + `ByteTrack`):**
  - **Short clips (`<= 20s`):** Runs full-FPS pose tracking and tiled upper-court volleyball detection directly.
  - **Uncut recordings (`> 20s`):** Runs a streaming coarse GPU scan to locate set-and-hit windows and streams each analysed play to the UI as it finishes. Multi-swing rallies are split into individual plays with shared Pass-2 frames.
  - **Setter-First Set Isolation:** Uses shared setter-first detection (`setter.py`) and temporally local RANSAC + Huber gravity-parabola fitting guided by airborne hitting poses to lock onto the actual set arc (ignoring serves, serve-receive passes, stray drill balls, and brief ceiling-light dropouts).
  - **GPU & Long-Video Optimizations:** Preloads and warms up YOLO/TensorRT weights on startup, deduplicates VFR frames, runs ball detection and pose tracking concurrently on separate CUDA streams, and streams coarse scans with NVDEC hardware decoding for long recordings (`> 100k` frames) to avoid OOM.
- **Set & Hit Studio:**
  - **Drill & Match Modes:** Switch between **Drill** (our hitting lines) and **Match** (isolates **Ours** vs. **Opponent** plays with team filtering and instant **Swap Side**).
  - **Unified Media Player & Analysis Range Selector:** Shared across both tabs with hover timeline thumbnail previews, frame stepping (`-5f`, `-1f`, `+1f`, `+5f`), slow-motion (`0.25x`, `0.5x`, `1x`), **3-Keyframe Jump Strip** (`1. Set Release`, `2. Max Load`, `3. Ball Contact`), and timeline **Mark In / Mark Out** range selection to focus detection on specific segments.
  - **Interactive Canvas Overlays:** Instant layer toggles for **Set Arc**, **Hitter Pose**, **Contact**, **Blockers**, **Net Tape**, **Calibration Lines**, **HUD**, and **Inline Stats** (no video re-encoding required).
  - **Play Mechanics & Session Summary:** Per-play mechanics panel plus a **Session** summary view aggregating zone set windows (tempo, peak height, pin distance), in-system vs. out-of-system splits, and block isolation / closed-block rates for Ours and Opponent offenses.
  - **Instant Edits & Re-run:** Swap the active hitter (**Reassign Hitter**) or play side (**Swap Side**) from cached pose tracks in milliseconds (no GPU re-run), add manual plays at any timestamp (**Add Here**), or re-run detection on marked ranges.
- **Serve Distribution & Receive Quality Tab:**
  - **Serve Distribution & Receive Quality Modes:** Toggle between landing distribution (`Z1`–`Z6`, short/deep, ace/in/error, seam corridors) and `0`–`3` **Receive Quality** scoring with resizable concentric target rings around the setter target.
  - **Drill & Match Grouping:** Group receive quality by court **Slot** (`Left`, `Mid-L`, `Mid`, `Mid-R`, `Right`) in Drill mode or by named **Passer Roster** chips in Match mode, with per-serve score, slot, and passer overrides.
  - **Interactive `9m × 9m` Receiving Court:** **Dots**, **Heatmap**, and **Seams** overlays, configurable `2`/`3`/`4`-passer formations, server filtering, manual click-to-log charting, and drag-to-adjust corrections.
  - **Passer Movement & Vulnerability Matrix:** Auto-detect tracks each passer's `1.4s` pre-serve movement vector and body alignment (`midline` vs. `outside`), breaking down receive ratings across `Short` / `Deep`, `Seam` / `Direct`, and `Stationary` / `Moving` splits.
  - **3D Floor-Projected Auto-Detection:** Uses the shared 3D floor homography to project automated serve detections and pre-serve passer snapshots onto the receiving court, scoped to selected timeline ranges or the full video.
- **Cross-Platform GPU & Self-Contained Video I/O (`PyAV`):**
  - Auto-detects `cuda`, Apple `mps`, Intel `xpu`, or `cpu` (override via `HAIQ_DEVICE`), runs batched `YOLO11` detection/pose passes with CUDA FP16 quantization, and stores weights in `./models` (override via `HAIQ_MODELS_DIR`).
  - Supports `.mp4`, `.mov`, `.mkv`, and `.avi` via browser upload, drag-and-drop, or direct local disk path—no system `ffmpeg` installation required.
  - Exports annotated H.264 `.mp4` play clips with optional `1.5s` contact freeze-frame and matching **Inline Stats** visibility.

## Play Mechanics Reference

| Metric | Description |
| --- | --- |
| **Attack Zone** | Net section where the hit occurs (`Zone 4 Left`, `Zone 3 Middle`, `Zone 2 Right`), perspective-corrected along the net plane. |
| **Set Tempo** | Flight time (seconds) from setter release to hitter ball contact. |
| **Set Peak** | Highest point of the fitted set arc measured vertically above the net top tape (`+px` and `+cm`). |
| **Contact Height** | Ball height above the net top tape at contact (`+px` and `+cm` via 3D net-plane projection). |
| **Arm Extension (2D)** | Shoulder–elbow–wrist interior angle at contact in the camera plane (closer to `180°` = fuller reach). |
| **Torso Tilt (2D)** | Upper-body lean/arch from vertical at contact in the camera plane. |
| **Jump Timing** | Whether ball contact occurs at peak jump height (`±50 ms` of apex) or early/late relative to apex. |
| **Block Seam** | Perspective-corrected horizontal hand-span spacing between opposing blockers above the net at contact (`cm`) and block state (`unopposed`, `zero_block`, `single_block`, `open_seam`, `closed_block`). |

> **Camera Geometry Note:** Designed for a stationary camera behind or diagonally behind one half of the court (centered baseline, corner angle, or elevated bleachers/balcony). The unified 3D camera calibration provides perspective-correct measurements on the net plane (`y = 0`) and floor plane (`z = 0`); `Arm Extension` and `Torso Tilt` are 2D camera-plane angles, and panning/zooming cameras or strict 90° side-on views are not supported.

## Requirements

- **Python 3.12** managed with [`uv`](https://docs.astral.sh/uv/)
- **NVIDIA GPU with CUDA** recommended (runs on CPU as fallback, but significantly slower)
- No system `ffmpeg` required (`PyAV` bundles FFmpeg libraries inside `.venv`)

## Quick Start

```bash
# 1. Create Python 3.12 virtual environment and install dependencies
uv venv --python 3.12
uv sync

# 2. Launch the local Review Studio
uv run haiq-lab
```

Open `http://127.0.0.1:8081` in your browser.

*(On WSL2 `/mnt/c/...` filesystems, pass `--link-mode=copy` to `uv venv` / `uv sync` to avoid NTFS hardlink warnings. On first real-video run, Ultralytics downloads `yolo11m.pt` and `yolo11m-pose.pt` into `./models` automatically.)*

### Optional TensorRT Acceleration (NVIDIA CUDA)

Install the optional TensorRT extra and export dynamic-shape FP16 engines into `./models` so batched inference (up to batch 16) and multi-resolution passes (`imgsz=1280` and `imgsz=960`) work seamlessly:

```bash
uv sync --extra tensorrt
uv run yolo export model=models/yolo11m.pt format=engine half=True dynamic=True batch=16
uv run yolo export model=models/yolo11m-pose.pt format=engine half=True dynamic=True batch=16
```

`YoloGpuPredictor` automatically prefers matching `.engine` files when `tensorrt` is installed and falls back to `.pt` with a warning if an engine fails to load.

### Docker (CPU & `--gpu` Flag)

Run with the helper script (CPU by default, or pass `--gpu` for NVIDIA CUDA + TensorRT):

```bash
# CPU mode
./scripts/docker-run.sh

# NVIDIA GPU mode (requires NVIDIA Container Toolkit)
./scripts/docker-run.sh --gpu

# Optional: mount a host videos folder at /videos and expose a custom port
./scripts/docker-run.sh --gpu --port 8081 --videos-dir /path/to/videos
```

Or run `docker` / `docker compose` directly:

```bash
# Build & run with GPU flag (GPU accepts lowercase true or false)
mkdir -p data models videos
docker build --build-arg GPU=true -t haiq-lab:gpu .
docker run --rm --gpus all --user "$(id -u):$(id -g)" -p 127.0.0.1:8081:8081 \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/models:/app/models" \
  haiq-lab:gpu

# Docker Compose (CPU vs GPU; pre-create data/models/videos so non-root UID owns them)
docker compose up --build
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

## Studio Controls & Shortcuts

- **Load Video:** Upload or drag-and-drop a clip (`.mp4`, `.mov`, `.mkv`, `.avi`), or enter a local filesystem path for large uncut recordings. Choose **Drill** or **Match** session type on load (switchable anytime).
- **Calibrate Camera (6 Points + Adjust):** Click **Calibrate Camera** in either tab, place the 2 net antenna tops and 4 near-3m floor corners (plus optional far-3m or baseline corners), drag any handle with the magnified loupe to refine the live 3D wireframe, choose Men's (`2.43 m`) or Women's (`2.24 m`) net height, and click **Save Calibration** to unlock analysis in both tabs.
- **Analysis Ranges:** Use **Mark In** / **Mark Out** (or drag range handles on the timeline with hover thumbnail previews) to select one or more segments before running **Analyse Ranges** or **Auto-Detect Serves**.
- **Reassign Hitter & Swap Side:** Click **Reassign Hitter** and pick any player skeleton on the canvas, or click **Swap Side (Ours/Opp)** to flip a play's attacking side without re-running GPU inference.
- **Serve & Receive Modes:** Toggle **Serve Distribution** / **Receive Quality** in the Serve tab, switch **Drill** (by slot) or **Match** (by passer roster), and adjust scoring ring radii in the sidebar.
- **Keyboard Shortcuts:**
  - `Space` — Play / Pause
  - `←` / `→` — Step back / forward 1 frame
  - `I` / `O` — Mark In / Mark Out analysis range at playhead
  - `1` / `2` / `3` — Jump to `Set Release` / `Max Load` / `Ball Contact` (Set & Hit Studio)
  - `Esc` — Cancel active calibration or selection mode

## Configuration (Environment Variables)

| Variable | Default | Purpose |
| --- | --- | --- |
| `HAIQ_DATA_DIR` | `./data` | Directory for cached sessions, thumbnails, proxies, and MP4 exports |
| `HAIQ_MODELS_DIR` | `./models` | Directory where YOLO `.pt` weights and optional `.engine` / CoreML / OpenVINO exports are stored |
| `HAIQ_DEVICE` | Auto-detected (`cuda` / `mps` / `xpu` / `cpu`) | Override inference device selection |
| `HAIQ_HOST` | `127.0.0.1` (`0.0.0.0` in Docker) | Bind host address for the FastAPI server |
| `HAIQ_PORT` | `8081` | Bind port for the FastAPI server (and host port in Docker Compose) |
| `HAIQ_BIND_HOST` | `127.0.0.1` (Docker Compose) | Host interface for Docker Compose port publishing |
| `HAIQ_VIDEOS_DIR` | `./videos` (Docker Compose) | Host directory mounted read-only at `/videos` in Docker Compose |
| `HAIQ_GPU` | `false` (Docker Compose) | Build-arg toggle (`true`/`false`) for TensorRT/GPU image builds |
| `HAIQ_IMAGE_TAG` | `latest` (Docker Compose) | Image tag used by `docker-compose.yml` |
| `HAIQ_ALLOWED_LOCAL_DIRS` | Project root & `$HOME` | Path-separator-delimited directories permitted for local disk video loading |
| `HAIQ_MAX_UPLOAD_BYTES` | `2147483648` (2 GiB) | Maximum allowed HTTP upload size |
| `HAIQ_SECRET_KEY` | Auto-generated | Secret key for signing local session cookies and CSRF tokens |
| `HAIQ_SECRET_FILE` | `./.haiq_secret` (`/app/data/.haiq_secret` in Docker) | Path where the auto-generated local secret is persisted when `HAIQ_SECRET_KEY` is unset |

*(Legacy `VBALL_*` environment variables are still accepted as fallbacks when the corresponding `HAIQ_*` variable is unset.)*

## Project Structure

```text
src/haiq_lab/
├── app.py                 # FastAPI server, background workers, REST & Range streaming endpoints
├── biomechanics.py        # Pose smoothing, 3D court-side isolation, hitter/blocker & session analytics
├── calibration.py         # Net-plane height/zone geometry with 3D camera calibration support
├── camera_calibration.py  # 7-DOF 3D pinhole camera solver (OpenCV PnP + SciPy) & wireframe projection
├── config.py              # Application defaults and environment configuration
├── detector.py            # Two-pass YOLO11 GPU pipeline (streaming Pass 1 coarse scan + Pass 2 play analyser)
├── models.py              # Pydantic models for sessions, 3D calibration, plays, tracks, serves & summaries
├── renderer.py            # OpenCV overlay renderer & PyAV H.264 annotated MP4 clip exporter
├── security.py            # Session cookies, CSRF verification, CSP headers, rate limiting, path confinement
├── serve_detector.py      # Automated serve, reception, passer movement & body-alignment detector
├── serve_geometry.py      # 3D floor homography, zone/seam mapping & receive vulnerability splits
├── serve_storage.py       # Serve & receive session persistence, passer roster & slot overrides
├── setter.py              # Shared setter-first set detection for play and serve pipelines
├── storage.py             # Local JSON session cache, unified calibration sync & instant play updates
├── trajectory.py          # Local-window RANSAC + Huber gravity-parabola set-arc fitter
├── video_io.py            # PyAV probing, NVDEC streaming decode, H.264 proxy transcoding, HTTP Range parser
└── static/                # Unified HTML5 <video> + HiDPI <canvas> UI (index.html, styles.css, media_player.js, camera_calibration.js, app.js, serve_tab.js)
tests/                     # Unit, 3D calibration, pipeline, serve/receive, renderer, frontend JS, and API security tests
```

## Running Tests

```bash
uv run pytest -v
```

## License

See [LICENSE](LICENSE).
