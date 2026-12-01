# Unified 3D Camera Angle Calibration Design

**Date:** 2026-12-01
**Status:** Approved

## Intent & Why

Today `vball_analyser` maintains two separate, angle-fragile calibration systems:
- **Set & Hit Studio** (`NetCalibration` in `calibration.py`) calibrates only a 2D net top-tape line and assumes a roughly centered, fixed-height baseline tripod. It uses uniform `cm/px` along the net and hardcoded vertical pixel offsets (`tape_y + 0.19 * span`, `0.36 * span`) for near/far court separation and back-row detection.
- **Serve Distribution** (`CourtCalibration` in `serve_geometry.py`) calibrates a separate floor homography per serve session, either via 4 floor corners or a 3-click net interpolation that hardcodes camera height (`1.55 m`) and focal length (`0.95 * width`).

When videos are filmed from **corner angles** (strong lateral angle) or **high-up vantage points** (bleachers, balcony, tall tripod — steep vertical pitch), both tabs break: one antenna is much closer than the other (skewing heights, zones, and seam widths), feet shift vertically relative to the net tape (breaking near/far and back-row classification), and the floor grid drifts badly toward the backcourt.

This feature replaces both with a **single unified 3D camera calibration per video session** that recovers both lateral and vertical camera angles from what is always visible in frame — the **net** and the **near 3-meter zone** — without requiring the baseline to be visible, and lets the user **drag and refine points after selection** with live 3D wireframe feedback.

## Goals, Non-Goals, and Anti-Goals

### Goals
- **One calibration per video session** shared automatically by **Set & Hit Studio** and **Serve Distribution**.
- **Works from any stationary angle** behind or diagonally behind one half of the court (centered baseline, corner/diagonal, low tripod, or high balcony/bleachers).
- **Anchored on always-visible landmarks:** the 2 net antenna tops + the 4 corners of the near 3m floor zone (6 points total), with optional extra landmarks (far 3m corners, near baseline corners) if visible and desired.
- **Post-selection point adjustment:** after placing the initial points (and anytime later), every point can be dragged on the canvas with a live 3D court+net wireframe overlay, reprojection error readout, and camera pose telemetry before saving.
- **Perspective-correct geometry in both tabs:**
  - Exact floor homography (`z = 0`) for Serve & Receive projection (all the way to the 9m baseline even when cropped out), near/far court separation, and 3m back-row detection.
  - Exact net-plane homography (`y = 0`) for contact/peak height (`cm`), horizontal net position (`u`), attack zone, pin distance (`m`), and blocker seam width (`cm`).
- **Mandatory calibration before analysis:** Every new video must be calibrated by the user before running Set & Hit analysis or Serve auto-detection (no silent uncalibrated fallback).
- **Backward compatibility:** existing saved `AnalysisSession` and `ServeSession` JSON files continue to load and display without migration errors.

### Non-Goals
- Panning, tilting, or zooming cameras during a video (cameras are assumed stationary).
- Strict 90° side-on camera angles looking straight down the length of the net.
- Automatic court-line or net-tape detection (multi-sport gym lines and occlusions make auto detection brittle, and users always calibrate manually).
- Radial lens distortion (`k1, k2`) estimation (standard zero-distortion pinhole model is sufficient for typical gym video; can be added later if wide-angle action cameras require it).

### Anti-Goals
- Running analysis on an uncalibrated video using guessed/auto-detected net lines.
- Requiring the near or far baseline to be visible in frame.
- Making the user calibrate separately in Set & Hit Studio and Serve Distribution.
- Silently accepting a bad click that warps backcourt projection without visual wireframe + reprojection-error feedback.
- Re-running YOLO ball/pose detection on recalibration (Set & Hit metrics must recompute from cached tracks and ball detections).

## Constraints

- **Stack:** Python 3.12, FastAPI, Pydantic, OpenCV (`opencv-python-headless`), NumPy, SciPy (`scipy.optimize`), vanilla JS/HTML/CSS frontend. No new dependencies.
- **Court dimensions:** Standard FIVB court — width `9.0 m`, half-court length `9.0 m`, attack line `3.0 m` from centerline, configurable `net_height_m` (`2.43 m` men's default, `2.24 m` women's, valid range `1.8..2.7 m`).
- **Session relationship:** `AnalysisSession` owns the video file and is referenced by `ServeSession.video_session_id`.

## Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **A. Unified 3D Pinhole Camera Model (`f, R, t`) from 6 Guided Points** | Click 2 net antenna tops + 4 near-3m floor corners (+ optional extra points). Solve 7-DOF pinhole camera (`f, rvec, tvec`) via OpenCV PnP + SciPy nonlinear least squares. Derive exact floor (`z=0`) and net (`y=0`) homographies from `P = K[R\|t]`. | Same 6 clicks as B, solves in <5 ms with existing deps. Vertical net points cross-check and stabilize floor extrapolation to the 9m baseline, produce a reprojection-error sanity check, and expose camera height, pitch, and lateral angle. | **Picked** |
| **B. Independent Dual-Plane Homographies (`H_floor`, `H_net`)** | Same 6 clicks, solved as two separate `cv2.getPerspectiveTransform` calls. | Simpler math, but zero cross-check between floor and net planes: small click errors on the 3m quad silently magnify at the 9m baseline with no error indicator or camera pose readout. | Rejected |
| **C. Auto Court-Line Detection + Manual Tweak** | Detect court lines/vanishing points automatically, then let user drag handles. | Multi-sport gym floors, glare, and player occlusions break auto line detection frequently from corners/balconies while still requiring the exact same manual drag UI. | Rejected |

## Detailed Design

### 1. Coordinate System & Landmark Catalog *(Builder/Designer Call)*

To stay consistent with existing `serve_geometry.py`, user-facing court coordinates `(x_m, y_m, z_m)` are in meters:
- `x_m`: `0.0` (screen-left sideline) → `9.0` (screen-right sideline)
- `y_m`: `0.0` (centerline under net), `+3.0` (near attack line), `+9.0` (near baseline); `-3.0` (far attack line), `-9.0` (far baseline)
- `z_m`: height above court floor (`0.0` = floor, `net_height_m` = net top tape)

Internally inside the 3D PnP/projection solver, convert to right-handed world coordinates `(X_w, Y_w, Z_w) = (x_m, -y_m, z_m)` so `X_w` points right, `Y_w` points into the court (far side), and `Z_w` points up.

**Required 6 landmarks** (guided order):
1. `net_left_top`: `(0.0, 0.0, net_height_m)` — left antenna at net top tape
2. `net_right_top`: `(9.0, 0.0, net_height_m)` — right antenna at net top tape
3. `center_left`: `(0.0, 0.0, 0.0)` — centerline / left sideline floor intersection
4. `center_right`: `(9.0, 0.0, 0.0)` — centerline / right sideline floor intersection
5. `attack_right`: `(9.0, 3.0, 0.0)` — near 3m attack line / right sideline intersection
6. `attack_left`: `(0.0, 3.0, 0.0)` — near 3m attack line / left sideline intersection

**Optional extra landmarks** (user can add/remove during Adjust mode if visible):
- `far_attack_left`: `(0.0, -3.0, 0.0)`
- `far_attack_right`: `(9.0, -3.0, 0.0)`
- `baseline_left`: `(0.0, 9.0, 0.0)`
- `baseline_right`: `(9.0, 9.0, 0.0)`

### 2. 3D Camera Solver (`src/vball_analyser/camera_calibration.py`) *(Designer Call)*

- **Camera model:** Pinhole intrinsics `K = [[f, 0, cx], [0, f, cy], [0, 0, 1]]` with principal point fixed at image center `(cx, cy) = (W / 2, H / 2)`, zero skew, zero radial distortion; extrinsics `rvec` (3D Rodrigues) and `tvec` (3D translation). Total: **7 unknowns**. With 6 non-coplanar landmarks (`12` scalar equations), the system has **5 degrees of freedom of redundancy**.
- **Initialization:**
  1. Validate the 4 near-3m floor landmarks form a finite, non-degenerate convex quad, and `net_left_top` / `net_right_top` are above their respective floor points (`y_px < floor_y_px`).
  2. Sweep candidate focal lengths `f` across a log-spaced grid in `[0.4 * W, 2.5 * W]` (e.g., 15 values). For each `f`, run `cv2.solvePnP(..., flags=cv2.SOLVEPNP_EPNP)` followed by `cv2.SOLVEPNP_ITERATIVE` refinement, keeping the lowest-residual physically valid pose (camera on near side `y_cam > 0.0` and above floor `z_cam > 0.2 m`).
- **Nonlinear refinement:** Run `scipy.optimize.least_squares` (TRF) jointly optimizing `[f, rvec(3), tvec(3)]` with bounds `f ∈ [0.25 * W, 4.0 * W]` to minimize 2D pixel reprojection residuals across all supplied landmarks.
- **Physical sanity checks:** Reject solutions where camera height `z_cam <= 0.15 m`, camera depth `y_cam <= 0.0 m` (camera would be on the far side of the net), or `reprojection_error_px` is non-finite.
- **Quality & Pose Telemetry:**
  - `reprojection_error_px`: RMSE in pixels across all landmarks.
  - Quality tier: `good` (≤ 4.0 px), `fair` (≤ 10.0 px), `check` (> 10.0 px).
  - Camera world position `C = -R^T t` → `(x_cam, y_cam, z_cam)` in court meters (`y_cam = -Y_w_cam`).
  - `camera_height_m = z_cam`.
  - `lateral_angle_deg = degrees(atan2(x_cam - 4.5, y_cam))` (`0°` = centered behind court, positive = right side, negative = left side).
  - `vertical_pitch_deg`: downward tilt angle of the camera optical axis below horizontal (positive = looking down).
- **Derived Planar Homographies:**
  From `P = K [r_1, r_2, r_3, t]` (where `r_1, r_2, r_3` are columns of `R` in right-handed `(X_w, Y_w, Z_w)` with `Y_w = -y_m`):
  - **Floor homography** (`z = 0`): `H_court_to_img_floor = K [r_1, -r_2, t]`, and `H_img_to_floor = inv(H_court_to_img_floor)`. Maps `(x_m, y_m) ↔ (u_px, v_px)`.
  - **Net-plane homography** (`y = 0`): `H_net_to_img = K [r_1, r_3, t]`, and `H_img_to_net = inv(H_net_to_img)`. Maps `(x_m, z_m) ↔ (u_px, v_px)`.
  - **Wireframe projection helper:** Projects standard court lines (near/far 3m lines, centerline, sidelines from `-9..9 m`, near/far baselines, net top tape at `z = net_height_m`, net bottom tape at `z = net_height_m - 1.0`, antennas at `x = 0, 9` from `z = 0..net_height_m + 0.8`) into image coordinates for the live canvas overlay, clipping/skipping points behind the camera plane (`Z_cam <= 0.2 m`).

### 3. Data Model & Session Unification (`models.py`, `storage.py`, `serve_storage.py`)

- **New Pydantic models in `models.py`:**
  - `CalibrationLandmark(key: str, x: float, y: float)`
  - `CameraCalibration`:
    - `image_width: int`, `image_height: int`, `net_height_m: float = 2.43`
    - `landmarks: list[CalibrationLandmark]`
    - `focal_length_px: float`
    - `rvec: tuple[float, float, float]`
    - `tvec: tuple[float, float, float]`
    - `camera_position_m: tuple[float, float, float]`
    - `camera_height_m: float`
    - `lateral_angle_deg: float`
    - `vertical_pitch_deg: float`
    - `reprojection_error_px: float`
    - `floor_homography_inv: list[list[float]]` (3×3 court-m → image-px)
    - `floor_homography: list[list[float]]` (3×3 image-px → court-m)
    - `net_homography_inv: list[list[float]]` (3×3 net `(x_m, z_m)` → image-px)
    - `net_homography: list[list[float]]` (3×3 image-px → net `(x_m, z_m)`)
    - `is_calibrated: bool = True`
- **Unified ownership:**
  - `AnalysisSession` adds `camera_calibration: CameraCalibration | None = None`.
  - When `camera_calibration` is saved on an `AnalysisSession`:
    1. `session.calibration` (`NetCalibration`) is automatically updated from the `net_left_top` and `net_right_top` landmarks + `net_height_m` (`is_manual=True`).
    2. All Set & Hit plays in `session.plays` are recomputed from cached tracks and cached ball detections (no YOLO re-run).
    3. Every `ServeSession` whose `video_session_id == session_id` automatically has its `court_calibration` synced (derived from the 4 near-3m corners + `floor_homography` + `net_left_top`/`net_right_top` with `method="camera_3d"`), and also receives `camera_calibration` when loaded/returned via API.
  - **Backward compatibility:**
    - `CourtCalibration.method` expands to `Literal["net", "four_corner", "camera_3d"]` and adds optional `floor_homography: list[list[float]] | None = None` so `compute_court_homography` uses the 3D-solved `H_floor` directly when `method == "camera_3d"` (rather than re-fitting a 4-point homography that ignores the vertical net constraint!).
    - Existing saved sessions without `camera_calibration` continue to work using legacy `NetCalibration` and `CourtCalibration`.

### 4. Upgrading Set & Hit Studio and Serve Distribution Geometry

- **Set & Hit Studio (`calibration.py`, `biomechanics.py`, `trajectory.py`):**
  Pass optional `camera_cal: CameraCalibration | None = None` (or attach/accept it alongside `NetCalibration`):
  - `height_above_tape(cal, x, y, camera_cal=...)`: when `camera_cal` is present, project `(x, y)` through `H_img_to_net` to `(x_m, z_m)` → `cm_above = round((z_m - camera_cal.net_height_m) * 100.0, 1)` (while `px_above` remains `tape_y_at(cal, x) - y` for UI consistency).
  - `normalized_net_u(cal, x, y=None, camera_cal=...)`: when `camera_cal` is present and `(x, y)` is provided, project through `H_img_to_net` to `x_m / 9.0`. (If only `x` is given, use `y = tape_y_at(cal, x)` to project onto the tape!) This fixes attack zones (`Zone 4 / 3 / 2`) and `pin_distance_m` from corner angles.
  - **Blocker `seam_gap_cm`** (`biomechanics.py`): when `camera_cal` is present, project `(x1, tape_y_at(cal, x1))` and `(x2, tape_y_at(cal, x2))` through `H_img_to_net` and compute `(x_m_2 - x_m_1) * 100.0` instead of `gap_px * cm_per_px`.
  - **Near/far court separation** (`classify_court_sides` in `biomechanics.py`): when `camera_cal` is present, project each track's standing ankle `(x_med, y_p90)` through `H_img_to_floor` to `(x_m, y_m)`. Classify `y_m >= -0.15` as `"attacking"` (near side) and `y_m < -0.15` as `"blocking"` (far side).
  - **Back-row detection** (`is_back_row` in `biomechanics.py`): when `camera_cal` is present, project hitter's standing ankle through `H_img_to_floor` and check `y_m > 3.0` (actual 3m attack line).
  - **In-system setter check** (`_compute_system_state` in `biomechanics.py`): when `camera_cal` is present, project setter's standing ankle through `H_img_to_floor` and check `y_m <= 2.5` (and horizontal window via perspective-correct `x_m`).
- **Serve Distribution (`serve_geometry.py`, `serve_detector.py`):**
  - `compute_court_homography(cal)` uses `cal.floor_homography` directly when present (`method == "camera_3d"`), ensuring Serve Distribution and Set & Hit Studio share the exact same floor projection matrix.
  - Existing recorded `ServeEvent`s in a session are not retroactively altered on recalibration (user can re-run detection if they want auto-detected serves re-projected).

### 5. API Endpoints & Mandatory Calibration Gating (`app.py`)

- **No auto-calibration on video load:** Uploading or loading a video (`POST /api/sessions`, `POST /api/sessions/local`) no longer runs `auto_detect_net_tape` or auto-triggers analysis. The session starts in an uncalibrated state (`camera_calibration = None`, `calibration.is_manual = False`) ready for the user to calibrate.
- **Mandatory calibration gate:**
  - `POST /api/sessions/{session_id}/analyse` (Set & Hit analysis) and `POST /api/serve-sessions/{serve_session_id}/auto-detect` (Serve auto-detection) require a saved `camera_calibration` (returning `400` with a clear message if uncalibrated; existing legacy sessions that already have `plays` remain viewable, and running new analysis requires calibrating first).
- `POST /api/sessions/{session_id}/camera-calibration`
  - Body: `{ landmarks: list[CalibrationLandmark], net_height_m: float }`
  - Solves `CameraCalibration`, saves on `AnalysisSession`, recomputes Set & Hit plays from cached tracks/balls (if any exist), syncs linked `ServeSession`s, and returns `{ session, wireframe }`.
- `POST /api/sessions/{session_id}/camera-calibration/preview`
  - Body: `{ landmarks: list[CalibrationLandmark], net_height_m: float }`
  - Stateless fast solve (<5 ms, no disk write, no play recomputation). Returns `{ camera_calibration, wireframe, quality }` or a clear `422` validation message if points are degenerate.
- Existing `GET /api/serve-sessions/{serve_session_id}` includes the linked video session's `camera_calibration` (if linked) so the Serve tab immediately has full calibration + wireframe + adjust handles.
- Legacy `/api/sessions/{session_id}/calibration` and `/api/serve-sessions/{serve_session_id}/calibration*` endpoints remain intact for backward compatibility.

### 6. Unified Calibration UI & Post-Selection Adjustment (`static/`)

- **Single calibration entry point in both tabs:**
  - Replace Set & Hit's `Calibrate Net` button and Serve Distribution's `Calibrate via Net (3 Clicks)` + `4-Corner Floor` buttons with a single **`Calibrate Camera`** button (label switches to **`Adjust Calibration`** once calibrated) plus the net height selector (`2.43m` / `2.24m`) and a unified status badge showing calibration quality and camera angles (e.g., `Calibrated · 1.6px · 24°R, 19°↓`).
  - Clicking it in **either** tab launches the exact same interactive calibration controller on the shared media player canvas, backed by the active video session.
- **Mandatory calibration UX:**
  - When a newly loaded video is uncalibrated, **Analyse** (Set & Hit Studio) and **Auto-Detect Serves** / video-click serve recording (Serve Distribution) are disabled with a clear prompt ("Calibrate camera first"), and the **`Calibrate Camera`** button is highlighted as the primary next step. Once saved, both tabs unlock immediately.
- **Interactive Placement + Post-Selection Adjustment Flow:**
  1. **Placement phase (when uncalibrated):**
     - Guides the user through the 6 required landmarks in order with a concise prompt + compact court diagram highlighting the active point (e.g., `1/6: Click Left Net Antenna Top`).
     - Supports **Undo** (step back) and **Cancel (Esc)**.
     - Users can scrub video frames at any time during calibration if a player is momentarily blocking a corner.
  2. **Adjust phase (entered automatically after the 6th click, OR immediately when clicking `Adjust Calibration` on an existing calibration):**
     - Does **not** auto-save or exit on the 6th click — the user stays in Adjust mode to inspect and refine.
     - Every placed landmark renders as a **labeled draggable handle** on the canvas. Dragging any handle shows a magnified crosshair loupe near the cursor for pixel accuracy and calls `/camera-calibration/preview` (throttled) to re-project the **live 3D court+net wireframe** (net top/bottom tape, antennas, centerline, near 3m line, sidelines, near baseline, far 3m line) in real time.
     - Optional extra landmarks (`Far 3m L`, `Far 3m R`, `Baseline L`, `Baseline R`) can be added via compact pills or removed (right-click / remove button) if visible in the shot.
     - Live status strip displays reprojection error (`Good` / `Fair` / `Check points`) and solved camera pose (`Height: 4.2m · Lateral: 28° R · Pitch: 21° ↓`).
     - Explicit actions: **Save Calibration** (commits and updates both tabs), **Reset Points** (clears back to step 1), **Cancel (Esc)** (reverts to previous saved calibration).
- **Wireframe Overlay Toggle:**
  - Both tabs can toggle the saved 3D court+net calibration lines on/off over the video so coaches can verify alignment anytime.

## What's Left to the Builder

- Exact CSS layout and visual styling of the compact landmark guide diagram, optional-point pills, and drag-loupe magnification factor.
- Exact throttle interval for `/camera-calibration/preview` requests during pointer drag (and handling out-of-order responses).
- Internal module organization of the shared frontend calibration controller (e.g., a dedicated `static/camera_calibration.js` module imported by both `app.js` and `serve_tab.js`).
- Synthetic 3D camera test fixtures (centered baseline, steep corner, high balcony, cropped baseline, noisy clicks, and legacy session backward-compatibility tests).
