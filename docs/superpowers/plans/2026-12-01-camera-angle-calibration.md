# Unified 3D Camera Angle Calibration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the separate Set & Hit net calibration and Serve Distribution court calibration with a single mandatory 3D pinhole camera calibration per video session that works from any lateral or vertical angle behind/diagonally behind the court, with post-selection drag-to-adjust handles and a live 3D wireframe preview.

**Architecture:** A new `camera_calibration.py` module fits a 7-DOF pinhole camera (`f, rvec, tvec`) via OpenCV PnP + SciPy nonlinear least squares from 6 required landmarks (2 net antenna tops + 4 near-3m floor corners) plus optional extra landmarks, deriving exact floor (`z=0`) and net-plane (`y=0`) homographies. `AnalysisSession` owns `CameraCalibration`, recomputes cached Set & Hit plays without re-running YOLO, and syncs linked `ServeSession`s; both tabs share a single frontend calibration controller (`static/camera_calibration.js`) and gate analysis until calibration is saved.

**Tech Stack:** Python 3.12, FastAPI, Pydantic, OpenCV (`opencv-python-headless`), NumPy, SciPy (`scipy.optimize.least_squares`), vanilla ES-module JS / HTML / CSS, `uv run pytest`, Node test runner (`node --test`).

**Spec:** `docs/superpowers/specs/2026-12-01-camera-angle-calibration-design.md`

## Global Constraints

- Always run Python commands via `uv run` with Python 3.12 (`.venv`).
- No new runtime dependencies (use existing `opencv-python-headless`, `numpy`, `scipy`, `pydantic`, `fastapi`).
- Court dimensions: width `9.0 m`, half-court length `9.0 m`, attack line `3.0 m`, `net_height_m` default `2.43 m` (women's `2.24 m`, valid range `1.8..2.7 m`).
- User-facing court coordinates: `x_m ∈ [0, 9]` left→right, `y_m = 0` centerline, `+3` near attack line, `+9` near baseline, `-3` far attack line, `z_m` height above floor (`0` floor, `net_height_m` top tape). Right-handed internal OpenCV coordinates: `(X_w, Y_w, Z_w) = (x_m, -y_m, z_m)`.
- Calibration is mandatory for new videos: uploading/loading a video does not run `auto_detect_net_tape` or auto-analyse; running Set & Hit analysis or Serve auto-detection requires a saved `camera_calibration`.
- Existing saved `AnalysisSession` and `ServeSession` JSON files without `camera_calibration` must still deserialize and display without error.
- Recalibration must recompute Set & Hit play metrics purely from cached tracks and ball detections (never re-run YOLO).

## Review Focus

1. **Degenerate/inverted landmark clicks** (twisted floor quad or net antenna clicked below its floor corner) — `solve_camera_calibration` must reject with a clear `ValueError` rather than returning a flipped or NaN camera pose (pinned in Task 1).
2. **Court wireframe points behind the camera plane (`Z_cam <= 0.2 m`)** — steep or close-to-baseline cameras where `y_m = 9.0` passes behind the camera must clip segments cleanly at `Z_cam = 0.2 m` instead of producing wrap-around lines across the image (pinned in Task 1).
3. **Legacy saved session JSON without `camera_calibration`** — loading old `AnalysisSession` and `ServeSession` files must succeed with `camera_calibration = None`, render existing plays/serves, and block new analysis until calibrated (pinned in Tasks 4 & 5).
4. **Out-of-order `/preview` responses during rapid handle dragging** — stale preview responses arriving after a newer pointer drag must be discarded so the wireframe never snaps backward (pinned in Task 6).
5. **Changing `net_height_m` (`2.43` ↔ `2.24`) during Adjust mode** — changing the net height dropdown must immediately trigger a fresh preview solve with the new height and persist it on Save (pinned in Tasks 6 & 7).

---

### Task 1: Pydantic Models & 3D Camera Calibration Solver

**Files:**
- Modify: `src/vball_analyser/models.py:15-22,179-207`
- Create: `src/vball_analyser/camera_calibration.py`
- Create: `tests/test_camera_calibration.py`

**Interfaces:**
- Consumes: `Point2D` from `vball_analyser.models`
- Produces:
  - `CalibrationLandmark(key: str, x: float, y: float)` in `vball_analyser.models`
  - `CameraCalibration(image_width: int, image_height: int, net_height_m: float, landmarks: list[CalibrationLandmark], focal_length_px: float, rvec: tuple[float, float, float], tvec: tuple[float, float, float], camera_position_m: tuple[float, float, float], camera_height_m: float, lateral_angle_deg: float, vertical_pitch_deg: float, reprojection_error_px: float, floor_homography: list[list[float]], floor_homography_inv: list[list[float]], net_homography: list[list[float]], net_homography_inv: list[list[float]], is_calibrated: bool = True)` in `vball_analyser.models`
  - `AnalysisSession.camera_calibration: CameraCalibration | None = None`
  - `CourtCalibration.method: Literal["net", "four_corner", "camera_3d"] = "four_corner"` and `CourtCalibration.floor_homography: list[list[float]] | None = None`
  - `REQUIRED_LANDMARK_KEYS: tuple[str, ...]` = `("net_left_top", "net_right_top", "center_left", "center_right", "attack_right", "attack_left")` in `vball_analyser.camera_calibration`
  - `OPTIONAL_LANDMARK_KEYS: tuple[str, ...]` = `("far_attack_left", "far_attack_right", "baseline_left", "baseline_right")` in `vball_analyser.camera_calibration`
  - `solve_camera_calibration(landmarks: list[CalibrationLandmark], image_width: int, image_height: int, net_height_m: float = 2.43) -> CameraCalibration`
  - `calibration_quality(reprojection_error_px: float) -> Literal["good", "fair", "check"]`
  - `project_image_to_floor(cal: CameraCalibration, x_px: float, y_px: float) -> tuple[float, float]`
  - `project_image_to_net(cal: CameraCalibration, x_px: float, y_px: float) -> tuple[float, float]`
  - `project_world_to_image(cal: CameraCalibration, x_m: float, y_m: float, z_m: float) -> tuple[float, float] | None`
  - `project_court_wireframe(cal: CameraCalibration) -> dict[str, list[list[tuple[float, float]]]]`

- [ ] **Step 1: Write failing tests in `tests/test_camera_calibration.py`**

```python
import math
import cv2
import numpy as np
import pytest

from vball_analyser.camera_calibration import (
    REQUIRED_LANDMARK_KEYS,
    calibration_quality,
    project_court_wireframe,
    project_image_to_floor,
    project_image_to_net,
    solve_camera_calibration,
)
from vball_analyser.models import CalibrationLandmark


def _synthetic_camera_landmarks(
    cam_pos_court: tuple[float, float, float],
    look_at_court: tuple[float, float, float],
    f_px: float,
    width: int = 1920,
    height: int = 1080,
    net_height_m: float = 2.43,
    keys: tuple[str, ...] = REQUIRED_LANDMARK_KEYS,
    noise_px: float = 0.0,
) -> tuple[list[CalibrationLandmark], np.ndarray, np.ndarray, np.ndarray]:
    """Build exact synthetic pinhole projections in right-handed (x_m, -y_m, z_m) coordinates."""
    world_map = {
        "net_left_top": (0.0, 0.0, net_height_m),
        "net_right_top": (9.0, 0.0, net_height_m),
        "center_left": (0.0, 0.0, 0.0),
        "center_right": (9.0, 0.0, 0.0),
        "attack_right": (9.0, 3.0, 0.0),
        "attack_left": (0.0, 3.0, 0.0),
        "far_attack_left": (0.0, -3.0, 0.0),
        "far_attack_right": (9.0, -3.0, 0.0),
        "baseline_left": (0.0, 9.0, 0.0),
        "baseline_right": (9.0, 9.0, 0.0),
    }
    C = np.array([cam_pos_court[0], -cam_pos_court[1], cam_pos_court[2]], dtype=np.float64)
    target = np.array([look_at_court[0], -look_at_court[1], look_at_court[2]], dtype=np.float64)
    fwd = target - C
    fwd /= np.linalg.norm(fwd)
    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_world)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])
    t = -R @ C
    K = np.array([[f_px, 0.0, width / 2.0], [0.0, f_px, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    rng = np.random.default_rng(42)
    landmarks = []
    for k in keys:
        xm, ym, zm = world_map[k]
        p_cam = R @ np.array([xm, -ym, zm], dtype=np.float64) + t
        uv = K @ (p_cam / p_cam[2])
        if noise_px > 0:
            uv[0] += rng.normal(0.0, noise_px)
            uv[1] += rng.normal(0.0, noise_px)
        landmarks.append(CalibrationLandmark(key=k, x=float(uv[0]), y=float(uv[1])))
    return landmarks, K, R, t


@pytest.mark.parametrize(
    "name,cam_pos,look_at,f_px",
    [
        ("centered_baseline", (4.5, 13.0, 2.2), (4.5, 0.0, 1.2), 1400.0),
        ("steep_corner", (11.5, 9.5, 3.0), (4.5, 1.0, 1.0), 1250.0),
        ("high_balcony", (2.0, 11.0, 7.5), (4.5, 1.5, 0.8), 1600.0),
        ("cropped_baseline_close", (8.5, 8.2, 4.5), (4.5, 0.5, 1.2), 1500.0),
    ],
)
def test_solve_camera_calibration_recovers_pose_and_projections(name, cam_pos, look_at, f_px):
    landmarks, K, R, t = _synthetic_camera_landmarks(cam_pos, look_at, f_px)
    cal = solve_camera_calibration(landmarks, image_width=1920, image_height=1080, net_height_m=2.43)

    assert cal.reprojection_error_px < 0.5
    assert calibration_quality(cal.reprojection_error_px) == "good"
    assert abs(cal.focal_length_px - f_px) / f_px < 0.03
    assert abs(cal.camera_height_m - cam_pos[2]) < 0.25
    assert abs(cal.camera_position_m[0] - cam_pos[0]) < 0.25
    assert abs(cal.camera_position_m[1] - cam_pos[1]) < 0.35

    # Floor projection accuracy all the way to the 9m baseline (even when baseline not in landmarks)
    p_cam_floor = R @ np.array([2.5, -7.5, 0.0]) + t
    u_f, v_f = (K @ (p_cam_floor / p_cam_floor[2]))[:2]
    x_m, y_m = project_image_to_floor(cal, float(u_f), float(v_f))
    assert abs(x_m - 2.5) < 0.08
    assert abs(y_m - 7.5) < 0.12

    # Net-plane projection accuracy above the tape
    p_cam_net = R @ np.array([1.2, 0.0, 3.15]) + t
    u_n, v_n = (K @ (p_cam_net / p_cam_net[2]))[:2]
    nx_m, nz_m = project_image_to_net(cal, float(u_n), float(v_n))
    assert abs(nx_m - 1.2) < 0.05
    assert abs(nz_m - 3.15) < 0.05


def test_solve_with_optional_landmarks_and_noise():
    keys = REQUIRED_LANDMARK_KEYS + ("far_attack_left", "far_attack_right")
    landmarks, _, _, _ = _synthetic_camera_landmarks((10.0, 10.5, 5.0), (4.5, 0.5, 1.0), 1350.0, keys=keys, noise_px=1.5)
    cal = solve_camera_calibration(landmarks, 1920, 1080, net_height_m=2.24)
    assert cal.reprojection_error_px < 4.0
    assert cal.net_height_m == 2.24


def test_rejects_inverted_net_or_twisted_floor_quad():
    landmarks, _, _, _ = _synthetic_camera_landmarks((4.5, 12.0, 2.5), (4.5, 0.0, 1.0), 1400.0)
    # Flip net_left_top below center_left
    bad_net = [
        CalibrationLandmark(key=lm.key, x=lm.x, y=lm.y + 400.0) if lm.key == "net_left_top" else lm
        for lm in landmarks
    ]
    with pytest.raises(ValueError, match="above"):
        solve_camera_calibration(bad_net, 1920, 1080)

    # Swap attack_left and attack_right to twist floor quad
    lm_map = {lm.key: lm for lm in landmarks}
    twisted = [
        CalibrationLandmark(key="attack_left", x=lm_map["attack_right"].x, y=lm_map["attack_right"].y)
        if lm.key == "attack_left"
        else (
            CalibrationLandmark(key="attack_right", x=lm_map["attack_left"].x, y=lm_map["attack_left"].y)
            if lm.key == "attack_right"
            else lm
        )
        for lm in landmarks
    ]
    with pytest.raises(ValueError, match="convex"):
        solve_camera_calibration(twisted, 1920, 1080)


def test_wireframe_clips_segments_behind_camera_plane():
    # Camera standing at y=6.5m (inside the 9m court, looking toward net) so baseline y=9.0m is behind camera
    landmarks, _, _, _ = _synthetic_camera_landmarks((7.5, 6.5, 3.2), (4.5, 0.5, 1.0), 1200.0)
    cal = solve_camera_calibration(landmarks, 1920, 1080)
    wf = project_court_wireframe(cal)
    assert "floor" in wf and "net" in wf
    for group in wf.values():
        for seg in group:
            assert len(seg) == 2
            for x, y in seg:
                assert math.isfinite(x) and math.isfinite(y)
                assert abs(x) < 1e5 and abs(y) < 1e5
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_camera_calibration.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vball_analyser.camera_calibration'`

- [ ] **Step 3: Add `CalibrationLandmark` and `CameraCalibration` models to `src/vball_analyser/models.py`**

Add `CalibrationLandmark` and `CameraCalibration` with the exact fields in the Interfaces block, add `camera_calibration: CameraCalibration | None = None` to `AnalysisSession`, and expand `CourtCalibration.method` to `Literal["net", "four_corner", "camera_3d"]` with `floor_homography: list[list[float]] | None = None`.

- [ ] **Step 4: Implement `src/vball_analyser/camera_calibration.py`**

Implement:
- `landmark_world_point(key: str, net_height_m: float) -> tuple[float, float, float]` mapping the 6 required + 4 optional keys to court `(x_m, y_m, z_m)`.
- Validation in `solve_camera_calibration`: require all 6 `REQUIRED_LANDMARK_KEYS`, reject duplicate/unknown/non-finite keys, validate `net_height_m ∈ [1.8, 2.7]`, validate 4 floor corners form a non-degenerate convex quad, validate `net_left_top.y < center_left.y - 8` and `net_right_top.y < center_right.y - 8`.
- Focal-length sweep over 15 log-spaced candidates in `[0.4 * W, 2.5 * W]` using `cv2.solvePnP(..., flags=cv2.SOLVEPNP_EPNP)` + `SOLVEPNP_ITERATIVE` refinement, keeping the lowest-RMSE physically valid pose (`z_cam > 0.2`, `y_cam > 0.0`).
- Nonlinear refinement with `scipy.optimize.least_squares` (TRF, bounds `f ∈ [0.25 * W, 4.0 * W]`) minimizing 2D reprojection residuals.
- Physical sanity check (`z_cam > 0.15`, `y_cam > 0.0`, finite RMSE) and computation of `camera_position_m`, `camera_height_m`, `lateral_angle_deg = degrees(atan2(x_cam - 4.5, y_cam))`, `vertical_pitch_deg = degrees(asin(clip(-fwd_z, -1, 1)))` where `fwd = R[2, :]`.
- Exact 3×3 homographies from `P = K [r_1, r_2, r_3, t]` (remembering `Y_w = -y_m`):
  - `floor_homography_inv = K @ np.column_stack([R[:, 0], -R[:, 1], t])` (court `(x_m, y_m)` → image), `floor_homography = inv(floor_homography_inv)`.
  - `net_homography_inv = K @ np.column_stack([R[:, 0], R[:, 2], t])` (net `(x_m, z_m)` → image), `net_homography = inv(net_homography_inv)`.
- `project_court_wireframe(cal)` returning `{"floor": [...], "net": [...], "antennas": [...]}` where each 3D segment is clipped in camera space against `Z_cam >= 0.2` before projection so segments behind the camera never wrap around.

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_camera_calibration.py -v`
Expected: PASS (all 7 tests green)

- [ ] **Step 6: Commit**

```bash
git add src/vball_analyser/models.py src/vball_analyser/camera_calibration.py tests/test_camera_calibration.py
git commit -m "feat: add 3D pinhole camera calibration solver and models"
```

---

### Task 2: Perspective-Correct Set & Hit Geometry (`calibration.py`, `biomechanics.py`, `trajectory.py`)

**Files:**
- Modify: `src/vball_analyser/calibration.py:49-101`
- Modify: `src/vball_analyser/biomechanics.py:139-151,380-410,443-770`
- Modify: `src/vball_analyser/trajectory.py:125-405`
- Test: `tests/test_calibration.py`, `tests/test_biomechanics.py`

**Interfaces:**
- Consumes: `CameraCalibration` from `vball_analyser.models`, `project_image_to_floor`, `project_image_to_net` from `vball_analyser.camera_calibration`
- Produces:
  - `height_above_tape(cal: NetCalibration, x: float, y: float, camera_cal: CameraCalibration | None = None) -> tuple[float, float | None]`
  - `normalized_net_u(cal: NetCalibration, x: float, y: float | None = None, camera_cal: CameraCalibration | None = None) -> float`
  - `classify_attack_zone(cal: NetCalibration, x: float, team_side: Literal["ours", "opponent"] = "ours", y: float | None = None, camera_cal: CameraCalibration | None = None) -> str`
  - `compute_pin_distance_m(cal: NetCalibration, x: float | None, y: float | None = None, camera_cal: CameraCalibration | None = None) -> float | None`
  - `net_gap_cm(cal: NetCalibration, x1: float, x2: float, camera_cal: CameraCalibration | None = None) -> float | None`
  - `classify_court_sides(tracks: list[PlayerTrack], calibration: NetCalibration, camera_cal: CameraCalibration | None = None) -> list[PlayerTrack]`
  - `analyse_play_full(..., camera_cal: CameraCalibration | None = None)`
  - `fit_setting_path(..., camera_cal: CameraCalibration | None = None)`

- [ ] **Step 1: Write failing tests in `tests/test_calibration.py` and `tests/test_biomechanics.py`**

Add tests using a synthetic steep corner + high balcony `CameraCalibration`:
- `test_height_above_tape_and_zone_perspective_correct_from_corner`: project `(x_m=1.0, y_m=0.0, z_m=3.13)` (70 cm above 2.43m tape, Zone 4, 1.0 m from left antenna) and `(x_m=8.0, y_m=0.0, z_m=3.13)` (70 cm above tape, Zone 2, 1.0 m from right antenna) from a corner camera; verify `height_above_tape(..., camera_cal=cam)[1]` is within `±3 cm` of `70.0` on *both* sides (whereas 2D `NetCalibration` skews them), `classify_attack_zone` returns `"Zone 4 (Left)"` and `"Zone 2 (Right)"`, `compute_pin_distance_m` is within `±0.1 m` of `1.0`, and `net_gap_cm` between `(x_m=4.0, z=2.43)` and `(x_m=4.6, z=2.43)` is within `±3 cm` of `60.0`.
- `test_classify_court_sides_and_back_row_from_high_balcony`: project a near-side front-row player's feet at `(4.5, 1.5, 0.0)`, a near-side back-row player's feet at `(4.5, 4.2, 0.0)`, and a far-side blocker's feet at `(4.5, -1.2, 0.0)` from a high balcony (`z=7.5m`); verify `classify_court_sides(..., camera_cal=cam)` classifies near players as `"attacking"` and far player as `"blocking"`, and `analyse_play_full(..., camera_cal=cam)` marks the `y=4.2m` hitter as `is_back_row_approximate=True` and the `y=1.5m` hitter as `False`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_calibration.py tests/test_biomechanics.py -k "perspective_correct or high_balcony" -v`
Expected: FAIL with `TypeError` (unexpected keyword argument `camera_cal`)

- [ ] **Step 3: Update `src/vball_analyser/calibration.py`**

Add optional `camera_cal: CameraCalibration | None = None` to `height_above_tape`, `normalized_net_u`, `classify_attack_zone`, `compute_pin_distance_m`, and add `net_gap_cm(cal, x1, x2, camera_cal=None)`. When `camera_cal` is provided, project onto the net plane via `project_image_to_net`; fall back to existing `NetCalibration` formulas when `camera_cal is None`.

- [ ] **Step 4: Update `src/vball_analyser/biomechanics.py` and `src/vball_analyser/trajectory.py`**

Thread `camera_cal: CameraCalibration | None = None` through `classify_court_sides`, `_compute_system_state`, `analyse_play_full`, and `fit_setting_path`:
- In `classify_court_sides`: when `camera_cal` is set, project `(x_med, y_p90)` via `project_image_to_floor` → `"attacking"` if `y_m >= -0.15` else `"blocking"`.
- In `analyse_play_full`: pass `camera_cal` to `classify_court_sides`, `height_above_tape`, `compute_pin_distance_m`, `net_gap_cm` (for `seam_gap_cm`), `_compute_system_state` (using floor-projected `y_m <= 2.5` and `3.5 <= x_m <= 7.6`), and `is_back_row` (using floor-projected `y_m > 3.0`).
- In `fit_setting_path`: pass `camera_cal` to `height_above_tape` for `peak_height_cm`.

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_calibration.py tests/test_biomechanics.py tests/test_trajectory.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/vball_analyser/calibration.py src/vball_analyser/biomechanics.py src/vball_analyser/trajectory.py tests/test_calibration.py tests/test_biomechanics.py
git commit -m "feat: use 3D camera calibration for perspective-correct Set & Hit geometry"
```

---

### Task 3: 3D Floor Homography Integration in `serve_geometry.py`

**Files:**
- Modify: `src/vball_analyser/serve_geometry.py:199-238`
- Test: `tests/test_serve_geometry.py`

**Interfaces:**
- Consumes: `CameraCalibration`, `CourtCalibration` from `vball_analyser.models`
- Produces:
  - `court_calibration_from_camera(camera_cal: CameraCalibration) -> CourtCalibration` in `vball_analyser.serve_geometry`
  - `compute_court_homography(cal: CourtCalibration) -> tuple[np.ndarray, np.ndarray]` (uses `cal.floor_homography` directly when `cal.method == "camera_3d"` and `cal.floor_homography` is present)

- [ ] **Step 1: Write failing test in `tests/test_serve_geometry.py`**

Add `test_court_calibration_from_camera_uses_exact_3d_floor_homography`: solve a corner `CameraCalibration`, convert via `court_calibration_from_camera(cam)`, verify `cal.method == "camera_3d"`, `cal.floor_homography` is 3×3, and `project_image_to_court(H, u, v)` matches `project_image_to_floor(cam, u, v)` to within `0.001 m`.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_serve_geometry.py::test_court_calibration_from_camera_uses_exact_3d_floor_homography -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement `court_calibration_from_camera` and update `compute_court_homography` in `src/vball_analyser/serve_geometry.py`**

- `court_calibration_from_camera(camera_cal)` extracts `front_left`, `front_right`, `attack_right`, `attack_left`, `net_left_top`, `net_right_top` from `camera_cal.landmarks` and sets `method="camera_3d"`, `net_height_m=camera_cal.net_height_m`, `floor_homography=camera_cal.floor_homography`, `is_calibrated=True`.
- `compute_court_homography(cal)` checks if `cal.method == "camera_3d" and cal.floor_homography is not None`: converts to `np.ndarray` (`float64`), verifies finite + invertible, and returns `(H, np.linalg.inv(H))`; otherwise runs existing 4-corner `cv2.getPerspectiveTransform`. Preserve `floor_homography` in `normalize_court_calibration`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_serve_geometry.py tests/test_serve_detector.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/vball_analyser/serve_geometry.py tests/test_serve_geometry.py
git commit -m "feat: integrate 3D floor homography into serve_geometry"
```

---

### Task 4: Unified Storage, Play Recomputation & Serve Session Sync

**Files:**
- Modify: `src/vball_analyser/storage.py:153-230`
- Modify: `src/vball_analyser/serve_storage.py:207-225`
- Test: `tests/test_serve_storage.py`, `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `solve_camera_calibration` from `vball_analyser.camera_calibration`, `court_calibration_from_camera` from `vball_analyser.serve_geometry`
- Produces:
  - `SessionStore.save_camera_calibration(self, session_id: str, landmarks: list[CalibrationLandmark], net_height_m: float = 2.43) -> AnalysisSession`
  - `ServeSessionStore.sync_camera_calibration(self, video_session_id: str, camera_cal: CameraCalibration) -> int` (returns count of linked serve sessions synced)

- [ ] **Step 1: Write failing tests in `tests/test_serve_storage.py` and `tests/test_pipeline.py`**

- `test_save_camera_calibration_updates_net_and_recomputes_cached_plays` in `tests/test_pipeline.py`: save a session with a cached play, call `store.save_camera_calibration(session_id, landmarks, net_height_m=2.43)`, assert `session.camera_calibration is not None`, `session.calibration.is_manual is True`, `session.calibration.left_point` matches `net_left_top`, and play metrics recompute without invoking YOLO.
- `test_sync_camera_calibration_updates_linked_serve_sessions` in `tests/test_serve_storage.py`: create two serve sessions (one linked to `video_session_id`, one unlinked), call `serve_store.sync_camera_calibration(video_session_id, cam_cal)`, assert only the linked session's `court_calibration.method == "camera_3d"` and `is_calibrated is True`.
- `test_legacy_session_json_without_camera_calibration_loads_cleanly` in `tests/test_pipeline.py`: write a legacy `session.json` missing `camera_calibration`, verify `store.load_session` returns `camera_calibration is None`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_pipeline.py tests/test_serve_storage.py -k "save_camera_calibration or sync_camera_calibration or legacy_session_json" -v`
Expected: FAIL with `AttributeError`

- [ ] **Step 3: Implement `save_camera_calibration` in `storage.py` and `sync_camera_calibration` in `serve_storage.py`**

- In `SessionStore._reanalyse_play`, pass `camera_cal=session.camera_calibration` into `analyse_play_full`, `classify_attack_zone`, and `fit_setting_path`.
- In `SessionStore.save_camera_calibration`, solve `CameraCalibration`, set `session.camera_calibration`, update `session.calibration` (`NetCalibration` from `net_left_top`/`net_right_top`/`net_height_m`, `is_manual=True`), recompute all plays from cached tracks/ball detections, and persist.
- In `ServeSessionStore.sync_camera_calibration`, iterate saved serve sessions matching `video_session_id`, update `court_calibration = court_calibration_from_camera(camera_cal)`, and save.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_pipeline.py tests/test_serve_storage.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/vball_analyser/storage.py src/vball_analyser/serve_storage.py tests/test_pipeline.py tests/test_serve_storage.py
git commit -m "feat: persist unified camera calibration and sync linked serve sessions"
```

---

### Task 5: Mandatory Calibration Gate & Camera Calibration API (`app.py`)

**Files:**
- Modify: `src/vball_analyser/app.py:55-120,285-370,480-560,655-735,928-1070`
- Test: `tests/test_serve_api.py`, `tests/test_api_security.py`

**Interfaces:**
- Consumes: `solve_camera_calibration`, `calibration_quality`, `project_court_wireframe` from `vball_analyser.camera_calibration`; `SessionStore.save_camera_calibration`; `ServeSessionStore.sync_camera_calibration`
- Produces:
  - `POST /api/sessions/{session_id}/camera-calibration` → `{ "session": AnalysisSession, "wireframe": dict, "quality": str }`
  - `POST /api/sessions/{session_id}/camera-calibration/preview` → `{ "camera_calibration": CameraCalibration, "wireframe": dict, "quality": str }`
  - `GET /api/serve-sessions/{serve_session_id}` payload includes `"camera_calibration": CameraCalibration | None` and `"wireframe": dict | None` from linked video session
  - `GET /api/sessions/{session_id}` payload includes `"wireframe": dict | None` when `camera_calibration` is present (or keep `AnalysisSession` JSON and return wireframe from calibration endpoints — keep `GET /api/sessions/{session_id}` returning `session.model_dump()` plus optional `"wireframe"` key so existing callers don't break)
  - Mandatory calibration gating: `POST /api/sessions/upload` and `POST /api/sessions/local` prepare web MP4 only (never auto-analyse or call `auto_detect_net_tape`); `POST /api/sessions/{session_id}/rerun`, `POST /api/sessions/{session_id}/plays/add`, and `POST /api/serve-sessions/{serve_session_id}/auto-detect` return `400` if uncalibrated.

- [ ] **Step 1: Write failing API tests in `tests/test_serve_api.py` and `tests/test_api_security.py`**

Add tests:
- `test_upload_and_local_load_start_uncalibrated_without_auto_analysis`: load a video, assert `status == "ready"` (or web-preparing), `camera_calibration is None`, `plays == []`, and `POST /api/sessions/{id}/rerun` returns `400` with `"Calibrate the camera"`.
- `test_camera_calibration_preview_and_save_syncs_serve_session`: call `POST /api/sessions/{id}/camera-calibration/preview` (assert `200`, `wireframe`, `quality == "good"`, session on disk still uncalibrated); then call `POST /api/sessions/{id}/camera-calibration` (assert `200`, `session.camera_calibration.is_calibrated is True`); link/fetch a `ServeSession` and assert its `court_calibration.method == "camera_3d"` and `camera_calibration` is present; assert `POST /api/sessions/{id}/rerun` is now accepted.
- `test_camera_calibration_preview_returns_422_on_degenerate_points`: send twisted/inverted landmarks to `/preview` and assert `422`.
- `test_csrf_enforced_on_camera_calibration_endpoints` in `tests/test_api_security.py`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_serve_api.py tests/test_api_security.py -k "camera_calibration or uncalibrated" -v`
Expected: FAIL (404 / wrong status)

- [ ] **Step 3: Implement endpoints, sync, and mandatory calibration gating in `src/vball_analyser/app.py`**

- Add `CameraCalibrationRequest(landmarks: list[CalibrationLandmark], net_height_m: float = Field(default=2.43, ge=1.8, le=2.7))`.
- Update `upload_video` and `load_local_video`: do not call `auto_detect_net_tape` or `_schedule_analysis`; prepare web MP4 via `ensure_web_playable_mp4` / `_schedule_web_prepare` and leave `camera_calibration = None`, `analysed_ranges = None`.
- Update `_run_analysis`: remove `auto_detect_net_tape` auto-call; pass `camera_cal=latest.camera_calibration` into `analyse_play_full`, `classify_attack_zone`, and `fit_setting_path`.
- Gate `rerun_session_detection` and `add_play` on `session.camera_calibration is not None and session.camera_calibration.is_calibrated` (return `400`: `"Calibrate the camera before running analysis."`).
- Gate `trigger_serve_auto_detect` on linked video's `camera_calibration` (or legacy `sess.court_calibration.is_calibrated` for backward compatibility).
- When linking a video session in `create_serve_session` / `update_serve_session`, if the linked `AnalysisSession` already has `camera_calibration`, immediately sync `court_calibration = court_calibration_from_camera(...)`.
- Add `POST /api/sessions/{session_id}/camera-calibration/preview` (CSRF-protected, stateless, returns `422` on `ValueError`) and `POST /api/sessions/{session_id}/camera-calibration` (CSRF-protected, saves, recomputes cached plays, calls `serve_store.sync_camera_calibration`, returns `{ session, wireframe, quality }`).
- Update any existing tests in `tests/test_pipeline.py` or `tests/test_serve_api.py` that relied on upload auto-starting analysis without calibration.

- [ ] **Step 4: Run full backend test suite**

Run: `uv run pytest -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/vball_analyser/app.py tests/test_serve_api.py tests/test_api_security.py tests/test_pipeline.py
git commit -m "feat: add unified camera calibration API and mandatory calibration gate"
```

---

### Task 6: Shared Interactive Calibration & Drag-to-Adjust Frontend Controller

**Files:**
- Create: `src/vball_analyser/static/camera_calibration.js`
- Create: `tests/test_camera_calibration_ui.mjs`

**Interfaces:**
- Consumes: `/api/sessions/{session_id}/camera-calibration/preview`, `/api/sessions/{session_id}/camera-calibration`, `media_player.js` coordinate mapping
- Produces:
  - `window.VBallCameraCalibration` (and ES-exportable pure helpers for `node --test`):
    - `REQUIRED_LANDMARKS` (6 ordered definitions with `key`, `shortLabel`, `prompt`)
    - `OPTIONAL_LANDMARKS` (4 definitions: `far_attack_left`, `far_attack_right`, `baseline_left`, `baseline_right`)
    - `formatCalibrationBadge(cameraCal)` → e.g. `"Calibrated · 1.6px · 24°R, 19°↓"` or `"Uncalibrated"`
    - `createCalibrationState(existingCal)` → `{ phase: "place" | "adjust", landmarks: Map, activeOptionalKey, netHeightM, wireframe, previewCal, quality, error, seq }`
    - `applyPreviewResponse(state, seq, response)` → ignores stale responses where `seq < state.latestAppliedSeq`
    - `hitTestHandle(landmarks, px, py, radiusPx)` → returns matching landmark `key` or `null`
    - `drawWireframeOverlay(ctx, wireframe, toCanvasPt, options)` → draws floor lines, net tape, antennas
    - `drawCalibrationHandles(ctx, state, toCanvasPt, dragState)` → draws labeled handles + magnified loupe when dragging
    - `mountCameraCalibrationController(opts)` → interactive controller handling click-to-place, undo, post-selection drag-to-adjust, optional point add/remove, net height change re-preview, Save/Reset/Cancel

- [ ] **Step 1: Write failing Node tests in `tests/test_camera_calibration_ui.mjs`**

Test:
- Guided placement advances through the 6 `REQUIRED_LANDMARKS` and transitions automatically to `phase === "adjust"` (not auto-saving!) on the 6th click.
- Re-opening with an existing `camera_calibration` enters `phase === "adjust"` immediately with all handles populated.
- Dragging a handle updates its `(x, y)` coordinates and increments `seq`; `applyPreviewResponse` discards an older `seq` arriving out of order.
- Changing `netHeightM` in Adjust mode marks preview dirty / triggers a new preview request with the updated `net_height_m`.
- `formatCalibrationBadge` formats lateral direction (`L` / `R` / `Center`), downward pitch, and reprojection error cleanly.

- [ ] **Step 2: Run Node tests to verify they fail**

Run: `node --test tests/test_camera_calibration_ui.mjs`
Expected: FAIL with `ERR_MODULE_NOT_FOUND`

- [ ] **Step 3: Implement `src/vball_analyser/static/camera_calibration.js`**

Implement the pure state/helper functions (exported for both browser `window.VBallCameraCalibration` and Node tests via dual UMD/ESM or clean module pattern matching existing `test_media_player.mjs` / `test_studio_analytics_ui.mjs`) plus the interactive canvas controller:
- Pointer down/move/up for drag handles (hit-test radius `14 px` in CSS pixels, cursor feedback, magnified 3× crosshair loupe drawn from the `<video>` element offset from cursor while dragging).
- Throttled (~60 ms) `/preview` requests with monotonic `seq` guard so out-of-order responses never revert the wireframe.
- Net height change handler that immediately re-runs `/preview` with the new `net_height_m`.
- Optional landmark pills (`+ Far 3m L`, `+ Far 3m R`, `+ Baseline L`, `+ Baseline R`) to add/click or remove extra points in Adjust mode.

- [ ] **Step 4: Run Node tests to verify they pass**

Run: `node --test tests/test_camera_calibration_ui.mjs`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/vball_analyser/static/camera_calibration.js tests/test_camera_calibration_ui.mjs
git commit -m "feat: add shared interactive camera calibration and drag-to-adjust controller"
```

---

### Task 7: Wire Unified Calibration UI & Mandatory Gating into Both Tabs

**Files:**
- Modify: `src/vball_analyser/static/index.html:58-118,325-358`
- Modify: `src/vball_analyser/static/styles.css`
- Modify: `src/vball_analyser/static/app.js`
- Modify: `src/vball_analyser/static/serve_tab.js`
- Test: `tests/test_media_player_frontend.py`, `tests/test_studio_analytics_ui.mjs`, `tests/test_serve_vulnerability_ui.mjs`

**Interfaces:**
- Consumes: `window.VBallCameraCalibration` from `static/camera_calibration.js`, `/api/sessions/{id}/camera-calibration` and `/preview`
- Produces: Unified **Calibrate Camera / Adjust Calibration** button, net height selector, status badge, calibration adjust bar (Save / Reset / Undo / Cancel + optional point pills + live camera pose & error readout), and mandatory calibration gating in both tabs.

- [ ] **Step 1: Update `src/vball_analyser/static/index.html` and `src/vball_analyser/static/styles.css`**

- In Set & Hit Studio toolbar: replace `Calibrate Net` button with `Calibrate Camera` (`id="calibrateCameraBtn"`), add `Calibration Lines` toggle pill (`id="studioToggleCalOverlayBtn"`), keep `netHeightSelect` and `calScaleBadge`.
- In Serve Distribution toolbar: replace `Calibrate via Net (3 Clicks)` and `4-Corner Floor` buttons with a single `Calibrate Camera` button (`id="serveCalibrateCameraBtn"`), keeping `toggleCalOverlayBtn` and `serveCalBadge`.
- Add a compact calibration dock above/below the shared video stage (visible only while calibrating/adjusting) showing: active step prompt + mini court landmark guide, optional point pills, live error + camera pose readout (`Height · Lateral · Pitch`), and **Undo / Reset / Save Calibration / Cancel (Esc)** buttons.
- Include `<script src="/static/camera_calibration.js"></script>` before `app.js` and `serve_tab.js`.

- [ ] **Step 2: Wire `src/vball_analyser/static/app.js` and `src/vball_analyser/static/serve_tab.js`**

- Both tabs instantiate/share the unified calibration controller against the active video session ID.
- Saving calibration updates `state.session`, refreshes Set & Hit Studio plays/overlays, and notifies `serve_tab.js` (via custom event or shared callback) so Serve Distribution's badge, wireframe overlay, and Auto-Detect button unlock immediately without reloading.
- Mandatory calibration gating:
  - When active video session has no `camera_calibration`: highlight `Calibrate Camera` as primary CTA, disable `rerunDetectionBtn` ("Calibrate camera first"), disable `autoDetectServesBtn`, and block video-click serve recording with a clear status message.
  - When calibrated: button label reads `Adjust Calibration`, badge shows `formatCalibrationBadge(session.camera_calibration)`, and saved 3D wireframe draws when `Calibration Lines` is active.
- Changing `netHeightSelect` while in Adjust mode updates the calibration controller's `netHeightM` and triggers live re-preview.

- [ ] **Step 3: Run all Python and Node test suites**

Run:
```bash
uv run pytest -v
node --test tests/test_camera_calibration_ui.mjs tests/test_media_player.mjs tests/test_studio_analytics_ui.mjs tests/test_serve_vulnerability_ui.mjs
```
Expected: ALL PASS

- [ ] **Step 4: Commit**

```bash
git add src/vball_analyser/static/index.html src/vball_analyser/static/styles.css src/vball_analyser/static/app.js src/vball_analyser/static/serve_tab.js
git commit -m "feat: unify camera calibration UI and mandatory gating across both tabs"
```
