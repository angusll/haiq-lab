"""Tests for net top-tape calibration and geometry calculations."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from vball_analyser.calibration import (
    auto_detect_net_tape,
    classify_attack_zone,
    cm_per_px,
    compute_pin_distance_m,
    height_above_tape,
    net_gap_cm,
    net_ground_y_at,
    normalized_net_u,
    tape_y_at,
)
from vball_analyser.camera_calibration import (
    REQUIRED_LANDMARK_KEYS,
    landmark_world_point,
    project_world_to_image,
    solve_camera_calibration,
)
from vball_analyser.models import CalibrationLandmark, CameraCalibration, NetCalibration, Point2D
from vball_analyser.video_io import iter_video_frames


def test_tilted_calibration_interpolation_and_zones() -> None:
    cal = NetCalibration(
        left_point=Point2D(x=100.0, y=300.0),
        right_point=Point2D(x=1000.0, y=345.0),
        net_height_m=2.43,
        is_manual=True,
    )
    assert tape_y_at(cal, 550.0) == pytest.approx(322.5, abs=0.1)

    px_above, cm_above = height_above_tape(cal, 550.0, 272.5)
    assert px_above == pytest.approx(50.0, abs=0.1)
    span = math.hypot(900.0, 45.0)
    expected_cm = 50.0 * (900.0 / span)
    assert cm_above == pytest.approx(expected_cm, abs=0.2)
    assert cm_per_px(cal) == pytest.approx(900.0 / span, rel=1e-4)

    # Below tape yields negative height
    px_below, _ = height_above_tape(cal, 550.0, 350.0)
    assert px_below < 0

    assert net_ground_y_at(cal, 550.0) > 322.5
    assert classify_attack_zone(cal, 250.0) == "Zone 4 (Left)"
    assert classify_attack_zone(cal, 550.0) == "Zone 3 (Middle)"
    assert classify_attack_zone(cal, 880.0) == "Zone 2 (Right)"


def test_mirrored_attack_zones_and_pin_distance_reversed_clicks() -> None:
    cal = NetCalibration(left_point=Point2D(x=100.0, y=300.0), right_point=Point2D(x=1000.0, y=300.0), is_manual=True)
    swapped = NetCalibration(left_point=cal.right_point, right_point=cal.left_point, is_manual=True)
    cases = [
        (0.10, "Zone 4 (Left)", "Opp Zone 2 (Right)", 0.9),
        (0.50, "Zone 3 (Middle)", "Opp Zone 3 (Middle)", None),
        (0.92, "Zone 2 (Right)", "Opp Zone 4 (Left)", 0.72),
    ]
    for c in (cal, swapped):
        for u, ours_zone, opp_zone, pin in cases:
            x = 100.0 + u * 900.0
            assert classify_attack_zone(c, x) == ours_zone
            assert classify_attack_zone(c, x, team_side="ours") == ours_zone
            assert classify_attack_zone(c, x, team_side="opponent") == opp_zone
            if pin is None:
                assert compute_pin_distance_m(c, x) is None
            else:
                assert compute_pin_distance_m(c, x) == pytest.approx(pin, abs=1e-6)
    assert compute_pin_distance_m(cal, None) is None

    # Degenerate zero-width calibration never divides by zero
    flat = NetCalibration(left_point=Point2D(x=500.0, y=300.0), right_point=Point2D(x=500.0, y=300.0))
    assert classify_attack_zone(flat, 120.0) == "Zone 3 (Middle)"
    assert compute_pin_distance_m(flat, 120.0) is None
    assert net_gap_cm(flat, 100.0, 200.0) is None


def test_auto_detect_tilted_net_tape(synthetic_clip: tuple[Path, dict]) -> None:
    clip_path, gt = synthetic_clip
    frames = [bgr for _idx, _ts, bgr in iter_video_frames(clip_path, sample_fps=4.0)]
    cal = auto_detect_net_tape(frames)

    gt_lx, gt_ly = gt["left_pt"]
    gt_rx, gt_ry = gt["right_pt"]

    def gt_tape_y(x: float) -> float:
        t = (x - gt_lx) / (gt_rx - gt_lx)
        return gt_ly + t * (gt_ry - gt_ly)

    for test_x in (320.0, 640.0, 960.0):
        assert abs(tape_y_at(cal, test_x) - gt_tape_y(test_x)) <= 4.0
    assert not cal.is_manual


def test_auto_detect_fallback_on_blank_frames() -> None:
    blank = [np.zeros((720, 1280, 3), dtype=np.uint8) for _ in range(3)]
    cal = auto_detect_net_tape(blank)
    assert cal.left_point.x < cal.right_point.x
    assert not cal.is_manual


def test_auto_detect_prefers_top_tape_over_bottom_tape() -> None:
    import cv2

    h, w = 576, 1168
    frame = np.full((h, w, 3), 135, dtype=np.uint8)
    # Top tape at y=200, bottom tape at y=275, vertical net mesh strictly between them
    cv2.line(frame, (180, 200), (980, 200), (235, 235, 235), 4)
    cv2.line(frame, (180, 275), (980, 275), (240, 240, 240), 4)
    for x in range(184, 980, 10):
        cv2.line(frame, (x, 204), (x, 271), (55, 55, 55), 1)
    for y in range(210, 270, 10):
        cv2.line(frame, (180, y), (980, y), (75, 75, 75), 1)

    cal = auto_detect_net_tape([frame, frame.copy(), frame.copy()])
    assert abs(tape_y_at(cal, 580.0) - 200.0) <= 6.0
    assert cal.net_band_px is not None
    assert abs(cal.net_band_px - 75.0) <= 6.0
    px_above, cm_above = height_above_tape(cal, 580.0, 125.0)
    assert px_above == pytest.approx(75.0, abs=6.0)
    assert cm_above is not None
    assert abs(cm_above - 100.0) <= 10.0


def _synthetic_corner_camera(
    cam_pos: tuple[float, float, float] = (13.0, 8.5, 3.0),
    look_at: tuple[float, float, float] = (4.5, 0.5, 1.2),
    f_px: float = 1250.0,
    width: int = 1920,
    height: int = 1080,
    net_height_m: float = 2.43,
) -> tuple[CameraCalibration, NetCalibration]:
    C = np.array([cam_pos[0], -cam_pos[1], cam_pos[2]], dtype=np.float64)
    target = np.array([look_at[0], -look_at[1], look_at[2]], dtype=np.float64)
    fwd = target - C
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])
    t = -R @ C
    K = np.array([[f_px, 0.0, width / 2.0], [0.0, f_px, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    landmarks: list[CalibrationLandmark] = []
    for key in REQUIRED_LANDMARK_KEYS:
        xm, ym, zm = landmark_world_point(key, net_height_m)
        p_cam = R @ np.array([xm, -ym, zm], dtype=np.float64) + t
        uv = K @ (p_cam / p_cam[2])
        landmarks.append(CalibrationLandmark(key=key, x=float(uv[0]), y=float(uv[1])))

    cam = solve_camera_calibration(landmarks, width, height, net_height_m=net_height_m)
    lm_map = {lm.key: lm for lm in landmarks}
    net_cal = NetCalibration(
        left_point=Point2D(x=lm_map["net_left_top"].x, y=lm_map["net_left_top"].y),
        right_point=Point2D(x=lm_map["net_right_top"].x, y=lm_map["net_right_top"].y),
        net_height_m=net_height_m,
        is_manual=True,
    )
    return cam, net_cal


def test_height_above_tape_and_zone_perspective_correct_from_corner() -> None:
    cam, net_cal = _synthetic_corner_camera()

    pt_z4 = project_world_to_image(cam, 1.0, 0.0, 3.13)
    pt_z2 = project_world_to_image(cam, 8.0, 0.0, 3.13)
    assert pt_z4 is not None and pt_z2 is not None
    x4, y4 = pt_z4
    x2, y2 = pt_z2

    # 2D NetCalibration severely skews heights from a steep corner angle
    _, cm4_2d = height_above_tape(net_cal, x4, y4)
    _, cm2_2d = height_above_tape(net_cal, x2, y2)
    assert cm4_2d is not None and cm2_2d is not None
    assert abs(cm2_2d - cm4_2d) > 25.0

    # 3D camera calibration restores uniform perspective-correct height on both sides
    _, cm4_3d = height_above_tape(net_cal, x4, y4, camera_cal=cam)
    _, cm2_3d = height_above_tape(net_cal, x2, y2, camera_cal=cam)
    assert cm4_3d == pytest.approx(70.0, abs=3.0)
    assert cm2_3d == pytest.approx(70.0, abs=3.0)

    assert classify_attack_zone(net_cal, x4, y=y4, camera_cal=cam) == "Zone 4 (Left)"
    assert classify_attack_zone(net_cal, x2, y=y2, camera_cal=cam) == "Zone 2 (Right)"
    assert classify_attack_zone(net_cal, x4, team_side="opponent", y=y4, camera_cal=cam) == "Opp Zone 2 (Right)"
    assert classify_attack_zone(net_cal, x2, team_side="opponent", y=y2, camera_cal=cam) == "Opp Zone 4 (Left)"

    assert compute_pin_distance_m(net_cal, x4, y=y4, camera_cal=cam) == pytest.approx(1.0, abs=0.1)
    assert compute_pin_distance_m(net_cal, x2, y=y2, camera_cal=cam) == pytest.approx(1.0, abs=0.1)

    gap_left = project_world_to_image(cam, 4.0, 0.0, 2.43)
    gap_right = project_world_to_image(cam, 4.6, 0.0, 2.43)
    assert gap_left is not None and gap_right is not None
    assert normalized_net_u(net_cal, gap_left[0], camera_cal=cam) == pytest.approx(4.0 / 9.0, abs=0.02)
    assert net_gap_cm(net_cal, gap_left[0], gap_right[0], camera_cal=cam) == pytest.approx(60.0, abs=3.0)

    # Uncalibrated CameraCalibration falls back cleanly to legacy NetCalibration
    uncal = cam.model_copy(update={"is_calibrated": False})
    assert height_above_tape(net_cal, x4, y4, camera_cal=uncal)[1] == pytest.approx(cm4_2d, abs=0.1)
    scale_2d = cm_per_px(net_cal)
    assert scale_2d is not None
    assert net_gap_cm(net_cal, 100.0, 200.0) == pytest.approx(100.0 * scale_2d, abs=0.2)
