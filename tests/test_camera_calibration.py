"""Tests for 3D pinhole camera calibration solver and models."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vball_analyser.camera_calibration import (
    OPTIONAL_LANDMARK_KEYS,
    REQUIRED_LANDMARK_KEYS,
    calibration_quality,
    landmark_world_point,
    project_court_wireframe,
    project_image_to_floor,
    project_image_to_net,
    project_world_to_image,
    solve_camera_calibration,
)
from vball_analyser.models import (
    AnalysisSession,
    CalibrationLandmark,
    CourtCalibration,
    NetCalibration,
    Point2D,
    VideoMetadata,
)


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
def test_solve_camera_calibration_recovers_pose_and_projections(
    name: str,
    cam_pos: tuple[float, float, float],
    look_at: tuple[float, float, float],
    f_px: float,
) -> None:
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

    # World-to-image forward projection round-trips cleanly
    uv_roundtrip = project_world_to_image(cal, 2.5, 7.5, 0.0)
    assert uv_roundtrip is not None
    assert abs(uv_roundtrip[0] - float(u_f)) < 0.5
    assert abs(uv_roundtrip[1] - float(v_f)) < 0.5


def test_solve_with_optional_landmarks_and_noise() -> None:
    keys = REQUIRED_LANDMARK_KEYS + ("far_attack_left", "far_attack_right")
    landmarks, _, _, _ = _synthetic_camera_landmarks(
        (10.0, 10.5, 5.0),
        (4.5, 0.5, 1.0),
        1350.0,
        net_height_m=2.24,
        keys=keys,
        noise_px=1.5,
    )
    cal = solve_camera_calibration(landmarks, 1920, 1080, net_height_m=2.24)
    assert cal.reprojection_error_px < 4.0
    assert cal.net_height_m == 2.24
    assert len(cal.landmarks) == 8

    # Solving those 2.24m landmarks under 2.43m net height yields noticeably worse reprojection error
    cal_wrong_net = solve_camera_calibration(landmarks, 1920, 1080, net_height_m=2.43)
    assert cal_wrong_net.reprojection_error_px > cal.reprojection_error_px + 2.0


def test_rejects_inverted_net_or_twisted_floor_quad() -> None:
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


def test_wireframe_clips_segments_behind_camera_plane() -> None:
    # Camera standing at y=6.5m (inside the 9m court, looking toward net) so near-right corner is behind camera
    landmarks, _, _, _ = _synthetic_camera_landmarks((7.5, 6.5, 3.2), (4.5, 0.5, 1.0), 1200.0)
    cal = solve_camera_calibration(landmarks, 1920, 1080)
    wf = project_court_wireframe(cal)
    assert "floor" in wf and "net" in wf and "antennas" in wf
    assert len(wf["floor"]) == 7  # near baseline crosses Z_cam = 0.2 and stays clipped
    assert len(wf["net"]) == 2
    assert len(wf["antennas"]) == 2
    for group in wf.values():
        for seg in group:
            assert len(seg) == 2
            for x, y in seg:
                assert math.isfinite(x) and math.isfinite(y)
                assert abs(x) < 1e5 and abs(y) < 1e5

    # Point behind camera plane returns None from project_world_to_image
    assert project_world_to_image(cal, 9.0, 9.0, 0.0) is None

    # Centered inside-court camera where the entire near baseline y=9.0m is behind Z_cam=0.2
    lms_centered_in, _, _, _ = _synthetic_camera_landmarks((4.5, 6.0, 2.5), (4.5, 0.0, 1.0), 1200.0)
    cal_in = solve_camera_calibration(lms_centered_in, 1920, 1080)
    wf_in = project_court_wireframe(cal_in)
    assert len(wf_in["floor"]) == 6  # near baseline skipped completely, sidelines clipped at Z_cam=0.2
    for group in wf_in.values():
        for seg in group:
            assert len(seg) == 2
            for x, y in seg:
                assert math.isfinite(x) and math.isfinite(y)
                assert abs(x) < 1e5 and abs(y) < 1e5


def test_projection_error_guards() -> None:
    landmarks, _, _, _ = _synthetic_camera_landmarks((4.5, 13.0, 2.2), (4.5, 0.0, 1.2), 1400.0)
    cal = solve_camera_calibration(landmarks, 1920, 1080)
    with pytest.raises(ValueError, match="finite"):
        project_image_to_floor(cal, float("nan"), 500.0)
    with pytest.raises(ValueError, match="finite"):
        project_image_to_net(cal, 500.0, float("inf"))
    assert project_world_to_image(cal, float("nan"), 0.0, 0.0) is None


def test_landmark_world_point_and_quality_tiers() -> None:
    for key in REQUIRED_LANDMARK_KEYS + OPTIONAL_LANDMARK_KEYS:
        pt = landmark_world_point(key, 2.24)
        assert len(pt) == 3
    assert landmark_world_point("net_left_top", 2.24) == (0.0, 0.0, 2.24)
    assert landmark_world_point("baseline_right", 2.43) == (9.0, 9.0, 0.0)
    with pytest.raises(ValueError, match="Unknown"):
        landmark_world_point("invalid_key", 2.43)

    assert calibration_quality(0.5) == "good"
    assert calibration_quality(4.0) == "good"
    assert calibration_quality(4.1) == "fair"
    assert calibration_quality(10.0) == "fair"
    assert calibration_quality(10.1) == "check"
    assert calibration_quality(float("nan")) == "check"


def test_validation_rejects_bad_inputs_and_angles_match_side() -> None:
    landmarks, _, _, _ = _synthetic_camera_landmarks((11.5, 9.5, 3.0), (4.5, 1.0, 1.0), 1250.0)

    # Missing required landmark
    with pytest.raises(ValueError, match="Missing"):
        solve_camera_calibration(landmarks[:-1], 1920, 1080)

    # Duplicate landmark
    with pytest.raises(ValueError, match="Duplicate"):
        solve_camera_calibration(landmarks + [landmarks[0]], 1920, 1080)

    # Unknown landmark
    with pytest.raises(ValueError, match="Unknown"):
        solve_camera_calibration(landmarks + [CalibrationLandmark(key="bogus", x=100.0, y=100.0)], 1920, 1080)

    # Non-finite coordinate
    bad_nan = [
        CalibrationLandmark(key=lm.key, x=float("nan"), y=lm.y) if lm.key == "center_left" else lm
        for lm in landmarks
    ]
    with pytest.raises(ValueError, match="finite"):
        solve_camera_calibration(bad_nan, 1920, 1080)

    # Out-of-range net height
    with pytest.raises(ValueError, match="net_height_m"):
        solve_camera_calibration(landmarks, 1920, 1080, net_height_m=1.2)

    # Non-positive image size
    with pytest.raises(ValueError, match="positive"):
        solve_camera_calibration(landmarks, 0, 1080)

    # Angle signs: right-side camera looking down has positive lateral_angle_deg and vertical_pitch_deg
    cal_right = solve_camera_calibration(landmarks, 1920, 1080)
    assert cal_right.lateral_angle_deg > 20.0
    assert cal_right.vertical_pitch_deg > 5.0

    # Left-side camera has negative lateral_angle_deg
    left_lms, _, _, _ = _synthetic_camera_landmarks((2.0, 11.0, 7.5), (4.5, 1.5, 0.8), 1600.0)
    cal_left = solve_camera_calibration(left_lms, 1920, 1080)
    assert cal_left.lateral_angle_deg < -5.0
    assert cal_left.vertical_pitch_deg > 20.0


def test_models_backward_compatibility() -> None:
    session = AnalysisSession(
        session_id="s1",
        filename="clip.mp4",
        created_at="2026-12-01T00:00:00Z",
        status="ready",
        metadata=VideoMetadata(width=1920, height=1080, fps=30.0, frame_count=90, duration_s=3.0, codec="h264"),
        calibration=NetCalibration(left_point=Point2D(x=100, y=400), right_point=Point2D(x=1800, y=400)),
    )
    assert session.camera_calibration is None

    court = CourtCalibration(
        front_left=Point2D(x=100, y=500),
        front_right=Point2D(x=1800, y=500),
        attack_right=Point2D(x=1850, y=700),
        attack_left=Point2D(x=50, y=700),
        method="camera_3d",
        floor_homography=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    assert court.method == "camera_3d"
    assert court.floor_homography is not None
