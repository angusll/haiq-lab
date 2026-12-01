"""Tests for gravity-constrained RANSAC set-arc fitting."""

from __future__ import annotations

import random

import numpy as np
import pytest

from vball_analyser.camera_calibration import (
    REQUIRED_LANDMARK_KEYS,
    landmark_world_point,
    project_world_to_image,
    solve_camera_calibration,
)
from vball_analyser.models import BallDetection, CalibrationLandmark, NetCalibration, Point2D
from vball_analyser.trajectory import fit_setting_path


def test_fit_setting_path_rejects_stray_balls_and_truncates_at_spike() -> None:
    fps = 30.0
    cal = NetCalibration(
        left_point=Point2D(x=180.0, y=320.0),
        right_point=Point2D(x=1100.0, y=340.0),
        is_manual=True,
    )
    rng = random.Random(7)

    release_frame = 15
    contact_frame = 45  # 1.0s tempo
    x0, y0 = 780.0, 360.0
    x1, y1 = 330.0, 265.0
    T = (contact_frame - release_frame) / fps
    g = 900.0
    vx = (x1 - x0) / T
    vy = (y1 - y0 - 0.5 * g * T * T) / T

    detections: list[BallDetection] = []
    dropped_frames = {24, 25, 26, 27}  # 4-frame motion blur gap

    for f in range(release_frame, contact_frame + 1):
        if f in dropped_frames:
            continue
        tau = (f - release_frame) / fps
        bx = x0 + vx * tau + rng.uniform(-2.0, 2.0)
        by = y0 + vy * tau + 0.5 * g * tau * tau + rng.uniform(-2.0, 2.0)
        detections.append(BallDetection(frame_idx=f, timestamp_s=f / fps, x=bx, y=by, conf=0.85))

    # Post-contact downward spike deflection (must NOT be part of set arc)
    for f in range(contact_frame + 1, contact_frame + 12):
        tau_hit = (f - contact_frame) / fps
        detections.append(
            BallDetection(
                frame_idx=f,
                timestamp_s=f / fps,
                x=x1 - 180.0 * tau_hit,
                y=y1 + 520.0 * tau_hit,
                conf=0.88,
            )
        )

    # 20 stray background balls + static cart ball
    for f in range(0, 60, 3):
        detections.append(
            BallDetection(
                frame_idx=f,
                timestamp_s=f / fps,
                x=1150.0 + rng.uniform(-1.5, 1.5),
                y=640.0 + rng.uniform(-1.5, 1.5),
                conf=0.9,
            )
        )
        detections.append(
            BallDetection(
                frame_idx=f,
                timestamp_s=f / fps,
                x=rng.uniform(100.0, 1100.0),
                y=rng.uniform(480.0, 650.0),
                conf=0.45,
            )
        )

    traj = fit_setting_path(detections, cal, fps=fps, frame_height=720)
    assert traj is not None
    assert abs(traj.release_frame - release_frame) <= 1
    assert abs(traj.contact_frame - contact_frame) <= 1
    assert 0.90 <= traj.tempo_s <= 1.10
    assert traj.peak_height_px > 40.0
    assert traj.peak_height_cm is not None and traj.peak_height_cm > 35.0
    # Interpolated gap frames must be filled cleanly
    arc_by_f = {p.frame_idx: p for p in traj.arc_points}
    for df in dropped_frames:
        assert df in arc_by_f
        assert arc_by_f[df].is_interpolated


def test_fit_setting_path_sparse_returns_none() -> None:
    cal = NetCalibration(left_point=Point2D(x=100, y=300), right_point=Point2D(x=1100, y=300))
    sparse = [
        BallDetection(frame_idx=5, timestamp_s=5 / 30.0, x=500, y=220, conf=0.8),
        BallDetection(frame_idx=6, timestamp_s=6 / 30.0, x=490, y=215, conf=0.8),
    ]
    assert fit_setting_path(sparse, cal, fps=30.0, frame_height=720) is None


def test_fit_setting_path_picks_set_over_longer_serve_and_pass_arcs() -> None:
    fps = 30.0
    cal = NetCalibration(left_point=Point2D(x=50.0, y=260.0), right_point=Point2D(x=1020.0, y=260.0))
    dets: list[BallDetection] = []

    # Arc 1: Serve (24 frames, f=20..44) ending in backcourt (no jumping attacker)
    for f in range(20, 45):
        tau = (f - 20) / fps
        dets.append(BallDetection(frame_idx=f, timestamp_s=f / fps, x=560 - 140 * tau, y=240 - 260 * tau + 400 * tau * tau, conf=0.8))

    # Arc 2: Pass (20 frames, f=55..75)
    for f in range(55, 76):
        tau = (f - 55) / fps
        dets.append(BallDetection(frame_idx=f, timestamp_s=f / fps, x=380 + 240 * tau, y=290 - 420 * tau + 600 * tau * tau, conf=0.8))

    # Arc 3: Set (only 10 observed frames with ceiling-light dropout f=99..112, ending at hitter f=120)
    # x(t) = 560 - 300*tau, y(t) = 240 - 450*tau + 380*tau^2
    for f in list(range(90, 99)) + [112, 113, 114]:
        tau = (f - 90) / fps
        dets.append(BallDetection(frame_idx=f, timestamp_s=f / fps, x=560 - 300 * tau, y=240 - 450 * tau + 380 * tau * tau, conf=0.7))

    # Stray floor false positive at f=116,117 far from trajectory
    dets.append(BallDetection(frame_idx=116, timestamp_s=116 / fps, x=410.0, y=490.0, conf=0.35))
    dets.append(BallDetection(frame_idx=117, timestamp_s=117 / fps, x=405.0, y=488.0, conf=0.35))

    # Airborne attacker contact at f=120 (tau=1.0s -> x=260, y=170)
    cand_contacts = [(120, Point2D(x=262.0, y=174.0))]

    traj = fit_setting_path(dets, cal, fps=fps, frame_height=576, candidate_contact_frames=cand_contacts)
    assert traj is not None
    assert 89 <= traj.release_frame <= 91
    assert traj.contact_frame == 120


def test_fit_setting_path_rejects_vertical_toss_duplicates_and_low_conf_bridge() -> None:
    fps = 30.0
    cal = NetCalibration(
        left_point=Point2D(x=240.0, y=200.0),
        right_point=Point2D(x=910.0, y=200.0),
        is_manual=True,
    )
    dets: list[BallDetection] = []

    # 1. Nearly-vertical server toss with duplicate VFR frames below net tape (f=43..61)
    for f in range(43, 62):
        step = (f - 43) // 2
        dets.append(
            BallDetection(
                frame_idx=f,
                timestamp_s=f / fps,
                x=380.0 + 0.3 * step,
                y=248.0 - 4.0 * step + 0.4 * step * step,
                conf=0.65,
            )
        )

    # 2. Low-confidence motion-damped static FP bridged to a falling serve (f=81 + f=88..92)
    dets.append(BallDetection(frame_idx=81, timestamp_s=81 / fps, x=327.0, y=308.0, conf=0.04))
    for f, yv in [(88, 163.0), (89, 163.0), (90, 185.0), (91, 186.0), (92, 215.0)]:
        dets.append(BallDetection(frame_idx=f, timestamp_s=f / fps, x=376.0 + (f - 88), y=yv, conf=0.55))

    # 3. True high set arc from setter (625, 220) to left outside hitter (250, 140) across f=142..178
    for f in range(142, 179, 2):
        tau = (f - 142) / fps
        bx = 625.0 - 310.0 * tau
        by = 220.0 - 520.0 * tau + 380.0 * tau * tau
        dets.append(BallDetection(frame_idx=f, timestamp_s=f / fps, x=bx, y=by, conf=0.45))

    cand_contacts = [(178, Point2D(x=252.0, y=145.0))]
    traj = fit_setting_path(dets, cal, fps=fps, frame_height=576, candidate_contact_frames=cand_contacts)
    assert traj is not None
    assert 141 <= traj.release_frame <= 144
    assert 176 <= traj.contact_frame <= 180
    assert traj.peak_point.y < 100.0


def test_fit_setting_path_does_not_abort_early_on_vfr_duplicate_frames_before_contact() -> None:
    fps = 30.0
    cal = NetCalibration(
        left_point=Point2D(x=176.0, y=202.0),
        right_point=Point2D(x=1019.0, y=202.8),
        is_manual=False,
    )
    dets: list[BallDetection] = []
    # Smooth high set arc f=143..179
    for f in range(143, 180):
        tau = (f - 143) / fps
        bx = 625.0 - 315.0 * tau
        by = 220.0 - 540.0 * tau + 370.0 * tau * tau
        dets.append(BallDetection(frame_idx=f, timestamp_s=f / fps, x=bx, y=by, conf=0.5))

    # Two VFR duplicate frames repeating f=179's position right before actual contact at f=182
    last = dets[-1]
    dets.append(BallDetection(frame_idx=180, timestamp_s=180 / fps, x=last.x, y=last.y, conf=0.5))
    dets.append(BallDetection(frame_idx=181, timestamp_s=181 / fps, x=last.x, y=last.y, conf=0.5))

    # True ball contact at f=182 followed by sharp spike deflection at f=183..185
    tau_con = (182 - 143) / fps
    cx = 625.0 - 315.0 * tau_con
    cy = 220.0 - 540.0 * tau_con + 370.0 * tau_con * tau_con
    dets.append(BallDetection(frame_idx=182, timestamp_s=182 / fps, x=cx, y=cy, conf=0.5))
    for k in range(1, 4):
        dets.append(BallDetection(frame_idx=182 + k, timestamp_s=(182 + k) / fps, x=cx + 80.0 * k, y=cy + 20.0 * k, conf=0.5))

    cand_contacts = [(182, Point2D(x=cx + 4.0, y=cy + 6.0))]
    traj = fit_setting_path(dets, cal, fps=fps, frame_height=576, candidate_contact_frames=cand_contacts)
    assert traj is not None
    assert traj.contact_frame == 182


def test_fit_setting_path_does_not_over_trim_jittered_contact_frame_on_deflection() -> None:
    fps = 30.0
    cal = NetCalibration(
        left_point=Point2D(x=246.0, y=198.0),
        right_point=Point2D(x=906.0, y=202.0),
        is_manual=True,
    )
    dets: list[BallDetection] = []
    # Smooth high set arc f=147..176
    for f in range(147, 177):
        tau = (f - 147) / fps
        bx = 590.0 - 327.0 * tau
        by = 174.0 - 516.0 * tau + 435.0 * tau * tau
        dets.append(BallDetection(frame_idx=f, timestamp_s=f / fps, x=bx, y=by, conf=0.5))

    # Realistic 9-12px VFR jitter on descending branch f=179 and contact f=182
    for f, dx, dy in [(179, 8.0, -5.0), (182, 11.0, 4.0)]:
        tau = (f - 147) / fps
        bx = 590.0 - 327.0 * tau + dx
        by = 174.0 - 516.0 * tau + 435.0 * tau * tau + dy
        dets.append(BallDetection(frame_idx=f, timestamp_s=f / fps, x=bx, y=by, conf=0.5))

    # Sharp post-contact spike deflection at f=183..185
    for k in range(1, 4):
        dets.append(BallDetection(frame_idx=182 + k, timestamp_s=(182 + k) / fps, x=300.0 + 30.0 * k, y=174.0, conf=0.5))

    con_det = [d for d in dets if d.frame_idx == 182][0]
    cand_contacts = [(182, Point2D(x=con_det.x + 2.0, y=con_det.y + 8.0))]
    traj = fit_setting_path(dets, cal, fps=fps, frame_height=576, candidate_contact_frames=cand_contacts)
    assert traj is not None
    assert traj.contact_frame == 182
    # Arc points should lie smoothly on the fitted parabola (constant dx per frame, smooth y)
    dxs = [b.x - a.x for a, b in zip(traj.arc_points, traj.arc_points[1:], strict=False)]
    assert max(dxs) - min(dxs) <= 0.1


def _rising_ball(fps: float, last_frame: int) -> list[BallDetection]:
    return [
        BallDetection(
            frame_idx=f,
            timestamp_s=f / fps,
            x=380.0 + 200.0 * (f / fps),
            y=300.0 - 700.0 * (f / fps) + 750.0 * (f / fps) ** 2,
            conf=0.6,
        )
        for f in range(0, last_frame + 1)
    ]


_FLAT_CAL = NetCalibration(left_point=Point2D(x=100.0, y=200.0), right_point=Point2D(x=1100.0, y=200.0), is_manual=True)


def test_fit_setting_path_rejects_ball_rising_out_of_frame_without_peak() -> None:
    assert fit_setting_path(_rising_ball(30.0, 12), _FLAT_CAL, fps=30.0, frame_height=576) is None


def test_fit_setting_path_keeps_quick_set_hit_before_peak() -> None:
    fps = 30.0
    balls = _rising_ball(fps, 12)
    end = balls[-1]
    traj = fit_setting_path(
        balls, _FLAT_CAL, fps=fps, frame_height=576, candidate_contact_frames=[(12, Point2D(x=end.x + 3.0, y=end.y + 5.0))]
    )
    assert traj is not None
    assert traj.contact_frame == 12


def test_fit_setting_path_perspective_correct_peak_height_from_corner() -> None:
    fps = 30.0
    width, height = 1920, 1080
    cam_pos = np.array([13.0, -8.5, 3.0], dtype=np.float64)
    target = np.array([4.5, -0.5, 1.2], dtype=np.float64)
    fwd = target - cam_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])
    t = -R @ cam_pos
    K = np.array([[1250.0, 0.0, width / 2.0], [0.0, 1250.0, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    landmarks: list[CalibrationLandmark] = []
    for key in REQUIRED_LANDMARK_KEYS:
        xm, ym, zm = landmark_world_point(key, 2.43)
        p_cam = R @ np.array([xm, -ym, zm], dtype=np.float64) + t
        uv = K @ (p_cam / p_cam[2])
        landmarks.append(CalibrationLandmark(key=key, x=float(uv[0]), y=float(uv[1])))
    cam = solve_camera_calibration(landmarks, width, height, net_height_m=2.43)
    lm_map = {lm.key: lm for lm in landmarks}
    net_cal = NetCalibration(
        left_point=Point2D(x=lm_map["net_left_top"].x, y=lm_map["net_left_top"].y),
        right_point=Point2D(x=lm_map["net_right_top"].x, y=lm_map["net_right_top"].y),
        net_height_m=2.43,
        is_manual=True,
    )

    # 3D parabolic set in net plane (y_m=0) peaking at z=3.63m (120 cm above 2.43m tape) around x_m=1.7m
    t_peak = 0.45
    dets: list[BallDetection] = []
    for f in range(15, 43):
        tau = (f - 15) / fps
        xm = 3.5 - 2.6 * tau
        zm = 3.63 - 0.5 * 9.81 * (tau - t_peak) ** 2
        uv = project_world_to_image(cam, xm, 0.0, zm)
        assert uv is not None
        dets.append(BallDetection(frame_idx=f, timestamp_s=f / fps, x=uv[0], y=uv[1], conf=0.85))

    traj_2d = fit_setting_path(dets, net_cal, fps=fps, frame_height=height)
    traj_3d = fit_setting_path(dets, net_cal, fps=fps, frame_height=height, camera_cal=cam)
    assert traj_2d is not None and traj_3d is not None
    assert traj_2d.peak_height_cm is not None and abs(traj_2d.peak_height_cm - 120.0) > 15.0
    assert traj_3d.peak_height_cm == pytest.approx(120.0, abs=6.0)
