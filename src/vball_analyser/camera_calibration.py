"""3D pinhole camera calibration solver and planar projection utilities."""

from __future__ import annotations

import math
from typing import Literal

import cv2
import numpy as np
from scipy.optimize import least_squares

from vball_analyser.models import CalibrationLandmark, CameraCalibration

COURT_WIDTH_M = 9.0
COURT_HALF_LENGTH_M = 9.0
ATTACK_LINE_M = 3.0
MIN_NET_HEIGHT_M = 1.8
MAX_NET_HEIGHT_M = 2.7
MIN_CAMERA_DEPTH_M = 0.2

REQUIRED_LANDMARK_KEYS: tuple[str, ...] = (
    "net_left_top",
    "net_right_top",
    "center_left",
    "center_right",
    "attack_right",
    "attack_left",
)

OPTIONAL_LANDMARK_KEYS: tuple[str, ...] = (
    "far_attack_left",
    "far_attack_right",
    "baseline_left",
    "baseline_right",
)

_FLOOR_LANDMARK_COORDS: dict[str, tuple[float, float, float]] = {
    "center_left": (0.0, 0.0, 0.0),
    "center_right": (COURT_WIDTH_M, 0.0, 0.0),
    "attack_right": (COURT_WIDTH_M, ATTACK_LINE_M, 0.0),
    "attack_left": (0.0, ATTACK_LINE_M, 0.0),
    "far_attack_left": (0.0, -ATTACK_LINE_M, 0.0),
    "far_attack_right": (COURT_WIDTH_M, -ATTACK_LINE_M, 0.0),
    "baseline_left": (0.0, COURT_HALF_LENGTH_M, 0.0),
    "baseline_right": (COURT_WIDTH_M, COURT_HALF_LENGTH_M, 0.0),
}

_ALL_LANDMARK_KEYS: frozenset[str] = frozenset(REQUIRED_LANDMARK_KEYS + OPTIONAL_LANDMARK_KEYS)


def landmark_world_point(key: str, net_height_m: float = 2.43) -> tuple[float, float, float]:
    """Return court-space (x_m, y_m, z_m) coordinates in meters for a calibration landmark key."""
    if key == "net_left_top":
        return (0.0, 0.0, float(net_height_m))
    if key == "net_right_top":
        return (COURT_WIDTH_M, 0.0, float(net_height_m))
    if key in _FLOOR_LANDMARK_COORDS:
        return _FLOOR_LANDMARK_COORDS[key]
    raise ValueError(f"Unknown calibration landmark key: {key!r}")


def _court_to_world(x_m: float, y_m: float, z_m: float) -> np.ndarray:
    """Convert court meters (x_m, y_m, z_m) to right-handed world (X_w, Y_w, Z_w) = (x_m, -y_m, z_m)."""
    return np.array([float(x_m), -float(y_m), float(z_m)], dtype=np.float64)


def _camera_matrix(focal_length_px: float, image_width: int, image_height: int) -> np.ndarray:
    return np.array(
        [
            [float(focal_length_px), 0.0, image_width / 2.0],
            [0.0, float(focal_length_px), image_height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _pose_from_extrinsics(rvec: np.ndarray, tvec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (R, t, C_world) where C_world is the camera center in right-handed world coordinates."""
    r_mat, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    t_vec = np.asarray(tvec, dtype=np.float64).reshape(3)
    c_world = -r_mat.T @ t_vec
    return r_mat, t_vec, c_world


def _validate_floor_quad(pts: np.ndarray, image_width: int, image_height: int) -> None:
    """Reject collinear, tiny, or twisted 4-corner near-3m floor quads."""
    min_area = max(50.0, min(400.0, 0.0005 * image_width * image_height))
    area = abs(cv2.contourArea(pts.astype(np.float32)))
    if area < min_area:
        raise ValueError("Near-3m floor landmarks form a degenerate or overly small quadrilateral.")

    signs: list[float] = []
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        p2 = pts[(i + 2) % 4]
        v1 = p1 - p0
        v2 = p2 - p1
        cross = float(v1[0] * v2[1] - v1[1] * v2[0])
        if abs(cross) < 1e-3:
            raise ValueError("Near-3m floor landmarks must not be collinear; expected a convex quadrilateral.")
        signs.append(cross)

    if not (all(s > 0.0 for s in signs) or all(s < 0.0 for s in signs)):
        raise ValueError("Near-3m floor landmarks must form a non-twisted convex quadrilateral.")


def _validate_landmarks(
    landmarks: list[CalibrationLandmark],
    image_width: int,
    image_height: int,
    net_height_m: float,
) -> dict[str, CalibrationLandmark]:
    """Validate image size, net height, landmark completeness, convexity, and vertical net orientation."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image width and height must be positive integers.")
    if not math.isfinite(net_height_m) or not (MIN_NET_HEIGHT_M <= net_height_m <= MAX_NET_HEIGHT_M):
        raise ValueError(f"net_height_m must be between {MIN_NET_HEIGHT_M} and {MAX_NET_HEIGHT_M} meters.")

    lm_map: dict[str, CalibrationLandmark] = {}
    for lm in landmarks:
        if lm.key not in _ALL_LANDMARK_KEYS:
            raise ValueError(f"Unknown calibration landmark key: {lm.key!r}")
        if lm.key in lm_map:
            raise ValueError(f"Duplicate calibration landmark key: {lm.key!r}")
        if not (math.isfinite(lm.x) and math.isfinite(lm.y)):
            raise ValueError(f"Calibration landmark {lm.key!r} coordinates must be finite.")
        lm_map[lm.key] = lm

    missing = [k for k in REQUIRED_LANDMARK_KEYS if k not in lm_map]
    if missing:
        raise ValueError(f"Missing required calibration landmarks: {', '.join(missing)}")

    floor_pts = np.array(
        [
            [lm_map["center_left"].x, lm_map["center_left"].y],
            [lm_map["center_right"].x, lm_map["center_right"].y],
            [lm_map["attack_right"].x, lm_map["attack_right"].y],
            [lm_map["attack_left"].x, lm_map["attack_left"].y],
        ],
        dtype=np.float64,
    )
    _validate_floor_quad(floor_pts, image_width, image_height)

    if lm_map["net_left_top"].y >= lm_map["center_left"].y - 8.0:
        raise ValueError("net_left_top must be above center_left in the image.")
    if lm_map["net_right_top"].y >= lm_map["center_right"].y - 8.0:
        raise ValueError("net_right_top must be above center_right in the image.")

    return lm_map


def _evaluate_pnp_candidate(
    obj_pts: np.ndarray,
    img_pts: np.ndarray,
    k_mat: np.ndarray,
    flag: int,
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Solve PnP with the given initial flag + iterative refinement and validate physical near-side constraints."""
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, k_mat, None, flags=flag)
    if not ok:
        return None
    ok_ref, rvec, tvec = cv2.solvePnP(
        obj_pts,
        img_pts,
        k_mat,
        None,
        rvec=rvec,
        tvec=tvec,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok_ref:
        return None
    if not (np.all(np.isfinite(rvec)) and np.all(np.isfinite(tvec))):
        return None

    r_mat, t_vec, c_world = _pose_from_extrinsics(rvec, tvec)
    z_cam = float(c_world[2])
    y_cam = float(-c_world[1])
    if z_cam <= 0.2 or y_cam <= 0.0:
        return None

    cam_pts = (r_mat @ obj_pts.T + t_vec.reshape(3, 1)).T
    if not np.all(cam_pts[:, 2] > 0.1):
        return None

    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, k_mat, None)
    err = proj.reshape(-1, 2) - img_pts
    rmse = float(np.sqrt(np.mean(np.sum(err**2, axis=1))))
    if not math.isfinite(rmse):
        return None
    return rmse, rvec.reshape(3), tvec.reshape(3)


def solve_camera_calibration(
    landmarks: list[CalibrationLandmark],
    image_width: int,
    image_height: int,
    net_height_m: float = 2.43,
) -> CameraCalibration:
    """Fit a 7-DOF pinhole camera (focal length, rvec, tvec) from court & net landmarks."""
    lm_map = _validate_landmarks(landmarks, image_width, image_height, net_height_m)

    ordered_keys = list(REQUIRED_LANDMARK_KEYS) + [k for k in OPTIONAL_LANDMARK_KEYS if k in lm_map]
    obj_pts = np.array(
        [_court_to_world(*landmark_world_point(k, net_height_m)) for k in ordered_keys],
        dtype=np.float64,
    )
    img_pts = np.array([[lm_map[k].x, lm_map[k].y] for k in ordered_keys], dtype=np.float64)

    best_init: tuple[float, float, np.ndarray, np.ndarray] | None = None
    for f_cand in np.geomspace(0.4 * image_width, 2.5 * image_width, 15):
        k_cand = _camera_matrix(float(f_cand), image_width, image_height)
        cand = _evaluate_pnp_candidate(obj_pts, img_pts, k_cand, cv2.SOLVEPNP_EPNP)
        if cand is None:
            cand = _evaluate_pnp_candidate(obj_pts, img_pts, k_cand, cv2.SOLVEPNP_SQPNP)
        if cand is None:
            continue
        rmse, rv, tv = cand
        if best_init is None or rmse < best_init[0]:
            best_init = (rmse, float(f_cand), rv, tv)

    if best_init is None:
        raise ValueError("Unable to initialize a valid near-side 3D camera pose from landmarks.")

    _, f_init, rvec_init, tvec_init = best_init
    x0 = np.concatenate([[f_init], rvec_init, tvec_init])
    lower = np.array([0.25 * image_width, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf], dtype=np.float64)
    upper = np.array([4.0 * image_width, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf], dtype=np.float64)

    def _reprojection_residuals(params: np.ndarray) -> np.ndarray:
        k_cur = _camera_matrix(float(params[0]), image_width, image_height)
        proj, _ = cv2.projectPoints(
            obj_pts,
            params[1:4].reshape(3, 1),
            params[4:7].reshape(3, 1),
            k_cur,
            None,
        )
        return (proj.reshape(-1, 2) - img_pts).ravel()

    sol = least_squares(
        _reprojection_residuals,
        x0,
        bounds=(lower, upper),
        method="trf",
        x_scale="jac",
        max_nfev=200,
    )

    f_opt = float(sol.x[0])
    rvec_opt = np.asarray(sol.x[1:4], dtype=np.float64)
    tvec_opt = np.asarray(sol.x[4:7], dtype=np.float64)
    r_mat, t_vec, c_world = _pose_from_extrinsics(rvec_opt, tvec_opt)

    x_cam = float(c_world[0])
    y_cam = float(-c_world[1])
    z_cam = float(c_world[2])

    residuals_2d = sol.fun.reshape(-1, 2)
    reprojection_error_px = float(np.sqrt(np.mean(np.sum(residuals_2d**2, axis=1))))
    cam_pts = (r_mat @ obj_pts.T + t_vec.reshape(3, 1)).T

    if (
        not math.isfinite(reprojection_error_px)
        or z_cam <= 0.15
        or y_cam <= 0.0
        or not np.all(cam_pts[:, 2] > 0.1)
    ):
        raise ValueError("Calibration landmarks do not yield a valid near-side 3D camera pose.")

    k_opt = _camera_matrix(f_opt, image_width, image_height)
    # World point (x_m, y_m, z_m) maps to (X_w, Y_w, Z_w) = (x_m, -y_m, z_m).
    # Floor (z_m=0): K [r_1, -r_2, t] [x_m, y_m, 1]^T
    h_floor_inv = k_opt @ np.column_stack([r_mat[:, 0], -r_mat[:, 1], t_vec])
    # Net plane (y_m=0): K [r_1, r_3, t] [x_m, z_m, 1]^T
    h_net_inv = k_opt @ np.column_stack([r_mat[:, 0], r_mat[:, 2], t_vec])

    if abs(float(np.linalg.det(h_floor_inv))) < 1e-12 or abs(float(np.linalg.det(h_net_inv))) < 1e-12:
        raise ValueError("Solved camera pose produces a singular floor or net homography.")

    h_floor = np.linalg.inv(h_floor_inv)
    h_net = np.linalg.inv(h_net_inv)

    lateral_angle_deg = math.degrees(math.atan2(x_cam - COURT_WIDTH_M / 2.0, y_cam))
    vertical_pitch_deg = math.degrees(math.asin(float(np.clip(-r_mat[2, 2], -1.0, 1.0))))

    return CameraCalibration(
        image_width=int(image_width),
        image_height=int(image_height),
        net_height_m=float(net_height_m),
        landmarks=[CalibrationLandmark(key=lm.key, x=float(lm.x), y=float(lm.y)) for lm in landmarks],
        focal_length_px=f_opt,
        rvec=(float(rvec_opt[0]), float(rvec_opt[1]), float(rvec_opt[2])),
        tvec=(float(tvec_opt[0]), float(tvec_opt[1]), float(tvec_opt[2])),
        camera_position_m=(x_cam, y_cam, z_cam),
        camera_height_m=z_cam,
        lateral_angle_deg=lateral_angle_deg,
        vertical_pitch_deg=vertical_pitch_deg,
        reprojection_error_px=reprojection_error_px,
        floor_homography=h_floor.tolist(),
        floor_homography_inv=h_floor_inv.tolist(),
        net_homography=h_net.tolist(),
        net_homography_inv=h_net_inv.tolist(),
        is_calibrated=True,
    )


def calibration_quality(reprojection_error_px: float) -> Literal["good", "fair", "check"]:
    """Classify RMS reprojection error into UI quality tiers."""
    if not math.isfinite(reprojection_error_px):
        return "check"
    if reprojection_error_px <= 4.0:
        return "good"
    if reprojection_error_px <= 10.0:
        return "fair"
    return "check"


def _project_homography(matrix: list[list[float]], x: float, y: float, label: str) -> tuple[float, float]:
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"{label} input pixel coordinates must be finite.")
    h = np.asarray(matrix, dtype=np.float64)
    if h.shape != (3, 3):
        raise ValueError(f"{label} homography must be a 3x3 matrix.")
    out = h @ np.array([float(x), float(y), 1.0], dtype=np.float64)
    if abs(float(out[2])) < 1e-9 or not np.all(np.isfinite(out)):
        raise ValueError(f"{label} homography projection denominator near zero.")
    return float(out[0] / out[2]), float(out[1] / out[2])


def project_image_to_floor(cal: CameraCalibration, x_px: float, y_px: float) -> tuple[float, float]:
    """Project an image pixel (x_px, y_px) onto the court floor plane (z = 0) in meters (x_m, y_m)."""
    return _project_homography(cal.floor_homography, x_px, y_px, "Floor")


def project_image_to_net(cal: CameraCalibration, x_px: float, y_px: float) -> tuple[float, float]:
    """Project an image pixel (x_px, y_px) onto the net plane (y = 0) in meters (x_m, z_m)."""
    return _project_homography(cal.net_homography, x_px, y_px, "Net")


def _extract_camera_params(cal: CameraCalibration) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k_mat = _camera_matrix(cal.focal_length_px, cal.image_width, cal.image_height)
    r_mat, _ = cv2.Rodrigues(np.asarray(cal.rvec, dtype=np.float64).reshape(3, 1))
    t_vec = np.asarray(cal.tvec, dtype=np.float64).reshape(3)
    return r_mat, t_vec, k_mat


def _project_cam_point(k_mat: np.ndarray, p_cam: np.ndarray) -> tuple[float, float] | None:
    if p_cam[2] < MIN_CAMERA_DEPTH_M:
        return None
    uv = k_mat @ (p_cam / p_cam[2])
    u, v = float(uv[0]), float(uv[1])
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    return (u, v)


def project_world_to_image(
    cal: CameraCalibration,
    x_m: float,
    y_m: float,
    z_m: float,
) -> tuple[float, float] | None:
    """Project a court-space 3D point (x_m, y_m, z_m) to image pixels, or None if behind near plane."""
    if not (math.isfinite(x_m) and math.isfinite(y_m) and math.isfinite(z_m)):
        return None
    r_mat, t_vec, k_mat = _extract_camera_params(cal)
    p_cam = r_mat @ _court_to_world(x_m, y_m, z_m) + t_vec
    return _project_cam_point(k_mat, p_cam)


def _clip_and_project_segment(
    r_mat: np.ndarray,
    t_vec: np.ndarray,
    k_mat: np.ndarray,
    p0_court: tuple[float, float, float],
    p1_court: tuple[float, float, float],
) -> list[tuple[float, float]] | None:
    """Clip a 3D court segment against Z_cam >= MIN_CAMERA_DEPTH_M before perspective projection."""
    p0_cam = r_mat @ _court_to_world(*p0_court) + t_vec
    p1_cam = r_mat @ _court_to_world(*p1_court) + t_vec
    z0, z1 = float(p0_cam[2]), float(p1_cam[2])

    if z0 < MIN_CAMERA_DEPTH_M and z1 < MIN_CAMERA_DEPTH_M:
        return None
    if z0 < MIN_CAMERA_DEPTH_M:
        alpha = (MIN_CAMERA_DEPTH_M - z0) / (z1 - z0)
        p0_cam = p0_cam + alpha * (p1_cam - p0_cam)
        p0_cam[2] = MIN_CAMERA_DEPTH_M
    elif z1 < MIN_CAMERA_DEPTH_M:
        alpha = (MIN_CAMERA_DEPTH_M - z1) / (z0 - z1)
        p1_cam = p1_cam + alpha * (p0_cam - p1_cam)
        p1_cam[2] = MIN_CAMERA_DEPTH_M

    uv0 = _project_cam_point(k_mat, p0_cam)
    uv1 = _project_cam_point(k_mat, p1_cam)
    if uv0 is None or uv1 is None:
        return None
    return [uv0, uv1]


def project_court_wireframe(cal: CameraCalibration) -> dict[str, list[list[tuple[float, float]]]]:
    """Project standard court floor, net tape, and antenna segments into clipped image coordinates."""
    r_mat, t_vec, k_mat = _extract_camera_params(cal)
    net_h = float(cal.net_height_m)
    net_bottom = max(0.0, net_h - 1.0)

    raw_groups: dict[str, list[tuple[tuple[float, float, float], tuple[float, float, float]]]] = {
        "floor": [
            ((0.0, -COURT_HALF_LENGTH_M, 0.0), (0.0, COURT_HALF_LENGTH_M, 0.0)),
            ((COURT_WIDTH_M, -COURT_HALF_LENGTH_M, 0.0), (COURT_WIDTH_M, COURT_HALF_LENGTH_M, 0.0)),
            ((0.0, -COURT_HALF_LENGTH_M, 0.0), (COURT_WIDTH_M, -COURT_HALF_LENGTH_M, 0.0)),
            ((0.0, -ATTACK_LINE_M, 0.0), (COURT_WIDTH_M, -ATTACK_LINE_M, 0.0)),
            ((0.0, 0.0, 0.0), (COURT_WIDTH_M, 0.0, 0.0)),
            ((0.0, ATTACK_LINE_M, 0.0), (COURT_WIDTH_M, ATTACK_LINE_M, 0.0)),
            ((0.0, COURT_HALF_LENGTH_M, 0.0), (COURT_WIDTH_M, COURT_HALF_LENGTH_M, 0.0)),
        ],
        "net": [
            ((0.0, 0.0, net_h), (COURT_WIDTH_M, 0.0, net_h)),
            ((0.0, 0.0, net_bottom), (COURT_WIDTH_M, 0.0, net_bottom)),
        ],
        "antennas": [
            ((0.0, 0.0, 0.0), (0.0, 0.0, net_h + 0.8)),
            ((COURT_WIDTH_M, 0.0, 0.0), (COURT_WIDTH_M, 0.0, net_h + 0.8)),
        ],
    }

    wireframe: dict[str, list[list[tuple[float, float]]]] = {}
    for group_name, segments in raw_groups.items():
        projected: list[list[tuple[float, float]]] = []
        for p0, p1 in segments:
            seg = _clip_and_project_segment(r_mat, t_vec, k_mat, p0, p1)
            if seg is not None:
                projected.append(seg)
        wireframe[group_name] = projected
    return wireframe
