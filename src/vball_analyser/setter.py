from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from vball_analyser.calibration import tape_y_at
from vball_analyser.models import BallDetection, NetCalibration, PlayerTrack, PoseFrame

POST_PASS_MAX_DURATION_S = 2.6
MIN_PASS_FLIGHT_S = 0.25

Side = Literal["attacking", "blocking"]


@dataclass(frozen=True)
class Touch:
    track_id: int
    ball: BallDetection
    frame: PoseFrame


def nearest_pose_frame(track: PlayerTrack, target_t: float, max_delta_s: float = 0.25) -> PoseFrame | None:
    best: PoseFrame | None = None
    best_dt = max_delta_s + 1e-6
    for fr in track.frames:
        dt = abs(fr.timestamp_s - target_t)
        if dt < best_dt:
            best_dt = dt
            best = fr
    return best


def upper_body_contact_point(frame: PoseFrame) -> tuple[float, float]:
    kps = frame.keypoints
    if len(kps) > 10:
        lw = kps[9]
        rw = kps[10]
        if lw[2] >= 0.30 and rw[2] >= 0.30:
            return (0.5 * (lw[0] + rw[0]), 0.5 * (lw[1] + rw[1]))
        if lw[2] >= 0.30:
            return (float(lw[0]), float(lw[1]))
        if rw[2] >= 0.30:
            return (float(rw[0]), float(rw[1]))
    x1, y1, x2, y2 = frame.bbox
    return (0.5 * (x1 + x2), y1 + 0.25 * (y2 - y1))


def is_trajectory_inflection(balls: list[BallDetection], idx: int) -> bool:
    if idx <= 0 or idx >= len(balls) - 1:
        return False
    prev_b = balls[idx - 1]
    cur_b = balls[idx]
    next_b = balls[idx + 1]
    dt1 = max(1e-3, cur_b.timestamp_s - prev_b.timestamp_s)
    dt2 = max(1e-3, next_b.timestamp_s - cur_b.timestamp_s)
    vy1 = (cur_b.y - prev_b.y) / dt1
    vy2 = (next_b.y - cur_b.y) / dt2
    vx1 = (cur_b.x - prev_b.x) / dt1
    vx2 = (next_b.x - cur_b.x) / dt2
    if vy1 > 10.0 and vy2 < -10.0:
        return True
    if (vy1 - vy2) > 60.0:
        return True
    return vx1 * vx2 < -400.0


def _bbox_gap(frame: PoseFrame, ball: BallDetection, pad: float) -> float:
    x1, y1, x2, y2 = frame.bbox
    dx = max(x1 - pad - ball.x, 0.0, ball.x - (x2 + pad))
    dy = max(y1 - pad - ball.y, 0.0, ball.y - (y2 + pad))
    return math.hypot(dx, dy)


def _reach(frame: PoseFrame, ball: BallDetection) -> float | None:
    ux, uy = upper_body_contact_point(frame)
    upper_dist = math.hypot(ball.x - ux, ball.y - uy)
    if _bbox_gap(frame, ball, 25.0) <= 35.0 or upper_dist <= 85.0:
        return upper_dist
    return None


def _vy_in(balls: list[BallDetection], idx: int) -> float:
    if idx <= 0:
        return 0.0
    prev_b = balls[idx - 1]
    return (balls[idx].y - prev_b.y) / max(1e-3, balls[idx].timestamp_s - prev_b.timestamp_s)


def _filter_stationary_background(detections: list[BallDetection]) -> list[BallDetection]:
    """Drop repeated static background false positives (e.g. gym lights/clocks stuck within <=8px)."""
    if len(detections) < 10:
        return detections

    clusters: list[list[BallDetection]] = []
    anchors: list[tuple[float, float]] = []
    for d in detections:
        if d.conf < 0.16:
            continue
        placed = False
        for idx, (ax, ay) in enumerate(anchors):
            if math.hypot(d.x - ax, d.y - ay) <= 8.0:
                clusters[idx].append(d)
                placed = True
                break
        if not placed:
            anchors.append((d.x, d.y))
            clusters.append([d])

    static_anchors: list[tuple[float, float]] = []
    for anchor, members in zip(anchors, clusters):
        if len(members) < 10:
            continue
        times = [m.timestamp_s for m in members]
        if (max(times) - min(times)) >= 0.8:
            static_anchors.append(anchor)

    if not static_anchors:
        return detections

    return [
        d
        for d in detections
        if not any(math.hypot(d.x - ax, d.y - ay) <= 8.0 for ax, ay in static_anchors)
    ]


def select_ball_series(detections: list[BallDetection]) -> list[BallDetection]:
    """Pick highest-confidence ball per frame, dropping static background FPs and isolated teleport outliers."""
    filtered = _filter_stationary_background(detections)
    by_frame: dict[int, BallDetection] = {}
    for d in filtered:
        if d.conf < 0.16:
            continue
        prev = by_frame.get(d.frame_idx)
        if prev is None or d.conf > prev.conf:
            by_frame[d.frame_idx] = d

    ordered = [by_frame[k] for k in sorted(by_frame)]
    if len(ordered) < 3:
        return ordered

    cleaned: list[BallDetection] = []
    for i, cur in enumerate(ordered):
        if not cleaned:
            cleaned.append(cur)
            continue
        prev = cleaned[-1]
        dt = max(1e-3, cur.timestamp_s - prev.timestamp_s)
        dist = math.hypot(cur.x - prev.x, cur.y - prev.y)
        # Allow fast serves (~180 px per 1/30s frame), reject wild single-frame noise jumps
        if dist <= max(180.0, 2200.0 * dt):
            cleaned.append(cur)
        elif i + 1 < len(ordered):
            nxt = ordered[i + 1]
            if math.hypot(cur.x - nxt.x, cur.y - nxt.y) <= 140.0:
                cleaned.append(cur)
    return cleaned


def find_first_touch(
    series: list[BallDetection],
    tracks: list[PlayerTrack],
    side: Side,
    accept_frame: Callable[[PoseFrame], bool] | None = None,
) -> Touch | None:
    for idx, b in enumerate(series):
        if not is_trajectory_inflection(series, idx) and _vy_in(series, idx) < -10.0:
            continue
        best: tuple[float, Touch] | None = None
        for tr in tracks:
            if tr.court_side != side:
                continue
            fr = nearest_pose_frame(tr, b.timestamp_s, max_delta_s=0.18)
            if fr is None or (accept_frame is not None and not accept_frame(fr)):
                continue
            dist = _reach(fr, b)
            if dist is not None and (best is None or dist < best[0]):
                best = (dist, Touch(tr.track_id, b, fr))
        if best is not None:
            return best[1]
    return None


def find_setter_touch(
    series: list[BallDetection],
    tracks: list[PlayerTrack],
    first_ball: BallDetection,
    first_track_id: int,
    side: Side,
    net_tape_y: float,
    accept_frame: Callable[[PoseFrame], bool] | None = None,
    *,
    net_cal: NetCalibration | None = None,
) -> Touch | None:
    post_balls = [
        b
        for b in series
        if first_ball.timestamp_s < b.timestamp_s <= first_ball.timestamp_s + POST_PASS_MAX_DURATION_S
    ]
    if not post_balls:
        return None

    went_above_net = any(
        b.y < (tape_y_at(net_cal, b.x) if net_cal is not None else net_tape_y) - 10.0
        for b in post_balls
    )
    min_contact_t = first_ball.timestamp_s + MIN_PASS_FLIGHT_S

    apex_search = [b for b in post_balls if b.timestamp_s <= first_ball.timestamp_s + 1.8]
    apex_ball = min(apex_search, key=lambda b: b.y) if apex_search else post_balls[0]
    has_clear_arc = apex_ball.y < first_ball.y - 30.0
    apex_t = apex_ball.timestamp_s

    other_candidates: list[tuple[Touch, float, bool]] = []
    same_candidates: list[tuple[Touch, float, bool]] = []
    first_opponent_t: float | None = None

    for idx, b in enumerate(post_balls):
        if b.timestamp_s < min_contact_t:
            continue
        inflection = is_trajectory_inflection(post_balls, idx)
        vy_in = _vy_in(post_balls, idx)
        if has_clear_arc and b.timestamp_s < apex_t and not inflection:
            continue
        if vy_in < -40.0 and not inflection:
            continue

        for tr in tracks:
            fr = nearest_pose_frame(tr, b.timestamp_s, max_delta_s=0.18)
            if fr is None:
                continue
            if tr.court_side != side:
                if (
                    went_above_net
                    and first_opponent_t is None
                    and (inflection or vy_in >= -10.0)
                    and _bbox_gap(fr, b, 22.0) <= 28.0
                ):
                    first_opponent_t = b.timestamp_s
                continue
            if accept_frame is not None and not accept_frame(fr):
                continue
            dist = _reach(fr, b)
            if dist is None:
                continue
            cand = (Touch(tr.track_id, b, fr), dist, inflection)
            if tr.track_id != first_track_id:
                other_candidates.append(cand)
            else:
                same_candidates.append(cand)

    pool: list[tuple[Touch, float, bool]]
    if other_candidates:
        pool = other_candidates
    else:
        pool = []
        for cand in same_candidates:
            earlier = [pb for pb in post_balls if pb.timestamp_s < cand[0].ball.timestamp_s]
            if not earlier:
                continue
            min_y = min(pb.y for pb in earlier)
            if min_y < first_ball.y - 25.0 and cand[0].ball.y >= min_y + 15.0:
                pool.append(cand)
        if not pool:
            return None

    first_setter_t = pool[0][0].ball.timestamp_s
    if went_above_net and first_opponent_t is not None and first_opponent_t < first_setter_t - 0.10:
        return None

    first_frame_cands = [c for c in pool if c[0].ball.frame_idx == pool[0][0].ball.frame_idx]
    setter_tid = min(first_frame_cands, key=lambda c: c[1])[0].track_id
    window_cands = [
        c for c in pool if c[0].track_id == setter_tid and c[0].ball.timestamp_s <= first_setter_t + 0.55
    ]
    return min(window_cands, key=lambda c: c[1] - (35.0 if c[2] else 0.0))[0]


def detect_setter_touches(
    ball_dets: list[BallDetection], tracks: list[PlayerTrack], calibration: NetCalibration
) -> list[Touch]:
    series = select_ball_series(ball_dets)
    net_tape_y = 0.5 * (calibration.left_point.y + calibration.right_point.y)
    touches: list[Touch] = []
    for side in ("attacking", "blocking"):
        first = find_first_touch(series, tracks, side)
        if first is None:
            continue
        setter = find_setter_touch(
            series, tracks, first.ball, first.track_id, side, net_tape_y, net_cal=calibration
        )
        if setter is not None:
            touches.append(setter)
    return touches
