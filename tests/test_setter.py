from __future__ import annotations

from vball_analyser.models import BallDetection, NetCalibration, PlayerTrack, Point2D, PoseFrame
from vball_analyser.setter import detect_setter_touches, find_first_touch, find_setter_touch
from vball_analyser.trajectory import fit_setting_path

FPS = 30.0
NET_TAPE_Y = 300.0
CAL = NetCalibration(left_point=Point2D(x=100.0, y=NET_TAPE_Y), right_point=Point2D(x=1100.0, y=NET_TAPE_Y))


def _lerp(a: float, b: float, s: float) -> float:
    return a + (b - a) * s


def _rally_balls() -> list[BallDetection]:
    balls: list[BallDetection] = []
    for f in range(0, 76):
        t = f / FPS
        if t <= 0.5:
            s = t / 0.5
            x, y = _lerp(100.0, 300.0, s), _lerp(200.0, 420.0, s)
        elif t <= 1.5:
            s = t - 0.5
            x, y = _lerp(300.0, 600.0, s), _lerp(420.0, 380.0, s) - 960.0 * s * (1.0 - s)
        else:
            s = t - 1.5
            x, y = _lerp(600.0, 900.0, s), _lerp(380.0, 300.0, s) - 600.0 * s * (1.0 - s)
        balls.append(BallDetection(frame_idx=f, timestamp_s=round(t, 4), x=x, y=y, conf=0.9))
    return balls


def _track(track_id: int, side: str, bbox: tuple[float, float, float, float], wrist: tuple[float, float]) -> PlayerTrack:
    kps = [(0.0, 0.0, 0.0)] * 17
    kps[9] = (wrist[0], wrist[1], 0.9)
    kps[10] = (wrist[0], wrist[1], 0.9)
    frames = [
        PoseFrame(frame_idx=f, timestamp_s=round(f / FPS, 4), bbox=bbox, keypoints=list(kps)) for f in range(0, 76)
    ]
    return PlayerTrack(track_id=track_id, court_side=side, frames=frames)


PASSER = _track(1, "attacking", (260.0, 400.0, 340.0, 600.0), (300.0, 430.0))
SETTER = _track(2, "attacking", (560.0, 360.0, 640.0, 560.0), (600.0, 385.0))


def test_setter_is_second_touch_by_different_player() -> None:
    balls = _rally_balls()
    first = find_first_touch(balls, [PASSER, SETTER], "attacking")
    assert first is not None and first.track_id == 1
    setter = find_setter_touch(balls, [PASSER, SETTER], first.ball, first.track_id, "attacking", NET_TAPE_Y)
    assert setter is not None and setter.track_id == 2
    assert 1.3 <= setter.ball.timestamp_s <= 1.7


def test_overpass_touched_by_far_side_first_has_no_setter() -> None:
    balls = _rally_balls()
    blocker = _track(3, "blocking", (480.0, 150.0, 540.0, 300.0), (510.0, 160.0))
    tracks = [PASSER, SETTER, blocker]
    first = find_first_touch(balls, tracks, "attacking")
    assert first is not None
    assert find_setter_touch(balls, tracks, first.ball, first.track_id, "attacking", NET_TAPE_Y) is None


def test_static_background_ball_near_a_player_is_not_a_touch() -> None:
    clock = [BallDetection(frame_idx=f, timestamp_s=round(f / FPS, 4), x=1050.0, y=330.0, conf=0.28) for f in range(0, 76)]
    stander = _track(4, "attacking", (1020.0, 320.0, 1080.0, 520.0), (1050.0, 340.0))
    rally = [b for b in _rally_balls() if b.frame_idx >= 8]
    touches = detect_setter_touches(rally + clock, [stander, PASSER, SETTER], CAL)
    assert [(t.track_id, 1.3 <= t.ball.timestamp_s <= 1.7) for t in touches] == [(2, True)]


def test_setter_touch_anchors_set_arc_over_pass_arc() -> None:
    balls = _rally_balls()
    touches = detect_setter_touches(balls, [PASSER, SETTER], CAL)
    assert [t.track_id for t in touches] == [2]
    traj = fit_setting_path(
        balls,
        CAL,
        fps=FPS,
        frame_height=720,
        setter_touches=[(t.ball.frame_idx, Point2D(x=t.ball.x, y=t.ball.y)) for t in touches],
    )
    assert traj is not None
    assert abs(traj.release_frame - 45) <= 5
