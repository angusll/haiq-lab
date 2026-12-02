"""Tests for two-pass pipeline, cached recalibration/reassignment, and RTX 4090 GPU smoke test."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tests.conftest import make_synthetic_baseline_video
from haiq_lab.calibration import auto_detect_net_tape
from types import SimpleNamespace
from haiq_lab.detector import (
    SyntheticColorPredictor,
    YoloGpuPredictor,
    analyse_play_window,
    analyse_play_windows_shared,
    detect_inference_device,
    scan_candidate_plays,
)
from haiq_lab.models import AnalysisSession, Point2D
from haiq_lab.storage import SessionStore
from haiq_lab.video_io import iter_video_frames, probe_video


def test_short_clip_direct_pipeline_and_cached_overrides(
    synthetic_clip: tuple[Path, dict], tmp_path: Path
) -> None:
    clip_path, gt = synthetic_clip
    meta = probe_video(clip_path)
    frames = [bgr for _i, _t, bgr in iter_video_frames(clip_path, sample_fps=4.0)]
    cal = auto_detect_net_tape(frames)

    predictor = SyntheticColorPredictor()
    windows = scan_candidate_plays(clip_path, cal, predictor, meta)
    assert len(windows) == 1

    store = SessionStore(tmp_path / "sessions")
    sid = "sess_short_test"
    sdir = store.create_session_dir(sid)
    play, raw_balls = analyse_play_window(
        clip_path, 1, windows[0][0], windows[0][1], cal, predictor, meta, sdir
    )
    assert play.hitter_track_id is not None
    assert play.set_trajectory is not None
    assert play.hitter_metrics is not None
    assert play.hitter_metrics.contact_height_px is not None
    assert play.hitter_metrics.contact_height_px > 20.0
    assert len(play.keyframes) == 3
    assert all(km.thumbnail_rel_path for km in play.keyframes)

    session = AnalysisSession(
        session_id=sid,
        filename=clip_path.name,
        created_at=datetime.now(timezone.utc).isoformat(),
        status="ready",
        progress_pct=100.0,
        metadata=meta,
        calibration=cal,
        plays=[play],
    )
    store.save_session(session)
    store.save_play_ball_cache(sid, play.play_id, raw_balls)

    # Recalibrate net manually -> cm values populate cleanly
    recal = store.recalibrate_session_net(
        sid,
        left_point=Point2D(x=gt["left_pt"][0], y=gt["left_pt"][1]),
        right_point=Point2D(x=gt["right_pt"][0], y=gt["right_pt"][1]),
    )
    assert recal.calibration.is_manual is True
    assert recal.plays[0].hitter_metrics is not None
    assert recal.plays[0].hitter_metrics.contact_height_cm is not None

    # Reassign hitter to another cached track (setter track 2)
    other_id = next(t.track_id for t in recal.plays[0].tracks if t.track_id != recal.plays[0].hitter_track_id)
    swapped = store.reassign_play_hitter(sid, play.play_id, other_id)
    assert swapped.plays[0].hitter_track_id == other_id


def test_long_uncut_two_pass_segments_two_rallies(tmp_path: Path) -> None:
    long_path = tmp_path / "uncut_drill.mp4"
    # 24s video > 20s short_clip_max_sec with 2 distinct rallies separated by dead time
    make_synthetic_baseline_video(
        long_path,
        duration_s=24.0,
        fps=24,
        tilt_deg=1.5,
        add_stray_ball=True,
        rally_windows=[(2.0, 3.6), (15.0, 16.6)],
    )
    meta = probe_video(long_path)
    frames = [bgr for _i, _t, bgr in iter_video_frames(long_path, sample_fps=1.0)]
    cal = auto_detect_net_tape(frames)

    predictor = SyntheticColorPredictor()
    windows = scan_candidate_plays(long_path, cal, predictor, meta)
    assert len(windows) == 2
    assert windows[0][0] < 3.0 < windows[0][1]
    assert windows[1][0] < 16.0 < windows[1][1]


class _FrameCountingPredictor(SyntheticColorPredictor):
    """Counts how many times each frame index reaches Pass-2 ball detection."""

    def __init__(self) -> None:
        self.ball_frame_counts: Counter[int] = Counter()

    def detect_balls(self, frames, calibration):  # type: ignore[no-untyped-def]
        self.ball_frame_counts.update(idx for idx, _ts, _bgr in frames)
        return super().detect_balls(frames, calibration)


def test_multi_swing_rally_splits_ours_and_opponent_with_single_pass2_decode(tmp_path: Path) -> None:
    clip = tmp_path / "match_rally.mp4"
    # One rally with two swings 3.8s apart (ours then opponent) plus a later isolated ours swing
    make_synthetic_baseline_video(
        clip,
        duration_s=22.0,
        fps=24,
        tilt_deg=1.5,
        rally_windows=[(3.0, 4.2), (16.0, 17.2)],
        far_side_rallies=[(6.8, 8.0)],
    )
    meta = probe_video(clip)
    cal = auto_detect_net_tape([bgr for _i, _t, bgr in iter_video_frames(clip, sample_fps=1.0)])

    predictor = _FrameCountingPredictor()
    windows = scan_candidate_plays(clip, cal, predictor, meta)
    assert len(windows) == 3
    assert windows[0][1] > windows[1][0]  # the two rally swings overlap
    assert windows[0][0] < 4.0 < windows[0][1]
    assert windows[1][0] < 7.8 < windows[1][1]
    assert windows[2][0] < 17.0 < windows[2][1]

    # An extra dead-time window (no set arc, no jump) is pruned as a false trigger
    ready: list[tuple[int, int]] = []
    results = analyse_play_windows_shared(
        clip,
        windows + [(11.0, 12.4)],
        cal,
        predictor,
        meta,
        tmp_path / "session",
        session_mode="match",
        on_play_ready=lambda idx, total, _play, _balls: ready.append((idx, total)),
    )
    plays = [p for p, _ in results]
    assert [p.index for p in plays] == [1, 2, 3]
    assert ready == [(1, 4), (2, 4), (3, 4)]
    assert [p.team_side for p in plays] == ["ours", "opponent", "ours"]
    assert plays[1].attack_zone.startswith("Opp ")
    assert all(p.set_trajectory is not None for p in plays)
    assert len(list((tmp_path / "session" / "thumbnails").glob("*.jpg"))) == 3 * len(plays)

    # Overlapping rally frames were decoded/detected once, not once per window
    rally_frames = [f for f in predictor.ball_frame_counts if windows[1][0] * meta.fps <= f <= windows[0][1] * meta.fps]
    assert rally_frames
    assert max(predictor.ball_frame_counts.values()) == 1


def test_mid_length_single_swing_clip_returns_full_window(tmp_path: Path) -> None:
    clip = tmp_path / "mid_clip.mp4"
    make_synthetic_baseline_video(clip, duration_s=12.0, fps=24, tilt_deg=1.5, rally_windows=[(5.0, 6.6)])
    meta = probe_video(clip)
    cal = auto_detect_net_tape([bgr for _i, _t, bgr in iter_video_frames(clip, sample_fps=1.0)])
    assert scan_candidate_plays(clip, cal, SyntheticColorPredictor(), meta) == [(0.0, meta.duration_s)]


def test_yolo_gpu_smoke_on_synthetic_clip(synthetic_clip: tuple[Path, dict]) -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")

    clip_path, _gt = synthetic_clip
    sample = list(iter_video_frames(clip_path, start_s=0.4, end_s=1.0, sample_fps=5.0))
    frames = [bgr for _i, _t, bgr in sample]
    cal = auto_detect_net_tape(frames)

    predictor = YoloGpuPredictor(det_weights="yolo11n.pt", pose_weights="yolo11n-pose.pt")
    assert predictor.device == "cuda:0"
    balls, people = predictor.scan_coarse(sample[:2], cal)
    assert isinstance(balls, list)
    assert isinstance(people, list)
    tracks = predictor.track_poses(sample[:2], cal)
    assert isinstance(tracks, list)


def test_detect_inference_device_priority_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HAIQ_DEVICE", raising=False)
    monkeypatch.delenv("VBALL_DEVICE", raising=False)

    def _fake_torch(*, cuda: bool = False, xpu: bool = False, mps: bool = False) -> object:
        return SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: cuda),
            xpu=SimpleNamespace(is_available=lambda: xpu),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
        )

    assert detect_inference_device(_fake_torch(cuda=True, xpu=True, mps=True)) == "cuda:0"
    assert detect_inference_device(_fake_torch(cuda=False, xpu=True, mps=True)) == "xpu:0"
    assert detect_inference_device(_fake_torch(cuda=False, xpu=False, mps=True)) == "mps"
    assert detect_inference_device(_fake_torch(cuda=False, xpu=False, mps=False)) == "cpu"

    # Legacy VBALL_DEVICE fallback still works
    monkeypatch.setenv("VBALL_DEVICE", "mps")
    assert detect_inference_device(_fake_torch(cuda=True)) == "mps"

    # HAIQ_DEVICE takes precedence over VBALL_DEVICE
    monkeypatch.setenv("HAIQ_DEVICE", "cpu")
    assert detect_inference_device(_fake_torch(cuda=True)) == "cpu"


def test_predictor_device_batch_defaults_and_weight_resolution(tmp_path: Path) -> None:
    pt = tmp_path / "yolo11m.pt"
    pt.write_bytes(b"")

    # MPS prefers .mlpackage when present and uses batch_size=8
    mlpkg = tmp_path / "yolo11m.mlpackage"
    mlpkg.mkdir()
    mps_pred = YoloGpuPredictor(det_weights=str(pt), device="mps")
    assert mps_pred._batch_size == 8
    assert mps_pred._resolve_weights(str(pt)) == str(mlpkg)
    assert mps_pred._infer_kwargs(str(pt)) == {}

    # CPU uses batch_size=4
    cpu_pred = YoloGpuPredictor(det_weights=str(pt), device="cpu")
    assert cpu_pred._batch_size == 4
    assert cpu_pred._infer_kwargs(str(pt)) == {}

    # XPU uses batch_size=8
    xpu_pred = YoloGpuPredictor(det_weights=str(pt), device="xpu:0")
    assert xpu_pred._batch_size == 8

    # CUDA uses batch_size=16 and FP16 for .pt
    cuda_pred = YoloGpuPredictor(det_weights=str(pt), device="cuda:0")
    assert cuda_pred._batch_size == 16
    assert cuda_pred._infer_kwargs(str(pt)) == {"quantize": "fp16"}
    assert cuda_pred._infer_kwargs(str(tmp_path / "yolo11m.engine")) == {}

    # Bare weight filenames resolve inside models_dir
    bare_pred = YoloGpuPredictor(det_weights="yolo11m.pt", device="cpu", models_dir=tmp_path)
    assert bare_pred._resolve_weights("yolo11m.pt") == str((tmp_path / "yolo11m.pt").resolve())

    # Compiled model load failure falls back cleanly to .pt weights
    calls: list[str] = []

    def _fake_yolo(path: str, *, task: str) -> str:
        calls.append(path)
        if path.endswith(".mlpackage"):
            raise RuntimeError("broken compiled engine")
        return f"loaded:{path}:{task}"

    model, resolved = mps_pred._load_yolo_model(_fake_yolo, str(pt), "detect")
    assert calls == [str(mlpkg), str(pt)]
    assert resolved == str(pt)
    assert model == f"loaded:{pt}:detect"


def test_detect_high_arc_motion_balls_recovers_above_net_dropouts() -> None:
    import cv2
    import numpy as np
    from haiq_lab.detector import _detect_high_arc_motion_balls
    from haiq_lab.models import NetCalibration

    cal = NetCalibration(left_point=Point2D(x=180.0, y=220.0), right_point=Point2D(x=980.0, y=220.0), is_manual=True)
    frames = []
    for f in range(16):
        img = np.full((480, 960, 3), 210, dtype=np.uint8)
        bx = int(600 - f * 20)
        by = int(150 - 8 * f + 0.5 * f * f)
        cv2.circle(img, (bx, by), 9, (40, 210, 235), -1)
        frames.append((f, f / 30.0, img))

    extra = _detect_high_arc_motion_balls(frames, cal, existing_by_frame={})
    assert len(extra) >= 12
    by_f = {d.frame_idx: d for d in extra}
    assert 8 in by_f
    assert abs(by_f[8].x - (600 - 8 * 20)) <= 4.0
    assert abs(by_f[8].y - (150 - 8 * 8 + 0.5 * 64)) <= 4.0


def test_yolo_predictor_skips_vfr_duplicates_and_conditional_tiling() -> None:
    import numpy as np
    from haiq_lab.detector import _find_unique_frame_indices
    from haiq_lab.models import NetCalibration

    cal = NetCalibration(left_point=Point2D(x=100.0, y=200.0), right_point=Point2D(x=540.0, y=200.0), is_manual=True)

    # Build 6 frames: f0 (moving ball at x=200), f1 (dup of f0), f2 (moving ball at x=260),
    # f3 (dup of f2), f4 (no ball -> should trigger tiling), f5 (dup of f4)
    img0 = np.full((360, 640, 3), 120, dtype=np.uint8)
    img0[100:120, 190:210] = 240
    img2 = np.full((360, 640, 3), 120, dtype=np.uint8)
    img2[100:120, 250:270] = 240
    img4 = np.full((360, 640, 3), 130, dtype=np.uint8)

    frames = [
        (0, 0.0 / 30.0, img0),
        (1, 1.0 / 30.0, img0.copy()),
        (2, 2.0 / 30.0, img2),
        (3, 3.0 / 30.0, img2.copy()),
        (4, 4.0 / 30.0, img4),
        (5, 5.0 / 30.0, img4.copy()),
    ]
    uniq, mapping = _find_unique_frame_indices(frames)
    assert uniq == [0, 2, 4]
    assert mapping == [0, 0, 1, 1, 2, 2]

    class _FakeArray:
        def __init__(self, data: list) -> None:
            self._data = data

        def tolist(self) -> list:
            return self._data

        def int(self) -> "_FakeArray":
            return self

    class _FakeBoxes:
        def __init__(self, xyxy: list, conf: list) -> None:
            self.xyxy = _FakeArray(xyxy)
            self.conf = _FakeArray(conf)

        def __len__(self) -> int:
            return len(self.xyxy.tolist())

    class _FakeDetModel:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int]] = []  # (imgsz, batch_len)

        def predict(self, imgs: list, *, imgsz: int, **_kw: object) -> list:
            self.calls.append((imgsz, len(imgs)))
            out = []
            for idx, _im in enumerate(imgs):
                if imgsz == 1280:
                    if idx == 0:
                        boxes = _FakeBoxes([[190.0, 100.0, 210.0, 120.0]], [0.8])
                    elif idx == 1:
                        boxes = _FakeBoxes([[250.0, 100.0, 270.0, 120.0]], [0.8])
                    else:
                        boxes = None
                    out.append(SimpleNamespace(boxes=boxes))
                else:
                    # Tile pass: only called for unique frame 2 (2 tiles)
                    out.append(SimpleNamespace(boxes=None))
            return out

    class _FakePoseModel:
        def __init__(self) -> None:
            self.calls: list[int] = []

        def track(self, imgs: list, **_kw: object) -> list:
            self.calls.append(len(imgs))
            out = []
            for _im in imgs:
                boxes = SimpleNamespace(id=_FakeArray([7]), xyxy=_FakeArray([[100.0, 150.0, 160.0, 320.0]]))
                kps = SimpleNamespace(
                    xy=_FakeArray([[[130.0, 170.0 + k * 5.0] for k in range(17)]]),
                    conf=_FakeArray([[0.9] * 17]),
                )
                out.append(SimpleNamespace(boxes=boxes, keypoints=kps))
            return out

    pred = YoloGpuPredictor(device="cpu")
    fake_det = _FakeDetModel()
    fake_pose = _FakePoseModel()
    pred._det_model = fake_det
    pred._pose_model = fake_pose

    balls = pred.detect_balls(frames, cal)
    # Full-frame pass saw only 3 unique frames; tile pass saw only 2 tiles (for the 1 frame without a ball)
    assert fake_det.calls == [(1280, 3), (960, 2)]
    # Detections expanded to duplicate frames f0, f1, f2, f3
    assert [b.frame_idx for b in balls] == [0, 1, 2, 3]

    tracks = pred.track_poses(frames, cal)
    # Pose tracker saw only 3 unique frames, expanded back to all 6 frames
    assert fake_pose.calls == [3]
    assert len(tracks) == 1
    assert [pf.frame_idx for pf in tracks[0].frames] == [0, 1, 2, 3, 4, 5]


def test_yolo_predictor_warmup_and_app_startup_preload(tmp_path: Path) -> None:
    import threading
    from fastapi.testclient import TestClient
    from haiq_lab.app import create_app
    from haiq_lab.config import AppConfig

    # 1. YoloGpuPredictor.warmup() runs a dummy pass on both det and pose models
    calls: list[tuple[str, dict]] = []

    class _FakeModel:
        def __init__(self, name: str) -> None:
            self.name = name

        def predict(self, imgs, **kwargs):
            calls.append((f"{self.name}:predict", kwargs))
            return []

        def track(self, imgs, **kwargs):
            calls.append((f"{self.name}:track", kwargs))
            return []

    pred = YoloGpuPredictor(device="cpu", models_dir=tmp_path)
    pred._det_model = _FakeModel("det")
    pred._pose_model = _FakeModel("pose")
    pred._det_resolved = "yolo11m.pt"
    pred._pose_resolved = "yolo11m-pose.pt"
    pred.warmup()
    assert [name for name, _ in calls] == ["det:predict", "pose:track"]
    assert calls[0][1]["imgsz"] == 1280
    assert calls[1][1]["imgsz"] == 1280

    # 2. FastAPI lifespan triggers predictor.warmup() automatically in background
    warmed = threading.Event()

    class _WarmupPredictor(SyntheticColorPredictor):
        def warmup(self) -> None:
            warmed.set()

    cfg = AppConfig(data_dir=tmp_path / "data")
    app = create_app(config=cfg, predictor=_WarmupPredictor(), warmup_on_startup=True)
    with TestClient(app) as client:
        assert warmed.wait(timeout=3.0)
        resp = client.get("/api/csrf")
        assert resp.status_code == 200


class _RecordingPredictor(SyntheticColorPredictor):
    def __init__(self) -> None:
        self.seen_ts: list[float] = []

    def scan_coarse(self, frames, calibration):
        self.seen_ts.extend(ts for _i, ts, _bgr in frames)
        return super().scan_coarse(frames, calibration)


@pytest.fixture(scope="module")
def long_clip(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("long") / "long.mp4"
    make_synthetic_baseline_video(path, duration_s=30.0, fps=10, rally_windows=[(4.0, 6.0), (20.0, 22.0)])
    return path


def test_scan_candidate_plays_only_decodes_inside_ranges(long_clip: Path) -> None:
    meta = probe_video(long_clip)
    cal = auto_detect_net_tape([])
    predictor = _RecordingPredictor()
    scan_candidate_plays(long_clip, cal, predictor, meta, ranges=[(2.0, 25.0)])
    assert predictor.seen_ts
    assert all(2.0 - 0.1 <= ts <= 25.0 + 0.1 for ts in predictor.seen_ts)


def test_scan_candidate_plays_windows_stay_inside_ranges(long_clip: Path) -> None:
    meta = probe_video(long_clip)
    ranges = [(0.0, 21.0), (21.5, 30.0)]
    windows = scan_candidate_plays(long_clip, auto_detect_net_tape([]), _RecordingPredictor(), meta, ranges=ranges)
    assert windows
    for ws, we in windows:
        assert any(rs <= ws < we <= re for rs, re in ranges)


def test_scan_candidate_plays_short_range_returns_range(long_clip: Path) -> None:
    meta = probe_video(long_clip)
    predictor = _RecordingPredictor()
    windows = scan_candidate_plays(long_clip, auto_detect_net_tape([]), predictor, meta, ranges=[(3.0, 8.0)])
    assert windows == [(3.0, 8.0)]
    assert predictor.seen_ts == []


def test_scan_candidate_plays_nvdec_uses_range_length(long_clip: Path, monkeypatch) -> None:
    import haiq_lab.detector as detector_mod

    seen: list[int] = []
    monkeypatch.setattr(detector_mod, "should_use_nvdec", lambda n: seen.append(n) or False)
    meta = probe_video(long_clip).model_copy(update={"frame_count": 500_000})
    scan_candidate_plays(long_clip, auto_detect_net_tape([]), _RecordingPredictor(), meta, ranges=[(0.0, 25.0)])
    assert seen == [int(25.0 * meta.fps)]


def test_legacy_session_load_mode_toggle_and_side_swap_clears_stale_hitter(
    synthetic_clip: tuple[Path, dict], tmp_path: Path
) -> None:
    clip_path, _gt = synthetic_clip
    meta = probe_video(clip_path)
    cal = auto_detect_net_tape([bgr for _i, _t, bgr in iter_video_frames(clip_path, sample_fps=4.0)])

    store = SessionStore(tmp_path / "sessions")
    sid = "sess_legacy_side"
    sdir = store.create_session_dir(sid)
    (sdir / "video_path.txt").write_text(str(clip_path), encoding="utf-8")
    play, _ = analyse_play_window(clip_path, 1, 0.0, meta.duration_s, cal, SyntheticColorPredictor(), meta, sdir)
    session = AnalysisSession(
        session_id=sid,
        filename=clip_path.name,
        created_at=datetime.now(timezone.utc).isoformat(),
        status="ready",
        progress_pct=100.0,
        metadata=meta,
        calibration=cal,
        plays=[play],
    )
    # Legacy-shaped session.json: no session_mode / summary keys
    legacy = session.model_dump(mode="json")
    legacy.pop("session_mode")
    legacy.pop("summary")
    (sdir / "session.json").write_text(json.dumps(legacy), encoding="utf-8")

    loaded = store.load_session(sid)
    assert loaded.session_mode == "drill"
    assert loaded.summary is not None
    assert loaded.summary.ours_count == 1

    matched = store.update_session_mode(sid, "match")
    assert matched.session_mode == "match"
    assert matched.summary is not None and matched.summary.session_mode == "match"
    ours_play = matched.plays[0]
    assert ours_play.team_side == "ours"
    tracks_by_id = {t.track_id: t for t in ours_play.tracks}
    assert tracks_by_id[ours_play.hitter_track_id].court_side == "attacking"

    swapped = store.update_play_team_side(sid, play.play_id, "opponent")
    opp = swapped.plays[0]
    assert opp.team_side == "opponent"
    assert opp.team_side_manual is True
    assert opp.hitter_track_id is not None
    assert tracks_by_id[opp.hitter_track_id].court_side == "blocking"
    assert opp.attack_zone.startswith("Opp ")
    assert swapped.summary is not None
    assert swapped.summary.ours_count == 0
    assert swapped.summary.opponent_count == 1
    assert swapped.summary.ours_all.play_count == 0
    assert all((sdir / "thumbnails" / km.thumbnail_rel_path).is_file() for km in opp.keyframes)

    # Persisted, and "auto" hands the side back to the classifier
    assert store.load_session(sid).plays[0].team_side == "opponent"
    auto = store.update_play_team_side(sid, play.play_id, "auto")
    assert auto.plays[0].team_side_manual is False
    assert auto.plays[0].team_side == "ours"
    assert tracks_by_id[auto.plays[0].hitter_track_id].court_side == "attacking"
    assert auto.summary is not None and auto.summary.ours_count == 1


def test_concurrent_analysis_write_and_mode_update_do_not_lose_changes(tmp_path: Path) -> None:
    """A background-analysis save that lands mid user edit must not be clobbered (or clobber it)."""
    import threading
    import time

    from haiq_lab.models import NetCalibration, VideoMetadata

    store = SessionStore(tmp_path / "sessions")
    sid = "sess_race"
    store.save_session(
        AnalysisSession(
            session_id=sid,
            filename="clip.mp4",
            created_at=datetime.now(timezone.utc).isoformat(),
            status="analysing",
            progress_pct=35.0,
            metadata=VideoMetadata(width=1280, height=720, fps=30.0, frame_count=300, duration_s=10.0, codec="h264"),
            calibration=NetCalibration(left_point=Point2D(x=100, y=300), right_point=Point2D(x=1180, y=300)),
        )
    )

    # Pause update_session_mode between its load and its save
    in_edit, release = threading.Event(), threading.Event()
    original_video_or_none = store._video_or_none

    def _paused_video_or_none(session_id: str):  # noqa: ANN202
        in_edit.set()
        release.wait(timeout=5.0)
        return original_video_or_none(session_id)

    store._video_or_none = _paused_video_or_none  # type: ignore[method-assign]

    def _analysis_progress(s: AnalysisSession) -> None:
        s.progress_pct = 70.0

    user = threading.Thread(target=store.update_session_mode, args=(sid, "match"))
    analysis = threading.Thread(target=store.mutate_session, args=(sid, _analysis_progress))
    user.start()
    assert in_edit.wait(timeout=5.0)
    analysis.start()
    time.sleep(0.2)  # give the analysis write every chance to interleave
    release.set()
    user.join(timeout=5.0)
    analysis.join(timeout=5.0)

    final = store.load_session(sid)
    assert final.session_mode == "match"
    assert final.progress_pct == 70.0


def _make_synthetic_landmarks(
    width: int,
    height: int,
    *,
    cam_pos: tuple[float, float, float] = (8.0, 12.5, 2.8),
    look_at: tuple[float, float, float] = (4.5, 0.5, 1.2),
    f_px: float = 950.0,
    net_height_m: float = 2.43,
) -> list:
    import numpy as np

    from haiq_lab.camera_calibration import REQUIRED_LANDMARK_KEYS, landmark_world_point
    from haiq_lab.models import CalibrationLandmark

    c_w = np.array([cam_pos[0], -cam_pos[1], cam_pos[2]], dtype=np.float64)
    target = np.array([look_at[0], -look_at[1], look_at[2]], dtype=np.float64)
    fwd = target - c_w
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    r_mat = np.vstack([right, down, fwd])
    t_vec = -r_mat @ c_w
    k_mat = np.array([[f_px, 0.0, width / 2.0], [0.0, f_px, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    landmarks = []
    for key in REQUIRED_LANDMARK_KEYS:
        xm, ym, zm = landmark_world_point(key, net_height_m=net_height_m)
        p_cam = r_mat @ np.array([xm, -ym, zm], dtype=np.float64) + t_vec
        uv = k_mat @ (p_cam / p_cam[2])
        landmarks.append(CalibrationLandmark(key=key, x=float(uv[0]), y=float(uv[1])))
    return landmarks


def test_save_camera_calibration_updates_net_and_recomputes_cached_plays(
    synthetic_clip: tuple[Path, dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip_path, _gt = synthetic_clip
    meta = probe_video(clip_path)
    frames = [bgr for _i, _t, bgr in iter_video_frames(clip_path, sample_fps=4.0)]
    cal = auto_detect_net_tape(frames)

    predictor = SyntheticColorPredictor()
    windows = scan_candidate_plays(clip_path, cal, predictor, meta)
    assert len(windows) == 1

    store = SessionStore(tmp_path / "sessions")
    sid = "sess_cam_cal"
    sdir = store.create_session_dir(sid)
    play, raw_balls = analyse_play_window(
        clip_path, 1, windows[0][0], windows[0][1], cal, predictor, meta, sdir
    )
    session = AnalysisSession(
        session_id=sid,
        filename=clip_path.name,
        created_at=datetime.now(timezone.utc).isoformat(),
        status="ready",
        progress_pct=100.0,
        metadata=meta,
        calibration=cal,
        plays=[play],
    )
    store.save_session(session)
    store.save_play_ball_cache(sid, play.play_id, raw_balls)
    before_peak_cm = play.set_trajectory.peak_height_cm if play.set_trajectory is not None else None

    def _forbid_yolo(*_args, **_kwargs):
        raise AssertionError("YOLO / video re-detection must not be invoked during cached recalibration")

    monkeypatch.setattr(YoloGpuPredictor, "__init__", _forbid_yolo)
    monkeypatch.setattr("haiq_lab.detector.analyse_play_window", _forbid_yolo)
    monkeypatch.setattr("haiq_lab.detector.scan_candidate_plays", _forbid_yolo)

    landmarks = _make_synthetic_landmarks(meta.width, meta.height, net_height_m=2.43)
    lm_map = {lm.key: lm for lm in landmarks}

    updated = store.save_camera_calibration(sid, landmarks, net_height_m=2.43)
    assert updated.camera_calibration is not None
    assert updated.camera_calibration.is_calibrated is True
    assert updated.calibration.is_manual is True
    assert updated.calibration.left_point.x == pytest.approx(lm_map["net_left_top"].x)
    assert updated.calibration.left_point.y == pytest.approx(lm_map["net_left_top"].y)
    assert updated.calibration.right_point.x == pytest.approx(lm_map["net_right_top"].x)
    assert updated.calibration.right_point.y == pytest.approx(lm_map["net_right_top"].y)
    assert updated.plays[0].set_trajectory is not None
    assert updated.plays[0].set_trajectory.peak_height_cm != before_peak_cm

    reloaded = store.load_session(sid)
    assert reloaded.camera_calibration is not None
    assert reloaded.camera_calibration.focal_length_px == pytest.approx(updated.camera_calibration.focal_length_px)


def test_legacy_session_json_without_camera_calibration_loads_cleanly(tmp_path: Path) -> None:
    from haiq_lab.models import NetCalibration, VideoMetadata

    store = SessionStore(tmp_path / "sessions")
    sid = "sess_legacy_cam"
    session = AnalysisSession(
        session_id=sid,
        filename="legacy.mp4",
        created_at=datetime.now(timezone.utc).isoformat(),
        status="ready",
        progress_pct=100.0,
        metadata=VideoMetadata(width=1280, height=720, fps=30.0, frame_count=90, duration_s=3.0, codec="h264"),
        calibration=NetCalibration(left_point=Point2D(x=150, y=300), right_point=Point2D(x=1130, y=300)),
    )
    store.save_session(session)
    sdir = store.session_dir(sid)
    raw = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
    raw.pop("camera_calibration", None)
    (sdir / "session.json").write_text(json.dumps(raw), encoding="utf-8")

    loaded = store.load_session(sid)
    assert loaded.camera_calibration is None


def test_detector_passes_camera_cal_to_play_analysis(
    synthetic_clip: tuple[Path, dict], tmp_path: Path
) -> None:
    from haiq_lab.camera_calibration import solve_camera_calibration

    clip_path, _gt = synthetic_clip
    meta = probe_video(clip_path)
    frames = [bgr for _i, _t, bgr in iter_video_frames(clip_path, sample_fps=4.0)]
    cal = auto_detect_net_tape(frames)
    landmarks = _make_synthetic_landmarks(
        meta.width,
        meta.height,
        cam_pos=(4.5, 11.0, 3.3),
        look_at=(4.5, 0.0, 1.2),
        f_px=1100.0,
        net_height_m=2.43,
    )
    cam_cal = solve_camera_calibration(landmarks, meta.width, meta.height, net_height_m=2.43)
    predictor = SyntheticColorPredictor()

    play_2d, _ = analyse_play_window(
        clip_path, 1, 0.0, meta.duration_s, cal, predictor, meta, tmp_path / "s2d"
    )
    play_3d, _ = analyse_play_window(
        clip_path, 1, 0.0, meta.duration_s, cal, predictor, meta, tmp_path / "s3d", camera_cal=cam_cal
    )
    assert play_3d.set_trajectory is not None and play_2d.set_trajectory is not None
    assert play_3d.set_trajectory.peak_height_cm is not None
    assert play_3d.set_trajectory.peak_height_cm != play_2d.set_trajectory.peak_height_cm

    shared = analyse_play_windows_shared(
        clip_path,
        [(0.0, meta.duration_s)],
        cal,
        predictor,
        meta,
        tmp_path / "shared",
        camera_cal=cam_cal,
    )
    assert len(shared) == 1
    assert shared[0][0].set_trajectory is not None
    assert shared[0][0].set_trajectory.peak_height_cm == play_3d.set_trajectory.peak_height_cm


def test_save_camera_calibration_reclassifies_cached_track_court_sides(tmp_path: Path) -> None:
    """Upgrading or recalibrating a session in 3D updates persisted play.tracks[i].court_side on disk."""
    from haiq_lab.camera_calibration import project_world_to_image, solve_camera_calibration
    from haiq_lab.models import NetCalibration, PlayAnalysis, PlayerTrack, PoseFrame, VideoMetadata

    width, height = 1920, 1080
    fps = 30.0
    landmarks = _make_synthetic_landmarks(
        width,
        height,
        cam_pos=(2.0, 11.0, 7.5),
        look_at=(4.5, 1.5, 0.8),
        f_px=1600.0,
        net_height_m=2.43,
    )
    cam = solve_camera_calibration(landmarks, width, height, net_height_m=2.43)

    def _track_from_world(track_id: int, x_m: float, y_m: float, stale_side: str) -> PlayerTrack:
        frames: list[PoseFrame] = []
        for f in range(10, 30):
            jump_m = 0.55 * max(0.0, 1.0 - ((f - 20) / 8.0) ** 2)
            feet = project_world_to_image(cam, x_m, y_m, jump_m)
            head = project_world_to_image(cam, x_m, y_m, 1.75 + jump_m)
            assert feet is not None and head is not None
            kps = [(0.0, 0.0, 0.0) for _ in range(17)]
            kps[0] = (head[0], head[1], 0.95)
            kps[5] = (head[0] - 12.0, head[1] + 15.0, 0.95)
            kps[6] = (head[0] + 12.0, head[1] + 15.0, 0.95)
            kps[11] = (feet[0] - 8.0, 0.5 * (head[1] + feet[1]), 0.95)
            kps[12] = (feet[0] + 8.0, 0.5 * (head[1] + feet[1]), 0.95)
            kps[15] = (feet[0] - 8.0, feet[1], 0.95)
            kps[16] = (feet[0] + 8.0, feet[1], 0.95)
            bbox = (min(head[0], feet[0]) - 20.0, head[1] - 8.0, max(head[0], feet[0]) + 20.0, feet[1] + 4.0)
            frames.append(PoseFrame(frame_idx=f, timestamp_s=f / fps, bbox=bbox, keypoints=kps))
        return PlayerTrack(track_id=track_id, court_side=stale_side, frames=frames)  # type: ignore[arg-type]

    # Track 1 stands on near court (4.5, 2.0) but was misclassified as "blocking";
    # Track 2 stands on far court (7.5, -0.5) but was misclassified as "attacking".
    near_hitter = _track_from_world(1, 4.5, 2.0, stale_side="blocking")
    far_blocker = _track_from_world(2, 7.5, -0.5, stale_side="attacking")

    play = PlayAnalysis(
        play_id="play_01_reclass",
        index=1,
        start_time_s=0.0,
        end_time_s=2.0,
        start_frame=0,
        end_frame=60,
        fps=fps,
        attack_zone="Zone 3 (Middle)",
        hitter_track_id=2,
        tracks=[near_hitter, far_blocker],
    )
    store = SessionStore(tmp_path / "sessions")
    sid = "sess_reclass"
    store.save_session(
        AnalysisSession(
            session_id=sid,
            filename="balcony.mp4",
            created_at=datetime.now(timezone.utc).isoformat(),
            status="ready",
            progress_pct=100.0,
            metadata=VideoMetadata(width=width, height=height, fps=fps, frame_count=90, duration_s=3.0, codec="h264"),
            calibration=NetCalibration(left_point=Point2D(x=200.0, y=500.0), right_point=Point2D(x=1700.0, y=500.0)),
            plays=[play],
        )
    )

    updated = store.save_camera_calibration(sid, landmarks, net_height_m=2.43)
    updated_sides = {t.track_id: t.court_side for t in updated.plays[0].tracks}
    assert updated_sides == {1: "attacking", 2: "blocking"}

    reloaded = store.load_session(sid)
    reloaded_sides = {t.track_id: t.court_side for t in reloaded.plays[0].tracks}
    assert reloaded_sides == {1: "attacking", 2: "blocking"}
    assert reloaded.plays[0].hitter_track_id == 1
