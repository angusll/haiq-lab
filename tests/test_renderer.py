"""Tests for annotated MP4 export renderer."""

from __future__ import annotations

from pathlib import Path

from vball_analyser.calibration import auto_detect_net_tape
from vball_analyser.detector import SyntheticColorPredictor, analyse_play_window
from vball_analyser.renderer import _hud_text, draw_play_overlays, export_annotated_play_mp4
from vball_analyser.video_io import iter_video_frames, probe_video


def test_export_annotated_play_mp4_with_contact_freeze(
    synthetic_clip: tuple[Path, dict], tmp_path: Path
) -> None:
    clip_path, _gt = synthetic_clip
    meta = probe_video(clip_path)
    frames = [bgr for _i, _t, bgr in iter_video_frames(clip_path, sample_fps=4.0)]
    cal = auto_detect_net_tape(frames)

    predictor = SyntheticColorPredictor()
    play, _ = analyse_play_window(
        clip_path, 1, 0.0, meta.duration_s, cal, predictor, meta, tmp_path / "sess"
    )

    no_freeze = export_annotated_play_mp4(
        clip_path, play, cal, tmp_path / "out_plain.mp4", freeze_at_contact_s=0.0
    )
    with_freeze = export_annotated_play_mp4(
        clip_path, play, cal, tmp_path / "out_freeze.mp4", freeze_at_contact_s=1.5
    )

    assert no_freeze.is_file()
    assert with_freeze.is_file()
    plain_meta = probe_video(no_freeze)
    freeze_meta = probe_video(with_freeze)
    assert freeze_meta.codec == "h264"
    expected_extra = int(round(1.5 * round(play.fps)))
    assert freeze_meta.frame_count >= plain_meta.frame_count + expected_extra - 2


def test_renderer_draws_opponent_header_and_unopposed_label() -> None:
    import numpy as np

    from vball_analyser.models import BlockSummary, HitterMetrics, NetCalibration, PlayAnalysis, Point2D, SetTrajectory

    cal = NetCalibration(left_point=Point2D(x=180.0, y=320.0), right_point=Point2D(x=1100.0, y=320.0), is_manual=True)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    base_play = PlayAnalysis(
        play_id="p1",
        index=1,
        start_time_s=0.0,
        end_time_s=2.0,
        start_frame=0,
        end_frame=60,
        fps=30.0,
        attack_zone="Zone 4 (Left)",
        set_trajectory=SetTrajectory(
            release_frame=10,
            release_time_s=10 / 30.0,
            contact_frame=40,
            contact_time_s=40 / 30.0,
            peak_frame=25,
            peak_point=Point2D(x=540.0, y=210.0),
            tempo_s=1.0,
            peak_height_px=110.0,
            peak_height_cm=108.0,
        ),
        hitter_metrics=HitterMetrics(contact_height_px=55.0, contact_height_cm=54.0, arm_extension_deg=165.0),
        block_summary=BlockSummary(block_state="closed_block"),
    )
    opp_play = base_play.model_copy(update={"team_side": "opponent", "attack_zone": "Opp Zone 4 (Left)"}, deep=True)
    unopposed_play = base_play.model_copy(deep=True)
    unopposed_play.block_summary.block_state = "unopposed"
    unopposed_play.block_summary.blockers = []
    unopposed_play.block_summary.seam_open = False

    for p in (opp_play, unopposed_play):
        out = draw_play_overlays(frame, p.start_frame, p, cal)
        assert out.shape == frame.shape

    opp_header, opp_rows = _hud_text(opp_play, cal)
    plain_header, plain_rows = _hud_text(unopposed_play, cal)
    assert "OPPONENT" in opp_header
    assert "OPPONENT" not in plain_header
    assert opp_rows[-1][0] == "Our Block"
    assert plain_rows[-1][:2] == ("Block Seam", "Unopposed")
