"""Integration tests for Serve Distribution REST API, CSRF protection, and video-only loading."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from tests.conftest import make_synthetic_baseline_video
from vball_analyser.app import create_app
from vball_analyser.config import AppConfig
from vball_analyser.detector import SyntheticColorPredictor


def _make_client(tmp_path: Path, **cfg_overrides) -> tuple[TestClient, AppConfig]:
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir(parents=True, exist_ok=True)
    cfg = AppConfig(
        data_dir=tmp_path / "data",
        secret_file=tmp_path / ".vball_secret",
        allowed_local_dirs=(allowed_dir,),
        **cfg_overrides,
    )
    app = create_app(config=cfg, predictor=SyntheticColorPredictor())
    return TestClient(app), cfg


def test_serve_endpoints_enforce_csrf_and_method_allowlist(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    with client:
        # Existing method allowlist remains intact
        assert client.delete("/api/sessions").status_code == 405
        assert client.patch("/api/serve-sessions").status_code == 405

        # Mutating POST without CSRF -> 403
        res = client.post("/api/serve-sessions", json={"name": "Blocked"})
        assert res.status_code == 403


def test_skip_analysis_local_video_load(tmp_path: Path) -> None:
    client, cfg = _make_client(tmp_path)
    vid = cfg.allowed_local_dirs[0] / "practice.mp4"
    make_synthetic_baseline_video(vid, duration_s=1.5, fps=15)

    with client:
        csrf = client.get("/api/csrf").json()["csrf_token"]
        res = client.post(
            "/api/sessions/local",
            json={"path": str(vid), "skip_analysis": True},
            headers={"X-CSRF-Token": csrf},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ready"
        assert body["progress_pct"] == 100.0
        assert body["plays"] == []


def test_serve_session_full_workflow(tmp_path: Path) -> None:
    client, cfg = _make_client(tmp_path)
    vid = cfg.allowed_local_dirs[0] / "serve_clip.mp4"
    make_synthetic_baseline_video(vid, duration_s=2.0, fps=15)

    with client:
        csrf = client.get("/api/csrf").json()["csrf_token"]
        hdr = {"X-CSRF-Token": csrf}

        # Load video without Set & Hit GPU analysis
        v_res = client.post("/api/sessions/local", json={"path": str(vid), "skip_analysis": True}, headers=hdr)
        assert v_res.status_code == 200
        video_session_id = v_res.json()["session_id"]

        # Create serve session linked to video
        c_res = client.post(
            "/api/serve-sessions",
            json={"name": "Thursday Practice", "video_session_id": video_session_id},
            headers=hdr,
        )
        assert c_res.status_code == 200
        sid = c_res.json()["session"]["serve_session_id"]
        assert c_res.json()["summary"]["total"] == 0

        # Degenerate calibration returns 400
        bad_cal = client.post(
            f"/api/serve-sessions/{sid}/calibration",
            json={
                "front_left": {"x": 100, "y": 300},
                "front_right": {"x": 500, "y": 300},
                "attack_right": {"x": 700, "y": 300},
                "attack_left": {"x": 200, "y": 300},
            },
            headers=hdr,
        )
        assert bad_cal.status_code == 400

        # Valid 4-corner front-3m calibration succeeds
        ok_cal = client.post(
            f"/api/serve-sessions/{sid}/calibration",
            json={
                "front_left": {"x": 220, "y": 370},
                "front_right": {"x": 836, "y": 370},
                "attack_right": {"x": 896, "y": 435},
                "attack_left": {"x": 160, "y": 435},
            },
            headers=hdr,
        )
        assert ok_cal.status_code == 200
        assert ok_cal.json()["session"]["court_calibration"]["is_calibrated"] is True

        # Add manual serve in P1-P2 seam
        add_res = client.post(
            f"/api/serve-sessions/{sid}/serves",
            json={"x_m": 3.15, "y_m": 6.3, "result": "in", "server_name": "#7"},
            headers=hdr,
        )
        assert add_res.status_code == 200
        assert add_res.json()["summary"]["in_pct"] == 100.0
        assert add_res.json()["summary"]["seam_pct"] == 100.0
        serve_id = add_res.json()["session"]["serves"][0]["serve_id"]

        # Update serve to net error
        upd_res = client.post(
            f"/api/serve-sessions/{sid}/serves/{serve_id}/update",
            json={"result": "net"},
            headers=hdr,
        )
        assert upd_res.status_code == 200
        assert upd_res.json()["summary"]["error_pct"] == 100.0
        assert upd_res.json()["summary"]["seam_count"] == 0

        # Delete serve
        del_s = client.post(f"/api/serve-sessions/{sid}/serves/{serve_id}/delete", headers=hdr)
        assert del_s.status_code == 200
        assert del_s.json()["summary"]["total"] == 0

        # Clear serves route
        client.post(f"/api/serve-sessions/{sid}/serves", json={"x_m": 2.0, "y_m": 6.0, "result": "in"}, headers=hdr)
        clr = client.post(f"/api/serve-sessions/{sid}/serves/clear", headers=hdr)
        assert clr.status_code == 200
        assert clr.json()["summary"]["total"] == 0

        # Trigger auto-detect and wait for completion
        ad_res = client.post(f"/api/serve-sessions/{sid}/auto-detect", json={"server_name": "#7"}, headers=hdr)
        assert ad_res.status_code == 200
        deadline = time.monotonic() + 30.0
        final_status = ad_res.json()["session"]["status"]
        while final_status == "scanning" and time.monotonic() < deadline:
            time.sleep(0.25)
            final_status = client.get(f"/api/serve-sessions/{sid}").json()["session"]["status"]
        assert final_status == "ready"

        # List & delete serve session
        assert any(s["serve_session_id"] == sid for s in client.get("/api/serve-sessions").json())
        del_sess = client.post(f"/api/serve-sessions/{sid}/delete", headers=hdr)
        assert del_sess.status_code == 200
        assert client.get(f"/api/serve-sessions/{sid}").status_code == 404


def test_post_mutations_respect_server_filter_query(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    with client:
        csrf = client.get("/api/csrf").json()["csrf_token"]
        hdr = {"X-CSRF-Token": csrf}
        sid = client.post("/api/serve-sessions", json={"name": "Filter Test"}, headers=hdr).json()["session"]["serve_session_id"]
        client.post(f"/api/serve-sessions/{sid}/serves", json={"x_m": 2.0, "y_m": 6.0, "result": "in", "server_name": "#9"}, headers=hdr)

        # Adding a serve for #7 with ?server=%237 must return #7's filtered summary (total == 1, not 2)
        res = client.post(
            f"/api/serve-sessions/{sid}/serves?server=%237",
            json={"x_m": 3.15, "y_m": 6.3, "result": "ace", "server_name": "#7"},
            headers=hdr,
        )
        assert res.status_code == 200
        assert res.json()["summary"]["total"] == 1
        assert res.json()["summary"]["ace_pct"] == 100.0


def test_calibrate_court_from_net_endpoint(tmp_path: Path) -> None:
    client, cfg = _make_client(tmp_path)
    vid = cfg.allowed_local_dirs[0] / "net_cal.mp4"
    make_synthetic_baseline_video(vid, duration_s=1.5, fps=15)
    with client:
        csrf = client.get("/api/csrf").json()["csrf_token"]
        hdr = {"X-CSRF-Token": csrf}
        vid_id = client.post("/api/sessions/local", json={"path": str(vid), "skip_analysis": True}, headers=hdr).json()["session_id"]
        sid = client.post("/api/serve-sessions", json={"name": "Net Cal", "video_session_id": vid_id}, headers=hdr).json()["session"]["serve_session_id"]

        res = client.post(
            f"/api/serve-sessions/{sid}/calibration/from-net",
            json={
                "left_top": {"x": 215.0, "y": 252.0},
                "right_top": {"x": 978.0, "y": 260.0},
                "sideline_point": {"x": 40.0, "y": 515.0},
                "net_height_m": 2.43,
            },
            headers=hdr,
        )
        assert res.status_code == 200
        cal = res.json()["session"]["court_calibration"]
        assert cal["is_calibrated"] is True
        assert cal["method"] == "net"
        assert cal["net_left_top"]["x"] == 215.0
        assert cal["sideline_point"]["x"] == 40.0


def test_index_contains_tabs_and_serves_serve_tab_js(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    with client:
        html = client.get("/").text
        assert 'data-tab="studio"' in html
        assert 'data-tab="serve"' in html
        assert 'id="serveTab"' in html
        assert 'id="serveCourtCanvas"' in html
        assert 'id="selectedServeResult"' in html
        assert 'id="toggleCalOverlayBtn"' in html
        assert 'id="deleteServeSessionBtn"' in html
        assert 'id="clearServesBtn"' in html
        assert 'class="topbar-left"' in html
        assert "/static/serve_tab.js" in html
        js = client.get("/static/serve_tab.js")
        assert js.status_code == 200


def test_duplicate_auto_detect_returns_409(tmp_path: Path) -> None:
    client, cfg = _make_client(tmp_path)
    vid = cfg.allowed_local_dirs[0] / "dup_scan.mp4"
    make_synthetic_baseline_video(vid, duration_s=1.5, fps=15)
    with client:
        csrf = client.get("/api/csrf").json()["csrf_token"]
        hdr = {"X-CSRF-Token": csrf}
        vid_id = client.post("/api/sessions/local", json={"path": str(vid), "skip_analysis": True}, headers=hdr).json()["session_id"]
        sid = client.post("/api/serve-sessions", json={"name": "Dup Scan", "video_session_id": vid_id}, headers=hdr).json()["session"]["serve_session_id"]
        client.post(
            f"/api/serve-sessions/{sid}/calibration",
            json={
                "front_left": {"x": 200.0, "y": 320.0},
                "front_right": {"x": 850.0, "y": 320.0},
                "attack_right": {"x": 940.0, "y": 420.0},
                "attack_left": {"x": 110.0, "y": 420.0},
            },
            headers=hdr,
        )
        # Simulate an active scanning state on disk
        from vball_analyser.serve_storage import ServeSessionStore

        sstore = ServeSessionStore(cfg.serve_sessions_dir)
        sess = sstore.load_session(sid)
        sess.status = "scanning"
        sstore.save_session(sess)

        dup = client.post(f"/api/serve-sessions/{sid}/auto-detect", json={"server_name": "#7"}, headers=hdr)
        assert dup.status_code == 409


def test_receive_quality_api_endpoints_and_server_filter(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    with client:
        csrf = client.get("/api/csrf").json()["csrf_token"]
        hdr = {"X-CSRF-Token": csrf}

        # Create session returns empty receive_summary and default setter_target
        c_res = client.post("/api/serve-sessions", json={"name": "Receive API Test"}, headers=hdr)
        assert c_res.status_code == 200
        c_body = c_res.json()
        sid = c_body["session"]["serve_session_id"]
        assert c_body["session"]["setter_target"] == {"x": 6.0, "y": 0.8}
        assert c_body["receive_summary"]["scored_count"] == 0
        assert c_body["receive_summary"]["avg_rating"] == 0.0

        # CSRF enforced on update / add / serve update
        assert client.post(f"/api/serve-sessions/{sid}/update", json={"setter_target": {"x": 5.0, "y": 1.0}}).status_code == 403
        assert client.post(f"/api/serve-sessions/{sid}/serves", json={"x_m": 4.5, "y_m": 6.5}).status_code == 403

        # Chart a pass for #7 received by P1 near setter target -> score 3
        a1 = client.post(
            f"/api/serve-sessions/{sid}/serves",
            json={
                "x_m": 2.0,
                "y_m": 6.5,
                "result": "in",
                "server_name": "#7",
                "passer_label": "P1",
                "pass_x_m": 6.1,
                "pass_y_m": 1.0,
            },
            headers=hdr,
        )
        assert a1.status_code == 200
        s1_id = a1.json()["session"]["serves"][0]["serve_id"]
        assert a1.json()["session"]["serves"][0]["receive_score"] == 3
        assert a1.json()["receive_summary"]["scored_count"] == 1
        assert a1.json()["receive_summary"]["avg_rating"] == 3.0
        assert a1.json()["receive_summary"]["perfect_pct"] == 100.0
        assert a1.json()["receive_summary"]["by_passer"][0]["passer_label"] == "P1"

        # Chart an ace for #9 -> score 0
        a2 = client.post(
            f"/api/serve-sessions/{sid}/serves",
            json={"x_m": 7.5, "y_m": 7.5, "result": "ace", "server_name": "#9", "passer_label": "P3"},
            headers=hdr,
        )
        assert a2.status_code == 200
        assert a2.json()["receive_summary"]["scored_count"] == 2
        assert a2.json()["receive_summary"]["avg_rating"] == 1.5
        assert a2.json()["receive_summary"]["in_system_pct"] == 50.0

        # Server-filtered GET returns only #7's receive_summary
        g_filt = client.get(f"/api/serve-sessions/{sid}?server=%237")
        assert g_filt.status_code == 200
        assert g_filt.json()["receive_summary"]["scored_count"] == 1
        assert g_filt.json()["receive_summary"]["avg_rating"] == 3.0

        # Manual score override on s1 -> score 1, receive_score_manual=True
        u1 = client.post(
            f"/api/serve-sessions/{sid}/serves/{s1_id}/update?server=%237",
            json={"receive_score": 1},
            headers=hdr,
        )
        assert u1.status_code == 200
        assert u1.json()["session"]["serves"][0]["receive_score"] == 1
        assert u1.json()["session"]["serves"][0]["receive_score_manual"] is True
        assert u1.json()["receive_summary"]["avg_rating"] == 1.0

        # Clear manual score override -> reverts to auto score 3
        u2 = client.post(
            f"/api/serve-sessions/{sid}/serves/{s1_id}/update",
            json={"clear_receive_score": True},
            headers=hdr,
        )
        assert u2.status_code == 200
        assert u2.json()["session"]["serves"][0]["receive_score"] == 3
        assert u2.json()["session"]["serves"][0]["receive_score_manual"] is False

        # Move setter_target via /update -> clamps and recomputes s1 score to 0
        upd_sess = client.post(
            f"/api/serve-sessions/{sid}/update",
            json={"setter_target": {"x": 0.2, "y": 0.1}},
            headers=hdr,
        )
        assert upd_sess.status_code == 200
        assert upd_sess.json()["session"]["serves"][0]["receive_score"] == 0

        # Resize scoring rings via /update -> enlarges red/yellow/green rings and recomputes s1 score
        upd_rings = client.post(
            f"/api/serve-sessions/{sid}/update",
            json={"setter_target": {"x": 6.0, "y": 0.8}, "receive_ring_radii_m": [0.1, 0.2, 1.0]},
            headers=hdr,
        )
        assert upd_rings.status_code == 200
        assert upd_rings.json()["session"]["receive_ring_radii_m"] == [0.4, 0.7, 1.0]
        assert upd_rings.json()["session"]["serves"][0]["receive_score"] == 3

        # Restore setter_target to (0.5, 0.2) and default rings so subsequent assertions stay unchanged
        upd_sess = client.post(
            f"/api/serve-sessions/{sid}/update",
            json={"setter_target": {"x": 0.2, "y": 0.1}, "receive_ring_radii_m": [1.5, 3.2, 4.8]},
            headers=hdr,
        )
        assert upd_sess.status_code == 200
        assert upd_sess.json()["session"]["setter_target"] == {"x": 0.5, "y": 0.2}
        assert upd_sess.json()["session"]["serves"][0]["receive_score"] == 0
        assert upd_sess.json()["receive_summary"]["avg_rating"] == 0.0

        # Move pass destination near new setter_target (0.5, 0.2) and clear passer_label
        u3 = client.post(
            f"/api/serve-sessions/{sid}/serves/{s1_id}/update",
            json={"pass_x_m": 0.8, "pass_y_m": 0.5, "clear_passer_label": True},
            headers=hdr,
        )
        assert u3.status_code == 200
        assert u3.json()["session"]["serves"][0]["receive_score"] == 3
        assert u3.json()["session"]["serves"][0]["passer_label"] is None

        # Clear pass removes pass coords & score for "in" serve
        u4 = client.post(
            f"/api/serve-sessions/{sid}/serves/{s1_id}/update",
            json={"clear_pass": True},
            headers=hdr,
        )
        assert u4.status_code == 200
        assert u4.json()["session"]["serves"][0]["pass_x_m"] is None
        assert u4.json()["session"]["serves"][0]["receive_score"] is None
        assert u4.json()["receive_summary"]["scored_count"] == 1  # only the ace remains scored

        # Delete returns updated receive_summary
        d1 = client.post(f"/api/serve-sessions/{sid}/serves/{s1_id}/delete", headers=hdr)
        assert d1.status_code == 200
        assert "receive_summary" in d1.json()
        assert d1.json()["receive_summary"]["scored_count"] == 1


def _load_local(client: TestClient, hdr: dict, path: Path, skip: bool = True) -> dict:
    res = client.post("/api/sessions/local", json={"path": str(path), "skip_analysis": skip}, headers=hdr)
    assert res.status_code == 200
    return res.json()


def _wait_video_ready(client: TestClient, session_id: str) -> dict:
    deadline = time.monotonic() + 30.0
    body = client.get(f"/api/sessions/{session_id}").json()
    while body["status"] in {"queued", "scanning", "analysing"} and time.monotonic() < deadline:
        time.sleep(0.1)
        body = client.get(f"/api/sessions/{session_id}").json()
    return body


def test_long_local_video_skips_auto_analysis(tmp_path: Path, monkeypatch) -> None:
    import vball_analyser.app as app_mod

    calls: list[Path] = []
    real_ensure = app_mod.ensure_web_playable_mp4
    monkeypatch.setattr(app_mod, "ensure_web_playable_mp4", lambda src, sdir: calls.append(src) or real_ensure(src, sdir))
    client, cfg = _make_client(tmp_path, auto_analyse_max_sec=1.0)
    vid = cfg.allowed_local_dirs[0] / "long.mp4"
    make_synthetic_baseline_video(vid, duration_s=1.5, fps=15)
    with client:
        hdr = {"X-CSRF-Token": client.get("/api/csrf").json()["csrf_token"]}
        body = _load_local(client, hdr, vid, skip=False)
        assert body["status"] == "queued"
        assert body["analysed_ranges"] is None
        ready = _wait_video_ready(client, body["session_id"])
        assert ready["status"] == "ready"
        assert ready["analysed_ranges"] is None
        assert ready["plays"] == []

        with vid.open("rb") as fh:
            up = client.post(
                "/api/sessions/upload",
                files={"file": ("long.mp4", fh.read(), "video/mp4")},
                headers=hdr,
            )
        assert up.status_code == 200
        assert up.json()["status"] == "queued"
        assert up.json()["analysed_ranges"] is None
        up_ready = _wait_video_ready(client, up.json()["session_id"])
        assert up_ready["status"] == "ready"
        assert up_ready["plays"] == []
    assert len(calls) == 2


class _FailingPredictor(SyntheticColorPredictor):
    def detect_balls(self, frames, calibration):
        raise RuntimeError("boom")


def test_failed_analysis_clears_analysed_ranges(tmp_path: Path) -> None:
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir(parents=True)
    cfg = AppConfig(data_dir=tmp_path / "data", secret_file=tmp_path / ".vball_secret", allowed_local_dirs=(allowed_dir,))
    client = TestClient(create_app(config=cfg, predictor=_FailingPredictor()))
    vid = allowed_dir / "fail.mp4"
    make_synthetic_baseline_video(vid, duration_s=1.5, fps=15)
    landmarks = _synthetic_camera_landmarks_payload()
    with client:
        hdr = {"X-CSRF-Token": client.get("/api/csrf").json()["csrf_token"]}
        sid = _load_local(client, hdr, vid, skip=True)["session_id"]
        cal_res = client.post(
            f"/api/sessions/{sid}/camera-calibration",
            json={"landmarks": landmarks, "net_height_m": 2.43},
            headers=hdr,
        )
        assert cal_res.status_code == 200
        rerun_res = client.post(f"/api/sessions/{sid}/rerun", json={}, headers=hdr)
        assert rerun_res.status_code == 200
        body = _wait_video_ready(client, sid)
        assert body["status"] == "error"
        assert body["analysed_ranges"] is None


def test_short_local_video_requires_calibration_then_analyses_full_range(tmp_path: Path) -> None:
    client, cfg = _make_client(tmp_path)
    vid = cfg.allowed_local_dirs[0] / "short.mp4"
    make_synthetic_baseline_video(vid, duration_s=1.5, fps=15)
    landmarks = _synthetic_camera_landmarks_payload()
    with client:
        hdr = {"X-CSRF-Token": client.get("/api/csrf").json()["csrf_token"]}
        body = _load_local(client, hdr, vid, skip=False)
        assert body["status"] == "queued"
        assert body["analysed_ranges"] is None
        assert body["camera_calibration"] is None

        ready = _wait_video_ready(client, body["session_id"])
        assert ready["status"] == "ready"
        assert ready["plays"] == []

        cal_res = client.post(
            f"/api/sessions/{body['session_id']}/camera-calibration",
            json={"landmarks": landmarks, "net_height_m": 2.43},
            headers=hdr,
        )
        assert cal_res.status_code == 200
        rerun = client.post(f"/api/sessions/{body['session_id']}/rerun", json={}, headers=hdr)
        assert rerun.status_code == 200
        assert rerun.json()["status"] == "queued"
        assert rerun.json()["analysed_ranges"] == [[0.0, body["metadata"]["duration_s"]]]
        analysed = _wait_video_ready(client, body["session_id"])
        assert analysed["status"] == "ready"
        assert len(analysed["plays"]) >= 1


def test_rerun_validates_and_stores_ranges(tmp_path: Path) -> None:
    client, cfg = _make_client(tmp_path)
    vid = cfg.allowed_local_dirs[0] / "rerun.mp4"
    make_synthetic_baseline_video(vid, duration_s=1.5, fps=15)
    landmarks = _synthetic_camera_landmarks_payload()
    with client:
        hdr = {"X-CSRF-Token": client.get("/api/csrf").json()["csrf_token"]}

        sid = _load_local(client, hdr, vid)["session_id"]
        assert (
            client.post(
                f"/api/sessions/{sid}/camera-calibration",
                json={"landmarks": landmarks, "net_height_m": 2.43},
                headers=hdr,
            ).status_code
            == 200
        )
        bad = client.post(f"/api/sessions/{sid}/rerun", json={"ranges": [{"start_s": 50, "end_s": 60}]}, headers=hdr)
        assert bad.status_code == 400

        too_many = [{"start_s": float(i), "end_s": float(i) + 0.5} for i in range(21)]
        assert client.post(f"/api/sessions/{sid}/rerun", json={"ranges": too_many}, headers=hdr).status_code == 422

        ok = client.post(f"/api/sessions/{sid}/rerun", json={"ranges": [{"start_s": 0.0, "end_s": 1.4}]}, headers=hdr)
        assert ok.status_code == 200
        assert ok.json()["analysed_ranges"] == [[0.0, 1.4]]

        sid2 = _load_local(client, hdr, vid)
        assert (
            client.post(
                f"/api/sessions/{sid2['session_id']}/camera-calibration",
                json={"landmarks": landmarks, "net_height_m": 2.43},
                headers=hdr,
            ).status_code
            == 200
        )
        full = client.post(f"/api/sessions/{sid2['session_id']}/rerun", json={}, headers=hdr)
        assert full.status_code == 200
        assert full.json()["analysed_ranges"] == [[0.0, sid2["metadata"]["duration_s"]]]


def test_auto_detect_validates_ranges(tmp_path: Path) -> None:
    client, cfg = _make_client(tmp_path)
    vid = cfg.allowed_local_dirs[0] / "serve_rng.mp4"
    make_synthetic_baseline_video(vid, duration_s=1.5, fps=15)
    with client:
        hdr = {"X-CSRF-Token": client.get("/api/csrf").json()["csrf_token"]}
        vid_id = _load_local(client, hdr, vid)["session_id"]
        sid = client.post("/api/serve-sessions", json={"name": "Rng", "video_session_id": vid_id}, headers=hdr).json()["session"]["serve_session_id"]
        client.post(
            f"/api/serve-sessions/{sid}/calibration",
            json={
                "front_left": {"x": 200.0, "y": 320.0},
                "front_right": {"x": 850.0, "y": 320.0},
                "attack_right": {"x": 940.0, "y": 420.0},
                "attack_left": {"x": 110.0, "y": 420.0},
            },
            headers=hdr,
        )
        bad = client.post(
            f"/api/serve-sessions/{sid}/auto-detect",
            json={"server_name": "#7", "ranges": [{"start_s": 40.0, "end_s": 50.0}]},
            headers=hdr,
        )
        assert bad.status_code == 400
        ok = client.post(
            f"/api/serve-sessions/{sid}/auto-detect",
            json={"server_name": "#7", "ranges": [{"start_s": 0.0, "end_s": 1.4}]},
            headers=hdr,
        )
        assert ok.status_code == 200


def test_serve_session_mode_passers_roster_sanitization_and_splits_api(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    with client:
        csrf = client.get("/api/csrf").json()["csrf_token"]
        hdr = {"X-CSRF-Token": csrf}

        c_res = client.post("/api/serve-sessions", json={"name": "Mode Test"}, headers=hdr)
        assert c_res.status_code == 200
        sid = c_res.json()["session"]["serve_session_id"]
        assert c_res.json()["session"]["session_mode"] == "drill"
        assert c_res.json()["session"]["passers_roster"] == []
        assert c_res.json()["receive_summary"]["active_group_by"] == "slot"

        m_res = client.post("/api/serve-sessions", json={"name": "Match", "session_mode": "match"}, headers=hdr)
        assert m_res.json()["session"]["session_mode"] == "match"
        assert client.post("/api/serve-sessions", json={"session_mode": "scrimmage"}, headers=hdr).status_code == 422

        # CSRF enforced on update
        assert client.post(f"/api/serve-sessions/{sid}/update", json={"session_mode": "match"}).status_code == 403

        u = client.post(f"/api/serve-sessions/{sid}/update", json={"session_mode": "match"}, headers=hdr)
        assert u.status_code == 200
        assert u.json()["session"]["session_mode"] == "match"
        assert u.json()["receive_summary"]["active_group_by"] == "passer"
        u = client.post(f"/api/serve-sessions/{sid}/update", json={"session_mode": "drill"}, headers=hdr)
        assert u.json()["receive_summary"]["active_group_by"] == "slot"
        assert client.post(f"/api/serve-sessions/{sid}/update", json={"session_mode": "invalid"}, headers=hdr).status_code == 422

        roster = ["  OH1 ", "OH1", "", "   ", "<img src=x onerror=1>", "L" * 40] + [f"P{i}" for i in range(30)]
        r = client.post(f"/api/serve-sessions/{sid}/update", json={"passers_roster": roster}, headers=hdr)
        assert r.status_code == 200
        stored = r.json()["session"]["passers_roster"]
        assert len(stored) == 24
        assert stored[:3] == ["OH1", "<img src=x onerror=1>", "L" * 24]
        assert len(set(stored)) == 24
        assert all(len(n) <= 24 for n in stored)
        assert client.get(f"/api/serve-sessions/{sid}").json()["session"]["passers_roster"] == stored

        # Slot override via API, then clear -> re-inferred
        a = client.post(
            f"/api/serve-sessions/{sid}/serves",
            json={"x_m": 2.0, "y_m": 3.0, "result": "in", "slot_label": "Right", "receive_score": 2},
            headers=hdr,
        )
        assert a.status_code == 200
        serve = a.json()["session"]["serves"][0]
        assert (serve["slot_label"], serve["slot_label_manual"]) == ("Right", True)
        assert a.json()["receive_summary"]["by_slot"][0]["passer_label"] == "Right"
        c = client.post(
            f"/api/serve-sessions/{sid}/serves/{serve['serve_id']}/update",
            json={"clear_slot_label": True},
            headers=hdr,
        )
        assert c.status_code == 200
        assert c.json()["session"]["serves"][0]["slot_label"] == "Left"
        assert c.json()["session"]["serves"][0]["slot_label_manual"] is False
        too_long = client.post(
            f"/api/serve-sessions/{sid}/serves/{serve['serve_id']}/update",
            json={"slot_label": "X" * 25},
            headers=hdr,
        )
        assert too_long.status_code == 422


def _synthetic_camera_landmarks_payload(
    width: int = 1280,
    height: int = 720,
    *,
    cam_pos: tuple[float, float, float] = (4.5, 11.0, 3.3),
    look_at: tuple[float, float, float] = (4.5, 0.0, 1.2),
    f_px: float = 1100.0,
    net_height_m: float = 2.43,
) -> list[dict]:
    import numpy as np

    from vball_analyser.camera_calibration import REQUIRED_LANDMARK_KEYS, landmark_world_point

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
        landmarks.append({"key": key, "x": float(uv[0]), "y": float(uv[1])})
    return landmarks


def test_upload_and_local_load_start_uncalibrated_without_auto_analysis(tmp_path: Path, monkeypatch) -> None:
    import vball_analyser.calibration as cal_mod

    def _forbid_auto_net(*_args, **_kwargs):
        raise AssertionError("auto_detect_net_tape must not be called on upload/local load")

    monkeypatch.setattr(cal_mod, "auto_detect_net_tape", _forbid_auto_net)

    client, cfg = _make_client(tmp_path)
    vid = cfg.allowed_local_dirs[0] / "uncal.mp4"
    make_synthetic_baseline_video(vid, duration_s=1.5, fps=15)

    with client:
        hdr = {"X-CSRF-Token": client.get("/api/csrf").json()["csrf_token"]}

        local_res = client.post("/api/sessions/local", json={"path": str(vid)}, headers=hdr)
        assert local_res.status_code == 200
        local_body = local_res.json()
        assert local_body["status"] in {"queued", "ready"}
        assert local_body["camera_calibration"] is None
        assert local_body["plays"] == []
        assert local_body["analysed_ranges"] is None

        local_ready = _wait_video_ready(client, local_body["session_id"])
        assert local_ready["status"] == "ready"
        assert local_ready["camera_calibration"] is None
        assert local_ready["plays"] == []
        assert local_ready["wireframe"] is None

        rerun_local = client.post(f"/api/sessions/{local_body['session_id']}/rerun", json={}, headers=hdr)
        assert rerun_local.status_code == 400
        assert "Calibrate the camera" in rerun_local.json()["detail"]

        add_local = client.post(
            f"/api/sessions/{local_body['session_id']}/plays/add",
            json={"center_time_s": 0.7},
            headers=hdr,
        )
        assert add_local.status_code == 400
        assert "Calibrate the camera" in add_local.json()["detail"]

        with vid.open("rb") as fh:
            up_res = client.post(
                "/api/sessions/upload",
                files={"file": ("uncal.mp4", fh.read(), "video/mp4")},
                headers=hdr,
            )
        assert up_res.status_code == 200
        up_body = up_res.json()
        assert up_body["status"] in {"queued", "ready"}
        assert up_body["camera_calibration"] is None
        assert up_body["plays"] == []
        assert up_body["analysed_ranges"] is None

        up_ready = _wait_video_ready(client, up_body["session_id"])
        assert up_ready["status"] == "ready"
        assert up_ready["camera_calibration"] is None
        assert up_ready["plays"] == []

        rerun_up = client.post(f"/api/sessions/{up_body['session_id']}/rerun", json={}, headers=hdr)
        assert rerun_up.status_code == 400
        assert "Calibrate the camera" in rerun_up.json()["detail"]

        srv_res = client.post(
            "/api/serve-sessions",
            json={"name": "Uncal Serve", "video_session_id": local_body["session_id"]},
            headers=hdr,
        )
        assert srv_res.status_code == 200
        srv_id = srv_res.json()["session"]["serve_session_id"]
        ad_res = client.post(
            f"/api/serve-sessions/{srv_id}/auto-detect",
            json={"server_name": "#7"},
            headers=hdr,
        )
        assert ad_res.status_code == 400
        assert "Calibrate the camera" in ad_res.json()["detail"]


def test_camera_calibration_preview_and_save_syncs_serve_session(tmp_path: Path) -> None:
    client, cfg = _make_client(tmp_path)
    vid = cfg.allowed_local_dirs[0] / "cam_cal.mp4"
    make_synthetic_baseline_video(vid, duration_s=2.0, fps=15)
    landmarks_224 = _synthetic_camera_landmarks_payload(net_height_m=2.24)
    landmarks_243 = _synthetic_camera_landmarks_payload(net_height_m=2.43)

    with client:
        hdr = {"X-CSRF-Token": client.get("/api/csrf").json()["csrf_token"]}
        vid_id = _load_local(client, hdr, vid, skip=True)["session_id"]
        srv_id = client.post(
            "/api/serve-sessions",
            json={"name": "Synced Serve", "video_session_id": vid_id},
            headers=hdr,
        ).json()["session"]["serve_session_id"]

        # Preview is stateless
        prev_res = client.post(
            f"/api/sessions/{vid_id}/camera-calibration/preview",
            json={"landmarks": landmarks_224, "net_height_m": 2.24},
            headers=hdr,
        )
        assert prev_res.status_code == 200
        prev_body = prev_res.json()
        assert prev_body["quality"] == "good"
        assert prev_body["camera_calibration"]["is_calibrated"] is True
        assert prev_body["camera_calibration"]["net_height_m"] == 2.24
        assert set(prev_body["wireframe"].keys()) == {"floor", "net", "antennas"}

        still_uncal = client.get(f"/api/sessions/{vid_id}").json()
        assert still_uncal["camera_calibration"] is None
        assert still_uncal["wireframe"] is None

        # Save persists calibration, syncs linked serve session, and returns session + wireframe + quality
        save_res = client.post(
            f"/api/sessions/{vid_id}/camera-calibration",
            json={"landmarks": landmarks_243, "net_height_m": 2.43},
            headers=hdr,
        )
        assert save_res.status_code == 200
        save_body = save_res.json()
        assert save_body["quality"] == "good"
        assert save_body["session"]["camera_calibration"]["is_calibrated"] is True
        assert save_body["session"]["calibration"]["is_manual"] is True
        assert set(save_body["wireframe"].keys()) == {"floor", "net", "antennas"}

        get_vid = client.get(f"/api/sessions/{vid_id}").json()
        assert get_vid["camera_calibration"]["is_calibrated"] is True
        assert set(get_vid["wireframe"].keys()) == {"floor", "net", "antennas"}

        get_srv = client.get(f"/api/serve-sessions/{srv_id}").json()
        assert get_srv["session"]["court_calibration"]["method"] == "camera_3d"
        assert get_srv["session"]["court_calibration"]["is_calibrated"] is True
        assert get_srv["camera_calibration"]["is_calibrated"] is True
        assert set(get_srv["wireframe"].keys()) == {"floor", "net", "antennas"}

        # Linking a new or updated serve session to an already calibrated video syncs immediately
        new_srv = client.post(
            "/api/serve-sessions",
            json={"name": "Late Link", "video_session_id": vid_id},
            headers=hdr,
        )
        assert new_srv.status_code == 200
        assert new_srv.json()["session"]["court_calibration"]["method"] == "camera_3d"
        assert new_srv.json()["camera_calibration"]["is_calibrated"] is True

        unlinked_id = client.post("/api/serve-sessions", json={"name": "Unlinked"}, headers=hdr).json()["session"]["serve_session_id"]
        relinked = client.post(
            f"/api/serve-sessions/{unlinked_id}/update",
            json={"video_session_id": vid_id},
            headers=hdr,
        )
        assert relinked.status_code == 200
        assert relinked.json()["session"]["court_calibration"]["method"] == "camera_3d"
        assert relinked.json()["camera_calibration"]["is_calibrated"] is True

        # Calibrated session unlocks rerun, plays/add, and serve auto-detect
        rerun_res = client.post(f"/api/sessions/{vid_id}/rerun", json={}, headers=hdr)
        assert rerun_res.status_code == 200
        assert rerun_res.json()["status"] == "queued"
        ready_vid = _wait_video_ready(client, vid_id)
        assert ready_vid["status"] == "ready"
        assert len(ready_vid["plays"]) >= 1

        add_res = client.post(f"/api/sessions/{vid_id}/plays/add", json={"center_time_s": 1.0}, headers=hdr)
        assert add_res.status_code == 200

        ad_res = client.post(f"/api/serve-sessions/{srv_id}/auto-detect", json={"server_name": "#7"}, headers=hdr)
        assert ad_res.status_code == 200
        deadline = time.monotonic() + 30.0
        st = ad_res.json()["session"]["status"]
        while st == "scanning" and time.monotonic() < deadline:
            time.sleep(0.2)
            st = client.get(f"/api/serve-sessions/{srv_id}").json()["session"]["status"]
        assert st == "ready"


def test_camera_calibration_preview_returns_422_on_degenerate_points(tmp_path: Path) -> None:
    client, cfg = _make_client(tmp_path)
    vid = cfg.allowed_local_dirs[0] / "degen_cal.mp4"
    make_synthetic_baseline_video(vid, duration_s=1.5, fps=15)
    landmarks = _synthetic_camera_landmarks_payload()
    by_key = {lm["key"]: dict(lm) for lm in landmarks}

    twisted = []
    for lm in landmarks:
        if lm["key"] == "attack_left":
            twisted.append({"key": "attack_left", "x": by_key["attack_right"]["x"], "y": by_key["attack_right"]["y"]})
        elif lm["key"] == "attack_right":
            twisted.append({"key": "attack_right", "x": by_key["attack_left"]["x"], "y": by_key["attack_left"]["y"]})
        else:
            twisted.append(lm)

    inverted_net = [
        {"key": "net_left_top", "x": lm["x"], "y": by_key["center_left"]["y"] + 80.0}
        if lm["key"] == "net_left_top"
        else lm
        for lm in landmarks
    ]

    with client:
        hdr = {"X-CSRF-Token": client.get("/api/csrf").json()["csrf_token"]}
        vid_id = _load_local(client, hdr, vid, skip=True)["session_id"]

        r_twisted = client.post(
            f"/api/sessions/{vid_id}/camera-calibration/preview",
            json={"landmarks": twisted, "net_height_m": 2.43},
            headers=hdr,
        )
        assert r_twisted.status_code == 422

        r_inverted = client.post(
            f"/api/sessions/{vid_id}/camera-calibration/preview",
            json={"landmarks": inverted_net, "net_height_m": 2.43},
            headers=hdr,
        )
        assert r_inverted.status_code == 422

        r_save_bad = client.post(
            f"/api/sessions/{vid_id}/camera-calibration",
            json={"landmarks": twisted, "net_height_m": 2.43},
            headers=hdr,
        )
        assert r_save_bad.status_code == 422
        assert client.get(f"/api/sessions/{vid_id}").json()["camera_calibration"] is None

        assert (
            client.post(
                "/api/sessions/..%5Cevil/camera-calibration/preview",
                json={"landmarks": landmarks, "net_height_m": 2.43},
                headers=hdr,
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/sessions/missing_sess/camera-calibration",
                json={"landmarks": landmarks, "net_height_m": 2.43},
                headers=hdr,
            ).status_code
            == 404
        )
