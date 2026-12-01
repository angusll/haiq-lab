"""Frontend structure, single-video invariant, and JS unit tests for the unified MediaPlayer."""

from __future__ import annotations

import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from vball_analyser.app import create_app
from vball_analyser.config import AppConfig, STATIC_DIR

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_client(tmp_path: Path) -> TestClient:
    cfg = AppConfig(
        data_dir=tmp_path / "data",
        allowed_local_dirs=(tmp_path,),
    )
    return TestClient(create_app(cfg))


def test_single_video_element_and_media_player_slots(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    with client:
        html = client.get("/").text
        assert html.count("<video") == 1, "App must contain exactly one <video> element"
        assert 'id="studioPlayerSlot"' in html
        assert 'id="servePlayerSlot"' in html
        assert 'id="mediaPlayerRoot"' in html
        for range_id in ("rangeLayer", "markInBtn", "markOutBtn", "clearRangesBtn", "rangeChips", "rangeSummary"):
            assert f'id="{range_id}"' in html
        assert 'id="analyseWholeDialog"' in html
        dialog_html = html[html.index('id="analyseWholeDialog"'):]
        dialog_html = dialog_html[: dialog_html.index("</dialog>")]
        assert '<form method="dialog"' in dialog_html
        assert 'value="cancel"' in dialog_html and 'value="confirm"' in dialog_html
        assert "/static/media_player.js" in html

        # media_player.js and camera_calibration.js must load before app.js and serve_tab.js
        mp_idx = html.index("/static/media_player.js")
        cal_idx = html.index("/static/camera_calibration.js")
        app_idx = html.index("/static/app.js")
        serve_idx = html.index("/static/serve_tab.js")
        assert mp_idx < cal_idx < app_idx < serve_idx

        for cal_id in (
            "calibrateCameraBtn",
            "calibrateCameraLabel",
            "studioToggleCalOverlayBtn",
            "serveCalibrateCameraBtn",
            "serveCalibrateCameraLabel",
            "toggleCalOverlayBtn",
            "calibrationDock",
            "calLandmarkGuide",
            "calDockPhaseBadge",
            "calDockPrompt",
            "calDockQuality",
            "calDockPose",
            "calDockOptionalGroup",
            "calDockNetHeightSelect",
            "calUndoBtn",
            "calResetBtn",
            "calSaveBtn",
            "calCancelBtn",
        ):
            assert f'id="{cal_id}"' in html, f"Missing unified calibration DOM element: {cal_id}"

        # Legacy Serve Distribution duplicate video elements and replaced calibration buttons must be removed
        for legacy_id in (
            'id="serveVideo"',
            'id="serveVideoCanvas"',
            'id="servePlayPauseBtn"',
            'id="serveSeekSlider"',
            'id="serveVideoTime"',
            'id="calibrateNetBtn"',
            'id="calibrateNetCourtBtn"',
            'id="calibrateCourtBtn"',
            'id="serveCalHint"',
            'id="cancelServeCalBtn"',
        ):
            assert legacy_id not in html, f"Legacy element still present: {legacy_id}"

        res = client.get("/static/media_player.js")
        assert res.status_code == 200
        assert "VBallMediaPlayer" in res.text

        cal_res = client.get("/static/camera_calibration.js")
        assert cal_res.status_code == 200
        assert "VBallCameraCalibration" in cal_res.text


def test_js_syntax_and_media_player_node_unit_tests() -> None:
    for js_file in sorted(STATIC_DIR.glob("*.js")):
        check = subprocess.run(
            ["node", "--check", str(js_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert check.returncode == 0, f"node --check failed for {js_file.name}: {check.stderr}"

    unit = subprocess.run(
        ["node", "--test", str(PROJECT_ROOT / "tests" / "test_media_player.mjs")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert unit.returncode == 0, f"node --test failed:\n{unit.stdout}\n{unit.stderr}"

    cal_unit = subprocess.run(
        ["node", "--test", str(PROJECT_ROOT / "tests" / "test_camera_calibration_ui.mjs")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cal_unit.returncode == 0, f"camera calibration node --test failed:\n{cal_unit.stdout}\n{cal_unit.stderr}"


def test_serve_tab_uses_shared_media_player_only() -> None:
    serve_js = (STATIC_DIR / "serve_tab.js").read_text(encoding="utf-8")
    for legacy_token in (
        '"serveVideo"',
        '"serveVideoCanvas"',
        '"servePlayPauseBtn"',
        '"serveSeekSlider"',
        '"serveVideoTime"',
        "getServeVideoRect",
    ):
        assert legacy_token not in serve_js, f"Legacy Serve player reference still present: {legacy_token}"
    assert "mediaPlayer" in serve_js
    assert "servePlayerSlot" in serve_js


def test_studio_and_serve_send_ranges_behind_whole_video_confirm() -> None:
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    serve_js = (STATIC_DIR / "serve_tab.js").read_text(encoding="utf-8")
    assert "mediaPlayer.getRanges()" in app_js
    assert "mediaPlayer.confirmWholeVideo()" in app_js
    assert "getRanges()" in serve_js
    assert "confirmWholeVideo()" in serve_js
    assert "ranges" in serve_js[serve_js.index("/auto-detect") :][:400]


def test_serve_vulnerability_ui_dom_and_node_unit_tests(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    with client:
        html = client.get("/").text
    for dom_id in (
        "serveSessionModeGroup",
        "selectedSlotLabel",
        "passerRosterSection",
        "passerRosterChips",
        "addPasserForm",
        "newPasserInput",
        "receiveTeamSplits",
        "receiveGroupTitle",
    ):
        assert f'id="{dom_id}"' in html, f"Missing Serve-Receive DOM element: {dom_id}"
    assert 'data-serve-session-mode="drill"' in html
    assert 'data-serve-session-mode="match"' in html

    unit = subprocess.run(
        ["node", "--test", str(PROJECT_ROOT / "tests" / "test_serve_vulnerability_ui.mjs")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert unit.returncode == 0, f"node --test failed:\n{unit.stdout}\n{unit.stderr}"


def test_studio_analytics_ui_dom_and_node_unit_tests(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    with client:
        html = client.get("/").text
    for dom_id in (
        "studioModeGroup",
        "swapPlaySideBtn",
        "playTeamFilterGroup",
        "studioSidebarViewGroup",
        "sessionSummaryContainer",
        "loadSessionModeSelect",
    ):
        assert f'id="{dom_id}"' in html, f"Missing Studio analytics DOM element: {dom_id}"
    for attr in (
        'data-session-mode="drill"',
        'data-session-mode="match"',
        'data-team-filter="all"',
        'data-team-filter="ours"',
        'data-team-filter="opponent"',
        'data-sidebar-view="play"',
        'data-sidebar-view="session"',
    ):
        assert attr in html, f"Missing Studio analytics control: {attr}"

    unit = subprocess.run(
        ["node", "--test", str(PROJECT_ROOT / "tests" / "test_studio_analytics_ui.mjs")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert unit.returncode == 0, f"node --test failed:\n{unit.stdout}\n{unit.stderr}"
