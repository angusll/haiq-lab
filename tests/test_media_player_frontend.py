"""Frontend DOM structure, JS syntax, and Node unit test runners."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from haiq_lab.app import create_app
from haiq_lab.config import AppConfig, STATIC_DIR
from haiq_lab.detector import SyntheticColorPredictor

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_client(tmp_path: Path) -> TestClient:
    cfg = AppConfig(
        data_dir=tmp_path / "data",
        allowed_local_dirs=(tmp_path,),
    )
    return TestClient(create_app(cfg, predictor=SyntheticColorPredictor()))


def test_frontend_dom_and_static_assets(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    with client:
        html = client.get("/").text
        assert html.count("<video") == 1, "App must contain exactly one <video> element"

        # Core layout, tabs, media player slots, range selector, unified calibration, serve & studio analytics controls
        for dom_id in (
            "studioPlayerSlot",
            "servePlayerSlot",
            "mediaPlayerRoot",
            "rangeLayer",
            "markInBtn",
            "markOutBtn",
            "clearRangesBtn",
            "rangeChips",
            "rangeSummary",
            "analyseWholeDialog",
            "serveTab",
            "serveCourtCanvas",
            "selectedServeResult",
            "toggleCalOverlayBtn",
            "deleteServeSessionBtn",
            "clearServesBtn",
            "serveSessionModeGroup",
            "selectedSlotLabel",
            "passerRosterSection",
            "passerRosterChips",
            "addPasserForm",
            "newPasserInput",
            "receiveTeamSplits",
            "receiveGroupTitle",
            "studioModeGroup",
            "swapPlaySideBtn",
            "playTeamFilterGroup",
            "studioSidebarViewGroup",
            "sessionSummaryContainer",
            "loadSessionModeSelect",
            "calibrateCameraBtn",
            "calibrateCameraLabel",
            "studioToggleCalOverlayBtn",
            "serveCalibrateCameraBtn",
            "serveCalibrateCameraLabel",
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
            assert f'id="{dom_id}"' in html, f"Missing DOM element: {dom_id}"

        for attr in (
            'data-tab="studio"',
            'data-tab="serve"',
            'class="topbar-left"',
            'data-serve-session-mode="drill"',
            'data-serve-session-mode="match"',
            'data-session-mode="drill"',
            'data-session-mode="match"',
            'data-team-filter="all"',
            'data-team-filter="ours"',
            'data-team-filter="opponent"',
            'data-sidebar-view="play"',
            'data-sidebar-view="session"',
        ):
            assert attr in html, f"Missing HTML attribute/control: {attr}"

        dialog_html = html[html.index('id="analyseWholeDialog"'):]
        dialog_html = dialog_html[: dialog_html.index("</dialog>")]
        assert '<form method="dialog"' in dialog_html
        assert 'value="cancel"' in dialog_html and 'value="confirm"' in dialog_html

        # media_player.js and camera_calibration.js must load before app.js and serve_tab.js
        mp_idx = html.index("/static/media_player.js")
        cal_idx = html.index("/static/camera_calibration.js")
        app_idx = html.index("/static/app.js")
        serve_idx = html.index("/static/serve_tab.js")
        assert mp_idx < cal_idx < app_idx < serve_idx

        res_mp = client.get("/static/media_player.js")
        assert res_mp.status_code == 200
        assert "HaiQMediaPlayer" in res_mp.text

        cal_res = client.get("/static/camera_calibration.js")
        assert cal_res.status_code == 200
        assert "HaiQCameraCalibration" in cal_res.text

        assert client.get("/static/serve_tab.js").status_code == 200


def test_js_syntax() -> None:
    for js_file in sorted(STATIC_DIR.glob("*.js")):
        check = subprocess.run(
            ["node", "--check", str(js_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert check.returncode == 0, f"node --check failed for {js_file.name}: {check.stderr}"


@pytest.mark.parametrize(
    "test_file",
    [
        "test_media_player.mjs",
        "test_camera_calibration_ui.mjs",
        "test_serve_vulnerability_ui.mjs",
        "test_studio_analytics_ui.mjs",
    ],
)
def test_frontend_node_unit_tests(test_file: str) -> None:
    unit = subprocess.run(
        ["node", "--test", str(PROJECT_ROOT / "tests" / test_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert unit.returncode == 0, f"node --test {test_file} failed:\n{unit.stdout}\n{unit.stderr}"
