"use strict";

const COCO_EDGES = [
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
];

const ALLOWED_VIDEO_EXTENSIONS = [".mp4", ".mov", ".mkv", ".avi"];

const state = {
  csrfToken: "",
  session: null,
  selectedPlayId: null,
  overlays: {
    setArc: true,
    pose: true,
    contact: true,
    blockers: true,
    netTape: true,
    hud: true,
    inlineStats: true,
  },
  wireframe: null,
  showCalOverlay: true,
  calibrationSourceTab: null,
  calHoverPt: null,
  reassigningHitter: false,
  hoverTrackId: null,
  uploading: false,
  pollTimer: null,
  activeTab: "studio",
  loadModalMode: "studio",
  teamFilter: "all",
  sidebarView: "play",
  summaryTab: "ours",
  oursSplit: "all",
};

const els = {
  openLoadBtn: document.getElementById("openLoadBtn"),
  emptyLoadBtn: document.getElementById("emptyLoadBtn"),
  closeLoadBtn: document.getElementById("closeLoadBtn"),
  loadDialog: document.getElementById("loadDialog"),
  uploadForm: document.getElementById("uploadForm"),
  uploadDropzone: document.getElementById("uploadDropzone"),
  selectedFileName: document.getElementById("selectedFileName"),
  uploadSubmitBtn: document.getElementById("uploadSubmitBtn"),
  videoFileInput: document.getElementById("videoFileInput"),
  localPathForm: document.getElementById("localPathForm"),
  localPathInput: document.getElementById("localPathInput"),
  localSubmitBtn: document.getElementById("localSubmitBtn"),
  loadError: document.getElementById("loadError"),
  sessionSelect: document.getElementById("sessionSelect"),
  statusBadge: document.getElementById("statusBadge"),
  statusText: document.getElementById("statusText"),
  analysisProgress: document.getElementById("analysisProgress"),
  calibrateCameraBtn: document.getElementById("calibrateCameraBtn"),
  calibrateCameraLabel: document.getElementById("calibrateCameraLabel"),
  netHeightSelect: document.getElementById("netHeightSelect"),
  calScaleBadge: document.getElementById("calScaleBadge"),
  studioToggleCalOverlayBtn: document.getElementById("studioToggleCalOverlayBtn"),
  calibrationDock: document.getElementById("calibrationDock"),
  calLandmarkGuide: document.getElementById("calLandmarkGuide"),
  calDockPhaseBadge: document.getElementById("calDockPhaseBadge"),
  calDockPrompt: document.getElementById("calDockPrompt"),
  calDockQuality: document.getElementById("calDockQuality"),
  calDockPose: document.getElementById("calDockPose"),
  calDockOptionalGroup: document.getElementById("calDockOptionalGroup"),
  calDockNetHeightSelect: document.getElementById("calDockNetHeightSelect"),
  calUndoBtn: document.getElementById("calUndoBtn"),
  calResetBtn: document.getElementById("calResetBtn"),
  calSaveBtn: document.getElementById("calSaveBtn"),
  calCancelBtn: document.getElementById("calCancelBtn"),
  reassignHitterBtn: document.getElementById("reassignHitterBtn"),
  rerunDetectionBtn: document.getElementById("rerunDetectionBtn"),
  rerunDetectionLabel: document.getElementById("rerunDetectionLabel"),
  modeHint: document.getElementById("modeHint"),
  cancelModeBtn: document.getElementById("cancelModeBtn"),
  shortcutLegend: document.getElementById("shortcutLegend"),
  studioPlayerSlot: document.getElementById("studioPlayerSlot"),
  mediaPlayerRoot: document.getElementById("mediaPlayerRoot"),
  videoStage: document.getElementById("videoStage"),
  stageDropOverlay: document.getElementById("stageDropOverlay"),
  keyframesStrip: document.getElementById("keyframesStrip"),
  playsList: document.getElementById("playsList"),
  playsCountBadge: document.getElementById("playsCountBadge"),
  addPlayBtn: document.getElementById("addPlayBtn"),
  metricsList: document.getElementById("metricsList"),
  metricsUnitBadge: document.getElementById("metricsUnitBadge"),
  freezeContactChk: document.getElementById("freezeContactChk"),
  exportMp4Btn: document.getElementById("exportMp4Btn"),
  exportStatus: document.getElementById("exportStatus"),
  studioModeGroup: document.getElementById("studioModeGroup"),
  loadSessionModeSelect: document.getElementById("loadSessionModeSelect"),
  swapPlaySideBtn: document.getElementById("swapPlaySideBtn"),
  playTeamFilterGroup: document.getElementById("playTeamFilterGroup"),
  studioSidebarViewGroup: document.getElementById("studioSidebarViewGroup"),
  sessionSummaryContainer: document.getElementById("sessionSummaryContainer"),
};

const mediaPlayer = new window.VBallMediaPlayer.MediaPlayer(els.mediaPlayerRoot);

function camCalApi() {
  return typeof window !== "undefined" ? window.VBallCameraCalibration || null : null;
}

function formatApiErrorDetail(detail, fallback = "Request failed") {
  if (typeof detail === "string" && detail.trim()) return detail;
  if (Array.isArray(detail) && detail.length > 0) {
    const msgs = detail
      .map((item) => {
        if (typeof item === "string") return item.trim();
        if (item && typeof item === "object") {
          const msg = typeof item.msg === "string" ? item.msg.trim() : "";
          const loc = Array.isArray(item.loc)
            ? item.loc.filter((seg) => seg !== "body").join(".")
            : "";
          if (msg && loc) return `${loc}: ${msg}`;
          if (msg) return msg;
          if (typeof item.message === "string" && item.message.trim()) return item.message.trim();
        }
        return "";
      })
      .filter(Boolean);
    if (msgs.length > 0) return msgs.join("; ");
  }
  if (detail && typeof detail === "object") {
    if (typeof detail.msg === "string" && detail.msg.trim()) return detail.msg.trim();
    if (typeof detail.message === "string" && detail.message.trim()) return detail.message.trim();
  }
  return fallback;
}

async function fetchCsrf() {
  const res = await fetch("/api/csrf", { credentials: "same-origin" });
  if (!res.ok) throw new Error("Failed to fetch CSRF token");
  const data = await res.json();
  state.csrfToken = data.csrf_token;
}

async function apiPostJson(url, payload) {
  if (!state.csrfToken) await fetchCsrf();
  const res = await fetch(url, {
    method: "POST",
    credentials: "same-origin",
    headers: {
      "Content-Type": "application/json",
      "X-CSRF-Token": state.csrfToken,
    },
    body: JSON.stringify(payload),
  });
  if (res.status === 403) {
    await fetchCsrf();
    const retry = await fetch(url, {
      method: "POST",
      credentials: "same-origin",
      headers: {
        "Content-Type": "application/json",
        "X-CSRF-Token": state.csrfToken,
      },
      body: JSON.stringify(payload),
    });
    if (!retry.ok) {
      const err = await retry.json().catch(() => ({}));
      throw new Error(formatApiErrorDetail(err.detail, "Request failed"));
    }
    return retry.json();
  }
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(formatApiErrorDetail(err.detail, "Request failed"));
  }
  return res.json();
}

function isTeamFilterAvailable() {
  const sess = state.session;
  return Boolean(sess) && (sess.session_mode === "match" || sess.plays.some((p) => p.team_side === "opponent"));
}

function getVisiblePlays() {
  if (!state.session) return [];
  const plays = state.session.plays;
  if (state.teamFilter === "all" || !isTeamFilterAvailable()) return plays;
  return plays.filter((p) => (p.team_side || "ours") === state.teamFilter);
}

function getActivePlay() {
  const plays = getVisiblePlays();
  if (!plays.length) return null;
  return plays.find((p) => p.play_id === state.selectedPlayId) || plays[0];
}

function isOpponentPlay(play) {
  return Boolean(play) && play.team_side === "opponent";
}

function offenseCourtSide(play) {
  return isOpponentPlay(play) ? "blocking" : "attacking";
}

function formatTime(seconds) {
  const safe = Math.max(0, Number(seconds) || 0);
  const mins = Math.floor(safe / 60);
  const secs = (safe % 60).toFixed(1).padStart(4, "0");
  return `${mins}:${secs}`;
}

function getVideoDisplayRect() {
  return mediaPlayer.getVideoDisplayRect();
}

function toCanvasPt(pt) {
  return mediaPlayer.toCanvasPt(pt);
}

function tapeYAt(cal, x) {
  const dx = cal.right_point.x - cal.left_point.x;
  if (Math.abs(dx) < 1e-6) return cal.left_point.y;
  const t = (x - cal.left_point.x) / dx;
  return cal.left_point.y + t * (cal.right_point.y - cal.left_point.y);
}

function currentFrameIdx() {
  return mediaPlayer.getCurrentFrame();
}

function isCameraCalibrated(sess = state.session) {
  return Boolean(sess && sess.camera_calibration && sess.camera_calibration.is_calibrated);
}

function getEffectiveNetHeightM(sess = state.session) {
  if (!sess) return 2.43;
  if (sess.camera_calibration && Number.isFinite(Number(sess.camera_calibration.net_height_m))) {
    return Number(sess.camera_calibration.net_height_m);
  }
  if (sess.calibration && Number.isFinite(Number(sess.calibration.net_height_m))) {
    return Number(sess.calibration.net_height_m);
  }
  return 2.43;
}

function syncNetHeightSelects(netHeightM) {
  const numeric = Number(netHeightM);
  const val = Number.isFinite(numeric) && Math.abs(numeric - 2.24) < 0.01 ? "2.24" : "2.43";
  if (els.netHeightSelect) els.netHeightSelect.value = val;
  if (els.calDockNetHeightSelect) els.calDockNetHeightSelect.value = val;
}

const optionalPillByKey = new Map();

function ensureOptionalLandmarkPills(ctrl) {
  const calApi = camCalApi();
  if (!els.calDockOptionalGroup || !calApi || !Array.isArray(calApi.OPTIONAL_LANDMARKS)) return;
  if (optionalPillByKey.size > 0) return;

  for (const def of calApi.OPTIONAL_LANDMARKS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "pill cal-optional-pill";
    btn.dataset.optionalKey = def.key;
    btn.title = "Add optional landmark (right-click placed handle on video to remove)";
    btn.addEventListener("click", () => {
      if (ctrl) ctrl.toggleOptionalLandmark(def.key);
    });
    els.calDockOptionalGroup.appendChild(btn);
    optionalPillByKey.set(def.key, btn);
  }
}

function renderCalibrationDock(calState, ctrl) {
  if (!els.calibrationDock) return;
  const isActive = Boolean(ctrl && ctrl.isActive());
  els.calibrationDock.classList.toggle("hidden", !isActive);
  if (!isActive || !calState) {
    syncControlsDisabledState();
    return;
  }

  const calApi = camCalApi();
  const info = ctrl.getStepInfo();
  ensureOptionalLandmarkPills(ctrl);

  if (els.calDockPhaseBadge) {
    els.calDockPhaseBadge.className = "cal-phase-badge";
    if (calState.error) {
      els.calDockPhaseBadge.classList.add("is-error");
      els.calDockPhaseBadge.textContent = "Check Points";
    } else if (info.phase === "place") {
      els.calDockPhaseBadge.textContent = `Place ${Math.min(info.totalRequired, info.stepIndex + 1)}/${info.totalRequired}`;
    } else {
      els.calDockPhaseBadge.classList.add("is-adjust");
      els.calDockPhaseBadge.textContent = "Adjust";
    }
  }

  if (els.calDockPrompt) {
    els.calDockPrompt.textContent = info.prompt;
  }

  if (els.calDockQuality) {
    els.calDockQuality.className = "cal-quality-pill";
    if (calState.error) {
      els.calDockQuality.classList.add("quality-check");
      els.calDockQuality.textContent = calState.error;
    } else if (calState.previewCal && calState.previewCal.is_calibrated) {
      const q =
        calState.quality ||
        (calApi && calApi.calibrationQuality
          ? calApi.calibrationQuality(calState.previewCal.reprojection_error_px)
          : "good");
      const qLabel = q === "good" ? "Good" : q === "fair" ? "Fair" : "Check points";
      const errPx = Number(calState.previewCal.reprojection_error_px);
      const errText = Number.isFinite(errPx) ? `${errPx.toFixed(1)}px` : "—";
      els.calDockQuality.classList.add(`quality-${q}`);
      els.calDockQuality.textContent = calState.previewDirty
        ? `${qLabel} · ${errText} (updating…)`
        : `${qLabel} · ${errText}`;
    } else {
      els.calDockQuality.classList.add("hidden");
      els.calDockQuality.textContent = "";
    }
  }

  if (els.calDockPose) {
    if (calState.previewCal && calState.previewCal.is_calibrated && !calState.error) {
      els.calDockPose.textContent =
        calApi && calApi.formatCameraPose ? calApi.formatCameraPose(calState.previewCal) : "";
      els.calDockPose.classList.toggle("hidden", !els.calDockPose.textContent);
    } else {
      els.calDockPose.classList.add("hidden");
      els.calDockPose.textContent = "";
    }
  }

  if (els.calLandmarkGuide && typeof els.calLandmarkGuide.querySelectorAll === "function") {
    const activeKey = info.currentLandmarkDef ? info.currentLandmarkDef.key : null;
    for (const dot of els.calLandmarkGuide.querySelectorAll("[data-landmark-key]")) {
      const key = dot.getAttribute("data-landmark-key");
      dot.classList.toggle("is-placed", Boolean(key && calState.landmarks.has(key)));
      dot.classList.toggle("is-active", Boolean(key && key === activeKey));
    }
  }

  if (els.calDockOptionalGroup && calApi && Array.isArray(calApi.OPTIONAL_LANDMARKS)) {
    els.calDockOptionalGroup.classList.toggle("hidden", info.phase !== "adjust");
    for (const def of calApi.OPTIONAL_LANDMARKS) {
      const btn = optionalPillByKey.get(def.key);
      if (!btn) continue;
      const placed = calState.landmarks.has(def.key);
      const waiting = calState.activeOptionalKey === def.key;
      btn.textContent = placed ? `✓ ${def.shortLabel} ×` : waiting ? `Click ${def.shortLabel}…` : `+ ${def.shortLabel}`;
      btn.classList.toggle("active", placed);
      btn.classList.toggle("is-waiting", waiting);
      btn.setAttribute("aria-pressed", String(placed || waiting));
      btn.disabled = Boolean(calState.saving);
    }
  }

  syncNetHeightSelects(calState.netHeightM);

  if (els.calUndoBtn) els.calUndoBtn.disabled = !info.canUndo || Boolean(calState.saving);
  if (els.calResetBtn) els.calResetBtn.disabled = !info.canReset || Boolean(calState.saving);
  if (els.calSaveBtn) {
    els.calSaveBtn.disabled = !info.canSave;
    els.calSaveBtn.textContent = calState.saving ? "Saving..." : "Save Calibration";
  }
  if (els.calCancelBtn) els.calCancelBtn.disabled = Boolean(calState.saving);
  syncControlsDisabledState();
}

let calibrationController = null;
let pendingWireframeFetchId = null;

async function ensureSessionWireframe(sessionId) {
  if (!sessionId || pendingWireframeFetchId === sessionId) return;
  pendingWireframeFetchId = sessionId;
  try {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, { credentials: "same-origin" });
    if (!res.ok) return;
    const fresh = await res.json();
    if (state.session && state.session.session_id === sessionId && fresh.wireframe) {
      state.wireframe = fresh.wireframe;
      renderOverlay();
    }
  } catch {
    // Ignore transient fetch failure; user can still open calibration which fetches /preview
  } finally {
    if (pendingWireframeFetchId === sessionId) pendingWireframeFetchId = null;
  }
}

function notifyServeCalibrationUpdated(result) {
  if (window.VBallServeTab && typeof window.VBallServeTab.onCameraCalibrationUpdated === "function") {
    window.VBallServeTab.onCameraCalibrationUpdated(result);
  }
  if (typeof CustomEvent === "function" && typeof window.dispatchEvent === "function") {
    window.dispatchEvent(new CustomEvent("vball:camera-calibration-saved", { detail: result }));
  }
}

function handleCalibrationSaved(result) {
  state.calibrationSourceTab = null;
  if (result && result.session) {
    if (!state.session || state.session.session_id === result.session.session_id) {
      state.wireframe = result.wireframe || null;
      applySession(result.session, false);
    }
    refreshSessionsDropdown();
  }
  notifyServeCalibrationUpdated(result);
  syncControlsDisabledState();
}

function handleCalibrationCancelled() {
  state.calibrationSourceTab = null;
  if (state.session) {
    syncNetHeightSelects(getEffectiveNetHeightM(state.session));
  }
  syncControlsDisabledState();
  if (window.VBallServeTab && typeof window.VBallServeTab.onCalibrationCancelled === "function") {
    window.VBallServeTab.onCalibrationCancelled();
  }
}

function initCalibrationController() {
  const calApi = camCalApi();
  if (!calApi || typeof calApi.mountCameraCalibrationController !== "function") return null;
  return calApi.mountCameraCalibrationController({
    mediaPlayer,
    canvas: mediaPlayer.canvas,
    video: mediaPlayer.video,
    document,
    postJson: apiPostJson,
    autoOpen: false,
    onStateChange: (calState, ctrl) => renderCalibrationDock(calState, ctrl),
    onSave: (result) => handleCalibrationSaved(result),
    onCancel: () => handleCalibrationCancelled(),
  });
}

calibrationController = initCalibrationController();

function openCameraCalibration(openOpts = {}) {
  if (!calibrationController) return;
  const targetSessionId = openOpts.sessionId || (state.session && state.session.session_id);
  if (!targetSessionId) return;
  if (state.reassigningHitter) {
    setInteractiveMode(false);
  }
  state.calibrationSourceTab = openOpts.sourceTab || state.activeTab || "studio";
  const sameSession = Boolean(state.session && state.session.session_id === targetSessionId);
  const existingCal =
    openOpts.existingCalibration !== undefined
      ? openOpts.existingCalibration
      : (sameSession ? state.session.camera_calibration : null);
  const existingWf =
    openOpts.existingWireframe !== undefined
      ? openOpts.existingWireframe
      : (sameSession ? state.wireframe : null);
  const netHeightM = Number.isFinite(Number(openOpts.netHeightM))
    ? Number(openOpts.netHeightM)
    : (parseFloat(els.netHeightSelect && els.netHeightSelect.value) || 2.43);

  calibrationController.open({
    sessionId: targetSessionId,
    existingCalibration: existingCal || null,
    existingWireframe: existingWf || null,
    netHeightM,
    fetchPreviewOnOpen: true,
  });
  syncControlsDisabledState();
}

function cancelCameraCalibration() {
  if (calibrationController && calibrationController.isActive()) {
    calibrationController.cancel();
  }
}

function syncControlsDisabledState() {
  const hasSession = Boolean(state.session);
  const isCamCal = isCameraCalibrated(state.session);
  const hasPlay = Boolean(getActivePlay());
  const isBusy = hasSession && state.session.status !== "ready" && state.session.status !== "error";
  const isCalActive = Boolean(calibrationController && calibrationController.isActive());

  if (els.calibrateCameraBtn) {
    els.calibrateCameraBtn.disabled = !hasSession;
    els.calibrateCameraBtn.classList.toggle("active-mode", isCalActive && state.activeTab === "studio");
    const highlightCta = hasSession && !isCamCal && !isCalActive;
    els.calibrateCameraBtn.classList.toggle("btn-primary", highlightCta);
    els.calibrateCameraBtn.classList.toggle("cta-calibrate", highlightCta);
    els.calibrateCameraBtn.classList.toggle("btn-secondary", !highlightCta);
    if (els.calibrateCameraLabel) {
      els.calibrateCameraLabel.textContent = isCamCal ? "Adjust Calibration" : "Calibrate Camera";
    }
  }
  if (els.studioToggleCalOverlayBtn) {
    els.studioToggleCalOverlayBtn.classList.toggle("hidden", !isCamCal);
    els.studioToggleCalOverlayBtn.classList.toggle("active", state.showCalOverlay);
    els.studioToggleCalOverlayBtn.setAttribute("aria-pressed", String(state.showCalOverlay));
  }
  els.netHeightSelect.disabled = !hasSession;
  els.reassignHitterBtn.disabled = !hasPlay || isCalActive;
  els.swapPlaySideBtn.disabled = !hasPlay || isCalActive;
  for (const btn of els.studioModeGroup.querySelectorAll("[data-session-mode]")) btn.disabled = !hasSession;
  els.rerunDetectionBtn.disabled = !hasSession || !isCamCal || isBusy;
  els.rerunDetectionBtn.title = hasSession && !isCamCal
    ? "Calibrate camera first"
    : "Run ball and pose detection on the marked ranges, or the whole video if none are marked";
  if (els.rerunDetectionLabel) {
    if (hasSession && !isCamCal) {
      els.rerunDetectionLabel.textContent = "Calibrate camera first";
    } else {
      const ranges = typeof mediaPlayer.getRanges === "function" ? mediaPlayer.getRanges() : [];
      els.rerunDetectionLabel.textContent = ranges.length
        ? `Analyse ${ranges.length} range${ranges.length === 1 ? "" : "s"}`
        : "Analyse whole video";
    }
  }
  els.addPlayBtn.disabled = !hasSession || !isCamCal || isBusy;
  els.addPlayBtn.title = hasSession && !isCamCal
    ? "Calibrate camera first"
    : "Analyse a play window centered at the current video time";
  els.exportMp4Btn.disabled = !hasPlay;
}

function updateCalScaleBadge() {
  els.calScaleBadge.classList.remove("is-calibrated", "quality-good", "quality-fair", "quality-check");
  if (!state.session) {
    els.calScaleBadge.textContent = "Unloaded";
    els.calScaleBadge.title = "Load a video to calibrate the camera.";
    els.metricsUnitBadge.textContent = "2D Camera Plane";
    return;
  }
  const calApi = camCalApi();
  if (isCameraCalibrated(state.session)) {
    const camCal = state.session.camera_calibration;
    const text = calApi && calApi.formatCalibrationBadge ? calApi.formatCalibrationBadge(camCal) : "Calibrated";
    const quality = calApi && calApi.calibrationQuality ? calApi.calibrationQuality(camCal.reprojection_error_px) : "good";
    els.calScaleBadge.classList.add("is-calibrated", `quality-${quality}`);
    els.calScaleBadge.textContent = text;
    const pose = calApi && calApi.formatCameraPose ? calApi.formatCameraPose(camCal) : "";
    els.calScaleBadge.title = pose || "3D camera calibration active.";
    els.metricsUnitBadge.textContent = `3D Cal · ${(camCal.net_height_m || 2.43).toFixed(2)}m`;
  } else {
    els.calScaleBadge.textContent = calApi && calApi.formatCalibrationBadge
      ? calApi.formatCalibrationBadge(null)
      : "Uncalibrated";
    els.calScaleBadge.title = "Calibrate the camera (2 net antennas + 4 near-3m corners) before running analysis.";
    const cal = state.session.calibration;
    els.metricsUnitBadge.textContent = cal && cal.is_manual
      ? `Legacy Net ${(cal.net_height_m || 2.43).toFixed(2)}m`
      : "Uncalibrated";
  }
}

function formatHeightCm(aboveTapeCm, netHeightM) {
  const netCm = (Number(netHeightM) || 2.43) * 100.0;
  const totalCm = netCm + aboveTapeCm;
  const relSign = aboveTapeCm >= 0 ? "+" : "";
  return `${Math.round(totalCm)} cm (${relSign}${Math.round(aboveTapeCm)} cm)`;
}

function getPlayMechanicsRows(play) {
  if (!play) return [];
  const hm = play.hitter_metrics;
  const traj = play.set_trajectory;
  const blk = play.block_summary;
  const netHeightM = getEffectiveNetHeightM(state.session);
  const setPeakVal = traj
    ? (traj.peak_height_cm !== null
        ? formatHeightCm(traj.peak_height_cm, netHeightM)
        : `${traj.peak_height_px >= 0 ? "+" : ""}${traj.peak_height_px.toFixed(0)} px`)
    : "N/A";
  const contactHtVal = hm && hm.contact_height_px !== null
    ? (hm.contact_height_cm !== null
        ? formatHeightCm(hm.contact_height_cm, netHeightM)
        : `${hm.contact_height_px >= 0 ? "+" : ""}${hm.contact_height_px.toFixed(0)} px`)
    : "N/A";
  const isOpp = isOpponentPlay(play);
  // Blocker geometry first so legacy plays (block_state defaulted) still read correctly
  const blockVal = blk.seam_open
    ? (blk.seam_gap_cm !== null ? `Open (${blk.seam_gap_cm.toFixed(0)} cm)` : "Open")
    : (blk.blockers.length >= 2 ? "Closed" : (blk.blockers.length === 1 ? "Single Block"
      : (blk.block_state === "zero_block" ? "No Block" : "Unopposed")));
  const sideVal = isOpp
    ? "Opponent"
    : (play.system_state === "in_system" ? "Ours · In-System"
      : (play.system_state === "out_of_system" ? "Ours · Out-of-System" : "Ours"));
  const farNote = isOpp ? "Far-court est." : null;

  return [
    {
      label: "Attack Zone",
      value: play.attack_zone,
      desc: "Net section where the hit occurs (Zone 4 Left, Zone 3 Middle, Zone 2 Right).",
      color: "#38bdf8",
      accentClass: "accent-cyan",
    },
    {
      label: "System / Side",
      value: sideVal,
      desc: "Whose set this is (near court = ours) and, for our sets, whether the setter released in-system.",
      color: isOpp ? "#fbbf24" : "#38bdf8",
      accentClass: isOpp ? "accent-gold" : "accent-cyan",
    },
    {
      label: "Pin Distance",
      value: play.pin_distance_m !== null && play.pin_distance_m !== undefined
        ? `${play.pin_distance_m.toFixed(2)} m from antenna`
        : "N/A",
      desc: "Distance of the contact inside the nearest antenna on pin sets (Zone 4 / Zone 2).",
      color: "#38bdf8",
      accentClass: "accent-cyan",
    },
    {
      label: "Set Tempo",
      value: traj ? `${traj.tempo_s.toFixed(2)} s` : "N/A",
      desc: "Flight time from setter release to hitter ball contact.",
      color: "#38bdf8",
      accentClass: "accent-cyan",
    },
    {
      label: "Set Peak",
      value: setPeakVal,
      desc: "Highest point of the set arc measured vertically above the net top tape.",
      color: "#38bdf8",
      accentClass: "accent-cyan",
    },
    {
      label: "Contact Height",
      value: contactHtVal,
      desc: "Ball height above the net top tape at contact (set 2-click net endpoints for cm).",
      color: "#facc15",
      accentClass: "accent-gold",
      isApprox: Boolean(hm && hm.is_back_row_approximate),
    },
    {
      label: "Arm Extension (2D)",
      value: hm && hm.arm_extension_deg !== null ? `${hm.arm_extension_deg.toFixed(0)}°` : "N/A",
      desc: "Shoulder-elbow-wrist angle at contact in the camera plane (closer to 180° = fuller reach).",
      color: "#4ade80",
      accentClass: "accent-green",
      note: farNote,
    },
    {
      label: "Torso Tilt (2D)",
      value: hm && hm.torso_tilt_deg !== null ? `${hm.torso_tilt_deg.toFixed(0)}°` : "N/A",
      desc: "Upper-body lean/arch from vertical at contact in the camera plane.",
      color: "#4ade80",
      accentClass: "accent-green",
      note: farNote,
    },
    {
      label: "Jump Timing",
      value: hm ? hm.jump_timing_label : "N/A",
      desc: "Whether ball contact happens at peak jump height or before/after the apex.",
      color: "#4ade80",
      accentClass: "accent-green",
    },
    {
      label: isOpp ? "Our Block" : "Block Seam",
      value: blockVal,
      desc: isOpp
        ? "Spacing between our blockers' hands above the net at the opponent's contact."
        : "Spacing between opposing blockers' hands above the net at contact.",
      color: "#fb7185",
      accentClass: "accent-rose",
    },
  ];
}

function strokeLineWithHalo(ctx, x1, y1, x2, y2, color, width, dash = []) {
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.setLineDash(dash);
  ctx.strokeStyle = "rgba(2, 6, 23, 0.72)";
  ctx.lineWidth = width + 2.6;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();

  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  ctx.restore();
}

function drawTopLeftMechanicsHud(ctx, play) {
  const rows = getPlayMechanicsRows(play);
  if (!rows.length) return;
  const r = getVideoDisplayRect();
  const vw = mediaPlayer.video.videoWidth || (state.session ? state.session.metadata.width : 1280);
  const padX = 12;
  const padY = 10;
  const lineH = 18;
  const headerH = 22;

  ctx.font = "600 11px system-ui, sans-serif";
  let maxLabelW = 0;
  let maxValW = 0;
  for (const row of rows) {
    maxLabelW = Math.max(maxLabelW, ctx.measureText(row.label).width);
    maxValW = Math.max(maxValW, ctx.measureText(row.value).width);
  }
  const maxAvailW = Math.max(180, mediaPlayer.canvas.clientWidth - 20);
  const boxW = Math.min(maxAvailW, Math.max(244, Math.ceil(maxLabelW + maxValW + padX * 2 + 30)));
  const boxH = padY * 2 + headerH + rows.length * lineH;

  // Dock HUD on the opposite side of the attack so it never covers the hitter/contact/blockers
  const contactX = play.hitter_metrics && play.hitter_metrics.contact_point
    ? play.hitter_metrics.contact_point.x
    : null;
  const attackOnLeft = contactX !== null
    ? contactX < vw * 0.5
    : /left|zone\s*4/i.test(play.attack_zone || "");
  const leftEdge = Math.max(10, Math.round(r.ox) + 12);
  const rightEdge = Math.min(mediaPlayer.canvas.clientWidth - boxW - 10, Math.round(r.ox + r.dw) - boxW - 12);
  const x = attackOnLeft ? Math.max(10, rightEdge) : leftEdge;
  const y = Math.max(10, Math.round(r.oy) + 12);

  ctx.save();
  ctx.fillStyle = "rgba(14, 16, 20, 0.88)";
  ctx.strokeStyle = "rgba(255, 255, 255, 0.16)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(x, y, boxW, boxH, 7);
  ctx.fill();
  ctx.stroke();

  ctx.font = "600 10.5px system-ui, sans-serif";
  ctx.fillStyle = "#f3f4f6";
  ctx.textAlign = "left";
  ctx.fillText(`PLAY #${play.index}${isOpponentPlay(play) ? " · OPPONENT" : ""}`, x + padX, y + padY + 10);

  ctx.font = "500 10px ui-monospace, monospace";
  ctx.fillStyle = "#848b98";
  ctx.textAlign = "right";
  ctx.fillText(play.attack_zone, x + boxW - padX, y + padY + 10);

  ctx.strokeStyle = "rgba(255, 255, 255, 0.1)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x + padX, y + padY + headerH - 4);
  ctx.lineTo(x + boxW - padX, y + padY + headerH - 4);
  ctx.stroke();

  rows.forEach((row, idx) => {
    const ry = y + padY + headerH + 12 + idx * lineH;
    ctx.fillStyle = row.color;
    ctx.beginPath();
    ctx.arc(x + padX + 3, ry - 3.5, 2.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.font = "500 11px system-ui, sans-serif";
    ctx.fillStyle = "#cbd5e1";
    ctx.textAlign = "left";
    ctx.fillText(row.label, x + padX + 10, ry);

    ctx.font = "700 11px ui-monospace, monospace";
    ctx.fillStyle = row.color;
    ctx.textAlign = "right";
    ctx.fillText(row.value, x + boxW - padX, ry);
  });
  ctx.restore();
}

function drawBadge(ctx, text, x, y, borderCol) {
  ctx.save();
  ctx.font = "600 11.5px system-ui, sans-serif";
  const padX = 8;
  const metrics = ctx.measureText(text);
  const w = metrics.width + padX * 2;
  const h = 22;
  const bx = Math.max(6, Math.min(mediaPlayer.canvas.clientWidth - w - 6, x));
  const by = Math.max(24, Math.min(mediaPlayer.canvas.clientHeight - 6, y));
  ctx.fillStyle = "rgba(14, 16, 20, 0.9)";
  ctx.strokeStyle = borderCol;
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  ctx.roundRect(bx, by - h, w, h, 5);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = "#f3f4f6";
  ctx.textAlign = "left";
  ctx.fillText(text, bx + padX, by - 7);
  ctx.restore();
}

function findNearestAttackingTrackId(play, pt, frameIdx) {
  if (!play || !pt) return null;
  let bestId = null;
  let bestDist = 140;
  for (const track of play.tracks) {
    if (track.court_side !== offenseCourtSide(play)) continue;
    const pf = track.frames.find((f) => Math.abs(f.frame_idx - frameIdx) <= 2);
    if (!pf) continue;
    const cx = (pf.bbox[0] + pf.bbox[2]) / 2;
    const cy = (pf.bbox[1] + pf.bbox[3]) / 2;
    const d = Math.hypot(cx - pt.x, cy - pt.y);
    if (d < bestDist) {
      bestDist = d;
      bestId = track.track_id;
    }
  }
  return bestId;
}

function syncActiveKeyframeHighlight(frameIdx) {
  const cards = els.keyframesStrip.querySelectorAll(".kf-card");
  for (const card of cards) {
    const targetFrame = Number(card.dataset.frameIdx);
    const isActive = Number.isFinite(targetFrame) && Math.abs(frameIdx - targetFrame) <= 2;
    card.classList.toggle("active", isActive);
    if (isActive) {
      card.setAttribute("aria-current", "step");
    } else {
      card.removeAttribute("aria-current");
    }
  }
}

function renderStudioTimeline(ctx, player, layout) {
  if (!state.session) return;
  if (player.hasVideo() && player.getSessionId() !== state.session.session_id) return;
  const { pad, usableW, trackY, trackH, duration } = layout;
  const activePlay = getActivePlay();

  // Play segments
  for (const play of state.session.plays) {
    const x0 = pad + Math.max(0, Math.min(1, play.start_time_s / duration)) * usableW;
    const x1 = pad + Math.max(0, Math.min(1, play.end_time_s / duration)) * usableW;
    const w = Math.max(4, x1 - x0);
    const isSel = activePlay && play.play_id === activePlay.play_id;
    const rgb = isOpponentPlay(play) ? "251, 191, 36" : "56, 189, 248";
    ctx.fillStyle = `rgba(${rgb}, ${isSel ? 0.42 : 0.18})`;
    ctx.beginPath();
    ctx.roundRect(x0, trackY - (isSel ? 2 : 0), w, trackH + (isSel ? 4 : 0), 3);
    ctx.fill();
  }

  // Keyframe ticks for active play
  if (activePlay) {
    const colorMap = {
      set_release: "#38bdf8",
      max_load: "#4ade80",
      contact: "#facc15",
    };
    for (const km of activePlay.keyframes) {
      const kx = pad + Math.max(0, Math.min(1, km.timestamp_s / duration)) * usableW;
      ctx.fillStyle = colorMap[km.name] || "#f8fafc";
      ctx.fillRect(kx - 1.25, trackY - 5, 2.5, trackH + 10);
    }
  }
}

function renderOverlay() {
  mediaPlayer.requestRender();
}

function renderStudioOverlay(ctx, player, frameIdx) {
  if (!state.session) return;
  if (player.hasVideo() && player.getSessionId() !== state.session.session_id) return;

  if (calibrationController && calibrationController.isActive()) {
    calibrationController.renderOverlay(ctx, { displayRect: getVideoDisplayRect() });
    return;
  }

  const cal = state.session.calibration;
  const calApi = camCalApi();
  const hasSavedWireframe = Boolean(
    state.showCalOverlay &&
    state.wireframe &&
    isCameraCalibrated(state.session) &&
    calApi &&
    typeof calApi.drawWireframeOverlay === "function"
  );

  if (hasSavedWireframe) {
    calApi.drawWireframeOverlay(ctx, state.wireframe, toCanvasPt);
  }

  // Net top tape reference (for legacy sessions or when 3D wireframe is toggled off)
  if (state.overlays.netTape && cal && !hasSavedWireframe) {
    const lp = toCanvasPt(cal.left_point);
    const rp = toCanvasPt(cal.right_point);
    const tapeCol = cal.is_manual ? "#38bdf8" : "rgba(248, 250, 252, 0.85)";
    strokeLineWithHalo(ctx, lp.x, lp.y, rp.x, rp.y, tapeCol, 2.4, cal.is_manual ? [] : [6, 4]);
    for (const p of [lp, rp]) {
      ctx.fillStyle = "#090d16";
      ctx.beginPath();
      ctx.arc(p.x, p.y, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#38bdf8";
      ctx.beginPath();
      ctx.arc(p.x, p.y, 4, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  const play = getActivePlay();
  if (!play) return;

  // 1. Setting Path Arc
  if (state.overlays.setArc && play.set_trajectory && play.set_trajectory.arc_points.length) {
    const traj = play.set_trajectory;
    const vis = traj.arc_points.filter((pt) => pt.frame_idx <= frameIdx);
    if (vis.length >= 2) {
      const canvasPts = vis.map((pt) => toCanvasPt(pt));
      const startPt = canvasPts[0];
      const endPt = canvasPts[canvasPts.length - 1];
      const grad = ctx.createLinearGradient(startPt.x, startPt.y, endPt.x, endPt.y);
      grad.addColorStop(0, "#38bdf8");
      grad.addColorStop(1, "#facc15");

      const traceSmoothArc = () => {
        ctx.beginPath();
        ctx.moveTo(canvasPts[0].x, canvasPts[0].y);
        if (canvasPts.length === 2) {
          ctx.lineTo(canvasPts[1].x, canvasPts[1].y);
          return;
        }
        for (let i = 1; i < canvasPts.length - 1; i++) {
          const midX = (canvasPts[i].x + canvasPts[i + 1].x) * 0.5;
          const midY = (canvasPts[i].y + canvasPts[i + 1].y) * 0.5;
          ctx.quadraticCurveTo(canvasPts[i].x, canvasPts[i].y, midX, midY);
        }
        ctx.lineTo(endPt.x, endPt.y);
      };

      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.strokeStyle = "rgba(2, 6, 23, 0.65)";
      ctx.lineWidth = 5.5;
      traceSmoothArc();
      ctx.stroke();

      ctx.strokeStyle = grad;
      ctx.lineWidth = 3.2;
      traceSmoothArc();
      ctx.stroke();
      ctx.restore();
    }
    vis.forEach((pt, idx) => {
      if (idx % 4 === 0 || idx === vis.length - 1) {
        const cp = toCanvasPt(pt);
        ctx.fillStyle = pt.is_interpolated ? "rgba(250, 204, 21, 0.55)" : "#facc15";
        ctx.beginPath();
        ctx.arc(cp.x, cp.y, 3.8, 0, Math.PI * 2);
        ctx.fill();
      }
    });
    if (state.overlays.inlineStats && frameIdx >= traj.peak_frame) {
      const pk = toCanvasPt(traj.peak_point);
      drawBadge(ctx, `Set Arc · ${traj.tempo_s.toFixed(2)}s`, pk.x - 45, pk.y - 12, "#38bdf8");
    }
  }

  // 2. Hitter Pose Skeleton (or all attacking candidates during Reassign mode)
  if (state.overlays.pose || state.reassigningHitter) {
    if (state.reassigningHitter && state.calHoverPt) {
      state.hoverTrackId = findNearestAttackingTrackId(play, state.calHoverPt, frameIdx);
    } else {
      state.hoverTrackId = null;
    }

    for (const track of play.tracks) {
      const isHitter = track.track_id === play.hitter_track_id;
      const isHovered = state.reassigningHitter && track.track_id === state.hoverTrackId;
      if (!isHitter && !state.reassigningHitter) continue;
      if (state.reassigningHitter && track.court_side !== offenseCourtSide(play)) continue;
      const pf = track.frames.find((f) => Math.abs(f.frame_idx - frameIdx) <= 2);
      if (!pf) continue;

      const dom = play.hitter_metrics ? play.hitter_metrics.dominant_hand : "right";
      const lineW = isHitter || isHovered ? 3 : 2;
      for (const [a, b] of COCO_EDGES) {
        const ka = pf.keypoints[a];
        const kb = pf.keypoints[b];
        if (!ka || !kb || ka[2] < 0.25 || kb[2] < 0.25) continue;
        const pa = toCanvasPt({ x: ka[0], y: ka[1] });
        const pb = toCanvasPt({ x: kb[0], y: kb[1] });
        const isHitArm = isHitter && (
          (dom === "right" && ((a === 6 && b === 8) || (a === 8 && b === 10))) ||
          (dom === "left" && ((a === 5 && b === 7) || (a === 7 && b === 9)))
        );
        const col = isHovered
          ? "#facc15"
          : (isHitArm ? "#facc15" : (isHitter ? "#4ade80" : "rgba(148, 163, 184, 0.72)"));
        strokeLineWithHalo(ctx, pa.x, pa.y, pb.x, pb.y, col, lineW);
      }

      if (isHitter || isHovered) {
        for (const kp of pf.keypoints) {
          if (!kp || kp[2] < 0.25) continue;
          const pk = toCanvasPt({ x: kp[0], y: kp[1] });
          ctx.fillStyle = isHovered ? "#facc15" : "#4ade80";
          ctx.beginPath();
          ctx.arc(pk.x, pk.y, 3.2, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      if (state.reassigningHitter) {
        const topLeft = toCanvasPt({ x: pf.bbox[0], y: pf.bbox[1] });
        const label = isHovered
          ? `Click to assign Track #${track.track_id}`
          : (isHitter ? `Active · Track #${track.track_id}` : `Track #${track.track_id}`);
        drawBadge(
          ctx,
          label,
          topLeft.x,
          topLeft.y - 4,
          isHovered ? "#facc15" : (isHitter ? "#4ade80" : "#94a3b8")
        );
      }
    }
  }

  // 3. Contact Point & Posture Callout
  const contactKm = play.keyframes.find((k) => k.name === "contact");
  if (state.overlays.contact && contactKm && Math.abs(frameIdx - contactKm.frame_idx) <= 3 && play.hitter_metrics) {
    const hm = play.hitter_metrics;
    if (hm.contact_point) {
      const cp = toCanvasPt(hm.contact_point);
      const tp = toCanvasPt({ x: hm.contact_point.x, y: tapeYAt(cal, hm.contact_point.x) });

      strokeLineWithHalo(ctx, cp.x, cp.y, tp.x, tp.y, "#facc15", 2.2);
      strokeLineWithHalo(ctx, cp.x - 6, cp.y, cp.x + 6, cp.y, "#facc15", 1.8);
      strokeLineWithHalo(ctx, tp.x - 6, tp.y, tp.x + 6, tp.y, "#facc15", 1.8);

      ctx.save();
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.arc(cp.x, cp.y, 13, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#facc15";
      ctx.beginPath();
      ctx.arc(cp.x, cp.y, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      if (state.overlays.inlineStats) {
        const netHeightM = getEffectiveNetHeightM(state.session);
        const htText = hm.contact_height_cm !== null
          ? formatHeightCm(hm.contact_height_cm, netHeightM)
          : `${hm.contact_height_px >= 0 ? "+" : ""}${hm.contact_height_px.toFixed(0)}px`;
        const dispRect = getVideoDisplayRect();
        const placeLeft = cp.x > dispRect.ox + dispRect.dw * 0.65;
        const badgeX = placeLeft ? Math.max(10, cp.x - 210) : cp.x + 16;
        drawBadge(ctx, `Contact ${htText}`, badgeX, cp.y - 4, "#facc15");
        if (hm.arm_extension_deg !== null) {
          drawBadge(ctx, `Arm ${hm.arm_extension_deg.toFixed(0)}° · ${hm.jump_timing_label}`, badgeX, cp.y + 22, "#4ade80");
        }
      }
    }
  }

  // 4. Opposing Blockers & Open Seam
  if (state.overlays.blockers && contactKm && Math.abs(frameIdx - contactKm.frame_idx) <= 4 && play.block_summary) {
    for (const blk of play.block_summary.blockers) {
      const tl = toCanvasPt({ x: blk.bbox[0], y: blk.bbox[1] });
      const br = toCanvasPt({ x: blk.bbox[2], y: blk.bbox[3] });
      ctx.save();
      ctx.fillStyle = "rgba(251, 113, 133, 0.1)";
      ctx.fillRect(tl.x, tl.y, br.x - tl.x, br.y - tl.y);
      ctx.strokeStyle = "#fb7185";
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 3]);
      ctx.strokeRect(tl.x, tl.y, br.x - tl.x, br.y - tl.y);
      ctx.restore();

      const reach = toCanvasPt(blk.top_reach_point);
      ctx.fillStyle = "#fb7185";
      ctx.beginPath();
      ctx.arc(reach.x, reach.y, 4.5, 0, Math.PI * 2);
      ctx.fill();
    }
    if (play.block_summary.seam_open && play.block_summary.seam_interval_x) {
      const [sx1, sx2] = play.block_summary.seam_interval_x;
      const sy = tapeYAt(cal, (sx1 + sx2) / 2) - 14;
      const p1 = toCanvasPt({ x: sx1, y: sy });
      const p2 = toCanvasPt({ x: sx2, y: sy });
      strokeLineWithHalo(ctx, p1.x, p1.y, p2.x, p2.y, "#fb7185", 3);
      if (state.overlays.inlineStats) {
        drawBadge(ctx, "Block Seam Open", p1.x, p1.y - 8, "#fb7185");
      }
    }
  }

  // 5. Play Mechanics HUD on top-left
  if (state.overlays.hud) {
    drawTopLeftMechanicsHud(ctx, play);
  }
}

function jumpToFrame(frameIdx) {
  if (!state.session) return;
  mediaPlayer.jumpToFrame(frameIdx);
}

function renderKeyframes(play) {
  els.keyframesStrip.replaceChildren();
  if (!play || !play.keyframes.length) {
    const empty = document.createElement("div");
    empty.className = "keyframe-placeholder";
    empty.textContent = "Select a play to jump to Set Release, Max Load, and Ball Contact.";
    els.keyframesStrip.appendChild(empty);
    return;
  }

  play.keyframes.forEach((km, index) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "kf-card";
    btn.dataset.frameIdx = String(km.frame_idx);
    btn.dataset.moment = km.name;
    btn.addEventListener("click", () => jumpToFrame(km.frame_idx));

    const thumbWrap = document.createElement("div");
    thumbWrap.className = "kf-thumb-wrap";

    const img = document.createElement("img");
    img.className = "kf-thumb";
    img.alt = km.label;
    if (km.thumbnail_rel_path && state.session) {
      img.src = `/api/sessions/${encodeURIComponent(state.session.session_id)}/thumbnails/${encodeURIComponent(km.thumbnail_rel_path)}`;
    } else {
      img.classList.add("hidden");
    }
    img.addEventListener("error", () => img.classList.add("hidden"));

    const stepBadge = document.createElement("span");
    stepBadge.className = "kf-step";
    stepBadge.textContent = String(index + 1);

    thumbWrap.appendChild(img);
    thumbWrap.appendChild(stepBadge);
    btn.appendChild(thumbWrap);

    const info = document.createElement("div");
    info.className = "kf-info";
    const title = document.createElement("div");
    title.className = "kf-title";
    title.textContent = km.label;
    const meta = document.createElement("div");
    meta.className = "kf-meta";
    meta.textContent = `${km.timestamp_s.toFixed(2)}s · f${km.frame_idx}`;
    info.appendChild(title);
    info.appendChild(meta);
    btn.appendChild(info);

    els.keyframesStrip.appendChild(btn);
  });

  syncActiveKeyframeHighlight(currentFrameIdx());
}

function renderMetrics(play) {
  els.metricsList.replaceChildren();
  const rows = getPlayMechanicsRows(play);
  if (!rows.length) {
    const item = document.createElement("div");
    item.className = "metric-item";
    const head = document.createElement("div");
    head.className = "metric-head";
    const dt = document.createElement("dt");
    dt.className = "metric-label";
    dt.textContent = "Status";
    const dd = document.createElement("dd");
    dd.className = "metric-val";
    dd.textContent = "Select a play";
    head.appendChild(dt);
    head.appendChild(dd);
    item.appendChild(head);
    els.metricsList.appendChild(item);
    return;
  }

  for (const row of rows) {
    const item = document.createElement("div");
    item.className = `metric-item ${row.accentClass}`;

    const head = document.createElement("div");
    head.className = "metric-head";

    const labelWrap = document.createElement("div");
    labelWrap.className = "metric-label-wrap";

    const dot = document.createElement("span");
    dot.className = "metric-dot";
    dot.setAttribute("aria-hidden", "true");

    const dt = document.createElement("dt");
    dt.className = "metric-label";

    let descEl = null;
    if (row.desc) {
      const toggleBtn = document.createElement("button");
      toggleBtn.type = "button";
      toggleBtn.className = "metric-toggle";
      toggleBtn.textContent = row.label;
      toggleBtn.title = row.desc;
      toggleBtn.setAttribute("aria-expanded", "false");

      descEl = document.createElement("dd");
      descEl.className = "metric-desc hidden";
      descEl.textContent = row.desc;

      toggleBtn.addEventListener("click", () => {
        const expanded = toggleBtn.getAttribute("aria-expanded") === "true";
        toggleBtn.setAttribute("aria-expanded", String(!expanded));
        descEl.classList.toggle("hidden", expanded);
      });
      dt.appendChild(toggleBtn);
    } else {
      dt.textContent = row.label;
    }

    labelWrap.appendChild(dot);
    labelWrap.appendChild(dt);

    const valWrap = document.createElement("div");
    valWrap.className = "metric-val-wrap";

    if (row.note) {
      const note = document.createElement("span");
      note.className = "metric-note";
      note.textContent = `(${row.note})`;
      valWrap.appendChild(note);
    }

    if (row.isApprox) {
      const approx = document.createElement("span");
      approx.className = "approx-badge";
      approx.title = "Hitter took off behind the 3m line; height above tape is approximate.";
      approx.textContent = "~Back-row";
      valWrap.appendChild(approx);
    }

    const dd = document.createElement("dd");
    dd.className = "metric-val";
    dd.textContent = row.value;
    valWrap.appendChild(dd);

    head.appendChild(labelWrap);
    head.appendChild(valWrap);
    item.appendChild(head);
    if (descEl) item.appendChild(descEl);
    els.metricsList.appendChild(item);
  }
}

function renderPlaysList() {
  els.playsList.replaceChildren();
  const count = state.session ? state.session.plays.length : 0;
  els.playsCountBadge.textContent = String(count);

  if (!state.session || !state.session.plays.length) {
    const empty = document.createElement("div");
    empty.className = "plays-empty";
    let msg = "Load a video to inspect detected plays.";
    if (state.session) {
      const unanalysed = state.session.analysed_ranges === null;
      if (state.session.status === "ready") {
        if (unanalysed && !isCameraCalibrated(state.session)) {
          msg = "Calibrate the camera first, then mark ranges (or analyse the whole video).";
        } else {
          msg = unanalysed
            ? "No plays yet. Mark ranges on the timeline, then press Analyse."
            : "No set-and-hit plays found.";
        }
      } else if (state.session.status === "queued" && unanalysed) {
        msg = "Preparing video...";
      } else {
        msg = "Scanning video for set-and-hit plays...";
      }
    }
    empty.textContent = msg;
    els.playsList.appendChild(empty);
    return;
  }

  const plays = getVisiblePlays();
  if (!plays.length) {
    const empty = document.createElement("div");
    empty.className = "plays-empty";
    empty.textContent = "No plays match this team filter.";
    els.playsList.appendChild(empty);
    return;
  }

  const activePlay = getActivePlay();
  for (const play of plays) {
    const isActive = play === activePlay;
    const item = document.createElement("div");
    item.className = "play-item" + (isActive ? " active" : "");
    item.setAttribute("role", "listitem");

    const selectBtn = document.createElement("button");
    selectBtn.type = "button";
    selectBtn.className = "play-select-btn";
    if (isActive) selectBtn.setAttribute("aria-current", "true");
    selectBtn.addEventListener("click", () => selectPlay(play.play_id, true));

    const titleRow = document.createElement("div");
    titleRow.className = "play-title-row";

    const title = document.createElement("span");
    title.className = "play-title";
    title.textContent = `Play #${play.index}`;

    const timeTag = document.createElement("span");
    timeTag.className = "play-time-tag";
    timeTag.textContent = formatTime(play.start_time_s);

    titleRow.appendChild(title);
    titleRow.appendChild(timeTag);

    const sub = document.createElement("div");
    sub.className = "play-sub";

    const zoneChip = document.createElement("span");
    zoneChip.className = "zone-chip";
    zoneChip.textContent = play.attack_zone;
    sub.appendChild(zoneChip);

    const sideChip = document.createElement("span");
    sideChip.className = isOpponentPlay(play) ? "side-badge side-opp" : "side-badge side-ours";
    sideChip.textContent = isOpponentPlay(play) ? "Opp" : "Ours";
    sub.appendChild(sideChip);

    if (state.session.session_mode === "match" && play.system_state) {
      const sysChip = document.createElement("span");
      sysChip.className = "side-badge side-sys";
      sysChip.textContent = play.system_state === "in_system" ? "In-Sys" : "OOS";
      sub.appendChild(sysChip);
    }

    const metaParts = [];
    if (play.set_trajectory) {
      metaParts.push(`${play.set_trajectory.tempo_s.toFixed(2)}s`);
    }
    const hm = play.hitter_metrics;
    if (hm && hm.contact_height_cm !== null) {
      metaParts.push(`${hm.contact_height_cm >= 0 ? "+" : ""}${hm.contact_height_cm.toFixed(0)}cm`);
    } else if (hm && hm.contact_height_px !== null) {
      metaParts.push(`${hm.contact_height_px >= 0 ? "+" : ""}${hm.contact_height_px.toFixed(0)}px`);
    }
    if (metaParts.length) {
      const metaSpan = document.createElement("span");
      metaSpan.textContent = metaParts.join(" · ");
      sub.appendChild(metaSpan);
    }

    selectBtn.appendChild(titleRow);
    selectBtn.appendChild(sub);

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "play-delete";
    delBtn.title = `Remove Play #${play.index}`;
    delBtn.setAttribute("aria-label", `Remove Play #${play.index}`);
    delBtn.textContent = "×";
    delBtn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      delBtn.disabled = true;
      try {
        const updated = await apiPostJson(
          `/api/sessions/${encodeURIComponent(state.session.session_id)}/plays/${encodeURIComponent(play.play_id)}/delete`,
          {}
        );
        applySession(updated, false);
      } catch (err) {
        delBtn.disabled = false;
        els.exportStatus.classList.add("is-error");
        els.exportStatus.textContent = err.message;
      }
    });

    item.appendChild(selectBtn);
    item.appendChild(delBtn);
    els.playsList.appendChild(item);
  }
}

function selectPlay(playId, seekToStart) {
  state.selectedPlayId = playId;
  const play = getActivePlay();
  renderPlaysList();
  renderKeyframes(play);
  renderMetrics(play);
  syncControlsDisabledState();
  if (play && seekToStart) {
    const startKm = play.keyframes.find((k) => k.name === "set_release");
    jumpToFrame(startKm ? startKm.frame_idx : play.start_frame);
  } else {
    renderOverlay();
  }
}

function setGroupActive(group, attr, value) {
  for (const btn of group.querySelectorAll(`[${attr}]`)) {
    const on = btn.getAttribute(attr) === value;
    btn.classList.toggle("active", on);
    btn.setAttribute("aria-pressed", String(on));
  }
}

function syncStudioAnalyticsControls() {
  setGroupActive(els.studioModeGroup, "data-session-mode", state.session ? state.session.session_mode || "drill" : "drill");
  els.playTeamFilterGroup.classList.toggle("hidden", !isTeamFilterAvailable());
  setGroupActive(els.playTeamFilterGroup, "data-team-filter", state.teamFilter);
  setGroupActive(els.studioSidebarViewGroup, "data-sidebar-view", state.sidebarView);
  els.metricsList.classList.toggle("hidden", state.sidebarView !== "play");
  els.sessionSummaryContainer.classList.toggle("hidden", state.sidebarView !== "session");
}

function fmtMeanStd(mean, std, digits, unit, signed = false) {
  if (mean === null || mean === undefined) return "—";
  const sign = signed && mean >= 0 ? "+" : "";
  const sd = std === null || std === undefined ? "" : ` ± ${std.toFixed(digits)}`;
  return `${sign}${mean.toFixed(digits)}${sd} ${unit}`;
}

function fmtPct(v) {
  return v === null || v === undefined ? "—" : `${Math.round(v)}%`;
}

function summaryKpiGrid(kpis) {
  const grid = document.createElement("div");
  grid.className = "serve-kpi-grid";
  for (const k of kpis) {
    const card = document.createElement("div");
    card.className = "serve-kpi-card";
    const lbl = document.createElement("span");
    lbl.className = "serve-kpi-label";
    lbl.textContent = k.label;
    const val = document.createElement("span");
    val.className = `serve-kpi-value ${k.cls}`;
    val.textContent = k.value;
    card.appendChild(lbl);
    card.appendChild(val);
    grid.appendChild(card);
  }
  return grid;
}

function setWindowTable(zones) {
  const table = document.createElement("table");
  table.className = "set-window-table";
  const caption = document.createElement("caption");
  caption.textContent = "Set Window";
  table.appendChild(caption);
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const h of ["Zone", "Reps", "Tempo", "Peak", "Pin"]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = h;
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);
  table.appendChild(thead);
  const tbody = document.createElement("tbody");
  for (const z of zones) {
    const tr = document.createElement("tr");
    const cells = [
      z.zone.replace(/Zone (\d).*/, "Z$1"),
      `${z.count} (${Math.round(z.pct)}%)`,
      fmtMeanStd(z.tempo_mean_s, z.tempo_std_s, 2, "s"),
      fmtMeanStd(z.peak_height_mean_cm, z.peak_height_std_cm, 0, "cm", true),
      fmtMeanStd(z.pin_distance_mean_m, z.pin_distance_std_m, 2, "m"),
    ];
    cells.forEach((text, idx) => {
      const td = document.createElement(idx === 0 ? "th" : "td");
      if (idx === 0) td.scope = "row";
      td.textContent = text;
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  return table;
}

function summaryPills(attr, options, current) {
  const group = document.createElement("div");
  group.className = "serve-mode-switcher summary-pills";
  group.setAttribute("role", "group");
  for (const [value, label] of options) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "serve-mode-btn";
    btn.classList.toggle("active", value === current);
    btn.setAttribute(attr, value);
    btn.setAttribute("aria-pressed", String(value === current));
    btn.textContent = label;
    btn.addEventListener("click", () => {
      if (attr === "data-summary-tab") state.summaryTab = value;
      else state.oursSplit = value;
      renderSessionSummary();
      // The pill was rebuilt; keep keyboard focus on its replacement
      const again = els.sessionSummaryContainer.querySelector(`[${attr}="${value}"]`);
      if (again) again.focus();
    });
    group.appendChild(btn);
  }
  return group;
}

function isolationText(bs) {
  return bs.isolation_pct === null || bs.isolation_pct === undefined ? "Unopposed" : fmtPct(bs.isolation_pct);
}

function renderSessionSummary() {
  const box = els.sessionSummaryContainer;
  box.replaceChildren();
  if (state.sidebarView !== "session") return;
  const sum = state.session ? state.session.summary : null;
  if (!sum) {
    const empty = document.createElement("div");
    empty.className = "plays-empty";
    empty.textContent = state.session ? "No session summary yet." : "Load a video to see the session summary.";
    box.appendChild(empty);
    return;
  }

  if (state.session.session_mode !== "match") {
    box.appendChild(summaryKpiGrid([
      { label: "Our Reps", value: String(sum.ours_count), cls: "accent-cyan" },
      { label: "Setter Isolation", value: isolationText(sum.ours_all.block_stats), cls: "accent-green" },
    ]));
    box.appendChild(setWindowTable(sum.ours_all.zones));
    return;
  }

  box.appendChild(summaryPills("data-summary-tab", [["ours", "Our Offense"], ["opponent", "Opponent / Our Block"]], state.summaryTab));
  if (state.summaryTab === "opponent") {
    const opp = sum.opponent;
    box.appendChild(summaryKpiGrid([
      { label: "Opponent Sets", value: String(sum.opponent_count), cls: "accent-gold" },
      { label: "Our Block Closure", value: fmtPct(opp.block_stats.closed_block_pct), cls: "accent-rose" },
      { label: "Our Open Seam Avg", value: fmtMeanStd(opp.block_stats.avg_open_seam_cm, null, 0, "cm"), cls: "accent-rose" },
      { label: "Back-Row %", value: fmtPct(opp.back_row_pct), cls: "accent-purple" },
    ]));
    box.appendChild(setWindowTable(opp.zones));
    return;
  }

  box.appendChild(summaryPills("data-ours-split", [["all", "All"], ["in_system", "In-System"], ["out_of_system", "Out-of-Sys"]], state.oursSplit));
  const bucket = state.oursSplit === "in_system" ? sum.ours_in_system
    : (state.oursSplit === "out_of_system" ? sum.ours_out_of_system : sum.ours_all);
  const bs = bucket.block_stats;
  box.appendChild(summaryKpiGrid([
    { label: "In-System %", value: fmtPct(sum.in_system_pct), cls: "accent-cyan" },
    {
      label: "Setter Isolation % (0 / 1 / Open Seam)",
      value: `${isolationText(bs)} (${bs.zero_block_count}/${bs.single_block_count}/${bs.open_seam_count})`,
      cls: "accent-green",
    },
    { label: "Avg Open Seam", value: fmtMeanStd(bs.avg_open_seam_cm, null, 0, "cm"), cls: "accent-rose" },
    { label: "Back-Row %", value: fmtPct(bucket.back_row_pct), cls: "accent-purple" },
  ]));
  box.appendChild(setWindowTable(bucket.zones));
}

function updateStatusPill(sess) {
  els.statusBadge.className = "status-pill";
  if (!sess) {
    els.statusText.textContent = "No Video";
    els.analysisProgress.classList.add("hidden");
    els.analysisProgress.value = 0;
    return;
  }
  if (sess.status === "ready") {
    els.statusBadge.classList.add("status-ready");
    els.statusText.textContent = `Ready · ${sess.plays.length} play${sess.plays.length === 1 ? "" : "s"}`;
    els.analysisProgress.classList.add("hidden");
    els.analysisProgress.value = 100;
  } else if (sess.status === "error") {
    els.statusBadge.classList.add("status-error");
    els.statusText.textContent = sess.error_message || "Analysis Error";
    els.analysisProgress.classList.add("hidden");
  } else {
    const pct = Math.max(0, Math.min(100, Math.round(sess.progress_pct || 0)));
    els.statusBadge.classList.add("status-busy");
    els.statusText.textContent = `${sess.status.toUpperCase()} (${pct}%)`;
    els.analysisProgress.classList.remove("hidden");
    els.analysisProgress.value = pct;
  }
}

function applySession(sess, resetVideoSrc) {
  const prevId = state.session ? state.session.session_id : null;
  state.session = sess;
  if (sess.wireframe !== undefined) {
    state.wireframe = sess.wireframe || null;
  } else if (!isCameraCalibrated(sess)) {
    state.wireframe = null;
  } else if (prevId !== sess.session_id) {
    state.wireframe = null;
  }
  if (isCameraCalibrated(sess) && !state.wireframe) {
    void ensureSessionWireframe(sess.session_id);
  }

  updateStatusPill(sess);
  updateCalScaleBadge();
  if (!calibrationController || !calibrationController.isActive()) {
    syncNetHeightSelects(getEffectiveNetHeightM(sess));
  }

  const studioActive = state.activeTab === "studio";
  if (resetVideoSrc || prevId !== sess.session_id) {
    if (studioActive) {
      mediaPlayer.loadSession(sess, { resetTime: Boolean(resetVideoSrc && prevId !== sess.session_id) });
    }
    state.selectedPlayId = sess.plays.length ? sess.plays[0].play_id : null;
    state.teamFilter = "all";
    els.exportStatus.classList.remove("is-error");
    els.exportStatus.textContent = "";
  } else {
    if (studioActive) {
      mediaPlayer.loadSession(sess, { resetTime: false });
    }
    if (!state.selectedPlayId && sess.plays.length) {
      state.selectedPlayId = sess.plays[0].play_id;
    } else if (state.selectedPlayId && !sess.plays.some((p) => p.play_id === state.selectedPlayId)) {
      state.selectedPlayId = sess.plays.length ? sess.plays[0].play_id : null;
    }
  }

  const activePlay = getActivePlay();
  syncStudioAnalyticsControls();
  renderPlaysList();
  renderKeyframes(activePlay);
  renderMetrics(activePlay);
  renderSessionSummary();
  syncControlsDisabledState();
  if (studioActive) {
    renderOverlay();
  }

  if (sess.status !== "ready" && sess.status !== "error") {
    schedulePoll(sess.session_id);
  } else if (state.pollTimer) {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }
}

function schedulePoll(sessionId) {
  if (state.pollTimer) clearTimeout(state.pollTimer);
  state.pollTimer = setTimeout(async () => {
    try {
      const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, { credentials: "same-origin" });
      if (res.ok) {
        const fresh = await res.json();
        applySession(fresh, false);
      }
    } catch {
      schedulePoll(sessionId);
    }
  }, 1200);
}

async function refreshSessionsDropdown() {
  const res = await fetch("/api/sessions", { credentials: "same-origin" });
  if (!res.ok) return;
  const list = await res.json();
  els.sessionSelect.replaceChildren();
  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = list.length ? "Switch session..." : "No saved sessions";
  els.sessionSelect.appendChild(placeholder);

  for (const s of list) {
    const opt = document.createElement("option");
    opt.value = s.session_id;
    opt.textContent = `${s.filename} (${s.plays.length} plays)`;
    if (state.session && state.session.session_id === s.session_id) opt.selected = true;
    els.sessionSelect.appendChild(opt);
  }
}

function setInteractiveMode(reassign) {
  const on = Boolean(reassign);
  if (on && calibrationController && calibrationController.isActive()) {
    calibrationController.cancel();
  }
  state.calHoverPt = null;
  state.reassigningHitter = on;
  state.hoverTrackId = null;

  els.reassignHitterBtn.classList.toggle("active-mode", on);
  mediaPlayer.setCanvasInteractive(on || Boolean(calibrationController && calibrationController.isActive()));

  els.modeHint.classList.toggle("hidden", !on);
  els.modeHint.classList.toggle("highlight", on);
  els.cancelModeBtn.classList.toggle("hidden", !on);
  els.shortcutLegend.classList.toggle("hidden", on);

  els.modeHint.textContent = on
    ? "Click any attacking player skeleton on the video to set as Active Hitter."
    : "";
  renderOverlay();
}

function isSupportedVideoFile(file) {
  if (!file || !file.name) return false;
  const lower = file.name.toLowerCase();
  return ALLOWED_VIDEO_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

function updateSelectedFileDisplay(file) {
  if (file) {
    const mb = (file.size / (1024 * 1024)).toFixed(1);
    els.selectedFileName.textContent = `${file.name} (${mb} MB)`;
    els.uploadDropzone.classList.add("has-file");
  } else {
    els.selectedFileName.textContent = "No file selected";
    els.uploadDropzone.classList.remove("has-file");
  }
}

async function submitVideoFile(file) {
  if (state.uploading) return;
  els.loadError.textContent = "";
  if (!file) {
    els.loadError.textContent = "Choose a video file first.";
    return;
  }
  if (!isSupportedVideoFile(file)) {
    els.loadError.textContent = "Unsupported file type. Choose .mp4, .mov, .mkv, or .avi.";
    if (!els.loadDialog.open) els.loadDialog.showModal();
    return;
  }

  state.uploading = true;
  els.uploadSubmitBtn.disabled = true;
  const isServeMode = state.loadModalMode === "serve";
  els.uploadSubmitBtn.textContent = isServeMode ? "Uploading Video..." : "Uploading & Analysing...";
  try {
    if (!state.csrfToken) await fetchCsrf();
    const formData = new FormData();
    formData.append("file", file);
    formData.append("net_height_m", els.netHeightSelect.value);
    if (isServeMode) formData.append("skip_analysis", "true");
    else formData.append("session_mode", els.loadSessionModeSelect.value);
    const res = await fetch("/api/sessions/upload", {
      method: "POST",
      credentials: "same-origin",
      headers: { "X-CSRF-Token": state.csrfToken },
      body: formData,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      els.loadError.textContent = formatApiErrorDetail(err.detail, "Upload failed.");
      if (!els.loadDialog.open) els.loadDialog.showModal();
      return;
    }
    const sess = await res.json();
    cancelCameraCalibration();
    setInteractiveMode(false);
    if (els.loadDialog.open) els.loadDialog.close();
    if (isServeMode && window.VBallServeTab && typeof window.VBallServeTab.onVideoLoaded === "function") {
      await window.VBallServeTab.onVideoLoaded(sess);
    } else {
      applySession(sess, true);
    }
    refreshSessionsDropdown();
  } catch (err) {
    els.loadError.textContent = err.message || "Upload failed.";
    if (!els.loadDialog.open) els.loadDialog.showModal();
  } finally {
    state.uploading = false;
    state.loadModalMode = "studio";
    els.uploadSubmitBtn.disabled = false;
    els.uploadSubmitBtn.textContent = "Upload & Analyse";
  }
}

function setupEventListeners() {
  const openModal = (mode = "studio") => {
    state.loadModalMode = mode;
    els.loadError.textContent = "";
    els.uploadSubmitBtn.textContent = mode === "serve" ? "Upload Video" : "Upload & Analyse";
    els.localSubmitBtn.textContent = mode === "serve" ? "Load Local Video" : "Analyse Local File";
    els.loadSessionModeSelect.parentElement.classList.toggle("hidden", mode === "serve");
    els.loadDialog.showModal();
  };
  els.openLoadBtn.addEventListener("click", () => openModal("studio"));
  els.emptyLoadBtn.addEventListener("click", () => openModal("studio"));
  els.closeLoadBtn.addEventListener("click", () => els.loadDialog.close());
  els.loadDialog.addEventListener("close", () => {
    state.loadModalMode = "studio";
  });

  async function syncStudioToVideoSession(sessionId) {
    if (!sessionId) return;
    if (state.session && state.session.session_id === sessionId) {
      mediaPlayer.loadSession(state.session, { resetTime: false });
      return;
    }
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, { credentials: "same-origin" });
    if (res.ok) {
      applySession(await res.json(), false);
      refreshSessionsDropdown();
    }
  }

  const studioAdapter = {
    showEmptyState: true,
    allowFileDrop: true,
    onRenderOverlay: renderStudioOverlay,
    onRenderTimeline: renderStudioTimeline,
    onTimeUpdate: (_timeS, frameIdx) => {
      syncActiveKeyframeHighlight(frameIdx);
    },
    onCanvasMouseMove: (pt) => {
      if (calibrationController && calibrationController.isActive()) return;
      if (!state.session || !state.reassigningHitter) return;
      state.calHoverPt = pt;
      renderOverlay();
    },
    onCanvasMouseLeave: () => {
      if (calibrationController && calibrationController.isActive()) return;
      if (!state.calHoverPt && state.hoverTrackId === null) return;
      state.calHoverPt = null;
      state.hoverTrackId = null;
      renderOverlay();
    },
    onCanvasClick: async (pt) => {
      if (calibrationController && calibrationController.isActive()) return;
      if (!state.session) return;

      if (state.reassigningHitter) {
        const play = getActivePlay();
        if (!play) return;
        const bestId = findNearestAttackingTrackId(play, pt, currentFrameIdx());
        if (bestId !== null) {
          const updated = await apiPostJson(
            `/api/sessions/${encodeURIComponent(state.session.session_id)}/plays/${encodeURIComponent(play.play_id)}/hitter`,
            { track_id: bestId }
          );
          setInteractiveMode(false);
          applySession(updated, false);
        }
      }
    },
    onKeyDown: (ev, player) => {
      if (ev.code === "Escape" && state.reassigningHitter) {
        ev.preventDefault();
        setInteractiveMode(false);
        return true;
      }
      if (ev.ctrlKey || ev.metaKey || ev.altKey) return false;
      if (ev.target && (["INPUT", "SELECT", "TEXTAREA"].includes(ev.target.tagName) || ev.target.isContentEditable)) return false;
      if (["Digit1", "Digit2", "Digit3"].includes(ev.code)) {
        const play = getActivePlay();
        if (!play) return false;
        const idx = parseInt(ev.code.replace("Digit", ""), 10) - 1;
        if (play.keyframes[idx]) {
          player.jumpToFrame(play.keyframes[idx].frame_idx);
          return true;
        }
      }
      return false;
    },
  };

  function switchTab(tabName) {
    state.activeTab = tabName;
    const isServe = tabName === "serve";
    const studioMain = document.getElementById("stageMain");
    const serveMain = document.getElementById("serveTab");
    if (studioMain) studioMain.classList.toggle("hidden", isServe);
    if (serveMain) serveMain.classList.toggle("hidden", !isServe);
    document.querySelectorAll("[data-studio-only]").forEach((el) => {
      el.classList.toggle("hidden", isServe);
    });
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.getAttribute("data-tab") === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    cancelCameraCalibration();
    if (state.reassigningHitter) {
      setInteractiveMode(false);
    }
    if (isServe) {
      mediaPlayer.pause();
      if (window.VBallServeTab && typeof window.VBallServeTab.onTabActivated === "function") {
        window.VBallServeTab.onTabActivated();
      }
    } else {
      if (window.VBallServeTab && typeof window.VBallServeTab.onTabDeactivated === "function") {
        window.VBallServeTab.onTabDeactivated();
      }
      mediaPlayer.mountTo(els.studioPlayerSlot, studioAdapter);
      if (mediaPlayer.hasVideo()) {
        const loadedId = mediaPlayer.getSessionId();
        if (loadedId && (!state.session || state.session.session_id !== loadedId)) {
          syncStudioToVideoSession(loadedId);
        }
      } else if (state.session) {
        mediaPlayer.loadSession(state.session, { resetTime: false });
      }
      renderOverlay();
    }
  }

  mediaPlayer.mountTo(els.studioPlayerSlot, studioAdapter);

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.getAttribute("data-tab") || "studio"));
  });

  window.VBallShared = {
    apiPostJson,
    fetchCsrf,
    openLoadModalForServeTab: () => openModal("serve"),
    refreshSessionsDropdown,
    mediaPlayer,
    getActiveTab: () => state.activeTab,
    getStudioSession: () => state.session,
    getStudioWireframe: () => state.wireframe,
    syncStudioToVideoSession,
    openCameraCalibration,
    cancelCameraCalibration,
    isCalibrating: () => Boolean(calibrationController && calibrationController.isActive()),
    renderCalibrationOverlay: (ctx, displayRect) => {
      if (calibrationController && calibrationController.isActive()) {
        calibrationController.renderOverlay(ctx, { displayRect });
        return true;
      }
      return false;
    },
  };
  els.loadDialog.addEventListener("click", (ev) => {
    if (ev.target === els.loadDialog) els.loadDialog.close();
  });

  els.videoFileInput.addEventListener("change", () => {
    updateSelectedFileDisplay(els.videoFileInput.files[0] || null);
  });

  els.uploadDropzone.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    els.uploadDropzone.classList.add("drag-over");
  });
  els.uploadDropzone.addEventListener("dragleave", () => {
    els.uploadDropzone.classList.remove("drag-over");
  });
  els.uploadDropzone.addEventListener("drop", (ev) => {
    ev.preventDefault();
    els.uploadDropzone.classList.remove("drag-over");
    const file = ev.dataTransfer && ev.dataTransfer.files ? ev.dataTransfer.files[0] : null;
    if (file) {
      updateSelectedFileDisplay(file);
      submitVideoFile(file);
    }
  });

  els.videoStage.addEventListener("dragover", (ev) => {
    if (state.activeTab !== "studio") return;
    ev.preventDefault();
    els.videoStage.classList.add("drag-active");
    els.stageDropOverlay.classList.remove("hidden");
  });
  els.videoStage.addEventListener("dragleave", (ev) => {
    if (!els.videoStage.contains(ev.relatedTarget)) {
      els.videoStage.classList.remove("drag-active");
      els.stageDropOverlay.classList.add("hidden");
    }
  });
  els.videoStage.addEventListener("drop", (ev) => {
    if (state.activeTab !== "studio") return;
    ev.preventDefault();
    els.videoStage.classList.remove("drag-active");
    els.stageDropOverlay.classList.add("hidden");
    const file = ev.dataTransfer && ev.dataTransfer.files ? ev.dataTransfer.files[0] : null;
    if (file) {
      submitVideoFile(file);
    }
  });

  els.uploadForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    await submitVideoFile(els.videoFileInput.files[0] || null);
  });

  els.localPathForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    els.loadError.textContent = "";
    const rawPath = els.localPathInput.value.trim();
    if (!rawPath) {
      els.loadError.textContent = "Enter a local file path.";
      return;
    }
    const isServeMode = state.loadModalMode === "serve";
    els.localSubmitBtn.disabled = true;
    els.localSubmitBtn.textContent = "Loading Local File...";
    try {
      const sess = await apiPostJson("/api/sessions/local", {
        path: rawPath,
        net_height_m: parseFloat(els.netHeightSelect.value),
        skip_analysis: isServeMode,
        ...(isServeMode ? {} : { session_mode: els.loadSessionModeSelect.value }),
      });
      cancelCameraCalibration();
      setInteractiveMode(false);
      els.loadDialog.close();
      if (isServeMode && window.VBallServeTab && typeof window.VBallServeTab.onVideoLoaded === "function") {
        await window.VBallServeTab.onVideoLoaded(sess);
      } else {
        applySession(sess, true);
      }
      refreshSessionsDropdown();
    } catch (err) {
      els.loadError.textContent = err.message;
    } finally {
      state.loadModalMode = "studio";
      els.localSubmitBtn.disabled = false;
      els.localSubmitBtn.textContent = "Analyse Local File";
    }
  });

  els.sessionSelect.addEventListener("change", async () => {
    const sid = els.sessionSelect.value;
    if (!sid) return;
    cancelCameraCalibration();
    setInteractiveMode(false);
    const res = await fetch(`/api/sessions/${encodeURIComponent(sid)}`, { credentials: "same-origin" });
    if (res.ok) applySession(await res.json(), true);
  });

  document.querySelectorAll(".pill[data-overlay]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-overlay");
      state.overlays[key] = !state.overlays[key];
      const active = Boolean(state.overlays[key]);
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
      renderOverlay();
    });
  });

  if (els.calibrateCameraBtn) {
    els.calibrateCameraBtn.addEventListener("click", () => {
      if (!state.session) return;
      if (calibrationController && calibrationController.isActive()) {
        cancelCameraCalibration();
      } else {
        openCameraCalibration({ sourceTab: "studio" });
      }
    });
  }

  if (els.studioToggleCalOverlayBtn) {
    els.studioToggleCalOverlayBtn.addEventListener("click", () => {
      state.showCalOverlay = !state.showCalOverlay;
      els.studioToggleCalOverlayBtn.classList.toggle("active", state.showCalOverlay);
      els.studioToggleCalOverlayBtn.setAttribute("aria-pressed", String(state.showCalOverlay));
      renderOverlay();
    });
  }

  if (els.calUndoBtn) {
    els.calUndoBtn.addEventListener("click", () => {
      if (calibrationController) calibrationController.undo();
    });
  }
  if (els.calResetBtn) {
    els.calResetBtn.addEventListener("click", () => {
      if (calibrationController) calibrationController.reset();
    });
  }
  if (els.calSaveBtn) {
    els.calSaveBtn.addEventListener("click", () => {
      if (calibrationController) void calibrationController.save();
    });
  }
  if (els.calCancelBtn) {
    els.calCancelBtn.addEventListener("click", () => {
      cancelCameraCalibration();
    });
  }

  els.reassignHitterBtn.addEventListener("click", () => {
    if (!getActivePlay()) return;
    setInteractiveMode(!state.reassigningHitter);
  });

  const updateAnalyseLabel = (ranges) => {
    if (state.session && !isCameraCalibrated(state.session)) {
      els.rerunDetectionLabel.textContent = "Calibrate camera first";
      return;
    }
    els.rerunDetectionLabel.textContent = ranges.length
      ? `Analyse ${ranges.length} range${ranges.length === 1 ? "" : "s"}`
      : "Analyse whole video";
  };
  mediaPlayer.onRangesChange(updateAnalyseLabel);
  updateAnalyseLabel(mediaPlayer.getRanges());

  for (const btn of els.studioModeGroup.querySelectorAll("[data-session-mode]")) {
    btn.addEventListener("click", async () => {
      const mode = btn.getAttribute("data-session-mode");
      if (!state.session || state.session.session_mode === mode) return;
      try {
        const updated = await apiPostJson(
          `/api/sessions/${encodeURIComponent(state.session.session_id)}/mode`,
          { session_mode: mode }
        );
        applySession(updated, false);
      } catch (err) {
        els.exportStatus.classList.add("is-error");
        els.exportStatus.textContent = err.message;
      }
    });
  }

  els.swapPlaySideBtn.addEventListener("click", async () => {
    const play = getActivePlay();
    if (!state.session || !play) return;
    const hadFocus = document.activeElement === els.swapPlaySideBtn;
    els.swapPlaySideBtn.disabled = true;
    try {
      const updated = await apiPostJson(
        `/api/sessions/${encodeURIComponent(state.session.session_id)}/plays/${encodeURIComponent(play.play_id)}/side`,
        { team_side: isOpponentPlay(play) ? "ours" : "opponent" }
      );
      // Keep the swapped play selected even if the active team filter would now hide it
      state.teamFilter = "all";
      state.selectedPlayId = play.play_id;
      applySession(updated, false);
    } catch (err) {
      els.exportStatus.classList.add("is-error");
      els.exportStatus.textContent = err.message;
    } finally {
      syncControlsDisabledState();
      if (hadFocus) els.swapPlaySideBtn.focus();
    }
  });

  for (const btn of els.playTeamFilterGroup.querySelectorAll("[data-team-filter]")) {
    btn.addEventListener("click", () => {
      state.teamFilter = btn.getAttribute("data-team-filter");
      syncStudioAnalyticsControls();
      const play = getActivePlay();
      const changed = Boolean(play) && play.play_id !== state.selectedPlayId;
      selectPlay(play ? play.play_id : null, changed);
    });
  }

  for (const btn of els.studioSidebarViewGroup.querySelectorAll("[data-sidebar-view]")) {
    btn.addEventListener("click", () => {
      state.sidebarView = btn.getAttribute("data-sidebar-view");
      syncStudioAnalyticsControls();
      renderSessionSummary();
    });
  }

  els.rerunDetectionBtn.addEventListener("click", async () => {
    if (!state.session || !isCameraCalibrated(state.session)) return;
    const ranges = mediaPlayer.getRanges();
    if (!(await mediaPlayer.confirmWholeVideo())) return;
    cancelCameraCalibration();
    setInteractiveMode(false);
    els.rerunDetectionBtn.disabled = true;
    els.exportStatus.classList.remove("is-error");
    els.exportStatus.textContent = "";
    try {
      const updated = await apiPostJson(
        `/api/sessions/${encodeURIComponent(state.session.session_id)}/rerun`,
        ranges.length ? { ranges } : {}
      );
      applySession(updated, false);
      refreshSessionsDropdown();
    } catch (err) {
      els.exportStatus.classList.add("is-error");
      els.exportStatus.textContent = err.message;
      syncControlsDisabledState();
    }
  });

  els.cancelModeBtn.addEventListener("click", () => {
    setInteractiveMode(false);
  });

  async function handleNetHeightChange(rawVal) {
    const netHeightM = parseFloat(rawVal);
    if (!Number.isFinite(netHeightM)) return;
    syncNetHeightSelects(netHeightM);
    if (calibrationController && calibrationController.isActive()) {
      await calibrationController.setNetHeight(netHeightM);
      return;
    }
    if (!state.session) return;
    if (isCameraCalibrated(state.session)) {
      try {
        const result = await apiPostJson(
          `/api/sessions/${encodeURIComponent(state.session.session_id)}/camera-calibration`,
          {
            landmarks: state.session.camera_calibration.landmarks,
            net_height_m: netHeightM,
          }
        );
        handleCalibrationSaved(result);
      } catch (err) {
        els.exportStatus.classList.add("is-error");
        els.exportStatus.textContent = err.message;
        syncNetHeightSelects(getEffectiveNetHeightM(state.session));
      }
      return;
    }
    const cal = state.session.calibration;
    if (!cal || !cal.is_manual) return;
    try {
      const updated = await apiPostJson(
        `/api/sessions/${encodeURIComponent(state.session.session_id)}/calibration`,
        {
          left_point: cal.left_point,
          right_point: cal.right_point,
          net_height_m: netHeightM,
        }
      );
      applySession(updated, false);
    } catch (err) {
      els.exportStatus.classList.add("is-error");
      els.exportStatus.textContent = err.message;
      syncNetHeightSelects(getEffectiveNetHeightM(state.session));
    }
  }

  els.netHeightSelect.addEventListener("change", () => {
    void handleNetHeightChange(els.netHeightSelect.value);
  });

  if (els.calDockNetHeightSelect) {
    els.calDockNetHeightSelect.addEventListener("change", () => {
      void handleNetHeightChange(els.calDockNetHeightSelect.value);
    });
  }

  els.addPlayBtn.addEventListener("click", async () => {
    if (!state.session || !isCameraCalibrated(state.session)) return;
    els.addPlayBtn.disabled = true;
    try {
      const updated = await apiPostJson(
        `/api/sessions/${encodeURIComponent(state.session.session_id)}/plays/add`,
        { center_time_s: mediaPlayer.getCurrentTime() }
      );
      applySession(updated, false);
    } catch (err) {
      els.exportStatus.classList.add("is-error");
      els.exportStatus.textContent = err.message;
    } finally {
      syncControlsDisabledState();
    }
  });

  els.exportMp4Btn.addEventListener("click", async () => {
    const play = getActivePlay();
    if (!state.session || !play) return;
    els.exportMp4Btn.disabled = true;
    els.exportStatus.classList.remove("is-error");
    els.exportStatus.textContent = "Rendering annotated MP4...";
    try {
      const res = await apiPostJson(
        `/api/sessions/${encodeURIComponent(state.session.session_id)}/plays/${encodeURIComponent(play.play_id)}/export`,
        {
          freeze_contact: els.freezeContactChk.checked,
          show_inline_stats: state.overlays.inlineStats,
        }
      );
      els.exportStatus.replaceChildren();
      const link = document.createElement("a");
      link.href = res.download_url;
      link.download = res.filename;
      link.textContent = `Download ${res.filename}`;
      els.exportStatus.appendChild(link);
      link.click();
    } catch (err) {
      els.exportStatus.classList.add("is-error");
      els.exportStatus.textContent = err.message;
    } finally {
      syncControlsDisabledState();
    }
  });
}

async function init() {
  syncControlsDisabledState();
  updateCalScaleBadge();
  setupEventListeners();
  await fetchCsrf();
  await refreshSessionsDropdown();
}

init();
