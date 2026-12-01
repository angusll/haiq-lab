"use strict";

(function () {
  const DEFAULT_NET_HEIGHT_M = 2.43;
  const DEFAULT_HIT_RADIUS_PX = 14;
  const DEFAULT_THROTTLE_MS = 60;
  const LOUPE_RADIUS_PX = 54;
  const LOUPE_ZOOM = 3;
  const PLACE_MOVE_TOLERANCE_PX = 12;

  const REQUIRED_LANDMARKS = Object.freeze([
    Object.freeze({
      key: "net_left_top",
      shortLabel: "Net L",
      prompt: "Click the LEFT net antenna at the top tape.",
    }),
    Object.freeze({
      key: "net_right_top",
      shortLabel: "Net R",
      prompt: "Click the RIGHT net antenna at the top tape.",
    }),
    Object.freeze({
      key: "center_left",
      shortLabel: "Center L",
      prompt: "Click the centerline & LEFT sideline corner on the floor.",
    }),
    Object.freeze({
      key: "center_right",
      shortLabel: "Center R",
      prompt: "Click the centerline & RIGHT sideline corner on the floor.",
    }),
    Object.freeze({
      key: "attack_right",
      shortLabel: "3m R",
      prompt: "Click the near 3m attack line & RIGHT sideline corner.",
    }),
    Object.freeze({
      key: "attack_left",
      shortLabel: "3m L",
      prompt: "Click the near 3m attack line & LEFT sideline corner.",
    }),
  ]);

  const OPTIONAL_LANDMARKS = Object.freeze([
    Object.freeze({
      key: "far_attack_left",
      shortLabel: "Far 3m L",
      prompt: "Click the FAR 3m attack line & LEFT sideline corner.",
    }),
    Object.freeze({
      key: "far_attack_right",
      shortLabel: "Far 3m R",
      prompt: "Click the FAR 3m attack line & RIGHT sideline corner.",
    }),
    Object.freeze({
      key: "baseline_left",
      shortLabel: "Baseline L",
      prompt: "Click the near BASELINE & LEFT sideline corner.",
    }),
    Object.freeze({
      key: "baseline_right",
      shortLabel: "Baseline R",
      prompt: "Click the near BASELINE & RIGHT sideline corner.",
    }),
  ]);

  const REQUIRED_KEY_SET = new Set(REQUIRED_LANDMARKS.map((d) => d.key));
  const OPTIONAL_KEY_SET = new Set(OPTIONAL_LANDMARKS.map((d) => d.key));
  const LANDMARK_DEF_BY_KEY = new Map(
    [...REQUIRED_LANDMARKS, ...OPTIONAL_LANDMARKS].map((d) => [d.key, d])
  );

  function calibrationQuality(reprojectionErrorPx) {
    const err = Number(reprojectionErrorPx);
    if (!Number.isFinite(err)) return "check";
    if (err <= 4.0) return "good";
    if (err <= 10.0) return "fair";
    return "check";
  }

  function formatLateralAngle(lateralDeg) {
    const lat = Number(lateralDeg);
    if (!Number.isFinite(lat)) return "Center";
    if (Math.abs(lat) < 2.0) return "Center";
    return `${Math.round(Math.abs(lat))}°${lat > 0 ? "R" : "L"}`;
  }

  function formatVerticalPitch(pitchDeg) {
    const pitch = Number(pitchDeg);
    if (!Number.isFinite(pitch)) return "0°↓";
    if (pitch < -0.5) return `${Math.round(Math.abs(pitch))}°↑`;
    return `${Math.round(Math.max(0, pitch))}°↓`;
  }

  function formatCalibrationBadge(cameraCal) {
    if (!cameraCal || !cameraCal.is_calibrated) {
      return "Uncalibrated";
    }
    const err = Number(cameraCal.reprojection_error_px);
    const errText = Number.isFinite(err) ? `${err.toFixed(1)}px` : "—";
    const latText = formatLateralAngle(cameraCal.lateral_angle_deg);
    const pitchText = formatVerticalPitch(cameraCal.vertical_pitch_deg);
    return `Calibrated · ${errText} · ${latText}, ${pitchText}`;
  }

  function formatCameraPose(cameraCal) {
    if (!cameraCal || !cameraCal.is_calibrated) return "";
    const height = Number(cameraCal.camera_height_m);
    const hText = Number.isFinite(height) ? `${height.toFixed(1)}m` : "—";
    const latText = formatLateralAngle(cameraCal.lateral_angle_deg);
    const pitchText = formatVerticalPitch(cameraCal.vertical_pitch_deg);
    return `Height: ${hText} · Lateral: ${latText} · Pitch: ${pitchText}`;
  }

  function cloneLandmarksMap(landmarks) {
    const map = new Map();
    if (!landmarks) return map;
    const entries =
      landmarks instanceof Map
        ? landmarks.entries()
        : Array.isArray(landmarks)
          ? landmarks.map((lm) => [lm && lm.key, lm])
          : Object.entries(landmarks);
    for (const [key, pt] of entries) {
      if (!key || !pt) continue;
      const x = Number(pt.x);
      const y = Number(pt.y);
      if (Number.isFinite(x) && Number.isFinite(y)) {
        map.set(String(key), { x, y });
      }
    }
    return map;
  }

  function hasAllRequiredLandmarks(state) {
    if (!state || !(state.landmarks instanceof Map)) return false;
    return REQUIRED_LANDMARKS.every((def) => state.landmarks.has(def.key));
  }

  function serializeLandmarks(landmarksMap) {
    const out = [];
    const seen = new Set();
    for (const def of [...REQUIRED_LANDMARKS, ...OPTIONAL_LANDMARKS]) {
      const pt = landmarksMap.get(def.key);
      if (pt && Number.isFinite(pt.x) && Number.isFinite(pt.y)) {
        out.push({ key: def.key, x: pt.x, y: pt.y });
        seen.add(def.key);
      }
    }
    for (const [key, pt] of landmarksMap.entries()) {
      if (!seen.has(key) && pt && Number.isFinite(pt.x) && Number.isFinite(pt.y)) {
        out.push({ key, x: pt.x, y: pt.y });
      }
    }
    return out;
  }

  function createCalibrationState(existingCal = null, existingWireframe = null) {
    const landmarks =
      existingCal && existingCal.is_calibrated !== false
        ? cloneLandmarksMap(existingCal.landmarks)
        : new Map();
    const hasRequired =
      Boolean(existingCal && existingCal.is_calibrated !== false) &&
      REQUIRED_LANDMARKS.every((def) => landmarks.has(def.key));
    const netHeightM =
      existingCal && Number.isFinite(Number(existingCal.net_height_m))
        ? Number(existingCal.net_height_m)
        : DEFAULT_NET_HEIGHT_M;

    return {
      phase: hasRequired ? "adjust" : "place",
      landmarks,
      activeOptionalKey: null,
      netHeightM,
      wireframe: existingWireframe || (existingCal && existingCal.wireframe) || null,
      previewCal: hasRequired ? existingCal : null,
      quality:
        hasRequired && existingCal && Number.isFinite(Number(existingCal.reprojection_error_px))
          ? calibrationQuality(existingCal.reprojection_error_px)
          : null,
      error: null,
      seq: 0,
      latestAppliedSeq: 0,
      previewDirty: false,
      saving: false,
      hoverPt: null,
    };
  }

  function applyPreviewResponse(state, seq, response) {
    if (!state || !response || !Number.isFinite(seq)) return false;
    if (seq < state.latestAppliedSeq) return false;

    state.latestAppliedSeq = seq;
    state.previewDirty = seq < state.seq;

    if (response.error) {
      state.error = String(response.error);
      state.wireframe = null;
      state.previewCal = null;
      state.quality = "check";
      return true;
    }

    if (response.camera_calibration !== undefined) {
      state.previewCal = response.camera_calibration;
    }
    if (response.wireframe !== undefined) {
      state.wireframe = response.wireframe;
    }
    if (response.quality !== undefined) {
      state.quality = response.quality;
    } else if (state.previewCal && Number.isFinite(Number(state.previewCal.reprojection_error_px))) {
      state.quality = calibrationQuality(state.previewCal.reprojection_error_px);
    }
    state.error = null;
    return true;
  }

  function hitTestHandle(landmarks, px, py, radiusPx = DEFAULT_HIT_RADIUS_PX, toCanvasPt = null) {
    if (!landmarks || !Number.isFinite(px) || !Number.isFinite(py)) return null;
    const radius = Number.isFinite(radiusPx) && radiusPx >= 0 ? radiusPx : DEFAULT_HIT_RADIUS_PX;
    const entries =
      landmarks instanceof Map
        ? Array.from(landmarks.entries())
        : Array.isArray(landmarks)
          ? landmarks.map((lm) => [lm && lm.key, lm])
          : Object.entries(landmarks);

    let bestKey = null;
    let bestDist = radius;
    for (const [key, pt] of entries) {
      if (!key || !pt || !Number.isFinite(pt.x) || !Number.isFinite(pt.y)) continue;
      const target = typeof toCanvasPt === "function" ? toCanvasPt(pt) : pt;
      if (!target || !Number.isFinite(target.x) || !Number.isFinite(target.y)) continue;
      const dist = Math.hypot(target.x - px, target.y - py);
      if (dist < bestDist || (dist === bestDist && bestKey === null)) {
        bestDist = dist;
        bestKey = key;
      }
    }
    return bestKey;
  }

  function normalizeSegmentPoint(pt) {
    if (!pt) return null;
    if (Array.isArray(pt) && pt.length >= 2) {
      const x = Number(pt[0]);
      const y = Number(pt[1]);
      return Number.isFinite(x) && Number.isFinite(y) ? { x, y } : null;
    }
    const x = Number(pt.x);
    const y = Number(pt.y);
    return Number.isFinite(x) && Number.isFinite(y) ? { x, y } : null;
  }

  function strokeStyledSegment(ctx, p0, p1, strokeStyle, lineWidth, dash = [], showHalo = true) {
    if (showHalo) {
      ctx.save();
      if (typeof ctx.setLineDash === "function") ctx.setLineDash(dash);
      ctx.strokeStyle = "rgba(9, 13, 22, 0.55)";
      ctx.lineWidth = lineWidth + 2;
      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      ctx.lineTo(p1.x, p1.y);
      ctx.stroke();
      ctx.restore();
    }

    ctx.save();
    if (typeof ctx.setLineDash === "function") ctx.setLineDash(dash);
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    ctx.moveTo(p0.x, p0.y);
    ctx.lineTo(p1.x, p1.y);
    ctx.stroke();
    ctx.restore();
  }

  function drawWireframeOverlay(ctx, wireframe, toCanvasPt, options = {}) {
    if (!ctx || !wireframe) return;
    const mapPt = typeof toCanvasPt === "function" ? toCanvasPt : (p) => p;
    const showHalo = options.showHalo !== false;

    ctx.save();
    if (Number.isFinite(options.alpha)) {
      ctx.globalAlpha = options.alpha;
    }

    const drawGroup = (segments, styleFn) => {
      if (!Array.isArray(segments)) return;
      segments.forEach((seg, idx) => {
        if (!Array.isArray(seg) || seg.length < 2) return;
        const aRaw = normalizeSegmentPoint(seg[0]);
        const bRaw = normalizeSegmentPoint(seg[1]);
        if (!aRaw || !bRaw) return;
        const a = mapPt(aRaw);
        const b = mapPt(bRaw);
        if (!a || !b || !Number.isFinite(a.x) || !Number.isFinite(a.y) || !Number.isFinite(b.x) || !Number.isFinite(b.y)) {
          return;
        }
        const cfg = styleFn(idx);
        strokeStyledSegment(ctx, a, b, cfg.color, cfg.width, cfg.dash || [], showHalo);
      });
    };

    drawGroup(wireframe.floor, () => ({
      color: options.floorColor || "rgba(56, 189, 248, 0.78)",
      width: options.floorWidth || 1.6,
      dash: options.floorDash || [],
    }));

    drawGroup(wireframe.net, (idx) => ({
      color: idx === 0 ? options.netTopColor || "rgba(74, 222, 128, 0.94)" : options.netBottomColor || "rgba(74, 222, 128, 0.58)",
      width: idx === 0 ? options.netTopWidth || 2.4 : options.netBottomWidth || 1.5,
      dash: idx === 0 ? [] : [6, 4],
    }));

    drawGroup(wireframe.antennas, () => ({
      color: options.antennaColor || "rgba(248, 113, 113, 0.9)",
      width: options.antennaWidth || 2.2,
      dash: [],
    }));

    ctx.restore();
  }

  function drawHandleLabel(ctx, label, cx, cy, canvasW) {
    if (typeof ctx.fillText !== "function") return;
    ctx.save();
    ctx.font = "600 11px system-ui, -apple-system, sans-serif";
    const metrics = typeof ctx.measureText === "function" ? ctx.measureText(label) : null;
    const measured = metrics && Number.isFinite(metrics.width) ? metrics.width : label.length * 6.5;
    const padX = 6;
    const boxW = measured + padX * 2;
    const boxH = 18;
    const flipLeft = Number.isFinite(canvasW) && canvasW > 0 && cx + 10 + boxW > canvasW - 6;
    const bx = flipLeft ? cx - 10 - boxW : cx + 10;
    const by = cy - 22 < 4 ? cy + 8 : cy - 22;

    ctx.fillStyle = "rgba(9, 13, 22, 0.85)";
    if (typeof ctx.roundRect === "function") {
      ctx.beginPath();
      ctx.roundRect(bx, by, boxW, boxH, 4);
      ctx.fill();
    } else if (typeof ctx.fillRect === "function") {
      ctx.fillRect(bx, by, boxW, boxH);
    }

    ctx.fillStyle = "#f8fafc";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(label, bx + padX, by + boxH / 2);
    ctx.restore();
  }

  function drawLoupe(ctx, videoPt, cp, dragState, options = {}) {
    if (!videoPt || !cp || !Number.isFinite(videoPt.x) || !Number.isFinite(videoPt.y)) return;
    if (!Number.isFinite(cp.x) || !Number.isFinite(cp.y)) return;

    const r = LOUPE_RADIUS_PX;
    const cw = Number.isFinite(options.canvasWidth)
      ? options.canvasWidth
      : ctx.canvas && Number.isFinite(ctx.canvas.clientWidth) && ctx.canvas.clientWidth > 0
        ? ctx.canvas.clientWidth
        : 0;
    const ch = Number.isFinite(options.canvasHeight)
      ? options.canvasHeight
      : ctx.canvas && Number.isFinite(ctx.canvas.clientHeight) && ctx.canvas.clientHeight > 0
        ? ctx.canvas.clientHeight
        : 0;

    let lx = cp.x + r + 24;
    let ly = cp.y - r - 24;
    if (cw > 0 && lx + r + 6 > cw) lx = cp.x - r - 24;
    if (ch > 0 && ly - r - 6 < 0) ly = cp.y + r + 24;
    if (cw > r * 2 + 12) lx = Math.max(r + 6, Math.min(cw - r - 6, lx));
    if (ch > r * 2 + 12) ly = Math.max(r + 6, Math.min(ch - r - 6, ly));

    ctx.save();
    ctx.beginPath();
    ctx.arc(lx, ly, r, 0, Math.PI * 2);
    ctx.fillStyle = "#090d16";
    ctx.fill();

    if (typeof ctx.clip === "function") {
      ctx.clip();
    }

    const video = (dragState && dragState.video) || options.video || null;
    const vw = video ? Number(video.videoWidth) : 0;
    const vh = video ? Number(video.videoHeight) : 0;
    const videoReady =
      Boolean(video) &&
      Number.isFinite(vw) &&
      vw > 0 &&
      Number.isFinite(vh) &&
      vh > 0 &&
      (video.readyState === undefined || Number(video.readyState) >= 2) &&
      typeof ctx.drawImage === "function";

    if (videoReady) {
      const displayScale =
        (dragState && dragState.displayRect && dragState.displayRect.scale > 0 && dragState.displayRect.scale) ||
        (options.displayRect && options.displayRect.scale > 0 && options.displayRect.scale) ||
        (cw > 0 ? cw / vw : 1);
      const srcHalf = Math.max(8, r / (LOUPE_ZOOM * displayScale));
      const sx = videoPt.x - srcHalf;
      const sy = videoPt.y - srcHalf;
      const sw = srcHalf * 2;
      const sh = srcHalf * 2;

      const clipLeft = Math.max(0, sx);
      const clipTop = Math.max(0, sy);
      const clipRight = Math.min(vw, sx + sw);
      const clipBottom = Math.min(vh, sy + sh);
      const cwSrc = clipRight - clipLeft;
      const chSrc = clipBottom - clipTop;

      if (cwSrc > 0 && chSrc > 0) {
        const destScale = (r * 2) / sw;
        const dx = lx - r + (clipLeft - sx) * destScale;
        const dy = ly - r + (clipTop - sy) * destScale;
        try {
          ctx.drawImage(video, clipLeft, clipTop, cwSrc, chSrc, dx, dy, cwSrc * destScale, chSrc * destScale);
        } catch (_err) {
          // Ignore transient video frame draw errors cleanly
        }
      }
    }

    // Crosshair inside loupe
    const gap = 5;
    for (const [col, w] of [
      ["rgba(9, 13, 22, 0.85)", 3],
      ["#facc15", 1.4],
    ]) {
      ctx.strokeStyle = col;
      ctx.lineWidth = w;
      ctx.beginPath();
      ctx.moveTo(lx - r, ly);
      ctx.lineTo(lx - gap, ly);
      ctx.moveTo(lx + gap, ly);
      ctx.lineTo(lx + r, ly);
      ctx.moveTo(lx, ly - r);
      ctx.lineTo(lx, ly - gap);
      ctx.moveTo(lx, ly + gap);
      ctx.lineTo(lx, ly + r);
      ctx.stroke();
    }

    if (typeof ctx.fillText === "function") {
      ctx.font = "600 10px system-ui, -apple-system, sans-serif";
      ctx.fillStyle = "rgba(9, 13, 22, 0.78)";
      ctx.fillRect(lx - 14, ly + r - 17, 28, 14);
      ctx.fillStyle = "#facc15";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(`${LOUPE_ZOOM}×`, lx, ly + r - 10);
    }

    ctx.restore();

    // Outer loupe rim
    ctx.save();
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(lx, ly, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  function drawPlacementGuides(ctx, state, mapPt) {
    const hover = state.hoverPt ? mapPt(state.hoverPt) : null;
    if (state.phase === "place") {
      const nl = state.landmarks.get("net_left_top");
      const nr = state.landmarks.get("net_right_top");
      if (nl && !nr && hover) {
        strokeStyledSegment(ctx, mapPt(nl), hover, "#facc15", 2, [6, 4]);
      } else if (nl && nr) {
        const floorKeys = ["center_left", "center_right", "attack_right", "attack_left"];
        const placedFloor = floorKeys.map((k) => state.landmarks.get(k)).filter(Boolean).map(mapPt);
        if (placedFloor.length > 0) {
          ctx.save();
          if (typeof ctx.setLineDash === "function") ctx.setLineDash([5, 4]);
          ctx.strokeStyle = "rgba(250, 204, 21, 0.85)";
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.moveTo(placedFloor[0].x, placedFloor[0].y);
          for (let i = 1; i < placedFloor.length; i++) {
            ctx.lineTo(placedFloor[i].x, placedFloor[i].y);
          }
          if (hover) {
            ctx.lineTo(hover.x, hover.y);
            if (placedFloor.length === 3) ctx.lineTo(placedFloor[0].x, placedFloor[0].y);
          }
          ctx.stroke();
          ctx.restore();
        }
      }
    }

    if (hover && (state.phase === "place" || state.activeOptionalKey)) {
      ctx.save();
      ctx.strokeStyle = "rgba(250, 204, 21, 0.9)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(hover.x, hover.y, 8, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }

  function drawCalibrationHandles(ctx, state, toCanvasPt, dragState = null, options = {}) {
    if (!ctx || !state) return;
    const mapPt = typeof toCanvasPt === "function" ? toCanvasPt : (p) => p;
    const canvasW = Number.isFinite(options.canvasWidth)
      ? options.canvasWidth
      : ctx.canvas && Number.isFinite(ctx.canvas.clientWidth)
        ? ctx.canvas.clientWidth
        : 0;

    drawPlacementGuides(ctx, state, mapPt);

    const activeKey = dragState && dragState.key ? dragState.key : null;
    const hoverKey = dragState && dragState.hoverKey ? dragState.hoverKey : null;
    const orderedKeys = [];
    for (const def of [...REQUIRED_LANDMARKS, ...OPTIONAL_LANDMARKS]) {
      if (state.landmarks.has(def.key)) orderedKeys.push(def.key);
    }
    for (const key of state.landmarks.keys()) {
      if (!orderedKeys.includes(key)) orderedKeys.push(key);
    }

    orderedKeys.forEach((key) => {
      const pt = state.landmarks.get(key);
      if (!pt || !Number.isFinite(pt.x) || !Number.isFinite(pt.y)) return;
      const cp = mapPt(pt);
      if (!cp || !Number.isFinite(cp.x) || !Number.isFinite(cp.y)) return;

      const isActive = activeKey === key || hoverKey === key;
      const isOptional = OPTIONAL_KEY_SET.has(key);
      const isNet = key === "net_left_top" || key === "net_right_top";
      const fill = isActive ? "#facc15" : isOptional ? "#a78bfa" : isNet ? "#4ade80" : "#38bdf8";
      const radius = isActive ? 8 : 6.5;

      ctx.save();
      ctx.fillStyle = "#090d16";
      ctx.beginPath();
      ctx.arc(cp.x, cp.y, radius + 2, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.arc(cp.x, cp.y, radius, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "#090d16";
      ctx.beginPath();
      ctx.arc(cp.x, cp.y, 2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      const def = LANDMARK_DEF_BY_KEY.get(key);
      const label = def ? def.shortLabel : key;
      drawHandleLabel(ctx, label, cp.x, cp.y, canvasW);
    });

    if (dragState && dragState.key && (dragState.active !== false)) {
      const pt = dragState.videoPt || state.landmarks.get(dragState.key);
      if (pt) {
        const cp = mapPt(pt);
        drawLoupe(ctx, pt, cp, dragState, options);
      }
    }
  }

  function mountCameraCalibrationController(opts = {}) {
    const player = opts.player || opts.mediaPlayer || null;
    const canvas = opts.canvas || (player && player.canvas) || null;
    const documentObj = opts.document || (typeof document !== "undefined" ? document : null);
    const fetchFn = opts.fetchImpl || opts.fetch || (typeof fetch === "function" ? fetch.bind(globalThis) : null);
    const postJsonFn = typeof opts.postJson === "function" ? opts.postJson : null;
    const setTimeoutFn = opts.setTimeoutFn || (typeof setTimeout === "function" ? setTimeout : null);
    const clearTimeoutFn = opts.clearTimeoutFn || (typeof clearTimeout === "function" ? clearTimeout : null);
    const nowFn = opts.nowFn || (() => Date.now());
    const throttleMs = Number.isFinite(Number(opts.throttleMs)) ? Math.max(0, Number(opts.throttleMs)) : DEFAULT_THROTTLE_MS;
    const hitRadiusPx = Number.isFinite(Number(opts.hitRadiusPx)) ? Math.max(1, Number(opts.hitRadiusPx)) : DEFAULT_HIT_RADIUS_PX;

    let sessionId = opts.sessionId || null;
    let active = opts.autoOpen !== false;
    let sessionEpoch = 1;
    let state = createCalibrationState(
      opts.existingCalibration || opts.existingCal || null,
      opts.existingWireframe || null
    );
    if (!opts.existingCalibration && !opts.existingCal && Number.isFinite(Number(opts.netHeightM))) {
      state.netHeightM = Number(opts.netHeightM);
    }

    let dragState = null;
    let hoverKey = null;
    let pendingPlace = null;
    let suppressNextClick = false;
    let previewTimer = null;
    let lastPreviewSentAt = 0;
    let lastDispatchedSeq = 0;
    const undoStack = [];

    function getSessionId() {
      if (typeof opts.getSessionId === "function") return opts.getSessionId();
      if (player && typeof player.getSessionId === "function") return sessionId || player.getSessionId();
      return sessionId;
    }

    function getVideo() {
      return opts.video || (player && player.video) || null;
    }

    function getDisplayRect() {
      if (typeof opts.getVideoDisplayRect === "function") return opts.getVideoDisplayRect();
      if (player && typeof player.getVideoDisplayRect === "function") return player.getVideoDisplayRect();
      return null;
    }

    function mapToCanvas(pt) {
      if (typeof opts.toCanvasPt === "function") return opts.toCanvasPt(pt);
      if (player && typeof player.toCanvasPt === "function") return player.toCanvasPt(pt);
      return { x: pt.x, y: pt.y };
    }

    function mapToVideo(clientX, clientY) {
      if (typeof opts.toVideoPt === "function") return opts.toVideoPt(clientX, clientY);
      if (player && typeof player.toVideoPt === "function") return player.toVideoPt(clientX, clientY);
      if (canvas && typeof canvas.getBoundingClientRect === "function") {
        const rect = canvas.getBoundingClientRect();
        return { x: clientX - rect.left, y: clientY - rect.top };
      }
      return { x: clientX, y: clientY };
    }

    function clientToCanvasPt(clientX, clientY) {
      if (canvas && typeof canvas.getBoundingClientRect === "function") {
        const rect = canvas.getBoundingClientRect();
        return { x: clientX - rect.left, y: clientY - rect.top };
      }
      return { x: clientX, y: clientY };
    }

    function setCanvasInteractive(enabled) {
      if (typeof opts.setCanvasInteractive === "function") {
        opts.setCanvasInteractive(enabled);
      } else if (player && typeof player.setCanvasInteractive === "function") {
        player.setCanvasInteractive(enabled);
      } else if (canvas && canvas.classList) {
        canvas.classList.toggle("interactive", Boolean(enabled));
      }
    }

    function setCursor(value) {
      if (canvas && canvas.style) {
        canvas.style.cursor = value;
      }
    }

    function requestRender() {
      if (typeof opts.onRequestRender === "function") opts.onRequestRender();
      else if (typeof opts.requestRender === "function") opts.requestRender();
      else if (player && typeof player.requestRender === "function") player.requestRender();
    }

    function notifyStateChange() {
      if (typeof opts.onStateChange === "function") {
        opts.onStateChange(state, controller);
      }
    }

    function clearPreviewTimer() {
      if (previewTimer !== null) {
        if (clearTimeoutFn) clearTimeoutFn(previewTimer);
        previewTimer = null;
      }
    }

    function pushUndoSnapshot() {
      undoStack.push({
        landmarks: cloneLandmarksMap(state.landmarks),
        phase: state.phase,
        netHeightM: state.netHeightM,
      });
    }

    function getCsrfToken() {
      if (typeof opts.getCsrfToken === "function") return opts.getCsrfToken();
      return opts.csrfToken || null;
    }

    function formatApiErrorDetail(detail, status) {
      if (typeof detail === "string" && detail.trim()) {
        return detail;
      }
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
      return `Request failed (${status})`;
    }

    async function callApi(url, body) {
      if (postJsonFn) {
        return postJsonFn(url, body);
      }
      if (!fetchFn) {
        throw new Error("No fetch implementation available.");
      }
      const headers = { "Content-Type": "application/json" };
      const token = getCsrfToken();
      if (token) headers["X-CSRF-Token"] = token;

      const res = await fetchFn(url, {
        method: "POST",
        credentials: "same-origin",
        headers,
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(formatApiErrorDetail(errBody.detail, res.status));
      }
      return res.json();
    }

    async function sendPreviewRequest(reqSeq) {
      const sid = getSessionId();
      if (!sid || (!postJsonFn && !fetchFn)) return null;
      const reqEpoch = sessionEpoch;
      const targetState = state;
      const payload = {
        landmarks: serializeLandmarks(targetState.landmarks),
        net_height_m: targetState.netHeightM,
      };
      try {
        const data = await callApi(`/api/sessions/${encodeURIComponent(sid)}/camera-calibration/preview`, payload);
        if (!active || reqEpoch !== sessionEpoch || state !== targetState) return null;
        if (applyPreviewResponse(targetState, reqSeq, data)) {
          notifyStateChange();
          requestRender();
        }
        return data;
      } catch (err) {
        if (!active || reqEpoch !== sessionEpoch || state !== targetState) return null;
        const msg = (err && err.message) || "Invalid camera calibration landmarks.";
        if (applyPreviewResponse(targetState, reqSeq, { error: msg })) {
          notifyStateChange();
          requestRender();
        }
        return null;
      }
    }

    function dispatchPreviewNow() {
      clearPreviewTimer();
      if (!hasAllRequiredLandmarks(state)) return Promise.resolve(null);
      if (state.seq <= lastDispatchedSeq) {
        state.seq += 1;
      }
      const reqSeq = state.seq;
      lastDispatchedSeq = reqSeq;
      lastPreviewSentAt = nowFn();
      return sendPreviewRequest(reqSeq);
    }

    function scheduleThrottledPreview() {
      if (!hasAllRequiredLandmarks(state)) return;
      const elapsed = nowFn() - lastPreviewSentAt;
      if ((elapsed >= throttleMs && previewTimer === null) || !setTimeoutFn) {
        void dispatchPreviewNow();
        return;
      }
      if (previewTimer === null) {
        const delay = Math.max(0, throttleMs - elapsed);
        previewTimer = setTimeoutFn(() => {
          previewTimer = null;
          if (!active || !hasAllRequiredLandmarks(state)) return;
          void dispatchPreviewNow();
        }, delay);
      }
    }

    function syncCursorForIdle() {
      if (!active) {
        setCursor("");
        return;
      }
      if (state.phase === "place" || state.activeOptionalKey) {
        setCursor("crosshair");
      } else if (hoverKey) {
        setCursor("grab");
      } else {
        setCursor("");
      }
    }

    function placePoint(videoPt) {
      if (!active || !videoPt || !Number.isFinite(videoPt.x) || !Number.isFinite(videoPt.y)) return false;

      if (state.phase === "place") {
        const nextDef = REQUIRED_LANDMARKS.find((d) => !state.landmarks.has(d.key));
        if (!nextDef) return false;
        pushUndoSnapshot();
        state.landmarks.set(nextDef.key, { x: videoPt.x, y: videoPt.y });
        state.error = null;
        if (hasAllRequiredLandmarks(state)) {
          state.phase = "adjust";
          state.previewDirty = true;
          state.seq += 1;
          syncCursorForIdle();
          notifyStateChange();
          requestRender();
          void dispatchPreviewNow();
        } else {
          notifyStateChange();
          requestRender();
        }
        return true;
      }

      if (state.phase === "adjust" && state.activeOptionalKey) {
        pushUndoSnapshot();
        state.landmarks.set(state.activeOptionalKey, { x: videoPt.x, y: videoPt.y });
        state.activeOptionalKey = null;
        state.previewDirty = true;
        state.seq += 1;
        syncCursorForIdle();
        notifyStateChange();
        requestRender();
        void dispatchPreviewNow();
        return true;
      }

      return false;
    }

    function handlePointerDown(ev) {
      if (!active) return;
      if (ev.button !== undefined && ev.button !== 0) return;
      suppressNextClick = false;

      const canvasPt = clientToCanvasPt(ev.clientX, ev.clientY);
      if (state.phase === "adjust" && !state.activeOptionalKey) {
        const hitKey = hitTestHandle(state.landmarks, canvasPt.x, canvasPt.y, hitRadiusPx, mapToCanvas);
        if (!hitKey) return;
        if (typeof ev.preventDefault === "function") ev.preventDefault();
        if (typeof ev.stopPropagation === "function") ev.stopPropagation();
        if (canvas && typeof canvas.setPointerCapture === "function" && ev.pointerId !== undefined) {
          try {
            canvas.setPointerCapture(ev.pointerId);
          } catch (_err) {
            // Ignore pointer capture failures in non-browser/synthetic environments
          }
        }
        const origPt = state.landmarks.get(hitKey);
        dragState = {
          active: true,
          key: hitKey,
          pointerId: ev.pointerId,
          videoPt: { x: origPt.x, y: origPt.y },
          startLandmarkPt: { x: origPt.x, y: origPt.y },
          preDragLandmarks: cloneLandmarksMap(state.landmarks),
          moved: false,
        };
        setCursor("grabbing");
        notifyStateChange();
        requestRender();
        return;
      }

      if (state.phase === "place" || state.activeOptionalKey) {
        if (typeof ev.preventDefault === "function") ev.preventDefault();
        pendingPlace = {
          pointerId: ev.pointerId,
          startX: canvasPt.x,
          startY: canvasPt.y,
        };
      }
    }

    function handlePointerMove(ev) {
      if (!active) return;
      const canvasPt = clientToCanvasPt(ev.clientX, ev.clientY);
      const videoPt = mapToVideo(ev.clientX, ev.clientY);

      if (dragState && dragState.active) {
        if (
          dragState.pointerId !== undefined &&
          ev.pointerId !== undefined &&
          ev.pointerId !== dragState.pointerId
        ) {
          return;
        }
        if (!videoPt || !Number.isFinite(videoPt.x) || !Number.isFinite(videoPt.y)) return;
        dragState.videoPt = { x: videoPt.x, y: videoPt.y };
        dragState.moved = true;
        state.landmarks.set(dragState.key, { x: videoPt.x, y: videoPt.y });
        state.seq += 1;
        state.previewDirty = true;
        scheduleThrottledPreview();
        notifyStateChange();
        requestRender();
        return;
      }

      state.hoverPt = videoPt;
      if (state.phase === "adjust" && !state.activeOptionalKey) {
        const nextHover = hitTestHandle(state.landmarks, canvasPt.x, canvasPt.y, hitRadiusPx, mapToCanvas);
        if (nextHover !== hoverKey) {
          hoverKey = nextHover;
          syncCursorForIdle();
          requestRender();
        }
      } else {
        syncCursorForIdle();
        requestRender();
      }
    }

    function finishDrag(cancelled) {
      const currentDrag = dragState;
      dragState = null;
      if (!currentDrag) return;
      if (canvas && typeof canvas.releasePointerCapture === "function" && currentDrag.pointerId !== undefined) {
        try {
          canvas.releasePointerCapture(currentDrag.pointerId);
        } catch (_err) {
          // Ignore if capture is not active
        }
      }

      if (cancelled) {
        clearPreviewTimer();
        if (currentDrag.moved && currentDrag.startLandmarkPt) {
          state.landmarks.set(currentDrag.key, { ...currentDrag.startLandmarkPt });
          state.seq += 1;
          state.previewDirty = true;
          void dispatchPreviewNow();
        }
      } else if (currentDrag.moved) {
        undoStack.push({
          landmarks: currentDrag.preDragLandmarks,
          phase: state.phase,
          netHeightM: state.netHeightM,
        });
        if (previewTimer !== null || (state.previewDirty && state.seq > lastDispatchedSeq)) {
          void dispatchPreviewNow();
        }
      }

      suppressNextClick = true;
      syncCursorForIdle();
      notifyStateChange();
      requestRender();
    }

    function handlePointerUp(ev) {
      if (!active) return;
      if (dragState && dragState.active) {
        if (
          dragState.pointerId !== undefined &&
          ev.pointerId !== undefined &&
          ev.pointerId !== dragState.pointerId
        ) {
          return;
        }
        finishDrag(false);
        return;
      }

      if (pendingPlace) {
        const place = pendingPlace;
        pendingPlace = null;
        if (
          place.pointerId !== undefined &&
          ev.pointerId !== undefined &&
          ev.pointerId !== place.pointerId
        ) {
          return;
        }
        const canvasPt = clientToCanvasPt(ev.clientX, ev.clientY);
        const dist = Math.hypot(canvasPt.x - place.startX, canvasPt.y - place.startY);
        if (dist <= PLACE_MOVE_TOLERANCE_PX || state.phase === "place" || state.activeOptionalKey) {
          const videoPt = mapToVideo(ev.clientX, ev.clientY);
          suppressNextClick = true;
          placePoint(videoPt);
        }
      }
    }

    function handlePointerCancel(_ev) {
      if (!active) return;
      pendingPlace = null;
      if (dragState && dragState.active) {
        finishDrag(true);
      }
    }

    function handleClick(ev) {
      if (!active) return;
      if (suppressNextClick) {
        suppressNextClick = false;
        return;
      }
      if (state.phase === "place" || state.activeOptionalKey) {
        const videoPt = mapToVideo(ev.clientX, ev.clientY);
        placePoint(videoPt);
      }
    }

    function handleMouseLeave() {
      if (!active) return;
      if (state.hoverPt || hoverKey) {
        state.hoverPt = null;
        hoverKey = null;
        syncCursorForIdle();
        requestRender();
      }
    }

    function removeOptionalLandmark(key) {
      if (!OPTIONAL_KEY_SET.has(key) || !state.landmarks.has(key)) return false;
      pushUndoSnapshot();
      state.landmarks.delete(key);
      if (state.activeOptionalKey === key) state.activeOptionalKey = null;
      state.seq += 1;
      state.previewDirty = true;
      notifyStateChange();
      requestRender();
      if (state.phase === "adjust" && hasAllRequiredLandmarks(state)) {
        void dispatchPreviewNow();
      }
      return true;
    }

    function handleContextMenu(ev) {
      if (!active || state.phase !== "adjust") return;
      const canvasPt = clientToCanvasPt(ev.clientX, ev.clientY);
      const hitKey = hitTestHandle(state.landmarks, canvasPt.x, canvasPt.y, hitRadiusPx, mapToCanvas);
      if (!hitKey || !OPTIONAL_KEY_SET.has(hitKey)) return;
      if (typeof ev.preventDefault === "function") ev.preventDefault();
      if (typeof ev.stopPropagation === "function") ev.stopPropagation();
      removeOptionalLandmark(hitKey);
    }

    function handleKeyDown(ev) {
      if (!active) return false;
      if (documentObj && typeof documentObj.querySelector === "function" && documentObj.querySelector("dialog[open]")) {
        return false;
      }
      if (ev && ev.code === "Escape") {
        if (typeof ev.preventDefault === "function") ev.preventDefault();
        if (state.activeOptionalKey) {
          state.activeOptionalKey = null;
          syncCursorForIdle();
          notifyStateChange();
          requestRender();
          return true;
        }
        cancel();
        return true;
      }
      return false;
    }

    function startOptionalLandmark(key) {
      if (!active || state.phase !== "adjust" || !OPTIONAL_KEY_SET.has(key)) return false;
      state.activeOptionalKey = state.activeOptionalKey === key ? null : key;
      syncCursorForIdle();
      notifyStateChange();
      requestRender();
      return true;
    }

    function toggleOptionalLandmark(key) {
      if (!active || state.phase !== "adjust" || !OPTIONAL_KEY_SET.has(key)) return false;
      if (state.landmarks.has(key)) {
        return removeOptionalLandmark(key);
      }
      return startOptionalLandmark(key);
    }

    function setNetHeight(netHeightM) {
      if (netHeightM === "" || netHeightM === null || netHeightM === undefined) {
        return Promise.resolve(null);
      }
      const nextHeight = Number(netHeightM);
      if (!Number.isFinite(nextHeight) || nextHeight <= 0) return Promise.resolve(null);
      if (Math.abs(nextHeight - state.netHeightM) < 1e-6 && !state.previewDirty) {
        return Promise.resolve(null);
      }
      state.netHeightM = nextHeight;
      if (state.phase === "adjust" && hasAllRequiredLandmarks(state)) {
        clearPreviewTimer();
        state.seq += 1;
        state.previewDirty = true;
        notifyStateChange();
        requestRender();
        return dispatchPreviewNow();
      }
      notifyStateChange();
      requestRender();
      return Promise.resolve(null);
    }

    function undo() {
      if (!active) return false;
      if (state.activeOptionalKey) {
        state.activeOptionalKey = null;
        syncCursorForIdle();
        notifyStateChange();
        requestRender();
        return true;
      }
      if (undoStack.length === 0) return false;

      const snap = undoStack.pop();
      clearPreviewTimer();
      state.landmarks = cloneLandmarksMap(snap.landmarks);
      state.phase = snap.phase;
      state.netHeightM = snap.netHeightM;
      state.seq += 1;
      state.error = null;

      if (state.phase === "place") {
        state.latestAppliedSeq = state.seq;
        lastDispatchedSeq = state.seq;
        state.wireframe = null;
        state.previewCal = null;
        state.quality = null;
        state.previewDirty = false;
        syncCursorForIdle();
        notifyStateChange();
        requestRender();
      } else {
        state.previewDirty = true;
        syncCursorForIdle();
        notifyStateChange();
        requestRender();
        void dispatchPreviewNow();
      }
      return true;
    }

    function reset() {
      clearPreviewTimer();
      sessionEpoch += 1;
      undoStack.length = 0;
      dragState = null;
      hoverKey = null;
      pendingPlace = null;
      suppressNextClick = false;
      state.landmarks = new Map();
      state.phase = "place";
      state.activeOptionalKey = null;
      state.wireframe = null;
      state.previewCal = null;
      state.quality = null;
      state.error = null;
      state.previewDirty = false;
      state.seq += 1;
      state.latestAppliedSeq = state.seq;
      lastDispatchedSeq = state.seq;
      syncCursorForIdle();
      notifyStateChange();
      requestRender();
    }

    async function save() {
      if (!active || state.saving) return null;
      if (state.phase !== "adjust" || !hasAllRequiredLandmarks(state)) {
        state.error = "Place all 6 required landmarks before saving.";
        notifyStateChange();
        return null;
      }
      const sid = getSessionId();
      if (!sid) {
        state.error = "No active video session to calibrate.";
        notifyStateChange();
        return null;
      }

      clearPreviewTimer();
      const reqEpoch = sessionEpoch;
      const targetState = state;
      targetState.saving = true;
      targetState.error = null;
      notifyStateChange();

      const payloadBody = {
        landmarks: serializeLandmarks(targetState.landmarks),
        net_height_m: targetState.netHeightM,
      };
      try {
        const result = await callApi(`/api/sessions/${encodeURIComponent(sid)}/camera-calibration`, payloadBody);
        targetState.saving = false;
        if (!active || reqEpoch !== sessionEpoch || state !== targetState) {
          return null;
        }
        targetState.error = null;
        targetState.previewDirty = false;
        if (result && result.session && result.session.camera_calibration) {
          targetState.previewCal = result.session.camera_calibration;
        }
        if (result && result.wireframe) targetState.wireframe = result.wireframe;
        if (result && result.quality) targetState.quality = result.quality;
        active = false;
        dragState = null;
        hoverKey = null;
        setCursor("");
        setCanvasInteractive(false);
        notifyStateChange();
        if (typeof opts.onSave === "function") opts.onSave(result);
        requestRender();
        return result;
      } catch (err) {
        targetState.saving = false;
        if (!active || reqEpoch !== sessionEpoch || state !== targetState) {
          return null;
        }
        const msg = (err && err.message) || "Failed to save camera calibration.";
        targetState.error = msg;
        notifyStateChange();
        if (typeof opts.onError === "function") opts.onError(msg);
        return null;
      }
    }

    function cancel() {
      clearPreviewTimer();
      sessionEpoch += 1;
      dragState = null;
      hoverKey = null;
      pendingPlace = null;
      suppressNextClick = false;
      active = false;
      state.seq += 1;
      state.latestAppliedSeq = state.seq;
      lastDispatchedSeq = state.seq;
      state.activeOptionalKey = null;
      state.hoverPt = null;
      setCursor("");
      setCanvasInteractive(false);
      notifyStateChange();
      if (typeof opts.onCancel === "function") opts.onCancel();
      requestRender();
    }

    function open(openOpts = {}) {
      clearPreviewTimer();
      sessionEpoch += 1;
      undoStack.length = 0;
      dragState = null;
      hoverKey = null;
      pendingPlace = null;
      suppressNextClick = false;
      if (openOpts.sessionId !== undefined) sessionId = openOpts.sessionId;
      state = createCalibrationState(
        openOpts.existingCalibration !== undefined ? openOpts.existingCalibration : null,
        openOpts.existingWireframe !== undefined ? openOpts.existingWireframe : null
      );
      if (
        (!openOpts.existingCalibration || openOpts.existingCalibration.is_calibrated === false) &&
        Number.isFinite(Number(openOpts.netHeightM))
      ) {
        state.netHeightM = Number(openOpts.netHeightM);
      }
      active = true;
      lastDispatchedSeq = state.seq;
      setCanvasInteractive(true);
      syncCursorForIdle();
      notifyStateChange();
      requestRender();
      if (state.phase === "adjust" && !state.wireframe && openOpts.fetchPreviewOnOpen) {
        void dispatchPreviewNow();
      }
    }

    function getStepInfo() {
      const placedRequired = REQUIRED_LANDMARKS.filter((d) => state.landmarks.has(d.key)).length;
      const nextDef = REQUIRED_LANDMARKS.find((d) => !state.landmarks.has(d.key)) || null;
      const optDef = state.activeOptionalKey ? LANDMARK_DEF_BY_KEY.get(state.activeOptionalKey) : null;
      let prompt = "";
      if (state.phase === "place" && nextDef) {
        prompt = `Step ${placedRequired + 1}/${REQUIRED_LANDMARKS.length}: ${nextDef.prompt}`;
      } else if (optDef) {
        prompt = `${optDef.prompt} (Esc to cancel)`;
      } else {
        prompt = "Drag any handle to refine alignment, then Save Calibration.";
      }
      return {
        phase: state.phase,
        stepIndex: placedRequired,
        totalRequired: REQUIRED_LANDMARKS.length,
        currentLandmarkDef: optDef || nextDef,
        prompt,
        canUndo: Boolean(state.activeOptionalKey || undoStack.length > 0),
        canReset: state.landmarks.size > 0,
        canSave: state.phase === "adjust" && hasAllRequiredLandmarks(state) && !state.saving && !state.error,
        isValid: hasAllRequiredLandmarks(state) && !state.error,
      };
    }

    function renderOverlay(ctx, renderOpts = {}) {
      if (!active || !ctx) return;
      const displayRect = renderOpts.displayRect || getDisplayRect();
      const canvasW =
        Number.isFinite(renderOpts.canvasWidth)
          ? renderOpts.canvasWidth
          : canvas && Number.isFinite(canvas.clientWidth)
            ? canvas.clientWidth
            : 0;
      const canvasH =
        Number.isFinite(renderOpts.canvasHeight)
          ? renderOpts.canvasHeight
          : canvas && Number.isFinite(canvas.clientHeight)
            ? canvas.clientHeight
            : 0;

      if (state.wireframe) {
        drawWireframeOverlay(ctx, state.wireframe, mapToCanvas);
      }
      const handleDrag = dragState
        ? { ...dragState, hoverKey }
        : hoverKey
          ? { active: false, key: null, hoverKey }
          : null;
      drawCalibrationHandles(ctx, state, mapToCanvas, handleDrag, {
        video: getVideo(),
        displayRect,
        canvasWidth: canvasW,
        canvasHeight: canvasH,
      });
    }

    const canvasListeners = [
      ["pointerdown", handlePointerDown],
      ["pointermove", handlePointerMove],
      ["pointerup", handlePointerUp],
      ["pointercancel", handlePointerCancel],
      ["mouseleave", handleMouseLeave],
      ["contextmenu", handleContextMenu],
      ["click", handleClick],
    ];

    if (opts.bindCanvasEvents !== false && canvas && typeof canvas.addEventListener === "function") {
      for (const [evt, fn] of canvasListeners) {
        canvas.addEventListener(evt, fn);
      }
    }
    if (opts.bindKeyEvents !== false && documentObj && typeof documentObj.addEventListener === "function") {
      documentObj.addEventListener("keydown", handleKeyDown);
    }

    if (active) {
      setCanvasInteractive(true);
      syncCursorForIdle();
      if (state.phase === "adjust" && !state.wireframe && opts.fetchPreviewOnOpen) {
        void dispatchPreviewNow();
      }
    }

    function destroy() {
      clearPreviewTimer();
      sessionEpoch += 1;
      active = false;
      dragState = null;
      hoverKey = null;
      pendingPlace = null;
      suppressNextClick = false;
      setCursor("");
      setCanvasInteractive(false);
      if (opts.bindCanvasEvents !== false && canvas && typeof canvas.removeEventListener === "function") {
        for (const [evt, fn] of canvasListeners) {
          canvas.removeEventListener(evt, fn);
        }
      }
      if (opts.bindKeyEvents !== false && documentObj && typeof documentObj.removeEventListener === "function") {
        documentObj.removeEventListener("keydown", handleKeyDown);
      }
    }

    const controller = {
      get state() {
        return state;
      },
      getState: () => state,
      isActive: () => active,
      getDragState: () => (dragState ? { ...dragState } : null),
      getStepInfo,
      open,
      cancel,
      destroy,
      undo,
      canUndo: () => Boolean(state.activeOptionalKey || undoStack.length > 0),
      reset,
      save,
      setNetHeight,
      placePoint,
      startOptionalLandmark,
      toggleOptionalLandmark,
      removeOptionalLandmark,
      flushPreview: () => dispatchPreviewNow(),
      renderOverlay,
      handlePointerDown,
      handlePointerMove,
      handlePointerUp,
      handlePointerCancel,
      handleContextMenu,
      handleClick,
      handleKeyDown,
    };

    return controller;
  }

  const api = {
    REQUIRED_LANDMARKS,
    OPTIONAL_LANDMARKS,
    calibrationQuality,
    formatCalibrationBadge,
    formatCameraPose,
    createCalibrationState,
    applyPreviewResponse,
    hitTestHandle,
    drawWireframeOverlay,
    drawCalibrationHandles,
    mountCameraCalibrationController,
  };

  if (typeof window !== "undefined") {
    window.VBallCameraCalibration = api;
  }
  if (typeof globalThis !== "undefined") {
    globalThis.VBallCameraCalibration = api;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})();
