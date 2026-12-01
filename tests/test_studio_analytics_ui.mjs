import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const APP_PATH = path.resolve(import.meta.dirname, "..", "src", "vball_analyser", "static", "app.js");
const CAL_PATH = path.resolve(import.meta.dirname, "..", "src", "vball_analyser", "static", "camera_calibration.js");
const SERVE_TAB_PATH = path.resolve(import.meta.dirname, "..", "src", "vball_analyser", "static", "serve_tab.js");

function makeClassList(initial = []) {
  const set = new Set(initial);
  return {
    add: (...cls) => cls.forEach((c) => set.add(c)),
    remove: (...cls) => cls.forEach((c) => set.delete(c)),
    toggle: (c, force) => {
      const on = force === undefined ? !set.has(c) : Boolean(force);
      if (on) set.add(c);
      else set.delete(c);
      return on;
    },
    contains: (c) => set.has(c),
  };
}

function findAll(root, pred, out = []) {
  for (const c of root.children) {
    if (pred(c)) out.push(c);
    findAll(c, pred, out);
  }
  return out;
}

// Supports the selector forms app.js uses: [attr], [attr="v"], .class
function matcher(sel) {
  let m = /^\[([\w-]+)(?:="([^"]*)")?\]$/.exec(sel);
  if (m) return (n) => n.getAttribute(m[1]) !== null && (m[2] === undefined || n.getAttribute(m[1]) === m[2]);
  m = /^\.([\w-]+)$/.exec(sel);
  if (m) return (n) => String(n.className).split(/\s+/).includes(m[1]) || n.classList.contains(m[1]);
  throw new Error(`unsupported selector ${sel}`);
}

let doc = null;

function makeEl(tag, { id = "", classes = [], attrs = {} } = {}) {
  const listeners = new Map();
  const attributes = new Map(Object.entries(attrs));
  return {
    tagName: tag.toUpperCase(),
    id,
    classList: makeClassList(classes),
    children: [],
    parentNode: null,
    parentElement: null,
    style: {},
    dataset: {},
    className: "",
    textContent: "",
    value: "",
    title: "",
    disabled: false,
    setAttribute(k, v) { attributes.set(k, String(v)); },
    getAttribute(k) { return attributes.has(k) ? attributes.get(k) : null; },
    removeAttribute(k) { attributes.delete(k); },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    async dispatch(type, ev = {}) {
      const full = { preventDefault() {}, stopPropagation() {}, target: this, ...ev };
      for (const fn of listeners.get(type) || []) await fn(full);
    },
    appendChild(child) {
      child.parentNode = this;
      child.parentElement = this;
      this.children.push(child);
      return child;
    },
    replaceChildren(...kids) {
      this.children = [];
      kids.forEach((k) => this.appendChild(k));
    },
    querySelectorAll(sel) { return findAll(this, matcher(sel)); },
    querySelector(sel) { return findAll(this, matcher(sel))[0] || null; },
    focus() { doc.activeElement = this; },
  };
}

function allText(root) {
  return [root.textContent, ...findAll(root, () => true).map((n) => n.textContent)].join(" | ");
}

const flush = async () => {
  for (let i = 0; i < 10; i++) await new Promise((r) => setImmediate(r));
};

function zone(name, count, pct, tempo, tempoStd, peak, peakStd, pin, pinStd) {
  return {
    zone: name, count, pct,
    tempo_mean_s: tempo, tempo_std_s: tempoStd,
    peak_height_mean_cm: peak, peak_height_std_cm: peakStd,
    pin_distance_mean_m: pin, pin_distance_std_m: pinStd,
  };
}

function blockStats(over = {}) {
  return {
    opposed_count: 0, unopposed_count: 1, zero_block_count: 0, single_block_count: 0,
    open_seam_count: 0, closed_block_count: 0, isolation_pct: null, closed_block_pct: null,
    avg_open_seam_cm: null, ...over,
  };
}

function bucket(prefix, over = {}) {
  return {
    play_count: 1, back_row_count: 0, back_row_pct: 0,
    zones: [
      zone(`${prefix}Zone 4 (Left)`, 2, 66.7, 0.52, 0.04, 61, 5, 0.9, 0.1),
      zone(`${prefix}Zone 3 (Middle)`, 1, 33.3, 0.31, null, 40, null, null, null),
      zone(`${prefix}Zone 2 (Right)`, 0, 0, null, null, null, null, null, null),
    ],
    block_stats: blockStats(),
    ...over,
  };
}

function makePlay(id, index, teamSide, attackZone) {
  return {
    play_id: id, index, start_time_s: index * 5, end_time_s: index * 5 + 3, start_frame: index * 150,
    attack_zone: attackZone, team_side: teamSide, team_side_manual: false,
    system_state: teamSide === "ours" ? "in_system" : null,
    pin_distance_m: teamSide === "ours" ? 0.9 : null,
    hitter_track_id: 1,
    set_trajectory: null,
    hitter_metrics: {
      contact_height_px: 20, contact_height_cm: 30, arm_extension_deg: 160, torso_tilt_deg: 12,
      jump_timing_label: "At Peak", is_back_row_approximate: false, dominant_hand: "right", contact_point: null,
    },
    block_summary: { blockers: [], seam_open: false, seam_gap_cm: null, seam_interval_x: null, block_state: "unopposed" },
    keyframes: [],
    tracks: [
      { track_id: 1, court_side: "attacking", frames: [{ frame_idx: 10, bbox: [100, 100, 140, 200], keypoints: [] }] },
      { track_id: 2, court_side: "blocking", frames: [{ frame_idx: 10, bbox: [105, 100, 145, 200], keypoints: [] }] },
    ],
  };
}

function makeBackend() {
  const session = {
    session_id: "s1",
    filename: "match.mp4",
    status: "ready",
    progress_pct: 100,
    session_mode: "drill",
    metadata: { width: 1280, height: 720, fps: 30 },
    calibration: { left_point: { x: 100, y: 200 }, right_point: { x: 1100, y: 200 }, net_height_m: 2.43, is_manual: true },
    plays: [makePlay("p1", 1, "ours", "Zone 4 (Left)"), makePlay("p2", 2, "opponent", "Opp Zone 2 (Right)")],
    summary: {
      session_mode: "drill",
      total_plays: 2, ours_count: 1, opponent_count: 1,
      in_system_count: 1, in_system_pct: 100,
      ours_all: bucket(""),
      ours_in_system: bucket(""),
      ours_out_of_system: bucket("", { play_count: 0 }),
      opponent: bucket("Opp ", {
        block_stats: blockStats({ opposed_count: 1, closed_block_count: 1, closed_block_pct: 100, avg_open_seam_cm: 27 }),
      }),
    },
  };
  const posts = [];
  const snapshot = () => JSON.parse(JSON.stringify(session));
  const fetchFake = async (url, opts = {}) => {
    if (url === "/api/csrf") return { ok: true, status: 200, json: async () => ({ csrf_token: "tok" }) };
    if (url === "/api/sessions") return { ok: true, status: 200, json: async () => [snapshot()] };
    if (opts.method === "POST") {
      const body = JSON.parse(opts.body);
      posts.push({ url, body });
      if (url.endsWith("/mode")) {
        session.session_mode = body.session_mode;
        session.summary.session_mode = body.session_mode;
      }
      const m = /\/plays\/([^/]+)\/side$/.exec(url);
      if (m) session.plays.find((p) => p.play_id === m[1]).team_side = body.team_side;
    }
    return { ok: true, status: 200, json: async () => snapshot() };
  };
  return { session, posts, fetchFake };
}

async function makeHarness(mutate = () => {}) {
  const backend = makeBackend();
  mutate(backend.session);
  const byId = new Map();
  const getEl = (id) => {
    if (!byId.has(id)) byId.set(id, makeEl("div", { id }));
    return byId.get(id);
  };
  const group = (id, attr, values) => {
    for (const v of values) getEl(id).appendChild(makeEl("button", { attrs: { [attr]: v } }));
  };
  group("studioModeGroup", "data-session-mode", ["drill", "match"]);
  group("playTeamFilterGroup", "data-team-filter", ["all", "ours", "opponent"]);
  group("studioSidebarViewGroup", "data-sidebar-view", ["play", "session"]);
  getEl("playTeamFilterGroup").classList.add("hidden");
  getEl("sessionSummaryContainer").classList.add("hidden");
  getEl("loadSessionModeSelect").value = "drill";

  doc = {
    activeElement: null,
    getElementById: getEl,
    createElement: (tag) => makeEl(tag),
    querySelectorAll: () => [],
  };
  const mp = {
    mountTo() {}, requestRender() {}, hasVideo: () => false, loadSession() {}, setCanvasInteractive() {},
    getSessionId: () => "s1", pause() {}, getCurrentFrame: () => 0, jumpToFrame() {}, getCurrentTime: () => 0,
    onRangesChange() {}, getRanges: () => [], confirmWholeVideo: async () => true,
  };
  const windowFake = { VBallMediaPlayer: { MediaPlayer: function MediaPlayer() { return mp; } } };
  const sandbox = {
    window: windowFake, document: doc, fetch: backend.fetchFake, console,
    setTimeout: () => 1, clearTimeout() {},
  };
  vm.runInNewContext(fs.readFileSync(APP_PATH, "utf-8"), sandbox, { filename: "app.js" });
  await flush();
  getEl("sessionSelect").value = "s1";
  await getEl("sessionSelect").dispatch("change");
  await flush();

  const btn = (groupId, attr, v) => getEl(groupId).children.find((b) => b.getAttribute(attr) === v);
  const playItems = () => getEl("playsList").children.filter((c) => c.className.includes("play-item"));
  return { backend, getEl, btn, playItems, sandbox };
}

test("Clicking Match POSTs session_mode and reveals the Ours | Opp filter", async () => {
  const h = await makeHarness((s) => { s.plays[1].team_side = "ours"; });
  assert.ok(h.getEl("playTeamFilterGroup").classList.contains("hidden"), "drill with only ours plays hides filter");
  assert.ok(h.btn("studioModeGroup", "data-session-mode", "drill").classList.contains("active"));

  await h.btn("studioModeGroup", "data-session-mode", "match").dispatch("click");
  await flush();
  const post = h.backend.posts.at(-1);
  assert.equal(post.url, "/api/sessions/s1/mode");
  assert.deepEqual(post.body, { session_mode: "match" });
  assert.ok(!h.getEl("playTeamFilterGroup").classList.contains("hidden"));
  assert.ok(h.btn("studioModeGroup", "data-session-mode", "match").classList.contains("active"));
  assert.equal(h.btn("studioModeGroup", "data-session-mode", "match").getAttribute("aria-pressed"), "true");
});

test("Opponent filter hides ours cards and moves the active play to a visible one", async () => {
  const h = await makeHarness();
  assert.ok(!h.getEl("playTeamFilterGroup").classList.contains("hidden"), "opponent plays reveal filter in drill");
  assert.equal(h.playItems().length, 2);
  assert.ok(allText(h.playItems()[0]).includes("Ours"));
  assert.ok(allText(h.playItems()[1]).includes("Opp"));

  await h.btn("playTeamFilterGroup", "data-team-filter", "opponent").dispatch("click");
  await flush();
  const items = h.playItems();
  assert.equal(items.length, 1);
  assert.ok(allText(items[0]).includes("Play #2"));
  assert.ok(items[0].className.includes("active"));
  assert.ok(h.btn("playTeamFilterGroup", "data-team-filter", "opponent").classList.contains("active"));
  const metrics = allText(h.getEl("metricsList"));
  assert.ok(metrics.includes("Our Block"), "opponent play labels block row Our Block");
  assert.ok(metrics.includes("Unopposed"));
  assert.ok(metrics.includes("Far-court est."));
  assert.ok(metrics.includes("Opponent"));
});

test("Swap Side POSTs team_side to the play side endpoint", async () => {
  const h = await makeHarness();
  await h.getEl("swapPlaySideBtn").dispatch("click");
  await flush();
  let post = h.backend.posts.at(-1);
  assert.equal(post.url, "/api/sessions/s1/plays/p1/side");
  assert.deepEqual(post.body, { team_side: "opponent" });

  await h.getEl("swapPlaySideBtn").dispatch("click");
  await flush();
  post = h.backend.posts.at(-1);
  assert.deepEqual(post.body, { team_side: "ours" });
  assert.ok(allText(h.getEl("metricsList")).includes("0.90 m from antenna"));
});

test("Session view renders set window and isolation, and match sub-views toggle cleanly", async () => {
  const h = await makeHarness();
  await h.btn("studioSidebarViewGroup", "data-sidebar-view", "session").dispatch("click");
  await flush();
  const container = h.getEl("sessionSummaryContainer");
  assert.ok(h.getEl("metricsList").classList.contains("hidden"));
  assert.ok(!container.classList.contains("hidden"));
  let txt = allText(container);
  for (const s of ["Z4", "Z3", "Z2", "0.52 ± 0.04 s", "0.31 s", "+61 ± 5 cm", "0.90 ± 0.10 m", "Setter Isolation", "Unopposed", "Our Reps"]) {
    assert.ok(txt.includes(s), `drill summary missing ${s}`);
  }
  assert.ok(!txt.includes("Our Offense"));

  await h.btn("studioModeGroup", "data-session-mode", "match").dispatch("click");
  await flush();
  txt = allText(container);
  assert.ok(txt.includes("Our Offense") && txt.includes("In-System") && txt.includes("Out-of-Sys"));
  assert.ok(txt.includes("In-System %"));

  const pill = (attr, v) => container.querySelector(`[${attr}="${v}"]`);
  await pill("data-summary-tab", "opponent").dispatch("click");
  txt = allText(container);
  assert.ok(txt.includes("Opp Z2") && txt.includes("Our Block Closure") && txt.includes("100%") && txt.includes("27 cm"));
  assert.ok(!txt.includes("Out-of-Sys"));
  assert.equal(h.sandbox.document.activeElement, pill("data-summary-tab", "opponent"), "focus restored to re-rendered pill");

  await pill("data-summary-tab", "ours").dispatch("click");
  await pill("data-ours-split", "out_of_system").dispatch("click");
  assert.ok(pill("data-ours-split", "out_of_system").classList.contains("active"));
  assert.equal(h.sandbox.document.activeElement, pill("data-ours-split", "out_of_system"));

  await h.btn("studioSidebarViewGroup", "data-sidebar-view", "play").dispatch("click");
  assert.ok(container.classList.contains("hidden"));
  assert.ok(!h.getEl("metricsList").classList.contains("hidden"));
});

test("findNearestAttackingTrackId targets the offense side of the play", async () => {
  const h = await makeHarness();
  const play = h.backend.session.plays[0];
  const pt = { x: 122, y: 150 };
  assert.equal(h.sandbox.findNearestAttackingTrackId({ ...play, team_side: "ours" }, pt, 10), 1);
  assert.equal(h.sandbox.findNearestAttackingTrackId({ ...play, team_side: "opponent" }, pt, 10), 2);
});

test("Unified camera calibration dock, mandatory gating, net height re-preview, and cross-tab save", async () => {
  const byId = new Map();
  const getEl = (id) => {
    if (!byId.has(id)) byId.set(id, makeEl("div", { id }));
    return byId.get(id);
  };
  const group = (id, attr, values) => {
    for (const v of values) getEl(id).appendChild(makeEl("button", { attrs: { [attr]: v } }));
  };
  group("studioModeGroup", "data-session-mode", ["drill", "match"]);
  group("playTeamFilterGroup", "data-team-filter", ["all", "ours", "opponent"]);
  group("studioSidebarViewGroup", "data-sidebar-view", ["play", "session"]);
  getEl("playTeamFilterGroup").classList.add("hidden");
  getEl("sessionSummaryContainer").classList.add("hidden");
  getEl("calibrationDock").classList.add("hidden");
  getEl("studioToggleCalOverlayBtn").classList.add("hidden");
  getEl("loadSessionModeSelect").value = "drill";
  getEl("netHeightSelect").value = "2.43";
  getEl("calDockNetHeightSelect").value = "2.43";

  const guideKeys = [
    "net_left_top", "net_right_top", "center_left", "center_right", "attack_right", "attack_left",
    "far_attack_left", "far_attack_right", "baseline_left", "baseline_right",
  ];
  for (const key of guideKeys) {
    getEl("calLandmarkGuide").appendChild(makeEl("circle", { classes: ["cal-guide-dot"], attrs: { "data-landmark-key": key } }));
  }

  const canvasListeners = new Map();
  const overlayCanvas = makeEl("canvas", { id: "overlayCanvas" });
  overlayCanvas.clientWidth = 960;
  overlayCanvas.clientHeight = 540;
  overlayCanvas.getBoundingClientRect = () => ({ left: 0, top: 0, width: 960, height: 540 });
  overlayCanvas.setPointerCapture = () => {};
  overlayCanvas.releasePointerCapture = () => {};
  const origAdd = overlayCanvas.addEventListener.bind(overlayCanvas);
  overlayCanvas.addEventListener = (t, fn) => {
    if (!canvasListeners.has(t)) canvasListeners.set(t, []);
    canvasListeners.get(t).push(fn);
    return origAdd(t, fn);
  };

  const docListeners = new Map();
  doc = {
    activeElement: null,
    getElementById: getEl,
    createElement: (tag) => makeEl(tag),
    querySelector: () => null,
    querySelectorAll: () => [],
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
    removeEventListener() {},
  };

  const session = {
    session_id: "s1",
    filename: "corner.mp4",
    status: "ready",
    progress_pct: 100,
    session_mode: "drill",
    metadata: { width: 1280, height: 720, fps: 30, duration_s: 12 },
    calibration: { left_point: { x: 100, y: 200 }, right_point: { x: 1100, y: 200 }, net_height_m: 2.43, is_manual: false },
    camera_calibration: null,
    plays: [],
    analysed_ranges: null,
    summary: null,
  };
  const posts = [];
  const wireframe = { floor: [[[100, 300], [800, 300]]], net: [[[120, 120], [820, 140]]], antennas: [] };
  const makeCamCal = (netH, landmarks) => ({
    image_width: 1280, image_height: 720, net_height_m: netH, landmarks,
    focal_length_px: 1200, rvec: [0.1, 0.2, 0.3], tvec: [0, 0, 10],
    camera_position_m: [7.0, 11.0, 3.8], camera_height_m: 3.8,
    lateral_angle_deg: 12.0, vertical_pitch_deg: 18.0, reprojection_error_px: 1.4,
    floor_homography: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    floor_homography_inv: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    net_homography: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    net_homography_inv: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    is_calibrated: true,
  });

  const fetchFake = async (url, opts = {}) => {
    if (url === "/api/csrf") return { ok: true, status: 200, json: async () => ({ csrf_token: "tok" }) };
    if (url === "/api/sessions") return { ok: true, status: 200, json: async () => [JSON.parse(JSON.stringify(session))] };
    if (url === "/api/sessions/s1" && (!opts.method || opts.method === "GET")) {
      return { ok: true, status: 200, json: async () => ({ ...JSON.parse(JSON.stringify(session)), wireframe: session.camera_calibration ? wireframe : null }) };
    }
    if (opts.method === "POST") {
      const body = JSON.parse(opts.body);
      posts.push({ url, body });
      if (url.endsWith("/camera-calibration/preview")) {
        return {
          ok: true, status: 200,
          json: async () => ({ camera_calibration: makeCamCal(body.net_height_m, body.landmarks), wireframe, quality: "good" }),
        };
      }
      if (url.endsWith("/camera-calibration")) {
        session.camera_calibration = makeCamCal(body.net_height_m, body.landmarks);
        session.calibration = { left_point: { x: 120, y: 120 }, right_point: { x: 820, y: 140 }, net_height_m: body.net_height_m, is_manual: true };
        return {
          ok: true, status: 200,
          json: async () => ({ session: JSON.parse(JSON.stringify(session)), wireframe, quality: "good" }),
        };
      }
    }
    return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(session)) };
  };

  let mountedAdapter = null;
  const mp = {
    canvas: overlayCanvas,
    video: { videoWidth: 1280, videoHeight: 720, readyState: 4 },
    mountTo(_slot, adapter) { mountedAdapter = adapter; },
    requestRender() {},
    hasVideo: () => true,
    loadSession() {},
    setCanvasInteractive(enabled) { overlayCanvas.classList.toggle("interactive", Boolean(enabled)); },
    getSessionId: () => "s1",
    pause() {},
    getCurrentFrame: () => 0,
    jumpToFrame() {},
    getCurrentTime: () => 0,
    onRangesChange() {},
    getRanges: () => [],
    confirmWholeVideo: async () => true,
    getVideoDisplayRect: () => ({ ox: 0, oy: 0, dw: 960, dh: 540, scale: 0.75 }),
    toCanvasPt: (pt) => ({ x: pt.x * 0.75, y: pt.y * 0.75 }),
    toVideoPt: (cx, cy) => ({ x: cx / 0.75, y: cy / 0.75 }),
  };

  const serveTabNotifications = [];
  const windowFake = {
    VBallMediaPlayer: { MediaPlayer: function MediaPlayer() { return mp; } },
    VBallServeTab: { onCameraCalibrationUpdated: (res) => serveTabNotifications.push(res) },
  };
  const sandbox = {
    window: windowFake, document: doc, fetch: fetchFake, console,
    setTimeout: (fn) => { fn(); return 1; }, clearTimeout() {},
  };
  vm.runInNewContext(fs.readFileSync(CAL_PATH, "utf-8"), sandbox, { filename: "camera_calibration.js" });
  vm.runInNewContext(fs.readFileSync(APP_PATH, "utf-8"), sandbox, { filename: "app.js" });
  await flush();

  getEl("sessionSelect").value = "s1";
  await getEl("sessionSelect").dispatch("change");
  await flush();

  // Mandatory uncalibrated gating
  assert.equal(getEl("calibrateCameraLabel").textContent, "Calibrate Camera");
  assert.ok(getEl("calibrateCameraBtn").classList.contains("btn-primary"));
  assert.ok(getEl("calibrateCameraBtn").classList.contains("cta-calibrate"));
  assert.equal(getEl("calScaleBadge").textContent, "Uncalibrated");
  assert.equal(getEl("rerunDetectionBtn").disabled, true);
  assert.equal(getEl("rerunDetectionBtn").title, "Calibrate camera first");
  assert.equal(getEl("rerunDetectionLabel").textContent, "Calibrate camera first");
  assert.equal(getEl("addPlayBtn").disabled, true);
  assert.ok(getEl("studioToggleCalOverlayBtn").classList.contains("hidden"));

  // Open calibration -> guided 6-point placement
  await getEl("calibrateCameraBtn").dispatch("click");
  await flush();
  assert.ok(!getEl("calibrationDock").classList.contains("hidden"));
  assert.equal(getEl("calDockPhaseBadge").textContent, "Place 1/6");
  assert.equal(getEl("calSaveBtn").disabled, true);

  const pts = [
    [150, 120], [750, 130], [160, 260], [740, 270], [800, 340], [110, 330],
  ];
  for (const [x, y] of pts) {
    await overlayCanvas.dispatch("pointerdown", { clientX: x, clientY: y, button: 0, pointerId: 1 });
    await overlayCanvas.dispatch("pointerup", { clientX: x, clientY: y, button: 0, pointerId: 1 });
  }
  await flush();

  // Entered Adjust mode without auto-saving
  assert.equal(getEl("calDockPhaseBadge").textContent, "Adjust");
  assert.equal(getEl("calSaveBtn").disabled, false);
  assert.match(getEl("calDockQuality").textContent, /Good · 1\.4px/);
  assert.match(getEl("calDockPose").textContent, /Height: 3\.8m · Lateral: 12°R · Pitch: 18°↓/);
  assert.ok(!getEl("calDockOptionalGroup").classList.contains("hidden"));
  assert.equal(posts.filter((p) => p.url.endsWith("/camera-calibration")).length, 0);

  // Changing net height in Adjust mode triggers immediate re-preview and syncs both selects
  getEl("netHeightSelect").value = "2.24";
  await getEl("netHeightSelect").dispatch("change");
  await flush();
  assert.equal(getEl("calDockNetHeightSelect").value, "2.24");
  const lastPreview = posts.filter((p) => p.url.endsWith("/camera-calibration/preview")).at(-1);
  assert.equal(lastPreview.body.net_height_m, 2.24);

  // Studio onCanvasClick returns early while calibrating
  await mountedAdapter.onCanvasClick({ x: 200, y: 200 });
  assert.equal(posts.some((p) => p.url.endsWith("/hitter")), false);

  // Explicit Save unlocks Studio and notifies ServeTab
  await getEl("calSaveBtn").dispatch("click");
  await flush();
  assert.ok(getEl("calibrationDock").classList.contains("hidden"));
  assert.equal(getEl("calibrateCameraLabel").textContent, "Adjust Calibration");
  assert.ok(!getEl("calibrateCameraBtn").classList.contains("cta-calibrate"));
  assert.equal(getEl("calScaleBadge").textContent, "Calibrated · 1.4px · 12°R, 18°↓");
  assert.ok(!getEl("studioToggleCalOverlayBtn").classList.contains("hidden"));
  assert.equal(getEl("rerunDetectionBtn").disabled, false);
  assert.equal(getEl("rerunDetectionLabel").textContent, "Analyse whole video");
  assert.equal(getEl("addPlayBtn").disabled, false);
  assert.equal(serveTabNotifications.length, 1);
  assert.equal(serveTabNotifications[0].session.camera_calibration.net_height_m, 2.24);

  // Re-opening calibration on calibrated session opens directly in Adjust phase
  await getEl("calibrateCameraBtn").dispatch("click");
  await flush();
  assert.equal(getEl("calDockPhaseBadge").textContent, "Adjust");
  assert.equal(getEl("calSaveBtn").disabled, false);
  await getEl("calCancelBtn").dispatch("click");
  await flush();
  assert.ok(getEl("calibrationDock").classList.contains("hidden"));
});

test("Calibrating from Serve tab updates Studio immediately, and dock Undo/Reset/422/wireframe toggle work", async () => {
  const byId = new Map();
  const getEl = (id) => {
    if (!byId.has(id)) {
      const el = makeEl("div", { id });
      el.clientWidth = 600;
      el.clientHeight = 600;
      el.getBoundingClientRect = () => ({ left: 0, top: 0, width: 600, height: 600 });
      el.setPointerCapture = () => {};
      el.releasePointerCapture = () => {};
      el.getContext = () =>
        new Proxy(
          { fillStyle: "", strokeStyle: "", lineWidth: 1, font: "", textAlign: "left", textBaseline: "alphabetic", globalAlpha: 1 },
          {
            get(t, k) {
              if (k in t) return t[k];
              if (k === "measureText") return () => ({ width: 20 });
              if (k === "createLinearGradient" || k === "createRadialGradient") return () => ({ addColorStop() {} });
              return () => {};
            },
            set(t, k, v) {
              t[k] = v;
              return true;
            },
          }
        );
      byId.set(id, el);
    }
    return byId.get(id);
  };
  const group = (id, attr, values) => {
    for (const v of values) getEl(id).appendChild(makeEl("button", { attrs: { [attr]: v } }));
  };
  group("studioModeGroup", "data-session-mode", ["drill", "match"]);
  group("playTeamFilterGroup", "data-team-filter", ["all", "ours", "opponent"]);
  group("studioSidebarViewGroup", "data-sidebar-view", ["play", "session"]);
  group("serveSessionModeGroup", "data-serve-session-mode", ["drill", "match"]);
  const tabButtons = ["studio", "serve"].map((t) => makeEl("button", { classes: ["tab-btn"], attrs: { "data-tab": t } }));
  const serveModeBtns = ["serve", "receive"].map((m) => makeEl("button", { classes: ["serve-mode-btn"], attrs: { "data-serve-mode": m } }));

  for (const id of ["playTeamFilterGroup", "sessionSummaryContainer", "calibrationDock", "studioToggleCalOverlayBtn", "serveVideoCard", "toggleCalOverlayBtn", "passerRosterSection", "receiveSummarySection", "receivePasserSection"]) {
    getEl(id).classList.add("hidden");
  }
  getEl("loadSessionModeSelect").value = "drill";
  getEl("netHeightSelect").value = "2.43";
  getEl("calDockNetHeightSelect").value = "2.43";
  for (const key of ["net_left_top", "net_right_top", "center_left", "center_right", "attack_right", "attack_left"]) {
    getEl("calLandmarkGuide").appendChild(makeEl("circle", { classes: ["cal-guide-dot"], attrs: { "data-landmark-key": key } }));
  }

  const overlayCanvas = getEl("overlayCanvas");
  overlayCanvas.clientWidth = 960;
  overlayCanvas.clientHeight = 540;
  overlayCanvas.getBoundingClientRect = () => ({ left: 0, top: 0, width: 960, height: 540 });

  doc = {
    activeElement: null,
    getElementById: getEl,
    createElement: (tag) => makeEl(tag),
    querySelector: () => null,
    querySelectorAll: (sel) => {
      if (sel === ".tab-btn") return tabButtons;
      if (sel === "[data-serve-mode]") return serveModeBtns;
      return [];
    },
    addEventListener() {},
    removeEventListener() {},
  };

  const session = {
    session_id: "s1",
    filename: "balcony.mp4",
    status: "ready",
    progress_pct: 100,
    session_mode: "drill",
    metadata: { width: 1280, height: 720, fps: 30, duration_s: 12 },
    calibration: { left_point: { x: 100, y: 200 }, right_point: { x: 1100, y: 200 }, net_height_m: 2.43, is_manual: false },
    camera_calibration: null,
    plays: [makePlay("p1", 1, "ours", "Zone 4 (Left)")],
    analysed_ranges: [[0, 12]],
    summary: makeBackend().session.summary,
  };
  const serveSession = {
    serve_session_id: "sv-sess-1",
    name: "Practice",
    status: "idle",
    progress_pct: 0,
    video_session_id: "s1",
    court_calibration: null,
    default_passers: [{ label: "P1", x_m: 1.8, y_m: 6.2 }, { label: "P2", x_m: 4.5, y_m: 6.5 }, { label: "P3", x_m: 7.2, y_m: 6.2 }],
    setter_target: { x: 6.0, y: 0.8 },
    receive_ring_radii_m: [1.5, 3.2, 4.8],
    servers: [],
    session_mode: "drill",
    passers_roster: [],
    serves: [],
  };
  const wireframe = { floor: [[[100, 300], [800, 300]]], net: [[[120, 120], [820, 140]]], antennas: [] };
  let failPreview = false;
  const posts = [];
  const makeCamCal = (netH, landmarks) => ({
    image_width: 1280, image_height: 720, net_height_m: netH, landmarks,
    focal_length_px: 1200, rvec: [0.1, 0.2, 0.3], tvec: [0, 0, 10],
    camera_position_m: [2.0, 11.0, 7.5], camera_height_m: 7.5,
    lateral_angle_deg: -13.0, vertical_pitch_deg: 29.0, reprojection_error_px: 1.9,
    floor_homography: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    floor_homography_inv: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    net_homography: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    net_homography_inv: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    is_calibrated: true,
  });

  const fetchFake = async (url, opts = {}) => {
    if (url === "/api/csrf") return { ok: true, status: 200, json: async () => ({ csrf_token: "tok" }) };
    if (url === "/api/sessions") return { ok: true, status: 200, json: async () => [JSON.parse(JSON.stringify(session))] };
    if (url === "/api/sessions/s1" && (!opts.method || opts.method === "GET")) {
      return { ok: true, status: 200, json: async () => ({ ...JSON.parse(JSON.stringify(session)), wireframe: session.camera_calibration ? wireframe : null }) };
    }
    if (url === "/api/serve-sessions") return { ok: true, status: 200, json: async () => [JSON.parse(JSON.stringify(serveSession))] };
    if (url.startsWith("/api/serve-sessions/sv-sess-1") && (!opts.method || opts.method === "GET")) {
      return {
        ok: true, status: 200,
        json: async () => ({
          session: JSON.parse(JSON.stringify(serveSession)),
          summary: { total: 0, in_pct: 0, ace_pct: 0, seam_pct: 0, error_pct: 0, seam_by_pair: {}, short_count: 0, deep_count: 0, zone_counts: {}, zone_pcts: {} },
          receive_summary: null,
          camera_calibration: session.camera_calibration,
          wireframe: session.camera_calibration ? wireframe : null,
        }),
      };
    }
    if (opts.method === "POST") {
      const body = JSON.parse(opts.body);
      posts.push({ url, body });
      if (url.endsWith("/camera-calibration/preview")) {
        if (failPreview) {
          return { ok: false, status: 422, json: async () => ({ detail: "Floor corners must form a convex quad." }) };
        }
        return { ok: true, status: 200, json: async () => ({ camera_calibration: makeCamCal(body.net_height_m, body.landmarks), wireframe, quality: "good" }) };
      }
      if (url.endsWith("/camera-calibration")) {
        session.camera_calibration = makeCamCal(body.net_height_m, body.landmarks);
        session.plays[0].hitter_metrics.contact_height_cm = 55;
        serveSession.court_calibration = {
          front_left: { x: 160, y: 260 }, front_right: { x: 740, y: 270 },
          attack_right: { x: 800, y: 340 }, attack_left: { x: 110, y: 330 },
          is_calibrated: true, method: "camera_3d", net_height_m: body.net_height_m,
        };
        return { ok: true, status: 200, json: async () => ({ session: JSON.parse(JSON.stringify(session)), wireframe, quality: "good" }) };
      }
    }
    return { ok: true, status: 200, json: async () => ({}) };
  };

  let loadedId = "s1";
  const mp = {
    canvas: overlayCanvas,
    video: { videoWidth: 1280, videoHeight: 720, readyState: 4 },
    stage: getEl("videoStage"),
    mountTo() {},
    requestRender() {},
    hasVideo: () => true,
    loadSession(s) { loadedId = s.session_id; },
    clear() { loadedId = null; },
    setCanvasInteractive(enabled) { overlayCanvas.classList.toggle("interactive", Boolean(enabled)); },
    getSessionId: () => loadedId,
    pause() {},
    seekToTime() {},
    getCurrentFrame: () => 0,
    jumpToFrame() {},
    getCurrentTime: () => 0,
    onRangesChange() {},
    getRanges: () => [],
    confirmWholeVideo: async () => true,
    getVideoDisplayRect: () => ({ ox: 0, oy: 0, dw: 960, dh: 540, scale: 0.75 }),
    toCanvasPt: (pt) => ({ x: pt.x * 0.75, y: pt.y * 0.75 }),
    toVideoPt: (cx, cy) => ({ x: cx / 0.75, y: cy / 0.75 }),
  };

  const windowFake = {
    devicePixelRatio: 1,
    addEventListener() {},
    setInterval: () => 1,
    clearInterval() {},
    VBallMediaPlayer: { MediaPlayer: function MediaPlayer() { return mp; } },
  };
  const sandbox = {
    window: windowFake, document: doc, fetch: fetchFake, console,
    setTimeout: (fn) => { fn(); return 1; }, clearTimeout() {},
  };
  vm.runInNewContext(fs.readFileSync(CAL_PATH, "utf-8"), sandbox, { filename: "camera_calibration.js" });
  vm.runInNewContext(fs.readFileSync(APP_PATH, "utf-8"), sandbox, { filename: "app.js" });
  vm.runInNewContext(fs.readFileSync(SERVE_TAB_PATH, "utf-8"), sandbox, { filename: "serve_tab.js" });
  await flush();

  getEl("sessionSelect").value = "s1";
  await getEl("sessionSelect").dispatch("change");
  await flush();

  // Switch to Serve tab and open calibration from Serve tab
  await tabButtons[1].dispatch("click");
  await flush();
  assert.equal(getEl("autoDetectServesBtn").disabled, true);
  assert.equal(getEl("serveCalBadge").textContent, "Uncalibrated");

  await getEl("serveCalibrateCameraBtn").dispatch("click");
  await flush();
  assert.ok(!getEl("calibrationDock").classList.contains("hidden"));

  // Test Undo & Reset during placement
  await overlayCanvas.dispatch("pointerdown", { clientX: 150, clientY: 120, button: 0, pointerId: 1 });
  await overlayCanvas.dispatch("pointerup", { clientX: 150, clientY: 120, button: 0, pointerId: 1 });
  assert.equal(getEl("calDockPhaseBadge").textContent, "Place 2/6");
  await getEl("calUndoBtn").dispatch("click");
  assert.equal(getEl("calDockPhaseBadge").textContent, "Place 1/6");

  await overlayCanvas.dispatch("pointerdown", { clientX: 150, clientY: 120, button: 0, pointerId: 1 });
  await overlayCanvas.dispatch("pointerup", { clientX: 150, clientY: 120, button: 0, pointerId: 1 });
  await getEl("calResetBtn").dispatch("click");
  assert.equal(getEl("calDockPhaseBadge").textContent, "Place 1/6");

  // Trigger 422 preview error on 6th click -> Save disabled, error shown in calDockQuality
  failPreview = true;
  const pts = [[150, 120], [750, 130], [160, 260], [740, 270], [800, 340], [110, 330]];
  for (const [x, y] of pts) {
    await overlayCanvas.dispatch("pointerdown", { clientX: x, clientY: y, button: 0, pointerId: 1 });
    await overlayCanvas.dispatch("pointerup", { clientX: x, clientY: y, button: 0, pointerId: 1 });
  }
  await flush();
  assert.equal(getEl("calDockPhaseBadge").textContent, "Check Points");
  assert.match(getEl("calDockQuality").textContent, /convex quad/);
  assert.equal(getEl("calSaveBtn").disabled, true);

  // Recover with valid net height change -> Save from Serve tab updates BOTH tabs immediately
  failPreview = false;
  getEl("calDockNetHeightSelect").value = "2.24";
  await getEl("calDockNetHeightSelect").dispatch("change");
  await flush();
  assert.equal(getEl("calSaveBtn").disabled, false);

  await getEl("calSaveBtn").dispatch("click");
  await flush();

  // Serve tab unlocked immediately
  assert.equal(getEl("serveCalBadge").textContent, "Calibrated · 1.9px · 13°L, 29°↓");
  assert.equal(getEl("serveCalibrateCameraLabel").textContent, "Adjust Calibration");
  assert.equal(getEl("autoDetectServesBtn").disabled, false);

  // Studio tab ALSO updated immediately (before switching tabs!)
  assert.equal(getEl("calScaleBadge").textContent, "Calibrated · 1.9px · 13°L, 29°↓");
  assert.equal(getEl("calibrateCameraLabel").textContent, "Adjust Calibration");
  assert.equal(getEl("rerunDetectionBtn").disabled, false);
  assert.ok(allText(getEl("metricsList")).includes("279 cm (+55 cm)"));

  // Toggle Studio Calibration Lines pill
  await getEl("studioToggleCalOverlayBtn").dispatch("click");
  assert.equal(getEl("studioToggleCalOverlayBtn").getAttribute("aria-pressed"), "false");
  await getEl("studioToggleCalOverlayBtn").dispatch("click");
  assert.equal(getEl("studioToggleCalOverlayBtn").getAttribute("aria-pressed"), "true");

  // Changing netHeightSelect outside Adjust mode on calibrated session saves via /camera-calibration
  getEl("netHeightSelect").value = "2.43";
  await getEl("netHeightSelect").dispatch("change");
  await flush();
  const lastSave = posts.filter((p) => p.url.endsWith("/camera-calibration")).at(-1);
  assert.equal(lastSave.body.net_height_m, 2.43);
});

test("Changing #netHeightSelect on uncalibrated session does not POST to /calibration", async () => {
  const h = await makeHarness((s) => {
    s.camera_calibration = null;
    s.calibration = {
      left_point: { x: 100, y: 200 },
      right_point: { x: 1100, y: 200 },
      net_height_m: 2.43,
      is_manual: false,
    };
  });

  h.getEl("netHeightSelect").value = "2.24";
  await h.getEl("netHeightSelect").dispatch("change");
  await flush();

  assert.equal(h.backend.posts.some((p) => p.url.endsWith("/calibration")), false);
  assert.equal(h.backend.posts.length, 0);
  assert.equal(h.getEl("calDockNetHeightSelect").value, "2.24");
  assert.equal(h.backend.session.calibration.is_manual, false);

  // Legacy manually calibrated 2D session (is_manual: true) still updates via /calibration
  const hLegacy = await makeHarness((s) => {
    s.camera_calibration = null;
    s.calibration = {
      left_point: { x: 100, y: 200 },
      right_point: { x: 1100, y: 200 },
      net_height_m: 2.43,
      is_manual: true,
    };
  });
  hLegacy.getEl("netHeightSelect").value = "2.24";
  await hLegacy.getEl("netHeightSelect").dispatch("change");
  await flush();
  const legacyPost = hLegacy.backend.posts.at(-1);
  assert.equal(legacyPost.url, "/api/sessions/s1/calibration");
  assert.equal(legacyPost.body.net_height_m, 2.24);
});
