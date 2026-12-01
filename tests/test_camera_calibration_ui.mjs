import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { createRequire } from "node:module";

const CAMERA_CAL_PATH = path.resolve(
  import.meta.dirname,
  "..",
  "src",
  "vball_analyser",
  "static",
  "camera_calibration.js"
);

function makeRecordingCtx(canvas = null) {
  const calls = [];
  const target = {
    calls,
    canvas,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    font: "",
    textAlign: "left",
    textBaseline: "alphabetic",
    globalAlpha: 1,
  };
  return new Proxy(target, {
    get(t, k) {
      if (k in t) return t[k];
      return (...args) => {
        calls.push([k, ...args]);
      };
    },
    set(t, k, v) {
      t[k] = v;
      return true;
    },
  });
}

function makeFakeCanvas({ width = 960, height = 540, left = 0, top = 0 } = {}) {
  const listeners = new Map();
  const classes = new Set();
  const canvas = {
    tagName: "CANVAS",
    clientWidth: width,
    clientHeight: height,
    width,
    height,
    style: {},
    classList: {
      add: (...c) => c.forEach((x) => classes.add(x)),
      remove: (...c) => c.forEach((x) => classes.delete(x)),
      toggle: (c, force) => {
        const on = force === undefined ? !classes.has(c) : Boolean(force);
        if (on) classes.add(c);
        else classes.delete(c);
        return on;
      },
      contains: (c) => classes.has(c),
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    removeEventListener(type, fn) {
      if (!listeners.has(type)) return;
      listeners.set(
        type,
        listeners.get(type).filter((f) => f !== fn)
      );
    },
    async dispatch(type, ev = {}) {
      let prevented = false;
      const full = {
        button: 0,
        pointerId: 1,
        clientX: left,
        clientY: top,
        preventDefault() {
          prevented = true;
        },
        stopPropagation() {},
        ...ev,
      };
      full.defaultPrevented = () => prevented;
      for (const fn of [...(listeners.get(type) || [])]) {
        await fn(full);
      }
      return full;
    },
    getBoundingClientRect() {
      return { left, top, width: canvas.clientWidth, height: canvas.clientHeight };
    },
    setPointerCapture() {},
    releasePointerCapture() {},
  };
  canvas.ctx = makeRecordingCtx(canvas);
  canvas.getContext = () => canvas.ctx;
  return canvas;
}

function makeFakeDocument() {
  const listeners = new Map();
  let openDialog = null;
  return {
    setOpenDialog(d) {
      openDialog = d;
    },
    querySelector(sel) {
      if (sel === "dialog[open]") return openDialog;
      return null;
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    removeEventListener(type, fn) {
      if (!listeners.has(type)) return;
      listeners.set(
        type,
        listeners.get(type).filter((f) => f !== fn)
      );
    },
    async dispatch(type, ev = {}) {
      let prevented = false;
      const full = {
        preventDefault() {
          prevented = true;
        },
        stopPropagation() {},
        ...ev,
      };
      full.defaultPrevented = () => prevented;
      for (const fn of [...(listeners.get(type) || [])]) {
        await fn(full);
      }
      return full;
    },
  };
}

function loadCameraCalibrationModule() {
  const code = fs.readFileSync(CAMERA_CAL_PATH, "utf-8");
  const windowFake = { devicePixelRatio: 1 };
  const docFake = makeFakeDocument();
  const sandbox = {
    window: windowFake,
    document: docFake,
    console,
    Math,
    Number,
    String,
    Boolean,
    Array,
    Object,
    Map,
    Set,
    Date,
    Promise,
    Error,
    JSON,
    encodeURIComponent,
    parseFloat,
    parseInt,
    isFinite,
    setTimeout,
    clearTimeout,
  };
  sandbox.globalThis = sandbox;
  vm.runInNewContext(code, sandbox, { filename: "camera_calibration.js" });
  return { api: windowFake.VBallCameraCalibration, documentFake: docFake };
}

function makeSampleCalibration(overrides = {}) {
  return {
    image_width: 1920,
    image_height: 1080,
    net_height_m: 2.43,
    landmarks: [
      { key: "net_left_top", x: 300, y: 260 },
      { key: "net_right_top", x: 1620, y: 270 },
      { key: "center_left", x: 290, y: 520 },
      { key: "center_right", x: 1630, y: 530 },
      { key: "attack_right", x: 1750, y: 740 },
      { key: "attack_left", x: 170, y: 730 },
    ],
    focal_length_px: 1400,
    rvec: [0.2, 0.1, 0.0],
    tvec: [-4.5, 1.0, 12.0],
    camera_position_m: [8.2, 11.5, 4.1],
    camera_height_m: 4.1,
    lateral_angle_deg: 24.2,
    vertical_pitch_deg: 18.8,
    reprojection_error_px: 1.62,
    floor_homography: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    floor_homography_inv: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    net_homography: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    net_homography_inv: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    is_calibrated: true,
    ...overrides,
  };
}

function makeSampleWireframe(tag = "default") {
  const offset = tag === "old" ? 10 : tag === "new" ? 99 : 0;
  return {
    floor: [
      [[300 + offset, 520], [1620 + offset, 530]],
      [[170, 730], [1750, 740]],
    ],
    net: [
      [[300 + offset, 260], [1620 + offset, 270]],
      [[300, 380], [1620, 390]],
    ],
    antennas: [
      [[300, 520], [300, 180]],
      [[1620, 530], [1620, 190]],
    ],
  };
}

const flush = async () => {
  for (let i = 0; i < 8; i++) await new Promise((r) => setImmediate(r));
};

const plain = (v) => JSON.parse(JSON.stringify(v));

test("REQUIRED_LANDMARKS and OPTIONAL_LANDMARKS expose expected ordered definitions", () => {
  const { api } = loadCameraCalibrationModule();
  assert.deepEqual(
    plain(api.REQUIRED_LANDMARKS.map((d) => d.key)),
    ["net_left_top", "net_right_top", "center_left", "center_right", "attack_right", "attack_left"]
  );
  for (const def of api.REQUIRED_LANDMARKS) {
    assert.ok(def.shortLabel && typeof def.shortLabel === "string");
    assert.ok(def.prompt && typeof def.prompt === "string");
  }
  assert.deepEqual(
    plain(api.OPTIONAL_LANDMARKS.map((d) => d.key)),
    ["far_attack_left", "far_attack_right", "baseline_left", "baseline_right"]
  );
});

test("formatCalibrationBadge formats L/R/Center lateral angles, downward pitch, and reprojection px", () => {
  const { api } = loadCameraCalibrationModule();
  assert.equal(api.formatCalibrationBadge(null), "Uncalibrated");
  assert.equal(api.formatCalibrationBadge({ is_calibrated: false }), "Uncalibrated");
  assert.equal(
    api.formatCalibrationBadge(
      makeSampleCalibration({ reprojection_error_px: 1.62, lateral_angle_deg: 24.2, vertical_pitch_deg: 18.8 })
    ),
    "Calibrated · 1.6px · 24°R, 19°↓"
  );
  assert.equal(
    api.formatCalibrationBadge(
      makeSampleCalibration({ reprojection_error_px: 2.34, lateral_angle_deg: -15.4, vertical_pitch_deg: 12.1 })
    ),
    "Calibrated · 2.3px · 15°L, 12°↓"
  );
  assert.equal(
    api.formatCalibrationBadge(
      makeSampleCalibration({ reprojection_error_px: 0.84, lateral_angle_deg: 0.4, vertical_pitch_deg: 9.6 })
    ),
    "Calibrated · 0.8px · Center, 10°↓"
  );
});

test("createCalibrationState initializes place mode when uncalibrated and adjust mode when calibrated", () => {
  const { api } = loadCameraCalibrationModule();

  const emptyState = api.createCalibrationState(null);
  assert.equal(emptyState.phase, "place");
  assert.ok(emptyState.landmarks instanceof Map);
  assert.equal(emptyState.landmarks.size, 0);
  assert.equal(emptyState.netHeightM, 2.43);
  assert.equal(emptyState.seq, 0);

  const existing = makeSampleCalibration({
    net_height_m: 2.24,
    landmarks: [
      ...makeSampleCalibration().landmarks,
      { key: "far_attack_left", x: 350, y: 410 },
    ],
  });
  const adjustState = api.createCalibrationState(existing);
  assert.equal(adjustState.phase, "adjust");
  assert.equal(adjustState.landmarks.size, 7);
  assert.deepEqual(plain(adjustState.landmarks.get("net_left_top")), { x: 300, y: 260 });
  assert.deepEqual(plain(adjustState.landmarks.get("far_attack_left")), { x: 350, y: 410 });
  assert.equal(adjustState.netHeightM, 2.24);
  assert.equal(adjustState.previewCal, existing);
  assert.equal(adjustState.quality, "good");
});

test("guided placement advances through 6 clicks and transitions to adjust without auto-saving", async () => {
  const { api, documentFake } = loadCameraCalibrationModule();
  const canvas = makeFakeCanvas({ width: 960, height: 540 });
  const toCanvasPt = (pt) => ({ x: pt.x * 0.5, y: pt.y * 0.5 });
  const toVideoPt = (cx, cy) => ({ x: cx * 2, y: cy * 2 });
  const requests = [];
  let savedCount = 0;

  const fetchFake = async (url, init) => {
    const body = JSON.parse(init.body);
    requests.push({ url, body });
    return {
      ok: true,
      status: 200,
      json: async () => ({
        camera_calibration: makeSampleCalibration({ landmarks: body.landmarks }),
        wireframe: makeSampleWireframe("new"),
        quality: "good",
      }),
    };
  };

  const ctrl = api.mountCameraCalibrationController({
    sessionId: "sess-1",
    canvas,
    document: documentFake,
    toCanvasPt,
    toVideoPt,
    fetchImpl: fetchFake,
    csrfToken: "tok-123",
    onSave: () => {
      savedCount += 1;
    },
  });

  const pts = [
    [150, 130],
    [810, 135],
    [145, 260],
    [815, 265],
    [875, 370],
    [85, 365],
  ];

  for (let i = 0; i < 5; i++) {
    await canvas.dispatch("pointerdown", { clientX: pts[i][0], clientY: pts[i][1] });
    await canvas.dispatch("pointerup", { clientX: pts[i][0], clientY: pts[i][1] });
    assert.equal(ctrl.getState().phase, "place");
    assert.equal(ctrl.getState().landmarks.size, i + 1);
    assert.equal(requests.length, 0);
  }

  // 6th click enters adjust mode and runs preview ONLY (never auto-saves)
  await canvas.dispatch("pointerdown", { clientX: pts[5][0], clientY: pts[5][1] });
  await canvas.dispatch("pointerup", { clientX: pts[5][0], clientY: pts[5][1] });
  await flush();

  assert.equal(ctrl.getState().phase, "adjust");
  assert.equal(ctrl.getState().landmarks.size, 6);
  assert.deepEqual(plain(ctrl.getState().landmarks.get("attack_left")), { x: 170, y: 730 });
  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, "/api/sessions/sess-1/camera-calibration/preview");
  assert.equal(savedCount, 0);
  assert.ok(ctrl.getState().wireframe);

  // Undo from adjust after 6th click returns to step 6 in place phase
  assert.equal(ctrl.undo(), true);
  assert.equal(ctrl.getState().phase, "place");
  assert.equal(ctrl.getState().landmarks.size, 5);
  assert.equal(ctrl.getStepInfo().currentLandmarkDef.key, "attack_left");
  ctrl.destroy();
});

test("hitTestHandle detects landmarks within 14 CSS px radius using toCanvasPt", () => {
  const { api } = loadCameraCalibrationModule();
  const state = api.createCalibrationState(makeSampleCalibration());
  const toCanvasPt = (pt) => ({ x: pt.x * 0.5, y: pt.y * 0.5 });

  // net_left_top is at video (300, 260) -> canvas (150, 130)
  assert.equal(api.hitTestHandle(state.landmarks, 150, 130, 14, toCanvasPt), "net_left_top");
  assert.equal(api.hitTestHandle(state.landmarks, 160, 138, 14, toCanvasPt), "net_left_top");
  assert.equal(api.hitTestHandle(state.landmarks, 165, 130, 14, toCanvasPt), null);

  // Also works directly in same coordinate space when toCanvasPt is omitted
  assert.equal(api.hitTestHandle(state.landmarks, 305, 265, 14), "net_left_top");
});

test("applyPreviewResponse discards out-of-order responses with older seq", () => {
  const { api } = loadCameraCalibrationModule();
  const state = api.createCalibrationState(makeSampleCalibration());
  state.seq = 2;

  const wfNew = makeSampleWireframe("new");
  const wfOld = makeSampleWireframe("old");
  const calNew = makeSampleCalibration({ reprojection_error_px: 1.1 });
  const calOld = makeSampleCalibration({ reprojection_error_px: 7.4 });

  assert.equal(
    api.applyPreviewResponse(state, 2, {
      camera_calibration: calNew,
      wireframe: wfNew,
      quality: "good",
    }),
    true
  );
  assert.equal(state.latestAppliedSeq, 2);
  assert.deepEqual(plain(state.wireframe), wfNew);

  // Stale seq=1 arrives late -> must be ignored
  assert.equal(
    api.applyPreviewResponse(state, 1, {
      camera_calibration: calOld,
      wireframe: wfOld,
      quality: "fair",
    }),
    false
  );
  assert.equal(state.latestAppliedSeq, 2);
  assert.deepEqual(plain(state.wireframe), wfNew);
  assert.equal(state.previewCal.reprojection_error_px, 1.1);
  assert.equal(state.quality, "good");
});

test("dragging handle updates coordinates, increments seq, and ignores out-of-order preview responses", async () => {
  const { api, documentFake } = loadCameraCalibrationModule();
  const canvas = makeFakeCanvas({ width: 960, height: 540 });
  const toCanvasPt = (pt) => ({ x: pt.x * 0.5, y: pt.y * 0.5 });
  const toVideoPt = (cx, cy) => ({ x: cx * 2, y: cy * 2 });

  const deferred = [];
  const fetchFake = (url, init) => {
    const body = JSON.parse(init.body);
    return new Promise((resolve) => {
      deferred.push({ url, body, resolve });
    });
  };

  let nowMs = 1000;
  const ctrl = api.mountCameraCalibrationController({
    sessionId: "sess-1",
    canvas,
    document: documentFake,
    toCanvasPt,
    toVideoPt,
    existingCalibration: makeSampleCalibration(),
    existingWireframe: makeSampleWireframe("default"),
    fetchImpl: fetchFake,
    throttleMs: 60,
    nowFn: () => nowMs,
  });

  // Start drag on net_left_top at canvas (150, 130)
  await canvas.dispatch("pointerdown", { clientX: 150, clientY: 130, pointerId: 1 });
  assert.equal(ctrl.getDragState().key, "net_left_top");
  assert.equal(canvas.style.cursor, "grabbing");

  // Move #1 at t=1000 -> fires preview #1 immediately
  await canvas.dispatch("pointermove", { clientX: 155, clientY: 135, pointerId: 1 });
  assert.deepEqual(plain(ctrl.getState().landmarks.get("net_left_top")), { x: 310, y: 270 });
  const seqAfterFirstMove = ctrl.getState().seq;
  assert.ok(seqAfterFirstMove >= 1);
  assert.equal(deferred.length, 1);

  // Move #2 at t=1070 (after throttle) -> fires preview #2
  nowMs = 1070;
  await canvas.dispatch("pointermove", { clientX: 165, clientY: 145, pointerId: 1 });
  await canvas.dispatch("pointerup", { clientX: 165, clientY: 145, pointerId: 1 });
  assert.deepEqual(plain(ctrl.getState().landmarks.get("net_left_top")), { x: 330, y: 290 });
  assert.ok(ctrl.getState().seq > seqAfterFirstMove);
  assert.equal(deferred.length, 2);

  // Resolve request #2 FIRST, then request #1 SECOND
  const wfNew = makeSampleWireframe("new");
  const wfOld = makeSampleWireframe("old");
  deferred[1].resolve({
    ok: true,
    status: 200,
    json: async () => ({
      camera_calibration: makeSampleCalibration({ reprojection_error_px: 0.9 }),
      wireframe: wfNew,
      quality: "good",
    }),
  });
  await flush();
  assert.deepEqual(plain(ctrl.getState().wireframe), wfNew);

  deferred[0].resolve({
    ok: true,
    status: 200,
    json: async () => ({
      camera_calibration: makeSampleCalibration({ reprojection_error_px: 8.8 }),
      wireframe: wfOld,
      quality: "fair",
    }),
  });
  await flush();

  // Wireframe and metrics must NOT revert to stale response #1
  assert.deepEqual(plain(ctrl.getState().wireframe), wfNew);
  assert.equal(ctrl.getState().previewCal.reprojection_error_px, 0.9);
  ctrl.destroy();
});

test("changing netHeightM in adjust mode immediately re-previews with updated net_height_m", async () => {
  const { api, documentFake } = loadCameraCalibrationModule();
  const canvas = makeFakeCanvas({ width: 960, height: 540 });
  const previews = [];

  const fetchFake = async (url, init) => {
    const body = JSON.parse(init.body);
    previews.push({ url, body });
    return {
      ok: true,
      status: 200,
      json: async () => ({
        camera_calibration: makeSampleCalibration({ net_height_m: body.net_height_m, reprojection_error_px: 1.4 }),
        wireframe: makeSampleWireframe("new"),
        quality: "good",
      }),
    };
  };

  const ctrl = api.mountCameraCalibrationController({
    sessionId: "sess-1",
    canvas,
    document: documentFake,
    toCanvasPt: (p) => ({ x: p.x * 0.5, y: p.y * 0.5 }),
    toVideoPt: (x, y) => ({ x: x * 2, y: y * 2 }),
    existingCalibration: makeSampleCalibration({ net_height_m: 2.43 }),
    existingWireframe: makeSampleWireframe("default"),
    fetchImpl: fetchFake,
    throttleMs: 5000, // Even with huge throttle, net height change must re-preview immediately
  });

  await ctrl.setNetHeight(2.24);
  assert.equal(ctrl.getState().netHeightM, 2.24);
  assert.equal(previews.length, 1);
  assert.equal(previews[0].url, "/api/sessions/sess-1/camera-calibration/preview");
  assert.equal(previews[0].body.net_height_m, 2.24);
  assert.equal(ctrl.getState().previewCal.net_height_m, 2.24);
  ctrl.destroy();
});

test("optional landmarks can be added and right-click removed in adjust mode, and save persists", async () => {
  const { api, documentFake } = loadCameraCalibrationModule();
  const canvas = makeFakeCanvas({ width: 960, height: 540 });
  const calls = [];
  let savedPayload = null;

  const fetchFake = async (url, init) => {
    const body = JSON.parse(init.body);
    calls.push({ url, headers: init.headers, body });
    if (url.endsWith("/preview")) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          camera_calibration: makeSampleCalibration({ landmarks: body.landmarks }),
          wireframe: makeSampleWireframe("new"),
          quality: "good",
        }),
      };
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({
        session: { session_id: "sess-1", camera_calibration: makeSampleCalibration({ landmarks: body.landmarks }) },
        wireframe: makeSampleWireframe("new"),
        quality: "good",
      }),
    };
  };

  const ctrl = api.mountCameraCalibrationController({
    sessionId: "sess-1",
    canvas,
    document: documentFake,
    toCanvasPt: (p) => ({ x: p.x * 0.5, y: p.y * 0.5 }),
    toVideoPt: (x, y) => ({ x: x * 2, y: y * 2 }),
    existingCalibration: makeSampleCalibration(),
    existingWireframe: makeSampleWireframe("default"),
    fetchImpl: fetchFake,
    csrfToken: "csrf-xyz",
    onSave: (payload) => {
      savedPayload = payload;
    },
  });

  ctrl.startOptionalLandmark("far_attack_left");
  assert.equal(ctrl.getState().activeOptionalKey, "far_attack_left");
  await canvas.dispatch("pointerdown", { clientX: 200, clientY: 200 });
  await canvas.dispatch("pointerup", { clientX: 200, clientY: 200 });
  await flush();

  assert.equal(ctrl.getState().activeOptionalKey, null);
  assert.deepEqual(plain(ctrl.getState().landmarks.get("far_attack_left")), { x: 400, y: 400 });
  assert.equal(calls.at(-1).body.landmarks.length, 7);

  // Right-click on required landmark must NOT remove it
  await canvas.dispatch("contextmenu", { clientX: 150, clientY: 130, button: 2 });
  await flush();
  assert.equal(ctrl.getState().landmarks.has("net_left_top"), true);
  assert.equal(ctrl.getState().landmarks.size, 7);

  // Right-click removes optional landmark
  await canvas.dispatch("contextmenu", { clientX: 200, clientY: 200, button: 2 });
  await flush();
  assert.equal(ctrl.getState().landmarks.has("far_attack_left"), false);
  assert.equal(calls.at(-1).body.landmarks.length, 6);

  // Save persists via POST /camera-calibration with CSRF header
  const res = await ctrl.save();
  assert.ok(res);
  assert.equal(calls.at(-1).url, "/api/sessions/sess-1/camera-calibration");
  assert.equal(calls.at(-1).headers["X-CSRF-Token"], "csrf-xyz");
  assert.equal(ctrl.isActive(), false);
  assert.ok(savedPayload);
  ctrl.destroy();
});

test("throttle coalesces rapid drags and pointerup flushes immediately; 422 errors surface cleanly", async () => {
  const { api, documentFake } = loadCameraCalibrationModule();
  const canvas = makeFakeCanvas({ width: 960, height: 540 });
  const previews = [];

  const fetchFake = async (url, init) => {
    const body = JSON.parse(init.body);
    previews.push({ url, body });
    return {
      ok: false,
      status: 422,
      json: async () => ({ detail: "Near-3m floor landmarks must form a non-twisted convex quadrilateral." }),
    };
  };

  let nowMs = 1000;
  let scheduled = 0;
  const ctrl = api.mountCameraCalibrationController({
    sessionId: "sess-1",
    canvas,
    document: documentFake,
    toCanvasPt: (p) => ({ x: p.x * 0.5, y: p.y * 0.5 }),
    toVideoPt: (x, y) => ({ x: x * 2, y: y * 2 }),
    existingCalibration: makeSampleCalibration(),
    existingWireframe: makeSampleWireframe("default"),
    fetchImpl: fetchFake,
    throttleMs: 60,
    nowFn: () => nowMs,
    setTimeoutFn: (fn, delay) => {
      scheduled += 1;
      return setTimeout(fn, delay);
    },
  });

  await canvas.dispatch("pointerdown", { clientX: 150, clientY: 130, pointerId: 1 });
  // Move #1 at t=1000 fires immediately
  await canvas.dispatch("pointermove", { clientX: 155, clientY: 135, pointerId: 1 });
  assert.equal(previews.length, 1);

  // Rapid moves at t=1010 and t=1020 coalesce under throttle
  nowMs = 1010;
  await canvas.dispatch("pointermove", { clientX: 160, clientY: 140, pointerId: 1 });
  nowMs = 1020;
  await canvas.dispatch("pointermove", { clientX: 170, clientY: 150, pointerId: 1 });
  assert.equal(scheduled, 1);
  assert.equal(previews.length, 1);

  // pointerup at t=1025 flushes trailing preview immediately
  nowMs = 1025;
  await canvas.dispatch("pointerup", { clientX: 170, clientY: 150, pointerId: 1 });
  await flush();
  assert.equal(previews.length, 2);
  assert.match(ctrl.getState().error, /convex quadrilateral/);
  assert.equal(ctrl.getState().quality, "check");
  assert.equal(ctrl.getStepInfo().canSave, false);
  ctrl.destroy();
});

test("Escape cancels optional placement first, then cancels calibration; reset clears to step 1", async () => {
  const { api, documentFake } = loadCameraCalibrationModule();
  const canvas = makeFakeCanvas({ width: 960, height: 540 });
  let canceled = 0;

  const ctrl = api.mountCameraCalibrationController({
    sessionId: "sess-1",
    canvas,
    document: documentFake,
    toCanvasPt: (p) => ({ x: p.x * 0.5, y: p.y * 0.5 }),
    toVideoPt: (x, y) => ({ x: x * 2, y: y * 2 }),
    existingCalibration: makeSampleCalibration(),
    existingWireframe: makeSampleWireframe("default"),
    onCancel: () => {
      canceled += 1;
    },
  });

  ctrl.startOptionalLandmark("baseline_left");
  assert.equal(ctrl.getState().activeOptionalKey, "baseline_left");

  // First Escape cancels optional landmark selection only
  await documentFake.dispatch("keydown", { code: "Escape" });
  assert.equal(ctrl.getState().activeOptionalKey, null);
  assert.equal(ctrl.isActive(), true);
  assert.equal(canceled, 0);

  // Reset clears back to step 1 in place phase
  ctrl.reset();
  assert.equal(ctrl.getState().phase, "place");
  assert.equal(ctrl.getState().landmarks.size, 0);
  assert.equal(ctrl.getState().wireframe, null);

  // Second Escape closes calibration controller
  await documentFake.dispatch("keydown", { code: "Escape" });
  assert.equal(ctrl.isActive(), false);
  assert.equal(canceled, 1);
  ctrl.destroy();
});

test("drawWireframeOverlay, drawCalibrationHandles, and Node CommonJS require work cleanly", () => {
  const { api } = loadCameraCalibrationModule();
  const canvas = makeFakeCanvas({ width: 960, height: 540 });
  const ctx = canvas.getContext("2d");
  const toCanvasPt = (p) => ({ x: p.x * 0.5, y: p.y * 0.5 });

  api.drawWireframeOverlay(ctx, makeSampleWireframe("default"), toCanvasPt);
  assert.ok(ctx.calls.some((c) => c[0] === "stroke"));

  const state = api.createCalibrationState(makeSampleCalibration());
  const dragState = { active: true, key: "net_left_top", videoPt: { x: 300, y: 260 } };

  // 1. Missing video (null) must not throw and must not call drawImage
  ctx.calls.length = 0;
  api.drawCalibrationHandles(ctx, state, toCanvasPt, dragState, { video: null });
  assert.equal(ctx.calls.some((c) => c[0] === "drawImage"), false);

  // 2. Unloaded video (readyState: 0, videoWidth: 0) must not throw or call drawImage
  ctx.calls.length = 0;
  api.drawCalibrationHandles(ctx, state, toCanvasPt, dragState, {
    video: { readyState: 0, videoWidth: 0, videoHeight: 0 },
  });
  assert.equal(ctx.calls.some((c) => c[0] === "drawImage"), false);

  // 3. Ready video draws magnified 3x loupe image
  ctx.calls.length = 0;
  api.drawCalibrationHandles(ctx, state, toCanvasPt, dragState, {
    video: { readyState: 4, videoWidth: 1920, videoHeight: 1080 },
    displayRect: { ox: 0, oy: 0, dw: 960, dh: 540, scale: 0.5 },
  });
  assert.equal(ctx.calls.some((c) => c[0] === "drawImage"), true);

  // 4. CommonJS require also loads cleanly in Node
  const require = createRequire(import.meta.url);
  const cjsApi = require(CAMERA_CAL_PATH);
  assert.equal(cjsApi.REQUIRED_LANDMARKS.length, 6);
  assert.equal(typeof cjsApi.mountCameraCalibrationController, "function");
});

test("canceled and reopened session discards slow in-flight preview from previous open", async () => {
  const { api, documentFake } = loadCameraCalibrationModule();
  const canvas = makeFakeCanvas({ width: 960, height: 540 });
  const deferred = [];

  const ctrl = api.mountCameraCalibrationController({
    sessionId: "sess-1",
    canvas,
    document: documentFake,
    toCanvasPt: (p) => ({ x: p.x * 0.5, y: p.y * 0.5 }),
    toVideoPt: (x, y) => ({ x: x * 2, y: y * 2 }),
    existingCalibration: makeSampleCalibration(),
    existingWireframe: makeSampleWireframe("default"),
    fetchImpl: (url, init) =>
      new Promise((resolve) => {
        deferred.push({ url, body: JSON.parse(init.body), resolve });
      }),
  });

  // Trigger a preview in epoch 1
  const pending = ctrl.setNetHeight(2.24);
  assert.equal(deferred.length, 1);

  // Cancel and immediately reopen with fresh uncalibrated state
  ctrl.cancel();
  ctrl.open({ sessionId: "sess-2", existingCalibration: null });
  assert.equal(ctrl.getState().phase, "place");
  assert.equal(ctrl.getState().wireframe, null);

  // Late response from epoch 1 resolves -> must NOT pollute epoch 2
  deferred[0].resolve({
    ok: true,
    status: 200,
    json: async () => ({
      camera_calibration: makeSampleCalibration({ reprojection_error_px: 1.1 }),
      wireframe: makeSampleWireframe("old"),
      quality: "good",
    }),
  });
  await pending;
  await flush();

  assert.equal(ctrl.getState().phase, "place");
  assert.equal(ctrl.getState().wireframe, null);
  assert.equal(ctrl.getState().previewCal, null);
  ctrl.destroy();
});

test("failed save keeps controller active with error set so user can retry", async () => {
  const { api, documentFake } = loadCameraCalibrationModule();
  const canvas = makeFakeCanvas({ width: 960, height: 540 });
  let shouldFail = true;

  const ctrl = api.mountCameraCalibrationController({
    sessionId: "sess-1",
    canvas,
    document: documentFake,
    toCanvasPt: (p) => ({ x: p.x * 0.5, y: p.y * 0.5 }),
    toVideoPt: (x, y) => ({ x: x * 2, y: y * 2 }),
    existingCalibration: makeSampleCalibration(),
    existingWireframe: makeSampleWireframe("default"),
    fetchImpl: async () => {
      if (shouldFail) {
        return { ok: false, status: 422, json: async () => ({ detail: "Invalid geometry" }) };
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({
          session: { session_id: "sess-1", camera_calibration: makeSampleCalibration() },
          wireframe: makeSampleWireframe("new"),
          quality: "good",
        }),
      };
    },
  });

  const failed = await ctrl.save();
  assert.equal(failed, null);
  assert.equal(ctrl.isActive(), true);
  assert.equal(ctrl.getState().saving, false);
  assert.equal(ctrl.getState().error, "Invalid geometry");

  shouldFail = false;
  const succeeded = await ctrl.save();
  assert.ok(succeeded);
  assert.equal(ctrl.isActive(), false);
  assert.equal(ctrl.getState().error, null);
  ctrl.destroy();
});

test("save ignores stale resolved and rejected responses after cancel or reopen", async () => {
  const { api, documentFake } = loadCameraCalibrationModule();
  const canvas = makeFakeCanvas({ width: 960, height: 540 });
  const deferred = [];
  let savedCalls = 0;
  let errorCalls = 0;

  const ctrl = api.mountCameraCalibrationController({
    sessionId: "sess-1",
    canvas,
    document: documentFake,
    toCanvasPt: (p) => ({ x: p.x * 0.5, y: p.y * 0.5 }),
    toVideoPt: (x, y) => ({ x: x * 2, y: y * 2 }),
    existingCalibration: makeSampleCalibration(),
    existingWireframe: makeSampleWireframe("default"),
    fetchImpl: (url, init) =>
      new Promise((resolve, reject) => {
        deferred.push({ url, body: JSON.parse(init.body), resolve, reject });
      }),
    onSave: () => {
      savedCalls += 1;
    },
    onError: () => {
      errorCalls += 1;
    },
  });

  // 1. Save in epoch 1, then switch to sess-2 before response arrives
  const firstSave = ctrl.save();
  assert.equal(deferred.length, 1);
  ctrl.open({ sessionId: "sess-2", existingCalibration: null });
  assert.equal(ctrl.isActive(), true);
  assert.equal(ctrl.getState().phase, "place");

  deferred[0].resolve({
    ok: true,
    status: 200,
    json: async () => ({
      session: { session_id: "sess-1", camera_calibration: makeSampleCalibration() },
      wireframe: makeSampleWireframe("old"),
      quality: "good",
    }),
  });
  assert.equal(await firstSave, null);
  assert.equal(ctrl.isActive(), true);
  assert.equal(ctrl.getState().phase, "place");
  assert.equal(ctrl.getState().wireframe, null);
  assert.equal(savedCalls, 0);

  // 2. Save in epoch 2 (after placing 6 points -> adjust), then cancel before rejection arrives
  for (const [x, y] of [
    [150, 130],
    [810, 135],
    [145, 260],
    [815, 265],
    [875, 370],
    [85, 365],
  ]) {
    ctrl.placePoint({ x: x * 2, y: y * 2 });
  }
  // Resolve the auto-preview request from 6th placement
  deferred[1].resolve({
    ok: true,
    status: 200,
    json: async () => ({
      camera_calibration: makeSampleCalibration(),
      wireframe: makeSampleWireframe("default"),
      quality: "good",
    }),
  });
  await flush();

  const secondSave = ctrl.save();
  assert.equal(deferred.length, 3);
  ctrl.cancel();
  ctrl.open({ sessionId: "sess-3", existingCalibration: null });

  deferred[2].reject(new Error("late failure"));
  assert.equal(await secondSave, null);
  assert.equal(ctrl.isActive(), true);
  assert.equal(ctrl.getState().error, null);
  assert.equal(errorCalls, 0);
  ctrl.destroy();
});

test("Escape is ignored while a modal dialog[open] is displayed", async () => {
  const { api, documentFake } = loadCameraCalibrationModule();
  const canvas = makeFakeCanvas({ width: 960, height: 540 });
  let canceled = 0;

  const ctrl = api.mountCameraCalibrationController({
    sessionId: "sess-1",
    canvas,
    document: documentFake,
    toCanvasPt: (p) => ({ x: p.x * 0.5, y: p.y * 0.5 }),
    toVideoPt: (x, y) => ({ x: x * 2, y: y * 2 }),
    existingCalibration: makeSampleCalibration(),
    existingWireframe: makeSampleWireframe("default"),
    onCancel: () => {
      canceled += 1;
    },
  });

  documentFake.setOpenDialog({ id: "loadDialog", open: true });
  const evWhileOpen = await documentFake.dispatch("keydown", { code: "Escape" });
  assert.equal(evWhileOpen.defaultPrevented(), false);
  assert.equal(ctrl.isActive(), true);
  assert.equal(canceled, 0);

  documentFake.setOpenDialog(null);
  const evAfterClose = await documentFake.dispatch("keydown", { code: "Escape" });
  assert.equal(evAfterClose.defaultPrevented(), true);
  assert.equal(ctrl.isActive(), false);
  assert.equal(canceled, 1);
  ctrl.destroy();
});

test("422 Pydantic validation detail arrays format into readable messages instead of [object Object]", async () => {
  const { api, documentFake } = loadCameraCalibrationModule();
  const canvas = makeFakeCanvas({ width: 960, height: 540 });
  const errors = [];

  const ctrl = api.mountCameraCalibrationController({
    sessionId: "sess-1",
    canvas,
    document: documentFake,
    toCanvasPt: (p) => ({ x: p.x * 0.5, y: p.y * 0.5 }),
    toVideoPt: (x, y) => ({ x: x * 2, y: y * 2 }),
    existingCalibration: makeSampleCalibration(),
    existingWireframe: makeSampleWireframe("default"),
    fetchImpl: async () => ({
      ok: false,
      status: 422,
      json: async () => ({
        detail: [
          {
            type: "less_than_equal",
            loc: ["body", "net_height_m"],
            msg: "Input should be less than or equal to 2.7",
          },
        ],
      }),
    }),
    onError: (msg) => errors.push(msg),
  });

  await ctrl.setNetHeight(3.2);
  assert.equal(ctrl.getState().error, "net_height_m: Input should be less than or equal to 2.7");
  assert.equal(ctrl.getState().error.includes("[object Object]"), false);

  await ctrl.save();
  assert.equal(ctrl.getState().error, "net_height_m: Input should be less than or equal to 2.7");
  assert.equal(errors[0], "net_height_m: Input should be less than or equal to 2.7");
  ctrl.destroy();
});
