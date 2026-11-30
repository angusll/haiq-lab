import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const MEDIA_PLAYER_PATH = path.resolve(
  import.meta.dirname,
  "..",
  "src",
  "vball_analyser",
  "static",
  "media_player.js"
);

function makeClassList(initial = []) {
  const set = new Set(initial);
  return {
    add: (...cls) => cls.forEach((c) => set.add(c)),
    remove: (...cls) => cls.forEach((c) => set.delete(c)),
    toggle: (c, force) => {
      if (force === undefined) {
        if (set.has(c)) { set.delete(c); return false; }
        set.add(c); return true;
      }
      if (force) set.add(c);
      else set.delete(c);
      return Boolean(force);
    },
    contains: (c) => set.has(c),
  };
}

function makeFakeElement(tag, { id = "", classes = [], attrs = {} } = {}) {
  const listeners = new Map();
  const attributes = new Map(Object.entries(attrs));
  const el = {
    tagName: tag.toUpperCase(),
    id,
    classList: makeClassList(classes),
    children: [],
    parentNode: null,
    disabled: false,
    textContent: "",
    value: "0",
    max: "1",
    clientWidth: 800,
    clientHeight: 450,
    width: 0,
    height: 0,
    setAttribute(k, v) { attributes.set(k, String(v)); },
    getAttribute(k) { return attributes.has(k) ? attributes.get(k) : null; },
    hasAttribute(k) { return attributes.has(k); },
    removeAttribute(k) { attributes.delete(k); },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatch(type, ev = {}) {
      for (const fn of listeners.get(type) || []) fn(ev);
    },
    style: { setProperty(k, v) { this[k] = v; } },
    setPointerCapture() {},
    releasePointerCapture() {},
    focus() { this.focused = true; },
    replaceChildren(...kids) {
      for (const c of this.children) c.parentNode = null;
      this.children = [];
      for (const c of kids) this.appendChild(c);
    },
    appendChild(child) {
      if (child.parentNode) {
        child.parentNode.children = child.parentNode.children.filter((c) => c !== child);
      }
      child.parentNode = this;
      this.children.push(child);
      return child;
    },
    getBoundingClientRect() {
      return { left: 100, top: 50, width: this.clientWidth, height: this.clientHeight };
    },
    getContext() {
      return {
        setTransform() {},
        clearRect() {},
        fillRect() {},
        beginPath() {},
        roundRect() {},
        fill() {},
        stroke() {},
        moveTo() {},
        lineTo() {},
        arc() {},
        drawImage: (...args) => { el.drawCalls = (el.drawCalls || 0) + 1; el.lastDraw = args; },
        save() {},
        restore() {},
        fillStyle: "",
        strokeStyle: "",
        lineWidth: 1,
      };
    },
  };
  return el;
}

function makeHarness() {
  const docListeners = new Map();
  const winListeners = new Map();

  const video = makeFakeElement("video", { id: "playerVideo" });
  video.videoWidth = 1280;
  video.videoHeight = 720;
  video.currentTime = 0;
  video.defaultPlaybackRate = 1;
  video.playbackRate = 1;
  video.paused = true;
  video.ended = false;
  video.duration = 20;
  video.src = "";
  video.play = () => {
    video.paused = false;
    video.dispatch("play");
  };
  video.pause = () => {
    video.paused = true;
    video.dispatch("pause");
  };
  video.load = () => {
    // HTML5 media load algorithm resets playbackRate to defaultPlaybackRate
    video.playbackRate = video.defaultPlaybackRate || 1;
  };

  const canvas = makeFakeElement("canvas", { id: "overlayCanvas" });
  const timelineCanvas = makeFakeElement("canvas", { id: "timelineCanvas" });
  timelineCanvas.clientWidth = 400;
  timelineCanvas.clientHeight = 24;
  const seekSlider = makeFakeElement("input", { id: "seekSlider" });
  const timeReadout = makeFakeElement("span", { id: "timeReadout" });
  const stepBack5Btn = makeFakeElement("button", { id: "stepBack5Btn" });
  const stepBack1Btn = makeFakeElement("button", { id: "stepBack1Btn" });
  const playPauseBtn = makeFakeElement("button", { id: "playPauseBtn" });
  const playPauseLabel = makeFakeElement("span", { id: "playPauseLabel" });
  const stepFwd1Btn = makeFakeElement("button", { id: "stepFwd1Btn" });
  const stepFwd5Btn = makeFakeElement("button", { id: "stepFwd5Btn" });
  const emptyState = makeFakeElement("div", { id: "emptyState" });
  const stageDropOverlay = makeFakeElement("div", { id: "stageDropOverlay", classes: ["hidden"] });
  const videoStage = makeFakeElement("div", { id: "videoStage" });
  const rangeLayer = makeFakeElement("div", { id: "rangeLayer" });
  rangeLayer.clientWidth = 1000;
  const markInBtn = makeFakeElement("button", { id: "markInBtn" });
  const markOutBtn = makeFakeElement("button", { id: "markOutBtn" });
  const clearRangesBtn = makeFakeElement("button", { id: "clearRangesBtn" });
  const rangeChips = makeFakeElement("ul", { id: "rangeChips" });
  const rangeSummary = makeFakeElement("span", { id: "rangeSummary" });
  const wholeDialog = makeFakeElement("dialog", { id: "analyseWholeDialog" });
  wholeDialog.open = false;
  wholeDialog.returnValue = "";
  wholeDialog.showModalCalls = 0;
  wholeDialog.showModal = () => { wholeDialog.open = true; wholeDialog.showModalCalls += 1; };
  wholeDialog.close = (value) => {
    if (value !== undefined) wholeDialog.returnValue = value;
    wholeDialog.open = false;
    wholeDialog.dispatch("close");
  };
  const wholeBody = makeFakeElement("p", { id: "analyseWholeBody" });
  const byId = { analyseWholeDialog: wholeDialog, analyseWholeBody: wholeBody };
  const timelineWrap = makeFakeElement("div", { classes: ["timeline-wrap"] });
  const thumb = makeFakeElement("div", { id: "timelineThumb" });
  thumb.hidden = true;
  const thumbCanvas = makeFakeElement("canvas", { id: "timelineThumbCanvas" });
  thumbCanvas.width = 160;
  thumbCanvas.height = 90;
  const thumbTime = makeFakeElement("span", { id: "timelineThumbTime" });

  const speed025 = makeFakeElement("button", { classes: ["speed-btn"], attrs: { "data-speed": "0.25", "aria-pressed": "false" } });
  const speed05 = makeFakeElement("button", { classes: ["speed-btn"], attrs: { "data-speed": "0.5", "aria-pressed": "false" } });
  const speed1 = makeFakeElement("button", { classes: ["speed-btn", "active"], attrs: { "data-speed": "1", "aria-pressed": "true" } });
  const externalFormationBtn = makeFakeElement("button", {
    classes: ["speed-btn", "serve-formation-btn", "active"],
    attrs: { "data-formation": "3" },
  });

  const bySelector = {
    "#playerVideo": video,
    "#overlayCanvas": canvas,
    "#timelineCanvas": timelineCanvas,
    "#seekSlider": seekSlider,
    "#timeReadout": timeReadout,
    "#stepBack5Btn": stepBack5Btn,
    "#stepBack1Btn": stepBack1Btn,
    "#playPauseBtn": playPauseBtn,
    "#playPauseLabel": playPauseLabel,
    "#stepFwd1Btn": stepFwd1Btn,
    "#stepFwd5Btn": stepFwd5Btn,
    "#emptyState": emptyState,
    "#stageDropOverlay": stageDropOverlay,
    "#videoStage": videoStage,
    "#rangeLayer": rangeLayer,
    "#markInBtn": markInBtn,
    "#markOutBtn": markOutBtn,
    "#clearRangesBtn": clearRangesBtn,
    "#rangeChips": rangeChips,
    "#rangeSummary": rangeSummary,
    ".timeline-wrap": timelineWrap,
    "#timelineThumb": thumb,
    "#timelineThumbCanvas": thumbCanvas,
    "#timelineThumbTime": thumbTime,
  };

  const root = makeFakeElement("div", { id: "mediaPlayerRoot", classes: ["media-player"] });
  root.querySelector = (sel) => bySelector[sel] || null;
  root.querySelectorAll = (sel) => (sel === ".speed-btn" ? [speed025, speed05, speed1] : []);

  const studioSlot = makeFakeElement("div", { id: "studioPlayerSlot" });
  const serveSlot = makeFakeElement("div", { id: "servePlayerSlot" });
  studioSlot.appendChild(root);

  let openDialog = null;
  const documentFake = {
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
    dispatch(type, ev) {
      for (const fn of docListeners.get(type) || []) fn(ev);
    },
    querySelector(sel) {
      if (sel === "dialog[open]") return openDialog;
      return null;
    },
    querySelectorAll(sel) {
      if (sel === ".speed-btn") return [speed025, speed05, speed1, externalFormationBtn];
      return [];
    },
    setOpenDialog(d) { openDialog = d; },
    createElement(tag) { return makeFakeElement(tag); },
    getElementById(id) { return byId[id] || null; },
  };

  const rafQueue = [];
  const windowFake = {
    devicePixelRatio: 1,
    addEventListener(type, fn) {
      if (!winListeners.has(type)) winListeners.set(type, []);
      winListeners.get(type).push(fn);
    },
    requestAnimationFrame: (cb) => {
      rafQueue.push(cb);
      return rafQueue.length;
    },
  };
  windowFake.window = windowFake;

  const sandbox = {
    window: windowFake,
    document: documentFake,
    requestAnimationFrame: windowFake.requestAnimationFrame,
    Math,
    Number,
    String,
    Boolean,
    Array,
    Object,
    encodeURIComponent,
    parseFloat,
    parseInt,
    isFinite,
  };
  sandbox.globalThis = sandbox;

  const code = fs.readFileSync(MEDIA_PLAYER_PATH, "utf-8");
  vm.runInNewContext(code, sandbox, { filename: "media_player.js" });

  const player = new windowFake.VBallMediaPlayer.MediaPlayer(root);
  return {
    player,
    root,
    video,
    canvas,
    seekSlider,
    timeReadout,
    emptyState,
    speed025,
    speed05,
    speed1,
    externalFormationBtn,
    studioSlot,
    serveSlot,
    documentFake,
    rafQueue,
    rangeLayer,
    markInBtn,
    markOutBtn,
    clearRangesBtn,
    rangeChips,
    rangeSummary,
    wholeDialog,
    wholeBody,
    timelineWrap,
    thumb,
    thumbCanvas,
    thumbTime,
    thumbVideo: player.thumbVideo,
    VBallMediaPlayer: windowFake.VBallMediaPlayer,
  };
}

test("loadSession preserves currentTime and playbackRate when session_id is unchanged", () => {
  const h = makeHarness();
  const sessA = { session_id: "sess-1", metadata: { fps: 30, duration_s: 20, width: 1280, height: 720 } };
  const sessB = { session_id: "sess-2", metadata: { fps: 60, duration_s: 10, width: 1280, height: 720 } };

  assert.equal(h.player.loadSession(sessA, { resetTime: true }), true);
  assert.equal(h.video.src, "/api/sessions/sess-1/video");

  h.player.seekToTime(7.5);
  h.player.setPlaybackRate(0.5);
  assert.equal(h.player.loadSession(sessA, { resetTime: false }), false);
  assert.equal(h.player.getCurrentTime(), 7.5);
  assert.equal(h.video.playbackRate, 0.5);

  assert.equal(h.player.loadSession(sessB, { resetTime: true }), true);
  assert.equal(h.video.src, "/api/sessions/sess-2/video");
  assert.equal(h.player.getFps(), 60);
});

test("mountTo pauses playback, reparents root, swaps adapter, and renders", () => {
  const h = makeHarness();
  h.player.loadSession({ session_id: "sess-1", metadata: { fps: 30, duration_s: 20, width: 1280, height: 720 } });
  h.player.play();
  assert.equal(h.video.paused, false);

  let overlayCalls = 0;
  let timelineCalls = 0;
  h.player.mountTo(h.serveSlot, {
    showEmptyState: false,
    onRenderOverlay: () => { overlayCalls += 1; },
    onRenderTimeline: () => { timelineCalls += 1; },
  });

  assert.equal(h.video.paused, true);
  assert.equal(h.root.parentNode, h.serveSlot);
  assert.equal(h.emptyState.classList.contains("hidden"), true);
  assert.ok(overlayCalls >= 1);
  assert.ok(timelineCalls >= 1);
});

test("speed buttons are scoped to MediaPlayer root and do not touch external formation buttons", () => {
  const h = makeHarness();
  h.speed05.dispatch("click");
  assert.equal(h.video.playbackRate, 0.5);
  assert.equal(h.speed05.classList.contains("active"), true);
  assert.equal(h.speed1.classList.contains("active"), false);
  assert.equal(h.externalFormationBtn.classList.contains("active"), true);
});

test("stepFrames and jumpToFrame clamp within [0, duration]", () => {
  const h = makeHarness();
  h.player.loadSession({ session_id: "sess-1", metadata: { fps: 25, duration_s: 10, width: 1280, height: 720 } });

  h.player.jumpToFrame(50);
  assert.equal(h.player.getCurrentTime(), 2);
  assert.equal(h.player.getCurrentFrame(), 50);

  h.player.stepFrames(-100);
  assert.equal(h.player.getCurrentTime(), 0);

  h.player.stepFrames(500);
  assert.equal(h.player.getCurrentTime(), 10);
});

test("toCanvasPt and toVideoPt round-trip accurately", () => {
  const h = makeHarness();
  h.player.loadSession({ session_id: "sess-1", metadata: { fps: 30, duration_s: 10, width: 1280, height: 720 } });

  const orig = { x: 640, y: 360 };
  const canvasPt = h.player.toCanvasPt(orig);
  // getBoundingClientRect() has left=100, top=50
  const roundTrip = h.player.toVideoPt(100 + canvasPt.x, 50 + canvasPt.y);
  assert.ok(Math.abs(roundTrip.x - orig.x) < 1e-6);
  assert.ok(Math.abs(roundTrip.y - orig.y) < 1e-6);
});

test("keyboard shortcuts work in both tabs and ignore form inputs", () => {
  const h = makeHarness();
  h.player.loadSession({ session_id: "sess-1", metadata: { fps: 30, duration_s: 10, width: 1280, height: 720 } });
  let customKeys = 0;
  h.player.mountTo(h.serveSlot, {
    onKeyDown: () => { customKeys += 1; },
  });

  // Ignored inside INPUT
  let prevented = false;
  h.documentFake.dispatch("keydown", {
    code: "Space",
    target: { tagName: "INPUT" },
    preventDefault: () => { prevented = true; },
  });
  assert.equal(prevented, false);
  assert.equal(h.video.paused, true);

  // Space toggles playback on non-input target
  h.documentFake.dispatch("keydown", {
    code: "Space",
    target: { tagName: "BODY" },
    preventDefault: () => { prevented = true; },
  });
  assert.equal(prevented, true);
  assert.equal(h.video.paused, false);

  // ArrowRight steps +1 frame and pauses
  h.documentFake.dispatch("keydown", {
    code: "ArrowRight",
    target: { tagName: "BODY" },
    preventDefault: () => {},
  });
  assert.equal(h.video.paused, true);
  assert.equal(h.player.getCurrentFrame(), 1);
  assert.ok(customKeys >= 2);
});

test("playbackRate persists across clear(), loadSession(newSess), and loadedmetadata", () => {
  const h = makeHarness();
  h.player.loadSession({ session_id: "sess-1", metadata: { fps: 30, duration_s: 20, width: 1280, height: 720 } });
  h.player.setPlaybackRate(0.5);
  assert.equal(h.video.playbackRate, 0.5);

  h.player.clear();
  h.player.loadSession({ session_id: "sess-2", metadata: { fps: 30, duration_s: 15, width: 1280, height: 720 } }, { resetTime: true });
  h.video.dispatch("loadedmetadata");
  assert.equal(h.video.playbackRate, 0.5);
  assert.equal(h.speed05.classList.contains("active"), true);
});

test("rapid play/pause/play does not spawn duplicate rAF render loops", () => {
  const h = makeHarness();
  h.player.loadSession({ session_id: "sess-1", metadata: { fps: 30, duration_s: 10, width: 1280, height: 720 } });
  let renderCalls = 0;
  h.player.mountTo(h.studioSlot, { onRenderOverlay: () => { renderCalls += 1; } });

  h.player.play(); // queues raf #1
  h.player.pause();
  h.player.play(); // queues raf #2

  // Drain the first two queued callbacks; stale raf #1 must NOT render or reschedule
  renderCalls = 0;
  const firstBatch = h.rafQueue.splice(0, h.rafQueue.length);
  for (const cb of firstBatch) cb();

  assert.equal(renderCalls, 1);
  assert.equal(h.rafQueue.length, 1);
});

test("loadSession with partial metadata resets stale fps from previous video", () => {
  const h = makeHarness();
  h.player.loadSession({ session_id: "sess-60", metadata: { fps: 60, duration_s: 10, width: 1920, height: 1080 } });
  assert.equal(h.player.getFps(), 60);

  h.player.loadSession({ session_id: "sess-partial", metadata: {} }, { resetTime: true });
  assert.equal(h.player.getFps(), 30);
});

test("keyboard shortcuts ignore modifier keys, Space repeat, focused buttons, and open dialogs", () => {
  const h = makeHarness();
  h.player.loadSession({ session_id: "sess-1", metadata: { fps: 30, duration_s: 10, width: 1280, height: 720 } });

  // Alt+ArrowRight must be ignored
  let prevented = false;
  h.documentFake.dispatch("keydown", {
    code: "ArrowRight",
    altKey: true,
    target: { tagName: "BODY" },
    preventDefault: () => { prevented = true; },
  });
  assert.equal(prevented, false);
  assert.equal(h.player.getCurrentFrame(), 0);

  // Space on focused BUTTON must not hijack button activation
  h.documentFake.dispatch("keydown", {
    code: "Space",
    target: { tagName: "BUTTON" },
    preventDefault: () => { prevented = true; },
  });
  assert.equal(prevented, false);
  assert.equal(h.video.paused, true);

  // Space autorepeat must not toggle playback
  h.documentFake.dispatch("keydown", {
    code: "Space",
    repeat: true,
    target: { tagName: "BODY" },
    preventDefault: () => { prevented = true; },
  });
  assert.equal(h.video.paused, true);

  // Open <dialog> blocks transport shortcuts
  h.documentFake.setOpenDialog({ open: true });
  h.documentFake.dispatch("keydown", {
    code: "Space",
    target: { tagName: "BODY" },
    preventDefault: () => { prevented = true; },
  });
  assert.equal(h.video.paused, true);
  h.documentFake.setOpenDialog(null);

  // Hidden root (e.g., Serve manual-only mode) ignores transport shortcuts
  h.root.closest = (sel) => (sel === ".hidden" ? { id: "serveVideoCard" } : null);
  h.documentFake.dispatch("keydown", {
    code: "Space",
    target: { tagName: "BODY" },
    preventDefault: () => { prevented = true; },
  });
  assert.equal(h.video.paused, true);
  h.root.closest = () => null;

  // Focused #seekSlider still allows Space and ArrowRight transport shortcuts
  h.documentFake.dispatch("keydown", {
    code: "ArrowRight",
    target: h.seekSlider,
    preventDefault: () => { prevented = true; },
  });
  assert.equal(h.player.getCurrentFrame(), 1);

  h.documentFake.dispatch("keydown", {
    code: "Space",
    target: h.seekSlider,
    preventDefault: () => { prevented = true; },
  });
  assert.equal(h.video.paused, false);
});

test("loadSession resets seekSlider.value when switching videos with resetTime: false, and play() catches rejections", async () => {
  const h = makeHarness();
  h.player.loadSession({ session_id: "sess-a", metadata: { fps: 30, duration_s: 12, width: 1280, height: 720 } }, { resetTime: true });
  h.player.seekToTime(5.0);
  assert.equal(h.seekSlider.value, "5");

  h.player.loadSession({ session_id: "sess-b", metadata: { fps: 30, duration_s: 12, width: 1280, height: 720 } }, { resetTime: false });
  assert.equal(h.seekSlider.value, "0");

  // play() returning a rejected Promise must not throw an unhandled rejection
  h.video.play = () => Promise.reject(new Error("AbortError"));
  h.player.play();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(h.video.paused, true);
});

function loadLong(h, extra = {}) {
  h.player.loadSession({ session_id: "long", metadata: { fps: 10, duration_s: 100, width: 1280, height: 720 }, ...extra });
}

function plain(ranges) {
  return JSON.parse(JSON.stringify(ranges));
}

function ev(extra = {}) {
  return { pointerId: 1, preventDefault() {}, stopPropagation() {}, ...extra };
}

test("normalizeRanges clamps, merges, and drops short or reversed ranges", () => {
  const { normalizeRanges } = makeHarness().VBallMediaPlayer;
  assert.deepEqual(plain(normalizeRanges([], 120)), []);
  assert.deepEqual(
    plain(normalizeRanges([{ start_s: 50, end_s: 70 }, { start_s: -5, end_s: 10 }, { start_s: 65, end_s: 90 }, { start_s: 200, end_s: 300 }], 120)),
    [{ start_s: 0, end_s: 10 }, { start_s: 50, end_s: 90 }]
  );
  assert.deepEqual(plain(normalizeRanges([{ start_s: 10, end_s: 10.5 }], 120)), []);
  assert.deepEqual(plain(normalizeRanges([{ start_s: 30, end_s: 20 }], 120)), []);
  assert.deepEqual(plain(normalizeRanges([{ start_s: 10, end_s: 20 }, { start_s: 0, end_s: 10 }], 120)), [{ start_s: 0, end_s: 20 }]);
});

test("markIn/markOut create ranges, merge overlaps, and notify once per change", () => {
  const h = makeHarness();
  loadLong(h);
  let calls = 0;
  h.player.onRangesChange(() => { calls += 1; });

  h.player.markOut();
  assert.deepEqual(plain(h.player.getRanges()), []);
  assert.equal(calls, 0);

  h.player.seekToTime(10);
  h.player.markIn();
  h.player.seekToTime(25);
  h.player.markOut();
  assert.deepEqual(plain(h.player.getRanges()), [{ start_s: 10, end_s: 25 }]);
  assert.equal(calls, 1);

  h.player.seekToTime(40);
  h.player.markIn();
  h.player.seekToTime(20);
  h.player.markOut();
  assert.deepEqual(plain(h.player.getRanges()), [{ start_s: 10, end_s: 40 }]);
  assert.equal(calls, 2);

  assert.equal(h.rangeLayer.children.length, 1);
  assert.equal(h.rangeChips.children.length, 1);
  assert.match(h.rangeSummary.textContent, /1 range/);

  h.player.clearRanges();
  assert.deepEqual(plain(h.player.getRanges()), []);
  assert.equal(h.rangeLayer.children.length, 0);
});

test("buttons and I/O keys mark ranges; keys ignored in inputs", () => {
  const h = makeHarness();
  loadLong(h);
  h.player.seekToTime(5);
  h.markInBtn.dispatch("click");
  h.player.seekToTime(15);
  h.markOutBtn.dispatch("click");
  assert.deepEqual(plain(h.player.getRanges()), [{ start_s: 5, end_s: 15 }]);

  h.player.seekToTime(30);
  h.documentFake.dispatch("keydown", ev({ code: "KeyI", target: { tagName: "INPUT" } }));
  h.documentFake.dispatch("keydown", ev({ code: "KeyO", target: { tagName: "BODY" } }));
  assert.equal(h.player.getRanges().length, 1);

  h.documentFake.dispatch("keydown", ev({ code: "KeyI", target: { tagName: "BODY" } }));
  h.player.seekToTime(45);
  h.documentFake.dispatch("keydown", ev({ code: "KeyO", target: { tagName: "BODY" } }));
  assert.deepEqual(plain(h.player.getRanges()), [{ start_s: 5, end_s: 15 }, { start_s: 30, end_s: 45 }]);

  h.rangeChips.children[0].children[1].dispatch("click");
  assert.deepEqual(plain(h.player.getRanges()), [{ start_s: 30, end_s: 45 }]);
});

test("dragging handles snaps to frames and keeps start before end", () => {
  const h = makeHarness();
  loadLong(h);
  h.player.setRanges([{ start_s: 10, end_s: 50 }]);
  const band = h.rangeLayer.children[0];
  const [startHandle, endHandle] = band.children;

  startHandle.dispatch("pointerdown", ev({ clientX: 100 + 200 }));
  startHandle.dispatch("pointermove", ev({ clientX: 100 + 203.4 }));
  startHandle.dispatch("pointerup", ev({ clientX: 100 + 203.4 }));
  assert.deepEqual(plain(h.player.getRanges()), [{ start_s: 20.3, end_s: 50 }]);

  const [s2] = h.rangeLayer.children[0].children;
  s2.dispatch("pointerdown", ev({ clientX: 100 + 203 }));
  s2.dispatch("pointermove", ev({ clientX: 100 + 900 }));
  s2.dispatch("pointerup", ev({ clientX: 100 + 900 }));
  assert.deepEqual(plain(h.player.getRanges()), [{ start_s: 49, end_s: 50 }]);
  assert.ok(endHandle);
});

test("dragging a band body moves both ends within the video", () => {
  const h = makeHarness();
  loadLong(h);
  h.player.setRanges([{ start_s: 10, end_s: 30 }]);
  const band = h.rangeLayer.children[0];
  band.dispatch("pointerdown", ev({ clientX: 100 + 200 }));
  band.dispatch("pointermove", ev({ clientX: 100 + 300 }));
  band.dispatch("pointerup", ev({ clientX: 100 + 300 }));
  assert.deepEqual(plain(h.player.getRanges()), [{ start_s: 20, end_s: 40 }]);

  const band2 = h.rangeLayer.children[0];
  band2.dispatch("pointerdown", ev({ clientX: 100 + 300 }));
  band2.dispatch("pointermove", ev({ clientX: 100 + 2000 }));
  band2.dispatch("pointerup", ev({ clientX: 100 + 2000 }));
  assert.deepEqual(plain(h.player.getRanges()), [{ start_s: 80, end_s: 100 }]);
});

test("markIn shows a pending band that tracks the playhead until markOut", () => {
  const h = makeHarness();
  loadLong(h);
  h.player.seekToTime(20);
  h.player.markIn();
  assert.equal(h.rangeLayer.children.length, 1);
  const pending = h.rangeLayer.children[0];
  assert.equal(pending.classList.contains("is-pending"), true);
  assert.equal(pending.children.length, 2);
  assert.equal(pending.style["--l"], "20%");
  assert.equal(pending.style["--w"], "0%");

  h.player.seekToTime(35);
  assert.equal(pending.style["--w"], "15%");
  h.player.seekToTime(10);
  assert.equal(pending.style["--l"], "10%");
  assert.equal(pending.style["--w"], "10%");

  h.player.seekToTime(30);
  h.player.markOut();
  assert.equal(h.rangeLayer.children.length, 1);
  assert.equal(h.rangeLayer.children[0].classList.contains("is-pending"), false);
});

test("timeline hover shows a thumbnail seeked to the latest hovered time", () => {
  const h = makeHarness();
  loadLong(h);
  assert.equal(h.thumbVideo.src, h.video.src);

  h.timelineWrap.dispatch("pointermove", ev({ clientX: 100 + 250 }));
  assert.equal(h.thumb.hidden, false);
  assert.equal(h.thumb.style["--x"], "0.25");
  assert.equal(h.thumbVideo.currentTime, 25);

  h.timelineWrap.dispatch("pointermove", ev({ clientX: 100 + 300 }));
  h.timelineWrap.dispatch("pointermove", ev({ clientX: 100 + 400 }));
  assert.equal(h.thumbVideo.currentTime, 25);

  h.thumbVideo.dispatch("seeked");
  assert.equal(h.thumbCanvas.drawCalls, 1);
  assert.equal(h.thumbVideo.currentTime, 40);
  h.thumbVideo.dispatch("seeked");
  assert.equal(h.thumbCanvas.drawCalls, 2);

  h.timelineWrap.dispatch("pointerleave", ev({}));
  assert.equal(h.thumb.hidden, true);
});

test("dragging a range handle previews the dragged edge", () => {
  const h = makeHarness();
  loadLong(h);
  h.player.setRanges([{ start_s: 10, end_s: 50 }]);
  const [, endHandle] = h.rangeLayer.children[0].children;
  endHandle.dispatch("pointerdown", ev({ clientX: 100 + 500 }));
  endHandle.dispatch("pointermove", ev({ clientX: 100 + 700 }));
  h.timelineWrap.dispatch("pointermove", ev({ clientX: 100 + 700 }));
  assert.equal(h.thumbVideo.currentTime, 70);
  h.timelineWrap.dispatch("pointerleave", ev({}));
  assert.equal(h.thumb.hidden, false);
  endHandle.dispatch("pointerup", ev({ clientX: 100 + 700 }));
});

test("handle keyboard nudges by a frame or a second and exposes slider aria", () => {
  const h = makeHarness();
  loadLong(h);
  h.player.setRanges([{ start_s: 10, end_s: 50 }]);
  let [startHandle] = h.rangeLayer.children[0].children;
  assert.equal(startHandle.getAttribute("role"), "slider");
  assert.equal(startHandle.getAttribute("aria-valuenow"), "10");

  startHandle.dispatch("keydown", ev({ code: "ArrowRight" }));
  assert.deepEqual(plain(h.player.getRanges()), [{ start_s: 10.1, end_s: 50 }]);
  [startHandle] = h.rangeLayer.children[0].children;
  startHandle.dispatch("keydown", ev({ code: "ArrowLeft", shiftKey: true }));
  assert.deepEqual(plain(h.player.getRanges()), [{ start_s: 9.1, end_s: 50 }]);
});

test("handle keyboard merge keeps focus on the merged range", () => {
  const h = makeHarness();
  loadLong(h);
  h.player.setRanges([{ start_s: 10, end_s: 20 }, { start_s: 21, end_s: 30 }, { start_s: 40, end_s: 50 }]);
  const [bStart] = h.rangeLayer.children[1].children;
  bStart.dispatch("keydown", ev({ code: "ArrowLeft", shiftKey: true }));
  assert.deepEqual(plain(h.player.getRanges()), [{ start_s: 10, end_s: 30 }, { start_s: 40, end_s: 50 }]);
  assert.equal(h.rangeLayer.children[0].children[0].focused, true);
  assert.notEqual(h.rangeLayer.children[1].children[0].focused, true);
});

test("markOut stretches a sub-second range to the minimum length", () => {
  const h = makeHarness();
  loadLong(h);
  h.player.seekToTime(10);
  h.player.markIn();
  h.player.seekToTime(10.3);
  h.player.markOut();
  assert.deepEqual(plain(h.player.getRanges()), [{ start_s: 10, end_s: 11 }]);

  h.player.seekToTime(99.8);
  h.player.markIn();
  h.player.markOut();
  assert.deepEqual(plain(h.player.getRanges()), [{ start_s: 10, end_s: 11 }, { start_s: 99, end_s: 100 }]);
});

test("loadSession clears ranges for a new video, keeps them for the same one, and reads analysed ranges", () => {
  const h = makeHarness();
  loadLong(h);
  h.player.setRanges([{ start_s: 10, end_s: 50 }]);
  loadLong(h, { analysed_ranges: [[0, 20]] });
  assert.equal(h.player.getRanges().length, 1);
  assert.deepEqual(plain(h.player.getAnalysedRanges()), [{ start_s: 0, end_s: 20 }]);

  h.player.loadSession({ session_id: "other", metadata: { fps: 10, duration_s: 100 } });
  assert.deepEqual(plain(h.player.getRanges()), []);
  assert.deepEqual(plain(h.player.getAnalysedRanges()), []);
});

test("confirmWholeVideo skips the dialog when ranges exist or the video is short", async () => {
  const h = makeHarness();
  loadLong(h);
  h.player.setRanges([{ start_s: 10, end_s: 20 }]);
  assert.equal(await h.player.confirmWholeVideo(), true);
  h.player.loadSession({ session_id: "short", metadata: { fps: 10, duration_s: 60 } });
  assert.equal(await h.player.confirmWholeVideo(), true);
  assert.equal(h.wholeDialog.showModalCalls, 0);
});

test("confirmWholeVideo opens the dialog for long videos and resolves by button", async () => {
  const h = makeHarness();
  h.player.loadSession({ session_id: "long", metadata: { fps: 10, duration_s: 600 } });

  const confirmed = h.player.confirmWholeVideo();
  assert.equal(h.wholeDialog.showModalCalls, 1);
  assert.match(h.wholeBody.textContent, /10m 0s/);
  h.wholeDialog.close("confirm");
  assert.equal(await confirmed, true);

  const cancelled = h.player.confirmWholeVideo();
  h.wholeDialog.close("cancel");
  assert.equal(await cancelled, false);

  const escaped = h.player.confirmWholeVideo();
  h.wholeDialog.close();
  assert.equal(await escaped, false);

  const backdrop = h.player.confirmWholeVideo();
  h.wholeDialog.dispatch("click", { target: h.wholeDialog });
  assert.equal(await backdrop, false);
});
