# Analysis Range Selector Implementation Plan

> **For agentic workers:** Execute task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the user mark one or more time ranges on the shared player timeline and run play analysis and serve auto-detect only inside those ranges. Videos longer than `auto_analyse_max_sec` no longer auto-analyse on upload.

**Architecture:** A pure `normalize_ranges` helper (Python + JS mirror) turns user ranges into sorted, merged, clamped `(start_s, end_s)` tuples. Both coarse scans (`scan_candidate_plays`, `_extract_candidate_windows`) loop over ranges instead of `[0, duration]`. Endpoints `/rerun` and `/auto-detect` accept an optional `ranges` list. `MediaPlayer` owns the range state and draws draggable bands over `.timeline-wrap`, so Studio and Serve share one selection.

**Tech Stack:** FastAPI, Pydantic v2, PyAV, pytest; vanilla ES6, `node:test`.

**Spec:** `docs/superpowers/specs/2026-11-30-analysis-range-selector-design.md`

## Global Constraints

- No new Python/JS dependencies. Run Python via `/home/angus/.local/bin/uv run`.
- No code comments or docstrings in new code (user rule).
- Frontend hygiene enforced by `tests/test_api_security.py::test_static_frontend_and_backend_security_hygiene`: no `innerHTML`, `confirm(`, `alert(`, `prompt(`, `localStorage`, inline `style=` in `index.html`. Use DOM APIs + `classList` + CSS custom properties set via `el.style.setProperty`.
- `ranges=None` must keep today's full-video behaviour everywhere (existing tests stay green unchanged).
- Old `session.json` files without `analysed_ranges` must still load.

## Review Focus

- **NVDEC on short slices:** `should_use_nvdec` must receive the range's frame estimate, not `metadata.frame_count` (regression of PR #7 fix). Pinned in Task 2.
- **Inference outside ranges:** coarse scan must never decode frames outside ranges. Pinned in Task 2 / Task 3 via a recording predictor.
- **Long-upload no-scan:** upload/local of a long video must not schedule `_run_session_analysis`. Pinned in Task 4.
- **Validation at trust boundary:** ranges are user input. Clamped, merged, capped at 20, all-invalid → 400. Pinned in Task 1 / Task 4.

---

### Task 1: `normalize_ranges`, `TimeRange`, config, session field

**Files:**
- Modify: `src/vball_analyser/video_io.py` (add `normalize_ranges`)
- Modify: `src/vball_analyser/models.py:114-132` (`TimeRange`, `AnalysisSession.analysed_ranges`)
- Modify: `src/vball_analyser/config.py:41-56` (`auto_analyse_max_sec: float = 120.0`)
- Test: `tests/test_video_io.py`

**Interfaces:**
```python
def normalize_ranges(
    ranges: Iterable[tuple[float, float]] | None, duration_s: float, min_len_s: float = 1.0
) -> list[tuple[float, float]]

class TimeRange(BaseModel):
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)

AnalysisSession.analysed_ranges: list[tuple[float, float]] | None = None
```

- [ ] **Step 1: Failing tests** in `tests/test_video_io.py`:
  - `None` and `[]` → `[(0.0, duration)]`.
  - `[(50, 70), (-5, 10), (65, 90), (200, 300)]`, duration 120 → `[(0.0, 10.0), (50.0, 90.0)]` (clamp, merge overlap, drop out-of-video).
  - `[(10, 10.5)]` → `[]` (shorter than `min_len_s`).
  - Reversed `(30, 20)` → dropped.
  - Touching ranges `(0, 10), (10, 20)` merge to `(0, 20)`.
  - `AnalysisSession.model_validate` of a dict without `analysed_ranges` → `None`.
- [ ] **Step 2:** `uv run pytest tests/test_video_io.py -v` → FAIL (import error).
- [ ] **Step 3: Implement.**
  ```python
  def normalize_ranges(ranges, duration_s, min_len_s=1.0):
      if not ranges:
          return [(0.0, float(duration_s))]
      clamped = sorted(
          (max(0.0, float(s)), min(float(duration_s), float(e))) for s, e in ranges
      )
      merged: list[tuple[float, float]] = []
      for s, e in clamped:
          if e - s < min_len_s:
              continue
          if merged and s <= merged[-1][1]:
              merged[-1] = (merged[-1][0], max(merged[-1][1], e))
          else:
              merged.append((s, e))
      return merged
  ```
  Note: drop-short happens before merge, so two 0.6 s touching slivers are dropped, which is acceptable.
- [ ] **Step 4:** tests PASS. Commit `feat: add analysis range normalisation and session field`.

---

### Task 2: Range-aware `scan_candidate_plays`

**Files:**
- Modify: `src/vball_analyser/detector.py:759-846`
- Test: `tests/test_pipeline.py`

**Interfaces:**
```python
def scan_candidate_plays(video_path, calibration, predictor, metadata,
                         ranges: list[tuple[float, float]] | None = None) -> list[tuple[float, float]]
def _scan_range(video_path, calibration, predictor, metadata, start_s, end_s) -> list[tuple[float, float]]
```

- [ ] **Step 1: Failing tests** in `tests/test_pipeline.py`:
  - `test_scan_candidate_plays_only_decodes_inside_ranges`: synthetic video ≥ 30 s (`make_synthetic_baseline_video(..., duration_s=30, fps=10)`), wrap `SyntheticColorPredictor` in a recorder that logs every `ts` passed to `scan_coarse`. Ranges `[(2.0, 25.0)]` (> `short_clip_max_sec`) → all recorded ts in `[2.0 - 1/fps, 25.0 + 1/fps]`, and at least one recorded.
  - `test_scan_candidate_plays_short_range_returns_range`: ranges `[(3.0, 8.0)]` on the same video → `[(3.0, 8.0)]`, recorder saw no calls.
  - `test_scan_candidate_plays_nvdec_uses_range_length`: monkeypatch `vball_analyser.detector.should_use_nvdec` to record its arg; metadata with `frame_count=500_000`, range 25 s at 10 fps → recorded arg `== 250`.
- [ ] **Step 2:** `uv run pytest tests/test_pipeline.py -k scan_candidate -v` → FAIL.
- [ ] **Step 3: Implement.**
  - Move the current body into `_scan_range`, replacing:
    - `metadata.duration_s <= short_clip_max_sec` → `end_s - start_s <= DEFAULT_CONFIG.short_clip_max_sec` returning `[(start_s, end_s)]`.
    - `should_use_nvdec(metadata.frame_count)` → `should_use_nvdec(int((end_s - start_s) * metadata.fps))`.
    - `start_s=0.0, end_s=metadata.duration_s` → `start_s, end_s`.
    - empty fallback `(0.0, min(duration, 5.0))` → `(start_s, min(end_s, start_s + 5.0))`.
  - `scan_candidate_plays` returns `[w for s, e in (ranges or [(0.0, metadata.duration_s)]) for w in _scan_range(..., s, e)]`.
- [ ] **Step 4:** full `uv run pytest tests/test_pipeline.py -v` PASS (existing tests unchanged). Commit `feat: limit play coarse scan to selected ranges`.

---

### Task 3: Range-aware serve auto-detect

**Files:**
- Modify: `src/vball_analyser/serve_detector.py:505-547` (`_extract_candidate_windows`), `568-584` (`detect_serve_events`)
- Test: `tests/test_serve_detector.py`

**Interfaces:**
```python
def _extract_candidate_windows(video_path, metadata, net_cal, predictor, net_center_y, net_tape_y,
                               ranges: list[tuple[float, float]] | None = None) -> list[tuple[float, float]]
def detect_serve_events(..., ring_radii_m=None, ranges: list[tuple[float, float]] | None = None) -> list[ServeEvent]
```

- [ ] **Step 1: Failing tests** in `tests/test_serve_detector.py`:
  - Recorder predictor (same pattern as Task 2) + 30 s video, ranges `[(4.0, 28.0)]` → every `scan_coarse` ts inside range.
  - Short range `[(5.0, 12.0)]` → `_extract_candidate_windows` returns `[(5.0, 12.0)]`.
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3: Implement.**
  - Loop over `ranges or [(0.0, metadata.duration_s)]`. Per range: short-range shortcut returns the range; otherwise coarse scan with `start_s/end_s` and `should_use_nvdec(int((e - s) * metadata.fps))`; collect `coarse_balls` per range, run `_select_best_ball_series` + `_find_serve_landing_balls` per range (series must not join across a gap between ranges).
  - Raw windows keep `±2.5/+3.0` padding clamped to `[0, duration]`; merge step runs once over all ranges' windows.
  - `detect_serve_events` forwards `ranges`.
- [ ] **Step 4:** `uv run pytest tests/test_serve_detector.py -v` PASS. Commit `feat: limit serve auto-detect to selected ranges`.

---

### Task 4: API — long-upload gate, `/rerun` ranges, `/auto-detect` ranges

**Files:**
- Modify: `src/vball_analyser/app.py` — request models (`:59-97`), `_run_session_analysis` (`:246-315`), `_schedule_analysis` (`:317`), `upload_video` (`:358`), `load_local_video` (`:430`), `rerun_session_detection` (`:567`), `_run_serve_auto_detect` (`:733`), `trigger_serve_auto_detect` (`:896`)
- Test: `tests/test_api_security.py`, `tests/test_serve_api.py`

**Interfaces:**
```python
class AnalyseRequest(BaseModel):
    ranges: list[TimeRange] | None = Field(default=None, max_length=20)

class AutoDetectServesRequest(BaseModel):
    server_name: str = Field(default="Unassigned", max_length=32)
    ranges: list[TimeRange] | None = Field(default=None, max_length=20)

async def _run_session_analysis(session_id, source_path, ranges: list[tuple[float, float]] | None = None)
async def _run_serve_auto_detect(serve_session_id, server_name, ranges=None)
```

- [ ] **Step 1: Failing tests.**
  - `test_serve_api.py::test_long_local_video_skips_auto_analysis`: `AppConfig(..., auto_analyse_max_sec=1.0)`, 1.5 s clip, `skip_analysis=False` → `status == "queued"`, then polls to `ready` with `analysed_ranges is None`, `plays == []`.
  - Same for `/api/sessions/upload` in `test_api_security.py` (reuse its multipart upload helper).
  - `/rerun` with `{"ranges": [{"start_s": 50, "end_s": 60}]}` on a 1.5 s video → 400 `"No valid ranges"`.
  - `/rerun` with 21 ranges → 422.
  - `/rerun` with `{"ranges": [{"start_s": 0.0, "end_s": 1.4}]}` → 200, `analysed_ranges == [[0.0, 1.4]]`.
  - `/rerun` with `{}` → 200, `analysed_ranges == [[0.0, duration]]` (old frontend call still works).
  - `/auto-detect` with out-of-video ranges → 400; with no `ranges` → 200 (existing `test_duplicate_auto_detect_returns_409` still green).
- [ ] **Step 2:** run both files → FAIL.
- [ ] **Step 3: Implement.**
  - Add `auto_analyse = not skip_analysis and meta.duration_s <= config.auto_analyse_max_sec`. Use `skip = not auto_analyse` wherever `skip_analysis` is read in `upload_video` / `load_local_video` (status, progress, `ensure_web_playable_mp4`, scheduling). Do **not** change the request field semantics.
  - `rerun_session_detection(session_id, request, body: AnalyseRequest | None = None)`:
    `norm = normalize_ranges([(r.start_s, r.end_s) for r in body.ranges] if body and body.ranges else None, session.metadata.duration_s)`; `if not norm: raise HTTPException(400, "No valid ranges inside the video.")`; set `session.analysed_ranges = norm` before save; `_schedule_analysis(session_id, video_path, norm)`.
  - `_run_session_analysis`: pass `ranges` to `scan_candidate_plays`; empty fallback becomes `(ranges[0][0], min(ranges[0][1], ranges[0][0] + 6.0))` with `ranges or [(0.0, duration)]`. On the auto path (upload ≤ threshold) set `analysed_ranges = [(0.0, duration)]` when saving status `scanning`.
  - `trigger_serve_auto_detect`: load linked video session for duration, normalise, 400 if empty, pass to `_run_serve_auto_detect` → `detect_serve_events(..., ranges=ranges)`.
- [ ] **Step 4:** `uv run pytest tests/test_api_security.py tests/test_serve_api.py -v` PASS. Commit `feat: accept analysis ranges on rerun and serve auto-detect`.

---

### Task 5: `MediaPlayer` range selector

**Files:**
- Modify: `src/vball_analyser/static/media_player.js`
- Modify: `src/vball_analyser/static/index.html:178-190` (range layer + controls inside `#mediaPlayerRoot`)
- Modify: `src/vball_analyser/static/styles.css` (`.range-layer`, `.range-band`, `.range-handle`, `.range-chips`, responsive ≤ 640px)
- Test: `tests/test_media_player.mjs`, `tests/test_media_player_frontend.py`

**Interfaces (`window.VBallMediaPlayer`):**
- `normalizeRanges(ranges, durationS, minLenS = 1.0)` → `[{start_s, end_s}]` (mirror of Python; `[]` for empty input, unlike Python, since "no selection" is meaningful in UI).
- `MediaPlayer` additions: `getRanges()`, `setRanges(list)`, `markIn()`, `markOut()`, `clearRanges()`, `removeRange(i)`, `onRangesChange(cb)`, `getAnalysedRanges()`.
- `loadSession` with a **different** `session_id` clears ranges; same id keeps them. `loadSession` reads `videoSession.analysed_ranges` into `_analysedRanges` directly.

**Markup (added after `#seekSlider` inside `.timeline-wrap`, plus a row under transport):**
```html
<div id="rangeLayer" class="range-layer"></div>
...
<div class="range-controls">
  <button id="markInBtn" type="button" title="Mark in (I)">Mark In</button>
  <button id="markOutBtn" type="button" title="Mark out (O)">Mark Out</button>
  <button id="clearRangesBtn" type="button">Clear</button>
  <span id="rangeSummary" class="range-summary"></span>
  <ul id="rangeChips" class="range-chips"></ul>
</div>
```

- [ ] **Step 1: Failing tests** in `tests/test_media_player.mjs` (existing vm + fake DOM harness; extend fakes with `#rangeLayer`, buttons, `#rangeChips`):
  1. `normalizeRanges` matches Python cases from Task 1 (except empty → `[]`).
  2. `markIn()` at t=10, `markOut()` at t=25 → `getRanges()` `[{10,25}]`; `markOut()` before `markIn()` is a no-op; markOut at t < pending in swaps ends.
  3. Overlapping mark merges; change callback fires once per mutation.
  4. Handle drag: simulate `pointerdown`/`pointermove`/`pointerup` on a start handle over a 1000 px layer, duration 100 s → start moves to `clientX/10` snapped to `1/fps`, clamped so `start ≤ end - 1/fps`.
  5. Keyboard: focused handle + `ArrowRight` → +1 frame, `Shift+ArrowRight` → +1 s; global `KeyI`/`KeyO` call markIn/markOut but are ignored in `INPUT`.
  6. `loadSession` with new `session_id` clears ranges; same id keeps them.
  - `tests/test_media_player_frontend.py`: GET `/` contains `id="rangeLayer"`, `id="markInBtn"`, `id="markOutBtn"`, `id="rangeChips"`.
- [ ] **Step 2:** `uv run pytest tests/test_media_player_frontend.py -v` (runs `node --test`) → FAIL.
- [ ] **Step 3: Implement.**
  - State `this._ranges = []`, `this._pendingIn = null`, `this._analysedRanges = []`, `this._rangeListeners = []`.
  - `_renderRanges()`: rebuild `#rangeLayer` children with `document.createElement`; each band `div.range-band` positioned via `el.style.setProperty("--l", pct)` / `("--w", pct)` (CSS uses `left: var(--l); width: var(--w)`); two `div.range-handle` with `role="slider"`, `tabindex="0"`, `aria-label="Range N start|end"`, `aria-valuemin/max/now`, `aria-valuetext` as `mm:ss`. Chips: `li` with `textContent` + remove `button` (`aria-label="Remove range N"`). Summary: `"N ranges · 7m 20s of 1h 32m"`.
  - Pointer drag uses `setPointerCapture`, converts `clientX` via `rangeLayer.getBoundingClientRect()`, snaps with `Math.round(t * fps) / fps`. Dragging band body moves both ends, clamped to `[0, duration]`.
  - The layer is `pointer-events: none`; bands/handles `pointer-events: auto` so seek slider stays usable between bands.
  - `renderTimeline()` draws `_analysedRanges` as a thin strip under the track, after the played fill, before calling `adapter.onRenderTimeline`.
  - Keydown: add `KeyI` / `KeyO` into the existing global handler after the form-field guard.
- [ ] **Step 4:** tests PASS; `node --check` on all static JS passes. Commit `feat: add range selector to shared media player`.

---

### Task 6: Wire Studio + Serve tabs

**Files:**
- Modify: `src/vball_analyser/static/app.js:1474-1490` (rerun → Analyse), session-apply code that sets status text
- Modify: `src/vball_analyser/static/serve_tab.js:1575-1590` (auto-detect body)
- Modify: `src/vball_analyser/static/index.html` (rename rerun button label, add `#analyseWholeDialog` next to `#loadDialog`)
- Modify: `src/vball_analyser/static/media_player.js` (`confirmWholeVideo()`)
- Modify: `src/vball_analyser/static/styles.css` (`.modal-actions` row if not already present)
- Test: `tests/test_media_player_frontend.py`, manual check via `/run`

- [ ] **Step 1: Failing tests:**
  - `tests/test_media_player_frontend.py` asserts `app.js` contains `getRanges()` in the rerun POST, `serve_tab.js` contains `ranges:` in the auto-detect body, and both call `confirmWholeVideo()` (string-level check, same style as existing hygiene tests).
  - GET `/` contains `id="analyseWholeDialog"` with `<form method="dialog">` and buttons `value="cancel"` / `value="confirm"`.
  - `tests/test_media_player.mjs` (extend fake DOM with a fake `<dialog>` exposing `showModal()`, `close(value)`, `returnValue`, `close` event):
    1. ranges present → resolves `true`, `showModal` not called.
    2. no ranges, duration 60 → `true`, no dialog.
    3. no ranges, duration 600 → `showModal` called; `close("confirm")` → `true`; `close("cancel")` → `false`; `close()` (Esc) → `false`.
    4. body text contains formatted duration `10m 0s`.
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3: Implement.**
  - Studio rerun body: `{ ranges: player.getRanges() }` (empty list → send `{}` so the server analyses the full video).
  - Button label tracks selection via `onRangesChange`: `"Analyse whole video"` when no ranges, `"Analyse N range(s)"` otherwise.
  - Before both POSTs (Studio rerun, Serve auto-detect): `if (!(await player.confirmWholeVideo())) return;`
  - When `session.status === "ready" && session.analysed_ranges === null`, the empty plays list reads "No plays yet. Mark ranges on the timeline, then press Analyse." (no separate `#rangeHint` element); while a long video is still being prepared (`queued`, no ranges) it reads "Preparing video...". The Analyse button is enabled whenever the session is not busy.
  - Serve auto-detect body: `{ server_name: srv, ...(ranges.length ? { ranges } : {}) }`.
- [ ] **Step 4:** tests PASS. Commit `feat: send selected ranges from studio and serve tabs`.

---

### Task 7: Verification

- [ ] `uv run pytest -q` all green (GPU smoke tests may skip without CUDA).
- [ ] `node --test tests/test_media_player.mjs` green.
- [ ] Manual (`/run`): load a > 2 min local video in Studio → no scan starts, hint shows; press Analyse with no ranges → dialog opens with Cancel focused, Esc / backdrop / Cancel do nothing, Confirm starts a full scan; mark two ranges, drag a handle, press Analyse → progress runs, plays only near those ranges, analysed area shaded; switch to Serve tab → same ranges visible; auto-detect with ranges completes; keyboard-only: Tab to a handle, arrows nudge, `I`/`O` mark.
- [ ] Check at ≤ 640 px that chips wrap and handles stay ≥ 24 px hit area.
- [ ] Mark spec status `Implemented`.
