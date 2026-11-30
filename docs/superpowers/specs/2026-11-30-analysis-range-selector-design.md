# Analysis Range Selector Design

**Date:** 2026-11-30
**Status:** Implemented

## Intent & Why

Both pipelines (play analysis via `scan_candidate_plays`, serve auto-detect via `_extract_candidate_windows`) run a coarse YOLO pass over the **whole** video (`start_s=0.0, end_s=metadata.duration_s`) before any fine analysis. On a 60–90 min training recording most of that time is warm-up, drills or breaks the user does not care about, and the coarse pass dominates GPU time.

Let the user pick one or more time ranges on the player timeline with a sliding selector, and run inference only inside those ranges.

## Decisions (agreed)

| Question | Decision |
|---|---|
| Upload flow | Clips up to `auto_analyse_max_sec` (120 s) still auto-analyse in full. Longer videos load without analysis and wait for the user to pick ranges. |
| Segments per run | Multiple ranges. |
| Pipelines | Plays **and** Serves honour the ranges. |
| Re-run behaviour | Replace all: clear plays/caches, analyse the new ranges (same as today's `/rerun`). |

## Goals / Non-Goals

### Goals
- Dual-handle range bands drawn over the existing `.timeline-wrap` in `MediaPlayer`, shared by Studio and Serve tabs.
- `ranges` threaded through both coarse scans so decode + inference skip everything outside them.
- Long uploads no longer start a full-video scan automatically.

### Non-Goals
- Trimming/re-encoding the stored video. `ensure_web_playable_mp4` still processes the whole file (needed for playback).
- Merging results across runs (rejected: "replace all").
- Per-range settings (sample fps, server name per range).

## Backend

### Models (`models.py`, `app.py`)
```python
class TimeRange(BaseModel):
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)

class AnalyseRequest(BaseModel):
    ranges: list[TimeRange] | None = Field(default=None, max_length=20)
```
- `AnalysisSession.analysed_ranges: list[tuple[float, float]] | None = None`
  - `None` = never analysed (UI shows "pick ranges" prompt), `[]` impossible, otherwise the normalised ranges last used. Also drives timeline shading of analysed areas.
  - Optional field with default, so existing `session.json` files still load.
- `AutoDetectServesRequest` gains `ranges: list[TimeRange] | None = None`.

### Range normalisation (one shared helper, `video_io.py`)
`normalize_ranges(ranges, duration_s, min_len_s=1.0) -> list[tuple[float, float]]`
- `None`/empty → `[(0.0, duration_s)]` (full video, current behaviour).
- Clamp to `[0, duration_s]`, drop ranges shorter than `min_len_s`, sort, merge overlapping/touching.
- All ranges invalid after clamping → HTTP 400 at the endpoint.

### Pipelines
- `scan_candidate_plays(video_path, calibration, predictor, metadata, ranges)`: loop over ranges; the body of today's function becomes the per-range scan with `start_s/end_s` from the range instead of `0.0/duration_s`. Concatenate windows.
  - Short-range branch: range length `<= short_clip_max_sec` → window is the range itself (mirrors today's short-clip branch).
  - `should_use_nvdec(...)` gets the **range** frame estimate (`len_s * fps`), not the whole-video `frame_count`; otherwise a 30 s slice of a long video would open NVDEC (the PR #7 short-slice issue).
  - Empty fallback `(0.0, min(dur, 6.0))` in `_run_session_analysis` becomes `(r0_start, min(r0_end, r0_start + 6.0))`.
- `_extract_candidate_windows(...)` / `detect_serve_events(..., ranges)`: same per-range loop. Landing triggers are only searched inside ranges; the ±2.5/3.0 s padding may spill past a range edge (clamped to video bounds) so a serve near the edge keeps its pre-serve context.
- Fine-analysis windows already decode by seeking (`_decode_container_frames` seeks to `start_s`), so no change there.

### Endpoints
- `POST /api/sessions/upload` and `/api/sessions/local`: after `probe_video`, when `meta.duration_s > config.auto_analyse_max_sec` (and `skip_analysis` was not requested), return `status="queued"`, `analysed_ranges=None` and run only the web-MP4 transcode in a background task, which flips the session to `ready`. Transcoding a long video inline would block the request for minutes. `_run_session_analysis` clears `analysed_ranges` if analysis fails.
- `POST /api/sessions/{id}/rerun`: accepts optional `AnalyseRequest` body. Normalise, store `analysed_ranges`, schedule `_run_session_analysis(session_id, path, ranges)`. Existing behaviour (no body) = full video.
- `POST /api/serve-sessions/{id}/auto-detect`: normalise `body.ranges` against the linked video's duration, pass to `_run_serve_auto_detect`.

### Config
- `AppConfig.auto_analyse_max_sec: float = 120.0`.

## Frontend

### Whole-video confirm dialog
```html
<dialog id="analyseWholeDialog" class="modal-dialog" aria-labelledby="analyseWholeTitle">
  <form method="dialog" class="modal-card">
    <h3 id="analyseWholeTitle">Analyse the whole video?</h3>
    <p id="analyseWholeBody" class="modal-subtitle"></p>
    <div class="modal-actions">
      <button value="cancel" class="btn btn-ghost" autofocus>Cancel</button>
      <button value="confirm" class="btn btn-primary">Analyse whole video</button>
    </div>
  </form>
</dialog>
```
- Lives once in `index.html` next to `#loadDialog`, shared by both tabs.
- `MediaPlayer.confirmWholeVideo()` → `Promise<boolean>`: returns `true` immediately when ranges exist or `getDuration() <= 120`; otherwise sets body text ("No ranges marked. This scans all 1h 32m and can take several minutes."), `showModal()`, resolves on `close` with `returnValue === "confirm"`.
- Cancel is the autofocused default. `Esc` and backdrop click both cancel (`returnValue` stays `""`).
- Existing global keydown already skips while `dialog[open]`, so `Space`/`I`/`O` do not leak to the player.

### Range selector (in `media_player.js`)
- New overlay `<div class="range-layer">` inside `.timeline-wrap`, above `#timelineCanvas`, below `#seekSlider` thumb. Each range is a band with two handles.
- State: `player.ranges = [{start_s, end_s}]`, shared by both tabs (same video). Methods: `getRanges()`, `setRanges()`, `onRangesChange(cb)`; reset on `loadVideo` of a different source.
- Interaction:
  - **Mark In** / **Mark Out** buttons + `I` / `O` keys: In sets a pending start at the playhead; Out closes the range at the playhead.
  - Drag handles (pointer events, snap to frame via `getFps()`); dragging a band's body moves it.
  - Each handle is `role="slider"` with `aria-valuemin/max/now`, focusable, `←/→` nudge 1 frame, `Shift+←/→` 1 s.
  - Range chip list under the transport (`00:12:30 – 00:18:05 ×`), plus summary "3 ranges · 7m 20s of 1h 32m".
- Analysed ranges (`session.analysed_ranges`) drawn as a thin strip under the timeline track (on top of the played fill) so the user sees what has been covered.
- No `innerHTML`; DOM APIs only (CSP).

### Studio tab (`app.js`)
- `Analyse` button next to rerun: posts `{ranges: player.getRanges()}` to `/rerun`. Label reads "Analyse whole video" with no ranges, "Analyse N range(s)" otherwise.
- Whole-video guard: with no ranges on a video longer than 120 s, open `#analyseWholeDialog` (native `<dialog>`, existing `.modal-dialog` / `.modal-card` styles) before posting. Browser `confirm()` is not used: the frontend hygiene test bans it.
- On session load with `status === "ready" && analysed_ranges === null`: the empty plays list reads "No plays yet. Mark ranges on the timeline, then press Analyse."

### Serve tab (`serve_tab.js`)
- Auto-detect call at `serve_tab.js:1581` adds `ranges: player.getRanges()` to its body.
- Same whole-video guard dialog before auto-detect when no ranges are marked on a video longer than 120 s.

## Testing
- `tests/test_video_io.py`: `normalize_ranges` — None → full, clamp, drop short, merge overlap, all-invalid → `[]`.
- `tests/test_pipeline.py`: `scan_candidate_plays` with `SyntheticColorPredictor` + two ranges → every frame passed to `scan_coarse` has a timestamp inside a range; short range returns itself as window.
- `tests/test_serve_detector.py`: `_extract_candidate_windows` with ranges only triggers within ranges.
- `tests/test_api_security.py` / `test_serve_api.py`: `/rerun` with invalid ranges → 400; >20 ranges → 422; long upload → `status == "queued"` then `ready`, `analysed_ranges is None`, no plays.
- `tests/test_media_player.mjs`: range add / merge / handle clamp logic.

## Risks
- Coarse windows padded past a range edge can still find a play slightly outside the range (intended; documented in UI tooltip).
- Long upload still pays the full `ensure_web_playable_mp4` transcode before the user can pick ranges; out of scope here.
