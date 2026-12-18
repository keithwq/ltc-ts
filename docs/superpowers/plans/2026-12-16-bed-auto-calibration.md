# Bed Auto-Calibration & Precision Quad Editing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver automatic oblique-bed calibration and lean 4-corner quad fine-tuning specifically for internal company algorithm validation and device debugging (`ts` workbench: CLI diagnostics, replay/live debug console, and 30s hardware alignment self-check), keeping the core `bed_calibrator.py` engine clean and UI-agnostic for reuse in a separate monitoring/client workspace.

**Architecture:** A single pure-NumPy fitting engine (`bed_calibrator.py`) accumulates solo low-motion lying thermal footprints + post-departure mattress warmth with dual-track K6 radar gating and multi-cluster ambiguity detection, then fits an oriented 4-point `BedROI.polygon` via weighted PCA + adaptive mattress expansion. Both `install_check.py` (30s live self-check) and `server.py` / CLI scripts reuse this engine, while `web/app.js` upgrades to explicit confirm-before-save 4-corner `PointerEvent` editing under strict anti-clutter UI rules.

**Tech Stack:** Python 3.11+, NumPy, aiohttp, vanilla JS/HTML/CSS (`Canvas 2D`, `PointerEvent`), pytest / unittest.

**Spec:** `docs/superpowers/specs/2026-12-16-bed-auto-calibration-design.md`

## Global Constraints

- Sensor coordinates are always raw `160 × 120` (`x ∈ [0, 159]`, `y ∈ [0, 119]`), independent of frontend `rotation` (`0/90/180/270`) and `flipH`.
- Pure NumPy + Python stdlib only; no new pip dependencies; Python 3.11+ compatible; `scripts/build_linux.py` runtime whitelist must include every new runtime module.
- Live single-frame accumulator overhead `< 0.5 ms/frame`; offline replay auto-detect (up to 200 sampled frames) `< 1.0 s` and executed off the asyncio event loop (`run_in_executor`).
- Backward compatibility: `BedROI.to_dict()` keeps `{"x0", "y0", "x1", "y1"}`, includes `"polygon"` only when `has_polygon`, and includes `"source"` only when `source != "manual"`; existing `tests_unit/` must pass with zero regressions.
- Scope boundary: `ts` is strictly an internal company R&D debugging & algorithm-validation workbench; do not add end-user monitoring/supervision workflows or mobile field-installer onboarding UX (those belong in a separate client workspace).
- Anti-overload UI: no new persistent topbar buttons; non-edit canvas shows minimal outline + short label (`床区` / `床区 28%`); edit/preview banner stays single-line with at most 3 action buttons and 1 primary metric (`占比 XX%`), disclosing angle/confidence/warnings progressively.
- Never silently overwrite saved `BedROI` on Web UI (preview + explicit confirm); never hallucinate a bed on empty/walk-only clips (`INSUFFICIENT_DATA`).
- Note on Git commits: the repository currently has unrelated unstaged user edits; stage ONLY the explicit files touched by each task (never `git add -A` or `git commit -a`).

## Review Focus

1. **Degenerate / self-intersecting polygons (`area < 16 px` or collinear points)** dragged in UI or posted to `/api/analytics/config`: `BedROI.from_dict()` must reject them cleanly (`None`), and UI must block saving degenerate polygons with a brief warning instead of saving a 0-area bed. *(Pinned in Task 1 & Task 5)*
2. **Canvas `rotation` (`90°/180°/270°`) + `flipH` during corner drag & quad translation**: dragging handle `i` or translating the quad on a rotated/mirrored canvas must move visually in pointer direction while persisting exact clamped raw `160×120` sensor coordinates. *(Pinned in Task 5)*
3. **Scope/device switch or mode switch (`live ↔ replay`) during active `auto_live` or draft edit**: must immediately cancel/discard in-flight draft and stop any active live calibration session so a candidate bed from Device A can never save onto Device B or a replay dataset. *(Pinned in Task 4 & Task 5)*
4. **Concurrent conflict between 30s `install_check` and 15s `auto_live`**: starting one while the other is `RUNNING` must cleanly stop the prior session before starting the new one so live frames are never double-fed or raced. *(Pinned in Task 4)*
5. **Short/empty/walk-only datasets (`0..3` frames or zero lying evidence)** passed to `POST /api/analytics/bed/auto_replay` or CLI `--auto-bed`: must return structured `ok=False, status="INSUFFICIENT_DATA"` with Chinese summary (HTTP 200 on API, clean exit with message on CLI, never divide-by-zero or unhandled traceback). *(Pinned in Task 2, Task 4 & Task 6)*

---

### Task 1: `BedROI` Exact Polygon Area & `source` Metadata

**Files:**
- Modify: `src/thermal_kit/analytics/config.py:42-172`
- Modify: `src/thermal_kit/analytics/__init__.py` (export `VALID_BED_ROI_SOURCES` if helpful)
- Test: `tests_unit/test_bed_calibrator.py` (create)

**Interfaces:**
- Consumes: `WIDTH`, `HEIGHT`, `BedROI.build_mask()` in `src/thermal_kit/analytics/config.py`
- Produces:
  - `VALID_BED_ROI_SOURCES: tuple[str, ...] = ("manual", "auto_install_check", "auto_live", "auto_replay")`
  - `BedROI(x0: int, y0: int, x1: int, y1: int, polygon: list[tuple[int, int]] | None = None, source: str = "manual")`
  - `BedROI.area -> int` (exact `int(self.build_mask().sum())` when `has_polygon`, else `self.width * self.height`)
  - `BedROI.to_dict() -> dict[str, Any]` (sparse `"polygon"` and sparse `"source"` omitted when `"manual"`)
  - `BedROI.from_dict(data) -> BedROI | None` (rejects polygons with `area < 16`, normalizes unknown `source` to `"manual"`)

- [ ] **Step 1: Write failing unit tests in `tests_unit/test_bed_calibrator.py`**

```python
def test_bed_roi_polygon_exact_area_vs_aabb():
    # Diagonal diamond/rotated quad inside (20,20)-(100,100): AABB is 81*81=6561, true polygon is ~half
    diamond = BedROI(20, 20, 100, 100, polygon=[(60, 20), (100, 60), (60, 100), (20, 60)])
    assert 3000 <= diamond.area <= 3400
    assert diamond.area == int(diamond.build_mask().sum())

def test_bed_roi_source_sparse_serialization_and_normalization():
    manual = BedROI(15, 50, 80, 110)
    assert manual.to_dict() == {"x0": 15, "y0": 50, "x1": 80, "y1": 110}
    auto = BedROI(15, 50, 80, 110, polygon=[(20, 50), (80, 55), (75, 110), (15, 105)], source="auto_replay")
    d = auto.to_dict()
    assert d["source"] == "auto_replay"
    assert len(d["polygon"]) == 4
    reloaded = BedROI.from_dict(d)
    assert reloaded is not None and reloaded.source == "auto_replay"
    unknown = BedROI.from_dict({"x0": 10, "y0": 10, "x1": 50, "y1": 50, "source": "bogus"})
    assert unknown is not None and unknown.source == "manual"

def test_bed_roi_rejects_degenerate_collinear_or_tiny_polygon():
    # Collinear points have AABB >= 4x4 but 0 rasterized interior pixels
    assert BedROI.from_dict({"polygon": [[10, 10], [50, 50], [90, 90]]}) is None
    # Tiny bow-tie / sub-16px polygon
    assert BedROI.from_dict({"polygon": [[10, 10], [12, 10], [10, 12], [12, 12]]}) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests_unit/test_bed_calibrator.py -v`
Expected: FAIL (`BedROI.__init__` unexpected keyword `source`, `diamond.area == 6561`, collinear polygon not `None`).

- [ ] **Step 3: Implement `BedROI` updates in `src/thermal_kit/analytics/config.py`**

Add `VALID_BED_ROI_SOURCES`, optional `source: str = "manual"` field on `BedROI`, normalize `source` in `normalized()`, update `area` property to return `int(self.build_mask().sum())` when `has_polygon` (preserving `self.width * self.height` for rectangles), add `roi.area < 16` check for polygons in `from_dict()`, and emit `"source"` in `to_dict()` only when `n.source != "manual"`.

- [ ] **Step 4: Run new and existing config tests**

Run: `python -m pytest tests_unit/test_bed_calibrator.py tests_unit/test_analytics.py -v`
Expected: PASS (including `test_config_store_persistence` asserting exact dict equality without `"source"`).

- [ ] **Step 5: Commit Task 1**

```powershell
git add src/thermal_kit/analytics/config.py src/thermal_kit/analytics/__init__.py tests_unit/test_bed_calibrator.py
git commit -m "feat(bed-roi): add exact polygon area, degenerate guard, and sparse source metadata"
```

---

### Task 2: Unified Auto-Bed Calibration Engine (`bed_calibrator.py`)

**Files:**
- Create: `src/thermal_kit/analytics/bed_calibrator.py`
- Modify: `src/thermal_kit/analytics/__init__.py`
- Modify: `scripts/build_linux.py:11-16` (add `'analytics/bed_calibrator'` to `FILES`)
- Test: `tests_unit/test_bed_calibrator.py`

**Interfaces:**
- Consumes:
  - `BedROI`, `AnalyticsConfig` (`config.py`)
  - `ThermalHumanDetector`, `connected_components_rle`, `binary_dilate_3x3`, `binary_erode_3x3` (`detector.py`)
  - `MultiPersonTracker`, `Track` (`tracker.py`)
  - `HR_VALID_MIN`, `HR_VALID_MAX`, `BR_VALID_MIN`, `BR_VALID_MAX` (`radar_client.py`)
  - `WIDTH`, `HEIGHT`, `ThermalFrame` (`protocol.py`)
  - `OfflineDataset` (`recorder.py`)
- Produces:
  - `BedCalibrationResult` dataclass with fields: `ok`, `status` (`"READY" | "COLLECTING" | "INSUFFICIENT_DATA" | "INVALID_GEOMETRY"`), `bed_roi: BedROI | None`, `confidence: float`, `bed_area_pct: float`, `angle_deg: float`, `radar_verified: bool`, `eligible_frames: int`, `total_frames: int`, `rejected_multi_frames: int`, `rejected_motion_frames: int`, `rejected_radar_off_bed_frames: int`, `ambiguous_clusters: bool`, `warnings: list[str]`, `summary: str`, plus `.to_dict() -> dict[str, Any]`
  - `AutoBedAccumulator(mount_mode="side_angled", source="auto_live", min_eligible_frames=12, preview_min_frames=6, radar_range_verified=False)` with `.reset()`, `.observe(t_med, human_mask, tracks, person_count, ambient_c, radar_snap=None, camera_handling_rejected=False, dt_s=0.1) -> None`, `.solve(allow_preview=False) -> BedCalibrationResult`
  - `LiveBedCalibrationSession(device_id="ASH01202")` with `.reset(device_id=None) -> None`, `.start(device_id, *, duration_s=15.0, mount_mode="side_angled", use_radar=True, radar_range_verified=False, prefill_samples=None, now_mono=None) -> dict`, `.observe(..., now_mono=None) -> dict`, `.stop(now_mono=None) -> dict`, `.status(now_mono=None) -> dict`, `.is_running() -> bool`
  - `auto_detect_bed_from_frames(frames, config, *, max_samples=200, source="auto_replay") -> BedCalibrationResult`
  - `auto_detect_bed_from_dataset(dataset, config, *, max_samples=200, source="auto_replay") -> BedCalibrationResult`

- [ ] **Step 1: Write failing unit tests in `tests_unit/test_bed_calibrator.py`**

Add tests covering every spec requirement and Review Focus item #5:
```python
def test_accumulator_fits_horizontal_and_35deg_tilted_bed():
    # Horizontal lying mask -> snaps angle within ±7° to 0°/90°, 8% <= bed_area_pct <= 85%, ok=True
    # 35° rotated lying mask -> polygon rotated ~35°, IoU/coverage of lying silhouette >= 0.90, polygon area < AABB area

def test_accumulator_filters_multi_person_high_speed_and_camera_handling():
    # Feed 20 frames of multi-person, 20 frames of speed=20 px/s, 10 camera_handling frames -> INSUFFICIENT_DATA
    # Verify rejected_multi_frames == 20, rejected_motion_frames == 20

def test_accumulator_dual_track_radar_verified_rejects_off_bed_vs_unverified_fallback():
    # Case A (radar_range_verified=True or prior valid is_bed=True): fresh is_bed=False frames strictly rejected (rejected_radar_off_bed_frames > 0)
    # Case B (radar_range_verified=False, fresh=True, is_bed=False throughout): falls back to thermal_occ_weight, ok=True, radar_verified=False, confidence <= 0.72, warning mentions "K6"

def test_accumulator_empty_and_short_frames_return_insufficient_data():
    # 0 frames and 3 empty frames -> ok=False, status="INSUFFICIENT_DATA", bed_roi is None

def test_offline_auto_detect_4_bed_dominant_scenarios_and_fall_ambiguity_guard():
    # For sim_ltc_real_service, sim_ltc_fake_service_ghost, sim_ltc_fake_disability, sim_ltc_fake_assessment_staged:
    #   res = auto_detect_bed_from_frames(frames, cfg) -> res.ok is True, 8.0 <= res.bed_area_pct <= 85.0,
    #   overlap between fitted bed mask and DEFAULT_SCENARIO_BED center (44, 82) is True (inside polygon)
    # For sim_ltc_fall_emergency (4s bed vs 10.8s floor collapse):
    #   res.ambiguous_clusters is True, res.confidence <= 0.60, any("多个" in w or "核对" in w for w in res.warnings)

def test_offline_continuous_multi_person_fallback():
    # Clip where every frame has 2 people (1 lying still, 1 standing moving) -> fallback recovers still lying person's zone with confidence <= 0.65 and warning

def test_live_bed_calibration_session_lifecycle_and_early_stop():
    # start(duration_s=15) -> RUNNING -> observe 15 frames -> stop() early -> STOPPED with valid candidate result
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests_unit/test_bed_calibrator.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'thermal_kit.analytics.bed_calibrator'`).

- [ ] **Step 3: Implement `src/thermal_kit/analytics/bed_calibrator.py`, export in `analytics/__init__.py`, and register in `scripts/build_linux.py`**

Key algorithm details pinned by Spec §5.2:
- Maintain dual weight maps `radar_occ_weight` and `thermal_occ_weight` (`(HEIGHT, WIDTH)` float32) plus `warm_imprint` (`(HEIGHT, WIDTH)` float32, accumulated during empty frames within 90s of prior occupancy inside 12px dilated active zone where `ambient_c + 2.0 <= t_med <= ambient_c + 10.0`).
- Frame admission: reject `camera_handling_rejected`, `person_count >= 2`, `speed_px_s > 10.0`, and in `side_angled` without verified radar reject tall moving standing (`aspect_ratio < 0.62 and orientation_deg < 28.0 and speed_px_s > 3.5`).
- Dual-track radar gating: valid `fresh and is_bed is True` with HR in `[30, 220]` and BR in `[4, 60]` writes weight `2.0` to both maps and sets `_session_radar_confirmed = True`; when `radar_range_verified or _session_radar_confirmed`, `fresh and is_bed is False` is strictly rejected (`rejected_radar_off_bed_frames += 1`).
- `solve(allow_preview=False)`: select `radar_occ_weight` if `radar_verified_frames >= req_frames` else `thermal_occ_weight`; normalize and fuse `+ 0.30 * warm_imprint_norm`; threshold `>= 0.16` + 3×3 morphological close + `connected_components_rle`; pick top-weight component; detect multi-cluster ambiguity (`weight_2 >= 0.25 * weight_1` and centroid dist `>= 25 px` -> `ambiguous_clusters=True`, cap confidence `<= 0.60`, append warning).
- Weighted PCA on dominant component -> axes `(u, v)`, snap angle within `±7°` of `0°/±90°` to orthogonal, project pixels to `P2..P98` -> `span_u, span_v`, expand `pad_u = clip(0.18 * span_u, 4.0, 14.0)` and `pad_v = clip(0.32 * span_v, 6.0, 18.0)` if `span_v < 0.55 * span_u` else `clip(0.18 * span_v, 4.0, 12.0)`. Order 4 corners clockwise `(TL, TR, BR, BL)`, clip to `[0, 159] × [0, 119]`, construct `BedROI(..., polygon=corners, source=self.source)`.
- Geometry check: `bed_area_pct < 5.0` or `> 90.0` -> `INVALID_GEOMETRY`; `[5, 8)` or `(85, 90]` -> valid with C2 range warning. Confidence weights: sample sufficiency `0.35`, cluster concentration `0.25`, geometry validity `0.25`, radar bonus `0.15` (capped `<= 0.85` without radar, `<= 0.72` if radar was `fresh=True` yet `is_bed=False` throughout, `<= 0.60` if `ambiguous_clusters`).
- `auto_detect_bed_from_frames` / `auto_detect_bed_from_dataset`: uniformly sample up to `max_samples=200` frames, run temporary `ThermalHumanDetector` + `MultiPersonTracker` with `bed_roi=None`, feed `AutoBedAccumulator(min_eligible_frames=6)`, and if `eligible_frames < 6` while `rejected_multi_frames >= 10`, run multi-person fallback picking the slowest persistent track per frame (`confidence <= 0.65`, warning).
- Update `scripts/build_linux.py` to include `'analytics/bed_calibrator'` in `FILES`.

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests_unit/test_bed_calibrator.py -v`
Expected: PASS (all unit & synthetic scenario tests pass).

- [ ] **Step 5: Commit Task 2**

```powershell
git add src/thermal_kit/analytics/bed_calibrator.py src/thermal_kit/analytics/__init__.py scripts/build_linux.py tests_unit/test_bed_calibrator.py
git commit -m "feat(analytics): add pure-NumPy AutoBedAccumulator, LiveBedCalibrationSession, and offline auto-bed fitting"
```

---

### Task 3: 30s Install Self-Check Auto-Bed Integration (`install_check.py`)

**Files:**
- Modify: `src/thermal_kit/analytics/install_check.py:64-466`
- Test: `tests_unit/test_install_check.py`

**Interfaces:**
- Consumes: `AutoBedAccumulator`, `BedCalibrationResult` (`bed_calibrator.py`), `BedROI.area` (`config.py`)
- Produces:
  - `InstallationSelfCheckManager.start(..., auto_bed: bool | None = None)` (defaults to `True` when `bed_roi is None`, `False` when `bed_roi is not None`)
  - `InstallationSelfCheckManager.observe(..., human_mask: np.ndarray | None = None, t_med: np.ndarray | None = None, camera_handling_rejected: bool = False)`
  - Status payload additions: `"auto_bed_enabled": bool`, `"auto_bed": dict | None` (serialized `BedCalibrationResult`)

- [ ] **Step 1: Write failing tests in `tests_unit/test_install_check.py`**

```python
def test_install_check_auto_bed_converges_without_precalibrated_roi():
    # Start with config=AnalyticsConfig(bed_roi=None), auto_bed defaults True
    # Feed 15 frames of solo lying human_mask + t_med + valid K6 radar (is_bed=True, HR=68, BR=14) over 30s
    # Assert state == "PASSED", auto_bed_enabled is True, auto_bed["ok"] is True,
    # auto_bed["bed_roi"]["source"] == "auto_install_check", 8.0 <= auto_bed["bed_area_pct"] <= 85.0,
    # C2 and C3 both PASS even though analytics_res["bed"]["state"] was "NO_BED_ROI"

def test_install_check_auto_bed_misaligned_radar_still_diagnoses_c2_c3_and_fails_c4():
    # Start with bed_roi=None; feed solo lying human_mask + t_med + fresh K6 radar with is_bed=False, hr=None, br=None
    # Assert auto_bed["ok"] is True (thermal fallback), C2 PASS, C3 PASS, C4 FAIL,
    # and adjustment_tips contains "1.5m" or "内旋" guidance (no deadlock!)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests_unit/test_install_check.py -v`
Expected: FAIL on new tests (`unexpected keyword argument 'human_mask'`).

- [ ] **Step 3: Implement auto-bed integration in `src/thermal_kit/analytics/install_check.py`**

- In `start()`: resolve `self._auto_bed_enabled = (self._bed_roi is None) if auto_bed is None else bool(auto_bed)`; initialize `self._bed_calibrator = AutoBedAccumulator(mount_mode=..., source="auto_install_check", min_eligible_frames=10, preview_min_frames=5)` when enabled.
- In `observe()`: when `self._auto_bed_enabled` and `is_frame_tick` and `human_mask is not None` and `t_med is not None`, extract `tracks` / `person_count` / `ambient_c` from `analytics_res`, feed `self._bed_calibrator.observe(...)`, and refresh `self._candidate_bed_res = self._bed_calibrator.solve(allow_preview=True)`.
- For `C3` when `self._auto_bed_enabled` and `self._bed_roi is None`: count a frame as solo-in-bed if `p_cnt == 1` and either candidate bed mask overlaps `human_mask` by `>= 0.34` or `human_mask` was accepted as an eligible solo lying frame (preventing `NO_BED_ROI` deadlock); if no `human_mask` was ever supplied (legacy synthetic dict call like `test_install_check_bed_roi_missing_and_too_small_fails_c2`), `self._candidate_bed_res` stays `None` and `C2` still fails with a tip containing `"标定床区"`.
- For `C2`: evaluate against `active_roi = self._candidate_bed_res.bed_roi if (self._auto_bed_enabled and self._candidate_bed_res and self._candidate_bed_res.bed_roi is not None) else self._bed_roi`, using exact `active_roi.area`.
- Expose `"auto_bed_enabled"` and `"auto_bed"` in `_build_status_locked()`.

- [ ] **Step 4: Run all install-check tests**

Run: `python -m pytest tests_unit/test_install_check.py -v`
Expected: PASS (both new tests and all existing tests pass).

- [ ] **Step 5: Commit Task 3**

```powershell
git add src/thermal_kit/analytics/install_check.py tests_unit/test_install_check.py
git commit -m "feat(install-check): integrate auto-bed fitting into 30s live self-check without radar deadlock"
```

---

### Task 4: Server Live & Replay Auto-Bed REST Endpoints (`server.py`)

**Files:**
- Modify: `src/thermal_kit/server.py` (routes ~664-675, live loop ~530, `_observe_install_check` ~895, `_handle_status` ~920, device switch handler, new handlers)
- Test: `tests_unit/test_bed_calibrator.py` (aiohttp `AioHTTPTestCase` API suite)

**Interfaces:**
- Consumes: `LiveBedCalibrationSession`, `auto_detect_bed_from_dataset` (`bed_calibrator.py`), updated `InstallationSelfCheckManager.observe(...)` (`install_check.py`)
- Produces HTTP API:
  - `POST /api/analytics/bed/auto_live/start` (`{duration_s?: 15, use_radar?: true}`) -> `{"ok": true, "auto_bed": <session_dict>}`
  - `GET /api/analytics/bed/auto_live/status` -> `{"ok": true, "auto_bed": <session_dict>}`
  - `POST /api/analytics/bed/auto_live/stop` -> `{"ok": true, "auto_bed": <session_dict>}`
  - `POST /api/analytics/bed/auto_replay` (`{scope: str, max_samples?: 200}`) -> `{"ok": true, "scope": str, "result": <BedCalibrationResult dict>}`
  - `POST /api/install_check/start` also accepts optional `auto_bed: bool | null`
  - `GET /api/status` includes `"auto_bed": <live_bed_calibrator.status()>`

- [ ] **Step 1: Write failing aiohttp API tests in `tests_unit/test_bed_calibrator.py`**

Covers Review Focus #3, #4, #5:
```python
async def test_api_auto_replay_returns_candidate_without_mutating_config():
    # Materialize sim_ltc_real_service into temp data_root, clear its bed_roi
    # POST /api/analytics/bed/auto_replay -> HTTP 200, ok=True, result.ok=True, result.bed_roi.polygon has 4 pts, source=="auto_replay"
    # Verify GET /api/analytics/config still has bed_roi=None (no silent write)

async def test_api_auto_replay_empty_or_tiny_dataset_returns_insufficient_data_http_200():
    # Dataset with 2 empty frames -> POST /api/analytics/bed/auto_replay -> HTTP 200, result.ok=False, result.status=="INSUFFICIENT_DATA"

async def test_api_auto_live_and_install_check_mutual_exclusion_and_device_switch_reset():
    # Start install_check -> start auto_live -> install_check is STOPPED, auto_live is RUNNING
    # Switch device (or call reset on switch) -> auto_live resets/stops cleanly

async def test_api_config_polygon_and_source_round_trip():
    # POST /api/analytics/config with polygon + source="auto_replay" -> GET returns exact polygon + source
```

- [ ] **Step 2: Run API tests to verify they fail**

Run: `python -m pytest tests_unit/test_bed_calibrator.py -k "api_" -v`
Expected: FAIL (`404 Not Found`).

- [ ] **Step 3: Implement server wiring & endpoints in `src/thermal_kit/server.py`**

- Add `self.bed_calibrator = LiveBedCalibrationSession(self.stream.device_id)` and a bounded `deque(maxlen=40)` (`self._recent_live_bed_samples`, storing lightweight recent 5s tuples `(t_med, human_mask, tracks, person_count, ambient_c, radar_snap, camera_handling)`).
- In `_observe_install_check`: pass `human_mask=pipe.detector.last_confirmed_human_mask`, `t_med=pipe.detector.last_t_med`, `camera_handling_rejected=pipe.detector.last_camera_handling`.
- In live frame processing callback: record sample to `_recent_live_bed_samples`, and if `self.bed_calibrator.is_running()` feed `self.bed_calibrator.observe(...)`.
- Mutual exclusion: starting `auto_live` calls `self.install_check.stop()` if running; starting `install_check` calls `self.bed_calibrator.stop()` if running; switching device resets `self.bed_calibrator.reset(new_dev)` and clears `_recent_live_bed_samples`.
- Register the 4 routes and include `"auto_bed": self.bed_calibrator.status()` in `_handle_status`.
- In `_handle_bed_auto_replay`: resolve dataset via `_get_dataset_async(scope)`, run `auto_detect_bed_from_dataset` in `run_in_executor`, never mutate `analytics_configs.json`, return 404 only if dataset doesn't exist, return 200 with `result.to_dict()` even when `result.ok is False` (`INSUFFICIENT_DATA`).

- [ ] **Step 4: Run server & install-check tests**

Run: `python -m pytest tests_unit/test_bed_calibrator.py tests_unit/test_install_check.py tests_unit/test_viewer.py -v`
Expected: PASS.

- [ ] **Step 5: Commit Task 4**

```powershell
git add src/thermal_kit/server.py tests_unit/test_bed_calibrator.py
git commit -m "feat(server): add live/replay auto-bed REST APIs, mutual exclusion, and live mask wiring"
```

---

### Task 5: Lean Debug Console Web UI & 4-Corner Quad Editor

**Files:**
- Modify: `src/thermal_kit/web/index.html` (banners ~377-389, params hint ~652-682, cache-busting query string)
- Modify: `src/thermal_kit/web/app.js` (state, overlay polygon drawing, `PointerEvent` 4-corner drag + translate, `requestConfig`/`saveAnalyticsConfigPatch` polygon/source validation, auto-live/auto-replay/install-check adopt flow, scope-switch draft reset)
- Modify: `src/thermal_kit/web/styles.css` (single-line banner polish, compact action buttons, `touch-action: none` on overlay canvas in edit mode)
- Test: `tests_unit/test_viewer.py` (DOM contract + static JS syntax verification)

**Interfaces:**
- Consumes: Task 4 REST endpoints (`/api/analytics/bed/auto_live/*`, `/api/analytics/bed/auto_replay`, `/api/status.auto_bed`, `/api/install_check/*`, `POST /api/analytics/config`)
- Produces UI contracts:
  - **No new topbar button** (keeps `#btnDrawBedRoi` only — strict anti-overload rule; internal debug console only, no consumer/client onboarding flows).
  - `#uncalibratedBanner`: concise copy `"未标定床区（影响防跌倒豁免与在离床校验）"` + `#btnBannerAutoBed` (`自动识别`) + `#btnBannerCalibrate` (`手动框选`).
  - `#bedDrawBanner`: single-line draft/preview bar showing 1 concise metric (`占比 XX%` + brief hint, or 1 concise warning only when abnormal) + at most 3 action buttons (`#btnBedAutoDetect` `自动识别` / `重测`, `#btnCancelBedDraw` `取消`, `#btnSaveBedRoi` `保存`).
  - `#installCheckPanel`: shows `#installCheckAutoBedActions` (hidden unless `install_check.auto_bed.ok` and not yet saved) with `#btnApplyInstallBed` (`采用床区`) + `#btnEditInstallBed` (`微调`).
  - Canvas rendering: polygon drawn via `sensorToDisplay` per vertex (compatible with `rotation` & `flipH`); non-edit label kept minimal (`床区` in supervision, `床区 XX%` in debug); edit mode renders 4 circular handles (16px display hit radius) + inside-polygon drag translation + `PointerEvent` capture + `Enter` save / `Esc` cancel.
  - Draft safety: `syncScopeAnalyticsConfig()` immediately exits draft mode and clears `state.bedRoiDraft` on device/mode/dataset switch; degenerate polygon (`< 16 px` area) disables save with inline hint.

- [ ] **Step 1: Add failing UI/contract tests in `tests_unit/test_viewer.py`**

Check required element IDs (`btnBannerAutoBed`, `btnSaveBedRoi`, `btnBedAutoDetect`, `btnApplyInstallBed`, `btnEditInstallBed`), verify no extra topbar button was added beside `btnDrawBedRoi`, verify `app.js` parses cleanly (`node --check` if node present, plus regex/string checks for `pointerdown`, `setPointerCapture`, `bed/auto_replay`, `bed/auto_live/start`), and verify a pure-JS geometry helper test (via `node -e` if available, or Python-mirrored test) for rotated+flipped (`rotation=90, flipH=true`) corner drag & translation coordinate round-trip.

- [ ] **Step 2: Run viewer tests to verify they fail**

Run: `python -m pytest tests_unit/test_viewer.py -v`
Expected: FAIL (missing new element IDs in `index.html`).

- [ ] **Step 3: Update `index.html`, `styles.css`, and `app.js`**

Key implementation rules (strictly enforcing Spec §5.5.0 anti-overload):
- `index.html`: update `#uncalibratedBanner`, `#bedDrawBanner`, `#installCheckPanel` bottom action strip (hidden by default); do NOT add new buttons to `.stage-tools` topbar; bump static `?v=` query strings.
- `app.js`:
  - Helper `bedToQuad(bed)`: converts either `bed.polygon` (4+ pts) or `{x0,y0,x1,y1}` into mutable sensor-coord polygon array; helper `quadAreaPx(poly)` (shoelace/raster area in 160×120) & `quadAreaPct(poly)` for live `占比 XX%` display and `<16px` degenerate guard.
  - Helper `drawBedPolygon(bed, scaleX, scaleY, opts)`: transforms every vertex with `sensorToDisplay(vx, vy)` (`(dx + 0.5) * scaleX`, `(dy + 0.5) * scaleY`), renders dashed polygon in saved state with short label (`床区` or `床区 XX%`), cyan dashed preview during active `auto_live`/`install_check`, or solid cyan polygon with 4 draggable handles during `state.drawingBedRoi`.
  - Migrate canvas bed editing from `mousedown/mousemove/mouseup` to `pointerdown/pointermove/pointerup/pointercancel` with `setPointerCapture` so touch + mouse behave identically; support: (a) dragging any of 4 handles within 16px display radius, (b) dragging inside polygon to translate all vertices clamped to `[0..159, 0..119]`, (c) dragging on empty canvas to sketch a 4-vertex draft rectangle (does NOT auto-save on `pointerup`, immediately enters 4-corner tweak state).
  - Keyboard: `Enter` saves valid draft, `Esc` cancels draft.
  - Fix `requestConfig` (L2078) to allow valid `polygon` (`Array.isArray`, length ≥ 3, integer `[x,y]` pairs) & optional string `source`; fix `saveAnalyticsConfigPatch` (L2134) to deep-compare `x0..y1`, `polygon`, and `source`.
  - Update `#bedRoiHint` in params drawer: concise `斜床 · 占比 28%（自动）` or `矩形 · 占比 31%` (full coordinates & angle/source only in `title` tooltip).
  - Wire `triggerAutoBedDetect()`: in `replay` mode posts to `api/analytics/bed/auto_replay` and loads returned `bed_roi` directly into edit/preview draft (showing brief warning only if `warnings.length > 0` or `ok === false`); in `live` mode posts to `api/analytics/bed/auto_live/start` (toggleable to `stop` early) and consumes `/api/status.auto_bed` progress until `DONE`/`STOPPED`, then opens the candidate in edit/preview draft.
  - Wire `applyInstallCheckUI(ic)`: render `ic.auto_bed.bed_roi` as live preview while `RUNNING`, and when finished with `ic.auto_bed.ok` show `确认采用床区` / `微调四角` buttons in `#installCheckPanel`.
  - Ensure `syncScopeAnalyticsConfig()` cancels any active draft edit (`setBedDrawMode(false)`).
- `styles.css`: compact single-line `#bedDrawBanner` / `#uncalibratedBanner`, subtle warning text slot (hidden when empty), `.canvas-editing #overlayCanvas { touch-action: none; }`, clean `#installCheckAutoBedActions` bar.

- [ ] **Step 4: Run viewer & JS syntax checks**

Run: `python -m pytest tests_unit/test_viewer.py -v` and (if Node available) `node --check src/thermal_kit/web/app.js`
Expected: PASS, zero JS syntax errors.

- [ ] **Step 5: Commit Task 5**

```powershell
git add src/thermal_kit/web/index.html src/thermal_kit/web/app.js src/thermal_kit/web/styles.css tests_unit/test_viewer.py
git commit -m "feat(web): add uncluttered auto-bed UX and touch-friendly 4-corner oblique bed editor"
```

---

### Task 6: Offline Diagnostics CLI `--auto-bed` & Real 12/16 Verification

**Files:**
- Modify: `scripts/diagnose_dataset.py` (add `--auto-bed`, `--save-bed-roi`, report `auto_bed` metadata)
- Modify: `scripts/audit_dataset.py` (add `--auto-bed`, `--save-bed-roi`)
- Modify: `src/thermal_kit/analytics/evaluation.py` (optional `auto_bed` summary section in `render_diagnostic_markdown` when present on `diag`)
- Test: `tests_unit/test_bed_calibrator.py` (CLI `--auto-bed` & `--save-bed-roi` & insufficient-data exit tests)

**Interfaces:**
- Consumes: `auto_detect_bed_from_dataset`, `auto_detect_bed_from_frames` (`bed_calibrator.py`), `AnalyticsConfigStore` (`config.py`)
- Produces:
  - `python scripts/diagnose_dataset.py <dir> --auto-bed [--save-bed-roi]` (precedence: `--bed-poly` > `--bed-roi` > `--auto-bed` > saved `analytics_configs.json`)
  - `python scripts/audit_dataset.py --dataset <id> --auto-bed [--save-bed-roi]`
  - `diag["auto_bed"]` in `diagnostic_report.json` + concise summary line in `diagnostic_report.md`

- [ ] **Step 1: Write failing CLI tests in `tests_unit/test_bed_calibrator.py`**

```python
def test_diagnose_cli_auto_bed_and_insufficient_data_clean_exit():
    # 1. Run diagnose_dataset.py on materialized sim_ltc_real_service with --auto-bed --out-dir tmp_out
    #    Assert exit code 0, diagnostic_report.json has auto_bed.ok == True and bed_roi.polygon len == 4,
    #    diagnostic_report.md mentions "自动识别"
    # 2. Run diagnose_dataset.py on a temp folder with 2 empty .bin frames and --auto-bed
    #    Assert clean non-zero exit with readable message (no Python traceback)
```

- [ ] **Step 2: Run CLI test to verify it fails**

Run: `python -m pytest tests_unit/test_bed_calibrator.py -k "cli" -v`
Expected: FAIL (`unrecognized arguments: --auto-bed`).

- [ ] **Step 3: Implement `--auto-bed` and `--save-bed-roi` in `scripts/diagnose_dataset.py`, `scripts/audit_dataset.py`, and markdown rendering in `src/thermal_kit/analytics/evaluation.py`**

- Follow precedence `--bed-poly` > `--bed-roi` > `--auto-bed` > saved config.
- When `--auto-bed` returns `ok=False`, exit cleanly via `raise SystemExit(f"自动识别床位失败（{res.status}）：{res.summary}")` without traceback.
- When `--save-bed-roi` is passed and `cfg.bed_roi is not None`, persist via `store.patch(scope_guess, {"bed_roi": cfg.bed_roi.to_dict()})`.
- Add compact `auto_bed` section to `diag` JSON and 1 concise line to `render_diagnostic_markdown`.

- [ ] **Step 4: Run full unit test suite + real 12/16 dataset & Linux bundle verification**

Run:
1. `python -m pytest tests_unit/ -v`
   Expected: 100% PASS, zero regressions.
2. Real 12/16 `.bin` dataset verification (with timing):
   - `python scripts/diagnose_dataset.py data/samples/ASH01202_20261216_1011_1031 --mount-mode top_down --auto-bed`
   - `python scripts/diagnose_dataset.py data/samples/ASH01202_20261216_135110 --mount-mode side_angled --auto-bed`
   - `python scripts/diagnose_dataset.py data/samples/ASH01202_20261216_135208 --mount-mode side_angled --auto-bed`
   Expected: all 3 fit oblique bed polygons with `8% <= bed_area_pct <= 85%`, `confirmed_falls_total == 0`, auto-bed fit time `< 1.0 s`.
3. `python scripts/build_linux.py`
   Expected: completes cleanly with `analytics/bed_calibrator.py` included in `dist/mi1602-viewer-linux.tar.gz`.

- [ ] **Step 5: Commit Task 6**

```powershell
git add scripts/diagnose_dataset.py scripts/audit_dataset.py src/thermal_kit/analytics/evaluation.py tests_unit/test_bed_calibrator.py
git commit -m "feat(cli): add --auto-bed and --save-bed-roi to offline diagnostics and audit scripts"
```
