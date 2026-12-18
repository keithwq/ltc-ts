"""Async millimeter-wave radar vitals client for AI Health Guardian / ASH012xx devices.

Connects to the Anqiao hardware telemetry service (`POST /api/v1/hardware/latest_data` and
`POST /api/v1/hardware/today_data`) — reusing the exact same millimeter-wave radar pipeline
as the AI Health Guardian (心率 hr / 呼吸 br / 体动 body_movement / 在床 isBed).

Privacy guarantee:
- Explicitly whitelists only non-PII physiological telemetry fields.
- Never reads, stores, logs, or forwards `account` (phone number) or user identity fields.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlparse

import aiohttp

from .oss_client import load_local_env

DEFAULT_RADAR_API_BASE = "https://api.health-track.anqiaokj.com"
_CN_TZ = timezone(timedelta(hours=8))

# Physiological validity & clinical alert bounds for millimeter-wave cardiopulmonary radar
HR_VALID_MIN = 30.0
HR_VALID_MAX = 220.0
BR_VALID_MIN = 4.0
BR_VALID_MAX = 60.0
HR_LOW_ALERT = 48.0
HR_HIGH_ALERT = 110.0
BR_LOW_ALERT = 8.0
K6_BR_QUANT_FLOOR = 7.0
BR_HIGH_ALERT = 28.0


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if num != num:  # NaN
        return None
    return num


def _to_bool(val: Any) -> bool | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    text = str(val).strip().lower()
    if text in ("true", "1", "yes", "on", "在床"):
        return True
    if text in ("false", "0", "no", "off", "离床"):
        return False
    return None


def parse_radar_timestamp(value: Any) -> float | None:
    """Parse upstream ISO timestamp (naive timestamps are Asia/Shanghai UTC+8) to Unix epoch."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        try:
            dt = datetime.strptime(text, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_CN_TZ)
    return dt.timestamp()


def classify_vital_abnormal(hr: float | None, br: float | None) -> tuple[str | None, str]:
    """Classify active cardiopulmonary abnormality when valid heart/breath rate is present."""
    if hr is not None and HR_VALID_MIN <= hr <= HR_VALID_MAX:
        if hr > HR_HIGH_ALERT:
            return "TACHYCARDIA", f"心率偏高 ({hr:.0f} bpm)"
        if hr < HR_LOW_ALERT:
            return "BRADYCARDIA", f"心率偏低 ({hr:.0f} bpm)"
    if br is not None and BR_VALID_MIN <= br <= BR_VALID_MAX:
        if br > BR_HIGH_ALERT:
            return "TACHYPNEA", f"呼吸偏快 ({br:.0f} 次/分)"
        # K-6011-M (ADT6101) has a sensor quantization floor at br=7: single-frame br==7
        # glitches must be debounced over >=3 samples and >=180s in fusion rather than alerted immediately.
        if br < K6_BR_QUANT_FLOOR:
            return "BRADYPNEA", f"呼吸偏慢 ({br:.0f} 次/分)"
    return None, ""


def normalize_radar_sample(
    raw: dict[str, Any] | None,
    *,
    device_id: str,
    now_epoch: float | None = None,
    fresh_threshold_s: float = 15.0,
    source_host: str = "",
    last_error: str = "",
) -> dict[str, Any]:
    """Normalize raw radar latest_data dict into a strict PII-free physiological snapshot."""
    now_ts = time.time() if now_epoch is None else float(now_epoch)
    if not isinstance(raw, dict) or not raw:
        return {
            "device_id": device_id,
            "available": False,
            "fresh": False,
            "stale": False,
            "age_s": None,
            "created_at": None,
            "timestamp_epoch": None,
            "is_bed": None,
            "hr": None,
            "br": None,
            "hr_raw": None,
            "br_raw": None,
            "tp": None,
            "body_movement": None,
            "sleep_state": None,
            "vital_signs_present": False,
            "vital_abnormal": None,
            "vital_abnormal_label": "",
            "br_at_quant_floor": False,
            "source_host": source_host,
            "last_error": last_error,
        }

    created_raw = raw.get("created_at") or raw.get("data_time") or raw.get("time")
    created_at = str(created_raw).strip() if created_raw is not None and str(created_raw).strip() else None
    ts_epoch = parse_radar_timestamp(created_at)
    age_s = max(0.0, now_ts - ts_epoch) if ts_epoch is not None else None
    fresh = bool(age_s is not None and age_s <= fresh_threshold_s)

    hr_raw = _to_float(raw.get("hr") if "hr" in raw else raw.get("heart_rate"))
    br_raw = _to_float(raw.get("br") if "br" in raw else raw.get("breath_rate"))
    tp_raw = _to_float(raw.get("tp") if "tp" in raw else raw.get("body_temperature"))
    mv_raw = _to_float(raw.get("body_movement") if "body_movement" in raw else raw.get("bodyMovement"))
    is_bed = _to_bool(raw.get("isBed") if "isBed" in raw else raw.get("is_bed"))

    hr_valid = round(hr_raw, 1) if (hr_raw is not None and HR_VALID_MIN <= hr_raw <= HR_VALID_MAX) else None
    br_valid = round(br_raw, 1) if (br_raw is not None and BR_VALID_MIN <= br_raw <= BR_VALID_MAX) else None
    tp_valid = round(tp_raw, 1) if (tp_raw is not None and 25.0 <= tp_raw <= 45.0) else None
    mv_val = int(round(mv_raw)) if mv_raw is not None else None

    sleep_raw = raw.get("sleepReport") if "sleepReport" in raw else raw.get("sleep_state")
    sleep_state = str(sleep_raw).strip() if isinstance(sleep_raw, str) and sleep_raw.strip() else None

    vital_signs_present = bool(fresh and (hr_valid is not None or br_valid is not None))
    abnormal_code, abnormal_label = classify_vital_abnormal(hr_valid, br_valid) if fresh else (None, "")

    return {
        "device_id": str(raw.get("device_id") or device_id).strip() or device_id,
        "available": True,
        "fresh": fresh,
        "stale": bool(age_s is not None and age_s > fresh_threshold_s),
        "age_s": round(age_s, 1) if age_s is not None else None,
        "created_at": created_at,
        "timestamp_epoch": round(ts_epoch, 3) if ts_epoch is not None else None,
        "is_bed": is_bed,
        "hr": hr_valid,
        "br": br_valid,
        "hr_raw": round(hr_raw, 1) if hr_raw is not None else None,
        "br_raw": round(br_raw, 1) if br_raw is not None else None,
        "tp": tp_valid,
        "body_movement": mv_val,
        "sleep_state": sleep_state,
        "vital_signs_present": vital_signs_present,
        "vital_abnormal": abnormal_code,
        "vital_abnormal_label": abnormal_label,
        "br_at_quant_floor": bool(fresh and br_valid is not None and K6_BR_QUANT_FLOOR <= br_valid < BR_LOW_ALERT),
        "source_host": source_host,
        "last_error": last_error,
    }


def summarize_today_series(
    rows: list[dict[str, Any]] | None,
    *,
    max_points: int = 180,
    window_minutes: int | None = None,
    now_epoch: float | None = None,
    min_in_bed_s: float = 60.0,
    min_off_bed_s: float = 30.0,
    max_gap_s: float = 60.0,
    movement_merge_gap_s: float = 15.0,
) -> dict[str, Any]:
    """Compute full-day radar statistics & a downsampled PII-free chart series.

    Design invariants:
    - Always parses, deduplicates, and sorts samples ascending by timestamp BEFORE
      running any episode/movement state machine.
    - Splits sessions across telemetry gaps (> max_gap_s) so device reboots or
      network outages are never counted as bed exits or inflated occupancy time.
    - Requires a sustained in-bed stay (>= min_in_bed_s) followed by sustained
      off-bed persistence (>= min_off_bed_s) to count an effective bed exit,
      filtering out short radar dropouts and walk-by artifacts.
    - Clusters consecutive/nearby movement samples (gap <= movement_merge_gap_s)
      into single movement events instead of counting raw sample rows.
    - Weights in_bed_pct / off_bed_pct by active online duration, not raw row count.
    """
    if not rows:
        return {
            "summary": {
                "total_samples": 0,
                "in_bed_samples": 0,
                "in_bed_pct": 0.0,
                "off_bed_pct": 0.0,
                "off_bed_episodes": 0,
                "movement_events": 0,
                "raw_movement_samples": 0,
                "hr_min": None,
                "hr_avg": None,
                "hr_max": None,
                "br_min": None,
                "br_avg": None,
                "br_max": None,
                "first_at": None,
                "last_at": None,
                "span_minutes": 0.0,
                "active_minutes": 0.0,
            },
            "series": [],
        }

    parsed_raw: list[dict[str, Any]] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        t_raw = r.get("created_at") or r.get("data_time") or r.get("time")
        t_str = str(t_raw).strip() if t_raw is not None else ""
        ts = parse_radar_timestamp(t_str)
        if ts is None:
            continue
        is_bed = bool(_to_bool(r.get("isBed") if "isBed" in r else r.get("is_bed")))
        hr_raw = _to_float(r.get("hr") if "hr" in r else r.get("heart_rate"))
        br_raw = _to_float(r.get("br") if "br" in r else r.get("breath_rate"))
        mv_raw = _to_float(r.get("body_movement") if "body_movement" in r else r.get("bodyMovement"))

        hr = round(hr_raw, 1) if (hr_raw is not None and HR_VALID_MIN <= hr_raw <= HR_VALID_MAX) else None
        br = round(br_raw, 1) if (br_raw is not None and BR_VALID_MIN <= br_raw <= BR_VALID_MAX) else None
        mv = int(round(mv_raw)) if mv_raw is not None else 0

        parsed_raw.append(
            {
                "t": t_str,
                "ts": ts,
                "hr": hr,
                "br": br,
                "is_bed": is_bed,
                "mv": mv,
            }
        )

    if not parsed_raw:
        return summarize_today_series(None)

    # Sort chronologically first and deduplicate identical timestamps (keep last)
    parsed_raw.sort(key=lambda item: item["ts"])
    parsed: list[dict[str, Any]] = []
    for item in parsed_raw:
        if parsed and parsed[-1]["ts"] == item["ts"]:
            parsed[-1] = item
        else:
            parsed.append(item)

    total = len(parsed)
    in_bed_count = 0
    in_bed_s = 0.0
    off_bed_s = 0.0
    off_bed_episodes = 0
    in_bed_confirmed = False
    in_bed_dur_s = 0.0
    off_bed_dur_s = 0.0
    exit_counted = False

    movement_events = 0
    raw_movement_samples = 0
    last_mv_ts: float | None = None
    hrs: list[float] = []
    brs: list[float] = []

    for i, p in enumerate(parsed):
        ts = p["ts"]
        if i > 0:
            gap_prev = ts - parsed[i - 1]["ts"]
            if gap_prev > max_gap_s:
                in_bed_confirmed = False
                in_bed_dur_s = 0.0
                off_bed_dur_s = 0.0
                exit_counted = False
                last_mv_ts = None

        dt_next = (parsed[i + 1]["ts"] - ts) if (i + 1 < total) else None
        if dt_next is not None and 0.0 < dt_next <= max_gap_s:
            step_s = dt_next
        elif i > 0:
            dt_prev = ts - parsed[i - 1]["ts"]
            step_s = min(dt_prev, 5.0) if 0.0 < dt_prev <= max_gap_s else 2.0
        else:
            step_s = 2.0

        if p["is_bed"]:
            in_bed_count += 1
            in_bed_s += step_s
            if exit_counted:
                exit_counted = False
                in_bed_confirmed = False
                in_bed_dur_s = 0.0
            off_bed_dur_s = 0.0
            in_bed_dur_s += step_s
            if in_bed_dur_s >= min_in_bed_s:
                in_bed_confirmed = True
        else:
            off_bed_s += step_s
            off_bed_dur_s += step_s
            if in_bed_confirmed and not exit_counted and off_bed_dur_s >= min_off_bed_s:
                off_bed_episodes += 1
                exit_counted = True
                in_bed_confirmed = False
                in_bed_dur_s = 0.0
            elif not in_bed_confirmed and off_bed_dur_s >= min_off_bed_s:
                in_bed_dur_s = 0.0

        if p["mv"] > 0:
            raw_movement_samples += 1
            if last_mv_ts is None or (ts - last_mv_ts) > movement_merge_gap_s:
                movement_events += 1
            last_mv_ts = ts
        if p["hr"] is not None:
            hrs.append(p["hr"])
        if p["br"] is not None:
            brs.append(p["br"])

    span_min = max(0.0, (parsed[-1]["ts"] - parsed[0]["ts"]) / 60.0)
    active_s = in_bed_s + off_bed_s
    active_min = active_s / 60.0
    in_bed_pct = round(100.0 * in_bed_s / active_s, 1) if active_s > 0.0 else 0.0
    summary = {
        "total_samples": total,
        "in_bed_samples": in_bed_count,
        "in_bed_pct": in_bed_pct,
        "off_bed_pct": round(100.0 - in_bed_pct, 1) if active_s > 0.0 else 0.0,
        "off_bed_episodes": off_bed_episodes,
        "movement_events": movement_events,
        "raw_movement_samples": raw_movement_samples,
        "hr_min": round(min(hrs), 1) if hrs else None,
        "hr_avg": round(sum(hrs) / len(hrs), 1) if hrs else None,
        "hr_max": round(max(hrs), 1) if hrs else None,
        "br_min": round(min(brs), 1) if brs else None,
        "br_avg": round(sum(brs) / len(brs), 1) if brs else None,
        "br_max": round(max(brs), 1) if brs else None,
        "first_at": parsed[0]["t"],
        "last_at": parsed[-1]["t"],
        "span_minutes": round(span_min, 1),
        "active_minutes": round(active_min, 1),
    }

    # Window filter for chart series
    chart_rows = parsed
    if window_minutes is not None and window_minutes > 0:
        ref_ts = float(now_epoch) if now_epoch is not None else parsed[-1]["ts"]
        anchor_ts = max(ref_ts, parsed[-1]["ts"]) if (ref_ts - parsed[-1]["ts"]) < 300 else parsed[-1]["ts"]
        cutoff = anchor_ts - window_minutes * 60.0
        filtered = [p for p in parsed if p["ts"] >= cutoff]
        if filtered:
            chart_rows = filtered

    # Downsample chart series into buckets (preserving mean HR/BR, any bed presence, and movement peaks)
    n = len(chart_rows)
    cap = max(20, int(max_points))
    series: list[dict[str, Any]] = []
    if n <= cap:
        for p in chart_rows:
            series.append({"t": p["t"][11:19] if len(p["t"]) >= 19 else p["t"], "hr": p["hr"], "br": p["br"], "is_bed": p["is_bed"], "mv": p["mv"]})
    else:
        step = n / float(cap)
        for i in range(cap):
            lo = int(i * step)
            hi = int((i + 1) * step) if i + 1 < cap else n
            chunk = chart_rows[lo:max(lo + 1, hi)]
            ch_hr = [x["hr"] for x in chunk if x["hr"] is not None]
            ch_br = [x["br"] for x in chunk if x["br"] is not None]
            last_pt = chunk[-1]
            series.append(
                {
                    "t": last_pt["t"][11:19] if len(last_pt["t"]) >= 19 else last_pt["t"],
                    "hr": round(sum(ch_hr) / len(ch_hr), 1) if ch_hr else None,
                    "br": round(sum(ch_br) / len(ch_br), 1) if ch_br else None,
                    "is_bed": any(x["is_bed"] for x in chunk),
                    "mv": max(x["mv"] for x in chunk),
                }
            )

    return {"summary": summary, "series": series}


@dataclass(slots=True)
class RadarConfig:
    api_base: str = DEFAULT_RADAR_API_BASE
    access_token: str = ""
    poll_interval_s: float = 1.5
    today_refresh_s: float = 20.0
    fresh_threshold_s: float = 15.0
    enabled: bool = True

    @property
    def source_host(self) -> str:
        parsed = urlparse(self.api_base if "://" in self.api_base else f"https://{self.api_base}")
        return parsed.netloc or self.api_base

    @classmethod
    def from_local_env(cls, repo_root: Path | None = None) -> "RadarConfig":
        env = load_local_env(repo_root)
        api_base = (
            os.environ.get("RADAR_API_BASE")
            or os.environ.get("HW_API_BASE")
            or env.get("RADAR_API_BASE")
            or env.get("HW_API_BASE")
            or DEFAULT_RADAR_API_BASE
        ).strip().rstrip("/")
        token = (
            os.environ.get("RADAR_ACCESS_TOKEN")
            or os.environ.get("HW_ACCESS_TOKEN")
            or env.get("RADAR_ACCESS_TOKEN")
            or env.get("HW_ACCESS_TOKEN")
            or ""
        ).strip()
        enabled_raw = (os.environ.get("RADAR_ENABLED") or env.get("RADAR_ENABLED") or "1").strip().lower()
        enabled = enabled_raw not in ("0", "false", "no", "off")
        try:
            fresh_s = float(os.environ.get("RADAR_FRESH_THRESHOLD_S") or env.get("RADAR_FRESH_THRESHOLD_S") or "15.0")
        except ValueError:
            fresh_s = 15.0
        try:
            poll_s = float(os.environ.get("RADAR_POLL_INTERVAL_S") or env.get("RADAR_POLL_INTERVAL_S") or "1.5")
        except ValueError:
            poll_s = 1.5
        return cls(
            api_base=api_base or DEFAULT_RADAR_API_BASE,
            access_token=token,
            poll_interval_s=max(0.8, min(10.0, poll_s)),
            fresh_threshold_s=max(5.0, min(120.0, fresh_s)),
            enabled=enabled,
        )


class RadarVitalsPoller:
    """Background async poller for active device millimeter-wave radar vitals & today trend."""

    def __init__(
        self,
        *,
        device_id: str = "ASH01202",
        config: RadarConfig | None = None,
    ) -> None:
        self.config = config or RadarConfig.from_local_env()
        self._device_id = device_id.strip() or "ASH01202"
        self._task: asyncio.Task | None = None
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._session: aiohttp.ClientSession | None = None

        self._latest_raw: dict[str, Any] | None = None
        self._latest_device: str = self._device_id
        self._last_error: str = ""
        self._today_rows: list[dict[str, Any]] = []
        self._today_device: str = ""
        self._today_fetched_mono: float = 0.0
        self._today_summary_cache: dict[str, Any] = summarize_today_series(None)["summary"]

    @property
    def device_id(self) -> str:
        return self._device_id

    async def start(self) -> None:
        if not self.config.enabled:
            return
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._poll_loop(), name=f"radar-poller-{self._device_id}")

    async def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    def set_device(self, device_id: str) -> None:
        clean = device_id.strip()
        if not clean or clean == self._device_id:
            return
        self._device_id = clean
        self._latest_raw = None
        self._latest_device = clean
        self._last_error = ""
        self._today_rows = []
        self._today_device = ""
        self._today_fetched_mono = 0.0
        self._today_summary_cache = summarize_today_series(None)["summary"]
        self._wake_event.set()

    def _headers(self) -> dict[str, str]:
        hdrs = {"Content-Type": "application/json"}
        if self.config.access_token:
            hdrs["Authorization"] = f"Bearer {self.config.access_token}"
        return hdrs

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=6.0, connect=3.0)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def fetch_latest_once(self, device_id: str | None = None) -> dict[str, Any]:
        dev = (device_id or self._device_id).strip() or self._device_id
        if not self.config.enabled:
            return normalize_radar_sample(None, device_id=dev, source_host=self.config.source_host)
        url = f"{self.config.api_base}/api/v1/hardware/latest_data"
        try:
            session = await self._ensure_session()
            async with session.post(url, json={"device_id": dev}, headers=self._headers()) as resp:
                if resp.status == 404:
                    raw = None
                    err = ""
                elif resp.status != 200:
                    raw = None
                    err = f"HTTP {resp.status}"
                else:
                    body = await resp.json(content_type=None)
                    if isinstance(body, dict) and str(body.get("code", "200")) == "200":
                        data = body.get("data")
                        raw = data if isinstance(data, dict) else None
                        err = ""
                    else:
                        raw = None
                        err = str(body.get("msg") or body.get("message") or "雷达接口业务失败") if isinstance(body, dict) else "响应格式异常"
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raw = None
            err = f"{type(exc).__name__}"

        if dev == self._device_id:
            if raw is not None:
                self._latest_raw = {k: v for k, v in raw.items() if k != "account"}
                self._latest_device = dev
            elif err == "":
                self._latest_raw = None
                self._latest_device = dev
            self._last_error = err

        snap = normalize_radar_sample(
            raw if raw is not None else (self._latest_raw if dev == self._latest_device else None),
            device_id=dev,
            fresh_threshold_s=self.config.fresh_threshold_s,
            source_host=self.config.source_host,
            last_error=err,
        )
        if dev == self._device_id:
            snap["today"] = dict(self._today_summary_cache)
        return snap

    async def fetch_today(
        self,
        device_id: str | None = None,
        *,
        window_minutes: int | None = 180,
        max_points: int = 180,
        force: bool = False,
    ) -> dict[str, Any]:
        dev = (device_id or self._device_id).strip() or self._device_id
        now_m = time.monotonic()
        use_cache = (
            not force
            and dev == self._today_device
            and (now_m - self._today_fetched_mono) < self.config.today_refresh_s
        )
        rows = self._today_rows if use_cache else None
        err = ""
        if rows is None and self.config.enabled:
            url = f"{self.config.api_base}/api/v1/hardware/today_data"
            try:
                session = await self._ensure_session()
                async with session.post(url, json={"device_id": dev}, headers=self._headers()) as resp:
                    if resp.status == 200:
                        body = await resp.json(content_type=None)
                        data = body.get("data") if isinstance(body, dict) else None
                        if isinstance(data, list):
                            rows = [{k: v for k, v in x.items() if k != "account"} for x in data if isinstance(x, dict)]
                        else:
                            rows = []
                    else:
                        err = f"HTTP {resp.status}"
                        rows = self._today_rows if dev == self._today_device else []
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                err = f"{type(exc).__name__}"
                rows = self._today_rows if dev == self._today_device else []

            if dev == self._device_id and rows is not None and not err:
                self._today_rows = rows
                self._today_device = dev
                self._today_fetched_mono = now_m

        if rows and len(rows) > 200:
            loop = asyncio.get_running_loop()
            out = await loop.run_in_executor(
                None,
                lambda: summarize_today_series(rows, max_points=max_points, window_minutes=window_minutes),
            )
        else:
            out = summarize_today_series(rows or [], max_points=max_points, window_minutes=window_minutes)
        if dev == self._device_id and not err:
            self._today_summary_cache = dict(out["summary"])
        return {
            "device_id": dev,
            "ok": err == "",
            "error": err,
            "window_minutes": window_minutes,
            "summary": out["summary"],
            "series": out["series"],
        }

    def latest_snapshot(self, *, now_epoch: float | None = None) -> dict[str, Any]:
        """Instant non-blocking snapshot of the active device's latest millimeter-wave vitals."""
        raw = self._latest_raw if self._latest_device == self._device_id else None
        snap = normalize_radar_sample(
            raw,
            device_id=self._device_id,
            now_epoch=now_epoch,
            fresh_threshold_s=self.config.fresh_threshold_s,
            source_host=self.config.source_host,
            last_error=self._last_error,
        )
        snap["today"] = dict(self._today_summary_cache)
        return snap

    async def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            dev = self._device_id
            await self.fetch_latest_once(dev)
            if (
                dev != self._today_device
                or (time.monotonic() - self._today_fetched_mono) >= self.config.today_refresh_s
            ):
                await self.fetch_today(dev, window_minutes=180, max_points=180, force=True)

            self._wake_event.clear()
            try:
                await asyncio.wait_for(self._wake_event.wait(), timeout=self.config.poll_interval_s)
            except asyncio.TimeoutError:
                pass
