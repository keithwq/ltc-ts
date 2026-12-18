"""Async real-time thermal stream client backed directly by Aliyun OSS.

Watches `thermal/<DEVICE_ID>/<YYYYMMDD>/<HHMMSS>_<8hex>.bin` in Aliyun OSS
(`anqiaokj-thermal-data`) with a decoupled Producer/Consumer architecture:
- Fast 4-wave `find_latest_hhmm()` initial tail bootstrap (~200 ms, never scans 20k+ keys)
- Rolling 5-second lookback `start_after` + bounded seen-key set so intra-second random
  hex hashes (`143901_0a1b...` uploaded after `143901_fe5a...`) are NEVER skipped
- Producer loop polls OSS every ~110 ms (with idle backoff to 1.1 s), concurrently downloads
  new frames over keep-alive HTTP, sorts by MI1602 hardware `(timestamp_ms, frame_counter)`,
  and pushes into a bounded jitter buffer without ever waiting on playback
- Consumer loop uses deadline-based PLL pacing locked to hardware `Δts` (~86 ms) with gentle
  buffer-depth rate control (target 2–3 frame cushion ≈ 200–260 ms) to absorb OSS's ~200 ms
  upload bursts and eliminate periodic stop-and-go freezes
- Automatic CST midnight/date promotion when a new day folder appears
- Full telemetry & status parity with `ThermalStreamClient`
"""

from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime, timedelta, timezone
import re
import time
from typing import Any, Awaitable, Callable

import aiohttp

from .oss_client import AliyunOSSClient, AliyunOSSConfig, OSSObjectInfo
from .protocol import SPI_FRAME_BYTES, ThermalFrame, parse_spi_frame

FrameCallback = Callable[[ThermalFrame], Awaitable[None]]

_CST = timezone(timedelta(hours=8))
_HHMMSS_RE = re.compile(r"(?:^|/)(\d{6})_[^/]+\.bin$", re.IGNORECASE)


def extract_hhmmss(key: str) -> str:
    """Extract 6-digit HHMMSS prefix from an OSS .bin object key, or empty string."""
    m = _HHMMSS_RE.search(key)
    return m.group(1) if m else ""


def parse_key_cst_epoch(date_str: str, key: str) -> float | None:
    """Parse YYYYMMDD + HHMMSS from an OSS object key as CST (UTC+8) Unix epoch."""
    hhmmss = extract_hhmmss(key)
    if len(date_str) != 8 or not date_str.isdigit() or len(hhmmss) != 6:
        return None
    try:
        dt = datetime(
            int(date_str[0:4]),
            int(date_str[4:6]),
            int(date_str[6:8]),
            int(hhmmss[0:2]),
            int(hhmmss[2:4]),
            int(hhmmss[4:6]),
            tzinfo=_CST,
        )
        return dt.timestamp()
    except ValueError:
        return None


def shift_hhmmss(hhmmss: str, delta_s: int) -> str:
    """Shift a 6-digit HHMMSS clock string by delta_s seconds, clamped within 000000..235959."""
    if len(hhmmss) != 6 or not hhmmss.isdigit():
        return ""
    h = int(hhmmss[0:2])
    m = int(hhmmss[2:4])
    s = int(hhmmss[4:6])
    total = max(0, min(86399, h * 3600 + m * 60 + s + delta_s))
    return f"{total // 3600:02d}{(total % 3600) // 60:02d}{total % 60:02d}"


def parse_oss_iso_utc(iso_str: str) -> float | None:
    """Parse Aliyun OSS LastModified timestamp (e.g. '2026-12-14T07:30:01.000Z') to UNIX seconds."""
    if not iso_str:
        return None
    try:
        clean = iso_str.strip()
        if clean.endswith("Z"):
            clean = clean[:-1] + "+00:00"
        return datetime.fromisoformat(clean).timestamp()
    except ValueError:
        return None


class AliyunOSSLiveStreamClient:
    """Real-time MI1602 thermal frame stream client polling Aliyun OSS directly."""

    source: str = "aliyun_oss"

    def __init__(
        self,
        *,
        device_id: str = "ASH01202",
        oss_client: AliyunOSSClient | None = None,
        root_prefix: str = "thermal/",
        on_frame: FrameCallback | None = None,
        auto_catchup: bool = True,
        max_lag_s: float = 1.8,
        active_poll_s: float = 0.11,
        idle_poll_s: float = 0.50,
        should_defer_catchup: Callable[[], bool] | None = None,
    ) -> None:
        self.device_id = device_id.strip() or "ASH01202"
        self.oss = oss_client or AliyunOSSClient(AliyunOSSConfig.from_local_env())
        self.root_prefix = root_prefix if root_prefix.endswith("/") else root_prefix + "/"
        self._on_frame = on_frame
        self.auto_catchup = auto_catchup
        self.max_lag_s = max(0.5, float(max_lag_s))
        self.active_poll_s = max(0.08, float(active_poll_s))
        self.idle_poll_s = max(0.30, float(idle_poll_s))
        self._should_defer_catchup = should_defer_catchup

        # Tight cross-cloud HTTP timeouts so a single stalled TCP socket never blocks for 15s
        self._list_timeout = aiohttp.ClientTimeout(total=3.5, sock_connect=2.0, sock_read=2.5)
        self._get_timeout = aiohttp.ClientTimeout(total=2.8, sock_connect=1.8, sock_read=2.0)

        self._task: asyncio.Task | None = None
        self._consumer_task: asyncio.Task | None = None
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._emit_event = asyncio.Event()
        self._force_reprobe: bool = False

        # Decoupled jitter buffer shared between producer (OSS poller) and consumer (PLL pacer)
        self._emit_queue: deque[tuple[OSSObjectInfo, ThermalFrame]] = deque()
        self._last_queued_sig: tuple[int, int] | None = None  # (timestamp_ms, frame_counter)

        self._running = False
        self._connected = False
        self._connected_at_mono: float = 0.0
        self._last_error: str = ""
        self._consecutive_errors: int = 0

        # OSS cursor & dedup window
        self._active_date: str = ""
        self._day_prefix: str = ""
        self._watermark_hhmmss: str = ""
        self._last_key: str = ""
        self._last_modified: str = ""
        self._last_modified_ts: float | None = None
        self._last_key_to_oss_s: float | None = None
        self._last_day_probe_mono: float = 0.0
        self._seen_order: deque[str] = deque()
        self._seen_set: set[str] = set()
        self._max_seen: int = 3000
        self._current_poll_s: float = self.active_poll_s
        self._last_list_ms: float = 0.0
        self._last_download_ms: float = 0.0
        self._last_poll_ms: float = 0.0
        self._timeout_drops: int = 0
        self._last_batch_rx_mono: float = 0.0

        # Live rolling metrics (parity with ThermalStreamClient)
        self._rx_times: deque[float] = deque(maxlen=60)
        self._sensor_samples: deque[tuple[int, int]] = deque(maxlen=60)
        self._pace_samples: deque[tuple[float, float]] = deque(maxlen=40)
        self._telemetry_history: deque[dict] = deque(maxlen=180)
        self._frames_received: int = 0
        self._live_frames_received: int = 0
        self._crc_errors: int = 0
        self._reconnect_count: int = 0
        self._catchup_count: int = 0
        self._last_frame: ThermalFrame | None = None
        self._last_frame_sig: tuple[int, int] | None = None
        self._last_rx_mono: float = 0.0
        self._last_new_frame_mono: float = 0.0
        self._queue_lag_s: float = 0.0
        self._upstream_pace: float = 1.0
        self._min_clock_delta: float | None = None
        self._last_sensor_s: float | None = None
        self._upstream_lag_drift_s: float = 0.0

    @property
    def ws_base(self) -> str:
        return f"oss://{self.oss.config.bucket}/{self.root_prefix.rstrip('/')}"

    @property
    def ws_url(self) -> str:
        return f"oss://{self.oss.config.bucket}/{self._day_prefix or (self.root_prefix + self.device_id + '/')}"

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def last_frame(self) -> ThermalFrame | None:
        return self._last_frame

    def _oss_clock_offset_s(self) -> float:
        offset = getattr(self.oss, "last_server_clock_offset_s", None)
        return float(offset) if offset is not None else 0.0

    def _oss_now_epoch(self) -> float:
        return time.time() + self._oss_clock_offset_s()

    def _today_cst(self) -> str:
        return datetime.fromtimestamp(self._oss_now_epoch(), tz=_CST).strftime("%Y%m%d")

    async def _oss_list(
        self,
        *,
        prefix: str = "",
        delimiter: str = "",
        max_keys: int = 100,
        continuation_token: str = "",
        start_after: str = "",
        session: aiohttp.ClientSession | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "prefix": prefix,
            "delimiter": delimiter,
            "max_keys": max_keys,
            "continuation_token": continuation_token,
            "start_after": start_after,
            "session": session,
        }
        if isinstance(self.oss, AliyunOSSClient):
            kwargs["timeout"] = self._list_timeout
        return await asyncio.wait_for(self.oss.list_objects(**kwargs), timeout=4.0)

    async def _oss_get(
        self,
        key: str,
        *,
        session: aiohttp.ClientSession | None = None,
    ) -> bytes:
        kwargs: dict[str, Any] = {"session": session}
        if isinstance(self.oss, AliyunOSSClient):
            kwargs["timeout"] = self._get_timeout
        return await asyncio.wait_for(self.oss.get_object_bytes(key, **kwargs), timeout=3.2)

    async def _oss_find_latest_hhmm(
        self,
        prefix: str,
        *,
        session: aiohttp.ClientSession | None = None,
    ) -> str | None:
        kwargs: dict[str, Any] = {"session": session}
        if isinstance(self.oss, AliyunOSSClient):
            kwargs["timeout"] = self._list_timeout
        return await asyncio.wait_for(self.oss.find_latest_hhmm(prefix, **kwargs), timeout=8.0)

    def _mark_seen(self, key: str) -> None:
        if key in self._seen_set:
            return
        self._seen_set.add(key)
        self._seen_order.append(key)
        while len(self._seen_order) > self._max_seen:
            old = self._seen_order.popleft()
            self._seen_set.discard(old)

    def _reset_metrics(self) -> None:
        self._emit_queue.clear()
        self._last_queued_sig = None
        self._active_date = ""
        self._day_prefix = ""
        self._watermark_hhmmss = ""
        self._last_key = ""
        self._last_modified = ""
        self._last_modified_ts = None
        self._last_key_to_oss_s = None
        self._last_day_probe_mono = 0.0
        self._consecutive_errors = 0
        self._seen_order.clear()
        self._seen_set.clear()
        self._current_poll_s = self.active_poll_s
        self._last_list_ms = 0.0
        self._last_download_ms = 0.0
        self._last_poll_ms = 0.0
        self._timeout_drops = 0
        self._last_batch_rx_mono = 0.0
        self._rx_times.clear()
        self._sensor_samples.clear()
        self._pace_samples.clear()
        self._telemetry_history.clear()
        self._frames_received = 0
        self._live_frames_received = 0
        self._crc_errors = 0
        self._reconnect_count = 0
        self._catchup_count = 0
        self._last_frame = None
        self._last_frame_sig = None
        self._last_rx_mono = 0.0
        self._last_new_frame_mono = 0.0
        self._connected_at_mono = 0.0
        self._last_error = ""
        self._queue_lag_s = 0.0
        self._upstream_pace = 1.0
        self._min_clock_delta = None
        self._last_sensor_s = None
        self._upstream_lag_drift_s = 0.0

    async def start(self) -> None:
        if self._task and not self._task.done():
            return
        self._stop_event.clear()
        self._wake_event.clear()
        self._emit_event.clear()
        self._running = True
        self._consumer_task = asyncio.create_task(self._consumer_loop(), name=f"thermal-oss-pacer-{self.device_id}")
        self._task = asyncio.create_task(self._run_loop(), name=f"thermal-oss-poller-{self.device_id}")

    async def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        self._wake_event.set()
        self._emit_event.set()
        for t in (self._task, self._consumer_task):
            if t and not t.done():
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass
        self._task = None
        self._consumer_task = None
        self._emit_queue.clear()
        self._connected = False

    async def switch_device(self, device_id: str, ws_base: str | None = None) -> None:
        clean_id = device_id.strip()
        if not clean_id:
            raise ValueError("device_id cannot be empty")
        await self.stop()
        self.device_id = clean_id
        self._reset_metrics()
        await self.start()

    def configure_latency_policy(self, *, auto_catchup: bool | None = None, max_lag_s: float | None = None) -> None:
        if auto_catchup is not None:
            self.auto_catchup = bool(auto_catchup)
        if max_lag_s is not None:
            self.max_lag_s = max(0.5, min(30.0, float(max_lag_s)))

    async def force_catchup(self) -> bool:
        """Immediately flush queued backlog, re-probe the newest OSS tail object, and jump to live head."""
        if not self._running:
            return False
        self._emit_queue.clear()
        self._last_queued_sig = None
        self._force_reprobe = True
        self._catchup_count += 1
        self._wake_event.set()
        return True

    def _compute_rates(self, now_mono: float | None = None) -> tuple[float, float]:
        now = time.monotonic() if now_mono is None else now_mono
        recent = [t for t in self._rx_times if now - t <= 4.5]
        rx_fps = 0.0
        if len(recent) >= 2:
            span = recent[-1] - recent[0]
            if span >= 0.35:
                rx_fps = (len(recent) - 1) / span

        sensor_fps = 0.0
        if len(self._sensor_samples) >= 2:
            fc0, ts0 = self._sensor_samples[0]
            fc1, ts1 = self._sensor_samples[-1]
            dt_ms = ts1 - ts0
            dfc = fc1 - fc0
            if dt_ms > 0 and dfc >= 0:
                sensor_fps = dfc / (dt_ms / 1000.0)
        return rx_fps, sensor_fps

    def _compute_jitter_p90_ms(self, now_mono: float | None = None) -> float:
        now = time.monotonic() if now_mono is None else now_mono
        recent = [t for t in self._rx_times if now - t <= 6.0]
        if len(recent) < 3:
            return 0.0
        dts = sorted(recent[i] - recent[i - 1] for i in range(1, len(recent)))
        return dts[min(len(dts) - 1, int(len(dts) * 0.90))] * 1000.0

    def _stream_state(self, now_mono: float | None = None) -> tuple[str, float]:
        now = time.monotonic() if now_mono is None else now_mono
        if not self._connected:
            return "disconnected", 0.0
        if self._last_frame is None:
            idle = max(0.0, now - self._connected_at_mono) if self._connected_at_mono else 0.0
            return "waiting", idle
        idle = max(0.0, now - self._last_new_frame_mono) if self._last_new_frame_mono else 0.0
        if idle > 4.5 or (self._live_frames_received == 0 and idle > 1.8):
            return "stale_cache", idle
        if self._live_frames_received == 0:
            return "waiting", idle
        return "live", idle

    def record_frame_arrival(
        self,
        frame: ThermalFrame,
        now_mono: float,
        *,
        is_bootstrap: bool = False,
        last_modified_ts: float | None = None,
    ) -> bool:
        sig = (frame.header.frame_counter, frame.header.timestamp_ms)
        is_duplicate = self._last_frame_sig == sig
        is_regressive = False
        if not is_duplicate and self._last_frame is not None and not is_bootstrap:
            prev_ts = self._last_frame.header.timestamp_ms
            cur_ts = frame.header.timestamp_ms
            if 0 <= (prev_ts - cur_ts) < 10_000 and frame.header.frame_counter <= self._last_frame.header.frame_counter:
                is_regressive = True

        self._frames_received += 1
        if not frame.crc_ok:
            self._crc_errors += 1
        self._last_rx_mono = now_mono

        if is_duplicate or is_regressive:
            return False

        self._last_frame = frame
        self._last_frame_sig = sig
        self._last_new_frame_mono = now_mono
        self._sensor_samples.append(sig)

        if not is_bootstrap:
            self._live_frames_received += 1
            self._rx_times.append(now_mono)
            sensor_s = frame.header.timestamp_ms / 1000.0
            if self._pace_samples and sensor_s < self._pace_samples[-1][1] - 0.5:
                self._pace_samples.clear()
            self._pace_samples.append((now_mono, sensor_s))
            if len(self._pace_samples) >= 4:
                dw = self._pace_samples[-1][0] - self._pace_samples[0][0]
                ds = self._pace_samples[-1][1] - self._pace_samples[0][1]
                if dw >= 1.0 and 0 < ds <= dw * 2.0:
                    self._upstream_pace = max(0.1, min(1.2, ds / dw))

            # Track hardware-clock vs wall-clock drift to expose upstream device/cloud FIFO queueing
            delta = now_mono - sensor_s
            if (
                self._min_clock_delta is None
                or self._last_sensor_s is None
                or sensor_s < self._last_sensor_s - 0.5
                or abs(delta - self._min_clock_delta) > 60.0
            ):
                self._min_clock_delta = delta
            elif delta < self._min_clock_delta:
                self._min_clock_delta = delta
            self._last_sensor_s = sensor_s
            self._upstream_lag_drift_s = max(0.0, delta - self._min_clock_delta)

        if last_modified_ts is not None:
            self._queue_lag_s = max(0.0, self._oss_now_epoch() - last_modified_ts)

        rx_fps, sensor_fps = self._compute_rates(now_mono)
        st = frame.stats()
        self._telemetry_history.append(
            {
                "t": round(frame.received_at, 2),
                "fc": frame.header.frame_counter,
                "vdd": round(frame.header.vdd_v, 4),
                "tdie": round(frame.header.die_temp_c, 2),
                "rx_fps": round(rx_fps, 2),
                "sensor_fps": round(sensor_fps, 2),
                "upstream_pace": round(self._upstream_pace, 3),
                "queue_lag_s": round(self._queue_lag_s, 2),
                "min_c": st["min_c"],
                "max_c": st["max_c"],
                "mean_c": st["mean_c"],
                "crc_ok": frame.crc_ok,
            }
        )
        return True

    def status(self) -> dict[str, Any]:
        now = time.monotonic()
        rx_fps, sensor_fps = self._compute_rates(now)
        stream_state, idle_s = self._stream_state(now)
        jitter_p90_ms = self._compute_jitter_p90_ms(now) if stream_state == "live" else 0.0
        last_meta = self._last_frame.to_meta_dict() if self._last_frame else None
        oss_age_s = max(0.0, self._oss_now_epoch() - self._last_modified_ts) if self._last_modified_ts else None
        clock_off = getattr(self.oss, "last_server_clock_offset_s", None)
        return {
            "source": self.source,
            "running": self._running,
            "connected": self._connected,
            "stream_state": stream_state,
            "idle_seconds": round(idle_s, 1),
            "cached_burst_only": self._connected and self._frames_received > 0 and self._live_frames_received == 0,
            "device_id": self.device_id,
            "ws_url": self.ws_url,
            "oss_bucket": self.oss.config.bucket,
            "oss_region": self.oss.config.region,
            "oss_prefix": self._day_prefix,
            "oss_last_key": self._last_key,
            "oss_last_modified": self._last_modified,
            "oss_age_s": round(oss_age_s, 1) if oss_age_s is not None else None,
            "oss_clock_offset_s": round(clock_off, 2) if clock_off is not None else None,
            "key_to_oss_s": round(self._last_key_to_oss_s, 1) if self._last_key_to_oss_s is not None else None,
            "upstream_lag_drift_s": round(self._upstream_lag_drift_s, 2) if stream_state == "live" else 0.0,
            "poll_interval_ms": int(round(self._current_poll_s * 1000)),
            "list_latency_ms": round(self._last_list_ms, 1),
            "download_latency_ms": round(self._last_download_ms, 1),
            "poll_latency_ms": round(self._last_poll_ms, 1),
            "timeout_drops": self._timeout_drops,
            "jitter_buffer_len": len(self._emit_queue),
            "frames_received": self._frames_received,
            "live_frames_received": self._live_frames_received,
            "crc_errors": self._crc_errors,
            "reconnect_count": self._reconnect_count,
            "rx_fps": round(rx_fps, 2),
            "sensor_fps": round(sensor_fps, 2),
            "upstream_pace": round(self._upstream_pace, 3) if stream_state == "live" else 0.0,
            "verified_pace": 1.0,
            "upstream_throttled": stream_state == "live" and self._upstream_pace < 0.85,
            "jitter_p90_ms": round(jitter_p90_ms, 1),
            "queue_lag_s": round(min(999.0, self._queue_lag_s), 2) if stream_state == "live" else 0.0,
            "auto_catchup": self.auto_catchup,
            "max_lag_s": round(self.max_lag_s, 2),
            "catchup_count": self._catchup_count,
            "probe_cooldown_s": 0.0,
            "ws_compress": 0,
            "last_error": self._last_error,
            "last_frame": last_meta,
        }

    def telemetry_history(self) -> list[dict]:
        return list(self._telemetry_history)

    async def _download_and_sort_batch(
        self,
        objs: list[OSSObjectInfo],
        sess: aiohttp.ClientSession | None,
        *,
        batch_budget_s: float | None = None,
    ) -> list[tuple[OSSObjectInfo, ThermalFrame]]:
        if not objs:
            return []
        sem = asyncio.Semaphore(12)

        async def _get_one(obj: OSSObjectInfo) -> tuple[OSSObjectInfo, ThermalFrame] | None:
            async with sem:
                try:
                    raw = await self._oss_get(obj.key, session=sess)
                    if len(raw) != SPI_FRAME_BYTES:
                        return None
                    frame = parse_spi_frame(
                        raw,
                        verify_crc=True,
                        received_at=time.time(),
                        source_name=f"{self.device_id}/{obj.key.rsplit('/', 1)[-1]}",
                    )
                    return obj, frame
                except asyncio.CancelledError:
                    raise
                except Exception:
                    return None

        budget = batch_budget_s if batch_budget_s is not None else max(1.6, min(3.2, self.max_lag_s + 1.0))
        tasks = [asyncio.create_task(_get_one(o)) for o in objs]
        done, pending = await asyncio.wait(tasks, timeout=budget)
        if pending:
            self._timeout_drops += len(pending)
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

        valid: list[tuple[OSSObjectInfo, ThermalFrame]] = []
        for t in done:
            if t.cancelled():
                continue
            try:
                res = t.result()
            except Exception:
                continue
            if res is not None:
                valid.append(res)
        # Restore exact hardware chronological order even across intra-second random hashes
        valid.sort(key=lambda pair: (extract_hhmmss(pair[0].key), pair[1].header.timestamp_ms, pair[1].header.frame_counter))
        return valid

    async def _emit_one(
        self,
        obj: OSSObjectInfo,
        frame: ThermalFrame,
        *,
        is_bootstrap: bool = False,
    ) -> None:
        self._last_key = obj.key
        self._last_modified = obj.last_modified
        lm_ts = parse_oss_iso_utc(obj.last_modified)
        self._last_modified_ts = lm_ts
        key_ts = parse_key_cst_epoch(self._active_date, obj.key)
        if lm_ts is not None and key_ts is not None:
            diff = lm_ts - key_ts
            if -5.0 <= diff <= 3600.0:
                self._last_key_to_oss_s = max(0.0, diff)
        now_mono = time.monotonic()
        is_new = self.record_frame_arrival(
            frame,
            now_mono,
            is_bootstrap=is_bootstrap,
            last_modified_ts=lm_ts,
        )
        if is_new and self._on_frame is not None:
            await self._on_frame(frame)

    def _enqueue_batch(self, batch: list[tuple[OSSObjectInfo, ThermalFrame]]) -> int:
        """Append monotonically ordered frames into the decoupled jitter buffer."""
        added = 0
        for obj, frame in batch:
            sig = (frame.header.timestamp_ms, frame.header.frame_counter)
            if self._last_queued_sig is not None:
                prev_ts, prev_fc = self._last_queued_sig
                cur_ts, cur_fc = sig
                if sig == self._last_queued_sig:
                    continue
                # Ignore out-of-order older frames (<10s behind); still allow real reboot wraps
                if 0 <= (prev_ts - cur_ts) < 10_000 and cur_fc <= prev_fc:
                    continue
            self._emit_queue.append((obj, frame))
            self._last_queued_sig = sig
            added += 1

        # Enforce both queue depth cap and real max_lag_s staleness trim when catchup is permitted
        defer = self._should_defer_catchup is not None and self._should_defer_catchup()
        if self.auto_catchup and not defer and len(self._emit_queue) > 1:
            trimmed = False
            if len(self._emit_queue) > 6:
                while len(self._emit_queue) > 2:
                    self._emit_queue.popleft()
                trimmed = True
            # Also drop head frames that lag behind the queued tail by more than max_lag_s
            tail_lm = parse_oss_iso_utc(self._emit_queue[-1][0].last_modified)
            if tail_lm is not None:
                while len(self._emit_queue) > 2:
                    head_lm = parse_oss_iso_utc(self._emit_queue[0][0].last_modified)
                    if head_lm is not None and (tail_lm - head_lm) > self.max_lag_s:
                        self._emit_queue.popleft()
                        trimmed = True
                    else:
                        break
            if trimmed:
                self._catchup_count += 1

        if added > 0:
            self._emit_event.set()
        return added

    async def _consumer_loop(self) -> None:
        """Independent deadline-based PLL pacer emitting queued frames smoothly at hardware Δts."""
        prev_ts_ms: int | None = None
        next_emit_mono: float = 0.0
        last_emit_mono: float = 0.0

        while not self._stop_event.is_set():
            if not self._emit_queue:
                self._emit_event.clear()
                try:
                    await asyncio.wait_for(self._emit_event.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    pass
                continue

            obj, frame = self._emit_queue.popleft()
            qlen_after = len(self._emit_queue)
            now = time.monotonic()

            # Compute native hardware interval between consecutive frames (clamped so single-frame
            # upstream drops of 172ms don't create a visible pause)
            hw_dt_s = 0.086
            cur_ts_ms = frame.header.timestamp_ms
            if prev_ts_ms is not None:
                raw_dt_ms = cur_ts_ms - prev_ts_ms
                if 35 <= raw_dt_ms <= 260:
                    hw_dt_s = min(0.135, raw_dt_ms / 1000.0)
                elif raw_dt_ms > 260 or raw_dt_ms < -10_000:
                    hw_dt_s = 0.086

            # When recording defers catchup and a backlog builds, drain immediately at full speed
            # so lossless recording keeps every frame without dragging live viewing tens of seconds behind!
            defer = self._should_defer_catchup is not None and self._should_defer_catchup()
            if defer and qlen_after >= 5:
                step_s = 0.0
            else:
                # Lean PLL cushion (~1-2 frames) so burst arrivals play smoothly without adding lag
                if qlen_after >= 5:
                    scale = 0.65
                elif qlen_after >= 4:
                    scale = 0.72
                elif qlen_after == 3:
                    scale = 0.85
                elif qlen_after == 2:
                    scale = 0.96
                elif qlen_after == 1:
                    scale = 1.04
                else:
                    scale = 1.08
                step_s = max(0.035, min(0.140, hw_dt_s * scale))

            # If recovering from idle/empty gap > 0.35s or flushing backlog, emit immediately
            if step_s == 0.0 or last_emit_mono == 0.0 or (now - last_emit_mono) > 0.35:
                next_emit_mono = now
            else:
                wait_s = next_emit_mono - now
                if wait_s > 0.002:
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=wait_s)
                        break
                    except asyncio.TimeoutError:
                        pass
                now = time.monotonic()
                # Prevent runaway drift if system ever paused briefly
                if (now - next_emit_mono) > 0.25:
                    next_emit_mono = now

            prev_ts_ms = cur_ts_ms
            last_emit_mono = time.monotonic()
            next_emit_mono = max(last_emit_mono, next_emit_mono) + step_s

            try:
                await self._emit_one(obj, frame, is_bootstrap=False)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass

    async def _discover_active_date(self, sess: aiohttp.ClientSession | None) -> tuple[str, str, str | None]:
        """Return (date_str, day_prefix, latest_hhmm) preferring today's CST folder."""
        today = self._today_cst()
        today_pref = f"{self.root_prefix}{self.device_id}/{today}/"
        hhmm = await self._oss_find_latest_hhmm(today_pref, session=sess)
        if hhmm is not None:
            return today, today_pref, hhmm

        dev_pref = f"{self.root_prefix}{self.device_id}/"
        res = await self._oss_list(prefix=dev_pref, delimiter="/", max_keys=200, session=sess)
        dates = sorted(
            (p[len(dev_pref) :].strip("/") for p in res["common_prefixes"] if p[len(dev_pref) :].strip("/")),
            reverse=True,
        )
        for d in dates:
            dp = f"{dev_pref}{d}/"
            d_hhmm = await self._oss_find_latest_hhmm(dp, session=sess)
            if d_hhmm is not None:
                return d, dp, d_hhmm

        return today, today_pref, None

    async def _bootstrap_tail(self, sess: aiohttp.ClientSession | None) -> None:
        t0 = time.perf_counter()

        # Fast path (1 single cross-cloud RTT): probe today's CST tail (now - 20s) directly!
        today = self._today_cst()
        today_pref = f"{self.root_prefix}{self.device_id}/{today}/"
        now_cst = datetime.fromtimestamp(self._oss_now_epoch(), tz=_CST)
        fast_start = shift_hhmmss(now_cst.strftime("%H%M%S"), -20)
        tail_objs: list[OSSObjectInfo] = []
        fast_hit = False
        try:
            fast_page = await self._oss_list(
                prefix=today_pref,
                start_after=f"{today_pref}{fast_start}",
                max_keys=500,
                session=sess,
            )
            fast_bins = [o for o in fast_page["objects"] if o.size == SPI_FRAME_BYTES and o.key.lower().endswith(".bin")]
            if fast_bins and not fast_page["is_truncated"]:
                self._active_date = today
                self._day_prefix = today_pref
                tail_objs = fast_bins
                fast_hit = True
        except Exception:
            fast_hit = False

        if not fast_hit:
            date_str, day_pref, latest_hhmm = await self._discover_active_date(sess)
            self._active_date = date_str
            self._day_prefix = day_pref

            if latest_hhmm is None:
                self._connected = True
                self._connected_at_mono = time.monotonic()
                self._last_list_ms = (time.perf_counter() - t0) * 1000.0
                self._last_download_ms = 0.0
                self._last_poll_ms = self._last_list_ms
                self._current_poll_s = self.idle_poll_s
                return

            start_hhmmss = shift_hhmmss(f"{latest_hhmm}00", -60)
            token = ""
            pages = 0
            while True:
                page = await self._oss_list(
                    prefix=day_pref,
                    start_after=f"{day_pref}{start_hhmmss}" if not token else "",
                    continuation_token=token,
                    max_keys=1000,
                    session=sess,
                )
                pages += 1
                for o in page["objects"]:
                    if o.size == SPI_FRAME_BYTES and o.key.lower().endswith(".bin"):
                        tail_objs.append(o)
                if not page["is_truncated"] or not page["next_continuation_token"] or pages >= 6:
                    break
                token = page["next_continuation_token"]

        t_list_done = time.perf_counter()
        self._last_list_ms = (t_list_done - t0) * 1000.0

        for o in tail_objs:
            self._mark_seen(o.key)

        self._connected = True
        self._connected_at_mono = time.monotonic()
        self._last_error = ""
        self._consecutive_errors = 0

        if tail_objs:
            last_obj = tail_objs[-1]
            self._last_key = last_obj.key
            self._last_modified = last_obj.last_modified
            self._last_modified_ts = parse_oss_iso_utc(last_obj.last_modified)
            wm = extract_hhmmss(last_obj.key)
            if wm:
                self._watermark_hhmmss = wm

            batch = await self._download_and_sort_batch(tail_objs[-4:], sess)
            self._last_download_ms = (time.perf_counter() - t_list_done) * 1000.0
            if batch:
                best_obj, best_frame = batch[-1]
                lm_ts = parse_oss_iso_utc(best_obj.last_modified)
                is_recent = lm_ts is not None and (self._oss_now_epoch() - lm_ts) <= 8.0
                if is_recent:
                    self._last_batch_rx_mono = time.monotonic()
                    self._current_poll_s = self.active_poll_s
                    if self._consumer_task is not None and not self._consumer_task.done():
                        # Pre-seed last 2 frames so live playback starts smooth with minimal lag
                        self._enqueue_batch(batch[-2:])
                    else:
                        await self._emit_one(best_obj, best_frame, is_bootstrap=False)
                else:
                    self._current_poll_s = self.idle_poll_s
                    self._last_queued_sig = (best_frame.header.timestamp_ms, best_frame.header.frame_counter)
                    await self._emit_one(best_obj, best_frame, is_bootstrap=True)
        else:
            self._last_download_ms = 0.0

        self._last_poll_ms = (time.perf_counter() - t0) * 1000.0

    def _trim_objs_for_live_catchup(self, objs: list[OSSObjectInfo]) -> list[OSSObjectInfo]:
        """Trim excess or stale-span OSS objects before download so cross-cloud links never snowball."""
        if len(objs) <= 3:
            return objs
        trimmed = objs
        # If cross-cloud downloads are already slow (>550ms) or a big burst accumulated, keep only freshest tail
        cap = 4 if self._last_download_ms > 550.0 else 8
        if len(trimmed) > cap:
            trimmed = trimmed[-4:]
            self._catchup_count += 1
        # Even at low FPS (e.g. 0.5-2 FPS rural 4G), cap the time span of objects in one batch to max_lag_s
        if len(trimmed) > 3:
            newest_lm = parse_oss_iso_utc(trimmed[-1].last_modified)
            oldest_lm = parse_oss_iso_utc(trimmed[0].last_modified)
            if newest_lm is not None and oldest_lm is not None and (newest_lm - oldest_lm) > self.max_lag_s:
                cutoff = newest_lm - self.max_lag_s
                fresh = [o for o in trimmed if (parse_oss_iso_utc(o.last_modified) or newest_lm) >= cutoff]
                if len(fresh) < 2:
                    fresh = trimmed[-2:]
                if len(fresh) < len(trimmed):
                    trimmed = fresh
                    self._catchup_count += 1
        return trimmed

    async def _poll_once(self, sess: aiohttp.ClientSession | None) -> None:
        t0 = time.perf_counter()
        now_mono = time.monotonic()

        today = self._today_cst()
        if self._active_date != today and (now_mono - self._last_day_probe_mono) >= 5.0:
            self._last_day_probe_mono = now_mono
            today_pref = f"{self.root_prefix}{self.device_id}/{today}/"
            probe = await self._oss_list(prefix=today_pref, max_keys=5, session=sess)
            today_bins = [o for o in probe["objects"] if o.size == SPI_FRAME_BYTES and o.key.lower().endswith(".bin")]
            if today_bins:
                self._seen_order.clear()
                self._seen_set.clear()
                self._watermark_hhmmss = ""
                await self._bootstrap_tail(sess)
                return

        start_after = ""
        if self._watermark_hhmmss:
            start_after = f"{self._day_prefix}{shift_hhmmss(self._watermark_hhmmss, -3)}"

        new_objs: list[OSSObjectInfo] = []
        token = ""
        pages = 0
        hit_page_cap = False
        while True:
            page = await self._oss_list(
                prefix=self._day_prefix,
                start_after=start_after if not token else "",
                continuation_token=token,
                max_keys=500,
                session=sess,
            )
            pages += 1
            for o in page["objects"]:
                if o.size == SPI_FRAME_BYTES and o.key.lower().endswith(".bin"):
                    if o.key not in self._seen_set:
                        new_objs.append(o)
            if not page["is_truncated"] or not page["next_continuation_token"]:
                break
            if pages >= 3:
                hit_page_cap = True
                break
            token = page["next_continuation_token"]

        t_list_done = time.perf_counter()
        self._last_list_ms = (t_list_done - t0) * 1000.0
        self._consecutive_errors = 0

        defer = self._should_defer_catchup is not None and self._should_defer_catchup()
        if hit_page_cap and self.auto_catchup and not defer:
            self._catchup_count += 1
            self._emit_queue.clear()
            self._last_queued_sig = None
            await self._bootstrap_tail(sess)
            return

        if not new_objs:
            self._last_download_ms = 0.0
            self._last_poll_ms = self._last_list_ms
            ref_mono = max(self._last_batch_rx_mono, self._last_new_frame_mono)
            idle_now = (time.monotonic() - ref_mono) if ref_mono else 999.0
            self._current_poll_s = self.idle_poll_s if idle_now > 4.5 else self.active_poll_s
            return

        for o in new_objs:
            self._mark_seen(o.key)
            wm = extract_hhmmss(o.key)
            if wm and wm > self._watermark_hhmmss:
                self._watermark_hhmmss = wm

        if self.auto_catchup and not defer:
            new_objs = self._trim_objs_for_live_catchup(new_objs)

        # When recording (defer=True) and a large backlog exists, stream in chunks of 12 instead of blocking on 100s
        chunk_size = 12 if (defer and len(new_objs) > 12) else len(new_objs)
        dl_start = time.perf_counter()
        any_emitted = False
        for i in range(0, len(new_objs), max(1, chunk_size)):
            if self._stop_event.is_set():
                break
            chunk = new_objs[i : i + chunk_size]
            budget = 4.5 if defer else None
            batch = await self._download_and_sort_batch(chunk, sess, batch_budget_s=budget)
            if not batch:
                continue
            any_emitted = True
            self._last_batch_rx_mono = time.monotonic()
            self._current_poll_s = self.active_poll_s
            if self._consumer_task is not None and not self._consumer_task.done():
                self._enqueue_batch(batch)
            else:
                # Direct synchronous fallback (used when unit tests invoke _poll_once directly)
                for obj, frame in batch:
                    if self._stop_event.is_set():
                        break
                    await self._emit_one(obj, frame, is_bootstrap=False)

        self._last_download_ms = (time.perf_counter() - dl_start) * 1000.0
        self._last_poll_ms = (time.perf_counter() - t0) * 1000.0
        if not any_emitted:
            return

    async def _run_loop(self) -> None:
        backoff = 0.5
        connector = aiohttp.TCPConnector(limit=16, keepalive_timeout=15, enable_cleanup_closed=True)
        timeout = aiohttp.ClientTimeout(total=4.0, sock_connect=2.0, sock_read=2.5)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as sess:
            while not self._stop_event.is_set():
                loop_start = time.perf_counter()
                try:
                    if not self.oss.config.has_access_key:
                        self._connected = False
                        self._last_error = "未配置阿里云 OSS AccessKey（请检查本地 .env.local）"
                        await asyncio.wait_for(self._stop_event.wait(), timeout=3.0)
                        continue

                    if not self._connected or self._force_reprobe:
                        self._force_reprobe = False
                        await self._bootstrap_tail(sess)
                        backoff = 0.5
                    else:
                        await self._poll_once(sess)
                        backoff = 0.5

                    # Period-locked sleep: subtract network time so active polls stay locked to ~110ms
                    elapsed = time.perf_counter() - loop_start
                    rem = max(0.015, self._current_poll_s - elapsed)
                    self._wake_event.clear()
                    try:
                        await asyncio.wait_for(self._wake_event.wait(), timeout=rem)
                    except asyncio.TimeoutError:
                        pass
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._consecutive_errors += 1
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    is_auth_err = isinstance(exc, PermissionError)
                    # Tolerate 1-2 transient cross-cloud timeouts/resets without blowing away cursor & running 26-req bootstrap
                    if self._connected and not is_auth_err and self._consecutive_errors <= 2:
                        try:
                            await asyncio.wait_for(self._stop_event.wait(), timeout=0.15 * self._consecutive_errors)
                        except asyncio.TimeoutError:
                            pass
                        continue
                    self._connected = False
                    self._reconnect_count += 1
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                    except asyncio.TimeoutError:
                        backoff = min(backoff * 1.5, 5.0)
