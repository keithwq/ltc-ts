"""Async WebSocket client for ASH012xx networked thermal prototypes."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import Awaitable, Callable

import aiohttp

from .protocol import SPI_FRAME_BYTES, ThermalFrame, parse_spi_frame

DEFAULT_WS_BASE = "wss://api.health-track.anqiaokj.com/ws/thermal"

FrameCallback = Callable[[ThermalFrame], Awaitable[None]]


class ThermalStreamClient:
    """Connects to an ASH012xx WebSocket thermal stream with auto-reconnect and live telemetry."""

    def __init__(
        self,
        device_id: str = "ASH01202",
        ws_base: str = DEFAULT_WS_BASE,
        on_frame: FrameCallback | None = None,
        auto_catchup: bool = True,
        max_lag_s: float = 1.8,
        should_defer_catchup: Callable[[], bool] | None = None,
    ) -> None:
        self.device_id = device_id
        self.ws_base = ws_base.rstrip("/")
        self._on_frame = on_frame
        self.auto_catchup = auto_catchup
        self.max_lag_s = max(0.5, float(max_lag_s))
        self._should_defer_catchup = should_defer_catchup

        self._task: asyncio.Task | None = None
        self._stop_event = asyncio.Event()
        self._active_ws: aiohttp.ClientWebSocketResponse | None = None
        self._active_session: aiohttp.ClientSession | None = None
        self._handover_task: asyncio.Task | None = None
        self._ready_handover: tuple[aiohttp.ClientWebSocketResponse, ThermalFrame | None] | None = None
        self._fast_reconnect: bool = False
        self._running = False
        self._connected = False
        self._connected_at_mono: float = 0.0
        self._ws_compress: int = 0
        self._last_error: str = ""

        # Live rolling metrics
        self._rx_times: deque[float] = deque(maxlen=60)  # post-burst frame arrival monotonic times
        self._sensor_samples: deque[tuple[int, int]] = deque(maxlen=60)  # (fc, ts_ms)
        self._pace_samples: deque[tuple[float, float]] = deque(maxlen=40)  # (wall_mono, sensor_s)
        self._telemetry_history: deque[dict] = deque(maxlen=180)
        self._frames_received: int = 0
        self._live_frames_received: int = 0
        self._crc_errors: int = 0
        self._last_frame: ThermalFrame | None = None
        self._last_rx_mono: float = 0.0
        self._last_new_frame_mono: float = 0.0
        self._last_frame_sig: tuple[int, int] | None = None
        self._reconnect_count: int = 0

        # Real-time FIFO queue lag estimation with adaptive upstream pace calibration
        self._min_clock_delta: float | None = None
        self._last_sensor_s: float | None = None
        self._queue_lag_s: float = 0.0
        self._verified_pace: float = 1.0  # Calibrated cloud delivery pace (sensor_s / wall_s)
        self._upstream_pace: float = 1.0  # Rolling observed sensor_s / wall_s
        self._upstream_throttled: bool = False
        self._verified_live_streak: int = 0
        self._last_catchup_mono: float = 0.0
        self._catchup_count: int = 0
        self._catchup_cooldown_s: float = 5.0
        self._probe_cooldown_s: float = 5.0

    @property
    def ws_url(self) -> str:
        return f"{self.ws_base}/{self.device_id}"

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def last_frame(self) -> ThermalFrame | None:
        return self._last_frame

    async def start(self) -> None:
        if self._task and not self._task.done():
            return
        self._stop_event.clear()
        self._running = True
        self._task = asyncio.create_task(self._run_loop(), name=f"thermal-ws-{self.device_id}")

    async def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None
        self._connected = False

    async def switch_device(self, device_id: str, ws_base: str | None = None) -> None:
        clean_id = device_id.strip()
        if not clean_id:
            raise ValueError("device_id cannot be empty")
        await self.stop()
        self.device_id = clean_id
        if ws_base:
            self.ws_base = ws_base.rstrip("/")
        self._reset_metrics()
        await self.start()

    def _reset_metrics(self) -> None:
        self._rx_times.clear()
        self._sensor_samples.clear()
        self._pace_samples.clear()
        self._telemetry_history.clear()
        self._frames_received = 0
        self._live_frames_received = 0
        self._crc_errors = 0
        self._last_frame = None
        self._last_rx_mono = 0.0
        self._last_new_frame_mono = 0.0
        self._last_frame_sig = None
        self._connected_at_mono = 0.0
        self._last_error = ""
        self._reconnect_count = 0
        self._min_clock_delta = None
        self._last_sensor_s = None
        self._queue_lag_s = 0.0
        self._verified_pace = 1.0
        self._upstream_pace = 1.0
        self._upstream_throttled = False
        self._verified_live_streak = 0
        self._last_catchup_mono = 0.0
        self._catchup_count = 0
        self._probe_cooldown_s = self._catchup_cooldown_s

    def configure_latency_policy(self, *, auto_catchup: bool | None = None, max_lag_s: float | None = None) -> None:
        if auto_catchup is not None:
            self.auto_catchup = bool(auto_catchup)
        if max_lag_s is not None:
            self.max_lag_s = max(0.5, min(30.0, float(max_lag_s)))

    @staticmethod
    async def _fast_close_ws(ws: aiohttp.ClientWebSocketResponse | None) -> None:
        """Close a potentially congested WS immediately (~0.2ms) instead of waiting 10s for close handshake."""
        if ws is None:
            return
        resp = getattr(ws, "_response", None)
        conn = getattr(resp, "connection", None) if resp is not None else None
        transport = getattr(conn, "transport", None) if conn is not None else None
        if transport is not None:
            try:
                transport.close()
            except Exception:
                pass
        if not ws.closed:
            try:
                await asyncio.wait_for(ws.close(), timeout=0.1)
            except Exception:
                pass

    async def _cancel_handover(self) -> None:
        task = self._handover_task
        self._handover_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        if self._ready_handover is not None:
            ws_r, _ = self._ready_handover
            self._ready_handover = None
            await self._fast_close_ws(ws_r)

    def _start_make_before_break_handover(self) -> bool:
        """Open a fresh upstream WS in background; swap only after handshake + first fresh frame succeed."""
        if self._handover_task is not None and not self._handover_task.done():
            return False
        session = self._active_session
        old_ws = self._active_ws
        if session is None or session.closed or old_ws is None or old_ws.closed:
            return False
        self._last_catchup_mono = time.monotonic()
        self._handover_task = asyncio.create_task(self._prepare_handover(session, old_ws))
        return True

    async def _prepare_handover(
        self,
        session: aiohttp.ClientSession,
        old_ws: aiohttp.ClientWebSocketResponse,
    ) -> None:
        new_ws: aiohttp.ClientWebSocketResponse | None = None
        try:
            new_ws = await asyncio.wait_for(
                session.ws_connect(self.ws_url, heartbeat=8, compress=15),
                timeout=4.0,
            )
            # Drain initial cache burst until we observe a strictly newer frame than old_ws (or burst finishes)
            freshest: ThermalFrame | None = None
            first_deadline = time.monotonic() + 1.5
            burst_end: float | None = None
            while time.monotonic() < first_deadline:
                wait_s = 0.05 if burst_end is not None else max(0.05, first_deadline - time.monotonic())
                try:
                    msg = await asyncio.wait_for(new_ws.receive(), timeout=wait_s)
                except asyncio.TimeoutError:
                    if freshest is not None:
                        cur_ts = self._last_frame.header.timestamp_ms if self._last_frame is not None else -1
                        if freshest.header.timestamp_ms > cur_ts or (cur_ts - freshest.header.timestamp_ms) > 10_000:
                            break
                        if burst_end is not None and time.monotonic() >= burst_end:
                            break
                    continue
                if msg.type == aiohttp.WSMsgType.BINARY and len(msg.data) == SPI_FRAME_BYTES:
                    cand = parse_spi_frame(
                        msg.data,
                        verify_crc=True,
                        received_at=time.time(),
                        source_name=self.device_id,
                    )
                    if freshest is None or cand.header.timestamp_ms >= freshest.header.timestamp_ms or (freshest.header.timestamp_ms - cand.header.timestamp_ms) > 10_000:
                        freshest = cand
                    if burst_end is None:
                        burst_end = time.monotonic() + 0.30
                    cur_ts = self._last_frame.header.timestamp_ms if self._last_frame is not None else -1
                    is_strictly_newer = freshest.header.timestamp_ms > cur_ts or (cur_ts - freshest.header.timestamp_ms) > 10_000
                    if is_strictly_newer and time.monotonic() >= (burst_end - 0.18):
                        break
                    if time.monotonic() >= burst_end:
                        break
                elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.ERROR):
                    await self._fast_close_ws(new_ws)
                    return

            if self._stop_event.is_set() or self._active_ws is not old_ws or freshest is None:
                await self._fast_close_ws(new_ws)
                return

            # Never swap backward or onto the exact same cached frame (except genuine sensor reboot wrap).
            # If the fresh cloud socket is within 350ms of our current frame, we are ALREADY at the live
            # head (clock drift came from upstream cloud/device pacing, not local FIFO backlog) -> calibrate pace!
            if self._last_frame is not None:
                cur_ts = self._last_frame.header.timestamp_ms
                fresh_ts = freshest.header.timestamp_ms
                rebooted = (cur_ts - fresh_ts) > 10_000
                if not rebooted and (fresh_ts - cur_ts) <= 350:
                    self.apply_verified_live_calibration(time.monotonic(), cur_ts, fresh_ts)
                    await self._fast_close_ws(new_ws)
                    return

            # Handover ready! Swap seamlessly with 0ms TLS freeze on the live screen.
            self._verified_live_streak = 0
            self._probe_cooldown_s = self._catchup_cooldown_s
            if self._last_frame is not None and (freshest.header.timestamp_ms - self._last_frame.header.timestamp_ms) > 800:
                self._verified_pace = 1.0
                self._upstream_throttled = False
            self._ready_handover = (new_ws, freshest)
            self._fast_reconnect = True
            self._catchup_count += 1
            await self._fast_close_ws(old_ws)
        except asyncio.CancelledError:
            await self._fast_close_ws(new_ws)
            raise
        except Exception:
            # Handover failed transiently (e.g. SSLEOFError) -> keep old_ws streaming untouched!
            await self._fast_close_ws(new_ws)

    def apply_verified_live_calibration(self, now_mono: float, cur_ts_ms: int, fresh_ts_ms: int) -> None:
        """Calibrate upstream pace baseline when a fresh probe confirms our socket is already at live head."""
        self._verified_live_streak += 1
        obs_pace = self._compute_upstream_pace()
        if obs_pace is not None:
            self._upstream_pace = obs_pace
        if obs_pace is not None and obs_pace < 0.92:
            self._verified_pace = max(0.25, min(1.0, obs_pace))
            self._upstream_throttled = True
        else:
            self._verified_pace = 1.0
            self._upstream_throttled = False

        # Cap redundant probe backoff at 30s so genuine lag is never masked for a full minute
        backoff_steps = (20.0, 25.0, 30.0)
        self._probe_cooldown_s = backoff_steps[min(self._verified_live_streak - 1, len(backoff_steps) - 1)]

        cur_s = cur_ts_ms / 1000.0
        self._min_clock_delta = now_mono * self._verified_pace - cur_s
        self._queue_lag_s = max(0.0, (fresh_ts_ms - cur_ts_ms) / 1000.0)
        self._last_catchup_mono = now_mono

    async def force_catchup(self) -> bool:
        """Start a seamless make-before-break handover to flush any cloud/TCP FIFO backlog."""
        self._verified_live_streak = 0
        self._probe_cooldown_s = self._catchup_cooldown_s
        return self._start_make_before_break_handover()

    def _compute_upstream_pace(self) -> float | None:
        """Return rolling sensor_s / wall_s delivery ratio across post-burst frames, or None if insufficient."""
        if len(self._pace_samples) < 4:
            return None
        w0, s0 = self._pace_samples[0]
        w1, s1 = self._pace_samples[-1]
        dw = w1 - w0
        ds = s1 - s0
        if dw < 1.0 or ds <= 0.0 or ds > dw * 2.0:
            return None
        return max(0.10, min(1.20, ds / dw))

    def _compute_jitter_p90_ms(self, now_mono: float | None = None) -> float:
        """Return 90th-percentile inter-frame arrival interval (ms) over the recent 6s window."""
        now = time.monotonic() if now_mono is None else now_mono
        recent = [t for t in self._rx_times if now - t <= 6.0]
        if len(recent) < 3:
            return 0.0
        dts = sorted(recent[i] - recent[i - 1] for i in range(1, len(recent)))
        idx = min(len(dts) - 1, int(len(dts) * 0.90))
        return dts[idx] * 1000.0

    def _compute_rates(self, now_mono: float | None = None) -> tuple[float, float]:
        now = time.monotonic() if now_mono is None else now_mono
        # Drop arrivals older than a 3.5s sliding window so stalled streams drop to 0.0 FPS.
        window_s = 3.5
        recent = [t for t in self._rx_times if now - t <= window_s]
        rx_fps = 0.0
        if len(recent) >= 2:
            span = recent[-1] - recent[0]
            # Guard against connect-time cache bursts (e.g. 4 frames delivered in 40ms)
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

    def _stream_state(self, now_mono: float | None = None) -> tuple[str, float]:
        now = time.monotonic() if now_mono is None else now_mono
        if not self._connected:
            return "disconnected", 0.0
        if self._last_frame is None:
            idle = max(0.0, now - self._connected_at_mono) if self._connected_at_mono else 0.0
            return "waiting", idle
        idle = max(0.0, now - self._last_new_frame_mono) if self._last_new_frame_mono else 0.0
        # If no fresh frame has arrived in > 3.0s, or we only ever got the initial connect burst
        # and > 1.5s has elapsed without a real live frame, flag as stale cloud cache.
        if idle > 3.0 or (self._live_frames_received == 0 and idle > 1.5):
            return "stale_cache", idle
        if self._live_frames_received == 0:
            return "waiting", idle
        return "live", idle

    def record_frame_arrival(self, frame: ThermalFrame, now_mono: float) -> bool:
        """Record a parsed frame and return True if it is a new, monotonically advancing frame."""
        sig = (frame.header.frame_counter, frame.header.timestamp_ms)
        is_duplicate = self._last_frame_sig == sig
        is_regressive = False
        if not is_duplicate and self._last_frame is not None:
            prev_ts = self._last_frame.header.timestamp_ms
            cur_ts = frame.header.timestamp_ms
            # Ignore out-of-order/older cloud cache frames (<10s behind); still allow real reboot wraps (>10s drop)
            if 0 <= (prev_ts - cur_ts) < 10_000 and frame.header.frame_counter <= self._last_frame.header.frame_counter:
                is_regressive = True

        is_connect_burst = (
            self._connected_at_mono > 0
            and (now_mono - self._connected_at_mono) < 0.28
        )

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
        sensor_s = frame.header.timestamp_ms / 1000.0
        if not is_connect_burst:
            self._live_frames_received += 1
            self._rx_times.append(now_mono)
            if self._pace_samples and sensor_s < self._pace_samples[-1][1] - 0.5:
                self._pace_samples.clear()
            self._pace_samples.append((now_mono, sensor_s))
            obs_pace = self._compute_upstream_pace()
            if obs_pace is not None:
                self._upstream_pace = obs_pace
                if self._upstream_throttled:
                    if obs_pace >= 0.93:
                        # Upstream cloud pacing recovered to real-time -> restore 1.0x tracking
                        self._verified_pace = 1.0
                        self._upstream_throttled = False
                        self._verified_live_streak = 0
                        self._probe_cooldown_s = self._catchup_cooldown_s
                        self._min_clock_delta = now_mono - sensor_s
                    elif obs_pace > self._verified_pace + 0.06:
                        # Cloud sped up partially -> tighten verified pace while preserving existing lag estimate
                        prev_lag = self._queue_lag_s
                        self._verified_pace = min(1.0, obs_pace)
                        self._min_clock_delta = (now_mono * self._verified_pace - sensor_s) - prev_lag * self._verified_pace

        # Update real-time queue lag estimate compensated for verified upstream pace
        pace = max(0.25, self._verified_pace)
        effective_delta = now_mono * pace - sensor_s
        if (
            self._min_clock_delta is None
            or self._last_sensor_s is None
            or sensor_s < self._last_sensor_s - 0.5
            or abs(effective_delta - self._min_clock_delta) > 60.0
        ):
            self._min_clock_delta = effective_delta
        elif effective_delta < self._min_clock_delta:
            self._min_clock_delta = effective_delta
        self._last_sensor_s = sensor_s
        self._queue_lag_s = max(0.0, (effective_delta - self._min_clock_delta) / pace)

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

    def should_trigger_auto_catchup(self, now_mono: float) -> bool:
        """Return True if FIFO queue lag exceeds max_lag_s and auto-catchup is permitted."""
        if not self.auto_catchup or self._live_frames_received < 3:
            return False
        if self._should_defer_catchup is not None and self._should_defer_catchup():
            return False
        if (now_mono - self._connected_at_mono) < self._catchup_cooldown_s:
            return False
        if (now_mono - self._last_catchup_mono) < self._probe_cooldown_s:
            return False
        return self._queue_lag_s >= self.max_lag_s

    def status(self) -> dict:
        now = time.monotonic()
        rx_fps, sensor_fps = self._compute_rates(now)
        stream_state, idle_s = self._stream_state(now)
        jitter_p90_ms = self._compute_jitter_p90_ms(now) if stream_state == "live" else 0.0
        last_meta = self._last_frame.to_meta_dict() if self._last_frame else None
        return {
            "source": "huawei_ws",
            "running": self._running,
            "connected": self._connected,
            "stream_state": stream_state,
            "idle_seconds": round(idle_s, 1),
            "cached_burst_only": self._connected and self._frames_received > 0 and self._live_frames_received == 0,
            "device_id": self.device_id,
            "ws_url": self.ws_url,
            "frames_received": self._frames_received,
            "live_frames_received": self._live_frames_received,
            "crc_errors": self._crc_errors,
            "reconnect_count": self._reconnect_count,
            "rx_fps": round(rx_fps, 2),
            "sensor_fps": round(sensor_fps, 2),
            "upstream_pace": round(self._upstream_pace, 3) if stream_state == "live" else 0.0,
            "verified_pace": round(self._verified_pace, 3),
            "upstream_throttled": self._upstream_throttled and stream_state == "live",
            "jitter_p90_ms": round(jitter_p90_ms, 1),
            "queue_lag_s": round(self._queue_lag_s, 2) if stream_state == "live" else 0.0,
            "auto_catchup": self.auto_catchup,
            "max_lag_s": round(self.max_lag_s, 2),
            "catchup_count": self._catchup_count,
            "probe_cooldown_s": round(self._probe_cooldown_s, 1),
            "ws_compress": self._ws_compress,
            "last_error": self._last_error,
            "last_frame": last_meta,
        }

    def telemetry_history(self) -> list[dict]:
        return list(self._telemetry_history)

    async def _run_loop(self) -> None:
        backoff = 1.0
        # Use WS ping/pong heartbeat instead of sock_read timeout so idle devices
        # do not disconnect every 15s and trigger repeated cloud cache bursts.
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=8, sock_read=None)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            self._active_session = session
            try:
                while not self._stop_event.is_set():
                    self._fast_reconnect = False
                    ws: aiohttp.ClientWebSocketResponse | None = None
                    prefetched_frame: ThermalFrame | None = None
                    try:
                        if self._ready_handover is not None:
                            ws, prefetched_frame = self._ready_handover
                            self._ready_handover = None
                        else:
                            ws = await session.ws_connect(self.ws_url, heartbeat=8, compress=15)
                            self._pace_samples.clear()
                            self._verified_pace = 1.0
                            self._upstream_pace = 1.0
                            self._upstream_throttled = False
                            self._verified_live_streak = 0
                            self._probe_cooldown_s = self._catchup_cooldown_s
                        self._active_ws = ws
                        self._ws_compress = int(getattr(ws, "compress", 0) or 0)
                        self._connected = True
                        self._connected_at_mono = time.monotonic()
                        # Reset queue baseline & pace window on fresh/swapped WS so catchup starts clean
                        self._pace_samples.clear()
                        self._min_clock_delta = None
                        self._queue_lag_s = 0.0
                        self._last_error = ""
                        backoff = 1.0

                        if prefetched_frame is not None:
                            now_mono = time.monotonic()
                            is_new = self.record_frame_arrival(prefetched_frame, now_mono)
                            if is_new and self._on_frame is not None:
                                await self._on_frame(prefetched_frame)

                        while not self._stop_event.is_set():
                            stall_trigger_s = 2.2 if self._upstream_throttled else 1.5
                            try:
                                msg = await asyncio.wait_for(ws.receive(), timeout=stall_trigger_s)
                            except asyncio.TimeoutError:
                                now_mono = time.monotonic()
                                idle_now = now_mono - self._last_new_frame_mono if self._last_new_frame_mono else 0.0
                                if (
                                    self.auto_catchup
                                    and self._live_frames_received >= 3
                                    and (self._should_defer_catchup is None or not self._should_defer_catchup())
                                    and idle_now >= stall_trigger_s
                                    and (now_mono - self._last_catchup_mono) >= self._probe_cooldown_s
                                ):
                                    self._start_make_before_break_handover()
                                continue

                            if msg.type == aiohttp.WSMsgType.BINARY:
                                if len(msg.data) != SPI_FRAME_BYTES:
                                    continue
                                now_mono = time.monotonic()
                                frame = parse_spi_frame(
                                    msg.data,
                                    verify_crc=True,
                                    received_at=time.time(),
                                    source_name=self.device_id,
                                )
                                is_new = self.record_frame_arrival(frame, now_mono)
                                if is_new and self._on_frame is not None:
                                    await self._on_frame(frame)
                                if self.should_trigger_auto_catchup(now_mono):
                                    self._start_make_before_break_handover()
                            elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                if not self._fast_reconnect:
                                    self._last_error = f"WebSocket {msg.type.name}: {ws.exception() or ws.close_code}"
                                break
                    except asyncio.CancelledError:
                        await self._cancel_handover()
                        await self._fast_close_ws(ws)
                        raise
                    except Exception as exc:
                        if not self._fast_reconnect:
                            self._last_error = f"{type(exc).__name__}: {exc}"
                    finally:
                        await self._fast_close_ws(ws)
                        self._active_ws = None
                        if not self._fast_reconnect:
                            self._connected = False

                    if self._stop_event.is_set():
                        break
                    if self._fast_reconnect or self._ready_handover is not None:
                        continue
                    self._reconnect_count += 1
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                    except asyncio.TimeoutError:
                        backoff = min(backoff * 1.5, 10.0)
            finally:
                await self._cancel_handover()
                self._active_session = None


async def probe_device_stream(
    device_id: str,
    *,
    ws_base: str = DEFAULT_WS_BASE,
    sample_s: float = 2.4,
    connect_timeout_s: float = 5.0,
) -> dict:
    """Lightweight one-shot sequential probe to inspect any device's online status, FPS, pace & health."""
    clean_id = device_id.strip()
    url = f"{ws_base.rstrip('/')}/{clean_id}"
    frames: list[tuple[float, ThermalFrame]] = []
    t0 = time.monotonic()
    connect_ms = 0.0
    compress = 0
    error = ""
    try:
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=connect_timeout_s, sock_read=None)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.ws_connect(url, heartbeat=15, compress=15) as ws:
                tc = time.monotonic()
                connect_ms = (tc - t0) * 1000.0
                compress = int(getattr(ws, "compress", 0) or 0)
                deadline = tc + max(1.2, sample_s)
                while time.monotonic() < deadline:
                    rem = max(0.1, deadline - time.monotonic())
                    try:
                        msg = await asyncio.wait_for(ws.receive(), timeout=min(1.5, rem))
                    except asyncio.TimeoutError:
                        break
                    if msg.type == aiohttp.WSMsgType.BINARY and len(msg.data) == SPI_FRAME_BYTES:
                        frames.append((time.monotonic() - tc, parse_spi_frame(msg.data, verify_crc=True, source_name=clean_id)))
                    elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        break
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    post = [item for item in frames if item[0] >= 0.28]
    last_f = frames[-1][1] if frames else None
    if len(post) >= 2:
        dw = post[-1][0] - post[0][0]
        ds = (post[-1][1].header.timestamp_ms - post[0][1].header.timestamp_ms) / 1000.0
        dfc = post[-1][1].header.frame_counter - post[0][1].header.frame_counter
        dts = sorted(post[i][0] - post[i - 1][0] for i in range(1, len(post)))
        rx_fps = (len(post) - 1) / dw if dw > 0 else 0.0
        sen_fps = dfc / ds if ds > 0 and dfc >= 0 else 0.0
        pace = max(0.0, min(1.2, ds / dw)) if dw > 0 and ds > 0 else 0.0
        p90_ms = dts[min(len(dts) - 1, int(len(dts) * 0.90))] * 1000.0 if dts else 0.0
        online = True
        state = "live"
    else:
        rx_fps = 0.0
        sen_fps = 0.0
        pace = 0.0
        p90_ms = 0.0
        online = False
        state = "error" if error else ("stale_cache" if frames else "offline")

    return {
        "device_id": clean_id,
        "online": online,
        "stream_state": state,
        "connect_ms": round(connect_ms, 1),
        "ws_compress": compress,
        "frames_sampled": len(frames),
        "live_frames": len(post),
        "rx_fps": round(rx_fps, 2),
        "sensor_fps": round(sen_fps, 2),
        "upstream_pace": round(pace, 3),
        "upstream_throttled": online and pace > 0 and pace < 0.92,
        "jitter_p90_ms": round(p90_ms, 1),
        "crc_ok": all(f.crc_ok for _, f in frames) if frames else None,
        "vdd_v": round(last_f.header.vdd_v, 4) if last_f else None,
        "die_temp_c": round(last_f.header.die_temp_c, 2) if last_f else None,
        "frame_counter": last_f.header.frame_counter if last_f else None,
        "timestamp_ms": last_f.header.timestamp_ms if last_f else None,
        "error": error,
    }
