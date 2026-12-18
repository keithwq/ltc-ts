"""Local aiohttp web server bridging ASH012xx live WebSocket frames, recorder,
offline replay, and real-time thermal business analytics (tracking, bed/fall, LTC 三假 anti-fraud)."""

from __future__ import annotations

import asyncio
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import re
import socket
import struct
import time
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
import numpy as np

from .analytics import (
    ENGINE_VERSION,
    SCENARIO_META,
    AnalyticsConfigStore,
    InstallationSelfCheckManager,
    LiveBedCalibrationSession,
    PersonMatteResult,
    ThermalAnalyticsPipeline,
    analyze_dataset_business,
    auto_detect_bed_from_dataset,
    encode_person_only_image,
    evaluate_dataset_compliance,
    evaluate_deterministic_compliance,
    list_profiles_public,
    materialize_scenario_dataset,
    render_compliance_report_html,
)
from .oss_client import AliyunOSSClient, AliyunOSSConfig
from .oss_stream import AliyunOSSLiveStreamClient, shift_hhmmss
from .protocol import ThermalFrame, analyze_frame_sequence
from .radar_client import RadarVitalsPoller
from .recorder import DatasetCatalog, FrameRecorder, format_hhmmss, normalize_hhmmss_input
from .stream_client import DEFAULT_WS_BASE, ThermalStreamClient, probe_device_stream

WEB_DIR = Path(__file__).resolve().parent / "web"
_DEVICE_ID_RE = re.compile(r"(?:^|[^A-Za-z0-9])(ASH[0-9A-Za-z]{3,})(?:$|[^A-Za-z0-9])")


class DeviceRegistry:
    """Persists selectable device IDs in data/devices.json and discovers IDs from datasets."""

    def __init__(self, data_root: Path, defaults: list[str] | None = None) -> None:
        self.path = Path(data_root) / "devices.json"
        self._devices: list[str] = []
        self._load(defaults or ["ASH01201", "ASH01202", "ASH01203"])

    def _load(self, defaults: list[str]) -> None:
        loaded: list[str] = []
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    loaded = [str(x).strip() for x in data if str(x).strip()]
            except Exception:
                loaded = []
        for dev in loaded + list(defaults):
            if dev and dev not in self._devices:
                self._devices.append(dev)
        self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._devices, ensure_ascii=False, indent=2), encoding="utf-8")

    def list(self) -> list[str]:
        return list(self._devices)

    def add(self, device_id: str) -> list[str]:
        clean = device_id.strip()
        if clean and clean not in self._devices:
            self._devices.append(clean)
            self._save()
        return self.list()

    def sync_from_datasets(self, datasets: list[dict[str, Any]]) -> list[str]:
        changed = False
        for ds in datasets:
            m = _DEVICE_ID_RE.search(str(ds.get("name", "")))
            if m:
                dev = m.group(1)
                if dev not in self._devices:
                    self._devices.append(dev)
                    changed = True
        if changed:
            self._save()
        return self.list()


def pack_viewer_frame(
    frame: ThermalFrame,
    extra_meta: dict[str, Any] | None = None,
    person_alpha: np.ndarray | None = None,
) -> bytes:
    """Pack frame metadata JSON + little-endian uint16 pixel payload (+ optional uint8 person alpha matte).

    Wire format:
        [4 bytes uint32 LE: meta_json_length]
        [meta_json_length bytes: UTF-8 JSON]
        [38,400 bytes: 160x120 uint16 LE pixels in 0.1 K]
        [optional 19,200 bytes: 160x120 uint8 person-only soft alpha matte (0..255) when meta.has_person_alpha=true]
    """
    meta = frame.to_meta_dict()
    if extra_meta:
        meta.update(extra_meta)
    alpha_bytes = b""
    if person_alpha is not None:
        meta["has_person_alpha"] = True
        alpha_bytes = np.ascontiguousarray(person_alpha, dtype=np.uint8).tobytes()
    meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    pix_le = np.ascontiguousarray(frame.pixels_dk, dtype="<u2").tobytes()
    return struct.pack("<I", len(meta_bytes)) + meta_bytes + pix_le + alpha_bytes


class _ViewerSlot:
    """Per-browser latest-frame mailbox with TCP anti-bufferbloat so slow links never queue tens of seconds."""

    def __init__(self, ws: web.WebSocketResponse) -> None:
        self.ws = ws
        self._latest: bytes | None = None
        self._event = asyncio.Event()
        self._closed = False
        self._tune_socket()
        self._task = asyncio.create_task(self._sender_loop())

    def _get_transport(self):
        writer = getattr(self.ws, "_writer", None)
        return getattr(writer, "transport", None) if writer is not None else None

    def _tune_socket(self) -> None:
        """Disable Nagle and cap kernel SO_SNDBUF (~64 KB) so Linux tcp_wmem cannot queue 15-30s of old frames."""
        transport = self._get_transport()
        if transport is None:
            return
        try:
            transport.set_write_buffer_limits(high=65536, low=16384)
        except Exception:
            pass
        try:
            sock = transport.get_extra_info("socket")
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
        except Exception:
            pass

    def offer(self, packet: bytes) -> None:
        if self._closed or self.ws.closed:
            return
        self._latest = packet
        self._event.set()

    async def _sender_loop(self) -> None:
        try:
            while not self._closed and not self.ws.closed:
                await self._event.wait()
                self._event.clear()
                pkt = self._latest
                self._latest = None
                if pkt is None or self._closed or self.ws.closed:
                    continue
                if getattr(self.ws, "_closing", False):
                    self._closed = True
                    break
                # If the OS/asyncio write buffer is still backed up, pause briefly and grab any fresher frame
                transport = self._get_transport()
                if transport is not None and transport.get_write_buffer_size() > 32768:
                    await asyncio.sleep(0.03)
                    if self._latest is not None:
                        pkt = self._latest
                        self._latest = None
                await asyncio.wait_for(self.ws.send_bytes(pkt), timeout=4.0)
        except asyncio.CancelledError:
            pass
        except (ConnectionResetError, aiohttp.ClientConnectionResetError, BrokenPipeError, asyncio.TimeoutError, Exception):
            self._closed = True
            # Close the underlying WS so the browser receives `onclose` and reconnects
            # instead of holding a silent zombie socket stuck on an old frame.
            if not self.ws.closed:
                try:
                    await asyncio.wait_for(self.ws.close(), timeout=1.0)
                except Exception:
                    pass

    def close(self) -> None:
        self._closed = True
        self._event.set()
        if not self._task.done():
            self._task.cancel()


def compact_live_analytics(
    res: dict[str, Any] | None,
    *,
    include_events: bool = False,
    include_config: bool = False,
    include_ltc: bool = True,
) -> dict[str, Any] | None:
    """Return a slimmed wire copy of analytics for live WS frames (~6.5 KB -> ~0.8-1.4 KB).

    Keeps every field used by the browser canvas overlays & live HUD, omits static config /
    unchanged recent_events / verbose debug track kinematics, and rounds/caps track trails
    to the last 16 integer points. Full un-slimmed analytics remain available via /api/status.
    """
    if not res:
        return res
    slim_tracks = []
    for tr in res.get("tracks") or []:
        raw_trail = tr.get("trail") or []
        if len(raw_trail) > 16:
            raw_trail = raw_trail[-16:]
        slim_trail = [[int(round(pt[0])), int(round(pt[1]))] for pt in raw_trail]
        head = tr.get("head")
        slim_tracks.append(
            {
                "id": tr["id"],
                "bbox": [round(float(v), 1) for v in tr["bbox"]],
                "head": [int(round(head[0])), int(round(head[1]))] if head else None,
                "speed_px_s": round(float(tr.get("speed_px_s", 0.0)), 1),
                "max_temp_c": round(float(tr.get("max_temp_c", 0.0)), 1),
                "bed_overlap": round(float(tr.get("bed_overlap", 0.0)), 2),
                "occluded": bool(tr.get("occluded", False)),
                "posture": tr.get("posture"),
                "role": tr.get("role"),
                "fall_state": tr.get("fall_state"),
                "fall_confidence": round(float(tr.get("fall_confidence", 0.0)), 2),
                "trail": slim_trail,
            }
        )

    out: dict[str, Any] = {
        "enabled": res.get("enabled", True),
        "proc_ms": res.get("proc_ms", 0.0),
        "ambient_c": res.get("ambient_c"),
        "person_count": res.get("person_count", len(slim_tracks)),
        "tracks": slim_tracks,
        "bed": res.get("bed"),
        "fall": res.get("fall"),
        "fusion": res.get("fusion"),
        "alerts": res.get("alerts") or [],
    }
    if "engine_backend" in res:
        out["engine_backend"] = res["engine_backend"]
    if "device_profile" in res:
        out["device_profile"] = res["device_profile"]
    if res.get("scene_separation") is not None:
        out["scene_separation"] = res["scene_separation"]
    if include_ltc and "ltc" in res:
        out["ltc"] = res["ltc"]
    if res.get("matte") is not None:
        out["matte"] = res["matte"]
    if include_events and "recent_events" in res:
        out["recent_events"] = res["recent_events"]
    if include_config and "config" in res:
        out["config"] = res["config"]
    return out


class ThermalDashboardApp:
    """Manages live stream client, recorder, offline dataset catalog, analytics pipelines, and browser viewers."""

    def __init__(
        self,
        *,
        data_root: Path,
        default_device_id: str = "ASH01202",
        default_source: str = "aliyun_oss",
        ws_base: str = DEFAULT_WS_BASE,
        auto_connect: bool = True,
    ) -> None:
        self.data_root = Path(data_root)
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.auto_connect = auto_connect
        self._ws_base = ws_base
        self.stream_source: str = "huawei_ws" if default_source == "huawei_ws" else "aliyun_oss"

        self.recorder = FrameRecorder(self.data_root / "recordings")
        self.catalog = DatasetCatalog(self.data_root)
        datasets = self.catalog.scan()
        self.devices = DeviceRegistry(self.data_root, defaults=[default_device_id, "ASH01201", "ASH01202", "ASH01203"])
        self.devices.sync_from_datasets(datasets)

        # Aliyun OSS client (reads gitignored .env.local / OS env, never exposes secret in APIs)
        self.oss = AliyunOSSClient(AliyunOSSConfig.from_local_env())
        self._oss_sync_lock = asyncio.Lock()
        self._oss_last_sync: dict[str, Any] | None = None
        self._oss_periods_cache: dict[str, tuple[float, dict[str, Any]]] = {}

        # Millimeter-wave radar vitals poller (reuses AI Health Guardian telemetry pipeline, PII-free)
        self.radar = RadarVitalsPoller(device_id=default_device_id)
        self.install_check = InstallationSelfCheckManager(default_device_id)
        self.bed_calibrator = LiveBedCalibrationSession(default_device_id)
        self._recent_live_bed_samples: deque[dict[str, Any]] = deque(maxlen=40)

        # Per-scope persistent analytics configurations & stateful pipelines
        self.analytics_configs = AnalyticsConfigStore(self.data_root)
        self.live_analytics = ThermalAnalyticsPipeline(self.analytics_configs.get(self._live_scope(default_device_id)))
        self._last_live_analytics: dict[str, Any] | None = None
        self._last_live_matte: PersonMatteResult | None = None
        self._live_matte_seq: int = 0
        self._matte_waiters: set[asyncio.Event] = set()
        self._shutting_down: bool = False
        # Replay stateful pipelines keyed by dataset_id -> (last_frame_index, pipeline)
        self._replay_pipelines: dict[str, tuple[int, ThermalAnalyticsPipeline]] = {}

        self.stream: AliyunOSSLiveStreamClient | ThermalStreamClient = self._make_stream_client(
            source=self.stream_source,
            device_id=default_device_id,
            auto_catchup=True,
            max_lag_s=1.8,
        )
        # Single-worker executor keeps stateful analytics strictly ordered without blocking asyncio WS RX
        self._analytics_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analytics")
        self._live_dispatch_queue: asyncio.Queue[tuple[ThermalFrame, ThermalAnalyticsPipeline, dict[str, Any], dict[str, Any], str]] = asyncio.Queue(maxsize=2)
        self._live_dispatch_task: asyncio.Task | None = None
        self._viewers: dict[web.WebSocketResponse, _ViewerSlot] = {}
        self._public_viewers: dict[web.WebSocketResponse, _ViewerSlot] = {}
        # Changing devices in the private debugger must not publish a different room.
        self._public_target = (self.stream_source, default_device_id, ws_base.rstrip('/'))
        self._last_sent_event_sig: tuple[int, int] = (0, 0)
        self._last_sent_ltc_mono: float = 0.0
        self._last_sent_ltc_verdicts: tuple[str, str, str] = ("", "", "")

    def _make_stream_client(
        self,
        *,
        source: str,
        device_id: str,
        auto_catchup: bool = True,
        max_lag_s: float = 1.8,
    ) -> AliyunOSSLiveStreamClient | ThermalStreamClient:
        if source == "huawei_ws":
            return ThermalStreamClient(
                device_id=device_id,
                ws_base=self._ws_base,
                on_frame=self._handle_live_frame,
                auto_catchup=auto_catchup,
                max_lag_s=max_lag_s,
                should_defer_catchup=lambda: self.recorder.status()["active"],
            )
        return AliyunOSSLiveStreamClient(
            device_id=device_id,
            oss_client=self.oss,
            on_frame=self._handle_live_frame,
            auto_catchup=auto_catchup,
            max_lag_s=max_lag_s,
            should_defer_catchup=lambda: self.recorder.status()["active"],
        )

    @staticmethod
    def _live_scope(device_id: str) -> str:
        return f"device:{device_id}"

    def _build_live_meta(self, analytics_result: dict[str, Any] | None) -> dict[str, Any]:
        st = self.stream.status()
        return {
            "mode": "live",
            "device_id": self.stream.device_id,
            "scope": self._live_scope(self.stream.device_id),
            "stream": {
                "source": st.get("source", self.stream_source),
                "connected": st["connected"],
                "stream_state": st["stream_state"],
                "idle_seconds": st["idle_seconds"],
                "cached_burst_only": st["cached_burst_only"],
                "rx_fps": st["rx_fps"],
                "sensor_fps": st["sensor_fps"],
                "upstream_pace": st["upstream_pace"],
                "verified_pace": st["verified_pace"],
                "upstream_throttled": st["upstream_throttled"],
                "jitter_p90_ms": st["jitter_p90_ms"],
                "queue_lag_s": st["queue_lag_s"],
                "auto_catchup": st["auto_catchup"],
                "max_lag_s": st["max_lag_s"],
                "catchup_count": st["catchup_count"],
                "probe_cooldown_s": st["probe_cooldown_s"],
                "ws_compress": st["ws_compress"],
                "oss_bucket": st.get("oss_bucket", ""),
                "oss_last_key": st.get("oss_last_key", ""),
                "oss_last_modified": st.get("oss_last_modified", ""),
                "oss_age_s": st.get("oss_age_s"),
                "oss_clock_offset_s": st.get("oss_clock_offset_s"),
                "key_to_oss_s": st.get("key_to_oss_s"),
                "upstream_lag_drift_s": st.get("upstream_lag_drift_s", 0.0),
                "poll_interval_ms": st.get("poll_interval_ms", 0),
                "list_latency_ms": st.get("list_latency_ms", 0.0),
                "download_latency_ms": st.get("download_latency_ms", 0.0),
                "poll_latency_ms": st.get("poll_latency_ms", 0.0),
                "timeout_drops": st.get("timeout_drops", 0),
                "jitter_buffer_len": st.get("jitter_buffer_len", 0),
                "frames_received": st["frames_received"],
                "live_frames_received": st["live_frames_received"],
                "crc_errors": st["crc_errors"],
            },
            "recorder": self.recorder.status(),
            "radar": self.radar.latest_snapshot(),
            "analytics": analytics_result,
        }

    async def _handle_live_frame(self, frame: ThermalFrame) -> None:
        loop = asyncio.get_running_loop()
        # 1. Lossless recording (fire-and-forget on default executor when active — never drops a frame)
        if self.recorder.status()["active"]:
            loop.run_in_executor(None, self.recorder.write_frame, frame)

        # 2. Non-blocking handoff to ordered analytics + WS fan-out worker so the upstream pacer
        #    never stalls on 12–22 ms analytics processing jitter.
        status = self.stream.status()
        if self._public_viewers:
            self._publish_image(frame, status)
        item = (frame, self.live_analytics, status, self.recorder.status(), self.stream.device_id)
        if self._live_dispatch_task is not None and not self._live_dispatch_task.done():
            while self._live_dispatch_queue.full():
                try:
                    self._live_dispatch_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            try:
                self._live_dispatch_queue.put_nowait(item)
                return
            except asyncio.QueueFull:
                pass
        # Direct fallback when called outside app startup (e.g. unit tests)
        await self._dispatch_live_item(item)

    async def _live_dispatch_loop(self) -> None:
        while True:
            item = await self._live_dispatch_queue.get()
            try:
                await self._dispatch_live_item(item)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass

    async def _dispatch_live_item(
        self,
        item: tuple[ThermalFrame, ThermalAnalyticsPipeline, dict[str, Any], dict[str, Any], str],
    ) -> None:
        frame, pipe, st, rec_st, dev_id = item
        if pipe is not self.live_analytics:
            return
        loop = asyncio.get_running_loop()
        has_viewers = bool(self._viewers)
        scope = self._live_scope(dev_id)

        radar_snap = self.radar.latest_snapshot()
        thermal_stale = (st.get("stream_state") != "live") or bool(st.get("cached_burst_only"))

        def _process_and_pack() -> tuple[dict[str, Any], PersonMatteResult | None, bytes | None, dict[str, Any] | None]:
            res = pipe.process_frame(frame, extract_matte=True, radar=radar_snap, thermal_stale=thermal_stale)
            matte_res = pipe.last_matte
            live_sample: dict[str, Any] | None = None
            if (
                res.get("enabled", True)
                and pipe.detector.last_t_med is not None
                and pipe.detector.last_confirmed_human_mask is not None
            ):
                live_sample = {
                    "device_id": dev_id,
                    "mono": time.monotonic(),
                    "t_med": pipe.detector.last_t_med.copy(),
                    "human_mask": pipe.detector.last_confirmed_human_mask.copy(),
                    "tracks": list(res.get("tracks") or []),
                    "person_count": int(res.get("person_count") or 0),
                    "ambient_c": float(res.get("ambient_c") if res.get("ambient_c") is not None else 20.0),
                    "radar_snap": radar_snap,
                    "camera_handling_rejected": bool(pipe.detector.last_camera_handling),
                    "dt_s": float(res.get("dt_s") if res.get("dt_s") is not None else 0.1),
                    "ml_bed_prob": (
                        pipe.detector.last_bed_prob_map.copy()
                        if getattr(pipe.detector, "last_bed_prob_map", None) is not None
                        else None
                    ),
                }
            if not has_viewers:
                return res, matte_res, None, live_sample
            events = res.get("recent_events") or []
            ev_sig = (len(events), int(events[-1]["event_id"]) if events else 0)
            include_events = ev_sig != self._last_sent_event_sig
            if include_events:
                self._last_sent_event_sig = ev_sig

            ltc = res.get("ltc") or {}
            verdicts = (
                str((ltc.get("fake_disability") or {}).get("verdict", "")),
                str((ltc.get("fake_assessment") or {}).get("verdict", "")),
                str((ltc.get("fake_service") or {}).get("verdict", "")),
            )
            now_m = time.monotonic()
            include_ltc = (verdicts != self._last_sent_ltc_verdicts) or ((now_m - self._last_sent_ltc_mono) >= 0.25)
            if include_ltc:
                self._last_sent_ltc_verdicts = verdicts
                self._last_sent_ltc_mono = now_m

            slim_res = compact_live_analytics(
                res,
                include_events=include_events,
                include_config=False,
                include_ltc=include_ltc,
            )
            meta = {
                "mode": "live",
                "device_id": dev_id,
                "scope": scope,
                "stream": {
                    "source": st.get("source", self.stream_source),
                    "connected": st["connected"],
                    "stream_state": st["stream_state"],
                    "idle_seconds": st["idle_seconds"],
                    "cached_burst_only": st["cached_burst_only"],
                    "rx_fps": st["rx_fps"],
                    "sensor_fps": st["sensor_fps"],
                    "upstream_pace": st["upstream_pace"],
                    "verified_pace": st["verified_pace"],
                    "upstream_throttled": st["upstream_throttled"],
                    "jitter_p90_ms": st["jitter_p90_ms"],
                    "queue_lag_s": st["queue_lag_s"],
                    "auto_catchup": st["auto_catchup"],
                    "max_lag_s": st["max_lag_s"],
                    "catchup_count": st["catchup_count"],
                    "probe_cooldown_s": st["probe_cooldown_s"],
                    "ws_compress": st["ws_compress"],
                    "oss_bucket": st.get("oss_bucket", ""),
                    "oss_last_key": st.get("oss_last_key", ""),
                    "oss_last_modified": st.get("oss_last_modified", ""),
                    "oss_age_s": st.get("oss_age_s"),
                    "oss_clock_offset_s": st.get("oss_clock_offset_s"),
                    "key_to_oss_s": st.get("key_to_oss_s"),
                    "upstream_lag_drift_s": st.get("upstream_lag_drift_s", 0.0),
                    "poll_interval_ms": st.get("poll_interval_ms", 0),
                    "list_latency_ms": st.get("list_latency_ms", 0.0),
                    "download_latency_ms": st.get("download_latency_ms", 0.0),
                    "poll_latency_ms": st.get("poll_latency_ms", 0.0),
                    "timeout_drops": st.get("timeout_drops", 0),
                    "jitter_buffer_len": st.get("jitter_buffer_len", 0),
                    "frames_received": st["frames_received"],
                    "live_frames_received": st["live_frames_received"],
                    "crc_errors": st["crc_errors"],
                },
                "recorder": rec_st,
                "radar": radar_snap,
                "analytics": slim_res,
            }
            alpha = matte_res.alpha_u8 if matte_res is not None else None
            return res, matte_res, pack_viewer_frame(frame, meta, person_alpha=alpha), live_sample

        analytics_res, matte_res, packet, live_sample = await loop.run_in_executor(
            self._analytics_executor, _process_and_pack
        )
        if pipe is not self.live_analytics:
            return
        self._last_live_analytics = analytics_res
        self._last_live_matte = matte_res
        self._live_matte_seq += 1
        if live_sample is not None:
            self._recent_live_bed_samples.append(live_sample)
            if self.bed_calibrator.is_running():
                self.bed_calibrator.observe(
                    device_id=dev_id,
                    t_med=live_sample["t_med"],
                    human_mask=live_sample["human_mask"],
                    tracks=live_sample["tracks"],
                    person_count=live_sample["person_count"],
                    ambient_c=live_sample["ambient_c"],
                    radar_snap=live_sample["radar_snap"],
                    camera_handling_rejected=live_sample["camera_handling_rejected"],
                    dt_s=live_sample["dt_s"],
                    ml_bed_prob=live_sample.get("ml_bed_prob"),
                )
        if self.install_check.is_running():
            self._observe_install_check(
                new_frame=True,
                analytics_res=analytics_res,
                stream_status=st,
                human_mask=(live_sample["human_mask"] if live_sample else None),
                t_med=(live_sample["t_med"] if live_sample else None),
                camera_handling_rejected=(live_sample["camera_handling_rejected"] if live_sample else False),
            )
        for waiter in list(self._matte_waiters):
            waiter.set()

        # 3. Non-blocking fan-out: deposit latest packet into each viewer's 1-slot mailbox
        if packet is None or not self._viewers:
            return
        stale: list[web.WebSocketResponse] = []
        for ws, slot in list(self._viewers.items()):
            if ws.closed or slot._closed:
                stale.append(ws)
                continue
            slot.offer(packet)
        for ws in stale:
            slot = self._viewers.pop(ws, None)
            if slot is not None:
                slot.close()

    def _publish_image(self, frame: ThermalFrame, status: dict[str, Any]) -> None:
        source, device, base = self._public_target
        if (self.stream_source, self.stream.device_id) != (source, device):
            return
        if source == 'huawei_ws' and self.stream.ws_base != base:
            return
        if not frame.crc_ok or status['stream_state'] != 'live' or status['cached_burst_only']:
            return
        age = status.get('oss_age_s')
        if source == 'aliyun_oss' and (age is None or age > 10):
            return

        # Only the display scale (2 x uint16 LE, decikelvin) and 8-bit intensities
        # cross this boundary. Match the debugger's robust contrast percentiles.
        px = frame.pixels_dk
        lo, hi = np.percentile(px, [1.5, 99.2], method='nearest').astype(int)
        if hi - lo < 5:
            lo, hi = int(px.min()), int(px.max())
            hi = min(65535, max(hi, lo + 5))
        image = (px.astype(np.float32) - float(lo)) * (255 / max(1, hi - lo))
        packet = struct.pack('<HH', lo, hi) + np.clip(image, 0, 255).astype(np.uint8).tobytes()
        for slot in self._public_viewers.values():
            slot.offer(packet)

    def create_viewer_app(self) -> web.Application:
        # A separate router, never a static mount or a proxy to the private API.
        app = web.Application()
        for path, name in [('/', 'watch.html'), ('/watch.js', 'watch.js')]:
            async def asset(_request, file=WEB_DIR / name):
                return web.FileResponse(file, headers={'Cache-Control': 'no-store'})
            app.router.add_get(path, asset)
        app.router.add_get('/ws/live', self._watch_live)

        async def shutdown(_app):
            for ws, slot in list(self._public_viewers.items()):
                slot.close()
                await ws.close(code=aiohttp.WSCloseCode.GOING_AWAY)

        app.on_shutdown.append(shutdown)
        return app

    async def _watch_live(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=15, compress=True, max_msg_size=128)
        await ws.prepare(request)
        slot = self._public_viewers[ws] = _ViewerSlot(ws)
        try:
            # Wait for a new frame. Never replay the last frame on reconnect.
            async for _ in ws:
                await ws.close(code=aiohttp.WSCloseCode.POLICY_VIOLATION)
                break
        finally:
            self._public_viewers.pop(ws, None)
            slot.close()
        return ws

    def create_web_app(self) -> web.Application:
        @web.middleware
        async def _no_cache_middleware(request: web.Request, handler):
            resp = await handler(request)
            if isinstance(resp, web.StreamResponse) and not isinstance(resp, web.WebSocketResponse):
                if "Cache-Control" not in resp.headers:
                    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
                    resp.headers["Pragma"] = "no-cache"
            return resp

        app = web.Application(middlewares=[_no_cache_middleware])
        app.on_startup.append(self._on_startup)
        app.on_cleanup.append(self._on_cleanup)

        app.router.add_get("/", self._handle_index)
        app.router.add_get("/person-only", self._handle_person_only_page)
        app.router.add_static("/static", WEB_DIR, show_index=False)

        app.router.add_get("/ws/viewer", self._handle_viewer_ws)
        app.router.add_get("/api/live/frame", self._handle_live_frame_http)
        app.router.add_get("/api/live/person_only.png", self._handle_live_person_only_png)
        app.router.add_get("/api/live/person_only.mjpg", self._handle_live_person_only_mjpg)
        app.router.add_get("/api/status", self._handle_status)
        app.router.add_get("/api/telemetry", self._handle_telemetry)
        app.router.add_get("/api/devices", self._handle_devices_list)
        app.router.add_post("/api/devices", self._handle_devices_add)
        app.router.add_get("/api/devices/health", self._handle_devices_health)

        app.router.add_post("/api/stream/connect", self._handle_stream_connect)
        app.router.add_post("/api/stream/source", self._handle_stream_source)
        app.router.add_post("/api/stream/disconnect", self._handle_stream_disconnect)
        app.router.add_post("/api/stream/catchup", self._handle_stream_catchup)
        app.router.add_post("/api/stream/latency_policy", self._handle_stream_latency_policy)

        app.router.add_post("/api/recorder/start", self._handle_recorder_start)
        app.router.add_post("/api/recorder/stop", self._handle_recorder_stop)

        app.router.add_get("/api/datasets", self._handle_datasets_list)
        app.router.add_get("/api/datasets/frame", self._handle_dataset_frame)
        app.router.add_get("/api/datasets/timeline", self._handle_dataset_timeline)
        app.router.add_get("/api/datasets/analyze", self._handle_dataset_analyze)
        app.router.add_get("/api/datasets/audit", self._handle_dataset_audit)
        app.router.add_post("/api/datasets/generate_scenarios", self._handle_generate_scenarios)

        # Aliyun OSS Cloud Archive APIs (anqiaokj-thermal-data)
        app.router.add_get("/api/oss/status", self._handle_oss_status)
        app.router.add_get("/api/oss/catalog", self._handle_oss_catalog)
        app.router.add_get("/api/oss/periods", self._handle_oss_periods)
        app.router.add_get("/api/oss/list", self._handle_oss_list)
        app.router.add_get("/api/oss/frame", self._handle_oss_frame)
        app.router.add_post("/api/oss/sync", self._handle_oss_sync)

        # Millimeter-Wave Radar Vitals APIs (AI Health Guardian compatible, PII-free)
        app.router.add_get("/api/radar/latest", self._handle_radar_latest)
        app.router.add_get("/api/radar/today", self._handle_radar_today)

        # Dual-Modal Installer 30s Live Self-Check APIs
        app.router.add_get("/api/install_check/status", self._handle_install_check_status)
        app.router.add_post("/api/install_check/start", self._handle_install_check_start)
        app.router.add_post("/api/install_check/stop", self._handle_install_check_stop)

        # Business Analytics & LTC 三假 Anti-Fraud APIs
        app.router.add_get("/api/analytics/config", self._handle_analytics_config_get)
        app.router.add_post("/api/analytics/config", self._handle_analytics_config_set)
        app.router.add_post("/api/analytics/bed/auto_live/start", self._handle_bed_auto_live_start)
        app.router.add_get("/api/analytics/bed/auto_live/status", self._handle_bed_auto_live_status)
        app.router.add_post("/api/analytics/bed/auto_live/stop", self._handle_bed_auto_live_stop)
        app.router.add_post("/api/analytics/bed/auto_replay", self._handle_bed_auto_replay)
        app.router.add_post("/api/analytics/reset", self._handle_analytics_reset)
        app.router.add_get("/api/analytics/events", self._handle_analytics_events)
        app.router.add_post("/api/analytics/service/start", self._handle_service_start)
        app.router.add_post("/api/analytics/service/stop", self._handle_service_stop)
        app.router.add_post("/api/analytics/assessment/start", self._handle_assessment_start)
        app.router.add_post("/api/analytics/assessment/stop", self._handle_assessment_stop)

        # Deterministic LTC 三假 Tri-Party Compliance Evaluation & Formal Report APIs
        app.router.add_get("/api/compliance/profiles", self._handle_compliance_profiles)
        app.router.add_get("/api/compliance/evaluate", self._handle_compliance_evaluate)
        app.router.add_get("/api/compliance/report.html", self._handle_compliance_report_html)
        return app

    async def _on_startup(self, _app: web.Application) -> None:
        self._live_dispatch_task = asyncio.create_task(self._live_dispatch_loop(), name="thermal-live-dispatch")
        if self.auto_connect:
            await self.stream.start()
            await self.radar.start()

    async def _on_cleanup(self, _app: web.Application) -> None:
        self._shutting_down = True
        for waiter in list(self._matte_waiters):
            waiter.set()
        self.recorder.stop()
        await self.radar.stop()
        await self.stream.stop()
        if self._live_dispatch_task is not None and not self._live_dispatch_task.done():
            self._live_dispatch_task.cancel()
            try:
                await self._live_dispatch_task
            except asyncio.CancelledError:
                pass
        self._live_dispatch_task = None
        for ws, slot in list(self._viewers.items()):
            slot.close()
            await ws.close(code=aiohttp.WSCloseCode.GOING_AWAY, message=b"Server shutting down")
        self._viewers.clear()
        self._analytics_executor.shutdown(wait=False)

    async def _handle_index(self, _request: web.Request) -> web.FileResponse:
        return web.FileResponse(
            WEB_DIR / "index.html",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
            },
        )

    async def _handle_person_only_page(self, _request: web.Request) -> web.FileResponse:
        return web.FileResponse(
            WEB_DIR / "person_only.html",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
            },
        )

    async def _handle_live_frame_http(self, _request: web.Request) -> web.Response:
        """HTTP binary fallback returning the latest live viewer packet when WebSocket is blocked or legacy."""
        cur = self.stream.last_frame
        if cur is None:
            return web.Response(status=204, headers={"Cache-Control": "no-store"})
        alpha = self._last_live_matte.alpha_u8 if self._last_live_matte is not None else None
        packet = pack_viewer_frame(
            cur,
            self._build_live_meta(
                compact_live_analytics(
                    self._last_live_analytics,
                    include_events=True,
                    include_config=False,
                    include_ltc=True,
                )
            ),
            person_alpha=alpha,
        )
        return web.Response(
            body=packet,
            content_type="application/octet-stream",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
            },
        )

    async def _handle_live_person_only_png(self, request: web.Request) -> web.Response:
        """Return the latest live frame rendered as a clean Person-Only PNG (black / dim / transparent RGBA)."""
        matte = self._last_live_matte
        if matte is None:
            return web.json_response({"error": "尚未收到实时热成像帧，请稍候重试"}, status=503)
        cmap = request.query.get("cmap", "inferno").strip().lower()
        bg = request.query.get("bg", "black").strip().lower()
        if bg not in ("black", "dim", "transparent"):
            bg = "black"
        try:
            scale = max(1, min(8, int(request.query.get("scale", "4"))))
        except ValueError:
            scale = 4
        loop = asyncio.get_running_loop()
        png_bytes = await loop.run_in_executor(
            None,
            lambda: encode_person_only_image(matte, fmt="png", colormap=cmap, bg_mode=bg, scale=scale),
        )
        return web.Response(
            body=png_bytes,
            content_type="image/png",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "X-Person-Present": "1" if matte.has_person else "0",
                "X-Person-Pixels": str(matte.fg_pixels),
            },
        )

    async def _handle_live_person_only_mjpg(self, request: web.Request) -> web.StreamResponse:
        """Live HTTP MJPEG stream outputting algorithm-extracted Person-Only frames in real time.

        Query params:
          - cmap: inferno (default) | ironbow | white_hot | arctic | green_hot | lava
          - bg: black (default, pure black background) | dim (20% dimmed context)
          - scale: 1..8 (default 4 -> 640x480)
          - quality: 40..95 JPEG quality (default 85)
          - skip_empty: 1 to transmit ONLY frames where a human is detected (0 sends clean black frame)
        """
        cmap = request.query.get("cmap", "inferno").strip().lower()
        bg = request.query.get("bg", "black").strip().lower()
        if bg not in ("black", "dim"):
            bg = "black"
        skip_empty = request.query.get("skip_empty", "0").strip() in ("1", "true", "yes")
        try:
            scale = max(1, min(8, int(request.query.get("scale", "4"))))
        except ValueError:
            scale = 4
        try:
            quality = max(40, min(95, int(request.query.get("quality", "85"))))
        except ValueError:
            quality = 85

        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "multipart/x-mixed-replace; boundary=frame",
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
            },
        )
        await resp.prepare(request)

        ev = asyncio.Event()
        self._matte_waiters.add(ev)
        last_seq = -1
        loop = asyncio.get_running_loop()
        try:
            while not self._shutting_down:
                matte = self._last_live_matte
                seq = self._live_matte_seq
                if matte is not None and seq != last_seq:
                    last_seq = seq
                    if not (skip_empty and not matte.has_person):
                        jpg = await loop.run_in_executor(
                            None,
                            lambda m=matte: encode_person_only_image(
                                m,
                                fmt="jpeg",
                                colormap=cmap,
                                bg_mode=bg,
                                scale=scale,
                                quality=quality,
                            ),
                        )
                        chunk = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                            + jpg
                            + b"\r\n"
                        )
                        await resp.write(chunk)
                ev.clear()
                try:
                    await asyncio.wait_for(ev.wait(), timeout=1.5)
                except asyncio.TimeoutError:
                    continue
        except (asyncio.CancelledError, ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass
        finally:
            self._matte_waiters.discard(ev)
        return resp

    async def _handle_viewer_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        slot = _ViewerSlot(ws)
        self._viewers[ws] = slot
        try:
            # Immediately push the latest cached live frame so the canvas paints instantly
            last = self.stream.last_frame
            if last is not None:
                alpha = self._last_live_matte.alpha_u8 if self._last_live_matte is not None else None
                packet = pack_viewer_frame(last, self._build_live_meta(self._last_live_analytics), person_alpha=alpha)
                slot.offer(packet)

            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    if msg.data == "ping":
                        await ws.send_str("pong")
                    elif msg.data == "latest":
                        cur = self.stream.last_frame
                        if cur is not None:
                            alpha = self._last_live_matte.alpha_u8 if self._last_live_matte is not None else None
                            packet = pack_viewer_frame(
                                cur,
                                self._build_live_meta(
                                    compact_live_analytics(
                                        self._last_live_analytics,
                                        include_events=True,
                                        include_config=True,
                                        include_ltc=True,
                                    )
                                ),
                                person_alpha=alpha,
                            )
                            slot.offer(packet)
        finally:
            self._viewers.pop(ws, None)
            slot.close()
        return ws

    def _observe_install_check(
        self,
        *,
        new_frame: bool = False,
        analytics_res: dict[str, Any] | None = None,
        stream_status: dict[str, Any] | None = None,
        human_mask: np.ndarray | None = None,
        t_med: np.ndarray | None = None,
        camera_handling_rejected: bool | None = None,
    ) -> dict[str, Any]:
        pipe = self.live_analytics
        st = stream_status if stream_status is not None else self.stream.status()
        radar_snap = self.radar.latest_snapshot()
        res = analytics_res if analytics_res is not None else self._last_live_analytics
        eff_mask = human_mask if human_mask is not None else (pipe.detector.last_confirmed_human_mask if new_frame else None)
        eff_t = t_med if t_med is not None else (pipe.detector.last_t_med if new_frame else None)
        eff_cam = (
            bool(camera_handling_rejected)
            if camera_handling_rejected is not None
            else (bool(pipe.detector.last_camera_handling) if new_frame else False)
        )
        ic_status = self.install_check.observe(
            device_id=self.stream.device_id,
            stream_status=st,
            integrity=pipe.integrity_summary(),
            analytics_res=res,
            radar_snap=radar_snap,
            config=pipe.cfg,
            human_mask=eff_mask,
            t_med=eff_t,
            camera_handling_rejected=eff_cam,
            new_frame=new_frame,
        )
        if ic_status.get("state") == "PASSED":
            pipe.fusion.mark_range_verified()
        return ic_status

    async def _handle_status(self, _request: web.Request) -> web.Response:
        # Use cached catalog summaries to avoid blocking the asyncio loop for ~250ms every 2s.
        datasets = self.catalog.list_cached()
        devices = self.devices.list()
        stream_st = self.stream.status()
        live_scope = self._live_scope(self.stream.device_id)
        radar_snap = self.radar.latest_snapshot()
        thermal_stale = (stream_st.get("stream_state") != "live") or bool(stream_st.get("cached_burst_only"))
        ic_status = self._observe_install_check(new_frame=False, stream_status=stream_st)
        live_analytics = self._last_live_analytics
        if radar_snap.get("available"):
            fusion_sum = self.live_analytics.evaluate_live_fusion(
                radar_snap,
                thermal_stale=thermal_stale,
                dt_s=0.0,
                mutate=False,
            )
            if live_analytics is not None:
                live_analytics = {**live_analytics, "fusion": fusion_sum}
            else:
                bed_sum = self.live_analytics.bed.summary()
                live_analytics = {
                    "enabled": self.live_analytics.cfg.enabled,
                    "engine_backend": self.live_analytics.active_backend,
                    "device_profile": self.live_analytics.cfg.device_profile,
                    "person_count": 0,
                    "tracks": [],
                    "bed": bed_sum,
                    "fall": {"state": "NORMAL", "max_confidence": 0.0, "active_track_ids": [], "confirmed_falls_total": self.live_analytics.fall.confirmed_falls_total},
                    "ltc": self.live_analytics.ltc.summary(bed_sum),
                    "fusion": fusion_sum,
                    "alerts": [],
                    "recent_events": self.live_analytics.recent_events(12),
                }
        return web.json_response(
            {
                "stream": stream_st,
                "recorder": self.recorder.status(),
                "datasets": datasets,
                "devices": devices,
                "viewer_count": len(self._viewers),
                "oss": self.oss.config.public_status(),
                "radar": radar_snap,
                "install_check": ic_status,
                "auto_bed": self.bed_calibrator.status(),
                "analytics_scope": live_scope,
                "analytics_config": self.analytics_configs.get(live_scope).to_dict(),
                "analytics": live_analytics,
            }
        )

    async def _handle_install_check_status(self, _request: web.Request) -> web.Response:
        ic_status = self._observe_install_check(new_frame=False)
        return web.json_response({"ok": True, "install_check": ic_status})

    async def _handle_install_check_start(self, request: web.Request) -> web.Response:
        duration_s = 30.0
        auto_bed: bool | None = None
        try:
            if request.can_read_body:
                body = await request.json()
                if isinstance(body, dict):
                    if body.get("duration_s") is not None:
                        duration_s = float(body["duration_s"])
                    if "auto_bed" in body and body["auto_bed"] is not None:
                        auto_bed = bool(body["auto_bed"])
        except Exception:
            duration_s = 30.0
        if self.bed_calibrator.is_running():
            self.bed_calibrator.stop()
        pipe = self.live_analytics
        st = self.stream.status()
        ic_status = self.install_check.start(
            self.stream.device_id,
            duration_s=duration_s,
            baseline_integrity=pipe.integrity_summary(),
            stream_status=st,
            config=pipe.cfg,
            auto_bed=auto_bed,
        )
        if self.radar.config.enabled:
            self.radar._wake_event.set()
        return web.json_response({"ok": True, "install_check": ic_status})

    async def _handle_install_check_stop(self, _request: web.Request) -> web.Response:
        ic_status = self.install_check.stop()
        return web.json_response({"ok": True, "install_check": ic_status})

    async def _handle_radar_latest(self, request: web.Request) -> web.Response:
        dev = request.query.get("device_id", "").strip() or self.stream.device_id
        refresh = request.query.get("refresh", "0").strip() in ("1", "true", "yes")
        if refresh or dev != self.radar.device_id:
            snap = await self.radar.fetch_latest_once(dev)
        else:
            snap = self.radar.latest_snapshot()
        return web.json_response(snap)

    async def _handle_radar_today(self, request: web.Request) -> web.Response:
        dev = request.query.get("device_id", "").strip() or self.stream.device_id
        force = request.query.get("force", "0").strip() in ("1", "true", "yes")
        win_raw = request.query.get("window", "180").strip()
        try:
            window_minutes = int(win_raw)
        except ValueError:
            window_minutes = 180
        window_opt = None if window_minutes <= 0 else max(15, min(1440, window_minutes))
        data = await self.radar.fetch_today(dev, window_minutes=window_opt, max_points=180, force=force)
        return web.json_response(data)

    async def _handle_devices_list(self, _request: web.Request) -> web.Response:
        return web.json_response({"devices": self.devices.list(), "active": self.stream.device_id})

    async def _handle_devices_add(self, request: web.Request) -> web.Response:
        body = await request.json()
        device_id = str(body.get("device_id", "")).strip()
        if not device_id:
            return web.json_response({"error": "device_id is required"}, status=400)
        devices = self.devices.add(device_id)
        return web.json_response({"ok": True, "devices": devices})

    async def _handle_devices_health(self, request: web.Request) -> web.Response:
        """Sequentially inspect online status & stream health for all registered devices.

        Reuses live metrics for the currently active streaming device to avoid opening a
        duplicate upstream WebSocket against the cloud relay, and probes remaining devices
        one by one so cloud egress is never overloaded.
        """
        sample_raw = request.query.get("sample_s", "2.2")
        try:
            sample_s = max(1.2, min(5.0, float(sample_raw)))
        except ValueError:
            sample_s = 2.2

        devices = self.devices.list()
        results: list[dict[str, Any]] = []
        for dev in devices:
            cur_st = self.stream.status()
            if (
                dev == cur_st.get("device_id")
                and cur_st.get("connected")
                and cur_st.get("frames_received", 0) > 0
            ):
                last_f = cur_st.get("last_frame") or {}
                hdr = last_f.get("header") or {}
                results.append(
                    {
                        "device_id": dev,
                        "active": True,
                        "online": cur_st["stream_state"] == "live",
                        "stream_state": cur_st["stream_state"],
                        "connect_ms": 0.0,
                        "ws_compress": cur_st["ws_compress"],
                        "frames_sampled": cur_st["frames_received"],
                        "live_frames": cur_st["live_frames_received"],
                        "rx_fps": cur_st["rx_fps"],
                        "sensor_fps": cur_st["sensor_fps"],
                        "upstream_pace": cur_st["upstream_pace"],
                        "upstream_throttled": cur_st["upstream_throttled"],
                        "jitter_p90_ms": cur_st["jitter_p90_ms"],
                        "queue_lag_s": cur_st["queue_lag_s"],
                        "crc_ok": cur_st["crc_errors"] == 0,
                        "vdd_v": hdr.get("vdd_v"),
                        "die_temp_c": hdr.get("die_temp_c"),
                        "frame_counter": hdr.get("frame_counter"),
                        "timestamp_ms": hdr.get("timestamp_ms"),
                        "error": cur_st.get("last_error", ""),
                    }
                )
            else:
                if self.stream_source == "aliyun_oss":
                    res = await self._probe_oss_device_health(dev)
                else:
                    res = await probe_device_stream(dev, ws_base=self._ws_base, sample_s=sample_s)
                res["active"] = dev == self.stream.device_id
                results.append(res)
        return web.json_response({"active": self.stream.device_id, "source": self.stream_source, "devices": results})

    async def _probe_oss_device_health(self, device_id: str) -> dict[str, Any]:
        """Inspect a device's latest uploaded frame & age directly in Aliyun OSS."""
        from .oss_stream import parse_oss_iso_utc

        t0 = time.perf_counter()
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as sess:
                dev_pref = f"thermal/{device_id}/"
                dates_res = await self.oss.list_objects(prefix=dev_pref, delimiter="/", max_keys=100, session=sess)
                dates = sorted(
                    (p[len(dev_pref) :].strip("/") for p in dates_res["common_prefixes"] if p[len(dev_pref) :].strip("/")),
                    reverse=True,
                )
                if not dates:
                    return {
                        "device_id": device_id,
                        "source": "aliyun_oss",
                        "online": False,
                        "stream_state": "offline",
                        "connect_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        "error": "",
                    }
                day_pref = f"{dev_pref}{dates[0]}/"
                hhmm = await self.oss.find_latest_hhmm(day_pref, session=sess)
                page = await self.oss.list_objects(
                    prefix=day_pref,
                    start_after=f"{day_pref}{hhmm}" if hhmm else "",
                    max_keys=50,
                    session=sess,
                )
                objs = [o for o in page["objects"] if o.key.lower().endswith(".bin")]
                if not objs:
                    return {
                        "device_id": device_id,
                        "source": "aliyun_oss",
                        "online": False,
                        "stream_state": "offline",
                        "connect_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        "error": "",
                    }
                last_o = objs[-1]
                frame = await self.oss.download_frame(last_o.key, verify_crc=True, session=sess)
                lm_ts = parse_oss_iso_utc(last_o.last_modified)
                age_s = max(0.0, time.time() - lm_ts) if lm_ts else None
                online = age_s is not None and age_s <= 15.0
                return {
                    "device_id": device_id,
                    "source": "aliyun_oss",
                    "online": online,
                    "stream_state": "live" if online else "stale_cache",
                    "connect_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "oss_last_key": last_o.key,
                    "oss_last_modified": last_o.last_modified,
                    "oss_age_s": round(age_s, 1) if age_s is not None else None,
                    "crc_ok": frame.crc_ok,
                    "vdd_v": round(frame.header.vdd_v, 4),
                    "die_temp_c": round(frame.header.die_temp_c, 2),
                    "frame_counter": frame.header.frame_counter,
                    "timestamp_ms": frame.header.timestamp_ms,
                    "error": "",
                }
        except Exception as exc:
            return {
                "device_id": device_id,
                "source": "aliyun_oss",
                "online": False,
                "stream_state": "error",
                "connect_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "error": f"{type(exc).__name__}: {exc}",
            }

    async def _handle_telemetry(self, _request: web.Request) -> web.Response:
        return web.json_response(
            {
                "device_id": self.stream.device_id,
                "history": self.stream.telemetry_history(),
            }
        )

    async def _switch_stream(
        self,
        device_id: str,
        *,
        source: str | None = None,
        ws_base: str | None = None,
    ) -> list[str]:
        devices = self.devices.add(device_id)
        if ws_base:
            self._ws_base = ws_base.rstrip("/")
        target_source = self.stream_source
        if source in ("aliyun_oss", "huawei_ws"):
            target_source = source

        # Switch analytics pipeline to the target device's persisted config
        scope = self._live_scope(device_id)
        self.live_analytics = ThermalAnalyticsPipeline(self.analytics_configs.get(scope))
        self.radar.set_device(device_id)
        self.install_check.reset(device_id)
        self.bed_calibrator.reset(device_id)
        self._recent_live_bed_samples.clear()
        self._last_live_analytics = None
        self._last_live_matte = None
        self._last_sent_event_sig = (-1, -1)
        self._last_sent_ltc_mono = 0.0
        self._last_sent_ltc_verdicts = ("", "", "")
        while not self._live_dispatch_queue.empty():
            try:
                self._live_dispatch_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

        if target_source != self.stream_source:
            auto_c = self.stream.auto_catchup
            max_l = self.stream.max_lag_s
            await self.stream.stop()
            self.stream_source = target_source
            self.stream = self._make_stream_client(
                source=target_source,
                device_id=device_id,
                auto_catchup=auto_c,
                max_lag_s=max_l,
            )
            await self.stream.start()
        else:
            await self.stream.switch_device(device_id, ws_base=ws_base)
        return devices

    async def _handle_stream_connect(self, request: web.Request) -> web.Response:
        body = await request.json()
        device_id = str(body.get("device_id", self.stream.device_id)).strip()
        source = body.get("source")
        ws_base = body.get("ws_base")
        if not device_id:
            return web.json_response({"error": "device_id is required"}, status=400)
        devices = await self._switch_stream(device_id, source=source, ws_base=ws_base)
        return web.json_response(
            {
                "ok": True,
                "source": self.stream_source,
                "stream": self.stream.status(),
                "devices": devices,
                "analytics_config": self.live_analytics.cfg.to_dict(),
            }
        )

    async def _handle_stream_source(self, request: web.Request) -> web.Response:
        body = await request.json()
        source = str(body.get("source", "")).strip()
        if source not in ("aliyun_oss", "huawei_ws"):
            return web.json_response({"error": "source must be 'aliyun_oss' or 'huawei_ws'"}, status=400)
        devices = await self._switch_stream(self.stream.device_id, source=source)
        return web.json_response(
            {
                "ok": True,
                "source": self.stream_source,
                "stream": self.stream.status(),
                "devices": devices,
            }
        )

    async def _handle_stream_disconnect(self, _request: web.Request) -> web.Response:
        await self.stream.stop()
        return web.json_response({"ok": True, "stream": self.stream.status()})

    async def _handle_stream_catchup(self, _request: web.Request) -> web.Response:
        triggered = await self.stream.force_catchup()
        return web.json_response({"ok": True, "triggered": triggered, "stream": self.stream.status()})

    async def _handle_stream_latency_policy(self, request: web.Request) -> web.Response:
        body = await request.json()
        auto_catchup = body.get("auto_catchup")
        max_lag_s = body.get("max_lag_s")
        self.stream.configure_latency_policy(
            auto_catchup=bool(auto_catchup) if auto_catchup is not None else None,
            max_lag_s=float(max_lag_s) if max_lag_s is not None else None,
        )
        return web.json_response({"ok": True, "stream": self.stream.status()})

    async def _handle_recorder_start(self, request: web.Request) -> web.Response:
        label = ""
        try:
            body = await request.json()
            label = str(body.get("label", ""))
        except Exception:
            pass
        st = self.recorder.start(self.stream.device_id, label=label)
        return web.json_response({"ok": True, "recorder": st})

    async def _handle_recorder_stop(self, _request: web.Request) -> web.Response:
        st = self.recorder.stop()
        loop = asyncio.get_running_loop()
        datasets = await loop.run_in_executor(None, self.catalog.scan)
        self.devices.sync_from_datasets(datasets)
        return web.json_response({"ok": True, "recorder": st, "datasets": datasets})

    async def _handle_datasets_list(self, _request: web.Request) -> web.Response:
        loop = asyncio.get_running_loop()
        datasets = await loop.run_in_executor(None, self.catalog.scan)
        self.devices.sync_from_datasets(datasets)
        return web.json_response({"datasets": datasets, "scenarios": SCENARIO_META})

    def _run_replay_frame_analytics(
        self, ds_id: str, ds, idx: int, *, force_reset: bool
    ) -> tuple[ThermalFrame, dict[str, Any], PersonMatteResult | None]:
        cfg = self.analytics_configs.get(ds_id)
        entry = self._replay_pipelines.get(ds_id)
        pipe: ThermalAnalyticsPipeline

        if force_reset or entry is None or idx != entry[0] + 1:
            # Scrubbing / jumping: warm up a lookback window (up to 32 frames, ~130ms)
            # so tracks, trajectories, bed hysteresis, and multi-second fall dwell states match batch replay!
            pipe = ThermalAnalyticsPipeline(cfg)
            warmup_start = max(0, idx - 32)
            matte_warmup_start = max(warmup_start, idx - 4)
            for w_idx in range(warmup_start, idx):
                w_frame = ds.get_frame(w_idx, verify_crc=False)
                pipe.process_frame(w_frame, frame_index=w_idx, extract_matte=(w_idx >= matte_warmup_start))
        else:
            pipe = entry[1]
            pipe.update_config(cfg)

        frame = ds.get_frame(idx, verify_crc=True)
        analytics_res = pipe.process_frame(frame, frame_index=idx, extract_matte=True)
        self._replay_pipelines[ds_id] = (idx, pipe)
        return frame, analytics_res, pipe.last_matte

    async def _get_dataset_async(self, ds_id: str):
        """Return cached dataset immediately, or offload disk scan to executor on cache miss."""
        cached = self.catalog._cache.get(ds_id)
        if cached is not None:
            return cached
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.catalog.get, ds_id)

    async def _handle_dataset_frame(self, request: web.Request) -> web.Response:
        ds_id = request.query.get("id", "")
        idx_raw = request.query.get("index", "0")
        force_reset = request.query.get("reset", "0") == "1"
        ds = await self._get_dataset_async(ds_id)
        if ds is None:
            return web.json_response({"error": f"Dataset not found: {ds_id}"}, status=404)
        try:
            idx = max(0, min(int(idx_raw), ds.frame_count - 1))
        except ValueError:
            return web.json_response({"error": "Invalid frame index"}, status=400)

        loop = asyncio.get_running_loop()
        frame, analytics_res, matte_res = await loop.run_in_executor(
            None, lambda: self._run_replay_frame_analytics(ds_id, ds, idx, force_reset=force_reset)
        )
        packet = pack_viewer_frame(
            frame,
            {
                "mode": "replay",
                "scope": ds.dataset_id,
                "dataset_id": ds.dataset_id,
                "dataset_name": ds.name,
                "dataset_device_id": ds.device_id,
                "dataset_date": ds.date_str,
                "frame_index": idx,
                "frame_total": ds.frame_count,
                "filename": ds.files[idx].name,
                "hhmmss": ds.frame_hhmmss[idx],
                "wall_time": format_hhmmss(ds.frame_hhmmss[idx]),
                "analytics": analytics_res,
            },
            person_alpha=matte_res.alpha_u8 if matte_res is not None else None,
        )
        return web.Response(body=packet, content_type="application/octet-stream")

    async def _handle_dataset_timeline(self, request: web.Request) -> web.Response:
        ds_id = request.query.get("id", "").strip()
        if not ds_id:
            return web.json_response({"ok": False, "error": "id is required"}, status=400)
        ds = await self._get_dataset_async(ds_id)
        if ds is None:
            return web.json_response({"ok": False, "error": f"Dataset not found: {ds_id}"}, status=404)
        payload: dict[str, Any] = {
            "ok": True,
            "dataset_id": ds.dataset_id,
            "dataset_name": ds.name,
            "device_id": ds.device_id,
            "date": ds.date_str,
            "frame_count": ds.frame_count,
            "first_hhmmss": ds.first_hhmmss,
            "last_hhmmss": ds.last_hhmmss,
            "first_time": format_hhmmss(ds.first_hhmmss),
            "last_time": format_hhmmss(ds.last_hhmmss),
            "times": ds.frame_hhmmss,
        }
        target = request.query.get("target", "").strip()
        if target:
            try:
                payload["seek"] = ds.find_nearest_frame_index(target)
            except ValueError as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return web.json_response(payload)

    async def _handle_dataset_analyze(self, request: web.Request) -> web.Response:
        ds_id = request.query.get("id", "")
        ds = await self._get_dataset_async(ds_id)
        if ds is None:
            return web.json_response({"error": f"Dataset not found: {ds_id}"}, status=404)
        max_frames_q = request.query.get("max_frames")
        max_frames = int(max_frames_q) if max_frames_q and max_frames_q.isdigit() else None

        def _run_analysis() -> dict[str, Any]:
            total = ds.frame_count
            if max_frames and total > max_frames:
                indices = np.linspace(0, total - 1, max_frames, dtype=int).tolist()
                sampled = True
            else:
                indices = list(range(total))
                sampled = False
            frames = [ds.get_frame(i, verify_crc=True) for i in indices]
            report = analyze_frame_sequence(frames)
            report["dataset_id"] = ds.dataset_id
            report["dataset_name"] = ds.name
            report["dataset_total_frames"] = total
            report["sampled"] = sampled
            return report

        loop = asyncio.get_running_loop()
        report = await loop.run_in_executor(None, _run_analysis)
        return web.json_response(report)

    async def _handle_dataset_audit(self, request: web.Request) -> web.Response:
        """Run full offline business analytics (tracking, bed/fall, LTC 三假 anti-fraud) across a dataset."""
        ds_id = request.query.get("id", "")
        audit_mode = request.query.get("mode", "auto")
        if audit_mode not in ("auto", "service_order", "assessment_order"):
            audit_mode = "auto"
        stride_raw = request.query.get("stride", "1")
        stride = max(1, min(10, int(stride_raw))) if stride_raw.isdigit() else 1

        ds = await self._get_dataset_async(ds_id)
        if ds is None:
            return web.json_response({"error": f"Dataset not found: {ds_id}"}, status=404)

        cfg = self.analytics_configs.get(ds_id)
        # Ensure analytics is enabled during explicit batch audit
        cfg = cfg.updated({"enabled": True})

        loop = asyncio.get_running_loop()
        report = await loop.run_in_executor(
            None, lambda: analyze_dataset_business(ds, cfg, stride=stride, audit_mode=audit_mode)
        )
        return web.json_response(report)

    async def _handle_generate_scenarios(self, _request: web.Request) -> web.Response:
        """Materialize all 5 physics-realistic synthetic LTC scenarios into data/samples/."""
        def _gen() -> list[str]:
            created: list[str] = []
            samples_dir = self.data_root / "samples"
            for name in SCENARIO_META:
                materialize_scenario_dataset(name, samples_dir, config_store_path=self.data_root)
                created.append(f"samples/{name}")
            # Reload persisted config store so newly written BedROIs are immediately visible
            self.analytics_configs = AnalyticsConfigStore(self.data_root)
            self._replay_pipelines.clear()
            return created

        loop = asyncio.get_running_loop()
        created = await loop.run_in_executor(None, _gen)
        datasets = await loop.run_in_executor(None, self.catalog.scan)
        self.devices.sync_from_datasets(datasets)
        return web.json_response({"ok": True, "created": created, "datasets": datasets})

    # ---- Aliyun OSS Cloud Archive Endpoints ----
    async def _handle_oss_status(self, _request: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "oss": self.oss.config.public_status(),
                "syncing": self._oss_sync_lock.locked(),
                "last_sync": self._oss_last_sync,
            }
        )

    async def _handle_oss_catalog(self, request: web.Request) -> web.Response:
        if not self.oss.config.has_access_key:
            return web.json_response(
                {
                    "ok": False,
                    "error": "未配置阿里云 OSS AccessKey（请检查本地 .env.local）",
                    "oss": self.oss.config.public_status(),
                },
                status=400,
            )
        root_prefix = request.query.get("prefix", "thermal/").strip() or "thermal/"
        try:
            catalog = await self.oss.list_devices_and_dates(root_prefix=root_prefix)
            # Register newly discovered cloud device IDs automatically
            for item in catalog:
                dev = str(item.get("device_id", "")).strip()
                if dev and _DEVICE_ID_RE.search(dev):
                    self.devices.add(dev)
            return web.json_response(
                {
                    "ok": True,
                    "oss": self.oss.config.public_status(),
                    "devices": catalog,
                    "registered_devices": self.devices.list(),
                }
            )
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=502)

    async def _handle_oss_periods(self, request: web.Request) -> web.Response:
        if not self.oss.config.has_access_key:
            return web.json_response(
                {"ok": False, "error": "未配置阿里云 OSS AccessKey（请检查本地 .env.local）"},
                status=400,
            )
        device_id = re.sub(r"[^A-Za-z0-9_-]", "", request.query.get("device_id", "").strip())
        date_str = re.sub(r"[^0-9]", "", request.query.get("date", "").strip())
        if not device_id or len(date_str) != 8:
            return web.json_response(
                {"ok": False, "error": "请提供有效的 device_id 和 8 位日期 date (YYYYMMDD)"},
                status=400,
            )
        force = request.query.get("force", "0").strip() in ("1", "true", "yes")
        cache_key = f"{device_id}/{date_str}"
        today_bjt = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d")
        ttl_s = 20.0 if date_str == today_bjt else 300.0
        now_m = time.monotonic()
        if not force and cache_key in self._oss_periods_cache:
            ts_cached, cached_payload = self._oss_periods_cache[cache_key]
            if (now_m - ts_cached) < ttl_s:
                return web.json_response({**cached_payload, "cached": True})

        prefix = f"thermal/{device_id}/{date_str}/"
        try:
            scan = await self.oss.scan_day_periods(prefix)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=502)

        payload: dict[str, Any] = {
            "ok": True,
            "device_id": device_id,
            "date": date_str,
            "cached": False,
            **scan,
        }
        self._oss_periods_cache[cache_key] = (time.monotonic(), payload)
        return web.json_response(payload)

    async def _handle_oss_list(self, request: web.Request) -> web.Response:
        if not self.oss.config.has_access_key:
            return web.json_response({"ok": False, "error": "未配置阿里云 OSS AccessKey"}, status=400)
        prefix = request.query.get("prefix", "").lstrip("/")
        delimiter = request.query.get("delimiter", "/")
        start_after = request.query.get("start_after", "").lstrip("/")
        token = request.query.get("continuation_token", "")
        max_raw = request.query.get("max_keys", "100")
        max_keys = max(1, min(1000, int(max_raw))) if max_raw.isdigit() else 100
        try:
            page = await self.oss.list_objects(
                prefix=prefix,
                delimiter=delimiter,
                start_after=start_after,
                continuation_token=token,
                max_keys=max_keys,
            )
            return web.json_response(
                {
                    "ok": True,
                    "bucket": self.oss.config.bucket,
                    "prefix": prefix,
                    "common_prefixes": page["common_prefixes"],
                    "objects": [o.to_dict() for o in page["objects"]],
                    "is_truncated": page["is_truncated"],
                    "next_continuation_token": page["next_continuation_token"],
                }
            )
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=502)

    async def _handle_oss_frame(self, request: web.Request) -> web.Response:
        if not self.oss.config.has_access_key:
            return web.json_response({"ok": False, "error": "未配置阿里云 OSS AccessKey"}, status=400)
        key = request.query.get("key", "").strip().lstrip("/")
        if not key or not key.lower().endswith(".bin"):
            return web.json_response({"ok": False, "error": "Valid .bin object key is required"}, status=400)
        try:
            frame = await self.oss.download_frame(key, verify_crc=True)
            packet = pack_viewer_frame(
                frame,
                {
                    "mode": "oss_preview",
                    "oss_bucket": self.oss.config.bucket,
                    "oss_key": key,
                    "filename": key.rsplit("/", 1)[-1],
                },
            )
            return web.Response(body=packet, content_type="application/octet-stream")
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=502)

    async def _handle_oss_sync(self, request: web.Request) -> web.Response:
        if not self.oss.config.has_access_key:
            return web.json_response({"ok": False, "error": "未配置阿里云 OSS AccessKey"}, status=400)
        if self._oss_sync_lock.locked():
            return web.json_response({"ok": False, "error": "阿里云 OSS 正在同步中，请稍候"}, status=409)

        try:
            body = await request.json()
        except Exception:
            body = {}

        device_id = re.sub(r"[^A-Za-z0-9_-]", "", str(body.get("device_id", "")).strip())
        date_str = re.sub(r"[^0-9]", "", str(body.get("date", "")).strip())
        raw_prefix = str(body.get("prefix", "")).strip().lstrip("/")
        mode = str(body.get("mode", "latest")).strip()
        raw_time = str(body.get("target_hhmmss") or body.get("start_hhmm") or "").strip()
        try:
            max_files = max(20, min(3000, int(body.get("max_files", 300))))
        except (TypeError, ValueError):
            max_files = 300

        if raw_prefix:
            prefix = raw_prefix if raw_prefix.endswith("/") else raw_prefix + "/"
            safe_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", prefix.strip("/"))[:48] or "oss_batch"
        elif device_id and date_str:
            prefix = f"thermal/{device_id}/{date_str}/"
            safe_slug = f"{device_id}_{date_str}"
        else:
            return web.json_response(
                {"ok": False, "error": "请提供 device_id + date 或 prefix"},
                status=400,
            )

        tail_latest = True
        start_after = ""
        target_hhmmss = ""
        tag = f"latest{max_files}"

        if mode == "around_time":
            norm_target = normalize_hhmmss_input(raw_time, pad_seconds=True)
            if norm_target is None:
                return web.json_response(
                    {"ok": False, "error": f"目标时刻格式无效: {raw_time!r}，请输入 HH:MM:SS 或 HHMM"},
                    status=400,
                )
            target_hhmmss = norm_target
            default_lead = max(10, min(45, max_files // 30))
            try:
                lead_s = max(0, min(120, int(body["lead_s"]))) if body.get("lead_s") is not None else default_lead
            except (TypeError, ValueError):
                lead_s = default_lead
            start_hhmmss = shift_hhmmss(target_hhmmss, -lead_s)
            tail_latest = False
            start_after = f"{prefix}{start_hhmmss}"
            tag = f"at{target_hhmmss}_{max_files}"
        elif mode == "from_time":
            tail_latest = False
            if raw_time:
                norm_from = normalize_hhmmss_input(raw_time, pad_seconds=False)
                if norm_from is None:
                    return web.json_response(
                        {"ok": False, "error": f"起始时段格式无效: {raw_time!r}，请输入 HH:MM:SS 或 HHMM"},
                        status=400,
                    )
                start_after = f"{prefix}{norm_from}"
                tag = f"from{norm_from}_{max_files}"
            else:
                tag = f"first{max_files}"

        folder_name = f"OSS_{safe_slug}_{tag}"
        dest_dir = self.data_root / "oss_cache" / folder_name

        async with self._oss_sync_lock:
            try:
                summary = await self.oss.sync_prefix_to_local(
                    prefix=prefix,
                    dest_dir=dest_dir,
                    max_files=max_files,
                    start_after=start_after,
                    tail_latest=tail_latest,
                    concurrency=12,
                )
            except Exception as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=502)

            loop = asyncio.get_running_loop()
            datasets = await loop.run_in_executor(None, self.catalog.scan)
            self.devices.sync_from_datasets(datasets)
            ds_id = f"oss_cache/{folder_name}"
            ds_info = next((d for d in datasets if d["id"] == ds_id), None)
            ds_obj = self.catalog._cache.get(ds_id)

            initial_frame_index = 0
            matched_hhmmss = ds_obj.first_hhmmss if ds_obj else ""
            matched_time = format_hhmmss(matched_hhmmss)
            match_delta_s: int | None = None
            target_in_range: bool | None = None

            if mode == "around_time" and ds_obj is not None and ds_obj.frame_count > 0:
                seek = ds_obj.find_nearest_frame_index(target_hhmmss)
                initial_frame_index = int(seek["index"])
                matched_hhmmss = str(seek["matched_hhmmss"])
                matched_time = str(seek["matched_time"])
                match_delta_s = seek["delta_s"]
                target_in_range = bool(seek["in_range"])

            result = {
                "ok": True,
                "mode": mode,
                "target_hhmmss": target_hhmmss,
                "initial_frame_index": initial_frame_index,
                "matched_hhmmss": matched_hhmmss,
                "matched_time": matched_time,
                "match_delta_s": match_delta_s,
                "in_range": target_in_range,
                "dataset_id": ds_id if ds_info else "",
                "dataset": ds_info,
                **summary,
                "datasets": datasets,
            }
            self._oss_last_sync = {k: v for k, v in result.items() if k != "datasets"}
            return web.json_response(result)

    # ---- Analytics Config & LTC Work-Order Endpoints ----
    def _resolve_scope(self, raw_scope: str | None) -> str:
        clean = (raw_scope or "").strip()
        return clean if clean else self._live_scope(self.stream.device_id)

    async def _handle_analytics_config_get(self, request: web.Request) -> web.Response:
        scope = self._resolve_scope(request.query.get("scope"))
        cfg = self.analytics_configs.get(scope)
        return web.json_response({"scope": scope, "config": cfg.to_dict()})

    async def _handle_analytics_config_set(self, request: web.Request) -> web.Response:
        body = await request.json()
        scope = self._resolve_scope(body.get("scope"))
        patch = body.get("config") if isinstance(body.get("config"), dict) else body
        cfg = self.analytics_configs.patch(scope, patch)

        if scope == self._live_scope(self.stream.device_id):
            pipe = self.live_analytics
            pipe.update_config(cfg)
            if self.stream.last_frame is not None:
                last_fr = self.stream.last_frame
                loop = asyncio.get_running_loop()

                def _reprocess() -> tuple[dict[str, Any], PersonMatteResult | None]:
                    res = pipe.process_frame(last_fr, dt_override_s=0.05)
                    return res, pipe.last_matte

                res, matte = await loop.run_in_executor(self._analytics_executor, _reprocess)
                if pipe is self.live_analytics:
                    self._last_live_analytics = res
                    self._last_live_matte = matte
        elif scope in self._replay_pipelines:
            _, pipe = self._replay_pipelines[scope]
            pipe.update_config(cfg)

        return web.json_response({"ok": True, "scope": scope, "config": cfg.to_dict()})

    async def _handle_bed_auto_live_start(self, request: web.Request) -> web.Response:
        duration_s = 15.0
        use_radar = True
        try:
            if request.can_read_body:
                body = await request.json()
                if isinstance(body, dict):
                    if body.get("duration_s") is not None:
                        duration_s = float(body["duration_s"])
                    if "use_radar" in body and body["use_radar"] is not None:
                        use_radar = bool(body["use_radar"])
        except Exception:
            duration_s = 15.0

        if self.install_check.is_running():
            self.install_check.stop()

        dev_id = self.stream.device_id
        cutoff_mono = time.monotonic() - 5.0
        recent = [
            s
            for s in list(self._recent_live_bed_samples)
            if s.get("device_id") == dev_id and float(s.get("mono") or 0.0) >= cutoff_mono
        ]
        st = self.bed_calibrator.start(
            dev_id,
            duration_s=duration_s,
            mount_mode=self.live_analytics.cfg.mount_mode,
            use_radar=use_radar,
            radar_range_verified=self.live_analytics.fusion._radar_ever_verified_live,
            prefill_samples=recent,
        )
        if use_radar and self.radar.config.enabled:
            self.radar._wake_event.set()
        return web.json_response({"ok": True, "auto_bed": st})

    async def _handle_bed_auto_live_status(self, _request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "auto_bed": self.bed_calibrator.status()})

    async def _handle_bed_auto_live_stop(self, _request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "auto_bed": self.bed_calibrator.stop()})

    async def _handle_bed_auto_replay(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        scope = str(body.get("scope") or body.get("dataset_id") or "").strip()
        if not scope:
            return web.json_response({"error": "scope is required"}, status=400)
        try:
            max_samples = max(20, min(400, int(body.get("max_samples") or 200)))
        except (TypeError, ValueError):
            max_samples = 200

        ds = await self._get_dataset_async(scope)
        if ds is None:
            return web.json_response({"error": f"Dataset not found: {scope}"}, status=404)

        cfg = self.analytics_configs.get(scope)
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(
            self._analytics_executor,
            lambda: auto_detect_bed_from_dataset(ds, cfg, max_samples=max_samples, source="auto_replay"),
        )
        return web.json_response({"ok": True, "scope": scope, "result": res.to_dict()})

    async def _handle_analytics_reset(self, request: web.Request) -> web.Response:
        scope = self._live_scope(self.stream.device_id)
        try:
            body = await request.json()
            if body.get("scope"):
                scope = str(body["scope"]).strip()
        except Exception:
            pass

        if scope == self._live_scope(self.stream.device_id):
            self.live_analytics.reset()
            self._last_live_analytics = None
            self._last_live_matte = None
        else:
            self._replay_pipelines.pop(scope, None)
        return web.json_response({"ok": True, "scope": scope})

    async def _handle_analytics_events(self, request: web.Request) -> web.Response:
        scope = self._resolve_scope(request.query.get("scope"))
        limit_q = request.query.get("limit", "50")
        limit = max(1, min(150, int(limit_q))) if limit_q.isdigit() else 50
        if scope == self._live_scope(self.stream.device_id):
            events = self.live_analytics.recent_events(limit)
        elif scope in self._replay_pipelines:
            events = self._replay_pipelines[scope][1].recent_events(limit)
        else:
            events = []
        return web.json_response({"scope": scope, "events": events})

    def _sync_live_ltc_snapshot(self) -> None:
        if self._last_live_analytics is not None:
            bed_s = self.live_analytics.bed.summary()
            self._last_live_analytics["ltc"] = self.live_analytics.ltc.summary(bed_s)
            self._last_live_analytics["recent_events"] = self.live_analytics.recent_events(12)

    async def _handle_service_start(self, _request: web.Request) -> web.Response:
        summary = self.live_analytics.ltc.start_service_session(emit_fn=self.live_analytics._emit_event)
        self._sync_live_ltc_snapshot()
        return web.json_response({"ok": True, "service": summary})

    async def _handle_service_stop(self, _request: web.Request) -> web.Response:
        summary = self.live_analytics.ltc.stop_service_session(emit_fn=self.live_analytics._emit_event)
        self._sync_live_ltc_snapshot()
        return web.json_response({"ok": True, "service": summary})

    async def _handle_assessment_start(self, _request: web.Request) -> web.Response:
        summary = self.live_analytics.ltc.start_assessment_session(emit_fn=self.live_analytics._emit_event)
        self._sync_live_ltc_snapshot()
        return web.json_response({"ok": True, "assessment": summary})

    async def _handle_assessment_stop(self, _request: web.Request) -> web.Response:
        summary = self.live_analytics.ltc.stop_assessment_session(emit_fn=self.live_analytics._emit_event)
        self._sync_live_ltc_snapshot()
        return web.json_response({"ok": True, "assessment": summary})

    # ---- Deterministic LTC 三假 Compliance & Tri-Party Report Endpoints ----
    async def _handle_compliance_profiles(self, _request: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "engine_version": ENGINE_VERSION,
                "profiles": list_profiles_public(),
            }
        )

    async def _build_compliance_report(self, request: web.Request, *, include_keyframes: bool) -> dict[str, Any] | web.Response:
        ds_id = request.query.get("id", "").strip()
        profile_id = request.query.get("profile", "demo_quick").strip().lower()
        audit_mode = request.query.get("mode", "auto").strip().lower()
        if audit_mode not in ("auto", "service_order", "assessment_order"):
            audit_mode = "auto"

        loop = asyncio.get_running_loop()
        if ds_id and ds_id.lower() != "live":
            ds = await self._get_dataset_async(ds_id)
            if ds is None:
                return web.json_response({"error": f"Dataset not found: {ds_id}"}, status=404)
            cfg = self.analytics_configs.get(ds_id)
            return await loop.run_in_executor(
                None,
                lambda: evaluate_dataset_compliance(
                    ds,
                    cfg,
                    profile_id=profile_id,
                    audit_mode=audit_mode,
                    include_keyframes=include_keyframes,
                ),
            )

        # Live active device deterministic snapshot
        dev_id = self.stream.device_id
        pipe = self.live_analytics
        bed_sum = pipe.bed.summary()
        ltc_sum = pipe.ltc.summary(bed_sum)
        fall_sum = {
            "state": (self._last_live_analytics or {}).get("fall", {}).get("state", "NORMAL"),
            "confirmed_falls_total": pipe.fall.confirmed_falls_total,
        }
        events = pipe.recent_events(150)
        integrity = pipe.integrity_summary()
        report = evaluate_deterministic_compliance(
            scope_id=self._live_scope(dev_id),
            scope_name=f"{dev_id}（实时监测会话）",
            config=pipe.cfg,
            integrity=integrity,
            bed_summary=bed_sum,
            fall_summary=fall_sum,
            ltc_summary=ltc_sum,
            events=events,
            profile_id=profile_id,
            audit_mode=audit_mode,
        )
        kfs: list[dict[str, Any]] = []
        if include_keyframes and self._last_live_matte is not None:
            matte = self._last_live_matte
            png = await loop.run_in_executor(
                None,
                lambda: encode_person_only_image(matte, fmt="png", colormap="inferno", bg_mode="black", scale=3),
            )
            kfs.append(
                {
                    "frame_index": pipe._frame_idx,
                    "caption": f"实时最新帧 #{pipe._frame_idx}（{dev_id}）",
                    "has_person": matte.has_person,
                    "fg_pixels": matte.fg_pixels,
                    "data_uri": "data:image/png;base64," + base64.b64encode(png).decode("ascii"),
                }
            )
        report["evidence_keyframes"] = kfs
        radar_snap = self.radar.latest_snapshot()
        if radar_snap.get("available"):
            stream_st = self.stream.status()
            thermal_stale = (stream_st.get("stream_state") != "live") or bool(stream_st.get("cached_burst_only"))
            report["dual_modal"] = {
                "radar": radar_snap,
                "fusion": pipe.evaluate_live_fusion(radar_snap, thermal_stale=thermal_stale, dt_s=0.0),
            }
        return report

    async def _handle_compliance_evaluate(self, request: web.Request) -> web.Response:
        inc_kf = request.query.get("keyframes", "0").strip() in ("1", "true", "yes")
        res = await self._build_compliance_report(request, include_keyframes=inc_kf)
        if isinstance(res, web.Response):
            return res
        return web.json_response(res)

    async def _handle_compliance_report_html(self, request: web.Request) -> web.Response:
        role = request.query.get("role", "all").strip().lower()
        if role not in ("all", "medical_insurance", "insurer_assessor", "service_provider"):
            role = "all"
        res = await self._build_compliance_report(request, include_keyframes=True)
        if isinstance(res, web.Response):
            return res
        html_doc = render_compliance_report_html(res, highlight_role=role)
        return web.Response(text=html_doc, content_type="text/html", charset="utf-8")


def run_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    data_root: Path | None = None,
    device_id: str = "ASH01202",
    source: str = "aliyun_oss",
    ws_base: str = DEFAULT_WS_BASE,
    auto_connect: bool = True,
    viewer_port: int | None = None,
    viewer_host: str = '127.0.0.1',
) -> None:
    if viewer_port is not None and host != '127.0.0.1':
        raise ValueError('Run the private dashboard on 127.0.0.1 when sharing images')
    root = data_root or (Path(__file__).resolve().parents[2] / "data")
    dashboard = ThermalDashboardApp(
        data_root=root,
        default_device_id=device_id,
        default_source=source,
        ws_base=ws_base,
        auto_connect=auto_connect,
    )
    app = dashboard.create_web_app()
    if viewer_port is not None:
        async def serve_viewer(_app):
            runner = web.AppRunner(dashboard.create_viewer_app(), access_log=None)
            await runner.setup()
            try:
                await web.TCPSite(runner, viewer_host, viewer_port).start()
                print(f'Anonymous image viewer on http://{viewer_host}:{viewer_port}/', flush=True)
                yield
            finally:
                await runner.cleanup()

        app.cleanup_ctx.append(serve_viewer)
    print(f"MI1602 Thermal Dev Dashboard running at http://{host}:{port} (device={device_id}, source={source})", flush=True)
    web.run_app(app, host=host, port=port, print=None)
