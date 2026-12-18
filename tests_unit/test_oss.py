"""Unit tests for Aliyun OSS client, request signing, XML parsing, and local secret hygiene."""

from __future__ import annotations

import asyncio
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_kit.oss_client import (
    AliyunOSSConfig,
    OSSObjectInfo,
    load_local_env,
    parse_list_objects_v2_xml,
    sign_oss_v1_headers,
)
from thermal_kit.oss_stream import (
    AliyunOSSLiveStreamClient,
    extract_hhmmss,
    parse_oss_iso_utc,
    shift_hhmmss,
)
from thermal_kit.protocol import HEADER_WORDS, PIXEL_COUNT, compute_pixel_crc16


class TestAliyunOSS(unittest.TestCase):
    def test_load_local_env_and_config_host(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env.local").write_text(
                "ALIYUN_OSS_BUCKET=anqiaokj-thermal-data\n"
                "ALIYUN_OSS_ENDPOINT=https://oss-cn-shanghai.aliyuncs.com\n"
                "ALIYUN_OSS_ACCESS_KEY_ID=LTAI_TEST\n"
                "ALIYUN_OSS_ACCESS_KEY_SECRET=SECRET_TEST\n",
                encoding="utf-8",
            )
            env = load_local_env(root)
            self.assertEqual(env["ALIYUN_OSS_BUCKET"], "anqiaokj-thermal-data")
            cfg = AliyunOSSConfig.from_local_env(root)
            self.assertEqual(cfg.host, "anqiaokj-thermal-data.oss-cn-shanghai.aliyuncs.com")
            self.assertTrue(cfg.has_access_key)

    def test_oss_v1_signing_format(self) -> None:
        hdrs = sign_oss_v1_headers(
            method="GET",
            bucket="anqiaokj-thermal-data",
            object_key="20261212/130542_4f3a6cd1.bin",
            access_key_id="LTAI_DEMO",
            access_key_secret="DEMO_SECRET",
            date_gmt="Mon, 14 Dec 2026 07:20:00 GMT",
        )
        self.assertEqual(hdrs["Date"], "Mon, 14 Dec 2026 07:20:00 GMT")
        self.assertTrue(hdrs["Authorization"].startswith("OSS LTAI_DEMO:"))
        self.assertGreater(len(hdrs["Authorization"].split(":", 1)[1]), 16)

    def test_parse_list_objects_v2_xml(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
        <ListBucketResult xmlns="http://doc.oss-cn-shanghai.aliyuncs.com">
          <Name>anqiaokj-thermal-data</Name>
          <IsTruncated>true</IsTruncated>
          <NextContinuationToken>tok123</NextContinuationToken>
          <CommonPrefixes><Prefix>ASH01202/</Prefix></CommonPrefixes>
          <Contents>
            <Key>130542_4f3a6cd1.bin</Key>
            <LastModified>2026-12-12T05:06:29.000Z</LastModified>
            <ETag>"abc123"</ETag>
            <Size>38720</Size>
          </Contents>
        </ListBucketResult>"""
        parsed = parse_list_objects_v2_xml(xml)
        self.assertTrue(parsed["is_truncated"])
        self.assertEqual(parsed["next_continuation_token"], "tok123")
        self.assertEqual(parsed["common_prefixes"], ["ASH01202/"])
        self.assertEqual(len(parsed["objects"]), 1)
        self.assertEqual(parsed["objects"][0].key, "130542_4f3a6cd1.bin")
        self.assertEqual(parsed["objects"][0].size, 38720)

    def test_oss_v1_signing_with_subresource_changes_signature(self) -> None:
        h_plain = sign_oss_v1_headers(
            method="GET",
            bucket="anqiaokj-thermal-data",
            object_key="",
            access_key_id="LTAI_DEMO",
            access_key_secret="DEMO_SECRET",
            date_gmt="Mon, 14 Dec 2026 07:20:00 GMT",
        )
        h_sub = sign_oss_v1_headers(
            method="GET",
            bucket="anqiaokj-thermal-data",
            object_key="",
            access_key_id="LTAI_DEMO",
            access_key_secret="DEMO_SECRET",
            date_gmt="Mon, 14 Dec 2026 07:20:00 GMT",
            subresources={"continuation-token": "tok123"},
        )
        self.assertNotEqual(h_plain["Authorization"], h_sub["Authorization"])

    def test_public_status_masks_key_and_omits_secret(self) -> None:
        cfg = AliyunOSSConfig(
            bucket="anqiaokj-thermal-data",
            endpoint="https://oss-cn-shanghai.aliyuncs.com",
            region="cn-shanghai",
            access_key_id="LTAI0000EXAMPLEKEY123456",
            access_key_secret="SUPER_SECRET_VALUE_DO_NOT_LEAK",
        )
        pub = cfg.public_status()
        self.assertTrue(pub["configured"])
        self.assertEqual(pub["access_key_id_masked"], "LTAI****3456")
        self.assertNotIn("SUPER_SECRET_VALUE_DO_NOT_LEAK", str(pub))

    def test_gitignore_protects_local_env(self) -> None:
        gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn(".env.*", gi)
        self.assertIn("!.env.example", gi)
        self.assertIn("data/oss_cache/", gi)
        self.assertTrue((ROOT / ".env.local").exists())

    def test_oss_live_helpers(self) -> None:
        self.assertEqual(extract_hhmmss("thermal/ASH01202/20261214/143901_f942d2ab.bin"), "143901")
        self.assertEqual(shift_hhmmss("143901", -5), "143856")
        self.assertEqual(shift_hhmmss("000002", -5), "000000")
        self.assertEqual(shift_hhmmss("235958", 10), "235959")
        ts = parse_oss_iso_utc("2026-12-14T07:30:01.000Z")
        self.assertIsNotNone(ts)
        self.assertGreater(ts or 0.0, 1_700_000_000.0)

    def test_oss_live_stream_intra_second_hash_sorting_and_dedup(self) -> None:
        """Verify out-of-order intra-second random hashes are neither skipped nor emitted backwards."""

        def _make_raw(fc: int, ts_ms: int) -> bytes:
            px = np.full(PIXEL_COUNT, 3000, dtype=np.uint16)
            crc = compute_pixel_crc16(px)
            hdr = [0] * HEADER_WORDS
            hdr[0] = fc
            hdr[1] = 33300
            hdr[2] = 30500
            hdr[3] = ts_ms & 0xFFFF
            hdr[4] = (ts_ms >> 16) & 0xFFFF
            hdr[5] = 3000
            hdr[6] = 3000
            hdr[7] = crc
            return struct.pack(f">{HEADER_WORDS}H", *hdr) + px.astype(">u2").tobytes()

        # Lexicographic key order reverses true hardware FC/TS order inside second 143901
        raw_map = {
            "thermal/ASH01202/20261214/143901_00aaaaaa.bin": _make_raw(102, 2000),
            "thermal/ASH01202/20261214/143901_ffbbbbbb.bin": _make_raw(101, 1800),
            "thermal/ASH01202/20261214/143901_00011111.bin": _make_raw(103, 2200),
        }

        class _MockOSS:
            def __init__(self) -> None:
                self.config = AliyunOSSConfig(access_key_id="LTAI_DEMO", access_key_secret="DEMO_SEC")
                self.poll_round = 0

            async def find_latest_hhmm(self, prefix: str, *, session=None):
                return "1439"

            async def list_objects(self, *, prefix="", delimiter="", max_keys=100, continuation_token="", start_after="", session=None):
                self.poll_round += 1
                if self.poll_round == 1:
                    # Poll 1 sees ffbbbbbb (FC 101) and 00aaaaaa (FC 102)
                    keys = [
                        "thermal/ASH01202/20261214/143901_00aaaaaa.bin",
                        "thermal/ASH01202/20261214/143901_ffbbbbbb.bin",
                    ]
                else:
                    # Poll 2 sees a late-arriving smaller-hash key 00011111 (FC 103) inside same second!
                    keys = sorted(raw_map.keys())
                objs = [
                    OSSObjectInfo(key=k, size=len(raw_map[k]), last_modified="2026-12-14T07:30:01.000Z", etag="e")
                    for k in keys
                ]
                return {"objects": objs, "common_prefixes": [], "is_truncated": False, "next_continuation_token": ""}

            async def get_object_bytes(self, key: str, *, session=None) -> bytes:
                return raw_map[key]

        emitted: list[int] = []

        async def _on_frame(fr) -> None:
            emitted.append(fr.header.frame_counter)

        async def _run() -> None:
            mock_oss = _MockOSS()
            client = AliyunOSSLiveStreamClient(
                device_id="ASH01202",
                oss_client=mock_oss,  # type: ignore[arg-type]
                on_frame=_on_frame,
                active_poll_s=0.15,
            )
            client._active_date = client._today_cst()
            client._day_prefix = f"thermal/ASH01202/{client._active_date}/"
            client._connected = True
            await client._poll_once(None)  # type: ignore[arg-type]
            await client._poll_once(None)  # type: ignore[arg-type]
            st = client.status()
            self.assertEqual(st["source"], "aliyun_oss")
            self.assertEqual(st["frames_received"], 3)

        asyncio.run(_run())
        # Must emit strictly sorted by hardware (ts, fc): 101 -> 102 -> 103, despite random hashes!
        self.assertEqual(emitted, [101, 102, 103])

    def test_oss_live_producer_consumer_smooth_pacing(self) -> None:
        """Verify decoupled producer/consumer smoothly paces burst arrivals without long gaps."""
        import time

        def _make_raw(fc: int, ts_ms: int) -> bytes:
            px = np.full(PIXEL_COUNT, 3000, dtype=np.uint16)
            crc = compute_pixel_crc16(px)
            hdr = [0] * HEADER_WORDS
            hdr[0] = fc
            hdr[1] = 33300
            hdr[2] = 30500
            hdr[3] = ts_ms & 0xFFFF
            hdr[4] = (ts_ms >> 16) & 0xFFFF
            hdr[5] = 3000
            hdr[6] = 3000
            hdr[7] = crc
            return struct.pack(f">{HEADER_WORDS}H", *hdr) + px.astype(">u2").tobytes()

        emitted: list[tuple[int, float]] = []

        async def _on_frame(fr) -> None:
            emitted.append((fr.header.frame_counter, time.monotonic()))

        async def _run() -> None:
            from thermal_kit.protocol import parse_spi_frame

            client = AliyunOSSLiveStreamClient(device_id="ASH01202", on_frame=_on_frame)
            client._stop_event.clear()
            client._consumer_task = asyncio.create_task(client._consumer_loop())
            try:
                # Feed 5 frames at once (simulating an OSS upload burst at 86ms hardware cadence)
                batch = [
                    (
                        OSSObjectInfo(key=f"thermal/ASH01202/20261214/161000_{i:08x}.bin", size=38720, last_modified="2026-12-14T08:10:00.000Z", etag="e"),
                        parse_spi_frame(_make_raw(200 + i, 5000 + i * 86), verify_crc=True),
                    )
                    for i in range(5)
                ]
                client._enqueue_batch(batch)
                # Wait up to 1.0s for all 5 frames to pace out smoothly
                for _ in range(50):
                    if len(emitted) >= 5:
                        break
                    await asyncio.sleep(0.02)
            finally:
                client._stop_event.set()
                client._emit_event.set()
                if client._consumer_task:
                    client._consumer_task.cancel()
                    try:
                        await client._consumer_task
                    except asyncio.CancelledError:
                        pass

        asyncio.run(_run())
        self.assertEqual([fc for fc, _ in emitted], [200, 201, 202, 203, 204])
        dts_ms = [(emitted[i][1] - emitted[i - 1][1]) * 1000.0 for i in range(1, len(emitted))]
        # Each gap should be paced smoothly (~55..155ms), never clumped at 0ms or stalled >200ms
        self.assertGreater(min(dts_ms), 45.0)
        self.assertLess(max(dts_ms), 180.0)

    def test_oss_live_straggler_timeout_does_not_block_batch(self) -> None:
        """One hanging OSS GET must be cancelled at batch budget instead of stalling for 15s."""
        import time

        def _make_raw(fc: int, ts_ms: int) -> bytes:
            px = np.full(PIXEL_COUNT, 3000, dtype=np.uint16)
            crc = compute_pixel_crc16(px)
            hdr = [0] * HEADER_WORDS
            hdr[0] = fc
            hdr[1] = 33300
            hdr[2] = 30500
            hdr[3] = ts_ms & 0xFFFF
            hdr[4] = (ts_ms >> 16) & 0xFFFF
            hdr[5] = 3000
            hdr[6] = 3000
            hdr[7] = crc
            return struct.pack(f">{HEADER_WORDS}H", *hdr) + px.astype(">u2").tobytes()

        class _HangingOSS:
            config = AliyunOSSConfig(access_key_id="LTAI_DEMO", access_key_secret="DEMO_SEC")

            async def get_object_bytes(self, key: str, *, session=None) -> bytes:
                if "hang" in key:
                    await asyncio.sleep(10.0)
                idx = int(key.rsplit("_", 1)[-1].split(".")[0])
                return _make_raw(100 + idx, 1000 + idx * 86)

        objs = [
            OSSObjectInfo(key="thermal/ASH01202/20261215/160000_00000001.bin", size=38720, last_modified="2026-12-15T08:00:00.000Z", etag="e"),
            OSSObjectInfo(key="thermal/ASH01202/20261215/160000_hang0002.bin", size=38720, last_modified="2026-12-15T08:00:00.000Z", etag="e"),
            OSSObjectInfo(key="thermal/ASH01202/20261215/160000_00000003.bin", size=38720, last_modified="2026-12-15T08:00:00.000Z", etag="e"),
        ]

        async def _run():
            client = AliyunOSSLiveStreamClient(device_id="ASH01202", oss_client=_HangingOSS())  # type: ignore[arg-type]
            t0 = time.monotonic()
            batch = await client._download_and_sort_batch(objs, None, batch_budget_s=0.25)
            elapsed = time.monotonic() - t0
            return batch, elapsed, client.status()

        batch, elapsed, st = asyncio.run(_run())
        self.assertLess(elapsed, 0.8)
        self.assertEqual([fr.header.frame_counter for _, fr in batch], [101, 103])
        self.assertEqual(st["timeout_drops"], 1)

    def test_oss_live_max_lag_trim_and_recording_fast_drain(self) -> None:
        """Verify max_lag_s trims stale low-FPS spans, while recording drains backlog fast without drops."""
        import time

        def _make_raw(fc: int, ts_ms: int) -> bytes:
            px = np.full(PIXEL_COUNT, 3000, dtype=np.uint16)
            crc = compute_pixel_crc16(px)
            hdr = [0] * HEADER_WORDS
            hdr[0] = fc
            hdr[1] = 33300
            hdr[2] = 30500
            hdr[3] = ts_ms & 0xFFFF
            hdr[4] = (ts_ms >> 16) & 0xFFFF
            hdr[5] = 3000
            hdr[6] = 3000
            hdr[7] = crc
            return struct.pack(f">{HEADER_WORDS}H", *hdr) + px.astype(">u2").tobytes()

        # 1. Low-FPS span (5 frames over 12 seconds) with max_lag_s=1.8 must trim old frames before download
        client = AliyunOSSLiveStreamClient(device_id="ASH01202", max_lag_s=1.8)
        span_objs = [
            OSSObjectInfo(
                key=f"thermal/ASH01202/20261215/1600{i * 3:02d}_0000000{i}.bin",
                size=38720,
                last_modified=f"2026-12-15T08:00:{i * 3:02d}.000Z",
                etag="e",
            )
            for i in range(5)
        ]
        trimmed = client._trim_objs_for_live_catchup(span_objs)
        self.assertEqual(len(trimmed), 2)
        self.assertEqual(trimmed[-1].key, span_objs[-1].key)

        # 2. Recording mode (defer=True) must preserve all 20 burst frames AND flush backlog quickly (<0.5s)
        from thermal_kit.protocol import parse_spi_frame

        emitted: list[int] = []

        async def _on_frame(fr) -> None:
            emitted.append(fr.header.frame_counter)

        async def _run_rec_drain() -> float:
            rec_client = AliyunOSSLiveStreamClient(
                device_id="ASH01202",
                on_frame=_on_frame,
                should_defer_catchup=lambda: True,
            )
            rec_client._stop_event.clear()
            rec_client._consumer_task = asyncio.create_task(rec_client._consumer_loop())
            try:
                batch = [
                    (
                        OSSObjectInfo(key=f"thermal/ASH01202/20261215/160100_{i:08x}.bin", size=38720, last_modified="2026-12-15T08:01:00.000Z", etag="e"),
                        parse_spi_frame(_make_raw(300 + i, 10000 + i * 86), verify_crc=True),
                    )
                    for i in range(20)
                ]
                t0 = time.monotonic()
                rec_client._enqueue_batch(batch)
                for _ in range(80):
                    if len(emitted) >= 20:
                        break
                    await asyncio.sleep(0.01)
                return time.monotonic() - t0
            finally:
                rec_client._stop_event.set()
                rec_client._emit_event.set()
                if rec_client._consumer_task:
                    rec_client._consumer_task.cancel()
                    try:
                        await rec_client._consumer_task
                    except asyncio.CancelledError:
                        pass

        drain_s = asyncio.run(_run_rec_drain())
        self.assertEqual(len(emitted), 20)
        self.assertEqual(emitted, list(range(300, 320)))
        self.assertLess(drain_s, 0.7)

    def test_oss_clock_skew_compensation_and_fast_bootstrap(self) -> None:
        """Verify OSS HTTP Date clock-skew compensation prevents false stale age, and fast bootstrap uses 1 RTT."""
        import time
        from datetime import datetime, timezone

        class _ClockSkewOSS:
            def __init__(self) -> None:
                self.config = AliyunOSSConfig(access_key_id="LTAI_DEMO", access_key_secret="DEMO_SEC")
                # Host clock is 30s ahead of OSS server clock
                self.last_server_clock_offset_s = -30.0
                self.list_calls = 0
                self.find_calls = 0

            async def find_latest_hhmm(self, prefix: str, *, session=None):
                self.find_calls += 1
                return "1600"

            async def list_objects(self, *, prefix="", delimiter="", max_keys=100, continuation_token="", start_after="", session=None):
                self.list_calls += 1
                oss_now_iso = datetime.fromtimestamp(time.time() - 30.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
                return {
                    "objects": [
                        OSSObjectInfo(key=f"{prefix}160001_00000001.bin", size=38720, last_modified=oss_now_iso, etag="e"),
                    ],
                    "common_prefixes": [],
                    "is_truncated": False,
                    "next_continuation_token": "",
                }

            async def get_object_bytes(self, key: str, *, session=None) -> bytes:
                px = np.full(PIXEL_COUNT, 3000, dtype=np.uint16)
                crc = compute_pixel_crc16(px)
                hdr = [0] * HEADER_WORDS
                hdr[0] = 500
                hdr[1] = 33300
                hdr[2] = 30500
                hdr[3] = 5000
                hdr[5] = 3000
                hdr[6] = 3000
                hdr[7] = crc
                return struct.pack(f">{HEADER_WORDS}H", *hdr) + px.astype(">u2").tobytes()

        async def _run():
            mock = _ClockSkewOSS()
            client = AliyunOSSLiveStreamClient(device_id="ASH01202", oss_client=mock)  # type: ignore[arg-type]
            await client._bootstrap_tail(None)
            return mock, client.status()

        mock, st = asyncio.run(_run())
        self.assertEqual(mock.list_calls, 1)
        self.assertEqual(mock.find_calls, 0)
        self.assertIsNotNone(st["oss_age_s"])
        self.assertLess(st["oss_age_s"], 2.5)
        self.assertEqual(st["oss_clock_offset_s"], -30.0)


if __name__ == "__main__":
    unittest.main()
