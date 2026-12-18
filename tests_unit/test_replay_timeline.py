"""Unit & integration tests for wall-clock replay seeking, OSS day periods scanning, and timeline APIs."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_kit.analytics.simulator import DEFAULT_SCENARIO_BED, SimPerson, encode_spi_frame, render_synthetic_temp_frame
from thermal_kit.oss_client import AliyunOSSClient, AliyunOSSConfig, OSSObjectInfo
from thermal_kit.protocol import SPI_FRAME_BYTES
from thermal_kit.recorder import (
    DatasetCatalog,
    OfflineDataset,
    format_hhmmss,
    hhmmss_to_seconds,
    normalize_hhmmss_input,
    parse_dataset_origin,
    parse_filename_hhmmss,
)
from thermal_kit.server import ThermalDashboardApp


def _make_dummy_frame_bytes(fc: int = 1, ts_ms: int = 200) -> bytes:
    px = np.full((120, 160), 21.0, dtype=np.float32)
    return encode_spi_frame(px, frame_counter=fc, timestamp_ms=ts_ms)


def _write_bin(dir_path: Path, name: str, fc: int = 1, ts_ms: int = 200) -> Path:
    dir_path.mkdir(parents=True, exist_ok=True)
    p = dir_path / name
    p.write_bytes(_make_dummy_frame_bytes(fc=fc, ts_ms=ts_ms))
    return p


class TestRecorderTimelineHelpers(unittest.TestCase):
    def test_time_parsing_and_normalization(self) -> None:
        self.assertEqual(parse_filename_hhmmss("142315_39816fcd.bin"), "142315")
        self.assertEqual(parse_filename_hhmmss("000000_000001_fc00001.bin"), "000000")
        self.assertEqual(parse_filename_hhmmss("250000_bad.bin"), "")
        self.assertEqual(parse_filename_hhmmss("notes.bin"), "")

        self.assertEqual(format_hhmmss("142315"), "14:23:15")
        self.assertEqual(format_hhmmss("240000"), "")
        self.assertEqual(hhmmss_to_seconds("010203"), 3723)
        self.assertIsNone(hhmmss_to_seconds("126000"))

        self.assertEqual(normalize_hhmmss_input("14:23:15"), "142315")
        self.assertEqual(normalize_hhmmss_input("9:05"), "090500")
        self.assertEqual(normalize_hhmmss_input("9:05", pad_seconds=False), "0905")
        self.assertEqual(normalize_hhmmss_input("1423", pad_seconds=True), "142300")
        self.assertEqual(normalize_hhmmss_input("1423", pad_seconds=False), "1423")
        self.assertEqual(normalize_hhmmss_input("142315"), "142315")
        for bad in ("", "24:00", "12:60", "123", "14ab", "99:99:99"):
            self.assertIsNone(normalize_hhmmss_input(bad))

    def test_parse_dataset_origin(self) -> None:
        self.assertEqual(
            parse_dataset_origin("oss_cache", "OSS_ASH01202_20261216_from142000_300"),
            ("ASH01202", "20261216"),
        )
        self.assertEqual(
            parse_dataset_origin("recordings", "20261216_142000_ASH01203_bedcheck"),
            ("ASH01203", "20261216"),
        )
        self.assertEqual(parse_dataset_origin("samples", "sim_ltc_fall_emergency"), ("", ""))

    def test_find_nearest_frame_index_same_second_gap_and_midnight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "OSS_ASH01202_20261216_from142000_300"
            f0 = _write_bin(d, "142000_0001.bin", fc=1, ts_ms=100)
            f1 = _write_bin(d, "142005_0002.bin", fc=2, ts_ms=5100)
            f2 = _write_bin(d, "142005_0003.bin", fc=3, ts_ms=5200)
            f3 = _write_bin(d, "142010_0004.bin", fc=4, ts_ms=10100)
            ds = OfflineDataset("oss_cache/OSS_ASH01202_20261216_from142000_300", d.name, "oss_cache", d, [f0, f1, f2, f3])

            # Same-second tie hits the chronologically earliest frame (index 1)
            s_exact = ds.find_nearest_frame_index("14:20:05")
            self.assertEqual(s_exact["index"], 1)
            self.assertEqual(s_exact["matched_hhmmss"], "142005")
            self.assertEqual(s_exact["delta_s"], 0)
            self.assertTrue(s_exact["in_range"])

            # Out-of-bounds query flags in_range=False and clamps to nearest boundary
            s_after = ds.find_nearest_frame_index("15:00:00")
            self.assertFalse(s_after["in_range"])
            self.assertEqual(s_after["index"], 3)

            with self.assertRaises(ValueError):
                ds.find_nearest_frame_index("bad-time")

            # Sparse gap (>20s to nearest frame inside bounds) sets in_range=False
            d_gap = Path(tmp) / "gap"
            g0 = _write_bin(d_gap, "140000_a.bin")
            g1 = _write_bin(d_gap, "140200_b.bin")
            ds_gap = OfflineDataset("oss_cache/gap", "gap", "oss_cache", d_gap, [g0, g1])
            s_gap = ds_gap.find_nearest_frame_index("14:01:00")
            self.assertFalse(s_gap["in_range"])
            self.assertEqual(s_gap["delta_s"], 60)

            # Midnight wraparound
            d_mid = Path(tmp) / "midnight"
            m0 = _write_bin(d_mid, "235955_a.bin")
            m1 = _write_bin(d_mid, "000005_b.bin")
            ds_mid = OfflineDataset("recordings/midnight", "midnight", "recordings", d_mid, [m0, m1])
            s_mid = ds_mid.find_nearest_frame_index("00:00:02")
            self.assertTrue(s_mid["in_range"])
            self.assertEqual(s_mid["index"], 1)
            self.assertEqual(s_mid["delta_s"], 3)


class TestOSSDayPeriodScan(unittest.IsolatedAsyncioTestCase):
    async def test_scan_day_periods_midnight_gaps_and_binary_tail(self) -> None:
        prefix = "thermal/ASH01202/20261216/"
        # Sorted object keys mimicking Aliyun OSS B-tree
        keys = [
            f"{prefix}000000_a1.bin",
            f"{prefix}000520_a2.bin",
            f"{prefix}001245_a3.bin",
            f"{prefix}140510_b1.bin",
            f"{prefix}142950_b2.bin",
            f"{prefix}143015_b3.bin",
            f"{prefix}145340_b4.bin",
            f"{prefix}235812_c1.bin",
            f"{prefix}manifest.json",
        ]
        objs = [OSSObjectInfo(key=k, size=SPI_FRAME_BYTES, last_modified="", etag="") for k in keys]

        client = AliyunOSSClient(
            AliyunOSSConfig(access_key_id="LTAI_DEMO", access_key_secret="SECRET_DEMO")
        )

        async def _mock_list_objects(
            *,
            prefix: str = "",
            delimiter: str = "",
            max_keys: int = 100,
            continuation_token: str = "",
            start_after: str = "",
            session: Any = None,
            timeout: Any = None,
        ) -> dict[str, Any]:
            matched = [o for o in objs if o.key.startswith(prefix) and o.key > start_after]
            sliced = matched[:max_keys]
            return {
                "objects": sliced,
                "common_prefixes": [],
                "is_truncated": len(matched) > max_keys,
                "next_continuation_token": "",
            }

        client.list_objects = _mock_list_objects  # type: ignore[method-assign]

        res = await client.scan_day_periods(prefix)
        self.assertEqual(res["total_slots"], 48)
        self.assertEqual(res["active_slots"], 4)
        self.assertEqual(res["first_hhmmss"], "000000")
        self.assertEqual(res["latest_hhmm"], "2358")
        self.assertEqual(len(res["periods"]), 3)

        p0, p1, p2 = res["periods"]
        self.assertEqual((p0["first_hhmmss"], p0["end_hhmm"]), ("000000", "0012"))
        self.assertEqual((p1["first_hhmmss"], p1["end_hhmm"]), ("140510", "1453"))
        self.assertEqual((p2["first_hhmmss"], p2["end_hhmm"]), ("235812", "2358"))


class TestReplayTimelineServerRoutes(unittest.IsolatedAsyncioTestCase):
    async def test_timeline_frame_meta_audit_periods_and_around_time_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "oss_cache" / "OSS_ASH01202_20261216_from142000_300"
            rng = np.random.default_rng(42)
            # Generate 20 frames (1s apart in filename 14:20:00..14:20:19) with a bed exit so audit emits an event
            for i in range(20):
                ps = [SimPerson(cx=44.0, cy=82.0, posture="lying_h", blanket_cover=True)] if i < 6 else [
                    SimPerson(cx=115.0, cy=72.0, posture="standing")
                ]
                img = render_synthetic_temp_frame(ps, bed_roi=DEFAULT_SCENARIO_BED, rng=rng)
                raw = encode_spi_frame(img, frame_counter=i + 1, timestamp_ms=(i + 1) * 500)
                ds_dir.mkdir(parents=True, exist_ok=True)
                (ds_dir / f"1420{i:02d}_{i:04d}.bin").write_bytes(raw)

            app = ThermalDashboardApp(data_root=root, auto_connect=False)
            app.oss.config = AliyunOSSConfig(
                bucket="anqiaokj-thermal-data",
                endpoint="https://oss-cn-shanghai.aliyuncs.com",
                region="cn-shanghai",
                access_key_id="LTAI_TEST",
                access_key_secret="SECRET_TEST",
            )

            period_calls = 0

            async def _mock_scan_periods(prefix: str, **kwargs) -> dict[str, Any]:
                nonlocal period_calls
                period_calls += 1
                return {
                    "prefix": prefix,
                    "slot_minutes": 30,
                    "active_slots": 1,
                    "total_slots": 48,
                    "first_hhmmss": "142000",
                    "latest_hhmm": "1425",
                    "periods": [
                        {
                            "start_slot": 28,
                            "end_slot": 28,
                            "start_hhmm": "1420",
                            "end_hhmm": "1425",
                            "first_hhmmss": "142000",
                            "last_hhmmss": "142510",
                            "start_time": "14:20:00",
                            "end_time": "14:25",
                            "label": "14:20~14:25",
                        }
                    ],
                    "slots": [{"index": i, "start_hhmm": f"{i//2:02d}{(i%2)*30:02d}", "end_hhmm": "2400", "start_time": "00:00", "active": i == 28, "first_hhmmss": "142000" if i == 28 else ""} for i in range(48)],
                    "elapsed_ms": 12.3,
                }

            sync_calls: list[dict[str, Any]] = []

            async def _mock_sync_prefix(
                *,
                prefix: str = "",
                dest_dir: Path,
                max_files: int = 300,
                start_after: str = "",
                tail_latest: bool = False,
                concurrency: int = 12,
            ) -> dict[str, Any]:
                sync_calls.append({
                    "prefix": prefix,
                    "dest_dir": dest_dir,
                    "max_files": max_files,
                    "start_after": start_after,
                    "tail_latest": tail_latest,
                })
                dest_dir.mkdir(parents=True, exist_ok=True)
                # Populate 25 frames starting at 14:20:05 .. 14:20:29 -> target 14:20:15 sits at index 10!
                for sec in range(5, 30):
                    raw = _make_dummy_frame_bytes(fc=sec, ts_ms=sec * 1000)
                    (dest_dir / f"1420{sec:02d}_mock{sec:02d}.bin").write_bytes(raw)
                return {
                    "bucket": "anqiaokj-thermal-data",
                    "prefix": prefix,
                    "dest_dir": str(dest_dir),
                    "matched": 25,
                    "downloaded": 25,
                    "skipped_existing": 0,
                    "failed": 0,
                    "first_key": f"{prefix}142005_mock05.bin",
                    "last_key": f"{prefix}142029_mock29.bin",
                    "elapsed_ms": 45.0,
                }

            app.oss.scan_day_periods = _mock_scan_periods  # type: ignore[method-assign]
            app.oss.sync_prefix_to_local = _mock_sync_prefix  # type: ignore[method-assign]

            async with TestClient(TestServer(app.create_web_app())) as client:
                ds_id = "oss_cache/OSS_ASH01202_20261216_from142000_300"

                # 1. Dataset summary includes device, date, first_time, last_time
                r_ds = await client.get("/api/datasets")
                self.assertEqual(r_ds.status, 200)
                ds_list = (await r_ds.json())["datasets"]
                self.assertEqual(ds_list[0]["device_id"], "ASH01202")
                self.assertEqual(ds_list[0]["date"], "20261216")
                self.assertEqual(ds_list[0]["first_time"], "14:20:00")
                self.assertEqual(ds_list[0]["last_time"], "14:20:19")

                # 2. Timeline endpoint & seek
                r_tl = await client.get(f"/api/datasets/timeline?id={ds_id}&target=14:20:12")
                self.assertEqual(r_tl.status, 200)
                tl = await r_tl.json()
                self.assertEqual(len(tl["times"]), 20)
                self.assertEqual(tl["seek"]["index"], 12)
                self.assertTrue(tl["seek"]["in_range"])
                self.assertEqual(tl["seek"]["matched_time"], "14:20:12")

                r_bad = await client.get(f"/api/datasets/timeline?id={ds_id}&target=99:99:99")
                self.assertEqual(r_bad.status, 400)

                # 3. Frame binary packet metadata includes hhmmss & wall_time
                r_fr = await client.get(f"/api/datasets/frame?id={ds_id}&index=5")
                self.assertEqual(r_fr.status, 200)
                buf = await r_fr.read()
                meta_len = struct.unpack("<I", buf[:4])[0]
                import json as _json
                meta = _json.loads(buf[4 : 4 + meta_len].decode("utf-8"))
                self.assertEqual(meta["hhmmss"], "142005")
                self.assertEqual(meta["wall_time"], "14:20:05")
                self.assertEqual(meta["dataset_device_id"], "ASH01202")
                self.assertEqual(meta["dataset_date"], "20261216")

                # 4. Audit events carry wall_time & hhmmss
                r_au = await client.get(f"/api/datasets/audit?id={ds_id}")
                self.assertEqual(r_au.status, 200)
                au = await r_au.json()
                for ev in au["events"]:
                    self.assertIn("wall_time", ev)
                    self.assertIn("hhmmss", ev)

                # 5. OSS periods endpoint & caching
                r_p1 = await client.get("/api/oss/periods?device_id=ASH01202&date=20261216")
                self.assertEqual(r_p1.status, 200)
                p1 = await r_p1.json()
                self.assertFalse(p1["cached"])
                self.assertEqual(p1["periods"][0]["label"], "14:20~14:25")

                r_p2 = await client.get("/api/oss/periods?device_id=ASH01202&date=20261216")
                p2 = await r_p2.json()
                self.assertTrue(p2["cached"])
                self.assertEqual(period_calls, 1)

                r_p3 = await client.get("/api/oss/periods?device_id=ASH01202&date=20261216&force=1")
                p3 = await r_p3.json()
                self.assertFalse(p3["cached"])
                self.assertEqual(period_calls, 2)

                # 6. OSS around_time sync shifts back by lead_s and lands straight on target index 10
                r_sync = await client.post(
                    "/api/oss/sync",
                    json={
                        "device_id": "ASH01202",
                        "date": "20261216",
                        "mode": "around_time",
                        "target_hhmmss": "14:20:15",
                        "lead_s": 10,
                        "max_files": 300,
                    },
                )
                self.assertEqual(r_sync.status, 200)
                sync_res = await r_sync.json()
                self.assertEqual(sync_calls[0]["start_after"], "thermal/ASH01202/20261216/142005")
                self.assertFalse(sync_calls[0]["tail_latest"])
                self.assertEqual(sync_res["dataset_id"], "oss_cache/OSS_ASH01202_20261216_at142015_300")
                self.assertEqual(sync_res["initial_frame_index"], 10)
                self.assertEqual(sync_res["matched_hhmmss"], "142015")
                self.assertEqual(sync_res["matched_time"], "14:20:15")
                self.assertEqual(sync_res["match_delta_s"], 0)
                self.assertTrue(sync_res["in_range"])


if __name__ == "__main__":
    unittest.main()
