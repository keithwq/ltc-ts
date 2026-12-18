"""Unit tests for MI1602 SPI protocol parser, recorder, dataset catalog, and wire packer."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_kit.protocol import (
    HEADER_WORDS,
    HEIGHT,
    PIXEL_COUNT,
    SPI_FRAME_BYTES,
    WIDTH,
    analyze_frame_sequence,
    compute_pixel_crc16,
    parse_spi_frame,
)
from thermal_kit.recorder import DatasetCatalog, FrameRecorder, sort_bin_files
from thermal_kit.server import DeviceRegistry, compact_live_analytics, pack_viewer_frame
from thermal_kit.stream_client import ThermalStreamClient


def make_synthetic_frame(fc: int = 1, vdd_mv_10: int = 33000, tdie_c: float = 30.0, base_c: float = 25.0) -> bytes:
    pixels = np.full((HEIGHT, WIDTH), int(round((base_c + 273.15) * 10)), dtype=np.uint16)
    pixels[10, 20] = int(round((36.5 + 273.15) * 10))
    crc = compute_pixel_crc16(pixels)

    hdr = np.zeros(HEADER_WORDS, dtype=np.uint16)
    hdr[0] = fc
    hdr[1] = vdd_mv_10
    hdr[2] = int(round((tdie_c + 273.15) * 100))
    ts = fc * 100
    hdr[3] = ts & 0xFFFF
    hdr[4] = (ts >> 16) & 0xFFFF
    hdr[5] = int(pixels.max())
    hdr[6] = int(pixels.min())
    hdr[7] = crc

    return hdr.astype(">u2").tobytes() + pixels.astype(">u2").tobytes()


class TestThermalKit(unittest.TestCase):
    def test_synthetic_parse_and_crc(self) -> None:
        raw = make_synthetic_frame(fc=42, vdd_mv_10=33275, tdie_c=28.75, base_c=24.0)
        self.assertEqual(len(raw), SPI_FRAME_BYTES)

        frame = parse_spi_frame(raw, verify_crc=True, source_name="TEST")
        self.assertTrue(frame.crc_ok)
        self.assertEqual(frame.header.frame_counter, 42)
        self.assertAlmostEqual(frame.header.vdd_v, 3.3275, places=4)
        self.assertAlmostEqual(frame.header.die_temp_c, 28.75, places=2)
        self.assertEqual(frame.pixels_dk.shape, (HEIGHT, WIDTH))
        self.assertAlmostEqual(float(frame.temp_c[10, 20]), 36.5, places=1)

        # Flip one pixel byte -> CRC must fail
        corrupted = bytearray(raw)
        corrupted[-1] ^= 0xFF
        bad = parse_spi_frame(bytes(corrupted), verify_crc=True)
        self.assertFalse(bad.crc_ok)

    def test_invalid_size_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_spi_frame(b"\x00" * 100)

    def test_real_sample_frame_if_present(self) -> None:
        sample_dir = ROOT / "data" / "samples" / "ASH01202_20261214"
        bins = sorted(sample_dir.rglob("*.bin")) if sample_dir.exists() else []
        if not bins:
            self.skipTest("Extracted ASH01202 sample frames not found")
        frame = parse_spi_frame(bins[0].read_bytes(), verify_crc=True)
        self.assertTrue(frame.crc_ok)
        self.assertGreater(frame.header.vdd_v, 3.1)
        self.assertLess(frame.header.vdd_v, 3.5)

    def test_recorder_and_catalog_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_root = Path(tmp)
            rec = FrameRecorder(data_root / "recordings")
            st = rec.start("ASH01203", label="unit")
            self.assertTrue(st["active"])

            raw_list = [make_synthetic_frame(fc=i, base_c=23.0 + i * 0.2) for i in range(1, 6)]
            for raw in raw_list:
                rec.write_frame(parse_spi_frame(raw))
            done = rec.stop()
            self.assertEqual(done["frame_count"], 5)

            catalog = DatasetCatalog(data_root)
            items = catalog.scan()
            self.assertEqual(len(items), 1)
            ds = catalog.get(items[0]["id"])
            self.assertIsNotNone(ds)
            assert ds is not None
            self.assertEqual(ds.frame_count, 5)
            f0 = ds.get_frame(0)
            self.assertEqual(f0.raw, raw_list[0])
            self.assertTrue(f0.crc_ok)

            report = analyze_frame_sequence([ds.get_frame(i) for i in range(ds.frame_count)])
            self.assertEqual(report["crc_pass_rate_pct"], 100.0)
            self.assertEqual(report["total_frames"], 5)

    def test_sort_bin_files_fixes_random_hash_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            p_late = d / "102609_0001aaaa.bin"
            p_early = d / "102609_ffffbbbb.bin"
            p_late.write_bytes(make_synthetic_frame(fc=105))
            p_early.write_bytes(make_synthetic_frame(fc=96))
            ordered = sort_bin_files([p_late, p_early])
            self.assertEqual([p.name for p in ordered], ["102609_ffffbbbb.bin", "102609_0001aaaa.bin"])

    def test_device_registry_persistence_and_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = DeviceRegistry(root, defaults=["ASH01203", "ASH01202"])
            self.assertEqual(reg.list(), ["ASH01203", "ASH01202"])
            reg.add("ASH01204")
            reg.sync_from_datasets([{"name": "20261214_ASH01205_desk"}])
            # Reload from disk
            reg2 = DeviceRegistry(root, defaults=["ASH01203"])
            self.assertEqual(reg2.list(), ["ASH01203", "ASH01202", "ASH01204", "ASH01205"])

    def test_stream_client_detects_cached_burst_and_stale(self) -> None:
        client = ThermalStreamClient(device_id="ASH01203")
        client._connected = True
        client._connected_at_mono = 100.0
        # 4 cached frames bursting within 50ms of connect -> should NOT produce fake 30+ FPS
        for i in range(4):
            fr = parse_spi_frame(make_synthetic_frame(fc=13426 + i))
            client.record_frame_arrival(fr, now_mono=100.05 + i * 0.015)
        rx_fps, _ = client._compute_rates(now_mono=100.2)
        self.assertEqual(rx_fps, 0.0)
        st, _ = client._stream_state(now_mono=102.0)
        self.assertEqual(st, "stale_cache")

        # Continuous live frames at ~5 FPS -> transitions to live with ~5.0 FPS
        for k in range(6):
            fr = parse_spi_frame(make_synthetic_frame(fc=13440 + k))
            client.record_frame_arrival(fr, now_mono=105.0 + k * 0.2)
        rx_fps_live, _ = client._compute_rates(now_mono=106.1)
        st_live, _ = client._stream_state(now_mono=106.1)
        self.assertEqual(st_live, "live")
        self.assertAlmostEqual(rx_fps_live, 5.0, places=1)

        # After 4s of silence -> drops back to 0.0 FPS and stale_cache
        rx_fps_stale, _ = client._compute_rates(now_mono=110.5)
        st_after, _ = client._stream_state(now_mono=110.5)
        self.assertEqual(rx_fps_stale, 0.0)
        self.assertEqual(st_after, "stale_cache")

    def test_stream_client_queue_lag_and_auto_catchup(self) -> None:
        recording = False
        client = ThermalStreamClient(
            device_id="ASH01202",
            auto_catchup=True,
            max_lag_s=1.8,
            should_defer_catchup=lambda: recording,
        )
        client._connected = True
        client._connected_at_mono = 200.0
        # Simulate slow consumer: sensor advances 0.1s per frame while wall clock advances 0.5s per frame
        for i in range(12):
            fr = parse_spi_frame(make_synthetic_frame(fc=100 + i))  # ts = (100+i)*100ms
            now = 200.4 + i * 0.5
            client.record_frame_arrival(fr, now_mono=now)
        # After 11 intervals: wall +5.5s, sensor +1.1s -> lag = 4.4s >= 1.8s and past 4s cooldown
        self.assertGreater(client._queue_lag_s, 4.0)
        self.assertTrue(client.should_trigger_auto_catchup(now_mono=205.9))

        # Auto-catchup must defer while recording is active
        recording = True
        self.assertFalse(client.should_trigger_auto_catchup(now_mono=205.9))
        recording = False
        client.configure_latency_policy(auto_catchup=False)
        self.assertFalse(client.should_trigger_auto_catchup(now_mono=205.9))

        # Regressive/backward frame (e.g. fc=108 after fc=111) must be rejected; genuine reboot wrap allowed
        older = parse_spi_frame(make_synthetic_frame(fc=108))
        self.assertFalse(client.record_frame_arrival(older, now_mono=206.1))
        self.assertEqual(client.last_frame.header.frame_counter, 111)

    def test_stream_client_adaptive_upstream_pace_prevents_false_handovers(self) -> None:
        client = ThermalStreamClient(device_id="ASH01201", auto_catchup=True, max_lag_s=1.8)
        client._connected = True
        client._connected_at_mono = 300.0

        # Simulate throttled cloud delivering sensor_s at 0.65x real-time (100ms sensor per 154ms wall)
        wall = 300.4
        for i in range(40):
            fr = parse_spi_frame(make_synthetic_frame(fc=100 + i))  # ts = (100+i)*100ms
            client.record_frame_arrival(fr, now_mono=wall)
            wall += 0.154

        # Before calibration, naive 1.0x delta detects drift and triggers ONE probe
        self.assertTrue(client.should_trigger_auto_catchup(now_mono=wall))
        last_ts = client.last_frame.header.timestamp_ms

        # Fresh probe confirms we are already at cloud head (+80ms <= 350ms) -> calibrates pace ~0.65x
        client.apply_verified_live_calibration(now_mono=wall, cur_ts_ms=last_ts, fresh_ts_ms=last_ts + 80)
        self.assertTrue(client._upstream_throttled)
        self.assertAlmostEqual(client._verified_pace, 0.65, delta=0.05)
        self.assertGreaterEqual(client._probe_cooldown_s, 20.0)

        # Continuing at steady 0.65x for another 25s must NOT accumulate false lag or trigger handover
        for i in range(40, 200):
            wall += 0.154
            fr = parse_spi_frame(make_synthetic_frame(fc=100 + i))
            client.record_frame_arrival(fr, now_mono=wall)
        self.assertLess(client._queue_lag_s, 0.5)
        self.assertFalse(client.should_trigger_auto_catchup(now_mono=wall))

        # Genuine local slowdown (0.25x on a 0.65x cloud) MUST still detect lag and trigger catchup!
        for i in range(200, 220):
            wall += 0.40
            fr = parse_spi_frame(make_synthetic_frame(fc=100 + i))
            client.record_frame_arrival(fr, now_mono=wall)
        self.assertGreater(client._queue_lag_s, 1.8)
        self.assertTrue(client.should_trigger_auto_catchup(now_mono=wall))

        # When cloud recovers to 1.0x real-time (100ms sensor per 100ms wall), auto-recovers!
        for i in range(220, 270):
            wall += 0.10
            fr = parse_spi_frame(make_synthetic_frame(fc=100 + i))
            client.record_frame_arrival(fr, now_mono=wall)
        self.assertFalse(client._upstream_throttled)
        self.assertAlmostEqual(client._verified_pace, 1.0, places=2)
        self.assertEqual(client._probe_cooldown_s, client._catchup_cooldown_s)

    def test_compact_live_analytics_slims_payload(self) -> None:
        full = {
            "enabled": True,
            "proc_ms": 4.2,
            "ambient_c": 20.5,
            "person_count": 1,
            "tracks": [
                {
                    "id": 1,
                    "bbox": [10.123, 20.456, 50.789, 90.012],
                    "cx": 30.0,
                    "cy": 55.0,
                    "vx": 1.2,
                    "vy": 0.3,
                    "speed_px_s": 12.34,
                    "head": [28.6, 25.4],
                    "area": 1200,
                    "max_temp_c": 34.56,
                    "p95_temp_c": 33.1,
                    "aspect_ratio": 2.0,
                    "orientation_deg": 88.0,
                    "bed_overlap": 0.123,
                    "confidence": 0.95,
                    "confirmed": True,
                    "occluded": False,
                    "posture": "STANDING",
                    "role": "PATIENT",
                    "fall_state": "NORMAL",
                    "fall_confidence": 0.0,
                    "fall_cues": {"drop": 0.1, "horiz": 0.0},
                    "trail": [[float(i), float(i + 1)] for i in range(40)],
                }
            ],
            "bed": {"state": "NO_BED_ROI"},
            "fall": {"state": "NORMAL"},
            "ltc": {"monitored_s": 10.0, "fake_disability": {"verdict": "CONSISTENT"}},
            "alerts": [],
            "recent_events": [{"event_id": i, "title": "t" * 40, "detail": "d" * 120} for i in range(12)],
            "config": {"bed_roi": None, "mount_mode": "side_angled"},
        }
        full_sz = len(json.dumps(full, separators=(",", ":")).encode("utf-8"))
        slim = compact_live_analytics(full, include_events=False, include_config=False, include_ltc=False)
        slim_sz = len(json.dumps(slim, separators=(",", ":")).encode("utf-8"))
        self.assertLess(slim_sz, full_sz // 3)
        self.assertLess(slim_sz, 700)
        assert slim is not None
        self.assertEqual(len(slim["tracks"][0]["trail"]), 16)
        self.assertNotIn("recent_events", slim)
        self.assertNotIn("config", slim)
        self.assertNotIn("ltc", slim)

    def test_dataset_catalog_list_cached(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_root = Path(tmp)
            rec = FrameRecorder(data_root / "recordings")
            rec.start("ASH01202", label="cache_test")
            rec.write_frame(parse_spi_frame(make_synthetic_frame(fc=1)))
            rec.stop()
            cat = DatasetCatalog(data_root)
            scanned = cat.scan()
            cached = cat.list_cached()
            self.assertEqual(scanned, cached)
            self.assertEqual(len(cached), 1)

    def test_viewer_packet_packing(self) -> None:
        frame = parse_spi_frame(make_synthetic_frame(fc=7))
        pkt = pack_viewer_frame(frame, {"mode": "live", "device_id": "ASH01203"})
        meta_len = struct.unpack_from("<I", pkt, 0)[0]
        meta = json.loads(pkt[4 : 4 + meta_len].decode("utf-8"))
        pix = np.frombuffer(pkt, dtype="<u2", count=PIXEL_COUNT, offset=4 + meta_len).reshape((HEIGHT, WIDTH))
        self.assertEqual(meta["device_id"], "ASH01203")
        self.assertEqual(meta["header"]["frame_counter"], 7)
        self.assertNotIn("has_person_alpha", meta)
        self.assertTrue(np.array_equal(pix, frame.pixels_dk))

        # Packing with optional person alpha matte appends exact 19,200-byte uint8 tail
        alpha = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        alpha[30:80, 50:100] = 255
        pkt2 = pack_viewer_frame(frame, {"mode": "live"}, person_alpha=alpha)
        m2_len = struct.unpack_from("<I", pkt2, 0)[0]
        m2 = json.loads(pkt2[4 : 4 + m2_len].decode("utf-8"))
        self.assertTrue(m2["has_person_alpha"])
        pix2 = np.frombuffer(pkt2, dtype="<u2", count=PIXEL_COUNT, offset=4 + m2_len).reshape((HEIGHT, WIDTH))
        a2 = np.frombuffer(pkt2, dtype=np.uint8, count=PIXEL_COUNT, offset=4 + m2_len + PIXEL_COUNT * 2).reshape((HEIGHT, WIDTH))
        self.assertTrue(np.array_equal(pix2, frame.pixels_dk))
        self.assertTrue(np.array_equal(a2, alpha))


if __name__ == "__main__":
    unittest.main()
