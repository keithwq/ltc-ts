"""Unit & API tests for BedROI polygon area/source and pure-NumPy auto-bed calibration."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from aiohttp.test_utils import AioHTTPTestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_kit.analytics.bed_calibrator import (
    AutoBedAccumulator,
    BedCalibrationResult,
    LiveBedCalibrationSession,
    auto_detect_bed_from_frames,
)
from thermal_kit.analytics.config import AnalyticsConfig, BedROI
from thermal_kit.analytics.simulator import (
    DEFAULT_SCENARIO_BED,
    SimPerson,
    encode_spi_frame,
    generate_scenario_frames,
    materialize_scenario_dataset,
    render_synthetic_temp_frame,
)
from thermal_kit.protocol import HEIGHT, WIDTH, parse_spi_frame
from thermal_kit.radar_client import RadarConfig, RadarVitalsPoller
from thermal_kit.server import ThermalDashboardApp


def _make_rotated_mask(cx: float, cy: float, half_len: float, half_wid: float, angle_deg: float) -> np.ndarray:
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    rad = np.deg2rad(angle_deg)
    ca, sa = float(np.cos(rad)), float(np.sin(rad))
    dx = xx.astype(np.float32) - float(cx)
    dy = yy.astype(np.float32) - float(cy)
    u = dx * ca + dy * sa
    v = -dx * sa + dy * ca
    return (np.abs(u) <= half_len) & (np.abs(v) <= half_wid)


def _track_from_mask(
    mask: np.ndarray,
    *,
    track_id: int = 1,
    speed_px_s: float = 0.5,
    aspect_ratio: float | None = None,
    orientation_deg: float = 80.0,
    max_temp_c: float = 33.5,
) -> dict:
    ys, xs = np.where(mask)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    if aspect_ratio is None:
        aspect_ratio = (x1 - x0 + 1) / float(max(1, y1 - y0 + 1))
    return {
        "id": track_id,
        "bbox": [x0, y0, x1, y1],
        "cx": float(xs.mean()),
        "cy": float(ys.mean()),
        "area": int(mask.sum()),
        "speed_px_s": speed_px_s,
        "aspect_ratio": aspect_ratio,
        "orientation_deg": orientation_deg,
        "max_temp_c": max_temp_c,
    }


def _temp_from_mask(mask: np.ndarray, ambient_c: float = 20.0, body_c: float = 32.0) -> np.ndarray:
    img = np.full((HEIGHT, WIDTH), ambient_c, dtype=np.float32)
    img[mask] = body_c
    return img


class TestBedROIPolygonAndSource(unittest.TestCase):
    def test_bed_roi_polygon_exact_area_vs_aabb(self) -> None:
        # Diagonal diamond inside (20,20)-(100,100): AABB is 81*81=6561, true polygon is ~half
        diamond = BedROI(20, 20, 100, 100, polygon=[(60, 20), (100, 60), (60, 100), (20, 60)])
        self.assertGreaterEqual(diamond.area, 3000)
        self.assertLessEqual(diamond.area, 3400)
        self.assertEqual(diamond.area, int(diamond.build_mask().sum()))

    def test_bed_roi_source_sparse_serialization_and_normalization(self) -> None:
        manual = BedROI(15, 50, 80, 110)
        self.assertEqual(manual.to_dict(), {"x0": 15, "y0": 50, "x1": 80, "y1": 110})

        auto = BedROI(
            15,
            50,
            80,
            110,
            polygon=[(20, 50), (80, 55), (75, 110), (15, 105)],
            source="auto_replay",
        )
        d = auto.to_dict()
        self.assertEqual(d["source"], "auto_replay")
        self.assertEqual(len(d["polygon"]), 4)

        reloaded = BedROI.from_dict(d)
        self.assertIsNotNone(reloaded)
        assert reloaded is not None
        self.assertEqual(reloaded.source, "auto_replay")

        unknown = BedROI.from_dict({"x0": 10, "y0": 10, "x1": 50, "y1": 50, "source": "bogus"})
        self.assertIsNotNone(unknown)
        assert unknown is not None
        self.assertEqual(unknown.source, "manual")

    def test_bed_roi_rejects_degenerate_collinear_or_tiny_polygon(self) -> None:
        # Collinear points have AABB >= 4x4 but 0 rasterized interior pixels
        self.assertIsNone(BedROI.from_dict({"polygon": [[10, 10], [50, 50], [90, 90]]}))
        # Tiny bow-tie / sub-16px polygon
        self.assertIsNone(BedROI.from_dict({"polygon": [[10, 10], [12, 10], [10, 12], [12, 12]]}))


class TestAutoBedCalibrationEngine(unittest.TestCase):
    def test_accumulator_fits_horizontal_and_35deg_tilted_bed(self) -> None:
        # 1. Horizontal bed: snaps near-axis angle to 0/90 and returns valid 8%..85% BedROI
        acc_h = AutoBedAccumulator(mount_mode="top_down", source="auto_live")
        h_mask = _make_rotated_mask(70.0, 62.0, half_len=24.0, half_wid=10.0, angle_deg=3.0)
        h_temp = _temp_from_mask(h_mask)
        h_tr = _track_from_mask(h_mask, speed_px_s=0.4, orientation_deg=88.0)
        for _ in range(15):
            acc_h.observe(h_temp, h_mask, [h_tr], person_count=1, ambient_c=20.0, dt_s=0.2)
        res_h = acc_h.solve()
        self.assertIsInstance(res_h, BedCalibrationResult)
        self.assertTrue(res_h.ok)
        self.assertEqual(res_h.status, "READY")
        self.assertIsNotNone(res_h.bed_roi)
        assert res_h.bed_roi is not None
        self.assertEqual(res_h.bed_roi.source, "auto_live")
        self.assertGreaterEqual(res_h.bed_area_pct, 8.0)
        self.assertLessEqual(res_h.bed_area_pct, 85.0)
        self.assertAlmostEqual(abs(res_h.angle_deg) % 90.0, 0.0, delta=1e-3)
        bed_m_h = res_h.bed_roi.build_mask()
        self.assertGreaterEqual(float((bed_m_h & h_mask).sum()) / float(h_mask.sum()), 0.95)

        # 2. 35-degree oblique bed: polygon tilted ~35 deg and tighter than AABB
        acc_t = AutoBedAccumulator(mount_mode="top_down", source="auto_replay")
        t_mask = _make_rotated_mask(82.0, 62.0, half_len=26.0, half_wid=11.0, angle_deg=35.0)
        t_temp = _temp_from_mask(t_mask)
        t_tr = _track_from_mask(t_mask, speed_px_s=0.3, orientation_deg=55.0)
        for _ in range(15):
            acc_t.observe(t_temp, t_mask, [t_tr], person_count=1, ambient_c=20.0, dt_s=0.2)
        res_t = acc_t.solve()
        self.assertTrue(res_t.ok)
        self.assertIsNotNone(res_t.bed_roi)
        assert res_t.bed_roi is not None
        self.assertTrue(res_t.bed_roi.has_polygon)
        self.assertEqual(len(res_t.bed_roi.polygon or []), 4)
        self.assertGreater(abs(res_t.angle_deg), 20.0)
        self.assertLess(res_t.bed_roi.area, res_t.bed_roi.width * res_t.bed_roi.height)
        bed_m_t = res_t.bed_roi.build_mask()
        self.assertGreaterEqual(float((bed_m_t & t_mask).sum()) / float(t_mask.sum()), 0.90)

    def test_accumulator_filters_multi_person_high_speed_and_camera_handling(self) -> None:
        acc = AutoBedAccumulator(mount_mode="side_angled", source="auto_live")
        m = _make_rotated_mask(60.0, 70.0, half_len=20.0, half_wid=9.0, angle_deg=0.0)
        t_img = _temp_from_mask(m)
        tr_slow = _track_from_mask(m, speed_px_s=0.5)
        tr_fast = _track_from_mask(m, speed_px_s=20.0)

        for _ in range(20):
            acc.observe(t_img, m, [tr_slow, tr_slow], person_count=2, ambient_c=20.0, dt_s=0.2)
        for _ in range(20):
            acc.observe(t_img, m, [tr_fast], person_count=1, ambient_c=20.0, dt_s=0.2)
        for _ in range(10):
            acc.observe(
                t_img, m, [tr_slow], person_count=1, ambient_c=20.0, camera_handling_rejected=True, dt_s=0.2
            )

        res = acc.solve()
        self.assertFalse(res.ok)
        self.assertEqual(res.status, "INSUFFICIENT_DATA")
        self.assertIsNone(res.bed_roi)
        self.assertEqual(res.eligible_frames, 0)
        self.assertEqual(res.rejected_multi_frames, 20)
        self.assertEqual(res.rejected_motion_frames, 20)

    def test_accumulator_dual_track_radar_verified_rejects_off_bed_vs_unverified_fallback(self) -> None:
        m = _make_rotated_mask(52.0, 78.0, half_len=22.0, half_wid=10.0, angle_deg=0.0)
        t_img = _temp_from_mask(m)
        tr = _track_from_mask(m, speed_px_s=0.4, orientation_deg=85.0)
        off_bed_radar = {"available": True, "fresh": True, "is_bed": False, "hr": None, "br": None}

        # Case A: radar_range_verified=True -> fresh is_bed=False frames strictly rejected
        acc_ver = AutoBedAccumulator(mount_mode="side_angled", source="auto_install_check", radar_range_verified=True)
        for _ in range(15):
            acc_ver.observe(t_img, m, [tr], person_count=1, ambient_c=20.0, radar_snap=off_bed_radar, dt_s=0.2)
        res_ver = acc_ver.solve()
        self.assertFalse(res_ver.ok)
        self.assertEqual(res_ver.status, "INSUFFICIENT_DATA")
        self.assertEqual(res_ver.rejected_radar_off_bed_frames, 15)

        # Case B: radar_range_verified=False, fresh is_bed=False throughout -> thermal fallback with warning & capped conf
        acc_unver = AutoBedAccumulator(mount_mode="side_angled", source="auto_install_check", radar_range_verified=False)
        for _ in range(15):
            acc_unver.observe(t_img, m, [tr], person_count=1, ambient_c=20.0, radar_snap=off_bed_radar, dt_s=0.2)
        res_unver = acc_unver.solve()
        self.assertTrue(res_unver.ok)
        self.assertFalse(res_unver.radar_verified)
        self.assertLessEqual(res_unver.confidence, 0.72)
        self.assertTrue(any("K6" in w for w in res_unver.warnings), res_unver.warnings)

    def test_accumulator_empty_and_short_frames_return_insufficient_data(self) -> None:
        acc_empty = AutoBedAccumulator()
        res0 = acc_empty.solve()
        self.assertFalse(res0.ok)
        self.assertEqual(res0.status, "INSUFFICIENT_DATA")
        self.assertIsNone(res0.bed_roi)

        acc_short = AutoBedAccumulator()
        empty_img = np.full((HEIGHT, WIDTH), 20.0, dtype=np.float32)
        empty_mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
        for _ in range(3):
            acc_short.observe(empty_img, empty_mask, [], person_count=0, ambient_c=20.0, dt_s=0.2)
        res3 = acc_short.solve()
        self.assertFalse(res3.ok)
        self.assertEqual(res3.status, "INSUFFICIENT_DATA")
        self.assertIsNone(res3.bed_roi)

    def test_offline_auto_detect_4_bed_dominant_scenarios_and_fall_ambiguity_guard(self) -> None:
        bed_scenarios = (
            "sim_ltc_real_service",
            "sim_ltc_fake_service_ghost",
            "sim_ltc_fake_disability",
            "sim_ltc_fake_assessment_staged",
        )
        for name in bed_scenarios:
            with self.subTest(scenario=name):
                raw_frames, cfg = generate_scenario_frames(name)
                frames = [parse_spi_frame(raw, verify_crc=False, received_at=i * 0.1) for i, raw in enumerate(raw_frames)]
                cfg_no_bed = cfg.updated({"bed_roi": None})
                res = auto_detect_bed_from_frames(frames, cfg_no_bed, max_samples=220, source="auto_replay")
                self.assertTrue(res.ok, f"{name}: {res}")
                self.assertIsNotNone(res.bed_roi)
                assert res.bed_roi is not None
                self.assertEqual(res.bed_roi.source, "auto_replay")
                self.assertGreaterEqual(res.bed_area_pct, 8.0)
                self.assertLessEqual(res.bed_area_pct, 85.0)
                mask = res.bed_roi.build_mask()
                # Subject lies at (44, 82) inside DEFAULT_SCENARIO_BED
                self.assertTrue(bool(mask[82, 44]), f"{name}: fitted bed missed patient center (44,82)")

        # Floor-fall-dominated clip (4s bed vs 10.8s floor collapse) must trigger multi-cluster ambiguity guard
        raw_fall, cfg_fall = generate_scenario_frames("sim_ltc_fall_emergency")
        fall_frames = [parse_spi_frame(raw, verify_crc=False, received_at=i * 0.1) for i, raw in enumerate(raw_fall)]
        res_fall = auto_detect_bed_from_frames(
            fall_frames, cfg_fall.updated({"bed_roi": None}), max_samples=220, source="auto_replay"
        )
        self.assertTrue(res_fall.ambiguous_clusters, res_fall)
        self.assertLessEqual(res_fall.confidence, 0.60)
        self.assertTrue(any(("多个" in w or "核对" in w) for w in res_fall.warnings), res_fall.warnings)

    def test_offline_continuous_multi_person_fallback(self) -> None:
        rng = np.random.default_rng(7)
        frames = []
        for i in range(40):
            # Patient lying still in bed every frame + standing caregiver pacing beside bed every frame
            care_x = 112.0 + 6.0 * np.sin(i * 0.4)
            img = render_synthetic_temp_frame(
                [
                    SimPerson(cx=44.0, cy=82.0, posture="lying_h", blanket_cover=True),
                    SimPerson(cx=float(care_x), cy=70.0, posture="standing", head_temp_c=34.5),
                ],
                bed_roi=DEFAULT_SCENARIO_BED,
                rng=rng,
            )
            raw = encode_spi_frame(img, frame_counter=i + 1, timestamp_ms=(i + 1) * 100)
            frames.append(parse_spi_frame(raw, verify_crc=False, received_at=i * 0.1))

        res = auto_detect_bed_from_frames(
            frames, AnalyticsConfig(mount_mode="side_angled", bed_roi=None), source="auto_replay"
        )
        self.assertTrue(res.ok, res)
        self.assertIsNotNone(res.bed_roi)
        assert res.bed_roi is not None
        self.assertLessEqual(res.confidence, 0.65)
        self.assertTrue(len(res.warnings) > 0)
        self.assertTrue(bool(res.bed_roi.build_mask()[82, 44]))

    def test_live_bed_calibration_session_lifecycle_and_early_stop(self) -> None:
        sess = LiveBedCalibrationSession("ASH01202")
        m = _make_rotated_mask(64.0, 64.0, half_len=24.0, half_wid=10.0, angle_deg=18.0)
        t_img = _temp_from_mask(m)
        tr = _track_from_mask(m, speed_px_s=0.3, orientation_deg=72.0)

        t0 = 1000.0
        st0 = sess.start("ASH01202", duration_s=15.0, mount_mode="top_down", use_radar=False, now_mono=t0)
        self.assertEqual(st0["state"], "RUNNING")
        self.assertTrue(sess.is_running())

        for i in range(15):
            sess.observe(
                device_id="ASH01202",
                t_med=t_img,
                human_mask=m,
                tracks=[tr],
                person_count=1,
                ambient_c=20.0,
                now_mono=t0 + i * 0.4,
            )

        stopped = sess.stop(now_mono=t0 + 6.0)
        self.assertEqual(stopped["state"], "STOPPED")
        self.assertFalse(sess.is_running())
        self.assertTrue(stopped["result"]["ok"])
        self.assertIsNotNone(stopped["result"]["bed_roi"])
        self.assertEqual(stopped["result"]["bed_roi"]["source"], "auto_live")


class TestAutoBedApiEndpoints(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.data_root = Path(self._tmp.name)
        materialize_scenario_dataset(
            "sim_ltc_real_service",
            self.data_root / "samples",
            config_store_path=self.data_root,
        )
        # Create a 2-frame empty dataset for INSUFFICIENT_DATA test
        empty_dir = self.data_root / "samples" / "tiny_empty_clip"
        empty_dir.mkdir(parents=True, exist_ok=True)
        empty_img = np.full((HEIGHT, WIDTH), 20.0, dtype=np.float32)
        for i in range(2):
            (empty_dir / f"00000{i}_{i:05d}.bin").write_bytes(
                encode_spi_frame(empty_img, frame_counter=i + 1, timestamp_ms=(i + 1) * 100)
            )

        self.dashboard = ThermalDashboardApp(
            data_root=self.data_root,
            default_device_id="ASH01202",
            auto_connect=False,
        )
        self.dashboard.radar = RadarVitalsPoller(
            device_id="ASH01202",
            config=RadarConfig(enabled=False),
        )
        # Clear bed_roi on sim_ltc_real_service so we verify auto_replay does not mutate config
        self.dashboard.analytics_configs.patch("samples/sim_ltc_real_service", {"bed_roi": None})
        return self.dashboard.create_web_app()

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def test_api_auto_replay_returns_candidate_without_mutating_config(self) -> None:
        resp = await self.client.post(
            "/api/analytics/bed/auto_replay",
            json={"scope": "samples/sim_ltc_real_service", "max_samples": 120},
        )
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["scope"], "samples/sim_ltc_real_service")
        res = data["result"]
        self.assertTrue(res["ok"])
        self.assertEqual(res["bed_roi"]["source"], "auto_replay")
        self.assertEqual(len(res["bed_roi"]["polygon"]), 4)

        cfg_resp = await self.client.get("/api/analytics/config?scope=samples/sim_ltc_real_service")
        self.assertEqual(cfg_resp.status, 200)
        cfg_data = await cfg_resp.json()
        self.assertIsNone(cfg_data["config"]["bed_roi"])

    async def test_api_auto_replay_empty_or_tiny_dataset_returns_insufficient_data_http_200(self) -> None:
        resp = await self.client.post(
            "/api/analytics/bed/auto_replay",
            json={"scope": "samples/tiny_empty_clip"},
        )
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        self.assertTrue(data["ok"])
        self.assertFalse(data["result"]["ok"])
        self.assertEqual(data["result"]["status"], "INSUFFICIENT_DATA")
        self.assertIsNone(data["result"]["bed_roi"])

    async def test_api_auto_live_and_install_check_mutual_exclusion_and_device_switch_reset(self) -> None:
        r_ic = await self.client.post("/api/install_check/start", json={"duration_s": 20.0, "auto_bed": True})
        self.assertEqual(r_ic.status, 200)
        self.assertTrue((await r_ic.json())["install_check"]["active"])

        r_live = await self.client.post("/api/analytics/bed/auto_live/start", json={"duration_s": 15.0, "use_radar": False})
        self.assertEqual(r_live.status, 200)
        live_body = await r_live.json()
        self.assertTrue(live_body["auto_bed"]["active"])
        self.assertEqual(live_body["auto_bed"]["state"], "RUNNING")
        # install_check was cleanly stopped
        self.assertFalse(self.dashboard.install_check.is_running())

        r_st = await self.client.get("/api/analytics/bed/auto_live/status")
        self.assertEqual(r_st.status, 200)
        self.assertEqual((await r_st.json())["auto_bed"]["state"], "RUNNING")

        # Switching device resets live bed calibration session
        await self.dashboard._switch_stream("ASH01203")
        r_st2 = await self.client.get("/api/status")
        self.assertEqual(r_st2.status, 200)
        st2 = await r_st2.json()
        self.assertEqual(st2["auto_bed"]["device_id"], "ASH01203")
        self.assertEqual(st2["auto_bed"]["state"], "IDLE")

        # Starting auto_live then stopping early
        await self.client.post("/api/analytics/bed/auto_live/start", json={"duration_s": 15.0})
        r_stop = await self.client.post("/api/analytics/bed/auto_live/stop")
        self.assertEqual(r_stop.status, 200)
        self.assertEqual((await r_stop.json())["auto_bed"]["state"], "STOPPED")

    async def test_api_config_polygon_and_source_round_trip(self) -> None:
        poly = [[20, 48], [86, 40], [92, 95], [26, 103]]
        post_resp = await self.client.post(
            "/api/analytics/config",
            json={
                "scope": "device:ASH01202",
                "config": {
                    "bed_roi": {
                        "x0": 20,
                        "y0": 40,
                        "x1": 92,
                        "y1": 103,
                        "polygon": poly,
                        "source": "auto_replay",
                    }
                },
            },
        )
        self.assertEqual(post_resp.status, 200)
        posted = await post_resp.json()
        self.assertTrue(posted["ok"])
        self.assertEqual(posted["config"]["bed_roi"]["polygon"], poly)
        self.assertEqual(posted["config"]["bed_roi"]["source"], "auto_replay")

        get_resp = await self.client.get("/api/analytics/config?scope=device:ASH01202")
        self.assertEqual(get_resp.status, 200)
        got = await get_resp.json()
        self.assertEqual(got["config"]["bed_roi"]["polygon"], poly)
        self.assertEqual(got["config"]["bed_roi"]["source"], "auto_replay")


class TestAutoBedCliIntegration(unittest.TestCase):
    def test_diagnose_cli_auto_bed_save_and_insufficient_data_clean_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_root = tmp_path / "data"
            samples_dir = data_root / "samples"
            ds_dir = materialize_scenario_dataset("sim_ltc_real_service", samples_dir)
            out_dir = tmp_path / "out"

            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "diagnose_dataset.py"),
                str(ds_dir),
                "--auto-bed",
                "--save-bed-roi",
                "--data-root",
                str(data_root),
                "--out-dir",
                str(out_dir),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)

            rep = json.loads((out_dir / "diagnostic_report.json").read_text(encoding="utf-8"))
            self.assertIn("auto_bed", rep)
            self.assertTrue(rep["auto_bed"]["ok"])
            self.assertEqual(len(rep["auto_bed"]["bed_roi"]["polygon"]), 4)
            md_txt = (out_dir / "diagnostic_report.md").read_text(encoding="utf-8")
            self.assertIn("自动识别", md_txt)

            saved_cfg = json.loads((data_root / "analytics_configs.json").read_text(encoding="utf-8"))
            self.assertEqual(
                saved_cfg["samples/sim_ltc_real_service"]["bed_roi"]["source"],
                "auto_replay",
            )

            # Empty/tiny folder with --auto-bed must exit cleanly without traceback
            empty_dir = samples_dir / "tiny_empty"
            empty_dir.mkdir(parents=True, exist_ok=True)
            empty_img = np.full((HEIGHT, WIDTH), 20.0, dtype=np.float32)
            for i in range(2):
                (empty_dir / f"00000{i}_{i:05d}.bin").write_bytes(
                    encode_spi_frame(empty_img, frame_counter=i + 1, timestamp_ms=(i + 1) * 100)
                )
            cmd_empty = [
                sys.executable,
                str(ROOT / "scripts" / "diagnose_dataset.py"),
                str(empty_dir),
                "--auto-bed",
                "--data-root",
                str(data_root),
            ]
            proc_empty = subprocess.run(cmd_empty, capture_output=True, text=True)
            self.assertNotEqual(proc_empty.returncode, 0)
            self.assertNotIn("Traceback", proc_empty.stderr)
            self.assertIn("自动识别床位失败", proc_empty.stderr + proc_empty.stdout)


if __name__ == "__main__":
    unittest.main()
