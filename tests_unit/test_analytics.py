"""Unit & integration tests for MI1602 business analytics:
- Pure-NumPy connected components & Hungarian optimal assignment
- Thermal human detection, static ceiling-lamp rejection & multi-person head-peak splitting
- Multi-person tracking ID persistence & Bed ROI config persistence
- Bed occupancy state machine (IN_BED / BED_EDGE / OUT_OF_BED / EMPTY)
- Multi-cue temporal fall detection (floor recall + in-bed exclusion)
- 长护险“三假” anti-fraud supervision: 反假失能, 反假评估 (工单 + 离场演戏反差), 反假服务
- Real ASH01202 frame regression check (zero ceiling-lamp FP, zero confirmed false falls)
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_kit.analytics import (
    AnalyticsConfig,
    AnalyticsConfigStore,
    BedROI,
    PersonMatteExtractor,
    ThermalAnalyticsPipeline,
    ThermalHumanDetector,
    connected_components_rle,
    encode_person_only_image,
    evaluate_dataset_compliance,
    evaluate_deterministic_compliance,
    fill_binary_holes,
    generate_scenario_frames,
    linear_sum_assignment_pure,
    materialize_scenario_dataset,
    render_compliance_report_html,
    render_person_only_array,
)
from thermal_kit.analytics.simulator import DEFAULT_SCENARIO_BED, SimPerson, render_synthetic_temp_frame
from thermal_kit.protocol import parse_spi_frame
from thermal_kit.recorder import DatasetCatalog


class TestThermalAnalytics(unittest.TestCase):
    def test_connected_components_and_hungarian(self) -> None:
        mask = np.zeros((20, 20), dtype=bool)
        mask[2:6, 2:6] = True
        mask[12:16, 10:15] = True
        # Diagonal bridge connects to component 1 under 8-connectivity
        mask[6, 6] = True
        labels, n = connected_components_rle(mask)
        self.assertEqual(n, 2)
        self.assertEqual(int((labels == 1).sum()), 17)
        self.assertEqual(int((labels == 2).sum()), 20)

        cost = np.array([
            [10.0, 2.0, 8.0],
            [1.0, 9.0, 7.0],
            [6.0, 5.0, 0.5],
        ])
        r, c = linear_sum_assignment_pure(cost)
        pairs = dict(zip(r, c))
        self.assertEqual(pairs, {0: 1, 1: 0, 2: 2})

    def test_detector_rejects_ceiling_lamp_and_splits_close_pair(self) -> None:
        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=DEFAULT_SCENARIO_BED)
        det = ThermalHumanDetector(cfg)

        # Empty room with warm ceiling lamp -> 0 humans
        empty_img = render_synthetic_temp_frame([], include_ceiling_lamp=True, rng=np.random.default_rng(1))
        self.assertEqual(len(det.detect(empty_img, dt_s=0.2)), 0)

        # Two closely standing people whose shoulders touch -> must split into 2 humans
        pair_img = render_synthetic_temp_frame(
            [
                SimPerson(cx=64.0, cy=72.0, posture="standing", head_temp_c=34.5),
                SimPerson(cx=90.0, cy=72.0, posture="standing", head_temp_c=34.2),
            ],
            include_ceiling_lamp=True,
            rng=np.random.default_rng(2),
        )
        dets = det.detect(pair_img, dt_s=0.2)
        self.assertEqual(len(dets), 2)
        self.assertLess(dets[0].cx, dets[1].cx)

    def test_config_store_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = AnalyticsConfigStore(root)
            cfg = store.patch(
                "device:ASH01202",
                {
                    "bed_roi": {"x0": 15, "y0": 50, "x1": 80, "y1": 110},
                    "mount_mode": "top_down",
                    "disability_level": "moderate",
                },
            )
            self.assertIsNotNone(cfg.bed_roi)
            store2 = AnalyticsConfigStore(root)
            loaded = store2.get("device:ASH01202")
            self.assertEqual(loaded.mount_mode, "top_down")
            self.assertEqual(loaded.disability_level, "moderate")
            self.assertEqual(loaded.bed_roi.to_dict(), {"x0": 15, "y0": 50, "x1": 80, "y1": 110})

    def test_config_store_failed_save_preserves_committed_state(self) -> None:
        def fail_mid_write(data, stream, **kwargs):
            stream.write('{"device:A":')
            raise OSError("partial write")

        for target, failure in (("json.dump", fail_mid_write), ("os.replace", PermissionError("read-only"))):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                store = AnalyticsConfigStore(root)
                old = store.patch("device:A", {"mount_mode": "top_down"})
                before = store.path.read_bytes()
                change = {"mount_mode": "side_angled"}
                with patch(f"thermal_kit.analytics.config.{target}", side_effect=failure):
                    with self.assertRaises(OSError):
                        store.patch("device:A", change)

                self.assertEqual(store.get("device:A"), old)
                self.assertEqual(store.path.read_bytes(), before)
                self.assertEqual(AnalyticsConfigStore(root).get("device:A"), old)
                self.assertEqual(list(root.iterdir()), [store.path])

                other = store.patch("samples/B", {"disability_level": "mild"})
                reopened = AnalyticsConfigStore(root)
                self.assertEqual(reopened.get("device:A"), old)
                self.assertEqual(reopened.get("samples/B"), other)

                saved = store.patch("device:A", change)
                self.assertEqual(saved.mount_mode, "side_angled")
                self.assertEqual(store.get("device:A"), saved)
                reopened = AnalyticsConfigStore(root)
                self.assertEqual(reopened.get("device:A"), saved)
                self.assertEqual(reopened.get("samples/B"), other)

    def test_scenario_real_care_service_verified(self) -> None:
        raw_frames, cfg = generate_scenario_frames("sim_ltc_real_service")
        pipe = ThermalAnalyticsPipeline(cfg)
        pipe.ltc.start_service_session(emit_fn=pipe._emit_event)
        for i, raw in enumerate(raw_frames):
            pipe.process_frame(parse_spi_frame(raw, verify_crc=True), frame_index=i)
        srv = pipe.ltc.stop_service_session(emit_fn=pipe._emit_event)
        bed = pipe.bed.summary()
        ltc = pipe.ltc.summary(bed)

        self.assertEqual(bed["state"], "IN_BED")
        self.assertEqual(pipe.fall.confirmed_falls_total, 0)
        self.assertEqual(srv["verdict"], "VERIFIED_GENUINE")
        self.assertGreaterEqual(srv["multi_person_s"], 15.0)
        self.assertGreaterEqual(srv["bedside_ratio_pct"], 50.0)
        self.assertEqual(ltc["fake_disability"]["verdict"], "NORMAL_CONSISTENT")

    def test_scenario_fake_service_ghost_flagged(self) -> None:
        raw_frames, cfg = generate_scenario_frames("sim_ltc_fake_service_ghost")
        pipe = ThermalAnalyticsPipeline(cfg)
        pipe.ltc.start_service_session(emit_fn=pipe._emit_event)
        for i, raw in enumerate(raw_frames):
            pipe.process_frame(parse_spi_frame(raw, verify_crc=False), frame_index=i)
        srv = pipe.ltc.stop_service_session(emit_fn=pipe._emit_event)
        self.assertTrue(srv["verdict"].startswith("SUSPECT_FAKE_SERVICE"))
        self.assertLess(srv["bedside_care_s"], 1.0)

    def test_scenario_fake_disability_flagged(self) -> None:
        raw_frames, cfg = generate_scenario_frames("sim_ltc_fake_disability")
        pipe = ThermalAnalyticsPipeline(cfg)
        for i, raw in enumerate(raw_frames):
            pipe.process_frame(parse_spi_frame(raw, verify_crc=False), frame_index=i)
        bed = pipe.bed.summary()
        ltc = pipe.ltc.summary(bed)

        self.assertGreaterEqual(bed["autonomous_bed_exit_count"], 1)
        self.assertEqual(ltc["fake_disability"]["verdict"], "SUSPECT_FAKE_DISABILITY")
        self.assertGreaterEqual(ltc["fake_disability"]["adl_mobility_index"], 60)
        self.assertEqual(pipe.fall.confirmed_falls_total, 0)

    def test_scenario_fake_assessment_staged_and_order_checks(self) -> None:
        # Part 1: Automatic staged-assessment rebound ("评估员刚走即下床走动")
        raw_frames, cfg = generate_scenario_frames("sim_ltc_fake_assessment_staged")
        pipe = ThermalAnalyticsPipeline(cfg)
        for i, raw in enumerate(raw_frames):
            pipe.process_frame(parse_spi_frame(raw, verify_crc=False), frame_index=i)
        ltc = pipe.ltc.summary(pipe.bed.summary())
        self.assertTrue(ltc["fake_assessment"]["staged_rebound_detected"])
        self.assertEqual(ltc["fake_assessment"]["verdict"], "SUSPECT_FAKE_ASSESSMENT_STAGED")
        self.assertIn("FAKE_ASSESSMENT_STAGED", [e.event_type for e in pipe._events])

        # Part 2: Explicit assessment work order with rushed/no-exam ghost visit
        ghost_frames, ghost_cfg = generate_scenario_frames("sim_ltc_fake_service_ghost")
        pipe2 = ThermalAnalyticsPipeline(ghost_cfg)
        pipe2.ltc.start_assessment_session(emit_fn=pipe2._emit_event)
        for i, raw in enumerate(ghost_frames):
            pipe2.process_frame(parse_spi_frame(raw, verify_crc=False), frame_index=i)
        asm = pipe2.ltc.stop_assessment_session(emit_fn=pipe2._emit_event)
        self.assertTrue(asm["verdict"].startswith("SUSPECT_FAKE_ASSESSMENT"))

    def test_scenario_fall_confirmed_and_clinical_fake_disability_exempt(self) -> None:
        raw_frames, cfg = generate_scenario_frames("sim_ltc_fall_emergency")
        pipe = ThermalAnalyticsPipeline(cfg)
        for i, raw in enumerate(raw_frames):
            pipe.process_frame(parse_spi_frame(raw, verify_crc=False), frame_index=i)
        bed = pipe.bed.summary()
        ltc = pipe.ltc.summary(bed)

        self.assertEqual(pipe.fall.confirmed_falls_total, 1)
        self.assertIn("FALL_CONFIRMED", [e.event_type for e in pipe._events])
        # Real fall must NOT falsely accuse struggling patient of fake disability
        self.assertEqual(ltc["fake_disability"]["verdict"], "NORMAL_CONSISTENT")

    def test_real_ash01202_slice_no_lamp_fp_and_no_false_fall(self) -> None:
        cat = DatasetCatalog(ROOT / "data")
        cat.scan()
        ds = cat.get("samples/ASH01202_20261214")
        if ds is None or ds.frame_count < 300:
            self.skipTest("ASH01202 real sample dataset not present")
        pipe = ThermalAnalyticsPipeline(AnalyticsConfig(mount_mode="side_angled"))
        lamp_fp = 0
        max_p = 0
        # Run a representative slice (frames 600..1100 covering 1->2->3 people transitions)
        for idx in range(600, min(1100, ds.frame_count)):
            res = pipe.process_frame(ds.get_frame(idx, verify_crc=False), frame_index=idx)
            max_p = max(max_p, res["person_count"])
            for tr in res["tracks"]:
                if 115 <= tr["cx"] <= 148 and 5 <= tr["cy"] <= 28:
                    lamp_fp += 1
        self.assertEqual(lamp_fp, 0)
        self.assertEqual(pipe.fall.confirmed_falls_total, 0)
        self.assertGreaterEqual(max_p, 2)

    def test_person_only_matte_empty_hole_fill_exit_and_encoding(self) -> None:
        # 1. Pure-NumPy hole filling closes interior cold holes (e.g. glasses lenses)
        ring = np.zeros((20, 20), dtype=bool)
        ring[4:15, 4:15] = True
        ring[7:11, 7:11] = False
        filled = fill_binary_holes(ring)
        self.assertTrue(bool(filled[9, 9]))
        self.assertFalse(bool(filled[0, 0]))

        # 2. Empty room with warm ceiling lamp -> 0 foreground pixels
        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=DEFAULT_SCENARIO_BED)
        det = ThermalHumanDetector(cfg)
        matte = PersonMatteExtractor(cfg)
        rng = np.random.default_rng(123)
        for _ in range(5):
            empty_img = render_synthetic_temp_frame([], include_ceiling_lamp=True, rng=rng)
            dets = det.detect(empty_img, dt_s=0.15)
            res = matte.extract(empty_img, det, dets)
            self.assertFalse(res.has_person)
            self.assertEqual(res.fg_pixels, 0)
            self.assertEqual(int(res.alpha_u8.max()), 0)

        # 3. Person enters -> solid foreground extracted, ceiling lamp region stays alpha == 0
        for _ in range(4):
            img = render_synthetic_temp_frame(
                [SimPerson(cx=72.0, cy=70.0, posture="standing", head_temp_c=34.5)],
                include_ceiling_lamp=True,
                rng=rng,
            )
            dets = det.detect(img, dt_s=0.15)
            res = matte.extract(img, det, dets)
        self.assertTrue(res.has_person)
        self.assertGreater(res.fg_pixels, 250)
        # Ceiling lamp at top-right (rows 5..24, cols 115..148) must be pure zero alpha
        self.assertEqual(int(res.alpha_u8[5:24, 115:148].max()), 0)

        # 4. Rendered outputs: pure black RGB, dim-context RGB, transparent RGBA PNG, JPEG
        rgb_black = render_person_only_array(res, colormap="inferno", bg_mode="black")
        self.assertEqual(rgb_black.shape, (120, 160, 3))
        self.assertEqual(int(rgb_black[5:24, 115:148].max()), 0)
        rgba = render_person_only_array(res, colormap="white_hot", bg_mode="transparent")
        self.assertEqual(rgba.shape, (120, 160, 4))
        self.assertEqual(int(rgba[5:24, 115:148, 3].max()), 0)
        png_bytes = encode_person_only_image(res, fmt="png", bg_mode="transparent", scale=2)
        self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
        jpg_bytes = encode_person_only_image(res, fmt="jpeg", bg_mode="black", scale=2)
        self.assertTrue(jpg_bytes.startswith(b"\xff\xd8"))

        # 5. Person exits room -> matte clears cleanly back to 0 within 2 frames
        for _ in range(3):
            empty_img = render_synthetic_temp_frame([], include_ceiling_lamp=True, rng=rng)
            dets = det.detect(empty_img, dt_s=0.15)
            res = matte.extract(empty_img, det, dets)
        self.assertFalse(res.has_person)
        self.assertEqual(res.fg_pixels, 0)
        self.assertEqual(int(res.alpha_u8.max()), 0)

    def test_person_only_matte_real_ash01202_excludes_lamp(self) -> None:
        cat = DatasetCatalog(ROOT / "data")
        cat.scan()
        ds = cat.get("samples/ASH01202_20261214")
        if ds is None or ds.frame_count < 800:
            self.skipTest("ASH01202 real sample dataset not present")
        pipe = ThermalAnalyticsPipeline(AnalyticsConfig(mount_mode="side_angled"))
        lamp_leaks = 0
        person_frames = 0
        for idx in range(600, 780):
            res = pipe.process_frame(ds.get_frame(idx, verify_crc=False), frame_index=idx, extract_matte=True)
            m = pipe.last_matte
            self.assertIsNotNone(m)
            assert m is not None
            if m.has_person:
                person_frames += 1
            if int(m.alpha_u8[5:24, 118:146].max()) > 16:
                lamp_leaks += 1
            self.assertIsNotNone(res.get("matte"))
        self.assertEqual(lamp_leaks, 0)
        self.assertGreater(person_frames, 120)

    def test_contour_filter_rejects_ceiling_light_bars_and_downlights_keeps_humans(self) -> None:
        cfg = AnalyticsConfig(mount_mode="side_angled")
        det = ThermalHumanDetector(cfg)
        matte = PersonMatteExtractor(cfg)
        rng = np.random.default_rng(77)

        # Construct realistic room scene containing:
        # 1) Bright 34.5C horizontal ceiling LED light bar (top-left y=2..18, x=4..60)
        # 2) Second 32.5C horizontal upper-wall light strip (y=26..42, x=4..50)
        # 3) 30.2C uniform ceiling downlight (top-right y=3..24, x=118..138)
        # 4) ONE genuine human standing/seated in lower-center (cx=80, cy=82)
        for _ in range(8):
            img = render_synthetic_temp_frame(
                [SimPerson(cx=80.0, cy=82.0, posture="standing", head_temp_c=34.2)],
                include_ceiling_lamp=False,
                rng=rng,
            )
            # Inject 3 hot non-human fixtures into the upper ceiling region
            img[2:18, 4:60] = np.maximum(img[2:18, 4:60], 33.8)
            img[26:42, 4:50] = np.maximum(img[26:42, 4:50], 32.0)
            img[3:24, 118:138] = np.maximum(img[3:24, 118:138], 30.2)

            dets = det.detect(img, dt_s=0.15)
            m = matte.extract(img, det, dets)

        # Must detect ONLY the 1 genuine human, rejecting all 3 ceiling fixtures
        self.assertEqual(len(dets), 1)
        self.assertGreater(dets[0].cy, 55.0)
        self.assertGreater(dets[0].contour_score, 0.5)
        self.assertTrue(m.has_person)
        # All 3 ceiling fixture zones must be 100% pure black (alpha == 0) in Person-Only matte
        self.assertEqual(int(m.alpha_u8[2:18, 4:60].max()), 0)
        self.assertEqual(int(m.alpha_u8[26:42, 4:50].max()), 0)
        self.assertEqual(int(m.alpha_u8[3:24, 118:138].max()), 0)

    def test_deterministic_compliance_all_scenarios_reproducibility_and_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples = root / "samples"
            for name in (
                "sim_ltc_real_service",
                "sim_ltc_fake_service_ghost",
                "sim_ltc_fake_disability",
                "sim_ltc_fake_assessment_staged",
                "sim_ltc_fall_emergency",
            ):
                materialize_scenario_dataset(name, samples, config_store_path=root)

            cat = DatasetCatalog(root)
            cat.scan()
            store = AnalyticsConfigStore(root)

            # 1. Genuine home care service -> DETERMINISTIC_PASS & 100% reproducible SHA-256 fingerprint
            ds_real = cat.get("samples/sim_ltc_real_service")
            assert ds_real is not None
            r1 = evaluate_dataset_compliance(
                ds_real, store.get("samples/sim_ltc_real_service"), profile_id="demo_quick", audit_mode="service_order", include_keyframes=True
            )
            r2 = evaluate_dataset_compliance(
                ds_real, store.get("samples/sim_ltc_real_service"), profile_id="demo_quick", audit_mode="service_order", include_keyframes=False
            )
            self.assertEqual(r1["overall_verdict"], "DETERMINISTIC_PASS")
            self.assertEqual(r1["audit_fingerprint_sha256"], r2["audit_fingerprint_sha256"])
            self.assertEqual(r1["stakeholder_views"]["service_provider"]["decision_code"], "SLA_FULFILLED_CERTIFIED")
            self.assertEqual(r1["stakeholder_views"]["medical_insurance"]["decision_code"], "APPROVE_SETTLEMENT")
            self.assertGreaterEqual(len(r1["evidence_keyframes"]), 1)
            html_doc = render_compliance_report_html(r1)
            self.assertIn(r1["certificate_id"], html_doc)
            self.assertIn("data:image/png;base64,", html_doc)

            # 2. Ghost service -> DETERMINISTIC_FAIL (medical insurance rejects & audits)
            ds_ghost = cat.get("samples/sim_ltc_fake_service_ghost")
            assert ds_ghost is not None
            r_ghost = evaluate_dataset_compliance(
                ds_ghost, store.get("samples/sim_ltc_fake_service_ghost"), profile_id="demo_quick", audit_mode="service_order"
            )
            self.assertEqual(r_ghost["overall_verdict"], "DETERMINISTIC_FAIL")
            self.assertEqual(r_ghost["pillars"]["fake_service"]["verdict"], "DETERMINISTIC_FAIL")
            self.assertEqual(r_ghost["stakeholder_views"]["medical_insurance"]["decision_code"], "REJECT_AND_AUDIT")

            # 3. Fake disability (continuous bed-linked exit + walking) -> DETERMINISTIC_FAIL
            ds_fd = cat.get("samples/sim_ltc_fake_disability")
            assert ds_fd is not None
            r_fd = evaluate_dataset_compliance(
                ds_fd, store.get("samples/sim_ltc_fake_disability"), profile_id="demo_quick", audit_mode="auto"
            )
            self.assertEqual(r_fd["overall_verdict"], "DETERMINISTIC_FAIL")
            self.assertEqual(r_fd["pillars"]["fake_disability"]["verdict"], "DETERMINISTIC_FAIL")
            self.assertGreater(r_fd["pillars"]["fake_disability"]["metrics"]["bed_linked_upright_s"], 5.0)

            # 4. Staged assessment rebound -> DETERMINISTIC_FAIL
            ds_fa = cat.get("samples/sim_ltc_fake_assessment_staged")
            assert ds_fa is not None
            r_fa = evaluate_dataset_compliance(
                ds_fa, store.get("samples/sim_ltc_fake_assessment_staged"), profile_id="demo_quick", audit_mode="auto"
            )
            self.assertEqual(r_fa["overall_verdict"], "DETERMINISTIC_FAIL")
            self.assertEqual(r_fa["pillars"]["fake_assessment"]["verdict"], "DETERMINISTIC_FAIL")

            # 5. Real fall emergency -> clinically exempt from fake disability (DETERMINISTIC_PASS) + HIGH_RISK_FALL_SEVERE
            ds_fall = cat.get("samples/sim_ltc_fall_emergency")
            assert ds_fall is not None
            r_fall = evaluate_dataset_compliance(
                ds_fall, store.get("samples/sim_ltc_fall_emergency"), profile_id="demo_quick", audit_mode="auto"
            )
            self.assertEqual(r_fall["pillars"]["fake_disability"]["verdict"], "DETERMINISTIC_PASS")
            self.assertEqual(
                r_fall["pillars"]["fake_disability"]["objective_adl_reference"]["tier_code"],
                "HIGH_RISK_FALL_SEVERE",
            )

            # 6. Production profile on a short 25s demo clip -> MUST be INCONCLUSIVE (never falsely fail on short window!)
            r_prod_short = evaluate_dataset_compliance(
                ds_real, store.get("samples/sim_ltc_real_service"), profile_id="production_ltc", audit_mode="service_order"
            )
            self.assertEqual(r_prod_short["overall_verdict"], "INCONCLUSIVE")
            self.assertEqual(r_prod_short["stakeholder_views"]["medical_insurance"]["decision_code"], "INCONCLUSIVE_RECOLLECT")

        # 7. Anti-false-positive separation: unlinked solo walk (no observed bed exit) -> REVIEW_REQUIRED, NOT DETERMINISTIC_FAIL
        r_unlinked = evaluate_deterministic_compliance(
            scope_id="test:unlinked",
            scope_name="Unlinked Family Member Test",
            config=AnalyticsConfig(bed_roi=DEFAULT_SCENARIO_BED, disability_level="severe_bedridden"),
            integrity={"total_frames": 300, "elapsed_s": 30.0, "effective_fps": 10.0, "crc_verified_frames": 300, "crc_pass_rate_pct": 100.0, "vdd_anomaly_frames": 0, "tdie_anomaly_frames": 0, "occluded_pct": 0.0, "saturated_pct": 0.0, "stream_digest_sha256": "abc"},
            bed_summary={"bed_calibrated": True, "bed_occupancy_pct": 0.0, "autonomous_bed_exit_count": 0, "self_exit_room_leave_count": 0},
            fall_summary={"confirmed_falls_total": 0},
            ltc_summary={
                "fake_disability": {"disability_level": "severe_bedridden", "adl_mobility_index": 55, "autonomous_upright_s": 12.0, "bed_linked_upright_s": 0.0, "unlinked_solo_upright_s": 12.0, "peak_autonomous_speed_px_s": 14.0, "spatial_cells_covered": 10},
                "fake_assessment": {"staged_rebound_detected": False, "multi_person_s": 0.0, "bedside_exam_s": 0.0, "exam_ratio_pct": 0.0},
                "fake_service": {"multi_person_s": 0.0, "bedside_care_s": 0.0, "bedside_ratio_pct": 0.0, "bedside_quarters": 0},
            },
            events=[],
            profile_id="demo_quick",
            audit_mode="auto",
        )
        self.assertEqual(r_unlinked["pillars"]["fake_disability"]["verdict"], "REVIEW_REQUIRED")

        # 8. Lens occlusion tamper -> DETERMINISTIC_FAIL even if no other violation
        r_tamper = evaluate_deterministic_compliance(
            scope_id="test:tamper",
            scope_name="Lens Occluded Test",
            config=AnalyticsConfig(bed_roi=DEFAULT_SCENARIO_BED),
            integrity={"total_frames": 300, "elapsed_s": 30.0, "effective_fps": 10.0, "crc_verified_frames": 300, "crc_pass_rate_pct": 100.0, "vdd_anomaly_frames": 0, "tdie_anomaly_frames": 0, "occluded_pct": 45.0, "saturated_pct": 0.0, "stream_digest_sha256": "def"},
            bed_summary={"bed_calibrated": True, "bed_occupancy_pct": 90.0, "autonomous_bed_exit_count": 0, "self_exit_room_leave_count": 0},
            fall_summary={"confirmed_falls_total": 0},
            ltc_summary={
                "fake_disability": {"disability_level": "severe_bedridden", "adl_mobility_index": 0, "autonomous_upright_s": 0.0, "bed_linked_upright_s": 0.0, "unlinked_solo_upright_s": 0.0, "peak_autonomous_speed_px_s": 0.0, "spatial_cells_covered": 0},
                "fake_assessment": {"staged_rebound_detected": False, "multi_person_s": 0.0, "bedside_exam_s": 0.0, "exam_ratio_pct": 0.0},
                "fake_service": {"multi_person_s": 20.0, "bedside_care_s": 12.0, "bedside_ratio_pct": 60.0, "bedside_quarters": 4},
            },
            events=[],
            profile_id="demo_quick",
            audit_mode="service_order",
        )
        self.assertTrue(r_tamper["tamper_detected"])
        self.assertEqual(r_tamper["overall_verdict"], "DETERMINISTIC_FAIL")


if __name__ == "__main__":
    unittest.main()
