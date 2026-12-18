"""Unit tests for Step-1 algorithm hardening fixes and the offline diagnostic/evaluation toolkit."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_kit.analytics import (
    AnalyticsConfig,
    BedROI,
    ThermalAnalyticsPipeline,
    ThermalHumanDetector,
    classify_posture,
    diagnose_bin_directory,
    diagnose_thermal_frames,
    estimate_temporal_noise,
    evaluate_against_annotations,
    evaluate_deterministic_compliance,
    generate_scenario_frames,
    materialize_scenario_dataset,
    render_diagnostic_markdown,
    run_algorithm_stress_suite,
    update_track_posture,
)
from thermal_kit.analytics.simulator import (
    DEFAULT_SCENARIO_BED,
    SimPerson,
    encode_spi_frame,
    render_synthetic_temp_frame,
)
from thermal_kit.analytics.tracker import Track
from thermal_kit.protocol import parse_spi_frame


class TestAlgorithmHardeningAndEvaluation(unittest.TestCase):
    def test_posture_debounce_suppresses_single_frame_jitter(self) -> None:
        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=DEFAULT_SCENARIO_BED, posture_debounce_s=0.35)
        tr = Track(
            track_id=1,
            created_at_s=0.0,
            last_seen_s=0.0,
            x0=95,
            y0=40,
            x1=120,
            y1=95,
            cx=107.0,
            cy=67.0,
            aspect_ratio=0.55,
            orientation_deg=12.0,
            bed_overlap=0.0,
        )
        # Cold start accepts STANDING immediately
        self.assertEqual(update_track_posture(tr, cfg, 0.2), "STANDING")
        self.assertEqual(tr.raw_posture, "STANDING")

        # 1-frame transient SITTING noise (0.2s < 0.35s) must NOT flip stabilized posture
        tr.aspect_ratio = 1.0
        tr.orientation_deg = 45.0
        self.assertEqual(update_track_posture(tr, cfg, 0.2), "STANDING")
        self.assertEqual(tr.raw_posture, "SITTING")

        # Next frame returns to STANDING -> resets pending debounce cleanly
        tr.aspect_ratio = 0.55
        tr.orientation_deg = 12.0
        self.assertEqual(update_track_posture(tr, cfg, 0.2), "STANDING")

        # Genuine sustained SITTING (>= 0.35s across 2 frames) DOES switch
        tr.aspect_ratio = 1.0
        tr.orientation_deg = 45.0
        self.assertEqual(update_track_posture(tr, cfg, 0.2), "STANDING")
        self.assertEqual(update_track_posture(tr, cfg, 0.2), "SITTING")

        # Coasting frame (missed_frames > 0) must never switch stabilized posture
        tr.missed_frames = 1
        tr.aspect_ratio = 0.50
        tr.orientation_deg = 5.0
        self.assertEqual(update_track_posture(tr, cfg, 0.5), "SITTING")

    def test_unverified_crc_blocks_compliance_g1_and_blackout_gap_recorded(self) -> None:
        raws, cfg = generate_scenario_frames("sim_ltc_real_service", seed=2026)
        pipe = ThermalAnalyticsPipeline(cfg)
        f0 = parse_spi_frame(raws[0], verify_crc=False, received_at=100.0)
        self.assertFalse(f0.crc_verified)
        pipe.process_frame(f0, extract_matte=False)

        # Inject a second frame 8.0s later (simulating rural 4G blackout)
        img = render_synthetic_temp_frame([], bed_roi=DEFAULT_SCENARIO_BED, rng=np.random.default_rng(7))
        raw_late = encode_spi_frame(img, frame_counter=90, timestamp_ms=f0.header.timestamp_ms + 8000)
        f1 = parse_spi_frame(raw_late, verify_crc=False, received_at=100.0)
        pipe.process_frame(f1, extract_matte=False)

        integ = pipe.integrity_summary()
        self.assertEqual(integ["crc_verified_frames"], 0)
        self.assertEqual(integ["crc_pass_rate_pct"], 0.0)
        self.assertGreaterEqual(integ["max_gap_s"], 7.9)
        self.assertEqual(integ["gap_count_gt_2s"], 1)

        rep = evaluate_deterministic_compliance(
            scope_id="test:unverified",
            scope_name="Unverified CRC Test",
            config=cfg,
            integrity=integ,
            bed_summary=pipe.bed.summary(),
            fall_summary={"state": "NORMAL", "confirmed_falls_total": 0},
            ltc_summary=pipe.ltc.summary(pipe.bed.summary()),
            events=[],
            profile_id="demo_quick",
        )
        g1 = next(g for g in rep["data_gates"] if g["clause_id"] == "G1_CRC_INTEGRITY")
        self.assertEqual(g1["status"], "FAIL")
        self.assertEqual(rep["overall_verdict"], "INCONCLUSIVE")

    def test_bed_chain_survives_brief_dropout_but_clears_after_real_room_exit(self) -> None:
        cfg = AnalyticsConfig(
            mount_mode="side_angled",
            bed_roi=DEFAULT_SCENARIO_BED,
            disability_level="severe_bedridden",
            bed_chain_empty_grace_s=1.5,
            fake_disability_walk_s=4.0,
        )
        rng = np.random.default_rng(101)

        # Case A: brief 0.6s (3 frames) empty dropout after leaving bed -> chain preserved
        pipe_a = ThermalAnalyticsPipeline(cfg)
        for i in range(60):
            t = i * 0.2
            if t < 3.0:
                ps = [SimPerson(cx=44.0, cy=82.0, posture="lying_h", blanket_cover=True)]
            elif 3.0 <= t < 3.6:
                ps = []  # 0.6s transient detector dropout
            else:
                x = 110.0 + 18.0 * np.sin((t - 3.6) * 1.2)
                ps = [SimPerson(cx=float(x), cy=72.0, posture="standing")]
            img = render_synthetic_temp_frame(ps, bed_roi=DEFAULT_SCENARIO_BED, rng=rng)
            fr = parse_spi_frame(encode_spi_frame(img, frame_counter=i + 1, timestamp_ms=(i + 1) * 200), verify_crc=True)
            pipe_a.process_frame(fr, frame_index=i, extract_matte=False)
        fd_a = pipe_a.ltc.summary(pipe_a.bed.summary())["fake_disability"]
        self.assertGreater(fd_a["bed_linked_upright_s"], 4.0)

        # Case B: genuine 3.0s empty room before another person walks in -> must NOT bind to bed chain
        pipe_b = ThermalAnalyticsPipeline(cfg)
        for i in range(70):
            t = i * 0.2
            if t < 2.0:
                ps = [SimPerson(cx=44.0, cy=82.0, posture="lying_h", blanket_cover=True)]
            elif 2.0 <= t < 5.6:
                ps = []  # 3.6s empty room (exceeds track coast + 1.5s grace)
            else:
                x = 112.0 + 16.0 * np.sin((t - 5.6) * 1.2)
                ps = [SimPerson(cx=float(x), cy=72.0, posture="standing")]
            img = render_synthetic_temp_frame(ps, bed_roi=DEFAULT_SCENARIO_BED, rng=rng)
            fr = parse_spi_frame(encode_spi_frame(img, frame_counter=i + 1, timestamp_ms=(i + 1) * 200), verify_crc=True)
            pipe_b.process_frame(fr, frame_index=i, extract_matte=False)
        fd_b = pipe_b.ltc.summary(pipe_b.bed.summary())["fake_disability"]
        self.assertEqual(fd_b["bed_linked_upright_s"], 0.0)
        self.assertGreater(fd_b["unlinked_solo_upright_s"], 3.0)

    def test_temporal_noise_estimator_distinguishes_clean_vs_unfiltered_snow(self) -> None:
        rng = np.random.default_rng(2026)
        clean_frames = []
        noisy_frames = []
        for i in range(15):
            base = np.full((120, 160), 21.0, dtype=np.float32)
            clean = base + rng.normal(0.0, 0.20, size=(120, 160)).astype(np.float32)
            noisy = base + rng.normal(0.0, 1.50, size=(120, 160)).astype(np.float32)
            clean_frames.append(parse_spi_frame(encode_spi_frame(clean, frame_counter=i + 1, timestamp_ms=(i + 1) * 200), verify_crc=True))
            noisy_frames.append(parse_spi_frame(encode_spi_frame(noisy, frame_counter=i + 1, timestamp_ms=(i + 1) * 200), verify_crc=True))

        res_clean = estimate_temporal_noise(clean_frames)
        res_noisy = estimate_temporal_noise(noisy_frames)
        self.assertEqual(res_clean["grade"], "GOOD")
        self.assertAlmostEqual(res_clean["noise_std_c"], 0.20, delta=0.06)
        self.assertEqual(res_noisy["grade"], "HIGH_NOISE_UNFILTERED")
        self.assertAlmostEqual(res_noisy["noise_std_c"], 1.50, delta=0.18)

    def test_one_click_directory_diagnostics_and_markdown_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = materialize_scenario_dataset("sim_ltc_real_service", root / "samples", config_store_path=root)
            raws, cfg = generate_scenario_frames("sim_ltc_real_service", seed=2026)
            diag = diagnose_bin_directory(out_dir, cfg, audit_mode="service_order", profile_id="demo_quick")
            self.assertEqual(diag["native_run"]["compliance_demo"]["overall_verdict"], "DETERMINISTIC_PASS")
            self.assertEqual(diag["noise"]["grade"], "GOOD")
            self.assertGreaterEqual(len(diag["fps_stress"]), 1)
            self.assertTrue(all(r["verdict_matches_native"] for r in diag["fps_stress"]))

            md = render_diagnostic_markdown(diag)
            self.assertIn("核心体检结论", md)
            self.assertIn("弱网降帧一致性压测", md)
            self.assertIn("DETERMINISTIC_PASS", md)

    def test_stratified_ground_truth_evaluator_d06_metrics(self) -> None:
        raws, cfg = generate_scenario_frames("sim_ltc_fall_emergency", seed=2026)
        frames = [parse_spi_frame(r, verify_crc=True) for r in raws]
        # Construct ground-truth annotations aligned with sim_ltc_fall_emergency timeline
        ann_frames = []
        for i in range(len(frames)):
            t = i * 0.2
            if t < 4.0:
                ann_frames.append({"frame_index": i, "persons": [{"gt_id": 1, "bbox": [22, 72, 68, 92], "posture": "LYING_IN_BED"}]})
            elif t < 10.0:
                x = int(68.0 + ((t - 4.0) / 6.0) * 48.0)
                ann_frames.append({"frame_index": i, "persons": [{"gt_id": 1, "bbox": [x - 10, 48, x + 10, 92], "posture": "STANDING"}]})
            elif t >= 11.4:
                ann_frames.append({"frame_index": i, "persons": [{"gt_id": 1, "bbox": [94, 88, 138, 108], "posture": "LYING_FLOOR"}]})

        annotations = {
            "frames": ann_frames,
            "events": [{"type": "FALL", "gt_id": 1, "start_s": 10.0, "ground_impact_s": 11.2, "end_s": 22.0}],
            "expected_ltc": {"fake_disability": "DETERMINISTIC_PASS"},
        }
        ev = evaluate_against_annotations(frames, annotations, cfg, audit_mode="auto", profile_id="demo_quick")
        self.assertGreater(ev["detection_tracking"]["recall"], 0.90)
        self.assertEqual(ev["detection_tracking"]["id_switches"], 0)
        self.assertGreater(ev["posture"]["macro_f1"], 0.80)
        self.assertEqual(ev["fall"]["confirmed_recall"], 1.0)
        self.assertEqual(ev["fall"]["fp_count"], 0)
        self.assertTrue(ev["ltc_comparison"]["fake_disability"]["matched"])

    def test_full_algorithm_stress_suite_passes(self) -> None:
        suite = run_algorithm_stress_suite(seed=2026)
        self.assertTrue(suite["all_passed"], msg=str([c for c in suite["cases"] if not c["passed"]]))
        self.assertGreaterEqual(suite["total_cases"], 11)

    def test_auto_sw_denoise_engages_on_high_noise_and_bypasses_clean_stream(self) -> None:
        rng = np.random.default_rng(101)
        cfg = AnalyticsConfig(mount_mode="top_down", auto_denoise_high_noise=True)
        det = ThermalHumanDetector(cfg)
        # Clean stream (~0.20C noise) -> software temporal EMA must stay bypassed
        for _ in range(8):
            clean = np.full((120, 160), 20.0, dtype=np.float32) + rng.normal(0.0, 0.20, (120, 160)).astype(np.float32)
            det.detect(clean, dt_s=0.2)
        self.assertFalse(det.last_sw_denoise_active)

        # Switch to unfiltered 1.5C snow -> auto_denoise must engage automatically with 0 FP
        fp = 0
        for _ in range(12):
            noisy = np.full((120, 160), 14.5, dtype=np.float32) + rng.normal(0.0, 1.55, (120, 160)).astype(np.float32)
            if det.detect(noisy, dt_s=0.2):
                fp += 1
        self.assertTrue(det.last_sw_denoise_active)
        self.assertEqual(fp, 0)

        # Switch back to hardware-filtered clean stream -> must disengage automatically
        for _ in range(25):
            clean = np.full((120, 160), 14.5, dtype=np.float32) + rng.normal(0.0, 0.18, (120, 160)).astype(np.float32)
            det.detect(clean, dt_s=0.2)
        self.assertFalse(det.last_sw_denoise_active)

    def test_winter_cold_room_blanket_detection_and_cooling_mattress_rejection(self) -> None:
        rng = np.random.default_rng(202)
        bed = BedROI(30, 20, 110, 108)
        cfg = AnalyticsConfig(mount_mode="top_down", bed_roi=bed)
        det = ThermalHumanDetector(cfg)

        # 1) Motionless blanketed human in 14C winter room (surface ~24.8C, +10.8C above floor)
        #    Must remain detected over 100 frames (20s) without being absorbed into background!
        hits = 0
        for _ in range(100):
            img = np.full((120, 160), 14.0, dtype=np.float32) + rng.normal(0.0, 0.25, (120, 160)).astype(np.float32)
            yy, xx = np.ogrid[:120, :160]
            body = ((xx - 65) / 24.0) ** 2 + ((yy - 68) / 14.0) ** 2 <= 1.0
            core = ((xx - 52) / 9.0) ** 2 + ((yy - 72) / 8.0) ** 2 <= 1.0
            img[body] += 8.2
            img[core] = np.maximum(img[core], 24.8)
            dets = det.detect(img, dt_s=0.2)
            if len(dets) >= 1:
                hits += 1
        self.assertGreaterEqual(hits, 95)

        # 2) After patient leaves, empty cooling mattress at 19.2C in 14C room must yield 0 detections
        det_empty = ThermalHumanDetector(cfg)
        empty_fp = 0
        for _ in range(15):
            img = np.full((120, 160), 14.0, dtype=np.float32) + rng.normal(0.0, 0.25, (120, 160)).astype(np.float32)
            yy, xx = np.ogrid[:120, :160]
            imprint = ((xx - 68) / 26.0) ** 2 + ((yy - 66) / 16.0) ** 2 <= 1.0
            img[imprint] += 5.0  # 19.0C residual bed heat
            if det_empty.detect(img, dt_s=0.2):
                empty_fp += 1
        self.assertEqual(empty_fp, 0)

    def test_camera_handling_closeup_guard_prevents_fp_and_bg_poisoning(self) -> None:
        cfg = AnalyticsConfig(mount_mode="top_down")
        det = ThermalHumanDetector(cfg)
        # First 5 frames: handheld close-up face covering 70% of frame at 34C
        for _ in range(5):
            closeup = np.full((120, 160), 34.0, dtype=np.float32)
            closeup[:30, :30] = 20.0
            dets = det.detect(closeup, dt_s=0.2)
            self.assertEqual(dets, [])
            self.assertTrue(det.last_camera_handling)
            self.assertIsNone(det.bg)

        # Next frame: normal 15C room -> bg initializes cleanly near 15C, not poisoned to 34C
        room = np.full((120, 160), 15.0, dtype=np.float32)
        det.detect(room, dt_s=0.2)
        self.assertFalse(det.last_camera_handling)
        self.assertIsNotNone(det.bg)
        assert det.bg is not None
        self.assertLess(float(det.bg.mean()), 16.5)

        # Pipeline must also clear any existing coasting tracks immediately when a close-up
        # camera-handling frame arrives (~25% pixels >= 29C), leaving 0 boxes on screen.
        pipe = ThermalAnalyticsPipeline(AnalyticsConfig(mount_mode="side_angled"))
        rng = np.random.default_rng(505)
        for i in range(6):
            img = render_synthetic_temp_frame(
                [SimPerson(cx=80.0, cy=72.0, posture="standing", head_temp_c=34.5)],
                rng=rng,
            )
            fr = parse_spi_frame(encode_spi_frame(img, frame_counter=i + 1, timestamp_ms=(i + 1) * 200), verify_crc=True)
            res = pipe.process_frame(fr, frame_index=i, extract_matte=False)
        self.assertGreaterEqual(res["person_count"], 1)

        mid_closeup = np.full((120, 160), 18.0, dtype=np.float32)
        mid_closeup[20:80, 40:120] = 33.5  # 25% of frame >= 29C -> camera handling
        fr_ch = parse_spi_frame(encode_spi_frame(mid_closeup, frame_counter=7, timestamp_ms=1400), verify_crc=True)
        res_ch = pipe.process_frame(fr_ch, frame_index=6, extract_matte=False)
        self.assertTrue(res_ch["camera_handling"])
        self.assertEqual(res_ch["person_count"], 0)
        self.assertEqual(res_ch["tracks"], [])

    def test_polygon_bed_roi_mask_distance_and_serialization(self) -> None:
        poly = [(28, 78), (82, 22), (114, 48), (60, 106)]
        bed = BedROI(0, 0, 1, 1, polygon=poly).normalized()
        self.assertTrue(bed.has_polygon)
        d = bed.to_dict()
        self.assertIn("polygon", d)
        restored = BedROI.from_dict(d)
        self.assertIsNotNone(restored)
        assert restored is not None
        self.assertEqual(restored.polygon, bed.polygon)

        mask = bed.build_mask()
        # Center of diagonal bed is inside; upper-left corner of bounding box (30, 25) is outside!
        self.assertTrue(bool(mask[64, 70]))
        self.assertFalse(bool(mask[25, 30]))
        self.assertEqual(bed.distance_to_point(70.0, 64.0), 0.0)
        self.assertGreater(bed.distance_to_point(30.0, 25.0), 15.0)

    def test_in_bed_blanket_occlusion_dropout_does_not_count_self_room_leave(self) -> None:
        cfg = AnalyticsConfig(mount_mode="top_down", bed_roi=DEFAULT_SCENARIO_BED, bed_debounce_s=0.8)
        pipe = ThermalAnalyticsPipeline(cfg)
        rng = np.random.default_rng(303)
        # 1) Patient in bed for 3s -> confirmed IN_BED
        for i in range(15):
            img = render_synthetic_temp_frame(
                [SimPerson(cx=44.0, cy=82.0, posture="lying_h", blanket_cover=True)],
                bed_roi=DEFAULT_SCENARIO_BED,
                rng=rng,
            )
            fr = parse_spi_frame(encode_spi_frame(img, frame_counter=i + 1, timestamp_ms=(i + 1) * 200), verify_crc=True)
            pipe.process_frame(fr, frame_index=i, extract_matte=False)
        self.assertEqual(pipe.bed.state, "IN_BED")

        # 2) Direct blanket occlusion -> empty detections for 3s (never observed OUT_OF_BED!)
        for j in range(15):
            idx = 15 + j
            img = render_synthetic_temp_frame([], bed_roi=DEFAULT_SCENARIO_BED, rng=rng)
            fr = parse_spi_frame(encode_spi_frame(img, frame_counter=idx + 1, timestamp_ms=(idx + 1) * 200), verify_crc=True)
            pipe.process_frame(fr, frame_index=idx, extract_matte=False)
        self.assertEqual(pipe.bed.state, "EMPTY")
        self.assertEqual(pipe.bed.self_exit_room_leave_count, 0)

    def test_auto_care_visit_bridges_brief_occlusion_and_bottom_cropped_seated_posture(self) -> None:
        # Part A: Bottom-border cropped seated head+shoulders must NOT be labeled LYING_FLOOR
        cfg_side = AnalyticsConfig(mount_mode="side_angled")
        tr_crop = Track(
            track_id=1,
            created_at_s=0.0,
            last_seen_s=0.0,
            x0=60,
            y0=92,
            x1=98,
            y1=119,
            cx=79.0,
            cy=106.0,
            aspect_ratio=39.0 / 28.0,
            orientation_deg=55.0,
            bed_overlap=0.0,
        )
        self.assertEqual(classify_posture(tr_crop, cfg_side), "SITTING")

        # Part B: Real care visit with a 5s mid-visit single-person occlusion stays ONE VERIFIED_GENUINE visit
        cfg = AnalyticsConfig(
            mount_mode="side_angled",
            bed_roi=DEFAULT_SCENARIO_BED,
            service_min_duration_s=12.0,
            service_auto_gap_close_s=10.0,
        )
        pipe = ThermalAnalyticsPipeline(cfg)
        rng = np.random.default_rng(404)
        for i in range(145):  # 29s @ 5 FPS
            t = i * 0.2
            ps = [SimPerson(cx=44.0, cy=82.0, posture="lying_h", blanket_cover=True)]
            # Caregiver present t=1..9s (8s), occluded t=9..14s (5s < 10s), returns t=14..23s (9s -> total 17s!)
            if (1.0 <= t < 9.0) or (14.0 <= t < 23.0):
                ps.append(SimPerson(cx=86.0 + 3.0 * np.sin(t * 2.0), cy=74.0, posture="standing", head_temp_c=34.8))
            img = render_synthetic_temp_frame(ps, bed_roi=DEFAULT_SCENARIO_BED, rng=rng)
            fr = parse_spi_frame(encode_spi_frame(img, frame_counter=i + 1, timestamp_ms=(i + 1) * 200), verify_crc=True)
            pipe.process_frame(fr, frame_index=i, extract_matte=False)
        pipe.ltc.finalize_offline_audit(emit_fn=pipe._emit_event)
        srv = pipe.ltc.summary(pipe.bed.summary())["fake_service"]
        self.assertEqual(srv["verdict"], "VERIFIED_GENUINE")
        self.assertGreaterEqual(srv["multi_person_s"], 14.0)
        self.assertEqual(len(pipe.ltc.completed_service_audits), 1)

    def test_v12_solo_in_bed_exposed_hand_never_forges_caregiver_visit(self) -> None:
        bed = BedROI(28, 22, 81, 115)
        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=bed, service_min_duration_s=12.0)
        pipe = ThermalAnalyticsPipeline(cfg)
        rng = np.random.default_rng(1201)
        yy, xx = np.ogrid[:120, :160]
        for i in range(110):  # 22s @ 5 FPS
            img = np.full((120, 160), 14.3, dtype=np.float32) + rng.normal(0.0, 0.25, (120, 160)).astype(np.float32)
            # Solo lying patient head+torso inside bed (max ~30.5C, ~650 px)
            body = ((xx - 54.0) / 17.0) ** 2 + ((yy - 86.0) / 14.0) ** 2 <= 1.0
            head = ((xx - 52.0) / 7.5) ** 2 + ((yy - 82.0) / 6.5) ** 2 <= 1.0
            img[body] = np.maximum(img[body], 23.5)
            img[head] = np.maximum(img[head], 30.5)
            # Detached bare warm hand sticking out of blanket ~12px away inside bed (65 px, 26.5C)
            hand = ((xx - 65.0) / 6.0) ** 2 + ((yy - 56.0) / 3.5) ** 2 <= 1.0
            img[hand] = np.maximum(img[hand], 26.5)
            fr = parse_spi_frame(encode_spi_frame(img, frame_counter=i + 1, timestamp_ms=(i + 1) * 200), verify_crc=True)
            pipe.process_frame(fr, frame_index=i, extract_matte=False)

        pipe.ltc.finalize_offline_audit(emit_fn=pipe._emit_event)
        ltc = pipe.ltc.summary(pipe.bed.summary())
        self.assertEqual(ltc["max_concurrent_persons"], 1)
        self.assertEqual(ltc["fake_service"]["multi_person_s"], 0.0)
        self.assertNotEqual(ltc["fake_service"]["verdict"], "VERIFIED_GENUINE")

    def test_v12_foreshortened_fall_along_camera_axis_confirmed_and_bend_down_rejected(self) -> None:
        bed = BedROI(28, 22, 81, 115)
        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=bed, fall_confirm_s=1.6, fall_recovery_s=1.8)
        pipe = ThermalAnalyticsPipeline(cfg)
        rng = np.random.default_rng(1202)
        yy, xx = np.ogrid[:120, :160]

        def render_box_human(x0: float, y0: float, x1: float, y1: float, core_t: float, tilt_dx: float = 0.0) -> np.ndarray:
            img = np.full((120, 160), 14.6, dtype=np.float32) + rng.normal(0.0, 0.22, (120, 160)).astype(np.float32)
            cx = 0.5 * (x0 + x1)
            cy = 0.5 * (y0 + y1)
            rx = max(4.0, 0.5 * (x1 - x0))
            ry = max(4.0, 0.5 * (y1 - y0))
            # Slightly tilted ellipse simulating foreshortened/curled human body
            x_shift = (yy - cy) * tilt_dx / max(1.0, ry)
            body = (((xx - cx - x_shift) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
            core = (((xx - (cx - rx * 0.25)) / max(4.0, rx * 0.35)) ** 2 + ((yy - (y0 + ry * 0.45)) / max(4.0, ry * 0.30)) ** 2) <= 1.0
            img[body] = np.maximum(img[body], 22.8)
            img[core] = np.maximum(img[core], core_t)
            return img

        # Phase 1: Standing upright (0..3s) -> 2: Collapse toward camera in winter coat (3..4.6s, 24.5C)
        # -> 3: Immobile curled on floor (4.6..9.6s, w=39, h=50, ar=0.78, y0=68..118)
        # -> 4: Smoothly stand back up (9.6..10.6s) & stay standing (10.6..13.6s)
        # -> 5: Bend/squat mid-frame negative test (13.6..16.8s) -> stand up
        for i in range(98):  # 19.6s @ 5 FPS
            t = i * 0.2
            if t < 3.0:
                img = render_box_human(114, 2, 144, 80, core_t=28.0, tilt_dx=0.0)
            elif t < 4.6:
                f = (t - 3.0) / 1.6
                img = render_box_human(114 - 10 * f, 2 + 66 * f, 144 - 3 * f, 80 + 38 * f, core_t=24.6, tilt_dx=8.0 * f)
            elif t < 9.6:
                img = render_box_human(103, 68, 141, 118, core_t=26.8, tilt_dx=10.0)
            elif t < 10.6:
                f = (t - 9.6) / 1.0
                img = render_box_human(103 + 11 * f, 68 - 66 * f, 141 + 3 * f, 118 - 38 * f, core_t=27.8, tilt_dx=10.0 * (1.0 - f))
            elif t < 13.6:
                img = render_box_human(114, 2, 144, 80, core_t=28.2, tilt_dx=0.0)
            elif t < 16.8:
                # Mid-frame bend/squat (y0=40, y1=92 -> not floor-lying!)
                img = render_box_human(104, 40, 152, 92, core_t=26.5, tilt_dx=6.0)
            else:
                img = render_box_human(114, 2, 144, 80, core_t=28.2, tilt_dx=0.0)
            fr = parse_spi_frame(encode_spi_frame(img, frame_counter=i + 1, timestamp_ms=(i + 1) * 200), verify_crc=True)
            pipe.process_frame(fr, frame_index=i, extract_matte=False)

        ev_types = [e.event_type for e in pipe._events]
        self.assertEqual(pipe.fall.confirmed_falls_total, 1)
        self.assertIn("FALL_CONFIRMED", ev_types)
        self.assertIn("FALL_RECOVERED", ev_types)

    def test_v12_moving_upper_border_human_preserved_while_static_ceiling_lamp_rejected(self) -> None:
        cfg = AnalyticsConfig(mount_mode="side_angled")
        det = ThermalHumanDetector(cfg)
        rng = np.random.default_rng(1203)
        yy, xx = np.ogrid[:120, :160]
        detected_moving = 0
        lamp_fp = 0
        for i in range(14):
            img = np.full((120, 160), 15.0, dtype=np.float32) + rng.normal(0.0, 0.2, (120, 160)).astype(np.float32)
            # Static ceiling downlight top-left (must stay rejected)
            img[2:20, 18:36] = np.maximum(img[2:20, 18:36], 30.2)
            # Moving person walking near upper-right edge (y=1..38)
            cx = 92.0 + i * 3.5
            body = (((xx - cx) / 10.0) ** 2 + ((yy - 19.0) / 18.0) ** 2) <= 1.0
            head = (((xx - cx) / 5.0) ** 2 + ((yy - 9.0) / 5.0) ** 2) <= 1.0
            img[body] = np.maximum(img[body], 23.5)
            img[head] = np.maximum(img[head], 29.0)
            dets = det.detect(img, dt_s=0.15)
            for d in dets:
                if d.cx < 55:
                    lamp_fp += 1
                elif d.cx >= 80:
                    detected_moving += 1
        self.assertEqual(lamp_fp, 0)
        self.assertGreaterEqual(detected_moving, 8)

    def test_v12_border_adjacent_bed_rapid_exit_counts_autonomous_leave(self) -> None:
        bed = BedROI(28, 22, 81, 115)
        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=bed, bed_debounce_s=0.8)
        pipe = ThermalAnalyticsPipeline(cfg)
        rng = np.random.default_rng(1204)
        yy, xx = np.ogrid[:120, :160]
        for i in range(42):  # 8.4s @ 5 FPS
            t = i * 0.2
            img = np.full((120, 160), 15.0, dtype=np.float32) + rng.normal(0.0, 0.2, (120, 160)).astype(np.float32)
            if t < 3.0:
                # Lying squarely inside bed
                body = (((xx - 55.0) / 16.0) ** 2 + ((yy - 68.0) / 22.0) ** 2) <= 1.0
                img[body] = np.maximum(img[body], 31.0)
            elif t < 5.0:
                # Getting up & stepping off top edge of camera (y0=1, partial bed overlap ~0.55)
                f = (t - 3.0) / 2.0
                cy = 42.0 - 20.0 * f
                body = (((xx - (55.0 + 12.0 * f)) / 14.0) ** 2 + ((yy - cy) / 24.0) ** 2) <= 1.0
                img[body] = np.maximum(img[body], 31.0)
            # else t >= 5.0: empty room (person walked out top frame border)
            fr = parse_spi_frame(encode_spi_frame(img, frame_counter=i + 1, timestamp_ms=(i + 1) * 200), verify_crc=True)
            pipe.process_frame(fr, frame_index=i, extract_matte=False)

        bed_sum = pipe.bed.summary()
        self.assertEqual(bed_sum["state"], "EMPTY")
        self.assertEqual(bed_sum["autonomous_bed_exit_count"], 1)
        self.assertEqual(bed_sum["self_exit_room_leave_count"], 1)


if __name__ == "__main__":
    unittest.main()
