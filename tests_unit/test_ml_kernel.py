"""Unit tests for the lightweight ML kernel (features, ONNX runtime, detector, action TCN, integration)."""

from __future__ import annotations

import base64
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_kit.analytics.behavior import (
    FallDetector,
    LtcTriFraudEngine,
    assign_roles,
    update_track_posture,
)
from thermal_kit.analytics.config import AnalyticsConfig, AnalyticsConfigStore, BedROI
from thermal_kit.analytics.detector import Detection, ThermalHumanDetector
from thermal_kit.analytics.ml_action import (
    ACTION_EVENT_NAMES,
    ACTION_FEATURE_DIM,
    ACTION_POSTURE_CLASSES,
    ACTION_WINDOW_LEN,
    MlActionClassifier,
    build_track_sequence,
)
from thermal_kit.analytics.ml_detector import MlThermalDetector
from thermal_kit.analytics.ml_features import FeaturePacket, ThermalFeatureExtractor
from thermal_kit.analytics.ml_runtime import get_ml_runtime_status, is_ml_available, load_ort_session
from thermal_kit.analytics.person_matte import PersonMatteExtractor
from thermal_kit.analytics.pipeline import ThermalAnalyticsPipeline
from thermal_kit.analytics.simulator import DEFAULT_SCENARIO_BED, SimPerson, encode_spi_frame, render_synthetic_temp_frame
from thermal_kit.analytics.tracker import MultiPersonTracker, Track, TrackSample
from thermal_kit.protocol import parse_spi_frame


class TestMlConfigAndFeatureFrontend(unittest.TestCase):
    def test_config_ml_fields_validation_and_persistence(self) -> None:
        cfg = AnalyticsConfig.from_dict({
            "perception_backend": "ml",
            "device_profile": "portable_ir_service",
            "ml_person_thresh": 0.5,
            "ml_bed_thresh": 0.42,
            "ml_center_thresh": 0.38,
        })
        self.assertEqual(cfg.perception_backend, "ml")
        self.assertEqual(cfg.device_profile, "portable_ir_service")
        self.assertAlmostEqual(cfg.ml_person_thresh, 0.5, places=6)
        self.assertAlmostEqual(cfg.ml_bed_thresh, 0.42, places=6)
        self.assertAlmostEqual(cfg.ml_center_thresh, 0.38, places=6)

        bad = AnalyticsConfig.from_dict({
            "perception_backend": "bogus",
            "device_profile": "unknown",
        })
        self.assertEqual(bad.perception_backend, "auto")
        self.assertEqual(bad.device_profile, "fixed_dual_modal")

        with tempfile.TemporaryDirectory() as tmp:
            store = AnalyticsConfigStore(Path(tmp))
            saved = store.patch("device:TEST", {
                "perception_backend": "heuristic",
                "device_profile": "portable_ir_service",
            })
            self.assertEqual(saved.perception_backend, "heuristic")
            reloaded = AnalyticsConfigStore(Path(tmp)).get("device:TEST")
            self.assertEqual(reloaded.perception_backend, "heuristic")
            self.assertEqual(reloaded.device_profile, "portable_ir_service")

    def test_detection_and_tracker_ml_metadata_fields(self) -> None:
        det = Detection(
            x0=10, y0=20, x1=30, y1=80,
            cx=20.0, cy=50.0, head_x=20.0, head_y=25.0,
            area=600, max_temp_c=34.0, p95_temp_c=32.0, mean_temp_c=27.0,
            aspect_ratio=0.35, orientation_deg=5.0, bed_overlap=0.0, confidence=0.9,
            ml_bed_overlap=0.72,
        )
        self.assertAlmostEqual(det.ml_bed_overlap, 0.72, places=3)
        self.assertAlmostEqual(det.to_dict()["ml_bed_overlap"], 0.72, places=3)

        tracker = MultiPersonTracker(AnalyticsConfig(track_min_confirm_frames=1))
        tracks = tracker.update([det], dt_s=0.2, ambient_c=14.5)
        self.assertEqual(len(tracks), 1)
        tr = tracks[0]
        self.assertAlmostEqual(tr.ml_bed_overlap, 0.72, places=3)
        self.assertEqual(len(tr.history), 1)
        s0 = tr.history[-1]
        self.assertAlmostEqual(s0.ml_bed_overlap, 0.72, places=3)
        self.assertAlmostEqual(s0.ambient_c, 14.5, places=3)
        self.assertTrue(s0.is_hit)
        self.assertIsNone(tr.posture_probs)
        self.assertIsNone(tr.action_probs)

    def test_feature_extractor_6ch_bounds_closeup_guard_and_bed_memory_decay(self) -> None:
        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=BedROI(12, 54, 76, 108))
        fe = ThermalFeatureExtractor(cfg)

        # 1. Close-up camera handling guard must not initialize bg
        closeup = np.full((120, 160), 34.0, dtype=np.float32)
        closeup[:20, :20] = 18.0
        pkt_ch = fe.extract(closeup, dt_s=0.2)
        self.assertIsInstance(pkt_ch, FeaturePacket)
        self.assertTrue(pkt_ch.camera_handling)
        self.assertIsNone(fe.bg)

        # 2. Normal 14C cold room with warm human + bed prior -> (6, 120, 160) float32
        room = np.full((120, 160), 14.0, dtype=np.float32)
        room[60:95, 25:65] = 28.0
        pkt = fe.extract(room, dt_s=0.2)
        self.assertEqual(pkt.tensor.shape, (6, 120, 160))
        self.assertEqual(pkt.tensor.dtype, np.float32)
        self.assertFalse(pkt.camera_handling)
        assert cfg.bed_roi is not None
        self.assertEqual(int(pkt.tensor[5].sum()), cfg.bed_roi.area)

        # 3. update_state builds bed_memory & protects bg inside bed_zone
        bed_prob = np.zeros((120, 160), dtype=np.float32)
        bed_prob[54:109, 12:77] = 0.9
        person_prob = np.zeros((120, 160), dtype=np.float32)
        person_prob[60:90, 25:55] = 0.9
        for _ in range(15):
            pkt = fe.extract(room, dt_s=0.2)
            fe.update_state(pkt, person_prob, bed_prob, dt_s=0.2)
        mem_peak = float(fe.bed_memory[70, 40])
        self.assertGreater(mem_peak, 0.4)
        assert fe.bg is not None
        self.assertLess(float(fe.bg[70, 40]), 17.5)

        # 4. Cooling empty room for 10s -> bed_memory decays slowly (half-life ~60s)
        empty = np.full((120, 160), 14.0, dtype=np.float32)
        zeros = np.zeros((120, 160), dtype=np.float32)
        for _ in range(50):
            pkt_e = fe.extract(empty, dt_s=0.2)
            fe.update_state(pkt_e, zeros, zeros, dt_s=0.2)
        mem_after = float(fe.bed_memory[70, 40])
        self.assertGreater(mem_after, 0.25)
        self.assertLess(mem_after, mem_peak)


class _DummyInputMeta:
    def __init__(self, name: str) -> None:
        self.name = name


class _MockSceneSession:
    """Deterministic fake ONNX session emitting exact sem_logits, center_logits, offset_map."""

    def __init__(self, sem: np.ndarray, centers: np.ndarray, offsets: np.ndarray) -> None:
        self._sem = sem.astype(np.float32)
        self._centers = centers.astype(np.float32)
        self._offsets = offsets.astype(np.float32)

    def get_inputs(self) -> list[_DummyInputMeta]:
        return [_DummyInputMeta("x")]

    def run(self, _output_names, feed: dict[str, np.ndarray]):
        assert feed["x"].shape == (1, 6, 120, 160)
        return [self._sem, self._centers, self._offsets]


class _MockActionSession:
    def get_inputs(self) -> list[_DummyInputMeta]:
        return [_DummyInputMeta("seq")]

    def run(self, _output_names, feed: dict[str, np.ndarray]):
        seq = feed["seq"]
        n = seq.shape[0]
        assert seq.shape == (n, ACTION_WINDOW_LEN, ACTION_FEATURE_DIM)
        post = np.tile(np.array([[3.0, 0.2, 0.1, -1.0]], dtype=np.float32), (n, 1))
        act = np.tile(np.array([[-2.0, -1.5, 2.5]], dtype=np.float32), (n, 1))
        return [post, act]


class TestMlRuntimeDetectorAndAction(unittest.TestCase):
    def test_ml_runtime_graceful_fallback_when_models_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_s = Path(tmp) / "missing_scene.onnx"
            p_a = Path(tmp) / "missing_action.onnx"
            self.assertFalse(is_ml_available(scene_path=p_s, action_path=p_a))
            self.assertIsNone(load_ort_session(p_s))
            status = get_ml_runtime_status(scene_path=p_s, action_path=p_a)
            self.assertFalse(status["available"])
            self.assertIn("ort_installed", status)

    def test_ml_detector_separates_bed_warmth_and_splits_two_touching_people_via_offsets(self) -> None:
        # Scene: bed warmth block at x=15..60, y=55..100 (class 1),
        # two touching standing/leaning people at x=65..84 (center ~74,50) & x=85..105 (center ~95,50)
        sem = np.full((1, 3, 120, 160), -4.0, dtype=np.float32)
        sem[0, 0] = 3.0  # background default
        # Cooling mattress imprint (class 1)
        sem[0, 0, 55:100, 15:60] = -3.0
        sem[0, 1, 55:100, 15:60] = 4.0
        # Two touching person blobs (class 2)
        sem[0, 0, 25:76, 65:106] = -3.0
        sem[0, 2, 25:76, 65:106] = 4.0

        centers = np.full((1, 2, 60, 80), -6.0, dtype=np.float32)
        # Center peaks at full-res (74, 50) -> (hx=37, hy=25) and (95, 50) -> (hx=47, hy=25)
        centers[0, 0, 25, 37] = 5.0
        centers[0, 0, 25, 47] = 4.6
        # Head peaks at (74, 30) -> (hx=37, hy=15) and (95, 30) -> (hx=47, hy=15)
        centers[0, 1, 15, 37] = 5.0
        centers[0, 1, 15, 47] = 5.0

        offsets = np.zeros((1, 2, 60, 80), dtype=np.float32)
        hy_grid, hx_grid = np.mgrid[0:60, 0:80]
        x_full = hx_grid * 2.0 + 0.5
        y_full = hy_grid * 2.0 + 0.5
        left_half = x_full < 85.0
        target_cx = np.where(left_half, 74.0, 95.0)
        target_cy = 50.0
        offsets[0, 0] = (target_cx - x_full) / 40.0
        offsets[0, 1] = (target_cy - y_full) / 40.0

        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=None, perception_backend="ml")
        det = MlThermalDetector(cfg, scene_session=_MockSceneSession(sem, centers, offsets))

        frame = np.full((120, 160), 15.0, dtype=np.float32)
        frame[55:100, 15:60] = 24.5  # warm cooling mattress
        frame[25:76, 65:106] = 31.0  # two touching people
        frame[26:36, 70:79] = 34.5
        frame[26:36, 91:100] = 34.2

        dets = det.detect(frame, dt_s=0.2)
        self.assertEqual(len(dets), 2)
        self.assertLess(dets[0].cx, dets[1].cx)
        self.assertTrue(all(d.bed_overlap == 0.0 for d in dets))  # strict BedROI=None contract
        self.assertIsNotNone(det.last_bed_mask)
        assert det.last_bed_mask is not None
        self.assertGreater(int(det.last_bed_mask.sum()), 1500)
        # Ensure bed warmth pixels were NOT included in confirmed human mask
        assert det.last_confirmed_human_mask is not None
        self.assertEqual(int(det.last_confirmed_human_mask[60:95, 20:55].sum()), 0)
        # Verify compressed 40x30 separation payload
        sep = det.last_scene_separation
        self.assertIsNotNone(sep)
        assert sep is not None
        self.assertGreater(sep["bed_pixels"], 1500)
        self.assertGreater(sep["person_pixels"], 1500)
        raw_40x30 = np.frombuffer(base64.b64decode(sep["mask_40x30_b64"]), dtype=np.uint8)
        self.assertEqual(raw_40x30.size, 1200)
        self.assertTrue(set(np.unique(raw_40x30)).issubset({0, 1, 2}))

    def test_ml_detector_cooling_mattress_without_people_yields_zero_detections(self) -> None:
        sem = np.full((1, 3, 120, 160), -4.0, dtype=np.float32)
        sem[0, 0] = 3.0
        sem[0, 0, 50:105, 20:80] = -3.0
        sem[0, 1, 50:105, 20:80] = 4.0
        centers = np.full((1, 2, 60, 80), -6.0, dtype=np.float32)
        offsets = np.zeros((1, 2, 60, 80), dtype=np.float32)

        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=None, device_profile="portable_ir_service")
        det = MlThermalDetector(cfg, scene_session=_MockSceneSession(sem, centers, offsets))
        img = np.full((120, 160), 14.5, dtype=np.float32)
        img[50:105, 20:80] = 24.0
        dets = det.detect(img, dt_s=0.2)
        self.assertEqual(dets, [])
        assert det.last_scene_separation is not None
        self.assertGreater(det.last_scene_separation["bed_pixels"], 2000)
        self.assertEqual(det.last_scene_separation["person_pixels"], 0)

    def test_ml_action_sequence_packing_padding_coasting_and_batch_inference(self) -> None:
        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=BedROI(12, 54, 76, 108))
        tr = Track(
            track_id=7, created_at_s=0.0, last_seen_s=0.6,
            x0=90, y0=30, x1=115, y1=95, cx=102.5, cy=62.5,
            vx=5.0, vy=1.0, head_x=102.0, head_y=36.0,
            area=900, max_temp_c=34.0, aspect_ratio=0.4, orientation_deg=8.0,
            bed_overlap=0.0, ml_bed_overlap=0.1, hits=3, missed_frames=2, confirmed=True,
        )
        for k in range(3):
            tr.history.append(
                TrackSample(
                    t_s=0.2 * k, cx=100.0 + k, cy=62.0, head_x=100.0 + k, head_y=36.0,
                    x0=90, y0=30, x1=115, y1=95, width=26, height=66,
                    area=900, aspect_ratio=0.4, orientation_deg=8.0,
                    max_temp_c=34.0, bed_overlap=0.0, speed_px_s=5.0, vy_px_s=0.5,
                    ml_bed_overlap=0.1, ambient_c=16.0, is_hit=True,
                )
            )
        seq = build_track_sequence(tr, cfg)
        self.assertEqual(seq.shape, (ACTION_WINDOW_LEN, ACTION_FEATURE_DIM))
        self.assertEqual(seq.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(seq)))
        # Left-padded steps and coasting final step have valid_hit == 0.0; 3 real steps have 1.0
        self.assertEqual(float(seq[0, -1]), 0.0)
        self.assertEqual(float(seq[-1, -1]), 0.0)
        self.assertEqual(int((seq[:, -1] > 0.5).sum()), 3)

        clf = MlActionClassifier(cfg, action_session=_MockActionSession())
        preds = clf.predict_tracks([tr])
        self.assertIn(7, preds)
        p_probs, a_probs = preds[7]
        self.assertEqual(set(p_probs.keys()), set(ACTION_POSTURE_CLASSES))
        self.assertEqual(set(a_probs.keys()), set(ACTION_EVENT_NAMES))
        self.assertAlmostEqual(sum(p_probs.values()), 1.0, places=4)
        self.assertGreater(p_probs["STANDING"], 0.7)
        self.assertGreater(a_probs["bed_care"], 0.8)


class TestMlPipelineAndBehaviorIntegration(unittest.TestCase):
    def test_pipeline_backend_fallback_and_midstream_update_config_switch(self) -> None:
        cfg_auto = AnalyticsConfig(mount_mode="side_angled", bed_roi=DEFAULT_SCENARIO_BED, perception_backend="ml")
        with patch("thermal_kit.analytics.pipeline.is_ml_available", return_value=False):
            pipe = ThermalAnalyticsPipeline(cfg_auto)
            self.assertEqual(pipe.active_backend, "heuristic")
            self.assertIsInstance(pipe.detector, ThermalHumanDetector)
            img = render_synthetic_temp_frame(
                [SimPerson(cx=44.0, cy=82.0, posture="lying_h", blanket_cover=True)],
                bed_roi=DEFAULT_SCENARIO_BED,
                rng=np.random.default_rng(11),
            )
            fr = parse_spi_frame(encode_spi_frame(img, frame_counter=1, timestamp_ms=200), verify_crc=True)
            res = pipe.process_frame(fr, frame_index=0, extract_matte=False)
            self.assertEqual(res["engine_backend"], "heuristic")
            self.assertEqual(res["device_profile"], "fixed_dual_modal")

            # Mid-stream switch to portable_ir_service + heuristic -> ml (fallback cleanly)
            pipe.update_config(cfg_auto.updated({"perception_backend": "heuristic", "device_profile": "portable_ir_service"}))
            res2 = pipe.process_frame(fr, frame_index=1, extract_matte=False)
            self.assertEqual(res2["engine_backend"], "heuristic")
            self.assertEqual(res2["device_profile"], "portable_ir_service")

            # Switch back to ML with mocked available runtime & injected detectors
            pipe.update_config(cfg_auto.updated({"perception_backend": "ml", "device_profile": "fixed_dual_modal"}))
            self.assertEqual(pipe.active_backend, "heuristic")

    def test_fall_detector_ml_branch_respects_bed_exclusion_and_coasting_guard(self) -> None:
        cfg = AnalyticsConfig(
            mount_mode="side_angled",
            bed_roi=BedROI(10, 50, 70, 110),
            fall_confirm_s=1.0,
            fall_min_confirm_hits=2,
        )
        fd = FallDetector(cfg)
        events: list[str] = []

        def emit_fn(**kwargs) -> None:
            events.append(kwargs["event_type"])

        # 1) Inside BedROI -> NEVER triggers FALL_SUSPECTED even with high ML fall scores
        tr_bed = Track(
            track_id=1, created_at_s=0.0, last_seen_s=1.0,
            x0=15, y0=60, x1=65, y1=95, cx=40.0, cy=77.5,
            area=900, aspect_ratio=1.4, orientation_deg=75.0,
            bed_overlap=0.85, hits=8, confirmed=True,
            posture_probs={"STANDING": 0.02, "SITTING": 0.03, "LYING_IN_BED": 0.15, "LYING_FLOOR": 0.80},
            action_probs={"fall_impact": 0.92, "fall_down": 0.90, "bed_care": 0.0},
        )
        fd.update([tr_bed], dt_s=0.2, emit_fn=emit_fn)
        self.assertEqual(tr_bed.fall_state, "NORMAL")
        self.assertTrue(tr_bed.fall_cues.get("excluded_in_bed"))

        # 2) Upright off-bed -> collapse -> coasting frames do NOT advance immobile_s -> confirm on fresh hits
        tr_out = Track(
            track_id=2, created_at_s=0.0, last_seen_s=0.0,
            x0=100, y0=20, x1=122, y1=85, cx=111.0, cy=52.5,
            area=900, aspect_ratio=0.4, orientation_deg=5.0,
            bed_overlap=0.0, hits=8, confirmed=True,
            posture_probs={"STANDING": 0.95, "SITTING": 0.03, "LYING_IN_BED": 0.0, "LYING_FLOOR": 0.02},
            action_probs={"fall_impact": 0.05, "fall_down": 0.02, "bed_care": 0.0},
        )
        for k in range(4):
            tr_out.history.append(
                TrackSample(
                    t_s=0.2 * k, cx=111.0, cy=52.5, head_x=111.0, head_y=28.0,
                    x0=100, y0=20, x1=122, y1=85, width=23, height=66,
                    area=900, aspect_ratio=0.4, orientation_deg=5.0,
                    max_temp_c=34.0, bed_overlap=0.0, speed_px_s=2.0, vy_px_s=0.0,
                )
            )
        fd.update([tr_out], dt_s=0.2, emit_fn=emit_fn)
        self.assertEqual(tr_out.fall_state, "NORMAL")

        # Sudden fall collapse outside bed
        tr_out.x0, tr_out.y0, tr_out.x1, tr_out.y1 = 92, 82, 136, 110
        tr_out.cx, tr_out.cy, tr_out.aspect_ratio, tr_out.orientation_deg = 114.0, 96.0, 1.5, 80.0
        tr_out.posture_probs = {"STANDING": 0.02, "SITTING": 0.03, "LYING_IN_BED": 0.0, "LYING_FLOOR": 0.95}
        tr_out.action_probs = {"fall_impact": 0.94, "fall_down": 0.92, "bed_care": 0.0}
        fd.update([tr_out], dt_s=0.2, emit_fn=emit_fn)
        self.assertEqual(tr_out.fall_state, "FALL_SUSPECTED")
        self.assertTrue(tr_out.fall_cues.get("ml_backend"))

        # Coasting frames must freeze immobile timer
        imm_before = float(tr_out.fall_cues["immobile_s"])
        tr_out.missed_frames = 1
        for _ in range(4):
            fd.update([tr_out], dt_s=0.5, emit_fn=emit_fn)
            self.assertEqual(tr_out.fall_state, "FALL_SUSPECTED")
            self.assertEqual(float(tr_out.fall_cues["immobile_s"]), imm_before)

        # Fresh detections resume -> confirm fall
        tr_out.missed_frames = 0
        for _ in range(4):
            fd.update([tr_out], dt_s=0.4, emit_fn=emit_fn)
        self.assertEqual(tr_out.fall_state, "FALL_CONFIRMED")
        self.assertIn("FALL_CONFIRMED", events)

    def test_portable_ir_service_profile_verifies_care_without_manual_bed_roi(self) -> None:
        cfg = AnalyticsConfig(
            mount_mode="side_angled",
            bed_roi=None,
            device_profile="portable_ir_service",
            service_min_duration_s=2.0,
            service_min_bedside_ratio=0.35,
        )
        bed_mask = np.zeros((120, 160), dtype=bool)
        bed_mask[55:105, 20:75] = True
        p_patient = Track(
            track_id=1, created_at_s=0.0, last_seen_s=0.0,
            x0=25, y0=65, x1=70, y1=95, cx=47.0, cy=80.0,
            area=800, aspect_ratio=1.5, orientation_deg=80.0,
            bed_overlap=0.0, ml_bed_overlap=0.88, hits=5, confirmed=True,
        )
        p_care = Track(
            track_id=2, created_at_s=0.2, last_seen_s=0.2,
            x0=78, y0=35, x1=102, y1=95, cx=90.0, cy=65.0,
            vx=4.0, vy=1.0, area=900, aspect_ratio=0.42, orientation_deg=8.0,
            bed_overlap=0.0, ml_bed_overlap=0.12, hits=5, confirmed=True,
        )
        assign_roles([p_patient, p_care], cfg, assess_active=False)
        self.assertEqual(p_patient.role, "PATIENT")
        self.assertEqual(p_care.role, "CAREGIVER")

        ltc = LtcTriFraudEngine(cfg)
        ltc.start_service_session()
        for step in range(15):
            ltc.update(
                [p_patient, p_care],
                bed_summary={"bed_calibrated": False, "bed_occupancy_pct": 0.0, "autonomous_bed_exit_count": 0, "self_exit_room_leave_count": 0},
                dt_s=0.2,
                emit_fn=lambda **_kw: None,
                ml_bed_mask=bed_mask,
            )
        srv = ltc.stop_service_session()
        self.assertEqual(srv["verdict"], "VERIFIED_GENUINE")
        self.assertGreater(srv["bedside_care_s"], 2.0)

    def test_person_matte_uses_ml_person_prob_map_to_reject_warm_mattress(self) -> None:
        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=None)
        matte = PersonMatteExtractor(cfg)

        class _StubDet:
            last_t_med = None
            bg = np.full((120, 160), 15.0, dtype=np.float32)
            last_ambient_c = 15.0
            static_hot_age = np.zeros((120, 160), dtype=np.float32)
            last_confirmed_human_mask = np.zeros((120, 160), dtype=bool)
            last_person_prob_map = np.zeros((120, 160), dtype=np.float32)

        det = _StubDet()
        det.last_confirmed_human_mask[25:75, 90:120] = True
        det.last_person_prob_map[25:75, 90:120] = 0.92
        # Touching warm mattress residual right beside person (x=72..90, inside det_envelope!)
        det.last_person_prob_map[45:85, 72:90] = 0.03

        img = np.full((120, 160), 15.0, dtype=np.float32)
        img[45:85, 72:90] = 25.0  # warm mattress touching person edge
        img[25:75, 90:120] = 31.0  # person
        det_obj = Detection(
            x0=90, y0=25, x1=119, y1=74, cx=105.0, cy=50.0, head_x=105.0, head_y=32.0,
            area=1500, max_temp_c=31.0, p95_temp_c=31.0, mean_temp_c=31.0,
            aspect_ratio=0.6, orientation_deg=10.0, bed_overlap=0.0, confidence=0.95,
        )
        res = matte.extract(img, det, [det_obj])  # type: ignore[arg-type]
        self.assertTrue(res.has_person)
        self.assertEqual(int(res.alpha_u8[50:80, 74:86].max()), 0)
        self.assertGreater(int(res.alpha_u8[35:65, 95:115].min()), 180)


class TestLiveOnnxEndToEndSuite(unittest.TestCase):
    def test_shipped_onnx_weights_budgets_and_no_external_sidecar(self) -> None:
        from thermal_kit.analytics.ml_runtime import DEFAULT_ACTION_MODEL_PATH, DEFAULT_SCENE_MODEL_PATH

        self.assertTrue(DEFAULT_SCENE_MODEL_PATH.is_file())
        self.assertTrue(DEFAULT_ACTION_MODEL_PATH.is_file())
        self.assertFalse(DEFAULT_SCENE_MODEL_PATH.with_suffix(".onnx.data").exists())
        self.assertFalse(DEFAULT_ACTION_MODEL_PATH.with_suffix(".onnx.data").exists())
        self.assertLessEqual(DEFAULT_SCENE_MODEL_PATH.stat().st_size, 2 * 1024 * 1024)
        self.assertLessEqual(DEFAULT_ACTION_MODEL_PATH.stat().st_size, 512 * 1024)
        self.assertTrue(is_ml_available())

    def test_live_onnx_cooling_mattress_without_bed_roi_yields_bed_mask_and_zero_people(self) -> None:
        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=None, perception_backend="ml", device_profile="portable_ir_service")
        pipe = ThermalAnalyticsPipeline(cfg)
        self.assertEqual(pipe.active_backend, "ml")

        rng = np.random.default_rng(101)
        yy, xx = np.mgrid[0:120, 0:160].astype(np.float32)
        imprint = np.exp(-0.5 * (((xx - 48.0) / 14.0) ** 2 + ((yy - 82.0) / 7.5) ** 2)).astype(np.float32)

        res = {}
        for i in range(10):
            cooling = 7.2 * np.exp(-i / 18.0)
            img = (15.0 + cooling * imprint + rng.normal(0.0, 0.2, size=(120, 160))).astype(np.float32)
            fr = parse_spi_frame(encode_spi_frame(img, frame_counter=i + 1, timestamp_ms=200 * (i + 1)), verify_crc=False)
            res = pipe.process_frame(fr, frame_index=i, extract_matte=False)

        self.assertEqual(res["engine_backend"], "ml")
        self.assertEqual(res["person_count"], 0)
        sep = res["scene_separation"]
        self.assertIsNotNone(sep)
        self.assertGreater(sep["bed_pixels"], 0)

    def test_live_onnx_rejects_ceiling_lamp_and_splits_close_pair(self) -> None:
        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=BedROI(14, 54, 72, 112), perception_backend="ml")
        pipe = ThermalAnalyticsPipeline(cfg)
        rng = np.random.default_rng(202)
        yy, xx = np.mgrid[0:120, 0:160].astype(np.float32)
        lamp = 28.0 * np.exp(-0.5 * (((xx - 80.0) / 8.0) ** 2 + ((yy - 10.0) / 3.0) ** 2)).astype(np.float32)

        def _render_standing_person(cx: float, cy: float, t_amb: float, lean_dx: float) -> tuple[np.ndarray, np.ndarray]:
            def _ell(ecx: float, ecy: float, rx: float, ry: float, ang_deg: float = 0.0) -> np.ndarray:
                dx = xx - ecx
                dy = yy - ecy
                if abs(ang_deg) > 1e-3:
                    rad = np.deg2rad(ang_deg)
                    ca, sa = float(np.cos(rad)), float(np.sin(rad))
                    xr = dx * ca + dy * sa
                    yr = -dx * sa + dy * ca
                else:
                    xr, yr = dx, dy
                return (xr / max(1.0, rx)) ** 2 + (yr / max(1.0, ry)) ** 2

            head_x = cx + lean_dx * 0.65
            head_y = cy - 20.5
            ang = float(np.clip(lean_dx * 2.2, -32.0, 32.0))
            d2_body = _ell(cx + lean_dx * 0.25, cy - 1.5, 7.5, 19.5, ang)
            d2_head = _ell(head_x, head_y, 4.8, 5.2, 0.0)
            d2_legs = _ell(cx, cy + 16.0, 5.8, 9.5, 0.0)
            body_mask = d2_body <= 1.0
            head_mask = d2_head <= 1.0
            legs_mask = d2_legs <= 1.0
            mask = body_mask | head_mask | legs_mask
            delta = np.zeros((120, 160), dtype=np.float32)
            delta = np.where(legs_mask, np.maximum(delta, t_amb + 7.2 * np.exp(-0.6 * d2_legs) + 1.6), delta)
            delta = np.where(body_mask, np.maximum(delta, t_amb + 10.0 * np.exp(-0.55 * d2_body) + 2.0), delta)
            delta = np.where(head_mask, np.maximum(delta, np.minimum(38.5, t_amb + 13.6 * np.exp(-0.65 * d2_head) + 2.5)), delta)
            return delta, mask

        # 1) Empty room with hot ceiling lamp -> 0 detections
        for i in range(6):
            img_empty = (15.5 + lamp + rng.normal(0.0, 0.2, size=(120, 160))).astype(np.float32)
            fr = parse_spi_frame(encode_spi_frame(img_empty, frame_counter=i + 1, timestamp_ms=200 * (i + 1)), verify_crc=False)
            res_empty = pipe.process_frame(fr, frame_index=i, extract_matte=False)
        self.assertEqual(res_empty["person_count"], 0)

        # 2) Two closely standing/leaning people -> splits into 2 detections
        d1, m1 = _render_standing_person(cx=96.0, cy=62.0, t_amb=15.5, lean_dx=2.5)
        d2, m2 = _render_standing_person(cx=115.0, cy=63.0, t_amb=15.5, lean_dx=-2.5)
        res_pair = {}
        for j in range(6, 12):
            base = (15.5 + lamp + rng.normal(0.0, 0.2, size=(120, 160))).astype(np.float32)
            base = np.where(m1, np.maximum(base, d1), base)
            base = np.where(m2, np.maximum(base, d2), base)
            fr = parse_spi_frame(encode_spi_frame(base, frame_counter=j + 1, timestamp_ms=200 * (j + 1)), verify_crc=False)
            res_pair = pipe.process_frame(fr, frame_index=j, extract_matte=False)
        self.assertEqual(res_pair["person_count"], 2)

    def test_live_onnx_single_thread_cpu_median_latency_within_12ms(self) -> None:
        import time

        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=DEFAULT_SCENARIO_BED, perception_backend="ml")
        pipe = ThermalAnalyticsPipeline(cfg)
        self.assertEqual(pipe.active_backend, "ml")

        rng = np.random.default_rng(303)
        img = render_synthetic_temp_frame(
            [SimPerson(cx=44.0, cy=82.0, posture="lying_h", blanket_cover=True)],
            bed_roi=DEFAULT_SCENARIO_BED,
            rng=rng,
        )
        fr = parse_spi_frame(encode_spi_frame(img, frame_counter=1, timestamp_ms=200), verify_crc=False)
        # Warmup
        for i in range(6):
            pipe.process_frame(fr, frame_index=i, dt_override_s=0.2, extract_matte=False)

        dts_ms: list[float] = []
        for i in range(6, 46):
            t0 = time.perf_counter()
            pipe.process_frame(fr, frame_index=i, dt_override_s=0.2, extract_matte=False)
            dts_ms.append((time.perf_counter() - t0) * 1000.0)
        med_ms = float(np.median(dts_ms))
        self.assertLessEqual(med_ms, 12.0, f"Median CPU pipeline latency too slow: {med_ms:.2f} ms")


class TestWebUiWireAndLinuxBundle(unittest.TestCase):
    def test_compact_live_analytics_forwards_ml_backend_profile_and_scene_separation(self) -> None:
        from thermal_kit.server import compact_live_analytics

        sep = {
            "person_pixels": 620,
            "bed_pixels": 1840,
            "bed_area_pct": 9.6,
            "bed_bbox": [28, 22, 81, 115],
            "mask_w": 40,
            "mask_h": 30,
            "mask_40x30_b64": "AAAA",
        }
        full = {
            "enabled": True,
            "engine_backend": "ml",
            "device_profile": "portable_ir_service",
            "scene_separation": sep,
            "proc_ms": 6.4,
            "ambient_c": 16.5,
            "person_count": 1,
            "tracks": [],
            "bed": {"state": "NO_BED_ROI"},
            "fall": {"state": "NORMAL"},
            "fusion": {},
            "alerts": [],
        }
        slim = compact_live_analytics(full)
        assert slim is not None
        self.assertEqual(slim["engine_backend"], "ml")
        self.assertEqual(slim["device_profile"], "portable_ir_service")
        self.assertEqual(slim["scene_separation"], sep)

    def test_web_dom_controls_es2019_compatibility_and_node_syntax(self) -> None:
        import re
        import shutil
        import subprocess

        index_html = (ROOT / "src" / "thermal_kit" / "web" / "index.html").read_text(encoding="utf-8")
        app_js = (ROOT / "src" / "thermal_kit" / "web" / "app.js").read_text(encoding="utf-8")
        for dom_id in ("selectPerceptionBackend", "selectDeviceProfile", "chkShowSceneSeparation"):
            self.assertIn(f'id="{dom_id}"', index_html)
            self.assertIn(dom_id, app_js)

        self.assertIsNone(re.search(r"\?\.", app_js), "ES2020 optional chaining ?. found in app.js")
        self.assertIsNone(re.search(r"\?\?", app_js), "ES2020 nullish coalescing ?? found in app.js")

        node_exe = shutil.which("node")
        if node_exe:
            chk = subprocess.run([node_exe, "--check", str(ROOT / "src" / "thermal_kit" / "web" / "app.js")], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, chk.stderr)

    def test_config_store_roundtrip_ml_backend_and_device_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = AnalyticsConfigStore(Path(tmp))
            cfg = store.patch(
                "ASH01202",
                {"perception_backend": "heuristic", "device_profile": "portable_ir_service"},
            )
            self.assertEqual(cfg.perception_backend, "heuristic")
            self.assertEqual(cfg.device_profile, "portable_ir_service")
            reloaded = AnalyticsConfigStore(Path(tmp)).get("ASH01202")
            self.assertEqual(reloaded.perception_backend, "heuristic")
            self.assertEqual(reloaded.device_profile, "portable_ir_service")

    def test_linux_bundle_includes_ml_modules_intact_onnx_and_ort_dep(self) -> None:
        import subprocess
        import tarfile

        with tempfile.TemporaryDirectory() as tmp:
            res = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "build_linux.py"), "--out-dir", tmp],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr or res.stdout)
            archive = Path(tmp) / "mi1602-viewer-linux.tar.gz"
            self.assertTrue(archive.is_file())
            with tarfile.open(archive, "r:gz") as tf:
                names = set(tf.getnames())
                for req in (
                    "mi1602-viewer/src/thermal_kit/analytics/ml_features.py",
                    "mi1602-viewer/src/thermal_kit/analytics/ml_runtime.py",
                    "mi1602-viewer/src/thermal_kit/analytics/ml_detector.py",
                    "mi1602-viewer/src/thermal_kit/analytics/ml_action.py",
                    "mi1602-viewer/src/thermal_kit/analytics/models/thermal_scene_v1.onnx",
                    "mi1602-viewer/src/thermal_kit/analytics/models/thermal_action_v1.onnx",
                    "mi1602-viewer/src/thermal_kit/analytics/models/model_manifest.json",
                ):
                    self.assertIn(req, names)

                scene_tar_bytes = tf.extractfile("mi1602-viewer/src/thermal_kit/analytics/models/thermal_scene_v1.onnx").read()  # type: ignore[union-attr]
                scene_disk_bytes = (ROOT / "src" / "thermal_kit" / "analytics" / "models" / "thermal_scene_v1.onnx").read_bytes()
                self.assertEqual(scene_tar_bytes, scene_disk_bytes, "ONNX binary corrupted by newline conversion")

                reqs = tf.extractfile("mi1602-viewer/requirements.txt").read().decode("utf-8")  # type: ignore[union-attr]
                self.assertIn("onnxruntime>=1.16", reqs)


class TestReviewRemediationGuards(unittest.TestCase):
    def test_centered_lying_patient_gets_high_ml_bed_overlap_and_cooling_imprint_is_rejected(self) -> None:
        # Frame phase 1: person in center (58:88, 35:65) surrounded by bed halo (45:100, 20:80)
        sem_p = np.full((1, 3, 120, 160), -4.0, dtype=np.float32)
        sem_p[0, 0] = 3.0
        sem_p[0, 0, 45:100, 20:80] = -3.0
        sem_p[0, 1, 45:100, 20:80] = 4.0
        sem_p[0, 1, 58:88, 35:65] = -3.0
        sem_p[0, 2, 58:88, 35:65] = 4.5
        centers_p = np.full((1, 2, 60, 80), -6.0, dtype=np.float32)
        centers_p[0, 0, 36, 25] = 5.0
        centers_p[0, 1, 32, 22] = 5.0
        offsets = np.zeros((1, 2, 60, 80), dtype=np.float32)

        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=None, device_profile="portable_ir_service", perception_backend="ml")
        det = MlThermalDetector(cfg, scene_session=_MockSceneSession(sem_p, centers_p, offsets))

        frame_occ = np.full((120, 160), 15.5, dtype=np.float32)
        frame_occ[45:100, 20:80] = 24.0
        frame_occ[58:88, 35:65] = 32.0

        for _ in range(15):
            dets = det.detect(frame_occ, dt_s=0.4)
        self.assertEqual(len(dets), 1)
        self.assertGreaterEqual(dets[0].ml_bed_overlap, 0.55)
        self.assertGreater(float(det.features.bed_memory[65:80, 40:55].mean()), 0.30)

        # Phase 2: patient exited bed leaving lukewarm static imprint even if person head logit lingers weakly
        sem_cool = np.full((1, 3, 120, 160), -4.0, dtype=np.float32)
        sem_cool[0, 0] = 3.0
        sem_cool[0, 0, 45:100, 20:80] = -3.0
        sem_cool[0, 1, 45:100, 20:80] = 3.5
        sem_cool[0, 1, 60:84, 38:58] = 0.0
        sem_cool[0, 2, 60:84, 38:58] = 0.25  # lukewarm residual misclassification
        det._injected_session = _MockSceneSession(sem_cool, centers_p, offsets)

        frame_vacated = np.full((120, 160), 15.5, dtype=np.float32)
        frame_vacated[45:100, 20:80] = 22.8  # lukewarm cooling imprint
        dets_after = det.detect(frame_vacated, dt_s=0.2)
        self.assertEqual(dets_after, [])

    def test_pipeline_clears_posture_probs_resets_fall_and_prevents_replay_thrash(self) -> None:
        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=DEFAULT_SCENARIO_BED, perception_backend="ml")
        pipe = ThermalAnalyticsPipeline(cfg)
        self.assertEqual(pipe.active_backend, "ml")

        # Simulate fallen track in fixed mode -> toggle to portable -> back to fixed clears FallDetector
        img = render_synthetic_temp_frame(
            [SimPerson(cx=115.0, cy=96.0, posture="lying_h")],
            bed_roi=DEFAULT_SCENARIO_BED,
            rng=np.random.default_rng(71),
        )
        fr = parse_spi_frame(encode_spi_frame(img, frame_counter=1, timestamp_ms=200), verify_crc=False)
        for tr_id in (99,):
            from thermal_kit.analytics.behavior import _FallTrackMem
            pipe.fall._mem[tr_id] = _FallTrackMem(state="FALL_CONFIRMED")
        pipe.update_config(cfg.updated({"device_profile": "portable_ir_service"}))
        self.assertEqual(len(pipe.fall._mem), 0)

        # Process a frame, then verify switching to heuristic clears track.posture_probs
        res1 = pipe.process_frame(fr, frame_index=0, dt_override_s=0.2, extract_matte=False)
        self.assertIsNotNone(res1["engine_backend"])
        pipe.update_config(cfg.updated({"perception_backend": "heuristic"}))
        pipe.process_frame(fr, frame_index=1, dt_override_s=0.2, extract_matte=False)
        self.assertTrue(all(t.posture_probs is None for t in pipe.tracker.active_tracks))

        # Runtime ML failure sets sticky _ml_runtime_failed so repeated replay update_config does not thrash
        pipe.update_config(cfg.updated({"perception_backend": "ml", "device_profile": "fixed_dual_modal"}))
        with patch.object(pipe._ml_detector, "detect", side_effect=RuntimeError("mock ORT boom")):
            res_fail = pipe.process_frame(fr, frame_index=2, dt_override_s=0.2, extract_matte=False)
        self.assertEqual(res_fail["engine_backend"], "heuristic")
        self.assertTrue(pipe._ml_runtime_failed)
        pipe.update_config(cfg.updated({"perception_backend": "ml"}))
        self.assertEqual(pipe.active_backend, "heuristic")


if __name__ == "__main__":
    unittest.main()
