"""ONNX-backed track temporal posture & fall action classifier (1D-TCN over 16x18 windows)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from ..protocol import HEIGHT, WIDTH
from .config import AnalyticsConfig
from .ml_runtime import DEFAULT_ACTION_MODEL_PATH, load_ort_session
from .tracker import Track, TrackSample

ACTION_WINDOW_LEN = 16
ACTION_FEATURE_DIM = 18
ACTION_POSTURE_CLASSES: tuple[str, ...] = ("STANDING", "SITTING", "LYING_IN_BED", "LYING_FLOOR")
ACTION_EVENT_NAMES: tuple[str, ...] = ("fall_impact", "fall_down", "bed_care")


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=1, keepdims=True)
    e = np.exp(np.clip(logits - m, -40.0, 40.0))
    return (e / np.maximum(np.sum(e, axis=1, keepdims=True), 1e-6)).astype(np.float32)


def _sigmoid_arr(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))).astype(np.float32)


def _encode_step(
    *,
    cx: float,
    cy: float,
    head_x: float,
    head_y: float,
    width: int,
    height: int,
    area: int,
    aspect_ratio: float,
    orientation_deg: float,
    vx: float,
    vy: float,
    speed: float,
    bed_overlap: float,
    ml_bed_overlap: float,
    max_temp_c: float,
    ambient_c: float,
    cfg: AnalyticsConfig,
    is_hit: bool,
) -> list[float]:
    if cfg.bed_roi is not None:
        dist_bed = cfg.bed_roi.distance_to_point(cx, cy)
        dist_norm = _clamp(dist_bed / 100.0, 0.0, 2.0)
    else:
        dist_norm = _clamp(1.0 - ml_bed_overlap, 0.0, 2.0)

    is_top_down = 1.0 if cfg.mount_mode == "top_down" else 0.0
    valid_hit = 1.0 if is_hit else 0.0
    ar_clamped = _clamp(float(aspect_ratio), 0.2, 5.0)

    return [
        float(cx) / float(WIDTH),
        float(cy) / float(HEIGHT),
        float(head_x) / float(WIDTH),
        float(head_y) / float(HEIGHT),
        float(width) / float(WIDTH),
        float(height) / float(HEIGHT),
        math.log1p(max(0, int(area))) / 9.0,
        math.log(ar_clamped),
        float(orientation_deg) / 90.0,
        _clamp(float(vx) / 40.0, -3.0, 3.0),
        _clamp(float(vy) / 40.0, -3.0, 3.0),
        _clamp(float(speed) / 40.0, 0.0, 3.0),
        _clamp(float(bed_overlap), 0.0, 1.0),
        _clamp(float(ml_bed_overlap), 0.0, 1.0),
        dist_norm,
        _clamp(float(max_temp_c - ambient_c) / 20.0, -0.5, 1.5),
        is_top_down,
        valid_hit,
    ]


def build_track_sequence(track: Track, cfg: AnalyticsConfig) -> np.ndarray:
    """Pack a Track's recent history into a causal (16, 18) float32 temporal window."""
    seq = np.empty((ACTION_WINDOW_LEN, ACTION_FEATURE_DIM), dtype=np.float32)
    hist = list(track.history)
    ambient_fallback = hist[-1].ambient_c if hist else 20.0

    steps: list[list[float]] = []
    if hist:
        max_real = ACTION_WINDOW_LEN - 1 if track.missed_frames > 0 else ACTION_WINDOW_LEN
        tail = hist[-max_real:]
        prev_cx: float | None = None
        prev_t: float | None = None
        for s in tail:
            if prev_cx is not None and prev_t is not None and (s.t_s - prev_t) > 1e-3:
                est_vx = (s.cx - prev_cx) / (s.t_s - prev_t)
            else:
                est_vx = track.vx if s is tail[-1] else 0.0
            steps.append(
                _encode_step(
                    cx=s.cx,
                    cy=s.cy,
                    head_x=s.head_x,
                    head_y=s.head_y,
                    width=s.width,
                    height=s.height,
                    area=s.area,
                    aspect_ratio=s.aspect_ratio,
                    orientation_deg=s.orientation_deg,
                    vx=est_vx,
                    vy=s.vy_px_s,
                    speed=s.speed_px_s,
                    bed_overlap=s.bed_overlap,
                    ml_bed_overlap=s.ml_bed_overlap,
                    max_temp_c=s.max_temp_c,
                    ambient_c=s.ambient_c,
                    cfg=cfg,
                    is_hit=s.is_hit,
                )
            )
            prev_cx = s.cx
            prev_t = s.t_s

    if track.missed_frames > 0 or not steps:
        steps.append(
            _encode_step(
                cx=track.cx,
                cy=track.cy,
                head_x=track.head_x,
                head_y=track.head_y,
                width=track.width,
                height=track.height,
                area=track.area,
                aspect_ratio=track.aspect_ratio,
                orientation_deg=track.orientation_deg,
                vx=track.vx,
                vy=track.vy,
                speed=track.speed_px_s,
                bed_overlap=track.bed_overlap,
                ml_bed_overlap=track.ml_bed_overlap,
                max_temp_c=track.max_temp_c,
                ambient_c=ambient_fallback,
                cfg=cfg,
                is_hit=(track.missed_frames == 0 and bool(hist)),
            )
        )

    n_steps = len(steps)
    if n_steps >= ACTION_WINDOW_LEN:
        seq[:] = np.asarray(steps[-ACTION_WINDOW_LEN:], dtype=np.float32)
    else:
        pad_count = ACTION_WINDOW_LEN - n_steps
        pad_vec = list(steps[0])
        pad_vec[-1] = 0.0  # mark left-padded frames with valid_hit = 0.0
        for i in range(pad_count):
            seq[i] = pad_vec
        seq[pad_count:] = np.asarray(steps, dtype=np.float32)
    return seq


class MlActionClassifier:
    """Batched 1D-TCN track posture & fall-action classifier via ONNX Runtime."""

    def __init__(
        self,
        config: AnalyticsConfig,
        *,
        action_session: Any | None = None,
        model_path: Path | None = None,
    ) -> None:
        self.cfg = config
        self._injected_session = action_session
        self._model_path = DEFAULT_ACTION_MODEL_PATH if model_path is None else Path(model_path)
        self._cached_sess_id: int | None = None
        self._cached_input_name: str = ""

    def update_config(self, config: AnalyticsConfig) -> None:
        self.cfg = config

    def _get_session(self) -> Any | None:
        if self._injected_session is not None:
            return self._injected_session
        return load_ort_session(self._model_path)

    def predict_tracks(
        self,
        tracks: list[Track],
    ) -> dict[int, tuple[dict[str, float], dict[str, float]]]:
        """Run batched action inference for active tracks; returns {track_id: (posture_probs, action_probs)}."""
        if not tracks:
            return {}
        sess = self._get_session()
        if sess is None:
            raise RuntimeError("ThermalActionNet ONNX session unavailable")

        sid = id(sess)
        if sid != self._cached_sess_id:
            self._cached_input_name = sess.get_inputs()[0].name
            self._cached_sess_id = sid

        n_tracks = len(tracks)
        if n_tracks == 1:
            batch = build_track_sequence(tracks[0], self.cfg)[None, ...]
        else:
            batch = np.empty((n_tracks, ACTION_WINDOW_LEN, ACTION_FEATURE_DIM), dtype=np.float32)
            for idx, tr in enumerate(tracks):
                batch[idx] = build_track_sequence(tr, self.cfg)
        outputs = sess.run(None, {self._cached_input_name: batch})
        post_probs = _softmax_rows(np.asarray(outputs[0], dtype=np.float32))
        act_probs = _sigmoid_arr(np.asarray(outputs[1], dtype=np.float32))

        result: dict[int, tuple[dict[str, float], dict[str, float]]] = {}
        for idx, tr in enumerate(tracks):
            p_dict = {cls_name: float(post_probs[idx, ci]) for ci, cls_name in enumerate(ACTION_POSTURE_CLASSES)}
            a_dict = {act_name: float(act_probs[idx, ai]) for ai, act_name in enumerate(ACTION_EVENT_NAMES)}
            result[tr.track_id] = (p_dict, a_dict)
        return result
