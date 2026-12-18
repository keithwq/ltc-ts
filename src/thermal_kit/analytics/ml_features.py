"""Shared 6-channel spatiotemporal physical feature frontend for MI1602 (160x120 LWIR).

Used identically by both offline training dataset generation and online ORT inference:
  ch0: rel_ambient        = clip((t_med - t_amb) / 16.0, -0.5, 1.5)
  ch1: delta_bg           = clip((t_med - bg) / 10.0, -0.5, 1.5)
  ch2: frame_diff_signed  = clip((t_med - prev_t_med) / 4.0, -1.0, 1.0)
  ch3: bed_memory         = slow thermal bed/imprint persistence in [0.0, 1.0]
  ch4: static_hot_age_norm = clip(static_hot_age / 30.0, 0.0, 1.0)
  ch5: bed_prior          = calibrated BedROI mask (0/1) or 0.0 when uncalibrated
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..protocol import HEIGHT, WIDTH
from .config import AnalyticsConfig
from .detector import binary_dilate_3x3, median_filter_3x3


def _fast_q25_sub(arr: np.ndarray) -> float:
    """Bit-exact 25th percentile (linear interp) of strided [::2, ::2] without percentile overhead."""
    sub = arr[::2, ::2].ravel()
    n = sub.size
    pos = 0.25 * (n - 1)
    k0 = int(pos)
    k1 = k0 + 1 if k0 + 1 < n else k0
    part = np.partition(sub, (k0, k1))
    v0 = float(part[k0])
    v1 = float(part[k1])
    return v0 + (pos - k0) * (v1 - v0)


@dataclass(slots=True)
class FeaturePacket:
    """Per-frame preprocessed thermal fields and 6-channel network input."""

    tensor: np.ndarray        # float32 (6, 120, 160)
    t_med: np.ndarray         # float32 (120, 160)
    t_amb: float
    frame_diff: np.ndarray    # float32 (120, 160) abs diff vs prev_t_med
    signed_diff: np.ndarray   # float32 (120, 160) signed diff vs prev_t_med
    camera_handling: bool
    bed_mask: np.ndarray | None
    dt_s: float


class ThermalFeatureExtractor:
    """Stateful physics-aware 6-channel frontend preserving byte-level train/eval parity."""

    def __init__(self, config: AnalyticsConfig) -> None:
        self.cfg = config
        self.bg: np.ndarray | None = None
        self.prev_temp: np.ndarray | None = None
        self.prev_ambient: float | None = None
        self._prev_raw: np.ndarray | None = None
        self._ema_temp: np.ndarray | None = None
        self._noise_samples: int = 0
        self._cached_bed_key: tuple | None = None
        self._cached_bed_mask: np.ndarray | None = None

        self.elapsed_s: float = 0.0
        self.bed_memory: np.ndarray = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        self.static_hot_age: np.ndarray = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        self.last_estimated_noise_c: float = 0.0
        self.last_sw_denoise_active: bool = False
        self.last_camera_handling: bool = False
        self.last_ambient_c: float = 20.0
        self.last_t_med: np.ndarray | None = None
        self.last_frame_diff: np.ndarray | None = None

    def reset(self) -> None:
        self.bg = None
        self.prev_temp = None
        self.prev_ambient = None
        self._prev_raw = None
        self._ema_temp = None
        self._noise_samples = 0
        self._cached_bed_key = None
        self._cached_bed_mask = None
        self.elapsed_s = 0.0
        self.bed_memory.fill(0.0)
        self.static_hot_age.fill(0.0)
        self.last_estimated_noise_c = 0.0
        self.last_sw_denoise_active = False
        self.last_camera_handling = False
        self.last_ambient_c = 20.0
        self.last_t_med = None
        self.last_frame_diff = None

    def update_config(self, config: AnalyticsConfig) -> None:
        self.cfg = config
        self._cached_bed_key = None
        self._cached_bed_mask = None

    def _get_bed_mask(self) -> np.ndarray | None:
        roi = self.cfg.bed_roi
        if roi is None:
            self._cached_bed_key = None
            self._cached_bed_mask = None
            return None
        key = (roi.x0, roi.y0, roi.x1, roi.y1, tuple(roi.polygon) if roi.polygon else None)
        if key != self._cached_bed_key:
            self._cached_bed_key = key
            self._cached_bed_mask = roi.build_mask()
        return self._cached_bed_mask

    def extract(
        self,
        temp_c: np.ndarray,
        dt_s: float = 0.2,
        *,
        bed_prior_override: np.ndarray | None = None,
    ) -> FeaturePacket:
        """Preprocess one raw Celsius frame and build (6, 120, 160) float32 tensor."""
        dt = float(np.clip(dt_s, 0.02, 2.0))
        self.elapsed_s += dt

        raw_f32 = temp_c.astype(np.float32, copy=False)
        t_med = median_filter_3x3(raw_f32)
        t_amb = _fast_q25_sub(t_med)
        self.last_ambient_c = t_amb

        bed_mask = self._get_bed_mask()

        # Close-up camera handling / lens-covering guard BEFORE updating bg or noise stats
        hot_frac = float((t_med >= 29.0).mean())
        if self.cfg.camera_handling_hot_frac > 0.0 and hot_frac >= self.cfg.camera_handling_hot_frac:
            self.last_camera_handling = True
            self._prev_raw = None
            self._ema_temp = None
            self.last_t_med = t_med
            zeros_f = np.zeros_like(t_med, dtype=np.float32)
            self.last_frame_diff = zeros_f
            self.prev_temp = t_med
            return FeaturePacket(
                tensor=np.zeros((6, HEIGHT, WIDTH), dtype=np.float32),
                t_med=t_med,
                t_amb=t_amb,
                frame_diff=zeros_f,
                signed_diff=zeros_f,
                camera_handling=True,
                bed_mask=bed_mask,
                dt_s=dt,
            )
        self.last_camera_handling = False

        # Raw temporal noise estimation & adaptive EMA for unfiltered MI48 snow
        if self._prev_raw is not None:
            raw_delta = np.abs(raw_f32[::2, ::2] - self._prev_raw[::2, ::2]).ravel()
            rn = raw_delta.size
            rm = rn // 2
            if rn % 2 == 1:
                mad = float(np.partition(raw_delta, rm)[rm])
            else:
                rp = np.partition(raw_delta, (rm - 1, rm))
                mad = 0.5 * (float(rp[rm - 1]) + float(rp[rm]))
            inst_noise = (mad / 0.67448975) / 1.41421356
            self._noise_samples += 1
            if self._noise_samples <= 3:
                self.last_estimated_noise_c = inst_noise
            else:
                self.last_estimated_noise_c = 0.85 * self.last_estimated_noise_c + 0.15 * inst_noise
            if self.cfg.auto_denoise_high_noise:
                if not self.last_sw_denoise_active and max(inst_noise, self.last_estimated_noise_c) >= 0.70:
                    self.last_sw_denoise_active = True
                elif self.last_sw_denoise_active and self.last_estimated_noise_c < 0.45:
                    self.last_sw_denoise_active = False
            else:
                self.last_sw_denoise_active = False
        self._prev_raw = raw_f32.copy()

        if self.last_sw_denoise_active:
            if self._ema_temp is None:
                self._ema_temp = t_med.copy()
            else:
                ema_diff = np.abs(t_med - self._ema_temp)
                ema_alpha = np.where(ema_diff > 2.4, 0.85, 0.35).astype(np.float32)
                self._ema_temp = (1.0 - ema_alpha) * self._ema_temp + ema_alpha * t_med
            t_med = self._ema_temp
            t_amb = _fast_q25_sub(t_med)
            self.last_ambient_c = t_amb
        else:
            self._ema_temp = t_med

        # Safe background initialization (never bake warm in-frame human at boot)
        if self.bg is None:
            self.bg = np.minimum(t_med, t_amb + 3.0).astype(np.float32)
            self.prev_temp = t_med.copy()
            self.prev_ambient = t_amb
        else:
            if self.prev_ambient is not None:
                amb_delta = t_amb - self.prev_ambient
                if abs(amb_delta) < 1.5:
                    self.bg += 0.25 * amb_delta
            self.prev_ambient = t_amb

        signed_diff = np.subtract(t_med, self.prev_temp, dtype=np.float32) if self.prev_temp is not None else np.zeros_like(t_med)
        frame_diff = np.abs(signed_diff, dtype=np.float32)

        tensor = np.empty((6, HEIGHT, WIDTH), dtype=np.float32)
        np.subtract(t_med, t_amb, out=tensor[0])
        tensor[0] *= 1.0 / 16.0
        np.clip(tensor[0], -0.5, 1.5, out=tensor[0])
        np.subtract(t_med, self.bg, out=tensor[1])
        np.divide(tensor[1], np.float32(10.0), out=tensor[1])
        np.clip(tensor[1], -0.5, 1.5, out=tensor[1])
        np.multiply(signed_diff, 0.25, out=tensor[2])
        np.clip(tensor[2], -1.0, 1.0, out=tensor[2])
        np.clip(self.bed_memory, 0.0, 1.0, out=tensor[3])
        np.divide(self.static_hot_age, np.float32(30.0), out=tensor[4])
        np.clip(tensor[4], 0.0, 1.0, out=tensor[4])
        if bed_prior_override is not None:
            np.clip(bed_prior_override.astype(np.float32, copy=False), 0.0, 1.0, out=tensor[5])
        elif bed_mask is not None:
            tensor[5] = bed_mask
        else:
            tensor[5].fill(0.0)

        self.last_t_med = t_med
        self.last_frame_diff = frame_diff

        return FeaturePacket(
            tensor=tensor,
            t_med=t_med,
            t_amb=t_amb,
            frame_diff=frame_diff,
            signed_diff=signed_diff,
            camera_handling=False,
            bed_mask=bed_mask,
            dt_s=dt,
        )

    def update_state(
        self,
        pkt: FeaturePacket,
        person_prob: np.ndarray,
        bed_prob: np.ndarray,
        dt_s: float | None = None,
        *,
        bed_support: np.ndarray | None = None,
    ) -> None:
        """Update selective bg, static_hot_age, and slow bed_memory from scene probabilities."""
        if pkt.camera_handling or self.bg is None:
            return
        dt_raw = pkt.dt_s if dt_s is None else dt_s
        dt = 0.02 if dt_raw < 0.02 else (2.0 if dt_raw > 2.0 else float(dt_raw))

        person_core = person_prob >= 0.35
        protected_human = binary_dilate_3x3(binary_dilate_3x3(person_core)) if person_core.any() else person_core
        bed_zone = bed_prob >= 0.40
        if bed_support is not None:
            bed_zone = bed_zone | bed_support
        eff_bed_zone = (bed_zone | pkt.bed_mask) if pkt.bed_mask is not None else bed_zone

        still_mask = pkt.frame_diff < 0.55
        self.static_hot_age = np.where(
            still_mask & (pkt.t_med > pkt.t_amb + 2.5) & (~protected_human),
            np.minimum(self.static_hot_age + dt, 120.0),
            np.maximum(self.static_hot_age - dt * 2.0, 0.0),
        ).astype(np.float32)

        alpha = 0.08 if self.elapsed_s < self.cfg.bg_warmup_s else self.cfg.bg_alpha_steady
        adapt_mask = ~protected_human
        normal_bg_target = np.minimum(pkt.t_med, pkt.t_amb + 9.0)
        normal_bg_target = np.where(eff_bed_zone, np.minimum(pkt.t_med, pkt.t_amb + 2.8), normal_bg_target)
        eff_alpha = np.where(eff_bed_zone & (pkt.t_med > pkt.t_amb + 2.5), alpha * 0.25, alpha)
        self.bg = np.where(adapt_mask, (1.0 - eff_alpha) * self.bg + eff_alpha * normal_bg_target, self.bg).astype(np.float32)

        # Slow bed thermal persistence memory (tau_up=3.0s, tau_down=60s).
        lamp_excluded = (pkt.t_med > min(41.0, self.cfg.human_temp_max_c)) | (self.static_hot_age >= 25.0)
        warm_surface = np.clip((pkt.t_med - pkt.t_amb - 1.5) / 6.0, 0.0, 1.0)
        plausible_bed = eff_bed_zone | (bed_prob >= 0.20) | (self.bed_memory >= 0.18)
        still_bed = (pkt.frame_diff < 0.55) & (~lamp_excluded) & (plausible_bed | (~protected_human))
        warm_slow = np.where(still_bed, warm_surface, 0.0)
        if pkt.bed_mask is not None:
            in_roi_still = pkt.bed_mask & (pkt.frame_diff < 0.65) & (~lamp_excluded)
            warm_slow = np.where(in_roi_still, warm_surface, warm_slow * 0.5)
        active_bed_cue = np.maximum(np.clip(bed_prob, 0.0, 1.0), warm_slow).astype(np.float32)
        a_up = 1.0 - math.exp(-dt / 3.0)
        a_dn = 1.0 - math.exp(-dt / 60.0)
        rate = np.where(active_bed_cue > self.bed_memory, a_up, a_dn).astype(np.float32)
        self.bed_memory = np.clip(
            (1.0 - rate) * self.bed_memory + rate * active_bed_cue,
            0.0,
            1.0,
        ).astype(np.float32)

        self.prev_temp = pkt.t_med
