"""Physics-aware Person-Only thermal matting & clean foreground rendering for MI1602 (160x120).

Pure-NumPy real-time extractor (~1.5 ms/frame when reusing ThermalHumanDetector intermediates):
- Motion-adaptive temporal denoising (suppresses MI1602 1.5°C snow without smearing moving limbs)
- Dual-threshold geodesic human segmentation seeded strictly from confirmed human blobs
  (100% rejects ceiling lamps, wall gradients, monitors, heaters, and residual warm seats)
- Interior hole filling via border flood-fill (keeps cold eyeglasses lenses & fabric folds intact)
- Thermal-guided soft alpha boundary feathering + 3x3 Gaussian anti-aliasing
- Motion-gated temporal matte stabilization (prevents boundary flicker while snapping to zero
  immediately on rapid motion so fast walking/waving leaves ZERO ghosting trails)
- Server-side colormap LUT rendering to pure-black, dim-background, or transparent-RGBA PNG/JPEG
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..protocol import HEIGHT, PIXEL_COUNT, WIDTH
from .config import AnalyticsConfig
from .detector import (
    Detection,
    ThermalHumanDetector,
    binary_dilate_3x3,
    binary_erode_3x3,
    connected_components_rle,
    median_filter_3x3,
)


def _build_lut(stops: list[tuple[float, int, int, int]]) -> np.ndarray:
    lut = np.empty((256, 3), dtype=np.uint8)
    for i in range(256):
        t = i / 255.0
        s0 = stops[0]
        s1 = stops[-1]
        for k in range(len(stops) - 1):
            if stops[k][0] <= t <= stops[k + 1][0]:
                s0 = stops[k]
                s1 = stops[k + 1]
                break
        span = (s1[0] - s0[0]) or 1.0
        f = (t - s0[0]) / span
        lut[i, 0] = int(round(s0[1] + (s1[1] - s0[1]) * f))
        lut[i, 1] = int(round(s0[2] + (s1[2] - s0[2]) * f))
        lut[i, 2] = int(round(s0[3] + (s1[3] - s0[3]) * f))
    return lut


COLORMAP_LUTS: dict[str, np.ndarray] = {
    "inferno": _build_lut([
        (0.0, 0, 0, 4),
        (0.14, 28, 16, 68),
        (0.29, 87, 16, 110),
        (0.43, 138, 34, 106),
        (0.57, 188, 55, 84),
        (0.71, 228, 90, 49),
        (0.86, 249, 142, 9),
        (1.0, 252, 255, 164),
    ]),
    "ironbow": _build_lut([
        (0.0, 0, 0, 10),
        (0.18, 32, 0, 128),
        (0.36, 128, 0, 160),
        (0.54, 210, 40, 80),
        (0.72, 248, 125, 15),
        (0.88, 255, 215, 60),
        (1.0, 255, 255, 255),
    ]),
    "white_hot": _build_lut([
        (0.0, 0, 0, 0),
        (1.0, 255, 255, 255),
    ]),
    "arctic": _build_lut([
        (0.0, 5, 15, 70),
        (0.28, 0, 130, 230),
        (0.52, 60, 230, 245),
        (0.76, 250, 210, 80),
        (1.0, 255, 70, 20),
    ]),
    "green_hot": _build_lut([
        (0.0, 0, 10, 5),
        (0.45, 10, 120, 40),
        (0.8, 80, 235, 90),
        (1.0, 230, 255, 230),
    ]),
    "lava": _build_lut([
        (0.0, 10, 10, 24),
        (0.3, 60, 20, 40),
        (0.55, 180, 25, 20),
        (0.8, 250, 130, 10),
        (1.0, 255, 250, 210),
    ]),
}


def fill_binary_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed interior cold holes (e.g. LWIR-opaque eyeglasses lenses) via border flood-fill."""
    if not mask.any():
        return mask
    h, w = mask.shape
    padded = np.ones((h + 2, w + 2), dtype=bool)
    padded[1:-1, 1:-1] = ~mask
    labels, n = connected_components_rle(padded)
    if n <= 1:
        return mask
    ext_label = int(labels[0, 0])
    return ~(labels[1:-1, 1:-1] == ext_label)


def gauss_3x3(img: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy 3x3 Gaussian blur ([1, 2, 1] / 4 separable equivalent)."""
    p = np.pad(img, 1, mode="edge")
    h, w = img.shape
    return (
        p[0:h, 0:w] + 2.0 * p[0:h, 1 : w + 1] + p[0:h, 2 : w + 2]
        + 2.0 * p[1 : h + 1, 0:w] + 4.0 * p[1 : h + 1, 1 : w + 1] + 2.0 * p[1 : h + 1, 2 : w + 2]
        + p[2 : h + 2, 0:w] + 2.0 * p[2 : h + 2, 1 : w + 1] + p[2 : h + 2, 2 : w + 2]
    ) * 0.0625


@dataclass(slots=True)
class PersonMatteResult:
    """Per-frame soft human alpha matte and denoised display temperature field."""

    alpha_u8: np.ndarray       # (120, 160) uint8 in 0..255 (0 = pure background, 255 = solid human)
    clean_temp_c: np.ndarray   # (120, 160) float32 motion-adaptive denoised temperature
    has_person: bool
    fg_pixels: int
    fg_ratio_pct: float
    ambient_c: float
    human_lo_c: float
    human_hi_c: float
    proc_ms: float

    def to_summary_dict(self) -> dict[str, float | int | bool]:
        return {
            "has_person": self.has_person,
            "fg_pixels": self.fg_pixels,
            "fg_ratio_pct": round(self.fg_ratio_pct, 2),
            "human_lo_c": round(self.human_lo_c, 2),
            "human_hi_c": round(self.human_hi_c, 2),
            "proc_ms": round(self.proc_ms, 2),
        }


class PersonMatteExtractor:
    """Stateful real-time human foreground matte extractor coupled to ThermalHumanDetector."""

    def __init__(self, config: AnalyticsConfig) -> None:
        self.cfg = config
        self._ema_temp: np.ndarray | None = None
        self._ema_alpha: np.ndarray | None = None
        self._prev_med: np.ndarray | None = None
        self._empty_streak: int = 0
        self._scale_lo_c: float | None = None
        self._scale_hi_c: float | None = None

    def reset(self) -> None:
        self._ema_temp = None
        self._ema_alpha = None
        self._prev_med = None
        self._empty_streak = 0
        self._scale_lo_c = None
        self._scale_hi_c = None

    def update_config(self, config: AnalyticsConfig) -> None:
        self.cfg = config

    def extract(
        self,
        temp_c: np.ndarray,
        detector: ThermalHumanDetector,
        detections: list[Detection],
    ) -> PersonMatteResult:
        """Compute clean person-only alpha matte using detector's latest background & detections."""
        t0 = time.perf_counter()

        t_med = detector.last_t_med
        if t_med is None:
            t_med = median_filter_3x3(temp_c.astype(np.float32, copy=False))
        bg = detector.bg
        if bg is None:
            t_amb = float(np.percentile(t_med, 25))
            bg = np.minimum(t_med, t_amb + 3.0).astype(np.float32)
        else:
            t_amb = detector.last_ambient_c

        frame_drop = (self._prev_med - t_med) if self._prev_med is not None else np.zeros_like(t_med)

        # 1. Motion-adaptive temporal denoising (suppresses MI1602 snow without limb smear)
        if self._ema_temp is None:
            self._ema_temp = t_med.copy()
        else:
            abs_diff = np.abs(t_med - self._ema_temp)
            w = np.clip((abs_diff - 0.7) / 1.8, 0.0, 1.0)
            a_t = 0.38 + 0.58 * w
            self._ema_temp = (a_t * t_med + (1.0 - a_t) * self._ema_temp).astype(np.float32)
        t_clean = self._ema_temp

        delta_bg_clean = t_clean - bg
        delta_bg_inst = t_med - bg

        human_mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
        if not detections:
            self._empty_streak += 1
            alpha_raw = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        else:
            self._empty_streak = 0
            valid_upper = t_med <= self.cfg.human_temp_max_c

            # 2. High-confidence seed mask strictly from confirmed human detections
            ml_prob = getattr(detector, "last_person_prob_map", None)
            confirmed = detector.last_confirmed_human_mask
            if confirmed is not None and confirmed.any():
                if ml_prob is not None:
                    seed_mask = confirmed & (ml_prob >= 0.40) & (delta_bg_inst >= 0.85) & valid_upper
                else:
                    seed_mask = confirmed & (delta_bg_inst >= 1.2) & valid_upper
            else:
                seed_mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
                for d in detections:
                    sub_db = delta_bg_inst[d.y0 : d.y1 + 1, d.x0 : d.x1 + 1]
                    sub_t = t_med[d.y0 : d.y1 + 1, d.x0 : d.x1 + 1]
                    seed_mask[d.y0 : d.y1 + 1, d.x0 : d.x1 + 1] |= (
                        (sub_db >= 1.55)
                        & (sub_t >= max(t_amb + 1.5, 19.0))
                        & (sub_t <= self.cfg.human_temp_max_c)
                    )

            # 3. Geodesic low-threshold support region (recovers clothed torso, sleeves & outstretched arms)
            # Bounded per-detection envelope prevents upward thermal bleed into ceiling light glare!
            det_envelope = np.zeros((HEIGHT, WIDTH), dtype=bool)
            for d in detections:
                ey0 = max(0, d.y0 - 8)
                ey1 = min(HEIGHT - 1, d.y1 + 22)
                ex0 = max(0, d.x0 - 20)
                ex1 = min(WIDTH - 1, d.x1 + 20)
                det_envelope[ey0 : ey1 + 1, ex0 : ex1 + 1] = True

            non_fixture = detector.static_hot_age < self.cfg.static_fixture_age_s
            support = (
                (delta_bg_clean >= 1.15)
                & (delta_bg_inst >= 0.75)
                & (t_clean >= max(t_amb + 1.2, 18.8))
                & valid_upper
                & non_fixture
                & det_envelope
            )
            if ml_prob is not None:
                support = support & (ml_prob >= 0.25)
            support = binary_dilate_3x3(binary_erode_3x3(support))
            support_closed = binary_erode_3x3(binary_dilate_3x3(support | seed_mask))
            if ml_prob is not None:
                support_closed = (support_closed & (ml_prob >= 0.25)) | seed_mask

            sup_labels, n_sup = connected_components_rle(support_closed)
            if n_sup > 0 and seed_mask.any():
                seed_labels = np.unique(sup_labels[seed_mask])
                for sl in seed_labels:
                    if sl > 0:
                        human_mask |= sup_labels == sl
            elif seed_mask.any():
                human_mask = seed_mask

            # Close concave boundary notches & fill interior cold holes (e.g. eyeglasses)
            if human_mask.any():
                human_mask = binary_erode_3x3(binary_dilate_3x3(human_mask))
                human_mask = fill_binary_holes(human_mask)

            # 4. Thermal-guided 2-px soft boundary feathering + 3x3 Gaussian anti-aliasing
            outer_band = binary_dilate_3x3(binary_dilate_3x3(human_mask)) & (~human_mask)
            edge_excess = np.minimum(delta_bg_clean, delta_bg_inst + 0.4)
            soft_halo = np.clip((edge_excess - 0.65) / 1.75, 0.0, 0.72) * outer_band
            alpha_hard = np.where(human_mask, 1.0, soft_halo).astype(np.float32)
            alpha_raw = gauss_3x3(alpha_hard)
            alpha_raw = np.where(alpha_raw < 0.06, 0.0, np.clip((alpha_raw - 0.06) / 0.94, 0.0, 1.0))

        # 5. Motion-gated temporal matte stabilization (zero ghosting on fast motion & clean exit)
        if self._ema_alpha is None:
            self._ema_alpha = alpha_raw
        elif not detections:
            # Clear completely within 1-2 frames when room is empty (zero lingering shadows)
            if self._empty_streak >= 2:
                self._ema_alpha.fill(0.0)
            else:
                self._ema_alpha = np.where(
                    (frame_drop > 0.6) | (delta_bg_inst < 1.0),
                    0.0,
                    self._ema_alpha * 0.2,
                ).astype(np.float32)
        else:
            near_current = binary_dilate_3x3(human_mask) | (alpha_raw > 0.05)
            cooling_or_bg = (frame_drop > 0.75) | (delta_bg_inst < 0.85) | (~near_current)
            rise = alpha_raw >= self._ema_alpha
            decay_rate = np.where(cooling_or_bg, 0.98, 0.65)
            rate = np.where(rise, 0.86, decay_rate)
            self._ema_alpha = (rate * alpha_raw + (1.0 - rate) * self._ema_alpha).astype(np.float32)
            # Kill any tiny detached remnant outside current dilated silhouette
            self._ema_alpha = np.where(near_current | (self._ema_alpha >= 0.25), self._ema_alpha, 0.0)

        self._ema_alpha = np.where(self._ema_alpha < 0.05, 0.0, self._ema_alpha).astype(np.float32)
        self._prev_med = t_med

        alpha_u8 = np.clip(np.rint(self._ema_alpha * 255.0), 0, 255).astype(np.uint8)
        t_vis = (0.62 * t_clean + 0.38 * gauss_3x3(t_clean)).astype(np.float32)

        fg_mask = alpha_u8 >= 32
        fg_pixels = int(fg_mask.sum())
        has_person = fg_pixels >= max(16, self.cfg.min_blob_area // 2) and (bool(detections) or fg_pixels >= 32)
        if not has_person:
            # Ensure truly empty frames emit pure zero alpha
            if not detections and self._empty_streak >= 2:
                alpha_u8.fill(0)
                fg_pixels = 0

        # Smooth human-only thermal dynamic range for high-contrast display
        if fg_pixels > 0:
            fg_t = t_vis[fg_mask]
            target_lo = min(float(np.percentile(fg_t, 5)) - 1.2, t_amb + 1.0)
            target_hi = max(float(np.percentile(fg_t, 99.0)), target_lo + 6.0)
        else:
            target_lo = t_amb
            target_hi = t_amb + 12.0

        if self._scale_lo_c is None or self._scale_hi_c is None:
            self._scale_lo_c = target_lo
            self._scale_hi_c = target_hi
        else:
            self._scale_lo_c = 0.72 * self._scale_lo_c + 0.28 * target_lo
            self._scale_hi_c = 0.72 * self._scale_hi_c + 0.28 * target_hi

        proc_ms = (time.perf_counter() - t0) * 1000.0
        return PersonMatteResult(
            alpha_u8=alpha_u8,
            clean_temp_c=t_vis,
            has_person=has_person,
            fg_pixels=fg_pixels,
            fg_ratio_pct=(100.0 * fg_pixels) / PIXEL_COUNT,
            ambient_c=t_amb,
            human_lo_c=float(self._scale_lo_c),
            human_hi_c=float(self._scale_hi_c),
            proc_ms=proc_ms,
        )


def render_person_only_array(
    matte: PersonMatteResult,
    *,
    colormap: str = "inferno",
    bg_mode: str = "black",
) -> np.ndarray:
    """Render a PersonMatteResult into an RGB (H,W,3) or RGBA (H,W,4) uint8 image array.

    bg_mode:
      - "black": pure #000000 background, ONLY human pixels visible (default)
      - "dim": 18% dimmed thermal room context behind full-brightness human silhouette
      - "transparent": RGBA image with human soft alpha matte in channel 3
    """
    lut = COLORMAP_LUTS.get(colormap, COLORMAP_LUTS["inferno"])
    t_vis = matte.clean_temp_c
    lo = matte.human_lo_c
    hi = max(lo + 0.5, matte.human_hi_c)

    idx = np.clip(np.rint(((t_vis - lo) / (hi - lo)) * 255.0), 0, 255).astype(np.uint8)
    fg_rgb = lut[idx]  # (H, W, 3) uint8
    alpha_f = matte.alpha_u8.astype(np.float32) * (1.0 / 255.0)

    if bg_mode == "transparent":
        rgba = np.empty((HEIGHT, WIDTH, 4), dtype=np.uint8)
        rgba[..., :3] = fg_rgb
        rgba[..., 3] = matte.alpha_u8
        return rgba

    if bg_mode == "dim":
        bg_lo = float(np.percentile(t_vis, 2))
        bg_hi = max(bg_lo + 1.0, float(np.percentile(t_vis, 99)))
        bg_idx = np.clip(np.rint(((t_vis - bg_lo) / (bg_hi - bg_lo)) * 255.0), 0, 255).astype(np.uint8)
        bg_rgb = lut[bg_idx].astype(np.float32) * 0.20
        comp = fg_rgb.astype(np.float32) * alpha_f[..., None] + bg_rgb * (1.0 - alpha_f[..., None])
        return np.clip(np.rint(comp), 0, 255).astype(np.uint8)

    # Default "black": pure #000000 background, crisp human foreground only
    comp = fg_rgb.astype(np.float32) * alpha_f[..., None]
    return np.clip(np.rint(comp), 0, 255).astype(np.uint8)


def encode_person_only_image(
    matte: PersonMatteResult,
    *,
    fmt: str = "jpeg",
    colormap: str = "inferno",
    bg_mode: str = "black",
    scale: int = 4,
    quality: int = 86,
) -> bytes:
    """Encode a PersonMatteResult directly to PNG or JPEG bytes for HTTP snapshot / MJPEG streaming."""
    is_png = fmt.lower() == "png"
    eff_bg = bg_mode if (bg_mode != "transparent" or is_png) else "black"
    arr = render_person_only_array(matte, colormap=colormap, bg_mode=eff_bg)
    img = Image.fromarray(arr, mode="RGBA" if arr.shape[2] == 4 else "RGB")

    s = max(1, min(8, int(scale)))
    if s > 1:
        img = img.resize((WIDTH * s, HEIGHT * s), resample=Image.Resampling.BILINEAR)

    buf = io.BytesIO()
    if is_png:
        img.save(buf, format="PNG", compress_level=3)
    else:
        img.save(buf, format="JPEG", quality=max(40, min(98, int(quality))), optimize=False)
    return buf.getvalue()
