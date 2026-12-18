"""Physics-realistic MI1602 (160x120) synthetic thermal scenario generator for LTC anti-fraud & fall testing.

Generates untouched 38,720-byte big-endian SPI .bin frames (with valid MI48xx header & CRC-16)
complete with ambient wall gradient, static warm ceiling lamp distractor, sensor noise,
bed thermal signature, and articulated human head + torso thermal models.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..protocol import HEADER_WORDS, HEIGHT, KELVIN_OFFSET, WIDTH, compute_pixel_crc16
from .config import AnalyticsConfig, BedROI

DEFAULT_SCENARIO_BED = BedROI(x0=12, y0=54, x1=76, y1=108)


@dataclass(slots=True)
class SimPerson:
    """Articulated 2D thermal body model (head + torso) in 160x120 sensor space."""

    cx: float
    cy: float
    posture: str = "standing"   # "standing" | "sitting" | "lying_h" | "falling"
    scale: float = 1.0
    head_temp_c: float = 34.4
    torso_temp_c: float = 27.2
    blanket_cover: bool = False  # Simulates quilt attenuation on bedridden torso


def _draw_ellipse(
    canvas: np.ndarray,
    yy: np.ndarray,
    xx: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    temp_c: float,
    edge_soft: float = 0.25,
) -> None:
    d2 = ((xx - cx) / max(1.0, rx)) ** 2 + ((yy - cy) / max(1.0, ry)) ** 2
    inside = d2 <= 1.0
    if not np.any(inside):
        return
    # Soft thermal falloff near silhouette edge (realistic LWIR blur & clothing margin)
    profile = np.clip(1.0 - edge_soft * d2[inside], 0.55, 1.0)
    target = canvas[inside] + (temp_c - canvas[inside]) * profile
    canvas[inside] = np.maximum(canvas[inside], target)


def render_synthetic_temp_frame(
    persons: list[SimPerson],
    *,
    ambient_c: float = 19.0,
    bed_roi: BedROI = DEFAULT_SCENARIO_BED,
    include_ceiling_lamp: bool = True,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a realistic 160x120 float32 Celsius MI1602 frame."""
    if rng is None:
        rng = np.random.default_rng(42)

    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)

    # 1. Room background with subtle vertical wall/floor thermal gradient
    img = np.full((HEIGHT, WIDTH), ambient_c, dtype=np.float32)
    img += (yy / HEIGHT - 0.5) * 1.4 + (xx / WIDTH - 0.5) * 0.6

    # Subtle bed frame / mattress slightly cooler/warmer outline
    b = bed_roi.normalized()
    img[b.y0 : b.y1 + 1, b.x0 : b.x1 + 1] += 0.6

    # 2. Static ceiling lamp distractor (~25.8C peak, matching real ASH01202 top-right fixture!)
    if include_ceiling_lamp:
        lamp_mask = (yy >= 6) & (yy <= 22) & (xx >= 118) & (xx <= 144)
        lamp_d = ((xx - 131.0) / 13.0) ** 2 + ((yy - 14.0) / 8.0) ** 2
        img[lamp_mask] = np.maximum(img[lamp_mask], ambient_c + 6.5 * np.exp(-0.7 * lamp_d[lamp_mask]))

    # 3. Render articulated thermal humans
    for p in persons:
        s = p.scale
        torso_t = p.torso_temp_c - (2.2 if p.blanket_cover else 0.0)
        if p.posture == "standing":
            # Upright torso + arms + warm head at top
            _draw_ellipse(img, yy, xx, p.cx, p.cy + 6 * s, 9.5 * s, 19.0 * s, torso_t, 0.28)
            _draw_ellipse(img, yy, xx, p.cx, p.cy - 15 * s, 6.2 * s, 7.2 * s, p.head_temp_c, 0.18)
        elif p.posture == "sitting":
            _draw_ellipse(img, yy, xx, p.cx, p.cy + 4 * s, 10.5 * s, 13.0 * s, torso_t, 0.28)
            _draw_ellipse(img, yy, xx, p.cx, p.cy - 11 * s, 6.0 * s, 6.8 * s, p.head_temp_c, 0.18)
        elif p.posture == "lying_h":
            # Horizontal body (in bed or collapsed on floor)
            _draw_ellipse(img, yy, xx, p.cx + 6 * s, p.cy, 21.0 * s, 8.5 * s, torso_t, 0.30)
            _draw_ellipse(img, yy, xx, p.cx - 16 * s, p.cy - 1 * s, 6.2 * s, 5.8 * s, p.head_temp_c, 0.18)
        elif p.posture == "falling":
            # Diagonal mid-fall transition
            _draw_ellipse(img, yy, xx, p.cx + 3 * s, p.cy + 3 * s, 14.0 * s, 12.0 * s, torso_t, 0.28)
            _draw_ellipse(img, yy, xx, p.cx - 8 * s, p.cy - 7 * s, 6.0 * s, 6.2 * s, p.head_temp_c, 0.18)

    # 4. Realistic MI1602 thermal noise (NETD ~0.18C + subtle column FPN)
    col_fpn = rng.normal(0.0, 0.12, size=(1, WIDTH)).astype(np.float32)
    pix_noise = rng.normal(0.0, 0.22, size=(HEIGHT, WIDTH)).astype(np.float32)
    img = img + col_fpn + pix_noise
    return img


def encode_spi_frame(
    temp_c: np.ndarray,
    *,
    frame_counter: int,
    timestamp_ms: int,
    vdd_v: float = 3.302,
    die_temp_c: float = 32.5,
) -> bytes:
    """Encode a (120, 160) Celsius array into an exact 38,720-byte MI1602 SPI binary frame."""
    pixels_dk = np.clip(np.round((temp_c + KELVIN_OFFSET) * 10.0), 0, 65535).astype(np.uint16)
    crc = compute_pixel_crc16(pixels_dk)

    hdr = np.zeros(HEADER_WORDS, dtype=np.uint16)
    hdr[0] = frame_counter & 0xFFFF
    hdr[1] = int(round(vdd_v * 10000.0))
    hdr[2] = int(round((die_temp_c + KELVIN_OFFSET) * 100.0))
    hdr[3] = timestamp_ms & 0xFFFF
    hdr[4] = (timestamp_ms >> 16) & 0xFFFF
    hdr[5] = int(pixels_dk.max())
    hdr[6] = int(pixels_dk.min())
    hdr[7] = crc
    return hdr.astype(">u2").tobytes() + pixels_dk.astype(">u2").tobytes()


SCENARIO_META: dict[str, dict[str, Any]] = {
    "sim_ltc_real_service": {
        "title": "【仿真】真实上门护理服务（核验通过）",
        "description": "失能老人卧床静休，护理员入户靠近床边持续执行翻身照护后离场 → 验证多人拆框追踪与反假服务通过",
        "recommended_audit_mode": "service_order",
        "fps": 5,
        "duration_s": 28,
        "bed_roi": DEFAULT_SCENARIO_BED.to_dict(),
    },
    "sim_ltc_fake_service_ghost": {
        "title": "【仿真】假服务：快进快出/门口挂机未照护",
        "description": "老人独自在床，护理员仅在门口远端短暂停留 4 秒拍照即走，未靠近床区 → 触发疑似假服务告警",
        "recommended_audit_mode": "service_order",
        "fps": 5,
        "duration_s": 22,
        "bed_roi": DEFAULT_SCENARIO_BED.to_dict(),
    },
    "sim_ltc_fake_disability": {
        "title": "【仿真】假失能：重度卧床对象自主离床快走",
        "description": "申报重度失能卧床对象在无陪护时自主坐起、离床并在房间内来回快步直立行走 → 触发疑似假失能告警",
        "recommended_audit_mode": "auto",
        "fps": 5,
        "duration_s": 24,
        "bed_roi": DEFAULT_SCENARIO_BED.to_dict(),
    },
    "sim_ltc_fake_assessment_staged": {
        "title": "【仿真】假评估：评估员在场装卧床，走后立刻下床",
        "description": "评估员在床边查体 8 秒期间对象全程不动装失能，评估员刚离开 2 秒对象即自主起身满屋走动 → 触发疑似假评估演戏告警",
        "recommended_audit_mode": "auto",
        "fps": 5,
        "duration_s": 26,
        "bed_roi": DEFAULT_SCENARIO_BED.to_dict(),
    },
    "sim_ltc_fall_emergency": {
        "title": "【仿真】安全守护：离床行走突发跌倒告警",
        "description": "老人离床走到地面区域后突发快速下坠倒地且持续滞留未起 → 验证在床不误报、地面跌倒精准确认",
        "recommended_audit_mode": "auto",
        "fps": 5,
        "duration_s": 22,
        "bed_roi": DEFAULT_SCENARIO_BED.to_dict(),
    },
}


def generate_scenario_frames(scenario_name: str, seed: int = 2026) -> tuple[list[bytes], AnalyticsConfig]:
    """Generate a list of valid 38,720B SPI frames and matching AnalyticsConfig for a named LTC scenario."""
    if scenario_name not in SCENARIO_META:
        raise ValueError(f"Unknown scenario: {scenario_name}")

    meta = SCENARIO_META[scenario_name]
    fps = int(meta["fps"])
    duration_s = int(meta["duration_s"])
    n_frames = fps * duration_s
    dt_ms = int(round(1000.0 / fps))
    rng = np.random.default_rng(seed)

    bed = BedROI.from_dict(meta["bed_roi"]) or DEFAULT_SCENARIO_BED
    cfg = AnalyticsConfig(
        mount_mode="side_angled",
        bed_roi=bed,
        disability_level="severe_bedridden",
        service_min_duration_s=12.0,
        service_min_bedside_ratio=0.35,
        fake_disability_walk_s=6.0,
        assess_rebound_walk_s=3.5,
        fall_confirm_s=1.5,
    )

    frames: list[bytes] = []
    for i in range(n_frames):
        t = i / float(fps)
        persons: list[SimPerson] = []

        if scenario_name == "sim_ltc_real_service":
            # Patient lies in bed throughout (gentle turning motion)
            sway = math.sin(t * 0.7) * 1.2
            persons.append(SimPerson(cx=44.0 + sway, cy=82.0, posture="lying_h", blanket_cover=True))
            # Caregiver enters from right doorway (t=3..5), tends beside bed (t=5..22), leaves (t=22..25)
            if 3.0 <= t < 5.5:
                frac = (t - 3.0) / 2.5
                cg_x = 145.0 - frac * 55.0
                persons.append(SimPerson(cx=cg_x, cy=74.0, posture="standing"))
            elif 5.5 <= t < 22.0:
                # Active bedside care leaning & swaying near bed edge (x ~ 82..90)
                care_x = 84.0 + math.sin(t * 2.2) * 5.0
                care_y = 74.0 + math.cos(t * 1.8) * 3.0
                persons.append(SimPerson(cx=care_x, cy=care_y, posture="standing", head_temp_c=34.8))
            elif 22.0 <= t < 25.0:
                frac = (t - 22.0) / 3.0
                cg_x = 88.0 + frac * 62.0
                persons.append(SimPerson(cx=cg_x, cy=74.0, posture="standing"))

        elif scenario_name == "sim_ltc_fake_service_ghost":
            # Patient alone in bed
            persons.append(SimPerson(cx=44.0, cy=82.0, posture="lying_h", blanket_cover=True))
            # Caregiver steps into far right doorway (x=136) for 4s (far from bed!) and leaves
            if 4.0 <= t < 8.5:
                persons.append(SimPerson(cx=136.0 + math.sin(t * 1.5) * 1.5, cy=74.0, posture="standing", head_temp_c=34.5))

        elif scenario_name == "sim_ltc_fake_disability":
            # Severe-bedridden subject lies in bed (0..4s), sits on edge (4..6s), gets off & walks briskly (6..20s)
            if t < 4.0:
                persons.append(SimPerson(cx=44.0, cy=82.0, posture="lying_h", blanket_cover=True))
            elif t < 6.0:
                frac = (t - 4.0) / 2.0
                persons.append(SimPerson(cx=55.0 + frac * 15.0, cy=78.0 - frac * 4.0, posture="sitting"))
            elif t < 21.0:
                # Brisk pacing back and forth across room x in [88..138]
                phase = (t - 6.0) / 3.0
                x_pos = 113.0 + 24.0 * math.sin(phase * math.pi)
                persons.append(SimPerson(cx=x_pos, cy=72.0, posture="standing"))
            else:
                # Walks out of room
                pass

        elif scenario_name == "sim_ltc_fake_assessment_staged":
            # Assessor present bedside t=1..10s while subject lies completely still in bed
            if t < 11.5:
                persons.append(SimPerson(cx=44.0, cy=82.0, posture="lying_h", blanket_cover=True))
            elif t < 13.0:
                # Assessor just left -> immediately sits up!
                persons.append(SimPerson(cx=66.0, cy=75.0, posture="sitting"))
            else:
                # Immediately hops off bed and walks briskly around room!
                phase = (t - 13.0) / 3.2
                x_pos = 112.0 + 24.0 * math.sin(phase * math.pi)
                persons.append(SimPerson(cx=x_pos, cy=72.0, posture="standing"))

            if 1.0 <= t < 10.0:
                ax = 86.0 + math.sin(t * 1.6) * 4.0
                persons.append(SimPerson(cx=ax, cy=74.0, posture="standing", head_temp_c=34.8))

        elif scenario_name == "sim_ltc_fall_emergency":
            # Patient in bed (0..4s), gets out & walks to floor center-right (4..10s), falls (10..11.2s), immobile (11.2..22s)
            if t < 4.0:
                persons.append(SimPerson(cx=44.0, cy=82.0, posture="lying_h", blanket_cover=True))
            elif t < 10.0:
                frac = (t - 4.0) / 6.0
                x_pos = 68.0 + frac * 48.0
                persons.append(SimPerson(cx=x_pos, cy=68.0, posture="standing"))
            elif t < 11.2:
                # Rapid downward fall transition
                frac = (t - 10.0) / 1.2
                persons.append(SimPerson(cx=116.0, cy=68.0 + frac * 24.0, posture="falling"))
            else:
                # Collapsed horizontally on lower floor zone, motionless
                persons.append(SimPerson(cx=116.0, cy=98.0, posture="lying_h"))

        temp_img = render_synthetic_temp_frame(persons, bed_roi=bed, rng=rng)
        raw = encode_spi_frame(temp_img, frame_counter=i + 1, timestamp_ms=(i + 1) * dt_ms)
        frames.append(raw)

    return frames, cfg


def materialize_scenario_dataset(
    scenario_name: str,
    samples_root: Path,
    *,
    config_store_path: Path | None = None,
) -> Path:
    """Write a synthetic LTC scenario as a replayable MI1602 .bin dataset under data/samples/."""
    frames, cfg = generate_scenario_frames(scenario_name)
    out_dir = Path(samples_root) / scenario_name
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove old frames if regenerating
    for old in out_dir.glob("*.bin"):
        old.unlink()

    fps = int(SCENARIO_META[scenario_name]["fps"])
    for idx, raw in enumerate(frames):
        sec = idx // fps
        hh = sec // 3600
        mm = (sec % 3600) // 60
        ss = sec % 60
        fname = f"{hh:02d}{mm:02d}{ss:02d}_{idx:05d}.bin"
        (out_dir / fname).write_bytes(raw)

    # Save scenario metadata
    meta_out = dict(SCENARIO_META[scenario_name])
    meta_out["scenario_name"] = scenario_name
    meta_out["frame_count"] = len(frames)
    (out_dir / "scenario.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Pre-register BedROI and recommended config for this dataset scope if config store provided
    if config_store_path is not None:
        from .config import AnalyticsConfigStore
        store = AnalyticsConfigStore(config_store_path)
        scope = f"samples/{scenario_name}"
        store.set(scope, cfg)

    return out_dir
