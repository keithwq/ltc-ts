"""MI1602 (Panther) / MI48xx SPI binary frame parser, CRC-16 validator, and sequence analyzer."""

from __future__ import annotations

import binascii
import time
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

WIDTH = 160
HEIGHT = 120
PIXEL_COUNT = WIDTH * HEIGHT
HEADER_WORDS = 160
HEADER_BYTES = HEADER_WORDS * 2  # 320 bytes
PIXEL_BYTES = PIXEL_COUNT * 2  # 38,400 bytes
SPI_FRAME_BYTES = HEADER_BYTES + PIXEL_BYTES  # 38,720 bytes
KELVIN_OFFSET = 273.15


@dataclass(slots=True)
class FrameHeader:
    """Parsed 160-word MI48xx SPI Frame Header."""

    frame_counter: int
    vdd_v: float
    die_temp_c: float
    timestamp_ms: int
    max_temp_c: float
    min_temp_c: float
    crc_expected: int
    iplock1: int
    iplock2: int
    uc_mean_c: float
    uc_middle_c: float
    uc_min_c: float
    uc_max_c: float

    def to_dict(self) -> dict:
        return {
            "frame_counter": self.frame_counter,
            "vdd_v": round(self.vdd_v, 4),
            "die_temp_c": round(self.die_temp_c, 2),
            "timestamp_ms": self.timestamp_ms,
            "max_temp_c": round(self.max_temp_c, 2),
            "min_temp_c": round(self.min_temp_c, 2),
            "crc_expected": f"0x{self.crc_expected:04X}",
            "iplock1": self.iplock1,
            "iplock2": self.iplock2,
        }


@dataclass(slots=True)
class ThermalFrame:
    """One MI1602 160x120 thermal frame decoded from 38,720-byte SPI binary format."""

    raw: bytes
    header: FrameHeader
    pixels_dk: np.ndarray  # uint16 (120, 160), native endianness, unit 0.1 K (deci-Kelvin)
    crc_actual: int
    crc_ok: bool
    received_at: float
    source_name: str = ""
    crc_verified: bool = True

    @property
    def temp_c(self) -> np.ndarray:
        """Return 2D float32 temperature array in degrees Celsius, shape (120, 160)."""
        return self.pixels_dk.astype(np.float32) * 0.1 - KELVIN_OFFSET

    def stats(self) -> dict:
        px = self.pixels_dk
        min_c = float(px.min()) * 0.1 - KELVIN_OFFSET
        max_c = float(px.max()) * 0.1 - KELVIN_OFFSET
        mean_c = float(px.mean()) * 0.1 - KELVIN_OFFSET
        std_c = float(px.std()) * 0.1
        return {
            "min_c": round(min_c, 2),
            "max_c": round(max_c, 2),
            "mean_c": round(mean_c, 2),
            "std_c": round(std_c, 2),
        }

    def to_meta_dict(self) -> dict:
        return {
            "width": WIDTH,
            "height": HEIGHT,
            "received_at": self.received_at,
            "source_name": self.source_name,
            "crc_ok": self.crc_ok,
            "crc_actual": f"0x{self.crc_actual:04X}",
            "header": self.header.to_dict(),
            "stats": self.stats(),
        }


def compute_pixel_crc16(pixels_u16: np.ndarray) -> int:
    """Compute MI48xx Frame Header CRC-16/CCITT-FALSE over pixel words.

    Empirical verification on ASH01202 / ASH01203 SPI frames confirms MI48xx computes
    CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over the little-endian (<u2) byte
    order of the 19,200 pixel words even when transmitted big-endian (>u2) over SPI.
    """
    le_bytes = np.ascontiguousarray(pixels_u16, dtype="<u2").tobytes()
    return binascii.crc_hqx(le_bytes, 0xFFFF)


def parse_spi_frame(
    raw: bytes | bytearray | memoryview,
    *,
    verify_crc: bool = True,
    received_at: float | None = None,
    source_name: str = "",
) -> ThermalFrame:
    """Decode a 38,720-byte big-endian MI1602/MI48xx SPI binary frame."""
    raw_bytes = bytes(raw)
    if len(raw_bytes) != SPI_FRAME_BYTES:
        raise ValueError(
            f"Invalid MI1602 SPI frame size: expected {SPI_FRAME_BYTES} bytes, got {len(raw_bytes)}"
        )

    hdr = np.frombuffer(raw_bytes, dtype=">u2", count=HEADER_WORDS, offset=0)
    pixels_be = np.frombuffer(raw_bytes, dtype=">u2", count=PIXEL_COUNT, offset=HEADER_BYTES)
    # Convert to native uint16 array of shape (120, 160) for fast downstream math & WS serialization.
    pixels_dk = np.array(pixels_be, dtype=np.uint16, copy=True).reshape((HEIGHT, WIDTH))

    header = FrameHeader(
        frame_counter=int(hdr[0]),
        vdd_v=int(hdr[1]) / 10000.0,
        die_temp_c=int(hdr[2]) / 100.0 - KELVIN_OFFSET,
        timestamp_ms=(int(hdr[4]) << 16) | int(hdr[3]),
        max_temp_c=int(hdr[5]) / 10.0 - KELVIN_OFFSET,
        min_temp_c=int(hdr[6]) / 10.0 - KELVIN_OFFSET,
        crc_expected=int(hdr[7]),
        iplock1=int(hdr[10]),
        iplock2=int(hdr[11]),
        uc_mean_c=int(hdr[24]) / 10.0 - KELVIN_OFFSET,
        uc_middle_c=int(hdr[25]) / 10.0 - KELVIN_OFFSET,
        uc_min_c=int(hdr[28]) / 10.0 - KELVIN_OFFSET,
        uc_max_c=int(hdr[29]) / 10.0 - KELVIN_OFFSET,
    )

    if verify_crc:
        crc_actual = compute_pixel_crc16(pixels_dk)
        crc_ok = crc_actual == header.crc_expected
    else:
        crc_actual = header.crc_expected
        crc_ok = True

    return ThermalFrame(
        raw=raw_bytes,
        header=header,
        pixels_dk=pixels_dk,
        crc_actual=crc_actual,
        crc_ok=crc_ok,
        received_at=time.time() if received_at is None else received_at,
        source_name=source_name,
        crc_verified=bool(verify_crc),
    )


def detect_outlier_pixels(frames_dk: Sequence[np.ndarray], threshold_c: float = 3.0) -> dict:
    """Detect candidate stuck or static hot/cold outlier pixels across a sequence of frames.

    A pixel is flagged as a static outlier candidate if its temporal mean deviates from its
    local 3x3 neighborhood median by more than `threshold_c` degrees Celsius, or if it has
    near-zero temporal variance while the surrounding scene fluctuates.
    """
    if not frames_dk:
        return {"candidate_count": 0, "stuck_count": 0, "spatial_outlier_count": 0, "top_outliers": []}

    stack = np.stack(frames_dk, axis=0).astype(np.float32) * 0.1 - KELVIN_OFFSET
    mean_img = stack.mean(axis=0)
    std_img = stack.std(axis=0)

    # Pure-NumPy 3x3 neighborhood median (no scipy dependency required)
    padded = np.pad(mean_img, 1, mode="edge")
    neighbors = np.stack(
        [
            padded[dy : dy + HEIGHT, dx : dx + WIDTH]
            for dy in range(3)
            for dx in range(3)
        ],
        axis=0,
    )
    local_med = np.median(neighbors, axis=0)
    diff = np.abs(mean_img - local_med)

    spatial_mask = diff > threshold_c
    stuck_mask = (std_img < 0.01) & (len(frames_dk) >= 10)
    combined_mask = spatial_mask | stuck_mask

    ys, xs = np.where(combined_mask)
    order = np.argsort(-diff[ys, xs])[:15]
    top_outliers = [
        {
            "x": int(xs[i]),
            "y": int(ys[i]),
            "mean_c": round(float(mean_img[ys[i], xs[i]]), 2),
            "local_med_c": round(float(local_med[ys[i], xs[i]]), 2),
            "delta_c": round(float(diff[ys[i], xs[i]]), 2),
            "std_c": round(float(std_img[ys[i], xs[i]]), 3),
        }
        for i in order
    ]

    return {
        "threshold_c": threshold_c,
        "candidate_count": int(combined_mask.sum()),
        "spatial_outlier_count": int(spatial_mask.sum()),
        "stuck_count": int(stuck_mask.sum()),
        "spec_limit": 200,
        "within_spec": int(combined_mask.sum()) <= 200,
        "top_outliers": top_outliers,
    }


def analyze_frame_sequence(
    frames: Iterable[ThermalFrame],
    *,
    outlier_sample_limit: int = 120,
) -> dict:
    """Generate a hardware & data-quality health report for a sequence of MI1602 frames."""
    vdds: list[float] = []
    tdies: list[float] = []
    fcs: list[int] = []
    tss: list[int] = []
    mins: list[float] = []
    maxs: list[float] = []
    means: list[float] = []
    crc_ok_count = 0
    total = 0

    sampled_pixels: list[np.ndarray] = []
    all_frames_list = list(frames)
    total = len(all_frames_list)
    if total == 0:
        return {"total_frames": 0}

    sample_stride = max(1, total // outlier_sample_limit)
    for i, fr in enumerate(all_frames_list):
        h = fr.header
        vdds.append(h.vdd_v)
        tdies.append(h.die_temp_c)
        fcs.append(h.frame_counter)
        tss.append(h.timestamp_ms)
        st = fr.stats()
        mins.append(st["min_c"])
        maxs.append(st["max_c"])
        means.append(st["mean_c"])
        if fr.crc_ok:
            crc_ok_count += 1
        if i % sample_stride == 0 and len(sampled_pixels) < outlier_sample_limit:
            sampled_pixels.append(fr.pixels_dk)

    vdd_arr = np.array(vdds, dtype=np.float64)
    tdie_arr = np.array(tdies, dtype=np.float64)
    fc_arr = np.array(fcs, dtype=np.int64)
    ts_arr = np.array(tss, dtype=np.int64)

    # Account for possible device reboots (timestamp reset / frame counter wrap)
    ts_diffs = np.diff(ts_arr)
    fc_diffs = np.diff(fc_arr)
    valid_steps = (ts_diffs > 0) & (ts_diffs < 60_000) & (fc_diffs >= 0) & (fc_diffs < 5000)
    reboots = int(np.sum(ts_diffs < 0))

    if np.any(valid_steps):
        total_elapsed_s = float(ts_diffs[valid_steps].sum()) / 1000.0
        total_fc_delta = int(fc_diffs[valid_steps].sum())
        effective_rx_fps = float(valid_steps.sum()) / total_elapsed_s if total_elapsed_s > 0 else 0.0
        sensor_fps = float(total_fc_delta) / total_elapsed_s if total_elapsed_s > 0 else 0.0
        median_fc_step = float(np.median(fc_diffs[valid_steps]))
        max_fc_step = int(np.max(fc_diffs[valid_steps]))
    else:
        total_elapsed_s = 0.0
        effective_rx_fps = 0.0
        sensor_fps = 0.0
        median_fc_step = 0.0
        max_fc_step = 0

    # MI1602 datasheet: normal VDD 3.2~3.4V, high-precision spec 3.30 +/- 0.01V
    vdd_in_normal = bool((vdd_arr >= 3.2).all() and (vdd_arr <= 3.4).all())
    vdd_in_precision = bool((vdd_arr >= 3.29).all() and (vdd_arr <= 3.31).all())

    outliers = detect_outlier_pixels(sampled_pixels)

    return {
        "total_frames": total,
        "crc_ok_count": crc_ok_count,
        "crc_pass_rate_pct": round(100.0 * crc_ok_count / total, 3),
        "reboots_detected": reboots,
        "elapsed_sensor_s": round(total_elapsed_s, 2),
        "sensor_internal_fps": round(sensor_fps, 2),
        "effective_received_fps": round(effective_rx_fps, 2),
        "fc_step_median": round(median_fc_step, 1),
        "fc_step_max": max_fc_step,
        "vdd": {
            "min_v": round(float(vdd_arr.min()), 4),
            "mean_v": round(float(vdd_arr.mean()), 4),
            "max_v": round(float(vdd_arr.max()), 4),
            "ripple_mv": round(float((vdd_arr.max() - vdd_arr.min()) * 1000.0), 2),
            "within_normal_3v2_3v4": vdd_in_normal,
            "within_precision_3v30_10mv": vdd_in_precision,
        },
        "die_temp_c": {
            "start_c": round(float(tdie_arr[0]), 2),
            "end_c": round(float(tdie_arr[-1]), 2),
            "min_c": round(float(tdie_arr.min()), 2),
            "max_c": round(float(tdie_arr.max()), 2),
            "drift_c": round(float(tdie_arr.max() - tdie_arr.min()), 2),
        },
        "scene_temp_c": {
            "min_c": round(float(min(mins)), 2),
            "mean_c": round(float(np.mean(means)), 2),
            "max_c": round(float(max(maxs)), 2),
        },
        "outlier_pixels": outliers,
    }
