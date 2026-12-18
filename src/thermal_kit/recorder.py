"""Lossless 38,720-byte .bin session recorder and offline dataset loader."""

from __future__ import annotations

import json
import re
import struct
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from .protocol import SPI_FRAME_BYTES, ThermalFrame, parse_spi_frame

_TIME_PREFIX_RE = re.compile(r"^(\d{6})_")
_OSS_ORIGIN_RE = re.compile(r"^OSS_(.+?)_(\d{8})(?:_|$)")
_REC_ORIGIN_RE = re.compile(r"^(\d{8})_(\d{6})_([^_]+)(?:_|$)")


def parse_filename_hhmmss(filename: str) -> str:
    """Extract validated 6-digit wall-clock HHMMSS prefix from a .bin filename."""
    m = _TIME_PREFIX_RE.match(Path(filename).name)
    if not m:
        return ""
    raw = m.group(1)
    hh, mm, ss = int(raw[0:2]), int(raw[2:4]), int(raw[4:6])
    if 0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59:
        return raw
    return ""


def format_hhmmss(hhmmss: str) -> str:
    """Format a 6-digit HHMMSS string as 'HH:MM:SS' (returns '' if invalid)."""
    if len(hhmmss) != 6 or not hhmmss.isdigit():
        return ""
    hh, mm, ss = int(hhmmss[0:2]), int(hhmmss[2:4]), int(hhmmss[4:6])
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        return ""
    return f"{hh:02d}:{mm:02d}:{ss:02d}"


def hhmmss_to_seconds(hhmmss: str) -> int | None:
    """Convert validated 6-digit HHMMSS string to seconds since 00:00:00."""
    if len(hhmmss) != 6 or not hhmmss.isdigit():
        return None
    hh, mm, ss = int(hhmmss[0:2]), int(hhmmss[2:4]), int(hhmmss[4:6])
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        return None
    return hh * 3600 + mm * 60 + ss


def normalize_hhmmss_input(raw: str, *, pad_seconds: bool = True) -> str | None:
    """Normalize 'HH:MM:SS', 'HH:MM', 'HHMMSS', or 'HHMM' into canonical digits.

    When input only specifies hours and minutes, returns 'HHMM00' if `pad_seconds=True`
    or 'HHMM' if `pad_seconds=False`. Returns None if input is empty or invalid.
    """
    s = str(raw or "").strip()
    if not s:
        return None
    if ":" in s:
        parts = s.split(":")
        if len(parts) not in (2, 3) or not all(p.isdigit() and 1 <= len(p) <= 2 for p in parts):
            return None
        hh, mm = int(parts[0]), int(parts[1])
        ss = int(parts[2]) if len(parts) == 3 else None
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            return None
        if ss is None:
            return f"{hh:02d}{mm:02d}{'00' if pad_seconds else ''}"
        if not (0 <= ss <= 59):
            return None
        return f"{hh:02d}{mm:02d}{ss:02d}"

    if not s.isdigit():
        return None
    if len(s) == 4:
        hh, mm = int(s[0:2]), int(s[2:4])
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            return None
        return f"{hh:02d}{mm:02d}{'00' if pad_seconds else ''}"
    if len(s) == 6:
        hh, mm, ss = int(s[0:2]), int(s[2:4]), int(s[4:6])
        if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
            return None
        return s
    return None


def parse_dataset_origin(category: str, name: str) -> tuple[str, str]:
    """Infer `(device_id, YYYYMMDD)` from dataset category and directory name."""
    if category == "samples":
        return ("", "")
    m_oss = _OSS_ORIGIN_RE.match(name)
    if m_oss:
        return (m_oss.group(1), m_oss.group(2))
    m_rec = _REC_ORIGIN_RE.match(name)
    if m_rec:
        return (m_rec.group(3), m_rec.group(1))
    return ("", "")


def _bin_sort_key(path: Path) -> tuple[str, str, int, int, str]:
    """Sort .bin frames chronologically even when cloud filenames use random hash suffixes.

    Cloud exports like `102609_39816fcd.bin` share the same HHMMSS prefix within a second
    followed by a random hex suffix. Reading the first 10 header bytes (frame_counter and
    32-bit sensor timestamp_ms) restores exact intra-second ordering while preserving
    macro chronological order across any device reboot.
    """
    m = _TIME_PREFIX_RE.match(path.name)
    time_bucket = m.group(1) if m else path.stem
    try:
        with path.open("rb") as f:
            head = f.read(10)
        if len(head) == 10:
            fc, _vdd, _tdie, ts_lo, ts_hi = struct.unpack(">5H", head)
            ts_ms = (ts_hi << 16) | ts_lo
            return (str(path.parent), time_bucket, ts_ms, fc, path.name)
    except OSError:
        pass
    return (str(path.parent), time_bucket, 0, 0, path.name)


def sort_bin_files(paths: Iterable[Path]) -> list[Path]:
    """Return MI1602 .bin paths sorted in true chronological order."""
    return sorted(paths, key=_bin_sort_key)


class FrameRecorder:
    """Thread-safe lossless recorder saving untouched 38,720-byte MI1602 SPI frames."""

    def __init__(self, recordings_root: Path) -> None:
        self.recordings_root = Path(recordings_root)
        self.recordings_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._active = False
        self._session_dir: Path | None = None
        self._session_id: str = ""
        self._device_id: str = ""
        self._label: str = ""
        self._started_at: float = 0.0
        self._frame_count: int = 0
        self._bytes_written: int = 0

    def start(self, device_id: str, label: str = "") -> dict[str, Any]:
        with self._lock:
            if self._active:
                return self.status_unlocked()
            now = datetime.now()
            ts_str = now.strftime("%Y%m%d_%H%M%S")
            safe_dev = "".join(c for c in device_id if c.isalnum() or c in "-_") or "device"
            safe_label = "".join(c for c in label.strip() if c.isalnum() or c in "-_")
            folder_name = f"{ts_str}_{safe_dev}" + (f"_{safe_label}" if safe_label else "")
            session_dir = self.recordings_root / folder_name
            session_dir.mkdir(parents=True, exist_ok=True)

            self._active = True
            self._session_dir = session_dir
            self._session_id = folder_name
            self._device_id = safe_dev
            self._label = safe_label
            self._started_at = time.time()
            self._frame_count = 0
            self._bytes_written = 0
            self._write_manifest_unlocked(status="recording")
            return self.status_unlocked()

    def write_frame(self, frame: ThermalFrame) -> Path | None:
        with self._lock:
            if not self._active or self._session_dir is None:
                return None
            self._frame_count += 1
            now_hms = datetime.now().strftime("%H%M%S")
            fname = f"{now_hms}_{self._frame_count:06d}_fc{frame.header.frame_counter:05d}.bin"
            fpath = self._session_dir / fname
            fpath.write_bytes(frame.raw)
            self._bytes_written += len(frame.raw)
            return fpath

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if not self._active:
                return self.status_unlocked()
            self._write_manifest_unlocked(status="completed")
            summary = self.status_unlocked()
            self._active = False
            return summary

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self.status_unlocked()

    def status_unlocked(self) -> dict[str, Any]:
        duration_s = (time.time() - self._started_at) if self._active else 0.0
        return {
            "active": self._active,
            "session_id": self._session_id,
            "device_id": self._device_id,
            "label": self._label,
            "path": str(self._session_dir) if self._session_dir else "",
            "frame_count": self._frame_count,
            "bytes_written": self._bytes_written,
            "duration_s": round(duration_s, 1),
        }

    def _write_manifest_unlocked(self, status: str) -> None:
        if self._session_dir is None:
            return
        manifest = {
            "session_id": self._session_id,
            "device_id": self._device_id,
            "label": self._label,
            "status": status,
            "started_at": datetime.fromtimestamp(self._started_at).isoformat(timespec="seconds"),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "frame_count": self._frame_count,
            "bytes_written": self._bytes_written,
            "frame_bytes": SPI_FRAME_BYTES,
            "format": "MI1602_SPI_BE_38720B",
        }
        (self._session_dir / "session.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )


class OfflineDataset:
    """Indexed collection of 38,720-byte .bin frames for instant random-access replay."""

    def __init__(self, dataset_id: str, name: str, category: str, root_dir: Path, files: list[Path]) -> None:
        self.dataset_id = dataset_id
        self.name = name
        self.category = category
        self.root_dir = root_dir
        self.files = files
        self.device_id, self.date_str = parse_dataset_origin(category, name)
        self.frame_hhmmss: list[str] = [parse_filename_hhmmss(p.name) for p in files]
        self._frame_secs: list[int | None] = [
            hhmmss_to_seconds(t) if t else None for t in self.frame_hhmmss
        ]
        non_empty = [t for t in self.frame_hhmmss if t]
        self.first_hhmmss: str = non_empty[0] if non_empty else ""
        self.last_hhmmss: str = non_empty[-1] if non_empty else ""

    @property
    def frame_count(self) -> int:
        return len(self.files)

    def find_nearest_frame_index(self, target_time: str) -> dict[str, Any]:
        """Locate the chronologically earliest frame closest to `target_time` (HH:MM:SS or HHMM)."""
        norm = normalize_hhmmss_input(target_time, pad_seconds=True)
        if norm is None:
            raise ValueError(f"时间格式无效: {target_time!r}，请使用 HH:MM:SS 或 HHMM")
        target_s = hhmmss_to_seconds(norm)
        assert target_s is not None

        if not self.files:
            return {
                "target_hhmmss": norm,
                "target_time": format_hhmmss(norm),
                "index": 0,
                "matched_hhmmss": "",
                "matched_time": "",
                "delta_s": None,
                "in_range": False,
            }

        valid_pairs = [(i, s) for i, s in enumerate(self._frame_secs) if s is not None]
        if not valid_pairs:
            return {
                "target_hhmmss": norm,
                "target_time": format_hhmmss(norm),
                "index": 0,
                "matched_hhmmss": "",
                "matched_time": "",
                "delta_s": None,
                "in_range": False,
            }

        best_idx = valid_pairs[0][0]
        best_delta: int | None = None
        for idx, sec in valid_pairs:
            diff = abs(sec - target_s)
            circ = min(diff, 86400 - diff)
            if best_delta is None or circ < best_delta:
                best_delta = circ
                best_idx = idx
                if circ == 0:
                    break

        first_s = valid_pairs[0][1]
        last_s = valid_pairs[-1][1]
        if first_s <= last_s:
            raw_in_bounds = (first_s - 2) <= target_s <= (last_s + 2)
        else:
            raw_in_bounds = target_s >= (first_s - 2) or target_s <= (last_s + 2)
        in_range = bool(raw_in_bounds and best_delta is not None and best_delta <= 20)

        matched = self.frame_hhmmss[best_idx]
        return {
            "target_hhmmss": norm,
            "target_time": format_hhmmss(norm),
            "index": best_idx,
            "matched_hhmmss": matched,
            "matched_time": format_hhmmss(matched),
            "delta_s": best_delta,
            "in_range": in_range,
        }

    def get_frame(self, index: int, *, verify_crc: bool = True) -> ThermalFrame:
        if not self.files:
            raise IndexError("Dataset has no frames")
        idx = max(0, min(index, len(self.files) - 1))
        fpath = self.files[idx]
        raw = fpath.read_bytes()
        return parse_spi_frame(
            raw,
            verify_crc=verify_crc,
            received_at=fpath.stat().st_mtime,
            source_name=f"{self.name}/{fpath.name}",
        )

    def to_summary(self) -> dict[str, Any]:
        total_mb = (len(self.files) * SPI_FRAME_BYTES) / (1024 * 1024)
        return {
            "id": self.dataset_id,
            "name": self.name,
            "category": self.category,
            "path": str(self.root_dir),
            "device_id": self.device_id,
            "date": self.date_str,
            "frame_count": len(self.files),
            "size_mb": round(total_mb, 2),
            "first_file": self.files[0].name if self.files else "",
            "last_file": self.files[-1].name if self.files else "",
            "first_hhmmss": self.first_hhmmss,
            "last_hhmmss": self.last_hhmmss,
            "first_time": format_hhmmss(self.first_hhmmss),
            "last_time": format_hhmmss(self.last_hhmmss),
        }


class DatasetCatalog:
    """Discovers offline .bin datasets under recordings/ and samples/ directories."""

    def __init__(self, data_root: Path) -> None:
        self.data_root = Path(data_root)
        self._cache: dict[str, OfflineDataset] = {}

    def scan(self) -> list[dict[str, Any]]:
        datasets: dict[str, OfflineDataset] = {}
        for category in ("recordings", "oss_cache", "samples"):
            cat_dir = self.data_root / category
            if not cat_dir.exists():
                continue
            for entry in sorted(cat_dir.iterdir(), key=lambda p: p.name, reverse=True):
                if not entry.is_dir():
                    continue
                bins = sort_bin_files(
                    p for p in entry.rglob("*.bin")
                    if p.is_file() and p.stat().st_size == SPI_FRAME_BYTES
                )
                if not bins:
                    continue
                ds_id = f"{category}/{entry.name}"
                datasets[ds_id] = OfflineDataset(
                    dataset_id=ds_id,
                    name=entry.name,
                    category=category,
                    root_dir=entry,
                    files=bins,
                )
        self._cache = datasets
        return [ds.to_summary() for ds in datasets.values()]

    def list_cached(self) -> list[dict[str, Any]]:
        """Return cached dataset summaries without touching the filesystem."""
        return [ds.to_summary() for ds in self._cache.values()]

    def get(self, dataset_id: str) -> OfflineDataset | None:
        if dataset_id not in self._cache:
            self.scan()
        return self._cache.get(dataset_id)


def extract_rar_dataset(rar_path: Path, dest_dir: Path) -> int:
    """Extract a .rar archive of MI1602 .bin frames using Windows built-in tar."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xf", str(rar_path), "-C", str(dest_dir)], check=True)
    return sum(1 for p in dest_dir.rglob("*.bin") if p.is_file() and p.stat().st_size == SPI_FRAME_BYTES)
