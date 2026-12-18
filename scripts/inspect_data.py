"""Batch hardware & data-quality health check for MI1602 .bin datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_kit.protocol import SPI_FRAME_BYTES, analyze_frame_sequence, parse_spi_frame
from thermal_kit.recorder import sort_bin_files


def inspect_directory(target: Path, output_json: Path | None = None) -> dict:
    bins = sort_bin_files(
        p for p in target.rglob("*.bin") if p.is_file() and p.stat().st_size == SPI_FRAME_BYTES
    )
    if not bins:
        raise FileNotFoundError(f"No {SPI_FRAME_BYTES}-byte .bin frames found under {target}")

    frames = [
        parse_spi_frame(p.read_bytes(), verify_crc=True, received_at=p.stat().st_mtime, source_name=p.name)
        for p in bins
    ]
    report = analyze_frame_sequence(frames)
    report["source_dir"] = str(target)
    report["first_file"] = bins[0].name
    report["last_file"] = bins[-1].name

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a directory of 38,720-byte MI1602 .bin frames")
    parser.add_argument(
        "path",
        nargs="?",
        default=str(ROOT / "data" / "samples" / "ASH01202_20261214"),
        help="Directory containing .bin frames",
    )
    parser.add_argument("--json-out", help="Optional path to save JSON report")
    args = parser.parse_args()

    out_path = Path(args.json_out) if args.json_out else None
    report = inspect_directory(Path(args.path), output_json=out_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
