"""CLI tool for offline 长护险 (LTC) business algorithm batch audit & synthetic scenario generation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_kit.analytics import (
    SCENARIO_META,
    AnalyticsConfigStore,
    BedROI,
    analyze_dataset_business,
    auto_detect_bed_from_dataset,
    materialize_scenario_dataset,
)
from thermal_kit.recorder import DatasetCatalog


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run MI1602 thermal business analytics (tracking, bed/fall, LTC 三假 anti-fraud) on offline datasets"
    )
    parser.add_argument(
        "--dataset",
        default="samples/ASH01202_20261214",
        help="Dataset ID under data/ (e.g. samples/ASH01202_20261214 or samples/sim_ltc_fall_emergency)",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "service_order", "assessment_order"],
        default="auto",
        help="LTC audit mode (default: auto)",
    )
    parser.add_argument("--stride", type=int, default=1, help="Frame stride (default: 1)")
    parser.add_argument(
        "--bed-roi",
        help="Optional Bed ROI override in sensor coords: x0,y0,x1,y1 (e.g. 12,54,76,108)",
    )
    parser.add_argument(
        "--auto-bed",
        action="store_true",
        help="Automatically fit oblique Bed ROI from sampled frames (lower precedence than --bed-roi)",
    )
    parser.add_argument(
        "--save-bed-roi",
        action="store_true",
        help="Persist resolved Bed ROI back to analytics_configs.json",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Optional data directory containing datasets and analytics_configs.json",
    )
    parser.add_argument(
        "--generate-scenarios",
        action="store_true",
        help="Generate all 5 synthetic LTC anti-fraud & fall .bin scenarios under data/samples/",
    )
    parser.add_argument("--json-out", help="Optional output path to save full JSON audit report")
    args = parser.parse_args()

    data_root = Path(args.data_root) if args.data_root else (ROOT / "data")
    if args.generate_scenarios:
        created = []
        for name in SCENARIO_META:
            out_dir = materialize_scenario_dataset(name, data_root / "samples", config_store_path=data_root)
            created.append(str(out_dir))
        print(json.dumps({"generated_scenarios": created}, ensure_ascii=False, indent=2))
        return

    catalog = DatasetCatalog(data_root)
    catalog.scan()
    ds = catalog.get(args.dataset)
    if ds is None:
        raise SystemExit(f"Dataset not found: {args.dataset}")

    store = AnalyticsConfigStore(data_root)
    cfg = store.get(args.dataset)
    auto_bed_dict = None
    if args.bed_roi:
        parts = [int(v.strip()) for v in args.bed_roi.split(",")]
        if len(parts) != 4:
            raise SystemExit("--bed-roi must be x0,y0,x1,y1")
        cfg.bed_roi = BedROI(*parts).normalized()
    elif args.auto_bed:
        ab_res = auto_detect_bed_from_dataset(ds, cfg, max_samples=200, source="auto_replay")
        if not ab_res.ok or ab_res.bed_roi is None:
            raise SystemExit(f"自动识别床位失败（{ab_res.status}）：{ab_res.summary}")
        cfg.bed_roi = ab_res.bed_roi
        auto_bed_dict = ab_res.to_dict()

    if args.save_bed_roi and cfg.bed_roi is not None:
        store.patch(args.dataset, {"bed_roi": cfg.bed_roi.to_dict()})

    report = analyze_dataset_business(ds, cfg, stride=args.stride, audit_mode=args.mode)
    if auto_bed_dict is not None:
        report["auto_bed"] = auto_bed_dict
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
