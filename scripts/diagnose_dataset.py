"""One-click MI1602 .bin dataset diagnostic, rural-4G downsampling stress test & D06 ground-truth evaluator.

Examples:
  1) Run built-in regression & counterfactual stress suite (no real data needed yet):
       python scripts/diagnose_dataset.py --run-stress-suite

  2) Diagnose any local folder of real 38,720B .bin frames (outputs JSON + readable Markdown):
       python scripts/diagnose_dataset.py data/samples/01_real_clip --bed-roi 12,54,76,108 --mode auto --out-dir reports/

  3) Evaluate against ground-truth labels (D06 stratified metrics):
       python scripts/diagnose_dataset.py data/samples/01_real_clip --annotations labels.json --bed-roi 12,54,76,108
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_kit.analytics import (
    AnalyticsConfig,
    AnalyticsConfigStore,
    BedROI,
    auto_detect_bed_from_dataset,
    render_compliance_report_html,
)
from thermal_kit.analytics.evaluation import (
    diagnose_bin_directory,
    evaluate_against_annotations,
    render_diagnostic_markdown,
    run_algorithm_stress_suite,
)
from thermal_kit.protocol import SPI_FRAME_BYTES, parse_spi_frame
from thermal_kit.recorder import OfflineDataset, sort_bin_files


def _parse_bed_roi(text: str | None) -> BedROI | None:
    if not text:
        return None
    parts = [int(v.strip()) for v in text.split(",")]
    if len(parts) != 4:
        raise SystemExit("--bed-roi 必须为 4 个整数坐标：x0,y0,x1,y1（例如 12,54,76,108）")
    return BedROI(*parts).normalized()


def _parse_bed_poly(text: str | None) -> BedROI | None:
    if not text:
        return None
    pts: list[tuple[int, int]] = []
    for tok in text.split(";"):
        tok = tok.strip()
        if not tok:
            continue
        xy = [int(v.strip()) for v in tok.split(",")]
        if len(xy) != 2:
            raise SystemExit("--bed-poly 格式须为 x0,y0;x1,y1;x2,y2;...（至少 3 个顶点）")
        pts.append((xy[0], xy[1]))
    if len(pts) < 3:
        raise SystemExit("--bed-poly 至少需要 3 个顶点坐标")
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return BedROI(min(xs), min(ys), max(xs), max(ys), polygon=pts).normalized()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MI1602 热成像与长护险“三假”算法一键体检、降帧压测与分层评测工具"
    )
    parser.add_argument(
        "target_dir",
        nargs="?",
        help="包含 38,720B .bin 帧的本地目录（如 data/samples/01_卧床盖被）",
    )
    parser.add_argument(
        "--run-stress-suite",
        action="store_true",
        help="运行内置 5 大长护险场景 + 弱网/缺检/跳帧/高噪反例压测套件（无需真实数据即可验证）",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "service_order", "assessment_order"],
        default="auto",
        help="三假核验模式：auto（日常综合）| service_order（护理工单）| assessment_order（评估工单）",
    )
    parser.add_argument(
        "--profile",
        choices=["demo_quick", "production_ltc"],
        default="demo_quick",
        help="确定性合规规则集（默认 demo_quick）",
    )
    parser.add_argument(
        "--mount-mode",
        choices=["side_angled", "top_down"],
        default=None,
        help="机位视角覆盖：side_angled（侧斜，默认）或 top_down（俯视）",
    )
    parser.add_argument(
        "--disability-level",
        choices=["severe_bedridden", "moderate", "mild"],
        default=None,
        help="申报失能等级覆盖（默认 severe_bedridden）",
    )
    parser.add_argument(
        "--bed-roi",
        default=None,
        help="床区像素坐标 x0,y0,x1,y1（例如 12,54,76,108）",
    )
    parser.add_argument(
        "--bed-poly",
        default=None,
        help="斜床多边形顶点 x0,y0;x1,y1;x2,y2;...（优先级高于 --bed-roi）",
    )
    parser.add_argument(
        "--auto-bed",
        action="store_true",
        help="自动识别斜床多边形床区（优先级低于 --bed-poly / --bed-roi）",
    )
    parser.add_argument(
        "--save-bed-roi",
        action="store_true",
        help="将本次生效的床区写回 data/analytics_configs.json",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="配置存储目录（默认仓库 data/）",
    )
    parser.add_argument(
        "--annotations",
        default=None,
        help="可选真值标注 JSON 文件路径（按 D06 标准输出检测/跟踪/四姿态/跌倒/三假分层评测表）",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="最多读取前 N 帧（用于超长目录快速抽检）",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="输出报告目录（自动写入 report.md、report.json 与可选合规核验单 compliance.html）",
    )
    args = parser.parse_args()

    if args.run_stress_suite:
        suite = run_algorithm_stress_suite()
        print(f"\n=== MI1602 长护险算法回归与反例压测结果：{suite['passed_cases']}/{suite['total_cases']} 通过 ===\n")
        for c in suite["cases"]:
            icon = "[PASS]" if c["passed"] else "[FAIL]"
            print(f"{icon} {c['case_id']}: {c['title']}")
            print(f"       {c['detail']}")
        if args.out_dir:
            out_dir = Path(args.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "stress_suite.json").write_text(
                json.dumps(suite, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"\n已保存压测 JSON 报告至：{out_dir / 'stress_suite.json'}")
        if not suite["all_passed"]:
            raise SystemExit(1)
        if not args.target_dir:
            return

    if not args.target_dir:
        parser.print_help()
        raise SystemExit("\n请传入 .bin 目录路径，或加上 --run-stress-suite 运行内置算法压测。")

    target = Path(args.target_dir)
    if not target.exists():
        raise SystemExit(f"目录不存在：{target}")

    # Load saved scope config if present in data/analytics_configs.json
    data_root = Path(args.data_root) if args.data_root else (ROOT / "data")
    store = AnalyticsConfigStore(data_root)
    scope_guess = f"samples/{target.name}"
    cfg = store.get(scope_guess) if scope_guess in store.list_scopes() else AnalyticsConfig()
    if args.mount_mode:
        cfg.mount_mode = args.mount_mode
    if args.disability_level:
        cfg.disability_level = args.disability_level

    auto_bed_dict = None
    if args.bed_poly:
        cfg.bed_roi = _parse_bed_poly(args.bed_poly)
    elif args.bed_roi:
        cfg.bed_roi = _parse_bed_roi(args.bed_roi)
    elif args.auto_bed:
        valid_bins = sort_bin_files(
            p for p in target.rglob("*.bin") if p.is_file() and p.stat().st_size == SPI_FRAME_BYTES
        )
        if args.max_frames and args.max_frames > 0:
            valid_bins = valid_bins[: args.max_frames]
        if not valid_bins:
            raise SystemExit(f"目录中未找到有效的 {SPI_FRAME_BYTES}B .bin 文件：{target}")
        ds = OfflineDataset(scope_guess, target.name, "samples", target, valid_bins)
        t_ab = time.perf_counter()
        ab_res = auto_detect_bed_from_dataset(ds, cfg, max_samples=200, source="auto_replay")
        ab_elapsed = time.perf_counter() - t_ab
        if not ab_res.ok or ab_res.bed_roi is None:
            raise SystemExit(f"自动识别床位失败（{ab_res.status}）：{ab_res.summary}")
        cfg.bed_roi = ab_res.bed_roi
        auto_bed_dict = {**ab_res.to_dict(), "fit_seconds": round(ab_elapsed, 3)}
        print(
            f"[AUTO-BED] {scope_guess} 拟合耗时 {ab_elapsed:.3f}s · 占比 {ab_res.bed_area_pct:.1f}% · "
            f"倾角 {ab_res.angle_deg:.1f}° · 顶点 {ab_res.bed_roi.polygon}",
            file=sys.stderr,
        )

    if args.save_bed_roi and cfg.bed_roi is not None:
        store.patch(scope_guess, {"bed_roi": cfg.bed_roi.to_dict()})

    diag = diagnose_bin_directory(
        target,
        cfg,
        audit_mode=args.mode,
        profile_id=args.profile,
        max_frames=args.max_frames,
    )
    if auto_bed_dict is not None:
        diag["auto_bed"] = auto_bed_dict
    md_text = render_diagnostic_markdown(diag)
    print(md_text)

    gt_eval = None
    if args.annotations:
        ann_path = Path(args.annotations)
        annotations = json.loads(ann_path.read_text(encoding="utf-8"))
        bins = sort_bin_files(
            p for p in target.rglob("*.bin") if p.is_file() and p.stat().st_size == SPI_FRAME_BYTES
        )
        if args.max_frames and args.max_frames > 0:
            bins = bins[: args.max_frames]
        frames = [
            parse_spi_frame(p.read_bytes(), verify_crc=True, received_at=p.stat().st_mtime, source_name=p.name)
            for p in bins
        ]
        gt_eval = evaluate_against_annotations(
            frames, annotations, cfg, audit_mode=args.mode, profile_id=args.profile
        )
        print("## 五、D06 真值分层评测摘要\n")
        print(json.dumps(gt_eval, ensure_ascii=False, indent=2))

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "diagnostic_report.md").write_text(md_text, encoding="utf-8")
        full_json = dict(diag)
        if gt_eval is not None:
            full_json["ground_truth_evaluation"] = gt_eval
        (out_dir / "diagnostic_report.json").write_text(
            json.dumps(full_json, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        html_doc = render_compliance_report_html(diag["native_run"]["compliance_demo"])
        (out_dir / "compliance_report.html").write_text(html_doc, encoding="utf-8")
        print(f"已输出报告文件至：{out_dir}")


if __name__ == "__main__":
    main()
