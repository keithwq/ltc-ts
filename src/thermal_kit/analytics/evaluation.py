"""Offline diagnostics, stratified algorithm evaluation, and stress-test suite for MI1602 LTC analytics.

Provides three core workflows without requiring GPU or heavy ML dependencies:
  1. Unlabeled one-click dataset diagnostics (`diagnose_bin_directory` / `diagnose_thermal_frames`):
     hardware health, robust temporal noise-floor estimation (detects unfiltered 1.5C snow vs
     MI48 hardware filtering), 4G stream-gap analysis, tracking/posture stability metrics,
     multi-FPS (native vs 5 FPS vs 2 FPS) consistency stress testing, deterministic LTC '三假'
     evaluation, and plain-language Chinese Markdown reporting.
  2. Ground-truth stratified evaluation (`evaluate_against_annotations`):
     detection/tracking (recall, precision, empty-room FP, ID switches, fragmentation),
     4-class posture confusion matrix + Macro-F1 + excess switch rate, fall event recall /
     FP-per-hour / confirmation delay, and LTC pillar comparison.
  3. Built-in counterfactual & rural-4G stress benchmark (`run_algorithm_stress_suite`):
     verifies all 5 LTC scenarios + missing-detection coasting, 4G frame-skip jumps,
     1.5C high-noise resilience, bend-down negatives, and bed-chain anti-false-positive guards.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..protocol import (
    KELVIN_OFFSET,
    SPI_FRAME_BYTES,
    ThermalFrame,
    analyze_frame_sequence,
    parse_spi_frame,
)
from ..recorder import sort_bin_files
from .compliance import evaluate_deterministic_compliance
from .config import AnalyticsConfig, BedROI
from .pipeline import ThermalAnalyticsPipeline
from .simulator import (
    DEFAULT_SCENARIO_BED,
    SCENARIO_META,
    SimPerson,
    encode_spi_frame,
    generate_scenario_frames,
    render_synthetic_temp_frame,
)
from .tracker import bbox_iou, linear_sum_assignment_pure

POSTURE_CLASSES: tuple[str, ...] = ("STANDING", "SITTING", "LYING_IN_BED", "LYING_FLOOR")


def estimate_temporal_noise(frames: Sequence[ThermalFrame], max_pairs: int = 40) -> dict[str, Any]:
    """Estimate static-background sensor thermal white noise (std in °C and mK).

    Uses the median absolute difference (MAD) between consecutive frames:
        T[t+1] - T[t] ~ N(0, 2 * sigma^2) on static background pixels
        sigma_hat = median(|T[t+1] - T[t]|) / (0.67448975 * sqrt(2))

    This estimator is robust against moving humans (minority of pixels) and slow ambient drift.
    """
    n = len(frames)
    if n < 2:
        return {
            "pairs_used": 0,
            "noise_std_c": None,
            "noise_mk": None,
            "grade": "INSUFFICIENT_FRAMES",
            "note": "帧数少于 2 帧，无法估计时域热噪声",
        }

    # Pick evenly spaced adjacent pairs (i, i+1) so each pair is consecutive in time
    max_start = n - 2
    pair_count = min(max_pairs, n - 1)
    if pair_count == n - 1:
        starts = list(range(n - 1))
    else:
        starts = sorted({int(round(k * max_start / max(1, pair_count - 1))) for k in range(pair_count)})

    sigmas: list[float] = []
    scale_factor = 0.67448975 * math.sqrt(2.0)  # ~0.95387255
    for idx in starts:
        t0 = frames[idx].pixels_dk.astype(np.float32) * 0.1
        t1 = frames[idx + 1].pixels_dk.astype(np.float32) * 0.1
        abs_diff = np.abs(t1 - t0)
        mad = float(np.median(abs_diff))
        sigmas.append(mad / scale_factor)

    noise_std_c = float(np.median(sigmas))
    noise_mk = noise_std_c * 1000.0

    if noise_std_c <= 0.35:
        grade = "GOOD"
        note = f"时域噪声 {noise_std_c:.2f}°C ({noise_mk:.0f} mK)，热像底噪清晰（硬件/软件滤波处于健康区间）"
    elif noise_std_c <= 0.85:
        grade = "MODERATE"
        note = f"时域噪声 {noise_std_c:.2f}°C ({noise_mk:.0f} mK)，存在中度雪花噪点，建议检查 MI48 固件滤波配置"
    else:
        grade = "HIGH_NOISE_UNFILTERED"
        note = (
            f"时域噪声高达 {noise_std_c:.2f}°C ({noise_mk:.0f} mK)，疑似 MI48 硬件降噪（STARK/MMS）未开启，"
            "会显著增加检测抖动并拉高 4G 上传码率"
        )

    return {
        "pairs_used": len(sigmas),
        "noise_std_c": round(noise_std_c, 3),
        "noise_mk": round(noise_mk, 1),
        "grade": grade,
        "note": note,
    }


def _subsample_frames_to_fps(frames: Sequence[ThermalFrame], target_fps: float) -> list[ThermalFrame]:
    """Subsample frames chronologically to approximate a target FPS using sensor timestamps."""
    if not frames or target_fps <= 0:
        return list(frames)
    min_interval_ms = 1000.0 / float(target_fps)
    selected: list[ThermalFrame] = [frames[0]]
    last_ts = frames[0].header.timestamp_ms
    for fr in frames[1:]:
        ts = fr.header.timestamp_ms
        diff = ts - last_ts
        # Always keep frame after reboot/wrap or once target interval elapsed
        if diff < 0 or diff >= min_interval_ms * 0.92:
            selected.append(fr)
            last_ts = ts
    return selected


def _run_pipeline_trace(
    frames: Sequence[ThermalFrame],
    config: AnalyticsConfig,
    *,
    audit_mode: str = "auto",
    profile_id: str = "demo_quick",
    scope_id: str = "diagnostic",
    scope_name: str = "diagnostic",
    collect_frame_trace: bool = False,
) -> dict[str, Any]:
    """Run ThermalAnalyticsPipeline + deterministic compliance and collect rich stability telemetry."""
    pipe = ThermalAnalyticsPipeline(config)
    if audit_mode == "service_order":
        pipe.ltc.start_service_session(emit_fn=pipe._emit_event)
    elif audit_mode == "assessment_order":
        pipe.ltc.start_assessment_session(emit_fn=pipe._emit_event)

    proc_ms_list: list[float] = []
    person_counts: list[int] = []
    track_spans: dict[int, list[float]] = {}  # tid -> [first_t, last_t]
    prev_raw_posture: dict[int, str] = {}
    prev_stab_posture: dict[int, str] = {}
    raw_posture_switches = 0
    stab_posture_switches = 0
    coasting_track_frames = 0
    total_track_frames = 0
    rejected_contour_frames = 0
    frame_traces: list[dict[str, Any]] = []

    t_wall0 = time.perf_counter()
    for idx, fr in enumerate(frames):
        out = pipe.process_frame(fr, frame_index=idx, extract_matte=False)
        proc_ms_list.append(float(out.get("proc_ms", 0.0)))
        person_counts.append(int(out.get("person_count", 0)))
        if pipe.detector.last_rejected_contour_count > 0:
            rejected_contour_frames += 1

        t_now = float(out.get("elapsed_s", 0.0))
        tracks_out = out.get("tracks") or []
        for tr in tracks_out:
            tid = int(tr["id"])
            total_track_frames += 1
            if tr.get("occluded"):
                coasting_track_frames += 1
            if tid not in track_spans:
                track_spans[tid] = [t_now, t_now]
            else:
                track_spans[tid][1] = t_now

            rp = str(tr.get("raw_posture") or tr.get("posture") or "UNKNOWN")
            sp = str(tr.get("posture") or "UNKNOWN")
            if tid in prev_raw_posture and rp != prev_raw_posture[tid]:
                raw_posture_switches += 1
            if tid in prev_stab_posture and sp != prev_stab_posture[tid]:
                stab_posture_switches += 1
            prev_raw_posture[tid] = rp
            prev_stab_posture[tid] = sp

        if collect_frame_trace:
            frame_traces.append(
                {
                    "frame_index": idx,
                    "t_s": round(t_now, 3),
                    "dt_s": float(out.get("dt_s", 0.0)),
                    "person_count": int(out.get("person_count", 0)),
                    "bed_state": out["bed"]["state"],
                    "fall_state": out["fall"]["state"],
                    "tracks": [
                        {
                            "id": int(t["id"]),
                            "bbox": list(t["bbox"]),
                            "cx": float(t["cx"]),
                            "cy": float(t["cy"]),
                            "posture": str(t["posture"]),
                            "raw_posture": str(t.get("raw_posture", t["posture"])),
                            "role": str(t["role"]),
                            "occluded": bool(t["occluded"]),
                            "bed_overlap": float(t["bed_overlap"]),
                            "fall_state": str(t["fall_state"]),
                        }
                        for t in tracks_out
                    ],
                }
            )

    if audit_mode == "service_order":
        pipe.ltc.stop_service_session(emit_fn=pipe._emit_event)
    elif audit_mode == "assessment_order":
        pipe.ltc.stop_assessment_session(emit_fn=pipe._emit_event)
    else:
        pipe.ltc.finalize_offline_audit(emit_fn=pipe._emit_event)
    wall_s = time.perf_counter() - t_wall0

    bed_sum = pipe.bed.summary()
    ltc_sum = pipe.ltc.summary(bed_sum)
    fall_sum = {
        "state": "FALL_CONFIRMED" if pipe.fall.confirmed_falls_total > 0 else "NORMAL",
        "confirmed_falls_total": pipe.fall.confirmed_falls_total,
    }
    events = [e.to_dict() for e in pipe._events]
    integrity = pipe.integrity_summary()

    compliance_demo = evaluate_deterministic_compliance(
        scope_id=scope_id,
        scope_name=scope_name,
        config=config,
        integrity=integrity,
        bed_summary=bed_sum,
        fall_summary=fall_sum,
        ltc_summary=ltc_sum,
        events=events,
        profile_id=profile_id,
        audit_mode=audit_mode,
    )
    compliance_prod = evaluate_deterministic_compliance(
        scope_id=scope_id,
        scope_name=scope_name,
        config=config,
        integrity=integrity,
        bed_summary=bed_sum,
        fall_summary=fall_sum,
        ltc_summary=ltc_sum,
        events=events,
        profile_id="production_ltc",
        audit_mode=audit_mode,
    )

    n = max(1, len(person_counts))
    short_tracks = sum(1 for t0, t1 in track_spans.values() if (t1 - t0) < 1.5)
    avg_ms = float(np.mean(proc_ms_list)) if proc_ms_list else 0.0
    p95_ms = float(np.percentile(proc_ms_list, 95)) if proc_ms_list else 0.0

    # Estimated single-CPU-core camera concurrency headroom (assuming 70% target CPU utilization)
    cap_5fps = int(700.0 / max(0.5, avg_ms * 5.0)) if avg_ms > 0 else 0
    cap_2fps = int(700.0 / max(0.5, avg_ms * 2.0)) if avg_ms > 0 else 0

    return {
        "frame_count": len(frames),
        "wall_compute_s": round(wall_s, 3),
        "avg_proc_ms": round(avg_ms, 2),
        "p95_proc_ms": round(p95_ms, 2),
        "estimated_streams_per_cpu_core_5fps": cap_5fps,
        "estimated_streams_per_cpu_core_2fps": cap_2fps,
        "integrity": integrity,
        "presence": {
            "empty_pct": round(100.0 * sum(1 for c in person_counts if c == 0) / n, 1),
            "single_pct": round(100.0 * sum(1 for c in person_counts if c == 1) / n, 1),
            "multi_pct": round(100.0 * sum(1 for c in person_counts if c >= 2) / n, 1),
            "max_persons": max(person_counts) if person_counts else 0,
            "avg_persons": round(sum(person_counts) / n, 2),
        },
        "stability": {
            "total_confirmed_tracks": len(track_spans),
            "short_fragment_tracks_lt_1_5s": short_tracks,
            "coasting_track_frame_pct": round(100.0 * coasting_track_frames / max(1, total_track_frames), 1),
            "raw_posture_switches": raw_posture_switches,
            "stabilized_posture_switches": stab_posture_switches,
            "rejected_non_human_frames": rejected_contour_frames,
        },
        "bed": bed_sum,
        "fall": fall_sum,
        "ltc": ltc_sum,
        "events": events,
        "compliance_demo": compliance_demo,
        "compliance_prod": compliance_prod,
        "frame_traces": frame_traces if collect_frame_trace else [],
    }


def _build_diagnostic_findings(
    *,
    hw_report: dict[str, Any],
    noise_report: dict[str, Any],
    native_run: dict[str, Any],
    fps_stress: list[dict[str, Any]],
    bed_calibrated: bool,
) -> list[dict[str, str]]:
    """Synthesize plain-language Chinese engineering & business findings."""
    findings: list[dict[str, str]] = []
    integ = native_run["integrity"]
    stab = native_run["stability"]

    # 1. CRC & hardware health
    crc_pct = float(integ.get("crc_pass_rate_pct", 0.0))
    if crc_pct < 99.5:
        findings.append({
            "severity": "critical",
            "area": "硬件数据完整性",
            "summary": f"CRC-16 校验通过率仅 {crc_pct:.2f}%（低于 99.5% 红线）",
            "action": "先排查设备 SPI 通信线序、电源纹波或云端存储截断问题，不建议用错包数据做算法评估。",
        })
    else:
        findings.append({
            "severity": "ok",
            "area": "硬件数据完整性",
            "summary": f"CRC-16 校验 {crc_pct:.2f}%，供电 VDD 与结温状态已核验",
            "action": "原始帧链路可靠，可直接用于算法研发与合规存证。",
        })

    # 2. Noise floor (detects unfiltered MI48 raw snow)
    ng = noise_report.get("grade")
    if ng == "HIGH_NOISE_UNFILTERED":
        findings.append({
            "severity": "warn",
            "area": "热像底噪质量",
            "summary": noise_report["note"],
            "action": "优先在设备固件侧打开 MI48 硬件滤波（FILTER_2 STARK + MMS），可同步降低误检与 4G 流量。",
        })
    elif ng == "MODERATE":
        findings.append({
            "severity": "info",
            "area": "热像底噪质量",
            "summary": noise_report["note"],
            "action": "噪点中等，可用但建议后续确认硬件滤波参数。",
        })
    elif ng == "GOOD":
        findings.append({
            "severity": "ok",
            "area": "热像底噪质量",
            "summary": noise_report["note"],
            "action": "画质清晰，适合直接用于检测/姿态算法与轻量化标注。",
        })

    # 3. Rural 4G stream gaps & drops
    max_gap = float(integ.get("max_gap_s", 0.0))
    gap_gt2 = int(integ.get("gap_count_gt_2s", 0))
    if max_gap >= 2.0:
        findings.append({
            "severity": "warn",
            "area": "弱网断流与帧率",
            "summary": f"检测到 {gap_gt2} 次超过 2 秒的帧流中断，最大断流 {max_gap:.1f}s（有效帧率 {integ.get('effective_fps', 0)} FPS）",
            "action": "建议将设备上传改为 2~5 FPS + 灰度压缩或边缘缓存续传，避免长断流导致合规门禁判为证据不足。",
        })

    # 4. Anti-occlusion / tamper
    if integ.get("occluded_pct", 0.0) > 8.0 or integ.get("saturated_pct", 0.0) > 5.0:
        findings.append({
            "severity": "critical",
            "area": "防遮挡/防作弊",
            "summary": f"出现高比例低梯度遮挡（{integ.get('occluded_pct')}%）或高温饱和（{integ.get('saturated_pct')}%）",
            "action": "确认是否存在人为遮挡镜头或安装位置过于贴近热源/顶灯。",
        })

    # 5. Bed ROI calibration
    if not bed_calibrated:
        findings.append({
            "severity": "warn",
            "area": "床区标定",
            "summary": "本次诊断未设置床区坐标（Bed ROI），在离床与反假失能床链条款无法生效",
            "action": "在调试台或命令行通过 --bed-roi x0,y0,x1,y1 标定床区后重跑，即可激活全量三假规则。",
        })

    # 6. Tracking fragmentation & posture stability
    total_tr = int(stab.get("total_confirmed_tracks", 0))
    short_tr = int(stab.get("short_fragment_tracks_lt_1_5s", 0))
    if total_tr >= 4 and short_tr / max(1, total_tr) >= 0.4:
        findings.append({
            "severity": "warn",
            "area": "跟踪与拆框稳定性",
            "summary": f"共产生 {total_tr} 条轨迹，其中 {short_tr} 条存续不足 1.5 秒（存在碎片断轨/误检闪烁风险）",
            "action": "该场景是升级轻量深度学习检测+拆框模型的重点样本，建议优先纳入首批标注集。",
        })

    raw_sw = int(stab.get("raw_posture_switches", 0))
    stab_sw = int(stab.get("stabilized_posture_switches", 0))
    if raw_sw > stab_sw and raw_sw > 0:
        findings.append({
            "severity": "info",
            "area": "姿态防抖收益",
            "summary": f"单帧原始姿态切换 {raw_sw} 次，经时序防抖后降至 {stab_sw} 次（减少 {raw_sw - stab_sw} 次抖动）",
            "action": "姿态防抖有效抑制了边界闪烁，同时保持跌倒检测独立即时响应。",
        })

    # 7. Multi-FPS consistency
    inconsistent = [item for item in fps_stress if not item.get("verdict_matches_native", True)]
    if inconsistent:
        fps_list = ", ".join(f"{item['target_fps']:.1f} FPS" for item in inconsistent)
        findings.append({
            "severity": "warn",
            "area": "降帧抗弱网压测",
            "summary": f"降帧至 {fps_list} 后三假结论与原始帧率出现偏差",
            "action": "说明当前场景对帧率敏感（通常是短时离床或快进快出边缘案例），需检查对应片段阈值或加强低帧率跟踪。",
        })
    elif fps_stress:
        fps_list = ", ".join(f"{x['target_fps']:.0f} FPS" for x in fps_stress)
        findings.append({
            "severity": "ok",
            "area": "降帧抗弱网压测",
            "summary": f"降帧至 {fps_list} 后三假合规结论与原始帧率 100% 一致",
            "action": "验证了三假业务可安全降帧至 2~5 FPS 运行，大幅降低 4G 流量与云端/端侧算力成本。",
        })

    return findings


def diagnose_thermal_frames(
    frames: Sequence[ThermalFrame],
    config: AnalyticsConfig,
    *,
    scope_id: str = "dataset",
    scope_name: str = "Thermal Dataset",
    audit_mode: str = "auto",
    profile_id: str = "demo_quick",
    stress_fps_targets: Sequence[float] = (5.0, 2.0),
) -> dict[str, Any]:
    """Run full unlabeled diagnostics on a sequence of MI1602 ThermalFrames."""
    hw_report = analyze_frame_sequence(frames)
    noise_report = estimate_temporal_noise(frames)
    native_run = _run_pipeline_trace(
        frames,
        config,
        audit_mode=audit_mode,
        profile_id=profile_id,
        scope_id=scope_id,
        scope_name=scope_name,
        collect_frame_trace=False,
    )

    native_fps = float(native_run["integrity"].get("effective_fps", 0.0))
    native_verdict = native_run["compliance_demo"]["overall_verdict"]
    native_pillars = {
        k: v["verdict"] for k, v in native_run["compliance_demo"]["pillars"].items()
    }

    fps_stress: list[dict[str, Any]] = []
    for target in stress_fps_targets:
        if target <= 0 or (native_fps > 0 and target >= native_fps * 0.92):
            continue
        sub_frames = _subsample_frames_to_fps(frames, target)
        if len(sub_frames) < 3:
            continue
        sub_run = _run_pipeline_trace(
            sub_frames,
            config,
            audit_mode=audit_mode,
            profile_id=profile_id,
            scope_id=f"{scope_id}@{target:.0f}fps",
            scope_name=f"{scope_name} ({target:.0f} FPS)",
            collect_frame_trace=False,
        )
        sub_verdict = sub_run["compliance_demo"]["overall_verdict"]
        sub_pillars = {
            k: v["verdict"] for k, v in sub_run["compliance_demo"]["pillars"].items()
        }
        fps_stress.append({
            "target_fps": float(target),
            "subsampled_frames": len(sub_frames),
            "effective_fps": sub_run["integrity"]["effective_fps"],
            "avg_proc_ms": sub_run["avg_proc_ms"],
            "overall_verdict": sub_verdict,
            "pillar_verdicts": sub_pillars,
            "confirmed_falls_total": sub_run["fall"]["confirmed_falls_total"],
            "bed_occupancy_pct": sub_run["bed"]["bed_occupancy_pct"],
            "multi_person_s": sub_run["ltc"]["total_multi_person_s"],
            "verdict_matches_native": (sub_verdict == native_verdict and sub_pillars == native_pillars),
        })

    findings = _build_diagnostic_findings(
        hw_report=hw_report,
        noise_report=noise_report,
        native_run=native_run,
        fps_stress=fps_stress,
        bed_calibrated=(config.bed_roi is not None),
    )

    return {
        "scope_id": scope_id,
        "scope_name": scope_name,
        "audit_mode": audit_mode,
        "profile_id": profile_id,
        "config": config.to_dict(),
        "hardware": hw_report,
        "noise": noise_report,
        "native_run": native_run,
        "fps_stress": fps_stress,
        "findings": findings,
    }


def diagnose_bin_directory(
    target_dir: Path,
    config: AnalyticsConfig | None = None,
    *,
    audit_mode: str = "auto",
    profile_id: str = "demo_quick",
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Load all 38,720B .bin files under a folder and run full unlabeled diagnostics."""
    target = Path(target_dir)
    all_bins = [p for p in target.rglob("*.bin") if p.is_file()]
    valid_bins = sort_bin_files(p for p in all_bins if p.stat().st_size == SPI_FRAME_BYTES)
    invalid_size_count = len(all_bins) - len(valid_bins)
    if not valid_bins:
        raise FileNotFoundError(f"No valid {SPI_FRAME_BYTES}-byte .bin frames found under {target}")

    if max_frames is not None and max_frames > 0:
        valid_bins = valid_bins[:max_frames]

    frames = [
        parse_spi_frame(p.read_bytes(), verify_crc=True, received_at=p.stat().st_mtime, source_name=p.name)
        for p in valid_bins
    ]
    cfg = config or AnalyticsConfig()
    report = diagnose_thermal_frames(
        frames,
        cfg,
        scope_id=str(target.name),
        scope_name=str(target.name),
        audit_mode=audit_mode,
        profile_id=profile_id,
    )
    report["source_dir"] = str(target)
    report["invalid_size_bin_files"] = invalid_size_count
    if invalid_size_count > 0:
        report["findings"].insert(
            0,
            {
                "severity": "warn",
                "area": "文件完整性",
                "summary": f"目录中存在 {invalid_size_count} 个非 38,720 字节的残缺/异常 .bin 文件（已自动跳过）",
                "action": "检查设备上传或下载过程是否发生断包截断。",
            },
        )
    return report


def render_diagnostic_markdown(diag: dict[str, Any]) -> str:
    """Render an executive-friendly Chinese Markdown diagnostic report from `diagnose_thermal_frames`."""
    nr = diag["native_run"]
    integ = nr["integrity"]
    hw = diag["hardware"]
    noise = diag["noise"]
    pres = nr["presence"]
    stab = nr["stability"]
    comp = nr["compliance_demo"]
    comp_prod = nr["compliance_prod"]

    sev_icon = {"critical": "🔴", "warn": "🟡", "ok": "🟢", "info": "🔵"}
    lines: list[str] = [
        f"# MI1602 热成像与长护险“三假”一键体检报告：{diag['scope_name']}",
        "",
        "## 一、核心体检结论（大白话摘要）",
        "",
    ]
    for f in diag.get("findings", []):
        icon = sev_icon.get(f["severity"], "•")
        lines.append(f"- {icon} **[{f['area']}]** {f['summary']}  \n  *建议*：{f['action']}")

    lines.extend([
        "",
        "## 二、硬件与信号质量体检",
        "",
        "| 指标 | 实测值 | 说明 |",
        "| :--- | :--- | :--- |",
        f"| 有效帧数 / 时长 | `{integ['total_frames']}` 帧 / `{integ['elapsed_s']} s` | 有效帧率 `{integ['effective_fps']} FPS` |",
        f"| CRC-16 完整性 | `{integ['crc_pass_rate_pct']}%`（已验 `{integ['crc_verified_frames']}` 帧） | 门禁红线 ≥ 99.5%（正式）/ 99.0%（快速） |",
        f"| 传感器热底噪 | `{noise['noise_std_c']} °C` (`{noise['noise_mk']} mK`) | 等级：`{noise['grade']}` |",
        f"| 供电 VDD / 芯片结温 | VDD `{hw.get('vdd', {}).get('min_v', '--')}~{hw.get('vdd', {}).get('max_v', '--')} V` · Tdie 漂移 `{hw.get('die_temp_c', {}).get('drift_c', '--')} °C` | 异常帧：VDD `{integ['vdd_anomaly_frames']}` / Tdie `{integ['tdie_anomaly_frames']}` |",
        f"| 弱网断流统计 | 最大断流 `{integ['max_gap_s']} s` · >2s 断流 `{integ['gap_count_gt_2s']}` 次 · 重启 `{integ['reboots_detected']}` 次 | 反映真实 4G/网络卡顿情况 |",
        f"| 遮挡与热饱和 | 低梯度遮挡 `{integ['occluded_pct']}%` · 高温饱和 `{integ['saturated_pct']}%` | 防人为遮挡作弊监测 |",
        f"| 算力性能（纯 CPU） | 平均 `{nr['avg_proc_ms']} ms/帧`（P95 `{nr['p95_proc_ms']} ms`） | 单 CPU 核估算并发：5 FPS 约 `{nr['estimated_streams_per_cpu_core_5fps']}` 路 / 2 FPS 约 `{nr['estimated_streams_per_cpu_core_2fps']}` 路 |",
        "",
        "## 三、算法感知稳定性与“三假”裁定结果",
        "",
        f"- **在场分布**：空房 `{pres['empty_pct']}%` · 单人 `{pres['single_pct']}%` · 多人 `{pres['multi_pct']}%`（峰值 `{pres['max_persons']}` 人）",
        f"- **轨迹与姿态**：确认轨迹 `{stab['total_confirmed_tracks']}` 条（短于 1.5s 碎片轨 `{stab['short_fragment_tracks_lt_1_5s']}` 条）、遮挡滑行帧占比 `{stab['coasting_track_frame_pct']}%`、姿态切换 `{stab['raw_posture_switches']} → {stab['stabilized_posture_switches']}` 次、拦截非人体热源 `{stab['rejected_non_human_frames']}` 帧",
        f"- **在离床与跌倒**：当前床态 `{nr['bed']['state']}` · 在床率 `{nr['bed']['bed_occupancy_pct']}%` · 自主离床 `{nr['bed']['autonomous_bed_exit_count']}` 次 · 确认跌倒 `{nr['fall']['confirmed_falls_total']}` 次",
    ])
    auto_bed = diag.get("auto_bed")
    if isinstance(auto_bed, dict):
        roi_d = auto_bed.get("bed_roi") or {}
        poly_txt = roi_d.get("polygon") or [
            [roi_d.get("x0"), roi_d.get("y0")],
            [roi_d.get("x1"), roi_d.get("y1")],
        ]
        warn_txt = f"（提示：{'；'.join(auto_bed.get('warnings') or [])}）" if auto_bed.get("warnings") else ""
        lines.append(
            f"- **自动识别床区**：占比 `{auto_bed.get('bed_area_pct', '--')}%` · 倾角 `{auto_bed.get('angle_deg', '--')}°` · "
            f"置信度 `{auto_bed.get('confidence', '--')}` · 顶点 `{poly_txt}`{warn_txt}"
        )
    lines.extend([
        f"- **快速标准 (`{comp['profile']['profile_id']}`) 综合结论**：**{comp['overall_verdict_label']}**（`{comp['overall_verdict']}`）",
        f"  - 反假失能：`{comp['pillars']['fake_disability']['verdict']}`（{comp['pillars']['fake_disability']['verdict_label']}）",
        f"  - 反假评估：`{comp['pillars']['fake_assessment']['verdict']}`（{comp['pillars']['fake_assessment']['verdict_label']}）",
        f"  - 反假服务：`{comp['pillars']['fake_service']['verdict']}`（{comp['pillars']['fake_service']['verdict_label']}）",
        f"- **医保正式标准 (`production_ltc`) 综合结论**：**{comp_prod['overall_verdict_label']}**（`{comp_prod['overall_verdict']}`）",
    ])

    fps_stress = diag.get("fps_stress") or []
    if fps_stress:
        lines.extend([
            "",
            "## 四、弱网降帧一致性压测（模拟农村 4G / 省流部署）",
            "",
            "| 模拟帧率 | 抽帧数 | 均耗时 (ms) | 综合结论 | 跌倒数 | 在床率 | 与原帧率一致 |",
            "| :---: | :---: | :---: | :--- | :---: | :---: | :---: |",
        ])
        for row in fps_stress:
            ok_txt = "✅ 一致" if row["verdict_matches_native"] else "⚠️ 有偏差"
            lines.append(
                f"| `{row['target_fps']:.0f} FPS` (实测 `{row['effective_fps']}`) | `{row['subsampled_frames']}` | `{row['avg_proc_ms']}` "
                f"| `{row['overall_verdict']}` | `{row['confirmed_falls_total']}` | `{row['bed_occupancy_pct']}%` | {ok_txt} |"
            )

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Stratified Ground-Truth Evaluator (D06 验收标准)
# ---------------------------------------------------------------------------
def evaluate_against_annotations(
    frames: Sequence[ThermalFrame],
    annotations: dict[str, Any],
    config: AnalyticsConfig,
    *,
    audit_mode: str = "auto",
    profile_id: str = "demo_quick",
    iou_thresh: float = 0.25,
    center_dist_thresh: float = 28.0,
    fall_time_tol_s: float = 5.0,
) -> dict[str, Any]:
    """Evaluate pipeline outputs against ground-truth per-frame & event annotations (D06 protocol).

    Expected `annotations` schema:
      {
        "frames": [
          {"frame_index": 0, "persons": [{"gt_id": 1, "bbox": [x0,y0,x1,y1], "posture": "STANDING"}]}
        ],
        "events": [
          {"type": "FALL", "gt_id": 1, "start_s": 10.0, "ground_impact_s": 11.2, "end_s": 22.0}
        ],
        "expected_ltc": {
          "fake_disability": "DETERMINISTIC_FAIL",
          "fake_assessment": "DETERMINISTIC_PASS",
          "fake_service": "DETERMINISTIC_PASS"
        }
      }
    """
    run = _run_pipeline_trace(
        frames,
        config,
        audit_mode=audit_mode,
        profile_id=profile_id,
        collect_frame_trace=True,
    )
    traces = {tr["frame_index"]: tr for tr in run["frame_traces"]}
    gt_frames = annotations.get("frames") or []

    # 1. Detection, Tracking & 4-Posture Evaluation
    gt_total = 0
    pred_total = 0
    matched_total = 0
    empty_gt_frames = 0
    empty_fp_frames = 0
    last_pred_id_for_gt: dict[Any, int] = {}
    last_matched_frame_for_gt: dict[Any, int] = {}
    id_switches = 0
    fragmentations = 0

    confusion: dict[str, dict[str, int]] = {
        g: {p: 0 for p in POSTURE_CLASSES} for g in POSTURE_CLASSES
    }
    gt_class_totals: Counter[str] = Counter()
    stable_gt_frames_by_id: Counter[Any] = Counter()
    excess_posture_switches = 0
    prev_gt_and_pred_posture: dict[Any, tuple[str, str]] = {}

    for item in sorted(gt_frames, key=lambda x: int(x.get("frame_index", 0))):
        fidx = int(item["frame_index"])
        trace = traces.get(fidx)
        if trace is None:
            continue
        gt_persons = [p for p in (item.get("persons") or []) if not p.get("ambiguous", False)]
        pred_tracks = trace["tracks"]

        if not gt_persons:
            empty_gt_frames += 1
            if pred_tracks:
                empty_fp_frames += 1
            pred_total += len(pred_tracks)
            continue

        gt_total += len(gt_persons)
        pred_total += len(pred_tracks)
        for gp in gt_persons:
            lbl = str(gp.get("posture", "UNKNOWN"))
            if lbl in POSTURE_CLASSES:
                gt_class_totals[lbl] += 1

        if not pred_tracks:
            continue

        # Build Hungarian matching cost matrix (GT x Pred)
        cost = np.full((len(gt_persons), len(pred_tracks)), 1e6, dtype=np.float64)
        for i, gp in enumerate(gt_persons):
            gb = tuple(int(v) for v in gp["bbox"])
            gcx = 0.5 * (gb[0] + gb[2])
            gcy = 0.5 * (gb[1] + gb[3])
            for j, pt in enumerate(pred_tracks):
                pb = tuple(int(v) for v in pt["bbox"])
                iou = bbox_iou(gb, pb)
                dist = math.hypot(pt["cx"] - gcx, pt["cy"] - gcy)
                if iou >= iou_thresh or dist <= center_dist_thresh:
                    cost[i, j] = (1.0 - iou) + 0.5 * (dist / max(1.0, center_dist_thresh))

        rows, cols = linear_sum_assignment_pure(cost)
        for r, c in zip(rows, cols):
            if cost[r, c] >= 1e5:
                continue
            matched_total += 1
            gp = gt_persons[r]
            pt = pred_tracks[c]
            gt_id = gp.get("gt_id", r)
            pred_id = int(pt["id"])

            if gt_id in last_pred_id_for_gt:
                if last_pred_id_for_gt[gt_id] != pred_id:
                    id_switches += 1
                if fidx - last_matched_frame_for_gt[gt_id] > 1:
                    fragmentations += 1
            last_pred_id_for_gt[gt_id] = pred_id
            last_matched_frame_for_gt[gt_id] = fidx

            gt_p = str(gp.get("posture", "UNKNOWN"))
            pr_p = str(pt.get("posture", "UNKNOWN"))
            if gt_p in POSTURE_CLASSES and pr_p in POSTURE_CLASSES:
                confusion[gt_p][pr_p] += 1
                if gt_id in prev_gt_and_pred_posture:
                    old_g, old_p = prev_gt_and_pred_posture[gt_id]
                    if old_g == gt_p:
                        stable_gt_frames_by_id[gt_id] += 1
                        if pr_p != old_p:
                            excess_posture_switches += 1
                prev_gt_and_pred_posture[gt_id] = (gt_p, pr_p)

    det_recall = (matched_total / gt_total) if gt_total > 0 else None
    det_precision = (matched_total / pred_total) if pred_total > 0 else None
    empty_fp_rate = (empty_fp_frames / empty_gt_frames) if empty_gt_frames > 0 else None

    per_class: dict[str, dict[str, Any]] = {}
    f1_vals: list[float] = []
    for cls in POSTURE_CLASSES:
        tp = confusion[cls][cls]
        matched_support = sum(confusion[cls].values())
        pred_support = sum(confusion[g][cls] for g in POSTURE_CLASSES)
        total_support = int(gt_class_totals[cls])
        prec = (tp / pred_support) if pred_support > 0 else None
        rec = (tp / matched_support) if matched_support > 0 else None
        e2e_rec = (tp / total_support) if total_support > 0 else None
        f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else (0.0 if matched_support > 0 else None)
        if f1 is not None and matched_support > 0:
            f1_vals.append(f1)
        per_class[cls] = {
            "gt_total": total_support,
            "matched_support": matched_support,
            "tp": tp,
            "precision": round(prec, 4) if prec is not None else None,
            "recall_matched": round(rec, 4) if rec is not None else None,
            "recall_end_to_end": round(e2e_rec, 4) if e2e_rec is not None else None,
            "f1": round(f1, 4) if f1 is not None else None,
        }

    eff_fps = float(run["integrity"].get("effective_fps", 5.0)) or 5.0
    stable_person_min = sum(stable_gt_frames_by_id.values()) / (eff_fps * 60.0)
    excess_sw_per_min = (excess_posture_switches / stable_person_min) if stable_person_min > 0 else None

    # 2. Fall Event Evaluation (strict one-to-one matching)
    gt_falls = [e for e in (annotations.get("events") or []) if str(e.get("type", "")).upper() == "FALL"]
    pred_falls = [e for e in run["events"] if e.get("event_type") == "FALL_CONFIRMED"]
    matched_gt_falls: set[int] = set()
    matched_pred_falls = 0
    confirm_delays: list[float] = []

    for pf in pred_falls:
        pt = float(pf.get("timestamp_s", 0.0))
        best_idx = None
        best_dist = math.inf
        for gi, gf in enumerate(gt_falls):
            if gi in matched_gt_falls:
                continue
            anchor_s = float(gf.get("ground_impact_s", gf.get("start_s", 0.0)))
            end_s = float(gf.get("end_s", anchor_s + fall_time_tol_s))
            if (anchor_s - 1.0) <= pt <= (end_s + fall_time_tol_s):
                dist = abs(pt - anchor_s)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = gi
        if best_idx is not None:
            matched_gt_falls.add(best_idx)
            matched_pred_falls += 1
            anchor_s = float(gt_falls[best_idx].get("ground_impact_s", gt_falls[best_idx].get("start_s", 0.0)))
            confirm_delays.append(round(pt - anchor_s, 2))

    monitored_hours = float(run["integrity"].get("elapsed_s", 0.0)) / 3600.0
    unmatched_pred_falls = len(pred_falls) - matched_pred_falls
    fall_metrics = {
        "gt_fall_events": len(gt_falls),
        "pred_confirmed_falls": len(pred_falls),
        "matched_falls": matched_pred_falls,
        "confirmed_recall": round(matched_pred_falls / len(gt_falls), 4) if gt_falls else None,
        "confirmed_precision": round(matched_pred_falls / len(pred_falls), 4) if pred_falls else None,
        "fp_count": unmatched_pred_falls,
        "fp_per_hour": round(unmatched_pred_falls / monitored_hours, 2) if monitored_hours > 0 else None,
        "confirm_delays_s": confirm_delays,
        "mean_confirm_delay_s": round(sum(confirm_delays) / len(confirm_delays), 2) if confirm_delays else None,
    }

    # 3. LTC 三假 Verdict Comparison
    expected_ltc = annotations.get("expected_ltc") or {}
    ltc_comparison: dict[str, Any] = {}
    for pillar, exp_verdict in expected_ltc.items():
        actual = run["compliance_demo"]["pillars"].get(pillar, {}).get("verdict")
        ltc_comparison[pillar] = {
            "expected": exp_verdict,
            "actual": actual,
            "matched": actual == exp_verdict,
        }

    return {
        "integrity": run["integrity"],
        "detection_tracking": {
            "gt_person_frames": gt_total,
            "pred_person_frames": pred_total,
            "matched_frames": matched_total,
            "recall": round(det_recall, 4) if det_recall is not None else None,
            "precision": round(det_precision, 4) if det_precision is not None else None,
            "empty_gt_frames": empty_gt_frames,
            "empty_fp_frames": empty_fp_frames,
            "empty_fp_rate": round(empty_fp_rate, 4) if empty_fp_rate is not None else None,
            "id_switches": id_switches,
            "fragmentations": fragmentations,
        },
        "posture": {
            "classes": list(POSTURE_CLASSES),
            "confusion_matrix": confusion,
            "per_class": per_class,
            "macro_f1": round(sum(f1_vals) / len(f1_vals), 4) if f1_vals else None,
            "excess_switches": excess_posture_switches,
            "excess_switches_per_person_min": round(excess_sw_per_min, 2) if excess_sw_per_min is not None else None,
        },
        "fall": fall_metrics,
        "ltc_comparison": ltc_comparison,
    }


# ---------------------------------------------------------------------------
# Built-in Counterfactual & Rural-4G Stress Benchmark Suite
# ---------------------------------------------------------------------------
def run_algorithm_stress_suite(seed: int = 2026) -> dict[str, Any]:
    """Run deterministic regression + counterfactual stress cases covering D04/D05/D07 & rural 4G."""
    cases: list[dict[str, Any]] = []

    def _add_case(case_id: str, title: str, passed: bool, detail: str, metrics: dict[str, Any]) -> None:
        cases.append({
            "case_id": case_id,
            "title": title,
            "passed": bool(passed),
            "detail": detail,
            "metrics": metrics,
        })

    # --- Group A: 5 Standard LTC Scenarios at Native 5 FPS AND 2.5 FPS (stride=2) ---
    expected_map = {
        "sim_ltc_real_service": ("service_order", "DETERMINISTIC_PASS"),
        "sim_ltc_fake_service_ghost": ("service_order", "DETERMINISTIC_FAIL"),
        "sim_ltc_fake_disability": ("auto", "DETERMINISTIC_FAIL"),
        "sim_ltc_fake_assessment_staged": ("auto", "DETERMINISTIC_FAIL"),
        "sim_ltc_fall_emergency": ("auto", "DETERMINISTIC_PASS"),  # Fall exempts fake disability
    }
    for name, (mode, exp_ov) in expected_map.items():
        raws, cfg = generate_scenario_frames(name, seed=seed)
        frames = [parse_spi_frame(r, verify_crc=True) for r in raws]
        r_native = _run_pipeline_trace(frames, cfg, audit_mode=mode, scope_id=name, scope_name=name)
        r_low = _run_pipeline_trace(frames[::2], cfg, audit_mode=mode, scope_id=f"{name}@2.5fps", scope_name=name)
        ov_n = r_native["compliance_demo"]["overall_verdict"]
        ov_l = r_low["compliance_demo"]["overall_verdict"]
        extra_ok = True
        if name == "sim_ltc_fall_emergency":
            extra_ok = (r_native["fall"]["confirmed_falls_total"] == 1 and r_low["fall"]["confirmed_falls_total"] == 1)
        ok = (ov_n == exp_ov) and (ov_l == exp_ov) and extra_ok
        _add_case(
            f"STD_{name}",
            f"标准场景 {name}（5 FPS & 2.5 FPS 双帧率一致）",
            ok,
            f"5 FPS={ov_n}, 2.5 FPS={ov_l}, 预期={exp_ov}",
            {
                "native_verdict": ov_n,
                "low_fps_verdict": ov_l,
                "native_falls": r_native["fall"]["confirmed_falls_total"],
                "low_fps_falls": r_low["fall"]["confirmed_falls_total"],
                "avg_proc_ms": r_native["avg_proc_ms"],
            },
        )

    # --- Counterfactual C1: 4 missing-detection frames during FALL_SUSPECTED must NOT confirm on coasting ---
    raws_fall, cfg_fall = generate_scenario_frames("sim_ltc_fall_emergency", seed=seed)
    pipe_c1 = ThermalAnalyticsPipeline(cfg_fall)
    confirmed_on_coasting = False
    for i, raw in enumerate(raws_fall):
        if 64 <= i <= 67:
            e_raw = encode_spi_frame(
                render_synthetic_temp_frame([], bed_roi=DEFAULT_SCENARIO_BED, rng=np.random.default_rng(500 + i)),
                frame_counter=i + 1,
                timestamp_ms=(i + 1) * 200,
            )
            fr = parse_spi_frame(e_raw, verify_crc=True)
        else:
            fr = parse_spi_frame(raw, verify_crc=True)
        out = pipe_c1.process_frame(fr, frame_index=i, extract_matte=False)
        if 64 <= i <= 67 and out["fall"]["state"] == "FALL_CONFIRMED":
            confirmed_on_coasting = True
    c1_ok = (not confirmed_on_coasting) and (pipe_c1.fall.confirmed_falls_total == 1)
    _add_case(
        "CF1_FALL_COASTING_GUARD",
        "反例 C1：疑似跌倒期间缺检 4 帧禁止在滑行帧误确认，恢复检出后正常确认",
        c1_ok,
        f"滑行帧误确认={confirmed_on_coasting}, 最终确认跌倒数={pipe_c1.fall.confirmed_falls_total}",
        {"confirmed_on_coasting": confirmed_on_coasting, "final_falls": pipe_c1.fall.confirmed_falls_total},
    )

    # --- Counterfactual C2: Single 1.5s 4G stall jump right after entering immobile floor must NOT confirm in 1 jump ---
    pipe_c2 = ThermalAnalyticsPipeline(cfg_fall)
    jumped_confirmed = False
    for i in range(63):
        out = pipe_c2.process_frame(parse_spi_frame(raws_fall[i], verify_crc=True), frame_index=i, extract_matte=False)
        if out["fall"]["state"] == "FALL_SUSPECTED" and i >= 60:
            # Feed ONE frame with 1.5s dt_override_s; capped step (0.5s) must prevent 1-frame jump confirmation
            out_jump = pipe_c2.process_frame(
                parse_spi_frame(raws_fall[65], verify_crc=True),
                frame_index=65,
                dt_override_s=1.5,
                extract_matte=False,
            )
            jumped_confirmed = (out_jump["fall"]["state"] == "FALL_CONFIRMED")
            break
    _add_case(
        "CF2_FALL_LARGE_DT_GUARD",
        "反例 C2：弱网单次 1.5s 跳帧不得一步越过跌倒确认门槛",
        not jumped_confirmed,
        f"单帧 1.5s 跳帧是否立即误确认={jumped_confirmed}",
        {"jumped_confirmed": jumped_confirmed},
    )

    # --- Counterfactual C3: 1.5°C High Raw Noise Floor (unfiltered MI48 stress) ---
    rng_n = np.random.default_rng(seed + 33)
    cfg_n = AnalyticsConfig(mount_mode="side_angled", bed_roi=DEFAULT_SCENARIO_BED)
    pipe_n = ThermalAnalyticsPipeline(cfg_n)
    empty_fp = 0
    for i in range(25):
        img = render_synthetic_temp_frame([], bed_roi=DEFAULT_SCENARIO_BED, include_ceiling_lamp=True, rng=rng_n)
        img = img + rng_n.normal(0.0, 1.45, size=img.shape).astype(np.float32)
        fr = parse_spi_frame(encode_spi_frame(img, frame_counter=i + 1, timestamp_ms=(i + 1) * 200), verify_crc=True)
        out = pipe_n.process_frame(fr, frame_index=i, extract_matte=False)
        if out["person_count"] > 0:
            empty_fp += 1
    _add_case(
        "CF3_HIGH_NOISE_EMPTY_ROOM",
        "反例 C3：1.5°C 裸流高噪雪花 + 吊顶灯空房零误检",
        empty_fp == 0,
        f"25 帧高噪空房误检帧数={empty_fp}",
        {"empty_fp_frames": empty_fp, "total_frames": 25},
    )

    # --- Counterfactual C4: Brief bend-down / quick stand-up negative (no false fall) ---
    rng_b = np.random.default_rng(seed + 44)
    pipe_b = ThermalAnalyticsPipeline(cfg_fall)
    for i in range(60):
        t = i * 0.2
        if t < 3.0:
            p = SimPerson(cx=110.0, cy=70.0, posture="standing")
        elif t < 3.8:
            p = SimPerson(cx=110.0, cy=88.0, posture="falling")
        elif t < 4.6:
            p = SimPerson(cx=110.0, cy=94.0, posture="lying_h")
        else:
            p = SimPerson(cx=110.0, cy=70.0, posture="standing")
        img = render_synthetic_temp_frame([p], bed_roi=DEFAULT_SCENARIO_BED, rng=rng_b)
        fr = parse_spi_frame(encode_spi_frame(img, frame_counter=i + 1, timestamp_ms=(i + 1) * 200), verify_crc=True)
        pipe_b.process_frame(fr, frame_index=i, extract_matte=False)
    _add_case(
        "CF4_BEND_AND_STAND_NEG",
        "反例 C4：短时俯身/下蹲后 0.8s 迅速站起不得误报确认跌倒",
        pipe_b.fall.confirmed_falls_total == 0,
        f"误报确认跌倒次数={pipe_b.fall.confirmed_falls_total}",
        {"false_falls": pipe_b.fall.confirmed_falls_total},
    )

    # --- Counterfactual C5: Already lying on floor from frame 0 (no prior descent -> no false fall) ---
    rng_f = np.random.default_rng(seed + 55)
    pipe_f = ThermalAnalyticsPipeline(cfg_fall)
    for i in range(40):
        img = render_synthetic_temp_frame(
            [SimPerson(cx=114.0, cy=96.0, posture="lying_h")],
            bed_roi=DEFAULT_SCENARIO_BED,
            rng=rng_f,
        )
        fr = parse_spi_frame(encode_spi_frame(img, frame_counter=i + 1, timestamp_ms=(i + 1) * 200), verify_crc=True)
        pipe_f.process_frame(fr, frame_index=i, extract_matte=False)
    _add_case(
        "CF5_STATIC_FLOOR_LYING_NEG",
        "反例 C5：首帧即地面静卧（无先前直立/下坠过程）不得误报跌倒",
        pipe_f.fall.confirmed_falls_total == 0,
        f"误报确认跌倒次数={pipe_f.fall.confirmed_falls_total}",
        {"false_falls": pipe_f.fall.confirmed_falls_total},
    )

    # --- Counterfactual C6: 8s 4G blackout visibility in integrity telemetry ---
    rng_g = np.random.default_rng(seed + 66)
    pipe_g = ThermalAnalyticsPipeline(cfg_fall)
    img_g = render_synthetic_temp_frame([], bed_roi=DEFAULT_SCENARIO_BED, rng=rng_g)
    pipe_g.process_frame(parse_spi_frame(encode_spi_frame(img_g, frame_counter=1, timestamp_ms=1000), verify_crc=True, received_at=10.0), extract_matte=False)
    pipe_g.process_frame(parse_spi_frame(encode_spi_frame(img_g, frame_counter=81, timestamp_ms=9000), verify_crc=True, received_at=10.0), extract_matte=False)
    ig = pipe_g.integrity_summary()
    c6_ok = (ig["max_gap_s"] >= 7.9) and (ig["gap_count_gt_2s"] == 1)
    _add_case(
        "CF6_4G_BLACKOUT_TELEMETRY",
        "反例 C6：8 秒 4G 断流在离线体检与合规门禁中如实暴露",
        c6_ok,
        f"max_gap_s={ig['max_gap_s']}, gap_count_gt_2s={ig['gap_count_gt_2s']}",
        {"max_gap_s": ig["max_gap_s"], "gap_count_gt_2s": ig["gap_count_gt_2s"]},
    )

    passed_n = sum(1 for c in cases if c["passed"])
    return {
        "total_cases": len(cases),
        "passed_cases": passed_n,
        "failed_cases": len(cases) - passed_n,
        "all_passed": passed_n == len(cases),
        "cases": cases,
    }
