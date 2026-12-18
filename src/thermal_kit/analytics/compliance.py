"""Deterministic Long-Term Care Insurance (长护险) '三假' Compliance & Tri-Party Audit Engine.

Designed for deterministic, reproducible, and auditable evaluation by:
  1. 医保部门 (Medical Insurance Bureau) — Fund anti-fraud audit & payment adjudication
  2. 商保公司 / 失能评估公司 (Commercial Insurer & Assessment Agency) — Objective ADL mobility
     corroboration & onsite assessment quality/anti-staging verification
  3. 第三方护理服务公司 (Home-Care Service Provider) — SLA fulfillment proof, anti-rejection
     electronic certificate & caregiver quality control

Core engineering guarantees:
  - 100% deterministic & reproducible: identical frame sequence + rule profile -> identical
    clause verdicts and SHA-256 evidence fingerprint.
  - 5-Gate Data Integrity & Anti-Tamper pre-check (CRC-16, VDD/Tdie health, lens occlusion/
    saturation tamper detection, coverage sufficiency, BedROI calibration readiness).
  - 4-Tier Legal/Audit Certainty Grading:
      * DETERMINISTIC_PASS  (确定性合规)
      * DETERMINISTIC_FAIL  (确定性违规/异常)
      * REVIEW_REQUIRED     (风险存疑·需人工复核)
      * INCONCLUSIVE        (证据不足·暂不判定)
  - Explicit physical-boundary honesty: distinguishes bed-linked continuous solo bed-exit &
    walking (hard evidence) from unlinked solo presence (soft review signal, prevents false
    accusations when a family member cleans an empty room).
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from ..recorder import OfflineDataset
from .config import AnalyticsConfig
from .person_matte import encode_person_only_image
from .pipeline import ThermalAnalyticsPipeline


ENGINE_VERSION = "LTC-DETERMINISTIC-V1.0"


@dataclass(frozen=True)
class ComplianceProfile:
    """Versioned, explicit deterministic rule thresholds for LTC '三假' compliance."""

    profile_id: str
    name: str
    description: str

    # Gate thresholds
    min_crc_pass_rate_pct: float
    max_occluded_pct: float
    max_saturated_pct: float
    min_eval_duration_s: float
    min_effective_fps: float

    # Pillar 1: 反假失能 (Fake Disability)
    fd_hard_bed_linked_walk_s: float       # Continuous from-bed autonomous walk -> DETERMINISTIC_FAIL
    fd_hard_bed_exits: int                 # Autonomous bed exits paired with walk
    fd_soft_unlinked_walk_s: float         # Unlinked solo walk (no observed bed exit) -> REVIEW_REQUIRED
    fd_min_bed_occupancy_pct: float        # Severe bedridden baseline bed occupancy %
    fd_peak_speed_px_s: float

    # Pillar 2: 反假评估 (Fake Assessment)
    fa_min_duration_s: float               # Required onsite multi-person assessment duration
    fa_hard_short_ratio: float             # < ratio of required duration -> DETERMINISTIC_FAIL
    fa_min_exam_ratio: float               # Required bedside physical exam ratio
    fa_hard_no_exam_ratio: float           # < ratio -> DETERMINISTIC_FAIL
    fa_rebound_window_s: float             # Post-departure watch window for staged disability
    fa_rebound_walk_s: float               # Autonomous walk inside window -> DETERMINISTIC_FAIL

    # Pillar 3: 反假服务 (Fake Service)
    fs_min_duration_s: float               # Required onsite multi-person care duration
    fs_hard_short_ratio: float             # < ratio of required duration -> DETERMINISTIC_FAIL
    fs_min_bedside_ratio: float            # Required bedside active care ratio
    fs_hard_idle_ratio: float              # < ratio -> DETERMINISTIC_FAIL
    fs_min_bedside_quarters: int           # Minimum quartiles (out of 4) with bedside care (anti-photo-op)
    fs_min_presence_floor_s: float         # Below this = NO_CAREGIVER hard fail

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


COMPLIANCE_PROFILES: dict[str, ComplianceProfile] = {
    "demo_quick": ComplianceProfile(
        profile_id="demo_quick",
        name="快速核验标准（短样本 / 现场演示）",
        description="适配 15~120 秒实测或仿真片段的确定性规则集，完整执行 5 项防篡改门禁、床链假失能核验、评估反差排查与服务履约分段核验。",
        min_crc_pass_rate_pct=99.0,
        max_occluded_pct=10.0,
        max_saturated_pct=6.0,
        min_eval_duration_s=8.0,
        min_effective_fps=1.0,
        fd_hard_bed_linked_walk_s=5.5,
        fd_hard_bed_exits=1,
        fd_soft_unlinked_walk_s=6.0,
        fd_min_bed_occupancy_pct=55.0,
        fd_peak_speed_px_s=10.5,
        fa_min_duration_s=12.0,
        fa_hard_short_ratio=0.50,
        fa_min_exam_ratio=0.25,
        fa_hard_no_exam_ratio=0.10,
        fa_rebound_window_s=45.0,
        fa_rebound_walk_s=3.5,
        fs_min_duration_s=12.0,
        fs_hard_short_ratio=0.55,
        fs_min_bedside_ratio=0.35,
        fs_hard_idle_ratio=0.15,
        fs_min_bedside_quarters=2,
        fs_min_presence_floor_s=2.0,
    ),
    "production_ltc": ComplianceProfile(
        profile_id="production_ltc",
        name="医保/商保正式监管标准（长护险落地版）",
        description="对齐国家长护险上门护理（30分钟工单）、现场失能评估（10~15分钟）及重度失能日常卧床稽核实务标准的严格确定性规则集。",
        min_crc_pass_rate_pct=99.5,
        max_occluded_pct=8.0,
        max_saturated_pct=5.0,
        min_eval_duration_s=300.0,
        min_effective_fps=1.0,
        fd_hard_bed_linked_walk_s=25.0,
        fd_hard_bed_exits=2,
        fd_soft_unlinked_walk_s=20.0,
        fd_min_bed_occupancy_pct=65.0,
        fd_peak_speed_px_s=12.0,
        fa_min_duration_s=600.0,
        fa_hard_short_ratio=0.35,
        fa_min_exam_ratio=0.25,
        fa_hard_no_exam_ratio=0.10,
        fa_rebound_window_s=300.0,
        fa_rebound_walk_s=15.0,
        fs_min_duration_s=1800.0,
        fs_hard_short_ratio=0.50,
        fs_min_bedside_ratio=0.35,
        fs_hard_idle_ratio=0.15,
        fs_min_bedside_quarters=3,
        fs_min_presence_floor_s=15.0,
    ),
}


VERDICT_LABELS: dict[str, str] = {
    "DETERMINISTIC_PASS": "确定性合规",
    "DETERMINISTIC_FAIL": "确定性违规 / 异常",
    "REVIEW_REQUIRED": "风险存疑 · 需人工复核",
    "INCONCLUSIVE": "证据不足 · 暂不判定",
}


def get_profile(profile_id: str | None) -> ComplianceProfile:
    key = (profile_id or "demo_quick").strip().lower()
    return COMPLIANCE_PROFILES.get(key, COMPLIANCE_PROFILES["demo_quick"])


def list_profiles_public() -> list[dict[str, Any]]:
    return [p.to_dict() for p in COMPLIANCE_PROFILES.values()]


def _clause(
    clause_id: str,
    name: str,
    level: str,  # "HARD" | "SOFT" | "INFO"
    status: str,  # "PASS" | "FAIL" | "WARN" | "SKIPPED"
    threshold: str,
    observed: str,
    explanation: str,
    evidence_frames: list[int] | None = None,
) -> dict[str, Any]:
    return {
        "clause_id": clause_id,
        "name": name,
        "level": level,
        "status": status,
        "threshold": threshold,
        "observed": observed,
        "explanation": explanation,
        "evidence_frames": sorted(set(int(f) for f in (evidence_frames or [])))[:8],
    }


def _collect_event_frames(events: list[dict[str, Any]], categories: tuple[str, ...], types: tuple[str, ...] | None = None) -> list[int]:
    out: list[int] = []
    for ev in events:
        if ev.get("category") in categories:
            if types is None or ev.get("event_type") in types:
                out.append(int(ev.get("frame_index", 0)))
    return out


def _evaluate_data_gates(
    integrity: dict[str, Any],
    bed_calibrated: bool,
    profile: ComplianceProfile,
    audit_mode: str,
) -> tuple[list[dict[str, Any]], bool, bool]:
    """Run 5 objective physics & anti-tamper gates.

    Returns (gates_list, integrity_sufficient, tamper_detected).
    """
    gates: list[dict[str, Any]] = []
    total_f = max(1, int(integrity.get("total_frames", 0)))
    crc_rate = float(integrity.get("crc_pass_rate_pct", 100.0))
    vdd_bad = int(integrity.get("vdd_anomaly_frames", 0))
    tdie_bad = int(integrity.get("tdie_anomaly_frames", 0))
    occ_pct = float(integrity.get("occluded_pct", 0.0))
    sat_pct = float(integrity.get("saturated_pct", 0.0))
    elapsed_s = float(integrity.get("elapsed_s", 0.0))
    eff_fps = float(integrity.get("effective_fps", 0.0))

    # G1: SPI CRC-16 Integrity
    crc_verified_n = int(integrity.get("crc_verified_frames", 0))
    g1_ok = (crc_verified_n > 0) and (crc_rate >= profile.min_crc_pass_rate_pct)
    gates.append(
        _clause(
            "G1_CRC_INTEGRITY",
            "硬件帧 CRC-16 完整性校验",
            "HARD",
            "PASS" if g1_ok else "FAIL",
            f"≥ {profile.min_crc_pass_rate_pct:.1f}%",
            f"{crc_rate:.2f}% ({crc_verified_n} 帧已验)",
            "原始 SPI 帧头 CRC-16/CCITT-FALSE 校验通过，数据链路无篡改与错包"
            if g1_ok
            else (
                "未执行逐帧 CRC-16 校验，禁止作为确定性合规凭证"
                if crc_verified_n == 0
                else "CRC 错包率超限，原始数据可能受损或被篡改，禁止作为合规凭证"
            ),
        )
    )

    # G2: Sensor Power & Die Health
    hw_bad_pct = 100.0 * (vdd_bad + tdie_bad) / total_f
    g2_ok = hw_bad_pct <= 2.0
    gates.append(
        _clause(
            "G2_SENSOR_HEALTH",
            "传感器供电与结温健康校验",
            "HARD",
            "PASS" if g2_ok else "FAIL",
            "异常帧率 ≤ 2.0% (VDD 3.0~3.6V)",
            f"VDD异常 {vdd_bad} 帧 · Tdie异常 {tdie_bad} 帧 ({hw_bad_pct:.1f}%)",
            "MI48xx 供电与芯片结温处于规范工作区间"
            if g2_ok
            else "设备供电或芯片结温异常，建议先核查硬件状态再行评估",
        )
    )

    # G3: Anti-Occlusion / Anti-Tamper
    tamper = (occ_pct > profile.max_occluded_pct) or (sat_pct > profile.max_saturated_pct)
    gates.append(
        _clause(
            "G3_ANTI_OCCLUSION",
            "镜头防遮挡与防热饱和作弊检测",
            "HARD",
            "FAIL" if tamper else "PASS",
            f"遮挡 ≤ {profile.max_occluded_pct:.0f}% 且热饱和 ≤ {profile.max_saturated_pct:.0f}%",
            f"低梯度遮挡 {occ_pct:.1f}% · 高温饱和 {sat_pct:.1f}%",
            "检测到镜头疑似被人为遮盖、贴热源或热饱和（规避监管作弊风险）"
            if tamper
            else "全程视野空间热梯度正常，未发现镜头遮挡或人为遮盖",
        )
    )

    # G4: Coverage & Duration Sufficiency
    g4_ok = (elapsed_s >= profile.min_eval_duration_s) and (eff_fps >= profile.min_effective_fps)
    gates.append(
        _clause(
            "G4_COVERAGE_SUFFICIENCY",
            "有效观测时长与帧率完备性",
            "HARD",
            "PASS" if g4_ok else "FAIL",
            f"时长 ≥ {profile.min_eval_duration_s:.0f}s 且 ≥ {profile.min_effective_fps:.1f} FPS",
            f"时长 {elapsed_s:.1f}s · 有效帧率 {eff_fps:.2f} FPS ({total_f} 帧)",
            "观测窗口时长与帧率满足确定性规则样本量门槛"
            if g4_ok
            else f"当前采集时长({elapsed_s:.1f}s)或帧率不足当前规则集最低门槛({profile.min_eval_duration_s:.0f}s)，暂不出具确定性裁定",
        )
    )

    # G5: Bed ROI Calibration Readiness
    bed_needed = audit_mode in ("auto", "comprehensive", "service_order", "assessment_order")
    gates.append(
        _clause(
            "G5_CALIBRATION_READY",
            "床位监控区（Bed ROI）标定校验",
            "SOFT" if not bed_needed else "SOFT",
            "PASS" if bed_calibrated else "WARN",
            "已标定有效床区像素坐标",
            "已标定床区" if bed_calibrated else "未标定床区（涉及在离床/床边条款将标为暂不可评）",
            "已完成床区标定，支持在离床轨迹与床边护理精准判定"
            if bed_calibrated
            else "未标定床区，仅可执行不依赖床区的多人共现与防遮挡核验",
        )
    )

    integrity_sufficient = g1_ok and g2_ok and g4_ok
    return gates, integrity_sufficient, tamper


def _infer_objective_adl_tier(
    *,
    bed_calibrated: bool,
    bed_pct: float,
    exits: int,
    bed_linked_walk_s: float,
    unlinked_walk_s: float,
    peak_speed: float,
    spatial_cells: int,
    falls_total: int,
    profile: ComplianceProfile,
) -> dict[str, Any]:
    """Map physical thermal mobility telemetry to national LTC ADL mobility reference tiers."""
    if falls_total > 0:
        return {
            "tier_code": "HIGH_RISK_FALL_SEVERE",
            "tier_label": "高危跌倒失能特征（参考重度照护优先）",
            "summary": f"监测期内发生 {falls_total} 次确认跌倒事件，属于高风险失能人群，临床自动豁免假失能指控并建议加强防跌倒照护。",
        }
    if not bed_calibrated:
        return {
            "tier_code": "UNBENCHMARKED_NO_BED_ROI",
            "tier_label": "未标定床区（仅记录室内活动特征）",
            "summary": f"未标定床区无法计算卧床占比；当前记录单人直立活动 {unlinked_walk_s:.1f}s、峰值移速 {peak_speed:.1f} px/s。",
        }
    if bed_linked_walk_s >= profile.fd_hard_bed_linked_walk_s or (exits >= profile.fd_hard_bed_exits and bed_linked_walk_s >= profile.fd_hard_bed_linked_walk_s * 0.7):
        return {
            "tier_code": "INDEPENDENT_AMBULATORY_REF_0_1",
            "tier_label": "自主离床行走特征（参考 0~1 级轻度/正常移动能力）",
            "summary": f"观测到无陪护从床区自主起身并连续直立行走 {bed_linked_walk_s:.1f}s（自主离床 {exits} 次、覆盖 {spatial_cells} 个空间网格），显著高于重度完全卧床特征。",
        }
    if exits >= 1 or bed_linked_walk_s >= profile.fd_hard_bed_linked_walk_s * 0.45 or bed_pct < profile.fd_min_bed_occupancy_pct:
        return {
            "tier_code": "PARTIAL_MOBILITY_REF_2",
            "tier_label": "部分自主转移特征（参考 2 级中度失能移动能力）",
            "summary": f"存在有限自主离床或床边活动（在床率 {bed_pct:.1f}%、床链直立 {bed_linked_walk_s:.1f}s），建议评估员结合日常生活量表综合复核。",
        }
    return {
        "tier_code": "BEDRIDDEN_CONSISTENT_REF_3_5",
        "tier_label": "重度卧床依赖特征（参考 3~5 级重度失能移动特征）",
        "summary": f"全程在床率 {bed_pct:.1f}%，未观测到无陪护自主离床行走，物理运动特征与重度失能申报一致。",
    }


def evaluate_deterministic_compliance(
    *,
    scope_id: str,
    scope_name: str,
    config: AnalyticsConfig,
    integrity: dict[str, Any],
    bed_summary: dict[str, Any],
    fall_summary: dict[str, Any],
    ltc_summary: dict[str, Any],
    events: list[dict[str, Any]],
    profile_id: str = "demo_quick",
    audit_mode: str = "auto",
) -> dict[str, Any]:
    """Run deterministic, clause-by-clause LTC '三假' compliance evaluation for all 3 stakeholders."""
    profile = get_profile(profile_id)
    mode = audit_mode if audit_mode in ("auto", "service_order", "assessment_order") else "auto"
    bed_cal = bool(bed_summary.get("bed_calibrated", False))

    gates, integrity_ok, tamper_detected = _evaluate_data_gates(integrity, bed_cal, profile, mode)

    falls_total = int(fall_summary.get("confirmed_falls_total", 0))
    fd = ltc_summary.get("fake_disability") or {}
    fa = ltc_summary.get("fake_assessment") or {}
    fs = ltc_summary.get("fake_service") or {}

    # ------------------------------------------------------------------
    # Pillar 1: 反假失能 (Fake Disability — Deterministic Clause Matrix)
    # ------------------------------------------------------------------
    lvl = str(fd.get("disability_level", config.disability_level))
    exits = int(bed_summary.get("autonomous_bed_exit_count", 0))
    leaves = int(bed_summary.get("self_exit_room_leave_count", 0))
    bed_pct = float(bed_summary.get("bed_occupancy_pct", 0.0))
    bed_linked_walk_s = float(fd.get("bed_linked_upright_s", 0.0))
    unlinked_walk_s = float(fd.get("unlinked_solo_upright_s", 0.0))
    auto_walk_s = float(fd.get("autonomous_upright_s", 0.0))
    peak_speed = float(fd.get("peak_autonomous_speed_px_s", 0.0))
    spatial_cells = int(fd.get("spatial_cells_covered", 0))
    adl_idx = int(fd.get("adl_mobility_index", 0))

    fd_ev_frames = _collect_event_frames(events, ("fake_disability", "bed"), ("FAKE_DISABILITY_RISK", "AUTONOMOUS_BED_EXIT", "SELF_ROOM_LEAVE"))
    fall_frames = _collect_event_frames(events, ("fall",), ("FALL_CONFIRMED",))

    fd_clauses: list[dict[str, Any]] = []
    if falls_total > 0:
        fd_clauses.append(
            _clause(
                "FD_EXEMPT_REAL_FALL",
                "真实跌倒临床豁免规则",
                "HARD",
                "PASS",
                "确认跌倒 = 0 次才触发假失能",
                f"确认跌倒 {falls_total} 次",
                "监测到真实地面跌倒事件，按照临床伦理与医保风控红线自动豁免假失能判定，转入高危看护提示",
                fall_frames,
            )
        )
        fd_verdict = "DETERMINISTIC_PASS"
    elif not integrity_ok:
        fd_clauses.append(
            _clause(
                "FD_GATE_BLOCKED",
                "前置数据完整性门禁",
                "HARD",
                "SKIPPED",
                f"有效时长 ≥ {profile.min_eval_duration_s:.0f}s 且链路健康",
                f"时长 {integrity.get('elapsed_s', 0)}s / CRC {integrity.get('crc_pass_rate_pct', 0)}%",
                "前置硬件完整性或观测时长不足，不对失能真实性下确定性定论",
            )
        )
        fd_verdict = "INCONCLUSIVE"
    elif not bed_cal:
        fd_clauses.append(
            _clause(
                "FD_H1_BED_LINKED_WALK",
                "床区连续自主离床行走（硬证据）",
                "HARD",
                "SKIPPED",
                "需先标定床区 Bed ROI",
                "未标定床区",
                "未标定床区时无法建立“从床起身→直立行走”身份物理绑定，避免将家属/他人在屋活动误判为参保人假失能",
            )
        )
        if lvl == "severe_bedridden" and unlinked_walk_s >= profile.fd_soft_unlinked_walk_s:
            fd_clauses.append(
                _clause(
                    "FD_S1_UNLINKED_SOLO_WALK",
                    "未绑定床区单人直立行走（复核线索）",
                    "SOFT",
                    "WARN",
                    f"< {profile.fd_soft_unlinked_walk_s:.0f}s",
                    f"{unlinked_walk_s:.1f}s（峰值 {peak_speed:.1f} px/s）",
                    "室内观测到单人直立行走，但因未标定床区无法排除家属独自在屋情况，仅列为人工复核线索",
                    fd_ev_frames,
                )
            )
            fd_verdict = "REVIEW_REQUIRED"
        else:
            fd_verdict = "INCONCLUSIVE"
    else:
        # Calibrated bed ROI + healthy data -> full deterministic rules
        if lvl == "severe_bedridden":
            h1_fail = (
                bed_linked_walk_s >= profile.fd_hard_bed_linked_walk_s
                or (exits >= profile.fd_hard_bed_exits and bed_linked_walk_s >= profile.fd_hard_bed_linked_walk_s * 0.75)
                or (leaves >= 1 and bed_linked_walk_s >= profile.fd_hard_bed_linked_walk_s * 0.5)
            )
            fd_clauses.append(
                _clause(
                    "FD_H1_BED_LINKED_WALK",
                    "重度卧床·无陪护床链连续离床行走（硬证据）",
                    "HARD",
                    "FAIL" if h1_fail else "PASS",
                    f"床链自主直立 < {profile.fd_hard_bed_linked_walk_s:.0f}s 且自主离床 < {profile.fd_hard_bed_exits} 次",
                    f"床链直立 {bed_linked_walk_s:.1f}s · 自主离床 {exits} 次 · 独自离房 {leaves} 次",
                    "观测到同一目标无陪护直接从标定床区自主起身并连续直立行走，物理运动能力与“重度完全卧床”申报存在确定性矛盾"
                    if h1_fail
                    else "未观测到无陪护从床区自主起身并持续直立行走行为",
                    fd_ev_frames,
                )
            )
            s1_warn = (not h1_fail) and (unlinked_walk_s >= profile.fd_soft_unlinked_walk_s)
            fd_clauses.append(
                _clause(
                    "FD_S1_UNLINKED_SOLO_WALK",
                    "非床链单人室内直立活动（防误判分离条款）",
                    "SOFT",
                    "WARN" if s1_warn else "PASS",
                    f"< {profile.fd_soft_unlinked_walk_s:.0f}s",
                    f"{unlinked_walk_s:.1f}s（总单人直立 {auto_walk_s:.1f}s）",
                    "观测到单人室内走动但未观测到其从床区起身，无法单凭热成像排除家属独自在屋打扫/取物，转人工复核不直接定性违规"
                    if s1_warn
                    else "无异常非床链单人活动",
                    fd_ev_frames if s1_warn else [],
                )
            )
            s2_warn = (not h1_fail) and (bed_pct < profile.fd_min_bed_occupancy_pct) and (exits >= 1 or bed_linked_walk_s >= 2.5)
            fd_clauses.append(
                _clause(
                    "FD_S2_BED_OCCUPANCY_BASELINE",
                    "重度卧床在床率基线核对",
                    "SOFT",
                    "WARN" if s2_warn else "PASS",
                    f"在床率 ≥ {profile.fd_min_bed_occupancy_pct:.0f}%",
                    f"在床率 {bed_pct:.1f}% · ADL 机动指数 {adl_idx}/100",
                    "在床率低于重度卧床预期基线且伴随自主活动，建议复核失能等级"
                    if s2_warn
                    else "在床占比与重度失能卧床基线吻合",
                )
            )
            fd_verdict = "DETERMINISTIC_FAIL" if h1_fail else ("REVIEW_REQUIRED" if (s1_warn or s2_warn) else "DETERMINISTIC_PASS")
        elif lvl == "moderate":
            h_mod_fail = (
                bed_linked_walk_s >= profile.fd_hard_bed_linked_walk_s * 2.2
                and peak_speed >= profile.fd_peak_speed_px_s * 1.2
            )
            s_mod_warn = (not h_mod_fail) and (adl_idx >= 65)
            fd_clauses.append(
                _clause(
                    "FD_H2_MODERATE_HIGH_MOBILITY",
                    "中度失能·高强度自主连续步行核验",
                    "HARD",
                    "FAIL" if h_mod_fail else ("WARN" if s_mod_warn else "PASS"),
                    f"床链高速步行 < {profile.fd_hard_bed_linked_walk_s * 2.2:.0f}s 且移速 < {profile.fd_peak_speed_px_s * 1.2:.1f} px/s",
                    f"床链直立 {bed_linked_walk_s:.1f}s · 峰值移速 {peak_speed:.1f} px/s · ADL {adl_idx}/100",
                    "中度失能申报对象表现出持续高机动自主行走能力，与申报等级显著不符"
                    if h_mod_fail
                    else ("机动指数偏高，建议动态复评" if s_mod_warn else "日常自主活动强度在中度失能允许范围内"),
                    fd_ev_frames if (h_mod_fail or s_mod_warn) else [],
                )
            )
            fd_verdict = "DETERMINISTIC_FAIL" if h_mod_fail else ("REVIEW_REQUIRED" if s_mod_warn else "DETERMINISTIC_PASS")
        else:
            fd_clauses.append(
                _clause(
                    "FD_INFO_MILD_ALLOWED",
                    "轻度失能室内独立活动核验",
                    "INFO",
                    "PASS",
                    "允许室内自主行走",
                    f"ADL 机动指数 {adl_idx}/100 · 单人直立 {auto_walk_s:.1f}s",
                    "轻度失能标准允许室内独立活动，未触发假失能规则",
                )
            )
            fd_verdict = "DETERMINISTIC_PASS"

    adl_ref = _infer_objective_adl_tier(
        bed_calibrated=bed_cal,
        bed_pct=bed_pct,
        exits=exits,
        bed_linked_walk_s=bed_linked_walk_s,
        unlinked_walk_s=unlinked_walk_s,
        peak_speed=peak_speed,
        spatial_cells=spatial_cells,
        falls_total=falls_total,
        profile=profile,
    )

    # ------------------------------------------------------------------
    # Pillar 2: 反假评估 (Fake Assessment — Process + Rebound Anti-Staging)
    # ------------------------------------------------------------------
    fa_multi_s = float(fa.get("multi_person_s", 0.0))
    fa_exam_s = float(fa.get("bedside_exam_s", 0.0))
    fa_exam_ratio = float(fa.get("exam_ratio_pct", 0.0)) / 100.0
    fa_staged = bool(fa.get("staged_rebound_detected", False))
    fa_rebound_walk_s = float(fa.get("rebound_walk_s", 0.0))
    fa_frames = _collect_event_frames(events, ("fake_assessment",))

    fa_clauses: list[dict[str, Any]] = []
    if not integrity_ok:
        fa_verdict = "INCONCLUSIVE"
        fa_clauses.append(
            _clause(
                "FA_GATE_BLOCKED",
                "前置数据完整性门禁",
                "HARD",
                "SKIPPED",
                f"有效时长 ≥ {profile.min_eval_duration_s:.0f}s",
                f"{integrity.get('elapsed_s', 0)}s",
                "观测数据不满足前置门禁，不对评估合规性下确定性结论",
            )
        )
    elif tamper_detected and mode == "assessment_order":
        fa_verdict = "DETERMINISTIC_FAIL"
        fa_clauses.append(
            _clause(
                "FA_H0_TAMPER",
                "评估期间设备防遮挡红线",
                "HARD",
                "FAIL",
                f"遮挡 ≤ {profile.max_occluded_pct:.0f}%",
                f"遮挡 {integrity.get('occluded_pct', 0):.1f}%",
                "失能评估工单期间设备镜头被遮挡或热饱和，直接判定评估无效",
            )
        )
    else:
        # Clause FA_H3: Automatic Post-Assessment Staged Rebound ("评估员刚走即起身走动") — ALWAYS active!
        fa_clauses.append(
            _clause(
                "FA_H3_STAGED_REBOUND",
                "评估离场反差核验（防“演戏装失能”）",
                "HARD",
                "FAIL" if fa_staged else "PASS",
                f"访客/评估员离开 {profile.fa_rebound_window_s:.0f}s 内不出现无协助起身直立 ≥ {profile.fa_rebound_walk_s:.1f}s",
                f"触发离场反差（自主直立 {fa_rebound_walk_s:.1f}s）" if fa_staged else "未检出评估离场后瞬间自主起身反差",
                "评估/多人在场期间被评估人全程卧床，离场后极短时间内即无协助自主离床行走，构成高确定性“演戏装失能”假评估证据"
                if fa_staged
                else "未发现评估前后行为剧烈反差",
                fa_frames if fa_staged else [],
            )
        )

        if mode == "assessment_order":
            no_assessor = fa_multi_s < profile.fs_min_presence_floor_s
            hard_short = (not no_assessor) and (fa_multi_s < profile.fa_min_duration_s * profile.fa_hard_short_ratio)
            soft_short = (not no_assessor) and (not hard_short) and (fa_multi_s < profile.fa_min_duration_s)
            fa_clauses.append(
                _clause(
                    "FA_H1_ONSITE_ASSESSOR_DURATION",
                    "评估员实地上门共现时长核验",
                    "HARD",
                    "FAIL" if (no_assessor or hard_short) else ("WARN" if soft_short else "PASS"),
                    f"多人共现 ≥ {profile.fa_min_duration_s:.0f}s（硬红线 ≥ {profile.fa_min_duration_s * profile.fa_hard_short_ratio:.0f}s）",
                    f"现场多人共现 {fa_multi_s:.1f}s",
                    "评估工单全程无评估员入户共现（确定性远程虚评）"
                    if no_assessor
                    else (
                        "现场评估共现时长严重低于硬红线（确定性走过场秒评）"
                        if hard_short
                        else (
                            "评估时长略低于标准线，建议结合评估录像/表单人工复核"
                            if soft_short
                            else "评估员实地上门共现时长符合规范"
                        )
                    ),
                    fa_frames,
                )
            )
            hard_no_exam = (not no_assessor) and (fa_exam_ratio < profile.fa_hard_no_exam_ratio)
            soft_low_exam = (not no_assessor) and (not hard_no_exam) and (fa_exam_ratio < profile.fa_min_exam_ratio)
            fa_clauses.append(
                _clause(
                    "FA_H2_BEDSIDE_PHYSICAL_EXAM",
                    "评估员近身床边查体占比核验",
                    "HARD",
                    "SKIPPED" if no_assessor else ("FAIL" if hard_no_exam else ("WARN" if soft_low_exam else "PASS")),
                    f"近身查体占比 ≥ {profile.fa_min_exam_ratio * 100:.0f}%（硬红线 ≥ {profile.fa_hard_no_exam_ratio * 100:.0f}%）",
                    f"近身查体 {fa_exam_s:.1f}s ({fa_exam_ratio * 100:.1f}%)",
                    "评估员虽进门但几乎无近身床边体格/肢体查体动作（疑似只填表未查体）"
                    if hard_no_exam
                    else (
                        "近身查体时长偏低，建议评估质控复核"
                        if soft_low_exam
                        else "完成规定比例的近身床边评估互动"
                    ),
                    fa_frames,
                )
            )
            if fa_staged or no_assessor or hard_short or hard_no_exam:
                fa_verdict = "DETERMINISTIC_FAIL"
            elif soft_short or soft_low_exam:
                fa_verdict = "REVIEW_REQUIRED"
            else:
                fa_verdict = "DETERMINISTIC_PASS"
        else:
            fa_verdict = "DETERMINISTIC_FAIL" if fa_staged else "DETERMINISTIC_PASS"

    # ------------------------------------------------------------------
    # Pillar 3: 反假服务 (Fake Service — SLA Duration, Bedside Care & Uniformity)
    # ------------------------------------------------------------------
    fs_multi_s = float(fs.get("multi_person_s", 0.0))
    fs_care_s = float(fs.get("bedside_care_s", 0.0))
    fs_ratio = float(fs.get("bedside_ratio_pct", 0.0)) / 100.0
    fs_resp_s = float(fs.get("patient_response_s", 0.0))
    fs_bed_q = int(fs.get("bedside_quarters", 0))
    fs_q_list = fs.get("quarters_bedside_s") or [0.0, 0.0, 0.0, 0.0]
    fs_frames = _collect_event_frames(events, ("fake_service",))

    fs_clauses: list[dict[str, Any]] = []
    if not integrity_ok:
        fs_verdict = "INCONCLUSIVE"
        fs_clauses.append(
            _clause(
                "FS_GATE_BLOCKED",
                "前置数据完整性门禁",
                "HARD",
                "SKIPPED",
                f"有效时长 ≥ {profile.min_eval_duration_s:.0f}s",
                f"{integrity.get('elapsed_s', 0)}s",
                "观测数据不满足前置门禁，暂不对护理服务履约下确定性结论",
            )
        )
    elif tamper_detected:
        fs_verdict = "DETERMINISTIC_FAIL"
        fs_clauses.append(
            _clause(
                "FS_H4_TAMPER_OCCLUDED",
                "服务期间镜头防遮挡作弊红线",
                "HARD",
                "FAIL",
                f"遮挡 ≤ {profile.max_occluded_pct:.0f}%",
                f"遮挡 {integrity.get('occluded_pct', 0):.1f}% · 饱和 {integrity.get('saturated_pct', 0):.1f}%",
                "护理服务期间发生明显镜头遮挡/热饱和，确定性判定存在规避监管行为，不予出具履约合格凭证",
            )
        )
    else:
        # In comprehensive 'auto' mode when no caregiver ever entered, distinguish "no service order active" vs "service order ghost"
        has_visit_or_order = (mode == "service_order") or (fs_multi_s >= profile.fs_min_presence_floor_s)
        if not has_visit_or_order:
            fs_clauses.append(
                _clause(
                    "FS_INFO_NO_ORDER_OBSERVED",
                    "当前时段上门护理事件检测",
                    "INFO",
                    "PASS",
                    "非护理工单模式",
                    f"多人共现 {fs_multi_s:.1f}s（未检测到护理入户）",
                    "当前为日常综合监测模式且本时段无护理员入户记录；如需核验代打卡请切换「护理工单核验」模式",
                )
            )
            fs_verdict = "DETERMINISTIC_PASS"
        else:
            no_cg = fs_multi_s < profile.fs_min_presence_floor_s
            hard_short = (not no_cg) and (fs_multi_s < profile.fs_min_duration_s * profile.fs_hard_short_ratio)
            soft_short = (not no_cg) and (not hard_short) and (fs_multi_s < profile.fs_min_duration_s)

            fs_clauses.append(
                _clause(
                    "FS_H1_CAREGIVER_PRESENCE_DURATION",
                    "护理员真实入户共现时长核验",
                    "HARD",
                    "FAIL" if (no_cg or hard_short) else ("WARN" if soft_short else "PASS"),
                    f"共现 ≥ {profile.fs_min_duration_s:.0f}s（硬红线 ≥ {profile.fs_min_duration_s * profile.fs_hard_short_ratio:.0f}s）",
                    f"有效多人共现 {fs_multi_s:.1f}s",
                    "工单全程设备在线无遮挡，但未检测到护理员入户共现，确定性判定为代打卡/空跑假服务"
                    if no_cg
                    else (
                        "护理员入户共现时长不足标准 50%~55% 硬红线，确定性判定为快进快出假服务"
                        if hard_short
                        else (
                            "护理员到场时长在标准线边缘（55%~100%），转人工复核或按实际时长折算结算"
                            if soft_short
                            else "护理员入户有效共现时长达标"
                        )
                    ),
                    fs_frames,
                )
            )

            hard_idle = (not no_cg) and (fs_ratio < profile.fs_hard_idle_ratio)
            soft_low_care = (not no_cg) and (not hard_idle) and (fs_ratio < profile.fs_min_bedside_ratio)
            fs_clauses.append(
                _clause(
                    "FS_H2_BEDSIDE_ACTIVE_CARE",
                    "床边近身有效照护动作占比核验",
                    "HARD",
                    "SKIPPED" if no_cg else ("FAIL" if hard_idle else ("WARN" if soft_low_care else "PASS")),
                    f"床边有效照护占比 ≥ {profile.fs_min_bedside_ratio * 100:.0f}%（硬红线 ≥ {profile.fs_hard_idle_ratio * 100:.0f}%）",
                    f"床边照护 {fs_care_s:.1f}s ({fs_ratio * 100:.1f}%) · 被照护人互动响应 {fs_resp_s:.1f}s",
                    "虽有人员在房但全程远离床边或无照护动作，确定性判定为挂机刷时长假服务"
                    if hard_idle
                    else (
                        "床边有效照护占比略低于标准，建议服务质控抽查"
                        if soft_low_care
                        else "床边近身有效照护动作时长与占比均符合履约标准"
                    ),
                    fs_frames,
                )
            )

            # Anti-photo-op temporal quartile distribution check
            q_applicable = (not no_cg) and (fs_multi_s >= max(10.0, profile.fs_min_duration_s * 0.5))
            q_warn = q_applicable and (fs_bed_q < profile.fs_min_bedside_quarters)
            fs_clauses.append(
                _clause(
                    "FS_S3_QUARTILE_CONTINUITY",
                    "服务全过程四分段覆盖均匀度（防前段摆拍+后段挂机）",
                    "SOFT",
                    "SKIPPED" if not q_applicable else ("WARN" if q_warn else "PASS"),
                    f"4 个时间段至少 {profile.fs_min_bedside_quarters} 段有有效床边照护",
                    f"达标 {fs_bed_q}/4 段（各段照护秒数：{fs_q_list}）",
                    "床边照护高度集中于单一时间段，疑似前段摆拍后段挂机，建议人工核查"
                    if q_warn
                    else "照护互动在服务全过程分布均匀，无集中摆拍特征",
                )
            )

            if no_cg or hard_short or hard_idle:
                fs_verdict = "DETERMINISTIC_FAIL"
            elif soft_short or soft_low_care or q_warn:
                fs_verdict = "REVIEW_REQUIRED"
            else:
                fs_verdict = "DETERMINISTIC_PASS"

    # ------------------------------------------------------------------
    # Overall Deterministic Verdict Aggregation
    # ------------------------------------------------------------------
    active_verdicts = [fd_verdict, fa_verdict, fs_verdict]
    if mode == "service_order":
        primary_verdicts = [fs_verdict]
    elif mode == "assessment_order":
        primary_verdicts = [fa_verdict, fd_verdict]
    else:
        primary_verdicts = active_verdicts

    if tamper_detected:
        overall_verdict = "DETERMINISTIC_FAIL"
    elif not integrity_ok:
        overall_verdict = "INCONCLUSIVE"
    elif "DETERMINISTIC_FAIL" in primary_verdicts:
        overall_verdict = "DETERMINISTIC_FAIL"
    elif "REVIEW_REQUIRED" in primary_verdicts:
        overall_verdict = "REVIEW_REQUIRED"
    elif all(v == "INCONCLUSIVE" for v in primary_verdicts):
        overall_verdict = "INCONCLUSIVE"
    else:
        overall_verdict = "DETERMINISTIC_PASS"

    # ------------------------------------------------------------------
    # Tri-Party Tailored Stakeholder Decision Views
    # ------------------------------------------------------------------
    # 1. 医保部门 (Medical Insurance Bureau)
    if overall_verdict == "DETERMINISTIC_FAIL":
        mi_view = {
            "role": "医保部门（基金监管与支付裁定）",
            "decision_code": "REJECT_AND_AUDIT",
            "decision_label": "确定性异常 · 建议拒付并启动稽核立案",
            "risk_level": "high",
            "action_recommendation": "数据完整性门禁已全部通过，已触发硬性否决条款。建议冻结本笔费用结算，导出无隐私纯人像证据帧与 SHA-256 核验单转入现场稽核程序。",
        }
    elif overall_verdict == "REVIEW_REQUIRED":
        mi_view = {
            "role": "医保部门（基金监管与支付裁定）",
            "decision_code": "HOLD_FOR_MANUAL_REVIEW",
            "decision_label": "风险存疑 · 暂缓结算并人工复核",
            "risk_level": "medium",
            "action_recommendation": "未触及不可辩驳硬红线，但存在软风险信号或热成像身份盲区（如未见从床起身的室内单人走动或时长处于边缘区间）。请结合护理工单定位/电话回访确认后裁定。",
        }
    elif overall_verdict == "INCONCLUSIVE":
        mi_view = {
            "role": "医保部门（基金监管与支付裁定）",
            "decision_code": "INCONCLUSIVE_RECOLLECT",
            "decision_label": "证据不足 · 不予违规定性（需补采或核查设备）",
            "risk_level": "inconclusive",
            "action_recommendation": "当前数据未达到前置门禁（采集时长不足、硬件异常或未标定床区），严禁仅凭残缺片段作拒付或违规处分，建议延长采集窗口或完成床区标定后复核。",
        }
    else:
        mi_view = {
            "role": "医保部门（基金监管与支付裁定）",
            "decision_code": "APPROVE_SETTLEMENT",
            "decision_label": "确定性合规 · 建议核准基金结算",
            "risk_level": "low",
            "action_recommendation": "设备链完整性校验、防遮挡校验与三假核心规则全部通过，具备客观物理证据支撑，建议直接核准支付并归档凭证。",
        }

    # 2. 商保公司 / 评估公司 (Commercial Insurer & Assessment Agency)
    if fa_verdict == "DETERMINISTIC_FAIL" or fd_verdict == "DETERMINISTIC_FAIL":
        ia_view = {
            "role": "商保公司 / 评估公司（失能核保与评估质控）",
            "decision_code": "ASSESSMENT_DISCREPANCY_CONFIRMED",
            "decision_label": "确定性失能/评估不符 · 建议重新指派复评",
            "risk_level": "high",
            "objective_adl_reference": adl_ref,
            "action_recommendation": "物理观测显示被评估人存在确定性床链自主离床行走或评估离场演戏反差（或评估员未按规到场查体），建议作废原评估结论并启动第三方盲评复核。",
        }
    elif fa_verdict == "REVIEW_REQUIRED" or fd_verdict == "REVIEW_REQUIRED":
        ia_view = {
            "role": "商保公司 / 评估公司（失能核保与评估质控）",
            "decision_code": "ASSESSMENT_REVIEW_NEEDED",
            "decision_label": "建议人工复核失能等级与评估表单",
            "risk_level": "medium",
            "objective_adl_reference": adl_ref,
            "action_recommendation": "监测到边缘活动信号或评估时长/查体占比略低，建议核保员调取评估现场工单与本报告纯人像关键帧进行交叉复核。",
        }
    elif fa_verdict == "INCONCLUSIVE" and fd_verdict == "INCONCLUSIVE":
        ia_view = {
            "role": "商保公司 / 评估公司（失能核保与评估质控）",
            "decision_code": "ASSESSMENT_INSUFFICIENT_DATA",
            "decision_label": "样本不足 · 暂不出具客观定级建议",
            "risk_level": "inconclusive",
            "objective_adl_reference": adl_ref,
            "action_recommendation": "请先标定床位监控区并满足最低连续观测时长后再出具客观失能等级佐证。",
        }
    else:
        ia_view = {
            "role": "商保公司 / 评估公司（失能核保与评估质控）",
            "decision_code": "ASSESSMENT_VERIFIED_COMPLIANT",
            "decision_label": "失能特征与评估过程确定性合规（可作核保免责凭证）",
            "risk_level": "low",
            "objective_adl_reference": adl_ref,
            "action_recommendation": "被评估人物理运动特征与申报失能等级吻合，评估过程及离场反差核验均无异常，本报告可作为评估公司合规免责附件归档。",
        }

    # 3. 第三方护理服务公司 (Home-Care Service Provider)
    if fs_verdict == "DETERMINISTIC_PASS":
        sp_view = {
            "role": "第三方服务公司（上门护理履约与防拒付自证）",
            "decision_code": "SLA_FULFILLED_CERTIFIED",
            "decision_label": "履约确定性达标 · 已生成防拒付结算自证凭证",
            "risk_level": "low",
            "action_recommendation": "护理员入户时长、床边有效照护占比与分段均匀度均满足 SLA 标准，本核验单可作为向医保/商保申领结算及抗辩无故拒付的确定性电子凭证。",
        }
    elif fs_verdict == "DETERMINISTIC_FAIL":
        sp_view = {
            "role": "第三方服务公司（上门护理履约与防拒付自证）",
            "decision_code": "SLA_BREACH_INTERNAL_ALERT",
            "decision_label": "确定性履约不达标 · 建议内部追责并禁止申报结算",
            "risk_level": "high",
            "action_recommendation": "检测到无护理员入户、快进快出、挂机刷时长或镜头遮挡等硬性违规，请勿将本工单上报医保结算，立即核查对应护理员履约纪律。",
        }
    elif fs_verdict == "REVIEW_REQUIRED":
        sp_view = {
            "role": "第三方服务公司（上门护理履约与防拒付自证）",
            "decision_code": "SLA_BORDERLINE_QA",
            "decision_label": "履约边缘存疑 · 建议质控主管复核补充工单说明",
            "risk_level": "medium",
            "action_recommendation": "服务时长、床边占比或四段覆盖度处于边缘区（例如本次含客厅助行/陪同理发等非床边项目），建议附加服务项目明细以防医保扣款。",
        }
    else:
        sp_view = {
            "role": "第三方服务公司（上门护理履约与防拒付自证）",
            "decision_code": "SLA_DATA_INCOMPLETE",
            "decision_label": "采集窗口不足 · 暂无法签发履约凭证",
            "risk_level": "inconclusive",
            "action_recommendation": "当前采集时长未达标或设备链路不完整，请核查现场 4G 网络及设备在线状态。",
        }

    # Physical capability boundary statement (mandatory legal/engineering transparency)
    physical_boundaries = [
        "【可确定性证明】① 设备原始帧 CRC-16 无篡改与在线时长；② 镜头是否被遮挡/热饱和；③ 房间在场人数、多人共现精确时长与四分段分布；④ 已标定床区下的在离床轨迹、床边近身照护动作及从床起身后的连续直立行走能力；⑤ 评估员离场后瞬间起身走动的行为反差；⑥ 地面跌倒事件。",
        "【物理边界与协同补齐】热成像为无隐私低分辨率（160×120）辐射轮廓，不采集人脸，故无法单靠热像辨认“进门护理员/评估员的实名身份”及“非床链单人走动者是否为家属”。实际落地须将本设备时间戳与工单系统的「实名定位/NFC打卡」绑定，即可闭环 100% 实名+实景确定性监管。",
    ]

    # Deterministic SHA-256 Certificate Fingerprint (identical input -> identical hash!)
    fp_payload = {
        "engine": ENGINE_VERSION,
        "profile_id": profile.profile_id,
        "audit_mode": mode,
        "scope_id": scope_id,
        "stream_digest_sha256": integrity.get("stream_digest_sha256", ""),
        "overall_verdict": overall_verdict,
        "pillar_verdicts": {
            "fake_disability": fd_verdict,
            "fake_assessment": fa_verdict,
            "fake_service": fs_verdict,
        },
        "metrics": {
            "elapsed_s": integrity.get("elapsed_s", 0.0),
            "bed_pct": bed_pct,
            "exits": exits,
            "bed_linked_walk_s": bed_linked_walk_s,
            "fs_multi_s": fs_multi_s,
            "fs_care_s": fs_care_s,
            "fa_multi_s": fa_multi_s,
            "fa_staged": fa_staged,
            "falls": falls_total,
        },
    }
    fp_hash = hashlib.sha256(
        json.dumps(fp_payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    cert_date = datetime.now(timezone.utc).strftime("%Y%m%d")
    certificate_id = f"LTC-{cert_date}-{fp_hash[:12].upper()}"

    return {
        "engine_version": ENGINE_VERSION,
        "certificate_id": certificate_id,
        "audit_fingerprint_sha256": fp_hash,
        "generated_at_iso": datetime.now(timezone.utc).isoformat(),
        "scope_id": scope_id,
        "scope_name": scope_name,
        "audit_mode": mode,
        "profile": profile.to_dict(),
        "overall_verdict": overall_verdict,
        "overall_verdict_label": VERDICT_LABELS[overall_verdict],
        "tamper_detected": tamper_detected,
        "integrity_sufficient": integrity_ok,
        "integrity": integrity,
        "data_gates": gates,
        "pillars": {
            "fake_disability": {
                "verdict": fd_verdict,
                "verdict_label": VERDICT_LABELS[fd_verdict],
                "objective_adl_reference": adl_ref,
                "metrics": fd,
                "clauses": fd_clauses,
            },
            "fake_assessment": {
                "verdict": fa_verdict,
                "verdict_label": VERDICT_LABELS[fa_verdict],
                "metrics": fa,
                "clauses": fa_clauses,
            },
            "fake_service": {
                "verdict": fs_verdict,
                "verdict_label": VERDICT_LABELS[fs_verdict],
                "metrics": fs,
                "clauses": fs_clauses,
            },
        },
        "stakeholder_views": {
            "medical_insurance": mi_view,
            "insurer_assessor": ia_view,
            "service_provider": sp_view,
        },
        "bed_summary": bed_summary,
        "fall_summary": fall_summary,
        "physical_boundaries": physical_boundaries,
        "events": events,
    }


def evaluate_dataset_compliance(
    dataset: OfflineDataset,
    config: AnalyticsConfig,
    *,
    profile_id: str = "demo_quick",
    audit_mode: str = "auto",
    stride: int = 1,
    include_keyframes: bool = False,
) -> dict[str, Any]:
    """Run full deterministic LTC compliance evaluation across an offline .bin dataset."""
    t0 = time.perf_counter()
    profile = get_profile(profile_id)
    # Apply profile operational thresholds onto a copy of config (preserving BedROI & mount_mode!)
    eval_cfg = config.updated(
        {
            "enabled": True,
            "fake_disability_walk_s": profile.fd_hard_bed_linked_walk_s,
            "fake_disability_bed_exit_limit": profile.fd_hard_bed_exits,
            "fake_disability_min_bed_pct": profile.fd_min_bed_occupancy_pct,
            "assess_min_duration_s": profile.fa_min_duration_s,
            "assess_min_exam_ratio": profile.fa_min_exam_ratio,
            "assess_rebound_window_s": profile.fa_rebound_window_s,
            "assess_rebound_walk_s": profile.fa_rebound_walk_s,
            "service_min_duration_s": profile.fs_min_duration_s,
            "service_min_bedside_ratio": profile.fs_min_bedside_ratio,
        }
    )

    pipe = ThermalAnalyticsPipeline(eval_cfg)
    if audit_mode == "service_order":
        pipe.ltc.start_service_session(emit_fn=pipe._emit_event)
    elif audit_mode == "assessment_order":
        pipe.ltc.start_assessment_session(emit_fn=pipe._emit_event)

    total = dataset.frame_count
    step = max(1, int(stride))
    for idx in range(0, total, step):
        fr = dataset.get_frame(idx, verify_crc=True)
        pipe.process_frame(fr, frame_index=idx, extract_matte=False)

    if audit_mode == "service_order":
        pipe.ltc.stop_service_session(emit_fn=pipe._emit_event)
    elif audit_mode == "assessment_order":
        pipe.ltc.stop_assessment_session(emit_fn=pipe._emit_event)
    else:
        pipe.ltc.finalize_offline_audit(emit_fn=pipe._emit_event)

    bed_sum = pipe.bed.summary()
    ltc_sum = pipe.ltc.summary(bed_sum)
    fall_sum = {
        "state": "FALL_CONFIRMED" if pipe.fall.confirmed_falls_total > 0 else "NORMAL",
        "confirmed_falls_total": pipe.fall.confirmed_falls_total,
    }
    events = [e.to_dict() for e in pipe._events]
    integrity = pipe.integrity_summary()

    report = evaluate_deterministic_compliance(
        scope_id=dataset.dataset_id,
        scope_name=dataset.name,
        config=eval_cfg,
        integrity=integrity,
        bed_summary=bed_sum,
        fall_summary=fall_sum,
        ltc_summary=ltc_sum,
        events=events,
        profile_id=profile.profile_id,
        audit_mode=audit_mode,
    )
    report["wall_compute_s"] = round(time.perf_counter() - t0, 2)

    if include_keyframes and total > 0:
        report["evidence_keyframes"] = _extract_privacy_keyframes(dataset, eval_cfg, events)
    else:
        report["evidence_keyframes"] = []
    return report


def _extract_privacy_keyframes(
    dataset: OfflineDataset,
    config: AnalyticsConfig,
    events: list[dict[str, Any]],
    max_frames: int = 4,
) -> list[dict[str, Any]]:
    """Extract up to 4 privacy-preserving Person-Only thermal keyframe snapshots for the formal report."""
    total = dataset.frame_count
    if total == 0:
        return []

    # Prioritize critical/warn event frames, then evenly spaced reference checkpoints
    picked: list[tuple[int, str]] = []
    seen: set[int] = set()
    for ev in sorted(events, key=lambda e: (0 if e.get("severity") == "critical" else 1 if e.get("severity") == "warn" else 2, e.get("frame_index", 0))):
        fi = max(0, min(total - 1, int(ev.get("frame_index", 0))))
        if all(abs(fi - s) >= max(5, total // 12) for s in seen):
            picked.append((fi, f"#{fi} · {ev.get('title', ev.get('event_type', '关键事件'))}"))
            seen.add(fi)
        if len(picked) >= max_frames:
            break

    if len(picked) < max_frames:
        for frac, lbl in [(0.15, "前期核验帧"), (0.45, "中段核验帧"), (0.75, "后段核验帧"), (0.92, "末段核验帧")]:
            fi = max(0, min(total - 1, int(total * frac)))
            if all(abs(fi - s) >= 3 for s in seen):
                picked.append((fi, f"#{fi} · {lbl}"))
                seen.add(fi)
            if len(picked) >= max_frames:
                break

    picked.sort(key=lambda x: x[0])
    out: list[dict[str, Any]] = []
    for fi, caption in picked:
        pipe = ThermalAnalyticsPipeline(config)
        w0 = max(0, fi - 10)
        for j in range(w0, fi + 1):
            fr = dataset.get_frame(j, verify_crc=False)
            pipe.process_frame(fr, frame_index=j, extract_matte=(j >= max(w0, fi - 3)))
        if pipe.last_matte is not None:
            png = encode_person_only_image(pipe.last_matte, fmt="png", colormap="inferno", bg_mode="black", scale=3)
            out.append(
                {
                    "frame_index": fi,
                    "caption": caption,
                    "has_person": pipe.last_matte.has_person,
                    "fg_pixels": pipe.last_matte.fg_pixels,
                    "data_uri": "data:image/png;base64," + base64.b64encode(png).decode("ascii"),
                }
            )
    return out


def render_compliance_report_html(report: dict[str, Any], *, highlight_role: str = "all") -> str:
    """Render a formal, printable/PDF-ready tri-party deterministic LTC audit report HTML."""
    esc = html.escape
    ov = report["overall_verdict"]
    ov_lbl = report["overall_verdict_label"]
    badge_cls = {
        "DETERMINISTIC_PASS": "pass",
        "DETERMINISTIC_FAIL": "fail",
        "REVIEW_REQUIRED": "warn",
        "INCONCLUSIVE": "neutral",
    }.get(ov, "neutral")

    def status_pill(st: str) -> str:
        c = {"PASS": "pass", "FAIL": "fail", "WARN": "warn", "SKIPPED": "neutral"}.get(st, "neutral")
        txt = {"PASS": "通过", "FAIL": "不通过(硬否决)", "WARN": "存疑/需复核", "SKIPPED": "跳过/不适用"}.get(st, st)
        return f'<span class="pill {c}">{esc(txt)}</span>'

    def verdict_pill(v: str) -> str:
        c = {
            "DETERMINISTIC_PASS": "pass",
            "DETERMINISTIC_FAIL": "fail",
            "REVIEW_REQUIRED": "warn",
            "INCONCLUSIVE": "neutral",
        }.get(v, "neutral")
        return f'<span class="pill {c}">{esc(VERDICT_LABELS.get(v, v))}</span>'

    # Stakeholder cards
    roles_order = [
        ("medical_insurance", "医保部门"),
        ("insurer_assessor", "商保 / 评估机构"),
        ("service_provider", "第三方护理服务公司"),
    ]
    cards_html = []
    for rkey, _short in roles_order:
        if highlight_role != "all" and highlight_role != rkey:
            continue
        v = report["stakeholder_views"][rkey]
        rl = v.get("risk_level", "inconclusive")
        rcls = {"low": "pass", "medium": "warn", "high": "fail", "inconclusive": "neutral"}.get(rl, "neutral")
        adl_extra = ""
        if "objective_adl_reference" in v:
            ar = v["objective_adl_reference"]
            adl_extra = f'<div class="sub-box"><strong>客观移动能力参考：</strong>{esc(ar["tier_label"])}<div class="muted">{esc(ar["summary"])}</div></div>'
        cards_html.append(
            f"""
            <article class="role-card border-{rcls}">
              <div class="role-head">
                <h3>{esc(v["role"])}</h3>
                <span class="pill {rcls}">{esc(v["decision_label"])}</span>
              </div>
              <p class="role-rec">{esc(v["action_recommendation"])}</p>
              {adl_extra}
            </article>
            """
        )

    # Data gates table
    gate_rows = []
    for g in report["data_gates"]:
        gate_rows.append(
            f"<tr><td class='mono'>{esc(g['clause_id'])}</td><td>{esc(g['name'])}</td>"
            f"<td>{status_pill(g['status'])}</td><td class='mono'>{esc(g['threshold'])}</td>"
            f"<td class='mono'>{esc(g['observed'])}</td><td>{esc(g['explanation'])}</td></tr>"
        )

    # Pillars clause sections
    pillar_titles = [
        ("fake_disability", "一、反假失能核验（客观移动能力 vs 申报失能等级）"),
        ("fake_assessment", "二、反假评估核验（现场查体合规性 + 评估后离场反差）"),
        ("fake_service", "三、反假服务核验（护理员共现时长 + 床边照护 + 四分段均匀度）"),
    ]
    pillar_blocks = []
    for pkey, ptitle in pillar_titles:
        p = report["pillars"][pkey]
        rows = []
        for c in p["clauses"]:
            ev_txt = ", ".join(f"#{f}" for f in c["evidence_frames"]) if c["evidence_frames"] else "—"
            lvl_badge = "硬性确定" if c["level"] == "HARD" else ("复核线索" if c["level"] == "SOFT" else "参考")
            rows.append(
                f"<tr><td class='mono'>{esc(c['clause_id'])}</td><td>{esc(c['name'])}</td>"
                f"<td>{esc(lvl_badge)}</td><td>{status_pill(c['status'])}</td>"
                f"<td class='mono'>{esc(c['threshold'])}</td><td class='mono'>{esc(c['observed'])}</td>"
                f"<td class='mono'>{esc(ev_txt)}</td><td>{esc(c['explanation'])}</td></tr>"
            )
        pillar_blocks.append(
            f"""
            <section class="section">
              <div class="sec-head">
                <h2>{esc(ptitle)}</h2>
                {verdict_pill(p["verdict"])}
              </div>
              <table>
                <thead><tr><th>条款编号</th><th>核验规则</th><th>级别</th><th>结果</th><th>判定阈值</th><th>实测值</th><th>证据帧</th><th>判定依据</th></tr></thead>
                <tbody>{''.join(rows)}</tbody>
              </table>
            </section>
            """
        )

    # Privacy-preserving Person-Only evidence keyframes
    kfs = report.get("evidence_keyframes") or []
    kf_html = ""
    if kfs:
        kf_cards = []
        for k in kfs:
            kf_cards.append(
                f"""
                <figure class="kf-card">
                  <img src="{k['data_uri']}" alt="{esc(k['caption'])}" />
                  <figcaption>{esc(k['caption'])}（纯人像脱敏 · 前景 {int(k['fg_pixels'])} px）</figcaption>
                </figure>
                """
            )
        kf_html = f"""
        <section class="section">
          <div class="sec-head"><h2>四、无隐私纯人像关键证据帧（仅保留人体热轮廓，不含房间与人脸信息）</h2></div>
          <div class="kf-grid">{''.join(kf_cards)}</div>
        </section>
        """

    # Optional Thermal x Millimeter-Wave Radar Dual-Modal Evidence (live sessions)
    dm = report.get("dual_modal")
    dm_html = ""
    if isinstance(dm, dict) and isinstance(dm.get("radar"), dict) and dm["radar"].get("available"):
        rd = dm["radar"]
        fs = dm.get("fusion") or {}
        td = rd.get("today") or {}
        hr_txt = f"{rd['hr']:.0f} bpm" if rd.get("hr") is not None else "—"
        br_txt = f"{rd['br']:.0f} 次/分" if rd.get("br") is not None else "—"
        bed_txt = "在床" if rd.get("is_bed") is True else ("离床" if rd.get("is_bed") is False else "未知")
        mv_txt = str(rd.get("body_movement")) if rd.get("body_movement") is not None else "—"
        notes_li = "".join(f"<li>{esc(n)}</li>" for n in (fs.get("evidence_notes") or []))
        notes_html = f"<ul style='margin:6px 0 0;padding-left:18px'>{notes_li}</ul>" if notes_li else ""
        dm_html = f"""
        <section class="section">
          <div class="sec-head">
            <h2>热成像 × 毫米波雷达双模态生命体征核验</h2>
            <span class="pill {'fail' if fs.get('spoof_suspected') else ('pass' if fs.get('liveness_status') == 'LIVING_VERIFIED' else 'neutral')}">{esc(fs.get('liveness_label') or '双模监测')}</span>
          </div>
          <div class="meta-grid">
            <div class="meta-item"><span>毫米波心率 / 呼吸</span><strong class="mono">{esc(hr_txt)} · {esc(br_txt)}</strong></div>
            <div class="meta-item"><span>雷达在床 / 体动</span><strong class="mono">{esc(bed_txt)} · 体动 {esc(mv_txt)}</strong></div>
            <div class="meta-item"><span>双模一致性判定</span><strong>{esc(fs.get('consistency_label') or '—')}</strong></div>
            <div class="meta-item"><span>今日雷达统计</span><strong class="mono">在床 {td.get('in_bed_pct', 0)}% · 离床 {td.get('off_bed_episodes', 0)} 次 · 体动 {td.get('movement_events', 0)} 次</strong></div>
          </div>
          {notes_html}
        </section>
        """

    bounds_li = "".join(f"<li>{esc(b)}</li>" for b in report["physical_boundaries"])
    integ = report["integrity"]

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>长护险热成像“三假”确定性核验报告 · {esc(report["certificate_id"])}</title>
  <style>
    :root {{
      --bg: #f8fafc; --card: #ffffff; --border: #cbd5e1; --text: #0f172a; --muted: #475569;
      --pass-bg: #dcfce7; --pass-fg: #166534; --pass-bd: #86efac;
      --fail-bg: #fee2e2; --fail-fg: #991b1b; --fail-bd: #fca5a5;
      --warn-bg: #fef3c7; --warn-fg: #92400e; --warn-bd: #fcd34d;
      --neu-bg: #e2e8f0; --neu-fg: #334155; --neu-bd: #cbd5e1;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 24px; background: var(--bg); color: var(--text);
      font-family: "Microsoft YaHei UI", "PingFang SC", "Segoe UI", system-ui, sans-serif;
      font-size: 13px; line-height: 1.5;
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; }}
    .toolbar {{ display: flex; justify-content: flex-end; gap: 8px; margin-bottom: 14px; }}
    .toolbar button, .toolbar a {{
      padding: 6px 12px; border-radius: 6px; border: 1px solid var(--border);
      background: #fff; color: var(--text); font-size: 12.5px; cursor: pointer; text-decoration: none;
    }}
    .toolbar .primary {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
    .doc {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 26px 30px; box-shadow: 0 2px 10px rgba(15,23,42,.04); }}
    .doc-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; border-bottom: 2px solid #0f172a; padding-bottom: 14px; margin-bottom: 18px; }}
    .doc-head h1 {{ margin: 0 0 4px; font-size: 20px; }}
    .meta-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px 14px; margin-bottom: 18px; background: #f1f5f9; padding: 10px 14px; border-radius: 8px; font-size: 12px; }}
    .meta-item span {{ display: block; color: var(--muted); font-size: 11px; }}
    .mono {{ font-family: "JetBrains Mono", Consolas, monospace; font-size: 11.5px; }}
    .pill {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-weight: 600; font-size: 12px; white-space: nowrap; }}
    .pill.pass {{ background: var(--pass-bg); color: var(--pass-fg); border: 1px solid var(--pass-bd); }}
    .pill.fail {{ background: var(--fail-bg); color: var(--fail-fg); border: 1px solid var(--fail-bd); }}
    .pill.warn {{ background: var(--warn-bg); color: var(--warn-fg); border: 1px solid var(--warn-bd); }}
    .pill.neutral {{ background: var(--neu-bg); color: var(--neu-fg); border: 1px solid var(--neu-bd); }}
    .pill.big {{ font-size: 14px; padding: 5px 14px; }}
    .roles-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; margin-bottom: 20px; }}
    .role-card {{ border: 1px solid var(--border); border-left-width: 4px; border-radius: 8px; padding: 12px 14px; background: #fff; }}
    .role-card.border-pass {{ border-left-color: #16a34a; }}
    .role-card.border-fail {{ border-left-color: #dc2626; }}
    .role-card.border-warn {{ border-left-color: #d97706; }}
    .role-card.border-neutral {{ border-left-color: #64748b; }}
    .role-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 8px; }}
    .role-head h3 {{ margin: 0; font-size: 14px; }}
    .role-rec {{ margin: 0; color: #1e293b; font-size: 12.5px; }}
    .sub-box {{ margin-top: 8px; padding: 8px 10px; background: #f8fafc; border-radius: 6px; font-size: 12px; }}
    .muted {{ color: var(--muted); }}
    .section {{ margin-top: 20px; }}
    .sec-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }}
    .sec-head h2 {{ margin: 0; font-size: 15px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
    th, td {{ border: 1px solid var(--border); padding: 6px 8px; text-align: left; vertical-align: top; }}
    th {{ background: #f1f5f9; font-weight: 600; }}
    .kf-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
    .kf-card {{ margin: 0; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; background: #000; }}
    .kf-card img {{ width: 100%; display: block; aspect-ratio: 4/3; object-fit: contain; }}
    .kf-card figcaption {{ background: #f8fafc; color: var(--text); padding: 6px 8px; font-size: 11.5px; border-top: 1px solid var(--border); }}
    .boundary-box {{ margin-top: 20px; padding: 12px 14px; background: #f8fafc; border: 1px dashed #94a3b8; border-radius: 8px; font-size: 12px; }}
    .boundary-box ul {{ margin: 6px 0 0; padding-left: 18px; }}
    .doc-foot {{ margin-top: 18px; padding-top: 12px; border-top: 1px solid var(--border); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; color: var(--muted); font-size: 11.5px; }}
    @media print {{
      body {{ padding: 0; background: #fff; }}
      .toolbar {{ display: none; }}
      .doc {{ border: none; box-shadow: none; padding: 0; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="toolbar">
      <a href="../../">返回主监管台</a>
      <a href="../../person-only" target="_blank">查看纯人像直出</a>
      <button class="primary" type="button" onclick="window.print()">打印 / 另存 PDF 归档</button>
    </div>
    <div class="doc">
      <header class="doc-head">
        <div>
          <h1>长护险热成像“三假”确定性核验报告</h1>
          <div class="muted">无隐私热辐射（MI1602 160×120）客观物理证据链 · 供医保部门 / 商保评估机构 / 第三方护理服务公司三方核认</div>
        </div>
        <div style="text-align:right">
          <div class="pill big {badge_cls}">综合结论：{esc(ov_lbl)}</div>
          <div class="mono muted" style="margin-top:5px">凭证号：{esc(report["certificate_id"])}</div>
        </div>
      </header>

      <div class="meta-grid">
        <div class="meta-item"><span>监测对象 / 数据集</span><strong class="mono">{esc(report["scope_name"])}</strong></div>
        <div class="meta-item"><span>执行规则集</span><strong>{esc(report["profile"]["name"])}</strong></div>
        <div class="meta-item"><span>核验工单模式</span><strong class="mono">{esc(report["audit_mode"])}</strong></div>
        <div class="meta-item"><span>有效观测窗口</span><strong class="mono">{integ.get("elapsed_s", 0)}s · {integ.get("total_frames", 0)} 帧 ({integ.get("effective_fps", 0)} FPS)</strong></div>
      </div>

      <section>
        <div class="sec-head"><h2>三方裁定视图（同一份物理证据 · 按权责输出确定性结论）</h2></div>
        <div class="roles-grid">{''.join(cards_html)}</div>
      </section>

      <section class="section">
        <div class="sec-head"><h2>前置 5 项数据可信度与防作弊门禁</h2></div>
        <table>
          <thead><tr><th>门禁编号</th><th>校验项目</th><th>状态</th><th>标准门槛</th><th>实测指标</th><th>说明</th></tr></thead>
          <tbody>{''.join(gate_rows)}</tbody>
        </table>
      </section>

      {''.join(pillar_blocks)}
      {dm_html}
      {kf_html}

      <div class="boundary-box">
        <strong>物理可判定边界与三方协同声明（杜绝过拟合与误判）</strong>
        <ul>{bounds_li}</ul>
      </div>

      <footer class="doc-foot mono">
        <span>算法引擎：{esc(report["engine_version"])}</span>
        <span>证据链 SHA-256：{esc(report["audit_fingerprint_sha256"])}</span>
        <span>原始帧流摘要：{esc(str(integ.get("stream_digest_sha256", ""))[:24])}…</span>
      </footer>
    </div>
  </div>
</body>
</html>"""
