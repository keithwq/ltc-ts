"""ONNX-backed thermal scene detector: person/bed/background separation + learned instance splitting."""

from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..protocol import HEIGHT, WIDTH
from .config import AnalyticsConfig
from .detector import (
    Detection,
    _compute_orientation_deg,
    binary_dilate_3x3,
    connected_components_rle,
    gaussian_smooth_5x5,
    max_filter_2d,
)
from .ml_features import ThermalFeatureExtractor
from .ml_runtime import DEFAULT_SCENE_MODEL_PATH, load_ort_session
from .person_matte import fill_binary_holes

_TOTAL_PIXELS = float(HEIGHT * WIDTH)


def _softmax_3ch(logits: np.ndarray) -> np.ndarray:
    """Compute channel-wise softmax on (3, H, W) float32 logits."""
    d = np.subtract(logits, np.max(logits, axis=0, keepdims=True), dtype=np.float32)
    np.maximum(d, -40.0, out=d)
    np.exp(d, out=d)
    s = d.sum(axis=0, keepdims=True)
    np.maximum(s, 1e-6, out=s)
    d /= s
    return d


def _softmax_bed_person(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast 3-ch softmax returning only (bed_prob, person_prob) without dividing bg channel."""
    m = np.maximum(logits[0], logits[1])
    np.maximum(m, logits[2], out=m)
    e0 = np.subtract(logits[0], m, dtype=np.float32)
    e1 = np.subtract(logits[1], m, dtype=np.float32)
    e2 = np.subtract(logits[2], m, dtype=np.float32)
    np.maximum(e0, -40.0, out=e0)
    np.maximum(e1, -40.0, out=e1)
    np.maximum(e2, -40.0, out=e2)
    np.exp(e0, out=e0)
    np.exp(e1, out=e1)
    np.exp(e2, out=e2)
    denom = e0
    denom += e1
    denom += e2
    np.maximum(denom, 1e-6, out=denom)
    np.divide(e1, denom, out=e1)
    np.divide(e2, denom, out=e2)
    return e1, e2


def _sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.negative(x, dtype=np.float32)
    np.clip(z, -30.0, 30.0, out=z)
    np.exp(z, out=z)
    z += 1.0
    np.divide(1.0, z, out=z)
    return z


def _encode_separation_summary(
    person_mask: np.ndarray,
    bed_mask: np.ndarray,
) -> dict[str, Any]:
    """Build compact person/bed separation telemetry + 40x30 base64 tri-value mask."""
    p_px = int(person_mask.sum())
    b_px = int(bed_mask.sum())
    bed_bbox: list[int] | None = None
    if b_px > 0:
        bys = np.flatnonzero(bed_mask.any(axis=1))
        bxs = np.flatnonzero(bed_mask.any(axis=0))
        bed_bbox = [int(bxs[0]), int(bys[0]), int(bxs[-1]), int(bys[-1])]

    # Subsample 4x4 -> (30, 40) uint8 tri-value map: 0=bg, 1=bed, 2=person
    p_sub = person_mask[1::4, 1::4] | person_mask[2::4, 2::4]
    b_sub = (bed_mask[1::4, 1::4] | bed_mask[2::4, 2::4]) & (~p_sub)
    tri = np.zeros((HEIGHT // 4, WIDTH // 4), dtype=np.uint8)
    tri[b_sub] = 1
    tri[p_sub] = 2
    b64 = base64.b64encode(tri.tobytes()).decode("ascii")
    return {
        "person_pixels": p_px,
        "bed_pixels": b_px,
        "bed_area_pct": round(100.0 * b_px / _TOTAL_PIXELS, 1),
        "bed_bbox": bed_bbox,
        "mask_w": WIDTH // 4,
        "mask_h": HEIGHT // 4,
        "mask_40x30_b64": b64,
    }


class MlThermalDetector:
    """Drop-in ML detector compatible with ThermalHumanDetector state & output contracts."""

    def __init__(
        self,
        config: AnalyticsConfig,
        *,
        scene_session: Any | None = None,
        model_path: Path | None = None,
    ) -> None:
        self.cfg = config
        self.features = ThermalFeatureExtractor(config)
        self._injected_session = scene_session
        self._model_path = DEFAULT_SCENE_MODEL_PATH if model_path is None else Path(model_path)
        self._cached_sess_id: int | None = None
        self._cached_input_name: str = ""

        # Exposed attributes matching ThermalHumanDetector + ML separation maps
        self.bg: np.ndarray | None = None
        self.last_t_med: np.ndarray | None = None
        self.last_ambient_c: float = 20.0
        self.last_frame_diff: np.ndarray | None = None
        self.last_confirmed_human_mask: np.ndarray | None = None
        self.last_fg_pixel_count: int = 0
        self.last_rejected_contour_count: int = 0
        self.last_estimated_noise_c: float = 0.0
        self.last_sw_denoise_active: bool = False
        self.last_camera_handling: bool = False
        self.static_hot_age: np.ndarray = np.zeros((HEIGHT, WIDTH), dtype=np.float32)

        self.last_person_prob_map: np.ndarray | None = None
        self.last_bed_prob_map: np.ndarray | None = None
        self.last_bed_mask: np.ndarray | None = None
        self.last_scene_separation: dict[str, Any] | None = None

    def _get_session(self) -> Any | None:
        if self._injected_session is not None:
            return self._injected_session
        return load_ort_session(self._model_path)

    def reset(self) -> None:
        self.features.reset()
        self.bg = None
        self.last_t_med = None
        self.last_ambient_c = 20.0
        self.last_frame_diff = None
        self.last_confirmed_human_mask = None
        self.last_fg_pixel_count = 0
        self.last_rejected_contour_count = 0
        self.last_estimated_noise_c = 0.0
        self.last_sw_denoise_active = False
        self.last_camera_handling = False
        self.static_hot_age = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        self.last_person_prob_map = None
        self.last_bed_prob_map = None
        self.last_bed_mask = None
        self.last_scene_separation = None

    def update_config(self, config: AnalyticsConfig) -> None:
        self.cfg = config
        self.features.update_config(config)

    def _sync_frontend_stats(self) -> None:
        self.bg = self.features.bg
        self.last_t_med = self.features.last_t_med
        self.last_ambient_c = self.features.last_ambient_c
        self.last_frame_diff = self.features.last_frame_diff
        self.last_estimated_noise_c = self.features.last_estimated_noise_c
        self.last_sw_denoise_active = self.features.last_sw_denoise_active
        self.last_camera_handling = self.features.last_camera_handling
        self.static_hot_age = self.features.static_hot_age

    def detect(self, temp_c: np.ndarray, dt_s: float = 0.2) -> list[Detection]:
        """Run 6-ch extraction + ThermalSceneNet ONNX inference + instance decoding."""
        pkt = self.features.extract(temp_c, dt_s=dt_s)
        self._sync_frontend_stats()

        empty_mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
        if pkt.camera_handling:
            self.last_confirmed_human_mask = empty_mask
            self.last_fg_pixel_count = 0
            self.last_rejected_contour_count = 0
            self.last_person_prob_map = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
            self.last_bed_prob_map = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
            self.last_bed_mask = empty_mask
            self.last_scene_separation = _encode_separation_summary(empty_mask, empty_mask)
            return []

        sess = self._get_session()
        if sess is None:
            raise RuntimeError("ThermalSceneNet ONNX session unavailable")

        sid = id(sess)
        if sid != self._cached_sess_id:
            self._cached_input_name = sess.get_inputs()[0].name
            self._cached_sess_id = sid
        outputs = sess.run(None, {self._cached_input_name: pkt.tensor[None, ...]})
        sem_logits, center_logits, offset_map = outputs[0], outputs[1], outputs[2]

        bed_prob, person_prob = _softmax_bed_person(sem_logits[0])

        bg_ref = self.features.bg if self.features.bg is not None else pkt.t_med
        has_contrast = (pkt.t_med - pkt.t_amb >= 2.1) & (pkt.t_med - bg_ref >= 1.1)
        strong_hot_person = (person_prob >= 0.78) & (pkt.t_med - pkt.t_amb >= 1.8)
        person_cand = (
            ((person_prob >= self.cfg.ml_person_thresh) & has_contrast) | strong_hot_person
        ) & (person_prob >= bed_prob) & (pkt.t_med <= self.cfg.human_temp_max_c)
        if pkt.bed_mask is not None:
            bed_plausible = pkt.bed_mask | ((bed_prob >= 0.72) & (pkt.t_med - pkt.t_amb >= 1.5))
        else:
            bed_plausible = (pkt.t_med - pkt.t_amb >= 1.2) | (self.features.bed_memory >= 0.25) | (bed_prob >= 0.72)
        bed_mask = (bed_prob >= self.cfg.ml_bed_thresh) & (~person_cand) & bed_plausible

        # Strip tiny isolated <8 px noise speckles and scan RLE only over the active foreground box
        comp_labels = np.zeros((HEIGHT, WIDTH), dtype=np.int32)
        person_clean = np.zeros((HEIGHT, WIDTH), dtype=bool)
        n_comp = 0
        if person_cand.any():
            ry = np.flatnonzero(person_cand.any(axis=1))
            rx = np.flatnonzero(person_cand.any(axis=0))
            py0, py1 = int(ry[0]), int(ry[-1]) + 1
            px0, px1 = int(rx[0]), int(rx[-1]) + 1
            sub_labels, n_raw = connected_components_rle(person_cand[py0:py1, px0:px1])
            min_frag = max(6, min(10, self.cfg.min_blob_area // 3))
            if n_raw > 0:
                counts = np.bincount(sub_labels.ravel())
                keep_ids = np.where(counts >= min_frag)[0]
                keep_ids = keep_ids[keep_ids > 0]
                if len(keep_ids) > 0:
                    lut = np.zeros(n_raw + 1, dtype=np.int32)
                    lut[keep_ids] = np.arange(1, len(keep_ids) + 1, dtype=np.int32)
                    mapped = lut[sub_labels]
                    comp_labels[py0:py1, px0:px1] = mapped
                    person_clean[py0:py1, px0:px1] = mapped > 0
                    n_comp = int(len(keep_ids))

        if bed_mask.any():
            bed_d1 = binary_dilate_3x3(bed_mask)
            bed_d2 = binary_dilate_3x3(bed_d1)
            # Fast interior hole fill at 40x30 (<0.15ms) so centered lying patients keep high ml_bed_overlap
            bed_sub = bed_d1[0::4, 0::4] | bed_d1[1::4, 1::4] | bed_d1[2::4, 2::4] | bed_d1[3::4, 3::4]
            filled_sub = fill_binary_holes(bed_sub)
            bed_support = bed_d2 | np.repeat(np.repeat(filled_sub, 4, axis=0), 4, axis=1)
        else:
            bed_support = bed_mask

        if n_comp > 0:
            center_prob = _sigmoid(center_logits[0, 0])
            head_prob = _sigmoid(center_logits[0, 1])
            detections, confirmed_mask, rejected_cnt = self._decode_instances(
                person_clean=person_clean,
                comp_labels=comp_labels,
                n_comp=n_comp,
                person_prob=person_prob,
                bed_support=bed_support,
                center_prob=center_prob,
                head_prob=head_prob,
                offset_map=offset_map[0],
                t_med=pkt.t_med,
                t_amb=pkt.t_amb,
                frame_diff=pkt.frame_diff,
                signed_diff=pkt.signed_diff,
                bed_roi_mask=pkt.bed_mask,
            )
        else:
            detections = []
            confirmed_mask = empty_mask
            rejected_cnt = 0

        self.last_person_prob_map = person_prob
        self.last_bed_prob_map = bed_prob
        self.last_bed_mask = bed_mask
        self.last_confirmed_human_mask = confirmed_mask
        self.last_fg_pixel_count = int(confirmed_mask.sum())
        self.last_rejected_contour_count = rejected_cnt
        self.last_scene_separation = _encode_separation_summary(confirmed_mask, bed_mask)

        self.features.update_state(pkt, person_prob, bed_prob, dt_s=pkt.dt_s, bed_support=bed_support)
        self.bg = self.features.bg
        return detections

    def _decode_instances(
        self,
        *,
        person_clean: np.ndarray,
        comp_labels: np.ndarray,
        n_comp: int,
        person_prob: np.ndarray,
        bed_support: np.ndarray,
        center_prob: np.ndarray,
        head_prob: np.ndarray,
        offset_map: np.ndarray,
        t_med: np.ndarray,
        t_amb: float,
        frame_diff: np.ndarray,
        signed_diff: np.ndarray,
        bed_roi_mask: np.ndarray | None,
    ) -> tuple[list[Detection], np.ndarray, int]:
        confirmed_mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
        if not person_clean.any() or n_comp <= 0:
            return [], confirmed_mask, 0

        t_smooth: np.ndarray | None = None

        # Pre-index foreground pixels grouped by component ID (skip sort/unique on single component)
        pys, pxs = np.nonzero(person_clean)
        if n_comp == 1:
            pys_s, pxs_s = pys, pxs
            uniq_cids = (int(comp_labels[pys[0], pxs[0]]),)
            start_idx = (0,)
            comp_counts = (len(pys),)
        else:
            pcids = comp_labels[pys, pxs]
            order_pix = np.argsort(pcids, kind="mergesort")
            pys_s = pys[order_pix]
            pxs_s = pxs[order_pix]
            pcids_s = pcids[order_pix]
            uniq_cids, start_idx, comp_counts = np.unique(pcids_s, return_index=True, return_counts=True)

        # 1. Extract center peaks via 5x5 NMS on tight 60x80 foreground region
        person_half = (
            person_clean[0::2, 0::2]
            | person_clean[1::2, 0::2]
            | person_clean[0::2, 1::2]
            | person_clean[1::2, 1::2]
        )
        hh_c, hw_c = center_prob.shape
        hy_h = np.flatnonzero(person_half.any(axis=1))
        hx_h = np.flatnonzero(person_half.any(axis=0))
        ry0 = max(0, int(hy_h[0]) - 1)
        ry1 = min(hh_c, int(hy_h[-1]) + 2)
        rx0 = max(0, int(hx_h[0]) - 1)
        rx1 = min(hw_c, int(hx_h[-1]) + 2)
        sub_half_sup = binary_dilate_3x3(person_half[ry0:ry1, rx0:rx1])
        cy0_p = max(0, ry0 - 2)
        cy1_p = min(hh_c, ry1 + 2)
        cx0_p = max(0, rx0 - 2)
        cx1_p = min(hw_c, rx1 + 2)
        sub_c = center_prob[ry0:ry1, rx0:rx1]
        sub_lmax = max_filter_2d(center_prob[cy0_p:cy1_p, cx0_p:cx1_p], radius=2)[
            ry0 - cy0_p : ry1 - cy0_p,
            rx0 - cx0_p : rx1 - cx0_p,
        ]
        sub_cy, sub_cx = np.where(
            (sub_c >= self.cfg.ml_center_thresh)
            & (sub_c >= sub_lmax - 1e-6)
            & sub_half_sup
        )
        cy_idx = sub_cy + ry0
        cx_idx = sub_cx + rx0
        comp_centers: dict[int, list[tuple[float, float, float]]] = {}
        if len(cy_idx) > 0:
            scores = center_prob[cy_idx, cx_idx]
            order = np.argsort(-scores)
            min_sep_sq = 14.0 * 14.0
            secondary_min_score = max(self.cfg.ml_center_thresh + 0.08, 0.45)

            for idx in order:
                hx_i = int(cx_idx[idx])
                hy_i = int(cy_idx[idx])
                fx = float(hx_i) * 2.0 + 0.5
                fy = float(hy_i) * 2.0 + 0.5
                sc = float(scores[idx])

                # Map half-res peak to its connected component (check 2x2 neighborhood fallback)
                cid = int(comp_labels[min(HEIGHT - 1, hy_i * 2), min(WIDTH - 1, hx_i * 2)])
                if cid == 0:
                    patch = comp_labels[max(0, hy_i * 2 - 1) : min(HEIGHT, hy_i * 2 + 3), max(0, hx_i * 2 - 1) : min(WIDTH, hx_i * 2 + 3)]
                    nz = patch[patch > 0]
                    cid = int(nz[0]) if nz.size > 0 else 0
                if cid <= 0:
                    continue

                existing = comp_centers.setdefault(cid, [])
                if existing:
                    if sc < secondary_min_score:
                        continue
                    if any((fx - px) ** 2 + (fy - py) ** 2 < min_sep_sq for px, py, _ in existing):
                        continue
                    # Require a true heatmap valley between existing peak and new peak to avoid self-splitting
                    has_valley = True
                    for px, py, psc in existing:
                        mid_min = min(sc, psc)
                        for t in (0.25, 0.40, 0.50, 0.60, 0.75):
                            mx = int(max(0, min(hw_c - 1, round((px + (fx - px) * t) * 0.5))))
                            my = int(max(0, min(hh_c - 1, round((py + (fy - py) * t) * 0.5))))
                            val = float(center_prob[my, mx])
                            if val < mid_min:
                                mid_min = val
                        if mid_min > 0.68 * min(sc, psc):
                            has_valley = False
                            break
                    if not has_valley:
                        continue
                if len(existing) < 4:
                    existing.append((fx, fy, sc))

        # 2. Per-component pixel ownership & fallback centers + component-constrained offset voting
        hy_all = np.clip(pys_s // 2, 0, offset_map.shape[1] - 1)
        hx_all = np.clip(pxs_s // 2, 0, offset_map.shape[2] - 1)
        vote_x_all = pxs_s.astype(np.float32) + offset_map[0, hy_all, hx_all] * 40.0
        vote_y_all = pys_s.astype(np.float32) + offset_map[1, hy_all, hx_all] * 40.0

        raw_instances: list[dict[str, Any]] = []
        split_cids: set[int] = set()
        max_assign_d2 = 55.0 * 55.0

        for pos_i, cid_val in enumerate(uniq_cids):
            cid = int(cid_val)
            c_area = int(comp_counts[pos_i])
            if c_area < self.cfg.min_blob_area:
                continue
            s0 = int(start_idx[pos_i])
            s1 = s0 + c_area
            c_ys = pys_s[s0:s1]
            c_xs = pxs_s[s0:s1]

            c_list = comp_centers.get(cid, [])
            if not c_list:
                w = np.maximum(0.2, t_med[c_ys, c_xs] - t_amb)
                w_sum = float(w.sum())
                c_list = [(float(np.dot(c_xs, w) / w_sum), float(np.dot(c_ys, w) / w_sum), 0.5)]

            if len(c_list) == 1:
                inst_slices = [(c_ys, c_xs, c_list[0])]
            else:
                split_cids.add(cid)
                vx_c = vote_x_all[s0:s1]
                vy_c = vote_y_all[s0:s1]
                dist_sq = np.empty((len(c_list), c_area), dtype=np.float32)
                for k, (cx_k, cy_k, _) in enumerate(c_list):
                    dist_sq[k] = (vx_c - cx_k) ** 2 + (vy_c - cy_k) ** 2
                nearest_k = np.argmin(dist_sq, axis=0)
                min_d2 = dist_sq[nearest_k, np.arange(c_area)]
                inst_slices = []
                for k in range(len(c_list)):
                    sel = (nearest_k == k) & (min_d2 <= max_assign_d2)
                    if sel.any():
                        inst_slices.append((c_ys[sel], c_xs[sel], c_list[k]))
                if len(inst_slices) > 1:
                    hh_h, hw_h = head_prob.shape
                    sub_max_ts: list[float] = []
                    sub_max_heads: list[float] = []
                    for s_ys, s_xs, _ in inst_slices:
                        sub_max_ts.append(float(t_med[s_ys, s_xs].max()))
                        sub_max_heads.append(
                            float(
                                head_prob[
                                    np.clip(s_ys // 2, 0, hh_h - 1),
                                    np.clip(s_xs // 2, 0, hw_h - 1),
                                ].max()
                            )
                        )
                    primary_idx = max(
                        range(len(inst_slices)),
                        key=lambda idx_s: (sub_max_heads[idx_s] >= 0.45, sub_max_ts[idx_s]),
                    )
                    primary_max_t = sub_max_ts[primary_idx]
                    valid: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]] = []
                    cool_frags: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]] = []
                    cool_abs_cut = max(25.2, t_amb + 8.5)
                    cool_halo_cut = max(25.0, t_amb + 8.2)
                    for idx_s, item_s in enumerate(inst_slices):
                        if idx_s == primary_idx:
                            valid.append(item_s)
                        elif (
                            sub_max_heads[idx_s] < 0.28
                            and (sub_max_ts[idx_s] < cool_abs_cut or sub_max_ts[idx_s] <= primary_max_t - 3.5)
                        ) or (
                            sub_max_heads[idx_s] < 0.45
                            and (
                                sub_max_ts[idx_s] < self.cfg.human_temp_min_c
                                or (sub_max_ts[idx_s] < cool_halo_cut and sub_max_ts[idx_s] <= primary_max_t - 3.5)
                            )
                        ):
                            cool_frags.append(item_s)
                        else:
                            valid.append(item_s)
                    if cool_frags:
                        if len(valid) == 1:
                            inst_slices = [(c_ys, c_xs, valid[0][2])]
                            split_cids.discard(cid)
                        else:
                            merged_valid = [([item_v[0]], [item_v[1]], item_v[2]) for item_v in valid]
                            for f_ys, f_xs, (fx_c, fy_c, _) in cool_frags:
                                best_v = min(
                                    range(len(merged_valid)),
                                    key=lambda iv: (merged_valid[iv][2][0] - fx_c) ** 2 + (merged_valid[iv][2][1] - fy_c) ** 2,
                                )
                                merged_valid[best_v][0].append(f_ys)
                                merged_valid[best_v][1].append(f_xs)
                            inst_slices = [
                                (np.concatenate(ys_parts), np.concatenate(xs_parts), c_info)
                                for ys_parts, xs_parts, c_info in merged_valid
                            ]

            has_bed_support = bool(bed_support.any())
            for i_ys, i_xs, (cx_k, cy_k, c_sc) in inst_slices:
                area_i = len(i_xs)
                temps_k = t_med[i_ys, i_xs]
                bed_ov_i = float(bed_roi_mask[i_ys, i_xs].sum() / area_i) if bed_roi_mask is not None else 0.0
                bed_con_i = float(bed_support[i_ys, i_xs].sum() / area_i) if has_bed_support else 0.0
                mem_m_i = float(self.features.bed_memory[i_ys, i_xs].mean())
                ml_bed_i = float(np.clip(0.65 * bed_con_i + 0.35 * mem_m_i, 0.0, 1.0))
                raw_instances.append(
                    {
                        "ys": i_ys,
                        "xs": i_xs,
                        "area": area_i,
                        "x0": int(i_xs.min()),
                        "y0": int(i_ys.min()),
                        "x1": int(i_xs.max()),
                        "y1": int(i_ys.max()),
                        "cx": float(i_xs.mean()),
                        "cy": float(i_ys.mean()),
                        "max_t": float(temps_k.max()),
                        "center_score": c_sc,
                        "bed_ov": bed_ov_i,
                        "ml_bed_ov": ml_bed_i,
                        "mem_mean": mem_m_i,
                        "eff_bed_ov": max(bed_ov_i, ml_bed_i),
                        "cid": cid,
                    }
                )

        if not raw_instances:
            return [], confirmed_mask, 0

        # Merge detached limb fragments (e.g., exposed hand/foot outside quilt inside bed) into parent body
        if len(raw_instances) >= 2:
            raw_instances.sort(key=lambda r: r["area"], reverse=True)
            merged_items: list[tuple[np.ndarray, np.ndarray, int, float | None, float | None, float | None]] = []
            absorbed = [False] * len(raw_instances)
            for idx_b, big in enumerate(raw_instances):
                if absorbed[idx_b]:
                    continue
                extra_ys: list[np.ndarray] = []
                extra_xs: list[np.ndarray] = []
                if big["area"] >= 240:
                    for idx_s in range(idx_b + 1, len(raw_instances)):
                        if absorbed[idx_s]:
                            continue
                        sm = raw_instances[idx_s]
                        if sm["area"] >= 180 or big["area"] < sm["area"] * 2.2:
                            continue
                        gap_x = max(0, max(sm["x0"] - big["x1"], big["x0"] - sm["x1"]))
                        gap_y = max(0, max(sm["y0"] - big["y1"], big["y0"] - sm["y1"]))
                        edge_gap = math.hypot(gap_x, gap_y)
                        cent_dist = math.hypot(sm["cx"] - big["cx"], sm["cy"] - big["cy"])
                        if edge_gap > 22.0 and cent_dist > 42.0:
                            continue
                        both_in_bed = sm["eff_bed_ov"] >= 0.45 and big["eff_bed_ov"] >= 0.45
                        cooler_limb = sm["center_score"] < 0.65 and sm["max_t"] <= big["max_t"] - 1.0
                        if both_in_bed or cooler_limb:
                            extra_ys.append(sm["ys"])
                            extra_xs.append(sm["xs"])
                            absorbed[idx_s] = True
                if extra_ys:
                    merged_ys = np.concatenate([big["ys"], *extra_ys])
                    merged_xs = np.concatenate([big["xs"], *extra_xs])
                    merged_items.append((merged_ys, merged_xs, big["cid"], None, None, None))
                else:
                    merged_items.append((big["ys"], big["xs"], big["cid"], big["bed_ov"], big["ml_bed_ov"], big["mem_mean"]))
        else:
            r0 = raw_instances[0]
            merged_items = [(r0["ys"], r0["xs"], r0["cid"], r0["bed_ov"], r0["ml_bed_ov"], r0["mem_mean"])]

        detections: list[Detection] = []
        rejected_cnt = 0
        for i_ys, i_xs, cid, pre_bed_ov, pre_ml_ov, pre_mem_m in merged_items:
            area = len(i_xs)
            if area < self.cfg.min_blob_area or area > self.cfg.max_blob_area:
                continue

            x0, x1 = int(i_xs.min()), int(i_xs.max())
            y0, y1 = int(i_ys.min()), int(i_ys.max())
            bw = max(1, x1 - x0 + 1)
            bh = max(1, y1 - y0 + 1)

            temps = t_med[i_ys, i_xs]
            max_t = float(temps.max())
            p95_t = float(np.percentile(temps, 95))
            mean_t = float(temps.mean())

            bed_ov = pre_bed_ov if pre_bed_ov is not None else (float(bed_roi_mask[i_ys, i_xs].sum() / area) if bed_roi_mask is not None else 0.0)
            if pre_ml_ov is not None and pre_mem_m is not None:
                ml_bed_ov = pre_ml_ov
                mem_mean = pre_mem_m
            else:
                bed_contact = float(bed_support[i_ys, i_xs].sum() / area) if has_bed_support else 0.0
                mem_mean = float(self.features.bed_memory[i_ys, i_xs].mean())
                ml_bed_ov = float(np.clip(0.65 * bed_contact + 0.35 * mem_mean, 0.0, 1.0))

            # Reject cooling empty mattress imprints: lukewarm static or cooling bed warmth without living head heat
            mean_diff = float(frame_diff[i_ys, i_xs].mean())
            s_diffs = signed_diff[i_ys, i_xs]
            mean_signed_diff = float(s_diffs.mean())
            mean_pos_diff = float(np.maximum(s_diffs, 0.0).mean())
            is_static_or_cooling = (mean_diff < 0.45) or (mean_signed_diff <= -0.20 and mean_pos_diff < 0.25)
            in_bed_like = (bed_ov >= 0.50) or (ml_bed_ov >= 0.50)
            if in_bed_like and is_static_or_cooling and (
                (max_t < max(23.8, t_amb + 6.5))
                or (max_t < max(26.2, t_amb + 7.5) and p95_t < max(24.8, t_amb + 5.8) and mem_mean >= 0.40)
            ):
                rejected_cnt += 1
                continue

            weights = np.maximum(0.2, temps - t_amb)
            w_sum = float(weights.sum())
            cx = float(np.dot(i_xs, weights) / w_sum)
            cy = float(np.dot(i_ys, weights) / w_sum)

            # Head peak from learned head heatmap inside instance mask, fallback to smooth thermal peak
            h_scores = head_prob[np.clip(i_ys // 2, 0, head_prob.shape[0] - 1), np.clip(i_xs // 2, 0, head_prob.shape[1] - 1)]
            best_h = int(np.argmax(h_scores))
            if float(h_scores[best_h]) >= 0.25:
                head_x = float((i_xs[best_h] // 2) * 2.0 + 0.5)
                head_y = float((i_ys[best_h] // 2) * 2.0 + 0.5)
            else:
                if t_smooth is None:
                    t_smooth = gaussian_smooth_5x5(gaussian_smooth_5x5(t_med))
                sm_vals = t_smooth[i_ys, i_xs]
                best_all = int(np.argmax(sm_vals))
                if self.cfg.mount_mode == "side_angled":
                    top_cut = y0 + bh * 0.58
                    upper_idx = np.where(i_ys <= top_cut)[0]
                    if len(upper_idx) > 0:
                        best_up = int(upper_idx[int(np.argmax(sm_vals[upper_idx]))])
                        if sm_vals[best_up] >= sm_vals[best_all] - 1.2:
                            best_all = best_up
                head_x = float(i_xs[best_all])
                head_y = float(i_ys[best_all])

            prob_score = float(person_prob[i_ys, i_xs].mean())
            contrast_score = min(1.0, max(0.0, (p95_t - t_amb - 2.0) / 10.0))
            conf = float(np.clip(0.60 * prob_score + 0.40 * contrast_score, 0.15, 0.99))
            contour_score = float(np.clip(prob_score, 0.2, 1.0))
            is_split = bool(cid in split_cids)

            detections.append(
                Detection(
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    cx=cx,
                    cy=cy,
                    head_x=head_x,
                    head_y=head_y,
                    area=area,
                    max_temp_c=max_t,
                    p95_temp_c=p95_t,
                    mean_temp_c=mean_t,
                    aspect_ratio=bw / float(bh),
                    orientation_deg=_compute_orientation_deg(i_ys, i_xs),
                    bed_overlap=bed_ov,
                    confidence=conf,
                    contour_score=contour_score,
                    is_split=is_split,
                    ml_bed_overlap=ml_bed_ov,
                )
            )
            confirmed_mask[i_ys, i_xs] = True

        detections.sort(key=lambda d: (d.cx, d.cy))
        return detections, confirmed_mask, rejected_cnt
