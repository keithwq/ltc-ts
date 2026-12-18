# 床区自动标定与斜床精修方案设计文档（方案 A）

- **日期**：2026-12-16
- **状态**：已获用户审批（聚焦公司内部算法校验与设备调试，监护/客户端交付独立工作区）
- **适用范围**：`ts` 内部调试台（MI1602 160×120 热成像 + K-6011-M 雷达设备联调、离线/OSS 回放算法校验、CLI 体检工具）。面向外部的监护端与客户端交互不在本仓库范围内，交由独立工作区承接。

---

## 1. 背景与意图（Intent & Why）

在 MI1602 热成像长护险监管系统中，床区（`BedROI`）不是可有可无的装饰框，而是同时承担 5 项核心算法的物理锚点：
1. **跌倒卧床豁免**（[behavior.py](../../../src/thermal_kit/analytics/behavior.py)）：防止翻身/卧床被误报为地面跌倒（12/16 实测中，补标床区后跌倒误报从 5 次降至 0 次）。
2. **盖被久卧保护**（[detector.py](../../../src/thermal_kit/analytics/detector.py)）：床区内放宽盖被体温阈值、锁死背景吞噬上限，并将伸出被外的单手并回本人轮廓。
3. **角色锁定与长护险“三假”核验**（[behavior.py](../../../src/thermal_kit/analytics/behavior.py)、[compliance.py](../../../src/thermal_kit/analytics/compliance.py)）：区分被照护人与护理员/评估员，解锁在离床与床边照护条款。
4. **热像 × K6 毫米波雷达活体对账**（[fusion.py](../../../src/thermal_kit/analytics/fusion.py)）：支撑非活体热源作弊识别与厚被雷达兜底。
5. **装机视场几何验收**（[install_check.py](../../../src/thermal_kit/analytics/install_check.py)）：校验床区占画幅 `8% ~ 85%`，反向发现装机过远或俯角过陡。

**核心痛点**：
* 红外热成像在空床且室温平衡时几乎看不到床架边界，人工在实时画面上“凭感觉拉矩形框”既费力又易偏；
* 实际装机与公司内部测试中，床位常呈**斜角/透视梯形**，前端当前仅支持鼠标一次性拖拽水平矩形且松手即保存，既无法贴合斜床，也不能拖动角点微调，还不兼容触屏；
* 后端 [config.py](../../../src/thermal_kit/analytics/config.py) 已预留 `BedROI.polygon`，但 `BedROI.area` 仍按外接矩形算，且前端完全未接入多边形渲染、保存比对与交互编辑；
* 界面对“为什么要标床”解释不足，装维人员和测试人员都缺乏直觉反馈。

**设计目标**：服务于**公司内部算法校验与设备调试**，把床区标定从“每次手画水平矩形/手敲坐标”升级为**“自动识别斜床四边形 + 极简确认/四角微调”**，覆盖**设备实时联调（含 30s 硬件双模自检）**、**Web 回放调试**与**CLI 批量体检**三条内部研发链路；同时保持核心算法模块 `bed_calibrator.py` 独立纯净，便于后续新工作区的监护/客户端项目直接复用。

---

## 2. 目标、非目标与反目标（Goals / Non-Goals / Anti-Goals）

### 2.1 目标（Goals）
1. **设备联调免从零画框（直播短测 + 30s 硬件自检联动）**：
   * **Web 实时调试**：提供「15 秒躺测自动标床」入口，支持在**未接 K6 雷达**的工位/暗室测试环境下仅凭单人静卧热轮廓自动拟合床区；
   * **30s 硬件双模自检联动**（`install_check.py`）：调试机位与 K6 雷达对齐时无需先手画床框，受检者躺下启动自检即可同步拟合 4 点斜床多边形并校核 `C2`（8%~85% 真实面积占比）与 `C3`/`C4`，便于快速定位雷达超距/偏角问题。
2. **算法校验一键自动识别（Web 回放 + CLI 体检）**：
   * **Web 回放 / OSS 归档调试**：提供一键「自动识别」按钮，快速抽样扫描当前 `.bin` 数据集（< 1 秒），自动拟合斜床四边形并叠加预览；
   * **CLI 体检工具**：[diagnose_dataset.py](../../../scripts/diagnose_dataset.py) 与 [audit_dataset.py](../../../scripts/audit_dataset.py) 新增 `--auto-bed` 参数（及可选 `--save-bed-roi`），批量验证真实样本与仿真场景时无需手敲像素坐标。
3. **真实多边形面积与极简精修（防信息过载）**：
   * 修复 `BedROI.area` 为真实多边形像素面积；
   * Web 调试台支持斜床 4 点渲染、4 顶点拖拽、整体平移、显式确认保存，且严格控制信息密度（不新增顶部按钮、非编辑态极简标签、编辑条单行收敛）。
4. **纯 NumPy 零新增重型依赖、算法与界面解耦**：核心拟合逻辑全部封装在独立模块 `bed_calibrator.py`，方便后续监护/客户端新工作区直接复用。

### 2.2 非目标（Non-Goals）
* **不做面向终端/现场的监护端 UI、客户端安装向导或移动端装维 SOP 流程**（交由独立的新工作区项目实现）。
* **不做长期无人值守后台静默自学习与挪床移位自动重写**（本轮仅在 `BedROI` 预留 `source` 字段）。
* **不做单帧冷空床深度学习语义分割**。
* **不改动核心人体检测器、追踪器、跌倒判定与三假业务阈值**。

### 2.3 反目标（Anti-Goals）
* **绝不静默覆盖已保存的人工/确认床区**：Web 侧任何自动识别结果均先以预览草稿呈现，须用户显式点击「确认采用/保存」才写入 `analytics_configs.json`（CLI `--auto-bed` 仅作用于当次分析，除非显式传 `--save-bed-roi`）。
* **绝不把站立走动、护理员床边活动、手持装机贴脸帧或静态热源学成床区**。
* **绝不在无卧床证据时硬猜假床框**：若整段录像空房或仅有站立行走，必须诚实返回 `INSUFFICIENT_DATA` 与原因提示。
* **绝不破坏既有配置文件兼容性**：旧 `analytics_configs.json` 中只有 `{x0, y0, x1, y1}` 的条目必须 100% 正常读写。

---

## 3. 工程约束（Constraints）

* **分辨率与坐标系**：所有 `BedROI` 坐标与多边形顶点均以传感器原始坐标 `160 × 120`（`x ∈ [0, 159], y ∈ [0, 119]`）存储；前端通过 `sensorToDisplay` / `eventToSensorCoord` 兼容任意画面旋转（`0°/90°/180°/270°`）与水平镜像（`flipH`）。
* **依赖与兼容**：仅使用 `numpy` 及 Python 标准库，保持 Python 3.11+ 语法兼容（f-string 等），不新增第三方 pip 依赖。
* **性能预算**：
  * 实时单帧累加耗时 `< 0.5 ms/帧`（不拖慢现有 ~3–4 ms/帧流水线）；
  * 离线/回放一键自动识别（抽样最多 200 帧）总耗时 `< 1.0 s`，在 `asyncio` 线程池（`run_in_executor`）执行，不阻塞事件循环。
* **现有基础**：基于当前工作树已有的 `BedROI.polygon`、`build_mask()`、`distance_to_point()`（[config.py](../../../src/thermal_kit/analytics/config.py)）与 `--bed-poly`（[diagnose_dataset.py](../../../scripts/diagnose_dataset.py)）演进，现有全部单元测试须继续通过。

---

## 4. 方案对比与决策（Approaches）

在讨论阶段评估并筛选了 3 条主要路线（已提前排除不可行的“单帧空床神经网络识别”）：

| 方案 | 核心机制 | 主要权衡 | 结论 |
| :--- | :--- | :--- | :--- |
| **方案 A（已选定）** | 统一纯 NumPy 自动拟合引擎：装机 30s 自检顺带拟合 + 内部测试实时/回放/CLI 一键热迹识别 + 前端 4 点微调兜底 | 覆盖装机与内测两大场景，零重型依赖、防误学边界清晰；装机需人躺 15~30s（与原自检重合，几乎零额外成本） | **选定** |
| **方案 B** | 方案 A + 后台无人值守长期自学习与挪床移位告警 | 适合大批量家庭长期运维，但需持久化热图状态与严格防倒地污染隔离，对短时内测收益低、首期复杂度高 | 后续演进（本轮预留 `source` 字段） |
| **方案 C** | 基于安装规范的透视梯形模板 + 单击定位 | 空床单帧 3 秒可出初框，但安装视角或测试架设一偏就要大量手调 4 角，偏离“自动识别”目标 | 不作主方案 |

---

## 5. 系统架构与详细设计

### 5.1 数据模型升级（`src/thermal_kit/analytics/config.py`）

1. **`BedROI` 字段扩展**：
   ```python
   VALID_BED_ROI_SOURCES = ("manual", "auto_install_check", "auto_live", "auto_replay")

   @dataclass
   class BedROI:
       x0: int
       y0: int
       x1: int
       y1: int
       polygon: list[tuple[int, int]] | None = None
       source: str = "manual"
   ```
   * `normalized()`：保留并校验 `source`（不在合法枚举内时回退 `"manual"`）；若含 `polygon`（顶点数 ≥ 3），将顶点钳制到 `[0, WIDTH-1] × [0, HEIGHT-1]` 并同步外接盒 `x0..y1`。
   * **`area` 属性修复**：
     * 无 `polygon` 时返回 `self.width * self.height`；
     * 有 `polygon` 时返回 `int(self.build_mask().sum())`（与 `build_mask()` 像素栅格化严格一致，可加轻量实例缓存或直接调用 `< 0.15 ms` 的向量化掩码）。
   * **`from_dict()` 退化校验**：
     * 无 `polygon` 时沿用 `width < 4 or height < 4 -> None`；
     * 有 `polygon` 时额外要求 `roi.area >= 16`（防止共线/自交退化成 0 像素面积）。
   * **`to_dict()`**：沿用 `polygon` 的稀疏序列化惯例——始终输出 `{"x0", "y0", "x1", "y1"}`，含多边形时附带 `"polygon": [[x, y], ...]`，仅当 `source != "manual"` 时附带 `"source"` 字段；`from_dict()` 在缺少 `"source"` 时默认按 `"manual"` 解析。*（设计决定：与既有 `tests_unit/test_analytics.py` 的 `to_dict()` 严格相等断言及历史 `analytics_configs.json` 保持 100% 向后兼容。）*

---

### 5.2 统一自动床区拟合引擎（新增 `src/thermal_kit/analytics/bed_calibrator.py`）

该模块是纯 NumPy 算法核心，同时服务**实时流增量采集**和**离线数据集批量扫描**。

#### 5.2.1 输出结构 `BedCalibrationResult`
```python
@dataclass
class BedCalibrationResult:
    ok: bool
    status: str                  # "READY" | "COLLECTING" | "INSUFFICIENT_DATA" | "INVALID_GEOMETRY"
    bed_roi: BedROI | None
    confidence: float            # 0.0 .. 1.0
    bed_area_pct: float          # 真实多边形占 160x120 画幅百分比
    angle_deg: float             # 拟合床主轴倾角 (-90..90, 0=水平, 90=垂直)
    radar_verified: bool         # 是否经过 K6 雷达 isBed=True 且有效心肺佐证
    eligible_frames: int         # 参与拟合的有效卧床帧数
    total_frames: int            # 观测总帧数
    rejected_multi_frames: int           # 因多人同屏被剔除的帧数
    rejected_motion_frames: int          # 因高速移动/站立走动被剔除的帧数
    rejected_radar_off_bed_frames: int   # 已校验雷达明确上报离床而被剔除的帧数
    ambiguous_clusters: bool             # 是否检出多个竞争性卧姿热区（如床+地面倒地/沙发）
    warnings: list[str]
    summary: str                         # 面向中文用户的简洁结论
```

#### 5.2.2 增量累加器 `AutoBedAccumulator`
* **构造参数**：`mount_mode: str = "side_angled"`, `source: str = "auto_live"`, `min_eligible_frames: int = 12`, `preview_min_frames: int = 6`, `radar_range_verified: bool = False`。
* **单帧输入 `observe(...)`**：
  * `t_med: np.ndarray`（120×160 float32 中值去噪温度图）
  * `human_mask: np.ndarray`（120×160 bool 确认人体前景掩码）
  * `tracks: list[dict | Track]`（含 `x0, y0, x1, y1, cx, cy, area, speed_px_s, aspect_ratio, orientation_deg, max_temp_c`）
  * `person_count: int`
  * `ambient_c: float`
  * `radar_snap: dict | None = None`（`available`, `fresh`, `is_bed`, `hr`, `br`）
  * `camera_handling_rejected: bool = False`（手持贴脸/安装遮挡帧标记）
  * `dt_s: float = 0.1`
* **帧级准入与双轨雷达门控（防污染 + 兼容未校准/超距雷达）**：
  为避免 K6-6011-M 在超距（> 1.5 m）或偏轴（> 25°）时持续上报 `available=True, fresh=True, is_bed=False` 导致自检无法拟合床区、进而阻断 C2/C4 整改指引，`AutoBedAccumulator` 内部维护**双轨累计图**（`radar_occ_weight` 与 `thermal_occ_weight`）：
  1. **通用硬剔除**：
     * `camera_handling_rejected == True` → 剔除；
     * `person_count >= 2` → 计入 `rejected_multi_frames` 并剔除（避免床边站立护理员把床框拉大）；
     * `person_count == 0` → 不计入人体热图，转入**离床余温印记分支**（见下）。
  2. **运动与姿态筛选**（单人帧 `person_count == 1`）：
     * 若主目标移速 `speed_px_s > 10.0 px/s` → 计入 `rejected_motion_frames` 并剔除（正在进出/走动）；
     * 若 `mount_mode == "side_angled"` 且未获雷达在床确认：若目标呈明显直立高瘦移动态（`aspect_ratio < 0.62 and orientation_deg < 28.0` 且 `speed_px_s > 3.5`），判定为直立走动，剔除；
  3. **双轨雷达门控规则**：
     * **雷达在床确证帧**（`radar_snap.available and radar_snap.fresh and is_bed is True` 且 HR 30~220、BR 4~60 有效）：同时以权重 `2.0` 写入 `radar_occ_weight` 并标记 `self._session_radar_confirmed = True`（`radar_verified_frames += 1`），同时写入 `thermal_occ_weight`；
     * **已校验雷达的明确离床帧**（`radar_snap.available and radar_snap.fresh and is_bed is False` 且 `(radar_range_verified or self._session_radar_confirmed)`）：说明雷达确已覆盖床面且此刻明确不在床 → **严格拒绝**，不写入任何热图（计入 `rejected_radar_off_bed_frames`）；
     * **未校验/离线雷达下的单人静卧帧**（雷达不可用/过期，或尚未检出过有效 `is_bed=True` 且 `radar_range_verified=False`）：写入 `thermal_occ_weight`（横姿/顶拍权重 `1.2`，其余低速静息权重 `0.8`）；
     * **求解选轨**：`solve()` 时若 `radar_verified_frames >= min_frames` 则采用 `radar_occ_weight`（`radar_verified=True`）；否则回退使用 `thermal_occ_weight`（`radar_verified=False`）。若期间雷达一直 `fresh=True` 却全程 `is_bed=False`，把置信度封顶 `0.72` 并附加告警「K6 雷达全程未检出在床体征，已按纯热像静卧轮廓估算床区；请核查雷达距离 ≤1.5m 与朝向」。
  4. **离床余温印记分支**（仅当历史已出现过有效人体且当前 `person_count == 0` 后的 90 秒内）：在既往活跃区 12 px 膨胀带内，若像素满足 `ambient_c + 2.0 <= t_med <= ambient_c + 10.0` 且帧间平稳，按低权重累加到 `warm_imprint`（帮助还原被厚被/姿势遮挡但留有余温的床垫轮廓，12/16 实测 `10:27:50` 验证过该信号清晰可见）。

#### 5.2.3 旋转四边形拟合算法（`solve(allow_preview=False)`）
1. **样本门槛检查**：
   * 需 `eligible_frames >= (preview_min_frames if allow_preview else min_eligible_frames)`；不足时返回 `status="COLLECTING"`（采集进行中）或 `status="INSUFFICIENT_DATA"`（采集结束）。
2. **主空间聚类隔离与多聚类歧义检测（防地面倒地/沙发久坐误认）**：
   * 归一化融合 `score = occ_weight / occ_max + 0.30 * warm_imprint_norm`（`warm_imprint` 仅作辅助，若无余温则为 0）；
   * 取 `active = score >= 0.16`，做一次 `3×3` 形态学闭运算平滑边缘，再用现有 `connected_components_rle`（[detector.py](../../../src/thermal_kit/analytics/detector.py)）提取所有连通域并按总权重降序排列，选出**总权重最大的主连通域**；
   * **多卧姿聚类歧义守卫**（设计决定）：若存在第 2 大连通域满足 `weight_2 >= 0.25 * weight_1` 且两域质心间距 `>= 25 px`（典型场景：无雷达离线片段中，人在床上躺了 4 秒后起身摔倒在地上不动 11 秒，如 `sim_ltc_fall_emergency`；或在床与沙发两处久卧），则：
     * 标记 `ambiguous_clusters = True`，置信度上限封顶 `<= 0.60`；
     * 在 `warnings` 中明确告警「画面存在多个长时间低姿/卧姿热区（可能含地面跌倒或沙发休息），请务必人工核对候选床框」。
     * 不在无床区前提下强行调用 `FallDetector(bed_roi=None)` 做倒地剔除，以免在真实数据上因卧床翻身触发假跌倒反而删掉真床。
3. **加权 PCA 主轴与稳健外接旋转矩形（OBB）**：
   * 在主连通域像素 `(xs, ys)` 上以 `score[ys, xs]` 为权重计算加权质心 `(mx, my)` 与 2×2 协方差矩阵，求主特征向量 `u`（床长方向）与正交向量 `v`（床宽方向）；
   * 计算主轴与坐标轴夹角 `angle_deg`；若距 `0°` 或 `±90°` 在 `±7°` 以内，吸附为正交轴（避免实际摆正的床出现轻微锯齿歪斜）；
   * 将像素投影到 `(u, v)` 轴，取稳健分位 `P2 ~ P98` 得裸人体包络跨度 `[u_min, u_max]`、`[v_min, v_max]`（长 `span_u`、宽 `span_v`）。
4. **床垫尺度自适应外扩**：
   * 解决“单人静卧只占半张床宽”的关键物理步骤：
     * 沿长度轴 `u`：两侧各外扩 `pad_u = clip(0.18 * span_u, 4.0, 14.0)` px；
     * 沿宽度轴 `v`：若人体轮廓偏细长（`span_v < 0.55 * span_u`，典型单人仰卧未翻身），两侧各外扩 `pad_v = clip(0.32 * span_v, 6.0, 18.0)` px；若已有翻身宽覆盖（`span_v >= 0.55 * span_u`），外扩 `pad_v = clip(0.18 * span_v, 4.0, 12.0)` px；
   * 还原 4 个角点（顺时针 `TL → TR → BR → BL`），钳制在 `[0, 159] × [0, 119]`（如果旋转角已吸附正交则可生成纯净 4 顶点矩形或等价 `polygon`），构造 `BedROI(..., polygon=corners, source=self.source)`。
5. **几何门禁与置信度评分**：
   * 计算真实占比 `bed_area_pct = 100.0 * roi.area / (160 * 120)`；
   * 若 `bed_area_pct < 5.0` 或 `bed_area_pct > 90.0`：返回 `status="INVALID_GEOMETRY"` 并给出整改提示（机位过远/过近）；若处于 `[5%, 8%)` 或 `(85%, 90%]`，仍返回候选框但附加 `warnings` 提示偏离装机 C2 推荐范围 `8% ~ 85%`。
   * 置信度 `confidence` 由 4 项加权构成（样本充足度 0.35 + 主聚类集中度 0.25 + 几何合理度 0.25 + K6 雷达佐证 0.15；无雷达佐证时上限封顶 `0.85`）。

#### 5.2.4 离线数据集一键扫描接口
```python
def auto_detect_bed_from_frames(
    frames: Sequence[ThermalFrame],
    config: AnalyticsConfig,
    *,
    max_samples: int = 200,
    source: str = "auto_replay",
) -> BedCalibrationResult
```
及 `auto_detect_bed_from_dataset(dataset: OfflineDataset, config: AnalyticsConfig, *, max_samples: int = 200) -> BedCalibrationResult`：
* 在帧索引 `[0, N-1]` 上均匀抽取最多 `max_samples` 帧（短数据集 ≤ 200 帧则全扫）；
* 用临时副本配置（强制 `bed_roi=None`，保留 `mount_mode` 等其余参数）跑一遍 `ThermalHumanDetector` + `MultiPersonTracker`，确保结果不受旧床框偏置；
* **离线冷启动兜底**：若整段视频中始终存在多人（`eligible_frames < 6` 但 `rejected_multi_frames >= 10`，例如全程护理演示录像），自动执行一次回退扫描：取多人帧里**移速最低且持续最久的那个目标**（典型为卧床被照护人）的局部掩码拟合候选框，同时把置信度封顶 `0.65` 并在 `warnings` 中明确提醒「录像含持续多人，已优先按静卧目标估算，请核对四点边界」。
* **验证范围**：在 4 套以卧床为主的合成场景集（`sim_ltc_real_service`、`sim_ltc_fake_service_ghost`、`sim_ltc_fake_disability`、`sim_ltc_fake_assessment_staged`）及 3 组实测 12/16 数据集（`ASH01202_20261216_1011_1031`、`135110`、`135208`）上，必须能直接自动识别出贴合真实床位且面积在 `8%~85%` 的有效多边形；在地面倒地时长远超卧床时长的无雷达极端片段 `sim_ltc_fall_emergency`（卧床 4s vs 倒地 10.8s）上，须触发**多卧姿聚类歧义告警**且置信度 `<= 0.60`，绝不高置信度静默把倒地点当成床。

---

### 5.3 安装现场：30 秒活体自检联动（`src/thermal_kit/analytics/install_check.py`）

将原有「先手画床区 → 再跑 30 秒自检」升级为**「人躺床上 → 一次 30 秒自检同步完成自动标床 + 双模验收」**：

1. **`start(...)` 扩展**：新增参数 `auto_bed: bool | None = None`。
   * 若传入 `None`（默认）：当设备当前 `bed_roi is None` 时自动开启 `auto_bed = True`；已有床区时默认沿用已有床区（也支持前端显式勾选/触发“重新自动标床并自检”传 `auto_bed=True`）。
2. **`observe(...)` 扩展**：新增可选参数 `human_mask: np.ndarray | None = None`、`t_med: np.ndarray | None = None`、`camera_handling_rejected: bool = False`。
   * 当 `auto_bed=True` 且收到新帧时，把当前帧检测掩码、轨迹和 `radar_snap` 喂给内置的 `AutoBedAccumulator(source="auto_install_check")`；
   * 每次调用实时尝试 `solve(allow_preview=True)`，更新 `self._candidate_bed_result`；
   * **C2（床区标定与视场几何）评估**：
     * `auto_bed=False`：保持原逻辑，唯一变更是 `bed_pct` 改用修复后的真实 `BedROI.area`；
     * `auto_bed=True`：在采集前几秒尚无候选框时显示 `WAIT`（`正在采集卧姿热轮廓以自动识别床位…`）；一旦得到候选框且 `8% <= bed_area_pct <= 85%`，`C2` 即时转 `PASS` 并展示真实面积占比与倾角。
   * **C3（单人仰卧入床锁定）评估**：
     * 当 `auto_bed=True` 且原配置尚无 `bed_roi` 时，原 `analytics_res["bed"]["state"]` 为 `NO_BED_ROI`；此时 `C3` 改为直接基于**当前有效候选床区（或已累积单人静卧帧占比）**判定单人静卧一致性（`solo_lying_ratio >= 60%` 且 `multi_ratio <= 35%`），避免“因为还没保存床区导致 C3 死锁失败”的鸡生蛋问题。
3. **返回字段扩展**：`install_check` 状态 JSON 新增：
   * `auto_bed_enabled: bool`
   * `auto_bed: dict | None`（序列化 `BedCalibrationResult`，含 `status`、`bed_roi`、`confidence`、`bed_area_pct`、`angle_deg`、`warnings`、`summary`）
4. **确认生效策略**（架构师决定，见文末确认清单）：
   * 自检结束时，后端不静默改写 `analytics_configs.json`；前端收到 `auto_bed.ok == true` 后，直接在热像画布弹出拟合好的 4 点斜床预览框与「确认采用床区」按钮（支持拖一下角点再保存），既免手画又保留装维一眼复核的安全关口。

---

### 5.4 服务端 API 设计（`src/thermal_kit/server.py`）

新增 4 个轻量 REST 接口（并升级现有 `_observe_install_check` 传入 `pipe.detector.last_confirmed_human_mask` 与 `pipe.detector.last_t_med`）：

1. **`POST /api/analytics/bed/auto_live/start`**
   * 请求体：`{"duration_s": 15.0, "use_radar": true}`（`duration_s` 限幅 `5..60`，默认 `15`；供内部测试无雷达或快速躺测使用）
   * 行为：在 `Server` 上启动一个轻量 `LiveBedCalibrationSession`（线程安全，与 `install_check` 互斥：若其中一个正在运行则提示或停止旧会话），在实时帧处理循环中喂入 `AutoBedAccumulator(source="auto_live")`，同时可预填最近 5 秒缓存的实时帧（如有）以加快响应。
   * 返回：`{"ok": true, "auto_bed": <session_status>}`
2. **`GET /api/analytics/bed/auto_live/status`**
   * 返回当前采集进度（`state: IDLE | RUNNING | DONE | STOPPED`、`elapsed_s`、`duration_s`、`progress_pct` 及最新 `result: BedCalibrationResult`）。同时把精简的 `auto_bed` 状态附带进现有 `/api/status` 响应中，前端无需另起轮询定时器。
3. **`POST /api/analytics/bed/auto_live/stop`**
   * 立即停止采集并返回当前已累计帧拟合出的最佳候选结果（允许测试人员躺够 6~8 秒看到框已经准了就直接提前结束）。
4. **`POST /api/analytics/bed/auto_replay`**
   * 请求体：`{"scope": "samples/ASH01202_20261216_135110", "max_samples": 200}`
   * 行为：通过 `self._get_dataset_async(scope)` 获取离线数据集，在 `run_in_executor` 中执行 `auto_detect_bed_from_dataset`，**不直接修改磁盘配置**，仅返回候选结果：
     `{"ok": true, "scope": scope, "result": <BedCalibrationResult>}`。
5. **配置接口兼容性**：现有 `POST /api/analytics/config` 通过 `AnalyticsConfig.updated` 自动透传 `bed_roi`（含 `polygon` 与 `source`），无需改路径；只需在返回后确保实时/回放 pipeline 立即更新 `bed_roi` 并重算当前帧。

---

### 5.5 内部调试台前端交互与四点斜床微调（`src/thermal_kit/web/index.html`, `app.js`, `styles.css`）

#### 5.5.0 定位与信息降噪原则（内部调试台专用，非客户端产品）
* **只服务内部调试与校验**：不做监护客户端引导向导或移动端装维流程，界面保持紧凑工具感。
* **不新增顶部工具栏常驻按钮**：沿用现有唯一的「标定床区」按钮；自动识别入口收敛在「未标定提示横幅」「床区编辑条」和「30s 硬件自检卡片」中按需出现。
* **默认态极简叠加**：非编辑状态下，画面上只保留低调虚线轮廓与极简标签（`床区` / 调试态 `床区 28%`），不把像素坐标、倾角、重叠率、来源码等铺满主画面。
* **编辑横幅单行收敛**：预览/编辑横幅严格控制在**单行、最多 3 个按钮**，默认仅展示核心指标（`占比 28%`）+ `[自动识别]` `[取消]` `[确认保存]`；倾角、置信度仅放在悬停 tooltip，告警仅在异常/歧义时轻量露出一句。
* **复用现有硬件自检卡片**：不新增独立卡片，仅在现有 `installCheckPanel` 的 `C2` 行与底部按需呈现「采用床区」与「微调」。

#### 5.5.1 页面布局与操作流草图

```text
[未标定提示横幅 - 精简单行]
┌─────────────────────────────────────────────────────────────────────────┐
│ 未标定床区（影响防跌倒豁免与在离床校验）        [ 自动识别 ]  [ 手动框选 ] │
└─────────────────────────────────────────────────────────────────────────┘

[床区编辑 / 预览横幅 - 单行收敛]
┌─────────────────────────────────────────────────────────────────────────┐
│ 占比 28% (正常 8~85%) · 拖四角微调          [ 自动识别 ] [ 取消 ] [ 保存 ] │
└─────────────────────────────────────────────────────────────────────────┘
```

#### 5.5.2 核心交互规则
1. **收敛入口**：
   * 顶部工具栏保留唯一「标定床区」按钮：已有床区直接进入 4 角微调草稿态；未标定时打开编辑条，支持一键「自动识别」（直播启动 15s 实时采集，回放直接调 `/api/analytics/bed/auto_replay`）或在画面拖画初始矩形。
   * 30s 硬件自检卡片（`#installCheckPanel`）：进行中在画布实时叠加候选框预览，出结果后按需显示「采用床区」「微调」两个按钮。
2. **四点编辑交互**：
   * 使用 `PointerEvent`（`pointerdown/pointermove/pointerup/pointercancel` + `setPointerCapture`），支持拖拽 4 个顶点、拖拽内部整体平移、空白态拖画初始矩形转为 4 点草稿（松手不自动落盘，须点「保存」或按 `Enter` 才提交；`Esc` 取消）；
   * 所有顶点均通过 `sensorToDisplay` / `eventToSensorCoord` 与原始 `160×120` 坐标双向映射，完全兼容旋转与水平镜像。
3. **修复 `app.js` 既有兼容缺陷**：
   * `requestConfig`（约 L2078）放行含 `polygon`（长度 ≥ 3 的整数坐标对数组）与可选 `source` 的 `bed_roi`；
   * `saveAnalyticsConfigPatch`（约 L2134）对 `bed_roi` 做结构化比对（比较 `x0..y1` 及 `polygon` 逐点相等），修复多边形提交后误报「与提交值不同」的 Bug；
   * `bedRoiHint` 显示语义摘要：`斜床4点 · 占比 28.4%（自动）` 或 `矩形 · 占比 31.2%（手动）`（hover 显示具体像素坐标）。

---

### 5.6 离线体检 CLI 升级（`scripts/diagnose_dataset.py` & `scripts/audit_dataset.py`）

* 新增参数：
  * `--auto-bed`：调用 `auto_detect_bed_from_dataset` 自动拟合斜床多边形用于本次分析；
  * `--save-bed-roi`：与 `--auto-bed`（或 `--bed-poly/--bed-roi`）配合，将本次生效的床区写回 `data/analytics_configs.json` 对应 scope。
* 参数优先级：`--bed-poly` > `--bed-roi` > `--auto-bed` > `data/analytics_configs.json` 既有配置。
* 在 `diagnose_dataset.py` 生成的 `diagnostic_report.json` 与 `diagnostic_report.md` 中新增「床区来源与自动识别摘要」（多边形坐标、真实占比、倾角、置信度与警告）。

---

## 6. 留给实现者自行决策的细节（Left to the Builder）

以下实现细节不影响对外行为与验收标准，实现者可按代码库惯例自行拍板：
* `AutoBedAccumulator` 内部的具体形态学核大小、高斯平滑与分位数细参微调（只要在仓库 12/16 真实样本 `1011_1031`、`135110`、`135208` 与 5 套仿真集上达到验收指标即可）；
* 前端编辑态顶点角标的配色、悬停高亮动效与 CSS 细节风格（需沿用 `styles.css` 现有深色控制台设计语言）；
* `BedROI.area` 是否在 `BedROI` 对象上缓存掩码结果或按需计算；
* `LiveBedCalibrationSession` 放在 `bed_calibrator.py` 内还是 `install_check.py` 旁；
* `tests_unit/` 中新测试文件的组织拆分方式。

---

## 7. 验收与验证标准（Verification）

1. **单元测试全绿**：新增 `BedROI` 真实多边形面积与 `to_dict()` 默认省略 `"source"` 的向后兼容测试、`AutoBedAccumulator`（水平床 / 35° 斜床 / 多人剔除 / 走动剔除 / 手持帧剔除 / 空房返回 `INSUFFICIENT_DATA` / **已校验雷达 `isBed=False` 严格剔除** / **未校验超距雷达全程 `isBed=False` 时回退纯热像估算并告警** / **多卧姿聚类歧义守卫（含 `sim_ltc_fall_emergency`）**）、`install_check` 无预标床区 30s 自动标床收敛与雷达脱靶诊断不死锁测试、REST 接口（`auto_live/*`、`auto_replay`、多边形配置往返）全部通过，且原有测试零回归。
2. **真实 12/16 数据集验证**：
   * 在 `ASH01202_20261216_1011_1031`、`ASH01202_20261216_135110`、`ASH01202_20261216_135208` 上运行 `diagnose_dataset.py --auto-bed`，三组数据均须自动拟合出贴合实际斜床的多边形（`8% <= bed_area_pct <= 85%`），跌倒误报为 `0`，单次自动拟合耗时 `< 1.0 s`。
3. **端到端交互验证**：
   * Web 界面在直播模式、回放模式、画面旋转 90°/180° 与水平镜像状态下，4 角点拖拽、整体平移、保存与刷新回显坐标完全一致；
   * 打包脚本 `scripts/build_linux.py` 可正常打包。
