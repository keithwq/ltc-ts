# MI1602 / ASH012xx 热成像开发底座与现场测试工作台（`code/ts`）

面向 **MI1602 (Panther, 160×120)** + **MI48xx** 联网整机样机（`ASH01202` / `ASH01203`）的无隐私热成像视觉感知与**现场测试录制、硬件联调与确定性“三假”算法验证平台**（服务端口 `127.0.0.1:8765`，公网入口 `https://anqiaokj.com/ts/`）。

> **多仓库边界指引**：
> - **训练与标注工作台**：[`d:\dev\code\train-workbench`](../train-workbench/README.md)（训练、预标注与门禁发布 ONNX 权重至本仓 `src/thermal_kit/analytics/models/`）
> - **对外三方核验平台**：[`d:\dev\code\sanjia`](../sanjia/README.md)（通过 `sync_core_from_ts.py` 只读同步本仓核心内核与模型）
> - **数据集与实验账本**：[`d:\dev\research\mi1602-ltc-ml`](../../research/mi1602-ltc-ml/README.md)（采集规范、训练/留出集与历次评测报告）
> - **华为云/阿里云部署手册**：[`跨项目通用部署实战手册`](../../ops/dev-infra/cloud/跨项目通用部署实战手册_华为云ECS与阿里云OSS.md)

## 目录结构

```text
d:\dev\code\ts\
├── docs\                        # MI1602 模组技术认知、4G 优化基线、安装几何规范与三假规则文档
├── data\
│   ├── samples\ASH01202_20261214\  # 本地硬件冒烟回归样本（不入 Git）
│   ├── recordings\              # 本地实时录制的无损 38,720B .bin 会话（不入 Git）
│   ├── devices.json             # 默认设备台账
│   └── analytics_configs.json   # 按设备/数据集持久化的床区 Bed ROI 与三假规则配置
├── dist\                        # Linux 发布包构建产物（mi1602-viewer-linux.tar.gz）
├── src\thermal_kit\
│   ├── protocol.py              # 38,720B 大端 SPI 帧解析、CRC-16/CCITT-FALSE 校验、硬件体检分析
│   ├── recorder.py              # 无损 .bin 会话录制器与离线数据集索引
│   ├── stream_client.py         # ASH012xx 实时 WebSocket 异步拉流客户端（自动重连 + 遥测统计）
│   ├── oss_client.py / oss_stream.py / radar_client.py  # 阿里云 OSS 只读拉取与 K6 雷达体征联动
│   ├── analytics\               # 业务视觉算法引擎（heuristic + ONNX v1 推理，含 models/*.onnx）
│   ├── server.py                # aiohttp 本地服务（REST API + WebSocket + 实时/离线算法引擎）
│   └── web\                     # 本地 Web 调试、录制与热像看板
├── scripts\
│   ├── run_dashboard.py         # 本地调试台入口（默认端口 8765，默认连接 ASH01202）
│   ├── build_linux.py           # 华为云部署白名单打包脚本
│   ├── inspect_data.py          # 离线 .bin 目录批量硬件健康体检工具
│   ├── audit_dataset.py         # 离线 .bin 业务算法跑批审计 CLI
│   └── diagnose_dataset.py      # 离线数据集诊断与 11 项压测 CLI
└── tests_unit\                  # 全量单元测试（python -m unittest discover -s tests_unit -v）
```

## 核心业务算法能力（CPU 实时运行）

1. **人体检测与人床分离（Heuristic + ONNX `thermal_scene_v1`）**：
   * 3×3 中值去噪 + 双路径前景分割 / 6 通道轻量语义与中心偏移模型；
   * 抑制吊顶灯/暖气/离床余温等干扰，支持护理员俯身紧贴老人时多人拆框与无隐私纯人像提取（`PersonMatte`）。
2. **在离床状态机 & 多特征时序跌倒识别（含 `thermal_action_v1`）**：
   * 支持交互式或自动标定床区 `Bed ROI` 与便携免标定模式；
   * 跌倒识别融合床区豁免、下坠特征、水平姿态突变、地面区域与滞留确认。
3. **长护险“三假”防欺诈稽核**：
   * 覆盖反假失能、反假评估（到场查体 + 离场演戏反差）与反假服务（有效床边照护时长与动作强度）。

## 帧格式说明（已实测验证）

* 上游实时流：`wss://api.health-track.anqiaokj.com/ws/thermal/<DEVICE_ID>`（或阿里云 OSS `anqiaokj-thermal-data`）
* 每帧长度固定 **38,720 字节**（`>u2` 大端序）：
  * `0..319`（160 words）：MI48xx Frame Header（`frame_counter`、`VDD`、`Tdie`、`timestamp_ms`、`Tmax/Tmin`、`CRC-16` 等）
  * `320..38719`（160×120 = 19,200 words）：逐像素温度原始值（单位 `0.1 K`，换算公式 $T(^\circ\text{C}) = \text{raw} \times 0.1 - 273.15$）
* **CRC-16 细节**：帧头 `word[7]` 为 CRC-16/CCITT-FALSE（`poly=0x1021, init=0xFFFF`），按像素 `<u2` 小端字节序计算，可用 Python `binascii.crc_hqx` 原生高速校验。
