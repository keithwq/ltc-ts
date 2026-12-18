(() => {
  "use strict";

  const SENSOR_W = 160;
  const SENSOR_H = 120;
  const PIXEL_COUNT = SENSOR_W * SENSOR_H;
  const KELVIN_OFFSET = 273.15;
  const OUTPUT_MODE_STORAGE_KEY = "ltc_thermal_output_mode";

  // ---------------------------------------------------------------------------
  // 1. 256-entry RGB Colormap LUT Generator (zero external dependencies)
  // ---------------------------------------------------------------------------
  function buildLut(stops) {
    const lut = new Uint8Array(256 * 3);
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let s0 = stops[0];
      let s1 = stops[stops.length - 1];
      for (let k = 0; k < stops.length - 1; k++) {
        if (t >= stops[k][0] && t <= stops[k + 1][0]) {
          s0 = stops[k];
          s1 = stops[k + 1];
          break;
        }
      }
      const span = s1[0] - s0[0] || 1;
      const f = (t - s0[0]) / span;
      lut[i * 3] = Math.round(s0[1] + (s1[1] - s0[1]) * f);
      lut[i * 3 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * f);
      lut[i * 3 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * f);
    }
    return lut;
  }

  function buildLut32(lut) {
    const lut32 = new Uint32Array(256);
    for (let i = 0; i < 256; i++) {
      const r = lut[i * 3];
      const g = lut[i * 3 + 1];
      const b = lut[i * 3 + 2];
      lut32[i] = (255 << 24) | (b << 16) | (g << 8) | r;
    }
    return lut32;
  }

  function lutToCssGradient(lut) {
    const parts = [];
    for (let i = 0; i <= 10; i++) {
      const idx = Math.round((i / 10) * 255) * 3;
      parts.push(`rgb(${lut[idx]},${lut[idx + 1]},${lut[idx + 2]}) ${i * 10}%`);
    }
    return `linear-gradient(90deg, ${parts.join(", ")})`;
  }

  const COLORMAPS = [
    {
      id: "inferno",
      name: "Inferno",
      quick: true,
      lut: buildLut([
        [0.0, 0, 0, 4],
        [0.14, 28, 16, 68],
        [0.29, 87, 16, 110],
        [0.43, 138, 34, 106],
        [0.57, 188, 55, 84],
        [0.71, 228, 90, 49],
        [0.86, 249, 142, 9],
        [1.0, 252, 255, 164],
      ]),
    },
    {
      id: "ironbow",
      name: "Ironbow",
      quick: true,
      lut: buildLut([
        [0.0, 0, 0, 10],
        [0.18, 32, 0, 128],
        [0.36, 128, 0, 160],
        [0.54, 210, 40, 80],
        [0.72, 248, 125, 15],
        [0.88, 255, 215, 60],
        [1.0, 255, 255, 255],
      ]),
    },
    {
      id: "white_hot",
      name: "White Hot",
      quick: true,
      lut: buildLut([
        [0.0, 0, 0, 0],
        [1.0, 255, 255, 255],
      ]),
    },
    {
      id: "arctic",
      name: "Arctic",
      quick: true,
      lut: buildLut([
        [0.0, 5, 15, 70],
        [0.28, 0, 130, 230],
        [0.52, 60, 230, 245],
        [0.76, 250, 210, 80],
        [1.0, 255, 70, 20],
      ]),
    },
    {
      id: "black_hot",
      name: "Black Hot",
      lut: buildLut([
        [0.0, 255, 255, 255],
        [1.0, 0, 0, 0],
      ]),
    },
    {
      id: "plasma",
      name: "Plasma",
      lut: buildLut([
        [0.0, 13, 8, 135],
        [0.25, 126, 3, 168],
        [0.5, 204, 71, 120],
        [0.75, 248, 149, 64],
        [1.0, 240, 249, 33],
      ]),
    },
    {
      id: "lava",
      name: "Lava",
      lut: buildLut([
        [0.0, 10, 10, 24],
        [0.3, 60, 20, 40],
        [0.55, 180, 25, 20],
        [0.8, 250, 130, 10],
        [1.0, 255, 250, 210],
      ]),
    },
    {
      id: "rainbow",
      name: "Rainbow",
      lut: buildLut([
        [0.0, 12, 16, 120],
        [0.2, 0, 120, 255],
        [0.4, 0, 220, 170],
        [0.6, 160, 240, 30],
        [0.8, 255, 130, 0],
        [1.0, 235, 20, 30],
      ]),
    },
    {
      id: "jet",
      name: "Jet",
      lut: buildLut([
        [0.0, 0, 0, 130],
        [0.25, 0, 90, 255],
        [0.5, 0, 255, 180],
        [0.75, 255, 210, 0],
        [1.0, 160, 0, 0],
      ]),
    },
    {
      id: "green_hot",
      name: "Green Hot",
      lut: buildLut([
        [0.0, 0, 10, 5],
        [0.45, 10, 120, 40],
        [0.8, 80, 235, 90],
        [1.0, 230, 255, 230],
      ]),
    },
  ];

  for (const cmap of COLORMAPS) {
    cmap.lut32 = buildLut32(cmap.lut);
  }

  // ---------------------------------------------------------------------------
  // 2. Application State
  // ---------------------------------------------------------------------------
  let savedOutputMode = "raw";
  try {
    const om = localStorage.getItem(OUTPUT_MODE_STORAGE_KEY);
    if (om === "raw" || om === "person_only" || om === "focus") savedOutputMode = om;
  } catch (_e) {}

  const state = {
    mode: "live", // "live" | "replay"
    outputMode: savedOutputMode, // "raw" | "person_only" | "focus"
    activeInspectorTab: "params", // "params" | "image" | "hardware" (within Tuning Drawer)
    dataDrawerOpen: false,
    tuningDrawerOpen: false,
    dockedTuningPref: true,
    lastDockedMode: null,
    lastStageW: 0,
    tracksExpanded: true,

    colormap: COLORMAPS[0],
    rangeMode: "robust", // "robust" | "auto" | "manual"
    manualMin: 15.0,
    manualMax: 38.0,
    spatialFilter: "median3", // "none" | "median3" | "gauss3"
    temporalAlpha: 0.75,
    rotation: 0,
    flipH: false,
    smoothCanvas: true,
    smoothMotion: false,

    // Frame buffers
    rawPixelsDk: null,
    emaBufferC: null,
    displayTempC: null,
    renderTempC: null,
    hasPersonAlpha: false,
    renderAlpha: null,
    targetScaleMinC: 15.0,
    targetScaleMaxC: 38.0,
    visualTracks: new Map(),
    lastMeta: null,
    scaleMinC: 15.0,
    scaleMaxC: 38.0,
    lastDomUpdateMs: 0,
    lastSparklineMs: 0,
    lastEventSig: "",
    lastDatasetsSig: "",
    lastColorbarId: "",
    lastCbMax: "",
    lastCbMid: "",
    lastCbMin: "",
    needsSnap: true,
    renderLoopRunning: false,
    lastRafMs: 0,

    // Interactive measurement overlays (sensor coords)
    hoverSensor: null,
    pins: [],
    roi: null,
    draggingRoi: false,
    dragStart: null,

    // Analytics & Bed ROI state
    algoEnabled: true,
    showTrails: true,
    drawingBedRoi: false,
    bedRoiDraft: null,
    bedRoiDraftSource: "manual",
    bedRoiDraftWarn: "",
    bedDragMode: null,       // null | "vertex" | "move" | "draw"
    bedDragIdx: -1,
    bedDragOrigPoly: null,
    bedHoverHandle: -1,
    activePointerId: null,
    autoBedBusy: false,
    autoBedLiveActive: false,
    autoBedState: null,
    autoBedPollTimer: null,
    bedRoi: null,
    mountMode: "side_angled",
    perceptionBackend: "auto",
    deviceProfile: "fixed_dual_modal",
    showSceneSeparation: true,
    lastSepBadgeText: "",
    lastAnalytics: null,
    auditReport: null,

    // Live telemetry (Aliyun OSS only)
    devices: ["ASH01201", "ASH01202", "ASH01203"],
    activeDeviceId: "",
    switchingDevice: false,
    statusRequest: 0,
    streamConnected: true,
    lastStreamInfo: null,
    history: [],
    recorderActive: false,
    liveFrameQueue: [],
    lastWsArrivalMs: 0,
    avgArrivalMs: 92,
    arrivalJitterMs: 18,
    lastFrameConsumeMs: 0,
    liveHeld: false,
    liveSignature: '',
    lastAdvanceMs: 0,

    // Replay state
    datasets: [],
    replayDatasetId: "",
    replayIndex: 0,
    replayTotal: 0,
    replayPlaying: false,
    replayFps: 5,
    replayTimer: null,
    seekTimer: null,
    replayRequest: null,
    replayFailed: false,
    replayTimelineId: "",
    replayTimes: [],
    replayDeviceId: "",
    replayDate: "",
    replayWallTime: "--:--:--",
    replayTimelineReq: 0,

    // Aliyun OSS archive state
    ossCatalog: [],
    ossLoaded: false,
    ossSyncing: false,
    ossStatus: null,
    ossPeriodsKey: "",

    // Millimeter-wave radar vitals & dual-modal fusion state
    radarLatest: null,
    radarToday: null,
    radarWindowMin: 180,
    radarTodayFetchedMs: 0,
    radarTodayDevice: "",
    radarHoverIndex: -1,
    radarChartMeta: null,
    lastFusionText: "",

    ws: null,
    wsReconnectTimer: null,
    lastWsMsgMs: 0,
    lastWsForceAttemptMs: 0,
    wsHiddenTimer: null,
    wsPausedByHidden: false,
    httpFallbackTimer: null,
    httpFallbackBusy: false,
  };

  // Legacy-safe helpers (compatible with Chrome 55+ / 360 / QQ / Safari 11+ / Firefox 55+)
  const supportsContainerUnits =
    typeof CSS !== "undefined" &&
    typeof CSS.supports === "function" &&
    CSS.supports("container-type: size") &&
    CSS.supports("width: 1cqw");

  const textDecoder = typeof TextDecoder !== "undefined" ? new TextDecoder() : null;
  function decodeUtf8(bytes) {
    if (textDecoder) return textDecoder.decode(bytes);
    let s = "";
    for (let i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
    try {
      return decodeURIComponent(escape(s));
    } catch (_e) {
      return s;
    }
  }

  function replaceNodeChildren(node, child) {
    if (!node) return;
    while (node.firstChild) node.removeChild(node.firstChild);
    if (child) node.appendChild(child);
  }

  function formatHhmmss(hhmmss) {
    const s = String(hhmmss || "").trim();
    if (!/^\d{6}$/.test(s)) return "";
    const hh = Number(s.slice(0, 2));
    const mm = Number(s.slice(2, 4));
    const ss = Number(s.slice(4, 6));
    if (hh < 0 || hh > 23 || mm < 0 || mm > 59 || ss < 0 || ss > 59) return "";
    return `${s.slice(0, 2)}:${s.slice(2, 4)}:${s.slice(4, 6)}`;
  }

  function hhmmssToSec(hhmmss) {
    const s = String(hhmmss || "").trim();
    if (!/^\d{6}$/.test(s)) return null;
    const hh = Number(s.slice(0, 2));
    const mm = Number(s.slice(2, 4));
    const ss = Number(s.slice(4, 6));
    if (hh < 0 || hh > 23 || mm < 0 || mm > 59 || ss < 0 || ss > 59) return null;
    return hh * 3600 + mm * 60 + ss;
  }

  function normalizeTimeInput(raw) {
    const s = String(raw || "").trim();
    if (!s) return null;
    if (s.indexOf(":") !== -1) {
      const parts = s.split(":");
      if (parts.length !== 2 && parts.length !== 3) return null;
      for (let i = 0; i < parts.length; i++) {
        if (!/^\d{1,2}$/.test(parts[i])) return null;
      }
      const hh = Number(parts[0]);
      const mm = Number(parts[1]);
      const ss = parts.length === 3 ? Number(parts[2]) : 0;
      if (hh < 0 || hh > 23 || mm < 0 || mm > 59 || ss < 0 || ss > 59) return null;
      return (
        String(hh).padStart(2, "0") +
        String(mm).padStart(2, "0") +
        String(ss).padStart(2, "0")
      );
    }
    if (!/^\d+$/.test(s)) return null;
    if (s.length === 4) {
      const cand = s + "00";
      return hhmmssToSec(cand) !== null ? cand : null;
    }
    if (s.length === 6) {
      return hhmmssToSec(s) !== null ? s : null;
    }
    return null;
  }

  function parseFilenameHhmmss(fname) {
    const base = String(fname || "").split("/").pop().split("\\").pop();
    const m = /^(\d{6})_/.exec(base);
    if (!m) return "";
    return hhmmssToSec(m[1]) !== null ? m[1] : "";
  }

  function formatDateShort(yyyymmdd) {
    const s = String(yyyymmdd || "").trim();
    if (/^\d{8}$/.test(s)) return `${s.slice(4, 6)}-${s.slice(6, 8)}`;
    return s;
  }

  function getBeijingTodayYyyymmdd() {
    const bjt = new Date(Date.now() + 8 * 3600 * 1000);
    const y = bjt.getUTCFullYear();
    const m = String(bjt.getUTCMonth() + 1).padStart(2, "0");
    const d = String(bjt.getUTCDate()).padStart(2, "0");
    return `${y}${m}${d}`;
  }

  // Reusable zero-GC buffers
  const bufRawC = new Float32Array(PIXEL_COUNT);
  const bufSpatialDst = new Float32Array(PIXEL_COUNT);
  const bufRenderC = new Float32Array(PIXEL_COUNT);
  const bufHist = new Uint32Array(512);
  const bufPixBytes = new Uint8Array(PIXEL_COUNT * 2);
  const bufPixU16 = new Uint16Array(bufPixBytes.buffer);
  const bufAlphaU8 = new Uint8Array(PIXEL_COUNT);
  const bufAlphaF = new Float32Array(PIXEL_COUNT);
  const bufRenderAlpha = new Float32Array(PIXEL_COUNT);
  const pixelMap = new Int32Array(PIXEL_COUNT);
  let pixelMapKey = "";
  let cachedImgData = null;
  let cachedImgData32 = null;

  const offscreen = document.createElement("canvas");
  offscreen.width = SENSOR_W;
  offscreen.height = SENSOR_H;
  const offCtx = offscreen.getContext("2d");

  const sepCanvas = document.createElement("canvas");
  sepCanvas.width = SENSOR_W;
  sepCanvas.height = SENSOR_H;
  const sepCtx = sepCanvas.getContext("2d");
  let sepImgData = null;
  let sepData32 = null;

  // ---------------------------------------------------------------------------
  // 3. DOM References
  // ---------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);
  const el = {
    brandTitle: $("brandTitle"),
    brandSub: $("brandSub"),
    liveStatusDot: $("liveStatusDot"),
    selectDevice: $("selectDevice"),
    btnToggleAddDevice: $("btnToggleAddDevice"),
    addDevicePopover: $("addDevicePopover"),
    inputAddDevice: $("inputAddDevice"),
    btnConfirmAddDevice: $("btnConfirmAddDevice"),
    btnModeLive: $("btnModeLive"),
    btnModeReplay: $("btnModeReplay"),
    connPill: $("connPill"),
    btnToggleTuning: $("btnToggleTuning"),
    workspace: document.querySelector(".workspace"),
    stageCard: document.querySelector(".stage-card"),
    stageHead: document.querySelector(".stage-head"),
    canvasStage: document.querySelector(".canvas-stage"),
    colorbarWrap: document.querySelector(".colorbar-wrap"),
    stageFooterDebug: document.querySelector(".stage-footer"),
    tuningZone: $("tuningZone"),
    dataDrawer: $("dataDrawer"),
    btnOpenDataDrawer: $("btnOpenDataDrawer"),
    btnCloseDataDrawer: $("btnCloseDataDrawer"),
    railMetricsClick: $("railMetricsClick"),
    railFallVal: $("railFallVal"),
    railBedVal: $("railBedVal"),
    railHrVal: $("railHrVal"),
    railBrVal: $("railBrVal"),
    railMoveVal: $("railMoveVal"),
    tuningDrawer: $("tuningDrawer"),
    btnCloseTuningDrawer: $("btnCloseTuningDrawer"),
    railTabParams: $("railTabParams"),
    railTabImage: $("railTabImage"),
    railTabHardware: $("railTabHardware"),
    btnRecordTop: $("btnRecordTop"),
    btnRecordTopLabel: $("btnRecordTopLabel"),
    btnConnToggle: $("btnConnToggle"),

    stageTitle: $("stageTitle"),
    btnHoldLive: $("btnHoldLive"),
    stageSubMeta: $("stageSubMeta"),
    selectOutputMode: $("selectOutputMode"),
    btnDrawBedRoi: $("btnDrawBedRoi"),
    btnDrawBedRoiLabel: $("btnDrawBedRoiLabel"),
    btnAlgoEnabled: $("btnAlgoEnabled"),
    btnAlgoTrail: $("btnAlgoTrail"),
    btnAlgoReset: $("btnAlgoReset"),
    hoverReadout: $("hoverReadout"),

    algoAlertBanner: $("algoAlertBanner"),
    bedDrawBanner: $("bedDrawBanner"),
    bedDrawInfo: $("bedDrawInfo"),
    bedDrawWarn: $("bedDrawWarn"),
    btnBedAutoDetect: $("btnBedAutoDetect"),
    btnClearBedInBanner: $("btnClearBedInBanner"),
    btnCancelBedDraw: $("btnCancelBedDraw"),
    btnSaveBedRoi: $("btnSaveBedRoi"),
    staleBanner: $("staleBanner"),
    uncalibratedBanner: $("uncalibratedBanner"),
    btnBannerAutoBed: $("btnBannerAutoBed"),
    btnBannerCalibrate: $("btnBannerCalibrate"),

    canvasWrap: $("canvasWrap"),
    thermalCanvas: $("thermalCanvas"),
    overlayCanvas: $("overlayCanvas"),
    personEmptyPill: $("personEmptyPill"),
    emptyOverlay: $("emptyOverlay"),
    emptyMsg: $("emptyMsg"),
    colorbarCanvas: $("colorbarCanvas"),
    cbMax: $("cbMax"),
    cbMid: $("cbMid"),
    cbMin: $("cbMin"),

    replayBar: $("replayBar"),
    selectDataset: $("selectDataset"),
    replayJumpTimeBox: $("replayJumpTimeBox"),
    inputReplayJumpHH: $("inputReplayJumpHH"),
    inputReplayJumpMM: $("inputReplayJumpMM"),
    inputReplayJumpSS: $("inputReplayJumpSS"),
    inputReplayJumpTime: $("inputReplayJumpTime"),
    btnReplayJumpTime: $("btnReplayJumpTime"),
    replayJumpHint: $("replayJumpHint"),
    btnToggleOssPanel: $("btnToggleOssPanel"),
    ossPopover: $("ossPopover"),
    ossBucketBadge: $("ossBucketBadge"),
    btnRefreshOss: $("btnRefreshOss"),
    selectOssDevice: $("selectOssDevice"),
    selectOssDate: $("selectOssDate"),
    selectOssRange: $("selectOssRange"),
    ossStartHhmmWrap: $("ossStartHhmmWrap"),
    ossStartTimeBox: $("ossStartTimeBox"),
    inputOssStartHH: $("inputOssStartHH"),
    inputOssStartMM: $("inputOssStartMM"),
    inputOssStartSS: $("inputOssStartSS"),
    inputOssStartHhmm: $("inputOssStartHhmm"),
    ossPeriodsBox: $("ossPeriodsBox"),
    ossPeriodsMeta: $("ossPeriodsMeta"),
    ossDayBar: $("ossDayBar"),
    ossPeriodChips: $("ossPeriodChips"),
    ossSyncStatus: $("ossSyncStatus"),
    btnSyncOss: $("btnSyncOss"),
    btnAuditDataset: $("btnAuditDataset"),
    btnRefreshDatasets: $("btnRefreshDatasets"),
    btnReplayPrev: $("btnReplayPrev"),
    btnReplayPlay: $("btnReplayPlay"),
    btnReplayNext: $("btnReplayNext"),
    timelineMarkers: $("timelineMarkers"),
    sliderReplay: $("sliderReplay"),
    selectReplayFps: $("selectReplayFps"),
    replayWallClock: $("replayWallClock"),
    replayCounter: $("replayCounter"),

    statMax: $("statMax"),
    statMin: $("statMin"),
    statMean: $("statMean"),
    statAmb: $("statAmb"),
    statProcMs: $("statProcMs"),
    statRoiWrap: $("statRoiWrap"),
    statRoi: $("statRoi"),
    btnClearOverlays: $("btnClearOverlays"),
    btnExportPng: $("btnExportPng"),
    btnExportCsv: $("btnExportCsv"),

    tabBtnAlgo: $("tabBtnAlgo"),
    tabAlgoDot: $("tabAlgoDot"),
    tabBtnImage: $("tabBtnImage"),
    tabBtnHardware: $("tabBtnHardware"),
    tabPaneAlgo: $("tabPaneAlgo"),
    tabPaneParams: $("tabPaneParams"),
    tabPaneImage: $("tabPaneImage"),
    tabPaneHardware: $("tabPaneHardware"),

    cellFallStatus: $("cellFallStatus"),
    kpiFallState: $("kpiFallState"),
    kpiFallMeta: $("kpiFallMeta"),
    cellBedStatus: $("cellBedStatus"),
    badgePersonCount: $("badgePersonCount"),
    radarPanel: $("radarPanel"),
    radarStatusBadge: $("radarStatusBadge"),
    radarUpdatedAt: $("radarUpdatedAt"),
    kpiRadarHr: $("kpiRadarHr"),
    kpiRadarBr: $("kpiRadarBr"),
    kpiRadarBed: $("kpiRadarBed"),
    kpiRadarBedPct: $("kpiRadarBedPct"),
    kpiRadarMove: $("kpiRadarMove"),
    kpiRadarMoveTotal: $("kpiRadarMoveTotal"),
    fusionStrip: $("fusionStrip"),
    fusionLivenessBadge: $("fusionLivenessBadge"),
    fusionConsistencyText: $("fusionConsistencyText"),
    fusionEvidenceNote: $("fusionEvidenceNote"),
    chartRadarVitals: $("chartRadarVitals"),
    radarTodaySummary: $("radarTodaySummary"),
    kpiBedState: $("kpiBedState"),
    kpiBedMeta: $("kpiBedMeta"),
    targetsBlock: $("targetsBlock"),
    btnToggleTracks: $("btnToggleTracks"),
    kpiPersonRoles: $("kpiPersonRoles"),
    trackList: $("trackList"),

    selectMountMode: $("selectMountMode"),
    selectPerceptionBackend: $("selectPerceptionBackend"),
    selectDeviceProfile: $("selectDeviceProfile"),
    chkShowSceneSeparation: $("chkShowSceneSeparation"),
    sceneSepBadge: $("sceneSepBadge"),
    btnClearBedRoi: $("btnClearBedRoi"),
    bedRoiHint: $("bedRoiHint"),
    targetKind: $("targetKind"),
    targetName: $("targetName"),
    configStatus: $("configStatus"),
    btnReloadConfig: $("btnReloadConfig"),
    installCheckPanel: $("installCheckPanel"),
    installCheckBadge: $("installCheckBadge"),
    btnStartInstallCheck: $("btnStartInstallCheck"),
    installCheckProgressFill: $("installCheckProgressFill"),
    installCheckProgressText: $("installCheckProgressText"),
    installCheckList: $("installCheckList"),
    installCheckTips: $("installCheckTips"),
    installCheckAutoBedActions: $("installCheckAutoBedActions"),
    installCheckAutoBedSummary: $("installCheckAutoBedSummary"),
    btnApplyInstallBed: $("btnApplyInstallBed"),
    btnEditInstallBed: $("btnEditInstallBed"),

    eventCountBadge: $("eventCountBadge"),
    auditSummaryBox: $("auditSummaryBox"),
    eventTimeline: $("eventTimeline"),

    activeColormapName: $("activeColormapName"),
    colormapList: $("colormapList"),
    selectRangeMode: $("selectRangeMode"),
    manualRangeBox: $("manualRangeBox"),
    inputManualMin: $("inputManualMin"),
    inputManualMax: $("inputManualMax"),
    selectSpatialFilter: $("selectSpatialFilter"),
    selectTemporalAlpha: $("selectTemporalAlpha"),
    btnRotLeft: $("btnRotLeft"),
    btnRotRight: $("btnRotRight"),
    btnRotReset: $("btnRotReset"),
    btnFlipH: $("btnFlipH"),
    btnSmoothCanvas: $("btnSmoothCanvas"),

    crcBadge: $("crcBadge"),
    kpiVdd: $("kpiVdd"),
    kpiVddNote: $("kpiVddNote"),
    kpiTdie: $("kpiTdie"),
    kpiTdieNote: $("kpiTdieNote"),
    kpiFps: $("kpiFps"),
    kpiSensorFps: $("kpiSensorFps"),
    kpiFc: $("kpiFc"),
    kpiErrCount: $("kpiErrCount"),
    chartSamples: $("chartSamples"),
    chartVdd: $("chartVdd"),
    chartVddRange: $("chartVddRange"),
    chartTdie: $("chartTdie"),
    chartTdieRange: $("chartTdieRange"),
    chartTemp: $("chartTemp"),
    chartTempRange: $("chartTempRange"),
    btnQuickAnalyze: $("btnQuickAnalyze"),
    healthReportBody: $("healthReportBody"),
  };

  const tCtx = el.thermalCanvas.getContext("2d");
  const oCtx = el.overlayCanvas.getContext("2d");
  const cbCtx = el.colorbarCanvas.getContext("2d");

  const POPOVERS = [
    el.addDevicePopover,
    el.ossPopover,
  ];

  function closeAllPopovers(except = null) {
    for (const pop of POPOVERS) {
      if (pop && pop !== except) pop.hidden = true;
    }
  }

  function togglePopover(panel) {
    const opening = panel.hidden;
    closeAllPopovers(panel);
    panel.hidden = !opening;
    return opening;
  }

  // ---------------------------------------------------------------------------
  // 4. Workspace Layout & Inspector Tab Controller
  // ---------------------------------------------------------------------------
  const DOCK_BREAKPOINT = 1180;

  function isWideDocked() {
    return window.innerWidth >= DOCK_BREAKPOINT;
  }

  function syncWorkspaceLayout(force = false) {
    const docked = isWideDocked();
    document.body.dataset.layout = docked ? "docked" : "rail";
    if (!el.workspace) {
      fitCanvasFallback();
      return;
    }

    const useThreeColDocked = docked && state.tuningDrawerOpen;
    if (!useThreeColDocked) {
      if (state.lastStageW !== 0 || el.workspace.style.getPropertyValue("--stage-w")) {
        el.workspace.style.removeProperty("--stage-w");
        state.lastStageW = 0;
      }
      fitCanvasFallback();
      return;
    }

    const wsRect = el.workspace.getBoundingClientRect();
    if (wsRect.width <= 0 || wsRect.height <= 0) return;

    const wsStyle = window.getComputedStyle(el.workspace);
    const padX = (parseFloat(wsStyle.paddingLeft) || 0) + (parseFloat(wsStyle.paddingRight) || 0);
    const padY = (parseFloat(wsStyle.paddingTop) || 0) + (parseFloat(wsStyle.paddingBottom) || 0);
    const gap = parseFloat(wsStyle.columnGap || wsStyle.gap) || 6;
    const availW = Math.max(0, wsRect.width - padX - gap * 2);
    const availH = Math.max(0, wsRect.height - padY);

    let cardPadBorderY = 14;
    let cardPadBorderX = 18;
    let cardGap = 6;
    if (el.stageCard) {
      const cs = window.getComputedStyle(el.stageCard);
      cardPadBorderY =
        (parseFloat(cs.paddingTop) || 0) + (parseFloat(cs.paddingBottom) || 0) +
        (parseFloat(cs.borderTopWidth) || 0) + (parseFloat(cs.borderBottomWidth) || 0);
      cardPadBorderX =
        (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.paddingRight) || 0) +
        (parseFloat(cs.borderLeftWidth) || 0) + (parseFloat(cs.borderRightWidth) || 0);
      cardGap = parseFloat(cs.rowGap || cs.gap) || 6;
    }

    let stagePadBorderY = 14;
    let stagePadBorderX = 18;
    let stageGapX = 8;
    if (el.canvasStage) {
      const ss = window.getComputedStyle(el.canvasStage);
      stagePadBorderY =
        (parseFloat(ss.paddingTop) || 0) + (parseFloat(ss.paddingBottom) || 0) +
        (parseFloat(ss.borderTopWidth) || 0) + (parseFloat(ss.borderBottomWidth) || 0);
      stagePadBorderX =
        (parseFloat(ss.paddingLeft) || 0) + (parseFloat(ss.paddingRight) || 0) +
        (parseFloat(ss.borderLeftWidth) || 0) + (parseFloat(ss.borderRightWidth) || 0);
      stageGapX = parseFloat(ss.columnGap || ss.gap) || 8;
    }

    let nonCanvasH = cardPadBorderY + stagePadBorderY;
    let visibleRows = 1;
    if (el.stageHead && el.stageHead.offsetHeight > 0) {
      nonCanvasH += el.stageHead.offsetHeight;
      visibleRows += 1;
    }
    if (el.replayBar && !el.replayBar.hidden && el.replayBar.offsetHeight > 0) {
      nonCanvasH += el.replayBar.offsetHeight;
      visibleRows += 1;
    }
    const activeFooter = el.stageFooterDebug;
    if (activeFooter && activeFooter.offsetHeight > 0) {
      nonCanvasH += activeFooter.offsetHeight;
      visibleRows += 1;
    }
    nonCanvasH += Math.max(0, visibleRows - 1) * cardGap;

    const canvasAvailH = Math.max(220, availH - nonCanvasH);
    const colorbarW = el.colorbarWrap ? el.colorbarWrap.offsetWidth : 56;
    const stageChromeX = cardPadBorderX + stagePadBorderX + stageGapX + colorbarW;

    const { w: dispW, h: dispH } = getDisplayDims();
    const aspect = dispW / dispH;
    const idealStageW = Math.round(canvasAvailH * aspect + stageChromeX);

    const minSideW = Math.min(280, Math.max(255, Math.floor(availW * 0.21)));
    const maxStageW = Math.max(360, Math.floor(availW - minSideW * 2));
    const minStageW = Math.min(maxStageW, aspect >= 1 ? 520 : 440);
    const targetStageW = Math.max(minStageW, Math.min(idealStageW, maxStageW));

    if (force || Math.abs(targetStageW - state.lastStageW) > 2) {
      state.lastStageW = targetStageW;
      el.workspace.style.setProperty("--stage-w", `${targetStageW}px`);
    }
    fitCanvasFallback();
  }

  function applyViewportMode(isInit = false) {
    const docked = isWideDocked();
    const changed = state.lastDockedMode !== docked;
    state.lastDockedMode = docked;
    document.body.dataset.layout = docked ? "docked" : "rail";

    if (docked) {
      setDataDrawerOpen(true);
      setTuningDrawerOpen(state.dockedTuningPref, undefined, false);
    } else if (changed || isInit) {
      setDataDrawerOpen(false);
      setTuningDrawerOpen(false, undefined, false);
    }
    syncWorkspaceLayout(true);
  }

  function setDataDrawerOpen(open) {
    const nextOpen = isWideDocked() ? true : Boolean(open);
    state.dataDrawerOpen = nextOpen;
    if (el.dataDrawer) el.dataDrawer.hidden = !nextOpen;
    if (el.btnOpenDataDrawer) {
      el.btnOpenDataDrawer.classList.toggle("active", nextOpen);
      el.btnOpenDataDrawer.setAttribute("aria-expanded", String(nextOpen));
    }
    if (nextOpen) {
      requestAnimationFrame(() => {
        if (state.radarToday) drawRadarTrendChart(state.radarToday);
      });
    }
  }

  function setTuningDrawerOpen(open, tab, rememberPref = true) {
    const nextOpen = Boolean(open);
    if (tab) setInspectorTab(tab);
    state.tuningDrawerOpen = nextOpen;
    if (rememberPref && isWideDocked()) {
      state.dockedTuningPref = nextOpen;
    }
    document.body.dataset.tuningOpen = String(nextOpen);
    if (el.tuningDrawer) el.tuningDrawer.hidden = !nextOpen;
    if (el.btnToggleTuning) {
      el.btnToggleTuning.classList.toggle("active", nextOpen);
      el.btnToggleTuning.setAttribute("aria-expanded", String(nextOpen));
    }
    const railBtns = {
      params: el.railTabParams,
      image: el.railTabImage,
      hardware: el.railTabHardware,
    };
    for (const [k, btn] of Object.entries(railBtns)) {
      if (!btn) continue;
      const on = nextOpen && state.activeInspectorTab === k;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-expanded", String(on));
    }
    requestAnimationFrame(() => {
      syncWorkspaceLayout(true);
      if (state.radarToday) drawRadarTrendChart(state.radarToday);
      if (nextOpen && state.activeInspectorTab === "hardware") {
        updateSparklines(true);
      }
    });
  }

  function setInspectorTab(tab) {
    const valid = tab === "image" || tab === "hardware" ? tab : "params";
    state.activeInspectorTab = valid;
    const panes = {
      params: [el.tabBtnAlgo, el.tabPaneParams, el.railTabParams],
      image: [el.tabBtnImage, el.tabPaneImage, el.railTabImage],
      hardware: [el.tabBtnHardware, el.tabPaneHardware, el.railTabHardware],
    };
    for (const [key, [btn, pane, railBtn]] of Object.entries(panes)) {
      const active = key === valid;
      if (btn) {
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", String(active));
      }
      if (pane) pane.hidden = !active;
      if (railBtn) {
        const railOn = state.tuningDrawerOpen && active;
        railBtn.classList.toggle("active", railOn);
        railBtn.setAttribute("aria-expanded", String(railOn));
      }
    }
    if (valid === "hardware" && state.tuningDrawerOpen) {
      updateSparklines(true);
    }
  }

  function syncTracksCollapse() {
    el.btnToggleTracks.setAttribute("aria-expanded", String(state.tracksExpanded));
    el.trackList.hidden = !state.tracksExpanded;
  }

  // ---------------------------------------------------------------------------
  // 5. Coordinate Transforms & Filtering
  // ---------------------------------------------------------------------------
  function getDisplayDims() {
    if (state.rotation === 90 || state.rotation === 270) {
      return { w: SENSOR_H, h: SENSOR_W };
    }
    return { w: SENSOR_W, h: SENSOR_H };
  }

  function displayToSensor(dx, dy) {
    const { w: dispW } = getDisplayDims();
    const ux = state.flipH ? dispW - 1 - dx : dx;
    const uy = dy;
    let sx, sy;
    if (state.rotation === 0) {
      sx = ux;
      sy = uy;
    } else if (state.rotation === 90) {
      sx = uy;
      sy = SENSOR_H - 1 - ux;
    } else if (state.rotation === 180) {
      sx = SENSOR_W - 1 - ux;
      sy = SENSOR_H - 1 - uy;
    } else {
      sx = SENSOR_W - 1 - uy;
      sy = ux;
    }
    return {
      sx: Math.max(0, Math.min(SENSOR_W - 1, sx)),
      sy: Math.max(0, Math.min(SENSOR_H - 1, sy)),
    };
  }

  function sensorToDisplay(sx, sy) {
    const { w: dispW } = getDisplayDims();
    let ux, uy;
    if (state.rotation === 0) {
      ux = sx;
      uy = sy;
    } else if (state.rotation === 90) {
      ux = SENSOR_H - 1 - sy;
      uy = sx;
    } else if (state.rotation === 180) {
      ux = SENSOR_W - 1 - sx;
      uy = SENSOR_H - 1 - sy;
    } else {
      ux = sy;
      uy = SENSOR_W - 1 - sx;
    }
    const dx = state.flipH ? dispW - 1 - ux : ux;
    return { dx, dy: uy };
  }

  function ensurePixelMap() {
    const key = `${state.rotation}:${state.flipH ? 1 : 0}`;
    if (pixelMapKey === key) return;
    const { w: dispW, h: dispH } = getDisplayDims();
    let idx = 0;
    for (let dy = 0; dy < dispH; dy++) {
      for (let dx = 0; dx < dispW; dx++) {
        const { sx, sy } = displayToSensor(dx, dy);
        pixelMap[idx++] = sy * SENSOR_W + sx;
      }
    }
    pixelMapKey = key;
  }

  function applySpatialFilter(src) {
    if (state.spatialFilter === "none") return src;
    const dst = bufSpatialDst;
    if (state.spatialFilter === "gauss3") {
      for (let y = 0; y < SENSOR_H; y++) {
        const y0 = y > 0 ? y - 1 : 0;
        const y2 = y < SENSOR_H - 1 ? y + 1 : SENSOR_H - 1;
        const r0 = y0 * SENSOR_W;
        const r1 = y * SENSOR_W;
        const r2 = y2 * SENSOR_W;
        for (let x = 0; x < SENSOR_W; x++) {
          const x0 = x > 0 ? x - 1 : 0;
          const x2 = x < SENSOR_W - 1 ? x + 1 : SENSOR_W - 1;
          dst[r1 + x] =
            (src[r0 + x0] + 2 * src[r0 + x] + src[r0 + x2] +
              2 * src[r1 + x0] + 4 * src[r1 + x] + 2 * src[r1 + x2] +
              src[r2 + x0] + 2 * src[r2 + x] + src[r2 + x2]) *
            0.0625;
        }
      }
      return dst;
    }

    // Unrolled 9-element median sorting network (zero heap allocations)
    let a, b, c, d, e, f, g, h, k, t;
    for (let y = 0; y < SENSOR_H; y++) {
      const y0 = y > 0 ? y - 1 : 0;
      const y2 = y < SENSOR_H - 1 ? y + 1 : SENSOR_H - 1;
      const r0 = y0 * SENSOR_W;
      const r1 = y * SENSOR_W;
      const r2 = y2 * SENSOR_W;
      for (let x = 0; x < SENSOR_W; x++) {
        const x0 = x > 0 ? x - 1 : 0;
        const x2 = x < SENSOR_W - 1 ? x + 1 : SENSOR_W - 1;
        a = src[r0 + x0]; b = src[r0 + x]; c = src[r0 + x2];
        d = src[r1 + x0]; e = src[r1 + x]; f = src[r1 + x2];
        g = src[r2 + x0]; h = src[r2 + x]; k = src[r2 + x2];
        if (a > b) { t = a; a = b; b = t; } if (b > c) { t = b; b = c; c = t; } if (a > b) { t = a; a = b; b = t; }
        if (d > e) { t = d; d = e; e = t; } if (e > f) { t = e; e = f; f = t; } if (d > e) { t = d; d = e; e = t; }
        if (g > h) { t = g; g = h; h = t; } if (h > k) { t = h; h = k; k = t; } if (g > h) { t = g; g = h; h = t; }
        if (a < d) a = d; if (a < g) a = g;
        if (c > f) c = f; if (c > k) c = k;
        if (b > e) { t = b; b = e; e = t; } if (e > h) { t = e; e = h; h = t; } if (b > e) { t = b; b = e; e = t; }
        if (a > e) { t = a; a = e; e = t; } if (e > c) { t = e; e = c; c = t; } if (a > e) { e = a; }
        dst[r1 + x] = e;
      }
    }
    return dst;
  }

  function computeDisplayRange(temps, alphaArr = null) {
    if (state.rangeMode === "manual") {
      const lo = Number(state.manualMin);
      const hi = Number(state.manualMax);
      return hi > lo ? [lo, hi] : [lo, lo + 1];
    }

    // In Person-Only mode, stretch dynamic range strictly over human foreground pixels
    // so clothes, torso, arms and face retain crisp contrast without cold background pull.
    if (state.outputMode === "person_only" && state.hasPersonAlpha && alphaArr) {
      let fgMin = Infinity;
      let fgMax = -Infinity;
      let fgCnt = 0;
      for (let i = 0; i < PIXEL_COUNT; i++) {
        if (alphaArr[i] >= 0.14) {
          const v = temps[i];
          if (v < fgMin) fgMin = v;
          if (v > fgMax) fgMax = v;
          fgCnt++;
        }
      }
      if (fgCnt >= 16) {
        const matteMeta = state.lastAnalytics && state.lastAnalytics.matte;
        if (matteMeta && typeof matteMeta.human_lo_c === "number" && typeof matteMeta.human_hi_c === "number") {
          const mLo = matteMeta.human_lo_c;
          const mHi = Math.max(mLo + 4.0, matteMeta.human_hi_c);
          return [mLo, mHi];
        }
        const lo = fgMin - 0.8;
        const hi = Math.max(fgMax, lo + 5.0);
        return [lo, hi];
      }
      const amb = state.lastAnalytics && typeof state.lastAnalytics.ambient_c === "number" ? state.lastAnalytics.ambient_c : 20.0;
      return [amb, amb + 12.0];
    }

    let minV = Infinity;
    let maxV = -Infinity;
    for (let i = 0; i < PIXEL_COUNT; i++) {
      const v = temps[i];
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    if (state.rangeMode === "auto" || maxV - minV < 0.2) {
      return [minV, Math.max(maxV, minV + 0.5)];
    }

    const bins = 512;
    bufHist.fill(0);
    const scale = (bins - 1) / (maxV - minV);
    for (let i = 0; i < PIXEL_COUNT; i++) {
      let b = ((temps[i] - minV) * scale) | 0;
      if (b < 0) b = 0;
      else if (b >= bins) b = bins - 1;
      bufHist[b]++;
    }
    const loTarget = PIXEL_COUNT * 0.015;
    const hiTarget = PIXEL_COUNT * 0.992;
    let acc = 0;
    let loBin = 0;
    let hiBin = bins - 1;
    let foundLo = false;
    for (let b = 0; b < bins; b++) {
      acc += bufHist[b];
      if (!foundLo && acc >= loTarget) {
        loBin = b;
        foundLo = true;
      }
      if (acc >= hiTarget) {
        hiBin = b;
        break;
      }
    }
    const lo = minV + (loBin / (bins - 1)) * (maxV - minV);
    const hi = minV + (hiBin / (bins - 1)) * (maxV - minV);
    return hi - lo >= 0.5 ? [lo, hi] : [minV, Math.max(maxV, minV + 0.5)];
  }

  function processPixels(pixelsDk, resetTemporal, alphaU8 = null) {
    for (let i = 0; i < PIXEL_COUNT; i++) {
      bufRawC[i] = pixelsDk[i] * 0.1 - KELVIN_OFFSET;
    }

    if (alphaU8) {
      for (let i = 0; i < PIXEL_COUNT; i++) {
        bufAlphaF[i] = alphaU8[i] * (1 / 255);
      }
      state.hasPersonAlpha = true;
    } else if (resetTemporal) {
      bufAlphaF.fill(0);
      state.hasPersonAlpha = false;
    }

    const alpha = state.mode === "replay" && !state.replayPlaying ? 1.0 : state.temporalAlpha;
    if (resetTemporal || !state.emaBufferC || alpha >= 0.999) {
      if (!state.emaBufferC) state.emaBufferC = new Float32Array(PIXEL_COUNT);
      state.emaBufferC.set(bufRawC);
    } else {
      const inv = 1.0 - alpha;
      const buf = state.emaBufferC;
      for (let i = 0; i < PIXEL_COUNT; i++) {
        buf[i] = alpha * bufRawC[i] + inv * buf[i];
      }
    }
    const firstFrame = !state.displayTempC;
    state.displayTempC = applySpatialFilter(state.emaBufferC);
    if (firstFrame) updateBedActions();

    const [lo, hi] = computeDisplayRange(state.displayTempC, state.hasPersonAlpha ? bufAlphaF : null);
    state.targetScaleMinC = lo;
    state.targetScaleMaxC = hi;

    if (resetTemporal || state.needsSnap || !state.smoothMotion || state.mode !== "live" || !state.renderTempC) {
      bufRenderC.set(state.displayTempC);
      state.renderTempC = bufRenderC;
      if (state.hasPersonAlpha) {
        bufRenderAlpha.set(bufAlphaF);
        state.renderAlpha = bufRenderAlpha;
      }
      state.scaleMinC = lo;
      state.scaleMaxC = hi;
      state.needsSnap = false;
    }
  }

  // ---------------------------------------------------------------------------
  // 6. Canvas Rendering & Adaptive Overlays
  // ---------------------------------------------------------------------------
  function syncCanvasDimensions() {
    const { w: dispW, h: dispH } = getDisplayDims();
    const scale = 6;
    const targetW = dispW * scale;
    const targetH = dispH * scale;
    if (el.thermalCanvas.width !== targetW || el.thermalCanvas.height !== targetH) {
      el.thermalCanvas.width = targetW;
      el.thermalCanvas.height = targetH;
      el.overlayCanvas.width = targetW;
      el.overlayCanvas.height = targetH;
    }
    if (offscreen.width !== dispW || offscreen.height !== dispH || !cachedImgData) {
      offscreen.width = dispW;
      offscreen.height = dispH;
      cachedImgData = offCtx.createImageData(dispW, dispH);
      cachedImgData32 = new Uint32Array(cachedImgData.data.buffer);
    }
    syncWorkspaceLayout();
  }

  function fitCanvasFallback() {
    if (supportsContainerUnits || !el.canvasWrap || !el.thermalCanvas || !el.overlayCanvas) return;
    const wrapW = el.canvasWrap.clientWidth;
    const wrapH = el.canvasWrap.clientHeight;
    if (wrapW <= 0 || wrapH <= 0) return;
    const aspect = (el.thermalCanvas.width || 960) / (el.thermalCanvas.height || 720);
    let drawW = wrapW;
    let drawH = drawW / aspect;
    if (drawH > wrapH) {
      drawH = wrapH;
      drawW = drawH * aspect;
    }
    const pxW = Math.max(1, Math.floor(drawW)) + "px";
    const pxH = Math.max(1, Math.floor(drawH)) + "px";
    el.thermalCanvas.style.width = pxW;
    el.thermalCanvas.style.height = pxH;
    el.overlayCanvas.style.width = pxW;
    el.overlayCanvas.style.height = pxH;
  }

  function renderColorbar() {
    if (state.lastColorbarId !== state.colormap.id) {
      const h = el.colorbarCanvas.height;
      const w = el.colorbarCanvas.width;
      const img = cbCtx.createImageData(w, h);
      const data32 = new Uint32Array(img.data.buffer);
      const lut32 = state.colormap.lut32;
      for (let y = 0; y < h; y++) {
        const px = lut32[Math.round(((h - 1 - y) / (h - 1)) * 255)];
        const row = y * w;
        for (let x = 0; x < w; x++) data32[row + x] = px;
      }
      cbCtx.putImageData(img, 0, 0);
      state.lastColorbarId = state.colormap.id;
    }
    const sMax = `${state.scaleMaxC.toFixed(1)}°`;
    const sMid = `${((state.scaleMinC + state.scaleMaxC) / 2).toFixed(1)}°`;
    const sMin = `${state.scaleMinC.toFixed(1)}°`;
    if (sMax !== state.lastCbMax) { el.cbMax.textContent = sMax; state.lastCbMax = sMax; }
    if (sMid !== state.lastCbMid) { el.cbMid.textContent = sMid; state.lastCbMid = sMid; }
    if (sMin !== state.lastCbMin) { el.cbMin.textContent = sMin; state.lastCbMin = sMin; }
  }

  function renderThermalFrame(useInterpolated = false) {
    const temps = useInterpolated && state.renderTempC ? state.renderTempC : state.displayTempC;
    if (!temps) return;
    el.emptyOverlay.hidden = true;
    syncCanvasDimensions();
    ensurePixelMap();

    const alphaArr =
      state.hasPersonAlpha
        ? useInterpolated && state.renderAlpha
          ? state.renderAlpha
          : bufAlphaF
        : null;

    let lo, hi;
    if (useInterpolated && state.smoothMotion && state.mode === "live") {
      lo = state.scaleMinC;
      hi = state.scaleMaxC;
    } else {
      [lo, hi] = computeDisplayRange(temps, alphaArr);
      state.scaleMinC = lo;
      state.scaleMaxC = hi;
    }
    const invSpan = 255 / Math.max(0.05, hi - lo);
    const lut = state.colormap.lut;
    const lut32 = state.colormap.lut32;
    const out32 = cachedImgData32;

    if (state.outputMode === "person_only" && alphaArr) {
      let fgCount = 0;
      for (let i = 0; i < PIXEL_COUNT; i++) {
        const srcIdx = pixelMap[i];
        const a = alphaArr[srcIdx];
        if (a <= 0.015) {
          out32[i] = 0xff000000;
          continue;
        }
        if (a >= 0.14) fgCount++;
        let cIdx = ((temps[srcIdx] - lo) * invSpan + 0.5) | 0;
        if (cIdx < 0) cIdx = 0;
        else if (cIdx > 255) cIdx = 255;
        const base = cIdx * 3;
        const r = (lut[base] * a + 0.5) | 0;
        const g = (lut[base + 1] * a + 0.5) | 0;
        const b = (lut[base + 2] * a + 0.5) | 0;
        out32[i] = (255 << 24) | (b << 16) | (g << 8) | r;
      }
      el.personEmptyPill.hidden = fgCount >= 16;
    } else if (state.outputMode === "focus" && alphaArr) {
      el.personEmptyPill.hidden = true;
      for (let i = 0; i < PIXEL_COUNT; i++) {
        const srcIdx = pixelMap[i];
        const a = alphaArr[srcIdx];
        let cIdx = ((temps[srcIdx] - lo) * invSpan + 0.5) | 0;
        if (cIdx < 0) cIdx = 0;
        else if (cIdx > 255) cIdx = 255;
        const base = cIdx * 3;
        const gain = 0.22 + 0.78 * a;
        const r = (lut[base] * gain + 0.5) | 0;
        const g = (lut[base + 1] * gain + 0.5) | 0;
        const b = (lut[base + 2] * gain + 0.5) | 0;
        out32[i] = (255 << 24) | (b << 16) | (g << 8) | r;
      }
    } else {
      el.personEmptyPill.hidden = true;
      for (let i = 0; i < PIXEL_COUNT; i++) {
        let cIdx = ((temps[pixelMap[i]] - lo) * invSpan + 0.5) | 0;
        if (cIdx < 0) cIdx = 0;
        else if (cIdx > 255) cIdx = 255;
        out32[i] = lut32[cIdx];
      }
    }
    offCtx.putImageData(cachedImgData, 0, 0);

    tCtx.imageSmoothingEnabled = state.smoothCanvas;
    tCtx.imageSmoothingQuality = "medium";
    tCtx.drawImage(offscreen, 0, 0, el.thermalCanvas.width, el.thermalCanvas.height);

    renderColorbar();
    renderOverlays();
  }

  function getTempAt(sx, sy) {
    if (!state.displayTempC) return null;
    return state.displayTempC[sy * SENSOR_W + sx];
  }

  const ROLE_LABELS = {
    PATIENT: "主目标",
    CAREGIVER: "床边人员",
    ASSESSOR: "访客",
    UNKNOWN: "人员",
  };

  const POSTURE_LABELS = {
    STANDING: "站立",
    SITTING: "坐/弯腰",
    LYING_IN_BED: "在床卧姿",
    LYING_FLOOR: "地面低姿",
    UNKNOWN: "未知",
  };

  const BED_STATE_LABELS = {
    NO_BED_ROI: "未标定床区",
    EMPTY: "房间无人",
    IN_BED: "在床静卧",
    BED_EDGE: "床边坐起",
    OUT_OF_BED: "已离床",
  };

  function clampSensorXY(sx, sy) {
    return [
      Math.max(0, Math.min(SENSOR_W - 1, Math.round(Number(sx) || 0))),
      Math.max(0, Math.min(SENSOR_H - 1, Math.round(Number(sy) || 0))),
    ];
  }

  function bedToQuad(bed) {
    if (!bed || typeof bed !== "object") return null;
    if (Array.isArray(bed.polygon) && bed.polygon.length >= 3) {
      return bed.polygon.map((pt) => clampSensorXY(pt[0], pt[1]));
    }
    if ([bed.x0, bed.y0, bed.x1, bed.y1].every(Number.isFinite)) {
      const x0 = Math.max(0, Math.min(SENSOR_W - 1, Math.round(Math.min(bed.x0, bed.x1))));
      const x1 = Math.max(0, Math.min(SENSOR_W - 1, Math.round(Math.max(bed.x0, bed.x1))));
      const y0 = Math.max(0, Math.min(SENSOR_H - 1, Math.round(Math.min(bed.y0, bed.y1))));
      const y1 = Math.max(0, Math.min(SENSOR_H - 1, Math.round(Math.max(bed.y0, bed.y1))));
      return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
    }
    return null;
  }

  function cloneQuad(poly) {
    return Array.isArray(poly) ? poly.map((pt) => [pt[0], pt[1]]) : null;
  }

  function quadToBedPayload(poly, source = "manual") {
    const clean = poly.map((pt) => clampSensorXY(pt[0], pt[1]));
    let x0 = SENSOR_W - 1, y0 = SENSOR_H - 1, x1 = 0, y1 = 0;
    for (const [px, py] of clean) {
      if (px < x0) x0 = px;
      if (px > x1) x1 = px;
      if (py < y0) y0 = py;
      if (py > y1) y1 = py;
    }
    const out = { x0, y0, x1, y1, polygon: clean };
    if (source && source !== "manual") out.source = source;
    return out;
  }

  function pointInQuad(px, py, poly) {
    if (!Array.isArray(poly) || poly.length < 3) return false;
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = poly[i][0], yi = poly[i][1];
      const xj = poly[j][0], yj = poly[j][1];
      if ((yi > py) !== (yj > py)) {
        const denom = Math.abs(yj - yi) > 1e-6 ? (yj - yi) : 1e-6;
        if (px < ((xj - xi) * (py - yi)) / denom + xi) inside = !inside;
      }
    }
    return inside;
  }

  function quadAreaPx(poly) {
    if (!Array.isArray(poly) || poly.length < 3) return 0;
    let x0 = SENSOR_W - 1, y0 = SENSOR_H - 1, x1 = 0, y1 = 0;
    for (const [px, py] of poly) {
      const cx = Math.max(0, Math.min(SENSOR_W - 1, Math.round(px)));
      const cy = Math.max(0, Math.min(SENSOR_H - 1, Math.round(py)));
      if (cx < x0) x0 = cx;
      if (cx > x1) x1 = cx;
      if (cy < y0) y0 = cy;
      if (cy > y1) y1 = cy;
    }
    let cnt = 0;
    for (let y = y0; y <= y1; y++) {
      const py = y + 0.5;
      for (let x = x0; x <= x1; x++) {
        if (pointInQuad(x + 0.5, py, poly)) cnt++;
      }
    }
    return cnt;
  }

  function quadAreaPct(poly) {
    return (100 * quadAreaPx(poly)) / PIXEL_COUNT;
  }

  function translateQuadClamped(poly, dsx, dsy) {
    if (!Array.isArray(poly) || poly.length < 3) return null;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const [px, py] of poly) {
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
    }
    const cdx = Math.max(-minX, Math.min(SENSOR_W - 1 - maxX, Math.round(dsx)));
    const cdy = Math.max(-minY, Math.min(SENSOR_H - 1 - maxY, Math.round(dsy)));
    return poly.map(([px, py]) => [px + cdx, py + cdy]);
  }

  function bedRoiEquals(a, b) {
    if (a === b) return true;
    if (!a || !b) return false;
    if (a.x0 !== b.x0 || a.y0 !== b.y0 || a.x1 !== b.x1 || a.y1 !== b.y1) return false;
    if ((a.source || "manual") !== (b.source || "manual")) return false;
    const pa = Array.isArray(a.polygon) ? a.polygon : null;
    const pb = Array.isArray(b.polygon) ? b.polygon : null;
    if (!pa && !pb) return true;
    if (!pa || !pb || pa.length !== pb.length) return false;
    for (let i = 0; i < pa.length; i++) {
      if (pa[i][0] !== pb[i][0] || pa[i][1] !== pb[i][1]) return false;
    }
    return true;
  }

  function drawSensorPolygon(poly, scaleX, scaleY, stroke, fill, dash, label, cw) {
    if (!Array.isArray(poly) || poly.length < 3) return;
    const pts = poly.map(([sx, sy]) => {
      const d = sensorToDisplay(sx, sy);
      return [(d.dx + 0.5) * scaleX, (d.dy + 0.5) * scaleY];
    });
    let minX = Infinity, minY = Infinity;
    for (const [px, py] of pts) {
      if (px < minX) minX = px;
      if (py < minY) minY = py;
    }

    oCtx.save();
    oCtx.beginPath();
    oCtx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) oCtx.lineTo(pts[i][0], pts[i][1]);
    oCtx.closePath();
    if (fill) {
      oCtx.fillStyle = fill;
      oCtx.fill();
    }
    oCtx.strokeStyle = stroke;
    oCtx.lineWidth = 2;
    if (dash) oCtx.setLineDash(dash);
    oCtx.stroke();

    if (label) {
      oCtx.setLineDash([]);
      oCtx.font = "600 12.5px Inter, Microsoft YaHei UI, sans-serif";
      const tw = oCtx.measureText(label).width + 12;
      const bx = Math.min(cw - tw - 4, Math.max(4, minX));
      const by = minY > 24 ? minY - 22 : minY + 4;
      oCtx.fillStyle = "rgba(8, 12, 18, 0.84)";
      oCtx.fillRect(bx, by, tw, 20);
      oCtx.fillStyle = stroke;
      oCtx.fillText(label, bx + 6, by + 14);
    }
    oCtx.restore();
  }

  function drawBedDraftQuad(poly, scaleX, scaleY) {
    if (!Array.isArray(poly) || poly.length < 3) return;
    const pts = poly.map(([sx, sy]) => {
      const d = sensorToDisplay(sx, sy);
      return [(d.dx + 0.5) * scaleX, (d.dy + 0.5) * scaleY];
    });
    oCtx.save();
    oCtx.beginPath();
    oCtx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) oCtx.lineTo(pts[i][0], pts[i][1]);
    oCtx.closePath();
    oCtx.fillStyle = "rgba(34, 211, 238, 0.14)";
    oCtx.fill();
    oCtx.strokeStyle = "#22d3ee";
    oCtx.lineWidth = 2.2;
    oCtx.stroke();

    for (let i = 0; i < pts.length; i++) {
      const active = i === state.bedHoverHandle || (state.bedDragMode === "vertex" && i === state.bedDragIdx);
      const r = active ? 7.5 : 6;
      oCtx.beginPath();
      oCtx.arc(pts[i][0], pts[i][1], r, 0, Math.PI * 2);
      oCtx.fillStyle = active ? "#ecfeff" : "#22d3ee";
      oCtx.fill();
      oCtx.strokeStyle = "#082f49";
      oCtx.lineWidth = 2;
      oCtx.stroke();
    }
    oCtx.restore();
  }

  function drawSensorBox(box, scaleX, scaleY, stroke, fill, dash, label, cw) {
    const p0 = sensorToDisplay(box.x0, box.y0);
    const p1 = sensorToDisplay(box.x1, box.y1);
    const rx = Math.min(p0.dx, p1.dx) * scaleX;
    const ry = Math.min(p0.dy, p1.dy) * scaleY;
    const rw = (Math.abs(p1.dx - p0.dx) + 1) * scaleX;
    const rh = (Math.abs(p1.dy - p0.dy) + 1) * scaleY;

    oCtx.save();
    oCtx.strokeStyle = stroke;
    oCtx.lineWidth = 2;
    if (dash) oCtx.setLineDash(dash);
    oCtx.strokeRect(rx, ry, rw, rh);
    if (fill) {
      oCtx.fillStyle = fill;
      oCtx.fillRect(rx, ry, rw, rh);
    }
    if (label) {
      oCtx.setLineDash([]);
      oCtx.font = "600 13px Inter, Microsoft YaHei UI, sans-serif";
      const tw = oCtx.measureText(label).width + 12;
      const bx = Math.min(cw - tw - 4, Math.max(4, rx));
      const by = ry > 26 ? ry - 24 : ry + 4;
      oCtx.fillStyle = "rgba(8, 12, 18, 0.84)";
      oCtx.fillRect(bx, by, tw, 21);
      oCtx.fillStyle = stroke;
      oCtx.fillText(label, bx + 6, by + 15);
    }
    oCtx.restore();
  }

  function drawSceneSeparationMask(an, cw, ch) {
    const sep = an && an.scene_separation ? an.scene_separation : null;
    if (el.sceneSepBadge) {
      let badgeTxt = "人 — · 床 —";
      if (sep) {
        const eng = an.engine_backend === "ml" ? "AI" : "规则";
        badgeTxt = eng + " 人" + sep.person_pixels + " · 床" + sep.bed_pixels;
      } else if (an && an.engine_backend === "heuristic") {
        badgeTxt = state.perceptionBackend === "ml" ? "ML已回退规则" : "规则内核";
      }
      if (badgeTxt !== state.lastSepBadgeText) {
        state.lastSepBadgeText = badgeTxt;
        el.sceneSepBadge.textContent = badgeTxt;
      }
    }
    if (!state.showSceneSeparation || !sep || !sep.mask_40x30_b64 || !sepCtx) return;

    const maskW = Number(sep.mask_w) || 40;
    const maskH = Number(sep.mask_h) || 30;
    let rawStr;
    try {
      rawStr = window.atob(sep.mask_40x30_b64);
    } catch (_err) {
      return;
    }
    if (rawStr.length < maskW * maskH) return;

    const { w: dispW, h: dispH } = getDisplayDims();
    if (sepCanvas.width !== dispW || sepCanvas.height !== dispH || !sepImgData) {
      sepCanvas.width = dispW;
      sepCanvas.height = dispH;
      sepImgData = sepCtx.createImageData(dispW, dispH);
      sepData32 = new Uint32Array(sepImgData.data.buffer);
    }

    const len = dispW * dispH;
    for (let dy = 0; dy < dispH; dy++) {
      const rowOff = dy * dispW;
      for (let dx = 0; dx < dispW; dx++) {
        const s = displayToSensor(dx, dy);
        const mx = s.sx >> 2;
        const my = s.sy >> 2;
        const val = mx < maskW && my < maskH ? rawStr.charCodeAt(my * maskW + mx) : 0;
        if (val === 1) {
          sepData32[rowOff + dx] = (72 << 24) | (248 << 16) | (189 << 8) | 56;
        } else if (val === 2) {
          sepData32[rowOff + dx] = (92 << 24) | (38 << 16) | (132 << 8) | 251;
        } else {
          sepData32[rowOff + dx] = 0;
        }
      }
    }
    if (sepData32.length >= len) {
      sepCtx.putImageData(sepImgData, 0, 0);
      oCtx.save();
      oCtx.imageSmoothingEnabled = false;
      oCtx.drawImage(sepCanvas, 0, 0, cw, ch);
      oCtx.restore();
    }
  }

  function drawAnalyticsOverlays(scaleX, scaleY, cw, ch) {
    const an = state.lastAnalytics;
    const bed = state.bedRoi;

    drawSceneSeparationMask(an, cw, ch);

    if (bed && !state.drawingBedRoi) {
      const bedQuad = bedToQuad(bed);
      const pct = bedQuad ? Math.round(quadAreaPct(bedQuad)) : 0;
      const bedLabel = `床区 ${pct}%`;
      drawSensorPolygon(
        bedQuad,
        scaleX,
        scaleY,
        "#818cf8",
        "rgba(99, 102, 241, 0.10)",
        [6, 4],
        bedLabel,
        cw
      );
    }

    // Live preview during 30s install self-check
    const ic = state.installCheck;
    if (!state.drawingBedRoi && ic && ic.active && ic.auto_bed && ic.auto_bed.bed_roi) {
      const icQuad = bedToQuad(ic.auto_bed.bed_roi);
      drawSensorPolygon(
        icQuad,
        scaleX,
        scaleY,
        "#22d3ee",
        "rgba(34, 211, 238, 0.12)",
        [5, 3],
        `识别中 ${Math.round(Number(ic.progress_pct || 0))}%`,
        cw
      );
    }

    // Floor reference line shown in side_angled mode
    const mount = state.mountMode;
    const floorRatio = (an && an.config && an.config.floor_zone_y_ratio) || 0.62;
    if (mount === "side_angled") {
      const fySensor = Math.round(SENSOR_H * floorRatio);
      const a = sensorToDisplay(0, fySensor);
      const b = sensorToDisplay(SENSOR_W - 1, fySensor);
      oCtx.save();
      oCtx.strokeStyle = "rgba(245, 158, 11, 0.28)";
      oCtx.lineWidth = 1;
      oCtx.setLineDash([4, 6]);
      oCtx.beginPath();
      oCtx.moveTo((a.dx + 0.5) * scaleX, (a.dy + 0.5) * scaleY);
      oCtx.lineTo((b.dx + 0.5) * scaleX, (b.dy + 0.5) * scaleY);
      oCtx.stroke();
      oCtx.restore();
    }

    if (!an || !Array.isArray(an.tracks)) return;

    for (const tr of an.tracks) {
      let color = "#38bdf8";
      if (tr.fall_state === "FALL_CONFIRMED") color = "#ef4444";
      else if (tr.fall_state === "FALL_SUSPECTED") color = "#f59e0b";
      else if (tr.role === "CAREGIVER") color = "#c084fc";
      else if (tr.role === "ASSESSOR") color = "#22d3ee";
      else if (tr.posture === "LYING_IN_BED") color = "#34d399";

      // Trajectory polyline
      if (state.showTrails && Array.isArray(tr.trail) && tr.trail.length >= 2) {
        oCtx.save();
        oCtx.strokeStyle = color;
        oCtx.globalAlpha = 0.6;
        oCtx.lineWidth = 1.8;
        oCtx.beginPath();
        tr.trail.forEach((pt, i) => {
          const d = sensorToDisplay(pt[0], pt[1]);
          const px = (d.dx + 0.5) * scaleX;
          const py = (d.dy + 0.5) * scaleY;
          if (i === 0) oCtx.moveTo(px, py);
          else oCtx.lineTo(px, py);
        });
        oCtx.stroke();
        oCtx.restore();
      }

      const vis = state.smoothMotion && state.mode === "live" ? state.visualTracks.get(tr.id) : null;
      const [x0, y0, x1, y1] = vis ? vis.bbox : tr.bbox;
      const p0 = sensorToDisplay(x0, y0);
      const p1 = sensorToDisplay(x1, y1);
      const rx = Math.min(p0.dx, p1.dx) * scaleX;
      const ry = Math.min(p0.dy, p1.dy) * scaleY;
      const rw = (Math.abs(p1.dx - p0.dx) + 1) * scaleX;
      const rh = (Math.abs(p1.dy - p0.dy) + 1) * scaleY;

      oCtx.save();
      oCtx.strokeStyle = color;
      oCtx.lineWidth = tr.fall_state === "FALL_CONFIRMED" ? 3 : 2;
      if (tr.occluded) oCtx.setLineDash([4, 3]);
      oCtx.strokeRect(rx, ry, rw, rh);
      if (tr.fall_state === "FALL_CONFIRMED") {
        oCtx.fillStyle = "rgba(239, 68, 68, 0.16)";
        oCtx.fillRect(rx, ry, rw, rh);
      }

      // Head peak dot
      const headPt = vis && vis.head ? vis.head : tr.head;
      if (Array.isArray(headPt) && headPt.length === 2) {
        const hd = sensorToDisplay(headPt[0], headPt[1]);
        const hx = (hd.dx + 0.5) * scaleX;
        const hy = (hd.dy + 0.5) * scaleY;
        oCtx.fillStyle = "#fde047";
        oCtx.beginPath();
        oCtx.arc(hx, hy, 3.5, 0, Math.PI * 2);
        oCtx.fill();
        oCtx.strokeStyle = "#0b0f14";
        oCtx.lineWidth = 1;
        oCtx.stroke();
      }

      const roleTxt = ROLE_LABELS[tr.role] || tr.role;
      const posTxt = POSTURE_LABELS[tr.posture] || tr.posture;
      const fallTxt =
        tr.fall_state === "FALL_CONFIRMED"
          ? ` 跌倒 ${Math.round(tr.fall_confidence * 100)}%`
          : tr.fall_state === "FALL_SUSPECTED"
          ? " 疑似跌倒"
          : "";
      const label = `#${tr.id} ${roleTxt}·${posTxt} ${tr.max_temp_c.toFixed(1)}°C${fallTxt}`;

      oCtx.setLineDash([]);
      oCtx.font = "600 13px Inter, Microsoft YaHei UI, sans-serif";
      const tw = oCtx.measureText(label).width + 12;
      const lx = Math.min(cw - tw - 4, Math.max(4, rx));
      const ly = ry > 26 ? ry - 24 : Math.min(ch - 24, ry + 4);
      oCtx.fillStyle = tr.fall_state === "FALL_CONFIRMED" ? "rgba(153, 27, 27, 0.94)" : "rgba(10, 14, 21, 0.86)";
      oCtx.fillRect(lx, ly, tw, 22);
      oCtx.fillStyle = tr.fall_state === "FALL_CONFIRMED" ? "#fef2f2" : color;
      oCtx.fillText(label, lx + 6, ly + 15.5);
      oCtx.restore();
    }
  }

  function renderOverlays() {
    const cw = el.overlayCanvas.width;
    const ch = el.overlayCanvas.height;
    oCtx.clearRect(0, 0, cw, ch);
    if (!state.displayTempC) return;

    const { w: dispW, h: dispH } = getDisplayDims();
    const scaleX = cw / dispW;
    const scaleY = ch / dispH;

    // 0. Business Analytics Overlays
    if (state.algoEnabled) {
      drawAnalyticsOverlays(scaleX, scaleY, cw, ch);
    }

    if (state.drawingBedRoi) {
      const ab = state.autoBedState;
      if (state.autoBedLiveActive && ab && ab.active && ab.result && ab.result.bed_roi) {
        drawSensorPolygon(
          bedToQuad(ab.result.bed_roi),
          scaleX,
          scaleY,
          "#22d3ee",
          "rgba(34, 211, 238, 0.14)",
          [5, 3],
          `识别中 ${Math.round(Number(ab.progress_pct || 0))}%`,
          cw
        );
      } else if (state.bedRoiDraft) {
        drawBedDraftQuad(state.bedRoiDraft, scaleX, scaleY);
      }
    }

    // 1. Measurement ROI
    if (state.roi) {
      const p0 = sensorToDisplay(state.roi.x0, state.roi.y0);
      const p1 = sensorToDisplay(state.roi.x1, state.roi.y1);
      const rx = Math.min(p0.dx, p1.dx) * scaleX;
      const ry = Math.min(p0.dy, p1.dy) * scaleY;
      const rw = (Math.abs(p1.dx - p0.dx) + 1) * scaleX;
      const rh = (Math.abs(p1.dy - p0.dy) + 1) * scaleY;

      oCtx.save();
      oCtx.strokeStyle = "#34d399";
      oCtx.lineWidth = 1.8;
      oCtx.setLineDash([5, 4]);
      oCtx.strokeRect(rx, ry, rw, rh);
      oCtx.fillStyle = "rgba(52, 211, 153, 0.09)";
      oCtx.fillRect(rx, ry, rw, rh);
      oCtx.restore();

      const sx0 = Math.min(state.roi.x0, state.roi.x1);
      const sx1 = Math.max(state.roi.x0, state.roi.x1);
      const sy0 = Math.min(state.roi.y0, state.roi.y1);
      const sy1 = Math.max(state.roi.y0, state.roi.y1);
      let rMin = Infinity, rMax = -Infinity, rSum = 0, rCnt = 0;
      for (let y = sy0; y <= sy1; y++) {
        for (let x = sx0; x <= sx1; x++) {
          const v = state.displayTempC[y * SENSOR_W + x];
          if (v < rMin) rMin = v;
          if (v > rMax) rMax = v;
          rSum += v;
          rCnt++;
        }
      }
      if (rCnt > 0) {
        const roiText = `ROI ${rMin.toFixed(1)}~${rMax.toFixed(1)}°C (均 ${(rSum / rCnt).toFixed(1)}°C)`;
        el.statRoiWrap.hidden = false;
        el.statRoi.textContent = `${rMin.toFixed(1)}~${rMax.toFixed(1)}°C`;

        oCtx.save();
        oCtx.font = "11.5px Consolas, monospace";
        const tw = oCtx.measureText(roiText).width + 10;
        const bx = Math.min(cw - tw - 4, Math.max(4, rx));
        const by = ry > 22 ? ry - 20 : ry + 4;
        oCtx.fillStyle = "rgba(7, 13, 20, 0.86)";
        oCtx.fillRect(bx, by, tw, 17);
        oCtx.fillStyle = "#6ee7b7";
        oCtx.fillText(roiText, bx + 5, by + 12.5);
        oCtx.restore();
      }
    } else {
      el.statRoiWrap.hidden = true;
    }

    // 2. Pinned points
    state.pins.forEach((pin, idx) => {
      const { dx, dy } = sensorToDisplay(pin.sx, pin.sy);
      const cx = (dx + 0.5) * scaleX;
      const cy = (dy + 0.5) * scaleY;
      const temp = getTempAt(pin.sx, pin.sy);
      const label = `P${idx + 1} ${temp.toFixed(1)}°C`;

      oCtx.save();
      oCtx.strokeStyle = "#38bdf8";
      oCtx.lineWidth = 1.8;
      oCtx.beginPath();
      oCtx.arc(cx, cy, 5.5, 0, Math.PI * 2);
      oCtx.stroke();
      oCtx.beginPath();
      oCtx.moveTo(cx - 9, cy); oCtx.lineTo(cx + 9, cy);
      oCtx.moveTo(cx, cy - 9); oCtx.lineTo(cx, cy + 9);
      oCtx.stroke();

      oCtx.font = "600 11.5px Consolas, monospace";
      const tw = oCtx.measureText(label).width + 10;
      const lx = cx + 10 + tw > cw ? cx - tw - 10 : cx + 10;
      const ly = Math.max(18, Math.min(ch - 6, cy - 6));
      oCtx.fillStyle = "rgba(10, 14, 21, 0.86)";
      oCtx.fillRect(lx, ly - 13, tw, 17);
      oCtx.fillStyle = "#e0f2fe";
      oCtx.fillText(label, lx + 5, ly - 1);
      oCtx.restore();
    });

    // 3. Hover crosshair (chip appears dynamically only while hovering)
    if (state.hoverSensor) {
      const { sx, sy } = state.hoverSensor;
      const { dx, dy } = sensorToDisplay(sx, sy);
      const cx = (dx + 0.5) * scaleX;
      const cy = (dy + 0.5) * scaleY;
      const temp = getTempAt(sx, sy);
      const rawTemp = state.rawPixelsDk ? state.rawPixelsDk[sy * SENSOR_W + sx] * 0.1 - KELVIN_OFFSET : temp;

      el.hoverReadout.hidden = false;
      const hoverAlpha = state.hasPersonAlpha ? bufAlphaF[sy * SENSOR_W + sx] : 1.0;
      if (state.outputMode === "person_only" && state.hasPersonAlpha && hoverAlpha < 0.08) {
        el.hoverReadout.textContent = `(${sx},${sy}) 背景已剔除 [原 ${rawTemp.toFixed(1)}°]`;
      } else {
        el.hoverReadout.textContent =
          `(${sx},${sy}) ${temp.toFixed(1)}°C` +
          (state.spatialFilter !== "none" || state.temporalAlpha < 1 ? ` [原 ${rawTemp.toFixed(1)}°]` : "");
      }

      oCtx.save();
      oCtx.strokeStyle = "rgba(253, 224, 71, 0.78)";
      oCtx.lineWidth = 1;
      oCtx.beginPath();
      oCtx.moveTo(cx - 10, cy); oCtx.lineTo(cx + 10, cy);
      oCtx.moveTo(cx, cy - 10); oCtx.lineTo(cx, cy + 10);
      oCtx.stroke();
      oCtx.restore();
    } else {
      el.hoverReadout.hidden = true;
    }
  }

  // ---------------------------------------------------------------------------
  // 7. Analytics & Event Timeline UI Updaters
  // ---------------------------------------------------------------------------
  function applyBusinessAnalyticsUI(an, forceDom = false) {
    state.lastAnalytics = an || null;
    if (!an) return;

    const nowMs = performance.now();
    if (!forceDom && state.mode === "live" && nowMs - state.lastDomUpdateMs < 180) {
      return;
    }
    state.lastDomUpdateMs = nowMs;

    // Frames can predate a settings change. Only the scoped config API fills the controls.
    el.tabPaneAlgo.classList.remove('awaiting-frame');

    if (typeof an.ambient_c === "number") {
      el.statAmb.textContent = `${an.ambient_c.toFixed(1)}°C`;
    }
    if (typeof an.proc_ms === "number") {
      el.statProcMs.textContent = `${an.proc_ms.toFixed(1)} ms`;
    }

    // Active alert banner + subtle tab indicator dot
    const alerts = Array.isArray(an.alerts) ? an.alerts : [];
    const hasCrit = alerts.some((a) => a.level === "critical");
    el.tabAlgoDot.hidden = !(alerts.length > 0 && hasCrit);

    if (alerts.length > 0 && state.algoEnabled) {
      el.algoAlertBanner.hidden = false;
      el.algoAlertBanner.className = hasCrit ? "banner banner-alert" : "banner banner-alert warn-only";
      replaceNodeChildren(el.algoAlertBanner);
      for (const a of alerts) {
        const line = document.createElement("div");
        line.textContent = a.text;
        el.algoAlertBanner.appendChild(line);
      }
    } else {
      el.algoAlertBanner.hidden = true;
    }

    // Presence & Roles
    const tracks = Array.isArray(an.tracks) ? an.tracks : [];
    const nPeople = an.person_count || 0;
    el.badgePersonCount.textContent = `${nPeople} 人`;
    el.badgePersonCount.className = `count-pill mono ${nPeople >= 2 ? "multi" : ""}`;

    const roleCounts = {};
    for (const t of tracks) {
      const lbl = ROLE_LABELS[t.role] || t.role;
      roleCounts[lbl] = (roleCounts[lbl] || 0) + 1;
    }
    const roleDesc = Object.entries(roleCounts)
      .map(([k, v]) => `${k} ${v}`)
      .join(" · ");
    el.kpiPersonRoles.textContent = roleDesc ? `在场目标：${roleDesc}` : "视野内暂无人员";
    el.targetsBlock.hidden = tracks.length === 0;

    // Bed occupancy cell (fused with millimeter-wave radar when live & fresh)
    const bed = an.bed || {};
    const fusion = an.fusion || null;
    const bState = bed.state || "NO_BED_ROI";
    el.cellBedStatus.classList.remove("alert-danger", "alert-warn");
    if (fusion && fusion.radar_fresh && fusion.spoof_suspected) {
      el.kpiBedState.textContent = "疑似非活体热源";
      el.kpiBedState.className = "cell-value err";
      el.cellBedStatus.classList.add("alert-danger");
      el.kpiBedMeta.textContent = `雷达无在床体征 (${fusion.spoof_streak_s || 0}s)`;
    } else if (fusion && fusion.radar_fresh && fusion.bed_source === "RADAR_OCCLUSION_RESCUE") {
      el.kpiBedState.textContent = "在床（雷达兜底）";
      el.kpiBedState.className = "cell-value ok";
      el.kpiBedMeta.textContent = "厚被遮挡 · 毫米波心肺体征确认在床";
    } else if (fusion && fusion.radar_fresh && fusion.bed_source === "RADAR_ASSIST") {
      const rInBed = fusion.fused_bed_state === "IN_BED";
      const rEmpty = fusion.fused_bed_state === "EMPTY";
      el.kpiBedState.textContent = rInBed ? "雷达确认在床" : (rEmpty ? "未标定 · 视野无人" : "雷达确认离床");
      el.kpiBedState.className = "cell-value " + (rInBed ? "ok" : (rEmpty ? "" : "warn"));
      const td = state.radarLatest && state.radarLatest.today;
      el.kpiBedMeta.textContent = td && td.total_samples > 0
        ? `雷达辅助 · 今日在床 ${td.in_bed_pct}% · 有效离床 ${td.off_bed_episodes} 次`
        : (bed.bed_calibrated ? "热像暂未更新 · 雷达接管" : "待标定床区 · 雷达辅助中");
    } else {
      el.kpiBedState.textContent = BED_STATE_LABELS[bState] || bState;
      el.kpiBedState.className =
        "cell-value " +
        (bState === "IN_BED" ? "ok" : bState === "BED_EDGE" || bState === "OUT_OF_BED" ? "warn" : "");
      const dualTag = fusion && fusion.radar_fresh && fusion.bed_source === "DUAL_CONSENSUS" ? " · 双模确认" : "";
      el.kpiBedMeta.textContent = bed.bed_calibrated
        ? `在床率 ${bed.bed_occupancy_pct}% · 自主离床 ${bed.autonomous_bed_exit_count} 次${dualTag}`
        : `待标定床区${dualTag}`;
    }

    if (fusion) {
      applyRadarVitalsUI(state.radarLatest, fusion);
    }

    // Fall safety cell
    const fall = an.fall || {};
    const fState = fall.state || "NORMAL";
    el.cellFallStatus.classList.remove("alert-danger", "alert-warn");
    if (fState === "FALL_CONFIRMED") {
      el.kpiFallState.textContent = "确认跌倒告警";
      el.kpiFallState.className = "cell-value err";
      el.cellFallStatus.classList.add("alert-danger");
    } else if (fState === "FALL_SUSPECTED") {
      el.kpiFallState.textContent = "疑似跌倒";
      el.kpiFallState.className = "cell-value warn";
      el.cellFallStatus.classList.add("alert-warn");
    } else {
      el.kpiFallState.textContent = "安全正常";
      el.kpiFallState.className = "cell-value ok";
    }
    el.kpiFallMeta.textContent = `置信度 ${Math.round((fall.max_confidence || 0) * 100)}% · 累计 ${fall.confirmed_falls_total || 0} 次`;

    if (el.railFallVal) {
      el.railFallVal.textContent = fState === "FALL_CONFIRMED" ? "确认跌倒" : fState === "FALL_SUSPECTED" ? "疑似跌倒" : "正常";
      el.railFallVal.className = "rm-v " + (fState === "FALL_CONFIRMED" ? "err" : fState === "FALL_SUSPECTED" ? "warn" : "ok");
    }
    if (el.railBedVal) {
      el.railBedVal.textContent = el.kpiBedState.textContent.replace("雷达确认", "");
      el.railBedVal.className = "rm-v " + (
        el.kpiBedState.classList.contains("err") ? "err" :
        el.kpiBedState.classList.contains("warn") ? "warn" :
        el.kpiBedState.classList.contains("ok") ? "ok" : ""
      );
    }

    // Track chips
    replaceNodeChildren(el.trackList);
    for (const tr of tracks) {
      const chip = document.createElement("div");
      chip.className = `track-chip ${tr.fall_state !== "NORMAL" ? "fall" : ""}`;

      const left = document.createElement("span");
      const tag = document.createElement("span");
      const tagCls =
        tr.fall_state !== "NORMAL"
          ? "fall"
          : tr.role === "CAREGIVER"
          ? "caregiver"
          : tr.role === "ASSESSOR"
          ? "assessor"
          : "patient";
      tag.className = `track-tag ${tagCls}`;
      tag.textContent = `#${tr.id} ${ROLE_LABELS[tr.role] || tr.role}`;
      const posSpan = document.createElement("span");
      posSpan.style.marginLeft = "6px";
      posSpan.textContent = POSTURE_LABELS[tr.posture] || tr.posture;
      left.appendChild(tag);
      left.appendChild(posSpan);

      const right = document.createElement("span");
      right.className = "mono muted";
      const ovTxt = state.bedRoi ? ` · 床${Math.round(tr.bed_overlap * 100)}%` : "";
      right.textContent = `${tr.max_temp_c.toFixed(1)}°C · ${tr.speed_px_s.toFixed(0)}px/s${ovTxt}`;

      chip.appendChild(left);
      chip.appendChild(right);
      el.trackList.appendChild(chip);
    }

    if (!state.auditReport && Array.isArray(an.recent_events)) {
      renderEventTimeline(an.recent_events, false);
    }
  }

  function renderTimelineMarkers(events) {
    replaceNodeChildren(el.timelineMarkers);
    if (!Array.isArray(events) || !events.length || state.replayTotal <= 1) return;
    const denom = Math.max(1, state.replayTotal - 1);
    const frag = document.createDocumentFragment();
    for (const ev of events) {
      const fIdx = Number(ev.frame_index || 0);
      const pct = Math.max(0, Math.min(100, (fIdx / denom) * 100));
      const tick = document.createElement("span");
      tick.className = `tl-tick sev-${ev.severity || "info"}`;
      tick.style.left = `${pct}%`;
      const wt = ev.wall_time || (Array.isArray(state.replayTimes) && formatHhmmss(state.replayTimes[fIdx])) || "";
      tick.title = `${wt ? wt + " · " : ""}${ev.title || ev.event_type} (#${fIdx + 1})`;
      frag.appendChild(tick);
    }
    el.timelineMarkers.appendChild(frag);
  }

  function highlightActiveTimelineItem() {
    el.eventTimeline.querySelectorAll(".event-item").forEach((item) => {
      const fIdx = Number(item.dataset.frameIndex);
      item.classList.toggle("active-frame", state.mode === "replay" && Number.isFinite(fIdx) && fIdx === state.replayIndex);
    });
  }

  function renderEventTimeline(events, isBatchAudit) {
    const list = Array.isArray(events) ? [...events].reverse() : [];
    const sig = `${isBatchAudit ? "B" : "L"}:${list.length}:${list.length ? `${list[0].frame_index}:${list[0].event_type}:${list[list.length - 1].frame_index}:${list[0].wall_time || ""}` : "0"}`;
    if (sig === state.lastEventSig) return;
    state.lastEventSig = sig;
    el.eventCountBadge.textContent = `${list.length} 条`;

    if (isBatchAudit) {
      renderTimelineMarkers(events);
    }

    if (!list.length) {
      replaceNodeChildren(el.eventTimeline);
      const p = document.createElement("p");
      p.className = "empty-hint";
      p.textContent = "暂无异常与关键事件。在归档回放中执行「算法跑批」后，点击事件可直达对应证据帧。";
      el.eventTimeline.appendChild(p);
      return;
    }

    const frag = document.createDocumentFragment();
    for (const ev of list) {
      const item = document.createElement("button");
      item.type = "button";
      item.className = `event-item sev-${ev.severity || "info"}`;
      const fIdx = Number(ev.frame_index || 0);
      item.dataset.frameIndex = String(ev.frame_index != null ? ev.frame_index : "");

      const top = document.createElement("div");
      top.className = "event-top";
      const titleSpan = document.createElement("span");
      titleSpan.textContent = ev.title || ev.event_type;
      const metaSpan = document.createElement("span");
      metaSpan.className = "event-meta mono";
      const wt = ev.wall_time || (state.mode === "replay" && Array.isArray(state.replayTimes) ? formatHhmmss(state.replayTimes[fIdx]) : "");
      metaSpan.textContent = wt
        ? `${wt} · #${fIdx + 1}`
        : `#${fIdx + 1} · ${Number(ev.timestamp_s || 0).toFixed(1)}s`;
      top.appendChild(titleSpan);
      top.appendChild(metaSpan);

      const det = document.createElement("div");
      det.className = "event-detail";
      det.textContent = ev.detail || "";

      item.appendChild(top);
      item.appendChild(det);

      if (isBatchAudit && state.mode === "replay") {
        item.title = `点击跳转至 ${wt ? wt + " · " : ""}第 ${fIdx + 1} 帧`;
        item.addEventListener("click", () => {
          stopReplayTimer();
          loadReplayFrame(fIdx, true);
        });
      }
      frag.appendChild(item);
    }
    replaceNodeChildren(el.eventTimeline, frag);
    highlightActiveTimelineItem();
  }

  function currentScope() {
    if (state.mode === 'replay') return state.replayDatasetId;
    return state.activeDeviceId && !state.switchingDevice ? `device:${state.activeDeviceId}` : '';
  }

  // Each visit gets its own identity, including A → B → A while a write is in flight.
  let settings = {};
  const pendingWrites = new Map();

  function updateBedActions() {
    const ready = settings.phase === 'ready' && !!state.displayTempC;
    el.btnDrawBedRoi.disabled = el.btnBannerCalibrate.disabled = !ready;
    if (el.btnBannerAutoBed) el.btnBannerAutoBed.disabled = !ready;
    el.uncalibratedBanner.hidden = !ready || !!state.bedRoi || state.drawingBedRoi;
    syncInstallCheckBedActions();
  }

  function syncInstallCheckBedActions() {
    if (!el.installCheckAutoBedActions) return;
    const ic = state.installCheck;
    const ab = ic && ic.auto_bed;
    const canOffer = Boolean(
      ic &&
      !ic.active &&
      ab &&
      ab.ok &&
      ab.bed_roi &&
      !bedRoiEquals(state.bedRoi, ab.bed_roi)
    );
    el.installCheckAutoBedActions.hidden = !canOffer;
    if (canOffer && el.installCheckAutoBedSummary) {
      el.installCheckAutoBedSummary.textContent = `拟合床区 · 占比 ${Number(ab.bed_area_pct || 0).toFixed(1)}%`;
    }
  }

  function updateAlgoButton() {
    const raw = state.outputMode === 'raw';
    const value = settings.config ? (state.algoEnabled ? '开' : '关') : '—';
    el.btnAlgoEnabled.textContent = `${raw ? '算法' : '叠加'} · ${value}`;
    el.btnAlgoEnabled.title = raw ? '开启或关闭本地算法' : '仅显示或隐藏画面叠加，不修改本地算法开关';
    el.btnAlgoEnabled.classList.toggle('active', state.algoEnabled);
    el.btnAlgoEnabled.setAttribute('aria-pressed', String(state.algoEnabled));
  }

  function showSettings(phase, message, tone = phase) {
    settings.phase = phase;
    const cfg = settings.config;
    const locked = phase !== 'ready';
    el.configStatus.textContent = message;
    el.configStatus.dataset.state = tone;
    el.btnReloadConfig.hidden = phase !== 'error';
    el.selectMountMode.disabled = el.btnAlgoEnabled.disabled = locked;
    if (el.selectPerceptionBackend) el.selectPerceptionBackend.disabled = locked;
    if (el.selectDeviceProfile) el.selectDeviceProfile.disabled = locked;
    el.btnClearBedRoi.disabled = locked || !(cfg && cfg.bed_roi);
    el.btnAlgoReset.disabled = !currentScope();
    if (el.selectOutputMode) {
      const disablePersonViews = locked && Boolean(state.lastAnalytics && state.lastAnalytics.enabled === false);
      for (const opt of el.selectOutputMode.options) {
        if (opt.value !== 'raw') opt.disabled = disablePersonViews;
      }
    }
    state.bedRoi = cfg && cfg.bed_roi != null ? cfg.bed_roi : null;
    state.mountMode = cfg && cfg.mount_mode != null ? cfg.mount_mode : '';
    state.perceptionBackend = cfg && cfg.perception_backend ? cfg.perception_backend : 'auto';
    state.deviceProfile = cfg && cfg.device_profile ? cfg.device_profile : 'fixed_dual_modal';
    if (phase !== 'saving') {
      el.selectMountMode.value = state.mountMode;
      if (el.selectPerceptionBackend) el.selectPerceptionBackend.value = state.perceptionBackend;
      if (el.selectDeviceProfile) el.selectDeviceProfile.value = state.deviceProfile;
    }
    const b = state.bedRoi;
    if (b) {
      const q = bedToQuad(b);
      const pct = q ? quadAreaPct(q).toFixed(1) : '0.0';
      const shape = Array.isArray(b.polygon) ? '斜床' : '矩形';
      const srcTag = b.source && b.source !== 'manual' ? '（自动）' : '';
      el.bedRoiHint.textContent = `${shape} · 占比 ${pct}%${srcTag}`;
      el.bedRoiHint.title = `(${b.x0},${b.y0})→(${b.x1},${b.y1}) · 来源 ${b.source || 'manual'}`;
    } else {
      el.bedRoiHint.textContent = cfg ? '床区未标定' : '床区 —';
      el.bedRoiHint.title = '';
    }
    updateAlgoButton();
    updateBedActions();
    renderOverlays();
  }

  async function requestConfig(scope, patch) {
    const url = 'api/analytics/config';
    const res = patch ? await fetch(url, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scope, config: patch }),
    }) : await fetch(`${url}?scope=${encodeURIComponent(scope)}`, { cache: 'no-store' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const cfg = data.config;
    const bed = cfg ? cfg.bed_roi : null;
    const validBed =
      bed === null ||
      (bed &&
        [bed.x0, bed.y0, bed.x1, bed.y1].every(Number.isInteger) &&
        (bed.polygon === undefined ||
          (Array.isArray(bed.polygon) &&
            bed.polygon.length >= 3 &&
            bed.polygon.every((pt) => Array.isArray(pt) && pt.length >= 2 && Number.isInteger(pt[0]) && Number.isInteger(pt[1])))) &&
        (bed.source === undefined || typeof bed.source === 'string'));
    if (data.scope !== scope || (patch && data.ok !== true) || !cfg || typeof cfg.enabled !== 'boolean' ||
        !Array.from(el.selectMountMode.options).some(o => o.value === cfg.mount_mode) ||
        !validBed) {
      throw new Error('配置响应不匹配');
    }
    return cfg;
  }

  async function syncScopeAnalyticsConfig() {
    const scope = currentScope();
    const visit = settings = { scope, config: null };
    const live = state.mode === 'live';
    el.targetKind.textContent = live ? '设备' : '回放';
    el.targetName.textContent = live ? state.activeDeviceId || '待确认' : scope || '暂无本地归档';
    state.algoEnabled = false;
    setBedDrawMode(false);
    if (!scope) {
      showSettings('empty', live ? '等待确认当前设备' : '选择归档后可调整参数');
      return;
    }
    showSettings('loading', '正在读取本地配置…');
    if (pendingWrites.has(scope)) {
      await pendingWrites.get(scope).catch(function () {});
    }
    if (settings !== visit) return;
    try {
      const cfg = await requestConfig(scope);
      if (settings !== visit || scope !== currentScope()) return;
      visit.config = cfg;
      state.algoEnabled = cfg.enabled;
      showSettings('ready', '已读取本地配置');
    } catch (_err) {
      if (settings === visit) showSettings('error', '本地配置读取失败');
    }
  }

  async function saveAnalyticsConfigPatch(patch) {
    const visit = settings;
    const { scope } = visit;
    if (visit.phase !== 'ready' || !scope || scope !== currentScope()) return;
    const field = Object.keys(patch)[0];
    const label = {
      enabled: '算法开关',
      mount_mode: '安装视角',
      bed_roi: '床区',
      perception_backend: '感知引擎',
      device_profile: '设备形态',
    }[field] || '参数';
    showSettings('saving', `正在保存${label}到本机…`);
    const write = requestConfig(scope, patch);
    pendingWrites.set(scope, write);
    let cfg;
    try {
      cfg = await write;
    } catch (_err) {
      if (settings === visit) showSettings('error', `${label}保存失败或未确认，显示上次读取值`);
      return;
    } finally {
      pendingWrites.delete(scope);
    }
    if (settings !== visit || scope !== currentScope()) return;
    visit.config = cfg;
    if (field === 'enabled' || state.outputMode === 'raw') state.algoEnabled = cfg.enabled;
    if (!state.algoEnabled) el.algoAlertBanner.hidden = true;
    const matches = field === 'bed_roi'
      ? (patch.bed_roi ? bedRoiEquals(patch.bed_roi, cfg.bed_roi) : cfg.bed_roi === null)
      : patch[field] === cfg[field];
    if (matches) showSettings('ready', `${label}已保存到本机`, 'success');
    else showSettings('ready', `${label}与提交值不同，已显示本地返回值`, 'warning');
    if (state.mode === 'replay') loadReplayFrame(state.replayIndex, true);
  }

  function updateBedDrawBanner() {
    if (!el.bedDrawBanner) return;
    const busy = Boolean(state.autoBedBusy);
    const liveActive = Boolean(state.autoBedLiveActive);
    const draft = state.bedRoiDraft;

    if (el.btnBedAutoDetect) {
      el.btnBedAutoDetect.textContent = liveActive ? '停止识别' : (busy ? '识别中…' : '自动识别');
      el.btnBedAutoDetect.disabled = busy && !liveActive;
    }
    if (el.btnClearBedInBanner) {
      el.btnClearBedInBanner.hidden = !state.bedRoi || busy || liveActive;
      el.btnClearBedInBanner.disabled = busy || liveActive || settings.phase !== 'ready';
    }

    if (liveActive && state.autoBedState) {
      const pct = Math.round(Number(state.autoBedState.progress_pct || 0));
      const abRes = state.autoBedState.result;
      const areaTxt = abRes && abRes.ok ? ` · 占比 ${Number(abRes.bed_area_pct || 0).toFixed(0)}%` : '';
      if (el.bedDrawInfo) el.bedDrawInfo.textContent = `自动识别中 ${pct}%${areaTxt} · 请单人静卧床上`;
      if (el.btnSaveBedRoi) el.btnSaveBedRoi.disabled = true;
      if (el.bedDrawWarn) el.bedDrawWarn.hidden = true;
      return;
    }

    if (busy) {
      if (el.bedDrawInfo) el.bedDrawInfo.textContent = '正在扫描录像拟合斜床…';
      if (el.btnSaveBedRoi) el.btnSaveBedRoi.disabled = true;
      if (el.bedDrawWarn) el.bedDrawWarn.hidden = true;
      return;
    }

    if (draft) {
      const areaPx = quadAreaPx(draft);
      const areaPct = (100 * areaPx) / PIXEL_COUNT;
      const valid = areaPx >= 16;
      if (el.btnSaveBedRoi) el.btnSaveBedRoi.disabled = !valid;
      if (el.bedDrawInfo) {
        el.bedDrawInfo.textContent = `占比 ${areaPct.toFixed(1)}%（建议 8~85%）· 拖四角微调`;
      }
      let warn = state.bedRoiDraftWarn || '';
      if (!valid) warn = '框选面积过小或顶点共线，请重新拖拽四角。';
      else if (!warn && areaPct < 8.0) warn = '占比偏小（<8%），机位可能偏远或未包全床面。';
      else if (!warn && areaPct > 85.0) warn = '占比偏大（>85%），请避免把过多床外地面框入。';
      if (el.bedDrawWarn) {
        el.bedDrawWarn.textContent = warn;
        el.bedDrawWarn.hidden = !warn;
      }
    } else {
      if (el.btnSaveBedRoi) el.btnSaveBedRoi.disabled = true;
      if (el.bedDrawInfo) el.bedDrawInfo.textContent = '拖拽画面框选床位，或点击自动识别（Esc 取消）';
      if (el.bedDrawWarn) {
        el.bedDrawWarn.textContent = state.bedRoiDraftWarn || '';
        el.bedDrawWarn.hidden = !state.bedRoiDraftWarn;
      }
    }
  }

  function stopAutoBedPolling() {
    if (state.autoBedPollTimer) {
      clearInterval(state.autoBedPollTimer);
      state.autoBedPollTimer = null;
    }
  }

  function setBedDrawMode(active, opts = {}) {
    const next = Boolean(active);
    state.drawingBedRoi = next;
    state.bedDragMode = null;
    state.bedDragIdx = -1;
    state.bedDragOrigPoly = null;
    state.bedHoverHandle = -1;
    state.draggingRoi = false;
    state.dragStart = null;
    if (next) {
      if (opts && opts.draft) {
        state.bedRoiDraft = cloneQuad(opts.draft);
        state.bedRoiDraftSource = opts.source || 'manual';
        state.bedRoiDraftWarn = opts.warning || '';
      } else if (state.bedRoi) {
        state.bedRoiDraft = bedToQuad(state.bedRoi);
        state.bedRoiDraftSource = state.bedRoi.source || 'manual';
        state.bedRoiDraftWarn = '';
      } else {
        state.bedRoiDraft = null;
        state.bedRoiDraftSource = 'manual';
        state.bedRoiDraftWarn = '';
      }
    } else {
      stopAutoBedPolling();
      const wasLive = state.autoBedLiveActive;
      state.autoBedBusy = false;
      state.autoBedLiveActive = false;
      state.autoBedState = null;
      state.bedRoiDraft = null;
      state.bedRoiDraftSource = 'manual';
      state.bedRoiDraftWarn = '';
      if (wasLive && opts && opts.stopLive) {
        fetch('api/analytics/bed/auto_live/stop', { method: 'POST' }).catch(() => {});
      }
    }
    document.body.classList.toggle('bed-editing', next);
    if (!next && el.overlayCanvas) el.overlayCanvas.style.cursor = '';
    el.bedDrawBanner.hidden = !next;
    el.btnDrawBedRoi.classList.toggle('active', next);
    el.btnDrawBedRoiLabel.textContent = next ? '取消标定' : '标定床区';
    el.btnDrawBedRoi.setAttribute('aria-pressed', String(next));
    updateBedDrawBanner();
    updateBedActions();
    renderOverlays();
  }

  async function commitBedRoiDraft() {
    if (!state.drawingBedRoi || !state.bedRoiDraft) return;
    if (quadAreaPx(state.bedRoiDraft) < 16) {
      updateBedDrawBanner();
      return;
    }
    const payload = quadToBedPayload(state.bedRoiDraft, state.bedRoiDraftSource || 'manual');
    setBedDrawMode(false);
    await saveAnalyticsConfigPatch({ bed_roi: payload });
  }

  function applyAutoBedLiveStatus(ab) {
    if (!ab) return;
    if (ab.device_id && state.activeDeviceId && ab.device_id !== state.activeDeviceId) return;
    const wasActive = state.autoBedLiveActive;
    state.autoBedState = ab;
    state.autoBedLiveActive = Boolean(ab.active);

    if (ab.active) {
      state.autoBedBusy = true;
      if (!state.autoBedPollTimer) {
        state.autoBedPollTimer = setInterval(fetchAutoLiveStatus, 450);
      }
      if (state.drawingBedRoi) {
        updateBedDrawBanner();
        renderOverlays();
      }
      return;
    }

    stopAutoBedPolling();
    if (wasActive) {
      state.autoBedBusy = false;
      const res = ab.result;
      if (state.drawingBedRoi) {
        if (res && res.ok && res.bed_roi) {
          state.bedRoiDraft = bedToQuad(res.bed_roi);
          state.bedRoiDraftSource = res.bed_roi.source || 'auto_live';
          state.bedRoiDraftWarn = (Array.isArray(res.warnings) && res.warnings[0]) || '';
        } else if (res) {
          state.bedRoiDraftWarn = res.summary || '未能自动识别床位，请手动拖拽框选。';
        }
        updateBedDrawBanner();
        renderOverlays();
      }
    }
  }

  async function fetchAutoLiveStatus() {
    try {
      const res = await fetch('api/analytics/bed/auto_live/status', { cache: 'no-store' });
      if (!res.ok) return;
      const data = await res.json();
      if (data && data.auto_bed) applyAutoBedLiveStatus(data.auto_bed);
    } catch (_err) {}
  }

  async function triggerAutoBedDetect() {
    if (settings.phase !== 'ready') return;
    if (state.mode === 'replay') {
      const scope = state.replayDatasetId;
      if (!scope) return;
      if (!state.drawingBedRoi) setBedDrawMode(true);
      state.autoBedBusy = true;
      state.bedRoiDraftWarn = '';
      updateBedDrawBanner();
      try {
        const res = await fetch('api/analytics/bed/auto_replay', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ scope, max_samples: 200 }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (state.mode !== 'replay' || state.replayDatasetId !== scope || !state.drawingBedRoi) return;
        const r = data && data.result;
        if (r && r.ok && r.bed_roi) {
          state.bedRoiDraft = bedToQuad(r.bed_roi);
          state.bedRoiDraftSource = r.bed_roi.source || 'auto_replay';
          state.bedRoiDraftWarn = (Array.isArray(r.warnings) && r.warnings[0]) || '';
        } else {
          state.bedRoiDraftWarn = (r && r.summary) || '未能自动识别床位，请手动拖拽框选。';
        }
      } catch (err) {
        if (state.drawingBedRoi) state.bedRoiDraftWarn = `自动识别失败：${err.message}`;
      } finally {
        state.autoBedBusy = false;
        if (state.drawingBedRoi) {
          updateBedDrawBanner();
          renderOverlays();
        }
      }
      return;
    }

    // Live mode: toggle stop if already running, otherwise start 15s capture
    if (state.autoBedLiveActive) {
      try {
        const res = await fetch('api/analytics/bed/auto_live/stop', { method: 'POST' });
        if (res.ok) {
          const data = await res.json();
          if (data && data.auto_bed) applyAutoBedLiveStatus(data.auto_bed);
        }
      } catch (_err) {}
      return;
    }

    if (!state.drawingBedRoi) setBedDrawMode(true);
    state.autoBedBusy = true;
    state.autoBedLiveActive = true;
    state.bedRoiDraftWarn = '';
    updateBedDrawBanner();
    try {
      const res = await fetch('api/analytics/bed/auto_live/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ duration_s: 15, use_radar: true }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (data && data.auto_bed) applyAutoBedLiveStatus(data.auto_bed);
    } catch (err) {
      state.autoBedBusy = false;
      state.autoBedLiveActive = false;
      state.bedRoiDraftWarn = `启动自动识别失败：${err.message}`;
      updateBedDrawBanner();
    }
  }

  async function runDatasetBusinessAudit() {
    if (!state.replayDatasetId) return;
    const auditMode = "auto";
    el.btnAuditDataset.disabled = true;
    el.btnAuditDataset.textContent = "跑批中…";
    el.auditSummaryBox.hidden = false;
    el.auditSummaryBox.textContent = `正在执行离线算法跑批（${state.replayDatasetId}）…`;
    setInspectorTab("algo");
    try {
      const url = `api/datasets/audit?id=${encodeURIComponent(state.replayDatasetId)}&mode=${encodeURIComponent(auditMode)}`;
      const res = await fetch(url);
      const r = await res.json();
      if (!res.ok) throw new Error(r.error || "跑批失败");
      state.auditReport = r;

      applyBusinessAnalyticsUI(
        {
          enabled: true,
          ambient_c: state.lastAnalytics ? state.lastAnalytics.ambient_c : 19.0,
          proc_ms: (r.wall_compute_s * 1000) / Math.max(1, r.processed_frames),
          person_count: r.presence_breakdown.max_persons,
          tracks: state.lastAnalytics ? state.lastAnalytics.tracks : [],
          bed: r.bed,
          fall: {
            state: r.fall.confirmed_falls_total > 0 ? "FALL_CONFIRMED" : "NORMAL",
            max_confidence: r.fall.confirmed_falls_total > 0 ? 0.9 : 0.0,
            confirmed_falls_total: r.fall.confirmed_falls_total,
          },
          ltc: r.ltc,
          alerts: [],
          config: r.config,
        },
        true
      );

      const frag = document.createDocumentFragment();
      const head = document.createElement("div");
      head.className = "mono";
      head.style.cssText = "font-weight:600;color:#bae6fd;margin-bottom:3px;";
      head.textContent = `跑批完成 · ${r.processed_frames} 帧 (${r.elapsed_video_s}s · ${r.compute_fps} FPS)`;
      frag.appendChild(head);

      const line = document.createElement("div");
      line.textContent = `跌倒 ${r.fall.confirmed_falls_total} 次 · 在床率 ${r.bed ? r.bed.bed_occupancy_pct : 0}% · 离床 ${r.bed ? r.bed.autonomous_bed_exit_count : 0} 次 · 事件 ${(r.events || []).length} 条`;
      frag.appendChild(line);
      replaceNodeChildren(el.auditSummaryBox, frag);

      state.lastEventSig = "";
      renderEventTimeline(r.events || [], true);
    } catch (err) {
      el.auditSummaryBox.textContent = `算法跑批失败：${err.message}`;
    } finally {
      el.btnAuditDataset.disabled = false;
      el.btnAuditDataset.textContent = "算法跑批";
    }
  }

  // ---------------------------------------------------------------------------
  // 8. Sparkline Telemetry Charts (Tab 3: Hardware)
  // ---------------------------------------------------------------------------
  function drawSparkline(canvas, seriesList, yPadding = 0.05) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const allVals = [];
    for (const s of seriesList) {
      for (const v of s.values) {
        if (Number.isFinite(v)) allVals.push(v);
      }
    }
    if (allVals.length < 2) {
      ctx.fillStyle = "#526277";
      ctx.font = "11px Consolas, monospace";
      ctx.fillText("等待遥测数据…", 10, h / 2 + 4);
      return null;
    }

    let minV = Math.min(...allVals);
    let maxV = Math.max(...allVals);
    if (maxV - minV < 1e-4) {
      minV -= yPadding;
      maxV += yPadding;
    } else {
      const pad = (maxV - minV) * 0.12;
      minV -= pad;
      maxV += pad;
    }

    ctx.strokeStyle = "rgba(148, 163, 184, 0.1)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    for (const s of seriesList) {
      const vals = s.values;
      const n = vals.length;
      if (n < 2) continue;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = (i / (n - 1)) * (w - 8) + 4;
        const y = h - 5 - ((vals[i] - minV) / (maxV - minV)) * (h - 10);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    return { minV: Math.min(...allVals), maxV: Math.max(...allVals) };
  }

  function updateSparklines(force = false) {
    if (!force && (!state.tuningDrawerOpen || state.activeInspectorTab !== "hardware")) return;
    const nowMs = performance.now();
    if (!force && nowMs - state.lastSparklineMs < 250) return;
    state.lastSparklineMs = nowMs;

    const h = state.history;
    el.chartSamples.textContent = `${h.length} 点`;
    const rVdd = drawSparkline(el.chartVdd, [{ color: "#38bdf8", values: h.map((p) => p.vdd) }], 0.005);
    if (rVdd) el.chartVddRange.textContent = `${rVdd.minV.toFixed(4)} ~ ${rVdd.maxV.toFixed(4)} V`;
    const rTdie = drawSparkline(el.chartTdie, [{ color: "#f59e0b", values: h.map((p) => p.tdie) }], 0.2);
    if (rTdie) el.chartTdieRange.textContent = `${rTdie.minV.toFixed(2)} ~ ${rTdie.maxV.toFixed(2)} °C`;
    const rTemp = drawSparkline(
      el.chartTemp,
      [
        { color: "#f97316", values: h.map((p) => p.max_c) },
        { color: "#e2e8f0", values: h.map((p) => p.mean_c) },
        { color: "#38bdf8", values: h.map((p) => p.min_c) },
      ],
      1.0
    );
    if (rTemp) el.chartTempRange.textContent = `${rTemp.minV.toFixed(1)} ~ ${rTemp.maxV.toFixed(1)} °C`;
  }

  // ---------------------------------------------------------------------------
  // 8b. Millimeter-Wave Radar Vitals & Thermal×Radar Dual-Modal UI
  // ---------------------------------------------------------------------------
  function formatRadarAge(ageS) {
    if (typeof ageS !== "number" || !Number.isFinite(ageS)) return "";
    if (ageS < 60) return `${Math.round(ageS)}s前`;
    if (ageS < 3600) return `${Math.round(ageS / 60)}分前`;
    return `${(ageS / 3600).toFixed(1)}小时前`;
  }

  function applyRadarVitalsUI(radar, fusion) {
    if (!el.radarPanel) return;
    if (radar) state.radarLatest = radar;
    const rd = radar || state.radarLatest;
    const fs = fusion || (state.lastAnalytics && state.lastAnalytics.fusion) || null;

    if (!rd || !rd.available) {
      el.radarStatusBadge.textContent = rd && rd.last_error ? `连接异常` : "未接入";
      el.radarStatusBadge.className = "badge mono";
      el.radarUpdatedAt.textContent = "--:--:--";
      el.kpiRadarHr.textContent = "--";
      el.kpiRadarHr.className = "radar-kpi-v mono";
      el.kpiRadarBr.textContent = "--";
      el.kpiRadarBr.className = "radar-kpi-v mono";
      el.kpiRadarBed.textContent = "--";
      el.kpiRadarBed.className = "radar-kpi-v";
      el.kpiRadarMove.textContent = "--";
      el.kpiRadarMove.className = "radar-kpi-v";
      el.kpiRadarBedPct.textContent = "今日 --%";
      el.kpiRadarMoveTotal.textContent = "今日 -- 次";
    } else {
      const fresh = Boolean(rd.fresh);
      el.radarStatusBadge.textContent = fresh ? "实时在线" : "历史离线";
      el.radarStatusBadge.className = `badge mono ${fresh ? "ok" : ""}`;
      const hhmmss = rd.created_at && rd.created_at.length >= 19 ? rd.created_at.slice(11, 19) : "--:--:--";
      const ageTxt = formatRadarAge(rd.age_s);
      el.radarUpdatedAt.textContent = ageTxt ? `${hhmmss} · ${ageTxt}` : hhmmss;

      const effAbn = fs
        ? (fs.vital_suppressed_multi_person ? null : (fs.vital_abnormal || null))
        : (rd.vital_abnormal || null);
      const hrVal = typeof rd.hr === "number" ? rd.hr : null;
      const brVal = typeof rd.br === "number" ? rd.br : null;
      el.kpiRadarHr.textContent = hrVal !== null ? `${Math.round(hrVal)}` : "--";
      el.kpiRadarHr.className = "radar-kpi-v mono " + (
        effAbn === "TACHYCARDIA" || effAbn === "BRADYCARDIA" ? "err" : hrVal !== null ? "hr" : ""
      );
      el.kpiRadarBr.textContent = brVal !== null ? `${Math.round(brVal)}` : "--";
      el.kpiRadarBr.className = "radar-kpi-v mono " + (
        effAbn === "TACHYPNEA" || effAbn === "BRADYPNEA" ? "err" : brVal !== null ? "br" : ""
      );

      if (rd.is_bed === true) {
        el.kpiRadarBed.textContent = "在床";
        el.kpiRadarBed.className = "radar-kpi-v ok";
      } else if (rd.is_bed === false) {
        el.kpiRadarBed.textContent = "离床";
        el.kpiRadarBed.className = "radar-kpi-v warn";
      } else {
        el.kpiRadarBed.textContent = "--";
        el.kpiRadarBed.className = "radar-kpi-v";
      }

      const mv = typeof rd.body_movement === "number" ? rd.body_movement : null;
      if (mv === null) {
        el.kpiRadarMove.textContent = "--";
        el.kpiRadarMove.className = "radar-kpi-v";
      } else if (mv > 0) {
        el.kpiRadarMove.textContent = "有体动";
        el.kpiRadarMove.className = "radar-kpi-v warn";
      } else {
        el.kpiRadarMove.textContent = "静止";
        el.kpiRadarMove.className = "radar-kpi-v ok";
      }

      const td = rd.today || (state.radarToday && state.radarToday.summary);
      if (td && td.total_samples > 0) {
        el.kpiRadarBedPct.textContent = `今日 ${td.in_bed_pct}%`;
        el.kpiRadarMoveTotal.textContent = `今日 ${td.movement_events} 次`;
      } else {
        el.kpiRadarBedPct.textContent = "今日 --%";
        el.kpiRadarMoveTotal.textContent = "今日 -- 次";
      }
    }

    // Sync slim left rail live vitals
    if (el.railHrVal) {
      el.railHrVal.textContent = el.kpiRadarHr.textContent;
      el.railHrVal.className = "rm-v mono " + (el.kpiRadarHr.classList.contains("err") ? "err" : el.kpiRadarHr.classList.contains("hr") ? "hr" : "");
    }
    if (el.railBrVal) {
      el.railBrVal.textContent = el.kpiRadarBr.textContent;
      el.railBrVal.className = "rm-v mono " + (el.kpiRadarBr.classList.contains("err") ? "err" : el.kpiRadarBr.classList.contains("br") ? "br" : "");
    }
    if (el.railMoveVal) {
      el.railMoveVal.textContent = el.kpiRadarMove.textContent;
      el.railMoveVal.className = "rm-v " + (el.kpiRadarMove.classList.contains("warn") ? "warn" : el.kpiRadarMove.classList.contains("ok") ? "ok" : "");
    }

    if (fs) {
      const spoof = Boolean(fs.spoof_suspected);
      const abn = Boolean(fs.vital_abnormal);
      const living = fs.liveness_status === "LIVING_VERIFIED";
      let stripCls = "fusion-strip";
      let pillCls = "verdict-pill neutral";
      if (spoof) {
        stripCls += " fusion-danger";
        pillCls = "verdict-pill err";
      } else if (abn || fs.consistency === "CONFLICT_PENDING" || fs.dual_fake_disability_boost) {
        stripCls += " fusion-warn";
        pillCls = "verdict-pill warn";
      } else if (living || fs.consistency === "DUAL_VERIFIED_OFF_BED" || fs.consistency === "RADAR_RESCUE_BLANKET") {
        stripCls += " fusion-ok";
        pillCls = "verdict-pill ok";
      }
      el.fusionStrip.className = stripCls;
      el.fusionLivenessBadge.className = pillCls;
      el.fusionLivenessBadge.textContent = fs.liveness_label || "双模待命";
      const nextText = fs.consistency_label || "等待双模融合状态…";
      if (state.lastFusionText !== nextText) {
        state.lastFusionText = nextText;
        el.fusionConsistencyText.textContent = nextText;
      }
      const notes = Array.isArray(fs.evidence_notes) ? fs.evidence_notes : [];
      if (notes.length > 0) {
        el.fusionEvidenceNote.textContent = notes.join("\n");
        el.fusionEvidenceNote.hidden = false;
      } else {
        el.fusionEvidenceNote.hidden = true;
      }
    }
  }

  function applyInstallCheckUI(ic) {
    if (!ic || !el.installCheckPanel) return;
    const prevState = state.installCheck ? state.installCheck.state : null;
    state.installCheck = ic;
    const st = String(ic.state || "IDLE");
    const active = Boolean(ic.active);

    if (st === "PASSED") {
      el.installCheckBadge.textContent = "自检通过";
      el.installCheckBadge.className = "badge mono ok";
    } else if (st === "FAILED") {
      el.installCheckBadge.textContent = "未通过";
      el.installCheckBadge.className = "badge mono err";
    } else if (st === "RUNNING") {
      el.installCheckBadge.textContent = `监测中 ${Math.ceil(Number(ic.remaining_s || 0))}s`;
      el.installCheckBadge.className = "badge mono warn";
    } else if (st === "STOPPED") {
      el.installCheckBadge.textContent = "已停止";
      el.installCheckBadge.className = "badge mono";
    } else {
      el.installCheckBadge.textContent = "待自检";
      el.installCheckBadge.className = "badge mono";
    }

    if (el.btnStartInstallCheck) {
      el.btnStartInstallCheck.textContent = active
        ? "停止自检"
        : (st === "IDLE" ? "开始 30s 活体自检" : "重新 30s 自检");
      el.btnStartInstallCheck.classList.toggle("btn-primary", !active);
    }

    const pct = Math.max(0, Math.min(100, Number(ic.progress_pct || 0)));
    const elapsed = Number(ic.elapsed_s || 0).toFixed(1);
    const dur = Number(ic.duration_s || 30).toFixed(1);
    if (el.installCheckProgressFill) {
      el.installCheckProgressFill.style.width = `${pct}%`;
      el.installCheckProgressFill.className = "install-progress-fill" + (st === "PASSED" ? " ok" : st === "FAILED" ? " err" : "");
    }
    if (el.installCheckProgressText) {
      el.installCheckProgressText.textContent = `${pct.toFixed(0)}% · ${elapsed} / ${dur}s`;
    }

    if (el.installCheckList && Array.isArray(ic.checks)) {
      const frag = document.createDocumentFragment();
      for (const item of ic.checks) {
        const li = document.createElement("li");
        const sLower = String(item.status || "WAIT").toLowerCase();
        li.className = `install-check-item ${sLower}`;

        const row = document.createElement("div");
        row.className = "install-check-row";
        const nameSpan = document.createElement("span");
        nameSpan.textContent = item.title || item.id;
        const statSpan = document.createElement("span");
        statSpan.className = `install-check-stat mono ${sLower}`;
        statSpan.textContent = sLower === "pass" ? "✓ 通过" : sLower === "fail" ? "✕ 未通过" : "… 校验中";
        row.appendChild(nameSpan);
        row.appendChild(statSpan);

        const detailSpan = document.createElement("div");
        detailSpan.className = "install-check-detail mono";
        detailSpan.textContent = item.detail || "";

        li.appendChild(row);
        li.appendChild(detailSpan);
        frag.appendChild(li);
      }
      replaceNodeChildren(el.installCheckList, frag);
    }

    const tips = Array.isArray(ic.adjustment_tips) ? ic.adjustment_tips : [];
    if (el.installCheckTips) {
      if (tips.length > 0 && st !== "IDLE") {
        el.installCheckTips.textContent = tips.map((t, idx) => `${idx + 1}. ${t}`).join("\n");
        el.installCheckTips.hidden = false;
      } else {
        el.installCheckTips.hidden = true;
        el.installCheckTips.textContent = "";
      }
    }

    if (active && !state.installCheckPollTimer) {
      state.installCheckPollTimer = setInterval(fetchInstallCheckStatus, 500);
    } else if (!active && state.installCheckPollTimer) {
      clearInterval(state.installCheckPollTimer);
      state.installCheckPollTimer = null;
      if (prevState === "RUNNING" && st === "PASSED") {
        refreshStatus(true);
      }
    }
    syncInstallCheckBedActions();
    if (active || (prevState === "RUNNING" && !active)) {
      renderOverlays();
    }
  }

  async function fetchInstallCheckStatus() {
    try {
      const res = await fetch("api/install_check/status", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      if (data && data.install_check) {
        applyInstallCheckUI(data.install_check);
      }
    } catch (_err) {}
  }

  async function toggleInstallSelfCheck() {
    if (!el.btnStartInstallCheck) return;
    el.btnStartInstallCheck.disabled = true;
    try {
      const isRunning = Boolean(state.installCheck && state.installCheck.active);
      const url = isRunning ? "api/install_check/stop" : "api/install_check/start";
      const opts = isRunning
        ? { method: "POST" }
        : {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ duration_s: 30 }),
          };
      const res = await fetch(url, opts);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (data && data.install_check) {
        applyInstallCheckUI(data.install_check);
      }
    } catch (err) {
      if (el.installCheckTips) {
        el.installCheckTips.textContent = `装维自检请求失败：${err.message}`;
        el.installCheckTips.hidden = false;
      }
    } finally {
      el.btnStartInstallCheck.disabled = false;
    }
  }

  function getActiveReplayOrigin() {
    const ds = Array.isArray(state.datasets)
      ? state.datasets.find((d) => d.id === state.replayDatasetId)
      : null;
    const deviceId = state.replayDeviceId || (ds && ds.device_id) || "";
    const dateStr = state.replayDate || (ds && ds.date) || "";
    return { ds, deviceId, dateStr };
  }

  function syncRadarReplayHeader() {
    if (state.mode !== "replay" || !el.radarStatusBadge || !el.radarUpdatedAt) return;
    el.radarStatusBadge.textContent = "点图联动回放";
    el.radarStatusBadge.className = "badge mono ok";
    const wt = state.replayWallTime && state.replayWallTime !== "--:--:--" ? state.replayWallTime : "--:--:--";
    el.radarUpdatedAt.textContent = wt;
  }

  function formatRadarSummaryText(sum) {
    const s = sum || {};
    const hrTxt = s.hr_avg != null ? `心率 ${Math.round(s.hr_min)}~${Math.round(s.hr_max)} (均${Math.round(s.hr_avg)})` : "心率 --";
    const brTxt = s.br_avg != null ? `呼吸 ${Math.round(s.br_min)}~${Math.round(s.br_max)}` : "呼吸 --";
    const inBedPct = s.in_bed_pct != null ? s.in_bed_pct : 0;
    const offBedEp = s.off_bed_episodes != null ? s.off_bed_episodes : 0;
    const totSamples = s.total_samples != null ? s.total_samples : 0;
    return `今日在床 ${inBedPct}% · 离床 ${offBedEp} 次 · ${hrTxt} · ${brTxt} · ${totSamples} 帧`;
  }

  function drawRadarTrendChart(todayPayload) {
    if (!el.chartRadarVitals) return;
    const canvas = el.chartRadarVitals;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const cssW = Math.max(260, canvas.clientWidth || 420);
    const cssH = 84;
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, cssW, cssH);

    const series = (todayPayload && Array.isArray(todayPayload.series)) ? todayPayload.series : [];
    const sum = (todayPayload && todayPayload.summary) || {};
    const padL = 6, padR = 6, padT = 8, padB = 14;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;

    canvas.classList.toggle("interactive", series.length >= 2);

    if (series.length < 2) {
      state.radarChartMeta = null;
      ctx.fillStyle = "#64748b";
      ctx.font = "11px Consolas, monospace";
      ctx.fillText("今日暂无毫米波雷达体征记录", 10, cssH / 2 + 4);
      ctx.restore();
      if (el.radarTodaySummary) {
        el.radarTodaySummary.classList.remove("hover-active");
        el.radarTodaySummary.textContent = "今日暂无毫米波雷达采样记录";
      }
      return;
    }

    // Horizontal guide lines
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.lineWidth = 1;
    for (const frac of [0.25, 0.5, 0.75]) {
      const y = padT + plotH * frac;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(cssW - padR, y);
      ctx.stroke();
    }

    const n = series.length;
    const xAt = (i) => padL + (i / (n - 1)) * plotW;

    // 1. In-bed background shading & body-movement ticks
    const barW = Math.max(1.5, plotW / n + 0.6);
    for (let i = 0; i < n; i++) {
      const pt = series[i];
      const x = xAt(i);
      if (pt.is_bed) {
        ctx.fillStyle = "rgba(52, 211, 153, 0.12)";
        ctx.fillRect(x - barW * 0.5, padT, barW, plotH);
      }
      if (pt.mv > 0) {
        ctx.fillStyle = "rgba(251, 191, 36, 0.85)";
        ctx.fillRect(x - 1, padT + plotH - 3, 2, 3);
      }
    }

    // 2. Heart Rate (upper-mid band) & Breath Rate (lower-mid band)
    const hrVals = series.map((p) => p.hr).filter((v) => typeof v === "number");
    const brVals = series.map((p) => p.br).filter((v) => typeof v === "number");
    const hrMin = hrVals.length ? Math.min(50, Math.min(...hrVals) - 4) : 45;
    const hrMax = hrVals.length ? Math.max(100, Math.max(...hrVals) + 4) : 110;
    const brMin = brVals.length ? Math.min(8, Math.min(...brVals) - 2) : 6;
    const brMax = brVals.length ? Math.max(26, Math.max(...brVals) + 2) : 28;

    const hrY = (v) => {
      const yTop = padT + 2;
      const yBot = padT + plotH * 0.62;
      const norm = Math.max(0, Math.min(1, (v - hrMin) / Math.max(1, hrMax - hrMin)));
      return yBot - norm * (yBot - yTop);
    };
    const brY = (v) => {
      const yTop = padT + plotH * 0.42;
      const yBot = padT + plotH - 4;
      const norm = Math.max(0, Math.min(1, (v - brMin) / Math.max(1, brMax - brMin)));
      return yBot - norm * (yBot - yTop);
    };

    const strokeMetric = (key, yFn, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      let penDown = false;
      for (let i = 0; i < n; i++) {
        const v = series[i][key];
        if (typeof v !== "number") {
          penDown = false;
          continue;
        }
        const x = xAt(i);
        const y = yFn(v);
        if (!penDown) {
          ctx.moveTo(x, y);
          penDown = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
    };

    strokeMetric("hr", hrY, "#fb7185");
    strokeMetric("br", brY, "#38bdf8");

    // 3. Replay wall-clock cursor (amber) when replaying today's archive for the same device
    const origin = getActiveReplayOrigin();
    const chartDev = (todayPayload && todayPayload.device_id) || state.radarTodayDevice || state.activeDeviceId;
    const sameToday =
      state.mode === "replay" &&
      origin.dateStr === getBeijingTodayYyyymmdd() &&
      (!origin.deviceId || !chartDev || origin.deviceId === chartDev);
    const replaySec = state.replayWallTime ? hhmmssToSec(state.replayWallTime.replace(/:/g, "")) : null;

    if (sameToday && replaySec !== null) {
      let bestIdx = -1;
      let bestDiff = 1e9;
      for (let i = 0; i < n; i++) {
        const s = hhmmssToSec(String(series[i].t || "").replace(/:/g, ""));
        if (s === null) continue;
        const d = Math.abs(s - replaySec);
        if (d < bestDiff) {
          bestDiff = d;
          bestIdx = i;
        }
      }
      if (bestIdx >= 0 && bestDiff <= 600) {
        const rx = xAt(bestIdx);
        ctx.strokeStyle = "rgba(251, 191, 36, 0.92)";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(rx, padT);
        ctx.lineTo(rx, padT + plotH);
        ctx.stroke();

        ctx.fillStyle = "#fbbf24";
        ctx.beginPath();
        ctx.moveTo(rx, padT + 4);
        ctx.lineTo(rx - 4, padT - 1);
        ctx.lineTo(rx + 4, padT - 1);
        ctx.closePath();
        ctx.fill();
      }
    }

    // 4. Hover crosshair (cyan) + value dots
    const hIdx = state.radarHoverIndex;
    let hoverPoint = null;
    if (hIdx >= 0 && hIdx < n) {
      hoverPoint = series[hIdx];
      const hx = xAt(hIdx);
      ctx.strokeStyle = "rgba(125, 211, 252, 0.85)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, padT);
      ctx.lineTo(hx, padT + plotH);
      ctx.stroke();

      if (typeof hoverPoint.hr === "number") {
        ctx.fillStyle = "#fb7185";
        ctx.beginPath();
        ctx.arc(hx, hrY(hoverPoint.hr), 3, 0, Math.PI * 2);
        ctx.fill();
      }
      if (typeof hoverPoint.br === "number") {
        ctx.fillStyle = "#38bdf8";
        ctx.beginPath();
        ctx.arc(hx, brY(hoverPoint.br), 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 5. Time axis labels
    ctx.fillStyle = "#64748b";
    ctx.font = "10px Consolas, monospace";
    const tFirst = String(series[0].t || "").slice(0, 5);
    const tMid = String(series[Math.floor(n / 2)].t || "").slice(0, 5);
    const tLast = String(series[n - 1].t || "").slice(0, 5);
    ctx.textAlign = "left";
    ctx.fillText(tFirst, padL, cssH - 2);
    ctx.textAlign = "center";
    ctx.fillText(tMid, cssW / 2, cssH - 2);
    ctx.textAlign = "right";
    ctx.fillText(tLast, cssW - padR, cssH - 2);
    ctx.restore();

    state.radarChartMeta = { padL, padR, padT, padB, plotW, plotH, cssW, cssH, series, deviceId: chartDev };

    if (el.radarTodaySummary) {
      if (hoverPoint) {
        const ptTime = String(hoverPoint.t || "--:--:--");
        const ptBed = hoverPoint.is_bed ? "在床" : "离床";
        const ptHr = typeof hoverPoint.hr === "number" ? `${Math.round(hoverPoint.hr)}bpm` : "--";
        const ptBr = typeof hoverPoint.br === "number" ? `${Math.round(hoverPoint.br)}次/分` : "--";
        el.radarTodaySummary.classList.add("hover-active");
        el.radarTodaySummary.textContent = `${ptTime} · ${ptBed} · 心率 ${ptHr} · 呼吸 ${ptBr} · 点击定位此刻热像`;
      } else {
        el.radarTodaySummary.classList.remove("hover-active");
        el.radarTodaySummary.textContent = formatRadarSummaryText(sum);
      }
    }

    if (state.mode === "live") {
      const inBedPct = sum.in_bed_pct != null ? sum.in_bed_pct : 0;
      const moveEvs = sum.movement_events != null ? sum.movement_events : 0;
      el.kpiRadarBedPct.textContent = `今日 ${inBedPct}%`;
      el.kpiRadarMoveTotal.textContent = `今日 ${moveEvs} 次`;
    }
  }

  async function fetchRadarToday(force = false) {
    const nowMs = performance.now();
    const origin = getActiveReplayOrigin();
    const dev = state.mode === "replay"
      ? (origin.deviceId || state.activeDeviceId || "")
      : (state.activeDeviceId || "");
    if (!force && dev === state.radarTodayDevice && nowMs - state.radarTodayFetchedMs < 22000) {
      drawRadarTrendChart(state.radarToday);
      return;
    }
    state.radarTodayFetchedMs = nowMs;
    state.radarTodayDevice = dev;
    try {
      const q = new URLSearchParams({ window: String(state.radarWindowMin) });
      if (dev) q.set("device_id", dev);
      if (force) q.set("force", "1");
      const res = await fetch(`api/radar/today?${q.toString()}`, { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      const expectedDev = state.mode === "replay"
        ? (getActiveReplayOrigin().deviceId || state.activeDeviceId || "")
        : (state.activeDeviceId || "");
      if (dev && expectedDev && dev !== expectedDev) return;
      state.radarToday = data;
      drawRadarTrendChart(data);
    } catch (_err) {}
  }

  // ---------------------------------------------------------------------------
  // 9. Frame Decoding, Stage Header & Connection Status (Aliyun OSS Only)
  // ---------------------------------------------------------------------------
  function decodeBinaryPacket(arrayBuffer) {
    const view = new DataView(arrayBuffer);
    const metaLen = view.getUint32(0, true);
    const metaBytes = new Uint8Array(arrayBuffer, 4, metaLen);
    const meta = JSON.parse(decodeUtf8(metaBytes));
    if (meta.mode === 'live') {
      if (state.switchingDevice) return null;
      if (state.activeDeviceId && meta.device_id && meta.device_id !== state.activeDeviceId) return null;
      if (!state.activeDeviceId && meta.device_id) {
        state.activeDeviceId = meta.device_id;
        if (state.devices.indexOf(meta.device_id) === -1) state.devices.push(meta.device_id);
        syncDeviceSelector();
      }
    }
    const pixOffset = 4 + metaLen;
    const pixBytes = new Uint8Array(arrayBuffer, pixOffset, PIXEL_COUNT * 2);
    bufPixBytes.set(pixBytes);
    let alphaU8 = null;
    const alphaOffset = pixOffset + PIXEL_COUNT * 2;
    if (meta.has_person_alpha && arrayBuffer.byteLength >= alphaOffset + PIXEL_COUNT) {
      bufAlphaU8.set(new Uint8Array(arrayBuffer, alphaOffset, PIXEL_COUNT));
      alphaU8 = bufAlphaU8;
    }
    return { meta, pixelsDk: bufPixU16, alphaU8 };
  }

  function updateStageHeader(meta) {
    const hdr = meta.header;
    if (meta.mode === "live" && meta.stream) {
      const dev = meta.device_id || state.activeDeviceId;
      el.stageTitle.textContent = `${dev} · 阿里云 OSS 实时流`;
      const fname = meta.stream.oss_last_key ? String(meta.stream.oss_last_key).split("/").pop() : "";
      const timeStr = meta.received_at ? new Date(meta.received_at * 1000).toLocaleTimeString() : "";
      const pollMs = Number(meta.stream.poll_interval_ms || 0);
      el.stageSubMeta.textContent = fname
        ? `${fname} · FC #${hdr.frame_counter}${pollMs ? ` · 巡检 ${pollMs}ms` : ""}`
        : `FC #${hdr.frame_counter} · ${timeStr}`;
    } else if (meta.mode === "replay") {
      el.stageTitle.textContent = `归档回放 · ${meta.dataset_name}`;
      const wt = meta.wall_time || formatHhmmss(meta.hhmmss || parseFilenameHhmmss(meta.filename || ""));
      el.stageSubMeta.textContent =
        `${wt ? wt + " · " : ""}${meta.filename} · ${meta.frame_index + 1}/${meta.frame_total} · FC #${hdr.frame_counter}`;
    }
  }

  function updateReplayWallClockUI(rawHhmmss) {
    const wt = formatHhmmss(rawHhmmss) || "--:--:--";
    state.replayWallTime = wt;
    if (el.replayWallClock) el.replayWallClock.textContent = wt;
    if (state.mode === "replay") {
      syncRadarReplayHeader();
      if (state.radarToday) drawRadarTrendChart(state.radarToday);
    }
  }

  function setReplayJumpHint(text, tone = "") {
    if (!el.replayJumpHint) return;
    el.replayJumpHint.textContent = text || "";
    el.replayJumpHint.title = text || "";
    el.replayJumpHint.hidden = !text;
    el.replayJumpHint.className = `mono replay-jump-hint${tone ? ` ${tone}` : ""}`;
  }

  function createSegmentedTimeControl(boxEl, hhEl, mmEl, ssEl, hiddenEl, onSubmit) {
    const parts = [hhEl, mmEl, ssEl];
    const maxVals = [23, 59, 59];

    function syncHidden() {
      const h = hhEl ? hhEl.value.replace(/\D/g, "").slice(0, 2) : "";
      const m = mmEl ? mmEl.value.replace(/\D/g, "").slice(0, 2) : "";
      const s = ssEl ? ssEl.value.replace(/\D/g, "").slice(0, 2) : "";
      let out = "";
      if (!h && !m && !s) {
        out = "";
      } else if (h && m) {
        const hh = h.padStart(2, "0");
        const mm = m.padStart(2, "0");
        const ss = s ? s.padStart(2, "0") : "00";
        out = `${hh}:${mm}:${ss}`;
      } else {
        out = `${h}:${m}:${s}`;
      }
      if (hiddenEl) hiddenEl.value = out;
      return out;
    }

    function setValue(raw) {
      const str = String(raw || "").trim();
      if (!str) {
        parts.forEach((p) => { if (p) p.value = ""; });
        if (hiddenEl) hiddenEl.value = "";
        return;
      }
      const norm = normalizeTimeInput(str);
      if (norm) {
        if (hhEl) hhEl.value = norm.slice(0, 2);
        if (mmEl) mmEl.value = norm.slice(2, 4);
        if (ssEl) ssEl.value = norm.slice(4, 6);
        if (hiddenEl) hiddenEl.value = `${norm.slice(0, 2)}:${norm.slice(2, 4)}:${norm.slice(4, 6)}`;
        return;
      }
      const digits = str.replace(/\D/g, "").slice(0, 6);
      if (hhEl) hhEl.value = digits.slice(0, 2);
      if (mmEl) mmEl.value = digits.slice(2, 4);
      if (ssEl) ssEl.value = digits.slice(4, 6);
      syncHidden();
    }

    function getValue() {
      return syncHidden();
    }

    function focusFirstEmpty() {
      for (let i = 0; i < parts.length; i++) {
        if (parts[i] && parts[i].value.length < 2) {
          parts[i].focus();
          parts[i].select();
          return;
        }
      }
      if (hhEl) {
        hhEl.focus();
        hhEl.select();
      }
    }

    if (boxEl) {
      boxEl.addEventListener("mousedown", (evt) => {
        if (evt.target && evt.target.tagName === "INPUT") return;
        evt.preventDefault();
        focusFirstEmpty();
      });
    }

    parts.forEach((inp, idx) => {
      if (!inp) return;
      inp.addEventListener("focus", () => {
        inp.select();
      });
      inp.addEventListener("input", () => {
        const digits = inp.value.replace(/\D/g, "");
        if (digits.length > 2) {
          // Distribute multi-digit paste / autofill across remaining slots
          let rest = digits;
          for (let j = idx; j < parts.length && rest.length > 0; j++) {
            if (parts[j]) parts[j].value = rest.slice(0, 2);
            rest = rest.slice(2);
          }
          syncHidden();
          const lastFilled = Math.min(parts.length - 1, idx + Math.ceil(digits.length / 2) - 1);
          if (parts[lastFilled]) parts[lastFilled].focus();
          return;
        }
        inp.value = digits;
        syncHidden();
        if (digits.length === 2 && idx < parts.length - 1 && parts[idx + 1]) {
          parts[idx + 1].focus();
          parts[idx + 1].select();
        }
      });
      inp.addEventListener("keydown", (evt) => {
        if (evt.key === "Enter") {
          evt.preventDefault();
          const val = syncHidden();
          if (typeof onSubmit === "function") onSubmit(val);
          return;
        }
        if ((evt.key === ":" || evt.key === "：" || evt.key === "." || evt.key === " ") && idx < parts.length - 1) {
          evt.preventDefault();
          if (inp.value.length === 1) inp.value = inp.value.padStart(2, "0");
          syncHidden();
          if (parts[idx + 1]) {
            parts[idx + 1].focus();
            parts[idx + 1].select();
          }
          return;
        }
        if (evt.key === "Backspace" && idx > 0) {
          const atStart = inp.selectionStart === 0 && inp.selectionEnd === 0;
          if (inp.value.length === 0 || atStart) {
            evt.preventDefault();
            const prev = parts[idx - 1];
            if (prev) {
              prev.focus();
              prev.value = prev.value.slice(0, -1);
              prev.setSelectionRange(prev.value.length, prev.value.length);
              syncHidden();
            }
          }
          return;
        }
        if (evt.key === "ArrowLeft" && idx > 0 && inp.selectionStart === 0 && inp.selectionEnd === 0) {
          evt.preventDefault();
          const prev = parts[idx - 1];
          if (prev) {
            prev.focus();
            prev.setSelectionRange(prev.value.length, prev.value.length);
          }
          return;
        }
        if (evt.key === "ArrowRight" && idx < parts.length - 1 && inp.selectionStart === inp.value.length) {
          evt.preventDefault();
          const next = parts[idx + 1];
          if (next) {
            next.focus();
            next.setSelectionRange(0, 0);
          }
          return;
        }
        if (evt.key === "ArrowUp" || evt.key === "ArrowDown") {
          evt.preventDefault();
          const cur = inp.value === "" ? (evt.key === "ArrowUp" ? -1 : 1) : Number(inp.value);
          const limit = maxVals[idx] + 1;
          const nxt = ((cur + (evt.key === "ArrowUp" ? 1 : -1)) % limit + limit) % limit;
          inp.value = String(nxt).padStart(2, "0");
          inp.select();
          syncHidden();
        }
      });
      inp.addEventListener("paste", (evt) => {
        const cb = evt.clipboardData || window.clipboardData;
        const text = (cb && typeof cb.getData === "function") ? (cb.getData("text") || "") : "";
        if (!text) return;
        const norm = normalizeTimeInput(text);
        if (norm) {
          evt.preventDefault();
          setValue(norm);
          if (ssEl) {
            ssEl.focus();
            ssEl.setSelectionRange(ssEl.value.length, ssEl.value.length);
          }
        }
      });
    });

    return { getValue, setValue, focus: focusFirstEmpty, syncHidden };
  }

  let replayJumpTimeCtrl = null;
  let ossStartTimeCtrl = null;

  function applyFrameTelemetry(meta) {
    state.lastMeta = meta;
    const hdr = meta.header;
    const st = meta.stats;

    el.statMax.textContent = `${st.max_c.toFixed(1)}°C`;
    el.statMin.textContent = `${st.min_c.toFixed(1)}°C`;
    el.statMean.textContent = `${st.mean_c.toFixed(1)}°C`;

    if (meta.radar) {
      applyRadarVitalsUI(meta.radar, meta.analytics && meta.analytics.fusion);
    }
    if (meta.analytics) {
      applyBusinessAnalyticsUI(meta.analytics);
    }

    el.crcBadge.textContent = meta.crc_ok ? `CRC ✓ ${meta.crc_actual}` : `CRC ✗ ${meta.crc_actual}`;
    el.crcBadge.className = `badge mono ${meta.crc_ok ? "ok" : "err"}`;

    el.kpiVdd.textContent = `${hdr.vdd_v.toFixed(4)} V`;
    if (hdr.vdd_v >= 3.29 && hdr.vdd_v <= 3.31) {
      el.kpiVddNote.textContent = "高精度 3.30±0.01V";
      el.kpiVddNote.className = "cell-sub ok";
    } else if (hdr.vdd_v >= 3.2 && hdr.vdd_v <= 3.4) {
      el.kpiVddNote.textContent = "正常 (3.2~3.4V)";
      el.kpiVddNote.className = "cell-sub ok";
    } else {
      el.kpiVddNote.textContent = "供电异常";
      el.kpiVddNote.className = "cell-sub err";
    }

    el.kpiTdie.textContent = `${hdr.die_temp_c.toFixed(2)} °C`;
    el.kpiTdieNote.textContent = `开机 ${Math.round(hdr.timestamp_ms / 1000)}s`;
    el.kpiFc.textContent = `#${hdr.frame_counter}`;

    updateStageHeader(meta);

    if (meta.mode === "live" && meta.stream) {
      el.kpiErrCount.textContent = `收 ${meta.stream.frames_received} · 错 ${meta.stream.crc_errors}`;

      state.history.push({
        t: meta.received_at,
        vdd: hdr.vdd_v,
        tdie: hdr.die_temp_c,
        min_c: st.min_c,
        max_c: st.max_c,
        mean_c: st.mean_c,
      });
      if (state.history.length > 180) state.history.shift();
      updateSparklines();

      if (meta.recorder) updateRecorderButtons(meta.recorder);
      updateConnectionPill(meta.stream, meta.device_id, hdr);
    } else if (meta.mode === "replay") {
      el.staleBanner.hidden = true;
      el.kpiFps.textContent = `${state.replayFps} FPS`;
      el.kpiSensorFps.textContent = "归档回放模式";
      el.kpiErrCount.textContent = `帧 ${meta.frame_index + 1}/${meta.frame_total}`;
      updateReplayWallClockUI(meta.hhmmss || parseFilenameHhmmss(meta.filename || ""));
    }
  }

  function updateLiveDisplay() {
    if (state.mode !== 'live') return;
    const info = state.lastStreamInfo || {};
    const hasFrame = Boolean(state.lastMeta && state.lastMeta.mode === 'live');
    const held = state.liveHeld;
    const idle = (performance.now() - state.lastAdvanceMs) / 1000;
    const stale = info.stream_state === 'stale_cache' || info.oss_age_s > 10 ||
      (hasFrame && idle >= 5);
    el.btnHoldLive.disabled = !hasFrame;
    el.btnHoldLive.textContent = held ? '恢复' : '定格';
    el.btnHoldLive.setAttribute('aria-pressed', String(held));
    el.btnHoldLive.title = held ? '跳到最新画面' : '只暂停本页画面，接收和录制继续';
    el.staleBanner.hidden = true;
    if (!hasFrame) {
      const msg = !state.streamConnected ? (info.last_error ? '连接异常，等待重连' : '实时流未连接')
        : stale ? '设备暂无新帧' : '等待实时画面…';
      el.emptyMsg.textContent = msg;
      el.stageSubMeta.textContent = msg;
      return;
    }
    let notice = '';
    if (held) notice = '已手动定格 · 点击「恢复」返回最新画面';
    else if (!state.streamConnected) notice = '实时流已断开 · 当前为最后一帧';
    else if (stale) {
      const seconds = Math.floor(Math.max(idle, info.oss_age_s || 0, info.idle_seconds || 0));
      notice = `画面停滞 · ${seconds} 秒无新帧 · 保留最后一帧`;
    } else if (info.stream_state === 'waiting') notice = '等待新帧 · 当前画面来自缓存';
    if (notice) {
      el.staleBanner.textContent = notice;
      el.staleBanner.hidden = false;
      el.staleBanner.classList.toggle('banner-info', held);
      el.staleBanner.classList.toggle('banner-warn', !held);
    }
  }

  function updateConnectionPill(streamInfo, devId, hdrOverride = null) {
    const info = streamInfo || {};
    state.lastStreamInfo = info;
    const st = info.stream_state || (info.connected ? "live" : "disconnected");
    state.streamConnected = st !== "disconnected";
    const fps = Number(info.rx_fps || 0);
    const hdr = hdrOverride || (info.last_frame && info.last_frame.header) || (state.lastMeta && state.lastMeta.header);
    const fcText = hdr ? `#${hdr.frame_counter}` : "--";

    el.btnConnToggle.classList.toggle("active", !state.streamConnected);
    el.btnConnToggle.title = state.streamConnected ? "断开实时流" : "重新连接当前设备";

    if (state.mode === 'replay') {
      el.liveStatusDot.className = `status-dot ${st === 'live' ? 'online' : 'offline'}`;
      updateReplayDisplay();
      return;
    }
    if (st === "live") {
      const lagS = Number(info.queue_lag_s || 0);
      const listMs = Math.round(Number(info.list_latency_ms || 0));
      const dlMs = Math.round(Number(info.download_latency_ms || 0));
      const pollMs = Math.round(Number(info.poll_latency_ms || 0));
      const keyLag = info.key_to_oss_s != null ? ` · 写OSS ${Number(info.key_to_oss_s).toFixed(1)}s` : "";
      const upDrift = Number(info.upstream_lag_drift_s || 0);
      const driftTxt = upDrift >= 1.0 ? ` · 上游漂移 ${upDrift.toFixed(1)}s` : "";
      const srcName = info.source === "huawei_ws" ? "实时 WS" : "阿里云 OSS";
      el.connPill.textContent = `在线 · ${fps.toFixed(1)} FPS`;
      el.connPill.title = `${srcName} · ${devId} · ${fps.toFixed(1)} FPS · 延迟 ${lagS.toFixed(1)}s · 巡检 ${pollMs}ms (列${listMs}/下${dlMs})${keyLag}${driftTxt}`;
      el.connPill.className = (lagS >= 2.5 || upDrift >= 2.5) ? "conn-pill mono warn" : "conn-pill mono ok";
      el.liveStatusDot.className = "status-dot online";
      el.staleBanner.hidden = true;

      if (state.mode === "live") {
        el.kpiFps.textContent = `${fps.toFixed(1)} FPS`;
        el.kpiSensorFps.textContent = `模组 ${Number(info.sensor_fps || 0).toFixed(1)} FPS · 拉取 ${pollMs}ms (${listMs}+${dlMs})`;
        el.kpiSensorFps.className = (lagS >= 2.5 || upDrift >= 2.5) ? "cell-sub warn mono" : "cell-sub mono";
      }
    } else if (st === "stale_cache") {
      const lastKey = String(info.oss_last_key || "");
      const fname = lastKey ? lastKey.split("/").pop() : fcText;
      const lmStr = info.oss_last_modified ? new Date(info.oss_last_modified).toLocaleString() : "";
      el.connPill.textContent = "OSS 监听中";
      el.connPill.title = `阿里云 OSS 监听中 · 最新上传 ${fname}${lmStr ? ` (${lmStr})` : ""}`;
      el.connPill.className = "conn-pill mono warn";
      el.liveStatusDot.className = "status-dot stale";

      if (state.mode === "live") {
        el.kpiFps.textContent = "0.0 FPS";
        el.kpiSensorFps.textContent = `OSS 巡检 ${Math.round(Number(info.poll_latency_ms || 0))}ms`;
        el.kpiSensorFps.className = "cell-sub warn mono";
      }
    } else if (st === "waiting") {
      el.connPill.textContent = "等待首帧";
      el.connPill.title = `已连接阿里云 OSS，等待 ${devId} 上报数据`;
      el.connPill.className = "conn-pill mono warn";
      el.liveStatusDot.className = "status-dot stale";
      el.staleBanner.hidden = true;
    } else {
      el.connPill.textContent = info.last_error ? "连接异常" : "已断开";
      el.connPill.title = info.last_error || "实时流未连接";
      el.connPill.className = "conn-pill mono err";
      el.liveStatusDot.className = "status-dot offline";
    }
    if (st === 'waiting' || st === 'disconnected') {
      el.kpiFps.textContent = '0.0 FPS';
      el.kpiSensorFps.textContent = el.connPill.textContent;
    }
    updateLiveDisplay();
  }

  function updateRecorderButtons(rec) {
    state.recorderActive = Boolean(rec && rec.active);
    if (state.recorderActive) {
      const txt = `停止 (${rec.frame_count}帧 · ${rec.duration_s}s)`;
      el.btnRecordTop.classList.add("recording");
      el.btnRecordTopLabel.textContent = txt;
    } else {
      el.btnRecordTop.classList.remove("recording");
      el.btnRecordTopLabel.textContent = "录制 .bin";
    }
  }

  // ---------------------------------------------------------------------------
  // 10. Smooth 60fps Live Renderer & WebSocket Bridge
  // ---------------------------------------------------------------------------
  function resetLivePacer() {
    state.liveFrameQueue.length = 0;
    state.lastWsArrivalMs = 0;
    state.lastFrameConsumeMs = 0;
  }

  function startSmoothRenderLoop() {
    if (state.renderLoopRunning) return;
    state.renderLoopRunning = true;
    state.lastRafMs = performance.now();

    function step(nowMs) {
      requestAnimationFrame(step);
      if (document.visibilityState !== "visible" || state.liveHeld) {
        state.lastRafMs = nowMs;
        return;
      }
      const dtMs = Math.min(100, Math.max(1, nowMs - state.lastRafMs));
      state.lastRafMs = nowMs;

      let gotNewFrame = false;
      if (state.mode === "live" && state.liveFrameQueue.length > 0) {
        let nextBuf = null;
        const qLen = state.liveFrameQueue.length;
        if (!state.smoothMotion || state.needsSnap || state.lastFrameConsumeMs === 0) {
          nextBuf = state.liveFrameQueue[qLen - 1];
          state.liveFrameQueue.length = 0;
          state.lastFrameConsumeMs = nowMs;
        } else {
          const elapsed = nowMs - state.lastFrameConsumeMs;
          const cadence = Math.min(200, Math.max(55, state.avgArrivalMs));
          let stepMs = 0;
          if (qLen >= 2) stepMs = cadence * 0.65;
          else if (state.arrivalJitterMs >= 50) stepMs = cadence * 0.25;

          if (elapsed >= stepMs) {
            nextBuf = state.liveFrameQueue.shift();
            state.lastFrameConsumeMs = nowMs;
          }
        }
        if (nextBuf) {
          const packet = decodeBinaryPacket(nextBuf);
          if (!packet) return;
          const { meta, pixelsDk, alphaU8 } = packet;
          const signature = `${meta.device_id}:${meta.header.timestamp_ms}:${meta.header.frame_counter}`;
          if (signature !== state.liveSignature) {
            state.liveSignature = signature;
            state.lastAdvanceMs = performance.now();
          }
          state.rawPixelsDk = pixelsDk;
          applyFrameTelemetry(meta);
          processPixels(pixelsDk, false, alphaU8);
          gotNewFrame = true;
          if (!state.smoothMotion) {
            renderThermalFrame(false);
            return;
          }
        }
      }

      if (state.mode !== "live" || !state.smoothMotion || !state.displayTempC || !state.renderTempC) {
        return;
      }

      const tauPix = Math.min(82, Math.max(30, state.avgArrivalMs * 0.42));
      const k = 1 - Math.exp(-dtMs / tauPix);
      const src = state.displayTempC;
      const dst = state.renderTempC;
      let maxDiff = 0;
      for (let i = 0; i < PIXEL_COUNT; i++) {
        const d = src[i] - dst[i];
        dst[i] += d * k;
        const ad = d < 0 ? -d : d;
        if (ad > maxDiff) maxDiff = ad;
      }

      if (state.hasPersonAlpha) {
        if (!state.renderAlpha) {
          bufRenderAlpha.set(bufAlphaF);
          state.renderAlpha = bufRenderAlpha;
        } else {
          const kAlpha = 1 - Math.exp(-dtMs / Math.max(20, tauPix * 0.65));
          const kSnap = Math.min(1.0, kAlpha * 2.2);
          for (let i = 0; i < PIXEL_COUNT; i++) {
            const targetA = bufAlphaF[i];
            const dA = targetA - bufRenderAlpha[i];
            const stepK = targetA < 0.02 ? kSnap : kAlpha;
            bufRenderAlpha[i] += dA * stepK;
            if (bufRenderAlpha[i] < 0.01 && targetA < 0.01) bufRenderAlpha[i] = 0;
            const adA = dA < 0 ? -dA : dA;
            if (adA * 10 > maxDiff) maxDiff = adA * 10;
          }
        }
      }

      const kRange = 1 - Math.exp(-dtMs / 150);
      state.scaleMinC += (state.targetScaleMinC - state.scaleMinC) * kRange;
      state.scaleMaxC += (state.targetScaleMaxC - state.scaleMaxC) * kRange;

      const an = state.lastAnalytics;
      if (an && Array.isArray(an.tracks)) {
        const activeIds = new Set();
        const tauBox = Math.min(72, Math.max(28, state.avgArrivalMs * 0.38));
        const kBox = 1 - Math.exp(-dtMs / tauBox);
        for (const tr of an.tracks) {
          activeIds.add(tr.id);
          let vis = state.visualTracks.get(tr.id);
          if (!vis) {
            vis = { bbox: [...tr.bbox], head: Array.isArray(tr.head) ? [...tr.head] : null };
            state.visualTracks.set(tr.id, vis);
          } else {
            for (let j = 0; j < 4; j++) vis.bbox[j] += (tr.bbox[j] - vis.bbox[j]) * kBox;
            if (Array.isArray(tr.head)) {
              if (!vis.head) vis.head = [...tr.head];
              else {
                vis.head[0] += (tr.head[0] - vis.head[0]) * kBox;
                vis.head[1] += (tr.head[1] - vis.head[1]) * kBox;
              }
            }
          }
        }
        for (const id of state.visualTracks.keys()) {
          if (!activeIds.has(id)) state.visualTracks.delete(id);
        }
      }

      if (gotNewFrame || maxDiff > 0.008 || Math.abs(state.targetScaleMaxC - state.scaleMaxC) > 0.02) {
        renderThermalFrame(true);
      }
    }

    requestAnimationFrame(step);
  }

  function enqueueLivePacket(arrayBuffer) {
    const nowMs = performance.now();
    if (state.mode !== "live") return;
    if (state.lastWsArrivalMs > 0) {
      const dt = nowMs - state.lastWsArrivalMs;
      if (dt >= 25 && dt <= 1200) {
        const dev = Math.abs(dt - state.avgArrivalMs);
        state.avgArrivalMs = Math.min(360, Math.max(45, state.avgArrivalMs * 0.82 + dt * 0.18));
        state.arrivalJitterMs = Math.min(250, Math.max(0, state.arrivalJitterMs * 0.8 + dev * 0.2));
      }
    }
    state.lastWsArrivalMs = nowMs;
    if (!state.smoothMotion) {
      state.liveFrameQueue.length = 0;
      state.liveFrameQueue.push(arrayBuffer);
    } else {
      state.liveFrameQueue.push(arrayBuffer);
      if (state.liveFrameQueue.length > 2) {
        state.liveFrameQueue.splice(0, state.liveFrameQueue.length - 2);
      }
    }
  }

  function stopHttpLiveFallback() {
    if (state.httpFallbackTimer) {
      clearInterval(state.httpFallbackTimer);
      state.httpFallbackTimer = null;
    }
    state.httpFallbackBusy = false;
  }

  async function pollHttpLiveFrameOnce() {
    if (state.httpFallbackBusy || state.mode !== "live" || document.visibilityState !== "visible") return;
    state.httpFallbackBusy = true;
    try {
      const res = await fetch("api/live/frame", { cache: "no-store" });
      if (res.status === 200) {
        const buf = await res.arrayBuffer();
        if (buf && buf.byteLength > 16) {
          enqueueLivePacket(buf);
        }
      }
    } catch (_err) {
    } finally {
      state.httpFallbackBusy = false;
    }
  }

  function startHttpLiveFallback() {
    if (state.httpFallbackTimer || state.mode !== "live" || document.visibilityState !== "visible") return;
    pollHttpLiveFrameOnce();
    state.httpFallbackTimer = setInterval(pollHttpLiveFrameOnce, 260);
  }

  function connectViewerWs(force = false) {
    state.wsPausedByHidden = false;
    if (force && state.ws) {
      try {
        state.ws.onclose = null;
        state.ws.onerror = null;
        state.ws.close();
      } catch (_e) {}
      state.ws = null;
    }
    if (state.ws && (state.ws.readyState === WebSocket.OPEN || state.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    let wsUrl = "";
    try {
      wsUrl = new URL("ws/viewer", location.href).href.replace(/^http/, "ws");
    } catch (_e) {
      const proto = location.protocol === "https:" ? "wss:" : "ws:";
      const basePath = location.pathname.endsWith("/") ? location.pathname : location.pathname + "/";
      wsUrl = `${proto}//${location.host}${basePath}ws/viewer`;
    }
    let ws;
    try {
      ws = new WebSocket(wsUrl);
    } catch (_err) {
      startHttpLiveFallback();
      return;
    }
    ws.binaryType = "arraybuffer";
    state.ws = ws;
    state.lastWsMsgMs = performance.now();

    ws.onmessage = (evt) => {
      state.lastWsMsgMs = performance.now();
      if (!(evt.data instanceof ArrayBuffer)) return;
      stopHttpLiveFallback();
      enqueueLivePacket(evt.data);
    };

    ws.onerror = () => {
      if (!state.wsPausedByHidden && state.mode === "live") {
        startHttpLiveFallback();
      }
    };

    ws.onclose = () => {
      if (state.ws === ws) state.ws = null;
      if (state.wsPausedByHidden) return;
      if (state.mode === "live" && document.visibilityState === "visible") {
        startHttpLiveFallback();
      }
      clearTimeout(state.wsReconnectTimer);
      state.wsReconnectTimer = setTimeout(() => connectViewerWs(false), 1800);
    };
  }

  function requestLatestLiveFrame() {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      try {
        state.ws.send("latest");
        return;
      } catch (_e) {}
    }
    connectViewerWs(true);
    pollHttpLiveFrameOnce();
  }

  // ---------------------------------------------------------------------------
  // 11. Device Switching, Status Polling & OSS Archive Sync
  // ---------------------------------------------------------------------------
  function syncDeviceSelector() {
    const list = Array.from(new Set([state.activeDeviceId, ...state.devices].filter(Boolean)));
    const nextKey = list.join("|");
    if ((el.selectDevice.dataset.keys || "") !== nextKey) {
      replaceNodeChildren(el.selectDevice);
      for (const dev of list) {
        const opt = document.createElement("option");
        opt.value = dev;
        opt.textContent = dev;
        el.selectDevice.appendChild(opt);
      }
      el.selectDevice.dataset.keys = nextKey;
    }
    el.selectDevice.value = state.activeDeviceId;
  }

  async function switchLiveDevice(devId) {
    const clean = String(devId || "").trim();
    if (!clean || state.switchingDevice) return;
    state.switchingDevice = true;
    state.statusRequest++;
    el.selectDevice.disabled = el.btnToggleAddDevice.disabled = el.btnConnToggle.disabled = true;
    state.activeDeviceId = clean;
    if (!state.devices.includes(clean)) state.devices.push(clean);
    syncDeviceSelector();

    state.history = [];
    state.emaBufferC = null;
    state.rawPixelsDk = null;
    state.displayTempC = null;
    state.renderTempC = null;
    state.avgArrivalMs = 92;
    state.arrivalJitterMs = 18;
    resetLivePacer();
    state.needsSnap = true;
    state.visualTracks.clear();
    state.radarLatest = null;
    state.radarToday = null;
    state.radarTodayFetchedMs = 0;
    state.radarTodayDevice = "";
    updateSparklines();

    setMode('live');
    try {
      const res = await fetch('api/stream/connect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ device_id: clean }),
      });
      if (!res.ok) throw new Error();
    } catch (_err) {
      if (state.mode === 'live') el.emptyMsg.textContent = '切换失败，正在核对当前设备…';
    } finally {
      state.switchingDevice = false;
      el.selectDevice.disabled = el.btnToggleAddDevice.disabled = el.btnConnToggle.disabled = false;
      await refreshStatus(true);
      fetchRadarToday(true);
    }
  }

  async function refreshStatus(forceAnalytics = false) {
    if (state.switchingDevice) return;
    const request = ++state.statusRequest;
    try {
      const res = await fetch('api/status', { cache: 'no-store' });
      const data = await res.json();
      if (request !== state.statusRequest || !(data.stream && data.stream.device_id)) return;
      const changed = state.activeDeviceId !== data.stream.device_id;
      state.activeDeviceId = data.stream.device_id;
      if (Array.isArray(data.devices) && data.devices.length) {
        state.devices = data.devices;
      }
      syncDeviceSelector();
      updateConnectionPill(data.stream, data.stream.device_id);
      updateRecorderButtons(data.recorder);
      if (data.oss) updateOssBadge(data.oss);
      populateDatasets(data.datasets || []);

      if (state.mode === "live") {
        if (changed || settings.scope !== currentScope()) {
          setMode('live');
        }
        if (data.radar) {
          applyRadarVitalsUI(data.radar, data.analytics && data.analytics.fusion);
        }
        if (data.install_check) {
          applyInstallCheckUI(data.install_check);
        }
        if (data.auto_bed) {
          applyAutoBedLiveStatus(data.auto_bed);
        }
        fetchRadarToday(changed);
        if (
          data.stream &&
          data.stream.stream_state === "live" &&
          document.visibilityState === "visible" &&
          state.lastWsMsgMs > 0 &&
          performance.now() - state.lastWsMsgMs > 4000
        ) {
          startHttpLiveFallback();
          if (performance.now() - state.lastWsForceAttemptMs > 8000) {
            state.lastWsForceAttemptMs = performance.now();
            connectViewerWs(true);
          }
        }
        if (!state.liveHeld && data.analytics && (forceAnalytics || !state.lastAnalytics || performance.now() - state.lastWsMsgMs > 1200)) {
          applyBusinessAnalyticsUI(data.analytics, forceAnalytics);
          renderOverlays();
        }
      }
    } catch (_err) {
      updateConnectionPill({ connected: false, stream_state: "disconnected", last_error: "本地服务未响应" }, state.activeDeviceId);
    }
  }

  async function hydrateTelemetry() {
    try {
      const res = await fetch("api/telemetry", { cache: "no-store" });
      const data = await res.json();
      if (Array.isArray(data.history) && data.history.length > 0) {
        state.history = data.history;
        updateSparklines();
      }
    } catch (_err) {}
  }

  function populateDatasets(datasets) {
    state.datasets = datasets;
    const sig = datasets.map((d) => `${d.id}:${d.frame_count}:${d.first_hhmmss || ""}:${d.last_hhmmss || ""}`).join("|");
    if (sig === state.lastDatasetsSig && el.selectDataset.options.length > 0) return;
    state.lastDatasetsSig = sig;

    const prev = state.replayDatasetId;
    replaceNodeChildren(el.selectDataset);
    if (!datasets.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "暂无归档数据集（可从云端拉取或录制）";
      el.selectDataset.appendChild(opt);
      state.replayDatasetId = "";
      state.replayTotal = 0;
      state.replayIndex = 0;
      state.replayTimelineId = "";
      state.replayTimes = [];
      state.replayDeviceId = "";
      state.replayDate = "";
      el.sliderReplay.max = '0';
      updateReplayWallClockUI("");
      if (state.mode === 'replay') setMode('replay');
      return;
    }

    for (const ds of datasets) {
      const opt = document.createElement("option");
      opt.value = ds.id;
      const tag =
        ds.category === "recordings" ? "[录制]" : ds.category === "oss_cache" ? "[OSS]" : "[样本]";
      const hasTimes = ds.first_time && ds.last_time;
      if (ds.device_id && hasTimes) {
        const dShort = ds.date ? `${formatDateShort(ds.date)} ` : "";
        opt.textContent = `${tag} ${ds.device_id} · ${dShort}${ds.first_time}~${ds.last_time} (${ds.frame_count}帧)`;
      } else if (hasTimes) {
        opt.textContent = `${tag} ${ds.name} · ${ds.first_time}~${ds.last_time} (${ds.frame_count}帧)`;
      } else {
        opt.textContent = `${tag} ${ds.name} (${ds.frame_count}帧)`;
      }
      el.selectDataset.appendChild(opt);
    }
    const chosen = datasets.find((d) => d.id === prev) || datasets[0];
    state.replayDatasetId = chosen.id;
    state.replayTotal = chosen.frame_count;
    state.replayDeviceId = chosen.device_id || "";
    state.replayDate = chosen.date || "";
    el.selectDataset.value = chosen.id;
    el.sliderReplay.max = String(Math.max(0, chosen.frame_count - 1));
    if (prev !== chosen.id || state.replayIndex >= chosen.frame_count) {
      state.replayIndex = 0;
      el.sliderReplay.value = '0';
      if (state.mode === 'replay') return setMode('replay');
    }
    el.replayCounter.textContent = `${Math.min(state.replayIndex + 1, chosen.frame_count)} / ${chosen.frame_count}`;
    if (state.mode === 'replay' && state.replayTimelineId !== chosen.id) {
      ensureDatasetTimeline(chosen.id, false);
    }
  }

  async function ensureDatasetTimeline(dsId, force = false) {
    if (!dsId) {
      state.replayTimelineId = "";
      state.replayTimes = [];
      state.replayDeviceId = "";
      state.replayDate = "";
      updateReplayWallClockUI("");
      return [];
    }
    if (!force && state.replayTimelineId === dsId && Array.isArray(state.replayTimes) && state.replayTimes.length) {
      const hh = state.replayTimes[state.replayIndex] || "";
      if (hh) updateReplayWallClockUI(hh);
      return state.replayTimes;
    }
    const reqId = ++state.replayTimelineReq;
    try {
      const res = await fetch(`api/datasets/timeline?id=${encodeURIComponent(dsId)}`, { cache: "no-store" });
      if (!res.ok) return [];
      const data = await res.json();
      if (reqId !== state.replayTimelineReq || dsId !== state.replayDatasetId) return [];
      state.replayTimelineId = dsId;
      state.replayTimes = Array.isArray(data.times) ? data.times : [];
      state.replayDeviceId = data.device_id || "";
      state.replayDate = data.date || "";
      const curHh = state.replayTimes[state.replayIndex] || data.first_hhmmss || "";
      if (curHh) updateReplayWallClockUI(curHh);
      if (state.mode === "replay") fetchRadarToday(false);
      return state.replayTimes;
    } catch (_err) {
      return [];
    }
  }

  function findLocalNearestFrameIndex(targetHhmmss) {
    const targetS = hhmmssToSec(targetHhmmss);
    if (targetS === null || !Array.isArray(state.replayTimes) || !state.replayTimes.length) {
      return null;
    }
    const pairs = [];
    for (let i = 0; i < state.replayTimes.length; i++) {
      const s = hhmmssToSec(state.replayTimes[i]);
      if (s !== null) pairs.push([i, s]);
    }
    if (!pairs.length) return null;

    let bestIdx = pairs[0][0];
    let bestDelta = 1e9;
    for (let k = 0; k < pairs.length; k++) {
      const idx = pairs[k][0];
      const sec = pairs[k][1];
      const diff = Math.abs(sec - targetS);
      const circ = Math.min(diff, 86400 - diff);
      if (circ < bestDelta) {
        bestDelta = circ;
        bestIdx = idx;
        if (circ === 0) break;
      }
    }

    const firstS = pairs[0][1];
    const lastS = pairs[pairs.length - 1][1];
    const rawInBounds = firstS <= lastS
      ? (targetS >= firstS - 2 && targetS <= lastS + 2)
      : (targetS >= firstS - 2 || targetS <= lastS + 2);
    const inRange = Boolean(rawInBounds && bestDelta <= 20);
    const matched = state.replayTimes[bestIdx] || "";
    return {
      index: bestIdx,
      matchedHhmmss: matched,
      matchedTime: formatHhmmss(matched),
      deltaS: bestDelta,
      inRange: inRange,
    };
  }

  function updateOssBadge(oss) {
    state.ossStatus = oss;
    if (!el.ossBucketBadge || !oss) return;
    const regionLabel = oss.region === "cn-shanghai" ? "上海" : oss.region || "";
    el.ossBucketBadge.textContent = `${oss.bucket}${regionLabel ? ` · ${regionLabel}` : ""}`;
    el.ossBucketBadge.className = `badge mono ${oss.configured ? "ok" : "err"}`;
  }

  function pickOssPeriodTime(hhmmss) {
    const formatted = formatHhmmss(hhmmss) || String(hhmmss || "");
    if (!el.selectOssRange.value.startsWith("around_time:") && !el.selectOssRange.value.startsWith("from_time:")) {
      el.selectOssRange.value = "around_time:300";
    }
    el.ossStartHhmmWrap.hidden = false;
    if (ossStartTimeCtrl) ossStartTimeCtrl.setValue(formatted);
    else if (el.inputOssStartHhmm) el.inputOssStartHhmm.value = formatted;
    el.ossSyncStatus.textContent = `已选时刻 ${formatted}`;
  }

  function renderOssDayPeriodsUI(payload) {
    if (!el.ossDayBar || !el.ossPeriodChips || !el.ossPeriodsMeta) return;
    replaceNodeChildren(el.ossDayBar);
    replaceNodeChildren(el.ossPeriodChips);

    if (!payload || !payload.ok) {
      el.ossPeriodsMeta.textContent = (payload && payload.error) ? payload.error : "未探测时段";
      return;
    }

    const slots = Array.isArray(payload.slots) ? payload.slots : [];
    const periods = Array.isArray(payload.periods) ? payload.periods : [];
    const msTxt = payload.elapsed_ms != null ? ` (${Math.round(payload.elapsed_ms)}ms)` : "";
    el.ossPeriodsMeta.textContent = periods.length
      ? `${periods.length} 段连续录像${msTxt}`
      : `当日无上传记录${msTxt}`;

    const slotFrag = document.createDocumentFragment();
    for (let i = 0; i < slots.length; i++) {
      const sl = slots[i];
      const cell = document.createElement("button");
      cell.type = "button";
      cell.className = `oss-day-slot${sl.active ? " active" : ""}`;
      const endLabel = sl.end_hhmm ? `${sl.end_hhmm.slice(0, 2)}:${sl.end_hhmm.slice(2, 4)}` : "";
      if (sl.active) {
        const pickT = sl.first_hhmmss || `${sl.start_hhmm}00`;
        cell.title = `${sl.start_time}~${endLabel} 有录像（点击填入 ${formatHhmmss(pickT) || sl.start_time}）`;
        cell.addEventListener("click", () => pickOssPeriodTime(pickT));
      } else {
        cell.title = `${sl.start_time}~${endLabel} 无数据`;
        cell.disabled = true;
      }
      slotFrag.appendChild(cell);
    }
    el.ossDayBar.appendChild(slotFrag);

    if (!periods.length) {
      const hint = document.createElement("span");
      hint.className = "muted";
      hint.style.fontSize = "11px";
      hint.textContent = "当天暂无 .bin 热像上传记录";
      el.ossPeriodChips.appendChild(hint);
      return;
    }

    const chipFrag = document.createDocumentFragment();
    for (let i = 0; i < periods.length; i++) {
      const p = periods[i];
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "oss-period-chip mono";
      chip.textContent = p.label || `${p.start_time}~${p.end_time}`;
      chip.title = `起始 ${p.start_time}，点击自动填入`;
      chip.addEventListener("click", () => pickOssPeriodTime(p.first_hhmmss || `${p.start_hhmm}00`));
      chipFrag.appendChild(chip);
    }
    el.ossPeriodChips.appendChild(chipFrag);
  }

  async function loadOssDayPeriods(deviceId, dateStr, force = false) {
    if (!deviceId || !dateStr) {
      renderOssDayPeriodsUI({ ok: false, error: "请选择设备与日期" });
      return;
    }
    const key = `${deviceId}/${dateStr}`;
    state.ossPeriodsKey = key;
    if (el.ossPeriodsMeta) el.ossPeriodsMeta.textContent = "正在探测当日录像时段…";
    try {
      const url = `api/oss/periods?device_id=${encodeURIComponent(deviceId)}&date=${encodeURIComponent(dateStr)}${force ? "&force=1" : ""}`;
      const res = await fetch(url, { cache: "no-store" });
      const data = await res.json();
      if (state.ossPeriodsKey !== key) return;
      if (!res.ok || !data.ok) {
        renderOssDayPeriodsUI({ ok: false, error: data.error || `HTTP ${res.status}` });
        return;
      }
      renderOssDayPeriodsUI(data);
    } catch (err) {
      if (state.ossPeriodsKey === key) {
        renderOssDayPeriodsUI({ ok: false, error: `探测失败: ${err.message}` });
      }
    }
  }

  function populateOssDatesForDevice(devId, forcePeriods = false) {
    const prev = el.selectOssDate.value;
    replaceNodeChildren(el.selectOssDate);
    const item = state.ossCatalog.find((d) => d.device_id === devId);
    const dates = item && Array.isArray(item.dates) ? item.dates : [];
    if (!dates.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "无日期记录";
      el.selectOssDate.appendChild(opt);
      renderOssDayPeriodsUI({ ok: false, error: "该设备暂无云端日期" });
      return;
    }
    for (const d of dates) {
      const opt = document.createElement("option");
      opt.value = d.date;
      opt.textContent = d.date;
      el.selectOssDate.appendChild(opt);
    }
    const pickedDate = dates.some((d) => d.date === prev) ? prev : dates[0].date;
    el.selectOssDate.value = pickedDate;
    loadOssDayPeriods(devId, pickedDate, forcePeriods);
  }

  async function loadOssCatalog(force = false) {
    if (state.ossLoaded && !force) return;
    el.btnRefreshOss.disabled = true;
    el.ossSyncStatus.textContent = "读取目录中…";
    try {
      const res = await fetch("api/oss/catalog");
      const data = await res.json();
      if (data.oss) updateOssBadge(data.oss);
      if (!res.ok || !data.ok) throw new Error(data.error || `HTTP ${res.status}`);

      state.ossCatalog = Array.isArray(data.devices) ? data.devices : [];
      state.ossLoaded = true;

      if (Array.isArray(data.registered_devices) && data.registered_devices.length) {
        state.devices = data.registered_devices;
        syncDeviceSelector();
      }

      const prevDev = el.selectOssDevice.value;
      replaceNodeChildren(el.selectOssDevice);
      if (!state.ossCatalog.length) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "桶内暂无设备";
        el.selectOssDevice.appendChild(opt);
        populateOssDatesForDevice("");
        el.ossSyncStatus.textContent = "目录为空";
        return;
      }

      for (const dev of state.ossCatalog) {
        const opt = document.createElement("option");
        opt.value = dev.device_id;
        opt.textContent = `${dev.device_id} (${(dev.dates || []).length}天)`;
        el.selectOssDevice.appendChild(opt);
      }

      const preferred =
        state.ossCatalog.find((d) => d.device_id === prevDev) ||
        state.ossCatalog.find((d) => d.device_id === (getActiveReplayOrigin().deviceId || state.activeDeviceId)) ||
        state.ossCatalog[0];
      el.selectOssDevice.value = preferred.device_id;
      populateOssDatesForDevice(preferred.device_id, force);
      el.ossSyncStatus.textContent = `${state.ossCatalog.length} 台设备就绪`;
    } catch (err) {
      el.ossSyncStatus.textContent = `加载失败: ${err.message}`;
    } finally {
      el.btnRefreshOss.disabled = false;
    }
  }

  async function syncFromOssAndReplay() {
    if (state.ossSyncing) return;
    const deviceId = el.selectOssDevice.value;
    const dateStr = el.selectOssDate.value;
    if (!deviceId || !dateStr) {
      el.ossSyncStatus.textContent = "请选择设备与日期";
      return;
    }
    const [mode, countRaw] = String(el.selectOssRange.value || "latest:300").split(":");
    const maxFiles = Number(countRaw) || 300;
    const rawTime =
      (mode === "from_time" || mode === "around_time")
        ? (ossStartTimeCtrl ? ossStartTimeCtrl.getValue() : (el.inputOssStartHhmm ? el.inputOssStartHhmm.value.trim() : ""))
        : "";
    let normTarget = "";
    if (mode === "around_time" || (mode === "from_time" && rawTime)) {
      normTarget = normalizeTimeInput(rawTime);
      if (!normTarget) {
        el.ossSyncStatus.textContent = "请输入有效时:分:秒（00:00:00 ~ 23:59:59）";
        if (ossStartTimeCtrl) ossStartTimeCtrl.focus();
        else if (el.inputOssStartHhmm) el.inputOssStartHhmm.focus();
        return;
      }
    }
    if (mode === "around_time" && !normTarget) {
      el.ossSyncStatus.textContent = "请输入目标时刻";
      if (ossStartTimeCtrl) ossStartTimeCtrl.focus();
      else if (el.inputOssStartHhmm) el.inputOssStartHhmm.focus();
      return;
    }

    state.ossSyncing = true;
    el.btnSyncOss.disabled = true;
    el.btnSyncOss.textContent = "拉取中…";
    el.ossSyncStatus.textContent = `同步 ${deviceId}/${dateStr} (${maxFiles}帧)…`;
    try {
      const payload = {
        device_id: deviceId,
        date: dateStr,
        mode: mode,
        start_hhmm: normTarget || rawTime,
        max_files: maxFiles,
      };
      if (mode === "around_time") payload.target_hhmmss = normTarget;

      const res = await fetch("api/oss/sync", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok || !data.ok) throw new Error(data.error || `HTTP ${res.status}`);

      if (Array.isArray(data.datasets)) {
        state.lastDatasetsSig = "";
        populateDatasets(data.datasets);
      }
      const sec = (Number(data.elapsed_ms || 0) / 1000).toFixed(1);
      el.ossSyncStatus.textContent = data.matched > 0
        ? `完成 ${data.matched} 帧 (${sec}s)${data.matched_time ? ` · 定位 ${data.matched_time}` : ""}`
        : `该时段无匹配帧 (${sec}s)`;

      if (data.dataset_id) {
        stopReplayTimer();
        state.auditReport = null;
        el.auditSummaryBox.hidden = true;
        replaceNodeChildren(el.timelineMarkers);
        const ds = state.datasets.find((d) => d.id === data.dataset_id);
        if (ds) {
          const initIdx = Number.isInteger(data.initial_frame_index)
            ? Math.max(0, Math.min(ds.frame_count - 1, data.initial_frame_index))
            : 0;
          state.replayDatasetId = ds.id;
          state.replayTotal = ds.frame_count;
          state.replayIndex = initIdx;
          state.replayDeviceId = ds.device_id || deviceId;
          state.replayDate = ds.date || dateStr;
          el.selectDataset.value = ds.id;
          el.sliderReplay.max = String(Math.max(0, ds.frame_count - 1));
          el.sliderReplay.value = String(initIdx);
          el.replayCounter.textContent = `${initIdx + 1} / ${ds.frame_count}`;
          closeAllPopovers();
          setMode('replay');
          ensureDatasetTimeline(ds.id, true);
          if (data.matched_time) {
            setReplayJumpHint(
              data.match_delta_s === 0
                ? `已定位 ${data.matched_time} (#${initIdx + 1})`
                : `最近帧 ${data.matched_time}${data.match_delta_s != null ? ` (差 ${data.match_delta_s}s)` : ""}`,
              data.match_delta_s === 0 ? "ok" : "warn"
            );
          }
        }
      }
    } catch (err) {
      el.ossSyncStatus.textContent = `拉取失败: ${err.message}`;
    } finally {
      state.ossSyncing = false;
      el.btnSyncOss.disabled = false;
      el.btnSyncOss.textContent = "拉取并回放";
    }
  }

  async function jumpToWallClockTime(rawTime, opts = {}) {
    const norm = normalizeTimeInput(rawTime);
    if (!norm) {
      setReplayJumpHint("请输入有效数字时间（如 10 11 49）", "err");
      if (replayJumpTimeCtrl) replayJumpTimeCtrl.focus();
      else if (el.inputReplayJumpTime) el.inputReplayJumpTime.focus();
      return false;
    }
    const wallStr = formatHhmmss(norm);
    if (replayJumpTimeCtrl) replayJumpTimeCtrl.setValue(wallStr);
    else if (el.inputReplayJumpTime) el.inputReplayJumpTime.value = wallStr;

    const origin = getActiveReplayOrigin();
    const targetDev = opts.deviceId || origin.deviceId || state.activeDeviceId || "";
    const targetDate = opts.dateStr || origin.dateStr || getBeijingTodayYyyymmdd();

    // 1. Check whether the currently loaded dataset covers this exact wall-clock window
    const sameTargetDs =
      state.mode === "replay" &&
      state.replayDatasetId &&
      !opts.forceRemote &&
      (!origin.deviceId || !targetDev || origin.deviceId === targetDev) &&
      (!origin.dateStr || !targetDate || origin.dateStr === targetDate);

    if (sameTargetDs) {
      await ensureDatasetTimeline(state.replayDatasetId, false);
      const localSeek = findLocalNearestFrameIndex(norm);
      if (localSeek && localSeek.inRange) {
        stopReplayTimer();
        await loadReplayFrame(localSeek.index, true);
        setReplayJumpHint(
          localSeek.deltaS === 0
            ? `包内直达 ${localSeek.matchedTime} (#${localSeek.index + 1})`
            : `已定位最近帧 ${localSeek.matchedTime} (差 ${localSeek.deltaS}s)`,
          "ok"
        );
        return true;
      }
    }

    // 2. Fetch around_time window from Aliyun OSS and land directly on target second
    if (!targetDev || !targetDate) {
      setReplayJumpHint("当前数据集无设备/日期标识，请先在云端归档选择设备", "err");
      return false;
    }
    if (state.ossSyncing) {
      setReplayJumpHint("正在同步云端数据，请稍候…", "warn");
      return false;
    }

    state.ossSyncing = true;
    if (el.btnReplayJumpTime) el.btnReplayJumpTime.disabled = true;
    setReplayJumpHint(`正在从 OSS 定位 ${wallStr}…`, "warn");
    try {
      const res = await fetch("api/oss/sync", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          device_id: targetDev,
          date: targetDate,
          mode: "around_time",
          target_hhmmss: norm,
          max_files: 300,
        }),
      });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        setReplayJumpHint(data.error || `OSS 定位失败 (${res.status})`, "err");
        return false;
      }
      if (!data.matched || !data.dataset_id) {
        setReplayJumpHint(`${formatDateShort(targetDate)} 在 ${wallStr} 之后暂无录像`, "warn");
        return false;
      }
      if (Array.isArray(data.datasets)) {
        state.lastDatasetsSig = "";
        populateDatasets(data.datasets);
      }
      const ds = state.datasets.find((d) => d.id === data.dataset_id);
      if (!ds) {
        setReplayJumpHint("已同步但未索引到回放数据集", "err");
        return false;
      }
      const initIdx = Number.isInteger(data.initial_frame_index)
        ? Math.max(0, Math.min(ds.frame_count - 1, data.initial_frame_index))
        : 0;
      stopReplayTimer();
      state.auditReport = null;
      el.auditSummaryBox.hidden = true;
      replaceNodeChildren(el.timelineMarkers);
      state.replayDatasetId = ds.id;
      state.replayTotal = ds.frame_count;
      state.replayIndex = initIdx;
      state.replayDeviceId = ds.device_id || targetDev;
      state.replayDate = ds.date || targetDate;
      el.selectDataset.value = ds.id;
      el.sliderReplay.max = String(Math.max(0, ds.frame_count - 1));
      el.sliderReplay.value = String(initIdx);
      el.replayCounter.textContent = `${initIdx + 1} / ${ds.frame_count}`;
      setMode("replay");
      ensureDatasetTimeline(ds.id, true);
      const delta = data.match_delta_s;
      setReplayJumpHint(
        delta === 0
          ? `OSS 精准定位 ${data.matched_time} (#${initIdx + 1})`
          : `最近可用帧 ${data.matched_time}${delta != null ? ` (差 ${delta}s)` : ""}`,
        delta != null && delta <= 3 ? "ok" : "warn"
      );
      return true;
    } catch (err) {
      setReplayJumpHint(`定位失败: ${err.message}`, "err");
      return false;
    } finally {
      state.ossSyncing = false;
      if (el.btnReplayJumpTime) el.btnReplayJumpTime.disabled = false;
    }
  }

  // ---------------------------------------------------------------------------
  // 12. Replay Controller & Hardware Health Check
  // ---------------------------------------------------------------------------
  function updateReplayDisplay() {
    if (state.mode !== 'replay') return;
    const playing = state.replayPlaying;
    const label = state.replayFailed ? '读取失败' : !state.replayTotal ? '暂无归档'
      : playing ? '播放中' : state.replayRequest || state.seekTimer ? '读取中' : '已暂停';
    el.btnReplayPlay.disabled = el.btnReplayPrev.disabled = el.btnReplayNext.disabled =
      el.sliderReplay.disabled = !state.replayTotal;
    el.connPill.textContent = `回放 · ${label}`;
    el.connPill.title = '归档回放状态，设备连接见设备号左侧指示灯';
    el.connPill.className = `conn-pill mono ${state.replayFailed ? 'err' : playing ? 'ok' : 'warn'}`;
    el.kpiFps.textContent = playing ? `${state.replayFps} FPS` : label;
    el.kpiSensorFps.textContent = `归档回放 · 设定 ${state.replayFps} FPS`;
  }

  function cancelReplayRequest() {
    clearTimeout(state.seekTimer);
    state.seekTimer = null;
    if (state.replayRequest && typeof state.replayRequest.abort === "function") {
      state.replayRequest.abort();
    }
    state.replayRequest = null;
  }

  function stopReplayTimer() {
    cancelReplayRequest();
    state.replayPlaying = false;
    updateReplayDisplay();
    el.btnReplayPlay.textContent = "播放";
    if (state.replayTimer) {
      clearInterval(state.replayTimer);
      state.replayTimer = null;
    }
  }

  async function loadReplayFrame(index, resetTemporal = true) {
    if (state.mode !== 'replay' || !state.replayDatasetId || !state.replayTotal) return;
    const clamped = Math.max(0, Math.min(index, state.replayTotal - 1));
    cancelReplayRequest();
    const request = typeof AbortController !== "undefined" ? new AbortController() : { signal: undefined, abort: function () {} };
    state.replayRequest = request;
    state.replayFailed = false;
    updateReplayDisplay();
    try {
      const resetFlag = resetTemporal ? "&reset=1" : "";
      const url = `api/datasets/frame?id=${encodeURIComponent(state.replayDatasetId)}&index=${clamped}${resetFlag}`;
      const fetchOpts = request.signal ? { signal: request.signal, cache: "no-store" } : { cache: "no-store" };
      const res = await fetch(url, fetchOpts);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const buf = await res.arrayBuffer();
      // Decode writes into shared pixel buffers, so discard late results before decoding.
      if (state.replayRequest !== request) return;
      const { meta, pixelsDk, alphaU8 } = decodeBinaryPacket(buf);
      state.replayIndex = clamped;
      el.sliderReplay.value = String(clamped);
      el.replayCounter.textContent = `${clamped + 1} / ${meta.frame_total}`;

      state.rawPixelsDk = pixelsDk;
      applyFrameTelemetry(meta);
      processPixels(pixelsDk, resetTemporal, alphaU8);
      renderThermalFrame();
      highlightActiveTimelineItem();
    } catch (error) {
      if (state.replayRequest !== request) return;
      state.replayFailed = true;
      stopReplayTimer();
      el.sliderReplay.value = String(state.replayIndex);
      const message = `第 ${clamped + 1} 帧读取失败，请重新定位或播放`;
      if (!state.lastMeta) el.emptyMsg.textContent = message;
      else {
        el.staleBanner.textContent = `${message} · 仍显示第 ${state.replayIndex + 1} 帧`;
        el.staleBanner.className = 'banner banner-warn';
        el.staleBanner.hidden = false;
      }
    } finally {
      if (state.replayRequest === request) {
        state.replayRequest = null;
        updateReplayDisplay();
      }
    }
  }

  function startReplayTimer() {
    if (state.mode !== 'replay' || !state.replayTotal) return;
    clearInterval(state.replayTimer);
    state.replayPlaying = true;
    state.replayFailed = false;
    updateReplayDisplay();
    el.btnReplayPlay.textContent = "暂停";
    const intervalMs = Math.max(30, Math.round(1000 / state.replayFps));
    state.replayTimer = setInterval(() => {
      if (state.replayRequest || state.seekTimer) return;
      const next = (state.replayIndex + 1) % state.replayTotal;
      loadReplayFrame(next, next === 0);
    }, intervalMs);
  }

  async function runDatasetHealthCheck(datasetId) {
    const targetId = datasetId || state.replayDatasetId || (state.datasets[0] && state.datasets[0].id);
    if (!targetId) {
      el.healthReportBody.textContent = "当前没有可体检的数据集。";
      return;
    }
    setTuningDrawerOpen(true, "hardware");
    el.btnQuickAnalyze.disabled = true;
    el.healthReportBody.textContent = `正在校验 ${targetId} 的 CRC 与硬件指标…`;
    try {
      const res = await fetch(`api/datasets/analyze?id=${encodeURIComponent(targetId)}`);
      const r = await res.json();
      if (!res.ok) throw new Error(r.error || "体检失败");

      const crcCls = r.crc_pass_rate_pct === 100 ? "ok" : "err";
      const vddCls = r.vdd.within_precision_3v30_10mv ? "ok" : r.vdd.within_normal_3v2_3v4 ? "warn" : "err";
      const outCls = r.outlier_pixels.within_spec ? "ok" : "err";

      const frag = document.createDocumentFragment();
      const head = document.createElement("div");
      head.className = "mono muted";
      head.style.cssText = "font-size:11px;margin-bottom:6px;";
      head.textContent = `${r.dataset_name} · ${r.total_frames} 帧 (${r.elapsed_sensor_s}s)`;
      frag.appendChild(head);

      const grid = document.createElement("div");
      grid.className = "health-grid";
      const items = [
        ["CRC-16 通过率", `${r.crc_pass_rate_pct}% (${r.crc_ok_count}/${r.total_frames})`, crcCls],
        ["帧率 (收/模组)", `${r.effective_received_fps} / ${r.sensor_internal_fps} FPS`, ""],
        ["供电 VDD (纹波)", `${r.vdd.mean_v}V (${r.vdd.ripple_mv}mV)`, vddCls],
        ["Tdie 温漂", `${r.die_temp_c.start_c}→${r.die_temp_c.end_c}°C (Δ${r.die_temp_c.drift_c}°)`, ""],
        ["静态异常像元", `${r.outlier_pixels.candidate_count} / ≤${r.outlier_pixels.spec_limit}`, outCls],
        ["场景温区", `${r.scene_temp_c.min_c} ~ ${r.scene_temp_c.max_c}°C`, ""],
      ];
      for (const [kText, vText, cls] of items) {
        const cell = document.createElement("div");
        cell.className = "health-cell";
        const kEl = document.createElement("span");
        kEl.className = "k";
        kEl.textContent = kText;
        const vEl = document.createElement("span");
        vEl.className = cls ? `v ${cls}` : "v";
        vEl.textContent = vText;
        cell.appendChild(kEl);
        cell.appendChild(vEl);
        grid.appendChild(cell);
      }
      frag.appendChild(grid);
      replaceNodeChildren(el.healthReportBody, frag);
    } catch (err) {
      el.healthReportBody.textContent = `体检失败: ${err.message}`;
    } finally {
      el.btnQuickAnalyze.disabled = false;
    }
  }

  // ---------------------------------------------------------------------------
  // 13. Mode Switching, Colormaps & Exports
  // ---------------------------------------------------------------------------
  function setMode(mode) {
    state.mode = mode;
    document.body.dataset.mode = mode;
    const isLive = mode === "live";
    el.btnModeLive.classList.toggle("active", isLive);
    el.btnModeLive.setAttribute("aria-selected", String(isLive));
    el.btnModeReplay.classList.toggle("active", !isLive);
    el.btnModeReplay.setAttribute("aria-selected", String(!isLive));
    el.replayBar.hidden = isLive;
    closeAllPopovers();
    requestAnimationFrame(() => syncWorkspaceLayout(true));

    if (isLive && location.hash === '#replay') history.replaceState(null, '', location.pathname + location.search);
    state.replayFailed = false;
    stopReplayTimer();
    state.liveHeld = false;
    state.liveSignature = '';
    state.lastAdvanceMs = 0;
    state.lastMeta = null;
    state.hoverSensor = null;
    state.hasPersonAlpha = false;
    state.rawPixelsDk = null;
    state.emaBufferC = null;
    state.displayTempC = null;
    state.renderTempC = null;
    resetLivePacer();
    state.needsSnap = true;
    state.visualTracks.clear();
    state.lastAnalytics = null;
    state.auditReport = null;
    state.lastEventSig = '';
    renderEventTimeline([], false);
    tCtx.clearRect(0, 0, el.thermalCanvas.width, el.thermalCanvas.height);
    oCtx.clearRect(0, 0, el.overlayCanvas.width, el.overlayCanvas.height);
    el.emptyOverlay.hidden = false;
    el.auditSummaryBox.hidden = el.staleBanner.hidden = el.algoAlertBanner.hidden = true;
    el.personEmptyPill.hidden = el.hoverReadout.hidden = el.uncalibratedBanner.hidden = true;
    replaceNodeChildren(el.timelineMarkers);
    for (const field of [el.statMax, el.statMin, el.statMean, el.crcBadge, el.kpiFc, el.kpiVdd,
      el.kpiVddNote, el.kpiTdie, el.kpiTdieNote, el.kpiErrCount]) field.textContent = '--';
    state.draggingRoi = false;
    state.dragStart = null;
    clearMeasurementOverlays();
    el.statRoiWrap.hidden = true;
    el.tabPaneAlgo.classList.add('awaiting-frame');
    el.statAmb.textContent = el.statProcMs.textContent = '--';
    el.cbMin.textContent = el.cbMax.textContent = el.cbMid.textContent = '--';
    syncScopeAnalyticsConfig();
    if (isLive) {
      setReplayJumpHint("");
      state.radarHoverIndex = -1;
      el.stageTitle.textContent = `${state.activeDeviceId || '待确认设备'} · 实时监测`;
      syncDeviceSelector();
      applyRadarVitalsUI(state.radarLatest, null);
      fetchRadarToday(false);
      if (state.switchingDevice) {
        el.emptyMsg.textContent = el.stageSubMeta.textContent = '正在切换设备…';
        el.connPill.textContent = '切换中…';
        el.connPill.className = 'conn-pill mono';
        return;
      }
      updateConnectionPill(state.lastStreamInfo, state.activeDeviceId);
      requestLatestLiveFrame();
    } else {
      state.radarHoverIndex = -1;
      el.stageTitle.textContent = '归档回放';
      stopHttpLiveFallback();
      el.stageSubMeta.textContent = '';
      el.emptyMsg.textContent = state.replayTotal ? '正在读取归档…' : '暂无本地归档';
      el.replayCounter.textContent = `${state.replayTotal ? state.replayIndex + 1 : 0} / ${state.replayTotal}`;
      updateReplayWallClockUI((Array.isArray(state.replayTimes) && state.replayTimes[state.replayIndex]) || "");
      ensureDatasetTimeline(state.replayDatasetId, false);
      fetchRadarToday(false);
      if (state.replayTotal) loadReplayFrame(state.replayIndex, true);
    }
    syncWorkspaceLayout(true);
  }

  function selectColormap(cmap) {
    state.colormap = cmap;
    el.activeColormapName.textContent = cmap.name;
    document.querySelectorAll(".cmap-item").forEach((btn) => {
      const active = btn.dataset.id === cmap.id;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    renderThermalFrame();
  }

  function buildColormapLists() {
    replaceNodeChildren(el.colormapList);

    const makeCmapBtn = (cmap) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `cmap-item ${cmap.id === state.colormap.id ? "active" : ""}`;
      btn.dataset.id = cmap.id;
      btn.setAttribute("role", "option");
      btn.setAttribute("aria-selected", String(cmap.id === state.colormap.id));

      const nameSpan = document.createElement("span");
      nameSpan.textContent = cmap.name;
      const bar = document.createElement("span");
      bar.className = "cmap-bar";
      bar.style.background = lutToCssGradient(cmap.lut);

      btn.appendChild(nameSpan);
      btn.appendChild(bar);
      btn.addEventListener("click", () => {
        selectColormap(cmap);
      });
      return btn;
    };

    for (const cmap of COLORMAPS) {
      el.colormapList.appendChild(makeCmapBtn(cmap));
    }
  }

  function clearMeasurementOverlays() {
    state.pins = [];
    state.roi = null;
    renderOverlays();
  }

  function exportPng(opts = {}) {
    if (!state.displayTempC) {
      if (opts && opts.fromReplayBar) {
        setReplayJumpHint("当前暂无可截图画面", "warn");
      }
      return;
    }
    const barH = 28;
    const cw = el.thermalCanvas.width;
    const ch = el.thermalCanvas.height;
    const merged = document.createElement("canvas");
    merged.width = cw;
    merged.height = ch + barH;
    const mctx = merged.getContext("2d");
    mctx.drawImage(el.thermalCanvas, 0, 0);
    mctx.drawImage(el.overlayCanvas, 0, 0);

    // Crisp non-intrusive metadata footer bar right below the thermal image
    const meta = state.lastMeta || {};
    const hdr = meta.header || {};
    const st = meta.stats || {};
    const an = meta.analytics || state.lastAnalytics || null;
    const dev =
      (state.mode === "replay" ? (state.replayDeviceId || meta.dataset_device_id || meta.dataset_name) : state.activeDeviceId) ||
      state.activeDeviceId ||
      "MI1602";
    const datePart = state.mode === "replay" ? (state.replayDate || meta.dataset_date || "") : getBeijingTodayYyyymmdd();
    const rawWall =
      state.mode === "replay"
        ? (state.replayWallTime && state.replayWallTime !== "--:--:--"
            ? state.replayWallTime
            : (meta.wall_time || formatHhmmss(meta.hhmmss || parseFilenameHhmmss(meta.filename || ""))))
        : (meta.received_at ? new Date(meta.received_at * 1000).toTimeString().slice(0, 8) : "");
    const safeWall = String(rawWall || "").replace(/:/g, "");
    const fc = hdr.frame_counter != null ? hdr.frame_counter : "frame";
    const frameTag =
      state.mode === "replay" && state.replayTotal > 0
        ? `第 ${state.replayIndex + 1}/${state.replayTotal} 帧`
        : `FC #${fc}`;
    const pCount = an && typeof an.person_count === "number" ? `人数 ${an.person_count}` : "";
    const ambStr = an && typeof an.ambient_c === "number" ? `环温 ${an.ambient_c.toFixed(1)}°C` : "";
    const maxStr = typeof st.max_c === "number" ? `最高 ${st.max_c.toFixed(1)}°C` : "";

    mctx.fillStyle = "#0f172a";
    mctx.fillRect(0, ch, cw, barH);
    mctx.fillStyle = "#334155";
    mctx.fillRect(0, ch, cw, 1);
    const fontPx = Math.max(12, Math.round(cw * 0.015));
    mctx.font = `600 ${fontPx}px ui-monospace, SFMono-Regular, Menlo, Consolas, "Microsoft YaHei", monospace`;
    mctx.textBaseline = "middle";
    const leftText = [dev, datePart, rawWall, frameTag].filter(Boolean).join(" · ");
    const rightText = [pCount, ambStr, maxStr].filter(Boolean).join(" · ");
    mctx.fillStyle = "#e2e8f0";
    mctx.textAlign = "left";
    mctx.fillText(leftText, 10, ch + barH / 2 + 1);
    if (rightText) {
      mctx.fillStyle = "#7dd3fc";
      mctx.textAlign = "right";
      mctx.fillText(rightText, cw - 10, ch + barH / 2 + 1);
    }

    const cleanDev = String(dev).replace(/[^a-zA-Z0-9_-]/g, "_");
    const fname =
      state.mode === "replay"
        ? `thermal_${cleanDev}${datePart ? `_${datePart}` : ""}${safeWall ? `_${safeWall}` : ""}_f${state.replayIndex + 1}.png`
        : `thermal_${cleanDev}${safeWall ? `_${safeWall}` : ""}_fc${fc}.png`;
    const a = document.createElement("a");
    a.download = fname;
    a.href = merged.toDataURL("image/png");
    a.click();
    if (opts && opts.fromReplayBar) {
      setReplayJumpHint(`已截图 ${rawWall || frameTag}`, "ok");
    }
  }

  function exportCsv() {
    if (!state.rawPixelsDk) return;
    const rows = [];
    for (let y = 0; y < SENSOR_H; y++) {
      const cols = [];
      for (let x = 0; x < SENSOR_W; x++) {
        cols.push((state.rawPixelsDk[y * SENSOR_W + x] * 0.1 - KELVIN_OFFSET).toFixed(2));
      }
      rows.push(cols.join(","));
    }
    const blob = new Blob([rows.join("\n")], { type: "text/csv;charset=utf-8" });
    const a = document.createElement("a");
    const fc = state.lastMeta ? state.lastMeta.header.frame_counter : "frame";
    a.download = `thermal_${state.activeDeviceId}_fc${fc}.csv`;
    a.href = URL.createObjectURL(blob);
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  async function toggleRecording() {
    if (!state.recorderActive) {
      const res = await fetch("api/recorder/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label: "" }),
      });
      const data = await res.json();
      updateRecorderButtons(data.recorder);
    } else {
      const res = await fetch("api/recorder/stop", { method: "POST" });
      const data = await res.json();
      updateRecorderButtons(data.recorder);
      if (data.datasets) populateDatasets(data.datasets);
    }
  }

  function eventToSensorCoord(evt) {
    const rect = el.overlayCanvas.getBoundingClientRect();
    const { w: dispW, h: dispH } = getDisplayDims();
    const dx = Math.floor(((evt.clientX - rect.left) / rect.width) * dispW);
    const dy = Math.floor(((evt.clientY - rect.top) / rect.height) * dispH);
    if (dx < 0 || dy < 0 || dx >= dispW || dy >= dispH) return null;
    return displayToSensor(dx, dy);
  }

  function eventToSensorCoordClamped(evt) {
    const rect = el.overlayCanvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const { w: dispW, h: dispH } = getDisplayDims();
    const dx = Math.max(0, Math.min(dispW - 1, Math.floor(((evt.clientX - rect.left) / rect.width) * dispW)));
    const dy = Math.max(0, Math.min(dispH - 1, Math.floor(((evt.clientY - rect.top) / rect.height) * dispH)));
    return displayToSensor(dx, dy);
  }

  function findHitBedHandle(evt, poly) {
    if (!Array.isArray(poly) || poly.length < 3) return -1;
    const rect = el.overlayCanvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return -1;
    const cw = el.overlayCanvas.width;
    const ch = el.overlayCanvas.height;
    const { w: dispW, h: dispH } = getDisplayDims();
    const scaleX = cw / dispW;
    const scaleY = ch / dispH;
    const px = ((evt.clientX - rect.left) / rect.width) * cw;
    const py = ((evt.clientY - rect.top) / rect.height) * ch;
    const hitRadius = Math.max(16, Math.min(32, 18 * (cw / rect.width)));

    let bestIdx = -1;
    let bestDist = hitRadius;
    for (let i = 0; i < poly.length; i++) {
      const d = sensorToDisplay(poly[i][0], poly[i][1]);
      const hx = (d.dx + 0.5) * scaleX;
      const hy = (d.dy + 0.5) * scaleY;
      const dist = Math.hypot(px - hx, py - hy);
      if (dist <= bestDist) {
        bestDist = dist;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  function setOutputMode(mode) {
    const valid = mode === "person_only" || mode === "focus" ? mode : "raw";
    state.outputMode = valid;
    try {
      localStorage.setItem(OUTPUT_MODE_STORAGE_KEY, valid);
    } catch (_e) {}

    if (el.selectOutputMode) {
      el.selectOutputMode.value = valid;
    }

    if (valid === 'raw' && settings.config) state.algoEnabled = settings.config.enabled;
    updateAlgoButton();
    // Keep the existing automatic enable on entering a person view with detection off.
    if (valid !== "raw" && state.lastAnalytics && state.lastAnalytics.enabled === false) {
      saveAnalyticsConfigPatch({ enabled: true });
    }

    if (state.displayTempC) {
      const [lo, hi] = computeDisplayRange(state.displayTempC, state.hasPersonAlpha ? bufAlphaF : null);
      state.targetScaleMinC = lo;
      state.targetScaleMaxC = hi;
      state.scaleMinC = lo;
      state.scaleMaxC = hi;
      renderThermalFrame(false);
    }
  }

  // ---------------------------------------------------------------------------
  // 14. Event Bindings
  // ---------------------------------------------------------------------------
  function bindEvents() {
    // Output Mode Switch (Full / Person-Only / Focus)
    if (el.selectOutputMode) {
      el.selectOutputMode.addEventListener("change", () => setOutputMode(el.selectOutputMode.value));
    }

    // Left Data Drawer & Right Tuning Drawer Controls
    if (el.btnOpenDataDrawer) {
      el.btnOpenDataDrawer.addEventListener("click", () => setDataDrawerOpen(!state.dataDrawerOpen));
    }
    if (el.btnCloseDataDrawer) {
      el.btnCloseDataDrawer.addEventListener("click", () => setDataDrawerOpen(false));
    }
    if (el.railMetricsClick) {
      el.railMetricsClick.addEventListener("click", () => setDataDrawerOpen(true));
    }
    if (el.btnToggleTuning) {
      el.btnToggleTuning.addEventListener("click", () => setTuningDrawerOpen(!state.tuningDrawerOpen));
    }
    if (el.btnCloseTuningDrawer) {
      el.btnCloseTuningDrawer.addEventListener("click", () => setTuningDrawerOpen(false));
    }
    const toggleRailTab = (tab) => {
      if (state.tuningDrawerOpen && state.activeInspectorTab === tab) {
        setTuningDrawerOpen(false);
      } else {
        setTuningDrawerOpen(true, tab);
      }
    };
    if (el.railTabParams) el.railTabParams.addEventListener("click", () => toggleRailTab("params"));
    if (el.railTabImage) el.railTabImage.addEventListener("click", () => toggleRailTab("image"));
    if (el.railTabHardware) el.railTabHardware.addEventListener("click", () => toggleRailTab("hardware"));

    el.tabBtnAlgo.addEventListener("click", () => setInspectorTab("params"));
    el.tabBtnImage.addEventListener("click", () => setInspectorTab("image"));
    el.tabBtnHardware.addEventListener("click", () => setInspectorTab("hardware"));

    window.addEventListener("keydown", (evt) => {
      if (evt.key === "Escape" && !state.drawingBedRoi && !isWideDocked()) {
        if (state.dataDrawerOpen) setDataDrawerOpen(false);
        if (state.tuningDrawerOpen) setTuningDrawerOpen(false);
      }
    });

    // Mode Switch
    el.btnModeLive.addEventListener("click", () => setMode("live"));
    el.btnModeReplay.addEventListener("click", () => setMode("replay"));
    el.btnHoldLive.addEventListener('click', () => {
      if (state.mode !== 'live' || !state.lastMeta) return;
      state.liveHeld = !state.liveHeld;
      if (!state.liveHeld) {
        state.needsSnap = true;
        state.emaBufferC = null;
        state.visualTracks.clear();
        // The render loop takes only the newest queued packet when snapping.
        if (!state.liveFrameQueue.length) requestLatestLiveFrame();
      }
      updateLiveDisplay();
    });

    // Unified Device Selector & Add Device Popover
    el.selectDevice.addEventListener("change", () => switchLiveDevice(el.selectDevice.value));
    el.btnToggleAddDevice.addEventListener("click", (evt) => {
      evt.stopPropagation();
      if (togglePopover(el.addDevicePopover)) {
        el.inputAddDevice.value = "";
        el.inputAddDevice.focus();
      }
    });

    const submitAddDevice = async () => {
      const devId = el.inputAddDevice.value.trim();
      if (!devId) return;
      closeAllPopovers();
      await switchLiveDevice(devId);
    };
    el.btnConfirmAddDevice.addEventListener("click", submitAddDevice);
    el.inputAddDevice.addEventListener("keydown", (evt) => {
      if (evt.key === "Enter") submitAddDevice();
      else if (evt.key === "Escape") closeAllPopovers();
    });

    // Topbar Quick Utilities
    el.btnRecordTop.addEventListener("click", toggleRecording);

    el.btnConnToggle.addEventListener("click", async () => {
      if (state.streamConnected) {
        await fetch("api/stream/disconnect", { method: "POST" });
        await refreshStatus();
      } else {
        await switchLiveDevice(state.activeDeviceId);
      }
    });

    // OSS Archive Popover & Overflow Menu
    el.btnToggleOssPanel.addEventListener("click", (evt) => {
      evt.stopPropagation();
      if (togglePopover(el.ossPopover)) {
        if (state.ossLoaded && el.selectOssDevice.value && el.selectOssDate.value) {
          loadOssDayPeriods(el.selectOssDevice.value, el.selectOssDate.value, false);
        } else {
          loadOssCatalog(false);
        }
      }
    });
    el.btnRefreshOss.addEventListener("click", () => loadOssCatalog(true));
    el.selectOssDevice.addEventListener("change", () => populateOssDatesForDevice(el.selectOssDevice.value, false));
    el.selectOssDate.addEventListener("change", () => loadOssDayPeriods(el.selectOssDevice.value, el.selectOssDate.value, false));
    el.selectOssRange.addEventListener("change", () => {
      const needsTime =
        el.selectOssRange.value.startsWith("from_time:") ||
        el.selectOssRange.value.startsWith("around_time:");
      el.ossStartHhmmWrap.hidden = !needsTime;
      const hasVal = ossStartTimeCtrl ? ossStartTimeCtrl.getValue() : (el.inputOssStartHhmm ? el.inputOssStartHhmm.value : "");
      if (needsTime && !hasVal) {
        if (ossStartTimeCtrl) ossStartTimeCtrl.focus();
        else if (el.inputOssStartHhmm) el.inputOssStartHhmm.focus();
      }
    });
    el.btnSyncOss.addEventListener("click", syncFromOssAndReplay);
    ossStartTimeCtrl = createSegmentedTimeControl(
      el.ossStartTimeBox,
      el.inputOssStartHH,
      el.inputOssStartMM,
      el.inputOssStartSS,
      el.inputOssStartHhmm,
      () => syncFromOssAndReplay()
    );

    replayJumpTimeCtrl = createSegmentedTimeControl(
      el.replayJumpTimeBox,
      el.inputReplayJumpHH,
      el.inputReplayJumpMM,
      el.inputReplayJumpSS,
      el.inputReplayJumpTime,
      (val) => jumpToWallClockTime(val)
    );
    if (el.btnReplayJumpTime) {
      el.btnReplayJumpTime.addEventListener("click", () => {
        const val = replayJumpTimeCtrl
          ? replayJumpTimeCtrl.getValue()
          : (el.inputReplayJumpTime ? el.inputReplayJumpTime.value : "");
        jumpToWallClockTime(val);
      });
    }

    // Global click-outside & Esc dismiss for popovers & bed drawing
    document.addEventListener("click", (evt) => {
      const target = evt.target;
      if (POPOVERS.some((p) => !p.hidden && p.contains(target))) return;
      closeAllPopovers();
    });

    window.addEventListener("keydown", (evt) => {
      if (evt.key === "Escape") {
        closeAllPopovers();
        if (state.drawingBedRoi) setBedDrawMode(false, { stopLive: true });
      } else if (evt.key === "Enter" && state.drawingBedRoi && state.bedRoiDraft && !state.autoBedBusy) {
        const tag = (evt.target && evt.target.tagName) || "";
        if (tag !== "INPUT" && tag !== "TEXTAREA" && tag !== "SELECT") {
          evt.preventDefault();
          commitBedRoiDraft();
        }
      }
    });

    // Tracks collapse toggle
    el.btnToggleTracks.addEventListener("click", () => {
      state.tracksExpanded = !state.tracksExpanded;
      syncTracksCollapse();
    });

    // Bed ROI & Algorithm Controls
    el.btnDrawBedRoi.addEventListener("click", () => setBedDrawMode(!state.drawingBedRoi, { stopLive: true }));
    el.btnCancelBedDraw.addEventListener("click", () => setBedDrawMode(false, { stopLive: true }));
    el.btnBannerCalibrate.addEventListener("click", () => setBedDrawMode(true));
    if (el.btnBannerAutoBed) {
      el.btnBannerAutoBed.addEventListener("click", triggerAutoBedDetect);
    }
    if (el.btnBedAutoDetect) {
      el.btnBedAutoDetect.addEventListener("click", triggerAutoBedDetect);
    }
    if (el.btnSaveBedRoi) {
      el.btnSaveBedRoi.addEventListener("click", commitBedRoiDraft);
    }
    if (el.btnClearBedInBanner) {
      el.btnClearBedInBanner.addEventListener("click", () => {
        setBedDrawMode(false, { stopLive: true });
        saveAnalyticsConfigPatch({ bed_roi: null });
      });
    }
    if (el.btnApplyInstallBed) {
      el.btnApplyInstallBed.addEventListener("click", async () => {
        const ab = state.installCheck && state.installCheck.auto_bed;
        if (ab && ab.ok && ab.bed_roi) {
          await saveAnalyticsConfigPatch({ bed_roi: ab.bed_roi });
        }
      });
    }
    if (el.btnEditInstallBed) {
      el.btnEditInstallBed.addEventListener("click", () => {
        const ab = state.installCheck && state.installCheck.auto_bed;
        if (ab && ab.ok && ab.bed_roi) {
          setBedDrawMode(true, {
            draft: bedToQuad(ab.bed_roi),
            source: ab.bed_roi.source || "auto_install_check",
            warning: (Array.isArray(ab.warnings) && ab.warnings[0]) || "",
          });
        }
      });
    }

    el.btnReloadConfig.addEventListener('click', syncScopeAnalyticsConfig);
    el.btnClearBedRoi.addEventListener('click', () => {
      setBedDrawMode(false);
      saveAnalyticsConfigPatch({ bed_roi: null });
    });

    el.btnAlgoEnabled.addEventListener('click', () => {
      if (state.outputMode === 'raw') {
        saveAnalyticsConfigPatch({ enabled: !state.algoEnabled });
        return;
      }
      state.algoEnabled = !state.algoEnabled;
      if (!state.algoEnabled) el.algoAlertBanner.hidden = true;
      showSettings('ready', `画面叠加已${state.algoEnabled ? '显示' : '隐藏'}，本地参数未改动`);
    });

    el.btnAlgoTrail.addEventListener("click", () => {
      state.showTrails = !state.showTrails;
      el.btnAlgoTrail.classList.toggle("active", state.showTrails);
      renderOverlays();
    });

    el.btnAlgoReset.addEventListener("click", async () => {
      state.auditReport = null;
      el.auditSummaryBox.hidden = true;
      replaceNodeChildren(el.timelineMarkers);
      await fetch("api/analytics/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scope: currentScope() }),
      });
      if (state.mode === "replay" && state.replayDatasetId) {
        loadReplayFrame(state.replayIndex, true);
      }
    });

    el.selectMountMode.addEventListener("change", () => {
      state.mountMode = el.selectMountMode.value;
      saveAnalyticsConfigPatch({ mount_mode: state.mountMode });
    });

    if (el.selectPerceptionBackend) {
      el.selectPerceptionBackend.addEventListener("change", () => {
        state.perceptionBackend = el.selectPerceptionBackend.value;
        saveAnalyticsConfigPatch({ perception_backend: state.perceptionBackend });
      });
    }

    if (el.selectDeviceProfile) {
      el.selectDeviceProfile.addEventListener("change", () => {
        state.deviceProfile = el.selectDeviceProfile.value;
        saveAnalyticsConfigPatch({ device_profile: state.deviceProfile });
      });
    }

    if (el.chkShowSceneSeparation) {
      el.chkShowSceneSeparation.addEventListener("change", () => {
        state.showSceneSeparation = Boolean(el.chkShowSceneSeparation.checked);
        renderOverlays();
      });
    }

    // Imaging & Export Controls
    el.selectRangeMode.addEventListener("change", () => {
      state.rangeMode = el.selectRangeMode.value;
      el.manualRangeBox.hidden = state.rangeMode !== "manual";
      if (state.rangeMode === "manual") {
        el.inputManualMin.value = state.scaleMinC.toFixed(1);
        el.inputManualMax.value = state.scaleMaxC.toFixed(1);
        state.manualMin = Number(el.inputManualMin.value);
        state.manualMax = Number(el.inputManualMax.value);
      }
      renderThermalFrame();
    });

    const onManualRange = () => {
      state.manualMin = Number(el.inputManualMin.value);
      state.manualMax = Number(el.inputManualMax.value);
      renderThermalFrame();
    };
    el.inputManualMin.addEventListener("input", onManualRange);
    el.inputManualMax.addEventListener("input", onManualRange);

    el.selectSpatialFilter.addEventListener("change", () => {
      state.spatialFilter = el.selectSpatialFilter.value;
      if (state.rawPixelsDk) {
        processPixels(state.rawPixelsDk, true, state.hasPersonAlpha ? bufAlphaU8 : null);
        renderThermalFrame();
      }
    });

    el.selectTemporalAlpha.addEventListener("change", () => {
      state.temporalAlpha = Number(el.selectTemporalAlpha.value);
      state.emaBufferC = null;
      if (state.rawPixelsDk) {
        processPixels(state.rawPixelsDk, true, state.hasPersonAlpha ? bufAlphaU8 : null);
        renderThermalFrame();
      }
    });

    el.btnRotLeft.addEventListener("click", () => {
      state.rotation = (state.rotation + 270) % 360;
      syncCanvasDimensions();
      renderThermalFrame();
    });
    el.btnRotRight.addEventListener("click", () => {
      state.rotation = (state.rotation + 90) % 360;
      syncCanvasDimensions();
      renderThermalFrame();
    });
    el.btnRotReset.addEventListener("click", () => {
      state.rotation = 0;
      state.flipH = false;
      el.btnFlipH.classList.remove("active");
      syncCanvasDimensions();
      renderThermalFrame();
    });
    el.btnFlipH.addEventListener("click", () => {
      state.flipH = !state.flipH;
      el.btnFlipH.classList.toggle("active", state.flipH);
      renderThermalFrame();
    });
    el.btnSmoothCanvas.addEventListener("click", () => {
      state.smoothCanvas = !state.smoothCanvas;
      el.btnSmoothCanvas.classList.toggle("active", state.smoothCanvas);
      renderThermalFrame(false);
    });

    el.btnClearOverlays.addEventListener("click", clearMeasurementOverlays);
    el.btnExportPng.addEventListener("click", exportPng);
    el.btnExportCsv.addEventListener("click", exportCsv);

    // Canvas Pointer Interactions (Mouse + Touch unified for 4-corner quad edit & debug ROI/pins)
    const finishPointerInteraction = (evt, cancelled = false) => {
      if (state.activePointerId !== null && evt.pointerId !== undefined && evt.pointerId !== state.activePointerId) {
        return;
      }
      if (state.activePointerId !== null) {
        try {
          if (el.overlayCanvas.hasPointerCapture && el.overlayCanvas.hasPointerCapture(state.activePointerId)) {
            el.overlayCanvas.releasePointerCapture(state.activePointerId);
          }
        } catch (_e) {}
        state.activePointerId = null;
      }
      if (!state.draggingRoi) return;
      state.draggingRoi = false;
      const pt = eventToSensorCoordClamped(evt) || state.dragStart;
      if (pt && state.dragStart) {
        const dist = Math.abs(pt.sx - state.dragStart.sx) + Math.abs(pt.sy - state.dragStart.sy);
        if (state.drawingBedRoi) {
          if (state.bedDragMode === "draw") {
            if (cancelled || dist < 6) {
              state.bedRoiDraft = state.bedDragOrigPoly ? cloneQuad(state.bedDragOrigPoly) : null;
            }
          }
          state.bedDragMode = null;
          state.bedDragIdx = -1;
          state.bedDragOrigPoly = null;
          updateBedDrawBanner();
        } else if (!cancelled) {
          if (dist <= 2) {
            if (state.pins.length >= 5) state.pins.shift();
            state.pins.push({ sx: pt.sx, sy: pt.sy });
          } else {
            state.roi = { x0: state.dragStart.sx, y0: state.dragStart.sy, x1: pt.sx, y1: pt.sy };
          }
        }
        renderOverlays();
      }
      state.dragStart = null;
    };

    el.overlayCanvas.addEventListener("pointermove", (evt) => {
      const pt = eventToSensorCoord(evt);
      state.hoverSensor = pt;
      if (state.drawingBedRoi && !state.draggingRoi && !state.autoBedLiveActive) {
        const hit = state.bedRoiDraft ? findHitBedHandle(evt, state.bedRoiDraft) : -1;
        if (hit !== state.bedHoverHandle) state.bedHoverHandle = hit;
        if (hit >= 0) {
          el.overlayCanvas.style.cursor = "grab";
        } else if (pt && state.bedRoiDraft && pointInQuad(pt.sx + 0.5, pt.sy + 0.5, state.bedRoiDraft)) {
          el.overlayCanvas.style.cursor = "move";
        } else {
          el.overlayCanvas.style.cursor = "crosshair";
        }
      } else if (!state.drawingBedRoi) {
        el.overlayCanvas.style.cursor = "";
      }
      if (state.draggingRoi && state.dragStart) {
        const cpt = eventToSensorCoordClamped(evt);
        if (cpt) {
          if (state.drawingBedRoi && !state.autoBedLiveActive) {
            if (state.bedDragMode === "vertex" && state.bedRoiDraft && state.bedDragIdx >= 0) {
              state.bedRoiDraft[state.bedDragIdx] = [cpt.sx, cpt.sy];
              state.bedRoiDraftWarn = "";
            } else if (state.bedDragMode === "move" && state.bedDragOrigPoly) {
              state.bedRoiDraft = translateQuadClamped(
                state.bedDragOrigPoly,
                cpt.sx - state.dragStart.sx,
                cpt.sy - state.dragStart.sy
              );
              state.bedRoiDraftWarn = "";
            } else if (state.bedDragMode === "draw") {
              const x0 = Math.min(state.dragStart.sx, cpt.sx);
              const y0 = Math.min(state.dragStart.sy, cpt.sy);
              const x1 = Math.max(state.dragStart.sx, cpt.sx);
              const y1 = Math.max(state.dragStart.sy, cpt.sy);
              state.bedRoiDraft = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
            }
            updateBedDrawBanner();
          } else if (!state.drawingBedRoi) {
            state.roi = { x0: state.dragStart.sx, y0: state.dragStart.sy, x1: cpt.sx, y1: cpt.sy };
          }
        }
      }
      renderOverlays();
    });

    el.overlayCanvas.addEventListener("pointerleave", () => {
      state.hoverSensor = null;
      state.bedHoverHandle = -1;
      el.hoverReadout.hidden = true;
      if (!state.draggingRoi) renderOverlays();
    });

    el.overlayCanvas.addEventListener("pointerdown", (evt) => {
      if (evt.pointerType === "mouse" && evt.button !== 0) return;
      if (state.drawingBedRoi && state.autoBedLiveActive) return;

      const pt = eventToSensorCoord(evt);
      if (!pt) return;

      state.draggingRoi = true;
      state.dragStart = pt;
      state.activePointerId = evt.pointerId !== undefined ? evt.pointerId : null;
      if (state.activePointerId !== null) {
        try {
          el.overlayCanvas.setPointerCapture(state.activePointerId);
        } catch (_e) {}
      }

      if (state.drawingBedRoi) {
        const hitIdx = state.bedRoiDraft ? findHitBedHandle(evt, state.bedRoiDraft) : -1;
        if (hitIdx >= 0) {
          state.bedDragMode = "vertex";
          state.bedDragIdx = hitIdx;
          state.bedDragOrigPoly = cloneQuad(state.bedRoiDraft);
          el.overlayCanvas.style.cursor = "grabbing";
        } else if (state.bedRoiDraft && pointInQuad(pt.sx + 0.5, pt.sy + 0.5, state.bedRoiDraft)) {
          state.bedDragMode = "move";
          state.bedDragIdx = -1;
          state.bedDragOrigPoly = cloneQuad(state.bedRoiDraft);
          el.overlayCanvas.style.cursor = "grabbing";
        } else {
          state.bedDragMode = "draw";
          state.bedDragIdx = -1;
          state.bedDragOrigPoly = cloneQuad(state.bedRoiDraft);
          state.bedRoiDraft = [[pt.sx, pt.sy], [pt.sx, pt.sy], [pt.sx, pt.sy], [pt.sx, pt.sy]];
          state.bedRoiDraftSource = "manual";
          state.bedRoiDraftWarn = "";
        }
        renderOverlays();
      }
    });

    el.overlayCanvas.addEventListener("pointerup", (evt) => finishPointerInteraction(evt, false));
    el.overlayCanvas.addEventListener("pointercancel", (evt) => finishPointerInteraction(evt, true));
    window.addEventListener("pointerup", (evt) => finishPointerInteraction(evt, false));

    // Replay & Dataset Controls
    el.btnAuditDataset.addEventListener("click", runDatasetBusinessAudit);

    el.btnRefreshDatasets.addEventListener("click", async () => {
      const res = await fetch("api/datasets");
      const data = await res.json();
      state.lastDatasetsSig = "";
      populateDatasets(data.datasets || []);
    });

    el.btnQuickAnalyze.addEventListener("click", () => runDatasetHealthCheck());

    el.selectDataset.addEventListener("change", () => {
      stopReplayTimer();
      state.auditReport = null;
      el.auditSummaryBox.hidden = true;
      replaceNodeChildren(el.timelineMarkers);
      const ds = state.datasets.find((d) => d.id === el.selectDataset.value);
      if (!ds) return;
      state.replayDatasetId = ds.id;
      state.replayTotal = ds.frame_count;
      state.replayIndex = 0;
      state.replayTimelineId = "";
      state.replayTimes = [];
      state.replayDeviceId = ds.device_id || "";
      state.replayDate = ds.date || "";
      setReplayJumpHint("");
      el.sliderReplay.max = String(Math.max(0, ds.frame_count - 1));
      el.sliderReplay.value = "0";
      setMode('replay');
    });

    el.btnReplayPlay.addEventListener("click", () => {
      if (state.replayPlaying) {
        stopReplayTimer();
        el.sliderReplay.value = String(state.replayIndex);
      } else startReplayTimer();
    });
    el.btnReplayPrev.addEventListener("click", () => {
      stopReplayTimer();
      loadReplayFrame(state.replayIndex - 1, true);
    });
    el.btnReplayNext.addEventListener("click", () => {
      stopReplayTimer();
      loadReplayFrame(state.replayIndex + 1, true);
    });
    el.selectReplayFps.addEventListener("change", () => {
      state.replayFps = Number(el.selectReplayFps.value);
      if (state.replayPlaying) startReplayTimer();
      else updateReplayDisplay();
    });
    el.sliderReplay.addEventListener("input", () => {
      const index = Number(el.sliderReplay.value);
      stopReplayTimer();
      el.replayCounter.textContent = `${index + 1} / ${state.replayTotal}`;
      if (Array.isArray(state.replayTimes) && state.replayTimes[index]) {
        updateReplayWallClockUI(state.replayTimes[index]);
      }
      // Seeking reconstructs the analysis history. Coalesce rapid thumb movements.
      state.seekTimer = setTimeout(() => loadReplayFrame(index, true), 90);
      updateReplayDisplay();
    });

    // Millimeter-wave radar trend window switcher & hover/click time linking
    if (el.chartRadarVitals) {
      const radarPointIdxFromEvent = (evt) => {
        const m = state.radarChartMeta;
        if (!m || !Array.isArray(m.series) || m.series.length < 2) return -1;
        const rect = el.chartRadarVitals.getBoundingClientRect();
        if (!rect.width) return -1;
        const x = evt.clientX - rect.left;
        const frac = Math.max(0, Math.min(1, (x - m.padL) / Math.max(1, m.plotW)));
        return Math.max(0, Math.min(m.series.length - 1, Math.round(frac * (m.series.length - 1))));
      };
      el.chartRadarVitals.addEventListener("mousemove", (evt) => {
        const idx = radarPointIdxFromEvent(evt);
        if (idx !== state.radarHoverIndex) {
          state.radarHoverIndex = idx;
          if (state.radarToday) drawRadarTrendChart(state.radarToday);
        }
      });
      el.chartRadarVitals.addEventListener("mouseleave", () => {
        if (state.radarHoverIndex !== -1) {
          state.radarHoverIndex = -1;
          if (state.radarToday) drawRadarTrendChart(state.radarToday);
        }
      });
      el.chartRadarVitals.addEventListener("click", (evt) => {
        const idx = radarPointIdxFromEvent(evt);
        const m = state.radarChartMeta;
        if (idx < 0 || !m || !m.series || !m.series[idx]) return;
        const pt = m.series[idx];
        const ptTime = String(pt.t || "").trim();
        if (!ptTime) return;
        const targetDev = m.deviceId || state.radarTodayDevice || state.activeDeviceId || "";
        jumpToWallClockTime(ptTime, { deviceId: targetDev, dateStr: getBeijingTodayYyyymmdd() });
      });
    }

    // Millimeter-wave radar trend window switcher
    document.querySelectorAll(".radar-win-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const win = Number(btn.dataset.win);
        if (!Number.isFinite(win)) return;
        state.radarWindowMin = win;
        document.querySelectorAll(".radar-win-btn").forEach((other) => {
          const on = other === btn;
          other.classList.toggle("active", on);
          other.setAttribute("aria-pressed", String(on));
        });
        fetchRadarToday(true);
      });
    });

    if (el.btnStartInstallCheck) {
      el.btnStartInstallCheck.addEventListener("click", toggleInstallSelfCheck);
    }
  }

  // ---------------------------------------------------------------------------
  // 15. Bootstrap
  // ---------------------------------------------------------------------------
  async function init() {
    window.__MI1602_BOOTED__ = true;
    buildColormapLists();
    bindEvents();
    state.tracksExpanded = true;
    syncTracksCollapse();
    applyViewportMode(true);
    setInspectorTab(state.activeInspectorTab);
    setOutputMode(state.outputMode);
    if (el.chartRadarVitals && typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(() => {
        if (state.radarToday) drawRadarTrendChart(state.radarToday);
      });
      ro.observe(el.chartRadarVitals);
    }
    if (typeof ResizeObserver !== "undefined") {
      const layoutRo = new ResizeObserver(() => {
        syncWorkspaceLayout();
      });
      if (el.workspace) layoutRo.observe(el.workspace);
      if (el.stageHead) layoutRo.observe(el.stageHead);
    }
    window.addEventListener("resize", () => {
      applyViewportMode(false);
      if (state.radarToday) drawRadarTrendChart(state.radarToday);
    });
    syncWorkspaceLayout(true);
    renderColorbar();
    syncScopeAnalyticsConfig();
    await refreshStatus();
    fetchRadarToday(true);
    window.addEventListener('hashchange', () => {
      if (location.hash === '#replay') setMode('replay');
      else if (!location.hash) setMode('live');
    });
    if (location.hash === '#replay') setMode('replay');
    else if (!state.activeDeviceId) el.stageTitle.textContent = '设备待确认';
    await hydrateTelemetry();

    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "visible") {
        clearTimeout(state.wsHiddenTimer);
        state.wsHiddenTimer = null;
        state.wsPausedByHidden = false;
        fitCanvasFallback();
        if (state.mode === "live") {
          resetLivePacer();
          state.needsSnap = true;
          requestLatestLiveFrame();
        }
      } else {
        stopHttpLiveFallback();
        clearTimeout(state.wsHiddenTimer);
        state.wsHiddenTimer = setTimeout(() => {
          if (document.visibilityState !== "visible" && state.ws) {
            state.wsPausedByHidden = true;
            try {
              state.ws.onclose = null;
              state.ws.close();
            } catch (_e) {}
            state.ws = null;
          }
        }, 15000);
      }
    });

    startSmoothRenderLoop();
    connectViewerWs();
    setInterval(refreshStatus, 2000);
  }

  init();
})();
