"""MI1602 Thermal Business Analytics Package:
- Human detection & multi-person tracking
- Bed occupancy (在离床) & multi-cue fall detection (跌倒识别)
- Long-Term Care Insurance (长护险) '三假' anti-fraud supervision (反假失能 · 反假评估 · 反假服务)
"""

from .bed_calibrator import (
    AutoBedAccumulator,
    BedCalibrationResult,
    LiveBedCalibrationSession,
    auto_detect_bed_from_dataset,
    auto_detect_bed_from_frames,
)
from .behavior import (
    AnalyticsEvent,
    BedOccupancyEngine,
    FallDetector,
    LtcTriFraudEngine,
    assign_roles,
    classify_posture,
    update_track_posture,
)
from .compliance import (
    COMPLIANCE_PROFILES,
    ComplianceProfile,
    ENGINE_VERSION,
    evaluate_dataset_compliance,
    evaluate_deterministic_compliance,
    get_profile,
    list_profiles_public,
    render_compliance_report_html,
)
from .config import (
    VALID_BED_ROI_SOURCES,
    VALID_DEVICE_PROFILES,
    VALID_PERCEPTION_BACKENDS,
    AnalyticsConfig,
    AnalyticsConfigStore,
    BedROI,
)
from .detector import Detection, ThermalHumanDetector, connected_components_rle, evaluate_human_contour
from .evaluation import (
    POSTURE_CLASSES,
    diagnose_bin_directory,
    diagnose_thermal_frames,
    estimate_temporal_noise,
    evaluate_against_annotations,
    render_diagnostic_markdown,
    run_algorithm_stress_suite,
)
from .fusion import DualModalFusionEngine
from .install_check import InstallationSelfCheckManager, RECOMMENDED_MOUNT_SPEC
from .ml_action import ACTION_EVENT_NAMES, ACTION_POSTURE_CLASSES, MlActionClassifier, build_track_sequence
from .ml_detector import MlThermalDetector
from .ml_features import FeaturePacket, ThermalFeatureExtractor
from .ml_runtime import get_ml_runtime_status, is_ml_available, load_ort_session
from .person_matte import (
    COLORMAP_LUTS,
    PersonMatteExtractor,
    PersonMatteResult,
    encode_person_only_image,
    fill_binary_holes,
    render_person_only_array,
)
from .pipeline import ThermalAnalyticsPipeline, analyze_dataset_business
from .simulator import SCENARIO_META, generate_scenario_frames, materialize_scenario_dataset
from .tracker import MultiPersonTracker, Track, linear_sum_assignment_pure

__all__ = [
    "ACTION_EVENT_NAMES",
    "ACTION_POSTURE_CLASSES",
    "AnalyticsConfig",
    "AnalyticsConfigStore",
    "AnalyticsEvent",
    "AutoBedAccumulator",
    "BedCalibrationResult",
    "BedOccupancyEngine",
    "BedROI",
    "COLORMAP_LUTS",
    "COMPLIANCE_PROFILES",
    "ComplianceProfile",
    "Detection",
    "DualModalFusionEngine",
    "ENGINE_VERSION",
    "FallDetector",
    "FeaturePacket",
    "InstallationSelfCheckManager",
    "LiveBedCalibrationSession",
    "LtcTriFraudEngine",
    "MlActionClassifier",
    "MlThermalDetector",
    "MultiPersonTracker",
    "POSTURE_CLASSES",
    "PersonMatteExtractor",
    "PersonMatteResult",
    "RECOMMENDED_MOUNT_SPEC",
    "SCENARIO_META",
    "ThermalAnalyticsPipeline",
    "ThermalFeatureExtractor",
    "ThermalHumanDetector",
    "Track",
    "VALID_BED_ROI_SOURCES",
    "VALID_DEVICE_PROFILES",
    "VALID_PERCEPTION_BACKENDS",
    "analyze_dataset_business",
    "assign_roles",
    "auto_detect_bed_from_dataset",
    "auto_detect_bed_from_frames",
    "build_track_sequence",
    "classify_posture",
    "connected_components_rle",
    "diagnose_bin_directory",
    "diagnose_thermal_frames",
    "encode_person_only_image",
    "estimate_temporal_noise",
    "evaluate_against_annotations",
    "evaluate_dataset_compliance",
    "evaluate_deterministic_compliance",
    "evaluate_human_contour",
    "fill_binary_holes",
    "generate_scenario_frames",
    "get_ml_runtime_status",
    "get_profile",
    "is_ml_available",
    "linear_sum_assignment_pure",
    "list_profiles_public",
    "load_ort_session",
    "materialize_scenario_dataset",
    "render_compliance_report_html",
    "render_diagnostic_markdown",
    "render_person_only_array",
    "run_algorithm_stress_suite",
    "update_track_posture",
]
