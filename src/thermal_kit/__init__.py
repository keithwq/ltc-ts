"""MI1602 / ASH012xx thermal imaging development & LTC business analytics toolkit."""

from .analytics import (
    AnalyticsConfig,
    AnalyticsConfigStore,
    BedROI,
    ThermalAnalyticsPipeline,
    analyze_dataset_business,
)
from .protocol import (
    HEADER_BYTES,
    HEADER_WORDS,
    HEIGHT,
    KELVIN_OFFSET,
    PIXEL_BYTES,
    PIXEL_COUNT,
    SPI_FRAME_BYTES,
    WIDTH,
    FrameHeader,
    ThermalFrame,
    analyze_frame_sequence,
    compute_pixel_crc16,
    parse_spi_frame,
)

__all__ = [
    "WIDTH",
    "HEIGHT",
    "PIXEL_COUNT",
    "HEADER_WORDS",
    "HEADER_BYTES",
    "PIXEL_BYTES",
    "SPI_FRAME_BYTES",
    "KELVIN_OFFSET",
    "FrameHeader",
    "ThermalFrame",
    "compute_pixel_crc16",
    "parse_spi_frame",
    "analyze_frame_sequence",
    "AnalyticsConfig",
    "AnalyticsConfigStore",
    "BedROI",
    "ThermalAnalyticsPipeline",
    "analyze_dataset_business",
]
