"""Launch the local MI1602 / ASH012xx Thermal Development Dashboard."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_kit.server import run_server
from thermal_kit.stream_client import DEFAULT_WS_BASE


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MI1602 / ASH012xx local thermal debug dashboard")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--viewer-port", type=int, help="Enable the separate anonymous image viewer")
    parser.add_argument("--viewer-host", default="127.0.0.1", help="Image viewer bind address only")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data", help="Private dashboard data directory")
    parser.add_argument("--device", default="ASH01202", help="Initial device ID (default: ASH01202)")
    parser.add_argument(
        "--source",
        choices=("aliyun_oss", "huawei_ws"),
        default="aliyun_oss",
        help="Live stream source (default: aliyun_oss)",
    )
    parser.add_argument("--ws-base", default=DEFAULT_WS_BASE, help="Upstream WebSocket base URL (for huawei_ws)")
    parser.add_argument("--no-autoconnect", action="store_true", help="Do not connect to live stream on boot")
    args = parser.parse_args()

    run_server(
        host=args.host,
        port=args.port,
        data_root=args.data_root,
        viewer_port=args.viewer_port,
        viewer_host=args.viewer_host,
        device_id=args.device,
        source=args.source,
        ws_base=args.ws_base,
        auto_connect=not args.no_autoconnect,
    )


if __name__ == "__main__":
    main()
