"""Checks for the anonymous image listener, using a generated frame only."""
import asyncio
from html.parser import HTMLParser
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from thermal_kit.protocol import parse_spi_frame
from thermal_kit.server import ThermalDashboardApp
from test_protocol import make_synthetic_frame


class TestImageListener(unittest.IsolatedAsyncioTestCase):
    async def test_anonymous_viewer(self):
        with tempfile.TemporaryDirectory() as root:
            app = ThermalDashboardApp(data_root=Path(root), auto_connect=False)
            async with (TestClient(TestServer(app.create_web_app())) as private,
                        TestClient(TestServer(app.create_viewer_app())) as public):
                self.assertEqual((await private.get('/api/status')).status, 200)
                for url in ['/', '/watch.js']:
                    response = await public.get(url, allow_redirects=False)
                    self.assertEqual(response.status, 200)
                    self.assertFalse(response.cookies)
                paths = {resource.canonical for resource in public.server.app.router.resources()}
                self.assertEqual(paths, {'/', '/watch.js', '/ws/live'})
                for url in ['/api/status', '/api/datasets', '/api/oss/list', '/ws/viewer', '/static/app.js']:
                    self.assertEqual((await public.get(url)).status, 404)
                for url in ['/api/stream/connect', '/api/recorder/start', '/api/analytics/config']:
                    self.assertEqual((await public.post(url)).status, 404)
                ws = await public.ws_connect('/ws/live')
                frame = parse_spi_frame(make_synthetic_frame(), source_name='private.bin')
                status = dict(stream_state='live', cached_burst_only=False, oss_age_s=1)
                app._publish_image(frame, dict(status, oss_age_s=600))
                app._publish_image(frame, dict(status, cached_burst_only=True))
                app.stream.device_id = 'ASH01203'
                app._publish_image(frame, status)
                with self.assertRaises(asyncio.TimeoutError):
                    await asyncio.wait_for(ws.receive(), 0.1)
                app.stream.device_id = 'ASH01202'
                app._publish_image(frame, status)
                packet = await asyncio.wait_for(ws.receive_bytes(), 1)
                self.assertEqual(len(packet), 4 + 160 * 120)
                self.assertNotIn(b'private.bin', packet)
                self.assertGreater(packet[4 + 10*160 + 20], packet[4])
                await ws.close()


class _StageActionsParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.stage_action_buttons: list[str] = []
        self._in_stage_actions = False
        self._stage_div_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if "id" in attr_map and attr_map["id"]:
            self.ids.add(attr_map["id"])
        cls = attr_map.get("class") or ""
        if tag == "div" and "stage-actions" in cls.split():
            self._in_stage_actions = True
            self._stage_div_depth = 1
        elif self._in_stage_actions and tag == "div":
            self._stage_div_depth += 1
        if self._in_stage_actions and tag == "button":
            self.stage_action_buttons.append(attr_map.get("id", ""))

    def handle_endtag(self, tag: str) -> None:
        if self._in_stage_actions and tag == "div":
            self._stage_div_depth -= 1
            if self._stage_div_depth <= 0:
                self._in_stage_actions = False


class TestDebugDashboardDomAndBedEditor(unittest.TestCase):
    def test_dom_contracts_and_anti_overload_topbar(self) -> None:
        web_dir = Path(__file__).resolve().parents[1] / "src" / "thermal_kit" / "web"
        html = (web_dir / "index.html").read_text(encoding="utf-8")
        app_js = (web_dir / "app.js").read_text(encoding="utf-8")

        parser = _StageActionsParser()
        parser.feed(html)

        required_ids = {
            "btnDrawBedRoi",
            "btnBannerAutoBed",
            "btnBannerCalibrate",
            "bedDrawBanner",
            "bedDrawInfo",
            "bedDrawWarn",
            "btnBedAutoDetect",
            "btnClearBedInBanner",
            "btnCancelBedDraw",
            "btnSaveBedRoi",
            "installCheckAutoBedActions",
            "btnApplyInstallBed",
            "btnEditInstallBed",
            "selectOutputMode",
        }
        self.assertEqual(required_ids - parser.ids, set())

        # Anti-overload rule: topbar .stage-actions keeps only the 5 core debug controls
        self.assertEqual(len(parser.stage_action_buttons), 5, parser.stage_action_buttons)
        self.assertIn("btnDrawBedRoi", parser.stage_action_buttons)

        for token in ("pointerdown", "setPointerCapture", "api/analytics/bed/auto_replay", "api/analytics/bed/auto_live/start"):
            self.assertIn(token, app_js)

        node_exe = shutil.which("node")
        if node_exe:
            chk = subprocess.run([node_exe, "--check", str(web_dir / "app.js")], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, chk.stderr)

    def test_rotated_and_flipped_quad_editor_math_round_trip(self) -> None:
        node_exe = shutil.which("node")
        if not node_exe:
            self.skipTest("node is not installed")
        web_dir = Path(__file__).resolve().parents[1] / "src" / "thermal_kit" / "web"
        app_js = (web_dir / "app.js").read_text(encoding="utf-8")

        # Extract the real pure helper functions from app.js and execute them in Node
        m_helpers = re.search(
            r"(  function clampSensorXY\(.*?)  function drawSensorPolygon\(",
            app_js,
            re.S,
        )
        self.assertIsNotNone(m_helpers)
        assert m_helpers is not None
        m_xform = re.search(
            r"(  function displayToSensor\(.*?)  function ensurePixelMap\(",
            app_js,
            re.S,
        )
        self.assertIsNotNone(m_xform)
        assert m_xform is not None

        script = f"""
        const SENSOR_W = 160, SENSOR_H = 120, PIXEL_COUNT = SENSOR_W * SENSOR_H;
        const state = {{ rotation: 0, flipH: false }};
        function getDisplayDims() {{
          return (state.rotation === 90 || state.rotation === 270) ? {{ w: SENSOR_H, h: SENSOR_W }} : {{ w: SENSOR_W, h: SENSOR_H }};
        }}
        {m_xform.group(1)}
        {m_helpers.group(1)}
        for (const [r, f] of [[0, false], [90, false], [90, true], [180, true], [270, true]]) {{
          state.rotation = r; state.flipH = f;
          const d = sensorToDisplay(35, 82);
          const s = displayToSensor(d.dx, d.dy);
          if (s.sx !== 35 || s.sy !== 82) throw new Error(`Mismatch for ${{r}}/${{f}}: ${{JSON.stringify(s)}}`);
        }}
        const rectArea = quadAreaPx([[10, 10], [20, 10], [20, 20], [10, 20]]);
        if (rectArea !== 100) throw new Error(`Expected 100, got ${{rectArea}}`);
        if (quadAreaPx([[10, 10], [50, 50], [90, 90]]) !== 0) throw new Error("Collinear area must be 0");
        const moved = translateQuadClamped([[10, 20], [50, 20], [50, 60], [10, 60]], -20, 100);
        if (moved[0][0] !== 0 || moved[2][1] !== 119 || (moved[2][1] - moved[0][1]) !== 40) {{
          throw new Error(`Clamped move distorted quad: ${{JSON.stringify(moved)}}`);
        }}
        if (!bedRoiEquals({{x0:1,y0:2,x1:3,y1:4,polygon:[[1,2],[3,2],[3,4]]}}, {{x0:1,y0:2,x1:3,y1:4,polygon:[[1,2],[3,2],[3,4]]}})) {{
          throw new Error("bedRoiEquals failed on matching polygons");
        }}
        """
        res = subprocess.run([node_exe, "-e", script], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_supervision_view_removed_and_all_dom_ids_valid(self) -> None:
        web_dir = Path(__file__).resolve().parents[1] / "src" / "thermal_kit" / "web"
        html = (web_dir / "index.html").read_text(encoding="utf-8")
        app_js = (web_dir / "app.js").read_text(encoding="utf-8")
        styles_css = (web_dir / "styles.css").read_text(encoding="utf-8")

        removed_ids = (
            "btnViewDebug",
            "btnViewSupervision",
            "btnQuickPalette",
            "quickPalettePopover",
            "quickPaletteGrid",
            "supFooterMeta",
            "fraudDisabilityBlock",
            "fraudAssessmentBlock",
            "fraudServiceBlock",
            "btnToggleAssessOrder",
            "btnToggleServiceOrder",
            "btnOpenComplianceReport",
            "selectDisabilityLevel",
            "selectAuditMode",
            "railFdPill",
            "railFaPill",
            "railFsPill",
            "btnOutRaw",
            "btnOutPersonOnly",
            "btnOutFocus",
            "linkPersonOnlyPage",
            "btnGenScenarios",
            "btnSmoothMotion",
            "btnJumpInstallCheck",
            "btnReplayScreenshot",
            "btnClearOverlaysImg",
            "btnExportPngImg",
            "btnExportCsvImg",
            "btnRecordPanel",
            "inputRecLabel",
            "btnAnalyzeDataset",
            "btnReplayMore",
            "replayMorePopover",
            "localAlgo",
        )
        forbidden_ltc_copy = (
            "假失能",
            "假评估",
            "假服务",
            "发起评估",
            "发起护理",
            "医保稽核",
            "商保/评估",
            "服务商履约",
            "申报失能等级",
            "业务规则校验",
            "三假",
        )
        for token in (*removed_ids, "监管平台", "长护险热感监管", "sup-only", "data-view=", *forbidden_ltc_copy):
            self.assertNotIn(token, html, f"Unexpected removed token in index.html: {token}")

        for label, src in (("app.js", app_js), ("styles.css", styles_css)):
            self.assertNotIn("supervision", src.lower(), f"Unexpected 'supervision' in {label}")
            self.assertNotIn("VIEW_STORAGE_KEY", src, f"Unexpected VIEW_STORAGE_KEY in {label}")
        for token in (*removed_ids, *forbidden_ltc_copy):
            self.assertNotIn(token, app_js, f"Unexpected removed token in app.js: {token}")

        html_ids = set(re.findall(r'id="([^"]+)"', html))
        js_id_refs = set(re.findall(r'\$\("([^"]+)"\)', app_js))
        missing = sorted(js_id_refs - html_ids)
        self.assertEqual(missing, [], f"app.js references missing HTML IDs: {missing}")
