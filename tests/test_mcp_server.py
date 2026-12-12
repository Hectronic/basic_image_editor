import base64
import io
import json
import os
import subprocess
import sys
import threading
import urllib.request

import numpy as np
from PIL import Image
from PyQt6.QtWidgets import QApplication

from src.mcp_server import (
    HeadlessPhotoController,
    LocalMCPHttpServer,
    MCPServerCore,
    serve_stdio,
)
from src.ui.gui_mcp import MCPServerDialog
from src.ui.main_window import ImageEditorApp


def _make_sample_image(path, w=320, h=220):
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, : w // 2] = [40, 110, 190]
    arr[:, w // 2 :] = [210, 140, 60]
    arr[40:100, 60:180] = [235, 220, 90]
    Image.fromarray(arr).save(path)


def _http_mcp_call(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_mcp_stdio_full_parameter_workflow_and_export(tmp_path):
    photo_path = tmp_path / "studio_sample.png"
    out_path = tmp_path / "out_16bit.png"
    _make_sample_image(photo_path)

    controller = HeadlessPhotoController()
    requests_list = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "open_photo", "arguments": {"filepath": str(photo_path)}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "list_presets", "arguments": {"query": "kodachrome"}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "apply_preset", "arguments": {"preset_id": "kodachrome_64", "intensity": 0.8}}},
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "set_parameters",
                "arguments": {
                    "ev": 0.35,
                    "shadows": 0.25,
                    "highlights": 0.4,
                    "wb_temp": -0.15,
                    "wb_tint": 0.1,
                    "denoise": 0.2,
                    "sharpen": 0.35,
                    "clarity": 0.3,
                    "dehaze": 0.15,
                    "vibrance": 0.22,
                    "straighten_angle": 1.25,
                    "brightness": 1.05,
                    "contrast": 1.12,
                    "saturation": 1.08,
                },
            },
        },
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "get_photo_state", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "get_photo_preview", "arguments": {"max_side": 256}}},
        {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "apply_geometry", "arguments": {"crop_aspect": "1:1", "rotate_90": 90}}},
        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "manage_versions", "arguments": {"action": "save", "name": "MCP Cuadrada"}}},
        {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "history_action", "arguments": {"action": "undo"}}},
        {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "history_action", "arguments": {"action": "redo"}}},
        {"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "save_custom_preset", "arguments": {"name": "Mi Look MCP"}}},
        {"jsonrpc": "2.0", "id": 14, "method": "tools/call", "params": {"name": "export_photo", "arguments": {"output_path": str(out_path), "format_key": "png16"}}},
        {"jsonrpc": "2.0", "id": 15, "method": "resources/read", "params": {"uri": "bie://photo/state"}},
        {"jsonrpc": "2.0", "id": 16, "method": "prompts/get", "params": {"name": "develop_photo", "arguments": {"style_goal": "editorial"}}},
    ]

    stdin = io.StringIO("\n".join(json.dumps(r) for r in requests_list) + "\n")
    stdout = io.StringIO()
    rc = serve_stdio(controller, stdin=stdin, stdout=stdout)
    assert rc == 0

    responses = {
        obj["id"]: obj for obj in (json.loads(line) for line in stdout.getvalue().splitlines() if line.strip())
    }
    # Notification id=None produces no response
    assert len(responses) == 16
    assert responses[1]["result"]["serverInfo"]["name"] == "basic-image-editor-mcp"

    tool_names = {t["name"] for t in responses[2]["result"]["tools"]}
    assert {
        "get_photo_state",
        "get_photo_preview",
        "open_photo",
        "list_presets",
        "apply_preset",
        "set_parameters",
        "auto_develop",
        "apply_geometry",
        "history_action",
        "manage_versions",
        "save_custom_preset",
        "export_photo",
        "list_export_formats",
        "list_folder_photos",
    }.issubset(tool_names)

    state_payload = json.loads(responses[7]["result"]["content"][0]["text"])
    assert state_payload["has_image"] is True
    assert state_payload["active_preset"] == "kodachrome_64"
    params = state_payload["parameters"]
    assert abs(params["ev"] - 0.35) < 1e-3
    assert abs(params["shadows"] - 0.25) < 1e-3
    assert abs(params["highlights"] - 0.4) < 1e-3
    assert abs(params["wb_temp"] + 0.15) < 1e-3
    assert abs(params["wb_tint"] - 0.1) < 1e-3
    assert abs(params["denoise"] - 0.2) < 1e-3
    assert abs(params["sharpen"] - 0.35) < 1e-3
    assert abs(params["clarity"] - 0.3) < 1e-3
    assert abs(params["dehaze"] - 0.15) < 1e-3
    assert abs(params["vibrance"] - 0.22) < 1e-3
    assert abs(params["straighten_angle"] - 1.25) < 1e-3
    assert abs(params["brightness"] - 1.05) < 1e-3
    assert abs(params["contrast"] - 1.12) < 1e-3
    assert abs(params["saturation"] - 1.08) < 1e-3

    # Visual JPEG preview block
    preview_content = responses[8]["result"]["content"]
    assert preview_content[0]["type"] == "image"
    assert preview_content[0]["mimeType"] == "image/jpeg"
    decoded = base64.b64decode(preview_content[0]["data"])
    assert decoded[:2] == b"\xff\xd8"

    # Version saved & export succeeded
    ver_payload = json.loads(responses[10]["result"]["content"][0]["text"])
    assert ver_payload["saved"]["name"] == "MCP Cuadrada"
    export_payload = json.loads(responses[14]["result"]["content"][0]["text"])
    assert export_payload["exported"] is True
    assert out_path.exists() and out_path.stat().st_size > 100

    # Resource & prompt
    res_json = json.loads(responses[15]["result"]["contents"][0]["text"])
    assert res_json["has_image"] is True
    assert len(responses[16]["result"]["messages"]) == 1


def test_main_py_mcp_headless_stdio_subprocess_no_qt(tmp_path):
    photo_path = tmp_path / "cli_mcp.png"
    _make_sample_image(photo_path, w=160, h=120)

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_photo_state", "arguments": {}}},
    ]
    proc = subprocess.run(
        [sys.executable, "main.py", "mcp", "--photo", str(photo_path)],
        input="\n".join(json.dumps(m) for m in msgs) + "\n",
        text=True,
        capture_output=True,
        cwd=repo_root,
        timeout=30,
    )
    assert proc.returncode == 0
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 2
    state = json.loads(lines[1]["result"]["content"][0]["text"])
    assert state["has_image"] is True
    assert state["display_size"] == [160, 120]


def test_gui_mcp_http_bridge_controls_live_window_and_sliders(qtbot, tmp_path):
    photo_path = tmp_path / "gui_mcp_photo.png"
    out_path = tmp_path / "gui_mcp_export.jpg"
    _make_sample_image(photo_path, w=300, h=200)

    win = ImageEditorApp()
    qtbot.addWidget(win)
    assert "mcp_toggle" in win.actions
    assert "mcp_config" in win.actions
    assert not win.is_mcp_running()

    endpoint = win.enable_mcp_server(port=0)
    assert win.is_mcp_running()
    assert win.actions["mcp_toggle"].isChecked()

    # Run HTTP client in a worker thread while Qt event loop pumps on main thread
    results: dict = {}
    errors: list[Exception] = []
    done = threading.Event()

    def _client_worker():
        try:
            health_url = endpoint.replace("/mcp", "/health")
            with urllib.request.urlopen(health_url, timeout=10) as resp:
                results["health"] = json.loads(resp.read().decode("utf-8"))

            results["open"] = _http_mcp_call(
                endpoint,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "open_photo", "arguments": {"filepath": str(photo_path)}},
                },
            )
            results["preset"] = _http_mcp_call(
                endpoint,
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "apply_preset", "arguments": {"preset_id": "editorial_viva_hd", "intensity": 0.9}},
                },
            )
            results["params"] = _http_mcp_call(
                endpoint,
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "set_parameters", "arguments": {"ev": 0.45, "clarity": 0.4}},
                },
            )
            results["export"] = _http_mcp_call(
                endpoint,
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "export_photo", "arguments": {"output_path": str(out_path), "format_key": "jpeg"}},
                },
            )
        except Exception as exc:
            errors.append(exc)
        finally:
            done.set()

    t = threading.Thread(target=_client_worker, daemon=True)
    t.start()
    qtbot.waitUntil(done.is_set, timeout=15000)
    QApplication.processEvents()

    assert not errors, f"MCP HTTP client errors: {errors}"
    assert results["health"]["mode"] == "gui"

    state_after = json.loads(results["params"]["result"]["content"][0]["text"])["state"]
    assert state_after["active_preset"] == "editorial_viva_hd"
    assert abs(state_after["parameters"]["ev"] - 0.45) < 1e-3
    assert abs(state_after["parameters"]["clarity"] - 0.4) < 1e-3
    assert out_path.exists() and out_path.stat().st_size > 100

    # Dialog renders active status & ready-to-copy JSON
    dlg = MCPServerDialog(win)
    qtbot.addWidget(dlg)
    assert "Activo" in dlg.status_lbl.text()
    assert endpoint in dlg.config_preview.toPlainText()

    win.disable_mcp_server()
    assert not win.is_mcp_running()
    assert not win.actions["mcp_toggle"].isChecked()
