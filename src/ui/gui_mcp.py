"""
Basic Image Editor — GUI MCP Bridge & Control Dialog.
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

Bridges the local HTTP/SSE MCP server onto the live PyQt6 `ImageEditorApp` main thread
using queued signal/slot marshalling so external AI clients can inspect and manipulate
the active photo, sliders, presets, geometry, versions, and 24MP+ exports in real time.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from typing import Any, Callable

from PyQt6.QtCore import QObject, Qt, QThread, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from src.mcp_server import (
    DEFAULT_MCP_HOST,
    DEFAULT_MCP_PORT,
    apply_model_geometry,
    apply_model_parameters,
    encode_preview_jpeg,
    extract_model_state,
)
from src.processing.export_formats import get_export_format
from src.processing.folder_catalog import scan_photo_folder
from src.processing.preset_engine import register_custom_preset, resolve_preset_id, save_custom_presets


class GuiMCPController(QObject):
    """Thread-safe MCP controller marshalling all actions onto the Qt GUI main thread."""

    mode = "gui"
    _run_requested = pyqtSignal(object)

    def __init__(self, main_window: Any):
        super().__init__(main_window)
        self.window = main_window
        self._run_requested.connect(self._on_run_requested, Qt.ConnectionType.QueuedConnection)

    @pyqtSlot(object)
    def _on_run_requested(self, packet: dict[str, Any]) -> None:
        fn: Callable[[], Any] = packet["fn"]
        done: threading.Event = packet["done"]
        try:
            packet["result"] = fn()
        except Exception as exc:
            packet["error"] = exc
        finally:
            done.set()

    def _call_on_gui(self, fn: Callable[[], Any], timeout: float = 120.0) -> Any:
        if QThread.currentThread() == self.thread():
            return fn()
        done = threading.Event()
        packet: dict[str, Any] = {"fn": fn, "done": done, "result": None, "error": None}
        self._run_requested.emit(packet)
        if not done.wait(timeout=timeout):
            raise TimeoutError("Tiempo de espera agotado al ejecutar comando MCP en la GUI.")
        if packet["error"] is not None:
            raise packet["error"]
        return packet["result"]

    def _active_tab(self):
        from src.ui.editor_tab import EditorTab

        tab = self.window.tabs.currentWidget()
        if not isinstance(tab, EditorTab) or tab.model.original_image is None:
            raise ValueError("No hay ninguna foto abierta en la pestaña activa.")
        return tab

    def _sync_gui(self, tab, refresh_presets: bool = False, refresh_versions: bool = False) -> None:
        tab.update_canvas()
        self.window.update_adjustments_ui(tab)
        if refresh_presets and hasattr(self.window, "preset_dock"):
            self.window.preset_dock.sync_from_model(
                tab.model.active_preset, tab.model.preset_intensity
            )
        self.window.update_history_ui(tab)
        self.window.refresh_reveal_panels(tab)
        if refresh_versions:
            self.window.update_versions_ui(tab)

    def _resolve_active_folder(self) -> str | None:
        fd = getattr(self.window, "folder_dock", None)
        if fd is not None and getattr(fd, "current_folder", None):
            return str(fd.current_folder)
        legacy = getattr(self.window, "_current_folder_path", None)
        if legacy:
            return str(legacy)
        from src.ui.editor_tab import EditorTab

        tab = self.window.tabs.currentWidget()
        if isinstance(tab, EditorTab) and getattr(tab.model, "filepath", None):
            return os.path.dirname(os.path.abspath(tab.model.filepath))
        return None

    def get_photo_state(self) -> dict[str, Any]:
        def _do():
            from src.ui.editor_tab import EditorTab

            active_folder = self._resolve_active_folder()
            tab = self.window.tabs.currentWidget()
            if not isinstance(tab, EditorTab) or tab.model.original_image is None:
                return {
                    "has_image": False,
                    "mode": self.mode,
                    "tabs_count": self.window.tabs.count(),
                    "active_folder": active_folder,
                }
            return extract_model_state(
                tab.model,
                self.window.version_store,
                extra={
                    "mode": self.mode,
                    "tabs_count": self.window.tabs.count(),
                    "active_tab_index": self.window.tabs.currentIndex(),
                    "active_folder": active_folder,
                },
            )

        return self._call_on_gui(_do)

    def get_photo_preview(self, max_side: int = 768, quality: int = 85) -> dict[str, Any]:
        def _do():
            tab = self._active_tab()
            b64, w, h = encode_preview_jpeg(tab.model, max_side=max_side, quality=quality)
            return {
                "data": b64,
                "mimeType": "image/jpeg",
                "width": w,
                "height": h,
                "filepath": getattr(tab.model, "filepath", None),
                "active_preset": getattr(tab.model, "active_preset", "none"),
            }

        return self._call_on_gui(_do)

    def open_photo(self, filepath: str) -> dict[str, Any]:
        abs_path = os.path.abspath(str(filepath))
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f"Archivo no encontrado: {abs_path}")

        def _do():
            tab = self.window.create_editor_tab(abs_path)
            if tab is None:
                raise RuntimeError(f"No se pudo abrir la imagen: {abs_path}")
            return extract_model_state(
                tab.model,
                self.window.version_store,
                extra={"mode": self.mode, "tabs_count": self.window.tabs.count()},
            )

        return self._call_on_gui(_do)

    def apply_preset(
        self, preset_id: str, intensity: float = 1.0, sync_sliders: bool = True
    ) -> dict[str, Any]:
        def _do():
            tab = self._active_tab()
            canonical = resolve_preset_id(preset_id)
            tab.model.set_preset(
                canonical,
                intensity=max(0.0, min(1.0, float(intensity))),
                push_history=True,
                sync_sliders=bool(sync_sliders),
            )
            self._sync_gui(tab, refresh_presets=True)
            return extract_model_state(tab.model, self.window.version_store, extra={"mode": self.mode})

        return self._call_on_gui(_do)

    def set_parameters(self, params: dict[str, Any], push_history: bool = True) -> dict[str, Any]:
        def _do():
            tab = self._active_tab()
            applied = apply_model_parameters(tab.model, params, push_history=push_history)
            self._sync_gui(tab, refresh_presets=False)
            return {
                "applied": applied,
                "state": extract_model_state(tab.model, self.window.version_store, extra={"mode": self.mode}),
            }

        return self._call_on_gui(_do)

    def auto_develop(self, apply_recommended_preset: bool = True) -> dict[str, Any]:
        def _do():
            tab = self._active_tab()
            res = tab.model.auto_develop(apply_recommended_preset=bool(apply_recommended_preset))
            self._sync_gui(tab, refresh_presets=True)
            return {
                "auto_develop": res or {},
                "state": extract_model_state(tab.model, self.window.version_store, extra={"mode": self.mode}),
            }

        return self._call_on_gui(_do)

    def apply_geometry(self, geometry: dict[str, Any]) -> dict[str, Any]:
        def _do():
            tab = self._active_tab()
            ops_done = apply_model_geometry(tab.model, geometry)
            self._sync_gui(tab, refresh_presets=False)
            return {
                "operations": ops_done,
                "state": extract_model_state(tab.model, self.window.version_store, extra={"mode": self.mode}),
            }

        return self._call_on_gui(_do)

    def history_action(self, action: str) -> dict[str, Any]:
        def _do():
            tab = self._active_tab()
            act = str(action).strip().lower()
            if act == "undo":
                changed = bool(tab.model.undo())
            elif act == "redo":
                changed = bool(tab.model.redo())
            elif act == "reset":
                tab.model.reset_adjustments()
                changed = True
            else:
                raise ValueError(f"Acción de historial no válida: {action}")
            self._sync_gui(tab, refresh_presets=True)
            return {
                "action": act,
                "changed": changed,
                "state": extract_model_state(tab.model, self.window.version_store, extra={"mode": self.mode}),
            }

        return self._call_on_gui(_do)

    def manage_versions(
        self,
        action: str,
        name: str | None = None,
        version_id: str | None = None,
        index: int | None = None,
    ) -> dict[str, Any]:
        def _do():
            tab = self._active_tab()
            filepath = getattr(tab.model, "filepath", None)
            if not filepath:
                raise ValueError("Debe haber una foto con ruta en disco para gestionar versiones.")
            act = str(action).strip().lower()
            if act == "list":
                return {"versions": self.window.version_store.list_versions(filepath)}
            if act == "save":
                recipe = tab.model.export_edit_recipe(include_geometry=True)
                entry = self.window.version_store.save_version(filepath, name or "", recipe)
                self.window.update_versions_ui(tab)
                return {"saved": entry, "versions": self.window.version_store.list_versions(filepath)}
            if act == "restore":
                versions = self.window.version_store.list_versions(filepath)
                target = None
                if version_id:
                    target = next((v for v in versions if v.get("id") == version_id), None)
                elif index is not None and 0 <= int(index) < len(versions):
                    target = versions[int(index)]
                if target is None:
                    raise ValueError("Versión no encontrada para restaurar.")
                ok = self.window.load_photo_version(target)
                return {
                    "restored": target,
                    "applied": bool(ok),
                    "state": extract_model_state(tab.model, self.window.version_store, extra={"mode": self.mode}),
                }
            raise ValueError(f"Acción de versión no válida: {action}")

        return self._call_on_gui(_do)

    def save_custom_preset(self, name: str, category: str = "★ Mis Presets") -> dict[str, Any]:
        def _do():
            tab = self._active_tab()
            clean_name = (name or "").strip()
            if not clean_name:
                raise ValueError("El nombre del preset personalizado es obligatorio.")
            recipe = tab.model.export_edit_recipe(include_geometry=False)
            recipe["base_preset"] = getattr(tab.model, "active_preset", "none") or "none"
            preset_id = register_custom_preset(clean_name, recipe, category=category)
            save_custom_presets()
            if hasattr(self.window, "preset_dock"):
                self.window.preset_dock.refresh_presets()
            return {"preset_id": preset_id, "name": clean_name, "category": category}

        return self._call_on_gui(_do)

    def export_photo(
        self,
        output_path: str,
        format_key: str | None = None,
        quality: int = 96,
        lossless: bool = False,
        full_resolution: bool = True,
        auto_save_version: bool = True,
    ) -> dict[str, Any]:
        def _do():
            tab = self._active_tab()
            abs_out = os.path.abspath(str(output_path))
            os.makedirs(os.path.dirname(abs_out), exist_ok=True)
            fmt = get_export_format(format_key) if format_key else None
            ok = tab.model.save_image(
                abs_out,
                full_resolution=bool(full_resolution),
                jpeg_quality=int(quality),
                format_key=fmt["key"] if fmt else None,
                lossless=bool(lossless),
            )
            if not ok:
                raise RuntimeError(f"Error al exportar la imagen en {abs_out}")
            version_entry = None
            if auto_save_version and getattr(tab.model, "filepath", None):
                recipe = tab.model.export_edit_recipe(include_geometry=True)
                fmt_label = fmt["key"] if fmt else os.path.splitext(abs_out)[1].lstrip(".").lower()
                version_entry = self.window.version_store.save_version(
                    tab.model.filepath,
                    f"Export {fmt_label.upper()}",
                    recipe,
                    exported_to=abs_out,
                    export_format=fmt_label,
                )
                self.window.update_versions_ui(tab)
            size_bytes = os.path.getsize(abs_out) if os.path.exists(abs_out) else 0
            return {
                "exported": True,
                "output_path": abs_out,
                "size_bytes": int(size_bytes),
                "full_resolution": bool(full_resolution),
                "version_saved": version_entry,
            }

        return self._call_on_gui(_do, timeout=300.0)

    def list_folder_photos(self, folder_path: str | None = None, limit: int = 200) -> dict[str, Any]:
        def _do():
            target = folder_path or self._resolve_active_folder()
            if not target or not os.path.isdir(target):
                raise ValueError("Especifica una carpeta válida o abre una carpeta en la GUI.")
            files = scan_photo_folder(target, recursive=False)
            lim = max(1, min(2000, int(limit)))
            return {
                "folder": os.path.abspath(target),
                "total": len(files),
                "photos": files[:lim],
            }

        return self._call_on_gui(_do)


class MCPServerDialog(QDialog):
    """Dialog to toggle the local MCP server and copy client configuration snippets."""

    def __init__(self, main_window: Any, parent=None):
        super().__init__(parent or main_window)
        self.main_window = main_window
        self.setWindowTitle("🌐 Servidor MCP — Control por IA Externa")
        self.setMinimumWidth(520)

        layout = QVBoxLayout(self)
        intro = QLabel(
            "Activa el servidor <b>Model Context Protocol (MCP)</b> local para que una IA externa "
            "(Claude Desktop, Cursor, Gemini CLI, Antigravity) pueda leer y modificar todos los "
            "parámetros, presets, recortes, versiones y exportaciones de la foto activa."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        self.status_lbl = QLabel()
        form.addRow("Estado:", self.status_lbl)

        self.port_spin = QSpinBox()
        self.port_spin.setRange(1024, 65535)
        self.port_spin.setValue(getattr(main_window, "_mcp_port", DEFAULT_MCP_PORT))
        form.addRow("Puerto local (127.0.0.1):", self.port_spin)
        layout.addLayout(form)

        btn_row = QHBoxLayout()
        self.toggle_btn = QPushButton()
        self.toggle_btn.clicked.connect(self._on_toggle)
        btn_row.addWidget(self.toggle_btn)

        self.copy_btn = QPushButton("📋 Copiar JSON MCP")
        self.copy_btn.clicked.connect(self._copy_config)
        btn_row.addWidget(self.copy_btn)
        layout.addLayout(btn_row)

        layout.addWidget(QLabel("Configuración para clientes MCP (HTTP directo o stdio puente):"))
        self.config_preview = QPlainTextEdit()
        self.config_preview.setReadOnly(True)
        self.config_preview.setMinimumHeight(180)
        layout.addWidget(self.config_preview)

        close_row = QHBoxLayout()
        close_row.addStretch()
        close_btn = QPushButton("Cerrar")
        close_btn.clicked.connect(self.accept)
        close_row.addWidget(close_btn)
        layout.addLayout(close_row)

        self._refresh_ui()

    def _on_toggle(self) -> None:
        if self.main_window.is_mcp_running():
            self.main_window.disable_mcp_server()
        else:
            self.main_window.enable_mcp_server(port=int(self.port_spin.value()))
        self._refresh_ui()

    def _refresh_ui(self) -> None:
        running = self.main_window.is_mcp_running()
        port = (
            self.main_window._mcp_server.port
            if running and self.main_window._mcp_server is not None
            else int(self.port_spin.value())
        )
        self.port_spin.setEnabled(not running)
        if running:
            self.status_lbl.setText(
                f"<b style='color:#22c55e;'>🟢 Activo</b> — http://{DEFAULT_MCP_HOST}:{port}/mcp"
            )
            self.toggle_btn.setText("⏹️ Detener Servidor MCP")
        else:
            self.status_lbl.setText("<b style='color:#94a3b8;'>⚪ Detenido</b>")
            self.toggle_btn.setText("▶️ Activar Servidor MCP")

        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        cfg = {
            "mcpServers": {
                "basic-image-editor-gui": {
                    "url": f"http://{DEFAULT_MCP_HOST}:{port}/mcp"
                },
                "basic-image-editor-stdio-gui-bridge": {
                    "command": sys.executable,
                    "args": [
                        os.path.join(repo_root, "main.py"),
                        "mcp",
                        "--connect",
                        f"http://{DEFAULT_MCP_HOST}:{port}/mcp",
                    ],
                },
                "basic-image-editor-headless": {
                    "command": sys.executable,
                    "args": [os.path.join(repo_root, "main.py"), "mcp"],
                },
            }
        }
        self.config_preview.setPlainText(json.dumps(cfg, ensure_ascii=False, indent=2))

    def _copy_config(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(self.config_preview.toPlainText())
        self.copy_btn.setText("✅ Copiado")
