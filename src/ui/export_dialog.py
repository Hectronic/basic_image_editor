"""
Basic Image Editor - Asynchronous Export Worker & Animated Progress Dialog
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

from __future__ import annotations

import os
import time

from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
)

from src.processing.export_formats import (
    EXPORT_FORMATS,
    build_qt_file_dialog_filter,
    ensure_extension_for_format,
    get_export_format,
    resolve_format_from_path,
)


class ExportImageWorker(QThread):
    """Background worker that renders native 24MP+ export in any studio format without freezing Qt."""

    progress_changed = pyqtSignal(int, str)
    export_finished = pyqtSignal(bool, str)

    def __init__(
        self,
        tab,
        output_path: str,
        format_key: str | None = None,
        quality: int = 96,
        lossless: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self._tab = tab
        self._output_path = output_path
        self._format_key = format_key
        self._quality = int(quality)
        self._lossless = bool(lossless)

    def run(self):
        try:
            ok = bool(
                self._tab.save_image(
                    self._output_path,
                    progress_callback=lambda pct, msg: self.progress_changed.emit(pct, msg),
                    format_key=self._format_key,
                    quality=self._quality,
                    lossless=self._lossless,
                )
            )
            self.export_finished.emit(ok, "")
        except Exception as exc:
            self.export_finished.emit(False, str(exc))


class AIInpaintWorker(QThread):
    """Background worker for 100% local LaMa ONNX context-aware object removal."""

    progress_changed = pyqtSignal(int, str)
    inpaint_finished = pyqtSignal(object, str, str)  # inpainted_pil | None, engine_used, error_msg

    def __init__(self, tab, strokes: list[dict], auto_download: bool = True, parent=None):
        super().__init__(parent)
        self._tab = tab
        self._strokes = [dict(s) for s in strokes]
        self._auto_download = bool(auto_download)

    def run(self):
        try:
            inpainted_pil, engine_used = self._tab.model.compute_ai_inpaint_preview(
                self._strokes,
                auto_download=self._auto_download,
                progress_callback=lambda pct, msg: self.progress_changed.emit(pct, msg),
            )
            self.inpaint_finished.emit(inpainted_pil, engine_used, "")
        except Exception as exc:
            self.inpaint_finished.emit(None, "error", str(exc))


class ExportProgressDialog(QDialog):
    """
    Modern dark-studio async progress modal with:
    - Animated progress bar (smoothly advancing percentage & stage label)
    - Live elapsed timer counter (`⏱ 0.0 s`) updated every 100 ms
    """

    def __init__(
        self,
        output_path: str = "",
        parent=None,
        title: str = "Exportando Imagen HD",
        header_text: str | None = None,
        initial_stage: str = "Preparando revelado a resolución nativa...",
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(420)
        self.setWindowFlags(
            self.windowFlags() & ~Qt.WindowType.WindowCloseButtonHint
        )

        self._t0 = time.perf_counter()
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(100)
        self._elapsed_timer.timeout.connect(self._tick_elapsed)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)

        header = QHBoxLayout()
        fname = os.path.basename(output_path) or "imagen"
        self.title_lbl = QLabel(header_text or f"💾 Exportando {fname}")
        self.title_lbl.setStyleSheet("color: #f0f3f6; font-weight: 600; font-size: 13px;")
        header.addWidget(self.title_lbl, stretch=1)

        self.timer_lbl = QLabel("⏱ 0.0 s")
        self.timer_lbl.setStyleSheet(
            "background: #21262d; color: #79c0ff; border: 1px solid #30363d; "
            "border-radius: 8px; padding: 2px 8px; font-size: 11px; font-family: monospace;"
        )
        header.addWidget(self.timer_lbl)
        layout.addLayout(header)

        self.stage_lbl = QLabel(initial_stage)
        self.stage_lbl.setStyleSheet("color: #8b949e; font-size: 12px;")
        layout.addWidget(self.stage_lbl)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(2)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setStyleSheet(
            """
            QProgressBar {
                background-color: #16191e;
                border: 1px solid #2d333b;
                border-radius: 6px;
                text-align: center;
                color: #f0f6fc;
                font-weight: 600;
                height: 22px;
            }
            QProgressBar::chunk {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    stop:0 #1f6feb, stop:0.5 #388bfd, stop:1 #58a6ff
                );
                border-radius: 5px;
            }
            """
        )
        layout.addWidget(self.progress_bar)

        self._elapsed_timer.start()

    @property
    def elapsed_seconds(self) -> float:
        return time.perf_counter() - self._t0

    def _tick_elapsed(self) -> None:
        self.timer_lbl.setText(f"⏱ {self.elapsed_seconds:.1f} s")

    def update_progress(self, percent: int, stage: str) -> None:
        pct = max(0, min(100, int(percent)))
        if pct >= self.progress_bar.value():
            self.progress_bar.setValue(pct)
        if stage:
            self.stage_lbl.setText(stage)
        self._tick_elapsed()

    def finish(self) -> None:
        self._elapsed_timer.stop()
        self.progress_bar.setValue(100)
        self._tick_elapsed()
        self.accept()


class ExportOptionsDialog(QDialog):
    """
    Studio Multi-Format Export Dialog supporting 15 native formats (JPEG HD 4:4:4,
    PNG 8/16-bit, WebP lossy/lossless, AVIF, TIFF 8/16-bit, JPEG 2000, PDF 300 DPI,
    BMP, TGA, QOI, GIF, ICO), quality control, and automatic non-destructive version saving.
    """

    def __init__(
        self,
        suggested_path: str = "",
        initial_format: str = "jpeg",
        initial_quality: int = 96,
        auto_save_version: bool = True,
        has_source_file: bool = True,
        preset_label: str = "Base",
        next_version_num: int = 1,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Exportar Imagen — Resolución Nativa HD")
        self.setModal(True)
        self.setMinimumWidth(520)

        self._has_source_file = bool(has_source_file)
        self._preset_label = str(preset_label or "Base")
        self._next_version_num = max(1, int(next_version_num))
        self._custom_version_name_edited = False

        init_fmt = get_export_format(initial_format)
        self._init_path = (
            ensure_extension_for_format(suggested_path, init_fmt["key"])
            if suggested_path
            else ""
        )

        self.setStyleSheet(
            """
            QDialog { background-color: #16191e; color: #e6edf3; }
            QLabel { color: #c9d1d9; font-size: 12px; }
            QLineEdit, QComboBox {
                background-color: #0d1117;
                color: #f0f6fc;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 6px 10px;
                font-size: 12px;
            }
            QLineEdit:focus, QComboBox:focus { border-color: #388bfd; }
            QComboBox QAbstractItemView {
                background-color: #161b22;
                color: #f0f6fc;
                selection-background-color: #1f6feb;
            }
            QCheckBox { color: #e6edf3; font-size: 12px; spacing: 6px; }
            QPushButton {
                background-color: #21262d;
                color: #e6edf3;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 6px 14px;
                font-size: 12px;
            }
            QPushButton:hover { border-color: #58a6ff; background-color: #292f38; }
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        hdr = QLabel("💾 Exportar Fotografía a Resolución Nativa")
        hdr.setStyleSheet("color: #f0f6fc; font-weight: 700; font-size: 14px;")
        root.addWidget(hdr)

        # 1. Format selector
        fmt_row = QHBoxLayout()
        fmt_lbl = QLabel("Formato:")
        fmt_lbl.setFixedWidth(92)
        fmt_row.addWidget(fmt_lbl)

        self.format_combo = QComboBox()
        init_idx = 0
        for idx, fmt in enumerate(EXPORT_FORMATS):
            self.format_combo.addItem(f"{fmt['label']}  ({fmt['ext']})", fmt["key"])
            if fmt["key"] == init_fmt["key"]:
                init_idx = idx
        self.format_combo.setCurrentIndex(init_idx)
        self.format_combo.currentIndexChanged.connect(self._on_format_changed)
        fmt_row.addWidget(self.format_combo, stretch=1)
        root.addLayout(fmt_row)

        self.fmt_desc_lbl = QLabel("")
        self.fmt_desc_lbl.setWordWrap(True)
        self.fmt_desc_lbl.setStyleSheet(
            "color: #8b949e; font-size: 11px; background: #1c2128; "
            "border: 1px solid #2d333b; border-radius: 6px; padding: 6px 10px;"
        )
        root.addWidget(self.fmt_desc_lbl)

        # 2. Quality slider
        qual_row = QHBoxLayout()
        qual_lbl = QLabel("Calidad:")
        qual_lbl.setFixedWidth(92)
        qual_row.addWidget(qual_lbl)

        self.quality_slider = QSlider(Qt.Orientation.Horizontal)
        self.quality_slider.setRange(50, 100)
        self.quality_slider.setValue(int(max(50, min(100, initial_quality))))
        self.quality_slider.valueChanged.connect(self._on_quality_changed)
        qual_row.addWidget(self.quality_slider, stretch=1)

        self.quality_val_lbl = QLabel(f"{self.quality_slider.value()}%")
        self.quality_val_lbl.setFixedWidth(84)
        self.quality_val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.quality_val_lbl.setStyleSheet(
            "color: #79c0ff; font-family: monospace; font-weight: 600; font-size: 12px;"
        )
        qual_row.addWidget(self.quality_val_lbl)
        root.addLayout(qual_row)

        # 3. Destination path
        path_row = QHBoxLayout()
        path_lbl = QLabel("Guardar en:")
        path_lbl.setFixedWidth(92)
        path_row.addWidget(path_lbl)

        self.path_input = QLineEdit(self._init_path)
        self.path_input.setPlaceholderText("Selecciona la ruta de salida...")
        path_row.addWidget(self.path_input, stretch=1)

        self.btn_browse = QPushButton("Examinar...")
        self.btn_browse.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_browse.clicked.connect(self._browse_path)
        path_row.addWidget(self.btn_browse)
        root.addLayout(path_row)

        # 4. Auto-save non-destructive version card
        ver_card = QFrame()
        ver_card.setStyleSheet(
            "QFrame { background: #1c2128; border: 1px solid #2d333b; border-radius: 8px; }"
        )
        ver_lay = QVBoxLayout(ver_card)
        ver_lay.setContentsMargins(12, 10, 12, 10)
        ver_lay.setSpacing(6)

        self.chk_auto_version = QCheckBox("🔖 Guardar versión no destructiva automáticamente al exportar")
        self.chk_auto_version.setChecked(bool(auto_save_version) and self._has_source_file)
        self.chk_auto_version.setEnabled(self._has_source_file)
        self.chk_auto_version.toggled.connect(self._sync_version_name_enabled)
        ver_lay.addWidget(self.chk_auto_version)

        vname_row = QHBoxLayout()
        vname_lbl = QLabel("Nombre versión:")
        vname_lbl.setStyleSheet("color: #8b949e; font-size: 11px; border: none;")
        vname_row.addWidget(vname_lbl)

        self.version_name_input = QLineEdit()
        self.version_name_input.textEdited.connect(self._on_version_name_edited)
        vname_row.addWidget(self.version_name_input, stretch=1)
        ver_lay.addLayout(vname_row)

        if not self._has_source_file:
            hint = QLabel("Abre la foto desde disco para guardar versiones en .bie_versions.json.")
            hint.setStyleSheet("color: #8b949e; font-size: 10px; border: none;")
            ver_lay.addWidget(hint)

        root.addWidget(ver_card)

        # 5. Dialog buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()

        self.btn_cancel = QPushButton("Cancelar")
        self.btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_cancel)

        self.btn_export = QPushButton("💾 Exportar HD")
        self.btn_export.setDefault(True)
        self.btn_export.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_export.setStyleSheet(
            "QPushButton { background-color: #1f6feb; color: #ffffff; font-weight: 600; "
            "border: 1px solid #388bfd; border-radius: 6px; padding: 7px 18px; }"
            "QPushButton:hover { background-color: #388bfd; }"
        )
        self.btn_export.clicked.connect(self._on_accept)
        btn_row.addWidget(self.btn_export)
        root.addLayout(btn_row)

        self._on_format_changed()
        self._sync_version_name_enabled()

    @property
    def selected_format_key(self) -> str:
        return str(self.format_combo.currentData() or "jpeg")

    @property
    def selected_quality(self) -> int:
        return int(self.quality_slider.value())

    @property
    def selected_path(self) -> str:
        raw = self.path_input.text().strip()
        if not raw:
            return ""
        return ensure_extension_for_format(raw, self.selected_format_key)

    @property
    def auto_save_version(self) -> bool:
        return bool(self._has_source_file and self.chk_auto_version.isChecked())

    @property
    def version_name(self) -> str:
        return self.version_name_input.text().strip()

    def _suggested_version_name(self, fmt: dict) -> str:
        return f"Export V{self._next_version_num} · {fmt['short_label']} · {self._preset_label}"

    def _on_version_name_edited(self, _txt: str) -> None:
        self._custom_version_name_edited = True

    def _sync_version_name_enabled(self) -> None:
        self.version_name_input.setEnabled(self.auto_save_version)

    def _on_format_changed(self) -> None:
        fmt = get_export_format(self.selected_format_key)
        bits = f"{fmt['bit_depth']}-bit"
        mode_tag = "Sin pérdida" if fmt["lossless"] else f"Calidad ajustable (def. {fmt['default_quality']}%)"
        self.fmt_desc_lbl.setText(f"{fmt['label']} · {bits} · {mode_tag} — {fmt['description']}")

        supports_q = bool(fmt["supports_quality"])
        self.quality_slider.setEnabled(supports_q)
        if supports_q:
            self.quality_slider.blockSignals(True)
            self.quality_slider.setValue(int(fmt["default_quality"]))
            self.quality_slider.blockSignals(False)
            self.quality_val_lbl.setText(f"{self.quality_slider.value()}%")
        else:
            self.quality_val_lbl.setText("Sin pérdida")

        cur_path = self.path_input.text().strip()
        if cur_path:
            self.path_input.setText(ensure_extension_for_format(cur_path, fmt["key"]))

        if not self._custom_version_name_edited:
            self.version_name_input.setText(self._suggested_version_name(fmt))

    def _on_quality_changed(self, val: int) -> None:
        fmt = get_export_format(self.selected_format_key)
        if fmt["supports_quality"]:
            if fmt["key"] == "jp2" and val >= 100:
                self.quality_val_lbl.setText("100% (LL)")
            else:
                self.quality_val_lbl.setText(f"{val}%")

    def _browse_path(self) -> None:
        fmt = get_export_format(self.selected_format_key)
        start_path = self.path_input.text().strip() or self._init_path
        chosen, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Elegir destino de exportación",
            start_path,
            build_qt_file_dialog_filter(),
            fmt["filter"],
        )
        if not chosen:
            return
        resolved = resolve_format_from_path(chosen, selected_filter=selected_filter)
        final_path = ensure_extension_for_format(chosen, resolved["key"])
        # Sync format combo if user picked a different format filter/extension in the file dialog
        idx = self.format_combo.findData(resolved["key"])
        if idx >= 0 and idx != self.format_combo.currentIndex():
            self.format_combo.setCurrentIndex(idx)
        self.path_input.setText(final_path)

    def _on_accept(self) -> None:
        if not self.path_input.text().strip():
            self._browse_path()
            if not self.path_input.text().strip():
                return
        self.path_input.setText(self.selected_path)
        self.accept()
