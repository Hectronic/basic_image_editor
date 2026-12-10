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
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout


class ExportImageWorker(QThread):
    """Background worker that renders native 24MP+ export without freezing the Qt UI."""

    progress_changed = pyqtSignal(int, str)
    export_finished = pyqtSignal(bool, str)

    def __init__(self, tab, output_path: str, parent=None):
        super().__init__(parent)
        self._tab = tab
        self._output_path = output_path

    def run(self):
        try:
            ok = bool(
                self._tab.save_image(
                    self._output_path,
                    progress_callback=lambda pct, msg: self.progress_changed.emit(pct, msg),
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
