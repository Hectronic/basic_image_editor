"""
Basic Image Editor - GUI Batch & Session RAW Reveal Dialog
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

Exposes the full v3.0 native 24MP float32 batch session developer (`develop_session`)
directly inside the Desktop GUI with background execution, live progress bar,
shorthand photo ID filtering, multi-preset selection, auto-straightening, and
full studio session folder layout.
"""

from __future__ import annotations

import os
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
)

from src.processing.batch_developer import develop_session
from src.processing.export_formats import EXPORT_FORMATS
from src.processing.preset_engine import (
    PRESET_CATEGORY_ICONS,
    PRESET_DEFINITIONS,
    get_preset_categories,
    get_presets_by_category,
)


class BatchRevealWorker(QThread):
    """Runs `develop_session` asynchronously so batch 24MP development never freezes the GUI."""

    progress = pyqtSignal(int, int, str)
    finished_batch = pyqtSignal(list)
    failed = pyqtSignal(str)

    def __init__(self, kwargs: dict, parent=None):
        super().__init__(parent)
        self._kwargs = dict(kwargs)

    def run(self):
        try:
            def _cb(idx: int, total: int, res: dict):
                self.progress.emit(idx, total, res.get("message", ""))

            results = develop_session(progress_callback=_cb, **self._kwargs)
            self.finished_batch.emit(results)
        except Exception as exc:
            self.failed.emit(str(exc))


class BatchRevealDialog(QDialog):
    """Studio dialog for developing RAW sessions in batch directly from the GUI."""

    def __init__(self, initial_dir: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("📂 Revelado de Sesión / Lote RAW 24MP (v3.0)")
        self.resize(640, 580)
        self._worker: BatchRevealWorker | None = None
        self.last_results: list[dict] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        # Source directory row
        layout.addWidget(QLabel("Carpeta de sesión / RAWs origen:"))
        src_row = QHBoxLayout()
        self.src_input = QLineEdit(initial_dir)
        self.src_input.setPlaceholderText("/ruta/a/tu/sesion_raw")
        src_row.addWidget(self.src_input, stretch=1)
        btn_src = QPushButton("Elegir...")
        btn_src.clicked.connect(self._browse_source)
        src_row.addWidget(btn_src)
        layout.addLayout(src_row)

        # Optional photo IDs filter
        layout.addWidget(QLabel("Filtrar por números o nombres de foto (opcional, vacío = todas):"))
        self.ids_input = QLineEdit()
        self.ids_input.setPlaceholderText("Ej: 5745 5746 5769 5853")
        layout.addWidget(self.ids_input)

        # Output directory row
        layout.addWidget(QLabel("Carpeta de salida (vacío = <origen>/seleccion_mejores):"))
        out_row = QHBoxLayout()
        self.out_input = QLineEdit()
        self.out_input.setPlaceholderText("Automático (<origen>/seleccion_mejores)")
        out_row.addWidget(self.out_input, stretch=1)
        btn_out = QPushButton("Elegir...")
        btn_out.clicked.connect(self._browse_output)
        out_row.addWidget(btn_out)
        layout.addLayout(out_row)

        # Multi-select preset list grouped by unified studio categories
        preset_hdr = QHBoxLayout()
        preset_hdr.addWidget(QLabel("Filtros / Presets a generar (sin selección o 'auto' = recomendados):"))
        preset_hdr.addStretch()
        self.chk_batch_variants = QCheckBox("Subvariantes")
        self.chk_batch_variants.setChecked(False)
        self.chk_batch_variants.setToolTip("Incluir las subvariantes (Suave, Intensa, Mate, etc.) en la lista")
        self.chk_batch_variants.toggled.connect(self._filter_preset_list)
        preset_hdr.addWidget(self.chk_batch_variants)
        self.preset_cat_combo = QComboBox()
        self.preset_cat_combo.addItem("Todas las categorías", "ALL")
        for cat in get_preset_categories(include_base=False):
            icon = PRESET_CATEGORY_ICONS.get(cat, "•")
            self.preset_cat_combo.addItem(f"{icon} {cat}", cat)
        self.preset_cat_combo.currentIndexChanged.connect(self._filter_preset_list)
        preset_hdr.addWidget(self.preset_cat_combo)
        layout.addLayout(preset_hdr)

        self.preset_list = QListWidget()
        self.preset_list.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        self.preset_list.setMaximumHeight(165)

        auto_item = QListWidgetItem("✨ Automático según escena (3–4 mejores filtros)")
        auto_item.setData(Qt.ItemDataRole.UserRole, "auto")
        auto_item.setData(Qt.ItemDataRole.UserRole + 1, "ALL")
        auto_item.setData(Qt.ItemDataRole.UserRole + 2, False)
        self.preset_list.addItem(auto_item)
        auto_item.setSelected(True)

        for cat, items in get_presets_by_category(include_base=False, include_variants=True).items():
            icon = PRESET_CATEGORY_ICONS.get(cat, "•")
            for meta in items:
                is_var = bool(meta.get("is_variant", False))
                prefix = "   ↳ " if is_var else f"{icon} "
                item = QListWidgetItem(f"{prefix}{meta['name']}  [{cat}]")
                item.setData(Qt.ItemDataRole.UserRole, meta["id"])
                item.setData(Qt.ItemDataRole.UserRole + 1, cat)
                item.setData(Qt.ItemDataRole.UserRole + 2, is_var)
                item.setHidden(is_var)
                self.preset_list.addItem(item)
        layout.addWidget(self.preset_list)

        # Options row
        opts_row1 = QHBoxLayout()
        self.chk_session_layout = QCheckBox("Estructura completa (tal cual + 1:1 + contacto + RAWs)")
        self.chk_session_layout.setChecked(True)
        opts_row1.addWidget(self.chk_session_layout)
        layout.addLayout(opts_row1)

        opts_row2 = QHBoxLayout()
        self.chk_auto_straighten = QCheckBox("Enderezado automático")
        self.chk_auto_straighten.setChecked(True)
        opts_row2.addWidget(self.chk_auto_straighten)

        self.chk_dry_run = QCheckBox("Simulación (dry-run)")
        self.chk_dry_run.setChecked(False)
        opts_row2.addWidget(self.chk_dry_run)

        opts_row2.addStretch()
        opts_row2.addWidget(QLabel("Formato:"))
        self.format_combo = QComboBox()
        for fmt in EXPORT_FORMATS:
            self.format_combo.addItem(f"{fmt['label']} ({fmt['ext']})", fmt["key"])
        self.format_combo.setToolTip("Formato de salida para todas las imágenes reveladas en lote")
        opts_row2.addWidget(self.format_combo)

        opts_row2.addWidget(QLabel("Procesos:"))
        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(1, 4)
        self.spin_workers.setValue(3)
        opts_row2.addWidget(self.spin_workers)
        layout.addLayout(opts_row2)

        # Progress bar & log
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMinimumHeight(110)
        layout.addWidget(self.log_box, stretch=1)

        # Action buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_close = QPushButton("Cerrar")
        self.btn_close.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_close)

        self.btn_run = QPushButton("🚀 Revelar Lote 24MP")
        self.btn_run.setStyleSheet(
            "QPushButton { background-color: #238636; color: #ffffff; font-weight: 600; "
            "padding: 7px 16px; border-radius: 6px; border: 1px solid #2ea043; }"
            "QPushButton:hover { background-color: #2ea043; }"
            "QPushButton:disabled { background-color: #21262d; color: #8b949e; }"
        )
        self.btn_run.clicked.connect(self.start_batch)
        btn_row.addWidget(self.btn_run)
        layout.addLayout(btn_row)

    def _filter_preset_list(self):
        cat = self.preset_cat_combo.currentData() or "ALL"
        show_variants = self.chk_batch_variants.isChecked()
        for i in range(self.preset_list.count()):
            item = self.preset_list.item(i)
            item_cat = item.data(Qt.ItemDataRole.UserRole + 1)
            is_var = bool(item.data(Qt.ItemDataRole.UserRole + 2))
            hide_cat = cat != "ALL" and item_cat != "ALL" and item_cat != cat
            hide_var = is_var and not show_variants
            item.setHidden(hide_cat or hide_var)

    def _browse_source(self):
        d = QFileDialog.getExistingDirectory(self, "Elegir carpeta de sesión RAW", self.src_input.text())
        if d:
            self.src_input.setText(d)

    def _browse_output(self):
        d = QFileDialog.getExistingDirectory(self, "Elegir carpeta de salida", self.out_input.text())
        if d:
            self.out_input.setText(d)

    def build_session_kwargs(self) -> dict:
        src = self.src_input.text().strip()
        out = self.out_input.text().strip()
        session_layout = self.chk_session_layout.isChecked()
        if not out and src:
            out = os.path.join(src, "seleccion_mejores" if session_layout else "reveladas_gui")

        ids_txt = self.ids_input.text().strip()
        ids = [ids_txt] if ids_txt else None

        selected_presets = [
            item.data(Qt.ItemDataRole.UserRole) for item in self.preset_list.selectedItems()
        ]
        if not selected_presets or "auto" in selected_presets:
            presets = ["auto"]
        else:
            presets = selected_presets

        return {
            "inputs": [src] if src else [],
            "out_dir": out,
            "ids": ids,
            "presets": presets,
            "auto_straighten": self.chk_auto_straighten.isChecked(),
            "session_layout": session_layout,
            "output_format": str(self.format_combo.currentData() or "jpeg"),
            "workers": int(self.spin_workers.value()),
            "dry_run": self.chk_dry_run.isChecked(),
            "force": True,
        }

    def start_batch(self, run_sync: bool = False):
        kwargs = self.build_session_kwargs()
        if not kwargs["inputs"] or not os.path.exists(kwargs["inputs"][0]):
            self.log_box.append("⚠ Selecciona una carpeta origen válida.")
            return

        self.log_box.clear()
        self.progress_bar.setValue(0)
        self.btn_run.setEnabled(False)
        self.log_box.append(f"Iniciando revelado v3.0 24MP -> {kwargs['out_dir']} ...")

        if run_sync:
            kwargs["workers"] = 1
            results = develop_session(
                progress_callback=lambda i, t, r: self._on_progress(i, t, r.get("message", "")),
                **kwargs,
            )
            self._on_finished(results)
            return

        self._worker = BatchRevealWorker(kwargs, self)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_batch.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_progress(self, idx: int, total: int, message: str):
        pct = int(round(idx * 100.0 / max(1, total)))
        self.progress_bar.setValue(pct)
        self.log_box.append(f"[{idx:02d}/{total:02d}] {message}")

    def _on_finished(self, results: list):
        self.last_results = results
        self.btn_run.setEnabled(True)
        self.progress_bar.setValue(100)
        ok_n = sum(1 for r in results if r.get("status") in ("OK", "DRY_OK"))
        out_n = sum(len(r.get("saved", [])) for r in results)
        fmt_lbl = self.format_combo.currentText()
        self.log_box.append(f"\n✅ Completado: {ok_n}/{len(results)} fotos ({out_n} archivos · {fmt_lbl}).")

    def _on_failed(self, err_msg: str):
        self.btn_run.setEnabled(True)
        self.log_box.append(f"\n❌ Error: {err_msg}")
