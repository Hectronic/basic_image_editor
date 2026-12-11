"""
Basic Image Editor - Full-Catalog Visual Preset & Subvariant Browser Dialog
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

Designed specifically for navigating a large library of 144+ presets and subvariants:
- Left category rail (Para esta foto, Últimos, Favoritos, Familias, Todos + Subvariantes, 7 Studio Categories)
- Instant semantic search + clickable mood/style tag chips + "Incluir subvariantes" toggle
- Visual IconMode grid with cached lazy chunked live preview thumbnails (168x112)
- Bottom family subvariant switcher, favorite star toggle, intensity slider, and live canvas preview
"""

from __future__ import annotations

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QSize, QTimer, pyqtSignal
from PyQt6.QtGui import QIcon, QImage, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from src.processing.preset_engine import (
    PRESET_CATEGORY_ICONS,
    PRESET_DEFINITIONS,
    generate_preset_thumbnail,
    get_base_preset_id,
    get_master_presets,
    get_preset_categories,
    get_preset_variants,
    get_presets_by_category,
    resolve_preset_id,
)
from src.processing.preset_recommender import (
    CURATED_EXPLORER_TAGS,
    PresetPrefsStore,
    rank_presets_for_image,
    recommend_presets_for_query,
)


class PresetBrowserDialog(QDialog):
    """
    Visual studio browser for discovering, filtering, favoriting, comparing subvariants,
    and applying presets from the full 144+ preset & subvariant catalog.
    """

    preset_previewed = pyqtSignal(str, float)  # live non-committed preview on active tab

    def __init__(
        self,
        base_rgb_float: np.ndarray | None,
        iso: int | None = None,
        analysis: dict | None = None,
        active_preset: str = "none",
        active_intensity: float = 1.0,
        prefs_store: PresetPrefsStore | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("🗂️ Explorador Visual de Presets y Subvariantes")
        self.resize(1040, 720)
        self.setMinimumSize(820, 560)

        self.prefs_store = prefs_store if prefs_store is not None else PresetPrefsStore()
        self.analysis = analysis
        self.iso = iso
        self.initial_preset = resolve_preset_id(active_preset)
        self.initial_intensity = float(np.clip(active_intensity, 0.0, 1.0))
        self.selected_preset_id = self.initial_preset
        self.selected_intensity = self.initial_intensity
        self._active_tag: str = ""
        self._icon_cache: dict[str, QIcon] = {}
        self._pending_thumb_rows: list[int] = []
        self._variant_buttons: list[QPushButton] = []
        self._tag_buttons: dict[str, QPushButton] = {}
        self._updating = False

        if base_rgb_float is not None and base_rgb_float.size > 0:
            self._thumb_small = cv2.resize(
                np.clip(base_rgb_float, 0.0, 1.0).astype(np.float32),
                (156, 104),
                interpolation=cv2.INTER_AREA,
            )
        else:
            self._thumb_small = None

        placeholder = np.full((104, 156, 3), 36, dtype=np.uint8)
        qimg = QImage(placeholder.data, 156, 104, 156 * 3, QImage.Format.Format_RGB888)
        self._placeholder_icon = QIcon(QPixmap.fromImage(qimg.copy()))

        self._thumb_timer = QTimer(self)
        self._thumb_timer.setInterval(12)
        self._thumb_timer.timeout.connect(self._render_next_thumb_batch)

        self._build_ui()
        self._populate_nav_rail()
        self._rebuild_grid()
        self._rebuild_family_bar(self.selected_preset_id)

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # --- Top Search & Filter Bar ---
        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText(
            "🔍 Buscar entre 144+ presets y subvariantes (ej. Portra, Velvia, mate, nocturno, grano, halación...)"
        )
        self.search_input.setClearButtonEnabled(True)
        self.search_input.setStyleSheet(
            "QLineEdit { background: #16191e; color: #f0f3f6; border: 1px solid #30363d; "
            "border-radius: 7px; padding: 7px 11px; font-size: 12px; }"
            "QLineEdit:focus { border-color: #388bfd; }"
        )
        self.search_input.textChanged.connect(self._rebuild_grid)
        top_bar.addWidget(self.search_input, stretch=1)

        self.chk_show_variants = QCheckBox("🧩 Mostrar subvariantes")
        self.chk_show_variants.setChecked(True)
        self.chk_show_variants.setStyleSheet("color: #c9d1d9; font-size: 12px;")
        self.chk_show_variants.setToolTip("Incluir las 3 subvariantes de cada familia directamente en la cuadrícula")
        self.chk_show_variants.toggled.connect(self._rebuild_grid)
        top_bar.addWidget(self.chk_show_variants)

        self.count_lbl = QLabel("")
        self.count_lbl.setStyleSheet(
            "color: #8b949e; font-size: 11px; background: #181b20; "
            "border: 1px solid #262b33; border-radius: 5px; padding: 4px 8px;"
        )
        top_bar.addWidget(self.count_lbl)
        root.addLayout(top_bar)

        # --- Clickable Mood / Style Tag Chips ---
        tag_row = QHBoxLayout()
        tag_row.setSpacing(5)
        tag_lbl = QLabel("Etiquetas:")
        tag_lbl.setStyleSheet("color: #8b949e; font-size: 11px; font-weight: 600;")
        tag_row.addWidget(tag_lbl)

        tag_style = (
            "QPushButton { background: #181b20; color: #c9d1d9; border: 1px solid #2d333b; "
            "border-radius: 11px; padding: 3px 10px; font-size: 11px; font-weight: 500; }"
            "QPushButton:hover { border-color: #58a6ff; color: #ffffff; }"
            "QPushButton:checked { background: #1f3a5f; color: #79c0ff; border-color: #388bfd; }"
        )
        for label, tag_key in CURATED_EXPLORER_TAGS:
            btn = QPushButton(label.replace("&", "&&"))
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(tag_style)
            btn.clicked.connect(lambda checked, tk=tag_key: self._on_tag_clicked(tk, checked))
            tag_row.addWidget(btn)
            self._tag_buttons[tag_key] = btn
        tag_row.addStretch()
        root.addLayout(tag_row)

        # --- Center Body: Left Category Rail + Right Visual Grid ---
        body = QHBoxLayout()
        body.setSpacing(12)

        self.nav_list = QListWidget()
        self.nav_list.setFixedWidth(226)
        self.nav_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.nav_list.setStyleSheet(
            """
            QListWidget {
                background: #16191e;
                border: 1px solid #262b33;
                border-radius: 8px;
                padding: 5px;
                outline: none;
            }
            QListWidget::item {
                padding: 7px 10px;
                border-radius: 6px;
                color: #c9d1d9;
                font-size: 12px;
            }
            QListWidget::item:hover {
                background: #21262d;
            }
            QListWidget::item:selected {
                background: #1f2d3d;
                color: #ffffff;
                border: 1px solid #388bfd;
                font-weight: 600;
            }
            """
        )
        self.nav_list.currentRowChanged.connect(self._on_nav_changed)
        body.addWidget(self.nav_list)

        self.grid_list = QListWidget()
        self.grid_list.setViewMode(QListWidget.ViewMode.IconMode)
        self.grid_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.grid_list.setMovement(QListWidget.Movement.Static)
        self.grid_list.setUniformItemSizes(True)
        self.grid_list.setIconSize(QSize(156, 96))
        self.grid_list.setGridSize(QSize(186, 158))
        self.grid_list.setSpacing(8)
        self.grid_list.setWordWrap(True)
        self.grid_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.grid_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.grid_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.grid_list.verticalScrollBar().valueChanged.connect(self._prioritize_visible_thumbs)
        self.grid_list.setStyleSheet(
            """
            QListWidget {
                background: #141619;
                border: 1px solid #262b33;
                border-radius: 8px;
                padding: 8px;
                outline: none;
            }
            QListWidget::item {
                background: #181b20;
                border: 1px solid #262b33;
                border-radius: 8px;
                padding: 6px;
                color: #c9d1d9;
                font-size: 11px;
            }
            QListWidget::item:hover {
                background: #21262d;
                border-color: #484f58;
            }
            QListWidget::item:selected {
                background: #1f2d3d;
                border: 2px solid #388bfd;
                color: #ffffff;
            }
            """
        )
        self.grid_list.currentItemChanged.connect(self._on_grid_selection_changed)
        self.grid_list.itemDoubleClicked.connect(self._on_grid_double_clicked)
        body.addWidget(self.grid_list, stretch=1)
        root.addLayout(body, stretch=1)

        # --- Bottom Family Subvariants & Controls Strip ---
        bottom_card = QFrame()
        bottom_card.setStyleSheet(
            "QFrame { background: #181b20; border: 1px solid #262b33; border-radius: 8px; }"
        )
        b_layout = QVBoxLayout(bottom_card)
        b_layout.setContentsMargins(12, 8, 12, 8)
        b_layout.setSpacing(7)

        fam_row = QHBoxLayout()
        fam_row.setSpacing(6)
        self.family_lbl = QLabel("🧩 Subvariantes de la familia:")
        self.family_lbl.setStyleSheet("color: #e6edf3; font-size: 12px; font-weight: 600; border: none;")
        fam_row.addWidget(self.family_lbl)

        self.variants_strip_layout = QHBoxLayout()
        self.variants_strip_layout.setSpacing(5)
        fam_row.addLayout(self.variants_strip_layout)
        fam_row.addStretch()

        self.btn_fav = QPushButton("☆ Favorito")
        self.btn_fav.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_fav.setStyleSheet(
            "QPushButton { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; "
            "border-radius: 6px; padding: 4px 10px; font-size: 11px; }"
            "QPushButton:hover { border-color: #d29922; color: #f2cc60; }"
        )
        self.btn_fav.clicked.connect(self._toggle_selected_favorite)
        fam_row.addWidget(self.btn_fav)
        b_layout.addLayout(fam_row)

        self.desc_lbl = QLabel("Haz clic en un filtro para previsualizarlo al instante sobre la foto.")
        self.desc_lbl.setWordWrap(True)
        self.desc_lbl.setStyleSheet("color: #8b949e; font-size: 11px; border: none;")
        b_layout.addWidget(self.desc_lbl)

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(10)
        int_lbl = QLabel("Intensidad:")
        int_lbl.setStyleSheet("color: #c9d1d9; font-size: 12px; border: none;")
        ctrl_row.addWidget(int_lbl)

        self.intensity_slider = QSlider(Qt.Orientation.Horizontal)
        self.intensity_slider.setRange(0, 100)
        self.intensity_slider.setValue(int(round(self.selected_intensity * 100)))
        self.intensity_slider.setFixedWidth(180)
        self.intensity_slider.valueChanged.connect(self._on_intensity_changed)
        ctrl_row.addWidget(self.intensity_slider)

        self.intensity_val_lbl = QLabel(f"{int(round(self.selected_intensity * 100))}%")
        self.intensity_val_lbl.setStyleSheet(
            "color: #f0f3f6; font-family: monospace; font-weight: 600; font-size: 12px; border: none; min-width: 38px;"
        )
        ctrl_row.addWidget(self.intensity_val_lbl)
        ctrl_row.addStretch()

        self.btn_cancel = QPushButton("Cancelar")
        self.btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_cancel.clicked.connect(self.reject)
        ctrl_row.addWidget(self.btn_cancel)

        self.btn_apply = QPushButton("✓ Aplicar Filtro")
        self.btn_apply.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_apply.setStyleSheet(
            "QPushButton { background: #2f81f7; color: #ffffff; font-weight: 600; "
            "border: none; border-radius: 6px; padding: 6px 16px; font-size: 12px; }"
            "QPushButton:hover { background: #388bfd; }"
        )
        self.btn_apply.clicked.connect(self.accept)
        ctrl_row.addWidget(self.btn_apply)
        b_layout.addLayout(ctrl_row)

        root.addWidget(bottom_card)

    def _populate_nav_rail(self):
        prev_key = (
            self.nav_list.currentItem().data(Qt.ItemDataRole.UserRole)
            if self.nav_list.currentItem() is not None
            else "ALL_VARIANTS"
        )
        self._updating = True
        try:
            self.nav_list.clear()
            masters = get_master_presets(include_base=False, include_custom=True)
            total_all = sum(1 for pid in PRESET_DEFINITIONS if pid != "none")
            rec_cnt = len(self.prefs_store.get_recents(12))
            fav_cnt = len(self.prefs_store.get_favorites())

            nav_entries: list[tuple[str, str]] = [
                ("✨ Para esta foto (Top 8)", "RECOMMENDED"),
                (f"🕒 Últimos usados ({rec_cnt})", "RECENTS"),
                (f"⭐ Favoritos ({fav_cnt})", "FAVORITES"),
                (f"📚 Familias maestras ({len(masters)})", "ALL_MASTERS"),
                (f"🧩 Catálogo completo ({total_all})", "ALL_VARIANTS"),
            ]
            grouped_all = get_presets_by_category(include_base=False, include_variants=True)
            for cat in get_preset_categories(include_base=False):
                items = grouped_all.get(cat, [])
                if not items:
                    continue
                icon = PRESET_CATEGORY_ICONS.get(cat, "•")
                nav_entries.append((f"{icon} {cat} ({len(items)})", f"CAT:{cat}"))

            target_row = 0
            for idx, (label, key) in enumerate(nav_entries):
                it = QListWidgetItem(label)
                it.setData(Qt.ItemDataRole.UserRole, key)
                self.nav_list.addItem(it)
                if key == prev_key:
                    target_row = idx
            self.nav_list.setCurrentRow(target_row)
        finally:
            self._updating = False

    def _on_nav_changed(self, _row: int):
        if self._updating:
            return
        self._rebuild_grid()

    def _on_tag_clicked(self, tag_key: str, checked: bool):
        self._active_tag = tag_key if checked else ""
        for tk, btn in self._tag_buttons.items():
            if tk != tag_key and btn.isChecked():
                btn.blockSignals(True)
                btn.setChecked(False)
                btn.blockSignals(False)
        self._rebuild_grid()

    def _resolve_visible_preset_ids(self) -> list[str]:
        nav_item = self.nav_list.currentItem()
        nav_key = nav_item.data(Qt.ItemDataRole.UserRole) if nav_item else "ALL_VARIANTS"
        query = self.search_input.text().strip()
        include_variants = self.chk_show_variants.isChecked() or nav_key == "ALL_VARIANTS"

        if query:
            recs = recommend_presets_for_query(
                query,
                analysis=self.analysis,
                active_preset=self.selected_preset_id,
                top_k=48,
                include_variants=include_variants,
            )
            ids = [r["preset_id"] for r in recs]
            q_low = query.lower()
            for pid, meta in PRESET_DEFINITIONS.items():
                if pid == "none" or pid in ids:
                    continue
                if not include_variants and meta.get("is_variant", False):
                    continue
                hay = f"{pid} {meta.get('name','')} {meta.get('category','')} {' '.join(meta.get('tags',[]))}".lower()
                if q_low in hay:
                    ids.append(pid)
        elif nav_key == "RECOMMENDED":
            ranked = rank_presets_for_image(self.analysis, max_results=10, include_variants=include_variants)
            ids = [r["preset_id"] for r in ranked]
        elif nav_key == "RECENTS":
            ids = self.prefs_store.get_recents(limit=12)
        elif nav_key == "FAVORITES":
            ids = self.prefs_store.get_favorites()
        elif nav_key == "ALL_MASTERS":
            ids = [m["id"] for m in get_master_presets(include_base=False, include_custom=True)]
        elif nav_key == "ALL_VARIANTS":
            ids = [pid for pid in PRESET_DEFINITIONS if pid != "none"]
        elif isinstance(nav_key, str) and nav_key.startswith("CAT:"):
            cat = nav_key[4:]
            ids = [
                pid
                for pid, meta in PRESET_DEFINITIONS.items()
                if pid != "none"
                and meta.get("category") == cat
                and (include_variants or not meta.get("is_variant", False))
            ]
        else:
            ids = [pid for pid in PRESET_DEFINITIONS if pid != "none"]

        if self._active_tag:
            tag = self._active_tag.lower()
            filtered: list[str] = []
            for pid in ids:
                meta = PRESET_DEFINITIONS.get(pid, {})
                hay = f"{pid} {meta.get('name','')} {meta.get('category','')} {meta.get('variant_key','')} {' '.join(meta.get('tags',[]))}".lower()
                if tag in hay:
                    filtered.append(pid)
            ids = filtered

        return ids

    def _rebuild_grid(self):
        self._thumb_timer.stop()
        self._pending_thumb_rows.clear()
        self._updating = True
        try:
            self.grid_list.clear()
            ids = self._resolve_visible_preset_ids()
            total_all = sum(1 for pid in PRESET_DEFINITIONS if pid != "none")
            self.count_lbl.setText(f"Mostrando {len(ids)} de {total_all} filtros")

            selected_row = -1
            for row, pid in enumerate(ids):
                meta = PRESET_DEFINITIONS[pid]
                fav_mark = "★ " if self.prefs_store.is_favorite(pid) else ""
                item = QListWidgetItem(
                    self._icon_cache.get(pid, self._placeholder_icon),
                    f"{fav_mark}{meta['name']}",
                )
                item.setData(Qt.ItemDataRole.UserRole, pid)
                item.setToolTip(f"{meta['name']} [{meta['category']}]\n{meta['description']}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom)
                self.grid_list.addItem(item)
                if pid not in self._icon_cache and self._thumb_small is not None:
                    self._pending_thumb_rows.append(row)
                if pid == self.selected_preset_id:
                    selected_row = row

            if selected_row >= 0:
                self.grid_list.setCurrentRow(selected_row)
                self.grid_list.scrollToItem(self.grid_list.item(selected_row))
        finally:
            self._updating = False

        if self._pending_thumb_rows:
            self._prioritize_visible_thumbs()
            self._render_next_thumb_batch()
            if self._pending_thumb_rows:
                self._thumb_timer.start()

    def _prioritize_visible_thumbs(self):
        """Moves currently visible viewport rows to the front of the lazy thumbnail render queue."""
        if not self._pending_thumb_rows:
            return
        vp_rect = self.grid_list.viewport().rect()
        visible: list[int] = []
        others: list[int] = []
        for row in self._pending_thumb_rows:
            it = self.grid_list.item(row)
            if it is not None and self.grid_list.visualItemRect(it).intersects(vp_rect):
                visible.append(row)
            else:
                others.append(row)
        if visible:
            self._pending_thumb_rows = visible + others
            if not self._thumb_timer.isActive():
                self._thumb_timer.start()

    def _render_next_thumb_batch(self):
        if self._thumb_small is None or not self._pending_thumb_rows:
            self._thumb_timer.stop()
            return
        self._prioritize_visible_thumbs()
        batch = self._pending_thumb_rows[:12]
        del self._pending_thumb_rows[:12]
        for row in batch:
            if row >= self.grid_list.count():
                continue
            item = self.grid_list.item(row)
            if item is None:
                continue
            pid = item.data(Qt.ItemDataRole.UserRole)
            icon = self._icon_cache.get(pid)
            if icon is None:
                thumb_u8 = generate_preset_thumbnail(
                    self._thumb_small, pid, size=(156, 96), iso=self.iso
                )
                h, w, _ = thumb_u8.shape
                qimg = QImage(thumb_u8.data, w, h, w * 3, QImage.Format.Format_RGB888)
                icon = QIcon(QPixmap.fromImage(qimg.copy()))
                self._icon_cache[pid] = icon
            item.setIcon(icon)
        if not self._pending_thumb_rows:
            self._thumb_timer.stop()

    def _rebuild_family_bar(self, preset_id: str):
        while self.variants_strip_layout.count():
            it = self.variants_strip_layout.takeAt(0)
            w = it.widget()
            if w is not None:
                w.deleteLater()
        self._variant_buttons.clear()

        canonical = resolve_preset_id(preset_id)
        meta = PRESET_DEFINITIONS.get(canonical, PRESET_DEFINITIONS["none"])
        base_meta = PRESET_DEFINITIONS.get(get_base_preset_id(canonical), meta)
        variants = get_preset_variants(canonical) if canonical != "none" else []

        self.family_lbl.setText(f"🧩 {base_meta['name']}:")
        self.desc_lbl.setText(
            f"<span style='color:#e6edf3;font-weight:600;'>{meta['name']}</span> "
            f"[{meta['category']}] — {meta['description']}"
        )

        pill_style = (
            "QPushButton { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; "
            "border-radius: 5px; padding: 4px 12px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { border-color: #58a6ff; color: #ffffff; }"
            "QPushButton:checked { background: #1f3a5f; color: #79c0ff; border-color: #388bfd; }"
        )
        for vmeta in variants:
            vid = vmeta["id"]
            btn = QPushButton(vmeta.get("variant_label", "Estándar").replace("&", "&&"))
            btn.setCheckable(True)
            btn.setChecked(vid == canonical)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(vmeta["description"])
            btn.setStyleSheet(pill_style)
            btn.clicked.connect(lambda _ch=False, p=vid: self._select_and_preview(p))
            self.variants_strip_layout.addWidget(btn)
            self._variant_buttons.append(btn)

        is_fav = canonical != "none" and self.prefs_store.is_favorite(canonical)
        self.btn_fav.setText("★ En Favoritos" if is_fav else "☆ Favorito")
        self.btn_fav.setEnabled(canonical != "none")

    def _select_and_preview(self, preset_id: str):
        canonical = resolve_preset_id(preset_id)
        if canonical not in PRESET_DEFINITIONS:
            return
        self.selected_preset_id = canonical
        self._rebuild_family_bar(canonical)
        self.preset_previewed.emit(canonical, self.selected_intensity)
        # Sync grid highlight if visible
        self._updating = True
        try:
            for i in range(self.grid_list.count()):
                if self.grid_list.item(i).data(Qt.ItemDataRole.UserRole) == canonical:
                    self.grid_list.setCurrentRow(i)
                    break
        finally:
            self._updating = False

    def _on_grid_selection_changed(self, current: QListWidgetItem | None, _prev: QListWidgetItem | None):
        if self._updating or current is None:
            return
        pid = current.data(Qt.ItemDataRole.UserRole)
        if pid:
            self._select_and_preview(pid)

    def _on_grid_double_clicked(self, item: QListWidgetItem):
        if item is None:
            return
        pid = item.data(Qt.ItemDataRole.UserRole)
        if pid:
            self.selected_preset_id = resolve_preset_id(pid)
            self.accept()

    def _on_intensity_changed(self, val: int):
        self.selected_intensity = val / 100.0
        self.intensity_val_lbl.setText(f"{val}%")
        if self.selected_preset_id != "none":
            self.preset_previewed.emit(self.selected_preset_id, self.selected_intensity)

    def _toggle_selected_favorite(self):
        if self.selected_preset_id == "none":
            return
        self.prefs_store.toggle_favorite(self.selected_preset_id)
        self._rebuild_family_bar(self.selected_preset_id)
        self._populate_nav_rail()
        self._rebuild_grid()

    def closeEvent(self, event):
        self._thumb_timer.stop()
        super().closeEvent(event)
