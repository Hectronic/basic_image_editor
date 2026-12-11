"""
Basic Image Editor - Interactive Preset & Filter Gallery Dock
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

Displays:
- A curated, photo-tailored shortlist ("✨ Selección ajustada") + recent presets strip ("🕒 Últimos")
- Inline 1-click subvariant pill bar for the active preset's family (Estándar / Suave / Intensa / Mate...)
- Full category & live semantic search across all 144+ presets & subvariants
- Starred favorites toggle & 1-click launch to the full visual PresetBrowserDialog (`Ctrl+P`)
"""

from PyQt6.QtWidgets import (
    QDockWidget,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QSlider,
    QAbstractItemView,
    QComboBox,
    QLineEdit,
    QPushButton,
    QFrame,
)
from PyQt6.QtCore import Qt, pyqtSignal, QSize, QTimer
from PyQt6.QtGui import QIcon, QImage, QPixmap
import numpy as np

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
    PresetPrefsStore,
    rank_presets_for_image,
    recommend_presets_for_query,
)

# Core studio classics always reachable in the curated view for zero-friction parity
_STUDIO_ESSENTIAL_IDS: tuple[str, ...] = (
    "electric_chroma_hd",
    "moderna_definida_hd",
    "editorial_viva_hd",
    "kodachrome_64",
    "blancoynegro_platino_hd",
    "cinestill_800t",
    "selectivo_platino_hd",
    "clasica_documental_reportaje",
    "natgeo_wildlife_hd",
    "bbc_earth_golden_canopy",
)


class PresetGalleryDock(QDockWidget):
    """
    Dockable visual gallery of photographic presets & subvariants featuring a tight
    photo-tailored selection, persistent recent-presets strip, inline family subvariant
    switcher, favorites, semantic search, and launch button for the full visual browser.
    """

    preset_selected = pyqtSignal(str, float)      # (preset_id, intensity)
    intensity_changed = pyqtSignal(str, float)    # (preset_id, intensity)
    intensity_committed = pyqtSignal(str, float)  # (preset_id, intensity)
    explorer_requested = pyqtSignal()             # opens full PresetBrowserDialog

    def __init__(self, parent=None, prefs_store: PresetPrefsStore | None = None):
        super().__init__("🎨 Filtros", parent)
        self.setMinimumWidth(278)
        self.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetFloatable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
        )
        self.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )

        self.prefs_store = prefs_store if prefs_store is not None else PresetPrefsStore()
        self.current_preset_id = "none"
        self._current_analysis: dict | None = None
        self._photo_ranked_ids: list[str] = []
        self._updating_ui = False
        self._last_thumb_img_id = None
        self._thumb_small_rgb: np.ndarray | None = None
        self._thumb_iso: int | None = None
        self._thumb_icon_cache: dict[str, QIcon] = {}
        self._default_icon: QIcon | None = None
        self._variant_buttons: list[QPushButton] = []
        self._recent_buttons: list[QPushButton] = []

        self._commit_timer = QTimer(self)
        self._commit_timer.setSingleShot(True)
        self._commit_timer.setInterval(350)
        self._commit_timer.timeout.connect(self._emit_intensity_committed)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(11, 10, 11, 10)
        layout.setSpacing(7)

        # Top Action Row: Explore All (144+) + Favorite Star
        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        total_curated = sum(1 for pid in PRESET_DEFINITIONS if pid != "none")
        self.btn_open_explorer = QPushButton(f"🗂️ Explorar todos ({total_curated})")
        self.btn_open_explorer.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open_explorer.setToolTip(
            "Abrir el Explorador Visual de todos los presets, subvariantes, etiquetas y favoritos (Ctrl+P)"
        )
        self.btn_open_explorer.setStyleSheet(
            "QPushButton { background: #1f3a5f; color: #e6edf3; border: 1px solid #388bfd; "
            "border-radius: 6px; padding: 5px 10px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background: #264875; color: #ffffff; }"
        )
        self.btn_open_explorer.clicked.connect(self.explorer_requested.emit)
        top_row.addWidget(self.btn_open_explorer, stretch=1)

        self.btn_fav_current = QPushButton("☆")
        self.btn_fav_current.setFixedWidth(30)
        self.btn_fav_current.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_fav_current.setToolTip("Marcar o desmarcar el preset activo como favorito")
        self.btn_fav_current.setStyleSheet(
            "QPushButton { background: #181b20; color: #8b949e; border: 1px solid #2d333b; "
            "border-radius: 6px; padding: 4px; font-size: 13px; }"
            "QPushButton:hover { border-color: #d29922; color: #f2cc60; }"
        )
        self.btn_fav_current.clicked.connect(self.toggle_current_favorite)
        top_row.addWidget(self.btn_fav_current)
        layout.addLayout(top_row)

        # Intensity Control Header
        int_row = QHBoxLayout()
        int_title = QLabel("Intensidad del filtro")
        int_title.setStyleSheet("color: #8b949e; font-size: 11px; font-weight: 500;")
        int_row.addWidget(int_title)
        int_row.addStretch()

        self.intensity_lbl = QLabel("100%")
        self.intensity_lbl.setStyleSheet(
            "color: #e6edf3; font-size: 11px; font-weight: 600; "
            "background: #262c36; padding: 1px 7px; border-radius: 4px;"
        )
        int_row.addWidget(self.intensity_lbl)
        layout.addLayout(int_row)

        self.intensity_slider = QSlider(Qt.Orientation.Horizontal)
        self.intensity_slider.setRange(0, 100)
        self.intensity_slider.setValue(100)
        self.intensity_slider.valueChanged.connect(self._on_intensity_changed)
        self.intensity_slider.sliderReleased.connect(self._on_intensity_released)
        layout.addWidget(self.intensity_slider)

        # Smart View / Category Selector
        self.category_combo = QComboBox()
        self.category_combo.setToolTip("Elegir selección ajustada, últimos usados, favoritos o categoría")
        self.category_combo.setStyleSheet(
            "QComboBox { background: #181b20; color: #e6edf3; border: 1px solid #2d333b; "
            "border-radius: 6px; padding: 5px 8px; font-size: 11px; }"
            "QComboBox:hover { border-color: #388bfd; }"
        )
        self.category_combo.currentIndexChanged.connect(self._on_filter_changed)
        layout.addWidget(self.category_combo)

        # Instant Semantic Search across all 144+ presets & subvariants
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("🔍 Buscar (Portra, mate, cine, B&N, grano...)")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.setStyleSheet(
            "QLineEdit { background: #16191e; color: #e6edf3; border: 1px solid #262b33; "
            "border-radius: 6px; padding: 5px 8px; font-size: 11px; }"
            "QLineEdit:focus { border-color: #388bfd; }"
        )
        self.search_input.textChanged.connect(self._on_filter_changed)
        layout.addWidget(self.search_input)

        # Compact "🕒 Últimos usados" quick-access strip (auto-shown once user applies presets)
        self.recents_frame = QFrame()
        self.recents_frame.setStyleSheet(
            "QFrame { background: #16191e; border: 1px solid #262b33; border-radius: 6px; }"
        )
        rec_outer = QVBoxLayout(self.recents_frame)
        rec_outer.setContentsMargins(7, 6, 7, 6)
        rec_outer.setSpacing(5)
        rec_hdr = QLabel("🕒 Últimos usados")
        rec_hdr.setMinimumHeight(14)
        rec_hdr.setStyleSheet("color: #8b949e; font-size: 10px; font-weight: 600; border: none; background: transparent;")
        rec_outer.addWidget(rec_hdr)
        self.recents_row = QHBoxLayout()
        self.recents_row.setContentsMargins(0, 0, 0, 0)
        self.recents_row.setSpacing(4)
        rec_outer.addLayout(self.recents_row)
        self.recents_frame.setVisible(False)
        layout.addWidget(self.recents_frame)

        # Preset List with Live Cached Thumbnails
        self.list_widget = QListWidget()
        self.list_widget.setIconSize(QSize(80, 54))
        self.list_widget.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list_widget.setSpacing(4)
        self.list_widget.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.list_widget.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list_widget.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.list_widget.setStyleSheet(
            """
            QListWidget {
                background-color: transparent;
                border: none;
                outline: none;
            }
            QListWidget::item {
                padding: 6px 8px;
                color: #c9d1d9;
                background-color: #181b20;
                border: 1px solid #262b33;
                border-radius: 8px;
            }
            QListWidget::item:hover {
                background-color: #21262d;
                border: 1px solid #353c47;
            }
            QListWidget::item:selected {
                background-color: #1f2d3d;
                color: #ffffff;
                border: 1px solid #388bfd;
            }
            """
        )
        self.list_widget.currentItemChanged.connect(self._on_item_changed)
        layout.addWidget(self.list_widget, stretch=1)

        # Inline Subvariants Strip for the active preset's family
        self.variants_frame = QFrame()
        self.variants_frame.setStyleSheet(
            "QFrame { background: #16191e; border: 1px solid #262b33; border-radius: 6px; }"
        )
        var_outer = QVBoxLayout(self.variants_frame)
        var_outer.setContentsMargins(7, 6, 7, 6)
        var_outer.setSpacing(4)
        self.variants_title = QLabel("🧩 Subvariantes")
        self.variants_title.setStyleSheet("color: #8b949e; font-size: 10px; font-weight: 600; border: none;")
        var_outer.addWidget(self.variants_title)
        self.variants_row1 = QHBoxLayout()
        self.variants_row1.setContentsMargins(0, 0, 0, 0)
        self.variants_row1.setSpacing(4)
        self.variants_row2 = QHBoxLayout()
        self.variants_row2.setContentsMargins(0, 0, 0, 0)
        self.variants_row2.setSpacing(4)
        var_outer.addLayout(self.variants_row1)
        var_outer.addLayout(self.variants_row2)
        self.variants_frame.setVisible(False)
        layout.addWidget(self.variants_frame)

        # Active preset description box (calm, minimal)
        self.desc_label = QLabel("Selecciona un filtro para previsualizar su estética.")
        self.desc_label.setWordWrap(True)
        self.desc_label.setStyleSheet(
            "color: #8b949e; font-size: 11px; background: #181b20; "
            "border: 1px solid #262b33; padding: 7px 9px; border-radius: 6px;"
        )
        layout.addWidget(self.desc_label)

        self.setWidget(container)
        self._rebuild_category_combo()
        self._rebuild_recents_strip()
        self._populate_items()

    def _get_default_icon(self) -> QIcon:
        if self._default_icon is None:
            placeholder = np.full((54, 80, 3), 42, dtype=np.uint8)
            qimg = QImage(placeholder.data, 80, 54, 80 * 3, QImage.Format.Format_RGB888)
            self._default_icon = QIcon(QPixmap.fromImage(qimg.copy()))
        return self._default_icon

    def _rebuild_category_combo(self):
        prev_cat = self.category_combo.currentData() or "CURATED"
        self.category_combo.blockSignals(True)
        self.category_combo.clear()

        masters = get_master_presets(include_base=False, include_custom=True)
        total_all = sum(1 for pid in PRESET_DEFINITIONS if pid != "none")
        recents_cnt = len(self.prefs_store.get_recents(12))
        favs_cnt = len(self.prefs_store.get_favorites())

        self.btn_open_explorer.setText(f"🗂️ Explorar todos ({total_all})")

        self.category_combo.addItem("✨ Selección ajustada (Para esta foto)", "CURATED")
        self.category_combo.addItem(f"🕒 Últimos usados ({recents_cnt})", "RECENTS")
        self.category_combo.addItem(f"⭐ Favoritos ({favs_cnt})", "FAVORITES")
        self.category_combo.addItem(f"📚 Todas las familias ({len(masters)})", "ALL")
        self.category_combo.addItem(f"🧩 Todos + Subvariantes ({total_all})", "ALL_VARIANTS")

        grouped = get_presets_by_category(include_base=False, include_variants=False)
        for cat in get_preset_categories(include_base=False):
            items = grouped.get(cat, [])
            if not items:
                continue
            icon = PRESET_CATEGORY_ICONS.get(cat, "•")
            self.category_combo.addItem(f"{icon} {cat} ({len(items)})", cat)

        idx = self.category_combo.findData(prev_cat)
        self.category_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.category_combo.blockSignals(False)

    def _rebuild_recents_strip(self):
        while self.recents_row.count():
            item = self.recents_row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._recent_buttons.clear()

        recents = self.prefs_store.get_recents(limit=3)
        if not recents:
            self.recents_frame.setVisible(False)
            return

        chip_style = (
            "QPushButton { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; "
            "border-radius: 5px; padding: 3px 6px; font-size: 10px; }"
            "QPushButton:hover { background: #1f3a5f; border-color: #388bfd; color: #ffffff; }"
        )
        for pid in recents:
            meta = PRESET_DEFINITIONS.get(pid)
            if not meta:
                continue
            short_name = meta["name"]
            if len(short_name) > 15:
                short_name = short_name[:14] + "…"
            btn = QPushButton(short_name.replace("&", "&&"))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(f"Último usado: {meta['name']}\n{meta['description']}")
            btn.setStyleSheet(chip_style)
            btn.clicked.connect(lambda _ch=False, p=pid: self._select_preset_programmatically(p))
            self.recents_row.addWidget(btn)
            self._recent_buttons.append(btn)
        self.recents_frame.setVisible(True)

    def _rebuild_subvariants_strip(self, preset_id: str):
        for row_l in (self.variants_row1, self.variants_row2):
            while row_l.count():
                item = row_l.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.deleteLater()
        self._variant_buttons.clear()

        canonical = resolve_preset_id(preset_id)
        variants = get_preset_variants(canonical) if canonical != "none" else []
        if len(variants) <= 1:
            self.variants_frame.setVisible(False)
            return

        base_meta = PRESET_DEFINITIONS.get(get_base_preset_id(canonical), {})
        self.variants_title.setText(f"🧩 Subvariantes · {base_meta.get('name', '')}")

        pill_style = (
            "QPushButton { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; "
            "border-radius: 5px; padding: 3px 8px; font-size: 10px; font-weight: 600; }"
            "QPushButton:hover { border-color: #58a6ff; color: #ffffff; }"
            "QPushButton:checked { background: #1f3a5f; color: #79c0ff; border-color: #388bfd; }"
        )
        for idx, vmeta in enumerate(variants):
            vid = vmeta["id"]
            lbl = vmeta.get("variant_label", "Estándar").replace("&", "&&")
            btn = QPushButton(lbl)
            btn.setCheckable(True)
            btn.setChecked(vid == canonical)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(f"{vmeta['name']}\n{vmeta['description']}")
            btn.setStyleSheet(pill_style)
            btn.clicked.connect(lambda _ch=False, p=vid: self._select_preset_programmatically(p))
            target_row = self.variants_row1 if idx < 2 else self.variants_row2
            target_row.addWidget(btn)
            self._variant_buttons.append(btn)
        self.variants_frame.setVisible(True)

    def _update_fav_star_button(self):
        is_fav = self.current_preset_id != "none" and self.prefs_store.is_favorite(self.current_preset_id)
        self.btn_fav_current.setText("★" if is_fav else "☆")
        self.btn_fav_current.setEnabled(self.current_preset_id != "none")
        if is_fav:
            self.btn_fav_current.setStyleSheet(
                "QPushButton { background: #2c2210; color: #f2cc60; border: 1px solid #d29922; "
                "border-radius: 6px; padding: 4px; font-size: 13px; }"
            )
        else:
            self.btn_fav_current.setStyleSheet(
                "QPushButton { background: #181b20; color: #8b949e; border: 1px solid #2d333b; "
                "border-radius: 6px; padding: 4px; font-size: 13px; }"
                "QPushButton:hover { border-color: #d29922; color: #f2cc60; }"
            )

    def _curated_shortlist_ids(self) -> list[str]:
        """Builds a tight, photo-tailored shortlist: Original + recents + top photo picks + studio essentials."""
        ordered: list[str] = ["none"]
        # 1. Active preset if non-default
        if self.current_preset_id != "none" and self.current_preset_id in PRESET_DEFINITIONS:
            if self.current_preset_id not in ordered:
                ordered.append(self.current_preset_id)
        # 2. Top 6 photo-matched picks for THIS image
        ranked = self._photo_ranked_ids or [
            r["preset_id"] for r in rank_presets_for_image(self._current_analysis, max_results=6, include_variants=False)
        ]
        for pid in ranked[:6]:
            if pid in PRESET_DEFINITIONS and pid not in ordered:
                ordered.append(pid)
        # 3. Last 3 used presets
        for pid in self.prefs_store.get_recents(limit=3):
            if pid in PRESET_DEFINITIONS and pid not in ordered:
                ordered.append(pid)
        # 4. Studio essentials + any user custom presets
        for pid in _STUDIO_ESSENTIAL_IDS:
            if pid in PRESET_DEFINITIONS and pid not in ordered:
                ordered.append(pid)
        for pid, meta in PRESET_DEFINITIONS.items():
            if meta.get("is_custom") and pid not in ordered:
                ordered.append(pid)
        return ordered

    def _matching_preset_ids(self) -> list[str]:
        cat_filter = self.category_combo.currentData() or "CURATED"
        query = self.search_input.text().strip().lower()

        # When typing in search, search across ALL 144+ presets & subvariants intelligently
        if query:
            matches: list[str] = []
            if "original" in query or "base" in query or "sin" in query:
                matches.append("none")
            recs = recommend_presets_for_query(
                query,
                analysis=self._current_analysis,
                active_preset=self.current_preset_id,
                top_k=24,
                include_variants=True,
            )
            for r in recs:
                if r["preset_id"] not in matches:
                    matches.append(r["preset_id"])
            # Also guarantee exact substring matches appear
            for pid, meta in PRESET_DEFINITIONS.items():
                if pid == "none" or pid in matches:
                    continue
                hay = f"{pid} {meta.get('name','')} {meta.get('category','')} {' '.join(meta.get('tags',[]))}".lower()
                if query in hay:
                    matches.append(pid)
                if len(matches) >= 32:
                    break
            return matches

        if cat_filter == "CURATED":
            return self._curated_shortlist_ids()
        if cat_filter == "RECENTS":
            rec = self.prefs_store.get_recents(limit=12)
            return ["none", *rec] if rec else ["none"]
        if cat_filter == "FAVORITES":
            favs = self.prefs_store.get_favorites()
            return ["none", *favs] if favs else ["none"]
        if cat_filter == "ALL":
            return [m["id"] for m in get_master_presets(include_base=True, include_custom=True)]
        if cat_filter == "ALL_VARIANTS":
            return list(PRESET_DEFINITIONS.keys())

        # Specific studio category -> master families in that category (subvariants selectable via inline strip)
        return [
            pid
            for pid, meta in PRESET_DEFINITIONS.items()
            if pid != "none" and not meta.get("is_variant", False) and meta.get("category") == cat_filter
        ]

    def _get_or_render_icon(self, preset_id: str) -> QIcon:
        cached = self._thumb_icon_cache.get(preset_id)
        if cached is not None:
            return cached
        if self._thumb_small_rgb is None:
            return self._get_default_icon()
        thumb_u8 = generate_preset_thumbnail(
            self._thumb_small_rgb, preset_id, size=(80, 54), iso=self._thumb_iso
        )
        h, w, _ = thumb_u8.shape
        qimg = QImage(thumb_u8.data, w, h, w * 3, QImage.Format.Format_RGB888)
        icon = QIcon(QPixmap.fromImage(qimg.copy()))
        self._thumb_icon_cache[preset_id] = icon
        return icon

    def _populate_items(self):
        self._updating_ui = True
        try:
            self.list_widget.clear()
            selected_row = -1
            cat_filter = self.category_combo.currentData() or "CURATED"
            top_rec_set = set(self._photo_ranked_ids[:3])
            recents_set = set(self.prefs_store.get_recents(limit=4))

            for row, preset_id in enumerate(self._matching_preset_ids()):
                meta = PRESET_DEFINITIONS[preset_id]
                cat = meta.get("category", "")
                icon_sym = PRESET_CATEGORY_ICONS.get(cat, "")
                fav_prefix = "★ " if self.prefs_store.is_favorite(preset_id) else ""

                if cat_filter == "CURATED" and preset_id in top_rec_set:
                    subtitle = f"✨ Recomendado · {cat}"
                elif cat_filter == "CURATED" and preset_id in recents_set:
                    subtitle = f"🕒 Reciente · {cat}"
                else:
                    subtitle = f"{icon_sym} {cat}" if icon_sym else cat

                title = f"{fav_prefix}{meta['name']}\n{subtitle}"
                item = QListWidgetItem(self._get_or_render_icon(preset_id), title)
                item.setData(Qt.ItemDataRole.UserRole, preset_id)
                item.setToolTip(f"{meta['name']}\n{meta['description']}\nIdeal para: {', '.join(meta['best_for'])}")
                self.list_widget.addItem(item)
                if preset_id == self.current_preset_id:
                    selected_row = row

            if selected_row >= 0:
                self.list_widget.setCurrentRow(selected_row)
            elif self.list_widget.count() > 0 and self.current_preset_id == "none":
                self.list_widget.setCurrentRow(0)
        finally:
            self._updating_ui = False

    def _on_filter_changed(self):
        if self._updating_ui:
            return
        self._populate_items()

    def set_category_filter(self, category: str = "CURATED"):
        idx = self.category_combo.findData(category)
        if idx >= 0:
            self.category_combo.setCurrentIndex(idx)

    def update_photo_recommendations(self, analysis: dict | None):
        """Updates the photo-tailored shortlist when a photo is opened or analyzed."""
        self._current_analysis = analysis
        ranked = rank_presets_for_image(analysis, max_results=6, include_variants=False)
        self._photo_ranked_ids = [r["preset_id"] for r in ranked]
        if (self.category_combo.currentData() or "CURATED") == "CURATED" and not self.search_input.text().strip():
            self._populate_items()

    def record_recent_preset(self, preset_id: str):
        canonical = resolve_preset_id(preset_id)
        if canonical != "none" and canonical in PRESET_DEFINITIONS:
            self.prefs_store.record_recent(canonical)
            self._rebuild_category_combo()
            self._rebuild_recents_strip()

    def toggle_current_favorite(self):
        if self.current_preset_id == "none":
            return
        self.prefs_store.toggle_favorite(self.current_preset_id)
        self._update_fav_star_button()
        self._rebuild_category_combo()
        self._populate_items()

    def refresh_preset_list(self, base_rgb_float: np.ndarray | None = None):
        """Rebuilds category counts, recents, and preset list when custom presets/prefs change."""
        self._rebuild_category_combo()
        self._rebuild_recents_strip()
        if base_rgb_float is not None:
            self._last_thumb_img_id = None
            self.update_thumbnails(base_rgb_float, iso=self._thumb_iso)
        else:
            self._populate_items()
        self._rebuild_subvariants_strip(self.current_preset_id)
        self._update_fav_star_button()

    def update_thumbnails(self, base_rgb_float: np.ndarray | None, iso: int | None = None):
        """Renders live preview thumbnails for visible presets using a single 80x54 downsample + cache."""
        if base_rgb_float is None:
            return
        img_id = (id(base_rgb_float), iso)
        if self._last_thumb_img_id == img_id:
            return
        self._last_thumb_img_id = img_id
        self._thumb_iso = iso
        self._thumb_icon_cache.clear()

        import cv2
        self._thumb_small_rgb = cv2.resize(base_rgb_float, (80, 54), interpolation=cv2.INTER_AREA)
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            preset_id = item.data(Qt.ItemDataRole.UserRole)
            item.setIcon(self._get_or_render_icon(preset_id))

    def _select_preset_programmatically(self, preset_id: str):
        canonical = resolve_preset_id(preset_id)
        if canonical not in PRESET_DEFINITIONS:
            return
        self.current_preset_id = canonical
        self.record_recent_preset(canonical)
        self._rebuild_subvariants_strip(canonical)
        self._update_fav_star_button()
        meta = PRESET_DEFINITIONS.get(canonical, PRESET_DEFINITIONS["none"])
        self.desc_label.setText(
            f"<span style='color:#e6edf3;font-weight:600;'>{meta['name']}</span> — {meta['description']}"
        )
        intensity = self.intensity_slider.value() / 100.0
        self.preset_selected.emit(canonical, intensity)
        self.sync_from_model(canonical, intensity)

    def sync_from_model(self, preset_id: str, intensity: float):
        """Synchronizes selection, subvariant pills, favorite star, and slider from ImageModel."""
        self._updating_ui = True
        try:
            self._commit_timer.stop()
            canonical = resolve_preset_id(preset_id)
            self.current_preset_id = canonical
            pct = int(round(np.clip(intensity, 0.0, 1.0) * 100))
            self.intensity_slider.setValue(pct)
            self.intensity_lbl.setText(f"{pct}%")

            base_id = get_base_preset_id(canonical)
            found_row = -1
            fallback_base_row = -1
            for i in range(self.list_widget.count()):
                item = self.list_widget.item(i)
                item_pid = item.data(Qt.ItemDataRole.UserRole)
                if item_pid == canonical:
                    found_row = i
                    break
                if item_pid == base_id and fallback_base_row < 0:
                    fallback_base_row = i

            if found_row >= 0:
                self.list_widget.setCurrentRow(found_row)
            elif fallback_base_row >= 0:
                self.list_widget.setCurrentRow(fallback_base_row)
            elif canonical in PRESET_DEFINITIONS and (self.category_combo.currentData() == "CURATED"):
                self._populate_items()

            self._rebuild_subvariants_strip(canonical)
            self._update_fav_star_button()

            meta = PRESET_DEFINITIONS.get(canonical)
            if meta:
                self.desc_label.setText(
                    f"<span style='color:#e6edf3;font-weight:600;'>{meta['name']}</span> — {meta['description']}"
                )
        finally:
            self._updating_ui = False

    def _on_item_changed(self, current: QListWidgetItem, _previous: QListWidgetItem):
        if self._updating_ui or current is None:
            return
        preset_id = current.data(Qt.ItemDataRole.UserRole)
        self.current_preset_id = preset_id
        self.record_recent_preset(preset_id)
        self._rebuild_subvariants_strip(preset_id)
        self._update_fav_star_button()
        meta = PRESET_DEFINITIONS.get(preset_id, PRESET_DEFINITIONS["none"])
        self.desc_label.setText(
            f"<span style='color:#e6edf3;font-weight:600;'>{meta['name']}</span> — {meta['description']}"
        )
        intensity = self.intensity_slider.value() / 100.0
        self.preset_selected.emit(preset_id, intensity)

    def _on_intensity_changed(self, value: int):
        self.intensity_lbl.setText(f"{value}%")
        if self._updating_ui:
            return
        intensity = value / 100.0
        self.intensity_changed.emit(self.current_preset_id, intensity)
        if not self.intensity_slider.isSliderDown():
            self._commit_timer.start()

    def _on_intensity_released(self):
        if self._updating_ui:
            return
        self._commit_timer.stop()
        self._emit_intensity_committed()

    def _emit_intensity_committed(self):
        if self._updating_ui:
            return
        intensity = self.intensity_slider.value() / 100.0
        self.intensity_committed.emit(self.current_preset_id, intensity)
