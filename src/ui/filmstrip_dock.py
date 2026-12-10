"""
Basic Image Editor - Lightweight Virtualized Folder & RAW Filmstrip Browser Dock
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

from __future__ import annotations

import logging
import os

from PIL import Image
from PyQt6.QtCore import (
    QAbstractListModel,
    QModelIndex,
    QObject,
    QRect,
    QRunnable,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QMenu,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from src.processing.folder_catalog import (
    BoundedThumbnailCache,
    PhotoEntry,
    extract_fast_thumbnail,
    scan_photo_folder,
)

logger = logging.getLogger(__name__)

ROLE_PATH = Qt.ItemDataRole.UserRole + 1
ROLE_EXT = Qt.ItemDataRole.UserRole + 2
ROLE_IS_RAW = Qt.ItemDataRole.UserRole + 3
ROLE_IS_EDITED = Qt.ItemDataRole.UserRole + 4
ROLE_REL_PATH = Qt.ItemDataRole.UserRole + 5
ROLE_SIZE_BYTES = Qt.ItemDataRole.UserRole + 6
ROLE_VERSION_COUNT = Qt.ItemDataRole.UserRole + 7

THUMB_DECODE_SIZE = (180, 126)
CARD_SIZE = QSize(160, 124)


def _pil_rgb_to_qimage(pil_img: Image.Image) -> QImage:
    """Thread-safe conversion of an RGB PIL image into a self-owned QImage."""
    rgb = pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")
    w, h = rgb.size
    data = rgb.tobytes("raw", "RGB")
    return QImage(data, w, h, w * 3, QImage.Format.Format_RGB888).copy()


class _ThumbnailSignals(QObject):
    loaded = pyqtSignal(int, str, object)  # generation, filepath, QImage | None


class _ThumbnailWorker(QRunnable):
    """Background thumbnail decoder that skips out-of-viewport / stale generation jobs immediately."""

    def __init__(
        self,
        model_ref: "FolderCatalogModel",
        generation: int,
        filepath: str,
        target_size: tuple[int, int] = THUMB_DECODE_SIZE,
    ):
        super().__init__()
        self.setAutoDelete(True)
        self._model = model_ref
        self._generation = generation
        self._filepath = filepath
        self._target_size = target_size

    def run(self):
        if not self._model.should_decode(self._generation, self._filepath):
            self._model.release_in_flight(self._filepath)
            return

        pil_thumb = extract_fast_thumbnail(self._filepath, max_size=self._target_size)
        if not self._model.is_generation_active(self._generation):
            self._model.release_in_flight(self._filepath)
            return

        qimg = _pil_rgb_to_qimage(pil_thumb) if pil_thumb is not None else None
        try:
            self._model.signals.loaded.emit(self._generation, self._filepath, qimg)
        except RuntimeError:
            # Model already destroyed during shutdown
            pass


class FolderCatalogModel(QAbstractListModel):
    """
    Virtualized Qt list model for huge photo/RAW folders:
    - Holds only compact `PhotoEntry` dataclasses in memory.
    - Stores decoded thumbnails in a strictly bounded LRU cache (`max_cached_thumbs`).
    - Decodes thumbnails lazily on a capped background thread pool prioritized to the visible viewport.
    """

    def __init__(self, max_cached_thumbs: int = 320, max_workers: int = 2, parent=None):
        super().__init__(parent)
        self._all_entries: list[PhotoEntry] = []
        self._filtered_entries: list[PhotoEntry] = []
        self._path_to_filtered_row: dict[str, int] = {}
        self._edited_paths: set[str] = set()
        self._version_counts: dict[str, int] = {}

        self._filter_mode: str = "all"  # "all" | "raw" | "edited"
        self._search_query: str = ""
        self._sort_by: str = "name"
        self._recursive: bool = False
        self._folder_path: str = ""

        self._thumb_cache: BoundedThumbnailCache[QPixmap] = BoundedThumbnailCache(max_items=max_cached_thumbs)
        self._failed_paths: set[str] = set()
        self._in_flight: set[str] = set()
        self._visible_range: tuple[int, int] = (0, 32)
        self._generation: int = 0
        self._closing: bool = False

        self.signals = _ThumbnailSignals(self)
        self.signals.loaded.connect(self._on_thumbnail_loaded)

        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(max(1, int(max_workers)))

    # --- Properties & Metadata ---
    @property
    def folder_path(self) -> str:
        return self._folder_path

    @property
    def total_count(self) -> int:
        return len(self._all_entries)

    @property
    def raw_count(self) -> int:
        return sum(1 for e in self._all_entries if e.is_raw)

    @property
    def edited_count(self) -> int:
        all_paths = {e.path for e in self._all_entries}
        return sum(1 for p in self._edited_paths if p in all_paths)

    @property
    def cached_thumbnail_count(self) -> int:
        return len(self._thumb_cache)

    def set_visible_row_range(self, first_row: int, last_row: int) -> None:
        self._visible_range = (max(0, first_row), max(0, last_row))

    def is_generation_active(self, generation: int) -> bool:
        return (not self._closing) and generation == self._generation

    def should_decode(self, generation: int, filepath: str) -> bool:
        if not self.is_generation_active(generation):
            return False
        if filepath in self._thumb_cache:
            return False
        row = self._path_to_filtered_row.get(filepath)
        if row is None:
            return False
        lo, hi = self._visible_range
        # Allow a generous viewport margin so adjacent scrolling stays smooth,
        # while dropping far-away rows skipped during fast scrubbing.
        return (lo - 24) <= row <= (hi + 24)

    def release_in_flight(self, filepath: str) -> None:
        self._in_flight.discard(filepath)

    # --- Folder Loading & Filtering ---
    def load_folder(
        self,
        folder_path: str,
        recursive: bool | None = None,
        sort_by: str | None = None,
    ) -> int:
        if recursive is not None:
            self._recursive = bool(recursive)
        if sort_by is not None:
            self._sort_by = sort_by

        self._generation += 1
        self._pool.clear()
        self._in_flight.clear()
        self._failed_paths.clear()

        new_root = os.path.abspath(folder_path) if folder_path else ""
        if new_root != self._folder_path:
            self._thumb_cache.clear()
        self._folder_path = new_root

        self._all_entries = scan_photo_folder(
            self._folder_path,
            recursive=self._recursive,
            sort_by=self._sort_by,
        )
        self._apply_filter()
        return len(self._filtered_entries)

    def set_filter_mode(self, mode: str) -> None:
        mode = mode if mode in ("all", "raw", "edited") else "all"
        if mode != self._filter_mode:
            self._filter_mode = mode
            self._apply_filter()

    def set_search_query(self, query: str) -> None:
        cleaned = (query or "").strip().lower()
        if cleaned != self._search_query:
            self._search_query = cleaned
            self._apply_filter()

    def set_sort_by(self, sort_by: str) -> None:
        if sort_by in ("name", "mtime", "size") and sort_by != self._sort_by:
            self._sort_by = sort_by
            if self._folder_path:
                self.load_folder(self._folder_path, recursive=self._recursive, sort_by=self._sort_by)

    def set_recursive(self, recursive: bool) -> None:
        rec = bool(recursive)
        if rec != self._recursive:
            self._recursive = rec
            if self._folder_path:
                self.load_folder(self._folder_path, recursive=self._recursive, sort_by=self._sort_by)

    def set_edited_paths(self, paths: set[str]) -> None:
        self._edited_paths = {os.path.abspath(p) for p in paths}
        if self._filter_mode == "edited":
            self._apply_filter()
        elif self._filtered_entries:
            self.dataChanged.emit(
                self.index(0, 0),
                self.index(len(self._filtered_entries) - 1, 0),
                [ROLE_IS_EDITED],
            )

    def mark_edited(self, filepath: str, edited: bool) -> None:
        if not filepath:
            return
        abs_path = os.path.abspath(filepath)
        changed = False
        if edited and abs_path not in self._edited_paths:
            self._edited_paths.add(abs_path)
            changed = True
        elif not edited and abs_path in self._edited_paths:
            self._edited_paths.discard(abs_path)
            changed = True

        if not changed:
            return
        if self._filter_mode == "edited":
            self._apply_filter()
            return
        row = self._path_to_filtered_row.get(abs_path)
        if row is not None:
            idx = self.index(row, 0)
            self.dataChanged.emit(idx, idx, [ROLE_IS_EDITED])

    def set_versioned_counts(self, counts: dict[str, int]) -> None:
        self._version_counts = {os.path.abspath(p): int(c) for p, c in counts.items() if int(c) > 0}
        if self._filtered_entries:
            self.dataChanged.emit(
                self.index(0, 0),
                self.index(len(self._filtered_entries) - 1, 0),
                [ROLE_VERSION_COUNT],
            )

    def set_version_count(self, filepath: str, count: int) -> None:
        if not filepath:
            return
        abs_path = os.path.abspath(filepath)
        c = max(0, int(count))
        if c > 0:
            self._version_counts[abs_path] = c
        else:
            self._version_counts.pop(abs_path, None)
        row = self._path_to_filtered_row.get(abs_path)
        if row is not None:
            idx = self.index(row, 0)
            self.dataChanged.emit(idx, idx, [ROLE_VERSION_COUNT])

    def _apply_filter(self) -> None:
        self.beginResetModel()
        q = self._search_query
        mode = self._filter_mode
        filtered: list[PhotoEntry] = []
        for entry in self._all_entries:
            if mode == "raw" and not entry.is_raw:
                continue
            if mode == "edited" and entry.path not in self._edited_paths:
                continue
            if q and q not in entry.rel_path.lower():
                continue
            filtered.append(entry)
        self._filtered_entries = filtered
        self._path_to_filtered_row = {e.path: i for i, e in enumerate(filtered)}
        self.endResetModel()

    # --- QAbstractListModel Interface ---
    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._filtered_entries)

    def entry_at(self, row: int) -> PhotoEntry | None:
        if 0 <= row < len(self._filtered_entries):
            return self._filtered_entries[row]
        return None

    def row_for_path(self, filepath: str) -> int:
        if not filepath:
            return -1
        return self._path_to_filtered_row.get(os.path.abspath(filepath), -1)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        row = index.row()
        if row < 0 or row >= len(self._filtered_entries):
            return None
        entry = self._filtered_entries[row]

        if role == Qt.ItemDataRole.DisplayRole:
            return entry.filename
        if role == Qt.ItemDataRole.ToolTipRole:
            size_mb = entry.size_bytes / (1024 * 1024)
            kind = f"RAW ({entry.ext})" if entry.is_raw else entry.ext
            edited_tag = " · ✨ Editada en sesión" if entry.path in self._edited_paths else ""
            vc = self._version_counts.get(entry.path, 0)
            ver_tag = f" · 🔖 {vc} vers." if vc > 0 else ""
            return f"{entry.rel_path}\n{kind} · {size_mb:.1f} MB{edited_tag}{ver_tag}"
        if role == ROLE_PATH:
            return entry.path
        if role == ROLE_EXT:
            return entry.ext
        if role == ROLE_IS_RAW:
            return entry.is_raw
        if role == ROLE_IS_EDITED:
            return entry.path in self._edited_paths
        if role == ROLE_REL_PATH:
            return entry.rel_path
        if role == ROLE_SIZE_BYTES:
            return entry.size_bytes
        if role == ROLE_VERSION_COUNT:
            return self._version_counts.get(entry.path, 0)
        if role == Qt.ItemDataRole.DecorationRole:
            pix = self._thumb_cache.get(entry.path)
            if pix is not None:
                return pix
            self._schedule_thumbnail(entry.path, priority=10)
            return None
        return None

    def prefetch_around(self, first_row: int, last_row: int, margin: int = 8) -> None:
        """Schedules lightweight thumbnail prefetching around the visible range."""
        if not self._filtered_entries or self._closing:
            return
        self.set_visible_row_range(first_row, last_row)
        lo = max(0, first_row - margin)
        hi = min(len(self._filtered_entries) - 1, last_row + margin)
        for r in range(lo, hi + 1):
            entry = self._filtered_entries[r]
            if entry.path not in self._thumb_cache:
                prio = 10 if first_row <= r <= last_row else 2
                self._schedule_thumbnail(entry.path, priority=prio)

    def _schedule_thumbnail(self, filepath: str, priority: int = 5) -> None:
        if (
            self._closing
            or filepath in self._thumb_cache
            or filepath in self._in_flight
            or filepath in self._failed_paths
        ):
            return
        self._in_flight.add(filepath)
        worker = _ThumbnailWorker(self, self._generation, filepath, THUMB_DECODE_SIZE)
        self._pool.start(worker, priority)

    def _on_thumbnail_loaded(self, generation: int, filepath: str, qimg) -> None:
        self._in_flight.discard(filepath)
        if self._closing or generation != self._generation:
            return
        if isinstance(qimg, QImage) and not qimg.isNull():
            pix = QPixmap.fromImage(qimg)
            self._thumb_cache.put(filepath, pix)
            row = self._path_to_filtered_row.get(filepath)
            if row is not None:
                idx = self.index(row, 0)
                self.dataChanged.emit(idx, idx, [Qt.ItemDataRole.DecorationRole])
        else:
            self._failed_paths.add(filepath)

    def shutdown(self) -> None:
        """Cancels pending thumbnail jobs and waits briefly for active workers to exit cleanly."""
        self._closing = True
        self._generation += 1
        self._pool.clear()
        self._pool.waitForDone(1500)
        self._in_flight.clear()


class FilmstripItemDelegate(QStyledItemDelegate):
    """Zero-widget QPainter delegate for 60 FPS virtualized dark-studio photo cards."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._font_name = QFont()
        self._font_name.setPointSize(8)
        self._font_badge = QFont()
        self._font_badge.setPointSize(7)
        self._font_badge.setBold(True)

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return CARD_SIZE

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = option.rect.adjusted(4, 4, -4, -4)
        is_selected = bool(option.state & QStyle.StateFlag.State_Selected)
        is_hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)

        # Card surface & border
        if is_selected:
            bg = QColor("#1b2838")
            border = QColor("#2f81f7")
            pen_w = 2.0
        elif is_hovered:
            bg = QColor("#232933")
            border = QColor("#484f58")
            pen_w = 1.0
        else:
            bg = QColor("#181c22")
            border = QColor("#262b33")
            pen_w = 1.0

        painter.setBrush(bg)
        painter.setPen(QPen(border, pen_w))
        painter.drawRoundedRect(rect, 7, 7)

        # Thumbnail matte area
        thumb_rect = QRect(rect.left() + 5, rect.top() + 5, rect.width() - 10, rect.height() - 28)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#0f1216"))
        painter.drawRoundedRect(thumb_rect, 4, 4)

        pix = index.data(Qt.ItemDataRole.DecorationRole)
        if isinstance(pix, QPixmap) and not pix.isNull():
            scaled = pix.scaled(
                thumb_rect.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            dx = thumb_rect.left() + (thumb_rect.width() - scaled.width()) // 2
            dy = thumb_rect.top() + (thumb_rect.height() - scaled.height()) // 2
            painter.drawPixmap(dx, dy, scaled)
        else:
            # Lightweight placeholder text while thumbnail decodes asynchronously
            painter.setPen(QColor("#484f58"))
            painter.setFont(self._font_badge)
            ext_txt = str(index.data(ROLE_EXT) or "IMG")
            painter.drawText(thumb_rect, Qt.AlignmentFlag.AlignCenter, ext_txt)

        # Top-left format pill (RAW highlighted in studio blue)
        ext = str(index.data(ROLE_EXT) or "")
        is_raw = bool(index.data(ROLE_IS_RAW))
        if ext:
            painter.setFont(self._font_badge)
            fm = QFontMetrics(self._font_badge)
            pill_w = fm.horizontalAdvance(ext) + 10
            pill_rect = QRect(thumb_rect.left() + 4, thumb_rect.top() + 4, pill_w, 15)
            painter.setBrush(QColor("#1f3a5f") if is_raw else QColor("#21262d"))
            painter.setPen(QPen(QColor("#388bfd") if is_raw else QColor("#30363d"), 1))
            painter.drawRoundedRect(pill_rect, 3, 3)
            painter.setPen(QColor("#79c0ff") if is_raw else QColor("#8b949e"))
            painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, ext)

        # Top-right edited indicator pill
        if bool(index.data(ROLE_IS_EDITED)):
            badge_rect = QRect(thumb_rect.right() - 20, thumb_rect.top() + 4, 16, 15)
            painter.setBrush(QColor("#163322"))
            painter.setPen(QPen(QColor("#2ea043"), 1))
            painter.drawRoundedRect(badge_rect, 3, 3)
            painter.setPen(QColor("#7ee787"))
            painter.setFont(self._font_badge)
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, "●")

        # Bottom-right saved non-destructive versions badge
        ver_count = int(index.data(ROLE_VERSION_COUNT) or 0)
        if ver_count > 0:
            v_txt = f"★{ver_count}"
            painter.setFont(self._font_badge)
            fm_v = QFontMetrics(self._font_badge)
            vw = fm_v.horizontalAdvance(v_txt) + 8
            v_rect = QRect(thumb_rect.right() - vw - 4, thumb_rect.bottom() - 19, vw, 15)
            painter.setBrush(QColor("#2c2210"))
            painter.setPen(QPen(QColor("#d29922"), 1))
            painter.drawRoundedRect(v_rect, 3, 3)
            painter.setPen(QColor("#f2cc60"))
            painter.drawText(v_rect, Qt.AlignmentFlag.AlignCenter, v_txt)

        # Bottom filename (elided in the middle so camera numbers like DSC05769 stay readable)
        name_rect = QRect(rect.left() + 6, thumb_rect.bottom() + 3, rect.width() - 12, 18)
        painter.setFont(self._font_name)
        painter.setPen(QColor("#f0f6fc") if is_selected else QColor("#b1bac4"))
        fm_name = QFontMetrics(self._font_name)
        name_txt = fm_name.elidedText(
            str(index.data(Qt.ItemDataRole.DisplayRole) or ""),
            Qt.TextElideMode.ElideMiddle,
            name_rect.width(),
        )
        painter.drawText(name_rect, Qt.AlignmentFlag.AlignCenter, name_txt)

        painter.restore()


class _HorizontalFilmstripView(QListView):
    """Horizontal QListView that converts mouse wheel gestures into smooth horizontal scrolling."""

    def wheelEvent(self, event):
        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta != 0:
            hbar = self.horizontalScrollBar()
            hbar.setValue(hbar.value() - int(delta * 0.85))
            event.accept()
            return
        super().wheelEvent(event)


class FolderBrowserDock(QDockWidget):
    """
    Bottom Dark-Studio Filmstrip & Folder Browser Dock:
    - Handles hundreds/thousands of RAW & standard photos with low RAM (virtualized QListView + LRU cache).
    - Fast Prev/Next navigation, instant search, RAW/Edited filters, recursive toggle,
      single-click session open, double-click new tab, and Copy/Paste develop recipes.
    """

    photo_selected = pyqtSignal(str)
    photo_open_in_new_tab = pyqtSignal(str)
    folder_change_requested = pyqtSignal()
    copy_recipe_requested = pyqtSignal()
    paste_recipe_requested = pyqtSignal(str)
    batch_folder_requested = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__("🎞️ Explorador de Carpeta", parent)
        self.setAllowedAreas(
            Qt.DockWidgetArea.BottomDockWidgetArea | Qt.DockWidgetArea.TopDockWidgetArea
        )
        self.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetClosable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
        )
        self.setMinimumHeight(178)
        self.setMaximumHeight(230)

        self._has_copied_recipe = False
        self._pending_nav_path: str | None = None
        self._nav_debounce = QTimer(self)
        self._nav_debounce.setSingleShot(True)
        self._nav_debounce.setInterval(70)
        self._nav_debounce.timeout.connect(self._emit_debounced_selection)

        self.catalog_model = FolderCatalogModel(max_cached_thumbs=320, max_workers=2, parent=self)

        container = QWidget()
        root = QVBoxLayout(container)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(6)

        # --- Compact Top Control Bar ---
        bar = QHBoxLayout()
        bar.setSpacing(6)

        self.folder_lbl = QLabel("Sin carpeta abierta")
        self.folder_lbl.setStyleSheet("color: #e6edf3; font-weight: 600; font-size: 12px;")
        bar.addWidget(self.folder_lbl)

        self.counter_lbl = QLabel("0 fotos")
        self.counter_lbl.setStyleSheet(
            "background: #21262d; color: #8b949e; border: 1px solid #30363d; "
            "border-radius: 10px; padding: 1px 8px; font-size: 11px; font-family: monospace;"
        )
        bar.addWidget(self.counter_lbl)

        self.btn_prev = QPushButton("◀")
        self.btn_prev.setFixedWidth(28)
        self.btn_prev.setToolTip("Foto anterior en la carpeta (Alt+Izquierda)")
        self.btn_prev.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_prev.clicked.connect(self.select_previous)
        bar.addWidget(self.btn_prev)

        self.btn_next = QPushButton("▶")
        self.btn_next.setFixedWidth(28)
        self.btn_next.setToolTip("Foto siguiente en la carpeta (Alt+Derecha)")
        self.btn_next.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_next.clicked.connect(self.select_next)
        bar.addWidget(self.btn_next)

        self.filter_combo = QComboBox()
        self.filter_combo.addItem("Todas", "all")
        self.filter_combo.addItem("Solo RAW", "raw")
        self.filter_combo.addItem("Editadas", "edited")
        self.filter_combo.setToolTip("Filtrar tira de imágenes")
        self.filter_combo.setStyleSheet(
            "QComboBox { background: #181b20; color: #c9d1d9; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 3px 8px; font-size: 11px; }"
        )
        self.filter_combo.currentIndexChanged.connect(self._on_filter_changed)
        bar.addWidget(self.filter_combo)

        self.sort_combo = QComboBox()
        self.sort_combo.addItem("Nombre", "name")
        self.sort_combo.addItem("Recientes", "mtime")
        self.sort_combo.addItem("Tamaño", "size")
        self.sort_combo.setToolTip("Ordenar fotos de la carpeta")
        self.sort_combo.setStyleSheet(
            "QComboBox { background: #181b20; color: #c9d1d9; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 3px 8px; font-size: 11px; }"
        )
        self.sort_combo.currentIndexChanged.connect(self._on_sort_changed)
        bar.addWidget(self.sort_combo)

        self.chk_recursive = QCheckBox("Subcarpetas")
        self.chk_recursive.setStyleSheet("color: #8b949e; font-size: 11px;")
        self.chk_recursive.setToolTip("Incluir fotos dentro de subcarpetas")
        self.chk_recursive.toggled.connect(self._on_recursive_toggled)
        bar.addWidget(self.chk_recursive)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("🔍 Buscar (ej. 5769, ARW)...")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.setMaximumWidth(210)
        self.search_input.setStyleSheet(
            "QLineEdit { background: #141619; color: #e6edf3; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 3px 8px; font-size: 11px; }"
            "QLineEdit:focus { border-color: #388bfd; }"
        )
        self.search_input.textChanged.connect(self._on_search_changed)
        bar.addWidget(self.search_input)

        bar.addStretch()

        self.btn_copy_recipe = QPushButton("📋 Copiar ajustes")
        self.btn_copy_recipe.setToolTip("Copiar los ajustes de revelado y preset de la foto activa")
        self.btn_copy_recipe.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_copy_recipe.clicked.connect(self.copy_recipe_requested.emit)
        bar.addWidget(self.btn_copy_recipe)

        self.btn_paste_recipe = QPushButton("📥 Pegar")
        self.btn_paste_recipe.setEnabled(False)
        self.btn_paste_recipe.setToolTip("Pegar los ajustes copiados en la foto activa")
        self.btn_paste_recipe.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_paste_recipe.clicked.connect(self._emit_paste_for_current)
        bar.addWidget(self.btn_paste_recipe)

        self.btn_new_tab = QPushButton("⧉ Pestaña")
        self.btn_new_tab.setToolTip("Abrir la foto seleccionada en una nueva pestaña independiente")
        self.btn_new_tab.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_new_tab.clicked.connect(self._emit_open_current_in_new_tab)
        bar.addWidget(self.btn_new_tab)

        self.btn_change_folder = QPushButton("📁 Carpeta")
        self.btn_change_folder.setToolTip("Elegir otra carpeta de fotos/RAW")
        self.btn_change_folder.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_change_folder.clicked.connect(self.folder_change_requested.emit)
        bar.addWidget(self.btn_change_folder)

        self.btn_refresh = QPushButton("🔄")
        self.btn_refresh.setFixedWidth(28)
        self.btn_refresh.setToolTip("Recargar lista de archivos de la carpeta")
        self.btn_refresh.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh.clicked.connect(self.refresh_folder)
        bar.addWidget(self.btn_refresh)

        root.addLayout(bar)

        # --- Virtualized Horizontal Filmstrip View ---
        self.list_view = _HorizontalFilmstripView()
        self.list_view.setModel(self.catalog_model)
        self.list_view.setItemDelegate(FilmstripItemDelegate(self.list_view))
        self.list_view.setViewMode(QListView.ViewMode.IconMode)
        self.list_view.setFlow(QListView.Flow.LeftToRight)
        self.list_view.setWrapping(False)
        self.list_view.setResizeMode(QListView.ResizeMode.Adjust)
        self.list_view.setMovement(QListView.Movement.Static)
        self.list_view.setUniformItemSizes(True)
        self.list_view.setLayoutMode(QListView.LayoutMode.Batched)
        self.list_view.setBatchSize(40)
        self.list_view.setGridSize(CARD_SIZE)
        self.list_view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list_view.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.list_view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list_view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.list_view.setMouseTracking(True)
        self.list_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list_view.setStyleSheet(
            "QListView { background-color: #121519; border: 1px solid #262b33; border-radius: 6px; outline: none; }"
            "QScrollBar:horizontal { background: transparent; height: 8px; margin: 2px; }"
            "QScrollBar::handle:horizontal { background: #30363d; min-width: 28px; border-radius: 3px; }"
            "QScrollBar::handle:horizontal:hover { background: #484f58; }"
            "QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }"
        )

        self.list_view.clicked.connect(self._on_item_clicked)
        self.list_view.doubleClicked.connect(self._on_item_double_clicked)
        self.list_view.customContextMenuRequested.connect(self._show_context_menu)
        self.list_view.horizontalScrollBar().valueChanged.connect(self._on_viewport_scrolled)
        self.list_view.selectionModel().currentChanged.connect(self._on_current_index_changed)

        root.addWidget(self.list_view, stretch=1)
        self.setWidget(container)
        self._update_counter()

    # --- Public API ---
    @property
    def current_folder(self) -> str:
        return self.catalog_model.folder_path

    def load_folder(self, folder_path: str, recursive: bool | None = None) -> int:
        if recursive is not None:
            self.chk_recursive.blockSignals(True)
            self.chk_recursive.setChecked(bool(recursive))
            self.chk_recursive.blockSignals(False)

        count = self.catalog_model.load_folder(
            folder_path,
            recursive=self.chk_recursive.isChecked(),
            sort_by=str(self.sort_combo.currentData() or "name"),
        )
        folder_name = os.path.basename(os.path.normpath(folder_path)) or folder_path
        self.folder_lbl.setText(f"📁 {folder_name}")
        self.folder_lbl.setToolTip(os.path.abspath(folder_path))
        self._update_counter()
        self._prefetch_visible()
        return count

    def refresh_folder(self) -> int:
        if not self.current_folder:
            return 0
        active_path = self.selected_path()
        count = self.load_folder(self.current_folder)
        if active_path:
            self.highlight_path(active_path)
        return count

    def selected_path(self) -> str | None:
        idx = self.list_view.currentIndex()
        if idx.isValid():
            return idx.data(ROLE_PATH)
        return None

    def first_path(self) -> str | None:
        entry = self.catalog_model.entry_at(0)
        return entry.path if entry else None

    def highlight_path(self, filepath: str) -> bool:
        """Selects and scrolls to `filepath` in the filmstrip without triggering a reload signal."""
        row = self.catalog_model.row_for_path(filepath)
        if row < 0:
            self._update_counter()
            return False
        idx = self.catalog_model.index(row, 0)
        sel_model = self.list_view.selectionModel()
        sel_model.blockSignals(True)
        self.list_view.setCurrentIndex(idx)
        sel_model.blockSignals(False)
        self.list_view.scrollTo(idx, QAbstractItemView.ScrollHint.EnsureVisible)
        self._update_counter()
        self._prefetch_visible()
        return True

    def select_row(self, row: int, emit_immediately: bool = True) -> str | None:
        count = self.catalog_model.rowCount()
        if count <= 0:
            return None
        target = max(0, min(count - 1, row))
        idx = self.catalog_model.index(target, 0)
        sel_model = self.list_view.selectionModel()
        sel_model.blockSignals(True)
        self.list_view.setCurrentIndex(idx)
        sel_model.blockSignals(False)
        self.list_view.scrollTo(idx, QAbstractItemView.ScrollHint.EnsureVisible)
        self._update_counter()
        self._prefetch_visible()
        path = idx.data(ROLE_PATH)
        if path:
            if emit_immediately:
                self._nav_debounce.stop()
                self._pending_nav_path = None
                self.photo_selected.emit(path)
            else:
                self._pending_nav_path = path
                self._nav_debounce.start()
        return path

    def select_next(self) -> str | None:
        count = self.catalog_model.rowCount()
        if count <= 0:
            return None
        cur = self.list_view.currentIndex().row()
        nxt = 0 if cur < 0 else min(count - 1, cur + 1)
        if cur >= 0 and nxt == cur:
            return self.selected_path()
        return self.select_row(nxt, emit_immediately=True)

    def select_previous(self) -> str | None:
        count = self.catalog_model.rowCount()
        if count <= 0:
            return None
        cur = self.list_view.currentIndex().row()
        prv = 0 if cur <= 0 else cur - 1
        if cur == 0 and prv == cur:
            return self.selected_path()
        return self.select_row(prv, emit_immediately=True)

    def set_photo_edited(self, filepath: str, edited: bool) -> None:
        self.catalog_model.mark_edited(filepath, edited)
        self._update_counter()

    def set_has_copied_recipe(self, has_recipe: bool) -> None:
        self._has_copied_recipe = bool(has_recipe)
        self.btn_paste_recipe.setEnabled(self._has_copied_recipe and self.catalog_model.rowCount() > 0)

    def shutdown(self) -> None:
        self._nav_debounce.stop()
        self.catalog_model.shutdown()

    # --- Internal Slots ---
    def _on_filter_changed(self) -> None:
        mode = str(self.filter_combo.currentData() or "all")
        self.catalog_model.set_filter_mode(mode)
        self._update_counter()
        self._prefetch_visible()

    def _on_sort_changed(self) -> None:
        sort_by = str(self.sort_combo.currentData() or "name")
        active = self.selected_path()
        self.catalog_model.set_sort_by(sort_by)
        if active:
            self.highlight_path(active)
        else:
            self._update_counter()
            self._prefetch_visible()

    def _on_recursive_toggled(self, checked: bool) -> None:
        active = self.selected_path()
        self.catalog_model.set_recursive(checked)
        if active:
            self.highlight_path(active)
        else:
            self._update_counter()
            self._prefetch_visible()

    def _on_search_changed(self, text: str) -> None:
        self.catalog_model.set_search_query(text)
        self._update_counter()
        self._prefetch_visible()

    def _on_item_clicked(self, index: QModelIndex) -> None:
        path = index.data(ROLE_PATH)
        self._update_counter()
        if path:
            self._nav_debounce.stop()
            self._pending_nav_path = None
            self.photo_selected.emit(path)

    def _on_current_index_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        self._update_counter()
        if not current.isValid():
            return
        path = current.data(ROLE_PATH)
        if path:
            self._pending_nav_path = path
            self._nav_debounce.start()

    def _emit_debounced_selection(self) -> None:
        if self._pending_nav_path:
            path = self._pending_nav_path
            self._pending_nav_path = None
            self.photo_selected.emit(path)

    def _on_item_double_clicked(self, index: QModelIndex) -> None:
        self._nav_debounce.stop()
        self._pending_nav_path = None
        path = index.data(ROLE_PATH)
        if path:
            self.photo_open_in_new_tab.emit(path)

    def _emit_open_current_in_new_tab(self) -> None:
        path = self.selected_path()
        if path:
            self.photo_open_in_new_tab.emit(path)

    def _emit_paste_for_current(self) -> None:
        path = self.selected_path() or ""
        self.paste_recipe_requested.emit(path)

    def _show_context_menu(self, pos) -> None:
        idx = self.list_view.indexAt(pos)
        path = idx.data(ROLE_PATH) if idx.isValid() else None

        menu = QMenu(self)
        if path:
            act_open = menu.addAction("Abrir en el editor")
            act_open.triggered.connect(lambda: self.photo_selected.emit(path))

            act_tab = menu.addAction("⧉ Abrir en nueva pestaña")
            act_tab.triggered.connect(lambda: self.photo_open_in_new_tab.emit(path))

            menu.addSeparator()
            act_copy = menu.addAction("📋 Copiar ajustes de la foto activa")
            act_copy.triggered.connect(self.copy_recipe_requested.emit)

            act_paste = menu.addAction("📥 Pegar ajustes a esta foto")
            act_paste.setEnabled(self._has_copied_recipe)
            act_paste.triggered.connect(lambda: self.paste_recipe_requested.emit(path))
            menu.addSeparator()

        if self.current_folder:
            act_batch = menu.addAction("📂 Revelar carpeta en Lote RAW (24 MP)...")
            act_batch.triggered.connect(lambda: self.batch_folder_requested.emit(self.current_folder))

            act_reload = menu.addAction("🔄 Recargar carpeta")
            act_reload.triggered.connect(self.refresh_folder)

        if not menu.isEmpty():
            menu.exec(self.list_view.viewport().mapToGlobal(pos))

    def _on_viewport_scrolled(self) -> None:
        self._prefetch_visible()

    def _prefetch_visible(self) -> None:
        count = self.catalog_model.rowCount()
        if count <= 0:
            return
        vp = self.list_view.viewport().rect()
        left_idx = self.list_view.indexAt(vp.topLeft())
        right_idx = self.list_view.indexAt(vp.topRight())
        first_row = left_idx.row() if left_idx.isValid() else 0
        if right_idx.isValid():
            last_row = right_idx.row()
        else:
            est_visible = max(8, vp.width() // max(1, CARD_SIZE.width()) + 2)
            last_row = min(count - 1, first_row + est_visible)
        self.catalog_model.prefetch_around(first_row, last_row, margin=10)

    def _update_counter(self) -> None:
        shown = self.catalog_model.rowCount()
        total = self.catalog_model.total_count
        raws = self.catalog_model.raw_count
        edited = self.catalog_model.edited_count
        cur_row = self.list_view.currentIndex().row()

        if shown <= 0:
            if total > 0:
                self.counter_lbl.setText(f"0 / {total} (filtro)")
            else:
                self.counter_lbl.setText("0 fotos")
        else:
            pos_txt = f"{cur_row + 1} / {shown}" if cur_row >= 0 else f"{shown}"
            extra = []
            if shown != total:
                extra.append(f"de {total}")
            if raws > 0:
                extra.append(f"{raws} RAW")
            if edited > 0:
                extra.append(f"{edited} edit.")
            suffix = f" · {' · '.join(extra)}" if extra else ""
            self.counter_lbl.setText(f"{pos_txt}{suffix}")

        has_items = shown > 0
        self.btn_prev.setEnabled(has_items and cur_row > 0)
        self.btn_next.setEnabled(has_items and (cur_row < 0 or cur_row < shown - 1))
        self.btn_new_tab.setEnabled(bool(self.selected_path()))
        self.btn_paste_recipe.setEnabled(self._has_copied_recipe and has_items)
