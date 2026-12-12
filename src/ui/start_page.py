"""
Basic Image Editor — Welcome Studio & Library Hub
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

from __future__ import annotations

import logging
import os

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QFont, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

logger = logging.getLogger(__name__)


class StartPageWidget(QWidget):
    """
    Welcome screen with Open File, Open Folder, Drag & Drop, Recent Photos,
    Recent Folders (Routes), Favorites, and Albums backed by `PhotoLibraryStore`.
    """

    file_opened = pyqtSignal(str)
    folder_opened = pyqtSignal(str)
    library_changed = pyqtSignal()

    def __init__(self, recent_files=None, library_store=None):
        super().__init__()
        self.library_store = library_store
        self._fallback_recents = list(recent_files or [])
        self.setAcceptDrops(True)

        main_layout = QVBoxLayout(self)
        main_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_layout.setSpacing(14)
        main_layout.setContentsMargins(24, 18, 24, 18)

        # Logo
        logo_path = os.path.abspath("logo.png")
        if os.path.exists(logo_path):
            logo_lbl = QLabel()
            pixmap = QPixmap(logo_path)
            if pixmap.width() > 130:
                pixmap = pixmap.scaledToWidth(130, Qt.TransformationMode.SmoothTransformation)
            logo_lbl.setPixmap(pixmap)
            logo_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            main_layout.addWidget(logo_lbl)

        # Hero Title
        title_lbl = QLabel("RAW & Preset Studio")
        font = QFont()
        font.setPointSize(21)
        font.setBold(True)
        title_lbl.setFont(font)
        title_lbl.setStyleSheet("color: #f0f3f6; letter-spacing: 0.3px;")
        title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(title_lbl)

        subtitle_lbl = QLabel("Revelado fotográfico 16-bit · Presets HD · Asistente Lumen IA · MCP")
        subtitle_lbl.setStyleSheet("color: #8b949e; font-size: 13px; margin-bottom: 4px;")
        subtitle_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(subtitle_lbl)

        # Open File & Open Folder Buttons
        self.open_btn = QPushButton("  Abrir Foto o RAW")
        self.open_btn.setIcon(QIcon.fromTheme("document-open"))
        self.open_btn.setIconSize(QSize(20, 20))
        self.open_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_btn.setFixedWidth(215)
        self.open_btn.setStyleSheet("""
            QPushButton {
                background-color: #2f81f7;
                color: #ffffff;
                border-radius: 8px;
                padding: 11px 18px;
                font-size: 14px;
                font-weight: 600;
                border: none;
            }
            QPushButton:hover {
                background-color: #388bfd;
            }
        """)
        self.open_btn.clicked.connect(self.on_open_clicked)

        self.open_folder_btn = QPushButton("📁  Abrir Carpeta")
        self.open_folder_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_folder_btn.setFixedWidth(205)
        self.open_folder_btn.setToolTip("Abrir una carpeta completa de fotos/RAW para navegar y revelar")
        self.open_folder_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #e6edf3;
                border-radius: 8px;
                padding: 11px 18px;
                font-size: 14px;
                font-weight: 600;
                border: 1px solid #30363d;
            }
            QPushButton:hover {
                background-color: #2b323b;
                border-color: #58a6ff;
                color: #ffffff;
            }
        """)
        self.open_folder_btn.clicked.connect(self.on_open_folder_clicked)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)
        btn_row.addStretch()
        btn_row.addWidget(self.open_btn)
        btn_row.addWidget(self.open_folder_btn)
        btn_row.addStretch()
        main_layout.addLayout(btn_row)

        hint_lbl = QLabel("o arrastra una carpeta completa o archivos ARW, CR2, NEF, DNG, PNG o JPG aquí")
        hint_lbl.setStyleSheet("color: #6e7681; font-size: 12px;")
        hint_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(hint_lbl)

        # Library Hub Tabs (Últimas Fotos | Últimas Rutas | Favoritas | Álbumes)
        list_style = """
            QListWidget {
                background-color: #161b22;
                border: 1px solid #2d333b;
                border-radius: 8px;
                padding: 4px;
            }
            QListWidget::item {
                padding: 7px 10px;
                color: #c9d1d9;
                border-radius: 5px;
            }
            QListWidget::item:selected {
                background-color: #1f6feb;
                color: #ffffff;
            }
            QListWidget::item:hover {
                background-color: #262c36;
            }
        """

        self.library_tabs = QTabWidget()
        self.library_tabs.setMinimumWidth(620)
        self.library_tabs.setMaximumWidth(860)
        self.library_tabs.setMinimumHeight(260)
        self.library_tabs.setMaximumHeight(340)
        self.library_tabs.setStyleSheet("""
            QTabWidget::pane {
                border: 1px solid #2d333b;
                border-radius: 8px;
                background-color: #1c2026;
                padding: 8px;
            }
            QTabBar::tab {
                background: #161b22;
                color: #8b949e;
                padding: 7px 14px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                margin-right: 4px;
                font-weight: 600;
            }
            QTabBar::tab:selected {
                background: #21262d;
                color: #f0f6fc;
                border-bottom: 2px solid #2f81f7;
            }
        """)

        # Tab 1: Últimas Fotos
        self.recent_list = QListWidget()
        self.recent_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.recent_list.setStyleSheet(list_style)
        self.recent_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.recent_list.customContextMenuRequested.connect(self._on_recent_context_menu)
        self.recent_list.itemClicked.connect(self.on_recent_clicked)
        self.library_tabs.addTab(self.recent_list, "🕒 Últimas Fotos")

        # Tab 2: Últimas Rutas (Carpetas)
        self.recent_folders_list = QListWidget()
        self.recent_folders_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.recent_folders_list.setStyleSheet(list_style)
        self.recent_folders_list.itemClicked.connect(self._on_recent_folder_clicked)
        self.library_tabs.addTab(self.recent_folders_list, "📁 Últimas Rutas")

        # Tab 3: Favoritas
        fav_tab = QWidget()
        fav_layout = QVBoxLayout(fav_tab)
        fav_layout.setContentsMargins(0, 0, 0, 0)
        fav_layout.setSpacing(6)
        self.favorites_list = QListWidget()
        self.favorites_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.favorites_list.setStyleSheet(list_style)
        self.favorites_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.favorites_list.customContextMenuRequested.connect(self._on_favorite_context_menu)
        self.favorites_list.itemClicked.connect(self.on_recent_clicked)
        fav_layout.addWidget(self.favorites_list)
        self.library_tabs.addTab(fav_tab, "★ Favoritas")

        # Tab 4: Álbumes
        albums_tab = QWidget()
        albums_layout = QHBoxLayout(albums_tab)
        albums_layout.setContentsMargins(0, 0, 0, 0)
        albums_layout.setSpacing(10)

        left_col = QVBoxLayout()
        left_btns = QHBoxLayout()
        self.btn_new_album = QPushButton("+ Álbum")
        self.btn_new_album.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_new_album.clicked.connect(self._create_album_dialog)
        self.btn_rename_album = QPushButton("Renombrar")
        self.btn_rename_album.clicked.connect(self._rename_selected_album)
        self.btn_delete_album = QPushButton("Eliminar")
        self.btn_delete_album.clicked.connect(self._delete_selected_album)
        left_btns.addWidget(self.btn_new_album)
        left_btns.addWidget(self.btn_rename_album)
        left_btns.addWidget(self.btn_delete_album)
        left_col.addLayout(left_btns)

        self.albums_list = QListWidget()
        self.albums_list.setStyleSheet(list_style)
        self.albums_list.currentRowChanged.connect(self._on_album_selected)
        left_col.addWidget(self.albums_list)
        albums_layout.addLayout(left_col, 2)

        right_col = QVBoxLayout()
        right_btns = QHBoxLayout()
        self.btn_add_photo_album = QPushButton("+ Añadir Foto...")
        self.btn_add_photo_album.clicked.connect(self._add_photo_to_selected_album)
        self.btn_remove_photo_album = QPushButton("Quitar")
        self.btn_remove_photo_album.clicked.connect(self._remove_photo_from_selected_album)
        right_btns.addWidget(self.btn_add_photo_album)
        right_btns.addWidget(self.btn_remove_photo_album)
        right_btns.addStretch()
        right_col.addLayout(right_btns)

        self.album_photos_list = QListWidget()
        self.album_photos_list.setStyleSheet(list_style)
        self.album_photos_list.itemClicked.connect(self.on_recent_clicked)
        right_col.addWidget(self.album_photos_list)
        albums_layout.addLayout(right_col, 3)

        self.library_tabs.addTab(albums_tab, "📚 Álbumes")

        hub_row = QHBoxLayout()
        hub_row.addStretch()
        hub_row.addWidget(self.library_tabs)
        hub_row.addStretch()
        main_layout.addLayout(hub_row)

        self.refresh_library()

    def set_library_store(self, library_store) -> None:
        self.library_store = library_store
        self.refresh_library()

    def _format_photo_label(self, path: str) -> str:
        name = os.path.basename(path) or path
        folder = os.path.dirname(path)
        tags: list[str] = []
        if self.library_store is not None:
            if self.library_store.is_favorite(path):
                tags.append("★")
            edit_info = self.library_store.get_photo_edit(path)
            if edit_info:
                summary = edit_info.get("summary") or "Editada"
                tags.append(f"✨ {summary}")
        prefix = (" ".join(tags) + "  ") if tags else ""
        return f"{prefix}{name}   —   {folder}" if folder else f"{prefix}{name}"

    def refresh_library(self) -> None:
        # 1. Recent photos
        self.recent_list.clear()
        recent_paths = (
            self.library_store.get_recent_files()
            if self.library_store is not None
            else list(self._fallback_recents)
        )
        for path in recent_paths:
            item = QListWidgetItem(self._format_photo_label(path))
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(path)
            self.recent_list.addItem(item)

        # 2. Recent folders / routes
        self.recent_folders_list.clear()
        if self.library_store is not None:
            for entry in self.library_store.get_recent_folders():
                fpath = entry.get("path") or ""
                cnt = entry.get("photo_count")
                cnt_str = f" ({cnt} fotos)" if cnt is not None else ""
                item = QListWidgetItem(f"📁 {entry.get('name') or os.path.basename(fpath)}{cnt_str}   —   {fpath}")
                item.setData(Qt.ItemDataRole.UserRole, fpath)
                item.setToolTip(fpath)
                self.recent_folders_list.addItem(item)

        # 3. Favorites
        self.favorites_list.clear()
        if self.library_store is not None:
            for path in self.library_store.get_favorites():
                item = QListWidgetItem(self._format_photo_label(path))
                item.setData(Qt.ItemDataRole.UserRole, path)
                item.setToolTip(path)
                self.favorites_list.addItem(item)

        # 4. Albums
        selected_album_id = self._current_album_id()
        self.albums_list.blockSignals(True)
        self.albums_list.clear()
        restore_row = 0
        if self.library_store is not None:
            albums = self.library_store.list_albums()
            for idx, alb in enumerate(albums):
                photos = alb.get("photos") or []
                item = QListWidgetItem(f"📚 {alb.get('name')} ({len(photos)})")
                item.setData(Qt.ItemDataRole.UserRole, alb.get("id"))
                self.albums_list.addItem(item)
                if alb.get("id") == selected_album_id:
                    restore_row = idx
        self.albums_list.blockSignals(False)
        if self.albums_list.count() > 0:
            self.albums_list.setCurrentRow(restore_row)
            self._populate_album_photos(self._current_album_id())
        else:
            self.album_photos_list.clear()

    def _current_album_id(self) -> str | None:
        item = self.albums_list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _on_album_selected(self, row: int) -> None:
        del row
        self._populate_album_photos(self._current_album_id())

    def _populate_album_photos(self, album_id: str | None) -> None:
        self.album_photos_list.clear()
        if not album_id or self.library_store is None:
            return
        alb = self.library_store.get_album(album_id)
        if not alb:
            return
        for path in alb.get("photos") or []:
            item = QListWidgetItem(self._format_photo_label(path))
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(path)
            self.album_photos_list.addItem(item)

    def _create_album_dialog(self) -> None:
        if self.library_store is None:
            return
        name, ok = QInputDialog.getText(self, "Nuevo Álbum", "Nombre del álbum:")
        if ok and name.strip():
            self.library_store.create_album(name.strip())
            self.refresh_library()
            if self.albums_list.count() > 0:
                self.albums_list.setCurrentRow(self.albums_list.count() - 1)
            self.library_changed.emit()

    def _rename_selected_album(self) -> None:
        album_id = self._current_album_id()
        if not album_id or self.library_store is None:
            return
        alb = self.library_store.get_album(album_id)
        if not alb:
            return
        name, ok = QInputDialog.getText(
            self, "Renombrar Álbum", "Nuevo nombre:", text=str(alb.get("name") or "")
        )
        if ok and name.strip():
            self.library_store.rename_album(album_id, name.strip())
            self.refresh_library()
            self.library_changed.emit()

    def _delete_selected_album(self) -> None:
        album_id = self._current_album_id()
        if not album_id or self.library_store is None:
            return
        self.library_store.delete_album(album_id)
        self.refresh_library()
        self.library_changed.emit()

    def _add_photo_to_selected_album(self) -> None:
        album_id = self._current_album_id()
        if not album_id or self.library_store is None:
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Añadir Foto al Álbum",
            "",
            "Fotos e imágenes (*.png *.jpg *.jpeg *.webp *.avif *.tif *.tiff *.arw *.cr2 *.cr3 *.nef *.dng *.raf *.orf)",
        )
        if file_path:
            self.library_store.add_photo_to_album(album_id, file_path)
            self.refresh_library()
            self.library_changed.emit()

    def _remove_photo_from_selected_album(self) -> None:
        album_id = self._current_album_id()
        item = self.album_photos_list.currentItem()
        if not album_id or item is None or self.library_store is None:
            return
        path = item.data(Qt.ItemDataRole.UserRole)
        if path:
            self.library_store.remove_photo_from_album(album_id, path)
            self.refresh_library()
            self.library_changed.emit()

    def _on_recent_context_menu(self, pos) -> None:
        self._show_photo_context_menu(self.recent_list, pos)

    def _on_favorite_context_menu(self, pos) -> None:
        self._show_photo_context_menu(self.favorites_list, pos)

    def _show_photo_context_menu(self, widget: QListWidget, pos) -> None:
        item = widget.itemAt(pos)
        if item is None or self.library_store is None:
            return
        path = item.data(Qt.ItemDataRole.UserRole)
        if not path:
            return
        menu = QMenu(self)
        act_open = menu.addAction("Abrir foto")
        is_fav = self.library_store.is_favorite(path)
        act_fav = menu.addAction("☆ Quitar de Favoritas" if is_fav else "★ Guardar en Favoritas")

        album_menu = menu.addMenu("📚 Añadir a Álbum")
        albums = self.library_store.list_albums()
        album_actions = {}
        for alb in albums:
            a = album_menu.addAction(alb.get("name") or "Álbum")
            album_actions[a] = alb.get("id")
        act_new_album = album_menu.addAction("+ Crear nuevo álbum...")

        act_clear_edit = None
        if self.library_store.has_photo_edit(path):
            menu.addSeparator()
            act_clear_edit = menu.addAction("↺ Olvidar cambios guardados")

        chosen = menu.exec(widget.mapToGlobal(pos))
        if chosen is None:
            return
        if chosen == act_open:
            self.on_recent_clicked(item)
        elif chosen == act_fav:
            self.library_store.toggle_favorite(path)
            self.refresh_library()
            self.library_changed.emit()
        elif chosen == act_new_album:
            name, ok = QInputDialog.getText(self, "Nuevo Álbum", "Nombre del álbum:")
            if ok and name.strip():
                alb = self.library_store.create_album(name.strip(), initial_photos=[path])
                del alb
                self.refresh_library()
                self.library_changed.emit()
        elif chosen in album_actions:
            self.library_store.add_photo_to_album(album_actions[chosen], path)
            self.refresh_library()
            self.library_changed.emit()
        elif act_clear_edit is not None and chosen == act_clear_edit:
            self.library_store.clear_photo_edit(path)
            self.refresh_library()
            self.library_changed.emit()

    def on_open_clicked(self):
        self.file_opened.emit("")

    def on_open_folder_clicked(self):
        self.folder_opened.emit("")

    def _on_recent_folder_clicked(self, item: QListWidgetItem):
        path = item.data(Qt.ItemDataRole.UserRole)
        if not path:
            return
        if os.path.isdir(path):
            self.folder_opened.emit(path)
        else:
            QMessageBox.warning(self, "Carpeta no encontrada", f"La ruta '{path}' ya no existe.")

    def on_recent_clicked(self, item):
        path = item.data(Qt.ItemDataRole.UserRole)
        if path:
            if os.path.exists(path):
                self.file_opened.emit(path)
            else:
                logger.warning("Recent file not found: %s", path)
                QMessageBox.warning(self, "File Not Found", f"The file '{path}' no longer exists.")

    def add_recent(self, path):
        if not path:
            return
        if path in self._fallback_recents:
            self._fallback_recents.remove(path)
        self._fallback_recents.insert(0, path)

        for i in range(self.recent_list.count()):
            item = self.recent_list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == path:
                self.recent_list.takeItem(i)
                break

        item = QListWidgetItem(self._format_photo_label(path))
        item.setData(Qt.ItemDataRole.UserRole, path)
        item.setToolTip(path)
        self.recent_list.insertItem(0, item)

    # Drag & Drop
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            local_path = url.toLocalFile()
            if not local_path:
                continue
            if os.path.isdir(local_path):
                self.folder_opened.emit(local_path)
            else:
                self.file_opened.emit(local_path)
