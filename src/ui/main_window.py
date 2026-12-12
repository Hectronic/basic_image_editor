"""
Basic Image Editor
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

from PyQt6.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QToolBar,
    QToolButton,
    QMenu,
    QFileDialog,
    QLabel,
    QSlider,
    QPushButton,
    QDockWidget,
    QMessageBox,
    QListWidget,
    QListWidgetItem,
    QAbstractItemView,
    QApplication,
    QTabWidget,
    QScrollArea,
    QTabBar,
    QFrame,
    QInputDialog,
    QComboBox,
    QCheckBox,
)
from PyQt6.QtCore import Qt, QSize, QTimer
from PyQt6.QtGui import QAction, QActionGroup, QIcon, QPalette, QColor, QFont

from src.processing.chat_feedback_store import PreferenceDatasetStore
from src.processing.export_formats import (
    QUICK_EXPORT_FORMAT_KEYS,
    ensure_extension_for_format,
    get_export_format,
    resolve_format_from_path,
)
from src.processing.library_store import PhotoLibraryStore
from src.processing.photo_versions import PhotoVersionStore
from src.processing.preset_engine import (
    PRESET_CATEGORY_ICONS,
    PRESET_DEFINITIONS,
    get_preset_variants,
    get_presets_by_category,
)
from src.processing.preset_recommender import PresetPrefsStore
from src.ui.editor_tab import EditorTab
from src.ui.start_page import StartPageWidget
from src.ui.preset_gallery_dock import PresetGalleryDock
from src.ui.preset_browser_dialog import PresetBrowserDialog
from src.ui.assistant_dock import FloatingAssistantMascot, RevealAssistantDock
from src.ui.batch_dialog import BatchRevealDialog
from src.ui.export_dialog import (
    AIInpaintWorker,
    ExportImageWorker,
    ExportOptionsDialog,
    ExportProgressDialog,
)
from src.ui.filmstrip_dock import FolderBrowserDock

import os
import logging

logger = logging.getLogger(__name__)


class ImageEditorApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Basic Image Editor — RAW & Preset Studio")

        logo_path = os.path.abspath("logo.png")
        if os.path.exists(logo_path):
            self.setWindowIcon(QIcon(logo_path))

        self.resize(1380, 880)
        self.setDockOptions(
            QMainWindow.DockOption.AllowTabbedDocks
            | QMainWindow.DockOption.AnimatedDocks
        )
        self.setTabPosition(
            Qt.DockWidgetArea.LeftDockWidgetArea, QTabWidget.TabPosition.North
        )

        self._updating_history_ui = False
        self._slider_value_labels: dict[QSlider, tuple[QLabel, callable]] = {}
        self._pending_slider_desc = "Ajuste de Revelado"
        self._slider_commit_timer = QTimer(self)
        self._slider_commit_timer.setSingleShot(True)
        self._slider_commit_timer.setInterval(350)
        self._slider_commit_timer.timeout.connect(self._commit_pending_slider_change)

        # Lightweight folder browsing session state (single reusable tab + ~1KB per-photo recipes)
        self._folder_session_tab: EditorTab | None = None
        self._folder_edit_recipes: dict[str, dict] = {}
        self._copied_develop_recipe: dict | None = None
        self.version_store = PhotoVersionStore()
        self.library_store = PhotoLibraryStore()
        self.preference_store = PreferenceDatasetStore()
        self.preset_prefs = PresetPrefsStore()
        self._active_export_worker: ExportImageWorker | None = None
        self._last_export_format: str = "jpeg"
        self._last_export_quality: int = 96
        self._auto_save_version_on_export: bool = True
        self._guide_mode: str = "thirds"
        self._show_center_lines: bool = True
        self._pin_straighten_guides: bool = False
        self._crop_aspect_ratio: float | None = None
        self._crop_aspect_label: str = "Libre"
        self._straighten_axis_mode: str = "STRAIGHTEN_H"
        self._guide_menu_actions: dict[str, QAction] = {}
        self._menu_center_guides_act: QAction | None = None
        self._menu_pin_guides_act: QAction | None = None
        self._mcp_controller = None
        self._mcp_server = None
        self._mcp_port: int = 8765
        self._filters_menu: QMenu | None = None
        self._recents_menu: QMenu | None = None
        self._recent_folders_menu: QMenu | None = None
        self.setAcceptDrops(True)

        # Central Tabs
        self.tabs = QTabWidget()
        self.tabs.setTabsClosable(True)
        self.tabs.setDocumentMode(True)
        self.tabs.tabCloseRequested.connect(self.close_tab)
        self.tabs.currentChanged.connect(self.on_tab_changed)
        self.tabs.setStyleSheet(
            """
            QTabWidget::pane { border: 0; background: #141619; }
            QTabBar { background: #181b20; }
            QTabBar::tab {
                background: #181b20;
                color: #8b949e;
                padding: 8px 18px;
                margin-right: 1px;
                border-bottom: 2px solid transparent;
                font-size: 12px;
            }
            QTabBar::tab:selected {
                background: #141619;
                color: #f0f3f6;
                font-weight: 600;
                border-bottom: 2px solid #2f81f7;
            }
            QTabBar::tab:hover:!selected {
                background: #1f242c;
                color: #c9d1d9;
            }
            """
        )
        self.setCentralWidget(self.tabs)

        # Actions References (to enable/disable)
        self.actions = {}

        # Setup UI & Styling
        self.recent_files = self.load_recents()
        self.setup_ui()
        self.setup_styling()

        # Open Start Page
        self.open_start_page()

        logger.info("Application started, main window initialized.")

    def _add_toolbar_menu_button(
        self,
        toolbar: QToolBar,
        text: str,
        menu: QMenu,
        default_action: QAction | None = None,
        tooltip: str = "",
        popup_mode: QToolButton.ToolButtonPopupMode = QToolButton.ToolButtonPopupMode.MenuButtonPopup,
    ) -> QToolButton:
        """Creates a consistent grouped toolbar button backed by a shared QMenu."""
        btn = QToolButton(self)
        btn.setMenu(menu)
        btn.setPopupMode(popup_mode)
        btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        if default_action is not None:
            btn.setDefaultAction(default_action)
        else:
            btn.setText(text)
        if tooltip:
            btn.setToolTip(tooltip)
        toolbar.addWidget(btn)
        return btn

    def setup_ui(self):
        # =====================================================================
        # 1. Shared Studio Actions (single source of truth for Menus + Toolbars)
        # =====================================================================
        # --- Domain 1: Archivo ---
        self.open_act = QAction(QIcon.fromTheme("document-open"), "Abrir", self)
        self.open_act.setShortcut("Ctrl+O")
        self.open_act.setToolTip("Abrir imagen o archivo RAW (Ctrl+O)")
        self.open_act.triggered.connect(self.open_image_dialog)

        open_folder_act = QAction("📁 Abrir Carpeta...", self)
        open_folder_act.setShortcut("Ctrl+Shift+O")
        open_folder_act.setToolTip("Abrir carpeta completa de fotos/RAW para navegar y revelar (Ctrl+Shift+O)")
        open_folder_act.triggered.connect(self.open_folder_dialog)
        self.open_folder_act = open_folder_act

        save_act = QAction(QIcon.fromTheme("document-save"), "Exportar HD...", self)
        save_act.setShortcut("Ctrl+S")
        save_act.setToolTip("Exportar imagen a resolución nativa en 15 formatos y guardar versión (Ctrl+S)")
        save_act.triggered.connect(lambda _ch=False: self.save_image())
        self.actions["save"] = save_act

        save_version_act = QAction("🔖 Guardar Versión (sin exportar)", self)
        save_version_act.setShortcut("Ctrl+Shift+S")
        save_version_act.setToolTip("Guardar versión no destructiva (preset, ajustes y recorte) sin exportar archivo (Ctrl+Shift+S)")
        save_version_act.triggered.connect(self.save_current_photo_version)
        self.actions["save_version"] = save_version_act

        toggle_fav_act = QAction("☆ Favorita", self)
        toggle_fav_act.setCheckable(True)
        toggle_fav_act.setShortcut("Ctrl+D")
        toggle_fav_act.setToolTip("Marcar o desmarcar la foto activa como favorita (Ctrl+D)")
        toggle_fav_act.triggered.connect(self.toggle_current_favorite)
        self.actions["toggle_favorite"] = toggle_fav_act

        add_album_act = QAction("📚 Añadir a Álbum...", self)
        add_album_act.setToolTip("Añadir la foto activa a un álbum o crear uno nuevo")
        add_album_act.triggered.connect(self.add_current_to_album)
        self.actions["add_to_album"] = add_album_act

        batch_act = QAction("📂 Revelado en Lote RAW...", self)
        batch_act.setToolTip("Revelar sesión o lote de fotos RAW 24MP en paralelo (mismo motor que el CLI)")
        batch_act.triggered.connect(self.open_batch_dialog)
        self.batch_act = batch_act

        # --- Domain 2: Edición ---
        undo_act = QAction(QIcon.fromTheme("edit-undo"), "Deshacer", self)
        undo_act.setShortcut("Ctrl+Z")
        undo_act.setToolTip("Deshacer último cambio (Ctrl+Z)")
        undo_act.triggered.connect(self.undo_action)
        undo_act.setEnabled(False)
        self.actions["undo"] = undo_act

        redo_act = QAction(QIcon.fromTheme("edit-redo"), "Rehacer", self)
        redo_act.setShortcut("Ctrl+Shift+Z")
        redo_act.setToolTip("Rehacer cambio (Ctrl+Shift+Z)")
        redo_act.triggered.connect(self.redo_action)
        redo_act.setEnabled(False)
        self.actions["redo"] = redo_act

        copy_recipe_act = QAction("📋 Copiar ajustes de revelado", self)
        copy_recipe_act.setShortcut("Ctrl+Shift+C")
        copy_recipe_act.setToolTip("Copiar preset y ajustes de revelado de la foto actual (Ctrl+Shift+C)")
        copy_recipe_act.triggered.connect(self.copy_active_develop_recipe)
        self.actions["copy_recipe"] = copy_recipe_act

        paste_recipe_act = QAction("📥 Pegar ajustes de revelado", self)
        paste_recipe_act.setShortcut("Ctrl+Shift+V")
        paste_recipe_act.setToolTip("Pegar ajustes de revelado copiados en la foto actual (Ctrl+Shift+V)")
        paste_recipe_act.triggered.connect(lambda: self.paste_develop_recipe())
        self.actions["paste_recipe"] = paste_recipe_act

        reset_all_act = QAction("↺ Reiniciar todos los ajustes", self)
        reset_all_act.setToolTip("Restablecer todos los parámetros, enderezado y filtro al estado base")
        reset_all_act.triggered.connect(self.reset_adjustments)
        self.actions["reset_all"] = reset_all_act

        # --- Domain 3: Geometría (Recorte, Enderezado, Transformar, Guías) ---
        self.crop_act = QAction(QIcon.fromTheme("crop"), "✂️ Recortar", self)
        self.crop_act.setCheckable(True)
        self.crop_act.setToolTip("Recorte interactivo con proporciones (Libre, 1:1, 4:3, 4:5, 3:2, 16:9) y guías")
        self.crop_act.triggered.connect(self.toggle_crop)
        self.actions["crop"] = self.crop_act

        insta_crop_act = QAction("📐 Recorte inteligente 1:1 directo", self)
        insta_crop_act.setToolTip("Aplicar encuadre cuadrado inteligente 1:1 automático")
        insta_crop_act.triggered.connect(self.trigger_smart_crop_1x1)
        self.actions["insta_1x1"] = insta_crop_act

        self.straighten_tool_act = QAction("📏 Enderezar", self)
        self.straighten_tool_act.setCheckable(True)
        self.straighten_tool_act.setToolTip(
            "Abrir barra de enderezado (Auto inteligente, trazar eje horizontal/vertical y ajuste fino)"
        )
        self.straighten_tool_act.triggered.connect(self.toggle_straighten_mode)
        self.actions["straighten_tool"] = self.straighten_tool_act

        straighten_act = QAction("✨ Auto-Enderezar inteligente", self)
        straighten_act.setToolTip("Detectar horizonte y verticales con compensación de perspectiva (LSD + Lanczos4)")
        straighten_act.triggered.connect(lambda: self.trigger_auto_straighten("auto"))
        self.actions["auto_straighten"] = straighten_act

        straighten_auto_h_act = QAction("✨ Auto-Enderezar (solo horizontes)", self)
        straighten_auto_h_act.triggered.connect(lambda: self.trigger_auto_straighten("horizontal"))
        self.actions["auto_straighten_h"] = straighten_auto_h_act

        straighten_auto_v_act = QAction("✨ Auto-Enderezar (solo verticales)", self)
        straighten_auto_v_act.triggered.connect(lambda: self.trigger_auto_straighten("vertical"))
        self.actions["auto_straighten_v"] = straighten_auto_v_act

        straighten_h_act = QAction("➖ Trazar eje horizontal", self)
        straighten_h_act.setToolTip("Trazar una línea sobre el horizonte o línea horizontal para nivelarla a 0°")
        straighten_h_act.triggered.connect(lambda: self.activate_straighten_axis_tool("STRAIGHTEN_H"))
        self.actions["straighten_h"] = straighten_h_act

        straighten_v_act = QAction("┃ Trazar eje vertical", self)
        straighten_v_act.setToolTip("Trazar una línea sobre un edificio, columna o vertical para alinearla a 90°")
        straighten_v_act.triggered.connect(lambda: self.activate_straighten_axis_tool("STRAIGHTEN_V"))
        self.actions["straighten_v"] = straighten_v_act

        straighten_axis_auto_act = QAction("⚖️ Trazar eje inteligente (Auto H/V)", self)
        straighten_axis_auto_act.setToolTip("Traza cualquier línea horizontal o vertical y nivela automáticamente al eje más cercano")
        straighten_axis_auto_act.triggered.connect(lambda: self.activate_straighten_axis_tool("STRAIGHTEN_AUTO"))
        self.actions["straighten_auto"] = straighten_axis_auto_act

        straighten_reset_act = QAction("↺ Restablecer ángulo a 0.0°", self)
        straighten_reset_act.triggered.connect(self.reset_straighten_angle)
        self.actions["straighten_reset"] = straighten_reset_act

        rot_left_act = QAction(QIcon.fromTheme("object-rotate-left"), "⟲ Rotar 90° izquierda", self)
        rot_left_act.setToolTip("Rotar 90° a la izquierda")
        rot_left_act.triggered.connect(lambda: self.rotate_image(90))
        self.actions["rotate_left"] = rot_left_act

        rot_right_act = QAction(QIcon.fromTheme("object-rotate-right"), "⟳ Rotar 90° derecha", self)
        rot_right_act.setToolTip("Rotar 90° a la derecha")
        rot_right_act.triggered.connect(lambda: self.rotate_image(-90))
        self.actions["rotate_right"] = rot_right_act

        rot_180_act = QAction("↻ Rotar 180°", self)
        rot_180_act.setToolTip("Rotar 180°")
        rot_180_act.triggered.connect(lambda: self.rotate_image(180))
        self.actions["rotate_180"] = rot_180_act

        flip_h_act = QAction(QIcon.fromTheme("object-flip-horizontal"), "⇆ Voltear horizontal", self)
        flip_h_act.setToolTip("Voltear horizontalmente")
        flip_h_act.triggered.connect(lambda: self.flip_image(True))
        self.actions["flip_h"] = flip_h_act

        flip_v_act = QAction(QIcon.fromTheme("object-flip-vertical"), "⇅ Voltear vertical", self)
        flip_v_act.setToolTip("Voltear verticalmente")
        flip_v_act.triggered.connect(lambda: self.flip_image(False))
        self.actions["flip_v"] = flip_v_act

        # --- Domain 4: Filtros & Explorador ---
        self.preset_browser_act = QAction("🗂️ Explorador Visual de Presets...", self)
        self.preset_browser_act.setShortcut("Ctrl+P")
        self.preset_browser_act.setToolTip(
            "Explorar visualmente todos los presets, subvariantes, etiquetas y favoritos (Ctrl+P)"
        )
        self.preset_browser_act.triggered.connect(self.open_preset_browser)
        self.actions["preset_browser"] = self.preset_browser_act

        # --- Domain 5: Herramientas IA ---
        auto_reveal_act = QAction("✨ Auto-Revelar", self)
        auto_reveal_act.setShortcut("Ctrl+R")
        auto_reveal_act.setToolTip("Auto-Revelar foto con asistente inteligente (Ctrl+R)")
        auto_reveal_act.triggered.connect(lambda: self.trigger_auto_develop(True))
        self.actions["auto_reveal"] = auto_reveal_act

        self.ai_erase_act = QAction("🪄 Borrar IA", self)
        self.ai_erase_act.setCheckable(True)
        self.ai_erase_act.setChecked(False)
        self.ai_erase_act.setShortcut("Ctrl+E")
        self.ai_erase_act.setToolTip(
            "Seleccionar zonas con pincel o rectángulo para borrar y rellenar por contexto 100% local con LaMa IA (Ctrl+E)"
        )
        self.ai_erase_act.toggled.connect(self.toggle_ai_erase)
        self.actions["ai_erase"] = self.ai_erase_act

        rembg_act = QAction("✂️ Eliminar fondo con IA", self)
        rembg_act.setToolTip("Eliminar fondo de la imagen con IA local")
        rembg_act.triggered.connect(self.remove_background)
        self.actions["rembg"] = rembg_act

        clean_ai_act = QAction("🛡️ Limpiar marcas IA / C2PA", self)
        clean_ai_act.setToolTip("Eliminar marcas de agua IA / C2PA y artefactos de alta frecuencia")
        clean_ai_act.triggered.connect(self.trigger_clean_ai_watermark)
        self.actions["clean_ai"] = clean_ai_act

        chat_ia_act = QAction("💬 Chat IA local (Lumen)", self)
        chat_ia_act.setShortcut("Ctrl+Shift+I")
        chat_ia_act.setToolTip("Abrir y enfocar el Chat IA local integrado (Ctrl+Shift+I, sin Ollama)")
        chat_ia_act.triggered.connect(self.open_ai_chat)
        self.actions["chat_ia"] = chat_ia_act

        mcp_toggle_act = QAction("🌐 Activar Servidor MCP", self)
        mcp_toggle_act.setCheckable(True)
        mcp_toggle_act.setToolTip("Activar/detener servidor MCP local (127.0.0.1) para controlar el editor desde una IA externa")
        mcp_toggle_act.triggered.connect(self.toggle_mcp_server)
        self.actions["mcp_toggle"] = mcp_toggle_act

        mcp_config_act = QAction("⚙️ Configurar MCP (IA Externa)...", self)
        mcp_config_act.setToolTip("Ver estado, puerto y configuración JSON del servidor MCP")
        mcp_config_act.triggered.connect(self.open_mcp_dialog)
        self.actions["mcp_config"] = mcp_config_act

        # --- Domain 6: Vista, Navegación y Anotación ---
        zoom_in_act = QAction(QIcon.fromTheme("zoom-in"), "+", self)
        zoom_in_act.setShortcut("Ctrl++")
        zoom_in_act.setToolTip("Acercar vista (Ctrl++)")
        zoom_in_act.triggered.connect(lambda: self.zoom(1.1))
        self.actions["zoom_in"] = zoom_in_act

        zoom_out_act = QAction(QIcon.fromTheme("zoom-out"), "−", self)
        zoom_out_act.setShortcut("Ctrl+-")
        zoom_out_act.setToolTip("Alejar vista (Ctrl+-)")
        zoom_out_act.triggered.connect(lambda: self.zoom(0.9))
        self.actions["zoom_out"] = zoom_out_act

        zoom_reset_act = QAction("⊞ Ajustar a ventana (100%)", self)
        zoom_reset_act.setShortcut("Ctrl+0")
        zoom_reset_act.setToolTip("Restablecer zoom y encuadre de vista (Ctrl+0)")
        zoom_reset_act.triggered.connect(self.reset_zoom)
        self.actions["zoom_reset"] = zoom_reset_act

        self.toggle_folder_dock_act = QAction("🎞️ Tira", self)
        self.toggle_folder_dock_act.setCheckable(True)
        self.toggle_folder_dock_act.setChecked(False)
        self.toggle_folder_dock_act.setShortcut("Ctrl+B")
        self.toggle_folder_dock_act.setToolTip("Mostrar u ocultar el explorador de carpeta (Ctrl+B)")
        self.toggle_folder_dock_act.toggled.connect(self._on_toggle_folder_dock)

        self.prev_folder_photo_act = QAction("◀ Foto anterior de la carpeta", self)
        self.prev_folder_photo_act.setShortcut("Alt+Left")
        self.prev_folder_photo_act.triggered.connect(self.navigate_previous_folder_photo)
        self.addAction(self.prev_folder_photo_act)

        self.next_folder_photo_act = QAction("▶ Foto siguiente de la carpeta", self)
        self.next_folder_photo_act.setShortcut("Alt+Right")
        self.next_folder_photo_act.triggered.connect(self.navigate_next_folder_photo)
        self.addAction(self.next_folder_photo_act)

        self.toggle_draw_toolbar_act = QAction("✏️ Anotar", self)
        self.toggle_draw_toolbar_act.setCheckable(True)
        self.toggle_draw_toolbar_act.setChecked(False)
        self.toggle_draw_toolbar_act.setToolTip("Mostrar u ocultar barra de dibujo y anotación vectorial")
        self.toggle_draw_toolbar_act.toggled.connect(self._on_toggle_draw_toolbar)
        self.actions["toggle_annotate"] = self.toggle_draw_toolbar_act

        # =====================================================================
        # 2. Shared Grouped Submenus (used identically by MenuBar & Main Toolbar)
        # =====================================================================
        # File Open & Save menus
        self._open_menu = QMenu("Abrir", self)
        self._open_menu.addAction(self.open_act)
        self._open_menu.addAction(self.open_folder_act)
        self._open_menu.addSeparator()
        self._open_menu.addAction(self.batch_act)

        self._quick_export_menu = QMenu("📤 Exportar rápido como...", self)
        for q_key in QUICK_EXPORT_FORMAT_KEYS:
            fmt = get_export_format(q_key)
            act_q = QAction(f"{fmt['label']} ({fmt['ext']})", self)
            act_q.setToolTip(fmt["description"])
            act_q.triggered.connect(lambda _ch=False, fk=fmt["key"]: self.save_image(initial_format=fk))
            self._quick_export_menu.addAction(act_q)
            self.actions[f"export_fmt_{fmt['key']}"] = act_q

        self._save_menu = QMenu("Guardar", self)
        self._save_menu.addAction(save_act)
        self._save_menu.addMenu(self._quick_export_menu)
        self._save_menu.addSeparator()
        self._save_menu.addAction(save_version_act)

        # Crop submenu
        self._crop_menu = QMenu("✂️ Recortar", self)
        self._crop_menu.addAction(self.crop_act)
        self._crop_menu.addSeparator()
        for c_label, c_ratio in (
            ("Libre", None),
            ("1:1 (Cuadrado)", 1.0),
            ("4:3 (Clásico)", 4.0 / 3.0),
            ("4:5 (Instagram)", 4.0 / 5.0),
            ("3:2 (35mm)", 3.0 / 2.0),
            ("16:9 (Panorámico)", 16.0 / 9.0),
        ):
            short_lbl = c_label.split(" ", 1)[0]
            act_r = QAction(f"Proporción {c_label}", self)
            act_r.triggered.connect(
                lambda _ch=False, r=c_ratio, lbl=short_lbl: self.select_crop_aspect_ratio(r, lbl)
            )
            self._crop_menu.addAction(act_r)
            self.actions[f"crop_ratio_{short_lbl}"] = act_r
        self._crop_menu.addSeparator()
        self._crop_menu.addAction(insta_crop_act)

        # Straighten submenu
        self._straighten_menu = QMenu("📏 Enderezar", self)
        self._straighten_menu.addAction(self.straighten_tool_act)
        self._straighten_menu.addSeparator()
        self._straighten_menu.addAction(straighten_act)
        self._straighten_menu.addAction(straighten_auto_h_act)
        self._straighten_menu.addAction(straighten_auto_v_act)
        self._straighten_menu.addSeparator()
        self._straighten_menu.addAction(straighten_h_act)
        self._straighten_menu.addAction(straighten_v_act)
        self._straighten_menu.addAction(straighten_axis_auto_act)
        self._straighten_menu.addSeparator()
        self._straighten_menu.addAction(straighten_reset_act)

        # Transform submenu
        self._transform_menu = QMenu("⟳ Transformar", self)
        self._transform_menu.addAction(rot_left_act)
        self._transform_menu.addAction(rot_right_act)
        self._transform_menu.addAction(rot_180_act)
        self._transform_menu.addSeparator()
        self._transform_menu.addAction(flip_h_act)
        self._transform_menu.addAction(flip_v_act)

        # Composition Guides submenu (shared by Geometría, Vista & Toolbar)
        self._guides_menu = QMenu("📐 Guías de Composición", self)
        guide_group = QActionGroup(self)
        guide_group.setExclusive(True)
        for g_label, g_key in (
            ("Regla de Tercios (3×3)", "thirds"),
            ("Cuadrícula de Nivel (6×6)", "grid"),
            ("Proporción Áurea (Φ)", "golden"),
            ("Diagonales", "diagonals"),
            ("Sin guías", "none"),
        ):
            g_act = QAction(g_label, self)
            g_act.setCheckable(True)
            g_act.setChecked(g_key == self._guide_mode)
            g_act.triggered.connect(lambda _ch=False, m=g_key: self.set_composition_guide_mode(m))
            guide_group.addAction(g_act)
            self._guides_menu.addAction(g_act)
            self._guide_menu_actions[g_key] = g_act
        self._guides_menu.addSeparator()
        self._menu_center_guides_act = QAction("✚ Mostrar líneas de centro", self)
        self._menu_center_guides_act.setCheckable(True)
        self._menu_center_guides_act.setChecked(self._show_center_lines)
        self._menu_center_guides_act.toggled.connect(self.set_show_center_guides)
        self._guides_menu.addAction(self._menu_center_guides_act)

        self._menu_pin_guides_act = QAction("📌 Fijar guías visibles en el lienzo", self)
        self._menu_pin_guides_act.setCheckable(True)
        self._menu_pin_guides_act.setChecked(self._pin_straighten_guides)
        self._menu_pin_guides_act.toggled.connect(self._on_pin_straighten_guides_toggled)
        self._guides_menu.addAction(self._menu_pin_guides_act)

        # AI Tools submenu
        self._ai_menu = QMenu("🤖 Herramientas IA", self)
        self._ai_menu.addAction(auto_reveal_act)
        self._ai_menu.addSeparator()
        self._ai_menu.addAction(self.ai_erase_act)
        self._ai_menu.addAction(rembg_act)
        self._ai_menu.addAction(clean_ai_act)
        self._ai_menu.addSeparator()
        self._ai_menu.addAction(chat_ia_act)
        self._ai_menu.addSeparator()
        self._ai_menu.addAction(mcp_toggle_act)
        self._ai_menu.addAction(mcp_config_act)

        # =====================================================================
        # 3. Unified 6-Domain Application Menu Bar
        # =====================================================================
        menubar = self.menuBar()
        menubar.setNativeMenuBar(False)

        # Menu 1: Archivo
        file_menu = menubar.addMenu("&Archivo")
        file_menu.addAction(self.open_act)
        file_menu.addAction(self.open_folder_act)
        self._recents_menu = file_menu.addMenu("🕒 Recientes")
        self._rebuild_recents_menu()
        self._recent_folders_menu = file_menu.addMenu("📁 Carpetas recientes")
        self._rebuild_recent_folders_menu()
        file_menu.addSeparator()
        file_menu.addAction(save_act)
        file_menu.addMenu(self._quick_export_menu)
        file_menu.addAction(save_version_act)
        file_menu.addSeparator()
        file_menu.addAction(toggle_fav_act)
        file_menu.addAction(add_album_act)
        file_menu.addSeparator()
        file_menu.addAction(self.batch_act)

        # Menu 2: Edición
        edit_menu = menubar.addMenu("&Edición")
        edit_menu.addAction(undo_act)
        edit_menu.addAction(redo_act)
        edit_menu.addSeparator()
        edit_menu.addAction(copy_recipe_act)
        edit_menu.addAction(paste_recipe_act)
        edit_menu.addSeparator()
        edit_menu.addAction(reset_all_act)

        # Menu 3: Geometría
        geom_menu = menubar.addMenu("&Geometría")
        geom_menu.addMenu(self._crop_menu)
        geom_menu.addMenu(self._straighten_menu)
        geom_menu.addMenu(self._transform_menu)
        geom_menu.addSeparator()
        geom_menu.addMenu(self._guides_menu)

        # Menu 4: Filtros (categorías sincronizadas con Galería, Lote y CLI)
        self._filters_menu = menubar.addMenu("&Filtros")
        self.rebuild_filters_menu()

        # Menu 5: IA
        ia_menu = menubar.addMenu("&IA")
        ia_menu.addAction(auto_reveal_act)
        ia_menu.addSeparator()
        ia_menu.addAction(self.ai_erase_act)
        ia_menu.addAction(rembg_act)
        ia_menu.addAction(clean_ai_act)
        ia_menu.addSeparator()
        ia_menu.addAction(chat_ia_act)
        ia_menu.addSeparator()
        ia_menu.addAction(mcp_toggle_act)
        ia_menu.addAction(mcp_config_act)

        # Menu 6: Vista
        self._view_menu = menubar.addMenu("&Vista")
        self._view_menu.addAction(zoom_in_act)
        self._view_menu.addAction(zoom_out_act)
        self._view_menu.addAction(zoom_reset_act)
        self._view_menu.addSeparator()
        self._panels_menu = self._view_menu.addMenu("🪟 Paneles")
        self._panels_menu.addAction(self.toggle_folder_dock_act)
        self._view_menu.addSeparator()
        self._view_menu.addMenu(self._guides_menu)
        self._view_menu.addAction(self.toggle_draw_toolbar_act)
        self._view_menu.addSeparator()
        self._view_menu.addAction(self.prev_folder_photo_act)
        self._view_menu.addAction(self.next_folder_photo_act)

        # =====================================================================
        # 4. Decluttered, Logically Grouped Main Toolbar (same 6-domain rhythm)
        # =====================================================================
        toolbar = QToolBar("Main Toolbar")
        toolbar.setMovable(False)
        toolbar.setIconSize(QSize(18, 18))
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)
        self.main_toolbar = toolbar

        # Group 1: Archivo
        self._btn_tb_open = self._add_toolbar_menu_button(
            toolbar,
            "Abrir",
            self._open_menu,
            default_action=self.open_act,
            tooltip="Abrir foto/RAW (clic) o carpeta/lote (menú ▾)",
        )
        self._btn_tb_save = self._add_toolbar_menu_button(
            toolbar,
            "Guardar",
            self._save_menu,
            default_action=save_act,
            tooltip="Exportar imagen HD (clic) o guardar versión sin exportar (menú ▾)",
        )

        toolbar.addSeparator()

        # Group 2: Edición (compact icons)
        toolbar.addAction(undo_act)
        toolbar.addAction(redo_act)

        toolbar.addSeparator()

        # Group 3: Geometría (Recortar ▾ | Enderezar ▾ | Transformar ▾)
        self._btn_tb_crop = self._add_toolbar_menu_button(
            toolbar,
            "✂️ Recortar",
            self._crop_menu,
            default_action=self.crop_act,
            tooltip="Recorte interactivo (clic) o elegir proporción directa (menú ▾)",
        )
        self._btn_tb_straighten = self._add_toolbar_menu_button(
            toolbar,
            "📏 Enderezar",
            self._straighten_menu,
            default_action=self.straighten_tool_act,
            tooltip="Herramientas de enderezado: Auto inteligente, eje horizontal y eje vertical (menú ▾)",
        )
        self._btn_tb_transform = self._add_toolbar_menu_button(
            toolbar,
            "⟳ Transformar",
            self._transform_menu,
            default_action=None,
            tooltip="Rotar 90°/180° y voltear horizontal/vertical",
            popup_mode=QToolButton.ToolButtonPopupMode.InstantPopup,
        )

        toolbar.addSeparator()
        toolbar.addAction(toggle_fav_act)
        toolbar.addAction(add_album_act)

        # Group 4 & 5: Revelado & IA
        toolbar.addAction(auto_reveal_act)
        toolbar.addAction(self.ai_erase_act)
        self._btn_tb_ai = self._add_toolbar_menu_button(
            toolbar,
            "🤖 IA",
            self._ai_menu,
            default_action=None,
            tooltip="Herramientas de IA locales: Chat Lumen, Borrar IA, Eliminar Fondo y Limpiar marcas IA",
            popup_mode=QToolButton.ToolButtonPopupMode.InstantPopup,
        )

        toolbar.addSeparator()

        # Group 6: Vista, Guías & Anotación
        toolbar.addAction(zoom_out_act)
        toolbar.addAction(zoom_in_act)
        self._btn_tb_guides = self._add_toolbar_menu_button(
            toolbar,
            "📐 Guías",
            self._guides_menu,
            default_action=None,
            tooltip="Configurar líneas guía de composición (Tercios, 6×6, Áurea, Diagonales, Centro)",
            popup_mode=QToolButton.ToolButtonPopupMode.InstantPopup,
        )
        toolbar.addAction(self.toggle_draw_toolbar_act)
        toolbar.addAction(self.toggle_folder_dock_act)

        # --- Secondary Drawing Toolbar (Hidden by default until user clicks '✏️ Anotar') ---
        self.addToolBarBreak(Qt.ToolBarArea.TopToolBarArea)
        draw_toolbar = QToolBar("Drawing Toolbar")
        draw_toolbar.setMovable(False)
        draw_toolbar.setIconSize(QSize(18, 18))
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, draw_toolbar)
        draw_toolbar.setVisible(False)
        self.draw_toolbar = draw_toolbar

        self.select_act = QAction(QIcon.fromTheme("input-mouse"), "Seleccionar", self)
        self.select_act.setCheckable(True)
        self.select_act.setChecked(True)
        self.select_act.triggered.connect(lambda: self.set_draw_mode("SELECT_SHAPE"))
        draw_toolbar.addAction(self.select_act)
        self.actions["draw_select"] = self.select_act

        self.draw_pen_act = QAction(QIcon.fromTheme("draw-freehand"), "Trazo", self)
        self.draw_pen_act.setCheckable(True)
        self.draw_pen_act.triggered.connect(lambda: self.set_draw_mode("DRAW_PEN"))
        draw_toolbar.addAction(self.draw_pen_act)
        self.actions["draw_pen"] = self.draw_pen_act

        self.draw_eraser_act = QAction(QIcon.fromTheme("draw-eraser"), "Borrador", self)
        if self.draw_eraser_act.icon().isNull():
            self.draw_eraser_act.setIcon(QIcon.fromTheme("edit-clear"))
        self.draw_eraser_act.setCheckable(True)
        self.draw_eraser_act.triggered.connect(lambda: self.set_draw_mode("DRAW_ERASER"))
        draw_toolbar.addAction(self.draw_eraser_act)
        self.actions["draw_eraser"] = self.draw_eraser_act

        draw_toolbar.addSeparator()

        self.draw_line_act = QAction(QIcon.fromTheme("draw-line"), "Línea", self)
        self.draw_line_act.setCheckable(True)
        self.draw_line_act.triggered.connect(lambda: self.set_draw_mode("DRAW_LINE"))
        draw_toolbar.addAction(self.draw_line_act)
        self.actions["draw_line"] = self.draw_line_act

        self.draw_arrow_act = QAction(QIcon.fromTheme("draw-arrow"), "Flecha", self)
        self.draw_arrow_act.setCheckable(True)
        self.draw_arrow_act.triggered.connect(lambda: self.set_draw_mode("DRAW_ARROW"))
        draw_toolbar.addAction(self.draw_arrow_act)
        self.actions["draw_arrow"] = self.draw_arrow_act

        self.draw_rect_act = QAction(QIcon.fromTheme("draw-rectangle"), "Rectángulo", self)
        self.draw_rect_act.setCheckable(True)
        self.draw_rect_act.triggered.connect(lambda: self.set_draw_mode("DRAW_RECT"))
        draw_toolbar.addAction(self.draw_rect_act)
        self.actions["draw_rect"] = self.draw_rect_act

        self.draw_ellipse_act = QAction(QIcon.fromTheme("draw-ellipse"), "Elipse", self)
        self.draw_ellipse_act.setCheckable(True)
        self.draw_ellipse_act.triggered.connect(lambda: self.set_draw_mode("DRAW_ELLIPSE"))
        draw_toolbar.addAction(self.draw_ellipse_act)
        self.actions["draw_ellipse"] = self.draw_ellipse_act

        self.draw_text_act = QAction(QIcon.fromTheme("draw-text"), "Texto", self)
        self.draw_text_act.setCheckable(True)
        self.draw_text_act.triggered.connect(lambda: self.set_draw_mode("DRAW_TEXT"))
        draw_toolbar.addAction(self.draw_text_act)
        self.actions["draw_text"] = self.draw_text_act

        draw_toolbar.addSeparator()

        self.color_btn = QPushButton()
        self.color_btn.setFixedSize(22, 22)
        self.color_btn.setToolTip("Color de anotación")
        self.color_btn.setStyleSheet("background-color: #ff4d4f; border: 1px solid #484f58; border-radius: 4px;")
        self.color_btn.clicked.connect(self.choose_color)
        draw_toolbar.addWidget(self.color_btn)
        self.current_color = QColor(255, 77, 79)

        width_lbl = QLabel(" Grosor: ")
        width_lbl.setStyleSheet("color: #8b949e; font-size: 11px; margin-left: 6px;")
        draw_toolbar.addWidget(width_lbl)

        self.width_slider = QSlider(Qt.Orientation.Horizontal)
        self.width_slider.setRange(1, 20)
        self.width_slider.setValue(3)
        self.width_slider.setFixedWidth(84)
        self.width_slider.valueChanged.connect(self.width_changed)
        draw_toolbar.addWidget(self.width_slider)
        self.current_width = 3

        # --- Contextual AI Erase Toolbar (Hidden by default until '🪄 Borrar IA' is active) ---
        self.addToolBarBreak(Qt.ToolBarArea.TopToolBarArea)
        ai_erase_tb = QToolBar("AI Erase Toolbar")
        ai_erase_tb.setMovable(False)
        ai_erase_tb.setIconSize(QSize(18, 18))
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, ai_erase_tb)
        ai_erase_tb.setVisible(False)
        self.ai_erase_toolbar = ai_erase_tb

        self.btn_ai_brush = QPushButton("🖌️ Pincel")
        self.btn_ai_brush.setCheckable(True)
        self.btn_ai_brush.setChecked(True)
        self.btn_ai_brush.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ai_brush.setToolTip("Pintar a mano alzada las zonas a eliminar (clic derecho deshace trazo)")
        self.btn_ai_brush.clicked.connect(lambda: self._set_ai_erase_tool("brush"))
        ai_erase_tb.addWidget(self.btn_ai_brush)

        self.btn_ai_rect = QPushButton("▭ Rectángulo")
        self.btn_ai_rect.setCheckable(True)
        self.btn_ai_rect.setChecked(False)
        self.btn_ai_rect.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ai_rect.setToolTip("Arrastrar una caja rectangular sobre el objeto a eliminar (o Shift+arrastrar)")
        self.btn_ai_rect.clicked.connect(lambda: self._set_ai_erase_tool("rect"))
        ai_erase_tb.addWidget(self.btn_ai_rect)

        brush_lbl = QLabel("  Radio: ")
        brush_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        ai_erase_tb.addWidget(brush_lbl)

        self.ai_brush_slider = QSlider(Qt.Orientation.Horizontal)
        self.ai_brush_slider.setRange(6, 150)
        self.ai_brush_slider.setValue(28)
        self.ai_brush_slider.setFixedWidth(110)
        self.ai_brush_slider.setToolTip("Tamaño del pincel de borrado IA (atajos: [ y ])")
        self.ai_brush_slider.valueChanged.connect(self._on_ai_brush_radius_changed)
        ai_erase_tb.addWidget(self.ai_brush_slider)

        self.ai_brush_val_lbl = QLabel(" 28 px ")
        self.ai_brush_val_lbl.setStyleSheet("color: #c9d1d9; font-size: 11px; font-family: monospace; min-width: 44px;")
        ai_erase_tb.addWidget(self.ai_brush_val_lbl)

        ai_erase_tb.addSeparator()

        self.btn_ai_erase_apply = QPushButton("✨ Rellenar con IA")
        self.btn_ai_erase_apply.setEnabled(False)
        self.btn_ai_erase_apply.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ai_erase_apply.setToolTip("Borrar y rellenar por contexto las zonas marcadas con LaMa ONNX 100% local (Enter)")
        self.btn_ai_erase_apply.setStyleSheet(
            "QPushButton { background-color: #2f81f7; color: #ffffff; font-weight: 600; "
            "border: none; border-radius: 6px; padding: 5px 12px; font-size: 12px; }"
            "QPushButton:hover:enabled { background-color: #388bfd; }"
            "QPushButton:disabled { background-color: #21262d; color: #6e7681; }"
        )
        self.btn_ai_erase_apply.clicked.connect(self.apply_ai_erase_current_tab)
        ai_erase_tb.addWidget(self.btn_ai_erase_apply)

        self.btn_ai_erase_clear = QPushButton("🧹 Limpiar")
        self.btn_ai_erase_clear.setEnabled(False)
        self.btn_ai_erase_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ai_erase_clear.setToolTip("Borrar la máscara pintada actual sin salir de la herramienta")
        self.btn_ai_erase_clear.clicked.connect(self._clear_ai_erase_mask)
        ai_erase_tb.addWidget(self.btn_ai_erase_clear)

        btn_ai_erase_close = QPushButton("✕")
        btn_ai_erase_close.setFixedWidth(28)
        btn_ai_erase_close.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_ai_erase_close.setToolTip("Salir del modo Borrar IA (Esc)")
        btn_ai_erase_close.clicked.connect(lambda: self.ai_erase_act.setChecked(False))
        ai_erase_tb.addWidget(btn_ai_erase_close)

        ai_hint = QLabel("  Pinta las zonas a borrar y pulsa Enter · Clic der. deshace trazo · LaMa 100% local")
        ai_hint.setStyleSheet("color: #6e7681; font-size: 11px;")
        ai_erase_tb.addWidget(ai_hint)

        # --- Contextual Crop & Composition Guides Toolbar (Hidden until 'Recortar' is active) ---
        self.addToolBarBreak(Qt.ToolBarArea.TopToolBarArea)
        crop_tb = QToolBar("Crop Toolbar")
        crop_tb.setMovable(False)
        crop_tb.setIconSize(QSize(18, 18))
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, crop_tb)
        crop_tb.setVisible(False)
        self.crop_toolbar = crop_tb

        ratio_lbl = QLabel(" Proporción: ")
        ratio_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        crop_tb.addWidget(ratio_lbl)

        self._crop_ratio_buttons: dict[str, QPushButton] = {}
        ratio_presets = [
            ("Libre", None),
            ("1:1", 1.0),
            ("4:3", 4.0 / 3.0),
            ("4:5", 4.0 / 5.0),
            ("3:2", 3.0 / 2.0),
            ("16:9", 16.0 / 9.0),
        ]
        for label, ratio_val in ratio_presets:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setChecked(label == "Libre")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(
                f"Encuadre interactivo {label}: arrastra la caja para elegir qué queda dentro o fuera"
            )
            btn.setStyleSheet(
                "QPushButton { background: #181b20; color: #c9d1d9; border: 1px solid #2d333b; "
                "border-radius: 5px; padding: 3px 8px; font-size: 11px; }"
                "QPushButton:hover { border-color: #58a6ff; color: #ffffff; }"
                "QPushButton:checked { background: #1f3a5f; color: #79c0ff; border-color: #388bfd; font-weight: 600; }"
            )
            btn.clicked.connect(lambda _ch=False, r=ratio_val, lbl=label: self.select_crop_aspect_ratio(r, lbl))
            crop_tb.addWidget(btn)
            self._crop_ratio_buttons[label] = btn

        self.btn_flip_crop_ratio = QPushButton("⇄ Invertir")
        self.btn_flip_crop_ratio.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_flip_crop_ratio.setToolTip("Invertir orientación horizontal/vertical de la proporción (ej. 4:3 ↔ 3:4, 16:9 ↔ 9:16)")
        self.btn_flip_crop_ratio.clicked.connect(self.flip_crop_aspect_orientation)
        crop_tb.addWidget(self.btn_flip_crop_ratio)

        self.btn_crop_auto_center = QPushButton("✨ Auto-centrar")
        self.btn_crop_auto_center.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_crop_auto_center.setToolTip("Centrar automáticamente el recorte sobre el sujeto principal (ajustable antes de aplicar)")
        self.btn_crop_auto_center.clicked.connect(self.auto_center_crop_selection)
        crop_tb.addWidget(self.btn_crop_auto_center)

        crop_tb.addSeparator()

        guide_lbl = QLabel(" Guías: ")
        guide_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        crop_tb.addWidget(guide_lbl)

        self.crop_guide_combo = QComboBox()
        for g_label, g_key in (
            ("Tercios (3×3)", "thirds"),
            ("Cuadrícula (6×6)", "grid"),
            ("Proporción Áurea", "golden"),
            ("Diagonales", "diagonals"),
            ("Sin guías", "none"),
        ):
            self.crop_guide_combo.addItem(g_label, g_key)
        self.crop_guide_combo.setToolTip("Elegir el patrón de líneas guía de composición")
        self.crop_guide_combo.setStyleSheet(
            "QComboBox { background: #181b20; color: #c9d1d9; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 3px 8px; font-size: 11px; }"
        )
        self.crop_guide_combo.currentIndexChanged.connect(
            lambda: self.set_composition_guide_mode(str(self.crop_guide_combo.currentData() or "thirds"))
        )
        crop_tb.addWidget(self.crop_guide_combo)

        self.chk_crop_center = QCheckBox("✚ Centro")
        self.chk_crop_center.setChecked(True)
        self.chk_crop_center.setStyleSheet("color: #c9d1d9; font-size: 11px; margin-left: 4px;")
        self.chk_crop_center.setToolTip("Mostrar líneas horizontal y vertical de centro exacto")
        self.chk_crop_center.toggled.connect(self.set_show_center_guides)
        crop_tb.addWidget(self.chk_crop_center)

        crop_tb.addSeparator()

        self.btn_crop_apply = QPushButton("✓ Aplicar")
        self.btn_crop_apply.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_crop_apply.setToolTip("Confirmar el recorte actual (Enter o doble clic)")
        self.btn_crop_apply.setStyleSheet(
            "QPushButton { background-color: #2f81f7; color: #ffffff; font-weight: 600; "
            "border: none; border-radius: 6px; padding: 4px 12px; font-size: 12px; }"
            "QPushButton:hover { background-color: #388bfd; }"
        )
        self.btn_crop_apply.clicked.connect(self.apply_crop_current_tab)
        crop_tb.addWidget(self.btn_crop_apply)

        self.btn_crop_cancel = QPushButton("✕")
        self.btn_crop_cancel.setFixedWidth(28)
        self.btn_crop_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_crop_cancel.setToolTip("Cancelar recorte (Esc)")
        self.btn_crop_cancel.clicked.connect(self._cancel_crop_mode)
        crop_tb.addWidget(self.btn_crop_cancel)

        # --- Contextual Straighten Studio Toolbar (Hidden until '📏 Enderezar' is active) ---
        self.addToolBarBreak(Qt.ToolBarArea.TopToolBarArea)
        st_tb = QToolBar("Straighten Toolbar")
        st_tb.setMovable(False)
        st_tb.setIconSize(QSize(18, 18))
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, st_tb)
        st_tb.setVisible(False)
        self.straighten_toolbar = st_tb

        self.btn_st_auto = QPushButton("✨ Auto")
        self.btn_st_auto.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_st_auto.setToolTip("Detectar horizonte/verticales con compensación de perspectiva y enderezar automáticamente")
        self.btn_st_auto.setStyleSheet(
            "QPushButton { background-color: #2f81f7; color: #ffffff; font-weight: 600; "
            "border: none; border-radius: 6px; padding: 4px 10px; font-size: 11px; }"
            "QPushButton:hover { background-color: #388bfd; }"
        )
        self.btn_st_auto.clicked.connect(lambda: self.trigger_auto_straighten("auto"))
        st_tb.addWidget(self.btn_st_auto)

        st_tb.addSeparator()

        st_axis_style = (
            "QPushButton { background: #181b20; color: #c9d1d9; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 3px 9px; font-size: 11px; }"
            "QPushButton:hover { border-color: #58a6ff; color: #ffffff; }"
            "QPushButton:checked { background: #1f3a5f; color: #79c0ff; border-color: #388bfd; font-weight: 600; }"
        )
        self._straighten_axis_buttons: dict[str, QPushButton] = {}
        for mode_key, btn_txt, tip in (
            ("STRAIGHTEN_H", "➖ Eje Horiz.", "Arrastra sobre una línea horizontal (horizonte, mesa, techo) para nivelarla a 0°"),
            ("STRAIGHTEN_V", "┃ Eje Vert.", "Arrastra sobre una línea vertical (edificio, columna, poste) para alinearla a 90°"),
            ("STRAIGHTEN_AUTO", "⚖️ Eje Auto", "Arrastra sobre cualquier línea horizontal o vertical y nivela automáticamente"),
        ):
            b = QPushButton(btn_txt)
            b.setCheckable(True)
            b.setChecked(mode_key == self._straighten_axis_mode)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setToolTip(tip)
            b.setStyleSheet(st_axis_style)
            b.clicked.connect(lambda _ch=False, mk=mode_key: self.activate_straighten_axis_tool(mk))
            st_tb.addWidget(b)
            self._straighten_axis_buttons[mode_key] = b

        st_tb.addSeparator()

        nudge_style = (
            "QPushButton { background: #181b20; color: #c9d1d9; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 3px 6px; font-size: 11px; }"
            "QPushButton:hover { border-color: #58a6ff; color: #ffffff; }"
        )
        for lbl, delta in (("−0.5°", -0.5), ("−0.1°", -0.1)):
            nb = QPushButton(lbl)
            nb.setCursor(Qt.CursorShape.PointingHandCursor)
            nb.setStyleSheet(nudge_style)
            nb.setToolTip(f"Ajustar ángulo {lbl}")
            nb.clicked.connect(lambda _ch=False, d=delta: self.nudge_straighten(d))
            st_tb.addWidget(nb)

        self.lbl_st_angle = QLabel(" 0.0° ")
        self.lbl_st_angle.setStyleSheet(
            "color: #f0f3f6; font-size: 11px; font-family: monospace; font-weight: 600; "
            "background: #21262d; border: 1px solid #30363d; border-radius: 5px; padding: 3px 8px; min-width: 52px;"
        )
        self.lbl_st_angle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        st_tb.addWidget(self.lbl_st_angle)

        for lbl, delta in (("+0.1°", 0.1), ("+0.5°", 0.5)):
            nb = QPushButton(lbl)
            nb.setCursor(Qt.CursorShape.PointingHandCursor)
            nb.setStyleSheet(nudge_style)
            nb.setToolTip(f"Ajustar ángulo {lbl}")
            nb.clicked.connect(lambda _ch=False, d=delta: self.nudge_straighten(d))
            st_tb.addWidget(nb)

        self.btn_st_reset = QPushButton("↺ 0°")
        self.btn_st_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_st_reset.setStyleSheet(nudge_style)
        self.btn_st_reset.setToolTip("Restablecer ángulo de enderezado a 0.0°")
        self.btn_st_reset.clicked.connect(self.reset_straighten_angle)
        st_tb.addWidget(self.btn_st_reset)

        st_tb.addSeparator()

        st_guide_lbl = QLabel(" Guías: ")
        st_guide_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        st_tb.addWidget(st_guide_lbl)

        self.straighten_bar_guide_combo = QComboBox()
        for g_label, g_key in (
            ("Tercios (3×3)", "thirds"),
            ("Cuadrícula (6×6)", "grid"),
            ("Proporción Áurea", "golden"),
            ("Diagonales", "diagonals"),
            ("Sin guías", "none"),
        ):
            self.straighten_bar_guide_combo.addItem(g_label, g_key)
        self.straighten_bar_guide_combo.setStyleSheet(
            "QComboBox { background: #181b20; color: #c9d1d9; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 3px 8px; font-size: 11px; }"
        )
        self.straighten_bar_guide_combo.currentIndexChanged.connect(
            lambda: self.set_composition_guide_mode(str(self.straighten_bar_guide_combo.currentData() or "thirds"))
        )
        st_tb.addWidget(self.straighten_bar_guide_combo)

        self.chk_straighten_bar_center = QCheckBox("✚ Centro")
        self.chk_straighten_bar_center.setChecked(True)
        self.chk_straighten_bar_center.setStyleSheet("color: #c9d1d9; font-size: 11px; margin-left: 4px;")
        self.chk_straighten_bar_center.toggled.connect(self.set_show_center_guides)
        st_tb.addWidget(self.chk_straighten_bar_center)

        self.btn_st_close = QPushButton("✕")
        self.btn_st_close.setFixedWidth(28)
        self.btn_st_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_st_close.setToolTip("Cerrar herramientas de enderezado (Esc)")
        self.btn_st_close.clicked.connect(self._cancel_straighten_mode)
        st_tb.addWidget(self.btn_st_close)

        # --- Left Dock: Presets & Subvariantes (full dedicated height) ---
        self.preset_dock = PresetGalleryDock(self, prefs_store=self.preset_prefs)
        self.preset_dock.preset_selected.connect(self.on_preset_selected)
        self.preset_dock.intensity_changed.connect(self.on_preset_intensity_changed)
        self.preset_dock.intensity_committed.connect(self.on_preset_intensity_committed)
        self.preset_dock.explorer_requested.connect(self.open_preset_browser)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.preset_dock)

        # --- Floating Character Companion ("Lumen") & Floating Chat Overlay ---
        self.assistant_dock = RevealAssistantDock(self)
        self.assistant_dock.set_state_provider(self.get_active_photo_state)
        self.assistant_dock.auto_develop_requested.connect(self.trigger_auto_develop)
        self.assistant_dock.recommended_preset_requested.connect(self.on_recommended_preset_clicked)
        self.assistant_dock.smart_crop_1x1_requested.connect(self.trigger_smart_crop_1x1)
        self.assistant_dock.clean_ai_watermark_requested.connect(self.trigger_clean_ai_watermark)
        self.assistant_dock.chat_command_executed.connect(self.on_chat_command_executed)

        self.assistant_mascot = FloatingAssistantMascot(self)
        self.assistant_mascot.clicked.connect(self.toggle_ai_chat)
        self.assistant_mascot.position_changed.connect(self._reposition_floating_chat)
        self.assistant_mascot.reset_corner_requested.connect(self._reposition_floating_assistant)
        self.assistant_mascot.quick_action_requested.connect(self._on_mascot_quick_action)
        self.assistant_dock.visibilityChanged.connect(self._on_assistant_chat_visibility_changed)
        self.assistant_dock.chat_busy_changed.connect(
            lambda busy: self.assistant_mascot.set_mood("thinking" if busy else "idle")
        )
        self.assistant_dock.chat_command_executed.connect(self._on_mascot_command_feedback)

        # Expose panel toggles cleanly inside Vista -> Paneles submenu
        self._panels_menu.addAction(self.preset_dock.toggleViewAction())
        self._panels_menu.addAction(self.assistant_dock.toggleViewAction())

        # --- Bottom Dock: Virtualized High-Capacity Folder / RAW Filmstrip Browser ---
        self.folder_dock = FolderBrowserDock(self)
        self.folder_dock.photo_selected.connect(self.open_folder_photo)
        self.folder_dock.photo_open_in_new_tab.connect(self.open_folder_photo_in_new_tab)
        self.folder_dock.folder_change_requested.connect(self.open_folder_dialog)
        self.folder_dock.copy_recipe_requested.connect(self.copy_active_develop_recipe)
        self.folder_dock.paste_recipe_requested.connect(self.paste_develop_recipe)
        self.folder_dock.batch_folder_requested.connect(self.open_batch_dialog_for_folder)
        self.folder_dock.visibilityChanged.connect(self._on_folder_dock_visibility_changed)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.folder_dock)
        self.folder_dock.setVisible(False)

        # --- Right Sidebar: Interactive History & Parametric Reveal ---
        dock = QDockWidget("Revelado && Historial", self)
        dock.setMinimumWidth(295)
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetFloatable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
        )
        dock.setAllowedAreas(
            Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea
        )

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sidebar = QWidget()
        scroll.setWidget(sidebar)
        dock.setWidget(scroll)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self.dock = dock
        self._panels_menu.addAction(dock.toggleViewAction())

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        # --- Interactive History Card ---
        hist_header = QHBoxLayout()
        history_lbl = QLabel("Historial")
        history_lbl.setStyleSheet("font-weight: 600; font-size: 13px; color: #f0f3f6;")
        hist_header.addWidget(history_lbl)
        hist_header.addStretch()

        self.reset_btn = QPushButton("Reiniciar")
        self.reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_btn.setToolTip("Restablecer todos los parámetros y presets al estado base")
        self.reset_btn.setStyleSheet(
            "QPushButton { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; "
            "border-radius: 5px; padding: 3px 10px; font-size: 11px; }"
            "QPushButton:hover { background: #292f38; border-color: #8b949e; }"
        )
        self.reset_btn.clicked.connect(self.reset_adjustments)
        hist_header.addWidget(self.reset_btn)
        layout.addLayout(hist_header)

        hist_hint = QLabel("Selecciona cualquier estado para volver a ese punto")
        hist_hint.setStyleSheet("color: #6e7681; font-size: 11px;")
        layout.addWidget(hist_hint)

        self.history_list = QListWidget()
        self.history_list.setMinimumHeight(135)
        self.history_list.setMaximumHeight(195)
        self.history_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.history_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.history_list.setCursor(Qt.CursorShape.PointingHandCursor)
        self.history_list.setStyleSheet(
            """
            QListWidget {
                background-color: #16191e;
                border: 1px solid #262b33;
                border-radius: 8px;
                padding: 4px;
                outline: none;
            }
            QListWidget::item {
                padding: 6px 8px;
                border-radius: 5px;
                color: #c9d1d9;
                font-size: 12px;
            }
            QListWidget::item:hover {
                background-color: #21262d;
            }
            QListWidget::item:selected {
                background-color: #1f2d3d;
                color: #ffffff;
                border: 1px solid #388bfd;
            }
            """
        )
        self.history_list.currentRowChanged.connect(self.on_history_row_selected)
        self.history_list.itemClicked.connect(self._on_history_item_clicked)
        layout.addWidget(self.history_list)

        # --- Non-Destructive Photo Versions Card (without exporting JPG) ---
        ver_header = QHBoxLayout()
        ver_lbl = QLabel("🔖 Versiones Guardadas")
        ver_lbl.setStyleSheet("font-weight: 600; font-size: 13px; color: #f0f3f6;")
        ver_header.addWidget(ver_lbl)
        ver_header.addStretch()

        self.btn_save_version = QPushButton("+ Guardar")
        self.btn_save_version.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save_version.setToolTip("Guardar el revelado, preset y recorte actual como versión sin exportar (Ctrl+Shift+S)")
        self.btn_save_version.setStyleSheet(
            "QPushButton { background: #1f3a5f; color: #79c0ff; border: 1px solid #388bfd; "
            "border-radius: 5px; padding: 3px 9px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background: #264875; color: #ffffff; }"
        )
        self.btn_save_version.clicked.connect(self.save_current_photo_version)
        ver_header.addWidget(self.btn_save_version)

        self.btn_delete_version = QPushButton("🗑️")
        self.btn_delete_version.setFixedWidth(26)
        self.btn_delete_version.setEnabled(False)
        self.btn_delete_version.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_delete_version.setToolTip("Eliminar la versión seleccionada")
        self.btn_delete_version.setStyleSheet(
            "QPushButton { background: #21262d; color: #8b949e; border: 1px solid #30363d; "
            "border-radius: 5px; padding: 3px 4px; font-size: 11px; }"
            "QPushButton:hover:enabled { color: #f85149; border-color: #f85149; }"
            "QPushButton:disabled { color: #484f58; }"
        )
        self.btn_delete_version.clicked.connect(self.delete_selected_photo_version)
        ver_header.addWidget(self.btn_delete_version)
        layout.addLayout(ver_header)

        self.versions_list = QListWidget()
        self.versions_list.setMinimumHeight(76)
        self.versions_list.setMaximumHeight(130)
        self.versions_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.versions_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.versions_list.setCursor(Qt.CursorShape.PointingHandCursor)
        self.versions_list.setStyleSheet(
            """
            QListWidget {
                background-color: #16191e;
                border: 1px solid #262b33;
                border-radius: 8px;
                padding: 4px;
                outline: none;
            }
            QListWidget::item {
                padding: 5px 8px;
                border-radius: 5px;
                color: #c9d1d9;
                font-size: 11px;
            }
            QListWidget::item:hover {
                background-color: #21262d;
            }
            QListWidget::item:selected {
                background-color: #2c2210;
                color: #f2cc60;
                border: 1px solid #d29922;
            }
            """
        )
        self.versions_list.itemClicked.connect(self._on_version_item_clicked)
        self.versions_list.currentRowChanged.connect(
            lambda r: self.btn_delete_version.setEnabled(r >= 0)
        )
        layout.addWidget(self.versions_list)

        # Subtle section divider
        div1 = QFrame()
        div1.setFrameShape(QFrame.Shape.HLine)
        div1.setStyleSheet("color: #262b33; background-color: #262b33; max-height: 1px; border: none;")
        layout.addWidget(div1)

        # --- RAW / Reveal Parametric Sliders (grouped cleanly in logical collapsible sections) ---
        reveal_lbl = QLabel("Revelado Fotográfico")
        reveal_lbl.setStyleSheet("font-weight: 600; font-size: 13px; color: #f0f3f6; margin-top: 2px;")
        layout.addWidget(reveal_lbl)

        # Group A: Luz y Tono
        self.btn_sec_tone, self.sec_tone_container, tone_layout = self._create_collapsible_section(
            layout, "Luz y Tono", expanded=True
        )
        self.sl_ev = self.create_reveal_slider(
            tone_layout, "Exposición", -1.5, 1.5, 0.0, fmt=lambda v: f"{v:+.2f} EV"
        )
        self.sl_shadows = self.create_reveal_slider(
            tone_layout, "Sombras", -1.0, 1.0, 0.0, fmt=lambda v: f"{int(round(v * 100)):+d}%"
        )
        self.sl_highlights = self.create_reveal_slider(
            tone_layout, "Altas Luces", -1.0, 1.0, 0.0, fmt=lambda v: f"{int(round(v * 100)):+d}%"
        )

        # Group B: Color
        self.btn_sec_color, self.sec_color_container, color_layout = self._create_collapsible_section(
            layout, "Color", expanded=True
        )
        self.sl_wb_temp = self.create_reveal_slider(
            color_layout, "Temperatura WB", -1.0, 1.0, 0.0, fmt=lambda v: f"{int(round(v * 100)):+d}%"
        )
        self.sl_vibrance = self.create_reveal_slider(
            color_layout, "Intensidad Color", -0.5, 1.0, 0.0, fmt=lambda v: f"{int(round(v * 100)):+d}%"
        )

        # Group C: Detalle y Atmósfera
        self.btn_sec_detail, self.sec_detail_container, detail_layout = self._create_collapsible_section(
            layout, "Detalle y Atmósfera", expanded=True
        )
        self.sl_clarity = self.create_reveal_slider(
            detail_layout, "Claridad", 0.0, 1.0, 0.0, fmt=lambda v: f"{int(round(v * 100))}%"
        )
        self.sl_dehaze = self.create_reveal_slider(
            detail_layout, "Antineblina", 0.0, 1.0, 0.0, fmt=lambda v: f"{int(round(v * 100))}%"
        )
        self.sl_denoise = self.create_reveal_slider(
            detail_layout, "Reducción de Ruido", 0.0, 1.0, 0.0, fmt=lambda v: f"{int(round(v * 100))}%"
        )
        self.sl_sharpen = self.create_reveal_slider(
            detail_layout, "Nitidez HD", 0.0, 1.0, 0.0, fmt=lambda v: f"{int(round(v * 100))}%"
        )

        # Group D: Geometría y Enderezado
        self.btn_sec_geom, self.sec_geom_container, geom_layout = self._create_collapsible_section(
            layout, "Geometría y Enderezado", expanded=True
        )
        self.sl_straighten = self.create_reveal_slider(
            geom_layout, "Enderezado", -15.0, 15.0, 0.0, fmt=lambda v: f"{v:+.1f}°"
        )
        self.sl_straighten.sliderPressed.connect(lambda: self._set_live_straighten_guides(True))
        self.sl_straighten.sliderReleased.connect(lambda: self._set_live_straighten_guides(False))

        # Quick Straighten Tools Row right under slider (mirrors Geometría -> Enderezar)
        st_quick_row = QHBoxLayout()
        st_quick_row.setContentsMargins(0, 0, 0, 2)
        st_quick_row.setSpacing(4)
        st_q_style = (
            "QPushButton { background: #181b20; color: #c9d1d9; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 3px 6px; font-size: 10px; }"
            "QPushButton:hover { border-color: #58a6ff; color: #ffffff; }"
        )
        self.btn_panel_auto_st = QPushButton("✨ Auto")
        self.btn_panel_auto_st.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_panel_auto_st.setStyleSheet(st_q_style)
        self.btn_panel_auto_st.setToolTip("Auto-Enderezar inteligente (horizontes + verticales)")
        self.btn_panel_auto_st.clicked.connect(lambda: self.trigger_auto_straighten("auto"))
        st_quick_row.addWidget(self.btn_panel_auto_st)

        self.btn_panel_st_h = QPushButton("➖ Horiz.")
        self.btn_panel_st_h.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_panel_st_h.setStyleSheet(st_q_style)
        self.btn_panel_st_h.setToolTip("Trazar línea de eje horizontal en el lienzo")
        self.btn_panel_st_h.clicked.connect(lambda: self.activate_straighten_axis_tool("STRAIGHTEN_H"))
        st_quick_row.addWidget(self.btn_panel_st_h)

        self.btn_panel_st_v = QPushButton("┃ Vert.")
        self.btn_panel_st_v.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_panel_st_v.setStyleSheet(st_q_style)
        self.btn_panel_st_v.setToolTip("Trazar línea de eje vertical en el lienzo")
        self.btn_panel_st_v.clicked.connect(lambda: self.activate_straighten_axis_tool("STRAIGHTEN_V"))
        st_quick_row.addWidget(self.btn_panel_st_v)

        self.btn_panel_st_reset = QPushButton("↺ 0°")
        self.btn_panel_st_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_panel_st_reset.setStyleSheet(st_q_style)
        self.btn_panel_st_reset.setToolTip("Restablecer ángulo a 0.0°")
        self.btn_panel_st_reset.clicked.connect(self.reset_straighten_angle)
        st_quick_row.addWidget(self.btn_panel_st_reset)
        geom_layout.addLayout(st_quick_row)

        # Compact configurable guides row right under Straighten quick tools
        guide_row = QHBoxLayout()
        guide_row.setContentsMargins(0, 0, 0, 2)
        guide_row.setSpacing(5)

        self.btn_pin_guides = QPushButton("📏 Guías")
        self.btn_pin_guides.setCheckable(True)
        self.btn_pin_guides.setChecked(False)
        self.btn_pin_guides.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_pin_guides.setToolTip("Fijar visibles las líneas de centro y composición sobre el lienzo al enderezar")
        self.btn_pin_guides.setStyleSheet(
            "QPushButton { background: #181b20; color: #8b949e; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 2px 7px; font-size: 10px; }"
            "QPushButton:checked { background: #1f3a5f; color: #79c0ff; border-color: #388bfd; font-weight: 600; }"
        )
        self.btn_pin_guides.toggled.connect(self._on_pin_straighten_guides_toggled)
        guide_row.addWidget(self.btn_pin_guides)

        self.straighten_guide_combo = QComboBox()
        for g_label, g_key in (
            ("Tercios 3×3", "thirds"),
            ("Nivel 6×6", "grid"),
            ("Áurea", "golden"),
            ("Diagonales", "diagonals"),
            ("Ninguna", "none"),
        ):
            self.straighten_guide_combo.addItem(g_label, g_key)
        self.straighten_guide_combo.setToolTip("Configurar líneas guía al recortar y enderezar")
        self.straighten_guide_combo.setStyleSheet(
            "QComboBox { background: #181b20; color: #c9d1d9; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 2px 6px; font-size: 10px; }"
        )
        self.straighten_guide_combo.currentIndexChanged.connect(
            lambda: self.set_composition_guide_mode(str(self.straighten_guide_combo.currentData() or "thirds"))
        )
        guide_row.addWidget(self.straighten_guide_combo, stretch=1)

        self.chk_straighten_center = QCheckBox("Centro")
        self.chk_straighten_center.setChecked(True)
        self.chk_straighten_center.setStyleSheet("color: #8b949e; font-size: 10px;")
        self.chk_straighten_center.setToolTip("Mostrar cruz central horizontal/vertical")
        self.chk_straighten_center.toggled.connect(self.set_show_center_guides)
        guide_row.addWidget(self.chk_straighten_center)
        geom_layout.addLayout(guide_row)

        # Group E: Ajustes Clásicos (collapsed by default to reduce density)
        self.btn_toggle_classic, self.classic_container, classic_layout = self._create_collapsible_section(
            layout, "Ajustes Clásicos (Brillo, Contraste, Saturación)", expanded=False
        )
        self.sl_brightness = self.create_slider(
            classic_layout, "Brillo", 0.0, 2.0, 1.0, fmt=lambda v: f"{int(round(v * 100))}%"
        )
        self.sl_contrast = self.create_slider(
            classic_layout, "Contraste", 0.0, 2.0, 1.0, fmt=lambda v: f"{int(round(v * 100))}%"
        )
        self.sl_saturation = self.create_slider(
            classic_layout, "Saturación", 0.0, 2.0, 1.0, fmt=lambda v: f"{int(round(v * 100))}%"
        )

        layout.addStretch()

    def _create_collapsible_section(
        self,
        parent_layout: QVBoxLayout,
        title: str,
        expanded: bool = True,
    ) -> tuple[QPushButton, QWidget, QVBoxLayout]:
        """Builds a consistent collapsible studio section header + inner container."""
        div = QFrame()
        div.setFrameShape(QFrame.Shape.HLine)
        div.setStyleSheet("color: #262b33; background-color: #262b33; max-height: 1px; border: none;")
        parent_layout.addWidget(div)

        btn = QPushButton(f"{'▾' if expanded else '▸'} {title}")
        btn.setCheckable(True)
        btn.setChecked(expanded)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(
            "QPushButton { background: transparent; color: #c9d1d9; border: none; "
            "text-align: left; font-weight: 600; font-size: 12px; padding: 3px 0px; }"
            "QPushButton:hover { color: #ffffff; }"
        )
        parent_layout.addWidget(btn)

        container = QWidget()
        inner = QVBoxLayout(container)
        inner.setContentsMargins(0, 2, 0, 4)
        inner.setSpacing(6)
        container.setVisible(expanded)
        parent_layout.addWidget(container)

        def _on_toggle(checked: bool, _b=btn, _c=container, _t=title):
            _c.setVisible(checked)
            _b.setText(f"{'▾' if checked else '▸'} {_t}")

        btn.toggled.connect(_on_toggle)
        return btn, container, inner

    def rebuild_filters_menu(self):
        """Populates the top-level `Filtros` menu with Explorer, Recents, and all 7 categories + subvariant submenus."""
        if self._filters_menu is None:
            return
        self._filters_menu.clear()

        if hasattr(self, "preset_browser_act"):
            self._filters_menu.addAction(self.preset_browser_act)

        act_none = QAction("📷 Original / Sin Filtro", self)
        act_none.triggered.connect(lambda: self._apply_preset_from_menu("none"))
        self._filters_menu.addAction(act_none)

        # Recent presets submenu
        recents = self.preset_prefs.get_recents(limit=8)
        rec_menu = self._filters_menu.addMenu(f"🕒 Últimos usados ({len(recents)})")
        if recents:
            for rpid in recents:
                rmeta = PRESET_DEFINITIONS.get(rpid)
                if not rmeta:
                    continue
                ract = QAction(rmeta["name"].replace("&", "&&"), self)
                ract.triggered.connect(lambda _ch=False, p=rpid: self._apply_preset_from_menu(p))
                rec_menu.addAction(ract)
        else:
            empty_r = QAction("(Todavía sin historial)", self)
            empty_r.setEnabled(False)
            rec_menu.addAction(empty_r)

        self._filters_menu.addSeparator()

        grouped = get_presets_by_category(include_base=False, include_variants=False)
        for cat, items in grouped.items():
            if not items:
                continue
            icon = PRESET_CATEGORY_ICONS.get(cat, "•")
            safe_cat = cat.replace("&", "&&")
            sub = self._filters_menu.addMenu(f"{icon} {safe_cat} ({len(items)})")
            for meta in items:
                pid = meta["id"]
                variants = get_preset_variants(pid)
                if len(variants) > 1:
                    fam_menu = sub.addMenu(meta["name"].replace("&", "&&"))
                    for vm in variants:
                        vid = vm["id"]
                        v_lbl = vm.get("variant_label", "Estándar")
                        vact = QAction(f"{v_lbl}  —  {vm['name']}".replace("&", "&&"), self)
                        vact.setToolTip(vm.get("description", ""))
                        vact.triggered.connect(lambda _ch=False, p=vid: self._apply_preset_from_menu(p))
                        fam_menu.addAction(vact)
                else:
                    badge = meta.get("badge", "")
                    label = f"{meta['name']}  ·  {badge}" if badge else meta["name"]
                    act = QAction(label.replace("&", "&&"), self)
                    act.setToolTip(meta.get("description", ""))
                    act.triggered.connect(lambda _ch=False, p=pid: self._apply_preset_from_menu(p))
                    sub.addAction(act)

        self._filters_menu.addSeparator()
        act_show_gallery = QAction("🎨 Mostrar galería de Filtros", self)
        act_show_gallery.triggered.connect(self._focus_preset_gallery)
        self._filters_menu.addAction(act_show_gallery)

    def open_preset_browser(self):
        """Opens the full-catalog Visual Preset & Subvariant Browser Dialog (`Ctrl+P`) with live preview."""
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab) or not current.model.original_image:
            return
        self._slider_commit_timer.stop()

        orig_preset = current.model.active_preset
        orig_intensity = current.model.preset_intensity
        analysis = current.model.analyze_current_image()

        dlg = PresetBrowserDialog(
            base_rgb_float=current.model.get_base_float_rgb(),
            iso=current.model.iso,
            analysis=analysis,
            active_preset=orig_preset,
            active_intensity=orig_intensity,
            prefs_store=self.preset_prefs,
            parent=self,
        )

        def _on_preview(pid: str, inten: float):
            current.apply_preset(pid, intensity=inten, push_history=False, sync_sliders=True)
            self.update_adjustments_ui(current)

        dlg.preset_previewed.connect(_on_preview)
        accepted = dlg.exec() == PresetBrowserDialog.DialogCode.Accepted
        if accepted:
            chosen_pid = dlg.selected_preset_id
            chosen_int = dlg.selected_intensity
            current.apply_preset(chosen_pid, intensity=chosen_int, push_history=True, sync_sliders=True)
            self.preset_dock.record_recent_preset(chosen_pid)
            self.preset_dock.sync_from_model(chosen_pid, chosen_int)
            self.update_adjustments_ui(current)
            self.update_history_ui(current)
            self.rebuild_filters_menu()
        else:
            # Restore original preset cleanly if user cancelled
            if current.model.active_preset != orig_preset or abs(current.model.preset_intensity - orig_intensity) > 1e-4:
                current.apply_preset(orig_preset, intensity=orig_intensity, push_history=False, sync_sliders=True)
                self.update_adjustments_ui(current)
            self.preset_dock.refresh_preset_list()
            self.preset_dock.sync_from_model(orig_preset, orig_intensity)

    def _apply_preset_from_menu(self, preset_id: str):
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab):
            return
        intensity = self.preset_dock.intensity_slider.value() / 100.0 if preset_id != "none" else 1.0
        self.on_preset_selected(preset_id, intensity)
        self.preset_dock.sync_from_model(preset_id, intensity)

    def _focus_preset_gallery(self):
        if hasattr(self, "preset_dock"):
            self.preset_dock.show()
            self.preset_dock.raise_()

    def _rebuild_recents_menu(self):
        if self._recents_menu is None:
            return
        self._recents_menu.clear()
        if not self.recent_files:
            empty_act = QAction("(Sin archivos recientes)", self)
            empty_act.setEnabled(False)
            self._recents_menu.addAction(empty_act)
            return
        for path in self.recent_files[:10]:
            act = QAction(os.path.basename(path), self)
            act.setToolTip(path)
            act.triggered.connect(lambda _ch=False, p=path: self.create_editor_tab(p))
            self._recents_menu.addAction(act)

    def _rebuild_recent_folders_menu(self):
        if self._recent_folders_menu is None:
            return
        self._recent_folders_menu.clear()
        folders = self.library_store.get_recent_folders() if hasattr(self, "library_store") else []
        if not folders:
            empty_act = QAction("(Sin carpetas recientes)", self)
            empty_act.setEnabled(False)
            self._recent_folders_menu.addAction(empty_act)
            return
        for entry in folders[:10]:
            fpath = entry.get("path") or ""
            label = entry.get("name") or os.path.basename(fpath) or fpath
            act = QAction(f"📁 {label}", self)
            act.setToolTip(fpath)
            act.triggered.connect(lambda _ch=False, p=fpath: self.open_folder(p))
            self._recent_folders_menu.addAction(act)

    def refresh_start_pages(self):
        self._rebuild_recents_menu()
        self._rebuild_recent_folders_menu()
        for i in range(self.tabs.count()):
            w = self.tabs.widget(i)
            if isinstance(w, StartPageWidget):
                w.refresh_library()

    def _save_tab_library_edit(self, tab: EditorTab | None) -> None:
        if not isinstance(tab, EditorTab) or not tab.model.filepath:
            return
        if not hasattr(self, "library_store"):
            return
        if tab.model.has_edits():
            recipe = tab.model.export_edit_recipe(include_geometry=True)
            self.library_store.save_photo_edit(tab.model.filepath, recipe)
        else:
            self.library_store.clear_photo_edit(tab.model.filepath)

    def _sync_favorite_action(self) -> None:
        act = self.actions.get("toggle_favorite")
        if act is None:
            return
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab) or not getattr(current.model, "filepath", None):
            act.setEnabled(False)
            act.setChecked(False)
            act.setText("☆ Favorita")
            return
        act.setEnabled(True)
        is_fav = self.library_store.is_favorite(current.model.filepath)
        act.blockSignals(True)
        act.setChecked(is_fav)
        act.setText("★ Favorita" if is_fav else "☆ Favorita")
        act.blockSignals(False)

    def toggle_current_favorite(self) -> None:
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab) or not getattr(current.model, "filepath", None):
            return
        new_state = self.library_store.toggle_favorite(current.model.filepath)
        self._sync_favorite_action()
        self.refresh_start_pages()
        msg = "★ Añadida a Favoritas" if new_state else "☆ Quitada de Favoritas"
        self.statusBar().showMessage(f"{msg}: {os.path.basename(current.model.filepath)}", 3000)

    def add_current_to_album(self) -> None:
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab) or not getattr(current.model, "filepath", None):
            return
        fpath = current.model.filepath
        albums = self.library_store.list_albums()
        choices = [f"{a.get('name')} ({len(a.get('photos') or [])})" for a in albums]
        choices.append("+ Crear nuevo álbum...")
        selected, ok = QInputDialog.getItem(
            self,
            "Añadir a Álbum",
            f"Elige un álbum para «{os.path.basename(fpath)}»:",
            choices,
            0,
            False,
        )
        if not ok or not selected:
            return
        if selected == "+ Crear nuevo álbum...":
            name, ok_name = QInputDialog.getText(self, "Nuevo Álbum", "Nombre del álbum:")
            if not ok_name or not name.strip():
                return
            alb = self.library_store.create_album(name.strip(), initial_photos=[fpath])
            self.statusBar().showMessage(f"📚 Añadida al nuevo álbum «{alb['name']}»", 3000)
        else:
            idx = choices.index(selected)
            alb = albums[idx]
            self.library_store.add_photo_to_album(alb["id"], fpath)
            self.statusBar().showMessage(f"📚 Añadida al álbum «{alb['name']}»", 3000)
        self.refresh_start_pages()

    def _build_labeled_slider(
        self,
        parent_layout,
        label_text: str,
        min_val: float,
        max_val: float,
        default_val: float,
        on_change_slot,
        fmt=None,
    ) -> QSlider:
        if fmt is None:
            fmt = lambda v: f"{v:.2f}"

        block = QVBoxLayout()
        block.setContentsMargins(0, 2, 0, 2)
        block.setSpacing(3)

        header = QHBoxLayout()
        lbl = QLabel(label_text)
        lbl.setStyleSheet("color: #c9d1d9; font-size: 12px;")
        header.addWidget(lbl)
        header.addStretch()

        val_lbl = QLabel(fmt(default_val))
        val_lbl.setStyleSheet("color: #8b949e; font-size: 11px; font-family: monospace;")
        header.addWidget(val_lbl)
        block.addLayout(header)

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(int(round(min_val * 100)), int(round(max_val * 100)))
        slider.setValue(int(round(default_val * 100)))
        self._slider_value_labels[slider] = (val_lbl, fmt)

        def _handle_value_changed(_raw_val: int):
            val_lbl.setText(fmt(slider.value() / 100.0))
            on_change_slot()
            self._pending_slider_desc = f"Ajuste: {label_text}"
            if not slider.isSliderDown():
                self._slider_commit_timer.start()

        def _handle_released():
            self._slider_commit_timer.stop()
            current = self.tabs.currentWidget()
            if isinstance(current, EditorTab):
                current.commit_slider_change(f"Ajuste: {label_text}")

        slider.valueChanged.connect(_handle_value_changed)
        slider.sliderPressed.connect(self.slider_pressed)
        slider.sliderReleased.connect(_handle_released)

        block.addWidget(slider)
        parent_layout.addLayout(block)
        return slider

    def create_slider(self, parent_layout, label_text, min_val, max_val, default_val, fmt=None):
        return self._build_labeled_slider(
            parent_layout,
            label_text,
            min_val,
            max_val,
            default_val,
            self.adjustments_changed,
            fmt=fmt,
        )

    def create_reveal_slider(self, parent_layout, label_text, min_val, max_val, default_val, fmt=None):
        return self._build_labeled_slider(
            parent_layout,
            label_text,
            min_val,
            max_val,
            default_val,
            self.reveal_sliders_changed,
            fmt=fmt,
        )

    def _refresh_slider_labels(self):
        for slider, (val_lbl, fmt) in self._slider_value_labels.items():
            val_lbl.setText(fmt(slider.value() / 100.0))

    def _commit_pending_slider_change(self):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.commit_slider_change(self._pending_slider_desc)

    def _on_toggle_classic_section(self, checked: bool):
        self.classic_container.setVisible(checked)
        self.btn_toggle_classic.setText(
            "▾ Ajustes Clásicos (Brillo, Contraste, Saturación)"
            if checked
            else "▸ Ajustes Clásicos (Brillo, Contraste, Saturación)"
        )

    def _on_toggle_draw_toolbar(self, checked: bool):
        is_editor = isinstance(self.tabs.currentWidget(), EditorTab)
        self.draw_toolbar.setVisible(checked and is_editor)

    def setup_styling(self):
        """Sets a calm, modern dark-studio theme with subtle surfaces and clean contrast."""
        self.setAutoFillBackground(True)
        app = QApplication.instance()

        palette = QPalette()
        palette.setColor(QPalette.ColorRole.Window, QColor("#1c2026"))
        palette.setColor(QPalette.ColorRole.WindowText, QColor("#e6edf3"))
        palette.setColor(QPalette.ColorRole.Base, QColor("#141619"))
        palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#1c2026"))
        palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#21262d"))
        palette.setColor(QPalette.ColorRole.ToolTipText, QColor("#f0f3f6"))
        palette.setColor(QPalette.ColorRole.Text, QColor("#e6edf3"))
        palette.setColor(QPalette.ColorRole.Button, QColor("#21262d"))
        palette.setColor(QPalette.ColorRole.ButtonText, QColor("#c9d1d9"))
        palette.setColor(QPalette.ColorRole.BrightText, QColor("#ff7b72"))
        palette.setColor(QPalette.ColorRole.Link, QColor("#58a6ff"))
        palette.setColor(QPalette.ColorRole.Highlight, QColor("#2f81f7"))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))

        app.setPalette(palette)

        app.setStyleSheet(
            """
            QMainWindow {
                background-color: #141619;
            }
            QMenuBar {
                background-color: #15181d;
                color: #c9d1d9;
                border-bottom: 1px solid #262b33;
                padding: 2px 6px;
                font-size: 12px;
            }
            QMenuBar::item {
                background: transparent;
                padding: 4px 10px;
                border-radius: 5px;
            }
            QMenuBar::item:selected {
                background: #21262d;
                color: #ffffff;
            }
            QMenu {
                background-color: #1b1f26;
                color: #e6edf3;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 5px 4px;
                font-size: 12px;
            }
            QMenu::item {
                padding: 5px 22px 5px 12px;
                border-radius: 4px;
            }
            QMenu::item:selected {
                background-color: #1f3a5f;
                color: #ffffff;
            }
            QMenu::item:disabled {
                color: #484f58;
            }
            QMenu::separator {
                height: 1px;
                background: #2d333b;
                margin: 4px 8px;
            }
            QMainWindow::separator {
                background-color: #262b33;
                width: 1px;
                height: 1px;
            }
            QToolTip {
                color: #f0f3f6;
                background-color: #21262d;
                border: 1px solid #30363d;
                padding: 4px 8px;
                border-radius: 4px;
            }
            QToolBar {
                background-color: #181b20;
                border-bottom: 1px solid #262b33;
                spacing: 4px;
                padding: 4px 8px;
            }
            QToolBar::separator {
                background-color: #2d333b;
                width: 1px;
                margin: 4px 6px;
            }
            QToolButton {
                background: transparent;
                color: #c9d1d9;
                border: 1px solid transparent;
                border-radius: 6px;
                padding: 5px 8px;
                font-size: 12px;
            }
            QToolButton:hover {
                background-color: #21262d;
                border-color: #30363d;
                color: #ffffff;
            }
            QToolButton:checked {
                background-color: #1f2d3d;
                border-color: #388bfd;
                color: #58a6ff;
            }
            QToolButton:disabled {
                color: #484f58;
            }
            QToolButton[popupMode="1"] {
                padding-right: 18px;
            }
            QToolButton::menu-button {
                border: none;
                border-left: 1px solid #262b33;
                border-top-right-radius: 6px;
                border-bottom-right-radius: 6px;
                width: 14px;
            }
            QToolButton::menu-button:hover {
                background-color: #292f38;
            }
            QDockWidget {
                color: #e6edf3;
                font-size: 12px;
            }
            QDockWidget::title {
                background: #181b20;
                color: #8b949e;
                padding: 7px 12px;
                border-bottom: 1px solid #262b33;
                font-weight: 600;
            }
            QTabBar::tab {
                background: #181b20;
                color: #8b949e;
                padding: 7px 14px;
                border-bottom: 2px solid transparent;
                font-size: 12px;
            }
            QTabBar::tab:selected {
                background: #1c2026;
                color: #f0f3f6;
                font-weight: 600;
                border-bottom: 2px solid #2f81f7;
            }
            QSlider::groove:horizontal {
                border: none;
                height: 4px;
                background: #2d333b;
                margin: 4px 0;
                border-radius: 2px;
            }
            QSlider::sub-page:horizontal {
                background: #2f81f7;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #e6edf3;
                border: 2px solid #2f81f7;
                width: 12px;
                height: 12px;
                margin: -5px 0;
                border-radius: 7px;
            }
            QSlider::handle:horizontal:hover {
                background: #ffffff;
                border-color: #58a6ff;
            }
            QPushButton {
                background-color: #21262d;
                color: #c9d1d9;
                border-radius: 6px;
                padding: 6px 10px;
                border: 1px solid #30363d;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #292f38;
                border-color: #484f58;
                color: #ffffff;
            }
            QPushButton:pressed {
                background-color: #16191e;
            }
            QScrollBar:vertical {
                background: transparent;
                width: 8px;
                margin: 2px;
            }
            QScrollBar::handle:vertical {
                background: #30363d;
                min-height: 24px;
                border-radius: 3px;
            }
            QScrollBar::handle:vertical:hover {
                background: #484f58;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            """
        )

    def open_start_page(self):
        start_page = StartPageWidget(self.recent_files, library_store=self.library_store)
        start_page.file_opened.connect(self.handle_file_opened)
        start_page.folder_opened.connect(self.handle_folder_opened)
        start_page.library_changed.connect(self.refresh_start_pages)
        index = self.tabs.addTab(start_page, "Inicio")
        self.tabs.setCurrentWidget(start_page)
        self.tabs.tabBar().setTabButton(index, QTabBar.ButtonPosition.RightSide, None)
        self.tab_ui_update()

    def open_folder_dialog(self):
        start_dir = self.folder_dock.current_folder or ""
        if not start_dir:
            current = self.tabs.currentWidget()
            if isinstance(current, EditorTab) and current.model.filepath:
                start_dir = os.path.dirname(current.model.filepath)
        folder_path = QFileDialog.getExistingDirectory(
            self, "Abrir Carpeta de Fotos / RAW", start_dir
        )
        if folder_path:
            self.open_folder(folder_path)

    def handle_folder_opened(self, folder_path: str):
        if not folder_path:
            self.open_folder_dialog()
        else:
            self.open_folder(folder_path)

    def open_folder(self, folder_path: str, recursive: bool | None = None, open_first: bool = True) -> int:
        """Loads a photo/RAW folder into the lightweight virtualized filmstrip browser."""
        if not folder_path or not os.path.isdir(folder_path):
            return 0
        count = self.folder_dock.load_folder(folder_path, recursive=recursive)
        self.library_store.record_recent_folder(folder_path, photo_count=count)
        self.refresh_start_pages()
        self.folder_dock.setVisible(True)
        self.toggle_folder_dock_act.blockSignals(True)
        self.toggle_folder_dock_act.setChecked(True)
        self.toggle_folder_dock_act.blockSignals(False)

        # Re-apply edited & saved-version badges for any photos in this folder
        if self._folder_edit_recipes:
            self.folder_dock.catalog_model.set_edited_paths(set(self._folder_edit_recipes.keys()))
        self._refresh_folder_version_badges(folder_path)

        if count <= 0:
            self.statusBar().showMessage(
                f"No se encontraron fotos o archivos RAW compatibles en: {folder_path}", 5000
            )
            return 0

        self.statusBar().showMessage(
            f"Carpeta cargada: {os.path.basename(os.path.normpath(folder_path))} ({count} fotos)", 4000
        )
        if open_first:
            first_path = self.folder_dock.first_path()
            if first_path:
                self.folder_dock.highlight_path(first_path)
                self.open_folder_photo(first_path)
        return count

    def _on_toggle_folder_dock(self, checked: bool):
        if checked and not self.folder_dock.current_folder:
            self.open_folder_dialog()
            if not self.folder_dock.current_folder:
                self.toggle_folder_dock_act.blockSignals(True)
                self.toggle_folder_dock_act.setChecked(False)
                self.toggle_folder_dock_act.blockSignals(False)
                return
        self.folder_dock.setVisible(checked)

    def _on_folder_dock_visibility_changed(self, visible: bool):
        self.toggle_folder_dock_act.blockSignals(True)
        self.toggle_folder_dock_act.setChecked(visible)
        self.toggle_folder_dock_act.blockSignals(False)

    def _is_tab_alive(self, tab: EditorTab | None) -> bool:
        if tab is None:
            return False
        return self.tabs.indexOf(tab) >= 0

    def _persist_tab_recipe(self, tab: EditorTab | None) -> None:
        """Stores a lightweight (~1 KB) edit recipe for `tab`'s photo and updates the filmstrip badge."""
        if not isinstance(tab, EditorTab) or not tab.model.filepath:
            return
        abs_path = os.path.abspath(tab.model.filepath)
        edited = tab.model.has_edits()
        if edited:
            self._folder_edit_recipes[abs_path] = tab.model.export_edit_recipe(include_geometry=True)
        else:
            self._folder_edit_recipes.pop(abs_path, None)
        if hasattr(self, "folder_dock"):
            self.folder_dock.set_photo_edited(abs_path, edited)
        self._save_tab_library_edit(tab)

    def open_folder_photo(self, file_path: str) -> bool:
        """
        Opens `file_path` inside the single reusable folder session tab so navigating across
        hundreds of RAW images keeps memory usage flat while preserving per-photo edits via
        lightweight recipes (~1 KB each).
        """
        if not file_path or not os.path.exists(file_path):
            return False

        self._slider_commit_timer.stop()
        target_abs = os.path.abspath(file_path)

        # If the reusable folder tab already displays this exact photo, just focus it
        if self._is_tab_alive(self._folder_session_tab):
            cur_fp = self._folder_session_tab.model.filepath
            if cur_fp and os.path.abspath(cur_fp) == target_abs:
                idx = self.tabs.indexOf(self._folder_session_tab)
                self.tabs.setCurrentIndex(idx)
                self.folder_dock.highlight_path(target_abs)
                return True
            # Save lightweight recipe of the previous photo before loading the next one
            self._persist_tab_recipe(self._folder_session_tab)

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if not self._is_tab_alive(self._folder_session_tab):
                tab = EditorTab()
                tab.history_updated.connect(lambda t=tab: self.update_history_ui(t))
                self._wire_tab_canvas_callbacks(tab)
                self._folder_session_tab = tab
                idx = self.tabs.addTab(tab, f"📁 {os.path.basename(file_path)}")
            else:
                tab = self._folder_session_tab
                idx = self.tabs.indexOf(tab)

            if not tab.load_image(file_path):
                QMessageBox.warning(self, "Error", f"No se pudo abrir la imagen:\n{file_path}")
                return False

            saved_recipe = self._folder_edit_recipes.get(target_abs)
            if not saved_recipe:
                saved_recipe = self.library_store.get_photo_recipe(target_abs)
                if saved_recipe:
                    self._folder_edit_recipes[target_abs] = saved_recipe
            if saved_recipe:
                tab.model.apply_edit_recipe(
                    saved_recipe,
                    include_geometry=True,
                    push_history=True,
                    description="Sesión restaurada",
                )
                tab.update_canvas()
                tab.canvas.set_shapes_ref(tab.model.shapes)

            self.tabs.setTabText(idx, f"📁 {os.path.basename(file_path)}")
            self.tabs.setTabToolTip(idx, target_abs)
            already_current = self.tabs.currentIndex() == idx
            self.tabs.setCurrentIndex(idx)
            self.update_recents(file_path)
            self.folder_dock.highlight_path(target_abs)
            if already_current:
                self._sync_all_panels_from_tab(tab)
            return True
        finally:
            QApplication.restoreOverrideCursor()

    def open_folder_photo_in_new_tab(self, file_path: str) -> bool:
        """Opens a folder photo in its own dedicated independent EditorTab (or focuses it if already open)."""
        if not file_path or not os.path.exists(file_path):
            return False
        target_abs = os.path.abspath(file_path)

        # Save active session edits first in case user is popping out the currently edited photo
        if self._is_tab_alive(self._folder_session_tab):
            self._persist_tab_recipe(self._folder_session_tab)

        # Focus existing dedicated tab if already open
        for i in range(self.tabs.count()):
            w = self.tabs.widget(i)
            if isinstance(w, EditorTab) and w is not self._folder_session_tab:
                if w.model.filepath and os.path.abspath(w.model.filepath) == target_abs:
                    self.tabs.setCurrentIndex(i)
                    return True

        tab = self.create_editor_tab(file_path)
        if tab is None:
            return False
        saved_recipe = self._folder_edit_recipes.get(target_abs)
        if saved_recipe:
            tab.apply_edit_recipe(
                saved_recipe,
                include_geometry=True,
                description="Sesión restaurada",
            )
            self._sync_all_panels_from_tab(tab)
        return True

    def navigate_previous_folder_photo(self):
        if self.folder_dock.catalog_model.rowCount() > 0:
            self.folder_dock.select_previous()

    def navigate_next_folder_photo(self):
        if self.folder_dock.catalog_model.rowCount() > 0:
            self.folder_dock.select_next()

    def copy_active_develop_recipe(self):
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab) or not current.model.original_image:
            return
        self._copied_develop_recipe = current.model.export_edit_recipe(include_geometry=False)
        self.folder_dock.set_has_copied_recipe(True)
        fname = os.path.basename(current.model.filepath or "foto actual")
        self.statusBar().showMessage(f"📋 Ajustes de revelado copiados desde {fname}", 3500)

    def paste_develop_recipe(self, target_path: str = ""):
        if not self._copied_develop_recipe:
            return
        if target_path and os.path.exists(target_path):
            current = self.tabs.currentWidget()
            cur_abs = (
                os.path.abspath(current.model.filepath)
                if isinstance(current, EditorTab) and current.model.filepath
                else None
            )
            if cur_abs != os.path.abspath(target_path):
                if not self.open_folder_photo(target_path):
                    return
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab) or not current.model.original_image:
            return
        current.apply_edit_recipe(
            self._copied_develop_recipe,
            include_geometry=False,
            description="Pegar Ajustes de Revelado",
        )
        self._sync_all_panels_from_tab(current)
        self._persist_tab_recipe(current)
        fname = os.path.basename(current.model.filepath or "foto actual")
        self.statusBar().showMessage(f"📥 Ajustes de revelado pegados en {fname}", 3500)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            local_path = url.toLocalFile()
            if not local_path:
                continue
            if os.path.isdir(local_path):
                self.open_folder(local_path)
            elif os.path.isfile(local_path):
                self.create_editor_tab(local_path)

    def closeEvent(self, event):
        for i in range(self.tabs.count()):
            w = self.tabs.widget(i)
            if isinstance(w, EditorTab):
                self._save_tab_library_edit(w)
        self.disable_mcp_server()
        if hasattr(self, "folder_dock"):
            self.folder_dock.shutdown()
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # MCP (Model Context Protocol) Server Integration
    # ------------------------------------------------------------------

    def is_mcp_running(self) -> bool:
        return self._mcp_server is not None and self._mcp_server.is_running

    def enable_mcp_server(self, port: int = 8765) -> str:
        from src.mcp_server import DEFAULT_MCP_HOST, LocalMCPHttpServer
        from src.ui.gui_mcp import GuiMCPController

        if self.is_mcp_running():
            return self._mcp_server.endpoint_url

        self._mcp_port = int(port)
        if self._mcp_controller is None:
            self._mcp_controller = GuiMCPController(self)
        self._mcp_server = LocalMCPHttpServer(
            self._mcp_controller, host=DEFAULT_MCP_HOST, port=self._mcp_port
        )
        self._mcp_server.start()
        self._mcp_port = self._mcp_server.port
        act = self.actions.get("mcp_toggle")
        if act is not None:
            act.blockSignals(True)
            act.setChecked(True)
            act.setText(f"🟢 Servidor MCP activo (:{self._mcp_port})")
            act.blockSignals(False)
        self.statusBar().showMessage(
            f"🟢 Servidor MCP activo en {self._mcp_server.endpoint_url}", 5000
        )
        logger.info("MCP HTTP/SSE server started at %s", self._mcp_server.endpoint_url)
        return self._mcp_server.endpoint_url

    def disable_mcp_server(self) -> None:
        if self._mcp_server is not None:
            self._mcp_server.stop()
            self._mcp_server = None
        act = self.actions.get("mcp_toggle")
        if act is not None:
            act.blockSignals(True)
            act.setChecked(False)
            act.setText("🌐 Activar Servidor MCP")
            act.blockSignals(False)
        if self.isVisible():
            self.statusBar().showMessage("⚪ Servidor MCP detenido", 3000)

    def toggle_mcp_server(self, checked: bool | None = None) -> None:
        target = (not self.is_mcp_running()) if checked is None else bool(checked)
        if target:
            try:
                self.enable_mcp_server(port=self._mcp_port)
            except Exception as exc:
                self.disable_mcp_server()
                QMessageBox.warning(
                    self,
                    "Error al iniciar Servidor MCP",
                    f"No se pudo abrir el servidor MCP en el puerto {self._mcp_port}:\n{exc}",
                )
        else:
            self.disable_mcp_server()

    def open_mcp_dialog(self) -> None:
        from src.ui.gui_mcp import MCPServerDialog

        dlg = MCPServerDialog(self, parent=self)
        dlg.exec()

    def open_image_dialog(self):
        file_filter = (
            "All Supported Photos (*.png *.jpg *.jpeg *.webp *.avif *.bmp *.tif *.tiff *.jp2 *.j2k *.tga *.qoi *.gif "
            "*.arw *.ARW *.cr2 *.CR2 *.cr3 *.CR3 *.nef *.NEF *.dng *.DNG *.raf *.RAF *.orf *.ORF);;"
            "RAW Photos (*.arw *.ARW *.cr2 *.CR2 *.cr3 *.CR3 *.nef *.NEF *.dng *.DNG *.raf *.RAF *.orf *.ORF);;"
            "Standard Images (*.png *.jpg *.jpeg *.webp *.avif *.bmp *.tif *.tiff *.jp2 *.j2k *.tga *.qoi *.gif)"
        )
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Photo / RAW", "", file_filter
        )
        if file_path:
            self.create_editor_tab(file_path)
            logger.info(f"Opened image: {file_path}")

    def handle_file_opened(self, path):
        if not path:
            self.open_image_dialog()
        else:
            self.create_editor_tab(path)

    def create_editor_tab(self, file_path):
        tab = EditorTab()
        if tab.load_image(file_path):
            saved_recipe = self.library_store.get_photo_recipe(file_path)
            if saved_recipe:
                tab.model.apply_edit_recipe(
                    saved_recipe,
                    include_geometry=True,
                    push_history=True,
                    description="Cambios recordados restaurados",
                    reset_base=True,
                )
                tab.update_canvas()
                tab.canvas.set_shapes_ref(tab.model.shapes)

            filename = os.path.basename(file_path)
            index = self.tabs.addTab(tab, filename)
            self.tabs.setCurrentIndex(index)
            self.update_recents(file_path)

            tab.history_updated.connect(lambda: self.update_history_ui(tab))
            self._wire_tab_canvas_callbacks(tab)
            self._sync_all_panels_from_tab(tab)
            self.update_history_ui(tab)
            self.refresh_reveal_panels(tab)
            self._sync_favorite_action()
            return tab
        else:
            QMessageBox.warning(self, "Error", "Failed to load image.")
            return None

    def refresh_reveal_panels(self, tab: EditorTab):
        """Updates Preset Gallery thumbnails, photo-tailored shortlist, and Smart Assistant diagnosis."""
        if not isinstance(tab, EditorTab):
            return
        analysis = tab.model.analyze_current_image()
        self.preset_dock.update_photo_recommendations(analysis)
        base_rgb = tab.model.get_base_float_rgb()
        self.preset_dock.update_thumbnails(base_rgb, iso=tab.model.iso)
        self.preset_dock.sync_from_model(tab.model.active_preset, tab.model.preset_intensity)
        self.assistant_dock.update_analysis(analysis)

    def _sync_all_panels_from_tab(self, tab: EditorTab):
        """Synchronizes sliders, preset selection, thumbnails, analysis, versions, and history list."""
        if not isinstance(tab, EditorTab):
            return
        self.update_adjustments_ui(tab)
        self.refresh_reveal_panels(tab)
        self.update_history_ui(tab)
        self.update_versions_ui(tab)

    def _refresh_folder_version_badges(self, folder_path: str) -> None:
        if not folder_path or not hasattr(self, "folder_dock"):
            return
        versioned_paths = self.version_store.list_folder_versioned_paths(folder_path)
        counts: dict[str, int] = {}
        for p in versioned_paths:
            counts[p] = len(self.version_store.list_versions(p))
        self.folder_dock.catalog_model.set_versioned_counts(counts)

    def update_versions_ui(self, tab: EditorTab | None = None) -> None:
        if not hasattr(self, "versions_list"):
            return
        if tab is None:
            tab = self.tabs.currentWidget()
        self.versions_list.clear()
        self.btn_delete_version.setEnabled(False)
        if not isinstance(tab, EditorTab) or not tab.model.filepath:
            self.btn_save_version.setEnabled(False)
            return

        self.btn_save_version.setEnabled(True)
        versions = self.version_store.list_versions(tab.model.filepath)
        for v in versions:
            name = v.get("name", "Versión")
            summary = v.get("summary", "")
            exported_to = v.get("exported_to", "")
            export_fmt = v.get("export_format", "")
            icon = "💾" if exported_to else "🔖"
            label = f"{icon} {name}  ({summary})" if summary else f"{icon} {name}"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, v)
            exp_line = f"\nExportada: {exported_to} ({export_fmt})" if exported_to else ""
            item.setToolTip(
                f"{name}\n{summary}{exp_line}\nCreada: {v.get('created_at', '')}\nHaz clic para cargar esta versión"
            )
            self.versions_list.addItem(item)

        if hasattr(self, "folder_dock") and self.folder_dock.current_folder:
            self.folder_dock.catalog_model.set_version_count(tab.model.filepath, len(versions))

    def _record_training_preference(
        self,
        tab: EditorTab,
        *,
        event: str,
        recipe: dict,
        version_name: str = "",
        export_format: str = "",
        custom_preset_id: str = "",
        custom_preset_recipe: dict | None = None,
    ) -> None:
        """Records the user's preset/version/export choice + 384px visual thumb for local training."""
        if not isinstance(tab, EditorTab) or not hasattr(self, "preference_store"):
            return
        try:
            analysis = tab.model.analyze_current_image()
            self.preference_store.record_preference(
                event=event,
                recipe=recipe,
                analysis=analysis,
                source_name=tab.model.filepath or "",
                version_name=version_name,
                export_format=export_format,
                custom_preset_id=custom_preset_id,
                custom_preset_recipe=custom_preset_recipe,
                preview_pil=tab.model.original_image,
            )
        except Exception as exc:
            logger.debug(f"Could not record training preference ({event}): {exc}")

    def save_current_photo_version(self, version_name: str | None = None) -> dict | None:
        """
        Saves the current preset, reveal sliders, and geometry (crop/rotation/flip)
        as a named non-destructive version in `.bie_versions.json` without exporting a JPG.
        """
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab) or not current.model.filepath:
            QMessageBox.information(
                self,
                "Guardar Versión",
                "Abre primero una fotografía desde disco para guardar versiones no destructivas.",
            )
            return None

        existing = self.version_store.list_versions(current.model.filepath)
        if not isinstance(version_name, str) or not version_name.strip():
            from src.processing.preset_engine import get_preset_metadata

            preset_label = (
                get_preset_metadata(current.model.active_preset)["name"]
                if current.model.active_preset != "none"
                else "Base"
            )
            suggested = f"V{len(existing) + 1} · {preset_label}"
            entered, ok = QInputDialog.getText(
                self,
                "Guardar Versión de Foto",
                "Nombre de la versión (guarda preset, ajustes y recorte sin exportar JPG):",
                text=suggested,
            )
            if not ok or not entered.strip():
                return None
            version_name = entered.strip()

        recipe = current.model.export_edit_recipe(include_geometry=True)
        entry = self.version_store.save_version(current.model.filepath, version_name, recipe)
        self._record_training_preference(
            current,
            event="version_saved",
            recipe=recipe,
            version_name=entry["name"],
        )
        self.update_versions_ui(current)
        if self.versions_list.count() > 0:
            self.versions_list.setCurrentRow(self.versions_list.count() - 1)
        self.statusBar().showMessage(
            f"🔖 Versión «{entry['name']}» guardada sin exportar ({entry['summary']})", 4500
        )
        return entry

    def load_photo_version(self, version_entry: dict) -> bool:
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab) or not isinstance(version_entry, dict):
            return False
        recipe = version_entry.get("recipe")
        if not isinstance(recipe, dict):
            return False
        self._slider_commit_timer.stop()
        ok = current.apply_edit_recipe(
            recipe,
            include_geometry=True,
            description=f"Versión: {version_entry.get('name', 'Guardada')}",
            reset_base=True,
        )
        if ok:
            self._sync_all_panels_from_tab(current)
            self.statusBar().showMessage(
                f"🔖 Cargada versión «{version_entry.get('name', '')}»", 3500
            )
        return ok

    def _on_version_item_clicked(self, item: QListWidgetItem) -> None:
        if item is None:
            return
        entry = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(entry, dict):
            self.load_photo_version(entry)

    def delete_selected_photo_version(self) -> bool:
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab) or not current.model.filepath:
            return False
        item = self.versions_list.currentItem()
        if item is None:
            return False
        entry = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(entry, dict) or not entry.get("id"):
            return False
        if self.version_store.delete_version(current.model.filepath, entry["id"]):
            self.update_versions_ui(current)
            self.statusBar().showMessage(f"🗑️ Versión «{entry.get('name', '')}» eliminada", 3000)
            return True
        return False

    def update_recents(self, path):
        if path in self.recent_files:
            self.recent_files.remove(path)
        self.recent_files.insert(0, path)
        self.recent_files = self.recent_files[:10]
        self.save_recents()
        self.library_store.record_recent_file(path)
        self.refresh_start_pages()

    def load_recents(self):
        import json
        lib_recents = self.library_store.get_recent_files() if hasattr(self, "library_store") else []
        if lib_recents:
            return lib_recents[:10]
        recents_path = os.path.expanduser("~/.image_editor_recents.json")
        if os.path.exists(recents_path):
            try:
                with open(recents_path, "r") as f:
                    loaded = json.load(f)
                if isinstance(loaded, list):
                    for p in reversed(loaded[:10]):
                        if p and hasattr(self, "library_store"):
                            self.library_store.record_recent_file(p)
                    return loaded
            except Exception as e:
                logger.warning(f"Failed to load recent files: {e}")
                return []
        return []

    def save_recents(self):
        import json
        recents_path = os.path.expanduser("~/.image_editor_recents.json")
        try:
            with open(recents_path, "w") as f:
                json.dump(self.recent_files, f)
        except Exception as e:
            logger.warning(f"Failed to save recent files: {e}")

    def close_tab(self, index):
        widget = self.tabs.widget(index)
        if isinstance(widget, StartPageWidget):
            return

        if widget is self._folder_session_tab:
            self._persist_tab_recipe(widget)
            self._folder_session_tab = None
        elif isinstance(widget, EditorTab):
            self._save_tab_library_edit(widget)

        self.tabs.removeTab(index)
        if self.tabs.count() == 0:
            self.open_start_page()

    def tab_ui_update(self):
        current = self.tabs.currentWidget()
        is_editor = isinstance(current, EditorTab)

        for _name, action in self.actions.items():
            action.setEnabled(is_editor)

        if self._filters_menu is not None:
            self._filters_menu.setEnabled(is_editor)
        self._sync_favorite_action()
        for btn in (
            self._btn_tb_save,
            self._btn_tb_crop,
            self._btn_tb_straighten,
            self._btn_tb_transform,
            self._btn_tb_ai,
            self._btn_tb_guides,
        ):
            btn.setEnabled(is_editor)

        self.dock.setVisible(is_editor)
        self.preset_dock.setVisible(is_editor)
        if not is_editor:
            self.assistant_dock.update_analysis(None)
        if hasattr(self, "assistant_mascot"):
            self.assistant_mascot.setVisible(True)
            self.assistant_mascot.raise_()
        self._reposition_floating_assistant()
        self.draw_toolbar.setVisible(is_editor and self.toggle_draw_toolbar_act.isChecked())
        self.ai_erase_toolbar.setVisible(is_editor and self.ai_erase_act.isChecked())
        self.crop_toolbar.setVisible(is_editor and self.crop_act.isChecked())
        self.straighten_toolbar.setVisible(is_editor and self.straighten_tool_act.isChecked())

        if is_editor:
            self.preset_dock.raise_()
            self.update_adjustments_ui(current)
            self.update_history_ui(current)
            self.refresh_reveal_panels(current)
            current.canvas.set_guide_mode(self._guide_mode)
            current.canvas.set_show_center_lines(self._show_center_lines)
            current.canvas.set_straighten_guide_active(self._pin_straighten_guides)
            self.actions["crop"].blockSignals(True)
            self.actions["crop"].setChecked(current.canvas.mode == "CROP")
            self.actions["crop"].blockSignals(False)
            self.crop_toolbar.setVisible(current.canvas.mode == "CROP")
            in_straighten = current.canvas.is_straighten_mode
            self.straighten_tool_act.blockSignals(True)
            self.straighten_tool_act.setChecked(in_straighten)
            self.straighten_tool_act.blockSignals(False)
            self.straighten_toolbar.setVisible(in_straighten)
            self.ai_erase_act.blockSignals(True)
            self.ai_erase_act.setChecked(current.canvas.mode == "AI_ERASE")
            self.ai_erase_act.blockSignals(False)
            self.ai_erase_toolbar.setVisible(current.canvas.mode == "AI_ERASE")
            self._on_ai_erase_mask_changed(len(current.canvas.ai_erase_strokes))
            self.update_drawing_toolbar(current.canvas.mode)
            self.update_versions_ui(current)
            if current.model.filepath and self.folder_dock.current_folder:
                self.folder_dock.highlight_path(current.model.filepath)

    def update_drawing_toolbar(self, mode):
        mode_map = {
            "SELECT_SHAPE": "draw_select",
            "DRAW_LINE": "draw_line",
            "DRAW_ARROW": "draw_arrow",
            "DRAW_RECT": "draw_rect",
            "DRAW_ELLIPSE": "draw_ellipse",
            "DRAW_TEXT": "draw_text",
            "DRAW_PEN": "draw_pen",
            "DRAW_ERASER": "draw_eraser",
            "CROP": "crop",
        }

        for key, act in self.actions.items():
            if key.startswith("draw_") or key == "crop":
                act.blockSignals(True)
                act.setChecked(False)
                act.blockSignals(False)

        target_key = mode_map.get(mode)
        if target_key and target_key in self.actions:
            self.actions[target_key].blockSignals(True)
            self.actions[target_key].setChecked(True)
            self.actions[target_key].blockSignals(False)

    def _build_suggested_export_path(self, tab: EditorTab, format_key: str) -> str:
        fmt = get_export_format(format_key)
        if not tab.model.filepath:
            return ""
        src_dir = os.path.dirname(tab.model.filepath)
        stem = os.path.splitext(os.path.basename(tab.model.filepath))[0]
        tag = "_revelada" if tab.model.is_raw else "_editada"
        return os.path.join(src_dir, f"{stem}{tag}{fmt['ext']}")

    def save_image(self, initial_format: str | None = None):
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab) or not current.model.display_image:
            return
        from src.processing.preset_engine import get_preset_metadata

        fmt_key = get_export_format(initial_format or self._last_export_format)["key"]
        suggested_path = self._build_suggested_export_path(current, fmt_key)
        existing_cnt = (
            len(self.version_store.list_versions(current.model.filepath))
            if current.model.filepath
            else 0
        )
        preset_label = (
            get_preset_metadata(current.model.active_preset)["name"]
            if current.model.active_preset != "none"
            else "Base"
        )

        opts = ExportOptionsDialog(
            suggested_path=suggested_path,
            initial_format=fmt_key,
            initial_quality=self._last_export_quality,
            auto_save_version=self._auto_save_version_on_export,
            has_source_file=bool(current.model.filepath),
            preset_label=preset_label,
            next_version_num=existing_cnt + 1,
            parent=self,
        )
        if opts.exec() != ExportOptionsDialog.DialogCode.Accepted:
            return

        file_path = opts.selected_path
        if not file_path:
            return
        self._last_export_format = opts.selected_format_key
        if get_export_format(opts.selected_format_key)["supports_quality"]:
            self._last_export_quality = opts.selected_quality
        self._auto_save_version_on_export = opts.chk_auto_version.isChecked()

        self.export_image_to_path(
            current,
            file_path,
            show_completion_popup=True,
            format_key=opts.selected_format_key,
            quality=opts.selected_quality,
            auto_save_version=opts.auto_save_version,
            version_name=opts.version_name or None,
        )

    def _auto_save_export_version(
        self,
        tab: EditorTab,
        file_path: str,
        format_key: str | None = None,
        version_name: str | None = None,
    ) -> dict | None:
        """Persists a non-destructive version snapshot into `.bie_versions.json` on export."""
        if not isinstance(tab, EditorTab) or not tab.model.filepath:
            return None
        from src.processing.preset_engine import get_preset_metadata

        fmt = resolve_format_from_path(file_path, explicit_format=format_key)
        existing = self.version_store.list_versions(tab.model.filepath)
        preset_label = (
            get_preset_metadata(tab.model.active_preset)["name"]
            if tab.model.active_preset != "none"
            else "Base"
        )
        final_name = (
            version_name.strip()
            if isinstance(version_name, str) and version_name.strip()
            else f"Export V{len(existing) + 1} · {fmt['short_label']} · {preset_label}"
        )
        recipe = tab.model.export_edit_recipe(include_geometry=True)
        entry = self.version_store.save_version(
            tab.model.filepath,
            final_name,
            recipe,
            exported_to=file_path,
            export_format=fmt["short_label"],
        )
        self.update_versions_ui(tab)
        if hasattr(self, "versions_list") and self.versions_list.count() > 0:
            self.versions_list.setCurrentRow(self.versions_list.count() - 1)
        return entry

    def export_image_to_path(
        self,
        tab: EditorTab,
        file_path: str,
        show_completion_popup: bool = True,
        format_key: str | None = None,
        quality: int = 96,
        lossless: bool = False,
        auto_save_version: bool = True,
        version_name: str | None = None,
    ) -> bool:
        """
        Exports `tab` asynchronously on a background QThread in any supported studio format
        while displaying an animated progress bar and live timer (`ExportProgressDialog`).
        By default (`auto_save_version=True`), automatically saves a non-destructive version
        snapshot in `.bie_versions.json` upon every successful export.
        """
        if not isinstance(tab, EditorTab) or not file_path:
            return False

        fmt = resolve_format_from_path(file_path, explicit_format=format_key)
        final_path = ensure_extension_for_format(file_path, fmt["key"]) if format_key else file_path

        dlg = ExportProgressDialog(
            final_path,
            parent=self,
            title=f"Exportando {fmt['short_label']} (HD)",
        )
        worker = ExportImageWorker(
            tab,
            final_path,
            format_key=fmt["key"],
            quality=int(quality),
            lossless=lossless,
            parent=self,
        )
        self._active_export_worker = worker
        result_box = {"ok": False, "err": ""}

        def _on_finished(ok: bool, err: str) -> None:
            result_box["ok"] = bool(ok)
            result_box["err"] = err
            dlg.finish()

        worker.progress_changed.connect(dlg.update_progress)
        worker.export_finished.connect(_on_finished)
        worker.start()
        dlg.exec()
        worker.wait(2000)
        self._active_export_worker = None

        elapsed = dlg.elapsed_seconds
        if result_box["ok"]:
            saved_ver = None
            if auto_save_version and tab.model.filepath:
                try:
                    saved_ver = self._auto_save_export_version(
                        tab,
                        final_path,
                        format_key=fmt["key"],
                        version_name=version_name,
                    )
                except Exception as exc:
                    logger.warning(f"Auto-saving version after export failed: {exc}")
            self._record_training_preference(
                tab,
                event="exported",
                recipe=tab.model.export_edit_recipe(include_geometry=True),
                version_name=saved_ver["name"] if saved_ver else "",
                export_format=fmt["short_label"],
            )

            exp_sz = tab.model.last_exported_size
            size_txt = f" ({exp_sz[0]}×{exp_sz[1]})" if exp_sz else ""
            ver_suffix = f" · Versión «{saved_ver['name']}» guardada" if saved_ver else ""
            msg = f"Exportada {fmt['short_label']}{size_txt} en {elapsed:.1f} s → {os.path.basename(final_path)}{ver_suffix}"
            self.statusBar().showMessage(f"✅ {msg}", 6000)
            logger.info(f"Saved image to: {final_path} [{fmt['key']}]{size_txt} in {elapsed:.2f}s")
            if show_completion_popup:
                popup_ver = f"\n🔖 Versión guardada automáticamente: «{saved_ver['name']}»" if saved_ver else ""
                QMessageBox.information(
                    self,
                    "Exportación Completada",
                    f"Imagen guardada en {fmt['label']}{size_txt} en {elapsed:.1f} s.{popup_ver}",
                )
            return True

        err_detail = f"\n{result_box['err']}" if result_box["err"] else ""
        logger.error(f"Failed to save image to: {final_path}{err_detail}")
        if show_completion_popup:
            QMessageBox.warning(self, "Error", f"No se pudo guardar la imagen.{err_detail}")
        return False

    # --- Interactive History Navigation (Undo, Redo & Direct Point Selection) ---
    def undo_action(self):
        self._slider_commit_timer.stop()
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            if current.undo():
                self._sync_all_panels_from_tab(current)

    def redo_action(self):
        self._slider_commit_timer.stop()
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            if current.redo():
                self._sync_all_panels_from_tab(current)

    def on_history_row_selected(self, row: int):
        """Restores the image and all parameters to the selected history point."""
        if self._updating_history_ui or row < 0:
            return
        self._slider_commit_timer.stop()
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            if current.jump_to_history(row):
                self._sync_all_panels_from_tab(current)

    def _on_history_item_clicked(self, item: QListWidgetItem):
        """Allows clicking even the already-selected row to discard any uncommitted live drag."""
        if self._updating_history_ui or item is None:
            return
        row = self.history_list.row(item)
        if row >= 0:
            self._slider_commit_timer.stop()
            current = self.tabs.currentWidget()
            if isinstance(current, EditorTab):
                needs_jump = row != current.model.current_history_index or (
                    bool(current.model.history)
                    and not current.model._state_matches_current(current.model.history[-1])
                )
                if needs_jump and current.jump_to_history(row):
                    self._sync_all_panels_from_tab(current)

    def zoom(self, factor):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.zoom(factor)

    def reset_zoom(self):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.canvas.pan_offset = current.canvas.pan_offset * 0
            current.canvas.set_zoom(1.0)

    def rotate_image(self, angle):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.rotate(angle)
            self.update_adjustments_ui(current)
            self.update_history_ui(current)
            self.refresh_reveal_panels(current)

    def flip_image(self, horizontal):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.flip(horizontal)
            self.update_adjustments_ui(current)
            self.update_history_ui(current)
            self.refresh_reveal_panels(current)

    def remove_background(self):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.remove_background()

    # --- Preset & Assistant Handlers ---
    def on_preset_selected(self, preset_id: str, intensity: float):
        self._slider_commit_timer.stop()
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.apply_preset(preset_id, intensity=intensity, push_history=True, sync_sliders=True)
            if preset_id and preset_id != "none":
                self.preset_dock.record_recent_preset(preset_id)
                self.rebuild_filters_menu()
            self.update_adjustments_ui(current)
            self.update_history_ui(current)

    def on_preset_intensity_changed(self, preset_id: str, intensity: float):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.apply_preset(preset_id, intensity=intensity, push_history=False, sync_sliders=True)
            self.update_adjustments_ui(current)

    def on_preset_intensity_committed(self, _preset_id: str, _intensity: float):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.commit_slider_change("Intensidad de Preset")

    def on_recommended_preset_clicked(self, preset_id: str):
        self._slider_commit_timer.stop()
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.apply_preset(preset_id, intensity=1.0, push_history=True, sync_sliders=True)
            self.preset_dock.record_recent_preset(preset_id)
            self.rebuild_filters_menu()
            self.update_adjustments_ui(current)
            self.preset_dock.sync_from_model(preset_id, 1.0)
            self.update_history_ui(current)

    def trigger_auto_develop(self, apply_recommended_preset: bool = True):
        self._slider_commit_timer.stop()
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.auto_develop(apply_recommended_preset=apply_recommended_preset)
            self.update_adjustments_ui(current)
            self.preset_dock.sync_from_model(
                current.model.active_preset, current.model.preset_intensity
            )
            self.update_history_ui(current)

    def trigger_smart_crop_1x1(self):
        self._slider_commit_timer.stop()
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            if current.smart_crop_square_1x1():
                self.update_adjustments_ui(current)
                self.update_history_ui(current)
                self.refresh_reveal_panels(current)

    def trigger_auto_straighten(self, axis_mode: str = "auto"):
        self._slider_commit_timer.stop()
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            angle = current.auto_straighten(axis_mode=axis_mode)
            info = current.model.last_straighten_info or {}
            ref_lines = info.get("reference_lines") or []
            if ref_lines:
                current.canvas.flash_detected_straighten_lines(ref_lines, duration_ms=1600)
            self.update_adjustments_ui(current)
            self.update_history_ui(current)

            conf = int(round(float(info.get("confidence", 0.0)) * 100))
            axis = info.get("axis", "none")
            line_cnt = int(info.get("line_count", 0))
            axis_label = {
                "horizontal": "eje horizontal",
                "vertical": "eje vertical",
                "both": "ejes H+V",
            }.get(axis, "")
            if axis == "none":
                self.statusBar().showMessage(
                    "📏 No se detectaron horizontes/verticales claros — traza una línea horizontal o vertical manualmente",
                    5000,
                )
            elif abs(angle) < 0.05:
                self.statusBar().showMessage(
                    f"📏 Imagen ya nivelada (0.0° · {axis_label} · confianza {conf}% · {line_cnt} líneas)",
                    4500,
                )
            else:
                self.statusBar().showMessage(
                    f"📏 Auto-enderezado aplicado: {angle:+.2f}° ({axis_label} · confianza {conf}% · {line_cnt} líneas)",
                    5000,
                )

    def toggle_straighten_mode(self, checked: bool):
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab):
            self.straighten_toolbar.setVisible(False)
            return
        if checked:
            if self.crop_act.isChecked():
                self.toggle_crop(False)
            if self.ai_erase_act.isChecked():
                self.ai_erase_act.setChecked(False)
            current.canvas.set_guide_mode(self._guide_mode)
            current.canvas.set_show_center_lines(self._show_center_lines)
            mode = self._straighten_axis_mode if self._straighten_axis_mode in (
                "STRAIGHTEN_H", "STRAIGHTEN_V", "STRAIGHTEN_AUTO"
            ) else "STRAIGHTEN_H"
            current.set_draw_mode(mode)
            for mk, btn in self._straighten_axis_buttons.items():
                btn.blockSignals(True)
                btn.setChecked(mk == mode)
                btn.blockSignals(False)
            self.straighten_tool_act.blockSignals(True)
            self.straighten_tool_act.setChecked(True)
            self.straighten_tool_act.blockSignals(False)
            self.straighten_toolbar.setVisible(True)
            self._update_straighten_angle_label(current.model.straighten_angle)
            current.canvas.setFocus()
            axis_hint = {
                "STRAIGHTEN_H": "horizontal (0°)",
                "STRAIGHTEN_V": "vertical (90°)",
                "STRAIGHTEN_AUTO": "horizontal o vertical",
            }[mode]
            self.statusBar().showMessage(
                f"📏 Arrastra una línea sobre un eje {axis_hint} para enderezar la foto · Esc para salir",
                4500,
            )
        else:
            if current.canvas.is_straighten_mode:
                current.set_draw_mode("SELECT_SHAPE")
            self.straighten_tool_act.blockSignals(True)
            self.straighten_tool_act.setChecked(False)
            self.straighten_tool_act.blockSignals(False)
            self.straighten_toolbar.setVisible(False)

    def activate_straighten_axis_tool(self, mode: str):
        if mode not in ("STRAIGHTEN_H", "STRAIGHTEN_V", "STRAIGHTEN_AUTO"):
            return
        self._straighten_axis_mode = mode
        for mk, btn in self._straighten_axis_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(mk == mode)
            btn.blockSignals(False)
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab):
            return
        self.toggle_straighten_mode(True)

    def _cancel_straighten_mode(self):
        self.toggle_straighten_mode(False)

    def _on_straighten_cancelled(self):
        self.straighten_tool_act.blockSignals(True)
        self.straighten_tool_act.setChecked(False)
        self.straighten_tool_act.blockSignals(False)
        self.straighten_toolbar.setVisible(False)

    def _on_straighten_line_completed(
        self,
        tab: EditorTab,
        p1: tuple[float, float],
        p2: tuple[float, float],
        axis: str,
    ):
        self._slider_commit_timer.stop()
        new_angle, resolved = tab.straighten_by_reference_line(p1, p2, axis=axis)
        self.update_adjustments_ui(tab)
        self.update_history_ui(tab)
        axis_es = "horizontal (0°)" if resolved == "horizontal" else "vertical (90°)"
        self.statusBar().showMessage(
            f"📏 Enderezado por eje {axis_es}: ángulo total {new_angle:+.2f}°",
            4500,
        )

    def nudge_straighten(self, delta_deg: float):
        self._slider_commit_timer.stop()
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab):
            return
        new_ang = round(max(-15.0, min(15.0, current.model.straighten_angle + float(delta_deg))), 2)
        current.set_reveal_params(straighten_angle=new_ang)
        current.commit_slider_change(f"Enderezado ({new_ang:+.1f}°)")
        self.update_adjustments_ui(current)
        self.update_history_ui(current)

    def reset_straighten_angle(self):
        self._slider_commit_timer.stop()
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab):
            return
        current.reset_straighten()
        self.update_adjustments_ui(current)
        self.update_history_ui(current)
        self.statusBar().showMessage("📏 Ángulo de enderezado restablecido a 0.0°", 3000)

    def _update_straighten_angle_label(self, angle_deg: float):
        if hasattr(self, "lbl_st_angle"):
            self.lbl_st_angle.setText(f" {angle_deg:+.1f}° ")

    def open_batch_dialog(self):
        initial_dir = self.folder_dock.current_folder if hasattr(self, "folder_dock") else ""
        if not initial_dir:
            current = self.tabs.currentWidget()
            if isinstance(current, EditorTab) and current.model.filepath:
                initial_dir = os.path.dirname(current.model.filepath)
        self.open_batch_dialog_for_folder(initial_dir)

    def open_batch_dialog_for_folder(self, initial_dir: str = ""):
        dlg = BatchRevealDialog(initial_dir=initial_dir or "", parent=self)
        dlg.exec()

    def open_ai_chat(self):
        """Opens and raises the floating AI Chat overlay anchored to the floating Lumen character."""
        self._reposition_floating_assistant()
        self.assistant_dock.show()
        self._reposition_floating_chat()
        self.assistant_dock.raise_()
        if hasattr(self, "assistant_mascot"):
            self.assistant_mascot.raise_()
        self.assistant_dock.chat_input.setFocus()

    def toggle_ai_chat(self):
        """Toggles the floating AI Chat card open/closed from the floating Lumen character."""
        if self.assistant_dock.isVisible():
            self.assistant_dock.setVisible(False)
        else:
            self.open_ai_chat()

    def _on_assistant_chat_visibility_changed(self, visible: bool):
        if hasattr(self, "assistant_mascot"):
            self.assistant_mascot.set_chat_open(visible)
            if visible:
                self._reposition_floating_chat()
                self.assistant_dock.raise_()
            self.assistant_mascot.raise_()

    def _on_mascot_quick_action(self, kind: str):
        if kind == "best_preset":
            self.open_ai_chat()
            self.assistant_dock.send_chat_message("Aplica el mejor preset para esta foto")
        elif kind == "auto_develop":
            self.trigger_auto_develop(True)
            self.assistant_mascot.set_mood("happy")
        elif kind == "auto_straighten":
            self.trigger_auto_straighten("auto")
            self.assistant_mascot.set_mood("happy")

    def _on_mascot_command_feedback(self, cmd: dict):
        if not hasattr(self, "assistant_mascot") or not isinstance(cmd, dict):
            return
        has_edit = bool(
            cmd.get("preset")
            or cmd.get("adjustments")
            or (cmd.get("action") in ("auto_develop", "clean_ai", "reset", "undo", "redo"))
            or any(
                (cmd.get("geometry") or {}).get(k)
                for k in ("auto_straighten", "crop_aspect", "crop_box", "rotate_90", "flip")
            )
        )
        if has_edit:
            self.assistant_mascot.set_mood("happy")

    def _reposition_floating_assistant(self):
        """Places the floating Lumen character in the bottom-right corner (or preserves user drag)."""
        if not hasattr(self, "assistant_mascot"):
            return
        m = self.assistant_mascot
        sb_h = self.statusBar().height() if self.statusBar() else 22
        min_y = 42
        max_x = max(8, self.width() - m.width() - 18)
        max_y = max(min_y, self.height() - m.height() - sb_h - 14)

        if m.user_positioned:
            rx, ry = m.rel_pos
            nx = int(round(8 + rx * max(0, max_x - 8)))
            ny = int(round(min_y + ry * max(0, max_y - min_y)))
            m.move(max(8, min(max_x, nx)), max(min_y, min(max_y, ny)))
        else:
            m.move(max_x, max_y)
        m.raise_()
        if self.assistant_dock.isVisible():
            self._reposition_floating_chat()

    def _reposition_floating_chat(self):
        """Anchors the floating chat card cleanly beside/above the floating Lumen character."""
        if not hasattr(self, "assistant_mascot") or not hasattr(self, "assistant_dock"):
            return
        m = self.assistant_mascot
        d = self.assistant_dock
        sb_h = self.statusBar().height() if self.statusBar() else 22

        card_w = min(385, max(325, self.width() - 32))
        card_h = min(635, max(430, self.height() - sb_h - 68))
        d.resize(card_w, card_h)

        # Anchor horizontally beside the mascot (left if mascot is on right half, else right)
        mx_center = m.x() + m.width() * 0.5
        if mx_center >= self.width() * 0.45:
            cx = m.x() - card_w - 10
            if cx < 10:
                cx = max(10, self.width() - card_w - 14)
        else:
            cx = m.x() + m.width() + 10
            if cx + card_w > self.width() - 10:
                cx = max(10, self.width() - card_w - 14)

        # Anchor vertically so bottom aligns near mascot bottom (or flips down if near top)
        cy = m.y() + m.height() - card_h
        min_y = 44
        max_y = max(min_y, self.height() - card_h - sb_h - 10)
        cy = max(min_y, min(max_y, cy))
        cx = max(10, min(max(10, self.width() - card_w - 10), cx))

        d.move(cx, cy)
        d.raise_()
        m.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._reposition_floating_assistant()

    def showEvent(self, event):
        super().showEvent(event)
        self._reposition_floating_assistant()

    def trigger_clean_ai_watermark(self):
        self._slider_commit_timer.stop()
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            if current.clean_ai_watermark():
                self.update_history_ui(current)
                self.refresh_reveal_panels(current)

    def get_active_photo_state(self) -> dict:
        """Returns the current photo state dictionary for the Qwen chat agent."""
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab):
            return {}
        m = current.model
        analysis = m.analyze_current_image() or {}
        from src.processing.llm_chat_agent import encode_image_for_vlm

        img_src = m.display_image if m.display_image is not None else m.original_image
        return {
            "active_preset": m.active_preset,
            "preset_intensity": m.preset_intensity,
            "ev": m.ev,
            "shadows": m.shadows,
            "highlights": m.highlights,
            "wb_temp": m.wb_temp,
            "denoise": m.denoise,
            "sharpen": m.sharpen,
            "clarity": m.clarity,
            "dehaze": m.dehaze,
            "vibrance": m.vibrance,
            "straighten_angle": m.straighten_angle,
            "brightness": m.brightness,
            "contrast": m.contrast,
            "saturation": m.saturation,
            "iso": m.iso,
            "source_resolution": m.source_resolution,
            "scene_type": analysis.get("scene_type", "Desconocida"),
            "recommended_preset": analysis.get("recommended_preset", "electric_chroma_hd"),
            "analysis": analysis,
            "image_data_uri": encode_image_for_vlm(img_src, max_side=512),
        }

    def on_chat_command_executed(self, cmd: dict):
        """
        Applies the structured V2 JSON command returned by the local Qwen chat agent:
        supports presets, all 13 studio adjustments, geometry (auto_straighten, crop_aspect,
        crop_box, rotate_90, flip), auto_develop, clean_ai, undo/redo/reset, and saving custom presets
        — either individually or combined in a single turn.
        """
        self._slider_commit_timer.stop()
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab) or not isinstance(cmd, dict):
            return

        action = str(cmd.get("action") or "update").lower()
        if action == "undo":
            self.undo_action()
            return
        if action == "redo":
            self.redo_action()
            return
        if action == "reset":
            self.reset_adjustments()
            return

        m = current.model
        preset_id = cmd.get("preset")
        intensity = cmd.get("preset_intensity")
        adj = {k: v for k, v in (cmd.get("adjustments") or {}).items() if v is not None}
        geom = dict(cmd.get("geometry") or {})
        save_as = cmd.get("save_preset_as")

        # Map legacy V1 action aliases into geometry block seamlessly
        if action == "smart_crop_1x1" and not geom.get("crop_aspect") and not geom.get("crop_box"):
            geom["crop_aspect"] = "1:1"
        if action == "auto_straighten":
            geom["auto_straighten"] = True

        has_geom = bool(
            geom.get("auto_straighten")
            or geom.get("crop_aspect") is not None
            or geom.get("crop_box") is not None
            or int(geom.get("rotate_90") or 0) != 0
            or geom.get("flip") is not None
        )
        has_global_op = action in ("auto_develop", "clean_ai")
        has_develop = bool(preset_id is not None or intensity is not None or adj or save_as)

        if not (has_geom or has_global_op or has_develop):
            return

        did_geom_or_clean = False

        # 1. Global operations that can also be combined with geometry/overrides
        if action == "clean_ai":
            m.clean_ai_watermark()
            did_geom_or_clean = True

        if action == "auto_develop":
            # Apply recommended preset unless the command explicitly specified a preset override
            m.auto_develop(apply_recommended_preset=(preset_id is None))

        # 2. Geometry operations (recorded in _geo_ops for native 24MP export)
        rot_angle = int(geom.get("rotate_90") or 0)
        if rot_angle in (90, -90, 180):
            m.rotate(rot_angle)
            did_geom_or_clean = True

        flip_dir = geom.get("flip")
        if flip_dir in ("horizontal", "vertical"):
            m.flip(horizontal=(flip_dir == "horizontal"))
            did_geom_or_clean = True

        if geom.get("auto_straighten"):
            m.auto_straighten()

        crop_box = geom.get("crop_box")
        crop_aspect = geom.get("crop_aspect")
        if isinstance(crop_box, (list, tuple)) and len(crop_box) == 4:
            if m.crop_normalized(tuple(float(v) for v in crop_box)):
                did_geom_or_clean = True
        elif isinstance(crop_aspect, str) and crop_aspect:
            if m.smart_crop_aspect(crop_aspect):
                did_geom_or_clean = True

        # 3. Preset + Intensity + 13 v3.0 Parametric Adjustments
        if has_develop:
            if preset_id is not None:
                target_int = float(intensity) if intensity is not None else m.preset_intensity
                m.set_preset(preset_id, intensity=target_int, push_history=False, sync_sliders=True)
            elif intensity is not None:
                m.set_preset(m.active_preset, intensity=float(intensity), push_history=False, sync_sliders=True)

            if adj.get("ev") is not None:
                m.ev = float(adj["ev"])
            if adj.get("shadows") is not None:
                m.shadows = float(adj["shadows"])
            if adj.get("highlights") is not None:
                m.highlights = float(adj["highlights"])
            if adj.get("wb_temp") is not None:
                m.wb_temp = float(adj["wb_temp"])
            if adj.get("denoise") is not None:
                m.denoise = float(adj["denoise"])
            if adj.get("sharpen") is not None:
                m.sharpen = float(adj["sharpen"])
            if adj.get("clarity") is not None:
                m.clarity = float(adj["clarity"])
            if adj.get("dehaze") is not None:
                m.dehaze = float(adj["dehaze"])
            if adj.get("vibrance") is not None:
                m.vibrance = float(adj["vibrance"])
            if adj.get("straighten_angle") is not None:
                m.straighten_angle = float(adj["straighten_angle"])

            if adj.get("brightness") is not None:
                m.brightness = float(adj["brightness"])
            if adj.get("contrast") is not None:
                m.contrast = float(adj["contrast"])
            if adj.get("saturation") is not None:
                m.saturation = float(adj["saturation"])

            if save_as:
                from src.processing.preset_engine import register_custom_preset

                eff = m._effective_slider_deltas()
                recipe = {
                    "base_preset": m.active_preset if not str(m.active_preset).startswith("custom_") else "none",
                    "ev": eff["ev"],
                    "shadows": eff["shadows"],
                    "highlights": eff["highlights"],
                    "wb_temp": eff["wb_temp"],
                    "wb_tint": eff["wb_tint"],
                    "denoise": eff["denoise"],
                    "sharpen": eff["sharpen"],
                    "clarity": eff["clarity"],
                    "dehaze": eff["dehaze"],
                    "vibrance": eff["vibrance"],
                    "brightness": eff["brightness"],
                    "contrast": eff["contrast"],
                    "saturation": eff["saturation"],
                }
                new_pid = register_custom_preset(
                    name=save_as,
                    recipe=recipe,
                    description=f"Preset personalizado ({save_as}) creado por chat IA.",
                )
                self._record_training_preference(
                    current,
                    event="custom_preset",
                    recipe=m.export_edit_recipe(include_geometry=False),
                    custom_preset_id=new_pid,
                    custom_preset_recipe=recipe,
                )
                m._reset_parameters()
                m.set_preset(new_pid, intensity=1.0, push_history=False, sync_sliders=True)
                m._invalidate_caches()
                self.preset_dock.refresh_preset_list(m.get_base_float_rgb())
                self.rebuild_filters_menu()

            m._update_display_image()
            m.push_state("Ajuste por Chat IA")

        current.update_canvas()
        self.update_adjustments_ui(current)
        if m.active_preset and m.active_preset != "none" and preset_id is not None:
            self.preset_dock.record_recent_preset(m.active_preset)
            self.rebuild_filters_menu()
        self.preset_dock.sync_from_model(m.active_preset, m.preset_intensity)
        self.update_history_ui(current)
        if did_geom_or_clean:
            self.refresh_reveal_panels(current)

    def set_draw_mode(self, mode):
        if mode != "AI_ERASE" and hasattr(self, "ai_erase_act") and self.ai_erase_act.isChecked():
            self.ai_erase_act.blockSignals(True)
            self.ai_erase_act.setChecked(False)
            self.ai_erase_act.blockSignals(False)
            self.ai_erase_toolbar.setVisible(False)
        if mode != "CROP" and hasattr(self, "crop_toolbar"):
            self.crop_toolbar.setVisible(False)
        if mode not in ("STRAIGHTEN_H", "STRAIGHTEN_V", "STRAIGHTEN_AUTO") and hasattr(self, "straighten_toolbar"):
            self.straighten_tool_act.blockSignals(True)
            self.straighten_tool_act.setChecked(False)
            self.straighten_tool_act.blockSignals(False)
            self.straighten_toolbar.setVisible(False)
        draw_actions = [
            self.actions["draw_select"],
            self.actions["draw_line"],
            self.actions["draw_arrow"],
            self.actions["draw_rect"],
            self.actions["draw_ellipse"],
            self.actions["draw_text"],
            self.actions["draw_pen"],
            self.actions["draw_eraser"],
        ]

        mode_map = {
            "SELECT_SHAPE": "draw_select",
            "DRAW_LINE": "draw_line",
            "DRAW_ARROW": "draw_arrow",
            "DRAW_RECT": "draw_rect",
            "DRAW_ELLIPSE": "draw_ellipse",
            "DRAW_TEXT": "draw_text",
            "DRAW_PEN": "draw_pen",
            "DRAW_ERASER": "draw_eraser",
        }

        target_key = mode_map.get(mode)

        for act in draw_actions:
            act.blockSignals(True)
            act.setChecked(False)
            act.blockSignals(False)

        if target_key:
            self.actions[target_key].blockSignals(True)
            self.actions[target_key].setChecked(True)
            self.actions[target_key].blockSignals(False)

        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.set_draw_mode(mode)
            if mode != "CROP":
                self.actions["crop"].setChecked(False)

    def choose_color(self):
        from PyQt6.QtWidgets import QColorDialog
        color = QColorDialog.getColor(self.current_color, self, "Choose Color")
        if color.isValid():
            self.current_color = color
            self.color_btn.setStyleSheet(
                f"background-color: {color.name()}; border: 1px solid #484f58; border-radius: 4px;"
            )
            self.update_tool_properties()

    def width_changed(self, value):
        self.current_width = value
        self.update_tool_properties()

    def update_tool_properties(self):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.set_tool_properties(self.current_color, self.current_width)

    def toggle_crop(self, checked):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            if checked:
                if self.ai_erase_act.isChecked():
                    self.ai_erase_act.setChecked(False)
                if self.straighten_tool_act.isChecked():
                    self.toggle_straighten_mode(False)
                current.canvas.set_guide_mode(self._guide_mode)
                current.canvas.set_show_center_lines(self._show_center_lines)
                current.canvas.crop_aspect_ratio = self._crop_aspect_ratio
                current.canvas.crop_aspect_label = self._crop_aspect_label
                current.set_draw_mode("CROP")
                self.set_draw_mode("CROP")
                self.actions["crop"].blockSignals(True)
                self.actions["crop"].setChecked(True)
                self.actions["crop"].blockSignals(False)
                self.crop_toolbar.setVisible(True)
                current.canvas.setFocus()
            else:
                current.set_draw_mode("SELECT_SHAPE")
                self.set_draw_mode("SELECT_SHAPE")
                self.crop_toolbar.setVisible(False)
        else:
            self.crop_toolbar.setVisible(False)

    # --- Configurable Composition Guides & Interactive Aspect-Ratio Crop ---
    def set_composition_guide_mode(self, mode: str):
        if mode not in ("thirds", "grid", "golden", "diagonals", "none"):
            return
        self._guide_mode = mode
        for combo in (self.crop_guide_combo, self.straighten_guide_combo, self.straighten_bar_guide_combo):
            idx = combo.findData(mode)
            if idx >= 0 and combo.currentIndex() != idx:
                combo.blockSignals(True)
                combo.setCurrentIndex(idx)
                combo.blockSignals(False)
        for m_key, act in self._guide_menu_actions.items():
            act.blockSignals(True)
            act.setChecked(m_key == mode)
            act.blockSignals(False)
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.canvas.set_guide_mode(mode)

    def set_show_center_guides(self, show: bool):
        self._show_center_lines = bool(show)
        for chk in (self.chk_crop_center, self.chk_straighten_center, self.chk_straighten_bar_center):
            if chk.isChecked() != self._show_center_lines:
                chk.blockSignals(True)
                chk.setChecked(self._show_center_lines)
                chk.blockSignals(False)
        if self._menu_center_guides_act is not None and self._menu_center_guides_act.isChecked() != self._show_center_lines:
            self._menu_center_guides_act.blockSignals(True)
            self._menu_center_guides_act.setChecked(self._show_center_lines)
            self._menu_center_guides_act.blockSignals(False)
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.canvas.set_show_center_lines(self._show_center_lines)

    def _on_pin_straighten_guides_toggled(self, checked: bool):
        self._pin_straighten_guides = bool(checked)
        if self.btn_pin_guides.isChecked() != self._pin_straighten_guides:
            self.btn_pin_guides.blockSignals(True)
            self.btn_pin_guides.setChecked(self._pin_straighten_guides)
            self.btn_pin_guides.blockSignals(False)
        if self._menu_pin_guides_act is not None and self._menu_pin_guides_act.isChecked() != self._pin_straighten_guides:
            self._menu_pin_guides_act.blockSignals(True)
            self._menu_pin_guides_act.setChecked(self._pin_straighten_guides)
            self._menu_pin_guides_act.blockSignals(False)
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.canvas.set_straighten_guide_active(self._pin_straighten_guides)

    def _set_live_straighten_guides(self, dragging: bool):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.canvas.set_guide_mode(self._guide_mode)
            current.canvas.set_show_center_lines(self._show_center_lines)
            current.canvas.set_straighten_guide_active(bool(dragging) or self._pin_straighten_guides)

    def select_crop_aspect_ratio(self, ratio: float | None, label: str = "Libre"):
        self._crop_aspect_ratio = float(ratio) if (ratio is not None and ratio > 0) else None
        self._crop_aspect_label = str(label or "Libre")
        for btn_lbl, btn in self._crop_ratio_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(btn_lbl == label)
            btn.blockSignals(False)
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            if current.canvas.mode != "CROP":
                self.toggle_crop(True)
            current.canvas.set_crop_aspect_ratio(self._crop_aspect_ratio, self._crop_aspect_label)

    def flip_crop_aspect_orientation(self):
        if self._crop_aspect_ratio is None or abs(self._crop_aspect_ratio - 1.0) < 1e-4:
            return
        inv = 1.0 / self._crop_aspect_ratio
        if ":" in self._crop_aspect_label:
            parts = self._crop_aspect_label.split(":", 1)
            new_label = f"{parts[1]}:{parts[0]}"
        else:
            new_label = self._crop_aspect_label
        self._crop_aspect_ratio = inv
        self._crop_aspect_label = new_label
        for btn_lbl, btn in self._crop_ratio_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(btn_lbl == new_label)
            btn.blockSignals(False)
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.canvas.set_crop_aspect_ratio(self._crop_aspect_ratio, self._crop_aspect_label)

    def auto_center_crop_selection(self):
        """Uses visual saliency to place the interactive crop frame on the main subject before committing."""
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab) or not current.model.original_image:
            return
        rgb_f = current.model.get_displayed_base_float_rgb()
        if rgb_f is None:
            return
        from src.processing.reveal_assistant import compute_smart_aspect_crop

        ratio = self._crop_aspect_ratio
        aspect_str = self._crop_aspect_label if (ratio is not None and ":" in self._crop_aspect_label) else "1:1"
        if ratio is None:
            self.select_crop_aspect_ratio(1.0, "1:1")
            aspect_str = "1:1"
        ih, iw = rgb_f.shape[:2]
        # Compute saliency-guided bounding box for exact chosen ratio
        if aspect_str in ("1:1", "4:5", "5:4", "3:2", "2:3", "16:9", "9:16"):
            x, y, cw, ch = compute_smart_aspect_crop(rgb_f, aspect_ratio=aspect_str)
            box_norm = (x / float(iw), y / float(ih), (x + cw) / float(iw), (y + ch) / float(ih))
            current.canvas.set_crop_aspect_ratio(self._crop_aspect_ratio, self._crop_aspect_label, box_norm=box_norm)
        else:
            # For 4:3 / 3:4 etc., find saliency center via 1:1 crop center and fit exact locked ratio around it
            x, y, cw, ch = compute_smart_aspect_crop(rgb_f, aspect_ratio="1:1")
            cx_n = (x + cw * 0.5) / float(iw)
            cy_n = (y + ch * 0.5) / float(ih)
            current.canvas.set_crop_aspect_ratio(
                self._crop_aspect_ratio,
                self._crop_aspect_label,
                center_norm=(cx_n, cy_n),
            )

    def apply_crop_current_tab(self):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            if current.canvas.apply_active_crop():
                self.update_adjustments_ui(current)
                self.refresh_reveal_panels(current)

    def _cancel_crop_mode(self):
        self.toggle_crop(False)
        self._on_crop_finished_or_cancelled()

    def _on_crop_finished_or_cancelled(self):
        self.crop_act.blockSignals(True)
        self.crop_act.setChecked(False)
        self.crop_act.blockSignals(False)
        self.crop_toolbar.setVisible(False)
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            self.update_adjustments_ui(current)

    # --- 100% Local AI Context-Aware Erase (LaMa ONNX) ---
    def _wire_tab_canvas_callbacks(self, tab: EditorTab) -> None:
        tab.canvas.set_guide_mode(self._guide_mode)
        tab.canvas.set_show_center_lines(self._show_center_lines)
        tab.canvas.set_straighten_guide_active(self._pin_straighten_guides)
        tab.canvas.crop_cancelled = self._on_crop_finished_or_cancelled
        tab.canvas.crop_applied = self._on_crop_finished_or_cancelled
        tab.canvas.ai_erase_requested = lambda strokes, t=tab: self.run_ai_inpaint(t, strokes)
        tab.canvas.ai_erase_mask_changed = self._on_ai_erase_mask_changed
        tab.canvas.ai_erase_brush_changed = self._on_canvas_ai_brush_changed
        tab.canvas.ai_erase_cancelled = self._on_ai_erase_cancelled
        tab.canvas.straighten_line_completed = (
            lambda p1, p2, axis, t=tab: self._on_straighten_line_completed(t, p1, p2, axis)
        )
        tab.canvas.straighten_cancelled = self._on_straighten_cancelled

    def toggle_ai_erase(self, checked: bool):
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab):
            self.ai_erase_toolbar.setVisible(False)
            return
        if checked:
            if self.crop_act.isChecked():
                self.toggle_crop(False)
            if self.straighten_tool_act.isChecked():
                self.toggle_straighten_mode(False)
            self.actions["crop"].blockSignals(True)
            self.actions["crop"].setChecked(False)
            self.actions["crop"].blockSignals(False)
            current.canvas.set_ai_erase_tool("rect" if self.btn_ai_rect.isChecked() else "brush")
            current.canvas.set_ai_erase_brush_radius(self.ai_brush_slider.value())
            current.set_draw_mode("AI_ERASE")
            self.ai_erase_toolbar.setVisible(True)
            self._on_ai_erase_mask_changed(len(current.canvas.ai_erase_strokes))
            current.canvas.setFocus()
        else:
            if current.canvas.mode == "AI_ERASE":
                current.set_draw_mode("SELECT_SHAPE")
            self.ai_erase_toolbar.setVisible(False)
            self._on_ai_erase_mask_changed(0)

    def _on_ai_erase_cancelled(self):
        self.ai_erase_act.blockSignals(True)
        self.ai_erase_act.setChecked(False)
        self.ai_erase_act.blockSignals(False)
        self.ai_erase_toolbar.setVisible(False)
        self._on_ai_erase_mask_changed(0)

    def _set_ai_erase_tool(self, tool: str):
        is_rect = tool == "rect"
        self.btn_ai_brush.setChecked(not is_rect)
        self.btn_ai_rect.setChecked(is_rect)
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.canvas.set_ai_erase_tool("rect" if is_rect else "brush")

    def _on_ai_brush_radius_changed(self, value: int):
        self.ai_brush_val_lbl.setText(f" {int(value)} px ")
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.canvas.set_ai_erase_brush_radius(value)

    def _on_canvas_ai_brush_changed(self, radius: int):
        self.ai_brush_slider.blockSignals(True)
        self.ai_brush_slider.setValue(int(radius))
        self.ai_brush_slider.blockSignals(False)
        self.ai_brush_val_lbl.setText(f" {int(radius)} px ")

    def _on_ai_erase_mask_changed(self, count: int):
        has_mask = int(count) > 0
        self.btn_ai_erase_apply.setEnabled(has_mask)
        self.btn_ai_erase_clear.setEnabled(has_mask)

    def _clear_ai_erase_mask(self):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.canvas.clear_ai_erase_mask()

    def apply_ai_erase_current_tab(self):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            strokes = current.canvas.get_ai_erase_strokes()
            if strokes:
                self.run_ai_inpaint(current, strokes)

    def run_ai_inpaint(
        self,
        tab: EditorTab,
        strokes: list[dict],
        auto_download: bool = True,
    ) -> tuple[bool, str]:
        """
        Executes 100% local context-aware AI object removal (LaMa ONNX + offline fallback)
        on a background QThread with animated progress modal and live elapsed timer.
        """
        if not isinstance(tab, EditorTab) or not strokes:
            return False, "noop"

        self._slider_commit_timer.stop()
        dlg = ExportProgressDialog(
            "",
            parent=self,
            title="Borrar y Rellenar con IA (100% Local)",
            header_text="🪄 Rellenando zonas según contexto (LaMa IA)",
            initial_stage="Preparando máscara y contexto local...",
        )
        worker = AIInpaintWorker(tab, strokes, auto_download=auto_download, parent=self)
        self._active_export_worker = worker
        result_box = {"img": None, "engine": "noop", "err": ""}

        def _on_done(inpainted_pil, engine_used: str, err: str) -> None:
            result_box["img"] = inpainted_pil
            result_box["engine"] = engine_used
            result_box["err"] = err
            dlg.finish()

        worker.progress_changed.connect(dlg.update_progress)
        worker.inpaint_finished.connect(_on_done)
        worker.start()
        dlg.exec()
        worker.wait(2000)
        self._active_export_worker = None

        elapsed = dlg.elapsed_seconds
        if result_box["img"] is not None:
            ok = tab.commit_ai_inpaint(result_box["img"], strokes, engine_used=result_box["engine"])
            if ok:
                self._sync_all_panels_from_tab(tab)
                engine_lbl = "LaMa ONNX local" if result_box["engine"] == "lama_onnx" else "relleno contextual OpenCV"
                self.statusBar().showMessage(
                    f"🪄 Zonas borradas y rellenadas ({engine_lbl}) en {elapsed:.1f} s · Ctrl+Z para deshacer",
                    5000,
                )
                return True, result_box["engine"]

        if result_box["err"]:
            logger.error(f"AI inpaint failed: {result_box['err']}")
            QMessageBox.warning(self, "Error en Borrar IA", f"No se pudo completar el relleno IA:\n{result_box['err']}")
        return False, result_box["engine"]

    def on_tab_changed(self):
        self._slider_commit_timer.stop()
        self.tab_ui_update()
        self.update_tool_properties()

    def slider_pressed(self):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.slider_pressed()

    def adjustments_changed(self):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            b = self.sl_brightness.value() / 100.0
            c = self.sl_contrast.value() / 100.0
            s = self.sl_saturation.value() / 100.0
            current.set_adjustments(b, c, s)

    def reveal_sliders_changed(self):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.set_reveal_params(
                ev=self.sl_ev.value() / 100.0,
                shadows=self.sl_shadows.value() / 100.0,
                highlights=self.sl_highlights.value() / 100.0,
                wb_temp=self.sl_wb_temp.value() / 100.0,
                denoise=self.sl_denoise.value() / 100.0,
                sharpen=self.sl_sharpen.value() / 100.0,
                clarity=self.sl_clarity.value() / 100.0,
                dehaze=self.sl_dehaze.value() / 100.0,
                vibrance=self.sl_vibrance.value() / 100.0,
                straighten_angle=self.sl_straighten.value() / 100.0,
            )
            self._update_straighten_angle_label(self.sl_straighten.value() / 100.0)

    def reset_adjustments(self):
        self._slider_commit_timer.stop()
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.reset_adjustments()
            self.reset_adjustments_ui()
            self.preset_dock.sync_from_model("none", 1.0)
            self.update_history_ui(current)

    def update_history_ui(self, tab):
        self._updating_history_ui = True
        try:
            self.history_list.clear()
            if not tab or not isinstance(tab, EditorTab):
                return

            timeline = tab.model.get_history_timeline()
            active_idx = tab.model.current_history_index

            for i, state in enumerate(timeline):
                desc = state.get("description", "Paso")
                is_current = i == active_idx
                is_future = i > active_idx

                prefix = "● " if is_current else "   "
                item = QListWidgetItem(f"{prefix}{i + 1}. {desc}")
                item.setData(Qt.ItemDataRole.UserRole, i)

                if is_current:
                    f = QFont()
                    f.setBold(True)
                    item.setFont(f)
                    item.setForeground(QColor("#ffffff"))
                elif is_future:
                    f = QFont()
                    f.setItalic(True)
                    item.setFont(f)
                    item.setForeground(QColor("#6e7681"))
                    item.setToolTip("Estado posterior — haz clic para volver a avanzar a este punto")
                else:
                    item.setForeground(QColor("#c9d1d9"))
                    item.setToolTip("Haz clic para restaurar la imagen en este punto")

                self.history_list.addItem(item)

            if 0 <= active_idx < self.history_list.count():
                self.history_list.setCurrentRow(active_idx)

            self.actions["undo"].setEnabled(active_idx > 0)
            self.actions["redo"].setEnabled(len(tab.model.redo_stack) > 0)
            self._save_tab_library_edit(tab)
            self._persist_tab_recipe(tab)
        finally:
            self._updating_history_ui = False

    def update_adjustments_ui(self, tab):
        if not tab:
            return
        sliders = [
            self.sl_brightness,
            self.sl_contrast,
            self.sl_saturation,
            self.sl_ev,
            self.sl_shadows,
            self.sl_highlights,
            self.sl_wb_temp,
            self.sl_denoise,
            self.sl_sharpen,
            self.sl_clarity,
            self.sl_dehaze,
            self.sl_vibrance,
            self.sl_straighten,
        ]
        for sl in sliders:
            sl.blockSignals(True)

        self.sl_brightness.setValue(int(round(tab.model.brightness * 100)))
        self.sl_contrast.setValue(int(round(tab.model.contrast * 100)))
        self.sl_saturation.setValue(int(round(tab.model.saturation * 100)))
        self.sl_ev.setValue(int(round(tab.model.ev * 100)))
        self.sl_shadows.setValue(int(round(tab.model.shadows * 100)))
        self.sl_highlights.setValue(int(round(tab.model.highlights * 100)))
        self.sl_wb_temp.setValue(int(round(tab.model.wb_temp * 100)))
        self.sl_denoise.setValue(int(round(tab.model.denoise * 100)))
        self.sl_sharpen.setValue(int(round(tab.model.sharpen * 100)))
        self.sl_clarity.setValue(int(round(tab.model.clarity * 100)))
        self.sl_dehaze.setValue(int(round(tab.model.dehaze * 100)))
        self.sl_vibrance.setValue(int(round(tab.model.vibrance * 100)))
        self.sl_straighten.setValue(int(round(tab.model.straighten_angle * 100)))

        for sl in sliders:
            sl.blockSignals(False)

        self._update_straighten_angle_label(tab.model.straighten_angle)
        self._refresh_slider_labels()

    def reset_adjustments_ui(self):
        sliders = [
            (self.sl_brightness, 100),
            (self.sl_contrast, 100),
            (self.sl_saturation, 100),
            (self.sl_ev, 0),
            (self.sl_shadows, 0),
            (self.sl_highlights, 0),
            (self.sl_wb_temp, 0),
            (self.sl_denoise, 0),
            (self.sl_sharpen, 0),
            (self.sl_clarity, 0),
            (self.sl_dehaze, 0),
            (self.sl_vibrance, 0),
            (self.sl_straighten, 0),
        ]
        for sl, val in sliders:
            sl.blockSignals(True)
            sl.setValue(val)
            sl.blockSignals(False)

        self._update_straighten_angle_label(0.0)
        self._refresh_slider_labels()
