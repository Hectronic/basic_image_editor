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
from PyQt6.QtGui import QAction, QIcon, QPalette, QColor, QFont

from src.processing.photo_versions import PhotoVersionStore
from src.ui.editor_tab import EditorTab
from src.ui.start_page import StartPageWidget
from src.ui.preset_gallery_dock import PresetGalleryDock
from src.ui.assistant_dock import RevealAssistantDock
from src.ui.batch_dialog import BatchRevealDialog
from src.ui.export_dialog import AIInpaintWorker, ExportImageWorker, ExportProgressDialog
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
        self._active_export_worker: ExportImageWorker | None = None
        self._guide_mode: str = "thirds"
        self._show_center_lines: bool = True
        self._pin_straighten_guides: bool = False
        self._crop_aspect_ratio: float | None = None
        self._crop_aspect_label: str = "Libre"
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
        self.setup_ui()
        self.setup_styling()

        self.recent_files = self.load_recents()

        # Open Start Page
        self.open_start_page()

        logger.info("Application started, main window initialized.")

    def setup_ui(self):
        # --- Single Clean Main Toolbar ---
        toolbar = QToolBar("Main Toolbar")
        toolbar.setMovable(False)
        toolbar.setIconSize(QSize(20, 20))
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)
        self.main_toolbar = toolbar

        open_act = QAction(QIcon.fromTheme("document-open"), "Abrir", self)
        open_act.setShortcut("Ctrl+O")
        open_act.setToolTip("Abrir imagen o archivo RAW (Ctrl+O)")
        open_act.triggered.connect(self.open_image_dialog)
        toolbar.addAction(open_act)

        open_folder_act = QAction("📁 Carpeta", self)
        open_folder_act.setShortcut("Ctrl+Shift+O")
        open_folder_act.setToolTip("Abrir carpeta completa de fotos/RAW para navegar y revelar (Ctrl+Shift+O)")
        open_folder_act.triggered.connect(self.open_folder_dialog)
        toolbar.addAction(open_folder_act)
        self.open_folder_act = open_folder_act

        self.toggle_folder_dock_act = QAction("🎞️ Tira", self)
        self.toggle_folder_dock_act.setCheckable(True)
        self.toggle_folder_dock_act.setChecked(False)
        self.toggle_folder_dock_act.setShortcut("Ctrl+B")
        self.toggle_folder_dock_act.setToolTip("Mostrar u ocultar el explorador de carpeta (Ctrl+B)")
        self.toggle_folder_dock_act.toggled.connect(self._on_toggle_folder_dock)
        toolbar.addAction(self.toggle_folder_dock_act)

        self.prev_folder_photo_act = QAction("Foto anterior", self)
        self.prev_folder_photo_act.setShortcut("Alt+Left")
        self.prev_folder_photo_act.triggered.connect(self.navigate_previous_folder_photo)
        self.addAction(self.prev_folder_photo_act)

        self.next_folder_photo_act = QAction("Foto siguiente", self)
        self.next_folder_photo_act.setShortcut("Alt+Right")
        self.next_folder_photo_act.triggered.connect(self.navigate_next_folder_photo)
        self.addAction(self.next_folder_photo_act)

        save_act = QAction(QIcon.fromTheme("document-save"), "Guardar", self)
        save_act.setShortcut("Ctrl+S")
        save_act.setToolTip("Exportar imagen revelada a resolución nativa 24MP (Ctrl+S)")
        save_act.triggered.connect(self.save_image)
        toolbar.addAction(save_act)
        self.actions["save"] = save_act

        save_version_act = QAction("🔖 +Versión", self)
        save_version_act.setShortcut("Ctrl+Shift+S")
        save_version_act.setToolTip("Guardar versión no destructiva (preset, ajustes y recorte) sin exportar JPG (Ctrl+Shift+S)")
        save_version_act.triggered.connect(self.save_current_photo_version)
        toolbar.addAction(save_version_act)
        self.actions["save_version"] = save_version_act

        batch_act = QAction("📂 Lote RAW", self)
        batch_act.setToolTip("Revelar sesión o lote de fotos RAW 24MP en paralelo (mismo motor que el CLI)")
        batch_act.triggered.connect(self.open_batch_dialog)
        toolbar.addAction(batch_act)
        self.batch_act = batch_act

        toolbar.addSeparator()

        # Undo / Redo (Icon-compact to keep toolbar calm)
        undo_act = QAction(QIcon.fromTheme("edit-undo"), "Deshacer", self)
        undo_act.setShortcut("Ctrl+Z")
        undo_act.setToolTip("Deshacer último cambio (Ctrl+Z)")
        undo_act.triggered.connect(self.undo_action)
        undo_act.setEnabled(False)
        toolbar.addAction(undo_act)
        self.actions["undo"] = undo_act

        redo_act = QAction(QIcon.fromTheme("edit-redo"), "Rehacer", self)
        redo_act.setShortcut("Ctrl+Shift+Z")
        redo_act.setToolTip("Rehacer cambio (Ctrl+Shift+Z)")
        redo_act.triggered.connect(self.redo_action)
        redo_act.setEnabled(False)
        toolbar.addAction(redo_act)
        self.actions["redo"] = redo_act

        toolbar.addSeparator()

        # Zoom & Geometry (Icon-only for clean visual rhythm)
        zoom_in_act = QAction(QIcon.fromTheme("zoom-in"), "+", self)
        zoom_in_act.setShortcut("Ctrl++")
        zoom_in_act.setToolTip("Acercar vista (Ctrl++)")
        zoom_in_act.triggered.connect(lambda: self.zoom(1.1))
        toolbar.addAction(zoom_in_act)
        self.actions["zoom_in"] = zoom_in_act

        zoom_out_act = QAction(QIcon.fromTheme("zoom-out"), "−", self)
        zoom_out_act.setShortcut("Ctrl+-")
        zoom_out_act.setToolTip("Alejar vista (Ctrl+-)")
        zoom_out_act.triggered.connect(lambda: self.zoom(0.9))
        toolbar.addAction(zoom_out_act)
        self.actions["zoom_out"] = zoom_out_act

        rot_left_act = QAction(QIcon.fromTheme("object-rotate-left"), "⟲", self)
        rot_left_act.setToolTip("Rotar 90° a la izquierda")
        rot_left_act.triggered.connect(lambda: self.rotate_image(90))
        toolbar.addAction(rot_left_act)
        self.actions["rotate_left"] = rot_left_act

        rot_right_act = QAction(QIcon.fromTheme("object-rotate-right"), "⟳", self)
        rot_right_act.setToolTip("Rotar 90° a la derecha")
        rot_right_act.triggered.connect(lambda: self.rotate_image(-90))
        toolbar.addAction(rot_right_act)
        self.actions["rotate_right"] = rot_right_act

        flip_h_act = QAction(QIcon.fromTheme("object-flip-horizontal"), "⇆", self)
        flip_h_act.setToolTip("Voltear horizontalmente")
        flip_h_act.triggered.connect(lambda: self.flip_image(True))
        toolbar.addAction(flip_h_act)
        self.actions["flip_h"] = flip_h_act

        flip_v_act = QAction(QIcon.fromTheme("object-flip-vertical"), "⇅", self)
        flip_v_act.setToolTip("Voltear verticalmente")
        flip_v_act.triggered.connect(lambda: self.flip_image(False))
        toolbar.addAction(flip_v_act)
        self.actions["flip_v"] = flip_v_act

        self.crop_act = QAction(QIcon.fromTheme("crop"), "Recortar", self)
        self.crop_act.setCheckable(True)
        self.crop_act.setToolTip("Recorte libre en lienzo (Enter para aplicar, Esc para cancelar)")
        self.crop_act.triggered.connect(self.toggle_crop)
        toolbar.addAction(self.crop_act)
        self.actions["crop"] = self.crop_act

        toolbar.addSeparator()

        # Smart Reveal Quick Actions
        auto_reveal_act = QAction("✨ Auto-Revelar", self)
        auto_reveal_act.setShortcut("Ctrl+R")
        auto_reveal_act.setToolTip("Auto-Revelar foto con asistente inteligente (Ctrl+R)")
        auto_reveal_act.triggered.connect(lambda: self.trigger_auto_develop(True))
        toolbar.addAction(auto_reveal_act)
        self.actions["auto_reveal"] = auto_reveal_act

        insta_crop_act = QAction("📐 1:1", self)
        insta_crop_act.setToolTip("Encuadre cuadrado inteligente 1:1")
        insta_crop_act.triggered.connect(self.trigger_smart_crop_1x1)
        toolbar.addAction(insta_crop_act)
        self.actions["insta_1x1"] = insta_crop_act

        straighten_act = QAction("📏 Enderezar", self)
        straighten_act.setToolTip("Detectar horizonte y enderezar automáticamente con Lanczos4")
        straighten_act.triggered.connect(self.trigger_auto_straighten)
        toolbar.addAction(straighten_act)
        self.actions["auto_straighten"] = straighten_act

        clean_ai_act = QAction("🛡️ Limpiar IA", self)
        clean_ai_act.setToolTip("Eliminar marcas de agua IA / C2PA")
        clean_ai_act.triggered.connect(self.trigger_clean_ai_watermark)
        toolbar.addAction(clean_ai_act)
        self.actions["clean_ai"] = clean_ai_act

        rembg_act = QAction("✂️ Fondo", self)
        rembg_act.setToolTip("Eliminar fondo de la imagen con IA")
        rembg_act.triggered.connect(self.remove_background)
        toolbar.addAction(rembg_act)
        self.actions["rembg"] = rembg_act

        self.ai_erase_act = QAction("🪄 Borrar IA", self)
        self.ai_erase_act.setCheckable(True)
        self.ai_erase_act.setChecked(False)
        self.ai_erase_act.setShortcut("Ctrl+E")
        self.ai_erase_act.setToolTip(
            "Seleccionar zonas con pincel o rectángulo para borrar y rellenar por contexto 100% local con LaMa IA (Ctrl+E)"
        )
        self.ai_erase_act.toggled.connect(self.toggle_ai_erase)
        toolbar.addAction(self.ai_erase_act)
        self.actions["ai_erase"] = self.ai_erase_act

        chat_ia_act = QAction("💬 Chat IA", self)
        chat_ia_act.setShortcut("Ctrl+Shift+I")
        chat_ia_act.setToolTip("Abrir y enfocar el Chat IA local integrado (Ctrl+Shift+I, sin Ollama)")
        chat_ia_act.triggered.connect(self.open_ai_chat)
        toolbar.addAction(chat_ia_act)
        self.actions["chat_ia"] = chat_ia_act

        toolbar.addSeparator()

        # Collapsible Annotation Bar Toggle (keeps UI uncluttered by default)
        self.toggle_draw_toolbar_act = QAction("✏️ Anotar", self)
        self.toggle_draw_toolbar_act.setCheckable(True)
        self.toggle_draw_toolbar_act.setChecked(False)
        self.toggle_draw_toolbar_act.setToolTip("Mostrar u ocultar herramientas de dibujo y anotación")
        self.toggle_draw_toolbar_act.toggled.connect(self._on_toggle_draw_toolbar)
        toolbar.addAction(self.toggle_draw_toolbar_act)
        self.actions["toggle_annotate"] = self.toggle_draw_toolbar_act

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

        # --- Left Docks: Tabified (Presets | Asistente IA) for spacious full-height panels ---
        self.preset_dock = PresetGalleryDock(self)
        self.preset_dock.preset_selected.connect(self.on_preset_selected)
        self.preset_dock.intensity_changed.connect(self.on_preset_intensity_changed)
        self.preset_dock.intensity_committed.connect(self.on_preset_intensity_committed)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.preset_dock)

        self.assistant_dock = RevealAssistantDock(self)
        self.assistant_dock.set_state_provider(self.get_active_photo_state)
        self.assistant_dock.auto_develop_requested.connect(self.trigger_auto_develop)
        self.assistant_dock.recommended_preset_requested.connect(self.on_recommended_preset_clicked)
        self.assistant_dock.smart_crop_1x1_requested.connect(self.trigger_smart_crop_1x1)
        self.assistant_dock.clean_ai_watermark_requested.connect(self.trigger_clean_ai_watermark)
        self.assistant_dock.chat_command_executed.connect(self.on_chat_command_executed)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.assistant_dock)

        # Tabify left docks so they never crush each other vertically
        self.tabifyDockWidget(self.preset_dock, self.assistant_dock)
        self.preset_dock.raise_()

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
        dock = QDockWidget("Revelado & Historial", self)
        dock.setMinimumWidth(285)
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
        sidebar = QWidget()
        scroll.setWidget(sidebar)
        dock.setWidget(scroll)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self.dock = dock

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

        # --- RAW / Reveal Parametric Sliders ---
        reveal_lbl = QLabel("Revelado Fotográfico")
        reveal_lbl.setStyleSheet("font-weight: 600; font-size: 13px; color: #f0f3f6; margin-top: 2px;")
        layout.addWidget(reveal_lbl)

        self.sl_ev = self.create_reveal_slider(
            layout, "Exposición", -1.5, 1.5, 0.0, fmt=lambda v: f"{v:+.2f} EV"
        )
        self.sl_shadows = self.create_reveal_slider(
            layout, "Sombras", -1.0, 1.0, 0.0, fmt=lambda v: f"{int(round(v * 100)):+d}%"
        )
        self.sl_highlights = self.create_reveal_slider(
            layout, "Altas Luces", -1.0, 1.0, 0.0, fmt=lambda v: f"{int(round(v * 100)):+d}%"
        )
        self.sl_wb_temp = self.create_reveal_slider(
            layout, "Temperatura WB", -1.0, 1.0, 0.0, fmt=lambda v: f"{int(round(v * 100)):+d}%"
        )
        self.sl_denoise = self.create_reveal_slider(
            layout, "Reducción de Ruido", 0.0, 1.0, 0.0, fmt=lambda v: f"{int(round(v * 100))}%"
        )
        self.sl_sharpen = self.create_reveal_slider(
            layout, "Nitidez HD", 0.0, 1.0, 0.0, fmt=lambda v: f"{int(round(v * 100))}%"
        )
        self.sl_clarity = self.create_reveal_slider(
            layout, "Claridad", 0.0, 1.0, 0.0, fmt=lambda v: f"{int(round(v * 100))}%"
        )
        self.sl_dehaze = self.create_reveal_slider(
            layout, "Antineblina", 0.0, 1.0, 0.0, fmt=lambda v: f"{int(round(v * 100))}%"
        )
        self.sl_vibrance = self.create_reveal_slider(
            layout, "Intensidad Color", -0.5, 1.0, 0.0, fmt=lambda v: f"{int(round(v * 100)):+d}%"
        )
        self.sl_straighten = self.create_reveal_slider(
            layout, "Enderezado", -15.0, 15.0, 0.0, fmt=lambda v: f"{v:+.1f}°"
        )
        self.sl_straighten.sliderPressed.connect(lambda: self._set_live_straighten_guides(True))
        self.sl_straighten.sliderReleased.connect(lambda: self._set_live_straighten_guides(False))

        # Compact configurable guides row right under Straighten slider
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
        layout.addLayout(guide_row)

        # Subtle section divider
        div2 = QFrame()
        div2.setFrameShape(QFrame.Shape.HLine)
        div2.setStyleSheet("color: #262b33; background-color: #262b33; max-height: 1px; border: none;")
        layout.addWidget(div2)

        # --- Collapsible Classic Adjustments (collapsed by default to reduce density) ---
        self.btn_toggle_classic = QPushButton("▸ Ajustes Clásicos (Brillo, Contraste, Saturación)")
        self.btn_toggle_classic.setCheckable(True)
        self.btn_toggle_classic.setChecked(False)
        self.btn_toggle_classic.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_classic.setStyleSheet(
            "QPushButton { background: transparent; color: #8b949e; border: none; "
            "text-align: left; font-weight: 600; font-size: 12px; padding: 4px 0px; }"
            "QPushButton:hover { color: #c9d1d9; }"
        )
        self.btn_toggle_classic.toggled.connect(self._on_toggle_classic_section)
        layout.addWidget(self.btn_toggle_classic)

        self.classic_container = QWidget()
        classic_layout = QVBoxLayout(self.classic_container)
        classic_layout.setContentsMargins(0, 4, 0, 0)
        classic_layout.setSpacing(8)

        self.sl_brightness = self.create_slider(
            classic_layout, "Brillo", 0.0, 2.0, 1.0, fmt=lambda v: f"{int(round(v * 100))}%"
        )
        self.sl_contrast = self.create_slider(
            classic_layout, "Contraste", 0.0, 2.0, 1.0, fmt=lambda v: f"{int(round(v * 100))}%"
        )
        self.sl_saturation = self.create_slider(
            classic_layout, "Saturación", 0.0, 2.0, 1.0, fmt=lambda v: f"{int(round(v * 100))}%"
        )
        self.classic_container.setVisible(False)
        layout.addWidget(self.classic_container)

        layout.addStretch()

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
        start_page = StartPageWidget(self.recent_files)
        start_page.file_opened.connect(self.handle_file_opened)
        start_page.folder_opened.connect(self.handle_folder_opened)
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
        if hasattr(self, "folder_dock"):
            self.folder_dock.shutdown()
        super().closeEvent(event)

    def open_image_dialog(self):
        file_filter = (
            "All Supported Photos (*.png *.jpg *.jpeg *.bmp *.tif *.tiff "
            "*.arw *.ARW *.cr2 *.CR2 *.cr3 *.CR3 *.nef *.NEF *.dng *.DNG *.raf *.RAF *.orf *.ORF);;"
            "RAW Photos (*.arw *.ARW *.cr2 *.CR2 *.cr3 *.CR3 *.nef *.NEF *.dng *.DNG *.raf *.RAF *.orf *.ORF);;"
            "Standard Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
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
            filename = os.path.basename(file_path)
            index = self.tabs.addTab(tab, filename)
            self.tabs.setCurrentIndex(index)
            self.update_recents(file_path)

            tab.history_updated.connect(lambda: self.update_history_ui(tab))
            self._wire_tab_canvas_callbacks(tab)
            self.update_history_ui(tab)
            self.refresh_reveal_panels(tab)
            return tab
        else:
            QMessageBox.warning(self, "Error", "Failed to load image.")
            return None

    def refresh_reveal_panels(self, tab: EditorTab):
        """Updates Preset Gallery thumbnails and Smart Assistant diagnosis for `tab`."""
        if not isinstance(tab, EditorTab):
            return
        base_rgb = tab.model.get_base_float_rgb()
        self.preset_dock.update_thumbnails(base_rgb, iso=tab.model.iso)
        self.preset_dock.sync_from_model(tab.model.active_preset, tab.model.preset_intensity)
        analysis = tab.model.analyze_current_image()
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
            label = f"🔖 {name}  ({summary})" if summary else f"🔖 {name}"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, v)
            item.setToolTip(f"{name}\n{summary}\nCreada: {v.get('created_at', '')}\nHaz clic para cargar esta versión")
            self.versions_list.addItem(item)

        if hasattr(self, "folder_dock") and self.folder_dock.current_folder:
            self.folder_dock.catalog_model.set_version_count(tab.model.filepath, len(versions))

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

        for i in range(self.tabs.count()):
            widget = self.tabs.widget(i)
            if isinstance(widget, StartPageWidget):
                widget.add_recent(path)
                break

    def load_recents(self):
        import json
        recents_path = os.path.expanduser("~/.image_editor_recents.json")
        if os.path.exists(recents_path):
            try:
                with open(recents_path, "r") as f:
                    return json.load(f)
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

        self.tabs.removeTab(index)
        if self.tabs.count() == 0:
            self.open_start_page()

    def tab_ui_update(self):
        current = self.tabs.currentWidget()
        is_editor = isinstance(current, EditorTab)

        for _name, action in self.actions.items():
            action.setEnabled(is_editor)

        self.dock.setVisible(is_editor)
        self.preset_dock.setVisible(is_editor)
        self.assistant_dock.setVisible(is_editor)
        self.draw_toolbar.setVisible(is_editor and self.toggle_draw_toolbar_act.isChecked())
        self.ai_erase_toolbar.setVisible(is_editor and self.ai_erase_act.isChecked())
        self.crop_toolbar.setVisible(is_editor and self.crop_act.isChecked())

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

    def save_image(self):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            suggested_path = ""
            if current.model.filepath:
                src_dir = os.path.dirname(current.model.filepath)
                stem = os.path.splitext(os.path.basename(current.model.filepath))[0]
                suffix = "_revelada.jpg" if current.model.is_raw else "_editada.jpg"
                suggested_path = os.path.join(src_dir, f"{stem}{suffix}")
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "Exportar Imagen (Resolución Nativa HD)",
                suggested_path,
                "JPG Files (*.jpg *.jpeg);;PNG Files (*.png);;TIFF Files (*.tif *.tiff)",
            )
            if file_path:
                self.export_image_to_path(current, file_path, show_completion_popup=True)

    def export_image_to_path(
        self,
        tab: EditorTab,
        file_path: str,
        show_completion_popup: bool = True,
    ) -> bool:
        """
        Exports `tab` asynchronously on a background QThread while displaying an animated
        progress bar and live elapsed timer counter (`ExportProgressDialog`).
        """
        if not isinstance(tab, EditorTab) or not file_path:
            return False

        dlg = ExportProgressDialog(file_path, parent=self)
        worker = ExportImageWorker(tab, file_path, parent=self)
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
            exp_sz = tab.model.last_exported_size
            size_txt = f" ({exp_sz[0]}×{exp_sz[1]})" if exp_sz else ""
            msg = f"Exportada{size_txt} en {elapsed:.1f} s → {os.path.basename(file_path)}"
            self.statusBar().showMessage(f"✅ {msg}", 5000)
            logger.info(f"Saved image to: {file_path}{size_txt} in {elapsed:.2f}s")
            if show_completion_popup:
                QMessageBox.information(
                    self,
                    "Exportación Completada",
                    f"Imagen guardada correctamente{size_txt} en {elapsed:.1f} s.",
                )
            return True

        err_detail = f"\n{result_box['err']}" if result_box["err"] else ""
        logger.error(f"Failed to save image to: {file_path}{err_detail}")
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

    def rotate_image(self, angle):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.rotate(angle)
            self.update_history_ui(current)
            self.refresh_reveal_panels(current)

    def flip_image(self, horizontal):
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.flip(horizontal)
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
                self.update_history_ui(current)
                self.refresh_reveal_panels(current)

    def trigger_auto_straighten(self):
        self._slider_commit_timer.stop()
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.auto_straighten()
            self.update_adjustments_ui(current)
            self.update_history_ui(current)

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
        """Shows and raises the local AI Chat dock and places focus directly in the chat input."""
        self.assistant_dock.show()
        self.assistant_dock.raise_()
        self.assistant_dock.chat_input.setFocus()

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
                m._reset_parameters()
                m.set_preset(new_pid, intensity=1.0, push_history=False, sync_sliders=True)
                m._invalidate_caches()
                self.preset_dock.refresh_preset_list(m.get_base_float_rgb())

            m._update_display_image()
            m.push_state("Ajuste por Chat IA")

        current.update_canvas()
        self.update_adjustments_ui(current)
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
        for combo in (self.crop_guide_combo, self.straighten_guide_combo):
            idx = combo.findData(mode)
            if idx >= 0 and combo.currentIndex() != idx:
                combo.blockSignals(True)
                combo.setCurrentIndex(idx)
                combo.blockSignals(False)
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.canvas.set_guide_mode(mode)

    def set_show_center_guides(self, show: bool):
        self._show_center_lines = bool(show)
        for chk in (self.chk_crop_center, self.chk_straighten_center):
            if chk.isChecked() != self._show_center_lines:
                chk.blockSignals(True)
                chk.setChecked(self._show_center_lines)
                chk.blockSignals(False)
        current = self.tabs.currentWidget()
        if isinstance(current, EditorTab):
            current.canvas.set_show_center_lines(self._show_center_lines)

    def _on_pin_straighten_guides_toggled(self, checked: bool):
        self._pin_straighten_guides = bool(checked)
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
        rgb_f = current.model.get_base_float_rgb()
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
                self.refresh_reveal_panels(current)

    def _cancel_crop_mode(self):
        self.toggle_crop(False)
        self._on_crop_finished_or_cancelled()

    def _on_crop_finished_or_cancelled(self):
        self.crop_act.blockSignals(True)
        self.crop_act.setChecked(False)
        self.crop_act.blockSignals(False)
        self.crop_toolbar.setVisible(False)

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

    def toggle_ai_erase(self, checked: bool):
        current = self.tabs.currentWidget()
        if not isinstance(current, EditorTab):
            self.ai_erase_toolbar.setVisible(False)
            return
        if checked:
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

        self._refresh_slider_labels()
