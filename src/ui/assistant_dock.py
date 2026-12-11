"""
Basic Image Editor - Floating Character Companion ("Lumen") & Local Qwen AI Chat (V2)
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

import html
import json
import math

from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QPushButton,
    QFrame,
    QTextBrowser,
    QLineEdit,
    QComboBox,
    QInputDialog,
    QMenu,
    QGraphicsDropShadowEffect,
)
from PyQt6.QtCore import Qt, QPoint, QPointF, QRectF, QThread, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)

from src.processing.chat_feedback_store import ChatFeedbackStore
from src.processing.preset_engine import get_preset_metadata
from src.processing.llm_chat_agent import (
    get_model_display_name,
    get_model_status,
    list_embedded_qwen_models,
    query_qwen_agent,
    select_best_local_model,
    summarize_command_badges,
)


class LLMChatWorker(QThread):
    """Background worker thread so embedded Qwen GGUF auto-download & inference never block the Qt GUI."""

    response_ready = pyqtSignal(dict)
    download_progress = pyqtSignal(int, int)

    def __init__(self, user_message: str, state: dict, model_name: str, history: list[dict], parent=None):
        super().__init__(parent)
        self.user_message = user_message
        self.state = state
        self.model_name = model_name
        self.history = list(history)
        self._last_pct = -1

    def _on_progress(self, downloaded: int, total: int):
        pct = int((downloaded * 100) // total) if total > 0 else 0
        if pct != self._last_pct:
            self._last_pct = pct
            self.download_progress.emit(downloaded, total)

    def run(self):
        result = query_qwen_agent(
            user_message=self.user_message,
            state=self.state,
            model_name=self.model_name,
            history=self.history,
            progress_callback=self._on_progress,
        )
        self.response_ready.emit(result)


class FloatingAssistantMascot(QWidget):
    """
    Interactive, draggable floating studio character ("Lumen") anchored by default
    in the bottom-right corner of the main window. Clicking toggles the floating
    AI chat overlay; dragging repositions the character anywhere inside the window.
    """

    clicked = pyqtSignal()
    position_changed = pyqtSignal()
    reset_corner_requested = pyqtSignal()
    quick_action_requested = pyqtSignal(str)  # "best_preset" | "auto_develop" | "auto_straighten"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(88, 98)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setToolTip(
            "Lumen · Asistente IA\n"
            "• Clic: abrir / ocultar chat de revelado\n"
            "• Arrastrar: mover a cualquier lugar\n"
            "• Doble clic o clic derecho: acciones rápidas / volver a la esquina"
        )

        self.mood: str = "idle"  # "idle" | "thinking" | "happy"
        self.chat_open: bool = False
        self.user_positioned: bool = False
        self.rel_pos: tuple[float, float] = (1.0, 1.0)

        self._hovered = False
        self._pressing = False
        self._dragging = False
        self._press_global = QPoint()
        self._drag_offset = QPoint()
        self._phase = 0.0
        self._blink_frames = 0
        self._tick_count = 0

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(45)
        self._anim_timer.timeout.connect(self._on_anim_tick)
        self._anim_timer.start()

        self._happy_timer = QTimer(self)
        self._happy_timer.setSingleShot(True)
        self._happy_timer.timeout.connect(self._end_happy_mood)

    def set_mood(self, mood: str):
        if mood in ("idle", "thinking", "happy"):
            self.mood = mood
            if mood == "happy":
                self._happy_timer.start(1600)
            else:
                self._happy_timer.stop()
            self.update()

    def _end_happy_mood(self):
        if self.mood == "happy":
            self.mood = "idle"
            self.update()

    def set_chat_open(self, is_open: bool):
        self.chat_open = bool(is_open)
        self.update()

    def _on_anim_tick(self):
        self._tick_count += 1
        step = 0.22 if self.mood == "thinking" else 0.11
        self._phase = (self._phase + step) % (2.0 * math.pi)
        if self.mood == "idle" and self._tick_count % 95 == 0:
            self._blink_frames = 3
        elif self._blink_frames > 0:
            self._blink_frames -= 1
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressing = True
            self._dragging = False
            self._press_global = event.globalPosition().toPoint()
            self._drag_offset = event.position().toPoint()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._pressing and (event.buttons() & Qt.MouseButton.LeftButton):
            gpos = event.globalPosition().toPoint()
            if not self._dragging and (gpos - self._press_global).manhattanLength() > 5:
                self._dragging = True
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            if self._dragging and self.parentWidget() is not None:
                pw = self.parentWidget()
                target = self.mapToParent(event.position().toPoint() - self._drag_offset)
                min_y = 42
                max_x = max(8, pw.width() - self.width() - 8)
                max_y = max(min_y, pw.height() - self.height() - 26)
                nx = max(8, min(max_x, target.x()))
                ny = max(min_y, min(max_y, target.y()))
                self.move(nx, ny)
                self.user_positioned = True
                span_x = max(1.0, float(max_x - 8))
                span_y = max(1.0, float(max_y - min_y))
                self.rel_pos = ((nx - 8) / span_x, (ny - min_y) / span_y)
                self.position_changed.emit()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._pressing:
            was_dragging = self._dragging
            self._pressing = False
            self._dragging = False
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            if not was_dragging:
                self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.user_positioned = False
            self.reset_corner_requested.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background: #181b20; color: #e6edf3; border: 1px solid #30363d; padding: 4px; }"
            "QMenu::item { padding: 6px 14px; border-radius: 4px; }"
            "QMenu::item:selected { background: #1f6feb; color: #ffffff; }"
        )
        act_toggle = menu.addAction("💬 Ocultar Chat" if self.chat_open else "💬 Abrir Chat IA")
        menu.addSeparator()
        act_best = menu.addAction("🎯 Aplicar mejor preset")
        act_auto = menu.addAction("✨ Auto-Revelar foto")
        act_straighten = menu.addAction("📏 Enderezar horizonte")
        menu.addSeparator()
        act_reset = menu.addAction("📍 Volver a esquina inferior derecha")
        act_reset.setEnabled(self.user_positioned)

        chosen = menu.exec(event.globalPos())
        if chosen == act_toggle:
            self.clicked.emit()
        elif chosen == act_best:
            self.quick_action_requested.emit("best_preset")
        elif chosen == act_auto:
            self.quick_action_requested.emit("auto_develop")
        elif chosen == act_straighten:
            self.quick_action_requested.emit("auto_straighten")
        elif chosen == act_reset:
            self.user_positioned = False
            self.reset_corner_requested.emit()

    def enterEvent(self, event):
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        bob = math.sin(self._phase) * (1.8 if self.mood == "thinking" else 2.6)
        cx = self.width() * 0.5
        cy = 38.0 + bob
        r_body = 27.0

        if self.mood == "thinking":
            accent = QColor("#f2cc60")
            accent_glow = QColor(242, 204, 96, 115)
        elif self.mood == "happy":
            accent = QColor("#3fb950")
            accent_glow = QColor(63, 185, 80, 120)
        elif self.chat_open or self._hovered:
            accent = QColor("#58a6ff")
            accent_glow = QColor(88, 166, 255, 115)
        else:
            accent = QColor("#388bfd")
            accent_glow = QColor(56, 139, 253, 82)

        # Ground shadow
        shadow_grad = QRadialGradient(cx, 72.0, 26.0)
        shadow_grad.setColorAt(0.0, QColor(0, 0, 0, 110))
        shadow_grad.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(shadow_grad))
        painter.drawEllipse(QPointF(cx, 72.0), 26.0, 7.0)

        # Outer studio aura
        aura_r = r_body + (12.0 if (self._hovered or self.mood == "thinking") else 9.0)
        aura = QRadialGradient(cx, cy, aura_r)
        aura.setColorAt(0.45, accent_glow)
        aura.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setBrush(QBrush(aura))
        painter.drawEllipse(QPointF(cx, cy), aura_r, aura_r)

        # Top studio antenna / shutter crown
        painter.setPen(QPen(accent, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(cx, cy - r_body + 1.0), QPointF(cx, cy - r_body - 6.5))
        painter.setBrush(accent)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy - r_body - 7.5), 3.3, 3.3)

        # Character rounded titanium camera-spirit body
        body_grad = QLinearGradient(cx - r_body, cy - r_body, cx + r_body, cy + r_body)
        body_grad.setColorAt(0.0, QColor("#2a3240"))
        body_grad.setColorAt(0.55, QColor("#181d26"))
        body_grad.setColorAt(1.0, QColor("#0f1319"))
        painter.setBrush(QBrush(body_grad))
        painter.setPen(QPen(accent, 2.1))
        painter.drawEllipse(QPointF(cx, cy), r_body, r_body)

        # Inner dark visor / lens bezel
        visor_rect = QRectF(cx - 18.5, cy - 11.5, 37.0, 23.0)
        painter.setBrush(QColor("#0a0e14"))
        painter.setPen(QPen(QColor("#303846"), 1.2))
        painter.drawRoundedRect(visor_rect, 11.0, 11.0)

        # Expressive glowing eyes
        eye_y = cy - 0.5
        left_x = cx - 7.5
        right_x = cx + 7.5
        if self.mood == "happy":
            painter.setPen(QPen(QColor("#7ee787"), 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for ex in (left_x, right_x):
                arc = QPainterPath()
                arc.moveTo(ex - 4.0, eye_y + 1.5)
                arc.quadTo(ex, eye_y - 4.5, ex + 4.0, eye_y + 1.5)
                painter.drawPath(arc)
        elif self.mood == "thinking":
            # Animated glowing thinking dots
            for idx, dx in enumerate((-8.0, 0.0, 8.0)):
                pulse = 0.45 + 0.55 * max(0.0, math.sin(self._phase * 1.8 - idx * 1.1))
                col = QColor(242, 204, 96, int(110 + 145 * pulse))
                painter.setBrush(col)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(QPointF(cx + dx, eye_y), 2.3 + 0.8 * pulse, 2.3 + 0.8 * pulse)
        elif self._blink_frames > 0:
            painter.setPen(QPen(QColor("#79c0ff"), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            for ex in (left_x, right_x):
                painter.drawLine(QPointF(ex - 4.0, eye_y), QPointF(ex + 4.0, eye_y))
        else:
            eye_col = QColor("#a5d6ff") if self._hovered else QColor("#79c0ff")
            eh = 4.6 if self._hovered else 4.0
            painter.setBrush(eye_col)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(left_x, eye_y), 3.3, eh)
            painter.drawEllipse(QPointF(right_x, eye_y), 3.3, eh)
            # Crisp catchlights
            painter.setBrush(QColor("#ffffff"))
            painter.drawEllipse(QPointF(left_x - 1.0, eye_y - 1.4), 1.1, 1.1)
            painter.drawEllipse(QPointF(right_x - 1.0, eye_y - 1.4), 1.1, 1.1)

        # Tiny status indicator dot (chat active / ready)
        dot_col = QColor("#3fb950") if self.chat_open else accent
        painter.setBrush(dot_col)
        painter.setPen(QPen(QColor("#0d1117"), 1.6))
        painter.drawEllipse(QPointF(cx + r_body - 4.0, cy - r_body + 6.0), 4.6, 4.6)

        # Compact floating label pill underneath
        if self.mood == "thinking":
            pill_txt = "Pensando…"
        elif self.mood == "happy":
            pill_txt = "✓ Aplicado"
        elif self.chat_open:
            pill_txt = "Lumen ▾"
        else:
            pill_txt = "Lumen IA"

        pill_rect = QRectF(7.0, 74.0, self.width() - 14.0, 20.0)
        painter.setBrush(QColor(18, 22, 29, 232))
        painter.setPen(QPen(accent if (self.chat_open or self._hovered) else QColor("#30363d"), 1.1))
        painter.drawRoundedRect(pill_rect, 9.5, 9.5)

        font = painter.font()
        font.setPointSize(8)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#f0f6fc"))
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, pill_txt)


class RevealAssistantDock(QFrame):
    """
    Floating Smart Assistant & 100% Embedded Local Qwen AI Chat Overlay (zero Ollama):
    - Opens as a floating dark-studio card anchored to the draggable `FloatingAssistantMascot`
    - Compact scene summary with on-demand collapsible histogram diagnostics
    - 1-click quick tools (Auto-Develop + 2x2 actions)
    - First-class local GGUF Chat with live engine status, quick-prompt chips,
      applied-change badges, optional JSON inspector, and clear history
    """

    auto_develop_requested = pyqtSignal(bool)
    recommended_preset_requested = pyqtSignal(str)
    smart_crop_1x1_requested = pyqtSignal()
    clean_ai_watermark_requested = pyqtSignal()
    chat_command_executed = pyqtSignal(dict)
    feedback_rated = pyqtSignal(str, int)
    visibilityChanged = pyqtSignal(bool)
    chat_busy_changed = pyqtSignal(bool)

    QUICK_PROMPTS = [
        ("✨ Auto-revelar foto", "Haz un auto-revelado completo de esta foto"),
        ("🎯 Mejor preset", "Aplica el mejor preset para esta foto"),
        ("💡 Sugerir presets", "Sugiéreme los mejores presets para esta foto"),
        ("📏 Enderezar", "Endereza el horizonte automáticamente"),
        ("📐 Encuadre 1:1", "Recorta en formato cuadrado 1:1"),
        ("☀️ Solo luz", "Ajusta solo la luz, sombras y altas luces sin cambiar el color"),
        ("🛡️ Limpiar IA", "Limpia marcas de agua IA y metadatos C2PA"),
        ("↩ Deshacer", "Deshacer el último cambio"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("floatingAssistantCard")
        self.setMinimumWidth(330)
        self.setStyleSheet(
            """
            QFrame#floatingAssistantCard {
                background-color: #13161c;
                border: 1px solid #30363d;
                border-radius: 14px;
            }
            """
        )
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(28)
        shadow.setOffset(0, 8)
        shadow.setColor(QColor(0, 0, 0, 170))
        self.setGraphicsEffect(shadow)

        self.recommended_preset_id = "electric_chroma_hd"
        self.last_analysis = None
        self.chat_history: list[dict] = []
        self.last_command: dict | None = None
        self.last_interaction_id: str | None = None
        self.feedback_store = ChatFeedbackStore()
        self._active_worker: LLMChatWorker | None = None
        self._state_provider = None
        self._quick_chip_buttons: list[QPushButton] = []
        self._suggestion_buttons: list[QPushButton] = []
        self._header_dragging = False
        self._header_drag_offset = QPoint()

        self._toggle_view_action = QAction("💬 Chat IA (Lumen)", self)
        self._toggle_view_action.setCheckable(True)
        self._toggle_view_action.setChecked(False)
        self._toggle_view_action.toggled.connect(self.setVisible)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(7)

        # --- 1. Integrated Floating Header (Title + Compact Model Selector + Window Controls) ---
        header_bar = QFrame()
        header_bar.setObjectName("floatingHeader")
        header_bar.setStyleSheet(
            "QFrame#floatingHeader { background-color: #1a1f27; border: 1px solid #2b323d; border-radius: 10px; }"
        )
        header_bar.setCursor(Qt.CursorShape.OpenHandCursor)
        header_bar.installEventFilter(self)
        self._header_bar = header_bar

        hdr_outer = QVBoxLayout(header_bar)
        hdr_outer.setContentsMargins(10, 7, 8, 7)
        hdr_outer.setSpacing(5)

        hdr_top = QHBoxLayout()
        hdr_top.setSpacing(6)

        hdr_dot = QLabel("●")
        hdr_dot.setStyleSheet("color: #58a6ff; font-size: 11px; border: none; background: transparent;")
        hdr_top.addWidget(hdr_dot)

        hdr_title = QLabel("Lumen IA")
        hdr_title.setStyleSheet(
            "color: #f0f6fc; font-weight: 700; font-size: 13px; border: none; background: transparent;"
        )
        hdr_top.addWidget(hdr_title)

        self.btn_toggle_json = QPushButton("{ }")
        self.btn_toggle_json.setCheckable(True)
        self.btn_toggle_json.setToolTip("Mostrar u ocultar el JSON estructurado que devuelve el modelo")
        self.btn_toggle_json.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_json.setStyleSheet(
            "QPushButton { background: #13161c; color: #8b949e; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 2px 6px; font-size: 10px; font-family: monospace; }"
            "QPushButton:checked { background: #1f3a5f; color: #79c0ff; border-color: #388bfd; }"
        )
        hdr_top.addStretch()
        hdr_top.addWidget(self.btn_toggle_json)

        self.btn_clear_chat = QPushButton("🗑️")
        self.btn_clear_chat.setToolTip("Limpiar conversación del chat (no modifica la foto)")
        self.btn_clear_chat.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_clear_chat.setStyleSheet(
            "QPushButton { background: #13161c; color: #8b949e; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 2px 6px; font-size: 10px; }"
            "QPushButton:hover { color: #f85149; border-color: #f85149; }"
        )
        self.btn_clear_chat.clicked.connect(self.clear_chat_history)
        hdr_top.addWidget(self.btn_clear_chat)

        self.btn_minimize_chat = QPushButton("—")
        self.btn_minimize_chat.setFixedSize(22, 22)
        self.btn_minimize_chat.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_minimize_chat.setToolTip("Minimizar al personaje flotante")
        self.btn_minimize_chat.setStyleSheet(
            "QPushButton { background: transparent; color: #8b949e; border: none; border-radius: 4px; font-weight: 700; }"
            "QPushButton:hover { background: #29303b; color: #ffffff; }"
        )
        self.btn_minimize_chat.clicked.connect(lambda: self.setVisible(False))
        hdr_top.addWidget(self.btn_minimize_chat)

        self.btn_close_chat = QPushButton("✕")
        self.btn_close_chat.setFixedSize(22, 22)
        self.btn_close_chat.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close_chat.setToolTip("Cerrar chat flotante (Esc)")
        self.btn_close_chat.setStyleSheet(
            "QPushButton { background: transparent; color: #8b949e; border: none; border-radius: 4px; font-weight: 700; }"
            "QPushButton:hover { background: #3b1c20; color: #ff7b72; }"
        )
        self.btn_close_chat.clicked.connect(lambda: self.setVisible(False))
        hdr_top.addWidget(self.btn_close_chat)
        hdr_outer.addLayout(hdr_top)

        # Compact integrated model & live status bar inside header
        model_row = QHBoxLayout()
        model_row.setSpacing(6)
        self.model_combo = QComboBox()
        self.model_combo.setToolTip(
            "Modelos Lumen fine-tuneados para revelado fotográfico, 100% en local (sin Ollama):\n"
            "• Lumen Visión (3B): multimodal, ve directamente la imagen + texto (~2.5 GB)\n"
            "• Lumen Robusta: máxima precisión en multi-comando y geometría (~940 MB)\n"
            "• Lumen Ligera: rápida y compacta para equipos modestos (~380 MB)"
        )
        self.model_combo.setStyleSheet(
            "QComboBox { background: #13161c; color: #c9d1d9; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 2px 7px; font-size: 10px; }"
        )
        for m in list_embedded_qwen_models():
            self.model_combo.addItem(m)

        best_model = select_best_local_model()
        idx_best = self.model_combo.findText(best_model)
        if idx_best >= 0:
            self.model_combo.setCurrentIndex(idx_best)
        self.model_combo.currentTextChanged.connect(self._refresh_model_status)
        model_row.addWidget(self.model_combo, stretch=1)
        hdr_outer.addLayout(model_row)

        self.model_status_lbl = QLabel("")
        self.model_status_lbl.setWordWrap(True)
        self.model_status_lbl.setStyleSheet("color: #8b949e; font-size: 10px; border: none; background: transparent;")
        hdr_outer.addWidget(self.model_status_lbl)
        self._refresh_model_status(self.model_combo.currentText())
        layout.addWidget(header_bar)

        # --- 2. Compact Integrated Scene Context Pill (with collapsible histogram details) ---
        diag_frame = QFrame()
        diag_frame.setStyleSheet(
            "QFrame#diagCard { background-color: #171b22; border: 1px solid #252b34; border-radius: 8px; }"
        )
        diag_frame.setObjectName("diagCard")
        diag_layout = QVBoxLayout(diag_frame)
        diag_layout.setContentsMargins(9, 5, 9, 5)
        diag_layout.setSpacing(2)

        top_diag_row = QHBoxLayout()
        top_diag_row.setSpacing(6)
        self.scene_lbl = QLabel("Sin imagen cargada")
        self.scene_lbl.setWordWrap(True)
        self.scene_lbl.setStyleSheet("color: #e6edf3; font-weight: 600; font-size: 11px; border: none;")
        top_diag_row.addWidget(self.scene_lbl, stretch=1)

        self.btn_toggle_details = QPushButton("Detalles ▾")
        self.btn_toggle_details.setCheckable(True)
        self.btn_toggle_details.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_details.setStyleSheet(
            "QPushButton { background: transparent; color: #58a6ff; border: none; font-size: 10px; padding: 1px 4px; }"
            "QPushButton:hover { color: #79c0ff; }"
        )
        self.btn_toggle_details.toggled.connect(self._toggle_details)
        top_diag_row.addWidget(self.btn_toggle_details)
        diag_layout.addLayout(top_diag_row)

        self.summary_lbl = QLabel("Abre una foto para recibir sugerencias automáticas.")
        self.summary_lbl.setWordWrap(True)
        self.summary_lbl.setStyleSheet("color: #8b949e; font-size: 10px; border: none;")
        diag_layout.addWidget(self.summary_lbl)

        self.details_container = QWidget()
        details_layout = QVBoxLayout(self.details_container)
        details_layout.setContentsMargins(0, 4, 0, 2)
        details_layout.setSpacing(3)

        self.metrics_lbl = QLabel("")
        self.metrics_lbl.setWordWrap(True)
        self.metrics_lbl.setStyleSheet("color: #b1bac4; font-size: 10px; border: none;")
        details_layout.addWidget(self.metrics_lbl)

        self.tips_lbl = QLabel("")
        self.tips_lbl.setWordWrap(True)
        self.tips_lbl.setStyleSheet("color: #7ee787; font-size: 10px; border: none;")
        details_layout.addWidget(self.tips_lbl)

        self.details_container.setVisible(False)
        diag_layout.addWidget(self.details_container)
        layout.addWidget(diag_frame)

        # Compatibility action triggers (surfaced conversationally as next-message suggestions)
        self.btn_auto_reveal = QPushButton("✨ Auto-Revelar Foto", self)
        self.btn_auto_reveal.hide()
        self.btn_auto_reveal.clicked.connect(lambda: self.auto_develop_requested.emit(True))

        self.btn_apply_recommended = QPushButton("🎨 Preset Sugerido", self)
        self.btn_apply_recommended.hide()
        self.btn_apply_recommended.clicked.connect(
            lambda: self.recommended_preset_requested.emit(self.recommended_preset_id)
        )

        self.btn_auto_base_only = QPushButton("☀️ Solo Luz", self)
        self.btn_auto_base_only.hide()
        self.btn_auto_base_only.clicked.connect(lambda: self.auto_develop_requested.emit(False))

        self.btn_insta_1x1 = QPushButton("📐 Encuadre 1:1", self)
        self.btn_insta_1x1.hide()
        self.btn_insta_1x1.clicked.connect(self.smart_crop_1x1_requested.emit)

        self.btn_clean_ai = QPushButton("🛡️ Limpiar IA", self)
        self.btn_clean_ai.hide()
        self.btn_clean_ai.clicked.connect(self.clean_ai_watermark_requested.emit)

        # --- 3. Spacious Main Conversational Stream ---
        self.chat_browser = QTextBrowser()
        self.chat_browser.setOpenExternalLinks(False)
        self.chat_browser.setOpenLinks(False)
        self.chat_browser.anchorClicked.connect(self._on_chat_anchor_clicked)
        self.chat_browser.setMinimumHeight(180)
        self.chat_browser.setStyleSheet(
            "QTextBrowser { background-color: #16191e; color: #d0d7de; "
            "border: 1px solid #262b33; border-radius: 9px; padding: 10px; font-size: 12px; }"
        )
        self._append_welcome_message()
        layout.addWidget(self.chat_browser, stretch=1)

        # --- 4. Compact Feedback & Rating Strip ---
        rating_row = QHBoxLayout()
        rating_row.setSpacing(5)

        self.btn_rate_up = QPushButton("👍 Útil")
        self.btn_rate_up.setCheckable(True)
        self.btn_rate_up.setEnabled(False)
        self.btn_rate_up.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_rate_up.setToolTip("Marcar la última respuesta como útil para incluirla en futuros entrenamientos")
        self.btn_rate_up.setStyleSheet(
            "QPushButton { background: #181b20; color: #8b949e; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 2px 7px; font-size: 10px; }"
            "QPushButton:hover:enabled { color: #7ee787; border-color: #2ea043; }"
            "QPushButton:checked { background: #163322; color: #7ee787; border-color: #2ea043; font-weight: 600; }"
            "QPushButton:disabled { color: #484f58; border-color: #21262d; }"
        )
        self.btn_rate_up.clicked.connect(lambda: self._rate_latest(1))
        rating_row.addWidget(self.btn_rate_up)

        self.btn_rate_down = QPushButton("👎 Mejorable")
        self.btn_rate_down.setCheckable(True)
        self.btn_rate_down.setEnabled(False)
        self.btn_rate_down.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_rate_down.setToolTip("Marcar la última respuesta como mejorable (se excluye de positivos y pasa a revisión)")
        self.btn_rate_down.setStyleSheet(
            "QPushButton { background: #181b20; color: #8b949e; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 2px 7px; font-size: 10px; }"
            "QPushButton:hover:enabled { color: #ff7b72; border-color: #f85149; }"
            "QPushButton:checked { background: #3b1c20; color: #ff7b72; border-color: #f85149; font-weight: 600; }"
            "QPushButton:disabled { color: #484f58; border-color: #21262d; }"
        )
        self.btn_rate_down.clicked.connect(lambda: self._rate_latest(-1))
        rating_row.addWidget(self.btn_rate_down)

        self.btn_rate_note = QPushButton("📝")
        self.btn_rate_note.setEnabled(False)
        self.btn_rate_note.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_rate_note.setToolTip("Añadir una nota opcional a la valoración de la última respuesta")
        self.btn_rate_note.setStyleSheet(
            "QPushButton { background: #181b20; color: #8b949e; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 2px 6px; font-size: 10px; }"
            "QPushButton:hover:enabled { color: #79c0ff; border-color: #388bfd; }"
            "QPushButton:disabled { color: #484f58; border-color: #21262d; }"
        )
        self.btn_rate_note.clicked.connect(lambda: self._prompt_note_for_interaction(self.last_interaction_id))
        rating_row.addWidget(self.btn_rate_note)

        rating_row.addStretch()
        self.feedback_stats_lbl = QLabel("")
        self.feedback_stats_lbl.setStyleSheet("color: #6e7681; font-size: 10px; border: none;")
        rating_row.addWidget(self.feedback_stats_lbl)
        layout.addLayout(rating_row)
        self._refresh_feedback_stats()

        # --- 5. AI Suggested Presets (1-click preset pills when Lumen recommends filters) ---
        self.ai_suggestions_frame = QFrame()
        self.ai_suggestions_frame.setStyleSheet(
            "QFrame { background: #16191e; border: 1px solid #262b33; border-radius: 7px; }"
        )
        sugg_outer = QVBoxLayout(self.ai_suggestions_frame)
        sugg_outer.setContentsMargins(7, 5, 7, 5)
        sugg_outer.setSpacing(4)
        sugg_hdr = QLabel("🎨 Filtros sugeridos (1 clic para probar):")
        sugg_hdr.setStyleSheet("color: #79c0ff; font-size: 10px; font-weight: 600; border: none;")
        sugg_outer.addWidget(sugg_hdr)
        self.ai_suggestions_grid = QGridLayout()
        self.ai_suggestions_grid.setContentsMargins(0, 0, 0, 0)
        self.ai_suggestions_grid.setSpacing(4)
        sugg_outer.addLayout(self.ai_suggestions_grid)
        self.ai_suggestions_frame.setVisible(False)
        layout.addWidget(self.ai_suggestions_frame)

        # --- 6. Unified Next-Message Suggestions Strip (all preselected options as next-turn prompts) ---
        self.next_suggestions_frame = QFrame()
        self.next_suggestions_frame.setStyleSheet(
            "QFrame { background: #151920; border: 1px solid #252c37; border-radius: 8px; }"
        )
        next_outer = QVBoxLayout(self.next_suggestions_frame)
        next_outer.setContentsMargins(7, 5, 7, 6)
        next_outer.setSpacing(4)
        self.next_suggestions_hdr = QLabel("💬 Sugerencias de siguiente mensaje:")
        self.next_suggestions_hdr.setStyleSheet("color: #8b949e; font-size: 10px; font-weight: 600; border: none;")
        next_outer.addWidget(self.next_suggestions_hdr)

        self.chips_grid = QGridLayout()
        self.chips_grid.setContentsMargins(0, 0, 0, 0)
        self.chips_grid.setSpacing(4)
        next_outer.addLayout(self.chips_grid)
        layout.addWidget(self.next_suggestions_frame)
        self._rebuild_next_message_suggestions(self._default_next_suggestions())

        # --- 7. Unified Chat Input Bar ---
        input_row = QHBoxLayout()
        input_row.setSpacing(6)
        self.chat_input = QLineEdit()
        self.chat_input.setPlaceholderText("Pídele a Lumen revelar, enderezar, recortar o elegir preset...")
        self.chat_input.setStyleSheet(
            "QLineEdit { background-color: #16191e; color: #f0f3f6; border: 1px solid #2d333b; "
            "border-radius: 7px; padding: 7px 10px; font-size: 12px; }"
            "QLineEdit:focus { border: 1px solid #388bfd; }"
        )
        self.chat_input.returnPressed.connect(self.send_chat_message)
        input_row.addWidget(self.chat_input, stretch=1)

        self.btn_send_chat = QPushButton("Enviar")
        self.btn_send_chat.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_send_chat.setStyleSheet(
            "QPushButton { background-color: #2f81f7; color: #ffffff; font-weight: 600; "
            "padding: 7px 14px; border-radius: 7px; border: none; }"
            "QPushButton:hover { background-color: #388bfd; }"
            "QPushButton:disabled { background-color: #21262d; color: #8b949e; }"
        )
        self.btn_send_chat.clicked.connect(self.send_chat_message)
        input_row.addWidget(self.btn_send_chat)
        layout.addLayout(input_row)

        self.setVisible(False)

    def _default_next_suggestions(self) -> list[tuple[str, str]]:
        """Builds preselected next-message suggestions tailored to the current photo."""
        rec_name = get_preset_metadata(self.recommended_preset_id)["name"]
        if len(rec_name) > 18:
            rec_name = rec_name[:17] + "…"
        return [
            ("✨ Auto-revelar foto", "Haz un auto-revelado completo de esta foto"),
            (f"🎨 {rec_name}", "Aplica el preset recomendado para esta foto"),
            ("📏 Enderezar", "Endereza el horizonte automáticamente"),
            ("📐 Encuadre 1:1", "Recorta en formato cuadrado 1:1"),
            ("☀️ Solo luz", "Ajusta solo la luz, sombras y altas luces sin cambiar el color"),
            ("💡 Sugerir presets", "Sugiéreme los mejores presets para esta foto"),
            ("🛡️ Limpiar IA", "Limpia marcas de agua IA y metadatos C2PA"),
            ("↩ Deshacer", "Deshacer el último cambio"),
        ]

    def _contextual_next_suggestions(self, result: dict) -> list[tuple[str, str]]:
        """Generates context-aware next-message suggestions after a turn finishes."""
        action = str(result.get("action") or "update").lower()
        preset = result.get("preset")
        geom = result.get("geometry") or {}
        has_geom = any(
            geom.get(k) for k in ("auto_straighten", "crop_aspect", "crop_box", "rotate_90", "flip")
        )

        if preset and preset != "none":
            return [
                ("🔀 Más suave", "Cambia a una subvariante más suave de este preset"),
                ("✨ Ajustar luz", "Abre un poco las sombras y protege altas luces"),
                ("📏 Enderezar", "Endereza el horizonte automáticamente"),
                ("📐 Recortar 4:5", "Recorta en formato 4:5 vertical"),
                ("💡 Ver alternativas", "Sugiéreme otros presets parecidos para esta foto"),
                ("↩ Deshacer", "Deshacer el último cambio"),
            ]
        if has_geom:
            rec_name = get_preset_metadata(self.recommended_preset_id)["name"]
            if len(rec_name) > 16:
                rec_name = rec_name[:15] + "…"
            return [
                (f"🎨 {rec_name}", "Aplica el mejor preset para esta foto"),
                ("✨ Auto-revelar", "Haz un auto-revelado completo de esta foto"),
                ("💡 Sugerir presets", "Sugiéreme los mejores presets para esta foto"),
                ("📐 1:1 cuadrado", "Recorta en formato cuadrado 1:1"),
                ("☀️ Solo luz", "Ajusta solo la luz, sombras y altas luces sin cambiar el color"),
                ("↩ Deshacer", "Deshacer el último cambio"),
            ]
        if action == "undo" or action == "reset":
            return self._default_next_suggestions()[:6]
        return self._default_next_suggestions()[:6]

    def _rebuild_next_message_suggestions(self, items: list[tuple[str, str]]):
        while self.chips_grid.count():
            item = self.chips_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._quick_chip_buttons.clear()

        chip_style = (
            "QPushButton { background-color: #1b212b; color: #c9d1d9; border: 1px solid #2e3745; "
            "border-radius: 11px; padding: 4px 8px; font-size: 10px; text-align: left; }"
            "QPushButton:hover { background-color: #243042; color: #ffffff; border-color: #58a6ff; }"
            "QPushButton:disabled { color: #484f58; border-color: #21262d; }"
        )
        for idx, (chip_label, prompt_text) in enumerate(items[:8]):
            chip = QPushButton(chip_label)
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.setToolTip(f"Enviar siguiente mensaje: «{prompt_text}»")
            chip.setStyleSheet(chip_style)
            chip.clicked.connect(lambda _checked=False, p=prompt_text: self.send_chat_message(p))
            self.chips_grid.addWidget(chip, idx // 2, idx % 2)
            self._quick_chip_buttons.append(chip)

    def toggleViewAction(self) -> QAction:
        """Returns a checkable QAction mirroring the floating chat visibility (QDockWidget-compatible)."""
        return self._toggle_view_action

    def setVisible(self, visible: bool):
        super().setVisible(bool(visible))
        self._toggle_view_action.blockSignals(True)
        self._toggle_view_action.setChecked(bool(visible))
        self._toggle_view_action.blockSignals(False)
        self.visibilityChanged.emit(bool(visible))

    def eventFilter(self, obj, event):
        if obj is self._header_bar:
            etype = event.type()
            if etype == event.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self._header_dragging = True
                self._header_drag_offset = event.position().toPoint()
                self._header_bar.setCursor(Qt.CursorShape.ClosedHandCursor)
                return True
            elif etype == event.Type.MouseMove and self._header_dragging:
                pw = self.parentWidget()
                if pw is not None:
                    new_pos = self.mapToParent(event.position().toPoint() - self._header_drag_offset)
                    max_x = max(8, pw.width() - self.width() - 8)
                    max_y = max(42, pw.height() - self.height() - 26)
                    self.move(max(8, min(max_x, new_pos.x())), max(42, min(max_y, new_pos.y())))
                return True
            elif etype == event.Type.MouseButtonRelease and self._header_dragging:
                self._header_dragging = False
                self._header_bar.setCursor(Qt.CursorShape.OpenHandCursor)
                return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.setVisible(False)
            event.accept()
            return
        super().keyPressEvent(event)

    def _append_welcome_message(self):
        self.chat_browser.append(
            "<div style='margin-bottom:6px;'><span style='color:#58a6ff;font-weight:600;'>Lumen IA Local</span><br>"
            "<span style='color:#8b949e;'>Modelos fine-tuneados de estudio (<b>Robusta</b> y <b>Ligera</b>), 100 % local sin Ollama. Pídeme revelar, enderezar, recortar, elegir el mejor preset o sugerir entre 144+ filtros:<br>"
            "• <i>«Aplica el mejor preset para esta foto»</i> / <i>«Sugiéreme 4 presets»</i><br>"
            "• <i>«Endereza el horizonte y recorta en 4:5»</i><br>"
            "• <i>«Pon algo analógico cálido y mate para retrato»</i></span></div>"
        )

    def _refresh_model_status(self, model_name: str):
        info = get_model_status(model_name or select_best_local_model())
        self.model_status_lbl.setText(info["status_text"])

    def clear_chat_history(self):
        """Clears the in-memory conversation and chat display without changing the photo or local JSONL log."""
        self.chat_history.clear()
        self.last_command = None
        self.last_interaction_id = None
        self._set_rating_controls_state(enabled=False, current_rating=None)
        self._update_ai_suggestion_chips([])
        self._rebuild_next_message_suggestions(self._default_next_suggestions())
        self.chat_browser.clear()
        self._append_welcome_message()

    def _update_ai_suggestion_chips(self, preset_ids: list[str] | None):
        while self.ai_suggestions_grid.count():
            item = self.ai_suggestions_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._suggestion_buttons.clear()

        valid = [p for p in (preset_ids or []) if p and p != "none"]
        if not valid:
            self.ai_suggestions_frame.setVisible(False)
            return

        chip_style = (
            "QPushButton { background: #1c2430; color: #79c0ff; border: 1px solid #304766; "
            "border-radius: 5px; padding: 4px 6px; font-size: 10px; text-align: left; }"
            "QPushButton:hover { background: #1f3a5f; border-color: #58a6ff; color: #ffffff; }"
        )
        for idx, pid in enumerate(valid[:4]):
            meta = get_preset_metadata(pid)
            label = meta["name"]
            if len(label) > 22:
                label = label[:21] + "…"
            btn = QPushButton(f"🎨 {label}")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(f"Aplicar sugerencia IA: {meta['name']}\n{meta['description']}")
            btn.setStyleSheet(chip_style)
            btn.clicked.connect(lambda _ch=False, p=pid: self.recommended_preset_requested.emit(p))
            self.ai_suggestions_grid.addWidget(btn, idx // 2, idx % 2)
            self._suggestion_buttons.append(btn)
        self.ai_suggestions_frame.setVisible(True)

    def _refresh_feedback_stats(self):
        stats = self.feedback_store.get_stats()
        self.feedback_stats_lbl.setText(
            f"📊 {stats['total']} · {stats['positive']}👍 · {stats['negative']}👎"
        )
        self.feedback_stats_lbl.setToolTip(
            f"Historial local para fine-tuning: {self.feedback_store.path}\n"
            f"Total guardadas: {stats['total']} | Útiles (👍): {stats['positive']} | "
            f"Mejorables (👎): {stats['negative']} | Sin valorar: {stats['unrated']}"
        )

    def _set_rating_controls_state(self, enabled: bool, current_rating: int | None):
        self.btn_rate_up.setEnabled(enabled)
        self.btn_rate_down.setEnabled(enabled)
        self.btn_rate_note.setEnabled(enabled)
        self.btn_rate_up.blockSignals(True)
        self.btn_rate_down.blockSignals(True)
        self.btn_rate_up.setChecked(current_rating == 1)
        self.btn_rate_down.setChecked(current_rating == -1)
        self.btn_rate_up.blockSignals(False)
        self.btn_rate_down.blockSignals(False)

    def _rate_latest(self, rating: int):
        if self.last_interaction_id:
            self.rate_interaction(self.last_interaction_id, rating)

    def rate_interaction(self, interaction_id: str, rating: int, note: str | None = None) -> bool:
        """Records a 👍 (+1) or 👎 (-1) rating (and optional note) in the local JSONL feedback store."""
        if not interaction_id:
            return False
        ok = self.feedback_store.update_rating(interaction_id, rating, note=note)
        if not ok:
            return False
        if interaction_id == self.last_interaction_id:
            self._set_rating_controls_state(enabled=True, current_rating=rating)
        self._refresh_feedback_stats()
        label = "👍 Útil (guardada para entrenamiento)" if rating == 1 else "👎 Mejorable (guardada para revisión)"
        note_html = f" · <i>«{html.escape(note.strip())}»</i>" if note and note.strip() else ""
        self.chat_browser.append(
            f"<div style='margin-top:2px;margin-bottom:4px;color:#8b949e;font-size:10px;'>"
            f"✓ Valoración registrada: {label}{note_html}</div>"
        )
        self.feedback_rated.emit(interaction_id, rating)
        return True

    def _prompt_note_for_interaction(self, interaction_id: str | None):
        if not interaction_id:
            return
        rec = self.feedback_store.get_record(interaction_id)
        existing_note = (rec or {}).get("feedback_note") or ""
        text, accepted = QInputDialog.getText(
            self,
            "Nota de valoración para entrenamiento",
            "Añade un comentario breve sobre este resultado (qué salió bien o qué esperabas):",
            text=existing_note,
        )
        if accepted:
            cur_rating = (rec or {}).get("rating")
            self.feedback_store.update_rating(interaction_id, cur_rating, note=text)
            self._refresh_feedback_stats()
            if text.strip():
                self.chat_browser.append(
                    f"<div style='margin-top:2px;margin-bottom:4px;color:#79c0ff;font-size:10px;'>"
                    f"📝 Nota guardada: <i>«{html.escape(text.strip())}»</i></div>"
                )

    def _on_chat_anchor_clicked(self, url: QUrl):
        raw = url.toString()
        if raw.startswith("rate:"):
            parts = raw.split(":")
            if len(parts) == 3:
                _, interaction_id, direction = parts
                rating = 1 if direction == "up" else -1
                self.rate_interaction(interaction_id, rating)
        elif raw.startswith("note:"):
            interaction_id = raw[len("note:") :]
            self._prompt_note_for_interaction(interaction_id)
        elif raw.startswith("preset:"):
            pid = raw[len("preset:") :]
            if pid:
                self.recommended_preset_requested.emit(pid)

    def _toggle_details(self, checked: bool):
        self.details_container.setVisible(checked)
        self.btn_toggle_details.setText("Detalles ▴" if checked else "Detalles ▾")

    def set_state_provider(self, provider_callable):
        """Registers a callable returning the active photo's current state dict for the LLM."""
        self._state_provider = provider_callable

    def get_current_state(self) -> dict:
        if callable(self._state_provider):
            state = self._state_provider()
            if isinstance(state, dict):
                return state
        base = {
            "active_preset": "none",
            "preset_intensity": 1.0,
            "ev": 0.0,
            "shadows": 0.0,
            "highlights": 0.0,
            "wb_temp": 0.0,
            "denoise": 0.0,
            "sharpen": 0.0,
            "clarity": 0.0,
            "dehaze": 0.0,
            "vibrance": 0.0,
            "straighten_angle": 0.0,
            "brightness": 1.0,
            "contrast": 1.0,
            "saturation": 1.0,
            "iso": None,
            "scene_type": "Desconocida",
            "recommended_preset": self.recommended_preset_id,
        }
        if self.last_analysis:
            base["scene_type"] = self.last_analysis.get("scene_type", "Desconocida")
            base["recommended_preset"] = self.last_analysis.get("recommended_preset", self.recommended_preset_id)
            base["iso"] = self.last_analysis.get("iso")
        return base

    def _set_busy(self, busy: bool):
        self.btn_send_chat.setEnabled(not busy)
        self.chat_input.setEnabled(not busy)
        for chip in self._quick_chip_buttons:
            chip.setEnabled(not busy)
        self.btn_send_chat.setText("..." if busy else "Enviar")
        self.chat_busy_changed.emit(bool(busy))

    def send_chat_message(self, text: str | None = None, run_sync: bool = False):
        """Sends a user message from the input box (or passed directly) to the local Qwen agent."""
        msg = (text if isinstance(text, str) else self.chat_input.text()).strip()
        if not msg:
            return
        if not isinstance(text, str):
            self.chat_input.clear()

        if not self.isVisible():
            self.show()
            self.raise_()

        safe_msg = html.escape(msg)
        self.chat_browser.append(
            f"<div style='margin-top:6px;'><span style='color:#d29922;font-weight:600;'>Tú:</span> {safe_msg}</div>"
        )
        state = self.get_current_state()
        history_snapshot = list(self.chat_history)
        model_name = self.model_combo.currentText() or select_best_local_model()

        if run_sync:
            res = query_qwen_agent(
                user_message=msg,
                state=state,
                model_name=model_name,
                history=history_snapshot,
            )
            self._on_agent_response(msg, state, history_snapshot, res)
            return

        self._set_busy(True)
        self._active_worker = LLMChatWorker(msg, state, model_name, history_snapshot, self)
        self._active_worker.download_progress.connect(self._on_download_progress)
        self._active_worker.response_ready.connect(
            lambda res, m=msg, st=state, h=history_snapshot: self._on_agent_response(m, st, h, res)
        )
        self._active_worker.start()

    def _on_download_progress(self, downloaded: int, total: int):
        mb_done = downloaded / (1024 * 1024)
        model_display = get_model_display_name(self.model_combo.currentText() or select_best_local_model())
        if total > 0:
            pct = int((downloaded * 100) // total)
            mb_tot = total / (1024 * 1024)
            self.btn_send_chat.setText(f"⬇ {pct}%")
            self.chat_input.setPlaceholderText(f"Descargando {model_display} ({mb_done:.0f}/{mb_tot:.0f} MB)...")
        else:
            self.btn_send_chat.setText(f"⬇ {mb_done:.0f}M")

    def _on_agent_response(
        self,
        user_msg: str,
        photo_state: dict,
        history_snapshot: list[dict],
        result: dict,
    ):
        self._set_busy(False)
        self.chat_input.setPlaceholderText("Ej: Endereza, recorta 4:5 y pon Electric Chroma al 85%...")
        self.chat_input.setFocus()
        self._refresh_model_status(self.model_combo.currentText())

        self.last_command = result
        interaction_id = self.feedback_store.record_interaction(
            user_message=user_msg,
            assistant_result=result,
            photo_state=photo_state,
            history=history_snapshot,
        )
        self.last_interaction_id = interaction_id
        self._set_rating_controls_state(enabled=True, current_rating=None)
        self._refresh_feedback_stats()

        reply = result.get("reply", "Ajustes aplicados.")
        self.chat_history.append({"role": "user", "content": user_msg})
        self.chat_history.append({"role": "assistant", "content": reply})

        badges = result.get("badges")
        if badges is None:
            badges = summarize_command_badges(result)
        model_tag = result.get("model_label") or (
            get_model_display_name(result["model_used"]) if result.get("model_used") else ""
        )
        lat_ms = result.get("latency_ms")
        meta_parts = []
        if model_tag:
            meta_parts.append(html.escape(str(model_tag)))
        if result.get("used_vision"):
            meta_parts.append("👁️ Visión")
        if isinstance(lat_ms, (int, float)):
            meta_parts.append(f"{lat_ms / 1000.0:.2f}s" if lat_ms >= 1000 else f"{int(lat_ms)}ms")
        meta_html = (
            f" <span style='color:#6e7681;font-size:10px;'>({' · '.join(meta_parts)})</span>"
            if meta_parts
            else ""
        )

        if badges:
            pills_html = " ".join(
                f"<span style='background-color:#21262d;color:#7ee787;padding:1px 6px;"
                f"border-radius:4px;font-size:10px;'>{html.escape(b)}</span>"
                for b in badges
            )
            badges_block = f"<div style='margin-top:4px;'>{pills_html}</div>"
        else:
            badges_block = (
                "<div style='margin-top:3px;'><span style='color:#8b949e;font-size:10px;'>"
                "💬 Solo consulta (sin cambios en la foto)</span></div>"
            )

        suggested_ids = [p for p in (result.get("suggested_presets") or []) if p and p != "none"]
        self._update_ai_suggestion_chips(suggested_ids)
        sugg_links_block = ""
        if suggested_ids:
            links_html = " ".join(
                f"<a href='preset:{html.escape(pid)}' style='color:#79c0ff;text-decoration:none;'>"
                f"[🎨 {html.escape(get_preset_metadata(pid)['name'])}]</a>"
                for pid in suggested_ids[:4]
            )
            sugg_links_block = f"<div style='margin-top:4px;font-size:10px;'>Probar: {links_html}</div>"

        inline_rate_block = (
            f"<div style='margin-top:3px;font-size:10px;color:#6e7681;'>"
            f"Valorar: "
            f"<a href='rate:{interaction_id}:up' style='color:#7ee787;text-decoration:none;'>[👍 Útil]</a> "
            f"<a href='rate:{interaction_id}:down' style='color:#ff7b72;text-decoration:none;'>[👎 Mejorable]</a> "
            f"<a href='note:{interaction_id}' style='color:#79c0ff;text-decoration:none;'>[📝 Nota]</a>"
            f"</div>"
        )

        json_block = ""
        if self.btn_toggle_json.isChecked():
            clean_payload = {
                k: result.get(k)
                for k in ("action", "preset", "preset_intensity", "adjustments", "geometry", "save_preset_as", "suggested_presets")
                if k in result
            }
            pretty_json = html.escape(json.dumps(clean_payload, ensure_ascii=False, indent=2))
            json_block = (
                f"<pre style='background-color:#0d1117;color:#79c0ff;padding:6px;margin-top:4px;"
                f"border-radius:4px;font-size:10px;white-space:pre-wrap;'>{pretty_json}</pre>"
            )

        self.chat_browser.append(
            f"<div style='margin-top:4px;margin-bottom:6px;'>"
            f"<span style='color:#58a6ff;font-weight:600;'>Lumen IA:</span>{meta_html}<br>"
            f"{html.escape(reply)}{badges_block}{sugg_links_block}{inline_rate_block}{json_block}</div>"
        )
        self._rebuild_next_message_suggestions(self._contextual_next_suggestions(result))
        self.chat_command_executed.emit(result)

    def update_analysis(self, analysis: dict | None):
        """Updates the compact summary and collapsible diagnostic labels from `analyze_image` output."""
        self.last_analysis = analysis
        if not analysis:
            self.scene_lbl.setText("Sin imagen cargada")
            self.summary_lbl.setText("Abre una foto para recibir sugerencias automáticas.")
            self.metrics_lbl.setText("")
            self.tips_lbl.setText("")
            self.btn_apply_recommended.setText("🎨 Preset Sugerido")
            self._rebuild_next_message_suggestions(self._default_next_suggestions())
            return

        self.recommended_preset_id = analysis["recommended_preset"]
        rec_meta = get_preset_metadata(self.recommended_preset_id)
        alt_meta = get_preset_metadata(analysis["alternative_preset"])

        self.scene_lbl.setText(analysis["scene_type"])
        self.summary_lbl.setText(
            f"{analysis['exposure_status']} · Sugerido: {rec_meta['name']}"
        )
        disp_w = analysis.get("native_width", analysis["width"])
        disp_h = analysis.get("native_height", analysis["height"])
        iso_tag = f" · ISO {analysis['iso']}" if analysis.get("iso") is not None else ""
        self.metrics_lbl.setText(
            f"• Luma media: {analysis['mean_luma']:.2f} | Rango dinámico: {analysis['dynamic_range']:.2f}\n"
            f"• Sombras: {int(analysis['shadow_ratio'] * 100)}% | Altas luces: {int(analysis['highlight_ratio'] * 100)}%\n"
            f"• Nitidez: {analysis['sharpness_score']:.0f} | {disp_w}×{disp_h}{iso_tag}\n"
            f"• Alternativa: {alt_meta['name']}"
        )
        tips_html = "<br>".join(f"💡 {t}" for t in analysis.get("tips", []))
        self.tips_lbl.setText(tips_html)
        self.btn_apply_recommended.setText(f"🎨 {rec_meta['name']}")
        if not self.chat_history:
            self._rebuild_next_message_suggestions(self._default_next_suggestions())
