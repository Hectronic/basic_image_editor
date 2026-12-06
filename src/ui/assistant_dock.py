"""
Basic Image Editor - Smart Reveal Assistant & 100% Local Qwen AI Chat Dock (V2)
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

import html
import json

from PyQt6.QtWidgets import (
    QDockWidget,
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
)
from PyQt6.QtCore import Qt, QThread, QUrl, pyqtSignal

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


class RevealAssistantDock(QDockWidget):
    """
    Smart Assistant & 100% Embedded Local Qwen AI Chat Panel (zero Ollama / external tools):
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

    QUICK_PROMPTS = [
        ("✨ Auto-Revelar", "Haz un auto-revelado completo de esta foto"),
        ("📏 Enderezar", "Endereza el horizonte automáticamente"),
        ("📐 4:5 IG", "Recorta en formato 4:5 vertical"),
        ("📐 1:1", "Recorta en cuadrado 1:1 para Instagram"),
        ("🎨 Electric 85%", "Aplica Electric Chroma HD al 85%"),
        ("↩ Deshacer", "Deshacer el último cambio"),
    ]

    def __init__(self, parent=None):
        super().__init__("💬 Chat & Asistente IA", parent)
        self.setMinimumWidth(295)
        self.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetFloatable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
        )
        self.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )

        self.recommended_preset_id = "electric_chroma_hd"
        self.last_analysis = None
        self.chat_history: list[dict] = []
        self.last_command: dict | None = None
        self.last_interaction_id: str | None = None
        self.feedback_store = ChatFeedbackStore()
        self._active_worker: LLMChatWorker | None = None
        self._state_provider = None
        self._quick_chip_buttons: list[QPushButton] = []

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # --- Compact Scene Summary Card (Collapsible Details) ---
        diag_frame = QFrame()
        diag_frame.setStyleSheet(
            "QFrame#diagCard { background-color: #181b20; border: 1px solid #262b33; border-radius: 8px; }"
        )
        diag_frame.setObjectName("diagCard")
        diag_layout = QVBoxLayout(diag_frame)
        diag_layout.setContentsMargins(10, 8, 10, 8)
        diag_layout.setSpacing(4)

        top_diag_row = QHBoxLayout()
        self.scene_lbl = QLabel("Sin imagen cargada")
        self.scene_lbl.setWordWrap(True)
        self.scene_lbl.setStyleSheet("color: #e6edf3; font-weight: 600; font-size: 12px; border: none;")
        top_diag_row.addWidget(self.scene_lbl, stretch=1)

        self.btn_toggle_details = QPushButton("Detalles ▾")
        self.btn_toggle_details.setCheckable(True)
        self.btn_toggle_details.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_details.setStyleSheet(
            "QPushButton { background: transparent; color: #58a6ff; border: none; font-size: 11px; padding: 2px 4px; }"
            "QPushButton:hover { color: #79c0ff; }"
        )
        self.btn_toggle_details.toggled.connect(self._toggle_details)
        top_diag_row.addWidget(self.btn_toggle_details)
        diag_layout.addLayout(top_diag_row)

        self.summary_lbl = QLabel("Abre una foto para recibir sugerencias automáticas.")
        self.summary_lbl.setWordWrap(True)
        self.summary_lbl.setStyleSheet("color: #8b949e; font-size: 11px; border: none;")
        diag_layout.addWidget(self.summary_lbl)

        self.details_container = QWidget()
        details_layout = QVBoxLayout(self.details_container)
        details_layout.setContentsMargins(0, 6, 0, 2)
        details_layout.setSpacing(4)

        self.metrics_lbl = QLabel("")
        self.metrics_lbl.setWordWrap(True)
        self.metrics_lbl.setStyleSheet("color: #b1bac4; font-size: 11px; border: none;")
        details_layout.addWidget(self.metrics_lbl)

        self.tips_lbl = QLabel("")
        self.tips_lbl.setWordWrap(True)
        self.tips_lbl.setStyleSheet("color: #7ee787; font-size: 11px; border: none;")
        details_layout.addWidget(self.tips_lbl)

        self.details_container.setVisible(False)
        diag_layout.addWidget(self.details_container)
        layout.addWidget(diag_frame)

        # --- Primary Action + Subtle 2x2 Quick Tools ---
        self.btn_auto_reveal = QPushButton("✨ Auto-Revelar Foto")
        self.btn_auto_reveal.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_auto_reveal.setToolTip(
            "Ajusta automáticamente Exposición (EV), Sombras, Altas Luces, Denoise HD, Nitidez y el Preset ideal."
        )
        self.btn_auto_reveal.setStyleSheet(
            "QPushButton { background-color: #238636; color: #ffffff; font-weight: 600; "
            "font-size: 12px; padding: 7px 12px; border-radius: 6px; border: 1px solid #2ea043; }"
            "QPushButton:hover { background-color: #2ea043; }"
        )
        self.btn_auto_reveal.clicked.connect(lambda: self.auto_develop_requested.emit(True))
        layout.addWidget(self.btn_auto_reveal)

        grid = QGridLayout()
        grid.setSpacing(5)

        self.btn_apply_recommended = QPushButton("🎨 Preset Sugerido")
        self.btn_apply_recommended.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_apply_recommended.setToolTip("Aplicar el preset recomendado por el análisis de escena.")
        self.btn_apply_recommended.clicked.connect(
            lambda: self.recommended_preset_requested.emit(self.recommended_preset_id)
        )
        grid.addWidget(self.btn_apply_recommended, 0, 0)

        self.btn_auto_base_only = QPushButton("☀️ Solo Luz")
        self.btn_auto_base_only.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_auto_base_only.setToolTip(
            "Corrige Exposición, Sombras, Altas Luces y Nitidez manteniendo el color original."
        )
        self.btn_auto_base_only.clicked.connect(lambda: self.auto_develop_requested.emit(False))
        grid.addWidget(self.btn_auto_base_only, 0, 1)

        self.btn_insta_1x1 = QPushButton("📐 Encuadre 1:1")
        self.btn_insta_1x1.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_insta_1x1.setToolTip(
            "Recorta en formato cuadrado 1:1 centrando automáticamente el sujeto principal."
        )
        self.btn_insta_1x1.clicked.connect(self.smart_crop_1x1_requested.emit)
        grid.addWidget(self.btn_insta_1x1, 1, 0)

        self.btn_clean_ai = QPushButton("🛡️ Limpiar IA")
        self.btn_clean_ai.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_clean_ai.setToolTip(
            "Elimina patrones esteganográficos de alta frecuencia en zonas planas y limpia metadatos C2PA."
        )
        self.btn_clean_ai.clicked.connect(self.clean_ai_watermark_requested.emit)
        grid.addWidget(self.btn_clean_ai, 1, 1)

        layout.addLayout(grid)

        # --- Conversational 100% Local Lumen AI Chat Section ---
        chat_header_row = QHBoxLayout()
        chat_header_row.setSpacing(6)
        chat_lbl = QLabel("💬 Lumen IA Local")
        chat_lbl.setStyleSheet("font-weight: 600; font-size: 12px; color: #e6edf3;")
        chat_header_row.addWidget(chat_lbl)
        chat_header_row.addStretch()

        self.btn_toggle_json = QPushButton("{ }")
        self.btn_toggle_json.setCheckable(True)
        self.btn_toggle_json.setToolTip("Mostrar u ocultar el JSON estructurado que devuelve el modelo")
        self.btn_toggle_json.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_json.setStyleSheet(
            "QPushButton { background: #181b20; color: #8b949e; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 2px 7px; font-size: 11px; font-family: monospace; }"
            "QPushButton:checked { background: #1f3a5f; color: #79c0ff; border-color: #388bfd; }"
        )
        chat_header_row.addWidget(self.btn_toggle_json)

        self.btn_clear_chat = QPushButton("🗑️")
        self.btn_clear_chat.setToolTip("Limpiar conversación del chat (no modifica la foto)")
        self.btn_clear_chat.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_clear_chat.setStyleSheet(
            "QPushButton { background: #181b20; color: #8b949e; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 2px 6px; font-size: 11px; }"
            "QPushButton:hover { color: #f85149; border-color: #f85149; }"
        )
        self.btn_clear_chat.clicked.connect(self.clear_chat_history)
        chat_header_row.addWidget(self.btn_clear_chat)
        layout.addLayout(chat_header_row)

        self.model_combo = QComboBox()
        self.model_combo.setToolTip(
            "Modelos Lumen fine-tuneados para revelado fotográfico, 100% en local (sin Ollama):\n"
            "• Lumen Robusta: máxima precisión en multi-comando y geometría (~940 MB)\n"
            "• Lumen Ligera: rápida y compacta para equipos modestos (~380 MB)"
        )
        self.model_combo.setStyleSheet(
            "QComboBox { background: #181b20; color: #c9d1d9; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 4px 8px; font-size: 11px; }"
        )
        for m in list_embedded_qwen_models():
            self.model_combo.addItem(m)

        best_model = select_best_local_model()
        idx_best = self.model_combo.findText(best_model)
        if idx_best >= 0:
            self.model_combo.setCurrentIndex(idx_best)
        self.model_combo.currentTextChanged.connect(self._refresh_model_status)
        layout.addWidget(self.model_combo)

        self.model_status_lbl = QLabel("")
        self.model_status_lbl.setWordWrap(True)
        self.model_status_lbl.setStyleSheet("color: #8b949e; font-size: 10px; padding-left: 2px;")
        layout.addWidget(self.model_status_lbl)
        self._refresh_model_status(self.model_combo.currentText())

        self.chat_browser = QTextBrowser()
        self.chat_browser.setOpenExternalLinks(False)
        self.chat_browser.setOpenLinks(False)
        self.chat_browser.anchorClicked.connect(self._on_chat_anchor_clicked)
        self.chat_browser.setMinimumHeight(175)
        self.chat_browser.setStyleSheet(
            "QTextBrowser { background-color: #16191e; color: #d0d7de; "
            "border: 1px solid #262b33; border-radius: 8px; padding: 10px; font-size: 12px; }"
        )
        self._append_welcome_message()
        layout.addWidget(self.chat_browser, stretch=1)

        # --- Local Feedback & Training Rating Bar ---
        rating_row = QHBoxLayout()
        rating_row.setSpacing(5)

        self.btn_rate_up = QPushButton("👍 Útil")
        self.btn_rate_up.setCheckable(True)
        self.btn_rate_up.setEnabled(False)
        self.btn_rate_up.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_rate_up.setToolTip("Marcar la última respuesta como útil para incluirla en futuros entrenamientos")
        self.btn_rate_up.setStyleSheet(
            "QPushButton { background: #181b20; color: #8b949e; border: 1px solid #2d333b; "
            "border-radius: 5px; padding: 3px 8px; font-size: 10px; }"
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
            "border-radius: 5px; padding: 3px 8px; font-size: 10px; }"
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
            "border-radius: 5px; padding: 3px 7px; font-size: 10px; }"
            "QPushButton:hover:enabled { color: #79c0ff; border-color: #388bfd; }"
            "QPushButton:disabled { color: #484f58; border-color: #21262d; }"
        )
        self.btn_rate_note.clicked.connect(lambda: self._prompt_note_for_interaction(self.last_interaction_id))
        rating_row.addWidget(self.btn_rate_note)

        rating_row.addStretch()
        self.feedback_stats_lbl = QLabel("")
        self.feedback_stats_lbl.setStyleSheet("color: #6e7681; font-size: 10px;")
        rating_row.addWidget(self.feedback_stats_lbl)
        layout.addLayout(rating_row)
        self._refresh_feedback_stats()

        # Quick-prompt chips (send real local commands in 1 click)
        chips_grid = QGridLayout()
        chips_grid.setSpacing(4)
        for idx, (chip_label, prompt_text) in enumerate(self.QUICK_PROMPTS):
            chip = QPushButton(chip_label)
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.setToolTip(f"Enviar al chat local: «{prompt_text}»")
            chip.setStyleSheet(
                "QPushButton { background-color: #1c2128; color: #b1bac4; border: 1px solid #30363d; "
                "border-radius: 10px; padding: 3px 6px; font-size: 10px; }"
                "QPushButton:hover { background-color: #262c36; color: #f0f6fc; border-color: #58a6ff; }"
                "QPushButton:disabled { color: #484f58; border-color: #21262d; }"
            )
            chip.clicked.connect(lambda _checked=False, p=prompt_text: self.send_chat_message(p))
            chips_grid.addWidget(chip, idx // 3, idx % 3)
            self._quick_chip_buttons.append(chip)
        layout.addLayout(chips_grid)

        input_row = QHBoxLayout()
        input_row.setSpacing(6)
        self.chat_input = QLineEdit()
        self.chat_input.setPlaceholderText("Ej: Endereza, recorta 4:5 y pon Electric Chroma al 85%...")
        self.chat_input.setStyleSheet(
            "QLineEdit { background-color: #16191e; color: #f0f3f6; border: 1px solid #2d333b; "
            "border-radius: 6px; padding: 7px 10px; font-size: 12px; }"
            "QLineEdit:focus { border: 1px solid #388bfd; }"
        )
        self.chat_input.returnPressed.connect(self.send_chat_message)
        input_row.addWidget(self.chat_input, stretch=1)

        self.btn_send_chat = QPushButton("Enviar")
        self.btn_send_chat.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_send_chat.setStyleSheet(
            "QPushButton { background-color: #2f81f7; color: #ffffff; font-weight: 600; "
            "padding: 7px 14px; border-radius: 6px; border: none; }"
            "QPushButton:hover { background-color: #388bfd; }"
            "QPushButton:disabled { background-color: #21262d; color: #8b949e; }"
        )
        self.btn_send_chat.clicked.connect(self.send_chat_message)
        input_row.addWidget(self.btn_send_chat)
        layout.addLayout(input_row)

        self.setWidget(container)

    def _append_welcome_message(self):
        self.chat_browser.append(
            "<div style='margin-bottom:6px;'><span style='color:#58a6ff;font-weight:600;'>Lumen IA Local</span><br>"
            "<span style='color:#8b949e;'>Modelos fine-tuneados de estudio (<b>Robusta</b> y <b>Ligera</b>), 100 % en local sin Ollama. Pídeme presets, revelado, enderezado o recortes:<br>"
            "• <i>«Endereza el horizonte, recorta 4:5 y pon Editorial Viva al 85%»</i><br>"
            "• <i>«Limpia el ruido, sube claridad y guárdalo como Mi Mercado»</i><br>"
            "• <i>«Gira 90° a la derecha y pon Kodachrome 64»</i></span></div>"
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
        self.chat_browser.clear()
        self._append_welcome_message()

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

    def send_chat_message(self, text: str | None = None, run_sync: bool = False):
        """Sends a user message from the input box (or passed directly) to the local Qwen agent."""
        msg = (text if isinstance(text, str) else self.chat_input.text()).strip()
        if not msg:
            return
        if not isinstance(text, str):
            self.chat_input.clear()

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
                for k in ("action", "preset", "preset_intensity", "adjustments", "geometry", "save_preset_as")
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
            f"{html.escape(reply)}{badges_block}{inline_rate_block}{json_block}</div>"
        )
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
