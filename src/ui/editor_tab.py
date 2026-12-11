"""
Basic Image Editor
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

from PyQt6.QtWidgets import QWidget, QVBoxLayout
from PyQt6.QtCore import pyqtSignal
from src.model.image_model import ImageModel
from src.ui.canvas_widget import CanvasWidget
import logging

logger = logging.getLogger(__name__)


class EditorTab(QWidget):
    """
    Encapsulates a single open image session.
    Contains its own ImageModel and CanvasWidget.
    """

    history_updated = pyqtSignal()

    def __init__(self):
        super().__init__()

        self.model = ImageModel()
        self.canvas = CanvasWidget()

        # Connect internal signals
        self.canvas.crop_completed = self.perform_crop

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)

    def load_image(self, filepath):
        if self.model.load_image(filepath):
            self.canvas.source_resolution = self.model.source_resolution
            self.update_canvas()
            self.canvas.set_shapes_ref(self.model.shapes)
            self.canvas.shape_added = self.on_shape_added
            self.canvas.shape_updated = self.on_shape_updated
            return True
        logger.error(f"Failed to load image in EditorTab: {filepath}")
        return False

    def save_image(
        self,
        filepath,
        progress_callback=None,
        format_key: str | None = None,
        quality: int = 96,
        lossless: bool = False,
    ):
        return self.model.save_image(
            filepath,
            jpeg_quality=quality,
            format_key=format_key,
            lossless=lossless,
            progress_callback=progress_callback,
        )

    def update_canvas(self):
        qt_img = self.model.get_qt_image()
        if not self.model._geo_ops:
            self.canvas.source_resolution = self.model.source_resolution
        elif self.model.original_image:
            self.canvas.source_resolution = self.model.original_image.size
        self.canvas.set_image(qt_img)

    def perform_crop(self, rect, scale, offset_x, offset_y):
        self.model.crop(rect, scale, offset_x, offset_y)
        self.update_canvas()
        self.canvas.crop_mode = False
        self.history_updated.emit()

    def rotate(self, angle):
        self.model.rotate(angle)
        self.update_canvas()
        self.history_updated.emit()

    def flip(self, horizontal):
        self.model.flip(horizontal)
        self.update_canvas()
        self.history_updated.emit()

    def zoom(self, factor):
        self.canvas.set_zoom(self.canvas.zoom_factor * factor)

    def slider_pressed(self):
        """Pre-drag hook (state is committed cleanly upon slider release/debounce)."""
        pass

    def commit_slider_change(self, description: str = "Ajuste de Revelado") -> bool:
        if self.model.commit_state_if_changed(description):
            self.history_updated.emit()
            return True
        return False

    def set_adjustments(self, b, c, s):
        self.model.set_adjustments(b, c, s)
        self.update_canvas()

    def set_reveal_params(
        self,
        ev=None,
        shadows=None,
        highlights=None,
        wb_temp=None,
        wb_tint=None,
        denoise=None,
        sharpen=None,
        clarity=None,
        dehaze=None,
        vibrance=None,
        straighten_angle=None,
    ):
        self.model.set_reveal_params(
            ev=ev,
            shadows=shadows,
            highlights=highlights,
            wb_temp=wb_temp,
            wb_tint=wb_tint,
            denoise=denoise,
            sharpen=sharpen,
            clarity=clarity,
            dehaze=dehaze,
            vibrance=vibrance,
            straighten_angle=straighten_angle,
        )
        self.update_canvas()

    def auto_straighten(self, axis_mode: str = "auto") -> float:
        angle = self.model.auto_straighten(axis_mode=axis_mode)
        self.update_canvas()
        self.history_updated.emit()
        return angle

    def straighten_by_reference_line(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        axis: str = "horizontal",
    ) -> tuple[float, str]:
        new_angle, resolved_axis = self.model.straighten_by_reference_line(p1, p2, axis=axis)
        self.update_canvas()
        self.history_updated.emit()
        return new_angle, resolved_axis

    def reset_straighten(self) -> float:
        angle = self.model.reset_straighten()
        self.update_canvas()
        self.history_updated.emit()
        return angle

    def apply_preset(
        self,
        preset_id: str,
        intensity: float = 1.0,
        push_history: bool = True,
        sync_sliders: bool = True,
    ):
        self.model.set_preset(
            preset_id,
            intensity=intensity,
            push_history=push_history,
            sync_sliders=sync_sliders,
        )
        self.update_canvas()
        if push_history:
            self.history_updated.emit()

    def auto_develop(self, apply_recommended_preset: bool = True):
        res = self.model.auto_develop(apply_recommended_preset=apply_recommended_preset)
        if res is not None:
            self.update_canvas()
            self.history_updated.emit()
        return res

    def smart_crop_aspect(self, aspect_ratio: str = "1:1") -> bool:
        if self.model.smart_crop_aspect(aspect_ratio=aspect_ratio):
            self.update_canvas()
            self.history_updated.emit()
            return True
        return False

    def crop_normalized(self, box_norm: tuple[float, float, float, float]) -> bool:
        if self.model.crop_normalized(box_norm):
            self.update_canvas()
            self.history_updated.emit()
            return True
        return False

    def smart_crop_square_1x1(self) -> bool:
        if self.model.smart_crop_square_1x1():
            self.update_canvas()
            self.history_updated.emit()
            return True
        return False

    def clean_ai_watermark(self) -> bool:
        if self.model.clean_ai_watermark():
            self.update_canvas()
            self.history_updated.emit()
            return True
        return False

    def commit_ai_inpaint(self, inpainted_pil, strokes: list[dict], engine_used: str = "lama_onnx") -> bool:
        if self.model.commit_ai_inpaint_result(inpainted_pil, strokes, engine_used=engine_used):
            self.canvas.clear_ai_erase_mask()
            self.update_canvas()
            self.history_updated.emit()
            return True
        return False

    def reset_adjustments(self):
        self.model.reset_adjustments()
        self.update_canvas()
        self.history_updated.emit()

    def apply_edit_recipe(
        self,
        recipe: dict,
        include_geometry: bool = True,
        description: str = "Aplicar Receta",
        reset_base: bool = False,
    ) -> bool:
        if self.model.apply_edit_recipe(
            recipe,
            include_geometry=include_geometry,
            push_history=True,
            description=description,
            reset_base=reset_base,
        ):
            self.update_canvas()
            self.canvas.set_shapes_ref(self.model.shapes)
            self.history_updated.emit()
            return True
        return False

    def undo(self):
        res = self.model.undo()
        if res:
            self.update_canvas()
            self.canvas.set_shapes_ref(self.model.shapes)
            self.history_updated.emit()
        return res

    def redo(self):
        res = self.model.redo()
        if res:
            self.update_canvas()
            self.canvas.set_shapes_ref(self.model.shapes)
            self.history_updated.emit()
        return res

    def jump_to_history(self, index: int) -> bool:
        res = self.model.jump_to_history(index)
        if res:
            self.update_canvas()
            self.canvas.set_shapes_ref(self.model.shapes)
            self.history_updated.emit()
        return res

    # --- Drawing ---
    def set_draw_mode(self, mode):
        self.canvas.set_mode(mode)

    def set_tool_properties(self, color, width):
        self.canvas.set_tool_properties(color, width)

    def on_shape_added(self, shape):
        self.model.push_state(f"Add {shape.type}")
        self.history_updated.emit()

    def on_shape_updated(self, shape):
        action = "Update Shape" if shape else "Remove Shape"
        self.model.push_state(action)
        self.history_updated.emit()

    def remove_background(self):
        """Starts the background removal process in a separate thread."""
        if not self.model.original_image:
            return

        from src.utils.background_remover import BackgroundRemoverWorker
        from PyQt6.QtWidgets import QProgressDialog
        from PyQt6.QtCore import Qt

        self.progress = QProgressDialog("Removing Background... (This may take a while)", "Cancel", 0, 0, self)
        self.progress.setWindowModality(Qt.WindowModality.WindowModal)
        self.progress.show()

        self.worker = BackgroundRemoverWorker(self.model.original_image.copy())
        self.worker.finished.connect(self.on_bg_removed)
        self.worker.error.connect(self.on_bg_error)
        self.worker.start()
        logger.info("Background removal started.")

    def on_bg_removed(self, new_image):
        self.progress.close()
        self.model.set_new_image(new_image, "Remove Background")
        self.update_canvas()
        self.history_updated.emit()
        logger.info("Background removal completed successfully.")

    def on_bg_error(self, error_msg):
        self.progress.close()
        logger.error(f"Background removal failed: {error_msg}")
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.critical(self, "Error", f"Failed to remove background:\n{error_msg}")
