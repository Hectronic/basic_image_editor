"""
Basic Image Editor
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

from PyQt6.QtWidgets import QWidget, QSizePolicy, QInputDialog
from PyQt6.QtGui import QPainter, QPen, QColor, QCursor, QFont, QImage, QPolygonF
from PyQt6.QtCore import Qt, QRect, QPoint, QRectF, QPointF, QSize, QSizeF, QTimer

from src.model.shapes import LineShape, RectShape, EllipseShape, ArrowShape, TextShape, PenShape
from src.processing.straighten import compute_angle_from_reference_line

class CanvasWidget(QWidget):
    """
    Displays the image and handles crop selection and vector drawing.
    """
    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus) # Accept key events
        self.setMouseTracking(True)
        
        self.qt_image = None
        self.zoom_factor = 1.0
        self.pan_offset = QPoint(0, 0)
        
        # Modes: 'NONE', 'CROP', 'AI_ERASE', 'STRAIGHTEN_H', 'STRAIGHTEN_V', 'STRAIGHTEN_AUTO',
        #        'SELECT_SHAPE', 'DRAW_LINE', 'DRAW_RECT', 'DRAW_ELLIPSE', 'DRAW_ARROW', 'DRAW_TEXT'
        self.mode = 'NONE'
        
        # Tools Properties
        self.current_color = QColor(255, 0, 0)
        self.current_width = 3
        
        self.shapes = [] # Reference to model's shapes
        self.selected_shape = None
        
        self.selection_rect = QRect() # For Crop
        self.crop_norm_rect: QRectF | None = None  # Normalized [0..1] crop frame for resize/zoom stability
        self.crop_aspect_ratio: float | None = None  # Locked W/H aspect ratio or None for free crop
        self.crop_aspect_label: str = "Libre"
        self.source_resolution: tuple[int, int] | None = None

        # Configurable Composition Guides (shared across Crop & Straighten)
        # Modes: 'thirds' | 'grid' | 'golden' | 'diagonals' | 'none'
        self.guide_mode: str = "thirds"
        self.show_center_lines: bool = True
        self.straighten_guide_active: bool = False

        # Interactive Reference-Line Straighten State (Horizontal / Vertical / Auto Axis)
        self._straighten_p1_img: QPointF | None = None
        self._straighten_p2_img: QPointF | None = None
        self._detected_straighten_lines: list[tuple[float, float, float, float]] = []
        self._detected_lines_timer = QTimer(self)
        self._detected_lines_timer.setSingleShot(True)
        self._detected_lines_timer.timeout.connect(self._clear_detected_straighten_lines)

        # AI Context-Aware Erase Mask State (resolution-independent normalized coordinates)
        self.ai_erase_tool = "brush"  # "brush" | "rect"
        self.ai_erase_brush_radius = 28  # image pixels on working proxy
        self.ai_erase_strokes: list[dict] = []
        self._ai_erase_active_stroke: dict | None = None
        self._ai_erase_rect_start_img: QPointF | None = None
        self._hover_pos: QPoint | None = None
        
        # Interaction State
        self.is_creating = False 
        self.is_moving = False
        self.is_resizing = False
        self.is_panning = False
        self.resize_handle = None 
        self.start_point = QPoint()     # For Crop (Int)
        self.start_point_f = QPointF()  # For Shapes (Float)
        self.last_mouse_pos = QPoint()

        # Layout details
        self.img_draw_rect = QRect()
        self.scale_factor = 1.0

        # Signals / Callbacks
        self.crop_completed = None 
        self.crop_cancelled = None
        self.crop_applied = None
        self.shape_added = None # callback(shape)
        self.shape_updated = None # callback(shape)
        self.ai_erase_requested = None      # callback(strokes: list[dict])
        self.ai_erase_mask_changed = None   # callback(stroke_count: int)
        self.ai_erase_brush_changed = None  # callback(radius_px: int)
        self.ai_erase_cancelled = None      # callback()
        self.straighten_line_completed = None  # callback(p1: tuple[float, float], p2: tuple[float, float], axis: str)
        self.straighten_cancelled = None       # callback()
        
        self.handle_size = 10

    @property
    def is_straighten_mode(self) -> bool:
        return self.mode in ("STRAIGHTEN_H", "STRAIGHTEN_V", "STRAIGHTEN_AUTO")

    @property
    def crop_mode(self):
        return self.mode == 'CROP'

    @crop_mode.setter
    def crop_mode(self, value):
        self.set_mode('CROP' if value else 'SELECT_SHAPE')

    def set_image(self, qt_image):
        self.qt_image = qt_image
        if self.mode != 'CROP':
            self.selection_rect = QRect()
            self.crop_norm_rect = None
        self.update()

    def set_shapes_ref(self, shapes_list):
        self.shapes = shapes_list
        self.selected_shape = None
        self.update()
        
    def set_zoom(self, factor):
        self.zoom_factor = factor
        self.update()

    def zoom_in(self):
        self.zoom_factor *= 1.1
        self.update()

    def zoom_out(self):
        self.zoom_factor /= 1.1
        if self.zoom_factor < 0.1: self.zoom_factor = 0.1
        self.update()

    def set_mode(self, mode):
        prev_mode = self.mode
        self.mode = mode
        if mode != 'CROP':
            self.selection_rect = QRect()
            self.crop_norm_rect = None
        self.is_creating = False
        self.is_moving = False
        self.is_resizing = False
        self.selected_shape = None
        self._ai_erase_active_stroke = None
        self._ai_erase_rect_start_img = None
        self._straighten_p1_img = None
        self._straighten_p2_img = None
        if prev_mode == 'AI_ERASE' and mode != 'AI_ERASE':
            self.clear_ai_erase_mask()
        if mode == 'CROP' and self.crop_norm_rect is None and self.qt_image and not self.qt_image.isNull():
            if self.crop_aspect_ratio is not None:
                self.set_crop_aspect_ratio(self.crop_aspect_ratio, self.crop_aspect_label)
            else:
                self.set_crop_norm_rect(QRectF(0.05, 0.05, 0.90, 0.90))
        self.update()
        
        if mode == 'CROP' or mode in ('STRAIGHTEN_H', 'STRAIGHTEN_V', 'STRAIGHTEN_AUTO'):
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif mode == 'AI_ERASE':
            self.setCursor(
                Qt.CursorShape.CrossCursor
                if self.ai_erase_tool == "rect"
                else Qt.CursorShape.BlankCursor
            )
        elif mode.startswith('DRAW_'):
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    # --- Configurable Composition Guides & Aspect-Locked Crop API ---
    def set_guide_mode(self, mode: str):
        if mode in ("thirds", "grid", "golden", "diagonals", "none"):
            self.guide_mode = mode
            self.update()

    def set_show_center_lines(self, show: bool):
        self.show_center_lines = bool(show)
        self.update()

    def set_straighten_guide_active(self, active: bool):
        self.straighten_guide_active = bool(active)
        self.update()

    def flash_detected_straighten_lines(
        self,
        lines_norm: list[tuple[float, float, float, float]] | None,
        duration_ms: int = 1600,
    ):
        """Briefly highlights the consensus structural lines detected by Auto-Straighten."""
        self._detected_straighten_lines = list(lines_norm or [])
        if self._detected_straighten_lines:
            self._detected_lines_timer.start(max(300, int(duration_ms)))
        else:
            self._detected_lines_timer.stop()
        self.update()

    def _clear_detected_straighten_lines(self):
        self._detected_straighten_lines = []
        self.update()

    def set_crop_norm_rect(self, norm_rect: QRectF | None):
        if norm_rect is None:
            self.crop_norm_rect = None
            self.selection_rect = QRect()
        else:
            x0 = max(0.0, min(0.98, float(norm_rect.left())))
            y0 = max(0.0, min(0.98, float(norm_rect.top())))
            x1 = max(x0 + 0.02, min(1.0, float(norm_rect.right())))
            y1 = max(y0 + 0.02, min(1.0, float(norm_rect.bottom())))
            self.crop_norm_rect = QRectF(x0, y0, x1 - x0, y1 - y0)
            self._sync_selection_rect_from_norm()
        self.update()

    def _sync_selection_rect_from_norm(self):
        if self.crop_norm_rect is None or self.img_draw_rect.isEmpty():
            return
        ir = self.img_draw_rect
        x = ir.left() + int(round(self.crop_norm_rect.left() * ir.width()))
        y = ir.top() + int(round(self.crop_norm_rect.top() * ir.height()))
        w = max(20, int(round(self.crop_norm_rect.width() * ir.width())))
        h = max(20, int(round(self.crop_norm_rect.height() * ir.height())))
        x = max(ir.left(), min(ir.right() - w + 1, x))
        y = max(ir.top(), min(ir.bottom() - h + 1, y))
        self.selection_rect = QRect(x, y, min(w, ir.width()), min(h, ir.height()))

    def _sync_norm_from_selection_rect(self):
        if self.selection_rect.isEmpty() or self.img_draw_rect.isEmpty():
            return
        ir = self.img_draw_rect
        iw = max(1.0, float(ir.width()))
        ih = max(1.0, float(ir.height()))
        x0 = max(0.0, min(1.0, (self.selection_rect.left() - ir.left()) / iw))
        y0 = max(0.0, min(1.0, (self.selection_rect.top() - ir.top()) / ih))
        x1 = max(x0 + 0.01, min(1.0, (self.selection_rect.right() + 1 - ir.left()) / iw))
        y1 = max(y0 + 0.01, min(1.0, (self.selection_rect.bottom() + 1 - ir.top()) / ih))
        self.crop_norm_rect = QRectF(x0, y0, x1 - x0, y1 - y0)

    def set_crop_aspect_ratio(
        self,
        ratio: float | None,
        label: str = "Libre",
        center_norm: tuple[float, float] | None = None,
        box_norm: tuple[float, float, float, float] | None = None,
    ):
        """
        Locks (or unlocks when `ratio=None`) the interactive crop frame to `ratio = W / H`
        and automatically frames the largest fitting box around `center_norm` (or explicit `box_norm`)
        so the user can freely drag/resize what stays inside vs outside before applying.
        """
        self.crop_aspect_ratio = float(ratio) if (ratio is not None and ratio > 0) else None
        self.crop_aspect_label = str(label or "Libre")

        if not self.qt_image or self.qt_image.isNull():
            self.update()
            return

        if box_norm is not None and len(box_norm) == 4:
            x0, y0, x1, y1 = [max(0.0, min(1.0, float(v))) for v in box_norm]
            self.set_crop_norm_rect(QRectF(x0, y0, max(0.05, x1 - x0), max(0.05, y1 - y0)))
            return

        if self.crop_aspect_ratio is None:
            if self.crop_norm_rect is None:
                self.set_crop_norm_rect(QRectF(0.05, 0.05, 0.90, 0.90))
            else:
                self.update()
            return

        img_w = float(self.qt_image.width())
        img_h = float(self.qt_image.height())
        if img_w <= 0 or img_h <= 0:
            return

        # Compute largest box of exact aspect ratio fitting inside (img_w, img_h)
        target_r = self.crop_aspect_ratio
        if (img_w / img_h) >= target_r:
            crop_h = img_h
            crop_w = crop_h * target_r
        else:
            crop_w = img_w
            crop_h = crop_w / target_r

        wn = min(1.0, crop_w / img_w)
        hn = min(1.0, crop_h / img_h)
        cx, cy = center_norm if center_norm is not None else (0.5, 0.5)
        x0 = max(0.0, min(1.0 - wn, float(cx) - wn * 0.5))
        y0 = max(0.0, min(1.0 - hn, float(cy) - hn * 0.5))
        self.set_crop_norm_rect(QRectF(x0, y0, wn, hn))

    def apply_active_crop(self) -> bool:
        """Applies the current interactive crop selection and invokes callbacks."""
        if self.mode != "CROP" or not self.crop_completed:
            return False
        if self.crop_norm_rect is not None and self.qt_image and not self.qt_image.isNull():
            # Use exact floating-point normalized coordinates mapped onto the displayed image
            # so widget resizes, toolbar toggles, zoom/pan, and integer screen truncation
            # never introduce vertical or horizontal crop drift.
            iw = float(self.qt_image.width())
            ih = float(self.qt_image.height())
            nr = self.crop_norm_rect
            rect_img = QRectF(
                nr.left() * iw,
                nr.top() * ih,
                max(1.0, nr.width() * iw),
                max(1.0, nr.height() * ih),
            )
            self.crop_completed(rect_img, 1.0, 0.0, 0.0)
        elif not self.selection_rect.isEmpty():
            self.crop_completed(
                self.selection_rect,
                self.scale_factor,
                self.img_draw_rect.x(),
                self.img_draw_rect.y(),
            )
        else:
            return False

        self.selection_rect = QRect()
        self.crop_norm_rect = None
        if self.crop_applied:
            self.crop_applied()
        self.update()
        return True

    def set_ai_erase_tool(self, tool: str):
        self.ai_erase_tool = "rect" if tool == "rect" else "brush"
        if self.mode == "AI_ERASE":
            self.setCursor(
                Qt.CursorShape.CrossCursor
                if self.ai_erase_tool == "rect"
                else Qt.CursorShape.BlankCursor
            )
        self.update()

    def set_ai_erase_brush_radius(self, radius_px: int):
        self.ai_erase_brush_radius = max(6, min(150, int(radius_px)))
        self.update()

    def clear_ai_erase_mask(self):
        self.ai_erase_strokes.clear()
        self._ai_erase_active_stroke = None
        self._ai_erase_rect_start_img = None
        if self.ai_erase_mask_changed:
            self.ai_erase_mask_changed(0)
        self.update()

    def get_ai_erase_strokes(self) -> list[dict]:
        return [dict(s) for s in self.ai_erase_strokes]

    def _map_to_norm_image(self, pos: QPoint) -> tuple[float, float] | None:
        if not self.qt_image or self.qt_image.isNull():
            return None
        img_pos = self.map_to_image(pos)
        iw = max(1.0, float(self.qt_image.width()))
        ih = max(1.0, float(self.qt_image.height()))
        xn = max(0.0, min(1.0, img_pos.x() / iw))
        yn = max(0.0, min(1.0, img_pos.y() / ih))
        return (round(xn, 5), round(yn, 5))

    def set_tool_properties(self, color, width):
        self.current_color = color
        self.current_width = width
        if self.selected_shape:
            self.selected_shape.color = color
            self.selected_shape.width = width
            if self.shape_updated: self.shape_updated(self.selected_shape)
            self.update()

    # --- Coordinate Mapping ---
    def map_to_image(self, pos):
        """Maps widget coordinate to image coordinate (QPointF)."""
        offset_x = self.img_draw_rect.x()
        offset_y = self.img_draw_rect.y()
        x = (pos.x() - offset_x) / self.scale_factor
        y = (pos.y() - offset_y) / self.scale_factor
        return QPointF(x, y)

    def map_from_image(self, pos_f):
        """Maps image coordinate (QPointF) to widget coordinate."""
        offset_x = self.img_draw_rect.x()
        offset_y = self.img_draw_rect.y()
        x = pos_f.x() * self.scale_factor + offset_x
        y = pos_f.y() * self.scale_factor + offset_y
        return QPointF(x, y)
        
    def map_rect_from_image(self, rect_f):
        tl = self.map_from_image(rect_f.topLeft())
        br = self.map_from_image(rect_f.bottomRight())
        return QRectF(tl, br)

    # --- Handles ---

    def get_handles_for_rect(self, rect):
        """Returns dict of handle rects (in widget coords) for a given widget-space rect."""
        if rect.isEmpty(): return {}
        s = self.handle_size
        hs = s // 2
        r = rect
        return {
            'TL': QRectF(r.left() - hs, r.top() - hs, s, s),
            'TM': QRectF(r.center().x() - hs, r.top() - hs, s, s),
            'TR': QRectF(r.right() - hs, r.top() - hs, s, s),
            'ML': QRectF(r.left() - hs, r.center().y() - hs, s, s),
            'MR': QRectF(r.right() - hs, r.center().y() - hs, s, s),
            'BL': QRectF(r.left() - hs, r.bottom() - hs, s, s),
            'BM': QRectF(r.center().x() - hs, r.bottom() - hs, s, s),
            'BR': QRectF(r.right() - hs, r.bottom() - hs, s, s),
        }

    def get_shape_handles(self, shape):
        if not shape: return {}
        # Special case for Line/Arrow? They just have Start/End
        if shape.type in ['line', 'arrow']:
             p1 = self.map_from_image(shape.start_pos)
             p2 = self.map_from_image(shape.end_pos)
             s = self.handle_size
             hs = s / 2
             return {
                 'START': QRectF(p1.x() - hs, p1.y() - hs, s, s),
                 'END':   QRectF(p2.x() - hs, p2.y() - hs, s, s)
             }
        
        # For Rect/Ellipse/Text, use bounding box
        widget_rect = self.map_rect_from_image(shape.rect)
        return self.get_handles_for_rect(widget_rect)

    def hit_test(self, pos):
        """Returns ('TYPE', payload)."""
        # 1. Check Crop handles if cropping
        if self.mode == 'CROP':
             # ... (Same logic as before but adapted) ...
             # Reusing generic handle logic? 
             # Let's keep existing CROP logic separate or unified.
             # For simplicity, let's just create 'CROP_HANDLE' logic here or rely on old impl style.
             pass 

        # 2. Check Shape Handles (Selected)
        if self.selected_shape and self.mode in ['SELECT_SHAPE', 'NONE']:
            handles = self.get_shape_handles(self.selected_shape)
            pos_f = QPointF(pos)
            for name, rect in handles.items():
                if rect.contains(pos_f):
                    return ('HANDLE', name)
        
        # 3. Check Crop Rect (Inside)
        if self.mode == 'CROP' and not self.selection_rect.isEmpty():
             # Basic rect check
             pass # Implemented inline in MousePress for crop legacy

        # 4. Check Shapes (Hit)
        if self.mode in ['SELECT_SHAPE', 'NONE']:
            # Check in reverse (topmost first)
            img_pos = self.map_to_image(pos)
            for shape in reversed(self.shapes):
                if shape.contains(img_pos):
                    return ('SHAPE', shape)

        return ('NONE', None)

    # --- Paint ---

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#141619"))

        if not self.qt_image or self.qt_image.isNull():
            return

        # Calc Transforms with subtle studio breathing margin
        canvas_size = self.size()
        img_size = self.qt_image.size()
        pad = 24 if (canvas_size.width() > 160 and canvas_size.height() > 160) else 0
        avail_w = max(1, canvas_size.width() - pad * 2)
        avail_h = max(1, canvas_size.height() - pad * 2)
        scale_w = avail_w / img_size.width()
        scale_h = avail_h / img_size.height()
        base_scale = min(scale_w, scale_h)
        self.scale_factor = base_scale * self.zoom_factor

        display_w = int(img_size.width() * self.scale_factor)
        display_h = int(img_size.height() * self.scale_factor)
        center_x = canvas_size.width() // 2
        center_y = canvas_size.height() // 2
        offset_x = center_x - (display_w // 2) + self.pan_offset.x()
        offset_y = center_y - (display_h // 2) + self.pan_offset.y()

        self.img_draw_rect = QRect(offset_x, offset_y, display_w, display_h)
        if self.mode == 'CROP' and self.crop_norm_rect is not None and not (self.is_creating or self.is_moving or self.is_resizing):
            self._sync_selection_rect_from_norm()

        # Draw Image & subtle frame
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(self.img_draw_rect, self.qt_image)
        painter.setPen(QPen(QColor("#282d37"), 1))
        painter.drawRect(self.img_draw_rect.adjusted(-1, -1, 0, 0))

        # Draw Shapes
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for shape in self.shapes:
            self.draw_shape(painter, shape)

        # Draw Overlays (Handles/Selection)
        if self.selected_shape and self.mode in ['SELECT_SHAPE', 'NONE', 'DRAW_TEXT']: # Allow editing text after creation
            self.draw_handles(painter, self.selected_shape)

        # Draw Straightening Composition Guides over full image when straightening is active
        if (self.straighten_guide_active or self.is_straighten_mode) and self.mode != 'CROP':
            self.draw_composition_guides(painter, QRectF(self.img_draw_rect), emphasize_horizon=True)

        # Draw Auto-Straighten detected structural lines flash & interactive reference line
        if self._detected_straighten_lines or self.is_straighten_mode:
            self.draw_straighten_line_ui(painter)

        # Draw Crop Selection (includes configurable thirds/center/grid guides inside crop frame)
        if self.mode == 'CROP':
            self.draw_crop_ui(painter)

        # Draw AI Erase Mask & Live Brush Cursor
        if self.mode == 'AI_ERASE' or self.ai_erase_strokes:
            self.draw_ai_erase_ui(painter)

    def draw_shape(self, painter, shape):
        # Coordinates must be mapped from Image Space to Widget Space
        pen = QPen(shape.color, shape.width * self.scale_factor) # Scale width too? Maybe. Or keep constant visual width?
        # Typically line width scales with zoom, but here shape.width is in Image Pixels.
        pen.setWidthF(shape.width * self.scale_factor)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        if shape.type in ['line', 'arrow']:
            p1 = self.map_from_image(shape.start_pos)
            p2 = self.map_from_image(shape.end_pos)
            painter.drawLine(p1, p2)
            if shape.type == 'arrow':
                # Draw Arrowhead
                import math
                line_vec = p2 - p1
                angle = math.atan2(line_vec.y(), line_vec.x())
                arrow_len = 15 # Constant visual size? Or scaled? Scaled matches image content.
                arrow_len *= self.scale_factor 
                arrow_angle = math.radians(30)
                
                tip1 = p2 - QPointF(arrow_len * math.cos(angle - arrow_angle), arrow_len * math.sin(angle - arrow_angle))
                tip2 = p2 - QPointF(arrow_len * math.cos(angle + arrow_angle), arrow_len * math.sin(angle + arrow_angle))
                painter.drawLine(p2, tip1)
                painter.drawLine(p2, tip2)

        elif shape.type == 'pen' or shape.type == 'eraser':
             if shape.type == 'eraser':
                 painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
                 # Ensure we have a thick enough pen for eraser
                 pen.setWidthF(shape.width * self.scale_factor * 2) # Eraser often larger
                 painter.setPen(pen)
             
             if len(shape.points) > 1:
                 # Need to map points
                 mapped_points = [self.map_from_image(p) for p in shape.points]
                 from PyQt6.QtGui import QPolygonF
                 painter.drawPolyline(QPolygonF(mapped_points))
             
             if shape.type == 'eraser':
                 # Restore composition mode
                 painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

        elif shape.type == 'rect':
            r = self.map_rect_from_image(shape.rect)
            painter.drawRect(r)
        elif shape.type == 'ellipse':
            r = self.map_rect_from_image(shape.rect)
            painter.drawEllipse(r)
        elif shape.type == 'text':
             r = self.map_rect_from_image(shape.rect)
             font = QFont("Arial", int(shape.font_size * self.scale_factor))
             painter.setFont(font)
             painter.setPen(shape.color)
             painter.drawText(r, Qt.AlignmentFlag.AlignLeft, shape.text)
             painter.drawText(r, Qt.AlignmentFlag.AlignLeft, shape.text)
             # Draw dashed box if selected?
             

             
    def draw_handles(self, painter, shape):
        painter.setBrush(QColor("#ffffff"))
        painter.setPen(QColor("#0078d4"))
        handles = self.get_shape_handles(shape)
        for rect in handles.values():
             painter.drawRect(rect)
        
        # Bounding box for non-rect shapes to make it clear?
        if shape.type == 'text':
            r = self.map_rect_from_image(shape.rect)
            pen = QPen(Qt.GlobalColor.lightGray, 1, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(r)

    def draw_composition_guides(
        self,
        painter: QPainter,
        rect: QRectF,
        emphasize_horizon: bool = False,
    ):
        """
        Draws configurable high-contrast studio composition guides (Rule of Thirds 3x3,
        6x6 Level Grid, Golden Ratio Phi, Diagonals) and optional Center Crosshair lines.
        Uses dual-stroke shadow+bright lines so guides remain legible on both dark & bright photos.
        """
        if rect.isEmpty() or rect.width() < 20 or rect.height() < 20:
            return

        x0, y0 = rect.left(), rect.top()
        w, h = rect.width(), rect.height()
        x1, y1 = rect.right(), rect.bottom()

        def _dual_line(p1: QPointF, p2: QPointF, fg_color: QColor, fg_w: float = 1.0, dashed: bool = False):
            style = Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine
            painter.setPen(QPen(QColor(0, 0, 0, 125), fg_w + 1.5, style))
            painter.drawLine(p1, p2)
            painter.setPen(QPen(fg_color, fg_w, style))
            painter.drawLine(p1, p2)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        mode = self.guide_mode
        fg_main = QColor(255, 255, 255, 185)
        fg_subtle = QColor(255, 255, 255, 115)

        if mode == "thirds":
            fracs = (1.0 / 3.0, 2.0 / 3.0)
            for f in fracs:
                _dual_line(QPointF(x0 + w * f, y0), QPointF(x0 + w * f, y1), fg_main, 1.0)
                _dual_line(QPointF(x0, y0 + h * f), QPointF(x1, y0 + h * f), fg_main, 1.0)
            # Subtle power-point intersection dots
            painter.setBrush(QColor(255, 255, 255, 210))
            painter.setPen(QPen(QColor(0, 0, 0, 150), 1.0))
            for fx in fracs:
                for fy in fracs:
                    painter.drawEllipse(QPointF(x0 + w * fx, y0 + h * fy), 3.0, 3.0)

        elif mode == "grid":
            # 6x6 leveling grid (highlights thirds at 2/6 and 4/6 slightly brighter)
            for i in range(1, 6):
                f = i / 6.0
                col = fg_main if i in (2, 4) else fg_subtle
                _dual_line(QPointF(x0 + w * f, y0), QPointF(x0 + w * f, y1), col, 0.9)
                _dual_line(QPointF(x0, y0 + h * f), QPointF(x1, y0 + h * f), col, 0.9)

        elif mode == "golden":
            fracs = (0.381966, 0.618034)
            fg_gold = QColor(242, 204, 96, 200)
            for f in fracs:
                _dual_line(QPointF(x0 + w * f, y0), QPointF(x0 + w * f, y1), fg_gold, 1.0)
                _dual_line(QPointF(x0, y0 + h * f), QPointF(x1, y0 + h * f), fg_gold, 1.0)

        elif mode == "diagonals":
            _dual_line(QPointF(x0, y0), QPointF(x1, y1), fg_main, 1.0)
            _dual_line(QPointF(x1, y0), QPointF(x0, y1), fg_main, 1.0)
            for f in (1.0 / 3.0, 2.0 / 3.0):
                _dual_line(QPointF(x0 + w * f, y0), QPointF(x0 + w * f, y1), fg_subtle, 0.8)
                _dual_line(QPointF(x0, y0 + h * f), QPointF(x1, y0 + h * f), fg_subtle, 0.8)

        # Center horizontal & vertical reference lines + crisp center crosshair (+)
        if self.show_center_lines or emphasize_horizon:
            cx = x0 + w * 0.5
            cy = y0 + h * 0.5
            center_col = QColor(88, 166, 255, 225) if emphasize_horizon else QColor(88, 166, 255, 195)
            line_w = 1.3 if emphasize_horizon else 1.0
            _dual_line(QPointF(x0, cy), QPointF(x1, cy), center_col, line_w, dashed=not emphasize_horizon)
            _dual_line(QPointF(cx, y0), QPointF(cx, y1), center_col, line_w, dashed=True)
            # Crisp center crosshair mark
            arm = 9.0
            _dual_line(QPointF(cx - arm, cy), QPointF(cx + arm, cy), QColor(255, 255, 255, 240), 1.6, dashed=False)
            _dual_line(QPointF(cx, cy - arm), QPointF(cx, cy + arm), QColor(255, 255, 255, 240), 1.6, dashed=False)

        painter.restore()

    def draw_straighten_line_ui(self, painter: QPainter):
        """
        Draws (a) brief highlight of Auto-Straighten detected reference segments and
        (b) the live interactive Horizontal / Vertical / Auto alignment line with a
        0°/90° dashed target reference axis and real-time angle pill badge.
        """
        if not self.qt_image or self.qt_image.isNull() or self.img_draw_rect.isEmpty():
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # 1. Auto-straighten consensus lines highlight
        if self._detected_straighten_lines:
            ir = self.img_draw_rect
            dw, dh = float(ir.width()), float(ir.height())
            ox, oy = float(ir.left()), float(ir.top())
            for seg in self._detected_straighten_lines:
                if len(seg) != 4:
                    continue
                p1 = QPointF(ox + seg[0] * dw, oy + seg[1] * dh)
                p2 = QPointF(ox + seg[2] * dw, oy + seg[3] * dh)
                painter.setPen(QPen(QColor(0, 0, 0, 150), 3.6))
                painter.drawLine(p1, p2)
                painter.setPen(QPen(QColor(63, 185, 80, 225), 1.8))
                painter.drawLine(p1, p2)

        # 2. Interactive reference line being traced by the user
        if self.is_straighten_mode and self._straighten_p1_img is not None and self._straighten_p2_img is not None:
            p1_img = (self._straighten_p1_img.x(), self._straighten_p1_img.y())
            p2_img = (self._straighten_p2_img.x(), self._straighten_p2_img.y())
            axis_req = (
                "horizontal"
                if self.mode == "STRAIGHTEN_H"
                else ("vertical" if self.mode == "STRAIGHTEN_V" else "auto")
            )
            delta_deg, resolved_axis = compute_angle_from_reference_line(p1_img, p2_img, axis=axis_req)
            p1_w = self.map_from_image(self._straighten_p1_img)
            p2_w = self.map_from_image(self._straighten_p2_img)
            mid_w = QPointF(0.5 * (p1_w.x() + p2_w.x()), 0.5 * (p1_w.y() + p2_w.y()))
            line_col = QColor("#58a6ff") if resolved_axis == "horizontal" else QColor("#f2cc60")

            # Dashed target 0° horizontal or 90° vertical ghost reference through midpoint
            ir = self.img_draw_rect
            if resolved_axis == "horizontal":
                ref_a = QPointF(ir.left(), mid_w.y())
                ref_b = QPointF(ir.right(), mid_w.y())
            else:
                ref_a = QPointF(mid_w.x(), ir.top())
                ref_b = QPointF(mid_w.x(), ir.bottom())
            painter.setPen(QPen(QColor(0, 0, 0, 130), 2.4, Qt.PenStyle.DashLine))
            painter.drawLine(ref_a, ref_b)
            ghost_col = QColor(line_col)
            ghost_col.setAlpha(155)
            painter.setPen(QPen(ghost_col, 1.2, Qt.PenStyle.DashLine))
            painter.drawLine(ref_a, ref_b)

            # High-contrast traced line
            painter.setPen(QPen(QColor(0, 0, 0, 185), 4.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(p1_w, p2_w)
            painter.setPen(QPen(line_col, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(p1_w, p2_w)

            # Endpoint circular handles
            painter.setBrush(QColor("#ffffff"))
            painter.setPen(QPen(line_col, 2.0))
            painter.drawEllipse(p1_w, 5.0, 5.0)
            painter.drawEllipse(p2_w, 5.0, 5.0)

            # Floating live angle badge
            icon_txt = "➖ Horizonte" if resolved_axis == "horizontal" else "┃ Vertical"
            badge_txt = f" {icon_txt} · {delta_deg:+.1f}° "
            font = QFont()
            font.setPointSize(9)
            font.setBold(True)
            painter.setFont(font)
            fm = painter.fontMetrics()
            bw = fm.horizontalAdvance(badge_txt) + 10
            bh = fm.height() + 6
            bx = int(round(mid_w.x() - bw * 0.5))
            by = int(round(mid_w.y() - bh - 12))
            if by < 6:
                by = int(round(mid_w.y() + 12))
            bx = max(6, min(self.width() - bw - 6, bx))
            badge_rect = QRect(bx, by, bw, bh)
            painter.setBrush(QColor(18, 22, 28, 225))
            painter.setPen(QPen(line_col, 1.2))
            painter.drawRoundedRect(badge_rect, 5, 5)
            painter.setPen(QColor("#f0f6fc"))
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, badge_txt)

        painter.restore()

    def draw_crop_ui(self, painter):
        if self.selection_rect.isEmpty():
            return
        
        # Dim outside region clearly so user sees exactly what stays inside vs cut outside
        painter.setBrush(QColor(0, 0, 0, 165))
        painter.setPen(Qt.PenStyle.NoPen)
        r = self.selection_rect
        w, h = self.width(), self.height()
        painter.drawRect(0, 0, w, r.top())
        painter.drawRect(0, r.bottom() + 1, w, h - r.bottom())
        painter.drawRect(0, r.top(), r.left(), r.height())
        painter.drawRect(r.right() + 1, r.top(), w - r.right(), r.height())

        # Configurable composition & center guides inside the active crop frame
        self.draw_composition_guides(painter, QRectF(r), emphasize_horizon=False)

        pen = QPen(QColor("#388bfd"), 2, Qt.PenStyle.SolidLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(r)

        # Live aspect & native resolution pill
        if self.crop_norm_rect is not None and self.qt_image and not self.qt_image.isNull():
            ref_w, ref_h = (
                self.source_resolution
                if self.source_resolution
                else (self.qt_image.width(), self.qt_image.height())
            )
            out_w = max(1, int(round(self.crop_norm_rect.width() * ref_w)))
            out_h = max(1, int(round(self.crop_norm_rect.height() * ref_h)))
            badge_txt = f" {self.crop_aspect_label} · {out_w}×{out_h} px "
            font = QFont()
            font.setPointSize(9)
            font.setBold(True)
            painter.setFont(font)
            fm = painter.fontMetrics()
            bw = fm.horizontalAdvance(badge_txt) + 8
            bh = fm.height() + 6
            bx = r.left() + 6
            by = r.top() + 6 if r.height() > bh + 18 else max(4, r.top() - bh - 4)
            badge_rect = QRect(bx, by, bw, bh)
            painter.setBrush(QColor(18, 22, 28, 210))
            painter.setPen(QPen(QColor("#388bfd"), 1))
            painter.drawRoundedRect(badge_rect, 4, 4)
            painter.setPen(QColor("#f0f6fc"))
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, badge_txt)
        
        painter.setBrush(QColor("#ffffff"))
        painter.setPen(QColor("#2f81f7"))
        handles = self.get_handles_for_rect(QRectF(r)) # Convert to Float for unified handle logic
        for rect in handles.values():
            painter.drawRect(rect)

    def draw_ai_erase_ui(self, painter: QPainter):
        """Renders uniform translucent coral-red AI erase mask overlay + live circular brush cursor."""
        if not self.qt_image or self.qt_image.isNull() or self.img_draw_rect.isEmpty():
            return

        strokes = list(self.ai_erase_strokes)
        if self._ai_erase_active_stroke is not None:
            strokes.append(self._ai_erase_active_stroke)

        if strokes:
            dw = max(1, self.img_draw_rect.width())
            dh = max(1, self.img_draw_rect.height())
            min_draw = float(min(dw, dh))

            overlay = QImage(dw, dh, QImage.Format.Format_ARGB32_Premultiplied)
            overlay.fill(Qt.GlobalColor.transparent)
            op = QPainter(overlay)
            op.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            mask_color = QColor(255, 68, 92, 255)

            for st in strokes:
                kind = st.get("kind", "brush")
                if kind == "rect" and st.get("box_norm"):
                    x0n, y0n, x1n, y1n = st["box_norm"]
                    rx0, rx1 = min(x0n, x1n) * dw, max(x0n, x1n) * dw
                    ry0, ry1 = min(y0n, y1n) * dh, max(y0n, y1n) * dh
                    op.setPen(Qt.PenStyle.NoPen)
                    op.setBrush(mask_color)
                    op.drawRect(QRectF(rx0, ry0, max(1.0, rx1 - rx0), max(1.0, ry1 - ry0)))
                else:
                    pts = st.get("points") or []
                    if not pts:
                        continue
                    r_px = max(2.0, float(st.get("radius_norm", 0.02)) * min_draw)
                    mapped = [QPointF(p[0] * dw, p[1] * dh) for p in pts]
                    if len(mapped) == 1:
                        op.setPen(Qt.PenStyle.NoPen)
                        op.setBrush(mask_color)
                        op.drawEllipse(mapped[0], r_px, r_px)
                    else:
                        pen = QPen(mask_color, r_px * 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
                        op.setPen(pen)
                        op.setBrush(Qt.BrushStyle.NoBrush)
                        op.drawPolyline(QPolygonF(mapped))
            op.end()

            painter.save()
            painter.setOpacity(0.52)
            painter.drawImage(self.img_draw_rect.topLeft(), overlay)
            painter.restore()

            # Crisp dashed outline around rectangular selections
            painter.save()
            dash_pen = QPen(QColor("#ff7b72"), 1.5, Qt.PenStyle.DashLine)
            painter.setPen(dash_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for st in strokes:
                if st.get("kind") == "rect" and st.get("box_norm"):
                    x0n, y0n, x1n, y1n = st["box_norm"]
                    ox, oy = self.img_draw_rect.x(), self.img_draw_rect.y()
                    rx0, rx1 = ox + min(x0n, x1n) * dw, ox + max(x0n, x1n) * dw
                    ry0, ry1 = oy + min(y0n, y1n) * dh, oy + max(y0n, y1n) * dh
                    painter.drawRect(QRectF(rx0, ry0, max(1.0, rx1 - rx0), max(1.0, ry1 - ry0)))
            painter.restore()

        # Live circular brush cursor preview when hovering in AI_ERASE brush mode
        if self.mode == "AI_ERASE" and self.ai_erase_tool == "brush" and self._hover_pos is not None:
            r_vis = max(3.0, self.ai_erase_brush_radius * self.scale_factor)
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setBrush(QColor(255, 68, 92, 42))
            painter.setPen(QPen(QColor(0, 0, 0, 180), 2.5))
            painter.drawEllipse(QPointF(self._hover_pos), r_vis, r_vis)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(255, 255, 255, 235), 1.2))
            painter.drawEllipse(QPointF(self._hover_pos), r_vis, r_vis)
            painter.restore()

    def leaveEvent(self, event):
        self._hover_pos = None
        if self.mode == "AI_ERASE":
            self.update()
        super().leaveEvent(event)

    # --- Mouse Events ---

    def mousePressEvent(self, event):
        if not self.qt_image: return 
        pos = event.pos()

        # Panning
        if event.button() == Qt.MouseButton.MiddleButton:
            self.is_panning = True
            self.last_mouse_pos = pos
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        # 1. CROP MODE
        if self.mode == 'CROP':
             # Legacy Crop Logic or Adapted
             # Check handles first
             handles = self.get_handles_for_rect(QRectF(self.selection_rect))
             clicked_handle = None
             for name, rect in handles.items():
                 if rect.contains(QPointF(pos)):
                     clicked_handle = name
                     break
            
             if clicked_handle:
                 self.is_resizing = True
                 self.resize_handle = clicked_handle
                 self.last_mouse_pos = pos
             elif self.selection_rect.contains(pos):
                 self.is_moving = True
                 self.last_mouse_pos = pos
             else:
                 self.is_creating = True
                 self.start_point = pos
                 self.selection_rect = QRect()
             self.update()
             return

        # 1B. AI ERASE MASK PAINTING MODE
        if self.mode == 'AI_ERASE':
             self._hover_pos = pos
             if event.button() == Qt.MouseButton.RightButton:
                 if self.ai_erase_strokes:
                     self.ai_erase_strokes.pop()
                     if self.ai_erase_mask_changed:
                         self.ai_erase_mask_changed(len(self.ai_erase_strokes))
                     self.update()
                 return
             if event.button() != Qt.MouseButton.LeftButton:
                 return
             norm_pt = self._map_to_norm_image(pos)
             if norm_pt is None:
                 return
             self.is_creating = True
             use_rect = self.ai_erase_tool == "rect" or bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
             if use_rect:
                 self._ai_erase_rect_start_img = QPointF(norm_pt[0], norm_pt[1])
                 self._ai_erase_active_stroke = {
                     "kind": "rect",
                     "box_norm": [norm_pt[0], norm_pt[1], norm_pt[0], norm_pt[1]],
                 }
             else:
                 min_dim = max(1.0, float(min(self.qt_image.width(), self.qt_image.height())))
                 r_norm = round(self.ai_erase_brush_radius / min_dim, 5)
                 self._ai_erase_active_stroke = {
                     "kind": "brush",
                     "points": [[norm_pt[0], norm_pt[1]]],
                     "radius_norm": r_norm,
                 }
             self.update()
             return

        # 1C. STRAIGHTEN REFERENCE-LINE MODE (Horizontal / Vertical / Auto)
        if self.is_straighten_mode:
             if event.button() == Qt.MouseButton.RightButton:
                 self._straighten_p1_img = None
                 self._straighten_p2_img = None
                 self.is_creating = False
                 self.update()
                 return
             if event.button() != Qt.MouseButton.LeftButton:
                 return
             img_pos = self.map_to_image(pos)
             iw = float(self.qt_image.width())
             ih = float(self.qt_image.height())
             clamped = QPointF(max(0.0, min(iw, img_pos.x())), max(0.0, min(ih, img_pos.y())))
             self._straighten_p1_img = clamped
             self._straighten_p2_img = clamped
             self.is_creating = True
             self.update()
             return

        # 2. DRAWING MODES
        if self.mode.startswith('DRAW_'):
             self.is_creating = True
             img_pos = self.map_to_image(pos)
             self.start_point_f = img_pos
             
             # Create Shape
             if self.mode == 'DRAW_LINE': shape = LineShape()
             elif self.mode == 'DRAW_ARROW': shape = ArrowShape()
             elif self.mode == 'DRAW_ELLIPSE': shape = EllipseShape()
             elif self.mode == 'DRAW_RECT': shape = RectShape()
             elif self.mode == 'DRAW_TEXT': shape = TextShape()
             elif self.mode == 'DRAW_PEN': shape = PenShape()
             elif self.mode == 'DRAW_ERASER':
                  shape = PenShape()
                  shape.type = 'eraser'
                  shape.width = self.current_width * 2 # Default thicker eraser
             
             shape.color = self.current_color
             shape.width = self.current_width
             
             if hasattr(shape, 'set_points'):
                 shape.set_points(img_pos, img_pos)
             else:
                 shape.rect = QRectF(img_pos, QSizeF(1,1)) # Tiny start
                 
             self.selected_shape = shape
             self.shapes.append(shape) # Temporary add
             self.update()
             return

        # 3. SELECT MODE
        if self.mode in ['SELECT_SHAPE', 'NONE']:
             hit_type, payload = self.hit_test(pos)
             
             if hit_type == 'HANDLE':
                 self.is_resizing = True
                 self.resize_handle = payload
                 self.last_mouse_pos = pos
             elif hit_type == 'SHAPE':
                 self.selected_shape = payload
                 self.is_moving = True
                 self.last_mouse_pos = pos
                 self.update()
             else:
                 self.selected_shape = None
                 self.update()

    def mouseMoveEvent(self, event):
        pos = event.pos()
        
        if self.is_panning:
            delta = pos - self.last_mouse_pos
            self.last_mouse_pos = pos
            self.pan_offset += delta
            self.update()
            return

        # AI ERASE Logic
        if self.mode == 'AI_ERASE':
            self._hover_pos = pos
            if self.is_creating and self._ai_erase_active_stroke is not None:
                norm_pt = self._map_to_norm_image(pos)
                if norm_pt is not None:
                    if self._ai_erase_active_stroke.get("kind") == "rect" and self._ai_erase_rect_start_img is not None:
                        sx, sy = self._ai_erase_rect_start_img.x(), self._ai_erase_rect_start_img.y()
                        self._ai_erase_active_stroke["box_norm"] = [
                            round(min(sx, norm_pt[0]), 5),
                            round(min(sy, norm_pt[1]), 5),
                            round(max(sx, norm_pt[0]), 5),
                            round(max(sy, norm_pt[1]), 5),
                        ]
                    else:
                        pts = self._ai_erase_active_stroke["points"]
                        if not pts or (abs(pts[-1][0] - norm_pt[0]) + abs(pts[-1][1] - norm_pt[1])) > 0.002:
                            pts.append([norm_pt[0], norm_pt[1]])
            self.update()
            return

        # STRAIGHTEN REFERENCE-LINE Logic
        if self.is_straighten_mode:
            if self.is_creating and self._straighten_p1_img is not None and self.qt_image:
                img_pos = self.map_to_image(pos)
                iw = float(self.qt_image.width())
                ih = float(self.qt_image.height())
                self._straighten_p2_img = QPointF(
                    max(0.0, min(iw, img_pos.x())),
                    max(0.0, min(ih, img_pos.y())),
                )
                self.update()
            return

        # CROP Logic
        if self.mode == 'CROP':
             if not (self.is_creating or self.is_moving or self.is_resizing):
                 # Hover Cursor Update
                 handles = self.get_handles_for_rect(QRectF(self.selection_rect))
                 cursor_set = False
                 for name, rect in handles.items():
                     if rect.contains(QPointF(pos)):
                         if name in ['TL', 'BR']: self.setCursor(Qt.CursorShape.SizeFDiagCursor)
                         elif name in ['TR', 'BL']: self.setCursor(Qt.CursorShape.SizeBDiagCursor)
                         elif name in ['TM', 'BM']: self.setCursor(Qt.CursorShape.SizeVerCursor)
                         elif name in ['ML', 'MR']: self.setCursor(Qt.CursorShape.SizeHorCursor)
                         cursor_set = True
                         break
                 if not cursor_set:
                     if self.selection_rect.contains(pos):
                         self.setCursor(Qt.CursorShape.SizeAllCursor)
                     else:
                         self.setCursor(Qt.CursorShape.CrossCursor)

             elif self.is_creating:
                 ir = self.img_draw_rect
                 px = max(ir.left(), min(ir.right(), pos.x()))
                 py = max(ir.top(), min(ir.bottom(), pos.y()))
                 sx = max(ir.left(), min(ir.right(), self.start_point.x()))
                 sy = max(ir.top(), min(ir.bottom(), self.start_point.y()))
                 if self.crop_aspect_ratio is not None:
                     ar = self.crop_aspect_ratio
                     dx = px - sx
                     dy = py - sy
                     sign_x = 1 if dx >= 0 else -1
                     sign_y = 1 if dy >= 0 else -1
                     max_w = (ir.right() - sx) if sign_x > 0 else (sx - ir.left())
                     max_h = (ir.bottom() - sy) if sign_y > 0 else (sy - ir.top())
                     w_try = max(24.0, abs(dx))
                     h_try = w_try / ar
                     if h_try > max_h:
                         h_try = max_h
                         w_try = h_try * ar
                     if w_try > max_w:
                         w_try = max_w
                         h_try = w_try / ar
                     ex = int(round(sx + sign_x * w_try))
                     ey = int(round(sy + sign_y * h_try))
                     self.selection_rect = QRect(QPoint(sx, sy), QPoint(ex, ey)).normalized().intersected(ir)
                 else:
                     self.selection_rect = QRect(QPoint(sx, sy), QPoint(px, py)).normalized().intersected(ir)
                 self._sync_norm_from_selection_rect()
             elif self.is_moving:
                 delta = pos - self.last_mouse_pos
                 self.last_mouse_pos = pos
                 ir = self.img_draw_rect
                 r = self.selection_rect
                 nx = max(ir.left(), min(ir.right() - r.width() + 1, r.x() + delta.x()))
                 ny = max(ir.top(), min(ir.bottom() - r.height() + 1, r.y() + delta.y()))
                 self.selection_rect = QRect(nx, ny, r.width(), r.height())
                 self._sync_norm_from_selection_rect()
             elif self.is_resizing:
                 delta = pos - self.last_mouse_pos
                 self.last_mouse_pos = pos
                 ir = self.img_draw_rect
                 r = self.selection_rect
                 x, y, w, h = r.x(), r.y(), r.width(), r.height()
                 dx = delta.x()
                 dy = delta.y()

                 if self.crop_aspect_ratio is not None:
                     ar = self.crop_aspect_ratio
                     right_edge = r.right() + 1
                     bottom_edge = r.bottom() + 1
                     if 'L' in self.resize_handle or 'R' in self.resize_handle:
                         new_w = max(24.0, (w - dx) if 'L' in self.resize_handle else (w + dx))
                         new_h = new_w / ar
                     else:
                         new_h = max(24.0, (h - dy) if 'T' in self.resize_handle else (h + dy))
                         new_w = new_h * ar

                     # Anchor opposite edge cleanly
                     nx = (right_edge - new_w) if 'L' in self.resize_handle else (
                         x if 'R' in self.resize_handle else (r.center().x() - new_w * 0.5)
                     )
                     ny = (bottom_edge - new_h) if 'T' in self.resize_handle else (
                         y if 'B' in self.resize_handle else (r.center().y() - new_h * 0.5)
                     )

                     # Clamp inside img_draw_rect while strictly maintaining aspect ratio
                     max_avail_w = (right_edge - ir.left()) if 'L' in self.resize_handle else (
                         (ir.right() + 1 - x) if 'R' in self.resize_handle else ir.width()
                     )
                     max_avail_h = (bottom_edge - ir.top()) if 'T' in self.resize_handle else (
                         (ir.bottom() + 1 - y) if 'B' in self.resize_handle else ir.height()
                     )
                     if new_w > max_avail_w:
                         new_w = float(max_avail_w)
                         new_h = new_w / ar
                     if new_h > max_avail_h:
                         new_h = float(max_avail_h)
                         new_w = new_h * ar

                     nx = (right_edge - new_w) if 'L' in self.resize_handle else (
                         x if 'R' in self.resize_handle else (r.center().x() - new_w * 0.5)
                     )
                     ny = (bottom_edge - new_h) if 'T' in self.resize_handle else (
                         y if 'B' in self.resize_handle else (r.center().y() - new_h * 0.5)
                     )
                     nw_i = max(20, int(round(new_w)))
                     nh_i = max(20, int(round(new_h)))
                     nx_i = max(ir.left(), min(ir.right() - nw_i + 1, int(round(nx))))
                     ny_i = max(ir.top(), min(ir.bottom() - nh_i + 1, int(round(ny))))
                     self.selection_rect = QRect(nx_i, ny_i, nw_i, nh_i)
                 else:
                     if 'L' in self.resize_handle:
                         x += dx
                         w -= dx
                     if 'R' in self.resize_handle:
                         w += dx
                     if 'T' in self.resize_handle:
                         y += dy
                         h -= dy
                     if 'B' in self.resize_handle:
                         h += dy
                     self.selection_rect = QRect(x, y, w, h).normalized().intersected(ir)
                 self._sync_norm_from_selection_rect()

             self.update()
             return

        # DRAWING Logic
        if self.is_creating:
             img_pos = self.map_to_image(pos)
             shape = self.selected_shape
             
             if shape.type == 'text':
                 return # Text doesn't drag-resize on creation usually, or drags box?
                 
             if shape.type in ['line', 'arrow']:
                 shape.set_points(self.start_point_f, img_pos)
             elif shape.type == 'pen' or shape.type == 'eraser':
                 shape.add_point(img_pos)
             else:
                 shape.rect = QRectF(self.start_point_f, img_pos).normalized()
             self.update()

        # EDITING Logic
        elif self.selected_shape:
             img_pos = self.map_to_image(pos)
             last_img_pos = self.map_to_image(self.last_mouse_pos)
             delta = img_pos - last_img_pos
             
             if self.is_moving:
                 self.selected_shape.move(delta)
                 self.last_mouse_pos = pos
                 self.update()
             elif self.is_resizing:
                 self.handle_shape_resize(self.selected_shape, self.resize_handle, delta)
                 self.last_mouse_pos = pos
                 self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self.is_panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return

        if self.mode == 'AI_ERASE':
            if self.is_creating and self._ai_erase_active_stroke is not None:
                st = self._ai_erase_active_stroke
                valid = True
                if st.get("kind") == "rect":
                    b = st.get("box_norm", [0, 0, 0, 0])
                    valid = (abs(b[2] - b[0]) > 0.003) and (abs(b[3] - b[1]) > 0.003)
                if valid:
                    self.ai_erase_strokes.append(st)
                    if self.ai_erase_mask_changed:
                        self.ai_erase_mask_changed(len(self.ai_erase_strokes))
                self._ai_erase_active_stroke = None
                self._ai_erase_rect_start_img = None
            self.is_creating = False
            self.update()
            return

        if self.is_straighten_mode:
            if self.is_creating and self._straighten_p1_img is not None and self._straighten_p2_img is not None:
                p1 = (float(self._straighten_p1_img.x()), float(self._straighten_p1_img.y()))
                p2 = (float(self._straighten_p2_img.x()), float(self._straighten_p2_img.y()))
                axis_req = (
                    "horizontal"
                    if self.mode == "STRAIGHTEN_H"
                    else ("vertical" if self.mode == "STRAIGHTEN_V" else "auto")
                )
                self._straighten_p1_img = None
                self._straighten_p2_img = None
                self.is_creating = False
                dx = p2[0] - p1[0]
                dy = p2[1] - p1[1]
                if (dx * dx + dy * dy) >= 36.0 and self.straighten_line_completed:
                    self.straighten_line_completed(p1, p2, axis_req)
                self.update()
                return
            self.is_creating = False
            return

        if self.is_creating:
            if self.mode == 'DRAW_TEXT':
                 # Prompt for text
                 text, ok = QInputDialog.getText(self, "Text Input", "Enter text:")
                 if ok and text:
                     self.selected_shape.text = text
                     # Estimate size?
                     self.selected_shape.rect.setWidth(len(text) * 15) 
                     self.selected_shape.rect.setHeight(30)
                     if self.shape_added: self.shape_added(self.selected_shape)
                 else:
                     self.shapes.remove(self.selected_shape)
            elif self.mode != 'CROP':
                 if self.shape_added and self.selected_shape: self.shape_added(self.selected_shape)
            
            # Switch back to select mode? Only for drawing shapes, not crop
            if self.mode != 'CROP':
                self.mode = 'SELECT_SHAPE'
                self.setCursor(Qt.CursorShape.ArrowCursor)

        if self.is_moving or self.is_resizing:
             if self.shape_updated and self.selected_shape:
                 self.shape_updated(self.selected_shape)

        self.is_creating = False
        self.is_moving = False
        self.is_resizing = False
        self.resize_handle = None
        self.update()

    def mouseDoubleClickEvent(self, event):
         if self.is_straighten_mode:
             return

         if self.mode == 'CROP':
             self.apply_active_crop()
         elif self.selected_shape and self.selected_shape.type == 'text':
             # Edit Text
             text, ok = QInputDialog.getText(self, "Edit Text", "Edit text:", text=self.selected_shape.text)
             if ok:
                 self.selected_shape.text = text
                 if self.shape_updated: self.shape_updated(self.selected_shape)
                 self.update()
    
    def keyPressEvent(self, event):
         if self.mode == 'AI_ERASE':
              if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                   if self.ai_erase_strokes and self.ai_erase_requested:
                        self.ai_erase_requested(self.get_ai_erase_strokes())
                   return
              elif event.key() == Qt.Key.Key_Escape:
                   self.clear_ai_erase_mask()
                   self.set_mode('SELECT_SHAPE')
                   if self.ai_erase_cancelled:
                        self.ai_erase_cancelled()
                   return
              elif event.key() == Qt.Key.Key_BracketLeft:
                   self.set_ai_erase_brush_radius(self.ai_erase_brush_radius - 6)
                   if self.ai_erase_brush_changed:
                        self.ai_erase_brush_changed(self.ai_erase_brush_radius)
                   return
              elif event.key() == Qt.Key.Key_BracketRight:
                   self.set_ai_erase_brush_radius(self.ai_erase_brush_radius + 6)
                   if self.ai_erase_brush_changed:
                        self.ai_erase_brush_changed(self.ai_erase_brush_radius)
                   return

         if self.is_straighten_mode:
             if event.key() == Qt.Key.Key_Escape:
                 self._straighten_p1_img = None
                 self._straighten_p2_img = None
                 self.is_creating = False
                 self.set_mode('SELECT_SHAPE')
                 if self.straighten_cancelled:
                     self.straighten_cancelled()
                 return

         if self.mode == 'CROP':
             if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                 self.apply_active_crop()
             elif event.key() == Qt.Key.Key_Escape:
                  self.set_mode('SELECT_SHAPE')
                  if self.crop_cancelled:
                       self.crop_cancelled()
         
         elif event.key() == Qt.Key.Key_Delete or event.key() == Qt.Key.Key_Backspace:
              if self.selected_shape:
                   self.shapes.remove(self.selected_shape)
                   self.selected_shape = None
                   # Commit deletion
                   if self.shape_updated: self.shape_updated(None) # Force push
                   self.update()

    def handle_shape_resize(self, shape, handle, delta):
         # Delta is in Image Coordinates
         if shape.type in ['line', 'arrow']:
             if handle == 'START':
                 shape.start_pos += delta
             elif handle == 'END':
                 shape.end_pos += delta
             # Update rect
             shape.rect = QRectF(shape.start_pos, shape.end_pos).normalized()
         else:
             r = shape.rect
             l, t, w, h = r.x(), r.y(), r.width(), r.height()
             
             if 'L' in handle: l += delta.x(); w -= delta.x()
             if 'R' in handle: w += delta.x()
             if 'T' in handle: t += delta.y(); h -= delta.y()
             if 'B' in handle: h += delta.y()
             
             shape.rect = QRectF(l, t, w, h).normalized()

