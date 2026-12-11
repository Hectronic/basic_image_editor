"""
Basic Image Editor
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

import gc
import logging
import math
import os
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageOps, ImageQt

from src.processing.raw_developer import (
    is_raw_file,
    read_raw_iso,
    load_raw_16bit,
    pil_to_float,
    float_to_pil,
    develop_base_image,
)
from src.processing.batch_developer import (
    detect_horizon_angle,
    rotate_and_crop_float,
)
from src.processing.straighten import (
    compute_angle_from_reference_line,
    detect_straighten_angle_detailed,
)
from src.processing.preset_engine import (
    NEUTRAL_SLIDER_VALUES,
    apply_preset,
    get_preset_metadata,
    get_preset_slider_values,
    resolve_preset_id,
)
from src.processing.reveal_assistant import (
    analyze_image,
    compute_auto_develop_params,
    compute_smart_aspect_crop,
    compute_smart_square_crop,
    strip_ai_watermarks_and_swirl,
)
from src.processing.ai_inpainter import (
    inpaint_rgb_float,
    rasterize_normalized_strokes,
)
from src.processing.export_formats import (
    resolve_format_from_path,
    save_developed_image,
)

logger = logging.getLogger(__name__)

# Maximum working dimension for real-time interactive canvas responsiveness (60 FPS).
# Full native resolution (e.g. 24MP 6000x4000 Sony ARW) is rendered on export in `save_image()`.
MAX_WORKING_DIMENSION = 1440


def _apply_classic_adjustments_float(
    rgb_float: np.ndarray,
    brightness: float,
    contrast: float,
    saturation: float,
) -> np.ndarray:
    """Applies classic brightness, contrast, and saturation in pure float32 (zero 8-bit banding)."""
    out = np.clip(rgb_float, 0.0, 1.0).astype(np.float32)
    if abs(brightness - 1.0) > 1e-4:
        out = np.clip(out * float(brightness), 0.0, 1.0)
    if abs(contrast - 1.0) > 1e-4:
        mean_luma = float(np.mean(0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]))
        out = np.clip(mean_luma + (out - mean_luma) * float(contrast), 0.0, 1.0)
    if abs(saturation - 1.0) > 1e-4:
        luma = (0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2])[..., np.newaxis]
        out = np.clip(luma + (out - luma) * float(saturation), 0.0, 1.0)
    return out


def _rotate_array_lanczos(arr: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotates a float32 HxWxC or HxW array counter-clockwise by `angle_deg` with exact 90° fast path or Lanczos4."""
    mod = angle_deg % 360.0
    if abs(mod) < 1e-4 or abs(mod - 360.0) < 1e-4:
        return arr
    if abs(mod - 90.0) < 1e-4:
        return np.ascontiguousarray(np.rot90(arr, k=1))
    if abs(mod - 180.0) < 1e-4:
        return np.ascontiguousarray(np.rot90(arr, k=2))
    if abs(mod - 270.0) < 1e-4:
        return np.ascontiguousarray(np.rot90(arr, k=3))

    h, w = arr.shape[:2]
    center = (w * 0.5, h * 0.5)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])
    new_w = max(1, int(round(h * sin_a + w * cos_a)))
    new_h = max(1, int(round(h * cos_a + w * sin_a)))
    M[0, 2] += (new_w - w) * 0.5
    M[1, 2] += (new_h - h) * 0.5
    rotated = cv2.warpAffine(
        arr,
        M,
        (new_w, new_h),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return np.clip(rotated, 0.0, 1.0)


def _rotate_pil_hq(pil_img: Image.Image, angle_deg: float) -> Image.Image:
    """Rotates a PIL image counter-clockwise using lossless transpose for 90° steps and bicubic otherwise."""
    mod = angle_deg % 360.0
    if abs(mod) < 1e-4 or abs(mod - 360.0) < 1e-4:
        return pil_img.copy()
    if abs(mod - 90.0) < 1e-4:
        return pil_img.transpose(Image.Transpose.ROTATE_90)
    if abs(mod - 180.0) < 1e-4:
        return pil_img.transpose(Image.Transpose.ROTATE_180)
    if abs(mod - 270.0) < 1e-4:
        return pil_img.transpose(Image.Transpose.ROTATE_270)
    return pil_img.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)


class ImageModel:
    """
    Handles Image Processing, v3.0 16-bit float32 RAW Development, ISO-Aware Presets,
    Smart Assistant, and Full-Resolution Native Export with Multi-Level Caching.
    """

    def __init__(self):
        self.original_image = None  # PIL RGBA working proxy (for fast 60 FPS canvas interaction)
        self._source_proxy_image = None  # Untouched initial working proxy for lossless version switching
        self.display_image = None   # Final PIL RGBA proxy ready for display
        self.preview_image = None   # Intermediate PIL RGBA proxy
        self.is_raw = False
        self.filepath = None
        self.iso: int | None = None
        self.source_resolution: tuple[int, int] | None = None
        self.last_exported_size: tuple[int, int] | None = None

        # Non-destructive geometric / base-level operation log replayed on full-resolution export
        self._geo_ops: list[dict] = []

        # Classic adjustment parameters
        self.brightness = 1.0
        self.contrast = 1.0
        self.saturation = 1.0

        # RAW / Reveal parametric adjustments (v3.0 Studio Motor)
        self.ev = 0.0
        self.shadows = 0.0
        self.highlights = 0.0
        self.wb_temp = 0.0
        self.wb_tint = 0.0
        self.denoise = 0.0
        self.sharpen = 0.0
        self.clarity = 0.0
        self.dehaze = 0.0
        self.vibrance = 0.0
        self.straighten_angle = 0.0
        self.last_straighten_info: dict = {}

        # Photographic Preset parameters & slider baseline (prevents double-application when sliders reflect preset values)
        self.active_preset = "none"
        self.preset_intensity = 1.0
        self._preset_slider_baseline: dict[str, float] = dict(NEUTRAL_SLIDER_VALUES)

        # Multi-level caches for instant (<15ms) preset switching & slider dragging
        self._cached_base_img_id = None
        self._cached_base_rgb = None
        self._cached_base_alpha = None
        self._cached_dev_key = None
        self._cached_dev_rgb = None
        self._preset_graded_cache = {}  # (dev_key, preset_id) -> float32 RGB array (intensity=1.0)
        self._cached_analysis = None
        self._cached_analysis_img_id = None

        # Vector Objects
        self.shapes = []

        # History
        self.history = []     # List of dicts representing state
        self.redo_stack = []  # List of dicts representing state (LIFO of undone future states)
        self.max_history = 30

    def _invalidate_caches(self):
        self._cached_base_img_id = None
        self._cached_base_rgb = None
        self._cached_base_alpha = None
        self._cached_dev_key = None
        self._cached_dev_rgb = None
        self._preset_graded_cache.clear()
        self._cached_analysis = None
        self._cached_analysis_img_id = None

    def _reset_parameters(self):
        self.brightness = 1.0
        self.contrast = 1.0
        self.saturation = 1.0
        self.ev = 0.0
        self.shadows = 0.0
        self.highlights = 0.0
        self.wb_temp = 0.0
        self.wb_tint = 0.0
        self.denoise = 0.0
        self.sharpen = 0.0
        self.clarity = 0.0
        self.dehaze = 0.0
        self.vibrance = 0.0
        self.straighten_angle = 0.0
        self.last_straighten_info: dict = {}
        self.active_preset = "none"
        self.preset_intensity = 1.0
        self._preset_slider_baseline = dict(NEUTRAL_SLIDER_VALUES)

    def load_image(self, filepath):
        try:
            self.filepath = filepath
            self.iso = read_raw_iso(filepath)
            self.source_resolution = None
            self.last_exported_size = None
            self._geo_ops = []
            self._invalidate_caches()

            if is_raw_file(filepath):
                rgb_float = load_raw_16bit(filepath, unclipped=True, half_size=True, iso=self.iso)
                h, w, _ = rgb_float.shape
                # half_size=True decodes at exact 1/2 sensor dimensions (already EXIF-oriented)
                self.source_resolution = (w * 2, h * 2)
                if max(h, w) > MAX_WORKING_DIMENSION:
                    scale = MAX_WORKING_DIMENSION / float(max(h, w))
                    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                    rgb_float = cv2.resize(rgb_float, (new_w, new_h), interpolation=cv2.INTER_AREA)
                self.original_image = float_to_pil(rgb_float)
                self._cached_base_img_id = id(self.original_image)
                self._cached_base_rgb = rgb_float
                self._cached_base_alpha = None
                self.is_raw = True
            else:
                with Image.open(filepath) as raw_im:
                    loaded = ImageOps.exif_transpose(raw_im).convert("RGBA")
                w, h = loaded.size
                self.source_resolution = (w, h)
                if max(w, h) > MAX_WORKING_DIMENSION:
                    scale = MAX_WORKING_DIMENSION / float(max(w, h))
                    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                    loaded = loaded.resize((new_w, new_h), Image.Resampling.LANCZOS)
                self.original_image = loaded
                self.is_raw = False

            self._source_proxy_image = self.original_image.copy()
            self._reset_parameters()
            self.preview_image = self.original_image
            self.shapes = []
            self._update_display_image()
            self.history.clear()
            self.redo_stack.clear()
            self.push_state("Load Image")
            logger.info(
                f"Image loaded successfully: {filepath} "
                f"(RAW={self.is_raw}, ISO={self.iso}, native={self.source_resolution}, proxy={self.original_image.size})"
            )
            return True
        except Exception as e:
            logger.error(f"Error loading image {filepath}: {e}")
            print(f"Error loading image: {e}")
            return False

    def render_full_resolution_float(self, progress_callback=None) -> tuple[np.ndarray, np.ndarray | None] | None:
        """
        Renders the current non-destructive edit stack at FULL native sensor/source resolution
        and returns pure `(rgb_float32, alpha_float32 | None)` in `[0, 1]` without 8-bit
        quantization — enabling true 16-bit TIFF/PNG export directly from the float32 motor.
        """
        if not self.original_image:
            return None

        def _report(pct: int, msg: str) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(int(pct), str(msg))
                except Exception:
                    pass

        can_replay_source = (
            bool(self.filepath and os.path.exists(self.filepath))
            and not any(op.get("op") == "replace_image" for op in self._geo_ops)
        )

        if can_replay_source:
            if self.is_raw:
                _report(8, "Decodificando RAW 16-bit a resolución nativa...")
                rgb_f = load_raw_16bit(self.filepath, unclipped=True, half_size=False, iso=self.iso)
                alpha_f = None
            else:
                _report(10, "Cargando imagen a resolución nativa...")
                with Image.open(self.filepath) as full_im:
                    rgb_f, alpha_f = pil_to_float(ImageOps.exif_transpose(full_im).convert("RGBA"))
                if alpha_f is not None and float(np.min(alpha_f)) >= 0.999:
                    alpha_f = None

            if self._geo_ops:
                _report(28, "Aplicando rotaciones, recortes y geometría...")
            # Replay exact geometric & base-cleaning operations at full native resolution
            for op in self._geo_ops:
                kind = op.get("op")
                if kind == "rotate":
                    ang = float(op.get("angle", 0.0))
                    rgb_f = _rotate_array_lanczos(rgb_f, ang)
                    if alpha_f is not None:
                        alpha_f = _rotate_array_lanczos(alpha_f, ang)
                elif kind == "flip":
                    if op.get("horizontal", True):
                        rgb_f = np.ascontiguousarray(np.fliplr(rgb_f))
                        if alpha_f is not None:
                            alpha_f = np.ascontiguousarray(np.fliplr(alpha_f))
                    else:
                        rgb_f = np.ascontiguousarray(np.flipud(rgb_f))
                        if alpha_f is not None:
                            alpha_f = np.ascontiguousarray(np.flipud(alpha_f))
                elif kind == "straighten":
                    ang = float(op.get("angle", 0.0))
                    if abs(ang) > 1e-3:
                        rgb_f = rotate_and_crop_float(rgb_f, angle_deg=ang)
                        if alpha_f is not None:
                            alpha_f = rotate_and_crop_float(alpha_f, angle_deg=ang)
                elif kind == "crop":
                    x0n, y0n, x1n, y1n = op["box_norm"]
                    fh, fw = rgb_f.shape[:2]
                    x0 = max(0, min(fw - 1, int(round(x0n * fw))))
                    y0 = max(0, min(fh - 1, int(round(y0n * fh))))
                    x1 = max(x0 + 1, min(fw, int(round(x1n * fw))))
                    y1 = max(y0 + 1, min(fh, int(round(y1n * fh))))
                    rgb_f = np.ascontiguousarray(rgb_f[y0:y1, x0:x1])
                    if alpha_f is not None:
                        alpha_f = np.ascontiguousarray(alpha_f[y0:y1, x0:x1])
                elif kind == "clean_ai":
                    rgb_f = strip_ai_watermarks_and_swirl(rgb_f)
                elif kind == "ai_inpaint" and op.get("strokes"):
                    _report(34, "Aplicando borrado contextual IA (resolución nativa)...")
                    fh, fw = rgb_f.shape[:2]
                    mask_full = rasterize_normalized_strokes(fw, fh, op["strokes"])
                    if np.any(mask_full > 0):
                        rgb_f, _ = inpaint_rgb_float(rgb_f, mask_full, auto_download=True)
        else:
            _report(18, "Preparando lienzo para exportación...")
            rgb_f, alpha_f = self._ensure_base_float_cached()
            rgb_f = rgb_f.copy()

        # Apply non-destructive fine straightening (Lanczos4 + auto-inscribed crop) at full res
        if abs(self.straighten_angle) > 1e-3:
            _report(38, f"Enderezando horizonte ({self.straighten_angle:+.1f}°)...")
            rgb_f = rotate_and_crop_float(rgb_f, angle_deg=self.straighten_angle)
            if alpha_f is not None:
                alpha_f = rotate_and_crop_float(alpha_f, angle_deg=self.straighten_angle)

        # Apply v3.0 pure float32 reveal pipeline (using deltas relative to preset baseline so preset values are never double-applied)
        eff = self._effective_slider_deltas()
        if self._has_reveal_params():
            _report(52, "Revelando curvas 16-bit, Denoise y Nitidez HD...")
            rgb_f = develop_base_image(
                rgb_f,
                ev=eff["ev"],
                shadows=eff["shadows"],
                highlights=eff["highlights"],
                wb_temp=eff["wb_temp"],
                wb_tint=eff["wb_tint"],
                denoise=eff["denoise"],
                sharpen=eff["sharpen"],
                clarity=eff["clarity"],
                dehaze=eff["dehaze"],
                vibrance=eff["vibrance"],
                iso=self.iso,
            )

        # Apply ISO-aware float32 photographic preset
        if self.active_preset != "none" and self.preset_intensity > 1e-4:
            meta = get_preset_metadata(self.active_preset)
            _report(72, f"Aplicando preset {meta['name']}...")
            rgb_f = apply_preset(rgb_f, self.active_preset, intensity=self.preset_intensity, iso=self.iso)

        # Apply classic adjustments in pure float32 (zero 8-bit banding)
        if abs(eff["brightness"] - 1.0) > 1e-4 or abs(eff["contrast"] - 1.0) > 1e-4 or abs(eff["saturation"] - 1.0) > 1e-4:
            _report(82, "Ajustando tono y saturación final...")
            rgb_f = _apply_classic_adjustments_float(
                rgb_f, eff["brightness"], eff["contrast"], eff["saturation"]
            )

        _report(86, "Preparando imagen final...")
        return rgb_f, alpha_f

    def render_full_resolution(self, progress_callback=None) -> Image.Image | None:
        """
        Renders the current non-destructive edit stack (geometric ops + v3.0 16-bit float32
        RAW/reveal adjustments + ISO-aware preset + classic adjustments) at FULL native
        sensor/source resolution (e.g. 24MP 6000x4000 for Sony .ARW files).
        Optionally invokes `progress_callback(percent: int, stage: str)`.
        """
        rendered = self.render_full_resolution_float(progress_callback=progress_callback)
        if rendered is None:
            return None
        rgb_f, alpha_f = rendered
        out_pil = float_to_pil(rgb_f, alpha_f)
        del rgb_f, alpha_f
        gc.collect()
        return out_pil

    def _composite_shapes_on_pil(self, pil_img: Image.Image) -> Image.Image:
        """Composites vector shapes onto `pil_img`, scaling coordinates proportionally from proxy to export size."""
        if not self.shapes:
            return pil_img

        from PyQt6.QtGui import QPainter, QPen, QFont
        from PyQt6.QtCore import Qt, QPointF

        qimg = ImageQt.ImageQt(pil_img)
        canvas_img = qimg.copy()

        sx = pil_img.width / float(max(1, self.display_image.width)) if self.display_image else 1.0
        sy = pil_img.height / float(max(1, self.display_image.height)) if self.display_image else 1.0

        painter = QPainter(canvas_img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if abs(sx - 1.0) > 1e-3 or abs(sy - 1.0) > 1e-3:
            painter.scale(sx, sy)

        for shape in self.shapes:
            pen = QPen(shape.color, shape.width)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)

            if shape.type == "line" or shape.type == "arrow":
                painter.drawLine(shape.start_pos, shape.end_pos)
                if shape.type == "arrow":
                    line_vec = shape.end_pos - shape.start_pos
                    angle = math.atan2(line_vec.y(), line_vec.x())
                    arrow_len = 15
                    arrow_angle = math.radians(30)

                    p1 = shape.end_pos - QPointF(
                        arrow_len * math.cos(angle - arrow_angle),
                        arrow_len * math.sin(angle - arrow_angle),
                    )
                    p2 = shape.end_pos - QPointF(
                        arrow_len * math.cos(angle + arrow_angle),
                        arrow_len * math.sin(angle + arrow_angle),
                    )
                    painter.drawLine(shape.end_pos, p1)
                    painter.drawLine(shape.end_pos, p2)

            elif shape.type == "rect":
                painter.drawRect(shape.rect)
            elif shape.type == "ellipse":
                painter.drawEllipse(shape.rect)
            elif shape.type == "text":
                font = QFont("Arial", shape.font_size)
                painter.setFont(font)
                painter.setPen(shape.color)
                painter.drawText(shape.rect, Qt.AlignmentFlag.AlignLeft, shape.text)

        painter.end()
        return ImageQt.fromqimage(canvas_img).convert("RGBA")

    def save_image(
        self,
        filepath: str,
        full_resolution: bool = True,
        jpeg_quality: int = 96,
        format_key: str | None = None,
        lossless: bool = False,
        progress_callback=None,
    ) -> bool:
        """
        Exports the developed image at full native resolution (default) in any supported
        studio format (JPEG HD 4:4:4, PNG 8/16-bit, WebP lossy/lossless, AVIF, TIFF 8/16-bit,
        JPEG 2000, PDF 300 DPI, BMP, TGA, QOI, GIF, ICO).
        Optionally invokes `progress_callback(percent: int, stage: str)`.
        """
        if not self.display_image:
            return False

        def _report(pct: int, msg: str) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(int(pct), str(msg))
                except Exception:
                    pass

        try:
            _report(2, "Iniciando exportación...")
            fmt = resolve_format_from_path(filepath, explicit_format=format_key)
            wants_true_16bit = fmt["key"] in ("tiff16", "png16") and not self.shapes

            if full_resolution and wants_true_16bit:
                rendered = self.render_full_resolution_float(progress_callback=progress_callback)
                if rendered is None:
                    return False
                rgb_f, alpha_f = rendered
                exported_size = save_developed_image(
                    filepath,
                    rgb_float=rgb_f,
                    alpha_float=alpha_f,
                    format_key=fmt["key"],
                    quality=int(jpeg_quality),
                    lossless=lossless,
                    progress_callback=progress_callback,
                )
                del rgb_f, alpha_f
                gc.collect()
            else:
                final_img = (
                    self.render_full_resolution(progress_callback=progress_callback)
                    if full_resolution
                    else self.display_image.copy()
                )
                if final_img is None:
                    return False

                if self.shapes:
                    _report(89, "Renderizando anotaciones vectoriales...")
                    final_img = self._composite_shapes_on_pil(final_img)

                exported_size = save_developed_image(
                    filepath,
                    pil_image=final_img,
                    format_key=fmt["key"],
                    quality=int(jpeg_quality),
                    lossless=lossless,
                    progress_callback=progress_callback,
                )

            self.last_exported_size = exported_size
            _report(100, "Exportación completada")
            logger.info(
                f"Exported image to {filepath} (format={fmt['key']}, size={exported_size}, "
                f"full_res={full_resolution}, ISO={self.iso})"
            )
            return True
        except Exception as e:
            logger.error(f"Error saving image to {filepath}: {e}")
            print(f"Error saving image: {e}")
            return False

    def push_state(self, description):
        """
        Saves current state to history.
        Since `self.original_image` is never mutated in-place (geometric ops replace
        `self.original_image` with a new PIL Image instance), storing its reference
        avoids cloning 50-100 MB on every preset or slider change.
        """
        if not self.original_image:
            return

        shapes_copy = [s.copy() for s in self.shapes]
        geo_ops_copy = [dict(op) for op in self._geo_ops]

        state = {
            "image": self.original_image,
            "geo_ops": geo_ops_copy,
            "brightness": self.brightness,
            "contrast": self.contrast,
            "saturation": self.saturation,
            "ev": self.ev,
            "shadows": self.shadows,
            "highlights": self.highlights,
            "wb_temp": self.wb_temp,
            "wb_tint": self.wb_tint,
            "denoise": self.denoise,
            "sharpen": self.sharpen,
            "clarity": self.clarity,
            "dehaze": self.dehaze,
            "vibrance": self.vibrance,
            "straighten_angle": self.straighten_angle,
            "active_preset": self.active_preset,
            "preset_intensity": self.preset_intensity,
            "preset_slider_baseline": dict(self._preset_slider_baseline),
            "shapes": shapes_copy,
            "description": description,
        }

        self.history.append(state)
        if len(self.history) > self.max_history:
            self.history.pop(0)

        self.redo_stack.clear()

    @property
    def current_history_index(self) -> int:
        """Index of the currently active state within `get_history_timeline()`."""
        return len(self.history) - 1

    def get_history_timeline(self) -> list[dict]:
        """
        Returns the full chronological history timeline:
        active past/current states (`self.history`) followed by undone future states
        (`reversed(self.redo_stack)`).
        """
        return list(self.history) + list(reversed(self.redo_stack))

    def jump_to_history(self, index: int) -> bool:
        """
        Restores the image, sliders, preset, and vector shapes to the exact history
        point at `index` in `get_history_timeline()`, preserving both earlier and
        later states so the user can move freely back and forth across the timeline.
        """
        timeline = self.get_history_timeline()
        if not timeline or index < 0 or index >= len(timeline):
            return False

        self.history = timeline[: index + 1]
        self.redo_stack = list(reversed(timeline[index + 1 :]))
        self._restore_state(self.history[-1])
        return True

    def _state_matches_current(self, state: dict) -> bool:
        """Checks whether `state` already matches all current image/adjustment parameters."""
        if state.get("image") is not self.original_image:
            return False
        if (
            abs(self.brightness - state.get("brightness", 1.0)) > 1e-4
            or abs(self.contrast - state.get("contrast", 1.0)) > 1e-4
            or abs(self.saturation - state.get("saturation", 1.0)) > 1e-4
            or abs(self.ev - state.get("ev", 0.0)) > 1e-4
            or abs(self.shadows - state.get("shadows", 0.0)) > 1e-4
            or abs(self.highlights - state.get("highlights", 0.0)) > 1e-4
            or abs(self.wb_temp - state.get("wb_temp", 0.0)) > 1e-4
            or abs(self.wb_tint - state.get("wb_tint", 0.0)) > 1e-4
            or abs(self.denoise - state.get("denoise", 0.0)) > 1e-4
            or abs(self.sharpen - state.get("sharpen", 0.0)) > 1e-4
            or abs(self.clarity - state.get("clarity", 0.0)) > 1e-4
            or abs(self.dehaze - state.get("dehaze", 0.0)) > 1e-4
            or abs(self.vibrance - state.get("vibrance", 0.0)) > 1e-4
            or abs(self.straighten_angle - state.get("straighten_angle", 0.0)) > 1e-3
            or self.active_preset != state.get("active_preset", "none")
            or abs(self.preset_intensity - state.get("preset_intensity", 1.0)) > 1e-4
        ):
            return False
        if len(self.shapes) != len(state.get("shapes", [])):
            return False
        return True

    def commit_state_if_changed(self, description: str = "Adjustments") -> bool:
        """Pushes a new history state only if the current parameters differ from the active history entry."""
        if not self.original_image:
            return False
        if self.history and self._state_matches_current(self.history[-1]):
            return False
        self.push_state(description)
        return True

    def undo(self):
        if len(self.history) > 1:
            current_state = self.history.pop()
            self.redo_stack.append(current_state)

            prev_state = self.history[-1]
            self._restore_state(prev_state)
            return True
        return False

    def redo(self):
        if self.redo_stack:
            next_state = self.redo_stack.pop()
            self.history.append(next_state)

            self._restore_state(next_state)
            return True
        return False

    def _restore_state(self, state):
        self.original_image = state["image"]
        self._geo_ops = [dict(op) for op in state.get("geo_ops", [])]
        self.brightness = state["brightness"]
        self.contrast = state["contrast"]
        self.saturation = state["saturation"]
        self.ev = state.get("ev", 0.0)
        self.shadows = state.get("shadows", 0.0)
        self.highlights = state.get("highlights", 0.0)
        self.wb_temp = state.get("wb_temp", 0.0)
        self.wb_tint = state.get("wb_tint", 0.0)
        self.denoise = state.get("denoise", 0.0)
        self.sharpen = state.get("sharpen", 0.0)
        self.clarity = state.get("clarity", 0.0)
        self.dehaze = state.get("dehaze", 0.0)
        self.vibrance = state.get("vibrance", 0.0)
        self.straighten_angle = state.get("straighten_angle", 0.0)
        self.active_preset = state.get("active_preset", "none")
        self.preset_intensity = state.get("preset_intensity", 1.0)
        saved_base = state.get("preset_slider_baseline")
        self._preset_slider_baseline = (
            dict(saved_base) if isinstance(saved_base, dict) else dict(NEUTRAL_SLIDER_VALUES)
        )

        self.shapes = [s.copy() for s in state.get("shapes", [])]

        self.preview_image = self.original_image
        self._update_display_image()

    def add_shape(self, shape):
        self.shapes.append(shape)
        self.push_state(f"Add {shape.type.capitalize()}")

    def update_shape(self, shape):
        pass

    def _bake_pending_straighten(self) -> bool:
        """
        Commits any active non-destructive `self.straighten_angle` into `self.original_image`
        and `self._geo_ops` BEFORE a subsequent coordinate-dependent geometric op (crop,
        smart-crop, rotate, flip, AI erase).

        Why this matters: when `straighten_angle != 0`, `display_image` has already been
        rotated and auto-inscribed-cropped by `rotate_and_crop_float` (shrinking its height
        and width). Baking the straighten step first guarantees 1:1 coordinate fidelity
        between what the user frames on the canvas, the post-crop preview, saved versions,
        and 24MP full-resolution export — eliminating upward/leftward crop shifts and
        preventing double-rotation.
        """
        if not self.original_image or abs(self.straighten_angle) <= 1e-3:
            return False
        ang = float(self.straighten_angle)
        rgb_f, alpha_f = self._ensure_base_float_cached()
        baked_rgb = rotate_and_crop_float(rgb_f, angle_deg=ang)
        baked_alpha = rotate_and_crop_float(alpha_f, angle_deg=ang) if alpha_f is not None else None
        self.original_image = float_to_pil(baked_rgb, baked_alpha)
        self.preview_image = self.original_image
        self._geo_ops.append({"op": "straighten", "angle": ang})
        self.straighten_angle = 0.0
        self._invalidate_caches()
        return True

    def rotate(self, angle):
        """Rotate the geometric image using lossless 90° transpose or bicubic/Lanczos4 resampling."""
        if self.original_image:
            self._bake_pending_straighten()
            self.original_image = _rotate_pil_hq(self.original_image, angle)
            self._geo_ops.append({"op": "rotate", "angle": float(angle)})
            self.preview_image = self.original_image
            self._invalidate_caches()
            self._update_display_image()
            self.push_state(f"Rotate {angle}°")

    def flip(self, horizontal=True):
        """Flip the geometric image (commits the change to base & full-res op log)."""
        if self.original_image:
            self._bake_pending_straighten()
            direction = "Horizontal" if horizontal else "Vertical"
            method = Image.Transpose.FLIP_LEFT_RIGHT if horizontal else Image.Transpose.FLIP_TOP_BOTTOM
            self.original_image = self.original_image.transpose(method)
            self._geo_ops.append({"op": "flip", "horizontal": bool(horizontal)})
            self.preview_image = self.original_image
            self._invalidate_caches()
            self._update_display_image()
            self.push_state(f"Flip {direction}")

    def crop(self, rect, scale_factor, offset_x, offset_y):
        """
        Crop the image based on the selection rectangle from the UI, recording exact
        normalized coordinates so full-resolution export applies the identical crop at 24MP.
        Bakes any active straighten angle into `_geo_ops` first so the crop matches the
        displayed straightened image pixel-for-pixel without shifting or double-rotating.
        """
        if self.original_image:
            self._bake_pending_straighten()
            img_w, img_h = self.original_image.size
            sf = max(1e-6, float(scale_factor))
            x0_f = (float(rect.x()) - float(offset_x)) / sf
            y0_f = (float(rect.y()) - float(offset_y)) / sf
            x1_f = (float(rect.x()) + float(rect.width()) - float(offset_x)) / sf
            y1_f = (float(rect.y()) + float(rect.height()) - float(offset_y)) / sf

            x0n = max(0.0, min(1.0, x0_f / float(img_w)))
            y0n = max(0.0, min(1.0, y0_f / float(img_h)))
            x1n = max(x0n, min(1.0, x1_f / float(img_w)))
            y1n = max(y0n, min(1.0, y1_f / float(img_h)))

            x0 = max(0, min(img_w - 1, int(round(x0n * img_w))))
            y0 = max(0, min(img_h - 1, int(round(y0n * img_h))))
            x1 = max(x0, min(img_w, int(round(x1n * img_w))))
            y1 = max(y0, min(img_h, int(round(y1n * img_h))))

            w = x1 - x0
            h = y1 - y0
            if w > 0 and h > 0:
                box = (x0, y0, x1, y1)
                self._geo_ops.append(
                    {
                        "op": "crop",
                        "box_norm": (x0n, y0n, x1n, y1n),
                    }
                )
                self.original_image = self.original_image.crop(box)
                self.preview_image = self.original_image
                self._invalidate_caches()
                self._update_display_image()
                self.push_state("Crop")

    def set_adjustments(self, brightness, contrast, saturation):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self._update_display_image()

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
        """Updates parametric RAW/reveal parameters and refreshes display_image."""
        if ev is not None:
            self.ev = float(ev)
        if shadows is not None:
            self.shadows = float(shadows)
        if highlights is not None:
            self.highlights = float(highlights)
        if wb_temp is not None:
            self.wb_temp = float(wb_temp)
        if wb_tint is not None:
            self.wb_tint = float(wb_tint)
        if denoise is not None:
            self.denoise = float(denoise)
        if sharpen is not None:
            self.sharpen = float(sharpen)
        if clarity is not None:
            self.clarity = float(clarity)
        if dehaze is not None:
            self.dehaze = float(dehaze)
        if vibrance is not None:
            self.vibrance = float(vibrance)
        if straighten_angle is not None:
            self.straighten_angle = float(np.clip(float(straighten_angle), -15.0, 15.0))
        self._update_display_image()

    def auto_straighten(self, axis_mode: str = "auto", max_angle: float = 12.0) -> float:
        """
        Detects horizon / vertical architectural tilt via sub-pixel LSD + adaptive Hough
        consensus (with perspective keystoning compensation) and applies non-destructive
        Lanczos4 straightening. Stores rich detection metadata in `self.last_straighten_info`.
        """
        rgb_f = self.get_base_float_rgb()
        if rgb_f is None:
            self.last_straighten_info = {}
            return 0.0
        info = detect_straighten_angle_detailed(rgb_f, max_angle=max_angle, axis_mode=axis_mode)
        self.last_straighten_info = dict(info)
        angle = float(np.clip(float(info.get("angle", 0.0)), -15.0, 15.0))
        self.straighten_angle = angle
        self._update_display_image()
        axis_tag = {
            "horizontal": "horiz.",
            "vertical": "vert.",
            "both": "H+V",
        }.get(info.get("axis", "none"), "")
        suffix = f" · {axis_tag}" if axis_tag else ""
        self.push_state(f"Auto-Enderezar ({angle:+.1f}°{suffix})")
        return angle

    def straighten_by_reference_line(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        axis: str = "horizontal",
    ) -> tuple[float, str]:
        """
        Aligns the image non-destructively so that the user-drawn segment `p1 -> p2`
        (in current displayed image coordinates) becomes strictly horizontal or vertical.
        Accumulates cleanly with any existing `self.straighten_angle`.
        Returns `(new_total_angle, resolved_axis)`.
        """
        delta_deg, resolved_axis = compute_angle_from_reference_line(p1, p2, axis=axis)
        if abs(delta_deg) < 0.05:
            return float(self.straighten_angle), resolved_axis
        new_angle = round(float(np.clip(self.straighten_angle + delta_deg, -15.0, 15.0)), 2)
        self.straighten_angle = new_angle
        self._update_display_image()
        axis_name = "Horizontal" if resolved_axis == "horizontal" else "Vertical"
        self.push_state(f"Enderezar {axis_name} ({new_angle:+.1f}°)")
        return new_angle, resolved_axis

    def reset_straighten(self) -> float:
        """Resets fine straightening angle back to 0.0° non-destructively."""
        if abs(self.straighten_angle) < 1e-3:
            return 0.0
        self.straighten_angle = 0.0
        self._update_display_image()
        self.push_state("Enderezado Restablecido (0.0°)")
        return 0.0

    def set_preset(
        self,
        preset_id: str,
        intensity: float = 1.0,
        push_history: bool = True,
        sync_sliders: bool = True,
    ):
        """
        Applies a photographic preset non-destructively using cached base & preset layers.
        When `sync_sliders=True` (default), sets all right-panel sliders to the preset's
        exact parameter values while storing `_preset_slider_baseline` so the preset's
        built-in values are never double-applied and the user can freely tweak from there.
        """
        canonical = resolve_preset_id(preset_id)
        self.active_preset = canonical
        self.preset_intensity = float(np.clip(intensity, 0.0, 1.0))

        if sync_sliders:
            preset_vals = get_preset_slider_values(canonical, intensity=self.preset_intensity)
            self._preset_slider_baseline = dict(preset_vals)
            self.ev = preset_vals["ev"]
            self.shadows = preset_vals["shadows"]
            self.highlights = preset_vals["highlights"]
            self.wb_temp = preset_vals["wb_temp"]
            self.wb_tint = preset_vals["wb_tint"]
            self.denoise = preset_vals["denoise"]
            self.sharpen = preset_vals["sharpen"]
            self.clarity = preset_vals["clarity"]
            self.dehaze = preset_vals["dehaze"]
            self.vibrance = preset_vals["vibrance"]
            self.brightness = preset_vals["brightness"]
            self.contrast = preset_vals["contrast"]
            self.saturation = preset_vals["saturation"]

        self._update_display_image()
        if push_history and self.original_image:
            meta = get_preset_metadata(canonical)
            self.push_state(f"Preset: {meta['name']}")

    def _effective_slider_deltas(self) -> dict[str, float]:
        """
        Computes effective user adjustments relative to `_preset_slider_baseline` so loading a
        preset populates all right-panel sliders without double-applying the preset's built-in tone/color.
        """
        base = self._preset_slider_baseline or NEUTRAL_SLIDER_VALUES

        def _rel_mul(cur: float, b: float) -> float:
            if abs(cur - b) <= 1e-4:
                return 1.0
            if b > 1e-4:
                return float(np.clip(cur / b, 0.0, 3.0))
            return float(np.clip(1.0 + cur, 0.0, 3.0))

        return {
            "ev": float(self.ev - base.get("ev", 0.0)),
            "shadows": float(self.shadows - base.get("shadows", 0.0)),
            "highlights": float(self.highlights - base.get("highlights", 0.0)),
            "wb_temp": float(self.wb_temp - base.get("wb_temp", 0.0)),
            "wb_tint": float(self.wb_tint - base.get("wb_tint", 0.0)),
            "denoise": max(0.0, float(self.denoise - base.get("denoise", 0.0))),
            "sharpen": max(0.0, float(self.sharpen - base.get("sharpen", 0.0))),
            "clarity": float(self.clarity - base.get("clarity", 0.0)),
            "dehaze": float(self.dehaze - base.get("dehaze", 0.0)),
            "vibrance": float(self.vibrance - base.get("vibrance", 0.0)),
            "brightness": _rel_mul(self.brightness, base.get("brightness", 1.0)),
            "contrast": _rel_mul(self.contrast, base.get("contrast", 1.0)),
            "saturation": _rel_mul(self.saturation, base.get("saturation", 1.0)),
        }

    def commit_adjustments(self, description="Adjustments"):
        """Commits current slider/preset adjustments to history if modified."""
        return self.commit_state_if_changed(description)

    def reset_adjustments(self):
        self._reset_parameters()
        self._update_display_image()
        self.push_state("Reset Adjustments")

    def _has_reveal_params(self) -> bool:
        eff = self._effective_slider_deltas()
        return (
            abs(eff["ev"]) > 1e-4
            or abs(eff["shadows"]) > 1e-4
            or abs(eff["highlights"]) > 1e-4
            or abs(eff["wb_temp"]) > 1e-4
            or abs(eff["wb_tint"]) > 1e-4
            or eff["denoise"] > 1e-3
            or eff["sharpen"] > 1e-3
            or abs(eff["clarity"]) > 1e-4
            or abs(eff["dehaze"]) > 1e-4
            or abs(eff["vibrance"]) > 1e-4
        )

    def _has_reveal_or_preset(self) -> bool:
        return (
            self._has_reveal_params()
            or abs(self.straighten_angle) > 1e-3
            or (self.active_preset != "none" and self.preset_intensity > 1e-4)
        )

    def _ensure_base_float_cached(self):
        """Ensures `self._cached_base_rgb` and `self._cached_base_alpha` match `self.original_image`."""
        if not self.original_image:
            return None, None
        img_id = id(self.original_image)
        if self._cached_base_img_id != img_id or self._cached_base_rgb is None:
            rgb_f, alpha_f = pil_to_float(self.original_image)
            # Only keep alpha channel if it actually has non-opaque pixels
            if alpha_f is not None and float(np.min(alpha_f)) >= 0.999:
                alpha_f = None
            self._cached_base_img_id = img_id
            self._cached_base_rgb = rgb_f
            self._cached_base_alpha = alpha_f
            self._cached_dev_key = None
            self._cached_dev_rgb = None
            self._preset_graded_cache.clear()
        return self._cached_base_rgb, self._cached_base_alpha

    def get_base_float_rgb(self) -> np.ndarray | None:
        """Returns the current geometric base image as cached float32 RGB in [0, 1]."""
        rgb_f, _ = self._ensure_base_float_cached()
        return rgb_f

    def get_displayed_base_float_rgb(self) -> np.ndarray | None:
        """Returns the current base image in the exact straightened frame displayed on the canvas."""
        rgb_f = self.get_base_float_rgb()
        if rgb_f is None:
            return None
        if abs(self.straighten_angle) > 1e-3:
            return rotate_and_crop_float(rgb_f, angle_deg=self.straighten_angle)
        return rgb_f

    def _get_developed_rgb(self) -> np.ndarray:
        """
        Returns the developed float32 RGB array (after straighten + effective EV/Shadows/Highlights/WB/Denoise/Clarity/Dehaze/Vibrance/Sharpen),
        reusing the cached array whenever effective reveal deltas haven't changed.
        """
        base_rgb, _ = self._ensure_base_float_cached()
        eff = self._effective_slider_deltas()
        dev_key = (
            self._cached_base_img_id,
            self.iso,
            round(self.straighten_angle, 2),
            round(eff["ev"], 4),
            round(eff["shadows"], 4),
            round(eff["highlights"], 4),
            round(eff["wb_temp"], 4),
            round(eff["wb_tint"], 4),
            round(eff["denoise"], 4),
            round(eff["sharpen"], 4),
            round(eff["clarity"], 4),
            round(eff["dehaze"], 4),
            round(eff["vibrance"], 4),
        )
        if self._cached_dev_key != dev_key or self._cached_dev_rgb is None:
            work = (
                rotate_and_crop_float(base_rgb, angle_deg=self.straighten_angle)
                if abs(self.straighten_angle) > 1e-3
                else base_rgb
            )
            if self._has_reveal_params():
                self._cached_dev_rgb = develop_base_image(
                    work,
                    ev=eff["ev"],
                    shadows=eff["shadows"],
                    highlights=eff["highlights"],
                    wb_temp=eff["wb_temp"],
                    wb_tint=eff["wb_tint"],
                    denoise=eff["denoise"],
                    sharpen=eff["sharpen"],
                    clarity=eff["clarity"],
                    dehaze=eff["dehaze"],
                    vibrance=eff["vibrance"],
                    iso=self.iso,
                )
            else:
                self._cached_dev_rgb = work
            self._cached_dev_key = dev_key
            self._preset_graded_cache.clear()
        return self._cached_dev_rgb

    def _get_preset_graded_rgb(self, dev_rgb: np.ndarray, preset_id: str) -> np.ndarray:
        """
        Returns the 100%-intensity preset-graded float32 RGB array, cached per
        (dev_key, preset_id) so switching presets or dragging the intensity slider
        is instantaneous.
        """
        if preset_id == "none":
            return dev_rgb
        cache_key = (self._cached_dev_key, preset_id)
        graded = self._preset_graded_cache.get(cache_key)
        if graded is None:
            graded = apply_preset(dev_rgb, preset_id, intensity=1.0, iso=self.iso)
            self._preset_graded_cache[cache_key] = graded
        return graded

    def _update_display_image(self):
        """Applies non-destructive RAW reveal, cached preset grading, and classic adjustments."""
        if not self.original_image:
            return

        if self._has_reveal_or_preset():
            _, alpha = self._ensure_base_float_cached()
            dev_rgb = self._get_developed_rgb()
            if alpha is not None and abs(self.straighten_angle) > 1e-3:
                alpha = rotate_and_crop_float(alpha, angle_deg=self.straighten_angle)
            if self.active_preset != "none" and self.preset_intensity > 1e-4:
                graded_rgb = self._get_preset_graded_rgb(dev_rgb, self.active_preset)
                if self.preset_intensity >= 0.999:
                    out_rgb = graded_rgb
                else:
                    out_rgb = cv2.addWeighted(
                        dev_rgb,
                        1.0 - self.preset_intensity,
                        graded_rgb,
                        self.preset_intensity,
                        0.0,
                    )
            else:
                out_rgb = dev_rgb
            eff = self._effective_slider_deltas()
            if (
                abs(eff["brightness"] - 1.0) > 1e-4
                or abs(eff["contrast"] - 1.0) > 1e-4
                or abs(eff["saturation"] - 1.0) > 1e-4
            ):
                out_rgb = _apply_classic_adjustments_float(
                    out_rgb, eff["brightness"], eff["contrast"], eff["saturation"]
                )
            img = float_to_pil(out_rgb, alpha)
        else:
            img = self.original_image
            eff = self._effective_slider_deltas()
            if (
                abs(eff["brightness"] - 1.0) > 1e-4
                or abs(eff["contrast"] - 1.0) > 1e-4
                or abs(eff["saturation"] - 1.0) > 1e-4
            ):
                img = img.copy()
                if abs(eff["brightness"] - 1.0) > 1e-4:
                    img = ImageEnhance.Brightness(img).enhance(eff["brightness"])
                if abs(eff["contrast"] - 1.0) > 1e-4:
                    img = ImageEnhance.Contrast(img).enhance(eff["contrast"])
                if abs(eff["saturation"] - 1.0) > 1e-4:
                    img = ImageEnhance.Color(img).enhance(eff["saturation"])

        self.display_image = img

    def analyze_current_image(self) -> dict | None:
        """Runs the Smart Reveal Assistant analysis on the base image (cached per base image)."""
        rgb_f = self.get_base_float_rgb()
        if rgb_f is None:
            return None
        img_id = id(self.original_image)
        if self._cached_analysis_img_id != img_id or self._cached_analysis is None:
            self._cached_analysis = analyze_image(
                rgb_f,
                iso=self.iso,
                source_resolution=self.source_resolution if not self._geo_ops else None,
            )
            self._cached_analysis_img_id = img_id
        return self._cached_analysis

    def auto_develop(self, apply_recommended_preset: bool = True) -> dict | None:
        """
        Automatically calculates and applies optimal exposure, shadow recovery,
        highlight compression, ISO-adaptive denoise, dual-scale sharpen, and recommended preset.
        """
        rgb_f = self.get_base_float_rgb()
        if rgb_f is None:
            return None

        params = compute_auto_develop_params(
            rgb_f,
            iso=self.iso,
            with_preset=apply_recommended_preset,
        )
        self._preset_slider_baseline = dict(NEUTRAL_SLIDER_VALUES)
        self.ev = params["ev"]
        self.shadows = params["shadows"]
        self.highlights = params["highlights"]
        self.wb_temp = params["wb_temp"]
        self.wb_tint = params["wb_tint"]
        self.denoise = params["denoise"]
        self.sharpen = params["sharpen"]
        if apply_recommended_preset:
            self.active_preset = params["recommended_preset"]
            self.preset_intensity = 0.85

        self._update_display_image()
        self.push_state("Auto-Revelado IA")
        return params

    def smart_crop_aspect(self, aspect_ratio: str = "1:1", push_history: bool = True) -> bool:
        """Crops the image to an optimal saliency-guided aspect ratio (preserving full-res export crop)."""
        if self.original_image is None:
            return False
        self._bake_pending_straighten()
        rgb_f = self.get_base_float_rgb()
        if rgb_f is None or self.original_image is None:
            return False
        img_w, img_h = self.original_image.size
        x, y, crop_w, crop_h = compute_smart_aspect_crop(rgb_f, aspect_ratio=aspect_ratio)
        if crop_w < 16 or crop_h < 16:
            return False
        self._geo_ops.append(
            {
                "op": "crop",
                "box_norm": (
                    x / float(img_w),
                    y / float(img_h),
                    (x + crop_w) / float(img_w),
                    (y + crop_h) / float(img_h),
                ),
            }
        )
        self.original_image = self.original_image.crop((x, y, x + crop_w, y + crop_h))
        self.preview_image = self.original_image
        self._invalidate_caches()
        self._update_display_image()
        if push_history:
            self.push_state(f"Smart Crop {aspect_ratio}")
        return True

    def crop_normalized(self, box_norm: tuple[float, float, float, float], push_history: bool = True) -> bool:
        """Crops the image using normalized coordinates (x1, y1, x2, y2) in [0.0, 1.0], preserving 24MP export."""
        if not self.original_image or not box_norm or len(box_norm) != 4:
            return False
        x1, y1, x2, y2 = [float(np.clip(float(v), 0.0, 1.0)) for v in box_norm]
        if x2 - x1 < 0.10 or y2 - y1 < 0.10:
            return False
        self._bake_pending_straighten()
        img_w, img_h = self.original_image.size
        px1 = int(round(x1 * img_w))
        py1 = int(round(y1 * img_h))
        px2 = int(round(x2 * img_w))
        py2 = int(round(y2 * img_h))
        if px2 - px1 < 16 or py2 - py1 < 16:
            return False
        self._geo_ops.append({"op": "crop", "box_norm": (x1, y1, x2, y2)})
        self.original_image = self.original_image.crop((px1, py1, px2, py2))
        self.preview_image = self.original_image
        self._invalidate_caches()
        self._update_display_image()
        if push_history:
            self.push_state("Recorte IA")
        return True

    def smart_crop_square_1x1(self) -> bool:
        """Crops the image to an optimal 1:1 square using saliency analysis (preserving full-res export crop)."""
        return self.smart_crop_aspect("1:1", push_history=True)

    def clean_ai_watermark(self) -> bool:
        """Removes pixel-level AI watermarks/swirl and strips metadata."""
        if not self.original_image:
            return False
        rgb_f, alpha = self._ensure_base_float_cached()
        cleaned_f = strip_ai_watermarks_and_swirl(rgb_f)
        self.original_image = float_to_pil(cleaned_f, alpha)
        self._geo_ops.append({"op": "clean_ai"})
        self.preview_image = self.original_image
        self._invalidate_caches()
        self._update_display_image()
        self.push_state("Limpiar Marca IA")
        return True

    def compute_ai_inpaint_preview(
        self,
        strokes: list[dict],
        auto_download: bool = True,
        progress_callback=None,
    ) -> tuple[Image.Image | None, str]:
        """
        Thread-safe computation of local context-aware AI object removal (LaMa ONNX)
        on a snapshot of the current base image. Does not mutate model state directly;
        call `commit_ai_inpaint_result()` on the GUI thread to apply & record history.
        """
        if not self.original_image or not strokes:
            return None, "noop"
        rgb_f, alpha = self._ensure_base_float_cached()
        rgb_copy = rgb_f.copy()
        alpha_copy = alpha.copy() if alpha is not None else None
        if abs(self.straighten_angle) > 1e-3:
            ang = float(self.straighten_angle)
            rgb_copy = rotate_and_crop_float(rgb_copy, angle_deg=ang)
            if alpha_copy is not None:
                alpha_copy = rotate_and_crop_float(alpha_copy, angle_deg=ang)
        h, w = rgb_copy.shape[:2]
        mask_u8 = rasterize_normalized_strokes(w, h, strokes)
        if not np.any(mask_u8 > 0):
            return None, "noop"
        inpainted_f, engine_used = inpaint_rgb_float(
            rgb_copy,
            mask_u8,
            auto_download=auto_download,
            progress_callback=progress_callback,
        )
        return float_to_pil(inpainted_f, alpha_copy), engine_used

    def commit_ai_inpaint_result(
        self,
        inpainted_pil: Image.Image,
        strokes: list[dict],
        engine_used: str = "lama_onnx",
    ) -> bool:
        """Applies a computed AI inpaint image to the model, records `_geo_ops`, and pushes history."""
        if inpainted_pil is None or not strokes:
            return False
        if abs(self.straighten_angle) > 1e-3:
            self._geo_ops.append({"op": "straighten", "angle": float(self.straighten_angle)})
            self.straighten_angle = 0.0
        self.original_image = inpainted_pil.convert("RGBA")
        self._geo_ops.append({"op": "ai_inpaint", "strokes": [dict(s) for s in strokes]})
        self.preview_image = self.original_image
        self._invalidate_caches()
        self._update_display_image()
        tag = "LaMa IA" if engine_used == "lama_onnx" else "Contextual"
        self.push_state(f"Borrar IA ({tag})")
        return True

    def ai_inpaint_strokes(
        self,
        strokes: list[dict],
        auto_download: bool = True,
        progress_callback=None,
    ) -> tuple[bool, str]:
        """Synchronous convenience wrapper computing & committing local AI object removal."""
        inpainted_pil, engine_used = self.compute_ai_inpaint_preview(
            strokes,
            auto_download=auto_download,
            progress_callback=progress_callback,
        )
        if inpainted_pil is None:
            return False, engine_used
        ok = self.commit_ai_inpaint_result(inpainted_pil, strokes, engine_used=engine_used)
        return ok, engine_used

    def get_qt_image(self):
        """Converts PIL image to QImage for display."""
        if self.display_image:
            return ImageQt.ImageQt(self.display_image)
        return None

    def set_new_image(self, new_image, description="Update Image"):
        """Replaces the current image with a new one (e.g. after background removal)."""
        if new_image:
            self.original_image = new_image.convert("RGBA")
            self._geo_ops.append({"op": "replace_image"})
            self.preview_image = self.original_image
            self._invalidate_caches()
            self._update_display_image()
            self.push_state(description)

    def has_edits(self) -> bool:
        """Returns True if any develop parameter, preset, geometry op, or vector shape differs from default."""
        if not self.original_image:
            return False
        if (
            self._has_reveal_or_preset()
            or abs(self.brightness - 1.0) > 1e-4
            or abs(self.contrast - 1.0) > 1e-4
            or abs(self.saturation - 1.0) > 1e-4
            or bool(self._geo_ops)
            or bool(self.shapes)
        ):
            return True
        return False

    def export_edit_recipe(self, include_geometry: bool = True) -> dict:
        """
        Exports a lightweight (~1 KB) non-destructive recipe capturing all develop sliders,
        preset selection/intensity, and optionally geometric operations & vector shapes.
        Used by the Folder Browser to remember edits across hundreds of photos with minimal RAM
        and to copy/paste develop settings between images.
        """
        recipe = {
            "ev": float(self.ev),
            "shadows": float(self.shadows),
            "highlights": float(self.highlights),
            "wb_temp": float(self.wb_temp),
            "wb_tint": float(self.wb_tint),
            "denoise": float(self.denoise),
            "sharpen": float(self.sharpen),
            "clarity": float(self.clarity),
            "dehaze": float(self.dehaze),
            "vibrance": float(self.vibrance),
            "straighten_angle": float(self.straighten_angle),
            "brightness": float(self.brightness),
            "contrast": float(self.contrast),
            "saturation": float(self.saturation),
            "active_preset": str(self.active_preset or "none"),
            "preset_intensity": float(self.preset_intensity),
            "preset_slider_baseline": dict(self._preset_slider_baseline),
        }
        if include_geometry:
            recipe["geo_ops"] = [
                dict(op) for op in self._geo_ops if op.get("op") != "replace_image"
            ]
            recipe["shapes"] = [s.copy() for s in self.shapes]
        return recipe

    def apply_edit_recipe(
        self,
        recipe: dict,
        include_geometry: bool = True,
        push_history: bool = True,
        description: str = "Aplicar Receta",
        reset_base: bool = False,
    ) -> bool:
        """
        Applies a lightweight edit recipe onto the currently loaded image, replaying
        recorded geometric operations when `include_geometry=True` and updating caches cleanly.
        When `reset_base=True`, restores the untouched loaded working proxy and resets all
        parameters & geometry first so switching between versions with different crops/rotations
        is exact and lossless without re-decoding the RAW file.
        """
        if not self.original_image or not isinstance(recipe, dict):
            return False

        if reset_base:
            if self._source_proxy_image is not None:
                self.original_image = self._source_proxy_image.copy()
            self._geo_ops = []
            self._reset_parameters()
            self.shapes = []
            self.preview_image = self.original_image
            self._invalidate_caches()

        if include_geometry:
            geo_ops = recipe.get("geo_ops") or []
            for op in geo_ops:
                kind = op.get("op")
                if kind == "rotate":
                    ang = float(op.get("angle", 0.0))
                    self.original_image = _rotate_pil_hq(self.original_image, ang)
                    self._geo_ops.append({"op": "rotate", "angle": ang})
                elif kind == "flip":
                    horiz = bool(op.get("horizontal", True))
                    method = Image.Transpose.FLIP_LEFT_RIGHT if horiz else Image.Transpose.FLIP_TOP_BOTTOM
                    self.original_image = self.original_image.transpose(method)
                    self._geo_ops.append({"op": "flip", "horizontal": horiz})
                elif kind == "straighten":
                    ang = float(op.get("angle", 0.0))
                    if abs(ang) > 1e-3:
                        self._invalidate_caches()
                        rgb_f, alpha = self._ensure_base_float_cached()
                        baked_rgb = rotate_and_crop_float(rgb_f, angle_deg=ang)
                        baked_alpha = rotate_and_crop_float(alpha, angle_deg=ang) if alpha is not None else None
                        self.original_image = float_to_pil(baked_rgb, baked_alpha)
                        self._geo_ops.append({"op": "straighten", "angle": ang})
                elif kind == "crop" and op.get("box_norm"):
                    x0n, y0n, x1n, y1n = op["box_norm"]
                    img_w, img_h = self.original_image.size
                    px1 = max(0, min(img_w - 1, int(round(float(x0n) * img_w))))
                    py1 = max(0, min(img_h - 1, int(round(float(y0n) * img_h))))
                    px2 = max(px1 + 1, min(img_w, int(round(float(x1n) * img_w))))
                    py2 = max(py1 + 1, min(img_h, int(round(float(y1n) * img_h))))
                    if px2 - px1 >= 16 and py2 - py1 >= 16:
                        self.original_image = self.original_image.crop((px1, py1, px2, py2))
                        self._geo_ops.append({"op": "crop", "box_norm": (float(x0n), float(y0n), float(x1n), float(y1n))})
                elif kind == "clean_ai":
                    self._invalidate_caches()
                    rgb_f, alpha = self._ensure_base_float_cached()
                    cleaned_f = strip_ai_watermarks_and_swirl(rgb_f)
                    self.original_image = float_to_pil(cleaned_f, alpha)
                    self._geo_ops.append({"op": "clean_ai"})
                elif kind == "ai_inpaint" and op.get("strokes"):
                    self._invalidate_caches()
                    rgb_f, alpha = self._ensure_base_float_cached()
                    ph, pw = rgb_f.shape[:2]
                    mask_p = rasterize_normalized_strokes(pw, ph, op["strokes"])
                    if np.any(mask_p > 0):
                        inpainted_f, _ = inpaint_rgb_float(rgb_f, mask_p, auto_download=True)
                        self.original_image = float_to_pil(inpainted_f, alpha)
                        self._geo_ops.append({"op": "ai_inpaint", "strokes": [dict(s) for s in op["strokes"]]})
            if geo_ops:
                self.preview_image = self.original_image
                self._invalidate_caches()

            if "shapes" in recipe and isinstance(recipe["shapes"], list):
                self.shapes = [s.copy() for s in recipe["shapes"]]

        self.ev = float(np.clip(float(recipe.get("ev", self.ev)), -1.5, 1.5))
        self.shadows = float(np.clip(float(recipe.get("shadows", self.shadows)), -1.0, 1.0))
        self.highlights = float(np.clip(float(recipe.get("highlights", self.highlights)), -1.0, 1.0))
        self.wb_temp = float(np.clip(float(recipe.get("wb_temp", self.wb_temp)), -1.0, 1.0))
        self.wb_tint = float(np.clip(float(recipe.get("wb_tint", self.wb_tint)), -1.0, 1.0))
        self.denoise = float(np.clip(float(recipe.get("denoise", self.denoise)), 0.0, 1.0))
        self.sharpen = float(np.clip(float(recipe.get("sharpen", self.sharpen)), 0.0, 1.0))
        self.clarity = float(np.clip(float(recipe.get("clarity", self.clarity)), 0.0, 1.0))
        self.dehaze = float(np.clip(float(recipe.get("dehaze", self.dehaze)), 0.0, 1.0))
        self.vibrance = float(np.clip(float(recipe.get("vibrance", self.vibrance)), -0.5, 1.0))
        self.straighten_angle = float(
            np.clip(float(recipe.get("straighten_angle", self.straighten_angle)), -15.0, 15.0)
        )
        self.brightness = float(np.clip(float(recipe.get("brightness", self.brightness)), 0.2, 2.0))
        self.contrast = float(np.clip(float(recipe.get("contrast", self.contrast)), 0.2, 2.0))
        self.saturation = float(np.clip(float(recipe.get("saturation", self.saturation)), 0.0, 2.0))
        self.active_preset = resolve_preset_id(str(recipe.get("active_preset", self.active_preset) or "none"))
        self.preset_intensity = float(np.clip(float(recipe.get("preset_intensity", self.preset_intensity)), 0.0, 1.0))
        saved_base = recipe.get("preset_slider_baseline")
        if isinstance(saved_base, dict):
            self._preset_slider_baseline = {
                k: float(saved_base.get(k, NEUTRAL_SLIDER_VALUES[k])) for k in NEUTRAL_SLIDER_VALUES
            }
        elif reset_base:
            self._preset_slider_baseline = dict(NEUTRAL_SLIDER_VALUES)

        self._update_display_image()
        if push_history:
            self.push_state(description)
        return True
