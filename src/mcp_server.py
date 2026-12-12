"""
Basic Image Editor — Model Context Protocol (MCP) Server Module.
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

Pure-Python (zero external dependency) MCP JSON-RPC 2.0 server supporting:
- Headless stdio transport (`./reveal.sh mcp`)
- Streamable HTTP (`POST /mcp`) + legacy SSE (`GET /sse` + `POST /messages`)
- Live GUI bridge (via injected controller) or standalone headless ImageModel session
- Full access to all 14+ RAW/reveal/classic parameters, 144+ presets & subvariants,
  geometry (auto-straighten, reference-line angle, normalized/aspect crop, rotate, flip),
  history (undo/redo/reset), non-destructive `.bie_versions.json` versions,
  custom presets, visual JPEG previews (`image` blocks), and 15-format 24MP+ export.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import queue
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Protocol
from urllib.parse import parse_qs, urlparse

import numpy as np

from src.model.image_model import ImageModel
from src.processing.export_formats import EXPORT_FORMATS, get_export_format
from src.processing.folder_catalog import scan_photo_folder
from src.processing.photo_versions import PhotoVersionStore
from src.processing.preset_engine import (
    get_master_presets,
    get_preset_categories,
    get_preset_metadata,
    get_presets_by_category,
    register_custom_preset,
    resolve_preset_id,
    save_custom_presets,
)

logger = logging.getLogger(__name__)

MCP_PROTOCOL_VERSION = "2025-03-26"
MCP_SERVER_NAME = "basic-image-editor-mcp"
MCP_SERVER_VERSION = "3.1.0"
DEFAULT_MCP_HOST = "127.0.0.1"
DEFAULT_MCP_PORT = 8765


class PhotoSessionController(Protocol):
    """Abstract interface used by MCPServerCore to control either headless ImageModel or live GUI."""

    mode: str

    def get_photo_state(self) -> dict[str, Any]: ...
    def get_photo_preview(self, max_side: int = 768, quality: int = 85) -> dict[str, Any]: ...
    def open_photo(self, filepath: str) -> dict[str, Any]: ...
    def apply_preset(
        self, preset_id: str, intensity: float = 1.0, sync_sliders: bool = True
    ) -> dict[str, Any]: ...
    def set_parameters(self, params: dict[str, Any], push_history: bool = True) -> dict[str, Any]: ...
    def auto_develop(self, apply_recommended_preset: bool = True) -> dict[str, Any]: ...
    def apply_geometry(self, geometry: dict[str, Any]) -> dict[str, Any]: ...
    def history_action(self, action: str) -> dict[str, Any]: ...
    def manage_versions(
        self,
        action: str,
        name: str | None = None,
        version_id: str | None = None,
        index: int | None = None,
    ) -> dict[str, Any]: ...
    def save_custom_preset(self, name: str, category: str = "★ Mis Presets") -> dict[str, Any]: ...
    def export_photo(
        self,
        output_path: str,
        format_key: str | None = None,
        quality: int = 96,
        lossless: bool = False,
        full_resolution: bool = True,
        auto_save_version: bool = True,
    ) -> dict[str, Any]: ...
    def list_folder_photos(self, folder_path: str | None = None, limit: int = 200) -> dict[str, Any]: ...


def _clamp(val: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, float(val))))


def _aspect_ratio_tuple(aspect: str | None) -> tuple[float, float] | None:
    if not aspect:
        return None
    mapping = {
        "1:1": (1.0, 1.0),
        "4:5": (4.0, 5.0),
        "5:4": (5.0, 4.0),
        "4:3": (4.0, 3.0),
        "3:4": (3.0, 4.0),
        "3:2": (3.0, 2.0),
        "2:3": (2.0, 3.0),
        "16:9": (16.0, 9.0),
        "9:16": (9.0, 16.0),
    }
    return mapping.get(str(aspect).strip())


def _compute_aspect_crop_box(width: int, height: int, aspect_w: float, aspect_h: float) -> tuple[float, float, float, float]:
    """Computes centered normalized [x1, y1, x2, y2] box matching target aspect ratio."""
    if width <= 0 or height <= 0:
        return (0.0, 0.0, 1.0, 1.0)
    target_ar = aspect_w / aspect_h
    current_ar = width / height
    if current_ar > target_ar:
        new_w_norm = target_ar / current_ar
        margin = (1.0 - new_w_norm) * 0.5
        return (round(margin, 4), 0.0, round(1.0 - margin, 4), 1.0)
    new_h_norm = current_ar / target_ar
    margin = (1.0 - new_h_norm) * 0.5
    return (0.0, round(margin, 4), 1.0, round(1.0 - margin, 4))


def extract_model_state(
    model: ImageModel,
    version_store: PhotoVersionStore | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serializes all editable parameters, geometry, analysis, and versions of an ImageModel."""
    if not model or model.original_image is None:
        state: dict[str, Any] = {"has_image": False}
        if extra:
            state.update(extra)
        return state

    w, h = model.display_image.size if model.display_image else model.original_image.size
    orig_w, orig_h = model.original_image.size
    analysis = model.analyze_current_image() or {}
    versions: list[dict[str, Any]] = []
    if version_store is not None and getattr(model, "filepath", None):
        versions = [
            {
                "id": v.get("id"),
                "name": v.get("name"),
                "summary": v.get("summary"),
                "created_at": v.get("created_at"),
                "exported_to": v.get("exported_to"),
                "export_format": v.get("export_format"),
            }
            for v in version_store.list_versions(model.filepath)
        ]

    preset_meta = get_preset_metadata(getattr(model, "active_preset", "none") or "none")
    state = {
        "has_image": True,
        "filepath": getattr(model, "filepath", None),
        "filename": os.path.basename(model.filepath) if getattr(model, "filepath", None) else None,
        "is_raw": bool(getattr(model, "is_raw", False)),
        "display_size": [int(w), int(h)],
        "working_size": [int(orig_w), int(orig_h)],
        "iso": analysis.get("iso"),
        "scene_type": analysis.get("scene_type"),
        "recommended_preset": analysis.get("recommended_preset"),
        "analysis": {
            "exposure_ev_hint": round(float(analysis.get("exposure_ev_hint", 0.0) or 0.0), 3),
            "highlight_clip_pct": round(float(analysis.get("highlight_clip_pct", 0.0) or 0.0), 2),
            "shadow_clip_pct": round(float(analysis.get("shadow_clip_pct", 0.0) or 0.0), 2),
            "dynamic_range": round(float(analysis.get("dynamic_range", 0.0) or 0.0), 3),
            "color_cast": analysis.get("color_cast"),
            "horizon_angle": round(float(analysis.get("horizon_angle", 0.0) or 0.0), 2),
            "notes": list(analysis.get("notes") or []),
        },
        "active_preset": str(getattr(model, "active_preset", "none") or "none"),
        "active_preset_name": preset_meta.get("name", "Original"),
        "preset_intensity": round(float(getattr(model, "preset_intensity", 1.0)), 3),
        "parameters": {
            "ev": round(float(model.ev), 3),
            "shadows": round(float(model.shadows), 3),
            "highlights": round(float(model.highlights), 3),
            "wb_temp": round(float(model.wb_temp), 3),
            "wb_tint": round(float(model.wb_tint), 3),
            "denoise": round(float(model.denoise), 3),
            "sharpen": round(float(model.sharpen), 3),
            "clarity": round(float(model.clarity), 3),
            "dehaze": round(float(model.dehaze), 3),
            "vibrance": round(float(model.vibrance), 3),
            "straighten_angle": round(float(model.straighten_angle), 3),
            "brightness": round(float(model.brightness), 3),
            "contrast": round(float(model.contrast), 3),
            "saturation": round(float(model.saturation), 3),
        },
        "geometry": {
            "rotation": float(getattr(model, "rotation", 0.0)),
            "h_flipped": bool(getattr(model, "h_flipped", False)),
            "v_flipped": bool(getattr(model, "v_flipped", False)),
            "straighten_angle": round(float(model.straighten_angle), 3),
            "geo_ops_count": len(getattr(model, "_geo_ops", []) or []),
        },
        "history": {
            "can_undo": int(getattr(model, "history_index", -1)) > 0,
            "can_redo": int(getattr(model, "history_index", -1)) < len(getattr(model, "history", []) or []) - 1,
            "index": int(getattr(model, "history_index", -1)),
            "total": len(getattr(model, "history", []) or []),
        },
        "versions_count": len(versions),
        "versions": versions,
    }
    if extra:
        state.update(extra)
    return state


def apply_model_parameters(model: ImageModel, params: dict[str, Any], push_history: bool = True) -> dict[str, Any]:
    """Applies any subset of reveal + classic parameters onto an ImageModel with safe clamping."""
    if model.original_image is None:
        raise ValueError("No hay ninguna foto abierta actualmente.")

    applied: dict[str, float] = {}
    reveal_kwargs: dict[str, float] = {}

    if "ev" in params and params["ev"] is not None:
        v = _clamp(params["ev"], -2.0, 2.0)
        reveal_kwargs["ev"] = v
        applied["ev"] = round(v, 3)
    if "shadows" in params and params["shadows"] is not None:
        v = _clamp(params["shadows"], -1.0, 1.0)
        reveal_kwargs["shadows"] = v
        applied["shadows"] = round(v, 3)
    if "highlights" in params and params["highlights"] is not None:
        v = _clamp(params["highlights"], -1.0, 1.0)
        reveal_kwargs["highlights"] = v
        applied["highlights"] = round(v, 3)
    if "wb_temp" in params and params["wb_temp"] is not None:
        v = _clamp(params["wb_temp"], -1.0, 1.0)
        reveal_kwargs["wb_temp"] = v
        applied["wb_temp"] = round(v, 3)
    if "wb_tint" in params and params["wb_tint"] is not None:
        v = _clamp(params["wb_tint"], -1.0, 1.0)
        reveal_kwargs["wb_tint"] = v
        applied["wb_tint"] = round(v, 3)
    if "denoise" in params and params["denoise"] is not None:
        v = _clamp(params["denoise"], 0.0, 1.0)
        reveal_kwargs["denoise"] = v
        applied["denoise"] = round(v, 3)
    if "sharpen" in params and params["sharpen"] is not None:
        v = _clamp(params["sharpen"], 0.0, 1.0)
        reveal_kwargs["sharpen"] = v
        applied["sharpen"] = round(v, 3)
    if "clarity" in params and params["clarity"] is not None:
        v = _clamp(params["clarity"], 0.0, 1.0)
        reveal_kwargs["clarity"] = v
        applied["clarity"] = round(v, 3)
    if "dehaze" in params and params["dehaze"] is not None:
        v = _clamp(params["dehaze"], 0.0, 1.0)
        reveal_kwargs["dehaze"] = v
        applied["dehaze"] = round(v, 3)
    if "vibrance" in params and params["vibrance"] is not None:
        v = _clamp(params["vibrance"], -0.5, 1.0)
        reveal_kwargs["vibrance"] = v
        applied["vibrance"] = round(v, 3)
    if "straighten_angle" in params and params["straighten_angle"] is not None:
        v = _clamp(params["straighten_angle"], -15.0, 15.0)
        reveal_kwargs["straighten_angle"] = v
        applied["straighten_angle"] = round(v, 3)

    if reveal_kwargs:
        model.set_reveal_params(**reveal_kwargs)

    classic_changed = False
    b = float(model.brightness)
    c = float(model.contrast)
    s = float(model.saturation)
    if "brightness" in params and params["brightness"] is not None:
        b = _clamp(params["brightness"], 0.2, 2.0)
        applied["brightness"] = round(b, 3)
        classic_changed = True
    if "contrast" in params and params["contrast"] is not None:
        c = _clamp(params["contrast"], 0.2, 2.0)
        applied["contrast"] = round(c, 3)
        classic_changed = True
    if "saturation" in params and params["saturation"] is not None:
        s = _clamp(params["saturation"], 0.0, 2.0)
        applied["saturation"] = round(s, 3)
        classic_changed = True
    if classic_changed:
        model.set_adjustments(b, c, s)

    if push_history and applied:
        summary = ", ".join(f"{k}={v}" for k, v in list(applied.items())[:4])
        model.push_state(f"MCP Parámetros ({summary})")

    return applied


def apply_model_geometry(model: ImageModel, geometry: dict[str, Any]) -> list[str]:
    """Applies geometry actions (straighten, crop, rotate, flip) onto an ImageModel."""
    if model.original_image is None:
        raise ValueError("No hay ninguna foto abierta actualmente.")

    ops_done: list[str] = []

    if geometry.get("reset_straighten"):
        model.reset_straighten()
        ops_done.append("reset_straighten")

    if geometry.get("auto_straighten"):
        axis_mode = str(geometry.get("axis_mode") or "auto")
        if axis_mode not in ("auto", "horizontal", "vertical"):
            axis_mode = "auto"
        ang = model.auto_straighten(axis_mode=axis_mode)
        ops_done.append(f"auto_straighten({ang:+.2f}°)")

    if geometry.get("straighten_angle") is not None:
        ang = _clamp(geometry["straighten_angle"], -15.0, 15.0)
        model.set_reveal_params(straighten_angle=ang)
        model.push_state(f"MCP Enderezar ({ang:+.1f}°)")
        ops_done.append(f"straighten_angle({ang:+.2f}°)")

    rotate_90 = geometry.get("rotate_90")
    if rotate_90 is not None and int(rotate_90) != 0:
        ang = int(rotate_90)
        model.rotate(ang)
        ops_done.append(f"rotate({ang}°)")

    flip_val = geometry.get("flip")
    if flip_val in ("horizontal", "vertical"):
        model.flip(horizontal=(flip_val == "horizontal"))
        ops_done.append(f"flip({flip_val})")

    crop_box = geometry.get("crop_normalized")
    crop_aspect = geometry.get("crop_aspect")
    if isinstance(crop_box, (list, tuple)) and len(crop_box) == 4:
        box = tuple(float(v) for v in crop_box)
        if model.crop_normalized((box[0], box[1], box[2], box[3]), push_history=True):
            ops_done.append(f"crop_normalized({list(box)})")
    elif crop_aspect:
        ar = _aspect_ratio_tuple(str(crop_aspect))
        if ar is not None and model.display_image is not None:
            w, h = model.display_image.size
            box = _compute_aspect_crop_box(w, h, ar[0], ar[1])
            if model.crop_normalized(box, push_history=True):
                ops_done.append(f"crop_aspect({crop_aspect})")

    return ops_done


def encode_preview_jpeg(model: ImageModel, max_side: int = 768, quality: int = 85) -> tuple[str, int, int]:
    """Encodes current `model.display_image` to base64 JPEG and returns `(b64, w, h)`."""
    if model.display_image is None:
        raise ValueError("No hay imagen cargada para previsualizar.")
    img = model.display_image.convert("RGB")
    max_side = max(128, min(2048, int(max_side)))
    quality = max(40, min(98, int(quality)))
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        from PIL import Image as PILImage

        img = img.resize(new_size, PILImage.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return b64, img.width, img.height


class HeadlessPhotoController:
    """Thread-safe standalone ImageModel controller for headless MCP stdio/HTTP operation."""

    mode = "headless"

    def __init__(self, initial_photo: str | None = None):
        self._lock = threading.RLock()
        self.model = ImageModel()
        self.version_store = PhotoVersionStore()
        self._active_folder: str | None = None
        if initial_photo:
            self.open_photo(initial_photo)

    def get_photo_state(self) -> dict[str, Any]:
        with self._lock:
            return extract_model_state(
                self.model,
                self.version_store,
                extra={"mode": self.mode, "active_folder": self._active_folder},
            )

    def get_photo_preview(self, max_side: int = 768, quality: int = 85) -> dict[str, Any]:
        with self._lock:
            b64, w, h = encode_preview_jpeg(self.model, max_side=max_side, quality=quality)
            return {
                "data": b64,
                "mimeType": "image/jpeg",
                "width": w,
                "height": h,
                "filepath": getattr(self.model, "filepath", None),
                "active_preset": getattr(self.model, "active_preset", "none"),
            }

    def open_photo(self, filepath: str) -> dict[str, Any]:
        abs_path = os.path.abspath(str(filepath))
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f"Archivo no encontrado: {abs_path}")
        with self._lock:
            ok = self.model.load_image(abs_path)
            if not ok:
                raise RuntimeError(f"No se pudo cargar la imagen: {abs_path}")
            self._active_folder = os.path.dirname(abs_path)
            return extract_model_state(
                self.model,
                self.version_store,
                extra={"mode": self.mode, "active_folder": self._active_folder},
            )

    def apply_preset(
        self, preset_id: str, intensity: float = 1.0, sync_sliders: bool = True
    ) -> dict[str, Any]:
        with self._lock:
            if self.model.original_image is None:
                raise ValueError("No hay ninguna foto abierta actualmente.")
            canonical = resolve_preset_id(preset_id)
            self.model.set_preset(
                canonical,
                intensity=_clamp(intensity, 0.0, 1.0),
                push_history=True,
                sync_sliders=bool(sync_sliders),
            )
            return extract_model_state(self.model, self.version_store, extra={"mode": self.mode})

    def set_parameters(self, params: dict[str, Any], push_history: bool = True) -> dict[str, Any]:
        with self._lock:
            applied = apply_model_parameters(self.model, params, push_history=push_history)
            return {
                "applied": applied,
                "state": extract_model_state(self.model, self.version_store, extra={"mode": self.mode}),
            }

    def auto_develop(self, apply_recommended_preset: bool = True) -> dict[str, Any]:
        with self._lock:
            if self.model.original_image is None:
                raise ValueError("No hay ninguna foto abierta actualmente.")
            result = self.model.auto_develop(apply_recommended_preset=bool(apply_recommended_preset))
            return {
                "auto_develop": result or {},
                "state": extract_model_state(self.model, self.version_store, extra={"mode": self.mode}),
            }

    def apply_geometry(self, geometry: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            ops_done = apply_model_geometry(self.model, geometry)
            return {
                "operations": ops_done,
                "state": extract_model_state(self.model, self.version_store, extra={"mode": self.mode}),
            }

    def history_action(self, action: str) -> dict[str, Any]:
        with self._lock:
            if self.model.original_image is None:
                raise ValueError("No hay ninguna foto abierta actualmente.")
            act = str(action).strip().lower()
            if act == "undo":
                changed = bool(self.model.undo())
            elif act == "redo":
                changed = bool(self.model.redo())
            elif act == "reset":
                self.model.reset_adjustments()
                changed = True
            else:
                raise ValueError(f"Acción de historial no válida: {action}")
            return {
                "action": act,
                "changed": changed,
                "state": extract_model_state(self.model, self.version_store, extra={"mode": self.mode}),
            }

    def manage_versions(
        self,
        action: str,
        name: str | None = None,
        version_id: str | None = None,
        index: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self.model.original_image is None or not getattr(self.model, "filepath", None):
                raise ValueError("Debe haber una foto con ruta en disco para gestionar versiones.")
            act = str(action).strip().lower()
            filepath = self.model.filepath
            if act == "list":
                return {"versions": self.version_store.list_versions(filepath)}
            if act == "save":
                recipe = self.model.export_edit_recipe(include_geometry=True)
                entry = self.version_store.save_version(filepath, name or "", recipe)
                return {"saved": entry, "versions": self.version_store.list_versions(filepath)}
            if act == "restore":
                versions = self.version_store.list_versions(filepath)
                target = None
                if version_id:
                    target = next((v for v in versions if v.get("id") == version_id), None)
                elif index is not None and 0 <= int(index) < len(versions):
                    target = versions[int(index)]
                if target is None:
                    raise ValueError("Versión no encontrada para restaurar.")
                ok = self.model.apply_edit_recipe(
                    target.get("recipe") or {},
                    include_geometry=True,
                    push_history=True,
                    description=f"MCP Versión: {target.get('name', 'Sin nombre')}",
                    reset_base=True,
                )
                return {
                    "restored": target,
                    "applied": bool(ok),
                    "state": extract_model_state(self.model, self.version_store, extra={"mode": self.mode}),
                }
            raise ValueError(f"Acción de versión no válida: {action}")

    def save_custom_preset(self, name: str, category: str = "★ Mis Presets") -> dict[str, Any]:
        with self._lock:
            if self.model.original_image is None:
                raise ValueError("No hay ninguna foto abierta actualmente.")
            clean_name = (name or "").strip()
            if not clean_name:
                raise ValueError("El nombre del preset personalizado es obligatorio.")
            recipe = self.model.export_edit_recipe(include_geometry=False)
            recipe["base_preset"] = getattr(self.model, "active_preset", "none") or "none"
            preset_id = register_custom_preset(clean_name, recipe, category=category)
            save_custom_presets()
            return {"preset_id": preset_id, "name": clean_name, "category": category}

    def export_photo(
        self,
        output_path: str,
        format_key: str | None = None,
        quality: int = 96,
        lossless: bool = False,
        full_resolution: bool = True,
        auto_save_version: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            if self.model.original_image is None:
                raise ValueError("No hay ninguna foto abierta para exportar.")
            abs_out = os.path.abspath(str(output_path))
            os.makedirs(os.path.dirname(abs_out), exist_ok=True)
            fmt = get_export_format(format_key) if format_key else None
            ok = self.model.save_image(
                abs_out,
                full_resolution=bool(full_resolution),
                jpeg_quality=int(quality),
                format_key=fmt["key"] if fmt else None,
                lossless=bool(lossless),
            )
            if not ok:
                raise RuntimeError(f"Error al exportar la imagen en {abs_out}")
            version_entry = None
            if auto_save_version and getattr(self.model, "filepath", None):
                recipe = self.model.export_edit_recipe(include_geometry=True)
                fmt_label = fmt["key"] if fmt else os.path.splitext(abs_out)[1].lstrip(".").lower()
                version_entry = self.version_store.save_version(
                    self.model.filepath,
                    f"Export {fmt_label.upper()}",
                    recipe,
                    exported_to=abs_out,
                    export_format=fmt_label,
                )
            size_bytes = os.path.getsize(abs_out) if os.path.exists(abs_out) else 0
            return {
                "exported": True,
                "output_path": abs_out,
                "size_bytes": int(size_bytes),
                "full_resolution": bool(full_resolution),
                "version_saved": version_entry,
            }

    def list_folder_photos(self, folder_path: str | None = None, limit: int = 200) -> dict[str, Any]:
        target = folder_path or self._active_folder
        if not target or not os.path.isdir(target):
            raise ValueError("Especifica una carpeta válida o abre una foto primero.")
        files = scan_photo_folder(target, recursive=False)
        lim = max(1, min(2000, int(limit)))
        return {
            "folder": os.path.abspath(target),
            "total": len(files),
            "photos": files[:lim],
        }


def _build_tool_definitions() -> list[dict[str, Any]]:
    """Returns MCP `tools/list` schema definitions exposing full editor control."""
    return [
        {
            "name": "get_photo_state",
            "description": (
                "Devuelve el estado completo de la foto activa: ruta, dimensiones, ISO EXIF, "
                "análisis de escena, preset activo e intensidad, los 14 parámetros de revelado/color "
                "(ev, shadows, highlights, wb_temp, wb_tint, denoise, sharpen, clarity, dehaze, "
                "vibrance, straighten_angle, brightness, contrast, saturation), geometría, historial y versiones."
            ),
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "get_photo_preview",
            "description": (
                "Devuelve una imagen JPEG codificada en base64 de la foto activa tal como se ve "
                "actualmente (con presets, ajustes y recortes aplicados) para inspección visual."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "max_side": {"type": "integer", "minimum": 128, "maximum": 2048, "default": 768},
                    "quality": {"type": "integer", "minimum": 40, "maximum": 98, "default": 85},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "open_photo",
            "description": "Abre una fotografía RAW (.ARW, .CR2, .CR3, .NEF, .DNG, .RAF, etc.) o estándar en el editor.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string", "description": "Ruta absoluta o relativa de la fotografía."}
                },
                "required": ["filepath"],
                "additionalProperties": False,
            },
        },
        {
            "name": "list_presets",
            "description": (
                "Lista los 144+ presets y subvariantes disponibles (filtrables por categoría, búsqueda textual o solo familias)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "description": "Nombre exacto de categoría opcional."},
                    "query": {"type": "string", "description": "Filtro por nombre, ID o etiqueta."},
                    "families_only": {"type": "boolean", "default": False},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "apply_preset",
            "description": "Aplica un preset o subvariante del catálogo sobre la foto activa y sincroniza los sliders.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset_id": {"type": "string", "description": "ID del preset o subvariante (p. ej. 'kodachrome_64', 'editorial_viva_hd__intensa')."},
                    "intensity": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 1.0},
                    "sync_sliders": {"type": "boolean", "default": True},
                },
                "required": ["preset_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "set_parameters",
            "description": (
                "Ajusta cualquier combinación de parámetros de revelado RAW y clásicos en un solo paso. "
                "Permite controlar exactamente cada barra del panel derecho."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ev": {"type": "number", "minimum": -2.0, "maximum": 2.0},
                    "shadows": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                    "highlights": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                    "wb_temp": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                    "wb_tint": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                    "denoise": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "sharpen": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "clarity": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "dehaze": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "vibrance": {"type": "number", "minimum": -0.5, "maximum": 1.0},
                    "straighten_angle": {"type": "number", "minimum": -15.0, "maximum": 15.0},
                    "brightness": {"type": "number", "minimum": 0.2, "maximum": 2.0},
                    "contrast": {"type": "number", "minimum": 0.2, "maximum": 2.0},
                    "saturation": {"type": "number", "minimum": 0.0, "maximum": 2.0},
                    "push_history": {"type": "boolean", "default": True},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "auto_develop",
            "description": "Ejecuta Auto-Revelado inteligente adaptativo al ISO y escena.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "apply_recommended_preset": {"type": "boolean", "default": True}
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "apply_geometry",
            "description": (
                "Aplica transformaciones geométricas no destructivas: auto-enderezar, ángulo fino, "
                "recorte normalizado [x1,y1,x2,y2] o por proporción (1:1, 4:5, 3:2, 16:9, etc.), giro 90°/180° y volteo."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "auto_straighten": {"type": "boolean", "default": False},
                    "axis_mode": {"type": "string", "enum": ["auto", "horizontal", "vertical"], "default": "auto"},
                    "straighten_angle": {"type": "number", "minimum": -15.0, "maximum": 15.0},
                    "reset_straighten": {"type": "boolean", "default": False},
                    "crop_normalized": {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "crop_aspect": {
                        "type": "string",
                        "enum": ["1:1", "4:5", "5:4", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16"],
                    },
                    "rotate_90": {"type": "integer", "enum": [0, 90, -90, 180, 270]},
                    "flip": {"type": "string", "enum": ["horizontal", "vertical"]},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "history_action",
            "description": "Ejecuta undo, redo o reset (restablecer ajustes y preset) sobre la foto activa.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["undo", "redo", "reset"]}
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
        {
            "name": "manage_versions",
            "description": "Lista, guarda o restaura versiones no destructivas (.bie_versions.json) de la foto activa.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "save", "restore"]},
                    "name": {"type": "string", "description": "Nombre de la nueva versión (con action='save')."},
                    "version_id": {"type": "string", "description": "ID de versión a restaurar."},
                    "index": {"type": "integer", "minimum": 0, "description": "Índice 0-based de versión a restaurar."},
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
        {
            "name": "save_custom_preset",
            "description": "Guarda los parámetros y preset actuales como un preset personalizado reutilizable.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "category": {"type": "string", "default": "★ Mis Presets"},
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
        {
            "name": "export_photo",
            "description": (
                "Renderiza la foto activa a resolución nativa completa (24MP+ float32) y la exporta en "
                "cualquiera de los 15 formatos soportados (jpg, png, png16, webp, webp_lossless, avif, "
                "tiff, tiff16, jp2, pdf, bmp, tga, qoi, gif, ico)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "output_path": {"type": "string"},
                    "format_key": {"type": "string"},
                    "quality": {"type": "integer", "minimum": 1, "maximum": 100, "default": 96},
                    "lossless": {"type": "boolean", "default": False},
                    "full_resolution": {"type": "boolean", "default": True},
                    "auto_save_version": {"type": "boolean", "default": True},
                },
                "required": ["output_path"],
                "additionalProperties": False,
            },
        },
        {
            "name": "list_export_formats",
            "description": "Lista los 15 formatos de exportación soportados y sus capacidades (16-bit, lossless, extensiones).",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "list_folder_photos",
            "description": "Lista las fotografías RAW y estándar disponibles en una carpeta o en la carpeta activa.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "folder_path": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 2000, "default": 200},
                },
                "additionalProperties": False,
            },
        },
    ]


class MCPServerCore:
    """Protocol dispatcher for MCP JSON-RPC 2.0 requests (transport-agnostic)."""

    def __init__(self, controller: PhotoSessionController):
        self.controller = controller
        self._tools = _build_tool_definitions()

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(msg, dict):
            return self._error_response(None, -32600, "Invalid Request")

        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}

        # Notifications have no `id` and expect no JSON-RPC response body.
        if req_id is None and isinstance(method, str) and method.startswith("notifications/"):
            return None

        if not isinstance(method, str):
            return self._error_response(req_id, -32600, "Missing method")

        try:
            if method == "initialize":
                client_proto = params.get("protocolVersion") or MCP_PROTOCOL_VERSION
                result = {
                    "protocolVersion": str(client_proto),
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                        "prompts": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": MCP_SERVER_NAME,
                        "version": MCP_SERVER_VERSION,
                    },
                }
                return self._ok_response(req_id, result)

            if method == "ping":
                return self._ok_response(req_id, {})

            if method == "tools/list":
                return self._ok_response(req_id, {"tools": self._tools})

            if method == "tools/call":
                tool_name = str(params.get("name") or "")
                arguments = params.get("arguments") or {}
                if not isinstance(arguments, dict):
                    return self._error_response(req_id, -32602, "arguments must be an object")
                tool_result = self._call_tool(tool_name, arguments)
                return self._ok_response(req_id, tool_result)

            if method == "resources/list":
                resources = [
                    {
                        "uri": "bie://photo/state",
                        "name": "Estado de la Foto Activa",
                        "description": "Todos los parámetros, análisis de escena, geometría y versiones de la foto actual.",
                        "mimeType": "application/json",
                    },
                    {
                        "uri": "bie://presets/catalog",
                        "name": "Catálogo de Presets",
                        "description": "Catálogo completo de familias y subvariantes de presets.",
                        "mimeType": "application/json",
                    },
                    {
                        "uri": "bie://formats/catalog",
                        "name": "Formatos de Exportación",
                        "description": "Lista de los 15 formatos de exportación nativos.",
                        "mimeType": "application/json",
                    },
                ]
                return self._ok_response(req_id, {"resources": resources})

            if method == "resources/read":
                uri = str(params.get("uri") or "")
                content = self._read_resource(uri)
                return self._ok_response(req_id, {"contents": [content]})

            if method == "prompts/list":
                prompts = [
                    {
                        "name": "develop_photo",
                        "description": "Flujo guiado para analizar, revelar, enderezar, recortar y exportar la foto activa.",
                        "arguments": [
                            {
                                "name": "style_goal",
                                "description": "Objetivo estilístico deseado (p. ej. editorial luminoso, B&N alto contraste, nocturno).",
                                "required": False,
                            }
                        ],
                    }
                ]
                return self._ok_response(req_id, {"prompts": prompts})

            if method == "prompts/get":
                pname = str(params.get("name") or "")
                if pname != "develop_photo":
                    return self._error_response(req_id, -32602, f"Unknown prompt: {pname}")
                args = params.get("arguments") or {}
                goal = str(args.get("style_goal") or "revelado equilibrado y natural")
                return self._ok_response(
                    req_id,
                    {
                        "description": "Flujo profesional de revelado asistido vía MCP",
                        "messages": [
                            {
                                "role": "user",
                                "content": {
                                    "type": "text",
                                    "text": (
                                        f"Inspecciona la foto activa con `get_photo_state` y `get_photo_preview`. "
                                        f"Objetivo: {goal}. Elige un preset con `list_presets`/`apply_preset`, "
                                        "ajusta exposición/sombras/luces/color con `set_parameters`, "
                                        "endereza o recorta con `apply_geometry` si es necesario y guarda una versión con `manage_versions`."
                                    ),
                                },
                            }
                        ],
                    },
                )

            return self._error_response(req_id, -32601, f"Method not found: {method}")
        except Exception as exc:
            logger.exception("MCP error handling %s", method)
            return self._error_response(req_id, -32000, str(exc))

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "get_photo_state":
                payload = self.controller.get_photo_state()
                return self._json_tool_result(payload)

            if name == "get_photo_preview":
                preview = self.controller.get_photo_preview(
                    max_side=int(args.get("max_side", 768)),
                    quality=int(args.get("quality", 85)),
                )
                return {
                    "content": [
                        {
                            "type": "image",
                            "data": preview["data"],
                            "mimeType": preview["mimeType"],
                        },
                        {
                            "type": "text",
                            "text": json.dumps(
                                {
                                    "width": preview["width"],
                                    "height": preview["height"],
                                    "filepath": preview.get("filepath"),
                                    "active_preset": preview.get("active_preset"),
                                },
                                ensure_ascii=False,
                            ),
                        },
                    ],
                    "isError": False,
                }

            if name == "open_photo":
                return self._json_tool_result(self.controller.open_photo(str(args["filepath"])))

            if name == "list_presets":
                category = args.get("category")
                query = (args.get("query") or "").strip().lower()
                families_only = bool(args.get("families_only", False))
                if families_only:
                    items = get_master_presets(include_base=True, include_custom=True)
                elif category:
                    items = get_presets_by_category(str(category))
                else:
                    items = []
                    for cat in get_preset_categories(include_base=True):
                        items.extend(get_presets_by_category(cat))
                if query:
                    items = [
                        it
                        for it in items
                        if query in str(it.get("id", "")).lower()
                        or query in str(it.get("name", "")).lower()
                        or any(query in str(t).lower() for t in (it.get("tags") or []))
                    ]
                compact = [
                    {
                        "id": it.get("id"),
                        "name": it.get("name"),
                        "category": it.get("category"),
                        "is_variant": bool(it.get("is_variant", False)),
                    }
                    for it in items
                ]
                return self._json_tool_result(
                    {
                        "categories": get_preset_categories(include_base=True),
                        "count": len(compact),
                        "presets": compact,
                    }
                )

            if name == "apply_preset":
                payload = self.controller.apply_preset(
                    str(args["preset_id"]),
                    intensity=float(args.get("intensity", 1.0)),
                    sync_sliders=bool(args.get("sync_sliders", True)),
                )
                return self._json_tool_result(payload)

            if name == "set_parameters":
                push_history = bool(args.get("push_history", True))
                param_dict = {k: v for k, v in args.items() if k != "push_history"}
                payload = self.controller.set_parameters(param_dict, push_history=push_history)
                return self._json_tool_result(payload)

            if name == "auto_develop":
                payload = self.controller.auto_develop(
                    apply_recommended_preset=bool(args.get("apply_recommended_preset", True))
                )
                return self._json_tool_result(payload)

            if name == "apply_geometry":
                payload = self.controller.apply_geometry(args)
                return self._json_tool_result(payload)

            if name == "history_action":
                payload = self.controller.history_action(str(args["action"]))
                return self._json_tool_result(payload)

            if name == "manage_versions":
                payload = self.controller.manage_versions(
                    action=str(args["action"]),
                    name=args.get("name"),
                    version_id=args.get("version_id"),
                    index=args.get("index"),
                )
                return self._json_tool_result(payload)

            if name == "save_custom_preset":
                payload = self.controller.save_custom_preset(
                    name=str(args["name"]),
                    category=str(args.get("category") or "★ Mis Presets"),
                )
                return self._json_tool_result(payload)

            if name == "export_photo":
                payload = self.controller.export_photo(
                    output_path=str(args["output_path"]),
                    format_key=args.get("format_key"),
                    quality=int(args.get("quality", 96)),
                    lossless=bool(args.get("lossless", False)),
                    full_resolution=bool(args.get("full_resolution", True)),
                    auto_save_version=bool(args.get("auto_save_version", True)),
                )
                return self._json_tool_result(payload)

            if name == "list_export_formats":
                return self._json_tool_result({"count": len(EXPORT_FORMATS), "formats": EXPORT_FORMATS})

            if name == "list_folder_photos":
                payload = self.controller.list_folder_photos(
                    folder_path=args.get("folder_path"),
                    limit=int(args.get("limit", 200)),
                )
                return self._json_tool_result(payload)

            return {
                "content": [{"type": "text", "text": f"Herramienta desconocida: {name}"}],
                "isError": True,
            }
        except Exception as exc:
            return {
                "content": [{"type": "text", "text": f"Error en {name}: {exc}"}],
                "isError": True,
            }

    def _read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "bie://photo/state":
            text = json.dumps(self.controller.get_photo_state(), ensure_ascii=False, indent=2)
        elif uri == "bie://presets/catalog":
            items = get_master_presets(include_base=True, include_custom=True)
            text = json.dumps(items, ensure_ascii=False, indent=2)
        elif uri == "bie://formats/catalog":
            text = json.dumps(EXPORT_FORMATS, ensure_ascii=False, indent=2)
        else:
            raise ValueError(f"Recurso MCP no encontrado: {uri}")
        return {"uri": uri, "mimeType": "application/json", "text": text}

    @staticmethod
    def _json_tool_result(payload: Any) -> dict[str, Any]:
        return {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
            "isError": False,
        }

    @staticmethod
    def _ok_response(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error_response(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


class LocalMCPHttpServer:
    """
    Local Streamable-HTTP (`POST /mcp`) + legacy SSE (`GET /sse` + `POST /messages`) MCP server.
    Bound strictly to `127.0.0.1` so only local AI clients can connect.
    """

    def __init__(
        self,
        controller: PhotoSessionController,
        host: str = DEFAULT_MCP_HOST,
        port: int = DEFAULT_MCP_PORT,
    ):
        self.core = MCPServerCore(controller)
        self.host = host
        self.requested_port = int(port)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._sse_sessions: dict[str, queue.Queue[str]] = {}
        self._sse_lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._httpd is not None and self._thread is not None and self._thread.is_alive()

    @property
    def port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.requested_port

    @property
    def endpoint_url(self) -> str:
        return f"http://{self.host}:{self.port}/mcp"

    @property
    def sse_url(self) -> str:
        return f"http://{self.host}:{self.port}/sse"

    def start(self) -> None:
        if self.is_running:
            return

        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                logger.debug("MCP HTTP: " + format, *args)

            def _send_json(self, code: int, payload: Any) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)

            def do_OPTIONS(self) -> None:
                self.send_response(HTTPStatus.NO_CONTENT)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept, Mcp-Session-Id")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                if parsed.path == "/health":
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "status": "ok",
                            "server": MCP_SERVER_NAME,
                            "version": MCP_SERVER_VERSION,
                            "mode": parent.core.controller.mode,
                            "endpoint": parent.endpoint_url,
                        },
                    )
                    return

                if parsed.path == "/sse":
                    session_id = uuid.uuid4().hex[:12]
                    q_out: queue.Queue[str] = queue.Queue()
                    with parent._sse_lock:
                        parent._sse_sessions[session_id] = q_out

                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()

                    endpoint_evt = f"event: endpoint\ndata: /messages?session_id={session_id}\n\n"
                    self.wfile.write(endpoint_evt.encode("utf-8"))
                    self.wfile.flush()

                    try:
                        while parent.is_running:
                            try:
                                msg = q_out.get(timeout=15.0)
                            except queue.Empty:
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                                continue
                            if msg == "__CLOSE__":
                                break
                            frame = f"event: message\ndata: {msg}\n\n"
                            self.wfile.write(frame.encode("utf-8"))
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    finally:
                        with parent._sse_lock:
                            parent._sse_sessions.pop(session_id, None)
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

            def do_POST(self) -> None:
                parsed = urlparse(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        MCPServerCore._error_response(None, -32700, "Parse error"),
                    )
                    return

                if parsed.path == "/mcp":
                    resp = parent.core.handle_message(req)
                    if resp is None:
                        self.send_response(HTTPStatus.ACCEPTED)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    self._send_json(HTTPStatus.OK, resp)
                    return

                if parsed.path == "/messages":
                    qs = parse_qs(parsed.query)
                    session_id = (qs.get("session_id") or [""])[0]
                    resp = parent.core.handle_message(req)
                    if resp is not None:
                        with parent._sse_lock:
                            q_out = parent._sse_sessions.get(session_id)
                        if q_out is not None:
                            q_out.put(json.dumps(resp, ensure_ascii=False))
                    self.send_response(HTTPStatus.ACCEPTED)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._httpd = _ReusableThreadingHTTPServer((self.host, self.requested_port), _Handler)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="bie-mcp-http",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        with self._sse_lock:
            for q_out in self._sse_sessions.values():
                try:
                    q_out.put("__CLOSE__")
                except Exception:
                    pass
            self._sse_sessions.clear()
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def serve_stdio(
    controller: PhotoSessionController,
    stdin=None,
    stdout=None,
) -> int:
    """Runs blocking newline-delimited JSON-RPC 2.0 MCP loop over stdio."""
    core = MCPServerCore(controller)
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout

    for line in in_stream:
        raw = line.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except Exception:
            err = MCPServerCore._error_response(None, -32700, "Parse error")
            out_stream.write(json.dumps(err, ensure_ascii=False) + "\n")
            out_stream.flush()
            continue

        resp = core.handle_message(msg)
        if resp is not None:
            out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out_stream.flush()
    return 0


def proxy_stdio_to_http(endpoint_url: str, stdin=None, stdout=None) -> int:
    """Bridges stdio MCP requests to a running GUI LocalMCPHttpServer endpoint."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout

    for line in in_stream:
        raw = line.strip()
        if not raw:
            continue
        req = urllib.request.Request(
            endpoint_url,
            data=raw.encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = resp.read().decode("utf-8").strip()
                if body:
                    out_stream.write(body + "\n")
                    out_stream.flush()
        except urllib.error.URLError as exc:
            err = MCPServerCore._error_response(
                None,
                -32001,
                f"No se pudo conectar con el servidor MCP de la GUI en {endpoint_url}: {exc}",
            )
            out_stream.write(json.dumps(err, ensure_ascii=False) + "\n")
            out_stream.flush()
    return 0
