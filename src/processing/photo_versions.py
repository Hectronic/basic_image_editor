"""
Basic Image Editor - Non-Destructive Photo Versions Sidecar Store (`.bie_versions.json`)
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from typing import Any

from src.processing.preset_engine import get_preset_metadata

logger = logging.getLogger(__name__)

SIDECAR_FILENAME = ".bie_versions.json"
SIDECAR_SCHEMA_VERSION = "1.0"

_RECIPE_FLOAT_KEYS = (
    "ev",
    "shadows",
    "highlights",
    "wb_temp",
    "wb_tint",
    "denoise",
    "sharpen",
    "clarity",
    "dehaze",
    "vibrance",
    "straighten_angle",
    "brightness",
    "contrast",
    "saturation",
    "preset_intensity",
)


def sanitize_recipe_for_json(recipe: dict[str, Any]) -> dict[str, Any]:
    """Converts an ImageModel edit recipe into a pure JSON-serializable dict (~1 KB)."""
    clean: dict[str, Any] = {}
    for k in _RECIPE_FLOAT_KEYS:
        if k in recipe and recipe[k] is not None:
            clean[k] = round(float(recipe[k]), 5)
    clean["active_preset"] = str(recipe.get("active_preset") or "none")
    raw_base = recipe.get("preset_slider_baseline")
    if isinstance(raw_base, dict):
        clean["preset_slider_baseline"] = {
            k: round(float(v), 5)
            for k, v in raw_base.items()
            if k in _RECIPE_FLOAT_KEYS and v is not None
        }

    clean_geo: list[dict[str, Any]] = []
    for op in recipe.get("geo_ops") or []:
        if not isinstance(op, dict):
            continue
        kind = op.get("op")
        if kind == "rotate":
            clean_geo.append({"op": "rotate", "angle": float(op.get("angle", 0.0))})
        elif kind == "straighten":
            ang = round(float(op.get("angle", 0.0)), 4)
            if abs(ang) > 1e-3:
                clean_geo.append({"op": "straighten", "angle": ang})
        elif kind == "flip":
            clean_geo.append({"op": "flip", "horizontal": bool(op.get("horizontal", True))})
        elif kind == "crop" and op.get("box_norm") and len(op["box_norm"]) == 4:
            clean_geo.append(
                {
                    "op": "crop",
                    "box_norm": [round(float(v), 6) for v in op["box_norm"]],
                }
            )
        elif kind == "clean_ai":
            clean_geo.append({"op": "clean_ai"})
        elif kind == "ai_inpaint" and op.get("strokes"):
            clean_strokes: list[dict[str, Any]] = []
            for st in op["strokes"]:
                if not isinstance(st, dict):
                    continue
                st_kind = str(st.get("kind") or "brush").lower()
                if st_kind == "rect" and st.get("box_norm") and len(st["box_norm"]) == 4:
                    clean_strokes.append(
                        {"kind": "rect", "box_norm": [round(float(v), 6) for v in st["box_norm"]]}
                    )
                elif st.get("points"):
                    pts = [[round(float(p[0]), 5), round(float(p[1]), 5)] for p in st["points"] if len(p) >= 2]
                    if pts:
                        clean_strokes.append(
                            {
                                "kind": "brush",
                                "points": pts,
                                "radius_norm": round(float(st.get("radius_norm", 0.02)), 5),
                            }
                        )
            if clean_strokes:
                clean_geo.append({"op": "ai_inpaint", "strokes": clean_strokes})
    clean["geo_ops"] = clean_geo
    return clean


def summarize_version_recipe(recipe: dict[str, Any]) -> str:
    """Returns a compact human-readable summary (e.g. 'Electric Chroma HD 85% · Recorte · EV +0.40')."""
    parts: list[str] = []
    preset_id = str(recipe.get("active_preset") or "none")
    if preset_id != "none":
        meta = get_preset_metadata(preset_id)
        pct = int(round(float(recipe.get("preset_intensity", 1.0)) * 100))
        parts.append(f"{meta['name']} {pct}%")

    geo_ops = recipe.get("geo_ops") or []
    crops = sum(1 for op in geo_ops if isinstance(op, dict) and op.get("op") == "crop")
    rots = sum(1 for op in geo_ops if isinstance(op, dict) and op.get("op") == "rotate")
    flips = sum(1 for op in geo_ops if isinstance(op, dict) and op.get("op") == "flip")
    inpaints = sum(1 for op in geo_ops if isinstance(op, dict) and op.get("op") == "ai_inpaint")
    if crops:
        parts.append("Recorte" if crops == 1 else f"{crops} recortes")
    if rots:
        parts.append("Rotación")
    if flips:
        parts.append("Volteo")
    if inpaints:
        parts.append("Borrar IA" if inpaints == 1 else f"{inpaints}× Borrar IA")

    ev = float(recipe.get("ev", 0.0))
    if abs(ev) > 1e-3:
        parts.append(f"EV {ev:+.2f}")
    ang = float(recipe.get("straighten_angle", 0.0))
    baked_ang = sum(
        float(op.get("angle", 0.0))
        for op in geo_ops
        if isinstance(op, dict) and op.get("op") == "straighten"
    )
    total_ang = ang + baked_ang
    if abs(total_ang) > 1e-2:
        parts.append(f"{total_ang:+.1f}°")

    return " · ".join(parts) if parts else "Original / Base"


class PhotoVersionStore:
    """
    Stores lightweight non-destructive photo versions (presets, sliders, crops, rotations)
    in a hidden `.bie_versions.json` sidecar file inside the photo's folder so users can save
    and switch between multiple variants of any photo without exporting heavy JPGs.
    """

    def __init__(self, sidecar_filename: str = SIDECAR_FILENAME):
        self.sidecar_filename = sidecar_filename

    def sidecar_path_for_photo(self, photo_path: str) -> str:
        abs_photo = os.path.abspath(photo_path)
        return os.path.join(os.path.dirname(abs_photo), self.sidecar_filename)

    def _read_folder_data(self, sidecar_path: str) -> dict[str, Any]:
        if not os.path.exists(sidecar_path):
            return {"schema_version": SIDECAR_SCHEMA_VERSION, "photos": {}}
        try:
            with open(sidecar_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict) and isinstance(data.get("photos"), dict):
                return data
        except Exception as exc:
            logger.warning(f"Failed to read photo versions sidecar '{sidecar_path}': {exc}")
        return {"schema_version": SIDECAR_SCHEMA_VERSION, "photos": {}}

    def _write_folder_data(self, sidecar_path: str, data: dict[str, Any]) -> None:
        photos = data.get("photos") or {}
        if not photos:
            if os.path.exists(sidecar_path):
                try:
                    os.remove(sidecar_path)
                except OSError:
                    pass
            return
        os.makedirs(os.path.dirname(sidecar_path), exist_ok=True)
        tmp_path = f"{sidecar_path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_path, sidecar_path)

    def list_versions(self, photo_path: str) -> list[dict[str, Any]]:
        if not photo_path:
            return []
        sidecar = self.sidecar_path_for_photo(photo_path)
        data = self._read_folder_data(sidecar)
        key = os.path.basename(photo_path)
        versions = data["photos"].get(key) or []
        return [dict(v) for v in versions if isinstance(v, dict)]

    def list_folder_versioned_paths(self, folder_path: str) -> set[str]:
        """Returns absolute paths of all photos in `folder_path` that have >= 1 saved version."""
        if not folder_path or not os.path.isdir(folder_path):
            return set()
        abs_dir = os.path.abspath(folder_path)
        sidecar = os.path.join(abs_dir, self.sidecar_filename)
        data = self._read_folder_data(sidecar)
        out: set[str] = set()
        for fname, versions in (data.get("photos") or {}).items():
            if versions:
                out.add(os.path.join(abs_dir, fname))
        return out

    def save_version(
        self,
        photo_path: str,
        name: str,
        recipe: dict[str, Any],
        exported_to: str | None = None,
        export_format: str | None = None,
    ) -> dict[str, Any]:
        """Saves a new named non-destructive version for `photo_path` and returns the created entry."""
        if not photo_path:
            raise ValueError("photo_path is required to save a photo version.")
        sidecar = self.sidecar_path_for_photo(photo_path)
        data = self._read_folder_data(sidecar)
        key = os.path.basename(photo_path)
        versions = list(data["photos"].get(key) or [])

        clean_recipe = sanitize_recipe_for_json(recipe)
        clean_name = (name or "").strip() or f"Versión {len(versions) + 1}"
        entry: dict[str, Any] = {
            "id": uuid.uuid4().hex[:10],
            "name": clean_name,
            "summary": summarize_version_recipe(clean_recipe),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "recipe": clean_recipe,
        }
        if exported_to:
            entry["exported_to"] = os.path.basename(str(exported_to))
        if export_format:
            entry["export_format"] = str(export_format)
        versions.append(entry)
        data["photos"][key] = versions
        self._write_folder_data(sidecar, data)
        return entry

    def rename_version(self, photo_path: str, version_id: str, new_name: str) -> bool:
        clean_name = (new_name or "").strip()
        if not photo_path or not version_id or not clean_name:
            return False
        sidecar = self.sidecar_path_for_photo(photo_path)
        data = self._read_folder_data(sidecar)
        key = os.path.basename(photo_path)
        versions = list(data["photos"].get(key) or [])
        updated = False
        for v in versions:
            if v.get("id") == version_id:
                v["name"] = clean_name
                updated = True
                break
        if updated:
            data["photos"][key] = versions
            self._write_folder_data(sidecar, data)
        return updated

    def delete_version(self, photo_path: str, version_id: str) -> bool:
        if not photo_path or not version_id:
            return False
        sidecar = self.sidecar_path_for_photo(photo_path)
        data = self._read_folder_data(sidecar)
        key = os.path.basename(photo_path)
        versions = list(data["photos"].get(key) or [])
        new_versions = [v for v in versions if v.get("id") != version_id]
        if len(new_versions) == len(versions):
            return False
        if new_versions:
            data["photos"][key] = new_versions
        else:
            data["photos"].pop(key, None)
        self._write_folder_data(sidecar, data)
        return True
