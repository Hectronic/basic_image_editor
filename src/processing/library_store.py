"""
Basic Image Editor — Persistent Photo Library, Edit Memory, Favorites & Albums.
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

Stores:
- Recent opened photo paths (`recent_files`)
- Recent opened folder paths / routes (`recent_folders`)
- Per-photo edit recipes keyed by canonical file path (`photo_edits`)
- Favorite photo paths (`favorites`)
- Named photo albums (`albums`)
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from typing import Any

from src.processing.photo_versions import sanitize_recipe_for_json, summarize_version_recipe

logger = logging.getLogger(__name__)

DEFAULT_LIBRARY_PATH = os.path.expanduser("~/.basic_image_editor_library.json")
MAX_RECENT_FILES = 30
MAX_RECENT_FOLDERS = 20


def _canon_path(path: str) -> str:
    return os.path.abspath(os.path.expanduser(str(path)))


def _is_recipe_non_trivial(recipe: dict[str, Any] | None) -> bool:
    if not isinstance(recipe, dict):
        return False
    if str(recipe.get("active_preset") or "none") != "none":
        return True
    if recipe.get("geo_ops"):
        return True
    if recipe.get("shapes"):
        return True
    defaults_zero = (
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
    )
    for k in defaults_zero:
        if abs(float(recipe.get(k, 0.0) or 0.0)) > 1e-4:
            return True
    for k in ("brightness", "contrast", "saturation"):
        if abs(float(recipe.get(k, 1.0) or 1.0) - 1.0) > 1e-4:
            return True
    return False


class PhotoLibraryStore:
    """Thread-safe persistent JSON store for recents, routes, per-path edits, favorites & albums."""

    def __init__(self, filepath: str | None = None):
        self.filepath = filepath or DEFAULT_LIBRARY_PATH
        self._lock = threading.RLock()
        self._data = self._load()

    def _empty_data(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "recent_files": [],
            "recent_folders": [],
            "photo_edits": {},
            "favorites": [],
            "albums": [],
        }

    def _load(self) -> dict[str, Any]:
        if not os.path.exists(self.filepath):
            return self._empty_data()
        try:
            with open(self.filepath, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if not isinstance(raw, dict):
                return self._empty_data()
            data = self._empty_data()
            if isinstance(raw.get("recent_files"), list):
                data["recent_files"] = [str(p) for p in raw["recent_files"] if p]
            if isinstance(raw.get("recent_folders"), list):
                data["recent_folders"] = [dict(f) for f in raw["recent_folders"] if isinstance(f, dict) and f.get("path")]
            if isinstance(raw.get("photo_edits"), dict):
                data["photo_edits"] = {
                    str(k): dict(v) for k, v in raw["photo_edits"].items() if isinstance(v, dict)
                }
            if isinstance(raw.get("favorites"), list):
                data["favorites"] = [str(p) for p in raw["favorites"] if p]
            if isinstance(raw.get("albums"), list):
                data["albums"] = [dict(a) for a in raw["albums"] if isinstance(a, dict) and a.get("id")]
            return data
        except Exception as exc:
            logger.warning("Failed to load library store '%s': %s", self.filepath, exc)
            return self._empty_data()

    def _save(self) -> None:
        parent = os.path.dirname(os.path.abspath(self.filepath))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = f"{self.filepath}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self._data, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, self.filepath)

    # ------------------------------------------------------------------
    # Recent Files & Recent Folders (Routes)
    # ------------------------------------------------------------------

    def record_recent_file(self, filepath: str) -> list[str]:
        if not filepath:
            return self.get_recent_files()
        canon = _canon_path(filepath)
        with self._lock:
            files = [p for p in self._data["recent_files"] if _canon_path(p) != canon]
            files.insert(0, canon)
            self._data["recent_files"] = files[:MAX_RECENT_FILES]
            self._save()
            return list(self._data["recent_files"])

    def get_recent_files(self) -> list[str]:
        with self._lock:
            return list(self._data["recent_files"])

    def record_recent_folder(self, folder_path: str, photo_count: int | None = None) -> list[dict[str, Any]]:
        if not folder_path:
            return self.get_recent_folders()
        canon = _canon_path(folder_path)
        with self._lock:
            folders = [f for f in self._data["recent_folders"] if _canon_path(f.get("path", "")) != canon]
            entry: dict[str, Any] = {
                "path": canon,
                "name": os.path.basename(canon) or canon,
                "last_opened": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            if photo_count is not None:
                entry["photo_count"] = int(photo_count)
            folders.insert(0, entry)
            self._data["recent_folders"] = folders[:MAX_RECENT_FOLDERS]
            self._save()
            return [dict(f) for f in self._data["recent_folders"]]

    def get_recent_folders(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(f) for f in self._data["recent_folders"]]

    # ------------------------------------------------------------------
    # Per-Path Edit Memory
    # ------------------------------------------------------------------

    def save_photo_edit(self, filepath: str, recipe: dict[str, Any]) -> bool:
        """Persists the current edit recipe keyed by canonical photo path. Clears if trivial."""
        if not filepath or not isinstance(recipe, dict):
            return False
        canon = _canon_path(filepath)
        clean = sanitize_recipe_for_json(recipe)
        with self._lock:
            if not _is_recipe_non_trivial(clean):
                if canon in self._data["photo_edits"]:
                    del self._data["photo_edits"][canon]
                    self._save()
                return False
            self._data["photo_edits"][canon] = {
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "summary": summarize_version_recipe(clean),
                "recipe": clean,
            }
            self._save()
            return True

    def get_photo_edit(self, filepath: str) -> dict[str, Any] | None:
        if not filepath:
            return None
        canon = _canon_path(filepath)
        with self._lock:
            entry = self._data["photo_edits"].get(canon)
            if not isinstance(entry, dict):
                return None
            return dict(entry)

    def get_photo_recipe(self, filepath: str) -> dict[str, Any] | None:
        entry = self.get_photo_edit(filepath)
        if not entry:
            return None
        recipe = entry.get("recipe")
        return dict(recipe) if isinstance(recipe, dict) else None

    def clear_photo_edit(self, filepath: str) -> bool:
        if not filepath:
            return False
        canon = _canon_path(filepath)
        with self._lock:
            if canon in self._data["photo_edits"]:
                del self._data["photo_edits"][canon]
                self._save()
                return True
            return False

    def has_photo_edit(self, filepath: str) -> bool:
        return self.get_photo_edit(filepath) is not None

    # ------------------------------------------------------------------
    # Favorites
    # ------------------------------------------------------------------

    def is_favorite(self, filepath: str) -> bool:
        if not filepath:
            return False
        canon = _canon_path(filepath)
        with self._lock:
            return any(_canon_path(p) == canon for p in self._data["favorites"])

    def set_favorite(self, filepath: str, favorite: bool = True) -> bool:
        if not filepath:
            return False
        canon = _canon_path(filepath)
        with self._lock:
            favs = [p for p in self._data["favorites"] if _canon_path(p) != canon]
            if favorite:
                favs.insert(0, canon)
            self._data["favorites"] = favs
            self._save()
            return bool(favorite)

    def toggle_favorite(self, filepath: str) -> bool:
        if not filepath:
            return False
        new_state = not self.is_favorite(filepath)
        return self.set_favorite(filepath, new_state)

    def get_favorites(self) -> list[str]:
        with self._lock:
            return list(self._data["favorites"])

    # ------------------------------------------------------------------
    # Albums
    # ------------------------------------------------------------------

    def list_albums(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "id": a.get("id"),
                    "name": a.get("name"),
                    "created_at": a.get("created_at"),
                    "photos": list(a.get("photos") or []),
                }
                for a in self._data["albums"]
            ]

    def get_album(self, album_id: str) -> dict[str, Any] | None:
        with self._lock:
            for a in self._data["albums"]:
                if a.get("id") == album_id:
                    return {
                        "id": a.get("id"),
                        "name": a.get("name"),
                        "created_at": a.get("created_at"),
                        "photos": list(a.get("photos") or []),
                    }
            return None

    def create_album(self, name: str, initial_photos: list[str] | None = None) -> dict[str, Any]:
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("El nombre del álbum no puede estar vacío.")
        with self._lock:
            photos: list[str] = []
            for p in initial_photos or []:
                c = _canon_path(p)
                if c not in photos:
                    photos.append(c)
            album = {
                "id": uuid.uuid4().hex[:10],
                "name": clean_name,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "photos": photos,
            }
            self._data["albums"].append(album)
            self._save()
            return dict(album)

    def rename_album(self, album_id: str, new_name: str) -> bool:
        clean_name = (new_name or "").strip()
        if not clean_name:
            return False
        with self._lock:
            for a in self._data["albums"]:
                if a.get("id") == album_id:
                    a["name"] = clean_name
                    self._save()
                    return True
            return False

    def delete_album(self, album_id: str) -> bool:
        with self._lock:
            before = len(self._data["albums"])
            self._data["albums"] = [a for a in self._data["albums"] if a.get("id") != album_id]
            if len(self._data["albums"]) != before:
                self._save()
                return True
            return False

    def add_photo_to_album(self, album_id: str, filepath: str) -> bool:
        if not filepath:
            return False
        canon = _canon_path(filepath)
        with self._lock:
            for a in self._data["albums"]:
                if a.get("id") == album_id:
                    photos = list(a.get("photos") or [])
                    if not any(_canon_path(p) == canon for p in photos):
                        photos.append(canon)
                        a["photos"] = photos
                        self._save()
                    return True
            return False

    def remove_photo_from_album(self, album_id: str, filepath: str) -> bool:
        if not filepath:
            return False
        canon = _canon_path(filepath)
        with self._lock:
            for a in self._data["albums"]:
                if a.get("id") == album_id:
                    photos = [p for p in (a.get("photos") or []) if _canon_path(p) != canon]
                    if len(photos) != len(a.get("photos") or []):
                        a["photos"] = photos
                        self._save()
                        return True
                    return False
            return False

    def get_albums_for_photo(self, filepath: str) -> list[dict[str, Any]]:
        if not filepath:
            return []
        canon = _canon_path(filepath)
        with self._lock:
            return [
                {"id": a.get("id"), "name": a.get("name")}
                for a in self._data["albums"]
                if any(_canon_path(p) == canon for p in (a.get("photos") or []))
            ]
