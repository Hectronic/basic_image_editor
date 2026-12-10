"""
Basic Image Editor - Lightweight High-Capacity Folder Catalog & Fast RAW Thumbnail Engine
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

from __future__ import annotations

import io
import logging
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Generic, TypeVar

import cv2
from PIL import Image, ImageOps

from src.processing.raw_developer import RAW_EXTENSIONS, is_raw_file

try:
    import rawpy
except ImportError:  # pragma: no cover
    rawpy = None

logger = logging.getLogger(__name__)

STANDARD_IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".bmp",
    ".webp",
)

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(RAW_EXTENSIONS + STANDARD_IMAGE_EXTENSIONS)

_NATURAL_SPLIT_RE = re.compile(r"(\d+)")

T = TypeVar("T")


def is_supported_photo(filepath: str) -> bool:
    """Returns True if `filepath` has a supported RAW or standard photo extension."""
    if not filepath:
        return False
    ext = os.path.splitext(filepath)[1].lower()
    return ext in SUPPORTED_IMAGE_EXTENSIONS


def natural_sort_key(text: str) -> list[int | str]:
    """Natural human sort key so `DSC09.ARW` precedes `DSC010.ARW`."""
    parts = _NATURAL_SPLIT_RE.split(text.lower())
    return [int(p) if p.isdigit() else p for p in parts]


@dataclass(slots=True)
class PhotoEntry:
    """Ultra-lightweight metadata record (~150 bytes) for virtualized folder browsing."""

    path: str
    filename: str
    rel_path: str
    ext: str
    is_raw: bool
    size_bytes: int
    mtime: float


def scan_photo_folder(
    folder_path: str,
    recursive: bool = False,
    sort_by: str = "name",
) -> list[PhotoEntry]:
    """
    Fast `os.scandir`-based folder scanner for RAW and standard photos.
    Stores only lightweight metadata (`PhotoEntry`) so scanning thousands of files
    takes milliseconds and uses minimal RAM.
    """
    if not folder_path or not os.path.isdir(folder_path):
        return []

    root_abs = os.path.abspath(folder_path)
    entries: list[PhotoEntry] = []

    def _scan_dir(current_dir: str, rel_prefix: str) -> None:
        try:
            with os.scandir(current_dir) as it:
                for entry in it:
                    name = entry.name
                    if name.startswith("."):
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if recursive:
                                next_rel = os.path.join(rel_prefix, name) if rel_prefix else name
                                _scan_dir(entry.path, next_rel)
                            continue
                        if not entry.is_file(follow_symlinks=True):
                            continue
                        ext_lower = os.path.splitext(name)[1].lower()
                        if ext_lower not in SUPPORTED_IMAGE_EXTENSIONS:
                            continue
                        st = entry.stat(follow_symlinks=True)
                        rel_path = os.path.join(rel_prefix, name) if rel_prefix else name
                        entries.append(
                            PhotoEntry(
                                path=os.path.abspath(entry.path),
                                filename=name,
                                rel_path=rel_path,
                                ext=ext_lower.lstrip(".").upper(),
                                is_raw=ext_lower in RAW_EXTENSIONS,
                                size_bytes=int(st.st_size),
                                mtime=float(st.st_mtime),
                            )
                        )
                    except OSError:
                        continue
        except OSError as exc:
            logger.warning(f"Cannot scan directory '{current_dir}': {exc}")

    _scan_dir(root_abs, "")

    if sort_by == "mtime":
        entries.sort(key=lambda e: (-e.mtime, natural_sort_key(e.rel_path)))
    elif sort_by == "size":
        entries.sort(key=lambda e: (-e.size_bytes, natural_sort_key(e.rel_path)))
    else:
        entries.sort(key=lambda e: natural_sort_key(e.rel_path))

    return entries


def extract_fast_thumbnail(
    filepath: str,
    max_size: tuple[int, int] = (180, 126),
) -> Image.Image | None:
    """
    Extracts an RGB thumbnail as fast as possible with minimal memory:
    - For camera RAW files: extracts the embedded JPEG/bitmap preview via `rawpy.extract_thumb()`
      (~2-5 ms instead of full demosaicing), falling back to fast linear half-size postprocess
      only if the RAW has no embedded preview.
    - For standard images: uses PIL `draft()` (JPEG DCT downscaling) + `exif_transpose()`.
    """
    if not filepath or not os.path.exists(filepath):
        return None

    target_w = max(16, int(max_size[0]))
    target_h = max(16, int(max_size[1]))

    try:
        if is_raw_file(filepath):
            if rawpy is None:
                return None
            with rawpy.imread(filepath) as raw:
                try:
                    thumb = raw.extract_thumb()
                    if thumb.format == rawpy.ThumbFormat.JPEG:
                        with Image.open(io.BytesIO(thumb.data)) as im:
                            try:
                                im.draft("RGB", (target_w * 2, target_h * 2))
                            except Exception:
                                pass
                            im = ImageOps.exif_transpose(im)
                            im = im.convert("RGB")
                            im.thumbnail((target_w, target_h), Image.Resampling.BILINEAR)
                            return im.copy()
                    elif thumb.format == rawpy.ThumbFormat.BITMAP:
                        im = Image.fromarray(thumb.data).convert("RGB")
                        im.thumbnail((target_w, target_h), Image.Resampling.BILINEAR)
                        return im
                except Exception:
                    pass

                # Fast fallback when no embedded preview exists in the RAW file
                rgb8 = raw.postprocess(
                    half_size=True,
                    use_camera_wb=True,
                    no_auto_bright=True,
                    output_bps=8,
                    demosaic_algorithm=rawpy.DemosaicAlgorithm.LINEAR,
                )
                h, w = rgb8.shape[:2]
                scale = min(target_w / max(1, w), target_h / max(1, h), 1.0)
                nw = max(1, int(round(w * scale)))
                nh = max(1, int(round(h * scale)))
                resized = cv2.resize(rgb8, (nw, nh), interpolation=cv2.INTER_AREA)
                return Image.fromarray(resized, mode="RGB")

        with Image.open(filepath) as im:
            try:
                im.draft("RGB", (target_w * 2, target_h * 2))
            except Exception:
                pass
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGB")
            im.thumbnail((target_w, target_h), Image.Resampling.BILINEAR)
            return im.copy()
    except Exception as exc:
        logger.debug(f"Thumbnail extraction failed for '{filepath}': {exc}")
        return None


class BoundedThumbnailCache(Generic[T]):
    """
    Thread-safe bounded LRU cache for thumbnails so RAM stays strictly capped
    even when browsing folders with thousands of RAW photos.
    """

    def __init__(self, max_items: int = 320):
        self.max_items = max(16, int(max_items))
        self._store: OrderedDict[str, T] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> T | None:
        with self._lock:
            val = self._store.get(key)
            if val is not None:
                self._store.move_to_end(key)
            return val

    def put(self, key: str, value: T) -> None:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self._store[key] = value
                return
            self._store[key] = value
            while len(self._store) > self.max_items:
                self._store.popitem(last=False)

    def remove(self, key: str) -> None:
        with self._lock:
            self._store.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._store

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)
