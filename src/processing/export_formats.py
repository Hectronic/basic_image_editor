"""
Basic Image Editor - Unified Studio Multi-Format Export Engine (GUI + CLI + Batch)
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, features as pil_features

logger = logging.getLogger(__name__)

# Optional HEIF/HEIC support if pillow-heif is installed in the local Python environment
try:  # pragma: no cover - optional runtime plugin
    import pillow_heif

    pillow_heif.register_heif_opener()
    _HEIF_AVAILABLE = True
except Exception:
    _HEIF_AVAILABLE = False


def _has_avif() -> bool:
    try:
        return bool(pil_features.check("avif"))
    except Exception:
        return False


def _has_webp() -> bool:
    try:
        return bool(pil_features.check("webp"))
    except Exception:
        return False


def _has_jp2() -> bool:
    try:
        return bool(pil_features.check("jpg_2000"))
    except Exception:
        return False


def _build_export_formats() -> list[dict[str, Any]]:
    """Builds the ordered list of studio export formats available in this runtime."""
    formats: list[dict[str, Any]] = [
        {
            "key": "jpeg",
            "label": "JPEG HD (4:4:4)",
            "short_label": "JPG",
            "ext": ".jpg",
            "extensions": (".jpg", ".jpeg"),
            "filter": "JPEG HD 4:4:4 (*.jpg *.jpeg)",
            "supports_quality": True,
            "default_quality": 96,
            "lossless": False,
            "bit_depth": 8,
            "supports_alpha": False,
            "description": "Máxima compatibilidad fotográfica sin submuestreo cromático (4:4:4).",
        },
        {
            "key": "png",
            "label": "PNG 8-bit (Sin pérdida)",
            "short_label": "PNG",
            "ext": ".png",
            "extensions": (".png",),
            "filter": "PNG 8-bit Sin pérdida (*.png)",
            "supports_quality": False,
            "default_quality": 100,
            "lossless": True,
            "bit_depth": 8,
            "supports_alpha": True,
            "description": "Compresión sin pérdida con soporte completo de transparencia RGBA.",
        },
        {
            "key": "png16",
            "label": "PNG 16-bit (Máster sin pérdida)",
            "short_label": "PNG 16-bit",
            "ext": ".png",
            "extensions": (".png",),
            "filter": "PNG 16-bit Máster (*.png)",
            "supports_quality": False,
            "default_quality": 100,
            "lossless": True,
            "bit_depth": 16,
            "supports_alpha": True,
            "description": "65 536 niveles por canal directamente desde el motor float32.",
        },
    ]

    if _has_webp():
        formats.extend(
            [
                {
                    "key": "webp",
                    "label": "WebP (Moderno ligero)",
                    "short_label": "WebP",
                    "ext": ".webp",
                    "extensions": (".webp",),
                    "filter": "WebP Moderno (*.webp)",
                    "supports_quality": True,
                    "default_quality": 95,
                    "lossless": False,
                    "bit_depth": 8,
                    "supports_alpha": True,
                    "description": "Alta nitidez y ~30 % menos peso que JPEG, ideal para web y móvil.",
                },
                {
                    "key": "webp_lossless",
                    "label": "WebP (Sin pérdida)",
                    "short_label": "WebP Lossless",
                    "ext": ".webp",
                    "extensions": (".webp",),
                    "filter": "WebP Sin pérdida (*.webp)",
                    "supports_quality": False,
                    "default_quality": 100,
                    "lossless": True,
                    "bit_depth": 8,
                    "supports_alpha": True,
                    "description": "WebP 100 % sin pérdida, más compacto que PNG manteniendo transparencia.",
                },
            ]
        )

    if _has_avif():
        formats.append(
            {
                "key": "avif",
                "label": "AVIF (Alta eficiencia)",
                "short_label": "AVIF",
                "ext": ".avif",
                "extensions": (".avif",),
                "filter": "AVIF Alta Eficiencia (*.avif)",
                "supports_quality": True,
                "default_quality": 90,
                "lossless": False,
                "bit_depth": 8,
                "supports_alpha": True,
                "description": "Formato de nueva generación: ~50 % menos peso que JPEG con degradados limpios.",
            }
        )

    formats.extend(
        [
            {
                "key": "tiff",
                "label": "TIFF 8-bit (Imprenta / Deflate)",
                "short_label": "TIFF",
                "ext": ".tif",
                "extensions": (".tif", ".tiff"),
                "filter": "TIFF 8-bit Imprenta (*.tif *.tiff)",
                "supports_quality": False,
                "default_quality": 100,
                "lossless": True,
                "bit_depth": 8,
                "supports_alpha": False,
                "description": "Estándar de imprenta y archivo profesional sin pérdida (Deflate).",
            },
            {
                "key": "tiff16",
                "label": "TIFF 16-bit (Máster RAW)",
                "short_label": "TIFF 16-bit",
                "ext": ".tif",
                "extensions": (".tif", ".tiff"),
                "filter": "TIFF 16-bit Máster RAW (*.tif *.tiff)",
                "supports_quality": False,
                "default_quality": 100,
                "lossless": True,
                "bit_depth": 16,
                "supports_alpha": False,
                "description": "Máster profesional de 16 bits por canal listo para retoque avanzado o imprenta.",
            },
        ]
    )

    if _has_jp2():
        formats.append(
            {
                "key": "jp2",
                "label": "JPEG 2000 (Archivo / Cine)",
                "short_label": "JP2",
                "ext": ".jp2",
                "extensions": (".jp2", ".j2k"),
                "filter": "JPEG 2000 Archivo (*.jp2 *.j2k)",
                "supports_quality": True,
                "default_quality": 96,
                "lossless": False,
                "bit_depth": 8,
                "supports_alpha": False,
                "description": "Compresión wavelet de archivo museístico y cine (calidad 100 = sin pérdida).",
            }
        )

    if _HEIF_AVAILABLE:  # pragma: no cover
        formats.append(
            {
                "key": "heic",
                "label": "HEIC / HEIF (Apple / Móvil)",
                "short_label": "HEIC",
                "ext": ".heic",
                "extensions": (".heic", ".heif"),
                "filter": "HEIC / HEIF (*.heic *.heif)",
                "supports_quality": True,
                "default_quality": 92,
                "lossless": False,
                "bit_depth": 8,
                "supports_alpha": False,
                "description": "Formato compacto nativo de iOS/macOS.",
            }
        )

    formats.extend(
        [
            {
                "key": "pdf",
                "label": "PDF (Imprenta 300 DPI)",
                "short_label": "PDF",
                "ext": ".pdf",
                "extensions": (".pdf",),
                "filter": "PDF Imprenta 300 DPI (*.pdf)",
                "supports_quality": True,
                "default_quality": 96,
                "lossless": False,
                "bit_depth": 8,
                "supports_alpha": False,
                "description": "Documento PDF de una página a 300 DPI listo para imprenta o compartir.",
            },
            {
                "key": "bmp",
                "label": "BMP (Sin compresión)",
                "short_label": "BMP",
                "ext": ".bmp",
                "extensions": (".bmp",),
                "filter": "BMP Sin compresión (*.bmp)",
                "supports_quality": False,
                "default_quality": 100,
                "lossless": True,
                "bit_depth": 8,
                "supports_alpha": False,
                "description": "Mapa de bits sin compresión de compatibilidad universal.",
            },
            {
                "key": "tga",
                "label": "TGA (Edición / VFX RLE)",
                "short_label": "TGA",
                "ext": ".tga",
                "extensions": (".tga",),
                "filter": "TGA Edición / VFX (*.tga)",
                "supports_quality": False,
                "default_quality": 100,
                "lossless": True,
                "bit_depth": 8,
                "supports_alpha": True,
                "description": "Formato Targa RLE sin pérdida muy usado en 3D, videojuegos y VFX.",
            },
            {
                "key": "qoi",
                "label": "QOI (Sin pérdida ultrarrápido)",
                "short_label": "QOI",
                "ext": ".qoi",
                "extensions": (".qoi",),
                "filter": "QOI Sin pérdida (*.qoi)",
                "supports_quality": False,
                "default_quality": 100,
                "lossless": True,
                "bit_depth": 8,
                "supports_alpha": True,
                "description": "Quite OK Image: sin pérdida RGBA y decodificación instantánea.",
            },
            {
                "key": "gif",
                "label": "GIF (Web clásico 256 colores)",
                "short_label": "GIF",
                "ext": ".gif",
                "extensions": (".gif",),
                "filter": "GIF Web clásico (*.gif)",
                "supports_quality": False,
                "default_quality": 100,
                "lossless": False,
                "bit_depth": 8,
                "supports_alpha": False,
                "description": "Paleta adaptativa de 256 colores optimizada para compatibilidad legacy.",
            },
            {
                "key": "ico",
                "label": "ICO (Icono multi-tamaño)",
                "short_label": "ICO",
                "ext": ".ico",
                "extensions": (".ico",),
                "filter": "ICO Icono multi-tamaño (*.ico)",
                "supports_quality": False,
                "default_quality": 100,
                "lossless": True,
                "bit_depth": 8,
                "supports_alpha": True,
                "description": "Icono multi-resolución (256/128/64/48/32/16 px) para apps y web.",
            },
        ]
    )
    return formats


EXPORT_FORMATS: list[dict[str, Any]] = _build_export_formats()
EXPORT_FORMATS_BY_KEY: dict[str, dict[str, Any]] = {f["key"]: f for f in EXPORT_FORMATS}

# Canonical aliases for CLI flags & shorthand extensions
FORMAT_ALIASES: dict[str, str] = {
    "jpg": "jpeg",
    "jpeg": "jpeg",
    "png": "png",
    "png8": "png",
    "png16": "png16",
    "webp": "webp",
    "webp_lossless": "webp_lossless",
    "webp-lossless": "webp_lossless",
    "avif": "avif",
    "tif": "tiff",
    "tiff": "tiff",
    "tiff8": "tiff",
    "tif16": "tiff16",
    "tiff16": "tiff16",
    "jp2": "jp2",
    "j2k": "jp2",
    "jpeg2000": "jp2",
    "pdf": "pdf",
    "bmp": "bmp",
    "tga": "tga",
    "qoi": "qoi",
    "gif": "gif",
    "ico": "ico",
    "heic": "heic",
    "heif": "heic",
}

# Quick-export formats surfaced in `Guardar ▾ -> Exportar rápido como...`
QUICK_EXPORT_FORMAT_KEYS: tuple[str, ...] = (
    "jpeg",
    "png",
    "webp",
    "avif",
    "tiff16",
    "pdf",
)


def get_export_format(key_or_ext: str | None) -> dict[str, Any]:
    """Resolves a format key, CLI alias, or file extension into a format descriptor (defaults to JPEG)."""
    if not key_or_ext:
        return EXPORT_FORMATS_BY_KEY["jpeg"]
    token = str(key_or_ext).strip().lower().lstrip(".")
    canonical = FORMAT_ALIASES.get(token, token)
    if canonical in EXPORT_FORMATS_BY_KEY:
        return EXPORT_FORMATS_BY_KEY[canonical]
    for fmt in EXPORT_FORMATS:
        if f".{token}" in fmt["extensions"]:
            return fmt
    return EXPORT_FORMATS_BY_KEY["jpeg"]


def resolve_format_from_path(
    filepath: str,
    selected_filter: str = "",
    explicit_format: str | None = None,
) -> dict[str, Any]:
    """Resolves the target format from an explicit format key, Qt dialog filter, or file extension."""
    if explicit_format:
        return get_export_format(explicit_format)
    if selected_filter:
        for fmt in EXPORT_FORMATS:
            if fmt["filter"] == selected_filter:
                return fmt
    ext = os.path.splitext(filepath or "")[1].lower()
    if ext:
        return get_export_format(ext)
    return EXPORT_FORMATS_BY_KEY["jpeg"]


def ensure_extension_for_format(filepath: str, format_key: str) -> str:
    """Ensures `filepath` carries an appropriate extension for `format_key`."""
    fmt = get_export_format(format_key)
    root, ext = os.path.splitext(filepath)
    if ext.lower() in fmt["extensions"]:
        return filepath
    # Replace mismatched extension when user changed format, or append if missing
    if ext and ext.lower() in {e for f in EXPORT_FORMATS for e in f["extensions"]}:
        return f"{root}{fmt['ext']}"
    return f"{filepath}{fmt['ext']}"


def build_qt_file_dialog_filter() -> str:
    """Returns a Qt `QFileDialog` filter string listing all studio export formats."""
    return ";;".join(fmt["filter"] for fmt in EXPORT_FORMATS)


def _has_real_alpha(pil_img: Image.Image) -> bool:
    if pil_img.mode != "RGBA":
        return False
    extrema = pil_img.getextrema()
    if len(extrema) >= 4:
        return extrema[3][0] < 255
    return False


def _save_16bit_opencv(
    filepath: str,
    rgb_float: np.ndarray,
    alpha_float: np.ndarray | None,
    fmt_key: str,
) -> tuple[int, int]:
    """Encodes true 16-bit/channel PNG or TIFF directly from float32 RGB(A) [0, 1]."""
    rgb16 = np.clip(rgb_float * 65535.0 + 0.5, 0.0, 65535.0).astype(np.uint16)
    h, w = rgb16.shape[:2]
    if fmt_key == "png16" and alpha_float is not None and float(np.min(alpha_float)) < 0.999:
        a16 = np.clip(alpha_float * 65535.0 + 0.5, 0.0, 65535.0).astype(np.uint16)
        rgba16 = np.dstack([rgb16, a16])
        out_arr = cv2.cvtColor(rgba16, cv2.COLOR_RGBA2BGRA)
    else:
        out_arr = cv2.cvtColor(rgb16, cv2.COLOR_RGB2BGR)

    params: list[int] = []
    if fmt_key == "png16":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 6]
    ok = cv2.imwrite(filepath, out_arr, params)
    if not ok:
        raise OSError(f"OpenCV failed to write 16-bit {fmt_key} image to '{filepath}'.")
    return (w, h)


def save_developed_image(
    filepath: str,
    *,
    pil_image: Image.Image | None = None,
    rgb_float: np.ndarray | None = None,
    alpha_float: np.ndarray | None = None,
    format_key: str | None = None,
    quality: int = 96,
    lossless: bool = False,
    progress_callback: Callable[[int, str], None] | None = None,
) -> tuple[int, int]:
    """
    Encodes and writes a developed image in any supported studio format with optimal settings.
    Supports true 16-bit PNG/TIFF directly from `rgb_float` (`float32` [0, 1]), plus JPEG 4:4:4,
    PNG, WebP (lossy & lossless), AVIF, TIFF Deflate, JPEG 2000, PDF 300 DPI, BMP, TGA, QOI,
    GIF, and multi-resolution ICO.
    Returns `(width, height)` of the written image.
    """
    if pil_image is None and rgb_float is None:
        raise ValueError("Either `pil_image` or `rgb_float` must be provided.")

    fmt = resolve_format_from_path(filepath, explicit_format=format_key)
    key = fmt["key"]
    q = int(np.clip(int(quality), 10, 100))

    parent = os.path.dirname(os.path.abspath(filepath))
    if parent:
        os.makedirs(parent, exist_ok=True)

    def _report(pct: int, msg: str) -> None:
        if progress_callback is not None:
            try:
                progress_callback(int(pct), str(msg))
            except Exception:
                pass

    # True 16-bit pipeline directly from float32 (zero 8-bit quantization)
    if key in ("tiff16", "png16"):
        _report(93, f"Guardando {fmt['label']} (65 536 niveles/canal)...")
        if rgb_float is None:
            arr8 = np.asarray(pil_image.convert("RGBA"), dtype=np.float32) * (1.0 / 255.0)
            rgb_src = arr8[..., :3]
            alpha_src = arr8[..., 3] if float(np.min(arr8[..., 3])) < 0.999 else None
        else:
            rgb_src = rgb_float
            alpha_src = alpha_float
        return _save_16bit_opencv(filepath, rgb_src, alpha_src, key)

    # Prepare 8-bit PIL image
    if pil_image is None:
        u8 = np.clip(rgb_float * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        if alpha_float is not None and float(np.min(alpha_float)) < 0.999:
            a8 = np.clip(alpha_float * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            pil_image = Image.fromarray(np.dstack([u8, a8]), mode="RGBA")
        else:
            pil_image = Image.fromarray(u8, mode="RGB")

    has_alpha = _has_real_alpha(pil_image)

    if key == "jpeg":
        _report(93, f"Guardando JPEG HD (Calidad {q} · 4:4:4)...")
        pil_image.convert("RGB").save(
            filepath,
            format="JPEG",
            quality=q,
            subsampling=0,
            optimize=True,
        )
    elif key == "png":
        _report(93, "Guardando PNG 8-bit sin pérdida...")
        out_im = pil_image if has_alpha else pil_image.convert("RGB")
        out_im.save(filepath, format="PNG", optimize=True)
    elif key == "webp_lossless" or (key == "webp" and lossless):
        _report(93, "Guardando WebP sin pérdida...")
        out_im = pil_image if has_alpha else pil_image.convert("RGB")
        out_im.save(filepath, format="WEBP", lossless=True, quality=100, method=6)
    elif key == "webp":
        _report(93, f"Guardando WebP (Calidad {q})...")
        out_im = pil_image if has_alpha else pil_image.convert("RGB")
        out_im.save(filepath, format="WEBP", quality=q, method=6)
    elif key == "avif":
        _report(93, f"Guardando AVIF (Calidad {q})...")
        out_im = pil_image if has_alpha else pil_image.convert("RGB")
        out_im.save(filepath, format="AVIF", quality=q)
    elif key == "tiff":
        _report(93, "Guardando TIFF 8-bit sin pérdida (Deflate)...")
        pil_image.convert("RGB").save(filepath, format="TIFF", compression="tiff_deflate")
    elif key == "jp2":
        if q >= 100 or lossless:
            _report(93, "Guardando JPEG 2000 sin pérdida...")
            pil_image.convert("RGB").save(
                filepath,
                format="JPEG2000",
                quality_mode="rates",
                quality_layers=[1.0],
            )
        else:
            # Map 10..99 quality smoothly to dB (32..56 dB)
            db_val = round(30.0 + (q / 100.0) * 26.0, 1)
            _report(93, f"Guardando JPEG 2000 (Calidad {q})...")
            pil_image.convert("RGB").save(
                filepath,
                format="JPEG2000",
                quality_mode="dB",
                quality_layers=[db_val],
            )
    elif key == "pdf":
        _report(93, "Guardando PDF de imprenta (300 DPI)...")
        pil_image.convert("RGB").save(filepath, format="PDF", resolution=300.0, quality=q)
    elif key == "bmp":
        _report(93, "Guardando BMP sin compresión...")
        pil_image.convert("RGB").save(filepath, format="BMP")
    elif key == "tga":
        _report(93, "Guardando TGA sin pérdida (RLE)...")
        out_im = pil_image if has_alpha else pil_image.convert("RGB")
        out_im.save(filepath, format="TGA", compression="tga_rle")
    elif key == "qoi":
        _report(93, "Guardando QOI sin pérdida...")
        out_im = pil_image if has_alpha else pil_image.convert("RGB")
        out_im.save(filepath, format="QOI")
    elif key == "gif":
        _report(93, "Guardando GIF optimizado (256 colores)...")
        quant = pil_image.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        quant.save(filepath, format="GIF", optimize=True)
    elif key == "ico":
        _report(93, "Guardando ICO multi-resolución...")
        rgba = pil_image.convert("RGBA")
        # Fit preserving aspect ratio inside a crisp square 256x256 icon canvas
        w, h = rgba.size
        side = max(w, h)
        square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        square.paste(rgba, ((side - w) // 2, (side - h) // 2))
        icon_256 = square.resize((256, 256), Image.Resampling.LANCZOS)
        icon_256.save(
            filepath,
            format="ICO",
            sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)],
        )
        return (256, 256)
    elif key == "heic" and _HEIF_AVAILABLE:  # pragma: no cover
        _report(93, f"Guardando HEIC (Calidad {q})...")
        pil_image.convert("RGB").save(filepath, format="HEIF", quality=q)
    else:
        _report(93, "Escribiendo archivo en disco...")
        pil_image.convert("RGB").save(filepath)

    return pil_image.size
