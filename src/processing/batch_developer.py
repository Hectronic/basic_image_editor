"""
Basic Image Editor - Headless v3.0 Batch & Session RAW Developer Engine
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

Provides zero-GUI, full native 24MP float32 batch development, session layouts
(00_tal_cual_todas, 00_formato_1x1_instagram, 00_hojas_de_contacto,
00_RAW_originales_seleccionadas), declarative JSON session recipes, auto-horizon
straightening, and SIFT sub-pixel re-development of existing curated crops.
"""

from __future__ import annotations

import gc
import glob
import json
import logging
import math
import multiprocessing as mp
import os
import re
import shutil
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from src.processing.preset_engine import (
    PRESET_DEFINITIONS,
    apply_preset,
    get_preset_names,
    resolve_preset_id,
)
from src.processing.raw_developer import (
    RAW_EXTENSIONS,
    develop_base_image,
    is_raw_file,
    load_raw_16bit,
    pil_to_float,
    read_raw_iso,
)
from src.processing.reveal_assistant import (
    analyze_image,
    compute_auto_develop_params,
    compute_smart_square_crop,
)

logger = logging.getLogger(__name__)

STANDARD_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")
ALL_SUPPORTED_EXTENSIONS = RAW_EXTENSIONS + STANDARD_IMAGE_EXTENSIONS

# Filename suffix/token -> basic_image_editor preset ID mapping for `redevelop-crops`
FILENAME_PRESET_ALIASES: list[tuple[str, str]] = [
    ("editorial_viva_intima_hd", "editorial_viva_hd"),
    ("editorial_viva_hd", "editorial_viva_hd"),
    ("editorial_viva", "editorial_viva_hd"),
    ("electric_chroma_hd", "electric_chroma_hd"),
    ("electric_chroma", "electric_chroma_hd"),
    ("moderna_definida_hd", "moderna_definida_hd"),
    ("moderna_definida", "moderna_definida_hd"),
    ("kodachrome_64_cine", "kodachrome_64"),
    ("kodachrome_64", "kodachrome_64"),
    ("kodachrome", "kodachrome_64"),
    ("blancoynegro_platino_hd", "blancoynegro_platino_hd"),
    ("blancoynegro_platino", "blancoynegro_platino_hd"),
    ("blanco_y_negro", "blancoynegro_platino_hd"),
    ("cinestill_800t", "cinestill_800t"),
    ("cinestill_800T", "cinestill_800t"),
    ("cinestill", "cinestill_800t"),
    ("selectivo_platino_hd", "selectivo_platino_hd"),
    ("selectivo_platino", "selectivo_platino_hd"),
    ("natgeo_wildlife_hd", "natgeo_wildlife_hd"),
    ("natgeo_wildlife", "natgeo_wildlife_hd"),
    ("natgeo_hd", "natgeo_wildlife_hd"),
    ("bbc_earth_golden_canopy", "bbc_earth_golden_canopy"),
    ("bbc_golden_canopy", "bbc_earth_golden_canopy"),
    ("clasica_documental_reportaje", "clasica_documental_reportaje"),
    ("clasica_documental", "clasica_documental_reportaje"),
    ("tal_cual", "none"),
]


def save_float_jpeg_or_image(
    img_float: np.ndarray,
    out_path: str,
    quality: int = 96,
) -> tuple[int, int]:
    """Saves an RGB float32 [0, 1] image with studio-grade encoding (JPEG q=96 4:4:4 by default)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    u8 = np.clip(img_float * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    pil_img = Image.fromarray(u8, mode="RGB")
    ext = os.path.splitext(out_path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        pil_img.save(out_path, format="JPEG", quality=int(quality), subsampling=0, optimize=True)
    elif ext == ".png":
        pil_img.save(out_path, format="PNG", optimize=True)
    elif ext in (".tif", ".tiff"):
        pil_img.save(out_path, format="TIFF", compression="tiff_deflate")
    elif ext == ".webp":
        pil_img.save(out_path, format="WEBP", quality=int(quality))
    else:
        pil_img.save(out_path)
    return pil_img.size


def _normalize_id_tokens(ids: list[str] | None) -> list[str]:
    if not ids:
        return []
    tokens: list[str] = []
    for raw in ids:
        for part in re.split(r"[\s,;]+", str(raw).strip()):
            clean = os.path.splitext(part.strip())[0].lower()
            if clean:
                tokens.append(clean)
    return tokens


def _stem_matches_id(stem: str, token: str) -> bool:
    s = stem.lower()
    if s == token:
        return True
    # Allow shorthand numeric photo numbers like "5745" -> "DSC05745" or "IMG_5745"
    if token.isdigit():
        m = re.search(r"(\d+)$", s)
        if m:
            num_str = m.group(1)
            if num_str == token or num_str.lstrip("0") == token.lstrip("0"):
                return True
    return False


def resolve_photo_files(
    inputs: list[str],
    ids: list[str] | None = None,
) -> list[str]:
    """
    Resolves files, directories, and glob patterns into an ordered, deduplicated list
    of source photos. When both a RAW and a standard image share the same stem in a
    directory, the RAW file is preferred automatically. Optional `ids` filters by
    full stem or trailing photo number (e.g. `5745` -> `DSC05745.ARW`).
    """
    candidates: list[str] = []
    for item in inputs:
        expanded = os.path.expanduser(item)
        if os.path.isdir(expanded):
            by_stem: dict[str, str] = {}
            for entry in sorted(os.listdir(expanded)):
                full = os.path.join(expanded, entry)
                if not os.path.isfile(full):
                    continue
                ext = os.path.splitext(entry)[1].lower()
                if ext not in ALL_SUPPORTED_EXTENSIONS:
                    continue
                stem = os.path.splitext(entry)[0].lower()
                # Prefer RAW over JPEG/PNG when both exist side-by-side
                if stem not in by_stem or (is_raw_file(full) and not is_raw_file(by_stem[stem])):
                    by_stem[stem] = full
            candidates.extend(by_stem.values())
        elif os.path.isfile(expanded):
            candidates.append(expanded)
        else:
            matches = sorted(glob.glob(expanded))
            for m in matches:
                if os.path.isfile(m) and os.path.splitext(m)[1].lower() in ALL_SUPPORTED_EXTENSIONS:
                    candidates.append(m)

    # Deduplicate preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for p in candidates:
        ap = os.path.abspath(p)
        if ap not in seen:
            seen.add(ap)
            unique.append(ap)

    id_tokens = _normalize_id_tokens(ids)
    if not id_tokens:
        return unique

    # Preserve requested ID order when user explicitly lists IDs
    matched: list[str] = []
    matched_set: set[str] = set()
    for tok in id_tokens:
        for p in unique:
            stem = os.path.splitext(os.path.basename(p))[0]
            if _stem_matches_id(stem, tok) and p not in matched_set:
                matched.append(p)
                matched_set.add(p)
    return matched


def load_full_source_float(filepath: str, iso: int | None = None) -> tuple[np.ndarray, int | None]:
    """Loads a full-resolution float32 RGB [0, 1] master from RAW (16-bit half_size=False) or image file."""
    detected_iso = iso if iso is not None else read_raw_iso(filepath)
    if is_raw_file(filepath):
        img = load_raw_16bit(filepath, unclipped=True, half_size=False, iso=detected_iso)
    else:
        with Image.open(filepath) as im:
            img, _ = pil_to_float(im.convert("RGB"))
    return img, detected_iso


def detect_horizon_angle(img_float: np.ndarray, max_angle: float = 6.0) -> float:
    """
    Estimates a conservative counter-clockwise straightening angle (in degrees) from
    dominant near-horizontal or near-vertical edges using HoughLinesP.
    Returns 0.0 when no confident structural line consensus is present.
    """
    h, w = img_float.shape[:2]
    scale = min(1.0, 900.0 / float(max(h, w)))
    sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    small = cv2.resize(np.clip(img_float, 0.0, 1.0).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    gray = np.clip((0.299 * small[..., 0] + 0.587 * small[..., 1] + 0.114 * small[..., 2]) * 255.0, 0, 255).astype(
        np.uint8
    )
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    edges = cv2.Canny(blur, 60, 160)
    min_len = max(40, int(min(sw, sh) * 0.14))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360.0, threshold=60, minLineLength=min_len, maxLineGap=12)
    if lines is None:
        return 0.0
    lines_arr = np.asarray(lines).reshape(-1, 4)
    if len(lines_arr) < 3:
        return 0.0

    angles: list[float] = []
    weights: list[float] = []
    for line in lines_arr:
        x1, y1, x2, y2 = line
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = math.hypot(dx, dy)
        if length < min_len:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        # Measure small deviation from horizontal (0/±180) or vertical (±90)
        if abs(ang) <= max_angle:
            dev = ang
        elif abs(abs(ang) - 180.0) <= max_angle:
            dev = ang - 180.0 if ang > 0 else ang + 180.0
        elif abs(abs(ang) - 90.0) <= max_angle:
            dev = ang - 90.0 if ang > 0 else ang + 90.0
        else:
            continue
        angles.append(dev)
        weights.append(length)

    if len(angles) < 3:
        return 0.0

    arr_a = np.array(angles, dtype=np.float32)
    arr_w = np.array(weights, dtype=np.float32)
    order = np.argsort(arr_a)
    arr_a = arr_a[order]
    arr_w = arr_w[order]
    cdf = np.cumsum(arr_w) / float(np.sum(arr_w))
    med = float(arr_a[int(np.searchsorted(cdf, 0.5))])
    iqr = float(arr_a[int(np.searchsorted(cdf, 0.75))] - arr_a[int(np.searchsorted(cdf, 0.25))])
    if iqr > 2.2 or abs(med) < 0.25 or abs(med) > max_angle:
        return 0.0
    # Positive `med` means lines slope downward left->right, so rotate counter-clockwise by +med
    return round(med, 2)


def _inscribed_crop_margin(w: int, h: int, angle_deg: float) -> tuple[float, float]:
    """Computes normalized (mx, my) border margin to crop away reflected edges after subtle rotation."""
    rad = abs(math.radians(angle_deg))
    sin_a = math.sin(rad)
    cos_a = math.cos(rad)
    if sin_a < 1e-5:
        return 0.0, 0.0
    # Conservative inscribed box margins
    mx = min(0.18, (h * sin_a) / (2.0 * max(1.0, w * cos_a)) + 0.004)
    my = min(0.18, (w * sin_a) / (2.0 * max(1.0, h * cos_a)) + 0.004)
    return mx, my


def rotate_and_crop_float(
    img_float: np.ndarray,
    angle_deg: float = 0.0,
    crop_box_norm: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """
    Rotates `img_float` around center by `angle_deg` (positive = counter-clockwise) using
    INTER_LANCZOS4 in pure float32, and crops to normalized `(x1, y1, x2, y2)` in `[0, 1]`.
    """
    out = img_float
    h, w = out.shape[:2]
    if abs(angle_deg) > 1e-3:
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(angle_deg), 1.0)
        out = cv2.warpAffine(
            out,
            M,
            (w, h),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        out = np.clip(out, 0.0, 1.0).astype(np.float32)
        if crop_box_norm is None:
            mx, my = _inscribed_crop_margin(w, h, angle_deg)
            crop_box_norm = (mx, my, 1.0 - mx, 1.0 - my)

    if crop_box_norm is not None:
        x1, y1, x2, y2 = crop_box_norm
        ix1 = max(0, min(w - 1, int(round(x1 * w))))
        iy1 = max(0, min(h - 1, int(round(y1 * h))))
        ix2 = max(ix1 + 1, min(w, int(round(x2 * w))))
        iy2 = max(iy1 + 1, min(h, int(round(y2 * h))))
        return np.ascontiguousarray(out[iy1:iy2, ix1:ix2])
    return out


def crop_square_1to1_float(
    img_float: np.ndarray,
    angle_deg: float = 0.0,
    sq_spec: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """
    Produces an exact 1:1 square float32 crop (`W == H`) using either an explicit
    `(cx_norm, cy_norm, side_norm)` spec or automatic saliency-guided Smart Crop 1:1.
    """
    base = rotate_and_crop_float(img_float, angle_deg=angle_deg, crop_box_norm=None)
    h, w = base.shape[:2]
    if sq_spec is not None:
        cx_n, cy_n, side_n = sq_spec
        side = max(1, min(h, w, int(round(min(h, w) * float(side_n)))))
        if side % 2 == 1 and side > 1:
            side -= 1
        cx = int(round(float(cx_n) * w))
        cy = int(round(float(cy_n) * h))
        x0 = max(0, min(w - side, cx - side // 2))
        y0 = max(0, min(h - side, cy - side // 2))
        return np.ascontiguousarray(base[y0 : y0 + side, x0 : x0 + side])

    x, y, side, _ = compute_smart_square_crop(base)
    return np.ascontiguousarray(base[y : y + side, x : x + side])


def select_scene_presets(analysis: dict, max_presets: int = 4) -> list[str]:
    """Selects a balanced set of complementary presets tailored to `analyze_image` diagnostics."""
    ordered: list[str] = []
    for cand in (
        analysis.get("recommended_preset"),
        analysis.get("alternative_preset"),
        "moderna_definida_hd",
        "editorial_viva_hd",
        "kodachrome_64",
        "blancoynegro_platino_hd",
    ):
        if cand and cand != "none" and cand in PRESET_DEFINITIONS and cand not in ordered:
            ordered.append(cand)
        if len(ordered) >= max_presets:
            break
    return ordered


def build_contact_sheet(
    items: list[tuple[str, str]],
    out_path: str,
    title: str = "",
    cols: int = 3,
    thumb_w: int = 640,
    thumb_h: int = 440,
) -> str | None:
    """
    Builds a crisp dark-studio contact sheet comparing rendered editions side-by-side.
    `items` is a list of `(caption, image_path)` tuples.
    """
    valid = [(lbl, p) for lbl, p in items if os.path.exists(p)]
    if not valid:
        return None

    n = len(valid)
    cols = max(1, min(cols, n))
    rows = int(math.ceil(n / float(cols)))
    pad = 16
    header_h = 46 if title else 12
    caption_h = 34
    cell_w = thumb_w
    cell_h = thumb_h + caption_h

    canvas_w = pad + cols * (cell_w + pad)
    canvas_h = header_h + pad + rows * (cell_h + pad)
    canvas = np.full((canvas_h, canvas_w, 3), 20, dtype=np.uint8)

    if title:
        cv2.putText(
            canvas,
            title[:110],
            (pad, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (235, 240, 246),
            2,
            cv2.LINE_AA,
        )

    for idx, (lbl, path) in enumerate(valid):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)

        # Dark card background
        canvas[y0 : y0 + cell_h, x0 : x0 + cell_w] = (28, 32, 38)
        bgr = cv2.imread(path)
        if bgr is None:
            continue
        ih, iw = bgr.shape[:2]
        scale = min(thumb_w / float(iw), thumb_h / float(ih))
        nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        ox = x0 + (thumb_w - nw) // 2
        oy = y0 + (thumb_h - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized

        cap = f"{lbl} ({iw}x{ih})"
        cv2.putText(
            canvas,
            cap[:62],
            (x0 + 8, y0 + thumb_h + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (215, 222, 230),
            1,
            cv2.LINE_AA,
        )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out_path


def _parse_presets_arg(presets: list[str] | None, analysis: dict) -> list[str]:
    valid_ids = [p for p in get_preset_names() if p != "none"]
    if not presets:
        return select_scene_presets(analysis, max_presets=4)

    resolved: list[str] = []
    for raw in presets:
        for tok in re.split(r"[\s,]+", raw.strip()):
            t = tok.strip().lower()
            if not t:
                continue
            if t == "auto":
                for p in select_scene_presets(analysis, max_presets=4):
                    if p not in resolved:
                        resolved.append(p)
            elif t == "all":
                for p in valid_ids:
                    if p not in resolved:
                        resolved.append(p)
            elif t == "none":
                if "none" not in resolved:
                    resolved.append("none")
            else:
                canonical = resolve_preset_id(t)
                if canonical in PRESET_DEFINITIONS:
                    if canonical not in resolved:
                        resolved.append(canonical)
                else:
                    raise ValueError(f"Unknown preset '{tok}'. Valid presets: {valid_ids + ['auto', 'all', 'none']}")
    return resolved or select_scene_presets(analysis, max_presets=4)


def _develop_single_photo_job(job: dict) -> dict:
    """
    Worker function (spawn-safe) that develops one photo at full native 24MP float32,
    caching the developed/denoised master across all crops, presets, and 1:1 editions.
    """
    filepath: str = job["filepath"]
    out_dir: str = job["out_dir"]
    base = os.path.splitext(os.path.basename(filepath))[0]
    recipe: dict = job.get("recipe") or {}
    dry_run: bool = bool(job.get("dry_run", False))
    force: bool = bool(job.get("force", True))
    quality: int = int(job.get("quality", 96))
    session_layout: bool = bool(job.get("session_layout", False))
    flat: bool = bool(job.get("flat", False))
    include_tal_cual: bool = bool(job.get("include_tal_cual", session_layout))
    include_insta_1x1: bool = bool(job.get("include_insta_1x1", session_layout))
    include_contact_sheet: bool = bool(job.get("include_contact_sheet", session_layout))
    copy_raws: bool = bool(job.get("copy_raws", session_layout))
    auto_develop: bool = bool(job.get("auto_develop", True))
    auto_straighten: bool = bool(job.get("auto_straighten", False))
    preset_intensity: float = float(recipe.get("preset_intensity", job.get("preset_intensity", 1.0)))

    title = str(recipe.get("title") or "").strip()
    slug = f"{base}_{title}" if title else base

    if dry_run:
        iso = read_raw_iso(filepath)
        return {
            "status": "DRY_OK",
            "base": base,
            "iso": iso,
            "saved": [],
            "message": f"DRY_OK:{slug} (ISO {iso})",
        }

    saved_files: list[str] = []
    contact_entries: list[tuple[str, str]] = []
    try:
        # 1. Load native full-res 16-bit RAW (half_size=False) or image ONCE
        raw_float, iso = load_full_source_float(filepath)
        analysis = analyze_image(raw_float, iso=iso)

        # 2. Compute or merge parametric develop adjustments (residual when presets apply studio tone)
        dev_params = compute_auto_develop_params(raw_float, iso=iso, with_preset=True) if auto_develop else {
            "ev": 0.0,
            "shadows": 0.0,
            "highlights": 0.0,
            "wb_temp": 0.0,
            "wb_tint": 0.0,
            "denoise": 0.15 if (iso is not None and iso <= 400) else 0.35,
            "sharpen": 0.0,
            "recommended_preset": analysis["recommended_preset"],
        }

        cli_overrides = job.get("dev_overrides") or {}
        for k in ("ev", "shadows", "highlights", "wb_temp", "wb_tint", "denoise", "sharpen"):
            if cli_overrides.get(k) is not None:
                dev_params[k] = float(cli_overrides[k])
            if recipe.get(k) is not None:
                dev_params[k] = float(recipe[k])

        # Develop & denoise master ONCE at full native resolution (pure float32)
        has_dev = any(
            abs(float(dev_params.get(k, 0.0))) > 1e-4
            for k in ("ev", "shadows", "highlights", "wb_temp", "wb_tint", "denoise", "sharpen")
        )
        if has_dev:
            dev_master = develop_base_image(
                raw_float,
                ev=dev_params["ev"],
                shadows=dev_params["shadows"],
                highlights=dev_params["highlights"],
                wb_temp=dev_params["wb_temp"],
                wb_tint=dev_params["wb_tint"],
                denoise=dev_params["denoise"],
                sharpen=dev_params["sharpen"],
                iso=iso,
            )
        else:
            dev_master = raw_float
        del raw_float
        gc.collect()

        # 3. Determine angle, crops, and presets
        if recipe.get("angle") is not None:
            base_angle = float(recipe["angle"])
        elif job.get("angle") is not None:
            base_angle = float(job["angle"])
        elif auto_straighten:
            base_angle = detect_horizon_angle(dev_master)
        else:
            base_angle = 0.0

        # Resolve target output directories
        photo_dir = out_dir if flat else (os.path.join(out_dir, slug) if session_layout else out_dir)
        os.makedirs(photo_dir, exist_ok=True)

        if copy_raws and is_raw_file(filepath):
            raw_dir = os.path.join(out_dir, "00_RAW_originales_seleccionadas")
            os.makedirs(raw_dir, exist_ok=True)
            raw_dst = os.path.join(raw_dir, os.path.basename(filepath))
            if not os.path.exists(raw_dst):
                shutil.copy2(filepath, raw_dst)

        # 4. Save "tal cual" clean full-res master if requested
        if include_tal_cual:
            tc_name = f"{slug}_00_tal_cual.jpg"
            tc_dir = os.path.join(out_dir, "00_tal_cual_todas") if session_layout else photo_dir
            tc_path = os.path.join(tc_dir, tc_name)
            if force or not os.path.exists(tc_path):
                save_float_jpeg_or_image(dev_master, tc_path, quality=quality)
            saved_files.append(tc_path)
            contact_entries.append(("00_tal_cual", tc_path))

        # 5. Build crop specifications (supports multi-crop JSON recipes or single CLI crop)
        recipe_crops = recipe.get("crops")
        if isinstance(recipe_crops, list) and recipe_crops:
            crop_specs = recipe_crops
        else:
            default_presets = recipe.get("presets") or job.get("presets")
            parsed_presets = _parse_presets_arg(default_presets, analysis)
            crop_box = recipe.get("crop") or job.get("crop")
            crop_specs = [
                {
                    "name": "",
                    "angle": base_angle,
                    "crop": tuple(crop_box) if crop_box else None,
                    "presets": parsed_presets,
                }
            ]

        for c_idx, cspec in enumerate(crop_specs, 1):
            c_name = str(cspec.get("name") or "").strip()
            c_ang = float(cspec.get("angle", base_angle))
            c_box_raw = cspec.get("crop")
            c_box = tuple(float(v) for v in c_box_raw) if c_box_raw else None
            c_presets = _parse_presets_arg(cspec.get("presets"), analysis)

            cropped = rotate_and_crop_float(dev_master, angle_deg=c_ang, crop_box_norm=c_box)
            for p_idx, pid in enumerate(c_presets, 1):
                if c_name:
                    fname = f"{slug}_{c_name}_{pid}.jpg"
                    cap = f"{c_name} / {pid}"
                else:
                    fname = f"{slug}_v{p_idx}_{pid}.jpg"
                    cap = f"v{p_idx} {pid}"
                out_path = os.path.join(photo_dir, fname)
                if force or not os.path.exists(out_path):
                    graded = apply_preset(cropped, pid, intensity=preset_intensity, iso=iso)
                    save_float_jpeg_or_image(graded, out_path, quality=quality)
                    del graded
                saved_files.append(out_path)
                contact_entries.append((cap, out_path))
            del cropped
            gc.collect()

        # 6. Instagram 1:1 square edition
        if include_insta_1x1:
            insta_preset = recipe.get("insta_preset") or job.get("insta_preset")
            if not insta_preset or insta_preset == "auto":
                insta_preset = analysis["recommended_preset"]
            sq_spec_raw = recipe.get("sq_spec") or job.get("sq_spec")
            sq_spec = tuple(float(v) for v in sq_spec_raw) if sq_spec_raw else None

            insta_dir = os.path.join(out_dir, "00_formato_1x1_instagram") if session_layout else photo_dir
            insta_name = f"{slug}_1x1_{insta_preset}.jpg"
            insta_path = os.path.join(insta_dir, insta_name)
            if force or not os.path.exists(insta_path):
                sq_img = crop_square_1to1_float(dev_master, angle_deg=base_angle, sq_spec=sq_spec)
                sq_graded = apply_preset(sq_img, insta_preset, intensity=preset_intensity, iso=iso)
                save_float_jpeg_or_image(sq_graded, insta_path, quality=quality)
                del sq_img, sq_graded
            saved_files.append(insta_path)
            contact_entries.append((f"1x1 {insta_preset}", insta_path))

        # 7. Contact sheet
        if include_contact_sheet and contact_entries:
            cs_dir = os.path.join(out_dir, "00_hojas_de_contacto") if session_layout else out_dir
            cs_path = os.path.join(cs_dir, f"{slug}_contacto.jpg")
            iso_str = f"ISO {iso}" if iso is not None else "ISO N/A"
            ang_str = f" | ang={base_angle:+.2f} deg" if abs(base_angle) > 1e-3 else ""
            build_contact_sheet(
                contact_entries,
                cs_path,
                title=f"{slug} | {iso_str} | {analysis['scene_type']}{ang_str}",
            )

        del dev_master
        gc.collect()

        return {
            "status": "OK",
            "base": base,
            "iso": iso,
            "angle": base_angle,
            "saved": saved_files,
            "message": f"OK:{slug} (ISO {iso}, ang={base_angle:+.2f}°, {len(saved_files)} JPGs)",
        }
    except Exception as exc:
        return {
            "status": "ERROR",
            "base": base,
            "iso": None,
            "saved": saved_files,
            "message": f"ERROR:{base}:{exc}",
        }


def develop_session(
    inputs: list[str],
    out_dir: str,
    *,
    ids: list[str] | None = None,
    recipe_path: str | None = None,
    presets: list[str] | None = None,
    preset_intensity: float = 1.0,
    insta_preset: str | None = None,
    angle: float | None = None,
    auto_straighten: bool = False,
    crop: tuple[float, float, float, float] | None = None,
    sq_spec: tuple[float, float, float] | None = None,
    auto_develop: bool = True,
    dev_overrides: dict | None = None,
    session_layout: bool = False,
    flat: bool = False,
    include_tal_cual: bool | None = None,
    include_insta_1x1: bool | None = None,
    include_contact_sheet: bool | None = None,
    copy_raws: bool | None = None,
    quality: int = 96,
    workers: int = 3,
    force: bool = True,
    dry_run: bool = False,
    progress_callback: Callable[[int, int, dict], None] | None = None,
) -> list[dict]:
    """
    Develops a batch of photos or an entire curated session at native 24MP float32.
    Optionally loads per-photo settings from a declarative JSON `recipe_path`.
    """
    recipe_map: dict[str, dict] = {}
    recipe_defaults: dict = {}
    if recipe_path:
        with open(recipe_path, "r", encoding="utf-8") as f:
            raw_recipe = json.load(f)
        recipe_defaults = raw_recipe.get("defaults", {}) if isinstance(raw_recipe, dict) else {}
        photos_section = raw_recipe.get("photos", {}) if isinstance(raw_recipe, dict) else {}
        if isinstance(photos_section, dict):
            for k, v in photos_section.items():
                recipe_map[os.path.splitext(k)[0].lower()] = v if isinstance(v, dict) else {}
        if not inputs and raw_recipe.get("source_dir"):
            inputs = [raw_recipe["source_dir"]]
        if not ids and recipe_map:
            ids = list(recipe_map.keys())

    files = resolve_photo_files(inputs, ids=ids)
    if not files:
        return []

    os.makedirs(out_dir, exist_ok=True)
    jobs: list[dict] = []
    for fp in files:
        stem_l = os.path.splitext(os.path.basename(fp))[0].lower()
        per_photo_recipe = dict(recipe_defaults)
        if stem_l in recipe_map:
            per_photo_recipe.update(recipe_map[stem_l])
        else:
            # Also allow shorthand numeric key in recipe JSON (e.g. "5745")
            for rk, rv in recipe_map.items():
                if _stem_matches_id(stem_l, rk):
                    per_photo_recipe.update(rv)
                    break

        jobs.append(
            {
                "filepath": fp,
                "out_dir": os.path.abspath(out_dir),
                "recipe": per_photo_recipe,
                "presets": presets,
                "preset_intensity": preset_intensity,
                "insta_preset": insta_preset,
                "angle": angle,
                "auto_straighten": auto_straighten,
                "crop": crop,
                "sq_spec": sq_spec,
                "auto_develop": auto_develop,
                "dev_overrides": dev_overrides or {},
                "session_layout": session_layout,
                "flat": flat,
                "include_tal_cual": session_layout if include_tal_cual is None else include_tal_cual,
                "include_insta_1x1": session_layout if include_insta_1x1 is None else include_insta_1x1,
                "include_contact_sheet": session_layout if include_contact_sheet is None else include_contact_sheet,
                "copy_raws": session_layout if copy_raws is None else copy_raws,
                "quality": quality,
                "force": force,
                "dry_run": dry_run,
            }
        )

    results: list[dict] = []
    eff_workers = max(1, min(int(workers), len(jobs)))
    if eff_workers == 1:
        for idx, job in enumerate(jobs, 1):
            res = _develop_single_photo_job(job)
            results.append(res)
            if progress_callback:
                progress_callback(idx, len(jobs), res)
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=eff_workers) as pool:
            for idx, res in enumerate(pool.imap_unordered(_develop_single_photo_job, jobs), 1):
                results.append(res)
                if progress_callback:
                    progress_callback(idx, len(jobs), res)
    return results


def generate_session_recipe(
    inputs: list[str],
    *,
    ids: list[str] | None = None,
    out_path: str | None = None,
    auto_straighten: bool = True,
    max_presets: int = 4,
) -> dict:
    """
    Inspects photos (using fast half-size RAW previews for speed), runs scene diagnostics,
    reads EXIF ISO, estimates horizon straightening angles, and builds a human-editable
    JSON session recipe ready for `reveal --recipe`.
    """
    files = resolve_photo_files(inputs, ids=ids)
    source_dir = os.path.dirname(files[0]) if files else (os.path.abspath(inputs[0]) if inputs else "")
    photos_plan: dict[str, dict] = {}

    for fp in files:
        base = os.path.splitext(os.path.basename(fp))[0]
        iso = read_raw_iso(fp)
        if is_raw_file(fp):
            preview = load_raw_16bit(fp, unclipped=True, half_size=True, iso=iso)
        else:
            with Image.open(fp) as im:
                preview, _ = pil_to_float(im.convert("RGB"))

        params = compute_auto_develop_params(preview, iso=iso, with_preset=True)
        analysis = params["analysis"]
        angle = detect_horizon_angle(preview) if auto_straighten else 0.0
        presets = select_scene_presets(analysis, max_presets=max_presets)

        photos_plan[base] = {
            "title": "",
            "iso": iso,
            "scene_type": analysis["scene_type"],
            "exposure_status": analysis["exposure_status"],
            "angle": angle,
            "ev": params["ev"],
            "shadows": params["shadows"],
            "highlights": params["highlights"],
            "wb_temp": params["wb_temp"],
            "denoise": params["denoise"],
            "sharpen": params["sharpen"],
            "presets": presets,
            "insta_preset": analysis["recommended_preset"],
        }

    recipe = {
        "schema_version": "3.0",
        "source_dir": source_dir,
        "defaults": {
            "preset_intensity": 1.0,
        },
        "photos": photos_plan,
    }
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(recipe, f, indent=2, ensure_ascii=False)
    return recipe


# =============================================================================
# SIFT Sub-Pixel Geometry Recovery & Full-Res Re-Development of Existing Crops
# =============================================================================

def detect_preset_from_filename(filename: str, fallback: str | None = None) -> str | None:
    """Detects a basic_image_editor preset ID from an existing developed JPEG filename."""
    stem = os.path.splitext(os.path.basename(filename))[0].lower()
    # Check custom & built-in preset IDs first (longest match wins)
    for pid in sorted(PRESET_DEFINITIONS.keys(), key=len, reverse=True):
        if pid != "none" and pid.lower() in stem:
            return pid
    for alias, pid in sorted(FILENAME_PRESET_ALIASES, key=lambda x: len(x[0]), reverse=True):
        if alias.lower() in stem:
            return pid
    return fallback


def estimate_raw_to_crop_matrix(
    raw_gray: np.ndarray,
    crop_gray: np.ndarray,
    ds: float = 0.25,
) -> tuple[np.ndarray, float, float, int, float] | None:
    """
    Recovers the exact rigid 2x3 affine matrix mapping full-resolution RAW pixels
    to `crop_gray` pixels using SIFT + RANSAC partial affine estimation + NCC verification.
    """
    rh, rw = raw_gray.shape
    ch, cw = crop_gray.shape

    r_s = cv2.resize(raw_gray, (max(32, int(rw * ds)), max(32, int(rh * ds))), interpolation=cv2.INTER_AREA)
    c_s = cv2.resize(crop_gray, (max(32, int(cw * ds)), max(32, int(ch * ds))), interpolation=cv2.INTER_AREA)

    sift = cv2.SIFT_create(nfeatures=6000)
    kp1, des1 = sift.detectAndCompute(r_s, None)
    kp2, des2 = sift.detectAndCompute(c_s, None)
    if des1 is None or des2 is None or len(kp1) < 12 or len(kp2) < 12:
        return None

    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(des1, des2, k=2)
    good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return None

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good]) / ds
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good]) / ds

    M, inliers = cv2.estimateAffinePartial2D(
        pts1,
        pts2,
        method=cv2.RANSAC,
        ransacReprojThreshold=4.0,
        maxIters=4000,
        confidence=0.995,
    )
    if M is None or inliers is None:
        return None
    n_in = int(inliers.sum())
    if n_in < 8:
        return None

    scale = math.hypot(float(M[0, 0]), float(M[0, 1]))
    angle_deg = math.degrees(math.atan2(float(M[1, 0]), float(M[0, 0])))

    # Enforce rigid scale=1.0 when scale is already within 1.2% (native 1:1 sensor crop)
    M_rigid = M.copy().astype(np.float64)
    if abs(scale - 1.0) <= 0.015:
        rad = math.radians(angle_deg)
        c, s = math.cos(rad), math.sin(rad)
        in_mask = inliers.ravel().astype(bool)
        p1_in = pts1[in_mask]
        p2_in = pts2[in_mask]
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        rotated = p1_in @ rot.T
        t = np.median(p2_in - rotated, axis=0)
        M_rigid = np.array([[c, -s, t[0]], [s, c, t[1]]], dtype=np.float64)

    # Verify alignment quality via Normalized Cross-Correlation (NCC)
    M_small = M_rigid.copy()
    M_small[0, 2] *= ds
    M_small[1, 2] *= ds
    warped_s = cv2.warpAffine(
        r_s,
        M_small,
        (c_s.shape[1], c_s.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    a = warped_s.astype(np.float32) - float(warped_s.mean())
    b = c_s.astype(np.float32) - float(c_s.mean())
    ncc = float((a * b).sum() / (math.sqrt(float((a * a).sum() * (b * b).sum())) + 1e-6))
    return M_rigid, scale, angle_deg, n_in, ncc


def _find_matching_raw(filename: str, raw_dir: str) -> str | None:
    """Matches a developed JPEG filename (e.g. DSC05500_01_...) to its original RAW (or master PNG/TIFF) in `raw_dir`."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    prefix = stem.split("_")[0]
    for ext in RAW_EXTENSIONS + (".png", ".tif", ".tiff"):
        for cand_name in (f"{prefix}{ext}", f"{prefix}{ext.upper()}", f"{stem}{ext}", f"{stem}{ext.upper()}"):
            p = os.path.join(raw_dir, cand_name)
            if os.path.exists(p):
                return p
    return None


def _redevelop_raw_group_job(job: dict) -> dict:
    raw_path: str = job["raw_path"]
    files_and_presets: list[tuple[str, str]] = job["items"]
    dry_run: bool = bool(job.get("dry_run", False))
    quality: int = int(job.get("quality", 96))
    min_ncc: float = float(job.get("min_ncc", 0.78))
    base = os.path.splitext(os.path.basename(raw_path))[0]

    try:
        iso = read_raw_iso(raw_path)
        raw_float, iso = load_full_source_float(raw_path, iso=iso)
        raw_gray = np.clip(
            (0.299 * raw_float[..., 0] + 0.587 * raw_float[..., 1] + 0.114 * raw_float[..., 2]) * 255.0,
            0,
            255,
        ).astype(np.uint8)

        alignments: list[tuple[str, str, np.ndarray, tuple[int, int], float, float]] = []
        logs: list[str] = []
        for jpg_path, preset_id in files_and_presets:
            crop_gray = cv2.imread(jpg_path, cv2.IMREAD_GRAYSCALE)
            if crop_gray is None:
                return {"status": "ERROR", "base": base, "message": f"UNREADABLE:{jpg_path}"}
            ch, cw = crop_gray.shape[:2]
            res = estimate_raw_to_crop_matrix(raw_gray, crop_gray, ds=0.25)
            if res is None or res[4] < min_ncc + 0.04:
                res = estimate_raw_to_crop_matrix(raw_gray, crop_gray, ds=0.40)
            if res is None or res[4] < min_ncc:
                ncc_v = res[4] if res else 0.0
                return {
                    "status": "ALIGN_FAIL",
                    "base": base,
                    "message": f"ALIGN_FAIL:{os.path.basename(jpg_path)} ({cw}x{ch}, ncc={ncc_v:.3f})",
                }
            M_rigid, _sc, ang, n_in, ncc = res
            alignments.append((jpg_path, preset_id, M_rigid, (cw, ch), ang, ncc))
            logs.append(f"{os.path.basename(jpg_path)}[{cw}x{ch},ang={ang:+.2f},in={n_in},ncc={ncc:.3f},{preset_id}]")

        del raw_gray
        if dry_run:
            del raw_float
            gc.collect()
            return {
                "status": "DRY_OK",
                "base": base,
                "count": len(alignments),
                "message": f"DRY_OK:{base} (ISO {iso}, {len(alignments)} JPGs): " + "; ".join(logs),
            }

        # Denoise master ONCE at native 24MP float32 before warping & grading every crop
        dev_params = compute_auto_develop_params(raw_float, iso=iso, with_preset=True)
        master = develop_base_image(
            raw_float,
            ev=dev_params["ev"],
            shadows=dev_params["shadows"],
            highlights=dev_params["highlights"],
            wb_temp=dev_params["wb_temp"],
            denoise=dev_params["denoise"],
            sharpen=0.0,
            iso=iso,
        )
        del raw_float
        gc.collect()

        saved = 0
        for jpg_path, preset_id, M_rigid, (cw, ch), _ang, _ncc in alignments:
            warped = np.clip(
                cv2.warpAffine(master, M_rigid, (cw, ch), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101),
                0.0,
                1.0,
            ).astype(np.float32)
            out = apply_preset(warped, preset_id, intensity=1.0, iso=iso)
            save_float_jpeg_or_image(out, jpg_path, quality=quality)
            del warped, out
            saved += 1

        del master
        gc.collect()
        return {
            "status": "OK",
            "base": base,
            "count": saved,
            "message": f"OK:{base} (ISO {iso}, re-developed {saved} JPGs at full 24MP float32)",
        }
    except Exception as exc:
        return {"status": "ERROR", "base": base, "message": f"ERROR:{base}:{exc}"}


def redevelop_crops_from_raw(
    crop_dirs_or_files: list[str],
    raw_dir: str,
    *,
    fallback_preset: str | None = None,
    quality: int = 96,
    min_ncc: float = 0.78,
    workers: int = 2,
    dry_run: bool = False,
    progress_callback: Callable[[int, int, dict], None] | None = None,
) -> list[dict]:
    """
    Recovers exact sub-pixel crop & rotation geometry from existing developed JPEGs
    against their source RAWs in `raw_dir` (via SIFT + RANSAC + NCC) and re-renders
    them in place at native 24MP float32.
    """
    jpgs: list[str] = []
    for item in crop_dirs_or_files:
        p = os.path.expanduser(item)
        if os.path.isdir(p):
            for dp, _, fns in os.walk(p):
                for fn in sorted(fns):
                    if fn.lower().endswith((".jpg", ".jpeg")) and "(Copy)" not in fn:
                        jpgs.append(os.path.join(dp, fn))
        elif os.path.isfile(p) and p.lower().endswith((".jpg", ".jpeg")):
            jpgs.append(p)

    grouped: dict[str, list[tuple[str, str]]] = {}
    skipped: list[dict] = []
    for jp in sorted(set(os.path.abspath(j) for j in jpgs)):
        raw_p = _find_matching_raw(jp, os.path.abspath(os.path.expanduser(raw_dir)))
        if not raw_p:
            skipped.append({"status": "MISSING_RAW", "base": os.path.basename(jp), "message": f"MISSING_RAW:{jp}"})
            continue
        pid = detect_preset_from_filename(jp, fallback=fallback_preset)
        if not pid:
            skipped.append({"status": "UNKNOWN_PRESET", "base": os.path.basename(jp), "message": f"UNKNOWN_PRESET:{jp}"})
            continue
        grouped.setdefault(raw_p, []).append((jp, pid))

    jobs = [
        {
            "raw_path": rp,
            "items": items,
            "dry_run": dry_run,
            "quality": quality,
            "min_ncc": min_ncc,
        }
        for rp, items in sorted(grouped.items())
    ]

    results: list[dict] = list(skipped)
    eff_workers = max(1, min(int(workers), len(jobs))) if jobs else 1
    if eff_workers == 1:
        for idx, job in enumerate(jobs, 1):
            res = _redevelop_raw_group_job(job)
            results.append(res)
            if progress_callback:
                progress_callback(idx, len(jobs), res)
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=eff_workers) as pool:
            for idx, res in enumerate(pool.imap_unordered(_redevelop_raw_group_job, jobs), 1):
                results.append(res)
                if progress_callback:
                    progress_callback(idx, len(jobs), res)
    return results
