"""
Basic Image Editor - 100% Local AI Context-Aware Inpainting / Object Removal (LaMa ONNX)
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

from __future__ import annotations

import logging
import os
import threading
import urllib.request
from typing import Any, Callable

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None

logger = logging.getLogger(__name__)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODELS_DIR = os.path.join(REPO_ROOT, "models")

LAMA_MODEL_FILENAME = "lama_fp32.onnx"
LAMA_MODEL_URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"
LAMA_INPUT_SIZE = 512

_SESSION_LOCK = threading.Lock()
_DOWNLOAD_LOCK = threading.Lock()
_CACHED_SESSIONS: dict[str, Any] = {}


def resolve_lama_model_path(models_dir: str = MODELS_DIR) -> str:
    """Returns the canonical local path for `models/lama_fp32.onnx`."""
    return os.path.join(models_dir, LAMA_MODEL_FILENAME)


def is_lama_model_available(models_dir: str = MODELS_DIR) -> bool:
    path = resolve_lama_model_path(models_dir=models_dir)
    return os.path.exists(path) and os.path.getsize(path) > 1024 * 1024


def ensure_lama_downloaded(
    models_dir: str = MODELS_DIR,
    progress_callback: Callable[[int, int], None] | None = None,
) -> str:
    """
    Ensures `models/lama_fp32.onnx` exists locally.
    Downloads atomically via a `.part` temporary file from Hugging Face (`Carve/LaMa-ONNX`)
    reporting `(downloaded_bytes, total_bytes)` while streaming.
    """
    model_path = resolve_lama_model_path(models_dir=models_dir)
    if os.path.exists(model_path) and os.path.getsize(model_path) > 0:
        return model_path

    with _DOWNLOAD_LOCK:
        if os.path.exists(model_path) and os.path.getsize(model_path) > 0:
            return model_path

        os.makedirs(models_dir, exist_ok=True)
        part_path = f"{model_path}.part"
        logger.info(f"Downloading local LaMa ONNX inpainting model from {LAMA_MODEL_URL} ...")

        req = urllib.request.Request(
            LAMA_MODEL_URL,
            headers={"User-Agent": "BasicImageEditor/3.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, open(part_path, "wb") as out_f:
                total_header = resp.headers.get("Content-Length")
                total_bytes = int(total_header) if total_header and total_header.isdigit() else 0
                downloaded = 0
                chunk_size = 1024 * 1024  # 1 MB chunks
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    if progress_callback is not None:
                        progress_callback(downloaded, total_bytes)
            os.replace(part_path, model_path)
            logger.info(f"Downloaded LaMa ONNX model to: {model_path}")
            return model_path
        except Exception:
            if os.path.exists(part_path):
                try:
                    os.remove(part_path)
                except OSError:
                    pass
            raise


def get_lama_session(
    models_dir: str = MODELS_DIR,
    auto_download: bool = True,
    download_progress_callback: Callable[[int, int], None] | None = None,
):
    """Loads and caches a thread-safe ONNX Runtime InferenceSession for LaMa."""
    if ort is None:
        raise RuntimeError("onnxruntime is not installed.")

    model_path = (
        ensure_lama_downloaded(models_dir=models_dir, progress_callback=download_progress_callback)
        if auto_download
        else resolve_lama_model_path(models_dir=models_dir)
    )
    if not os.path.exists(model_path) or os.path.getsize(model_path) <= 0:
        raise FileNotFoundError(f"LaMa ONNX model not found at: {model_path}")

    with _SESSION_LOCK:
        session = _CACHED_SESSIONS.get(model_path)
        if session is None:
            opts = ort.SessionOptions()
            cpu_count = os.cpu_count() or 4
            opts.intra_op_num_threads = max(1, min(6, cpu_count // 2 or 1))
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            available = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
            if not providers:
                providers = ["CPUExecutionProvider"]

            logger.info(f"Loading LaMa ONNX session from {model_path} with providers={providers}")
            session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
            _CACHED_SESSIONS[model_path] = session
        return session


def rasterize_normalized_strokes(
    width: int,
    height: int,
    strokes: list[dict[str, Any]],
) -> np.ndarray:
    """
    Rasterizes a resolution-independent list of normalized erase strokes/rectangles into
    a `uint8` binary mask (`H × W`, values `0` or `255`).

    Supported stroke dicts:
    - Brush stroke: `{"kind": "brush", "points": [[xn, yn], ...], "radius_norm": float}`
    - Rectangle:    `{"kind": "rect", "box_norm": [x0n, y0n, x1n, y1n]}`
    """
    h = max(1, int(height))
    w = max(1, int(width))
    mask = np.zeros((h, w), dtype=np.uint8)
    min_dim = float(min(w, h))

    for stroke in strokes or []:
        if not isinstance(stroke, dict):
            continue
        kind = str(stroke.get("kind") or "brush").lower()
        if kind == "rect":
            box = stroke.get("box_norm")
            if box and len(box) == 4:
                x0 = int(round(np.clip(float(box[0]), 0.0, 1.0) * w))
                y0 = int(round(np.clip(float(box[1]), 0.0, 1.0) * h))
                x1 = int(round(np.clip(float(box[2]), 0.0, 1.0) * w))
                y1 = int(round(np.clip(float(box[3]), 0.0, 1.0) * h))
                x0, x1 = min(x0, x1), max(x0, x1)
                y0, y1 = min(y0, y1), max(y0, y1)
                if x1 > x0 and y1 > y0:
                    cv2.rectangle(mask, (x0, y0), (x1, y1), 255, thickness=-1)
        else:
            pts_norm = stroke.get("points") or []
            if not pts_norm:
                continue
            radius_norm = float(stroke.get("radius_norm", 0.02))
            radius_px = max(2, int(round(radius_norm * min_dim)))
            pts_px = [
                (
                    int(round(np.clip(float(p[0]), 0.0, 1.0) * (w - 1))),
                    int(round(np.clip(float(p[1]), 0.0, 1.0) * (h - 1))),
                )
                for p in pts_norm
                if len(p) >= 2
            ]
            if len(pts_px) == 1:
                cv2.circle(mask, pts_px[0], radius_px, 255, thickness=-1, lineType=cv2.LINE_AA)
            elif len(pts_px) >= 2:
                for p_a, p_b in zip(pts_px[:-1], pts_px[1:]):
                    cv2.line(mask, p_a, p_b, 255, thickness=radius_px * 2, lineType=cv2.LINE_AA)
                    cv2.circle(mask, p_b, radius_px, 255, thickness=-1, lineType=cv2.LINE_AA)
                cv2.circle(mask, pts_px[0], radius_px, 255, thickness=-1, lineType=cv2.LINE_AA)

    return np.where(mask > 0, 255, 0).astype(np.uint8)


def _compute_context_rois(mask_u8: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    Groups masked pixels into one or more generous square context ROIs `(x0, y0, x1, y1)`.
    Separate distant objects get independent ROIs so LaMa runs at maximum spatial resolution
    for each object while keeping 100% of unmasked pixels untouched at native 24MP sharpness.
    """
    h, w = mask_u8.shape[:2]
    binary = (mask_u8 > 0).astype(np.uint8)
    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    raw_rois: list[list[int]] = []
    for idx in range(1, num_labels):
        bx = int(stats[idx, cv2.CC_STAT_LEFT])
        by = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if bw <= 0 or bh <= 0:
            continue

        # Target square side >= 2.8x object size (at least 256 px when image allows) for rich context
        obj_max = max(bw, bh)
        side = max(int(round(obj_max * 2.8)), min(max(w, h), 320))
        side = min(side, max(w, h))

        cx = bx + bw // 2
        cy = by + bh // 2
        half = side // 2
        x0 = max(0, cx - half)
        y0 = max(0, cy - half)
        x1 = min(w, x0 + side)
        y1 = min(h, y0 + side)
        # Re-balance if clamped against right/bottom edges
        x0 = max(0, x1 - side)
        y0 = max(0, y1 - side)
        raw_rois.append([x0, y0, x1, y1])

    if not raw_rois:
        return []

    # Merge overlapping ROIs cleanly
    merged = True
    while merged and len(raw_rois) > 1:
        merged = False
        next_rois: list[list[int]] = []
        used = [False] * len(raw_rois)
        for i in range(len(raw_rois)):
            if used[i]:
                continue
            ax0, ay0, ax1, ay1 = raw_rois[i]
            for j in range(i + 1, len(raw_rois)):
                if used[j]:
                    continue
                bx0, by0, bx1, by1 = raw_rois[j]
                if not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0):
                    ax0 = min(ax0, bx0)
                    ay0 = min(ay0, by0)
                    ax1 = max(ax1, bx1)
                    ay1 = max(ay1, by1)
                    used[j] = True
                    merged = True
            used[i] = True
            next_rois.append([ax0, ay0, ax1, ay1])
        raw_rois = next_rois

    return [(r[0], r[1], r[2], r[3]) for r in raw_rois]


def _run_lama_on_roi(session, roi_rgb_float: np.ndarray, roi_mask_u8: np.ndarray) -> np.ndarray:
    """Runs `lama_fp32.onnx` on a single RGB float32 [0,1] ROI and returns RGB float32 [0,1]."""
    rh, rw = roi_rgb_float.shape[:2]
    interp_down = cv2.INTER_AREA if (rw > LAMA_INPUT_SIZE or rh > LAMA_INPUT_SIZE) else cv2.INTER_CUBIC

    img_512 = cv2.resize(roi_rgb_float, (LAMA_INPUT_SIZE, LAMA_INPUT_SIZE), interpolation=interp_down)
    img_512 = np.clip(img_512, 0.0, 1.0).astype(np.float32)

    mask_512 = cv2.resize(roi_mask_u8, (LAMA_INPUT_SIZE, LAMA_INPUT_SIZE), interpolation=cv2.INTER_NEAREST)
    mask_512_f = (mask_512 > 127).astype(np.float32)

    # NCHW tensors: image [1, 3, 512, 512], mask [1, 1, 512, 512]
    img_tensor = np.transpose(img_512, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
    mask_tensor = mask_512_f[np.newaxis, np.newaxis, ...].astype(np.float32)

    input_names = [inp.name for inp in session.get_inputs()]
    img_key = next((n for n in input_names if "img" in n.lower() or "image" in n.lower()), input_names[0])
    mask_key = next((n for n in input_names if "mask" in n.lower()), input_names[1])

    with _SESSION_LOCK:
        outputs = session.run(None, {img_key: img_tensor, mask_key: mask_tensor})

    out = np.asarray(outputs[0], dtype=np.float32)
    if out.ndim == 4:
        out = out[0]
    if out.shape[0] == 3 and out.shape[-1] != 3:
        out = np.transpose(out, (1, 2, 0))

    # Handle both [0, 255] and [0, 1] LaMa ONNX export conventions transparently
    if float(np.max(out)) > 2.0:
        out = out / 255.0
    out = np.clip(out, 0.0, 1.0).astype(np.float32)

    if out.shape[0] != rh or out.shape[1] != rw:
        out = cv2.resize(out, (rw, rh), interpolation=cv2.INTER_LANCZOS4)
        out = np.clip(out, 0.0, 1.0).astype(np.float32)
    return out


def _inpaint_roi_opencv_fallback(roi_rgb_float: np.ndarray, roi_mask_u8: np.ndarray) -> np.ndarray:
    """Offline context-aware fallback blending OpenCV Telea & Navier-Stokes inpainting."""
    roi_u8 = np.clip(roi_rgb_float * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    roi_bgr = cv2.cvtColor(roi_u8, cv2.COLOR_RGB2BGR)
    radius = max(3, min(15, int(round(min(roi_rgb_float.shape[:2]) * 0.025))))
    res_telea = cv2.inpaint(roi_bgr, roi_mask_u8, inpaintRadius=radius, flags=cv2.INPAINT_TELEA)
    res_ns = cv2.inpaint(roi_bgr, roi_mask_u8, inpaintRadius=radius, flags=cv2.INPAINT_NS)
    blended_bgr = cv2.addWeighted(res_telea, 0.55, res_ns, 0.45, 0.0)
    blended_rgb = cv2.cvtColor(blended_bgr, cv2.COLOR_BGR2RGB)
    return blended_rgb.astype(np.float32) * (1.0 / 255.0)


def _feather_blend_roi(
    original_roi: np.ndarray,
    inpainted_roi: np.ndarray,
    mask_u8: np.ndarray,
) -> np.ndarray:
    """
    Seamlessly blends `inpainted_roi` into `original_roi` strictly within the dilated
    mask + soft feathered transition ring, preserving 100% of unmasked native pixels.
    """
    rh, rw = original_roi.shape[:2]
    dilate_px = max(2, min(9, int(round(min(rh, rw) * 0.008))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
    dilated = cv2.dilate(mask_u8, kernel, iterations=1)

    feather_sigma = max(1.5, min(10.0, min(rh, rw) * 0.01))
    alpha = cv2.GaussianBlur(dilated.astype(np.float32) * (1.0 / 255.0), (0, 0), sigmaX=feather_sigma)
    # Guarantee full opacity inside the core original mask so no ghost of the removed object remains
    core = (mask_u8 > 127).astype(np.float32)
    alpha = np.maximum(alpha, core)
    alpha = np.clip(alpha, 0.0, 1.0)[..., np.newaxis]

    blended = inpainted_roi * alpha + original_roi * (1.0 - alpha)
    return np.clip(blended, 0.0, 1.0).astype(np.float32)


def inpaint_rgb_float(
    rgb_float: np.ndarray,
    mask_u8: np.ndarray,
    models_dir: str = MODELS_DIR,
    auto_download: bool = True,
    progress_callback: Callable[[int, str], None] | None = None,
) -> tuple[np.ndarray, str]:
    """
    Performs 100% local context-aware AI object removal & fill on an RGB `float32` `[0, 1]` image.

    Returns `(inpainted_rgb_float, engine_used)` where `engine_used` is:
    - `"lama_onnx"` when executed with local `models/lama_fp32.onnx` via ONNX Runtime
    - `"opencv_fallback"` when offline / ONNX unavailable
    - `"noop"` when mask is empty
    """
    if rgb_float is None or mask_u8 is None:
        return rgb_float, "noop"
    if not np.any(mask_u8 > 0):
        return rgb_float.copy(), "noop"

    def _report(pct: int, msg: str) -> None:
        if progress_callback is not None:
            try:
                progress_callback(int(pct), str(msg))
            except Exception:
                pass

    rois = _compute_context_rois(mask_u8)
    if not rois:
        return rgb_float.copy(), "noop"

    session = None
    engine_used = "lama_onnx"

    def _on_dl_progress(done: int, total: int) -> None:
        if total > 0:
            pct = 5 + int((done * 45) // total)
            mb_d = done / (1024 * 1024)
            mb_t = total / (1024 * 1024)
            _report(pct, f"Descargando modelo LaMa IA local ({mb_d:.0f}/{mb_t:.0f} MB)...")
        else:
            mb_d = done / (1024 * 1024)
            _report(20, f"Descargando modelo LaMa IA local ({mb_d:.0f} MB)...")

    try:
        if is_lama_model_available(models_dir=models_dir):
            _report(15, "Cargando motor LaMa ONNX local...")
        else:
            _report(5, "Preparando descarga de LaMa IA local (~198 MB, solo la primera vez)...")
        session = get_lama_session(
            models_dir=models_dir,
            auto_download=auto_download,
            download_progress_callback=_on_dl_progress,
        )
    except Exception as exc:
        logger.warning(f"LaMa ONNX unavailable ({exc}); falling back to local OpenCV context inpainting.")
        engine_used = "opencv_fallback"

    out = np.clip(rgb_float, 0.0, 1.0).astype(np.float32).copy()
    total_rois = len(rois)

    for idx, (x0, y0, x1, y1) in enumerate(rois):
        base_pct = 55 + int((idx * 40) // max(1, total_rois))
        label_engine = "LaMa IA local" if engine_used == "lama_onnx" else "relleno contextual local"
        _report(base_pct, f"Rellenando zona {idx + 1}/{total_rois} con {label_engine}...")

        roi_img = out[y0:y1, x0:x1]
        roi_mask = mask_u8[y0:y1, x0:x1]
        # Dilate input mask slightly so object fringes/shadows are also reconstructed cleanly
        pad_px = max(2, min(7, int(round(min(roi_img.shape[:2]) * 0.008))))
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_px * 2 + 1, pad_px * 2 + 1))
        roi_mask_dil = cv2.dilate(roi_mask, dil_k, iterations=1)

        if session is not None:
            inpainted_roi = _run_lama_on_roi(session, roi_img, roi_mask_dil)
        else:
            inpainted_roi = _inpaint_roi_opencv_fallback(roi_img, roi_mask_dil)

        out[y0:y1, x0:x1] = _feather_blend_roi(roi_img, inpainted_roi, roi_mask_dil)

    _report(100, "Relleno IA completado")
    return out, engine_used
