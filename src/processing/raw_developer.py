"""
Basic Image Editor - RAW 16-bit Developer & High-Definition Pipeline (v3.0 Pure Float32 24MP)
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

import io
import os
import logging
import cv2
import numpy as np
from PIL import Image

try:
    import rawpy
except ImportError:  # pragma: no cover
    rawpy = None

logger = logging.getLogger(__name__)

RAW_EXTENSIONS = (
    ".arw",
    ".cr2",
    ".cr3",
    ".nef",
    ".dng",
    ".raf",
    ".orf",
    ".rw2",
    ".pef",
    ".srw",
)

_X65536 = np.linspace(0.0, 1.0, 65536, dtype=np.float32)


def is_raw_file(filepath: str) -> bool:
    """Returns True if filepath has a supported digital camera RAW extension."""
    if not filepath:
        return False
    ext = os.path.splitext(filepath)[1].lower()
    return ext in RAW_EXTENSIONS


def read_raw_iso(filepath: str) -> int | None:
    """
    Reads EXIF ISO speed from a camera RAW file (embedded JPEG thumbnail EXIF)
    or standard image (JPEG/TIFF EXIF). Returns an int ISO or None if unavailable.
    """
    if not filepath or not os.path.exists(filepath):
        return None
    try:
        if is_raw_file(filepath) and rawpy is not None:
            with rawpy.imread(filepath) as raw:
                thumb = raw.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    tim = Image.open(io.BytesIO(thumb.data))
                    ex = tim.getexif()
                    ifd = ex.get_ifd(0x8769) if hasattr(ex, "get_ifd") else {}
                    iso = ifd.get(34855, None)
                    return int(iso) if iso is not None else None
        else:
            with Image.open(filepath) as im:
                ex = im.getexif()
                if ex:
                    ifd = ex.get_ifd(0x8769) if hasattr(ex, "get_ifd") else {}
                    iso = ifd.get(34855, ex.get(34855, None))
                    return int(iso) if iso is not None else None
    except Exception:
        return None
    return None


def pil_to_float(pil_img: Image.Image) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Converts a PIL Image into an RGB float32 array in [0, 1] and an optional alpha channel.
    """
    if pil_img.mode == "RGBA":
        arr = np.asarray(pil_img, dtype=np.uint8)
        rgb_f = arr[..., :3].astype(np.float32) * (1.0 / 255.0)
        alpha_f = arr[..., 3].astype(np.float32) * (1.0 / 255.0)
        return rgb_f, alpha_f
    rgb = pil_img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8).astype(np.float32) * (1.0 / 255.0)
    return arr, None


def float_to_pil(img_float: np.ndarray, alpha: np.ndarray | None = None) -> Image.Image:
    """
    Converts an RGB float32 array in [0, 1] back to an RGBA PIL Image using fast cv2 conversion.
    """
    rgb_u8 = np.clip(img_float * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    if alpha is not None and alpha.shape[:2] == rgb_u8.shape[:2]:
        alpha_u8 = np.clip(alpha * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        rgba = np.dstack([rgb_u8, alpha_u8])
        return Image.fromarray(rgba, mode="RGBA")
    rgba = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2RGBA)
    return Image.fromarray(rgba, mode="RGBA")


def _expand_lut_to_16bit(lut_float: np.ndarray) -> np.ndarray:
    """Smoothly expands any 1D float32 LUT to 65,536 entries for zero-banding 16-bit evaluation."""
    lut_f = np.asarray(lut_float, dtype=np.float32)
    if lut_f.shape[0] == 65536:
        return np.clip(lut_f, 0.0, 1.0)
    src_x = np.linspace(0.0, 1.0, lut_f.shape[0], dtype=np.float32)
    return np.clip(np.interp(_X65536, src_x, lut_f), 0.0, 1.0).astype(np.float32)


def apply_lut_curve_float(img_float: np.ndarray, lut_float: np.ndarray) -> np.ndarray:
    """
    Applies a 1D tone curve to a float32 array [0, 1] at full 16-bit (65,536-level)
    tonal precision — zero 8-bit quantization and zero shadow banding.
    """
    lut16 = _expand_lut_to_16bit(lut_float)
    u16 = (np.clip(img_float, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
    return lut16[u16]


def build_gamma_s_curve_lut(
    gamma: float = 1.0,
    gain: float = 1.0,
    s_contrast: float = 0.0,
    highlight_rolloff: float = 0.0,
    n_entries: int = 256,
) -> np.ndarray:
    """
    Builds a float32 [0, 1] tone curve combining gamma, exposure gain,
    filmic S-curve contrast, and soft-knee highlight rolloff in a single pass.
    """
    x = np.linspace(0.0, 1.0, n_entries, dtype=np.float32)
    if abs(gamma - 1.0) > 1e-4:
        x = np.power(x, gamma)
    if abs(gain - 1.0) > 1e-4:
        x = x * gain
    x = np.clip(x, 0.0, 1.2)

    if highlight_rolloff > 0.0:
        knee = 0.78
        above = np.maximum(0.0, x - knee)
        compressed = knee + above / (
            1.0 + highlight_rolloff * 3.5 * (above / (1.0 - knee + 1e-5))
        )
        x = np.where(x > knee, compressed, x)

    x = np.clip(x, 0.0, 1.0)
    if abs(s_contrast) > 1e-4:
        x = x - s_contrast * 0.22 * np.sin(2.0 * np.pi * x)

    return np.clip(x, 0.0, 1.0).astype(np.float32)


def load_raw_16bit(
    filepath: str,
    unclipped: bool = True,
    wb_gains: tuple[float, float] = (1.0, 1.0),
    half_size: bool = True,
    iso: int | None = None,
) -> np.ndarray:
    """
    Loads a camera RAW file (.ARW, .CR2, .NEF, .DNG, etc.) in 16-bit precision
    with AHD demosaicing and ISO-adaptive FBDD (Off for ISO <= 800, Light for ISO >= 1000)
    without automatic histogram clipping, returning a float32 RGB array in [0, 1].
    Pass `half_size=False` for full native 24MP+ export resolution.
    """
    if rawpy is None:
        raise RuntimeError("rawpy is not installed; cannot decode RAW file.")

    if iso is None:
        iso = read_raw_iso(filepath)

    with rawpy.imread(filepath) as raw:
        hl_mode = (
            rawpy.HighlightMode.Blend
            if unclipped
            else rawpy.HighlightMode.Clip
        )
        pp_kwargs = {
            "use_camera_wb": True,
            "no_auto_bright": True,
            "output_bps": 16,
            "half_size": half_size,
            "highlight_mode": hl_mode,
        }
        if hasattr(rawpy, "DemosaicAlgorithm"):
            pp_kwargs["demosaic_algorithm"] = rawpy.DemosaicAlgorithm.AHD
        if hasattr(rawpy, "FBDDNoiseReductionMode"):
            pp_kwargs["fbdd_noise_reduction"] = (
                rawpy.FBDDNoiseReductionMode.Light
                if (iso is not None and iso >= 1000)
                else rawpy.FBDDNoiseReductionMode.Off
            )
        rgb16 = raw.postprocess(**pp_kwargs)

    img = rgb16.astype(np.float32) * (1.0 / 65535.0)
    r_gain, b_gain = wb_gains
    if r_gain != 1.0 or b_gain != 1.0:
        img[..., 0] *= r_gain
        img[..., 2] *= b_gain

    # Normalize unclipped 16-bit RAW exposure against the 99.85th percentile of max(R,G,B)
    # with a soft highlight shoulder roll-off (matches studio v3.0 pipeline; avoids flat dark RAWs)
    subsample = img[::4, ::4, :]
    if unclipped:
        max_rgb = np.max(subsample, axis=2)
        p998 = float(np.percentile(max_rgb, 99.85))
        if p998 > 1e-4:
            scale = min(4.0, 0.92 / p998)
            img *= scale
        over = np.maximum(0.0, img - 0.82)
        img = np.where(img > 0.82, 0.82 + 0.18 * np.tanh(over * (1.0 / 0.18)), img)
    else:
        peak = float(np.percentile(subsample, 99.95))
        if peak > 1.0:
            img *= 1.0 / peak
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def protect_gamut_and_highlights(
    img_float: np.ndarray,
    red_tame: float = 0.16,
    highlight_rolloff: float = 0.14,
) -> np.ndarray:
    """
    Prevents channel clipping in intense reds/neons and compresses harsh highlights
    using a smooth 16-bit soft-knee curve so internal texture is preserved.
    """
    out = img_float
    if red_tame > 0.0:
        out = out.copy()
        r, g, b = out[..., 0], out[..., 1], out[..., 2]
        max_gb = np.maximum(g, b)
        excess_r = np.maximum(0.0, r - max_gb)
        high_r = np.clip((r - 0.65) * (1.0 / 0.35), 0.0, 1.0)
        tame_mask = excess_r * high_r * red_tame
        out[..., 0] = r - tame_mask * 0.65
        out[..., 1] = g + tame_mask * 0.20

    if highlight_rolloff > 0.0:
        lut = build_gamma_s_curve_lut(highlight_rolloff=highlight_rolloff, n_entries=65536)
        out = apply_lut_curve_float(out, lut)

    return np.clip(out, 0.0, 1.0)


def guided_filter_gray(I: np.ndarray, p: np.ndarray, r: int = 6, eps: float = 0.003) -> np.ndarray:
    """Fast O(N) edge-preserving guided filter in pure 32-bit float at native resolution."""
    ksize = (2 * r + 1, 2 * r + 1)
    mean_I = cv2.boxFilter(I, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize)
    corr_Ip = cv2.boxFilter(I * p, cv2.CV_32F, ksize)
    var_I = cv2.boxFilter(I * I, cv2.CV_32F, ksize) - mean_I * mean_I
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    return cv2.boxFilter(a, cv2.CV_32F, ksize) * I + cv2.boxFilter(b, cv2.CV_32F, ksize)


def denoise_ultra_clean(
    img_float: np.ndarray,
    chroma_strength: float = 12.0,
    luma_strength: float = 3.5,
    iso: int | None = None,
    nlm_h: float | None = None,
) -> np.ndarray:
    """
    v3.0 Full-resolution 32-bit float noise reduction (zero resolution loss & zero 8-bit banding):
    - Pure float32 YCbCr guided chroma denoising (preserves razor-sharp color edges).
    - Full-resolution 1:1 perceptual sqrt-gamma residual NLM luminance denoising (NEVER
      downsamples luminance to half resolution, NEVER quantizes the 16-bit image to 8-bit).
    - ISO-adaptive: at ISO <= 400 skips luma blur for clean chroma-only polish unless the
      user explicitly pushes heavy manual luma denoising.
    """
    if chroma_strength <= 0.0 and luma_strength <= 0.0:
        return np.clip(img_float, 0.0, 1.0)

    src = np.clip(img_float, 0.0, 1.0).astype(np.float32)
    h, w, _ = src.shape
    r = src[..., 0]
    g = src[..., 1]
    b = src[..., 2]
    Y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    Cb = (b - Y) * (1.0 / 1.8556)
    Cr = (r - Y) * (1.0 / 1.5748)

    # 1. Edge-preserving float32 chroma denoise guided by full-resolution Y
    if chroma_strength > 0.0:
        if iso is not None:
            if iso <= 200:
                c_r, c_eps, c_passes = 3, 0.002, 1
            elif iso <= 640:
                c_r, c_eps, c_passes = 5, 0.003, 1
            elif iso <= 1600:
                c_r, c_eps, c_passes = 8, 0.004, 1
            else:
                c_r, c_eps, c_passes = 11, 0.005, 2
            # Scale radius gently with manual chroma_strength slider (nominal ~12)
            c_scale = float(np.clip(chroma_strength / 12.0, 0.4, 1.4))
            c_r = max(2, int(round(c_r * c_scale)))
        else:
            if chroma_strength <= 6.0:
                c_r, c_eps, c_passes = 3, 0.002, 1
            elif chroma_strength <= 12.0:
                c_r, c_eps, c_passes = 5, 0.003, 1
            elif chroma_strength <= 20.0:
                c_r, c_eps, c_passes = 8, 0.004, 1
            else:
                c_r, c_eps, c_passes = 10, 0.0045, 2

        sig = max(1.0, c_r * 0.45)
        Cb_clean = guided_filter_gray(Y, cv2.GaussianBlur(Cb, (0, 0), sig), r=c_r, eps=c_eps)
        Cr_clean = guided_filter_gray(Y, cv2.GaussianBlur(Cr, (0, 0), sig), r=c_r, eps=c_eps)
        if c_passes >= 2:
            Cb_clean = guided_filter_gray(Y, cv2.GaussianBlur(Cb_clean, (0, 0), 2.5), r=c_r + 3, eps=c_eps * 1.2)
            Cr_clean = guided_filter_gray(Y, cv2.GaussianBlur(Cr_clean, (0, 0), 2.5), r=c_r + 3, eps=c_eps * 1.2)
    else:
        Cb_clean, Cr_clean = Cb, Cr

    # 2. Full-resolution perceptual-gamma residual NLM luminance denoise
    h_nlm, blend = 0.0, 0.0
    if luma_strength > 0.0:
        strength_scale = float(np.clip(luma_strength / 3.5, 0.25, 1.35))
        if iso is not None:
            if iso <= 400:
                # Zero luma blur at low ISO unless the user explicitly cranks heavy manual denoise
                if luma_strength > 3.0:
                    h_nlm = 2.6
                    blend = float(np.clip((luma_strength - 3.0) * 0.22, 0.0, 0.40))
            elif iso <= 800:
                h_nlm, blend = 3.5, min(0.60, 0.45 * strength_scale)
            elif iso <= 1600:
                h_nlm, blend = 5.2, min(0.78, 0.65 * strength_scale)
            elif iso <= 2500:
                h_nlm, blend = 6.8, min(0.86, 0.78 * strength_scale)
            else:
                h_nlm, blend = 8.0, min(0.90, 0.85 * strength_scale)
        else:
            h_nlm = float(nlm_h) if nlm_h is not None else float(np.clip(luma_strength * 1.15, 2.2, 7.5))
            blend = float(np.clip(luma_strength / 5.5, 0.25, 0.82))

    if h_nlm > 0.0 and blend > 0.0 and min(h, w) >= 7:
        search_win = 15 if max(h, w) > 1800 else 11
        Y_gamma = np.sqrt(np.clip(Y, 0.0, 1.0))
        Y_u8 = (Y_gamma * 255.0 + 0.5).astype(np.uint8)
        Y_nlm_u8 = cv2.fastNlMeansDenoising(
            Y_u8,
            None,
            h=float(h_nlm),
            templateWindowSize=5,
            searchWindowSize=search_win,
        )
        delta_g = (Y_nlm_u8.astype(np.float32) - Y_u8.astype(np.float32)) * (1.0 / 255.0)
        Y_clean = np.square(np.clip(Y_gamma + blend * delta_g, 0.0, 1.0))
    else:
        Y_clean = Y

    r_out = Y_clean + 1.5748 * Cr_clean
    b_out = Y_clean + 1.8556 * Cb_clean
    g_out = (Y_clean - 0.2126 * r_out - 0.0722 * b_out) * (1.0 / 0.7152)
    return np.clip(np.stack([r_out, g_out, b_out], axis=2), 0.0, 1.0).astype(np.float32)


def sharpen_hd_modern(
    img_float: np.ndarray,
    strength: float = 0.38,
    fine_amount: float | None = None,
    medium_amount: float | None = None,
    iso: int | None = None,
) -> np.ndarray:
    """
    v3.0 True 1:1 dual-scale luminance sharpening (r=0.75 fine micro-detail + r=1.65 structure)
    with ISO-aware soft noise coring and shadow floor protection (no Sobel edge blocker,
    no chroma fringing, zero noise amplification in deep shadows).
    """
    if fine_amount is None and medium_amount is None and strength <= 0.0:
        return np.clip(img_float, 0.0, 1.0)

    fine = float(fine_amount) if fine_amount is not None else float(strength * 1.15)
    medium = float(medium_amount) if medium_amount is not None else float(strength * 0.52)
    if fine <= 0.0 and medium <= 0.0:
        return np.clip(img_float, 0.0, 1.0)

    base = np.clip(img_float, 0.0, 1.0).astype(np.float32)
    lum = 0.2126 * base[..., 0] + 0.7152 * base[..., 1] + 0.0722 * base[..., 2]

    # ISO-aware soft coring threshold & shadow floor protection
    if iso is not None:
        if iso <= 400:
            core_thr, sh_floor, sh_min = 0.0020, 0.03, 0.25
        elif iso <= 800:
            core_thr, sh_floor, sh_min = 0.0040, 0.05, 0.20
        elif iso <= 1600:
            core_thr, sh_floor, sh_min = 0.0065, 0.07, 0.14
        else:
            core_thr, sh_floor, sh_min = 0.0105, 0.09, 0.08
    else:
        core_thr, sh_floor, sh_min = 0.0030, 0.04, 0.22

    # Dual-scale luminance detail extraction
    blur_fine = cv2.GaussianBlur(lum, (0, 0), 0.75)
    blur_med = cv2.GaussianBlur(lum, (0, 0), 1.65)
    det_fine = lum - blur_fine
    det_med = blur_fine - blur_med

    # Soft coring suppresses micro sensor noise while leaving crisp textures untouched
    abs_f = np.abs(det_fine)
    det_fine_cored = np.sign(det_fine) * np.maximum(0.0, abs_f - core_thr)
    abs_m = np.abs(det_med)
    det_med_cored = np.sign(det_med) * np.maximum(0.0, abs_m - core_thr * 0.6)

    # Protect deep shadows and specular highlights against halos
    shadow_w = np.clip((lum - sh_floor) * (1.0 / 0.14), sh_min, 1.0)
    highlight_w = np.clip((0.98 - lum) * (1.0 / 0.14), 0.15, 1.0)
    mask = shadow_w * highlight_w

    delta = (fine * det_fine_cored + medium * det_med_cored) * mask
    delta = np.clip(delta, -0.14, 0.14)
    return np.clip(base + delta[..., np.newaxis], 0.0, 1.0).astype(np.float32)


def apply_s_curve_luminance(img_float: np.ndarray, contrast_strength: float = 0.18) -> np.ndarray:
    """Applies a smooth filmic S-curve at full 16-bit float32 precision."""
    if abs(contrast_strength) < 1e-4:
        return img_float
    lut = build_gamma_s_curve_lut(s_contrast=contrast_strength, n_entries=65536)
    return apply_lut_curve_float(img_float, lut)


def apply_clarity_dehaze(
    img_float: np.ndarray,
    clarity: float = 0.0,
    dehaze: float = 0.0,
) -> np.ndarray:
    """
    Studio v3.0 local midtone contrast (clarity) and balanced atmospheric dehaze
    in pure float32 (safe at every scale from 88px thumbnails to 24MP exports).
    """
    out = np.clip(img_float, 0.0, 1.0).astype(np.float32).copy()
    h, w = out.shape[:2]

    if abs(dehaze) > 1e-4:
        lum = 0.2126 * out[..., 0:1] + 0.7152 * out[..., 1:2] + 0.0722 * out[..., 2:3]
        haze_mask = np.clip((lum - 0.25) * (1.0 / 0.65), 0.0, 1.0)
        out = np.clip(out - float(dehaze) * 0.14 * haze_mask * (1.0 - out), 0.0, 1.0)
        out = np.clip(0.5 + (out - 0.5) * (1.0 + float(dehaze) * 0.28 * haze_mask), 0.0, 1.0)

    if abs(clarity) > 1e-4:
        lum = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
        sw, sh = max(8, w // 5), max(8, h // 5)
        small_lum = cv2.resize(lum, (sw, sh), interpolation=cv2.INTER_AREA)
        k = max(3, min(25, (min(sw, sh) // 2) | 1))
        blur_lum = cv2.GaussianBlur(small_lum, (k, k), 0)
        base_lum = cv2.resize(blur_lum, (w, h), interpolation=cv2.INTER_LINEAR)
        detail = lum - base_lum
        mid_mask = 4.0 * lum * (1.0 - lum)
        new_lum = np.clip(lum + float(clarity) * 0.65 * detail * mid_mask, 0.0, 1.0)
        ratio = ((new_lum + 1e-4) / (lum + 1e-4))[..., np.newaxis]
        out = np.clip(out * ratio, 0.0, 1.0)

    return out.astype(np.float32)


def adjust_exposure_shadows_highlights(
    img_float: np.ndarray,
    ev: float = 0.0,
    shadows: float = 0.0,
    highlights: float = 0.0,
    blacks: float = 0.0,
    contrast: float = 0.0,
) -> np.ndarray:
    """
    Studio v3.0 parametric tone mapping in pure float32:
    - ev: exposure compensation in stops (gamma-lift curve opening midtones without clipping)
    - shadows: [-1, 1] smooth local-envelope shadow recovery with black toe-guard
    - highlights: [-1, 1] highlight recovery / boost (negative recovers highlights, matching presets_revelado.json)
    - blacks: [-0.08, 0.08] true black cut (<0) or subtle matte fade (>0)
    - contrast: [-1, 1] filmic S-curve contrast around midpoint
    """
    x = np.clip(img_float, 0.0, 1.0).astype(np.float32)
    h, w = x.shape[:2]

    if abs(ev) > 1e-4:
        gamma = float(2.0 ** (-float(ev) * 0.65))
        x = np.power(x, gamma)

    if abs(shadows) > 1e-4 or abs(highlights) > 1e-4:
        lum = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
        sw, sh = max(8, w // 10), max(8, h // 10)
        lum_small = cv2.resize(lum, (sw, sh), interpolation=cv2.INTER_AREA)
        k = max(3, min(31, (min(sw, sh) // 2) | 1))
        lum_blur = cv2.GaussianBlur(lum_small, (k, k), 0)
        lum_smooth = cv2.resize(lum_blur, (w, h), interpolation=cv2.INTER_LINEAR)[..., np.newaxis]

        if abs(shadows) > 1e-4:
            toe_guard = np.clip(x * 10.0, 0.0, 1.0)
            s_weight = np.power(1.0 - np.clip(lum_smooth, 0.0, 1.0), 1.6) * toe_guard
            x = np.clip(x + float(shadows) * 0.32 * s_weight * (1.0 - x), 0.0, 1.0)

        if abs(highlights) > 1e-4:
            h_weight = np.power(np.clip(lum_smooth, 0.0, 1.0), 1.8)
            x = np.clip(x + float(highlights) * 0.25 * h_weight, 0.0, 1.0)

    if abs(contrast) > 1e-4:
        lut_c = np.clip(_X65536 - float(contrast) * 0.11 * np.sin(2.0 * np.pi * _X65536), 0.0, 1.0).astype(
            np.float32
        )
        x = apply_lut_curve_float(x, lut_c)

    if abs(blacks) > 1e-4:
        if blacks > 0.0:
            x = float(blacks) + x * (1.0 - float(blacks))
        else:
            b_cut = -float(blacks)
            x = np.clip((x - b_cut) * (1.0 / (1.0 - b_cut)), 0.0, 1.0)

    return np.clip(x, 0.0, 1.0).astype(np.float32)


def apply_split_toning_and_vibrance(
    img_float: np.ndarray,
    shadow_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0),
    highlight_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0),
    vibrance: float = 0.0,
    saturation: float = 0.0,
) -> np.ndarray:
    """Studio v3.0 shadow/highlight split-toning and perceptual vibrance + saturation in pure float32."""
    out = np.clip(img_float, 0.0, 1.0).astype(np.float32).copy()

    if any(abs(v) > 1e-5 for v in shadow_rgb) or any(abs(v) > 1e-5 for v in highlight_rgb):
        lum = 0.2126 * out[..., 0:1] + 0.7152 * out[..., 1:2] + 0.0722 * out[..., 2:3]
        s_mask = np.power(1.0 - lum, 1.6) * (1.0 - np.power(1.0 - lum, 5.0))
        h_mask = np.power(lum, 1.4)
        s_tint = np.array(shadow_rgb, dtype=np.float32).reshape(1, 1, 3)
        h_tint = np.array(highlight_rgb, dtype=np.float32).reshape(1, 1, 3)
        out = np.clip(out + s_mask * s_tint + h_mask * h_tint, 0.0, 1.0)

    if abs(vibrance) > 1e-4 or abs(saturation) > 1e-4:
        lum = 0.2126 * out[..., 0:1] + 0.7152 * out[..., 1:2] + 0.0722 * out[..., 2:3]
        max_c = np.max(out, axis=2, keepdims=True)
        min_c = np.min(out, axis=2, keepdims=True)
        sat_current = (max_c - min_c) / (max_c + 1e-4)
        vib_boost = float(vibrance) * (1.0 - sat_current * 0.75)
        total_scale = 1.0 + float(saturation) + vib_boost
        out = np.clip(lum + (out - lum) * total_scale, 0.0, 1.0)

    return out.astype(np.float32)


def convert_bw_film(
    img_float: np.ndarray,
    channel_weights: tuple[float, float, float] = (0.50, 0.38, 0.12),
    sepia_tint: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Studio v3.0 monochrome film conversion with weighted color filter and platinum/sepia tint."""
    r_w, g_w, b_w = channel_weights
    bw = (float(r_w) * img_float[..., 0:1] + float(g_w) * img_float[..., 1:2] + float(b_w) * img_float[..., 2:3]).astype(
        np.float32
    )
    out = np.repeat(bw, 3, axis=2)
    if any(abs(v) > 1e-5 for v in sepia_tint):
        mid_mask = 4.0 * bw * (1.0 - bw)
        tint = np.array(sepia_tint, dtype=np.float32).reshape(1, 1, 3)
        out = np.clip(out + mid_mask * tint, 0.0, 1.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_specular_glow(
    img_float: np.ndarray,
    threshold: float = 0.78,
    strength: float = 0.14,
    tint: tuple[float, float, float] = (1.0, 0.78, 0.45),
    radius: int = 29,
) -> np.ndarray:
    """Studio v3.0 fast 1/4-res optical bloom / halation around bright specular highlights."""
    if strength <= 1e-4:
        return img_float
    h, w = img_float.shape[:2]
    lum = 0.2126 * img_float[..., 0] + 0.7152 * img_float[..., 1] + 0.0722 * img_float[..., 2]
    high_mask = np.clip((lum - float(threshold)) * (1.0 / max(1e-4, 1.0 - float(threshold))), 0.0, 1.0)[..., np.newaxis]
    bright_pass = img_float * high_mask
    sw, sh = max(8, w // 4), max(8, h // 4)
    small = cv2.resize(bright_pass, (sw, sh), interpolation=cv2.INTER_AREA)
    k = max(3, min(int(radius) | 1, (min(sw, sh) // 2) | 1))
    blur = cv2.GaussianBlur(small, (k, k), 0)
    glow = cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR)
    tint_arr = np.array(tint, dtype=np.float32).reshape(1, 1, 3)
    return np.clip(img_float + float(strength) * glow * tint_arr, 0.0, 1.0).astype(np.float32)


def apply_selective_chromatic_pop(
    img_float: np.ndarray,
    warm_boost: float = 1.18,
    cool_desat: float = 0.80,
    platinum_tint: tuple[float, float, float] = (-0.008, 0.002, 0.014),
) -> np.ndarray:
    """
    Studio v3.0 selective color isolation: keeps warm/red/gold/amber subjects luminous
    while shifting cool/neutral surroundings into sleek liquid-platinum monochrome.
    """
    h, w = img_float.shape[:2]
    r, g, b = img_float[..., 0], img_float[..., 1], img_float[..., 2]
    lum = (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32)

    warm_ness = np.clip((r - 0.55 * g - 0.45 * b) * 3.2 + (r - b) * 1.6, 0.0, 1.0)
    k = max(3, min(15, (min(w, h) // 4) | 1))
    warm_mask = np.power(np.clip(cv2.GaussianBlur(warm_ness, (k, k), 0), 0.0, 1.0), 0.75)[..., np.newaxis]

    lum_3 = lum[..., np.newaxis]
    mid_mask = (4.0 * lum * (1.0 - lum))[..., np.newaxis]
    plat_base = np.clip(lum_3 + mid_mask * np.array(platinum_tint, dtype=np.float32).reshape(1, 1, 3), 0.0, 1.0)
    color_boosted = np.clip(lum_3 + (img_float - lum_3) * float(warm_boost), 0.0, 1.0)
    surround = (1.0 - float(cool_desat)) * img_float + float(cool_desat) * plat_base
    return np.clip(warm_mask * color_boosted + (1.0 - warm_mask) * surround, 0.0, 1.0).astype(np.float32)


def apply_vignette(
    img_float: np.ndarray,
    strength: float = 0.16,
    feather: float = 0.84,
    center: tuple[float, float] = (0.5, 0.5),
) -> np.ndarray:
    """Studio v3.0 gentle elliptical optical vignette preserving full subject brightness at center."""
    if abs(strength) < 1e-4:
        return img_float
    h, w = img_float.shape[:2]
    y, x = np.ogrid[:h, :w]
    cx, cy = float(center[0]) * w, float(center[1]) * h
    max_dist = float(np.sqrt(max(cx, w - cx) ** 2 + max(cy, h - cy) ** 2)) + 1e-6
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(np.float32) * (1.0 / max_dist)
    d_adj = np.maximum(0.0, (dist - 0.30) * (1.0 / 0.70))
    vign = 1.0 - float(strength) * np.power(np.clip(d_adj * (1.0 / max(0.1, float(feather))), 0.0, 1.4), 2.0)
    vign = np.clip(vign, 0.35, 1.0)[..., np.newaxis]
    return np.clip(img_float * vign, 0.0, 1.0).astype(np.float32)


def apply_film_grain(
    img_float: np.ndarray,
    amount: float = 0.0,
    roughness: float = 1.4,
    seed: int = 42,
) -> np.ndarray:
    """Optional organic midtone-weighted film grain (disabled by default across HD presets)."""
    if amount <= 1e-4:
        return img_float
    rng = np.random.default_rng(seed)
    h, w = img_float.shape[:2]
    gh, gw = max(4, int(h / roughness)), max(4, int(w / roughness))
    noise = rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32)
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    noise = cv2.GaussianBlur(noise, (3, 3), 0.6)[..., np.newaxis]
    lum = 0.2126 * img_float[..., 0:1] + 0.7152 * img_float[..., 1:2] + 0.0722 * img_float[..., 2:3]
    grain_mask = np.power(np.clip(lum * (1.0 - lum * 0.75), 0.0, 1.0), 0.6) * 1.4
    return np.clip(img_float + noise * float(amount) * grain_mask, 0.0, 1.0).astype(np.float32)


def develop_base_image(
    img_float: np.ndarray,
    ev: float = 0.0,
    shadows: float = 0.0,
    highlights: float = 0.0,
    wb_temp: float = 0.0,
    wb_tint: float = 0.0,
    denoise: float = 0.0,
    sharpen: float = 0.0,
    clarity: float = 0.0,
    dehaze: float = 0.0,
    vibrance: float = 0.0,
    iso: int | None = None,
) -> np.ndarray:
    """
    Applies non-destructive RAW/photo development adjustments in pure float32 (16-bit LUTs,
    ISO-adaptive full-res denoise before tonal lift, and dual-scale HD sharpening).
    """
    out = np.clip(img_float, 0.0, 1.0).astype(np.float32).copy()

    # 1. White Balance (Temperature & Tint)
    if abs(wb_temp) > 1e-4 or abs(wb_tint) > 1e-4:
        out[..., 0] *= 1.0 + wb_temp * 0.18 + wb_tint * 0.06
        out[..., 1] *= 1.0 - wb_tint * 0.08
        out[..., 2] *= 1.0 - wb_temp * 0.18 + wb_tint * 0.06
        np.clip(out, 0.0, 1.0, out=out)

    # 2. Pure Float32 Full-Res ISO-Adaptive Denoise BEFORE shadow lifting (prevents noise amplification)
    if denoise > 1e-3:
        out = denoise_ultra_clean(
            out,
            chroma_strength=14.0 * denoise,
            luma_strength=4.5 * denoise,
            iso=iso,
        )

    # 3. Combined Exposure (EV) + Shadows + Highlights + Soft-Knee via 65,536-level 16-bit float32 LUT
    if abs(ev) > 1e-4 or abs(shadows) > 1e-4 or abs(highlights) > 1e-4:
        x = _X65536.copy()
        if abs(ev) > 1e-4:
            if ev > 0:
                gamma = max(0.60, 1.0 / (1.0 + ev * 0.55))
                x = np.power(x, gamma) * (1.0 + ev * 0.18)
            else:
                x = x * float(2.0 ** ev)
        np.clip(x, 0.0, 1.0, out=x)

        if abs(shadows) > 1e-4:
            # Anchor pure black (x=0 -> 0) so shadow recovery opens dark detail without milky gray haze
            black_anchor = np.clip(x * 8.0, 0.0, 1.0)
            sh_w = np.power(1.0 - x, 2.2) * black_anchor
            x = x + shadows * 0.45 * sh_w

        if abs(highlights) > 1e-4:
            hl_w = np.clip((x - 0.50) * 2.0, 0.0, 1.0) ** 2
            x = x - highlights * 0.32 * hl_w * x

        # Soft-knee highlight protection
        knee = 0.78
        above = np.maximum(0.0, x - knee)
        compressed = knee + above / (1.0 + 0.14 * 3.5 * (above / (1.0 - knee + 1e-5)))
        x = np.where(x > knee, compressed, x)
        lut16 = np.clip(x, 0.0, 1.0).astype(np.float32)
        out = apply_lut_curve_float(out, lut16)

    out = protect_gamut_and_highlights(out, red_tame=0.14, highlight_rolloff=0.0)

    # 3b. Studio Clarity / Dehaze & Perceptual Vibrance (pure float32)
    if abs(clarity) > 1e-4 or abs(dehaze) > 1e-4:
        out = apply_clarity_dehaze(out, clarity=clarity, dehaze=dehaze)
    if abs(vibrance) > 1e-4:
        out = apply_split_toning_and_vibrance(out, vibrance=vibrance)

    # 4. Dual-Scale ISO-Aware HD Sharpening
    if sharpen > 1e-3:
        out = sharpen_hd_modern(out, strength=0.55 * sharpen, iso=iso)

    return np.clip(out, 0.0, 1.0)
