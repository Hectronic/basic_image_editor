"""
Basic Image Editor - Unified v3.0 Studio Photographic Preset Engine (GUI & CLI)
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

Executes the EXACT v3.0 studio preset catalog (`presets_catalog.json`, synced with
`presets_revelado.json`) in pure float32 across both the Desktop GUI and the CLI:
wb_shift -> gamut_protection -> clarity/dehaze -> B&W -> tone (EV/shadows/highlights/
blacks/contrast) -> split-toning & vibrance -> selective chromatic pop -> specular glow
-> vignette -> optional film grain -> ISO-adaptive dual-scale HD sharpening.
"""

from __future__ import annotations

import json
import os
import re
from collections import OrderedDict
import cv2
import numpy as np

from src.processing.raw_developer import (
    _expand_lut_to_16bit,
    adjust_exposure_shadows_highlights,
    apply_clarity_dehaze,
    apply_film_grain,
    apply_selective_chromatic_pop,
    apply_specular_glow,
    apply_split_toning_and_vibrance,
    apply_vignette,
    convert_bw_film,
    develop_base_image,
    protect_gamut_and_highlights,
    sharpen_hd_modern,
)


CUSTOM_PRESETS_PATH = os.path.expanduser("~/.image_editor_custom_presets.json")
STUDIO_CATALOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets_catalog.json")
_CUSTOM_RECIPES: dict[str, dict] = {}


# Canonical GUI/CLI ID -> key inside presets_catalog.json
_CATALOG_KEY_MAP: dict[str, str] = {
    "electric_chroma_hd": "electric_chroma_hd",
    "moderna_definida_hd": "moderna_definida_hd",
    "editorial_viva_hd": "editorial_viva_intima_hd",
    "kodachrome_64": "kodachrome_64_cine",
    "blancoynegro_platino_hd": "blancoynegro_platino_hd",
    "cinestill_800t": "cinestill_800t_halacion",
    "selectivo_platino_hd": "selectivo_platino_hd",
    "clasica_documental_reportaje": "clasica_documental_reportaje",
    "natgeo_wildlife_hd": "natgeo_wildlife_hd",
    "bbc_earth_golden_canopy": "bbc_earth_golden_canopy",
}

# Accepted aliases (studio JSON keys & shorthand names) -> canonical ID
PRESET_ALIASES: dict[str, str] = {
    "editorial_viva_intima_hd": "editorial_viva_hd",
    "editorial_viva": "editorial_viva_hd",
    "kodachrome_64_cine": "kodachrome_64",
    "kodachrome": "kodachrome_64",
    "cinestill_800t_halacion": "cinestill_800t",
    "cinestill": "cinestill_800t",
    "natgeo_hd": "natgeo_wildlife_hd",
    "natgeo_wildlife": "natgeo_wildlife_hd",
    "bbc_golden_canopy": "bbc_earth_golden_canopy",
    "clasica_documental": "clasica_documental_reportaje",
    "electric_chroma": "electric_chroma_hd",
    "moderna_definida": "moderna_definida_hd",
    "blancoynegro_platino": "blancoynegro_platino_hd",
    "selectivo_platino": "selectivo_platino_hd",
    "tal_cual": "none",
}


PRESET_DEFINITIONS = OrderedDict(
    [
        (
            "none",
            {
                "id": "none",
                "name": "Original / Sin Preset",
                "badge": "RAW Base",
                "category": "Base",
                "description": "Imagen base sin gradación cromática adicional.",
                "best_for": ["Referencia", "Neutral"],
            },
        ),
        (
            "electric_chroma_hd",
            {
                "id": "electric_chroma_hd",
                "name": "Electric Chroma HD",
                "badge": "★ Favorito #1",
                "category": "Vibrante / Urbano",
                "description": (
                    "Separación cromática armónica: sombras índigo/zafiro profundas, "
                    "luces cálidas doradas, brillo especular y protección anti-quemado."
                ),
                "best_for": ["Escenas nocturnas", "Murales urbanos", "Cielos y neones", "Arquitectura"],
            },
        ),
        (
            "moderna_definida_hd",
            {
                "id": "moderna_definida_hd",
                "name": "Moderna Definida HD",
                "badge": "★ Nitidez HD",
                "category": "Definición / Documental",
                "description": (
                    "Claridad y antineblina cristalinas, fidelidad cromática natural, "
                    "negros profundos y enfoque óptico de doble escala sin grano."
                ),
                "best_for": ["Documental diurno", "Arquitectura", "Mercados", "Trenes"],
            },
        ),
        (
            "editorial_viva_hd",
            {
                "id": "editorial_viva_hd",
                "name": "Editorial Viva / Retrato HD",
                "badge": "★ Retratos",
                "category": "Retrato / Anti-Quemado",
                "description": (
                    "Luz dorada envolvente, tonos de piel orgánicos, apertura de sombras "
                    "y protección reforzada en rojos y telas saturadas."
                ),
                "best_for": ["Retratos", "Contraluz", "Velas y telas rojas", "Parques"],
            },
        ),
        (
            "kodachrome_64",
            {
                "id": "kodachrome_64",
                "name": "Kodachrome 64 Cine",
                "badge": "Documental",
                "category": "Analógico Limpio",
                "description": (
                    "Emulación clásica Kodachrome 64: rojos, ámbar y amarillos ricos, "
                    "sombras cálidas con carácter cinematográfico y cero grano."
                ),
                "best_for": ["Fotografía callejera", "Mercados", "Viajes", "Luz de tarde"],
            },
        ),
        (
            "blancoynegro_platino_hd",
            {
                "id": "blancoynegro_platino_hd",
                "name": "Blanco y Negro Platino HD",
                "badge": "Monocromo",
                "category": "Blanco y Negro",
                "description": (
                    "Conversión monocroma al platino-paladio de alto microcontraste, "
                    "negros profundos, reflejos plateados y cero grano."
                ),
                "best_for": ["Retratos expresivos", "Arquitectura", "Geometría y sombras"],
            },
        ),
        (
            "cinestill_800t",
            {
                "id": "cinestill_800t",
                "name": "CineStill 800T Halación",
                "badge": "Nocturno Cine",
                "category": "Cine / Neón",
                "description": (
                    "Estética cinematográfica de tungsteno con halación cálida ámbar-rojiza "
                    "alrededor de las altas luces y sombras azul-verdosas."
                ),
                "best_for": ["Noche urbana", "Chinatown / Neones", "Velas y focos"],
            },
        ),
        (
            "selectivo_platino_hd",
            {
                "id": "selectivo_platino_hd",
                "name": "Desaturado Selectivo Platino",
                "badge": "Color Selectivo",
                "category": "Artístico",
                "description": (
                    "Fondo monocromo platino líquido que conserva intactos los tonos cálidos, "
                    "rojos, naranjas y dorados del sujeto principal."
                ),
                "best_for": ["Motos y vehículos", "Neones rojos", "Detalles urbanos"],
            },
        ),
        (
            "clasica_documental_reportaje",
            {
                "id": "clasica_documental_reportaje",
                "name": "Clásica Documental / Reportaje",
                "badge": "Editorial",
                "category": "Reportaje / Exterior",
                "description": (
                    "Revelado documental equilibrado de exterior con antineblina suave, "
                    "luces cálidas naturales, colores fieles y contraste editorial."
                ),
                "best_for": ["Reportaje exterior", "Trenes y calles", "Viajes", "Mercados"],
            },
        ),
        (
            "natgeo_wildlife_hd",
            {
                "id": "natgeo_wildlife_hd",
                "name": "NatGeo Wildlife HD",
                "badge": "Fauna & Campo",
                "category": "Documental / Fauna",
                "description": (
                    "Micro-contraste de reportaje, verdes orgánicos, negros sólidos "
                    "y enfoque HD reforzado para pelaje, plumas, corteza y mercado."
                ),
                "best_for": ["Fauna y parques", "Mercados", "Naturaleza urbana"],
            },
        ),
        (
            "bbc_earth_golden_canopy",
            {
                "id": "bbc_earth_golden_canopy",
                "name": "BBC Earth Golden Canopy",
                "badge": "Luz Dorada",
                "category": "Cine / Naturaleza",
                "description": (
                    "Atmósfera cálida de dosel dorado con sombras verde-bosque sutiles, "
                    "halo especular suave y volumen cinematográfico."
                ),
                "best_for": ["Parques y bosques", "Atardecer", "Retrato ambiental"],
            },
        ),
    ]
)


def _load_studio_preset_params() -> dict[str, dict]:
    """Loads exact v3.0 studio parameter blocks from bundled `presets_catalog.json`."""
    merged: dict[str, dict] = {}
    if os.path.exists(STUDIO_CATALOG_PATH):
        with open(STUDIO_CATALOG_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for section in ("presets_destacados_seleccion", "otros_presets_coleccion"):
            for key, entry in raw.get(section, {}).items():
                if isinstance(entry, dict) and "parametros" in entry:
                    merged[key] = entry["parametros"]
    return merged


_STUDIO_CATALOG_PARAMS: dict[str, dict] = _load_studio_preset_params()


def resolve_preset_id(preset_id: str | None) -> str:
    """Resolves studio aliases and case variations to a canonical preset ID in `PRESET_DEFINITIONS`."""
    if not preset_id:
        return "none"
    clean = str(preset_id).strip().lower()
    if clean in PRESET_DEFINITIONS:
        return clean
    if clean in PRESET_ALIASES:
        return PRESET_ALIASES[clean]
    return clean


def _apply_3channel_lut_float(
    img_float: np.ndarray,
    lut_r: np.ndarray,
    lut_g: np.ndarray,
    lut_b: np.ndarray,
) -> np.ndarray:
    """Applies independent R, G, B 1D tone curves at full 16-bit (65,536-level) float32 precision."""
    lr = _expand_lut_to_16bit(lut_r)
    lg = _expand_lut_to_16bit(lut_g)
    lb = _expand_lut_to_16bit(lut_b)
    u16 = (np.clip(img_float, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
    return np.stack([lr[u16[..., 0]], lg[u16[..., 1]], lb[u16[..., 2]]], axis=-1)


def _saturation_matrix(sat: float) -> np.ndarray:
    """Builds a 3x3 luminance-preserving saturation matrix for fast cv2.transform."""
    w_r, w_g, w_b = 0.299, 0.587, 0.114
    s = float(sat)
    return np.array(
        [
            [(1.0 - s) * w_r + s, (1.0 - s) * w_g, (1.0 - s) * w_b],
            [(1.0 - s) * w_r, (1.0 - s) * w_g + s, (1.0 - s) * w_b],
            [(1.0 - s) * w_r, (1.0 - s) * w_g, (1.0 - s) * w_b + s],
        ],
        dtype=np.float32,
    )


def get_preset_names() -> list[str]:
    """Returns ordered list of available preset IDs."""
    return list(PRESET_DEFINITIONS.keys())


def get_preset_metadata(preset_id: str) -> dict:
    """Returns metadata dictionary for a preset ID (supporting studio aliases)."""
    canonical = resolve_preset_id(preset_id)
    return PRESET_DEFINITIONS.get(canonical, PRESET_DEFINITIONS["none"])


def get_studio_preset_params(preset_id: str) -> dict | None:
    """Returns the exact studio JSON `parametros` dictionary for a built-in preset ID."""
    canonical = resolve_preset_id(preset_id)
    cat_key = _CATALOG_KEY_MAP.get(canonical, canonical)
    return _STUDIO_CATALOG_PARAMS.get(cat_key)


NEUTRAL_SLIDER_VALUES: dict[str, float] = {
    "ev": 0.0,
    "shadows": 0.0,
    "highlights": 0.0,
    "wb_temp": 0.0,
    "wb_tint": 0.0,
    "denoise": 0.0,
    "sharpen": 0.0,
    "clarity": 0.0,
    "dehaze": 0.0,
    "vibrance": 0.0,
    "brightness": 1.0,
    "contrast": 1.0,
    "saturation": 1.0,
}

_SLIDER_CLAMPS: dict[str, tuple[float, float]] = {
    "ev": (-1.5, 1.5),
    "shadows": (-1.0, 1.0),
    "highlights": (-1.0, 1.0),
    "wb_temp": (-1.0, 1.0),
    "wb_tint": (-1.0, 1.0),
    "denoise": (0.0, 1.0),
    "sharpen": (0.0, 1.0),
    "clarity": (0.0, 1.0),
    "dehaze": (0.0, 1.0),
    "vibrance": (-0.5, 1.0),
    "brightness": (0.2, 2.0),
    "contrast": (0.2, 2.0),
    "saturation": (0.0, 2.0),
}


def get_preset_slider_values(preset_id: str, intensity: float = 1.0) -> dict[str, float]:
    """
    Returns the right-panel slider values corresponding to `preset_id` scaled by `intensity`
    (interpolated linearly from neutral defaults at intensity=0.0 to the preset's studio
    parameters at intensity=1.0). Supports built-in catalog presets, custom presets, and 'none'.
    """
    w = float(np.clip(intensity, 0.0, 1.0))
    canonical = resolve_preset_id(preset_id)
    if canonical == "none" or w <= 1e-4:
        return dict(NEUTRAL_SLIDER_VALUES)

    full = dict(NEUTRAL_SLIDER_VALUES)
    studio_params = get_studio_preset_params(canonical)
    if studio_params is not None:
        wb = studio_params.get("wb_shift", [1.0, 1.0])
        if len(wb) >= 2:
            full["wb_temp"] = (float(wb[0]) - float(wb[1])) / 0.36

        dn = studio_params.get("denoise", {})
        if isinstance(dn, dict):
            luma_dn = float(dn.get("luma_strength", 0.0))
            chroma_dn = float(dn.get("chroma_strength", 0.0))
            full["denoise"] = luma_dn / 50.0 if luma_dn > 0 else chroma_dn / 60.0

        full["clarity"] = float(studio_params.get("clarity", 0.0))
        full["dehaze"] = float(studio_params.get("dehaze", 0.0))

        tn = studio_params.get("tone", {})
        if isinstance(tn, dict):
            full["ev"] = float(tn.get("ev", 0.0))
            full["shadows"] = float(tn.get("shadows", 0.0))
            # Editor slider uses positive highlights for highlight recovery; catalog uses negative
            full["highlights"] = -float(tn.get("highlights", 0.0))
            full["contrast"] = 1.0 + float(tn.get("contrast", 0.0))

        bw_cfg = studio_params.get("bw_conversion", {})
        cg = studio_params.get("color_grading", {})
        if isinstance(bw_cfg, dict) and bw_cfg.get("enabled", False):
            full["vibrance"] = 0.0
            full["saturation"] = 0.0
        elif isinstance(cg, dict):
            full["vibrance"] = float(cg.get("vibrance", 0.0))
            full["saturation"] = 1.0 + float(cg.get("saturation", 0.0))

        sh = studio_params.get("sharpen_hd", {})
        if isinstance(sh, dict):
            full["sharpen"] = float(sh.get("fine_amount", 0.0))
    elif canonical in _CUSTOM_RECIPES:
        recipe = _CUSTOM_RECIPES[canonical]
        base_id = resolve_preset_id(recipe.get("base_preset", "none"))
        base_vals = get_preset_slider_values(base_id, intensity=1.0) if base_id != canonical else dict(NEUTRAL_SLIDER_VALUES)
        for k in ("ev", "shadows", "highlights", "wb_temp", "wb_tint", "denoise", "sharpen", "clarity", "dehaze", "vibrance"):
            full[k] = base_vals[k] + float(recipe.get(k, 0.0))
        for k in ("brightness", "contrast", "saturation"):
            full[k] = base_vals[k] * float(recipe.get(k, 1.0))

    blended: dict[str, float] = {}
    for k, neutral in NEUTRAL_SLIDER_VALUES.items():
        lo, hi = _SLIDER_CLAMPS[k]
        val = neutral + (full[k] - neutral) * w
        blended[k] = round(float(np.clip(val, lo, hi)), 2)
    return blended


def apply_studio_preset_params(
    img_float: np.ndarray,
    params: dict,
    iso: int | None = None,
) -> np.ndarray:
    """
    Executes the exact v3.0 studio photographic pipeline (identical to `presets_revelado.py`
    and `presets_revelado.json`) in pure float32 at native resolution.
    """
    out = np.clip(img_float, 0.0, 1.0).astype(np.float32).copy()

    # 1. White balance shift
    wb = params.get("wb_shift", [1.0, 1.0])
    if len(wb) >= 2 and (abs(float(wb[0]) - 1.0) > 1e-4 or abs(float(wb[1]) - 1.0) > 1e-4):
        out[..., 0] *= float(wb[0])
        out[..., 2] *= float(wb[1])
        np.clip(out, 0.0, 1.0, out=out)

    # 2. Pre-grade gamut & highlight protection
    gp = params.get("gamut_protection", {})
    if gp:
        out = protect_gamut_and_highlights(
            out,
            red_tame=float(gp.get("red_tame", 0.20)),
            highlight_rolloff=float(gp.get("highlight_rolloff", 0.14)),
        )

    # 3. Clarity & Atmospheric Dehaze
    clarity = float(params.get("clarity", 0.0))
    dehaze = float(params.get("dehaze", 0.0))
    if abs(clarity) > 1e-4 or abs(dehaze) > 1e-4:
        out = apply_clarity_dehaze(out, clarity=clarity, dehaze=dehaze)

    # 4. Optional B&W monochrome film conversion
    bw_cfg = params.get("bw_conversion", {})
    if bw_cfg.get("enabled", False):
        out = convert_bw_film(
            out,
            channel_weights=tuple(bw_cfg.get("channel_weights", [0.50, 0.38, 0.12])),
            sepia_tint=tuple(bw_cfg.get("sepia_tint", [0.0, 0.0, 0.0])),
        )

    # 5. Studio Tone Curve (EV + Shadows + Highlights + Blacks + Contrast)
    tn = params.get("tone", {})
    if tn:
        out = adjust_exposure_shadows_highlights(
            out,
            ev=float(tn.get("ev", 0.0)),
            shadows=float(tn.get("shadows", 0.0)),
            highlights=float(tn.get("highlights", 0.0)),
            blacks=float(tn.get("blacks", 0.0)),
            contrast=float(tn.get("contrast", 0.0)),
        )

    # 6. Split-Toning & Perceptual Vibrance / Saturation
    cg = params.get("color_grading", {})
    if cg:
        out = apply_split_toning_and_vibrance(
            out,
            shadow_rgb=tuple(cg.get("shadow_rgb", [0.0, 0.0, 0.0])),
            highlight_rgb=tuple(cg.get("highlight_rgb", [0.0, 0.0, 0.0])),
            vibrance=float(cg.get("vibrance", 0.0)),
            saturation=float(cg.get("saturation", 0.0)),
        )

    # 7. Optional Selective Chromatic Isolation (Platino)
    pop_cfg = params.get("selective_chromatic_pop", {})
    if pop_cfg.get("enabled", False):
        out = apply_selective_chromatic_pop(
            out,
            warm_boost=float(pop_cfg.get("warm_boost", 1.18)),
            cool_desat=float(pop_cfg.get("cool_desat", 0.80)),
            platinum_tint=tuple(pop_cfg.get("platinum_tint", [-0.008, 0.002, 0.014])),
        )

    # 8. Post-grade soft gamut & highlight protection
    if gp:
        out = protect_gamut_and_highlights(
            out,
            red_tame=float(gp.get("red_tame", 0.20)) * 0.85,
            highlight_rolloff=float(gp.get("highlight_rolloff", 0.12)) * 0.85,
        )

    # 9. Specular Glow / Optical Halation
    glow_cfg = params.get("specular_glow", {})
    if glow_cfg.get("enabled", False):
        out = apply_specular_glow(
            out,
            threshold=float(glow_cfg.get("threshold", 0.78)),
            strength=float(glow_cfg.get("strength", 0.14)),
            tint=tuple(glow_cfg.get("tint", [1.0, 0.78, 0.45])),
            radius=int(glow_cfg.get("radius", 29)),
        )

    # 10. Optical Framing Vignette
    vg = params.get("vignette", {})
    if vg:
        out = apply_vignette(
            out,
            strength=float(vg.get("strength", 0.16)),
            feather=float(vg.get("feather", 0.84)),
            center=(0.50, 0.50),
        )

    # 11. Optional Film Grain (0.0 across HD presets)
    gr = params.get("film_grain", {})
    if float(gr.get("amount", 0.0)) > 1e-4:
        out = apply_film_grain(out, amount=float(gr["amount"]))

    # 12. v3.0 Dual-Scale ISO-Aware Luminance HD Sharpening
    sh = params.get("sharpen_hd", {})
    if sh:
        out = sharpen_hd_modern(
            out,
            fine_amount=float(sh.get("fine_amount", 0.54)),
            medium_amount=float(sh.get("medium_amount", 0.26)),
            iso=iso,
        )

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _make_studio_preset_fn(canonical_id: str):
    cat_key = _CATALOG_KEY_MAP[canonical_id]
    params = _STUDIO_CATALOG_PARAMS[cat_key]

    def _grade(img: np.ndarray, iso: int | None = None) -> np.ndarray:
        return apply_studio_preset_params(img, params, iso=iso)

    return _grade


_PRESET_FUNCTIONS: dict[str, callable] = {
    pid: _make_studio_preset_fn(pid) for pid in _CATALOG_KEY_MAP if _CATALOG_KEY_MAP[pid] in _STUDIO_CATALOG_PARAMS
}


def _build_custom_preset_fn(recipe: dict):
    """Builds a pure float32 grading function from a custom preset recipe dict."""
    base_preset = resolve_preset_id(recipe.get("base_preset", "none"))
    base_fn = _PRESET_FUNCTIONS.get(base_preset)
    ev = float(recipe.get("ev", 0.0))
    shadows = float(recipe.get("shadows", 0.0))
    highlights = float(recipe.get("highlights", 0.0))
    wb_temp = float(recipe.get("wb_temp", 0.0))
    wb_tint = float(recipe.get("wb_tint", 0.0))
    denoise = float(recipe.get("denoise", 0.0))
    sharpen = float(recipe.get("sharpen", 0.0))
    clarity = float(recipe.get("clarity", 0.0))
    dehaze = float(recipe.get("dehaze", 0.0))
    vibrance = float(recipe.get("vibrance", 0.0))
    brightness = float(recipe.get("brightness", 1.0))
    contrast = float(recipe.get("contrast", 1.0))
    saturation = float(recipe.get("saturation", 1.0))

    has_dev = any(
        abs(x) > 1e-4
        for x in (ev, shadows, highlights, wb_temp, wb_tint, denoise, sharpen, clarity, dehaze, vibrance)
    )
    sat_mat = _saturation_matrix(saturation) if abs(saturation - 1.0) > 1e-3 else None

    def _grade_custom(img: np.ndarray, iso: int | None = None) -> np.ndarray:
        out = base_fn(img, iso=iso) if base_fn is not None else img.copy()
        if has_dev:
            out = develop_base_image(
                out,
                ev=ev,
                shadows=shadows,
                highlights=highlights,
                wb_temp=wb_temp,
                wb_tint=wb_tint,
                denoise=denoise,
                sharpen=sharpen,
                clarity=clarity,
                dehaze=dehaze,
                vibrance=vibrance,
                iso=iso,
            )
        if abs(brightness - 1.0) > 1e-3 or abs(contrast - 1.0) > 1e-3:
            out = np.clip((out - 0.5) * contrast + 0.5 + (brightness - 1.0) * 0.5, 0.0, 1.0)
        if sat_mat is not None:
            out = np.clip(cv2.transform(out.astype(np.float32), sat_mat), 0.0, 1.0)
        return out.astype(np.float32)

    return _grade_custom


def register_custom_preset(
    name: str,
    recipe: dict,
    description: str = "Preset personalizado creado con el asistente de chat.",
    preset_id: str | None = None,
    persist: bool = True,
) -> str:
    """
    Registers or updates a custom preset in `PRESET_DEFINITIONS` and `_PRESET_FUNCTIONS`.
    Returns the `preset_id`.
    """
    if not preset_id:
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "custom"
        preset_id = f"custom_{slug}"

    clean_recipe = {
        "name": name,
        "description": description,
        "base_preset": resolve_preset_id(recipe.get("base_preset", "none")),
        "ev": float(recipe.get("ev", 0.0)),
        "shadows": float(recipe.get("shadows", 0.0)),
        "highlights": float(recipe.get("highlights", 0.0)),
        "wb_temp": float(recipe.get("wb_temp", 0.0)),
        "wb_tint": float(recipe.get("wb_tint", 0.0)),
        "denoise": float(recipe.get("denoise", 0.0)),
        "sharpen": float(recipe.get("sharpen", 0.0)),
        "clarity": float(recipe.get("clarity", 0.0)),
        "dehaze": float(recipe.get("dehaze", 0.0)),
        "vibrance": float(recipe.get("vibrance", 0.0)),
        "brightness": float(recipe.get("brightness", 1.0)),
        "contrast": float(recipe.get("contrast", 1.0)),
        "saturation": float(recipe.get("saturation", 1.0)),
    }

    PRESET_DEFINITIONS[preset_id] = {
        "id": preset_id,
        "name": name,
        "badge": "★ Custom IA",
        "category": "Personalizado",
        "description": description,
        "best_for": ["Edición por Chat", "Personalizado"],
        "is_custom": True,
        "recipe": clean_recipe,
    }
    _PRESET_FUNCTIONS[preset_id] = _build_custom_preset_fn(clean_recipe)
    _CUSTOM_RECIPES[preset_id] = clean_recipe

    if persist:
        save_custom_presets()
    return preset_id


def save_custom_presets(filepath: str | None = None) -> bool:
    """Saves all custom preset recipes to disk as JSON."""
    target = filepath or CUSTOM_PRESETS_PATH
    try:
        with open(target, "w", encoding="utf-8") as f:
            json.dump(_CUSTOM_RECIPES, f, indent=2, ensure_ascii=False)
        return True
    except Exception:
        return False


def load_custom_presets(filepath: str | None = None) -> int:
    """Loads custom preset recipes from disk and registers them."""
    target = filepath or CUSTOM_PRESETS_PATH
    if not os.path.exists(target):
        return 0
    try:
        with open(target, "r", encoding="utf-8") as f:
            data = json.load(f)
        count = 0
        if isinstance(data, dict):
            for pid, recipe in data.items():
                if isinstance(recipe, dict):
                    register_custom_preset(
                        name=recipe.get("name", pid),
                        recipe=recipe,
                        description=recipe.get("description", "Preset personalizado."),
                        preset_id=pid,
                        persist=False,
                    )
                    count += 1
        return count
    except Exception:
        return 0


# Load any saved custom presets on module import
load_custom_presets()


def apply_preset(
    img_float: np.ndarray,
    preset_id: str,
    intensity: float = 1.0,
    iso: int | None = None,
) -> np.ndarray:
    """
    Applies the selected v3.0 studio (or custom) preset to an RGB float32 array in [0, 1],
    blended linearly by `intensity` (0.0 to 1.0), with ISO-adaptive dual-scale HD sharpening.
    Accepts both canonical GUI IDs and studio `presets_revelado.json` aliases.
    """
    base = np.clip(img_float, 0.0, 1.0).astype(np.float32)
    intensity = float(np.clip(intensity, 0.0, 1.0))
    canonical = resolve_preset_id(preset_id)
    if canonical == "none" or intensity <= 1e-4 or canonical not in _PRESET_FUNCTIONS:
        return base.copy()

    graded = _PRESET_FUNCTIONS[canonical](base, iso=iso)
    if intensity >= 0.999:
        return graded
    return cv2.addWeighted(base, 1.0 - intensity, graded, intensity, 0.0)


def generate_preset_thumbnail(
    img_float: np.ndarray,
    preset_id: str,
    size: tuple[int, int] = (112, 76),
    iso: int | None = None,
) -> np.ndarray:
    """
    Downsamples `img_float` (if not already at target `size`) and renders a live
    preview thumbnail (uint8 RGB) using the exact v3.0 studio preset motor.
    """
    target_w, target_h = size
    h, w, _ = img_float.shape
    if w == target_w and h == target_h:
        small_f = img_float
    else:
        small_f = cv2.resize(img_float, (target_w, target_h), interpolation=cv2.INTER_AREA)
    graded_f = apply_preset(small_f, preset_id, intensity=1.0, iso=iso)
    return np.clip(graded_f * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
