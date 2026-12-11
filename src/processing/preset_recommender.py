"""
Basic Image Editor - Smart Preset Recommender & Recents/Favorites Preferences Store
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

Provides:
1. Persistent user preferences (`PresetPrefsStore`) for recently used presets & favorites.
2. Photo-aware preset ranking (`rank_presets_for_image`) across all 144+ presets & subvariants
   for the curated "Selección Ajustada" view and AI auto-best selection.
3. Hybrid semantic + photo-aware query matching (`recommend_presets_for_query`) used by both
   the Local AI Chat (RAG candidate retrieval, user-guided selection, preset suggestions)
   and the Visual Preset Browser.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata

from src.processing.preset_engine import (
    PRESET_DEFINITIONS,
    get_base_preset_id,
    get_preset_variants,
    resolve_preset_id,
)

PRESET_PREFS_PATH = os.path.expanduser("~/.image_editor_preset_prefs.json")

CURATED_EXPLORER_TAGS: tuple[tuple[str, str], ...] = (
    ("Nocturno", "nocturno"),
    ("Retrato", "retrato"),
    ("Paisaje", "paisaje"),
    ("Calle", "calle"),
    ("Película", "pelicula"),
    ("Cine", "cine"),
    ("B&N", "b&n"),
    ("Mate", "mate"),
    ("Grano", "grano"),
    ("Cálido", "calida"),
    ("Frío", "fria"),
    ("Dramático", "dramatica"),
    ("Suave", "suave"),
    ("Halación", "halacion"),
)


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


class PresetPrefsStore:
    """Persists recently applied presets (MRU order) and starred favorites in local JSON."""

    def __init__(self, filepath: str | None = None, max_recents: int = 12):
        self._explicit_path = filepath
        self.max_recents = max(4, int(max_recents))
        self.recents: list[str] = []
        self.favorites: list[str] = []
        self.load()

    @property
    def filepath(self) -> str:
        return self._explicit_path or PRESET_PREFS_PATH

    def load(self) -> None:
        self.recents = []
        self.favorites = []
        path = self.filepath
        if not path or not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                self.recents = [
                    resolve_preset_id(p)
                    for p in data.get("recents", [])
                    if resolve_preset_id(p) in PRESET_DEFINITIONS and resolve_preset_id(p) != "none"
                ][: self.max_recents]
                self.favorites = [
                    resolve_preset_id(p)
                    for p in data.get("favorites", [])
                    if resolve_preset_id(p) in PRESET_DEFINITIONS and resolve_preset_id(p) != "none"
                ]
        except Exception:
            self.recents = []
            self.favorites = []

    def save(self) -> bool:
        path = self.filepath
        if not path:
            return False
        try:
            parent = os.path.dirname(os.path.abspath(path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(
                    {"recents": self.recents[: self.max_recents], "favorites": self.favorites},
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
            return True
        except Exception:
            return False

    def record_recent(self, preset_id: str) -> None:
        canonical = resolve_preset_id(preset_id)
        if not canonical or canonical == "none" or canonical not in PRESET_DEFINITIONS:
            return
        if canonical in self.recents:
            self.recents.remove(canonical)
        self.recents.insert(0, canonical)
        self.recents = self.recents[: self.max_recents]
        self.save()

    def get_recents(self, limit: int = 8) -> list[str]:
        return [p for p in self.recents if p in PRESET_DEFINITIONS and p != "none"][: max(1, int(limit))]

    def is_favorite(self, preset_id: str) -> bool:
        return resolve_preset_id(preset_id) in self.favorites

    def toggle_favorite(self, preset_id: str) -> bool:
        canonical = resolve_preset_id(preset_id)
        if not canonical or canonical == "none" or canonical not in PRESET_DEFINITIONS:
            return False
        if canonical in self.favorites:
            self.favorites.remove(canonical)
            self.save()
            return False
        self.favorites.insert(0, canonical)
        self.save()
        return True

    def get_favorites(self) -> list[str]:
        return [p for p in self.favorites if p in PRESET_DEFINITIONS and p != "none"]


# Semantic photography intent -> boosted preset families, categories & variant cues
_SEMANTIC_CONCEPTS: list[tuple[tuple[str, ...], dict]] = [
    (
        ("nocturn", "noche", "night", "neon", "neones", "velas", "concierto", "luces", "cyberpunk", "tokyo"),
        {
            "families": ["electric_chroma_hd", "cinestill_800t", "neon_tokyo_cyber", "teal_orange_blockbuster", "hora_azul_nordica"],
            "categories": ["Cine & Nocturno"],
            "variant_cues": ["halacion", "dramatica", "suave"],
            "reason": "ideal para escena nocturna y luces puntuales",
        },
    ),
    (
        ("retrato", "portrait", "piel", "cara", "rostro", "persona", "modelo", "boda", "wedding", "moda", "fashion"),
        {
            "families": ["editorial_viva_hd", "kodak_portra_400", "retrato_piel_seda", "fuji_pro_400h", "boda_atemporal_suave", "moda_pastel_aireado", "editorial_moody_ambar"],
            "categories": ["Retrato & Moda"],
            "variant_cues": ["luminosa", "calida", "suave"],
            "reason": "tonos de piel naturales y suavidad editorial",
        },
    ),
    (
        ("paisaje", "landscape", "montana", "alpes", "naturaleza", "parque", "bosque", "arbol", "verde", "campo", "fauna", "animales"),
        {
            "families": ["moderna_definida_hd", "fuji_velvia_50", "paisaje_alpes_hd", "natgeo_wildlife_hd", "bbc_earth_golden_canopy", "mate_bosque_nordico"],
            "categories": ["Documental & Reportaje"],
            "variant_cues": ["limpia", "contraste", "intensa"],
            "reason": "detalle cristalino y verdes/cielos naturales",
        },
    ),
    (
        ("atardecer", "sunset", "dorado", "dorada", "golden", "sol", "calid", "verano", "playa", "mar", "costa", "mediterrane"),
        {
            "families": ["hora_dorada_cine", "kodak_gold_200", "verano_mediterraneo", "bbc_earth_golden_canopy", "kodachrome_64", "cinema_blade_amber"],
            "categories": ["Cine & Nocturno", "Analógico & Película"],
            "variant_cues": ["calida", "halacion", "luminosa"],
            "reason": "atmósfera cálida dorada y luces solares",
        },
    ),
    (
        ("frio", "fria", "azul", "invierno", "nieve", "niebla", "nordic", "crepusculo", "melancolic", "triste"),
        {
            "families": ["hora_azul_nordica", "mate_bosque_nordico", "arquitectura_acero_hd", "fuji_classic_chrome", "fuji_pro_400h"],
            "categories": ["Cine & Nocturno", "Artístico & Creativo"],
            "variant_cues": ["fria", "mate", "suave"],
            "reason": "paleta fría atmosférica y serena",
        },
    ),
    (
        ("analogic", "pelicula", "film", "35mm", "vintage", "retro", "nostalg", "kodak", "fuji", "agfa", "rollo"),
        {
            "families": ["kodachrome_64", "kodak_portra_400", "fuji_classic_chrome", "fuji_velvia_50", "kodak_gold_200", "agfa_vista_retro", "fuji_pro_400h"],
            "categories": ["Analógico & Película"],
            "variant_cues": ["mate", "push", "suave"],
            "reason": "emulación auténtica de película 35mm",
        },
    ),
    (
        ("cine", "cinematograf", "pelicula cine", "movie", "blockbuster", "teal", "orange", "hollywood", "sci-fi", "distopic"),
        {
            "families": ["teal_orange_blockbuster", "cinestill_800t", "cinema_blade_amber", "electric_chroma_hd", "hora_dorada_cine", "neon_tokyo_cyber"],
            "categories": ["Cine & Nocturno"],
            "variant_cues": ["dramatica", "halacion", "suave"],
            "reason": "gradación cinematográfica de estudio",
        },
    ),
    (
        ("blanco y negro", "b&n", "byn", "monocrom", "black and white", "gris", "plata", "sepia", "selenio", "leica monochrom"),
        {
            "families": ["blancoynegro_platino_hd", "tri_x_400_callejero", "ilford_hp5_suave", "bn_clave_alta_estudio", "bn_sepia_archivo", "leica_monochrom_crisp"],
            "categories": ["Blanco y Negro"],
            "variant_cues": ["contraste", "suave", "selenio"],
            "reason": "estética monocroma de cuarto oscuro",
        },
    ),
    (
        ("calle", "street", "urban", "ciudad", "arquitectura", "edificio", "documental", "reportaje", "mercado", "viaje"),
        {
            "families": ["clasica_documental_reportaje", "leica_street_crisp", "arquitectura_acero_hd", "kodachrome_64", "fuji_classic_chrome", "moderna_definida_hd"],
            "categories": ["Documental & Reportaje"],
            "variant_cues": ["contraste", "limpia", "fria"],
            "reason": "claridad documental y microcontraste urbano",
        },
    ),
    (
        ("artist", "creativ", "experimental", "lomo", "cross", "selectiv", "color selectiv", "vibrante", "pop"),
        {
            "families": ["selectivo_platino_hd", "cross_process_lomo", "electric_chroma_hd", "verano_mediterraneo", "mate_bosque_nordico"],
            "categories": ["Artístico & Creativo"],
            "variant_cues": ["intensa", "mate", "sutil"],
            "reason": "estética creativa con sello visual propio",
        },
    ),
]

_VARIANT_KEYWORD_MAP: dict[str, tuple[str, ...]] = {
    "suave": ("suave", "sutil", "delicad", "blando", "liger", "airead", "natural", "sobreexp"),
    "sutil": ("sutil", "suave", "discret", "liger"),
    "limpia": ("limpi", "natural", "neutr", "suave", "fiel"),
    "intensa": ("intens", "fuerte", "punch", "vibrante", "marcada", "potente", "impacto"),
    "contraste": ("contrast", "duro", "fuerte", "rotund", "negros profundos"),
    "push": ("push", "forzad", "contraste", "intensa"),
    "dramatica": ("dramatic", "moody", "oscur", "intens", "contraste"),
    "mate": ("mate", "lavad", "fade", "deslavad", "retro", "vintage"),
    "calida": ("calid", "dorad", "ambar", "sol", "tarde"),
    "fria": ("fri", "azul", "acero", "hielo", "pizarra"),
    "luminosa": ("luminos", "clave alta", "high key", "brillante", "clar", "pastel"),
    "halacion": ("halacion", "halo", "glow", "brillo", "neones", "focos"),
    "selenio": ("selenio", "grano", "cuarto oscuro", "virado"),
}


def _photo_fit_scores(analysis: dict | None) -> tuple[dict[str, float], dict[str, str]]:
    """Computes photo-suitability scores and human reasons per preset ID from `analyze_image` metrics."""
    scores: dict[str, float] = {}
    reasons: dict[str, str] = {}

    if not isinstance(analysis, dict) or not analysis:
        # Clean studio defaults when no analysis is available yet
        defaults = [
            ("electric_chroma_hd", 4.0, "Favorito versátil de estudio"),
            ("moderna_definida_hd", 3.8, "Nitidez HD y color natural"),
            ("editorial_viva_hd", 3.6, "Tonos piel y protección anti-quemado"),
            ("kodak_portra_400", 3.4, "Clásico analógico luminoso"),
            ("kodachrome_64", 3.2, "Carácter cálido documental"),
            ("blancoynegro_platino_hd", 3.0, "Monocromo HD de alto microcontraste"),
            ("cinestill_800t", 2.8, "Cine nocturno con halación"),
            ("teal_orange_blockbuster", 2.6, "Separación cinematográfica"),
        ]
        for pid, sc, rsn in defaults:
            scores[pid] = sc
            reasons[pid] = rsn
        return scores, reasons

    rec = resolve_preset_id(analysis.get("recommended_preset"))
    alt = resolve_preset_id(analysis.get("alternative_preset"))
    mean_luma = float(analysis.get("mean_luma", 0.45))
    shadow_ratio = float(analysis.get("shadow_ratio", 0.25))
    highlight_ratio = float(analysis.get("highlight_ratio", 0.03))
    warmth = float(analysis.get("warmth", 0.0))
    mean_sat = float(analysis.get("mean_saturation", 0.18))
    dyn_range = float(analysis.get("dynamic_range", 0.55))
    iso = analysis.get("iso")
    scene_low = _strip_accents(analysis.get("scene_type", ""))

    def _add(pid: str, pts: float, rsn: str):
        if pid in PRESET_DEFINITIONS:
            scores[pid] = scores.get(pid, 0.0) + pts
            if pid not in reasons or pts >= 1.5:
                reasons[pid] = rsn

    if rec != "none":
        _add(rec, 4.5, f"Recomendado principal para {analysis.get('scene_type', 'esta escena')}")
    if alt != "none":
        _add(alt, 3.4, "Alternativa editorial recomendada para esta escena")

    # Lighting & mood heuristics
    if mean_luma < 0.30 or "nocturn" in scene_low or "neon" in scene_low:
        _add("electric_chroma_hd", 3.0, "Resalta luces nocturnas y profundidad zafiro")
        _add("cinestill_800t", 2.9, "Halación cálida para focos y noche urbana")
        _add("cinestill_800t__halacion", 2.7, "Halación óptica reforzada para escenas nocturnas")
        _add("neon_tokyo_cyber", 2.5, "Contraste urbano nocturno índigo-magenta")
        _add("teal_orange_blockbuster", 2.2, "Separación cinematográfica en baja luz")
        _add("editorial_moody_ambar", 1.9, "Contraste dramático para clave baja")
        _add("blancoynegro_platino_hd", 1.8, "Monocromo limpio para alto contraste nocturno")
    elif "retrato" in scene_low or (shadow_ratio > 0.35 and warmth >= 0.0):
        _add("editorial_viva_hd", 3.1, "Piel orgánica y apertura de sombras en retrato")
        _add("kodak_portra_400", 2.9, "Tonos piel pastel y sombras cremosas")
        _add("retrato_piel_seda", 2.7, "Suavidad natural y anti-rojos para primeros planos")
        _add("fuji_pro_400h", 2.4, "Aireado pastel para luz natural")
        _add("boda_atemporal_suave", 2.1, "Blancos cremosos y calidez delicada")
        _add("bn_clave_alta_estudio", 1.9, "Retrato monocromo luminoso")
        _add("kodak_portra_400__suave", 2.2, "Portra luminoso +1 para sombras abiertas")
    elif "naturaleza" in scene_low or "parque" in scene_low:
        _add("moderna_definida_hd", 3.0, "Detalle cristalino y verdes fieles")
        _add("fuji_velvia_50", 2.8, "Diapositiva vibrante para vegetación y paisajes")
        _add("paisaje_alpes_hd", 2.7, "Antineblina y claridad para exteriores amplios")
        _add("natgeo_wildlife_hd", 2.6, "Textura HD para fauna y naturaleza")
        _add("bbc_earth_golden_canopy", 2.4, "Luz cálida de dosel forestal")
        _add("mate_bosque_nordico", 2.0, "Atmósfera mate melancólica para bosque")
    elif mean_sat > 0.25 or "urbano" in scene_low:
        _add("electric_chroma_hd", 2.9, "Potencia colores vibrantes sin quemarlos")
        _add("kodachrome_64", 2.7, "Rojos y ámbar ricos estilo clásico")
        _add("leica_street_crisp", 2.5, "Microcontraste callejero limpio")
        _add("teal_orange_blockbuster", 2.3, "Color cinematográfico urbano")
        _add("verano_mediterraneo", 2.1, "Luminosidad solar y turquesas limpios")
        _add("selectivo_platino_hd", 1.9, "Aísla tonos cálidos sobre platino")
    else:
        _add("kodachrome_64", 2.8, "Color editorial atemporal para documental")
        _add("clasica_documental_reportaje", 2.7, "Reportaje equilibrado con colores fieles")
        _add("moderna_definida_hd", 2.6, "Nitidez HD y balance cristalino")
        _add("fuji_classic_chrome", 2.5, "Documental sobrio estilo revista 35mm")
        _add("leica_street_crisp", 2.4, "Microcontraste de calle y arquitectura")
        _add("arquitectura_acero_hd", 2.2, "Estructura limpia para líneas y fachadas")
        _add("blancoynegro_platino_hd", 2.1, "Monocromo HD sin grano")
        _add("tri_x_400_callejero", 1.9, "Clásico B&N callejero con carácter")

    # Fine-tune bonuses for exposure/color/ISO nuances
    if highlight_ratio > 0.06:
        _add("editorial_viva_hd", 0.9, "Protección reforzada de altas luces")
        _add("kodak_portra_400", 0.8, "Roll-off cremoso en zonas brillantes")
        _add("boda_atemporal_suave", 0.7, "Preserva textura en blancos intensos")
    if warmth > 0.06:
        _add("hora_dorada_cine", 1.4, "Refuerza la luz cálida de atardecer presente")
        _add("kodak_gold_200", 1.2, "Realza tonos dorados cálidos")
    elif warmth < -0.05:
        _add("hora_azul_nordica", 1.4, "Acompaña la atmósfera fría azulada")
        _add("arquitectura_acero_hd", 1.0, "Armoniza con tonos fríos limpios")
    if dyn_range < 0.42:
        _add("moderna_definida_hd__intensa", 1.1, "Recupera volumen y contraste en foto plana")
        _add("paisaje_alpes_hd", 0.9, "Añade claridad y antineblina en escenas suaves")
    if iso is not None and int(iso) >= 1600:
        _add("electric_chroma_hd", 0.7, "Control limpio de ruido a ISO alto")
        _add("cinestill_800t__suave", 0.8, "Suaviza sombras en ISO alto nocturno")
        _add("ilford_hp5_suave", 0.7, "Estética B&N natural que integra bien ISO alto")

    return scores, reasons


def rank_presets_for_image(
    analysis: dict | None,
    max_results: int = 8,
    include_variants: bool = True,
) -> list[dict]:
    """
    Returns the top `max_results` curated presets tailored to the photo's `analysis` metrics,
    diversified across families so the user gets genuinely useful, distinct options.
    """
    scores, reasons = _photo_fit_scores(analysis)
    ranked_ids = sorted(scores.keys(), key=lambda p: scores[p], reverse=True)

    results: list[dict] = []
    seen_families: dict[str, int] = {}
    for pid in ranked_ids:
        meta = PRESET_DEFINITIONS.get(pid)
        if not meta or pid == "none":
            continue
        if not include_variants and meta.get("is_variant", False):
            continue
        fam = str(meta.get("base_id", pid))
        if seen_families.get(fam, 0) >= 1:
            continue
        seen_families[fam] = seen_families.get(fam, 0) + 1
        results.append(
            {
                "preset_id": pid,
                "name": meta["name"],
                "category": meta["category"],
                "base_id": fam,
                "is_variant": bool(meta.get("is_variant", False)),
                "score": round(float(scores[pid]), 2),
                "reason": reasons.get(pid, meta.get("description", "")),
            }
        )
        if len(results) >= max_results:
            break

    return results


def recommend_presets_for_query(
    query: str,
    analysis: dict | None = None,
    active_preset: str = "none",
    top_k: int = 8,
    include_variants: bool = True,
) -> list[dict]:
    """
    Hybrid semantic + photo-aware preset recommender across all 144+ presets & subvariants.
    Matches explicit names, film stocks, moods, subjects, and subvariant modifiers (suave,
    mate, intensa, cálida, fría, grano, halación, etc.), combined with photo suitability.
    """
    q_clean = _strip_accents(query).strip()
    tokens = [t for t in re.split(r"[^a-z0-9&+]+", q_clean) if len(t) >= 2]
    photo_scores, photo_reasons = _photo_fit_scores(analysis)

    # Check if user specifically asks for a variant of the currently active preset
    active_canonical = resolve_preset_id(active_preset)
    active_base = get_base_preset_id(active_canonical) if active_canonical != "none" else "none"
    asks_active_variant = active_base != "none" and any(
        w in q_clean for w in ("este preset", "este filtro", "mismo preset", "mismo filtro", "variante", "subvariante", "hazlo mas", "version mas")
    )

    # Detect explicit variant cues in query
    matched_variant_keys: set[str] = set()
    for vkey, kw_tuple in _VARIANT_KEYWORD_MAP.items():
        if any(kw in q_clean for kw in kw_tuple):
            matched_variant_keys.add(vkey)

    scored: list[tuple[float, str, str]] = []
    for pid, meta in PRESET_DEFINITIONS.items():
        if pid == "none":
            continue
        is_var = bool(meta.get("is_variant", False))
        if not include_variants and is_var:
            continue

        score = 0.0
        reason_parts: list[str] = []

        name_low = _strip_accents(meta.get("name", ""))
        cat_low = _strip_accents(meta.get("category", ""))
        desc_low = _strip_accents(meta.get("description", ""))
        tags_low = [_strip_accents(t) for t in meta.get("tags", [])]
        base_id = str(meta.get("base_id", pid))
        vkey = str(meta.get("variant_key", "base"))

        # 1. Exact ID or exact name match
        if pid in q_clean or name_low in q_clean:
            score += 18.0
            reason_parts.append("coincidencia directa por nombre")
        elif base_id in q_clean:
            score += 12.0
            reason_parts.append("misma familia solicitada")

        # 2. Concept / mood / subject semantic matching
        for kw_tuple, cfg in _SEMANTIC_CONCEPTS:
            if any(kw in q_clean for kw in kw_tuple):
                if base_id in cfg["families"]:
                    rank_pos = cfg["families"].index(base_id)
                    score += max(3.5, 8.5 - rank_pos * 0.8)
                    reason_parts.append(cfg["reason"])
                elif meta.get("category") in cfg["categories"]:
                    score += 3.0
                    reason_parts.append(cfg["reason"])
                if is_var and vkey in cfg.get("variant_cues", []):
                    score += 1.4

        # 3. Token overlap with name, category, tags, description
        for tok in tokens:
            if tok in ("para", "esta", "foto", "imagen", "quiero", "dame", "algo", "unos", "unas", "preset", "presets", "filtro", "filtros", "mejor", "pon", "aplica", "sugiere", "recomienda"):
                continue
            if tok in name_low:
                score += 4.2
            elif any(tok == tg or (len(tok) >= 4 and tok in tg) for tg in tags_low):
                score += 2.6
            elif tok in cat_low:
                score += 2.0
            elif len(tok) >= 4 and tok in desc_low:
                score += 1.2

        # 4. Explicit subvariant cue boost
        if matched_variant_keys:
            if is_var and vkey in matched_variant_keys:
                score += 5.2
                reason_parts.append(f"subvariante {meta.get('variant_label', vkey)}")
            elif not is_var and not asks_active_variant:
                # Slight preference for the matching subvariant when user explicitly asked for mate/suave/intensa/etc.
                score -= 0.4
        else:
            # Without explicit variant modifier, slightly prefer clean master presets unless photo score favors a variant
            if not is_var:
                score += 0.9

        # 5. Active-preset variant refinement boost ("haz este preset más mate / suave / intenso")
        if asks_active_variant and base_id == active_base:
            score += 9.5
            if is_var and vkey in matched_variant_keys:
                score += 6.0
                reason_parts.append(f"subvariante {meta.get('variant_label')} del preset actual")

        # 6. Photo-suitability weighting (ensures suggestions genuinely fit THIS photo!)
        p_fit = photo_scores.get(pid, photo_scores.get(base_id, 0.0) * 0.85)
        score += p_fit * (1.2 if score < 1.0 else 0.55)
        if p_fit >= 2.0 and not reason_parts:
            reason_parts.append(photo_reasons.get(pid, photo_reasons.get(base_id, "encaja con la luz y escena de la foto")))

        if score > 0.1:
            # Deduplicate reasons
            uniq_rsn = list(dict.fromkeys(reason_parts))
            reason_str = "; ".join(uniq_rsn[:2]) if uniq_rsn else meta.get("description", "")
            scored.append((score, pid, reason_str))

    scored.sort(key=lambda item: item[0], reverse=True)

    # Diversify results across families unless user specifically asked for variants of one family
    results: list[dict] = []
    family_counts: dict[str, int] = {}
    max_per_family = 3 if asks_active_variant else 1
    for sc, pid, rsn in scored:
        meta = PRESET_DEFINITIONS[pid]
        fam = str(meta.get("base_id", pid))
        if family_counts.get(fam, 0) >= max_per_family:
            continue
        family_counts[fam] = family_counts.get(fam, 0) + 1
        results.append(
            {
                "preset_id": pid,
                "name": meta["name"],
                "category": meta["category"],
                "base_id": fam,
                "is_variant": bool(meta.get("is_variant", False)),
                "variant_label": meta.get("variant_label", "Estándar"),
                "score": round(float(sc), 2),
                "reason": rsn,
            }
        )
        if len(results) >= top_k:
            break

    return results
