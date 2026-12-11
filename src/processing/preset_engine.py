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

import copy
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


# Canonical ordered categories shared consistently across Preset Dock, Menu, Batch Dialog, and CLI
PRESET_CATEGORY_ORDER: tuple[str, ...] = (
    "Base",
    "Destacados",
    "Documental & Reportaje",
    "Analógico & Película",
    "Cine & Nocturno",
    "Retrato & Moda",
    "Blanco y Negro",
    "Artístico & Creativo",
    "Personalizado",
)

PRESET_CATEGORY_ICONS: dict[str, str] = {
    "Base": "📷",
    "Destacados": "★",
    "Documental & Reportaje": "🗞️",
    "Analógico & Película": "🎞️",
    "Cine & Nocturno": "🎬",
    "Retrato & Moda": "👤",
    "Blanco y Negro": "◐",
    "Artístico & Creativo": "🎨",
    "Personalizado": "✨",
}

# Canonical GUI/CLI ID -> key inside presets_catalog.json
_CATALOG_KEY_MAP: dict[str, str] = {
    # Destacados
    "electric_chroma_hd": "electric_chroma_hd",
    "moderna_definida_hd": "moderna_definida_hd",
    "editorial_viva_hd": "editorial_viva_intima_hd",
    # Documental & Reportaje
    "clasica_documental_reportaje": "clasica_documental_reportaje",
    "natgeo_wildlife_hd": "natgeo_wildlife_hd",
    "leica_street_crisp": "leica_street_crisp",
    "arquitectura_acero_hd": "arquitectura_acero_hd",
    "paisaje_alpes_hd": "paisaje_alpes_hd",
    # Analógico & Película
    "kodachrome_64": "kodachrome_64_cine",
    "kodak_portra_400": "kodak_portra_400",
    "fuji_velvia_50": "fuji_velvia_50",
    "fuji_classic_chrome": "fuji_classic_chrome",
    "kodak_gold_200": "kodak_gold_200",
    "agfa_vista_retro": "agfa_vista_retro",
    "fuji_pro_400h": "fuji_pro_400h",
    # Cine & Nocturno
    "cinestill_800t": "cinestill_800t_halacion",
    "bbc_earth_golden_canopy": "bbc_earth_golden_canopy",
    "teal_orange_blockbuster": "teal_orange_blockbuster",
    "neon_tokyo_cyber": "neon_tokyo_cyber",
    "hora_dorada_cine": "hora_dorada_cine",
    "hora_azul_nordica": "hora_azul_nordica",
    "cinema_blade_amber": "cinema_blade_amber",
    # Retrato & Moda
    "retrato_piel_seda": "retrato_piel_seda",
    "moda_pastel_aireado": "moda_pastel_aireado",
    "editorial_moody_ambar": "editorial_moody_ambar",
    "boda_atemporal_suave": "boda_atemporal_suave",
    # Blanco y Negro
    "blancoynegro_platino_hd": "blancoynegro_platino_hd",
    "tri_x_400_callejero": "tri_x_400_callejero",
    "ilford_hp5_suave": "ilford_hp5_suave",
    "bn_clave_alta_estudio": "bn_clave_alta_estudio",
    "bn_sepia_archivo": "bn_sepia_archivo",
    "leica_monochrom_crisp": "leica_monochrom_crisp",
    # Artístico & Creativo
    "selectivo_platino_hd": "selectivo_platino_hd",
    "cross_process_lomo": "cross_process_lomo",
    "mate_bosque_nordico": "mate_bosque_nordico",
    "verano_mediterraneo": "verano_mediterraneo",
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
    "leica_street": "leica_street_crisp",
    "arquitectura_acero": "arquitectura_acero_hd",
    "portra_400": "kodak_portra_400",
    "portra": "kodak_portra_400",
    "velvia_50": "fuji_velvia_50",
    "velvia": "fuji_velvia_50",
    "classic_chrome": "fuji_classic_chrome",
    "gold_200": "kodak_gold_200",
    "agfa_vista": "agfa_vista_retro",
    "teal_orange": "teal_orange_blockbuster",
    "neon_tokyo": "neon_tokyo_cyber",
    "golden_hour": "hora_dorada_cine",
    "hora_dorada": "hora_dorada_cine",
    "hora_azul": "hora_azul_nordica",
    "blue_hour": "hora_azul_nordica",
    "piel_seda": "retrato_piel_seda",
    "moda_pastel": "moda_pastel_aireado",
    "moody_ambar": "editorial_moody_ambar",
    "boda_atemporal": "boda_atemporal_suave",
    "tri_x": "tri_x_400_callejero",
    "trix_400": "tri_x_400_callejero",
    "ilford_hp5": "ilford_hp5_suave",
    "hp5": "ilford_hp5_suave",
    "bn_high_key": "bn_clave_alta_estudio",
    "bn_sepia": "bn_sepia_archivo",
    "sepia": "bn_sepia_archivo",
    "cross_process": "cross_process_lomo",
    "lomo": "cross_process_lomo",
    "bosque_nordico": "mate_bosque_nordico",
    "mediterraneo": "verano_mediterraneo",
    "pro_400h": "fuji_pro_400h",
    "fuji_400h": "fuji_pro_400h",
    "alpes": "paisaje_alpes_hd",
    "paisaje_alpes": "paisaje_alpes_hd",
    "blade_amber": "cinema_blade_amber",
    "cine_ambar": "cinema_blade_amber",
    "leica_monochrom": "leica_monochrom_crisp",
    "monochrom": "leica_monochrom_crisp",
    "tal_cual": "none",
}


PRESET_DEFINITIONS = OrderedDict(
    [
        # --- Base ---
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
        # --- Destacados ---
        (
            "electric_chroma_hd",
            {
                "id": "electric_chroma_hd",
                "name": "Electric Chroma HD",
                "badge": "★ Favorito #1",
                "category": "Destacados",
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
                "category": "Destacados",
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
                "category": "Destacados",
                "description": (
                    "Luz dorada envolvente, tonos de piel orgánicos, apertura de sombras "
                    "y protección reforzada en rojos y telas saturadas."
                ),
                "best_for": ["Retratos", "Contraluz", "Velas y telas rojas", "Parques"],
            },
        ),
        # --- Documental & Reportaje ---
        (
            "clasica_documental_reportaje",
            {
                "id": "clasica_documental_reportaje",
                "name": "Clásica Documental / Reportaje",
                "badge": "Editorial",
                "category": "Documental & Reportaje",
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
                "category": "Documental & Reportaje",
                "description": (
                    "Micro-contraste de reportaje, verdes orgánicos, negros sólidos "
                    "y enfoque HD reforzado para pelaje, plumas, corteza y mercado."
                ),
                "best_for": ["Fauna y parques", "Mercados", "Naturaleza urbana"],
            },
        ),
        (
            "leica_street_crisp",
            {
                "id": "leica_street_crisp",
                "name": "Leica Street Crisp",
                "badge": "Callejero",
                "category": "Documental & Reportaje",
                "description": (
                    "Microcontraste callejero nítido con sombras azul acero, negros rotundos "
                    "y acentos cromáticos limpios sin grano."
                ),
                "best_for": ["Fotografía callejera", "Sombras urbanas", "Fachadas europeas"],
            },
        ),
        (
            "arquitectura_acero_hd",
            {
                "id": "arquitectura_acero_hd",
                "name": "Arquitectura & Acero HD",
                "badge": "Estructural",
                "category": "Documental & Reportaje",
                "description": (
                    "Claridad estructural intensa, antineblina limpia y balance neutro-frío "
                    "para resaltar piedra, vidrio, acero y líneas geométricas."
                ),
                "best_for": ["Arquitectura", "Puentes", "Interiores modernos", "Geometría"],
            },
        ),
        (
            "paisaje_alpes_hd",
            {
                "id": "paisaje_alpes_hd",
                "name": "Paisaje Alpes HD",
                "badge": "Aire Puro",
                "category": "Documental & Reportaje",
                "description": (
                    "Antineblina potente, rango dinámico amplio y detalle alpino cristalino "
                    "para montañas, lagos y grandes paisajes."
                ),
                "best_for": ["Montaña", "Paisajes", "Lagos", "Cielos abiertos"],
            },
        ),
        # --- Analógico & Película ---
        (
            "kodachrome_64",
            {
                "id": "kodachrome_64",
                "name": "Kodachrome 64 Cine",
                "badge": "Documental",
                "category": "Analógico & Película",
                "description": (
                    "Emulación clásica Kodachrome 64: rojos, ámbar y amarillos ricos, "
                    "sombras cálidas con carácter cinematográfico y cero grano."
                ),
                "best_for": ["Fotografía callejera", "Mercados", "Viajes", "Luz de tarde"],
            },
        ),
        (
            "kodak_portra_400",
            {
                "id": "kodak_portra_400",
                "name": "Kodak Portra 400",
                "badge": "Película Piel",
                "category": "Analógico & Película",
                "description": (
                    "Clásico negativo color 35mm: tonos piel cálidos pastel, sombras abiertas, "
                    "altas luces cremosas y grano orgánico finísimo."
                ),
                "best_for": ["Retratos naturales", "Viajes", "Bodas", "Luz diurna"],
            },
        ),
        (
            "fuji_velvia_50",
            {
                "id": "fuji_velvia_50",
                "name": "Fujifilm Velvia 50",
                "badge": "Diapositiva",
                "category": "Analógico & Película",
                "description": (
                    "Estética de diapositiva de paisaje con verdes esmeralda profundos, "
                    "cielos saturados, negros firmes y microdetalle nítido."
                ),
                "best_for": ["Paisajes", "Montaña", "Amanecer", "Naturaleza vibrante"],
            },
        ),
        (
            "fuji_classic_chrome",
            {
                "id": "fuji_classic_chrome",
                "name": "Fujifilm Classic Chrome",
                "badge": "Sobrio 35mm",
                "category": "Analógico & Película",
                "description": (
                    "Paleta documental contenida con sombras pizarra frías, saturación sobria "
                    "y luces secas de revista clásica."
                ),
                "best_for": ["Reportaje urbano", "Crónicas de viaje", "Calle editorial"],
            },
        ),
        (
            "kodak_gold_200",
            {
                "id": "kodak_gold_200",
                "name": "Kodak Gold 200",
                "badge": "Verano 35mm",
                "category": "Analógico & Película",
                "description": (
                    "Calidez dorada veraniega de película 35mm con medios tonos miel, "
                    "sombras cálidas nostálgicas y grano fino."
                ),
                "best_for": ["Tardes soleadas", "Vacaciones", "Escenas cálidas"],
            },
        ),
        (
            "agfa_vista_retro",
            {
                "id": "agfa_vista_retro",
                "name": "Agfa Vista 400 Retro",
                "badge": "Vintage Mate",
                "category": "Analógico & Película",
                "description": (
                    "Carácter analógico retro con negros suavemente lavados mate, "
                    "sombras verdosas sutiles y luces cálidas nostálgicas."
                ),
                "best_for": ["Cafés", "Fotografía retro", "Calle casual", "Retrato vintage"],
            },
        ),
        (
            "fuji_pro_400h",
            {
                "id": "fuji_pro_400h",
                "name": "Fujifilm Pro 400H",
                "badge": "Pastel Cian",
                "category": "Analógico & Película",
                "description": (
                    "Clásico negativo profesional aireado con sombras cian-verde pastel, "
                    "piel limpia y roll-off cremoso en altas luces."
                ),
                "best_for": ["Retratos luminosos", "Bodas exterior", "Pastel 35mm"],
            },
        ),
        # --- Cine & Nocturno ---
        (
            "cinestill_800t",
            {
                "id": "cinestill_800t",
                "name": "CineStill 800T Halación",
                "badge": "Nocturno Cine",
                "category": "Cine & Nocturno",
                "description": (
                    "Estética cinematográfica de tungsteno con halación cálida ámbar-rojiza "
                    "alrededor de las altas luces y sombras azul-verdosas."
                ),
                "best_for": ["Noche urbana", "Chinatown / Neones", "Velas y focos"],
            },
        ),
        (
            "bbc_earth_golden_canopy",
            {
                "id": "bbc_earth_golden_canopy",
                "name": "BBC Earth Golden Canopy",
                "badge": "Luz Dorada",
                "category": "Cine & Nocturno",
                "description": (
                    "Atmósfera cálida de dosel dorado con sombras verde-bosque sutiles, "
                    "halo especular suave y volumen cinematográfico."
                ),
                "best_for": ["Parques y bosques", "Atardecer", "Retrato ambiental"],
            },
        ),
        (
            "teal_orange_blockbuster",
            {
                "id": "teal_orange_blockbuster",
                "name": "Cine Teal & Orange",
                "badge": "Blockbuster",
                "category": "Cine & Nocturno",
                "description": (
                    "Gradación cinematográfica icónica: sombras cian-petróleo profundas "
                    "en contraste con luces y tonos piel ámbar-naranja."
                ),
                "best_for": ["Cine urbano", "Atardecer", "Retratos dramáticos", "Acción"],
            },
        ),
        (
            "neon_tokyo_cyber",
            {
                "id": "neon_tokyo_cyber",
                "name": "Neon Tokyo Nocturno",
                "badge": "Cyberpunk",
                "category": "Cine & Nocturno",
                "description": (
                    "Atmósfera nocturna futurista con sombras índigo-violeta, "
                    "brillo especular magenta-neón y alto impacto urbano."
                ),
                "best_for": ["Noche con lluvia", "Neones", "Conciertos", "Escaparates"],
            },
        ),
        (
            "hora_dorada_cine",
            {
                "id": "hora_dorada_cine",
                "name": "Hora Dorada / Golden Hour",
                "badge": "Atardecer",
                "category": "Cine & Nocturno",
                "description": (
                    "Baño solar cálido de atardecer con halo dorado especular suave, "
                    "sombras abiertas y protección natural de altas luces."
                ),
                "best_for": ["Atardeceres", "Contraluces", "Retratos al aire libre"],
            },
        ),
        (
            "hora_azul_nordica",
            {
                "id": "hora_azul_nordica",
                "name": "Hora Azul Nórdica",
                "badge": "Crepúsculo",
                "category": "Cine & Nocturno",
                "description": (
                    "Paleta crepuscular azul hielo con sombras zafiro limpias, "
                    "luces plateadas serenas y contraste contenido."
                ),
                "best_for": ["Crepúsculo", "Nieve", "Niebla marina", "Arquitectura fría"],
            },
        ),
        (
            "cinema_blade_amber",
            {
                "id": "cinema_blade_amber",
                "name": "Cine Ámbar Distópico",
                "badge": "Sci-Fi Cine",
                "category": "Cine & Nocturno",
                "description": (
                    "Atmósfera cinematográfica cálida con niebla dorada, sombras carbón "
                    "y brillo especular ámbar envolvente."
                ),
                "best_for": ["Cine dramático", "Niebla", "Interiores con luz", "Retrato sci-fi"],
            },
        ),
        # --- Retrato & Moda ---
        (
            "retrato_piel_seda",
            {
                "id": "retrato_piel_seda",
                "name": "Retrato Piel Seda",
                "badge": "Piel Natural",
                "category": "Retrato & Moda",
                "description": (
                    "Claridad contenida para textura de piel suave, apertura de sombras delicada "
                    "y máxima protección anti-rojos en primeros planos."
                ),
                "best_for": ["Primeros planos", "Luz de ventana", "Estudio suave"],
            },
        ),
        (
            "moda_pastel_aireado",
            {
                "id": "moda_pastel_aireado",
                "name": "Moda Pastel Aireado",
                "badge": "Clave Alta",
                "category": "Retrato & Moda",
                "description": (
                    "Editorial luminoso en clave alta con negros mate suaves, "
                    "sombras muy abiertas y paleta pastel limpia."
                ),
                "best_for": ["Moda", "Lifestyle luminoso", "Interiores blancos"],
            },
        ),
        (
            "editorial_moody_ambar",
            {
                "id": "editorial_moody_ambar",
                "name": "Editorial Moody Ámbar",
                "badge": "Dramático",
                "category": "Retrato & Moda",
                "description": (
                    "Retrato de carácter en clave baja con negros profundos, "
                    "luces cálidas esculpidas y viñeta cinematográfica."
                ),
                "best_for": ["Retratos de carácter", "Luz lateral", "Gastronomía oscura"],
            },
        ),
        (
            "boda_atemporal_suave",
            {
                "id": "boda_atemporal_suave",
                "name": "Boda Atemporal Suave",
                "badge": "Romántico",
                "category": "Retrato & Moda",
                "description": (
                    "Blancos luminosos con roll-off cremoso, verdes oliva suaves "
                    "y tonos cálidos atemporales para celebraciones y exteriores."
                ),
                "best_for": ["Bodas", "Eventos", "Jardines", "Retratos románticos"],
            },
        ),
        # --- Blanco y Negro ---
        (
            "blancoynegro_platino_hd",
            {
                "id": "blancoynegro_platino_hd",
                "name": "Blanco y Negro Platino HD",
                "badge": "Monocromo HD",
                "category": "Blanco y Negro",
                "description": (
                    "Conversión monocroma al platino-paladio de alto microcontraste, "
                    "negros profundos, reflejos plateados y cero grano."
                ),
                "best_for": ["Retratos expresivos", "Arquitectura", "Geometría y sombras"],
            },
        ),
        (
            "tri_x_400_callejero",
            {
                "id": "tri_x_400_callejero",
                "name": "Kodak Tri-X 400 Callejero",
                "badge": "B&N Contraste",
                "category": "Blanco y Negro",
                "description": (
                    "Monocromo callejero clásico con filtro rojo, negros rotundos, "
                    "alto contraste y grano analógico orgánico auténtico."
                ),
                "best_for": ["Calle", "Reportaje B&N", "Retratos con carácter"],
            },
        ),
        (
            "ilford_hp5_suave",
            {
                "id": "ilford_hp5_suave",
                "name": "Ilford HP5 Plus Suave",
                "badge": "B&N Latitud",
                "category": "Blanco y Negro",
                "description": (
                    "Blanco y negro documental de amplia escala de grises, "
                    "sombras abiertas ligeramente mate y grano fino clásico."
                ),
                "best_for": ["Documental B&N", "Retrato natural", "Interiores"],
            },
        ),
        (
            "bn_clave_alta_estudio",
            {
                "id": "bn_clave_alta_estudio",
                "name": "B&N Clave Alta (High-Key)",
                "badge": "B&N Luminoso",
                "category": "Blanco y Negro",
                "description": (
                    "Monocromo luminoso y aireado con tonos de piel claros, "
                    "contraste suave y blancos puros sin grano."
                ),
                "best_for": ["Retratos luminosos", "Minimalismo", "Niebla"],
            },
        ),
        (
            "bn_sepia_archivo",
            {
                "id": "bn_sepia_archivo",
                "name": "B&N Sepia Archivo",
                "badge": "Cuarto Oscuro",
                "category": "Blanco y Negro",
                "description": (
                    "Virado cálido clásico al sepia de cuarto oscuro con viñeta suave "
                    "y grano fino atemporal."
                ),
                "best_for": ["Arquitectura histórica", "Retratos clásicos", "Nostalgia"],
            },
        ),
        (
            "leica_monochrom_crisp",
            {
                "id": "leica_monochrom_crisp",
                "name": "Leica Monochrom Puro",
                "badge": "Plata HD",
                "category": "Blanco y Negro",
                "description": (
                    "Monocromo quirúrgico de máxima definición con contraste de gelatina de plata, "
                    "negros sólidos y cero grano."
                ),
                "best_for": ["Arquitectura B&N", "Luz dura", "Retrato nítido", "Geometría"],
            },
        ),
        # --- Artístico & Creativo ---
        (
            "selectivo_platino_hd",
            {
                "id": "selectivo_platino_hd",
                "name": "Desaturado Selectivo Platino",
                "badge": "Color Selectivo",
                "category": "Artístico & Creativo",
                "description": (
                    "Fondo monocromo platino líquido que conserva intactos los tonos cálidos, "
                    "rojos, naranjas y dorados del sujeto principal."
                ),
                "best_for": ["Motos y vehículos", "Neones rojos", "Detalles urbanos"],
            },
        ),
        (
            "cross_process_lomo",
            {
                "id": "cross_process_lomo",
                "name": "Cross-Process Lomo",
                "badge": "Proceso Cruzado",
                "category": "Artístico & Creativo",
                "description": (
                    "Proceso cruzado experimental con sombras cian-esmeralda, "
                    "luces amarillo dorado, alto contraste y viñeta intensa."
                ),
                "best_for": ["Creativo", "Viajes lomo", "Conciertos", "Experimental"],
            },
        ),
        (
            "mate_bosque_nordico",
            {
                "id": "mate_bosque_nordico",
                "name": "Bosque Nórdico Mate",
                "badge": "Mate Moody",
                "category": "Artístico & Creativo",
                "description": (
                    "Negros lavados mate, verdes pino desaturados y atmósfera "
                    "melancólica escandinava para bosques y días nublados."
                ),
                "best_for": ["Bosques", "Montaña nublada", "Lluvia", "Retrato introspectivo"],
            },
        ),
        (
            "verano_mediterraneo",
            {
                "id": "verano_mediterraneo",
                "name": "Verano Mediterráneo",
                "badge": "Turquesa & Sol",
                "category": "Artístico & Creativo",
                "description": (
                    "Luz costera brillante con blancos limpios, sombras turquesa suaves "
                    "y calidez solar vibrante."
                ),
                "best_for": ["Costa y mar", "Pueblos blancos", "Viajes de verano"],
            },
        ),
    ]
)


# Category-tailored subvariant matrices (3 curated subvariants per master family -> 36 x 4 = 144 studio presets!)
_CATEGORY_SUBVARIANTS: dict[str, list[dict]] = {
    "Destacados": [
        {
            "key": "suave",
            "label": "Suave",
            "desc_suffix": "Versión suave con sombras más abiertas, contraste contenido y transiciones delicadas.",
            "tags": ["suave", "natural", "sutil"],
            "deltas": {"clarity": -0.10, "contrast": -0.08, "shadows": 0.08, "vibrance": -0.06, "fine_sharpen": -0.08},
        },
        {
            "key": "intensa",
            "label": "Intensa",
            "desc_suffix": "Versión de mayor pegada con microcontraste reforzado, negros profundos y color vibrante.",
            "tags": ["intensa", "contraste", "vibrante", "punch"],
            "deltas": {"clarity": 0.10, "contrast": 0.08, "blacks": -0.008, "vibrance": 0.10, "fine_sharpen": 0.06},
        },
        {
            "key": "calida",
            "label": "Cálida",
            "desc_suffix": "Versión con baño solar cálido dorado y altas luces envolventes.",
            "tags": ["calida", "cálida", "dorada", "atardecer"],
            "deltas": {"wb_r": 0.04, "wb_b": -0.04, "hl_rgb": [0.018, 0.008, -0.016]},
        },
    ],
    "Documental & Reportaje": [
        {
            "key": "limpia",
            "label": "Limpia",
            "desc_suffix": "Variante documental ultra limpia con sombras abiertas y fidelidad natural.",
            "tags": ["limpia", "natural", "suave"],
            "deltas": {"contrast": -0.06, "shadows": 0.08, "clarity": -0.06, "vignette": -0.05},
        },
        {
            "key": "contraste",
            "label": "Contraste",
            "desc_suffix": "Variante de reportaje con curva S marcada, negros firmes y microdetalle editorial.",
            "tags": ["contraste", "intensa", "editorial", "calle"],
            "deltas": {"contrast": 0.09, "blacks": -0.010, "clarity": 0.08, "dehaze": 0.06},
        },
        {
            "key": "fria",
            "label": "Fría Editorial",
            "desc_suffix": "Variante de balance neutro-frío con sombras pizarra de estética moderna.",
            "tags": ["fria", "fría", "azul", "editorial", "urbano"],
            "deltas": {"wb_r": -0.03, "wb_b": 0.04, "sh_rgb": [-0.010, 0.000, 0.016]},
        },
    ],
    "Analógico & Película": [
        {
            "key": "suave",
            "label": "Sobreexp. +1",
            "desc_suffix": "Variante analógica luminosa sobreexpuesta (+1 paso suave) de aspecto pastel aireado.",
            "tags": ["suave", "luminosa", "pastel", "aireada", "retrato"],
            "deltas": {"ev": 0.12, "shadows": 0.08, "contrast": -0.06, "clarity": -0.06},
        },
        {
            "key": "push",
            "label": "Push +1",
            "desc_suffix": "Variante forzada (Push +1) con contraste rotundo, negros profundos y grano más presente.",
            "tags": ["push", "intensa", "contraste", "grano", "calle"],
            "deltas": {"contrast": 0.10, "blacks": -0.012, "clarity": 0.08, "grain": 0.010},
        },
        {
            "key": "mate",
            "label": "Mate & Grano",
            "desc_suffix": "Variante nostálgica con negros mate lavados, saturación contenida y grano orgánico 35mm.",
            "tags": ["mate", "vintage", "retro", "grano", "suave"],
            "deltas": {"blacks": 0.020, "saturation": -0.06, "grain": 0.014, "vignette": 0.05},
        },
    ],
    "Cine & Nocturno": [
        {
            "key": "suave",
            "label": "Atmosférica",
            "desc_suffix": "Variante cinematográfica más abierta en sombras para preservar detalle nocturno.",
            "tags": ["suave", "atmosferica", "nocturno", "sombras"],
            "deltas": {"shadows": 0.10, "contrast": -0.06, "ev": 0.06, "vignette": -0.05},
        },
        {
            "key": "dramatica",
            "label": "Dramática",
            "desc_suffix": "Variante de alto drama cinematográfico con negros densos, viñeta intensa y contraste marcado.",
            "tags": ["dramatica", "dramática", "intensa", "oscuro", "moody", "contraste"],
            "deltas": {"blacks": -0.012, "contrast": 0.10, "vignette": 0.08, "clarity": 0.08, "ev": -0.06},
        },
        {
            "key": "halacion",
            "label": "Halación Cine",
            "desc_suffix": "Variante con halo especular óptico reforzado alrededor de focos, neones y contraluces.",
            "tags": ["halacion", "halación", "glow", "brillo", "cine", "neon"],
            "deltas": {"glow_strength": 0.16, "glow_threshold": 0.70},
        },
    ],
    "Retrato & Moda": [
        {
            "key": "luminosa",
            "label": "Luminosa",
            "desc_suffix": "Variante en clave alta luminosa para retratos aireados con piel radiante.",
            "tags": ["luminosa", "clave alta", "aireada", "suave", "retrato"],
            "deltas": {"ev": 0.12, "shadows": 0.10, "contrast": -0.05, "clarity": -0.04},
        },
        {
            "key": "calida",
            "label": "Dorada",
            "desc_suffix": "Variante cálida dorada que realza tonos de piel y luz de atardecer.",
            "tags": ["calida", "cálida", "dorada", "piel", "atardecer"],
            "deltas": {"wb_r": 0.04, "wb_b": -0.04, "hl_rgb": [0.016, 0.008, -0.012]},
        },
        {
            "key": "mate",
            "label": "Mate Editorial",
            "desc_suffix": "Variante editorial de revista con negros mate aterciopelados y microcontraste suave.",
            "tags": ["mate", "editorial", "moda", "suave"],
            "deltas": {"blacks": 0.018, "clarity": -0.06, "saturation": -0.04, "vignette": 0.04},
        },
    ],
    "Blanco y Negro": [
        {
            "key": "contraste",
            "label": "Alto Contraste",
            "desc_suffix": "Variante monocroma dramática con negros absolutos, blancos intensos y gran estructura.",
            "tags": ["contraste", "dramatica", "intensa", "oscuro", "calle"],
            "deltas": {"contrast": 0.12, "blacks": -0.014, "clarity": 0.10, "vignette": 0.06},
        },
        {
            "key": "suave",
            "label": "Grises Suaves",
            "desc_suffix": "Variante de amplia latitud tonal con grises sedosos y sombras abiertas.",
            "tags": ["suave", "mate", "retrato", "sutil"],
            "deltas": {"contrast": -0.10, "shadows": 0.10, "blacks": 0.012, "clarity": -0.08},
        },
        {
            "key": "selenio",
            "label": "Selenio & Grano",
            "desc_suffix": "Variante de cuarto oscuro con sutil virado frío al selenio y grano orgánico 35mm.",
            "tags": ["selenio", "grano", "analogico", "fria", "cuarto oscuro"],
            "deltas": {"sepia_tint": [0.006, -0.004, 0.016], "grain": 0.015, "contrast": 0.04},
        },
    ],
    "Artístico & Creativo": [
        {
            "key": "sutil",
            "label": "Sutil",
            "desc_suffix": "Variante contenida y equilibrada para un toque creativo más discreto.",
            "tags": ["sutil", "suave", "natural"],
            "deltas": {"contrast": -0.08, "vibrance": -0.10, "vignette": -0.06, "clarity": -0.06},
        },
        {
            "key": "intensa",
            "label": "Impacto",
            "desc_suffix": "Variante creativa de alto impacto cromático, contraste fuerte y presencia editorial.",
            "tags": ["intensa", "vibrante", "dramatica", "contraste"],
            "deltas": {"contrast": 0.10, "vibrance": 0.12, "clarity": 0.08, "blacks": -0.010},
        },
        {
            "key": "mate",
            "label": "Mate Vintage",
            "desc_suffix": "Variante estilizada con negros mate cinematográficos y textura fina analógica.",
            "tags": ["mate", "vintage", "retro", "grano"],
            "deltas": {"blacks": 0.022, "grain": 0.014, "saturation": -0.05},
        },
    ],
}


def _derive_variant_params(base_params: dict, deltas: dict) -> dict:
    """Applies clean bounded parametric deltas to a master studio preset parameter block."""
    p = copy.deepcopy(base_params)

    wb = list(p.get("wb_shift", [1.0, 1.0]))
    if len(wb) >= 2:
        wb[0] = round(float(np.clip(float(wb[0]) + deltas.get("wb_r", 0.0), 0.85, 1.20)), 3)
        wb[1] = round(float(np.clip(float(wb[1]) + deltas.get("wb_b", 0.0), 0.85, 1.20)), 3)
        p["wb_shift"] = wb

    p["clarity"] = round(float(np.clip(float(p.get("clarity", 0.0)) + deltas.get("clarity", 0.0), 0.0, 0.85)), 3)
    p["dehaze"] = round(float(np.clip(float(p.get("dehaze", 0.0)) + deltas.get("dehaze", 0.0), 0.0, 0.65)), 3)

    tn = dict(p.get("tone", {}))
    tn["ev"] = round(float(np.clip(float(tn.get("ev", 0.0)) + deltas.get("ev", 0.0), -0.60, 0.75)), 3)
    tn["shadows"] = round(float(np.clip(float(tn.get("shadows", 0.0)) + deltas.get("shadows", 0.0), -0.40, 0.78)), 3)
    tn["highlights"] = round(float(np.clip(float(tn.get("highlights", 0.0)) + deltas.get("highlights", 0.0), -0.50, 0.25)), 3)
    tn["blacks"] = round(float(np.clip(float(tn.get("blacks", 0.0)) + deltas.get("blacks", 0.0), -0.045, 0.055)), 4)
    tn["contrast"] = round(float(np.clip(float(tn.get("contrast", 0.0)) + deltas.get("contrast", 0.0), 0.0, 0.62)), 3)
    p["tone"] = tn

    if "color_grading" in p and isinstance(p["color_grading"], dict):
        cg = dict(p["color_grading"])
        cg["vibrance"] = round(float(np.clip(float(cg.get("vibrance", 0.0)) + deltas.get("vibrance", 0.0), -0.35, 0.68)), 3)
        cg["saturation"] = round(float(np.clip(float(cg.get("saturation", 0.0)) + deltas.get("saturation", 0.0), -0.35, 0.30)), 3)
        if "sh_rgb" in deltas:
            base_sh = list(cg.get("shadow_rgb", [0.0, 0.0, 0.0]))
            cg["shadow_rgb"] = [round(float(np.clip(base_sh[i] + deltas["sh_rgb"][i], -0.07, 0.07)), 4) for i in range(3)]
        if "hl_rgb" in deltas:
            base_hl = list(cg.get("highlight_rgb", [0.0, 0.0, 0.0]))
            cg["highlight_rgb"] = [round(float(np.clip(base_hl[i] + deltas["hl_rgb"][i], -0.07, 0.07)), 4) for i in range(3)]
        p["color_grading"] = cg

    if "sepia_tint" in deltas and isinstance(p.get("bw_conversion"), dict):
        bw = dict(p["bw_conversion"])
        bw["sepia_tint"] = list(deltas["sepia_tint"])
        p["bw_conversion"] = bw

    if "glow_strength" in deltas:
        gl = dict(p.get("specular_glow", {}))
        gl["enabled"] = True
        gl["threshold"] = float(deltas.get("glow_threshold", gl.get("threshold", 0.72)))
        gl["strength"] = round(float(np.clip(float(gl.get("strength", 0.0)) + deltas["glow_strength"], 0.08, 0.36)), 3)
        gl.setdefault("tint", [1.0, 0.72, 0.38])
        gl.setdefault("radius", 31)
        p["specular_glow"] = gl

    vg = dict(p.get("vignette", {"strength": 0.16, "feather": 0.84}))
    vg["strength"] = round(float(np.clip(float(vg.get("strength", 0.16)) + deltas.get("vignette", 0.0), 0.0, 0.48)), 3)
    p["vignette"] = vg

    gr = dict(p.get("film_grain", {"amount": 0.0}))
    gr["amount"] = round(float(np.clip(float(gr.get("amount", 0.0)) + deltas.get("grain", 0.0), 0.0, 0.045)), 4)
    p["film_grain"] = gr

    if "fine_sharpen" in deltas and isinstance(p.get("sharpen_hd"), dict):
        sh = dict(p["sharpen_hd"])
        sh["fine_amount"] = round(float(np.clip(float(sh.get("fine_amount", 0.48)) + deltas["fine_sharpen"], 0.18, 0.75)), 3)
        p["sharpen_hd"] = sh

    return p


def _load_studio_preset_params() -> dict[str, dict]:
    """Loads exact v3.1 studio parameter blocks from bundled `presets_catalog.json`."""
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
_FAMILY_VARIANTS_MAP: dict[str, list[str]] = {}


def _build_tags_for_meta(meta: dict, extra_tags: list[str] | None = None) -> list[str]:
    """Builds normalized semantic tags for fast search, Explorer tag chips, and AI matching."""
    tags: list[str] = []
    cat = meta.get("category", "").lower()
    if "blanco y negro" in cat:
        tags.extend(["b&n", "blanco y negro", "monocromo"])
    if "analógico" in cat or "película" in cat:
        tags.extend(["analogico", "pelicula", "35mm", "vintage"])
    if "cine" in cat or "nocturno" in cat:
        tags.extend(["cine", "cinematografico", "nocturno"])
    if "retrato" in cat or "moda" in cat:
        tags.extend(["retrato", "piel", "moda"])
    if "documental" in cat:
        tags.extend(["documental", "reportaje", "calle", "nitidez"])
    if "artístico" in cat:
        tags.extend(["artistico", "creativo"])
    for item in meta.get("best_for", []):
        for tok in re.split(r"[\s,/&]+", item.lower()):
            if len(tok) >= 3:
                tags.append(tok)
    if extra_tags:
        tags.extend(t.lower() for t in extra_tags)
    seen: set[str] = set()
    uniq: list[str] = []
    for t in tags:
        if t and t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


def _initialize_master_and_subvariant_catalog() -> None:
    """Enriches every master preset with family metadata/tags and registers all curated subvariants."""
    master_ids = list(PRESET_DEFINITIONS.keys())
    for pid in master_ids:
        meta = PRESET_DEFINITIONS[pid]
        meta["base_id"] = pid
        meta["is_variant"] = False
        meta["variant_key"] = "base"
        meta["variant_label"] = "Estándar"
        meta["tags"] = _build_tags_for_meta(meta)
        _FAMILY_VARIANTS_MAP[pid] = [pid]

        if pid == "none":
            continue
        cat_key = _CATALOG_KEY_MAP.get(pid, pid)
        base_params = _STUDIO_CATALOG_PARAMS.get(cat_key)
        if base_params is None:
            continue

        cat = meta.get("category", "")
        specs = _CATEGORY_SUBVARIANTS.get(cat, [])
        for spec in specs:
            vkey = spec["key"]
            vlabel = spec["label"]
            vid = f"{pid}__{vkey}"
            vparams = _derive_variant_params(base_params, spec["deltas"])
            _CATALOG_KEY_MAP[vid] = vid
            _STUDIO_CATALOG_PARAMS[vid] = vparams
            vmeta = {
                "id": vid,
                "name": f"{meta['name']} · {vlabel}",
                "badge": f"Variante · {vlabel}",
                "category": cat,
                "base_id": pid,
                "is_variant": True,
                "variant_key": vkey,
                "variant_label": vlabel,
                "description": f"{meta['name']} ({vlabel}): {spec['desc_suffix']}",
                "best_for": list(meta.get("best_for", [])),
            }
            vmeta["tags"] = _build_tags_for_meta(vmeta, extra_tags=spec.get("tags", []))
            PRESET_DEFINITIONS[vid] = vmeta
            _FAMILY_VARIANTS_MAP[pid].append(vid)


_initialize_master_and_subvariant_catalog()


def get_base_preset_id(preset_id: str) -> str:
    """Returns the master family preset ID for any master or subvariant preset ID."""
    canonical = resolve_preset_id(preset_id)
    meta = PRESET_DEFINITIONS.get(canonical)
    if meta:
        return str(meta.get("base_id", canonical))
    return canonical


def is_variant_preset(preset_id: str) -> bool:
    """Returns True if `preset_id` is a derived subvariant of a master family."""
    canonical = resolve_preset_id(preset_id)
    meta = PRESET_DEFINITIONS.get(canonical)
    return bool(meta and meta.get("is_variant", False))


def get_master_presets(include_base: bool = False, include_custom: bool = True) -> list[dict]:
    """Returns ordered list of master family preset metadata dicts (excluding subvariants)."""
    out: list[dict] = []
    for pid, meta in PRESET_DEFINITIONS.items():
        if meta.get("is_variant", False):
            continue
        if not include_base and pid == "none":
            continue
        if not include_custom and meta.get("is_custom", False):
            continue
        out.append(meta)
    return out


def get_preset_variants(preset_id: str) -> list[dict]:
    """Returns all metadata entries in the same preset family: `[master, subvar_1, subvar_2, ...]`."""
    base_id = get_base_preset_id(preset_id)
    ids = _FAMILY_VARIANTS_MAP.get(base_id)
    if not ids:
        meta = PRESET_DEFINITIONS.get(base_id)
        return [meta] if meta else []
    return [PRESET_DEFINITIONS[vid] for vid in ids if vid in PRESET_DEFINITIONS]


def get_preset_categories(include_base: bool = False) -> list[str]:
    """Returns ordered list of active preset categories present in `PRESET_DEFINITIONS`."""
    present = {meta.get("category", "Otros") for meta in PRESET_DEFINITIONS.values()}
    ordered = [c for c in PRESET_CATEGORY_ORDER if c in present and (include_base or c != "Base")]
    for c in sorted(present):
        if c not in ordered and (include_base or c != "Base"):
            ordered.append(c)
    return ordered


def get_presets_by_category(
    include_base: bool = True,
    include_variants: bool = False,
) -> OrderedDict[str, list[dict]]:
    """Groups `PRESET_DEFINITIONS` metadata entries by canonical category order."""
    grouped: OrderedDict[str, list[dict]] = OrderedDict()
    for cat in get_preset_categories(include_base=include_base):
        grouped[cat] = []
    for pid, meta in PRESET_DEFINITIONS.items():
        if not include_variants and meta.get("is_variant", False):
            continue
        cat = meta.get("category", "Otros")
        if not include_base and cat == "Base":
            continue
        grouped.setdefault(cat, []).append(meta)
    return grouped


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
        "base_id": preset_id,
        "is_variant": False,
        "variant_key": "base",
        "variant_label": "Estándar",
        "tags": ["personalizado", "custom", name.lower()],
        "description": description,
        "best_for": ["Edición por Chat", "Personalizado"],
        "is_custom": True,
        "recipe": clean_recipe,
    }
    _FAMILY_VARIANTS_MAP[preset_id] = [preset_id]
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
