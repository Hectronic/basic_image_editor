#!/usr/bin/env python3
"""
Generador de dataset multimodal (Visión + Texto -> JSON V2) para fine-tuning de Lumen Visión (Qwen2.5-VL-3B).

Combina:
1. Preferencias reales del usuario (`training/data/user_preferences.jsonl` + miniaturas 384px en `preference_thumbs/`)
   capturadas automáticamente al guardar versiones, exportar fotos o crear presets propios.
2. Ejemplos visuales sintéticos deterministas (opcional `--synthetic-count`, por defecto 120) generados con PIL/NumPy
   para garantizar cobertura equilibrada de escenas (nocturno, retrato, atardecer, paisaje, B&N, alto contraste)
   cuando todavía hay pocas exportaciones reales.

Salida:
- `training/data/vlm_train.jsonl`
- `training/data/vlm_valid.jsonl`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image, ImageDraw

TRAINING_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = TRAINING_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.processing.chat_feedback_store import PreferenceDatasetStore  # noqa: E402
from src.processing.llm_chat_agent import (  # noqa: E402
    ADJUSTMENT_BOUNDS,
    build_system_prompt,
    empty_geometry,
)
from src.processing.preset_engine import get_preset_metadata  # noqa: E402
from src.processing.reveal_assistant import analyze_image  # noqa: E402

DATA_DIR = TRAINING_ROOT / "data"
SYNTH_THUMBS_DIR = DATA_DIR / "vlm_synth_thumbs"
VLM_TRAIN_OUT = DATA_DIR / "vlm_train.jsonl"
VLM_VALID_OUT = DATA_DIR / "vlm_valid.jsonl"


_SYNTH_ARCHETYPES = [
    {
        "name": "night_neon",
        "bg_top": (12, 18, 42),
        "bg_bot": (18, 12, 26),
        "accent": (255, 60, 175),
        "accent2": (40, 220, 255),
        "iso": 3200,
        "preset": "cinestill_800t__halacion",
        "intensity": 0.90,
        "ev": 0.15,
        "shadows": 0.25,
        "prompts": [
            "Mira la foto y aplica el mejor preset nocturno con halación de cine",
            "¿Qué preset encaja mejor con estos neones nocturnos? Aplícalo",
        ],
    },
    {
        "name": "golden_portrait",
        "bg_top": (215, 165, 115),
        "bg_bot": (135, 95, 72),
        "accent": (245, 195, 145),
        "accent2": (255, 225, 175),
        "iso": 200,
        "preset": "kodak_portra_400__mate",
        "intensity": 0.85,
        "ev": 0.10,
        "shadows": 0.15,
        "prompts": [
            "Pon un look analógico cálido y mate que favorezca esta escena",
            "Analiza la iluminación de esta foto y aplica un preset suave de retrato",
        ],
    },
    {
        "name": "alpine_landscape",
        "bg_top": (85, 145, 215),
        "bg_bot": (55, 115, 75),
        "accent": (235, 242, 250),
        "accent2": (45, 95, 60),
        "iso": 100,
        "preset": "fuji_velvia_50",
        "intensity": 0.85,
        "ev": 0.0,
        "shadows": 0.20,
        "prompts": [
            "Realza los colores del paisaje según lo que ves en la imagen",
            "Aplica el mejor preset de paisaje para esta toma",
        ],
    },
    {
        "name": "bw_street",
        "bg_top": (95, 95, 98),
        "bg_bot": (32, 32, 35),
        "accent": (230, 230, 232),
        "accent2": (60, 60, 64),
        "iso": 1600,
        "preset": "tri_x_400_callejero",
        "intensity": 0.95,
        "ev": 0.0,
        "shadows": 0.0,
        "prompts": [
            "Convierte esta escena urbana a un blanco y negro callejero con carácter",
            "Dame un look monocromo de reportaje viendo la imagen",
        ],
    },
    {
        "name": "editorial_urban",
        "bg_top": (55, 95, 155),
        "bg_bot": (190, 120, 55),
        "accent": (240, 195, 65),
        "accent2": (45, 155, 195),
        "iso": 400,
        "preset": "electric_chroma_hd",
        "intensity": 0.90,
        "ev": 0.05,
        "shadows": 0.20,
        "prompts": [
            "Aplica el mejor preset para esta foto",
            "Mira los colores de esta escena y revélala con fuerza editorial",
        ],
    },
]


def _render_synthetic_thumb(out_path: Path, arch: dict, seed: int) -> np.ndarray:
    rng = random.Random(seed)
    w, h = 384, 256
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    top = np.array(arch["bg_top"], dtype=np.float32)
    bot = np.array(arch["bg_bot"], dtype=np.float32)
    arr = top[None, None, :] * (1.0 - yy[..., None]) + bot[None, None, :] * yy[..., None]
    noise = np.random.default_rng(seed).normal(0.0, 4.0, size=(h, w, 3)).astype(np.float32)
    u8 = np.clip(arr + noise, 0, 255).astype(np.uint8)
    im = Image.fromarray(u8, mode="RGB")
    draw = ImageDraw.Draw(im)
    x0 = rng.randint(40, 180)
    y0 = rng.randint(35, 120)
    draw.rectangle([x0, y0, x0 + rng.randint(60, 130), y0 + rng.randint(50, 100)], fill=arch["accent"])
    draw.ellipse([rng.randint(20, 280), rng.randint(20, 170), rng.randint(290, 360), rng.randint(180, 240)], fill=arch["accent2"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="JPEG", quality=88)
    return np.asarray(im, dtype=np.float32) / 255.0


def build_vlm_dataset(
    *,
    preferences_path: Path = DATA_DIR / "user_preferences.jsonl",
    thumbs_root: Path = DATA_DIR,
    synth_dir: Path = SYNTH_THUMBS_DIR,
    train_out: Path = VLM_TRAIN_OUT,
    valid_out: Path = VLM_VALID_OUT,
    synthetic_count: int = 80,
) -> dict[str, int]:
    """Builds multimodal ChatML JSONL (`vlm_train.jsonl`, `vlm_valid.jsonl`) from real + synthetic photos."""
    records: list[dict] = []

    # 1. Real user preferences with captured 384px thumbnails
    pref_store = PreferenceDatasetStore(preferences_path, thumbs_root / "preference_thumbs")
    for sft in pref_store.export_sft_examples():
        meta = sft.get("meta") or {}
        rel_thumb = meta.get("vlm_thumb")
        if not rel_thumb:
            continue
        thumb_abs = (thumbs_root / rel_thumb).resolve()
        if not thumb_abs.exists():
            continue
        msgs = sft["messages"]
        records.append(
            {
                "messages": [
                    msgs[0],
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": str(thumb_abs)},
                            {"type": "text", "text": msgs[1]["content"]},
                        ],
                    },
                    msgs[2],
                ],
                "meta": {"source": "real_user_preference", "pref_id": meta.get("pref_id")},
            }
        )

    # 2. Synthetic visual examples covering all core archetypes
    for idx in range(max(0, int(synthetic_count))):
        arch = _SYNTH_ARCHETYPES[idx % len(_SYNTH_ARCHETYPES)]
        img_path = (synth_dir / f"synth_{idx:04d}_{arch['name']}.jpg").resolve()
        rgb_f = _render_synthetic_thumb(img_path, arch, seed=1000 + idx)
        analysis = analyze_image(rgb_f, iso=arch["iso"])
        user_msg = arch["prompts"][idx % len(arch["prompts"])]
        state = {
            "active_preset": "none",
            "preset_intensity": 1.0,
            "iso": arch["iso"],
            "scene_type": analysis.get("scene_type", "Desconocida"),
            "recommended_preset": analysis.get("recommended_preset", arch["preset"]),
            "analysis": analysis,
        }
        adj = {k: None for k in ADJUSTMENT_BOUNDS}
        if abs(arch["ev"]) > 1e-4:
            adj["ev"] = arch["ev"]
        if abs(arch["shadows"]) > 1e-4:
            adj["shadows"] = arch["shadows"]

        p_name = get_preset_metadata(arch["preset"])["name"]
        payload = {
            "reply": f"Viendo la imagen, aplico {p_name} al {int(arch['intensity'] * 100)}%.",
            "action": "update",
            "preset": arch["preset"],
            "preset_intensity": arch["intensity"],
            "adjustments": adj,
            "geometry": empty_geometry(),
            "save_preset_as": None,
        }
        records.append(
            {
                "messages": [
                    {"role": "system", "content": build_system_prompt(state, user_message=user_msg)},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": str(img_path)},
                            {"type": "text", "text": user_msg},
                        ],
                    },
                    {"role": "assistant", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                "meta": {"source": "synthetic_vlm", "archetype": arch["name"]},
            }
        )

    rng = random.Random(42)
    rng.shuffle(records)
    n_valid = max(1, int(round(len(records) * 0.10))) if len(records) >= 2 else 0
    valid_split = records[:n_valid]
    train_split = records[n_valid:]

    for path, split in ((train_out, train_split), (valid_out, valid_split)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for item in split:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "total": len(records),
        "train": len(train_split),
        "valid": len(valid_split),
        "real_preferences": sum(1 for r in records if r["meta"]["source"] == "real_user_preference"),
        "synthetic": sum(1 for r in records if r["meta"]["source"] == "synthetic_vlm"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Exporta dataset multimodal para Qwen2.5-VL-3B")
    parser.add_argument("--synthetic-count", type=int, default=80, help="Ejemplos visuales sintéticos a generar")
    args = parser.parse_args()
    summary = build_vlm_dataset(synthetic_count=args.synthetic_count)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
