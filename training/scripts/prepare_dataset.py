#!/usr/bin/env python3
"""
Validador estricto V2 y generador de splits (`train.jsonl` / `valid.jsonl`).

Comprueba:
- Estructura ChatML completa (`system`, `user`, `assistant`, multi-turno válido)
- Contrato JSON V2 exacto: `reply`, `action`, `preset`, `preset_intensity`,
  los 13 `adjustments` en rango estricto (prohibido >1.0 en sliders 0..1),
  bloque completo `geometry` (`auto_straighten`, `crop_aspect`, `crop_box`, `rotate_90`, `flip`),
  y `save_preset_as`
- Para ejemplos marcados `expect_zero_edits=True`, exige CERO mutaciones
- Ingesta automática de valoraciones positivas (`rating == 1`) desde `training/data/user_feedback.jsonl`
  (excluyendo valoraciones negativas y sin valorar; exportando negativos a revisión)
- Fuga CERO contra `test_holdout.jsonl` (compara texto de usuario normalizado)
- Deduplicación y split determinista 90/10
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
from typing import Any

TRAINING_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = TRAINING_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.processing.chat_feedback_store import ChatFeedbackStore, PreferenceDatasetStore  # noqa: E402
from src.processing.llm_chat_agent import (  # noqa: E402
    ADJUSTMENT_BOUNDS,
    VALID_CROP_ASPECTS,
    VALID_FLIPS,
    VALID_ROTATE_90,
    has_geometry_changes,
)
from src.processing.preset_engine import PRESET_DEFINITIONS  # noqa: E402

DATA_DIR = TRAINING_ROOT / "data"
SEED_IN = DATA_DIR / "seed_examples.jsonl"
SYNTH_IN = DATA_DIR / "generated_synthetic.jsonl"
FEEDBACK_IN = DATA_DIR / "user_feedback.jsonl"
PREFERENCES_IN = DATA_DIR / "user_preferences.jsonl"
HOLDOUT_PATH = DATA_DIR / "test_holdout.jsonl"
TRAIN_OUT = DATA_DIR / "train.jsonl"
VALID_OUT = DATA_DIR / "valid.jsonl"
NEG_REVIEW_OUT = TRAINING_ROOT / "outputs" / "negative_feedback_review.jsonl"

VALID_V2_ACTIONS = {"update", "auto_develop", "clean_ai", "reset", "undo", "redo"}
REQUIRED_TOP_KEYS = {"reply", "action", "preset", "preset_intensity", "adjustments", "geometry", "save_preset_as"}
REQUIRED_GEOM_KEYS = {"auto_straighten", "crop_aspect", "crop_box", "rotate_90", "flip"}


def validate_assistant_payload(raw_content: str, expect_zero_edits: bool = False) -> tuple[bool, str]:
    try:
        payload = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        return False, f"JSON inválido: {exc}"
    if not isinstance(payload, dict):
        return False, "Payload no es dict"

    keys = set(payload.keys())
    if keys != REQUIRED_TOP_KEYS:
        return False, f"Claves top-level incorrectas: faltan={sorted(REQUIRED_TOP_KEYS - keys)} sobran={sorted(keys - REQUIRED_TOP_KEYS)}"

    if not isinstance(payload["reply"], str) or not payload["reply"].strip():
        return False, "reply vacío"

    if payload["action"] not in VALID_V2_ACTIONS:
        return False, f"action inválida: {payload['action']}"

    preset = payload["preset"]
    if preset is not None and preset not in PRESET_DEFINITIONS:
        return False, f"preset desconocido: {preset}"

    intensity = payload["preset_intensity"]
    if intensity is not None:
        if not isinstance(intensity, (int, float)) or isinstance(intensity, bool) or not (0.0 <= float(intensity) <= 1.0):
            return False, f"preset_intensity fuera de rango: {intensity}"

    adj = payload["adjustments"]
    if not isinstance(adj, dict) or set(adj.keys()) != set(ADJUSTMENT_BOUNDS.keys()):
        return False, "adjustments no coincide exactamente con las 13 claves v3.0"
    for k, (lo, hi) in ADJUSTMENT_BOUNDS.items():
        v = adj[k]
        if v is not None:
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not (lo <= float(v) <= hi):
                return False, f"{k}={v} fuera de rango [{lo}, {hi}]"

    geom = payload["geometry"]
    if not isinstance(geom, dict) or set(geom.keys()) != REQUIRED_GEOM_KEYS:
        return False, "geometry no coincide exactamente con las 5 claves V2"
    if not isinstance(geom["auto_straighten"], bool):
        return False, "geometry.auto_straighten debe ser bool"
    if geom["crop_aspect"] is not None and geom["crop_aspect"] not in VALID_CROP_ASPECTS:
        return False, f"geometry.crop_aspect inválido: {geom['crop_aspect']}"
    if geom["crop_box"] is not None:
        box = geom["crop_box"]
        if not isinstance(box, list) or len(box) != 4:
            return False, f"geometry.crop_box debe ser lista de 4 floats: {box}"
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and 0.0 <= float(x) <= 1.0 for x in box):
            return False, f"geometry.crop_box fuera de [0,1]: {box}"
        if float(box[2]) - float(box[0]) < 0.10 or float(box[3]) - float(box[1]) < 0.10:
            return False, f"geometry.crop_box demasiado pequeño: {box}"
    if not isinstance(geom["rotate_90"], int) or isinstance(geom["rotate_90"], bool) or geom["rotate_90"] not in VALID_ROTATE_90:
        return False, f"geometry.rotate_90 inválido: {geom['rotate_90']}"
    if geom["flip"] is not None and geom["flip"] not in VALID_FLIPS:
        return False, f"geometry.flip inválido: {geom['flip']}"

    save_as = payload["save_preset_as"]
    if save_as is not None and (not isinstance(save_as, str) or not save_as.strip()):
        return False, "save_preset_as inválido"

    if expect_zero_edits:
        if payload["action"] != "update":
            return False, "expect_zero_edits requiere action='update'"
        if payload["preset"] is not None or payload["preset_intensity"] is not None or payload["save_preset_as"] is not None:
            return False, "expect_zero_edits requiere preset/intensity/save_preset_as en null"
        if any(v is not None for v in adj.values()):
            return False, "expect_zero_edits requiere todos los adjustments en null"
        if has_geometry_changes(geom):
            return False, "expect_zero_edits requiere geometry neutro"

    return True, "ok"


def is_valid_record(obj: object) -> tuple[bool, str]:
    if not isinstance(obj, dict):
        return False, "Registro no es dict"
    messages = obj.get("messages")
    if not isinstance(messages, list) or len(messages) < 3:
        return False, "messages debe tener >= 3 turnos"
    if messages[0].get("role") != "system" or messages[-1].get("role") != "assistant":
        return False, "Roles inicio/fin inválidos"
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in {"system", "user", "assistant"}:
            return False, "Mensaje mal formado"
        if not isinstance(msg.get("content"), str) or not msg["content"].strip():
            return False, "Contenido vacío"
    expect_zero = bool((obj.get("meta") or {}).get("expect_zero_edits", False))
    return validate_assistant_payload(messages[-1]["content"], expect_zero_edits=expect_zero)


def normalize_user_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def load_holdout_user_texts(holdout_path: Path = HOLDOUT_PATH) -> set[str]:
    if not holdout_path.exists():
        return set()
    texts: set[str] = set()
    for line in holdout_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        for m in reversed(rec.get("messages", [])):
            if m.get("role") == "user":
                texts.add(normalize_user_text(m["content"]))
                break
    return texts


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def prepare_splits(
    *,
    seed_path: Path = SEED_IN,
    synth_path: Path = SYNTH_IN,
    holdout_path: Path = HOLDOUT_PATH,
    feedback_path: Path = FEEDBACK_IN,
    preferences_path: Path = PREFERENCES_IN,
    train_out: Path = TRAIN_OUT,
    valid_out: Path = VALID_OUT,
    neg_review_out: Path = NEG_REVIEW_OUT,
    include_feedback: bool = True,
) -> dict[str, Any]:
    """Valida, ingesta feedback positivo del usuario, filtra fugas holdout y genera splits 90/10."""
    holdout_rows = load_jsonl(holdout_path)
    for idx, rec in enumerate(holdout_rows):
        ok, err = is_valid_record(rec)
        if not ok:
            raise ValueError(f"ERROR en {holdout_path.name}[{idx}]: {err}")

    holdout_texts = load_holdout_user_texts(holdout_path)

    raw_rows = load_jsonl(seed_path) + load_jsonl(synth_path)

    feedback_pos_candidates: list[dict] = []
    feedback_neg_rows: list[dict] = []
    if include_feedback and feedback_path.exists():
        store = ChatFeedbackStore(feedback_path)
        feedback_pos_candidates = store.export_sft_examples(min_rating=1)
        feedback_neg_rows = store.export_negative_examples()
        if feedback_neg_rows:
            neg_review_out.parent.mkdir(parents=True, exist_ok=True)
            with neg_review_out.open("w", encoding="utf-8") as fh:
                for item in feedback_neg_rows:
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    pref_candidates: list[dict] = []
    if include_feedback and preferences_path.exists():
        pref_store = PreferenceDatasetStore(preferences_path)
        pref_candidates = pref_store.export_sft_examples()

    seen_keys: set[tuple[str, str]] = set()
    valid_rows: list[dict] = []
    rejected = 0
    filtered_holdout = 0
    feedback_pos_added = 0
    feedback_pos_rejected = 0

    def _ingest(records: list[dict], is_feedback: bool) -> None:
        nonlocal rejected, filtered_holdout, feedback_pos_added, feedback_pos_rejected
        for rec in records:
            ok, err = is_valid_record(rec)
            if not ok:
                if is_feedback:
                    feedback_pos_rejected += 1
                else:
                    rejected += 1
                    print(f"[RECHAZADO] {err}", file=sys.stderr)
                continue

            last_user = next(
                (normalize_user_text(m["content"]) for m in reversed(rec["messages"]) if m["role"] == "user"),
                "",
            )
            if last_user in holdout_texts:
                filtered_holdout += 1
                continue

            dedup_key = (last_user, rec["messages"][-1]["content"])
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            valid_rows.append({"messages": rec["messages"]})
            if is_feedback:
                feedback_pos_added += 1

    _ingest(raw_rows, is_feedback=False)
    _ingest(feedback_pos_candidates, is_feedback=True)
    _ingest(pref_candidates, is_feedback=True)

    rng = random.Random(42)
    rng.shuffle(valid_rows)

    n_valid = max(1, min(len(valid_rows) - 1, max(20, int(round(len(valid_rows) * 0.10))))) if len(valid_rows) >= 2 else 0
    valid_split = valid_rows[:n_valid]
    train_split = valid_rows[n_valid:]

    for path, split in ((train_out, train_split), (valid_out, valid_split)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for item in split:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    action_counts = Counter()
    preset_counts = Counter()
    geom_counts = Counter()
    zero_edits = 0
    save_presets = 0
    multiturn = 0

    for rec in valid_rows:
        if len(rec["messages"]) > 3:
            multiturn += 1
        p = json.loads(rec["messages"][-1]["content"])
        action_counts[p["action"]] += 1
        if p["preset"] is not None:
            preset_counts[p["preset"]] += 1
        if p["save_preset_as"] is not None:
            save_presets += 1
        g = p["geometry"]
        if g["auto_straighten"]:
            geom_counts["auto_straighten"] += 1
        if g["crop_aspect"] is not None:
            geom_counts[f"crop_{g['crop_aspect']}"] += 1
        if g["crop_box"] is not None:
            geom_counts["crop_box"] += 1
        if g["rotate_90"] != 0:
            geom_counts[f"rot_{g['rotate_90']}"] += 1
        if g["flip"] is not None:
            geom_counts[f"flip_{g['flip']}"] += 1
        if (
            p["action"] == "update"
            and p["preset"] is None
            and p["preset_intensity"] is None
            and p["save_preset_as"] is None
            and all(v is None for v in p["adjustments"].values())
            and not has_geometry_changes(g)
        ):
            zero_edits += 1

    return {
        "train": len(train_split),
        "valid": len(valid_split),
        "unique": len(valid_rows),
        "holdout": len(holdout_rows),
        "rejected": rejected,
        "filtered_holdout": filtered_holdout,
        "feedback_pos_added": feedback_pos_added,
        "feedback_pos_rejected": feedback_pos_rejected,
        "feedback_neg_review": len(feedback_neg_rows),
        "zero_edits": zero_edits,
        "save_presets": save_presets,
        "multiturn": multiturn,
        "actions": dict(action_counts),
        "presets": dict(preset_counts),
        "geometry": dict(geom_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepara y valida el dataset V2 (incluyendo valoraciones positivas locales).")
    parser.add_argument("--feedback-file", default=str(FEEDBACK_IN))
    parser.add_argument("--no-feedback", action="store_true", help="Omitir user_feedback.jsonl")
    args = parser.parse_args()

    stats = prepare_splits(
        feedback_path=Path(args.feedback_file),
        include_feedback=not args.no_feedback,
    )
    print(
        f"Dataset V2 preparado OK: {stats['train']} train, {stats['valid']} valid "
        f"({stats['unique']} únicos | holdout={stats['holdout']} | rechazados={stats['rejected']}, "
        f"filtrados_holdout={stats['filtered_holdout']}, zero_edits={stats['zero_edits']}, "
        f"save_presets={stats['save_presets']}, multiturn={stats['multiturn']}, "
        f"user_feedback_pos={stats['feedback_pos_added']}, user_feedback_neg_review={stats['feedback_neg_review']})"
    )
    print(f"Distribución acciones: {stats['actions']}")
    print(f"Distribución presets: {stats['presets']}")
    print(f"Distribución geometría: {stats['geometry']}")

    if stats["rejected"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
