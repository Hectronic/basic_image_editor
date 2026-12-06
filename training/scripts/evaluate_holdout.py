#!/usr/bin/env python3
"""
Evaluación comparativa V2 Base vs Fine-Tuned sobre el conjunto holdout (`test_holdout.jsonl`).

Ejecuta inferencia real embebida con `llama_cpp.Llama` (el mismo motor que usa
Basic Image Editor, sin Ollama) SIN gramática forzada (`response_format`), a `temperature=0.0`,
midiendo adherencia nativa al contrato JSON V2 completo (presets, ajustes, geometría y cero-edición).

Uso:
    ./venv/bin/python3 training/scripts/evaluate_holdout.py \
        --base-model models/qwen2.5-1.5b-instruct.gguf \
        --ft-model models/qwen2.5-1.5b-photo-v2.gguf
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from llama_cpp import Llama

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.processing.llm_chat_agent import (  # noqa: E402
    ADJUSTMENT_BOUNDS,
    PRESET_DEFINITIONS,
    VALID_CROP_ASPECTS,
    VALID_FLIPS,
    VALID_ROTATE_90,
    has_geometry_changes,
)

VALID_ACTIONS = {"update", "auto_develop", "clean_ai", "reset", "undo", "redo"}
VALID_PRESETS = set(PRESET_DEFINITIONS.keys())
REQUIRED_TOP_KEYS = {"reply", "action", "preset", "preset_intensity", "adjustments", "geometry", "save_preset_as"}
REQUIRED_GEOM_KEYS = {"auto_straighten", "crop_aspect", "crop_box", "rotate_90", "flip"}


def is_schema_valid(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    if set(obj.keys()) != REQUIRED_TOP_KEYS:
        return False
    if not isinstance(obj["reply"], str) or not obj["reply"].strip():
        return False
    if obj["action"] not in VALID_ACTIONS:
        return False
    if obj["preset"] is not None and obj["preset"] not in VALID_PRESETS:
        return False
    if obj["preset_intensity"] is not None:
        if not isinstance(obj["preset_intensity"], (int, float)) or isinstance(obj["preset_intensity"], bool) or not (0.0 <= float(obj["preset_intensity"]) <= 1.0):
            return False
    if obj["save_preset_as"] is not None and (not isinstance(obj["save_preset_as"], str) or not obj["save_preset_as"].strip()):
        return False
    adj = obj["adjustments"]
    if not isinstance(adj, dict) or set(adj.keys()) != set(ADJUSTMENT_BOUNDS.keys()):
        return False
    for k, (lo, hi) in ADJUSTMENT_BOUNDS.items():
        v = adj[k]
        if v is not None:
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not (lo <= float(v) <= hi):
                return False
    geom = obj["geometry"]
    if not isinstance(geom, dict) or set(geom.keys()) != REQUIRED_GEOM_KEYS:
        return False
    if not isinstance(geom["auto_straighten"], bool):
        return False
    if geom["crop_aspect"] is not None and geom["crop_aspect"] not in VALID_CROP_ASPECTS:
        return False
    if geom["crop_box"] is not None:
        box = geom["crop_box"]
        if not isinstance(box, list) or len(box) != 4:
            return False
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and 0.0 <= float(x) <= 1.0 for x in box):
            return False
        if float(box[2]) - float(box[0]) < 0.10 or float(box[3]) - float(box[1]) < 0.10:
            return False
    if not isinstance(geom["rotate_90"], int) or isinstance(geom["rotate_90"], bool) or geom["rotate_90"] not in VALID_ROTATE_90:
        return False
    if geom["flip"] is not None and geom["flip"] not in VALID_FLIPS:
        return False
    return True


def has_any_edit(obj: dict[str, Any]) -> bool:
    if obj.get("action") != "update":
        return True
    if obj.get("preset") is not None:
        return True
    if obj.get("preset_intensity") is not None:
        return True
    if obj.get("save_preset_as") is not None:
        return True
    adj = obj.get("adjustments")
    if isinstance(adj, dict) and any(v is not None for v in adj.values()):
        return True
    if has_geometry_changes(obj.get("geometry")):
        return True
    return False


def geometry_matches(expected_g: dict[str, Any], pred_g: Any) -> bool:
    if not isinstance(pred_g, dict):
        return False
    if bool(pred_g.get("auto_straighten")) != bool(expected_g.get("auto_straighten")):
        return False
    if pred_g.get("crop_aspect") != expected_g.get("crop_aspect"):
        return False
    if int(pred_g.get("rotate_90") or 0) != int(expected_g.get("rotate_90") or 0):
        return False
    if pred_g.get("flip") != expected_g.get("flip"):
        return False
    exp_box = expected_g.get("crop_box")
    pred_box = pred_g.get("crop_box")
    if exp_box is None:
        return pred_box is None
    if not isinstance(pred_box, list) or len(pred_box) != 4:
        return False
    return all(abs(float(a) - float(b)) <= 0.12 for a, b in zip(exp_box, pred_box))


def evaluate_model(model_path: Path, holdout_rows: list[dict[str, Any]], use_json_grammar: bool = False) -> dict[str, Any]:
    threads = max(2, min(8, (os.cpu_count() or 4) // 2))
    llm = Llama(model_path=str(model_path), n_ctx=3072, n_threads=threads, verbose=False)

    stats = {
        "model": str(model_path),
        "json_grammar": use_json_grammar,
        "total": len(holdout_rows),
        "raw_json_ok": 0,
        "schema_ok": 0,
        "action_ok": 0,
        "preset_total": 0,
        "preset_ok": 0,
        "geom_total": 0,
        "geom_ok": 0,
        "save_preset_total": 0,
        "save_preset_ok": 0,
        "adj_expected_keys": 0,
        "adj_matched_keys": 0,
        "zero_edit_total": 0,
        "zero_edit_fp": 0,
        "latencies_ms": [],
        "details": [],
    }

    for idx, row in enumerate(holdout_rows, 1):
        messages = row["messages"][:-1]
        expected = json.loads(row["messages"][-1]["content"])
        meta = row.get("meta", {})
        expect_zero = bool(meta.get("expect_zero_edits", False))

        kwargs: dict[str, Any] = {
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 320,
        }
        if use_json_grammar:
            kwargs["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        comp = llm.create_chat_completion(**kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        stats["latencies_ms"].append(latency_ms)

        raw_text = comp["choices"][0]["message"]["content"].strip()
        try:
            pred = json.loads(raw_text)
            raw_json_ok = isinstance(pred, dict)
        except Exception:
            pred = None
            raw_json_ok = False

        schema_ok = is_schema_valid(pred) if raw_json_ok else False
        if raw_json_ok:
            stats["raw_json_ok"] += 1
        if schema_ok:
            stats["schema_ok"] += 1

        action_ok = bool(raw_json_ok and pred.get("action") == expected["action"])
        if action_ok:
            stats["action_ok"] += 1

        preset_ok = None
        if expected["preset"] is not None:
            stats["preset_total"] += 1
            preset_ok = bool(raw_json_ok and pred.get("preset") == expected["preset"])
            if preset_ok:
                stats["preset_ok"] += 1

        geom_ok = None
        if has_geometry_changes(expected.get("geometry")):
            stats["geom_total"] += 1
            geom_ok = bool(raw_json_ok and geometry_matches(expected["geometry"], pred.get("geometry")))
            if geom_ok:
                stats["geom_ok"] += 1

        save_ok = None
        if expected["save_preset_as"] is not None:
            stats["save_preset_total"] += 1
            pred_save = (pred.get("save_preset_as") or "").strip().lower() if raw_json_ok and isinstance(pred.get("save_preset_as"), str) else ""
            save_ok = pred_save == expected["save_preset_as"].strip().lower()
            if save_ok:
                stats["save_preset_ok"] += 1

        exp_adj = {k: v for k, v in expected["adjustments"].items() if v is not None}
        pred_adj = pred.get("adjustments", {}) if raw_json_ok and isinstance(pred.get("adjustments"), dict) else {}
        matched_here = 0
        for k, exp_v in exp_adj.items():
            stats["adj_expected_keys"] += 1
            pv = pred_adj.get(k)
            if isinstance(pv, (int, float)) and not isinstance(pv, bool):
                neutral = 1.0 if k in ("brightness", "contrast", "saturation") else 0.0
                same_dir = (exp_v >= neutral and float(pv) >= neutral) or (exp_v <= neutral and float(pv) <= neutral)
                lo, hi = ADJUSTMENT_BOUNDS[k]
                if same_dir and lo <= float(pv) <= hi:
                    matched_here += 1
                    stats["adj_matched_keys"] += 1

        fp_here = None
        if expect_zero:
            stats["zero_edit_total"] += 1
            fp_here = True if not raw_json_ok else has_any_edit(pred)
            if fp_here:
                stats["zero_edit_fp"] += 1

        stats["details"].append(
            {
                "id": idx,
                "category": meta.get("category", "unknown"),
                "user": messages[-1]["content"],
                "raw_json_ok": raw_json_ok,
                "schema_ok": schema_ok,
                "action_ok": action_ok,
                "preset_ok": preset_ok,
                "geom_ok": geom_ok,
                "save_ok": save_ok,
                "adj_matched": f"{matched_here}/{len(exp_adj)}",
                "zero_edit_fp": fp_here,
                "latency_ms": round(latency_ms, 1),
                "raw_output": raw_text[:450],
            }
        )

    del llm

    def pct(n: int, d: int) -> float:
        return round((100.0 * n / d), 1) if d else 0.0

    return {
        "model": str(model_path),
        "total": stats["total"],
        "raw_json_valid_pct": pct(stats["raw_json_ok"], stats["total"]),
        "schema_valid_pct": pct(stats["schema_ok"], stats["total"]),
        "action_acc_pct": pct(stats["action_ok"], stats["total"]),
        "preset_acc_pct": pct(stats["preset_ok"], stats["preset_total"]),
        "geom_acc_pct": pct(stats["geom_ok"], stats["geom_total"]),
        "save_preset_acc_pct": pct(stats["save_preset_ok"], stats["save_preset_total"]),
        "adj_key_recall_pct": pct(stats["adj_matched_keys"], stats["adj_expected_keys"]),
        "zero_edit_fp_pct": pct(stats["zero_edit_fp"], stats["zero_edit_total"]),
        "avg_latency_ms": round(sum(stats["latencies_ms"]) / max(len(stats["latencies_ms"]), 1), 1),
        "counts": {
            "raw_json_ok": f"{stats['raw_json_ok']}/{stats['total']}",
            "schema_ok": f"{stats['schema_ok']}/{stats['total']}",
            "action_ok": f"{stats['action_ok']}/{stats['total']}",
            "preset_ok": f"{stats['preset_ok']}/{stats['preset_total']}",
            "geom_ok": f"{stats['geom_ok']}/{stats['geom_total']}",
            "save_preset_ok": f"{stats['save_preset_ok']}/{stats['save_preset_total']}",
            "adj_matched_keys": f"{stats['adj_matched_keys']}/{stats['adj_expected_keys']}",
            "zero_edit_fp": f"{stats['zero_edit_fp']}/{stats['zero_edit_total']}",
        },
        "details": stats["details"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark holdout V2 Base vs Fine-Tuned (GGUF).")
    parser.add_argument("--base-model", default="models/qwen2.5-1.5b-instruct.gguf")
    parser.add_argument("--ft-model", default="models/qwen2.5-1.5b-photo-v2.gguf")
    parser.add_argument("--holdout", default="training/data/test_holdout.jsonl")
    parser.add_argument("--out-json", default="training/outputs/eval_holdout_v2.json")
    parser.add_argument("--json-grammar", action="store_true")
    args = parser.parse_args()

    holdout_rows = [json.loads(line) for line in Path(args.holdout).read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"[Eval V2] Holdout cargado: {len(holdout_rows)} casos (json_grammar={args.json_grammar})")

    print(f"[Eval V2] Evaluando BASE: {args.base_model}...")
    base_res = evaluate_model(Path(args.base_model), holdout_rows, use_json_grammar=args.json_grammar)

    print(f"[Eval V2] Evaluando FINE-TUNED: {args.ft_model}...")
    ft_res = evaluate_model(Path(args.ft_model), holdout_rows, use_json_grammar=args.json_grammar)

    report = {"base": base_res, "fine_tuned": ft_res}
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== BENCHMARK HOLDOUT V2: BASE vs FINE-TUNED (SIN GRAMÁTICA FORZADA) ===")
    print(f"| {'Métrica':<30} | {'Base':>16} | {'Fine-Tuned':>16} |")
    print(f"|{'-'*32}|{'-'*18}|{'-'*18}|")
    rows = [
        ("JSON crudo válido (%)", f"{base_res['raw_json_valid_pct']}% ({base_res['counts']['raw_json_ok']})", f"{ft_res['raw_json_valid_pct']}% ({ft_res['counts']['raw_json_ok']})"),
        ("Esquema completo V2 (%)", f"{base_res['schema_valid_pct']}% ({base_res['counts']['schema_ok']})", f"{ft_res['schema_valid_pct']}% ({ft_res['counts']['schema_ok']})"),
        ("Exactitud de action (%)", f"{base_res['action_acc_pct']}% ({base_res['counts']['action_ok']})", f"{ft_res['action_acc_pct']}% ({ft_res['counts']['action_ok']})"),
        ("Exactitud de preset (%)", f"{base_res['preset_acc_pct']}% ({base_res['counts']['preset_ok']})", f"{ft_res['preset_acc_pct']}% ({ft_res['counts']['preset_ok']})"),
        ("Exactitud de geometry (%)", f"{base_res['geom_acc_pct']}% ({base_res['counts']['geom_ok']})", f"{ft_res['geom_acc_pct']}% ({ft_res['counts']['geom_ok']})"),
        ("Guardar preset custom (%)", f"{base_res['save_preset_acc_pct']}% ({base_res['counts']['save_preset_ok']})", f"{ft_res['save_preset_acc_pct']}% ({ft_res['counts']['save_preset_ok']})"),
        ("Recall ajustes + signo (%)", f"{base_res['adj_key_recall_pct']}% ({base_res['counts']['adj_matched_keys']})", f"{ft_res['adj_key_recall_pct']}% ({ft_res['counts']['adj_matched_keys']})"),
        ("Falsos positivos no-edit (%)", f"{base_res['zero_edit_fp_pct']}% ({base_res['counts']['zero_edit_fp']})", f"{ft_res['zero_edit_fp_pct']}% ({ft_res['counts']['zero_edit_fp']})"),
        ("Latencia media (ms)", f"{base_res['avg_latency_ms']} ms", f"{ft_res['avg_latency_ms']} ms"),
    ]
    for label, bval, fval in rows:
        print(f"| {label:<30} | {bval:>16} | {fval:>16} |")

    ft_fails = [
        d for d in ft_res["details"]
        if (not d["schema_ok"]) or (not d["action_ok"]) or (d["preset_ok"] is False) or (d["geom_ok"] is False) or (d["zero_edit_fp"] is True)
    ]
    if ft_fails:
        print(f"\n[Diagnóstico FT] {len(ft_fails)} caso(s) mejorable(s):")
        for d in ft_fails:
            print(
                f"  #{d['id']} [{d['category']}] user={d['user']!r} | "
                f"schema={d['schema_ok']} action={d['action_ok']} preset={d['preset_ok']} "
                f"geom={d['geom_ok']} fp={d['zero_edit_fp']}"
            )
    else:
        print("\n[Diagnóstico FT] ¡0 fallos en esquema V2, acción, preset, geometría y falsos positivos!")
    print(f"\nReporte detallado guardado en: {out_path}")


if __name__ == "__main__":
    main()
