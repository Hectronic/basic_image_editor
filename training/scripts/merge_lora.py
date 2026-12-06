#!/usr/bin/env python3
"""
Fusión FP16 en CPU de un adaptador QLoRA con el modelo base y smoke test determinista JSON.

Siempre fusiona sobre el modelo base FP16 en CPU (`device_map="cpu"`) para preservar
calidad antes de convertir a GGUF y cuantizar a Q4_K_M.

Uso:
    training/.venv/bin/python3 training/scripts/merge_lora.py \
        --adapter-dir training/outputs/photo-assistant-0.5b-qlora \
        --output-dir training/outputs/photo-assistant-0.5b-fused
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_smoke_cases(holdout_path: Path) -> list[dict]:
    """
    Carga 3 casos representativos (preset+ajustes, acción global y pregunta/no-edit)
    directamente desde test_holdout.jsonl, cuyo prompt de sistema fue generado con
    `src.processing.llm_chat_agent.build_system_prompt()`, evitando requerir OpenCV en training/.venv.
    """
    if not holdout_path.exists():
        return []
    rows = [json.loads(l) for l in holdout_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    picked: list[dict] = []
    wanted = [
        ("preset_y_geometria", lambda r: json.loads(r["messages"][-1]["content"]).get("preset") not in (None, "none")),
        ("geometria_pura", lambda r: r.get("meta", {}).get("category") == "geometry"),
        ("cero_cambios", lambda r: bool(r.get("meta", {}).get("expect_zero_edits", False))),
    ]
    for label, pred in wanted:
        for r in rows:
            if pred(r):
                picked.append({"name": label, "messages": r["messages"][:-1]})
                break
    return picked


def run_smoke_test(model: AutoModelForCausalLM, tokenizer: AutoTokenizer, holdout_path: Path) -> bool:
    print("\n=== SMOKE TEST DETERMINISTA V2 (CPU FP32) ===")
    cases = _load_smoke_cases(holdout_path)
    if not cases:
        print(f"[AVISO] No se encontró {holdout_path}; omitiendo smoke test.")
        return True

    model.eval()
    all_ok = True

    for case in cases:
        prompt = tokenizer.apply_chat_template(case["messages"], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=280,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        raw = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        try:
            parsed = json.loads(raw)
            valid = (
                isinstance(parsed, dict)
                and "reply" in parsed
                and "action" in parsed
                and isinstance(parsed.get("adjustments"), dict)
                and isinstance(parsed.get("geometry"), dict)
            )
        except Exception:
            valid = False

        status = "OK" if valid else "FALLO"
        if not valid:
            all_ok = False
        print(f"[{status}] {case['name']} ({case['messages'][-1]['content']!r}):\n  {raw}")

    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Fusiona adaptador LoRA en FP16 sobre CPU.")
    parser.add_argument("--adapter-dir", default="training/outputs/photo-assistant-0.5b-qlora")
    parser.add_argument("--base-model", default=None, help="Opcional: sobrescribe el modelo base del adapter_config.json.")
    parser.add_argument("--output-dir", default="training/outputs/photo-assistant-0.5b-fused")
    parser.add_argument("--holdout-file", default="training/data/test_holdout.jsonl")
    parser.add_argument("--skip-smoke-test", action="store_true")
    args = parser.parse_args()

    adapter_dir = Path(args.adapter_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    peft_cfg = PeftConfig.from_pretrained(str(adapter_dir))
    base_model_id = args.base_model or peft_cfg.base_model_name_or_path
    print(f"[Merge] Base FP16: {base_model_id}")
    print(f"[Merge] Adaptador: {adapter_dir}")

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )

    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir), device_map="cpu")
    merged_model = peft_model.merge_and_unload()

    print(f"[Merge] Guardando modelo fusionado FP16 en {output_dir}...")
    merged_model.save_pretrained(str(output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(output_dir))
    print("[Merge] Modelo FP16 guardado correctamente.")

    if not args.skip_smoke_test:
        # En CPU, float32 es más estable y rápido para forward de prueba sin AVX-512 FP16
        merged_fp32 = merged_model.to(torch.float32)
        ok = run_smoke_test(merged_fp32, tokenizer, Path(args.holdout_file))
        if not ok:
            print("[AVISO] Algún caso del smoke test no produjo JSON estricto.")
            sys.exit(2)


if __name__ == "__main__":
    main()
