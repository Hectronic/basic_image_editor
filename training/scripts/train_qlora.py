#!/usr/bin/env python3
"""
Entrenamiento QLoRA (4-bit NF4 + LoRA) para el Asistente Fotográfico de Basic Image Editor.

Optimizado para GPU doméstica de 6 GB VRAM (ej. NVIDIA RTX 3060 Laptop) usando:
- Cuantización 4-bit NF4 con doble cuantización (bitsandbytes)
- ChunkedSFTTrainer (cross-entropy por bloques de 128 tokens para vocabulario ~152k de Qwen 2.5)
- Assistant-only loss (enmascara prompt de sistema y turnos de usuario con -100)
- Gradient checkpointing + paged_adamw_8bit + bf16/fp16 automático

Uso:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    training/.venv/bin/python3 training/scripts/train_qlora.py \
        --model Qwen/Qwen2.5-0.5B-Instruct \
        --train-file training/data/train.jsonl \
        --valid-file training/data/valid.jsonl \
        --output-dir training/outputs/photo-assistant-0.5b-qlora
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
from trl import SFTConfig, SFTTrainer


class ThermalSafetyCallback(TrainerCallback):
    """
    Control térmico activo para GPUs portátiles (ej. RTX 3060 Laptop 60W):
    - Pausa breve entre pasos (`cooldown_ms`)
    - Monitoriza la temperatura real vía `nvidia-smi` cada 3 pasos; si alcanza `max_temp_c`
      (por defecto 77 °C), pausa en ciclos cortos hasta bajar a `max_temp_c - 5` °C, evitando
      fallos `NVRM Xid 62` por sobrecarga térmica sostenida.
    """

    def __init__(self, cooldown_ms: int = 350, max_temp_c: int = 77, cache_clear_steps: int = 25) -> None:
        self.cooldown_sec = max(0, cooldown_ms) / 1000.0
        self.max_temp_c = max_temp_c
        self.resume_temp_c = max_temp_c - 5
        self.cache_clear_steps = max(1, cache_clear_steps)

    @staticmethod
    def _read_gpu_temp() -> int | None:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                text=True,
                timeout=3,
            ).strip()
            return int(out.splitlines()[0].strip())
        except Exception:
            return None

    def on_step_end(self, args, state, control, **kwargs):
        if self.cooldown_sec > 0:
            time.sleep(self.cooldown_sec)
        if state.global_step > 0 and state.global_step % self.cache_clear_steps == 0:
            torch.cuda.empty_cache()
        if self.max_temp_c > 0 and state.global_step > 0 and state.global_step % 3 == 0:
            temp = self._read_gpu_temp()
            if temp is not None and temp >= self.max_temp_c:
                torch.cuda.synchronize()
                print(f"\n[Thermal] GPU={temp}°C (>= {self.max_temp_c}°C) -> enfriando hasta <= {self.resume_temp_c}°C...")
                waited = 0
                while waited < 60:
                    time.sleep(2.0)
                    waited += 2
                    t_now = self._read_gpu_temp()
                    if t_now is None or t_now <= self.resume_temp_c:
                        print(f"[Thermal] GPU={t_now}°C tras {waited}s -> reanudando entrenamiento.")
                        break


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def tokenize_assistant_only(
    messages: list[dict[str, str]],
    tokenizer: AutoTokenizer,
    max_length: int,
) -> dict[str, list[int]]:
    """
    Tokeniza una conversación ChatML (Qwen2.5) enmascarando con -100 todos los tokens
    de sistema y usuario, de modo que el 100 % de la pérdida recaiga en las respuestas JSON
    del asistente (y su token de cierre <|im_end|>).
    """
    input_ids: list[int] = []
    labels: list[int] = []

    im_start_ids = tokenizer.encode("<|im_start|>", add_special_tokens=False)
    im_end_nl_ids = tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(im_end_id, int) or im_end_id < 0:
        im_end_id = tokenizer.eos_token_id

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        header_ids = im_start_ids + tokenizer.encode(f"{role}\n", add_special_tokens=False)
        body_ids = tokenizer.encode(content, add_special_tokens=False)
        turn_ids = header_ids + body_ids + im_end_nl_ids

        if role == "assistant":
            # Enmascaramos cabecera `<|im_start|>assistant\n`; entrenamos cuerpo + `<|im_end|>`
            turn_labels = [-100] * len(header_ids) + body_ids + [im_end_id] + [-100] * (len(im_end_nl_ids) - 1)
        else:
            turn_labels = [-100] * len(turn_ids)

        input_ids.extend(turn_ids)
        labels.extend(turn_labels)

    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]

    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class PadWithLabelsCollator:
    """Data collator que hace padding dinámico preservando -100 en labels."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


class ChunkedSFTTrainer(SFTTrainer):
    """
    SFTTrainer con cálculo de cross-entropy por bloques de 128 tokens para evitar
    picos de VRAM con el vocabulario de ~152k tokens de Qwen 2.5 en GPUs de 6 GB.
    """

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        inputs_no_labels = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**inputs_no_labels, use_cache=False)

        if labels is None:
            loss = outputs.loss
            return (loss, outputs) if return_outputs else loss

        logits = outputs.logits
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        chunk_size = 128
        seq_len = shift_logits.size(1)
        total_loss = shift_logits.new_zeros(())
        total_tokens = 0

        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            l_chunk = shift_logits[:, start:end, :].reshape(-1, shift_logits.size(-1))
            y_chunk = shift_labels[:, start:end].reshape(-1)
            valid = (y_chunk != -100).sum().item()
            if valid == 0:
                continue
            chunk_loss = F.cross_entropy(
                l_chunk.float(),
                y_chunk,
                ignore_index=-100,
                reduction="sum",
            )
            total_loss = total_loss + chunk_loss
            total_tokens += valid

        loss = total_loss / max(total_tokens, 1)
        return (loss, outputs) if return_outputs else loss


def build_tokenized_dataset(path: Path, tokenizer: AutoTokenizer, max_length: int) -> Dataset:
    rows = load_jsonl(path)
    records = [tokenize_assistant_only(r["messages"], tokenizer, max_length) for r in rows]
    lengths = [len(rec["input_ids"]) for rec in records]
    supervised = [sum(1 for x in rec["labels"] if x != -100) for rec in records]
    truncated = sum(1 for l in lengths if l >= max_length)
    print(
        f"[Dataset] {path.name}: {len(records)} ejemplos | "
        f"tokens min={min(lengths)} avg={sum(lengths)//len(lengths)} max={max(lengths)} | "
        f"tokens_asistente avg={sum(supervised)//len(supervised)} | truncados={truncated}"
    )
    return Dataset.from_list(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tuning QLoRA del Asistente Fotográfico.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="ID de modelo base en Hugging Face.")
    parser.add_argument("--train-file", default="training/data/train.jsonl", help="JSONL de entrenamiento.")
    parser.add_argument("--valid-file", default="training/data/valid.jsonl", help="JSONL de validación.")
    parser.add_argument(
        "--output-dir",
        default="training/outputs/photo-assistant-0.5b-qlora",
        help="Carpeta de salida del adaptador LoRA.",
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint", default=None, help="Ruta de checkpoint para reanudar entrenamiento.")
    parser.add_argument("--step-cooldown-ms", type=int, default=350, help="Pausa breve (ms) por paso para estabilidad térmica en GPU portátil.")
    parser.add_argument("--max-gpu-temp", type=int, default=77, help="Temperatura máxima GPU (°C) antes de pausa de enfriamiento (0=desactivar).")
    parser.add_argument("--eval-save-steps", type=int, default=0, help="Si >0, evalúa y guarda checkpoints cada N pasos en lugar de por época.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA no disponible en este intérprete. Activa training/.venv con PyTorch CUDA "
            "o usa Apple Silicon MLX (mlx_lm.lora -c training/config/lora_mlx.yaml)."
        )

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[GPU] {gpu_name} ({vram_gb:.2f} GiB VRAM) | compute_dtype={compute_dtype}")

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_ds = build_tokenized_dataset(Path(args.train_file), tokenizer, args.max_length)
    valid_ds = build_tokenized_dataset(Path(args.valid_file), tokenizer, args.max_length)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    print(f"[Modelo] Cargando {args.model} en 4-bit NF4...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Construcción de SFTConfig compatible con trl 0.12 - 0.19
    sft_params = inspect.signature(SFTConfig.__init__).parameters
    sft_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.08,
        "weight_decay": 0.01,
        "optim": "paged_adamw_8bit",
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "logging_steps": 5,
        "eval_strategy": "steps" if args.eval_save_steps > 0 else "epoch",
        "save_strategy": "steps" if args.eval_save_steps > 0 else "epoch",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "report_to": "none",
        "seed": args.seed,
        "remove_unused_columns": False,
    }
    if args.eval_save_steps > 0:
        sft_kwargs["eval_steps"] = args.eval_save_steps
        sft_kwargs["save_steps"] = args.eval_save_steps
    if "max_length" in sft_params:
        sft_kwargs["max_length"] = args.max_length
    elif "max_seq_length" in sft_params:
        sft_kwargs["max_seq_length"] = args.max_length
    if "packing" in sft_params:
        sft_kwargs["packing"] = False
    if "dataset_kwargs" in sft_params:
        sft_kwargs["dataset_kwargs"] = {"skip_prepare_dataset": True}

    training_args = SFTConfig(**sft_kwargs)

    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": valid_ds,
        "data_collator": PadWithLabelsCollator(tokenizer.pad_token_id),
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = ChunkedSFTTrainer(**trainer_kwargs)
    trainer.add_callback(
        ThermalSafetyCallback(
            cooldown_ms=args.step_cooldown_ms,
            max_temp_c=args.max_gpu_temp,
        )
    )

    t0 = time.time()
    print(f"[Entrenamiento] Iniciando QLoRA (resume={args.resume_from_checkpoint})...")
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    elapsed = time.time() - t0

    eval_metrics = trainer.evaluate()
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)

    print(f"[Guardado] Guardando adaptador LoRA + tokenizador en {output_dir}...")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    summary = {
        "base_model": args.model,
        "train_examples": len(train_ds),
        "valid_examples": len(valid_ds),
        "epochs": args.epochs,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "max_length": args.max_length,
        "train_loss": round(float(train_result.training_loss), 5),
        "eval_loss": round(float(eval_metrics.get("eval_loss", 0.0)), 5),
        "elapsed_seconds": round(elapsed, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "gpu": gpu_name,
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== RESUMEN ENTRENAMIENTO QLoRA ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
