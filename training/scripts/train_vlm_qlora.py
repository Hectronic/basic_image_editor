#!/usr/bin/env python3
"""
Fine-Tuning QLoRA 4-bit Multimodal para Lumen Visión (`Qwen/Qwen2.5-VL-3B-Instruct`)
optimizado para GPUs de 6 GB VRAM (RTX 3060 Laptop):
- Cuantización 4-bit NF4 (`bitsandbytes`) + optimizador `paged_adamw_8bit`
- `ChunkedVLMTrainer` con cross-entropy por bloques de 64 tokens y máscara solo-asistente
  para evitar picos de VRAM con el vocabulario de ~152k tokens de Qwen2.5-VL
- `min_pixels=128*28*28`, `max_pixels=256*28*28` + gradient checkpointing
- Guarda adaptadores en `training/outputs/lumen-vision-3b-lora/`
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

TRAINING_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = TRAINING_ROOT / "data"
OUTPUTS_DIR = TRAINING_ROOT / "outputs"


def main() -> int:
    parser = argparse.ArgumentParser(description="Entrena Lumen Visión 3B con QLoRA multimodal")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--train-file", default=str(DATA_DIR / "vlm_train.jsonl"))
    parser.add_argument("--valid-file", default=str(DATA_DIR / "vlm_valid.jsonl"))
    parser.add_argument("--output-dir", default=str(OUTPUTS_DIR / "lumen-vision-3b-lora"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    args = parser.parse_args()

    try:
        import torch
        import torch.nn.functional as F
        from PIL import Image
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Qwen2_5_VLForConditionalGeneration,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        print(
            f"Faltan dependencias en training/.venv para VLM QLoRA: {exc}\n"
            "Instala transformers>=4.49, peft, bitsandbytes, accelerate, pillow y torchvision.",
            file=sys.stderr,
        )
        return 1

    train_rows = [json.loads(l) for l in Path(args.train_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    valid_rows = [json.loads(l) for l in Path(args.valid_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not train_rows:
        print("Dataset VLM vacío. Ejecuta primero export_vlm_dataset.py", file=sys.stderr)
        return 1

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    processor = AutoProcessor.from_pretrained(
        args.base_model,
        min_pixels=128 * 28 * 28,
        max_pixels=256 * 28 * 28,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.base_model,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    # Token sequence marking the start of the assistant response in Qwen2.5-VL ChatML
    assistant_marker = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def _find_subseq(seq: list[int], sub: list[int]) -> int:
        n = len(sub)
        for i in range(len(seq) - n + 1):
            if seq[i : i + n] == sub:
                return i + n
        return -1

    def collate_fn(batch: list[dict]) -> dict:
        texts: list[str] = []
        images: list[Image.Image] = []
        for item in batch:
            msgs = item["messages"]
            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))
            for turn in msgs:
                content = turn.get("content")
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "image":
                            with Image.open(part["image"]) as im:
                                images.append(im.convert("RGB"))
        enc = processor(text=texts, images=images, padding=True, return_tensors="pt")
        labels = enc["input_ids"].clone()
        pad_id = processor.tokenizer.pad_token_id
        for row_idx in range(labels.size(0)):
            ids_list = labels[row_idx].tolist()
            start_pos = _find_subseq(ids_list, assistant_marker)
            if start_pos > 0:
                labels[row_idx, :start_pos] = -100
            if pad_id is not None:
                labels[row_idx, labels[row_idx] == pad_id] = -100
        enc["labels"] = labels
        return enc

    class ChunkedVLMTrainer(Trainer):
        """Slices `logits_to_keep` to only assistant tokens and chunks CE to avoid 152k-vocab OOM on 6 GB GPUs."""

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.get("labels")
            inputs_no_labels = {k: v for k, v in inputs.items() if k != "labels"}

            if labels is None:
                outputs = model(**inputs_no_labels, use_cache=False)
                loss = outputs.loss
                return (loss, outputs) if return_outputs else loss

            # Find earliest assistant token so lm_head + fp32 cast NEVER materialize full-prompt logits
            valid_mask = labels != -100
            if valid_mask.any():
                first_pos = int(valid_mask.nonzero(as_tuple=False)[:, 1].min().item())
                keep_start = max(0, first_pos - 1)
            else:
                keep_start = 0

            seq_len = labels.size(1)
            outputs = model(
                **inputs_no_labels,
                use_cache=False,
                logits_to_keep=slice(keep_start, seq_len),
            )

            logits = outputs.logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., keep_start + 1 :].contiguous()

            chunk_size = 64
            s_len = shift_logits.size(1)
            total_loss = shift_logits.new_zeros((), dtype=torch.float32)
            total_tokens = 0

            for start in range(0, s_len, chunk_size):
                end = min(start + chunk_size, s_len)
                y_chunk = shift_labels[:, start:end].reshape(-1)
                valid = int((y_chunk != -100).sum().item())
                if valid == 0:
                    continue
                l_chunk = shift_logits[:, start:end, :].reshape(-1, shift_logits.size(-1))
                chunk_loss = F.cross_entropy(
                    l_chunk.float(),
                    y_chunk,
                    ignore_index=-100,
                    reduction="sum",
                )
                total_loss = total_loss + chunk_loss
                total_tokens += valid

            loss = total_loss / max(1, total_tokens)
            return (loss, outputs) if return_outputs else loss

    train_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=args.lr,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=5,
        eval_strategy="epoch" if valid_rows else "no",
        save_strategy="epoch",
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = ChunkedVLMTrainer(
        model=model,
        args=train_args,
        train_dataset=train_rows,
        eval_dataset=valid_rows or None,
        data_collator=collate_fn,
    )
    trainer.train()
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"Adaptadores Lumen Visión 3B guardados en {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
