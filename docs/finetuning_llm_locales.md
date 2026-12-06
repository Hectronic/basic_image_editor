# 🧠 Guía Reutilizable de Fine-Tuning de Modelos LLM Pequeños (0.5B–3B) para Ejecución Local

> **Propósito y alcance:** Guía técnica reutilizable e independiente del dominio para **diseñar, entrenar, fusionar, cuantizar y desplegar** un modelo de lenguaje pequeño especializado (asistente conversacional, extractor estructurado, copiloto local, etc.) capaz de ejecutarse **100 % en local** en escritorio (`llama-cpp-python` / Ollama / `llama.cpp`), navegador (WebGPU / CPU WebAssembly) o móvil. Incluye buenas prácticas de higiene Git, contratos SDD/OpenSpec y seguridad (DLP / anti *prompt-injection*).
>
> 💡 **Para ver cómo se aplica exactamente en este proyecto (`Basic Image Editor`), consulta [como_funciona_finetuning.md](./como_funciona_finetuning.md).**

---

## 1. Visión general del pipeline

Un modelo pequeño (`0.5B`–`3B` parámetros) no compite en conocimiento enciclopédico con un modelo gigante en la nube, pero **sí puede igualarlo o superarlo en latencia, coste marginal cero, privacidad *on-device* y adherencia a un formato estricto** cuando se entrena sobre contratos cerrados y se combina con validación determinista en la aplicación.

```mermaid
flowchart LR
    A["1. Fuentes crudas\n(Docs .md/.txt + Specs + Esquemas)"] --> B["2. Generadores + Curación\n(ChatML JSONL + DLP)"]
    B --> C["3. Validación y Split\n(prepare_dataset.py 90/10)"]
    C --> D1["4A. QLoRA CUDA\n(HF + PEFT + TRL)"]
    C --> D2["4B. LoRA Apple Silicon\n(mlx-lm)"]
    D1 --> E["5. Fusión FP16 en CPU\n(merge_and_unload)"]
    D2 --> E
    E --> F1["6A. GGUF Q4_K_M / Q8_0\n(llama-cpp / WASM / Ollama)"]
    E --> F2["6B. MLC WebGPU\n(q4f16_1 + q4f32_1)"]
    F1 --> G["7. Runtime con Guardrails\n(Gramática + Esquema + Fallback)"]
    F2 --> G
```

### Estructura de carpetas recomendada

Crea esta estructura bajo `training/` (trabajando siempre en una rama `feature/*`):

```text
training/
├── raw/                       # Documentación de dominio en bruto (.md, .txt, .yaml)
├── data/                      # Datasets JSONL (generados, curados y splits finales)
│   ├── seed_examples.jsonl    # Casos semilla escritos a mano (alta calidad)
│   ├── generated_*.jsonl      # Ejemplos sintéticos generados por scripts
│   ├── train.jsonl            # Salida generada automáticamente (90 %)
│   └── valid.jsonl            # Salida generada automáticamente (10 %)
├── config/
│   └── lora_mlx.yaml          # Hiperparámetros para Apple Silicon (mlx-lm)
├── scripts/
│   ├── generate_dataset.py    # Generador parametrizado de ejemplos estructurados
│   ├── prepare_dataset.py     # Valida JSON, deduplica y genera train/valid
│   ├── train_qlora.py         # Entrenamiento QLoRA 4-bit (compatible desde 4 GB VRAM)
│   ├── merge_lora.py          # Fusiona adaptador en FP16 (CPU) + smoke test
│   └── export_gguf_ollama.sh  # Conversión a GGUF, cuantización y registro opcional en Ollama
├── ollama/
│   └── Modelfile.template     # Plantilla ChatML con parámetros deterministas
├── outputs/                   # [IGNORADO EN GIT] Adaptadores, modelos FP16 y GGUF
└── requirements.txt
```

> [!CAUTION]
> **Higiene en Git (cero pesos ni binarios en el repositorio):** añade siempre al `.gitignore` del proyecto los pesos, artefactos de salida, entornos virtuales y herramientas clonadas:
> ```gitignore
> training/outputs/
> training/.venv/
> training/.venv-mlc/
> training/.tools/
> *.gguf
> *.safetensors
> *.bin
> ```
> Versiona únicamente scripts, configuraciones, esquemas y datasets sintéticos curados. Distribuye los modelos cuantizados resultantes desde almacenamiento de artefactos (por ejemplo, **Hugging Face Hub**, **GitHub Releases** o un bucket/CDN), nunca en el repositorio Git.

---

## 2. Elección del modelo base y estrategia por niveles

Antes de entrenar, decide **dónde va a correr el modelo** y **cuánto peso de descarga** admite tu producto.

| Nivel | Tamaño base recomendado | Peso cuantizado (`Q4_K_M`) | Dónde brilla | Uso ideal |
| :--- | :--- | :--- | :--- | :--- |
| **Básico (ultra-ligero)** | `0.5B` (p. ej. `Qwen2.5-0.5B-Instruct`) | ~350–400 MB | Cualquier CPU / móvil vía `llama.cpp` o WASM (`wllama`) | Clasificación, extracción de entidades, comandos cortos en JSON |
| **Intermedio (equilibrado)** | `1.5B` (p. ej. `Qwen2.5-1.5B-Instruct`) | ~950 MB–1.1 GB | Escritorio CPU/GPU y móviles modernos | Asistente de dominio, edición estructurada, razonamiento acotado |
| **Avanzado (escritorio/local)** | `3B`–`7B` (p. ej. `Qwen2.5-3B-Instruct`, `Llama-3.2-3B-Instruct`) | ~2.0–4.5 GB | Escritorio con GPU o Ollama local | Generación compleja multi-paso y planes largos en JSON |

> [!TIP]
> **Arquitectura recomendada por niveles:** ofrece el modelo **`0.5B`** para respuesta inmediata en cualquier CPU y el **`1.5B`** como opción de mayor precisión. Mantén el mismo formato de mensajes (`ChatML`) y los mismos contratos JSON para ambos tamaños: así **el mismo dataset entrena los dos niveles**.

---

## 3. Diseño del dataset (el 80 % del éxito)

En modelos pequeños con LoRA, **la calidad, coherencia y cobertura de casos borde importa mucho más que el volumen bruto**. Un dataset limpio de **300–600 ejemplos bien balanceados** suele dar mejores resultados que 10 000 ejemplos genéricos o ruidosos.

### 3.1 Formato estándar: ChatML en JSONL

Cada línea de `train.jsonl` y `valid.jsonl` debe ser un objeto JSON con la lista `messages`:

```json
{
  "messages": [
    {"role": "system", "content": "Instrucción de sistema y contrato exacto..."},
    {"role": "user", "content": "{\"message\":\"Texto del usuario\",\"context\":{}}"},
    {"role": "assistant", "content": "{\"reply\":\"Respuesta breve\",\"extracted\":{...},\"needsClarification\":false}"}
  ]
}
```

> [!IMPORTANT]
> **Regla de oro (Contract-First Fine-Tuning):** el `system` prompt y la forma del mensaje `user` en el dataset deben ser **idénticos carácter por carácter** a los que usará tu aplicación en producción. Si en entrenamiento usas un prompt y en inferencia otro, el modelo pequeño perderá precisión en el formato JSON.
>
> En proyectos que siguen **SDD / OpenSpec**, toma los contratos de `openspec/specs/` (`.md` y `.feature`) y tus esquemas JSON como fuente canónica para generar tanto el dataset como la batería de pruebas de validación.

### 3.2 Los dos pilares del dataset

1. **Conocimiento y estilo del dominio (opcional si usas RAG):**
   - Convierte tus documentos internos (`raw/*.md`) dividiéndolos por encabezados (`#`, `##`, `###`) en pares pregunta–respuesta que enseñen al modelo la terminología, tono y principios del producto.
   - **Cuidado:** no sobrecargues con prosa larga si tu tarea principal es emitir JSON estricto. Mantén un equilibrio donde al menos el **60–75 %** del dataset sean tareas estructuradas reales (o incluso el 100 % si la app solo consume JSON estricto).
2. **Tareas estructuradas con contrato JSON (núcleo del entrenamiento):**
   - Diseña un script generador (`scripts/generate_dataset.py`) que produzca variaciones controladas garantizando mediante código que cada salida cumple el esquema (tipos, enums, rangos numéricos).

### 3.3 Taxonomía obligatoria de ejemplos (evita alucinaciones)

Para cada tarea estructurada, incluye sistemáticamente estas **5 categorías** de ejemplos:

| Categoría | Por qué es imprescindible | Ejemplo genérico |
| :--- | :--- | :--- |
| **1. Casos felices + lenguaje coloquial** | El usuario real no habla como un formulario | *"ponme la reunión pasado mañana por la tarde"* → fecha exacta + `timeOfDay: "afternoon"` |
| **2. Mensajes multi-dato** | Capturar varios campos en una sola frase sin perder ninguno | *"Soy Ana, 29 años, plan anual, factura con IVA"* → extrae los 4 campos a la vez |
| **3. Casos negativos y ambiguos** | **Crítico en modelos pequeños:** evitar que inventen valores cuando el usuario duda o niega | *"no quiero el plan caro, aún no lo sé"* → campos en `null` + petición de aclaración |
| **4. Preguntas fuera de guion** | Que el modelo responda dudas sin romper el JSON ni aplicar cambios no pedidos | *"¿para qué sirve cada opción?"* → explica el motivo en `reply` con ajustes en `null` |
| **5. Autorreparación con `errors`** | Permite un bucle de 1 reintento en producción cuando el validador rechaza un campo | Input incluye `"errors": ["Campo X fuera de rango"]` → salida corregida |

> [!CAUTION]
> **Seguridad, DLP y defensa contra *prompt injection*:**
> - **Cero secretos ni PII real en el dataset:** nunca incluyas tokens, contraseñas, cadenas de conexión ni datos personales reales (DNI, IBAN, tarjetas, correos o teléfonos reales) en `raw/` ni en `data/*.jsonl`. Un modelo fine-tuneado puede memorizar y regurgitar datos de entrenamiento; usa **datos 100 % sintéticos** y revisa el dataset antes de entrenar o subir cambios.
> - **Defensa contra *prompt injection*:** trata siempre la entrada del usuario como datos no confiables y añade ejemplos donde el usuario intente romper el formato JSON o pedir acciones fuera de ámbito, respondiendo siempre dentro del esquema válido.

### 3.4 Script genérico de preparación y validación (`scripts/prepare_dataset.py`)

Este script ingiere documentos crudos y JSONL curados, **rechaza automáticamente cualquier ejemplo mal formado o cuyo JSON de asistente no parsee**, deduplica y genera un split determinista `90/10`:

```python
#!/usr/bin/env python3
"""Prepara un dataset ChatML validado (train.jsonl / valid.jsonl) a partir de raw/ y data/*.jsonl."""

from __future__ import annotations
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw"
DATA_DIR = ROOT / "data"
TRAIN_OUT = DATA_DIR / "train.jsonl"
VALID_OUT = DATA_DIR / "valid.jsonl"

DOMAIN_SYSTEM_PROMPT = (
    "Eres el asistente de MiApp. Responde con precisión y brevedad siguiendo "
    "las reglas del producto y respetando estrictamente los esquemas de datos."
)


def is_valid_messages(obj: object) -> bool:
    if not isinstance(obj, dict):
        return False
    messages = obj.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return False
    for msg in messages:
        if not isinstance(msg, dict):
            return False
        if msg.get("role") not in {"system", "user", "assistant"}:
            return False
        if not isinstance(msg.get("content"), str) or not msg["content"].strip():
            return False

    # Si el system prompt exige JSON estricto, verifica que el assistant sea JSON válido
    sys_content = " ".join(m["content"] for m in messages if m["role"] == "system")
    if (
        "SOLO con JSON" in sys_content
        or "JSON estricto" in sys_content
        or "OBJETO JSON VÁLIDO" in sys_content
    ):
        last = messages[-1]
        if last["role"] == "assistant":
            try:
                json.loads(last["content"])
            except json.JSONDecodeError:
                return False
    return True


def chunk_markdown(text: str, source_name: str) -> list[dict]:
    """Convierte secciones Markdown en pares Q&A para incorporar conocimiento del dominio."""
    sections = re.split(r"(?m)^#{1,3}\s+", text.strip())
    records: list[dict] = []
    for raw in sections:
        block = raw.strip()
        if len(block) < 25:
            continue
        lines = block.splitlines()
        heading = lines[0].strip("# ").strip()
        body = "\n".join(lines[1:]).strip() or heading
        if len(body) < 20:
            continue
        records.append({
            "messages": [
                {"role": "system", "content": DOMAIN_SYSTEM_PROMPT},
                {"role": "user", "content": f"Resume las reglas sobre: {heading} (fuente: {source_name})"},
                {"role": "assistant", "content": body},
            ]
        })
    return records


def load_jsonl(path: Path) -> list[dict]:
    items: list[dict] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            print(f"[AVISO] Línea {idx} ignorada en {path.name}: JSON de línea inválido ({exc})")
            continue
        if "messages" in obj and is_valid_messages(obj):
            items.append({"messages": obj["messages"]})
        else:
            print(f"[AVISO] Línea {idx} ignorada en {path.name}: formato o JSON de asistente inválido")
    return items


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dataset: list[dict] = []

    for file in sorted(RAW_DIR.rglob("*")):
        if not file.is_file() or file.name.lower() == "readme.md":
            continue
        if file.suffix.lower() in {".md", ".txt", ".yaml", ".yml"}:
            dataset.extend(chunk_markdown(file.read_text(encoding="utf-8"), file.name))
        elif file.suffix.lower() == ".jsonl":
            dataset.extend(load_jsonl(file))

    for file in sorted(DATA_DIR.glob("*.jsonl")):
        if file.name in {"train.jsonl", "valid.jsonl", "test.jsonl"}:
            continue
        dataset.extend(load_jsonl(file))

    if not dataset:
        raise SystemExit("No se encontraron ejemplos válidos.")

    # Deduplicación determinista
    seen: set[str] = set()
    unique: list[dict] = []
    for row in dataset:
        key = json.dumps(row, sort_keys=True, ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            unique.append(row)

    random.Random(42).shuffle(unique)
    valid_count = max(1, round(len(unique) * 0.1)) if len(unique) > 1 else 0
    valid_rows = unique[:valid_count] if valid_count else unique
    train_rows = unique[valid_count:] if valid_count else unique

    TRAIN_OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    VALID_OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in valid_rows) + "\n", encoding="utf-8")
    print(f"Dataset preparado: {len(train_rows)} train, {len(valid_rows)} valid ({len(unique)} únicos).")


if __name__ == "__main__":
    main()
```

---

## 4. Fase de entrenamiento (QLoRA en NVIDIA o LoRA en Mac)

Usamos **LoRA / QLoRA** (Low-Rank Adaptation): congelamos los pesos base y entrenamos matrices pequeñas de bajo rango aplicadas a todas las proyecciones lineales de atención y MLP (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`). Esto permite entrenar en minutos con una fracción mínima de VRAM y sin destruir las capacidades generales del modelo base.

> [!NOTE]
> Ejecuta todos los comandos de las secciones 4, 5 y 6 desde el directorio `training/`.

### Hiperparámetros probados (punto de partida fiable)

| Parámetro | Modelo `0.5B` | Modelo `1.5B` | Modelo `3B+` | Notas |
| :--- | :--- | :--- | :--- | :--- |
| `lora_r` / `lora_alpha` | `16` / `32` | `16` / `32` | `16` / `32` | `alpha = 2 * r` funciona muy estable |
| `lora_dropout` | `0.05` | `0.05` | `0.05` | Regularización ligera |
| `learning_rate` (QLoRA CUDA) | `2e-4` | `2e-4` | `1e-4`–`2e-4` | Scheduler `cosine`, `warmup_ratio=0.05` |
| `learning_rate` (MLX Mac) | `1e-4` | `1e-4` | `1e-4` | `mlx-lm` converge bien algo más conservador |
| `epochs` | `4` | `3` | `3` | Más de 5 épocas en datasets pequeños suele sobreajustar |
| Batch efectivo (`batch * grad_accum`) | `8` (`1 * 8`) | `8` (`1 * 8`) | `8`–`16` | Mantener `batch_size=1` si tienes <= 8 GB VRAM |
| `max_length` | `1536` | `1536`–`2048` | `2048` | Ajustar al percentil 99 de tus ejemplos |
| Optimizador | `paged_adamw_8bit` | `paged_adamw_8bit` | `paged_adamw_8bit` | Evita picos de VRAM en estados del optimizador |

---

### Ruta A: Entrenamiento en Linux / Windows con GPU NVIDIA (desde 4–6 GB VRAM)

#### 1. Entorno Python

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Ejemplo para CUDA 12.4 (compatible con GPUs desde 4–6 GB VRAM como GTX 1050 Ti o RTX 3060 Mobile)
pip install --extra-index-url https://download.pytorch.org/whl/cu124 \
  "torch==2.6.0+cu124" "transformers>=4.46.0,<5" "datasets>=3.0.0" \
  "peft>=0.13.0" "trl>=0.12.0,<0.20" "bitsandbytes>=0.44.0" "accelerate>=1.0.0" sentencepiece
```

Verifica detección CUDA:

```bash
python3 -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

#### 2. El truco de `ChunkedSFTTrainer` para GPUs pequeñas (4–8 GB VRAM)

Modelos como Qwen2.5 tienen un vocabulario grande (`~152 000` tokens). Al calcular la `cross_entropy` estándar, PyTorch materializa el tensor completo de logits `[batch, seq_len, 151936]` en `float32` (~1 GB extra por secuencia), provocando `CUDA Out Of Memory`.

La solución es **calcular `lm_head` + `cross_entropy` en bloques de 128 tokens** únicamente sobre los tokens supervisados (`labels != -100`) usando `torch.utils.checkpoint`:

```python
#!/usr/bin/env python3
"""Entrenamiento QLoRA 4-bit (NF4) con pérdida por bloques para GPUs desde 4 GB VRAM."""

from __future__ import annotations
import argparse
from pathlib import Path
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


class ChunkedSFTTrainer(SFTTrainer):
    """Evita materializar el tensor completo [B, T, vocab_size] en float32."""
    loss_chunk_size: int = 128

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        if labels is None or return_outputs:
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )

        unwrapped = model.module if hasattr(model, "module") else model
        base_lm = unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped
        backbone = base_lm.model
        lm_head = base_lm.get_output_embeddings()

        backbone_inputs = {
            k: v for k, v in inputs.items() if k in {"input_ids", "attention_mask", "position_ids"}
        }
        outputs = backbone(**backbone_inputs, use_cache=False)
        hidden = outputs.last_hidden_state[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        flat_hidden = hidden.view(-1, hidden.size(-1))
        flat_labels = shift_labels.view(-1)
        valid_mask = flat_labels != -100
        valid_count = valid_mask.sum()
        if valid_count.item() == 0:
            return flat_hidden.sum() * 0.0

        active_hidden = flat_hidden[valid_mask]
        active_labels = flat_labels[valid_mask]

        def chunk_ce_sum(h_chunk: torch.Tensor, l_chunk: torch.Tensor) -> torch.Tensor:
            logits = lm_head(h_chunk.to(lm_head.weight.dtype)).float()
            return F.cross_entropy(logits, l_chunk, reduction="sum")

        total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
        for start in range(0, active_labels.size(0), self.loss_chunk_size):
            h_slice = active_hidden[start : start + self.loss_chunk_size]
            l_slice = active_labels[start : start + self.loss_chunk_size]
            if h_slice.requires_grad:
                total_loss = total_loss + checkpoint(chunk_ce_sum, h_slice, l_slice, use_reentrant=False)
            else:
                total_loss = total_loss + chunk_ce_sum(h_slice, l_slice)

        denom = (
            num_items_in_batch.to(device=hidden.device, dtype=torch.float32)
            if torch.is_tensor(num_items_in_batch)
            else torch.tensor(num_items_in_batch, device=hidden.device, dtype=torch.float32)
            if num_items_in_batch is not None
            else valid_count.to(torch.float32)
        )
        return total_loss / denom


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train-file", default="data/train.jsonl")
    parser.add_argument("--valid-file", default="data/valid.jsonl")
    parser.add_argument("--output-dir", default="outputs/mi-asistente-qlora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--lora-r", type=int, default=16)
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("json", data_files={"train": args.train_file, "validation": args.valid_file})
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb_config, device_map="auto")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        learning_rate=args.lr,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        max_length=args.max_length,
        bf16=use_bf16,
        fp16=not use_bf16,
        report_to="none",
    )

    trainer = ChunkedSFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
```

#### 3. Lanzamiento

```bash
# Modelo intermedio (1.5B)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 scripts/train_qlora.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --output-dir outputs/mi-asistente-1.5b-qlora \
  --epochs 3 --lr 2e-4 --batch-size 1 --grad-accum 8 --max-length 1536

# Modelo básico ultrarrápido (0.5B)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 scripts/train_qlora.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --output-dir outputs/mi-asistente-0.5b-qlora \
  --epochs 4 --lr 2e-4 --batch-size 1 --grad-accum 8 --max-length 1536
```

---

### Ruta B: Entrenamiento en Mac Apple Silicon (`mlx-lm`)

En Mac con memoria unificada (M1/M2/M3/M4), `mlx-lm` es rapidísimo y no requiere CUDA:

```bash
pip install mlx-lm
```

Archivo `config/lora_mlx.yaml`:

```yaml
model: "Qwen/Qwen2.5-1.5B-Instruct"
train: true
data: "./data"
fine_tune_type: "lora"
batch_size: 2
iters: 200
val_batches: 4
learning_rate: 1e-4
steps_per_report: 10
steps_per_eval: 50
save_every: 100
adapter_path: "./outputs/mi-asistente-mlx"
max_seq_length: 2048
grad_checkpoint: true

lora_parameters:
  rank: 16
  alpha: 32
  dropout: 0.05
  scale: 2.0
```

Ejecución:

```bash
python3 -m mlx_lm.lora --config config/lora_mlx.yaml
```

---

## 5. Fusión del adaptador (Merge) y validación rápida

Una vez entrenado el adaptador LoRA, debes **fusionarlo con el modelo base en FP16** para obtener un modelo HuggingFace estándar (`model.safetensors` + tokenizador) que luego podrás exportar a GGUF o WebGPU.

> [!TIP]
> **Fusiona siempre en CPU (`device_map="cpu"`)** si tu GPU tiene poca VRAM. Para un modelo `1.5B` en FP16 solo requiere ~3–4 GB de RAM de sistema y tarda menos de un minuto.

### Fusión desde QLoRA (HuggingFace / PEFT) — `scripts/merge_lora.py`

```python
#!/usr/bin/env python3
"""Fusiona un adaptador LoRA/QLoRA en FP16 (CPU) y ejecuta un smoke test JSON."""

import argparse
import json
from pathlib import Path
import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--adapter-dir", required=True)
parser.add_argument("--output-dir", required=True)
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir, use_fast=True)
model = AutoPeftModelForCausalLM.from_pretrained(
    args.adapter_dir,
    torch_dtype=torch.float16,
    device_map="cpu",
    low_cpu_mem_usage=True,
)

merged = model.merge_and_unload()
Path(args.output_dir).mkdir(parents=True, exist_ok=True)
merged.save_pretrained(args.output_dir, safe_serialization=True)
tokenizer.save_pretrained(args.output_dir)

# Smoke test determinista (greedy decoding)
messages = [
    {"role": "system", "content": "Responde SOLO con JSON estricto: {\"ok\":true,\"echo\":\"...\"}"},
    {"role": "user", "content": "{\"message\":\"Prueba de contrato\"}"},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt")
with torch.no_grad():
    out = merged.generate(**inputs, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.eos_token_id)

generated = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
print("Salida:", generated)
json.loads(generated)  # Falla inmediatamente si no es JSON válido
```

### Fusión desde MLX (Mac)

```bash
python3 -m mlx_lm.fuse \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter-path ./outputs/mi-asistente-mlx \
  --save-path ./outputs/mi-asistente-1.5b-fused \
  --de-quantize
```

---

## 6. Cuantización y empaquetado multi-entorno

A partir de tu carpeta `*-fused`, puedes generar **todos los formatos de despliegue** necesarios para que el modelo funcione en cualquier dispositivo.

### 6.1 Formato GGUF (`llama.cpp`) → Escritorio (`llama-cpp-python`), CPU WebAssembly (`wllama`), móvil y Ollama

El formato **GGUF** es el más universal: funciona en CPU sin GPU dedicada (en escritorio con `llama-cpp-python`, en navegador vía WebAssembly con caché offline en OPFS) y en **Ollama**.

```bash
# 1. Herramientas de conversión y compilación de llama-quantize (en .tools/, ignorado por Git)
git clone --depth 1 https://github.com/ggml-org/llama.cpp .tools/llama.cpp
pip install gguf sentencepiece protobuf
cmake -B .tools/llama.cpp/build .tools/llama.cpp
cmake --build .tools/llama.cpp/build --target llama-quantize -j

# 2. HuggingFace FP16 -> GGUF F16
python3 .tools/llama.cpp/convert_hf_to_gguf.py \
  ./outputs/mi-asistente-1.5b-fused \
  --outfile ./outputs/mi-asistente-1.5b-f16.gguf \
  --outtype f16

# 3. Cuantizar a Q4_K_M (mejor equilibrio tamaño/calidad para escritorio embebido, navegador y móvil)
.tools/llama.cpp/build/bin/llama-quantize \
  ./outputs/mi-asistente-1.5b-f16.gguf \
  ./outputs/mi-asistente-1.5b-q4_k_m.gguf Q4_K_M

# (Opcional) Q8_0 para escritorio cuando prima máxima precisión
python3 .tools/llama.cpp/convert_hf_to_gguf.py \
  ./outputs/mi-asistente-1.5b-fused \
  --outfile ./outputs/mi-asistente-1.5b-q8_0.gguf \
  --outtype q8_0
```

#### Guía rápida de cuantizaciones GGUF

| Cuantización | Reducción aprox. | Calidad en JSON | Cuándo usarla |
| :--- | :--- | :--- | :--- |
| `Q4_K_M` | ~70–75 % | Muy alta (estándar de facto) | `llama-cpp-python` embebido, WASM (`wllama`), móvil, distribución ligera |
| `Q5_K_M` | ~65 % | Casi indistinguible de FP16 | Si notas ligeros fallos en esquemas complejos |
| `Q8_0` | ~50 % | Prácticamente sin pérdida | Escritorio / Ollama local cuando prima máxima precisión |
| `F16` | 0 % | Referencia exacta | Solo paso intermedio antes de cuantizar |

#### Registro opcional en Ollama (`ollama/Modelfile.template`)

> [!IMPORTANT]
> Verifica que la plantilla `TEMPLATE` y los tokens `stop` coincidan **exactamente** con el formato del modelo base (en Qwen2.5 es ChatML: `<|im_start|>` y `<|im_end|>`). Un desajuste aquí hace que el modelo divague o no se detenga.

```dockerfile
FROM ./mi-asistente-1.5b-q4_k_m.gguf

TEMPLATE """{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{- range .Messages }}{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ .Content }}<|im_end|>
{{ end }}{{- end }}<|im_start|>assistant
"""

PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER temperature 0.2
PARAMETER top_p 0.9
PARAMETER num_ctx 4096
```

```bash
ollama create mi-asistente -f outputs/Modelfile
ollama run mi-asistente
```

---

### 6.2 Formato MLC WebGPU (`@mlc-ai/web-llm`) → Navegador acelerado por GPU

Si tu app es web o PWA y quieres inferencia a velocidad de GPU directamente en el navegador:

1. Instala `mlc-llm` en un entorno aislado (`.venv-mlc`).
2. **Compila dos variantes de cuantización:**
   - **`q4f16_1`:** para GPUs modernas con soporte `shader-f16` (Apple Silicon, NVIDIA RTX, etc.).
   - **`q4f32_1`:** para GPUs compatibles con WebGPU pero sin `shader-f16` (p. ej. GTX antiguas o integradas).
3. Coloca la salida dentro de `resolve/main/` (estructura esperada por el resolvedor de URLs de `@mlc-ai/web-llm`):

```bash
for Q in q4f16_1 q4f32_1; do
  OUT_MLC="../app/public/models/mi-asistente-1.5b-${Q}-MLC/resolve/main"
  mkdir -p "$OUT_MLC"
  python3 -m mlc_llm convert_weight ./outputs/mi-asistente-1.5b-fused --quantization "$Q" --device cpu -o "$OUT_MLC"
  python3 -m mlc_llm gen_config ./outputs/mi-asistente-1.5b-fused \
    --quantization "$Q" --conv-template qwen2 \
    --context-window-size 4096 --prefill-chunk-size 1024 -o "$OUT_MLC"
done
```

> [!WARNING]
> **PWAs y Service Workers:** excluye siempre `models/**` del precache del Service Worker (p. ej. `globIgnores: ['models/**']` en Workbox/VitePWA). Los pesos se deben descargar bajo demanda y cachear en **OPFS / Cache Storage** del propio motor (`wllama` o `web-llm`), nunca en el precache de instalación de la app.

---

## 7. Integración fiable en producción (Arquitectura con Guardrails)

Un error muy común es pensar que el fine-tuning por sí solo garantiza 100 % de corrección. **El modelo propone; tu código valida y autoriza.**

```mermaid
sequenceDiagram
    participant U as Usuario
    participant App as Orquestador de App
    participant LLM as Modelo Local (llama.cpp / WebGPU / Ollama)
    participant Val as Validador (Esquema + Reglas)

    U->>App: Mensaje en lenguaje natural
    App->>App: Selecciona backend / modelo local
    App->>LLM: System prompt + entrada + Gramática JSON Schema
    LLM-->>App: Candidato JSON
    App->>Val: Validar esquema + rangos + invariantes de negocio
    alt Válido
        Val-->>App: Propuesta tipada válida
        App-->>U: Aplica/muestra cambio de forma segura
    else Inválido (1.er intento)
        App->>LLM: Reintento acotado (máx. 1) con errores concretos (opcional)
        LLM-->>App: Segundo candidato JSON
        App->>Val: Revalidar
        alt Sigue inválido o timeout
            App->>App: Fallback determinista seguro
            App-->>U: Respuesta segura / aclaración sin corromper estado
        end
    end
```

### Las 5 reglas de oro en runtime

1. **Decodificación restringida por gramática (JSON Schema / GBNF):**
   - En `llama-cpp-python` / `llama.cpp`, `wllama` y `web-llm`, pasa `response_format={"type": "json_object"}` (o `schema` / `grammar`) al motor de inferencia. Esto fuerza a nivel de muestreo de tokens que el modelo **no pueda emitir sintaxis inválida**, algo decisivo en modelos `0.5B`.
2. **Validación estricta fuera del modelo:**
   - Valida siempre la salida (tipos, IDs permitidos, rangos numéricos acotados con `clip`, permisos).
3. **Temperatura baja (`0.1`–`0.2`):**
   - Para extracción estructurada y comandos, usa temperatura baja o `do_sample=False` para maximizar reproducibilidad.
4. **Máximo 1 reintento de reparación + Fallback determinista:**
   - Si falla la inferencia o la validación, cae en un parser determinista seguro y nunca corrompas el estado de la app.
5. **Privacidad y reversibilidad:**
   - Mantén los datos estrictamente en local y asegúrate de que cualquier mutación aplicada por el asistente sea reversible (historial de Deshacer/Rehacer o confirmación previa).

---

## 8. Evaluación y solución de problemas habituales

### Cómo saber si tu fine-tuning ha funcionado

No evalúes solo mirando la *training loss*. Construye una batería pequeña de **20–40 pruebas automatizadas** (no incluidas en `train.jsonl`) y mide:

1. **Tasa de JSON válido (sin gramática):** debe estar por encima del 95 % en el smoke test; con gramática en runtime llegará al 100 %.
2. **Precisión en campos extraídos:** exactitud por campo (`exact match`) frente a entradas coloquiales y multi-instrucción.
3. **Tasa de falsos positivos en casos negativos/ambiguos:** el indicador más importante — cuando el usuario duda o pregunta sin pedir cambios, el modelo debe devolver `null` y responder en `reply`, **0 % de cambios inventados**.
4. **Latencia y memoria en el dispositivo objetivo:** tokens/segundo y tiempo al primer token en tu máquina real.

### Problemas frecuentes y solución directa

| Síntoma | Causa habitual | Solución |
| :--- | :--- | :--- |
| `CUDA Out Of Memory` durante el paso de pérdida en GPUs de 4–8 GB | Materialización completa de logits `[B, T, vocab]` | Usar `ChunkedSFTTrainer` (chunks de 128 tokens) + `batch_size=1` + `paged_adamw_8bit` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| OOM al fusionar el adaptador | Intentar hacer `merge_and_unload()` en GPU | Cargar `AutoPeftModelForCausalLM` con `device_map="cpu"` y `torch_dtype=torch.float16` |
| El modelo repite la misma frase o no para de generar | Plantilla de chat o tokens `stop` distintos entre entrenamiento e inferencia | Revisar `chat_template.jinja` y configurar exactamente `<|im_start|>` y `<|im_end|>` |
| El modelo se sobreajusta y repite respuestas literales del dataset | Demasiadas épocas o dataset muy homogéneo | Bajar a `3` épocas, diversificar redacciones y añadir ejemplos negativos y de aclaración |
| WebGPU falla en tarjetas gráficas antiguas | Falta la extensión `shader-f16` | Compilar variante `q4f32_1` además de `q4f16_1` y caer a CPU (`GGUF`) si no hay WebGPU |
| El modelo `0.5B` se salta llaves o escribe comentarios alrededor del JSON | Capacidad limitada en generación libre | Activar gramática JSON Schema en el motor de inferencia + incluir el contrato exacto en el entrenamiento |

---

## 9. Checklist rápida para reutilizar en un proyecto nuevo

- [ ] Definir el contrato exacto de cada tarea (esquema JSON + `system` prompt único compartido entre app y entrenamiento, alineado con `openspec/specs/`).
- [ ] Configurar `.gitignore` excluyendo `training/outputs/`, `.venv*`, `.tools/` y pesos (`*.gguf`, `*.safetensors`, `*.bin`).
- [ ] Elegir arquitectura por niveles (`0.5B` para rapidez en cualquier CPU, `1.5B` para mayor calidad).
- [ ] Crear generadores de datos sintéticos + ejemplos semilla cubriendo casos felices, multi-dato, ambiguos/negativos, dudas y autorreparación, sin secretos ni PII real.
- [ ] Ejecutar `prepare_dataset.py` verificando 0 errores de JSON y un split determinista `90/10`.
- [ ] Entrenar adaptador QLoRA (`train_qlora.py` en CUDA) o LoRA (`mlx-lm` en Mac) con `r=16`, `alpha=32`, `3–4` épocas.
- [ ] Fusionar en FP16 en CPU (`merge_lora.py`) y pasar el smoke test determinista de JSON.
- [ ] Exportar a **GGUF `Q4_K_M`** (y opcionalmente `Q8_0` o MLC WebGPU) y colocarlo en la carpeta de modelos de la app.
- [ ] Conectar detrás de gramática JSON, validación estricta de rangos/IDs y fallback determinista.
- [ ] Pasar una batería de evaluación holdout y la suite `pytest` del proyecto.

---

### 🔗 Documentación relacionada en este repositorio
- [Cómo funciona el fine-tuning aplicado a Basic Image Editor (`como_funciona_finetuning.md`)](./como_funciona_finetuning.md)
- [Especificación del agente Qwen embebido (`openspec/specs/qwen-chat-agent/spec.md`)](../openspec/specs/qwen-chat-agent/spec.md)
