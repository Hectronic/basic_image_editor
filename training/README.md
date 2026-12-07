# Pipeline Portable de Fine-Tuning V2 (`Basic Image Editor` — Chat IA Local)

Esta carpeta contiene el pipeline completo, autocontenido y reproducible para entrenar, fusionar, cuantizar a **GGUF (`Q4_K_M`)** y evaluar el modelo ligero del **Chat IA 100 % local** integrado en `Basic Image Editor` (**sin Ollama ni servicios externos**, ejecutado directamente en proceso con `llama-cpp-python`).

## Novedades del Dataset V2 (`training/data/`)

- **1 059 ejemplos únicos validados** (`953 train.jsonl` + `106 valid.jsonl`) y **60 casos holdout disjuntos** (`test_holdout.jsonl`) con **0 rechazos** y **0 fugas**.
- **Contrato JSON V2 completo** alineado carácter por carácter con `build_system_prompt()` de `src/processing/llm_chat_agent.py`:
  - **11 presets** (`none` + 10 curados v3.0) + guardado de presets personalizados (`save_preset_as`, 91 ejemplos).
  - **13 ajustes paramétricos v3.0** en escala estricta decimal `float` (`ev`, `shadows`, `highlights`, `wb_temp`, `denoise`, `sharpen`, `clarity`, `dehaze`, `vibrance`, `straighten_angle`, `brightness`, `contrast`, `saturation`).
  - **Bloque completo `geometry`**: `auto_straighten`, 7 relaciones de aspecto (`1:1`, `4:5`, `5:4`, `3:2`, `2:3`, `16:9`, `9:16`), recorte por caja normalizada (`crop_box: [x1, y1, x2, y2]`), rotaciones (`rotate_90`: `90`, `-90`, `180`) y volteos (`flip`: `horizontal`/`vertical`).
  - **Recetas multi-comando en 1 turno** (geometría + revelado + preset + guardar preset).
  - **6 acciones globales** (`update`, `auto_develop`, `clean_ai`, `reset`, `undo`, `redo`).
  - **100 conversaciones multi-turno** (suavizado conservando preset activo, refinamientos, seguimiento de geometría y deshacer/rehacer).
  - **151 *hard-negatives* de cero edición (~14.3 %)**: preguntas sobre cada uno de los 10 presets, negaciones explícitas (*"solo estoy mirando"*) y defensa contra *prompt injection*.

## Modelos Pre-entrenados Lumen en GitHub Releases (`models-v2`)

El editor ofrece exclusivamente los dos modelos fine-tuneados de la familia **Lumen**, cuyos pesos cuantizados **GGUF (`Q4_K_M`)** y adaptadores **LoRA (`.safetensors`)** están publicados como *assets* de la Release [`models-v2`](https://github.com/Hectronic/basic_image_editor/releases/tag/models-v2) para mantener el repositorio Git ligero:
- **`Lumen Robusta`** (`models/lumen-robusta.gguf` ← `qwen2.5-1.5b-photo-v2.gguf`, 941 MB) — **100 % JSON crudo**, **98.3 % esquema V2**, **96.2 % recall ajustes**, **89.5 % geometría** (`eval_loss=0.03065`).
- **`Lumen Ligera`** (`models/lumen-ligera.gguf` ← `qwen2.5-0.5b-photo-v2.gguf`, 380 MB) — **98.3 % JSON crudo**, **95.5 % preset**, **0.0 % falsos positivos**, 2.9s en CPU.
- `lora-qwen2.5-1.5b-photo-v2.tar.gz` y `lora-qwen2.5-0.5b-photo-v2.tar.gz` — adaptadores PEFT/LoRA reutilizables.

Al clonar el repositorio en otro PC y seleccionar **`Lumen Robusta`** o **`Lumen Ligera`** en `💬 Chat IA` (`Ctrl+Shift+I`), **Basic Image Editor lo descarga automáticamente** en `models/` sin necesidad de Ollama ni pasos manuales. Reportes completos de evaluación en [`training/reports/`](reports/).

## Ciclo Continuo con Valoraciones del Usuario (`user_feedback.jsonl`)

Cada conversación en el **Chat IA Local** de Basic Image Editor se registra automáticamente en local en `training/data/user_feedback.jsonl` (excluido de Git en `.gitignore`, sin rutas de archivos ni píxeles):
- Pulsar **`👍 Útil`** marca el turno con `rating: 1` → `prepare_dataset.py` lo valida automáticamente contra el esquema V2 y lo incorpora al próximo entrenamiento.
- Pulsar **`👎 Mejorable`** (con nota opcional `📝`) marca el turno con `rating: -1` → queda excluido de positivos y se exporta a `training/outputs/negative_feedback_review.jsonl` para revisión.

## Entrenar V2 en 1 Comando (o Paso a Paso en RTX 3060 6 GB)

Forma rápida (comprueba CUDA, ingesta `👍`, entrena, fusiona FP16, exporta GGUF `Q4_K_M` y evalúa los 60 casos holdout):
```bash
./training/scripts/train_v2.sh                # Lumen Robusta (1.5B -> models/lumen-robusta.gguf)
./training/scripts/train_v2.sh --size ligera  # Lumen Ligera (0.5B ~380 MB -> models/lumen-ligera.gguf)
```

Ejecuta los pasos manualmente desde la raíz del repositorio (`basic_image_editor/`):

### 1. Regenerar y validar el dataset V2 (opcional si acabas de editar `generate_dataset.py`)
```bash
./venv/bin/python3 training/scripts/generate_dataset.py
./venv/bin/python3 training/scripts/prepare_dataset.py
```

### 2. Entrenar V2 con `Qwen/Qwen2.5-1.5B-Instruct` (Recomendado para V2) o `0.5B`
```bash
# Opción A — V2 1.5B (máxima precisión en multi-comando, geometría y 0% FP)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
training/.venv/bin/python3 training/scripts/train_qlora.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --train-file training/data/train.jsonl \
  --valid-file training/data/valid.jsonl \
  --output-dir training/outputs/photo-assistant-1.5b-v2-qlora \
  --epochs 3 --lr 1.5e-4 --batch-size 1 --grad-accum 8 --max-length 1536

# Opción B — V2 0.5B (ultra ligero ~380 MB)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
training/.venv/bin/python3 training/scripts/train_qlora.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --train-file training/data/train.jsonl \
  --valid-file training/data/valid.jsonl \
  --output-dir training/outputs/photo-assistant-0.5b-v2-qlora \
  --epochs 4 --lr 2e-4 --batch-size 1 --grad-accum 8 --max-length 1536
```

### 3. Fusionar en FP16 sobre CPU y pasar smoke test JSON V2
```bash
training/.venv/bin/python3 training/scripts/merge_lora.py \
  --adapter-dir training/outputs/photo-assistant-1.5b-v2-qlora \
  --output-dir training/outputs/photo-assistant-1.5b-v2-fused
```

### 4. Exportar a GGUF `Q4_K_M` e instalar en `models/` (autodetectado por el editor)
```bash
./training/scripts/export_gguf.sh \
  --fused-dir training/outputs/lumen-robusta-fused \
  --name lumen-robusta \
  --quant Q4_K_M \
  --install-to models/lumen-robusta.gguf
```
Al existir `models/lumen-robusta.gguf`, **Basic Image Editor** lo autoselecciona automáticamente en `💬 Chat IA` (`Ctrl+Shift+I`) con prioridad **`Lumen Robusta`** → **`Lumen Ligera`**.

### 5. Evaluar Base vs Fine-Tuned sobre los 60 casos holdout V2
```bash
./venv/bin/python3 training/scripts/evaluate_holdout.py \
  --base-model models/qwen2.5-1.5b-instruct.gguf \
  --ft-model models/lumen-robusta.gguf
```

## Alternativa Apple Silicon (macOS con MLX)
```bash
python3 -m venv training/.venv-mlx
training/.venv-mlx/bin/pip install -U mlx-lm
training/.venv-mlx/bin/mlx_lm.lora -c training/config/lora_mlx.yaml
```
