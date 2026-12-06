# 📖 Cómo funciona el Fine-Tuning en `Basic Image Editor`

> Este documento explica **qué hace cada etapa del proceso de fine-tuning** y **cómo encaja exactamente** con el asistente fotográfico Qwen ya integrado en este proyecto (`src/processing/llm_chat_agent.py`).
>
> Para los scripts completos, hiperparámetros, comandos y resolución de problemas técnicos, consulta la guía de referencia en **[finetuning_llm_locales.md](./finetuning_llm_locales.md)**.

---

## 1. Por qué hacer fine-tuning aquí (Base vs. Especializado)

`Basic Image Editor` ya incluye un agente conversacional 100 % local en proceso con **`llama-cpp-python`** que ejecuta modelos **Qwen 2.5 (`0.5B` y `1.5B`)** en formato **GGUF** (`models/*.gguf`), sin necesitar Ollama ni servidores externos.

Actualmente descarga de Hugging Face los modelos genéricos `Qwen2.5-0.5B-Instruct` y `Qwen2.5-1.5B-Instruct`. Aunque funcionan bien gracias a las reglas defensivas de `normalize_agent_response` y al fallback NLU (`parse_natural_language_fallback`), un modelo genérico pequeño puede:
- Confundir IDs de presets propios del estudio (`electric_chroma_hd`, `cinestill_800t`, `bbc_earth_golden_canopy`...) o inventar variantes.
- No respetar bien el estado actual de la foto en peticiones relativas (*"un poco más cálida"*, *"abre un pelín más las sombras sin pasarte"*).
- Aplicar cambios no solicitados cuando el usuario solo hace una pregunta fotográfica (*"¿qué preset me recomiendas para retratos con velas?"*).
- Perder precisión al combinar 3 o 4 instrucciones en una sola frase en el modelo rápido `0.5B`.

Con **fine-tuning QLoRA**, especializamos los mismos `Qwen2.5-0.5B-Instruct` y `Qwen2.5-1.5B-Instruct` sobre el **contrato exacto de esta app** y generamos un nuevo archivo `.gguf` que se enchufa directamente en `models/`.

---

## 2. Cómo funciona hoy el asistente IA en este repositorio

Antes de entrenar, conviene tener claro el flujo real que ejecuta la aplicación en `src/processing/llm_chat_agent.py`:

```mermaid
flowchart LR
    UI["RevealAssistantDock\n(src/ui/assistant_dock.py)"] --> Q["query_qwen_agent()\n(llm_chat_agent.py)"]
    Q --> SP["build_system_prompt(state)\n(Presets + Estado foto + Esquema JSON)"]
    SP --> LL["llama_cpp.Llama\nmodels/qwen2.5-*.gguf\n(n_ctx=2048, temp=0.15, json_object)"]
    LL --> EXT["_extract_json_dict()"]
    EXT --> NORM["normalize_agent_response()\n(Valida presets, acota rangos,\ncombina con fallback NLU)"]
    NORM --> APP["Aplica preset / sliders / acción\ny actualiza historial Undo/Redo"]
```

### Contrato exacto de entrada y salida

1. **Prompt de sistema (`build_system_prompt(state)`):** inyecta dinámicamente el listado de `PRESET_DEFINITIONS`, el `ESTADO ACTUAL DE LA FOTO` (`active_preset`, `preset_intensity`, `ev`, `shadows`, `highlights`, `wb_temp`, `denoise`, `sharpen`, `brightness`, `contrast`, `saturation`, `scene_type`, `recommended_preset`) y las reglas de rangos.
2. **Historial:** `query_qwen_agent()` reenvía los últimos 4 mensajes previos (`history[-4:]`) seguidos del nuevo mensaje del usuario.
3. **JSON de salida exigido por la app:**

```json
{
  "reply": "Explicación breve y amable en español de los cambios aplicados",
  "action": "update",
  "preset": null,
  "preset_intensity": null,
  "adjustments": {
    "ev": null,
    "shadows": null,
    "highlights": null,
    "wb_temp": null,
    "denoise": null,
    "sharpen": null,
    "brightness": null,
    "contrast": null,
    "saturation": null
  },
  "save_preset_as": null
}
```

### Catálogo y rangos válidos (fuente canónica)

- **Acciones (`action`):** `update`, `auto_develop`, `smart_crop_1x1`, `clean_ai`, `reset`, `undo`.
- **Presets canónicos (`PRESET_DEFINITIONS` en `src/processing/preset_engine.py` y `src/processing/presets_catalog.json`):**
  `none`, `electric_chroma_hd`, `moderna_definida_hd`, `editorial_viva_hd`, `kodachrome_64`, `blancoynegro_platino_hd`, `cinestill_800t`, `selectivo_platino_hd`, `clasica_documental_reportaje`, `natgeo_wildlife_hd`, `bbc_earth_golden_canopy`.
- **Rangos de parámetros (validados en `normalize_agent_response`):**
  - `preset_intensity`: `0.0` a `1.0`
  - `ev`: `-1.5` a `1.5` (`0.0` neutro)
  - `shadows`, `highlights`, `wb_temp`: `-1.0` a `1.0` (`0.0` neutro)
  - `denoise`, `sharpen`: `0.0` a `1.0`
  - `brightness`, `contrast`: `0.5` a `1.5` en prompt (`0.2` a `2.0` en clamp; `1.0` neutro)
  - `saturation`: `0.0` a `2.0` (`1.0` neutro)
- **Specs OpenSpec asociadas:** `openspec/specs/qwen-chat-agent/spec.md` y `openspec/specs/qwen-chat-agent/revelado_presets_y_chat_qwen.feature`.

---

## 3. Cómo funciona el proceso de Fine-Tuning paso a paso

El pipeline completo se divide en **6 pasos ordenados**. Todos los archivos de trabajo viven en una carpeta `training/` separada del código de producción de `src/`.

```mermaid
flowchart TD
    P1["Paso 1: Dataset ChatML (JSONL)\nGenerado con build_system_prompt(state)"] --> P2["Paso 2: Validación y Split 90/10\nprepare_dataset.py"]
    P2 --> P3["Paso 3: Entrenamiento QLoRA / LoRA\ntrain_qlora.py (CUDA) o mlx-lm (Mac)"]
    P3 --> P4["Paso 4: Fusión a FP16 en CPU\nmerge_lora.py + Smoke Test JSON"]
    P4 --> P5["Paso 5: Cuantización GGUF Q4_K_M\nllama.cpp (convert + llama-quantize)"]
    P5 --> P6["Paso 6: Integración en models/\nCarga directa con llama-cpp-python"]
```

### Paso 1 — Construir el dataset (`training/data/`)
En lugar de escribir un prompt nuevo para entrenar, tu generador de dataset (`training/scripts/generate_dataset.py`) debe **importar `build_system_prompt` directamente desde `src.processing.llm_chat_agent`** (regla *Contract-First*). Así cada ejemplo en `train.jsonl` usa exactamente el mismo `system` prompt que verá el modelo cuando abras el editor.

Con **350–600 ejemplos limpios** repartidos en estas categorías es suficiente para notar un salto claro de calidad:

| Categoría | Qué aprende el modelo | Ejemplo de petición del usuario |
| :--- | :--- | :--- |
| **Presets + intensidad** | Mapear sinónimos coloquiales al ID canónico exacto | *"Pon CineStill al 75% para estas luces nocturnas"* → `preset: "cinestill_800t"`, `preset_intensity: 0.75` |
| **Ajustes relativos al estado** | Sumar/restar sobre el `ESTADO ACTUAL DE LA FOTO` sin resetear ni salirse de rango | Con `ev: 0.25`, *"dale un poquito más de luz y quita ruido"* → `ev: 0.45`, `denoise: 0.45` |
| **Comandos multi-instrucción** | Rellenar varios campos a la vez sin omitir ninguno | *"Aplica el recomendado al 80%, abre sombras, hazla más cálida y guárdalo como Atardecer Urbano"* |
| **Acciones globales** | Distinguir `action` especiales de `update` | *"Encuádrala para Instagram"* → `action: "smart_crop_1x1"`; *"Quita la marca de agua IA"* → `action: "clean_ai"` |
| **Dudas y casos negativos** | **No tocar la foto** cuando el usuario solo pregunta o duda | *"¿Qué diferencia hay entre NatGeo y BBC Earth?"* → `preset: null`, todos los `adjustments: null`, explicación en `reply` |
| **Multi-turno (`history`)** | Entender referencias al turno anterior | Turno 1: *"Pon Kodachrome"* → Turno 2: *"Mejor bájalo al 60% y dale más nitidez"* |

### Paso 2 — Validar y dividir (`prepare_dataset.py`)
El script revisa que **todas** las respuestas de `assistant` sean JSON válido, deduplica ejemplos repetidos y genera un reparto determinista:
- `training/data/train.jsonl` (90 % para entrenar)
- `training/data/valid.jsonl` (10 % para vigilar sobreajuste)
- Además conviene guardar aparte un `training/data/test_holdout.jsonl` (20–40 casos escritos a mano que el modelo **nunca** ve al entrenar) para evaluar al final.

### Paso 3 — Entrenar el adaptador LoRA / QLoRA (`train_qlora.py`)
- **Qué ocurre internamente:** el modelo base (`Qwen/Qwen2.5-0.5B-Instruct` o `Qwen/Qwen2.5-1.5B-Instruct`) se carga cuantizado en 4 bits (`NF4`) y queda congelado. Solo se entrenan matrices pequeñas de bajo rango (**LoRA**, `r=16`, `alpha=32`) durante `3–4` épocas.
- **Por qué `ChunkedSFTTrainer`:** Qwen 2.5 tiene ~152 000 tokens de vocabulario. Calcular la pérdida de golpe dispara picos de VRAM en GPUs de 4–8 GB (por ejemplo, una RTX 3060 Mobile de 6 GB). `ChunkedSFTTrainer` trocea ese cálculo en bloques de 128 tokens y permite entrenar sin errores `CUDA Out Of Memory`.
- **Resultado:** una carpeta liviana con el adaptador (`adapter_model.safetensors`), de solo unas decenas de MB.

### Paso 4 — Fusionar en FP16 en CPU (`merge_lora.py`)
`llama.cpp` necesita un modelo completo para cuantizar a GGUF. Este paso suma las matrices LoRA sobre los pesos base en precisión `float16` usando **RAM de CPU** (evitando OOM en GPU) y ejecuta un *smoke test* determinista comprobando que la salida sea JSON parseable.

### Paso 5 — Convertir y cuantizar a GGUF (`llama.cpp`)
A partir de la carpeta fusionada (`*-fused`), se convierte primero a GGUF `F16` y después se cuantiza con `llama-quantize`:
- **`Q4_K_M` (recomendado):** ~350–400 MB para `0.5B` y ~950 MB–1.1 GB para `1.5B`. Es el mismo formato que ya usa `basic_image_editor` por defecto y ofrece el mejor equilibrio velocidad/calidad en CPU.
- **`Q8_0` (opcional):** ~2× más pesado, útil si quieres comparar si en `0.5B` la cuantización de 4 bits introduce algún pequeño error en JSON.

### Paso 6 — Cargar el modelo entrenado en `Basic Image Editor`

Tienes **dos formas** de usar el `.gguf` generado dentro de la aplicación (sin instalar Ollama ni arrancar servicios):

#### Opción A — Prueba directa (*drop-in*, sin tocar código)
Como `ensure_model_downloaded()` en `src/processing/llm_chat_agent.py` comprueba primero si el fichero ya existe en `models/`, basta con reemplazar el archivo (haciendo copia de seguridad del original):

```bash
# Copia de seguridad del modelo base
mv models/qwen2.5-1.5b-instruct.gguf models/qwen2.5-1.5b-instruct.base.gguf.bak

# Colocar tu modelo fine-tuneado
cp training/outputs/photo-assistant-1.5b-q4_k_m.gguf models/qwen2.5-1.5b-instruct.gguf
```

Al arrancar `./run.sh`, la app cargará directamente tu modelo fine-tuneado desde `models/` sin intentar descargarlo de Hugging Face.

#### Opción B — Registrar el modelo en paralelo (para comparar Base vs. Fine-Tuned en la UI)
Copia el archivo con nombre propio en `models/` (por ejemplo `models/qwen2.5-1.5b-photo-ft.gguf`) y añade su entrada en `EMBEDDED_QWEN_MODELS` y `MODEL_FILENAME_ALIASES` dentro de `src/processing/llm_chat_agent.py`:

```python
EMBEDDED_QWEN_MODELS = {
    "Qwen 2.5 0.5B (Integrado Rápido)": "qwen2.5-0.5b-instruct.gguf",
    "Qwen 2.5 1.5B (Integrado Preciso)": "qwen2.5-1.5b-instruct.gguf",
    "Qwen 2.5 1.5B (Especialista Foto FT)": "qwen2.5-1.5b-photo-ft.gguf",
}
```

Así podrás alternar en el desplegable de `RevealAssistantDock` entre el modelo genérico y tu modelo fine-tuneado sobre la misma foto.

---

## 4. Higiene Git y verificación antes de darlo por bueno

1. **Ampliar `.gitignore` si creas `training/`:**
   Este repositorio ya ignora `models/*.gguf` y `models/*.part`, pero cuando crees la carpeta `training/` añade también:
   ```gitignore
   training/outputs/
   training/.venv/
   training/.tools/
   *.safetensors
   *.bin
   ```
   Así versionarás solo scripts y datasets JSONL, nunca pesos pesados ni entornos virtuales.

2. **Cómo comprobar que el fine-tuning mejora de verdad:**
   - Lanza tu `test_holdout.jsonl` contra el modelo base y contra el fine-tuneado comparando:
     1. **% de JSON válido** (incluso sin `response_format`).
     2. **Exactitud de `preset`, `action` y `save_preset_as`**.
     3. **0 % de cambios inventados** cuando el usuario solo hace una pregunta o pide consejo.
     4. **Latencia** en tu CPU con `n_ctx=2048`.
   - Ejecuta la suite de pruebas existente del editor para confirmar que nada se ha roto:
     ```bash
     ./venv/bin/pytest
     ```

---

## 5. Siguiente paso recomendado

Lee la guía técnica completa en **[finetuning_llm_locales.md](./finetuning_llm_locales.md)** para copiar la estructura `training/` y los scripts (`prepare_dataset.py`, `train_qlora.py`, `merge_lora.py` y comandos `llama.cpp`) paso a paso.
