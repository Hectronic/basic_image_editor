# Basic Image Editor — Guía Operativa y de Desarrollo (`GEMINI.md`)

`basic_image_editor` es una aplicación **100 % portable** (GUI PyQt6 + CLI *headless*) para revelado fotográfico RAW de 16 bits a resolución nativa (24 MP+ en `float32`). **Todo** el motor, los 10 presets curados, la interfaz gráfica, el CLI por lotes, las recetas, los scripts y la documentación viven exclusivamente dentro de este repositorio para poder clonarlo y usarlo exactamente igual en cualquier PC.

---

## 1. Regla de Oro de Organización

- **PROHIBIDO crear scripts `.py`, JSON de presets o carpetas `scripts/` fuera de este repositorio.**
- Toda mejora del motor o nuevo preset se añade dentro de `src/processing/` (`raw_developer.py`, `presets_catalog.json`, `preset_engine.py`) para que esté disponible de forma idéntica en **GUI**, **exportación 24 MP** y **CLI**.
- Nunca tocar carpetas `reveladas_todas/` de una sesión salvo petición explícita del usuario.

---

## 2. Flujo Estándar para Revelar una Sesión Fotográfica por CLI (`./reveal.sh`)

Cuando el usuario pida revelar una tanda de fotos de una sesión (p. ej. *"revélame varias versiones de las fotos: 5745, 5746, 5769... tal cual, enderézalas, encuádralas y prueba varios enfoques según cada foto"*):

### Paso 1 — Planificar e inspeccionar las fotos seleccionadas
1. Generar una receta JSON inicial con diagnóstico automático (ISO EXIF, escena, ángulo de horizonte, exposición y presets sugeridos):
   ```bash
   ./reveal.sh plan <RUTA_SESION> --ids 5745 5746 5769 -o plan_sesion.json
   ```
   *(Guardar recetas temporales en el directorio scratch del agente o en un archivo temporal para no ensuciar el repo con ficheros desechables).*
2. Si se requiere **encuadre artístico personalizado por foto** (múltiples reencuadres, ángulos precisos, retratos cerrados, panorámicos 16:9, 4:5 o 1:1 a medida), inspeccionar miniaturas de las fotos y editar el bloque `"crops"` por foto en la receta JSON:
   ```json
   {
     "schema_version": "3.0",
     "source_dir": "<RUTA_SESION>",
     "defaults": { "preset_intensity": 1.0 },
     "photos": {
       "DSC05769": {
         "title": "Pescaderia_Trato_Manos",
         "angle": 0.4,
         "presets": ["moderna_definida_hd", "kodachrome_64", "editorial_viva_hd"],
         "insta_preset": "editorial_viva_hd",
         "sq_spec": [0.52, 0.50, 0.92],
         "crops": [
           {
             "name": "01_escena_completa",
             "angle": 0.4,
             "crop": [0.02, 0.02, 0.98, 0.98],
             "presets": ["moderna_definida_hd", "kodachrome_64", "clasica_documental_reportaje"]
           },
           {
             "name": "02_retrato_cercano",
             "angle": 0.4,
             "crop": [0.18, 0.08, 0.88, 0.92],
             "presets": ["editorial_viva_hd", "blancoynegro_platino_hd"]
           }
         ]
       }
     }
   }
   ```

### Paso 2 — Revelar a Resolución Nativa 24 MP `float32`
```bash
# Con receta JSON personalizada + estructura completa de sesión:
./reveal.sh reveal --recipe plan_sesion.json \
  -o <RUTA_SESION>/seleccion_mejores \
  --session-layout \
  --workers 3

# O directamente sin receta intermedia (selección automática de presets y enderezado):
./reveal.sh reveal <RUTA_SESION> \
  --ids 5745 5746 5769 \
  --presets auto \
  --auto-straighten \
  --session-layout \
  --workers 3
```

Estructura generada automáticamente por `--session-layout`:
- `00_tal_cual_todas/` — Revelado limpio sin preset artístico (referencia fiel).
- `00_formato_1x1_instagram/` — Cuadrados 1:1 exactos (`W == H`) listos para Instagram.
- `00_hojas_de_contacto/` — Hojas de contacto comparativas por foto con ISO, escena y dimensiones.
- `00_RAW_originales_seleccionadas/` — Copia de los `.ARW` / RAW originales de las fotos seleccionadas.
- `<DSCXXXXX>_<titulo>/` — Subcarpeta por foto con todas sus versiones, encuadres y presets.

### Paso 3 — Re-revelar Recortes Existentes desde sus RAW Originales (`redevelop-crops`)
Cuando existan carpetas con JPGs ya recortados/enderezados que haya que regenerar desde sus RAW originales a resolución nativa manteniendo el encuadre exacto al sub-píxel (SIFT + RANSAC + verificación NCC):
```bash
# 1. Validar primero con --dry-run (comprobar NCC y presets detectados):
./reveal.sh redevelop-crops <CARPETA_RECORTES_JPG> \
  --raw-dir <RUTA_SESION_RAW> \
  --workers 2 --dry-run

# 2. Ejecutar el re-revelado definitivo (sobrescribe en sitio a 24 MP float32):
./reveal.sh redevelop-crops <CARPETA_RECORTES_JPG> \
  --raw-dir <RUTA_SESION_RAW> \
  --workers 2
```

### Paso 4 — Verificación Visual Obligatoria (QA 1:1)
Antes de dar una sesión por terminada:
1. Comprobar que no haya archivos corruptos (`< 50 KB`) ni carpetas sueltas inesperadas.
2. Inspeccionar al **100 % (recorte 1:1 nativo)** al menos 3–4 muestras representativas (ISO bajo + ISO alto + un recorte) para verificar nitidez real a resolución completa, negros limpios sin velo grisáceo y ausencia de *banding*.

---

## 3. Catálogo Unificado de 10 Presets Curados (`GUI` + `CLI`)

Fuente única de verdad: [`src/processing/presets_catalog.json`](src/processing/presets_catalog.json) (documentación extendida en [`docs/PRESETS_REVELADO.md`](docs/PRESETS_REVELADO.md)). Consultar siempre con `./reveal.sh presets`.

| ID Canónico | Alias aceptados | Estilo y uso principal |
| :--- | :--- | :--- |
| `electric_chroma_hd` | `electric_chroma` | ★ **Favorito #1**: sombras índigo/zafiro, luces doradas, brillo especular, ideal noche/neones/mercados. |
| `moderna_definida_hd` | `moderna_definida` | ★ **Nitidez HD**: documental limpio, claridad/antineblina cristalina, color fiel y negros firmes. |
| `editorial_viva_hd` | `editorial_viva_intima_hd`, `editorial_viva` | ★ **Retratos**: luz dorada suave, piel orgánica y máxima protección anti-quemado en rojos/telas. |
| `kodachrome_64` | `kodachrome_64_cine`, `kodachrome` | Analógico cálido documental (rojos/ámbar ricos, sin grano). |
| `blancoynegro_platino_hd` | `blancoynegro_platino` | Monocromo platino-paladio de alto microcontraste y negros profundos sin grano. |
| `cinestill_800t` | `cinestill_800t_halacion`, `cinestill` | Tungsteno nocturno teal/ámbar con halación cálida alrededor de focos y velas. |
| `selectivo_platino_hd` | `selectivo_platino` | Aislamiento cromático cálido (rojos/dorados) sobre fondo platino líquido. |
| `clasica_documental_reportaje` | `clasica_documental` | Reportaje exterior equilibrado con antineblina suave y colores naturales. |
| `natgeo_wildlife_hd` | `natgeo_hd`, `natgeo_wildlife` | Fauna/campo/mercado con máximo microcontraste de texturas y pelaje. |
| `bbc_earth_golden_canopy` | `bbc_golden_canopy` | Luz cálida de dosel dorado, sombras verde-bosque y halo atmosférico suave. |

---

## 4. Estándares Técnicos del Motor v3.0 (No Regresar Jamás)

- **Resolución nativa 1:1 (24 MP+)**: en exportación GUI (`save_image` / `render_full_resolution`) y en CLI siempre `half_size=False`; **prohibido** reducir luminancia a `w//2` o guardar el proxy interactivo de `1440px`.
- **Cero cuantización a 8 bits antes del mapeo tonal**: todo el revelado (`WB` → `denoise` → curvas tonales 16-bit `65 536` niveles → `clarity/dehaze` → `split-toning/vibrance` → `sharpen`) opera en `float32`.
- **Denoise adaptativo al ISO EXIF (`read_raw_iso`)**:
  - `ISO <= 800`: `FBDD Off`; en `ISO <= 400`, **cero desenfoque de luminancia** (solo limpieza de croma YCbCr guiada por `Y`).
  - `ISO >= 1000`: `FBDD Light` + NLM residual 1:1 en gamma perceptual sobre `float32`.
- **Sombras ancladas a negro puro**: la recuperación de sombras debe mantener `x=0 -> 0` (*toe-guard*) para evitar velo grisáceo.
- **Enfoque dual-scale ISO-aware**: doble frecuencia (`r=0.75` + `r=1.65`) solo en luminancia con *soft coring* y suelo de sombras adaptados al ISO.
- **Rotación y guardado**: `INTER_LANCZOS4` en giros/recortes y JPEG `quality=96, subsampling=0` (4:4:4).
- **Concurrencia segura en memoria**: usar `--workers 3` por defecto en lotes 24 MP `float32` (y `--workers 2` en `redevelop-crops`) en equipos de ~12–16 GiB RAM para evitar *swap thrashing*.

---

## 5. Interfaz Gráfica (GUI)

```bash
./run.sh
```
La GUI comparte exactamente el mismo motor v3.0 (`src/processing/`) y ofrece:
- Los **10 presets curados** con miniaturas en vivo y deslizador de intensidad `0–100%` (más presets personalizados).
- Panel *Revelado Fotográfico*: Exposición EV, Sombras, Altas Luces, Temperatura WB, Reducción de Ruido, Nitidez HD, **Claridad**, **Antineblina**, **Intensidad Color** y **Enderezado fino (`±15°`)**.
- Acciones rápidas: **`📁 Carpeta` (`Ctrl+Shift+O`)** + tira virtualizada inferior **`🎞️ Tira` (`Ctrl+B`, `Alt+←`/`Alt+→`)** para explorar carpetas con cientos/miles de RAW (miniaturas embebidas `rawpy.extract_thumb`, caché LRU acotada, navegación en pestaña única con memoria de recetas por foto, filtros `Todas / Solo RAW / Editadas` y copiar/pegar ajustes), `✨ Auto-Revelar`, `📐 1:1`, **`📏 Enderezar`** (horizonte automático), `🛡️ Limpiar IA`, `✂️ Fondo`, **`🪄 Borrar IA` (`Ctrl+E`)** (borrado y relleno generativo por contexto 100 % local con `models/lama_fp32.onnx` vía `onnxruntime`, pincel/rectángulo con cursor en vivo, ROI nativo 24 MP y *fallback* offline), **`📂 Lote RAW`** y botón directo **`💬 Chat IA` (`Ctrl+Shift+I`)** con chat 100 % local en proceso (`llama-cpp-python`, **sin Ollama**), *chips* rápidos, badges de cambios aplicados, inspector JSON `{ }` y soporte multi-comando (presets, 13 ajustes v3.0, enderezado, recortes `1:1`/`4:5`/`5:4`/`3:2`/`2:3`/`16:9`/`9:16` y caja normalizada, rotaciones 90°/180°, volteos, deshacer/rehacer y presets custom).
- Al guardar (`Ctrl+S`), renderiza automáticamente desde el RAW/archivo original a **resolución nativa completa** en segundo plano con barra de progreso animada y contador de tiempo en vivo (`ExportProgressDialog`), reproduciendo todas las rotaciones, recortes (incluidos los ejecutados por chat), ajustes y anotaciones vectoriales. Además permite guardar **versiones no destructivas sin exportar** (`🔖 +Versión`, `Ctrl+Shift+S`) en `.bie_versions.json` por carpeta.

---

## 6. Fine-Tuning Local del Asistente Fotográfico IA (`training/`)

Todo el pipeline de entrenamiento QLoRA / MLX, datasets sintéticos y exportación GGUF vive autocontenido en [`training/`](training/README.md) (siguiendo [`docs/finetuning_llm_locales.md`](docs/finetuning_llm_locales.md) y [`docs/como_funciona_finetuning.md`](docs/como_funciona_finetuning.md)):

- **Contrato único V2**: `training/scripts/generate_dataset.py` importa directamente `build_system_prompt()` de `src/processing/llm_chat_agent.py`, garantizando alineación 100 % con el editor (bloque `geometry`, 13 ajustes decimales, 11 presets, 6 acciones, `save_preset_as` y cero cambios en preguntas/negativos).
- **Dataset sintético V2 listo para entrenar** (`training/data/`): **1 059 ejemplos únicos validados** (`train.jsonl`: 953, `valid.jsonl`: 106) + **60 holdout disjuntos** (`test_holdout.jsonl`), con 0 rechazos, 0 fugas, 151 *hard-negatives*, 91 presets custom y 100 conversaciones multi-turno.
- **Feedback local continuo (`user_feedback.jsonl`)**: `src/processing/chat_feedback_store.py` guarda en local cada mensaje/respuesta del chat (`training/data/user_feedback.jsonl`, gitignored) y permite valorar `👍` / `👎` + nota desde la GUI; `prepare_dataset.py` incorpora automáticamente los turnos `👍` validados y separa los `👎` para revisión. Lanzador completo V2 en 1 comando: `./training/scripts/train_v2.sh`.
- **Catálogo exclusivo fine-tuneado (`Lumen`) sin Ollama**: `RevealAssistantDock` ofrece únicamente los 2 modelos fine-tuneados de estudio — **`Lumen Robusta (Máxima precisión)`** (`models/lumen-robusta.gguf`, **941 MB `Q4_K_M`**, `eval_loss=0.03065`: **100 % JSON**, **98.3 % esquema V2**, **96.2 % recall ajustes**, **89.5 % geometría**) y **`Lumen Ligera (Rápida y compacta)`** (`models/lumen-ligera.gguf`, **380 MB `Q4_K_M`**, 2.9s CPU, **95.5 % preset**, **0.0 % FP**), ambos auto-descargables desde GitHub Releases (`models-v2`) y con compatibilidad transparente con nombres heredados (`qwen2.5-*-photo-v2.gguf`). Prioridad automática local: `Lumen Robusta` → `Lumen Ligera`.
- **Higiene Git**: pesos (`*.gguf`, `*.safetensors`, `*.bin`), `training/.venv/`, `training/.tools/` y `training/outputs/` están siempre excluidos en `.gitignore`. Ver comandos paso a paso para lanzar V2 en [`training/README.md`](training/README.md).

---

## 7. Arquitectura del Repositorio y Pruebas

- `main.py` — Punto de entrada único: sin argumentos abre PyQt6; con subcomando CLI (`presets`, `reveal`, `plan`, `redevelop-crops`, `--help`) ejecuta `src/cli.py` **sin importar PyQt6**.
- `run.sh` / `reveal.sh` — Lanzadores portables que crean/usan el `venv/` local del repositorio.
- `src/processing/`:
  - `raw_developer.py` — Decodificador RAW 16-bit v3.0 y operadores `float32` de estudio.
  - `presets_catalog.json` — Catálogo único de los 10 presets curados.
  - `preset_engine.py` — Ejecutor unificado `apply_studio_preset_params` + `resolve_preset_id` + presets custom.
  - `reveal_assistant.py` — Diagnóstico de escena/ISO, `compute_auto_develop_params`, Smart Crop 1:1 y limpieza IA/C2PA.
  - `batch_developer.py` — Motor *headless* de sesiones, recetas JSON, hojas de contacto y `redevelop_crops_from_raw` (SIFT + NCC).
  - `llm_chat_agent.py` — Agente conversacional Qwen 2.5 GGUF + parser NLU.
- `src/model/image_model.py` — Proxy `1440px` + registro geométrico normalizado + `render_full_resolution()`.
- `src/ui/` — `main_window.py`, `editor_tab.py`, `canvas_widget.py`, `preset_gallery_dock.py`, `assistant_dock.py`, `batch_dialog.py`, `start_page.py`.
- `training/` — Pipeline portable QLoRA/MLX, datasets sintéticos V2 (`training/data/*.jsonl`), reportes de evaluación (`training/reports/`) y lanzador `./training/scripts/train_v2.sh`. Los GGUF V2 + LoRAs se publican en GitHub Releases (`models-v2`) con auto-descarga integrada en el editor.
- `openspec/specs/` — Especificaciones vivas (`raw-developer`, `preset-engine`, `smart-reveal-assistant`, `cli-batch-developer`, `qwen-chat-agent`, `image-editor-core`).

### Suite de Pruebas Obligatoria
Ejecutar siempre tras cualquier modificación de código:
```bash
QT_QPA_PLATFORM=offscreen PYTHONPATH=. ./venv/bin/pytest -v
```
*(Nota: `tests/conftest.py` aísla `CUSTOM_PRESETS_PATH` en `tmp_path` para no modificar `~/.image_editor_custom_presets.json`).*
