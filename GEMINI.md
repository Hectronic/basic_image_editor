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

## 3. Catálogo Unificado de 144 Presets y Subvariantes (36 Familias × 4 · `GUI` + `CLI` + `Lote`)

Fuente única de verdad: [`src/processing/presets_catalog.json`](src/processing/presets_catalog.json) + matriz de subvariantes en [`src/processing/preset_engine.py`](src/processing/preset_engine.py) + recomendador semántico y preferencias en [`src/processing/preset_recommender.py`](src/processing/preset_recommender.py) (7 categorías consistentes en toda la app). Consultar familias con `./reveal.sh presets` o todas las 144 subvariantes con `./reveal.sh presets --variants`.

| Categoría | Familias Maestras (cada una con Estándar + 3 subvariantes) |
| :--- | :--- |
| **★ Destacados (3 · 12 presets)** | `electric_chroma_hd`, `moderna_definida_hd`, `editorial_viva_hd` *(Suave / Intensa / Cálida)* |
| **🗞️ Documental & Reportaje (5 · 20 presets)** | `clasica_documental_reportaje`, `natgeo_wildlife_hd`, `leica_street_crisp`, `arquitectura_acero_hd`, `paisaje_alpes_hd` *(Limpia / Contraste / Fría Editorial)* |
| **🎞️ Analógico & Película (7 · 28 presets)** | `kodachrome_64`, `kodak_portra_400`, `fuji_velvia_50`, `fuji_classic_chrome`, `kodak_gold_200`, `agfa_vista_retro`, `fuji_pro_400h` *(Sobreexp. +1 / Push +1 / Mate & Grano)* |
| **🎬 Cine & Nocturno (7 · 28 presets)** | `cinestill_800t`, `bbc_earth_golden_canopy`, `teal_orange_blockbuster`, `neon_tokyo_cyber`, `hora_dorada_cine`, `hora_azul_nordica`, `cinema_blade_amber` *(Atmosférica / Dramática / Halación Cine)* |
| **👤 Retrato & Moda (4 · 16 presets)** | `retrato_piel_seda`, `moda_pastel_aireado`, `editorial_moody_ambar`, `boda_atemporal_suave` *(Luminosa / Dorada / Mate Editorial)* |
| **◐ Blanco y Negro (6 · 24 presets)** | `blancoynegro_platino_hd`, `tri_x_400_callejero`, `ilford_hp5_suave`, `bn_clave_alta_estudio`, `bn_sepia_archivo`, `leica_monochrom_crisp` *(Alto Contraste / Grises Suaves / Selenio & Grano)* |
| **🎨 Artístico & Creativo (4 · 16 presets)** | `selectivo_platino_hd`, `cross_process_lomo`, `mate_bosque_nordico`, `verano_mediterraneo` *(Sutil / Impacto / Mate Vintage)* |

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
La GUI comparte exactamente el mismo motor v3.1 (`src/processing/`) organizado con la **misma arquitectura de 6 dominios** (`Archivo`, `Edición`, `Geometría`, `Filtros`, `IA`, `Vista`) en barra de menús, barra de herramientas agrupada, barras contextuales y panel derecho plegable:
- **144 presets y subvariantes en 7 categorías**: el panel `🎨 Filtros` muestra por defecto una **selección ajustada a la foto actual (`✨ Selección ajustada`)** + barra persistente de **🕒 Últimos usados** + píldoras de **subvariantes** en 1 clic + favoritos + buscador semántico; y **`🗂️ Explorar todos (144)` (`Ctrl+P`)** abre el Explorador Visual completo (`src/ui/preset_browser_dialog.py`) con categorías, etiquetas clicables y cuadrícula lazy de previsualizaciones en vivo.
- **Asistente IA flotante (`Lumen` — `FloatingAssistantMascot` + `RevealAssistantDock`)**: personaje animado flotante en la esquina inferior derecha (arrastrable a cualquier punto de la ventana; doble clic para volver a la esquina; clic derecho para acciones rápidas) que abre un chat flotante conectado con la sesión activa para revelar, enderezar, recortar, aplicar el mejor preset, elegir uno guiado por el usuario, alterar presets/subvariantes o sugerir existentes con chips clicables en 1 clic.
- Panel *Revelado Fotográfico* agrupado en secciones plegables (`Luz y Tono`, `Color`, `Detalle y Atmósfera`, `Geometría y Enderezado`, `Ajustes Clásicos`).
- **Estudio de Enderezado (`📏 Enderezar`)**: auto-enderezado sub-píxel mejorado (`src/processing/straighten.py`: OpenCV LSD + Hough adaptativo + coherencia direccional anti-ruido + compensación de perspectiva en edificios), herramientas interactivas de trazado en lienzo (**`➖ Eje Horiz.`**, **`┃ Eje Vert.`**, **`⚖️ Eje Auto`**), pasos finos (`±0.1° / ±0.5°`), `↺ 0°` y guías configurables (`Tercios 3×3`, `Nivel 6×6`, `Áurea`, `Diagonales`, `✚ Centro`).
- Acciones agrupadas: **`Abrir ▾` (`Ctrl+O` / `Ctrl+Shift+O` carpeta / `📂 Lote RAW`)**, **`Guardar ▾` (`Ctrl+S` exportar HD / `Ctrl+Shift+S` versión sin exportar)**, tira virtualizada **`🎞️ Tira` (`Ctrl+B`, `Alt+←`/`Alt+→`)**, **`✂️ Recortar ▾`** (proporciones interactivas `Libre`, `1:1`, `4:3`, `4:5`, `3:2`, `16:9` + `⇄ Invertir` + `✨ Auto-centrar`), **`⟳ Transformar ▾`** (`90°`/`180°`/volteos), **`✨ Auto-Revelar` (`Ctrl+R`)**, **`🪄 Borrar IA` (`Ctrl+E`, LaMa ONNX local)** y **`🤖 IA ▾`** (`💬 Chat IA` `Ctrl+Shift+I`, `✂️ Fondo`, `🛡️ Limpiar IA`).
- Al guardar (`Ctrl+S` → `ExportOptionsDialog`, o `Guardar ▾ ▸ Exportar rápido como...`), permite elegir entre **15 formatos nativos** (`JPEG HD 4:4:4`, `PNG 8-bit`, **`PNG 16-bit`**, `WebP`, `WebP Sin pérdida`, **`AVIF`**, `TIFF 8-bit`, **`TIFF 16-bit`**, `JPEG 2000`, `PDF 300 DPI`, `BMP`, `TGA`, `QOI`, `GIF`, `ICO`) — compartidos también por CLI (`--format`) y Lote —, renderiza a **resolución nativa completa** en segundo plano (`ExportProgressDialog`, con `uint16` directo desde `float32` en `TIFF/PNG 16-bit`) y **guarda automáticamente una versión no destructiva** en `.bie_versions.json` en cada exportación (además de `🔖 +Versión` `Ctrl+Shift+S` sin exportar).

---

## 6. Fine-Tuning Local del Asistente Fotográfico IA (`training/`)

Todo el pipeline de entrenamiento QLoRA / MLX, datasets sintéticos y exportación GGUF vive autocontenido en [`training/`](training/README.md) (siguiendo [`docs/finetuning_llm_locales.md`](docs/finetuning_llm_locales.md) y [`docs/como_funciona_finetuning.md`](docs/como_funciona_finetuning.md)):

- **Contrato único V2**: `training/scripts/generate_dataset.py` importa directamente `build_system_prompt()` de `src/processing/llm_chat_agent.py`, garantizando alineación 100 % con el editor (bloque `geometry`, 13 ajustes decimales, 11 presets, 6 acciones, `save_preset_as` y cero cambios en preguntas/negativos).
- **Dataset sintético V2 listo para entrenar** (`training/data/`): **1 059 ejemplos únicos validados** (`train.jsonl`: 953, `valid.jsonl`: 106) + **60 holdout disjuntos** (`test_holdout.jsonl`), con 0 rechazos, 0 fugas, 151 *hard-negatives*, 91 presets custom y 100 conversaciones multi-turno.
- **Feedback local continuo (`user_feedback.jsonl`)**: `src/processing/chat_feedback_store.py` guarda en local cada mensaje/respuesta del chat (`training/data/user_feedback.jsonl`, gitignored) y permite valorar `👍` / `👎` + nota desde la GUI; `prepare_dataset.py` incorpora automáticamente los turnos `👍` validados y separa los `👎` para revisión. Lanzador completo V2 en 1 comando: `./training/scripts/train_v2.sh`.
- **Catálogo exclusivo fine-tuneado (`Lumen`) sin Ollama**: `RevealAssistantDock` ofrece los 3 modelos curados de estudio — **`Lumen Visión (Multimodal 3B)`** (`models/lumen-vision.gguf` + `lumen-vision-mmproj.gguf` vía `Qwen25VLChatHandler`, que recibe la imagen real `<=512px` junto al texto), **`Lumen Robusta (Máxima precisión)`** (`models/lumen-robusta.gguf`, **941 MB `Q4_K_M`**) y **`Lumen Ligera (Rápida y compacta)`** (`models/lumen-ligera.gguf`, **380 MB `Q4_K_M`**). Prioridad automática local: `Lumen Visión` (si GGUF + mmproj están presentes) → `Lumen Robusta` → `Lumen Ligera`.
- **Captura continua de preferencias y pipeline VLM (`training/`)**: cada versión guardada, exportación o preset propio se registra en `training/data/user_preferences.jsonl` + miniaturas 384 px en `preference_thumbs/` (gitignored) para re-entrenar tanto texto (`./training/scripts/train_v2.sh`) como visión multimodal QLoRA 4-bit sobre `Qwen2.5-VL-3B-Instruct` (`./training/scripts/train_vlm.sh`).
- **Higiene Git**: pesos (`*.gguf`, `*.safetensors`, `*.bin`), `training/.venv/`, `training/.tools/` y `training/outputs/` están siempre excluidos en `.gitignore`. Ver comandos paso a paso para lanzar V2 en [`training/README.md`](training/README.md).

---

## 7. Arquitectura del Repositorio y Pruebas

- `main.py` — Punto de entrada único: sin argumentos abre PyQt6 (soporta `--mcp [--mcp-port 8765]` para activar el servidor MCP en vivo); con subcomando CLI (`presets`, `reveal`, `plan`, `redevelop-crops`, `mcp`, `--help`) ejecuta `src/cli.py` **sin importar PyQt6**.
- `run.sh` / `reveal.sh` — Lanzadores portables que crean/usan el `venv/` local del repositorio.
- `src/processing/`:
  - `raw_developer.py` — Decodificador RAW 16-bit v3.0 y operadores `float32` de estudio.
  - `export_formats.py` — Motor unificado de exportación en 15 formatos (incluyendo TIFF/PNG 16-bit reales desde `float32`, AVIF, WebP, JP2, PDF).
  - `presets_catalog.json` — Catálogo único de las 36 familias maestras (144 presets con subvariantes).
  - `preset_engine.py` — Ejecutor unificado `apply_studio_preset_params` + `resolve_preset_id` + presets custom.
  - `reveal_assistant.py` — Diagnóstico de escena/ISO, `compute_auto_develop_params`, Smart Crop 1:1 y limpieza IA/C2PA.
  - `batch_developer.py` — Motor *headless* de sesiones, recetas JSON, hojas de contacto y `redevelop_crops_from_raw` (SIFT + NCC).
  - `llm_chat_agent.py` — Agente conversacional Qwen 2.5 GGUF + parser NLU.
- `src/mcp_server.py` — Servidor MCP (*Model Context Protocol*, JSON-RPC 2.0 puro Python) con transporte `stdio`, HTTP Streamable (`POST /mcp`) y SSE (`GET /sse`), acceso completo a los 14 parámetros, 144+ presets, geometría, historial, versiones, previsualización JPEG y exportación en 15 formatos.
- `src/model/image_model.py` — Proxy `1440px` + registro geométrico normalizado + `render_full_resolution()`.
- `src/ui/` — `main_window.py`, `editor_tab.py`, `canvas_widget.py`, `preset_gallery_dock.py`, `assistant_dock.py`, `gui_mcp.py`, `batch_dialog.py`, `start_page.py`.
- `training/` — Pipeline portable QLoRA/MLX, datasets sintéticos V2 (`training/data/*.jsonl`), reportes de evaluación (`training/reports/`) y lanzador `./training/scripts/train_v2.sh`. Los GGUF V2 + LoRAs se publican en GitHub Releases (`models-v2`) con auto-descarga integrada en el editor.
- `openspec/specs/` — Especificaciones vivas (`raw-developer`, `preset-engine`, `smart-reveal-assistant`, `cli-batch-developer`, `qwen-chat-agent`, `mcp-server`, `image-editor-core`).

### Suite de Pruebas Obligatoria
Ejecutar siempre tras cualquier modificación de código:
```bash
QT_QPA_PLATFORM=offscreen PYTHONPATH=. ./venv/bin/pytest -v
```
*(Nota: `tests/conftest.py` aísla `CUSTOM_PRESETS_PATH` en `tmp_path` para no modificar `~/.image_editor_custom_presets.json`).*
