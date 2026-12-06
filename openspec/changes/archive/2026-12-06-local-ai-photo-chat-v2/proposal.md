# Proposal: Chat IA Local de Revelado y Geometría + Dataset V2 (`local-ai-photo-chat-v2`)

## Why

La versión V1 del asistente fotográfico embebido demostró que un modelo ligero cuantizado en GGUF (`qwen2.5-0.5b-photo-v1.gguf`, 380 MB) puede ejecutarse **100 % en local dentro del proceso de Python** (`llama-cpp-python`, sin Ollama ni servicios externos) con una mejora drástica sobre el modelo base (de 6.2 % a 93.8 % en acierto de preset).

Sin embargo, el análisis del benchmark V1 y el uso real del editor revelaron tres limitaciones clave:

1. **Comandos geométricos incompletos y no combinables**: En V1 solo existían acciones excluyentes `smart_crop_1x1` y `auto_straighten`, lo que impedía recortar a otros formatos (`4:5`, `16:9`, `3:2`, `9:16`, recorte por coordenadas normalizadas), rotar 90°/180°, voltear o combinar geometría + revelado + preset en un único turno JSON.
2. **Visibilidad y ergonomía del Chat IA**: El panel de chat quedaba oculto por defecto tras la pestaña de Presets, sin botón directo en la barra de herramientas, sin atajo rápido, sin indicador de estado del motor local GGUF, sin botones de sugerencias rápidas (*chips*), sin badges de cambios aplicados ni vista del JSON ejecutado.
3. **Debilidades puntuales del dataset V1 (513 ejemplos)**: Se detectaron 5 puntos de mejora en holdout: confusión de escala porcentaje vs `0..1` en `clarity`, falsos positivos al preguntar qué hace un preset o decir *"solo estoy mirando"* (28.6 %), confusión en paráfrasis de recorte 1:1 y conservación del preset activo en suavizado multi-turno.

## What Changes

1. **Contrato JSON V2 Unificado (`llm_chat_agent.py`)**:
   - Extiende la respuesta JSON estructurada con un bloque dedicado `"geometry"` (`auto_straighten`, `crop_aspect`, `crop_box`, `rotate_90`, `flip`) y acción `"redo"`, permitiendo combinar **geometría + revelado + preset + ajustes + guardar preset personalizado** en una sola respuesta JSON determinista, manteniendo 100 % de retrocompatibilidad con respuestas V1.
   - Registra el slot `Qwen 2.5 1.5B (Foto v2 Fine-Tuned)` (`models/qwen2.5-1.5b-photo-v2.gguf`) junto a `Foto v1` y los modelos base, autodetectando el mejor modelo local instalado en `models/` sin Ollama ni demonios externos.
2. **Motor Geométrico Nativo 24 MP (`reveal_assistant.py`, `image_model.py`, `editor_tab.py`)**:
   - Generaliza el recorte inteligente guiado por saliencia a cualquier relación de aspecto (`compute_smart_aspect_crop`: `1:1`, `4:5`, `5:4`, `3:2`, `2:3`, `16:9`, `9:16`) y añade recorte por caja normalizada (`crop_normalized([x1, y1, x2, y2])`), registrando todas las operaciones en `_geo_ops` para reproducirlas a resolución nativa 24 MP al guardar.
3. **Experiencia de Chat Local de Primer Nivel (`assistant_dock.py`, `main_window.py`)**:
   - Botón directo `💬 Chat IA` (`Ctrl+Shift+I`) en la barra principal que abre/enfoca el panel de chat local.
   - Indicador en vivo del motor local (`🟢 Local GGUF · Sin Ollama`), barra de *chips* rápidos (`✨ Auto-Revelar`, `📏 Enderezar`, `📐 4:5`, `📐 1:1`, `🎨 Electric Chroma`, `↩ Deshacer`), botón limpiar chat, badges visuales de cada acción/preset/ajuste aplicado, latencia y opción de inspeccionar el JSON ejecutado.
   - Ejecución multi-comando atómica en `MainWindow.on_chat_command_executed()` sincronizando lienzo, sliders, galería de presets e historial.
4. **Dataset Sintético Mejorado para V2 (`training/`)**:
   - Amplía y balancea el corpus sintético de 513 a **>1 100 ejemplos validados** (`train.jsonl` + `valid.jsonl`) y un nuevo **`test_holdout.jsonl` de 60 casos disjuntos**, cubriendo:
     - Todos los presets curados y personalizados, las 13 variables v3.0 en escala estricta `float`, todo el bloque `geometry` (7 ratios de recorte, `crop_box`, rotaciones, volteos, `auto_straighten`, `straighten_angle`), recetas compuestas multi-comando, acciones globales (`auto_develop`, `clean_ai`, `reset`, `undo`, `redo`), multi-turno y un **~16 % de hard-negatives** (preguntas sobre cada uno de los 10 presets, negaciones explícitas y defensa contra *prompt injection*) para llevar los falsos positivos a ~0 %.

## Impact

- **100 % local y portable**: Sin Ollama, sin servidores HTTP, sin dependencias fuera de `basic_image_editor/`.
- **Resolución nativa preservada**: Todos los recortes, rotaciones y enderezados lanzados por chat se reproducen en `render_full_resolution()` a 24 MP `float32`.
- **Retrocompatibilidad garantizada**: Los modelos V1 (`qwen2.5-0.5b-photo-v1.gguf`) y base (`0.5B`/`1.5B`) siguen funcionando de forma transparente mientras el dataset V2 queda validado y listo para entrenar `v2`.
