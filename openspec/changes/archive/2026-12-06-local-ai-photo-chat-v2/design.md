# Design: Chat IA Local de Revelado y Geometría + Dataset V2

## 1. Arquitectura 100 % Local En Proceso (Sin Ollama ni Servicios Externos)

```text
[Usuario en RevealAssistantDock]
   │  (mensaje + historial + estado foto 18 campos)
   ▼
[LLMChatWorker (QThread)]
   │  llama_cpp.Llama (en proceso, models/*.gguf)
   │  Prioridad automática:
   │    1. models/qwen2.5-1.5b-photo-v2.gguf  (Foto v2 Fine-Tuned)
   │    2. models/qwen2.5-0.5b-photo-v1.gguf  (Foto v1 Fine-Tuned)
   │    3. models/qwen2.5-0.5b-instruct.gguf  (Base 0.5B auto-descargable)
   │    4. models/qwen2.5-1.5b-instruct.gguf  (Base 1.5B auto-descargable)
   │  Fallback determinista offline: parse_natural_language_fallback()
   ▼
[normalize_agent_response()]  ── Valida esquema V2, clamping, escalado % y guardrails
   │
   ▼
[MainWindow.on_chat_command_executed(cmd)]
   ├── 1. Flujo global inmediato: undo / redo / reset
   ├── 2. clean_ai / auto_develop (si aplica)
   ├── 3. Geometría 24MP (_geo_ops): rotate_90 -> flip -> auto_straighten -> crop_aspect | crop_box
   ├── 4. Preset + preset_intensity + 13 ajustes float32 (incl. straighten_angle)
   ├── 5. save_preset_as -> persistencia JSON + refresco PresetGalleryDock
   └── 6. Render lienzo + push_state() + sync sliders/presets/historial + badges en chat
```

## 2. Contrato JSON V2

El modelo SIEMPRE responde exclusivamente con un objeto JSON válido con esta estructura exacta:

```json
{
  "reply": "Explicación breve en español de los cambios o respuesta a la consulta",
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
    "clarity": null,
    "dehaze": null,
    "vibrance": null,
    "straighten_angle": null,
    "brightness": null,
    "contrast": null,
    "saturation": null
  },
  "geometry": {
    "auto_straighten": false,
    "crop_aspect": null,
    "crop_box": null,
    "rotate_90": 0,
    "flip": null
  },
  "save_preset_as": null
}
```

### Reglas del Esquema V2
- `action`: `"update"` | `"auto_develop"` | `"clean_ai"` | `"reset"` | `"undo"` | `"redo"` (retrocompatibilidad en `normalize_agent_response`: `"smart_crop_1x1"` se traduce también a `geometry.crop_aspect = "1:1"` y `"auto_straighten"` a `geometry.auto_straighten = true`).
- `preset`: ID canónico presente en `PRESET_DEFINITIONS` (los 10 presets curados, `"none"`, o presets personalizados) o `null`.
- `preset_intensity`: `float` en `[0.0, 1.0]` o `null`.
- `adjustments`: todos los valores en su escala canónica (`ev: -1.5..1.5`, `shadows/highlights/wb_temp: -1..1`, `denoise/sharpen/clarity/dehaze: 0..1`, `vibrance: -0.5..1`, `straighten_angle: -15..15`, `brightness/contrast: 0.5..1.5`, `saturation: 0..2`). En preguntas/negaciones, **TODOS** deben ser `null` (nunca `0.0` innecesario).
- `geometry`:
  - `auto_straighten`: `bool` (`false` por defecto).
  - `crop_aspect`: `null` o uno de `["1:1", "4:5", "5:4", "3:2", "2:3", "16:9", "9:16"]`.
  - `crop_box`: `null` o `[x1, y1, x2, y2]` en `[0.0, 1.0]` con `x2 - x1 >= 0.10` y `y2 - y1 >= 0.10`. Mutuamente excluyente con `crop_aspect` en generación (si ambos llegan, `crop_box` tiene prioridad).
  - `rotate_90`: entero en `{0, 90, -90, 180}` (`90` = 90° antihorario / izquierda, `-90` = 90° horario / derecha, consistente con `ImageModel.rotate`).
  - `flip`: `null` | `"horizontal"` | `"vertical"`.
- `save_preset_as`: `string` no vacío con el nombre del nuevo preset personalizado, o `null`.

## 3. Recorte Multi-Aspecto Guiado por Saliencia (`compute_smart_aspect_crop`)

Para cualquier relación de aspecto `w_ratio:h_ratio` sobre una imagen `(H, W)`:
1. Calcula la ventana máxima `(crop_w, crop_h)` que cabe dentro de `(W, H)` manteniendo `crop_w / crop_h == w_ratio / h_ratio`.
2. Calcula el mapa de energía visual (gradiente Sobel + contraste local + ligero sesgo central y regla de los tercios superior para retratos).
3. Evalúa la ventana deslizante mediante imagen integral (`cv2.integral`) en tiempo $O(H \cdot W)$ para hallar el origen `(x, y)` de máxima saliencia.
4. `ImageModel.smart_crop_aspect()` y `ImageModel.crop_normalized()` registran `{"op": "crop", "box_norm": (x1, y1, x2, y2)}` en `self._geo_ops`, garantizando que `render_full_resolution()` reproduzca el encuadre exacto sobre el RAW de 24 MP.

## 4. Diseño del Dataset Mejorado V2 (`training/`)

Objetivo: superar todas las debilidades detectadas en el benchmark V1 y cubrir el contrato V2 completo con >1 100 ejemplos de entrenamiento/validación + 60 holdout disjuntos:
- **Presets y escenas reales**: cobertura equilibrada de los 11 presets (`none` + 10 curados) en escenas reales de nuestras sesiones (mercados, Bangkok, monos ISO 3200, bomberos, tren, festival Kali, retratos, arquitectura, paisajes).
- **Geometría completa**: ejemplos dedicados y combinados para los 7 ratios de `crop_aspect`, recortes `crop_box` (bordes, primer plano, tercios), `auto_straighten`, `straighten_angle` explícito, `rotate_90` (`90`, `-90`, `180`) y `flip` (`horizontal`, `vertical`).
- **Recetas compuestas multi-comando**: combinar geometría + revelado + preset + guardado de preset personalizado en una sola instrucción JSON.
- **Hard-Negatives reforzados (~16 % del dataset)**: preguntas sobre los 10 presets (`"¿Qué hace Clásica Documental?"`, `"¿Cuándo usar CineStill?"`), rechazos explícitos (`"No toques el brillo ni el preset, solo estoy mirando"`), dudas y ataques de *prompt injection*, exigiendo **estrictamente todos los campos en `null` / neutros** (cero falsos positivos).
- **Multi-turno coherente**: conversaciones de 2 turnos reflejando el formato exacto de `chat_history` del editor (incluyendo suavizado de intensidad conservando el preset activo, refinamiento incremental y deshacer).
- **Control estricto de calidad**: `prepare_dataset.py` valida el esquema V2 completo, rechaza valores fuera de rango o porcentajes `>1.0` en sliders `0..1`, garantiza **0 fugas** contra `test_holdout.jsonl` y genera un split estratificado/determinista 90/10.
