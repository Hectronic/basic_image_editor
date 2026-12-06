# Design: Registro Local de Conversaciones y Valoración para Fine-Tuning

## 1. Formato JSONL de Almacenamiento Local (`training/data/user_feedback.jsonl`)

Cada turno del chat se almacena como una línea JSON autocontenida:

```json
{
  "id": "20261205T082500_a1b2c3d4",
  "timestamp": "2026-12-05T08:25:00+01:00",
  "model_used": "qwen2.5-1.5b-photo-v2.gguf",
  "latency_ms": 1420.5,
  "photo_state": {
    "active_preset": "none",
    "preset_intensity": 1.0,
    "ev": 0.0,
    "shadows": 0.0,
    "highlights": 0.0,
    "wb_temp": 0.0,
    "denoise": 0.0,
    "sharpen": 0.0,
    "clarity": 0.0,
    "dehaze": 0.0,
    "vibrance": 0.0,
    "straighten_angle": 0.0,
    "brightness": 1.0,
    "contrast": 1.0,
    "saturation": 1.0,
    "iso": 400,
    "scene_type": "Mercado",
    "recommended_preset": "editorial_viva_hd"
  },
  "history": [],
  "user_message": "Endereza el horizonte y aplica Editorial Viva HD al 85%",
  "assistant_response": {
    "reply": "...",
    "action": "update",
    "preset": "editorial_viva_hd",
    "preset_intensity": 0.85,
    "adjustments": { "...": null },
    "geometry": { "auto_straighten": true, "crop_aspect": null, "crop_box": null, "rotate_90": 0, "flip": null },
    "save_preset_as": null
  },
  "raw_json": "{...}",
  "rating": 1,
  "feedback_note": "Perfecto para retratos",
  "rated_at": "2026-12-05T08:25:12+01:00"
}
```

### Privacidad y Seguridad
- El archivo `training/data/user_feedback.jsonl` está excluido explícitamente en `.gitignore`.
- `photo_state` se sanea conservando únicamente claves numéricas/categóricas del estado de revelado (excluyendo rutas de disco o nombres de archivo).
- Las escrituras de actualización de rating se hacen atómicamente mediante archivo temporal + `os.replace()` bajo `threading.Lock`.

## 2. Flujo de Interacción en la GUI (`RevealAssistantDock`)

1. El usuario envía un mensaje -> `LLMChatWorker` ejecuta el GGUF local.
2. Al recibir `result` en `_on_agent_response()`:
   - `self.feedback_store.record_interaction(...)` guarda el turno inmediatamente con `rating=None` y devuelve `interaction_id`.
   - La burbuja renderizada en `QTextBrowser` incluye enlaces interactivos `rate:<id>:up`, `rate:<id>:down` y `note:<id>`.
   - La barra inferior de valoración activa los botones `👍 Útil`, `👎 Mejorable` y `📝 Nota` enlazados al último `interaction_id`, actualizando el resumen `📊 N guardadas · X 👍 · Y 👎`.
3. Al valorar (ya sea desde la barra inferior o haciendo clic en `👍`/`👎` de cualquier burbuja anterior):
   - Se llama a `feedback_store.update_rating(interaction_id, rating, note)`.
   - Se muestra confirmación visual discreta en el panel y se refresca el contador.

## 3. Integración con el Pipeline de Fine-Tuning (`training/scripts/prepare_dataset.py`)

```text
seed_examples.jsonl + generated_synthetic.jsonl
         +
user_feedback.jsonl (solo rating == 1 -> ChatML V2 canónico)
         │
         ▼
Validación estricta V2 + Filtro fuga cero contra test_holdout.jsonl + Deduplicación
         │
         ├──> train.jsonl (90 %) + valid.jsonl (10 %)
         └──> (rating == -1) -> training/outputs/negative_feedback_review.jsonl (solo revisión)
```
