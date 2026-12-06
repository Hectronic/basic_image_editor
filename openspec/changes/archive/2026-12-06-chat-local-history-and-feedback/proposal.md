# Proposal: Registro Local de Conversaciones y Valoración para Fine-Tuning (`chat-local-history-and-feedback`)

## Why

Hasta ahora, las conversaciones mantenidas en el **Chat IA Local** de `Basic Image Editor` vivían únicamente en memoria durante la sesión (`self.chat_history`) y se perdían al cerrar el editor o limpiar el chat. Esto impedía:

1. **Conservar un histórico local reutilizable** de peticiones reales del usuario y respuestas JSON del modelo junto al estado de la fotografía.
2. **Valorar cada resultado directamente desde el chat** (`👍` útil / `👎` mejorable + nota opcional) para distinguir respuestas de alta calidad de errores del modelo.
3. **Cerrar el ciclo de mejora continua (RLAIF / SFT iterativo)** realimentando automáticamente los ejemplos aprobados por el usuario al pipeline `training/scripts/prepare_dataset.py` para futuras versiones del modelo (`V2`, `V3`, ...).

## What Changes

1. **Almacén Local Persistente (`src/processing/chat_feedback_store.py`)**:
   - Persiste cada interacción en formato JSONL local (`training/data/user_feedback.jsonl`, excluido de Git en `.gitignore` por privacidad), guardando: `id`, `timestamp`, `model_used`, `latency_ms`, `photo_state`, `history`, `user_message`, `assistant_response` (JSON estructurado V2), `raw_json`, `rating` (`null` | `1` | `-1`), `feedback_note` y `rated_at`.
   - Nunca guarda píxeles ni rutas absolutas de archivos del disco.
   - Permite actualización atómica de valoraciones (`update_rating`), estadísticas en vivo (`get_stats`) y conversión a formato ChatML estricto (`to_chatml_record` / `export_sft_examples`) usando `build_system_prompt(photo_state)`.
2. **Controles de Valoración en el Chat (`src/ui/assistant_dock.py`)**:
   - Registra automáticamente cada turno del chat en `ChatFeedbackStore` al recibir respuesta.
   - Añade controles de valoración en dos niveles:
     - **Barra de valoración directa** bajo el chat (`👍 Útil`, `👎 Mejorable`, `📝 Nota`) para valorar el último resultado en 1 clic, junto a un contador en vivo (`📊 N guardadas · X 👍 · Y 👎`).
     - **Enlaces interactivos inline** (`👍` / `👎`) en cada burbuja del historial de chat para valorar o corregir la valoración de cualquier turno anterior.
3. **Integración en el Pipeline de Entrenamiento (`training/scripts/prepare_dataset.py`)**:
   - Lee automáticamente `training/data/user_feedback.jsonl` (si existe):
     - Incorpora ejemplos con `rating == 1` tras pasar validación estricta V2 y filtro de fuga cero contra `test_holdout.jsonl`.
     - Nunca inyecta interacciones con `rating == -1` ni sin valorar (`rating == null`) como positivos de entrenamiento; exporta los negativos a `training/outputs/negative_feedback_review.jsonl` para revisión y creación de *hard-negatives*.
4. **Aislamiento en Tests (`tests/conftest.py` + `tests/test_training_pipeline.py`)**:
   - Aísla la ruta del registro local durante `pytest` mediante fixture `autouse` para no contaminar nunca los datos reales del usuario.

## Impact

- **100 % local y privado**: Todo queda en `training/data/user_feedback.jsonl` (gitignored), sin telemetría externa ni servicios de terceros.
- **Retroalimentación real para V2/V3**: Cada valoración positiva del usuario enriquece directamente futuras iteraciones del modelo local.
