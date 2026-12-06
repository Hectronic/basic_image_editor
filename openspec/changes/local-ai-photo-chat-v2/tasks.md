# Tasks: `local-ai-photo-chat-v2`

- [x] 1. Crear cambio OpenSpec (`proposal.md`, `design.md`, delta spec, `tasks.md`) y sincronizar `openspec/specs/qwen-chat-agent/spec.md`.
- [x] 2. Implementar recorte inteligente multi-aspecto (`compute_smart_aspect_crop`) en `src/processing/reveal_assistant.py` y métodos `smart_crop_aspect()` / `crop_normalized()` con replay 24 MP `_geo_ops` en `src/model/image_model.py` y `src/ui/editor_tab.py`.
- [x] 3. Actualizar `src/processing/llm_chat_agent.py` al contrato JSON V2 (`geometry`, `redo`, slot `Foto v2 Fine-Tuned`, auto-detección local GGUF sin Ollama, NLU fallback completo y retrocompatibilidad V1).
- [x] 4. Mejorar la interfaz del Chat Local en `src/ui/assistant_dock.py` (estado local GGUF sin Ollama, *chips* rápidos, badges de cambios aplicados, inspector JSON opcional, botón limpiar chat) y conectar ejecución multi-comando + botón/atajo `💬 Chat IA` (`Ctrl+Shift+I`) en `src/ui/main_window.py`.
- [x] 5. Crear y generar el dataset mejorado V2 (`training/scripts/generate_dataset.py`, `prepare_dataset.py`) con 1 059 ejemplos validados + 60 casos holdout disjuntos, cobertura completa de geometría/presets/ajustes/multi-comando/multi-turno y hard-negatives reforzados.
- [x] 6. Actualizar `training/scripts/evaluate_holdout.py`, `training/README.md`, `GEMINI.md` y documentación del repositorio para el flujo V2.
- [x] 7. Añadir tests unitarios y de integración GUI/modelo/dataset en `tests/` y verificar el 100 % de la suite `pytest` en verde.
