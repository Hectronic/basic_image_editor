# Tasks: `chat-local-history-and-feedback`

- [x] 1. Crear cambio OpenSpec (`proposal.md`, `design.md`, delta spec, `tasks.md`) y sincronizar `openspec/specs/qwen-chat-agent/spec.md`.
- [x] 2. Implementar `src/processing/chat_feedback_store.py` (persistencia JSONL atómica, saneado de estado sin PII/rutas, `record_interaction`, `update_rating`, `get_stats`, `to_chatml_record`, `export_sft_examples`).
- [x] 3. Integrar guardado automático, barra de valoración (`👍`, `👎`, `📝 Nota`), enlaces inline por burbuja y contador en vivo en `src/ui/assistant_dock.py`.
- [x] 4. Añadir `training/data/user_feedback.jsonl` a `.gitignore`, aislarlo en `tests/conftest.py`, crear `training/scripts/train_v2.sh` e integrarlo en `training/scripts/prepare_dataset.py` (`rating == 1` -> SFT validado; `rating == -1` -> revisión).
- [x] 5. Añadir tests unitarios y GUI en `tests/test_training_pipeline.py` y verificar la suite completa `pytest` (37/37 PASSED).
- [x] 6. Entrenar, fusionar, exportar a GGUF `Q4_K_M` y evaluar **`0.5B V2`** (`models/qwen2.5-0.5b-photo-v2.gguf`, 380 MB): **98.3 % JSON**, **95.5 % preset**, **73.7 % geometry**, **0.0 % FP (0/9)** en 60 holdout V2 (`eval_loss=0.0514`).
- [x] 7. Entrenar con control térmico activo (`ThermalSafetyCallback`, `<= 77 °C`), fusionar FP16, exportar a GGUF `Q4_K_M` y evaluar **`1.5B V2`** (`models/qwen2.5-1.5b-photo-v2.gguf`, 941 MB, `eval_loss=0.03065`, pico `4.50 GiB` VRAM): **100.0 % JSON**, **98.3 % esquema V2**, **96.7 % action**, **96.2 % recall ajustes**, **89.5 % geometry**, **90.9 % preset** en 60 holdout V2.
