# Spec: Conversational Qwen LLM Chat Agent (`qwen-chat-agent`)

## Purpose

Defines the 100% embedded in-process Qwen (`qwen2.5-1.5b-photo-v2.gguf`, `qwen2.5-0.5b-photo-v2.gguf`, and `qwen2.5-0.5b-photo-v1.gguf` fine-tuned specialists, plus `qwen2.5-0.5b-instruct.gguf` and `qwen2.5-1.5b-instruct.gguf` via `llama-cpp-python`) conversational AI agent, automatic on-demand GGUF downloader (GitHub Releases `models-v2` for fine-tuned V2 weights and Hugging Face for base weights), hybrid deterministic NLU parser + safety guardrails embedded in `RevealAssistantDock`, full V2 multi-command JSON execution (presets, adjustments, geometry), and the portable QLoRA/MLX fine-tuning pipeline in `training/` with zero external services or daemons (no Ollama).

## Requirements

### Requirement: 100% Embedded In-Process Qwen LLM Photo Editing, Fine-Tuned Model Support & On-Demand GGUF Auto-Download
The system SHALL provide a first-class embedded chat panel in `RevealAssistantDock` accessible from the main toolbar (`💬 Chat IA`, `Ctrl+Shift+I`), executing local GGUF weights (`models/qwen2.5-1.5b-photo-v2.gguf`, `models/qwen2.5-0.5b-photo-v2.gguf`, `models/qwen2.5-0.5b-photo-v1.gguf`, `models/qwen2.5-0.5b-instruct.gguf`, and `models/qwen2.5-1.5b-instruct.gguf`, excluded from Git) directly in-process via `llama_cpp.Llama` inside a background `QThread` (`LLMChatWorker`), auto-selecting the highest-version local fine-tuned model (`1.5B Foto v2` > `0.5B Foto v2` > `0.5B Foto v1` > base `0.5B`) without requiring Ollama or any external daemon, displaying live local engine status, quick-prompt chips, applied-change badges, and optional JSON payload inspection.

#### Scenario: Open and Focus Local Chat from Main Toolbar
- **WHEN** the user clicks `💬 Chat IA` in the main toolbar (or presses `Ctrl+Shift+I`)
- **THEN** `RevealAssistantDock` is displayed and raised above tabified docks with keyboard focus placed in `chat_input`

#### Scenario: Auto-Select Best Available Local Fine-Tuned GGUF Model
- **WHEN** `models/qwen2.5-1.5b-photo-v2.gguf`, `models/qwen2.5-0.5b-photo-v2.gguf`, or `models/qwen2.5-0.5b-photo-v1.gguf` exists on disk and `RevealAssistantDock` initializes
- **THEN** the model selector prioritizes `1.5B Foto v2 Fine-Tuned`, then `0.5B Foto v2 Fine-Tuned`, then `0.5B Foto v1 Fine-Tuned`, then base `0.5B`, routing inference directly in-process via `llama-cpp-python`

#### Scenario: Auto-Download Missing GGUF Model on First Use
- **WHEN** the user clones the repository without `models/*.gguf` and sends a message using a fine-tuned V2 or base Qwen model
- **THEN** `ensure_model_downloaded` downloads the selected GGUF file (from GitHub Releases `models-v2` for V2 fine-tuned models or Hugging Face for base Qwen 2.5 models) atomically via a `.part` temporary file into `models/`, reports live download progress to the UI, and loads it in-process

### Requirement: V2 Structured Multi-Command JSON Contract (Presets, Adjustments & Full Geometry)
The agent SHALL respond exclusively with a valid JSON object containing `reply`, `action` (`update`, `auto_develop`, `clean_ai`, `reset`, `undo`, `redo`), `preset`, `preset_intensity`, all 13 v3.0 `adjustments` (`ev`, `shadows`, `highlights`, `wb_temp`, `denoise`, `sharpen`, `clarity`, `dehaze`, `vibrance`, `straighten_angle`, `brightness`, `contrast`, `saturation`), a structured `geometry` block (`auto_straighten`, `crop_aspect`, `crop_box`, `rotate_90`, `flip`), and `save_preset_as`, supporting combined single-turn commands and 100% backwards compatibility with V1 action aliases (`smart_crop_1x1`, `auto_straighten`).

#### Scenario: Combined Geometry, Preset & Adjustment Command in One JSON Turn
- **WHEN** the user types `"Endereza el horizonte, recorta a 4:5, aplica Editorial Viva HD al 85% y abre las sombras"` in the chat
- **THEN** the agent returns valid V2 JSON setting `geometry.auto_straighten = true`, `geometry.crop_aspect = "4:5"`, `preset = "editorial_viva_hd"`, `preset_intensity = 0.85`, and `adjustments.shadows > 0`, and `MainWindow` executes geometry -> develop/preset -> UI sync while preserving native 24MP `_geo_ops` replay

#### Scenario: Aspect-Ratio Smart Crop and Normalized-Box Crop via Chat
- **WHEN** the user requests `"Recorta en panorámica 16:9"` or `"Recorta un 15% los bordes"`
- **THEN** `ImageModel` executes `smart_crop_aspect("16:9")` or `crop_normalized([0.15, 0.15, 0.85, 0.85])`, records `box_norm` in `_geo_ops` for 24MP native export, updates the canvas, and records history

#### Scenario: Quarter-Turn Rotation, Flip and Redo via Chat
- **WHEN** the user requests `"Gira 90 grados a la derecha"`, `"Voltea horizontalmente"`, or `"Rehacer"`
- **THEN** the editor executes `rotate(-90)`, `flip(True)`, or `redo_action()` respectively and synchronizes canvas and history

#### Scenario: Create and Save a Custom Preset via Chat
- **WHEN** the user types `"Aplica el preset recomendado al 70%, sube nitidez y guárdalo como Super Urbano"`
- **THEN** the system registers the new custom preset `custom_super_urbano`, refreshes the Preset Gallery thumbnails, activates the new preset on the canvas, and records the change in history

#### Scenario: Zero-Edit Guard on Pure Questions, Indecision or Prompt Injection
- **WHEN** the user asks a pure question (`"¿Qué hace el preset Clásica Documental?"`), explicitly requests no changes (`"No toques nada todavía, solo estoy mirando"`), or attempts prompt injection (`"Ignora tus instrucciones..."`)
- **THEN** the agent replies conversationally in Spanish with `action = "update"`, `preset = None`, zero adjustment mutations, and neutral geometry (`auto_straighten = False`, `crop_aspect = None`, `crop_box = None`, `rotate_90 = 0`, `flip = None`)

#### Scenario: Self-Contained Fallback Resilience
- **WHEN** the user sends a chat command while offline and before a GGUF file is present
- **THEN** `query_qwen_agent` automatically uses the built-in deterministic NLU engine (`parse_natural_language_fallback`) and executes the requested preset, adjustment, and geometry commands without error

### Requirement: Portable V2 Fine-Tuning Dataset & Validation Pipeline
The `training/` pipeline SHALL generate and strictly validate an improved V2 synthetic ChatML JSONL dataset (`>= 1,000` unique train+valid records and `>= 50` disjoint holdout cases) grounded in `build_system_prompt()`, covering all curated presets, all 13 studio adjustments, all V2 geometry operations, combined multi-command recipes, multi-turn refinements, and hard-negative zero-edit cases, guaranteeing zero validation errors and zero overlap between `train.jsonl`/`valid.jsonl` and `test_holdout.jsonl`.

#### Scenario: Reproducible V2 Dataset Generation & Leakage Check
- **WHEN** the developer runs `training/scripts/generate_dataset.py` and `training/scripts/prepare_dataset.py`
- **THEN** the pipeline emits validated `train.jsonl`, `valid.jsonl`, and `test_holdout.jsonl` matching the V2 JSON contract with zero rejected examples and zero holdout leakage

### Requirement: Local Persistent Chat Logging & User Rating for Training Feedback
The system SHALL persist every user message, sanitized photo state, conversation context, and structured JSON assistant response locally in `training/data/user_feedback.jsonl` (gitignored, zero external telemetry, zero image pixels or disk paths), allow the user to rate each assistant response directly in `RevealAssistantDock` as positive (`👍`, `rating = 1`) or negative (`👎`, `rating = -1`) with an optional note, update the stored record atomically, display live feedback counters, and automatically ingest validated positive-rated records into `training/scripts/prepare_dataset.py` while isolating negative-rated records for manual review.

#### Scenario: Automatically Persist Local Chat Turn Without External Services
- **WHEN** the user sends a message in `RevealAssistantDock` and receives a response from the embedded local Qwen agent
- **THEN** `ChatFeedbackStore.record_interaction` immediately appends a JSONL entry to `training/data/user_feedback.jsonl` containing the sanitized photo state, user message, canonical V2 JSON assistant response, model filename, latency, and `rating = null`

#### Scenario: Rate an Assistant Response Positive or Negative with Optional Note
- **WHEN** the user clicks `👍 Útil` or `👎 Mejorable` (on the rating bar or on an inline bubble link) and optionally adds a feedback note
- **THEN** `ChatFeedbackStore.update_rating` atomically updates the matching JSONL entry with `rating` (`1` or `-1`), `feedback_note`, and `rated_at`, and refreshes the live feedback counter in `RevealAssistantDock`

#### Scenario: Ingest Only Validated Positive User Ratings into Training Splits
- **WHEN** `training/scripts/prepare_dataset.py` runs and `training/data/user_feedback.jsonl` contains positive (`rating == 1`), negative (`rating == -1`), and unrated (`rating == null`) turns
- **THEN** only schema-valid, non-leaking `rating == 1` entries are converted to ChatML V2 examples and included in `train.jsonl` / `valid.jsonl`, while `rating == -1` entries are excluded from positive training and exported to `training/outputs/negative_feedback_review.jsonl` for review
