# Spec: Conversational Qwen LLM Chat Agent (`qwen-chat-agent`)

## Purpose

Defines the 100% embedded in-process **Lumen** fine-tuned conversational AI assistant (**`Lumen Robusta (Máxima precisión)`** -> `models/lumen-robusta.gguf` and **`Lumen Ligera (Rápida y compacta)`** -> `models/lumen-ligera.gguf`, executed via `llama-cpp-python`), automatic on-demand GGUF downloader from GitHub Releases (`models-v2`), hybrid deterministic NLU parser + safety guardrails embedded in `RevealAssistantDock`, full V2 multi-command JSON execution (presets, adjustments, geometry), and the portable QLoRA/MLX fine-tuning pipeline in `training/` with zero external services or daemons (no Ollama).

## Requirements

### Requirement: Floating Interactive Character Companion ("Lumen") & Local Qwen AI Chat Overlay
The system SHALL present the local AI assistant as a **floating, animated, draggable studio character** (`FloatingAssistantMascot`) anchored by default in the bottom-right corner of the main window (`ImageEditorApp`, keeping the left dock exclusively for presets). Clicking the character (or pressing `Ctrl+Shift+I` / `🤖 IA ▸ 💬 Chat IA`) SHALL toggle the floating dark-studio chat overlay (`RevealAssistantDock`) cleanly beside/above the character; dragging the character (or chat header) SHALL reposition it anywhere inside the window while remembering its relative placement on resize; double-clicking or right-clicking SHALL offer quick actions and snap back to the bottom-right corner. Inside the chat, the user SHALL interact with the active session (developing, applying/altering/suggesting from 144+ presets, straightening, cropping, rotating, and undoing) using **exclusively** the three curated fine-tuned Lumen models — **`Lumen Visión (Multimodal 3B)`** (`models/lumen-vision.gguf` + `models/lumen-vision-mmproj.gguf` via `Qwen25VLChatHandler`, receiving a `<=512px` preview image alongside text and `visual_profile` telemetry), **`Lumen Robusta (Máxima precisión)`** (`models/lumen-robusta.gguf`), and **`Lumen Ligera (Rápida y compacta)`** (`models/lumen-ligera.gguf`, excluded from Git; recognizing legacy `qwen2.5-*-photo-v2.gguf` files) — executed directly in-process via `llama_cpp.Llama` inside a background `QThread` (`LLMChatWorker`) with no Ollama required. Furthermore, every saved version, export, and custom preset SHALL be logged locally with visual telemetry and a 384 px thumbnail (`PreferenceDatasetStore`) for continuous VLM/LLM fine-tuning (`training/scripts/export_vlm_dataset.py` & `train_vlm_qlora.py`).

#### Scenario: Open and Focus Floating Chat from Character or Main Toolbar
- **WHEN** the user clicks the floating Lumen character in the bottom-right corner (or clicks `💬 Chat IA` / presses `Ctrl+Shift+I`)
- **THEN** `RevealAssistantDock` opens as a floating overlay anchored beside the character with keyboard focus placed in `chat_input`, and dragging the character moves it anywhere inside the window while double-clicking snaps it back to the bottom-right corner

#### Scenario: Expose Only Curated Fine-Tuned Lumen Models (Robusta & Ligera)
- **WHEN** `RevealAssistantDock` initializes (even if legacy or unfinetuned `.gguf` files exist in `models/`)
- **THEN** the model selector lists exclusively `Lumen Robusta (Máxima precisión)` and `Lumen Ligera (Rápida y compacta)`, prioritizing `Lumen Robusta` if present locally and otherwise selecting `Lumen Ligera`, routing inference directly in-process via `llama-cpp-python`

#### Scenario: Auto-Download Missing Lumen GGUF Model on First Use
- **WHEN** the user clones the repository without `models/*.gguf` and sends a message using `Lumen Robusta` or `Lumen Ligera`
- **THEN** `ensure_model_downloaded` downloads the selected fine-tuned Lumen model from GitHub Releases (`models-v2`) atomically via a `.part` temporary file into `models/lumen-robusta.gguf` or `models/lumen-ligera.gguf`, reports live download progress to the UI, and loads it in-process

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

### Requirement: AI Preset Intelligence — Apply Best, User-Guided Selection, Alteration & 1-Click Suggestions
The system SHALL equip `llm_chat_agent` and `RevealAssistantDock` with RAG-backed candidate retrieval (`src/processing/preset_recommender.py`) across all 144+ presets and subvariants so that Lumen and the local NLU can (1) select and apply the single best preset for the current photo's histogram/scene/ISO, (2) select and apply a user-guided preset/subvariant from natural-language mood/style descriptions (e.g. `"algo analógico cálido y mate para retrato"`), (3) alter existing presets via subvariant switching or parametric slider deltas (with optional `save_preset_as`), and (4) suggest existing presets in `suggested_presets` (without modifying the photo when the user asks only for recommendations) rendered as 1-click clickable chips and inline links in `RevealAssistantDock`.

#### Scenario: Apply Best Preset or Guided Mood Preset with Runner-Up Chips
- **WHEN** the user asks `"Aplica el mejor preset para esta foto"` or `"Pon algo analógico cálido y mate para retrato"`
- **THEN** the agent selects and applies the highest-ranked matching preset/subvariant (e.g. `kodak_portra_400__mate`), synchronizes right-panel sliders and recents, and displays up to 3 alternative presets as 1-click clickable suggestion chips in `RevealAssistantDock`

#### Scenario: Suggest Existing Presets Without Destructive Edits
- **WHEN** the user asks `"Sugiéreme presets en blanco y negro para esta foto"`
- **THEN** the agent performs zero destructive edits (`preset = None`, `adjustments = {}`), returns up to 4 ranked existing B&W presets/subvariants in `suggested_presets`, and renders clickable 1-click buttons in `RevealAssistantDock` allowing the user to test any suggestion immediately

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
