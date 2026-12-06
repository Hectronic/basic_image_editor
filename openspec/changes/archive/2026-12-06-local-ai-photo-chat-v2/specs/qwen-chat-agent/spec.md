# Delta Spec: Conversational Qwen LLM Chat Agent (`qwen-chat-agent`) — V2

## ADDED Requirements

### Requirement: V2 Structured Multi-Command JSON Contract (Presets, Adjustments & Full Geometry)
The embedded local LLM chat agent (`src/processing/llm_chat_agent.py`) SHALL return a deterministic JSON object including `reply`, `action` (`update`, `auto_develop`, `clean_ai`, `reset`, `undo`, `redo`), `preset`, `preset_intensity`, all 13 v3.0 `adjustments` (`ev`, `shadows`, `highlights`, `wb_temp`, `denoise`, `sharpen`, `clarity`, `dehaze`, `vibrance`, `straighten_angle`, `brightness`, `contrast`, `saturation`), a dedicated `geometry` object (`auto_straighten`, `crop_aspect`, `crop_box`, `rotate_90`, `flip`), and `save_preset_as`, allowing single-turn combinations of geometry, develop adjustments, preset application, and custom preset creation while remaining 100% backwards-compatible with V1 action aliases (`smart_crop_1x1`, `auto_straighten`).

#### Scenario: Combined Geometry, Preset & Adjustment Command in One JSON Turn
- **WHEN** the user sends `"Endereza el horizonte, recorta a 4:5, aplica Editorial Viva HD al 85% y abre las sombras"` in the local chat
- **THEN** the agent returns valid V2 JSON with `geometry.auto_straighten = true`, `geometry.crop_aspect = "4:5"`, `preset = "editorial_viva_hd"`, `preset_intensity = 0.85`, and `adjustments.shadows > 0`, and `MainWindow.on_chat_command_executed` executes all operations in order, preserves 24MP `_geo_ops` replay, and synchronizes all UI docks

#### Scenario: Aspect-Ratio and Normalized-Box Crops via Local Chat
- **WHEN** the user requests `"Recorta en panorámica 16:9"` or `"Recorta un 15% los bordes"`
- **THEN** `ImageModel` executes `smart_crop_aspect("16:9")` or `crop_normalized([0.15, 0.15, 0.85, 0.85])`, records the normalized `box_norm` in `_geo_ops` for native full-resolution export, and pushes a history entry

#### Scenario: Quarter-Turn Rotation, Flip and Redo via Local Chat
- **WHEN** the user requests `"Gira 90 grados a la derecha"`, `"Voltea horizontalmente"`, or `"Rehacer"`
- **THEN** `MainWindow.on_chat_command_executed` executes `rotate(-90)`, `flip(True)`, or `redo_action()` respectively and refreshes canvas and history

### Requirement: First-Class Local Chat UX in Basic Image Editor (Zero External Tools)
`Basic Image Editor` SHALL expose the embedded local AI chat directly via a main toolbar button (`💬 Chat IA`, shortcut `Ctrl+Shift+I`), display live local GGUF engine status without Ollama or any external daemon, auto-select the highest-version local fine-tuned model (`qwen2.5-1.5b-photo-v2.gguf` > `qwen2.5-0.5b-photo-v1.gguf` > base GGUF), provide one-click quick-prompt chips, render applied-change badges and optional JSON inspection per assistant response, and allow clearing conversation history cleanly.

#### Scenario: Open and Focus Local Chat from Main Toolbar
- **WHEN** the user clicks `💬 Chat IA` (or presses `Ctrl+Shift+I`)
- **THEN** `RevealAssistantDock` is shown, raised above tabified left docks, and focus moves directly to `chat_input`

#### Scenario: Render Applied Badges and Model Status Without External Services
- **WHEN** the local in-process GGUF model returns a JSON command applying a preset, geometry, or adjustments
- **THEN** the chat log renders compact badges summarizing the applied preset/geometry/adjustments alongside the active local GGUF model filename and allows inspecting the executed JSON payload

### Requirement: Improved V2 Training Dataset & Strict Validation Pipeline
The portable `training/` pipeline SHALL generate, validate, and split an improved V2 synthetic dataset (`>= 1,000` train+valid unique records and `>= 50` disjoint holdout cases) aligned 100% with `build_system_prompt()`, covering all presets, all 13 studio parameters, the full V2 `geometry` object, combined multi-command recipes, multi-turn refinements, and hard-negative zero-edit cases (questions about each preset, refusals, prompt injection), enforcing strict V2 schema validation and zero overlap with `test_holdout.jsonl`.

#### Scenario: Validate V2 Dataset Integrity and Zero Holdout Leakage
- **WHEN** `training/scripts/generate_dataset.py` and `training/scripts/prepare_dataset.py` are executed
- **THEN** all records in `train.jsonl`, `valid.jsonl`, and `test_holdout.jsonl` pass strict V2 JSON schema + bounds validation (including `geometry` fields and `crop_box` constraints) with zero rejected examples and zero prompt leakage between train/valid and holdout
