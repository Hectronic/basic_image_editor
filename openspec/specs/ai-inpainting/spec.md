# Spec: 100% Local AI Context-Aware Inpainting & Object Removal (`ai-inpainting`)

## Purpose

Defines the 100% local AI object removal and context-aware fill engine (`src/processing/ai_inpainter.py`, powered by `models/lama_fp32.onnx` via `onnxruntime` with automatic on-demand download and offline OpenCV fallback) and its interactive canvas mask selection UI (`AI_ERASE` mode in `CanvasWidget`, contextual toolbar in `ImageEditorApp`, background `AIInpaintWorker`, and resolution-independent 24 MP / `.bie_versions.json` replay).

## Requirements

### Requirement: 100% Local LaMa ONNX Context-Aware Inpainting with ROI Preservation & Offline Fallback
The system SHALL run context-aware object removal locally via `onnxruntime` using `models/lama_fp32.onnx` (auto-downloaded atomically via `.part` on first use and excluded from Git), grouping masked regions into generous square context ROIs, executing LaMa at `512×512` per ROI with automatic `[0, 255]`/`[0, 1]` normalization, seamlessly feather-blending only inside the dilated mask so 100% of unmasked native pixels remain untouched, and falling back transparently to local OpenCV Telea+Navier-Stokes inpainting when offline before weights are present.

#### Scenario: Erase Distracting Object Using Local LaMa ONNX Without Altering Unmasked Pixels
- **WHEN** `inpaint_rgb_float` runs on an RGB `float32` image with a masked region covering an object
- **THEN** the engine reconstructs the masked area coherently from surrounding context (`mae_after << mae_before`) while keeping distant unmasked pixels bit-identical (`max_diff == 0.0`)

### Requirement: Interactive Brush/Rectangle Mask Selection, Async Progress & 24 MP Replay
The system SHALL expose a checkable **`🪄 Borrar IA`** (`Ctrl+E`) toolbar tool opening a compact contextual bar (`🖌️ Pincel`, `▭ Rectángulo`, adjustable brush radius with `[`/`]` shortcuts, `✨ Rellenar con IA` / `Enter`, `🧹 Limpiar`, `Esc`), displaying a uniform translucent coral-red mask overlay and live circular brush cursor on `CanvasWidget`, executing inpainting asynchronously on `AIInpaintWorker` with animated progress & live elapsed timer (`ExportProgressDialog`), recording resolution-independent normalized strokes in `ImageModel._geo_ops` for Undo/Redo, native 24 MP export, and `.bie_versions.json` saved versions.

#### Scenario: Paint Mask, Fill Locally with AI, Undo, and Persist in Saved Version
- **WHEN** the user activates `🪄 Borrar IA`, paints brush or rectangle strokes over unwanted elements, triggers `✨ Rellenar con IA` (or presses `Enter`), and later saves a non-destructive version or exports at native resolution
- **THEN** the painted zones are reconstructed locally on a background thread without freezing the GUI, the normalized `ai_inpaint` strokes are recorded in `_geo_ops` (replayed on 24 MP export and persisted in `.bie_versions.json`), and `Ctrl+Z` restores the image cleanly
