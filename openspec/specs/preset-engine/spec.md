# Spec: Photographic Preset Engine (`preset-engine`)

## Purpose

Defines the unified v3.0 studio photographic grading engine shared identically by the Desktop GUI (`PresetGalleryDock`, `ImageModel`) and the headless CLI (`src/cli.py`, `batch_developer.py`), driven by the bundled `presets_catalog.json` (synced with `presets_revelado.json`) in pure `float32` precision with ISO-adaptive dual-scale HD sharpening, live miniature previews, continuous 0–100% intensity blending, and custom preset persistence.

## Requirements

### Requirement: Unified v3.0 Studio Preset Catalog (10 Curated Presets, GUI & CLI Parity)
The system SHALL expose all 10 curated v3.0 studio presets (`electric_chroma_hd`, `moderna_definida_hd`, `editorial_viva_hd`, `kodachrome_64`, `blancoynegro_platino_hd`, `cinestill_800t`, `selectivo_platino_hd`, `clasica_documental_reportaje`, `natgeo_wildlife_hd`, `bbc_earth_golden_canopy`) plus `none` in `PresetGalleryDock`, `ImageModel`, `llm_chat_agent`, and the CLI, executing the exact v3.0 `float32` pipeline (`wb_shift`, gamut protection, clarity/dehaze, B&W film weights, tone curve with black toe-guard, split-toning & vibrance, selective platinum isolation, specular glow/halation, vignette, optional grain, and ISO-aware dual-scale HD sharpening) and resolving studio JSON aliases (`editorial_viva_intima_hd`, `kodachrome_64_cine`, `cinestill_800t_halacion`, `natgeo_hd`, `bbc_golden_canopy`, `clasica_documental`) via `resolve_preset_id`.

#### Scenario: Apply Preset and Adjust Intensity in GUI
- **WHEN** the user selects any of the 10 curated studio presets (e.g. `electric_chroma_hd`, `clasica_documental_reportaje`, `natgeo_wildlife_hd`, or `bbc_earth_golden_canopy`) in `PresetGalleryDock` and moves the intensity slider to `75%`
- **THEN** the system blends the developed base image with the cached studio-graded float32 image at `0.75` weight, immediately positions all right-panel develop and classic sliders (`ev`, `shadows`, `highlights`, `wb_temp`, `denoise`, `sharpen`, `clarity`, `dehaze`, `vibrance`, `contrast`, `saturation`) to the preset's scaled values via `get_preset_slider_values()` without double-applying them (using `_preset_slider_baseline`), allows bidirectional fine-tuning from those positions, and records the state in Undo/Redo history

### Requirement: Dynamic Custom Preset Creation and Persistence
The system SHALL allow registering, modifying, and persisting custom presets (`register_custom_preset`) composed of a base preset and parametric/classic adjustments (including `clarity`, `dehaze`, `vibrance`) in `~/.image_editor_custom_presets.json`, updating the Preset Gallery immediately.

#### Scenario: Register Custom Preset from Recipe
- **WHEN** a custom preset named `Mi Dorado Cálido` is registered with a recipe (`base_preset`, `ev`, `shadows`, `wb_temp`, `clarity`, `vibrance`, `saturation`)
- **THEN** the preset is added to `PRESET_DEFINITIONS` and `_PRESET_FUNCTIONS`, persisted to disk, and selectable in the UI gallery
