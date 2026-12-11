# Spec: Photographic Preset Engine (`preset-engine`)

## Purpose

Defines the unified v3.1 studio photographic grading engine shared identically by the Desktop GUI (`PresetGalleryDock`, `Filtros` menu, `BatchRevealDialog`, `ImageModel`) and the headless CLI (`src/cli.py`, `batch_developer.py`), driven by the bundled `presets_catalog.json` in pure `float32` precision with ISO-adaptive dual-scale HD sharpening, categorized live miniature previews, live search, continuous 0–100% intensity blending, and custom preset persistence.

## Requirements

### Requirement: Unified v3.1 Categorized Studio Preset & Subvariant Catalog (144 Curated Presets, GUI & CLI Parity)
The system SHALL expose 36 curated master studio families plus 3 category-tailored subvariants per family (144 curated studio presets plus `none` = 145 total), grouped identically into 7 studio categories (`Destacados`, `Documental & Reportaje`, `Analógico & Película`, `Cine & Nocturno`, `Retrato & Moda`, `Blanco y Negro`, `Artístico & Creativo`, plus `Personalizado` when custom presets exist) across `PresetGalleryDock`, `PresetBrowserDialog` (`Ctrl+P`), the top-level `Filtros` menu, `BatchRevealDialog`, `ImageModel`, `llm_chat_agent`, and the CLI (`./reveal.sh presets [--variants]`), executing the exact pure `float32` pipeline (`wb_shift`, gamut protection, clarity/dehaze, B&W film weights, tone curve with black toe-guard, split-toning & vibrance, selective platinum isolation, specular glow/halation, vignette, optional organic grain, and ISO-aware dual-scale HD sharpening) and resolving shorthand/studio aliases via `resolve_preset_id`.

#### Scenario: Curated Photo-Tailored Selection, Recents, Inline Subvariants & Full Visual Browser
- **WHEN** the user opens a photo in the editor
- **THEN** `PresetGalleryDock` presents by default a tight, photo-tailored selection (`✨ Selección ajustada`) plus a persistent `🕒 Últimos usados` strip (`PresetPrefsStore`), an inline subvariant pill switcher for the active preset's family (`Estándar` + 3 subvariants), a favorite star toggle, semantic search across all 144+ presets, and a 1-click `🗂️ Explorar todos (144)` button (`Ctrl+P`) launching `PresetBrowserDialog` with category rail, mood/style tag chips, lazy-rendered visual grid, live preview, and cancel rollback

#### Scenario: Apply Preset or Subvariant and Adjust Intensity with Slider Sync
- **WHEN** the user selects any master preset or subvariant (e.g., `kodak_portra_400__mate`, `cinestill_800t__halacion`, or `tri_x_400_callejero__contraste`) and moves the intensity slider to `75%`
- **THEN** the system blends the developed base image with the studio-graded float32 image at `0.75` weight, immediately positions all right-panel develop and classic sliders (`ev`, `shadows`, `highlights`, `wb_temp`, `denoise`, `sharpen`, `clarity`, `dehaze`, `vibrance`, `contrast`, `saturation`) to the preset's scaled values via `get_preset_slider_values()` without double-applying them (using `_preset_slider_baseline`), records the preset in recents, allows bidirectional fine-tuning, and records the state in Undo/Redo history

### Requirement: Dynamic Custom Preset Creation and Persistence
The system SHALL allow registering, modifying, and persisting custom presets (`register_custom_preset`) composed of a base preset and parametric/classic adjustments (including `clarity`, `dehaze`, `vibrance`) in `~/.image_editor_custom_presets.json`, updating the Preset Gallery and `Filtros` menu immediately.

#### Scenario: Register Custom Preset from Recipe
- **WHEN** a custom preset named `Mi Dorado Cálido` is registered with a recipe (`base_preset`, `ev`, `shadows`, `wb_temp`, `clarity`, `vibrance`, `saturation`)
- **THEN** the preset is added to `PRESET_DEFINITIONS` and `_PRESET_FUNCTIONS` under category `Personalizado`, persisted to disk, and selectable in the UI gallery and `Filtros` menu
