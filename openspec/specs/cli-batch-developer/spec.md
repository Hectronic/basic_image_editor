# Spec: Headless CLI Batch & Session Developer (`cli-batch-developer`)

## Purpose

Defines the zero-GUI command-line batch RAW/photo developer (`src/cli.py`, `src/processing/batch_developer.py`, `main.py` headless dispatch, and `./reveal.sh`), enabling studio-grade 24 MP `float32` session workflows directly from the terminal.

## Requirements

### Requirement: Headless CLI Dispatch Without GUI Dependency
The system SHALL dispatch CLI subcommands (`presets`, `reveal`, `plan`, `redevelop-crops`, `--help`) directly from `main.py` and `./reveal.sh` without importing `PyQt6`, while preserving normal desktop GUI launch when invoked without CLI subcommands.

#### Scenario: List available presets headlessly
- **WHEN** the user runs `./reveal.sh presets` (or `python3 main.py presets`)
- **THEN** the system prints all curated and custom photographic presets with IDs, categories, and descriptions and exits with code `0` without initializing Qt

### Requirement: Batch & Session RAW Development (`reveal`)
The system SHALL develop individual files, session directories, glob patterns, shorthand numeric photo selections (`--ids 5745 5746 5769`), or declarative JSON recipes (`--recipe session_recipe.json`) at full native sensor resolution (`half_size=False`, 16-bit `float32`, ISO-adaptive FBDD/denoise/dual-scale sharpening), caching the denoised master once per photo across all presets, custom crops (`--crop`, `--angle`, `--auto-straighten`), and 1:1 Instagram exports (`--insta-1x1`), and writing JPEGs at `quality=96` (`subsampling=0` 4:4:4).

#### Scenario: Develop curated selection with full session layout
- **WHEN** the user runs `./reveal.sh reveal /path/to/session --ids 5745 5769 --session-layout --auto-straighten --workers 3`
- **THEN** the system creates `00_tal_cual_todas/`, `00_formato_1x1_instagram/`, `00_hojas_de_contacto/`, `00_RAW_originales_seleccionadas/`, and per-photo edition subfolders at full 24 MP resolution

### Requirement: Automated Session Planning (`plan`)
The system SHALL inspect candidate photos using fast half-size RAW previews, read EXIF ISO, classify scene type, compute ISO-adaptive auto-develop parameters and horizon straightening angles, and write an editable JSON recipe (`session_recipe.json`) consumable by `reveal --recipe`.

#### Scenario: Plan a new RAW session into an editable recipe
- **WHEN** the user runs `./reveal.sh plan /path/to/session --ids 5745 5769 -o plan.json`
- **THEN** the system writes `plan.json` containing `source_dir`, `defaults`, and per-photo `iso`, `scene_type`, `angle`, `ev`, `shadows`, `highlights`, `wb_temp`, `denoise`, `sharpen`, `presets`, and `insta_preset`

### Requirement: Sub-Pixel SIFT Re-Development of Existing Curated Crops (`redevelop-crops`)
The system SHALL recover exact sub-pixel rotation and crop geometry from existing developed JPEGs against original RAW files via SIFT + RANSAC `estimateAffinePartial2D` + Normalized Cross-Correlation (`min_ncc`), infer the photographic preset from filename (or `--preset` fallback), support `--dry-run` validation, and re-render all matched crops in place from 16-bit RAW at native 24 MP `float32`.

#### Scenario: Dry-run and re-develop existing custom crops from original RAW
- **WHEN** the user runs `./reveal.sh redevelop-crops /path/to/DSC05500_especial --raw-dir /path/to/session --dry-run`
- **THEN** the system reports recovered dimensions, angle, inliers, NCC, and detected preset for every JPEG without modifying disk files; removing `--dry-run` overwrites each JPEG from the 16-bit RAW master
