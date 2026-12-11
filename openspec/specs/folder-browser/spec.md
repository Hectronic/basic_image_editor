# Spec: High-Capacity Lightweight Folder & RAW Filmstrip Browser (`folder-browser`)

## Purpose

Defines the lightweight, virtualized folder browser and horizontal filmstrip (`src/processing/folder_catalog.py`, `src/ui/filmstrip_dock.py`, integrated in `ImageEditorApp`, `StartPageWidget`, and `main.py`) designed to smoothly browse, filter, navigate, and non-destructively reveal folders containing hundreds or thousands of camera RAW and standard images with minimal memory footprint.

## Requirements

### Requirement: Fast Folder Scanning, Embedded RAW Thumbnails & Bounded LRU Cache
The system SHALL scan photo folders via `os.scandir` storing only compact metadata records (`PhotoEntry`), extract RAW thumbnails from embedded camera JPEG/bitmap previews via `rawpy.extract_thumb()` (falling back to linear half-size postprocess only when no embedded preview exists), and store decoded thumbnails in a strictly bounded thread-safe LRU cache (`BoundedThumbnailCache`) decoded lazily on a capped background `QThreadPool` prioritized to the visible viewport.

#### Scenario: Browse a Large RAW Folder Without Decoding Full Sensor Data
- **WHEN** the user opens a folder containing hundreds or thousands of `.ARW`/`.CR3`/`.NEF`/`.DNG`/`.JPG` files
- **THEN** `scan_photo_folder` lists all supported photos in natural sort order without opening image pixels, `FolderCatalogModel` virtualizes the list via `QAbstractListModel` + `QListView(UniformItemSizes=True, Batched)`, only visible/nearby thumbnails are decoded asynchronously using embedded RAW previews, and cached thumbnail count never exceeds `max_cached_thumbs`

### Requirement: Single-Tab Lightweight Navigation with Non-Destructive Edit Recipe Memory
The system SHALL allow opening a full folder via toolbar (`📁 Carpeta`, `Ctrl+Shift+O`), Start Page button, drag-and-drop, or CLI launch argument (`./run.sh <folder>`), navigating across photos via filmstrip clicks or `Alt+Left` / `Alt+Right` inside a single reusable session `EditorTab` (preventing tab/RAM explosion), automatically saving and restoring lightweight (~1 KB) per-photo edit recipes (`export_edit_recipe` / `apply_edit_recipe`) with real-time `●` edited badges, supporting instant filters (`Todas`, `Solo RAW`, `Editadas`), sorting (`Nombre`, `Recientes`, `Tamaño`), subfolder toggle, live filename search, Copy/Paste develop settings between photos, and opening any photo in a dedicated independent tab on double-click.

#### Scenario: Edit Photo, Navigate Across Folder, and Return Without Losing Edits
- **WHEN** the user opens a folder, reveals photo #1 (e.g., applying a preset, EV adjustment, and crop), navigates to photo #2 via `▶` or `Alt+Right`, and later returns to photo #1
- **THEN** only one reusable folder session tab is used (keeping RAM flat), photo #1 is marked as edited (`●`) in the filmstrip, photo #2 opens clean, and returning to photo #1 automatically restores its exact preset, sliders, and geometric edits

#### Scenario: Copy and Paste Develop Settings Between Folder Photos
- **WHEN** the user copies develop settings from photo #1 (`📋 Copiar ajustes`) and pastes them onto photo #2 (`📥 Pegar`)
- **THEN** photo #2 receives photo #1's reveal sliders and active preset without copying photo #1's crop or rotation geometry

### Requirement: Non-Destructive Saved Photo Versions Without Exporting (`.bie_versions.json`)
The system SHALL allow saving, listing, switching, and deleting named non-destructive versions (`PhotoVersionStore`, `🔖 +Versión` / `Ctrl+Shift+S`, and `🔖 Versiones Guardadas`) capturing presets, reveal sliders, crops, and rotations in a lightweight `.bie_versions.json` sidecar file inside the photo's directory without exporting JPGs, restoring the untouched base proxy (`reset_base=True`) on each switch and displaying a `★N` badge in the filmstrip.

#### Scenario: Save Two Non-Destructive Versions (Preset + Crop) and Switch Between Them
- **WHEN** the user edits photo #1 with `kodachrome_64` and a 1:1 crop, saves version `"V1 · Kodachrome 1:1"`, then switches to `blancoynegro_platino_hd`, saves `"V2 · B&N"`, and clicks `"V1 · Kodachrome 1:1"`
- **THEN** `.bie_versions.json` stores both lightweight recipes without creating JPG files, the filmstrip displays `★2`, and clicking `"V1 · Kodachrome 1:1"` restores the exact preset and 1:1 crop cleanly

### Requirement: Automatic Non-Destructive Version Snapshot on Every Export
The system SHALL automatically save a non-destructive version entry into `.bie_versions.json` (recording preset, reveal sliders, full chronological `_geo_ops` including baked straighten/crop/inpaint, `exported_to` filename, and `export_format`) upon every successful GUI export (`export_image_to_path(..., auto_save_version=True)` and `ExportOptionsDialog` with the auto-save toggle enabled by default), immediately refreshing the right-panel `Versiones Guardadas` list (with a `💾` export indicator) and filmstrip `★N` badge.

#### Scenario: Exporting Automatically Saves a Reloadable Non-Destructive Version
- **WHEN** the user edits a photo (preset + straighten + crop) and exports it to `AVIF` or `JPG`
- **THEN** the export succeeds at native resolution AND a new version entry tagged with the exported filename and format is automatically persisted in `.bie_versions.json`, displayed in `Versiones Guardadas`, and reloads the exact edits cleanly later
