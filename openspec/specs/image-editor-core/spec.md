# Spec: Image Editor Core (`image-editor-core`)

## Purpose

Defines the core non-destructive image editing canvas, multi-tab workspace, geometric transformations, vector shape annotations, background removal, and multi-level Undo/Redo history in Basic Image Editor.

## Requirements

### Requirement: Multi-Tab Image Loading, Saving, and Geometric Transformations
The system SHALL allow opening standard raster images (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`) and camera RAW files in independent closable tabs (`EditorTab`), supporting non-destructive zoom/pan, 90° left/right rotation, horizontal/vertical flipping, interactive rectangle cropping, and saving to PNG/JPG with vector annotations rendered.

#### Scenario: Open, Rotate, and Save an Image
- **WHEN** the user opens an image file, rotates it 90°, and saves it
- **THEN** the system updates the geometric base image, invalidates intermediate caches, records the rotation in Undo/Redo history, and exports the final composite image to disk asynchronously on a background `QThread` while displaying an animated progress bar, stage label, and live elapsed timer (`ExportProgressDialog`)

### Requirement: Vector Annotations and AI Background Removal
The system SHALL provide interactive drawing tools (`SELECT_SHAPE`, `DRAW_PEN`, `DRAW_ERASER`, `DRAW_LINE`, `DRAW_ARROW`, `DRAW_RECT`, `DRAW_ELLIPSE`, `DRAW_TEXT`) with configurable color and stroke width, as well as asynchronous AI background removal (`rembg`) executed in a background thread (`BackgroundRemoverWorker`).

#### Scenario: Add Vector Shape and Undo
- **WHEN** the user draws a shape on the canvas and triggers `Ctrl+Z` (Undo)
- **THEN** the shape state is pushed to `ImageModel.history` and restored accurately on Undo/Redo

### Requirement: Interactive History Timeline Point Selection
The system SHALL expose the full chronological edit timeline (`history` + undone `redo_stack`) in the History panel (`history_list`) and allow the user to select/click any point in the timeline (`jump_to_history(index)`) to immediately restore the image, parametric reveal sliders, preset selection/intensity, geometric state, and vector shapes at that exact point without discarding subsequent timeline states until a new edit is committed.

#### Scenario: Jump Backward and Forward Across History Points
- **WHEN** the user applies multiple edits (e.g., preset selection, EV slider adjustment, 1:1 crop) and clicks an earlier entry in `history_list`
- **THEN** the canvas image, sliders, and active preset immediately revert to that exact historical state while keeping later steps selectable (displayed as future states) so clicking a later entry restores it again

### Requirement: Unified 6-Domain Dark-Studio Workspace, Menus & Collapsible Panels
The system SHALL present a logically grouped, consistent workspace across the entire application using 6 unified functional domains (`Archivo`, `Edición`, `Geometría`, `Filtros`, `IA`, `Vista`) shared identically between the main `QMenuBar`, the compact grouped `QToolBar` dropdown menus (`Abrir ▾`, `Guardar ▾`, `✂️ Recortar ▾`, `📏 Enderezar ▾`, `⟳ Transformar ▾`, `🤖 IA ▾`, `📐 Guías ▾`), left tabified docks (`🎨 Filtros` with category filter + search and `💬 Chat & Asistente IA`), contextual on-demand toolbars (`Recortar`, `Enderezar`, `Borrar IA`, `Anotar`), and collapsible right-panel sections (`Luz y Tono`, `Color`, `Detalle y Atmósfera`, `Geometría y Enderezado`, and default-folded `Ajustes Clásicos`).

#### Scenario: Consistent Menu, Toolbar, and Sidebar Organization
- **WHEN** the user opens a RAW or standard photo in the editor
- **THEN** all 6 unified menus (`Archivo`, `Edición`, `Geometría`, `Filtros`, `IA`, `Vista`) and grouped toolbar controls share the exact same actions, filter categories, and guide settings, while contextual toolbars and classic sliders remain hidden/folded until requested

### Requirement: Precision Auto-Straighten & Interactive Horizontal/Vertical Axis Alignment Tools
The system SHALL provide an upgraded sub-pixel auto-straightening engine (`src/processing/straighten.py`) combining OpenCV LSD, adaptive Canny/Hough fallback, directional edge-coherence filtering (preventing false positives on noise/foliage), separated horizontal/vertical consensus modes with architectural keystoning compensation, and a dedicated contextual Straighten Toolbar (`straighten_toolbar`) supporting 1-click Auto-Straighten (flashing detected structural consensus lines on canvas), interactive canvas line tracing for **Horizontal axis (`STRAIGHTEN_H`)**, **Vertical axis (`STRAIGHTEN_V`)**, and **Auto H/V axis (`STRAIGHTEN_AUTO`)** with live 0°/90° dashed target previews and angle badges, plus fine `±0.1° / ±0.5°` nudge buttons and `↺ 0°` reset.

#### Scenario: Straighten by Tracing a Horizontal or Vertical Reference Line
- **WHEN** the user activates `➖ Eje Horiz.` (`STRAIGHTEN_H`) or `┃ Eje Vert.` (`STRAIGHTEN_V`) and drags a line along a tilted horizon or vertical building edge on the canvas
- **THEN** `CanvasWidget` draws the live alignment line, dashed 0°/90° reference target, and real-time angle pill, and upon release `ImageModel.straighten_by_reference_line` rotates the image non-destructively (Lanczos4 + inscribed crop) by the exact angle needed to make that line strictly horizontal or vertical, updating the slider, toolbar angle readout, and Undo/Redo history

#### Scenario: Upgraded Auto-Straighten on Soft Horizons, Verticals, and Perspective Keystoning
- **WHEN** the user triggers Auto-Straighten on a tilted landscape, soft sea/sky horizon, or pitched architectural photo with converging verticals (or pure random noise)
- **THEN** `detect_straighten_angle_detailed` accurately recovers the roll angle with high confidence (balancing left/right perspective convergence on buildings and returning `0.0°` with `axis="none"` on unstructured noise) and displays detected reference lines and confidence diagnostics in the status bar

### Requirement: Configurable Composition Guides & Interactive Aspect-Ratio Crop Framing
The system SHALL render configurable high-contrast composition guides (`thirds` 3×3 Rule of Thirds, `grid` 6×6 leveling grid, `golden` Golden Ratio Phi, `diagonals`, or `none`) plus an independent toggleable center cross (`✚ Centro`) directly over the photo during both interactive cropping (`CROP` mode) and horizon straightening (`sl_straighten` drag or pinned `📏 Guías`), and SHALL provide a contextual Crop Toolbar offering 1-click aspect-locked interactive frames (`Libre`, `1:1`, `4:3`, `4:5`, `3:2`, `16:9`, orientation flip `⇄ Invertir`, and saliency `✨ Auto-centrar`) where the user drags/resizes the frame to decide what stays inside vs outside before applying (`✓ Aplicar` / `Enter`).

#### Scenario: Interactive 16:9 / 4:3 / 1:1 Crop with Configurable Thirds & Center Guides
- **WHEN** the user activates `Recortar`, chooses `4:3` or `16:9`, configures guides (`Tercios (3×3)` + `✚ Centro`), drags the box to choose what remains inside vs outside, and confirms with `✓ Aplicar` (or `Enter`)
- **THEN** the canvas dims the outside area, renders the configured composition + center guides inside the crop box, maintains the exact aspect ratio during move/resize, and commits the cropped region cleanly to `ImageModel` (preserving 24 MP native export replay)

#### Scenario: Live Leveling & Center Guides While Straightening
- **WHEN** the user presses and drags the `Enderezado` slider (or pins `📏 Guías`)
- **THEN** `CanvasWidget` immediately displays the configured composition grid and emphasized horizontal/vertical center lines over the photo for accurate horizon alignment

### Requirement: Exact Straighten-to-Crop Framing Fidelity & Multi-Format Native Export
The system SHALL bake any active fine `straighten_angle` chronologically into `_geo_ops` (`{"op": "straighten", "angle": ...}`) before executing subsequent coordinate-dependent geometric operations (`crop`, `crop_normalized`, `smart_crop_aspect`, `rotate`, `flip`, `ai_inpaint`) and SHALL apply interactive crops using exact floating-point normalized coordinates (`crop_norm_rect`), ensuring zero upward/leftward crop drift across preview, saved versions, and 24 MP native export. Furthermore, the system SHALL provide a unified multi-format export engine (`src/processing/export_formats.py`) and studio `ExportOptionsDialog` (`Ctrl+S` + `Exportar rápido como...`) supporting 15 native formats — JPEG HD 4:4:4, PNG 8-bit, **PNG 16-bit (`uint16` directly from `float32`)**, WebP (lossy & lossless), AVIF, TIFF 8-bit Deflate, **TIFF 16-bit (`uint16` directly from `float32`)**, JPEG 2000, PDF 300 DPI, BMP, TGA RLE, QOI, GIF, and multi-resolution ICO — shared identically across GUI, CLI (`--format`), and Batch Dialog.

#### Scenario: Cropping After Straightening Preserves Exact Framed Pixels on Preview and Full-Res Export
- **WHEN** the user straightens a photo (e.g. `+5.0°`) and then frames and applies a crop rectangle on the canvas
- **THEN** `ImageModel` bakes the straighten step into `_geo_ops` before the crop, resets the live straighten slider to `0.0°` without double-rotating, produces a preview and native full-resolution export matching the exact framed pixels (< 0.002 normalized drift), and `Ctrl+Z` cleanly restores the uncropped image with `+5.0°` straighten

#### Scenario: Exporting in Multi-Format Studio Formats Including True 16-bit TIFF and AVIF
- **WHEN** the user exports a developed photo in `AVIF`, `WebP`, `TIFF 16-bit`, `PNG 16-bit`, `PDF 300 DPI`, or any other supported format via `ExportOptionsDialog`, `ImageModel.save_image()`, or CLI `--format`
- **THEN** `save_developed_image` writes a valid full-resolution output file (with true `uint16` depth directly from `float32` for `tiff16` and `png16`) and updates the output extension and quality controls automatically
