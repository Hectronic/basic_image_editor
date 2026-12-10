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

### Requirement: Decluttered Dark-Studio Workspace Layout
The system SHALL present a spacious dark-studio UI by tabifying left-side panels (`🎨 Presets` and `💬 Asistente IA`), hiding secondary annotation tools (`Drawing Toolbar`) behind an on-demand `"✏️ Anotar"` toggle, collapsing classic adjustments (`Brillo`, `Contraste`, `Saturación`) and detailed histogram diagnostics by default, and displaying live formatted value readouts next to every slider.

#### Scenario: Spacious Default Photo Reveal Workspace
- **WHEN** the user opens a RAW or standard photo in the editor
- **THEN** only the single main toolbar is shown at the top, left docks share full vertical height via tabs, and collapsible sections remain folded until explicitly expanded

### Requirement: Configurable Composition Guides & Interactive Aspect-Ratio Crop Framing
The system SHALL render configurable high-contrast composition guides (`thirds` 3×3 Rule of Thirds, `grid` 6×6 leveling grid, `golden` Golden Ratio Phi, `diagonals`, or `none`) plus an independent toggleable center cross (`✚ Centro`) directly over the photo during both interactive cropping (`CROP` mode) and horizon straightening (`sl_straighten` drag or pinned `📏 Guías`), and SHALL provide a contextual Crop Toolbar offering 1-click aspect-locked interactive frames (`Libre`, `1:1`, `4:3`, `4:5`, `3:2`, `16:9`, orientation flip `⇄ Invertir`, and saliency `✨ Auto-centrar`) where the user drags/resizes the frame to decide what stays inside vs outside before applying (`✓ Aplicar` / `Enter`).

#### Scenario: Interactive 16:9 / 4:3 / 1:1 Crop with Configurable Thirds & Center Guides
- **WHEN** the user activates `Recortar`, chooses `4:3` or `16:9`, configures guides (`Tercios (3×3)` + `✚ Centro`), drags the box to choose what remains inside vs outside, and confirms with `✓ Aplicar` (or `Enter`)
- **THEN** the canvas dims the outside area, renders the configured composition + center guides inside the crop box, maintains the exact aspect ratio during move/resize, and commits the cropped region cleanly to `ImageModel` (preserving 24 MP native export replay)

#### Scenario: Live Leveling & Center Guides While Straightening
- **WHEN** the user presses and drags the `Enderezado` slider (or pins `📏 Guías`)
- **THEN** `CanvasWidget` immediately displays the configured composition grid and emphasized horizontal/vertical center lines over the photo for accurate horizon alignment
