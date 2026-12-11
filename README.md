# Basic Image Editor

A minimalist, fast, and lightweight Desktop Image Editor application built with Python and PyQt6.

This project was born to have a simple editor that does the quick things I usually need. 
I don't want to use GIMP for simple tasks, nor do I aspire for this to be a GIMP replacement.

## Features

-   **Responsive Canvas & Multi-Tab Studio**: View and edit multiple photos simultaneously with multi-level Undo/Redo history.
-   **High-Capacity Lightweight Folder & RAW Filmstrip Browser**: Open entire RAW/photo folders (`📁 Carpeta`, `Ctrl+Shift+O`, drag-and-drop, or `./run.sh <folder>`) to browse hundreds or thousands of images smoothly using virtualized Qt views, instant embedded RAW thumbnails (`rawpy.extract_thumb()`), bounded LRU memory cache, single-tab lightweight navigation (`Alt+Left` / `Alt+Right`) with automatic per-photo edit recipe memory, `All / RAW Only / Edited` filters, search, Copy/Paste develop settings, and double-click to pop out any photo into its own tab.
-   **16-bit Camera RAW Developer v3.0 (Native 24MP `float32`)**: Native support for `.ARW`, `.CR2`, `.CR3`, `.NEF`, `.DNG`, `.RAF`, `.ORF` with `AHD` demosaicing, EXIF ISO-adaptive `FBDD`, 16-bit (`65,536`-level) zero-banding tone curves, pure `float32` YCbCr guided + 1:1 residual NLM denoise, dual-scale ISO-aware HD sharpening, and full native sensor resolution export (`JPEG q=96 4:4:4`).
-   **Headless Batch & Session CLI**: Develop single photos or full RAW sessions from the command line without GUI via `./reveal.sh` or `python3 main.py` (`reveal`, `plan`, `redevelop-crops`, `presets`), supporting `--ids` selection, auto-straightening, multi-crop JSON recipes, 1:1 Instagram crops, contact sheets, and SIFT sub-pixel re-development from original RAWs.
-   **Unified 6-Domain Studio Interface**: Logically grouped across the entire app (`Archivo`, `Edición`, `Geometría`, `Filtros`, `IA`, `Vista`) sharing identical actions, categories, and guide controls across the Menu Bar, decluttered dropdown Toolbar, contextual toolbars (`Recortar`, `Enderezar`, `Borrar IA`, `Anotar`), and collapsible right-panel sections (`Luz y Tono`, `Color`, `Detalle y Atmósfera`, `Geometría y Enderezado`, `Ajustes Clásicos`).
-   **Unified Studio Preset & Subvariant Library (144 Curated Presets · GUI + CLI Parity)**: 36 master photographic families × 4 subvariants each (**144 curated pure `float32` presets**) across 7 studio categories (`Destacados`, `Documental & Reportaje`, `Analógico & Película`, `Cine & Nocturno`, `Retrato & Moda`, `Blanco y Negro`, `Artístico & Creativo`). The left dock stays calm by showing a photo-tailored shortlist (`✨ Selección ajustada`), a persistent `🕒 Últimos usados` strip, inline 1-click subvariant pills, favorite starring, and semantic search — plus a dedicated full-catalog **Visual Preset Browser (`🗂️ Explorar todos`, `Ctrl+P`)** with category rail, mood/style tag chips, lazy-rendered preview grid, and instant live canvas preview.
-   **Precision Straightening & Interactive Framing Studio**: Upgraded sub-pixel Auto-Straighten (OpenCV LSD + adaptive Hough + directional edge-coherence noise rejection + architectural perspective keystoning compensation), interactive canvas axis-tracing tools (`➖ Eje Horizontal`, `┃ Eje Vertical`, `⚖️ Eje Auto` with live 0°/90° target guides & angle badge, `±0.1° / ±0.5°` nudge, `↺ 0°` reset), interactive aspect-locked cropping (`Libre`, `1:1`, `4:3`, `4:5`, `3:2`, `16:9`, `⇄ Invertir`, `✨ Auto-centrar`), configurable composition guides (`Tercios 3×3`, `Nivel 6×6`, `Proporción Áurea`, `Diagonales`, `✚ Centro`), and built-in `📂 Lote RAW` dialog.
-   **Smart Reveal Assistant**: Automatic histogram & scene analysis, 1-click Auto-Develop (`Ctrl+R`), Saliency-Guided 1:1 Square Crop for Instagram, and AI/C2PA Steganographic Watermark & Swirl Cleaner.
-   **100% Embedded Local AI Chat — Lumen (`Lumen Robusta` & `Lumen Ligera`)**: First-class in-process conversational assistant (`💬 Chat IA`, `Ctrl+Shift+I`, powered by `llama-cpp-python` with zero Ollama or external daemons) offering exclusively our two domain fine-tuned photo models — **`Lumen Robusta`** (maximum precision, ~940 MB) and **`Lumen Ligera`** (fast & compact, ~380 MB) — with full V2 multi-command JSON editing (10 presets, 13 v3.0 sliders, horizon straightening, `1:1`/`4:5`/`5:4`/`3:2`/`2:3`/`16:9`/`9:16` smart crops, normalized crops, 90°/180° rotations, flips, undo/redo, and custom preset creation), quick-prompt chips, applied-change badges, optional JSON inspector, local `👍`/`👎` feedback logging, and automatic on-demand download from GitHub Releases ([`models-v2`](https://github.com/Hectronic/basic_image_editor/releases/tag/models-v2)).
-   **Portable Local Fine-Tuning Pipeline (`training/`)**: End-to-end V2 synthetic dataset generation (1,059 validated examples + 60 disjoint holdout cases), local `👍` feedback ingestion (`user_feedback.jsonl`), 6 GB VRAM QLoRA training (`ChunkedSFTTrainer` + thermal safety guard), Apple Silicon MLX config, CPU FP16 merging, `Q4_K_M` GGUF export, one-command `./training/scripts/train_v2.sh`, and holdout benchmarking (see [`training/README.md`](training/README.md)).
-   **100% Local AI Context-Aware Object Removal (`🪄 Borrar IA`, `Ctrl+E`)**: Paint over unwanted objects with an interactive brush or rectangle mask and fill them seamlessly from surrounding context using local **LaMa ONNX** (`models/lama_fp32.onnx` via `onnxruntime`, auto-downloaded on first use, offline OpenCV fallback), preserving 100% native 24MP sharpness outside the mask and full Undo/Redo + `.bie_versions.json` replay.
-   **Transformations, Annotations & AI Background Removal**: Rotate, flip, crop, vector shapes (pen, line, arrow, rect, circle, text), and asynchronous `rembg` background removal.
-   **Multi-Format Studio Export (15 Formats) & Auto-Saved Non-Destructive Versions**: Export full native 24MP+ images via `ExportOptionsDialog` (`Ctrl+S`), quick-export submenu, CLI (`--format`), or Batch in **15 formats** (`JPEG HD 4:4:4`, `PNG 8/16-bit`, `WebP` lossy & lossless, `AVIF`, `TIFF 8/16-bit`, `JPEG 2000`, `PDF 300 DPI`, `BMP`, `TGA`, `QOI`, `GIF`, `ICO`) — including true 16-bit `TIFF/PNG` directly from `float32` — with an animated progress bar, live timer, and **automatic non-destructive version snapshots** in `.bie_versions.json` on every export (plus manual `🔖 +Versión`, `Ctrl+Shift+S` without exporting).

## Screenshots

![Start Page](screenshots/home.png)
![Editor View](screenshots/editor.png)

## Installation and Usage

Clone the repository and run the provided script:

```bash
./run.sh
```

This script will automatically:
1.  Create a virtual environment (`venv`).
2.  Install the required dependencies from `requirements.txt`.
3.  Launch the application.

### Manual Installation

If you prefer to run it manually:

1.  Create a virtual environment:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  Run the application:
    ```bash
    python3 main.py
    ```

### Command-Line Batch Development (CLI)

You can develop single photos or full RAW sessions headlessly at native 24MP `float32` resolution using `./reveal.sh` (or `python3 main.py <subcommand>`):

```bash
# 1. List available presets
./reveal.sh presets

# 2. Develop selected photos with full session layout (tal cual, presets, 1:1 IG, contact sheets, RAWs)
./reveal.sh reveal ../sesiones/2026-12-04_mercados_pescados_verduras \
  --ids 5745 5746 5769 5853 \
  --presets auto \
  --auto-straighten \
  --session-layout \
  --workers 3

# 3. Generate an editable JSON session recipe and run it
./reveal.sh plan ../sesiones/my_raw_session -o session_recipe.json
./reveal.sh reveal --recipe session_recipe.json --session-layout --workers 3

# 4. Recover exact sub-pixel crop/rotation from existing JPGs (SIFT + NCC) and re-render from RAW
./reveal.sh redevelop-crops ../sesiones/2026-11-22_parque_monos/seleccion_mejores/DSC05500_especial \
  --raw-dir ../sesiones/2026-11-22_parque_monos \
  --dry-run
```

## Requirements

-   Python 3.10+
-   Core dependencies in [`requirements.txt`](requirements.txt): `PyQt6`, `Pillow`, `numpy`, `opencv-python`, `rawpy`, `llama-cpp-python`, `rembg`, `onnxruntime`, `pytest`, `pytest-qt`

## License

This project is licensed under the GPL-3.0-or-later License. See the [LICENSE](LICENSE) file for details.

---

> This application has been vibecoded using **Antigravity** in December - January 2026.

