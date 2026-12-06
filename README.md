# Basic Image Editor

A minimalist, fast, and lightweight Desktop Image Editor application built with Python and PyQt6.

This project was born to have a simple editor that does the quick things I usually need. 
I don't want to use GIMP for simple tasks, nor do I aspire for this to be a GIMP replacement.

## Features

-   **Responsive Canvas & Multi-Tab Studio**: View and edit multiple photos simultaneously with multi-level Undo/Redo history.
-   **16-bit Camera RAW Developer v3.0 (Native 24MP `float32`)**: Native support for `.ARW`, `.CR2`, `.CR3`, `.NEF`, `.DNG`, `.RAF`, `.ORF` with `AHD` demosaicing, EXIF ISO-adaptive `FBDD`, 16-bit (`65,536`-level) zero-banding tone curves, pure `float32` YCbCr guided + 1:1 residual NLM denoise, dual-scale ISO-aware HD sharpening, and full native sensor resolution export (`JPEG q=96 4:4:4`).
-   **Headless Batch & Session CLI**: Develop single photos or full RAW sessions from the command line without GUI via `./reveal.sh` or `python3 main.py` (`reveal`, `plan`, `redevelop-crops`, `presets`), supporting `--ids` selection, auto-straightening, multi-crop JSON recipes, 1:1 Instagram crops, contact sheets, and SIFT sub-pixel re-development from original RAWs.
-   **Unified Studio Preset Gallery (100% GUI + CLI Parity)**: All 10 curated v3.0 studio presets (`Electric Chroma HD`, `Moderna Definida HD`, `Editorial Viva HD`, `Kodachrome 64 Cine`, `Blanco y Negro Platino HD`, `CineStill 800T Halación`, `Desaturado Selectivo Platino`, `Clásica Documental / Reportaje`, `NatGeo Wildlife HD`, `BBC Earth Golden Canopy`) sharing the exact `presets_catalog.json` `float32` engine (clarity/dehaze, split-toning, vibrance, specular glow, vignette, ISO-aware sharpening), live thumbnails, 0–100% intensity slider, and custom preset persistence.
-   **Studio GUI Controls**: Fine straightening (`±15°` Lanczos4 + 1-click `📏 Enderezar` auto-horizon), Clarity, Dehaze, Vibrance, and a built-in `📂 Lote RAW` dialog to run full 24MP batch sessions directly from the desktop UI.
-   **Smart Reveal Assistant**: Automatic histogram & scene analysis, 1-click Auto-Develop (`Ctrl+R`), Saliency-Guided 1:1 Square Crop for Instagram, and AI/C2PA Steganographic Watermark & Swirl Cleaner.
-   **100% Embedded Qwen AI Chat (`0.5B Photo v1 Fine-Tuned` / `0.5B` / `1.5B`)**: In-process conversational chat agent powered by `llama-cpp-python` supporting the domain fine-tuned `models/qwen2.5-0.5b-photo-v1.gguf` alongside base `qwen2.5-0.5b-instruct.gguf` and `qwen2.5-1.5b-instruct.gguf` (auto-downloaded on first use if absent) + deterministic NLU guardrails with zero external daemons.
-   **Portable Local Fine-Tuning Pipeline (`training/`)**: End-to-end synthetic dataset generation, 6 GB VRAM QLoRA training (`ChunkedSFTTrainer`), Apple Silicon MLX config, CPU FP16 merging, `Q4_K_M` GGUF export, and holdout benchmarking (see [`training/README.md`](training/README.md)).
-   **Transformations, Annotations & AI Background Removal**: Rotate, flip, crop, vector shapes (pen, line, arrow, rect, circle, text), and asynchronous `rembg` background removal.
-   **Dark Theme**: Modern and clean user interface.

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
-   PyQt6
-   Pillow

## License

This project is licensed under the GPL-3.0-or-later License. See the [LICENSE](LICENSE) file for details.

---

> This application has been vibecoded using **Antigravity** in December - January 2026.

