# Project History

This document outlines the development itinerary and key milestones of the Basic Image Editor project.

## Motivation

This project was born out of a need for a simple editor to handle quick tasks efficiently. The goal is to avoid opening heavy tools like GIMP for minor edits ("cuatro chorradas"). This project strictly aims to be lightweight and does not aspire to replace or become GIMP.

## Inception and MVP
**Date:** January 8, 2026

The project began with the goal of creating a minimalist desktop image editor for Ubuntu.
-   **Objective:** Build a fast, lightweight editor using Python 3.10+, PyQt6, and Pillow.
-   **Key Features Implemented:**
    -   High-DPI scaling support.
    -   Responsive canvas for image viewing.
    -   Basic file operations (Open/Save).
    -   Transformations: Rotate, Flip.
    -   Image adjustment controls (Brightness, Contrast, Saturation).
    -   Crop functionality.
    -   Modern dark UI theme.

## Implementation Refinement
**Date:** January 8, 2026

Shortly after the initial setup, the implementation was revisited to ensure all planned features were correctly integrated and the code was stable.
-   **Focus:** Completing the `image_editor.py` logic and refining the user interface.

## Unit Test Coverage
**Date:** January 23, 2026

To ensure reliability and maintainability, a comprehensive unit test suite was added.
-   **Objective:** Achieve good code coverage.
-   **Actions:**
    -   Set up a testing framework (likely `pytest`).
    -   Wrote tests for:
        -   Data models.
        -   Utility functions.
        -   UI components (using `pytest-qt` or similar).

## Git Preparation
**Date:** January 23, 2026

The project was prepared for public release and version control.
-   **Actions:**
    -   Licensed under GPL v3 or later.
    -   Added `README.md`, `CONTRIBUTING.md`, and `.gitignore`.
    -   Documented this history.

## Detailed Artifact History

The following is a reconstruction of the Implementation Plans and Walkthroughs generated during the project's development.

### 1. Building Image Editor App
**ID:** `b8bfae7e-9680-482b-8ce1-6c497198f50a`
**Date:** 2026-01-08
**Type:** Implementation Plan

**Goal:** Create a fast, lightweight, single-file Desktop Image Editor for Ubuntu using Python 3.10+, PyQt6, and Pillow.

**Plan Details:**
-   **Architecture:** Single file `image_editor.py`.
-   **Core Classes:**
    -   `ImageModel`: Handles Pillow adjustments (rotate, flip, crop, brightness/contrast/sat).
    -   `CanvasWidget`: Handles rendering and mouse events for cropping.
    -   `MainWindow`: Clean UI with Toolbar (actions) and Sidebar (sliders).
-   **Verification:** Manual testing of all features (Open, Save, Transform, Crop, Adjust).

---

### 2. Finishing Image Editor Implementation
**ID:** `a8072cda-7e18-4a34-a888-d1382df1d84c`
**Date:** 2026-01-08
**Type:** Implementation Plan

**Goal:** Finalize the `image_editor.py` by removing broken external references (missing icons) and ensuring "single file" compliance.

**Plan Details:**
-   **Cleanup:** Remove `titlebar-close-icon` and `titlebar-normal-icon` from stylesheet.
-   **Review:** Add docstrings and inline comments.
-   **Verification:** `py_compile` logic and valid import checks.

---

### 3. Logo Integration
**ID:** `34a05a68-f066-4125-877a-6d186959a829`
**Date:** 2026-01-23
**Type:** Implementation Plan

**Goal:** Integrate `logo.png` into the application branding.

**Plan Details:**
-   **Resources:** Use `logo.png` from root.
-   **Window Icon:** Set application icon in `MainWindow`.
-   **Start Page:** Add logo to the initial empty state view.
-   **Verification:** Visual check of taskbar icon and start page.

*(Note: This session also included work on Unit Test Coverage as noted in project summaries, though the artifact focused on Logo Integration.)*

---

### 4. Preparing Project for Git
**ID:** `e24826fb-570f-44a5-b905-e70a939f1f2a`
**Date:** 2026-01-23
**Type:** Implementation Plan & Walkthrough

**Goal:** Prepare for public release.

**Plan Details:**
-   **Files:** `LICENSE` (GPLv3), `README.md`, `CONTRIBUTING.md`, `HISTORY.md`, `.gitignore`.
-   **Verification:** Check file existence and content correctness.

---

### 5. 16-bit RAW Developer, Curated Preset Studio, Smart Reveal Assistant & Qwen AI Chat
**ID:** `2fad6cd7-ad55-461a-867c-1cb7b4b34206`
**Date:** 2026-11-18
**Type:** Feature Implementation & OpenSpec Standardization

**Goal:** Transform Basic Image Editor into a real-time 16-bit RAW & Preset Studio with an intelligent diagnostic assistant and an embedded local Qwen (`0.5B` / `1.5B`) conversational chat agent, fully documented under OpenSpec (`openspec/`).

**Plan Details:**
-   **RAW Developer (`src/processing/raw_developer.py`)**: 16-bit `rawpy` decoding, 256-entry OpenCV SIMD LUT tone curves, soft-knee highlight recovery, edge-guided LAB Denoise HD, and structural HD sharpening.
-   **Preset Engine (`src/processing/preset_engine.py`, `src/ui/preset_gallery_dock.py`)**: 7 curated photographic presets, live 96×64 preview gallery, 0–100% intensity blending, and dynamic custom preset registration/persistence (`~/.image_editor_custom_presets.json`).
-   **Smart Reveal Assistant (`src/processing/reveal_assistant.py`)**: Scene classification, 1-click Auto-Develop, Saliency 1:1 Square Crop for Instagram, and AI/C2PA watermark & swirl cleaner.
-   **Qwen Conversational Agent (`src/processing/llm_chat_agent.py`, `src/ui/assistant_dock.py`)**: 100% self-contained in-process `QThread` integration with bundled `models/qwen2.5-0.5b-instruct.gguf` and `models/qwen2.5-1.5b-instruct.gguf` via `llama-cpp-python` + deterministic NLU validation (no external services or daemons required).
-   **OpenSpec (`openspec/`)**: Full SDD bootstrap, capability specifications (`image-editor-core`, `raw-developer`, `preset-engine`, `smart-reveal-assistant`, `qwen-chat-agent`), and Spanish Gherkin `.feature` contracts.

---

### 6. Native 24MP `float32` RAW Engine v3.0, Unified 10-Preset Studio Catalog, Dark-Studio UI & Headless CLI
**Date:** 2026-12-05
**Type:** Engine Upgrade, UI Refinement & Headless CLI

**Goal:** Eliminate 8-bit banding and proxy export resolution loss, unify GUI and CLI on a single 10-preset studio engine, refine the dark-studio workspace with interactive history timeline jumps, and introduce a zero-GUI batch session CLI (`./reveal.sh`).

**Plan Details:**
-   **RAW Engine v3.0 (`src/processing/raw_developer.py`, `src/model/image_model.py`)**: Full `float32` 16-bit tone curves (65,536 levels), EXIF ISO-adaptive FBDD and 1:1 residual NLM denoise (zero luma blur at `ISO <= 400`), dual-scale ISO-aware HD sharpening, black toe-guard, and full native sensor export (`render_full_resolution`, `JPEG q=96 4:4:4`) replaying all recorded geometric operations (`_geo_ops`).
-   **Unified 10-Preset Catalog (`src/processing/presets_catalog.json`, `src/processing/preset_engine.py`)**: Expanded to 10 curated studio presets shared identically by GUI and CLI, plus Clarity, Dehaze, Vibrance, and fine horizon straightening (`±15°` Lanczos4 + 1-click auto-horizon).
-   **Interactive History Timeline & Dark-Studio UI (`src/ui/main_window.py`, `src/ui/batch_dialog.py`)**: Direct click-to-jump across undo/redo timeline (`jump_to_history`), tabified left docks, on-demand drawing toolbar, and integrated `📂 Lote RAW` batch dialog.
-   **Headless Batch CLI (`src/cli.py`, `src/processing/batch_developer.py`, `reveal.sh`)**: `presets`, `reveal`, `plan`, and `redevelop-crops` (sub-pixel SIFT + RANSAC + NCC crop recovery from original RAWs) without importing PyQt6.

---

### 7. Local AI Photo Chat V2 (Geometry, Multi-Command, Local Feedback Loop) & QLoRA/GGUF Fine-Tuning Pipeline
**Date:** 2026-12-06
**Type:** Local AI Fine-Tuning, Conversational UX & Release Preparation

**Goal:** Upgrade the 100% local in-process AI chat (zero Ollama) to full V2 multi-command + geometry editing, add continuous local user feedback (`👍`/`👎`) into a portable QLoRA/GGUF training pipeline, and publish fine-tuned V2 models via GitHub Releases (`models-v2`) with automatic on-demand download.

**Plan Details:**
-   **V2 Multi-Command & Geometry Chat (`src/processing/llm_chat_agent.py`, `src/processing/reveal_assistant.py`, `src/ui/assistant_dock.py`)**: Full `geometry` contract (`auto_straighten`, 7 aspect-ratio smart crops `1:1`/`4:5`/`5:4`/`3:2`/`2:3`/`16:9`/`9:16`, normalized `crop_box`, 90°/180° rotations, flips), `redo`, toolbar shortcut `💬 Chat IA` (`Ctrl+Shift+I`), quick-prompt chips, applied-change badges, and optional JSON payload inspector.
-   **Local Chat History & Feedback Loop (`src/processing/chat_feedback_store.py`)**: Atomic local persistence in gitignored `training/data/user_feedback.jsonl` (sanitized state, zero PII/paths), inline & bar `👍`/`👎` rating + note, and automatic ingestion of validated `👍` turns in `training/scripts/prepare_dataset.py`.
-   **Portable V2 Fine-Tuning Pipeline & `models-v2` Release (`training/`)**: 1,059 validated V2 training examples + 60 disjoint holdout cases (0 rejections, 0 leakage), thermal-safe 6 GB VRAM QLoRA trainer (`ChunkedSFTTrainer`), CPU FP16 merge, `Q4_K_M` GGUF export (`./training/scripts/train_v2.sh`), and published `qwen2.5-1.5b-photo-v2.gguf` (100% JSON, 98.3% V2 schema, 89.5% geometry, 96.2% adjustment recall) and `qwen2.5-0.5b-photo-v2.gguf` (98.3% JSON, 95.5% preset, 0.0% FP) on GitHub Releases `models-v2` with auto-download built into the editor.
-   **OpenSpec Archive**: All completed changes (`raw-reveal-presets-and-qwen-chat`, `local-ai-photo-chat-v2`, `chat-local-history-and-feedback`) synced to `openspec/specs/` and archived under `openspec/changes/archive/`.

