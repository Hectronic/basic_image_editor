# Spec: Smart Reveal Assistant (`smart-reveal-assistant`)

## Purpose

Defines the ISO-aware automated photographic diagnostic engine, 1-click optimal Auto-Develop, saliency-guided 1:1 square cropping for Instagram, and AI/C2PA steganographic watermark and swirl removal.

## Requirements

### Requirement: ISO-Aware Automated Scene Diagnostics and Auto-Develop
The system SHALL analyze the open image's luminance histogram, dynamic range, shadow/highlight ratios, color warmth, saturation, central Laplacian sharpness, native sensor dimensions, and EXIF ISO (`analyze_image`) to classify the scene type, recommend an optimal preset, and compute ISO-adaptive 1-click auto-develop parameters (`compute_auto_develop_params`, keeping low-ISO luma blur off and scaling denoise/sharpen cleanly with ISO).

#### Scenario: 1-Click Auto-Develop Photo
- **WHEN** the user clicks `✨ Auto-Revelar Foto` or triggers `Ctrl+R`
- **THEN** the system applies optimal EV, shadow recovery, highlight protection, white balance, ISO-adaptive denoise, dual-scale sharpen, and the recommended preset for the detected scene

### Requirement: Smart 1:1 Saliency Square Crop and AI Watermark Cleaner
The system SHALL provide a 1-click Smart Square 1:1 Crop (`compute_smart_square_crop`) maximizing Sobel gradient and chromatic saliency energy (recorded as normalized coordinates for full-resolution export), and an AI/C2PA Watermark & Swirl Cleaner (`strip_ai_watermarks_and_swirl`) using edge-guided bilateral filtering and pure `float32` sub-pixel Lanczos4 resampling.

#### Scenario: Smart 1:1 Crop for Instagram
- **WHEN** the user triggers `📐 1:1` on a non-square image
- **THEN** the system crops the image to `min(width, height) × min(width, height)` centered on the highest visual saliency region and preserves the exact normalized crop box for full-resolution export
