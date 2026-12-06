# Spec: 16-bit RAW Developer (`raw-developer`)

## Purpose

Defines the v3.0 16-bit camera RAW decoding pipeline, pure `float32` 16-bit tone-curve development (Exposure EV, Shadows, Highlights, White Balance, ISO-Adaptive Full-Resolution Denoise HD, and Dual-Scale Structural Sharpening HD), and full native sensor resolution export (24 MP+ zero resolution loss).

## Requirements

### Requirement: 16-bit Camera RAW Decoding with ISO-Adaptive FBDD
The system SHALL decode digital camera RAW files (`.arw`, `.cr2`, `.cr3`, `.nef`, `.dng`, `.raf`, `.orf`, `.rw2`, `.pef`, `.srw`) in 16-bit precision using `rawpy` with AHD demosaicing, camera white balance, unclipped highlight blending (`HighlightMode.Blend`), and ISO-adaptive FBDD (`Off` for `ISO <= 800` or unknown, `Light` for `ISO >= 1000`), normalizing the output into a `float32` RGB array in `[0.0, 1.0]`.

#### Scenario: Load Sony ARW RAW file without clipping or pre-demosaic blur
- **WHEN** the user opens a `.ARW` camera RAW file (e.g., ISO 100 or ISO 3200)
- **THEN** the system reads EXIF ISO (`read_raw_iso`), decodes in 16-bit mode (`output_bps=16`, `HighlightMode.Blend`, `DemosaicAlgorithm.AHD`, `FBDD Off/Light`), uses an interactive proxy for 60 FPS canvas editing, and tracks native sensor resolution for lossless full-resolution export

### Requirement: Pure Float32 16-bit LUT, ISO-Adaptive Full-Res Denoise & Dual-Scale HD Sharpening
The system SHALL apply non-destructive parametric adjustments including Exposure (`ev` in `[-1.5, 1.5]`), Shadows (`[-1.0, 1.0]`), Highlights (`[-1.0, 1.0]`), White Balance Temperature (`[-1.0, 1.0]`), pure `float32` YCbCr Guided Chroma + Full-Resolution 1:1 Perceptual-Gamma Residual NLM Denoise (`[0.0, 1.0]`, zero luma blur at `ISO <= 400` under standard/auto settings, never downsampling luminance), and Dual-Scale Luminance HD Sharpening (`r=0.75` + `r=1.65` with ISO-aware soft coring and shadow floor protection) using 65,536-level 16-bit float32 LUTs with soft-knee highlight compression (`knee = 0.78`).

#### Scenario: Adjust Exposure and Shadows without 8-bit banding
- **WHEN** the user modifies the Exposure (EV) or Shadows slider in the Adjustments & Revelado dock
- **THEN** the system evaluates the combined 65,536-level float32 curve with soft-knee highlight protection (`knee = 0.78`) and updates the canvas in real time

### Requirement: Full Native Resolution Export (Zero Proxy Resolution Loss)
The system SHALL replay all recorded geometric transformations (lossless 90° rotations, Lanczos4 arbitrary rotations, flips, normalized crops, Smart 1:1 crops, AI watermark cleaning) and the complete v3.0 `float32` development + preset + classic adjustment pipeline directly against the full native resolution source (`half_size=False` 16-bit RAW or full-res image) when exporting via `save_image`, writing JPEGs at `quality=96` with `4:4:4` chroma (`subsampling=0`).

#### Scenario: Export 24MP Sony ARW after crop and preset
- **WHEN** the user loads a 6000×4000 `.ARW`, applies a preset and Smart 1:1 crop, and saves to `.jpg`
- **THEN** the exported JPEG is rendered from the full 16-bit 6000×4000 RAW (producing a ~4000×4000 1:1 JPEG at quality 96, 4:4:4) rather than the 1440px preview proxy
