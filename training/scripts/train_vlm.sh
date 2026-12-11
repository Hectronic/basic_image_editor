#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

PY_APP="${ROOT_DIR}/venv/bin/python"
if [ ! -x "$PY_APP" ]; then
  PY_APP="python3"
fi

PY_TRAIN="${ROOT_DIR}/training/.venv/bin/python"
if [ ! -x "$PY_TRAIN" ]; then
  PY_TRAIN="$PY_APP"
fi

echo "=== 1/2 Generando dataset multimodal (preferencias reales + síntesis visual) ==="
"$PY_APP" training/scripts/export_vlm_dataset.py --synthetic-count 120

echo "=== 2/2 Lanzando QLoRA 4-bit para Qwen2.5-VL-3B-Instruct ==="
"$PY_TRAIN" training/scripts/train_vlm_qlora.py

echo ""
echo "Siguiente paso tras fusionar LoRA (para runtime en models/):"
echo "  1. Convertir modelo fusionado a GGUF Q4_K_M -> models/lumen-vision.gguf"
echo "  2. Convertir proyector visual (--mmproj)     -> models/lumen-vision-mmproj.gguf"
