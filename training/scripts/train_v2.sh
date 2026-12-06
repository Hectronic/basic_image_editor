#!/usr/bin/env bash
# Pipeline completo V2 en 1 comando:
#   1. Preflight CUDA (avisa claramente si hubo actualización de driver NVIDIA pendiente de reinicio)
#   2. Prepara/valida dataset V2 (ingiriendo valoraciones 👍 de training/data/user_feedback.jsonl si existe)
#   3. Entrena QLoRA V2 (por defecto Qwen/Qwen2.5-1.5B-Instruct; o --size 0.5b)
#   4. Fusiona FP16 en CPU + smoke test JSON V2
#   5. Exporta a GGUF Q4_K_M e instala en models/lumen-robusta.gguf o models/lumen-ligera.gguf
#   6. Evalúa Base vs Lumen sobre los 60 casos holdout V2
#
# Uso:
#   ./training/scripts/train_v2.sh                # Entrena Lumen Robusta (1.5B, recomendado)
#   ./training/scripts/train_v2.sh --size ligera  # Entrena Lumen Ligera (0.5B, ~380 MB)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

SIZE="robusta"
EPOCHS=""
LR=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --size) SIZE="$(echo "$2" | tr '[:upper:]' '[:lower:]')"; shift 2 ;;
        --epochs) EPOCHS="$2"; shift 2 ;;
        --lr) LR="$2"; shift 2 ;;
        *) echo "Argumento desconocido: $1" >&2; exit 1 ;;
    esac
done

if [[ "${SIZE}" == "1.5b" || "${SIZE}" == "robusta" ]]; then
    BASE_HF="Qwen/Qwen2.5-1.5B-Instruct"
    BASE_GGUF="models/qwen2.5-1.5b-instruct.gguf"
    INSTALL_GGUF="models/lumen-robusta.gguf"
    NAME="lumen-robusta"
    EPOCHS="${EPOCHS:-3}"
    LR="${LR:-1.5e-4}"
elif [[ "${SIZE}" == "0.5b" || "${SIZE}" == "ligera" ]]; then
    BASE_HF="Qwen/Qwen2.5-0.5B-Instruct"
    BASE_GGUF="models/qwen2.5-0.5b-instruct.gguf"
    INSTALL_GGUF="models/lumen-ligera.gguf"
    NAME="lumen-ligera"
    EPOCHS="${EPOCHS:-4}"
    LR="${LR:-2e-4}"
else
    echo "ERROR: --size debe ser 'robusta' ('1.5b') o 'ligera' ('0.5b') (recibido: ${SIZE})" >&2
    exit 1
fi

echo "=== [1/6] Comprobando GPU / CUDA ==="
if ! training/.venv/bin/python3 -c "import torch, sys; ok = torch.cuda.is_available(); print('CUDA:', ok, torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)"; then
    echo ""
    echo "ERROR: CUDA no está disponible ahora mismo." >&2
    echo "Si Ubuntu actualizó el driver NVIDIA en segundo plano (Driver/library version mismatch)," >&2
    echo "reinicia el PC para cargar el módulo del kernel actualizado y vuelve a ejecutar:" >&2
    echo "  ./training/scripts/train_v2.sh --size ${SIZE}" >&2
    exit 1
fi

echo "=== [2/6] Preparando y validando dataset V2 (con feedback 👍 local si existe) ==="
./venv/bin/python3 training/scripts/prepare_dataset.py

echo "=== [3/6] Entrenando QLoRA V2 (${BASE_HF}, ${EPOCHS} épocas, lr=${LR}) ==="
HF_HUB_DISABLE_XET=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
training/.venv/bin/python3 training/scripts/train_qlora.py \
  --model "${BASE_HF}" \
  --train-file training/data/train.jsonl \
  --valid-file training/data/valid.jsonl \
  --output-dir "training/outputs/${NAME}-qlora" \
  --epochs "${EPOCHS}" \
  --lr "${LR}" \
  --batch-size 1 \
  --grad-accum 8 \
  --max-length 1536 \
  --step-cooldown-ms 350 \
  --max-gpu-temp 77 \
  --eval-save-steps 60

echo "=== [4/6] Fusionando LoRA en FP16 sobre CPU + smoke test JSON V2 ==="
training/.venv/bin/python3 training/scripts/merge_lora.py \
  --adapter-dir "training/outputs/${NAME}-qlora" \
  --output-dir "training/outputs/${NAME}-fused"

echo "=== [5/6] Exportando GGUF Q4_K_M e instalando en ${INSTALL_GGUF} ==="
./training/scripts/export_gguf.sh \
  --fused-dir "training/outputs/${NAME}-fused" \
  --name "${NAME}" \
  --quant Q4_K_M \
  --install-to "${INSTALL_GGUF}"

echo "=== [6/6] Benchmark Holdout V2 (60 casos, sin gramática forzada) ==="
./venv/bin/python3 training/scripts/evaluate_holdout.py \
  --base-model "${BASE_GGUF}" \
  --ft-model "${INSTALL_GGUF}" \
  --out-json "training/outputs/eval_holdout_${NAME}.json"

echo ""
echo "¡LISTO! Modelo V2 instalado en ${INSTALL_GGUF} y autoseleccionado por Basic Image Editor."
