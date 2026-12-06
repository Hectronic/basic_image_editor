#!/usr/bin/env bash
# Exporta un modelo Hugging Face fusionado FP16 a GGUF (F16 + cuantización Q4_K_M),
# lo instala en models/ para Basic Image Editor y genera un Modelfile opcional para Ollama.
#
# 100 % autocontenido dentro del repositorio (usa training/.venv y training/.tools/llama.cpp).
#
# Uso:
#   ./training/scripts/export_gguf.sh \
#       --fused-dir training/outputs/photo-assistant-0.5b-fused \
#       --name photo-assistant-0.5b \
#       --quant Q4_K_M \
#       --install-to models/qwen2.5-0.5b-photo-v1.gguf

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

FUSED_DIR="training/outputs/photo-assistant-0.5b-fused"
NAME="photo-assistant-0.5b"
QUANT="Q4_K_M"
INSTALL_TO="models/qwen2.5-0.5b-photo-v1.gguf"
OUT_DIR="training/outputs"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --fused-dir) FUSED_DIR="$2"; shift 2 ;;
        --name) NAME="$2"; shift 2 ;;
        --quant) QUANT="$2"; shift 2 ;;
        --install-to) INSTALL_TO="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        *) echo "Argumento desconocido: $1" >&2; exit 1 ;;
    esac
done

PYTHON_BIN="${REPO_ROOT}/training/.venv/bin/python3"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    PYTHON_BIN="${REPO_ROOT}/venv/bin/python3"
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
    PYTHON_BIN="$(command -v python3)"
fi

CMAKE_BIN="${REPO_ROOT}/training/.venv/bin/cmake"
if [[ ! -x "${CMAKE_BIN}" ]]; then
    CMAKE_BIN="$(command -v cmake || true)"
fi
if [[ -z "${CMAKE_BIN}" ]]; then
    echo "ERROR: No se encontró cmake (instala training/requirements.txt en training/.venv o cmake del sistema)." >&2
    exit 1
fi

LLAMA_DIR="${REPO_ROOT}/training/.tools/llama.cpp"
QUANTIZE_BIN="${LLAMA_DIR}/build/bin/llama-quantize"

mkdir -p "${REPO_ROOT}/training/.tools" "${OUT_DIR}"

if [[ ! -d "${LLAMA_DIR}" ]]; then
    echo "[GGUF] Clonando llama.cpp (shallow) en ${LLAMA_DIR}..."
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
fi

if [[ ! -x "${QUANTIZE_BIN}" ]]; then
    echo "[GGUF] Compilando llama-quantize con ${CMAKE_BIN}..."
    "${CMAKE_BIN}" -S "${LLAMA_DIR}" -B "${LLAMA_DIR}/build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_SERVER=OFF \
        -DLLAMA_CURL=OFF
    "${CMAKE_BIN}" --build "${LLAMA_DIR}/build" --target llama-quantize -j"$(nproc)"
fi

QUANT_LOWER="$(echo "${QUANT}" | tr '[:upper:]' '[:lower:]')"
F16_GGUF="${OUT_DIR}/${NAME}-f16.gguf"
QUANT_GGUF="${OUT_DIR}/${NAME}-${QUANT_LOWER}.gguf"

echo "[GGUF] Convirtiendo ${FUSED_DIR} -> ${F16_GGUF} (F16)..."
"${PYTHON_BIN}" "${LLAMA_DIR}/convert_hf_to_gguf.py" "${FUSED_DIR}" \
    --outtype f16 \
    --outfile "${F16_GGUF}"

echo "[GGUF] Cuantizando ${F16_GGUF} -> ${QUANT_GGUF} (${QUANT})..."
"${QUANTIZE_BIN}" "${F16_GGUF}" "${QUANT_GGUF}" "${QUANT}"

if [[ -n "${INSTALL_TO}" ]]; then
    mkdir -p "$(dirname "${INSTALL_TO}")"
    cp -f "${QUANT_GGUF}" "${INSTALL_TO}"
    echo "[GGUF] Instalado para Basic Image Editor en: ${INSTALL_TO}"
fi

# Generar Modelfile opcional para Ollama
MODELFILE_OUT="${OUT_DIR}/Modelfile"
TEMPLATE="${REPO_ROOT}/training/ollama/Modelfile.template"
if [[ -f "${TEMPLATE}" ]]; then
    ABS_QUANT_GGUF="$(cd "$(dirname "${QUANT_GGUF}")" && pwd)/$(basename "${QUANT_GGUF}")"
    sed "s|__GGUF_PATH__|${ABS_QUANT_GGUF}|g" "${TEMPLATE}" > "${MODELFILE_OUT}"
    echo "[Ollama] Modelfile generado en: ${MODELFILE_OUT}"
fi

echo ""
echo "=== EXPORTACIÓN GGUF COMPLETADA ==="
ls -lh "${F16_GGUF}" "${QUANT_GGUF}" "${INSTALL_TO}"
