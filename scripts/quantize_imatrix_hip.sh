#!/usr/bin/env bash
# Domain-calibrated imatrix GGUF quantization + Q8_0 KL-divergence audit.
# Supports ROCm HIP (MI300X gfx942) and NVIDIA CUDA builds of llama.cpp.
#
# Examples:
#   bash scripts/quantize_imatrix_hip.sh --backend hip --arch gfx942 \
#       --model-dir outputs/merged_qwen3_4b --calib-file data/calib.txt --out-dir outputs/gguf
#   bash scripts/quantize_imatrix_hip.sh --backend cuda \
#       --model-dir outputs/merged_qwen3_4b --calib-file data/calib.txt --out-dir outputs/gguf

set -euo pipefail

BACKEND="hip"
ARCH="gfx942"
MODEL_DIR=""
CALIB_FILE=""
OUT_DIR="outputs/gguf"
LLAMA_CPP_DIR="llama.cpp"
CTX_SIZE=2048
CHUNKS=100

usage() {
    cat <<'EOF'
Usage: quantize_imatrix_hip.sh [options]
  --backend <hip|cuda>     Accelerator backend for llama.cpp build (default: hip)
  --arch <gfx942|...>      AMDGPU target arch when --backend hip (default: gfx942)
  --model-dir <path>       Merged Hugging Face model directory (required)
  --calib-file <path>      Domain-matched plain-text calibration corpus (required)
  --out-dir <path>         Output directory for GGUF files and CSV (default: outputs/gguf)
  --llama-cpp-dir <path>   Local llama.cpp checkout directory (default: llama.cpp)
  --ctx-size <int>         Context length for imatrix and KLD eval (default: 2048)
  --chunks <int>           Calibration chunks for llama-imatrix (default: 100)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend) BACKEND="$2"; shift 2 ;;
        --arch) ARCH="$2"; shift 2 ;;
        --model-dir) MODEL_DIR="$2"; shift 2 ;;
        --calib-file) CALIB_FILE="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --llama-cpp-dir) LLAMA_CPP_DIR="$2"; shift 2 ;;
        --ctx-size) CTX_SIZE="$2"; shift 2 ;;
        --chunks) CHUNKS="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ -z "${MODEL_DIR}" || -z "${CALIB_FILE}" ]]; then
    echo "Error: --model-dir and --calib-file are required." >&2
    usage
    exit 1
fi

if [[ "${BACKEND}" != "hip" && "${BACKEND}" != "cuda" ]]; then
    echo "Error: --backend must be 'hip' or 'cuda', got '${BACKEND}'." >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"

if [[ ! -d "${LLAMA_CPP_DIR}" ]]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_CPP_DIR}"
fi

BUILD_DIR="${LLAMA_CPP_DIR}/build-${BACKEND}"
CMAKE_FLAGS=(-DGGML_NATIVE=OFF)
if [[ "${BACKEND}" == "hip" ]]; then
    HIP_CXX="$(hipconfig -l)/clang"
    CMAKE_FLAGS+=(
        -DGGML_HIP=ON
        -DAMDGPU_TARGETS="${ARCH}"
        -DCMAKE_C_COMPILER="${HIP_CXX}"
        -DCMAKE_CXX_COMPILER="${HIP_CXX}"
    )
else
    CMAKE_FLAGS+=(-DGGML_CUDA=ON)
fi

cmake -S "${LLAMA_CPP_DIR}" -B "${BUILD_DIR}" "${CMAKE_FLAGS[@]}"
cmake --build "${BUILD_DIR}" --config Release -j "$(nproc)" \
    --target llama-quantize llama-imatrix llama-perplexity

BIN_DIR="${BUILD_DIR}/bin"
F16_GGUF="${OUT_DIR}/model-f16.gguf"
Q8_GGUF="${OUT_DIR}/model-Q8_0.gguf"
Q8_LOGITS="${OUT_DIR}/q8_0.kld"
IMATRIX_DAT="${OUT_DIR}/imatrix.dat"
SUMMARY_CSV="${OUT_DIR}/quant_summary.csv"

python3 "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" "${MODEL_DIR}" \
    --outfile "${F16_GGUF}" --outtype f16

# 1. Build Q8_0 reference model and dump full-vocab baseline logits for KLD.
"${BIN_DIR}/llama-quantize" "${F16_GGUF}" "${Q8_GGUF}" Q8_0
"${BIN_DIR}/llama-perplexity" \
    -m "${Q8_GGUF}" -f "${CALIB_FILE}" -ngl 99 -c "${CTX_SIZE}" \
    --kl-divergence-base "${Q8_LOGITS}" \
    > "${OUT_DIR}/eval-Q8_0.log" 2>&1

# 2. Compute domain-matched importance matrix on F16 weights.
"${BIN_DIR}/llama-imatrix" \
    -m "${F16_GGUF}" -f "${CALIB_FILE}" -o "${IMATRIX_DAT}" \
    -ngl 99 -c "${CTX_SIZE}" --chunks "${CHUNKS}"

echo "quant,size_mb,ppl,kld_mean" > "${SUMMARY_CSV}"

# 3. Quantize Q4_K_M, Q5_K_M, Q6_K with imatrix and measure KLD vs Q8_0.
for QUANT in Q4_K_M Q5_K_M Q6_K; do
    Q_GGUF="${OUT_DIR}/model-${QUANT}.gguf"
    Q_LOG="${OUT_DIR}/eval-${QUANT}.log"

    "${BIN_DIR}/llama-quantize" --imatrix "${IMATRIX_DAT}" "${F16_GGUF}" "${Q_GGUF}" "${QUANT}"
    "${BIN_DIR}/llama-perplexity" \
        -m "${Q_GGUF}" -f "${CALIB_FILE}" -ngl 99 -c "${CTX_SIZE}" \
        --kl-divergence --kl-divergence-base "${Q8_LOGITS}" \
        > "${Q_LOG}" 2>&1

    SIZE_MB="$(du -m "${Q_GGUF}" | awk '{print $1}')"
    PPL="$(grep -Eo 'Final estimate: PPL = [0-9.]+' "${Q_LOG}" | awk '{print $5}' | tail -n 1 || echo 'NA')"
    KLD="$(grep -Eo 'Mean KLD:[[:space:]]+[0-9.eE+-]+' "${Q_LOG}" | awk '{print $3}' | tail -n 1 || echo 'NA')"

    echo "${QUANT},${SIZE_MB},${PPL},${KLD}" >> "${SUMMARY_CSV}"
done

echo "Wrote quantization summary to ${SUMMARY_CSV}"
cat "${SUMMARY_CSV}"
