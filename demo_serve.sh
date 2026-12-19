#!/usr/bin/env bash
# Launch GALA-8 on one RTX 5090, directly or in Docker.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${MODEL_DIR:?Please set MODEL_DIR=/path/to/model}"
MODEL_DIR="$(realpath -e "${MODEL_DIR}")"
SERVED_NAME="${SERVED_NAME:-gala-8}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
ENABLE_SPEC="${ENABLE_SPEC:-1}"
VLLM_IMAGE="vllm/vllm-openai:v0.35.0"
PATCH_DIR="${SCRIPT_DIR}/patches/rtx5090"

VLLM_ARGS=(
  serve "${MODEL_DIR}"
  --served-model-name "${SERVED_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --kv-cache-dtype fp8
  --enable-prefix-caching
  --enable-auto-tool-choice
  --tool-call-parser inkling
  --reasoning-parser inkling
)

if [[ "${ENABLE_SPEC}" == "1" ]]; then
  VLLM_ARGS+=(--speculative-config '{"method":"dspark","num_speculative_tokens":7}')
fi

if [[ "${1:-}" == "--docker" ]]; then
  shift
  VLLM_SITE="${VLLM_SITE:-/usr/local/lib/python3.14/dist-packages/vllm}"
  MOUNTS=(
    -v "${MODEL_DIR}:${MODEL_DIR}:ro"
    -v "${PATCH_DIR}/configs.py:${VLLM_SITE}/models/inkling2/configs.py:ro"
    -v "${PATCH_DIR}/model.py:${VLLM_SITE}/models/inkling2/nvidia/model.py:ro"
    -v "${PATCH_DIR}/attention.py:${VLLM_SITE}/models/inkling2/nvidia/attention.py:ro"
    -v "${PATCH_DIR}/attention_sm90.py:${VLLM_SITE}/models/inkling2/nvidia/ops/attention_sm90.py:ro"
    -v "${PATCH_DIR}/dspark.py:${VLLM_SITE}/models/inkling2/nvidia/dspark.py:ro"
    -v "${PATCH_DIR}/sconv_swa_attn.py:${VLLM_SITE}/models/inkling/nvidia/sconv_swa_attn.py:ro"
    -v "${PATCH_DIR}/speculator_config.py:${VLLM_SITE}/models/inkling2/speculator_config.py:ro"
    -v "${PATCH_DIR}/mla_int4_sm120.py:${VLLM_SITE}/models/inkling2/nvidia/ops/mla_int4_sm120.py:ro"
  )
  exec docker run --rm --gpus all --ipc=host --entrypoint vllm \
    -p "${PORT}:${PORT}" \
    "${MOUNTS[@]}" \
    "${VLLM_IMAGE}" \
    "${VLLM_ARGS[@]}" "$@"
fi

# Direct in-container / local Python environment mode
bash "${SCRIPT_DIR}/apply_patches.sh" "rtx5090"
exec vllm "${VLLM_ARGS[@]}" "$@"
