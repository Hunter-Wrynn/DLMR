#!/usr/bin/env bash
set -euo pipefail

# Run visual forgetting analysis with a locally cached Qwen2.5-VL-7B-Instruct.
#
# If your network is unstable, you can enable your proxy in the shell first (e.g. `proxy_on`)
# and set OFFLINE=0 to allow downloads.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-${HOME}/.cache}/huggingface}"
export HF_HOME
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}" # deprecated but kept for compatibility

OFFLINE="${OFFLINE:-1}"
if [[ "${OFFLINE}" == "1" ]]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi

PYTHON="${PYTHON:-python}"
PARQUET="${OPENMM_PARQUET:-${PARQUET:-}}"
IMAGE_ROOT="${OPENMM_IMAGE_ROOT:-${IMAGE_ROOT:-}}"

ROW_INDEX="${ROW_INDEX:-4184}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
LAST_K_LAYERS="${LAST_K_LAYERS:-4}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
DTYPE="${DTYPE:-bfloat16}"

MODEL_DIR="${MODEL_DIR:-Qwen/Qwen2.5-VL-7B-Instruct}"
MODEL_SNAPSHOT_DIR="${MODEL_SNAPSHOT_DIR:-$HF_HOME/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots}"

if [[ -z "${PARQUET}" || -z "${IMAGE_ROOT}" ]]; then
  echo "ERROR: Set OPENMM_PARQUET and OPENMM_IMAGE_ROOT before running the diagnostic." >&2
  exit 2
fi

if [[ "${OFFLINE}" == "1" && ! -d "${MODEL_DIR}" ]]; then
  echo "ERROR: OFFLINE=1 requires MODEL_DIR to point to a local model directory." >&2
  echo "A cached snapshot may be available under ${MODEL_SNAPSHOT_DIR}." >&2
  exit 2
fi

OUT_DIR="${OUT_DIR:-Paper/Introduction/outputs/visual_forgetting_case_${ROW_INDEX}_qwen25vl7b_local_gen${MAX_NEW_TOKENS}}"

exec "$PYTHON" Paper/Introduction/visual_forgetting.py \
  --parquet "$PARQUET" \
  --image-root "$IMAGE_ROOT" \
  --row-index "$ROW_INDEX" \
  --model "$MODEL_DIR" \
  --out-dir "$OUT_DIR" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --last-k-layers "$LAST_K_LAYERS" \
  --normalize-01 \
  --device-map "$DEVICE_MAP" \
  --dtype "$DTYPE" \
  ${EXTRA_ARGS:-}
