#!/usr/bin/env bash
set -euo pipefail

# Run visual forgetting analysis with a locally cached Qwen2.5-VL-7B-Instruct.
#
# If your network is unstable, you can enable your proxy in the shell first (e.g. `proxy_on`)
# and set OFFLINE=0 to allow downloads.

HF_HOME="${HF_HOME:-/root/storage/mahaoxuan.mhx/cache/huggingface}"
export HF_HOME
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}" # deprecated but kept for compatibility

OFFLINE="${OFFLINE:-1}"
if [[ "${OFFLINE}" == "1" ]]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi

PYTHON="${PYTHON:-python}"
PARQUET="${PARQUET:-/root/storage/mahaoxuan.mhx/dataset/Openmm/parquet/WeMath.parquet}"
IMAGE_ROOT="${IMAGE_ROOT:-/root/storage/mahaoxuan.mhx/dataset/Openmm/image_zip}"

ROW_INDEX="${ROW_INDEX:-4184}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
LAST_K_LAYERS="${LAST_K_LAYERS:-4}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
DTYPE="${DTYPE:-bfloat16}"

MODEL_DIR="${MODEL_DIR:-/root/storage/mahaoxuan.mhx/model/Qwen2.5-VL-7B-Instruct}"
MODEL_SNAPSHOT_DIR="${MODEL_SNAPSHOT_DIR:-$HF_HOME/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots}"
if [[ -z "${MODEL_DIR:-}" ]]; then
  if [[ -d "$MODEL_SNAPSHOT_DIR" ]]; then
    MODEL_DIR="$(ls -1d "$MODEL_SNAPSHOT_DIR"/* 2>/dev/null | head -n 1 || true)"
  else
    MODEL_DIR=""
  fi
fi

if [[ -z "$MODEL_DIR" || ! -d "$MODEL_DIR" ]]; then
  echo "ERROR: Local model directory not found." >&2
  echo "Tried MODEL_DIR='$MODEL_DIR'" >&2
  echo "You can set MODEL_DIR to a local snapshot path, e.g.:" >&2
  echo "  export MODEL_DIR=\"$MODEL_SNAPSHOT_DIR/<snapshot_hash>\"" >&2
  echo "Or set OFFLINE=0 to allow downloading from HuggingFace." >&2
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
