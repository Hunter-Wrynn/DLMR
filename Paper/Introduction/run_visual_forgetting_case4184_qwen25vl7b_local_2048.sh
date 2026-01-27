#!/usr/bin/env bash
set -euo pipefail

# Run visual forgetting analysis (normalized rolling mean + max head curve)
# for WeMath case row_index=4184 using a locally cached Qwen2.5-VL-7B-Instruct.
#
# Usage:
#   bash Paper/Introduction/run_visual_forgetting_case4184_qwen25vl7b_local_2048.sh
#
# Optional overrides:
#   HF_HOME=/path/to/hf_cache OFFLINE=0 MODEL_DIR=/path/to/snapshot bash ...
#   ROW_INDEX=... MAX_NEW_TOKENS=... MIN_NEW_TOKENS=... OUT_DIR=... bash ...

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

HF_HOME="${HF_HOME:-/data/xyc/mhx/rtbench/eval/ACL2026/.cache/huggingface}"
export HF_HOME
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}" # deprecated but kept for compatibility

OFFLINE="${OFFLINE:-1}"
if [[ "${OFFLINE}" == "1" ]]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi

PYTHON="${PYTHON:-/home/xiaoyicheng/miniconda3/envs/vilma/bin/python}"
PARQUET="${PARQUET:-/data/xyc/mhx/rtbench/eval/ACL2026/ViLMA/data/Openmm/parquet/WeMath.parquet}"
IMAGE_ROOT="${IMAGE_ROOT:-/data/xyc/mhx/rtbench/eval/ACL2026/ViLMA/data/Openmm/image_zip}"

ROW_INDEX="${ROW_INDEX:-4184}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
MIN_NEW_TOKENS="${MIN_NEW_TOKENS:-2048}"
LAST_K_LAYERS="${LAST_K_LAYERS:-4}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
DTYPE="${DTYPE:-bfloat16}"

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
  echo "Set MODEL_DIR to a local snapshot path, e.g.:" >&2
  echo "  export MODEL_DIR=\"$MODEL_SNAPSHOT_DIR/<snapshot_hash>\"" >&2
  echo "Or set OFFLINE=0 to allow downloading from HuggingFace." >&2
  exit 2
fi

OUT_DIR="${OUT_DIR:-$REPO_ROOT/Paper/Introduction/outputs/visual_forgetting_case_${ROW_INDEX}_qwen25vl7b_local_gen${MAX_NEW_TOKENS}_min${MIN_NEW_TOKENS}_sample}"

exec "$PYTHON" "$REPO_ROOT/Paper/Introduction/visual_forgetting.py" \
  --parquet "$PARQUET" \
  --image-root "$IMAGE_ROOT" \
  --row-index "$ROW_INDEX" \
  --model "$MODEL_DIR" \
  --out-dir "$OUT_DIR" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --min-new-tokens "$MIN_NEW_TOKENS" \
  --last-k-layers "$LAST_K_LAYERS" \
  --normalize-01 \
  --do-sample \
  --temperature 0.7 \
  --top-p 0.9 \
  --device-map "$DEVICE_MAP" \
  --dtype "$DTYPE" \
  ${EXTRA_ARGS:-}

