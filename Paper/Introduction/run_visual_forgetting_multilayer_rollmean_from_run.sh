#!/usr/bin/env bash
set -euo pipefail

# Compute visual-forgetting curves for multiple last-k-layer settings from an existing run.
#
# Example:
#   FROM_RUN=Paper/Introduction/outputs/visual_forgetting_case_4184_qwen25vl7b_local_gen2048 \
#   bash Paper/Introduction/run_visual_forgetting_multilayer_rollmean_from_run.sh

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
FROM_RUN="${FROM_RUN:-$REPO_ROOT/Paper/Introduction/outputs/visual_forgetting_case_4184_qwen25vl7b_local_gen2048}"
OUT_DIR="${OUT_DIR:-$FROM_RUN/multi_layers}"
KS="${KS:-1,4,8,16}"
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
  echo "ERROR: Local model directory not found. Set MODEL_DIR or set OFFLINE=0." >&2
  exit 2
fi

exec "$PYTHON" "$REPO_ROOT/Paper/Introduction/visual_forgetting_multi_layers.py" \
  --from-run "$FROM_RUN" \
  --out-dir "$OUT_DIR" \
  --ks "$KS" \
  --model "$MODEL_DIR" \
  --device-map "$DEVICE_MAP" \
  --dtype "$DTYPE" \
  --use-cache \
  ${EXTRA_ARGS:-}

