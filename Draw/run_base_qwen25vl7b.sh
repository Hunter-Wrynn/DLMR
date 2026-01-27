#!/bin/bash
set -euo pipefail

export HF_HOME=/data/xyc/mhx/rtbench/eval/ACL2026/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME

# Optional: if the network times out, enable proxy in your shell before running:
# proxy_on

MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
IMAGE="${IMAGE:-}"
QUESTION="${QUESTION:-}"
OUTDIR="${OUTDIR:-Draw/out_base_qwen25vl7b}"

if [[ -z "${IMAGE}" || -z "${QUESTION}" ]]; then
  echo "Usage: IMAGE=/path/to.jpg QUESTION='...' bash Draw/run_base_qwen25vl7b.sh" >&2
  exit 1
fi

python Draw/visual_forgetting_base.py \
  --model "${MODEL}" \
  --image "${IMAGE}" \
  --question "${QUESTION}" \
  --attn-impl eager \
  --outdir "${OUTDIR}"

