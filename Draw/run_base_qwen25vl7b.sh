#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-${HOME}/.cache}/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}}"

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
