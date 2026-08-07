#!/usr/bin/env bash

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-${HOME}/.cache}/huggingface}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODEL="${MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}"
MATHVISTA_PARQUET="${MATHVISTA_PARQUET:-}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"

export LOAD_MODEL_PATH="${LOAD_MODEL_PATH:-}"

if [[ -z "${LOAD_MODEL_PATH}" ]]; then
  echo "ERROR: Please set LOAD_MODEL_PATH to a DLMR checkpoint directory." >&2
  exit 1
fi

if [[ -z "${MATHVISTA_PARQUET}" ]]; then
  echo "ERROR: Set MATHVISTA_PARQUET to the MathVista testmini parquet file." >&2
  exit 1
fi

LAUNCH_CMD=(python main.py)
if [[ "${USE_ACCELERATE:-0}" == "1" || "${NUM_PROCESSES}" != "1" ]]; then
  LAUNCH_CMD=(python -m accelerate.commands.launch --config_file=configs/zero2.yaml --num_processes "${NUM_PROCESSES}" main.py)
fi

"${LAUNCH_CMD[@]}" \
  --cfg-path configs/latent_memory/eval/mathvista_mini.yaml \
  --options \
  model.model_name "${MODEL}" \
  model.injector.model_name "${MODEL}" \
  model.router.model_name "${MODEL}" \
  model.load_model_path "${LOAD_MODEL_PATH}" \
  dataset.sft.data_files "[${MATHVISTA_PARQUET}]" \
  run.mode evaluate
