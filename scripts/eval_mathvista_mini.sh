#!/bin/bash

set -euo pipefail

export HF_HOME="${HF_HOME:-/root/storage/mahaoxuan.mhx/cache/huggingface}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"

export LOAD_MODEL_PATH="${LOAD_MODEL_PATH:-}"

if [[ -z "${LOAD_MODEL_PATH}" ]]; then
  echo "ERROR: Please set LOAD_MODEL_PATH to a DLMR checkpoint directory." >&2
  exit 1
fi

LAUNCH_CMD=(python main.py)
if [[ "${USE_ACCELERATE:-0}" == "1" || "${NUM_PROCESSES}" != "1" ]]; then
  LAUNCH_CMD=(python -m accelerate.commands.launch --config_file=configs/zero2.yaml --num_processes "${NUM_PROCESSES}" main.py)
fi

"${LAUNCH_CMD[@]}" \
  --cfg-path configs/latent_memory/eval/mathvista_mini.yaml \
  --options \
  model.load_model_path ${LOAD_MODEL_PATH} \
  run.mode evaluate
