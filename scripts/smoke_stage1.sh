#!/usr/bin/env bash

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-${HOME}/.cache}/huggingface}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL="${MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}"
OPENMM_PARQUET="${OPENMM_PARQUET:-}"
OPENMM_IMAGE_ROOT="${OPENMM_IMAGE_ROOT:-}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"
MAX_STEPS="${MAX_STEPS:-1}"
MAX_SAMPLES="${MAX_SAMPLES:-4}"

if [[ -z "${OPENMM_PARQUET}" || -z "${OPENMM_IMAGE_ROOT}" ]]; then
  echo "ERROR: Set OPENMM_PARQUET and OPENMM_IMAGE_ROOT before training." >&2
  exit 1
fi

LAUNCH_CMD=(python main.py)
if [[ "${USE_ACCELERATE:-0}" == "1" || "${NUM_PROCESSES}" != "1" ]]; then
  LAUNCH_CMD=(python -m accelerate.commands.launch --config_file=configs/zero2.yaml --num_processes "${NUM_PROCESSES}" main.py)
fi

"${LAUNCH_CMD[@]}" \
  --cfg-path configs/latent_memory/openmm_stage1.yaml \
  --options \
  model.model_name "${MODEL}" \
  model.injector.model_name "${MODEL}" \
  model.router.model_name "${MODEL}" \
  dataset.sft.data_files "[${OPENMM_PARQUET}]" \
  dataset.sft.image_root "${OPENMM_IMAGE_ROOT}" \
  dataset.sft.max_samples "${MAX_SAMPLES}" \
  dataset.sft.num_workers 1 \
  run.mode train \
  run.train_stage1 True \
  run.train_injector False \
  run.train_router False \
  run.stage1.train_args.max_steps "${MAX_STEPS}" \
  run.stage1.train_args.num_train_epochs 1 \
  run.stage1.train_args.eval_strategy no \
  run.stage1.train_args.save_strategy no \
  run.stage1.train_args.logging_steps 1 \
  run.stage1.train_args.report_to none
