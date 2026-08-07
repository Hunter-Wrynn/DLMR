#!/usr/bin/env bash

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-${HOME}/.cache}/huggingface}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL="${MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}"
REASONER_MODEL="${REASONER_MODEL:-${MODEL}}"
INJECTOR_MODEL="${INJECTOR_MODEL:-${MODEL}}"
ROUTER_MODEL="${ROUTER_MODEL:-${MODEL}}"
OPENMM_PARQUET="${OPENMM_PARQUET:-}"
OPENMM_IMAGE_ROOT="${OPENMM_IMAGE_ROOT:-}"
STAGE1_LATENTS_PATH="${STAGE1_LATENTS_PATH:-}"
LOAD_INJECTOR_PATH="${LOAD_INJECTOR_PATH:-}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
PER_DEVICE_TRAIN_BS="${PER_DEVICE_TRAIN_BS:-4}"
PER_DEVICE_EVAL_BS="${PER_DEVICE_EVAL_BS:-4}"
MAX_STEPS="${MAX_STEPS:-0}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"

if [[ -z "${OPENMM_PARQUET}" || -z "${OPENMM_IMAGE_ROOT}" ]]; then
  echo "ERROR: Set OPENMM_PARQUET and OPENMM_IMAGE_ROOT before training." >&2
  exit 1
fi

OPTIONS=(
  model.model_name "${REASONER_MODEL}"
  model.injector.model_name "${INJECTOR_MODEL}"
  model.router.model_name "${ROUTER_MODEL}"
  model.router.active False
  dataset.grpo.data_files "[${OPENMM_PARQUET}]"
  dataset.grpo.image_root "${OPENMM_IMAGE_ROOT}"
  run.mode train
  run.train_injector True
  run.train_router False
  run.train_injector_method grpo
  dataset.mode grpo
  run.injector.grpo.num_generations "${NUM_GENERATIONS}"
  run.injector.grpo.per_device_train_batch_size "${PER_DEVICE_TRAIN_BS}"
  run.injector.grpo.per_device_eval_batch_size "${PER_DEVICE_EVAL_BS}"
)

if [[ -n "${STAGE1_LATENTS_PATH}" ]]; then
  OPTIONS+=(model.load_latents_path "${STAGE1_LATENTS_PATH}")
fi

if [[ -n "${LOAD_INJECTOR_PATH}" ]]; then
  if [[ -d "${LOAD_INJECTOR_PATH}/injector" ]]; then
    LOAD_INJECTOR_PATH="${LOAD_INJECTOR_PATH}/injector"
  fi
  OPTIONS+=(model.load_model_path "${LOAD_INJECTOR_PATH}")
fi

if [[ "${MAX_STEPS}" != "0" ]]; then
  OPTIONS+=(run.injector.grpo.max_steps "${MAX_STEPS}")
  OPTIONS+=(run.injector.grpo.save_strategy no)
  OPTIONS+=(run.injector.grpo.eval_strategy no)
fi

if [[ "${MAX_SAMPLES}" != "0" ]]; then
  OPTIONS+=(dataset.grpo.max_samples "${MAX_SAMPLES}")
fi

LAUNCH_CMD=(python main.py)
if [[ "${USE_ACCELERATE:-0}" == "1" || "${NUM_PROCESSES}" != "1" ]]; then
  LAUNCH_CMD=(python -m accelerate.commands.launch --config_file=configs/zero2.yaml --num_processes "${NUM_PROCESSES}" main.py)
fi

"${LAUNCH_CMD[@]}" \
  --cfg-path configs/latent_memory/openmm.yaml \
  --options "${OPTIONS[@]}"
