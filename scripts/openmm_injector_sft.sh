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
NUM_PROCESSES="${NUM_PROCESSES:-1}"
NUM_EPOCHS="${NUM_EPOCHS:-8}"

if [[ -z "${OPENMM_PARQUET}" || -z "${OPENMM_IMAGE_ROOT}" ]]; then
  echo "ERROR: Set OPENMM_PARQUET and OPENMM_IMAGE_ROOT before training." >&2
  exit 1
fi

OPTIONS=(
  model.model_name "${REASONER_MODEL}"
  model.injector.model_name "${INJECTOR_MODEL}"
  model.router.model_name "${ROUTER_MODEL}"
  dataset.sft.data_files "[${OPENMM_PARQUET}]"
  dataset.sft.image_root "${OPENMM_IMAGE_ROOT}"
  run.mode train
  run.train_injector True
  run.train_router False
  run.train_injector_method sft
  run.injector.sft.num_train_epochs "${NUM_EPOCHS}"
)

if [[ -n "${STAGE1_LATENTS_PATH}" ]]; then
  OPTIONS+=(model.load_latents_path "${STAGE1_LATENTS_PATH}")
fi

LAUNCH_CMD=(python main.py)
if [[ "${USE_ACCELERATE:-0}" == "1" || "${NUM_PROCESSES}" != "1" ]]; then
  LAUNCH_CMD=(python -m accelerate.commands.launch --config_file=configs/zero2.yaml --num_processes "${NUM_PROCESSES}" main.py)
fi

"${LAUNCH_CMD[@]}" \
  --cfg-path configs/latent_memory/openmm.yaml \
  --options "${OPTIONS[@]}"
