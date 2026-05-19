#!/bin/bash

set -euo pipefail

export HF_HOME="${HF_HOME:-/root/storage/mahaoxuan.mhx/cache/huggingface}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

REASONER_MODEL="${REASONER_MODEL:-/root/storage/mahaoxuan.mhx/model/Qwen2.5-VL-3B-Instruct}"
WEAVER_MODEL="${WEAVER_MODEL:-/root/storage/mahaoxuan.mhx/model/Qwen2.5-VL-3B-Instruct}"
TRIGGER_MODEL="${TRIGGER_MODEL:-/root/storage/mahaoxuan.mhx/model/Qwen2.5-VL-3B-Instruct}"
STAGE1_LATENTS_PATH="${STAGE1_LATENTS_PATH:-}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"

DATASET_NAME="openmm"

OPTIONS=(
  model.model_name ${REASONER_MODEL}
  model.weaver.model_name ${WEAVER_MODEL}
  model.trigger.model_name ${TRIGGER_MODEL}
  run.mode train
  run.train_weaver True
  run.train_trigger False
  run.train_weaver_method sft
  run.weaver.sft.num_train_epochs 8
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
