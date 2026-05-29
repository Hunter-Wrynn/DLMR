#!/bin/bash

set -euo pipefail

export HF_HOME="${HF_HOME:-/root/storage/mahaoxuan.mhx/cache/huggingface}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

REASONER_MODEL="${REASONER_MODEL:-/root/storage/mahaoxuan.mhx/model/Qwen2.5-VL-3B-Instruct}"
INJECTOR_MODEL="${INJECTOR_MODEL:-/root/storage/mahaoxuan.mhx/model/Qwen2.5-VL-3B-Instruct}"
ROUTER_MODEL="${ROUTER_MODEL:-/root/storage/mahaoxuan.mhx/model/Qwen2.5-VL-3B-Instruct}"
STAGE1_LATENTS_PATH="${STAGE1_LATENTS_PATH:-}"
LOAD_INJECTOR_PATH="${LOAD_INJECTOR_PATH:-}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
PER_DEVICE_TRAIN_BS="${PER_DEVICE_TRAIN_BS:-4}"
PER_DEVICE_EVAL_BS="${PER_DEVICE_EVAL_BS:-4}"
MAX_STEPS="${MAX_STEPS:-0}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"

OPTIONS=(
  model.model_name ${REASONER_MODEL}
  model.injector.model_name ${INJECTOR_MODEL}
  model.router.model_name ${ROUTER_MODEL}
  model.router.active False
  run.mode train
  run.train_injector True
  run.train_router False
  run.train_injector_method grpo
  dataset.mode grpo
  run.injector.grpo.num_generations ${NUM_GENERATIONS}
  run.injector.grpo.per_device_train_batch_size ${PER_DEVICE_TRAIN_BS}
  run.injector.grpo.per_device_eval_batch_size ${PER_DEVICE_EVAL_BS}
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
