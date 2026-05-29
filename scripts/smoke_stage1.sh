#!/bin/bash

set -euo pipefail

export HF_HOME="${HF_HOME:-/root/storage/mahaoxuan.mhx/cache/huggingface}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL="${MODEL:-/root/storage/mahaoxuan.mhx/model/Qwen2.5-VL-3B-Instruct}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"
MAX_STEPS="${MAX_STEPS:-1}"
MAX_SAMPLES="${MAX_SAMPLES:-4}"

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
