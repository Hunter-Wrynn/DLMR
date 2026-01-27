#!/bin/bash

set -euo pipefail

export HF_HOME=/data/xyc/mhx/rtbench/eval/ACL2026/.cache/huggingface
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export LD_LIBRARY_PATH=/home/xiaoyicheng/miniconda3/envs/vilma/lib

REASONER_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
WEAVER_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
TRIGGER_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
STAGE1_LATENTS_PATH="${STAGE1_LATENTS_PATH:-}"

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

python -m accelerate.commands.launch \
  --config_file=configs/zero2.yaml \
  --num_processes 8 \
  main.py \
  --cfg-path configs/latent_memory/openmm.yaml \
  --options "${OPTIONS[@]}"
