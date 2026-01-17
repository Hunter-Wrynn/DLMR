#!/bin/bash

set -euo pipefail
##
export HF_HOME=/data/xyc/mhx/rtbench/eval/ACL2026/.cache/huggingface
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export LD_LIBRARY_PATH=/home/xiaoyicheng/miniconda3/envs/vilma/lib

REASONER_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
WEAVER_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
TRIGGER_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_LOAD_MODEL_PATH="/data/xyc/mhx/rtbench/eval/ACL2026/MemGen/results/train/openmm/Qwen2.5-VL-3B-Instruct/pn=1_pl=8_in=5_il=8_20260114-202933/weaver"
LOAD_WEAVER_PATH="${LOAD_WEAVER_PATH:-null}"

python -m accelerate.commands.launch \
  --config_file=configs/zero2.yaml \
  --num_processes 8 \
  main.py \
  --cfg-path configs/latent_memory/openmm.yaml \
  --options \
  model.model_name ${REASONER_MODEL} \
  model.load_model_path ${LOAD_WEAVER_PATH} \
  model.weaver.model_name ${WEAVER_MODEL} \
  model.trigger.model_name ${TRIGGER_MODEL} \
  model.trigger.active True \
  run.mode train \
  run.train_weaver False \
  run.train_trigger True \
  run.train_trigger_method grpo \
  dataset.mode grpo \
  run.trigger.grpo.num_generations 4 \
  run.trigger.grpo.per_device_train_batch_size 4 \
  run.trigger.grpo.per_device_eval_batch_size 4
