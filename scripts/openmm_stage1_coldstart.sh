#!/bin/bash

set -euo pipefail

export HF_HOME=/data/xyc/mhx/rtbench/eval/ACL2026/.cache/huggingface
export CUDA_VISIBLE_DEVICES=0,1,2,3
export LD_LIBRARY_PATH=/home/xiaoyicheng/miniconda3/envs/vilma/lib

MODEL="Qwen/Qwen2.5-VL-3B-Instruct"

python -m accelerate.commands.launch \
  --config_file=configs/zero2.yaml \
  --num_processes 4 \
  main.py \
  --cfg-path configs/latent_memory/openmm_stage1.yaml \
  --options \
  model.model_name ${MODEL} \
  model.weaver.model_name ${MODEL} \
  model.trigger.model_name ${MODEL} \
  run.mode train \
  run.train_stage1 True \
  run.train_weaver False \
  run.train_trigger False

