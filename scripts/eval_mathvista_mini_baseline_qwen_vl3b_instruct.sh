#!/bin/bash

set -euo pipefail

export HF_HOME=/data/xyc/mhx/rtbench/eval/ACL2026/.cache/huggingface
export CUDA_VISIBLE_DEVICES=0,1,2,3
export LD_LIBRARY_PATH=/home/xiaoyicheng/miniconda3/envs/vilma/lib

python -m accelerate.commands.launch \
  --config_file=configs/zero2.yaml \
  --num_processes 4 \
  main.py \
  --cfg-path configs/latent_memory/eval/mathvista_mini_qwen_vl3b_instruct_baseline.yaml \
  --options \
  run.mode evaluate
