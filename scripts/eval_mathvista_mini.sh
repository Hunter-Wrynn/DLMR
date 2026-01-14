#!/bin/bash

set -euo pipefail

export HF_HOME=/data/xyc/mhx/rtbench/eval/ACL2026/.cache/huggingface
export CUDA_VISIBLE_DEVICES=0,1,2,3
export LD_LIBRARY_PATH=/home/xiaoyicheng/miniconda3/envs/vilma/lib

DEFAULT_LOAD_MODEL_PATH="/data/xyc/mhx/rtbench/eval/ACL2026/MemGen/results/train/openmm/Qwen2.5-VL-3B-Instruct/pn=1_pl=8_in=5_il=8_20260114-202933/weaver"
export LOAD_MODEL_PATH="${LOAD_MODEL_PATH:-$DEFAULT_LOAD_MODEL_PATH}"

python -m accelerate.commands.launch \
  --config_file=configs/zero2.yaml \
  --num_processes 4 \
  main.py \
  --cfg-path configs/latent_memory/eval/mathvista_mini.yaml \
  --options \
  model.load_model_path ${LOAD_MODEL_PATH} \
  run.mode evaluate
