#!/bin/bash

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"
export HF_HOME=/data/xyc/mhx/rtbench/eval/ACL2026/.cache/huggingface
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export LD_LIBRARY_PATH=/home/xiaoyicheng/miniconda3/envs/vilma/lib

REASONER_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
WEAVER_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
TRIGGER_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
LOAD_WEAVER_PATH="${LOAD_WEAVER_PATH:-/data/xyc/mhx/rtbench/eval/ACL2026/MemGen/results/train/openmm/Qwen2.5-VL-3B-Instruct/pn=1_pl=8_in=5_il=16_20260120-175511}"
STAGE1_LATENTS_PATH="${STAGE1_LATENTS_PATH:-}"
NUM_PROCESSES="${NUM_PROCESSES:-8}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
PER_DEVICE_TRAIN_BS="${PER_DEVICE_TRAIN_BS:-4}"
PER_DEVICE_EVAL_BS="${PER_DEVICE_EVAL_BS:-4}"
MAX_STEPS="${MAX_STEPS:-0}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"

if [[ -z "${LOAD_WEAVER_PATH}" ]]; then
  echo "ERROR: Please set LOAD_WEAVER_PATH to either:" >&2
  echo "  - the Stage2 run directory (contains ./weaver), or" >&2
  echo "  - the Stage2 weaver checkpoint directory (.../weaver)." >&2
  exit 1
fi

# Accept either:
# - .../pn=... (run dir)  -> .../pn=.../weaver
# - .../pn=.../weaver    -> as-is
if [[ -d "${LOAD_WEAVER_PATH}/weaver" ]]; then
  LOAD_WEAVER_PATH="${LOAD_WEAVER_PATH}/weaver"
fi

if [[ ! -d "${LOAD_WEAVER_PATH}" ]]; then
  echo "ERROR: LOAD_WEAVER_PATH does not exist: ${LOAD_WEAVER_PATH}" >&2
  exit 1
fi

if [[ ! -f "${LOAD_WEAVER_PATH}/config.json" ]]; then
  echo "ERROR: LOAD_WEAVER_PATH does not look like a HF checkpoint dir (missing config.json): ${LOAD_WEAVER_PATH}" >&2
  exit 1
fi

OPTIONS=(
  model.model_name ${REASONER_MODEL}
  model.load_model_path ${LOAD_WEAVER_PATH}
  model.weaver.model_name ${WEAVER_MODEL}
  model.trigger.model_name ${TRIGGER_MODEL}
  model.trigger.active True
  run.mode train
  run.train_weaver False
  run.train_trigger True
  run.train_trigger_method grpo
  dataset.mode grpo
  # Stage3 action space: Visual/Reasoning × {4,8,16}
  model.trigger_action_budgets [4,8,16]
  run.trigger.grpo.num_generations ${NUM_GENERATIONS}
  run.trigger.grpo.per_device_train_batch_size ${PER_DEVICE_TRAIN_BS}
  run.trigger.grpo.per_device_eval_batch_size ${PER_DEVICE_EVAL_BS}
)

if [[ -n "${STAGE1_LATENTS_PATH}" ]]; then
  OPTIONS+=(model.load_latents_path "${STAGE1_LATENTS_PATH}")
fi

if [[ "${MAX_STEPS}" != "0" ]]; then
  OPTIONS+=(run.trigger.grpo.max_steps "${MAX_STEPS}")
  OPTIONS+=(run.trigger.grpo.save_strategy no)
  OPTIONS+=(run.trigger.grpo.eval_strategy no)
fi

if [[ "${MAX_SAMPLES}" != "0" ]]; then
  OPTIONS+=(dataset.grpo.max_samples "${MAX_SAMPLES}")
fi

python -m accelerate.commands.launch \
  --config_file=configs/zero2.yaml \
  --num_processes "${NUM_PROCESSES}" \
  main.py \
  --cfg-path configs/latent_memory/openmm.yaml \
  --options "${OPTIONS[@]}"
