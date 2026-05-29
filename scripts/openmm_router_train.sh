#!/bin/bash

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"
export HF_HOME="${HF_HOME:-/root/storage/mahaoxuan.mhx/cache/huggingface}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

REASONER_MODEL="${REASONER_MODEL:-/root/storage/mahaoxuan.mhx/model/Qwen2.5-VL-3B-Instruct}"
INJECTOR_MODEL="${INJECTOR_MODEL:-/root/storage/mahaoxuan.mhx/model/Qwen2.5-VL-3B-Instruct}"
ROUTER_MODEL="${ROUTER_MODEL:-/root/storage/mahaoxuan.mhx/model/Qwen2.5-VL-3B-Instruct}"
LOAD_INJECTOR_PATH="${LOAD_INJECTOR_PATH:-}"
STAGE1_LATENTS_PATH="${STAGE1_LATENTS_PATH:-}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
PER_DEVICE_TRAIN_BS="${PER_DEVICE_TRAIN_BS:-4}"
PER_DEVICE_EVAL_BS="${PER_DEVICE_EVAL_BS:-4}"
MAX_STEPS="${MAX_STEPS:-0}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"

if [[ -z "${LOAD_INJECTOR_PATH}" ]]; then
  echo "ERROR: Please set LOAD_INJECTOR_PATH to either:" >&2
  echo "  - the Stage2 run directory (contains ./injector), or" >&2
  echo "  - the Stage2 injector checkpoint directory (.../injector)." >&2
  exit 1
fi

# Accept either:
# - .../vn=... (run dir)  -> .../vn=.../injector
# - .../vn=.../injector    -> as-is
if [[ -d "${LOAD_INJECTOR_PATH}/injector" ]]; then
  LOAD_INJECTOR_PATH="${LOAD_INJECTOR_PATH}/injector"
fi

if [[ ! -d "${LOAD_INJECTOR_PATH}" ]]; then
  echo "ERROR: LOAD_INJECTOR_PATH does not exist: ${LOAD_INJECTOR_PATH}" >&2
  exit 1
fi

if [[ ! -f "${LOAD_INJECTOR_PATH}/config.json" ]]; then
  echo "ERROR: LOAD_INJECTOR_PATH does not look like a HF checkpoint dir (missing config.json): ${LOAD_INJECTOR_PATH}" >&2
  exit 1
fi

OPTIONS=(
  model.model_name ${REASONER_MODEL}
  model.load_model_path ${LOAD_INJECTOR_PATH}
  model.injector.model_name ${INJECTOR_MODEL}
  model.router.model_name ${ROUTER_MODEL}
  model.router.active True
  run.mode train
  run.train_injector False
  run.train_router True
  run.train_router_method grpo
  dataset.mode grpo
  # Stage3 action space: Visual/Reasoning × {4,8,16}
  model.router_action_budgets [4,8,16]
  run.router.grpo.num_generations ${NUM_GENERATIONS}
  run.router.grpo.per_device_train_batch_size ${PER_DEVICE_TRAIN_BS}
  run.router.grpo.per_device_eval_batch_size ${PER_DEVICE_EVAL_BS}
)

if [[ -n "${STAGE1_LATENTS_PATH}" ]]; then
  echo "WARNING: Ignoring STAGE1_LATENTS_PATH for Stage3; LOAD_INJECTOR_PATH already contains Stage2-trained latents." >&2
fi

if [[ "${MAX_STEPS}" != "0" ]]; then
  OPTIONS+=(run.router.grpo.max_steps "${MAX_STEPS}")
  OPTIONS+=(run.router.grpo.save_strategy no)
  OPTIONS+=(run.router.grpo.eval_strategy no)
fi

if [[ "${MAX_SAMPLES}" != "0" ]]; then
  OPTIONS+=(dataset.grpo.max_samples "${MAX_SAMPLES}")
fi

if [[ -n "${EXTRA_OPTIONS:-}" ]]; then
  # Space-separated "k1 v1 k2 v2 ..." appended to --options
  read -r -a _extra <<< "${EXTRA_OPTIONS}"
  OPTIONS+=("${_extra[@]}")
fi

LAUNCH_CMD=(python main.py)
if [[ "${USE_ACCELERATE:-0}" == "1" || "${NUM_PROCESSES}" != "1" ]]; then
  LAUNCH_CMD=(python -m accelerate.commands.launch --config_file=configs/zero2.yaml --num_processes "${NUM_PROCESSES}" main.py)
fi

"${LAUNCH_CMD[@]}" \
  --cfg-path configs/latent_memory/openmm.yaml \
  --options "${OPTIONS[@]}"
