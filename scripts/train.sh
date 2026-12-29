#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

STAGE="${1:-all}"
MODEL="${MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}"
REASONER_MODEL="${REASONER_MODEL:-${MODEL}}"
INJECTOR_MODEL="${INJECTOR_MODEL:-${MODEL}}"
ROUTER_MODEL="${ROUTER_MODEL:-${MODEL}}"
OPENMM_PARQUET="${OPENMM_PARQUET:-}"
OPENMM_IMAGE_ROOT="${OPENMM_IMAGE_ROOT:-}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"
NUM_EPOCHS="${NUM_EPOCHS:-8}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
PER_DEVICE_TRAIN_BS="${PER_DEVICE_TRAIN_BS:-4}"
PER_DEVICE_EVAL_BS="${PER_DEVICE_EVAL_BS:-4}"

export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-${HOME}/.cache}/huggingface}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

usage() {
  echo "Usage: bash scripts/train.sh {stage1|stage2|stage3|all}" >&2
}

require_value() {
  local name="$1"
  local value="$2"
  if [[ -z "${value}" ]]; then
    echo "ERROR: Set ${name} before running ${STAGE}." >&2
    exit 1
  fi
}

launch() {
  local config="$1"
  shift
  local command=(python main.py)
  if [[ "${USE_ACCELERATE:-0}" == "1" || "${NUM_PROCESSES}" != "1" ]]; then
    command=(
      python -m accelerate.commands.launch
      --config_file configs/zero2.yaml
      --num_processes "${NUM_PROCESSES}"
      main.py
    )
  fi
  "${command[@]}" --cfg-path "${config}" --options "$@"
}

model_options=(
  model.model_name "${REASONER_MODEL}"
  model.injector.model_name "${INJECTOR_MODEL}"
  model.router.model_name "${ROUTER_MODEL}"
)

run_stage1() {
  launch configs/latent_memory/openmm_stage1.yaml \
    "${model_options[@]}" \
    dataset.sft.data_files "[${OPENMM_PARQUET}]" \
    dataset.sft.image_root "${OPENMM_IMAGE_ROOT}" \
    run.mode train \
    run.train_stage1 True \
    run.train_injector False \
    run.train_router False
}

run_stage2() {
  require_value STAGE1_LATENTS_PATH "${STAGE1_LATENTS_PATH:-}"
  if [[ ! -f "${STAGE1_LATENTS_PATH}" ]]; then
    echo "ERROR: Stage 1 latents not found: ${STAGE1_LATENTS_PATH}" >&2
    exit 1
  fi

  launch configs/latent_memory/openmm.yaml \
    "${model_options[@]}" \
    model.load_latents_path "${STAGE1_LATENTS_PATH}" \
    dataset.sft.data_files "[${OPENMM_PARQUET}]" \
    dataset.sft.image_root "${OPENMM_IMAGE_ROOT}" \
    run.mode train \
    run.train_injector True \
    run.train_router False \
    run.train_injector_method sft \
    run.injector.sft.num_train_epochs "${NUM_EPOCHS}"
}

resolve_injector_path() {
  local path="$1"
  if [[ -d "${path}/injector" ]]; then
    path="${path}/injector"
  fi
  if [[ ! -f "${path}/config.json" ]]; then
    echo "ERROR: Injector checkpoint must contain config.json: ${path}" >&2
    exit 1
  fi
  printf '%s\n' "${path}"
}

run_stage3() {
  require_value LOAD_INJECTOR_PATH "${LOAD_INJECTOR_PATH:-}"
  local injector_path
  injector_path="$(resolve_injector_path "${LOAD_INJECTOR_PATH}")"

  launch configs/latent_memory/openmm.yaml \
    "${model_options[@]}" \
    model.load_model_path "${injector_path}" \
    model.router.active True \
    model.router_action_budgets '[4,8,16]' \
    dataset.mode grpo \
    dataset.grpo.data_files "[${OPENMM_PARQUET}]" \
    dataset.grpo.image_root "${OPENMM_IMAGE_ROOT}" \
    run.mode train \
    run.train_injector False \
    run.train_router True \
    run.train_router_method grpo \
    run.router.grpo.num_generations "${NUM_GENERATIONS}" \
    run.router.grpo.per_device_train_batch_size "${PER_DEVICE_TRAIN_BS}" \
    run.router.grpo.per_device_eval_batch_size "${PER_DEVICE_EVAL_BS}" \
    run.router.grpo.eval_strategy no \
    run.router.grpo.load_best_model_at_end False
}

extract_working_dir() {
  python -c '
import re
import sys

matches = re.findall(r"\"log_dir\":\s*\"([^\"]+)\"", open(sys.argv[1], encoding="utf-8").read())
if not matches:
    raise SystemExit(f"log_dir not found in {sys.argv[1]}")
path = matches[-1]
print(path[:-5] if path.endswith("/logs") else path)
' "$1"
}

run_pipeline() {
  local stamp log_root stage1_log stage2_log stage3_log stage1_dir stage2_dir
  local stage1_latents stage2_injector
  stamp="$(date +%Y%m%d-%H%M%S)"
  log_root="${PIPELINE_LOG_DIR:-${PROJECT_DIR}/results/pipeline_logs}"
  mkdir -p "${log_root}"

  stage1_log="${log_root}/stage1_${stamp}.log"
  echo "Stage 1: ${stage1_log}"
  run_stage1 2>&1 | tee "${stage1_log}"
  stage1_dir="$(extract_working_dir "${stage1_log}")"
  stage1_latents="${stage1_dir}/stage1/latents.safetensors"
  [[ -f "${stage1_latents}" ]] || { echo "ERROR: Missing ${stage1_latents}" >&2; exit 2; }

  stage2_log="${log_root}/stage2_${stamp}.log"
  echo "Stage 2: ${stage2_log}"
  STAGE1_LATENTS_PATH="${stage1_latents}" run_stage2 2>&1 | tee "${stage2_log}"
  stage2_dir="$(extract_working_dir "${stage2_log}")"
  stage2_injector="${stage2_dir}/injector"
  [[ -f "${stage2_injector}/config.json" ]] || { echo "ERROR: Missing ${stage2_injector}" >&2; exit 3; }

  stage3_log="${log_root}/stage3_${stamp}.log"
  echo "Stage 3: ${stage3_log}"
  LOAD_INJECTOR_PATH="${stage2_injector}" run_stage3 2>&1 | tee "${stage3_log}"
  echo "Training pipeline complete."
}

case "${STAGE}" in
  -h|--help) usage; exit 0 ;;
  stage1|stage2|stage3|all) ;;
  *) usage; exit 2 ;;
esac

require_value OPENMM_PARQUET "${OPENMM_PARQUET}"
require_value OPENMM_IMAGE_ROOT "${OPENMM_IMAGE_ROOT}"

case "${STAGE}" in
  stage1) run_stage1 ;;
  stage2) run_stage2 ;;
  stage3) run_stage3 ;;
  all) run_pipeline ;;
esac
