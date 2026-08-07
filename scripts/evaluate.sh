#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

TARGET="${1:-dlmr}"
MODEL="${MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}"
MATHVISTA_PARQUET="${MATHVISTA_PARQUET:-}"
LOAD_MODEL_PATH="${LOAD_MODEL_PATH:-}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"

export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-${HOME}/.cache}/huggingface}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

usage() {
  echo "Usage: bash scripts/evaluate.sh {dlmr|baseline}" >&2
}

case "${TARGET}" in
  -h|--help)
    usage
    exit 0
    ;;
  dlmr)
    if [[ -z "${LOAD_MODEL_PATH}" ]]; then
      echo "ERROR: Set LOAD_MODEL_PATH to a DLMR checkpoint directory." >&2
      exit 1
    fi
    config="configs/latent_memory/eval/mathvista_mini.yaml"
    checkpoint_options=(model.load_model_path "${LOAD_MODEL_PATH}")
    ;;
  baseline)
    config="configs/latent_memory/eval/mathvista_mini_qwen_vl3b_instruct_baseline.yaml"
    checkpoint_options=()
    ;;
  *)
    usage
    exit 2
    ;;
esac

if [[ -z "${MATHVISTA_PARQUET}" ]]; then
  echo "ERROR: Set MATHVISTA_PARQUET to the MathVista testmini parquet file." >&2
  exit 1
fi

command=(python main.py)
if [[ "${USE_ACCELERATE:-0}" == "1" || "${NUM_PROCESSES}" != "1" ]]; then
  command=(
    python -m accelerate.commands.launch
    --config_file configs/zero2.yaml
    --num_processes "${NUM_PROCESSES}"
    main.py
  )
fi

"${command[@]}" \
  --cfg-path "${config}" \
  --options \
  model.model_name "${MODEL}" \
  model.injector.model_name "${MODEL}" \
  model.router.model_name "${MODEL}" \
  dataset.sft.data_files "[${MATHVISTA_PARQUET}]" \
  run.mode evaluate \
  "${checkpoint_options[@]}"
