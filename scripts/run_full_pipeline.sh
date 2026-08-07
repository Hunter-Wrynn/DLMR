#!/usr/bin/env bash
# Chain Stage1 (cold-start) -> Stage2 (injector SFT) -> Stage3 (router GRPO).
# Each stage's working_dir is extracted from its own stdout and fed to the next.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-${HOME}/.cache}/huggingface}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL="${MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}"
OPENMM_PARQUET="${OPENMM_PARQUET:-}"
OPENMM_IMAGE_ROOT="${OPENMM_IMAGE_ROOT:-}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"

if [[ -z "${OPENMM_PARQUET}" || -z "${OPENMM_IMAGE_ROOT}" ]]; then
  echo "ERROR: Set OPENMM_PARQUET and OPENMM_IMAGE_ROOT before training." >&2
  exit 1
fi

LOG_ROOT="${PROJECT_DIR}/results/pipeline_logs"
mkdir -p "${LOG_ROOT}"
STAMP=$(date +%Y%m%d-%H%M%S)
PIPE_LOG="${LOG_ROOT}/pipeline_${STAMP}.log"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "${PIPE_LOG}"; }

# Pull the *last* "log_dir": "..." line out of the run banner; tolerate trailing /logs.
get_workdir() {
  python - "$1" <<'PY'
import json, re, sys
text = open(sys.argv[1]).read()
m = re.findall(r'"log_dir":\s*"([^"]+)"', text)
if not m:
    sys.exit("log_dir not found in " + sys.argv[1])
p = m[-1]
print(p[:-5] if p.endswith("/logs") else p)
PY
}

log "Pipeline ${STAMP} starting | model=${MODEL} | num_processes=${NUM_PROCESSES}"

# ===== Stage 1 =====
S1_LOG="${LOG_ROOT}/stage1_${STAMP}.log"
log "Stage 1 (cold-start) -> ${S1_LOG}"
NUM_PROCESSES="${NUM_PROCESSES}" USE_ACCELERATE=1 MODEL="${MODEL}" \
  bash scripts/openmm_stage1_coldstart.sh >"${S1_LOG}" 2>&1

S1_DIR=$(get_workdir "${S1_LOG}")
S1_LATENTS="${S1_DIR}/stage1/latents.safetensors"
log "Stage 1 done. working_dir=${S1_DIR}"
log "Stage 1 latents: ${S1_LATENTS}"
[[ -f "${S1_LATENTS}" ]] || { log "ERROR: latents.safetensors missing"; exit 2; }

# ===== Stage 2 =====
S2_LOG="${LOG_ROOT}/stage2_${STAMP}.log"
log "Stage 2 (injector SFT) -> ${S2_LOG}"
NUM_PROCESSES="${NUM_PROCESSES}" USE_ACCELERATE=1 \
  REASONER_MODEL="${MODEL}" INJECTOR_MODEL="${MODEL}" ROUTER_MODEL="${MODEL}" \
  STAGE1_LATENTS_PATH="${S1_LATENTS}" \
  bash scripts/openmm_injector_sft.sh >"${S2_LOG}" 2>&1

S2_DIR=$(get_workdir "${S2_LOG}")
S2_INJECTOR="${S2_DIR}/injector"
log "Stage 2 done. working_dir=${S2_DIR}"
log "Stage 2 injector:  ${S2_INJECTOR}"
[[ -d "${S2_INJECTOR}" && -f "${S2_INJECTOR}/config.json" ]] \
  || { log "ERROR: injector checkpoint missing"; exit 3; }

# ===== Stage 3 =====
# Disable epoch eval in Stage 3: TRL's GRPOTrainer.prediction_step calls _compute_loss
# without re-running the rollout/replicate path, producing shape mismatch
# (coef_1[B] vs advantages[B*num_generations]) on the first eval. Eval has limited
# meaning for GRPO router training anyway; rely on training-time reward metrics.
S3_LOG="${LOG_ROOT}/stage3_${STAMP}.log"
log "Stage 3 (router GRPO) -> ${S3_LOG}"
NUM_PROCESSES="${NUM_PROCESSES}" USE_ACCELERATE=1 \
  REASONER_MODEL="${MODEL}" INJECTOR_MODEL="${MODEL}" ROUTER_MODEL="${MODEL}" \
  LOAD_INJECTOR_PATH="${S2_INJECTOR}" \
  EXTRA_OPTIONS="run.router.grpo.eval_strategy no run.router.grpo.load_best_model_at_end False" \
  bash scripts/openmm_router_train.sh >"${S3_LOG}" 2>&1

S3_DIR=$(get_workdir "${S3_LOG}")
log "Stage 3 done. working_dir=${S3_DIR}"
log "Pipeline ${STAMP} complete."
