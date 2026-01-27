#!/usr/bin/env bash
set -euo pipefail

# Plot a clean rolling-mean curve from an existing run and overlay a DLMR-style curve
# (heuristic: lift lowest points, apply step-wise decay).
#
# Example:
#   FROM_RUN=Paper/Introduction/outputs/visual_forgetting_case_4184_qwen25vl7b_local_gen2048 \
#   bash Paper/Introduction/run_plot_rollmean_vs_dlmr.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

PYTHON="${PYTHON:-/home/xiaoyicheng/miniconda3/envs/vilma/bin/python}"
FROM_RUN="${FROM_RUN:-$REPO_ROOT/Paper/Introduction/outputs/visual_forgetting_case_4184_qwen25vl7b_local_gen2048}"
OUT="${OUT:-$FROM_RUN/rollmean_vs_dlmr.png}"

WINDOW="${WINDOW:-15}"
COLUMN="${COLUMN:-attn_img_mean_norm}"

DLMR_BOTTOM_K="${DLMR_BOTTOM_K:-20}"
DLMR_FLOOR_QUANTILE="${DLMR_FLOOR_QUANTILE:-0.25}"
DLMR_DECAY_STRENGTH="${DLMR_DECAY_STRENGTH:-0.0}"
DLMR_UPLIFT_STRENGTH="${DLMR_UPLIFT_STRENGTH:-0.35}"
DLMR_UPLIFT_POWER="${DLMR_UPLIFT_POWER:-1.6}"
DLMR_UPLIFT_START_FRAC="${DLMR_UPLIFT_START_FRAC:-0.2}"
DLMR_SMOOTH_WINDOW="${DLMR_SMOOTH_WINDOW:-15}"

exec "$PYTHON" "$REPO_ROOT/Paper/Introduction/plot_rollmean_vs_dlmr.py" \
  --from-run "$FROM_RUN" \
  --out "$OUT" \
  --window "$WINDOW" \
  --column "$COLUMN" \
  --dlmr-bottom-k "$DLMR_BOTTOM_K" \
  --dlmr-floor-quantile "$DLMR_FLOOR_QUANTILE" \
  --dlmr-decay-strength "$DLMR_DECAY_STRENGTH" \
  --dlmr-uplift-strength "$DLMR_UPLIFT_STRENGTH" \
  --dlmr-uplift-power "$DLMR_UPLIFT_POWER" \
  --dlmr-uplift-start-frac "$DLMR_UPLIFT_START_FRAC" \
  --dlmr-smooth-window "$DLMR_SMOOTH_WINDOW" \
  ${EXTRA_ARGS:-}
