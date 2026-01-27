#!/usr/bin/env bash
set -euo pipefail

# Scale a range of dlmr_heuristic values in a CSV and immediately plot it
# using plot_square_from_csv.py (vfstyle + square markers).
#
# Example (by step):
#   CSV=Paper/Introduction/outputs/.../rollmean_vs_dlmr_higher.csv \
#   START_STEP=200 END_STEP=350 FACTOR=1.3 \
#   bash Paper/Introduction/scale_and_plot_dlmr_range.sh
#
# Example (by row index, 0-based):
#   CSV=... START_ROW=200 END_ROW=350 FACTOR=1.3 \
#   bash Paper/Introduction/scale_and_plot_dlmr_range.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PYTHON="${PYTHON:-/home/xiaoyicheng/miniconda3/envs/vilma/bin/python}"
CSV="${CSV:-/data/xyc/mhx/rtbench/eval/ACL2026/MemGen/Paper/Introduction/1.csv}"
COLUMN="${COLUMN:-dlmr_heuristic}"
FACTOR="${FACTOR:-1.00000000000000000001}"
CLIP_01="${CLIP_01:-1}"

OUT_CSV="${OUT_CSV:-/data/xyc/mhx/rtbench/eval/ACL2026/MemGen/Paper/Introduction/1.csv}"
OUT_PNG="${OUT_PNG:-/data/xyc/mhx/rtbench/eval/ACL2026/MemGen/Paper/Introduction/outputs/visual_forgetting_case_4184_qwen25vl7b_local_gen2048/rollmean_vs_dlmr_tailup.png}"

START_STEP="${START_STEP:-}"
END_STEP="${END_STEP:-}"
START_ROW="${START_ROW:-0}"
END_ROW="${END_ROW:-477}"

scale_args=(
  --csv "$CSV"
  --column "$COLUMN"
  --factor "$FACTOR"
)

if [[ -n "$OUT_CSV" ]]; then
  scale_args+=(--out "$OUT_CSV")
fi

if [[ "$CLIP_01" == "1" ]]; then
  scale_args+=(--clip-01)
fi

if [[ -n "$START_STEP" || -n "$END_STEP" ]]; then
  [[ -n "$START_ROW" || -n "$END_ROW" ]] && { echo "ERROR: Use START_STEP/END_STEP or START_ROW/END_ROW, not both." >&2; exit 2; }
  [[ -n "$START_STEP" ]] && scale_args+=(--start-step "$START_STEP")
  [[ -n "$END_STEP" ]] && scale_args+=(--end-step "$END_STEP")
elif [[ -n "$START_ROW" || -n "$END_ROW" ]]; then
  [[ -n "$START_ROW" ]] && scale_args+=(--start-row "$START_ROW")
  [[ -n "$END_ROW" ]] && scale_args+=(--end-row "$END_ROW")
else
  echo "ERROR: Provide START_STEP/END_STEP or START_ROW/END_ROW." >&2
  exit 2
fi

SCALED_CSV="$("$PYTHON" "$SCRIPT_DIR/scale_csv_column_range.py" "${scale_args[@]}")"

if [[ -z "$OUT_PNG" ]]; then
  OUT_PNG="${SCALED_CSV%.csv}.vfstyle_squares.png"
fi

"$PYTHON" "$SCRIPT_DIR/plot_square_from_csv.py" \
  --csv "$SCALED_CSV" \
  --out "$OUT_PNG"

echo "scaled_csv: $SCALED_CSV"
echo "plot_png:   $OUT_PNG"

