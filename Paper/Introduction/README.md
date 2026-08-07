# Introduction Figure Utilities

This directory contains the scripts used to inspect visual attention over long generations and DLMR routing decisions.

## Visual Attention Diagnostic

```bash
python Paper/Introduction/visual_forgetting.py \
  --parquet /path/to/WeMath.parquet \
  --image-root /path/to/openmm/images \
  --model /path/to/Qwen2.5-VL-7B-Instruct \
  --row-index 4184 \
  --max-new-tokens 256 \
  --min-new-tokens 128 \
  --device cuda:0
```

## DLMR Routing Diagnostic

```bash
python scripts/run_dlmr_infer.py \
  --ckpt /path/to/dlmr/checkpoint \
  --parquet /path/to/WeMath.parquet \
  --image-root /path/to/openmm/images \
  --row-index 4184 \
  --max-new-tokens 256 \
  --device cuda:0
```

Outputs are written below `results/` unless `--out-dir` is set explicitly.
