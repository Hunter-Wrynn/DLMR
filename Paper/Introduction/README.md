# Introduction Figure: Visual Forgetting via Attention Mass

This folder contains a small, reproducible script to generate an Introduction visualization showing how later reasoning tokens attend less to early image tokens.

## Run

Use the `vilma` environment and ensure the Hugging Face cache is set:

```bash
export LD_LIBRARY_PATH=/home/xiaoyicheng/miniconda3/envs/vilma/lib:$LD_LIBRARY_PATH
export HF_HOME=/data/xyc/mhx/rtbench/eval/ACL2026/.cache/huggingface
/home/xiaoyicheng/miniconda3/envs/vilma/bin/python Paper/Introduction/visual_forgetting.py \
  --row-index 4184 \
  --max-new-tokens 256 \
  --min-new-tokens 128 \
  --device cuda:0
```

Outputs are saved under `Paper/Introduction/outputs/visual_forgetting/`:
- `visual_forgetting.pdf` / `visual_forgetting.png`: the figure
- `attn_img_timeseries.csv`: per-step attention mass statistics
- `case_meta.json`, `prompt.txt`, `generated.txt`: the chosen case and generation trace

## MemGen inference (our method)

Run inference with a trained MemGen checkpoint (trigger-trained) and save the completion + augmentation mask:

```bash
export LD_LIBRARY_PATH=/home/xiaoyicheng/miniconda3/envs/vilma/lib:$LD_LIBRARY_PATH
export HF_HOME=/data/xyc/mhx/rtbench/eval/ACL2026/.cache/huggingface
/home/xiaoyicheng/miniconda3/envs/vilma/bin/python Paper/Introduction/run_memgen_infer.py \
  --ckpt /data/xyc/mhx/rtbench/eval/ACL2026/MemGen/results/train/openmm/Qwen2.5-VL-3B-Instruct/pn=1_pl=8_in=5_il=16_20260121-044729/trigger \
  --row-index 4184 \
  --max-new-tokens 256 \
  --device cuda:0
```

Outputs are saved under `Paper/Introduction/outputs/memgen_infer/`.
