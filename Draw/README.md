# Draw: Visual Forgetting Figures

This folder contains small scripts to visualize "visual forgetting" using a proxy metric:
**attention mass from generated text tokens to image tokens** over decoding steps.

## Baseline (Qwen2.5-VL-7B-Instruct)

Script: `Draw/visual_forgetting_base.py`

### Environment

Make sure you have installed the project dependencies (this repo uses `transformers`):

```bash
pip install -r requirements.txt
```

Optionally set a custom Hugging Face cache:

```bash
export HF_HOME=/path/to/huggingface/cache
export TRANSFORMERS_CACHE=$HF_HOME
```

### Run

```bash
python Draw/visual_forgetting_base.py \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --image /path/to/image.png \
  --question "..." \
  --max-new-tokens 256 \
  --min-new-tokens 256 \
  --attn-impl eager \
  --outdir Draw/out_base_qwen25vl7b
```

Notes:
- By default the script runs **without KV-cache** (more stable for Qwen2.5-VL attention extraction). If you see degenerate outputs, avoid `--use-cache`.
- If you want exactly N points in the curve, set `--min-new-tokens N` to prevent early EOS stopping.

Outputs in `--outdir`:
- `attention_mass.json`: curve + metadata
- `attention_mass.png`: plotted curve
- `completion.txt`: generated completion text
