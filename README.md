# DLMR: Dual-Latent Memory Routing for Vision-Language Reasoning

Official implementation of **DLMR**, accepted as a **Spotlight at ICML 2026**.

**Hao-Xuan Ma\***, **Jin-Fei Qi\***, **Yicheng Xiao**, **Han-Jia Ye**<br>
Nanjing University · Institute of Automation, Chinese Academy of Sciences<br>
\* Equal contribution

[[Paper](DLMR_ICML2026.pdf)] [[Repository](https://github.com/Hunter-Wrynn/DLMR)]

## Overview

Long vision-language reasoning can lose access to early visual evidence and intermediate constraints as the generated context grows. DLMR equips a frozen multimodal language model with two compact latent memories and a learned router:

- **Visual memory** preserves reusable evidence from the input image.
- **Reasoning memory** preserves intermediate conclusions and constraints.
- **Memory injector** converts selected latent vectors into context-aware memory tokens.
- **Memory router** chooses the memory type and token budget at each eligible generation step.

The training recipe has three stages:

1. Construct the visual and reasoning latent memories.
2. Train the memory injector while keeping the backbone frozen.
3. Train the router with GRPO to select memory type and budget.

## Installation

DLMR is tested with Python 3.11 and CUDA-enabled PyTorch.

```bash
conda create -n dlmr python=3.11 -y
conda activate dlmr
pip install -r requirements.txt
```

The provided environment file gives the same pinned dependencies:

```bash
conda env create -f dlmr.yml
conda activate dlmr
```

Flash Attention is optional. When it is unavailable, the model automatically falls back to PyTorch SDPA.

## Data

Training expects an OpenMM-style parquet file and its image root. Evaluation expects a MathVista testmini parquet file. Set the paths once before running the scripts:

```bash
export MODEL=Qwen/Qwen2.5-VL-3B-Instruct
export OPENMM_PARQUET=/path/to/WeMath.parquet
export OPENMM_IMAGE_ROOT=/path/to/openmm/images
export MATHVISTA_PARQUET=/path/to/mathvista/testmini.parquet
```

The parquet loader accepts multimodal chat records in a `messages` column. It also supports common question fields such as `question`, `problem`, `prompt`, or `query`, together with `solution` or `answer`. Images may be supplied as decoded bytes or as paths resolved under `OPENMM_IMAGE_ROOT`.

## Quick Check

Run a one-step Stage 1 smoke test before launching a full experiment:

```bash
MAX_STEPS=1 MAX_SAMPLES=4 bash scripts/smoke_stage1.sh
```

Run the lightweight configuration tests without loading a model:

```bash
python -m unittest discover -s tests
```

Results are written under `results/<mode>/<dataset>/<model>/<run-id>/`.

## Training

### Stage 1: Latent Memory Construction

```bash
bash scripts/openmm_stage1_coldstart.sh
```

The learned latents are saved to:

```text
results/train/openmm/<model>/<run-id>/stage1/latents.safetensors
```

### Stage 2: Memory Injector

```bash
STAGE1_LATENTS_PATH=/path/to/latents.safetensors \
bash scripts/openmm_injector_sft.sh
```

The Stage 2 checkpoint is saved in the run's `injector/` directory.

### Stage 3: Memory Router

```bash
LOAD_INJECTOR_PATH=/path/to/stage2/run-or-injector-directory \
bash scripts/openmm_router_train.sh
```

`LOAD_INJECTOR_PATH` may point either to the Stage 2 run directory or directly to its `injector/` checkpoint.

### Full Pipeline

Run all three stages sequentially:

```bash
bash scripts/run_full_pipeline.sh
```

For distributed training, set the visible devices and process count:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
USE_ACCELERATE=1 NUM_PROCESSES=8 \
bash scripts/run_full_pipeline.sh
```

## Evaluation

Evaluate a DLMR checkpoint on MathVista testmini:

```bash
LOAD_MODEL_PATH=/path/to/dlmr/checkpoint \
bash scripts/eval_mathvista_mini.sh
```

Inspect routing decisions for one OpenMM example:

```bash
python scripts/run_dlmr_infer.py \
  --ckpt /path/to/dlmr/checkpoint \
  --parquet "${OPENMM_PARQUET}" \
  --image-root "${OPENMM_IMAGE_ROOT}" \
  --row-index 4184
```

Run the visual-attention diagnostic:

```bash
MODEL_DIR=/path/to/Qwen2.5-VL-7B-Instruct \
bash scripts/run_visual_forgetting_qwen25vl7b_local.sh
```

## Configuration

Experiment defaults live in `configs/latent_memory/`. Any value can be overridden from the command line with either `KEY VALUE` pairs or `KEY=VALUE` entries:

```bash
python main.py \
  --cfg-path configs/latent_memory/openmm_stage1.yaml \
  --options run.stage1.train_args.max_steps 10 dataset.sft.num_workers 4
```

Do not mix the two override syntaxes in one command.

## Repository Structure

```text
dlmr/                     DLMR model, injector, router, trainers, and runner
data/                     Multimodal dataset builders and reward functions
interactions/             Single-turn generation utilities
configs/latent_memory/    Training and evaluation configurations
scripts/                  Smoke test, staged training, and evaluation entry points
Draw/                     Visual-attention diagnostic utilities
main.py                   Main training and evaluation entry point
```

## Citation

```bibtex
@inproceedings{ma2026dlmr,
  title     = {Dual-Latent Memory Routing for Vision-Language Reasoning},
  author    = {Ma, Hao-Xuan and Qi, Jin-Fei and Xiao, Yicheng and Ye, Han-Jia},
  booktitle = {International Conference on Machine Learning},
  year      = {2026}
}
```
