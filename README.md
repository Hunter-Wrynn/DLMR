# DLMR: Dual-Latent Memory Routing for Vision-Language Reasoning

This repository contains the code for **Dual-Latent Memory Routing (DLMR)**, a parameter-efficient memory augmentation method for long-horizon vision-language reasoning.

DLMR keeps the backbone MLLM frozen and adds three lightweight components:

- **Dual latent memories**: visual latents for reusable image evidence and reasoning latents for intermediate constraints.
- **Memory injector**: a LoRA-augmented branch that contextualizes selected latents into memory tokens.
- **Memory router**: a discrete policy that chooses the memory type and token budget during generation.

The cleaned codebase is scoped to the ICML paper experiments: OpenMM/WeMath-style multimodal training, MathVista-style evaluation, visual forgetting analysis, and DLMR stage training.

## Setup

```bash
conda create -n dlmr python=3.11
conda activate dlmr
pip install -r requirements.txt
```

Alternatively:

```bash
conda env create -f dlmr.yml
conda activate dlmr
```

## Training

The default local paths used by the configs are:

- Models: `/root/storage/mahaoxuan.mhx/model`
- Datasets: `/root/storage/mahaoxuan.mhx/dataset`
- HuggingFace cache: `/root/storage/mahaoxuan.mhx/cache/huggingface`

Run a minimal Stage 1 smoke test:

```bash
bash scripts/smoke_stage1.sh
```

Stage 1 pre-warms the visual and reasoning latent banks:

```bash
bash scripts/openmm_stage1_coldstart.sh
```

Stage 2 trains the memory injector with multimodal SFT:

```bash
STAGE1_LATENTS_PATH=/path/to/stage1/latents.safetensors \
bash scripts/openmm_weaver_sft.sh
```

Stage 3 trains the router with GRPO:

```bash
LOAD_WEAVER_PATH=/path/to/stage2/run_or_weaver_checkpoint \
bash scripts/openmm_trigger_train.sh
```

## Evaluation

Evaluate on the MathVista mini configuration:

```bash
LOAD_MODEL_PATH=/path/to/dlmr/checkpoint \
bash scripts/eval_mathvista_mini.sh
```

Run the Qwen2.5-VL visual forgetting diagnostic used for the paper figures:

```bash
bash scripts/run_visual_forgetting_qwen25vl7b_local.sh
```

## Repository Layout

- `main.py`: training and evaluation entry point.
- `memgen/model/`: DLMR model wrapper, latent injector, and router modules.
- `memgen/trainer/`: Stage 1 latent cold-start, multimodal SFT, and router GRPO trainers.
- `data/openmm/`, `data/mathvista/`: multimodal dataset builders for the paper experiments.
- `configs/latent_memory/`: OpenMM training and MathVista evaluation configs.
- `Paper/`, `Draw/`: paper source, diagnostics, and plotting artifacts.

The old text-only datasets, retrieval/search utilities, dynamic multi-turn interaction code, and tool-use training paths have been removed to keep this repository focused on the DLMR paper workflow.
