# Repository Guidelines

## Project Structure & Module Organization
- `memgen/`: core model, trainer, runner, and utilities.
- `data/`: dataset builders/envs plus shared utilities (`data/utils/`).
- `interactions/`: single/multi-turn interaction logic and tensor helpers.
- `configs/`: YAML configs for model/training presets (e.g., `configs/latent_memory/gsm8k.yaml`).
- `scripts/`: runnable shell entrypoints for training/eval.
- `main.py`: primary CLI entry for training/evaluation with `accelerate`.
- `assets/`: project images used in docs.

## Build, Test, and Development Commands
- Environment setup (conda):
  - `conda env create -f memgen.yml` or `pip install -r requirements.txt`.
- Weaver training (SFT): `bash scripts/weaver_train.sh`.
- Trigger training (GRPO): `bash scripts/trigger_train.sh`.
- Evaluation: `bash scripts/eval.sh` (set `LOAD_MODEL_PATH` to a `.safetensors` checkpoint).
- Core entrypoint: `python -m accelerate.commands.launch --config_file=configs/zero2.yaml main.py --cfg-path configs/latent_memory/gsm8k.yaml ...`.

## Coding Style & Naming Conventions
- Language: Python; follow PEP 8 with 4-space indentation.
- Filenames/modules use `snake_case`; classes use `CamelCase`.
- Configuration keys live in YAML under `configs/` and are overridden via `--options` flags.
- No formatter/linter is configured; keep changes small and consistent with nearby code.

## Testing Guidelines
- No automated test suite is included.
- When adding tests, place them under a new `tests/` directory and name files `test_*.py`.
- Validate changes by running the relevant training/eval script for the target dataset.

## Commit & Pull Request Guidelines
- Git history uses short, imperative messages (e.g., "update requirements").
- Keep commits focused and include the dataset/config touched in the message when relevant.
- PRs should describe the goal, datasets/configs used (e.g., `gsm8k`), and any new flags.

## Configuration & Data Tips
- Dataset selection is controlled in scripts via `DATASET_NAME` (e.g., `gsm8k`, `gpqa`).
- Model checkpoints must be `.safetensors` files and referenced with `LOAD_MODEL_PATH`.
- If using retrieval, follow the optional Search-R1 setup described in `README.md`.
