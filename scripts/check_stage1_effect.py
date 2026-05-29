from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
from argparse import Namespace
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.config import Config
from data import get_data_builder
from memgen.model import MemGenModel
from memgen.runner import MemGenRunner
from memgen.utils import load_state_dict_from_safetensor


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare stage1 validation loss before and after trained latents.")
    parser.add_argument("--cfg-path", default="configs/latent_memory/openmm_stage1.yaml")
    parser.add_argument("--latents-path", required=True)
    parser.add_argument("--max-eval-samples", type=int, default=0, help="0 means use the full validation split.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=1234)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    config = Config(Namespace(cfg_path=args.cfg_path, options=[])).to_dict()
    config["model"]["load_latents_path"] = None
    stage1_args = config["run"]["stage1"]["train_args"]
    stage1_args["report_to"] = "none"
    stage1_args["logging_strategy"] = "no"
    stage1_args["eval_strategy"] = "no"
    stage1_args["save_strategy"] = "no"
    stage1_args["disable_tqdm"] = True

    data_builder = get_data_builder(config["dataset"])
    model = MemGenModel.from_config(config["model"])

    with tempfile.TemporaryDirectory(prefix="stage1_effect_") as tmp_dir:
        runner = MemGenRunner(model=model, data_builder=data_builder, config=config, working_dir=tmp_dir)
        if args.max_eval_samples > 0:
            n = min(args.max_eval_samples, len(runner.injector_valid_dataset))
            runner.injector_valid_dataset = runner.injector_valid_dataset.select(range(n))
        eval_sample_count = len(runner.injector_valid_dataset)

        trainer = runner._create_stage1_trainer()
        trainer.args.report_to = []

        initial_visual = model.injector.visual_query_latents.detach().float().cpu().clone()
        initial_reasoning = model.injector.reasoning_query_latents.detach().float().cpu().clone()

        set_seed(args.eval_seed)
        init_metrics = trainer.evaluate(metric_key_prefix="init")

        state = load_state_dict_from_safetensor(args.latents_path)
        with torch.no_grad():
            model.injector.visual_query_latents.copy_(
                state["injector.visual_query_latents"].to(
                    device=model.injector.visual_query_latents.device,
                    dtype=model.injector.visual_query_latents.dtype,
                )
            )
            model.injector.reasoning_query_latents.copy_(
                state["injector.reasoning_query_latents"].to(
                    device=model.injector.reasoning_query_latents.device,
                    dtype=model.injector.reasoning_query_latents.dtype,
                )
            )

        trained_visual = model.injector.visual_query_latents.detach().float().cpu()
        trained_reasoning = model.injector.reasoning_query_latents.detach().float().cpu()

        set_seed(args.eval_seed)
        trained_metrics = trainer.evaluate(metric_key_prefix="trained")

    init_loss = float(init_metrics["init_loss"])
    trained_loss = float(trained_metrics["trained_loss"])
    result = {
        "cfg_path": args.cfg_path,
        "latents_path": str(Path(args.latents_path).resolve()),
        "eval_samples": eval_sample_count,
        "init_loss": init_loss,
        "trained_loss": trained_loss,
        "absolute_loss_delta": init_loss - trained_loss,
        "relative_loss_reduction": (init_loss - trained_loss) / init_loss if init_loss != 0 else None,
        "init_metrics": init_metrics,
        "trained_metrics": trained_metrics,
        "latent_delta": {
            "visual_l2": float((trained_visual - initial_visual).norm().item()),
            "reasoning_l2": float((trained_reasoning - initial_reasoning).norm().item()),
            "visual_mean_abs": float((trained_visual - initial_visual).abs().mean().item()),
            "reasoning_mean_abs": float((trained_reasoning - initial_reasoning).abs().mean().item()),
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
