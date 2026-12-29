#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import GenerationConfig


def load_wemath_prompt(
    parquet_path: str,
    image_root: str,
    row_index: int,
) -> Tuple[str, List[Dict[str, Any]], List["Image.Image"]]:
    import pyarrow.parquet as pq
    from PIL import Image

    table = pq.read_table(parquet_path, columns=["id", "messages"])
    row_index = int(row_index)
    if row_index < 0 or row_index >= table.num_rows:
        raise IndexError(f"row_index={row_index} is outside a table with {table.num_rows} rows")
    row = table.slice(row_index, 1).to_pylist()[0]
    case_id = str(row["id"])
    raw_msgs = row["messages"]

    img_root = Path(image_root)
    prompt_msgs: List[Dict[str, Any]] = []
    images: List[Image.Image] = []
    for m in raw_msgs:
        role = m.get("role")
        if role not in ("system", "user"):
            continue
        content = m.get("content")
        if content is None:
            content = []
        content = list(content)
        new_content = []
        for part in content:
            part = dict(part)
            if part.get("type") == "image_url" and part.get("image_url"):
                rel = part["image_url"].get("url")
                if not rel:
                    continue
                img_path = img_root / rel
                images.append(Image.open(img_path).convert("RGB"))
                new_content.append({"type": "image", "image": str(img_path)})
            elif part.get("type") == "text":
                new_content.append({"type": "text", "text": part.get("text") or ""})
        prompt_msgs.append({"role": role, "content": new_content})

    if not images:
        raise ValueError(f"No image found for row_index={row_index} (id={case_id})")
    return case_id, prompt_msgs, images


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Run DLMR inference for one OpenMM example.")
    parser.add_argument(
        "--ckpt",
        required=True,
        help="Path to a saved DLMR checkpoint directory.",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--row-index", type=int, default=4184)
    parser.add_argument("--out-dir", default="results/dlmr_infer")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    args = parser.parse_args()
    device = "cuda:0" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure repo root is on sys.path when this file is invoked directly.
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from dlmr.model import DLMRModel

    ckpt_dir = Path(args.ckpt)
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json under checkpoint dir: {ckpt_dir}")
    saved_cfg = json.loads(cfg_path.read_text())

    # Build model config (prefer values saved with the checkpoint).
    model_cfg = {
        "model_name": args.model,
        "load_model_path": str(ckpt_dir),
        "load_latents_path": None,
        "attn_implementation": "eager",
        "max_visual_aug_num": int(saved_cfg.get("max_visual_aug_num", 1)),
        "max_reasoning_aug_num": int(saved_cfg.get("max_reasoning_aug_num", 5)),
        "random_reasoning_aug": bool(saved_cfg.get("random_reasoning_aug", False)),
        "reasoning_latents_source": saved_cfg.get("reasoning_latents_source", "reasoning"),
        "reasoning_latents_budgets": saved_cfg.get("reasoning_latents_budgets", []),
        "reasoning_latents_visual_prob": float(saved_cfg.get("reasoning_latents_visual_prob", 0.5)),
        "router_action_budgets": saved_cfg.get("router_action_budgets", [4, 8, 16]),
        "injector": {
            "model_name": args.model,
            "visual_latents_len": int(saved_cfg.get("visual_latents_len", 8)),
            "reasoning_latents_len": int(saved_cfg.get("reasoning_latents_len", 16)),
            "lora_config": saved_cfg.get("injector_lora_config") or {},
        },
        "router": {
            "model_name": args.model,
            "active": bool(saved_cfg.get("router_active", True)),
            "lora_config": saved_cfg.get("router_lora_config") or {},
        },
        "sft_preserve_epsilon": float(saved_cfg.get("sft_preserve_epsilon", 0.0)),
        "sft_preserve_margin": float(saved_cfg.get("sft_preserve_margin", 0.2)),
    }

    model = DLMRModel.from_config(model_cfg)
    model.to(device)
    model.eval()

    processor = model.processing_class
    tokenizer = processor.tokenizer

    case_id, prompt_msgs, images = load_wemath_prompt(args.parquet, args.image_root, args.row_index)
    prompt_text = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)

    inputs = processor(text=[prompt_text], images=[images], return_tensors="pt", padding=True)
    inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    gen_cfg = GenerationConfig(
        max_new_tokens=int(args.max_new_tokens),
        do_sample=bool(args.do_sample),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
    )

    out = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        generation_config=gen_cfg,
        return_augmentation_mask=True,
        pixel_values=inputs.get("pixel_values"),
        image_grid_thw=inputs.get("image_grid_thw"),
    )
    sequences, augmentation_mask = out

    # Decode only the completion part.
    prompt_len = inputs["input_ids"].size(1)
    completion_ids = sequences[0, prompt_len:].tolist()
    dlmr_completion_text = tokenizer.decode(completion_ids, skip_special_tokens=False)

    # Also run the frozen backbone alone for reference (same prompt/images).
    reasoner_out = model.reasoner.generate(
        **inputs,
        max_new_tokens=int(args.max_new_tokens),
        do_sample=bool(args.do_sample),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
    )
    baseline_text_full = processor.batch_decode(reasoner_out, skip_special_tokens=False)[0]
    baseline_completion_text = baseline_text_full.split("<|im_start|>assistant", 1)[-1]

    meta = {
        "case_id": case_id,
        "row_index": int(args.row_index),
        "ckpt": str(args.ckpt),
        "max_new_tokens": int(args.max_new_tokens),
        "do_sample": bool(args.do_sample),
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "max_visual_aug_num": model_cfg["max_visual_aug_num"],
        "max_reasoning_aug_num": model_cfg["max_reasoning_aug_num"],
        "visual_latents_len": model_cfg["injector"]["visual_latents_len"],
        "reasoning_latents_len": model_cfg["injector"]["reasoning_latents_len"],
    }

    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "prompt.txt").write_text(prompt_text, encoding="utf-8")
    (out_dir / "dlmr_completion.txt").write_text(dlmr_completion_text, encoding="utf-8")
    (out_dir / "baseline_completion.txt").write_text(baseline_completion_text, encoding="utf-8")

    # Save augmentation decisions as CSV for plotting.
    aug = augmentation_mask[0].detach().cpu().tolist()
    steps = list(range(len(aug)))
    with (out_dir / "augmentation_mask.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "augmentation_decision"])
        writer.writerows(zip(steps, aug))

    # -100 means no router action was sampled.
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6.2, 1.9))
    plt.plot(steps, aug, linewidth=1.2)
    plt.xlabel("Generation step (token index)")
    plt.ylabel("Aug action id")
    plt.title("DLMR routing decisions")
    plt.tight_layout()
    plt.savefig(out_dir / "augmentation_mask.png", dpi=200)
    plt.savefig(out_dir / "augmentation_mask.pdf")


if __name__ == "__main__":
    main()
