#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
from typing import Iterable, Optional

import torch
from PIL import Image


def _as_list(v: Optional[str]) -> Optional[list[int]]:
    if v is None or v.strip() == "":
        return None
    parts = []
    for p in v.replace(",", " ").split():
        parts.append(int(p))
    return parts


def _pick_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description="Visual forgetting (baseline): attention mass to image tokens over generation steps.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--image", required=True, help="Path to an image file.")
    parser.add_argument("--question", required=True, help="User question.")
    parser.add_argument("--system", default="You are a helpful assistant.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--min-new-tokens", type=int, default=0, help="Do not stop on EOS before this many tokens.")
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Use KV cache for faster decoding. Some VLMs need extra position/cache inputs; if outputs look degenerate, run without this flag.",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="0 => greedy; >0 => sampling.")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help='auto|cuda|cpu|cuda:0...')
    parser.add_argument(
        "--device-map",
        default="auto",
        help="HuggingFace device_map for model loading. Use 'auto' to shard, or 'none' to disable.",
    )
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument(
        "--attn-impl",
        default="eager",
        choices=["eager", "sdpa", "flash_attention_2"],
        help="Use eager to ensure attentions are returned.",
    )
    parser.add_argument(
        "--layers",
        default=None,
        help="Comma/space-separated layer indices to average (e.g. '24,25,26,27'). Default: all layers.",
    )
    parser.add_argument("--include-vision-special", action="store_true", help="Include <|vision_start|>/<|vision_end|> in image token set.")
    parser.add_argument("--outdir", default="Draw/out_base_qwen25vl7b")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = _pick_device(args.device)
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    try:
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForConditionalGeneration as _AutoModel
        except Exception:
            try:
                from transformers import AutoModelForVision2Seq as _AutoModel
            except Exception:
                from transformers import AutoModelForCausalLM as _AutoModel
    except ModuleNotFoundError as e:
        raise SystemExit(
            "Missing dependency: transformers. Install the project env first, e.g. `pip install -r requirements.txt` "
            "or `conda env create -f memgen.yml`."
        ) from e

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)

    device_map = args.device_map
    if isinstance(device_map, str) and device_map.lower() == "none":
        device_map = None
    model = _AutoModel.from_pretrained(
        args.model,
        torch_dtype=torch_dtype,
        device_map=device_map,
        attn_implementation=args.attn_impl,
        trust_remote_code=True,
    )
    model.eval()
    if device_map is None:
        model.to(device)
        model_device = device
    else:
        model_device = getattr(model, "device", None) or device

    image = Image.open(args.image).convert("RGB")

    messages = [
        {"role": "system", "content": [{"type": "text", "text": args.system}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(Path(args.image).resolve())},
                {"type": "text", "text": args.question},
            ],
        },
    ]
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # Qwen2.5-VL expects `images` as a batch of image-lists: List[List[PIL.Image]].
    inputs = processor(text=[prompt_text], images=[[image]], return_tensors="pt", padding=True)

    input_ids = inputs["input_ids"].to(model_device)
    attention_mask = inputs["attention_mask"].to(model_device)
    pixel_values = inputs.get("pixel_values")
    if isinstance(pixel_values, torch.Tensor):
        pixel_values = pixel_values.to(model_device)
    image_grid_thw = inputs.get("image_grid_thw")
    if isinstance(image_grid_thw, torch.Tensor):
        image_grid_thw = image_grid_thw.to(model_device)

    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    image_pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
    vision_start_id = tok.convert_tokens_to_ids("<|vision_start|>")
    vision_end_id = tok.convert_tokens_to_ids("<|vision_end|>")

    image_token_mask = (input_ids[0] == image_pad_id)
    if args.include_vision_special:
        if isinstance(vision_start_id, int) and vision_start_id >= 0:
            image_token_mask = image_token_mask | (input_ids[0] == vision_start_id)
        if isinstance(vision_end_id, int) and vision_end_id >= 0:
            image_token_mask = image_token_mask | (input_ids[0] == vision_end_id)
    image_token_indices = torch.where(image_token_mask)[0].tolist()
    if len(image_token_indices) == 0:
        raise RuntimeError("No image tokens found in input_ids. Is this a Qwen-VL processor output?")

    layer_ids = _as_list(args.layers)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    eos_ids = set()
    if getattr(tok, "eos_token_id", None) is not None:
        eos_ids.add(int(tok.eos_token_id))
    gen_cfg = getattr(model, "generation_config", None)
    gen_eos = getattr(gen_cfg, "eos_token_id", None)
    if isinstance(gen_eos, int):
        eos_ids.add(int(gen_eos))
    elif isinstance(gen_eos, (list, tuple)):
        eos_ids.update(int(x) for x in gen_eos if isinstance(x, int))
    past_key_values = None

    masses: list[float] = []
    sampled_actions: list[int] = []
    generated_ids: list[int] = []

    for step in range(int(args.max_new_tokens)):
        use_cache = bool(args.use_cache)
        is_first = past_key_values is None
        if not use_cache:
            is_first = True
            past_key_values = None
            step_input_ids = input_ids
        else:
            step_input_ids = input_ids if is_first else input_ids[:, -1:]
        outputs = model(
            input_ids=step_input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values if is_first else None,
            # Keep image_grid_thw for correct RoPE indexing in some Qwen2.5-VL versions.
            image_grid_thw=image_grid_thw,
            use_cache=use_cache,
            past_key_values=past_key_values,
            output_attentions=True,
            return_dict=True,
        )
        if use_cache:
            past_key_values = outputs.past_key_values

        attn = outputs.attentions
        if attn is None:
            raise RuntimeError(
                "Model did not return attentions. Try --attn-impl eager and ensure your transformers version supports attentions."
            )

        if layer_ids is None:
            use_layers: Iterable[int] = range(len(attn))
        else:
            use_layers = [i for i in layer_ids if 0 <= i < len(attn)]
            if not use_layers:
                raise ValueError(f"--layers has no valid indices for num_layers={len(attn)}: {layer_ids}")

        per_layer_mass = []
        for li in use_layers:
            layer_attn = attn[li]  # (B, H, Q, K)
            # In cached decoding, Q is typically 1 for the newest token.
            last_query_attn = layer_attn[0, :, -1, :]  # (H, K)
            mass = last_query_attn[:, image_token_indices].sum(dim=-1)  # (H,)
            per_layer_mass.append(mass.mean().item())
        masses.append(float(sum(per_layer_mass) / max(len(per_layer_mass), 1)))

        next_token_logits = outputs.logits[:, -1, :]
        if args.temperature and args.temperature > 0:
            probs = torch.softmax(next_token_logits / float(args.temperature), dim=-1)
            sorted_probs, sorted_ids = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_probs, dim=-1)
            keep = cum <= float(args.top_p)
            keep[..., 0] = True
            filtered_probs = torch.zeros_like(probs)
            filtered_probs.scatter_(dim=-1, index=sorted_ids, src=sorted_probs * keep)
            filtered_probs = filtered_probs / filtered_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            next_id = torch.multinomial(filtered_probs, num_samples=1)
        else:
            next_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)

        sampled_actions.append(int(next_id.item()))
        generated_ids.append(int(next_id.item()))

        input_ids = torch.cat([input_ids, next_id.to(input_ids.device)], dim=1)
        attention_mask = torch.cat(
            [attention_mask, torch.ones((attention_mask.size(0), 1), device=attention_mask.device, dtype=attention_mask.dtype)],
            dim=1,
        )

        if eos_ids and int(next_id.item()) in eos_ids and (step + 1) >= int(args.min_new_tokens):
            break

    full_text = tok.decode(input_ids[0], skip_special_tokens=True)
    completion_text = tok.decode(torch.tensor(generated_ids), skip_special_tokens=True)

    payload = {
        "model": args.model,
        "image": str(Path(args.image).resolve()),
        "question": args.question,
        "max_new_tokens": args.max_new_tokens,
        "attn_impl": args.attn_impl,
        "layers": layer_ids,
        "include_vision_special": bool(args.include_vision_special),
        "image_token_count": len(image_token_indices),
        "masses": masses,
        "generated_token_ids": generated_ids,
        "completion_text": completion_text,
        "full_text": full_text,
    }
    (outdir / "attention_mass.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (outdir / "completion.txt").write_text(completion_text, encoding="utf-8")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xs = list(range(1, len(masses) + 1))
        plt.figure(figsize=(8, 4))
        plt.plot(xs, masses, linewidth=2)
        plt.xlabel("Generation step (token index)")
        plt.ylabel("Attention mass to image tokens")
        plt.title("Visual forgetting proxy (baseline)")
        plt.ylim(0.0, 1.0)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(outdir / "attention_mass.png", dpi=200)
        plt.close()
    except Exception as e:
        (outdir / "plot_error.txt").write_text(str(e), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
