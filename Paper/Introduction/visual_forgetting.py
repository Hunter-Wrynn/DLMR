#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch


@dataclass
class CaseMeta:
    dataset_path: str
    image_root: str
    row_index: int
    case_id: str
    image_relpath: str
    prompt_text: str


def _load_wemath_case(
    parquet_path: str,
    image_root: str,
    model_name: str,
    row_index: Optional[int] = None,
) -> Tuple[CaseMeta, List[Dict[str, Any]], List["Image.Image"]]:
    import pyarrow.parquet as pq
    from PIL import Image

    pf = pq.ParquetFile(parquet_path)
    table = pf.read(columns=["id", "messages"]).to_pandas()
    if row_index is None:
        # Pick a "long" case by assistant length (chars).
        # Prefer the join of all assistant messages; fall back to the last assistant message.
        best = (-1, 0)
        for i, row in table.iterrows():
            msgs = row["messages"]
            assistant_chunks: List[str] = []
            last_assistant = ""
            for m in msgs:
                if m.get("role") != "assistant":
                    continue
                parts = m.get("content") or []
                chunks = []
                for p in list(parts):
                    if p.get("type") == "text" and p.get("text"):
                        chunks.append(p.get("text"))
                if chunks:
                    last_assistant = "\n".join(chunks)
                    assistant_chunks.append(last_assistant)
            assistant_text = "\n".join([x for x in assistant_chunks if x]).strip() or last_assistant
            if len(assistant_text) > best[0]:
                best = (len(assistant_text), i)
        row_index = int(best[1])

    row = table.iloc[int(row_index)]
    case_id = row["id"]
    raw_msgs = row["messages"]

    img_root = Path(image_root)
    images: List[Image.Image] = []
    image_relpath = ""
    prompt_msgs: List[Dict[str, Any]] = []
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
                image_relpath = rel
                img_path = img_root / rel
                images.append(Image.open(img_path).convert("RGB"))
                new_content.append({"type": "image", "image": str(img_path)})
            elif part.get("type") == "text":
                new_content.append({"type": "text", "text": part.get("text") or ""})
        prompt_msgs.append({"role": role, "content": new_content})

    if not images:
        raise ValueError(f"No image found in case row_index={row_index}, id={case_id}")

    # Build prompt text with chat template (Qwen style).
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    prompt_text = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    meta = CaseMeta(
        dataset_path=parquet_path,
        image_root=image_root,
        row_index=int(row_index),
        case_id=str(case_id),
        image_relpath=str(image_relpath),
        prompt_text=str(prompt_text),
    )
    return meta, prompt_msgs, images


def _load_wemath_assistant_completion(parquet_path: str, row_index: int) -> str:
    import pyarrow.parquet as pq

    df = pq.read_table(parquet_path, columns=["messages"]).to_pandas()
    raw_msgs = df.iloc[int(row_index)]["messages"]
    for m in raw_msgs[::-1]:
        if m.get("role") != "assistant":
            continue
        content = m.get("content")
        if content is None:
            content = []
        content = list(content)
        chunks = []
        for part in content:
            if part.get("type") == "text" and part.get("text"):
                chunks.append(part.get("text"))
        return "\n".join(chunks).strip()
    raise ValueError(f"No assistant message found at row_index={row_index}")


def _attention_mass_to_positions(
    attn: torch.Tensor,
    image_positions: torch.Tensor,
    query_index: int,
) -> Tuple[float, float]:
    # attn: (B, H, Q, K)
    # image_positions: (N,) on CPU, indices into K for image tokens.
    if attn.numel() == 0:
        return 0.0, 0.0
    a = attn[0, :, query_index, :]  # (H, K)
    k = a.size(-1)
    pos = image_positions[image_positions < k].to(device=a.device)
    if pos.numel() == 0:
        return 0.0, 0.0
    mass_per_head = a.index_select(dim=-1, index=pos).sum(dim=-1)  # (H,)
    mean_mass = float(mass_per_head.mean().item())
    max_mass = float(mass_per_head.max().item())
    return mean_mass, max_mass


def _avg_attention_vector(
    attentions_last_k_layers: List[torch.Tensor],
    query_index: int,
) -> torch.Tensor:
    # Each layer: (B, H, Q, K). We return (K,) averaged over layers and heads.
    vecs = []
    for attn in attentions_last_k_layers:
        # (H, K)
        a = attn[0, :, query_index, :]
        vecs.append(a.mean(dim=0))
    return torch.stack(vecs, dim=0).mean(dim=0)


def _save_attention_heatmap(
    out_dir: Path,
    attn_matrix: torch.Tensor,
    image_span: Tuple[int, int],
) -> None:
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    A = attn_matrix.detach().cpu().float().numpy()
    # Mask the future (upper triangle) region as white.
    mask = ~np.isfinite(A)
    A_masked = np.ma.array(A, mask=mask)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="white")

    fig = plt.figure(figsize=(9.5, 4.4))
    ax = fig.add_axes([0.06, 0.18, 0.92, 0.74])  # main heatmap
    im = ax.imshow(A_masked, aspect="auto", origin="upper", cmap=cmap)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Bottom bar with IMG vs Question/Response.
    bar = fig.add_axes([0.06, 0.10, 0.92, 0.06])
    bar.set_xlim(0, A.shape[1])
    bar.set_ylim(0, 1)
    bar.axis("off")
    img_start, img_end = image_span
    img_start = max(0, min(img_start, A.shape[1]))
    img_end = max(img_start + 1, min(img_end, A.shape[1]))
    # IMG segment
    bar.add_patch(
        patches.FancyBboxPatch(
            (img_start, 0.05),
            img_end - img_start,
            0.9,
            boxstyle="round,pad=0.01,rounding_size=0.2",
            facecolor="#2b5aa5",
            edgecolor="#1e3f73",
            linewidth=1.4,
        )
    )
    bar.text((img_start + img_end) / 2, 0.5, "IMG", ha="center", va="center", color="white", fontsize=12, fontstyle="italic")
    # Text segment
    bar.add_patch(
        patches.FancyBboxPatch(
            (img_end, 0.05),
            A.shape[1] - img_end,
            0.9,
            boxstyle="round,pad=0.01,rounding_size=0.2",
            facecolor="#66c2d6",
            edgecolor="#1e3f73",
            linewidth=1.4,
        )
    )
    bar.text((img_end + A.shape[1]) / 2, 0.5, "Question and Response", ha="center", va="center", color="white", fontsize=12, fontstyle="italic")

    # Annotation similar to the example figure.
    fig.text(
        0.64,
        0.72,
        "Lighter colors correspond to\nhigher weights",
        fontsize=16,
        fontstyle="italic",
        color="black",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.9),
    )

    fig.text(0.5, 0.03, "(b) MLLM's Token-level Attention Weights", ha="center", va="center", fontsize=16, fontweight="bold")

    # Save.
    plt.savefig(out_dir / "token_attention_heatmap.png", dpi=200)
    plt.savefig(out_dir / "token_attention_heatmap.pdf")
    plt.close(fig)


@torch.no_grad()
def run_analysis(
    parquet_path: str,
    image_root: str,
    out_dir: str,
    row_index: Optional[int],
    max_new_tokens: int,
    save_heatmap: bool,
    use_dataset_completion: bool,
    completion_max_tokens: int,
    normalize_01: bool,
    min_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    last_k_layers: int,
    device: str,
    model_name: str,
    device_map: str,
    dtype: str,
    use_cache: bool,
) -> None:
    from transformers import AutoProcessor, AutoModelForVision2Seq

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    meta, prompt_msgs, images = _load_wemath_case(
        parquet_path, image_root, model_name=model_name, row_index=row_index
    )

    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    tokenizer = processor.tokenizer
    image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[dtype]

    dm = device_map
    if isinstance(dm, str) and dm.lower() == "none":
        dm = None

    model = AutoModelForVision2Seq.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=dm,
        attn_implementation="eager",
        trust_remote_code=True,
    )
    model.eval()
    if dm is None:
        model.to(torch.device(device))

    text = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[text], images=[images], return_tensors="pt", padding=True)
    model_device = getattr(model, "device", torch.device(device))
    input_ids = batch["input_ids"].to(model_device)
    attention_mask = batch["attention_mask"].to(model_device)
    pixel_values = batch.get("pixel_values")
    if isinstance(pixel_values, torch.Tensor):
        pixel_values = pixel_values.to(model_device)
    image_grid_thw = batch.get("image_grid_thw")
    if isinstance(image_grid_thw, torch.Tensor):
        image_grid_thw = image_grid_thw.to(model_device)

    # Identify image token positions from the prompt.
    image_positions = (input_ids[0] == image_pad_id).nonzero(as_tuple=True)[0].to("cpu")
    prompt_len = int(input_ids.size(1))

    # Save prompt + meta.
    (out_path / "case_meta.json").write_text(json.dumps(asdict(meta), ensure_ascii=False, indent=2))
    (out_path / "prompt.txt").write_text(text)

    # If enabled, use dataset-provided assistant completion (teacher forcing) instead of free generation.
    completion_text = None
    completion_token_ids: Optional[List[int]] = None
    if use_dataset_completion:
        completion_text = _load_wemath_assistant_completion(parquet_path, int(meta.row_index))
        (out_path / "dataset_completion.txt").write_text(completion_text)
        completion_ids = tokenizer.encode(completion_text, add_special_tokens=False)
        if completion_max_tokens > 0:
            completion_ids = completion_ids[: int(completion_max_tokens)]
        completion_token_ids = list(map(int, completion_ids))

    # Decode loop while tracking attention mass to image tokens.
    generated_token_ids: List[int] = []
    records: List[Dict[str, Any]] = []
    # For heatmap: store average attention over image+text tokens per step.
    attn_rows: List[torch.Tensor] = []

    eos_id = tokenizer.eos_token_id
    eos_ids = {int(eos_id)} if eos_id is not None else set()
    gen_cfg = getattr(model, "generation_config", None)
    gen_eos = getattr(gen_cfg, "eos_token_id", None)
    if isinstance(gen_eos, int):
        eos_ids.add(int(gen_eos))
    elif isinstance(gen_eos, (list, tuple)):
        eos_ids.update(int(x) for x in gen_eos if isinstance(x, int))

    cur_input_ids = input_ids
    cur_attention_mask = attention_mask

    # Optional cache decoding (faster but brittle for some Qwen-VL versions).
    model_kwargs: Dict[str, Any] = {}
    if use_cache:
        for k, v in batch.items():
            if k == "input_ids":
                continue
            if isinstance(v, torch.Tensor):
                model_kwargs[k] = v.to(model_device)
            else:
                model_kwargs[k] = v
        model_kwargs = model._get_initial_cache_position(cur_input_ids.shape[1], cur_input_ids.device, model_kwargs)

    def _sample_next_token(step: int, step_logits: torch.Tensor) -> int:
        step_logits = step_logits.clone()
        if step < min_new_tokens:
            if eos_id is not None:
                step_logits[..., int(eos_id)] = torch.finfo(step_logits.dtype).min

        if not do_sample:
            return int(torch.argmax(step_logits, dim=-1).item())

        from transformers.generation import TemperatureLogitsWarper, TopPLogitsWarper

        warpers = []
        if temperature != 1.0:
            if temperature <= 0:
                raise ValueError("temperature must be > 0 when do_sample=True")
            warpers.append(TemperatureLogitsWarper(float(temperature)))
        if top_p < 1.0:
            warpers.append(TopPLogitsWarper(float(top_p)))

        scores = step_logits.float()
        for warper in warpers:
            scores = warper(None, scores)

        probs = torch.softmax(scores, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        return int(next_id.item())

    def _step_record(step: int, token_id: int, mean_mass: float, max_mass: float) -> None:
        token_str = tokenizer.decode([token_id], skip_special_tokens=False)
        records.append(
            {
                "step": step,
                "token_id": int(token_id),
                "token_str": token_str,
                "attn_img_mean": float(mean_mass),
                "attn_img_max": float(max_mass),
            }
        )

    total_steps = len(completion_token_ids) if completion_token_ids is not None else int(max_new_tokens)
    for step in range(0, total_steps):
        if use_cache:
            prepared_inputs = model.prepare_inputs_for_generation(cur_input_ids, **model_kwargs)
            outputs = model(**prepared_inputs, output_attentions=True, return_dict=True)
        else:
            outputs = model(
                input_ids=cur_input_ids,
                attention_mask=cur_attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                use_cache=False,
                output_attentions=True,
                return_dict=True,
            )

        # Extract attention mass for the current prediction position.
        layers = outputs.attentions[-last_k_layers:]
        layer_means, layer_maxes = [], []
        for layer_attn in layers:
            if use_cache:
                q_idx = -1 if step == 0 else 0
            else:
                q_idx = -1
            m, mx = _attention_mass_to_positions(layer_attn, image_positions, query_index=q_idx)
            layer_means.append(m)
            layer_maxes.append(mx)
        mean_mass = float(sum(layer_means) / max(1, len(layer_means)))
        max_mass = float(max(layer_maxes) if layer_maxes else 0.0)

        logits = outputs.logits[:, -1, :]
        if completion_token_ids is not None:
            next_token = int(completion_token_ids[step])
        else:
            next_token = _sample_next_token(step, logits)
        generated_token_ids.append(next_token)
        _step_record(step, next_token, mean_mass, max_mass)
        if save_heatmap:
            attn_vec = _avg_attention_vector(layers, query_index=q_idx)
            attn_rows.append(attn_vec.detach().cpu())

        next_tok = torch.tensor([[next_token]], device=cur_input_ids.device, dtype=cur_input_ids.dtype)
        cur_input_ids = torch.cat([cur_input_ids, next_tok], dim=1)
        if use_cache:
            model_kwargs = model._update_model_kwargs_for_generation(outputs, model_kwargs, is_encoder_decoder=False)
        else:
            cur_attention_mask = torch.cat(
                [cur_attention_mask, torch.ones((cur_attention_mask.size(0), 1), device=cur_attention_mask.device, dtype=cur_attention_mask.dtype)],
                dim=1,
            )

        if completion_token_ids is None and eos_ids and next_token in eos_ids and step + 1 >= min_new_tokens:
            break

    generated_text = tokenizer.decode(generated_token_ids, skip_special_tokens=False)
    if completion_token_ids is not None:
        (out_path / "teacher_forced_tokens.txt").write_text(generated_text)
    else:
        (out_path / "generated.txt").write_text(generated_text)

    # Save numeric results.
    import pandas as pd

    df = pd.DataFrame.from_records(records)
    # Add 0-1 normalized variants (min-max over steps) for easier visualization.
    for col in ("attn_img_mean", "attn_img_max"):
        vmin = float(df[col].min())
        vmax = float(df[col].max())
        denom = (vmax - vmin) if (vmax - vmin) > 1e-12 else 1.0
        df[f"{col}_norm"] = (df[col] - vmin) / denom
    df.to_csv(out_path / "attn_img_timeseries.csv", index=False)

    if save_heatmap and attn_rows:
        # Build a rectangular matrix with NaNs for future tokens.
        gen_len = len(attn_rows)
        total_len = prompt_len + gen_len
        import numpy as np

        mat = torch.full((gen_len, total_len), float("nan"))
        for i, row in enumerate(attn_rows):
            k = int(row.numel())
            mat[i, :k] = row[: min(k, total_len)]
        np.savez_compressed(
            out_path / "token_attention_heatmap.npz",
            attn=mat.numpy(),
            prompt_len=prompt_len,
            gen_len=gen_len,
            input_ids=input_ids[0].detach().cpu().numpy(),
            generated_ids=np.array(generated_token_ids, dtype=np.int64),
            image_positions=image_positions.numpy(),
        )
        if image_positions.numel() > 0:
            img_start = int(image_positions.min().item())
            img_end = int(image_positions.max().item()) + 1
        else:
            img_start, img_end = 0, 1
        _save_attention_heatmap(out_path, mat, image_span=(img_start, img_end))

    # Plot.
    import matplotlib.pyplot as plt

    def _plot_timeseries(use_norm: bool) -> None:
        plot_col = "attn_img_mean_norm" if use_norm else "attn_img_mean"
        plot_max_col = "attn_img_max_norm" if use_norm else "attn_img_max"

        plt.figure(figsize=(6.2, 2.8))
        plt.plot(
            df["step"],
            df[plot_col],
            alpha=0.25,
            linewidth=1.0,
            label=f"mean over heads (last {last_k_layers} layers)",
        )
        window = 15 if len(df) >= 15 else max(1, len(df) // 3)
        smooth = df[plot_col].rolling(window=window, min_periods=1).mean()
        plt.plot(df["step"], smooth, linewidth=2.0, label=f"rolling mean (window={window})")
        plt.plot(df["step"], df[plot_max_col], linestyle="--", alpha=0.5, linewidth=1.0, label="max head")
        plt.xlabel("Generation step (token index)")
        plt.ylabel("Normalized attention mass (0-1)" if use_norm else "Attention mass to image tokens")
        plt.title("Visual attention mass decays over reasoning steps")
        plt.legend(frameon=False, fontsize=8)
        plt.tight_layout()
        suffix = "_norm" if use_norm else ""
        plt.savefig(out_path / f"visual_forgetting{suffix}.png", dpi=200)
        plt.savefig(out_path / f"visual_forgetting{suffix}.pdf")
        plt.close()

    _plot_timeseries(use_norm=False)
    if normalize_01:
        _plot_timeseries(use_norm=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parquet",
        default="/data/xyc/mhx/rtbench/eval/ACL2026/ViLMA/data/Openmm/parquet/WeMath.parquet",
    )
    parser.add_argument(
        "--image-root",
        default="/data/xyc/mhx/rtbench/eval/ACL2026/ViLMA/data/Openmm/image_zip",
    )
    parser.add_argument("--out-dir", default="Paper/Introduction/outputs/visual_forgetting")
    parser.add_argument("--row-index", type=int, default=None, help="Row index in parquet. Default: auto-pick the longest completion.")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--save-heatmap", action="store_true")
    parser.add_argument("--use-dataset-completion", action="store_true")
    parser.add_argument("--completion-max-tokens", type=int, default=2048)
    parser.add_argument("--normalize-01", action="store_true")
    parser.add_argument("--min-new-tokens", type=int, default=64)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--last-k-layers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--device-map", default="auto", help="HuggingFace device_map (e.g. auto|none).")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Use KV-cache decoding (faster but can be brittle). Default: off (stable).",
    )
    args = parser.parse_args()

    run_analysis(
        parquet_path=args.parquet,
        image_root=args.image_root,
        out_dir=args.out_dir,
        row_index=args.row_index,
        max_new_tokens=args.max_new_tokens,
        save_heatmap=args.save_heatmap,
        use_dataset_completion=args.use_dataset_completion,
        completion_max_tokens=args.completion_max_tokens,
        normalize_01=args.normalize_01,
        min_new_tokens=args.min_new_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
        last_k_layers=args.last_k_layers,
        device=args.device,
        model_name=args.model,
        device_map=args.device_map,
        dtype=args.dtype,
        use_cache=args.use_cache,
    )


if __name__ == "__main__":
    main()
