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
    row_index: int,
) -> Tuple[CaseMeta, List[Dict[str, Any]], List["Image.Image"]]:
    import pyarrow.parquet as pq
    from PIL import Image

    pf = pq.ParquetFile(parquet_path)
    table = pf.read(columns=["id", "messages"]).to_pandas()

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


def _parse_ks(s: str) -> List[int]:
    parts = [p.strip() for p in s.split(",") if p.strip()]
    ks: List[int] = []
    for p in parts:
        k = int(p)
        if k <= 0:
            raise ValueError(f"Invalid k={k} in --ks; must be positive.")
        ks.append(k)
    # stable unique
    out = []
    seen = set()
    for k in ks:
        if k not in seen:
            out.append(k)
            seen.add(k)
    return out


@torch.no_grad()
def run_multi_layer_rollmean(
    from_run: str,
    out_dir: Optional[str],
    ks: List[int],
    model_name: str,
    device_map: str,
    dtype: str,
    device: str,
    use_cache: bool,
    max_steps: int,
) -> None:
    import pandas as pd
    from transformers import AutoModelForVision2Seq, AutoProcessor

    from_run_path = Path(from_run)
    if not from_run_path.exists():
        raise FileNotFoundError(from_run)

    meta_path = from_run_path / "case_meta.json"
    ts_path = from_run_path / "attn_img_timeseries.csv"
    if not meta_path.exists():
        raise FileNotFoundError(str(meta_path))
    if not ts_path.exists():
        raise FileNotFoundError(str(ts_path))

    meta = CaseMeta(**json.loads(meta_path.read_text()))
    df_src = pd.read_csv(ts_path)
    token_ids = [int(x) for x in df_src["token_id"].tolist()]
    if max_steps > 0:
        token_ids = token_ids[:max_steps]

    out_path = Path(out_dir) if out_dir else (from_run_path / "multi_layers")
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "config.json").write_text(
        json.dumps(
            {
                "from_run": str(from_run_path),
                "ks": ks,
                "model": model_name,
                "use_cache": bool(use_cache),
                "max_steps": int(max_steps),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    # Rebuild the exact prompt+image inputs from the dataset row.
    case_meta, prompt_msgs, images = _load_wemath_case(
        parquet_path=meta.dataset_path,
        image_root=meta.image_root,
        model_name=model_name,
        row_index=int(meta.row_index),
    )
    (out_path / "case_meta.json").write_text(json.dumps(asdict(case_meta), ensure_ascii=False, indent=2))

    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    tokenizer = processor.tokenizer
    image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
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

    image_positions = (input_ids[0] == image_pad_id).nonzero(as_tuple=True)[0].to("cpu")

    # Prepare decode loop (teacher forcing using token_ids from the existing run).
    cur_input_ids = input_ids
    cur_attention_mask = attention_mask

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

    # Records: store per-step metrics for each k.
    records: List[Dict[str, Any]] = []
    for step, token_id in enumerate(token_ids):
        if use_cache:
            prepared_inputs = model.prepare_inputs_for_generation(cur_input_ids, **model_kwargs)
            outputs = model(**prepared_inputs, output_attentions=True, return_dict=True)
            q_idx = -1 if step == 0 else 0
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
            q_idx = -1

        layer_means: List[float] = []
        layer_maxes: List[float] = []
        for layer_attn in list(outputs.attentions or []):
            m, mx = _attention_mass_to_positions(layer_attn, image_positions, query_index=q_idx)
            layer_means.append(m)
            layer_maxes.append(mx)

        n_layers = len(layer_means)
        rec: Dict[str, Any] = {
            "step": int(step),
            "token_id": int(token_id),
            "token_str": tokenizer.decode([int(token_id)], skip_special_tokens=False),
            "n_layers_returned": int(n_layers),
        }

        for k in ks:
            kk = min(int(k), n_layers) if n_layers > 0 else 0
            if kk <= 0:
                rec[f"attn_img_mean_k{k}"] = 0.0
                rec[f"attn_img_max_k{k}"] = 0.0
                continue
            means_slice = layer_means[-kk:]
            maxes_slice = layer_maxes[-kk:]
            rec[f"attn_img_mean_k{k}"] = float(sum(means_slice) / kk)
            rec[f"attn_img_max_k{k}"] = float(max(maxes_slice) if maxes_slice else 0.0)

        records.append(rec)

        next_tok = torch.tensor([[int(token_id)]], device=cur_input_ids.device, dtype=cur_input_ids.dtype)
        cur_input_ids = torch.cat([cur_input_ids, next_tok], dim=1)
        if use_cache:
            model_kwargs = model._update_model_kwargs_for_generation(outputs, model_kwargs, is_encoder_decoder=False)
        else:
            cur_attention_mask = torch.cat(
                [
                    cur_attention_mask,
                    torch.ones(
                        (cur_attention_mask.size(0), 1),
                        device=cur_attention_mask.device,
                        dtype=cur_attention_mask.dtype,
                    ),
                ],
                dim=1,
            )

    df = pd.DataFrame.from_records(records)
    df.to_csv(out_path / "attn_img_timeseries_multi_layers.csv", index=False)

    # Add normalized columns (per k).
    for k in ks:
        for base in ("attn_img_mean", "attn_img_max"):
            col = f"{base}_k{k}"
            if col not in df.columns:
                continue
            vmin = float(df[col].min())
            vmax = float(df[col].max())
            denom = (vmax - vmin) if (vmax - vmin) > 1e-12 else 1.0
            df[f"{col}_norm"] = (df[col] - vmin) / denom

    # Save per-k CSVs and plots similar to the original script.
    import matplotlib.pyplot as plt

    window = 15 if len(df) >= 15 else max(1, len(df) // 3)

    def _plot_single_k(k: int, use_norm: bool) -> None:
        mean_col = f"attn_img_mean_k{k}"
        max_col = f"attn_img_max_k{k}"
        if use_norm:
            mean_col = f"{mean_col}_norm"
            max_col = f"{max_col}_norm"
        if mean_col not in df.columns or max_col not in df.columns:
            return

        plt.figure(figsize=(6.2, 2.8))
        plt.plot(
            df["step"],
            df[mean_col],
            alpha=0.25,
            linewidth=1.0,
            label=f"mean over heads (last {k} layers)",
        )
        smooth = df[mean_col].rolling(window=window, min_periods=1).mean()
        plt.plot(df["step"], smooth, linewidth=2.0, label=f"rolling mean (window={window})")
        plt.plot(df["step"], df[max_col], linestyle="--", alpha=0.5, linewidth=1.0, label="max head")
        plt.xlabel("Generation step (token index)")
        plt.ylabel("Normalized attention mass (0-1)" if use_norm else "Attention mass to image tokens")
        plt.title("Visual attention mass decays over reasoning steps")
        plt.legend(frameon=False, fontsize=8)
        plt.tight_layout()
        suffix = "_norm" if use_norm else ""
        plt.savefig(out_path / f"visual_forgetting_k{k}{suffix}.png", dpi=200)
        plt.savefig(out_path / f"visual_forgetting_k{k}{suffix}.pdf")
        plt.close()

    for k in ks:
        _plot_single_k(k, use_norm=False)
        _plot_single_k(k, use_norm=True)

    # Overlay plot: rolling mean (normalized mean) for all k.
    plt.figure(figsize=(6.6, 2.9))
    for k in ks:
        col = f"attn_img_mean_k{k}_norm"
        if col not in df.columns:
            continue
        smooth = df[col].rolling(window=window, min_periods=1).mean()
        plt.plot(df["step"], smooth, linewidth=2.0, label=f"last {k} layers")
    plt.xlabel("Generation step (token index)")
    plt.ylabel("Normalized attention mass (0-1)")
    plt.title(f"Rolling mean overlay (window={window})")
    plt.legend(frameon=False, fontsize=8, ncols=2)
    plt.tight_layout()
    plt.savefig(out_path / "visual_forgetting_rollmean_overlay_norm.png", dpi=200)
    plt.savefig(out_path / "visual_forgetting_rollmean_overlay_norm.pdf")
    plt.close()

    df.to_csv(out_path / "attn_img_timeseries_multi_layers_with_norm.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--from-run",
        required=True,
        help="Existing run directory containing case_meta.json and attn_img_timeseries.csv",
    )
    parser.add_argument("--out-dir", default=None, help="Output directory. Default: <from-run>/multi_layers")
    parser.add_argument("--ks", default="1,4,8,16", help="Comma-separated list of last-k layers to aggregate (e.g. 1,4,8,16).")
    parser.add_argument("--model", required=True, help="Model name or local snapshot directory.")
    parser.add_argument("--device-map", default="auto", help="HuggingFace device_map (e.g. auto|none).")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--use-cache", action="store_true", help="Use KV-cache decoding (faster).")
    parser.add_argument("--max-steps", type=int, default=0, help="Limit steps for debugging. 0 = no limit.")
    args = parser.parse_args()

    run_multi_layer_rollmean(
        from_run=args.from_run,
        out_dir=args.out_dir,
        ks=_parse_ks(args.ks),
        model_name=args.model,
        device_map=args.device_map,
        dtype=args.dtype,
        device=args.device,
        use_cache=bool(args.use_cache),
        max_steps=int(args.max_steps),
    )


if __name__ == "__main__":
    main()

