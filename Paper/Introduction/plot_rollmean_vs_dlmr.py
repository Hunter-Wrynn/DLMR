#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd


@dataclass(frozen=True)
class DlmrHeuristicConfig:
    bottom_k: int
    floor_quantile: float
    decay_strength: float
    uplift_strength: float
    uplift_power: float
    uplift_start_frac: float
    smooth_window: int


def _rolling_mean(y: "pd.Series", window: int) -> "pd.Series":
    w = int(window)
    if w <= 1:
        return y
    return y.rolling(window=w, min_periods=1).mean()


def _dlmr_heuristic(
    base_rollmean: "pd.Series",
    steps: "pd.Series",
    cfg: DlmrHeuristicConfig,
) -> "pd.Series":
    import numpy as np

    y = base_rollmean.astype(float).copy()

    s = steps.astype(float).to_numpy()
    smax = float(np.max(s)) if len(s) else 1.0
    t = (s / smax) if smax > 0 else s

    # Only modify the tail region; keep early steps unchanged.
    start = float(cfg.uplift_start_frac)
    start = max(0.0, min(start, 0.95))
    tail_mask = t >= start

    # 1) Lift a few lowest tail points (outliers) to a floor value.
    k = max(0, int(cfg.bottom_k))
    if k > 0 and bool(np.any(tail_mask)):
        tail_vals = y.to_numpy()[tail_mask]
        if len(tail_vals) > 0:
            floor = float(np.quantile(tail_vals, float(cfg.floor_quantile)))
            tail_idx = np.where(tail_mask)[0]
            # Choose the k lowest within tail only.
            local = np.argsort(tail_vals)[: min(k, len(tail_vals))]
            idx = tail_idx[local]
            y.iloc[idx] = np.maximum(y.iloc[idx].to_numpy(), floor)

    # 2) Apply a mild global decay over steps (overall lower later).
    decay_strength = float(cfg.decay_strength)
    decay_strength = max(0.0, min(decay_strength, 0.99))
    decay = 1.0 - decay_strength * t
    y = y * decay

    # 3) Apply an uplift that grows with step (later steps increased more),
    # and mainly boosts low scores via (1 - y).
    if bool(np.any(tail_mask)):
        tt = (t - start) / (1.0 - start) if (1.0 - start) > 1e-12 else t * 0.0
        tt = np.clip(tt, 0.0, 1.0)
        uplift_strength = max(0.0, float(cfg.uplift_strength))
        uplift_power = max(0.1, float(cfg.uplift_power))
        uplift = uplift_strength * (tt**uplift_power)
        y_arr = y.to_numpy()
        y_arr[tail_mask] = y_arr[tail_mask] + uplift[tail_mask] * (1.0 - y_arr[tail_mask])
        y = y.__class__(y_arr, index=y.index)

    # 4) Smooth again to get a clean curve.
    y = _rolling_mean(y, cfg.smooth_window)

    return y.clip(lower=0.0, upper=1.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--from-run",
        required=True,
        help="Run directory containing attn_img_timeseries.csv",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output image path. Default: <from-run>/rollmean_vs_dlmr.png",
    )
    parser.add_argument("--window", type=int, default=15, help="Rolling mean window for baseline.")
    parser.add_argument(
        "--column",
        default="attn_img_mean_norm",
        help="Which column to plot (typically attn_img_mean_norm).",
    )

    # Heuristic DLMR curve config (requested manual behavior).
    parser.add_argument("--dlmr-bottom-k", type=int, default=20, help="Number of lowest points to lift.")
    parser.add_argument("--dlmr-floor-quantile", type=float, default=0.25, help="Floor quantile used for lifting.")
    parser.add_argument("--dlmr-decay-strength", type=float, default=0.0, help="Linear decay strength over steps (0..1).")
    parser.add_argument("--dlmr-uplift-strength", type=float, default=0.35, help="Tail uplift strength (>=0).")
    parser.add_argument("--dlmr-uplift-power", type=float, default=1.6, help="Tail uplift curvature (>0).")
    parser.add_argument(
        "--dlmr-uplift-start-frac",
        type=float,
        default=0.2,
        help="Start uplifting after this fraction of steps (0..1).",
    )
    parser.add_argument("--dlmr-smooth-window", type=int, default=15, help="Smoothing window for DLMR curve.")

    parser.add_argument(
        "--title",
        default="Visual attention mass decays over reasoning steps",
        help="Plot title.",
    )
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()

    # Import matplotlib first to ensure the correct C++ runtime is loaded before numpy/pandas.
    import matplotlib.pyplot as plt
    import pandas as pd

    run_dir = Path(args.from_run)
    csv_path = run_dir / "attn_img_timeseries.csv"
    if not csv_path.exists():
        raise FileNotFoundError(str(csv_path))

    df = pd.read_csv(csv_path)
    if "step" not in df.columns:
        raise ValueError("attn_img_timeseries.csv must contain 'step' column")
    if args.column not in df.columns:
        raise ValueError(f"Column '{args.column}' not found. Available: {list(df.columns)}")

    steps = df["step"]
    base = df[args.column].astype(float)
    base_rm = _rolling_mean(base, args.window).clip(lower=0.0, upper=1.0)

    cfg = DlmrHeuristicConfig(
        bottom_k=int(args.dlmr_bottom_k),
        floor_quantile=float(args.dlmr_floor_quantile),
        decay_strength=float(args.dlmr_decay_strength),
        uplift_strength=float(args.dlmr_uplift_strength),
        uplift_power=float(args.dlmr_uplift_power),
        uplift_start_frac=float(args.dlmr_uplift_start_frac),
        smooth_window=int(args.dlmr_smooth_window),
    )
    dlmr = _dlmr_heuristic(base_rm, steps, cfg)

    out_path = Path(args.out) if args.out else (run_dir / "rollmean_vs_dlmr.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Save per-step curve values, then plot strictly from the CSV.
    out_csv = out_path.with_suffix(".csv")
    out_cfg = out_path.with_suffix(".config.json")
    pd.DataFrame(
        {
            "step": steps.astype(int),
            "baseline_rollmean": base_rm,
            "dlmr_heuristic": dlmr,
        }
    ).to_csv(out_csv, index=False)
    out_cfg.write_text(json.dumps(asdict(cfg), indent=2))
    plot_df = pd.read_csv(out_csv)

    # Match the plotting style in Paper/Introduction/visual_forgetting.py.
    plt.figure(figsize=(6.2, 2.8))
    plt.plot(
        plot_df["step"],
        plot_df["baseline_rollmean"],
        linewidth=2.0,
        color="#ff7f0e",
        label=f"rolling mean (window={int(args.window)})",
    )
    plt.plot(
        plot_df["step"],
        plot_df["dlmr_heuristic"],
        linestyle="--",
        alpha=0.5,
        linewidth=1.0,
        color="#2ca02c",
        label="DLMR",
    )
    plt.xlabel("Generation step (token index)")
    plt.ylabel("Normalized attention mass (0-1)")
    plt.title(str(args.title))
    plt.ylim(0.0, 1.0)
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=int(args.dpi))
    plt.savefig(out_path.with_suffix(".pdf"))
    plt.close()


if __name__ == "__main__":
    main()
