#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default=str(
            Path(__file__).resolve().parent
            / "outputs/visual_forgetting_case_4184_qwen25vl7b_local_gen2048/rollmean_vs_dlmr_higher.csv"
        ),
        help="CSV file path with a 'step' column.",
    )
    parser.add_argument("--out", default=None, help="Output image path (.png). Default: <csv>.vfstyle_squares.png")
    parser.add_argument("--title", default=None, help="Plot title. Default: Visual attention mass decays over reasoning steps")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--markersize", type=float, default=3.0)
    parser.add_argument("--linewidth", type=float, default=2.0)
    parser.add_argument(
        "--no-square-markers",
        action="store_true",
        help="Disable square markers (use plain lines).",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(str(csv_path))

    # Import matplotlib first to ensure the correct runtime is loaded before numpy/pandas.
    import matplotlib.pyplot as plt
    import pandas as pd

    # Detect common binary formats early (helps when a .png is passed by mistake).
    sig = csv_path.read_bytes()[:8]
    if sig.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"{csv_path} looks like a PNG image. Please pass a CSV file via --csv.")
    if sig.startswith(b"%PDF-"):
        raise ValueError(f"{csv_path} looks like a PDF file. Please pass a CSV file via --csv.")

    try:
        df = pd.read_csv(csv_path)
    except UnicodeDecodeError as e:
        raise ValueError(f"Failed to read {csv_path} as CSV (encoding error).") from e
    if "step" not in df.columns:
        raise ValueError(f"Missing 'step' column in {csv_path}")

    step = df["step"]
    series_cols: List[str] = [c for c in df.columns if c != "step"]
    if not series_cols:
        raise ValueError("No series columns to plot (need at least one column besides 'step').")

    out_path = Path(args.out) if args.out else csv_path.with_suffix(".vfstyle_squares.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Match the plotting style in Paper/Introduction/visual_forgetting.py.
    plt.figure(figsize=(6.2, 2.8))

    def _style_for(col: str) -> Dict[str, object]:
        # Keep a similar semantic mapping to visual_forgetting.py:
        # rolling mean ~= orange, max head ~= green dashed, mean ~= blue.
        if col in ("rolling_mean", "baseline_rollmean", "attn_img_mean_norm"):
            return {"color": "#ff7f0e", "linewidth": 2.0}
        if col in ("max_head", "attn_img_max_norm"):
            return {"color": "#2ca02c", "linestyle": "--", "alpha": 0.5, "linewidth": 1.0}
        if col in ("dlmr", "dlmr_heuristic"):
            return {"color": "#2ca02c", "linestyle": "--", "alpha": 0.5, "linewidth": 1.0}
        return {}

    marker = None if args.no_square_markers else "s"
    for col in series_cols:
        style = _style_for(col)
        lw = float(style.pop("linewidth", args.linewidth))
        plt.plot(
            step,
            df[col],
            marker=marker,
            markersize=float(args.markersize),
            linewidth=lw,
            label=col,
            **style,
        )

    plt.xlabel("Generation step (token index)")
    plt.ylabel("Normalized attention mass (0-1)")
    plt.title(args.title if args.title is not None else "Visual attention mass decays over reasoning steps")
    plt.legend(frameon=False, fontsize=8)
    plt.ylim(0.0, 1.0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=int(args.dpi))
    plt.savefig(out_path.with_suffix(".pdf"))
    plt.close()


if __name__ == "__main__":
    main()
