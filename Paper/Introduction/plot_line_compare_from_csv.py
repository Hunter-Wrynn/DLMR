#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _try_set_style() -> None:
    import matplotlib.pyplot as plt

    # Use seaborn-like defaults when available (matplotlib >= 3.6 usually has these).
    for style in ("seaborn-v0_8-whitegrid", "seaborn-whitegrid"):
        try:
            plt.style.use(style)
            break
        except OSError:
            continue

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "semibold",
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "grid.alpha": 0.25,
            "grid.linestyle": "-",
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
        }
    )


def _infer_ylim(values: List[float]) -> Tuple[float, float]:
    if not values:
        return (0.0, 1.0)
    vmin = min(values)
    vmax = max(values)
    lo = max(0.0, vmin - 0.05)
    hi = min(1.0, vmax + 0.08)
    if hi - lo < 0.15:
        # Ensure a reasonable vertical span.
        mid = (hi + lo) / 2.0
        lo = max(0.0, mid - 0.10)
        hi = min(1.0, mid + 0.10)
    return (lo, hi)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot a clean line comparison chart from a CSV with a 'step' column.")
    parser.add_argument(
        "--csv",
        default=str(Path(__file__).with_name("10.csv")),
        help="CSV file path with a 'step' column.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output image path (.png). Default: <csv>.line_compare.png",
    )
    parser.add_argument(
        "--title",
        default="Visual attention mass decays over reasoning steps",
        help="Plot title.",
    )
    parser.add_argument(
        "--x-label",
        default="Generation step (token index)",
        help="X-axis label.",
    )
    parser.add_argument(
        "--y-label",
        default="Normalized attention mass (0-1)",
        help="Y-axis label.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--figsize", default="6.2,2.8", help="Figure size in inches: W,H")
    parser.add_argument("--markers", action="store_true", help="Draw small markers for readability.")
    parser.add_argument(
        "--xmax-for",
        action="append",
        default=[],
        metavar="COL=MAX_STEP",
        help="Limit a specific series to step<=MAX_STEP (repeatable). Example: --xmax-for dlmr_heuristic=249",
    )
    parser.add_argument(
        "--ylim",
        default=None,
        help="Y-axis limits as 'min,max'. Default: inferred from data (clipped to 0..1).",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(str(csv_path))

    out_path = Path(args.out) if args.out else csv_path.with_suffix(".line_compare.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Import matplotlib first to avoid C++ runtime issues in some envs.
    import matplotlib.pyplot as plt
    import pandas as pd

    sig = csv_path.read_bytes()[:8]
    if sig.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"{csv_path} looks like a PNG image. Please pass a CSV file via --csv.")
    if sig.startswith(b"%PDF-"):
        raise ValueError(f"{csv_path} looks like a PDF file. Please pass a CSV file via --csv.")

    df = pd.read_csv(csv_path)
    if "step" not in df.columns:
        raise ValueError(f"Missing 'step' column in {csv_path}")

    series_cols: List[str] = [c for c in df.columns if c != "step"]
    if not series_cols:
        raise ValueError(f"No series columns to plot in {csv_path} (need at least one column besides 'step').")

    xmax_for: Dict[str, int] = {}
    for item in list(args.xmax_for or []):
        if "=" not in str(item):
            raise ValueError(f"Invalid --xmax-for '{item}', expected COL=MAX_STEP")
        col, val = str(item).split("=", 1)
        col = col.strip()
        if not col:
            raise ValueError(f"Invalid --xmax-for '{item}', empty column name")
        xmax_for[col] = int(float(val.strip()))

    label_map: Dict[str, str] = {
        "baseline_rollmean": "Rolling mean (baseline)",
        "dlmr_heuristic": "DLMR (heuristic)",
        "rolling_mean": "Rolling mean",
        "dlmr": "DLMR",
    }
    style_map: Dict[str, Dict[str, object]] = {
        "baseline_rollmean": {"color": "#ff7f0e", "linewidth": 2.2},
        "rolling_mean": {"color": "#ff7f0e", "linewidth": 2.2},
        "dlmr_heuristic": {"color": "#2ca02c", "linewidth": 1.6, "linestyle": "--", "alpha": 0.9},
        "dlmr": {"color": "#2ca02c", "linewidth": 1.6, "linestyle": "--", "alpha": 0.9},
    }

    _try_set_style()
    w, h = (float(x.strip()) for x in str(args.figsize).split(",", 1))
    fig, ax = plt.subplots(figsize=(w, h))

    x = df["step"]
    all_vals: List[float] = []
    marker = "o" if args.markers else None
    for col in series_cols:
        mask = None
        if col in xmax_for:
            mask = x.astype(float) <= float(xmax_for[col])
        y = df[col].astype(float)
        x_plot = x[mask] if mask is not None else x
        y_plot = y[mask] if mask is not None else y
        all_vals.extend([float(v) for v in y_plot.to_numpy()])
        ax.plot(
            x_plot,
            y_plot,
            label=label_map.get(col, col.replace("_", " ")),
            marker=marker,
            markersize=2.5 if args.markers else None,
            markeredgewidth=0.0 if args.markers else None,
            **style_map.get(col, {}),
        )

    ax.set_xlabel(str(args.x_label))
    ax.set_ylabel(str(args.y_label))
    ax.set_title(str(args.title))

    if args.ylim:
        lo_s, hi_s = str(args.ylim).split(",", 1)
        lo, hi = float(lo_s), float(hi_s)
        ax.set_ylim(lo, hi)
    else:
        lo, hi = _infer_ylim(all_vals)
        ax.set_ylim(lo, hi)

    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=int(args.dpi))
    fig.savefig(out_path.with_suffix(".pdf"))
    fig.savefig(out_path.with_suffix(".svg"))
    plt.close(fig)

    print(out_path)


if __name__ == "__main__":
    main()
