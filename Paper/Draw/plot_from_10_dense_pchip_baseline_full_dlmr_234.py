#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def _set_style() -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    for style in ("seaborn-v0_8-whitegrid", "seaborn-whitegrid"):
        try:
            plt.style.use(style)
            break
        except OSError:
            continue

    mpl.rcParams.update(
        {
            # Paper-friendly typography (ICML is LaTeX/serif-heavy).
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Times",
                "Nimbus Roman",
                "STIXGeneral",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,

            # Export settings (avoid Type-3 fonts; keep SVG text editable).
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",

            # Clean axes + subtle grid.
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "semibold",
            "axes.linewidth": 0.8,
            "grid.alpha": 1.0,
            "grid.color": "#D0D0D0",
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot baseline full curve and DLMR first N points from 10.dense.pchip.csv.")
    parser.add_argument(
        "--csv",
        default="/data/xyc/mhx/rtbench/eval/ACL2026/MemGen/Paper/Introduction/10.dense.pchip.csv",
        help="Input CSV path (must have 'step', 'baseline_rollmean', 'dlmr_heuristic').",
    )
    parser.add_argument(
        "--x-multiplier",
        type=int,
        default=2,
        help="Multiply x-axis values by this factor for display (default: 2).",
    )
    parser.add_argument(
        "--x-max",
        type=int,
        default=1000,
        help="Set x-axis max for display. Default: 1000 (i.e., 500*2).",
    )
    parser.add_argument(
        "--dlmr-n",
        type=int,
        default=234,
        help="Plot only the first N points of DLMR (by step order). Default: 234.",
    )
    parser.add_argument("--baseline-label", default="Vanila", help="Legend label for the baseline curve.")
    parser.add_argument("--dlmr-label", default="DLMR", help="Legend label for the DLMR curve.")
    parser.add_argument(
        "--out",
        default=None,
        help="Output PNG path. Default: Paper/Draw/10.dense.pchip.baseline_full_dlmrN.png",
    )
    parser.add_argument("--title", default="", help="Optional title. Default: empty (no title).")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--figsize",
        default="3.35,2.05",
        help="Figure size in inches: W,H (ICML single-column width is ~3.25in).",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(str(csv_path))

    out_path = Path(args.out) if args.out else Path("Paper/Draw") / f"10.dense.pchip.baseline_full_dlmr{int(args.dlmr_n)}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Import matplotlib first to avoid C++ runtime issues in some envs.
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(csv_path).sort_values("step")
    required = ("step", "baseline_rollmean", "dlmr_heuristic")
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Missing column '{c}' in {csv_path}. Available: {list(df.columns)}")

    step = df["step"].astype(int)
    baseline = df["baseline_rollmean"].astype(float)
    dlmr = df["dlmr_heuristic"].astype(float)

    x_multiplier = int(args.x_multiplier)
    if x_multiplier <= 0:
        raise ValueError("--x-multiplier must be > 0")
    x = step * x_multiplier

    n = int(args.dlmr_n)
    if n <= 0:
        raise ValueError("--dlmr-n must be > 0")
    max_step = int(step.iloc[min(n, len(step)) - 1])

    _set_style()
    w, h = (float(x.strip()) for x in str(args.figsize).split(",", 1))
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_axisbelow(True)

    # Baseline: full curve.
    ax.plot(
        x,
        baseline,
        color="#E69F00",  # Okabe-Ito orange (colorblind-friendly)
        linewidth=2.0,
        label=str(args.baseline_label),
    )

    # DLMR: first N points only.
    mask = step <= max_step
    ax.plot(
        x[mask],
        dlmr[mask],
        color="#0072B2",  # Okabe-Ito blue
        linestyle=(0, (3, 1.5)),
        linewidth=2.0,
        alpha=0.95,
        label=str(args.dlmr_label),
    )

    ax.set_xlabel("Generation step (token index)")
    ax.set_ylabel("Normalized attention mass")
    if str(args.title).strip():
        ax.set_title(str(args.title))
    ax.set_xlim(int(x.min()), int(args.x_max))
    ax.set_ylim(0.0, 1.0)

    from matplotlib.ticker import MaxNLocator

    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.legend(frameon=False, loc="upper right", handlelength=2.6, handletextpad=0.6)
    fig.tight_layout()
    fig.savefig(out_path, dpi=int(args.dpi), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(out_path.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)

    print(out_path)


if __name__ == "__main__":
    main()
