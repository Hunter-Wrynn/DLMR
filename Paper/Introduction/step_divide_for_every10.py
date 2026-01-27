#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile


def main() -> None:
    parser = argparse.ArgumentParser(description="Divide the 'step' column by N and plot curves.")
    parser.add_argument(
        "--csv",
        default="/data/xyc/mhx/rtbench/eval/ACL2026/MemGen/Paper/Introduction/1.csv",
        help="Input CSV path (default: Paper/Introduction/1.csv).",
    )
    parser.add_argument("--div", type=float, default=10.0, help="Divide factor for the 'step' column (default: 10).")
    parser.add_argument(
        "--skip-step-transform",
        action="store_true",
        help="Do not modify the 'step' column; only plot (and optionally rewrite CSV if --inplace).",
    )
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="Write changes back to the input CSV (safe temp-file replace).",
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="If --inplace, also write a .bak copy before overwriting.",
    )
    parser.add_argument(
        "--out-csv",
        default=None,
        help="Output CSV path (used when not --inplace). Default: <csv>.stepdiv<d>.csv",
    )
    parser.add_argument(
        "--out-plot",
        default=None,
        help="Output plot path (.png). Default: alongside the output CSV, suffix .vfstyle.png",
    )
    args = parser.parse_args()

    in_csv = Path(args.csv)
    if not in_csv.exists():
        raise FileNotFoundError(str(in_csv))

    div = float(args.div)
    if div == 0.0:
        raise ValueError("--div cannot be 0")

    if args.inplace:
        out_csv = in_csv
    else:
        out_csv = Path(args.out_csv) if args.out_csv else in_csv.with_suffix(f".stepdiv{div:g}.csv")

    out_png = Path(args.out_plot) if args.out_plot else out_csv.with_suffix(".vfstyle.png")

    # Import matplotlib first to avoid C++ runtime issues in some envs.
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(in_csv)
    if "step" not in df.columns:
        raise ValueError(f"Missing 'step' column in {in_csv}")

    for col in ("baseline_rollmean", "dlmr_heuristic"):
        if col not in df.columns:
            raise ValueError(f"Missing column '{col}' in {in_csv}")

    if not args.skip_step_transform:
        df["step"] = (df["step"].astype(float) / div).round().astype(int)

    if args.inplace:
        if args.backup:
            in_csv.with_suffix(in_csv.suffix + ".bak").write_bytes(in_csv.read_bytes())
        with NamedTemporaryFile("w", delete=False, dir=str(in_csv.parent), suffix=in_csv.suffix) as tmp:
            tmp_path = Path(tmp.name)
            df.to_csv(tmp_path, index=False)
        tmp_path.replace(in_csv)
    else:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)

    # Plot (match Paper/Introduction/visual_forgetting.py style).
    plt.figure(figsize=(6.2, 2.8))
    plt.plot(
        df["step"],
        df["baseline_rollmean"],
        linewidth=2.0,
        color="#ff7f0e",
        label="rolling mean",
    )
    plt.plot(
        df["step"],
        df["dlmr_heuristic"],
        linestyle="--",
        alpha=0.5,
        linewidth=1.0,
        color="#2ca02c",
        label="DLMR",
    )
    xlabel = "Generation step (token index)"
    if not args.skip_step_transform and div != 1.0:
        xlabel = f"Generation step (token index / {div:g})"
    plt.xlabel(xlabel)
    plt.ylabel("Normalized attention mass (0-1)")
    plt.title("Visual attention mass decays over reasoning steps")
    plt.ylim(0.0, 1.0)
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=200)
    plt.savefig(out_png.with_suffix(".pdf"))
    plt.close()

    print(f"csv: {out_csv}")
    print(f"png: {out_png}")


if __name__ == "__main__":
    main()
