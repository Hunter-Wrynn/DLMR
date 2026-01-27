#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path


def main() -> None:
    csv_path = Path(
        "/data/xyc/mhx/rtbench/eval/ACL2026/MemGen/Paper/Introduction/outputs/"
        "visual_forgetting_case_4184_qwen25vl7b_local_gen2048/rollmean_vs_dlmr_higher.every10.stepdiv10.csv"
    )
    out_png = csv_path.with_suffix(".vfstyle2.png")

    # Import matplotlib first to avoid C++ runtime issues in some envs.
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(csv_path)
    for col in ("step", "baseline_rollmean", "dlmr_heuristic"):
        if col not in df.columns:
            raise ValueError(f"Missing column '{col}' in {csv_path}")

    # Match Paper/Introduction/visual_forgetting.py style.
    plt.figure(figsize=(6.2, 2.8))
    plt.plot(
        df["step"],
        df["baseline_rollmean"],
        linewidth=2.0,
        color="#ff7f0e",
        label="rolling mean (every 10 steps)",
    )
    plt.plot(
        df["step"],
        df["dlmr_heuristic"],
        linestyle="--",
        alpha=0.5,
        linewidth=1.0,
        color="#2ca02c",
        label="DLMR (every 10 steps)",
    )
    plt.xlabel("Generation step (token index / 10)")
    plt.ylabel("Normalized attention mass (0-1)")
    plt.title("Visual attention mass decays over reasoning steps")
    plt.ylim(0.0, 1.0)
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.savefig(out_png.with_suffix(".pdf"))
    plt.close()

    print(out_png)


if __name__ == "__main__":
    main()

