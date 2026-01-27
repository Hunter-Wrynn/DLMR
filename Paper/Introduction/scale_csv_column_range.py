#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def _infer_out_path(csv_path: Path, column: str, factor: float, start: str, end: str) -> Path:
    safe_col = "".join([c if c.isalnum() or c in ("-", "_") else "_" for c in column])
    return csv_path.with_suffix(f".{safe_col}_x{factor:g}_{start}-{end}.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale a numeric CSV column for a step/range.")
    parser.add_argument("--csv", required=True, help="Input CSV path.")
    parser.add_argument("--out", default=None, help="Output CSV path. Default: <csv>.<col>_x<factor>_<start>-<end>.csv")
    parser.add_argument("--column", default="dlmr_heuristic", help="Column to scale (default: dlmr_heuristic).")

    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument(
        "--start-step",
        type=int,
        default=None,
        help="Start step (inclusive). Uses the 'step' column.",
    )
    group.add_argument(
        "--start-row",
        type=int,
        default=None,
        help="Start row index (0-based, inclusive). Uses DataFrame row positions.",
    )

    group2 = parser.add_mutually_exclusive_group(required=False)
    group2.add_argument(
        "--end-step",
        type=int,
        default=None,
        help="End step (inclusive). Uses the 'step' column.",
    )
    group2.add_argument(
        "--end-row",
        type=int,
        default=None,
        help="End row index (0-based, inclusive). Uses DataFrame row positions.",
    )

    parser.add_argument("--factor", type=float, required=True, help="Multiply factor, e.g. 1.2 or 2.0.")
    parser.add_argument(
        "--clip-01",
        action="store_true",
        help="Clip the scaled values to [0, 1] after scaling (useful for normalized curves).",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(str(csv_path))

    # Import matplotlib first to ensure the correct runtime is loaded before numpy/pandas.
    import matplotlib.pyplot as plt  # noqa: F401
    import pandas as pd

    df = pd.read_csv(csv_path)
    if args.column not in df.columns:
        raise ValueError(f"Column '{args.column}' not found. Available: {list(df.columns)}")

    use_steps = args.start_step is not None or args.end_step is not None
    use_rows = args.start_row is not None or args.end_row is not None
    if use_steps and use_rows:
        raise ValueError("Use either *-step or *-row arguments, not both.")
    if not use_steps and not use_rows:
        raise ValueError("Provide a range via --start-step/--end-step or --start-row/--end-row.")

    factor = float(args.factor)
    if use_steps:
        if "step" not in df.columns:
            raise ValueError("No 'step' column found; use --start-row/--end-row instead.")
        start = int(args.start_step) if args.start_step is not None else int(df["step"].min())
        end = int(args.end_step) if args.end_step is not None else int(df["step"].max())
        mask = (df["step"] >= start) & (df["step"] <= end)
        start_label, end_label = f"step{start}", f"step{end}"
    else:
        start = int(args.start_row) if args.start_row is not None else 0
        end = int(args.end_row) if args.end_row is not None else (len(df) - 1)
        if start < 0 or end < 0 or start > end or end >= len(df):
            raise ValueError(f"Invalid row range [{start}, {end}] for length {len(df)}.")
        mask = df.index.to_series().between(start, end)
        start_label, end_label = f"row{start}", f"row{end}"

    df.loc[mask, args.column] = df.loc[mask, args.column].astype(float) * factor
    if args.clip_01:
        df[args.column] = df[args.column].clip(lower=0.0, upper=1.0)

    out_path = Path(args.out) if args.out else _infer_out_path(csv_path, args.column, factor, start_label, end_label)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(str(out_path))


if __name__ == "__main__":
    main()
