#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Subsample a CSV by taking every N-th row (starting at offset).")
    parser.add_argument("--csv", required=True, help="Input CSV path.")
    parser.add_argument("--out", default=None, help="Output CSV path. Default: <csv>.every<N>.csv")
    parser.add_argument("--every", type=int, default=10, help="Take every N-th row (default: 10).")
    parser.add_argument("--offset", type=int, default=0, help="Start offset (0-based) before taking every N-th row.")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(str(csv_path))

    every = int(args.every)
    if every <= 0:
        raise ValueError("--every must be a positive integer")
    offset = int(args.offset)
    if offset < 0:
        raise ValueError("--offset must be >= 0")

    # Import matplotlib first to ensure the correct runtime is loaded before numpy/pandas.
    import matplotlib.pyplot as plt  # noqa: F401
    import pandas as pd

    df = pd.read_csv(csv_path)
    if offset >= len(df):
        raise ValueError(f"--offset ({offset}) is >= number of rows ({len(df)})")

    out_df = df.iloc[offset::every].reset_index(drop=True)
    out_path = Path(args.out) if args.out else csv_path.with_suffix(f".every{every}.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(str(out_path))


if __name__ == "__main__":
    main()

