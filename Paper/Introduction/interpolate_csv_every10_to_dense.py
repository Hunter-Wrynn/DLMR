#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _parse_pair(s: Optional[str]) -> Optional[Tuple[float, float]]:
    if s is None:
        return None
    a, b = str(s).split(",", 1)
    return (float(a.strip()), float(b.strip()))


def _read_csv(csv_path: Path) -> "pd.DataFrame":
    import pandas as pd

    sig = csv_path.read_bytes()[:8]
    if sig.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"{csv_path} looks like a PNG image. Please pass a CSV file.")
    if sig.startswith(b"%PDF-"):
        raise ValueError(f"{csv_path} looks like a PDF file. Please pass a CSV file.")

    df = pd.read_csv(csv_path)
    if "step" not in df.columns:
        raise ValueError(f"Missing 'step' column in {csv_path}")
    return df


def _prepare_anchor(df: "pd.DataFrame", step_multiplier: int) -> Tuple["pd.Series", "pd.DataFrame"]:
    import pandas as pd

    if step_multiplier <= 0:
        raise ValueError("--step-multiplier must be > 0")

    step = df["step"].astype(int)
    if step.isna().any():
        raise ValueError("'step' contains NaN")

    if step.duplicated().any():
        dup = step[step.duplicated()].iloc[0]
        raise ValueError(f"Duplicate step value found: {int(dup)}")

    x = (step * int(step_multiplier)).astype(int)
    series_cols: List[str] = [c for c in df.columns if c != "step"]
    if not series_cols:
        raise ValueError("No series columns to interpolate (need at least one column besides 'step').")

    ydf = df[series_cols].astype(float).copy()
    anchor = pd.DataFrame(ydf.to_dict(orient="list"), index=x)
    anchor.index.name = "step"
    anchor = anchor.sort_index()
    return anchor.index.to_series(), anchor


def _linear_dense(anchor: "pd.DataFrame", full_index: List[int]) -> "pd.DataFrame":
    import pandas as pd

    dense = anchor.reindex(full_index)
    dense = dense.interpolate(method="linear")
    # Ensure endpoints exact (pandas should already do this).
    dense.loc[anchor.index.min()] = anchor.loc[anchor.index.min()]
    dense.loc[anchor.index.max()] = anchor.loc[anchor.index.max()]
    dense.index.name = "step"
    return dense


def _pchip_dense(anchor: "pd.DataFrame", full_index: List[int]) -> "pd.DataFrame":
    import numpy as np
    import pandas as pd

    # Pure-numpy PCHIP (shape-preserving piecewise cubic Hermite interpolation).
    # This avoids depending on SciPy binary wheels that may require newer libstdc++.
    x = anchor.index.to_numpy(dtype=float)
    if len(x) < 2:
        raise ValueError("Need at least 2 anchor points for interpolation.")
    if not np.all(np.diff(x) > 0):
        raise ValueError("Anchor x must be strictly increasing.")

    def _pchip_slopes(xv: np.ndarray, yv: np.ndarray) -> np.ndarray:
        n = len(xv)
        h = np.diff(xv)
        delta = np.diff(yv) / h
        d = np.zeros(n, dtype=float)

        if n == 2:
            d[0] = delta[0]
            d[1] = delta[0]
            return d

        # Interior slopes.
        for k in range(1, n - 1):
            if delta[k - 1] == 0.0 or delta[k] == 0.0 or np.sign(delta[k - 1]) != np.sign(delta[k]):
                d[k] = 0.0
            else:
                w1 = 2.0 * h[k] + h[k - 1]
                w2 = h[k] + 2.0 * h[k - 1]
                d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])

        # Endpoint slopes (Fritsch-Carlson).
        d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
        if np.sign(d0) != np.sign(delta[0]):
            d0 = 0.0
        elif np.sign(delta[0]) != np.sign(delta[1]) and abs(d0) > abs(3.0 * delta[0]):
            d0 = 3.0 * delta[0]
        dn = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
        if np.sign(dn) != np.sign(delta[-1]):
            dn = 0.0
        elif np.sign(delta[-1]) != np.sign(delta[-2]) and abs(dn) > abs(3.0 * delta[-1]):
            dn = 3.0 * delta[-1]

        d[0] = d0
        d[-1] = dn
        return d

    def _pchip_eval(xv: np.ndarray, yv: np.ndarray, dv: np.ndarray, xq: np.ndarray) -> np.ndarray:
        yq = np.empty_like(xq, dtype=float)
        # Locate interval for each xq.
        idx = np.searchsorted(xv, xq, side="right") - 1
        idx = np.clip(idx, 0, len(xv) - 2)
        x0 = xv[idx]
        x1 = xv[idx + 1]
        h = x1 - x0
        t = (xq - x0) / h
        t2 = t * t
        t3 = t2 * t

        h00 = 2 * t3 - 3 * t2 + 1
        h10 = t3 - 2 * t2 + t
        h01 = -2 * t3 + 3 * t2
        h11 = t3 - t2

        y0 = yv[idx]
        y1 = yv[idx + 1]
        m0 = dv[idx]
        m1 = dv[idx + 1]

        yq = h00 * y0 + h10 * h * m0 + h01 * y1 + h11 * h * m1
        return yq

    x_new = np.asarray(full_index, dtype=float)
    out: Dict[str, np.ndarray] = {}
    for col in anchor.columns:
        y = anchor[col].to_numpy(dtype=float)
        d = _pchip_slopes(x, y)
        y_new = _pchip_eval(x, y, d, x_new)
        # Enforce exact anchor values on anchor steps (integers here).
        anchor_mask = np.isin(x_new, x)
        if anchor_mask.any():
            # Build mapping x->y for fast assignment
            map_y = dict(zip(x.astype(int).tolist(), y.tolist()))
            y_new[anchor_mask] = np.array([map_y[int(xx)] for xx in x_new[anchor_mask]], dtype=float)
        out[col] = y_new

    dense = pd.DataFrame(out, index=pd.Index(full_index, name="step"))
    dense.loc[int(anchor.index.min())] = anchor.loc[anchor.index.min()]
    dense.loc[int(anchor.index.max())] = anchor.loc[anchor.index.max()]
    return dense


def _apply_clip(dense: "pd.DataFrame", clip: Optional[Tuple[float, float]]) -> "pd.DataFrame":
    if clip is None:
        return dense
    lo, hi = clip
    return dense.clip(lower=lo, upper=hi)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interpolate a CSV sampled every N steps (e.g., step=0..47 means 0..470) back to a dense per-step CSV.",
    )
    parser.add_argument(
        "--csv",
        default=str(Path(__file__).with_name("10.csv")),
        help="Input CSV (must have 'step' and >=1 series columns).",
    )
    parser.add_argument(
        "--step-multiplier",
        type=int,
        default=10,
        help="Multiply input 'step' by this to recover original step scale (default: 10).",
    )
    parser.add_argument(
        "--out-linear",
        default=None,
        help="Output CSV path for linear interpolation. Default: <csv>.dense.linear.csv",
    )
    parser.add_argument(
        "--out-pchip",
        default=None,
        help="Output CSV path for PCHIP interpolation. Default: <csv>.dense.pchip.csv",
    )
    parser.add_argument(
        "--clip",
        default="0,1",
        help="Optional clip range 'min,max' applied to interpolated values. Use 'none' to disable. Default: 0,1",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(str(csv_path))

    out_linear = Path(args.out_linear) if args.out_linear else csv_path.with_suffix(".dense.linear.csv")
    out_pchip = Path(args.out_pchip) if args.out_pchip else csv_path.with_suffix(".dense.pchip.csv")
    out_linear.parent.mkdir(parents=True, exist_ok=True)
    out_pchip.parent.mkdir(parents=True, exist_ok=True)

    clip: Optional[Tuple[float, float]]
    if str(args.clip).strip().lower() in ("none", "null", "no"):
        clip = None
    else:
        clip = _parse_pair(str(args.clip))

    import pandas as pd

    df = _read_csv(csv_path)
    _, anchor = _prepare_anchor(df, int(args.step_multiplier))

    full_min = int(anchor.index.min())
    full_max = int(anchor.index.max())
    full_index = list(range(full_min, full_max + 1))

    dense_linear = _apply_clip(_linear_dense(anchor, full_index), clip)
    dense_pchip = _apply_clip(_pchip_dense(anchor, full_index), clip)

    dense_linear.reset_index().to_csv(out_linear, index=False)
    dense_pchip.reset_index().to_csv(out_pchip, index=False)

    print(out_linear)
    print(out_pchip)


if __name__ == "__main__":
    main()
