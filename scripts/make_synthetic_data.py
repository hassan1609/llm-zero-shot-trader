"""Synthetic 1-minute bars for testing the pipeline before real data is ready.

    python -m scripts.make_synthetic_data --symbols 5 --days 60

Writes data/bars/SYN<i>.parquet and data/universe.csv. NOT for results.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def make(symbol: str, days: pd.DatetimeIndex, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    price = 500 + rng.random() * 1500
    rows = []
    for d in days:
        price *= 1 + rng.normal(0, 0.006)  # overnight gap
        drift = rng.normal(0, 0.00002)      # mild trend on some days (~0.75%/day sd)
        minutes = pd.date_range(f"{d.date()} 09:15", f"{d.date()} 15:29", freq="1min")
        for i, ts in enumerate(minutes):
            o = price
            price *= 1 + drift + rng.normal(0, 0.0011)
            c = price
            h, l = max(o, c) * (1 + abs(rng.normal(0, 0.0004))), min(o, c) * (1 - abs(rng.normal(0, 0.0004)))
            base_vol = 4000 * (2.5 if i < 30 else 1.0) * (1.5 if i > 345 else 1.0)
            rows.append((ts, round(o, 2), round(h, 2), round(l, 2), round(c, 2), int(base_vol * rng.lognormal(0, 0.5))))
    return pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=int, default=5)
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--start", default="2026-05-04")
    a = ap.parse_args()
    days = pd.bdate_range(a.start, periods=a.days)
    out = ROOT / "data" / "bars"
    out.mkdir(parents=True, exist_ok=True)
    syms = [f"SYN{i}" for i in range(a.symbols)]
    for i, s in enumerate(syms):
        make(s, days, i).to_parquet(out / f"{s}.parquet", index=False)
    pd.DataFrame({"symbol": syms}).to_csv(ROOT / "data" / "universe.csv", index=False)
    print(f"wrote {len(syms)} symbols x {a.days} days to {out}")


if __name__ == "__main__":
    main()
