"""Loading minute bars.

Expected layout: data/bars/<SYMBOL>.parquet (or .csv) with columns
    ts (timezone-naive IST timestamp), open, high, low, close, volume
one row per 1-minute bar, regular session only (09:15-15:30).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_bars(symbol: str, bars_dir: Path | None = None) -> pd.DataFrame:
    d = bars_dir or ROOT / "data" / "bars"
    pq, csv = d / f"{symbol}.parquet", d / f"{symbol}.csv"
    if pq.exists():
        df = pd.read_parquet(pq)
    elif csv.exists():
        df = pd.read_csv(csv, parse_dates=["ts"])
    else:
        raise FileNotFoundError(f"no bars for {symbol} in {d}")
    df = df.sort_values("ts").reset_index(drop=True)
    df["date"] = df["ts"].dt.date
    df["tod"] = df["ts"].dt.strftime("%H:%M")
    return df


def universe(path: Path | None = None) -> list[str]:
    p = path or ROOT / "data" / "universe.csv"
    return pd.read_csv(p)["symbol"].tolist()


def avg_cum_volume_by_minute(df: pd.DataFrame, lookback_days: int = 20) -> pd.Series:
    """For each bar: average volume of the same minute over the previous `lookback_days` days.

    Uses only past days (shifted), so it is safe to show at decision time.
    """
    pivot = df.pivot_table(index="date", columns="tod", values="volume", aggfunc="sum")
    hist = pivot.shift(1).rolling(lookback_days, min_periods=5).mean()
    stacked = hist.stack().rename("avg_vol").reset_index()
    out = df[["date", "tod"]].merge(stacked, on=["date", "tod"], how="left")["avg_vol"]
    out.index = df.index
    return out
