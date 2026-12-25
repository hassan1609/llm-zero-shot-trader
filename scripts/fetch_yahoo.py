"""Download recent 5-minute NSE bars from Yahoo Finance's public chart endpoint.

    python -m scripts.fetch_yahoo                 # symbols from data/universe.csv, last 60 days
    python -m scripts.fetch_yahoo --symbols RELIANCE TCS

Writes data/bars/<SYMBOL>.csv with ts (IST, timezone-naive), open, high, low, close, volume,
regular session only (09:15-15:30). Yahoo keeps 5-minute history for about 60 days, so the test
window must sit inside the last 60 days. Respect Yahoo's terms: this is for research use only.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}.NS?interval=5m&range=60d"


def fetch(symbol: str) -> pd.DataFrame:
    req = urllib.request.Request(URL.format(sym=urllib.request.quote(symbol)), headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.load(r)["chart"]["result"][0]
    q = d["indicators"]["quote"][0]
    df = pd.DataFrame({"ts": pd.to_datetime(d["timestamp"], unit="s", utc=True), **{k: q[k] for k in
                       ("open", "high", "low", "close", "volume")}})
    df["ts"] = df["ts"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df = df.dropna(subset=["open", "high", "low", "close"])
    t = df["ts"].dt.strftime("%H:%M")
    return df[(t >= "09:15") & (t < "15:30")].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+")
    a = ap.parse_args()
    syms = a.symbols or pd.read_csv(ROOT / "data" / "universe.csv")["symbol"].tolist()
    out = ROOT / "data" / "bars"
    out.mkdir(parents=True, exist_ok=True)
    for s in syms:
        try:
            df = fetch(s)
            df.to_csv(out / f"{s}.csv", index=False)
            print(f"{s}: {len(df)} bars, {df['ts'].dt.date.nunique()} days, {df['ts'].min()} .. {df['ts'].max()}")
        except Exception as e:  # noqa: BLE001
            print(f"{s}: FAILED {e}")
        time.sleep(1.0)


if __name__ == "__main__":
    main()
