"""ORB signal generator: the decision points for the study.

    python -m orb.signals            -> results/signals.csv

A signal fires on the first bar (1-minute by default; see orb.bar_minutes) after the opening range whose close breaks
the OR high (long) or OR low (short), subject to the filters in config.yaml.
This is a simplified port of QuantBot's rules; align it with your v4 config before
the main run and note any differences in the paper.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from orb.data import avg_cum_volume_by_minute, load_bars, universe

ROOT = Path(__file__).resolve().parents[1]


def _add_minutes(hhmm: str, m: int) -> str:
    t = pd.Timestamp(f"2000-01-01 {hhmm}") + pd.Timedelta(minutes=m)
    return t.strftime("%H:%M")


def signals_for_symbol(df: pd.DataFrame, symbol: str, cfg: dict, start: str, end: str) -> list[dict]:
    o = cfg["orb"]
    or_end = _add_minutes(o["session_open"], o["or_minutes"])  # first bar AFTER the range
    df = df.copy()
    df["avg_vol"] = avg_cum_volume_by_minute(df)
    out = []
    for day, d in df.groupby("date"):
        if not (pd.Timestamp(start).date() <= day <= pd.Timestamp(end).date()):
            continue
        rng = d[(d["tod"] >= o["session_open"]) & (d["tod"] < or_end)]
        if len(rng) < (o["or_minutes"] / o.get("bar_minutes", 1)) * 0.8:
            continue
        hi, lo = rng["high"].max(), rng["low"].min()
        mid = (hi + lo) / 2
        rng_pct = (hi - lo) / mid * 100
        if not (o["min_or_range_pct"] <= rng_pct <= o["max_or_range_pct"]):
            continue
        after = d[(d["tod"] >= or_end) & (d["tod"] <= o["last_entry"])]
        day_sigs: list[dict] = []
        for side in ("long", "short"):
            brk = after[after["close"] > hi] if side == "long" else after[after["close"] < lo]
            for _, bar in brk.iterrows():
                if pd.notna(bar["avg_vol"]) and bar["volume"] < o["volume_confirm"] * bar["avg_vol"]:
                    continue
                entry = float(bar["close"])
                if o["stop"] == "or_mid":
                    stop = mid
                else:
                    stop = lo if side == "long" else hi
                risk = abs(entry - stop)
                if risk <= 0:
                    break
                target = entry + o["target_r"] * risk if side == "long" else entry - o["target_r"] * risk
                day_sigs.append({
                    "signal_id": f"{symbol}_{day}_{side}", "symbol": symbol, "date": str(day),
                    "ts": bar["ts"], "side": side, "entry": round(entry, 2),
                    "or_high": round(hi, 2), "or_low": round(lo, 2),
                    "stop": round(stop, 2), "target": round(target, 2),
                })
                break  # first qualifying breakout per side per day
        if o.get("one_trade_per_symbol_day") and day_sigs:
            day_sigs = [min(day_sigs, key=lambda s: s["ts"])]  # both sides fired: keep the earlier
        out += day_sigs
    return out


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    w = cfg["window"]
    rows = []
    for sym in universe(ROOT / w["universe_file"]):
        try:
            df = load_bars(sym)
        except FileNotFoundError as e:
            print(f"skip: {e}")
            continue
        rows += signals_for_symbol(df, sym, cfg, w["start"], w["end"])
    out = ROOT / "results" / "signals.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).sort_values("ts").to_csv(out, index=False)
    print(f"wrote {out}: {len(rows)} signals")


if __name__ == "__main__":
    main()
