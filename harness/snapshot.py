"""What the model sees at a decision point, with look-ahead controls.

Controls (see the study doc):
  - only bars with ts <= decision ts (asserted)
  - ticker replaced by a stable anonymous id (STOCK_07)
  - date removed; time of day kept
  - prices rebased so the previous session's close = 100.00
"""
from __future__ import annotations

import hashlib

import pandas as pd


def anon_id(symbol: str, salt: str = "orb-study") -> str:
    h = int(hashlib.sha256(f"{salt}:{symbol}".encode()).hexdigest(), 16)
    return f"STOCK_{h % 1000:03d}"


class LookAheadError(AssertionError):
    pass


def build_snapshot(bars: pd.DataFrame, signal: dict, n_bars: int = 30) -> dict:
    """`bars` = full history for the symbol (multiple days). Returns a dict ready for prompting."""
    ts = pd.Timestamp(signal["ts"])
    day = ts.date()
    past = bars[bars["ts"] <= ts]
    if len(past) and past["ts"].max() > ts:
        raise LookAheadError("future bar in snapshot")
    today = past[past["date"] == day]
    prev = past[past["date"] < day]
    if prev.empty:
        raise ValueError("need at least one previous session to rebase prices")
    prev_close = float(prev.iloc[-1]["close"])
    k = 100.0 / prev_close

    window = today.tail(n_bars).copy()
    for c in ("open", "high", "low", "close"):
        window[c] = (window[c] * k).round(2)

    tp = (today["high"] + today["low"] + today["close"]) / 3
    vwap = float((tp * today["volume"]).sum() / max(today["volume"].sum(), 1)) * k

    # 20-day average of the cumulative volume up to this minute (past days only)
    tod = ts.strftime("%H:%M")
    hist = prev[prev["tod"] <= tod].groupby("date")["volume"].sum().tail(20)
    vol_ratio = float(today["volume"].sum() / hist.mean()) if len(hist) >= 5 else None

    snap = {
        "stock": anon_id(signal["symbol"]),
        "time": tod,
        "side_of_breakout": signal["side"],
        "prev_close": 100.0,
        "day_open": round(float(today.iloc[0]["open"]) * k, 2),
        "or_high": round(float(signal["or_high"]) * k, 2),
        "or_low": round(float(signal["or_low"]) * k, 2),
        "entry": round(float(signal["entry"]) * k, 2),
        "default_stop": round(float(signal["stop"]) * k, 2),
        "default_target": round(float(signal["target"]) * k, 2),
        "vwap": round(vwap, 2),
        "cum_volume_vs_20d": round(vol_ratio, 2) if vol_ratio else None,
        "bars": window[["tod", "open", "high", "low", "close", "volume"]].to_dict("records"),
        "_scale": k,  # never shown to the model; used to map levels back to real prices
        "_last_ts": str(past["ts"].max()),
    }
    if pd.Timestamp(snap["_last_ts"]) > ts:
        raise LookAheadError("snapshot built past decision time")
    return snap


def to_prompt(snap: dict, bar_minutes: int = 1) -> str:
    head = {k: v for k, v in snap.items() if not k.startswith("_") and k != "bars"}
    lines = ["Signal:"] + [f"  {k}: {v}" for k, v in head.items()]
    lines.append(f"\nLast {bar_minutes}-minute bars (time, open, high, low, close, volume):")
    for b in snap["bars"]:
        lines.append(f"  {b['tod']}  {b['open']:.2f}  {b['high']:.2f}  {b['low']:.2f}  {b['close']:.2f}  {int(b['volume'])}")
    return "\n".join(lines)
