"""Forward-simulate one intraday trade on real bars, with NSE costs.

Used identically for the baseline, the LLM arm and the random-skip arm.
Exit rules, checked bar by bar after entry:
  - stop hit (bar low <= stop for long / high >= stop for short)  -> exit at stop
  - target hit                                                    -> exit at target
  - both in the same bar                                          -> assume the stop (conservative)
  - square-off time                                               -> exit at that bar's close
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class Trade:
    signal_id: str
    side: str
    size_mult: float
    qty: int
    entry: float
    exit: float
    exit_reason: str
    exit_ts: pd.Timestamp
    gross: float
    costs: float
    net: float
    r_multiple: float  # net P&L / planned rupee risk at 1.0x size


def costs_inr(buy_value: float, sell_value: float, c: dict) -> float:
    brokerage = sum(min(c["brokerage_per_order"], v * c["brokerage_pct"] / 100) for v in (buy_value, sell_value))
    stt = sell_value * c["stt_sell_pct"] / 100
    txn = (buy_value + sell_value) * c["exchange_txn_pct"] / 100
    sebi = (buy_value + sell_value) * c["sebi_per_crore"] / 1e7
    stamp = buy_value * c["stamp_buy_pct"] / 100
    gst = (brokerage + txn + sebi) * c["gst_pct"] / 100
    return brokerage + stt + txn + sebi + stamp + gst


def simulate(day_bars: pd.DataFrame, signal: dict, cfg: dict, size_mult: float = 1.0,
             stop: float | None = None, target: float | None = None) -> Trade | None:
    if size_mult <= 0:
        return None
    side = signal["side"]
    stop = float(stop if stop is not None else signal["stop"])
    target = float(target if target is not None else signal["target"])
    slip = cfg["costs"]["slippage_pct_per_side"] / 100
    raw_entry = float(signal["entry"])
    entry = raw_entry * (1 + slip) if side == "long" else raw_entry * (1 - slip)

    planned_risk_per_share = abs(raw_entry - float(signal["stop"]))
    rupee_risk_1x = cfg["risk"]["capital"] * cfg["risk"]["risk_per_trade_pct"] / 100
    qty = int(rupee_risk_1x * size_mult // max(planned_risk_per_share, 1e-9))
    if qty <= 0:
        return None

    after = day_bars[day_bars["ts"] > pd.Timestamp(signal["ts"])]
    exit_px, reason, exit_ts = None, "square_off", None
    for _, b in after.iterrows():
        hit_stop = b["low"] <= stop if side == "long" else b["high"] >= stop
        hit_tgt = b["high"] >= target if side == "long" else b["low"] <= target
        if hit_stop:
            exit_px, reason, exit_ts = stop, "stop", b["ts"]
            break
        if hit_tgt:
            exit_px, reason, exit_ts = target, "target", b["ts"]
            break
        if b["tod"] >= cfg["orb"]["square_off"]:
            exit_px, reason, exit_ts = float(b["close"]), "square_off", b["ts"]
            break
    if exit_px is None:  # data ended: exit at last close
        last = after.iloc[-1] if len(after) else day_bars.iloc[-1]
        exit_px, exit_ts = float(last["close"]), last["ts"]
    exit_px = exit_px * (1 - slip) if side == "long" else exit_px * (1 + slip)

    gross = (exit_px - entry) * qty if side == "long" else (entry - exit_px) * qty
    buy_v, sell_v = (entry * qty, exit_px * qty) if side == "long" else (exit_px * qty, entry * qty)
    cost = costs_inr(buy_v, sell_v, cfg["costs"])
    net = gross - cost
    return Trade(signal["signal_id"], side, size_mult, qty, round(entry, 2), round(exit_px, 2), reason,
                 exit_ts, round(gross, 2), round(cost, 2), round(net, 2), round(net / rupee_risk_1x, 3))
