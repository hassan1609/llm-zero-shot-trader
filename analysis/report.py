"""LLM vs. QuantBot-ORB baseline vs. random-skip, on the same signals.

    python -m analysis.report [--model <id>] [--input numeric] [--effort high]

Writes results/trades.csv, results/report.md and results/equity.png.
The LLM's decision per signal is the majority action over repeats (ties -> skip);
size is the median size among 'take' repeats.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from baselines.random_skip import random_take_mask
from orb.data import load_bars
from orb.simulate import simulate

ROOT = Path(__file__).resolve().parents[1]


def wilson(k: int, n: int, z: float = 1.96) -> str:
    if n == 0:
        return "0/0"
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{k}/{n} ({p:.0%}, CI {max(0, c - h):.0%}-{min(1, c + h):.0%})"


def daily_stats(trades: pd.DataFrame, capital: float) -> dict:
    if trades.empty:
        return {"trades": 0, "net_inr": 0.0, "exp_R": float("nan"), "hit": "0/0", "sharpe": float("nan"), "max_dd_inr": 0.0}
    daily = trades.groupby("date")["net"].sum()
    eq = daily.cumsum()
    dd = (eq - eq.cummax()).min()
    ret = daily / capital
    sharpe = ret.mean() / ret.std() * math.sqrt(252) if len(ret) > 1 and ret.std() > 0 else float("nan")
    return {"trades": len(trades), "net_inr": round(trades["net"].sum(), 0), "exp_R": round(trades["r_multiple"].mean(), 3),
            "hit": wilson(int((trades["net"] > 0).sum()), len(trades)), "sharpe": round(sharpe, 2), "max_dd_inr": round(dd, 0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--input", default="numeric")
    ap.add_argument("--effort")
    ap.add_argument("--seeds", type=int, default=1000)
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    capital = cfg["risk"]["capital"]

    sig = pd.read_csv(ROOT / "results" / "signals.csv", parse_dates=["ts"])
    dec = pd.DataFrame([json.loads(l) for l in (ROOT / "results" / "decisions.jsonl").read_text().splitlines()])
    dec = pd.concat([dec.drop(columns="decision"), pd.json_normalize(dec["decision"]).add_prefix("d_")], axis=1)
    model = a.model or dec["model"].iloc[0]
    effort = a.effort or dec["effort"].iloc[0]
    dec = dec[(dec["model"] == model) & (dec["input"] == a.input) & (dec["effort"] == effort)]

    # consistency + majority vote
    g = dec.groupby("signal_id")
    consistency = (g["d_action"].nunique() == 1).mean()
    def vote(x: pd.DataFrame) -> pd.Series:
        takes = (x["d_action"] == "take").sum()
        take = takes > len(x) / 2
        tx = x[x["d_action"] == "take"]
        return pd.Series({"take": take, "llm_size": float(tx["d_size"].median()) if take else 0.0,
                          "llm_stop": tx["d_stop"].dropna().median() if take and tx["d_stop"].notna().any() else None,
                          "llm_target": tx["d_target"].dropna().median() if take and tx["d_target"].notna().any() else None,
                          "confidence": pd.to_numeric(x["d_confidence"], errors="coerce").mean(),
                          "reason": x["d_reason"].iloc[0]})
    votes = g.apply(vote, include_groups=False).reset_index()
    sig = sig.merge(votes, on="signal_id", how="inner")
    if sig.empty:
        raise SystemExit("no decisions match these filters")

    # simulate baseline (every signal at 1.0x) and LLM arm on identical bars
    bars_cache: dict[str, pd.DataFrame] = {}
    rows = []
    for _, s in sig.iterrows():
        if s["symbol"] not in bars_cache:
            bars_cache[s["symbol"]] = load_bars(s["symbol"])
        b = bars_cache[s["symbol"]]
        day = b[b["date"] == s["ts"].date()]
        base = simulate(day, s.to_dict(), cfg, 1.0)
        llm = simulate(day, s.to_dict(), cfg, s["llm_size"], s["llm_stop"], s["llm_target"]) if s["take"] else None
        rows.append({"signal_id": s["signal_id"], "date": s["date"], "side": s["side"], "tod": s["ts"].strftime("%H:%M"),
                     "llm_take": bool(s["take"]), "llm_size": s["llm_size"], "confidence": s["confidence"], "reason": s["reason"],
                     "base_net": base.net if base else 0.0, "base_R": base.r_multiple if base else 0.0,
                     "llm_net": llm.net if llm else 0.0, "llm_R": llm.r_multiple if llm else 0.0,
                     "base_exit": base.exit_reason if base else ""})
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "results" / "trades.csv", index=False)

    base_tr = t.rename(columns={"base_net": "net", "base_R": "r_multiple"})
    llm_tr = t[t["llm_take"]].rename(columns={"llm_net": "net", "llm_R": "r_multiple"})
    take_rate = t["llm_take"].mean()

    # random-skip: same take rate, 1.0x size, many seeds
    rand_net = np.array([t.loc[random_take_mask(len(t), take_rate, s), "base_net"].sum() for s in range(a.seeds)])
    llm_net_total = t["llm_net"].sum()
    pct_beaten = (rand_net < llm_net_total).mean()

    # paired bootstrap of per-signal R difference (LLM - baseline; skipped = 0R for the LLM)
    rng = np.random.default_rng(0)
    diff = (t["llm_R"] - t["base_R"]).to_numpy()
    boots = np.array([rng.choice(diff, len(diff), replace=True).mean() for _ in range(10000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])

    # skip precision and calibration
    skipped = t[~t["llm_take"]]
    skip_prec = wilson(int((skipped["base_net"] <= 0).sum()), len(skipped))
    t["cbin"] = pd.cut(pd.to_numeric(t["confidence"], errors="coerce"), [0, 0.4, 0.6, 0.8, 1.0])
    calib = t[t["llm_take"]].groupby("cbin", observed=True).apply(lambda x: wilson(int((x["llm_net"] > 0).sum()), len(x)), include_groups=False)

    sb, sl = daily_stats(base_tr, capital), daily_stats(llm_tr, capital)
    md = [f"# Results: {model}, input={a.input}, effort={effort}", "",
          f"Signals: {len(t)}. LLM took {t['llm_take'].sum()} ({take_rate:.0%}). Decision consistency across repeats: {consistency:.0%}.", "",
          "| Arm | Trades | Net INR | Expectancy (R) | Hit rate | Sharpe | Max DD INR |", "| --- | --- | --- | --- | --- | --- | --- |",
          f"| ORB baseline (all signals, 1.0x) | {sb['trades']} | {sb['net_inr']} | {sb['exp_R']} | {sb['hit']} | {sb['sharpe']} | {sb['max_dd_inr']} |",
          f"| LLM | {sl['trades']} | {sl['net_inr']} | {sl['exp_R']} | {sl['hit']} | {sl['sharpe']} | {sl['max_dd_inr']} |",
          f"| Random skip (same take rate, median of {a.seeds}) | {int(round(take_rate * len(t)))} | {np.median(rand_net):.0f} | | | | |", "",
          f"- LLM beats {pct_beaten:.0%} of random-skip runs on net INR.",
          f"- Mean per-signal R difference, LLM minus baseline: {diff.mean():.3f} (bootstrap 95% CI {lo:.3f} to {hi:.3f}).",
          f"- Skip precision (skipped signals that would have lost): {skip_prec}.", "",
          "## Calibration (taken trades)", "", "| Confidence | Win rate |", "| --- | --- |"]
    md += [f"| {k} | {v} |" for k, v in calib.items()]
    md += ["", "## Breakdowns (LLM take rate and mean R difference)", ""]
    for col in ("side", "tod"):
        if col == "tod":
            t["tod_bucket"] = np.where(t["tod"] < "11:00", "before 11:00", np.where(t["tod"] < "13:00", "11:00-13:00", "after 13:00"))
            col = "tod_bucket"
        md += [f"| {col} | n | Take rate | Mean R diff |", "| --- | --- | --- | --- |"]
        for k, x in t.groupby(col):
            md.append(f"| {k} | {len(x)} | {x['llm_take'].mean():.0%} | {(x['llm_R'] - x['base_R']).mean():.3f} |")
        md.append("")
    cost = dec[["input_tokens", "output_tokens", "latency_s"]].mean()
    md += ["## Cost per call", "", f"Mean tokens in/out: {cost['input_tokens']:.0f}/{cost['output_tokens']:.0f}; mean latency {cost['latency_s']:.1f}s.", ""]
    (ROOT / "results" / "report.md").write_text("\n".join(md))

    fig, ax = plt.subplots(figsize=(8, 4))
    for name, tr in (("ORB baseline", base_tr), ("LLM", llm_tr)):
        if not tr.empty:
            tr.groupby("date")["net"].sum().cumsum().plot(ax=ax, label=name)
    ax.set_ylabel("Cumulative net P&L (INR)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "equity.png", dpi=110)
    print("wrote results/report.md, results/trades.csv, results/equity.png")


if __name__ == "__main__":
    main()
