"""Ask the model to take/skip every ORB signal.

    python -m harness.run_eval --input numeric --repeats 3
    python -m harness.run_eval --input chart --days 30          # ablation on a subset
    python -m harness.run_eval --model comparison --repeats 3
    python -m harness.run_eval --provider mock --limit 20       # offline smoke test

Appends to results/decisions.jsonl (one line per call). Re-running skips calls already made.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from eval.llm import complete, extract_json
from harness.render_chart import render
from harness.snapshot import build_snapshot, to_prompt
from orb.data import load_bars

ROOT = Path(__file__).resolve().parents[1]
VALID_SIZES = {0.25, 0.5, 1.0}


def clean_decision(d: dict | None, snap: dict) -> dict:
    """Validate the model's JSON and map rebased levels back to real prices."""
    if not d or d.get("action") not in ("take", "skip"):
        return {"action": "invalid", "size": 0.0, "stop": None, "target": None}
    size = d.get("size")
    size = float(size) if d["action"] == "take" and size is not None and float(size) in VALID_SIZES else (1.0 if d["action"] == "take" else 0.0)
    k = snap["_scale"]
    long = snap["side_of_breakout"] == "long"
    stop = d.get("stop")
    tgt = d.get("target")
    entry = snap["entry"]
    # reject levels on the wrong side of entry; fall back to defaults
    if stop is not None and ((long and stop >= entry) or (not long and stop <= entry)):
        stop = None
    if tgt is not None and ((long and tgt <= entry) or (not long and tgt >= entry)):
        tgt = None
    return {
        "action": d["action"], "size": size,
        "stop": round(stop / k, 2) if stop is not None else None,
        "target": round(tgt / k, 2) if tgt is not None else None,
        "confidence": d.get("confidence"), "reason": d.get("reason", ""),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="primary", choices=["primary", "comparison"])
    ap.add_argument("--provider")
    ap.add_argument("--input", choices=["numeric", "chart"])
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--effort")
    ap.add_argument("--days", type=int, default=0, help="only the first N trading days (subset)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N signals")
    a = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    m = dict(cfg["models"][a.model])
    if a.provider:
        m["provider"] = a.provider
    inp = a.input or cfg["run"]["input"]
    repeats = a.repeats or cfg["run"]["repeats"]
    effort = a.effort or cfg["run"]["reasoning_effort"]
    system = (ROOT / "prompts" / "system.md").read_text()

    sig = pd.read_csv(ROOT / "results" / "signals.csv", parse_dates=["ts"])
    if a.days:
        keep = sorted(sig["date"].unique())[: a.days]
        sig = sig[sig["date"].isin(keep)]
    if a.limit:
        sig = sig.head(a.limit)

    out = ROOT / "results" / "decisions.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["signal_id"], r["model"], r["input"], r["effort"], r["repeat"]))

    bars_cache: dict[str, pd.DataFrame] = {}
    n = 0
    with open(out, "a") as f:
        for _, s in sig.iterrows():
            s = s.to_dict()
            if s["symbol"] not in bars_cache:
                bars_cache[s["symbol"]] = load_bars(s["symbol"])
            snap = build_snapshot(bars_cache[s["symbol"]], s, cfg["run"]["bars_in_snapshot"])
            if inp == "numeric":
                user = to_prompt(snap, cfg["orb"].get("bar_minutes", 1))
            else:
                img = render(snap, ROOT / "results" / "charts" / f"{s['signal_id']}.png")
                head = to_prompt(snap, cfg["orb"].get("bar_minutes", 1)).split("\nLast ")[0]
                user = [{"type": "text", "text": head + "\n\nThe chart shows the last 30 one-minute bars."},
                        {"type": "image_png", "path": str(img)}]
            for r in range(1, repeats + 1):
                key = (s["signal_id"], m["model"], inp, effort, r)
                if key in done:
                    continue
                res = complete(provider=m["provider"], model=m["model"], system=system, user=user,
                               max_tokens=cfg["run"]["max_tokens"], reasoning_effort=effort)
                rec = {
                    "signal_id": s["signal_id"], "model": m["model"], "input": inp, "effort": effort, "repeat": r,
                    "decision": clean_decision(extract_json(res.text), snap),
                    "raw_text": res.text, "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
                    "latency_s": round(res.latency_s, 2),
                }
                f.write(json.dumps(rec) + "\n")
                f.flush()
                n += 1
    print(f"done: {n} new decisions -> {out}")


if __name__ == "__main__":
    main()
