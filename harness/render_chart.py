"""Candlestick image of a snapshot for the chart-input ablation (same information as numeric)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render(snap: dict, path: Path) -> Path:
    bars = snap["bars"]
    fig, (ax, axv) = plt.subplots(2, 1, figsize=(8, 5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for i, b in enumerate(bars):
        up = b["close"] >= b["open"]
        color = "#2a9d8f" if up else "#e76f51"
        ax.vlines(i, b["low"], b["high"], color=color, linewidth=1)
        ax.add_patch(plt.Rectangle((i - 0.3, min(b["open"], b["close"])), 0.6,
                                   max(abs(b["close"] - b["open"]), 0.01), color=color))
        axv.bar(i, b["volume"], color=color, width=0.6)
    ax.axhline(snap["or_high"], color="#555", linestyle="--", linewidth=1, label="OR high")
    ax.axhline(snap["or_low"], color="#555", linestyle=":", linewidth=1, label="OR low")
    ax.axhline(snap["vwap"], color="#264653", linewidth=1, label="VWAP")
    ax.set_title(f"{snap['stock']}  {snap['time']}  (prices rebased, prev close = 100)")
    ax.legend(loc="upper left", fontsize=8)
    step = max(1, len(bars) // 6)
    axv.set_xticks(range(0, len(bars), step), [bars[i]["tod"] for i in range(0, len(bars), step)])
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
