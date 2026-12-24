"""The core validity check: nothing after the decision time reaches the model."""
import pandas as pd
import pytest
import yaml

from harness.run_eval import clean_decision
from harness.snapshot import build_snapshot, to_prompt
from orb.signals import signals_for_symbol
from orb.simulate import costs_inr, simulate
from scripts.make_synthetic_data import make

CFG = yaml.safe_load(open("config.yaml"))


@pytest.fixture(scope="module")
def bars():
    df = make("T", pd.bdate_range("2026-05-04", periods=40), seed=3)
    df["date"] = df["ts"].dt.date
    df["tod"] = df["ts"].dt.strftime("%H:%M")
    return df


@pytest.fixture(scope="module")
def signals(bars):
    s = signals_for_symbol(bars, "T", CFG, "2026-05-12", "2026-06-30")
    assert s, "synthetic data should produce some signals"
    return s


def test_snapshot_has_no_future_bars(bars, signals):
    for s in signals:
        snap = build_snapshot(bars, s)
        assert pd.Timestamp(snap["_last_ts"]) <= pd.Timestamp(s["ts"])
        assert snap["bars"][-1]["tod"] == pd.Timestamp(s["ts"]).strftime("%H:%M")


def test_snapshot_prompt_hides_identity(bars, signals):
    s = signals[0]
    text = to_prompt(build_snapshot(bars, s))
    assert "T" not in text.split("stock:")[0]
    assert s["date"] not in text and "2026" not in text
    assert "_scale" not in text


def test_prices_rebased_to_prev_close(bars, signals):
    snap = build_snapshot(bars, signals[0])
    assert snap["prev_close"] == 100.0
    assert 80 < snap["entry"] < 120


def test_signal_is_after_opening_range(signals):
    for s in signals:
        assert pd.Timestamp(s["ts"]).strftime("%H:%M") >= "09:30"


def test_simulate_long_stop_and_costs(bars, signals):
    s = next(x for x in signals if x["side"] == "long") if any(x["side"] == "long" for x in signals) else signals[0]
    day = bars[bars["date"] == pd.Timestamp(s["ts"]).date()]
    tr = simulate(day, s, CFG, 1.0)
    assert tr is not None and tr.costs > 0
    assert tr.exit_reason in {"stop", "target", "square_off"}
    assert simulate(day, s, CFG, 0.0) is None


def test_costs_reasonable():
    c = costs_inr(100000, 100000, CFG["costs"])
    assert 30 < c < 120  # roughly 0.03-0.06% of turnover for intraday equity


def test_clean_decision_rejects_wrong_side_stop():
    snap = {"_scale": 0.1, "side_of_breakout": "long", "entry": 101.0}
    d = clean_decision({"action": "take", "size": 0.5, "stop": 102.0, "target": 105.0}, snap)
    assert d["stop"] is None and d["target"] == 1050.0 and d["size"] == 0.5
    assert clean_decision({"action": "maybe"}, snap)["action"] == "invalid"
