# A Frontier LLM as a Zero-Shot Intraday Trader

Does a frontier LLM, given only what a human intraday trader sees, make better or worse **opening-range-breakout (ORB)** decisions on NSE stocks than a rule-based baseline? How do its mistakes differ?

Every time the ORB scanner fires, the model sees an anonymised, rebased snapshot (last 30 one-minute bars, OR levels, VWAP, relative volume) and returns `take` / `skip`, size, and optional stop/target. Each decision is simulated forward on real bars with NSE intraday costs, using the same engine as the baseline.

**Status:** harness complete and tested on synthetic data. Real-data runs to come.

## Arms compared on identical signals

| Arm | What it does |
| --- | --- |
| ORB baseline | Takes every signal at 1.0x size with default stop (other side of the range) and 2R target |
| LLM | Majority action over 3 repeats; median size; its own stop/target if valid |
| Random skip | Takes the same share of signals as the LLM, chosen at random (1,000 seeds) |

**Ablation:** numeric table vs. candlestick chart image as input.

## Look-ahead controls

1. Test window starts after the model's training cutoff (`config.yaml`).
2. Ticker anonymised (`STOCK_123`), date removed, prices rebased to previous close = 100.
3. Snapshot built only from bars at or before the decision time; `tests/test_no_lookahead.py` asserts this for every signal.
4. No news or text in the main run.
5. Universe frozen as of the first day of the window (survivorship control).

## Layout

```
config.yaml                 models, window, ORB rules, risk, NSE costs
prompts/system.md           frozen prompt
data/bars/<SYM>.parquet     1-minute bars (gitignored; not redistributed)
data/universe.csv           symbol list as of window start (gitignored)
orb/signals.py              ORB signal generator (port of QuantBot rules)
orb/simulate.py             forward simulation with stop/target/square-off and costs
harness/snapshot.py         anonymise, rebase, cut at decision time
harness/render_chart.py     candlestick image for the chart ablation
harness/run_eval.py         calls the model, appends to results/decisions.jsonl
baselines/random_skip.py    random-skip arm
analysis/report.py          arms table, bootstrap, random-skip percentile, calibration, breakdowns
scripts/make_synthetic_data.py  fake bars for testing only
tests/                      look-ahead and simulator tests
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # API keys
python -m pytest -q
```

## Free path (no paid API credits)

1. Run everything with `--provider mock` first; it costs nothing and checks the whole pipeline.
2. Get a free key and set `provider` in `config.yaml`:
   - `gemini`: key from Google AI Studio in `GEMINI_API_KEY`; use a model ID shown in AI Studio. Free-tier prompts may be used by Google to improve its products, so only send public data (CVE code and synthetic or anonymised prices are fine).
   - `openrouter`: key in `OPENROUTER_API_KEY`; pick a model whose ID ends in `:free`. Free models have a small daily request cap, so spread runs over several days.
3. Free tiers are rate-limited. Calls are spaced by `LLM_MIN_INTERVAL_S` (default 4 s) and retried with back-off on 429 errors. Runs are resumable, so stop and restart any time.
4. Report the exact free model in the paper. If you later get a small budget, rerun only the main setting on one frontier model as a comparison.

## Workflow

```bash
# 0. try everything offline on synthetic data (no cost, not for results)
python -m scripts.make_synthetic_data --symbols 6 --days 80 --start 2026-06-01
python -m orb.signals
python -m harness.run_eval --provider mock --repeats 3
python -m analysis.report

# 1. real data: export 1-minute bars from Angel One SmartAPI / Kite Connect into
#    data/bars/<SYMBOL>.parquet with columns ts, open, high, low, close, volume,
#    include ~25 trading days BEFORE the window (for volume averages and the previous close),
#    and write data/universe.csv (column: symbol)
# 2. set exact model IDs, cutoffs and the window in config.yaml; align orb: with QuantBot v4
python -m orb.signals
python -m harness.run_eval --limit 30 --repeats 1        # pilot, then freeze the prompt
python -m harness.run_eval --repeats 3                   # main run
python -m harness.run_eval --input chart --days 30       # ablation
python -m harness.run_eval --model comparison            # second model
python -m analysis.report --input numeric
```

Outputs: `results/report.md`, `results/trades.csv` (one row per signal, with the model's reason; tag failure modes there), `results/equity.png`.

## Notes

- `orb/signals.py` is a simplified ORB. Before the main run, match it to QuantBot v4's filters and document any differences.
- Keep live-trading code and broker keys out of this repo.
- Costs in `config.yaml` are approximate. Check them against your broker's brokerage calculator.
