# Paper outline (4–6 pages)

**Working title:** A Frontier LLM as a Zero-Shot Intraday Trader: Opening-Range Breakouts on the NSE

1. **Introduction**: LLM trading claims vs. evaluation problems; the narrow question; 3 findings.
2. **Related work**: FINSABER (biases in LLM investing backtests), look-ahead bias benchmarks, agentic trading surveys.
3. **Setup**: ORB rules, universe, window, data, costs.
4. **Harness and leakage controls**: anonymisation, rebasing, decision-time cut, post-cutoff window, tests.
5. **Results**: arms table (baseline / LLM / random-skip), bootstrap CI, skip precision, calibration, numeric vs. chart.
6. **Failure modes**: taxonomy with counts; 4–6 annotated decisions (chart, reason, outcome).
7. **Limitations**: one strategy, one market, short window, no significance claims, simplified ORB port.
8. **Conclusion**.

Appendix: full prompt, cost model, per-signal table.
