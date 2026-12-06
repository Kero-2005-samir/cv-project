# Phase 3C: ROI Difference Montages & Timing Audit

Generates deterministic representative (`median`, `lowest`, and `clean` lowest) multi-method visual/ROI comparisons and multi-resolution single-thread CPU latency benchmarks using the locked Phase 2 & Phase 3A runtime modules.

- Entry point: [`phase3c_analysis.py`](phase3c_analysis.py) (`--help` supported; invoked cleanly via `python scripts/run_experiments.py run-phase phase3c -- --help`)
- Findings & timings: [`../../results/reports/phase3c_FINDINGS.md`](../../results/reports/phase3c_FINDINGS.md) and [`../../results/timing/`](../../results/timing/)
