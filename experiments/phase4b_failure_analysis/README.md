# Phase 4B: Failure & B2 Source-Selection-Map Analysis

Descriptive post-hoc diagnostic across all `86` held-out and external subjects (`16` BraTS confirmatory, `35` CT–MRI, `35` IXI; `258` unperturbed slices) using [`phase4b_failure_analysis.py`](phase4b_failure_analysis.py) without modifying frozen parameters (`SHA256 = a04c6a3ff838808e9afe46bdf8cf1ab88c7526935041466fbd6a4de8686d146a`).

## Key Exports (`../../results/`)
- Summary & parity CSVs (`results/tables/phase4b_*.csv`): worst/median case selection, `Q_AB/F` difference distributions vs. `GFF_original`/`A2_B2_Raw`/`A4_B2_GF_Gated`, and exact adjacent-pixel gradient decomposition (`residual <= 2.22e-16`).
- Slice & subject diagnostics (`results/patient_scores/phase4b_*.csv`).
- Six deterministic clean source-map comparison panels (`results/figures/phase4b/*_{median,worst}_clean_maps.png`).
- Reports: [`../../results/reports/phase4b_README.md`](../../results/reports/phase4b_README.md), [`../../results/reports/phase4b_run_summary.json`](../../results/reports/phase4b_run_summary.json).
