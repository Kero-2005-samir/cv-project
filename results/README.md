# Curated Verified Results (Phases 1 – 4C)

All artifacts from **Phases 1 through 4C** are organized below without overwriting identically named tables across phases (e.g., Phase 2 5-method Holm vs. Phase 3A 9-method Holm vs. Phase 3B 14-method Holm vs. Phase 4A/4B/4C) and without smoke-test, binary cache, or checkpoint files.

## Folder Map

- [`tables/`](tables/): Aggregated metric tables (`phase1_*`, `phase1_6_*`, `phase1_7_*`, `phase1_8_*`, `phase1_9_*`, `phase2_*`, `phase3a_*`, `phase3b_*`, `phase3c_*`, `phase4a_brats_*`, `phase4a_external_*`, `phase4b_*`, `phase4c_*`), frozen model JSONs, protocol locks, DL provenance (`phase3b_model_provenance.csv`, `phase4c_dl_checkpoint_verifications.json`), and unavailable-model disclosure (`phase3b_unavailable_models.json`).
  - `*_overall.csv` / `phase4a_*_overall_summary.csv` evaluates against **clean noise-free ground-truth source images** `(A, B)` (filter `reference=clean` where both references appear).
  - `*_vs_noisy.csv` / `*_vs_noisy_inputs.csv` evaluates against degraded inputs `(A_n, B_n)` to diagnose noisy reference bias, complemented by `phase4c_*_noisy_bias_full.csv` (source-specific NMI shift on the more corrupted input across all 14 comparators).
  - `tables/phase3a_condition/` and `tables/phase3b_condition/` hold per-condition CSV breakdowns.
- [`figures/`](figures/): Vector PDF/SVG and PNG figures grouped by phase (`phase1/`, `phase1_6/`, `phase1_7/`, `phase1_8/`, `phase1_9/`, `phase2/`, `phase3a/`, `phase3b/`, `phase3c/`, `phase4a/`, `phase4b/`).
- [`patient_scores/`](patient_scores/): Subject/slice/condition-level metric rows (`phase1_*`, `phase1_7_task2_regret_per_case.csv`, `phase3a_*`, `phase3b_*`, `phase4a_brats_*`, `phase4a_external_*`, `phase4b_*`, `phase4c_*`, and [`GF-Ridge_GFF_NMI_Diagnostic.csv`](patient_scores/GF-Ridge_GFF_NMI_Diagnostic.csv)).
- [`statistical_analysis/`](statistical_analysis/): Paired Wilcoxon signed-rank tests, Holm-Bonferroni adjusted *p*-values, win/loss counts, and paired bootstrap 95% confidence intervals (`SEED=771`, including `phase4a_brats_paired_statistics.csv` and `phase4a_external_paired_statistics.csv`).
- [`timing/`](timing/): Single-thread `256x256` CPU benchmarks (`phase1_6`, `phase1_7`, `phase1_8`, `phase1_9`, `phase3c_timing_summary.csv`, `phase3c_timing_per_case.csv`) and Phase 3B GPU (`Tesla T4`) vs. CPU comparisons (`phase3b_timing_benchmark.csv`, `phase3b_hardware_info.json`).
- [`reports/`](reports/): Phase narrative summaries and JSON manifests (`phase1_REPORT.md` through `phase4b_README.md`, `phase4b_run_summary.json`, and `phase4c_run_summary.json`).
