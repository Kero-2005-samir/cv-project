# Experimental Validation Log

## Step 1.5 — Reconciled Dual-Benchmark Phase 1 Validation (2026-11-27 18:18:26)
- **What was run:** Blocked reproduction on Harvard (50/15) & BraTS (12/12); A1-A7 with dev-only selection & matched coarse/fine 2D label sets; Phase B base selectors sharing identical GF-Ridge detail branch; Phase C Gaussian/Median/Bilateral/NLM/BM3D(blind/gated) + Li et al. (2013) GFF + GFF-fixed-eps.
- **Key reproduction:** Harvard `tuned_fixed=0.264175`, `GF-Ridge=0.284739`; BraTS `tuned_fixed=0.382428`, `GF-Ridge=0.425181` (all matched to <1e-5).
- **Surprises & corrections:** Fixing `EdgeMetric(an, bn)` -> clean `EdgeMetric(a, b)` overturned prior A1/A4/A5 conclusions: dev-selected fixed kappa no longer beats GF-Ridge (Harvard `+4.18%` vs `+7.78%`; BraTS `+9.61%` vs `+11.18%`). However, **Phase B (IFS necessity)** and **Phase C (GFF / BM3D)** confirm major structural weaknesses in the IFS `2x2` base selector and Table-7 coefficient interpretability.
- **Full report:** `results/phase1/REPORT_phase1.md`

## Step 1.6 — Significance, Per-Base Retrain, Extended Kappa 0..8, 8-Metric Check & Clean Timing (2026-11-28 16:55:42)
- **Dev-selected bases:** Harvard `local_variance` (clip4), BraTS `local_variance` (clip8).
- **New Candidate vs GFF_original ($Q^{AB/F}$):** Harvard `0.55690` vs `0.44495` (CI `[+0.09986, +0.12552]`); BraTS `0.52695` vs `0.45379` (CI `[+0.06405, +0.08343]`).
- **Full report:** `results/phase1_6/REPORT_phase1_6.md`
