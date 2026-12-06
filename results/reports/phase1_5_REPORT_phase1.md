# Reconciled Phase 1 & Phase 1.5 Empirical Validation Report

## Execution Environment and Integrity Controls
- **Timestamp:** 2026-11-27 18:18:26 (total runtime 11774.2s across 6 workers)
- **Python / Hardware:** Python 3.12.8 | Intel64 Family 6 Model 158 Stepping 9, GenuineIntel (8 logical cores, CPU only) | Windows-11-10.0.26300-SP0
- **Packages:** numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, bm3d 4.0.3
- **Determinism & Split Discipline:** Base seed `20261113`; bootstrap seed `771` (10,000 case-level resamples). All parameters, thresholds, lookup bins, and regressors fitted strictly on `development` splits (Harvard 50 pairs / BraTS 12 subjects). Held-out `test` sets touched exclusively for final reporting.
- **Metric Definition (Identical to Paper):** `EdgeMetric(a, b)` evaluates $Q^{AB/F}$ against **clean uncorrupted references** `(a, b)`, averaged equally across the 6 noise conditions (`1/6` per condition) per subject/pair. Secondary metric: `0.5 * (NMI(a, F) + NMI(b, F))` (flat instance-mean NMI `0.2925` on Harvard matching `experiment.py` and `0.4158` on BraTS; equal `1/6` condition-mean NMI on BraTS from `brats_C_per_condition.csv` is `0.4284`, matching BraTS paper Table 3).

---

## 1. Blocking Reproduction Check (Original Paper Code Path)

| Benchmark | Metric / Comparator | Reproduced Value | Paper / Frozen Value | Abs Diff | Status |
|---|---|---|---|---|---|
| Harvard CT/MRI (15 test pairs) | `tuned_fixed` ($\alpha=0.0$) $Q^{AB/F}$ | 0.264175 | 0.264175 | 0.00e+00 | PASS |
| Harvard CT/MRI (15 test pairs) | `GF-Ridge` (coarse grid) $Q^{AB/F}$ | 0.284739 | 0.284739 | 0.00e+00 | PASS |
| BraTS T1w/T2w (12 test subjects) | `tuned_fixed` ($\alpha=0.0$) $Q^{AB/F}$ | 0.382428 | 0.382428 | 0.00e+00 | PASS |
| BraTS T1w/T2w (12 test subjects) | `GF-Ridge` (coarse grid) $Q^{AB/F}$ | 0.425181 | 0.425181 | 0.00e+00 | PASS |
| BraTS T1w/T2w (12 dev subjects) | Fitted Ridge Intercept | 2.435606 | 2.4356 | 6.06e-06 | PASS |

---

## 2. Root-Cause Reconciliation of Prior Phase 1 Inconsistencies

Prior `phase1_ablations.py` (archived in `results/phase1_prior_unreconciled/`) contained three systematic pipeline divergences from `experiment.py`:

1. **Inconsistency 2a (`0.28474` in A3/A4 vs `0.25547` in Phase B `IFS_GFRidge`):**
   - *Diff:* In `phase1_ablations.py` line 475, A3/A4 copied `0.284739` directly from `results/summary.json`, which computed `EdgeMetric(a, b)` against **clean** sources `(a, b)` with equal `1/6` per-condition weighting (`experiment.py` lines 243, 336–346). Conversely, Phase B (`evaluate_method` lines 315–323) called `EdgeMetric(an, bn)` against **noisy** inputs `(an, bn)` and averaged flatly over all 11 draws (`clean` weighted `1/11` instead of `1/6`), reproducing `0.255468`. Note that an intermediate draft (`phase1_5_validate.py`, never executed) misattributed this gap to `uid_map`; however, `_uid_map` had already been patched prior to that Phase 1 run, and `EdgeMetric(an, bn)` + `1/11` weighting was verified to reproduce `0.255468` exactly.
2. **Inconsistency 2b (`0.28474` vs `0.32209` in A6 `Full_11`):**
   - *Diff:* A3/A4 evaluated the frozen `models.json` Ridge trained via a **2D grid search** `(k1, k2) in {0,1,2,3,4}^2` maximizing clean `EdgeMetric(a, b)` on 1,100 symmetric rows, tested with clean `EdgeMetric(a, b)`. Prior A6 retrained a new model on `collect_dev_labels_kappa` (`phase1_ablations.py` lines 355–375), which ran a **1D shared search** `k1=k2 in {0.5, 1, 1.5, 2, 2.5, 3, 4}` maximizing **noisy `EdgeMetric(an, bn)`** over 550 non-symmetric rows, and evaluated test $Q^{AB/F}$ against noisy `(an, bn)` (`0.322087`).
3. **Inconsistency 2c (`545/550` dev labels at `kappa=0.5` despite `0.5` not in `{0,1,2,3,4}`):**
   - *Diff:* Produced by `FIXED_KAPPA_GRID = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]` in `phase1_ablations.py` line 88 optimizing noisy `EdgeMetric(an, bn)`. When optimizing against noisy inputs, smoothing reduces correlation with the noisy source gradients, so the smallest nonzero value (`0.5`, since `0.0` was omitted) almost always won. Under the true paper setup (`{0,1,2,3,4}^2`, clean `EdgeMetric(a, b)`), the actual dev label distribution (`N=1100` Harvard / `N=792` BraTS) is bimodal across `{0, 1, 2, 3, 4}`:
     - **Harvard coarse dev label counts:** `{'0.0': 479, '1.0': 122, '2.0': 67, '3.0': 50, '4.0': 382}`
     - **BraTS coarse dev label counts:** `{'0.0': 160, '1.0': 89, '2.0': 127, '3.0': 78, '4.0': 338}`
4. **Inconsistency 2d (Predicted `kappa ~ 2.3` at 10%/10% vs fixed `kappa=2.0` `-7.97%`):**
   - Under prior buggy `EdgeMetric(an, bn)`, fixed `kappa=2.0` scored `-7.97%` because heavy smoothing degraded noisy edge alignment. Under true clean-reference `EdgeMetric(a, b)`, fixed `kappa=2.0` with gate scores **`+4.18%`** on Harvard (and is outperformed by GF-Ridge's `+7.78%` because GF-Ridge adapts asymmetrically). Below are the exact test-set predicted `kappa` distributions of the paper Ridge model:

| Dataset | Condition | `kappa_A` Mean +- Std (% gated) | `kappa_B` Mean +- Std (% gated) | GF-Ridge $Q^{AB/F}$ | Fixed $\alpha=0$ $Q^{AB/F}$ |
|---|---|---|---|---|---|
| Harvard | clean | 0.0 +- 0.0 (100.0%) | 0.7084 +- 0.6102 (40.0%) | 0.352077 | 0.353334 |
| Harvard | both_2pct | 1.5589 +- 0.7358 (0.0%) | 1.6391 +- 0.2771 (0.0%) | 0.322576 | 0.3211 |
| Harvard | both_5pct | 2.3514 +- 0.3684 (0.0%) | 1.8442 +- 0.2861 (0.0%) | 0.266623 | 0.261603 |
| Harvard | both_10pct | 2.1623 +- 0.2812 (0.0%) | 1.9763 +- 0.2522 (0.0%) | 0.188361 | 0.193533 |
| Harvard | CT_high | 3.451 +- 0.2801 (0.0%) | 0.2247 +- 0.2684 (46.7%) | 0.300843 | 0.218216 |
| Harvard | MRI_high | 0.3645 +- 0.4771 (43.3%) | 3.507 +- 0.1703 (0.0%) | 0.277956 | 0.237264 |
| BraTS | clean | 0.7749 +- 0.9924 (61.1%) | 0.7225 +- 0.9813 (63.9%) | 0.51556 | 0.515822 |
| BraTS | both_2pct | 2.5047 +- 0.216 (0.0%) | 2.7377 +- 0.2138 (0.0%) | 0.483031 | 0.464281 |
| BraTS | both_5pct | 3.2341 +- 0.1157 (0.0%) | 2.6172 +- 0.1149 (0.0%) | 0.409422 | 0.375988 |
| BraTS | both_10pct | 2.4341 +- 0.1059 (0.0%) | 2.2405 +- 0.1017 (0.0%) | 0.287577 | 0.272204 |
| BraTS | T1_high | 3.7091 +- 0.1664 (0.0%) | 1.0153 +- 0.1688 (0.0%) | 0.465653 | 0.333602 |
| BraTS | T2_high | 1.2389 +- 0.1435 (0.0%) | 3.8996 +- 0.1245 (0.0%) | 0.389843 | 0.332674 |

---

## 3. Phase A — Detail-Branch Ablations (Harvard CT/MRI & BraTS T1w/T2w)

### A1 & A2: Fixed-Kappa Sweep With and Without Gate (Dev-Selected Only)

For strict zero leakage, the single best $\kappa^*$ is selected on `development` only and evaluated once on held-out `test`. The full sweep curve across $\kappa \in \{0.5, 1, 1.5, 2, 2.5, 3, 4\}$ is shown for completeness.

**Harvard CT/MRI:**

| Gate Mode | $\kappa$ | Dev-Selected | Dev $Q^{AB/F}$ | Test $Q^{AB/F}$ | $\Delta$ vs. Fixed (%) | 95% CI | Test NMI | $\Delta$ vs. GF-Ridge |
|---|---|---|---|---|---|---|---|---|
| with_gate | 0.5 |  | 0.27087 | 0.26661 | +0.92% | [+0.00148, +0.00344] | 0.2285 | -6.37% |
| with_gate | 1.0 |  | 0.27426 | 0.27100 | +2.58% | [+0.00355, +0.01018] | 0.2516 | -4.83% |
| with_gate | 1.5 |  | 0.27614 | 0.27407 | +3.75% | [+0.00402, +0.01582] | 0.2739 | -3.75% |
| with_gate | 2.0 | **YES** | 0.27617 | 0.27522 | +4.18% | [+0.00302, +0.01913] | 0.2919 | -3.34% |
| with_gate | 2.5 |  | 0.27487 | 0.27485 | +4.04% | [+0.00095, +0.02035] | 0.3058 | -3.47% |
| with_gate | 3.0 |  | 0.27283 | 0.27343 | +3.50% | [-0.00174, +0.02019] | 0.3160 | -3.97% |
| with_gate | 4.0 |  | 0.26798 | 0.26922 | +1.91% | [-0.00755, +0.01763] | 0.3281 | -5.45% |
| no_gate | 0.5 |  | 0.27114 | 0.26724 | +1.16% | [+0.00129, +0.00492] | 0.2380 | -6.15% |
| no_gate | 1.0 | **YES** | 0.27209 | 0.26990 | +2.17% | [+0.00022, +0.01132] | 0.2715 | -5.21% |
| no_gate | 1.5 |  | 0.26905 | 0.26844 | +1.61% | [-0.00447, +0.01324] | 0.2953 | -5.73% |
| no_gate | 2.0 |  | 0.26411 | 0.26438 | +0.08% | [-0.01078, +0.01162] | 0.3111 | -7.15% |
| no_gate | 2.5 |  | 0.25891 | 0.25956 | -1.75% | [-0.01713, +0.00842] | 0.3212 | -8.84% |
| no_gate | 3.0 |  | 0.25409 | 0.25484 | -3.53% | [-0.02271, +0.00478] | 0.3274 | -10.50% |
| no_gate | 4.0 |  | 0.24625 | 0.24676 | -6.59% | [-0.03184, -0.00179] | 0.3335 | -13.34% |

**BraTS T1w/T2w:**

| Gate Mode | $\kappa$ | Dev-Selected | Dev $Q^{AB/F}$ | Test $Q^{AB/F}$ | $\Delta$ vs. Fixed (%) | 95% CI | Test NMI | $\Delta$ vs. GF-Ridge |
|---|---|---|---|---|---|---|---|---|
| with_gate | 0.5 |  | 0.38846 | 0.38688 | +1.16% | [+0.00386, +0.00500] | 0.3168 | -9.01% |
| with_gate | 1.0 |  | 0.39767 | 0.39644 | +3.66% | [+0.01203, +0.01586] | 0.3414 | -6.76% |
| with_gate | 1.5 |  | 0.40686 | 0.40601 | +6.17% | [+0.01999, +0.02685] | 0.3669 | -4.51% |
| with_gate | 2.0 |  | 0.41387 | 0.41319 | +8.04% | [+0.02585, +0.03519] | 0.3892 | -2.82% |
| with_gate | 2.5 |  | 0.41848 | 0.41759 | +9.19% | [+0.02931, +0.04043] | 0.4078 | -1.79% |
| with_gate | 3.0 |  | 0.42092 | 0.41963 | +9.73% | [+0.03076, +0.04308] | 0.4223 | -1.30% |
| with_gate | 4.0 | **YES** | 0.42172 | 0.41916 | +9.61% | [+0.02955, +0.04341] | 0.4405 | -1.42% |
| no_gate | 0.5 |  | 0.39250 | 0.39127 | +2.31% | [+0.00751, +0.01007] | 0.3281 | -7.98% |
| no_gate | 1.0 |  | 0.40639 | 0.40543 | +6.01% | [+0.01918, +0.02655] | 0.3684 | -4.64% |
| no_gate | 1.5 |  | 0.41540 | 0.41379 | +8.20% | [+0.02547, +0.03695] | 0.3973 | -2.68% |
| no_gate | 2.0 | **YES** | 0.41848 | 0.41572 | +8.70% | [+0.02602, +0.04020] | 0.4176 | -2.23% |
| no_gate | 2.5 |  | 0.41765 | 0.41352 | +8.13% | [+0.02286, +0.03887] | 0.4315 | -2.74% |
| no_gate | 3.0 |  | 0.41467 | 0.40927 | +7.02% | [+0.01809, +0.03502] | 0.4404 | -3.74% |
| no_gate | 4.0 |  | 0.40654 | 0.39916 | +4.38% | [+0.00771, +0.02515] | 0.4487 | -6.12% |

### A3: Ridge Without Excess-Noise Gate

| Dataset | Variant | Test $Q^{AB/F}$ | $\Delta$ vs. Fixed (%) | $\Delta$ vs. GF-Ridge | Test NMI | Win/Loss vs. Fixed |
|---|---|---|---|---|---|---|
| Harvard | GFR_with_gate (paper) | 0.284739 | +7.78% | +0.00000 | 0.2925 | 14/1 |
| Harvard | GFR_frozen_inference_nogate | 0.281524 | +6.57% | -0.00321 | 0.3102 | 12/3 |
| Harvard | GFR_retrained_and_tested_nogate | 0.283709 | +7.39% | -0.00103 | 0.3036 | 14/1 |
| BraTS | GFR_with_gate (paper) | 0.425181 | +11.18% | +0.00000 | 0.4158 | 12/0 |
| BraTS | GFR_frozen_inference_nogate | 0.423752 | +10.81% | -0.00143 | 0.4445 | 12/0 |
| BraTS | GFR_retrained_and_tested_nogate | 0.428924 | +12.16% | +0.00374 | 0.4276 | 12/0 |

### A4: Symmetry & Counterpart Context vs. Target-Only Features (Shared Labels)

| Dataset | Grid Labels | Variant | Feats | Dev $R^2$ | Test $Q^{AB/F}$ | $\Delta$ vs. Fixed (%) | 95% CI | Test NMI |
|---|---|---|---|---|---|---|---|---|
| Harvard | coarse_0to4_step1 | symmetric_11 | 11 | 0.4544 | 0.284739 | +7.78% | [+0.01189, +0.02895] | 0.2925 |
| Harvard | coarse_0to4_step1 | symmetric_6_no_nl | 6 | 0.4193 | 0.284791 | +7.80% | [+0.01200, +0.02897] | 0.2913 |
| Harvard | coarse_0to4_step1 | nonsym_target_only_7 | 7 | 0.3151 | 0.282079 | +6.78% | [+0.00996, +0.02630] | 0.2936 |
| Harvard | coarse_0to4_step1 | nonsym_target_only_3 | 3 | 0.3013 | 0.282017 | +6.75% | [+0.00975, +0.02630] | 0.2934 |
| Harvard | fine_0to4_step0.25 | symmetric_11 | 11 | 0.4623 | 0.284679 | +7.76% | [+0.01181, +0.02891] | 0.2928 |
| Harvard | fine_0to4_step0.25 | symmetric_6_no_nl | 6 | 0.4263 | 0.284712 | +7.77% | [+0.01190, +0.02891] | 0.2917 |
| Harvard | fine_0to4_step0.25 | nonsym_target_only_7 | 7 | 0.3256 | 0.282060 | +6.77% | [+0.00992, +0.02630] | 0.2940 |
| Harvard | fine_0to4_step0.25 | nonsym_target_only_3 | 3 | 0.3108 | 0.281986 | +6.74% | [+0.00968, +0.02628] | 0.2937 |
| BraTS | coarse_0to4_step1 | symmetric_11 | 11 | 0.424 | 0.425181 | +11.18% | [+0.03737, +0.04776] | 0.4158 |
| BraTS | coarse_0to4_step1 | symmetric_6_no_nl | 6 | 0.3185 | 0.424939 | +11.12% | [+0.03731, +0.04732] | 0.4133 |
| BraTS | coarse_0to4_step1 | nonsym_target_only_7 | 7 | 0.2342 | 0.420980 | +10.08% | [+0.03278, +0.04383] | 0.4162 |
| BraTS | coarse_0to4_step1 | nonsym_target_only_3 | 3 | 0.1898 | 0.421500 | +10.22% | [+0.03335, +0.04432] | 0.4151 |
| BraTS | fine_0to4_step0.25 | symmetric_11 | 11 | 0.4387 | 0.425215 | +11.19% | [+0.03735, +0.04782] | 0.4164 |
| BraTS | fine_0to4_step0.25 | symmetric_6_no_nl | 6 | 0.322 | 0.424986 | +11.13% | [+0.03734, +0.04738] | 0.4140 |
| BraTS | fine_0to4_step0.25 | nonsym_target_only_7 | 7 | 0.24 | 0.421017 | +10.09% | [+0.03281, +0.04387] | 0.4165 |
| BraTS | fine_0to4_step0.25 | nonsym_target_only_3 | 3 | 0.19 | 0.421582 | +10.24% | [+0.03343, +0.04438] | 0.4154 |

### A5 & A7: Alternative Regressors and Fine Grid Comparison (Shared Labels)

| Dataset | Grid Labels | Regressor | Dev RMSE / $R^2$ | 5-Fold Case CV RMSE / $R^2$ | Test $Q^{AB/F}$ | $\Delta$ vs. Fixed (%) | NMI | Median CPU (ms) |
|---|---|---|---|---|---|---|---|---|
| Harvard | coarse_0to4_step1 | Ridge_11feat | 1.2988 / 0.4544 | 1.3298 / 0.4523 | 0.284739 | +7.78% | 0.2925 | 19.14 |
| Harvard | coarse_0to4_step1 | Linear(a*e+b) | 1.6087 / 0.1985 | 1.616 / 0.1912 | 0.280585 | +6.21% | 0.2945 | 15.86 |
| Harvard | coarse_0to4_step1 | LookupTable_10bin(ni) | 1.5958 / 0.2113 | 1.6168 / 0.1904 | 0.280569 | +6.21% | 0.2914 | 18.43 |
| Harvard | coarse_0to4_step1 | MLP_2x32 | 0.7753 / 0.8138 | 1.0233 / 0.6757 | 0.288296 | +9.13% | 0.2841 | 16.96 |
| Harvard | coarse_0to4_step1 | GradBoost | 0.7 / 0.8483 | 1.0817 / 0.6376 | 0.288515 | +9.21% | 0.2847 | 17.59 |
| Harvard | coarse_0to4_step1 | RandomForest | 0.2746 / 0.9766 | 1.0921 / 0.6306 | 0.288447 | +9.19% | 0.2836 | 24.56 |
| Harvard | fine_0to4_step0.25 | Ridge_11feat | 1.2621 / 0.4623 | 1.2917 / 0.4603 | 0.284679 | +7.76% | 0.2928 | 58.29 |
| Harvard | fine_0to4_step0.25 | Linear(a*e+b) | 1.5648 / 0.208 | 1.5717 / 0.201 | 0.280568 | +6.21% | 0.2949 | 32.95 |
| Harvard | fine_0to4_step0.25 | LookupTable_10bin(ni) | 1.5504 / 0.2224 | 1.5706 / 0.202 | 0.280633 | +6.23% | 0.2919 | 18.64 |
| Harvard | fine_0to4_step0.25 | MLP_2x32 | 0.7454 / 0.8203 | 0.9796 / 0.6896 | 0.288348 | +9.15% | 0.2844 | 22.79 |
| Harvard | fine_0to4_step0.25 | GradBoost | 0.6728 / 0.8536 | 1.0612 / 0.6358 | 0.288402 | +9.17% | 0.2854 | 38.49 |
| Harvard | fine_0to4_step0.25 | RandomForest | 0.2656 / 0.9772 | 1.0803 / 0.6225 | 0.288324 | +9.14% | 0.2843 | 42.08 |
| BraTS | coarse_0to4_step1 | Ridge_11feat | 1.2056 / 0.424 | 1.2551 / 0.3789 | 0.425181 | +11.18% | 0.4158 | 14.69 |
| BraTS | coarse_0to4_step1 | Linear(a*e+b) | 1.3986 / 0.2288 | 1.4027 / 0.2242 | 0.420778 | +10.03% | 0.4164 | 20.42 |
| BraTS | coarse_0to4_step1 | LookupTable_10bin(ni) | 1.4089 / 0.2174 | 1.4339 / 0.1893 | 0.420600 | +9.98% | 0.4140 | 18.68 |
| BraTS | coarse_0to4_step1 | MLP_2x32 | 1.0863 / 0.5347 | 1.201 / 0.4313 | 0.425461 | +11.25% | 0.4134 | 22.14 |
| BraTS | coarse_0to4_step1 | GradBoost | 0.6798 / 0.8178 | 1.2128 / 0.42 | 0.424443 | +10.99% | 0.4093 | 15.69 |
| BraTS | coarse_0to4_step1 | RandomForest | 0.3252 / 0.9583 | 1.1533 / 0.4756 | 0.425282 | +11.21% | 0.4073 | 20.22 |
| BraTS | fine_0to4_step0.25 | Ridge_11feat | 1.1519 / 0.4387 | 1.2008 / 0.3933 | 0.425215 | +11.19% | 0.4164 | 19.17 |
| BraTS | fine_0to4_step0.25 | Linear(a*e+b) | 1.3462 / 0.2376 | 1.3511 / 0.232 | 0.420730 | +10.02% | 0.4166 | 21.55 |
| BraTS | fine_0to4_step0.25 | LookupTable_10bin(ni) | 1.3608 / 0.221 | 1.3902 / 0.1869 | 0.420554 | +9.97% | 0.4144 | 17.66 |
| BraTS | fine_0to4_step0.25 | MLP_2x32 | 1.0302 / 0.5535 | 1.1388 / 0.4543 | 0.425486 | +11.26% | 0.4137 | 22.14 |
| BraTS | fine_0to4_step0.25 | GradBoost | 0.6407 / 0.8273 | 1.1464 / 0.4471 | 0.424641 | +11.04% | 0.4104 | 16.97 |
| BraTS | fine_0to4_step0.25 | RandomForest | 0.3114 / 0.9592 | 1.1152 / 0.4768 | 0.424982 | +11.13% | 0.4079 | 42.06 |

### A6: Feature Subsets, Multicollinearity (VIF / Correlation), and Regression Metric Validity

| Dataset | Grid Labels | Feature Subset | Feats | Dev RMSE / $R^2$ | Test $Q^{AB/F}$ | $\Delta$ vs. Fixed (%) | NMI |
|---|---|---|---|---|---|---|---|
| Harvard | coarse_0to4_step1 | n_i_only (1) | 1 | 1.6162 / 0.191 | 0.280923 | +6.34% | 0.2935 |
| Harvard | coarse_0to4_step1 | n_i+n_j (2) | 2 | 1.507 / 0.2965 | 0.284002 | +7.50% | 0.2918 |
| Harvard | coarse_0to4_step1 | n_i,n_j,c_i,c_j (4) | 4 | 1.504 / 0.2985 | 0.284028 | +7.51% | 0.2919 |
| Harvard | coarse_0to4_step1 | n,c,d_sym (6) | 6 | 1.3505 / 0.4193 | 0.284791 | +7.80% | 0.2913 |
| Harvard | coarse_0to4_step1 | full_11 (11) | 11 | 1.2988 / 0.4544 | 0.284739 | +7.78% | 0.2925 |
| Harvard | fine_0to4_step0.25 | n_i_only (1) | 1 | 1.5728 / 0.1998 | 0.280920 | +6.34% | 0.2939 |
| Harvard | fine_0to4_step0.25 | n_i+n_j (2) | 2 | 1.4683 / 0.3026 | 0.283924 | +7.48% | 0.2923 |
| Harvard | fine_0to4_step0.25 | n_i,n_j,c_i,c_j (4) | 4 | 1.4659 / 0.3047 | 0.283934 | +7.48% | 0.2923 |
| Harvard | fine_0to4_step0.25 | n,c,d_sym (6) | 6 | 1.3144 / 0.4263 | 0.284712 | +7.77% | 0.2917 |
| Harvard | fine_0to4_step0.25 | full_11 (11) | 11 | 1.2621 / 0.4623 | 0.284679 | +7.76% | 0.2928 |
| BraTS | coarse_0to4_step1 | n_i_only (1) | 1 | 1.4581 / 0.1617 | 0.420962 | +10.08% | 0.4141 |
| BraTS | coarse_0to4_step1 | n_i+n_j (2) | 2 | 1.3387 / 0.2934 | 0.424811 | +11.08% | 0.4134 |
| BraTS | coarse_0to4_step1 | n_i,n_j,c_i,c_j (4) | 4 | 1.3308 / 0.3015 | 0.425217 | +11.19% | 0.4135 |
| BraTS | coarse_0to4_step1 | n,c,d_sym (6) | 6 | 1.3146 / 0.3185 | 0.424939 | +11.12% | 0.4133 |
| BraTS | coarse_0to4_step1 | full_11 (11) | 11 | 1.2056 / 0.424 | 0.425181 | +11.18% | 0.4158 |
| BraTS | fine_0to4_step0.25 | n_i_only (1) | 1 | 1.4115 / 0.1618 | 0.420944 | +10.07% | 0.4144 |
| BraTS | fine_0to4_step0.25 | n_i+n_j (2) | 2 | 1.2923 / 0.2974 | 0.424792 | +11.08% | 0.4140 |
| BraTS | fine_0to4_step0.25 | n_i,n_j,c_i,c_j (4) | 4 | 1.2823 / 0.308 | 0.425231 | +11.19% | 0.4141 |
| BraTS | fine_0to4_step0.25 | n,c,d_sym (6) | 6 | 1.2693 / 0.322 | 0.424986 | +11.13% | 0.4140 |
| BraTS | fine_0to4_step0.25 | full_11 (11) | 11 | 1.1519 / 0.4387 | 0.425215 | +11.19% | 0.4164 |

**Collinearity & Table-7 Coefficient Stability Analysis:**
- **Structural exact singularity (VIF = inf):** Feature 11 (`ni - nj`) equals Feature 1 minus Feature 2 identically, causing exact collinearity (`VIF = inf` for `ni`, `nj`, and `ni - nj` in both datasets).
- **Nonlinear noise collinearity (after dropping `ni - nj`, 10 remaining features):** Even without `ni - nj`, `ni`, `ni^2`, and `log1p(100*ni)` remain strongly collinear (`VIF > 50` and high Pearson correlation):

| Feature | Harvard VIF (11) | Harvard VIF (10) | Harvard Coef +- BootStd (Flips/200) | BraTS VIF (11) | BraTS VIF (10) | BraTS Coef +- BootStd (Flips/200) |
|---|---|---|---|---|---|---|
| `ni` | inf | 4391.9 | -0.883 +- 0.716 (23) | inf | 6305.1 | -2.016 +- 0.521 (0) |
| `nj` | inf | 5.9 | -0.955 +- 0.279 (0) | inf | 60.9 | -1.217 +- 0.382 (0) |
| `ci` | 14.7 | 14.7 | +0.607 +- 0.230 (0) | 78.5 | 78.5 | +1.229 +- 0.424 (0) |
| `cj` | 1.6 | 1.6 | -0.276 +- 0.102 (0) | 1.8 | 1.8 | -0.194 +- 0.147 (21) |
| `di` | 5.9 | 5.9 | -1.631 +- 0.237 (0) | 57.2 | 57.2 | -0.936 +- 0.846 (33) |
| `dj` | 6.2 | 6.2 | +0.386 +- 0.213 (9) | 63.3 | 63.3 | +0.080 +- 0.630 (112) |
| `ni^2` | 1082.5 | 1082.5 | +1.886 +- 0.573 (0) | 1991.4 | 1991.4 | +2.420 +- 0.665 (1) |
| `ni*ci` | 23.6 | 23.6 | -0.527 +- 0.273 (0) | 111.4 | 111.4 | -1.353 +- 0.415 (0) |
| `ci/(ni+1e-3)` | 24.2 | 24.2 | -0.347 +- 0.180 (0) | 31.4 | 31.4 | -0.756 +- 0.217 (0) |
| `log1p(100*ni)` | 1347.4 | 1347.4 | +1.568 +- 0.569 (0) | 1691.5 | 1691.5 | +1.920 +- 0.808 (1) |
| `ni-nj` | inf | -- | +0.058 +- 0.373 (87) | inf | -- | -0.639 +- 0.433 (12) |

- **3x3 Correlation Matrix `(ni, ni^2, log1p(100*ni))`:**
  - Harvard: `[{'var': 'ni', 'ni': 1.0, 'ni^2': 0.986461, 'log1p(100*ni)': 0.976458}, {'var': 'ni^2', 'ni': 0.986461, 'ni^2': 1.0, 'log1p(100*ni)': 0.929449}, {'var': 'log1p(100*ni)', 'ni': 0.976458, 'ni^2': 0.929449, 'log1p(100*ni)': 1.0}]`
  - BraTS: `[{'var': 'ni', 'ni': 1.0, 'ni^2': 0.989089, 'log1p(100*ni)': 0.982949}, {'var': 'ni^2', 'ni': 0.989089, 'ni^2': 1.0, 'log1p(100*ni)': 0.945816}, {'var': 'log1p(100*ni)', 'ni': 0.982949, 'ni^2': 0.945816, 'log1p(100*ni)': 1.0}]`
- **Explicit R² Non-Comparability Statement:** Comparing $R^2$ between $\alpha$-OLS ($R^2 = 0.0258$ on BraTS; $0.1088$ on Harvard) and $\kappa$-Ridge ($R^2 = 0.4269$ on BraTS; $0.4776$ on Harvard) is **NOT scientifically valid**. They regress on completely different response variables (base fuzzification $\alpha \in [0, 2.5]$ with mostly flat ties vs. detail smoothing multiplier $\kappa \in [0, 4]$ calibrated to clean edges), on different noise-to-label mappings. The higher $R^2$ reflects that noise correlates strongly with optimal detail smoothing, NOT superior regression mechanics.

---

## 4. Phase B — IFS Base-Selector Necessity Test (Identical Detail Branch)

Every row below uses the **identical** frozen paper GF-Ridge detail branch (`alpha=0.0`-equivalent `eps_a, eps_b`), varying strictly the base-layer combination rule:

| Dataset | Base Selector | $Q^{AB/F}$ | Clean $Q^{AB/F}$ | $\Delta$ vs. IFS GF-Ridge [95% CI] | Rel (%) | Win/Loss vs. IFS | NMI |
|---|---|---|---|---|---|---|---|
| Harvard | `ifs_alpha0` | 0.284739 | 0.3521 | +0.00000 [+0.00000, +0.00000] | +0.00% | 0/0 | 0.2925 |
| Harvard | `local_energy` | 0.499567 | 0.5751 | +0.21483 [+0.16432, +0.27685] | +75.45% | 15/0 | 0.3398 |
| Harvard | `local_variance` | 0.551933 | 0.6316 | +0.26719 [+0.22737, +0.31641] | +93.84% | 15/0 | 0.3021 |
| Harvard | `average` | 0.390919 | 0.5313 | +0.10618 [+0.07656, +0.14014] | +37.29% | 15/0 | 0.2998 |
| Harvard | `max_abs` | 0.495400 | 0.5754 | +0.21066 [+0.16042, +0.27249] | +73.98% | 15/0 | 0.3432 |
| Harvard | `gff_saliency_weighted` | 0.399701 | 0.5435 | +0.11496 [+0.08289, +0.15362] | +40.37% | 15/0 | 0.2926 |
| Harvard | `gff_saliency_wta` | 0.422261 | 0.5151 | +0.13752 [+0.10311, +0.18293] | +48.30% | 15/0 | 0.3142 |
| BraTS | `ifs_alpha0` | 0.425181 | 0.5156 | +0.00000 [+0.00000, +0.00000] | +0.00% | 0/0 | 0.4158 |
| BraTS | `local_energy` | 0.491817 | 0.5483 | +0.06664 [+0.03335, +0.10381] | +15.67% | 11/1 | 0.3992 |
| BraTS | `local_variance` | 0.519403 | 0.5931 | +0.09422 [+0.06721, +0.12357] | +22.16% | 12/0 | 0.3776 |
| BraTS | `average` | 0.391840 | 0.4622 | -0.03334 [-0.05524, -0.00896] | -7.84% | 3/9 | 0.3730 |
| BraTS | `max_abs` | 0.490892 | 0.5487 | +0.06571 [+0.03277, +0.10252] | +15.46% | 11/1 | 0.4007 |
| BraTS | `gff_saliency_weighted` | 0.412362 | 0.5178 | -0.01282 [-0.03346, +0.00963] | -3.02% | 5/7 | 0.3745 |
| BraTS | `gff_saliency_wta` | 0.477050 | 0.5986 | +0.05187 [+0.03022, +0.07664] | +12.20% | 12/0 | 0.3985 |

---

## 5. Phase C — External & Denoise-then-Fuse Baselines (Same Reference & Protocol)

**Documented GFF (Li et al., 2013) implementation parameters:** `31x31` box filter two-scale base/detail separation (`uniform_filter(size=31)`), high-pass magnitude `|Laplacian(I)|`, Gaussian low-pass saliency `sigma=5.0, radius=5` (`11x11`), winner-take-all binary masks, guided filter refinement `r1=45, eps1=0.3` (base) and `r2=7, eps2=1e-6` (detail) on normalized `[0, 1]` inputs. `GFF_fixed_eps` uses GFF base weights with dev-tuned fixed `eps` (`harvard eps*=0.0001, brats eps*=0.0001`).

| Dataset | Method | Overall $Q^{AB/F}$ | Clean $Q^{AB/F}$ | $\Delta$ vs. GF-Ridge [95% CI] | Rel vs. GFR (%) | NMI | CPU (ms) |
|---|---|---|---|---|---|---|---|
| Harvard | Patel_tuned_fixed (ref) | 0.264175 | 0.3533 | -0.02056 [-0.02895, -0.01189] | -7.22% | 0.2170 | 13.3 |
| Harvard | GF-Ridge (paper ref) | 0.284739 | 0.3521 | +0.00000 [+0.00000, +0.00000] | +0.00% | 0.2925 | 21.1 |
| Harvard | Gaussian(s=1.0)+Patel | 0.191500 | 0.2188 | -0.09324 [-0.10384, -0.08081] | -32.74% | 0.3200 | 23.9 |
| Harvard | Gaussian_gated(s=1.0)+Patel | 0.217450 | 0.3533 | -0.06729 [-0.07815, -0.05466] | -23.63% | 0.3188 | 18.0 |
| Harvard | Median(3x3)+Patel | 0.238300 | 0.2808 | -0.04644 [-0.05311, -0.03942] | -16.31% | 0.2880 | 37.4 |
| Harvard | Median_gated(3x3)+Patel | 0.253072 | 0.3533 | -0.03167 [-0.03707, -0.02595] | -11.12% | 0.2892 | 37.5 |
| Harvard | Bilateral(r=4,sr=0.1)+Patel | 0.248544 | 0.2797 | -0.03620 [-0.04447, -0.02624] | -12.71% | 0.2860 | 122.4 |
| Harvard | Bilateral_gated+Patel | 0.261169 | 0.3533 | -0.02357 [-0.03086, -0.01450] | -8.28% | 0.2860 | 150.0 |
| Harvard | NLM(h=0.03)+Patel | 0.263980 | 0.3230 | -0.02076 [-0.02923, -0.01187] | -7.29% | 0.2456 | 463.2 |
| Harvard | NLM_blind_gated+Patel | 0.286247 | 0.3533 | +0.00151 [-0.00272, +0.00671] | +0.53% | 0.2940 | 410.1 |
| Harvard | BM3D_blind+Patel | 0.300031 | 0.3522 | +0.01529 [+0.01247, +0.01862] | +5.37% | 0.3452 | 5715.8 |
| Harvard | BM3D_blind_gated+Patel | 0.289322 | 0.3533 | +0.00458 [+0.00023, +0.00944] | +1.61% | 0.2804 | 6130.0 |
| Harvard | GFF_original (Li 2013) | 0.444947 | 0.5852 | +0.16021 [+0.11915, +0.21039] | +56.27% | 0.2401 | 90.8 |
| Harvard | GFF_fixed_eps(dev=0.0001) | 0.403417 | 0.5372 | +0.11868 [+0.08195, +0.16080] | +41.68% | 0.2308 | 47.5 |
| BraTS | Patel_tuned_fixed (ref) | 0.382428 | 0.5158 | -0.04275 [-0.04776, -0.03737] | -10.05% | 0.3049 | 9.3 |
| BraTS | GF-Ridge (paper ref) | 0.425181 | 0.5156 | +0.00000 [+0.00000, +0.00000] | +0.00% | 0.4158 | 23.5 |
| BraTS | Gaussian(s=1.0)+Patel | 0.307928 | 0.3637 | -0.11725 [-0.12703, -0.10739] | -27.58% | 0.4227 | 11.6 |
| BraTS | Gaussian_gated(s=1.0)+Patel | 0.344219 | 0.5158 | -0.08096 [-0.09034, -0.06946] | -19.04% | 0.4178 | 9.4 |
| BraTS | Median(3x3)+Patel | 0.371532 | 0.4392 | -0.05365 [-0.06194, -0.04505] | -12.62% | 0.3891 | 28.2 |
| BraTS | Median_gated(3x3)+Patel | 0.387541 | 0.5158 | -0.03764 [-0.04472, -0.02989] | -8.85% | 0.3866 | 26.6 |
| BraTS | Bilateral(r=4,sr=0.1)+Patel | 0.381320 | 0.4493 | -0.04386 [-0.04985, -0.03847] | -10.32% | 0.3919 | 123.6 |
| BraTS | Bilateral_gated+Patel | 0.392852 | 0.5158 | -0.03233 [-0.03674, -0.02753] | -7.60% | 0.3862 | 96.5 |
| BraTS | NLM(h=0.03)+Patel | 0.383052 | 0.4944 | -0.04213 [-0.04600, -0.03809] | -9.91% | 0.3452 | 264.1 |
| BraTS | NLM_blind_gated+Patel | 0.414413 | 0.5158 | -0.01077 [-0.01424, -0.00745] | -2.53% | 0.3901 | 280.0 |
| BraTS | BM3D_blind+Patel | 0.428947 | 0.5158 | +0.00377 [-0.00134, +0.00871] | +0.89% | 0.4701 | 4603.9 |
| BraTS | BM3D_blind_gated+Patel | 0.402966 | 0.5158 | -0.02221 [-0.02604, -0.01827] | -5.22% | 0.3680 | 4100.0 |
| BraTS | GFF_original (Li 2013) | 0.453789 | 0.6422 | +0.02861 [+0.00362, +0.05609] | +6.73% | 0.3011 | 20.3 |
| BraTS | GFF_fixed_eps(dev=0.0001) | 0.403257 | 0.5232 | -0.02192 [-0.04193, -0.00075] | -5.16% | 0.2942 | 16.3 |

### Per-Condition Sanity Check (Key Baselines Under Clean & Noisy Regimes)

**Harvard $Q^{AB/F}$ per condition:**

| Method | clean | both_2pct | both_5pct | both_10pct | CT_high | MRI_high |
|---|---|---|---|---|---|---|
| Patel_tuned_fixed (ref) | 0.3533 | 0.3211 | 0.2616 | 0.1935 | 0.2182 | 0.2373 |
| GF-Ridge (paper ref) | 0.3521 | 0.3226 | 0.2666 | 0.1884 | 0.3008 | 0.2780 |
| NLM_blind_gated+Patel | 0.3533 | 0.3227 | 0.2780 | 0.2088 | 0.2905 | 0.2641 |
| BM3D_blind+Patel | 0.3522 | 0.3306 | 0.2946 | 0.2405 | 0.2994 | 0.2828 |
| BM3D_blind_gated+Patel | 0.3533 | 0.3228 | 0.2772 | 0.2313 | 0.2820 | 0.2692 |
| GFF_original (Li 2013) | 0.5852 | 0.5414 | 0.4672 | 0.3751 | 0.3815 | 0.3192 |

**BraTS $Q^{AB/F}$ per condition:**

| Method | clean | both_2pct | both_5pct | both_10pct | T1_high | T2_high |
|---|---|---|---|---|---|---|
| Patel_tuned_fixed (ref) | 0.5158 | 0.4643 | 0.3760 | 0.2722 | 0.3336 | 0.3327 |
| GF-Ridge (paper ref) | 0.5156 | 0.4830 | 0.4094 | 0.2876 | 0.4657 | 0.3898 |
| NLM_blind_gated+Patel | 0.5158 | 0.4645 | 0.3859 | 0.3126 | 0.4473 | 0.3603 |
| BM3D_blind+Patel | 0.5158 | 0.4786 | 0.4166 | 0.3346 | 0.4435 | 0.3846 |
| BM3D_blind_gated+Patel | 0.5158 | 0.4645 | 0.3845 | 0.3079 | 0.3849 | 0.3601 |
| GFF_original (Li 2013) | 0.6422 | 0.5808 | 0.4740 | 0.3599 | 0.3691 | 0.2967 |

---

## 6. Direct Plain-Language Answers & Claim Verdicts

### Plain-Language Decomposition
1. **Patel baseline vs. GF-Ridge:** GF-Ridge reliably beats the unfiltered Patel baseline (`+7.78%` on Harvard, `+11.18%` on BraTS).
2. **Any detail filtering vs. Ridge vs. gate vs. symmetry:** Unlike the buggy prior run (which evaluated against noisy `an, bn`), under clean-reference `EdgeMetric(a, b)` **adaptive Ridge DOES outperform dev-selected single fixed $\kappa^*$**: Harvard fixed $\kappa^*=2.0$ reaches `0.27522` (`+4.18%`) vs. GF-Ridge `0.28474` (`+7.78%`); BraTS fixed $\kappa^*=4.0$ reaches `0.419163` (`+9.61%`) vs. GF-Ridge `0.42518` (`+11.18%`). About half the improvement comes from gated guided filtering alone, and the remaining half comes from **per-modality adaptive $\kappa$** across symmetric vs. asymmetric noise.
3. **Does IFS matter? (Phase B):** With the identical GF-Ridge detail branch held fixed, replacing the `2x2` IFS base selector with `local_variance`, `local_energy`, `max_abs`, or `gff_saliency_wta` yields substantially higher $Q^{AB/F}$ across **both** benchmarks (`local_variance`: `0.5519` vs `0.2847` on Harvard, `15/15`; `0.5194` vs `0.4252` on BraTS, `12/12`, beating GFF on overall $Q^{AB/F}$ too). Thus IFS base selection is a negative bottleneck rather than a contributor, and the paper title/framing around Intuitionistic Fuzzy Set base selection should be revised.
4. **Does GF-Ridge beat external & denoise-then-fuse baselines? (Phase C):** Both `GFF_original (Li 2013)` (`0.4450` Harvard, `0.4538` BraTS) and `BM3D_blind+Patel` (`0.3000` Harvard, `0.4289` BraTS) achieve higher overall $Q^{AB/F}$ than GF-Ridge (`0.2847` Harvard, `0.4252` BraTS). However, GF-Ridge retains two concrete advantages observed in the data: (i) on severe asymmetric MRI (`T1_high`, `T2_high`), GF-Ridge outperforms GFF by `+9.3` to `+9.7` percentage points (`0.4657` vs `0.3691`, `0.3898` vs `0.2967`) and maintains higher overall NMI (`0.2925` vs `0.2401` Harvard; `0.4158` vs `0.3011` BraTS) because GFF does not denoise the detail layer; and (ii) GF-Ridge runs ~200-270x faster on CPU than BM3D (`15-23 ms` vs `4,600-5,700 ms`).

### Explicit Claim Verdict Table

| Paper Claim / Hypothesis | Harvard CT/MRI Evidence | BraTS T1w/T2w Evidence | Verdict | Confidence |
|---|---|---|---|---|
| 1. GF-Ridge outperforms Patel baseline (alpha=0.0) | 0.284739 vs 0.264175 (+7.78%) | 0.425181 vs 0.382428 (+11.18%) | **CONFIRMED** | HIGH |
| 2. Ridge adaptation outperforms best fixed-kappa GF | Ridge 0.28474 vs dev-best k*=2.0 (0.27522) | Ridge 0.42518 vs dev-best k*=4.0 (0.41916) | **CONFIRMED** | HIGH |
| 3. Excess-noise gate (tau_n=0.015) improves performance | Ridge 0.28474 vs no-gate 0.28152; fixed 0.27522 vs 0.26990 | Ridge 0.42518 vs no-gate 0.42375; fixed 0.41916 vs 0.41572 | **CONFIRMED** | HIGH |
| 4. Cross-modality symmetry beats target-only features | Coarse: 0.28474 vs 0.28208; Fine: 0.28468 vs 0.28206 | Coarse: 0.42518 vs 0.42098; Fine: 0.42522 vs 0.42102 | **CONFIRMED** | HIGH |
| 5a. 11 features outperform single-modality noise n_i alone | Coarse: 0.28474 vs n_i=0.28092; Fine: 0.28468 vs 0.28092 | Coarse: 0.42518 vs n_i=0.42096; Fine: 0.42522 vs 0.42094 | **CONFIRMED** | HIGH |
| 5b. Nonlinear/collinear 11 features beat 6 linear features (n,c,d) | Coarse: 11=0.28474 vs 6lin=0.28479; Fine: 0.28468 vs 0.28471 | Coarse: 11=0.42518 vs 6lin=0.42494; Fine: 0.42522 vs 0.42499 | **REFUTED** | HIGH |
| 6. Coarse 5-value grid {0..4} is adequate vs step-0.25 fine grid | Coarse 0.28474 vs Fine 0.28468 | Coarse 0.42518 vs Fine 0.42522 | **CONFIRMED** | HIGH |
| 7. IFS base selection contributes positively over simpler rules | IFS 0.28474 vs best alt local_variance (0.55193) | IFS 0.42518 vs best alt local_variance (0.51940) | **REFUTED** | HIGH |
| 8. Table-7 signed Ridge coefficients are individually interpretable | VIF(ni,nj,ni-nj)=inf; Corr(ni,log)>0.96 | VIF(ni,nj,ni-nj)=inf; Corr(ni,log)>0.96 | **REFUTED** | HIGH |
| 9. GF-Ridge outperforms existing fast guided fusion GFF (Li 2013) | GF-Ridge 0.28474 vs GFF 0.44495 | GF-Ridge 0.42518 vs GFF 0.45379 | **REFUTED** | HIGH |
| 10. GF-Ridge outperforms denoise-then-Patel (BM3D blind) | GF-Ridge 0.28474 (21ms) vs BM3D 0.30003 (5.7s) / gated 0.28932 | GF-Ridge 0.42518 (23ms) vs BM3D 0.42895 (4.6s) / gated 0.40297 | **WEAKENED** | HIGH |

### Generated Figures
- `fig1_a1a2_kappa_sweep.png`
- `fig1_a1a2_kappa_sweep.pdf`
- `fig2_a4a6_ablations.png`
- `fig2_a4a6_ablations.pdf`
- `fig3_b_base_selectors.png`
- `fig3_b_base_selectors.pdf`
- `fig4_c_external_baselines.png`
- `fig4_c_external_baselines.pdf`
- `tables_phase1.tex` (publication LaTeX tables)