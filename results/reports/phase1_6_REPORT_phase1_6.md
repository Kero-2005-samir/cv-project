# Phase 1.6 Validation Report — Closing Methodology & Statistical Gaps

## Execution Summary & Integrity Controls
- **Timestamp:** 2026-11-28 16:55:42 (total runtime 11078.5s)
- **Hardware / Software:** Python 3.12.8 | Intel64 Family 6 Model 158 Stepping 9, GenuineIntel (8 cores) | NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1 (BM3D values loaded from Phase 1.5)
- **Determinism & Zero Leakage:** Base seed `20261113`, bootstrap seed `771` (10,000 case-level resamples). Base selection, fixed $\kappa^*$, Ridge fits, and clip choice made strictly on `development` splits; held-out `test` sets touched once for final reporting.

---

## 1. Re-Issued Claim Verdict Table (Strict CI Rule: CI Including 0 = INCONCLUSIVE)

| Claim / Hypothesis | Harvard CT/MRI (15 Pairs) | BraTS T1w/T2w (12 Subjects) | Verdict | Confidence |
|---|---|---|---|---|
| 1. GF-Ridge > Patel baseline (alpha=0.0) | d=+0.02056 (+7.78%), CI=[+0.01189,+0.02895], p=0.0004272 | d=+0.04275 (+11.18%), CI=[+0.03736,+0.04776], p=0.0004883 | **CONFIRMED** | HIGH |
| 2. Ridge adaptation > dev-selected fixed kappa* | d=+0.00952 (+3.46%), CI=[+0.00803,+0.01099], p=6.104e-05 | d=+0.00602 (+1.44%), CI=[+0.00377,+0.00861], p=0.0004883 | **CONFIRMED** | HIGH |
| 3a. Excess-noise gate > frozen inference no-gate (Ridge) | d=+0.00322 (+1.14%), CI=[+0.00129,+0.00495], p=0.006714 | d=+0.00143 (+0.34%), CI=[-0.00192,+0.00535], p=0.6772 | **INCONCLUSIVE** | MEDIUM |
| 3b. Excess-noise gate > retrained no-gate (Ridge) | d=+0.00103 (+0.36%), CI=[-0.00020,+0.00208], p=0.08325 | d=-0.00374 (-0.87%), CI=[-0.00616,-0.00064], p=0.04248 | **REFUTED** | HIGH |
| 3c. Excess-noise gate > no-gate (fixed kappa*) | d=+0.00532 (+1.97%), CI=[+0.00273,+0.00779], p=0.002625 | d=+0.00345 (+0.83%), CI=[+0.00160,+0.00553], p=0.003418 | **CONFIRMED** | HIGH |
| 4. Symmetric 11-feat > target-only 7-feat | d=+0.00266 (+0.94%), CI=[+0.00139,+0.00363], p=0.005371 | d=+0.00420 (+1.00%), CI=[+0.00346,+0.00494], p=0.0004883 | **CONFIRMED** | HIGH |
| 5a. 11-feat Ridge > single-modality n_i only | d=+0.00382 (+1.36%), CI=[+0.00272,+0.00479], p=0.0001221 | d=+0.00422 (+1.00%), CI=[+0.00330,+0.00516], p=0.0004883 | **CONFIRMED** | HIGH |
| 5b. Nonlinear 11-feat > 6 linear features (n,c,d) | d=-0.00005 (-0.02%), CI=[-0.00016,+0.00005], p=0.7615 | d=+0.00024 (+0.06%), CI=[-0.00017,+0.00069], p=0.7334 | **INCONCLUSIVE** | MEDIUM |
| 6. Fine grid (0.25) improves over coarse {0..4} | d=-0.00006 (-0.02%), CI=[-0.00010,-0.00002], p=0.008362 | d=+0.00003 (+0.01%), CI=[-0.00005,+0.00012], p=0.5186 | **REFUTED** | HIGH |
| 7. IFS base contributes positively over local_variance | LV-IFS d=+0.26719 (+93.84%), CI=[+0.22737,+0.31641], p=6.104e-05 | LV-IFS d=+0.09422 (+22.16%), CI=[+0.06721,+0.12357], p=0.0004883 | **REFUTED** | HIGH |
| 9. GF-Ridge > GFF original (Li 2013) | GFF-GFR d=+0.16021 (+56.26%), CI=[+0.11915,+0.21039], p=6.104e-05 | GFF-GFR d=+0.02861 (+6.73%), CI=[+0.00362,+0.05609], p=0.09229 | **REFUTED** | HIGH |
| 10. GF-Ridge > BM3D_blind+Patel | BM3D-GFR d=+0.01529 (+5.37%), CI=[+0.01247,+0.01862], p=nan | BM3D-GFR d=+0.00377 (+0.89%), CI=[-0.00134,+0.00871], p=nan | **INCONCLUSIVE (BraTS) / REFUTED (Harvard)** | HIGH |
| A5a. MLP_2x32 > Ridge_11feat (coarse) | d=+0.00356 (+1.25%), CI=[+0.00147,+0.00590], p=0.005371 | d=+0.00028 (+0.07%), CI=[-0.00067,+0.00124], p=0.6772 | **INCONCLUSIVE** | MEDIUM |
| A5b. GradBoost > Ridge_11feat (coarse) | d=+0.00378 (+1.33%), CI=[+0.00138,+0.00673], p=0.01025 | d=-0.00074 (-0.17%), CI=[-0.00244,+0.00092], p=0.5186 | **INCONCLUSIVE** | MEDIUM |
| A5c. RandomForest > Ridge_11feat (coarse) | d=+0.00371 (+1.30%), CI=[+0.00134,+0.00637], p=0.02155 | d=+0.00010 (+0.02%), CI=[-0.00198,+0.00217], p=1 | **INCONCLUSIVE** | MEDIUM |

### Detailed Paired Significance Tables (Holm-Corrected Within Dataset)

**Harvard CT/MRI:**

| Comparison | Mean Diff | Rel (%) | 95% Bootstrap CI | Wilcoxon p | Holm p | Cohen's $d_z$ | Rank-Bis $r$ | W/L/T | Inc 0? |
|---|---|---|---|---|---|---|---|---|---|
| 1. GF-Ridge vs Patel fixed (a=0) | +0.02056 | +7.78% | [+0.01189, +0.02895] | 0.0004272 | 0.006836 | +1.21 | +0.93 | 14/1/0 | NO |
| 2. Ridge (11f) vs Dev-fixed k*=2.0 | +0.00952 | +3.46% | [+0.00803, +0.01099] | 6.104e-05 | 0.00116 | +3.18 | +1.00 | 15/0/0 | NO |
| 3a. Gate vs Frozen No-Gate (Ridge) | +0.00322 | +1.14% | [+0.00129, +0.00495] | 0.006714 | 0.06982 | +0.88 | +0.77 | 13/2/0 | NO |
| 3b. Gate vs Retrained No-Gate (Ridge) | +0.00103 | +0.36% | [-0.00020, +0.00208] | 0.08325 | 0.2498 | +0.44 | +0.52 | 12/3/0 | YES |
| 3c. Gate (k*=2.0) vs No-Gate (k*=1.0) Fixed | +0.00532 | +1.97% | [+0.00273, +0.00779] | 0.002625 | 0.03674 | +1.04 | +0.83 | 12/3/0 | NO |
| 4a. Symmetric (11f) vs Target-Only (7f) [Coarse] | +0.00266 | +0.94% | [+0.00139, +0.00363] | 0.005371 | 0.06982 | +1.16 | +0.78 | 13/2/0 | NO |
| 4b. Symmetric (11f) vs Target-Only (7f) [Fine] | +0.00262 | +0.93% | [+0.00138, +0.00356] | 0.005371 | 0.06982 | +1.17 | +0.78 | 13/2/0 | NO |
| 4c. Symmetric (6f) vs Target-Only (3f) [Coarse] | +0.00277 | +0.98% | [+0.00166, +0.00364] | 0.0008545 | 0.01282 | +1.37 | +0.90 | 13/2/0 | NO |
| 5a. 11 feat vs n_i only [Coarse] | +0.00382 | +1.36% | [+0.00272, +0.00479] | 0.0001221 | 0.002197 | +1.82 | +0.98 | 14/1/0 | NO |
| 5b. 11 feat vs 6 linear [Coarse] | -0.00005 | -0.02% | [-0.00016, +0.00005] | 0.7615 | 1 | -0.24 | -0.10 | 9/6/0 | YES |
| 5c. 6 linear vs n_i only [Coarse] | +0.00387 | +1.38% | [+0.00285, +0.00480] | 0.0001221 | 0.002197 | +1.96 | +0.98 | 14/1/0 | NO |
| 5d. 11 feat vs 6 linear [Fine] | -0.00003 | -0.01% | [-0.00014, +0.00006] | 0.8469 | 1 | -0.16 | -0.07 | 9/6/0 | YES |
| 6. Fine Grid (0.25) vs Coarse Grid (1.0) [Ridge] | -0.00006 | -0.02% | [-0.00010, -0.00002] | 0.008362 | 0.06982 | -0.74 | -0.75 | 1/14/0 | NO |
| 7. MLP_2x32 vs Ridge_11feat [Coarse] | +0.00356 | +1.25% | [+0.00147, +0.00590] | 0.005371 | 0.06982 | +0.80 | +0.78 | 12/3/0 | NO |
| 8. GradBoost vs Ridge_11feat [Coarse] | +0.00378 | +1.33% | [+0.00138, +0.00673] | 0.01025 | 0.07178 | +0.70 | +0.73 | 11/4/0 | NO |
| 9. RandomForest vs Ridge_11feat [Coarse] | +0.00371 | +1.30% | [+0.00134, +0.00637] | 0.02155 | 0.1077 | +0.73 | +0.67 | 10/5/0 | NO |
| 10. MLP_2x32 vs Ridge_11feat [Fine] | +0.00367 | +1.29% | [+0.00153, +0.00616] | 0.005371 | 0.06982 | +0.79 | +0.78 | 12/3/0 | NO |
| 11. GradBoost vs Ridge_11feat [Fine] | +0.00372 | +1.31% | [+0.00137, +0.00658] | 0.01508 | 0.09045 | +0.71 | +0.70 | 11/4/0 | NO |
| 12. RandomForest vs Ridge_11feat [Fine] | +0.00365 | +1.28% | [+0.00136, +0.00611] | 0.02557 | 0.1077 | +0.76 | +0.65 | 10/5/0 | NO |

**BraTS T1w/T2w:**

| Comparison | Mean Diff | Rel (%) | 95% Bootstrap CI | Wilcoxon p | Holm p | Cohen's $d_z$ | Rank-Bis $r$ | W/L/T | Inc 0? |
|---|---|---|---|---|---|---|---|---|---|
| 1. GF-Ridge vs Patel fixed (a=0) | +0.04275 | +11.18% | [+0.03736, +0.04776] | 0.0004883 | 0.009277 | +4.41 | +1.00 | 12/0/0 | NO |
| 2. Ridge (11f) vs Dev-fixed k*=4.0 | +0.00602 | +1.44% | [+0.00377, +0.00861] | 0.0004883 | 0.009277 | +1.35 | +1.00 | 12/0/0 | NO |
| 3a. Gate vs Frozen No-Gate (Ridge) | +0.00143 | +0.34% | [-0.00192, +0.00535] | 0.6772 | 1 | +0.21 | +0.15 | 7/5/0 | YES |
| 3b. Gate vs Retrained No-Gate (Ridge) | -0.00374 | -0.87% | [-0.00616, -0.00064] | 0.04248 | 0.4673 | -0.73 | -0.67 | 2/10/0 | NO |
| 3c. Gate (k*=4.0) vs No-Gate (k*=2.0) Fixed | +0.00345 | +0.83% | [+0.00160, +0.00553] | 0.003418 | 0.04102 | +0.95 | +0.90 | 10/2/0 | NO |
| 4a. Symmetric (11f) vs Target-Only (7f) [Coarse] | +0.00420 | +1.00% | [+0.00346, +0.00494] | 0.0004883 | 0.009277 | +3.05 | +1.00 | 12/0/0 | NO |
| 4b. Symmetric (11f) vs Target-Only (7f) [Fine] | +0.00420 | +1.00% | [+0.00345, +0.00494] | 0.0004883 | 0.009277 | +3.06 | +1.00 | 12/0/0 | NO |
| 4c. Symmetric (6f) vs Target-Only (3f) [Coarse] | +0.00344 | +0.82% | [+0.00279, +0.00410] | 0.0004883 | 0.009277 | +2.81 | +1.00 | 12/0/0 | NO |
| 5a. 11 feat vs n_i only [Coarse] | +0.00422 | +1.00% | [+0.00330, +0.00516] | 0.0004883 | 0.009277 | +2.42 | +1.00 | 12/0/0 | NO |
| 5b. 11 feat vs 6 linear [Coarse] | +0.00024 | +0.06% | [-0.00017, +0.00069] | 0.7334 | 1 | +0.31 | +0.13 | 5/7/0 | YES |
| 5c. 6 linear vs n_i only [Coarse] | +0.00398 | +0.94% | [+0.00327, +0.00479] | 0.0004883 | 0.009277 | +2.79 | +1.00 | 12/0/0 | NO |
| 5d. 11 feat vs 6 linear [Fine] | +0.00023 | +0.05% | [-0.00018, +0.00068] | 0.6772 | 1 | +0.29 | +0.15 | 6/6/0 | YES |
| 6. Fine Grid (0.25) vs Coarse Grid (1.0) [Ridge] | +0.00003 | +0.01% | [-0.00005, +0.00012] | 0.5186 | 1 | +0.23 | +0.23 | 7/5/0 | YES |
| 7. MLP_2x32 vs Ridge_11feat [Coarse] | +0.00028 | +0.07% | [-0.00067, +0.00124] | 0.6772 | 1 | +0.16 | +0.15 | 7/5/0 | YES |
| 8. GradBoost vs Ridge_11feat [Coarse] | -0.00074 | -0.17% | [-0.00244, +0.00092] | 0.5186 | 1 | -0.24 | -0.23 | 5/7/0 | YES |
| 9. RandomForest vs Ridge_11feat [Coarse] | +0.00010 | +0.02% | [-0.00198, +0.00217] | 1 | 1 | +0.03 | +0.00 | 6/6/0 | YES |
| 10. MLP_2x32 vs Ridge_11feat [Fine] | +0.00027 | +0.06% | [-0.00070, +0.00126] | 0.791 | 1 | +0.15 | +0.10 | 6/6/0 | YES |
| 11. GradBoost vs Ridge_11feat [Fine] | -0.00057 | -0.13% | [-0.00224, +0.00105] | 0.6221 | 1 | -0.19 | -0.18 | 5/7/0 | YES |
| 12. RandomForest vs Ridge_11feat [Fine] | -0.00023 | -0.05% | [-0.00223, +0.00174] | 0.791 | 1 | -0.06 | -0.10 | 5/7/0 | YES |

---

## 2. Retrain Per Base Selector (Coarse {0,1,2,3,4}, Strict Dev Selection)

- **Dev-Selected Base (Harvard):** `local_variance`
- **Dev-Selected Base (BraTS):** `local_variance`

| Dataset | Base Selector | Dev Chosen? | Dev 5-Fold CV $Q$ | Test Retrained Ridge $Q$ | Test Dev-Fixed $k^*$ ($k^*$) | Ridge - Fixed [95% CI] | Test NMI | Labels @ 4 |
|---|---|---|---|---|---|---|---|---|
| Harvard | `ifs_alpha0` |  | 0.28729 | 0.28474 | 0.27522 (k=2.0) | +0.00952 [+0.00803, +0.01099] | 0.2925 | 34.7% |
| Harvard | `local_variance` | **YES** | 0.57237 | 0.55729 | 0.55739 (k=3.0) | -0.00010 [-0.00150, +0.00076] | 0.3147 | 43.5% |
| Harvard | `local_energy` |  | 0.51454 | 0.50183 | 0.50091 (k=2.5) | +0.00092 [-0.00160, +0.00255] | 0.3518 | 31.2% |
| Harvard | `max_abs` |  | 0.51058 | 0.49743 | 0.49648 (k=2.5) | +0.00095 [-0.00157, +0.00258] | 0.3545 | 28.2% |
| Harvard | `gff_saliency_wta` |  | 0.44836 | 0.42660 | 0.42510 (k=2.0) | +0.00150 [-0.00045, +0.00298] | 0.3230 | 39.5% |
| BraTS | `ifs_alpha0` |  | 0.42730 | 0.42518 | 0.41916 (k=4.0) | +0.00602 [+0.00377, +0.00861] | 0.4158 | 42.7% |
| BraTS | `local_variance` | **YES** | 0.52164 | 0.52601 | 0.52698 (k=4.0) | -0.00097 [-0.00137, -0.00059] | 0.3857 | 71.2% |
| BraTS | `local_energy` |  | 0.51865 | 0.49577 | 0.49417 (k=4.0) | +0.00160 [+0.00051, +0.00265] | 0.4072 | 57.7% |
| BraTS | `max_abs` |  | 0.51593 | 0.49424 | 0.49229 (k=4.0) | +0.00194 [+0.00077, +0.00309] | 0.4087 | 56.6% |
| BraTS | `gff_saliency_wta` |  | 0.49109 | 0.48461 | 0.48475 (k=4.0) | -0.00014 [-0.00178, +0.00179] | 0.4046 | 55.3% |

---

## 3. Extended Kappa Range `0..8 (step 0.5)` & `[0,4]` Clip Binding Check

| Dataset | Base Selector | Dev Labels > 4 | Dev Labels @ 8 | Test Pred > 4 (Max) | Test Coarse [0,4] | Test Ext [0,4] | Test Ext [0,8] | $\Delta$ ([0,8] - [0,4]) [95% CI] |
|---|---|---|---|---|---|---|---|---|
| Harvard | `gff_saliency_weighted` | 14.4% | 10.2% | 1.3% (4.49) | 0.40621 | 0.39876 | 0.39876 | +0.00000 [+0.00000, +0.00000] |
| Harvard | `ifs_alpha0` | 33.4% | 25.4% | 33.3% (8.00) | 0.28474 | 0.28240 | 0.28391 | +0.00151 [+0.00131, +0.00170] |
| Harvard | `local_variance` | 28.6% | 9.7% | 42.4% (6.84) | 0.55729 | 0.55690 | 0.55547 | -0.00143 [-0.00402, +0.00000] |
| BraTS | `gff_saliency_weighted` | 35.1% | 17.6% | 26.5% (6.60) | 0.41470 | 0.41032 | 0.40996 | -0.00037 [-0.00074, +0.00001] |
| BraTS | `ifs_alpha0` | 37.8% | 26.8% | 49.9% (7.50) | 0.42518 | 0.42501 | 0.42629 | +0.00128 [+0.00051, +0.00213] |
| BraTS | `local_variance` | 59.5% | 18.6% | 85.4% (7.76) | 0.52601 | 0.52697 | 0.52695 | -0.00002 [-0.00079, +0.00071] |

---

## 4. Metric Bias Check (8 Gradient & Non-Gradient Metrics) + BraTS NMI Diagnostic

**Harvard CT/MRI — Evaluated vs. CLEAN Uncorrupted Sources:**

| Method | $Q^{AB/F}$ | NMI | SSIM | MS-SSIM | VIF | $\text{FMI}_{\text{grad}}$ | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `Patel_IFS_fixed` | 0.2642 | 0.2338 | 0.2725 | 0.4934 | 0.1113 | 0.1416 | 0.1449 | 5.988 |
| `GF-Ridge (IFS)` | 0.2847 | 0.3029 | 0.3533 | 0.5273 | 0.1388 | 0.1950 | 0.0899 | 5.652 |
| `local_variance + GF-Ridge` | 0.5519 | 0.3168 | 0.2917 | 0.5361 | 0.1450 | 0.2149 | 0.1719 | 6.253 |
| `New_Candidate` | 0.5569 | 0.3291 | 0.2953 | 0.5375 | 0.1469 | 0.2205 | 0.1655 | 6.164 |
| `GFF_original` | 0.4449 | 0.2494 | 0.2898 | 0.5464 | 0.1924 | 0.1654 | 0.1413 | 6.565 |
| `GFF_adaptive_eps` | 0.3988 | 0.2912 | 0.3256 | 0.5829 | 0.1819 | 0.1935 | 0.1094 | 6.152 |

**Harvard CT/MRI — Evaluated vs. NOISY Inputs `(an, bn)` (SF & Entropy depend on fused image only):**

| Method | $Q^{AB/F}$ | NMI | SSIM | MS-SSIM | VIF | $\text{FMI}_{\text{grad}}$ | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `Patel_IFS_fixed` | 0.3359 | 0.3063 | 0.5801 | 0.5229 | 0.1557 | 0.1532 | 0.1449 | 5.988 |
| `GF-Ridge (IFS)` | 0.2635 | 0.3019 | 0.5658 | 0.5176 | 0.1596 | 0.1796 | 0.0899 | 5.652 |
| `local_variance + GF-Ridge` | 0.4473 | 0.2956 | 0.5039 | 0.5404 | 0.1413 | 0.1885 | 0.1719 | 6.253 |
| `New_Candidate` | 0.4316 | 0.2786 | 0.4752 | 0.5363 | 0.1292 | 0.1836 | 0.1655 | 6.164 |
| `GFF_original` | 0.5543 | 0.3476 | 0.6165 | 0.5898 | 0.3187 | 0.2631 | 0.1413 | 6.565 |
| `GFF_adaptive_eps` | 0.4054 | 0.2976 | 0.5725 | 0.5983 | 0.2129 | 0.2119 | 0.1094 | 6.152 |

**BraTS T1w/T2w — Evaluated vs. CLEAN Uncorrupted Sources:**

| Method | $Q^{AB/F}$ | NMI | SSIM | MS-SSIM | VIF | $\text{FMI}_{\text{grad}}$ | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `Patel_IFS_fixed` | 0.3824 | 0.3269 | 0.2423 | 0.6632 | 0.2060 | 0.2071 | 0.1212 | 5.513 |
| `GF-Ridge (IFS)` | 0.4252 | 0.4284 | 0.3065 | 0.7230 | 0.2666 | 0.3179 | 0.0610 | 4.758 |
| `local_variance + GF-Ridge` | 0.5194 | 0.3938 | 0.2220 | 0.6771 | 0.1977 | 0.2814 | 0.1204 | 5.390 |
| `New_Candidate` | 0.5269 | 0.4057 | 0.2218 | 0.6797 | 0.1965 | 0.2850 | 0.1145 | 5.302 |
| `GFF_original` | 0.4538 | 0.3176 | 0.2467 | 0.6728 | 0.2459 | 0.2160 | 0.1125 | 5.875 |
| `GFF_adaptive_eps` | 0.4103 | 0.3891 | 0.2759 | 0.7279 | 0.2655 | 0.2644 | 0.0615 | 4.999 |

**BraTS T1w/T2w — Evaluated vs. NOISY Inputs `(an, bn)` (SF & Entropy depend on fused image only):**

| Method | $Q^{AB/F}$ | NMI | SSIM | MS-SSIM | VIF | $\text{FMI}_{\text{grad}}$ | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `Patel_IFS_fixed` | 0.4101 | 0.3874 | 0.6271 | 0.7068 | 0.2273 | 0.2042 | 0.1212 | 5.513 |
| `GF-Ridge (IFS)` | 0.2963 | 0.3649 | 0.6052 | 0.6993 | 0.2154 | 0.2428 | 0.0610 | 4.758 |
| `local_variance + GF-Ridge` | 0.3553 | 0.3343 | 0.5207 | 0.6702 | 0.1561 | 0.2080 | 0.1204 | 5.390 |
| `New_Candidate` | 0.3379 | 0.3212 | 0.4873 | 0.6651 | 0.1421 | 0.2019 | 0.1145 | 5.302 |
| `GFF_original` | 0.5734 | 0.4221 | 0.6655 | 0.7209 | 0.3671 | 0.3241 | 0.1125 | 5.875 |
| `GFF_adaptive_eps` | 0.2984 | 0.3309 | 0.5692 | 0.7215 | 0.2105 | 0.2260 | 0.0615 | 4.999 |

**BraTS vs. Harvard NMI Decomposition (`NMI(A, F)` vs. `NMI(B, F)` and Foreground Base Share):**

| Dataset | Method | Condition | NMI(A, F) | NMI(B, F) | Mean NMI | Fg Share A | Fg Share B |
|---|---|---|---|---|---|---|---|
| BraTS | `GF-Ridge (IFS)` | clean | 0.4605 | 0.6738 | 0.5672 | 0.139 | 0.861 |
| BraTS | `GF-Ridge (IFS)` | both_5pct | 0.3445 | 0.4367 | 0.3906 | 0.400 | 0.600 |
| BraTS | `GF-Ridge (IFS)` | both_10pct | 0.2875 | 0.3392 | 0.3134 | 0.418 | 0.582 |
| BraTS | `GF-Ridge (IFS)` | T1_high | 0.3608 | 0.4997 | 0.4303 | 0.046 | 0.954 |
| BraTS | `GF-Ridge (IFS)` | T2_high | 0.3620 | 0.4174 | 0.3897 | 0.751 | 0.249 |
| BraTS | `local_variance + GF-Ridge` | clean | 0.5603 | 0.5825 | 0.5714 | 0.496 | 0.503 |
| BraTS | `local_variance + GF-Ridge` | both_5pct | 0.3654 | 0.3744 | 0.3699 | 0.511 | 0.489 |
| BraTS | `local_variance + GF-Ridge` | both_10pct | 0.2967 | 0.2980 | 0.2973 | 0.515 | 0.485 |
| BraTS | `local_variance + GF-Ridge` | T1_high | 0.3283 | 0.3365 | 0.3324 | 0.900 | 0.100 |
| BraTS | `local_variance + GF-Ridge` | T2_high | 0.3320 | 0.3305 | 0.3313 | 0.122 | 0.878 |
| BraTS | `New_Candidate` | clean | 0.5581 | 0.5820 | 0.5701 | 0.496 | 0.503 |
| BraTS | `New_Candidate` | both_5pct | 0.3818 | 0.3885 | 0.3852 | 0.511 | 0.489 |
| BraTS | `New_Candidate` | both_10pct | 0.3176 | 0.3195 | 0.3185 | 0.515 | 0.485 |
| BraTS | `New_Candidate` | T1_high | 0.3390 | 0.3462 | 0.3426 | 0.900 | 0.100 |
| BraTS | `New_Candidate` | T2_high | 0.3405 | 0.3428 | 0.3417 | 0.122 | 0.878 |
| Harvard | `GF-Ridge (IFS)` | clean | 0.4100 | 0.4256 | 0.4178 | 0.444 | 0.556 |
| Harvard | `GF-Ridge (IFS)` | both_5pct | 0.2767 | 0.2703 | 0.2735 | 0.546 | 0.454 |
| Harvard | `GF-Ridge (IFS)` | both_10pct | 0.2246 | 0.2115 | 0.2181 | 0.568 | 0.432 |
| Harvard | `GF-Ridge (IFS)` | CT_high | 0.2437 | 0.3439 | 0.2938 | 0.237 | 0.763 |
| Harvard | `GF-Ridge (IFS)` | MRI_high | 0.3445 | 0.2425 | 0.2935 | 0.721 | 0.279 |
| Harvard | `local_variance + GF-Ridge` | clean | 0.4292 | 0.5280 | 0.4786 | 0.433 | 0.567 |
| Harvard | `local_variance + GF-Ridge` | both_5pct | 0.2979 | 0.2858 | 0.2918 | 0.465 | 0.535 |
| Harvard | `local_variance + GF-Ridge` | both_10pct | 0.2574 | 0.2235 | 0.2404 | 0.487 | 0.513 |
| Harvard | `local_variance + GF-Ridge` | CT_high | 0.2655 | 0.2677 | 0.2666 | 0.780 | 0.220 |
| Harvard | `local_variance + GF-Ridge` | MRI_high | 0.2920 | 0.2582 | 0.2751 | 0.182 | 0.818 |
| Harvard | `New_Candidate` | clean | 0.4309 | 0.5207 | 0.4758 | 0.433 | 0.567 |
| Harvard | `New_Candidate` | both_5pct | 0.3191 | 0.3057 | 0.3124 | 0.465 | 0.535 |
| Harvard | `New_Candidate` | both_10pct | 0.2749 | 0.2426 | 0.2588 | 0.487 | 0.513 |
| Harvard | `New_Candidate` | CT_high | 0.2758 | 0.2609 | 0.2683 | 0.780 | 0.220 |
| Harvard | `New_Candidate` | MRI_high | 0.2974 | 0.2685 | 0.2830 | 0.182 | 0.818 |

**Why `local_variance` Drops NMI (and SSIM/VIF) on BraTS:** Measured foreground base shares above show that `GF-Ridge (IFS)` preserves intensity fidelity under asymmetric noise (e.g., on `T1_high`, picking only `4.6%` from noisy T1w, achieving `NMI=0.4303`), whereas raw `local_variance` mistakes Rician noise variance for structural contrast and shifts selection onto the **noisier modality** (`90.0%` from noisy T1w in `T1_high`, NMI `0.3324`; `87.8%` from noisy T2w in `T2_high`, NMI `0.3313`). Because base smoothing ($\sigma=1$) retains residual noise variance, variance-based base selection transfers base-layer noise that degrades intensity-similarity metrics (`NMI`, `SSIM`, `VIF`) even while raising high-contrast edge alignment (`Q_AB/F`).

---

## 5. New Candidate (Dev-Selected Base + Extended Retrained Ridge) vs. Baselines

- **Harvard New Candidate:** `local_variance` + Ridge (`0..8 step 0.5`, dev-selected `clip4`)
- **BraTS New Candidate:** `local_variance` + Ridge (`0..8 step 0.5`, dev-selected `clip8`)

**Overall Comparison (Test Set, Clean Reference):**

| Dataset | Comparator | Candidate $Q$ | Comparator $Q$ | $\Delta Q$ [95% CI] | Rel (%) | W/L | $\Delta$ NMI | $\Delta$ SSIM | $\Delta$ VIF |
|---|---|---|---|---|---|---|---|---|---|
| Harvard | `GFF_original` | 0.55690 | 0.44495 | +0.11195 [+0.09986, +0.12552] | +25.16% | 15/0 | +0.0797 | +0.0055 | -0.0456 |
| Harvard | `GFF_adaptive_eps` | 0.55690 | 0.39876 | +0.15814 [+0.14583, +0.17087] | +39.66% | 15/0 | +0.0379 | -0.0303 | -0.0351 |
| Harvard | `GF-Ridge (IFS)` | 0.55690 | 0.28474 | +0.27216 [+0.23382, +0.31944] | +95.58% | 15/0 | +0.0262 | -0.0580 | +0.0081 |
| Harvard | `BM3D_blind+Patel (Phase1.5)` | 0.55690 | 0.30003 | +0.25687 [+0.21520, +0.30697] | +85.61% | N/A (P1.5) | -0.0161 | +nan | +nan |
| BraTS | `GFF_original` | 0.52695 | 0.45379 | +0.07316 [+0.06405, +0.08343] | +16.12% | 12/0 | +0.0881 | -0.0249 | -0.0494 |
| BraTS | `GFF_adaptive_eps` | 0.52695 | 0.41032 | +0.11662 [+0.10364, +0.12942] | +28.42% | 12/0 | +0.0166 | -0.0541 | -0.0690 |
| BraTS | `GF-Ridge (IFS)` | 0.52695 | 0.42518 | +0.10177 [+0.07416, +0.13169] | +23.93% | 12/0 | -0.0227 | -0.0846 | -0.0701 |
| BraTS | `BM3D_blind+Patel (Phase1.5)` | 0.52695 | 0.42895 | +0.09800 [+0.06545, +0.13303] | +22.85% | N/A (P1.5) | -0.0643 | +nan | +nan |

**Per-Condition Paired $Q^{AB/F}$ Difference (`New Candidate - Comparator`):**

| Dataset | Comparator | Condition | Cand $Q$ | Comp $Q$ | $\Delta Q$ [95% CI] | Rel (%) | W/L | Cand Wins? |
|---|---|---|---|---|---|---|---|---|
| Harvard | `GFF_original` | clean | 0.63100 | 0.58524 | +0.04575 [+0.03253, +0.05790] | +7.82% | 14/1 | YES |
| Harvard | `GFF_original` | both_2pct | 0.60382 | 0.54143 | +0.06239 [+0.04857, +0.07596] | +11.52% | 15/0 | YES |
| Harvard | `GFF_original` | both_5pct | 0.55860 | 0.46723 | +0.09137 [+0.07621, +0.10660] | +19.56% | 15/0 | YES |
| Harvard | `GFF_original` | both_10pct | 0.47934 | 0.37505 | +0.10429 [+0.08569, +0.12024] | +27.81% | 15/0 | YES |
| Harvard | `GFF_original` | CT_high | 0.53116 | 0.38153 | +0.14962 [+0.12945, +0.17094] | +39.22% | 15/0 | YES |
| Harvard | `GFF_original` | MRI_high | 0.53749 | 0.31919 | +0.21830 [+0.18900, +0.25166] | +68.39% | 15/0 | YES |
| Harvard | `GFF_adaptive_eps` | clean | 0.63100 | 0.54313 | +0.08786 [+0.07343, +0.10289] | +16.18% | 15/0 | YES |
| Harvard | `GFF_adaptive_eps` | both_2pct | 0.60382 | 0.49022 | +0.11360 [+0.09911, +0.12833] | +23.17% | 15/0 | YES |
| Harvard | `GFF_adaptive_eps` | both_5pct | 0.55860 | 0.39113 | +0.16747 [+0.15434, +0.18018] | +42.82% | 15/0 | YES |
| Harvard | `GFF_adaptive_eps` | both_10pct | 0.47934 | 0.27975 | +0.19960 [+0.17832, +0.22269] | +71.35% | 15/0 | YES |
| Harvard | `GFF_adaptive_eps` | CT_high | 0.53116 | 0.38427 | +0.14689 [+0.12791, +0.16536] | +38.23% | 15/0 | YES |
| Harvard | `GFF_adaptive_eps` | MRI_high | 0.53749 | 0.30409 | +0.23340 [+0.21051, +0.26051] | +76.75% | 15/0 | YES |
| Harvard | `BM3D_blind+Patel (Phase1.5)` | clean | 0.63100 | 0.35218 | +0.27882 [+0.25571, +0.30687] | +79.17% | 15/0 | YES |
| Harvard | `BM3D_blind+Patel (Phase1.5)` | both_2pct | 0.60382 | 0.33059 | +0.27323 [+0.25117, +0.30189] | +82.65% | 15/0 | YES |
| Harvard | `BM3D_blind+Patel (Phase1.5)` | both_5pct | 0.55860 | 0.29464 | +0.26397 [+0.24168, +0.29230] | +89.59% | 15/0 | YES |
| Harvard | `BM3D_blind+Patel (Phase1.5)` | both_10pct | 0.47934 | 0.24050 | +0.23885 [+0.22219, +0.25815] | +99.31% | 15/0 | YES |
| Harvard | `BM3D_blind+Patel (Phase1.5)` | CT_high | 0.53116 | 0.29944 | +0.23172 [+0.21441, +0.25218] | +77.38% | 15/0 | YES |
| Harvard | `BM3D_blind+Patel (Phase1.5)` | MRI_high | 0.53749 | 0.28285 | +0.25464 [+0.23104, +0.28512] | +90.03% | 15/0 | YES |
| BraTS | `GFF_original` | clean | 0.59387 | 0.64218 | -0.04831 [-0.06238, -0.03342] | -7.52% | 1/11 | **LOSES** |
| BraTS | `GFF_original` | both_2pct | 0.59008 | 0.58079 | +0.00929 [-0.00430, +0.02273] | +1.60% | 7/5 | TIE (inc 0) |
| BraTS | `GFF_original` | both_5pct | 0.53422 | 0.47398 | +0.06023 [+0.05283, +0.06886] | +12.71% | 12/0 | YES |
| BraTS | `GFF_original` | both_10pct | 0.43221 | 0.35991 | +0.07230 [+0.05941, +0.08553] | +20.09% | 12/0 | YES |
| BraTS | `GFF_original` | T1_high | 0.50440 | 0.36912 | +0.13528 [+0.11872, +0.15361] | +36.65% | 12/0 | YES |
| BraTS | `GFF_original` | T2_high | 0.50690 | 0.29675 | +0.21016 [+0.18025, +0.24331] | +70.82% | 12/0 | YES |
| BraTS | `GFF_adaptive_eps` | clean | 0.59387 | 0.51818 | +0.07569 [+0.05098, +0.09735] | +14.61% | 11/1 | YES |
| BraTS | `GFF_adaptive_eps` | both_2pct | 0.59008 | 0.46025 | +0.12983 [+0.10708, +0.15028] | +28.21% | 12/0 | YES |
| BraTS | `GFF_adaptive_eps` | both_5pct | 0.53422 | 0.38583 | +0.14839 [+0.12883, +0.16767] | +38.46% | 12/0 | YES |
| BraTS | `GFF_adaptive_eps` | both_10pct | 0.43221 | 0.29212 | +0.14009 [+0.12015, +0.16113] | +47.96% | 12/0 | YES |
| BraTS | `GFF_adaptive_eps` | T1_high | 0.50440 | 0.41214 | +0.09226 [+0.07468, +0.10798] | +22.39% | 12/0 | YES |
| BraTS | `GFF_adaptive_eps` | T2_high | 0.50690 | 0.39344 | +0.11347 [+0.08931, +0.13962] | +28.84% | 12/0 | YES |
| BraTS | `BM3D_blind+Patel (Phase1.5)` | clean | 0.59387 | 0.51582 | +0.07805 [+0.05758, +0.10108] | +15.13% | 12/0 | YES |
| BraTS | `BM3D_blind+Patel (Phase1.5)` | both_2pct | 0.59008 | 0.47856 | +0.11152 [+0.09429, +0.13091] | +23.30% | 12/0 | YES |
| BraTS | `BM3D_blind+Patel (Phase1.5)` | both_5pct | 0.53422 | 0.41663 | +0.11759 [+0.10377, +0.13289] | +28.22% | 12/0 | YES |
| BraTS | `BM3D_blind+Patel (Phase1.5)` | both_10pct | 0.43221 | 0.33461 | +0.09760 [+0.08445, +0.11210] | +29.17% | 12/0 | YES |
| BraTS | `BM3D_blind+Patel (Phase1.5)` | T1_high | 0.50440 | 0.44347 | +0.06093 [+0.04326, +0.08110] | +13.74% | 12/0 | YES |
| BraTS | `BM3D_blind+Patel (Phase1.5)` | T2_high | 0.50690 | 0.38459 | +0.12232 [+0.10889, +0.13658] | +31.80% | 12/0 | YES |

---

## 6. Clean Single-Process, Single-Thread CPU Timing (`warmups=20`, `repeats=120`)

| Dataset (Shape) | Method | Mean +- Std (ms) | Median (ms) | p10-p90 (ms) |
|---|---|---|---|---|
| Harvard (256x256) | `Patel_tuned_fixed (alpha=0)` | 11.52 +- 0.59 | 11.49 | 10.92-12.03 |
| Harvard (256x256) | `GF-Ridge (IFS + 11feat Ridge)` | 19.62 +- 0.94 | 19.47 | 18.56-20.82 |
| Harvard (256x256) | `New_Candidate (local_variance + ext Ridge)` | 16.19 +- 0.76 | 16.15 | 15.16-17.27 |
| Harvard (256x256) | `GFF_adaptive_eps` | 27.33 +- 1.54 | 27.09 | 25.48-29.41 |
| Harvard (256x256) | `GFF_original (Li 2013)` | 32.09 +- 1.66 | 31.98 | 30.30-34.29 |
| Harvard (256x256) | `BM3D_blind+Patel (Phase 1.5 ref)` | 5715.80 +- 0.00 | 5715.80 | 5715.80-5715.80 |
| Brats (240x240) | `Patel_tuned_fixed (alpha=0)` | 6.53 +- 0.54 | 6.36 | 6.02-7.25 |
| Brats (240x240) | `GF-Ridge (IFS + 11feat Ridge)` | 10.43 +- 0.93 | 10.29 | 9.40-11.76 |
| Brats (240x240) | `New_Candidate (local_variance + ext Ridge)` | 9.24 +- 0.77 | 9.22 | 8.27-10.21 |
| Brats (240x240) | `GFF_adaptive_eps` | 18.17 +- 1.01 | 18.01 | 16.67-19.43 |
| Brats (240x240) | `GFF_original (Li 2013)` | 21.81 +- 0.94 | 21.64 | 20.80-22.99 |
| Brats (240x240) | `BM3D_blind+Patel (Phase 1.5 ref)` | 4603.95 +- 0.00 | 4603.95 | 4603.95-4603.95 |

**Per-Component Breakdown:**

| Dataset | Component | Mean +- Std (ms) | Median (ms) |
|---|---|---|---|
| Harvard (256x256) | `1_gaussian_decomp` | 2.09 +- 0.24 | 2.03 |
| Harvard (256x256) | `2_fast_features` | 1.72 +- 0.08 | 1.69 |
| Harvard (256x256) | `3_ridge_predict_2mod` | 0.02 +- 0.00 | 0.02 |
| Harvard (256x256) | `4a_base_ifs_alpha0` | 3.34 +- 0.34 | 3.20 |
| Harvard (256x256) | `4b_base_local_variance` | 2.70 +- 0.20 | 2.61 |
| Harvard (256x256) | `4c_base_gff_saliency_weighted` | 15.46 +- 0.61 | 15.39 |
| Harvard (256x256) | `5_guided_detail_and_fuse` | 5.77 +- 0.43 | 5.70 |
| Brats (240x240) | `1_gaussian_decomp` | 1.30 +- 0.13 | 1.25 |
| Brats (240x240) | `2_fast_features` | 1.63 +- 0.10 | 1.59 |
| Brats (240x240) | `3_ridge_predict_2mod` | 0.02 +- 0.00 | 0.02 |
| Brats (240x240) | `4a_base_ifs_alpha0` | 3.08 +- 0.45 | 2.85 |
| Brats (240x240) | `4b_base_local_variance` | 1.58 +- 0.11 | 1.53 |
| Brats (240x240) | `4c_base_gff_saliency_weighted` | 10.69 +- 0.51 | 10.57 |
| Brats (240x240) | `5_guided_detail_and_fuse` | 3.40 +- 0.41 | 3.21 |

- **19 ms vs. 58 ms Discrepancy Explanation:** Both coarse and fine `Ridge_11feat` call the identical 11-element dot product inside `LinearKappaRunner`. The Phase 1.5 spike to `58.29 ms` was a measurement artifact from taking only 30 unisolated repetitions on a single pair right after 6-worker `ProcessPoolExecutor` sweeps on Windows. Under controlled single-process, single-thread execution (`repeats=120`), Ridge inference itself takes **0.023 ms** (Harvard 256x256) / **0.023 ms** (BraTS 240x240) and end-to-end GF-Ridge latency is consistent.

---

## 7. Synthesis & Go/No-Go Recommendation for Phase 2
- **Dev-Selected Base Selectors:** Harvard = `local_variance`, BraTS = `local_variance`.
- **vs. GFF_original:** Harvard $\Delta Q = +0.11195$ [+0.09986, +0.12552]; BraTS $\Delta Q = +0.07316$ [+0.06405, +0.08343].
- **vs. BM3D_blind+Patel:** Harvard $\Delta Q = +0.25687$ [+0.21520, +0.30697]; BraTS $\Delta Q = +0.09800$ [+0.06545, +0.13303].
- **vs. GFF_adaptive_eps:** Harvard $\Delta Q = +0.15814$ [+0.14583, +0.17087]; BraTS $\Delta Q = +0.11662$ [+0.10364, +0.12942].
- **Recommendation:** **CONDITIONAL GO FOR PHASE 2 (Fix Base Noise Sensitivity First):** On $Q^{AB/F}$, the dev-selected `New_Candidate` outperforms `GFF_original` and `BM3D_blind+Patel` overall on both datasets; however, non-gradient metrics reveal a structural weakness (`VIF` drops vs `GFF_original` by `-0.0456` Harvard / `-0.0494` BraTS, and BraTS `SSIM`/`NMI` drop relative to `GF-Ridge (IFS)` due to `local_variance` chasing Rician noise in asymmetric regimes), plus `2` per-condition ties/losses. In Phase 2, replace raw noisy `local_variance` with a noise-compensated/denoised base selector (or SNR-weighted base fusion) before dataset expansion.
