# Final Paper Assets & Consolidated Benchmark Summary

Algorithmic core locked: training-free **`A4-Soft-NewGate`** (`S2_r2_eps1e-3` edge-aligned soft base weights + `N2_q25_tau0.015` Immerkaer 3x3 low-gradient foreground noise gate + fixed-`kappa` excess-noise-gated self-guided detail filter). All numbers below are aggregated directly from verified patient-level CSV outputs (BraTS Test `n=16`, IXI `n=35`, External CT-MRI `n=35`).

## 1. Publication Figures Generated
- `fig1_qualitative_comparison.pdf/.png`: Two external asymmetric test cases (`IXI002` T1 10% / T2 2% Rician; `CT-MRI sub-01` CT 10% / MRI 2% Rician) with `64x64` ROI zoom insets comparing Clean Ref 1, Corrupted Sources 1 & 2, `GFF`, `SwinFusion-Med`, `A5 (hard)`, and `A4-Soft-NewGate`.
- `fig2_weight_maps_and_jumps.pdf/.png`: Side-by-side base weight maps (`A1 Raw LV`, `A5 Hard WTA`, `A4-Soft-NewGate`) and 1D switch-boundary intensity profiles demonstrating hard-switching artifact elimination and peak jump reductions of 92% (IXI002 slice) and 86% (CT-MRI sub-01 slice).
- `fig3_clean_gate_separation.pdf/.png`: Clean vs. 2%-noise external test slice noise-proxy distributions (`n=105` slices each on IXI T1 & CT-MRI MRI) comparing legacy `N0` against `N2 (q=25%)` at threshold `tau = 0.015`.

## 2. Ablation Ladder (Overall Noisy Mixture)

### BraTS Test (n=16) — Overall

| Method | QAB/F | SSIM | MS-SSIM | VIF | NMI |
|---|---:|---:|---:|---:|---:|
| A0 (Patel-derived) | 0.3793 | 0.2383 | 0.6656 | 0.2019 | 0.3213 |
| A1 | 0.4486 | 0.2066 | 0.6244 | 0.1719 | 0.3146 |
| A2 | 0.4485 | 0.2092 | 0.6489 | 0.1796 | 0.3225 |
| A3 | 0.5171 | 0.2292 | 0.7200 | 0.1991 | 0.4198 |
| A4 (hard) | 0.5275 | 0.2321 | 0.7199 | 0.2107 | 0.4272 |
| A5 (hard) | **0.5348** | 0.2322 | 0.7199 | 0.2135 | **0.4293** |
| A5-Soft (old gate) | 0.5076 | 0.2587 | **0.7326** | 0.2492 | 0.3928 |
| A4-Soft-NewGate (ours) | 0.5046 | **0.2592** | 0.7272 | 0.2499 | 0.3920 |
| A5-Soft-NewGate (Ridge ablation) | 0.5102 | 0.2586 | 0.7272 | **0.2521** | 0.3931 |

### IXI (n=35) — Overall

| Method | QAB/F | SSIM | MS-SSIM | VIF | NMI |
|---|---:|---:|---:|---:|---:|
| A0 (Patel-derived) | 0.3413 | 0.2312 | 0.6460 | 0.1537 | 0.2389 |
| A1 | 0.4450 | 0.2077 | 0.6366 | 0.1608 | 0.2590 |
| A2 | 0.4420 | 0.2121 | 0.6561 | 0.1638 | 0.2617 |
| A3 | 0.5065 | 0.2699 | 0.7287 | 0.1958 | 0.3729 |
| A4 (hard) | 0.5203 | 0.2722 | 0.7288 | 0.2010 | **0.3773** |
| A5 (hard) | **0.5241** | 0.2706 | 0.7277 | 0.2026 | 0.3747 |
| A5-Soft (old gate) | 0.5179 | 0.2947 | **0.7384** | 0.2334 | 0.3646 |
| A4-Soft-NewGate (ours) | 0.5205 | **0.2984** | 0.7365 | **0.2369** | 0.3687 |
| A5-Soft-NewGate (Ridge ablation) | 0.5131 | 0.2882 | 0.7213 | 0.2291 | 0.3490 |

### CT-MRI (n=35) — Overall

| Method | QAB/F | SSIM | MS-SSIM | VIF | NMI |
|---|---:|---:|---:|---:|---:|
| A0 (Patel-derived) | 0.2618 | 0.2589 | 0.4877 | 0.0792 | 0.2410 |
| A1 | 0.4882 | 0.2354 | 0.5225 | 0.1231 | 0.2710 |
| A2 | 0.4888 | 0.2447 | 0.5427 | 0.1271 | 0.2786 |
| A3 | 0.5603 | 0.3460 | 0.5887 | 0.1519 | 0.3682 |
| A4 (hard) | 0.5614 | 0.3445 | 0.5883 | 0.1557 | 0.3694 |
| A5 (hard) | **0.5627** | 0.3491 | 0.5896 | 0.1574 | **0.3765** |
| A5-Soft (old gate) | 0.5242 | **0.3944** | 0.6124 | 0.1939 | 0.3539 |
| A4-Soft-NewGate (ours) | 0.5278 | 0.3808 | 0.6107 | 0.1910 | 0.3435 |
| A5-Soft-NewGate (Ridge ablation) | 0.5267 | 0.3907 | **0.6127** | **0.1955** | 0.3516 |

## 3. Ablation Ladder (Clean-Only Slices)

### BraTS Test (n=16) — Clean

| Method | QAB/F | SSIM | MS-SSIM | VIF | NMI |
|---|---:|---:|---:|---:|---:|
| A0 (Patel-derived) | 0.4867 | **0.8440** | **0.7592** | **0.3153** | 0.5614 |
| A1 | 0.5834 | 0.7877 | 0.7351 | 0.2605 | **0.5860** |
| A2 | 0.5826 | 0.7865 | 0.7350 | 0.2588 | 0.5851 |
| A3 | **0.5912** | 0.7796 | 0.7340 | 0.2459 | 0.5384 |
| A4 (hard) | 0.5780 | 0.7857 | 0.7349 | 0.2573 | 0.5732 |
| A5 (hard) | 0.5782 | 0.7858 | 0.7349 | 0.2575 | 0.5738 |
| A5-Soft (old gate) | 0.5450 | 0.8131 | 0.7476 | 0.2901 | 0.4817 |
| A4-Soft-NewGate (ours) | 0.5513 | 0.8148 | 0.7477 | 0.2936 | 0.4886 |
| A5-Soft-NewGate (Ridge ablation) | 0.5513 | 0.8148 | 0.7477 | 0.2936 | 0.4886 |

### IXI (n=35) — Clean

| Method | QAB/F | SSIM | MS-SSIM | VIF | NMI |
|---|---:|---:|---:|---:|---:|
| A0 (Patel-derived) | 0.4555 | **0.8145** | 0.7533 | 0.2462 | 0.4706 |
| A1 | 0.5978 | 0.7736 | 0.7463 | 0.2510 | **0.5403** |
| A2 | 0.5952 | 0.7733 | 0.7430 | 0.2501 | 0.5361 |
| A3 | 0.6013 | 0.7635 | 0.7416 | 0.2307 | 0.4816 |
| A4 (hard) | 0.6040 | 0.7704 | 0.7426 | 0.2446 | 0.5177 |
| A5 (hard) | 0.6034 | 0.7714 | 0.7427 | 0.2463 | 0.5215 |
| A5-Soft (old gate) | **0.6066** | 0.7969 | 0.7544 | 0.2773 | 0.4607 |
| A4-Soft-NewGate (ours) | 0.6033 | 0.7993 | **0.7578** | 0.2820 | 0.4669 |
| A5-Soft-NewGate (Ridge ablation) | 0.6033 | 0.7993 | 0.7578 | **0.2821** | 0.4669 |

### CT-MRI (n=35) — Clean

| Method | QAB/F | SSIM | MS-SSIM | VIF | NMI |
|---|---:|---:|---:|---:|---:|
| A0 (Patel-derived) | 0.3560 | **0.6847** | 0.5714 | 0.1361 | 0.4405 |
| A1 | **0.6460** | 0.6258 | 0.6137 | 0.2227 | **0.5417** |
| A2 | 0.6433 | 0.6281 | 0.6121 | 0.2158 | 0.5303 |
| A3 | 0.6252 | 0.6247 | 0.6115 | 0.1930 | 0.4659 |
| A4 (hard) | 0.6378 | 0.6286 | 0.6123 | 0.2101 | 0.5129 |
| A5 (hard) | 0.6399 | 0.6283 | 0.6122 | 0.2120 | 0.5183 |
| A5-Soft (old gate) | 0.6252 | 0.6742 | 0.6350 | 0.2532 | 0.4408 |
| A4-Soft-NewGate (ours) | 0.6315 | 0.6687 | 0.6355 | **0.2626** | 0.4597 |
| A5-Soft-NewGate (Ridge ablation) | 0.6315 | 0.6687 | **0.6355** | 0.2626 | 0.4597 |

## 4. External Baseline & Deep Learning Comparators (IXI n=35, CT-MRI n=35)

> `NLM + SwinFusion-Med` (NLM gated by `N2_q25_tau0.015` + official `SwinFusion-Med` weights) was executed on Kaggle `Tesla T4` GPU (`PyTorch 2.11.0+cu130`) using identical deterministic Phase 2 external seeds.

### IXI (n=35) — Overall

| Method | QAB/F | SSIM | MS-SSIM | VIF | NMI |
|---|---:|---:|---:|---:|---:|
| GFF | 0.4596 | 0.2436 | 0.6810 | 0.2201 | 0.2893 |
| Bilateral + GFF | 0.4686 | 0.2694 | 0.7130 | 0.2337 | 0.3326 |
| NLM + GFF | 0.4748 | 0.2749 | 0.7507 | 0.2368 | 0.3448 |
| IFCNN-MAX | 0.4221 | 0.2378 | 0.6781 | 0.1784 | 0.2625 |
| CDDFuse-MIF | 0.4642 | 0.2469 | 0.7095 | 0.2009 | 0.3084 |
| EMMA | 0.4502 | 0.2707 | 0.6953 | 0.2230 | 0.3180 |
| SwinFusion-Med | 0.4744 | 0.3736 | 0.7054 | 0.2089 | 0.3183 |
| NLM + SwinFusion-Med | 0.4882 | **0.4541** | **0.7660** | 0.2256 | **0.3737** |
| A4-Soft-NewGate (ours) | **0.5205** | 0.2984 | 0.7365 | **0.2369** | 0.3687 |

### CT-MRI (n=35) — Overall

| Method | QAB/F | SSIM | MS-SSIM | VIF | NMI |
|---|---:|---:|---:|---:|---:|
| GFF | 0.4185 | 0.2869 | 0.5567 | 0.1829 | 0.2827 |
| Bilateral + GFF | 0.4204 | 0.3357 | 0.5740 | 0.1950 | 0.3117 |
| NLM + GFF | 0.4291 | 0.3367 | 0.6024 | 0.1896 | 0.3184 |
| IFCNN-MAX | 0.4472 | 0.2823 | 0.5876 | 0.1649 | 0.2783 |
| CDDFuse-MIF | 0.4853 | 0.3075 | 0.5927 | 0.1935 | 0.3222 |
| EMMA | 0.4328 | 0.3496 | 0.6063 | 0.2023 | 0.3357 |
| SwinFusion-Med | 0.4862 | 0.4058 | 0.5980 | 0.2019 | 0.3415 |
| NLM + SwinFusion-Med | 0.5041 | **0.4779** | **0.6356** | **0.2209** | **0.3864** |
| A4-Soft-NewGate (ours) | **0.5278** | 0.3808 | 0.6107 | 0.1910 | 0.3435 |

### IXI (n=35) — Clean

| Method | QAB/F | SSIM | MS-SSIM | VIF | NMI |
|---|---:|---:|---:|---:|---:|
| GFF | **0.6653** | 0.7961 | 0.7662 | **0.4267** | **0.5430** |
| Bilateral + GFF | **0.6653** | 0.7961 | 0.7662 | **0.4267** | **0.5430** |
| NLM + GFF | **0.6653** | 0.7961 | 0.7662 | **0.4267** | **0.5430** |
| IFCNN-MAX | 0.5527 | **0.8220** | **0.7915** | 0.2792 | 0.4632 |
| CDDFuse-MIF | 0.6124 | 0.7975 | 0.7847 | 0.2981 | 0.4615 |
| EMMA | 0.5689 | 0.7654 | 0.7759 | 0.3008 | 0.4957 |
| SwinFusion-Med | 0.6114 | 0.7897 | 0.7846 | 0.2972 | 0.4899 |
| NLM + SwinFusion-Med | 0.6114 | 0.7897 | 0.7846 | 0.2972 | 0.4899 |
| A4-Soft-NewGate (ours) | 0.6033 | 0.7993 | 0.7578 | 0.2820 | 0.4669 |

### CT-MRI (n=35) — Clean

| Method | QAB/F | SSIM | MS-SSIM | VIF | NMI |
|---|---:|---:|---:|---:|---:|
| GFF | 0.5974 | 0.6874 | 0.6299 | **0.3395** | 0.4304 |
| Bilateral + GFF | 0.5974 | 0.6874 | 0.6299 | **0.3395** | 0.4304 |
| NLM + GFF | 0.5974 | 0.6874 | 0.6299 | **0.3395** | 0.4304 |
| IFCNN-MAX | 0.6040 | 0.7009 | **0.6680** | 0.2691 | 0.4342 |
| CDDFuse-MIF | 0.6234 | 0.6486 | 0.6502 | 0.3023 | 0.4336 |
| EMMA | 0.5471 | 0.6704 | 0.6579 | 0.2897 | 0.4602 |
| SwinFusion-Med | 0.6154 | **0.7061** | 0.6559 | 0.3069 | **0.4901** |
| NLM + SwinFusion-Med | 0.6154 | 0.7061 | 0.6559 | 0.3069 | 0.4901 |
| A4-Soft-NewGate (ours) | **0.6315** | 0.6687 | 0.6355 | 0.2626 | 0.4597 |

## 5. Subject-Level Paired Statistics (`A4-Soft-NewGate` minus Comparator)

Paired Wilcoxon signed-rank p-values (Holm-Bonferroni corrected within each `(regime, dataset)` family) and 10,000-resample paired bootstrap 95% CIs (`BOOTSTRAP_SEED=771`).

### Overall Regime

| Dataset | Comparator | Metric | Mean Delta | 95% Bootstrap CI | Wilcoxon p | Holm p | Wins / n |
|---|---|---|---:|---:|---:|---:|---:|
| BraTS Test (n=16) | GFF | QAB/F | +0.0533 | [+0.0424, +0.0638] | 3.052e-05 | 3.052e-04 | 16/16 |
| BraTS Test (n=16) | GFF | SSIM | +0.0185 | [+0.0148, +0.0222] | 3.052e-05 | 3.052e-04 | 16/16 |
| BraTS Test (n=16) | GFF | MS-SSIM | +0.0502 | [+0.0436, +0.0564] | 3.052e-05 | 3.052e-04 | 16/16 |
| BraTS Test (n=16) | GFF | VIF | +0.0127 | [+0.0043, +0.0212] | 3.354e-02 | 3.354e-02 | 10/16 |
| BraTS Test (n=16) | GFF | NMI | +0.0733 | [+0.0678, +0.0787] | 3.052e-05 | 3.052e-04 | 16/16 |
| BraTS Test (n=16) | A5 (hard) | QAB/F | -0.0302 | [-0.0331, -0.0270] | 3.052e-05 | 3.052e-04 | 0/16 |
| BraTS Test (n=16) | A5 (hard) | SSIM | +0.0270 | [+0.0250, +0.0291] | 3.052e-05 | 3.052e-04 | 16/16 |
| BraTS Test (n=16) | A5 (hard) | MS-SSIM | +0.0073 | [+0.0046, +0.0095] | 3.052e-04 | 6.104e-04 | 14/16 |
| BraTS Test (n=16) | A5 (hard) | VIF | +0.0364 | [+0.0344, +0.0385] | 3.052e-05 | 3.052e-04 | 16/16 |
| BraTS Test (n=16) | A5 (hard) | NMI | -0.0373 | [-0.0427, -0.0313] | 3.052e-05 | 3.052e-04 | 0/16 |
| IXI (n=35) | GFF | QAB/F | +0.0609 | [+0.0545, +0.0671] | 5.821e-11 | 1.455e-09 | 35/35 |
| IXI (n=35) | GFF | SSIM | +0.0548 | [+0.0526, +0.0576] | 5.821e-11 | 1.455e-09 | 35/35 |
| IXI (n=35) | GFF | MS-SSIM | +0.0555 | [+0.0535, +0.0574] | 5.821e-11 | 1.455e-09 | 35/35 |
| IXI (n=35) | GFF | VIF | +0.0168 | [+0.0121, +0.0216] | 1.012e-07 | 4.049e-07 | 30/35 |
| IXI (n=35) | GFF | NMI | +0.0795 | [+0.0760, +0.0830] | 5.821e-11 | 1.455e-09 | 35/35 |
| IXI (n=35) | NLM + GFF | QAB/F | +0.0456 | [+0.0392, +0.0519] | 5.821e-11 | 1.455e-09 | 35/35 |
| IXI (n=35) | NLM + GFF | SSIM | +0.0235 | [+0.0217, +0.0256] | 5.821e-11 | 1.455e-09 | 35/35 |
| IXI (n=35) | NLM + GFF | MS-SSIM | -0.0142 | [-0.0160, -0.0125] | 5.821e-11 | 1.455e-09 | 0/35 |
| IXI (n=35) | NLM + GFF | VIF | +0.0001 | [-0.0044, +0.0048] | 8.779e-01 | 8.779e-01 | 19/35 |
| IXI (n=35) | NLM + GFF | NMI | +0.0240 | [+0.0214, +0.0267] | 5.821e-11 | 1.455e-09 | 35/35 |
| IXI (n=35) | SwinFusion-Med | QAB/F | +0.0460 | [+0.0426, +0.0495] | 5.821e-11 | 1.455e-09 | 35/35 |
| IXI (n=35) | SwinFusion-Med | SSIM | -0.0752 | [-0.0786, -0.0711] | 5.821e-11 | 1.455e-09 | 0/35 |
| IXI (n=35) | SwinFusion-Med | MS-SSIM | +0.0311 | [+0.0287, +0.0335] | 5.821e-11 | 1.455e-09 | 35/35 |
| IXI (n=35) | SwinFusion-Med | VIF | +0.0280 | [+0.0253, +0.0309] | 5.821e-11 | 1.455e-09 | 35/35 |
| IXI (n=35) | SwinFusion-Med | NMI | +0.0505 | [+0.0479, +0.0532] | 5.821e-11 | 1.455e-09 | 35/35 |
| IXI (n=35) | NLM + SwinFusion-Med | QAB/F | +0.0322 | [+0.0289, +0.0355] | 5.821e-11 | 1.455e-09 | 35/35 |
| IXI (n=35) | NLM + SwinFusion-Med | SSIM | -0.1557 | [-0.1594, -0.1515] | 5.821e-11 | 1.455e-09 | 0/35 |
| IXI (n=35) | NLM + SwinFusion-Med | MS-SSIM | -0.0295 | [-0.0313, -0.0278] | 5.821e-11 | 1.455e-09 | 0/35 |
| IXI (n=35) | NLM + SwinFusion-Med | VIF | +0.0113 | [+0.0089, +0.0139] | 4.075e-10 | 2.445e-09 | 33/35 |
| IXI (n=35) | NLM + SwinFusion-Med | NMI | -0.0049 | [-0.0070, -0.0025] | 2.612e-05 | 7.836e-05 | 4/35 |
| IXI (n=35) | A5 (hard) | QAB/F | -0.0036 | [-0.0065, -0.0005] | 1.013e-02 | 2.026e-02 | 10/35 |
| IXI (n=35) | A5 (hard) | SSIM | +0.0278 | [+0.0267, +0.0290] | 5.821e-11 | 1.455e-09 | 35/35 |
| IXI (n=35) | A5 (hard) | MS-SSIM | +0.0088 | [+0.0080, +0.0095] | 5.821e-11 | 1.455e-09 | 35/35 |
| IXI (n=35) | A5 (hard) | VIF | +0.0343 | [+0.0333, +0.0353] | 5.821e-11 | 1.455e-09 | 35/35 |
| IXI (n=35) | A5 (hard) | NMI | -0.0059 | [-0.0070, -0.0049] | 1.455e-09 | 7.276e-09 | 2/35 |
| CT-MRI (n=35) | GFF | QAB/F | +0.1093 | [+0.1042, +0.1143] | 5.821e-11 | 1.455e-09 | 35/35 |
| CT-MRI (n=35) | GFF | SSIM | +0.0940 | [+0.0887, +0.0995] | 5.821e-11 | 1.455e-09 | 35/35 |
| CT-MRI (n=35) | GFF | MS-SSIM | +0.0539 | [+0.0505, +0.0575] | 5.821e-11 | 1.455e-09 | 35/35 |
| CT-MRI (n=35) | GFF | VIF | +0.0081 | [+0.0048, +0.0112] | 6.505e-05 | 2.602e-04 | 28/35 |
| CT-MRI (n=35) | GFF | NMI | +0.0608 | [+0.0584, +0.0632] | 5.821e-11 | 1.455e-09 | 35/35 |
| CT-MRI (n=35) | NLM + GFF | QAB/F | +0.0986 | [+0.0926, +0.1049] | 5.821e-11 | 1.455e-09 | 35/35 |
| CT-MRI (n=35) | NLM + GFF | SSIM | +0.0441 | [+0.0411, +0.0473] | 5.821e-11 | 1.455e-09 | 35/35 |
| CT-MRI (n=35) | NLM + GFF | MS-SSIM | +0.0083 | [+0.0058, +0.0109] | 1.185e-07 | 8.292e-07 | 31/35 |
| CT-MRI (n=35) | NLM + GFF | VIF | +0.0014 | [-0.0017, +0.0044] | 2.872e-01 | 2.872e-01 | 21/35 |
| CT-MRI (n=35) | NLM + GFF | NMI | +0.0251 | [+0.0233, +0.0269] | 5.821e-11 | 1.455e-09 | 35/35 |
| CT-MRI (n=35) | SwinFusion-Med | QAB/F | +0.0416 | [+0.0360, +0.0474] | 5.821e-11 | 1.455e-09 | 35/35 |
| CT-MRI (n=35) | SwinFusion-Med | SSIM | -0.0249 | [-0.0358, -0.0141] | 1.181e-04 | 3.544e-04 | 7/35 |
| CT-MRI (n=35) | SwinFusion-Med | MS-SSIM | +0.0126 | [+0.0085, +0.0172] | 1.419e-06 | 8.513e-06 | 28/35 |
| CT-MRI (n=35) | SwinFusion-Med | VIF | -0.0109 | [-0.0149, -0.0071] | 4.563e-06 | 2.282e-05 | 6/35 |
| CT-MRI (n=35) | SwinFusion-Med | NMI | +0.0021 | [-0.0009, +0.0050] | 1.268e-01 | 2.535e-01 | 22/35 |
| CT-MRI (n=35) | NLM + SwinFusion-Med | QAB/F | +0.0237 | [+0.0182, +0.0296] | 4.075e-09 | 3.260e-08 | 32/35 |
| CT-MRI (n=35) | NLM + SwinFusion-Med | SSIM | -0.0970 | [-0.1080, -0.0863] | 5.821e-11 | 1.455e-09 | 0/35 |
| CT-MRI (n=35) | NLM + SwinFusion-Med | MS-SSIM | -0.0249 | [-0.0285, -0.0210] | 4.075e-10 | 3.667e-09 | 1/35 |
| CT-MRI (n=35) | NLM + SwinFusion-Med | VIF | -0.0299 | [-0.0337, -0.0262] | 5.821e-11 | 1.455e-09 | 0/35 |
| CT-MRI (n=35) | NLM + SwinFusion-Med | NMI | -0.0429 | [-0.0458, -0.0399] | 5.821e-11 | 1.455e-09 | 0/35 |
| CT-MRI (n=35) | A5 (hard) | QAB/F | -0.0349 | [-0.0383, -0.0315] | 5.821e-11 | 1.455e-09 | 0/35 |
| CT-MRI (n=35) | A5 (hard) | SSIM | +0.0317 | [+0.0290, +0.0344] | 5.821e-11 | 1.455e-09 | 35/35 |
| CT-MRI (n=35) | A5 (hard) | MS-SSIM | +0.0211 | [+0.0195, +0.0228] | 5.821e-11 | 1.455e-09 | 35/35 |
| CT-MRI (n=35) | A5 (hard) | VIF | +0.0337 | [+0.0323, +0.0350] | 5.821e-11 | 1.455e-09 | 35/35 |
| CT-MRI (n=35) | A5 (hard) | NMI | -0.0330 | [-0.0353, -0.0308] | 5.821e-11 | 1.455e-09 | 0/35 |

### Clean Regime

| Dataset | Comparator | Metric | Mean Delta | 95% Bootstrap CI | Wilcoxon p | Holm p | Wins / n |
|---|---|---|---:|---:|---:|---:|---:|
| BraTS Test (n=16) | GFF | QAB/F | -0.0856 | [-0.1040, -0.0653] | 3.052e-05 | 3.052e-04 | 0/16 |
| BraTS Test (n=16) | GFF | SSIM | -0.0231 | [-0.0322, -0.0141] | 1.526e-04 | 6.104e-04 | 1/16 |
| BraTS Test (n=16) | GFF | MS-SSIM | -0.0333 | [-0.0441, -0.0217] | 2.136e-04 | 6.409e-04 | 1/16 |
| BraTS Test (n=16) | GFF | VIF | -0.0970 | [-0.1156, -0.0784] | 3.052e-05 | 3.052e-04 | 0/16 |
| BraTS Test (n=16) | GFF | NMI | -0.0283 | [-0.0410, -0.0154] | 1.312e-03 | 2.625e-03 | 3/16 |
| BraTS Test (n=16) | A5 (hard) | QAB/F | -0.0269 | [-0.0368, -0.0149] | 1.678e-03 | 2.625e-03 | 2/16 |
| BraTS Test (n=16) | A5 (hard) | SSIM | +0.0290 | [+0.0252, +0.0328] | 3.052e-05 | 3.052e-04 | 16/16 |
| BraTS Test (n=16) | A5 (hard) | MS-SSIM | +0.0127 | [+0.0108, +0.0146] | 3.052e-05 | 3.052e-04 | 16/16 |
| BraTS Test (n=16) | A5 (hard) | VIF | +0.0362 | [+0.0324, +0.0408] | 3.052e-05 | 3.052e-04 | 16/16 |
| BraTS Test (n=16) | A5 (hard) | NMI | -0.0852 | [-0.1004, -0.0672] | 3.052e-05 | 3.052e-04 | 0/16 |
| IXI (n=35) | GFF | QAB/F | -0.0619 | [-0.0717, -0.0526] | 5.821e-11 | 1.455e-09 | 0/35 |
| IXI (n=35) | GFF | SSIM | +0.0032 | [+0.0001, +0.0061] | 3.562e-02 | 1.069e-01 | 26/35 |
| IXI (n=35) | GFF | MS-SSIM | -0.0084 | [-0.0124, -0.0036] | 2.298e-06 | 1.149e-05 | 3/35 |
| IXI (n=35) | GFF | VIF | -0.1447 | [-0.1589, -0.1309] | 5.821e-11 | 1.455e-09 | 0/35 |
| IXI (n=35) | GFF | NMI | -0.0761 | [-0.0853, -0.0663] | 1.164e-10 | 1.746e-09 | 1/35 |
| IXI (n=35) | NLM + GFF | QAB/F | -0.0619 | [-0.0717, -0.0526] | 5.821e-11 | 1.455e-09 | 0/35 |
| IXI (n=35) | NLM + GFF | SSIM | +0.0032 | [+0.0001, +0.0061] | 3.562e-02 | 1.069e-01 | 26/35 |
| IXI (n=35) | NLM + GFF | MS-SSIM | -0.0084 | [-0.0124, -0.0036] | 2.298e-06 | 1.149e-05 | 3/35 |
| IXI (n=35) | NLM + GFF | VIF | -0.1447 | [-0.1589, -0.1309] | 5.821e-11 | 1.455e-09 | 0/35 |
| IXI (n=35) | NLM + GFF | NMI | -0.0761 | [-0.0853, -0.0663] | 1.164e-10 | 1.746e-09 | 1/35 |
| IXI (n=35) | SwinFusion-Med | QAB/F | -0.0081 | [-0.0105, -0.0057] | 5.779e-07 | 5.201e-06 | 3/35 |
| IXI (n=35) | SwinFusion-Med | SSIM | +0.0096 | [+0.0064, +0.0129] | 1.419e-06 | 9.931e-06 | 30/35 |
| IXI (n=35) | SwinFusion-Med | MS-SSIM | -0.0268 | [-0.0290, -0.0245] | 5.821e-11 | 1.455e-09 | 0/35 |
| IXI (n=35) | SwinFusion-Med | VIF | -0.0152 | [-0.0189, -0.0107] | 2.897e-07 | 3.261e-06 | 2/35 |
| IXI (n=35) | SwinFusion-Med | NMI | -0.0229 | [-0.0276, -0.0173] | 2.509e-07 | 3.261e-06 | 1/35 |
| IXI (n=35) | NLM + SwinFusion-Med | QAB/F | -0.0081 | [-0.0105, -0.0057] | 5.779e-07 | 5.201e-06 | 3/35 |
| IXI (n=35) | NLM + SwinFusion-Med | SSIM | +0.0096 | [+0.0064, +0.0129] | 1.419e-06 | 9.931e-06 | 30/35 |
| IXI (n=35) | NLM + SwinFusion-Med | MS-SSIM | -0.0268 | [-0.0290, -0.0245] | 5.821e-11 | 1.455e-09 | 0/35 |
| IXI (n=35) | NLM + SwinFusion-Med | VIF | -0.0152 | [-0.0189, -0.0107] | 2.897e-07 | 3.261e-06 | 2/35 |
| IXI (n=35) | NLM + SwinFusion-Med | NMI | -0.0229 | [-0.0276, -0.0173] | 2.509e-07 | 3.261e-06 | 1/35 |
| IXI (n=35) | A5 (hard) | QAB/F | -0.0000 | [-0.0029, +0.0030] | 4.809e-01 | 4.809e-01 | 14/35 |
| IXI (n=35) | A5 (hard) | SSIM | +0.0279 | [+0.0266, +0.0293] | 5.821e-11 | 1.455e-09 | 35/35 |
| IXI (n=35) | A5 (hard) | MS-SSIM | +0.0151 | [+0.0142, +0.0161] | 5.821e-11 | 1.455e-09 | 35/35 |
| IXI (n=35) | A5 (hard) | VIF | +0.0357 | [+0.0337, +0.0377] | 5.821e-11 | 1.455e-09 | 35/35 |
| IXI (n=35) | A5 (hard) | NMI | -0.0545 | [-0.0572, -0.0518] | 5.821e-11 | 1.455e-09 | 0/35 |
| CT-MRI (n=35) | GFF | QAB/F | +0.0341 | [+0.0259, +0.0427] | 2.503e-09 | 1.752e-08 | 33/35 |
| CT-MRI (n=35) | GFF | SSIM | -0.0187 | [-0.0207, -0.0167] | 5.821e-11 | 1.455e-09 | 0/35 |
| CT-MRI (n=35) | GFF | MS-SSIM | +0.0056 | [-0.0021, +0.0145] | 5.876e-01 | 1.000e+00 | 18/35 |
| CT-MRI (n=35) | GFF | VIF | -0.0769 | [-0.0833, -0.0708] | 5.821e-11 | 1.455e-09 | 0/35 |
| CT-MRI (n=35) | GFF | NMI | +0.0293 | [+0.0246, +0.0339] | 2.910e-10 | 3.783e-09 | 33/35 |
| CT-MRI (n=35) | NLM + GFF | QAB/F | +0.0341 | [+0.0259, +0.0427] | 2.503e-09 | 1.752e-08 | 33/35 |
| CT-MRI (n=35) | NLM + GFF | SSIM | -0.0187 | [-0.0207, -0.0167] | 5.821e-11 | 1.455e-09 | 0/35 |
| CT-MRI (n=35) | NLM + GFF | MS-SSIM | +0.0056 | [-0.0021, +0.0145] | 5.876e-01 | 1.000e+00 | 18/35 |
| CT-MRI (n=35) | NLM + GFF | VIF | -0.0769 | [-0.0833, -0.0708] | 5.821e-11 | 1.455e-09 | 0/35 |
| CT-MRI (n=35) | NLM + GFF | NMI | +0.0293 | [+0.0246, +0.0339] | 2.910e-10 | 3.783e-09 | 33/35 |
| CT-MRI (n=35) | SwinFusion-Med | QAB/F | +0.0161 | [+0.0092, +0.0231] | 1.283e-04 | 6.414e-04 | 25/35 |
| CT-MRI (n=35) | SwinFusion-Med | SSIM | -0.0373 | [-0.0397, -0.0349] | 5.821e-11 | 1.455e-09 | 0/35 |
| CT-MRI (n=35) | SwinFusion-Med | MS-SSIM | -0.0204 | [-0.0246, -0.0161] | 1.921e-09 | 1.729e-08 | 1/35 |
| CT-MRI (n=35) | SwinFusion-Med | VIF | -0.0443 | [-0.0504, -0.0381] | 5.821e-11 | 1.455e-09 | 0/35 |
| CT-MRI (n=35) | SwinFusion-Med | NMI | -0.0304 | [-0.0373, -0.0234] | 1.106e-09 | 1.217e-08 | 2/35 |
| CT-MRI (n=35) | NLM + SwinFusion-Med | QAB/F | +0.0161 | [+0.0092, +0.0231] | 1.283e-04 | 6.414e-04 | 25/35 |
| CT-MRI (n=35) | NLM + SwinFusion-Med | SSIM | -0.0373 | [-0.0397, -0.0349] | 5.821e-11 | 1.455e-09 | 0/35 |
| CT-MRI (n=35) | NLM + SwinFusion-Med | MS-SSIM | -0.0204 | [-0.0246, -0.0161] | 1.921e-09 | 1.729e-08 | 1/35 |
| CT-MRI (n=35) | NLM + SwinFusion-Med | VIF | -0.0443 | [-0.0504, -0.0381] | 5.821e-11 | 1.455e-09 | 0/35 |
| CT-MRI (n=35) | NLM + SwinFusion-Med | NMI | -0.0304 | [-0.0373, -0.0234] | 1.106e-09 | 1.217e-08 | 2/35 |
| CT-MRI (n=35) | A5 (hard) | QAB/F | -0.0084 | [-0.0126, -0.0039] | 1.098e-03 | 3.294e-03 | 8/35 |
| CT-MRI (n=35) | A5 (hard) | SSIM | +0.0404 | [+0.0359, +0.0449] | 5.821e-11 | 1.455e-09 | 35/35 |
| CT-MRI (n=35) | A5 (hard) | MS-SSIM | +0.0232 | [+0.0215, +0.0250] | 5.821e-11 | 1.455e-09 | 35/35 |
| CT-MRI (n=35) | A5 (hard) | VIF | +0.0507 | [+0.0465, +0.0551] | 5.821e-11 | 1.455e-09 | 35/35 |
| CT-MRI (n=35) | A5 (hard) | NMI | -0.0586 | [-0.0685, -0.0483] | 1.164e-10 | 1.630e-09 | 1/35 |

## 6. Clean Gate, Switch-Boundary Jump, Asymmetric Weight & Runtime Diagnostics

### Clean-Slice Gate Activation Rate (%, threshold tau = 0.015)
| Cohort | Channel | Old Gate (`N0`) | New Gate (`N2_q25`) |
|---|---|---:|---:|
| BraTS Test (n=16) | T1 | 45.8% | 0.0% |
| BraTS Test (n=16) | T2 | 10.4% | 2.1% |
| IXI (n=35) | T1 | 94.3% | 4.8% |
| IXI (n=35) | T2 | 5.7% | 0.0% |
| CT-MRI (n=35) | CT | 0.0% | 0.0% |
| CT-MRI (n=35) | MRI | 58.1% | 2.9% |

### Switch-Boundary Jump & Asymmetric Foreground Weight (Noisy Source)
| Cohort | Method | Base Jump | Fused Jump | FG Noisy Source Weight |
|---|---|---:|---:|---:|
| BraTS Test (n=16) | A5 (hard) | 0.3499 | 0.3577 | 0.409 |
| BraTS Test (n=16) | A4-Soft-NewGate | 0.0407 | 0.0581 | 0.401 |
| IXI (n=35) | A5 (hard) | 0.2294 | 0.2430 | 0.386 |
| IXI (n=35) | A4-Soft-NewGate | 0.0357 | 0.0694 | 0.369 |
| CT-MRI (n=35) | A5 (hard) | 0.3695 | 0.3714 | 0.325 |
| CT-MRI (n=35) | A4-Soft-NewGate | 0.0544 | 0.0740 | 0.278 |

### Single-Thread CPU Runtime (ms per 256x256 Pair)
| Method | Mean (ms) | Median (ms) |
|---|---:|---:|
| A5 (hard) | 15.45 | 15.24 |
| A5-Soft (old gate) | 26.11 | 26.11 |
| GFF | 36.13 | 36.09 |
| A4-Soft-NewGate (ours) | 36.38 | 36.04 |
| A5-Soft-NewGate | 35.06 | 34.72 |

### `NLM (N2_q25_tau0.015) + SwinFusion-Med` GPU Runtime (Tesla T4, PyTorch 2.11.0+cu130)
| Cohort | Pairs | Total Wall (s) | NLM+Gate Mean (ms) | SwinFusion GPU Mean (ms) | Combined Mean (ms) |
|---|---:|---:|---:|---:|---:|
| IXI (n=35) | 1260 | 1868.13 | 305.18 | 1123.69 | 1428.87 |
| CT-MRI (n=35) | 1470 | 2122.48 | 307.65 | 1083.92 | 1391.56 |
