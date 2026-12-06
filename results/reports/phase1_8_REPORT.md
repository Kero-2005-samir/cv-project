# Phase 1.8 Report: Noise-Aware Base Fusion (Controlled Fixed-Kappa Evaluation)

- **Timestamp:** `2026-11-30 17:23:45` (`jobs=6`, total elapsed `655.7s`, seed base `20261113`, bootstrap seed `771`)
- **Experimental Controls:** Identical Gaussian $\sigma=1.0$ decomposition, gated $5\times 5$ guided detail branch with **fixed $\kappa$** (`kappa=3.0` Harvard, `kappa=4.0` BraTS; selected on dev in Phase 1.6/1.7), strict zero test-set tuning. All B2/B3/B4 parameters ($\gamma, p$) selected exclusively on dev splits maximizing clean-reference $Q^{AB/F}$.

---

## 1. Dev-Only Hyperparameter Selection (B2, B3, B4)
 
| Dataset | Fixed $\kappa$ | B2 (`gamma`) | B2 Dev $Q$ | B3 (`gamma`) | B3 Dev $Q$ | B4 (`gamma`, `power`) | B4 Dev $Q$ |
|---|---|---|---|---|---|---|---|
| HARVARD | 3.0 | 0.25 | 0.57301 | 0.05 | 0.56381 | (0.5, 2.0) | 0.55602 |
| BRATS | 4.0 | 1.0 | 0.53116 | 0.05 | 0.54377 | (1.0, 2.0) | 0.48950 |

---

## 2. Harvard CT/MRI Held-Out Test Results

**Overall (All 6 Conditions Equally Weighted, Clean Ref):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `B0_IFS` | 0.2734 | 0.3242 | 0.3621 | 0.5300 | 0.1418 | 0.2056 | 0.0804 | 5.448 |
| `B1_LV` | 0.5574 | 0.3263 | 0.2938 | 0.5369 | 0.1463 | 0.2195 | 0.1669 | 6.178 |
| `B2_NoiseCorrected_LV` | 0.5604 | 0.3398 | 0.3056 | 0.5530 | 0.1543 | 0.2311 | 0.1646 | 6.019 |
| `B3_NoiseNormalized_LV` | 0.5545 | 0.3327 | 0.3044 | 0.5190 | 0.1595 | 0.2077 | 0.1624 | 6.195 |
| `B4_NoiseAware_Soft` | 0.5449 | 0.3180 | 0.3259 | 0.5679 | 0.1629 | 0.2245 | 0.1367 | 5.995 |
| `Patel_IFS_fixed` | 0.2642 | 0.2338 | 0.2725 | 0.4934 | 0.1113 | 0.1416 | 0.1449 | 5.988 |
| `GFF_original` | 0.4449 | 0.2494 | 0.2898 | 0.5464 | 0.1924 | 0.1654 | 0.1413 | 6.565 |
| `New_Candidate` | 0.5569 | 0.3291 | 0.2953 | 0.5375 | 0.1469 | 0.2205 | 0.1655 | 6.164 |

**Clean Condition (`sigma=0`, Clean Preservation):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `B0_IFS` | 0.3496 | 0.4147 | 0.7097 | 0.5532 | 0.1766 | 0.2812 | 0.0921 | 4.049 |
| `B1_LV` | 0.6297 | 0.4708 | 0.6561 | 0.5693 | 0.2035 | 0.3198 | 0.1801 | 4.891 |
| `B2_NoiseCorrected_LV` | 0.6295 | 0.4690 | 0.6562 | 0.5693 | 0.2032 | 0.3185 | 0.1802 | 4.861 |
| `B3_NoiseNormalized_LV` | 0.6289 | 0.4706 | 0.6554 | 0.5704 | 0.2030 | 0.3193 | 0.1801 | 4.888 |
| `B4_NoiseAware_Soft` | 0.6106 | 0.4019 | 0.6838 | 0.5848 | 0.2087 | 0.3018 | 0.1507 | 4.868 |
| `Patel_IFS_fixed` | 0.3533 | 0.4195 | 0.7099 | 0.5534 | 0.1778 | 0.2827 | 0.0931 | 4.090 |
| `GFF_original` | 0.5852 | 0.3512 | 0.7067 | 0.6319 | 0.2880 | 0.3098 | 0.1031 | 4.807 |
| `New_Candidate` | 0.6310 | 0.4758 | 0.6563 | 0.5694 | 0.2052 | 0.3216 | 0.1804 | 4.884 |

**Symmetric Noise (`2%`, `5%`, `10%`, Clean Ref):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `B0_IFS` | 0.2522 | 0.2995 | 0.2780 | 0.5186 | 0.1298 | 0.1781 | 0.0773 | 5.746 |
| `B1_LV` | 0.5478 | 0.3135 | 0.2380 | 0.5432 | 0.1465 | 0.2178 | 0.1642 | 6.246 |
| `B2_NoiseCorrected_LV` | 0.5476 | 0.3218 | 0.2428 | 0.5530 | 0.1486 | 0.2290 | 0.1608 | 6.087 |
| `B3_NoiseNormalized_LV` | 0.5467 | 0.3132 | 0.2375 | 0.5432 | 0.1460 | 0.2175 | 0.1642 | 6.243 |
| `B4_NoiseAware_Soft` | 0.5308 | 0.3070 | 0.2623 | 0.5674 | 0.1563 | 0.2185 | 0.1336 | 6.084 |
| `Patel_IFS_fixed` | 0.2587 | 0.2008 | 0.2064 | 0.4782 | 0.1018 | 0.1200 | 0.1489 | 6.523 |
| `GFF_original` | 0.4612 | 0.2575 | 0.2572 | 0.5877 | 0.1858 | 0.1662 | 0.1289 | 6.747 |
| `New_Candidate` | 0.5473 | 0.3159 | 0.2397 | 0.5439 | 0.1467 | 0.2187 | 0.1617 | 6.231 |

**Asymmetric Noise (`10%/2%`, `2%/10%`, Clean Ref):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `B0_IFS` | 0.2672 | 0.3159 | 0.3145 | 0.5357 | 0.1423 | 0.2092 | 0.0793 | 5.700 |
| `B1_LV` | 0.5356 | 0.2732 | 0.1963 | 0.5113 | 0.1175 | 0.1718 | 0.1645 | 6.719 |
| `B2_NoiseCorrected_LV` | 0.5450 | 0.3021 | 0.2244 | 0.5449 | 0.1382 | 0.1904 | 0.1627 | 6.497 |
| `B3_NoiseNormalized_LV` | 0.5290 | 0.2931 | 0.2292 | 0.4570 | 0.1579 | 0.1372 | 0.1507 | 6.778 |
| `B4_NoiseAware_Soft` | 0.5332 | 0.2925 | 0.2424 | 0.5601 | 0.1500 | 0.1950 | 0.1344 | 6.424 |
| `Patel_IFS_fixed` | 0.2277 | 0.1905 | 0.1530 | 0.4863 | 0.0922 | 0.1037 | 0.1648 | 6.134 |
| `GFF_original` | 0.3504 | 0.1863 | 0.1303 | 0.4419 | 0.1546 | 0.0920 | 0.1790 | 7.170 |
| `New_Candidate` | 0.5343 | 0.2757 | 0.1981 | 0.5119 | 0.1179 | 0.1726 | 0.1638 | 6.704 |

**Overall Evaluated vs. NOISY Inputs `(an, bn)`:**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `B0_IFS` | 0.2312 | 0.2746 | 0.5349 | 0.5152 | 0.1324 | 0.1668 | 0.0804 | 5.448 |
| `B1_LV` | 0.4385 | 0.2809 | 0.4856 | 0.5378 | 0.1320 | 0.1856 | 0.1669 | 6.178 |
| `B2_NoiseCorrected_LV` | 0.4227 | 0.2936 | 0.4942 | 0.5421 | 0.1362 | 0.1885 | 0.1646 | 6.019 |
| `B3_NoiseNormalized_LV` | 0.4324 | 0.2887 | 0.4824 | 0.5175 | 0.1378 | 0.1757 | 0.1624 | 6.195 |
| `B4_NoiseAware_Soft` | 0.4056 | 0.2746 | 0.5143 | 0.5583 | 0.1467 | 0.1845 | 0.1367 | 5.995 |
| `Patel_IFS_fixed` | 0.3359 | 0.3063 | 0.5801 | 0.5229 | 0.1557 | 0.1532 | 0.1449 | 5.988 |
| `GFF_original` | 0.5543 | 0.3476 | 0.6165 | 0.5898 | 0.3187 | 0.2631 | 0.1413 | 6.565 |
| `New_Candidate` | 0.4316 | 0.2786 | 0.4752 | 0.5363 | 0.1292 | 0.1836 | 0.1655 | 6.164 |

**Harvard CT/MRI — Asymmetric Noise-Bias Diagnostic (Foreground Weight on Noisier Modality):**

| Method | Condition | Mean Noisy Weight | Frac Weight > 0.5 | NMI(Clean Src, F) | NMI(Noisy Src, F) |
|---|---|---|---|---|---|
| `B0_IFS` | CT_high | 0.237 | 0.237 | 0.3606 | 0.2762 |
| `B0_IFS` | MRI_high | 0.279 | 0.279 | 0.3599 | 0.2668 |
| `B1_LV` | CT_high | 0.780 | 0.780 | 0.2648 | 0.2750 |
| `B1_LV` | MRI_high | 0.818 | 0.818 | 0.2908 | 0.2622 |
| `B2_NoiseCorrected_LV` | CT_high | 0.398 | 0.165 | 0.3304 | 0.2651 |
| `B2_NoiseCorrected_LV` | MRI_high | 0.432 | 0.186 | 0.3591 | 0.2538 |
| `B3_NoiseNormalized_LV` | CT_high | 0.471 | 0.471 | 0.3673 | 0.2062 |
| `B3_NoiseNormalized_LV` | MRI_high | 0.497 | 0.497 | 0.3944 | 0.2044 |
| `B4_NoiseAware_Soft` | CT_high | 0.417 | 0.133 | 0.3176 | 0.2599 |
| `B4_NoiseAware_Soft` | MRI_high | 0.427 | 0.127 | 0.3546 | 0.2380 |

**Harvard CT/MRI — Key Paired Comparisons vs. `B1_LV`, `New_Candidate`, and `GFF_original` (Overall Clean Ref, Full-Family Holm p):**

| Method | Comparator | Metric | Diff | 95% Boot CI | Raw p | Holm p (Full) | W/L/T |
|---|---|---|---|---|---|---|---|
| `B2_NoiseCorrected_LV` | `B1_LV` | qabf | +0.00302 | [+0.00226, +0.00378] | 0.0001221 | 0.00769 | 14/1/0 |
| `B2_NoiseCorrected_LV` | `B1_LV` | nmi | +0.01350 | [+0.01193, +0.01526] | 6.104e-05 | 0.007324 | 15/0/0 |
| `B2_NoiseCorrected_LV` | `B1_LV` | ssim | +0.01177 | [+0.00838, +0.01570] | 6.104e-05 | 0.007324 | 15/0/0 |
| `B2_NoiseCorrected_LV` | `B1_LV` | vif | +0.00795 | [+0.00671, +0.00941] | 6.104e-05 | 0.007324 | 15/0/0 |
| `B2_NoiseCorrected_LV` | `New_Candidate` | qabf | +0.00351 | [+0.00236, +0.00489] | 0.0001831 | 0.009888 | 14/1/0 |
| `B2_NoiseCorrected_LV` | `New_Candidate` | nmi | +0.01064 | [+0.00872, +0.01278] | 6.104e-05 | 0.007324 | 15/0/0 |
| `B2_NoiseCorrected_LV` | `New_Candidate` | ssim | +0.01031 | [+0.00776, +0.01330] | 6.104e-05 | 0.007324 | 15/0/0 |
| `B2_NoiseCorrected_LV` | `New_Candidate` | vif | +0.00740 | [+0.00597, +0.00904] | 6.104e-05 | 0.007324 | 15/0/0 |
| `B2_NoiseCorrected_LV` | `GFF_original` | qabf | +0.11546 | [+0.10339, +0.12855] | 6.104e-05 | 0.007324 | 15/0/0 |
| `B2_NoiseCorrected_LV` | `GFF_original` | nmi | +0.09039 | [+0.08447, +0.09732] | 6.104e-05 | 0.007324 | 15/0/0 |
| `B2_NoiseCorrected_LV` | `GFF_original` | ssim | +0.01577 | [-0.00176, +0.03346] | 0.1205 | 1 | 10/5/0 |
| `B2_NoiseCorrected_LV` | `GFF_original` | vif | -0.03816 | [-0.05078, -0.02286] | 0.001526 | 0.05951 | 1/14/0 |
| `B3_NoiseNormalized_LV` | `B1_LV` | qabf | -0.00290 | [-0.00582, -0.00003] | 0.04791 | 0.7666 | 4/11/0 |
| `B3_NoiseNormalized_LV` | `B1_LV` | nmi | +0.00646 | [+0.00385, +0.00873] | 0.0006104 | 0.02563 | 14/1/0 |
| `B3_NoiseNormalized_LV` | `B1_LV` | ssim | +0.01058 | [+0.00742, +0.01390] | 0.0001221 | 0.00769 | 14/1/0 |
| `B3_NoiseNormalized_LV` | `B1_LV` | vif | +0.01316 | [+0.00980, +0.01641] | 0.0001221 | 0.00769 | 14/1/0 |
| `B3_NoiseNormalized_LV` | `New_Candidate` | qabf | -0.00241 | [-0.00551, +0.00055] | 0.1514 | 1 | 4/11/0 |
| `B3_NoiseNormalized_LV` | `New_Candidate` | nmi | +0.00360 | [+0.00100, +0.00593] | 0.01508 | 0.3166 | 11/4/0 |
| `B3_NoiseNormalized_LV` | `New_Candidate` | ssim | +0.00912 | [+0.00579, +0.01277] | 0.0003052 | 0.01587 | 13/2/0 |
| `B3_NoiseNormalized_LV` | `New_Candidate` | vif | +0.01262 | [+0.00930, +0.01596] | 0.0001221 | 0.00769 | 14/1/0 |
| `B3_NoiseNormalized_LV` | `GFF_original` | qabf | +0.10954 | [+0.09721, +0.12305] | 6.104e-05 | 0.007324 | 15/0/0 |
| `B3_NoiseNormalized_LV` | `GFF_original` | nmi | +0.08335 | [+0.07944, +0.08772] | 6.104e-05 | 0.007324 | 15/0/0 |
| `B3_NoiseNormalized_LV` | `GFF_original` | ssim | +0.01458 | [+0.00143, +0.02807] | 0.06372 | 0.8921 | 11/4/0 |
| `B3_NoiseNormalized_LV` | `GFF_original` | vif | -0.03295 | [-0.04287, -0.02147] | 0.0003052 | 0.01587 | 1/14/0 |
| `B4_NoiseAware_Soft` | `B1_LV` | qabf | -0.01250 | [-0.01530, -0.00997] | 6.104e-05 | 0.007324 | 0/15/0 |
| `B4_NoiseAware_Soft` | `B1_LV` | nmi | -0.00830 | [-0.01379, -0.00238] | 0.008362 | 0.209 | 2/13/0 |
| `B4_NoiseAware_Soft` | `B1_LV` | ssim | +0.03213 | [+0.02636, +0.03763] | 6.104e-05 | 0.007324 | 15/0/0 |
| `B4_NoiseAware_Soft` | `B1_LV` | vif | +0.01660 | [+0.01547, +0.01768] | 6.104e-05 | 0.007324 | 15/0/0 |
| `B4_NoiseAware_Soft` | `New_Candidate` | qabf | -0.01201 | [-0.01461, -0.00983] | 6.104e-05 | 0.007324 | 0/15/0 |
| `B4_NoiseAware_Soft` | `New_Candidate` | nmi | -0.01116 | [-0.01648, -0.00512] | 0.005371 | 0.1504 | 1/14/0 |
| `B4_NoiseAware_Soft` | `New_Candidate` | ssim | +0.03066 | [+0.02539, +0.03555] | 6.104e-05 | 0.007324 | 15/0/0 |
| `B4_NoiseAware_Soft` | `New_Candidate` | vif | +0.01606 | [+0.01471, +0.01722] | 6.104e-05 | 0.007324 | 15/0/0 |
| `B4_NoiseAware_Soft` | `GFF_original` | qabf | +0.09994 | [+0.08706, +0.11395] | 6.104e-05 | 0.007324 | 15/0/0 |
| `B4_NoiseAware_Soft` | `GFF_original` | nmi | +0.06859 | [+0.05913, +0.07898] | 6.104e-05 | 0.007324 | 15/0/0 |
| `B4_NoiseAware_Soft` | `GFF_original` | ssim | +0.03612 | [+0.01879, +0.05382] | 0.003357 | 0.1007 | 13/2/0 |
| `B4_NoiseAware_Soft` | `GFF_original` | vif | -0.02950 | [-0.04132, -0.01532] | 0.005371 | 0.1504 | 1/14/0 |

---

## 2. BraTS T1w/T2w Held-Out Test Results

**Overall (All 6 Conditions Equally Weighted, Clean Ref):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `B0_IFS` | 0.4192 | 0.4510 | 0.3123 | 0.7260 | 0.2748 | 0.3316 | 0.0523 | 4.559 |
| `B1_LV` | 0.5270 | 0.4023 | 0.2216 | 0.6786 | 0.1975 | 0.2842 | 0.1159 | 5.329 |
| `B2_NoiseCorrected_LV` | 0.5364 | 0.4193 | 0.2371 | 0.7131 | 0.2195 | 0.3012 | 0.0974 | 4.963 |
| `B3_NoiseNormalized_LV` | 0.5388 | 0.4110 | 0.2299 | 0.6509 | 0.2133 | 0.2583 | 0.1131 | 5.376 |
| `B4_NoiseAware_Soft` | 0.4970 | 0.3764 | 0.2455 | 0.7283 | 0.2242 | 0.2949 | 0.0751 | 4.906 |
| `Patel_IFS_fixed` | 0.3824 | 0.3269 | 0.2423 | 0.6632 | 0.2060 | 0.2071 | 0.1212 | 5.513 |
| `GFF_original` | 0.4538 | 0.3176 | 0.2467 | 0.6728 | 0.2459 | 0.2160 | 0.1125 | 5.875 |
| `New_Candidate` | 0.5269 | 0.4057 | 0.2218 | 0.6797 | 0.1965 | 0.2850 | 0.1145 | 5.302 |

**Clean Condition (`sigma=0`, Clean Preservation):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `B0_IFS` | 0.5162 | 0.5670 | 0.8424 | 0.7552 | 0.3293 | 0.4554 | 0.0615 | 2.691 |
| `B1_LV` | 0.5939 | 0.5696 | 0.7767 | 0.7261 | 0.2626 | 0.4226 | 0.1216 | 2.918 |
| `B2_NoiseCorrected_LV` | 0.5939 | 0.5696 | 0.7764 | 0.7260 | 0.2622 | 0.4225 | 0.1218 | 2.918 |
| `B3_NoiseNormalized_LV` | 0.5939 | 0.5699 | 0.7765 | 0.7260 | 0.2622 | 0.4226 | 0.1217 | 2.917 |
| `B4_NoiseAware_Soft` | 0.5342 | 0.4567 | 0.7931 | 0.7471 | 0.2732 | 0.4024 | 0.0846 | 2.841 |
| `Patel_IFS_fixed` | 0.5158 | 0.5689 | 0.8422 | 0.7552 | 0.3281 | 0.4552 | 0.0625 | 2.693 |
| `GFF_original` | 0.6422 | 0.4988 | 0.8399 | 0.7776 | 0.4032 | 0.4741 | 0.0667 | 2.804 |
| `New_Candidate` | 0.5939 | 0.5701 | 0.7767 | 0.7261 | 0.2626 | 0.4227 | 0.1216 | 2.918 |

**Symmetric Noise (`2%`, `5%`, `10%`, Clean Ref):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `B0_IFS` | 0.3903 | 0.4181 | 0.1859 | 0.7067 | 0.2574 | 0.2817 | 0.0495 | 5.090 |
| `B1_LV` | 0.5196 | 0.3908 | 0.1211 | 0.6896 | 0.1977 | 0.2874 | 0.1190 | 5.532 |
| `B2_NoiseCorrected_LV` | 0.5115 | 0.3934 | 0.1360 | 0.7194 | 0.2056 | 0.2928 | 0.0947 | 5.178 |
| `B3_NoiseNormalized_LV` | 0.5185 | 0.3906 | 0.1209 | 0.6896 | 0.1977 | 0.2869 | 0.1191 | 5.532 |
| `B4_NoiseAware_Soft` | 0.4739 | 0.3664 | 0.1463 | 0.7301 | 0.2142 | 0.2857 | 0.0723 | 5.121 |
| `Patel_IFS_fixed` | 0.3708 | 0.2810 | 0.1374 | 0.6383 | 0.1898 | 0.1656 | 0.1266 | 6.294 |
| `GFF_original` | 0.4716 | 0.3138 | 0.1657 | 0.7188 | 0.2418 | 0.2085 | 0.0960 | 6.105 |
| `New_Candidate` | 0.5188 | 0.3933 | 0.1205 | 0.6902 | 0.1955 | 0.2867 | 0.1171 | 5.506 |

**Asymmetric Noise (`10%/2%`, `2%/10%`, Clean Ref):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `B0_IFS` | 0.4140 | 0.4424 | 0.2368 | 0.7406 | 0.2736 | 0.3447 | 0.0519 | 4.696 |
| `B1_LV` | 0.5046 | 0.3357 | 0.0950 | 0.6382 | 0.1647 | 0.2103 | 0.1083 | 6.230 |
| `B2_NoiseCorrected_LV` | 0.5451 | 0.3831 | 0.1193 | 0.6973 | 0.2189 | 0.2530 | 0.0893 | 5.663 |
| `B3_NoiseNormalized_LV` | 0.5418 | 0.3620 | 0.1203 | 0.5555 | 0.2124 | 0.1333 | 0.0998 | 6.372 |
| `B4_NoiseAware_Soft` | 0.5131 | 0.3513 | 0.1205 | 0.7161 | 0.2148 | 0.2548 | 0.0746 | 5.615 |
| `Patel_IFS_fixed` | 0.3331 | 0.2746 | 0.0998 | 0.6545 | 0.1692 | 0.1452 | 0.1424 | 5.753 |
| `GFF_original` | 0.3329 | 0.2327 | 0.0715 | 0.5515 | 0.1735 | 0.0982 | 0.1602 | 7.064 |
| `New_Candidate` | 0.5057 | 0.3422 | 0.0964 | 0.6408 | 0.1650 | 0.2136 | 0.1071 | 6.189 |

**Overall Evaluated vs. NOISY Inputs `(an, bn)`:**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `B0_IFS` | 0.2677 | 0.3490 | 0.5718 | 0.6958 | 0.1890 | 0.2309 | 0.0523 | 4.559 |
| `B1_LV` | 0.3469 | 0.3254 | 0.4990 | 0.6668 | 0.1478 | 0.2055 | 0.1159 | 5.329 |
| `B2_NoiseCorrected_LV` | 0.3198 | 0.3432 | 0.5215 | 0.6825 | 0.1619 | 0.2161 | 0.0974 | 4.963 |
| `B3_NoiseNormalized_LV` | 0.3467 | 0.3338 | 0.4924 | 0.6409 | 0.1523 | 0.1876 | 0.1131 | 5.376 |
| `B4_NoiseAware_Soft` | 0.2944 | 0.3075 | 0.5301 | 0.6972 | 0.1644 | 0.2083 | 0.0751 | 4.906 |
| `Patel_IFS_fixed` | 0.4101 | 0.3874 | 0.6271 | 0.7068 | 0.2273 | 0.2042 | 0.1212 | 5.513 |
| `GFF_original` | 0.5734 | 0.4221 | 0.6655 | 0.7209 | 0.3671 | 0.3241 | 0.1125 | 5.875 |
| `New_Candidate` | 0.3379 | 0.3212 | 0.4873 | 0.6651 | 0.1421 | 0.2019 | 0.1145 | 5.302 |

**BraTS T1w/T2w — Asymmetric Noise-Bias Diagnostic (Foreground Weight on Noisier Modality):**

| Method | Condition | Mean Noisy Weight | Frac Weight > 0.5 | NMI(Clean Src, F) | NMI(Noisy Src, F) |
|---|---|---|---|---|---|
| `B0_IFS` | T1_high | 0.046 | 0.046 | 0.5355 | 0.3924 |
| `B0_IFS` | T2_high | 0.249 | 0.249 | 0.3865 | 0.4554 |
| `B1_LV` | T1_high | 0.900 | 0.900 | 0.3376 | 0.3352 |
| `B1_LV` | T2_high | 0.878 | 0.878 | 0.3322 | 0.3379 |
| `B2_NoiseCorrected_LV` | T1_high | 0.412 | 0.052 | 0.4300 | 0.3243 |
| `B2_NoiseCorrected_LV` | T2_high | 0.392 | 0.036 | 0.4436 | 0.3345 |
| `B3_NoiseNormalized_LV` | T1_high | 0.602 | 0.602 | 0.4217 | 0.2929 |
| `B3_NoiseNormalized_LV` | T2_high | 0.587 | 0.587 | 0.4300 | 0.3036 |
| `B4_NoiseAware_Soft` | T1_high | 0.432 | 0.052 | 0.3834 | 0.3167 |
| `B4_NoiseAware_Soft` | T2_high | 0.415 | 0.036 | 0.3810 | 0.3242 |

**BraTS T1w/T2w — Key Paired Comparisons vs. `B1_LV`, `New_Candidate`, and `GFF_original` (Overall Clean Ref, Full-Family Holm p):**

| Method | Comparator | Metric | Diff | 95% Boot CI | Raw p | Holm p (Full) | W/L/T |
|---|---|---|---|---|---|---|---|
| `B2_NoiseCorrected_LV` | `B1_LV` | qabf | +0.00944 | [+0.00612, +0.01333] | 0.0009766 | 0.05859 | 11/1/0 |
| `B2_NoiseCorrected_LV` | `B1_LV` | nmi | +0.01706 | [+0.01460, +0.01951] | 0.0004883 | 0.05859 | 12/0/0 |
| `B2_NoiseCorrected_LV` | `B1_LV` | ssim | +0.01552 | [+0.01189, +0.01915] | 0.0004883 | 0.05859 | 12/0/0 |
| `B2_NoiseCorrected_LV` | `B1_LV` | vif | +0.02192 | [+0.01808, +0.02581] | 0.0004883 | 0.05859 | 12/0/0 |
| `B2_NoiseCorrected_LV` | `New_Candidate` | qabf | +0.00947 | [+0.00609, +0.01328] | 0.0009766 | 0.05859 | 11/1/0 |
| `B2_NoiseCorrected_LV` | `New_Candidate` | nmi | +0.01359 | [+0.01148, +0.01570] | 0.0004883 | 0.05859 | 12/0/0 |
| `B2_NoiseCorrected_LV` | `New_Candidate` | ssim | +0.01531 | [+0.01186, +0.01877] | 0.0004883 | 0.05859 | 12/0/0 |
| `B2_NoiseCorrected_LV` | `New_Candidate` | vif | +0.02297 | [+0.01935, +0.02659] | 0.0004883 | 0.05859 | 12/0/0 |
| `B2_NoiseCorrected_LV` | `GFF_original` | qabf | +0.08263 | [+0.07449, +0.09229] | 0.0004883 | 0.05859 | 12/0/0 |
| `B2_NoiseCorrected_LV` | `GFF_original` | nmi | +0.10172 | [+0.09570, +0.10719] | 0.0004883 | 0.05859 | 12/0/0 |
| `B2_NoiseCorrected_LV` | `GFF_original` | ssim | -0.00955 | [-0.01401, -0.00474] | 0.006836 | 0.08887 | 1/11/0 |
| `B2_NoiseCorrected_LV` | `GFF_original` | vif | -0.02646 | [-0.03538, -0.01693] | 0.0004883 | 0.05859 | 0/12/0 |
| `B3_NoiseNormalized_LV` | `B1_LV` | qabf | +0.01183 | [+0.00560, +0.01902] | 0.003418 | 0.05859 | 11/1/0 |
| `B3_NoiseNormalized_LV` | `B1_LV` | nmi | +0.00873 | [+0.00752, +0.01015] | 0.0004883 | 0.05859 | 12/0/0 |
| `B3_NoiseNormalized_LV` | `B1_LV` | ssim | +0.00830 | [+0.00717, +0.00964] | 0.0004883 | 0.05859 | 12/0/0 |
| `B3_NoiseNormalized_LV` | `B1_LV` | vif | +0.01581 | [+0.01256, +0.01924] | 0.0004883 | 0.05859 | 12/0/0 |
| `B3_NoiseNormalized_LV` | `New_Candidate` | qabf | +0.01187 | [+0.00535, +0.01913] | 0.003418 | 0.05859 | 11/1/0 |
| `B3_NoiseNormalized_LV` | `New_Candidate` | nmi | +0.00526 | [+0.00408, +0.00666] | 0.0004883 | 0.05859 | 12/0/0 |
| `B3_NoiseNormalized_LV` | `New_Candidate` | ssim | +0.00810 | [+0.00699, +0.00941] | 0.0004883 | 0.05859 | 12/0/0 |
| `B3_NoiseNormalized_LV` | `New_Candidate` | vif | +0.01686 | [+0.01373, +0.02017] | 0.0004883 | 0.05859 | 12/0/0 |
| `B3_NoiseNormalized_LV` | `GFF_original` | qabf | +0.08502 | [+0.07764, +0.09285] | 0.0004883 | 0.05859 | 12/0/0 |
| `B3_NoiseNormalized_LV` | `GFF_original` | nmi | +0.09338 | [+0.08845, +0.09864] | 0.0004883 | 0.05859 | 12/0/0 |
| `B3_NoiseNormalized_LV` | `GFF_original` | ssim | -0.01676 | [-0.02251, -0.01179] | 0.0004883 | 0.05859 | 0/12/0 |
| `B3_NoiseNormalized_LV` | `GFF_original` | vif | -0.03257 | [-0.04157, -0.02332] | 0.0004883 | 0.05859 | 0/12/0 |
| `B4_NoiseAware_Soft` | `B1_LV` | qabf | -0.02999 | [-0.03889, -0.02209] | 0.0004883 | 0.05859 | 0/12/0 |
| `B4_NoiseAware_Soft` | `B1_LV` | nmi | -0.02583 | [-0.03048, -0.02174] | 0.0004883 | 0.05859 | 0/12/0 |
| `B4_NoiseAware_Soft` | `B1_LV` | ssim | +0.02386 | [+0.01946, +0.02846] | 0.0004883 | 0.05859 | 12/0/0 |
| `B4_NoiseAware_Soft` | `B1_LV` | vif | +0.02669 | [+0.02114, +0.03171] | 0.0004883 | 0.05859 | 12/0/0 |
| `B4_NoiseAware_Soft` | `New_Candidate` | qabf | -0.02996 | [-0.03866, -0.02245] | 0.0004883 | 0.05859 | 0/12/0 |
| `B4_NoiseAware_Soft` | `New_Candidate` | nmi | -0.02930 | [-0.03405, -0.02526] | 0.0004883 | 0.05859 | 0/12/0 |
| `B4_NoiseAware_Soft` | `New_Candidate` | ssim | +0.02365 | [+0.01946, +0.02802] | 0.0004883 | 0.05859 | 12/0/0 |
| `B4_NoiseAware_Soft` | `New_Candidate` | vif | +0.02774 | [+0.02249, +0.03248] | 0.0004883 | 0.05859 | 12/0/0 |
| `B4_NoiseAware_Soft` | `GFF_original` | qabf | +0.04320 | [+0.02930, +0.05847] | 0.0004883 | 0.05859 | 12/0/0 |
| `B4_NoiseAware_Soft` | `GFF_original` | nmi | +0.05883 | [+0.05341, +0.06396] | 0.0004883 | 0.05859 | 12/0/0 |
| `B4_NoiseAware_Soft` | `GFF_original` | ssim | -0.00120 | [-0.00606, +0.00411] | 0.4697 | 1 | 5/7/0 |
| `B4_NoiseAware_Soft` | `GFF_original` | vif | -0.02169 | [-0.02998, -0.01275] | 0.001465 | 0.05859 | 1/11/0 |

---

## 3. Clean Single-Process, Single-Thread Timing (`warmups=20`, `repeats=120`)

| Dataset (Shape) | Method | Mean +- Std (ms) | Median (ms) | p10-p90 (ms) |
|---|---|---|---|---|
| Harvard (256x256) | `Patel_IFS_fixed` | 11.89 +- 1.36 | 11.73 | 10.46-13.28 |
| Harvard (256x256) | `GFF_original` | 33.87 +- 3.09 | 32.76 | 30.57-38.53 |
| Harvard (256x256) | `New_Candidate` | 13.26 +- 0.87 | 13.10 | 12.19-14.38 |
| Harvard (256x256) | `B0_IFS` | 14.20 +- 0.97 | 14.12 | 13.02-15.61 |
| Harvard (256x256) | `B1_LV` | 13.15 +- 0.88 | 12.93 | 12.20-14.58 |
| Harvard (256x256) | `B2_NoiseCorrected_LV` | 15.57 +- 0.95 | 15.53 | 14.40-16.76 |
| Harvard (256x256) | `B3_NoiseNormalized_LV` | 15.37 +- 0.93 | 15.24 | 14.27-16.46 |
| Harvard (256x256) | `B4_NoiseAware_Soft` | 15.95 +- 1.02 | 15.90 | 14.64-17.31 |
| Brats (240x240) | `Patel_IFS_fixed` | 6.71 +- 0.63 | 6.52 | 6.11-7.63 |
| Brats (240x240) | `GFF_original` | 19.15 +- 1.02 | 18.91 | 18.02-20.45 |
| Brats (240x240) | `New_Candidate` | 8.94 +- 0.79 | 8.72 | 8.13-10.02 |
| Brats (240x240) | `B0_IFS` | 10.79 +- 0.95 | 10.69 | 9.66-11.75 |
| Brats (240x240) | `B1_LV` | 9.12 +- 0.79 | 8.94 | 8.24-10.28 |
| Brats (240x240) | `B2_NoiseCorrected_LV` | 11.27 +- 0.82 | 11.32 | 10.17-12.21 |
| Brats (240x240) | `B3_NoiseNormalized_LV` | 11.06 +- 0.74 | 10.88 | 10.15-12.01 |
| Brats (240x240) | `B4_NoiseAware_Soft` | 11.89 +- 1.22 | 11.73 | 10.50-13.37 |

---

## 4. Honest Synthesis & Trade-Offs
- **Harvard:** Highest $Q^{AB/F}$ among noise-aware bases is `B2_NoiseCorrected_LV` (`Q=0.5604`, `NMI=0.3398`, `SSIM=0.3056`, `VIF=0.1543`) vs `B1_LV` (`Q=0.5574`, `NMI=0.3263`, `SSIM=0.2938`, `VIF=0.1463`); highest `VIF` among B2–B4 is `B4_NoiseAware_Soft` (`VIF=0.1629` vs `GFF_original=0.1924`).
- **BraTS:** Highest $Q^{AB/F}$ among noise-aware bases is `B3_NoiseNormalized_LV` (`Q=0.5388`, `NMI=0.4110`, `SSIM=0.2299`, `VIF=0.2133`) vs `B1_LV` (`Q=0.5270`, `NMI=0.4023`, `SSIM=0.2216`, `VIF=0.1975`); highest `VIF` among B2–B4 is `B4_NoiseAware_Soft` (`VIF=0.2242` vs `GFF_original=0.2459`).
