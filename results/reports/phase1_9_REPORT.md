# Phase 1.9 Report: Final Controlled Ablation, Sensitivity & Confirmatory Selection

- **Timestamp:** `2026-12-01 00:58:08` (`jobs=6`, total elapsed `1954.7s`, seed base `20261113`, bootstrap seed `771`)
- **Primary Candidate:** `B2_NoiseCorrected_LV` ($\tilde{v}_i = \max(0, v_i - \gamma e_i^2)$ WTA).
- **Leakage Discipline:** Sensitivity sweeps, `A5` Ridge fitting, and model selection ran strictly on development splits. Previously inspected Harvard (`15` pairs) and BraTS (`12` subjects) test splits are explicitly labeled **Exploratory**; independent unseen BraTS subjects (`data_brats_confirmatory/`) are evaluated once in **Confirmatory** mode using the frozen dev-selected model.

---

## 1. Frozen Final Model Selection (Dev-Only Criterion)

- **Selected Simplest Effective Configuration:** `A5_B2_GF_Ridge`
- **Decision Rationale:** Selected A5 (Adaptive Ridge) because mean dev Q_AB/F gain over fixed-kappa A4 was +0.00521 (>= +0.0020 threshold).

| Dataset | Dev Fixed (`gamma`, `kappa`, `tau_n`, `bw`, `gw`) | A4 Dev $Q$ | A5 Ridge Dev $Q$ | Dev $\Delta$ (A5 - A4) | A4 Latency (ms) | A5 Latency (ms) |
|---|---|---|---|---|---|---|
| HARVARD | (0.25, 3.0, 0.015, 5, 5) | 0.57301 | 0.57607 | +0.00305 | 20.28 | 19.82 |
| BRATS | (0.75, 5.0, 0.015, 5, 5) | 0.53180 | 0.53917 | +0.00737 | 12.47 | 13.21 |

---

## 2. Development-Set Ablation & Sensitivity Summary

**HARVARD Dev Sensitivity Optima (Single-Factor Sweeps on Dev Split Only):**

| Parameter | Best Value | Best Dev Q_AB/F | Clean Q_AB/F @ Best | Asym Noisy Weight @ Best |
|---|---|---|---|---|
| `gamma` | 0.25 | 0.57301 | 0.65313 | 0.407 |
| `kappa` | 3.0 | 0.57301 | 0.65313 | 0.407 |
| `tau_n` | 0.015 | 0.57301 | 0.65313 | 0.407 |
| `window_joint` | 5.0 | 0.57301 | 0.65313 | 0.407 |
| `base_win` | 5.0 | 0.57301 | 0.65313 | 0.407 |
| `gf_win` | 3.0 | 0.57402 | 0.65311 | 0.407 |

**HARVARD Dev Ablation (`N=50` dev cases):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `A0_Patel` | 0.2689 | 0.2312 | 0.2657 | 0.4895 | 0.1167 | 0.1417 | 0.1443 | 5.924 |
| `A1_LV_Raw` | 0.5222 | 0.2553 | 0.2525 | 0.4906 | 0.1412 | 0.1728 | 0.2112 | 6.611 |
| `A2_B2_Raw` | 0.5225 | 0.2636 | 0.2558 | 0.5047 | 0.1453 | 0.1775 | 0.2081 | 6.520 |
| `A3_B2_GF_Ungated` | 0.5644 | 0.3334 | 0.2996 | 0.5450 | 0.1619 | 0.2283 | 0.1560 | 5.954 |
| `A4_B2_GF_Gated` | 0.5730 | 0.3388 | 0.3007 | 0.5447 | 0.1675 | 0.2357 | 0.1631 | 5.986 |
| `A5_B2_GF_Ridge` | 0.5761 | 0.3461 | 0.3033 | 0.5457 | 0.1701 | 0.2408 | 0.1627 | 5.944 |

**BRATS Dev Sensitivity Optima (Single-Factor Sweeps on Dev Split Only):**

| Parameter | Best Value | Best Dev Q_AB/F | Clean Q_AB/F @ Best | Asym Noisy Weight @ Best |
|---|---|---|---|---|
| `gamma` | 0.75 | 0.53150 | 0.58979 | 0.402 |
| `kappa` | 5.0 | 0.53139 | 0.58869 | 0.395 |
| `tau_n` | 0.015 | 0.53116 | 0.58973 | 0.395 |
| `window_joint` | 11.0 | 0.54788 | 0.60444 | 0.410 |
| `base_win` | 11.0 | 0.54994 | 0.60419 | 0.410 |
| `gf_win` | 5.0 | 0.53116 | 0.58973 | 0.395 |

**BRATS Dev Ablation (`N=12` dev cases):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `A0_Patel` | 0.3842 | 0.3251 | 0.2436 | 0.6726 | 0.2017 | 0.2064 | 0.1210 | 5.495 |
| `A1_LV_Raw` | 0.4519 | 0.3172 | 0.2144 | 0.6374 | 0.1803 | 0.2075 | 0.1564 | 6.125 |
| `A2_B2_Raw` | 0.4519 | 0.3250 | 0.2172 | 0.6622 | 0.1889 | 0.2112 | 0.1497 | 5.983 |
| `A3_B2_GF_Ungated` | 0.5202 | 0.4205 | 0.2427 | 0.7332 | 0.2126 | 0.2969 | 0.0821 | 4.876 |
| `A4_B2_GF_Gated` | 0.5318 | 0.4280 | 0.2458 | 0.7332 | 0.2245 | 0.3090 | 0.0879 | 4.884 |
| `A5_B2_GF_Ridge` | 0.5392 | 0.4302 | 0.2457 | 0.7332 | 0.2274 | 0.3183 | 0.0899 | 4.890 |

---

## 3. Harvard CT/MRI (Exploratory Test Split) (`N=15`)

**Overall (All 6 Conditions Equally Weighted, Clean Ref):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `A0_Patel` | 0.2642 | 0.2338 | 0.2725 | 0.4934 | 0.1113 | 0.1416 | 0.1449 | 5.988 |
| `A1_LV_Raw` | 0.5097 | 0.2549 | 0.2496 | 0.4979 | 0.1285 | 0.1661 | 0.2119 | 6.673 |
| `A2_B2_Raw` | 0.5100 | 0.2625 | 0.2533 | 0.5119 | 0.1328 | 0.1707 | 0.2094 | 6.587 |
| `A3_B2_GF_Ungated` | 0.5544 | 0.3352 | 0.3046 | 0.5532 | 0.1503 | 0.2257 | 0.1577 | 5.990 |
| `A4_B2_GF_Gated` | 0.5604 | 0.3398 | 0.3056 | 0.5530 | 0.1543 | 0.2311 | 0.1646 | 6.019 |
| `A5_B2_GF_Ridge` | 0.5589 | 0.3451 | 0.3085 | 0.5540 | 0.1550 | 0.2346 | 0.1629 | 5.981 |

**Clean Preservation (`sigma=0`):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `A0_Patel` | 0.3533 | 0.4195 | 0.7099 | 0.5534 | 0.1778 | 0.2827 | 0.0931 | 4.090 |
| `A1_LV_Raw` | 0.6323 | 0.4821 | 0.6561 | 0.5694 | 0.2075 | 0.3225 | 0.1806 | 4.865 |
| `A2_B2_Raw` | 0.6318 | 0.4795 | 0.6563 | 0.5694 | 0.2067 | 0.3211 | 0.1807 | 4.851 |
| `A3_B2_GF_Ungated` | 0.6202 | 0.4304 | 0.6475 | 0.5674 | 0.1903 | 0.3028 | 0.1747 | 4.944 |
| `A4_B2_GF_Gated` | 0.6295 | 0.4690 | 0.6562 | 0.5693 | 0.2032 | 0.3185 | 0.1802 | 4.861 |
| `A5_B2_GF_Ridge` | 0.6305 | 0.4731 | 0.6564 | 0.5694 | 0.2045 | 0.3200 | 0.1804 | 4.855 |

**Asymmetric Noise (`10%/2%` & `2%/10%`, Clean Ref):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `A0_Patel` | 0.2277 | 0.1905 | 0.1530 | 0.4863 | 0.0922 | 0.1037 | 0.1648 | 6.134 |
| `A1_LV_Raw` | 0.4610 | 0.1749 | 0.1331 | 0.4538 | 0.0950 | 0.1045 | 0.2284 | 7.276 |
| `A2_B2_Raw` | 0.4623 | 0.1976 | 0.1427 | 0.4866 | 0.1074 | 0.1144 | 0.2239 | 7.065 |
| `A3_B2_GF_Ungated` | 0.5385 | 0.3029 | 0.2249 | 0.5453 | 0.1362 | 0.1842 | 0.1557 | 6.449 |
| `A4_B2_GF_Gated` | 0.5450 | 0.3021 | 0.2244 | 0.5449 | 0.1382 | 0.1904 | 0.1627 | 6.497 |
| `A5_B2_GF_Ridge` | 0.5441 | 0.3123 | 0.2296 | 0.5466 | 0.1399 | 0.1969 | 0.1611 | 6.430 |

**Overall Evaluated vs. NOISY Inputs `(an, bn)`:**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `A0_Patel` | 0.3359 | 0.3063 | 0.5801 | 0.5229 | 0.1557 | 0.1532 | 0.1449 | 5.988 |
| `A1_LV_Raw` | 0.5392 | 0.3707 | 0.5697 | 0.5410 | 0.1911 | 0.2021 | 0.2119 | 6.673 |
| `A2_B2_Raw` | 0.5178 | 0.3327 | 0.5669 | 0.5455 | 0.1745 | 0.1845 | 0.2094 | 6.587 |
| `A3_B2_GF_Ungated` | 0.4080 | 0.2744 | 0.4728 | 0.5391 | 0.1243 | 0.1761 | 0.1577 | 5.990 |
| `A4_B2_GF_Gated` | 0.4227 | 0.2936 | 0.4942 | 0.5421 | 0.1362 | 0.1885 | 0.1646 | 6.019 |
| `A5_B2_GF_Ridge` | 0.4159 | 0.2908 | 0.4799 | 0.5397 | 0.1315 | 0.1868 | 0.1629 | 5.981 |

**HARVARD — Asymmetric Noise-Source Selection Bias:**

| Method | Condition | Mean Noisy Weight | Frac Weight > 0.5 | NMI(Clean Src, F) | NMI(Noisy Src, F) |
|---|---|---|---|---|---|
| `A0_Patel` | CT_high | 0.237 | 0.237 | 0.1940 | 0.1823 |
| `A0_Patel` | MRI_high | 0.279 | 0.279 | 0.2119 | 0.1738 |
| `A1_LV_Raw` | CT_high | 0.780 | 0.780 | 0.1615 | 0.1937 |
| `A1_LV_Raw` | MRI_high | 0.818 | 0.818 | 0.1877 | 0.1567 |
| `A2_B2_Raw` | CT_high | 0.398 | 0.165 | 0.1917 | 0.1970 |
| `A2_B2_Raw` | MRI_high | 0.432 | 0.186 | 0.2316 | 0.1702 |
| `A3_B2_GF_Ungated` | CT_high | 0.398 | 0.165 | 0.3278 | 0.2705 |
| `A3_B2_GF_Ungated` | MRI_high | 0.432 | 0.186 | 0.3578 | 0.2556 |
| `A4_B2_GF_Gated` | CT_high | 0.398 | 0.165 | 0.3304 | 0.2651 |
| `A4_B2_GF_Gated` | MRI_high | 0.432 | 0.186 | 0.3591 | 0.2538 |
| `A5_B2_GF_Ridge` | CT_high | 0.398 | 0.165 | 0.3421 | 0.2666 |
| `A5_B2_GF_Ridge` | MRI_high | 0.432 | 0.186 | 0.3798 | 0.2605 |

**HARVARD — Isolated Component Contributions (`Q_AB/F`, `NMI`, `SSIM`, `VIF`, Full-Family Holm p):**

| Mechanism Isolated | Comparison | Metric | Mean Diff | 95% Boot CI | Raw p | Holm p | W/L/T |
|---|---|---|---|---|---|---|---|
| Base_Choice_LV_vs_IFS | `A1_LV_Raw` vs `A0_Patel` | qabf | +0.24548 | [+0.20987, +0.29033] | 6.104e-05 | 0.004395 | 15/0/0 |
| Base_Choice_LV_vs_IFS | `A1_LV_Raw` vs `A0_Patel` | nmi | +0.02111 | [+0.01223, +0.03138] | 0.0001831 | 0.004944 | 14/1/0 |
| Base_Choice_LV_vs_IFS | `A1_LV_Raw` vs `A0_Patel` | ssim | -0.02289 | [-0.03255, -0.01371] | 0.0008545 | 0.01538 | 3/12/0 |
| Base_Choice_LV_vs_IFS | `A1_LV_Raw` vs `A0_Patel` | vif | +0.01727 | [-0.00129, +0.03890] | 0.1354 | 0.9476 | 9/6/0 |
| Noise_Correction_Base | `A2_B2_Raw` vs `A1_LV_Raw` | qabf | +0.00033 | [+0.00008, +0.00055] | 0.02557 | 0.2046 | 12/3/0 |
| Noise_Correction_Base | `A2_B2_Raw` vs `A1_LV_Raw` | nmi | +0.00760 | [+0.00624, +0.00873] | 6.104e-05 | 0.004395 | 15/0/0 |
| Noise_Correction_Base | `A2_B2_Raw` vs `A1_LV_Raw` | ssim | +0.00362 | [+0.00279, +0.00462] | 6.104e-05 | 0.004395 | 15/0/0 |
| Noise_Correction_Base | `A2_B2_Raw` vs `A1_LV_Raw` | vif | +0.00428 | [+0.00360, +0.00510] | 6.104e-05 | 0.004395 | 15/0/0 |
| Guided_Detail_Ungated | `A3_B2_GF_Ungated` vs `A2_B2_Raw` | qabf | +0.04447 | [+0.03580, +0.05394] | 6.104e-05 | 0.004395 | 15/0/0 |
| Guided_Detail_Ungated | `A3_B2_GF_Ungated` vs `A2_B2_Raw` | nmi | +0.07270 | [+0.06730, +0.07866] | 6.104e-05 | 0.004395 | 15/0/0 |
| Guided_Detail_Ungated | `A3_B2_GF_Ungated` vs `A2_B2_Raw` | ssim | +0.05133 | [+0.03522, +0.06916] | 6.104e-05 | 0.004395 | 15/0/0 |
| Guided_Detail_Ungated | `A3_B2_GF_Ungated` vs `A2_B2_Raw` | vif | +0.01747 | [+0.01419, +0.02097] | 6.104e-05 | 0.004395 | 15/0/0 |
| Guided_Detail_Gated | `A4_B2_GF_Gated` vs `A2_B2_Raw` | qabf | +0.05043 | [+0.04357, +0.05834] | 6.104e-05 | 0.004395 | 15/0/0 |
| Guided_Detail_Gated | `A4_B2_GF_Gated` vs `A2_B2_Raw` | nmi | +0.07723 | [+0.07303, +0.08177] | 6.104e-05 | 0.004395 | 15/0/0 |
| Guided_Detail_Gated | `A4_B2_GF_Gated` vs `A2_B2_Raw` | ssim | +0.05232 | [+0.03766, +0.06845] | 6.104e-05 | 0.004395 | 15/0/0 |
| Guided_Detail_Gated | `A4_B2_GF_Gated` vs `A2_B2_Raw` | vif | +0.02143 | [+0.01793, +0.02535] | 6.104e-05 | 0.004395 | 15/0/0 |
| Excess_Noise_Gate | `A4_B2_GF_Gated` vs `A3_B2_GF_Ungated` | qabf | +0.00597 | [+0.00362, +0.00838] | 0.0006104 | 0.0116 | 14/1/0 |
| Excess_Noise_Gate | `A4_B2_GF_Gated` vs `A3_B2_GF_Ungated` | nmi | +0.00453 | [+0.00218, +0.00640] | 0.005371 | 0.06982 | 13/2/0 |
| Excess_Noise_Gate | `A4_B2_GF_Gated` vs `A3_B2_GF_Ungated` | ssim | +0.00099 | [-0.00092, +0.00276] | 0.3591 | 1 | 9/6/0 |
| Excess_Noise_Gate | `A4_B2_GF_Gated` vs `A3_B2_GF_Ungated` | vif | +0.00396 | [+0.00274, +0.00526] | 0.0001221 | 0.004395 | 14/1/0 |
| Adaptive_Ridge_vs_FixedK | `A5_B2_GF_Ridge` vs `A4_B2_GF_Gated` | qabf | -0.00152 | [-0.00649, +0.00154] | 0.3591 | 1 | 10/5/0 |
| Adaptive_Ridge_vs_FixedK | `A5_B2_GF_Ridge` vs `A4_B2_GF_Gated` | nmi | +0.00530 | [+0.00367, +0.00689] | 0.0001831 | 0.004944 | 14/1/0 |
| Adaptive_Ridge_vs_FixedK | `A5_B2_GF_Ridge` vs `A4_B2_GF_Gated` | ssim | +0.00290 | [+0.00144, +0.00453] | 0.001526 | 0.02441 | 12/3/0 |
| Adaptive_Ridge_vs_FixedK | `A5_B2_GF_Ridge` vs `A4_B2_GF_Gated` | vif | +0.00076 | [-0.00014, +0.00148] | 0.008362 | 0.09198 | 14/1/0 |
| Full_FixedK_vs_Patel | `A4_B2_GF_Gated` vs `A0_Patel` | qabf | +0.29624 | [+0.26316, +0.33701] | 6.104e-05 | 0.004395 | 15/0/0 |
| Full_FixedK_vs_Patel | `A4_B2_GF_Gated` vs `A0_Patel` | nmi | +0.10594 | [+0.09488, +0.11868] | 6.104e-05 | 0.004395 | 15/0/0 |
| Full_FixedK_vs_Patel | `A4_B2_GF_Gated` vs `A0_Patel` | ssim | +0.03305 | [+0.01283, +0.05315] | 0.01025 | 0.09229 | 12/3/0 |
| Full_FixedK_vs_Patel | `A4_B2_GF_Gated` vs `A0_Patel` | vif | +0.04298 | [+0.02160, +0.06820] | 0.002014 | 0.03021 | 13/2/0 |
| Full_FixedK_vs_RawLV | `A4_B2_GF_Gated` vs `A1_LV_Raw` | qabf | +0.05076 | [+0.04371, +0.05880] | 6.104e-05 | 0.004395 | 15/0/0 |
| Full_FixedK_vs_RawLV | `A4_B2_GF_Gated` vs `A1_LV_Raw` | nmi | +0.08483 | [+0.08041, +0.08948] | 6.104e-05 | 0.004395 | 15/0/0 |
| Full_FixedK_vs_RawLV | `A4_B2_GF_Gated` vs `A1_LV_Raw` | ssim | +0.05594 | [+0.04047, +0.07295] | 6.104e-05 | 0.004395 | 15/0/0 |
| Full_FixedK_vs_RawLV | `A4_B2_GF_Gated` vs `A1_LV_Raw` | vif | +0.02571 | [+0.02165, +0.03038] | 6.104e-05 | 0.004395 | 15/0/0 |
| Full_Ridge_vs_Patel | `A5_B2_GF_Ridge` vs `A0_Patel` | qabf | +0.29472 | [+0.26441, +0.33130] | 6.104e-05 | 0.004395 | 15/0/0 |
| Full_Ridge_vs_Patel | `A5_B2_GF_Ridge` vs `A0_Patel` | nmi | +0.11124 | [+0.09987, +0.12380] | 6.104e-05 | 0.004395 | 15/0/0 |
| Full_Ridge_vs_Patel | `A5_B2_GF_Ridge` vs `A0_Patel` | ssim | +0.03595 | [+0.01463, +0.05753] | 0.008362 | 0.09198 | 12/3/0 |
| Full_Ridge_vs_Patel | `A5_B2_GF_Ridge` vs `A0_Patel` | vif | +0.04374 | [+0.02265, +0.06852] | 0.00116 | 0.01971 | 13/2/0 |

---

## 3. BraTS T1w/T2w (Exploratory Test Split) (`N=12`)

**Overall (All 6 Conditions Equally Weighted, Clean Ref):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `A0_Patel` | 0.3824 | 0.3269 | 0.2423 | 0.6632 | 0.2060 | 0.2071 | 0.1212 | 5.513 |
| `A1_LV_Raw` | 0.4568 | 0.3112 | 0.2058 | 0.6157 | 0.1748 | 0.2079 | 0.1680 | 6.146 |
| `A2_B2_Raw` | 0.4576 | 0.3218 | 0.2093 | 0.6413 | 0.1841 | 0.2104 | 0.1583 | 6.017 |
| `A3_B2_GF_Ungated` | 0.5274 | 0.4154 | 0.2328 | 0.7108 | 0.2045 | 0.2891 | 0.0928 | 4.930 |
| `A4_B2_GF_Gated` | 0.5375 | 0.4241 | 0.2354 | 0.7107 | 0.2166 | 0.3020 | 0.0984 | 4.934 |
| `A5_B2_GF_Ridge` | 0.5428 | 0.4257 | 0.2353 | 0.7108 | 0.2192 | 0.3112 | 0.1006 | 4.945 |

**Clean Preservation (`sigma=0`):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `A0_Patel` | 0.5158 | 0.5689 | 0.8422 | 0.7552 | 0.3281 | 0.4552 | 0.0625 | 2.693 |
| `A1_LV_Raw` | 0.5922 | 0.5742 | 0.7771 | 0.7262 | 0.2627 | 0.4229 | 0.1222 | 2.903 |
| `A2_B2_Raw` | 0.5920 | 0.5740 | 0.7769 | 0.7261 | 0.2624 | 0.4226 | 0.1224 | 2.903 |
| `A3_B2_GF_Ungated` | 0.6049 | 0.5294 | 0.7700 | 0.7251 | 0.2492 | 0.4028 | 0.1131 | 3.063 |
| `A4_B2_GF_Gated` | 0.5940 | 0.5688 | 0.7763 | 0.7260 | 0.2622 | 0.4224 | 0.1215 | 2.923 |
| `A5_B2_GF_Ridge` | 0.5937 | 0.5698 | 0.7764 | 0.7260 | 0.2623 | 0.4226 | 0.1217 | 2.918 |

**Asymmetric Noise (`10%/2%` & `2%/10%`, Clean Ref):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `A0_Patel` | 0.3331 | 0.2746 | 0.0998 | 0.6545 | 0.1692 | 0.1452 | 0.1424 | 5.753 |
| `A1_LV_Raw` | 0.4003 | 0.2182 | 0.0716 | 0.5465 | 0.1360 | 0.1228 | 0.1870 | 7.161 |
| `A2_B2_Raw` | 0.4027 | 0.2455 | 0.0791 | 0.5959 | 0.1599 | 0.1241 | 0.1736 | 6.851 |
| `A3_B2_GF_Ungated` | 0.5240 | 0.3853 | 0.1169 | 0.6948 | 0.2018 | 0.2363 | 0.0841 | 5.599 |
| `A4_B2_GF_Gated` | 0.5453 | 0.3896 | 0.1194 | 0.6946 | 0.2150 | 0.2521 | 0.0902 | 5.623 |
| `A5_B2_GF_Ridge` | 0.5593 | 0.3962 | 0.1202 | 0.6958 | 0.2220 | 0.2780 | 0.0947 | 5.630 |

**Overall Evaluated vs. NOISY Inputs `(an, bn)`:**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `A0_Patel` | 0.4101 | 0.3874 | 0.6271 | 0.7068 | 0.2273 | 0.2042 | 0.1212 | 5.513 |
| `A1_LV_Raw` | 0.5053 | 0.4282 | 0.6085 | 0.6707 | 0.2381 | 0.2348 | 0.1680 | 6.146 |
| `A2_B2_Raw` | 0.4750 | 0.3827 | 0.6132 | 0.6812 | 0.2225 | 0.2112 | 0.1583 | 6.017 |
| `A3_B2_GF_Ungated` | 0.3087 | 0.3220 | 0.4963 | 0.6759 | 0.1421 | 0.1979 | 0.0928 | 4.930 |
| `A4_B2_GF_Gated` | 0.3173 | 0.3382 | 0.5094 | 0.6778 | 0.1545 | 0.2111 | 0.0984 | 4.934 |
| `A5_B2_GF_Ridge` | 0.3250 | 0.3479 | 0.5144 | 0.6785 | 0.1595 | 0.2204 | 0.1006 | 4.945 |

**BRATS — Asymmetric Noise-Source Selection Bias:**

| Method | Condition | Mean Noisy Weight | Frac Weight > 0.5 | NMI(Clean Src, F) | NMI(Noisy Src, F) |
|---|---|---|---|---|---|
| `A0_Patel` | T1_high | 0.046 | 0.046 | 0.2921 | 0.2592 |
| `A0_Patel` | T2_high | 0.249 | 0.249 | 0.2598 | 0.2873 |
| `A1_LV_Raw` | T1_high | 0.900 | 0.900 | 0.2276 | 0.2302 |
| `A1_LV_Raw` | T2_high | 0.878 | 0.878 | 0.2037 | 0.2112 |
| `A2_B2_Raw` | T1_high | 0.418 | 0.062 | 0.2434 | 0.2210 |
| `A2_B2_Raw` | T2_high | 0.397 | 0.045 | 0.2681 | 0.2494 |
| `A3_B2_GF_Ungated` | T1_high | 0.418 | 0.062 | 0.4270 | 0.3309 |
| `A3_B2_GF_Ungated` | T2_high | 0.397 | 0.045 | 0.4404 | 0.3428 |
| `A4_B2_GF_Gated` | T1_high | 0.418 | 0.062 | 0.4369 | 0.3296 |
| `A4_B2_GF_Gated` | T2_high | 0.397 | 0.045 | 0.4512 | 0.3409 |
| `A5_B2_GF_Ridge` | T1_high | 0.418 | 0.062 | 0.4518 | 0.3278 |
| `A5_B2_GF_Ridge` | T2_high | 0.397 | 0.045 | 0.4664 | 0.3389 |

**BRATS — Isolated Component Contributions (`Q_AB/F`, `NMI`, `SSIM`, `VIF`, Full-Family Holm p):**

| Mechanism Isolated | Comparison | Metric | Mean Diff | 95% Boot CI | Raw p | Holm p | W/L/T |
|---|---|---|---|---|---|---|---|
| Base_Choice_LV_vs_IFS | `A1_LV_Raw` vs `A0_Patel` | qabf | +0.07435 | [+0.05403, +0.09650] | 0.0004883 | 0.03516 | 12/0/0 |
| Base_Choice_LV_vs_IFS | `A1_LV_Raw` vs `A0_Patel` | nmi | -0.01565 | [-0.02340, -0.00683] | 0.006836 | 0.08887 | 2/10/0 |
| Base_Choice_LV_vs_IFS | `A1_LV_Raw` vs `A0_Patel` | ssim | -0.03650 | [-0.04197, -0.03118] | 0.0004883 | 0.03516 | 0/12/0 |
| Base_Choice_LV_vs_IFS | `A1_LV_Raw` vs `A0_Patel` | vif | -0.03117 | [-0.04501, -0.01514] | 0.006836 | 0.08887 | 2/10/0 |
| Noise_Correction_Base | `A2_B2_Raw` vs `A1_LV_Raw` | qabf | +0.00081 | [-0.00025, +0.00185] | 0.1514 | 1 | 9/3/0 |
| Noise_Correction_Base | `A2_B2_Raw` vs `A1_LV_Raw` | nmi | +0.01055 | [+0.00871, +0.01233] | 0.0004883 | 0.03516 | 12/0/0 |
| Noise_Correction_Base | `A2_B2_Raw` vs `A1_LV_Raw` | ssim | +0.00348 | [+0.00247, +0.00443] | 0.0004883 | 0.03516 | 12/0/0 |
| Noise_Correction_Base | `A2_B2_Raw` vs `A1_LV_Raw` | vif | +0.00924 | [+0.00702, +0.01131] | 0.0004883 | 0.03516 | 12/0/0 |
| Guided_Detail_Ungated | `A3_B2_GF_Ungated` vs `A2_B2_Raw` | qabf | +0.06976 | [+0.06487, +0.07494] | 0.0004883 | 0.03516 | 12/0/0 |
| Guided_Detail_Ungated | `A3_B2_GF_Ungated` vs `A2_B2_Raw` | nmi | +0.09363 | [+0.08956, +0.09776] | 0.0004883 | 0.03516 | 12/0/0 |
| Guided_Detail_Ungated | `A3_B2_GF_Ungated` vs `A2_B2_Raw` | ssim | +0.02342 | [+0.01794, +0.02945] | 0.0004883 | 0.03516 | 12/0/0 |
| Guided_Detail_Ungated | `A3_B2_GF_Ungated` vs `A2_B2_Raw` | vif | +0.02039 | [+0.01632, +0.02601] | 0.0004883 | 0.03516 | 12/0/0 |
| Guided_Detail_Gated | `A4_B2_GF_Gated` vs `A2_B2_Raw` | qabf | +0.07995 | [+0.07610, +0.08449] | 0.0004883 | 0.03516 | 12/0/0 |
| Guided_Detail_Gated | `A4_B2_GF_Gated` vs `A2_B2_Raw` | nmi | +0.10232 | [+0.09881, +0.10544] | 0.0004883 | 0.03516 | 12/0/0 |
| Guided_Detail_Gated | `A4_B2_GF_Gated` vs `A2_B2_Raw` | ssim | +0.02607 | [+0.02106, +0.03155] | 0.0004883 | 0.03516 | 12/0/0 |
| Guided_Detail_Gated | `A4_B2_GF_Gated` vs `A2_B2_Raw` | vif | +0.03250 | [+0.02831, +0.03779] | 0.0004883 | 0.03516 | 12/0/0 |
| Excess_Noise_Gate | `A4_B2_GF_Gated` vs `A3_B2_GF_Ungated` | qabf | +0.01019 | [+0.00841, +0.01203] | 0.0004883 | 0.03516 | 12/0/0 |
| Excess_Noise_Gate | `A4_B2_GF_Gated` vs `A3_B2_GF_Ungated` | nmi | +0.00869 | [+0.00711, +0.01020] | 0.0004883 | 0.03516 | 12/0/0 |
| Excess_Noise_Gate | `A4_B2_GF_Gated` vs `A3_B2_GF_Ungated` | ssim | +0.00265 | [+0.00196, +0.00330] | 0.0004883 | 0.03516 | 12/0/0 |
| Excess_Noise_Gate | `A4_B2_GF_Gated` vs `A3_B2_GF_Ungated` | vif | +0.01211 | [+0.01058, +0.01396] | 0.0004883 | 0.03516 | 12/0/0 |
| Adaptive_Ridge_vs_FixedK | `A5_B2_GF_Ridge` vs `A4_B2_GF_Gated` | qabf | +0.00528 | [+0.00403, +0.00657] | 0.0004883 | 0.03516 | 12/0/0 |
| Adaptive_Ridge_vs_FixedK | `A5_B2_GF_Ridge` vs `A4_B2_GF_Gated` | nmi | +0.00156 | [+0.00050, +0.00260] | 0.021 | 0.231 | 9/3/0 |
| Adaptive_Ridge_vs_FixedK | `A5_B2_GF_Ridge` vs `A4_B2_GF_Gated` | ssim | -0.00008 | [-0.00060, +0.00040] | 1 | 1 | 6/6/0 |
| Adaptive_Ridge_vs_FixedK | `A5_B2_GF_Ridge` vs `A4_B2_GF_Gated` | vif | +0.00266 | [+0.00212, +0.00313] | 0.0004883 | 0.03516 | 12/0/0 |
| Full_FixedK_vs_Patel | `A4_B2_GF_Gated` vs `A0_Patel` | qabf | +0.15511 | [+0.13348, +0.17869] | 0.0004883 | 0.03516 | 12/0/0 |
| Full_FixedK_vs_Patel | `A4_B2_GF_Gated` vs `A0_Patel` | nmi | +0.09722 | [+0.09123, +0.10400] | 0.0004883 | 0.03516 | 12/0/0 |
| Full_FixedK_vs_Patel | `A4_B2_GF_Gated` vs `A0_Patel` | ssim | -0.00695 | [-0.01214, -0.00090] | 0.04248 | 0.4248 | 2/10/0 |
| Full_FixedK_vs_Patel | `A4_B2_GF_Gated` vs `A0_Patel` | vif | +0.01058 | [-0.00335, +0.02586] | 0.6772 | 1 | 5/7/0 |
| Full_FixedK_vs_RawLV | `A4_B2_GF_Gated` vs `A1_LV_Raw` | qabf | +0.08076 | [+0.07727, +0.08541] | 0.0004883 | 0.03516 | 12/0/0 |
| Full_FixedK_vs_RawLV | `A4_B2_GF_Gated` vs `A1_LV_Raw` | nmi | +0.11287 | [+0.10807, +0.11716] | 0.0004883 | 0.03516 | 12/0/0 |
| Full_FixedK_vs_RawLV | `A4_B2_GF_Gated` vs `A1_LV_Raw` | ssim | +0.02955 | [+0.02385, +0.03569] | 0.0004883 | 0.03516 | 12/0/0 |
| Full_FixedK_vs_RawLV | `A4_B2_GF_Gated` vs `A1_LV_Raw` | vif | +0.04175 | [+0.03605, +0.04853] | 0.0004883 | 0.03516 | 12/0/0 |
| Full_Ridge_vs_Patel | `A5_B2_GF_Ridge` vs `A0_Patel` | qabf | +0.16040 | [+0.13888, +0.18395] | 0.0004883 | 0.03516 | 12/0/0 |
| Full_Ridge_vs_Patel | `A5_B2_GF_Ridge` vs `A0_Patel` | nmi | +0.09878 | [+0.09271, +0.10567] | 0.0004883 | 0.03516 | 12/0/0 |
| Full_Ridge_vs_Patel | `A5_B2_GF_Ridge` vs `A0_Patel` | ssim | -0.00703 | [-0.01203, -0.00128] | 0.05225 | 0.4702 | 2/10/0 |
| Full_Ridge_vs_Patel | `A5_B2_GF_Ridge` vs `A0_Patel` | vif | +0.01324 | [-0.00073, +0.02861] | 0.3394 | 1 | 7/5/0 |

---

## 4. Independent Confirmatory Evaluation (`data_brats_confirmatory/`)

- **Cohort:** `N=16` unseen disjoint MSD `Task01_BrainTumour` subjects (zero overlap with `data_brats/` dev/test).

**Overall Confirmatory Metrics (All 6 Conditions Equally Weighted, Clean Ref):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `A0_Patel` | 0.3793 | 0.3213 | 0.2383 | 0.6656 | 0.2019 | 0.2070 | 0.1211 | 5.438 |
| `A1_LV_Raw` | 0.4486 | 0.3146 | 0.2066 | 0.6244 | 0.1719 | 0.2096 | 0.1652 | 6.095 |
| `A5_B2_GF_Ridge` | 0.5348 | 0.4293 | 0.2322 | 0.7199 | 0.2135 | 0.3162 | 0.0988 | 4.869 |
| `A4_B2_GF_Gated` | 0.5275 | 0.4272 | 0.2321 | 0.7199 | 0.2107 | 0.3072 | 0.0968 | 4.860 |

**Confirmatory Asymmetric Noise-Bias Diagnostic:**

| Method | Condition | Mean Noisy Weight | Frac Weight > 0.5 | NMI(Clean Src, F) | NMI(Noisy Src, F) |
|---|---|---|---|---|---|
| `A0_Patel` | T1_high | 0.040 | 0.040 | 0.2837 | 0.2568 |
| `A0_Patel` | T2_high | 0.242 | 0.242 | 0.2585 | 0.2805 |
| `A1_LV_Raw` | T1_high | 0.921 | 0.921 | 0.2278 | 0.2351 |
| `A1_LV_Raw` | T2_high | 0.853 | 0.853 | 0.2087 | 0.2066 |
| `A5_B2_GF_Ridge` | T1_high | 0.429 | 0.068 | 0.4334 | 0.3344 |
| `A5_B2_GF_Ridge` | T2_high | 0.390 | 0.032 | 0.4799 | 0.3429 |
| `A4_B2_GF_Gated` | T1_high | 0.429 | 0.068 | 0.4204 | 0.3359 |
| `A4_B2_GF_Gated` | T2_high | 0.390 | 0.032 | 0.4581 | 0.3446 |

**Confirmatory Paired Statistical Tests (`Q_AB/F`, `NMI`, `SSIM`, `VIF`, Full-Family Holm p):**

| Contrast | Comparison | Metric | Mean Diff | 95% Boot CI | Raw p | Holm p | W/L/T |
|---|---|---|---|---|---|---|---|
| Confirmatory_FixedK_vs_Patel | `A4_B2_GF_Gated` vs `A0_Patel` | qabf | +0.14819 | [+0.12928, +0.16770] | 3.052e-05 | 0.001221 | 16/0/0 |
| Confirmatory_FixedK_vs_Patel | `A4_B2_GF_Gated` vs `A0_Patel` | nmi | +0.10591 | [+0.09747, +0.11467] | 3.052e-05 | 0.001221 | 16/0/0 |
| Confirmatory_FixedK_vs_Patel | `A4_B2_GF_Gated` vs `A0_Patel` | ssim | -0.00620 | [-0.01082, -0.00111] | 0.05066 | 0.2659 | 4/12/0 |
| Confirmatory_FixedK_vs_Patel | `A4_B2_GF_Gated` vs `A0_Patel` | vif | +0.00878 | [-0.00158, +0.01996] | 0.2312 | 0.6936 | 8/8/0 |
| Confirmatory_FixedK_vs_RawLV | `A4_B2_GF_Gated` vs `A1_LV_Raw` | qabf | +0.07891 | [+0.07414, +0.08401] | 3.052e-05 | 0.001221 | 16/0/0 |
| Confirmatory_FixedK_vs_RawLV | `A4_B2_GF_Gated` vs `A1_LV_Raw` | nmi | +0.11263 | [+0.10812, +0.11679] | 3.052e-05 | 0.001221 | 16/0/0 |
| Confirmatory_FixedK_vs_RawLV | `A4_B2_GF_Gated` vs `A1_LV_Raw` | ssim | +0.02554 | [+0.02147, +0.02968] | 3.052e-05 | 0.001221 | 16/0/0 |
| Confirmatory_FixedK_vs_RawLV | `A4_B2_GF_Gated` vs `A1_LV_Raw` | vif | +0.03879 | [+0.03390, +0.04333] | 3.052e-05 | 0.001221 | 16/0/0 |
| Confirmatory_Ridge_vs_FixedK | `A5_B2_GF_Ridge` vs `A4_B2_GF_Gated` | qabf | +0.00732 | [+0.00592, +0.00867] | 3.052e-05 | 0.001221 | 16/0/0 |
| Confirmatory_Ridge_vs_FixedK | `A5_B2_GF_Ridge` vs `A4_B2_GF_Gated` | nmi | +0.00207 | [+0.00118, +0.00290] | 0.001312 | 0.009186 | 14/2/0 |
| Confirmatory_Ridge_vs_FixedK | `A5_B2_GF_Ridge` vs `A4_B2_GF_Gated` | ssim | +0.00007 | [-0.00027, +0.00039] | 0.4332 | 0.8075 | 8/8/0 |
| Confirmatory_Ridge_vs_FixedK | `A5_B2_GF_Ridge` vs `A4_B2_GF_Gated` | vif | +0.00281 | [+0.00245, +0.00321] | 3.052e-05 | 0.001221 | 16/0/0 |
| Confirmatory_Ridge_vs_Patel | `A5_B2_GF_Ridge` vs `A0_Patel` | qabf | +0.15551 | [+0.13675, +0.17529] | 3.052e-05 | 0.001221 | 16/0/0 |
| Confirmatory_Ridge_vs_Patel | `A5_B2_GF_Ridge` vs `A0_Patel` | nmi | +0.10798 | [+0.09936, +0.11704] | 3.052e-05 | 0.001221 | 16/0/0 |
| Confirmatory_Ridge_vs_Patel | `A5_B2_GF_Ridge` vs `A0_Patel` | ssim | -0.00613 | [-0.01069, -0.00111] | 0.04431 | 0.2659 | 4/12/0 |
| Confirmatory_Ridge_vs_Patel | `A5_B2_GF_Ridge` vs `A0_Patel` | vif | +0.01159 | [+0.00102, +0.02303] | 0.1591 | 0.6362 | 9/7/0 |
| Confirmatory_Ridge_vs_RawLV | `A5_B2_GF_Ridge` vs `A1_LV_Raw` | qabf | +0.08622 | [+0.08172, +0.09108] | 3.052e-05 | 0.001221 | 16/0/0 |
| Confirmatory_Ridge_vs_RawLV | `A5_B2_GF_Ridge` vs `A1_LV_Raw` | nmi | +0.11469 | [+0.11071, +0.11825] | 3.052e-05 | 0.001221 | 16/0/0 |
| Confirmatory_Ridge_vs_RawLV | `A5_B2_GF_Ridge` vs `A1_LV_Raw` | ssim | +0.02561 | [+0.02183, +0.02943] | 3.052e-05 | 0.001221 | 16/0/0 |
| Confirmatory_Ridge_vs_RawLV | `A5_B2_GF_Ridge` vs `A1_LV_Raw` | vif | +0.04160 | [+0.03691, +0.04596] | 3.052e-05 | 0.001221 | 16/0/0 |

---

## 5. Single-Process, Single-Thread CPU Timing (`warmups=20`, `repeats=120`)

| Dataset (Shape) | Method | Mean +- Std (ms) | Median (ms) | p10-p90 (ms) |
|---|---|---|---|---|
| Harvard (256x256) | `A0_Patel` | 14.18 +- 1.37 | 14.35 | 12.19-15.68 |
| Harvard (256x256) | `A1_LV_Raw` | 9.82 +- 1.18 | 9.88 | 8.29-11.26 |
| Harvard (256x256) | `A2_B2_Raw` | 11.36 +- 0.84 | 11.51 | 10.16-12.25 |
| Harvard (256x256) | `A3_B2_GF_Ungated` | 20.55 +- 1.08 | 20.36 | 19.27-21.74 |
| Harvard (256x256) | `A4_B2_GF_Gated` | 20.28 +- 1.10 | 20.04 | 19.09-21.81 |
| Harvard (256x256) | `A5_B2_GF_Ridge` | 19.82 +- 1.10 | 19.55 | 18.81-21.15 |
| Brats (240x240) | `A0_Patel` | 8.25 +- 1.28 | 8.21 | 6.85-9.65 |
| Brats (240x240) | `A1_LV_Raw` | 5.87 +- 1.11 | 5.65 | 4.38-7.32 |
| Brats (240x240) | `A2_B2_Raw` | 9.65 +- 5.55 | 8.49 | 6.22-11.55 |
| Brats (240x240) | `A3_B2_GF_Ungated` | 14.78 +- 3.08 | 13.81 | 11.68-20.14 |
| Brats (240x240) | `A4_B2_GF_Gated` | 12.47 +- 1.18 | 12.13 | 11.19-14.13 |
| Brats (240x240) | `A5_B2_GF_Ridge` | 13.21 +- 2.89 | 11.92 | 11.07-18.10 |