# Clean-Gate Soft-Base GF-Ridge Report (`N2_q25_tau0.015` + `S2_r2_eps1e-3`)

- **Selected Clean Gate:** `N2_q25_tau0.015` (`estimator=N2`, `q=25.0%`, `tau=0.015`)
- **Fixed Soft Base:** `S2_r2_eps1e-3` (`r_b=2`, `eps_b=0.001`)
- **Symmetry Check:** `max |fuse(I1, I2) - fuse(I2, I1)| = 3.33e-16` (< `1e-6`)

## 1. Clean-Slice Gate Activation Rate (%) by Cohort & Source Modality

| Cohort | Source | Old Gate (`N0, tau=0.015`) | New Gate (`N2, q=25%, tau=0.015`) | Mean Old `n` | Mean New `n` |
|---|---|---:|---:|---:|---:|
| brats_confirmatory | T1 | 45.8% | 0.0% | 0.0143 | 0.0077 |
| brats_confirmatory | T2 | 10.4% | 2.1% | 0.0111 | 0.0055 |
| ixi | T1 | 94.3% | 4.8% | 0.0218 | 0.0101 |
| ixi | T2 | 5.7% | 0.0% | 0.0109 | 0.0030 |
| ct_mri | CT | 0.0% | 0.0% | 0.0063 | 0.0027 |
| ct_mri | MRI | 58.1% | 2.9% | 0.0165 | 0.0075 |

## 2. BraTS Dev 12-Fold LOSO CV vs Frozen Test Delta (`A5-Soft-NewGate` minus `A4-Soft-NewGate`)

| Split | QAB/F (A4) | QAB/F (A5) | Delta QAB/F | Delta SSIM | Delta MS-SSIM | Delta VIF | Delta NMI |
|---|---:|---:|---:|---:|---:|---:|---:|
| BraTS Dev LOSO CV (n=12) | 0.5140 | 0.5189 | +0.0049 | -0.0008 | -0.0001 | +0.0021 | +0.0011 |
| brats_confirmatory (overall test) | 0.5046 | 0.5102 | +0.0056 | -0.0006 | +0.0000 | +0.0023 | +0.0011 |
| ixi (overall test) | 0.5205 | 0.5131 | -0.0074 | -0.0102 | -0.0152 | -0.0078 | -0.0197 |
| ct_mri (overall test) | 0.5278 | 0.5267 | -0.0011 | +0.0099 | +0.0020 | +0.0045 | +0.0080 |

## 3. Master Frozen Test Comparison (`A5 (hard)` vs `A5-Soft (old gate)`, `A4-Soft-NewGate`, `A5-Soft-NewGate`, `GFF`, `SwinFusion-Med`)

| Dataset | Method | Clean Gate % | Clean QAB/F | Clean SSIM | Clean MS-SSIM | Clean VIF | Clean NMI | Overall QAB/F | Overall SSIM | Overall MS-SSIM | Overall VIF | Overall NMI | Switch Base Jump | Switch Fused Jump | Asym Noisy Wt | Runtime (256x256) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| brats_confirmatory | `A5_hard` | 28.1% | 0.5782 | 0.7858 | 0.7349 | 0.2575 | 0.5738 | 0.5348 | 0.2322 | 0.7199 | 0.2135 | 0.4293 | 0.3499 | 0.3577 | 0.4095 | 16.34 (CPU) |
| brats_confirmatory | `A5_Soft_oldGate` | 28.1% | 0.5450 | 0.8131 | 0.7476 | 0.2901 | 0.4817 | 0.5076 | 0.2587 | 0.7326 | 0.2492 | 0.3928 | 0.0412 | 0.0567 | 0.4092 | 27.55 (CPU) |
| brats_confirmatory | `A4_Soft_NewGate` | 1.0% | 0.5513 | 0.8148 | 0.7477 | 0.2936 | 0.4886 | 0.5046 | 0.2592 | 0.7272 | 0.2499 | 0.3920 | 0.0407 | 0.0581 | 0.4010 | 36.38 (CPU) |
| brats_confirmatory | `A5_Soft_NewGate` | 1.0% | 0.5513 | 0.8148 | 0.7477 | 0.2936 | 0.4886 | 0.5102 | 0.2586 | 0.7272 | 0.2521 | 0.3931 | 0.0407 | 0.0581 | 0.4010 | 35.06 (CPU) |
| brats_confirmatory | `GFF_original` | — | 0.6368 | 0.8379 | 0.7809 | 0.3907 | 0.5169 | 0.4513 | 0.2406 | 0.6770 | 0.2371 | 0.3187 | — | 0.0315 | — | 36.13 (CPU) |
| ixi | `A5_hard` | 50.0% | 0.6034 | 0.7714 | 0.7427 | 0.2463 | 0.5215 | 0.5241 | 0.2706 | 0.7277 | 0.2026 | 0.3747 | 0.2294 | 0.2430 | 0.3862 | 16.34 (CPU) |
| ixi | `A5_Soft_oldGate` | 50.0% | 0.6066 | 0.7969 | 0.7544 | 0.2773 | 0.4607 | 0.5179 | 0.2947 | 0.7384 | 0.2334 | 0.3646 | 0.0364 | 0.0645 | 0.3851 | 27.55 (CPU) |
| ixi | `A4_Soft_NewGate` | 2.4% | 0.6033 | 0.7993 | 0.7578 | 0.2820 | 0.4669 | 0.5205 | 0.2984 | 0.7365 | 0.2369 | 0.3687 | 0.0357 | 0.0694 | 0.3689 | 36.38 (CPU) |
| ixi | `A5_Soft_NewGate` | 2.4% | 0.6033 | 0.7993 | 0.7578 | 0.2821 | 0.4669 | 0.5131 | 0.2882 | 0.7213 | 0.2291 | 0.3490 | 0.0357 | 0.0694 | 0.3689 | 35.06 (CPU) |
| ixi | `GFF_original` | — | 0.6653 | 0.7961 | 0.7662 | 0.4267 | 0.5430 | 0.4596 | 0.2436 | 0.6810 | 0.2201 | 0.2893 | — | 0.0572 | — | 36.13 (CPU) |
| ixi | `SwinFusion_Med` | — | 0.6114 | 0.7897 | 0.7846 | 0.2972 | 0.4899 | 0.4744 | 0.3736 | 0.7054 | 0.2089 | 0.3183 | — | — | — | 879.21 (CUDA) |
| ct_mri | `A5_hard` | 29.0% | 0.6399 | 0.6283 | 0.6122 | 0.2120 | 0.5183 | 0.5627 | 0.3491 | 0.5896 | 0.1574 | 0.3765 | 0.3695 | 0.3714 | 0.3252 | 16.34 (CPU) |
| ct_mri | `A5_Soft_oldGate` | 29.0% | 0.6252 | 0.6742 | 0.6350 | 0.2532 | 0.4408 | 0.5242 | 0.3944 | 0.6124 | 0.1939 | 0.3539 | 0.0546 | 0.0734 | 0.3256 | 27.55 (CPU) |
| ct_mri | `A4_Soft_NewGate` | 1.4% | 0.6315 | 0.6687 | 0.6355 | 0.2626 | 0.4597 | 0.5278 | 0.3808 | 0.6107 | 0.1910 | 0.3435 | 0.0544 | 0.0740 | 0.2781 | 36.38 (CPU) |
| ct_mri | `A5_Soft_NewGate` | 1.4% | 0.6315 | 0.6687 | 0.6355 | 0.2626 | 0.4597 | 0.5267 | 0.3907 | 0.6127 | 0.1955 | 0.3516 | 0.0544 | 0.0740 | 0.2781 | 35.06 (CPU) |
| ct_mri | `GFF_original` | — | 0.5974 | 0.6874 | 0.6299 | 0.3395 | 0.4304 | 0.4185 | 0.2869 | 0.5567 | 0.1829 | 0.2827 | — | 0.0446 | — | 36.13 (CPU) |
| ct_mri | `SwinFusion_Med` | — | 0.6154 | 0.7061 | 0.6559 | 0.3069 | 0.4901 | 0.4862 | 0.4058 | 0.5980 | 0.2019 | 0.3415 | — | — | — | 879.21 (CUDA) |

## 4. Clean Subject-Level Win Rates vs GFF (`A4-Soft-NewGate` & `A5-Soft-NewGate` minus `GFF_original`)

| Dataset | Comparison | Metric | Mean Diff | 95% Boot CI | Wilcoxon p | Holm p | W/L/T |
|---|---|---|---:|---|---:|---:|---|
| brats_confirmatory | `A5_Soft_NewGate minus GFF_original` | qabf | -0.0856 | [-0.1040, -0.0653] | 3.052e-05 | 7.629e-04 | 0/16/0 |
| brats_confirmatory | `A5_Soft_NewGate minus GFF_original` | ssim | -0.0231 | [-0.0322, -0.0141] | 1.526e-04 | 2.594e-03 | 1/15/0 |
| brats_confirmatory | `A5_Soft_NewGate minus GFF_original` | ms_ssim | -0.0333 | [-0.0441, -0.0217] | 2.136e-04 | 3.204e-03 | 1/15/0 |
| brats_confirmatory | `A5_Soft_NewGate minus GFF_original` | vif | -0.0970 | [-0.1156, -0.0784] | 3.052e-05 | 7.629e-04 | 0/16/0 |
| brats_confirmatory | `A5_Soft_NewGate minus GFF_original` | nmi | -0.0283 | [-0.0410, -0.0154] | 1.312e-03 | 1.706e-02 | 3/13/0 |
| brats_confirmatory | `A4_Soft_NewGate minus GFF_original` | qabf | -0.0856 | [-0.1040, -0.0653] | 3.052e-05 | 7.629e-04 | 0/16/0 |
| brats_confirmatory | `A4_Soft_NewGate minus GFF_original` | ssim | -0.0231 | [-0.0322, -0.0141] | 1.526e-04 | 2.594e-03 | 1/15/0 |
| brats_confirmatory | `A4_Soft_NewGate minus GFF_original` | ms_ssim | -0.0333 | [-0.0441, -0.0217] | 2.136e-04 | 3.204e-03 | 1/15/0 |
| brats_confirmatory | `A4_Soft_NewGate minus GFF_original` | vif | -0.0970 | [-0.1156, -0.0784] | 3.052e-05 | 7.629e-04 | 0/16/0 |
| brats_confirmatory | `A4_Soft_NewGate minus GFF_original` | nmi | -0.0283 | [-0.0410, -0.0154] | 1.312e-03 | 1.706e-02 | 3/13/0 |
| ct_mri | `A5_Soft_NewGate minus GFF_original` | qabf | +0.0341 | [+0.0259, +0.0427] | 2.503e-09 | 3.754e-08 | 33/2/0 |
| ct_mri | `A5_Soft_NewGate minus GFF_original` | ssim | -0.0187 | [-0.0207, -0.0167] | 5.821e-11 | 1.455e-09 | 0/35/0 |
| ct_mri | `A5_Soft_NewGate minus GFF_original` | ms_ssim | +0.0056 | [-0.0021, +0.0145] | 5.876e-01 | 1.000e+00 | 18/17/0 |
| ct_mri | `A5_Soft_NewGate minus GFF_original` | vif | -0.0770 | [-0.0833, -0.0708] | 5.821e-11 | 1.455e-09 | 0/35/0 |
| ct_mri | `A5_Soft_NewGate minus GFF_original` | nmi | +0.0293 | [+0.0245, +0.0339] | 2.910e-10 | 4.948e-09 | 33/2/0 |
| ct_mri | `A4_Soft_NewGate minus GFF_original` | qabf | +0.0341 | [+0.0259, +0.0427] | 2.503e-09 | 3.754e-08 | 33/2/0 |
| ct_mri | `A4_Soft_NewGate minus GFF_original` | ssim | -0.0187 | [-0.0207, -0.0167] | 5.821e-11 | 1.455e-09 | 0/35/0 |
| ct_mri | `A4_Soft_NewGate minus GFF_original` | ms_ssim | +0.0056 | [-0.0021, +0.0145] | 5.876e-01 | 1.000e+00 | 18/17/0 |
| ct_mri | `A4_Soft_NewGate minus GFF_original` | vif | -0.0769 | [-0.0833, -0.0708] | 5.821e-11 | 1.455e-09 | 0/35/0 |
| ct_mri | `A4_Soft_NewGate minus GFF_original` | nmi | +0.0293 | [+0.0246, +0.0339] | 2.910e-10 | 4.948e-09 | 33/2/0 |
| ixi | `A5_Soft_NewGate minus GFF_original` | qabf | -0.0619 | [-0.0717, -0.0526] | 5.821e-11 | 1.455e-09 | 0/35/0 |
| ixi | `A5_Soft_NewGate minus GFF_original` | ssim | +0.0032 | [+0.0001, +0.0061] | 3.562e-02 | 2.849e-01 | 26/9/0 |
| ixi | `A5_Soft_NewGate minus GFF_original` | ms_ssim | -0.0084 | [-0.0124, -0.0036] | 2.298e-06 | 2.527e-05 | 3/32/0 |
| ixi | `A5_Soft_NewGate minus GFF_original` | vif | -0.1447 | [-0.1589, -0.1309] | 5.821e-11 | 1.455e-09 | 0/35/0 |
| ixi | `A5_Soft_NewGate minus GFF_original` | nmi | -0.0760 | [-0.0853, -0.0663] | 1.164e-10 | 1.979e-09 | 1/34/0 |
| ixi | `A4_Soft_NewGate minus GFF_original` | qabf | -0.0619 | [-0.0717, -0.0526] | 5.821e-11 | 1.455e-09 | 0/35/0 |
| ixi | `A4_Soft_NewGate minus GFF_original` | ssim | +0.0032 | [+0.0001, +0.0061] | 3.562e-02 | 2.849e-01 | 26/9/0 |
| ixi | `A4_Soft_NewGate minus GFF_original` | ms_ssim | -0.0084 | [-0.0124, -0.0036] | 2.298e-06 | 2.527e-05 | 3/32/0 |
| ixi | `A4_Soft_NewGate minus GFF_original` | vif | -0.1447 | [-0.1589, -0.1309] | 5.821e-11 | 1.455e-09 | 0/35/0 |
| ixi | `A4_Soft_NewGate minus GFF_original` | nmi | -0.0761 | [-0.0853, -0.0663] | 1.164e-10 | 1.979e-09 | 1/34/0 |