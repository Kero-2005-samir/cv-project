# Soft Base-Layer Experiment Report (`S2_r2_eps1e-3`)

- **Selected Soft Base Rule:** Option S2 (`r_b=2`, `eps_b=1e-3`), shared across domains, frozen strictly from Harvard dev (`n=50`) & BraTS dev (`n=12`).
- **Symmetry Check:** `max |fuse(I1, I2) - fuse(I2, I1)| <= 2.72e-15` across all 14 candidate rules and `4.44e-16` on the frozen winning config.
- **Archive Parity:** `A4_hard` & `A5_hard` match Phase 4A (`<1e-6`) and Phase 4B (`<1e-10`).

## Frozen Test Comparison (`A5 (hard)` vs `A5-Soft`, `GFF`, `SwinFusion-Med`)

| Dataset | Method | Overall QAB/F | Overall SSIM | Overall MS-SSIM | Overall VIF | Overall NMI | Clean QAB/F | Clean SSIM | Clean MS-SSIM | Clean VIF | Clean NMI | Switch Base Jump | Switch Fused Jump | Asym Noisy Weight | Runtime (256x256) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| brats_confirmatory | `A5_hard` | 0.5348 | 0.2322 | 0.7199 | 0.2135 | 0.4293 | 0.5782 | 0.7858 | 0.7349 | 0.2575 | 0.5738 | 0.3499 | 0.3577 | 0.4095 | 15.45 (CPU) |
| brats_confirmatory | `A5_Soft` | 0.5076 | 0.2587 | 0.7326 | 0.2492 | 0.3928 | 0.5450 | 0.8131 | 0.7476 | 0.2901 | 0.4817 | 0.0412 | 0.0567 | 0.4092 | 26.11 (CPU) |
| brats_confirmatory | `GFF_original` | 0.4513 | 0.2406 | 0.6770 | 0.2371 | 0.3187 | 0.6368 | 0.8379 | 0.7809 | 0.3907 | 0.5169 | — | 0.0315 | — | 35.66 (CPU) |
| ixi | `A5_hard` | 0.5241 | 0.2706 | 0.7277 | 0.2026 | 0.3747 | 0.6034 | 0.7714 | 0.7427 | 0.2463 | 0.5215 | 0.2294 | 0.2430 | 0.3862 | 15.45 (CPU) |
| ixi | `A5_Soft` | 0.5179 | 0.2947 | 0.7384 | 0.2334 | 0.3646 | 0.6066 | 0.7969 | 0.7544 | 0.2773 | 0.4607 | 0.0364 | 0.0645 | 0.3851 | 26.11 (CPU) |
| ixi | `GFF_original` | 0.4596 | 0.2436 | 0.6810 | 0.2201 | 0.2893 | 0.6653 | 0.7961 | 0.7662 | 0.4267 | 0.5430 | — | 0.0572 | — | 35.66 (CPU) |
| ixi | `SwinFusion_Med` | 0.4744 | 0.3736 | 0.7054 | 0.2089 | 0.3183 | 0.6114 | 0.7897 | 0.7846 | 0.2972 | 0.4899 | — | — | — | 879.21 (CUDA) |
| ct_mri | `A5_hard` | 0.5627 | 0.3491 | 0.5896 | 0.1574 | 0.3765 | 0.6399 | 0.6283 | 0.6122 | 0.2120 | 0.5183 | 0.3695 | 0.3714 | 0.3252 | 15.45 (CPU) |
| ct_mri | `A5_Soft` | 0.5242 | 0.3944 | 0.6124 | 0.1939 | 0.3539 | 0.6252 | 0.6742 | 0.6350 | 0.2532 | 0.4408 | 0.0546 | 0.0734 | 0.3256 | 26.11 (CPU) |
| ct_mri | `GFF_original` | 0.4185 | 0.2869 | 0.5567 | 0.1829 | 0.2827 | 0.5974 | 0.6874 | 0.6299 | 0.3395 | 0.4304 | — | 0.0446 | — | 35.66 (CPU) |
| ct_mri | `SwinFusion_Med` | 0.4862 | 0.4058 | 0.5980 | 0.2019 | 0.3415 | 0.6154 | 0.7061 | 0.6559 | 0.3069 | 0.4901 | — | — | — | 879.21 (CUDA) |

## Subject-Level Paired Statistics (`A5_Soft` minus `A5_hard`)

| Regime | Dataset | Metric | Diff | 95% Boot CI | Wilcoxon p | Holm p | Cohen dz | W/L/T |
|---|---|---|---:|---|---:|---:|---:|---|
| overall | brats_confirmatory | qabf | -0.0272 | [-0.0302, -0.0242] | 3.052e-05 | 3.052e-04 | -4.37 | 0/16/0 |
| overall | brats_confirmatory | ssim | +0.0265 | [+0.0244, +0.0288] | 3.052e-05 | 3.052e-04 | +5.58 | 16/0/0 |
| overall | brats_confirmatory | ms_ssim | +0.0127 | [+0.0114, +0.0141] | 3.052e-05 | 3.052e-04 | +4.46 | 16/0/0 |
| overall | brats_confirmatory | vif | +0.0357 | [+0.0339, +0.0377] | 3.052e-05 | 3.052e-04 | +8.75 | 16/0/0 |
| overall | brats_confirmatory | nmi | -0.0365 | [-0.0406, -0.0322] | 3.052e-05 | 3.052e-04 | -4.13 | 0/16/0 |
| overall | ct_mri | qabf | -0.0384 | [-0.0413, -0.0356] | 5.821e-11 | 5.821e-10 | -4.45 | 0/35/0 |
| overall | ct_mri | ssim | +0.0453 | [+0.0431, +0.0477] | 5.821e-11 | 5.821e-10 | +6.25 | 35/0/0 |
| overall | ct_mri | ms_ssim | +0.0228 | [+0.0216, +0.0240] | 5.821e-11 | 5.821e-10 | +5.99 | 35/0/0 |
| overall | ct_mri | vif | +0.0366 | [+0.0356, +0.0374] | 5.821e-11 | 5.821e-10 | +13.04 | 35/0/0 |
| overall | ct_mri | nmi | -0.0227 | [-0.0247, -0.0207] | 5.821e-11 | 5.821e-10 | -3.62 | 0/35/0 |
| overall | ixi | qabf | -0.0062 | [-0.0091, -0.0031] | 3.297e-04 | 3.297e-04 | -0.67 | 9/26/0 |
| overall | ixi | ssim | +0.0241 | [+0.0231, +0.0252] | 5.821e-11 | 5.821e-10 | +7.32 | 35/0/0 |
| overall | ixi | ms_ssim | +0.0107 | [+0.0101, +0.0114] | 5.821e-11 | 5.821e-10 | +5.35 | 35/0/0 |
| overall | ixi | vif | +0.0308 | [+0.0298, +0.0317] | 5.821e-11 | 5.821e-10 | +10.02 | 35/0/0 |
| overall | ixi | nmi | -0.0101 | [-0.0112, -0.0089] | 5.821e-11 | 5.821e-10 | -2.82 | 0/35/0 |
| clean | brats_confirmatory | qabf | -0.0332 | [-0.0381, -0.0284] | 3.052e-05 | 3.052e-04 | -3.21 | 0/16/0 |
| clean | brats_confirmatory | ssim | +0.0273 | [+0.0237, +0.0310] | 3.052e-05 | 3.052e-04 | +3.50 | 16/0/0 |
| clean | brats_confirmatory | ms_ssim | +0.0126 | [+0.0107, +0.0145] | 3.052e-05 | 3.052e-04 | +3.14 | 16/0/0 |
| clean | brats_confirmatory | vif | +0.0326 | [+0.0297, +0.0359] | 3.052e-05 | 3.052e-04 | +4.95 | 16/0/0 |
| clean | brats_confirmatory | nmi | -0.0921 | [-0.1024, -0.0809] | 3.052e-05 | 3.052e-04 | -4.01 | 0/16/0 |
| clean | ct_mri | qabf | -0.0147 | [-0.0176, -0.0119] | 1.746e-10 | 5.821e-10 | -1.70 | 1/34/0 |
| clean | ct_mri | ssim | +0.0459 | [+0.0429, +0.0491] | 5.821e-11 | 5.821e-10 | +4.82 | 35/0/0 |
| clean | ct_mri | ms_ssim | +0.0227 | [+0.0212, +0.0243] | 5.821e-11 | 5.821e-10 | +4.90 | 35/0/0 |
| clean | ct_mri | vif | +0.0412 | [+0.0398, +0.0425] | 5.821e-11 | 5.821e-10 | +9.80 | 35/0/0 |
| clean | ct_mri | nmi | -0.0775 | [-0.0819, -0.0734] | 5.821e-11 | 5.821e-10 | -5.95 | 0/35/0 |
| clean | ixi | qabf | +0.0032 | [+0.0003, +0.0062] | 5.787e-02 | 1.157e-01 | +0.36 | 21/14/0 |
| clean | ixi | ssim | +0.0255 | [+0.0243, +0.0268] | 5.821e-11 | 5.821e-10 | +6.55 | 35/0/0 |
| clean | ixi | ms_ssim | +0.0117 | [+0.0111, +0.0124] | 5.821e-11 | 5.821e-10 | +5.93 | 35/0/0 |
| clean | ixi | vif | +0.0310 | [+0.0293, +0.0326] | 5.821e-11 | 5.821e-10 | +6.12 | 35/0/0 |
| clean | ixi | nmi | -0.0608 | [-0.0635, -0.0578] | 5.821e-11 | 5.821e-10 | -7.06 | 0/35/0 |
| clean_switch_jump | brats_confirmatory | switch_fused_jump | -0.3011 | [-0.3375, -0.2667] | 3.052e-05 | — | -4.03 | 0/16/0 |
| clean_switch_jump | brats_confirmatory | switch_base_jump | -0.3088 | [-0.3445, -0.2749] | 3.052e-05 | — | -4.20 | 0/16/0 |
| clean_switch_jump | ct_mri | switch_fused_jump | -0.2980 | [-0.3095, -0.2864] | 5.821e-11 | — | -8.33 | 0/35/0 |
| clean_switch_jump | ct_mri | switch_base_jump | -0.3149 | [-0.3266, -0.3033] | 5.821e-11 | — | -8.78 | 0/35/0 |
| clean_switch_jump | ixi | switch_fused_jump | -0.1785 | [-0.1880, -0.1680] | 5.821e-11 | — | -5.81 | 0/35/0 |
| clean_switch_jump | ixi | switch_base_jump | -0.1929 | [-0.2025, -0.1823] | 5.821e-11 | — | -6.21 | 0/35/0 |
| asymmetric_bias | brats_confirmatory | noisy_weight_mean | -0.0003 | [-0.0004, -0.0003] | 3.052e-05 | — | -2.88 | 0/16/0 |
| asymmetric_bias | ct_mri | noisy_weight_mean | +0.0005 | [+0.0003, +0.0007] | 2.041e-06 | — | +0.90 | 29/6/0 |
| asymmetric_bias | ixi | noisy_weight_mean | -0.0011 | [-0.0012, -0.0009] | 5.821e-11 | — | -2.85 | 0/35/0 |