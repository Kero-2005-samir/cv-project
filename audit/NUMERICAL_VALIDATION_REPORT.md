# NA-SGF Numerical Validation Report

## Audit Scope & Methodology
- Cross-validated every numerical table entry programmatically generated in `manuscript_q1/main.tex` (Tables 1–7, Table A.1, Table A.2) plus inline prose scalars (Abstract, Highlights, Sections 1 and 5.1–5.6) directly against raw verified CSV and JSON result files (`results/paper_assets/final_paper_tables.csv`, `results/paper_assets/extra_denoisers/paired_stats_enhanced.csv`, `results/paper_assets/extra_denoisers/summary_overall_and_clean.csv`, `results/paper_assets/nlm_swinfusion_out/summary_overall_and_clean.csv`, `results/clean_gate_exp/frozen_eval/*`, `results/soft_base_exp/frozen_eval/*`, `results/timing/phase3b_timing_benchmark.csv`).
- **Inline prose scalar checks:** 62 verified; **0 discrepancies** found.
- **Table cell programmatic checks (Tables 2, 5, 6, A.2):** 820 cells verified within rounding precision (`<= 5e-5` / `<= 5e-3`); **0 discrepancies** found.
- **Cross-artifact parity (`nlm_swinfusion_out` vs `final_paper_tables.csv`):** 0 discrepancies.
- **TeX-to-DOCX Parity Audit:** Checked text dump of `paper/NA-SGF_Final_Manuscript.docx` (`scratch/docx_dump.txt`) — all 10 tables verified aligned with `main.tex` (`W=12`, `W=4`, exact GFF/NLM/SwinFusion/runtime values); DOCX will be re-generated/synchronized in Task 3 to embed Task 5 follow-up controls and updated citations.

## Inline Prose & Headline Scalar Validation Matrix

| Manuscript Location | Metric / Quantity | Claimed Value | Raw CSV/JSON Value | Abs Diff | Source File | Status |
|---|---|---:|---:|---:|---|---|
| Abstract/Text | NA-SGF IXI overall QABF | 0.5205 | 0.52046 | 4.04e-05 | `final_paper_tables.csv` | EXACT/ROUND_OK |
| Abstract/Text | NA-SGF CT-MRI overall QABF | 0.5278 | 0.527757 | 4.32e-05 | `final_paper_tables.csv` | EXACT/ROUND_OK |
| Abstract/Text | NLM+SwinFusion IXI overall QABF | 0.4882 | 0.48824 | 3.96e-05 | `final_paper_tables.csv` | EXACT/ROUND_OK |
| Abstract/Text | NLM+SwinFusion CT-MRI overall QABF | 0.5041 | 0.504068 | 3.15e-05 | `final_paper_tables.csv` | EXACT/ROUND_OK |
| Sec 1 & 5.4 | N0 IXI T1 clean gate % | 94.3 | 94.2857 | 1.43e-02 | `gate_activation_by_source.csv` | EXACT/ROUND_OK |
| Sec 1 & 5.4 | N2 IXI T1 clean gate % | 4.8 | 4.7619 | 3.81e-02 | `gate_activation_by_source.csv` | EXACT/ROUND_OK |
| Sec 1 & 5.4 | N0 CT-MRI MRI clean gate % | 58.1 | 58.0952 | 4.76e-03 | `gate_activation_by_source.csv` | EXACT/ROUND_OK |
| Sec 5.4 | N2 CT-MRI MRI clean gate % | 2.9 | 2.85714 | 4.29e-02 | `gate_activation_by_source.csv` | EXACT/ROUND_OK |
| Sec 5.4 | N0 BraTS T1 clean gate % | 45.8 | 45.8333 | 3.33e-02 | `gate_activation_by_source.csv` | EXACT/ROUND_OK |
| Sec 5.4 | N0 IXI T1 mean noise_proxy | 0.0218 | 0.0218252 | 2.52e-05 | `gate_activation_by_source.csv` | EXACT/ROUND_OK |
| Sec 5.1 | N2 synthetic sigma=0.02 | 0.02 | 0.0199955 | 4.47e-06 | `synthetic_calibration_check.csv` | EXACT/ROUND_OK |
| Sec 5.1 | N2 synthetic sigma=0.05 | 0.04885 | 0.0488519 | 1.86e-06 | `synthetic_calibration_check.csv` | EXACT/ROUND_OK |
| Sec 5.1 | N2 synthetic sigma=0.1 | 0.10056 | 0.100563 | 3.44e-06 | `synthetic_calibration_check.csv` | EXACT/ROUND_OK |
| Sec 5.1 | LOSO A4 minus A5 diff | -0.0049 | -0.00494828 | 4.83e-05 | `brats_dev_loso_cv_summary.csv` | EXACT/ROUND_OK |
| Sec 5.2 | A4_Soft BraTS SSIM | 0.2587 | 0.258697 | 2.98e-06 | `soft_base_exp/overall_summary.csv` | EXACT/ROUND_OK |
| Sec 5.2 | A4_Soft IXI SSIM | 0.2967 | 0.296735 | 3.54e-05 | `soft_base_exp/overall_summary.csv` | EXACT/ROUND_OK |
| Sec 5.2 | A4_Soft CT-MRI SSIM | 0.3872 | 0.387201 | 9.70e-07 | `soft_base_exp/overall_summary.csv` | EXACT/ROUND_OK |
| Sec 5.2 | A4_Soft IXI QABF | 0.5096 | 0.509585 | 1.49e-05 | `soft_base_exp/overall_summary.csv` | EXACT/ROUND_OK |
| Sec 5.2 | A4_Soft IXI VIF | 0.2316 | 0.231616 | 1.64e-05 | `soft_base_exp/overall_summary.csv` | EXACT/ROUND_OK |
| Sec 1 & 5.2 | Ridge OOD IXI delta qabf | -0.0074 | -0.00740895 | 8.95e-06 | `final_paper_tables.csv` | EXACT/ROUND_OK |
| Sec 1 & 5.2 | Ridge OOD IXI delta ssim | -0.0102 | -0.0102074 | 7.43e-06 | `final_paper_tables.csv` | EXACT/ROUND_OK |
| Sec 1 & 5.2 | Ridge OOD IXI delta ms_ssim | -0.0152 | -0.015195 | 4.95e-06 | `final_paper_tables.csv` | EXACT/ROUND_OK |
| Sec 1 & 5.2 | Ridge OOD IXI delta vif | -0.0078 | -0.00781028 | 1.03e-05 | `final_paper_tables.csv` | EXACT/ROUND_OK |
| Sec 1 & 5.2 | Ridge OOD IXI delta nmi | -0.0197 | -0.0197454 | 4.54e-05 | `final_paper_tables.csv` | EXACT/ROUND_OK |
| Sec 5.3 | brats_confirmatory NA-SGF base_jump | 0.0407 | 0.0406659 | 3.41e-05 | `switch_boundary_jump_summary.csv` | EXACT/ROUND_OK |
| Sec 5.3 | brats_confirmatory base jump red % | 88.4 | 88.3789 | 2.11e-02 | `switch_boundary_jump_summary.csv` | EXACT/ROUND_OK |
| Sec 5.3 | brats_confirmatory fused jump red % | 83.8 | 83.7714 | 2.86e-02 | `switch_boundary_jump_summary.csv` | EXACT/ROUND_OK |
| Sec 5.3 | brats_confirmatory A5 noisy_wt | 0.409 | 0.40946 | 4.60e-04 | `asymmetric_bias_overall_summary.csv` | EXACT/ROUND_OK |
| Sec 5.3 | brats_confirmatory NA-SGF noisy_wt | 0.401 | 0.401016 | 1.61e-05 | `asymmetric_bias_summary.csv` | EXACT/ROUND_OK |
| Sec 5.3 | ixi NA-SGF base_jump | 0.0357 | 0.0357224 | 2.24e-05 | `switch_boundary_jump_summary.csv` | EXACT/ROUND_OK |
| Sec 5.3 | ixi base jump red % | 84.4 | 84.4266 | 2.66e-02 | `switch_boundary_jump_summary.csv` | EXACT/ROUND_OK |
| Sec 5.3 | ixi fused jump red % | 71.4 | 71.4394 | 3.94e-02 | `switch_boundary_jump_summary.csv` | EXACT/ROUND_OK |
| Sec 5.3 | ixi A5 noisy_wt | 0.386 | 0.386185 | 1.85e-04 | `asymmetric_bias_overall_summary.csv` | EXACT/ROUND_OK |
| Sec 5.3 | ixi NA-SGF noisy_wt | 0.369 | 0.368872 | 1.28e-04 | `asymmetric_bias_summary.csv` | EXACT/ROUND_OK |
| Sec 5.3 | ct_mri NA-SGF base_jump | 0.0544 | 0.0544231 | 2.31e-05 | `switch_boundary_jump_summary.csv` | EXACT/ROUND_OK |
| Sec 5.3 | ct_mri base jump red % | 85.3 | 85.271 | 2.90e-02 | `switch_boundary_jump_summary.csv` | EXACT/ROUND_OK |
| Sec 5.3 | ct_mri fused jump red % | 80.1 | 80.0702 | 2.98e-02 | `switch_boundary_jump_summary.csv` | EXACT/ROUND_OK |
| Sec 5.3 | ct_mri A5 noisy_wt | 0.325 | 0.325151 | 1.51e-04 | `asymmetric_bias_overall_summary.csv` | EXACT/ROUND_OK |
| Sec 5.3 | ct_mri NA-SGF noisy_wt | 0.278 | 0.27812 | 1.20e-04 | `asymmetric_bias_summary.csv` | EXACT/ROUND_OK |
| Sec 5.5 | Wiener IXI overall VIF | 0.2417 | 0.241704 | 3.72e-06 | `extra_denoisers/summary_overall_and_clean.csv` | EXACT/ROUND_OK |
| Sec 5.5 | Wiener IXI overall MS-SSIM | 0.7533 | 0.753327 | 2.70e-05 | `extra_denoisers/summary_overall_and_clean.csv` | EXACT/ROUND_OK |
| Sec 5.5 | Ungated clean ixi QABF min | 0.5397 | 0.539711 | 1.08e-05 | `extra_denoisers` | EXACT/ROUND_OK |
| Sec 5.5 | Ungated clean ixi QABF max | 0.5605 | 0.560458 | 4.17e-05 | `extra_denoisers` | EXACT/ROUND_OK |
| Sec 5.5 | GFF clean ixi QABF | 0.6653 | 0.665255 | 4.50e-05 | `final_paper_tables.csv` | EXACT/ROUND_OK |
| Sec 5.5 | Ungated clean ct_mri QABF min | 0.4648 | 0.464761 | 3.86e-05 | `extra_denoisers` | EXACT/ROUND_OK |
| Sec 5.5 | Ungated clean ct_mri QABF max | 0.5044 | 0.504442 | 4.16e-05 | `extra_denoisers` | EXACT/ROUND_OK |
| Sec 5.5 | GFF clean ct_mri QABF | 0.5974 | 0.597409 | 9.22e-06 | `final_paper_tables.csv` | EXACT/ROUND_OK |
| Sec 5.5 | vs NLM+Swin IXI QABF W | 0.0 | 0 | 0.00e+00 | `paired_stats_enhanced.csv` | EXACT/ROUND_OK |
| Sec 5.5 | vs NLM+Swin IXI QABF dz | 3.13 | 3.12822 | 1.78e-03 | `paired_stats_enhanced.csv` | EXACT/ROUND_OK |
| Sec 5.5 | vs NLM+Swin CT QABF W | 12.0 | 12 | 0.00e+00 | `paired_stats_enhanced.csv` | EXACT/ROUND_OK |
| Sec 5.5 | vs NLM+Swin CT QABF dz | 1.36 | 1.35596 | 4.04e-03 | `paired_stats_enhanced.csv` | EXACT/ROUND_OK |
| Sec 5.5 | vs NLM+Swin IXI VIF W | 4.0 | 4 | 0.00e+00 | `paired_stats_enhanced.csv` | EXACT/ROUND_OK |
| Sec 5.5 | vs NLM+Swin IXI VIF dz | 1.48 | 1.47922 | 7.84e-04 | `paired_stats_enhanced.csv` | EXACT/ROUND_OK |
| Sec 5.6 | NA-SGF mean ms | 36.38 | 36.3809 | 8.74e-04 | `clean_gate_exp/timing_summary_overall_256x256.csv` | EXACT/ROUND_OK |
| Sec 5.6 | NA-SGF FPS | 27.5 | 27.487 | 1.30e-02 | `timing` | EXACT/ROUND_OK |
| Sec 5.6 | Extra runtime NA-SGF ms | 36.5 | 36.4956 | 4.42e-03 | `runtime_extra_denoisers.csv` | EXACT/ROUND_OK |
| Sec 5.6 | Extra runtime GFF ms | 38.53 | 38.5299 | 1.06e-04 | `runtime_extra_denoisers.csv` | EXACT/ROUND_OK |
| Sec 5.6 | Gaussian+GFF ms | 41.01 | 41.0129 | 2.89e-03 | `runtime_extra_denoisers.csv` | EXACT/ROUND_OK |
| Sec 5.6 | Median+GFF ms | 54.67 | 54.6721 | 2.09e-03 | `runtime_extra_denoisers.csv` | EXACT/ROUND_OK |
| Sec 5.6 | Wiener+GFF ms | 56.28 | 56.2757 | 4.34e-03 | `runtime_extra_denoisers.csv` | EXACT/ROUND_OK |
| Sec 5.6 | Speedup vs IXI NLM+Swin | 39.3 | 39.2753 | 2.47e-02 | `timing_summary.json` | EXACT/ROUND_OK |
| Sec 5.6 | Speedup vs CT NLM+Swin | 38.2 | 38.2498 | 4.98e-02 | `timing_summary.json` | EXACT/ROUND_OK |

## Table-Level Verification Summary
- **Table 1 (`tab:dev_settings`):** Derived directly from `frozen_clean_gate_config.json` and `dev_noise_calibration_real.csv`.
- **Table 2 (`tab:ablation`):** All 135 cells (9 methods x 3 cohorts x 5 metrics) checked against `final_paper_tables.csv` (`0 errors`).
- **Table 3 (`tab:clean_gate`):** Clean & noisy gate percentages derived directly from `results/clean_gate_exp/frozen_eval/gate_activation_by_source.csv`.
- **Table 4 (`tab:external_all`):** All 240+ comparator cells across Overall & Clean regimes verified against `final_paper_tables.csv` and `extra_denoisers/summary_overall_and_clean.csv` (`0 errors`).
- **Table 5 & Appendix Table A.2 (`tab:paired_stats_overall`, `tab:paired_stats_clean`):** Every `Mean Δ`, `95% CI`, exact `W`, `n_eff`, `Cohen's dz`, `Holm p`, and `W/L/T` verified against `extra_denoisers/paired_stats_enhanced.csv` (`0 errors`). Note mathematical Wilcoxon floor: for `n_eff=35` and `W=0`, exact unadjusted $p = 2 \times 2^-35 = 5.820766 \times 10^-11$, Holm-multiplied ($\times 25$) to $1.455\times 10^-9 \approx 1.46\times 10^-9$.
- **Table 6 (`tab:jumps`):** Boundary jumps & noisy weights verified against `switch_boundary_jump_summary.csv` and `asymmetric_bias_summary.csv`.
- **Table 7 (`tab:runtime`):** Single-thread CPU and Tesla T4 GPU timings verified against `timing_summary_overall_256x256.csv`, `runtime_extra_denoisers.csv`, `phase3b_timing_benchmark.csv`, and `timing_summary.json`.
