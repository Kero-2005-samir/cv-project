# Phase 3A — Denoise-then-fuse controls

**Full-cohort experiment — post-hoc extension of Phase 2.**

A5 and the original four reference methods are unchanged. The archived Phase 2 scores were reused after score parity checks. Four additional controls use the same corrupted pairs and reference metrics. Parameters were fixed before control evaluation; no external tuning.

Bilateral: radius 4, spatial sigma 2, range sigma 0.06. NLM: 5-pixel patch, 11-pixel search, h = max(noise estimate − 0.015, 0.001) with gate at 0.015. Both use the existing Phase 1 denoiser implementation, followed by Patel (alpha=0) or GFF. These are denoising controls, not modern learned SOTA comparators.

SF and entropy are descriptive; larger values can also reflect noise.

## Archive parity

- ixi: max metric error 5.55e-17
- ct_mri: max metric error 0

## IXI (N=35)

| Method | Q_AB/F | NMI | SSIM | VIF |
|---|---:|---:|---:|---:|
| Patel_original | 0.341323 | 0.238947 | 0.231193 | 0.153671 |
| GFF_original | 0.459584 | 0.289276 | 0.243639 | 0.220118 |
| A1_LV_Raw | 0.444962 | 0.258971 | 0.207701 | 0.160756 |
| A4_B2_GF_Gated | 0.520296 | 0.377287 | 0.272162 | 0.200962 |
| A5_B2_GF_Ridge | 0.524062 | 0.374688 | 0.270585 | 0.202602 |
| Bilateral_Patel | 0.343791 | 0.294841 | 0.278654 | 0.166022 |
| Bilateral_GFF | 0.468563 | 0.332557 | 0.269403 | 0.233727 |
| NLM_Patel | 0.347203 | 0.290553 | 0.281011 | 0.162956 |
| NLM_GFF | 0.474845 | 0.344777 | 0.274906 | 0.236787 |

| A5 vs control | Q_AB/F difference | 95% bootstrap CI | Holm p | Wins/losses/ties |
|---|---:|---|---:|---|
| Bilateral_Patel | +0.180271 | [+0.167424, +0.192539] | 3.725e-09 | 35/0/0 |
| Bilateral_GFF | +0.055499 | [+0.050209, +0.060712] | 3.725e-09 | 35/0/0 |
| NLM_Patel | +0.176859 | [+0.164069, +0.189067] | 3.725e-09 | 35/0/0 |
| NLM_GFF | +0.049217 | [+0.043686, +0.054670] | 3.725e-09 | 35/0/0 |

Primary Holm family: all overall A5-versus-other method contrasts across eight metrics. Regime-specific Q_AB/F contrasts use a separate Holm family. See CSVs for all metrics and condition-level scores.

## CT_MRI (N=35)

| Method | Q_AB/F | NMI | SSIM | VIF |
|---|---:|---:|---:|---:|
| Patel_original | 0.261825 | 0.240980 | 0.258908 | 0.079182 |
| GFF_original | 0.418504 | 0.282698 | 0.286860 | 0.182942 |
| A1_LV_Raw | 0.488199 | 0.271027 | 0.235371 | 0.123095 |
| A4_B2_GF_Gated | 0.561439 | 0.369372 | 0.344484 | 0.155729 |
| A5_B2_GF_Ridge | 0.562660 | 0.376514 | 0.349072 | 0.157350 |
| Bilateral_Patel | 0.264048 | 0.289797 | 0.322114 | 0.086003 |
| Bilateral_GFF | 0.420427 | 0.311687 | 0.335741 | 0.194999 |
| NLM_Patel | 0.272608 | 0.286229 | 0.316642 | 0.085289 |
| NLM_GFF | 0.429141 | 0.318425 | 0.336676 | 0.189639 |

| A5 vs control | Q_AB/F difference | 95% bootstrap CI | Holm p | Wins/losses/ties |
|---|---:|---|---:|---|
| Bilateral_Patel | +0.298611 | [+0.288979, +0.309064] | 3.725e-09 | 35/0/0 |
| Bilateral_GFF | +0.142233 | [+0.136430, +0.148094] | 3.725e-09 | 35/0/0 |
| NLM_Patel | +0.290051 | [+0.280123, +0.300655] | 3.725e-09 | 35/0/0 |
| NLM_GFF | +0.133519 | [+0.127318, +0.139918] | 3.725e-09 | 35/0/0 |

Primary Holm family: all overall A5-versus-other method contrasts across eight metrics. Regime-specific Q_AB/F contrasts use a separate Holm family. See CSVs for all metrics and condition-level scores.
