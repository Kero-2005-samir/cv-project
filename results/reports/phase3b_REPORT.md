# Phase 3B Report: External Deep Learning Benchmarking (FULL)

## 1. Experimental Provenance & Unavailable Model Disclosure
- **Protocol ID**: `62b96cae62e65bbc03691e97f417987182d23ee4232972c3a7ba185bc46261db`
- **Frozen Phase 1.9 SHA256**: `a04c6a3ff838808e9afe46bdf8cf1ab88c7526935041466fbd6a4de8686d146a`
- **Phase 2 Archived Parity Max Error**: ixi=1.110e-16, ct_mri=1.110e-16
- **Hardware**: CPU cores=4, PyTorch=2.11.0+cu130, GPU=Tesla T4

### Replaced / Unavailable 2025 Model Notice
- **CGCN-Fusion (2025)** (`10.1016/j.compeleceng.2025.110359`): Systematic search across GitHub, GitLab, and publication supplementary links confirmed no official public source repository or pretrained checkpoint weights have been released by the authors. Per protocol integrity rules, no architecture or weights were fabricated.
- **Verified Replacements**: `CDDFuse_MIF` (CVPR 2023, dedicated medical weights `CDDFuse_MIF.pth`) and `EMMA` (CVPR 2024, equivariant `EMMA.pth`), alongside `IFCNN_MAX` (2020) and `SwinFusion_Med` (2022).

## 2. Official Deep Learning Checkpoint Provenance
| Method | Year / Venue | Training Data | Potential Domain Overlap | Preprocessing |
|---|---|---|---|---|
| `IFCNN_MAX` | 2020 Information Fusion | Large-scale multi-focus NYU-Depth2 dataset (~1449 RGB-D pairs), evaluated zero-shot on CT-MRI and IV | Zero training overlap with IXI or Zenodo Paired Head CT-MRI (trained on NYU-Depth2 RGB-D). | Official IFCNN_Main.py MD mode: 3-ch grayscale [0, 1] float32 with mean=[0,0,0], std=[1,1,1], element-wise max fusion, RGB2GRAY uint8 output. |
| `SwinFusion_Med` | 2022 IEEE/CAA Journal of Automatica Sinica | Harvard Whole Brain Atlas CT-MRI (Medical_Fusion-CT-MRI checkpoint, 10000_E.pth EMA weights) | Trained on Harvard CT-MRI (same CT-MRI domain as Zenodo CT-MRI cohort, though zero patient overlap with Zenodo 2025 Head CT-MRI or IXI T1/T2 MRI; evaluated zero-shot on IXI T1/T2). | Official test_swinfusion.py: single-channel float32 [0, 1], window_size=8 flip-padding, cropped back to (H, W) and quantized via util.tensor2uint; modality order mapped A=MRI, B=CT matching train_swinfusion_med_220330_095230.json. |
| `CDDFuse_MIF` | 2023 CVPR 2023 | Dedicated medical fine-tuned checkpoint (CDDFuse_MIF.pth) for Harvard CT/PET/SPECT-MRI fusion | Dedicated MIF weights trained in-domain on Harvard CT/PET/SPECT-MRI pairs; zero patient overlap with IXI T1/T2 MRI or Zenodo 2025 Paired Head CT-MRI (evaluated zero-shot on IXI). | Official test_MIF.py: single-channel float32 [0, 1], shared Restormer Encoder + summed Base/Detail features -> Decoder(None, fF_B, fF_D) -> per-image min-max normalization -> uint8. |
| `EMMA` | 2024 CVPR 2024 | MSRS multi-modal dataset with equivariant self-supervised training (evaluated on IVF and Harvard MIF in CVPR 2024) | Zero training overlap with IXI or Zenodo CT-MRI (self-supervised training on MSRS); evaluated zero-shot on both IXI T1/T2 and Zenodo CT-MRI. | Official test.py: single-channel float32 [0, 1], Ufuser(i, v) with 32-px divisibility handling (exact for 256x256), per-image min-max normalization -> uint8. |

## 3. Dataset Results: IXI (n=35 subjects, clean references)
| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Patel_original` | 0.3413 | 0.2389 | 0.2312 | 0.6460 | 0.1537 | 0.1651 | 0.14 | 5.770 |
| `GFF_original` | 0.4596 | 0.2893 | 0.2436 | 0.6810 | 0.2201 | 0.2109 | 0.13 | 6.169 |
| `A1_LV_Raw` | 0.4450 | 0.2590 | 0.2077 | 0.6366 | 0.1608 | 0.1812 | 0.18 | 6.393 |
| `A4_B2_GF_Gated` | 0.5203 | 0.3773 | 0.2722 | 0.7288 | 0.2010 | 0.2768 | 0.09 | 5.460 |
| `A5_B2_GF_Ridge` | 0.5241 | 0.3747 | 0.2706 | 0.7277 | 0.2026 | 0.2823 | 0.09 | 5.506 |
| `Bilateral_Patel` | 0.3438 | 0.2948 | 0.2787 | 0.6827 | 0.1660 | 0.2271 | 0.12 | 5.396 |
| `Bilateral_GFF` | 0.4686 | 0.3326 | 0.2694 | 0.7130 | 0.2337 | 0.2675 | 0.11 | 5.632 |
| `NLM_Patel` | 0.3472 | 0.2906 | 0.2810 | 0.7040 | 0.1630 | 0.2398 | 0.11 | 5.529 |
| `NLM_GFF` | 0.4748 | 0.3448 | 0.2749 | 0.7507 | 0.2368 | 0.3035 | 0.10 | 5.595 |
| `A5_float32_matched` | 0.5241 | 0.3747 | 0.2706 | 0.7277 | 0.2026 | 0.2823 | 0.09 | 5.506 |
| `IFCNN_MAX` | 0.4221 | 0.2625 | 0.2378 | 0.6781 | 0.1784 | 0.1708 | 0.14 | 6.394 |
| `SwinFusion_Med` | 0.4744 | 0.3183 | 0.3736 | 0.7054 | 0.2089 | 0.2372 | 0.13 | 5.850 |
| `CDDFuse_MIF` | 0.4642 | 0.3084 | 0.2469 | 0.7095 | 0.2009 | 0.2226 | 0.12 | 6.126 |
| `EMMA` | 0.4502 | 0.3180 | 0.2707 | 0.6953 | 0.2230 | 0.2095 | 0.10 | 6.228 |

### Paired Hypothesis Tests (`A5_B2_GF_Ridge` vs Comparators on overall Q_AB/F, IXI)
| Comparator | Mean Diff | 95% Bootstrap CI | Wilcoxon p | Holm p | Cohen's d_z | W/L/T |
|---|---:|---|---:|---:|---:|:---:|
| `Patel_original` | +0.18274 | [+0.17015, +0.19475] | 5.821e-11 | 4.540e-09 | +4.777 | 35/0/0 |
| `GFF_original` | +0.06448 | [+0.05873, +0.07011] | 5.821e-11 | 4.540e-09 | +3.599 | 35/0/0 |
| `A1_LV_Raw` | +0.07910 | [+0.07669, +0.08142] | 5.821e-11 | 4.540e-09 | +10.706 | 35/0/0 |
| `A4_B2_GF_Gated` | +0.00377 | [+0.00318, +0.00434] | 5.821e-11 | 4.540e-09 | +2.094 | 35/0/0 |
| `Bilateral_Patel` | +0.18027 | [+0.16742, +0.19254] | 5.821e-11 | 4.540e-09 | +4.609 | 35/0/0 |
| `Bilateral_GFF` | +0.05550 | [+0.05021, +0.06071] | 5.821e-11 | 4.540e-09 | +3.383 | 35/0/0 |
| `NLM_Patel` | +0.17686 | [+0.16407, +0.18907] | 5.821e-11 | 4.540e-09 | +4.541 | 35/0/0 |
| `NLM_GFF` | +0.04922 | [+0.04369, +0.05467] | 5.821e-11 | 4.540e-09 | +2.862 | 35/0/0 |
| `A5_float32_matched` | -0.00000 | [-0.00000, +0.00000] | 1.584e-01 | 1.000e+00 | -0.077 | 19/16/0 |
| `IFCNN_MAX` | +0.10192 | [+0.09428, +0.10925] | 5.821e-11 | 4.540e-09 | +4.368 | 35/0/0 |
| `SwinFusion_Med` | +0.04965 | [+0.04466, +0.05454] | 5.821e-11 | 4.540e-09 | +3.215 | 35/0/0 |
| `CDDFuse_MIF` | +0.05986 | [+0.05494, +0.06474] | 5.821e-11 | 4.540e-09 | +3.993 | 35/0/0 |
| `EMMA` | +0.07383 | [+0.06585, +0.08165] | 5.821e-11 | 4.540e-09 | +2.991 | 35/0/0 |

### Non-Superiority & Metric Trade-Offs (IXI: SSIM, VIF, MS-SSIM, Clean Inputs)
- **Overall SSIM Leader**: `SwinFusion_Med` (0.3736) vs `A5_B2_GF_Ridge` (0.2706)
- **Overall VIF Leader**: `NLM_GFF` (0.2368) vs `A5_B2_GF_Ridge` (0.2026)
- **Overall MS-SSIM Leader**: `NLM_GFF` (0.7507) vs `A5_B2_GF_Ridge` (0.7277)
- **Clean-Input (0% Noise) Q_AB/F Leader**: `GFF_original` (0.6653) vs `A5_B2_GF_Ridge` (0.6034)

| Scope / Metric | Comparator Exceeding A5 | A5 - Comparator | Holm p | W/L/T (A5) |
|---|---|---:|---:|:---:|
| overall vif | `GFF_original` | -0.01752 | 1.417e-06 | 3/32/0 |
| overall ssim | `A4_B2_GF_Gated` | -0.00158 | 4.540e-09 | 0/35/0 |
| overall ms_ssim | `A4_B2_GF_Gated` | -0.00108 | 4.540e-09 | 0/35/0 |
| overall ssim | `Bilateral_Patel` | -0.00807 | 3.261e-06 | 1/34/0 |
| overall vif | `Bilateral_GFF` | -0.03113 | 4.540e-09 | 1/34/0 |
| overall ssim | `NLM_Patel` | -0.01043 | 3.261e-06 | 1/34/0 |
| overall ssim | `NLM_GFF` | -0.00432 | 2.673e-03 | 7/28/0 |
| overall ms_ssim | `NLM_GFF` | -0.02301 | 4.540e-09 | 0/35/0 |
| overall vif | `NLM_GFF` | -0.03418 | 4.540e-09 | 1/34/0 |
| overall vif | `A5_float32_matched` | -0.00000 | 1.000e+00 | 14/21/0 |
| overall ssim | `SwinFusion_Med` | -0.10302 | 4.540e-09 | 0/35/0 |
| overall vif | `SwinFusion_Med` | -0.00634 | 5.508e-03 | 8/27/0 |
| overall ssim | `EMMA` | -0.00015 | 1.000e+00 | 16/19/0 |
| overall vif | `EMMA` | -0.02039 | 9.334e-07 | 3/32/0 |
| clean qabf | `GFF_original` | -0.06189 | 3.783e-09 | 0/35/0 |
| clean qabf | `A4_B2_GF_Gated` | -0.00066 | 2.507e-01 | 11/23/1 |
| clean qabf | `Bilateral_GFF` | -0.06189 | 3.783e-09 | 0/35/0 |
| clean qabf | `NLM_GFF` | -0.06189 | 3.783e-09 | 0/35/0 |
| clean qabf | `SwinFusion_Med` | -0.00805 | 7.156e-04 | 5/30/0 |
| clean qabf | `CDDFuse_MIF` | -0.00907 | 1.253e-03 | 8/27/0 |

### Asymmetric Noisy-Source Bias & Noise Pass-Through (IXI)
| Method | Asym Clean-Ref Q_AB/F | Asym Noisy-Ref Q_AB/F | Q Pass-Through Delta | NMI Pass-Through Delta |
|---|---:|---:|---:|---:|
| `Patel_original` | 0.3200 | 0.4122 | +0.0923 | +0.0781 |
| `GFF_original` | 0.3760 | 0.7109 | +0.3349 | +0.3513 |
| `A1_LV_Raw` | 0.4115 | 0.6026 | +0.1911 | +0.2268 |
| `A4_B2_GF_Gated` | 0.5464 | 0.3103 | -0.2360 | -0.0902 |
| `A5_B2_GF_Ridge` | 0.5574 | 0.3392 | -0.2182 | -0.0303 |
| `Bilateral_Patel` | 0.3268 | 0.3359 | +0.0091 | +0.0472 |
| `Bilateral_GFF` | 0.3912 | 0.6251 | +0.2340 | +0.1552 |
| `NLM_Patel` | 0.3299 | 0.2889 | -0.0410 | +0.0287 |
| `NLM_GFF` | 0.4171 | 0.4576 | +0.0405 | +0.0067 |
| `A5_float32_matched` | 0.5574 | 0.3392 | -0.2182 | -0.0303 |
| `IFCNN_MAX` | 0.3974 | 0.5755 | +0.1781 | +0.0673 |
| `SwinFusion_Med` | 0.4447 | 0.5822 | +0.1376 | +0.0782 |
| `CDDFuse_MIF` | 0.4225 | 0.5270 | +0.1044 | +0.0396 |
| `EMMA` | 0.4245 | 0.4754 | +0.0508 | -0.0256 |

## 3. Dataset Results: CT_MRI (n=35 subjects, clean references)
| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Patel_original` | 0.2618 | 0.2410 | 0.2589 | 0.4877 | 0.0792 | 0.1318 | 0.15 | 6.104 |
| `GFF_original` | 0.4185 | 0.2827 | 0.2869 | 0.5567 | 0.1829 | 0.1628 | 0.13 | 6.669 |
| `A1_LV_Raw` | 0.4882 | 0.2710 | 0.2354 | 0.5225 | 0.1231 | 0.1575 | 0.21 | 6.838 |
| `A4_B2_GF_Gated` | 0.5614 | 0.3694 | 0.3445 | 0.5883 | 0.1557 | 0.2344 | 0.15 | 6.213 |
| `A5_B2_GF_Ridge` | 0.5627 | 0.3765 | 0.3491 | 0.5896 | 0.1574 | 0.2381 | 0.14 | 6.168 |
| `Bilateral_Patel` | 0.2640 | 0.2898 | 0.3221 | 0.5108 | 0.0860 | 0.1688 | 0.12 | 5.796 |
| `Bilateral_GFF` | 0.4204 | 0.3117 | 0.3357 | 0.5740 | 0.1950 | 0.2024 | 0.11 | 6.262 |
| `NLM_Patel` | 0.2726 | 0.2862 | 0.3166 | 0.5238 | 0.0853 | 0.1857 | 0.12 | 5.917 |
| `NLM_GFF` | 0.4291 | 0.3184 | 0.3367 | 0.6024 | 0.1896 | 0.2217 | 0.11 | 6.308 |
| `A5_float32_matched` | 0.5627 | 0.3765 | 0.3491 | 0.5896 | 0.1574 | 0.2381 | 0.14 | 6.168 |
| `IFCNN_MAX` | 0.4472 | 0.2783 | 0.2823 | 0.5876 | 0.1649 | 0.1491 | 0.15 | 6.902 |
| `SwinFusion_Med` | 0.4862 | 0.3415 | 0.4058 | 0.5980 | 0.2019 | 0.1976 | 0.14 | 6.270 |
| `CDDFuse_MIF` | 0.4853 | 0.3222 | 0.3075 | 0.5927 | 0.1935 | 0.1769 | 0.14 | 6.708 |
| `EMMA` | 0.4328 | 0.3357 | 0.3496 | 0.6063 | 0.2023 | 0.1758 | 0.10 | 6.726 |

### Paired Hypothesis Tests (`A5_B2_GF_Ridge` vs Comparators on overall Q_AB/F, CT_MRI)
| Comparator | Mean Diff | 95% Bootstrap CI | Wilcoxon p | Holm p | Cohen's d_z | W/L/T |
|---|---:|---|---:|---:|---:|:---:|
| `Patel_original` | +0.30083 | [+0.29111, +0.31120] | 5.821e-11 | 4.540e-09 | +9.737 | 35/0/0 |
| `GFF_original` | +0.14416 | [+0.13828, +0.14997] | 5.821e-11 | 4.540e-09 | +8.010 | 35/0/0 |
| `A1_LV_Raw` | +0.07446 | [+0.07208, +0.07678] | 5.821e-11 | 4.540e-09 | +10.307 | 35/0/0 |
| `A4_B2_GF_Gated` | +0.00122 | [+0.00087, +0.00158] | 2.897e-07 | 4.056e-06 | +1.119 | 30/5/0 |
| `Bilateral_Patel` | +0.29861 | [+0.28898, +0.30906] | 5.821e-11 | 4.540e-09 | +9.652 | 35/0/0 |
| `Bilateral_GFF` | +0.14223 | [+0.13643, +0.14809] | 5.821e-11 | 4.540e-09 | +7.941 | 35/0/0 |
| `NLM_Patel` | +0.29005 | [+0.28012, +0.30065] | 5.821e-11 | 4.540e-09 | +9.180 | 35/0/0 |
| `NLM_GFF` | +0.13352 | [+0.12732, +0.13992] | 5.821e-11 | 4.540e-09 | +6.910 | 35/0/0 |
| `A5_float32_matched` | -0.00000 | [-0.00000, +0.00000] | 2.799e-01 | 1.000e+00 | -0.103 | 13/22/0 |
| `IFCNN_MAX` | +0.11543 | [+0.10841, +0.12269] | 5.821e-11 | 4.540e-09 | +5.276 | 35/0/0 |
| `SwinFusion_Med` | +0.07646 | [+0.06889, +0.08449] | 5.821e-11 | 4.540e-09 | +3.193 | 35/0/0 |
| `CDDFuse_MIF` | +0.07737 | [+0.07154, +0.08348] | 5.821e-11 | 4.540e-09 | +4.261 | 35/0/0 |
| `EMMA` | +0.12991 | [+0.12287, +0.13725] | 5.821e-11 | 4.540e-09 | +5.844 | 35/0/0 |

### Non-Superiority & Metric Trade-Offs (CT_MRI: SSIM, VIF, MS-SSIM, Clean Inputs)
- **Overall SSIM Leader**: `SwinFusion_Med` (0.4058) vs `A5_B2_GF_Ridge` (0.3491)
- **Overall VIF Leader**: `EMMA` (0.2023) vs `A5_B2_GF_Ridge` (0.1574)
- **Overall MS-SSIM Leader**: `EMMA` (0.6063) vs `A5_B2_GF_Ridge` (0.5896)
- **Clean-Input (0% Noise) Q_AB/F Leader**: `A1_LV_Raw` (0.6460) vs `A5_B2_GF_Ridge` (0.6399)

| Scope / Metric | Comparator Exceeding A5 | A5 - Comparator | Holm p | W/L/T (A5) |
|---|---|---:|---:|:---:|
| overall vif | `GFF_original` | -0.02559 | 4.540e-09 | 0/35/0 |
| overall vif | `Bilateral_GFF` | -0.03765 | 4.540e-09 | 0/35/0 |
| overall ms_ssim | `NLM_GFF` | -0.01285 | 1.048e-08 | 2/33/0 |
| overall vif | `NLM_GFF` | -0.03229 | 4.540e-09 | 0/35/0 |
| overall ssim | `A5_float32_matched` | -0.00000 | 1.000e+00 | 17/18/0 |
| overall vif | `A5_float32_matched` | -0.00000 | 1.000e+00 | 17/18/0 |
| overall vif | `IFCNN_MAX` | -0.00759 | 1.208e-02 | 12/23/0 |
| overall ssim | `SwinFusion_Med` | -0.05670 | 6.927e-08 | 3/32/0 |
| overall ms_ssim | `SwinFusion_Med` | -0.00849 | 4.267e-02 | 10/25/0 |
| overall vif | `SwinFusion_Med` | -0.04452 | 4.540e-09 | 0/35/0 |
| overall ms_ssim | `CDDFuse_MIF` | -0.00312 | 1.000e+00 | 15/20/0 |
| overall vif | `CDDFuse_MIF` | -0.03614 | 4.540e-09 | 0/35/0 |
| overall ssim | `EMMA` | -0.00053 | 1.000e+00 | 16/19/0 |
| overall ms_ssim | `EMMA` | -0.01675 | 1.518e-06 | 5/30/0 |
| overall vif | `EMMA` | -0.04497 | 4.540e-09 | 0/35/0 |
| clean qabf | `A1_LV_Raw` | -0.00607 | 3.874e-07 | 0/26/9 |

### Asymmetric Noisy-Source Bias & Noise Pass-Through (CT_MRI)
| Method | Asym Clean-Ref Q_AB/F | Asym Noisy-Ref Q_AB/F | Q Pass-Through Delta | NMI Pass-Through Delta |
|---|---:|---:|---:|---:|
| `Patel_original` | 0.2588 | 0.3774 | +0.1186 | +0.0958 |
| `GFF_original` | 0.3801 | 0.6113 | +0.2312 | +0.2289 |
| `A1_LV_Raw` | 0.4834 | 0.5572 | +0.0739 | +0.1454 |
| `A4_B2_GF_Gated` | 0.5705 | 0.4106 | -0.1599 | -0.0549 |
| `A5_B2_GF_Ridge` | 0.5718 | 0.4083 | -0.1634 | -0.0608 |
| `Bilateral_Patel` | 0.2628 | 0.3315 | +0.0687 | +0.0347 |
| `Bilateral_GFF` | 0.3880 | 0.5366 | +0.1486 | +0.0899 |
| `NLM_Patel` | 0.2740 | 0.3066 | +0.0326 | +0.0513 |
| `NLM_GFF` | 0.4025 | 0.4736 | +0.0711 | +0.0218 |
| `A5_float32_matched` | 0.5718 | 0.4083 | -0.1634 | -0.0608 |
| `IFCNN_MAX` | 0.4441 | 0.5374 | +0.0934 | +0.0259 |
| `SwinFusion_Med` | 0.4877 | 0.5335 | +0.0458 | +0.0108 |
| `CDDFuse_MIF` | 0.4795 | 0.4985 | +0.0190 | +0.0033 |
| `EMMA` | 0.4446 | 0.4298 | -0.0148 | -0.0418 |

## 4. Clean Inference Runtime Benchmark (256x256)
| Method | Device | Mean Latency (ms) | Std (ms) | Throughput (FPS) |
|---|---|---:|---:|---:|
| `Patel_original` | cpu | 8.48 | 0.25 | 117.9 |
| `GFF_original` | cpu | 30.91 | 0.78 | 32.4 |
| `A5_B2_GF_Ridge` | cpu | 12.90 | 0.43 | 77.5 |
| `IFCNN_MAX` | cuda | 18.56 | 4.94 | 53.9 |
| `SwinFusion_Med` | cuda | 879.21 | 12.72 | 1.1 |
| `CDDFuse_MIF` | cuda | 215.31 | 0.98 | 4.6 |
| `EMMA` | cuda | 30.02 | 1.06 | 33.3 |
