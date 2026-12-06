# Phase 1.7 Consolidation, Curve Flatness & Noise-Robustness Report

*(All outputs isolated under `results/phase1_7/`; `results/phase1_6/` left untouched.)*

---

## Task 1 — Naming, Number Reconciliation, Citation Map & Warning Fix

### 1a. Exact `New_Candidate` Definition
# Definition of `New_Candidate` (Phase 1.6 / Phase 1.7)

`New_Candidate` is a two-scale non-IFS detail-adaptive multimodal image fusion pipeline constructed entirely from development-set selections (zero test-set tuning). Each co-registered input pair $(A, B) \in [0, 1]^{H \times W}$ is first decomposed via an isotropic Gaussian low-pass filter ($\sigma = 1.0$, radius $2$, reflect padding) into smooth base layers $(B_a, B_b)$ and high-pass detail layers $(D_a = A - B_a, D_b = B - B_b)$. For the base branch, `New_Candidate` uses the `local_variance` selector (selected on development-set 5-fold case-grouped CV from five candidates), which computes $5 \times 5$ uniform-window local variance on $(B_a, B_b)$ and applies pixelwise winner-take-all selection (averaging exact ties). For the detail branch, cached $2\times$ strided feature extraction builds an 11-element symmetric descriptor vector $\phi(f_i, f_j) = [n_i, n_j, c_i, c_j, d_i, d_j, n_i^2, n_i c_i, c_i/(n_i + 10^{-3}), \ln(1 + 100 n_i), n_i - n_j]^\top$ for each modality (MAD noise proxy $n_i$, foreground 10th–90th percentile contrast $c_i$, mean $|D_i|$ energy $d_i$), gates excess noise below $\tau_n = 0.015$ via $e_i = \max(0, n_i - \tau_n)$, and predicts per-modality regularization multipliers $\kappa_i$ using a single closed-form Ridge Regression model ($\lambda = 0.5$, unpenalized standardized intercept) fitted strictly on the dataset's development split (`50` Harvard CT/MRI pairs or `12` BraTS T1w/T2w subjects) against 2D clean-reference $Q^{AB/F}$ argmax labels over the extended grid $\kappa \in \{0.0, 0.5, \dots, 8.0\}^2$, with prediction clipping chosen on dev 5-fold CV (`[0.0, 4.0]` on Harvard; `[0.0, 8.0]` on BraTS). Finally, each detail layer $D_i$ undergoes $5 \times 5$ self-guided box filtering with $\varepsilon_i = (\kappa_i e_i)^2$ (identity bypass when $e_i = 0$) before max-abs detail fusion and $[0, 1]$ clipping.

### 1b. Reconciliation of `0.55729`, `0.55690`, `0.5519`, and `0.5569` (Harvard CT/MRI)
No bug exists; the four values correspond to distinct model configurations or decimal rounding:

| Value | File | Column & Row Filter | Exact Model Configuration |
|---|---|---|---|
| `0.55729` (`0.557294`) | `results/phase1_6/harvard_2_retrain_per_base.csv` | `test_ridge_qabf`, `base_selector=local_variance` | `local_variance` base + 11-feat Ridge retrained on `local_variance` **coarse** 2D dev labels `{0,1,2,3,4}^2`, clip `[0, 4]` |
| `0.55690` (`0.556901`) | `results/phase1_6/harvard_3_extended_kappa_0to8.csv` & `harvard_5_candidate_overall.csv` | `test_qabf_ext_clip4` (`local_variance`) & `cand_qabf` | `local_variance` base + 11-feat Ridge retrained on `local_variance` **extended** 2D dev labels `{0,0.5,...,8}^2`, clip `[0, 4]` (`New_Candidate`) |
| `0.5519` (`0.551933`) | `results/phase1_6/harvard_4_metrics_vs_clean.csv` & `results/phase1/harvard_B_base_selectors.csv` | `qabf`, `method=local_variance + GF-Ridge` | `local_variance` base + **frozen `ifs_alpha0`-trained** paper Ridge (`results/models.json`, NOT retrained on `local_variance`) |
| `0.5569` | `results/phase1_6/harvard_4_metrics_vs_clean.csv` | `qabf`, `method=New_Candidate` | Exact same model/run as `0.556901` (`New_Candidate`), rounded to 4 decimals in the Markdown summary table |

### 1c. Verified Paper Citation Map (`CITATION_MAP.csv`)

| Paper Quantity | Dataset | Value | Source File | Row Filter | Column / JSON Path |
|---|---|---|---|---|---|
| Patel_IFS_fixed (alpha=0.0) Q_AB/F | Harvard CT/MRI | `0.264175` | `results/phase1_6/harvard_4_metrics_vs_clean.csv` | `method=Patel_IFS_fixed` | `qabf` |
| GF-Ridge (IFS coarse) Q_AB/F | Harvard CT/MRI | `0.284739` | `results/phase1_6/harvard_2_retrain_per_base.csv` | `base_selector=ifs_alpha0` | `test_ridge_qabf` |
| GF-Ridge vs Patel diff | Harvard CT/MRI | `0.020564187100336577` | `results/phase1_6/harvard_1_significance.csv` | `comparison=1. GF-Ridge vs Patel fixed (a=0)` | `mean_diff` |
| GF-Ridge vs Patel rel % | Harvard CT/MRI | `7.784305557627731` | `results/phase1_6/harvard_1_significance.csv` | `comparison=1. GF-Ridge vs Patel fixed (a=0)` | `rel_pct` |
| GF-Ridge vs Patel CI lo | Harvard CT/MRI | `0.011894710916034713` | `results/phase1_6/harvard_1_significance.csv` | `comparison=1. GF-Ridge vs Patel fixed (a=0)` | `ci_lo` |
| GF-Ridge vs Patel CI hi | Harvard CT/MRI | `0.028947933274651807` | `results/phase1_6/harvard_1_significance.csv` | `comparison=1. GF-Ridge vs Patel fixed (a=0)` | `ci_hi` |
| GF-Ridge vs Patel Holm p | Harvard CT/MRI | `0.0068359375` | `results/phase1_6/harvard_1_significance.csv` | `comparison=1. GF-Ridge vs Patel fixed (a=0)` | `holm_p` |
| Dev-selected fixed kappa* (IFS) | Harvard CT/MRI | `2.0` | `results/phase1_6/harvard_2_retrain_per_base.csv` | `base_selector=ifs_alpha0` | `dev_selected_fixed_k` |
| Dev-fixed kappa* Q_AB/F (IFS) | Harvard CT/MRI | `0.27522` | `results/phase1_6/harvard_2_retrain_per_base.csv` | `base_selector=ifs_alpha0` | `test_fixed_qabf` |
| local_variance + frozen GF-Ridge Q_AB/F | Harvard CT/MRI | `0.551933` | `results/phase1_6/harvard_4_metrics_vs_clean.csv` | `method=local_variance + GF-Ridge` | `qabf` |
| local_variance + retrained coarse Ridge Q_AB/F | Harvard CT/MRI | `0.557294` | `results/phase1_6/harvard_2_retrain_per_base.csv` | `base_selector=local_variance` | `test_ridge_qabf` |
| local_variance dev-selected fixed k* Q_AB/F | Harvard CT/MRI | `0.55739` | `results/phase1_6/harvard_2_retrain_per_base.csv` | `base_selector=local_variance` | `test_fixed_qabf` |
| New_Candidate Q_AB/F (clean ref) | Harvard CT/MRI | `0.556901` | `results/phase1_6/harvard_5_candidate_overall.csv` | `comparator=GFF_original` | `cand_qabf` |
| New_Candidate NMI (clean ref) | Harvard CT/MRI | `0.329135` | `results/phase1_6/harvard_4_metrics_vs_clean.csv` | `method=New_Candidate` | `nmi` |
| New_Candidate SSIM (clean ref) | Harvard CT/MRI | `0.295273` | `results/phase1_6/harvard_4_metrics_vs_clean.csv` | `method=New_Candidate` | `ssim` |
| New_Candidate VIF (clean ref) | Harvard CT/MRI | `0.146854` | `results/phase1_6/harvard_4_metrics_vs_clean.csv` | `method=New_Candidate` | `vif` |
| GFF_original Q_AB/F (clean ref) | Harvard CT/MRI | `0.444947` | `results/phase1_6/harvard_4_metrics_vs_clean.csv` | `method=GFF_original` | `qabf` |
| GFF_original NMI (clean ref) | Harvard CT/MRI | `0.249388` | `results/phase1_6/harvard_4_metrics_vs_clean.csv` | `method=GFF_original` | `nmi` |
| GFF_original VIF (clean ref) | Harvard CT/MRI | `0.192418` | `results/phase1_6/harvard_4_metrics_vs_clean.csv` | `method=GFF_original` | `vif` |
| New_Candidate - GFF_original diff | Harvard CT/MRI | `0.111954` | `results/phase1_6/harvard_5_candidate_overall.csv` | `comparator=GFF_original` | `delta_qabf` |
| New_Candidate - GFF_original CI lo | Harvard CT/MRI | `0.099856` | `results/phase1_6/harvard_5_candidate_overall.csv` | `comparator=GFF_original` | `ci_qabf_lo` |
| New_Candidate - GFF_original CI hi | Harvard CT/MRI | `0.125516` | `results/phase1_6/harvard_5_candidate_overall.csv` | `comparator=GFF_original` | `ci_qabf_hi` |
| BM3D_blind+Patel Q_AB/F (Phase 1.5) | Harvard CT/MRI | `0.300031` | `results/phase1/harvard_C_baselines.csv` | `method=BM3D_blind+Patel` | `qabf` |
| BM3D_blind+Patel NMI (Phase 1.5) | Harvard CT/MRI | `0.345243` | `results/phase1/harvard_C_baselines.csv` | `method=BM3D_blind+Patel` | `nmi` |
| New_Candidate mean CPU ms (1-thread) | Harvard CT/MRI | `16.188` | `results/phase1_6/timing_single_thread.json` | `JSON path` | `datasets.harvard.end_to_end.New_Candidate (local_variance + ext Ridge).mean_ms` |
| GF-Ridge mean CPU ms (1-thread) | Harvard CT/MRI | `19.622` | `results/phase1_6/timing_single_thread.json` | `JSON path` | `datasets.harvard.end_to_end.GF-Ridge (IFS + 11feat Ridge).mean_ms` |
| GFF_original mean CPU ms (1-thread) | Harvard CT/MRI | `32.089` | `results/phase1_6/timing_single_thread.json` | `JSON path` | `datasets.harvard.end_to_end.GFF_original (Li 2013).mean_ms` |
| BM3D_blind+Patel median CPU ms (Phase 1.5) | Harvard CT/MRI | `5715.8` | `results/phase1/harvard_C_baselines.csv` | `method=BM3D_blind+Patel` | `median_ms` |
| Patel_IFS_fixed (alpha=0.0) Q_AB/F | BraTS T1w/T2w | `0.382428` | `results/phase1_6/brats_4_metrics_vs_clean.csv` | `method=Patel_IFS_fixed` | `qabf` |
| GF-Ridge (IFS coarse) Q_AB/F | BraTS T1w/T2w | `0.425181` | `results/phase1_6/brats_2_retrain_per_base.csv` | `base_selector=ifs_alpha0` | `test_ridge_qabf` |
| GF-Ridge vs Patel diff | BraTS T1w/T2w | `0.04275252722940385` | `results/phase1_6/brats_1_significance.csv` | `comparison=1. GF-Ridge vs Patel fixed (a=0)` | `mean_diff` |
| GF-Ridge vs Patel rel % | BraTS T1w/T2w | `11.17922151476937` | `results/phase1_6/brats_1_significance.csv` | `comparison=1. GF-Ridge vs Patel fixed (a=0)` | `rel_pct` |
| GF-Ridge vs Patel CI lo | BraTS T1w/T2w | `0.03736492720527916` | `results/phase1_6/brats_1_significance.csv` | `comparison=1. GF-Ridge vs Patel fixed (a=0)` | `ci_lo` |
| GF-Ridge vs Patel CI hi | BraTS T1w/T2w | `0.04776182209245258` | `results/phase1_6/brats_1_significance.csv` | `comparison=1. GF-Ridge vs Patel fixed (a=0)` | `ci_hi` |
| GF-Ridge vs Patel Holm p | BraTS T1w/T2w | `0.00927734375` | `results/phase1_6/brats_1_significance.csv` | `comparison=1. GF-Ridge vs Patel fixed (a=0)` | `holm_p` |
| Dev-selected fixed kappa* (IFS) | BraTS T1w/T2w | `4.0` | `results/phase1_6/brats_2_retrain_per_base.csv` | `base_selector=ifs_alpha0` | `dev_selected_fixed_k` |
| Dev-fixed kappa* Q_AB/F (IFS) | BraTS T1w/T2w | `0.419163` | `results/phase1_6/brats_2_retrain_per_base.csv` | `base_selector=ifs_alpha0` | `test_fixed_qabf` |
| local_variance + frozen GF-Ridge Q_AB/F | BraTS T1w/T2w | `0.519403` | `results/phase1_6/brats_4_metrics_vs_clean.csv` | `method=local_variance + GF-Ridge` | `qabf` |
| local_variance + retrained coarse Ridge Q_AB/F | BraTS T1w/T2w | `0.526008` | `results/phase1_6/brats_2_retrain_per_base.csv` | `base_selector=local_variance` | `test_ridge_qabf` |
| local_variance dev-selected fixed k* Q_AB/F | BraTS T1w/T2w | `0.52698` | `results/phase1_6/brats_2_retrain_per_base.csv` | `base_selector=local_variance` | `test_fixed_qabf` |
| New_Candidate Q_AB/F (clean ref) | BraTS T1w/T2w | `0.526948` | `results/phase1_6/brats_5_candidate_overall.csv` | `comparator=GFF_original` | `cand_qabf` |
| New_Candidate NMI (clean ref) | BraTS T1w/T2w | `0.405721` | `results/phase1_6/brats_4_metrics_vs_clean.csv` | `method=New_Candidate` | `nmi` |
| New_Candidate SSIM (clean ref) | BraTS T1w/T2w | `0.221839` | `results/phase1_6/brats_4_metrics_vs_clean.csv` | `method=New_Candidate` | `ssim` |
| New_Candidate VIF (clean ref) | BraTS T1w/T2w | `0.196486` | `results/phase1_6/brats_4_metrics_vs_clean.csv` | `method=New_Candidate` | `vif` |
| GFF_original Q_AB/F (clean ref) | BraTS T1w/T2w | `0.453789` | `results/phase1_6/brats_4_metrics_vs_clean.csv` | `method=GFF_original` | `qabf` |
| GFF_original NMI (clean ref) | BraTS T1w/T2w | `0.317596` | `results/phase1_6/brats_4_metrics_vs_clean.csv` | `method=GFF_original` | `nmi` |
| GFF_original VIF (clean ref) | BraTS T1w/T2w | `0.245918` | `results/phase1_6/brats_4_metrics_vs_clean.csv` | `method=GFF_original` | `vif` |
| New_Candidate - GFF_original diff | BraTS T1w/T2w | `0.073159` | `results/phase1_6/brats_5_candidate_overall.csv` | `comparator=GFF_original` | `delta_qabf` |
| New_Candidate - GFF_original CI lo | BraTS T1w/T2w | `0.064054` | `results/phase1_6/brats_5_candidate_overall.csv` | `comparator=GFF_original` | `ci_qabf_lo` |
| New_Candidate - GFF_original CI hi | BraTS T1w/T2w | `0.083432` | `results/phase1_6/brats_5_candidate_overall.csv` | `comparator=GFF_original` | `ci_qabf_hi` |
| BM3D_blind+Patel Q_AB/F (Phase 1.5) | BraTS T1w/T2w | `0.428947` | `results/phase1/brats_C_baselines.csv` | `method=BM3D_blind+Patel` | `qabf` |
| BM3D_blind+Patel NMI (Phase 1.5) | BraTS T1w/T2w | `0.470051` | `results/phase1/brats_C_baselines.csv` | `method=BM3D_blind+Patel` | `nmi` |
| New_Candidate mean CPU ms (1-thread) | BraTS T1w/T2w | `9.245` | `results/phase1_6/timing_single_thread.json` | `JSON path` | `datasets.brats.end_to_end.New_Candidate (local_variance + ext Ridge).mean_ms` |
| GF-Ridge mean CPU ms (1-thread) | BraTS T1w/T2w | `10.431` | `results/phase1_6/timing_single_thread.json` | `JSON path` | `datasets.brats.end_to_end.GF-Ridge (IFS + 11feat Ridge).mean_ms` |
| GFF_original mean CPU ms (1-thread) | BraTS T1w/T2w | `21.814` | `results/phase1_6/timing_single_thread.json` | `JSON path` | `datasets.brats.end_to_end.GFF_original (Li 2013).mean_ms` |
| BM3D_blind+Patel median CPU ms (Phase 1.5) | BraTS T1w/T2w | `4603.95` | `results/phase1/brats_C_baselines.csv` | `method=BM3D_blind+Patel` | `median_ms` |

### 1d. `gff_saliency_weights` Divide-by-Zero Warning Fix
- Wrapped `w1 / w_sum` and `w2 / w_sum` in `phase1_common.py` (`gff_saliency_weights`) with `with np.errstate(divide="ignore", invalid="ignore"):` while preserving the identical `np.where(w_sum > EPS, ..., 0.5)` fallback.
- Verified with `python -W error::RuntimeWarning`: zero warnings emitted, and SHA-256 hashes before/after on both Harvard `TEST_01` (`7b7420a8d587d87aead683fbe7c7467c1c313df2076be2403010747e72cd6c87`) and synthetic zero-sum edge cases (`cbf9471938ec92c25c703a874fb9a20a0caecfacfcde76a875fe7c33752f1899`) are bit-identical.

---

## Task 2 — $Q^{AB/F}$ vs. $\kappa$ Curves & Per-Case Regret (`fig_task2_q_vs_kappa.{png,pdf}`)

| Dataset | Base Selector | Dev $\kappa^*_{0..8}$ | Mean Regret [0..8] | Median Regret [0..8] | Max Regret [0..8] | Dev $\kappa^*_{0.5..4}$ | Mean Regret [0.5..4] | Mean Case Span [2..8] |
|---|---|---|---|---|---|---|---|---|
| harvard | `ifs_alpha0` | 2.0 | 0.00422 | 0.00099 | 0.02120 | 2.0 | 0.00405 | 0.02453 |
| harvard | `local_variance` | 3.0 | 0.00093 | 0.00006 | 0.00712 | 3.0 | 0.00077 | 0.01961 |
| brats | `ifs_alpha0` | 4.0 | 0.00118 | 0.00028 | 0.00497 | 4.0 | 0.00118 | 0.01857 |
| brats | `local_variance` | 5.0 | 0.00026 | 0.00014 | 0.00091 | 4.0 | 0.00000 | 0.01833 |

**Plain-Language Finding (Task 2):** The $Q(\kappa)$ curves confirm why Ridge adds almost nothing on `local_variance`. With `ifs_alpha0`, individual cases diverge around the peak (Harvard max regret `0.02120`, mean regret `0.00422`; BraTS max regret `0.00497`), leaving meaningful room for per-case $\kappa$ prediction. Once `ifs_alpha0` is replaced by `local_variance`, almost every case follows the same smooth plateau peaking cleanly near $\kappa^*_{\text{dev}}$ (`3.0` Harvard, `4.0`–`5.0` BraTS): **median regret drops 16.5× on Harvard (`0.00099` $\to$ `0.00006`) and 2× on BraTS (`0.00028` $\to$ `0.00014`), with BraTS max regret `0.00091`**. Thus a single fixed dev-tuned $\kappa^*$ achieves nearly the per-case oracle ceiling on `local_variance`, explaining why `New_Candidate`'s adaptive Ridge (`-0.0001` Harvard, `-0.0010` BraTS vs. fixed $\kappa^*$) does not improve over fixed $\kappa^*$ under that base.

---

## Task 3 — Pre-Fusion Lightweight Denoising Robustness
*Executed:* `2026-11-30 15:43:32` (`jobs=6`, total elapsed `2962.2s`, seed base `20261113`, bootstrap seed `771`).

### Harvard CT/MRI — Dev-Selected Pre-Denoiser: `bilat_sr0.06` (`bilateral`, strength `0.06`, gated at $\tau_n=0.015$)

**DEV Sweep (Noisy Conditions vs. Clean Ref — Top & Baseline Rows):**

| Candidate | Dev Chosen? | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|---|
| `no_denoise` |  | 0.5557 | 0.2991 | 0.2152 | 0.5233 | 0.1478 | 0.2045 | 0.1636 | 6.392 |
| `gauss_s0.6` |  | 0.5381 | 0.2778 | 0.2116 | 0.5173 | 0.1389 | 0.1840 | 0.1497 | 6.551 |
| `gauss_s0.9` |  | 0.4873 | 0.2848 | 0.2123 | 0.5241 | 0.1355 | 0.1861 | 0.1357 | 6.411 |
| `gauss_s1.2` |  | 0.4025 | 0.2897 | 0.2071 | 0.5327 | 0.1314 | 0.1919 | 0.1263 | 6.269 |
| `bilat_sr0.06` | **YES** | 0.5485 | 0.3015 | 0.2155 | 0.5265 | 0.1484 | 0.2109 | 0.1690 | 6.219 |
| `bilat_sr0.10` |  | 0.5378 | 0.3065 | 0.2148 | 0.5304 | 0.1492 | 0.2186 | 0.1728 | 6.106 |
| `bilat_sr0.14` |  | 0.5250 | 0.3020 | 0.2117 | 0.5286 | 0.1478 | 0.2135 | 0.1741 | 6.121 |
| `fastnlm_h0.03` |  | 0.5472 | 0.2962 | 0.2134 | 0.5218 | 0.1462 | 0.2071 | 0.1677 | 6.274 |
| `fastnlm_h0.05` |  | 0.5418 | 0.3045 | 0.2110 | 0.5310 | 0.1482 | 0.2247 | 0.1722 | 6.051 |
| `fastnlm_h0.08` |  | 0.5282 | 0.3063 | 0.2105 | 0.5309 | 0.1488 | 0.2245 | 0.1754 | 5.974 |

**Harvard CT/MRI — TEST Noisy Conditions vs. CLEAN Ground Truth `(a, b)`:**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `Denoised+New_Candidate` | 0.5369 | 0.3011 | 0.2230 | 0.5346 | 0.1360 | 0.2060 | 0.1696 | 6.262 |
| `New_Candidate` | 0.5421 | 0.2998 | 0.2231 | 0.5311 | 0.1352 | 0.2003 | 0.1626 | 6.420 |
| `GFF_original` | 0.4169 | 0.2290 | 0.2064 | 0.5293 | 0.1733 | 0.1365 | 0.1489 | 6.916 |
| `Patel_IFS_fixed` | 0.2463 | 0.1967 | 0.1851 | 0.4814 | 0.0980 | 0.1134 | 0.1552 | 6.368 |

**Harvard CT/MRI — TEST Noisy Conditions vs. NOISY Inputs `(an, bn)`:**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `Denoised+New_Candidate` | 0.3875 | 0.2494 | 0.4509 | 0.5284 | 0.1162 | 0.1618 | 0.1696 | 6.262 |
| `New_Candidate` | 0.3918 | 0.2392 | 0.4390 | 0.5296 | 0.1140 | 0.1560 | 0.1626 | 6.420 |
| `GFF_original` | 0.5481 | 0.3469 | 0.5984 | 0.5814 | 0.3249 | 0.2537 | 0.1489 | 6.916 |
| `Patel_IFS_fixed` | 0.3324 | 0.2836 | 0.5541 | 0.5168 | 0.1513 | 0.1273 | 0.1552 | 6.368 |

**Harvard CT/MRI — TEST Clean-Only Condition (`sigma=0`, Degradation Check):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `Denoised+New_Candidate` | 0.6310 | 0.4758 | 0.6563 | 0.5694 | 0.2052 | 0.3216 | 0.1804 | 4.884 |
| `New_Candidate` | 0.6310 | 0.4758 | 0.6563 | 0.5694 | 0.2052 | 0.3216 | 0.1804 | 4.884 |
| `GFF_original` | 0.5852 | 0.3512 | 0.7067 | 0.6319 | 0.2880 | 0.3098 | 0.1031 | 4.807 |
| `Patel_IFS_fixed` | 0.3533 | 0.4195 | 0.7099 | 0.5534 | 0.1778 | 0.2827 | 0.0931 | 4.090 |

**Harvard CT/MRI — Paired Differences (`Denoised+New_Candidate - Comparator`, Key Regimes, Full-Family Holm p across 72 tests):**

| Regime | Comparator | Metric | Diff | 95% Boot CI | Raw p | Holm p (Regime 24) | Holm p (Full 72) |
|---|---|---|---|---|---|---|---|
| Noisy_vs_CleanRef | `New_Candidate` | qabf | -0.00523 | [-0.00879, -0.00100] | 0.006714 | 0.047 | 0.1544 |
| Noisy_vs_CleanRef | `New_Candidate` | nmi | +0.00130 | [-0.00009, +0.00245] | 0.05536 | 0.2768 | 0.9965 |
| Noisy_vs_CleanRef | `New_Candidate` | ssim | -0.00009 | [-0.00177, +0.00160] | 1 | 1 | 1 |
| Noisy_vs_CleanRef | `New_Candidate` | vif | +0.00080 | [-0.00067, +0.00210] | 0.3303 | 0.9908 | 1 |
| Noisy_vs_CleanRef | `GFF_original` | qabf | +0.11996 | [+0.10889, +0.13186] | 6.104e-05 | 0.001465 | 0.004395 |
| Noisy_vs_CleanRef | `GFF_original` | nmi | +0.07207 | [+0.06671, +0.07801] | 6.104e-05 | 0.001465 | 0.004395 |
| Noisy_vs_CleanRef | `GFF_original` | ssim | +0.01653 | [+0.00009, +0.03309] | 0.0946 | 0.3784 | 1 |
| Noisy_vs_CleanRef | `GFF_original` | vif | -0.03733 | [-0.04801, -0.02389] | 0.0008545 | 0.01111 | 0.02734 |
| Noisy_vs_CleanRef | `Patel_IFS_fixed` | qabf | +0.29051 | [+0.25833, +0.33079] | 6.104e-05 | 0.001465 | 0.004395 |
| Noisy_vs_CleanRef | `Patel_IFS_fixed` | nmi | +0.10440 | [+0.09555, +0.11405] | 6.104e-05 | 0.001465 | 0.004395 |
| Noisy_vs_CleanRef | `Patel_IFS_fixed` | ssim | +0.03792 | [+0.01896, +0.05704] | 0.002625 | 0.02625 | 0.07611 |
| Noisy_vs_CleanRef | `Patel_IFS_fixed` | vif | +0.03802 | [+0.01995, +0.05963] | 0.001526 | 0.01678 | 0.04578 |
| Clean_Inputs | `New_Candidate` | qabf | +0.00000 | [+0.00000, +0.00000] | 1 | 1 | 1 |
| Clean_Inputs | `New_Candidate` | nmi | +0.00000 | [+0.00000, +0.00000] | 1 | 1 | 1 |
| Clean_Inputs | `New_Candidate` | ssim | +0.00000 | [+0.00000, +0.00000] | 1 | 1 | 1 |
| Clean_Inputs | `New_Candidate` | vif | +0.00000 | [+0.00000, +0.00000] | 1 | 1 | 1 |
| Clean_Inputs | `GFF_original` | qabf | +0.04575 | [+0.03253, +0.05790] | 0.0001221 | 0.001831 | 0.004761 |
| Clean_Inputs | `GFF_original` | nmi | +0.12463 | [+0.11710, +0.13169] | 6.104e-05 | 0.001465 | 0.004395 |
| Clean_Inputs | `GFF_original` | ssim | -0.05035 | [-0.06096, -0.03930] | 6.104e-05 | 0.001465 | 0.004395 |
| Clean_Inputs | `GFF_original` | vif | -0.08273 | [-0.09831, -0.06644] | 6.104e-05 | 0.001465 | 0.004395 |
| Clean_Inputs | `Patel_IFS_fixed` | qabf | +0.27766 | [+0.23224, +0.33356] | 6.104e-05 | 0.001465 | 0.004395 |
| Clean_Inputs | `Patel_IFS_fixed` | nmi | +0.05631 | [+0.04023, +0.07510] | 6.104e-05 | 0.001465 | 0.004395 |
| Clean_Inputs | `Patel_IFS_fixed` | ssim | -0.05356 | [-0.06941, -0.03701] | 0.0001831 | 0.002563 | 0.006958 |
| Clean_Inputs | `Patel_IFS_fixed` | vif | +0.02739 | [-0.00559, +0.06416] | 0.1514 | 1 | 1 |

### BraTS T1w/T2w — Dev-Selected Pre-Denoiser: `bilat_sr0.06` (`bilateral`, strength `0.06`, gated at $\tau_n=0.015$)

**DEV Sweep (Noisy Conditions vs. Clean Ref — Top & Baseline Rows):**

| Candidate | Dev Chosen? | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|---|
| `no_denoise` |  | 0.5098 | 0.3755 | 0.1214 | 0.6935 | 0.1908 | 0.2604 | 0.0973 | 5.727 |
| `gauss_s0.6` |  | 0.4831 | 0.3467 | 0.1180 | 0.6836 | 0.1826 | 0.2259 | 0.0995 | 5.982 |
| `gauss_s0.9` |  | 0.4627 | 0.3661 | 0.1179 | 0.6929 | 0.1773 | 0.2390 | 0.0896 | 5.742 |
| `gauss_s1.2` |  | 0.4175 | 0.3793 | 0.1157 | 0.7042 | 0.1717 | 0.2583 | 0.0839 | 5.497 |
| `bilat_sr0.06` | **YES** | 0.4963 | 0.3792 | 0.1237 | 0.7024 | 0.1963 | 0.2748 | 0.1023 | 5.556 |
| `bilat_sr0.10` |  | 0.4866 | 0.3825 | 0.1215 | 0.7088 | 0.1985 | 0.2907 | 0.1062 | 5.415 |
| `bilat_sr0.14` |  | 0.4752 | 0.3722 | 0.1196 | 0.7019 | 0.1967 | 0.2762 | 0.1083 | 5.529 |
| `fastnlm_h0.03` |  | 0.4897 | 0.3715 | 0.1229 | 0.6958 | 0.1924 | 0.2635 | 0.1043 | 5.642 |
| `fastnlm_h0.05` |  | 0.4912 | 0.3874 | 0.1227 | 0.7102 | 0.1990 | 0.2983 | 0.1044 | 5.307 |
| `fastnlm_h0.08` |  | 0.4734 | 0.3767 | 0.1195 | 0.7021 | 0.1966 | 0.2919 | 0.1117 | 5.368 |

**BraTS T1w/T2w — TEST Noisy Conditions vs. CLEAN Ground Truth `(a, b)`:**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `Denoised+New_Candidate` | 0.5015 | 0.3778 | 0.1140 | 0.6791 | 0.1909 | 0.2702 | 0.1168 | 5.598 |
| `New_Candidate` | 0.5136 | 0.3729 | 0.1109 | 0.6704 | 0.1833 | 0.2575 | 0.1131 | 5.779 |
| `GFF_original` | 0.4161 | 0.2813 | 0.1280 | 0.6518 | 0.2145 | 0.1644 | 0.1217 | 6.489 |
| `Patel_IFS_fixed` | 0.3558 | 0.2785 | 0.1224 | 0.6448 | 0.1816 | 0.1575 | 0.1329 | 6.077 |

**BraTS T1w/T2w — TEST Noisy Conditions vs. NOISY Inputs `(an, bn)`:**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `Denoised+New_Candidate` | 0.2733 | 0.2853 | 0.4405 | 0.6517 | 0.1230 | 0.1659 | 0.1168 | 5.598 |
| `New_Candidate` | 0.2867 | 0.2714 | 0.4294 | 0.6529 | 0.1180 | 0.1577 | 0.1131 | 5.779 |
| `GFF_original` | 0.5596 | 0.4067 | 0.6306 | 0.7096 | 0.3599 | 0.2942 | 0.1217 | 6.489 |
| `Patel_IFS_fixed` | 0.3889 | 0.3511 | 0.5840 | 0.6971 | 0.2072 | 0.1540 | 0.1329 | 6.077 |

**BraTS T1w/T2w — TEST Clean-Only Condition (`sigma=0`, Degradation Check):**

| Method | Q_AB/F | NMI | SSIM | MS-SSIM | VIF | FMI_grad | SF | Entropy |
|---|---|---|---|---|---|---|---|---|
| `Denoised+New_Candidate` | 0.5939 | 0.5701 | 0.7767 | 0.7261 | 0.2626 | 0.4227 | 0.1216 | 2.918 |
| `New_Candidate` | 0.5939 | 0.5701 | 0.7767 | 0.7261 | 0.2626 | 0.4227 | 0.1216 | 2.918 |
| `GFF_original` | 0.6422 | 0.4988 | 0.8399 | 0.7776 | 0.4032 | 0.4741 | 0.0667 | 2.804 |
| `Patel_IFS_fixed` | 0.5158 | 0.5689 | 0.8422 | 0.7552 | 0.3281 | 0.4552 | 0.0625 | 2.693 |

**BraTS T1w/T2w — Paired Differences (`Denoised+New_Candidate - Comparator`, Key Regimes, Full-Family Holm p across 72 tests):**

| Regime | Comparator | Metric | Diff | 95% Boot CI | Raw p | Holm p (Regime 24) | Holm p (Full 72) |
|---|---|---|---|---|---|---|---|
| Noisy_vs_CleanRef | `New_Candidate` | qabf | -0.01205 | [-0.01477, -0.00943] | 0.0004883 | 0.01172 | 0.03516 |
| Noisy_vs_CleanRef | `New_Candidate` | nmi | +0.00495 | [+0.00331, +0.00651] | 0.0009766 | 0.01172 | 0.03516 |
| Noisy_vs_CleanRef | `New_Candidate` | ssim | +0.00312 | [+0.00218, +0.00381] | 0.0009766 | 0.01172 | 0.03516 |
| Noisy_vs_CleanRef | `New_Candidate` | vif | +0.00762 | [+0.00534, +0.00976] | 0.0009766 | 0.01172 | 0.03516 |
| Noisy_vs_CleanRef | `GFF_original` | qabf | +0.08540 | [+0.07576, +0.09588] | 0.0004883 | 0.01172 | 0.03516 |
| Noisy_vs_CleanRef | `GFF_original` | nmi | +0.09646 | [+0.09208, +0.10136] | 0.0004883 | 0.01172 | 0.03516 |
| Noisy_vs_CleanRef | `GFF_original` | ssim | -0.01405 | [-0.01913, -0.00929] | 0.0004883 | 0.01172 | 0.03516 |
| Noisy_vs_CleanRef | `GFF_original` | vif | -0.02357 | [-0.03163, -0.01480] | 0.001465 | 0.01172 | 0.03516 |
| Noisy_vs_CleanRef | `Patel_IFS_fixed` | qabf | +0.14576 | [+0.12616, +0.16681] | 0.0004883 | 0.01172 | 0.03516 |
| Noisy_vs_CleanRef | `Patel_IFS_fixed` | nmi | +0.09934 | [+0.09219, +0.10712] | 0.0004883 | 0.01172 | 0.03516 |
| Noisy_vs_CleanRef | `Patel_IFS_fixed` | ssim | -0.00837 | [-0.01368, -0.00294] | 0.02686 | 0.08057 | 0.3491 |
| Noisy_vs_CleanRef | `Patel_IFS_fixed` | vif | +0.00931 | [-0.00345, +0.02386] | 0.5693 | 0.5693 | 1 |
| Clean_Inputs | `New_Candidate` | qabf | +0.00000 | [+0.00000, +0.00000] | 1 | 1 | 1 |
| Clean_Inputs | `New_Candidate` | nmi | +0.00000 | [+0.00000, +0.00000] | 1 | 1 | 1 |
| Clean_Inputs | `New_Candidate` | ssim | +0.00000 | [+0.00000, +0.00000] | 1 | 1 | 1 |
| Clean_Inputs | `New_Candidate` | vif | +0.00000 | [+0.00000, +0.00000] | 1 | 1 | 1 |
| Clean_Inputs | `GFF_original` | qabf | -0.04831 | [-0.06238, -0.03342] | 0.0009766 | 0.01562 | 0.03516 |
| Clean_Inputs | `GFF_original` | nmi | +0.07121 | [+0.05648, +0.08418] | 0.0004883 | 0.01172 | 0.03516 |
| Clean_Inputs | `GFF_original` | ssim | -0.06327 | [-0.07587, -0.05175] | 0.0004883 | 0.01172 | 0.03516 |
| Clean_Inputs | `GFF_original` | vif | -0.14065 | [-0.15988, -0.12079] | 0.0004883 | 0.01172 | 0.03516 |
| Clean_Inputs | `Patel_IFS_fixed` | qabf | +0.07805 | [+0.04151, +0.11940] | 0.001465 | 0.02051 | 0.03516 |
| Clean_Inputs | `Patel_IFS_fixed` | nmi | +0.00116 | [-0.01175, +0.01548] | 0.7334 | 1 | 1 |
| Clean_Inputs | `Patel_IFS_fixed` | ssim | -0.06557 | [-0.07714, -0.05529] | 0.0004883 | 0.01172 | 0.03516 |
| Clean_Inputs | `Patel_IFS_fixed` | vif | -0.06552 | [-0.09230, -0.03489] | 0.003418 | 0.0376 | 0.05127 |

### Task 3 Single-Process, Single-Thread End-to-End Timing (`warmups=20`, `repeats=120`)

| Dataset (Shape) | Method | Mean +- Std (ms) | Median (ms) | p10-p90 (ms) |
|---|---|---|---|---|
| Harvard (256x256) | `Patel_IFS_fixed` | 12.88 +- 2.10 | 11.92 | 11.54-15.26 |
| Harvard (256x256) | `GFF_original` | 47.57 +- 6.61 | 48.29 | 38.84-55.66 |
| Harvard (256x256) | `New_Candidate` | 21.86 +- 3.51 | 22.49 | 16.99-26.07 |
| Harvard (256x256) | `Denoised(bilat_sr0.06)+New_Candidate` | 145.57 +- 30.04 | 144.32 | 113.12-170.67 |
| Harvard (256x256) | `Denoiser_Only(bilat_sr0.06_2imgs)` | 89.94 +- 16.60 | 89.38 | 69.02-109.42 |
| Brats (240x240) | `Patel_IFS_fixed` | 10.08 +- 2.60 | 9.60 | 7.22-13.04 |
| Brats (240x240) | `GFF_original` | 31.56 +- 5.65 | 31.39 | 24.47-38.26 |
| Brats (240x240) | `New_Candidate` | 14.26 +- 3.20 | 13.65 | 10.61-19.07 |
| Brats (240x240) | `Denoised(bilat_sr0.06)+New_Candidate` | 138.69 +- 50.27 | 132.81 | 73.69-205.06 |
| Brats (240x240) | `Denoiser_Only(bilat_sr0.06_2imgs)` | 109.45 +- 40.66 | 102.08 | 70.05-149.21 |

### Plain-Language Conclusion (Task 3)
- **Harvard (`bilat_sr0.06`):** On noisy inputs (vs clean sources), pre-denoising changes `New_Candidate` by $\Delta Q = -0.00523$ (`[-0.00879, -0.00100]`, full Holm $p=0.1544$) and $\Delta \text{VIF} = +0.00080$; relative to `GFF_original`, the VIF gap is `-0.03733` (`[-0.04801, -0.02389]`). On clean inputs, $\Delta Q = +0.00000$ (`[+0.00000, +0.00000]`).
- **BraTS (`bilat_sr0.06`):** On noisy inputs (vs clean sources), pre-denoising changes `New_Candidate` by $\Delta Q = -0.01205$ (`[-0.01477, -0.00943]`, full Holm $p=0.03516$) and $\Delta \text{VIF} = +0.00762$; relative to `GFF_original`, the VIF gap is `-0.02357` (`[-0.03163, -0.01480]`). On clean inputs, $\Delta Q = +0.00000$ (`[+0.00000, +0.00000]`).
