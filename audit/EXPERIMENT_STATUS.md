# NA-SGF Experimental Status & Missing Control Resolution Report

## Scope & Frozen Algorithm Policy
Per the pre-submission audit rules, the final **NA-SGF** configuration (`N2_q25_tau0.015` + `S2_r2_eps1e-3` + fixed-$\kappa$ `A4`, SHA-locked in `configs/frozen_final_model.json` and `results/clean_gate_exp/frozen_clean_gate_config.json`) remained **strictly frozen** with zero hyperparameter tuning or model modification.

---

## Status Summary of All 4 Reviewer Follow-Up Items

| # | Requested Follow-Up | Status | Verified Artifact / Evidence | Key Outcome |
|---|---|---|---|---|
| 1 | Validation on **unexamined external clinical patients** (not BraTS test, IXI, Harvard, or existing CT-MRI) | **NOT AVAILABLE LOCALLY** | Verified disk inventory across `..\..\Fuzzy_Fusion_Linear_Regression_Project\` (`0` unexamined NIfTI/CT-MRI subjects on disk) | Logged honestly as **PENDING / NOT AVAILABLE** (see Execution Plan below). Manuscript explicitly reframed so all claims reflect frozen development -> subject-disjoint test without claiming independent post-refinement prospective replication. |
| 2 | Missing factorial cell: **`A4 + Hard WTA + N2` (`A4_Hard_NewGate`)** across BraTS ($n=16$), IXI ($n=35$), CT-MRI ($n=35$) | **COMPLETED** | `results/paper_assets/reviewer_followups/summary_metrics.csv` | Completes the $2\times 2$ factorial ($\{\text{Hard}, S_2\} \times \{N_0, N_2\}$). `N2` alone lifts IXI clean gate accuracy (`QAB/F = 0.5978`) while suffering severe hard-switching SSIM loss (`0.1837` BraTS, `0.2742` IXI, `0.3397` CT-MRI); adding `S2` yields $+0.0242$ to $+0.0755$ SSIM and $+0.0311$ to $+0.0394$ VIF. |
| 3 | Matched-gate classical control: **`N2 + NLM + GFF` (`N2_NLM_GFF`)** on external IXI ($n=35$) and CT-MRI ($n=35$) | **COMPLETED** | `results/paper_assets/reviewer_followups/summary_metrics.csv`, `runtime_followups.csv` | Equalizes gating between `NLM + GFF` ($N_0 \to N_2$) and `NLM + SwinFusion-Med` ($N_2$). Matches clean `GFF` (`0.6652 QAB/F` IXI) while NA-SGF maintains strong overall $Q_{AB/F}$ lead (`0.5205` vs `0.4756` IXI; `0.5278` vs `0.4396` CT-MRI) at $12.6\times$ lower latency (`36.38 ms` vs `459.80 ms`). |
| 4 | **Subject-level 95% bootstrap CIs & paired Wilcoxon $p$-values** for switch-boundary jumps and noisy-source weights (`n=16/35/35`) | **COMPLETED** | `results/paper_assets/reviewer_followups/subject_level_jump_weight_cis.csv` | Unanimous boundary-jump reduction across all $86/86$ test subjects (`W=0`: BraTS $p = 3.05\times 10^{-5}$; IXI & CT-MRI $p = 5.82\times 10^{-11}$). Tight subject-level CIs confirm significant noisy-source suppression (`0.278 [0.272, 0.284]` CT-MRI vs `0.325` hard, `0.597` raw LV). |

---

## Exact Verified Follow-Up Results (`results/paper_assets/reviewer_followups/`)

### 1. Completed Factorial & Matched-Gate Metrics
- **`A4_Hard_NewGate` (`A4 + Hard + N2`, Overall Mixture):**
  - BraTS Test ($n=16$): $Q_{AB/F} = 0.5258$, $\text{SSIM} = 0.1837$, $\text{MS-SSIM} = 0.7108$, $\text{VIF} = 0.2105$, $\text{NMI} = 0.4145$
  - IXI ($n=35$): $Q_{AB/F} = 0.5266$, $\text{SSIM} = 0.2742$, $\text{MS-SSIM} = 0.7247$, $\text{VIF} = 0.2058$, $\text{NMI} = 0.3802$
  - CT-MRI ($n=35$): $Q_{AB/F} = 0.5583$, $\text{SSIM} = 0.3397$, $\text{MS-SSIM} = 0.5852$, $\text{VIF} = 0.1580$, $\text{NMI} = 0.3643$
  - Single-thread CPU latency ($256\times 256$): $36.24\text{ ms}$ ($27.6\text{ fps}$, median $34.22\text{ ms}$)
- **`N2_NLM_GFF` (`N2 + NLM + GFF`, External Cohorts):**
  - IXI Overall ($n=35$): $Q_{AB/F} = 0.4756$, $\text{SSIM} = 0.2887$, $\text{MS-SSIM} = 0.7462$, $\text{VIF} = 0.2358$, $\text{NMI} = 0.3429$ (Clean IXI: $0.6652$, $0.7961$, $0.7662$, $0.4265$, $0.5426$)
  - CT-MRI Overall ($n=35$): $Q_{AB/F} = 0.4396$, $\text{SSIM} = 0.3509$, $\text{MS-SSIM} = 0.6074$, $\text{VIF} = 0.1950$, $\text{NMI} = 0.3192$ (Clean CT-MRI: $0.5974$, $0.6874$, $0.6299$, $0.3396$, $0.4305$)
  - Single-thread CPU latency ($256\times 256$): $459.80\text{ ms}$ ($2.2\text{ fps}$, median $424.32\text{ ms}$)

### 2. Subject-Level Boundary Jump & Noisy-Weight Bootstrap 95% CIs (10,000 Resamples, Seed 771)
- **BraTS ($n=16$):** Base jump $0.3499\ [0.3129, 0.3886] \to 0.0407\ [0.0371, 0.0445]$, paired $\Delta = -0.3093\ [-0.3449, -0.2754]$, $p = 3.05\times 10^{-5}$; Fused $\Delta = -0.2997\ [-0.3362, -0.2654]$, $p = 3.05\times 10^{-5}$; Asymmetric noisy weight: $0.401\ [0.394, 0.407]$.
- **IXI ($n=35$):** Base jump $0.2294\ [0.2179, 0.2397] \to 0.0357\ [0.0346, 0.0369]$, paired $\Delta = -0.1937\ [-0.2034, -0.1829]$, $p = 5.82\times 10^{-11}$; Fused $\Delta = -0.1736\ [-0.1831, -0.1632]$, $p = 5.82\times 10^{-11}$; Asymmetric noisy weight: $0.369\ [0.364, 0.374]$.
- **CT-MRI ($n=35$):** Base jump $0.3695\ [0.3555, 0.3835] \to 0.0544\ [0.0517, 0.0572]$, paired $\Delta = -0.3151\ [-0.3268, -0.3034]$, $p = 5.82\times 10^{-11}$; Fused $\Delta = -0.2974\ [-0.3088, -0.2859]$, $p = 5.82\times 10^{-11}$; Asymmetric noisy weight: $0.278\ [0.272, 0.284]$.

---

## Execution Plan for Item #1 (Unexamined External Prospective Cohort)
1. **Acquire additional untouched paired scans** beyond the $35$ already included in `data/manifests/ixi_manifest.json` (e.g., held-out IXI HH/Guys IDs) and `data/manifests/ct_mri_manifest.json` (or an independent clinical neuroimaging repository such as OASIS-3 / SynthRAD2023 brain CT-MRI with ethical clearance).
2. **Apply locked preprocessing identically:** Canonical LPS orientation, SimpleITK 3D Mattes MI rigid registration (32 bins, 60 iterations, shrink `4/2/1`), CT window `[-100, 300]` HU, MRI 99.5th-percentile normalization, $256\times 256$ center pad, foreground Dice $\ge 0.75$ (IXI) / $\ge 0.70$ (CT-MRI).
3. **Run frozen inference one time** using `configs/frozen_final_model.json` and `results/clean_gate_exp/frozen_clean_gate_config.json` without retuning $\tau=0.015$, $q=25\%$, $r_b=2$, $\varepsilon_b=10^{-3}$, $\gamma$, or $\kappa_{\mathrm{fix}}$.
