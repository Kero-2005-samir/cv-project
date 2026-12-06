# NA-SGF Q1 Scientific Pre-Submission Audit Report

## 1. Executive Summary & Scope
This scientific audit evaluates the finalized **NA-SGF** (`A4_Soft_NewGate`: $N_2\ q{=}25\%, \tau{=}0.015$ low-gradient Immerkær $3\times 3$ Laplacian MAD gate + $S_2\ r_b{=}2, \varepsilon_b{=}10^{-3}$ edge-aligned guided soft base weights + $A_4$ training-free excess-noise-gated self-guided detail filter) across development, disjoint confirmatory testing, external multi-site MRI and CT-MRI cohorts, deep-learning comparators, computational efficiency, and statistical inference.

---

## 2. Methodological & Algorithmic Soundness
- **Frozen Model Integrity:** Final hyperparameters remain strictly fixed (`configs/frozen_final_model.json`, `results/clean_gate_exp/frozen_clean_gate_config.json`) without tuning on BraTS confirmatory ($n=16$), IXI ($n=35$), or external CT-MRI ($n=35$).
- **Exact Source-Order Symmetry:** Formula symmetry $w_1' = (W_2 + 10^{-8}) / (W_1 + W_2 + 2\cdot 10^{-8}) = 1 - w_1$ guarantees $F(I_1, I_2) \equiv F(I_2, I_1)$ down to floating-point roundoff ($\max |F(I_1,I_2)-F(I_2,I_1)| = 3.33 \times 10^{-16} < 10^{-6}$).
- **Root-Cause Physical Modeling:**
  1. $S_2$ soft weights eliminate $\Delta w_1 (\bar{B}_1 - \bar{B}_2)$ binary switching steps (cutting mean base jumps $-84.4\%$ to $-88.4\%$, all $p \le 3.05\times 10^{-5}$, $86/86$ subjects) while tightening noisy-source down-weighting under asymmetric noise.
  2. $N_2$ decouples cortical sulcus texture from flat parenchyma ($\le Q_{25}(|\nabla B_i|)$), cutting clean IXI T1 triggering from $94.3\%$ ($N_0$) to $4.8\%$ while retaining $100.0\%$ sensitivity at $\ge 2\%$ simulated corruption.
  3. Principled ablation rejection of learned Ridge (`A5_Soft_NewGate`): demonstrates $+0.0056$ in-domain BraTS gain at the cost of $-0.0074\ Q_{AB/F}$, $-0.0102\ \text{SSIM}$, $-0.0152\ \text{MS-SSIM}$, $-0.0078\ \text{VIF}$, and $-0.0197\ \text{NMI}$ on external IXI because active-filter triggering collapses to $66.7\%$ under unseen $15\%$ Rician noise.
- **Completed Factorial & Matched-Gate Controls:**
  - `A4_Hard_NewGate` ($N_2+\text{Hard}+A_4$, added via `run_reviewer_followups.py`) isolates $N_2$ vs. $S_2$, confirming $N_2$ alone leaves hard-switching SSIM depressed ($0.1837$ BraTS, $0.2742$ IXI, $0.3397$ CT-MRI) while adding $S_2$ yields $+0.0242$ to $+0.0755$ SSIM and $+0.0311$ to $+0.0394$ VIF.
  - `N2_NLM_GFF` (matched-gate `N2 + NLM + GFF`) equalizes gating with `NLM + SwinFusion-Med` ($N_2$), confirming NA-SGF retains a clear $Q_{AB/F}$ lead ($0.5205$ vs. $0.4756$ IXI; $0.5278$ vs. $0.4396$ CT-MRI) at $12.6\times$ lower latency.

---

## 3. Identified Scientific Risks & Mandatory Manuscript Mitigations

| Audit Area | Risk / Subtlety Identified | Resolution Applied in Revised Manuscript |
|---|---|---|
| **Post-Hoc Cohort Reuse Caveat** | NA-SGF's $S_2$ and $N_2$ components were designed after diagnosing failure modes (`94.3%` $N_0$ clean gate, binary switch seams, Ridge OOD collapse) observed on prior evaluations using the same BraTS/IXI/CT-MRI test benchmarks (all tuning itself remained strictly on dev BraTS $n=12$ and Harvard $n=50$). | Explicitly disclosed in Limitations that confirmatory testing after diagnosing earlier GF-Ridge bottlenecks used the same external cohorts, and an unexamined prospective external clinical validation cohort is **NOT AVAILABLE** locally and left as future work. |
| **Gating Mismatch on Historical Baselines** | Legacy `Bilateral + GFF` and `NLM + GFF` used $N_0$, whereas `NLM + SwinFusion-Med` used $N_2$. | Explicitly disclosed in Discussion & Appendix B **and** resolved empirically by adding matched-gate `N2 + NLM + GFF` (`QAB/F = 0.4756` IXI, `0.4396` CT-MRI) to Tables 5 & 7. |
| **Simulated vs. Clinical Noise** | Even compound low-dose CT simulations (`clip(Poisson(I·I0)/I0 + η)`) operate in normalized 2D image space rather than projection-domain CT sinograms or unperturbed real clinical scanner artifacts. | Explicitly qualified throughout Abstract, Methods, Results, and Limitations as "simulated Rician/Gaussian and image-domain Poisson-Gaussian corruption." |
| **Harvard Slice-Level Exploratory Scope** | Public Harvard Whole Brain Atlas CT-MRI pairs lack canonical patient IDs. | Clearly labeled Harvard development ($n=50$ slices) as exploratory slice-level tuning only, contrasted with strictly subject-disjoint test cohorts ($16+35+35=86$ subjects). |
| **Patel et al. ($A_0$) Comparator Provenance** | No official author codebase exists; our implementation evaluates $\alpha=0$ from equations in [3]. | Strictly anchored all headline statistical/superiority claims to GFF, NLM+GFF ($N_0/N_2$), SwinFusion-Med, NLM+SwinFusion-Med, and internal GF-Ridge (`A5` hard / `A4` hard+$N_2$). |
| **Accuracy vs. SSIM Trade-off** | Under strong overall noise mixtures, GPU `NLM + SwinFusion-Med` attains higher overall SSIM/MS-SSIM on IXI (`0.4541`/`0.7660`) and CT-MRI (`0.4779`/`0.6356`), and clean `GFF` leads clean IXI $Q_{AB/F}$ (`0.6653` vs. `0.6033`). | Disclosed transparently in Results and Discussion as a clear accuracy-latency Pareto trade-off ($36.38\text{ ms}$ single-thread CPU vs. $1.39$–$1.43\text{ s}$ CPU+T4 GPU). |

---

## 4. Overall Scientific Verdict
**APPROVED FOR Q1 SUBMISSION** once synchronized with the updated Tables 2, 3, 5, 7 (integrating Task 5 follow-up controls and subject-level jump/weight CIs), repaired citation URLs (`audit/CITATION_AUDIT.md`), and five natively editable Word figures (`paper/figures/editable_word/`).
