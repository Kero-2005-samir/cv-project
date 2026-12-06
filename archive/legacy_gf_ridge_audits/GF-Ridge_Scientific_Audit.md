# GF-Ridge — Scientific audit of V5 before V6

Date: 3 December 2026. Scope: GF-Ridge_Manuscript_V5_Editorial.docx, reorganized GF-Ridge.rar, and the original verified Phase 4A–4C outputs. This is a revision plan, not a replacement manuscript or a new experimental run.

## Verdict

The primary numerical evidence is internally consistent. The project supports a limited but scientifically useful claim about edge preservation and noise-associated source selection under simulated degradation; it does not establish universal fusion superiority, superiority over all recent methods, or clinical utility. Major manuscript revision is needed because the V5 narrative predates Phase 4 and understates or omits the completed diagnostic experiments. A fresh code audit remains necessary after the repository cleanup; the supplied refactoring had unresolved execution paths and missing Phase 4C code.

## Numerical verification

`GF-Ridge_V5_Numerical_Audit.csv` records 368 individual numerical comparisons with archive paths, all matching at printed precision (allowing the rounding of archived source tables). Supplemental assertions confirmed the Table 3 Dice ranges, Table 9 paired confidence intervals, win/loss/tie counts, signed-rank statistic and effective sample size, Table 12 mean/SD/percentile values and Table 13 latency/device values. Table 1 is a qualitative method specification. This is a table-level consistency check, not independent clinical validation, not proof of raw acquisition accuracy, and not a GPU rerun. The audit code is supplied separately for traceability.

| V5 table | Evidence and decision |
|---|---|
| 1 | A0–A5 descriptions match the frozen ablation runner; use Patel-derived, not original. |
| 2 | Frozen domain parameters, development Q and R² agree with configs/frozen_final_model.json. |
| 3 | Included/excluded counts, dice range, and 105 slices/cohort agree with external manifests. |
| 4–5 | Phase 1.9 ablation and original 16-subject BraTS confirmatory table agree; fill A2/A3 gaps from Phase 4A and distinguish later post-hoc diagnostics. |
| 6–8 | Phase 2 overall and noise-regime metrics agree. Keep clean and noisy reference distinctions. |
| 9 | Original 32-test Phase 2 Holm family and paired statistics agree. Do not substitute p-values from the expanded 14-method benchmark without relabeling the family. |
| 10 | Subgroup counts and scores reproduced from manifests and patient-level exports. Descriptive only. |
| 11 | Original asymmetric base-weight results agree. A4 and A5 share the same base weights. |
| 12 | Phase 2 single-pair CPU timings match archived summary. Add multi-case Phase 3C timing as separate evidence. |
| 13 | All tested outlined metrics and benchmark timings agree with Phase 3B. Include or explicitly identify all methods, including the float32 precision control. Separate device-specific latency from CPU-vs-GPU fairness claims. |
| A1 | All 66 rounded coefficients/means/scales match frozen model. Retain full-precision JSON and canonical hash. |

## Critical V6 revisions

### 1. Central contribution and abstract

Frame the contribution as an independently evaluated noise-aware two-scale fusion design and controlled component study. The largest sequential gain varies across datasets; the adaptive Ridge is a modest refinement, not the main source of improvement. Avoid presenting a new learning algorithm or a new theory of guided filtering. On IXI and CT-MRI overall clean-source Q_AB/F is 0.524062 and 0.562660. GFF is 0.459584 and 0.418504; strongest DL comparator SwinFusion is 0.474411 and 0.486204. SwinFusion has stronger SSIM. Abstract and conclusion should delimit the tested simulated-noise mixture and avoid clinical claims.

### 2. Include the full Phase 4A ablation

| Variant | BraTS follow-up (16) | IXI (35) | CT-MRI (35) |
|---|---:|---:|---:|
| A1 | 0.448598 | 0.444962 | 0.488199 |
| A2 | 0.448504 | 0.442035 | 0.488803 |
| A3 | 0.517093 | 0.506465 | 0.560268 |
| A4 | 0.527505 | 0.520296 | 0.561439 |
| A5 | 0.534822 | 0.524062 | 0.562660 |

All Q_AB/F values are clean-source and averaged across conditions at subject level. Source: results/tables/phase4a_brats_overall_summary.csv and phase4a_external_overall_summary.csv. Guided-filter increment A3−A2 is +0.068589, +0.064429, +0.071465, respectively. A5−A4 is +0.007318, +0.003766, +0.001221; Phase 4A Holm p is 0.001099, 2.0955e-9, 1.1588e-6 respectively. These are distinct from Phase 1.9/2/3B adjusted p-values because the hypothesis families differ. Do not present the follow-up on previously inspected BraTS subjects as new independent confirmation. B2's A2−A1 Q gain is negligible or negative in these cohorts; its reduction of noisy-source preference is the mechanistic result. The gamma-zero control does not improve Q universally: A4−gamma0 is negative and nonsignificant on IXI, positive on CT-MRI and BraTS. Report paired intervals and corrected p from phase4a_*_paired_statistics.csv.

### 3. Replace obsolete limitations with actual gate results

V5 Discussion currently says external A2/A3 are missing and gate activation requires investigation. Both are now evaluated. On images with no added synthetic noise, activation is 94.29% IXI T1, 5.71% IXI T2, 0% CT, 58.10% external MRI, 45.83% BraTS T1, 10.42% BraTS T2. These values are not false-positive rates: acquired images may contain both true noise and anatomy-driven responses. On CT-MRI unperturbed acquisitions A4−A2 Q=-0.00556 (Holm p=8.94e-8); on IXI +0.00883; on BraTS -0.00462 (Holm p=0.8203). SSIM and VIF trade-offs are important. Sources: phase4a_*_gate_summary.csv and *_clean_filter_effect.csv.

### 4. Include Phase 4B failure analysis

Under all conditions, A5 exceeds GFF in 86/86 subjects across the three evaluated cohorts. For unperturbed images the corresponding wins are 2/16 BraTS, 0/35 IXI, and 33/35 CT-MRI. Mean differences: -0.058699, -0.061885, +0.042468. Foreground adjacent-pixel switch fractions are 9.89%, 11.19%, 7.16%; mean absolute base jumps at switch edges are 0.34993, 0.22938, 0.36950 versus 0.02904, 0.04309, 0.03927 at other foreground edges. This supplies an exact algebraic switching contribution, not independent proof of clinical artifacts. Keep the worst cases IXI034, BRATS_199, and vestibular-schwannoma__sub-09 in the qualitative section/supplement. Explicitly state the deterministic case-selection rule, full foreground analysis of 258 paired slices, and that maps are shared by A4/A5. Sources: phase4b_failure_summary.csv, phase4b_source_map_cohort_summary.csv, phase4b_map_reproduction_parity.csv, results/figures/phase4b/.

### 5. Include Phase 4C without causal overstatement

Source-specific NMI shift = NMI(F, noisy target input) − NMI(F, original target source). It is an association contrast, not a direct noise-power or noise-transfer measurement. Lower is less relative association with the corrupted target, but could also result from structural loss. It is distinct from pair-average NMI shift and from the base-weight measure. Report all 14 variants as descriptive results (13 distinct methods and one precision control), 70 subjects, 840 asymmetric slice instances, 11,760 records. Do not attach significance claims unless separately tested with a specified family. A5's mean target shift is −0.131257 IXI / −0.099466 CT-MRI, GFF +0.724779 / +0.456557, A4 −0.113540 / −0.084107, EMMA −0.019046 / −0.055719. The full official Phase 4C run and archive parity are verified, maximum discrepancy 3.268916e-6 (EMMA), other methods at machine precision. Sources: phase4c_{ixi,ct_mri}_noisy_bias_full.csv, phase4c_archive_nmi_parity.csv, phase4c_run_summary.json. Keep the original Phase 3B archived scores; reference Phase 4C for corrected source-specific values.

### 6. Methods, statistics and limitations

- Use original He et al. for the guided-filter mathematics; Li et al. for the GFF comparator. Cite Hoerl–Kennard for Ridge and Atanassov for IFS. Cite original metric and statistical methods; see citation audit.
- Specify NMI formula (2MI/(H1+H2), 64 bins), clipping behavior, local gradient proxy FMI_grad, pixel-domain VIFP and implementation-specific MS-SSIM downsampling; do not claim the Sobel-NMI proxy is an exact reimplementation of published FMI. Entropy and SF are descriptive because noise may inflate them.
- Specify primary Q_AB/F and the distinct Holm families (Phase 2: 32 contrasts, Phase 3B: 78 tests per cohort, six confirmatory metrics vs 13 alternatives including precision control, Phase 4A: 36 overall pairwise metric tests plus separately corrected clean-only contrasts). Historical 72/40 internal test families remain distinct. Avoid calling post-hoc external extensions independently confirmatory. All inference is at case/patient level, not individual slices or noise realizations.
- The internal Harvard exploratory split does not establish patient independence, a limitation rather than a test cohort claim. Distinguish domain-specific frozen models, synthetic corruptions, contrast normalization, lack of true fused reference, restricted three-slice sampling, limited scanner/pathology diversity, lack of radiologist or segmentation validation, and missing noise-adapted DL baselines.
- Rician simulation is unclipped prior to fusion (Gaussian/compound CT are clipped). The noise proxy is not an acquisition-estimated sigma. Do not call 2%/10% a clinical dose. Use the exact implemented parameters and avoid claiming optimization of the whole fused image.
- CPU vs GPU timing is device-specific. Include Phase 3C multi-case CPU timings separately, with hardware and sample count. Never claim an all-platform speedup from different devices.
- Replace outdated references to missing A2/A3, missing source-map evidence, and missing bias results. Keep U2Fusion/CGCN/STFO-Diff as literature only; do not imply any were benchmarked. Avoid treating absence of an available checkpoint as a categorical claim that no code exists; state what could not be verified at experiment time.

### 7. Figure and submission evidence

The V5 embedded images do not have byte-identical PNG hashes to the organized figures directory; this alone is not evidence of alteration or fabrication since rendering/resizing can change bytes. Build a figure-provenance manifest in V6 listing each caption, source dataset/method/condition, script, numerical CSV and generated asset. For architecture diagrams specify author-created/code-generated. For external images check original license and attribution before redistribution. Use Phase 4A component plot, Phase 4B deterministic failure panels, Phase 4C descriptive bias chart. Keep complete tables in supplementary material to avoid overcrowding.

Before submission confirm author order, corresponding-author name and consent, affiliations, CRediT contributions, funding, conflicts, data/code availability and journal AI-use policy. No claim that a repository is public or anonymous until it exists and the journal allows the chosen review mechanism. Do not publish copyrighted articles or restricted dataset assets. No Turnitin or external AI review has been run as part of this audit. No journal has been selected.

## Decision

Proceed to V6 after code-cleanup verification and citation reconciliation; no new experiment is mandatory for the scoped methodological claim. A Q1 acceptance is not assured. If a clinical claim is desired, separate task-level and/or blinded clinical validation is necessary. The audit does not replace human authorship and approval.
