# GF-Ridge Experiments Archive

This directory organizes the chronological experimental runner scripts and protocols for **Phases 1 through 4C** without altering the frozen `A5_B2_GF_Ridge` parameters (`SHA256 = a04c6a3ff838808e9afe46bdf8cf1ab88c7526935041466fbd6a4de8686d146a`). Modular, reusable package code lives in [`../src/`](../src/).

## Phase Structure

| Folder | Phase | Scope & Datasets | Key Entry Points |
|---|---|---|---|
| [`phase1_model_development/`](phase1_model_development/) | Phases 1 – 1.8 | Baseline Patel (2025) audit, ridge regression formulation, MAD noise gating, base selector sweep (`Harvard`, `BraTS` dev/test) | `experiment.py`, `phase1_5_run.py`, `phase1_6_run.py`, `phase1_8_noise_aware_base.py`, `phase1_ablations.py` |
| [`phase1_9_ablation_confirmatory/`](phase1_9_ablation_confirmatory/) | Phase 1.9 | Full `A0`–`A5` & `B1`–`B5` component ablation ladder, sensitivity sweeps, confirmatory locked `BraTS` test (`n=16` conf. / `40` split), model freezing | `phase1_9_final_ablation.py` |
| [`phase2_external_validation/`](phase2_external_validation/) | Phase 2 | Zero-shot external validation on `IXI` T1/T2 MRI (`n=35`) and `Zenodo 17486320` Head CT–MRI (`n=35`) across 12/14 noise conditions | `phase2_core.py`, `phase2_data.py` |
| [`phase3a_denoising_controls/`](phase3a_denoising_controls/) | Phase 3A | Post-hoc denoise-then-fuse controls (`Bilateral_Patel`, `Bilateral_GFF`, `NLM_Patel`, `NLM_GFF`) locked to Phase 2 protocol | `phase3a.py`, `phase3a_external_controls.ipynb` |
| [`phase3b_dl_benchmark/`](phase3b_dl_benchmark/) | Phase 3B | External deep learning benchmark (`IFCNN_MAX`, `SwinFusion_Med`, `CDDFuse_MIF`, `EMMA`) unified to 14 comparators across 70 subjects | `phase3b_core.py` |
| [`phase3c_roi_and_timing/`](phase3c_roi_and_timing/) | Phase 3C | Illustrative ROI error/difference montages (`median`, `lowest`, `clean` lowest cases) and single-thread `256x256` CPU timing audit | `phase3c_analysis.py` |
| [`phase4a_extended_ablation/`](phase4a_extended_ablation/) | Phase 4A | Post-hoc extended ablation (`A1`–`A5` + `A4_gamma0`) and gate diagnostics across `BraTS` confirmatory (`n=16`), `IXI` (`n=35`), and `CT–MRI` (`n=35`) | `run_brats4a.py`, [`../../notebooks/extended_ablation.ipynb`](../../notebooks/extended_ablation.ipynb) |
| [`phase4b_failure_analysis/`](phase4b_failure_analysis/) | Phase 4B | Descriptive failure and exact `B2` weight-switching edge gradient decomposition across all `86` subjects (`258` unperturbed slices) | `phase4b_failure_analysis.py` |
| [`phase4c_bias_validation/`](phase4c_bias_validation/) | Phase 4C | Full 14-comparator source-specific & pair-average NMI noise-shift bias validation across `70` external subjects (`11,760` slice records) + post-hoc GFF source-copy diagnostic (`840` asymmetric slices) | `phase4c_bias.py`, `audit_gff_phase4c.py`, [`README.md`](phase4c_bias_validation/README.md) |

## Execution Notes

- Unified CLI entrypoint:
  - `python scripts/run_experiments.py check-frozen`
  - `python scripts/run_experiments.py run-phase <phase> -- --help`
  - Available `<phase>` names: `phase1_ablation`, `phase1_9`, `phase2`, `phase2_data`, `phase3a`, `phase3b`, `phase3c`, `phase4a_brats`, `phase4b`, `phase4c_bias`, `phase4c_gff_audit`.
- Standalone verification without raw clinical imaging scans:
  - `python experiments/phase2_external_validation/phase2_core.py --check-frozen --verify-parity`
  - `python experiments/phase4a_extended_ablation/run_brats4a.py --verify-results`
  - `python experiments/phase4b_failure_analysis/phase4b_failure_analysis.py --verify-results`
  - `python experiments/phase4c_bias_validation/phase4c_bias.py --verify-results`
  - `python experiments/phase4c_bias_validation/audit_gff_phase4c.py --verify-results`
- Pre-computed raw imaging volumes (`.nii.gz` / `.npz`) and third-party neural network weights (`.pth`) are excluded per [`../data/README.md`](../data/README.md).
