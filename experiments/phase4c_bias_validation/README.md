# Phase 4C: Bias Validation & Source-Specific NMI Shift

Complete audit of source-specific and pair-average NMI noise-association shifts across all `14` Phase 3B comparators on `IXI` (`n = 35`, `3` asymmetric conditions) and `CT–MRI` (`n = 35`, `5` asymmetric conditions), resolving the blank `mean_direct_noise_shift_delta_nmi` and `std_direct_noise_shift_delta_nmi` fields in `phase3b_{ixi,ct_mri}_noisy_bias.csv`.

## Implementation (`phase4c_bias.py`)

[`phase4c_bias.py`](phase4c_bias.py) provides:
- `determine_noisier_modality` / `get_asymmetric_conditions` — identifies the disproportionately noisier modality (`modA` vs `modB`) across Rician (`10%` vs `2%`, `2%` vs `10%`), Gaussian (`10%` vs `2%`), and CT compound physics (`ct_lowdose_mri_2pct`, `ct_ultralow_mri_2pct`) conditions while excluding symmetric and clean conditions.
- `compute_slice_nmi_bias` — computes exact source-specific `noise_shift_delta = NMI(F, I_noisy_target) - NMI(F, I_clean_target)` alongside `pair_nmi_shift = pair_nmi_noisy - pair_nmi_clean`.
- `validate_bias_checkpoint` — validates `protocol_id`, `frozen_model_sha256`, complete method x asymmetric-condition x slice coverage, and finiteness (rejecting incomplete or stale checkpoints).
- `aggregate_phase4c_tables` & `verify_phase4c_artifacts` — re-aggregates all `11,760` slice records (`results/patient_scores/phase4c_target_nmi_per_slice.csv`) through the slice -> patient-condition -> patient -> cohort (`std(..., ddof=1)`) hierarchy and checks exact parity against every exported table in `results/`.
- CLI execution:
  - `python experiments/phase4c_bias_validation/phase4c_bias.py --verify-results`
  - `python experiments/phase4c_bias_validation/phase4c_bias.py --smoke`
  - `python experiments/phase4c_bias_validation/phase4c_bias.py --data-dir data/ --out-dir results/phase4c_local_run` (recomputes classical comparators locally if `.npz` scans are acquired)
  - `python experiments/phase4c_bias_validation/audit_gff_phase4c.py --verify-results` (audits `results/patient_scores/GF-Ridge_GFF_NMI_Diagnostic.csv` for near-unity `GFF` source copying across `840` asymmetric slice-condition instances)

## Post-Hoc GFF Source-Copy Diagnostic (`audit_gff_phase4c.py`)

[`audit_gff_phase4c.py`](audit_gff_phase4c.py) investigates near-unity `GFF_original` target NMI (`> 0.999999` on `208/315` IXI and `114/525` CT–MRI asymmetric records) across all `840` asymmetric slice-condition instances, recording pixel-level equality fraction, foreground `GFF` base/detail target weights, and foreground-only NMI shifts for `GFF_original` vs. `A5_B2_GF_Ridge` in [`../../results/patient_scores/GF-Ridge_GFF_NMI_Diagnostic.csv`](../../results/patient_scores/GF-Ridge_GFF_NMI_Diagnostic.csv).

> **Notebook Availability Note:** The original Kaggle Phase 4C execution `.ipynb` notebook was not preserved in the exported source archives (`results/` contains all 14 exported CSV/JSON Phase 4C outputs). All Phase 4C metrics, validation logic, and aggregation paths are implemented cleanly in [`phase4c_bias.py`](phase4c_bias.py) and tested in [`../../tests/test_phase4c_bias.py`](../../tests/test_phase4c_bias.py).

## Authoritative Artifacts (`../../results/`)
- Per-slice source-specific & pair-average NMI records (`11,760` rows): [`phase4c_target_nmi_per_slice.csv`](../../results/patient_scores/phase4c_target_nmi_per_slice.csv)
- Patient & patient-condition records: [`phase4c_target_nmi_patient.csv`](../../results/patient_scores/phase4c_target_nmi_patient.csv), [`phase4c_target_nmi_patient_condition.csv`](../../results/patient_scores/phase4c_target_nmi_patient_condition.csv), [`phase4c_all14_pair_nmi_patient.csv`](../../results/patient_scores/phase4c_all14_pair_nmi_patient.csv), [`phase4c_all14_pair_nmi_patient_condition.csv`](../../results/patient_scores/phase4c_all14_pair_nmi_patient_condition.csv)
- Cohort & condition summaries: [`phase4c_ixi_noisy_bias_full.csv`](../../results/tables/phase4c_ixi_noisy_bias_full.csv), [`phase4c_ct_mri_noisy_bias_full.csv`](../../results/tables/phase4c_ct_mri_noisy_bias_full.csv), [`phase4c_target_nmi_condition_summary.csv`](../../results/tables/phase4c_target_nmi_condition_summary.csv), [`phase4c_ixi_pair_nmi_shift.csv`](../../results/tables/phase4c_ixi_pair_nmi_shift.csv), [`phase4c_ct_mri_pair_nmi_shift.csv`](../../results/tables/phase4c_ct_mri_pair_nmi_shift.csv), [`phase4c_all14_pair_nmi_condition_summary.csv`](../../results/tables/phase4c_all14_pair_nmi_condition_summary.csv)
- Verification & provenance: [`phase4c_archive_nmi_parity.csv`](../../results/tables/phase4c_archive_nmi_parity.csv), [`phase4c_dl_checkpoint_verifications.json`](../../results/tables/phase4c_dl_checkpoint_verifications.json), [`phase4c_run_summary.json`](../../results/reports/phase4c_run_summary.json)
