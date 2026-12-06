# Changelog (`GF-Ridge`)

All notable repository engineering cleanups and reproducibility additions are recorded here. No frozen model parameters, splits, random seeds, noise protocols, metrics, or verified CSV/JSON experimental outcomes were altered.

## [Final Reproducibility & Code Cleanup Audit]

### Added
- **Restored Phase 4C implementation (`experiments/phase4c_bias_validation/phase4c_bias.py`)**:
  - Implements `determine_noisier_modality`, `get_asymmetric_conditions`, `compute_slice_nmi_bias`, `validate_bias_checkpoint`, `aggregate_phase4c_tables`, `verify_dl_checkpoint_verifications`, `verify_phase4c_artifacts`, `run_classical_bias_smoke`, and `run_local_classical_cohort`.
  - Verifies exact `< 1e-12` re-aggregation across all `11,760` slice records (`35` IXI + `35` CT–MRI, `14` comparators) and `4` DL checkpoint digests (`IFCNN_MAX`, `SwinFusion_Med`, `CDDFuse_MIF`, `EMMA`).
- **Expanded unit, CLI, and parity tests**:
  - [`tests/test_phase4c_bias.py`](tests/test_phase4c_bias.py): Asymmetric noisier-modality detection (including CT compound physics), source-specific vs. pair-average NMI shift distinction, stale/incomplete checkpoint rejection, full `11,760`-row Phase 4C artifact parity, and 10-comparator classical smoke run.
  - [`tests/test_cli_and_parity.py`](tests/test_cli_and_parity.py): Numerical parity (`< 1e-12`) between refactored `src/` modules and legacy `phase1_9_final_ablation.py` / `phase2_core.py`, `phase3b_core` importability, Phase 4A/4B verification, and `--help` execution across all CLI scripts without datasets.
- **Documentation & Hygiene**:
  - Added [`.gitignore`](.gitignore), [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md), [`FINAL_AUDIT_REPORT.md`](FINAL_AUDIT_REPORT.md), and [`requirements-gpu.txt`](requirements-gpu.txt).
  - Organized V5-to-V6 audit files into [`paper/audits/`](paper/audits/) (`GF-Ridge_Scientific_Audit.md`, `GF-Ridge_Citation_Audit.md`, `GF-Ridge_V5_Numerical_Audit.csv`), synchronized [`paper/references.bib`](paper/references.bib) DOIs and `Zhu2019PhaseCongruency` page range (`20811--20824`) + added `Buades2005NLM` and `Tan2026CTMRI`, and added automated validation of all `368` numerical audit rows / `30` source paths in [`tests/test_reproducibility.py`](tests/test_reproducibility.py).
  - Placed V7 author-review assets and Phase 4C GFF diagnostic outputs into proper repository directories: [`paper/GF-Ridge_Manuscript_V7_Author_Review.{docx,pdf}`](paper/), [`paper/GF-Ridge_Cover_Letter_Draft.docx`](paper/GF-Ridge_Cover_Letter_Draft.docx), [`paper/audits/GF-Ridge_V7_Submission_Readiness.md`](paper/audits/GF-Ridge_V7_Submission_Readiness.md), [`paper/audits/GF-Ridge_Reference_Index.csv`](paper/audits/GF-Ridge_Reference_Index.csv), [`results/patient_scores/GF-Ridge_GFF_NMI_Diagnostic.csv`](results/patient_scores/GF-Ridge_GFF_NMI_Diagnostic.csv), and [`experiments/phase4c_bias_validation/audit_gff_phase4c.py`](experiments/phase4c_bias_validation/audit_gff_phase4c.py) (updated to repo-relative paths + `--verify-results` + `phase4c_gff_audit` CLI entry).
  - Removed superseded paper drafts (`Adaptive Detail-Aware Intuitionistic Fuzzy Multimodal Brain Image Fusion (1).pdf`, `GF-Ridge_Manuscript_V5_Editorial.{docx,pdf}`), duplicate `paper/diagrams_unified/`, `paper/__pycache__/`, and backup `paper.zip` so only the latest V7 manuscript package remains under [`paper/`](paper/).

### Fixed
- **Broken `phase3b_adapters` import in `experiments/phase3b_dl_benchmark/phase3b_core.py`**: replaced legacy `from phase3b_adapters import ...` with `from src.baselines.deep_learning import ...` and clean `src.evaluation` imports.
- **Broken Phase 4A runner (`experiments/phase4a_extended_ablation/run_brats4a.py`)**: removed hardcoded `submission_review/`, `brats_input/`, and `GF-Ridge_Phase4A_Kaggle_Fixed.ipynb` paths + `exec(...)` notebook dependency; refactored into modular standalone script with `--help`, `--verify-results`, `--smoke`, and `--data-dir` CLI options.
- **Hardcoded paths & missing CLI support in Phase 2 (`phase2_core.py`, `phase2_data.py`)**: replaced `/content/...` defaults in `phase2_data.py` with repository-relative `data/_scratch` and `data/`, updated `phase2_core.verify_frozen_config_matches_disk()` default fallback to `configs/frozen_final_model.json`, and added CLI `--help` entry points to both scripts.
- **Phase 4B flexibility (`experiments/phase4b_failure_analysis/phase4b_failure_analysis.py`)**: migrated to `src.*` imports so `--code` is optional, supported reading curated `results/patient_scores/` tables directly alongside archive zips, and added `--verify-results`.
- **Standalone execution imports**: added clean repository-root path guards to `phase1_9_final_ablation.py`, `phase3a.py`, `phase3c_analysis.py`, and exposed all phases (`phase1_ablation`, `phase1_9`, `phase2`, `phase2_data`, `phase3a`, `phase3b`, `phase3c`, `phase4a_brats`, `phase4b`, `phase4c_bias`) in [`scripts/run_experiments.py`](scripts/run_experiments.py).
- **Dependencies (`requirements.txt`)**: added `pandas>=2.0.0`, kept `nibabel>=5.0.0`, and separated optional GPU comparator packages into [`requirements-gpu.txt`](requirements-gpu.txt).
