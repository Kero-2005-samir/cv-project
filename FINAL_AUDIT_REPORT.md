# Final Code Cleanup & Reproducibility Audit Report (`GF-Ridge`)

## 1. Executive Summary & Scientific Integrity Lock

This audit cleaned, repaired, unified, and verified the `GF-Ridge` codebase and Phase 1–4C reproduction pipeline without altering any frozen scientific artifact:

- **Selected Model:** `A5_B2_GF_Ridge` (`configs/frozen_final_model.json`)
- **Frozen Configuration SHA256:** `a04c6a3ff838808e9afe46bdf8cf1ab88c7526935041466fbd6a4de8686d146a` (unchanged; verified on disk and against embedded constants)
- **Locked Phase 2/3B/4C Protocol ID:** `62b96cae62e65bbc03691e97f417987182d23ee4232972c3a7ba185bc46261db`
- **Preserved Splits & Seeds:** `20261113` (internal), `20261201` (external), `771` (10,000-resample paired bootstrap CI); `IXI` (`n = 35`), `CT–MRI` (`n = 35`), `BraTS` (`12 dev / 12 expl / 16 confirmatory`), `Harvard` (`50 dev / 15 expl`).
- **Curated Experimental Results:** All `475` non-empty files under `results/` remain untouched/verified across Phases 1.9–4C (including `results/patient_scores/GF-Ridge_GFF_NMI_Diagnostic.csv`).

---

## 2. Issues Found & Fixed

| # | Area | Finding Before Audit | Fix Applied |
|---|---|---|---|
| 1 | Phase 4C code & tests missing | `experiments/phase4c_bias_validation/` contained only `README.md`; no Python implementation or unit tests existed in repo | Implemented full standalone [`experiments/phase4c_bias_validation/phase4c_bias.py`](experiments/phase4c_bias_validation/phase4c_bias.py) (no placeholders) and [`tests/test_phase4c_bias.py`](tests/test_phase4c_bias.py) grounded in the `11,760`-row Phase 4C exports |
| 2 | Broken Phase 3B import | `experiments/phase3b_dl_benchmark/phase3b_core.py` failed on import with `ModuleNotFoundError: No module named 'phase3b_adapters'` | Migrated imports cleanly to `src.baselines.deep_learning`, `src.evaluation`, and repo-relative resolution; `phase3b_core.py --help` and unit import now succeed cleanly |
| 3 | Broken Phase 4A runner & hardcoded paths | `experiments/phase4a_extended_ablation/run_brats4a.py` executed top-level on import (failing `--help`), depended on `submission_review/`, `brats_input/`, and external `GF-Ridge_Phase4A_Kaggle_Fixed.ipynb` via `exec(...)` | Refactored into modular functions + `argparse` CLI (`--help`, `--verify-results`, `--smoke`, `--data-dir`), `src.*` imports, and repo-relative paths |
| 4 | Phase 2 Colab `/content/` paths & missing CLIs | `phase2_data.py` defaulted `work_dir` / `out_dir` to `/content/...` and lacked `__main__`; `phase2_core.verify_frozen_config_matches_disk()` looked only in legacy `results/phase1_9/`; neither had CLI `--help` | Replaced `/content/` defaults with `data/_scratch` and `data/`, updated frozen config lookup fallback to `configs/frozen_final_model.json`, and added `--help` CLIs (`phase2_core.py`, `phase2_data.py`) |
| 5 | Phase 4B rigid CLI coupling | `phase4b_failure_analysis.py` required `--code` pointing to external bundle dirs and only accepted raw `.zip` archives | Made `--code` optional (`None` default using `src.*`), added curated `results/patient_scores/` directory support alongside zip archives, and added `--verify-results` |
| 6 | Incomplete CLI & PYTHONPATH coverage | `scripts/run_experiments.py` omitted `phase2`, `phase2_data`, `phase3b`, `phase4c_bias`, and needed repo root on `PYTHONPATH` | Exposed all `10` experiment targets in `ARCHIVE_PHASE_SCRIPTS`, stripped optional `--` separator cleanly, and added standalone repo/sibling guards in `phase1_9`, `phase3a`, `phase3c` |
| 7 | `requirements.txt` missing `pandas` / GPU split | `pandas` (required by Phase 4A/4B/4C) was omitted; GPU/DL libraries were mixed into base `requirements.txt` | Added `pandas>=2.0.0` alongside `nibabel>=5.0.0` in core CPU [`requirements.txt`](requirements.txt) and separated optional DL/CUDA stack into [`requirements-gpu.txt`](requirements-gpu.txt) |
| 8 | Repository hygiene & docs | Repo lacked `.gitignore`, `REPRODUCIBILITY.md`, `CHANGELOG.md`, and READMEs in Phase 1 / 1.9 / 2 / 3C dirs; loose audit & V7 manuscript/diagnostic assets placed at repo root alongside old drafts (`V5_Editorial`, `Adaptive Detail-Aware...pdf`, `paper.zip`, `paper/__pycache__`, duplicate `diagrams_unified`); `paper/references.bib` missing V5 `#26`/`#27` and some DOIs/`#10` pages | Added [`.gitignore`](.gitignore), [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md), [`CHANGELOG.md`](CHANGELOG.md), and phase READMEs; organized audits into [`paper/audits/`](paper/audits/), V7 manuscript/cover letter into [`paper/`](paper/), `GF-Ridge_GFF_NMI_Diagnostic.csv` into [`results/patient_scores/`](results/patient_scores/), and `audit_gff_phase4c.py` into [`experiments/phase4c_bias_validation/`](experiments/phase4c_bias_validation/); removed old paper drafts/duplicate `diagrams_unified/`/`paper.zip`/`__pycache__/`; synchronized [`paper/references.bib`](paper/references.bib) DOIs + `#10` (`20811--20824`) + `Buades2005NLM` & `Tan2026CTMRI` |

---

## 3. Verified Numerical Parity & Artifact Integrity

Observed command verification results after final edits:

1. **Frozen Model & Numerical Parity (`src/` vs. Legacy Archival Code):**
   - `phase2_core.py --check-frozen --verify-parity`:
     - `disk_file_checked: true` (`configs/frozen_final_model.json`)
     - `sha256: a04c6a3ff838808e9afe46bdf8cf1ab88c7526935041466fbd6a4de8686d146a`
     - `harvard`: `max_diff_a4 = 0.0`, `max_diff_a5 = 0.0` (`EXACT_PARITY`)
     - `brats`: `max_diff_a4 = 0.0`, `max_diff_a5 = 0.0` (`EXACT_PARITY`)
   - `test_src_vs_archival_numerical_parity`: `src.fusion.GFRidgeModel`, `src.baselines.{PatelOriginalRunner, GFFOriginalRunner}`, `phase2_core`, `phase1_9_final_ablation.AblationRunner`, and `src.evaluation.compute_all_metrics` match within `< 1e-12` across all `8` metrics.

2. **Phase 4A Confirmatory & External Verification (`run_brats4a.py --verify-results`):**
   - `brats_methods = 8`, `external_rows = 16`
   - `brats_max_archive_diff = 4.952919177014792e-07` (`< 1e-6` vs. rounded Phase 1.9 table)
   - `external_max_archive_diff = 8.881784197001252e-16` (`< 1e-12`)

3. **Phase 4B Failure & Edge-Decomposition Verification (`phase4b_failure_analysis.py --verify-results`):**
   - `failure_summary_rows = 18`, `max_failure_stat_diff = 5.551115123125783e-17`
   - `slice_diagnostics_rows = 258` (`86` subjects x `3` slices), `max_edge_decomposition_residual = 2.220446049250313e-16`
   - `figure_count = 6` PNG panels verified under `results/figures/phase4b/`

4. **Phase 4C Full 14-Comparator Bias Verification (`phase4c_bias.py --verify-results`):**
   - `per_slice_rows = 11,760` (`35` IXI x `3` asym + `35` CT–MRI x `5` asym, `3` slices/subject, `14` comparators)
   - `dl_checkpoints_verified = 4` (`IFCNN_MAX`, `SwinFusion_Med`, `CDDFuse_MIF`, `EMMA` SHA1/byte sizes match `src.baselines.deep_learning`)
   - Re-aggregation from `phase4c_target_nmi_per_slice.csv`:
     - `max_diff_target_patient_condition = 0.0`
     - `max_diff_target_patient = 0.0`
     - `max_diff_target_condition_summary = 3.122502256758253e-17`
     - `max_diff_noisy_bias_full`: `ixi = 5.551115123125783e-17`, `ct_mri = 2.7755575615628914e-17`
     - `max_diff_pair_nmi_shift_vs_per_slice`: `ixi = 2.371958790145512e-08`, `ct_mri = 4.586801637812554e-08`
   - `phase4c_archive_nmi_parity.csv` (`28` rows): `non_emma_max = 2.7755575615628914e-16`, `emma_max = 3.268915907645581e-06` (`EMMA` CUDA/float32 archival vs. recomputed tolerance).
   - `audit_gff_phase4c.py --verify-results`: `PASS` (`840` asymmetric slice-condition rows, `max_archive_diff = 1.1102230246251565e-16`, near-unity `GFF` count = `322`: `208` IXI + `114` CT–MRI).

---

## 4. Test & Verification Summary

| Check | Result | Scope & Notes |
|---|---|---|
| AST parse (`71` `.py` files under `src/`, `scripts/`, `experiments/`, `tests/`) | **PASS** | `71/71` parsed cleanly (`audit_gff_phase4c.py` migrated to repo-relative paths) |
| `python -B -m unittest discover -s tests -v` | **27 passed, 1 skipped** (`28` total) | Skipped: `test_ifcnn_architecture_cpu_forward_smoke` (`PyTorch is not installed in local environment`); includes `test_v5_numerical_audit_sources_and_status` (`368/368` `PASS` rows & `30/30` sources) and `test_v7_assets_reference_index_and_gff_diagnostic` (`36` V7 refs & `840` GFF diagnostic rows) |
| `python -B scripts/verify_results.py` | **PASS** | `475` non-empty curated artifacts verified; configs, disjoint manifests, and Phases 1.9–4C consistent |
| `python -B experiments/phase4c_bias_validation/audit_gff_phase4c.py --verify-results` | **PASS** | `840` GFF diagnostic rows match Phase 4C archive within `1.11e-16` |
| `python -B scripts/download_datasets.py --verify-manifests` | **PASS** | All `9` manifest/split files readable (`35` IXI, `35` CT–MRI, disjoint BraTS splits) |
| CLI `--help` + `check-frozen` suite (`16` invocations in `test_cli_help_commands_without_datasets`) | **16/16 PASS** | Runs cleanly offline without local imaging datasets (`--help` verified on `scripts/*.py` and Phase 1.9–4C scripts incl. `audit_gff_phase4c.py` & `phase4c_gff_audit`) |
| Phase 4C smoke run (`phase4c_bias.py --smoke`) | **PASS** | `90` synthetic slice records (`10` classical comparators x `3` asym conditions x `3` slices) validated & aggregated |

---

## 5. Remaining Issues & Honest Limitations

1. **Missing Original Phase 4C Kaggle Notebook:** No executed Phase 4C `.ipynb` notebook exists anywhere in the source project archives (`phase4_source_zips/`). Per scientific integrity rules, no synthetic executed notebook was fabricated; instead, [`experiments/phase4c_bias_validation/phase4c_bias.py`](experiments/phase4c_bias_validation/phase4c_bias.py) restores full code, validation, and tests for the authoritative Phase 4C CSV/JSON exports.
2. **PyTorch / CUDA Optional Stack Absent Locally:** In this local Windows CPU environment (`numpy 2.5.5`, `scipy 1.18.1`, `pandas 3.1.1`, `nibabel 5.5.0`, `scikit-learn 1.9.1`, `matplotlib 3.11.2`, `pillow 13.0.0`), `torch`, `SimpleITK`, `timm`, `einops`, `kornia`, and `opencv-python-headless` are not installed. Consequently, `test_ifcnn_architecture_cpu_forward_smoke` was skipped, and live DL inference cannot run without installing `requirements-gpu.txt` and fetching upstream checkpoints.
3. **External Clinical Datasets & Pretrained Weights Excluded by Policy:** Raw neuroimaging volumes (`.nii.gz`, `.npz`) and third-party network weights (`.pth`) are excluded per dataset/upstream licenses (`data/README.md`). Historical Colab/Kaggle notebooks under `notebooks/` retain their original cloud `/content/` / `/kaggle/` paths verbatim as archival execution logs.
4. **Upstream Unavailable Comparator:** `CGCN-Fusion (2025)` (`doi:10.1016/j.compeleceng.2025.110359`) remains excluded due to absence of an official public repository or weights (`results/tables/phase3b_unavailable_models.json`).
5. **Known Methodological Non-Superiority (Disclosed in Results/Docs):** `A5_B2_GF_Ridge` leads `Q_AB/F` overall on IXI and CT–MRI, whereas `SwinFusion_Med` leads overall `SSIM`, `NLM_GFF` leads IXI `VIF`/`MS-SSIM`, `EMMA` leads CT–MRI `VIF`/`MS-SSIM`, and clean `IXI` (`0%` noise) `Q_AB/F` is led by `GFF`/`NLM_GFF`/`CDDFuse_MIF`.
6. **V6 Manuscript & Foundational Citations Pending Text Revision:** `paper/audits/GF-Ridge_Scientific_Audit.md` and `paper/audits/GF-Ridge_Citation_Audit.md` outline V6 text revisions, browser-side DOI click-through signoff, and foundational attribution entries (`He et al. 2013`, `Hoerl & Kennard 1970`, `Atanassov 1986`, `Donoho & Johnstone 1994`, metric/test originals) to synchronize after V6 manuscript prose updates.
