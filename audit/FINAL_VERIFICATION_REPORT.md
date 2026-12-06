# NA-SGF Final Q1 Pre-Submission Verification Report

## Verdict
**READY FOR Q1 SUBMISSION** — All synchronized manuscript formats (`.tex`, `.pdf`, `.docx`), 35 cited references, 5 natively editable Word figure documents (`.docx`) plus vector (`.pdf`/`.svg`) and 300 DPI raster (`.png`) exports, frozen model configurations, reviewer follow-up controls, and reproducibility checks passed post-edit verification without modifying the finalized `NA-SGF` (`A4_Soft_NewGate`: `N2_q25_tau0.015` + `S2_r2_eps1e-3` + fixed-$\kappa$ `A4`) algorithm or historical experimental outputs.

---

## 1. Automated Verification Summary (Post-Final Edit)

| Check / Suite | Command / Method | Result | Scope & Explicit Qualifications |
|---|---|---|---|
| **Python Unit, Symmetry & Asset Suite** | `python -m unittest discover -s tests -v` | **28 tests: 27 ok, 1 skipped** (`OK (skipped=1)`, exit `0`, `52.754s`) | Covers ablation ladder, baselines & adapters, CLI parity, fusion symmetry/stability (`NA-SGF`), all 8 metrics, Phase 4C bias audit, preprocessing, cohort disjointness, SHA256 frozen configs, V5 archival CSV integrity, and `paper/` NA-SGF assets. Skipped `test_ifcnn_architecture_cpu_forward_smoke` (`PyTorch is not installed in local environment`). |
| **Core Reproducibility & SHA Verifier** | `python scripts/verify_results.py` | **PASS** (exit `0`) | Verified `configs/` SHA256 (`a04c6a3ff838808e9afe46bdf8cf1ab88c7526935041466fbd6a4de8686d146a`), cohort disjoint splits, MRI & CT–MRI symmetry/stability, and `730` non-empty curated result artifacts across Phases 1.9–4C. |
| **Numerical Validation Cross-Check** | `validate_numbers.py` | **0 discrepancies** (exit `0`) | Checked `62` inline prose scalar claims (`0` discrepancies), `820` cells across Tables 2, 4, and paired overall/clean inference tables (`0` errors), and `NLM + SwinFusion-Med` CSV parity (`0` errors). |
| **Citation & Bibliography Audit** | Crossref, Zenodo API, & live HTTP checks (`audit/CITATION_AUDIT.md`) | **35/35 verified** (`0` uncited/orphan) | Removed 2 uncited keys; repaired broken JSTOR DOI `10.2307/4615733` (`Holm1979Sequential`) to `https://www.jstor.org/stable/4615733` (`HTTP 200`) and broken Harvard URL (`Johnson1999WholeBrainAtlas`) to `https://www.med.harvard.edu/aanlib/` (`HTTP 200`); verified IXI (`HTTP 200`) and Zenodo `10.5281/zenodo.17486320`. |
| **LaTeX Compilation (`paper/`)** | Tectonic `0.17.0` on `paper/NA-SGF_Final_Manuscript.tex` | **PASS** (`26` pages, `0` errors) | Compiled PDF (`5,418,438` bytes) visually inspected across pages 1–26; confirmed vector figures `Fig1`–`Fig5`, Tables 1–7, Appendix Tables A.1, A.2, B.1, and References [1]–[35]. |
| **Synchronized Word DOCX Verification** | Microsoft Word COM open & PDF export on `paper/NA-SGF_Final_Manuscript.docx` | **PASS** (`41` pages, `10` tables, `2,586,520` bytes) | Synced via `paper/submission/sync_docx_from_verified.py` (preserving `<w:pPr>` column alignment on inserted `A4-Hard-NewGate` and `NLM (N2) + GFF` rows and repaired URLs [25]/[35]); visually verified rendered tables (pages 1–41). |
| **Editable Word Figures (`Fig1`–`Fig5`)** | Word COM export & visual PDF inspection | **PASS** (all 5 `.docx` valid & verified) | Native editable DrawingML flowchart (`Fig1`), embedded Excel/Word column & scatter charts (`Fig2`, `Fig4`), individually replaceable image panels + native page-anchored ROI overlays & Excel profile charts (`Fig3`, `Fig5`). |

---

## 2. Deliverables Inventory

### Synchronized Q1 Manuscript Package (`paper/`)
- [`paper/NA-SGF_Final_Manuscript.tex`](../paper/NA-SGF_Final_Manuscript.tex) (`71,549` bytes) & [`paper/references.bib`](../paper/references.bib) (`12,223` bytes)
- [`paper/NA-SGF_Final_Manuscript.pdf`](../paper/NA-SGF_Final_Manuscript.pdf) (`5,418,438` bytes, 26 pages)
- [`paper/NA-SGF_Final_Manuscript.docx`](../paper/NA-SGF_Final_Manuscript.docx) (`2,586,520` bytes, 41 pages, 10 tables)
- [`paper/README.md`](../paper/README.md), [`paper/submission/sync_docx_from_verified.py`](../paper/submission/sync_docx_from_verified.py), [`paper/supplementary_material/SUPPLEMENTARY_TABLES.md`](../paper/supplementary_material/SUPPLEMENTARY_TABLES.md)

### Natively Editable Figures & Reproducibility Package (`paper/figures/`)
- [`paper/figures/editable_word/Fig1_NA_SGF_Architecture.docx`](../paper/figures/editable_word/Fig1_NA_SGF_Architecture.docx) (`45,402` bytes)
- [`paper/figures/editable_word/Fig2_Component_Attribution.docx`](../paper/figures/editable_word/Fig2_Component_Attribution.docx) (`55,478` bytes)
- [`paper/figures/editable_word/Fig3_Weight_Maps_and_Switch_Jumps.docx`](../paper/figures/editable_word/Fig3_Weight_Maps_and_Switch_Jumps.docx) (`250,961` bytes)
- [`paper/figures/editable_word/Fig4_Clean_Gate_Separation.docx`](../paper/figures/editable_word/Fig4_Clean_Gate_Separation.docx) (`61,092` bytes)
- [`paper/figures/editable_word/Fig5_Qualitative_Comparison.docx`](../paper/figures/editable_word/Fig5_Qualitative_Comparison.docx) (`569,326` bytes)
- Vector renders (`.pdf`, `.svg`) in `paper/figures/vector/`, 300 DPI renders in `paper/figures/png/`, raw plotting CSVs & individual image tiles in `paper/figures/source_data/`, generation scripts in `paper/figures/generation_scripts/`, and full documentation in [`paper/figures/FIGURE_PROVENANCE.md`](../paper/figures/FIGURE_PROVENANCE.md).

### Audit Reports (`audit/`)
- [`audit/SCIENTIFIC_AUDIT.md`](SCIENTIFIC_AUDIT.md) — Methodological soundness, symmetry proof, Ridge overfitting ablation, and explicit limitations/caveats
- [`audit/EXPERIMENT_STATUS.md`](EXPERIMENT_STATUS.md) — Completed controls (`A4_Hard_NewGate`, `N2_NLM_GFF`, subject-level jump/weight 95% CIs) & unexamined external clinical validation status
- [`audit/NUMERICAL_VALIDATION_REPORT.md`](NUMERICAL_VALIDATION_REPORT.md) — Programmatic prose & table numerical verification matrix
- [`audit/CITATION_AUDIT.md`](CITATION_AUDIT.md) — Full 35-entry DOI/URL verification & fixes
- [`audit/CLEANUP_REPORT.md`](CLEANUP_REPORT.md) — Archive-first deduplication inventory (`archive/`, `0` permanent deletions)
- [`audit/FINAL_VERIFICATION_REPORT.md`](FINAL_VERIFICATION_REPORT.md) — This final verification ledger

---

## 3. Explicit Scientific Honesty & Remaining External Gap
- **Unexamined External Clinical Cohort (`NOT AVAILABLE locally`):** Disk inspection confirmed `0` unexamined raw neuroimaging volumes locally outside the frozen BraTS ($12+16$), Harvard ($50$ slices), IXI ($35$), and CT–MRI ($35$) cohorts. Accordingly, all manuscript claims accurately reflect frozen development-to-test validation with simulated image-space noise corruptions, explicitly noting both post-hoc cohort reuse after diagnosing GF-Ridge bottlenecks and the need for independent prospective clinical scanner evaluation as future work (`audit/EXPERIMENT_STATUS.md`).
