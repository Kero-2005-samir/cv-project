# NA-SGF Project Cleanup & Archive Report

## Policy & Guarantee
Per Task 7 strict preservation rules:
- **Zero permanent deletions** were performed; every superseded draft, legacy audit file, and exact SHA256 duplicate was moved safely into a recoverable directory tree under `archive/`.
- **Zero frozen implementation, checkpoint manifest, preprocessed manifest, or primary experimental result CSV/JSON files were modified or removed.**
- **`manuscript_q1/`** remains preserved alongside the clean journal submission package under `paper/`.

---

## Inventory of Safely Archived Files (`archive/`)

| Original Path | Recoverable Archive Path | Reason / Proof | Status |
|---|---|---|---|
| `paper/NA-SGF_Final_Manuscript.docx` (pre-audit upload) | `archive/manuscript_pre_audit/NA-SGF_Final_Manuscript_pre_audit.docx` | Backup copy prior to synchronizing Task 5 controls (`A4_Hard_NewGate`, `N2+NLM+GFF`, jump/weight CIs), fixed references, and updated tables/prose | Preserved in `archive/` |
| `results/paper_assets/nlm_swinfusion/` (6 files) | `archive/duplicates/nlm_swinfusion_dup/` | Exact byte-for-byte duplicate (`SHA256` verified identical across all 6 files) of canonical `results/paper_assets/nlm_swinfusion_out/` | Archived |
| `results/nlm_swinfusion_results.zip` | `archive/duplicates/nlm_swinfusion_results.zip` | Kaggle output bundle already extracted into canonical `results/paper_assets/nlm_swinfusion_out/` | Archived |
| `paper/audits/*` (6 files) | `archive/legacy_gf_ridge_audits/*` | Legacy V5–V7 pre-revision GF-Ridge audit trail superseded by finalized NA-SGF reports in `audit/` (`GF-Ridge_V5_Numerical_Audit.csv`, etc. kept intact here) | Archived |
| `paper/reviewer_response.md` | `archive/legacy_gf_ridge_audits/reviewer_response_phases1_to_4c.md` | Historical Phase 1–4C table index superseded by `audit/EXPERIMENT_STATUS.md` | Archived |
| `paper/GF-Ridge_Cover_Letter_Draft.docx` | `archive/legacy_gf_ridge_drafts/GF-Ridge_Cover_Letter_Draft.docx` | Pre-NA-SGF draft cover letter for prior GF-Ridge framing | Archived |

---

## Clean Final Organization (`paper/` & `audit/`)
- **Manuscript Trio:** `paper/NA-SGF_Final_Manuscript.tex`, `paper/NA-SGF_Final_Manuscript.pdf`, `paper/NA-SGF_Final_Manuscript.docx`, `paper/references.bib`
- **Figures & Reproducibility Assets:** `paper/figures/{png, vector, editable_word, source_data, generation_scripts}/`, `paper/figures/FIGURE_PROVENANCE.md`
- **Supplementary & Submission Utilities:** `paper/supplementary_material/` (`Diagram_1/3/4`, `SUPPLEMENTARY_TABLES.md`), `paper/submission/sync_docx_from_verified.py`
- **Audit Suite:** `audit/{SCIENTIFIC_AUDIT, NUMERICAL_VALIDATION_REPORT, CITATION_AUDIT, CLEANUP_REPORT, EXPERIMENT_STATUS, FINAL_VERIFICATION_REPORT}.md`
