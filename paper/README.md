# Submission Package & Figures (`paper/`)

This directory holds the synchronized, audited **Noise-Aware Soft Guided Fusion (NA-SGF)** submission package.

## Main Manuscript Files
- [`NA-SGF_Final_Manuscript.tex`](NA-SGF_Final_Manuscript.tex) & [`references.bib`](references.bib) — Complete Q1 Elsevier (`elsarticle`) manuscript and verified 35-entry bibliography.
- [`NA-SGF_Final_Manuscript.pdf`](NA-SGF_Final_Manuscript.pdf) — Compiled vector manuscript PDF.
- [`NA-SGF_Final_Manuscript.docx`](NA-SGF_Final_Manuscript.docx) — Synchronized editable Microsoft Word manuscript aligned with the final tables, prose, and fixed citations.

## Figures & Full Reproducibility Assets (`figures/`)
- [`figures/editable_word/`](figures/editable_word/): Five separate natively-editable Microsoft Word `.docx` figures (`Fig1_NA_SGF_Architecture.docx`–`Fig5_Qualitative_Comparison.docx`).
- [`figures/vector/`](figures/vector/): Vector `.pdf` and `.svg` renders (`Fig1`–`Fig5`).
- [`figures/png/`](figures/png/): 300 DPI `.png` renders (`Fig1`–`Fig5`).
- [`figures/source_data/`](figures/source_data/): Raw CSV tables and borderless image panel tiles (`panels/`) used to construct every figure.
- [`figures/generation_scripts/`](figures/generation_scripts/): Reproducible Python & Word COM scripts (`export_figure_assets.py`, `build_editable_word_figures.py`, etc.).
- [`figures/FIGURE_PROVENANCE.md`](figures/FIGURE_PROVENANCE.md): Exact captions, data provenance, and editable object guides.

## Supplementary & Submission Scripts
- [`supplementary_material/`](supplementary_material/): Architecture DrawingML diagrams and [`SUPPLEMENTARY_TABLES.md`](supplementary_material/SUPPLEMENTARY_TABLES.md).
- [`submission/sync_docx_from_verified.py`](submission/sync_docx_from_verified.py): Programmatic `.tex`/`.docx` synchronizer against verified CSVs/JSONs.
- Pre-submission audit reports live in [`../audit/`](../audit/), and safely preserved historical drafts/duplicates live in [`../archive/`](../archive/).
