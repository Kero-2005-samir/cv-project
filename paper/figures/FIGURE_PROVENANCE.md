# NA-SGF Figure Provenance, Captions, and Editing Guide

All five manuscript figures are preserved under `paper/figures/` with full reproducibility:
- `png/`: 300 DPI raster renders (`Fig1`–`Fig5`)
- `vector/`: Vector `.pdf` and `.svg` exports (`Fig1`–`Fig5`)
- `editable_word/`: Genuinely editable native Microsoft Word (`.docx`) documents (`Fig1`–`Fig5`)
- `source_data/`: Raw CSV plotting tables and clean borderless individual panel tiles (`panels/`)
- `generation_scripts/`: Exact reproducible Python & Word COM automation scripts

---

## Figure 1 — End-to-End NA-SGF Architecture Schematic
- **Editable Word File:** `editable_word/Fig1_NA_SGF_Architecture.docx`
- **Editable Components:** 100% native Word DrawingML shapes (`msoShapeRoundedRectangle`), dashed grouping containers, straight triangle-arrowhead connectors, and editable equation/label text boxes (0 embedded raster PNGs).
- **Vector & Raster Files:** `vector/Fig1_NA_SGF_Architecture.{pdf,svg}`, `png/Fig1_NA_SGF_Architecture.png`
- **Generation Scripts:** `generation_scripts/generate_pipeline_diagram.py`, `generation_scripts/build_editable_word_figures.py`
- **Manuscript Caption:**
  > End-to-end architecture of the proposed training-free NA-SGF framework ($A_4\text{-Soft-NewGate}$). Both modalities undergo shared two-scale Gaussian decomposition and low-gradient Immerkær $3\times 3$ Laplacian MAD noise gating ($N_2$, $q=25\%$, $\tau=0.015$), feeding edge-aligned guided soft base fusion ($S_2$) and excess-noise-gated self-guided detail filtering ($A_4$). Source swapping permutes both branches symmetrically.
- **Data Provenance:** Conceptual schematic of frozen parameters in `configs/frozen_final_model.json` and `results/clean_gate_exp/frozen_clean_gate_config.json`; CPU latency (`36.38 ms`) from `results/clean_gate_exp/frozen_eval/timing_summary_overall_256x256.csv`.

---

## Figure 2 — Component Attribution and Ridge OOD Generalization Delta
- **Editable Word File:** `editable_word/Fig2_Component_Attribution.docx`
- **Editable Components:** Three native Word/Excel Clustered Column Charts (`ΔQAB/F`, `ΔSSIM`, `Ridge Delta vs. NA-SGF`) with embedded Excel worksheets (`Chart -> Edit Data`), plus an editable Word numerical summary table.
- **Vector & Raster Files:** `vector/Fig2_Component_Attribution.{pdf,svg}`, `png/Fig2_Component_Attribution.png`
- **Source Data CSVs:** `source_data/fig2_component_attribution_data.csv`, `source_data/fig2_ood_ridge_delta.csv`
- **Generation Scripts:** `generation_scripts/build_enhanced_stats_and_attribution.py`, `generation_scripts/export_figure_assets.py`, `generation_scripts/build_editable_word_figures.py`
- **Manuscript Caption:**
  > Updated component attribution on the finalized pipeline across BraTS Test ($n=16$), IXI ($n=35$), and CT–MRI ($n=35$). (a) Stage-by-stage overall $\Delta Q_{AB/F}$ and $\Delta\text{SSIM}$ increments along the training-free chain ($A_0 \to A_1 \to A_2 \to A_4 \to S_2 \to N_2$), ending with the Ridge ablation step ($A_4 \to A_5$). (b) External generalization delta ($A_5\text{-Soft-NewGate}$ minus training-free NA-SGF) across all five metrics, illustrating Ridge's multi-metric OOD degradation on IXI under unseen $15\%$ Rician corruption.
- **Data Provenance:** Derived from verified overall subject averages in `results/paper_assets/final_paper_tables.csv` and `results/soft_base_exp/frozen_eval/overall_summary.csv`.

---

## Figure 3 — Base Source-Weight Maps and 1D Switch-Boundary Intensity Profiles
- **Editable Word File:** `editable_word/Fig3_Weight_Maps_and_Switch_Jumps.docx`
- **Editable Components:** Six individually replaceable borderless weight-map PNG tiles (`A1`, `A5`, `NA-SGF` × `IXI002`, `CT-MRI sub-01`) overlaid with editable DrawingML ROI rectangles and dashed scanlines, shared colorbar, editable `FG Noisy Wt` labels, and two native Word XY Scatter-Line Charts containing all 64 embedded horizontal pixel intensity profile points (`col_x`, `A5 hard`, `NA-SGF`).
- **Vector & Raster Files:** `vector/Fig3_Weight_Maps_and_Switch_Jumps.{pdf,svg}`, `png/Fig3_Weight_Maps_and_Switch_Jumps.png`
- **Source Data CSVs & Panels:** `source_data/fig3_switch_boundary_profiles_{ixi002,sub01}.csv`, `source_data/fig3_weight_map_summary.csv`, `source_data/panels/fig3_*.png`
- **Generation Scripts:** `generation_scripts/generate_figures.py`, `generation_scripts/export_figure_assets.py`, `generation_scripts/build_editable_word_figures.py`
- **Manuscript Caption:**
  > Base source-weight maps and 1D switch-boundary intensity profiles on `IXI002` (top) and `CT-MRI sub-01` (bottom). $A_1$ (raw LV) over-weights noise in background and parenchyma; $A_5$ (hard WTA) suppresses noise but induces sharp binary seams producing peak 1D boundary jumps of $0.863$ and $0.831$; NA-SGF produces smooth edge-aligned weights cutting peak 1D jumps by $92\%$ ($0.072$) and $86\%$ ($0.115$).
- **Data Provenance:** Deterministic slice `1`, condition `asym_rician_10_2` (`SEED_BASE_EXTERNAL = 20261201`), ROI selected via `deterministic_roi_crop(..., size=64)`.

---

## Figure 4 — Clean-Slice vs. 2%-Noise Proxy Distributions (N0 vs. N2)
- **Editable Word File:** `editable_word/Fig4_Clean_Gate_Separation.docx`
- **Editable Components:** Two native Word XY Scatter Charts embedding all 840 slice measurements (`105` IXI T1 slices + `105` CT-MRI MRI slices × Clean vs 2% Rician × `N0` vs `N2`), explicit horizontal threshold series (`τ = 0.015`), plus an editable Word quantile/activation summary table.
- **Vector & Raster Files:** `vector/Fig4_Clean_Gate_Separation.{pdf,svg}`, `png/Fig4_Clean_Gate_Separation.png`
- **Source Data CSVs:** `source_data/fig4_clean_gate_distributions.csv`, `source_data/fig4_clean_gate_summary.csv`
- **Generation Scripts:** `generation_scripts/generate_figures.py`, `generation_scripts/export_figure_assets.py`, `generation_scripts/build_editable_word_figures.py`
- **Manuscript Caption:**
  > Distribution of noise proxy estimates $\hat{\sigma}$ on unperturbed clean vs. 2% Rician test slices ($n=105$ slices each) for IXI T1 MRI (left) and external CT–MRI MRI channel (right) at $\tau = 0.015$. $N_2$ ($q=25\%$) eliminates cortical texture inflation and cleanly separates clean anatomy from low-level noise.
- **Data Provenance:** Computed across all 35 IXI subjects (3 slices each = 105) and all 35 external CT–MRI subjects (3 slices each = 105) under clean and `both_rician_2pct` conditions.

---

## Figure 5 — Qualitative ROI Comparison (IXI002 & CT–MRI sub-01)
- **Editable Word File:** `editable_word/Fig5_Qualitative_Comparison.docx`
- **Editable Components:** 28 individually replaceable high-resolution image tiles (`256x256` full views and `64x64` ROI crops for `Clean Ref 1`, `Noisy Source 1`, `Noisy Source 2`, `GFF`, `SwinFusion-Med`, `A5 (hard)`, `NA-SGF`), editable native DrawingML red ROI boxes, color-coded table zoom borders, editable column headers, editable per-panel $Q_{AB/F}$ cells, and editable caption.
- **Vector & Raster Files:** `vector/Fig5_Qualitative_Comparison.{pdf,svg}`, `png/Fig5_Qualitative_Comparison.png`
- **Source Data CSVs & Panels:** `source_data/fig5_qualitative_metrics.csv`, `source_data/panels/fig5_*.png`
- **Generation Scripts:** `generation_scripts/generate_figures.py`, `generation_scripts/export_figure_assets.py`, `generation_scripts/build_editable_word_figures.py`
- **Manuscript Caption:**
  > Qualitative comparison with $64\times 64$ zoomed ROI insets (red boxes) on two representative external asymmetric test pairs: Top (`IXI002`, T1 10% / T2 2% Rician); Bottom (`CT-MRI sub-01`, CT 10% / MRI 2% Rician). GFF and SwinFusion-Med transmit heavy source grain into fused tissue, and $A_5\text{(hard)}$ produces hard-switching block/ring artifacts inside the ROI, whereas NA-SGF preserves sharp boundaries smoothly and suppresses corruption.
- **Data Provenance:** `GFF`, `A5 (hard)`, and `NA-SGF` computed directly on deterministic `asym_rician_10_2` slice 1; `SwinFusion-Med` extracted cleanly from archived Tesla T4 Phase 3B visual grids (`results/figures/phase3b/ixi_IXI002_asym_rician_10_2_roi_grid.png` and `ct_mri_cerebrovascular-disease__sub-01_asym_rician_10_2_roi_grid.png`).
