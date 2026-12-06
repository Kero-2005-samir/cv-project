# GF-Ridge Phase 4B — Complete failure and selection-map analysis

All three previously inspected cohorts were analyzed without fitting or changing the frozen model: BraTS (16 subjects), CT-MRI (35), IXI (35). There are 258 paired unperturbed slices. The recomputed clean subject-level Q_AB/F differences agree with Phase 4A (maximum absolute error 2.22e-16). Recomputed B2 source weights are exactly identical to A4 and A5 weights on all slices.

## Findings

| Cohort | Overall A5 wins vs GFF | Unperturbed A5 wins vs GFF | Mean unperturbed delta Q_AB/F | Worst clean subject |
|---|---:|---:|---:|---|
| BraTS | 16/16 | 2/16 | -0.058699 | BRATS_199 |
| CT-MRI | 35/35 | 33/35 | +0.042468 | vestibular-schwannoma__sub-09 |
| IXI | 35/35 | 0/35 | -0.061885 | IXI034 |

The overall comparison equally averages conditions; unperturbed refers to no added synthetic corruption, not guaranteed noise-free acquisitions.

| Cohort | Foreground switch-edge fraction | Mean absolute base jump, switching | Mean absolute base jump, non-switching | Mean absolute switching term, switching |
|---|---:|---:|---:|---:|
| BraTS | 0.098874 | 0.349932 | 0.029040 | 0.351140 |
| CT-MRI | 0.071647 | 0.369497 | 0.039271 | 0.372457 |
| IXI | 0.111879 | 0.229380 | 0.043092 | 0.234475 |

Adjacent-pixel identity: delta(base) = mean(w)*delta(baseA) + (1-mean(w))*delta(baseB) + delta(w)*(mean(baseA)-mean(baseB)). Residual <= 2.22e-16. The large switching term establishes a mathematical contribution to base discontinuities. Switching edges are selected by any nonzero change in B2 weight (including ties), restricted to adjacent pairs with both endpoints in foreground (either source intensity >0.05). Slice summaries are averaged within subjects, then across subjects. The figures show full unmasked maps; background weight changes are not included in the quantitative foreground summary. Worst and median subjects are selected deterministically by clean A5-minus-GFF score; middle slices are shown. This is descriptive, not clinical artifact ground truth or proof that switching explains every failure; CT-MRI often retains a clean Q_AB/F advantage despite large switch jumps. Do not claim universal superiority or tune the model on these cohorts.

## Reproduction

Use the included script with original code and data paths:

```bash
python phase4b_failure_analysis.py --code submission_review/code --external-results phase4a_full.zip --brats-results phase4a_brats_results --brats-data data_brats_confirmatory --external-data fuzzy_fusion_phase2/preprocessed --out phase4b_full
```

The output contains six deterministic visual panels, per-slice and per-subject diagnostics, rankings and cohort summaries. Original image arrays are not bundled. The analysis was executed on all 86 subjects and does not alter Phase 4A outputs or model parameters.
