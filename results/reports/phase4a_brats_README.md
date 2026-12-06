# GF-Ridge Phase 4A — BraTS follow-up

Completed on all 16 previously evaluated confirmatory subjects (48 paired slices), six noise conditions, two replicates for each non-clean condition, eight methods, and two reference definitions. Subject IDs match the archived Phase 1.9 cohort. The frozen configuration hash is unchanged. The maximum discrepancy against the six-decimal archived Phase 1.9 overall table is 4.953e-7. This is a follow-up analysis, not a new independent confirmatory cohort.

## Main findings

Overall clean-source Q_AB/F: A1 0.448598, A2 0.448504, A3 0.517093, A4 0.527505, A5 0.534822. Guided filtering accounts for the largest incremental increase. A5 improves on A4 by 0.007318 (1.387%; 95% paired bootstrap CI 0.005924–0.008668; Holm p=0.001099; 16/16 wins). A2 versus A1 Q_AB/F is not significant. The gate activates on 45.83% of unperturbed T1 slices and 10.42% of unperturbed T2 slices; these are not validated false-positive rates. A4 versus A2 on unperturbed acquisitions reduces SSIM slightly (Holm p=0.01172); the Q_AB/F difference is not significant.

## Reproduction

The included `run_brats4a.py` is a local runner for the previously supplied `GF-Ridge_Phase4A_Kaggle_Fixed.ipynb`. Place the runner and notebook at a common root, extract the original submission archive into `submission_review/`, and extract the original BraTS input archive into `brats_input/`. Install the original code dependencies, pandas and matplotlib. Run `python run_brats4a.py`. The runner writes `phase4a_brats_results/` and checks the original frozen configuration and archived rounded table. Raw image inputs are not redistributed in this output.
