# Phase 4A: Extended Ablation & Gate Diagnostics

Post-hoc follow-up analysis running the extended ablation panel (`Patel_original`, `GFF_original`, `A1_LV_Raw`, `A2_B2_Raw`, `A3_B2_GF_Ungated`, `A4_B2_GF_Gated`, `A4_gamma0`, `A5_B2_GF_Ridge`) across all three held-out/external cohorts using the frozen Phase 1.9 parameters (`SHA256 = a04c6a3ff838808e9afe46bdf8cf1ab88c7526935041466fbd6a4de8686d146a`):

- **BraTS confirmatory (`n = 16`):** [`run_brats4a.py`](run_brats4a.py) (`--verify-results`, `--smoke`, or full local run with `--data-dir data/brats_confirmatory`)
- **IXI (`n = 35`) & CT–MRI (`n = 35`) external cohorts:** [`../../notebooks/extended_ablation.ipynb`](../../notebooks/extended_ablation.ipynb)

All exported CSV tables, paired Wilcoxon/bootstrap statistics (`seed = 771`), slice/gate logs, noise-proxy diagnostic plots, and archive parity checks (`<= 2.22e-16` external, `<= 4.953e-7` vs. rounded BraTS archive) are stored under [`../../results/`](../../results/) with `phase4a_brats_*` and `phase4a_external_*` prefixes.
