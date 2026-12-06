# Phase 1.9: Controlled Ablation & Confirmatory Locking

Implements the 6-step ablation ladder (`A0_Patel`, `A1_LV_Raw`, `A2_B2_Raw`, `A3_B2_GF_Ungated`, `A4_B2_GF_Gated`, `A5_B2_GF_Ridge`), dev-split hyperparameter sensitivity (`gamma`, `kappa`, `tau_n`, `base_win`, `gf_win`), and locked confirmatory BraTS evaluation (`n = 16`).

- Entry point: [`phase1_9_final_ablation.py`](phase1_9_final_ablation.py) (`--help` supported without raw scans)
- Canonical frozen output: [`../../configs/frozen_final_model.json`](../../configs/frozen_final_model.json) (`SHA256 = a04c6a3ff838808e9afe46bdf8cf1ab88c7526935041466fbd6a4de8686d146a`)
- Exported tables & report: [`../../results/tables/phase1_9_*`](../../results/tables/) and [`../../results/reports/phase1_9_REPORT.md`](../../results/reports/phase1_9_REPORT.md)
