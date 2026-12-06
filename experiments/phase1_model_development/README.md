# Phases 1 – 1.8: Model Development Archive

Preserves the chronological development scripts covering the initial Patel (2025) baseline audit (`experiment.py`, `infer.py`), denoise-then-fuse and GFF controls (`phase1_5_run.py`, `phase1_common.py`), 8-metric suite & statistical framework (`phase1_6_metrics.py`, `phase1_6_stats.py`, `phase1_6_run.py`, `phase1_6_timing.py`), ridge regression regularization & leakage checks (`phase1_7_task1_task2.py`, `phase1_7_task3_denoise.py`), and `B2` noise-corrected local variance base selection (`phase1_8_noise_aware_base.py`).

Reusable production implementations live in [`../../src/fusion/`](../../src/fusion/). Raw Harvard and MSD BraTS volumes are excluded per [`../../data/README.md`](../../data/README.md).
