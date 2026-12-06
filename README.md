# NA-SGF: Noise-Aware Soft Guided Fusion (`A4_Soft_NewGate`)

Official code, frozen model configurations, statistical analyses, audit reports, and submission package for **Noise-Aware Soft Guided Fusion (NA-SGF)** (`A4_Soft_NewGate`: `N2_q25_tau0.015` + `S2_r2_eps1e-3` + fixed-$\kappa$ `A4`) across intra-modal T1/T2 MRI (BraTS, IXI) and inter-modal CT–MRI (Harvard AANLIB, Paired Head CT–MRI).

> **Frozen Core:** Development and verification span Phases **1–4C**, soft-base selection (`experiments/soft_base_exp/`), clean-gate noise estimation (`experiments/clean_gate_exp/`), and Q1 manuscript asset/control consolidation (`experiments/paper_assets/`). Raw clinical datasets are excluded per third-party licensing; dataset manifests, SHA checksums, and acquisition scripts reside in `data/` and `scripts/`.

---

## Repository Structure

```text
GF-Ridge/
├── README.md
├── CHANGELOG.md / REPRODUCIBILITY.md / LICENSE / CITATION.cff
├── FINAL_AUDIT_REPORT.md        # Historical Phase 1–4C GF-Ridge verification log
├── configs/                     # Frozen hyperparameters, noise specs, and locked protocol
├── data/                        # Subject manifests & cohort splits (no raw scans)
├── src/                         # Core implementation (fusion, preprocessing, baselines, metrics)
├── experiments/                 # Phase 1–4C, soft_base_exp, clean_gate_exp, and paper_assets runners
├── manuscript_q1/               # Programmatic Elsevier LaTeX generator (generate_main_tex.py)
├── paper/                       # Synchronized Q1 submission package (.tex, .docx, .pdf, editable figures, provenance)
├── audit/                       # Q1 pre-submission audit reports (scientific, numerical, citation, cleanup, experiment status, final verification)
├── archive/                     # Recoverable archive of superseded legacy drafts, pre-audit backup, and byte-identical duplicates
├── results/                     # Exported CSV tables, PDF/PNG figures, subject scores, timings, and statistical outputs
├── tests/                       # Unit, symmetry, reproducibility, preprocessing, Phase 4C, and NA-SGF asset tests
└── scripts/                     # Reproducibility verification and experiment CLI utilities
```

---

## Quick Verification & Usage

```bash
# Run complete local unit, symmetry, Phase 4C, and NA-SGF reproducibility test suite
python -m unittest discover -s tests -v
python scripts/verify_results.py
python experiments/paper_assets/build_enhanced_stats_and_attribution.py
```

See [`audit/FINAL_VERIFICATION_REPORT.md`](audit/FINAL_VERIFICATION_REPORT.md) for the full pre-submission check log, [`paper/README.md`](paper/README.md) for manuscript and editable Word figure assets, [`audit/SCIENTIFIC_AUDIT.md`](audit/SCIENTIFIC_AUDIT.md) for methodological review and limitations, and [`audit/EXPERIMENT_STATUS.md`](audit/EXPERIMENT_STATUS.md) for Task 5 follow-up controls.

---

## Key Verified Outcomes (`NA-SGF`: `A4_Soft_NewGate`)

- **Clean-Gate Selectivity (`N2_q25_tau0.015`):** Cuts false activation on unperturbed IXI T1 slices from `94.3%` (`N0`) to `4.8%` (`2.9%` CT–MRI MRI; `0.0%` BraTS T1, IXI T2, CT–MRI CT) while maintaining `100.0%` detection at $\ge 2\%$ simulated corruption and $r \ge 0.9950$ correlation with $\sigma$.
- **Switch-Boundary Jump Elimination (`S2_r2_eps1e-3`):** Reduces foreground base-switch jumps by `-88.4%` BraTS ($0.3499 \to 0.0407$), `-84.4%` IXI ($0.2294 \to 0.0357$), and `-85.3%` CT–MRI ($0.3695 \to 0.0544$), unanimous across `86/86` subjects (`W = 0`, BraTS $p = 3.05 \times 10^{-5}$, IXI/CT–MRI $p = 5.82 \times 10^{-11}$).
- **External Benchmark Performance ($N = 70$ External Subjects: `35` IXI + `35` CT–MRI):**
  - Achieves top overall clean-source edge transfer ($Q_{AB/F} = 0.5205$ on IXI; $0.5278$ on CT–MRI), outperforming `GFF`, ungated single-scale controls (`Gaussian`/`Median`/`Wiener + GFF`), `NLM (N0) + GFF`, matched-gate `NLM (N2) + GFF`, four official neural comparators (`IFCNN-MAX`, `CDDFuse-MIF`, `EMMA`, `SwinFusion-Med`), and `NLM (N2) + SwinFusion-Med` (`35/35` wins IXI, `Holm p = 1.46e-09`; `32/35` wins CT–MRI, `Holm p = 3.26e-08`).
- **Training-Free Out-of-Distribution Generalization (`A4` vs `A5`):** Rejects learned Ridge detail multipliers which drop to `66.7%` active detail filtering under unseen 15% Rician noise on IXI (`-0.0074 Q_AB/F`, `-0.0102 SSIM`, `-0.0152 MS-SSIM`, `-0.0078 VIF`, `-0.0197 NMI` vs training-free `NA-SGF`).
- **Single-Thread CPU Efficiency:** `36.38 ms` per $256 \times 256$ slice (`27.5 FPS`) — `39.3x` faster than GPU `NLM + SwinFusion-Med` on IXI (`1,428.87 ms`) and `38.2x` faster on CT–MRI (`1,391.56 ms`).
- **Honest Trade-Offs:** `NLM + SwinFusion-Med` leads overall noisy-mixture `SSIM`/`MS-SSIM` (`0.4541`/`0.7660` IXI, `0.4779`/`0.6356` CT–MRI), while `GFF` retains higher `Q_AB/F` (`0.6653` vs `0.6033`) on clean IXI; noise corruptions are simulated in normalized image space and prospective evaluation on unexamined clinical acquisitions remains future work.
