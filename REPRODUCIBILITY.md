# Reproducibility Guide (`GF-Ridge`)

This guide documents environment setup, frozen configuration verification, unit/parity testing, and partial/full experiment execution for **GF-Ridge (`A5_B2_GF_Ridge`)**.

## 1. Environment Setup

### Core CPU & Analysis Environment (Phases 1 – 4C Verification + Classical Runs)
```bash
pip install -r requirements.txt
```
Core packages: `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`, `pillow`, `nibabel`.

### Optional Components
- **3D Volume Registration Refinement (`Phase 2` raw NIfTI ingestion):** uncomment `SimpleITK>=2.3.0` in `requirements.txt`.
- **Deep Learning Comparator Inference (`Phase 3B`, GPU recommended):**
  ```bash
  pip install -r requirements.txt -r requirements-gpu.txt
  ```

## 2. Frozen Scientific Integrity Checks (No Datasets Required)

Canonical frozen Phase 1.9 configuration (`configs/frozen_final_model.json`):
- `selected_variant`: `A5_B2_GF_Ridge`
- `SHA256`: `a04c6a3ff838808e9afe46bdf8cf1ab88c7526935041466fbd6a4de8686d146a`
- Phase 2/3B/4C `protocol_id`: `62b96cae62e65bbc03691e97f417987182d23ee4232972c3a7ba185bc46261db`
- Fixed seeds: `20261113` (internal), `20261201` (external), `771` (paired bootstrap CI)

Run verification offline at repository root:
```bash
python -m unittest discover -s tests -v
python scripts/verify_results.py
python scripts/run_experiments.py check-frozen
python experiments/phase2_external_validation/phase2_core.py --check-frozen --verify-parity
python experiments/phase4a_extended_ablation/run_brats4a.py --verify-results
python experiments/phase4b_failure_analysis/phase4b_failure_analysis.py --verify-results
python experiments/phase4c_bias_validation/phase4c_bias.py --verify-results
```

## 3. Unified CLI Reference

List CLI help for any phase runner without requiring raw scans:
```bash
python scripts/run_experiments.py --help
python scripts/run_experiments.py run-phase phase1_9 -- --help
python scripts/run_experiments.py run-phase phase2 -- --help
python scripts/run_experiments.py run-phase phase2_data -- --help
python scripts/run_experiments.py run-phase phase3a -- --help
python scripts/run_experiments.py run-phase phase3b -- --help
python scripts/run_experiments.py run-phase phase3c -- --help
python scripts/run_experiments.py run-phase phase4a_brats -- --help
python scripts/run_experiments.py run-phase phase4b -- --help
python scripts/run_experiments.py run-phase phase4c_bias -- --help
```

Single-pair inference and timing benchmark:
```bash
python scripts/run_experiments.py benchmark-timing --domain ixi --size 256
python scripts/run_experiments.py fuse-pair --mod-a path/to/a.png --mod-b path/to/b.png --output fused.png --domain ixi
```

## 4. Full Dataset & Deep Learning Comparator Acquisition

Raw clinical datasets and third-party weights are excluded per upstream licenses:
- **Cohort manifests & checksums:** [`data/manifests/`](data/manifests/) and [`data/README.md`](data/README.md)
- **External download utility:** `python scripts/download_datasets.py --verify-manifests` (pass `--dataset ixi|ct_mri|all` to selectively download & register IXI and Zenodo `17486320`).
- **Official DL comparator provenance & SHA1 digests:** `src/baselines/deep_learning/` and `results/tables/phase4c_dl_checkpoint_verifications.json`.
  - Evaluated: `IFCNN_MAX` (2020), `SwinFusion_Med` (2022), `CDDFuse_MIF` (CVPR 2023), `EMMA` (CVPR 2024).
  - Documented unavailable (no official repo or weights): `CGCN-Fusion (2025)` (`doi:10.1016/j.compeleceng.2025.110359`).

## 5. Preserved Historical Notebooks (`notebooks/`)

The notebooks under [`notebooks/`](notebooks/) (`external_validation.ipynb`, `deep_learning_benchmark.ipynb`, `extended_ablation.ipynb`) preserve the original Colab/Kaggle cloud execution environments and cell outputs. All Python package modules (`src/`) and experiment runners (`experiments/`, `scripts/`) run independently of Colab `/content/` paths and `phase3b_adapters`. Note that no Phase 4C Kaggle `.ipynb` exists in any preserved archive; [`experiments/phase4c_bias_validation/phase4c_bias.py`](experiments/phase4c_bias_validation/phase4c_bias.py) implements the full Phase 4C pipeline.
