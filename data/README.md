# Dataset Provenance & Acquisition Instructions

Per third-party neuroimaging dataset licenses and Q1 journal repository best practices, raw medical imaging scans and redistributed volumes are **not** bundled directly inside this repository. Complete subject IDs, splits, SHA checksums, slice indices, and post-registration quality-control metrics are recorded under `data/manifests/`.

| Cohort | Modality Pair | Provenance / Link | Split / Count | Manifest File |
|---|---|---|---|---|
| Harvard AANLIB CT-MRI | CT + MRI | https://www.med.harvard.edu/AANLIB/home.html | 50 Train / 15 Exploratory Test | `manifests/harvard_manifest.json`, `manifests/harvard_split.json` |
| MSD BraTS (Internal Dev/Expl) | T1w + T2w MRI | MSD `Task01_BrainTumour` (Simpson et al., arXiv:1902.09063) | 12 Dev / 12 Exploratory Test | `manifests/brats_manifest.json`, `manifests/brats_split.json` |
| MSD BraTS (Confirmatory) | T1w + T2w MRI | MSD `Task01_BrainTumour` (disjoint held-out subjects) | 16 Confirmatory Test | `manifests/brats_confirmatory_manifest.json`, `manifests/brats_confirmatory_split.json` |
| IXI External MRI | T1w + T2w MRI | https://brain-development.org/ixi-dataset/ (`IXI-T1.tar`, `IXI-T2.tar`, CC BY-SA 3.0) | 35 External Test (105 slices) | `manifests/ixi_manifest.json` |
| Paired Head CT-MRI External | CT + MRI | https://zenodo.org/records/17486320 (`doi:10.5281/zenodo.17486320`) | 35 External Test (105 slices) | `manifests/ct_mri_manifest.json` |

## Preparing External Cohorts
Run `python scripts/download_datasets.py --help` (powered by `src/preprocessing/slice_extraction.py` and `src/preprocessing/registration.py`) to selectively fetch, align (`SimpleITK` Euler 3D Mattes MI), normalize, and extract exact 256x256 `(3, 2, 256, 256)` `.npz` pairs matching the manifests.
