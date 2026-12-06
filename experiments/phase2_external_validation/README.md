# Phase 2: External Validation & Selective Data Acquisition

Evaluates frozen Phase 1.9 models (`SHA256 = a04c6a3ff838808e9afe46bdf8cf1ab88c7526935041466fbd6a4de8686d146a`) zero-shot across unseen `IXI` (`n = 35`) and `Zenodo 17486320` Head CT–MRI (`n = 35`) cohorts across 12 (`IXI`) and 14 (`CT–MRI`) clean and noise stress conditions.

- [`phase2_core.py`](phase2_core.py): Protocol lock, parity verifier (`--check-frozen --verify-parity`), classical runners, and single-thread timing/stats exporter.
- [`phase2_data.py`](phase2_data.py): Selective HTTP-Range acquisition and RAS / 3D Euler Mattes-MI registration (repo-relative defaults under `data/_scratch` and `data/`; `--help` supported).
- Notebook record: [`../../notebooks/external_validation.ipynb`](../../notebooks/external_validation.ipynb)
