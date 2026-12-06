# Phase 3B: External Deep Learning Benchmarking for GF-Ridge

This package implements **Phase 3B (External Deep Learning Benchmarking)** on Google Colab GPU for the frozen `A5_B2_GF_Ridge` multimodal medical image fusion method, reusing the locked Phase 2 cohorts (`35 IXI` T1/T2 + `35 CT-MRI` Head pairs, 3 slices/subject) and unified Phase 2 + Phase 3A comparator baselines.

## 1. Benchmark Panel & Provenance

| Method | Category | Source / Venue | Official Checkpoint | Modality Alignment & Preprocessing |
|---|---|---|---|---|
| `IFCNN_MAX` | CNN Fusion | `uzeful/IFCNN` (*Inf. Fusion* 2020) | `Code/snapshots/IFCNN-MAX.pth` | MD mode: RGB-replicated `[0,1]` float32 (`mean=[0,0,0]`, `std=[1,1,1]`), element-wise max, uint8 RGB2GRAY |
| `SwinFusion_Med` | Swin Transformer | `Linfeng-Tang/SwinFusion` (*IEEE/CAA JAS* 2022) | `Model/Medical_Fusion-CT-MRI/Medical_Fusion/models/10000_E.pth` | Single-channel `[0,1]` float32, window-8 flip pad, `tensor2uint`, modality mapped `A=MRI, B=CT` |
| `CDDFuse_MIF` | Dual-Branch Restormer + INN | `Zhaozixiang1228/MMIF-CDDFuse` (*CVPR* 2023) | `models/CDDFuse_MIF.pth` | Medical checkpoint (`test_MIF.py`): `Decoder(None, Base, Detail)`, min-max norm, uint8 |
| `EMMA` | Equivariant U-Fuser | `Zhaozixiang1228/MMIF-EMMA` (*CVPR* 2024) | `model/EMMA.pth` | `Ufuser(i, v)` with 32-px divisibility, min-max norm, uint8 |
| `A5_float32_matched` | Precision Control | Frozen Phase 1.9 Ridge | `frozen_final_model.json` | Evaluates `A5_B2_GF_Ridge` on `float32`-quantized inputs to rule out dtype bias |

### Replacement Notice for `CGCN-Fusion (2025)`
`CGCN-Fusion` (*Computers and Electrical Engineering* 124, 110359, 2025; DOI `10.1016/j.compeleceng.2025.110359`) has **no official public source code or pretrained weights**. Rather than fabricating code or weights, Phase 3B documents this gap explicitly in `UNAVAILABLE_MODELS` (`unavailable_models.json`) and substitutes two verifiable CVPR SOTA models (`CDDFuse_MIF`, CVPR 2023 dedicated medical weights; `EMMA`, CVPR 2024).

### Potential Domain Overlap Notes
- `IFCNN_MAX`: Trained on NYU-Depth2 (RGB-D); zero medical training overlap with IXI or Zenodo CT-MRI.
- `SwinFusion_Med` and `CDDFuse_MIF`: Pretrained in-domain on **Harvard CT-MRI** (`ct_mri` is clinically in-domain, though Harvard subjects do not overlap Zenodo 2025 Paired Head CT-MRI; IXI T1/T2 is zero-shot cross-modality).
- `EMMA`: Self-supervised equivariant training on MSRS; zero medical training overlap with IXI or Zenodo CT-MRI.

## 2. Files Included in `phase3b_colab_bundle.zip`
- `phase3b_external_benchmark.ipynb` — Google Colab GPU execution notebook (mount Drive, clone repos, verify hashes, run smoke + full benchmark, auto-resume).
- `phase3b_core.py` — Protocol lock, archived Phase 2/3A verification, atomic checkpoint runner, statistics, ROI visuals, and `REPORT.md` generator.
- `phase3b_adapters/` — Verified official wrappers (`base.py`, `ifcnn_adapter.py`, `swinfusion_adapter.py`, `cddfuse_adapter.py`, `emma_adapter.py`).
- `phase2_core.py`, `phase1_9_final_ablation.py`, `phase1_6_metrics.py`, `phase1_6_stats.py`, `phase1_common.py`, `fusion.py`, `frozen_final_model.json` — Exact frozen Phase 1.9/2 runtime modules.
- `test_phase3b.py` — Unit, adapter, parity, and offline end-to-end smoke tests.
- `requirements_phase3b.txt` — Extra Python packages (`timm`, `einops`, `kornia`, etc.).

## 3. Running Locally or on Colab

### Quick CLI Execution (once official repos are cloned under `./external_repos`):
```bash
# 1. Smoke test (2 subjects per dataset -> separate directory)
python phase3b_core.py \
  --phase2-dir /content/drive/MyDrive/fuzzy_fusion_phase2 \
  --phase3a-dir /content/drive/MyDrive/GF-Ridge_Phase3_Completed/results/phase3a \
  --output-dir /content/drive/MyDrive/fuzzy_fusion_phase3b/smoke \
  --repos-root /content/external_repos \
  --mode smoke

# 2. Full benchmark (all 70 subjects with atomic per-subject resume)
python phase3b_core.py \
  --phase2-dir /content/drive/MyDrive/fuzzy_fusion_phase2 \
  --phase3a-dir /content/drive/MyDrive/GF-Ridge_Phase3_Completed/results/phase3a \
  --output-dir /content/drive/MyDrive/fuzzy_fusion_phase3b/full \
  --repos-root /content/external_repos \
  --mode full
```

### Offline Unit Tests
```bash
python -m unittest -v test_phase3b.py
```
