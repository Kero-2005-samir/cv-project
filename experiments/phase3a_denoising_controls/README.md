# Phase 3A — Controlled denoise-then-fuse benchmark

This is the first experiment of Phase 3. It tests the reviewer objection that a conventional denoiser followed by an established fusion rule may explain A5's advantage. It is a post-hoc extension of Phase 2, not a new independent validation cohort. It does not include unverified or simulated deep-learning results.

## Inputs and outputs

- Original `fuzzy_fusion_phase2` directory: the 35 IXI and 35 paired CT-MRI preprocessed cases, manifests, per-case checkpoints, original frozen model and protocol lock. Do not modify it.
- The bundled source contains the unchanged Phase 1.9/2 implementation and frozen model. The code verifies the embedded configuration, numerical parity and sampled original metrics before combining archived results with new scores.
- Outputs go to a separate Phase 3A directory. All four new methods are evaluated on the same 12 IXI / 14 CT-MRI conditions and three slices per case. Checkpoints are atomic and are committed per completed case. The smoke test uses the first two cases per cohort and a separate report subdirectory. Full evaluation resumes these checkpoints if the protocol and runtime match.

## Locked controls

| Control | Denoising | Fusion |
|---|---|---|
| Bilateral_Patel | gated bilateral: radius 4, spatial sigma 2, range sigma 0.06 | Patel-derived IFS, alpha 0 |
| Bilateral_GFF | same | GFF |
| NLM_Patel | gated NLM: patch 5, search 11, h=max(noise estimate − 0.015,0.001) | Patel-derived IFS, alpha 0 |
| NLM_GFF | same | GFF |

Both use the existing Phase 1 denoiser implementation, with a 0.015 blind noise gate. The bilateral parameter is the previously selected 0.06; NLM uses a fixed 1.0 multiplier of the excess-noise estimate. These fixed controls are not asserted to be optimally tuned. A5 is never retrained. No clean reference is passed to inference. All original and new methods receive identical preprocessed sources and deterministic corruptions. The source-referenced metric battery and per-case/condition averaging are the same as Phase 2.

## Google Colab

Open `phase3a_external_controls.ipynb`. Run all cells with `RUN_SMOKE_TEST=True`, inspect the report, then change it to `False` and rerun. Mount the same Google Drive used for Phase 2. The notebook will ask for `phase3a_colab_bundle.zip` if its source bundle is absent. It copies the ZIP to Drive for later sessions. Source and runtime fingerprints protect checkpoint reuse; if the software version changes, use a new output directory.

## Local CPU

```bash
python -m pip install -r requirements_phase3a.txt
python phase3a.py --phase2-dir /path/to/fuzzy_fusion_phase2 --out-dir /path/to/fuzzy_fusion_phase3a --smoke --jobs 4
python phase3a.py --phase2-dir /path/to/fuzzy_fusion_phase2 --out-dir /path/to/fuzzy_fusion_phase3a --jobs 4
```

The full `REPORT.md`, `summary.json`, graphs, condition-level and patient-level CSVs are under `full/`. The smoke equivalents are under `smoke/`. The paired tests use patient-level aggregation and Holm correction on a complete primary family across eight metrics and all A5 comparator contrasts, with a separately labeled condition-group family. SF and entropy require descriptive interpretation because more noise can increase both.

## Remaining Phase 3 experiments

1. Phase 3B: benchmark official, pretrained learned comparators (IFCNN-MAX and SwinFusion CT-MRI are verified official candidates; obtain the exact published weights and record commit, checkpoint hash, preprocessing and training-data provenance). Evaluate external data with no tuning. SwinFusion's medical checkpoint is explicitly trained on Harvard data, so do not use its Harvard results as independent generalization evidence. Its CT-MRI checkpoint on IXI is cross-modality transfer and must be labeled as such. CGCN-Fusion (2025) is a candidate only if an authentic implementation and weights can be obtained. Do not replace missing weights with an imitation and label it as published SOTA.
2. Phase 3C: deterministic representative median and unfavorable cases, identical anatomical/edge ROI crops across methods, multi-case hardware-controlled timing; use lesion masks only where available and aligned. No claims of clinical efficacy without task or reader validation.

The package contains an optional IFCNN-MAX adapter and instructions under `learned/`; pretrained inference requires the official repository and checkpoint. The analysis script under `analysis/` selects the lowest and median A5-minus-GFF cases automatically, chooses a crop from uncorrupted-source gradients without inspecting fused outputs, and can benchmark all nine CPU methods on five cases per cohort at 128, 256 and 512 pixels. Run it after Phase 3A full evaluation, in a quiet single-process environment:

```bash
python analysis/phase3c_analysis.py --phase2-dir /path/fuzzy_fusion_phase2 --phase3a-dir /path/fuzzy_fusion_phase3a --out-dir /path/fuzzy_fusion_phase3c
```

References for learned comparator candidates:

- IFCNN (2020), DOI 10.1016/j.inffus.2019.07.011: https://github.com/uzeful/IFCNN
- SwinFusion (2022): https://github.com/Linfeng-Tang/SwinFusion
- CGCN-Fusion (2025), DOI 10.1016/j.compeleceng.2025.110359.
