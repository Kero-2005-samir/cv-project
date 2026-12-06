"""Build minimal Kaggle deployment ZIP bundle and ready-to-import Kaggle notebook.

Outputs:
  - results/paper_assets/kaggle_nlm_swinfusion_bundle.zip
  - results/paper_assets/nlm_swinfusion_kaggle.ipynb
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
OUT_DIR = REPO_ROOT / "results" / "paper_assets"
DATA_ROOT = REPO_ROOT.parents[1] / "Fuzzy_Fusion_Linear_Regression_Project" / "fuzzy_fusion_phase2" / "preprocessed"

CODE_FILES: list[str] = [
    "experiments/paper_assets/run_nlm_swinfusion_kaggle.py",
    "experiments/clean_gate_exp/noise_estimators.py",
    "experiments/soft_base_exp/soft_base.py",
    "experiments/soft_base_exp/fast_metrics.py",
    "src/__init__.py",
    "src/baselines/__init__.py",
    "src/baselines/denoise_then_fuse.py",
    "src/baselines/gff.py",
    "src/baselines/patel.py",
    "src/baselines/deep_learning/__init__.py",
    "src/baselines/deep_learning/base.py",
    "src/baselines/deep_learning/swinfusion.py",
    "src/baselines/deep_learning/cddfuse.py",
    "src/baselines/deep_learning/emma.py",
    "src/baselines/deep_learning/ifcnn.py",
    "src/evaluation/__init__.py",
    "src/evaluation/metrics.py",
    "src/evaluation/runtime_benchmark.py",
    "src/evaluation/statistical_tests.py",
    "src/fusion/__init__.py",
    "src/fusion/base_selection.py",
    "src/fusion/gf_ridge.py",
    "src/fusion/guided_filter.py",
    "src/fusion/noise_estimation.py",
    "src/fusion/ridge_regression.py",
    "src/preprocessing/noise_simulation.py",
]

META_FILES: list[str] = [
    "data/manifests/ixi_manifest.json",
    "data/manifests/ct_mri_manifest.json",
    "results/clean_gate_exp/frozen_clean_gate_config.json",
    "results/clean_gate_exp/frozen_eval/patient_overall_scores.csv",
    "results/clean_gate_exp/frozen_eval/patient_clean_scores.csv",
    "results/paper_assets/final_paper_tables.csv",
]


def build_zip_bundle() -> Path:
    """Create kaggle_nlm_swinfusion_bundle.zip with only minimal required files."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = OUT_DIR / "kaggle_nlm_swinfusion_bundle.zip"

    entries_added: list[str] = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in CODE_FILES + META_FILES:
            src_p = REPO_ROOT / rel
            if not src_p.exists():
                raise FileNotFoundError(f"Required bundle file missing: {src_p}")
            zf.write(src_p, arcname=rel)
            entries_added.append(rel)

        # Include only the exact 35 IXI and 35 CT-MRI preprocessed 2D slice .npz files
        for ds_key in ("ixi", "ct_mri"):
            mf_path = REPO_ROOT / "data" / "manifests" / f"{ds_key}_manifest.json"
            included = json.loads(mf_path.read_text(encoding="utf-8"))["included"]
            for entry in included:
                case_id = entry["case_id"]
                npz_src = DATA_ROOT / ds_key / f"{case_id}.npz"
                if not npz_src.exists():
                    raise FileNotFoundError(f"Required preprocessed .npz missing: {npz_src}")
                arc = f"preprocessed/{ds_key}/{case_id}.npz"
                zf.write(npz_src, arcname=arc)
                entries_added.append(arc)

    # Verify extracted bundle imports cleanly without touching the main repo
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmpdir)
        script_tmp = Path(tmpdir) / "experiments" / "paper_assets" / "run_nlm_swinfusion_kaggle.py"
        chk = subprocess.run(
            [sys.executable, str(script_tmp), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "NLM (gated by N2_q25_tau0.015) + SwinFusion-Med" in chk.stdout

    size_bytes = zip_path.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    print(f"Created {zip_path}")
    print(f"ZIP size: {size_mb:.2f} MB ({size_bytes:,} bytes) | Total files: {len(entries_added)}")
    print("\nArchive contents:")
    print("Code & metadata files:")
    for rel in CODE_FILES + META_FILES:
        print(f"  - {rel}")
    print("Preprocessed 2D data files:")
    print("  - preprocessed/ixi/*.npz (35 subjects, 105 slice pairs)")
    print("  - preprocessed/ct_mri/*.npz (35 subjects, 105 slice pairs)")
    return zip_path


def build_notebook() -> Path:
    """Create validated Kaggle notebook results/paper_assets/nlm_swinfusion_kaggle.ipynb."""
    nb_path = OUT_DIR / "nlm_swinfusion_kaggle.ipynb"

    intro_md = new_markdown_cell(
        "# NLM (Gated by `N2_q25_tau0.015`) + SwinFusion-Med — Kaggle T4 Evaluation\n\n"
        "Runs the strong denoise-then-fuse deep baseline on external cohorts **IXI (n=35)** and "
        "**CT-MRI (n=35)** using exact frozen Phase 2 deterministic noise seeds, then prints the "
        "Markdown comparison against saved **SwinFusion-Med** and **A4-Soft-NewGate** results "
        "(including Holm-corrected Wilcoxon p-values and GPU runtime)."
    )

    cell1_code = '''\
import glob
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

print("=== GPU Check ===")
res = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
print(res.stdout if res.returncode == 0 else "nvidia-smi not found (CPU mode)")

# Install missing packages if needed (e.g., timm for official network_swinfusion1.py)
required_pkgs = {"torch": "torch", "timm": "timm", "numpy": "numpy", "scipy": "scipy", "pandas": "pandas"}
missing = [pip_name for mod_name, pip_name in required_pkgs.items() if importlib.util.find_spec(mod_name) is None]
if missing:
    print(f"Installing missing packages: {missing}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
else:
    print("All required Python packages already installed.")

# Automatically locate the uploaded bundle anywhere under /kaggle/input/ (or /kaggle/working/)
candidates = glob.glob("/kaggle/input/**/experiments/paper_assets/run_nlm_swinfusion_kaggle.py", recursive=True)
if not candidates:
    candidates = glob.glob("/kaggle/working/**/experiments/paper_assets/run_nlm_swinfusion_kaggle.py", recursive=True)
if not candidates:
    raise FileNotFoundError(
        "Could not locate run_nlm_swinfusion_kaggle.py under /kaggle/input/ or /kaggle/working/. "
        "Upload kaggle_nlm_swinfusion_bundle.zip as a Kaggle Dataset and attach it to this notebook."
    )

SCRIPT_PATH = Path(candidates[0]).resolve()
BUNDLE_ROOT = SCRIPT_PATH.parents[2]
ixi_count = len(list((BUNDLE_ROOT / "preprocessed" / "ixi").glob("*.npz")))
ct_count = len(list((BUNDLE_ROOT / "preprocessed" / "ct_mri").glob("*.npz")))
print(f"Detected BUNDLE_ROOT: {BUNDLE_ROOT}")
print(f"Preprocessed slices ready -> IXI subjects: {ixi_count}, CT-MRI subjects: {ct_count}")
assert ixi_count == 35 and ct_count == 35, f"Expected 35+35 .npz files, got {ixi_count}+{ct_count}"
'''

    cell2_code = '''\
import subprocess
import sys
from pathlib import Path

OUT_DIR = Path("/kaggle/working/nlm_swinfusion_out")
REPOS_ROOT = Path("/kaggle/working/dl_repos")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPOS_ROOT.mkdir(parents=True, exist_ok=True)

cmd = [
    sys.executable,
    "-u",
    str(SCRIPT_PATH),
    "--data-root", str(BUNDLE_ROOT),
    "--repos-root", str(REPOS_ROOT),
    "--out-dir", str(OUT_DIR),
    "--device", "auto",
    "--allow-download",
]
print("Running:", " ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
ret = proc.wait()
if ret != 0:
    raise RuntimeError(f"run_nlm_swinfusion_kaggle.py failed with exit code {ret}")
print("\\nCompleted evaluation ->", OUT_DIR)
'''

    cell3_code = '''\
import json
import shutil
from pathlib import Path
import pandas as pd

OUT_DIR = Path("/kaggle/working/nlm_swinfusion_out")
nlm_sum = pd.read_csv(OUT_DIR / "summary_overall_and_clean.csv")
ref_tbl = pd.read_csv(BUNDLE_ROOT / "results" / "paper_assets" / "final_paper_tables.csv")
ref_tbl = ref_tbl[ref_tbl.section == "external_comparator"].copy()
paired_df = pd.read_csv(OUT_DIR / "paired_vs_a4_soft_newgate.csv")
timing = json.loads((OUT_DIR / "timing_summary.json").read_text(encoding="utf-8"))

metrics = ["qabf", "ssim", "ms_ssim", "vif", "nmi"]
ds_labels = {"ixi": "IXI (n=35)", "ct_mri": "CT-MRI (n=35)"}
m_labels = {"qabf": "QAB/F", "ssim": "SSIM", "ms_ssim": "MS-SSIM", "vif": "VIF", "nmi": "NMI"}

def _row_vals(df, ds, reg, col, val):
    sub = df[(df.dataset == ds) & (df.regime == reg) & (df[col] == val)]
    return {m: float(sub[m].iloc[0]) for m in metrics}

md_lines = ["### Baseline Comparison (NLM + SwinFusion-Med vs SwinFusion-Med vs A4-Soft-NewGate)\\n"]
for ds in ("ixi", "ct_mri"):
    for reg in ("overall", "clean"):
        rows_comp = [
            ("SwinFusion-Med", _row_vals(ref_tbl, ds, reg, "source_method_key", "SwinFusion_Med")),
            ("NLM + SwinFusion-Med", _row_vals(nlm_sum, ds, reg, "method", "NLM_SwinFusion_Med")),
            ("A4-Soft-NewGate (ours)", _row_vals(ref_tbl, ds, reg, "source_method_key", "A4_Soft_NewGate")),
        ]
        best = {m: max(r[1][m] for r in rows_comp) for m in metrics}
        md_lines.append(f"#### {ds_labels[ds]} — {reg.title()}")
        md_lines.append("| Method | QAB/F | SSIM | MS-SSIM | VIF | NMI |")
        md_lines.append("|---|---:|---:|---:|---:|---:|")
        for label, vals in rows_comp:
            cells = [f"**{vals[m]:.4f}**" if abs(vals[m] - best[m]) < 1e-12 else f"{vals[m]:.4f}" for m in metrics]
            md_lines.append(f"| {label} | " + " | ".join(cells) + " |")
        md_lines.append("")

md_lines.append("### Paired Wilcoxon & Holm-Bonferroni Tests (`A4-Soft-NewGate` minus `NLM + SwinFusion-Med`)")
md_lines.append("| Dataset | Regime | Metric | Mean Delta | 95% Bootstrap CI | Wilcoxon p | Holm p | Wins/n |")
md_lines.append("|---|---|---|---:|---:|---:|---:|---:|")
for _, r in paired_df.iterrows():
    ci_s = f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"
    md_lines.append(
        f"| {ds_labels[r['dataset']]} | {r['regime'].title()} | {m_labels[r['metric']]} | "
        f"{r['mean_diff']:+.4f} | {ci_s} | {r['wilcoxon_p']:.3e} | {r['holm_p']:.3e} | {int(r['wins'])}/{int(r['n_cases'])} |"
    )
md_lines.append("")

md_lines.append(f"### Runtime Summary (Device: `{timing['device']}`, CUDA={timing['cuda_available']})")
md_lines.append("| Cohort | Pairs | Total Wall (s) | NLM+Gate Mean (ms) | SwinFusion GPU Mean (ms) | Combined Mean (ms) |")
md_lines.append("|---|---:|---:|---:|---:|---:|")
for t in timing["per_cohort"]:
    md_lines.append(
        f"| {ds_labels[t['dataset']]} | {t['n_pairs']} | {t['wall_total_sec']:.2f} | "
        f"{t['nlm_gate_mean_ms']:.2f} | {t['swinfusion_gpu_mean_ms']:.2f} | {t['combined_mean_ms']:.2f} |"
    )

print("\\n".join(md_lines))

zip_out = shutil.make_archive("/kaggle/working/nlm_swinfusion_results", "zip", root_dir=str(OUT_DIR))
print(f"\\nDownloadable results archive ready: {zip_out}")
'''

    nb = new_notebook(
        cells=[
            intro_md,
            new_code_cell(cell1_code),
            new_code_cell(cell2_code),
            new_code_cell(cell3_code),
        ],
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0",
            },
        },
    )

    nbformat.write(nb, nb_path)
    # Validate JSON load and nbformat schema
    parsed = json.loads(nb_path.read_text(encoding="utf-8"))
    nb_read = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb_read)
    print(f"Created & validated notebook: {nb_path} ({len(parsed['cells'])} cells)")
    return nb_path


def main() -> None:
    build_zip_bundle()
    build_notebook()


if __name__ == "__main__":
    main()
