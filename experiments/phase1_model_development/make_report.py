"""Generate the illustrated PDF report and README.md from saved experiment outputs."""

import json
from pathlib import Path

import matplotlib
from PIL import Image as PilImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def register_fonts() -> None:
    font_dir = Path(matplotlib.get_data_path()) / "fonts/ttf"
    fonts = [
        ("DejaVu", "DejaVuSans.ttf"),
        ("DejaVu-Bold", "DejaVuSans-Bold.ttf"),
        ("DejaVu-Oblique", "DejaVuSans-Oblique.ttf"),
        ("DejaVu-BoldOblique", "DejaVuSans-BoldOblique.ttf"),
        ("DejaVuMono", "DejaVuSansMono.ttf"),
    ]
    for name, filename in fonts:
        pdfmetrics.registerFont(TTFont(name, str(font_dir / filename)))
    pdfmetrics.registerFontFamily(
        "DejaVu",
        normal="DejaVu",
        bold="DejaVu-Bold",
        italic="DejaVu-Oblique",
        boldItalic="DejaVuSans-BoldOblique",
    )


def create_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="BodyCustom", fontName="DejaVu", fontSize=10, leading=14, spaceAfter=8, textColor=colors.HexColor("#24374A")))
    styles.add(ParagraphStyle(name="SmallCustom", fontName="DejaVu", fontSize=8, leading=11, spaceAfter=5, textColor=colors.HexColor("#53657A")))
    styles.add(ParagraphStyle(name="TitleCustom", fontName="DejaVu-Bold", fontSize=24, leading=28, spaceAfter=14, textColor=colors.HexColor("#17314B")))
    styles.add(ParagraphStyle(name="HeadCustom", fontName="DejaVu-Bold", fontSize=16, leading=20, spaceAfter=12, textColor=colors.HexColor("#087F8C")))
    return styles


def load_image(name: str, width: float = 510.0) -> Image:
    path = OUT / name
    with PilImage.open(path) as img:
        w, h = img.size
    return Image(str(path), width=width, height=width * h / w)


def styled_table(rows: list[list], widths: list[float], cell_style: ParagraphStyle) -> Table:
    data = [[Paragraph(str(cell), cell_style) for cell in row] for row in rows]
    tbl = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8F1F7")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#A7BACB")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F6F8FA")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return tbl


def draw_footer(canvas, doc) -> None:
    canvas.setStrokeColor(colors.HexColor("#DDE5ED"))
    canvas.line(42, 36, 553, 36)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(42, 23, "FUZZY CT/MRI FUSION  |  GUIDED FILTER + RIDGE  |  NOT CLINICAL VALIDATION")
    canvas.drawRightString(553, 23, str(doc.page))


def build_verdict(summary: dict) -> str:
    gf = summary["summary"]["guided_filter_ridge"]
    n_test = summary["n_test_cases"]
    return (
        f"Guided Filter + Ridge improves held-out Q_AB/F by {gf['delta_vs_tuned_fixed']:+.6f} "
        f"({gf['relative_percent']:+.2f}% relative; {gf['cases_better']}/{n_test} test pairs improved) "
        "over the tuned fixed baseline, whereas alpha-only OLS selectors do not outperform the fixed baseline."
    )


def build_story(summary: dict, models: dict, styles) -> list:
    gf = summary["summary"]["guided_filter_ridge"]
    lo, hi = gf["delta_95pct_case_bootstrap"]
    n_dev = summary["n_development_cases"]
    n_test = summary["n_test_cases"]
    verdict = build_verdict(summary)

    body = lambda text: Paragraph(text, styles["BodyCustom"])
    head = lambda text: Paragraph(text, styles["HeadCustom"])
    small = lambda text: Paragraph(text, styles["SmallCustom"])
    names = {
        "paper_alpha2": "Paper alpha = 2",
        "tuned_fixed": f"Tuned fixed alpha = {summary['fixed_alpha']:g}",
        "contrast_linear": "Contrast-only OLS (alpha)",
        "noise_contrast_linear": "Noise + contrast OLS (alpha)",
        "guided_filter_ridge": "Guided Filter + Ridge (detail)",
    }

    score_rows = [["Method", "Test Q_AB/F", "Mean NMI", "Difference vs fixed"]]
    for key, label in names.items():
        score_rows.append(
            [
                label,
                f"{summary['summary'][key]['qabf']:.6f}",
                f"{summary['summary'][key]['nmi']:.4f}",
                f"{summary['summary'][key]['delta_vs_tuned_fixed']:+.6f}",
            ]
        )

    gf_model = models["models"]["guided_filter_ridge"]
    reg_gf = summary["development_regression_stats"]["guided_filter_ridge"]
    reg_ols = summary["development_regression_stats"]["noise_contrast_linear"]

    coef_rows = [["Feature", "Mean", "Std. deviation", "Ridge coefficient"]]
    for feat_name, mean, sd, weight in zip(
        models["guided_feature_names"],
        gf_model["feature_mean"],
        gf_model["feature_scale"],
        gf_model["coefficients"],
    ):
        coef_rows.append([feat_name, f"{mean:.6f}", f"{sd:.6f}", f"{weight:+.6f}"])
    coef_rows.append(["Intercept", "-", "-", f"{gf_model['intercept']:+.6f}"])

    return [
        small("COMPUTER VISION RESEARCH BENCHMARK  |  REPRODUCIBLE PYTHON IMPLEMENTATION"),
        Paragraph("Guided Filter + Ridge Regression for Fuzzy CT/MRI Fusion", styles["TitleCustom"]),
        body(f"<b>{verdict}</b>"),
        body(
            "We implemented Patel et al. (2025) and tested two ways to adapt it with linear regression: "
            "(1) predicting the base fuzzification parameter alpha via OLS, and (2) predicting per-modality "
            "Guided Filter detail regularization (Li et al., 2013) via closed-form Ridge Regression with an "
            f"excess-noise gate. All models were trained strictly on {n_dev} Train CT/MRI pairs and evaluated on {n_test} held-out Test pairs."
        ),
        styled_table(score_rows, [215, 95, 80, 120], styles["SmallCustom"]),
        Spacer(1, 10),
        body(
            f"Guided Filter + Ridge: <b>{gf['relative_percent']:+.3f}%</b> relative change against tuned fixed. "
            f"95% case-bootstrap interval: <b>[{lo:+.6f}, {hi:+.6f}]</b>. "
            f"Pairs improved/worsened: {gf['cases_better']}/{gf['cases_worse']} out of {n_test}."
        ),
        load_image("results_comparison.png"),
        small("Q_AB/F uses edge weight exponent L=1, reflected Sobel boundaries, and orientation agreement modulo pi against uncorrupted sources."),
        PageBreak(),
        head("01 / Architecture and motivation"),
        load_image("old_vs_new.png"),
        Spacer(1, 10),
        body(
            "In the baseline Patel et al. (2025) formulation, alpha affects only the 2 x 2 base block selection, "
            "while the detail branch selects max(|da|, |db|) independently of alpha. Applying a linear-time O(N) "
            "self-guided filter per modality in the detail branch preserves anatomical edges while smoothing flat noise."
        ),
        styled_table(
            [
                ["Implementation item", "Setting"],
                ["Base formulation", f"Patel et al. (2025), Eqs. 4-16, tuned fixed alpha={summary['fixed_alpha']:g}"],
                ["Detail denoiser", "Self-guided box filter (5 x 5 window, Li et al., 2013) with eps_i = (kappa_i * max(0, noise_i - 0.015))^2"],
                ["Fast features", "Reuses precomputed Gaussian base/detail layers with 2x strided foreground sampling"],
                ["Alpha-only OLS comparators", "Contrast-only and Noise+contrast OLS retained for controlled ablation"],
                ["Regression solver", "Closed-form Ridge Regression (L2=0.5) on 11 symmetric/interaction features"],
            ],
            [145, 365],
            styles["SmallCustom"],
        ),
        PageBreak(),
        head("02 / Single-pass Ridge inference"),
        load_image("linear_training_inference.png"),
        body(
            "Offline development passes search (kappa1, kappa2) over {0, 1, 2, 3, 4} to maximize clean-reference Q_AB/F. "
            "Features are standardized using Train statistics only, and closed-form Ridge Regression predicts per-modality "
            "kappa_i symmetrically using swapped order (f1, f2) and (f2, f1). Below noise_floor=0.015, kappa_i defaults to 0.0."
        ),
        styled_table(coef_rows, [140, 120, 120, 130], styles["SmallCustom"]),
        Spacer(1, 8),
        body(
            f"Development regression fit R^2: noise_contrast_linear OLS = {reg_ols['r2']:.4f} (MSE={reg_ols['mse']:.4f}); "
            f"guided_filter_ridge = {reg_gf['r2']:.4f} (MSE={reg_gf['mse']:.4f})."
        ),
        PageBreak(),
        head("03 / Dataset and leakage controls"),
        body(
            f"Medical-image-fusion-dataset-master (Whole Brain Atlas / AANLIB CT-MRI): {n_dev} Train (development) pairs "
            f"and {n_test} held-out Test pairs across 6 noise conditions."
        ),
        load_image("data_contact_sheet.png", width=440.0),
        styled_table(
            [
                ["Protocol item", "Setting"],
                ["Instances", f"{summary['n_development_instances']} development instances; {summary['n_test_instances']} test instances; {summary['n_test_method_outputs']} test outputs across 5 methods"],
                ["Normalization", "Grayscale uint8 luminance scaled by 1/255 into [0, 1]"],
                ["Noise stress test", "Image-domain Rician corruption applied after normalization; clean references used for metrics"],
            ],
            [115, 395],
            styles["SmallCustom"],
        ),
        PageBreak(),
        head("04 / Visual example and parameter sensitivity"),
        load_image("fusion_example.png"),
        Spacer(1, 8),
        load_image("parameter_sensitivity.png", width=460.0),
        small(f"Held-out example: {summary['example_case']} under 10%/10% added noise."),
        PageBreak(),
        head("05 / Timing, limitations, and reproduction"),
        body(
            f"Measured single-pair ({summary['example_shape']}) CPU median timings (30 repeats after 5 warmups): "
            f"tuned_fixed {summary['timing']['tuned_fixed']['median_ms']:.2f} ms; "
            f"noise_contrast_linear {summary['timing']['noise_contrast_linear']['median_ms']:.2f} ms; "
            f"guided_filter_ridge {summary['timing']['guided_filter_ridge']['median_ms']:.2f} ms."
        ),
        body(
            "<b>Limitations:</b> Evaluation relies on synthetic image-domain Rician stress testing and mathematical "
            "metrics (Q_AB/F, NMI), which do not replace radiologist validation. Fused images should always be reviewed "
            "alongside the original CT and MRI source slices."
        ),
        small(
            "<b>Sources:</b> Patel et al. (2025), Scientific Reports 15:23548 (DOI: 10.1038/s41598-025-07831-8); "
            "Li, Kang, &amp; Hu (2013), IEEE Trans. Image Process. 22(7); Xydeas &amp; Petrovic (2000); Whole Brain Atlas (AANLIB)."
        ),
    ]


def build_readme(summary: dict) -> str:
    gf = summary["summary"]["guided_filter_ridge"]
    ols = summary["summary"]["noise_contrast_linear"]
    con = summary["summary"]["contrast_linear"]
    fixed = summary["summary"]["tuned_fixed"]
    paper = summary["summary"]["paper_alpha2"]
    reg_gf = summary["development_regression_stats"]["guided_filter_ridge"]
    reg_ols = summary["development_regression_stats"]["noise_contrast_linear"]
    lo, hi = gf["delta_95pct_case_bootstrap"]
    n_dev = summary["n_development_cases"]
    n_test = summary["n_test_cases"]
    verdict = build_verdict(summary)

    return f"""# Fuzzy CT/MRI Fusion with Guided Filter and Ridge Regression

## Measured conclusion
{verdict}

- **Held-out `Q_AB/F` ({n_test} Test pairs, {summary['n_test_instances']} instances):**
  - Paper `alpha=2`: `{paper['qabf']:.6f}` (NMI `{paper['nmi']:.4f}`)
  - Development-tuned fixed `alpha={summary['fixed_alpha']:g}`: `{fixed['qabf']:.6f}` (NMI `{fixed['nmi']:.4f}`)
  - Contrast OLS (`alpha`): `{con['qabf']:.6f}` (`{con['relative_percent']:+.3f}%`)
  - Noise + contrast OLS (`alpha`): `{ols['qabf']:.6f}` (`{ols['relative_percent']:+.3f}%`)
  - **Guided Filter + Ridge (`guided_filter_ridge`):** `{gf['qabf']:.6f}` (**`{gf['relative_percent']:+.3f}%`**, NMI `{gf['nmi']:.4f}`, 95% case-bootstrap CI `[{lo:+.6f}, {hi:+.6f}]`, `{gf['cases_better']}/{n_test}` pairs improved)
- **Development regression `R^2`:** OLS (`alpha`) = `{reg_ols['r2']:.4f}` vs Guided Filter Ridge (`kappa`) = `{reg_gf['r2']:.4f}`.
- **CPU inference timing (`{summary['example_shape']}` pair, median over 30 runs):** `tuned_fixed` `{summary['timing']['tuned_fixed']['median_ms']:.2f} ms`, `noise_contrast_linear` `{summary['timing']['noise_contrast_linear']['median_ms']:.2f} ms`, `guided_filter_ridge` `{summary['timing']['guided_filter_ridge']['median_ms']:.2f} ms`.

## Setup on Windows / VS Code
```powershell
py -3.12 -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v test_fusion.py
python infer.py --pair data/TEST_01.npz --slice 0 --output fused.png
```
`infer.py` defaults to `--method guided_filter_ridge` and runs one single-pass prediction and one fusion call with zero parameter search.

## Reproduce experiment
```bash
python prepare_data.py
python experiment.py
python verify_results.py
python make_figures.py
python make_report.py
```

## Data and protocol
- Source dataset: `Medical-image-fusion-dataset-master` (Whole Brain Atlas / AANLIB CT + MRI co-registered pairs).
- Split: native repository partition preserved ({n_dev} `Train` development pairs / {n_test} `Test` held-out pairs).
- Six noise conditions: `clean`, `(0.02, 0.02)`, `(0.05, 0.05)`, `(0.10, 0.10)`, `CT_high (0.10, 0.02)`, `MRI_high (0.02, 0.10)`. Two noise draws per corrupted condition, clean once ({summary['n_development_instances']} development instances / {summary['n_test_instances']} test instances; {summary['n_test_method_outputs']} test outputs across 5 methods).
- All standardization, OLS fits, and Ridge fits (`L2=0.5`) are computed on Train development data only.
- Primary metric: `Q_AB/F` (`L=1`, reflected Sobel, modulo-pi orientation) against uncorrupted sources. Secondary: mean global intensity NMI (64 bins).

## Files
- `prepare_data.py`: converts `Medical-image-fusion-dataset-master` CT/MRI `.jpg` pairs into `[0, 1]` NPZ files, `data/manifest.json`, and `data/split.json`.
- `fusion.py`: baseline IFS fusion, `fast_features()`, `guided_denoise()`, `guided_filter_fusion()`, corruption, and metrics.
- `experiment.py`: development-only fitting, held-out evaluation, raw CSVs, and timing.
- `infer.py`: single-pair inference CLI (`--method guided_filter_ridge`).
- `test_fusion.py`: unit tests for identity, modality symmetry, IFS axioms, numeric checks, guided denoising, and detail independence.
- `verify_results.py`: leakage, replay, and aggregate consistency checks.
- `make_figures.py`, `make_report.py`: generates diagrams, plots, `README.md`, and the PDF report.
- `results/Fuzzy_Fusion_Linear_Regression_Report.pdf`: illustrated evaluation report.
"""


def main() -> None:
    register_fonts()
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    models = json.loads((OUT / "models.json").read_text(encoding="utf-8"))
    styles = create_styles()
    story = build_story(summary, models, styles)

    pdf_path = OUT / "Fuzzy_Fusion_Linear_Regression_Report.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=42,
        leftMargin=42,
        topMargin=35,
        bottomMargin=48,
        title="Fuzzy CT/MRI fusion: Guided Filter + Ridge",
        author="Fuzzy CT/MRI Fusion Project",
    )
    doc.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)

    (ROOT / "README.md").write_text(build_readme(summary), encoding="utf-8")
    print(pdf_path)


if __name__ == "__main__":
    main()
