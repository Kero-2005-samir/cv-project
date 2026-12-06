"""Build 5 genuinely editable Microsoft Word (.docx) figure documents via Word COM automation:
  1. Fig1_NA_SGF_Architecture.docx  (Native DrawingML Word shapes, zones, connectors, arrows, textboxes)
  2. Fig2_Component_Attribution.docx (3 native editable Word Clustered Column Charts + embedded Excel sheets + data table)
  3. Fig3_Weight_Maps_and_Switch_Jumps.docx (6 clean PNG tiles + vector ROI overlays + 2 native XY Line Charts with profile data)
  4. Fig4_Clean_Gate_Separation.docx (2 native editable Word XY Scatter Charts with 840 slice points + tau line + summary table)
  5. Fig5_Qualitative_Comparison.docx (28 individually replaceable image tiles + editable vector ROI frames + editable QAB/F cells)

Also exports each .docx -> verification PDF cleanly so visual layout can be inspected directly.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import win32com.client as win32

REPO_ROOT = Path(__file__).resolve().parents[3]
FIG_ROOT = REPO_ROOT / "paper" / "figures"
EDIT_DIR = FIG_ROOT / "editable_word"
SRC_DIR = FIG_ROOT / "source_data"
PANEL_DIR = SRC_DIR / "panels"
VERIF_DIR = Path(r"C:\Users\Mr\.gemini\antigravity\brain\2967942f-5a86-41b1-8ff6-d89f7df74004\scratch\word_fig_verify")

EDIT_DIR.mkdir(parents=True, exist_ok=True)
VERIF_DIR.mkdir(parents=True, exist_ok=True)

# Office / Word constants (integer literals avoid makepy cache issues)
WD_SAVE_DOCX = 16
WD_SAVE_PDF = 17
WD_ORIENT_LANDSCAPE = 1
WD_ALIGN_LEFT = 0
WD_ALIGN_CENTER = 1
WD_ALIGN_RIGHT = 2
WD_CELL_ALIGN_CENTER = 1

MSO_SHAPE_RECT = 1
MSO_SHAPE_ROUND_RECT = 5
MSO_CONN_STRAIGHT = 1
MSO_ARROW_TRIANGLE = 2
MSO_LINE_SOLID = 1
MSO_LINE_DASH = 4
MSO_LINE_DOT = 2
MSO_TRUE = -1
MSO_FALSE = 0

XL_COLUMN_CLUSTERED = 51
XL_XY_SCATTER = -4169
XL_XY_SCATTER_LINES_NOMARKERS = 75


def bgr(hex_rgb: str) -> int:
    s = hex_rgb.lstrip("#")
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return r + (g << 8) + (b << 16)


def init_doc(word, landscape: bool = True, margin_pt: float = 28.0):
    doc = word.Documents.Add()
    ps = doc.PageSetup
    if landscape:
        ps.Orientation = WD_ORIENT_LANDSCAPE
        ps.PageWidth = 792.0
        ps.PageHeight = 612.0
    else:
        ps.PageWidth = 612.0
        ps.PageHeight = 792.0
    ps.TopMargin = margin_pt
    ps.BottomMargin = margin_pt
    ps.LeftMargin = margin_pt
    ps.RightMargin = margin_pt
    doc.Content.Font.Name = "Calibri"
    doc.Content.Font.Size = 9.5
    return doc


def append_para(doc, text: str, size: float = 10.0, bold: bool = False, italic: bool = False,
                color: str = "#0F172A", align: int = WD_ALIGN_LEFT, space_before: float = 2.0,
                space_after: float = 4.0):
    rng = doc.Content
    rng.Collapse(0)  # wdCollapseEnd
    start = rng.End - 1
    rng.InsertAfter(text + "\r")
    r = doc.Range(start, rng.End - 1)
    r.Font.Name = "Calibri"
    r.Font.Size = size
    r.Font.Bold = -1 if bold else 0
    r.Font.Italic = -1 if italic else 0
    r.Font.Color = bgr(color)
    r.ParagraphFormat.Alignment = align
    r.ParagraphFormat.SpaceBefore = space_before
    r.ParagraphFormat.SpaceAfter = space_after
    return r


def set_cell_text(cell, text: str, size: float = 8.5, bold: bool = False, color: str = "#0F172A",
                  align: int = WD_ALIGN_CENTER, bg_hex: str | None = None):
    rng = cell.Range
    rng.Text = text
    rng.Font.Name = "Calibri"
    rng.Font.Size = size
    rng.Font.Bold = -1 if bold else 0
    rng.Font.Color = bgr(color)
    rng.ParagraphFormat.Alignment = align
    rng.ParagraphFormat.SpaceBefore = 1.0
    rng.ParagraphFormat.SpaceAfter = 1.0
    cell.VerticalAlignment = WD_CELL_ALIGN_CENTER
    if bg_hex:
        cell.Shading.BackgroundPatternColor = bgr(bg_hex)


def hide_table_borders(tbl):
    for b_id in (-1, -2, -3, -4, -5, -6):  # top, left, bottom, right, H, V
        try:
            tbl.Borders(b_id).LineStyle = 0
        except Exception:
            pass


def add_rounded_box(doc, anchor_rng, x: float, y: float, w: float, h: float,
                    title: str, body: str = "", fill: str = "#FFFFFF", border: str = "#334155",
                    lw: float = 1.3, title_color: str = "#0F172A", dash: int = MSO_LINE_SOLID):
    shp = doc.Shapes.AddShape(MSO_SHAPE_ROUND_RECT, x, y, w, h, anchor_rng)
    shp.Adjustments[1] = 0.08
    shp.Fill.Visible = MSO_TRUE
    shp.Fill.ForeColor.RGB = bgr(fill)
    shp.Line.Visible = MSO_TRUE
    shp.Line.ForeColor.RGB = bgr(border)
    shp.Line.Weight = lw
    shp.Line.DashStyle = dash
    tf = shp.TextFrame
    tf.WordWrap = MSO_TRUE
    tf.MarginLeft = 4.0
    tf.MarginRight = 4.0
    tf.MarginTop = 3.0
    tf.MarginBottom = 3.0
    if title and body:
        tf.VerticalAnchor = 3  # middle
        title_soft = title.replace("\n", "\x0b")
        tr = tf.TextRange
        tr.Text = f"{title_soft}\r{body}"
        p1 = tr.Paragraphs(1)
        p1.Alignment = WD_ALIGN_CENTER
        p1.SpaceAfter = 2.5
        p1.Range.Font.Name = "Calibri"
        p1.Range.Font.Size = 8.8
        p1.Range.Font.Bold = MSO_TRUE
        p1.Range.Font.Color = bgr(title_color)
        for pi in range(2, tr.Paragraphs.Count + 1):
            pk = tr.Paragraphs(pi)
            pk.Alignment = WD_ALIGN_CENTER
            pk.SpaceAfter = 1.0
            pk.Range.Font.Name = "Calibri"
            pk.Range.Font.Size = 7.5
            pk.Range.Font.Bold = MSO_FALSE
            pk.Range.Font.Color = bgr("#334155")
    elif title:
        tf.VerticalAnchor = 1  # top
        tr = tf.TextRange
        tr.Text = title
        tr.ParagraphFormat.Alignment = WD_ALIGN_LEFT
        tr.Font.Name = "Calibri"
        tr.Font.Size = 8.5
        tr.Font.Bold = MSO_TRUE
        tr.Font.Color = bgr(title_color)
    return shp


def add_arrow_conn(doc, anchor_rng, x1: float, y1: float, x2: float, y2: float,
                   color: str = "#475569", lw: float = 1.4):
    conn = doc.Shapes.AddLine(x1, y1, x2, y2, anchor_rng)
    conn.Line.ForeColor.RGB = bgr(color)
    conn.Line.Weight = lw
    conn.Line.EndArrowheadStyle = MSO_ARROW_TRIANGLE
    return conn


def save_and_export(doc, docx_path: Path, pdf_path: Path) -> None:
    doc.SaveAs2(str(docx_path), FileFormat=WD_SAVE_DOCX)
    doc.SaveAs2(str(pdf_path), FileFormat=WD_SAVE_PDF)
    doc.Close(False)
    print(f"Saved {docx_path.name} + {pdf_path.name}", flush=True)


# ==============================================================================
# FIGURE 1: NATIVE WORD SHAPES & CONNECTORS ARCHITECTURE DIAGRAM
# ==============================================================================
def build_fig1_architecture(word) -> None:
    doc = init_doc(word, landscape=True, margin_pt=28.0)
    # First paragraph becomes title cleanly
    p0 = doc.Paragraphs(1)
    p0.Range.Text = "Figure 1 \u2014 End-to-End Architecture of Noise-Aware Soft Guided Fusion (NA-SGF)\r"
    p0.Range.Font.Name = "Calibri"
    p0.Range.Font.Size = 11.5
    p0.Range.Font.Bold = MSO_TRUE
    p0.Range.Font.Color = bgr("#0F172A")
    p0.SpaceAfter = 6.0

    # Reserve exact canvas area using a single-cell borderless table (height = 392 pt)
    rng_tbl = doc.Content
    rng_tbl.Collapse(0)
    tbl = doc.Tables.Add(rng_tbl, 1, 1)
    tbl.PreferredWidth = 736.0
    hide_table_borders(tbl)
    row = tbl.Rows(1)
    row.HeightRule = 2  # wdRowHeightExactly
    row.Height = 392.0
    tbl.Cell(1, 1).Range.Text = ""

    # Editable Caption & Source Note below table BEFORE placing Page-anchored shapes
    append_para(
        doc,
        "Caption (Editable): End-to-end architecture of the proposed training-free NA-SGF framework (A4-Soft-NewGate). "
        "Both modalities undergo shared two-scale Gaussian decomposition and low-gradient Immerk\u00e6r 3\u00d73 Laplacian MAD noise gating "
        "(N2, q=25%, \u03c4=0.015), feeding edge-aligned guided soft base fusion (S2) and excess-noise-gated self-guided detail filtering (A4). "
        "Source swapping permutes both branches symmetrically.",
        size=9.0, italic=False, color="#1E293B", space_before=8.0, space_after=3.0,
    )
    append_para(
        doc,
        "Editable Object Note: All boxes, zone containers, arrows, connectors, equations, and labels above are native Word DrawingML shapes.",
        size=8.0, italic=True, color="#64748B", space_before=0.0, space_after=0.0,
    )

    doc.Repaginate()
    # Anchor all shapes to Paragraph 1 in Page coordinates; set Left/Top AFTER Relative*Position!
    anchor = doc.Paragraphs(1).Range
    OX = 28.0   # left page margin (792 - 2*28 = 736 pt usable width)
    OY = 58.0   # directly below title paragraph

    def rel_box(x, y, w, h, title, body="", fill="#FFFFFF", border="#334155", lw=1.3, tcol="#0F172A", dash=MSO_LINE_SOLID):
        px, py = OX + float(x), OY + float(y)
        shp = add_rounded_box(doc, anchor, px, py, float(w), float(h), title, body, fill, border, lw, tcol, dash)
        shp.RelativeHorizontalPosition = 1  # wdRelativeHorizontalPositionPage
        shp.RelativeVerticalPosition = 1    # wdRelativeVerticalPositionPage
        shp.WrapFormat.Type = 3             # wdWrapNone
        try:
            shp.LayoutInCell = 0
        except Exception:
            pass
        shp.Left = px
        shp.Top = py
        shp.Width = float(w)
        shp.Height = float(h)
        return shp

    def rel_arr(x1, y1, x2, y2, col="#475569", lw=1.5):
        px1, py1 = OX + float(x1), OY + float(y1)
        px2, py2 = OX + float(x2), OY + float(y2)
        c = add_arrow_conn(doc, anchor, px1, py1, px2, py2, col, lw)
        c.RelativeHorizontalPosition = 1  # wdRelativeHorizontalPositionPage
        c.RelativeVerticalPosition = 1    # wdRelativeVerticalPositionPage
        c.WrapFormat.Type = 3             # wdWrapNone
        try:
            c.LayoutInCell = 0
        except Exception:
            pass
        c.Left = min(px1, px2)
        c.Top = min(py1, py2)
        c.Width = abs(px2 - px1)
        c.Height = abs(py2 - py1)
        return c

    # Dashed Zone Boxes (created first so z-order is behind foreground cards & arrows)
    rel_box(236, 4, 386, 174, "  Base Fusion Branch (Edge-Aligned Soft Weights S2)", "",
            fill="#EFF6FF", border="#93C5FD", lw=1.2, tcol="#1D4ED8", dash=MSO_LINE_DASH)
    rel_box(236, 194, 386, 184, "  Detail Branch (Training-Free Clean-Gated Self-Guided Filtering A4)", "",
            fill="#F0FDFA", border="#5EEAD4", lw=1.2, tcol="#0F766E", dash=MSO_LINE_DASH)

    # Col 1: Inputs
    rel_box(4, 34, 88, 120, "Inputs I\u2081, I\u2082",
            "Registered pair\n[0, 1]\n(T1/T2, CT/MRI)",
            fill="#F1F5F9", border="#475569")

    # Col 2: Decomposition & Noise Gate
    rel_box(112, 34, 108, 120, "Two-Scale\nDecomposition",
            "B\u1d62 = G_\u03c3 * I\u1d62\nD\u1d62 = I\u1d62 \u2212 B\u1d62\n(\u03c3 = 1.0, 5\u00d75)",
            fill="#FFFFFF", border="#334155")

    rel_box(112, 204, 108, 146, "Low-Grad Noise\nGate (N2, q=25%)",
            "Smooth FG (|\u2207B\u1d62| \u2264 Q\u2082\u2085)\nImmerk\u00e6r 3\u00d73 MAD \u03c3\u0302\u1d62\ne\u1d62 = max(0, \u03c3\u0302\u1d62 \u2212 \u03c4)\nShared \u03c4 = 0.015",
            fill="#FEF3C7", border="#D97706", lw=1.6, tcol="#92400E")

    # Col 3 Top: Base branch
    rel_box(248, 36, 114, 116, "Noise-Corrected Score",
            "v\u1d62 = Var\u2085\u00d7\u2085(B\u1d62)\ns\u1d62 = max(0, v\u1d62 \u2212 \u03b3 e\u1d62\u00b2)\nP\u2081 = 1[s\u2081 > s\u2082]",
            fill="#FFFFFF", border="#2563EB", tcol="#1E40AF")

    rel_box(378, 36, 134, 116, "Guided Soft Weights (S2)",
            "W\u1d62 = GF(B\u1d62, P\u1d62; r_b=2, \u03b5_b=10\u207b\u00b3)\nw\u2081 = (W\u2081+10\u207b\u2078)/(W\u2081+W\u2082+2\u00b710\u207b\u2078)\nSymmetric & edge-aligned",
            fill="#DBEAFE", border="#1D4ED8", lw=1.5, tcol="#1E3A8A")

    rel_box(528, 44, 84, 100, "Soft Base",
            "B_F = w\u2081B\u2081 + w\u2082B\u2082\n(w\u2082 = 1 \u2212 w\u2081)",
            fill="#FFFFFF", border="#2563EB", tcol="#1E40AF")

    # Col 3 Bottom: Detail branch
    rel_box(248, 222, 114, 116, "Clean-Gate Decision",
            "Clean (e\u1d62=0): D\u0303\u1d62 = D\u1d62\nNoisy (e\u1d62>0): \u03b5\u1d62 = (\u03ba_fix e\u1d62)\u00b2\n\u03ba_fix \u2208 {3.0, 5.0}",
            fill="#FFFFFF", border="#0D9488", tcol="#115E59")

    rel_box(378, 222, 134, 116, "Self-Guided Detail Filter",
            "5\u00d75 local linear filter on D\u1d62\nD\u0303\u1d62 = U\u2085(a\u1d62)D\u1d62 + U\u2085(b\u1d62)\na\u1d62 = v\u1d62\u1d48 / (v\u1d62\u1d48 + \u03b5\u1d62)",
            fill="#CCFBF1", border="#0F766E", lw=1.5, tcol="#115E59")

    rel_box(528, 230, 84, 100, "Max-Abs Detail",
            "D_F = D\u0303_{k*}\nk* = argmax\u1d62 |D\u0303\u1d62|",
            fill="#FFFFFF", border="#0D9488", tcol="#115E59")

    # Ridge ablation italic note
    note_px, note_py = OX + 250.0, OY + 350.0
    note_shp = doc.Shapes.AddTextbox(1, note_px, note_py, 360.0, 22.0, anchor)
    note_shp.RelativeHorizontalPosition = 1
    note_shp.RelativeVerticalPosition = 1
    note_shp.WrapFormat.Type = 3
    try:
        note_shp.LayoutInCell = 0
    except Exception:
        pass
    note_shp.Left = note_px
    note_shp.Top = note_py
    note_shp.Width = 360.0
    note_shp.Height = 22.0
    note_shp.Line.Visible = MSO_FALSE
    note_shp.Fill.Visible = MSO_FALSE
    nt = note_shp.TextFrame.TextRange
    nt.Text = "Ridge ablation comparator (A5-Soft-NewGate): \u03ba(\u03c6\u1d62) from 11-feature Ridge (overfits OOD 15% Rician noise)"
    nt.Font.Name = "Calibri"
    nt.Font.Size = 7.5
    nt.Font.Italic = MSO_TRUE
    nt.Font.Color = bgr("#475569")
    nt.ParagraphFormat.Alignment = WD_ALIGN_CENTER

    # Col 4: Fused Output
    rel_box(636, 112, 92, 152, "Fused Output\n(NA-SGF)",
            "F = clip(B_F + D_F, 0, 1)\n\n\u2022 Training-free\n\u2022 Order-symmetric\n\u2022 36.4 ms CPU (256\u00b2)",
            fill="#DCFCE7", border="#15803D", lw=1.7, tcol="#14532D")

    # Arrows
    rel_arr(92, 94, 112, 94)                         # Inputs -> Decomp
    rel_arr(48, 154, 112, 265)                        # Inputs -> Noise Gate
    rel_arr(166, 154, 166, 204)                       # Decomp -> Noise Gate
    rel_arr(220, 94, 248, 94)                         # B_i -> Base score
    rel_arr(220, 134, 248, 255)                       # D_i -> Detail clean gate
    rel_arr(220, 245, 248, 120, col="#D97706")        # e_i -> Base score
    rel_arr(220, 280, 248, 280, col="#D97706")        # e_i -> Detail gate
    rel_arr(362, 94, 378, 94, col="#2563EB")          # Base score -> S2
    rel_arr(512, 94, 528, 94, col="#2563EB")          # S2 -> Soft Base
    rel_arr(362, 280, 378, 280, col="#0D9488")        # Clean gate -> Filter
    rel_arr(512, 280, 528, 280, col="#0D9488")        # Filter -> MaxAbs
    rel_arr(612, 94, 636, 164, col="#15803D")         # Soft Base -> Output
    rel_arr(612, 280, 636, 212, col="#15803D")        # MaxAbs -> Output

    save_and_export(doc, EDIT_DIR / "Fig1_NA_SGF_Architecture.docx", VERIF_DIR / "Fig1_verify.pdf")


# ==============================================================================
# HELPER: POPULATE EXCEL WORKBOOK FOR NATIVE WORD CHARTS
# ==============================================================================
def open_chart_sheet(chart):
    for attempt in range(8):
        try:
            cd = chart.ChartData
            cd.Activate()
            time.sleep(0.8 + 0.3 * attempt)
            wb = cd.Workbook
            xl = wb.Application
            ws = wb.Worksheets(1)
            sname = str(ws.Name)
            _ = ws.Cells(1, 1).Value
            return xl, wb, ws, sname
        except Exception:
            time.sleep(0.6)
    cd = chart.ChartData
    cd.Activate()
    time.sleep(1.2)
    wb = cd.Workbook
    ws = wb.Worksheets(1)
    return wb.Application, wb, ws, str(ws.Name)


def add_roi_overlay_on_picture(doc, ish_pic, x0: int, y0: int, csz: int, img_pt: float,
                               prof_y: int | None = None, color_hex: str = "#F43F5E") -> None:
    """Place editable native DrawingML vector ROI rectangle (and optional dashed scanline)
    aligned exactly over an inserted inline picture using true Page coordinates."""
    r0 = doc.Range(ish_pic.Range.Start, ish_pic.Range.Start)
    px = float(r0.Information(5))  # wdHorizontalPositionRelativeToPage
    py = float(r0.Information(6))  # wdVerticalPositionRelativeToPage
    scale = img_pt / 256.0
    rx = px + x0 * scale
    ry = py + y0 * scale
    rw = csz * scale
    rh = csz * scale
    anchor_page = doc.Paragraphs(1).Range
    roi_shp = doc.Shapes.AddShape(MSO_SHAPE_RECT, rx, ry, rw, rh, anchor_page)
    roi_shp.RelativeHorizontalPosition = 1  # wdRelativeHorizontalPositionPage
    roi_shp.RelativeVerticalPosition = 1    # wdRelativeVerticalPositionPage
    roi_shp.Left = rx
    roi_shp.Top = ry
    roi_shp.Fill.Visible = MSO_FALSE
    roi_shp.Line.ForeColor.RGB = bgr(color_hex)
    roi_shp.Line.Weight = 1.2
    if prof_y is not None:
        ly = py + prof_y * scale
        line_shp = doc.Shapes.AddLine(rx, ly, rx + rw, ly, anchor_page)
        line_shp.RelativeHorizontalPosition = 1
        line_shp.RelativeVerticalPosition = 1
        line_shp.Left = rx
        line_shp.Top = ly
        line_shp.Line.ForeColor.RGB = bgr(color_hex)
        line_shp.Line.DashStyle = MSO_LINE_DASH
        line_shp.Line.Weight = 1.1


def populate_chart_columns(chart, headers: list[str], rows: list[list], chart_title: str,
                           y_title: str, series_colors: list[str], y_min: float | None = None,
                           y_max: float | None = None) -> None:
    _xl, wb, ws, _sname = open_chart_sheet(chart)
    ws.Cells.ClearContents()

    n_rows = len(rows) + 1
    n_cols = len(headers)
    for c_idx, h in enumerate(headers, 1):
        ws.Cells(1, c_idx).Value = h
    for r_idx, row in enumerate(rows, 2):
        for c_idx, val in enumerate(row, 1):
            ws.Cells(r_idx, c_idx).Value = val

    col_letter = chr(ord("A") + n_cols - 1)
    try:
        ws.ListObjects(1).Resize(ws.Range(f"A1:{col_letter}{n_rows}"))
    except Exception:
        pass
    chart.SetSourceData(f"='{ws.Name}'!$A$1:${col_letter}${n_rows}")

    chart.HasTitle = True
    chart.ChartTitle.Text = chart_title
    chart.ChartTitle.Font.Name = "Calibri"
    chart.ChartTitle.Font.Size = 9.5
    chart.ChartTitle.Font.Bold = True

    chart.HasLegend = True
    chart.Legend.Position = -4160  # xlTop
    chart.Legend.Font.Size = 7.5

    ax_x = chart.Axes(1)
    ax_x.TickLabelPosition = -4134  # xlTickLabelPositionLow (below negative bars!)
    ax_x.TickLabels.Font.Size = 7.5
    ax_y = chart.Axes(2)
    ax_y.HasTitle = True
    ax_y.AxisTitle.Text = y_title
    ax_y.AxisTitle.Font.Size = 8.0
    ax_y.TickLabels.Font.Size = 7.5
    ax_y.TickLabels.NumberFormat = "0.000"
    if y_min is not None:
        ax_y.MinimumScale = y_min
    if y_max is not None:
        ax_y.MaximumScale = y_max

    for s_idx, col_hex in enumerate(series_colors, 1):
        try:
            ser = chart.SeriesCollection(s_idx)
            ser.Format.Fill.ForeColor.RGB = bgr(col_hex)
            ser.Format.Line.ForeColor.RGB = bgr("#1E293B")
            ser.Format.Line.Weight = 0.5
        except Exception:
            pass
    wb.Close(False)


# ==============================================================================
# FIGURE 2: COMPONENT ATTRIBUTION & RIDGE GENERALIZATION DELTA (NATIVE CHARTS)
# ==============================================================================
def build_fig2_attribution(word) -> None:
    df_st = pd.read_csv(SRC_DIR / "fig2_component_attribution_data.csv")
    df_od = pd.read_csv(SRC_DIR / "fig2_ood_ridge_delta.csv")

    doc = init_doc(word, landscape=True, margin_pt=24.0)
    p0 = doc.Paragraphs(1)
    p0.Range.Text = "Figure 2 — Updated Component Attribution and Ridge OOD Generalization Delta (Overall Mixture)\r"
    p0.Range.Font.Name = "Calibri"
    p0.Range.Font.Size = 11.0
    p0.Range.Font.Bold = MSO_TRUE
    p0.SpaceAfter = 4.0

    # Layout table: 1 row, 3 columns holding 3 native editable Word Clustered Column Charts
    rng_tbl = doc.Content
    rng_tbl.Collapse(0)
    tbl = doc.Tables.Add(rng_tbl, 1, 3)
    tbl.PreferredWidth = 744.0
    hide_table_borders(tbl)
    for ci in range(1, 4):
        tbl.Columns(ci).Width = 248.0

    cohorts = ["BraTS Test (n=16)", "IXI MRI (n=35)", "CT-MRI (n=35)"]
    colors = ["#2563EB", "#059669", "#D97706"]
    stages = list(dict.fromkeys(df_st["stage"].tolist()))
    short_stages = [s.split(" ")[0] for s in stages]

    rows_dq = []
    rows_ds = []
    for st, sh in zip(stages, short_stages):
        sub = df_st[df_st["stage"] == st].set_index("dataset_label")
        rows_dq.append([sh] + [round(float(sub.loc[c, "delta_qabf"]), 6) for c in cohorts])
        rows_ds.append([sh] + [round(float(sub.loc[c, "delta_ssim"]), 6) for c in cohorts])

    metrics_ood = [("qabf", "QAB/F"), ("ssim", "SSIM"), ("ms_ssim", "MS-SSIM"), ("vif", "VIF"), ("nmi", "NMI")]
    rows_ood = []
    for mk, mlbl in metrics_ood:
        sub = df_od[df_od["metric"] == mk].set_index("dataset_label")
        rows_ood.append([mlbl] + [round(float(sub.loc[c, "delta_ridge_minus_nasgf"]), 6) for c in cohorts])

    chart_specs = [
        (1, "(a) Stage ΔQAB/F Attribution", "ΔQAB/F", rows_dq, -0.05, 0.25),
        (2, "(b) Stage ΔSSIM Attribution", "ΔSSIM", rows_ds, -0.04, 0.12),
        (3, "(c) Ridge Delta (A5 − NA-SGF)", "Metric Delta", rows_ood, -0.025, 0.010),
    ]
    for ci, tit, ylbl, rdata, ymin, ymax in chart_specs:
        c_rng = tbl.Cell(1, ci).Range
        c_rng.Text = ""
        ish = doc.InlineShapes.AddChart2(-1, XL_COLUMN_CLUSTERED, c_rng)
        ish.Width = 240.0
        ish.Height = 235.0
        populate_chart_columns(ish.Chart, ["Stage/Metric"] + cohorts, rdata, tit, ylbl, colors, ymin, ymax)

    # Compact verified summary table below charts (source numbers directly editable in Word)
    append_para(
        doc,
        "Embedded OOD Ridge Delta Values (A5-Soft-NewGate minus Training-Free NA-SGF):",
        size=8.8, bold=True, color="#0F172A", space_before=4.0, space_after=2.0,
    )
    rng_dt = doc.Content
    rng_dt.Collapse(0)
    dtbl = doc.Tables.Add(rng_dt, 4, 6)
    dtbl.Style = "Table Grid"
    dtbl.PreferredWidth = 744.0
    hdrs = ["Cohort", "QAB/F Delta", "SSIM Delta", "MS-SSIM Delta", "VIF Delta", "NMI Delta"]
    for j, h in enumerate(hdrs, 1):
        set_cell_text(dtbl.Cell(1, j), h, size=8.0, bold=True, bg_hex="#F1F5F9")
    for r_i, c_lbl in enumerate(cohorts, 2):
        set_cell_text(dtbl.Cell(r_i, 1), c_lbl, size=8.0, bold=True, align=WD_ALIGN_LEFT)
        sub = df_od[df_od["dataset_label"] == c_lbl].set_index("metric")
        for c_j, (mk, _) in enumerate(metrics_ood, 2):
            v = float(sub.loc[mk, "delta_ridge_minus_nasgf"])
            set_cell_text(dtbl.Cell(r_i, c_j), f"{v:+.4f}", size=8.0,
                          color="#B91C1C" if v < -0.005 else "#0F172A")

    append_para(
        doc,
        "Caption (Editable): Updated component attribution on the finalized pipeline across BraTS Test (n=16), IXI (n=35), and CT-MRI (n=35). "
        "(a, b) Stage-by-stage overall ΔQAB/F and ΔSSIM increments along the training-free chain (A0->A1->A2->A4->S2->N2), ending with the Ridge ablation step (A4->A5). "
        "(c) External generalization delta (A5-Soft-NewGate minus training-free NA-SGF) across all five metrics, illustrating Ridge multi-metric OOD degradation on IXI "
        "under unseen 15% Rician corruption (66.7% active detail filtering vs. 100.0% for NA-SGF).",
        size=8.8, color="#1E293B", space_before=4.0, space_after=2.0,
    )
    append_para(
        doc,
        "Editable Object Note: All three bar charts above are native Word/Excel charts with embedded numerical worksheets (right-click -> Edit Data).",
        size=7.8, italic=True, color="#64748B", space_before=0.0, space_after=0.0,
    )

    save_and_export(doc, EDIT_DIR / "Fig2_Component_Attribution.docx", VERIF_DIR / "Fig2_verify.pdf")


# ==============================================================================
# FIGURE 3: WEIGHT MAPS + VECTOR ROI OVERLAYS + NATIVE 1D PROFILE CHARTS
# ==============================================================================
def build_fig3_jumps(word) -> None:
    df_sum = pd.read_csv(SRC_DIR / "fig3_weight_map_summary.csv").set_index("case")
    df_ixi = pd.read_csv(SRC_DIR / "fig3_switch_boundary_profiles_ixi002.csv")
    df_ct = pd.read_csv(SRC_DIR / "fig3_switch_boundary_profiles_sub01.csv")

    doc = init_doc(word, landscape=True, margin_pt=22.0)
    p0 = doc.Paragraphs(1)
    p0.Range.Text = "Figure 3 — Base Source-Weight Maps (w1) and 1D Switch-Boundary Intensity Profiles\r"
    p0.Range.Font.Name = "Calibri"
    p0.Range.Font.Size = 11.0
    p0.Range.Font.Bold = MSO_TRUE
    p0.SpaceAfter = 4.0

    # Grid table: 3 rows x 6 cols (Label, A1, A5, NA-SGF, Colorbar, Native 1D Profile XY Chart)
    rng_t = doc.Content
    rng_t.Collapse(0)
    tbl = doc.Tables.Add(rng_t, 3, 6)
    tbl.Style = "Table Grid"
    tbl.PreferredWidth = 748.0
    col_w = [78.0, 122.0, 122.0, 122.0, 42.0, 262.0]
    for ci, w in enumerate(col_w, 1):
        tbl.Columns(ci).Width = w

    headers = ["Case", "A1 (Raw LV)", "A5 (Hard WTA)", "NA-SGF (Ours)", "Scale", "1D Intensity Profile (Native Editable Chart)"]
    for ci, h in enumerate(headers, 1):
        set_cell_text(tbl.Cell(1, ci), h, size=8.5, bold=True, bg_hex="#F1F5F9")

    case_rows = [
        (2, "IXI002", "IXI002\nT1 10% /\nT2 2%\nRician", df_ixi,
         df_sum.loc["IXI002"]),
        (3, "sub01", "CT-MRI sub-01\nCT 10% /\nMRI 2%\nRician", df_ct,
         df_sum.loc["sub01"]),
    ]

    pending_overlays = []
    for r_i, tag, clbl, prof_df, meta in case_rows:
        set_cell_text(tbl.Cell(r_i, 1), clbl, size=8.0, bold=True, bg_hex="#F8FAFC")
        img_size_pt = 108.0
        y0, x0, csz = int(meta["roi_y0"]), int(meta["roi_x0"]), int(meta["roi_size"])
        py = int(meta["prof_y"])
        wt_cols = [
            (2, "a1_raw", f"FG Wt = {meta['fg_wt_a1']:.3f}"),
            (3, "a5_hard", f"FG Wt = {meta['fg_wt_a5_hard']:.3f}"),
            (4, "na_sgf", f"FG Wt = {meta['fg_wt_na_sgf']:.3f}"),
        ]
        for ci, mkey, sub_lbl in wt_cols:
            cell = tbl.Cell(r_i, ci)
            p_cap = cell.Range
            p_cap.Text = sub_lbl + "\r"
            p_cap.Font.Name = "Calibri"
            p_cap.Font.Size = 7.8
            p_cap.Font.Bold = MSO_TRUE
            p_cap.ParagraphFormat.Alignment = WD_ALIGN_CENTER
            p_cap.ParagraphFormat.SpaceAfter = 1.0

            # Inline borderless tile at end of cell (paragraph 2 inside cell.Range)
            rng_pic = cell.Range.Paragraphs(2).Range
            tile_path = PANEL_DIR / f"fig3_{tag}_w_{mkey}.png"
            ish_p = doc.InlineShapes.AddPicture(str(tile_path), False, True, rng_pic)
            ish_p.Width = img_size_pt
            ish_p.Height = img_size_pt
            pending_overlays.append((ish_p, x0, y0, csz, img_size_pt, py))

        # Colorbar cell
        cb_cell = tbl.Cell(r_i, 5)
        cb_rng = cb_cell.Range
        cb_rng.Text = ""
        cb_ish = doc.InlineShapes.AddPicture(str(PANEL_DIR / "fig3_colorbar_viridis.png"), False, True, cb_rng)
        cb_ish.Height = 112.0
        cb_ish.Width = 28.0
        cb_cell.VerticalAlignment = WD_CELL_ALIGN_CENTER

        # Col 6: Native Editable Word XY Profile Line Chart
        ch_cell = tbl.Cell(r_i, 6)
        ch_rng = ch_cell.Range
        ch_rng.Text = ""
        ish_c = doc.InlineShapes.AddChart2(-1, XL_XY_SCATTER_LINES_NOMARKERS, ch_rng)
        ish_c.Width = 252.0
        ish_c.Height = 138.0
        ch = ish_c.Chart
        _xl, wb, ws, ws_name = open_chart_sheet(ch)
        ws.Cells.ClearContents()
        rows_2d = [["Column x", "A5 (hard)", "NA-SGF (ours)"]] + [
            [int(r["col_x"]), round(float(r["a5_hard_intensity"]), 5), round(float(r["na_sgf_intensity"]), 5)]
            for _, r in prof_df.iterrows()
        ]
        n_r = len(rows_2d)
        ws.Range(f"A1:C{n_r}").Value = rows_2d
        while ch.SeriesCollection().Count > 0:
            ch.SeriesCollection(1).Delete()
        for si, (col_l, sname, scol, sw) in enumerate([
            ("B", "A5 (hard)", "#DC2626", 1.5),
            ("C", "NA-SGF (ours)", "#0F766E", 1.8),
        ], 1):
            ser = ch.SeriesCollection().NewSeries()
            ser.Name = sname
            ser.XValues = f"='{ws_name}'!$A$2:$A${n_r}"
            ser.Values = f"='{ws_name}'!${col_l}$2:${col_l}${n_r}"
            ser.Format.Line.Visible = MSO_TRUE
            ser.Format.Line.ForeColor.RGB = bgr(scol)
            ser.Format.Line.Weight = sw
        ch.HasTitle = True
        ch.ChartTitle.Text = (
            f"Row y={py}: Jump {meta['peak_jump_hard']:.3f} -> {meta['jump_na_sgf_at_peak']:.3f} "
            f"(-{meta['peak_jump_reduction_pct']:.0f}%)"
        )
        ch.ChartTitle.Font.Size = 8.2
        ch.ChartTitle.Font.Bold = True
        ch.HasLegend = True
        ch.Legend.Position = -4160  # top
        ch.Legend.Font.Size = 7.2
        ax_x = ch.Axes(1)
        ax_x.MinimumScale = int(prof_df["col_x"].min())
        ax_x.MaximumScale = int(prof_df["col_x"].max())
        ax_x.TickLabels.Font.Size = 7.0
        ax_x.HasTitle = True
        ax_x.AxisTitle.Text = f"Col x (row y={py})"
        ax_x.AxisTitle.Font.Size = 7.2
        ax_y = ch.Axes(2)
        ax_y.MinimumScale = 0.0
        ax_y.MaximumScale = 1.05
        ax_y.TickLabels.Font.Size = 7.0
        ax_y.HasTitle = True
        ax_y.AxisTitle.Text = "Intensity"
        ax_y.AxisTitle.Font.Size = 7.2
        try:
            wb.Close(False)
        except Exception:
            pass

    # Second pass after table + charts are settled so page coordinates are final
    doc.Repaginate()
    for ish_p, x0, y0, csz, img_size_pt, py in pending_overlays:
        add_roi_overlay_on_picture(doc, ish_p, x0, y0, csz, img_size_pt, prof_y=py, color_hex="#F43F5E")

    append_para(
        doc,
        "Caption (Editable): Base source-weight maps and 1D switch-boundary intensity profiles on IXI002 (top) and CT-MRI sub-01 (bottom). "
        "A1 (raw LV) over-weights noise in background and parenchyma; A5 (hard WTA) suppresses noise but induces sharp binary seams producing peak 1D boundary jumps "
        "of 0.863 and 0.831; NA-SGF produces smooth edge-aligned weights cutting peak 1D jumps by 92% (0.072) and 86% (0.115).",
        size=8.8, color="#1E293B", space_before=4.0, space_after=2.0,
    )
    append_para(
        doc,
        "Editable Object Note: Each weight-map tile is an independent replaceable image with vector DrawingML ROI box/scanline overlays; both 1D profiles are native Word XY charts with embedded 64-point intensity profiles.",
        size=7.8, italic=True, color="#64748B", space_before=0.0, space_after=0.0,
    )

    save_and_export(doc, EDIT_DIR / "Fig3_Weight_Maps_and_Switch_Jumps.docx", VERIF_DIR / "Fig3_verify.pdf")


# ==============================================================================
# FIGURE 4: CLEAN-GATE NOISE PROXY DISTRIBUTIONS (NATIVE WORD SCATTER CHARTS)
# ==============================================================================
def build_fig4_clean_gate(word) -> None:
    df = pd.read_csv(SRC_DIR / "fig4_clean_gate_distributions.csv")
    df_sum = pd.read_csv(SRC_DIR / "fig4_clean_gate_summary.csv")

    doc = init_doc(word, landscape=True, margin_pt=24.0)
    p0 = doc.Paragraphs(1)
    p0.Range.Text = "Figure 4 — Clean-Slice vs. 2%-Noise Proxy Distributions (N0 vs. N2 q=25%, τ = 0.015)\r"
    p0.Range.Font.Name = "Calibri"
    p0.Range.Font.Size = 11.0
    p0.Range.Font.Bold = MSO_TRUE
    p0.SpaceAfter = 4.0

    # Side-by-side layout table with 2 native Word XY Scatter Charts
    rng_t = doc.Content
    rng_t.Collapse(0)
    tbl = doc.Tables.Add(rng_t, 1, 2)
    tbl.PreferredWidth = 744.0
    hide_table_borders(tbl)
    tbl.Columns(1).Width = 372.0
    tbl.Columns(2).Width = 372.0

    rng_jit = np.random.default_rng(123)
    groups = [
        ("N0", "Clean", 1.0, "#DC2626"),
        ("N0", "2% Rician", 2.0, "#F97316"),
        ("N2 (q=25%)", "Clean", 3.3, "#0F766E"),
        ("N2 (q=25%)", "2% Rician", 4.3, "#2563EB"),
    ]

    for col_i, (ds_k, title_txt) in enumerate([
        ("ixi", "IXI T1 MRI (105 Slices: 35 Subjects × 3)"),
        ("ct_mri", "External CT–MRI: MRI Channel (105 Slices: 35 Subjects × 3)"),
    ], 1):
        c_rng = tbl.Cell(1, col_i).Range
        c_rng.Text = ""
        ish = doc.InlineShapes.AddChart2(-1, XL_XY_SCATTER, c_rng)
        ish.Width = 362.0
        ish.Height = 242.0
        ch = ish.Chart
        _xl, wb, ws, ws_name = open_chart_sheet(ch)
        ws.Cells.ClearContents()

        # Populate 2D array in one fast COM call (10 columns: 4*(X,Y) + X_tau, Y_tau)
        sub_ds = df[df["dataset"] == ds_k]
        max_len = 106
        grid = [[None] * 10 for _ in range(max_len)]
        for gi, (est, cond, xpos, col_hex) in enumerate(groups):
            vals = sub_ds[(sub_ds["estimator"] == est) & (sub_ds["condition"] == cond)]["noise_proxy"].values
            jit = rng_jit.uniform(-0.16, 0.16, size=len(vals))
            cx, cy = 2 * gi, 2 * gi + 1
            grid[0][cx] = f"X_{est}_{cond}"
            grid[0][cy] = f"{est} | {cond}"
            for k, (xv, yv) in enumerate(zip(xpos + jit, vals), 1):
                grid[k][cx] = round(float(xv), 4)
                grid[k][cy] = round(float(yv), 6)
        grid[0][8], grid[0][9] = "X_tau", "Gate tau = 0.015"
        grid[1][8], grid[1][9] = 0.5, 0.015
        grid[2][8], grid[2][9] = 4.8, 0.015
        ws.Range(f"A1:J{max_len}").Value = grid

        # Clear default series and add exact XY series
        while ch.SeriesCollection().Count > 0:
            ch.SeriesCollection(1).Delete()

        for gi, (est, cond, xpos, col_hex) in enumerate(groups):
            cx_l = chr(ord("A") + 2 * gi)
            cy_l = chr(ord("A") + 2 * gi + 1)
            ser = ch.SeriesCollection().NewSeries()
            ser.Name = f"{est} ({cond})"
            ser.XValues = f"='{ws_name}'!${cx_l}$2:${cx_l}${max_len}"
            ser.Values = f"='{ws_name}'!${cy_l}$2:${cy_l}${max_len}"
            ser.MarkerStyle = 8  # xlMarkerStyleCircle
            ser.MarkerSize = 4
            ser.Format.Fill.ForeColor.RGB = bgr(col_hex)
            ser.Format.Line.Visible = MSO_FALSE
            ser.MarkerBackgroundColor = bgr(col_hex)
            ser.MarkerForegroundColor = bgr(col_hex)

        ser_tau = ch.SeriesCollection().NewSeries()
        ser_tau.Name = "Gate threshold τ = 0.015"
        ser_tau.XValues = f"='{ws_name}'!$I$2:$I$3"
        ser_tau.Values = f"='{ws_name}'!$J$2:$J$3"
        ser_tau.MarkerStyle = -4142  # xlMarkerStyleNone
        ser_tau.Format.Line.Visible = MSO_TRUE
        ser_tau.Format.Line.ForeColor.RGB = bgr("#0F172A")
        ser_tau.Format.Line.Weight = 1.6
        ser_tau.Format.Line.DashStyle = MSO_LINE_DASH

        ch.HasTitle = True
        ch.ChartTitle.Text = title_txt
        ch.ChartTitle.Font.Size = 9.2
        ch.ChartTitle.Font.Bold = True
        ch.HasLegend = True
        ch.Legend.Position = -4160  # top
        ch.Legend.Font.Size = 7.2

        ax_x = ch.Axes(1)
        ax_x.MinimumScale = 0.5
        ax_x.MaximumScale = 4.8
        ax_x.HasTitle = True
        ax_x.AxisTitle.Text = "Group Position (1: N0 Clean | 2: N0 2% | 3.3: N2 Clean | 4.3: N2 2%)"
        ax_x.AxisTitle.Font.Size = 7.5
        ax_x.TickLabels.Font.Size = 7.5

        ax_y = ch.Axes(2)
        ax_y.MinimumScale = 0.0
        ax_y.MaximumScale = 0.055 if ds_k == "ixi" else 0.045
        if col_i == 1:
            ax_y.HasTitle = True
            ax_y.AxisTitle.Text = "Estimated Noise Proxy \u03c3\u0302"
            ax_y.AxisTitle.Font.Size = 8.0
        else:
            ax_y.HasTitle = False
        ax_y.TickLabels.Font.Size = 7.5
        ax_y.TickLabels.NumberFormat = "0.000"
        try:
            _xl.CalculateFull()
        except Exception:
            pass
        time.sleep(0.5)
        ch.Refresh()
        try:
            wb.Close(True)
        except Exception:
            pass
        time.sleep(0.5)
        ch.Refresh()

    # Editable Summary Table directly beneath scatter charts
    append_para(
        doc,
        "Slice-Level Noise Proxy Summary (n = 105 slices per cohort, threshold τ = 0.015):",
        size=8.8, bold=True, color="#0F172A", space_before=4.0, space_after=2.0,
    )
    rng_st = doc.Content
    rng_st.Collapse(0)
    stbl = doc.Tables.Add(rng_st, len(df_sum) + 1, 8)
    stbl.Style = "Table Grid"
    stbl.PreferredWidth = 744.0
    shdrs = ["Cohort", "Estimator", "Condition", "Mean σ̂", "Median σ̂", "P05", "P95", "Slices > τ (%)"]
    for ci, h in enumerate(shdrs, 1):
        set_cell_text(stbl.Cell(1, ci), h, size=8.0, bold=True, bg_hex="#F1F5F9")
    for ri, (_, r) in enumerate(df_sum.iterrows(), 2):
        set_cell_text(stbl.Cell(ri, 1), str(r["dataset_label"]), size=7.8, align=WD_ALIGN_LEFT)
        set_cell_text(stbl.Cell(ri, 2), str(r["estimator"]), size=7.8, bold=True)
        set_cell_text(stbl.Cell(ri, 3), str(r["condition"]), size=7.8)
        set_cell_text(stbl.Cell(ri, 4), f"{r['mean']:.4f}", size=7.8)
        set_cell_text(stbl.Cell(ri, 5), f"{r['median']:.4f}", size=7.8)
        set_cell_text(stbl.Cell(ri, 6), f"{r['p05']:.4f}", size=7.8)
        set_cell_text(stbl.Cell(ri, 7), f"{r['p95']:.4f}", size=7.8)
        set_cell_text(stbl.Cell(ri, 8), f"{r['pct_gt_tau']:.1f}%", size=7.8, bold=True,
                      color="#0F766E" if (r["estimator"].startswith("N2") and r["condition"]=="Clean") else "#0F172A")

    append_para(
        doc,
        "Caption (Editable): Distribution of noise proxy estimates σ̂ on unperturbed clean vs. 2% Rician test slices (n=105 slices each) "
        "for IXI T1 MRI (left) and external CT-MRI MRI channel (right) at τ = 0.015. N2 (q=25%) eliminates cortical texture inflation and cleanly separates clean anatomy from low-level noise.",
        size=8.6, color="#1E293B", space_before=4.0, space_after=2.0,
    )
    append_para(
        doc,
        "Editable Object Note: Both plots are native Word XY Scatter charts embedding all 840 slice measurements in their Excel workbooks.",
        size=7.6, italic=True, color="#64748B", space_before=0.0, space_after=0.0,
    )

    save_and_export(doc, EDIT_DIR / "Fig4_Clean_Gate_Separation.docx", VERIF_DIR / "Fig4_verify.pdf")
    # Sync <c:numCache> in chart1.xml & chart2.xml directly from embedded XLSX sheets, then re-export verification PDF cleanly
    sync_fig4_caches_and_reexport(word, EDIT_DIR / "Fig4_Clean_Gate_Separation.docx", VERIF_DIR / "Fig4_verify.pdf")


def sync_fig4_caches_and_reexport(word, docx_path: Path, pdf_path: Path) -> None:
    import io, re, zipfile, xml.etree.ElementTree as ET
    import openpyxl

    with zipfile.ZipFile(docx_path, "r") as zin:
        files = {n: zin.read(n) for n in zin.namelist()}

    chart_pairs = [
        ("word/charts/chart1.xml", "word/embeddings/Microsoft_Excel_Worksheet.xlsx"),
        ("word/charts/chart2.xml", "word/embeddings/Microsoft_Excel_Worksheet1.xlsx"),
    ]
    NS = "http://schemas.openxmlformats.org/drawingml/2006/chart"
    ET.register_namespace("c", NS)
    ET.register_namespace("a", "http://schemas.openxmlformats.org/drawingml/2006/main")
    ET.register_namespace("r", "http://schemas.openxmlformats.org/officeDocument/2006/relationships")

    for c_xml, x_xlsx in chart_pairs:
        if c_xml not in files or x_xlsx not in files:
            continue
        wb = openpyxl.load_workbook(io.BytesIO(files[x_xlsx]), data_only=True)
        ws = wb.active
        xml_txt = files[c_xml].decode("utf-8")

        def rebuild_cache(match: re.Match) -> str:
            ref = match.group(1)  # e.g. Sheet1!$A$2:$A$106
            m = re.search(r"\$([A-Z]+)\$(\d+):\$([A-Z]+)\$(\d+)", ref)
            if not m:
                return match.group(0)
            col_l, r1, _, r2 = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
            vals = [ws[f"{col_l}{r}"].value for r in range(r1, r2 + 1) if ws[f"{col_l}{r}"].value is not None]
            pts = "".join(f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>' for i, v in enumerate(vals))
            return (
                f'<c:numRef><c:f>{ref}</c:f>'
                f'<c:numCache><c:formatCode>General</c:formatCode><c:ptCount val="{len(vals)}"/>{pts}</c:numCache>'
                f'</c:numRef>'
            )

        xml_new = re.sub(r"<c:numRef><c:f>([^<]+)</c:f>.*?</c:numRef>", rebuild_cache, xml_txt, flags=re.DOTALL)
        files[c_xml] = xml_new.encode("utf-8")

    with zipfile.ZipFile(docx_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in files.items():
            zout.writestr(name, data)

    d = word.Documents.Open(str(docx_path))
    d.SaveAs2(str(pdf_path), FileFormat=WD_SAVE_PDF)
    d.Close(False)
    print(f"Synced Fig4 OOXML chart caches & re-exported {pdf_path.name}", flush=True)


# ==============================================================================
# FIGURE 5: QUALITATIVE COMPARISON + EDITABLE ROIS & INDIVIDUALLY REPLACEABLE PANELS
# ==============================================================================
def build_fig5_qualitative(word) -> None:
    df_m = pd.read_csv(SRC_DIR / "fig5_qualitative_metrics.csv").set_index("case")

    doc = init_doc(word, landscape=True, margin_pt=20.0)
    p0 = doc.Paragraphs(1)
    p0.Range.Text = "Figure 5 — Qualitative Comparison with 64×64 Zoomed ROI Insets (IXI002 & CT–MRI sub-01)\r"
    p0.Range.Font.Name = "Calibri"
    p0.Range.Font.Size = 11.0
    p0.Range.Font.Bold = MSO_TRUE
    p0.SpaceAfter = 3.0

    # 5 rows x 8 cols: Row 1 headers, Row 2 IXI Full, Row 3 IXI ROI, Row 4 CT-MRI Full, Row 5 CT-MRI ROI
    rng_t = doc.Content
    rng_t.Collapse(0)
    tbl = doc.Tables.Add(rng_t, 5, 8)
    tbl.Style = "Table Grid"
    tbl.PreferredWidth = 752.0
    col_w = [72.0, 97.0, 97.0, 97.0, 97.0, 97.0, 97.0, 98.0]
    for ci, w in enumerate(col_w, 1):
        tbl.Columns(ci).Width = w

    headers = [
        "Case / View", "Clean Ref 1", "Noisy Source 1\n(10% Rician)", "Noisy Source 2\n(2% Rician)",
        "GFF", "SwinFusion-Med", "A5 (hard)", "NA-SGF (ours)"
    ]
    for ci, h in enumerate(headers, 1):
        set_cell_text(tbl.Cell(1, ci), h, size=8.0, bold=True,
                      color="#0F766E" if ci == 8 else "#0F172A",
                      bg_hex="#CCFBF1" if ci == 8 else "#F1F5F9")

    panels_spec = [
        ("clean_ref1", None, False),
        ("noisy_src1", None, False),
        ("noisy_src2", None, False),
        ("gff", "qabf_gff", True),
        ("swinfusion", "qabf_swinfusion", False),  # extracted full already contains SwinFusion grid ROI box
        ("a5_hard", "qabf_a5_hard", True),
        ("na_sgf", "qabf_na_sgf", True),
    ]

    case_blocks = [
        (2, 3, "IXI002", "IXI Brain MRI\nIXI002\nT1 10% / T2 2%", "64×64 ROI\nZoom"),
        (4, 5, "sub01", "External CT–MRI\nsub-01\nCT 10% / MRI 2%", "64×64 ROI\nZoom"),
    ]

    img_pt = 84.0
    pending_fig5_rois = []
    for r_full, r_zoom, tag, lbl_f, lbl_z in case_blocks:
        meta = df_m.loc[tag]
        y0, x0, csz = int(meta["roi_y0"]), int(meta["roi_x0"]), int(meta["roi_size"])
        set_cell_text(tbl.Cell(r_full, 1), lbl_f, size=7.8, bold=True, bg_hex="#F8FAFC")
        set_cell_text(tbl.Cell(r_zoom, 1), lbl_z, size=7.8, bold=True, color="#475569", bg_hex="#F8FAFC")

        for ci, (pkey, qcol, add_roi_rect) in enumerate(panels_spec, 2):
            # Full panel cell (editable metric label + replaceable image + vector ROI overlay)
            cf = tbl.Cell(r_full, ci)
            if qcol is not None:
                lbl_top = f"QAB/F = {meta[qcol]:.3f}\r"
            else:
                lbl_top = "\r"
            cf.Range.Text = lbl_top
            cf.Range.Paragraphs(1).Range.Font.Name = "Calibri"
            cf.Range.Paragraphs(1).Range.Font.Size = 7.4
            cf.Range.Paragraphs(1).Range.Font.Bold = MSO_TRUE
            cf.Range.Paragraphs(1).Range.Font.Color = bgr("#0F766E" if ci == 8 else "#1E293B")
            cf.Range.ParagraphFormat.Alignment = WD_ALIGN_CENTER
            cf.Range.ParagraphFormat.SpaceAfter = 1.0

            rng_pic = cf.Range.Paragraphs(2).Range
            ish_f = doc.InlineShapes.AddPicture(str(PANEL_DIR / f"fig5_{tag}_{pkey}_full.png"), False, True, rng_pic)
            ish_f.Width = img_pt
            ish_f.Height = img_pt

            if add_roi_rect:
                pending_fig5_rois.append((ish_f, x0, y0, csz, img_pt))

            # Zoomed ROI cell with editable color-coded frame
            cz = tbl.Cell(r_zoom, ci)
            cz.Range.Text = ""
            cz.Range.ParagraphFormat.Alignment = WD_ALIGN_CENTER
            ish_z = doc.InlineShapes.AddPicture(str(PANEL_DIR / f"fig5_{tag}_{pkey}_roi.png"), False, True, cz.Range)
            ish_z.Width = img_pt
            ish_z.Height = img_pt
            # Apply cell border highlight around ROI zoom (teal for NA-SGF, red otherwise)
            frame_col = bgr("#0F766E" if ci == 8 else "#EF4444")
            for b_id in (-1, -2, -3, -4):
                try:
                    cz.Borders(b_id).LineStyle = 1
                    cz.Borders(b_id).LineWidth = 12 if ci == 8 else 8  # 1.5pt / 1.0pt
                    cz.Borders(b_id).Color = frame_col
                except Exception:
                    pass

    doc.Repaginate()
    for ish_f, x0, y0, csz, im_pt in pending_fig5_rois:
        add_roi_overlay_on_picture(doc, ish_f, x0, y0, csz, im_pt, prof_y=None, color_hex="#EF4444")

    append_para(
        doc,
        "Caption (Editable): Qualitative comparison with 64×64 zoomed ROI insets (red boxes) on two representative external asymmetric test pairs: "
        "Top (IXI002, T1 10% / T2 2% Rician); Bottom (CT-MRI sub-01, CT 10% / MRI 2% Rician). GFF and SwinFusion-Med transmit heavy source grain into fused tissue, "
        "and A5 (hard) produces hard-switching block/ring artifacts inside the ROI, whereas NA-SGF preserves sharp boundaries smoothly and suppresses corruption.",
        size=8.6, color="#1E293B", space_before=4.0, space_after=2.0,
    )
    append_para(
        doc,
        "Editable Object Note: Every full image and 64×64 ROI crop above is an individually replaceable Word panel; ROI red boxes, table frames, QAB/F metrics, column headers, and caption are independently editable.",
        size=7.6, italic=True, color="#64748B", space_before=0.0, space_after=0.0,
    )

    save_and_export(doc, EDIT_DIR / "Fig5_Qualitative_Comparison.docx", VERIF_DIR / "Fig5_verify.pdf")


def main() -> None:
    import sys
    targets = set(a.lower() for a in sys.argv[1:]) if len(sys.argv) > 1 else {"fig1", "fig2", "fig3", "fig4", "fig5"}
    word = win32.DispatchEx("Word.Application")
    time.sleep(1.5)
    word.Visible = True
    word.DisplayAlerts = 0
    try:
        if "fig1" in targets:
            build_fig1_architecture(word)
        if "fig2" in targets:
            build_fig2_attribution(word)
        if "fig3" in targets:
            build_fig3_jumps(word)
        if "fig4" in targets:
            build_fig4_clean_gate(word)
        if "fig5" in targets:
            build_fig5_qualitative(word)
    finally:
        word.Quit(False)
    print("Editable Word figures built successfully for:", sorted(targets), flush=True)


if __name__ == "__main__":
    main()
