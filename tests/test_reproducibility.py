"""End-to-end reproducibility tests for frozen SHA256 lock, manifests, and archived CSV consistency."""

from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path

from src.fusion import FROZEN_CONFIG_SHA256, GFRidgeModel, verify_frozen_config_parity

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestReproducibility(unittest.TestCase):
    def test_frozen_config_sha256_and_domains(self) -> None:
        report = verify_frozen_config_parity(REPO_ROOT / "configs" / "frozen_final_model.json")
        self.assertTrue(report["disk_file_checked"])
        self.assertEqual(report["sha256"], FROZEN_CONFIG_SHA256)

        m_brats = GFRidgeModel.from_frozen("brats")
        m_ixi = GFRidgeModel.from_frozen("ixi")
        self.assertEqual(m_brats.gamma, m_ixi.gamma)
        self.assertEqual(m_brats.ridge_model["intercept"], m_ixi.ridge_model["intercept"])

    def test_cohort_manifests_disjoint_and_complete(self) -> None:
        mdir = REPO_ROOT / "data" / "manifests"
        ixi = json.loads((mdir / "ixi_manifest.json").read_text(encoding="utf-8"))
        ct = json.loads((mdir / "ct_mri_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(ixi["included"]), 35)
        self.assertEqual(len(ct["included"]), 35)

        b_split = json.loads((mdir / "brats_split.json").read_text(encoding="utf-8"))
        b_conf = json.loads((mdir / "brats_confirmatory_split.json").read_text(encoding="utf-8"))
        self.assertEqual(len(b_conf["confirmatory"]), 16)
        self.assertFalse((set(b_split["development"]) | set(b_split["test"])) & set(b_conf["confirmatory"]))

    def test_archived_results_consistency_and_nonempty(self) -> None:
        res_dir = REPO_ROOT / "results"
        empty = [p for p in res_dir.rglob("*") if p.is_file() and p.stat().st_size == 0]
        self.assertEqual(empty, [])

        for cohort, expected_qabf in (("ixi", 0.524062), ("ct_mri", 0.562660)):
            with (res_dir / "tables" / f"phase3b_{cohort}_overall.csv").open(encoding="utf-8") as h:
                rows = {r["method"]: float(r["qabf"]) for r in csv.DictReader(h)}
            self.assertAlmostEqual(rows["A5_B2_GF_Ridge"], expected_qabf, places=5)

            with (res_dir / "tables" / f"phase3b_{cohort}_noisy_bias.csv").open(encoding="utf-8") as h:
                bias_rows = list(csv.DictReader(h))
            self.assertEqual(len(bias_rows), 14)

        with (res_dir / "tables" / "phase4a_external_overall_summary.csv").open(encoding="utf-8") as h:
            p4a = {(r["dataset"], r["method"]): float(r["qabf"]) for r in csv.DictReader(h)}
        self.assertEqual(len(p4a), 16)
        self.assertAlmostEqual(p4a[("ixi", "A5_B2_GF_Ridge")], 0.524062, places=5)
        self.assertAlmostEqual(p4a[("ct_mri", "A5_B2_GF_Ridge")], 0.562660, places=5)

        with (res_dir / "tables" / "phase4b_source_map_cohort_summary.csv").open(encoding="utf-8") as h:
            p4b = {r["dataset"] for r in csv.DictReader(h)}
        self.assertEqual(p4b, {"brats_confirmatory", "ct_mri", "ixi"})
        self.assertEqual(len(list((res_dir / "figures" / "phase4b").glob("*.png"))), 6)

        for cohort in ("ixi", "ct_mri"):
            with (res_dir / "tables" / f"phase4c_{cohort}_noisy_bias_full.csv").open(encoding="utf-8") as h:
                p4c = list(csv.DictReader(h))
            self.assertEqual(len(p4c), 14)
        with (res_dir / "tables" / "phase4c_archive_nmi_parity.csv").open(encoding="utf-8") as h:
            self.assertEqual(len(list(csv.DictReader(h))), 28)

    def test_v5_numerical_audit_sources_and_status(self) -> None:
        audit_csv = REPO_ROOT / "archive" / "legacy_gf_ridge_audits" / "GF-Ridge_V5_Numerical_Audit.csv"
        if not audit_csv.exists():
            audit_csv = REPO_ROOT / "paper" / "audits" / "GF-Ridge_V5_Numerical_Audit.csv"
        self.assertTrue(audit_csv.exists(), f"Missing V5 audit CSV: {audit_csv}")
        with audit_csv.open(encoding="utf-8") as h:
            rows = list(csv.DictReader(h))
        self.assertEqual(len(rows), 368)
        self.assertTrue(all(r["status"] == "PASS" for r in rows))
        sources = {r["source"] for r in rows}
        self.assertEqual(len(sources), 30)
        for rel in sources:
            target = REPO_ROOT / rel
            self.assertTrue(target.exists() and target.stat().st_size > 0, f"Missing audited source: {rel}")

    def test_final_na_sgf_submission_assets_and_gff_diagnostic(self) -> None:
        paper_dir = REPO_ROOT / "paper"
        for rel in (
            "NA-SGF_Final_Manuscript.tex",
            "NA-SGF_Final_Manuscript.pdf",
            "NA-SGF_Final_Manuscript.docx",
            "references.bib",
            "figures/editable_word/Fig1_NA_SGF_Architecture.docx",
            "figures/editable_word/Fig2_Component_Attribution.docx",
            "figures/editable_word/Fig3_Weight_Maps_and_Switch_Jumps.docx",
            "figures/editable_word/Fig4_Clean_Gate_Separation.docx",
            "figures/editable_word/Fig5_Qualitative_Comparison.docx",
            "figures/FIGURE_PROVENANCE.md",
        ):
            p = paper_dir / rel
            self.assertTrue(p.exists() and p.stat().st_size > 0, f"Missing finalized NA-SGF asset: {p}")

        gff_csv = REPO_ROOT / "results" / "patient_scores" / "GF-Ridge_GFF_NMI_Diagnostic.csv"
        self.assertTrue(gff_csv.exists() and gff_csv.stat().st_size > 0)
        with gff_csv.open(encoding="utf-8-sig") as h:
            gff_rows = list(csv.DictReader(h))
        self.assertEqual(len(gff_rows), 840)


if __name__ == "__main__":
    unittest.main()
