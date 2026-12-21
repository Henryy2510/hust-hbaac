"""Automated consistency gate verifying README, report.md, report.pdf, and cleanup invariants."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestReportConsistency(unittest.TestCase):
    def test_legacy_buggy_files_removed(self) -> None:
        banned = [
            "model.ipynb",
            "model_v1.ipynb",
            "model_v5_lgb_1.py",
            "model_v6_lgb_1.py",
            "eda1.ipynb",
            "edaa.ipynb",
        ]
        present = [name for name in banned if (REPO_ROOT / name).exists()]
        self.assertEqual(present, [], f"Legacy buggy files still present: {present}")

    def test_headline_metrics_match_outputs(self) -> None:
        proto = json.loads((REPO_ROOT / "outputs/tables/frozen_protocol.json").read_text(encoding="utf-8"))
        test_res = json.loads((REPO_ROOT / "outputs/tables/test_results.json").read_text(encoding="utf-8"))
        cv_df = pd.read_csv(REPO_ROOT / "outputs/tables/cv_model_comparison.csv")
        biz_df = pd.read_csv(REPO_ROOT / "outputs/tables/business_impact.csv")

        self.assertEqual(proto["protocol_sha256"], test_res["protocol_sha256"])

        dev_champ = float(cv_df.iloc[0]["mean_m5_calendar_wrmsse"])
        ho_wr = float(test_res["champion_metrics"]["m5_calendar_wrmsse"])
        ho_d1 = float(test_res["champion_metrics"]["m5_wrmsse_d1_28"])
        ho_d2 = float(test_res["champion_metrics"]["m5_wrmsse_d29_56"])
        ho_rmse = float(test_res["champion_metrics"]["calendar_rmse"])
        ho_mae = float(test_res["champion_metrics"]["calendar_mae"])
        ho_act = float(test_res["champion_metrics"]["active_scale_calendar_wrmsse"])
        sha_prefix = proto["protocol_sha256"][:16]

        champ_biz = biz_df[biz_df["model"] == "champion_v21_ensemble"].iloc[0]
        expected_tokens = [
            f"{dev_champ:.4f}",
            f"{ho_wr:.4f}",
            f"{ho_d1:.4f}",
            f"{ho_d2:.4f}",
            f"{ho_rmse:.4f}",
            f"{ho_mae:.4f}",
            f"{ho_act:.4f}",
            f"{float(champ_biz['wape_pct']):.1f}%",
            sha_prefix,
        ]

        for doc_rel in ("README.md", "report/report.md"):
            text = (REPO_ROOT / doc_rel).read_text(encoding="utf-8")
            for tok in expected_tokens:
                self.assertIn(tok, text, f"Expected exact metric token {tok!r} missing from {doc_rel}")

    def test_pdf_report_exists_and_within_page_limit(self) -> None:
        pdf_path = REPO_ROOT / "report/report.pdf"
        self.assertTrue(pdf_path.is_file(), "report/report.pdf missing")
        self.assertGreater(pdf_path.stat().st_size, 50_000, "report/report.pdf unexpectedly small")

        if shutil.which("pdfinfo") is None:
            self.skipTest("pdfinfo binary not installed; skipping page-count assertion")

        res = subprocess.run(
            ["pdfinfo", str(pdf_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        m = re.search(r"^Pages:\s+(\d+)", res.stdout, re.MULTILINE)
        self.assertIsNotNone(m, "Could not parse page count from pdfinfo output")
        pages = int(m.group(1))
        self.assertLessEqual(pages, 20, f"report/report.pdf has {pages} pages (limit: 20)")


if __name__ == "__main__":
    unittest.main()
