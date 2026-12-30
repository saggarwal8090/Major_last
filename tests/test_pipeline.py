"""
End-to-End Pipeline & Artifact Integrity Verification (after training + evaluation).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def test_audit_manifest_and_zero_protocol_b_leakage():
    manifest_file = PROJECT_ROOT / "data" / "processed" / "pair_manifest.csv"
    audit_file = PROJECT_ROOT / "results" / "data_audit_report.json"
    if not manifest_file.exists() or not audit_file.exists():
        pytest.skip("Dataset manifest/audit not generated yet; run python -m src.train first.")

    df = pd.read_csv(manifest_file)
    assert len(df) >= 1000
    assert set(df["label"].unique()).issubset({0, 1})
    assert {"protocol_a_split", "protocol_b_split", "group_id"}.issubset(df.columns)

    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    proto_b_audit = audit["protocol_b_leakage_audit"]
    assert proto_b_audit["leakage_detected"] is False
    for id_col, stats in proto_b_audit["overlap_by_identity"].items():
        assert stats["unique_leaked_identities"] == 0, f"Leakage found in {id_col}"


def test_evaluation_artifacts_and_calibration_records():
    summary_file = PROJECT_ROOT / "results" / "metrics_summary.json"
    error_file = PROJECT_ROOT / "results" / "error_analysis.json"
    cm_file = PROJECT_ROOT / "results" / "confusion_matrix.png"
    rel_file = PROJECT_ROOT / "results" / "figures" / "reliability_protocol_b.png"
    cmp_file = PROJECT_ROOT / "results" / "figures" / "protocol_a_vs_b_comparison.png"

    if not summary_file.exists():
        pytest.skip("Evaluation artifacts not generated yet; run python -m src.evaluate first.")

    for fig in (cm_file, rel_file, cmp_file):
        assert fig.exists(), f"Missing figure: {fig}"
        assert fig.stat().st_size > 2000

    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    assert len(summary["protocol_a_comparison"]) >= 6
    assert len(summary["protocol_b_comparison"]) >= 6
    assert "protocol_b" in summary["calibration_comparison"]

    err_data = json.loads(error_file.read_text(encoding="utf-8"))
    assert "top_false_negatives_tc06" in err_data
    assert "top_false_positives_tc07" in err_data
