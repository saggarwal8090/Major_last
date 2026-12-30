"""
Post-Training Evaluation, Calibration Figures & Error Analysis Pipeline.

Implements Report Sections 4.10, 4.12, 5.4, 5.5, and Table 5.3:
  - Reads measured results from results/full_experiment_results.json and
    manifest records from data/processed/pair_manifest.csv.
  - Generates confusion matrix & reliability diagram PNGs (uncalibrated vs
    temperature-scaled) for Protocol A and Protocol B.
  - Produces structured Error Analysis (TC-06 false negatives on mismatched pairs
    and TC-07 false positives on valid pairs) with diagnostic failure tags.
  - Exports a clean UI-ready summary JSON (results/metrics_summary.json) without
    ever fabricating unmeasured outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration import (
    plot_confusion_matrix_figure,
    plot_reliability_diagram,
)


def classify_error_tags(row: pd.Series, cos_sim: float, pred_prob: float) -> List[str]:
    tags: List[str] = []
    caption = str(row.get("caption", ""))
    w = int(row.get("image_width", 256) or 256)
    h = int(row.get("image_height", 256) or 256)
    mtype = str(row.get("mismatch_type", ""))

    if len(caption.split()) <= 7:
        tags.append("short_or_generic_caption")
    if w < 150 or h < 150:
        tags.append("low_resolution_image")
    if any(ch.isdigit() for ch in caption):
        tags.append("numeric_or_date_claim_invisible_in_pixels")
    if row["label"] == 1 and cos_sim >= 0.23:
        tags.append("misleadingly_high_clip_similarity")
    if row["label"] == 1 and "same_topic" in mtype:
        tags.append("hard_within_topic_mismatch")
    if row["label"] == 0 and cos_sim < 0.19:
        tags.append("abstract_caption_or_visually_generic_pair")
    if abs(pred_prob - 0.5) >= 0.30:
        tags.append("high_confidence_error")
    if not tags:
        tags.append("contextual_ambiguity")
    return tags


def generate_comparison_chart(
    protocol_a_models: Dict[str, Any],
    protocol_b_models: Dict[str, Any],
    output_path: Path,
) -> None:
    model_order = [
        ("clip_cosine", "CLIP Cosine"),
        ("text_only", "Text-Only\n(Control)"),
        ("image_only", "Image-Only\n(Control)"),
        ("clip_fusion_concat_only", "Concat\n[zt;zv]"),
        ("clip_fusion_no_sim", "No-Sim\n[zt;zv;*]"),
        ("clip_fusion_mlp", "CLIP Fusion\n(1537-d)"),
        ("bert_clip_alignment", "MPNet+CLIP\nAligned"),
        ("low_rank_bilinear_fusion", "Low-Rank\nBilinear"),
    ]
    labels, f1_a, f1_b = [], [], []
    for mid, label in model_order:
        if mid in protocol_a_models and mid in protocol_b_models:
            labels.append(label)
            f1_a.append(protocol_a_models[mid]["multiseed_summary"]["macro_f1"]["mean"])
            f1_b.append(protocol_b_models[mid]["multiseed_summary"]["macro_f1"]["mean"])

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=180)
    ax.bar(x - width / 2, f1_a, width, label="Protocol A (Standard Split)", color="#3B82F6")
    ax.bar(x + width / 2, f1_b, width, label="Protocol B (Group-Disjoint Split)", color="#0F766E")

    ax.set_ylabel("Macro F1 Score", fontsize=11)
    ax.set_title("Protocol A vs Protocol B: Baselines, Shortcut Controls & Ablations", fontsize=12, weight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    for idx, (va, vb) in enumerate(zip(f1_a, f1_b)):
        ax.text(idx - width / 2, va + 0.015, f"{va:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(idx + width / 2, vb + 0.015, f"{vb:.2f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_evaluation_and_error_analysis(
    full_results_path: Path = Path("results/full_experiment_results.json"),
    manifest_path: Path = Path("data/processed/pair_manifest.csv"),
    results_dir: Path = Path("results"),
) -> Dict[str, Any]:
    if not full_results_path.exists():
        raise FileNotFoundError(f"Run training first: {full_results_path} not found.")

    full_record = json.loads(full_results_path.read_text(encoding="utf-8"))
    manifest_df = pd.read_csv(manifest_path).set_index("pair_id")
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Confusion matrices & reliability plots for primary model across Protocol A & B
    for proto_key in ("protocol_a", "protocol_b"):
        rep = full_record["protocols"][proto_key]["models"]["clip_fusion_mlp"]["representative_run"]
        cm_cal = rep["calibrated_test_metrics"]
        cm_uncal = rep["uncalibrated_test_metrics"]

        plot_confusion_matrix_figure(
            cm_cal["confusion_matrix"]["matrix"],
            figures_dir / f"confusion_matrix_{proto_key}.png",
            title=f"CLIP Fusion MLP ({proto_key.upper().replace('_', ' ')}) | Acc={cm_cal['accuracy']*100:.1f}%, MacroF1={cm_cal['macro_f1']*100:.1f}%",
        )
        plot_reliability_diagram(
            uncal_rel=cm_uncal["reliability"],
            cal_rel=cm_cal["reliability"],
            uncal_ece=cm_uncal["ece"],
            cal_ece=cm_cal["ece"],
            output_path=figures_dir / f"reliability_{proto_key}.png",
            title=f"Calibration Reliability ({proto_key.upper().replace('_', ' ')}, T={rep['temperature_scaling']['temperature']:.2f})",
        )

    # Keep canonical results/confusion_matrix.png pointing to Protocol B (leakage-safe test)
    prod_rep = full_record["protocols"]["protocol_b"]["models"]["clip_fusion_mlp"]["representative_run"]
    plot_confusion_matrix_figure(
        prod_rep["calibrated_test_metrics"]["confusion_matrix"]["matrix"],
        results_dir / "confusion_matrix.png",
        title=f"CLIP Fusion MLP (Group-Disjoint Test) | Acc={prod_rep['calibrated_test_metrics']['accuracy']*100:.1f}%",
    )

    # 2. Protocol A vs Protocol B comparison bar chart
    generate_comparison_chart(
        full_record["protocols"]["protocol_a"]["models"],
        full_record["protocols"]["protocol_b"]["models"],
        figures_dir / "protocol_a_vs_b_comparison.png",
    )

    # 3. Error Analysis on Protocol B test set (Report Sec 4.12, 5.5, TC-06 & TC-07)
    cos_run = full_record["protocols"]["protocol_b"]["models"]["clip_cosine"]["single_run"]
    cos_by_pid = dict(zip(cos_run["test_pair_ids"], cos_run["test_cos_sim"]))

    test_ids = prod_rep["test_pair_ids"]
    test_labels = prod_rep["test_labels"]
    test_probs = prod_rep["test_probs_cal"]
    thresh = prod_rep["threshold_selection"]["optimal_threshold"]

    false_positives: List[Dict[str, Any]] = []
    false_negatives: List[Dict[str, Any]] = []
    tag_counts: Dict[str, int] = {}

    for pid, y_true, y_prob in zip(test_ids, test_labels, test_probs):
        y_pred = 1 if y_prob >= thresh else 0
        if y_pred == y_true:
            continue
        row = manifest_df.loc[pid]
        cos_val = float(cos_by_pid.get(pid, 0.0))
        tags = classify_error_tags(row, cos_val, float(y_prob))
        for t in tags:
            tag_counts[t] = tag_counts.get(t, 0) + 1

        entry = {
            "pair_id": pid,
            "caption": str(row["caption"]),
            "image_path": str(row["image_path"]),
            "topic": str(row.get("topic", "")),
            "mismatch_type": str(row.get("mismatch_type", "")),
            "true_label": int(y_true),
            "pred_label": int(y_pred),
            "calibrated_mismatch_prob": round(float(y_prob), 4),
            "clip_cosine_similarity": round(cos_val, 4),
            "error_type": "False Positive (Matched flagged as Mismatched - TC-07)" if y_true == 0 else "False Negative (Mismatched missed as Matched - TC-06)",
            "tags": tags,
        }
        if y_true == 0:
            false_positives.append(entry)
        else:
            false_negatives.append(entry)

    false_positives.sort(key=lambda x: x["calibrated_mismatch_prob"], reverse=True)
    false_negatives.sort(key=lambda x: x["calibrated_mismatch_prob"])

    error_report = {
        "evaluated_split": "protocol_b_test (group-disjoint)",
        "total_test_samples": len(test_ids),
        "threshold": thresh,
        "total_errors": len(false_positives) + len(false_negatives),
        "false_positive_count": len(false_positives),
        "false_negative_count": len(false_negatives),
        "error_tag_frequencies": dict(sorted(tag_counts.items(), key=lambda kv: kv[1], reverse=True)),
        "top_false_negatives_tc06": false_negatives[:15],
        "top_false_positives_tc07": false_positives[:15],
    }
    (results_dir / "error_analysis.json").write_text(json.dumps(error_report, indent=2), encoding="utf-8")

    # 4. Compact UI/API-ready summary (never leaks training/test individual labels!)
    def _compact_table(proto_key: str) -> List[Dict[str, Any]]:
        rows = []
        for mid, mdata in full_record["protocols"][proto_key]["models"].items():
            agg = mdata["multiseed_summary"]
            spec = mdata["spec"]
            rep_m = (
                mdata["single_run"]["test_metrics"]
                if mid == "clip_cosine"
                else mdata["representative_run"]["calibrated_test_metrics"]
            )
            rows.append({
                "model_id": mid,
                "name": spec["name"],
                "category": spec["category"],
                "legitimate_pair_judgement": spec["legitimate_pair_judgement"],
                "n_seeds": agg["n_seeds"],
                "accuracy": agg.get("accuracy"),
                "macro_f1": agg.get("macro_f1"),
                "pos_precision": agg.get("pos_precision"),
                "pos_recall": agg.get("pos_recall"),
                "pos_f1": agg.get("pos_f1"),
                "roc_auc": agg.get("roc_auc"),
                "pr_auc": agg.get("pr_auc"),
                "brier_score": agg.get("brier_score"),
                "ece": agg.get("ece"),
                "representative_confusion_matrix": rep_m["confusion_matrix"],
                "representative_latency_ms": rep_m.get("inference_ms_per_sample"),
            })
        return rows

    ui_summary = {
        "positive_class_convention": "1 = Mismatched / Falsified, 0 = Matched / Pristine",
        "audit_summary": full_record["audit_summary"],
        "production_bundle": full_record["production_bundle"],
        "protocol_a_comparison": _compact_table("protocol_a"),
        "protocol_b_comparison": _compact_table("protocol_b"),
        "calibration_comparison": {
            proto_key: {
                "temperature": full_record["protocols"][proto_key]["models"]["clip_fusion_mlp"]["representative_run"]["temperature_scaling"]["temperature"],
                "val_nll_before": full_record["protocols"][proto_key]["models"]["clip_fusion_mlp"]["representative_run"]["temperature_scaling"]["val_nll_before"],
                "val_nll_after": full_record["protocols"][proto_key]["models"]["clip_fusion_mlp"]["representative_run"]["temperature_scaling"]["val_nll_after"],
                "test_uncalibrated": {
                    k: full_record["protocols"][proto_key]["models"]["clip_fusion_mlp"]["representative_run"]["uncalibrated_test_metrics"][k]
                    for k in ("ece", "confidence_ece", "brier_score", "nll", "reliability")
                },
                "test_calibrated": {
                    k: full_record["protocols"][proto_key]["models"]["clip_fusion_mlp"]["representative_run"]["calibrated_test_metrics"][k]
                    for k in ("ece", "confidence_ece", "brier_score", "nll", "reliability")
                },
            }
            for proto_key in ("protocol_a", "protocol_b")
        },
        "cosine_separation_protocol_b": cos_run["cosine_separation"],
        "error_analysis_overview": {
            "total_test_samples": error_report["total_test_samples"],
            "total_errors": error_report["total_errors"],
            "false_positive_count": error_report["false_positive_count"],
            "false_negative_count": error_report["false_negative_count"],
            "error_tag_frequencies": error_report["error_tag_frequencies"],
            "sample_false_negatives": error_report["top_false_negatives_tc06"][:5],
            "sample_false_positives": error_report["top_false_positives_tc07"][:5],
        },
    }
    (results_dir / "metrics_summary.json").write_text(json.dumps(ui_summary, indent=2), encoding="utf-8")
    print(f"[Eval] Generated figures, error_analysis.json, and metrics_summary.json in {results_dir}")
    return ui_summary


if __name__ == "__main__":
    run_evaluation_and_error_analysis()
