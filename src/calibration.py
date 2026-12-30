"""
Calibration, Threshold Selection, and Evaluation Metrics Module.

Implements Report Section 4.10 & Section 2.6:
  - Positive class explicitly defined as y = 1 (Mismatched / Falsified).
  - Confusion matrix, Accuracy, Class-wise Precision/Recall/F1, Macro F1, ROC-AUC, PR-AUC.
  - Expected Calibration Error (ECE) with documented uniform binning, Brier Score,
    and Reliability Diagram plotting.
  - Post-hoc Temperature Scaling fit strictly on held-out validation logits.
  - Validation-only threshold selection (for both classifier probabilities and cosine baseline).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, Dict[str, Any]]:
    """
    Computes Expected Calibration Error (ECE) using uniform probability bins
    over [0.0, 1.0].

    Note: For binary classification where y_prob = P(y = 1 | x), reliability
    is evaluated for the predicted positive-class probability (positive-class
    calibration) as well as confidence calibration (max(p, 1-p)). Both are
    returned so reliability diagrams and ECE are transparent.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    # 1. Positive-class calibration (P(y=1) vs empirical P(y=1))
    pos_bin_acc: List[Optional[float]] = []
    pos_bin_conf: List[Optional[float]] = []
    pos_bin_counts: List[int] = []
    pos_ece = 0.0
    n = len(y_true)

    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob > lo) & (y_prob <= hi)
        cnt = int(mask.sum())
        pos_bin_counts.append(cnt)
        if cnt > 0:
            acc_b = float(y_true[mask].mean())
            conf_b = float(y_prob[mask].mean())
            pos_bin_acc.append(round(acc_b, 4))
            pos_bin_conf.append(round(conf_b, 4))
            pos_ece += (cnt / max(n, 1)) * abs(acc_b - conf_b)
        else:
            pos_bin_acc.append(None)
            pos_bin_conf.append(None)

    # 2. Confidence calibration (max(p, 1-p) vs accuracy of argmax prediction)
    preds = (y_prob >= 0.5).astype(np.float64)
    confs = np.where(preds == 1.0, y_prob, 1.0 - y_prob)
    correct = (preds == y_true).astype(np.float64)

    conf_bin_acc: List[Optional[float]] = []
    conf_bin_conf: List[Optional[float]] = []
    conf_bin_counts: List[int] = []
    conf_ece = 0.0

    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs > lo) & (confs <= hi)
        cnt = int(mask.sum())
        conf_bin_counts.append(cnt)
        if cnt > 0:
            acc_b = float(correct[mask].mean())
            conf_b = float(confs[mask].mean())
            conf_bin_acc.append(round(acc_b, 4))
            conf_bin_conf.append(round(conf_b, 4))
            conf_ece += (cnt / max(n, 1)) * abs(acc_b - conf_b)
        else:
            conf_bin_acc.append(None)
            conf_bin_conf.append(None)

    reliability = {
        "n_bins": n_bins,
        "binning": "uniform_[0,1]",
        "bin_edges": [round(float(x), 3) for x in bin_edges],
        "positive_class": {
            "ece": round(float(pos_ece), 4),
            "bin_empirical_pos_rate": pos_bin_acc,
            "bin_mean_prob": pos_bin_conf,
            "bin_counts": pos_bin_counts,
        },
        "top_confidence": {
            "ece": round(float(conf_ece), 4),
            "bin_accuracy": conf_bin_acc,
            "bin_confidence": conf_bin_conf,
            "bin_counts": conf_bin_counts,
        },
    }
    return float(pos_ece), reliability


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """
    Computes comprehensive binary evaluation metrics.
    Positive class: y = 1 (Mismatched / Falsified).
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_pred_arr = (y_prob_arr >= threshold).astype(np.int64)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=[0, 1], average=None, zero_division=0
    )
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))

    has_both_classes = len(np.unique(y_true_arr)) > 1
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both_classes else None
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr)) if has_both_classes else None

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    brier = float(brier_score_loss(y_true_arr, y_prob_arr))
    ece, reliability = compute_ece(y_true_arr, y_prob_arr, n_bins=n_bins)

    # Negative log-likelihood
    nll = float(-np.mean(
        y_true_arr * np.log(y_prob_arr) + (1.0 - y_true_arr) * np.log(1.0 - y_prob_arr)
    ))

    return {
        "n_samples": int(len(y_true_arr)),
        "positive_class": "1 (Mismatched / Falsified)",
        "threshold": round(float(threshold), 4),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "pos_precision": round(float(prec[1]), 4),
        "pos_recall": round(float(rec[1]), 4),
        "pos_f1": round(float(f1[1]), 4),
        "neg_precision": round(float(prec[0]), 4),
        "neg_recall": round(float(rec[0]), 4),
        "neg_f1": round(float(f1[0]), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "confidence_ece": reliability["top_confidence"]["ece"],
        "nll": round(nll, 4),
        "confusion_matrix": {
            "labels": ["Matched (0)", "Mismatched (1)"],
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "class_support": {
            "matched_0": int(support[0]),
            "mismatched_1": int(support[1]),
        },
        "reliability": reliability,
    }


class TemperatureScaler(nn.Module):
    """
    Post-hoc temperature scaling for binary logits (Guo et al., ICML 2017).
    Fits a single scalar temperature T > 0 on held-out validation logits only.
    """

    def __init__(self, init_temp: float = 1.0):
        super().__init__()
        self.log_temperature = nn.Parameter(
            torch.tensor([np.log(max(init_temp, 1e-3))], dtype=torch.float32)
        )

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temperature).clamp(min=0.05, max=20.0).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.exp(self.log_temperature).clamp(min=0.05, max=20.0)
        return logits / temp

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray) -> Dict[str, float]:
        """Optimizes temperature T via L-BFGS on validation logits."""
        logits_t = torch.tensor(val_logits, dtype=torch.float32).reshape(-1, 1)
        labels_t = torch.tensor(val_labels, dtype=torch.float32).reshape(-1, 1)
        criterion = nn.BCEWithLogitsLoss()

        with torch.no_grad():
            nll_before = float(criterion(logits_t, labels_t).item())

        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.05, max_iter=100)

        def closure():
            optimizer.zero_grad()
            scaled = self.forward(logits_t)
            loss = criterion(scaled, labels_t)
            loss.backward()
            return loss

        optimizer.step(closure)

        with torch.no_grad():
            nll_after = float(criterion(self.forward(logits_t), labels_t).item())

        return {
            "temperature": round(self.temperature, 4),
            "val_nll_before": round(nll_before, 4),
            "val_nll_after": round(nll_after, 4),
        }

    def transform_probs(self, logits: np.ndarray) -> np.ndarray:
        logits_t = torch.tensor(logits, dtype=torch.float64)
        temp = float(self.temperature)
        with torch.no_grad():
            probs = torch.sigmoid(logits_t / max(temp, 1e-3)).cpu().numpy()
        return np.clip(probs, 1e-7, 1.0 - 1e-7)


def select_validation_threshold(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    metric: str = "macro_f1",
    min_margin: float = 0.08,
) -> Dict[str, float]:
    """
    Selects the classification threshold on validation probabilities ONLY.
    Never touches the held-out test set.
    """
    val_probs = np.asarray(val_probs, dtype=np.float64)
    val_labels = np.asarray(val_labels, dtype=np.int64)

    candidates = np.linspace(0.35, 0.65, 61)
    best_thresh = 0.50
    best_score = -1.0

    for t in candidates:
        preds = (val_probs >= t).astype(np.int64)
        if metric == "pos_f1":
            score = float(f1_score(val_labels, preds, pos_label=1, zero_division=0))
        else:
            score = float(f1_score(val_labels, preds, average="macro", zero_division=0))
        if score > best_score or (abs(score - best_score) < 1e-6 and abs(t - 0.5) < abs(best_thresh - 0.5)):
            best_score = score
            best_thresh = float(t)

    low = max(0.05, round(best_thresh - min_margin, 4))
    high = min(0.95, round(best_thresh + min_margin, 4))
    return {
        "optimal_threshold": round(best_thresh, 4),
        "val_score": round(best_score, 4),
        "selection_metric": metric,
        "uncertain_low": low,
        "uncertain_high": high,
    }


def select_cosine_threshold(
    val_cos: np.ndarray,
    val_labels: np.ndarray,
    train_cos: Optional[np.ndarray] = None,
    train_labels: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Selects cosine threshold tau on validation data using the Report rule (Eq. 4.1):
      y_hat = 1 (Mismatched) if s(t, v) < tau else 0 (Matched).
    Also fits a 1D logistic calibration model on -s(t, v) so calibrated probabilities,
    ROC-AUC, PR-AUC, Brier score, and ECE can be evaluated fairly.
    """
    val_cos = np.asarray(val_cos, dtype=np.float64)
    val_labels = np.asarray(val_labels, dtype=np.int64)

    lo = float(np.quantile(val_cos, 0.02))
    hi = float(np.quantile(val_cos, 0.98))
    candidates = np.linspace(lo, hi, 201)

    best_tau = float(np.median(val_cos))
    best_macro_f1 = -1.0

    for tau in candidates:
        preds = (val_cos < tau).astype(np.int64)
        score = float(f1_score(val_labels, preds, average="macro", zero_division=0))
        if score > best_macro_f1:
            best_macro_f1 = score
            best_tau = float(tau)

    # Fit 1D Platt/Logistic calibrator on (-cos) using train+val (or val if train omitted)
    fit_x = -val_cos.reshape(-1, 1) if train_cos is None else -np.asarray(train_cos, dtype=np.float64).reshape(-1, 1)
    fit_y = val_labels if train_labels is None else np.asarray(train_labels, dtype=np.int64)
    lr_cal = LogisticRegression()
    lr_cal.fit(fit_x, fit_y)

    return {
        "cosine_threshold_tau": round(best_tau, 4),
        "val_macro_f1": round(best_macro_f1, 4),
        "logistic_coef": float(lr_cal.coef_[0][0]),
        "logistic_intercept": float(lr_cal.intercept_[0]),
        "calibrator": lr_cal,
    }


def plot_confusion_matrix_figure(
    cm_matrix: List[List[int]],
    output_path: Path,
    title: str = "Confusion Matrix",
):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm_matrix, dtype=np.int64)
    labels = ["Matched (0)", "Mismatched (1)"]

    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=180)
    sns.heatmap(
        arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        cbar=False,
        annot_kws={"size": 15, "weight": "bold"},
    )
    ax.set_title(title, fontsize=12, weight="bold", pad=10)
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("Actual Class", fontsize=11)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_reliability_diagram(
    uncal_rel: Dict[str, Any],
    cal_rel: Optional[Dict[str, Any]],
    uncal_ece: float,
    cal_ece: Optional[float],
    output_path: Path,
    title: str = "Reliability Diagram (Positive Class: Mismatched)",
):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.0, 5.0), dpi=180)
    ax.plot([0, 1], [0, 1], "--", color="#64748B", linewidth=1.5, label="Perfect Calibration")

    def _extract_xy(rel_block):
        xs, ys = [], []
        for conf, acc in zip(rel_block["positive_class"]["bin_mean_prob"], rel_block["positive_class"]["bin_empirical_pos_rate"]):
            if conf is not None and acc is not None:
                xs.append(conf)
                ys.append(acc)
        return xs, ys

    ux, uy = _extract_xy(uncal_rel)
    ax.plot(ux, uy, "o-", color="#EF4444", linewidth=2, markersize=6, label=f"Uncalibrated (ECE={uncal_ece:.4f})")

    if cal_rel is not None and cal_ece is not None:
        cx, cy = _extract_xy(cal_rel)
        ax.plot(cx, cy, "s-", color="#2563EB", linewidth=2, markersize=6, label=f"Temp-Scaled (ECE={cal_ece:.4f})")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted Mismatch Probability", fontsize=11)
    ax.set_ylabel("Empirical Mismatch Frequency", fontsize=11)
    ax.set_title(title, fontsize=12, weight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
