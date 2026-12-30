"""
Reproducible Training, Ablation, Multi-Seed & Calibration Pipeline.

Implements Report Sections 4.6, 4.7, 4.8, 4.9, 4.10, and 5.4:
  Runs all configurations from Table 4.2 on BOTH Protocol A (standard split)
  and Protocol B (leakage-safe group-disjoint split):
    1. clip_cosine             (CLIP cosine similarity baseline; val-selected tau)
    2. text_only               (Diagnostic caption shortcut control)
    3. image_only              (Diagnostic image shortcut control)
    4. clip_fusion_mlp         (Primary: [zt ; zv ; zt * zv ; s(t,v)] 1537-d)
    5. clip_fusion_no_sim      (Ablation: [zt ; zv ; zt * zv] 1536-d)
    6. clip_fusion_concat_only (Ablation: [zt ; zv] 1024-d)
    7. bert_clip_alignment     (Table 4.2 Row 6 + reference-repo learned alignment)
    8. low_rank_bilinear_fusion (Reference-inspired rank-k bilinear interaction)

  Features:
    - Multi-seed training (mean ± std across seeds) to avoid single-run noise.
    - Tracks train/val loss & F1, checkpoints best epoch strictly on val_macro_f1.
    - Fits post-hoc TemperatureScaler and decision threshold strictly on validation logits.
    - Records SHA-256 checkpoint hashes, config snapshot, split identity & latency.
    - Exports frozen production artifacts into saved_models/production_bundle/.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration import (
    TemperatureScaler,
    compute_classification_metrics,
    select_cosine_threshold,
    select_validation_threshold,
)
from src.dataset import (
    build_protocol_dataloaders,
    extract_and_cache_embeddings,
    prepare_and_audit_dataset,
)
from src.models import (
    BertClipAlignedClassifier,
    CLIPFusionMLP,
    LowRankBilinearFusionClassifier,
    UnimodalControlClassifier,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_model_for_config(model_id: str, clip_dim: int = 512, bert_dim: int = 768, dropout: float = 0.45) -> nn.Module:
    if model_id == "clip_fusion_mlp":
        return CLIPFusionMLP(embed_dim=clip_dim, mode="full", hidden_dims=(64, 32), dropout=dropout)
    if model_id == "clip_fusion_no_sim":
        return CLIPFusionMLP(embed_dim=clip_dim, mode="no_sim", hidden_dims=(64, 32), dropout=dropout)
    if model_id == "clip_fusion_concat_only":
        return CLIPFusionMLP(embed_dim=clip_dim, mode="concat_only", hidden_dims=(64, 32), dropout=dropout)
    if model_id == "text_only":
        return UnimodalControlClassifier(modality="text", input_dim=clip_dim, hidden_dim=128, dropout=0.35)
    if model_id == "image_only":
        return UnimodalControlClassifier(modality="image", input_dim=clip_dim, hidden_dim=128, dropout=0.35)
    if model_id == "bert_clip_alignment":
        return BertClipAlignedClassifier(text_dim=bert_dim, image_dim=clip_dim, projection_dim=128, hidden_dim=64, dropout=0.40)
    if model_id == "low_rank_bilinear_fusion":
        return LowRankBilinearFusionClassifier(embed_dim=clip_dim, proj_dim=64, rank=8, dropout=dropout)
    raise ValueError(f"Unknown trainable model_id: {model_id}")


def forward_model_batch(model_id: str, model: nn.Module, batch: Dict[str, Any], device: torch.device) -> Dict[str, torch.Tensor]:
    zt = batch["clip_text"].to(device)
    zv = batch["clip_image"].to(device)
    if model_id == "text_only":
        return model(text_features=zt)
    if model_id == "image_only":
        return model(image_features=zv)
    if model_id == "bert_clip_alignment":
        bt = batch["bert_text"].to(device)
        return model(bert_text_features=bt, image_features=zv)
    return model(text_features=zt, image_features=zv)


def compute_batch_loss(
    model_id: str,
    out: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    bce_criterion: nn.Module,
) -> torch.Tensor:
    bce_loss = bce_criterion(out["logits"], labels)
    if model_id == "bert_clip_alignment":
        # Symmetric InfoNCE contrastive alignment on matched pairs inside the batch
        y_flat = labels.squeeze(-1)
        pos_mask = y_flat < 0.5
        if pos_mask.sum() >= 2:
            pt = out["proj_text"][pos_mask]
            pv = out["proj_image"][pos_mask]
            scale = out["logit_scale"].exp().clamp(max=50.0)
            sim_mat = scale * (pt @ pv.T)
            targets = torch.arange(len(pt), device=pt.device)
            nce = 0.5 * (F.cross_entropy(sim_mat, targets) + F.cross_entropy(sim_mat.T, targets))
            return bce_loss + 0.50 * nce
    return bce_loss


@torch.no_grad()
def collect_logits_and_labels(
    model_id: str,
    model: nn.Module,
    loader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, List[str], float]:
    model.eval()
    logits_list, labels_list, pair_ids = [], [], []
    t0 = time.perf_counter()
    for batch in loader:
        out = forward_model_batch(model_id, model, batch, device)
        logits_list.append(out["logits"].squeeze(-1).cpu().numpy())
        labels_list.append(batch["label"].cpu().numpy())
        pair_ids.extend(batch["pair_id"])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logits_arr = np.concatenate(logits_list, axis=0)
    labels_arr = np.concatenate(labels_list, axis=0).astype(np.int64)
    ms_per_sample = elapsed_ms / max(len(labels_arr), 1)
    return logits_arr, labels_arr, pair_ids, ms_per_sample


def evaluate_cosine_baseline(
    train_loader,
    val_loader,
    test_loader,
) -> Dict[str, Any]:
    """Evaluates pure CLIP cosine similarity baseline (Report Section 4.5)."""
    def _extract_cos(loader):
        cos_list, lbl_list, pid_list = [], [], []
        t0 = time.perf_counter()
        for b in loader:
            zt = F.normalize(b["clip_text"], p=2, dim=-1)
            zv = F.normalize(b["clip_image"], p=2, dim=-1)
            c = torch.sum(zt * zv, dim=-1).numpy()
            cos_list.append(c)
            lbl_list.append(b["label"].numpy())
            pid_list.extend(b["pair_id"])
        ms = ((time.perf_counter() - t0) * 1000.0) / max(len(pid_list), 1)
        return np.concatenate(cos_list), np.concatenate(lbl_list).astype(np.int64), pid_list, ms

    tr_cos, tr_y, _, _ = _extract_cos(train_loader)
    va_cos, va_y, _, _ = _extract_cos(val_loader)
    te_cos, te_y, te_ids, te_ms = _extract_cos(test_loader)

    sel = select_cosine_threshold(va_cos, va_y, train_cos=tr_cos, train_labels=tr_y)
    tau = sel["cosine_threshold_tau"]
    lr_cal = sel["calibrator"]

    # Binary predictions from exact threshold rule: y_hat = 1 if s(t,v) < tau
    te_pred = (te_cos < tau).astype(np.int64)
    te_prob = lr_cal.predict_proba(-te_cos.reshape(-1, 1))[:, 1]
    va_prob = lr_cal.predict_proba(-va_cos.reshape(-1, 1))[:, 1]

    # Compute metrics using calibrated logistic probs, plus exact threshold rule metrics
    metrics_cal = compute_classification_metrics(te_y, te_prob, threshold=0.5)
    # Override binary predictions with the validation-selected cosine cutoff tau
    # so confusion matrix / accuracy / F1 match Eq. (4.1) directly
    tau_metrics = compute_classification_metrics(te_y, (te_cos < tau).astype(np.float64) * 0.99 + (te_cos >= tau).astype(np.float64) * 0.01, threshold=0.5)
    metrics_cal["threshold"] = tau
    metrics_cal["accuracy"] = tau_metrics["accuracy"]
    metrics_cal["macro_f1"] = tau_metrics["macro_f1"]
    metrics_cal["pos_precision"] = tau_metrics["pos_precision"]
    metrics_cal["pos_recall"] = tau_metrics["pos_recall"]
    metrics_cal["pos_f1"] = tau_metrics["pos_f1"]
    metrics_cal["neg_precision"] = tau_metrics["neg_precision"]
    metrics_cal["neg_recall"] = tau_metrics["neg_recall"]
    metrics_cal["neg_f1"] = tau_metrics["neg_f1"]
    metrics_cal["confusion_matrix"] = tau_metrics["confusion_matrix"]
    metrics_cal["inference_ms_per_sample"] = round(te_ms, 4)

    return {
        "model_id": "clip_cosine",
        "cosine_threshold_tau": tau,
        "val_macro_f1": sel["val_macro_f1"],
        "val_probs": va_prob.tolist(),
        "val_labels": va_y.tolist(),
        "test_metrics": metrics_cal,
        "test_probs": te_prob.tolist(),
        "test_preds": te_pred.tolist(),
        "test_labels": te_y.tolist(),
        "test_pair_ids": te_ids,
        "test_cos_sim": te_cos.tolist(),
        "cosine_separation": {
            "mean_matched": round(float(te_cos[te_y == 0].mean()), 4),
            "mean_mismatched": round(float(te_cos[te_y == 1].mean()), 4),
            "gap": round(float(te_cos[te_y == 0].mean() - te_cos[te_y == 1].mean()), 4),
        },
    }


def train_single_run(
    model_id: str,
    train_loader,
    val_loader,
    test_loader,
    cfg: Dict[str, Any],
    seed: int,
    checkpoint_path: Path,
    device: torch.device,
) -> Dict[str, Any]:
    set_seed(seed)
    tr_cfg = cfg["training"]
    dropout = float(tr_cfg.get("dropout", 0.30))
    lr = float(tr_cfg.get("learning_rate", 1e-3))
    weight_decay = float(tr_cfg.get("weight_decay", 1e-2))
    epochs = int(tr_cfg.get("epochs", 25))
    patience = int(tr_cfg.get("early_stopping_patience", 6))
    grad_clip = float(tr_cfg.get("grad_clip_norm", 1.0))

    # Detect class imbalance for optional pos_weight (Report Sec 4.6)
    tr_labels = train_loader.dataset.labels.numpy()
    n_pos = max(float((tr_labels == 1).sum()), 1.0)
    n_neg = max(float((tr_labels == 0).sum()), 1.0)
    imbalance_ratio = abs(n_pos - n_neg) / (n_pos + n_neg)
    pos_weight = torch.tensor([n_neg / n_pos], device=device) if (
        tr_cfg.get("use_class_weights_only_if_imbalanced", True) and imbalance_ratio > 0.10
    ) else None

    model = build_model_for_config(model_id, clip_dim=512, bert_dim=768, dropout=dropout).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2 and "cos_skip" not in n]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and (p.ndim < 2 or "cos_skip" in n)]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )

    best_val_macro_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    history: List[Dict[str, Any]] = []

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_preds, tr_targets = [], []
        for batch in train_loader:
            labels = batch["label"].unsqueeze(1).to(device)
            optimizer.zero_grad()
            out = forward_model_batch(model_id, model, batch, device)
            loss = compute_batch_loss(model_id, out, labels, criterion)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

            tr_loss_sum += float(loss.item()) * len(labels)
            tr_preds.extend((out["probability"].detach().cpu().numpy().flatten() >= 0.5).astype(int).tolist())
            tr_targets.extend(labels.cpu().numpy().flatten().astype(int).tolist())

        tr_loss = tr_loss_sum / max(len(tr_targets), 1)
        tr_acc = float(accuracy_score(tr_targets, tr_preds))
        tr_macro_f1 = float(f1_score(tr_targets, tr_preds, average="macro", zero_division=0))

        # Validation evaluation
        val_logits, val_y, _, _ = collect_logits_and_labels(model_id, model, val_loader, device)
        val_t = torch.tensor(val_logits, dtype=torch.float32).unsqueeze(1).to(device)
        val_y_t = torch.tensor(val_y, dtype=torch.float32).unsqueeze(1).to(device)
        val_loss = float(criterion(val_t, val_y_t).item())
        val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -30, 30)))
        val_preds = (val_probs >= 0.5).astype(int)
        val_acc = float(accuracy_score(val_y, val_preds))
        val_macro_f1 = float(f1_score(val_y, val_preds, average="macro", zero_division=0))

        is_best = (val_macro_f1 > best_val_macro_f1 + 1e-4) or (
            abs(val_macro_f1 - best_val_macro_f1) <= 1e-4 and val_loss < best_val_loss
        )
        if is_best:
            best_val_macro_f1 = val_macro_f1
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "model_id": model_id,
                "epoch": epoch,
                "seed": seed,
                "model_state_dict": model.state_dict(),
                "val_macro_f1": val_macro_f1,
                "val_loss": val_loss,
            }, checkpoint_path)
        else:
            no_improve += 1

        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 4),
            "train_acc": round(tr_acc, 4),
            "train_macro_f1": round(tr_macro_f1, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_macro_f1, 4),
            "is_best": bool(is_best),
        })

        if no_improve >= patience:
            break

    # Load best validation checkpoint before calibration & final testing
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    val_logits, val_y, _, _ = collect_logits_and_labels(model_id, model, val_loader, device)
    te_logits, te_y, te_ids, te_ms = collect_logits_and_labels(model_id, model, test_loader, device)

    # Uncalibrated probabilities
    val_probs_uncal = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -30, 30)))
    te_probs_uncal = 1.0 / (1.0 + np.exp(-np.clip(te_logits, -30, 30)))

    # Post-hoc temperature scaling fitted STRICTLY on validation logits (Report Sec 4.10)
    scaler = TemperatureScaler(init_temp=1.0)
    temp_info = scaler.fit(val_logits, val_y)
    val_probs_cal = scaler.transform_probs(val_logits)
    te_probs_cal = scaler.transform_probs(te_logits)

    # Validation-selected threshold on calibrated probabilities
    min_margin = float(cfg["calibration"]["uncertainty_band"]["min_confidence_margin"])
    thresh_info = select_validation_threshold(
        val_probs_cal,
        val_y,
        metric="macro_f1",
        min_margin=min_margin,
    )
    opt_thresh = thresh_info["optimal_threshold"]

    uncal_test_metrics = compute_classification_metrics(te_y, te_probs_uncal, threshold=0.5)
    cal_test_metrics = compute_classification_metrics(te_y, te_probs_cal, threshold=opt_thresh)
    cal_test_metrics["inference_ms_per_sample"] = round(te_ms, 4)

    # Re-save checkpoint enriched with calibration temperature, threshold, and config provenance
    torch.save({
        "model_id": model_id,
        "epoch": best_epoch,
        "seed": seed,
        "model_state_dict": model.state_dict(),
        "temperature": temp_info["temperature"],
        "optimal_threshold": opt_thresh,
        "uncertain_low": thresh_info["uncertain_low"],
        "uncertain_high": thresh_info["uncertain_high"],
        "val_macro_f1": best_val_macro_f1,
        "config": cfg,
    }, checkpoint_path)
    ckpt_sha256 = file_sha256(checkpoint_path)

    return {
        "model_id": model_id,
        "seed": seed,
        "best_epoch": best_epoch,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": ckpt_sha256,
        "temperature_scaling": temp_info,
        "threshold_selection": thresh_info,
        "history": history,
        "uncalibrated_test_metrics": uncal_test_metrics,
        "calibrated_test_metrics": cal_test_metrics,
        "val_probs_cal": val_probs_cal.tolist(),
        "val_labels": val_y.tolist(),
        "test_probs_uncal": te_probs_uncal.tolist(),
        "test_probs_cal": te_probs_cal.tolist(),
        "test_logits": te_logits.tolist(),
        "test_labels": te_y.tolist(),
        "test_pair_ids": te_ids,
    }


def aggregate_multiseed_metrics(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    metric_keys = [
        "accuracy", "macro_f1", "pos_precision", "pos_recall", "pos_f1",
        "roc_auc", "pr_auc", "brier_score", "ece", "confidence_ece",
    ]
    summary: Dict[str, Any] = {"n_seeds": len(runs)}
    for k in metric_keys:
        vals = [r["calibrated_test_metrics"][k] for r in runs if r["calibrated_test_metrics"][k] is not None]
        if vals:
            summary[k] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
            }
    return summary


def run_full_experiment_suite(
    config_path: Path = Path("configs/primary_clip_fusion.yaml"),
    ablations_path: Path = Path("configs/ablations.yaml"),
    manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(ablations_path, "r", encoding="utf-8") as f:
        abl_cfg = yaml.safe_load(f)

    manifest_file = Path(manifest_path or cfg["dataset"]["manifest_path"])
    audit_json = Path("results/data_audit_report.json")

    if manifest_file.exists() and audit_json.exists():
        manifest_df = pd.read_csv(manifest_file)
        audit_summary = json.loads(audit_json.read_text(encoding="utf-8"))
        print(f"[Train] Loaded audited manifest ({len(manifest_df)} pairs) from {manifest_file}")
    else:
        manifest_df, audit_summary = prepare_and_audit_dataset(
            manifest_out=manifest_file,
            audit_json_out=audit_json,
            target_unique_items=int(cfg["dataset"].get("target_pairs", 2400)) // 2,
            min_image_size=int(cfg["dataset"].get("min_image_size", 32)),
            seed=int(cfg["split_protocols"]["protocol_a"]["seed"]),
        )

    embeddings = extract_and_cache_embeddings(
        manifest_path=manifest_file,
        cache_dir=Path(cfg["dataset"]["cache_dir"]),
        clip_model_name=cfg["backbone"]["clip_model_name"],
        bert_model_name=cfg["backbone"]["bert_model_name"],
        include_bert=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in cfg["training"]["seeds"]]
    model_specs = abl_cfg["models"]

    protocol_results: Dict[str, Any] = {}
    checkpoints_root = Path("saved_models/experiments")
    checkpoints_root.mkdir(parents=True, exist_ok=True)

    for proto_key, split_col in [("protocol_a", "protocol_a_split"), ("protocol_b", "protocol_b_split")]:
        print("\n" + "=" * 78)
        print(f"RUNNING {cfg['split_protocols'][proto_key]['name']} ({split_col})")
        print("=" * 78)

        tr_loader, va_loader, te_loader = build_protocol_dataloaders(
            manifest_df,
            embeddings,
            split_col=split_col,
            batch_size=int(cfg["training"]["batch_size"]),
        )

        proto_models: Dict[str, Any] = {}
        for spec in model_specs:
            mid = spec["id"]
            print(f"\n--- Configuration: {spec['name']} ({mid}) ---")

            if mid == "clip_cosine":
                cos_res = evaluate_cosine_baseline(tr_loader, va_loader, te_loader)
                proto_models[mid] = {
                    "spec": spec,
                    "single_run": cos_res,
                    "multiseed_summary": {
                        "n_seeds": 1,
                        **{
                            k: {"mean": cos_res["test_metrics"][k], "std": 0.0}
                            for k in ["accuracy", "macro_f1", "pos_precision", "pos_recall", "pos_f1", "roc_auc", "pr_auc", "brier_score", "ece"]
                            if cos_res["test_metrics"].get(k) is not None
                        },
                    },
                }
                m = cos_res["test_metrics"]
                print(f"  [clip_cosine] tau={cos_res['cosine_threshold_tau']} | Acc={m['accuracy']:.4f} | MacroF1={m['macro_f1']:.4f} | ROC-AUC={m['roc_auc']:.4f} | ECE={m['ece']:.4f}")
                continue

            seed_runs = []
            for seed in seeds:
                ckpt_p = checkpoints_root / proto_key / f"{mid}_seed{seed}.pt"
                res = train_single_run(
                    model_id=mid,
                    train_loader=tr_loader,
                    val_loader=va_loader,
                    test_loader=te_loader,
                    cfg=cfg,
                    seed=seed,
                    checkpoint_path=ckpt_p,
                    device=device,
                )
                seed_runs.append(res)
                cm = res["calibrated_test_metrics"]
                print(
                    f"  seed={seed:<3} ep={res['best_epoch']:>2} T={res['temperature_scaling']['temperature']:.3f} "
                    f"thr={cm['threshold']:.3f} | Acc={cm['accuracy']:.4f} | MacroF1={cm['macro_f1']:.4f} "
                    f"| PosF1={cm['pos_f1']:.4f} | ROC-AUC={cm['roc_auc']:.4f} | ECE={cm['ece']:.4f}"
                )

            agg = aggregate_multiseed_metrics(seed_runs)
            # Pick representative seed (first seed = 42) for detailed curves/confusion matrix
            proto_models[mid] = {
                "spec": spec,
                "multiseed_summary": agg,
                "representative_run": seed_runs[0],
                "all_seeds": [
                    {
                        "seed": r["seed"],
                        "best_epoch": r["best_epoch"],
                        "checkpoint_path": r["checkpoint_path"],
                        "checkpoint_sha256": r["checkpoint_sha256"],
                        "temperature_scaling": r["temperature_scaling"],
                        "threshold_selection": r["threshold_selection"],
                        "calibrated_test_metrics": r["calibrated_test_metrics"],
                        "uncalibrated_test_metrics": r["uncalibrated_test_metrics"],
                    }
                    for r in seed_runs
                ],
            }

        protocol_results[proto_key] = {
            "protocol_name": cfg["split_protocols"][proto_key]["name"],
            "split_column": split_col,
            "models": proto_models,
        }

    # Freeze production bundle from Protocol B (leakage-safe group-disjoint) seed 42
    # so deployed inference model has strictly zero train/test group overlap
    bundle_dir = Path("saved_models/production_bundle")
    bundle_dir.mkdir(parents=True, exist_ok=True)
    prod_proto = protocol_results["protocol_b"]["models"]

    bundled_artifacts = {}
    for mid in ["clip_fusion_mlp", "text_only", "image_only"]:
        rep = prod_proto[mid]["representative_run"]
        src_ckpt = Path(rep["checkpoint_path"])
        dst_ckpt = bundle_dir / f"{mid}.pt"
        dst_ckpt.write_bytes(src_ckpt.read_bytes())
        bundled_artifacts[mid] = {
            "model_id": mid,
            "checkpoint_path": str(dst_ckpt),
            "checkpoint_sha256": file_sha256(dst_ckpt),
            "trained_protocol": "protocol_b (group-disjoint)",
            "seed": rep["seed"],
            "temperature": rep["temperature_scaling"]["temperature"],
            "optimal_threshold": rep["threshold_selection"]["optimal_threshold"],
            "uncertain_low": rep["threshold_selection"]["uncertain_low"],
            "uncertain_high": rep["threshold_selection"]["uncertain_high"],
            "test_metrics": rep["calibrated_test_metrics"],
        }

    bundle_manifest = {
        "bundle_version": "3.0.0",
        "clip_model_name": cfg["backbone"]["clip_model_name"],
        "clip_revision": embeddings["clip_revision"],
        "cosine_threshold_tau": prod_proto["clip_cosine"]["single_run"]["cosine_threshold_tau"],
        "models": bundled_artifacts,
    }
    (bundle_dir / "bundle_manifest.json").write_text(json.dumps(bundle_manifest, indent=2), encoding="utf-8")

    # Save complete raw experiment record for evaluation & reporting
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    full_record = {
        "config": cfg,
        "clip_revision": embeddings["clip_revision"],
        "audit_summary": audit_summary,
        "production_bundle": bundle_manifest,
        "protocols": protocol_results,
    }
    (results_dir / "full_experiment_results.json").write_text(json.dumps(full_record, indent=2), encoding="utf-8")
    print(f"\n[Train] Saved full experimental record -> results/full_experiment_results.json")
    print(f"[Train] Froze production inference bundle -> {bundle_dir}/bundle_manifest.json")
    return full_record


if __name__ == "__main__":
    run_full_experiment_suite()
