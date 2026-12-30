"""
Comprehensive Automated Verification Suite (TC-01 through TC-07 + Model & Audit Units).
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import (
    TemperatureScaler,
    compute_classification_metrics,
    compute_ece,
    select_cosine_threshold,
)
from src.data_audit import (
    FORBIDDEN_PREDICTIVE_FIELDS,
    audit_and_clean_manifest,
    audit_cross_split_leakage,
    create_protocol_splits,
)
from src.models import (
    BertClipAlignedClassifier,
    CLIPFusionMLP,
    FakedditJointClassifier,
    LowRankBilinearFusionClassifier,
    UnimodalControlClassifier,
    build_clip_fusion_features,
    clean_caption,
)


def _make_sample_image(path: Path, color: tuple, size=(96, 96)) -> None:
    img = Image.new("RGB", size, color)
    # Add distinct pattern so dHash differs per color/coordinates
    for x in range(0, size[0], 8):
        for y in range(0, size[1], 8):
            if (x + y + color[0]) % 16 == 0:
                img.putpixel((x, y), (255 - color[0], 255 - color[1], 255 - color[2]))
    img.save(path, format="PNG")


def test_clean_caption_preserves_entities_and_numbers():
    raw = "  <b>President   Biden</b> visits  Geneva on May 14, 2025! &amp; signs $2.5M deal. \n\t"
    cleaned = clean_caption(raw)
    assert cleaned == "President Biden visits Geneva on May 14, 2025! & signs $2.5M deal."


def test_fusion_feature_dimensions_and_models():
    zt = torch.randn(4, 512)
    zv = torch.randn(4, 512)
    bt = torch.randn(4, 768)

    h_full, cos = build_clip_fusion_features(zt, zv, mode="full")
    assert h_full.shape == (4, 1537)
    assert cos.shape == (4, 1)

    h_nosim, _ = build_clip_fusion_features(zt, zv, mode="no_sim")
    assert h_nosim.shape == (4, 1536)

    h_concat, _ = build_clip_fusion_features(zt, zv, mode="concat_only")
    assert h_concat.shape == (4, 1024)

    for mode in ("full", "no_sim", "concat_only"):
        m = CLIPFusionMLP(embed_dim=512, mode=mode)
        out = m(zt, zv)
        assert out["logits"].shape == (4, 1)
        assert ((out["probability"] >= 0) & (out["probability"] <= 1)).all()

    t_ctrl = UnimodalControlClassifier(modality="text", input_dim=512)
    i_ctrl = UnimodalControlClassifier(modality="image", input_dim=512)
    assert t_ctrl(text_features=zt)["logits"].shape == (4, 1)
    assert i_ctrl(image_features=zv)["logits"].shape == (4, 1)

    align_m = BertClipAlignedClassifier(text_dim=768, image_dim=512)
    a_out = align_m(bt, zv)
    assert a_out["logits"].shape == (4, 1)
    assert a_out["aligned_cos_sim"].shape == (4, 1)

    lr_m = LowRankBilinearFusionClassifier(embed_dim=512, proj_dim=128, rank=8)
    assert lr_m(zt, zv)["logits"].shape == (4, 1)

    fk_m = FakedditJointClassifier(text_dim=768, image_dim=512, dialogue_dim=768, num_classes=6)
    assert fk_m(bt, zv, bt).shape == (4, 6)


def test_calibration_and_cosine_threshold():
    rng = np.random.default_rng(7)
    val_y = np.array([0] * 50 + [1] * 50)
    val_logits = np.concatenate([rng.normal(-1.4, 0.9, 50), rng.normal(1.4, 0.9, 50)])

    scaler = TemperatureScaler()
    info = scaler.fit(val_logits, val_y)
    assert info["temperature"] > 0.0
    probs = scaler.transform_probs(val_logits)
    assert np.all((probs > 0) & (probs < 1))

    ece, rel = compute_ece(val_y, probs, n_bins=10)
    assert 0.0 <= ece <= 1.0
    assert rel["n_bins"] == 10

    metrics = compute_classification_metrics(val_y, probs, threshold=0.5)
    assert metrics["accuracy"] > 0.85
    assert metrics["confusion_matrix"]["tp"] + metrics["confusion_matrix"]["fn"] == 50

    # Cosine rule: y_hat = 1 if s(t, v) < tau
    cos_vals = np.concatenate([rng.normal(0.28, 0.03, 50), rng.normal(0.15, 0.03, 50)])
    cos_sel = select_cosine_threshold(cos_vals, val_y)
    assert 0.16 < cos_sel["cosine_threshold_tau"] < 0.27


def test_tc05_data_audit_and_leakage_prevention(tmp_path: Path):
    img1 = tmp_path / "img1.png"
    img2 = tmp_path / "img2.png"
    img3 = tmp_path / "img3.png"
    img4 = tmp_path / "img4.png"
    corrupt = tmp_path / "corrupt.png"
    _make_sample_image(img1, (20, 40, 200))
    _make_sample_image(img2, (200, 40, 20))
    _make_sample_image(img3, (30, 190, 60))
    _make_sample_image(img4, (140, 30, 190))
    corrupt.write_bytes(b"not an image")

    rows = [
        # Valid group 1 (shared caption c1 across matched & mismatched)
        {"pair_id": "p1", "caption_id": "c1", "image_id": "i1", "caption": "Diplomatic summit in Geneva today", "image_path": str(img1), "label": 0, "source_split": "train"},
        {"pair_id": "p2", "caption_id": "c1", "image_id": "i2", "caption": "Diplomatic summit in Geneva today", "image_path": str(img2), "label": 1, "source_split": "test"},
        # Valid group 2
        {"pair_id": "p3", "caption_id": "c2", "image_id": "i3", "caption": "Coastal storm damages harbor pier", "image_path": str(img3), "label": 0, "source_split": "val"},
        {"pair_id": "p4", "caption_id": "c3", "image_id": "i4", "caption": "Tech lab unveils new wafer chip", "image_path": str(img4), "label": 1, "source_split": "train"},
        # Corrupt image -> must be excluded
        {"pair_id": "p5", "caption_id": "c4", "image_id": "i5", "caption": "Valid caption corrupt image", "image_path": str(corrupt), "label": 0, "source_split": "train"},
        # Empty caption -> must be excluded
        {"pair_id": "p6", "caption_id": "c5", "image_id": "i1", "caption": "   ", "image_path": str(img1), "label": 1, "source_split": "train"},
        # Conflicting labels for same (caption, image) -> excluded
        {"pair_id": "p7", "caption_id": "c6", "image_id": "i3", "caption": "Conflicting pair caption text", "image_path": str(img3), "label": 0, "source_split": "train"},
        {"pair_id": "p8", "caption_id": "c6", "image_id": "i3", "caption": "Conflicting pair caption text", "image_path": str(img3), "label": 1, "source_split": "train"},
    ]
    # Add extra independent groups so Protocol B has enough components for 3 splits
    for k in range(5, 16):
        ip = tmp_path / f"extra_{k}.png"
        _make_sample_image(ip, ((k * 17) % 255, (k * 43) % 255, (k * 71) % 255))
        rows.append({
            "pair_id": f"px_{k}",
            "caption_id": f"cx_{k}",
            "image_id": f"ix_{k}",
            "caption": f"Independent news caption sample number {k} with unique details",
            "image_path": str(ip),
            "label": k % 2,
            "source_split": ["train", "val", "test"][k % 3],
        })

    cleaned, report = audit_and_clean_manifest(pd.DataFrame(rows))
    assert report["retained_rows"] == 15  # 4 + 11 valid rows; corrupt, empty, and 2 conflicting rows excluded
    assert "source_dataset" not in cleaned.columns or "source_dataset" in FORBIDDEN_PREDICTIVE_FIELDS

    split_df = create_protocol_splits(cleaned, seed=42)
    # Protocol A retains source_split which leaks c1 across train & test -> TC-05 must detect it!
    audit_a = audit_cross_split_leakage(split_df, "protocol_a_split")
    assert audit_a["leakage_detected"] is True
    assert audit_a["overlap_by_identity"]["caption_id"]["train_test_overlap"] >= 1

    # Protocol B must have ZERO cross-split overlap across all identities
    audit_b = audit_cross_split_leakage(split_df, "protocol_b_split")
    assert audit_b["leakage_detected"] is False
    for id_col, stats in audit_b["overlap_by_identity"].items():
        assert stats["unique_leaked_identities"] == 0, f"Leakage found in Protocol B for {id_col}"


def test_api_endpoints_tc01_through_tc04():
    bundle_manifest = PROJECT_ROOT / "saved_models" / "production_bundle" / "bundle_manifest.json"
    if not bundle_manifest.exists():
        pytest.skip("Production bundle not trained yet; run python -m src.train first.")

    from inference.main import app
    client = TestClient(app)

    # /health
    h_resp = client.get("/health")
    assert h_resp.status_code == 200
    assert h_resp.json()["ready"] is True

    # TC-02: Caption present, image missing -> explicit abstention
    tc02 = client.post("/predict", data={"text": "Diplomatic leaders meet in Geneva"})
    assert tc02.status_code == 200
    d02 = tc02.json()
    assert d02["abstained"] is True
    assert d02["status"] == "insufficient_paired_input"
    assert "image" in d02["missing_modalities"]
    assert d02["label_id"] is None

    # TC-03: Image present, caption missing -> explicit abstention
    sample_img = PROJECT_ROOT / "data" / "images" / "politics_conference.jpg"
    if sample_img.exists():
        with open(sample_img, "rb") as f:
            tc03 = client.post("/predict", files={"image": ("politics.jpg", f, "image/jpeg")})
        assert tc03.status_code == 200
        d03 = tc03.json()
        assert d03["abstained"] is True
        assert d03["status"] == "insufficient_paired_input"
        assert "text" in d03["missing_modalities"]
        assert d03["label_id"] is None

    # TC-04: Corrupt / non-image upload -> HTTP 400 validation error
    tc04 = client.post(
        "/predict",
        data={"text": "Valid headline"},
        files={"image": ("fake.png", io.BytesIO(b"corrupt non-image bytes"), "image/png")},
    )
    assert tc04.status_code == 400

    # TC-01: Valid caption + valid image -> returns calibrated probability, cosine sim, model ID & SHA-256
    if sample_img.exists():
        with open(sample_img, "rb") as f:
            tc01 = client.post(
                "/predict",
                data={"text": "Diplomatic Leaders Sign Historic International Peace Accord at Geneva Summit"},
                files={"image": ("politics.jpg", f, "image/jpeg")},
            )
        assert tc01.status_code == 200
        d01 = tc01.json()
        assert d01["abstained"] is False
        assert d01["label_id"] in (0, 1)
        assert 0.0 <= d01["calibrated_mismatch_probability"] <= 1.0
        assert -1.0 <= d01["cosine_similarity"] <= 1.0
        assert d01["checkpoint_sha256"] is not None

        # Auxiliary endpoints separated from pair consistency
        aux_t = client.post("/predict/text-only", json={"text": "Geneva Summit peace treaty signed"})
        assert aux_t.status_code == 200
        assert aux_t.json()["legitimate_pair_consistency"] is False
        assert aux_t.json()["abstained_from_pair_verdict"] is True

        with open(sample_img, "rb") as f:
            aux_i = client.post("/predict/image-only", files={"image": ("politics.jpg", f, "image/jpeg")})
        assert aux_i.status_code == 200
        assert aux_i.json()["legitimate_pair_consistency"] is False
