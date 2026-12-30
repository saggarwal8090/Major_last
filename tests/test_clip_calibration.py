"""
Calibration & Cross-Modal Separation Verification (using frozen paired CLIP + trained bundle).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import CLIPEncoderService, CLIPFusionMLP


def test_clip_paired_cosine_and_calibrated_fusion_separation():
    bundle_manifest = PROJECT_ROOT / "saved_models" / "production_bundle" / "bundle_manifest.json"
    img_path = PROJECT_ROOT / "data" / "images" / "politics_conference.jpg"
    if not bundle_manifest.exists() or not img_path.exists():
        pytest.skip("Production bundle or demo preset image not present.")

    manifest = json.loads(bundle_manifest.read_text(encoding="utf-8"))
    meta = manifest["models"]["clip_fusion_mlp"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clip_svc = CLIPEncoderService(model_name=manifest["clip_model_name"], device=device)
    model = CLIPFusionMLP(embed_dim=clip_svc.embed_dim, mode="full").to(device)
    ckpt = torch.load(PROJECT_ROOT / "saved_models" / "production_bundle" / "clip_fusion_mlp.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    img = Image.open(img_path).convert("RGB")
    matched_text = "Diplomatic Leaders Sign Historic International Peace Accord at Geneva Summit"
    mismatched_text = "Severe flash floods in Miami submerge major highways and downtown districts"

    with torch.no_grad():
        zv = clip_svc.encode_images([img])
        zt_match = clip_svc.encode_text([matched_text])
        zt_mis = clip_svc.encode_text([mismatched_text])

        out_match = model(zt_match, zv)
        out_mis = model(zt_mis, zv)

        temp = float(meta["temperature"])
        prob_mis_on_matched = float(torch.sigmoid(out_match["logits"] / max(temp, 1e-3)).item())
        prob_mis_on_mismatched = float(torch.sigmoid(out_mis["logits"] / max(temp, 1e-3)).item())

        cos_match = float(out_match["cos_sim"].item())
        cos_mis = float(out_mis["cos_sim"].item())

    assert cos_match > cos_mis, f"Expected matched cosine ({cos_match:.4f}) > mismatched ({cos_mis:.4f})"
    assert prob_mis_on_mismatched > prob_mis_on_matched, (
        f"Expected higher mismatch probability for mismatched pair ({prob_mis_on_mismatched:.4f}) "
        f"than matched pair ({prob_mis_on_matched:.4f})"
    )
