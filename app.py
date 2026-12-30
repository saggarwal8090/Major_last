"""
Optional Streamlit Demo Dashboard (updated to use the calibrated trained CLIPFusionMLP
production bundle and incomplete-input abstention protocol).
Primary recommended UI is the React + Vite frontend in frontend/.
"""

import json
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

from src.models import CLIPEncoderService, CLIPFusionMLP, clean_caption

st.set_page_config(
    page_title="Multimodal Text-Image Consistency Detector",
    page_icon="🔍",
    layout="wide",
)

BUNDLE_DIR = Path("saved_models/production_bundle")


@st.cache_resource
def load_runtime():
    manifest_path = BUNDLE_DIR / "bundle_manifest.json"
    if not manifest_path.exists():
        return None, None, {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_svc = CLIPEncoderService(
        model_name=manifest.get("clip_model_name", "openai/clip-vit-base-patch32"),
        device=device,
    )
    fusion_model = CLIPFusionMLP(embed_dim=clip_svc.embed_dim, mode="full").to(device)
    ckpt = torch.load(BUNDLE_DIR / "clip_fusion_mlp.pt", map_location=device, weights_only=False)
    fusion_model.load_state_dict(ckpt["model_state_dict"])
    fusion_model.eval()
    return clip_svc, fusion_model, manifest


clip_svc, fusion_model, manifest = load_runtime()

st.title("Multimodal Text-Image Consistency Detector")
st.caption(
    "Assesses learned caption-image pair consistency (Matched vs Mismatched) using "
    "paired CLIP representations and temperature-scaled calibration. Not independent proof of factual truth."
)

if clip_svc is None or fusion_model is None:
    st.error("Production model bundle not found. Run `python -m src.train` first.")
    st.stop()

meta = manifest["models"]["clip_fusion_mlp"]
with st.sidebar:
    st.subheader("Active Model Bundle")
    st.code(f"Model: clip_fusion_mlp (1537-d)\nProtocol: {meta['trained_protocol']}\nTemp T: {meta['temperature']}\nSHA-256: {meta['checkpoint_sha256'][:14]}...")
    thresh = st.slider("Mismatch Probability Threshold", 0.10, 0.90, float(meta["optimal_threshold"]), 0.01)

col1, col2 = st.columns(2)
with col1:
    caption = st.text_area("News Caption / Claim Text", height=120)
    upload = st.file_uploader("Upload Associated Image", type=["png", "jpg", "jpeg", "webp"])
with col2:
    pil_img = None
    if upload is not None:
        try:
            pil_img = Image.open(upload).convert("RGB")
            st.image(pil_img, caption="Uploaded Image", use_container_width=True)
        except Exception as exc:
            st.error(f"Invalid or corrupt image: {exc}")

if st.button("Assess Pair Consistency", type="primary"):
    cleaned = clean_caption(caption)
    if not cleaned or pil_img is None:
        st.warning("Insufficient input to assess text-image consistency: both caption and image are required.")
    else:
        with torch.no_grad():
            zt = clip_svc.encode_text([cleaned])
            zv = clip_svc.encode_images([pil_img])
            out = fusion_model(zt, zv)
            logit = float(out["logits"].item())
            cos_sim = float(out["cos_sim"].item())
            prob = float(torch.sigmoid(torch.tensor(logit / max(float(meta["temperature"]), 1e-3))).item())

        u_lo = max(0.05, thresh - 0.08)
        u_hi = min(0.95, thresh + 0.08)
        if u_lo <= prob <= u_hi:
            st.warning(f"Uncertain / needs verification — Calibrated P(Mismatch) = {prob*100:.1f}%, Cosine = {cos_sim:.4f}")
        elif prob >= thresh:
            st.error(f"Pair appears mismatched — Calibrated P(Mismatch) = {prob*100:.1f}%, Cosine = {cos_sim:.4f}")
        else:
            st.success(f"Pair appears matched — Calibrated P(Mismatch) = {prob*100:.1f}%, Cosine = {cos_sim:.4f}")
