"""
FastAPI Inference Service for Multimodal Text-Image Consistency Detection.

Implements Report Section 4.11, Section 4.13, Table 4.3, and Verification Cases TC-01..TC-04:
  - GET  /health              : Service readiness, model ID, checkpoint SHA-256, calibration T
  - POST /predict             : Paired caption + image assessment with explicit abstention
                                on missing modalities (TC-02, TC-03) and strict validation
                                on corrupt/non-image uploads (TC-04)
  - POST /predict/text-only   : Clearly separated auxiliary text-only shortcut control
  - POST /predict/image-only  : Clearly separated auxiliary image-only shortcut control
  - GET  /experiments/summary : Read-only aggregate evaluation & audit summary
  - GET  /presets             : Safe demo image-caption preset metadata & thumbnails
"""

from __future__ import annotations

import hashlib
import threading
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import (
    CLIPEncoderService,
    CLIPFusionMLP,
    UnimodalControlClassifier,
    clean_caption,
)

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUNDLE_DIR = PROJECT_ROOT / "saved_models" / "production_bundle"
RESULTS_SUMMARY_PATH = PROJECT_ROOT / "results" / "metrics_summary.json"
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB upload cap

RESPONSIBLE_NOTICE = (
    "Pair-consistency output reflects learned cross-modal alignment relative to the "
    "evaluation benchmark. It is not independent documentary proof of factual truth, "
    "event authenticity, or intent to deceive."
)

DEMO_PRESETS = [
    {
        "id": "preset_politics_match",
        "title": "International Diplomatic Press Conference",
        "caption": "Diplomatic Leaders Sign Historic International Peace Accord at Geneva Summit",
        "image_file": "politics_conference.jpg",
        "category": "Matched Pair (TC-01)",
    },
    {
        "id": "preset_flood_mismatch",
        "title": "Flood Claim Paired with Press Conference Photo",
        "caption": "Severe flash floods in Miami submerge major highways and downtown districts",
        "image_file": "politics_conference.jpg",
        "category": "Cross-Topic Mismatch",
    },
    {
        "id": "preset_visible_damage",
        "title": "Rescue workers on a damaged street",
        "caption": "Emergency workers in safety vests walk along a cracked street beside a damaged brick building and piles of rubble.",
        "image_file": "disaster_earthquake.jpg",
        "category": "Visible scene",
    },
    {
        "id": "preset_earthquake_match",
        "title": "Earthquake headline with magnitude and location",
        "caption": "Massive Magnitude 7.2 Earthquake Strikes Coastal Province Causing Widespread Structural Damage",
        "image_file": "disaster_earthquake.jpg",
        "category": "Specific details require verification",
    },
    {
        "id": "preset_tech_match",
        "title": "Semiconductor Cleanroom Wafer Inspection",
        "caption": "Semiconductor Foundry Begins Commercial Production of Sub-2nm Silicon Microchips",
        "image_file": "tech_processor.jpg",
        "category": "Matched Pair",
    },
    {
        "id": "preset_sports_mismatch",
        "title": "Earthquake Headline on Basketball Championship Photo",
        "caption": "Massive Magnitude 7.2 Earthquake Strikes Coastal Province Causing Widespread Structural Damage",
        "image_file": "sports_championship.jpg",
        "category": "Cross-Topic Mismatch",
    },
]

app = FastAPI(
    title="Multimodal Text-Image Consistency API",
    description="Leakage-audited, temperature-calibrated CLIP pair-consistency detector with incomplete-input abstention.",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[v.strip() for v in os.getenv("ALLOWED_ORIGINS", "").split(",") if v.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class RuntimeBundle:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.clip_service: Optional[CLIPEncoderService] = None
        self.fusion_model: Optional[CLIPFusionMLP] = None
        self.text_control_model: Optional[UnimodalControlClassifier] = None
        self.image_control_model: Optional[UnimodalControlClassifier] = None
        self.manifest: Dict[str, Any] = {}
        self.loaded = False
        self.lock = threading.Lock()

    def load(self) -> None:
        with self.lock:
            self._load_once()

    def _load_once(self) -> None:
        if self.loaded:
            return
        manifest_path = BUNDLE_DIR / "bundle_manifest.json"
        if manifest_path.exists():
            self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            self.manifest = {
                "bundle_version": "untrained-fallback",
                "clip_model_name": "openai/clip-vit-base-patch32",
                "clip_revision": "local",
                "cosine_threshold_tau": 0.20,
                "models": {},
            }

        for name in ("clip_fusion_mlp", "text_only", "image_only"):
            path = BUNDLE_DIR / f"{name}.pt"
            expected = self.manifest["models"].get(name, {}).get("checkpoint_sha256")
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Checkpoint verification failed for {name}")

        clip_name = self.manifest.get("clip_model_name", "openai/clip-vit-base-patch32")
        self.clip_service = CLIPEncoderService(model_name=clip_name, device=self.device, revision=self.manifest.get("clip_revision") if manifest_path.exists() else None)

        # Load frozen primary CLIP Fusion MLP (1537-d)
        fusion_ckpt_path = BUNDLE_DIR / "clip_fusion_mlp.pt"
        if fusion_ckpt_path.exists():
            ckpt = torch.load(fusion_ckpt_path, map_location=self.device, weights_only=True)
            model = CLIPFusionMLP(embed_dim=self.clip_service.embed_dim, mode="full").to(self.device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self.fusion_model = model

        # Load optional auxiliary unimodal controls
        txt_ckpt_path = BUNDLE_DIR / "text_only.pt"
        if txt_ckpt_path.exists():
            ckpt = torch.load(txt_ckpt_path, map_location=self.device, weights_only=True)
            m = UnimodalControlClassifier(modality="text", input_dim=self.clip_service.embed_dim).to(self.device)
            m.load_state_dict(ckpt["model_state_dict"])
            m.eval()
            self.text_control_model = m

        img_ckpt_path = BUNDLE_DIR / "image_only.pt"
        if img_ckpt_path.exists():
            ckpt = torch.load(img_ckpt_path, map_location=self.device, weights_only=True)
            m = UnimodalControlClassifier(modality="image", input_dim=self.clip_service.embed_dim).to(self.device)
            m.load_state_dict(ckpt["model_state_dict"])
            m.eval()
            self.image_control_model = m

        self.loaded = True


RUNTIME = RuntimeBundle()


def _validate_and_decode_image(raw_bytes: bytes) -> Image.Image:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds maximum allowed size of {MAX_IMAGE_BYTES // (1024 * 1024)} MB.",
        )
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            if probe.format not in {"JPEG", "PNG", "WEBP"}:
                raise HTTPException(415, "Upload a JPEG, PNG or WebP image.")
            if probe.width * probe.height > 16_000_000:
                raise HTTPException(413, "Image exceeds 16 megapixels.")
            probe.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if w < 16 or h < 16:
                raise HTTPException(
                    status_code=400,
                    detail=f"Image resolution ({w}x{h}) is too small; minimum 16x16 required.",
                )
            return rgb
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupt image upload.",
        )


class PairPredictionResponse(BaseModel):
    status: str
    abstained: bool
    missing_modalities: List[str] = []
    mode: str
    label_id: Optional[int] = None
    label_name: str
    verdict: str
    status_color: str
    is_uncertain: bool = False
    calibrated_mismatch_probability: Optional[float] = None
    uncalibrated_mismatch_probability: Optional[float] = None
    match_likelihood_pct: Optional[float] = None
    raw_logit: Optional[float] = None
    cosine_similarity: Optional[float] = None
    cosine_threshold_tau: Optional[float] = None
    temperature: Optional[float] = None
    decision_threshold: Optional[float] = None
    uncertain_band: Optional[List[float]] = None
    image_topic: Optional[str] = None
    headline_topic: Optional[str] = None
    topic_agreement: Optional[float] = None
    model_id: str
    model_version: str
    checkpoint_sha256: Optional[str] = None
    latency_ms: float
    interpretation_notice: str


class AuxiliaryTextRequest(BaseModel):
    text: str = Field(max_length=4096)


class AuxiliaryControlResponse(BaseModel):
    status: str
    mode: str
    legitimate_pair_consistency: bool = False
    abstained_from_pair_verdict: bool = True
    predicted_mismatch_risk: float
    predicted_label_name: str
    model_id: str
    checkpoint_sha256: Optional[str] = None
    latency_ms: float
    warning_notice: str


@app.get("/health")
def health_check() -> Dict[str, Any]:
    RUNTIME.load()
    fusion_meta = RUNTIME.manifest.get("models", {}).get("clip_fusion_mlp", {})
    return {
        "status": "healthy" if RUNTIME.fusion_model is not None else "degraded_no_checkpoint",
        "ready": RUNTIME.fusion_model is not None and RUNTIME.clip_service is not None,
        "bundle_version": RUNTIME.manifest.get("bundle_version"),
        "clip_model_name": RUNTIME.manifest.get("clip_model_name"),
        "clip_revision": RUNTIME.manifest.get("clip_revision"),
        "primary_model_id": "clip_fusion_mlp",
        "checkpoint_sha256": fusion_meta.get("checkpoint_sha256"),
        "trained_protocol": fusion_meta.get("trained_protocol"),
        "calibration_temperature": fusion_meta.get("temperature"),
        "decision_threshold": fusion_meta.get("optimal_threshold"),
        "uncertain_band": [fusion_meta.get("uncertain_low"), fusion_meta.get("uncertain_high")],
        "auxiliary_controls_ready": {
            "text_only": RUNTIME.text_control_model is not None,
            "image_only": RUNTIME.image_control_model is not None,
        },
        "device": str(RUNTIME.device),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }


@app.post("/predict", response_model=PairPredictionResponse)
def predict_pair_consistency(
    text: Optional[str] = Form(None, max_length=4096, description="News caption or claim text"),
    image: Optional[UploadFile] = File(None, description="Associated image file (.jpg, .png, .webp)"),
    threshold: Optional[float] = Form(None, ge=0.05, le=0.95, description="Optional override for mismatch probability threshold"),
) -> PairPredictionResponse:
    """
    Assesses text-image pair consistency.
    Enforces incomplete-input abstention when either text or image is omitted (TC-02, TC-03)
    and strict validation error on corrupt/non-image uploads (TC-04).
    """
    t_start = time.perf_counter()
    RUNTIME.load()
    fusion_meta = RUNTIME.manifest.get("models", {}).get("clip_fusion_mlp", {})
    ckpt_hash = fusion_meta.get("checkpoint_sha256")
    bundle_ver = str(RUNTIME.manifest.get("bundle_version", "3.0.0"))

    # 1. Incomplete-Input Abstention Protocol (Report Sec 4.11, TC-02, TC-03)
    cleaned_text = clean_caption(text or "")
    has_text = bool(cleaned_text)
    image_bytes: Optional[bytes] = None
    has_image = False
    if image is not None and (image.filename or "") != "":
        image_bytes = image.file.read(MAX_IMAGE_BYTES + 1)
        has_image = len(image_bytes) > 0

    missing: List[str] = []
    if not has_text:
        missing.append("text")
    if not has_image:
        missing.append("image")

    if missing:
        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return PairPredictionResponse(
            status="insufficient_paired_input",
            abstained=True,
            missing_modalities=missing,
            mode="pair_consistency_abstained",
            label_id=None,
            label_name="Insufficient Input",
            verdict="Insufficient input to assess text-image consistency",
            status_color="amber",
            is_uncertain=True,
            model_id="clip_fusion_mlp",
            model_version=bundle_ver,
            checkpoint_sha256=ckpt_hash,
            latency_ms=elapsed_ms,
            interpretation_notice=(
                f"Missing required modality ({', '.join(missing)}). Cross-modal consistency "
                "requires both a caption and an image; the system explicitly abstains rather "
                "than guessing or treating a single modality as matched/mismatched."
            ),
        )

    # 2. Validate & decode uploaded image (TC-04)
    pil_image = _validate_and_decode_image(image_bytes or b"")

    if RUNTIME.clip_service is None or RUNTIME.fusion_model is None:
        raise HTTPException(
            status_code=503,
            detail="Trained production checkpoint not found. Run python -m src.train first.",
        )

    # 3. Extract paired CLIP representations & evaluate fusion classifier
    with torch.no_grad():
        zt = RUNTIME.clip_service.encode_text([cleaned_text])
        zv = RUNTIME.clip_service.encode_images([pil_image])
        out = RUNTIME.fusion_model(zt, zv)
        raw_logit = float(out["logits"].item())
        cos_sim = float(out["cos_sim"].item())
        uncal_prob = float(torch.sigmoid(torch.tensor(raw_logit)).item())

        temp = float(fusion_meta.get("temperature", 1.0))
        cal_prob = float(torch.sigmoid(torch.tensor(raw_logit / max(temp, 1e-3))).item())

        ctx = RUNTIME.clip_service.describe_domain_context(zt, zv)

    opt_thresh = float(threshold if threshold is not None else fusion_meta.get("optimal_threshold", 0.50))
    u_low = float(fusion_meta.get("uncertain_low", max(0.05, opt_thresh - 0.08)))
    u_high = float(fusion_meta.get("uncertain_high", min(0.95, opt_thresh + 0.08)))
    if threshold is not None:
        u_low = max(0.05, opt_thresh - 0.08)
        u_high = min(0.95, opt_thresh + 0.08)

    in_uncertain_band = (u_low <= cal_prob <= u_high)
    pred_label = 1 if cal_prob >= opt_thresh else 0

    if in_uncertain_band:
        verdict = "Uncertain / needs verification"
        status_color = "amber"
        label_name = "Uncertain"
    elif pred_label == 1:
        verdict = "Pair appears mismatched"
        status_color = "red"
        label_name = "Mismatched"
    else:
        verdict = "Pair appears matched"
        status_color = "green"
        label_name = "Matched"

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    return PairPredictionResponse(
        status="success",
        abstained=False,
        missing_modalities=[],
        mode="multimodal_pair_consistency",
        label_id=pred_label,
        label_name=label_name,
        verdict=verdict,
        status_color=status_color,
        is_uncertain=in_uncertain_band,
        calibrated_mismatch_probability=round(cal_prob, 4),
        uncalibrated_mismatch_probability=round(uncal_prob, 4),
        match_likelihood_pct=round((1.0 - cal_prob) * 100.0, 1),
        raw_logit=round(raw_logit, 4),
        cosine_similarity=round(cos_sim, 4),
        cosine_threshold_tau=RUNTIME.manifest.get("cosine_threshold_tau"),
        temperature=round(temp, 4),
        decision_threshold=round(opt_thresh, 4),
        uncertain_band=[round(u_low, 4), round(u_high, 4)],
        image_topic=ctx["image_topic"],
        headline_topic=ctx["headline_topic"],
        topic_agreement=ctx["topic_agreement"],
        model_id="clip_fusion_mlp",
        model_version=bundle_ver,
        checkpoint_sha256=ckpt_hash,
        latency_ms=elapsed_ms,
        interpretation_notice=RESPONSIBLE_NOTICE,
    )


@app.post("/predict/text-only", response_model=AuxiliaryControlResponse)
def predict_text_only(payload: AuxiliaryTextRequest) -> AuxiliaryControlResponse:
    """
    Auxiliary unimodal diagnostic control (Report Sec 4.7, 4.11, Table 4.3).
    Evaluates linguistic shortcut patterns only; explicitly separated from pair consistency.
    """
    t_start = time.perf_counter()
    cleaned = clean_caption(payload.text)
    if not cleaned:
        raise HTTPException(status_code=400, detail="Caption text cannot be empty.")

    RUNTIME.load()
    if RUNTIME.clip_service is None or RUNTIME.text_control_model is None:
        raise HTTPException(status_code=503, detail="Text-only control checkpoint not available.")

    meta = RUNTIME.manifest.get("models", {}).get("text_only", {})
    temp = float(meta.get("temperature", 1.0))

    with torch.no_grad():
        zt = RUNTIME.clip_service.encode_text([cleaned])
        out = RUNTIME.text_control_model(text_features=zt)
        logit = float(out["logits"].item())
        prob = float(torch.sigmoid(torch.tensor(logit / max(temp, 1e-3))).item())

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return AuxiliaryControlResponse(
        status="auxiliary_only",
        mode="auxiliary_text_only",
        legitimate_pair_consistency=False,
        abstained_from_pair_verdict=True,
        predicted_mismatch_risk=round(prob, 4),
        predicted_label_name="Higher dataset-pattern mismatch prior" if prob >= 0.5 else "Lower dataset-pattern mismatch prior",
        model_id="text_only",
        checkpoint_sha256=meta.get("checkpoint_sha256"),
        latency_ms=elapsed_ms,
        warning_notice=(
            "Auxiliary text-only shortcut control: cannot judge text-image consistency "
            "without an accompanying image. Outputs reflect benchmark caption priors only."
        ),
    )


@app.post("/predict/image-only", response_model=AuxiliaryControlResponse)
def predict_image_only(
    image: UploadFile = File(..., description="Image file for auxiliary unimodal control"),
) -> AuxiliaryControlResponse:
    """
    Auxiliary image-only diagnostic control (Report Sec 4.7, 4.11, Table 4.3).
    Evaluates visual/source shortcut patterns only; explicitly separated from pair consistency.
    """
    t_start = time.perf_counter()
    raw_bytes = image.file.read(MAX_IMAGE_BYTES + 1)
    pil_image = _validate_and_decode_image(raw_bytes)

    RUNTIME.load()
    if RUNTIME.clip_service is None or RUNTIME.image_control_model is None:
        raise HTTPException(status_code=503, detail="Image-only control checkpoint not available.")

    meta = RUNTIME.manifest.get("models", {}).get("image_only", {})
    temp = float(meta.get("temperature", 1.0))

    with torch.no_grad():
        zv = RUNTIME.clip_service.encode_images([pil_image])
        out = RUNTIME.image_control_model(image_features=zv)
        logit = float(out["logits"].item())
        prob = float(torch.sigmoid(torch.tensor(logit / max(temp, 1e-3))).item())

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return AuxiliaryControlResponse(
        status="auxiliary_only",
        mode="auxiliary_image_only",
        legitimate_pair_consistency=False,
        abstained_from_pair_verdict=True,
        predicted_mismatch_risk=round(prob, 4),
        predicted_label_name="Higher dataset-pattern mismatch prior" if prob >= 0.5 else "Lower dataset-pattern mismatch prior",
        model_id="image_only",
        checkpoint_sha256=meta.get("checkpoint_sha256"),
        latency_ms=elapsed_ms,
        warning_notice=(
            "Auxiliary image-only shortcut control: cannot judge text-image consistency "
            "without an accompanying caption. Outputs reflect benchmark visual priors only."
        ),
    )


@app.get("/experiments/summary")
def get_experiments_summary() -> Dict[str, Any]:
    if not RESULTS_SUMMARY_PATH.exists():
        raise HTTPException(status_code=404, detail="Experiment summary not generated yet.")
    return json.loads(RESULTS_SUMMARY_PATH.read_text(encoding="utf-8"))


@app.get("/experiments/figure/{figure_name}")
def get_experiment_figure(figure_name: str):
    allowed = {
        "confusion_matrix.png": PROJECT_ROOT / "results" / "confusion_matrix.png",
        "confusion_matrix_protocol_a.png": PROJECT_ROOT / "results" / "figures" / "confusion_matrix_protocol_a.png",
        "confusion_matrix_protocol_b.png": PROJECT_ROOT / "results" / "figures" / "confusion_matrix_protocol_b.png",
        "reliability_protocol_a.png": PROJECT_ROOT / "results" / "figures" / "reliability_protocol_a.png",
        "reliability_protocol_b.png": PROJECT_ROOT / "results" / "figures" / "reliability_protocol_b.png",
        "protocol_a_vs_b_comparison.png": PROJECT_ROOT / "results" / "figures" / "protocol_a_vs_b_comparison.png",
    }
    target = allowed.get(figure_name)
    if target is None or not target.exists():
        raise HTTPException(status_code=404, detail="Requested evaluation figure not found.")
    return FileResponse(target)


@app.get("/presets")
def list_demo_presets() -> Dict[str, Any]:
    items = []
    for p in DEMO_PRESETS:
        img_path = PROJECT_ROOT / "data" / "images" / p["image_file"]
        if img_path.exists():
            items.append({**p, "image_url": f"/presets/image/{p['image_file']}"})
    return {"presets": items}


@app.get("/presets/image/{filename}")
def get_preset_image(filename: str):
    allowed_files = {p["image_file"] for p in DEMO_PRESETS}
    if filename not in allowed_files:
        raise HTTPException(status_code=404, detail="Preset image not found.")
    target = PROJECT_ROOT / "data" / "images" / filename
    if not target.exists():
        raise HTTPException(status_code=404, detail="Preset image missing on disk.")
    return FileResponse(target)
