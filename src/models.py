"""
Multimodal Fake News Text-Image Consistency Models.

Implements the architecture specified in the Progress Report (Chapters 2 & 4)
together with cross-architecture inspirations from faiazrahman/Multimodal-Fake-News-Detection:

  1. clean_caption(): Conservative text cleaning retaining named entities, numbers & dates.
  2. CLIPEncoderService: Single pretrained CLIP checkpoint (frozen) extracting L2-normalised
     text (zt) and image (zv) embeddings and cosine similarity s(t, v) = zt · zv.
  3. SentenceTextEncoder: Independent linguistic encoder (all-mpnet-base-v2 / BERT)
     used ONLY with explicit trained alignment (never raw unaligned cosine similarity).
  4. CLIPFusionMLP:
       - mode="full":        h = [zt ; zv ; zt * zv ; s(t, v)]  -> 1537-d (Eq. 4.2)
       - mode="no_sim":      h = [zt ; zv ; zt * zv]            -> 1536-d (ablation)
       - mode="concat_only": h = [zt ; zv]                      -> 1024-d (ablation)
  5. UnimodalControlClassifier:
       - Diagnostic text-only or image-only classifier testing dataset shortcuts.
  6. BertClipAlignedClassifier:
       - Report Table 4.2 Row 6 + reference-repo JointTextImage projection alignment:
         learns projection layers mapping MPNet/BERT text + CLIP image into a shared
         aligned space with contrastive cosine alignment + interaction fusion.
  7. LowRankBilinearFusionClassifier:
       - Reference-repo inspired low-rank cross-modal factor interaction model.
"""

from __future__ import annotations

import os
import re
import html
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Explicit positive-class convention (Report Section 3.2 & 4.10)
LABEL_MATCHED = 0
LABEL_MISMATCHED = 1

LABEL_DESCRIPTIONS = {
    0: "Pair appears matched",
    1: "Pair appears mismatched",
}

NEWS_DOMAINS = [
    "natural disaster, earthquake, wildfire, flood, storm, hurricane, accident, emergency, rescue",
    "sports, athletics, basketball, soccer, football, tennis, tournament, championship, match, race",
    "politics, government, president, election, conference, summit, parliament, diplomacy, speech, treaty",
    "technology, computing, semiconductor, artificial intelligence, processor, software, hardware, space, innovation",
    "business, finance, economy, stock market, corporate earnings, banking, trade",
    "entertainment, celebrity, movie premiere, music concert, theater, Hollywood, awards",
    "culinary, food dining, restaurant, cooking, recipe, dish, baking",
]

DOMAIN_LABELS = [
    "Disaster / Emergency",
    "Sports / Athletics",
    "Politics / Government",
    "Technology / Science",
    "Business / Finance",
    "Entertainment / Culture",
    "Food / Dining",
]


def clean_caption(text: str) -> str:
    """
    Conservative caption cleaning (Report Section 4.4):
      - Unescapes HTML entities and strips broken markup tags.
      - Collapses redundant whitespace and control characters.
      - Retains named entities, numbers, dates, time references, and punctuation.
    """
    if not isinstance(text, str):
        return ""
    cleaned = html.unescape(text)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"[\r\n\t\x00-\x1f\x7f]+", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


def resolve_local_hf_snapshot(model_name: str) -> str:
    """Uses local HuggingFace cache snapshot if present to avoid redundant network calls."""
    safe_name = "models--" + model_name.replace("/", "--")
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / safe_name / "snapshots"
    if hub_dir.exists():
        for snap in sorted(hub_dir.iterdir()):
            if snap.is_dir() and (snap / "config.json").exists():
                return str(snap)
    return model_name


class CLIPEncoderService:
    """
    Frozen paired CLIP encoder service using one checkpoint for both text and vision towers.
    Guarantees a shared L2-normalised embedding space (Report Section 4.5).
    """

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: Optional[torch.device] = None,
        revision: Optional[str] = None,
    ):
        self.model_name = model_name
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        resolved = model_name if revision else resolve_local_hf_snapshot(model_name)
        self.resolved_source = resolved

        self.model = CLIPModel.from_pretrained(resolved, revision=revision).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.processor = CLIPProcessor.from_pretrained(resolved, revision=revision)

        self.embed_dim = int(self.model.config.projection_dim)
        self.revision = getattr(self.model.config, "_commit_hash", None) or Path(resolved).name

        # Precompute semantic domain descriptors for explanatory telemetry ONLY
        domain_prompts = [f"a news photograph of {d}" for d in NEWS_DOMAINS]
        inp_dom = self.processor(text=domain_prompts, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            dom_out = self.model.get_text_features(**inp_dom)
            if not isinstance(dom_out, torch.Tensor):
                dom_out = dom_out.pooler_output if hasattr(dom_out, "pooler_output") else dom_out[0]
            self.domain_features = F.normalize(dom_out, p=2, dim=-1)

    @staticmethod
    def _extract_tensor(out: Any) -> torch.Tensor:
        if isinstance(out, torch.Tensor):
            return out
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        if hasattr(out, "text_embeds") and out.text_embeds is not None:
            return out.text_embeds
        if hasattr(out, "image_embeds") and out.image_embeds is not None:
            return out.image_embeds
        return out[0]

    @torch.no_grad()
    def encode_text(self, texts: List[str]) -> torch.Tensor:
        cleaned = [clean_caption(t) for t in texts]
        inputs = self.processor(
            text=cleaned,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to(self.device)
        feats = self._extract_tensor(self.model.get_text_features(**inputs))
        return F.normalize(feats, p=2, dim=-1)

    @torch.no_grad()
    def encode_images(self, images: List[Image.Image]) -> torch.Tensor:
        rgb_images = [img.convert("RGB") if img.mode != "RGB" else img for img in images]
        inputs = self.processor(images=rgb_images, return_tensors="pt").to(self.device)
        feats = self._extract_tensor(self.model.get_image_features(**inputs))
        return F.normalize(feats, p=2, dim=-1)

    @torch.no_grad()
    def describe_domain_context(
        self,
        text_feat: torch.Tensor,
        image_feat: torch.Tensor,
    ) -> Dict[str, Any]:
        """Diagnostic domain topic distribution for human interpretability (not used in classifier)."""
        img_scores = (self.domain_features @ image_feat.T).squeeze(-1)
        img_probs = F.softmax(img_scores * 8.0, dim=0).cpu()
        txt_scores = (self.domain_features @ text_feat.T).squeeze(-1)
        txt_probs = F.softmax(txt_scores * 5.0, dim=0).cpu()

        img_idx = int(img_probs.argmax().item())
        txt_idx = int(txt_probs.argmax().item())
        bhattacharyya = float(torch.sum(torch.sqrt(img_probs * txt_probs)).item())

        return {
            "image_topic": DOMAIN_LABELS[img_idx],
            "headline_topic": DOMAIN_LABELS[txt_idx],
            "topic_agreement": round(bhattacharyya, 4),
            "same_broad_topic": bool(img_idx == txt_idx),
        }


class SentenceTextEncoder:
    """
    Independent text encoder (all-mpnet-base-v2 / BERT-family) inspired by
    faiazrahman/Multimodal-Fake-News-Detection. Used for trained alignment ablation
    and Fakeddit auxiliary tasks.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-mpnet-base-v2",
        device: Optional[torch.device] = None,
    ):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        resolved = resolve_local_hf_snapshot(model_name)
        self.encoder = SentenceTransformer(resolved, device=str(self.device))
        self.embed_dim = int(self.encoder.get_embedding_dimension())

    @torch.no_grad()
    def encode_text(self, texts: List[str], batch_size: int = 64) -> torch.Tensor:
        cleaned = [clean_caption(t) for t in texts]
        emb = self.encoder.encode(
            cleaned,
            batch_size=batch_size,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return emb.detach().cpu().float()


def build_clip_fusion_features(
    text_features: torch.Tensor,
    image_features: torch.Tensor,
    mode: str = "full",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Constructs explicit cross-modal feature vector h per Report Eq. (4.2):
      - "full":        [zt ; zv ; zt * zv ; s(t, v)]  (3D + 1 = 1537-d for ViT-B/32)
      - "no_sim":      [zt ; zv ; zt * zv]            (3D = 1536-d)
      - "concat_only": [zt ; zv]                      (2D = 1024-d)
    """
    zt = F.normalize(text_features, p=2, dim=-1)
    zv = F.normalize(image_features, p=2, dim=-1)
    cos_sim = torch.sum(zt * zv, dim=-1, keepdim=True)

    if mode == "full":
        h = torch.cat([zt, zv, zt * zv, cos_sim], dim=-1)
    elif mode == "no_sim":
        h = torch.cat([zt, zv, zt * zv], dim=-1)
    elif mode == "concat_only":
        h = torch.cat([zt, zv], dim=-1)
    else:
        raise ValueError(f"Unknown CLIP fusion mode: {mode}")
    return h, cos_sim


class CLIPFusionMLP(nn.Module):
    """
    Primary lightweight multimodal classifier (Report Eq. 4.2 & 4.3).
    Operates on h = [zt ; zv ; zt * zv ; s(t, v)] (1537-d for ViT-B/32).

    Architecture note:
      Raw L2-normalized CLIP vectors (512-d each) have coordinate magnitudes ~0.044,
      while zt * zv has magnitude ~0.002 and sum(zt * zv) = s(t, v).
      To prevent the 1,536 high-dimensional coordinates from drowning out the aligned
      similarity signal and overfitting small sample counts, we apply block-balanced
      scaling, strong bottleneck regularization, and (in 'full' mode) a residual
      skip branch from s(t, v) alongside the nonlinear interaction MLP.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        mode: str = "full",
        hidden_dims: Tuple[int, int] = (64, 32),
        dropout: float = 0.45,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.mode = mode
        self.inter_scale = float(embed_dim ** 0.5)

        if mode == "full":
            in_dim = 3 * embed_dim + 1
        elif mode == "no_sim":
            in_dim = 3 * embed_dim
        elif mode == "concat_only":
            in_dim = 2 * embed_dim
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        self.in_dim = in_dim
        h1, h2 = hidden_dims
        self.emb_drop = nn.Dropout(dropout * 0.6)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h2, 1),
        )
        # Learnable cosine residual skip for 'full' mode (initialized towards mismatch = -cos)
        if mode == "full":
            self.cos_skip = nn.Linear(1, 1)
            nn.init.constant_(self.cos_skip.weight, -10.0)
            nn.init.constant_(self.cos_skip.bias, 2.8)
            self.res_scale = nn.Parameter(torch.tensor([0.35]))
        else:
            self.cos_skip = None
            self.res_scale = None

    def forward(
        self,
        text_features: torch.Tensor,
        image_features: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        zt = F.normalize(text_features, p=2, dim=-1)
        zv = F.normalize(image_features, p=2, dim=-1)
        cos_sim = torch.sum(zt * zv, dim=-1, keepdim=True)

        if self.mode == "full":
            inter = (zt * zv) * self.inter_scale
            h = torch.cat([self.emb_drop(zt), self.emb_drop(zv), inter, cos_sim], dim=-1)
            logits = self.cos_skip(cos_sim) + self.res_scale * self.mlp(h)
        elif self.mode == "no_sim":
            inter = (zt * zv) * self.inter_scale
            h = torch.cat([self.emb_drop(zt), self.emb_drop(zv), inter], dim=-1)
            logits = self.mlp(h)
        else:
            h = torch.cat([self.emb_drop(zt), self.emb_drop(zv)], dim=-1)
            logits = self.mlp(h)

        return {
            "logits": logits,
            "probability": torch.sigmoid(logits),
            "cos_sim": cos_sim,
        }


class UnimodalControlClassifier(nn.Module):
    """
    Diagnostic unimodal baseline (Text-Only or Image-Only, Report Table 4.2).
    Detects benchmark shortcuts; cannot assess pair consistency on its own.
    """

    def __init__(
        self,
        modality: str = "text",
        input_dim: int = 512,
        hidden_dim: int = 128,
        dropout: float = 0.35,
    ):
        super().__init__()
        if modality not in {"text", "image"}:
            raise ValueError("modality must be 'text' or 'image'")
        self.modality = modality
        self.input_dim = input_dim
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Dropout(dropout * 0.5),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        text_features: Optional[torch.Tensor] = None,
        image_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        feats = text_features if self.modality == "text" else image_features
        if feats is None:
            raise ValueError(f"Missing required {self.modality}_features for unimodal classifier.")
        feats = F.normalize(feats, p=2, dim=-1)
        logits = self.net(feats)
        return {
            "logits": logits,
            "probability": torch.sigmoid(logits),
        }


class BertClipAlignedClassifier(nn.Module):
    """
    Supervised alignment baseline (Report Table 4.2 Row 6 + faiazrahman projection design):
    Learns regularized linear projections mapping MPNet/BERT text features (768-d)
    and CLIP image features (512-d) into a shared aligned space via InfoNCE contrastive
    supervision on matched pairs plus interaction fusion.
    """

    def __init__(
        self,
        text_dim: int = 768,
        image_dim: int = 512,
        projection_dim: int = 128,
        hidden_dim: int = 64,
        dropout: float = 0.40,
    ):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, projection_dim)
        self.image_proj = nn.Linear(image_dim, projection_dim)
        self.logit_scale = nn.Parameter(torch.tensor([float(torch.log(torch.tensor(14.0)))]))

        in_dim = 3 * projection_dim + 1
        self.classifier = nn.Sequential(
            nn.Dropout(dropout * 0.5),
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.cos_skip = nn.Linear(1, 1)
        nn.init.constant_(self.cos_skip.weight, -6.0)
        nn.init.constant_(self.cos_skip.bias, 1.5)
        self.res_scale = nn.Parameter(torch.tensor([0.35]))

    def forward(
        self,
        bert_text_features: torch.Tensor,
        image_features: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        pt = F.normalize(self.text_proj(F.dropout(bert_text_features, p=0.2, training=self.training)), p=2, dim=-1)
        pv = F.normalize(self.image_proj(F.dropout(image_features, p=0.2, training=self.training)), p=2, dim=-1)
        aligned_cos = torch.sum(pt * pv, dim=-1, keepdim=True)
        inter = (pt * pv) * (pt.shape[-1] ** 0.5)
        h = torch.cat([pt, pv, inter, aligned_cos], dim=-1)
        logits = self.cos_skip(aligned_cos) + self.res_scale * self.classifier(h)
        return {
            "logits": logits,
            "probability": torch.sigmoid(logits),
            "aligned_cos_sim": aligned_cos,
            "proj_text": pt,
            "proj_image": pv,
            "logit_scale": self.logit_scale,
        }


class LowRankBilinearFusionClassifier(nn.Module):
    """
    Reference-inspired low-rank cross-modal bilinear fusion ablation.
    Learns rank-k factorized outer interactions alongside cosine similarity.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        proj_dim: int = 64,
        rank: int = 8,
        dropout: float = 0.45,
    ):
        super().__init__()
        self.text_factor = nn.Linear(embed_dim, proj_dim * rank, bias=False)
        self.img_factor = nn.Linear(embed_dim, proj_dim * rank, bias=False)
        self.proj_dim = proj_dim
        self.rank = rank

        in_dim = proj_dim + 2 * embed_dim + 1
        self.head = nn.Sequential(
            nn.Dropout(dropout * 0.5),
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.cos_skip = nn.Linear(1, 1)
        nn.init.constant_(self.cos_skip.weight, -10.0)
        nn.init.constant_(self.cos_skip.bias, 2.8)
        self.res_scale = nn.Parameter(torch.tensor([0.35]))

    def forward(
        self,
        text_features: torch.Tensor,
        image_features: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        zt = F.normalize(text_features, p=2, dim=-1)
        zv = F.normalize(image_features, p=2, dim=-1)
        cos_sim = torch.sum(zt * zv, dim=-1, keepdim=True)

        B = zt.shape[0]
        tf = self.text_factor(F.dropout(zt, p=0.25, training=self.training)).view(B, self.rank, self.proj_dim)
        vf = self.img_factor(F.dropout(zv, p=0.25, training=self.training)).view(B, self.rank, self.proj_dim)
        bilinear = F.normalize(torch.sum(tf * vf, dim=1), p=2, dim=-1)

        h = torch.cat([zt, zv, bilinear, cos_sim], dim=-1)
        logits = self.cos_skip(cos_sim) + self.res_scale * self.head(h)
        return {
            "logits": logits,
            "probability": torch.sigmoid(logits),
            "cos_sim": cos_sim,
        }


class FakedditJointClassifier(nn.Module):
    """
    Separate auxiliary classifier inspired directly by faiazrahman/Multimodal-Fake-News-Detection
    (JointTextImageModel / JointTextImageDialogueModel).
    Strictly reserved for standalone Fakeddit misinformation benchmarks — NOT pooled
    with NewsCLIPpings pair-consistency labels (Report Table 4.1).
    """

    def __init__(
        self,
        text_dim: int = 768,
        image_dim: int = 512,
        dialogue_dim: int = 0,
        proj_dim: int = 300,
        fusion_output_size: int = 512,
        hidden_size: int = 256,
        num_classes: int = 2,
        dropout_p: float = 0.1,
    ):
        super().__init__()
        self.has_dialogue = dialogue_dim > 0
        self.text_module = nn.Linear(text_dim, proj_dim)
        self.image_module = nn.Linear(image_dim, proj_dim)
        total_proj = proj_dim * 2
        if self.has_dialogue:
            self.dialogue_module = nn.Linear(dialogue_dim, proj_dim)
            total_proj += proj_dim

        self.fusion = nn.Linear(total_proj, fusion_output_size)
        self.dropout = nn.Dropout(dropout_p)
        self.fc1 = nn.Linear(fusion_output_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(
        self,
        text_features: torch.Tensor,
        image_features: torch.Tensor,
        dialogue_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        t = F.relu(self.text_module(text_features))
        v = F.relu(self.image_module(image_features))
        parts = [t, v]
        if self.has_dialogue:
            if dialogue_features is None:
                dialogue_features = torch.zeros_like(text_features)
            parts.append(F.relu(self.dialogue_module(dialogue_features)))
        combined = torch.cat(parts, dim=-1)
        fused = self.dropout(F.relu(self.fusion(combined)))
        hidden = F.relu(self.fc1(fused))
        return self.fc2(hidden)
