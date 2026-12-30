"""
Separate Auxiliary Fakeddit Benchmark Pipeline
(Referenced from https://github.com/faiazrahman/Multimodal-Fake-News-Detection).

Report Safeguard (Section 2.1 & Table 4.1):
  Fakeddit uses distantly supervised fake-news categories (2-way, 3-way, 6-way)
  that are NOT equivalent to NewsCLIPpings text-image pair-consistency labels.
  This module keeps Fakeddit strictly isolated from pair-consistency training
  and evaluation, while supporting faiazrahman-style text+image+dialogue training
  when local Fakeddit TSVs / image directories are supplied.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

from src.models import (
    CLIPEncoderService,
    FakedditJointClassifier,
    SentenceTextEncoder,
    clean_caption,
)

LABEL_COL_MAP = {
    2: "2_way_label",
    3: "3_way_label",
    6: "6_way_label",
}


class FakedditFeatureDataset(Dataset):
    def __init__(
        self,
        text_feats: torch.Tensor,
        img_feats: torch.Tensor,
        labels: torch.Tensor,
        dialogue_feats: Optional[torch.Tensor] = None,
    ):
        self.text_feats = text_feats
        self.img_feats = img_feats
        self.labels = labels
        self.dialogue_feats = dialogue_feats

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {
            "text": self.text_feats[idx],
            "image": self.img_feats[idx],
            "label": self.labels[idx],
        }
        if self.dialogue_feats is not None:
            item["dialogue"] = self.dialogue_feats[idx]
        return item


def prepare_fakeddit_dataframe(
    tsv_path: Path,
    images_dir: Path,
    num_classes: int = 2,
    comments_tsv_path: Optional[Path] = None,
    max_samples: Optional[int] = 2000,
) -> pd.DataFrame:
    """
    Parses a Fakeddit TSV (mirrors faiazrahman/dataloader.py _preprocess_df),
    validates existing local images, and optionally attaches top-upvoted comment text.
    """
    if num_classes not in LABEL_COL_MAP:
        raise ValueError("num_classes must be 2, 3, or 6")
    label_col = LABEL_COL_MAP[num_classes]

    df = pd.read_csv(tsv_path, sep="\t")
    if max_samples is not None and len(df) > max_samples:
        df = df.head(max_samples).copy()

    valid_rows = []
    for _, row in df.iterrows():
        post_id = str(row.get("id", "")).strip()
        title = clean_caption(str(row.get("clean_title", "")))
        if not post_id or not title or pd.isna(row.get(label_col)):
            continue
        img_path = None
        for ext in (".jpg", ".jpeg", ".png"):
            cand = images_dir / f"{post_id}{ext}"
            if cand.exists():
                img_path = cand
                break
        if img_path is None:
            continue
        try:
            with Image.open(img_path) as im:
                im.verify()
        except Exception:
            continue

        valid_rows.append({
            "id": post_id,
            "clean_title": title,
            "image_path": str(img_path),
            "label": int(row[label_col]),
        })

    out_df = pd.DataFrame(valid_rows)
    if comments_tsv_path is not None and comments_tsv_path.exists() and len(out_df) > 0:
        cdf = pd.read_csv(comments_tsv_path, sep="\t")
        valid_ids = set(out_df["id"])
        cdf = cdf[cdf["submission_id"].astype(str).isin(valid_ids)]
        cdf = cdf[cdf["body"].astype(str) != "[deleted]"]
        if "ups" in cdf.columns:
            cdf = cdf.sort_values(by=["ups"], ascending=False)
        grouped = cdf.groupby("submission_id")["body"].apply(
            lambda s: " ".join(str(x) for x in s.head(5))
        ).to_dict()
        out_df["dialogue_text"] = out_df["id"].map(lambda i: clean_caption(grouped.get(i, "")))
    else:
        out_df["dialogue_text"] = ""

    return out_df


def train_fakeddit_auxiliary(
    train_tsv: Path,
    test_tsv: Path,
    images_dir: Path,
    num_classes: int = 2,
    use_dialogue: bool = False,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-4,
    output_dir: Path = Path("results/fakeddit_auxiliary"),
) -> Dict[str, Any]:
    """
    Trains the standalone Fakeddit auxiliary classifier completely separate from
    pair-consistency benchmarks.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = prepare_fakeddit_dataframe(train_tsv, images_dir, num_classes=num_classes)
    test_df = prepare_fakeddit_dataframe(test_tsv, images_dir, num_classes=num_classes)
    if len(train_df) == 0 or len(test_df) == 0:
        raise RuntimeError("No valid Fakeddit samples with downloaded local images found.")

    text_encoder = SentenceTextEncoder("sentence-transformers/all-mpnet-base-v2", device=device)
    clip_encoder = CLIPEncoderService("openai/clip-vit-base-patch32", device=device)

    def _encode_split(df: pd.DataFrame):
        t_emb = text_encoder.encode_text(df["clean_title"].tolist())
        imgs = [Image.open(p).convert("RGB") for p in df["image_path"]]
        v_chunks = []
        for i in range(0, len(imgs), 32):
            v_chunks.append(clip_encoder.encode_images(imgs[i : i + 32]).cpu())
        v_emb = torch.cat(v_chunks, dim=0)
        d_emb = text_encoder.encode_text(df["dialogue_text"].tolist()) if use_dialogue else None
        lbl = torch.tensor(df["label"].tolist(), dtype=torch.long)
        return FakedditFeatureDataset(t_emb, v_emb, lbl, d_emb)

    tr_ds = _encode_split(train_df)
    te_ds = _encode_split(test_df)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False)

    model = FakedditJointClassifier(
        text_dim=text_encoder.embed_dim,
        image_dim=clip_encoder.embed_dim,
        dialogue_dim=text_encoder.embed_dim if use_dialogue else 0,
        num_classes=num_classes,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()

    for _ in range(epochs):
        model.train()
        for batch in tr_loader:
            opt.zero_grad()
            logits = model(
                batch["text"].to(device),
                batch["image"].to(device),
                batch["dialogue"].to(device) if use_dialogue else None,
            )
            loss = crit(logits, batch["label"].to(device))
            loss.backward()
            opt.step()

    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch in te_loader:
            logits = model(
                batch["text"].to(device),
                batch["image"].to(device),
                batch["dialogue"].to(device) if use_dialogue else None,
            )
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(batch["label"].tolist())

    summary = {
        "task": "fakeddit_auxiliary_misinformation",
        "pooled_with_pair_consistency": False,
        "num_classes": num_classes,
        "use_dialogue": use_dialogue,
        "train_samples": len(tr_ds),
        "test_samples": len(te_ds),
        "test_accuracy": round(float(accuracy_score(targets, preds)), 4),
        "test_macro_f1": round(float(f1_score(targets, preds, average="macro", zero_division=0)), 4),
    }
    (output_dir / "fakeddit_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
