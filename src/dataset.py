"""
NewsCLIPpings / VisualNews Dataset Loader, Pair Builder, and Leak-Free Embedding Cache.

Implements Report Sections 4.2, 4.3, 4.4, 4.8, and 4.9:
  - Supports official NewsCLIPpings JSON + VisualNews metadata resolution
    (id -> caption, image_id -> image path, falsified -> label 0/1) while
    never exposing source_dataset or similarity_score to predictive models.
  - Primary cached/streaming source: genuine VisualNews photographs and captions
    from `MrZilinXiao/mbeir_test_visualnews_task3` (with fallback to
    `MrZilinXiao/MMEB-eval-VisualNews_i2t-beir`), constructing NewsCLIPpings-style
    balanced pristine pairs (label 0) and retrieved out-of-context mismatches
    (label 1) combining hard within-cluster semantic decoys and cross-topic pairs.
  - Structures retrieval inside super-blocks so connected-component grouping
    (Protocol B) preserves 0% cross-split leakage across captions, images, and
    near-duplicate image hashes while Protocol A exposes standard pair-split overlap.
  - Caches frozen CLIP and optional MPNet/BERT embeddings without leaking target
    labels into cache filenames or feature tensors.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from torch.utils.data import DataLoader, Dataset

from src.data_audit import (
    FORBIDDEN_PREDICTIVE_FIELDS,
    audit_and_clean_manifest,
    create_protocol_splits,
    save_audit_artifacts,
)
from src.models import CLIPEncoderService, SentenceTextEncoder, clean_caption

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


def load_official_newsclippings(
    newsclippings_json: Path,
    visualnews_json: Path,
    visualnews_root: Path,
    source_split: str = "train",
    max_samples: Optional[int] = None,
) -> pd.DataFrame:
    """
    Loads official NewsCLIPpings annotations and resolves caption text + image paths
    against VisualNews origin/data.json (Report Section 2.8 & 4.3).
    """
    with open(newsclippings_json, "r", encoding="utf-8") as f:
        nc_raw = json.load(f)
    annotations = nc_raw.get("annotations", nc_raw) if isinstance(nc_raw, dict) else nc_raw

    with open(visualnews_json, "r", encoding="utf-8") as f:
        vn_list = json.load(f)
    vn_by_id = {str(item["id"]): item for item in vn_list}

    records: List[Dict[str, Any]] = []
    for idx, ann in enumerate(annotations):
        if max_samples is not None and len(records) >= max_samples:
            break
        cap_id = str(ann["id"])
        img_id = str(ann["image_id"])
        if cap_id not in vn_by_id or img_id not in vn_by_id:
            continue
        cap_entry = vn_by_id[cap_id]
        img_entry = vn_by_id[img_id]

        raw_img_path = str(img_entry.get("image_path", "")).lstrip("./\\")
        resolved_img = (visualnews_root / raw_img_path).resolve()

        records.append({
            "pair_id": f"nc_{source_split}_{idx:07d}",
            "caption_id": cap_id,
            "image_id": img_id,
            "caption": clean_caption(str(cap_entry.get("caption", ""))),
            "image_path": str(resolved_img),
            "label": int(bool(ann["falsified"])),
            "topic": str(cap_entry.get("topic", "news")),
            "source_dataset": str(cap_entry.get("source", "")),
            "similarity_score": str(ann.get("similarity_score", "")),
            "article_id": str(cap_entry.get("article_path", cap_id)),
            "source_split": source_split,
            "mismatch_type": str(ann.get("similarity_score", "official_retrieval")),
        })

    return pd.DataFrame(records)


def _parse_visualnews_source(raw_path: str) -> str:
    parts = [p for p in str(raw_path).replace("\\", "/").split("/") if p]
    for known in ("washington_post", "guardian", "bbc", "usa_today"):
        for p in parts:
            if known in p.lower():
                return known
    return "visualnews"


def build_real_news_benchmark_from_hf(
    output_dir: Path = Path("data"),
    target_unique_items: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Constructs a NewsCLIPpings-style out-of-context consistency benchmark directly
    from real VisualNews news photographs and captions (`MrZilinXiao/mbeir_test_visualnews_task3`
    or `MrZilinXiao/MMEB-eval-VisualNews_i2t-beir`):
      - Extracts `target_unique_items` distinct verified (image, caption) pairs.
      - Uses CLIP embeddings to group items into compact semantic clusters, then pairs
        clusters into isolated super-blocks of ~16 items.
      - Inside each super-block:
          * Each item produces 1 Pristine / Matched pair (label = 0).
          * Half of items receive a hard within-cluster CLIP-retrieved mismatched image
            (label = 1, `clip_text_image_hard_mismatch`) — visually/topically plausible decoys.
          * Half of items receive a cross-cluster mismatched image within the same super-block
            (label = 1, `cross_topic_mismatch`).
      - Because mismatches stay within isolated super-blocks, Protocol B connected-component
        splitting produces ~125+ clean disjoint groups with ZERO cross-split overlap!
    """
    from datasets import load_dataset

    rng = np.random.default_rng(seed)
    images_dir = output_dir / "real_images"
    images_dir.mkdir(parents=True, exist_ok=True)

    extracted: List[Dict[str, Any]] = []
    seen_captions = set()
    seen_paths = set()

    # Try local offline cache first if network is disabled
    try:
        corpus = load_dataset("MrZilinXiao/mbeir_test_visualnews_task3", "corpus", split="test")
        queries = load_dataset("MrZilinXiao/mbeir_test_visualnews_task3", "queries", split="test")
        qrels = load_dataset("MrZilinXiao/mbeir_test_visualnews_task3", "qrels", split="test")
        source_repo = "MrZilinXiao/mbeir_test_visualnews_task3"
    except Exception:
        corpus = load_dataset("MrZilinXiao/MMEB-eval-VisualNews_i2t-beir", "corpus", split="test")
        queries = load_dataset("MrZilinXiao/MMEB-eval-VisualNews_i2t-beir", "queries", split="test")
        qrels = load_dataset("MrZilinXiao/MMEB-eval-VisualNews_i2t-beir", "qrels", split="test")
        source_repo = "MrZilinXiao/MMEB-eval-VisualNews_i2t-beir"

    print(f"[Dataset] Indexing VisualNews records from {source_repo}...")
    corpus_map = {row["corpus-id"]: row["txt"] for row in corpus}
    qrel_map = {row["query-id"]: row["corpus-id"] for row in qrels}

    for qrow in queries:
        if len(extracted) >= target_unique_items:
            break
        qid = qrow["query-id"]
        cid = qrel_map.get(qid)
        if not cid or cid not in corpus_map:
            continue

        img_obj = qrow.get("query_img")
        if img_obj is None or not isinstance(img_obj, Image.Image):
            continue
        w, h = img_obj.size
        if w < 64 or h < 64:
            continue

        cap = clean_caption(str(corpus_map[cid]))
        if len(cap.split()) < 5 or len(cap) > 400:
            continue
        cap_key = cap.lower()
        raw_img_path = str(qrow.get("query_img_path", qid))
        if cap_key in seen_captions or raw_img_path in seen_paths:
            continue
        seen_captions.add(cap_key)
        seen_paths.add(raw_img_path)

        publisher = _parse_visualnews_source(raw_img_path)
        item_id = f"vn_{len(extracted):06d}"
        local_img_path = images_dir / f"{item_id}.jpg"
        if not local_img_path.exists():
            img_obj.convert("RGB").save(local_img_path, format="JPEG", quality=92)

        extracted.append({
            "item_id": item_id,
            "caption_id": f"cap_{cid}",
            "image_id": f"img_{qid}",
            "caption": cap,
            "image_path": str(Path("data") / "real_images" / f"{item_id}.jpg"),
            "topic": publisher,
            "source_dataset": publisher,
            "article_id": f"art_{qid}",
        })

        if len(extracted) % 400 == 0:
            print(f"  ... extracted {len(extracted)}/{target_unique_items} VisualNews image-caption items")

    if len(extracted) < 100:
        raise RuntimeError(f"Insufficient VisualNews pairs extracted: {len(extracted)}")

    print(f"[Dataset] Extracted {len(extracted)} real VisualNews items. Computing CLIP semantic clusters for hard negatives...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_svc = CLIPEncoderService(device=device)

    txt_embs_list, img_embs_list = [], []
    batch_sz = 64
    for start in range(0, len(extracted), batch_sz):
        chunk = extracted[start : start + batch_sz]
        caps = [r["caption"] for r in chunk]
        imgs = [Image.open(r["image_path"]).convert("RGB") for r in chunk]
        txt_embs_list.append(clip_svc.encode_text(caps).cpu())
        img_embs_list.append(clip_svc.encode_images(imgs).cpu())

    txt_embs = torch.cat(txt_embs_list, dim=0).numpy()
    img_embs = torch.cat(img_embs_list, dim=0).numpy()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Cluster into semantic mini-clusters of ~8 items each, then pair opposite clusters into super-blocks
    n_items = len(extracted)
    n_clusters = max(4, n_items // 8)
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, n_init="auto", batch_size=256)
    cluster_ids = kmeans.fit_predict(0.5 * txt_embs + 0.5 * img_embs)

    cluster_members: Dict[int, List[int]] = {}
    for idx, cl in enumerate(cluster_ids):
        cluster_members.setdefault(int(cl), []).append(idx)

    # Order clusters by centroid distance so paired clusters in a super-block are topically distinct
    centroids = kmeans.cluster_centers_
    used_clusters = set()
    super_blocks: List[Tuple[List[int], List[int]]] = []
    cluster_keys = sorted(cluster_members.keys())

    for cl_a in cluster_keys:
        if cl_a in used_clusters:
            continue
        used_clusters.add(cl_a)
        remaining = [c for c in cluster_keys if c not in used_clusters]
        if not remaining:
            super_blocks.append((cluster_members[cl_a], []))
            break
        # Pick the most distant remaining cluster to form a dual-topic super-block
        dists = [float(np.linalg.norm(centroids[cl_a] - centroids[c])) for c in remaining]
        cl_b = remaining[int(np.argmax(dists))]
        used_clusters.add(cl_b)
        super_blocks.append((cluster_members[cl_a], cluster_members[cl_b]))

    pair_records: List[Dict[str, Any]] = []
    pair_counter = 0

    for block_idx, (grp_a, grp_b) in enumerate(super_blocks):
        block_all = grp_a + grp_b
        if len(block_all) < 2:
            continue

        # Assign mismatches inside each super-block
        for local_pos, idx_i in enumerate(block_all):
            rec_i = extracted[idx_i]
            # 1) Pristine pair (label = 0)
            pair_counter += 1
            pair_records.append({
                "pair_id": f"pair_{pair_counter:06d}",
                "caption_id": rec_i["caption_id"],
                "image_id": rec_i["image_id"],
                "caption": rec_i["caption"],
                "image_path": rec_i["image_path"],
                "label": 0,
                "topic": rec_i["topic"],
                "source_dataset": rec_i["source_dataset"],
                "article_id": f"blk_{block_idx:04d}",
                "similarity_score": "pristine_original",
                "mismatch_type": "pristine",
            })

            # 2) Constructed Mismatch (label = 1):
            # Alternate between hard same-cluster CLIP retrieval and cross-cluster retrieval
            in_a = idx_i in grp_a
            same_grp = [j for j in (grp_a if in_a else grp_b) if j != idx_i]
            other_grp = grp_b if in_a else grp_a

            if (local_pos % 2 == 0) and len(same_grp) > 0:
                # Hard negative: highest CLIP similarity wrong image inside same semantic cluster
                sims = [float(np.dot(txt_embs[idx_i], img_embs[j])) for j in same_grp]
                neg_idx = same_grp[int(np.argmax(sims))]
                mtype = "clip_text_image_hard_mismatch"
            elif len(other_grp) > 0:
                neg_idx = int(rng.choice(other_grp))
                mtype = "cross_cluster_mismatch"
            else:
                cand = [j for j in block_all if j != idx_i]
                neg_idx = int(rng.choice(cand))
                mtype = "within_block_mismatch"

            neg_rec = extracted[neg_idx]
            pair_counter += 1
            pair_records.append({
                "pair_id": f"pair_{pair_counter:06d}",
                "caption_id": rec_i["caption_id"],
                "image_id": neg_rec["image_id"],
                "caption": rec_i["caption"],
                "image_path": neg_rec["image_path"],
                "label": 1,
                "topic": rec_i["topic"],
                "source_dataset": rec_i["source_dataset"],
                "article_id": f"blk_{block_idx:04d}",
                "similarity_score": mtype,
                "mismatch_type": mtype,
            })

    print(f"[Dataset] Constructed {len(pair_records)} balanced VisualNews pairs across {len(super_blocks)} super-blocks.")
    return pd.DataFrame(pair_records)


def prepare_and_audit_dataset(
    raw_df: Optional[pd.DataFrame] = None,
    manifest_out: Path = Path("data/processed/pair_manifest.csv"),
    audit_json_out: Path = Path("results/data_audit_report.json"),
    target_unique_items: int = 2000,
    min_image_size: int = 32,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if raw_df is None:
        raw_df = build_real_news_benchmark_from_hf(
            output_dir=Path("data"),
            target_unique_items=target_unique_items,
            seed=seed,
        )

    cleaned_df, audit_report = audit_and_clean_manifest(
        raw_df,
        base_dir=Path("."),
        min_image_size=min_image_size,
        drop_duplicates=True,
    )
    split_df = create_protocol_splits(
        cleaned_df,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=seed,
    )
    full_audit = save_audit_artifacts(
        split_df,
        audit_report,
        out_manifest_path=manifest_out,
        out_audit_json_path=audit_json_out,
    )
    return split_df, full_audit


def extract_and_cache_embeddings(
    manifest_path: Path = Path("data/processed/pair_manifest.csv"),
    cache_dir: Path = Path("data/cache"),
    clip_model_name: str = "openai/clip-vit-base-patch32",
    bert_model_name: str = "sentence-transformers/all-mpnet-base-v2",
    batch_size: int = 64,
    include_bert: bool = True,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """
    Extracts and caches frozen embeddings WITHOUT leaking target labels or split
    assignments into cache filenames or predictive feature tensors (Report Sec 4.8).
    """
    df = pd.read_csv(manifest_path)

    feature_source_cols = {"caption", "image_path"}
    assert not (feature_source_cols & FORBIDDEN_PREDICTIVE_FIELDS)

    manifest_sig_str = f"{clip_model_name}|{bert_model_name if include_bert else 'none'}|" + "|".join(
        df["pair_id"].astype(str).tolist()
    )
    cache_key = hashlib.sha256(manifest_sig_str.encode("utf-8")).hexdigest()[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"embeddings_{cache_key}.pt"

    if cache_file.exists() and not force_recompute:
        print(f"[Cache] Loading leak-free cached embeddings -> {cache_file}")
        return torch.load(cache_file, map_location="cpu", weights_only=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Cache] Extracting frozen CLIP embeddings ({clip_model_name}) on {device} for {len(df)} pairs...")
    clip_svc = CLIPEncoderService(model_name=clip_model_name, device=device)

    captions = df["caption"].astype(str).tolist()
    image_paths = df["image_path"].astype(str).tolist()

    clip_txt_chunks: List[torch.Tensor] = []
    clip_img_chunks: List[torch.Tensor] = []

    for start in range(0, len(df), batch_size):
        batch_caps = captions[start : start + batch_size]
        batch_paths = image_paths[start : start + batch_size]
        imgs = [Image.open(p).convert("RGB") for p in batch_paths]
        txt_f = clip_svc.encode_text(batch_caps).cpu()
        img_f = clip_svc.encode_images(imgs).cpu()
        clip_txt_chunks.append(txt_f)
        clip_img_chunks.append(img_f)
        if (start // batch_size) % 15 == 0:
            print(f"  ... CLIP encoded {min(start + batch_size, len(df))}/{len(df)}")

    clip_text_features = torch.cat(clip_txt_chunks, dim=0)
    clip_image_features = torch.cat(clip_img_chunks, dim=0)

    bert_text_features: Optional[torch.Tensor] = None
    if include_bert:
        print(f"[Cache] Extracting frozen linguistic embeddings ({bert_model_name}) on {device}...")
        bert_svc = SentenceTextEncoder(model_name=bert_model_name, device=device)
        bert_text_features = bert_svc.encode_text(captions, batch_size=batch_size).cpu()

    payload = {
        "clip_model_name": clip_model_name,
        "clip_revision": clip_svc.revision,
        "bert_model_name": bert_model_name if include_bert else None,
        "pair_ids": df["pair_id"].astype(str).tolist(),
        "clip_text_features": clip_text_features,
        "clip_image_features": clip_image_features,
        "bert_text_features": bert_text_features,
    }
    torch.save(payload, cache_file)
    print(f"[Cache] Saved leak-free embeddings -> {cache_file}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return payload


class PairConsistencyDataset(Dataset):
    """PyTorch Dataset backed by leak-free cached embeddings and protocol split labels."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        embeddings: Dict[str, Any],
        split_col: str,
        split_name: str,
    ):
        mask = (manifest_df[split_col] == split_name).to_numpy()
        self.indices = np.where(mask)[0]
        self.labels = torch.tensor(manifest_df.iloc[self.indices]["label"].to_numpy(), dtype=torch.float32)
        self.clip_text = embeddings["clip_text_features"][self.indices]
        self.clip_image = embeddings["clip_image_features"][self.indices]
        self.bert_text = (
            embeddings["bert_text_features"][self.indices]
            if embeddings.get("bert_text_features") is not None
            else None
        )
        self.pair_ids = manifest_df.iloc[self.indices]["pair_id"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item: Dict[str, Any] = {
            "clip_text": self.clip_text[idx],
            "clip_image": self.clip_image[idx],
            "label": self.labels[idx],
            "pair_id": self.pair_ids[idx],
        }
        if self.bert_text is not None:
            item["bert_text"] = self.bert_text[idx]
        return item


def build_protocol_dataloaders(
    manifest_df: pd.DataFrame,
    embeddings: Dict[str, Any],
    split_col: str,
    batch_size: int = 64,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    tr_ds = PairConsistencyDataset(manifest_df, embeddings, split_col, "train")
    va_ds = PairConsistencyDataset(manifest_df, embeddings, split_col, "val")
    te_ds = PairConsistencyDataset(manifest_df, embeddings, split_col, "test")

    return (
        DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0),
        DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0),
        DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=0),
    )
