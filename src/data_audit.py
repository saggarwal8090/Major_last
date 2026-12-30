"""
Auditable Dataset Validation, Deduplication, Leakage Audit, and Split Protocols.

Implements Report Sections 4.2, 4.3, 4.9, 5.2, and 6.1:
  - Validates image existence, RGB decodability, minimum resolution, and non-empty captions.
  - Detects duplicate pair IDs, conflicting labels, repeated caption_id / image_id,
    and near-duplicate content via normalized caption hashes and image pixel/file hashes.
  - Audits and enforces exclusion of benchmark-construction metadata (source_dataset,
    similarity_score) from model features.
  - Produces both Protocol A (standard / official split + overlap audit) and
    Protocol B (connected-component group-disjoint split with 0 cross-split leakage).
  - Never labels heuristic grouping as 'event-disjoint' without verified event IDs.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from src.models import clean_caption

# Fields describing benchmark construction or targets that must NEVER enter predictive features
FORBIDDEN_PREDICTIVE_FIELDS = {
    "label",
    "falsified",
    "source_dataset",
    "similarity_score",
    "split",
    "protocol_a_split",
    "protocol_b_split",
    "retrieval_strategy",
    "source_split",
}


def normalize_for_hash(text: str) -> str:
    """Normalises cleaned caption for exact/near-duplicate detection."""
    s = clean_caption(text).lower()
    s = re.sub(r"[^a-z0-9\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def compute_text_hash(text: str) -> str:
    norm = normalize_for_hash(text)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def compute_image_dhash_and_md5(image_path: Path, min_size: int = 32) -> Tuple[bool, Optional[str], Optional[str], int, int, Optional[str]]:
    """
    Validates image decodability, extracts dimensions, MD5 of file bytes,
    and 64-bit difference hash (dHash) for near-duplicate visual content detection.
    """
    if not image_path.exists() or not image_path.is_file():
        return False, None, None, 0, 0, "missing_file"

    try:
        raw_bytes = image_path.read_bytes()
        if len(raw_bytes) < 64:
            return False, None, None, 0, 0, "file_too_small"
        md5_hex = hashlib.md5(raw_bytes).hexdigest()[:16]

        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if w < min_size or h < min_size:
                return False, md5_hex, None, w, h, "below_min_resolution"

            # Compute 9x8 grayscale dHash (64-bit perceptual hash)
            small = rgb.resize((9, 8), Image.Resampling.BILINEAR).convert("L")
            arr = np.asarray(small, dtype=np.int16)
            diff = arr[:, 1:] > arr[:, :-1]
            bits = "".join("1" if b else "0" for b in diff.flatten())
            dhash_hex = f"{int(bits, 2):016x}"
        return True, md5_hex, dhash_hex, w, h, None
    except Exception as exc:
        return False, None, None, 0, 0, f"corrupt_image:{type(exc).__name__}"


def audit_and_clean_manifest(
    df: pd.DataFrame,
    base_dir: Path = Path("."),
    min_image_size: int = 32,
    drop_duplicates: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Audits raw pair records step-by-step and records counts after every exclusion.
    Required input columns:
      caption, image_path, label (0=matched, 1=mismatched)
    Optional columns:
      pair_id, caption_id, image_id, article_id, topic, source_dataset, similarity_score, source_split, verified_event_id
    """
    audit_steps: List[Dict[str, Any]] = []
    initial_count = int(len(df))
    audit_steps.append({"stage": "raw_input", "remaining": initial_count, "excluded": 0})

    work = df.copy().reset_index(drop=True)
    if "pair_id" not in work.columns:
        work["pair_id"] = [f"pair_{i:06d}" for i in range(len(work))]
    if "caption_id" not in work.columns:
        work["caption_id"] = [f"cap_{i:06d}" for i in range(len(work))]
    if "image_id" not in work.columns:
        work["image_id"] = [f"img_{i:06d}" for i in range(len(work))]

    # Step 1: Validate label domain {0, 1}
    valid_label_mask = work["label"].isin([0, 1])
    excluded_labels = int((~valid_label_mask).sum())
    work = work[valid_label_mask].copy().reset_index(drop=True)
    work["label"] = work["label"].astype(int)
    audit_steps.append({
        "stage": "valid_binary_labels",
        "remaining": int(len(work)),
        "excluded": excluded_labels,
    })

    # Step 2: Clean captions & filter empty captions
    work["caption"] = work["caption"].astype(str).map(clean_caption)
    non_empty_mask = work["caption"].str.len() >= 5
    excluded_empty = int((~non_empty_mask).sum())
    work = work[non_empty_mask].copy().reset_index(drop=True)
    work["caption_hash"] = work["caption"].map(compute_text_hash)
    audit_steps.append({
        "stage": "non_empty_captions",
        "remaining": int(len(work)),
        "excluded": excluded_empty,
    })

    # Step 3: Image readability, resolution & hash verification
    img_valid_flags = []
    md5_list = []
    dhash_list = []
    width_list = []
    height_list = []
    failure_reasons: Dict[str, int] = defaultdict(int)

    for raw_p in work["image_path"]:
        p = Path(str(raw_p))
        if not p.is_absolute():
            p = base_dir / p
        ok, md5_h, d_h, w, h, reason = compute_image_dhash_and_md5(p, min_size=min_image_size)
        img_valid_flags.append(ok)
        md5_list.append(md5_h or "")
        dhash_list.append(d_h or "")
        width_list.append(w)
        height_list.append(h)
        if not ok and reason:
            failure_reasons[reason] += 1

    work["image_md5"] = md5_list
    work["image_dhash"] = dhash_list
    work["image_width"] = width_list
    work["image_height"] = height_list

    valid_img_mask = pd.Series(img_valid_flags, index=work.index)
    excluded_images = int((~valid_img_mask).sum())
    work = work[valid_img_mask].copy().reset_index(drop=True)
    audit_steps.append({
        "stage": "valid_decodable_images",
        "remaining": int(len(work)),
        "excluded": excluded_images,
        "failure_reasons": dict(failure_reasons),
    })

    # Step 4: Conflicting labels on identical (caption_hash, image_md5) pairs
    pair_key = work["caption_hash"] + "::" + work["image_md5"]
    work["_pair_content_key"] = pair_key
    label_nunique = work.groupby("_pair_content_key")["label"].transform("nunique")
    conflict_mask = label_nunique > 1
    excluded_conflicts = int(conflict_mask.sum())
    work = work[~conflict_mask].copy().reset_index(drop=True)
    audit_steps.append({
        "stage": "no_conflicting_labels",
        "remaining": int(len(work)),
        "excluded": excluded_conflicts,
    })

    # Step 5: Exact/near-duplicate pair deduplication
    excluded_dups = 0
    if drop_duplicates and len(work) > 0:
        before_dup = len(work)
        work = work.drop_duplicates(subset=["_pair_content_key"], keep="first").reset_index(drop=True)
        excluded_dups = before_dup - len(work)
    work = work.drop(columns=["_pair_content_key"])
    audit_steps.append({
        "stage": "deduplicated_pairs",
        "remaining": int(len(work)),
        "excluded": int(excluded_dups),
    })

    # Summary statistics of retained dataset
    has_verified_event = (
        "verified_event_id" in work.columns
        and work["verified_event_id"].notna().all()
        and (work["verified_event_id"].astype(str).str.strip() != "").all()
    )
    label_counts = {str(k): int(v) for k, v in work["label"].value_counts().to_dict().items()}
    unique_caption_ids = int(work["caption_id"].nunique())
    unique_image_ids = int(work["image_id"].nunique())
    unique_caption_hashes = int(work["caption_hash"].nunique())
    unique_image_md5 = int(work["image_md5"].nunique())
    unique_image_dhash = int(work["image_dhash"].nunique())

    audit_report = {
        "initial_rows": initial_count,
        "retained_rows": int(len(work)),
        "exclusion_funnel": audit_steps,
        "label_distribution": {
            "matched_0": label_counts.get("0", 0),
            "mismatched_1": label_counts.get("1", 0),
        },
        "uniqueness": {
            "unique_caption_ids": unique_caption_ids,
            "unique_image_ids": unique_image_ids,
            "unique_caption_hashes": unique_caption_hashes,
            "unique_image_md5": unique_image_md5,
            "unique_image_dhash": unique_image_dhash,
            "reused_captions": int(len(work) - unique_caption_hashes),
            "reused_images": int(len(work) - unique_image_md5),
        },
        "has_verified_event_ids": bool(has_verified_event),
        "forbidden_predictive_columns_present": sorted(
            [c for c in work.columns if c in FORBIDDEN_PREDICTIVE_FIELDS]
        ),
    }
    return work, audit_report


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def assign_group_ids(df: pd.DataFrame) -> pd.Series:
    """
    Assigns connected-component group IDs so that any samples sharing:
      - caption_id
      - image_id
      - caption_hash
      - image_md5
      - image_dhash
      - article_id (if present and non-empty)
    are placed into the same atomic group before splitting (Protocol B).
    """
    n = len(df)
    uf = _UnionFind(n)

    key_cols = ["caption_id", "image_id", "caption_hash", "image_md5", "image_dhash"]
    if "article_id" in df.columns:
        key_cols.append("article_id")

    for col in key_cols:
        seen: Dict[str, int] = {}
        for idx, val in enumerate(df[col].astype(str)):
            val = val.strip()
            if not val or val.lower() == "nan":
                continue
            if val in seen:
                uf.union(idx, seen[val])
            else:
                seen[val] = idx

    roots = [uf.find(i) for i in range(n)]
    unique_roots = {r: f"grp_{k:05d}" for k, r in enumerate(sorted(set(roots)))}
    return pd.Series([unique_roots[r] for r in roots], index=df.index)


def create_protocol_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generates both Protocol A and Protocol B splits on the audited dataframe:
      - protocol_a_split: uses source_split if valid (train/val/test all present),
        otherwise stratified random pair split (exposes any entity/caption reuse across splits).
      - protocol_b_split: splits connected-component groups (assigned by assign_group_ids)
        so zero captions, images, or pair variants cross splits.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6
    out = df.copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)

    # --- Protocol A: Standard / Official Pair Split ---
    use_source_split = (
        "source_split" in out.columns
        and set(out["source_split"].dropna().unique()).issuperset({"train", "val", "test"})
    )
    if use_source_split:
        out["protocol_a_split"] = out["source_split"].astype(str)
    else:
        out["protocol_a_split"] = ""
        for lbl, grp in out.groupby("label"):
            idxs = grp.index.to_numpy().copy()
            rng.shuffle(idxs)
            n = len(idxs)
            n_tr = int(round(n * train_ratio))
            n_va = int(round(n * val_ratio))
            out.loc[idxs[:n_tr], "protocol_a_split"] = "train"
            out.loc[idxs[n_tr : n_tr + n_va], "protocol_a_split"] = "val"
            out.loc[idxs[n_tr + n_va :], "protocol_a_split"] = "test"

    # --- Protocol B: Leakage-Safe Group-Disjoint Split ---
    out["group_id"] = assign_group_ids(out)
    group_stats = []
    for gid, grp in out.groupby("group_id"):
        n_total = len(grp)
        n_pos = int((grp["label"] == 1).sum())
        n_neg = int((grp["label"] == 0).sum())
        group_stats.append((gid, n_total, n_pos, n_neg))

    # Deterministic shuffle then greedy bin-packing to hit target sizes & class balance
    rng.shuffle(group_stats)
    # Sort larger components first for better balance
    group_stats.sort(key=lambda x: x[1], reverse=True)

    total_n = len(out)
    targets = {
        "train": total_n * train_ratio,
        "val": total_n * val_ratio,
        "test": total_n * test_ratio,
    }
    counts = {"train": 0, "val": 0, "test": 0}
    pos_counts = {"train": 0, "val": 0, "test": 0}
    neg_counts = {"train": 0, "val": 0, "test": 0}
    gid_to_split: Dict[str, str] = {}

    for gid, n_tot, n_pos, n_neg in group_stats:
        best_split = None
        best_cost = float("inf")
        for s in ("train", "val", "test"):
            # Relative capacity fill + class-ratio preservation penalty
            fill_ratio = (counts[s] + n_tot) / max(targets[s], 1.0)
            new_pos = pos_counts[s] + n_pos
            new_neg = neg_counts[s] + n_neg
            imbalance = abs(new_pos - new_neg) / max(new_pos + new_neg, 1)
            cost = fill_ratio + 0.15 * imbalance
            if cost < best_cost:
                best_cost = cost
                best_split = s
        gid_to_split[gid] = best_split  # type: ignore[index]
        counts[best_split] += n_tot  # type: ignore[index]
        pos_counts[best_split] += n_pos  # type: ignore[index]
        neg_counts[best_split] += n_neg  # type: ignore[index]

    out["protocol_b_split"] = out["group_id"].map(gid_to_split)
    return out


def audit_cross_split_leakage(df: pd.DataFrame, split_col: str) -> Dict[str, Any]:
    """
    Audits cross-split overlap across train, val, and test partitions for:
      - caption_id
      - image_id
      - caption_hash (normalized caption text)
      - image_md5 (identical image bytes)
      - image_dhash (near-duplicate image content)
      - group_id (connected component integrity)
    Implements TC-05 verification check from Report Table 5.2.
    """
    splits = ["train", "val", "test"]
    split_dfs = {s: df[df[split_col] == s] for s in splits}

    identity_cols = ["caption_id", "image_id", "caption_hash", "image_md5", "image_dhash"]
    if "group_id" in df.columns:
        identity_cols.append("group_id")

    overlap_report: Dict[str, Any] = {}
    any_leakage = False

    for col in identity_cols:
        sets = {s: set(split_dfs[s][col].astype(str)) - {"", "nan"} for s in splits}
        tr_va = len(sets["train"] & sets["val"])
        tr_te = len(sets["train"] & sets["test"])
        va_te = len(sets["val"] & sets["test"])
        total_unique = len(sets["train"] | sets["val"] | sets["test"])
        total_cross = len((sets["train"] & sets["val"]) | (sets["train"] & sets["test"]) | (sets["val"] & sets["test"]))
        if total_cross > 0:
            any_leakage = True
        overlap_report[col] = {
            "train_val_overlap": int(tr_va),
            "train_test_overlap": int(tr_te),
            "val_test_overlap": int(va_te),
            "unique_leaked_identities": int(total_cross),
            "total_unique_identities": int(total_unique),
        }

    split_summary = {}
    for s in splits:
        sdf = split_dfs[s]
        split_summary[s] = {
            "count": int(len(sdf)),
            "matched_0": int((sdf["label"] == 0).sum()),
            "mismatched_1": int((sdf["label"] == 1).sum()),
            "mismatch_rate": round(float((sdf["label"] == 1).mean()), 4) if len(sdf) else 0.0,
        }

    return {
        "split_column": split_col,
        "leakage_detected": any_leakage,
        "overlap_by_identity": overlap_report,
        "split_class_balance": split_summary,
    }


def save_audit_artifacts(
    df: pd.DataFrame,
    audit_report: Dict[str, Any],
    out_manifest_path: Path,
    out_audit_json_path: Path,
) -> Dict[str, Any]:
    out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    out_audit_json_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(out_manifest_path, index=False)

    protocol_a_audit = audit_cross_split_leakage(df, "protocol_a_split")
    protocol_b_audit = audit_cross_split_leakage(df, "protocol_b_split")

    full_audit = {
        "manifest_path": str(out_manifest_path),
        "dataset_audit": audit_report,
        "protocol_a_leakage_audit": protocol_a_audit,
        "protocol_b_leakage_audit": protocol_b_audit,
        "split_terminology_note": (
            "event-disjoint (verified event IDs present)"
            if audit_report.get("has_verified_event_ids")
            else "group-disjoint (connected-component caption/image/article grouping; no verified external event IDs claimed)"
        ),
    }
    out_audit_json_path.write_text(json.dumps(full_audit, indent=2), encoding="utf-8")
    return full_audit
