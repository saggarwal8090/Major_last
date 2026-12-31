"""Expand training only, using VisualNews records outside the original benchmark."""
from pathlib import Path
import json
import pandas as pd
import torch
from src.models import CLIPEncoderService, clean_caption
from src.data_audit import compute_image_dhash_and_md5, compute_text_hash
from datasets import Dataset

out = Path("data/cache/extra")
out.mkdir(parents=True, exist_ok=True)
base = pd.read_csv("data/processed/pair_manifest.csv", dtype=str)
source = Path.home()/".cache/huggingface/datasets/MrZilinXiao___mbeir_test_visualnews_task3"


def read(name):
    return Dataset.from_file(str(next((source/name).rglob("*-test.arrow"))))


def prepare(count=4000):
    ids = dict(zip(read("qrels")["query-id"], read("qrels")["corpus-id"]))
    wanted = set(ids.values())
    corpus = read("corpus")
    captions = {k:v for k,v in zip(corpus["corpus-id"],corpus["txt"]) if k in wanted}
    seen = {k:set(base[k]) for k in ("caption_id","image_id","caption_hash","image_md5","image_dhash")}
    for path in Path("data/images").glob("*.jpg"):
        _, md, dh, *_ = compute_image_dhash_and_md5(path)
        seen["image_md5"].add(md)
        seen["image_dhash"].add(dh)
    extra = []
    for row in read("queries"):
        q = row["query-id"]
        cid = ids.get(q)
        text = clean_caption(captions.get(cid,""))
        rec = dict(caption_id=f"cap_{cid}", image_id=f"img_{q}", caption_hash=compute_text_hash(text))
        if any(v in seen[k] for k,v in rec.items()) or not 5 <= len(text.split()) or len(text)>400:
            continue
        im = row["query_img"]
        if im is None or min(im.size)<64:
            continue
        path = out/f"{len(extra):05d}.jpg"
        im.convert("RGB").save(path, quality=92)
        valid, md, dh, *_ = compute_image_dhash_and_md5(path)
        if not valid or md in seen["image_md5"] or dh in seen["image_dhash"]:
            continue
        rec.update(image_md5=md,image_dhash=dh)
        for k,v in rec.items():
            seen[k].add(v)
        extra.append(dict(**rec,caption=text,image_path=str(path)))
        if len(extra)%500==0:
            print("New unique items:",len(extra))
        if len(extra)==count:
            break
    assert len(extra)==count
    pd.DataFrame(extra).to_csv(out/"items.csv",index=False)


if __name__=="__main__":
    from PIL import Image
    prepare()
    frame=pd.read_csv(out/"items.csv")
    manifest=json.loads(Path("saved_models/production_bundle/bundle_manifest.json").read_text())
    clip=CLIPEncoderService(revision=manifest["clip_revision"])
    texts, images=[], []
    for i in range(0,len(frame),48):
        batch=frame.iloc[i:i+48]
        texts.append(clip.encode_text(batch.caption.tolist()).cpu())
        images.append(clip.encode_images([Image.open(p).convert("RGB") for p in batch.image_path]).cpu())
        if i%480==0:
            print("Encoded",i+len(batch),clip.device)
    torch.save((torch.cat(texts),torch.cat(images)),out/"features.pt")
