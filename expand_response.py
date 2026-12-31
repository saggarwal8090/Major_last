"""Include additional disaster/news response scenes excluded from all previous pairs."""
import re
import pandas as pd
from PIL import Image
import torch
from expand_news import read, out, base, clean_caption, compute_text_hash, compute_image_dhash_and_md5, CLIPEncoderService
import json
from pathlib import Path

pattern = re.compile(r"\b(earthquakes?|quakes?|aftershocks?|tremors?|rescue workers|rescuers?|emergency workers|first responders?|rubble|wreckage|debris|collapsed|landslides?|disasters?|tsunamis?|firefighters?|floods?|flooding|hurricane|typhoon|tornado|cyclone|wildfires?|devastation|damaged buildings?)\b", re.I)
def extend():
    prev = pd.read_csv(out/"items.csv",dtype=str)
    seen = {k:set(base[k])|set(prev[k]) for k in ("caption_id","image_id","caption_hash","image_md5","image_dhash")}
    for p in Path("data/images").glob("*.jpg"):
        _,md,dh,*_ = compute_image_dhash_and_md5(p)
        seen["image_md5"].add(md)
        seen["image_dhash"].add(dh)
    relations = read("qrels").data
    ids = dict(zip(relations["query-id"].to_pylist(),relations["corpus-id"].to_pylist()))
    wanted=set(ids.values())
    corpus=read("corpus").data
    caps={k:v for k,v in zip(corpus["corpus-id"].to_pylist(),corpus["txt"].to_pylist()) if k in wanted}
    queries=read("queries")
    records=[]
    for i,q in enumerate(queries.data["query-id"].to_pylist()):
        cid=ids.get(q)
        text=clean_caption(caps.get(cid,""))
        if not pattern.search(text) or len(text.split())<5 or len(text)>400:
            continue
        rec=dict(caption_id=f"cap_{cid}",image_id=f"img_{q}",caption_hash=compute_text_hash(text))
        if any(v in seen[k] for k,v in rec.items()):
            continue
        im=queries[i]["query_img"]
        if im is None or min(im.size)<64:
            continue
        path=out/f"response_{i}.jpg"
        im.convert("RGB").save(path,quality=92)
        valid,md,dh,*_=compute_image_dhash_and_md5(path)
        if not valid or md in seen["image_md5"] or dh in seen["image_dhash"]:
            continue
        rec.update(image_md5=md,image_dhash=dh)
        for k,v in rec.items():
            seen[k].add(v)
        records.append(dict(**rec,caption=text,image_path=str(path)))
    frame=pd.DataFrame(records[:len(records)//2*2])
    print("Additional response scenes",len(frame))
    manifest=json.loads(Path("saved_models/production_bundle/bundle_manifest.json").read_text())
    clip=CLIPEncoderService(revision=manifest["clip_revision"])
    texts,images=[],[]
    for i in range(0,len(frame),48):
        batch=frame.iloc[i:i+48]
        texts.append(clip.encode_text(batch.caption.tolist()).cpu())
        images.append(clip.encode_images([Image.open(p).convert("RGB") for p in batch.image_path]).cpu())
    frame.to_csv(out/"response.csv",index=False)
    torch.save((torch.cat(texts),torch.cat(images)),out/"response.pt")

if __name__=="__main__":
    extend()
