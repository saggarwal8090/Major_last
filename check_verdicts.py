"""Measure displayed verdicts separately from forced binary classification."""
import json
from pathlib import Path
import torch
import pandas as pd
from src.models import CLIPFusionMLP

data = pd.read_csv("data/processed/pair_manifest.csv")
cache = torch.load("data/cache/embeddings_48e93947b353152a.pt",weights_only=True)
assert cache["pair_ids"]==data.pair_id.tolist()
mask = (data.protocol_b_split=="test").values.copy()
y = data.label.values[mask]
counts = {}
for tag,root in [("original","saved_models/experiments/original_v3"),("expanded","saved_models/production_bundle")]:
    root = Path(root)
    meta = json.loads((root/"bundle_manifest.json").read_text())["models"]["clip_fusion_mlp"]
    model = CLIPFusionMLP()
    model.load_state_dict(torch.load(root/"clip_fusion_mlp.pt",map_location="cpu",weights_only=True)["model_state_dict"])
    model.eval()
    with torch.no_grad():
        logits=model(cache["clip_text_features"][mask],cache["clip_image_features"][mask])["logits"]
        p=torch.sigmoid(logits.flatten()/meta["temperature"]).numpy()
    counts[tag]={}
    for label in (0,1):
        scores=p[y==label]
        green=int((scores<meta["uncertain_low"]).sum())
        red=int((scores>meta["uncertain_high"]).sum())
        counts[tag][("matched","mismatched")[label]]=dict(green=green,red=red,uncertain=len(scores)-green-red)
print(counts)
Path("results/display_comparison.json").write_text(json.dumps(counts,indent=2))
