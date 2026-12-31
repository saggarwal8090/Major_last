"""Fit an expanded fusion head without changing the original validation/test split."""
from pathlib import Path
import copy
import hashlib
import json
import pandas as pd
import torch
from torch.nn import functional as F
from src.models import CLIPFusionMLP
from src.calibration import TemperatureScaler, select_validation_threshold, compute_classification_metrics

torch.set_num_threads(3)
torch.manual_seed(42)
cache = Path("data/cache")
extra = cache/"extra"
bundle = Path("saved_models/production_bundle")
destination = Path("saved_models/experiments/expanded")
destination.mkdir(exist_ok=True, parents=True)
meta = json.loads((bundle/"bundle_manifest.json").read_text())
base = pd.read_csv("data/processed/pair_manifest.csv", dtype=str)
features = torch.load(cache/"embeddings_48e93947b353152a.pt", map_location="cpu", weights_only=True)
assert features["pair_ids"] == base.pair_id.tolist()
assert features["clip_revision"] == meta["clip_revision"]
text, image = features["clip_text_features"], features["clip_image_features"]
labels = torch.tensor(base.label.astype(int).values, dtype=torch.float32)
train, val, test = [torch.tensor((base.protocol_b_split==s).values) for s in ("train","val","test")]
assert [int(x.sum()) for x in (train,val,test)] == [2802,600,598]
new = pd.concat([pd.read_csv(extra/name,dtype=str) for name in ("items.csv","response.csv")], ignore_index=True)
for key in ("caption_id","image_id","caption_hash","image_md5","image_dhash"):
    assert new[key].is_unique and not set(new[key]).intersection(base[key])
t, v = torch.load(extra/"features.pt", weights_only=True)
t2,v2 = torch.load(extra/"response.pt", weights_only=True)
t,v = torch.cat([t,t2]), torch.cat([v,v2])
n = len(new)
assert len(t)==len(v)==n and n % 2 == 0
# Sample distinct decoys. Half use the strongest of 32 random alternatives.
idx = torch.arange(n)
choices = (idx[:,None] + torch.randint(1,n,(n,32))) % n
similarity = t @ v.T
best = similarity[idx[:,None],choices].argmax(1)
best[1::2] = 0
wrong = choices[idx,best]
assert not (idx==wrong).any()
new["decoy_image_id"] = new.image_id.iloc[wrong.numpy()].values
new.to_csv(extra/"training_pairs.csv",index=False)
x = torch.cat([text[train],t,t])
z = torch.cat([image[train],v,v[wrong]])
y = torch.cat([labels[train],torch.zeros(n),torch.ones(n)])
print("Training pairs",len(y))
model = CLIPFusionMLP()
# Initialize the similarity branch from training data, then fit the residual and skip jointly.
from sklearn.linear_model import LogisticRegression
fit = LogisticRegression(C=100).fit((x*z).sum(1,keepdim=True).numpy(),y.numpy())
with torch.no_grad():
    model.cos_skip.weight.fill_(float(fit.coef_[0,0]))
    model.cos_skip.bias.fill_(float(fit.intercept_[0]))
opt = torch.optim.AdamW(model.parameters(),lr=0.0004,weight_decay=0.05)
best_loss = float("inf")
for epoch in range(1,31):
    model.train()
    for b in torch.randperm(len(y)).split(128):
        loss = F.binary_cross_entropy_with_logits(model(x[b],z[b])["logits"].flatten(),y[b])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    model.eval()
    with torch.no_grad():
        logits = model(text[val],image[val])["logits"].flatten()
        vl = F.binary_cross_entropy_with_logits(logits,labels[val]).item()
    if vl < best_loss:
        best_loss, best_epoch = vl, epoch
        state = copy.deepcopy(model.state_dict())
        validation = logits.numpy()
    if epoch-best_epoch >= 5:
        break
model.load_state_dict(state)
scaler = TemperatureScaler()
cal = scaler.fit(validation,labels[val].numpy())
cut = select_validation_threshold(scaler.transform_probs(validation),labels[val].numpy(),min_margin=.10)
print("Validation",best_epoch,cal,cut)
primary = meta["models"]["clip_fusion_mlp"]
old = CLIPFusionMLP()
old.load_state_dict(torch.load(bundle/"clip_fusion_mlp.pt",map_location="cpu",weights_only=True)["model_state_dict"])
old.eval()


@torch.no_grad()
def metrics(head, temp, threshold):
    score = torch.sigmoid(head(text[test],image[test])["logits"].flatten()/temp)
    result = compute_classification_metrics(labels[test].numpy(),score.numpy(),threshold)
    result.pop("reliability")
    return result


before = metrics(old,primary["temperature"],primary["optimal_threshold"])
after = metrics(model,cal["temperature"],cut["optimal_threshold"])
report = dict(original_train=int(train.sum()),extra_matched=n,extra_decoys=n,
              total_train=len(y),validation=int(val.sum()),epoch=best_epoch,
              calibration=cal,threshold=cut,baseline=before,expanded=after)
for r in [before,after]:
    print(r["accuracy"],r["macro_f1"],r["brier_score"],r["confusion_matrix"]["matrix"])
(destination/"comparison.json").write_text(json.dumps(report,indent=2))
path = destination/"clip_fusion_mlp.pt"
torch.save(dict(model_state_dict=state,model_id="clip_fusion_mlp",epoch=best_epoch,seed=42,
                temperature=cal["temperature"],optimal_threshold=cut["optimal_threshold"]),path)
primary.update(checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               temperature=cal["temperature"],test_metrics=after,training_pairs=len(y),
               trained_protocol="Protocol B + VisualNews training extension",**cut)
meta["bundle_version"]="3.1.0"
(destination/"bundle_manifest.json").write_text(json.dumps(meta,indent=2))
