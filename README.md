# Multimodal Fake News Detection Using Text-Image Consistency

A reproducible, leakage-audited multimodal consistency system built according to the project specification (**Multimodal Fake News Detection Using Text-Image Consistency**, Team `MP2026CSE60`) and incorporating modular multimodal modeling and fusion baselines inspired by [`faiazrahman/Multimodal-Fake-News-Detection`](https://github.com/faiazrahman/Multimodal-Fake-News-Detection).

---

## Local model update (3.1.0)

Run Start-Local.cmd to load the new bundle. Restart any existing process to reload its in-memory checkpoint.
The expanded fusion head uses 2,802 original training pairs plus 4,248 additional VisualNews pairs
and 4,248 constructed mismatches. The final 248 images were selected using emergency and disaster keywords.
The two auxiliary controls remain unchanged. The upstream retrieval test corpus was repurposed for this local
experiment. Scores are specific to our split and do not represent official VisualNews benchmark results.

The original 600 validation and 598 test pairs remain fixed. Selection and temperature fitting use validation only.
See results/expanded_comparison.json for forced binary results and results/display_comparison.json for actual
three-way outcomes. The tables below are the original experiments. Preset names describe inputs, and a
photo cannot verify specific details like magnitude and location.

To reproduce on this machine with the existing VisualNews Arrow cache, original pair manifest and CLIP
embeddings, run expand_news.py, expand_response.py and train_expanded.py in order in the project venv.
The training script stages a candidate in saved_models/experiments/expanded. Keep the original production
bundle under saved_models/experiments/original_v3 before replacing the primary .pt and bundle_manifest.json.
Run check_verdicts.py and export_demo.py, then rebuild the frontend. Running src.train separately regenerates
the original experiment and can overwrite the production bundle.

## Deploy

Import this repository into Vercel with the repository root as the project directory.
Use Other for the framework and leave the command and output overrides unset.
The root vercel.json builds the Vite frontend using the npm lockfile.

With no environment variables, the production build shows six recorded predictions,
the benchmark tables and evaluation plots. It does not accept arbitrary uploads.
Regenerate the examples after changing the bundle with `python export_demo.py` from the root.

### Enable live predictions

1. Build the root Dockerfile on a Linux CPU host with internet access for the pinned CLIP download.
   Run `docker build -t consistency-api .` and serve the image behind HTTPS.
   The service listens on PORT (default 8000). Set ALLOWED_ORIGINS to the exact
   frontend origin, e.g. https://your-project.vercel.app, without a trailing slash.
   Separate additional trusted origins with commas.
2. Check GET /health for ready=true. Set upload limits at the reverse proxy
   (allow 10 MiB plus multipart overhead), rate-limit inference, and use gateway
   authentication if access should be private. CORS alone cannot restrict API clients.
3. In Vercel, set VITE_API_BASE_URL to the public HTTPS service root, e.g.
   https://api.example.org, and redeploy. This value is visible in browser code.
   Never include credentials. Check that a custom caption and image produce a result.

Use the Python environment below for local development. Training data, local caches
and intermediate checkpoints are excluded. The committed bundle suffices for inference.

## Scope & Label Convention

- **Task Definition**: Supervised binary classification of text-image pair consistency (`y = 0` for **Matched / Pristine**, `y = 1` for **Mismatched / Falsified**).
- **Positive Class**: `y = 1` (Mismatched / Falsified).
- **Interpretation Boundary**: Predictions indicate learned cross-modal compatibility relative to the evaluation benchmark—**not** independent proof of factual truth, event provenance, or intent to deceive.
- **Separate Auxiliary Benchmark (`Fakeddit`)**: Handled exclusively in [`src/fakeddit_auxiliary.py`](src/fakeddit_auxiliary.py) and [`configs/fakeddit_auxiliary.yaml`](configs/fakeddit_auxiliary.yaml). Fakeddit misinformation labels are never pooled with NewsCLIPpings / VisualNews pair-consistency labels.

---

## Architecture & Key Modules

```text
├── inference/main.py                    # FastAPI service (/health, /predict, /predict/text-only, /predict/image-only)
├── frontend/                      # React + TypeScript + Vite web application
├── configs/
│   ├── primary_clip_fusion.yaml   # Primary experiment settings, seeds, calibration & split ratios
│   ├── ablations.yaml             # Table 4.2 baseline, unimodal control, and ablation definitions
│   └── fakeddit_auxiliary.yaml    # Separate auxiliary Fakeddit configuration
├── src/
│   ├── data_audit.py              # File/caption validation, hashing, Protocol A/B splits & leakage audit
│   ├── dataset.py                 # VisualNews/NewsCLIPpings loader & leak-free embedding cache
│   ├── models.py                  # Paired CLIP, CLIPFusionMLP (1537-d), unimodal controls, MPNet+CLIP alignment, Low-Rank Bilinear
│   ├── calibration.py             # Temperature scaling, ECE/Brier/reliability diagrams & val threshold selection
│   ├── train.py                   # Multi-seed Protocol A & Protocol B training + frozen bundle export
│   ├── evaluate.py                # Confusion matrices, reliability plots, comparison chart & error analysis
│   └── fakeddit_auxiliary.py      # Separate Fakeddit text+image+dialogue auxiliary benchmark pipeline
├── saved_models/production_bundle/# Frozen Protocol B checkpoints, SHA-256 hashes & calibration metadata
├── results/                       # Audited JSON reports, confusion matrices, reliability plots & error logs
└── tests/                         # Automated verification suite (TC-01 through TC-07 + unit checks)
```

---

## Measured Benchmark Summary (4,000 VisualNews Pairs, 3 Seeds)

Dataset audit (`results/data_audit_report.json`):
- **4,000 pairs** constructed from **2,000 unique VisualNews items** (`2,000` matched, `2,000` mismatched combining CLIP-retrieved hard decoys and cross-cluster pairs).
- **Protocol A** (standard random split): **925** caption IDs and **487** image IDs overlap across splits (`leakage_detected = true`).
- **Protocol B** (connected-component group-disjoint split): **0** cross-split overlap across `caption_id`, `image_id`, `caption_hash`, `image_md5`, `image_dhash`, and `group_id` (`leakage_detected = false`; `2,802` train / `600` val / `598` test).

Protocol B (Group-Disjoint) Test Results (`mean ± std` across seeds `42, 123, 456`):

| Configuration | Role | Accuracy | Macro F1 | ROC-AUC | PR-AUC | ECE |
|---|---|---:|---:|---:|---:|---:|
| **CLIP Cosine Similarity** | Similarity Baseline | 84.1% | 0.8411 | 0.9255 | 0.9290 | 0.1251 |
| **Low-Rank Bilinear Fusion** | Reference-Inspired Ablation | 82.9% ± 0.9% | 0.8286 ± 0.0095 | 0.9164 | 0.9239 | 0.0839 |
| **CLIP Fusion MLP (1537-d)** | Primary Fusion Model | 81.8% ± 0.8% | 0.8165 ± 0.0086 | 0.9147 | 0.9200 | 0.0802 |
| **Fusion Without Similarity (1536-d)** | Ablation | 81.3% ± 0.5% | 0.8116 ± 0.0045 | 0.8851 | 0.8980 | 0.0477 |
| **MPNet + CLIP Aligned** | Trained Alignment | 74.1% ± 1.4% | 0.7387 ± 0.0152 | 0.8167 | 0.8480 | 0.0629 |
| **Concatenation Only (1024-d)** | Ablation | 51.8% ± 0.9% | 0.5010 ± 0.0249 | 0.5198 | 0.5242 | 0.0201 |
| **Text-Only Control** | Shortcut Diagnostic | 50.0% ± 0.0% | 0.4980 ± 0.0021 | 0.5000 | 0.5000 | 0.0114 |
| **Image-Only Control** | Shortcut Diagnostic | 45.1% ± 1.0% | 0.4132 ± 0.0346 | 0.4301 | 0.4563 | 0.0720 |

Temperature Scaling Calibration (`clip_fusion_mlp` representative seed on Protocol B):
- Fitted temperature `T = 1.7194` reduced validation NLL (`0.4976 -> 0.4372`), test ECE (`0.1172 -> 0.0860`), and test Brier score (`0.1540 -> 0.1384`).

---

## Setup & Running

### 1. Python Environment & ML Pipeline
```powershell
python -m venv .venv
# Activate virtual environment
.\.venv\Scripts\activate

python -m pip install -r requirements.txt

# Run full audit, embedding cache, Protocol A & Protocol B training
python -m src.train

# Generate confusion matrices, reliability plots, comparison chart & error analysis
python -m src.evaluate

# Run complete verification suite (unit tests + TC-01..TC-05)
python -m pytest -v
```

### 2. FastAPI Inference Service
```powershell
.\.venv\Scripts\python.exe -m uvicorn inference.main:app --host 127.0.0.1 --port 8000
```
Open API docs at `http://127.0.0.1:8000/docs`.

### 3. React + Vite Frontend
```powershell
cd frontend
npm ci
npm run dev
```
Open the UI at `http://localhost:5173`. (Vite proxies `/api/*` directly to `http://127.0.0.1:8000`.)
