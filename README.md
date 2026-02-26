# J-VEPA: Zero-Shot Surgical Video Understanding with V-JEPA 2

**Evaluating self-supervised video representations for procedural understanding in laparoscopic cholecystectomy**

> ACS Clinical Congress 2026 Abstract Submission

---

## Overview

J-VEPA tests whether [V-JEPA 2](https://github.com/facebookresearch/vjepa) — Meta's self-supervised video model pretrained on 2M+ general internet videos — encodes meaningful **surgical procedural structure** without any domain-specific training.

We use the [Cholec80](http://camma.u-strasbg.fr/datasets) benchmark (80 laparoscopic cholecystectomy videos, 7 surgical phases) and evaluate frozen V-JEPA 2 ViT-L embeddings on three downstream tasks using lightweight sklearn probes.

**Key question:** Can a model that has *never seen surgery* understand the temporal logic of an operation?

---

## Study Design

### Three Aims

| Aim | Task | What It Tests |
|-----|------|---------------|
| **1. Temporal Directionality** | Given two clips from the same case, predict which comes later | Do embeddings encode *procedural progression*? |
| **2. Near-Future Retrieval** | Retrieve the correct clip at *t+Δ* from a candidate pool via cosine similarity | Do embeddings support *anticipation* of what comes next? |
| **3. Procedural Plausibility** | Classify real vs. violated 3-clip sequences (order-swapped or phase-spliced) | Do embeddings capture *surgical constraints*? |

### Pipeline

```
Cholec80 MP4 → 5-sec clips @ 25fps
                ↓
        64 frames uniformly sampled per clip
                ↓
    AutoVideoProcessor (resize 256, normalize)
                ↓
       Frozen V-JEPA 2 ViT-L encoder
    (facebook/vjepa2-vitl-fpc64-256)
                ↓
    Raw output: (B, 8192, 1024)
    = 32 temporal × 256 spatial tokens × 1024 hidden dim
                ↓
       Global average pooling → (B, 1024)
                ↓
        1024-dim embedding per clip
                ↓
     sklearn probes (LogReg, SVM, cosine sim)
```

### Data Split

- **Train:** Videos 1–40 (standard Cholec80 split)
- **Test:** Videos 41–80
- **Phases:** Preparation → Calot Triangle Dissection → Clipping/Cutting → Gallbladder Dissection → Gallbladder Packaging → Cleaning/Coagulation → Gallbladder Retraction

---

## Architecture Details

### V-JEPA 2 Encoder

| Parameter | Value |
|-----------|-------|
| Model | `facebook/vjepa2-vitl-fpc64-256` |
| Architecture | ViT-L (Vision Transformer Large) |
| Input | 64 frames × 3 channels × 256 × 256 |
| Output tokens | 8,192 (32 temporal × 256 spatial) |
| Hidden dim | 1,024 |
| Trainable params | **0** (fully frozen) |

The model was pretrained with a Joint Embedding Predictive Architecture — it learns to predict missing spatiotemporal patches from visible context, without pixel reconstruction. This encourages learning of high-level temporal dynamics rather than low-level textures.

### Clip Construction

| Parameter | Value |
|-----------|-------|
| Clip duration | 5 seconds |
| Clip stride | 2 seconds (overlapping) |
| Frames per clip | 64 (uniformly sampled from the 5-sec window) |
| Effective input FPS | 12.8 |
| Source video FPS | 25 |
| Phase label | Majority vote over all source frames in clip window |

### Probe Details

**Aim 1 — Temporal Order:**
- Input: `[emb_a ‖ emb_b ‖ (emb_a − emb_b)]` → 3072-dim
- Model: Logistic Regression (L2, C=0.1)
- Labels: balanced (random flip of presentation order)
- Sweep: Δt ∈ {1, 2, 5, 10, 20, 50} clips
- Metrics: Accuracy, AUROC

**Aim 2 — Future Retrieval:**
- Query: embedding at time *t*
- Candidates: 1 correct (at *t+Δ*) + 19 random distractors
- Ranking: cosine similarity (no learned parameters)
- Sweep: Δt ∈ {1, 2, 5, 10, 20} clips
- Metrics: Top-1, Top-5, MRR, nDCG@10

**Aim 3 — Plausibility:**
- Input: triplet feature `[emb_a ‖ emb_b ‖ emb_c ‖ Δab ‖ Δbc ‖ (Δab − Δbc)]` → 6144-dim
- Violations: 50% order-swapped (temporal reversal), 50% phase-spliced (>2 phase jump)
- Models: Logistic Regression + SVM (RBF)
- Metrics: Accuracy, AUROC, AUPRC

---

## Project Structure

```
├── scripts/
│   ├── build_study_dataset.py    # Main pipeline: video → clips → V-JEPA 2 → embeddings
│   ├── preprocess_cholec80.py    # Frame extraction (ffmpeg) + annotation parsing
│   ├── extract_features.py       # Standalone feature extraction (alternative entry)
│   ├── probe_temporal_order.py   # Aim 1: temporal directionality probe
│   ├── probe_retrieval.py        # Aim 2: near-future retrieval probe
│   ├── probe_plausibility.py     # Aim 3: procedural plausibility probe
│   ├── run_all.sh                # End-to-end pipeline runner
│   └── verify_pipeline.py        # Sanity checks
├── ui/
│   ├── server.py                 # FastAPI dashboard backend + WebSocket log streaming
│   └── index.html                # Single-page dashboard UI
├── results/                      # Probe outputs (JSON + PNG figures)
│   ├── aim1_temporal_order/
│   ├── aim2_retrieval/
│   └── aim3_plausibility/
├── abstract_draft.md             # ACS Clinical Congress abstract template
└── README.md
```

---

## Quickstart

### Requirements

- Python 3.12+
- NVIDIA GPU with ≥10GB VRAM (tested on RTX 3080 Ti 12GB)
- Cholec80 dataset (videos + phase annotations)

### Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U "git+https://github.com/huggingface/transformers"
pip install torch torchvision opencv-python-headless scikit-learn matplotlib tqdm
pip install fastapi uvicorn websockets
```

### Run Full Pipeline

```bash
# Edit paths in scripts/run_all.sh, then:
bash scripts/run_all.sh
```

### Run Dashboard

```bash
cd ui && python server.py
# Open http://localhost:8765
```

The dashboard provides:
- **Real-time GPU monitoring** and process status
- **One-click execution** of each pipeline step with live log streaming via WebSocket
- **Quick test mode** (3 videos × 3 clips) for smoke testing GPU inference
- **Results visualization** for all three aims
- **Ask JARVIS** — integrated AI assistant for questions about the study

---

## Dashboard Architecture

The dashboard follows the **JarvisOS Module v1** pattern:

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/api/status` | GET | GPU stats, disk, file existence, running processes |
| `/api/run/dry-run` | POST | Validate clips without GPU |
| `/api/run/quick-test` | POST | 3-video smoke test (~2-4 min) |
| `/api/run/embed` | POST | Full 80-video embedding extraction |
| `/api/run/probe/{aim}` | POST | Run Aim 1/2/3 probes |
| `/api/stop/{step}` | POST | Kill a running process |
| `/api/results/{aim}` | GET | Load probe results |
| `/api/mechanics` | GET | Deep runtime introspection |
| `/api/architecture` | GET | Self-documenting module manifest |
| `/ws/logs` | WebSocket | Real-time log streaming |

---

## Cholec80 Phase Map

| Phase ID | Name | Surgical Step |
|----------|------|---------------|
| 0 | Preparation | Port placement, instrument introduction |
| 1 | Calot Triangle Dissection | Exposing cystic duct and artery |
| 2 | Clipping & Cutting | Clip application and transection |
| 3 | Gallbladder Dissection | Separating gallbladder from liver bed |
| 4 | Gallbladder Packaging | Placing gallbladder in retrieval bag |
| 5 | Cleaning & Coagulation | Hemostasis, irrigation |
| 6 | Gallbladder Retraction | Specimen removal |

---

## Citation

If this work is useful to your research:

```
@misc{delcarmen2026jvepa,
  title={Zero-Shot Surgical Video Understanding with V-JEPA 2: 
         Evaluating Self-Supervised Representations on Cholec80},
  author={del Carmen, Gabriel},
  year={2026},
  note={ACS Clinical Congress 2026}
}
```

---

## License

Research use. Cholec80 dataset subject to its own [license terms](http://camma.u-strasbg.fr/datasets).
