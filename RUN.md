# V-JEPA 2 Surgical Procedural Understanding — Study Guide

**Deadline:** March 2, 2026, 1:00 PM CT (ACS Clinical Congress abstract)
**Conference:** ACS Clinical Congress 2026, Sept 26-29, Washington DC
**Track:** AI in Surgery session

---

## Study Design

### Research Question
Does V-JEPA 2 encode **procedural surgical understanding** from short laparoscopic clips without task-specific fine-tuning?

This is a **zero-shot probing** study. The V-JEPA 2 encoder is **frozen** throughout.

### Three Aims

| Aim | Task | Metric |
|-----|------|--------|
| 1 | Temporal Directionality — which clip comes later? | Accuracy, AUROC vs Δt |
| 2 | Near-Future Retrieval — cosine similarity over candidate pool | Top-1/5, MRR, nDCG@10 |
| 3 | Procedural Plausibility — real vs swapped/spliced sequences | AUROC, AUPRC, Accuracy |

---

## Data

- **Cholec80:** 80 laparoscopic cholecystectomy videos, 7 surgical phases
- **Videos:** `/mnt/g/Research/cholec80/videos/` (video01.mp4 … video80.mp4)
- **Annotations:** `/mnt/g/Research/cholec80/phase_annotations/` (video01-phase.txt … text format)
- **Phase format:** `Frame\tPhaseNameText` (25fps frame index → phase name)
- **Split:** videos 01-40 = train, 41-80 = test (standard Cholec80 split)
- **Preprocessed frames (1fps):** `/mnt/g/Research/cholec80_processed/` — 184,498 frames ✅ DONE

---

## Model

- **V-JEPA 2 ViT-L:** `facebook/vjepa2-vitl-fpc64-256`
- **Input:** 64 frames per clip, 256px resolution
- **HuggingFace API:** `AutoModel` + `AutoVideoProcessor`
- **Install:** `pip install -U git+https://github.com/huggingface/transformers`
- **VRAM:** ~10-11GB for ViT-L with batch_size=4 (fits 3080 Ti)
- **Download size:** ~1.2GB (auto-cached on first run)

---

## Pipeline

### Step 1: Install Dependencies
```bash
source ~/clawd/projects/vjepa2-surgical/.venv/bin/activate
pip install -U "git+https://github.com/huggingface/transformers"
pip install torchcodec opencv-python-headless matplotlib scikit-learn
```

### Step 2: Build Clip Embeddings (GPU, ~2-4h for 80 videos)
```bash
python scripts/build_study_dataset.py \
    --video_dir /mnt/g/Research/cholec80/videos \
    --annot_dir /mnt/g/Research/cholec80/phase_annotations \
    --output_dir /mnt/g/Research/cholec80_study \
    --clip_sec 5 \
    --clip_stride_sec 2 \
    --n_frames 64 \
    --batch_size 4
```

First, test with dry run:
```bash
python scripts/build_study_dataset.py [same args] --dry_run --max_clips_per_video 5
```

### Step 3: Run All Probes (CPU, <30 min each)
```bash
bash scripts/run_all.sh
```

Or individually:
```bash
# Aim 1
python scripts/probe_temporal_order.py --study_dir /mnt/g/Research/cholec80_study

# Aim 2
python scripts/probe_retrieval.py --study_dir /mnt/g/Research/cholec80_study

# Aim 3
python scripts/probe_plausibility.py --study_dir /mnt/g/Research/cholec80_study
```

### Step 4: Fill Abstract
Use output from results/ to fill `abstract_draft.md`.

---

## Timeline

| Date | Task | Status |
|------|------|--------|
| Feb 18-19 | Download + preprocess Cholec80 | ✅ Done (184,498 frames) |
| Feb 26 | Write all probe scripts | ✅ Done |
| Feb 26-27 | Build clip embeddings (overnight GPU run) | 🔲 Next |
| Feb 27 | Run probes, collect results | 🔲 |
| Feb 27-28 | Write abstract from results | 🔲 |
| March 1 | Final review | 🔲 |
| **March 2, 1PM CT** | **SUBMIT** | 🔲 |

---

## VRAM Notes

- ViT-L, batch_size=4: ~10-11GB ✅ fits 3080 Ti
- If OOM: reduce to batch_size=2 or add `--device cpu` for debugging
- Check VRAM: `nvidia-smi`
- Do NOT retry OOM failures in a loop — check VRAM first

---

## Scripts Reference

| Script | Purpose |
|--------|---------|
| `build_study_dataset.py` | Extract 5-sec clips from MP4s, run V-JEPA 2, save embeddings |
| `probe_temporal_order.py` | Aim 1: temporal directionality probe |
| `probe_retrieval.py` | Aim 2: near-future retrieval probe |
| `probe_plausibility.py` | Aim 3: constraint violation probe |
| `run_all.sh` | End-to-end runner |
| `abstract_draft.md` | Fill this with results |
