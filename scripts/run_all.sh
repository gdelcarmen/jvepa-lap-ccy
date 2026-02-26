#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────
# V-JEPA 2 Surgical Study — Full Pipeline Runner
# ─────────────────────────────────────────────────────────────────
set -e

VENV_DIR="$HOME/clawd/projects/vjepa2-surgical/.venv"
STUDY_DIR="/mnt/g/Research/cholec80_study"
VIDEO_DIR="/mnt/g/Research/cholec80/videos"
ANNOT_DIR="/mnt/g/Research/cholec80/phase_annotations"
SCRIPT_DIR="$HOME/clawd/projects/vjepa2-surgical/scripts"
RESULTS_DIR="$HOME/clawd/projects/vjepa2-surgical/results"

source "$VENV_DIR/bin/activate"

echo "=============================================="
echo " V-JEPA 2 Surgical Procedural Understanding"
echo "=============================================="
echo ""

# Step 0: Install/upgrade transformers (needs git version for V-JEPA 2)
echo "Step 0: Ensuring latest transformers..."
pip install -q -U "git+https://github.com/huggingface/transformers"
pip install -q torchcodec opencv-python-headless matplotlib scikit-learn 2>/dev/null || true

# Step 1: Dry run to validate data
echo ""
echo "Step 1: Dry run — validating clips..."
python "$SCRIPT_DIR/build_study_dataset.py" \
    --video_dir "$VIDEO_DIR" \
    --annot_dir "$ANNOT_DIR" \
    --output_dir "$STUDY_DIR" \
    --clip_sec 5 \
    --clip_stride_sec 2 \
    --n_frames 64 \
    --dry_run

# Step 2: Build embeddings (GPU-intensive, ~2-4h for all 80 videos)
echo ""
echo "Step 2: Extracting V-JEPA 2 embeddings..."
echo "  This will download ~1.2GB of model weights on first run."
python "$SCRIPT_DIR/build_study_dataset.py" \
    --video_dir "$VIDEO_DIR" \
    --annot_dir "$ANNOT_DIR" \
    --output_dir "$STUDY_DIR" \
    --clip_sec 5 \
    --clip_stride_sec 2 \
    --n_frames 64 \
    --batch_size 4 \
    2>&1 | tee /tmp/vjepa2_embed.log

echo ""
echo "Embedding extraction done. Starting probes..."

# Step 3: Aim 1 — Temporal Order
echo ""
echo "Step 3: Aim 1 — Temporal Directionality..."
python "$SCRIPT_DIR/probe_temporal_order.py" \
    --study_dir "$STUDY_DIR" \
    --delta_bins 1 2 5 10 20 50 \
    --n_pairs 30000 \
    --output_dir "$RESULTS_DIR/aim1_temporal_order" \
    2>&1 | tee /tmp/aim1.log

# Step 4: Aim 2 — Near-Future Retrieval
echo ""
echo "Step 4: Aim 2 — Near-Future Retrieval..."
python "$SCRIPT_DIR/probe_retrieval.py" \
    --study_dir "$STUDY_DIR" \
    --deltas 1 2 5 10 20 \
    --pool_size 20 \
    --n_queries 5000 \
    --output_dir "$RESULTS_DIR/aim2_retrieval" \
    2>&1 | tee /tmp/aim2.log

# Step 5: Aim 3 — Plausibility
echo ""
echo "Step 5: Aim 3 — Procedural Plausibility..."
python "$SCRIPT_DIR/probe_plausibility.py" \
    --study_dir "$STUDY_DIR" \
    --n_per_class 2000 \
    --output_dir "$RESULTS_DIR/aim3_plausibility" \
    2>&1 | tee /tmp/aim3.log

echo ""
echo "=============================================="
echo " ALL DONE"
echo "=============================================="
echo "Results:"
echo "  Aim 1: $RESULTS_DIR/aim1_temporal_order/"
echo "  Aim 2: $RESULTS_DIR/aim2_retrieval/"
echo "  Aim 3: $RESULTS_DIR/aim3_plausibility/"
echo ""
echo "Next: fill abstract_draft.md with actual numbers"
