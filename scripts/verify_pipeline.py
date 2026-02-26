#!/usr/bin/env python3
"""
Pipeline Verification Script
Run this BEFORE the full GPU job to confirm every assumption is correct.
Prints a clear PASS/FAIL for each checkpoint.
"""

import sys
import numpy as np
from pathlib import Path

STUDY_TEST_DIR = Path("/mnt/g/Research/cholec80_study_test")
ANNOT_DIR = Path("/mnt/g/Research/cholec80/phase_annotations")
VIDEO_DIR = Path("/mnt/g/Research/cholec80/videos")

passed = []
failed = []

def check(name, condition, detail=""):
    if condition:
        print(f"  ✅ PASS: {name}")
        if detail: print(f"          {detail}")
        passed.append(name)
    else:
        print(f"  ❌ FAIL: {name}")
        if detail: print(f"          {detail}")
        failed.append(name)


print("=" * 60)
print("V-JEPA 2 Pipeline Verification")
print("=" * 60)

# ── 1. Data Integrity ──────────────────────────────────────────
print("\n[1] Data Integrity")

check("Cholec80 videos exist", VIDEO_DIR.exists() and len(list(VIDEO_DIR.glob("*.mp4"))) == 80,
      f"Found {len(list(VIDEO_DIR.glob('*.mp4')))} .mp4 files")

check("Phase annotations exist", ANNOT_DIR.exists() and len(list(ANNOT_DIR.glob("*.txt"))) >= 80,
      f"Found {len(list(ANNOT_DIR.glob('*.txt')))} annotation files")

# Verify annotation format on 3 videos
annot_errors = []
for i in [1, 40, 80]:
    p = ANNOT_DIR / f"video{i:02d}-phase.txt"
    if not p.exists():
        annot_errors.append(f"Missing: {p.name}")
        continue
    lines = p.read_text().splitlines()
    if not lines[0].startswith("Frame"):
        annot_errors.append(f"{p.name}: no header")
    # Check phase labels are valid
    valid_phases = {"Preparation","CalotTriangleDissection","ClippingCutting",
                    "GallbladderDissection","GallbladderPackaging","CleaningCoagulation","GallbladderRetraction"}
    sample_phases = set()
    for line in lines[1:6]:
        parts = line.strip().split("\t")
        if len(parts) >= 2:
            sample_phases.add(parts[1].strip())
    unknown = sample_phases - valid_phases
    if unknown:
        annot_errors.append(f"{p.name}: unknown phases: {unknown}")

check("Annotation format (3 videos sampled)", len(annot_errors) == 0,
      "; ".join(annot_errors) if annot_errors else "Header + phase names all valid")

# ── 2. Quick Test Embeddings ────────────────────────────────────
print("\n[2] Quick Test Embeddings (from smoke test)")

emb_dir = STUDY_TEST_DIR / "embeddings"
check("Quick test output exists", (STUDY_TEST_DIR / "all_clips_meta.json").exists(),
      "Run quick test first if this fails")

if emb_dir.exists():
    npy_files = list(emb_dir.glob("*.npy"))
    check("Embedding files present", len(npy_files) == 3, f"{len(npy_files)} .npy files")

    if npy_files:
        emb = np.load(npy_files[0])
        check("Embedding shape correct", emb.ndim == 2 and emb.shape[1] == 1024,
              f"Shape: {emb.shape} — expected (N_clips, 1024)")
        check("Embedding dtype is float32", emb.dtype == np.float32, str(emb.dtype))
        check("No NaN in embeddings", np.all(~np.isnan(emb)), f"NaN count: {np.isnan(emb).sum()}")
        check("No Inf in embeddings", np.all(np.isfinite(emb)), f"Inf count: {(~np.isfinite(emb)).sum()}")
        check("Embeddings not all zeros", emb.std() > 0.01, f"Std: {emb.std():.4f}")
        check("Embeddings not all identical", len(set(emb[:,0].round(3).tolist())) > 1,
              "All clips producing distinct embeddings")

        # Check embeddings from different time points differ (sanity)
        if len(emb) >= 2:
            from numpy.linalg import norm
            cos_sim = np.dot(emb[0], emb[1]) / (norm(emb[0]) * norm(emb[1]))
            check("Clips have distinct embeddings (cosine < 0.999)",
                  cos_sim < 0.999, f"Clip 0 vs Clip 1 cosine similarity: {cos_sim:.4f}")
            # Ideal: similar but not identical (should be 0.7-0.95 for same video early clips)
            print(f"          ℹ️  Note: cosine={cos_sim:.4f} (same-video early clips should be ~0.7-0.95)")

# ── 3. Phase Label Integrity ────────────────────────────────────
print("\n[3] Phase Label Integrity")

import json
if (STUDY_TEST_DIR / "all_clips_meta.json").exists():
    with open(STUDY_TEST_DIR / "all_clips_meta.json") as f:
        meta = json.load(f)
    phases = [m["phase"] for m in meta]
    check("Phase labels present", all(p >= 0 for p in phases),
          f"Phases seen: {sorted(set(phases))}")
    check("Phase 0 (Preparation) present", 0 in phases, "All early clips should be Preparation")
    check("Multiple phases seen across clips", len(set(phases)) > 1,
          f"Only saw phase(s): {set(phases)} — video01 clip2 should be phase 1")
    check("Temporal ordering in metadata", meta[0]["time_sec"] < meta[1]["time_sec"],
          f"t={meta[0]['time_sec']}s < t={meta[1]['time_sec']}s")

# ── 4. Scientific Design Assumptions ────────────────────────────
print("\n[4] Scientific Design — Explicit Assumptions")
print("  ℹ️  These are design choices, not errors. Review before writing abstract.\n")

assumptions = [
    ("Zero-shot claim precision",
     "Aim 2 (retrieval) is TRULY zero-shot (cosine similarity, no training).\n"
     "          Aims 1 & 3 use logistic regression on TRAIN split → 'linear probing' not 'zero-shot'.\n"
     "          Abstract should say 'frozen encoder + lightweight linear probe' for Aims 1 & 3."),
    ("V-JEPA 2 output layer",
     "model.get_vision_features() is used. Need to verify this gives the final CLS/pool token.\n"
     "          Check: https://huggingface.co/facebook/vjepa2-vitl-fpc64-256 for exact API docs."),
    ("Mean pooling if 3D output",
     "If output is (B, T, D), we mean-pool over T → (B, D).\n"
     "          Alternative: use only CLS token at position 0. Both are valid; pick one and document it."),
    ("Cholec80 train/test split",
     "Videos 1-40 = train, 41-80 = test (standard published split).\n"
     "          Source: Twinanda et al. 2017 (EndoNet). Verify this matches your reference."),
    ("Clip overlap",
     "5-sec clips with 2-sec stride → heavily overlapping. Some probe pairs may share frames.\n"
     "          For Aim 1/2: pairs sampled from same video but distant clips — this is fine.\n"
     "          For Aim 3: distractors drawn from other videos — no leakage."),
    ("Phase annotation granularity",
     "Annotations at 25fps → 1 phase label per frame. Our clips at 12fps sample every other frame.\n"
     "          Majority-phase labeling used for clip-level label. Verify this is acceptable for your aims."),
]

for name, detail in assumptions:
    print(f"  ⚠️  REVIEW: {name}")
    print(f"          {detail}\n")

# ── Summary ─────────────────────────────────────────────────────
print("=" * 60)
print(f"TECHNICAL: {len(passed)} passed, {len(failed)} failed")
print("SCIENTIFIC: 6 design assumptions listed above for review")
if failed:
    print(f"\n❌ FIX THESE BEFORE FULL GPU RUN: {failed}")
else:
    print("\n✅ All technical checks passed. Review scientific assumptions above.")
print("=" * 60)
