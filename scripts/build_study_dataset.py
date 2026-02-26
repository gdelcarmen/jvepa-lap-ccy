#!/usr/bin/env python3
"""
Build clip embedding dataset for V-JEPA 2 surgical procedural understanding study.

Reads original Cholec80 MP4 videos, extracts temporal clips, runs V-JEPA 2 frozen
encoder to get embeddings, and saves clip metadata + embeddings for downstream probes.

Usage:
    python scripts/build_study_dataset.py \
        --video_dir /mnt/g/Research/cholec80/videos \
        --annot_dir /mnt/g/Research/cholec80/phase_annotations \
        --output_dir /mnt/g/Research/cholec80_study \
        --clip_sec 5 \
        --clip_stride_sec 2 \
        --n_frames 64
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import torch
import cv2
from tqdm import tqdm


# ─── Model Loading ────────────────────────────────────────────────────────────

def load_vjepa2(device: str = "cuda"):
    """Load V-JEPA 2 ViT-L from HuggingFace (facebook/vjepa2-vitl-fpc64-256)."""
    try:
        from transformers import AutoVideoProcessor, AutoModel
    except ImportError:
        print("ERROR: Need latest transformers. Install via:")
        print("  pip install -U git+https://github.com/huggingface/transformers")
        sys.exit(1)

    HF_REPO = "facebook/vjepa2-vitl-fpc64-256"
    print(f"Loading V-JEPA 2 from {HF_REPO} ...")
    print("  (First run will download ~1.2GB of weights)")

    processor = AutoVideoProcessor.from_pretrained(HF_REPO)
    model = AutoModel.from_pretrained(HF_REPO, dtype=torch.float16)
    model = model.to(device).eval()

    print(f"  Loaded on {device} ({next(model.parameters()).dtype})")
    return model, processor


# ─── Video / Clip Utilities ───────────────────────────────────────────────────

def sample_clip_frames(cap: cv2.VideoCapture, start_frame: int,
                        clip_frames: int, n_sample: int = 64) -> Optional[np.ndarray]:
    """
    Sample `n_sample` frames uniformly from [start_frame, start_frame + clip_frames).
    Returns (n_sample, H, W, 3) uint8 array or None if out of range.
    """
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end_frame = start_frame + clip_frames
    if end_frame > total:
        return None

    indices = np.linspace(start_frame, end_frame - 1, n_sample, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            return None
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    return np.stack(frames)   # (n_sample, H, W, 3)


PHASE_NAME_TO_INT = {
    "Preparation": 0,
    "CalotTriangleDissection": 1,
    "ClippingCutting": 2,
    "GallbladderDissection": 3,
    "GallbladderPackaging": 4,
    "CleaningCoagulation": 5,
    "GallbladderRetraction": 6,
}


def load_phase_annotations(annot_path: Path) -> np.ndarray:
    """
    Load Cholec80 phase annotation file.
    Format: 'Frame\tPhase\n' (header, then int\tPhaseName per row)
    Returns array of integer phase labels (one per 25fps frame).
    """
    labels = []
    with open(annot_path) as f:
        lines = f.readlines()
    # Skip header if present
    start = 1 if lines[0].startswith("Frame") else 0
    for line in lines[start:]:
        parts = line.strip().split("\t")
        if len(parts) >= 2:
            phase_str = parts[1].strip()
            # Handle text or numeric phase labels
            if phase_str in PHASE_NAME_TO_INT:
                labels.append(PHASE_NAME_TO_INT[phase_str])
            else:
                try:
                    labels.append(int(phase_str))
                except ValueError:
                    labels.append(-1)
    return np.array(labels)


def majority_phase(labels: np.ndarray, start: int, length: int) -> int:
    """Return majority phase label for a clip window."""
    window = labels[start:start + length]
    if len(window) == 0:
        return -1
    counts = np.bincount(window + 1, minlength=8)  # +1 to handle -1
    return np.argmax(counts) - 1


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_dir", required=True, help="Cholec80 video directory")
    parser.add_argument("--annot_dir", required=True, help="Phase annotation directory")
    parser.add_argument("--output_dir", required=True, help="Output directory for embeddings")
    parser.add_argument("--clip_sec", type=float, default=5.0, help="Clip length in seconds")
    parser.add_argument("--clip_stride_sec", type=float, default=2.0, help="Clip sampling stride in seconds")
    parser.add_argument("--n_frames", type=int, default=64, help="Frames per clip for V-JEPA 2")
    parser.add_argument("--batch_size", type=int, default=4, help="Clips per GPU batch")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry_run", action="store_true", help="Skip model inference, just check clips")
    parser.add_argument("--max_clips_per_video", type=int, default=None,
                        help="Cap clips per video for fast testing")
    parser.add_argument("--max_videos", type=int, default=None,
                        help="Only process first N videos (for quick test runs)")
    args = parser.parse_args()

    video_dir = Path(args.video_dir)
    annot_dir = Path(args.annot_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    emb_dir = output_dir / "embeddings"
    emb_dir.mkdir(exist_ok=True)

    device = args.device if torch.cuda.is_available() else "cpu"

    # Load model
    if not args.dry_run:
        model, processor = load_vjepa2(device)
    else:
        model, processor = None, None
        print("DRY RUN — skipping model load")

    # Find all videos + annotations
    video_files = sorted(video_dir.glob("video*.mp4"))
    if not video_files:
        video_files = sorted(video_dir.glob("*.mp4"))
    if args.max_videos:
        video_files = video_files[:args.max_videos]
        print(f"\nQUICK TEST MODE: limiting to {args.max_videos} videos")

    print(f"\nFound {len(video_files)} videos")

    # Case-level split: videos 1-40 train, 41-80 test (standard Cholec80 split)
    def video_num(p: Path) -> int:
        return int(''.join(filter(str.isdigit, p.stem)))

    all_clip_meta = []

    for video_path in tqdm(video_files, desc="Videos"):
        vnum = video_num(video_path)
        split = "train" if vnum <= 40 else "test"

        # Find annotation file
        annot_candidates = list(annot_dir.glob(f"video{vnum:02d}*phase*.txt")) + \
                           list(annot_dir.glob(f"video{vnum}*phase*.txt")) + \
                           list(annot_dir.glob(f"video{vnum:02d}*.txt")) + \
                           list(annot_dir.glob(f"video{vnum}*.txt"))
        if not annot_candidates:
            print(f"  WARNING: No annotation for {video_path.name}, skipping")
            continue
        annot_path = annot_candidates[0]

        phase_labels = load_phase_annotations(annot_path)  # per-frame labels (25fps)

        # Open video
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        clip_frames = int(args.clip_sec * fps)
        stride_frames = int(args.clip_stride_sec * fps)

        # Extract clip starts
        clip_starts = list(range(0, total_frames - clip_frames, stride_frames))
        if args.max_clips_per_video:
            clip_starts = clip_starts[:args.max_clips_per_video]

        # Extract frames for all clips
        output_emb_file = emb_dir / f"video{vnum:02d}.npy"
        output_meta_file = emb_dir / f"video{vnum:02d}_meta.json"

        if output_emb_file.exists() and not args.dry_run:
            print(f"  video{vnum:02d}: already done ({len(clip_starts)} clips), loading meta")
            with open(output_meta_file) as f:
                clip_metas = json.load(f)
            all_clip_meta.extend(clip_metas)
            cap.release()
            continue

        clip_metas = []
        clip_arrays = []  # list of (n_frames, H, W, 3)

        for start in clip_starts:
            frames = sample_clip_frames(cap, start, clip_frames, args.n_frames)
            if frames is None:
                continue

            phase = majority_phase(phase_labels, start, clip_frames) if start < len(phase_labels) else -1
            time_sec = start / fps

            meta = {
                "video": f"video{vnum:02d}",
                "video_num": vnum,
                "split": split,
                "clip_idx": len(clip_metas),
                "start_frame": start,
                "time_sec": round(time_sec, 2),
                "phase": int(phase),
                "n_frames_extracted": len(frames),
            }
            clip_metas.append(meta)
            clip_arrays.append(frames)
            all_clip_meta.append({**meta, "global_idx": len(all_clip_meta)})

        cap.release()

        if args.dry_run:
            print(f"  video{vnum:02d}: {len(clip_metas)} clips, phases {set(m['phase'] for m in clip_metas)}")
            continue

        if not clip_arrays:
            print(f"  video{vnum:02d}: no valid clips, skipping")
            continue

        # Run V-JEPA 2 inference in batches
        all_embeddings = []
        prev_emb = None
        for i in range(0, len(clip_arrays), args.batch_size):
            batch_frames = clip_arrays[i:i + args.batch_size]  # list of (64, H, W, 3)

            # Step 1: Convert frames (T, H, W, C) uint8 → processor-ready tensors
            # processor expects (T, C, H, W); resizes to 256px, normalizes to [-1,1] range
            raw_tensors = [torch.from_numpy(f).permute(0, 3, 1, 2) for f in batch_frames]

            # Step 2: Run through AutoVideoProcessor (resize + normalize)
            processed = processor(raw_tensors, return_tensors="pt").to(device)
            # processed.pixel_values_videos shape: (B, T=64, C=3, H=256, W=256)

            # Step 3: Forward pass through frozen V-JEPA 2 ViT-L
            # Returns (B, N_tokens=8192, hidden_dim=1024) where:
            #   8192 = 32 temporal positions × 256 spatial patches (16×16 grid)
            with torch.no_grad():
                raw_output = model.get_vision_features(**processed)

            # Step 4: Global average pooling → (B, 1024)
            # Mean over all 8,192 spatiotemporal tokens
            if raw_output.dim() == 3:
                embeddings = raw_output.mean(dim=1)  # (B, 1024)
            else:
                embeddings = raw_output

            emb_np = embeddings.float().cpu().numpy()
            all_embeddings.append(emb_np)

            # Verbose per-clip logging
            for j, (meta, emb) in enumerate(zip(clip_metas[i:i+args.batch_size], emb_np)):
                norm = float(np.linalg.norm(emb))
                cos = float(np.dot(emb, prev_emb) / (norm * np.linalg.norm(prev_emb))) if prev_emb is not None else None
                phase_name = {0:"Prep",1:"Calot",2:"Clip",3:"GBDiss",4:"GBPkg",5:"Clean",6:"Retract"}.get(meta['phase'], f"Ph{meta['phase']}")
                cos_str = f"  cos_prev={cos:.3f}" if cos is not None else ""
                print(f"    clip {meta['clip_idx']:03d} | t={meta['time_sec']:6.1f}s | {phase_name:8s} | "
                      f"frames[{clip_starts[i+j]},{clip_starts[i+j]+int(args.clip_sec*fps)}] | "
                      f"emb_norm={norm:.2f}{cos_str}")
                prev_emb = emb

        embeddings_np = np.concatenate(all_embeddings, axis=0)  # (N_clips, 1024)
        np.save(output_emb_file, embeddings_np)

        with open(output_meta_file, "w") as f:
            json.dump(clip_metas, f)

        torch.cuda.empty_cache()
        print(f"  video{vnum:02d}: {len(clip_metas)} clips → embeddings {embeddings_np.shape} "
              f"| phases {sorted(set(m['phase'] for m in clip_metas))} "
              f"| mean_norm={float(np.linalg.norm(embeddings_np, axis=1).mean()):.2f}")

    # Save global metadata
    meta_path = output_dir / "all_clips_meta.json"
    with open(meta_path, "w") as f:
        json.dump(all_clip_meta, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Done! Total clips: {len(all_clip_meta)}")
    splits = {}
    for m in all_clip_meta:
        splits[m["split"]] = splits.get(m["split"], 0) + 1
    for split, n in splits.items():
        print(f"  {split}: {n} clips")
    print(f"Metadata: {meta_path}")
    print(f"Embeddings: {emb_dir}/")


if __name__ == "__main__":
    main()
