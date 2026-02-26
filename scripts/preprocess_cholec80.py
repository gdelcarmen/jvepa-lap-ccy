#!/usr/bin/env python3
"""
Cholec80 Preprocessing Pipeline for V-JEPA 2
Extracts frames at 1fps, resizes to 256x256, saves as organized dataset.
"""
import os
import sys
import argparse
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

def extract_frames(video_path, output_dir, fps=1, size=256):
    """Extract frames from a single video at given fps."""
    video_name = Path(video_path).stem
    frame_dir = Path(output_dir) / video_name
    frame_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if already processed
    existing = list(frame_dir.glob("*.jpg"))
    if len(existing) > 100:  # Likely already done
        print(f"  Skipping {video_name} — {len(existing)} frames exist")
        return video_name, len(existing)
    
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vf", f"fps={fps},scale={size}:{size}:force_original_aspect_ratio=decrease,pad={size}:{size}:(ow-iw)/2:(oh-ih)/2",
        "-q:v", "2",  # High quality JPEG
        "-start_number", "0",
        str(frame_dir / "frame_%06d.jpg"),
        "-y", "-loglevel", "warning"
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ERROR on {video_name}: {result.stderr[:200]}")
        return video_name, 0
    
    n_frames = len(list(frame_dir.glob("*.jpg")))
    print(f"  {video_name}: {n_frames} frames extracted")
    return video_name, n_frames


PHASE_MAP = {
    'Preparation': 0,
    'CalotTriangleDissection': 1,
    'ClippingCutting': 2,
    'GallbladderDissection': 3,
    'GallbladderPackaging': 4,
    'CleaningCoagulation': 5,
    'GallbladderRetraction': 6,
}

def parse_annotations(annotation_path):
    """Parse Cholec80 phase annotation file.
    Format: Frame\tPhase (tab-separated, sampled at 25fps)
    Phase can be integer index OR string name (e.g. 'Preparation').
    """
    phases = {}
    with open(annotation_path, 'r') as f:
        header = f.readline()  # Skip header
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                try:
                    frame_num = int(parts[0])
                except ValueError:
                    continue  # skip malformed lines
                phase_str = parts[1].strip()
                if phase_str.isdigit():
                    phase = int(phase_str)
                else:
                    phase = PHASE_MAP.get(phase_str, -1)
                if phase >= 0:
                    phases[frame_num] = phase
    return phases


def create_phase_labels(annotation_path, n_extracted_frames, original_fps=25, extract_fps=1):
    """Map extracted frames (at extract_fps) to phase labels."""
    phases = parse_annotations(annotation_path)
    
    # Cholec80 annotations are at 25fps
    # We extract at 1fps, so frame i corresponds to original frame i*25
    labels = []
    stride = original_fps // extract_fps
    
    for i in range(n_extracted_frames):
        original_frame = i * stride
        # Find nearest annotated frame
        if original_frame in phases:
            labels.append(phases[original_frame])
        else:
            # Annotations might be sparse — find closest
            closest = min(phases.keys(), key=lambda x: abs(x - original_frame))
            labels.append(phases[closest])
    
    return labels


def main():
    parser = argparse.ArgumentParser(description="Preprocess Cholec80 for V-JEPA 2")
    parser.add_argument("--data_dir", required=True, help="Path to Cholec80 root (contains videos/ and phase_annotations/)")
    parser.add_argument("--output_dir", required=True, help="Output directory for extracted frames")
    parser.add_argument("--fps", type=int, default=1, help="Frames per second to extract")
    parser.add_argument("--size", type=int, default=256, help="Frame size (square)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers")
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find videos
    video_dir = data_dir / "videos"
    if not video_dir.exists():
        # Try flat structure
        video_dir = data_dir
    
    videos = sorted(list(video_dir.glob("*.mp4")))
    if not videos:
        print(f"No videos found in {video_dir}")
        sys.exit(1)
    
    print(f"Found {len(videos)} videos")
    print(f"Extracting at {args.fps}fps, {args.size}x{args.size}")
    print(f"Output: {output_dir}")
    print()
    
    # Extract frames
    frame_dir = output_dir / "frames"
    results = {}
    for v in videos:
        name, count = extract_frames(v, frame_dir, args.fps, args.size)
        results[name] = count
    
    # Process annotations
    ann_dir = data_dir / "phase_annotations"
    if not ann_dir.exists():
        ann_dir = data_dir  # Try flat
    
    labels_dir = output_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    annotations = sorted(list(ann_dir.glob("*-phase.txt")))
    if not annotations:
        annotations = sorted(list(ann_dir.glob("*.txt")))
    
    print(f"\nFound {len(annotations)} annotation files")
    
    for ann_path in annotations:
        video_name = ann_path.stem.replace("-phase", "").replace("-tool", "")
        if video_name not in results:
            continue
        
        n_frames = results[video_name]
        if n_frames == 0:
            continue
        
        labels = create_phase_labels(ann_path, n_frames, original_fps=25, extract_fps=args.fps)
        
        label_file = labels_dir / f"{video_name}.txt"
        with open(label_file, 'w') as f:
            for label in labels:
                f.write(f"{label}\n")
        
        print(f"  {video_name}: {len(labels)} labels")
    
    # Create split file
    split_file = output_dir / "splits.txt"
    with open(split_file, 'w') as f:
        f.write("# Cholec80 standard split\n")
        f.write("# train: videos 01-40, val: 41-48, test: 49-80\n")
        for name in sorted(results.keys()):
            num = int(''.join(filter(str.isdigit, name)))
            if num <= 40:
                split = "train"
            elif num <= 48:
                split = "val"
            else:
                split = "test"
            f.write(f"{name}\t{split}\n")
    
    print(f"\nDone! Split file: {split_file}")
    print(f"Total frames: {sum(results.values())}")


if __name__ == "__main__":
    main()
