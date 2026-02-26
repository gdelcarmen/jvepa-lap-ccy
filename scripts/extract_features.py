#!/usr/bin/env python3
"""
Extract V-JEPA 2 features from preprocessed Cholec80 frames.
Produces feature vectors for each clip (16 consecutive frames).
"""
import os
import sys
import argparse
import json
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image


def load_vjepa2_model(model_size="large", device="cuda"):
    """Load V-JEPA 2 encoder from torch hub or local weights."""
    print(f"Loading V-JEPA 2 ({model_size})...")
    
    # Try loading from torch hub (Meta's official release)
    try:
        model = torch.hub.load("facebookresearch/vjepa", f"vjepa2_vit_{model_size[0]}", pretrained=True)
        model = model.to(device).eval()
        print(f"  Loaded from torch hub")
        return model
    except Exception as e:
        print(f"  torch hub failed: {e}")
    
    # Try HuggingFace
    try:
        from transformers import AutoModel
        model_name = f"facebook/vjepa-2-vit-{model_size[0]}"
        model = AutoModel.from_pretrained(model_name)
        model = model.to(device).eval()
        print(f"  Loaded from HuggingFace: {model_name}")
        return model
    except Exception as e:
        print(f"  HuggingFace failed: {e}")
    
    print("ERROR: Could not load V-JEPA 2. Install requirements:")
    print("  pip install torch torchvision transformers")
    print("  Or download weights manually from https://github.com/facebookresearch/vjepa")
    sys.exit(1)


def get_transform():
    """Standard video transform for V-JEPA 2."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),  # V-JEPA 2 uses 224x224
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def load_clip(frame_dir, start_idx, clip_length=16, transform=None):
    """Load a clip of consecutive frames."""
    frames = []
    frame_files = sorted(list(Path(frame_dir).glob("frame_*.jpg")))
    
    for i in range(start_idx, min(start_idx + clip_length, len(frame_files))):
        img = Image.open(frame_files[i]).convert("RGB")
        if transform:
            img = transform(img)
        frames.append(img)
    
    # Pad if needed
    while len(frames) < clip_length:
        frames.append(frames[-1])
    
    # Stack: (T, C, H, W)
    clip = torch.stack(frames, dim=0)
    return clip


def extract_video_features(model, video_frame_dir, clip_length=16, stride=1, 
                           transform=None, device="cuda", batch_size=8):
    """Extract features for all clips in a video."""
    frame_files = sorted(list(Path(video_frame_dir).glob("frame_*.jpg")))
    n_frames = len(frame_files)
    n_clips = max(1, n_frames - clip_length + 1)
    
    all_features = []
    
    for batch_start in range(0, n_clips, batch_size * stride):
        clips = []
        for i in range(batch_start, min(batch_start + batch_size * stride, n_clips), stride):
            clip = load_clip(video_frame_dir, i, clip_length, transform)
            clips.append(clip)
        
        if not clips:
            break
        
        # Batch: (B, T, C, H, W)
        batch = torch.stack(clips, dim=0).to(device)
        
        with torch.no_grad(), torch.cuda.amp.autocast():
            # V-JEPA 2 forward — get CLS token or mean-pooled features
            features = model(batch)
            
            # Handle different output formats
            if isinstance(features, dict):
                features = features.get("pooled", features.get("last_hidden_state", None))
                if features is not None and features.dim() == 3:
                    features = features.mean(dim=1)  # Mean pool spatial tokens
            elif features.dim() == 3:
                features = features.mean(dim=1)
        
        all_features.append(features.cpu().numpy())
    
    return np.concatenate(all_features, axis=0)


def main():
    parser = argparse.ArgumentParser(description="Extract V-JEPA 2 features from Cholec80")
    parser.add_argument("--data_dir", required=True, help="Preprocessed data directory (from preprocess_cholec80.py)")
    parser.add_argument("--output_dir", required=True, help="Output directory for features")
    parser.add_argument("--model_size", choices=["large", "huge"], default="large")
    parser.add_argument("--clip_length", type=int, default=16)
    parser.add_argument("--stride", type=int, default=1, help="Clip stride (1=overlapping, 16=non-overlapping)")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_vjepa2_model(args.model_size, device)
    transform = get_transform()
    
    # Get video list
    frame_dir = data_dir / "frames"
    videos = sorted([d for d in frame_dir.iterdir() if d.is_dir()])
    
    print(f"\nExtracting features from {len(videos)} videos")
    print(f"  Model: V-JEPA 2 ViT-{args.model_size[0].upper()}")
    print(f"  Clip length: {args.clip_length}")
    print(f"  Stride: {args.stride}")
    print(f"  Device: {device}")
    print()
    
    metadata = {}
    
    for i, video_dir in enumerate(videos):
        video_name = video_dir.name
        output_file = output_dir / f"{video_name}.npy"
        
        if output_file.exists():
            print(f"[{i+1}/{len(videos)}] Skipping {video_name} — already extracted")
            features = np.load(output_file)
            metadata[video_name] = {"n_clips": len(features), "feature_dim": features.shape[1]}
            continue
        
        print(f"[{i+1}/{len(videos)}] Processing {video_name}...")
        
        features = extract_video_features(
            model, video_dir, 
            clip_length=args.clip_length,
            stride=args.stride,
            transform=transform,
            device=device,
            batch_size=args.batch_size
        )
        
        np.save(output_file, features)
        metadata[video_name] = {"n_clips": len(features), "feature_dim": features.shape[1]}
        print(f"  → {features.shape[0]} clips, {features.shape[1]}-dim features")
        
        # Clear GPU cache
        torch.cuda.empty_cache()
    
    # Save metadata
    with open(output_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nDone! Features saved to {output_dir}")
    print(f"Total clips: {sum(m['n_clips'] for m in metadata.values())}")


if __name__ == "__main__":
    main()
