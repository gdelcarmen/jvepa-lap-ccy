#!/usr/bin/env python3
"""
Verify V-JEPA 2 API: confirm exactly what get_vision_features() returns,
what the processor expects, and validate against our saved embeddings.
"""
import torch
import numpy as np
import cv2
import warnings
warnings.filterwarnings("ignore")

from transformers import AutoVideoProcessor, AutoModel

HF_REPO = "facebook/vjepa2-vitl-fpc64-256"
print(f"Loading V-JEPA 2 from cache ({HF_REPO})...")
processor = AutoVideoProcessor.from_pretrained(HF_REPO)
model = AutoModel.from_pretrained(HF_REPO, dtype=torch.float16).cuda().eval()
print(f"  Model class: {type(model).__name__}")

# ── Load one real clip from video01 ──────────────────────────────────────────
VIDEO = "/mnt/g/Research/cholec80/videos/video01.mp4"
cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
# 5-second clip starting at frame 0
clip_len = int(5 * fps)
indices = np.linspace(0, clip_len - 1, 64, dtype=int)
frames = []
for idx in indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ret, frame = cap.read()
    if ret:
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
cap.release()
print(f"\n  Clip: {len(frames)} frames from video01.mp4 (0-5s)")
print(f"  Frame shape: {frames[0].shape}  (H, W, C) — OpenCV output")

# ── Convert: (T, H, W, C) → (T, C, H, W) ────────────────────────────────────
frames_np = np.stack(frames)             # (64, H, W, 3)
frames_tensor = torch.from_numpy(frames_np).permute(0, 3, 1, 2)  # (64, 3, H, W)
print(f"\n  Input to processor: {frames_tensor.shape}  (T, C, H, W)")
print(f"  Input dtype: {frames_tensor.dtype}  (uint8, 0-255)")

# ── Run through official processor ───────────────────────────────────────────
video_input = processor(frames_tensor, return_tensors="pt").to("cuda")
print(f"\n  Processor output keys: {list(video_input.keys())}")
pv = video_input["pixel_values_videos"]
print(f"  pixel_values_videos shape: {pv.shape}")
print(f"    → (batch=1, frames=64, channels=3, H=?, W=?)")
print(f"  pixel_values_videos dtype: {pv.dtype}")

# ── Run model — inspect raw output ───────────────────────────────────────────
print("\n--- Model forward pass ---")
with torch.no_grad():
    raw_output = model(**video_input)
    features = model.get_vision_features(**video_input)

print(f"  model(**video_input) type: {type(raw_output).__name__}")
if hasattr(raw_output, "last_hidden_state"):
    lhs = raw_output.last_hidden_state
    print(f"  last_hidden_state shape: {lhs.shape}")
    print(f"    → (batch, sequence_tokens, hidden_dim)")
    print(f"    → {lhs.shape[1]} tokens × {lhs.shape[2]}-dim")

print(f"\n  get_vision_features() shape: {features.shape}")
print(f"  get_vision_features() dtype: {features.dtype}")
print(f"  → This is what build_study_dataset.py saves as embeddings.")

# ── What does get_vision_features() do internally? ───────────────────────────
# Check if it's just mean-pooling the last_hidden_state
if hasattr(raw_output, "last_hidden_state") and features.shape[-1] == raw_output.last_hidden_state.shape[-1]:
    mean_pooled = raw_output.last_hidden_state.mean(dim=1).float()
    feat_float = features.float()
    close = torch.allclose(mean_pooled, feat_float, atol=1e-2)
    print(f"\n  Is get_vision_features() == mean_pool(last_hidden_state)? {close}")
    if close:
        print("  ✅ CONFIRMED: mean-pooling over all sequence tokens")
    else:
        # Check if it's just the first token (CLS)
        cls_tok = raw_output.last_hidden_state[:, 0, :].float()
        close_cls = torch.allclose(cls_tok, feat_float, atol=1e-2)
        print(f"  Is it CLS token (position 0)? {close_cls}")
        if close_cls:
            print("  ✅ CONFIRMED: CLS token at position 0")
        else:
            print("  ⚠️  Unknown pooling — investigate further")

# ── Validate against saved embeddings ────────────────────────────────────────
print("\n--- Validating against quick test saved embeddings ---")
saved_path = "/mnt/g/Research/cholec80_study_test/embeddings/video01.npy"
saved = np.load(saved_path)
print(f"  Saved shape: {saved.shape}  (N_clips × embedding_dim)")
print(f"  Live shape:  {features.float().cpu().numpy().shape}")
live_emb = features.float().cpu().numpy()[0]  # first (and only) clip in this batch
match = np.allclose(live_emb, saved[0], atol=1e-2)
cosine = np.dot(live_emb, saved[0]) / (np.linalg.norm(live_emb) * np.linalg.norm(saved[0]))
print(f"  Cosine similarity (live vs saved clip 0): {cosine:.6f}")
print(f"  Close match (atol=1e-2): {match}")
if cosine > 0.999:
    print("  ✅ Live embedding matches saved — pipeline is deterministic and correct")
else:
    print("  ⚠️  Embeddings differ — could be FP16 rounding or different clip boundaries")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("API VERIFICATION SUMMARY")
print("=" * 55)
print(f"  Model:            V-JEPA 2 ViT-L ({type(model).__name__})")
print(f"  Embedding dim:    {features.shape[-1]}")
print(f"  Input format:     (T=64, C=3, H, W) tensor → processor → cuda")
print(f"  Output function:  model.get_vision_features() — official HF API")
print(f"  Deterministic:    cosine={cosine:.4f} (live vs saved)")
print("=" * 55)
