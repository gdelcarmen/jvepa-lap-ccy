#!/usr/bin/env python3
"""
Aim 1 — Temporal Directionality Probe

Given two clips from the same surgical case, predict which occurs later.
Tests whether V-JEPA 2 embeddings encode procedural progression.

Usage:
    python scripts/probe_temporal_order.py \
        --study_dir /mnt/g/Research/cholec80_study \
        --delta_bins 1 2 5 10 20 \
        --n_pairs 50000 \
        --output_dir results/aim1_temporal_order
"""

import argparse
import json
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")


def load_study_data(study_dir: Path):
    """Load all embeddings + metadata from study dataset."""
    emb_dir = study_dir / "embeddings"
    with open(study_dir / "all_clips_meta.json") as f:
        all_meta = json.load(f)

    # Group by video
    videos = {}
    for m in all_meta:
        vid = m["video"]
        if vid not in videos:
            videos[vid] = {"meta": [], "embeddings": None, "split": m["split"]}
        videos[vid]["meta"].append(m)

    # Load embeddings
    for vid_name, vdata in videos.items():
        emb_file = emb_dir / f"{vid_name}.npy"
        if emb_file.exists():
            vdata["embeddings"] = np.load(emb_file)
        else:
            print(f"WARNING: No embeddings for {vid_name}")

    return videos


def build_pairs(videos: dict, delta_min: int, delta_max: int,
                n_pairs: int, split: str = "test", seed: int = 42):
    """
    Sample clip pairs from the same video with temporal gap in [delta_min, delta_max] clips.
    Returns (features, labels) where features = diff or concat of embeddings.
    label=1 if clip_b is later than clip_a.
    """
    rng = np.random.RandomState(seed)
    pairs_X = []
    pairs_y = []
    pairs_meta = []

    valid_videos = {k: v for k, v in videos.items()
                    if v["split"] == split and v["embeddings"] is not None}

    attempts = 0
    while len(pairs_X) < n_pairs and attempts < n_pairs * 20:
        attempts += 1
        # Pick random video
        vid_name = rng.choice(list(valid_videos.keys()))
        vdata = valid_videos[vid_name]
        emb = vdata["embeddings"]
        meta = vdata["meta"]
        n_clips = len(emb)

        if n_clips < delta_min + 1:
            continue

        # Sample delta
        delta = rng.randint(delta_min, min(delta_max + 1, n_clips))
        # Sample clip_a
        a_idx = rng.randint(0, n_clips - delta)
        b_idx = a_idx + delta

        emb_a = emb[a_idx]
        emb_b = emb[b_idx]

        # Randomly flip to balance classes
        if rng.rand() < 0.5:
            feature = np.concatenate([emb_a, emb_b, emb_a - emb_b])
            label = 1  # b is later
        else:
            feature = np.concatenate([emb_b, emb_a, emb_b - emb_a])
            label = 0  # second presented is actually earlier

        pairs_X.append(feature)
        pairs_y.append(label)
        pairs_meta.append({
            "video": vid_name,
            "a_idx": a_idx,
            "b_idx": b_idx,
            "delta": delta,
            "a_phase": meta[a_idx]["phase"] if a_idx < len(meta) else -1,
            "b_phase": meta[b_idx]["phase"] if b_idx < len(meta) else -1,
        })

    return np.array(pairs_X), np.array(pairs_y), pairs_meta


def run_delta_sweep(videos: dict, delta_bins: list, n_pairs: int):
    """
    Run temporal order probe across different Δt values.
    Returns results dict.
    """
    results = {}

    # Build train pairs from train split
    X_train_all, y_train_all = [], []
    for dmin, dmax in [(1, 3), (3, 10), (10, 50)]:
        X, y, _ = build_pairs(videos, dmin, dmax, n_pairs // 3, split="train")
        if len(X) > 0:
            X_train_all.append(X)
            y_train_all.append(y)

    if not X_train_all:
        print("ERROR: No training pairs found. Check study_dir and splits.")
        return {}

    X_train = np.concatenate(X_train_all)
    y_train = np.concatenate(y_train_all)

    # Cosine similarity baseline (no training)
    # Feature is [emb_a, emb_b, diff] — can use diff norm as proxy
    print(f"\n{'='*60}")
    print("TEMPORAL DIRECTIONALITY RESULTS")
    print(f"{'='*60}")
    print(f"{'Δt (clips)':<15} {'Accuracy':<12} {'AUROC':<12} {'N pairs':<10}")
    print(f"{'-'*50}")

    for delta in delta_bins:
        # Cosine similarity between embeddings as ordering signal
        X_test, y_test, _ = build_pairs(videos, delta, delta, n_pairs, split="test")
        if len(X_test) == 0:
            print(f"  Δt={delta}: no pairs found")
            continue
        D = X_train.shape[1] // 3  # embedding dim

        # Simple cosine probe: logistic regression on difference vector
        scaler = StandardScaler()
        diff_train = X_train[:, 2*D:]  # diff component
        diff_test = X_test[:, 2*D:]

        # Also train logistic regression
        clf = LogisticRegression(max_iter=500, C=0.1)
        clf.fit(scaler.fit_transform(diff_train), y_train)

        preds = clf.predict(scaler.transform(diff_test))
        proba = clf.predict_proba(scaler.transform(diff_test))[:, 1]
        acc = accuracy_score(y_test, preds)
        auc = roc_auc_score(y_test, proba)

        print(f"  Δt={delta:<10} {acc:.4f}       {auc:.4f}       {len(X_test)}")
        results[delta] = {"accuracy": float(acc), "auroc": float(auc), "n_pairs": len(X_test)}

    # Baselines
    print(f"\n--- Baselines ---")
    X_test_all, y_test_all, _ = build_pairs(videos, 1, 50, n_pairs, split="test")
    if len(X_test_all) > 0:
        rand_acc = 0.5  # random
        print(f"  Random baseline:         0.5000       0.5000")

        # Shuffled embeddings baseline
        X_shuffled = X_test_all.copy()
        np.random.shuffle(X_shuffled)
        D = X_shuffled.shape[1] // 3
        diff_shuf = X_shuffled[:, 2*D:]
        scaler2 = StandardScaler()
        clf2 = LogisticRegression(max_iter=200)
        clf2.fit(scaler2.fit_transform(X_train[:, 2*D:]), y_train)
        shuf_proba = clf2.predict_proba(scaler2.transform(diff_shuf))[:, 1]
        shuf_auc = roc_auc_score(y_test_all, shuf_proba)
        shuf_acc = accuracy_score(y_test_all, clf2.predict(scaler2.transform(diff_shuf)))
        print(f"  Shuffled embeddings:     {shuf_acc:.4f}       {shuf_auc:.4f}")

    return results


def plot_results(results: dict, output_dir: Path):
    """Plot accuracy and AUROC vs delta."""
    output_dir.mkdir(parents=True, exist_ok=True)
    deltas = sorted(results.keys())
    accs = [results[d]["accuracy"] for d in deltas]
    aucs = [results[d]["auroc"] for d in deltas]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(deltas, accs, "bo-", linewidth=2, markersize=8, label="V-JEPA 2")
    ax1.axhline(0.5, color="gray", linestyle="--", label="Random")
    ax1.set_xlabel("Temporal gap Δt (clips)")
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Aim 1: Temporal Directionality — Accuracy")
    ax1.legend(); ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0.4, 1.0)

    ax2.plot(deltas, aucs, "ro-", linewidth=2, markersize=8, label="V-JEPA 2")
    ax2.axhline(0.5, color="gray", linestyle="--", label="Random")
    ax2.set_xlabel("Temporal gap Δt (clips)")
    ax2.set_ylabel("AUROC")
    ax2.set_title("Aim 1: Temporal Directionality — AUROC")
    ax2.legend(); ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0.4, 1.0)

    plt.tight_layout()
    plt.savefig(output_dir / "aim1_temporal_order.png", dpi=150, bbox_inches="tight")
    print(f"\nFigure saved: {output_dir / 'aim1_temporal_order.png'}")

    import json
    with open(output_dir / "aim1_results.json", "w") as f:
        json.dump(results, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study_dir", required=True)
    parser.add_argument("--delta_bins", nargs="+", type=int, default=[1, 2, 5, 10, 20, 50])
    parser.add_argument("--n_pairs", type=int, default=20000)
    parser.add_argument("--output_dir", default="results/aim1_temporal_order")
    args = parser.parse_args()

    print("=== AIM 1: TEMPORAL DIRECTIONALITY ===")
    print(f"Study dir: {args.study_dir}")
    print(f"Delta bins: {args.delta_bins}")
    print(f"N pairs: {args.n_pairs}")

    videos = load_study_data(Path(args.study_dir))
    print(f"Loaded {len(videos)} videos")
    split_counts = {}
    for v in videos.values():
        split_counts[v["split"]] = split_counts.get(v["split"], 0) + 1
    print(f"  {split_counts}")

    results = run_delta_sweep(videos, args.delta_bins, args.n_pairs)
    plot_results(results, Path(args.output_dir))

    print(f"\nAll done! Results in {args.output_dir}/")


if __name__ == "__main__":
    main()
