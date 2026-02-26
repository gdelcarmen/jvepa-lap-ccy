#!/usr/bin/env python3
"""
Aim 2 — Near-Future Retrieval Probe

Given a query clip at time t, retrieve the correct future clip at t+Δ from
a candidate pool using cosine similarity in V-JEPA 2 embedding space.
Tests whether the latent space encodes procedural anticipation.

Usage:
    python scripts/probe_retrieval.py \
        --study_dir /mnt/g/Research/cholec80_study \
        --delta 5 \
        --pool_size 20 \
        --output_dir results/aim2_retrieval
"""

import argparse
import json
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")


def load_study_data(study_dir: Path):
    emb_dir = study_dir / "embeddings"
    with open(study_dir / "all_clips_meta.json") as f:
        all_meta = json.load(f)
    videos = {}
    for m in all_meta:
        vid = m["video"]
        if vid not in videos:
            videos[vid] = {"meta": [], "embeddings": None, "split": m["split"]}
        videos[vid]["meta"].append(m)
    for vid_name, vdata in videos.items():
        emb_file = emb_dir / f"{vid_name}.npy"
        if emb_file.exists():
            vdata["embeddings"] = np.load(emb_file)
    return videos


def reciprocal_rank(scores: np.ndarray, true_idx: int) -> float:
    """Mean Reciprocal Rank — rank of correct item."""
    ranked = np.argsort(-scores)
    rank = np.where(ranked == true_idx)[0][0] + 1
    return 1.0 / rank


def ndcg_at_k(scores: np.ndarray, true_idx: int, k: int = 10) -> float:
    """nDCG@k — ideal DCG when correct item is rank 1."""
    ranked = np.argsort(-scores)[:k]
    if true_idx not in ranked:
        return 0.0
    rank = np.where(ranked == true_idx)[0][0] + 1
    dcg = 1.0 / np.log2(rank + 1)
    idcg = 1.0  # ideal: correct at rank 1
    return dcg / idcg


def run_retrieval(videos: dict, delta: int, pool_size: int,
                  n_queries: int, split: str = "test", seed: int = 42):
    """
    For each query clip at position i, retrieve the correct clip at i+delta
    from a pool of (pool_size - 1) random distractors + 1 correct.

    Returns dict with Top-1, Top-5, MRR, nDCG@10.
    """
    rng = np.random.RandomState(seed)
    valid_videos = {k: v for k, v in videos.items()
                    if v["split"] == split and v["embeddings"] is not None}

    all_video_embs = []
    all_video_names = []
    for vname, vdata in valid_videos.items():
        all_video_embs.append(vdata["embeddings"])
        all_video_names.append(vname)

    metrics = {"top1": [], "top5": [], "mrr": [], "ndcg10": []}
    query_count = 0

    vid_keys = list(valid_videos.keys())
    rng.shuffle(vid_keys)

    for vid_name in vid_keys:
        if query_count >= n_queries:
            break

        vdata = valid_videos[vid_name]
        emb = vdata["embeddings"]
        n_clips = len(emb)

        if n_clips < delta + pool_size:
            continue

        # Sample query positions
        max_start = n_clips - delta - 1
        query_starts = rng.choice(min(max_start, 200), size=min(50, max_start), replace=False)

        for q_idx in query_starts:
            if query_count >= n_queries:
                break

            target_idx = q_idx + delta
            query_emb = emb[q_idx:q_idx + 1]    # (1, D)
            target_emb = emb[target_idx]         # (D,)

            # Build candidate pool: 1 correct + (pool_size - 1) distractors
            # Distractors: other clips from same or different videos
            n_distractors = pool_size - 1

            # Draw distractors randomly from all test videos (avoiding query neighborhood)
            distractors = []
            while len(distractors) < n_distractors:
                src_vid = rng.choice(vid_keys)
                src_emb = valid_videos[src_vid]["embeddings"]
                src_n = len(src_emb)
                if src_n == 0:
                    continue
                src_idx = rng.randint(0, src_n)
                # Avoid near-identical clips from same video
                if src_vid == vid_name and abs(src_idx - target_idx) < 3:
                    continue
                distractors.append(src_emb[src_idx])

            candidates = np.array([target_emb] + distractors)   # (pool_size, D)
            true_idx = 0   # correct answer is always first (shuffled below)

            # Shuffle candidates
            perm = rng.permutation(pool_size)
            candidates = candidates[perm]
            true_idx_shuffled = np.where(perm == 0)[0][0]

            # Compute cosine similarities: query vs all candidates
            sims = cosine_similarity(query_emb, candidates)[0]  # (pool_size,)

            # Metrics
            ranked = np.argsort(-sims)
            top1 = float(ranked[0] == true_idx_shuffled)
            top5 = float(true_idx_shuffled in ranked[:5])
            mrr = reciprocal_rank(sims, true_idx_shuffled)
            ndcg = ndcg_at_k(sims, true_idx_shuffled, k=10)

            metrics["top1"].append(top1)
            metrics["top5"].append(top5)
            metrics["mrr"].append(mrr)
            metrics["ndcg10"].append(ndcg)
            query_count += 1

    summary = {
        "n_queries": query_count,
        "pool_size": pool_size,
        "delta": delta,
        "top1": float(np.mean(metrics["top1"])) if metrics["top1"] else 0,
        "top5": float(np.mean(metrics["top5"])) if metrics["top5"] else 0,
        "mrr": float(np.mean(metrics["mrr"])) if metrics["mrr"] else 0,
        "ndcg10": float(np.mean(metrics["ndcg10"])) if metrics["ndcg10"] else 0,
        "random_top1": 1.0 / pool_size,
        "random_top5": min(5.0 / pool_size, 1.0),
    }
    return summary, metrics


def run_delta_sweep(videos: dict, deltas: list, pool_size: int, n_queries: int):
    """Sweep across delta values to build retrieval curves."""
    all_results = {}
    print(f"\n{'='*65}")
    print("AIM 2: NEAR-FUTURE RETRIEVAL RESULTS")
    print(f"  Pool size: {pool_size} candidates (1 correct + {pool_size-1} distractors)")
    print(f"  Random baseline Top-1: {1.0/pool_size:.4f}")
    print(f"{'='*65}")
    print(f"{'Δt':<8} {'Top-1':<10} {'Top-5':<10} {'MRR':<10} {'nDCG@10':<10} {'N'}")
    print(f"{'-'*60}")

    for delta in deltas:
        summary, _ = run_retrieval(videos, delta, pool_size, n_queries)
        all_results[delta] = summary
        print(f"  {delta:<6} {summary['top1']:.4f}     {summary['top5']:.4f}     "
              f"{summary['mrr']:.4f}     {summary['ndcg10']:.4f}     {summary['n_queries']}")

    return all_results


def plot_results(all_results: dict, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    deltas = sorted(all_results.keys())

    metrics_to_plot = [("top1", "Top-1 Accuracy"), ("mrr", "Mean Reciprocal Rank"), ("ndcg10", "nDCG@10")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, (metric, label) in zip(axes, metrics_to_plot):
        vals = [all_results[d][metric] for d in deltas]
        rand_val = all_results[deltas[0]]["random_top1"] if metric == "top1" else None

        ax.plot(deltas, vals, "bo-", linewidth=2, markersize=8, label="V-JEPA 2")
        if rand_val:
            ax.axhline(rand_val, color="gray", linestyle="--", label=f"Random ({rand_val:.3f})")
        ax.set_xlabel("Temporal gap Δt (clips)")
        ax.set_ylabel(label)
        ax.set_title(f"Aim 2: Near-Future Retrieval\n{label}")
        ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "aim2_retrieval.png", dpi=150, bbox_inches="tight")
    print(f"\nFigure saved: {output_dir / 'aim2_retrieval.png'}")

    with open(output_dir / "aim2_results.json", "w") as f:
        json.dump(all_results, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study_dir", required=True)
    parser.add_argument("--deltas", nargs="+", type=int, default=[1, 2, 5, 10, 20])
    parser.add_argument("--pool_size", type=int, default=20, help="Candidate pool size (including correct)")
    parser.add_argument("--n_queries", type=int, default=5000)
    parser.add_argument("--output_dir", default="results/aim2_retrieval")
    args = parser.parse_args()

    print("=== AIM 2: NEAR-FUTURE RETRIEVAL ===")
    videos = load_study_data(Path(args.study_dir))
    print(f"Loaded {len(videos)} videos")

    all_results = run_delta_sweep(videos, args.deltas, args.pool_size, args.n_queries)
    plot_results(all_results, Path(args.output_dir))
    print(f"\nAll done! Results in {args.output_dir}/")


if __name__ == "__main__":
    main()
