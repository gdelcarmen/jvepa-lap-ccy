#!/usr/bin/env python3
"""
Zero-shot analysis of V-JEPA 2 features on Cholec80 (Aim 1).
- UMAP/t-SNE visualization colored by surgical phase
- K-means clustering + ARI/silhouette scores
- Nearest-neighbor classification
"""
import json
import argparse
import numpy as np
from pathlib import Path
from collections import Counter

from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    silhouette_score, adjusted_rand_score, normalized_mutual_info_score,
    accuracy_score, f1_score
)
from sklearn.preprocessing import StandardScaler

# Optional: UMAP for visualization
try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_PLT = True
except ImportError:
    HAS_PLT = False


PHASE_NAMES = [
    "Preparation", "Calot Triangle", "Clipping/Cutting",
    "GB Dissection", "GB Packaging", "Cleaning", "GB Retraction"
]

PHASE_COLORS = [
    "#e41a1c", "#377eb8", "#4daf4a", "#984ea3",
    "#ff7f00", "#a65628", "#f781bf"
]


def load_features_and_labels(feature_dir, label_dir, video_names):
    """Load features and labels for a set of videos."""
    all_feats, all_labels = [], []
    
    for name in video_names:
        feat_path = Path(feature_dir) / f"{name}.npy"
        label_path = Path(label_dir) / f"{name}.txt"
        
        if not feat_path.exists() or not label_path.exists():
            continue
        
        feats = np.load(feat_path)
        with open(label_path) as f:
            labels = [int(l.strip()) for l in f.readlines()]
        
        n = min(len(feats), len(labels))
        all_feats.append(feats[:n])
        all_labels.extend(labels[:n])
    
    return np.concatenate(all_feats), np.array(all_labels)


def clustering_analysis(features, labels, n_clusters=7):
    """K-means clustering and comparison to ground truth."""
    print("Running K-means clustering (k=7)...")
    
    scaler = StandardScaler()
    feats_scaled = scaler.fit_transform(features)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(feats_scaled)
    
    # Compare clusters to ground truth
    ari = adjusted_rand_score(labels, cluster_labels)
    nmi = normalized_mutual_info_score(labels, cluster_labels)
    silhouette = silhouette_score(feats_scaled, cluster_labels, sample_size=min(10000, len(features)))
    
    # Also compute silhouette using ground truth labels
    silhouette_gt = silhouette_score(feats_scaled, labels, sample_size=min(10000, len(features)))
    
    results = {
        "adjusted_rand_index": float(ari),
        "normalized_mutual_info": float(nmi),
        "silhouette_kmeans": float(silhouette),
        "silhouette_ground_truth": float(silhouette_gt),
    }
    
    print(f"  ARI: {ari:.4f}")
    print(f"  NMI: {nmi:.4f}")
    print(f"  Silhouette (K-means): {silhouette:.4f}")
    print(f"  Silhouette (GT labels): {silhouette_gt:.4f}")
    
    return results, cluster_labels


def knn_analysis(train_feats, train_labels, test_feats, test_labels, k_values=[1, 5, 10, 20]):
    """Nearest-neighbor classification (zero-shot style)."""
    print("\nNearest-neighbor classification:")
    
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_feats)
    test_scaled = scaler.transform(test_feats)
    
    results = {}
    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k, metric='cosine')
        knn.fit(train_scaled, train_labels)
        preds = knn.predict(test_scaled)
        
        acc = accuracy_score(test_labels, preds)
        f1 = f1_score(test_labels, preds, average='macro', zero_division=0)
        
        results[f"k={k}"] = {"accuracy": float(acc), "f1_macro": float(f1)}
        print(f"  k={k:2d}: Accuracy={acc:.4f}, F1={f1:.4f}")
    
    return results


def visualize_embeddings(features, labels, output_path, method="umap"):
    """Create 2D visualization of feature space."""
    if not HAS_PLT:
        print("  matplotlib not available, skipping visualization")
        return
    
    print(f"\nGenerating {method.upper()} visualization...")
    
    # Subsample for speed
    n = min(20000, len(features))
    idx = np.random.RandomState(42).choice(len(features), n, replace=False)
    feats_sub = features[idx]
    labels_sub = labels[idx]
    
    scaler = StandardScaler()
    feats_scaled = scaler.fit_transform(feats_sub)
    
    if method == "umap" and HAS_UMAP:
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        embedding = reducer.fit_transform(feats_scaled)
    else:
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=2, random_state=42, perplexity=30)
        embedding = reducer.fit_transform(feats_scaled)
        method = "tsne"
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    for i, (name, color) in enumerate(zip(PHASE_NAMES, PHASE_COLORS)):
        mask = labels_sub == i
        ax.scatter(embedding[mask, 0], embedding[mask, 1], 
                   c=color, label=name, s=2, alpha=0.5)
    
    ax.legend(markerscale=5, fontsize=9)
    ax.set_title(f"V-JEPA 2 Features — Cholec80 Surgical Phases ({method.upper()})")
    ax.set_xlabel(f"{method.upper()} 1")
    ax.set_ylabel(f"{method.upper()} 2")
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  Saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Zero-shot analysis of V-JEPA 2 on Cholec80")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--feature_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load splits
    splits = {}
    with open(Path(args.data_dir) / "splits.txt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            name, split = line.strip().split("\t")
            splits.setdefault(split, []).append(name)
    
    feature_dir = Path(args.feature_dir)
    label_dir = Path(args.data_dir) / "labels"
    
    # Load all data
    print("Loading features...")
    train_feats, train_labels = load_features_and_labels(feature_dir, label_dir, splits["train"])
    test_feats, test_labels = load_features_and_labels(feature_dir, label_dir, splits["test"])
    all_feats = np.concatenate([train_feats, test_feats])
    all_labels = np.concatenate([train_labels, test_labels])
    
    print(f"  Train: {len(train_feats)} samples")
    print(f"  Test: {len(test_feats)} samples")
    print(f"  Total: {len(all_feats)} samples")
    print(f"  Feature dim: {all_feats.shape[1]}")
    
    # 1. Clustering analysis
    print(f"\n{'='*50}")
    print("AIM 1a: Unsupervised Clustering")
    print(f"{'='*50}")
    cluster_results, _ = clustering_analysis(all_feats, all_labels)
    
    # 2. KNN analysis
    print(f"\n{'='*50}")
    print("AIM 1b: Nearest-Neighbor Classification")
    print(f"{'='*50}")
    knn_results = knn_analysis(train_feats, train_labels, test_feats, test_labels)
    
    # 3. Visualization
    if args.visualize:
        print(f"\n{'='*50}")
        print("AIM 1c: Embedding Visualization")
        print(f"{'='*50}")
        visualize_embeddings(all_feats, all_labels, output_dir / "embedding_viz.png")
    
    # Save all results
    results = {
        "clustering": cluster_results,
        "knn": knn_results,
        "dataset_stats": {
            "n_train": len(train_feats),
            "n_test": len(test_feats),
            "feature_dim": int(all_feats.shape[1]),
            "phase_distribution": dict(Counter(all_labels.tolist()))
        }
    }
    
    with open(output_dir / "zero_shot_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*50}")
    print("SUMMARY")
    print(f"{'='*50}")
    print(f"Clustering ARI: {cluster_results['adjusted_rand_index']:.4f}")
    print(f"Clustering NMI: {cluster_results['normalized_mutual_info']:.4f}")
    best_knn = max(knn_results.values(), key=lambda x: x['accuracy'])
    print(f"Best KNN Accuracy: {best_knn['accuracy']:.4f}")
    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()
