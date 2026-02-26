#!/usr/bin/env python3
"""
Aim 3 — Procedural Plausibility / Constraint Violation Probe

Given 3-clip sequences, classify as plausible (real order) vs violated.
Violation types:
  (a) Order-swapped: clips in reverse temporal order within same phase
  (b) Phase-spliced: implausible phase transitions (e.g., Clipping→Dissection)

Tests whether V-JEPA 2 encodes surgical procedure constraints.

Usage:
    python scripts/probe_plausibility.py \
        --study_dir /mnt/g/Research/cholec80_study \
        --output_dir results/aim3_plausibility
"""

import argparse
import json
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# Cholec80 Phase Ordering (surgical sequence constraint)
# Phases: 0=Preparation, 1=CalotTriangleDissection, 2=ClippingCutting,
#         3=GallbladderDissection, 4=GallbladderPackaging, 5=CleaningCoagulation,
#         6=GallbladderRetraction
PHASE_NAMES = {
    0: "Preparation",
    1: "CalotTriangleDissection",
    2: "ClippingCutting",
    3: "GallbladderDissection",
    4: "GallbladderPackaging",
    5: "CleaningCoagulation",
    6: "GallbladderRetraction"
}
# Plausible phase transitions (adjacent or self)
PLAUSIBLE_TRANSITIONS = {
    (0, 0), (0, 1),
    (1, 1), (1, 2),
    (2, 2), (2, 3),
    (3, 3), (3, 4),
    (4, 4), (4, 5),
    (5, 5), (5, 6),
    (6, 6),
    # Allow going back one (partial backtracking)
    (1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5),
}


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


def triplet_feature(emb_a, emb_b, emb_c):
    """Encode triplet as feature: concat + transition deltas."""
    ab = emb_b - emb_a
    bc = emb_c - emb_b
    return np.concatenate([emb_a, emb_b, emb_c, ab, bc, ab - bc])


def build_plausibility_dataset(videos: dict, n_per_class: int,
                                split: str = "test", seed: int = 42):
    """
    Build balanced dataset: n_per_class real sequences, n_per_class violations.
    Violation types split equally between order-swapped and phase-spliced.

    Returns X, y, meta  (label=1 for plausible, 0 for violation)
    """
    rng = np.random.RandomState(seed)
    valid_videos = {k: v for k, v in videos.items()
                    if v["split"] == split and v["embeddings"] is not None}
    vid_keys = list(valid_videos.keys())

    plausible_X, plausible_meta = [], []
    swapped_X, swapped_meta = [], []
    spliced_X, spliced_meta = [], []

    max_attempts = n_per_class * 30

    # ── Plausible sequences ──────────────────────────────────────
    attempts = 0
    while len(plausible_X) < n_per_class and attempts < max_attempts:
        attempts += 1
        vid = rng.choice(vid_keys)
        vdata = valid_videos[vid]
        emb = vdata["embeddings"]
        meta = vdata["meta"]
        n = len(emb)
        if n < 5:
            continue
        a = rng.randint(0, n - 4)
        b, c = a + rng.randint(1, 3), a + rng.randint(3, 5)
        if c >= n:
            continue
        ph_a = meta[a]["phase"] if a < len(meta) else -1
        ph_b = meta[b]["phase"] if b < len(meta) else -1
        ph_c = meta[c]["phase"] if c < len(meta) else -1
        # Check plausibility
        if (ph_a, ph_b) in PLAUSIBLE_TRANSITIONS and (ph_b, ph_c) in PLAUSIBLE_TRANSITIONS:
            feat = triplet_feature(emb[a], emb[b], emb[c])
            plausible_X.append(feat)
            plausible_meta.append({"type": "plausible", "vid": vid, "phases": [ph_a, ph_b, ph_c]})

    # ── Order-swapped violations ─────────────────────────────────
    attempts = 0
    n_swapped = n_per_class // 2
    while len(swapped_X) < n_swapped and attempts < max_attempts:
        attempts += 1
        vid = rng.choice(vid_keys)
        vdata = valid_videos[vid]
        emb = vdata["embeddings"]
        meta = vdata["meta"]
        n = len(emb)
        if n < 5:
            continue
        a = rng.randint(0, n - 4)
        b, c = a + rng.randint(1, 3), a + rng.randint(3, 5)
        if c >= n:
            continue
        # Reversed: present as c, b, a (temporal reversal)
        feat = triplet_feature(emb[c], emb[b], emb[a])
        ph_a = meta[a]["phase"] if a < len(meta) else -1
        ph_c = meta[c]["phase"] if c < len(meta) else -1
        swapped_X.append(feat)
        swapped_meta.append({"type": "order_swapped", "vid": vid, "phases": [ph_c, meta[b]["phase"] if b < len(meta) else -1, ph_a]})

    # ── Phase-spliced violations ─────────────────────────────────
    attempts = 0
    n_spliced = n_per_class - n_swapped
    # Find implausible transitions (skip >2 phases)
    implausible = [(p1, p2) for p1 in range(7) for p2 in range(7)
                   if abs(p1 - p2) > 2 and (p1, p2) not in PLAUSIBLE_TRANSITIONS]

    video_clips_by_phase = {}
    for vid in vid_keys:
        vdata = valid_videos[vid]
        for i, m in enumerate(vdata["meta"]):
            ph = m["phase"]
            if ph >= 0:
                if ph not in video_clips_by_phase:
                    video_clips_by_phase[ph] = []
                video_clips_by_phase[ph].append((vid, i))

    while len(spliced_X) < n_spliced and attempts < max_attempts:
        attempts += 1
        # Pick an implausible transition
        if not implausible:
            break
        p1, p2 = implausible[rng.randint(0, len(implausible))]

        if p1 not in video_clips_by_phase or p2 not in video_clips_by_phase:
            continue

        # Get clips from phase p1 and p2
        src1 = video_clips_by_phase[p1]
        src2 = video_clips_by_phase[p2]
        if len(src1) < 2 or len(src2) < 1:
            continue

        # Build: [clip_from_p1, clip_from_p1, clip_from_p2]  — splice into p2
        a_ref = src1[rng.randint(0, len(src1))]
        b_ref = src1[rng.randint(0, len(src1))]
        c_ref = src2[rng.randint(0, len(src2))]

        emb_a = valid_videos[a_ref[0]]["embeddings"][a_ref[1]]
        emb_b = valid_videos[b_ref[0]]["embeddings"][b_ref[1]]
        emb_c = valid_videos[c_ref[0]]["embeddings"][c_ref[1]]

        feat = triplet_feature(emb_a, emb_b, emb_c)
        spliced_X.append(feat)
        spliced_meta.append({"type": "phase_spliced", "phases": [p1, p1, p2]})

    # Combine
    X = np.array(plausible_X + swapped_X + spliced_X)
    y = np.array([1] * len(plausible_X) + [0] * len(swapped_X) + [0] * len(spliced_X))
    meta_out = plausible_meta + swapped_meta + spliced_meta

    print(f"  {split}: {len(plausible_X)} plausible, {len(swapped_X)} swapped, {len(spliced_X)} spliced")
    return X, y, meta_out


def run_plausibility_probe(videos: dict, n_per_class: int):
    print(f"\n{'='*65}")
    print("AIM 3: PROCEDURAL PLAUSIBILITY / CONSTRAINT VIOLATION")
    print(f"{'='*65}")

    print("Building training set...")
    X_train, y_train, _ = build_plausibility_dataset(videos, n_per_class, split="train")
    print("Building test set...")
    X_test, y_test, meta_test = build_plausibility_dataset(videos, n_per_class, split="test")

    if len(X_train) == 0 or len(X_test) == 0:
        print("ERROR: No data generated. Check splits and annotations.")
        return {}

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    results = {}
    models = {
        "Logistic Regression (L2)": LogisticRegression(max_iter=1000, C=0.1),
        "SVM (RBF)": SVC(kernel="rbf", C=1.0, probability=True),
    }

    print(f"\n{'Model':<30} {'Accuracy':<12} {'AUROC':<12} {'AUPRC':<12}")
    print(f"{'-'*68}")

    for name, clf in models.items():
        clf.fit(X_train_s, y_train)
        preds = clf.predict(X_test_s)
        proba = clf.predict_proba(X_test_s)[:, 1]
        acc = accuracy_score(y_test, preds)
        auc = roc_auc_score(y_test, proba)
        ap = average_precision_score(y_test, proba)
        print(f"  {name:<28} {acc:.4f}       {auc:.4f}       {ap:.4f}")
        results[name] = {"accuracy": float(acc), "auroc": float(auc), "auprc": float(ap)}

    # Breakdown by violation type
    print(f"\n--- Breakdown by violation type ---")
    type_map = {m.get("type", "unknown"): i for i, m in enumerate(meta_test)}

    by_type = {}
    for m in meta_test:
        t = m.get("type", "unknown")
        if t not in by_type:
            by_type[t] = []
        by_type[t].append(1)

    best_clf_name = "Logistic Regression (L2)"
    best_clf = models[best_clf_name]
    preds_full = best_clf.predict(X_test_s)

    type_indices = {}
    for i, m in enumerate(meta_test):
        t = m.get("type", "unknown")
        if t not in type_indices:
            type_indices[t] = []
        type_indices[t].append(i)

    for vtype, indices in type_indices.items():
        idx = np.array(indices)
        y_sub = y_test[idx]
        p_sub = preds_full[idx]
        acc_sub = accuracy_score(y_sub, p_sub)
        n = len(idx)
        print(f"  {vtype:<30} acc={acc_sub:.4f} (n={n})")
        results[f"breakdown_{vtype}"] = {"accuracy": float(acc_sub), "n": n}

    # Baselines
    print(f"\n--- Baselines ---")
    rand_acc = 0.5
    print(f"  Random: 0.5000  |  All-plausible: {y_test.mean():.4f}")
    results["random_baseline"] = 0.5
    results["majority_baseline"] = float(max(y_test.mean(), 1 - y_test.mean()))

    return results


def plot_results(results: dict, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    # Simple bar chart
    models = [k for k in results if k not in ("random_baseline", "majority_baseline")
              and not k.startswith("breakdown_")]
    aucs = [results[m]["auroc"] for m in models if "auroc" in results[m]]
    accs = [results[m]["accuracy"] for m in models if "accuracy" in results[m]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    x = np.arange(len(models))
    ax1.bar(x, accs, color=["royalblue", "coral"])
    ax1.axhline(0.5, color="gray", linestyle="--", label="Random")
    ax1.set_xticks(x); ax1.set_xticklabels(models, rotation=15, ha="right")
    ax1.set_ylabel("Accuracy"); ax1.set_title("Aim 3: Plausibility — Accuracy")
    ax1.set_ylim(0, 1.05); ax1.legend(); ax1.grid(True, alpha=0.3, axis="y")

    ax2.bar(x, aucs, color=["royalblue", "coral"])
    ax2.axhline(0.5, color="gray", linestyle="--", label="Random AUROC")
    ax2.set_xticks(x); ax2.set_xticklabels(models, rotation=15, ha="right")
    ax2.set_ylabel("AUROC"); ax2.set_title("Aim 3: Plausibility — AUROC")
    ax2.set_ylim(0, 1.05); ax2.legend(); ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_dir / "aim3_plausibility.png", dpi=150, bbox_inches="tight")
    print(f"\nFigure saved: {output_dir / 'aim3_plausibility.png'}")

    with open(output_dir / "aim3_results.json", "w") as f:
        json.dump(results, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study_dir", required=True)
    parser.add_argument("--n_per_class", type=int, default=3000,
                        help="Sequences per class (plausible/violation)")
    parser.add_argument("--output_dir", default="results/aim3_plausibility")
    args = parser.parse_args()

    print("=== AIM 3: PROCEDURAL PLAUSIBILITY ===")
    videos = load_study_data(Path(args.study_dir))
    print(f"Loaded {len(videos)} videos")

    results = run_plausibility_probe(videos, args.n_per_class)
    plot_results(results, Path(args.output_dir))
    print(f"\nAll done! Results in {args.output_dir}/")


if __name__ == "__main__":
    main()
