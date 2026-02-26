#!/usr/bin/env python3
"""
Train linear probe classifier on frozen V-JEPA 2 features for Cholec80 phase recognition.
This is the core experiment for the ACS abstract (Aim 2).
"""
import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, jaccard_score, 
    classification_report, confusion_matrix
)


PHASE_NAMES = [
    "Preparation",
    "Calot Triangle Dissection", 
    "Clipping and Cutting",
    "Gallbladder Dissection",
    "Gallbladder Packaging",
    "Cleaning and Coagulation",
    "Gallbladder Retraction"
]


class Cholec80FeatureDataset(Dataset):
    """Dataset of pre-extracted V-JEPA 2 features + phase labels."""
    
    def __init__(self, feature_dir, label_dir, video_names, clip_length=16):
        self.features = []
        self.labels = []
        self.video_ids = []
        
        for video_name in video_names:
            feat_path = Path(feature_dir) / f"{video_name}.npy"
            label_path = Path(label_dir) / f"{video_name}.txt"
            
            if not feat_path.exists() or not label_path.exists():
                print(f"  Warning: skipping {video_name} (missing files)")
                continue
            
            feats = np.load(feat_path)
            with open(label_path) as f:
                labels = [int(l.strip()) for l in f.readlines()]
            
            # Align: each feature corresponds to a clip starting at frame i
            # The label for clip i = label at frame i (start of clip)
            n = min(len(feats), len(labels))
            
            self.features.append(feats[:n])
            self.labels.extend(labels[:n])
            self.video_ids.extend([video_name] * n)
        
        self.features = np.concatenate(self.features, axis=0)
        self.labels = np.array(self.labels)
        
        print(f"  Loaded {len(self.features)} samples from {len(video_names)} videos")
        print(f"  Feature dim: {self.features.shape[1]}")
        print(f"  Phase distribution: {dict(Counter(self.labels))}")
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.features[idx]),
            torch.LongTensor([self.labels[idx]])[0]
        )


class LinearProbe(nn.Module):
    """Simple linear classifier on frozen features."""
    def __init__(self, input_dim, num_classes=7):
        super().__init__()
        self.classifier = nn.Linear(input_dim, num_classes)
    
    def forward(self, x):
        return self.classifier(x)


def compute_class_weights(labels):
    """Inverse frequency weighting for class imbalance."""
    counts = Counter(labels)
    total = len(labels)
    weights = []
    for i in range(max(labels) + 1):
        w = total / (len(counts) * counts.get(i, 1))
        weights.append(w)
    return torch.FloatTensor(weights)


def evaluate(model, dataloader, device):
    """Evaluate model, return metrics dict."""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for features, labels in dataloader:
            features = features.to(device)
            outputs = model(features)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    acc = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    f1_weighted = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    
    # Per-phase metrics
    per_phase = {}
    for i, name in enumerate(PHASE_NAMES):
        mask = all_labels == i
        if mask.sum() > 0:
            phase_acc = (all_preds[mask] == i).mean()
            per_phase[name] = float(phase_acc)
    
    # Jaccard (IoU) per phase
    jaccard = jaccard_score(all_labels, all_preds, average=None, zero_division=0)
    jaccard_mean = jaccard.mean()
    
    return {
        "accuracy": float(acc),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "jaccard_mean": float(jaccard_mean),
        "jaccard_per_phase": {PHASE_NAMES[i]: float(j) for i, j in enumerate(jaccard)},
        "per_phase_accuracy": per_phase,
        "confusion_matrix": confusion_matrix(all_labels, all_preds).tolist(),
        "classification_report": classification_report(
            all_labels, all_preds, target_names=PHASE_NAMES, zero_division=0
        )
    }


def train(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    
    # Load splits
    splits = {}
    with open(Path(args.data_dir) / "splits.txt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            name, split = line.strip().split("\t")
            splits.setdefault(split, []).append(name)
    
    print(f"Split: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")
    
    feature_dir = Path(args.feature_dir)
    label_dir = Path(args.data_dir) / "labels"
    
    # Create datasets
    print("\nLoading training data:")
    train_dataset = Cholec80FeatureDataset(feature_dir, label_dir, splits["train"])
    print("\nLoading validation data:")
    val_dataset = Cholec80FeatureDataset(feature_dir, label_dir, splits["val"])
    print("\nLoading test data:")
    test_dataset = Cholec80FeatureDataset(feature_dir, label_dir, splits["test"])
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    
    # Model
    input_dim = train_dataset.features.shape[1]
    model = LinearProbe(input_dim, num_classes=7).to(device)
    
    # Class weights
    weights = compute_class_weights(train_dataset.labels.tolist()).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Training loop
    best_val_acc = 0
    patience_counter = 0
    results_dir = Path(args.output_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nTraining linear probe (input_dim={input_dim}, lr={args.lr})")
    print(f"Device: {device}\n")
    
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        n_batches = 0
        
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
        
        scheduler.step()
        avg_loss = total_loss / n_batches
        
        # Validate
        val_metrics = evaluate(model, val_loader, device)
        
        print(f"Epoch {epoch+1:3d}/{args.epochs} | Loss: {avg_loss:.4f} | "
              f"Val Acc: {val_metrics['accuracy']:.4f} | Val F1: {val_metrics['f1_macro']:.4f}")
        
        # Save best
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            patience_counter = 0
            torch.save(model.state_dict(), results_dir / "best_model.pt")
        else:
            patience_counter += 1
        
        if patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
    
    # Test with best model
    print(f"\nBest validation accuracy: {best_val_acc:.4f}")
    print("Evaluating on test set...")
    
    model.load_state_dict(torch.load(results_dir / "best_model.pt"))
    test_metrics = evaluate(model, test_loader, device)
    
    print(f"\n{'='*60}")
    print(f"TEST RESULTS")
    print(f"{'='*60}")
    print(f"Accuracy:     {test_metrics['accuracy']:.4f}")
    print(f"F1 (macro):   {test_metrics['f1_macro']:.4f}")
    print(f"F1 (weighted):{test_metrics['f1_weighted']:.4f}")
    print(f"Jaccard (IoU):{test_metrics['jaccard_mean']:.4f}")
    print(f"\n{test_metrics['classification_report']}")
    
    # Save results
    with open(results_dir / "test_results.json", 'w') as f:
        json.dump(test_metrics, f, indent=2)
    
    print(f"\nResults saved to {results_dir}")
    return test_metrics


def main():
    parser = argparse.ArgumentParser(description="Train linear probe on V-JEPA 2 features")
    parser.add_argument("--data_dir", required=True, help="Preprocessed data directory")
    parser.add_argument("--feature_dir", required=True, help="Extracted features directory")
    parser.add_argument("--output_dir", required=True, help="Output directory for results")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    
    train(args)


if __name__ == "__main__":
    main()
