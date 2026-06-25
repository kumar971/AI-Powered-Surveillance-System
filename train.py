"""
train.py — Train the behaviour recognition LSTM model.

Features:
  - Class-weighted loss to handle imbalanced data
  - Early stopping to prevent overfitting
  - Learning rate scheduling
  - Per-class accuracy reporting
  - Confusion matrix
  - Saves best model based on validation F1

Usage:
  python train.py --dataset data/dataset/balanced_dataset.npz
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from model import BehaviourLSTM


def compute_class_weights(labels: np.ndarray) -> torch.Tensor:
    """Compute inverse-frequency class weights."""
    counts = Counter(labels.tolist())
    total = len(labels)
    weights = []
    for i in range(C.NUM_CLASSES):
        c = counts.get(i, 1)
        weights.append(total / (C.NUM_CLASSES * c))
    w = torch.tensor(weights, dtype=torch.float32)
    # Clip extreme weights
    w = w.clamp(0.5, 5.0)
    return w


def train(dataset_path: str, output_model: str = None):
    """Full training pipeline."""
    if output_model is None:
        output_model = C.TRAINED_MODEL

    os.makedirs(os.path.dirname(output_model), exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────
    print(f"[Train] Loading dataset from {dataset_path}")
    data = np.load(dataset_path)
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val   = data["X_val"]
    y_val   = data["y_val"]

    print(f"[Train] Train: {X_train.shape} | Val: {X_val.shape}")
    print(f"[Train] Features per frame: {X_train.shape[-1]}")

    # Class distribution
    train_counts = Counter(y_train.tolist())
    for idx, label in enumerate(C.BEHAVIOURS):
        print(f"  {label}: train={train_counts.get(idx, 0)}")

    # ── Device ────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Using device: {device}")

    # ── DataLoaders ───────────────────────────────────────────────────
    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    val_ds = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=C.TRAIN_BATCH,
                              shuffle=True, drop_last=True, num_workers=0)
    val_loader   = DataLoader(val_ds, batch_size=C.TRAIN_BATCH,
                              shuffle=False, num_workers=0)

    # ── Model ─────────────────────────────────────────────────────────
    model = BehaviourLSTM(
        input_size=X_train.shape[-1],
        hidden_size=C.LSTM_HIDDEN,
        num_layers=C.LSTM_LAYERS,
        num_classes=C.NUM_CLASSES,
        dropout=C.LSTM_DROPOUT,
        bidirectional=C.LSTM_BIDIRECT,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[Train] Model parameters: {total_params:,}")

    # ── Loss with class weights ───────────────────────────────────────
    weights = compute_class_weights(y_train).to(device)
    print(f"[Train] Class weights: {weights.cpu().numpy().round(2)}")
    criterion = nn.CrossEntropyLoss(weight=weights)

    # ── Optimizer + Scheduler ─────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=C.TRAIN_LR,
        weight_decay=C.TRAIN_WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=C.TRAIN_EPOCHS, eta_min=1e-6
    )

    # ── Training loop ─────────────────────────────────────────────────
    best_val_f1 = 0.0
    patience_counter = 0

    for epoch in range(1, C.TRAIN_EPOCHS + 1):
        # Train
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item() * len(y_batch)
            preds = logits.argmax(dim=-1)
            train_correct += (preds == y_batch).sum().item()
            train_total += len(y_batch)

        scheduler.step()
        train_loss /= train_total
        train_acc = train_correct / train_total

        # Validate
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                val_loss += loss.item() * len(y_batch)
                preds = logits.argmax(dim=-1)
                val_correct += (preds == y_batch).sum().item()
                val_total += len(y_batch)
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(y_batch.cpu().tolist())

        val_loss /= max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)

        # Compute macro F1
        val_f1 = _macro_f1(all_labels, all_preds, C.NUM_CLASSES)

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:3d}/{C.TRAIN_EPOCHS} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.3f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.3f} F1: {val_f1:.3f} | "
              f"LR: {lr_now:.2e}")

        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), output_model)
            print(f"  ✓ Saved best model (F1={val_f1:.3f})")
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= C.TRAIN_PATIENCE:
            print(f"\n[Train] Early stopping at epoch {epoch}")
            break

    # ── Final evaluation ──────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Best validation F1: {best_val_f1:.4f}")
    print(f"Model saved to: {output_model}")

    # Load best and report per-class
    model.load_state_dict(torch.load(output_model, map_location=device, weights_only=True))
    model.eval()

    all_preds = []
    all_labels = []
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            logits = model(X_batch.to(device))
            all_preds.extend(logits.argmax(dim=-1).cpu().tolist())
            all_labels.extend(y_batch.tolist())

    print(f"\nPer-class accuracy:")
    for idx, label in enumerate(C.BEHAVIOURS):
        mask = [i for i, l in enumerate(all_labels) if l == idx]
        if mask:
            correct = sum(1 for i in mask if all_preds[i] == idx)
            print(f"  {label:12s}: {correct}/{len(mask)} = {correct/len(mask):.3f}")
        else:
            print(f"  {label:12s}: no samples")

    # Confusion matrix
    print(f"\nConfusion Matrix:")
    cm = np.zeros((C.NUM_CLASSES, C.NUM_CLASSES), dtype=int)
    for t, p in zip(all_labels, all_preds):
        cm[t][p] += 1
    header = "            " + " ".join(f"{l[:6]:>6s}" for l in C.BEHAVIOURS)
    print(header)
    for i, label in enumerate(C.BEHAVIOURS):
        row = f"{label:12s}" + " ".join(f"{cm[i][j]:>6d}" for j in range(C.NUM_CLASSES))
        print(row)


def _macro_f1(labels, preds, num_classes):
    """Compute macro F1 score."""
    f1s = []
    for c in range(num_classes):
        tp = sum(1 for t, p in zip(labels, preds) if t == c and p == c)
        fp = sum(1 for t, p in zip(labels, preds) if t != c and p == c)
        fn = sum(1 for t, p in zip(labels, preds) if t == c and p != c)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        f1s.append(f1)
    return np.mean(f1s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Behaviour LSTM")
    parser.add_argument("--dataset", type=str,
                        default=os.path.join(C.DATASET_DIR, "balanced_dataset.npz"))
    parser.add_argument("--output", type=str, default=C.TRAINED_MODEL)
    args = parser.parse_args()
    train(args.dataset, args.output)
