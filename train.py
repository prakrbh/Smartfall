#!/usr/bin/env python3
"""
SmartFall Training Script
=========================
End-to-end pipeline to train the SmartFall GRU fall-detection model
on the MobiFall v2.0 dataset.

Usage
-----
    # Train on Kaggle / Colab (GPU recommended)
    python train.py

    # Specify a custom data path and output directory
    python train.py --data-path /path/to/mobifall --output-dir ./checkpoints

    # Override hyperparameters
    python train.py --epochs 60 --lr 0.0005 --hidden-dim 128

Requirements
------------
    pip install torch numpy pandas scikit-learn tqdm kagglehub
"""

import argparse
import collections
import os
import time
from io import StringIO

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader, TensorDataset

from model import GRUNet

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FALL_LABELS = ["FOL", "FKL", "BSC", "SDL"]
NON_FALL_LABELS = ["STU", "STD", "WAL", "SCH", "JUM", "STN", "JOG", "CSO", "CSI"]
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Cyclic Learning Rate Scheduler (cosine)
# ---------------------------------------------------------------------------

class CyclicLR(_LRScheduler):
    """Custom cyclic learning-rate scheduler driven by an arbitrary schedule fn."""

    def __init__(self, optimizer, schedule, last_epoch=-1):
        assert callable(schedule)
        self.schedule = schedule
        super().__init__(optimizer, last_epoch)

    def get_lr(self):  # noqa: D102
        return [self.schedule(self.last_epoch, lr) for lr in self.base_lrs]


def cosine(t_max: int, eta_min: float = 0.0):
    """Return a cosine-annealing schedule function."""

    def scheduler(epoch: int, base_lr: float) -> float:
        t = epoch % t_max
        return eta_min + (base_lr - eta_min) * (1 + np.cos(np.pi * t / t_max)) / 2

    return scheduler


# ---------------------------------------------------------------------------
# Data Loading Utilities
# ---------------------------------------------------------------------------

def load_sensor_file(acc_file_path: str, gyro_file_path: str, label: int):
    """Load and resample a single accelerometer + gyroscope recording pair."""
    file_base = os.path.basename(acc_file_path)
    recording_id = "_".join(file_base.split("_")[:3])

    # --- accelerometer ---
    with open(acc_file_path, "r") as f:
        lines = f.readlines()
    data_start = lines.index("@DATA\n") + 1
    acc_df = pd.read_csv(
        StringIO("".join(lines[data_start:])),
        sep=",",
        header=None,
        names=["timestamp", "acc_x", "acc_y", "acc_z"],
        dtype={
            "timestamp": np.int64,
            "acc_x": np.float32,
            "acc_y": np.float32,
            "acc_z": np.float32,
        },
    )

    # --- gyroscope ---
    if not os.path.exists(gyro_file_path):
        return None
    with open(gyro_file_path, "r") as f:
        lines = f.readlines()
    data_start = lines.index("@DATA\n") + 1
    gyro_df = pd.read_csv(
        StringIO("".join(lines[data_start:])),
        sep=",",
        header=None,
        names=["timestamp", "gyro_x", "gyro_y", "gyro_z"],
        dtype={
            "timestamp": np.int64,
            "gyro_x": np.float32,
            "gyro_y": np.float32,
            "gyro_z": np.float32,
        },
    )
    if gyro_df.empty or gyro_df[["gyro_x", "gyro_y", "gyro_z"]].isna().all().all():
        return None

    # Deduplicate timestamps
    acc_df = acc_df.groupby("timestamp").mean().reset_index()
    gyro_df = gyro_df.groupby("timestamp").mean().reset_index()

    # Resample to 100 Hz (10 ms)
    acc_df["timestamp"] = pd.to_datetime(acc_df["timestamp"], unit="ns")
    gyro_df["timestamp"] = pd.to_datetime(gyro_df["timestamp"], unit="ns")
    acc_df = acc_df.set_index("timestamp")
    gyro_df = gyro_df.set_index("timestamp")

    start_time = max(acc_df.index.min(), gyro_df.index.min())
    end_time = min(acc_df.index.max(), gyro_df.index.max())
    time_grid = pd.date_range(start=start_time, end=end_time, freq="10ms")

    acc_df = acc_df.resample("10ms").mean().reindex(time_grid, method="nearest").ffill().bfill()
    gyro_df = gyro_df.resample("10ms").mean().reindex(time_grid, method="nearest").ffill().bfill()

    acc_df = acc_df.reset_index().rename(columns={"index": "timestamp"})
    gyro_df = gyro_df.reset_index().rename(columns={"index": "timestamp"})

    df = pd.merge(
        acc_df,
        gyro_df[["timestamp", "gyro_x", "gyro_y", "gyro_z"]],
        on="timestamp",
        how="inner",
    )
    df["label"] = label
    df["recording_id"] = recording_id
    df["timestamp"] = df["timestamp"].astype(np.int64)
    return df


def process_data_files(data_path: str) -> dict:
    """Walk ``data_path`` and load all valid accelerometer/gyroscope pairs."""
    file_pairs = []
    all_recordings: dict = {}

    for root, _, files in os.walk(data_path):
        for file in files:
            if "_acc_" in file and file.endswith(".txt"):
                acc_fp = os.path.join(root, file)
                gyro_fp = os.path.join(root, file.replace("_acc_", "_gyro_"))
                activity = file.split("_")[0]
                if activity in FALL_LABELS:
                    label = 1
                elif activity in NON_FALL_LABELS:
                    label = 0
                else:
                    continue
                if os.path.exists(gyro_fp):
                    file_pairs.append((acc_fp, gyro_fp, label))

    for acc_p, gyro_p, lbl in tqdm.tqdm(file_pairs, desc="Loading files"):
        df = load_sensor_file(acc_p, gyro_p, lbl)
        if df is not None:
            rid = df["recording_id"].iloc[0]
            all_recordings[rid] = df

    return all_recordings


def create_windows_by_recording(recordings: dict, window_size: int = 40) -> dict:
    """Create sliding windows for each recording."""
    recording_windows: dict = {}
    for rec_id, df in tqdm.tqdm(recordings.items(), desc="Creating windows"):
        if len(df) < window_size:
            continue
        cols = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
        vals = {c: df[c].values.astype(np.float32) for c in cols}
        labels = df["label"].values
        X, y = [], []
        for i in range(len(df) - window_size + 1):
            window = np.vstack([vals[c][i : i + window_size] for c in cols])
            window_label = 1 if np.any(labels[i : i + window_size] == 1) else 0
            X.append(window)
            y.append(window_label)
        if X:
            recording_windows[rec_id] = {
                "X": np.array(X, dtype=np.float32),
                "y": np.array(y, dtype=np.int8),
                "label_type": "fall" if labels[0] == 1 else "non_fall",
            }
    return recording_windows


def split_recordings(
    recording_windows: dict,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
):
    """Split recordings into train / val / test, stratified by fall vs non-fall."""
    assert np.isclose(train_ratio + val_ratio + test_ratio, 1.0)
    fall, non_fall = {}, {}
    for rid, data in recording_windows.items():
        (fall if data["label_type"] == "fall" else non_fall)[rid] = data

    def _split(d, r1, r2):
        keys = list(d.keys())
        np.random.shuffle(keys)
        n = len(keys)
        s1, s2 = int(n * r1), int(n * (r1 + r2))
        return (
            {k: d[k] for k in keys[:s1]},
            {k: d[k] for k in keys[s1:s2]},
            {k: d[k] for k in keys[s2:]},
        )

    tr_f, va_f, te_f = _split(fall, train_ratio, val_ratio)
    tr_n, va_n, te_n = _split(non_fall, train_ratio, val_ratio)

    train = {**tr_f, **tr_n}
    val = {**va_f, **va_n}
    test = {**te_f, **te_n}

    print(f"Split — Train: {len(train)}  Val: {len(val)}  Test: {len(test)}")
    return train, val, test


def combine_windows(recordings_dict: dict):
    """Stack all windows from multiple recordings into single arrays."""
    all_X = [d["X"] for d in recordings_dict.values()]
    all_y = [d["y"] for d in recordings_dict.values()]
    if not all_X:
        return np.array([]), np.array([])
    return np.vstack(all_X), np.concatenate(all_y)


def balance_classes(X: np.ndarray, y: np.ndarray):
    """Undersample majority class to balance the dataset."""
    fall_idx = np.where(y == 1)[0]
    nf_idx = np.where(y == 0)[0]
    print(f"  Before balancing: {len(fall_idx)} fall, {len(nf_idx)} non-fall")
    if len(fall_idx) < len(nf_idx):
        nf_idx = np.random.choice(nf_idx, size=len(fall_idx), replace=False)
    else:
        fall_idx = np.random.choice(fall_idx, size=len(nf_idx), replace=False)
    idx = np.concatenate([fall_idx, nf_idx])
    np.random.shuffle(idx)
    print(f"  After balancing:  {collections.Counter(y[idx])}")
    return X[idx], y[idx]


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def train(args):  # noqa: C901
    """Main training procedure."""
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # --- data ---
    data_path = args.data_path
    if data_path is None:
        import kagglehub
        data_path = kagglehub.dataset_download("kmknation/mobifall-dataset-v20")
    print(f"Data path: {data_path}")

    print("Processing data files …")
    recordings = process_data_files(data_path)
    print(f"Loaded {len(recordings)} valid recordings")

    print("Creating sliding windows …")
    rec_windows = create_windows_by_recording(recordings, window_size=args.window_size)
    print(f"Windows for {len(rec_windows)} recordings")
    del recordings

    print("Splitting recordings …")
    train_rec, val_rec, test_rec = split_recordings(rec_windows)
    del rec_windows

    print("Combining & balancing …")
    X_train, y_train = balance_classes(*combine_windows(train_rec))
    X_val, y_val = balance_classes(*combine_windows(val_rec))
    X_test, y_test = balance_classes(*combine_windows(test_rec))
    del train_rec, val_rec, test_rec

    print(f"Train: {X_train.shape}  Val: {X_val.shape}  Test: {X_test.shape}")

    # Dataloaders
    def _loader(X, y, shuffle):
        ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                           torch.tensor(y, dtype=torch.long))
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle)

    train_loader = _loader(X_train, y_train, True)
    val_loader = _loader(X_val, y_val, False)
    test_loader = _loader(X_test, y_test, False)

    # --- model ---
    input_dim = args.window_size
    model = GRUNet(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        output_dim=2,
        n_layers=args.n_layers,
        device=device,
    ).to(device)
    print(model)

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = CyclicLR(
        optimizer,
        cosine(t_max=len(train_loader) * 2, eta_min=args.lr / 10),
    )

    # --- train ---
    best_acc = 0.0
    patience, trials = args.patience, 0
    os.makedirs(args.output_dir, exist_ok=True)
    save_path = os.path.join(args.output_dir, "SmartFall_gru.pth")

    print("\n=== Training ===")
    total_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.float().to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            out = model(X_batch)
            loss = criterion(out, y_batch)
            loss.backward()
            optimizer.step()
            sched.step()
            epoch_loss = loss.item()

        # --- validation ---
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x_val, y_val_t in val_loader:
                x_val = x_val.float().to(device)
                y_val_t = y_val_t.to(device)
                preds = F.log_softmax(model(x_val), dim=1).argmax(dim=1)
                total += y_val_t.size(0)
                correct += (preds == y_val_t).sum().item()
        acc = correct / total

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}  Loss: {epoch_loss:.4f}  Val Acc: {acc:.2%}")

        if acc > best_acc:
            trials = 0
            best_acc = acc
            torch.save(model.state_dict(), save_path)
            print(f"  → Best model saved ({best_acc:.2%})")
        else:
            trials += 1
            if trials >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    elapsed = time.time() - total_start
    print(f"\nTraining finished in {elapsed:.1f}s.  Best val acc: {best_acc:.2%}")

    # --- test ---
    print("\n=== Evaluation on Test Set ===")
    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    model.eval()
    all_targets, all_preds = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.float().to(device)
            y_batch = y_batch.to(device)
            out = model(X_batch)
            pred = out.max(1)[1]
            all_targets.extend(y_batch.cpu().numpy())
            all_preds.extend(pred.cpu().numpy())

    test_acc = accuracy_score(all_targets, all_preds)
    print(f"Test Accuracy:  {test_acc:.4%}")
    print(f"Precision:      {precision_score(all_targets, all_preds):.4f}")
    print(f"Recall:         {recall_score(all_targets, all_preds):.4f}")
    print(f"F1 Score:       {f1_score(all_targets, all_preds):.4f}")
    print(f"\nConfusion Matrix:\n{confusion_matrix(all_targets, all_preds)}")
    print(f"\nClassification Report:\n{classification_report(all_targets, all_preds)}")
    print(f"\nModel saved to: {save_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Train SmartFall GRU model")
    p.add_argument("--data-path", type=str, default=None,
                    help="Path to MobiFall dataset root. If omitted, downloads via kagglehub.")
    p.add_argument("--output-dir", type=str, default=".",
                    help="Directory to save the trained model (default: current dir).")
    p.add_argument("--epochs", type=int, default=40,
                    help="Maximum number of training epochs (default: 40).")
    p.add_argument("--lr", type=float, default=1e-4,
                    help="Initial learning rate (default: 1e-4).")
    p.add_argument("--batch-size", type=int, default=32,
                    help="Training batch size (default: 32).")
    p.add_argument("--hidden-dim", type=int, default=256,
                    help="GRU hidden dimension (default: 256).")
    p.add_argument("--n-layers", type=int, default=2,
                    help="Number of stacked GRU layers (default: 2).")
    p.add_argument("--window-size", type=int, default=40,
                    help="Sliding window size in timesteps (default: 40).")
    p.add_argument("--patience", type=int, default=15,
                    help="Early stopping patience (default: 15).")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
