
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

from src.dataset import PTBXL
from src.model import Candidate1CNN
from src.preprocessing import preprocess_ecg
from src.splits import create_splits


# ============================================================
# Configuration
# ============================================================

DATA_DIR = "Data/PTB-XL"
STATS_FILE = "results/normalization_stats.npz"

MODEL_FILE = "results/baseline_best.pt"
METRICS_FILE = "results/baseline_metrics.json"

BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MAX_EPOCHS = 20

PATIENCE = 4

SEED = 42


# ============================================================
# Reproducibility
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# Device
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# Data splits
# ============================================================

train_df, val_df, test_df = create_splits(DATA_DIR)

print("\nDataset sizes:")
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))


# ============================================================
# Load training normalization statistics
# ============================================================

stats = np.load(STATS_FILE)

mean = stats["mean"]
std = stats["std"]


def transform(ecg):

    ecg = preprocess_ecg(ecg)

    ecg = (ecg - mean) / std

    return ecg.astype(np.float32)


# ============================================================
# Datasets
# ============================================================

train_dataset = PTBXL(
    train_df,
    DATA_DIR,
    transform=transform
)

val_dataset = PTBXL(
    val_df,
    DATA_DIR,
    transform=transform
)

test_dataset = PTBXL(
    test_df,
    DATA_DIR,
    transform=transform
)


# ============================================================
# DataLoaders
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# Model
# ============================================================

model = Candidate1CNN().to(device)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# Training function
# ============================================================

def train_one_epoch():

    model.train()

    total_loss = 0.0

    for ecgs, labels in train_loader:

        ecgs = ecgs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(ecgs)

        loss = criterion(logits, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


# ============================================================
# Evaluation function
# ============================================================

def evaluate(loader):

    model.eval()

    total_loss = 0.0

    all_labels = []
    all_probs = []

    with torch.no_grad():

        for ecgs, labels in loader:

            ecgs = ecgs.to(device)
            labels = labels.to(device)

            logits = model(ecgs)

            loss = criterion(logits, labels)

            probs = torch.sigmoid(logits)

            total_loss += loss.item()

            all_labels.append(
                labels.cpu().numpy()
            )

            all_probs.append(
                probs.cpu().numpy()
            )

    y_true = np.concatenate(
        all_labels,
        axis=0
    )

    y_prob = np.concatenate(
        all_probs,
        axis=0
    )

    y_pred = (
        y_prob >= 0.5
    ).astype(int)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    micro_f1 = f1_score(
        y_true,
        y_pred,
        average="micro",
        zero_division=0
    )

    try:
        macro_auc = roc_auc_score(
            y_true,
            y_prob,
            average="macro"
        )
    except ValueError:
        macro_auc = float("nan")

    return {
        "loss": total_loss / len(loader),
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "macro_auc": float(macro_auc)
    }


# ============================================================
# Training loop
# ============================================================

best_val_f1 = -1.0
best_epoch = 0
epochs_without_improvement = 0

history = []


print("\nStarting training...\n")


for epoch in range(1, MAX_EPOCHS + 1):

    train_loss = train_one_epoch()

    val_metrics = evaluate(val_loader)

    print(
        f"Epoch {epoch:02d} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_metrics['loss']:.4f} | "
        f"Val Macro-F1: {val_metrics['macro_f1']:.4f} | "
        f"Val Micro-F1: {val_metrics['micro_f1']:.4f} | "
        f"Val AUROC: {val_metrics['macro_auc']:.4f}"
    )

    history.append({
        "epoch": epoch,
        "train_loss": float(train_loss),
        "val_loss": val_metrics["loss"],
        "val_macro_f1": val_metrics["macro_f1"],
        "val_micro_f1": val_metrics["micro_f1"],
        "val_macro_auc": val_metrics["macro_auc"]
    })


    # --------------------------------------------------------
    # Save best model
    # --------------------------------------------------------

    if val_metrics["macro_f1"] > best_val_f1:

        best_val_f1 = val_metrics["macro_f1"]
        best_epoch = epoch
        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            MODEL_FILE
        )

        print("  -> Best model saved.")

    else:

        epochs_without_improvement += 1


    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------

    if epochs_without_improvement >= PATIENCE:

        print(
            f"\nEarly stopping after epoch {epoch}."
        )

        break


# ============================================================
# Load best model
# ============================================================

print(
    f"\nLoading best model from epoch {best_epoch}..."
)

model.load_state_dict(
    torch.load(
        MODEL_FILE,
        map_location=device
    )
)


# ============================================================
# Final test evaluation
# ============================================================

test_metrics = evaluate(test_loader)

print("\n==============================")
print("FINAL TEST RESULTS")
print("==============================")

print(
    f"Test Loss:    {test_metrics['loss']:.4f}"
)

print(
    f"Test Macro-F1: {test_metrics['macro_f1']:.4f}"
)

print(
    f"Test Micro-F1: {test_metrics['micro_f1']:.4f}"
)

print(
    f"Test AUROC:    {test_metrics['macro_auc']:.4f}"
)


# ============================================================
# Model statistics
# ============================================================

parameters = sum(
    p.numel()
    for p in model.parameters()
)

model_size_mb = (
    parameters * 4 / (1024 ** 2)
)


# ============================================================
# Save metrics
# ============================================================

results = {
    "best_epoch": best_epoch,
    "best_validation_macro_f1": best_val_f1,
    "test_loss": test_metrics["loss"],
    "test_macro_f1": test_metrics["macro_f1"],
    "test_micro_f1": test_metrics["micro_f1"],
    "test_macro_auc": test_metrics["macro_auc"],
    "parameters": parameters,
    "model_size_mb": model_size_mb,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "max_epochs": MAX_EPOCHS,
    "patience": PATIENCE,
    "seed": SEED,
    "history": history
}


with open(METRICS_FILE, "w") as f:

    json.dump(
        results,
        f,
        indent=4
    )


print("\nSaved:")
print(MODEL_FILE)
print(METRICS_FILE)
