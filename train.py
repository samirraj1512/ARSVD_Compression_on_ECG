"""Train and evaluate the uncompressed ECG classifier baseline."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model import ECGClassifier, count_parameters


class ECGBeatDataset(Dataset):
    """Dataset backed by a prepared NPZ file with signals and labels arrays."""

    def __init__(self, path: str | Path) -> None:
        with np.load(path) as data:
            signals = data["signals"].astype(np.float32)
            labels = data["labels"].astype(np.int64)
        if signals.ndim == 2:
            signals = signals[:, None, :]
        if signals.ndim != 3 or signals.shape[1] != 1:
            raise ValueError("signals must have shape (N, samples) or (N, 1, samples).")
        if len(signals) != len(labels):
            raise ValueError("signals and labels must have the same number of beats.")
        self.signals = torch.from_numpy(signals)
        self.labels = torch.from_numpy(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.signals[index], self.labels[index]


def make_synthetic_dataset(samples: int, length: int, num_classes: int, seed: int) -> Dataset:
    """Create learnable ECG-like waves strictly for an end-to-end smoke test."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, num_classes, size=samples, dtype=np.int64)
    time = np.linspace(0, 1, length, dtype=np.float32)
    signals = np.empty((samples, 1, length), dtype=np.float32)
    for index, label in enumerate(labels):
        centre = 0.25 + 0.16 * label
        width = 0.025 + 0.004 * label
        qrs = np.exp(-0.5 * ((time - centre) / width) ** 2)
        baseline = 0.12 * np.sin(2 * np.pi * (1 + label) * time)
        signals[index, 0] = qrs + baseline + rng.normal(0, 0.08, length)
    dataset = torch.utils.data.TensorDataset(torch.from_numpy(signals), torch.from_numpy(labels))
    return dataset


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    loss_sum = correct = total = 0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for signals, labels in loader:
            signals, labels = signals.to(device), labels.to(device)
            logits = model(signals)
            loss_sum += criterion(logits, labels).item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.numel()
    return loss_sum / total, correct / total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path)
    parser.add_argument("--val", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/baseline"))
    args = parser.parse_args()

    if args.synthetic:
        train_set = make_synthetic_dataset(800, 360, args.num_classes, args.seed)
        val_set = make_synthetic_dataset(200, 360, args.num_classes, args.seed + 1)
        test_set = make_synthetic_dataset(200, 360, args.num_classes, args.seed + 2)
    elif args.train and args.val and args.test:
        train_set, val_set, test_set = ECGBeatDataset(args.train), ECGBeatDataset(args.val), ECGBeatDataset(args.test)
    else:
        parser.error("Provide --synthetic or all of --train, --val, and --test.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ECGClassifier(args.num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)
    test_loader = DataLoader(test_set, batch_size=args.batch_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    best_accuracy = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for signals, labels in train_loader:
            signals, labels = signals.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(signals), labels)
            loss.backward()
            optimizer.step()
        val_loss, val_accuracy = evaluate(model, val_loader, device)
        print(f"epoch={epoch:03d} val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}")
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save({"model_state": model.state_dict(), "num_classes": args.num_classes}, args.output_dir / "best.pt")

    checkpoint = torch.load(args.output_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    test_loss, test_accuracy = evaluate(model, test_loader, device)
    summary = {
        "device": str(device),
        "parameters": count_parameters(model),
        "best_validation_accuracy": best_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
