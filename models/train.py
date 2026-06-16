"""
train.py
--------
Train GestureNet on collected landmark data.

Usage
-----
    python train.py

Saves model weights to models/gesture_model.pth
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from models.gesture_net import GestureNet

CSV_PATH  = "data/gestures.csv"
MODEL_OUT = "models/gesture_model.pth"
EPOCHS    = 50
BATCH     = 32
LR        = 1e-3


def load_data(path: str):
    import csv
    X, y = [], []
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)              # skip header
        for row in reader:
            y.append(int(row[0]))
            X.append([float(v) for v in row[1:]])

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)
    return X, y


def train():
    if not os.path.exists(CSV_PATH):
        print(f"[train] No data found at {CSV_PATH}.")
        print("Run data/collect_data.py first.")
        return

    X, y = load_data(CSV_PATH)
    num_classes = int(y.max().item()) + 1
    print(f"[train] {len(X)} samples, {num_classes} classes")

    dataset  = TensorDataset(X, y)
    val_size = max(1, int(0.2 * len(dataset)))
    trn_size = len(dataset) - val_size
    trn_ds, val_ds = random_split(dataset, [trn_size, val_size])

    trn_dl = DataLoader(trn_ds, batch_size=BATCH, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH)

    model   = GestureNet(input_dim=63, num_classes=num_classes)
    optim   = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in trn_dl:
            optim.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optim.step()

        # Validation
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in val_dl:
                preds    = model(xb).argmax(dim=1)
                correct += (preds == yb).sum().item()
                total   += len(yb)

        val_acc = correct / total * 100
        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d}/{EPOCHS}  val_acc={val_acc:.1f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_OUT)

    print(f"\nBest val accuracy : {best_val_acc:.1f}%")
    print(f"Model saved       : {MODEL_OUT}")


if __name__ == "__main__":
    train()
