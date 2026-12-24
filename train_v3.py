"""Train the 19-class V3 Pure-ML Omarchy Gesture Classifier and export to ONNX."""

import math
import random
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset_v3.npz"
ONNX_PATH = ROOT / "models" / "gesture_model_v3.onnx"

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(8)


def augment_clip(seq: np.ndarray) -> np.ndarray:
    s = seq.copy()
    T = s.shape[0]
    # 1. Speed jitter (0.78x - 1.22x)
    if random.random() < 0.75:
        rate = random.uniform(0.78, 1.22)
        new_len = max(12, int(round(T * rate)))
        idx = np.linspace(0, T - 1, new_len).astype(int)
        s2 = s[idx]
        idx2 = np.linspace(0, new_len - 1, T).astype(int)
        s = s2[idx2]
    # 2. Temporal shift (+/- 5 frames)
    if random.random() < 0.65:
        shift = random.randint(-5, 5)
        if shift > 0:
            s = np.concatenate([np.repeat(s[:1], shift, axis=0), s[:-shift]], axis=0)
        elif shift < 0:
            s = np.concatenate([s[-shift:], np.repeat(s[-1:], -shift, axis=0)], axis=0)
    # 3. 2D roll rotation (+/- 12 deg)
    if random.random() < 0.60:
        ang = math.radians(random.uniform(-12, 12))
        ca, sa = math.cos(ang), math.sin(ang)
        for off in (0, 63):
            hand = s[:, off : off + 63].reshape(T, 21, 3)
            x_, y_ = hand[:, :, 0].copy(), hand[:, :, 1].copy()
            hand[:, :, 0] = ca * x_ - sa * y_
            hand[:, :, 1] = sa * x_ + ca * y_
            s[:, off : off + 63] = hand.reshape(T, 63)
    # 4. Scale & Gaussian noise (sitting -> standing generalization)
    if random.random() < 0.75:
        s[:, :135] *= random.uniform(0.90, 1.10)
    if random.random() < 0.75:
        noise = np.random.normal(0, 0.018, size=(T, 135)).astype(np.float32)
        mask = (np.abs(s[:, :135]) > 1e-6).astype(np.float32)
        s[:, :135] += noise * mask
    return s


class GestureDataset(Dataset):
    def __init__(self, X_arr, y_arr, train=False):
        self.X = X_arr
        self.y = y_arr
        self.train = train

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        seq = self.X[idx]
        if self.train:
            seq = augment_clip(seq)
        return torch.from_numpy(seq.astype(np.float32)), torch.tensor(self.y[idx], dtype=torch.long)


class GestureNetV3(nn.Module):
    def __init__(self, in_dim=137, num_classes=19):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, 96, kernel_size=3, padding=1),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Conv1d(96, 96, kernel_size=3, padding=1),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.gru = nn.GRU(96, 64, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(128 * 3, 96),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(96, num_classes),
        )

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.gru(h)
        pooled = torch.cat([out.mean(dim=1), out.max(dim=1).values, out[:, -1, :]], dim=-1)
        return self.head(pooled)


def main():
    d = np.load(DATA_PATH, allow_pickle=True)
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int64)
    classes = [str(c) for c in d["classes"]]
    print(f"Loaded {DATA_PATH.name}: X={X.shape}, y={y.shape}, classes={len(classes)}")

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, val_idx = next(sss.split(X, y))

    y_tr = y[train_idx]
    counts = np.bincount(y_tr, minlength=len(classes))
    sample_w = np.array([1.0 / max(counts[c], 1) for c in y_tr], dtype=np.float64)
    sample_w[y_tr == 0] *= 1.5
    sampler = WeightedRandomSampler(sample_w, num_samples=len(y_tr) * 5, replacement=True)

    train_loader = DataLoader(GestureDataset(X[train_idx], y_tr, train=True), batch_size=32, sampler=sampler)
    val_loader = DataLoader(GestureDataset(X[val_idx], y[val_idx], train=False), batch_size=64, shuffle=False)

    model = GestureNetV3(in_dim=X.shape[2], num_classes=len(classes))
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    weights = torch.ones(len(classes))
    weights[0] = 1.35
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.04)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    epochs = 65
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                preds.extend(model(xb).argmax(dim=-1).tolist())
                trues.extend(yb.tolist())
        acc = sum(p == t for p, t in zip(preds, trues)) / len(trues)
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep in (1, 10, 25, 45, 65):
            print(f"Epoch {ep:2d}/{epochs} | val_acc={acc*100:.2f}% | best={best_acc*100:.2f}%", flush=True)

    model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            preds.extend(model(xb).argmax(dim=-1).tolist())
            trues.extend(yb.tolist())

    print("\n=== V3 VALIDATION REPORT (19 CLASSES) ===")
    print(classification_report(trues, preds, target_names=classes, digits=4))
    cm = confusion_matrix(trues, preds)
    print("Neutral false positives (row 0, cols 1..18):", int(cm[0, 1:].sum()))

    # Export ONNX
    dummy = torch.randn(1, X.shape[1], X.shape[2], dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(ONNX_PATH),
        input_names=["seq"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    max_diff = float(np.max(np.abs(sess.run(None, {"seq": dummy.numpy()})[0] - model(dummy).detach().numpy())))
    sz_kb = ONNX_PATH.stat().st_size / 1024
    print(f"\nExported & Verified: {ONNX_PATH} ({sz_kb:.1f} KB) | max_diff={max_diff:.6f}")

    # Check max neutral false-positive probabilities across all neutral clips
    def sm(v):
        e = np.exp(v - np.max(v))
        return e / np.sum(e)

    max_fp = np.zeros(len(classes))
    for i in range(len(y)):
        if y[i] == 0:
            p = sm(sess.run(None, {"seq": X[i : i + 1]})[0][0])
            max_fp = np.maximum(max_fp, p)
    print("\nMax 00_neutral probability on each action class:")
    for c, v in zip(classes[1:], max_fp[1:]):
        print(f"  {c:16s}: {v:.4f}")


if __name__ == "__main__":
    main()
