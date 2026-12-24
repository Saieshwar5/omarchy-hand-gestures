"""Train the Lean Final Omarchy Hand Gesture Models (11 Rock-Solid Gestures):
  1) static_pose_v4.onnx    — 0.2s Instant Static Pose MLP (11 classes: neutral + 10 core static poses)
  2) dynamic_motion_v4.onnx — 1.0s Deliberate Shutdown Net (2 classes: neutral + 01_shutdown)
"""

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
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(8)

# 14 Static classes: neutral + 13 core ultra-reliable static poses (with Screenshot camera frame!)
STATIC_SPECS = [
    ("00_neutral", "00_neutral"),
    ("03_lock", "03_lock"),
    ("06_play_pause", "06_play_pause"),
    ("07_mute", "07_mute"),
    ("08_vol_up", "08_vol_up"),
    ("09_vol_down", "09_vol_down"),
    ("10_bri_up", "10_bri_up"),
    ("11_bri_down", "11_bri_down"),
    ("18_open_agent", "18_open_agent"),
    ("19_transcript", "19_transcript"),
    ("20_enter_submit", "20_enter_submit"),
    ("21_point_left", "21_point_left"),
    ("22_point_right", "22_point_right"),
    ("25_screenshot", "25_screenshot"),
]

# Deliberate Dynamic Brain: neutral (including all static poses as hard negatives) + Shutdown
DYNAMIC_SPECS = [
    ("00_neutral", "00_neutral"),
    ("01_shutdown", "01_shutdown"),
]

DYNAMIC_HARD_NEG_FOLDERS = [
    "03_lock", "06_play_pause", "07_mute",
    "08_vol_up", "09_vol_down", "10_bri_up", "11_bri_down",
    "18_open_agent", "19_transcript", "20_enter_submit",
    "21_point_left", "22_point_right", "25_screenshot",
]


def extract_static_131(arr: np.ndarray) -> np.ndarray:
    return np.concatenate([arr[..., :126], arr[..., 132:137]], axis=-1).astype(np.float32)


def resample_30(arr: np.ndarray, T: int = 30) -> np.ndarray:
    if arr.shape[0] > T:
        idx = np.linspace(0, arr.shape[0] - 1, T).astype(int)
        return arr[idx].astype(np.float32)
    if arr.shape[0] < T:
        pad = np.repeat(arr[:1], T - arr.shape[0], axis=0)
        return np.concatenate([pad, arr], axis=0).astype(np.float32)
    return arr.astype(np.float32)


# Classes safe to mirror horizontally (Left <-> Right hand + flip X) to double both-hand accuracy!
MIRROR_SAFE_CIDS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13}  # all except 11 (21_point_left) & 12 (22_point_right)


def augment_static_frame(vec: np.ndarray, cid: int) -> np.ndarray:
    v = vec.copy()
    # Horizontal mirror (swap Left 0:63 <-> Right 63:126, flip x -> -x, swap presence flags)
    if cid in MIRROR_SAFE_CIDS and random.random() < 0.50:
        left = v[:63].reshape(21, 3).copy()
        right = v[63:126].reshape(21, 3).copy()
        left[:, 0] *= -1.0
        right[:, 0] *= -1.0
        v[:63] = right.reshape(63)
        v[63:126] = left.reshape(63)
        v[126] *= -1.0  # inter_hand dx flips sign (and L<->R swap)
        v[127] *= -1.0
        v[128] *= -1.0
        v[129], v[130] = v[130], v[129]
    if random.random() < 0.65:
        ang = math.radians(random.uniform(-12, 12))
        ca, sa = math.cos(ang), math.sin(ang)
        for off in (0, 63):
            h = v[off : off + 63].reshape(21, 3)
            x_, y_ = h[:, 0].copy(), h[:, 1].copy()
            h[:, 0] = ca * x_ - sa * y_
            h[:, 1] = sa * x_ + ca * y_
            v[off : off + 63] = h.reshape(63)
    if random.random() < 0.70:
        v[:129] *= random.uniform(0.88, 1.12)
    if random.random() < 0.70:
        mask = (np.abs(v[:129]) > 1e-6).astype(np.float32)
        v[:129] += np.random.normal(0, 0.016, size=129).astype(np.float32) * mask
    return v


class StaticFrameDataset(Dataset):
    def __init__(self, X, y, train=False):
        self.X, self.y, self.train = X, y, train

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        v = self.X[i]
        cid = int(self.y[i])
        if self.train:
            v = augment_static_frame(v, cid)
        return torch.from_numpy(v), torch.tensor(cid, dtype=torch.long)


class StaticPoseMLP(nn.Module):
    def __init__(self, in_dim=131, num_classes=11):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(160, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def train_static_brain():
    print("\n================ BRAIN 1: LEAN 0.2s STATIC POSE MLP (11 CLASSES) ================")
    clip_X, clip_y = [], []
    for cid, (cname, folder) in enumerate(STATIC_SPECS):
        files = sorted((DATA_DIR / folder).glob("*.npy"))
        for f in files:
            clip_X.append(np.load(f).astype(np.float32))
            clip_y.append(cid)
        print(f"  {cid:2d}: {cname:16s} <- {len(files):3d} clips")

    clip_y = np.array(clip_y, dtype=np.int64)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_clips, va_clips = next(sss.split(np.zeros(len(clip_y)), clip_y))

    def clips_to_frames(indices):
        fx, fy = [], []
        for idx in indices:
            arr = clip_X[idx]
            cid = clip_y[idx]
            has_hand = (arr[:, 135] > 0.5) | (arr[:, 136] > 0.5)
            sel = arr if cid == 0 else arr[has_hand]
            if len(sel) < 3:
                continue
            fx.append(extract_static_131(sel))
            fy.append(np.full(len(sel), cid, dtype=np.int64))
        return np.concatenate(fx, axis=0), np.concatenate(fy, axis=0)

    X_tr, y_tr = clips_to_frames(tr_clips)
    X_va, y_va = clips_to_frames(va_clips)
    print(f"Static frames: train={len(y_tr):,}, val={len(y_va):,}")

    counts = np.bincount(y_tr, minlength=len(STATIC_SPECS))
    sw = np.array([1.0 / max(counts[c], 1) for c in y_tr], dtype=np.float64)
    sw[y_tr == 0] *= 1.8
    sampler = WeightedRandomSampler(sw, num_samples=12000, replacement=True)

    tr_loader = DataLoader(StaticFrameDataset(X_tr, y_tr, train=True), batch_size=128, sampler=sampler)
    va_loader = DataLoader(StaticFrameDataset(X_va, y_va, train=False), batch_size=256, shuffle=False)

    model = StaticPoseMLP(in_dim=131, num_classes=len(STATIC_SPECS))
    w = torch.ones(len(STATIC_SPECS))
    w[0] = 1.6
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.03)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    epochs = 28
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_acc, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()
        sched.step()

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for xb, yb in va_loader:
                preds.extend(model(xb).argmax(dim=-1).tolist())
                trues.extend(yb.tolist())
        acc = sum(p == t for p, t in zip(preds, trues)) / len(trues)
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, epochs):
            print(f"  Static Ep {ep:2d}/{epochs} | frame_val_acc={acc*100:.2f}% | best={best_acc*100:.2f}%", flush=True)

    model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in va_loader:
            preds.extend(model(xb).argmax(dim=-1).tolist())
            trues.extend(yb.tolist())
    print(classification_report(trues, preds, target_names=[s[0] for s in STATIC_SPECS], digits=4))

    out_path = MODELS_DIR / "static_pose_v4.onnx"
    dummy = torch.randn(1, 131, dtype=torch.float32)
    torch.onnx.export(model, dummy, str(out_path), input_names=["frame"], output_names=["logits"], opset_version=17, dynamo=False)
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    diff = float(np.max(np.abs(sess.run(None, {"frame": dummy.numpy()})[0] - model(dummy).detach().numpy())))
    print(f"Exported Static Brain: {out_path} ({out_path.stat().st_size/1024:.1f} KB) | max_diff={diff:.6f}")


def augment_seq(seq: np.ndarray) -> np.ndarray:
    s = seq.copy()
    T = s.shape[0]
    if random.random() < 0.75:
        rate = random.uniform(0.80, 1.20)
        nl = max(12, int(round(T * rate)))
        s2 = s[np.linspace(0, T - 1, nl).astype(int)]
        s = s2[np.linspace(0, nl - 1, T).astype(int)]
    if random.random() < 0.60:
        sh = random.randint(-5, 5)
        if sh > 0:
            s = np.concatenate([np.repeat(s[:1], sh, axis=0), s[:-sh]], axis=0)
        elif sh < 0:
            s = np.concatenate([s[-sh:], np.repeat(s[-1:], -sh, axis=0)], axis=0)
    if random.random() < 0.75:
        s[:, :135] *= random.uniform(0.90, 1.10)
    if random.random() < 0.75:
        mask = (np.abs(s[:, :135]) > 1e-6).astype(np.float32)
        s[:, :135] += np.random.normal(0, 0.016, size=(T, 135)).astype(np.float32) * mask
    return s


class SeqDataset(Dataset):
    def __init__(self, X, y, train=False):
        self.X, self.y, self.train = X, y, train

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        s = self.X[i]
        if self.train:
            s = augment_seq(s)
        return torch.from_numpy(s), torch.tensor(self.y[i], dtype=torch.long)


class DynamicMotionNet(nn.Module):
    def __init__(self, in_dim=137, num_classes=2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.gru = nn.GRU(64, 48, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(96 * 3, 64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.gru(h)
        pooled = torch.cat([out.mean(dim=1), out.max(dim=1).values, out[:, -1, :]], dim=-1)
        return self.head(pooled)


def train_dynamic_brain():
    print("\n================ BRAIN 2: DELIBERATE 1.0s SHUTDOWN NET (2 CLASSES) ================")
    X_list, y_list = [], []
    for cid, (cname, folder) in enumerate(DYNAMIC_SPECS):
        files = sorted((DATA_DIR / folder).glob("*.npy"))
        for f in files:
            X_list.append(resample_30(np.load(f)))
            y_list.append(cid)
        print(f"  {cid}: {cname:14s} <- {len(files):3d} clips")

    hn = 0
    for folder in DYNAMIC_HARD_NEG_FOLDERS:
        for f in sorted((DATA_DIR / folder).glob("*.npy")):
            X_list.append(resample_30(np.load(f)))
            y_list.append(0)
            hn += 1
    print(f"  + {hn} static pose clips added to 00_neutral as hard negatives")

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.int64)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, va_idx = next(sss.split(X, y))

    y_tr = y[tr_idx]
    counts = np.bincount(y_tr, minlength=2)
    sw = np.array([1.0 / max(counts[c], 1) for c in y_tr], dtype=np.float64)
    sw[y_tr == 0] *= 1.5
    sampler = WeightedRandomSampler(sw, num_samples=len(y_tr) * 3, replacement=True)

    tr_loader = DataLoader(SeqDataset(X[tr_idx], y_tr, train=True), batch_size=32, sampler=sampler)
    va_loader = DataLoader(SeqDataset(X[va_idx], y[va_idx], train=False), batch_size=64, shuffle=False)

    model = DynamicMotionNet(in_dim=137, num_classes=2)
    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.5, 1.0]), label_smoothing=0.03)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    epochs = 35
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_acc, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()
        sched.step()

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for xb, yb in va_loader:
                preds.extend(model(xb).argmax(dim=-1).tolist())
                trues.extend(yb.tolist())
        acc = sum(p == t for p, t in zip(preds, trues)) / len(trues)
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep in (1, 15, epochs):
            print(f"  Dynamic Ep {ep:2d}/{epochs} | val_acc={acc*100:.2f}% | best={best_acc*100:.2f}%", flush=True)

    model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in va_loader:
            preds.extend(model(xb).argmax(dim=-1).tolist())
            trues.extend(yb.tolist())
    print(classification_report(trues, preds, target_names=[s[0] for s in DYNAMIC_SPECS], digits=4))
    cm = confusion_matrix(trues, preds)
    print(f"Shutdown Neutral FPs: {int(cm[0, 1])} / {int(cm[0].sum())}")

    out_path = MODELS_DIR / "dynamic_motion_v4.onnx"
    dummy = torch.randn(1, 30, 137, dtype=torch.float32)
    torch.onnx.export(model, dummy, str(out_path), input_names=["seq"], output_names=["logits"], opset_version=17, dynamo=False)
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    diff = float(np.max(np.abs(sess.run(None, {"seq": dummy.numpy()})[0] - model(dummy).detach().numpy())))
    print(f"Exported Dynamic Brain: {out_path} ({out_path.stat().st_size/1024:.1f} KB) | max_diff={diff:.6f}")


if __name__ == "__main__":
    train_static_brain()
    train_dynamic_brain()
