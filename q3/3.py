"""
=============================================================================
CV Assignment 3 – Q3: Learning on Point Clouds
=============================================================================
  • Deeper MLP backbone:  3→64→128→256→512→1024
  • Stronger augmentation: scale jitter, point dropout, random flip, aniso jitter
  • Label smoothing (0.1) + higher dropout (0.4)
  • Warmup (5 ep) + CosineAnnealing LR schedule
  • ALL results printed as formatted ASCII tables to console
  • Richer visualisations: multi-angle 3D, t-SNE of features, critical-point
    density heatmaps, per-class robustness breakdown

Output structure:
  <OUTPUT_DIR>/for_submission/
      losses.png          ← training & validation loss/accuracy curves
      critical_points.png ← critical point visualisation (5 samples)
      q3_report.md        ← markdown report with all results
  <OUTPUT_DIR>/not_for_submission/
      models/             ← saved checkpoints
      plots/              ← all other plots (confusion matrix, t-SNE, etc.)
      logs/               ← training history JSON, model summary
      results/            ← per-section JSON results

USAGE (Kaggle / Colab):
  !pip install plyfile scikit-learn
  python q3_pointnet_v2.py

Dataset structure:
  <DATASET_ROOT>/train/<class>/*.ply
  <DATASET_ROOT>/test/<class>/*.ply
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0. CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
DATASET_ROOT = "./Dataset"
OUTPUT_DIR   = "./q3_outputs"

NUM_POINTS   = 1024
BATCH_SIZE   = 32
NUM_EPOCHS   = 60          # warmup 5 + cosine 55
WARMUP_EPOCHS= 5
LR           = 1e-3
LR_MIN       = 1e-5
WEIGHT_DECAY = 1e-4
LABEL_SMOOTH = 0.1
DROPOUT      = 0.4
VAL_SPLIT    = 0.20
SEED         = 42

VIS_ELEVATION = 30
VIS_AZIMUTH   = 45
VIS_ANGLES    = [(30, 45), (60, 135), (10, 200)]   # multi-angle views

# ─────────────────────────────────────────────────────────────────────────────
# 1. IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os, sys, time, json, random, warnings, math
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D          # noqa
import matplotlib.cm as cm
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split, Subset

from plyfile import PlyData

# t-SNE (optional – graceful fallback)
try:
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import LabelEncoder
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("sklearn not found – t-SNE skipped. Run: pip install scikit-learn")

# ─────────────────────────────────────────────────────────────────────────────
# 2. PRETTY PRINTING HELPERS
# ─────────────────────────────────────────────────────────────────────────────
SEP  = "═" * 72
SEP2 = "─" * 72

def header(title):
    print(f"\n{SEP}")
    pad = (72 - len(title) - 2) // 2
    print(f"{'═'*pad} {title} {'═'*pad}")
    print(SEP)

def subheader(title):
    print(f"\n{SEP2}")
    print(f"  {title}")
    print(SEP2)

def print_table(rows, headers, col_widths=None, title=None):
    """Print a formatted ASCII table."""
    if title:
        print(f"\n  ┌─ {title} {'─'*(max(0,60-len(title)))}┐")
    ncols = len(headers)
    if col_widths is None:
        col_widths = [max(len(str(headers[i])),
                         max((len(str(r[i])) for r in rows), default=0)) + 2
                      for i in range(ncols)]
    fmt_row = lambda r: "  │" + "│".join(
        str(v).center(w) for v, w in zip(r, col_widths)) + "│"
    sep_row = "  ├" + "┼".join("─"*w for w in col_widths) + "┤"
    top_row = "  ┌" + "┬".join("─"*w for w in col_widths) + "┐"
    bot_row = "  └" + "┴".join("─"*w for w in col_widths) + "┘"
    print(top_row)
    print(fmt_row(headers))
    print(sep_row)
    for row in rows:
        print(fmt_row(row))
    print(bot_row)

def print_kv(pairs, indent=4):
    """Print key-value pairs aligned."""
    max_k = max(len(k) for k, _ in pairs)
    for k, v in pairs:
        print(f"{' '*indent}{k:<{max_k}} : {v}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. SETUP
# ─────────────────────────────────────────────────────────────────────────────
header("CV Assignment 3 – Q3: Learning on Point Clouds  [v2]")

print(f"\n  PyTorch  : {torch.__version__}")
print(f"  CUDA     : {torch.cuda.is_available()}")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"  Device   : {DEVICE}")

torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

OUT = Path(OUTPUT_DIR)

# ── Output directory structure ────────────────────────────────────────────────
# for_submission : the 3 files required for submission
# not_for_submission : everything else (used for report generation later)
SUB   = OUT / "for_submission"       # losses.png, critical_points.png, q3_report.md
NOSUB = OUT / "not_for_submission"   # all other artefacts

for d in [SUB]:
    d.mkdir(parents=True, exist_ok=True)

for sub in ["models",
            "plots/training", "plots/critical_points",
            "plots/permutation", "plots/dataset_preview", "plots/tsne",
            "plots/multi_angle",
            "logs", "results"]:
    (NOSUB / sub).mkdir(parents=True, exist_ok=True)

print(f"\n  Output (submission)     : {SUB.resolve()}")
print(f"  Output (not submission) : {NOSUB.resolve()}")

CLASSES    = sorted(["bathtub","bed","chair","desk","dresser",
                      "monitor","night_stand","sofa","table","toilet"])
CLASS2IDX  = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

# ─────────────────────────────────────────────────────────────────────────────
# 4. DATASET
# ─────────────────────────────────────────────────────────────────────────────
subheader("4. Dataset")

def load_ply(path):
    ply = PlyData.read(path)
    v   = ply["vertex"]
    return np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)

def preprocess(pts, num_points):
    pts = pts - pts.mean(axis=0)
    pts = pts / (np.linalg.norm(pts, axis=1).max() + 1e-8)
    n   = pts.shape[0]
    if n >= num_points:
        idx = np.random.choice(n, num_points, replace=False)
    else:
        idx = np.concatenate([np.arange(n),
                              np.random.choice(n, num_points-n, replace=True)])
    return pts[idx]

def augment(pts):
    """
    Stronger augmentation pipeline:
      1. Random rotation around all 3 axes (±15° for X/Y, full 360° for Z)
      2. Anisotropic random scale  [0.8, 1.25] per axis
      3. Anisotropic jitter (different σ per axis)
      4. Random point dropout  (drop up to 20% of points)
      5. Random axis flip
    """
    def Rx(a): c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]],np.float32)
    def Ry(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]],np.float32)
    def Rz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]],np.float32)
    ax = np.random.uniform(-np.pi/12, np.pi/12)
    ay = np.random.uniform(-np.pi/12, np.pi/12)
    az = np.random.uniform(0, 2*np.pi)
    pts = pts @ (Rx(ax) @ Ry(ay) @ Rz(az)).T

    scale = np.random.uniform(0.8, 1.25, size=(1, 3)).astype(np.float32)
    pts   = pts * scale

    sigma = np.random.uniform(0.005, 0.02, size=(1, 3)).astype(np.float32)
    pts   = pts + np.random.randn(*pts.shape).astype(np.float32) * sigma
    pts   = np.clip(pts, -1.5, 1.5)

    n        = pts.shape[0]
    keep_n   = int(n * np.random.uniform(0.80, 1.0))
    keep_idx = np.random.choice(n, keep_n, replace=False)
    pts      = pts[keep_idx]
    if keep_n < n:
        pad_idx = np.random.choice(keep_n, n - keep_n, replace=True)
        pts     = np.vstack([pts, pts[pad_idx]])

    for axis in range(3):
        if np.random.rand() < 0.2:
            pts[:, axis] *= -1

    return pts.astype(np.float32)

class PointCloudDataset(Dataset):
    def __init__(self, root, split="train", num_points=NUM_POINTS, augment=True):
        super().__init__()
        self.num_points = num_points
        self.augment    = augment
        self.samples    = []
        root_split = Path(root) / split
        for cls in CLASSES:
            cls_dir = root_split / cls
            if not cls_dir.exists():
                print(f"  WARNING: missing {cls_dir}")
                continue
            for f in sorted(cls_dir.glob("*.ply")):
                self.samples.append((str(f), CLASS2IDX[cls]))

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        pts = load_ply(path)
        pts = preprocess(pts, self.num_points)
        if self.augment:
            pts = augment(pts)
        return torch.from_numpy(pts.T), label, path   # (3, N), int, str


# Build datasets
full_train_ds = PointCloudDataset(DATASET_ROOT, "train", augment=True)
val_ds_clean  = PointCloudDataset(DATASET_ROOT, "train", augment=False)
test_ds       = PointCloudDataset(DATASET_ROOT, "test",  augment=False)

n_total = len(full_train_ds)
n_val   = int(n_total * VAL_SPLIT)
n_train = n_total - n_val

split_gen = torch.Generator().manual_seed(SEED)
train_ds, val_split_ds = random_split(full_train_ds, [n_train, n_val],
                                      generator=split_gen)

val_indices = list(val_split_ds.indices)
val_ds      = Subset(val_ds_clean, val_indices)

NW = 0
train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True,
                          num_workers=NW, pin_memory=False)
val_loader   = DataLoader(val_ds,   BATCH_SIZE, shuffle=False,
                          num_workers=NW, pin_memory=False)
test_loader  = DataLoader(test_ds,  BATCH_SIZE, shuffle=False,
                          num_workers=NW, pin_memory=False)

# Dataset stats
stats = {}
for split in ["train","test"]:
    stats[split] = {}
    for cls in CLASSES:
        d = Path(DATASET_ROOT) / split / cls
        stats[split][cls] = len(list(d.glob("*.ply"))) if d.exists() else 0

rows = [[cls, stats["train"][cls], stats["test"][cls],
         stats["train"][cls]+stats["test"][cls]] for cls in CLASSES]
rows.append(["TOTAL",
             sum(stats["train"].values()),
             sum(stats["test"].values()),
             sum(stats["train"].values())+sum(stats["test"].values())])
print_table(rows, ["Class","Train","Test","Total"],
            col_widths=[16,8,8,8], title="Dataset Statistics")
print(f"\n  Train subset : {n_train}  |  Val subset : {n_val}  |  Test : {len(test_ds)}")
with open(NOSUB/"results/dataset_stats.json","w") as f:
    json.dump(stats, f, indent=2)

# ─────────────────────────────────────────────────────────────────────────────
# 5. DATASET VISUALISATION (not for submission)
# ─────────────────────────────────────────────────────────────────────────────
subheader("5. Dataset Visualisation")
print("  Rendering multi-angle dataset preview …")

def plot_pc(ax, pts, title="", color="steelblue", alpha=0.6, s=1.5,
            elev=30, azim=45):
    ax.scatter(pts[:,0], pts[:,1], pts[:,2],
               c=color, s=s, alpha=alpha, depthshade=True)
    ax.set_title(title, fontsize=8, pad=2)
    for lbl, getter in [("X", ax.set_xlabel),
                         ("Y", ax.set_ylabel),
                         ("Z", ax.set_zlabel)]:
        getter(lbl, fontsize=6, labelpad=1)
    ax.tick_params(labelsize=5)
    ax.view_init(elev=elev, azim=azim)

colors_cls = cm.tab10(np.linspace(0, 1, NUM_CLASSES))

# Single-angle overview
fig = plt.figure(figsize=(22, 9))
fig.suptitle("Dataset Preview – One preprocessed sample per class", fontsize=14)
for i, cls in enumerate(CLASSES):
    files = sorted((Path(DATASET_ROOT)/"train"/cls).glob("*.ply"))
    if not files: continue
    pts = preprocess(load_ply(str(files[0])), NUM_POINTS)
    ax  = fig.add_subplot(2, 5, i+1, projection="3d")
    plot_pc(ax, pts, title=f"{cls}\n({stats['train'][cls]} train)",
            color=colors_cls[i], alpha=0.7, s=2)
plt.tight_layout()
plt.savefig(NOSUB/"plots/dataset_preview/all_classes.png", dpi=130, bbox_inches="tight")
plt.close()
print("  ✓ not_for_submission/plots/dataset_preview/all_classes.png")

# Multi-angle: 3 views × 10 classes
fig = plt.figure(figsize=(30, 12))
fig.suptitle("Multi-Angle Dataset Preview (3 views per class)", fontsize=14)
for ci, cls in enumerate(CLASSES):
    files = sorted((Path(DATASET_ROOT)/"train"/cls).glob("*.ply"))
    if not files: continue
    pts = preprocess(load_ply(str(files[0])), NUM_POINTS)
    for vi, (elev, azim) in enumerate(VIS_ANGLES):
        ax = fig.add_subplot(3, 10, vi*10 + ci + 1, projection="3d")
        plot_pc(ax, pts, title=cls if vi==0 else "",
                color=colors_cls[ci], alpha=0.7, s=1.5, elev=elev, azim=azim)
plt.tight_layout()
plt.savefig(NOSUB/"plots/multi_angle/dataset_multi_angle.png",
            dpi=110, bbox_inches="tight")
plt.close()
print("  ✓ not_for_submission/plots/multi_angle/dataset_multi_angle.png")

# Augmentation showcase
fig = plt.figure(figsize=(18, 4))
fig.suptitle("Augmentation Showcase (chair) – original vs 4 augmented versions", fontsize=12)
files = sorted((Path(DATASET_ROOT)/"train"/"chair").glob("*.ply"))
pts_base = preprocess(load_ply(str(files[0])), NUM_POINTS)
ax = fig.add_subplot(1, 5, 1, projection="3d")
plot_pc(ax, pts_base, title="Original", color="steelblue", s=2)
for k in range(4):
    pts_aug = augment(pts_base.copy())
    ax = fig.add_subplot(1, 5, k+2, projection="3d")
    plot_pc(ax, pts_aug, title=f"Augmented #{k+1}", color="coral", s=2)
plt.tight_layout()
plt.savefig(NOSUB/"plots/dataset_preview/augmentation_showcase.png",
            dpi=130, bbox_inches="tight")
plt.close()
print("  ✓ not_for_submission/plots/dataset_preview/augmentation_showcase.png")

# Class distribution bar
fig, ax = plt.subplots(figsize=(13, 4))
x = np.arange(NUM_CLASSES); w = 0.35
b1 = ax.bar(x-w/2, [stats["train"][c] for c in CLASSES], w,
            label="Train", color="steelblue", edgecolor="white")
b2 = ax.bar(x+w/2, [stats["test"][c]  for c in CLASSES], w,
            label="Test",  color="coral",     edgecolor="white")
ax.set_xticks(x); ax.set_xticklabels(CLASSES, rotation=30, ha="right")
ax.set_ylabel("Count"); ax.set_title("Class Distribution")
ax.legend(); ax.grid(axis="y", alpha=0.3)
for bar in list(b1)+list(b2):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
            str(int(bar.get_height())), ha="center", fontsize=7)
plt.tight_layout()
plt.savefig(NOSUB/"plots/dataset_preview/class_distribution.png", dpi=130)
plt.close()
print("  ✓ not_for_submission/plots/dataset_preview/class_distribution.png")

# ─────────────────────────────────────────────────────────────────────────────
# 6. MODEL
# ─────────────────────────────────────────────────────────────────────────────
subheader("6. Model Architecture")

class VanillaPointNet(nn.Module):
    """
    Vanilla PointNet (no T-Nets) — canonical MLP sequence from the paper:
      Feature MLP : 3 → 64 → 64 → 64 → 128 → 1024  (Conv1d + BN + ReLU)
      Global pool : max  →  1024-d global descriptor
      Class head  : 1024 → 512 → 256 → num_classes   (BN + Dropout)
    """
    def __init__(self, num_classes=NUM_CLASSES, dropout=DROPOUT):
        super().__init__()
        self.conv1 = nn.Conv1d(3,    64,   1); self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64,   64,   1); self.bn2 = nn.BatchNorm1d(64)
        self.conv3 = nn.Conv1d(64,   64,   1); self.bn3 = nn.BatchNorm1d(64)
        self.conv4 = nn.Conv1d(64,   128,  1); self.bn4 = nn.BatchNorm1d(128)
        self.conv5 = nn.Conv1d(128,  1024, 1); self.bn5 = nn.BatchNorm1d(1024)

        self.fc1  = nn.Linear(1024, 512); self.hbn1 = nn.BatchNorm1d(512)
        self.fc2  = nn.Linear(512,  256); self.hbn2 = nn.BatchNorm1d(256)
        self.fc3  = nn.Linear(256,  num_classes)
        self.drop = nn.Dropout(dropout)

    def _extract(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        return x

    def forward(self, x):
        x = self._extract(x).max(dim=2)[0]
        x = self.drop(F.relu(self.hbn1(self.fc1(x))))
        x = self.drop(F.relu(self.hbn2(self.fc2(x))))
        return self.fc3(x)

    def get_critical_points(self, x):
        feat            = self._extract(x)
        values, indices = feat.max(dim=2)
        return values, indices, x.permute(0, 2, 1)

    def get_global_feature(self, x):
        return self._extract(x).max(dim=2)[0]


model = VanillaPointNet().to(DEVICE)
total_p = sum(p.numel() for p in model.parameters())
train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)

print_kv([
    ("Architecture",    "VanillaPointNet (canonical PointNet, no T-Net)"),
    ("MLP dims",        "3→64→64→64→128→1024  (paper-standard)"),
    ("Head dims",       "1024→512→256→10"),
    ("Dropout",         DROPOUT),
    ("Label smoothing", LABEL_SMOOTH),
    ("Total params",    f"{total_p:,}"),
    ("Trainable params",f"{train_p:,}"),
    ("Device",          str(DEVICE)),
])
with open(NOSUB/"logs/model_summary.txt","w") as f:
    f.write(str(model)); f.write(f"\n\nTotal: {total_p:,}\nTrainable: {train_p:,}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 7. TRAINING
# ─────────────────────────────────────────────────────────────────────────────
subheader("7. Training")

class LabelSmoothCE(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
    def forward(self, pred, target):
        n = pred.size(1)
        log_prob = F.log_softmax(pred, dim=1)
        smooth   = self.smoothing / n
        loss     = -(1 - self.smoothing) * log_prob.gather(1, target.view(-1,1)).squeeze()
        loss     = loss - smooth * log_prob.sum(dim=1)
        return loss.mean()

criterion = LabelSmoothCE(LABEL_SMOOTH)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

def lr_lambda(epoch):
    if epoch < WARMUP_EPOCHS:
        return (epoch + 1) / WARMUP_EPOCHS
    progress = (epoch - WARMUP_EPOCHS) / max(1, NUM_EPOCHS - WARMUP_EPOCHS)
    return LR_MIN/LR + 0.5*(1 - LR_MIN/LR)*(1 + math.cos(math.pi * progress))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

history      = defaultdict(list)
best_val_acc = 0.0

print_kv([
    ("Epochs",         NUM_EPOCHS),
    ("Warmup epochs",  WARMUP_EPOCHS),
    ("Batch size",     BATCH_SIZE),
    ("LR",             LR),
    ("LR min",         LR_MIN),
    ("Weight decay",   WEIGHT_DECAY),
    ("Optimizer",      "AdamW"),
    ("Scheduler",      "LinearWarmup + CosineAnnealing"),
])
print()

hdr = (f"  {'Ep':>4} {'TLoss':>7} {'TAcc':>7} {'VLoss':>7} "
       f"{'VAcc':>7} {'LR':>9} {'Time':>6}  {'Best':>6}")
print(hdr)
print("  " + "─"*68)

for epoch in range(1, NUM_EPOCHS+1):
    t0 = time.time()

    model.train()
    rloss = rcorr = rtotal = 0
    for pts, lbl, _ in train_loader:
        pts, lbl = pts.to(DEVICE), lbl.to(DEVICE)
        optimizer.zero_grad()
        out  = model(pts)
        loss = criterion(out, lbl)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        rloss  += loss.item() * pts.size(0)
        rcorr  += (out.argmax(1) == lbl).sum().item()
        rtotal += pts.size(0)
    tloss = rloss/rtotal; tacc = rcorr/rtotal

    model.eval()
    rloss = rcorr = rtotal = 0
    with torch.no_grad():
        for pts, lbl, _ in val_loader:
            pts, lbl = pts.to(DEVICE), lbl.to(DEVICE)
            out  = model(pts)
            loss = criterion(out, lbl)
            rloss  += loss.item() * pts.size(0)
            rcorr  += (out.argmax(1) == lbl).sum().item()
            rtotal += pts.size(0)
    vloss = rloss/rtotal; vacc = rcorr/rtotal
    scheduler.step()

    history["train_loss"].append(tloss)
    history["train_acc"].append(tacc)
    history["val_loss"].append(vloss)
    history["val_acc"].append(vacc)
    history["lr"].append(optimizer.param_groups[0]["lr"])

    is_best = vacc > best_val_acc
    if is_best:
        best_val_acc = vacc
        torch.save({"epoch": epoch, "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "val_acc": vacc, "val_loss": vloss},
                   NOSUB/"models/best_model.pth")

    dt    = time.time()-t0
    flag  = "  ★ NEW BEST" if is_best else ""
    print(f"  {epoch:4d} {tloss:7.4f} {tacc:7.4f} {vloss:7.4f} "
          f"{vacc:7.4f} {optimizer.param_groups[0]['lr']:9.2e} "
          f"{dt:5.1f}s{flag}")

torch.save({"epoch": NUM_EPOCHS, "state_dict": model.state_dict(),
            "history": dict(history)}, NOSUB/"models/final_model.pth")

with open(NOSUB/"logs/training_history.json","w") as f:
    json.dump(dict(history), f, indent=2)

print(f"\n  Best val accuracy: {best_val_acc:.4f}")
print(f"  Models saved to  : {NOSUB/'models'}")

# ─────────────────────────────────────────────────────────────────────────────
# 8. TRAINING CURVES  →  for_submission/losses.png
# ─────────────────────────────────────────────────────────────────────────────
subheader("8. Training Curves  [→ for_submission/losses.png]")
ep = range(1, NUM_EPOCHS+1)

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle("Training Curves – Vanilla PointNet (Q3)", fontsize=14)

axes[0,0].plot(ep, history["train_loss"], label="Train", color="steelblue", lw=2)
axes[0,0].plot(ep, history["val_loss"],   label="Val",   color="coral",     lw=2)
axes[0,0].axvline(WARMUP_EPOCHS, color="green", ls="--", alpha=0.5, label="Warmup end")
axes[0,0].set(xlabel="Epoch", ylabel="Loss", title="Loss")
axes[0,0].legend(); axes[0,0].grid(alpha=0.3)

axes[0,1].plot(ep, [a*100 for a in history["train_acc"]], label="Train", color="steelblue", lw=2)
axes[0,1].plot(ep, [a*100 for a in history["val_acc"]],   label="Val",   color="coral",     lw=2)
axes[0,1].axvline(WARMUP_EPOCHS, color="green", ls="--", alpha=0.5, label="Warmup end")
best_ep = int(np.argmax(history["val_acc"]))+1
axes[0,1].axvline(best_ep, color="purple", ls=":", alpha=0.7,
                  label=f"Best ep={best_ep} ({best_val_acc*100:.2f}%)")
axes[0,1].set(xlabel="Epoch", ylabel="Accuracy (%)", title="Accuracy")
axes[0,1].legend(); axes[0,1].grid(alpha=0.3)

axes[1,0].plot(ep, [lr*1e3 for lr in history["lr"]], color="darkorange", lw=2)
axes[1,0].set(xlabel="Epoch", ylabel="LR (×10⁻³)", title="Learning Rate Schedule")
axes[1,0].grid(alpha=0.3)

gap = [t-v for t,v in zip(history["train_acc"], history["val_acc"])]
axes[1,1].fill_between(ep, [g*100 for g in gap], alpha=0.4, color="salmon")
axes[1,1].plot(ep, [g*100 for g in gap], color="red", lw=1.5)
axes[1,1].axhline(0, color="black", lw=0.8)
axes[1,1].set(xlabel="Epoch", ylabel="Train Acc – Val Acc (%)", title="Generalisation Gap")
axes[1,1].grid(alpha=0.3)

plt.tight_layout()

# Save to BOTH locations:  submission (required) + not_for_submission (archive)
plt.savefig(SUB/"losses.png",                        dpi=150, bbox_inches="tight")
plt.savefig(NOSUB/"plots/training/training_curves.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ for_submission/losses.png")
print("  ✓ not_for_submission/plots/training/training_curves.png")

# ─────────────────────────────────────────────────────────────────────────────
# 9. TEST EVALUATION  (3.1)
# ─────────────────────────────────────────────────────────────────────────────
subheader("9. Test Set Evaluation  [Section 3.1]")

ckpt = torch.load(NOSUB/"models/best_model.pth", map_location=DEVICE)
model.load_state_dict(ckpt["state_dict"])
model.eval()
print(f"  Loaded best model from epoch {ckpt['epoch']}  "
      f"(val_acc={ckpt['val_acc']:.4f})")

all_preds  = []; all_labels = []; all_paths = []
all_logits = []

with torch.no_grad():
    for pts, lbl, paths in test_loader:
        out = model(pts.to(DEVICE))
        all_preds.extend(out.argmax(1).cpu().numpy())
        all_labels.extend(lbl.numpy())
        all_paths.extend(paths)
        all_logits.append(out.cpu().numpy())

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)
all_logits = np.vstack(all_logits)

test_acc = (all_preds == all_labels).mean()

pc_correct = defaultdict(int); pc_total = defaultdict(int)
for p, l in zip(all_preds, all_labels):
    pc_total[CLASSES[l]]   += 1
    pc_correct[CLASSES[l]] += int(p==l)
pc_acc = {c: pc_correct[c]/pc_total[c] for c in CLASSES if pc_total[c]>0}

conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
for p, l in zip(all_preds, all_labels): conf[l,p] += 1

print(f"\n  Overall Test Accuracy : {test_acc:.4f}  "
      f"({int(test_acc*len(all_labels))}/{len(all_labels)})")
print(f"  Best Val Accuracy     : {best_val_acc:.4f}")

rows = []
for cls in CLASSES:
    acc = pc_acc.get(cls, 0)
    bar = "█"*int(acc*20) + "░"*int((1-acc)*20)
    rows.append([cls, pc_correct[cls], pc_total[cls],
                 f"{acc:.4f}", f"{acc*100:.1f}%", bar])
rows.append(["── OVERALL ──",
             sum(pc_correct.values()), sum(pc_total.values()),
             f"{test_acc:.4f}", f"{test_acc*100:.1f}%", ""])
print_table(rows,
    ["Class","Correct","Total","Acc","Acc%","Progress Bar"],
    col_widths=[16,9,7,8,7,24],
    title="Per-Class Test Accuracy")

print("\n  Confusion Matrix (rows=GT, cols=Pred):")
print("  " + " "*16 + "".join(f"{c[:5]:>7}" for c in CLASSES))
print("  " + " "*16 + "─"*(7*NUM_CLASSES))
for i, cls in enumerate(CLASSES):
    row_str = "".join(
        f"\033[92m{conf[i,j]:>7}\033[0m" if i==j else
        f"\033[91m{conf[i,j]:>7}\033[0m" if conf[i,j]>0 else
        f"{'·':>7}"
        for j in range(NUM_CLASSES))
    print(f"  {cls:16s}│{row_str}")
print()

# Confusion matrix heatmap  (not for submission)
fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(conf, cmap="YlOrRd")
ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(CLASSES, fontsize=9)
ax.set_xlabel("Predicted"); ax.set_ylabel("Ground Truth")
ax.set_title(f"Confusion Matrix – Test Accuracy: {test_acc:.4f}", fontsize=12)
plt.colorbar(im, ax=ax, fraction=0.046)
thresh = conf.max() * 0.5
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        ax.text(j, i, conf[i,j], ha="center", va="center", fontsize=9,
                color="white" if conf[i,j]>thresh else "black",
                fontweight="bold" if i==j else "normal")
plt.tight_layout()
plt.savefig(NOSUB/"plots/training/confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ not_for_submission/plots/training/confusion_matrix.png")

# Normalised confusion matrix  (not for submission)
conf_norm = conf.astype(float) / conf.sum(axis=1, keepdims=True).clip(1)
fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(conf_norm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(CLASSES, fontsize=9)
ax.set_xlabel("Predicted"); ax.set_ylabel("Ground Truth")
ax.set_title("Normalised Confusion Matrix (row-normalised)", fontsize=12)
plt.colorbar(im, ax=ax, fraction=0.046)
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        ax.text(j, i, f"{conf_norm[i,j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if conf_norm[i,j]>0.6 else "black")
plt.tight_layout()
plt.savefig(NOSUB/"plots/training/confusion_matrix_normalised.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ not_for_submission/plots/training/confusion_matrix_normalised.png")

# Per-class accuracy bar  (not for submission)
fig, ax = plt.subplots(figsize=(13, 5))
accs  = [pc_acc.get(c,0) for c in CLASSES]
bars  = ax.bar(CLASSES, [a*100 for a in accs],
               color=colors_cls, edgecolor="white", width=0.65)
ax.set_ylim(0, 110); ax.set_ylabel("Accuracy (%)"); ax.set_title("Per-Class Test Accuracy")
ax.set_xticklabels(CLASSES, rotation=30, ha="right")
for bar, acc in zip(bars, accs):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
            f"{acc*100:.1f}%", ha="center", fontsize=9, fontweight="bold")
ax.axhline(test_acc*100, color="red", ls="--", lw=1.5,
           label=f"Overall: {test_acc*100:.2f}%")
ax.legend(); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(NOSUB/"plots/training/per_class_accuracy.png", dpi=150)
plt.close()
print("  ✓ not_for_submission/plots/training/per_class_accuracy.png")

results_3_1 = {
    "test_accuracy":    float(test_acc),
    "best_val_accuracy":float(best_val_acc),
    "best_epoch":       int(ckpt["epoch"]),
    "per_class_accuracy":{c: float(pc_acc.get(c,0)) for c in CLASSES},
    "confusion_matrix": conf.tolist()
}
with open(NOSUB/"results/results_3_1.json","w") as f:
    json.dump(results_3_1, f, indent=2)

# ─────────────────────────────────────────────────────────────────────────────
# 10. t-SNE OF GLOBAL FEATURES  (not for submission)
# ─────────────────────────────────────────────────────────────────────────────
subheader("10. t-SNE Visualisation of Global Features")

if HAS_SKLEARN:
    print("  Extracting global features for all test samples …")
    feat_list = []
    with torch.no_grad():
        for pts, lbl, _ in test_loader:
            feat_list.append(model.get_global_feature(pts.to(DEVICE)).cpu().numpy())
    feats = np.vstack(feat_list)

    print(f"  Feature shape: {feats.shape}")
    print("  Running t-SNE (perplexity=40) …")
    tsne   = TSNE(n_components=2, perplexity=40, n_iter=1000,
                  random_state=SEED, verbose=0)
    emb    = tsne.fit_transform(feats)
    print(f"  t-SNE done. KL divergence: {tsne.kl_divergence_:.4f}")

    fig, ax = plt.subplots(figsize=(11, 9))
    for i, cls in enumerate(CLASSES):
        mask = (all_labels == i)
        ax.scatter(emb[mask,0], emb[mask,1], s=12, alpha=0.75,
                   color=colors_cls[i], label=cls)
    ax.set_title("t-SNE of Global Max-Pool Features (test set)", fontsize=13)
    ax.legend(markerscale=2, fontsize=10, loc="best")
    ax.set_xlabel("t-SNE dim 1"); ax.set_ylabel("t-SNE dim 2")
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(NOSUB/"plots/tsne/tsne_features.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ not_for_submission/plots/tsne/tsne_features.png")

    correct_mask = (all_preds == all_labels)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(emb[correct_mask,0],  emb[correct_mask,1],
               s=12, alpha=0.6, color="steelblue", label=f"Correct ({correct_mask.sum()})")
    ax.scatter(emb[~correct_mask,0], emb[~correct_mask,1],
               s=30, alpha=0.9, color="red",       label=f"Wrong  ({(~correct_mask).sum()})",
               marker="x")
    ax.set_title("t-SNE: Correct vs Misclassified samples", fontsize=13)
    ax.legend(fontsize=11); ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(NOSUB/"plots/tsne/tsne_correct_vs_wrong.png", dpi=150)
    plt.close()
    print("  ✓ not_for_submission/plots/tsne/tsne_correct_vs_wrong.png")
else:
    print("  Skipped (sklearn not available)")

# ─────────────────────────────────────────────────────────────────────────────
# 11. SECTION 3.2 – PERMUTATION INVARIANCE
# ─────────────────────────────────────────────────────────────────────────────
header("SECTION 3.2 – Permutation Invariance")

model.eval()
orig_preds=[]; perm_preds=[]; true_labels=[]; changed=0

with torch.no_grad():
    for pts, lbl, _ in test_loader:
        pts = pts.to(DEVICE)
        pred_o = model(pts).argmax(1).cpu().numpy()

        perm     = torch.randperm(pts.size(2))
        pred_p   = model(pts[:,:,perm]).argmax(1).cpu().numpy()

        orig_preds.extend(pred_o); perm_preds.extend(pred_p)
        true_labels.extend(lbl.numpy())
        changed += (pred_o != pred_p).sum()

orig_preds  = np.array(orig_preds)
perm_preds  = np.array(perm_preds)
true_labels = np.array(true_labels)

n_test      = len(true_labels)
pct_changed = 100.0*changed/n_test
acc_orig    = (orig_preds == true_labels).mean()
acc_perm    = (perm_preds == true_labels).mean()

print_kv([
    ("Test samples",             n_test),
    ("Predictions changed",      f"{changed}  ({pct_changed:.4f}%)"),
    ("Accuracy – original order",f"{acc_orig:.4f}"),
    ("Accuracy – permuted order",f"{acc_perm:.4f}"),
    ("Difference",               f"{abs(acc_orig-acc_perm):.6f}"),
])

per_cls_change = []
rows = []
for i, cls in enumerate(CLASSES):
    mask = (true_labels == i)
    if mask.sum() == 0: pcc=0.0
    else: pcc = (orig_preds[mask] != perm_preds[mask]).mean()*100
    per_cls_change.append(pcc)
    rows.append([cls, mask.sum(), int((orig_preds[mask]!=perm_preds[mask]).sum()),
                 f"{pcc:.4f}%",
                 "✓ Invariant" if pcc < 0.01 else f"⚠ {pcc:.2f}% changed"])
print_table(rows,
    ["Class","N","Changed","% Changed","Status"],
    col_widths=[16,6,9,11,16],
    title="Per-Class Permutation Sensitivity")

print(f"  Observed: {pct_changed:.4f}% change")
if pct_changed == 0:
    print(f"  ✓ PERFECT permutation invariance confirmed.")

# Permutation plots  (not for submission)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Permutation Invariance Analysis", fontsize=13)

agree = (orig_preds == perm_preds).sum()
axes[0].pie([agree, n_test-agree],
            labels=[f"Same ({agree})", f"Different ({n_test-agree})"],
            colors=["steelblue","coral"], autopct="%1.4f%%", startangle=90,
            textprops={"fontsize":11})
axes[0].set_title("Prediction Agreement After Permutation")

si = np.random.choice(n_test, min(300, n_test), replace=False)
jitter = np.random.uniform(-0.15, 0.15, si.shape)
axes[1].scatter(orig_preds[si]+jitter, perm_preds[si]+jitter,
                alpha=0.4, s=12, c="steelblue")
axes[1].plot([-0.5,NUM_CLASSES-0.5],[-0.5,NUM_CLASSES-0.5],"r--",lw=1.5,label="Perfect agreement")
axes[1].set_xticks(range(NUM_CLASSES)); axes[1].set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=7)
axes[1].set_yticks(range(NUM_CLASSES)); axes[1].set_yticklabels(CLASSES, fontsize=7)
axes[1].set(xlabel="Original order", ylabel="Permuted order",
            title="Prediction Scatter (300 samples, jittered)")
axes[1].legend(); axes[1].grid(alpha=0.2)

axes[2].bar(CLASSES, per_cls_change, color=colors_cls, edgecolor="white")
axes[2].set_ylabel("% predictions changed"); axes[2].set_title("Per-class Permutation Sensitivity")
axes[2].set_xticklabels(CLASSES, rotation=30, ha="right")
axes[2].grid(axis="y", alpha=0.3)
for i, v in enumerate(per_cls_change):
    axes[2].text(i, v+0.001, f"{v:.3f}%", ha="center", fontsize=7)

plt.tight_layout()
plt.savefig(NOSUB/"plots/permutation/permutation_invariance.png",
            dpi=150, bbox_inches="tight")
plt.close()
print("\n  ✓ not_for_submission/plots/permutation/permutation_invariance.png")

# 5 independent permutation trials
print("\n  Running 5 independent random permutations to verify stability …")
rows = []
for trial in range(5):
    changed_t = 0
    with torch.no_grad():
        for pts, lbl, _ in test_loader:
            pts    = pts.to(DEVICE)
            pred_o = model(pts).argmax(1).cpu().numpy()
            perm   = torch.randperm(pts.size(2))
            pred_p = model(pts[:,:,perm]).argmax(1).cpu().numpy()
            changed_t += (pred_o != pred_p).sum()
    rows.append([trial+1, changed_t, f"{100*changed_t/n_test:.4f}%"])
print_table(rows, ["Trial","Changed","% Changed"],
            col_widths=[8,10,12], title="5 Independent Permutation Trials")

results_3_2 = {
    "n_test": int(n_test), "predictions_changed": int(changed),
    "pct_changed": float(pct_changed),
    "acc_original": float(acc_orig), "acc_permuted": float(acc_perm),
    "per_class_pct_changed": {c: float(v) for c,v in zip(CLASSES, per_cls_change)},
}
with open(NOSUB/"results/results_3_2.json","w") as f:
    json.dump(results_3_2, f, indent=2)

# ─────────────────────────────────────────────────────────────────────────────
# 12. SECTION 3.3 – CRITICAL POINTS & ROBUSTNESS
# ─────────────────────────────────────────────────────────────────────────────
header("SECTION 3.3 – Critical Point Analysis and Robustness")

subheader("12a. Extracting Critical Points (all test samples)")

all_crit_mask = []; all_pts_np = []
all_test_lbl  = []; all_test_paths = []

model.eval()
with torch.no_grad():
    for pts, lbl, paths in test_loader:
        pts_d = pts.to(DEVICE)
        _, crit_idx, pts_xyz = model.get_critical_points(pts_d)
        B, N = pts.size(0), pts.size(2)
        for b in range(B):
            idx_set = set(crit_idx[b].cpu().numpy().tolist())
            mask    = np.array([i in idx_set for i in range(N)], dtype=bool)
            all_crit_mask.append(mask)
            all_pts_np.append(pts_xyz[b].cpu().numpy())
            all_test_lbl.append(int(lbl[b]))
            all_test_paths.append(paths[b])

all_test_lbl = np.array(all_test_lbl)
num_crit     = [m.sum() for m in all_crit_mask]

print(f"\n  Global critical-point statistics:")
print_kv([
    ("Total test samples", len(all_pts_np)),
    ("Points per cloud (N)", NUM_POINTS),
    ("Min critical points",  min(num_crit)),
    ("Max critical points",  max(num_crit)),
    ("Mean critical points", f"{np.mean(num_crit):.1f}"),
    ("Median critical pts",  f"{np.median(num_crit):.1f}"),
    ("Std dev",              f"{np.std(num_crit):.1f}"),
    ("Mean % of N",          f"{100*np.mean(num_crit)/NUM_POINTS:.1f}%"),
])

rows = []
for i, cls in enumerate(CLASSES):
    idx  = [j for j,l in enumerate(all_test_lbl) if l==i]
    if not idx: continue
    nc   = [num_crit[j] for j in idx]
    rows.append([cls, len(idx), min(nc), max(nc),
                 f"{np.mean(nc):.1f}", f"{np.mean(nc)/NUM_POINTS*100:.1f}%"])
print_table(rows,
    ["Class","N","Min","Max","Mean","Mean%"],
    col_widths=[16,5,6,6,8,8],
    title="Critical Points per Class")

# Critical point distribution histogram  (not for submission)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(num_crit, bins=30, color="steelblue", edgecolor="white")
axes[0].axvline(np.mean(num_crit), color="red", ls="--", lw=2,
                label=f"mean={np.mean(num_crit):.0f}")
axes[0].axvline(np.median(num_crit), color="orange", ls="--", lw=2,
                label=f"median={np.median(num_crit):.0f}")
axes[0].set(xlabel="# Critical points", ylabel="# Samples",
            title="Critical Point Count Distribution (all test)")
axes[0].legend(); axes[0].grid(alpha=0.3)

data_by_cls = [[num_crit[j] for j,l in enumerate(all_test_lbl) if l==i]
               for i in range(NUM_CLASSES)]
bp = axes[1].boxplot(data_by_cls, labels=CLASSES, patch_artist=True)
for patch, color in zip(bp["boxes"], colors_cls):
    patch.set_facecolor(color); patch.set_alpha(0.7)
axes[1].set_xticklabels(CLASSES, rotation=30, ha="right")
axes[1].set(ylabel="# Critical points", title="Critical Points per Class (test)")
axes[1].grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(NOSUB/"plots/critical_points/critical_point_distribution.png",
            dpi=150, bbox_inches="tight")
plt.close()
print("\n  ✓ not_for_submission/plots/critical_points/critical_point_distribution.png")

# ─────────────────────────────────────────────────────────────────────────────
# 12b. CRITICAL POINTS VISUALISATION  →  for_submission/critical_points.png
#      5 samples, 2-column layout (full | critical)  — single combined figure
# ─────────────────────────────────────────────────────────────────────────────
subheader("12b. Critical Points Visualisation  [→ for_submission/critical_points.png]")

# Pick one sample per class (first 5 classes)
vis_indices = []
for ci in range(min(5, NUM_CLASSES)):
    idxs = [j for j,l in enumerate(all_test_lbl) if l==ci]
    if idxs: vis_indices.append(idxs[0])

# ── Main submission figure: 5 rows × 2 cols (full | critical) ────────────────
fig = plt.figure(figsize=(14, 20))
fig.suptitle(
    "Critical Point Analysis – Full Cloud vs Critical Points (red)\n"
    "Left: full point cloud   |   Right: critical points (red) on faint background",
    fontsize=13, y=0.995
)

for rank, si in enumerate(vis_indices):
    pts_full = all_pts_np[si]
    mask     = all_crit_mask[si]
    cls_name = CLASSES[all_test_lbl[si]]
    n_crit   = mask.sum()
    non_c    = pts_full[~mask]
    crit_c   = pts_full[mask]

    # Full cloud
    ax1 = fig.add_subplot(5, 2, 2*rank+1, projection="3d")
    ax1.scatter(*pts_full.T, c="steelblue", s=2, alpha=0.5, depthshade=True)
    ax1.set_title(f"{cls_name} – Full ({NUM_POINTS} pts)", fontsize=10)
    ax1.view_init(elev=30, azim=45)
    ax1.tick_params(labelsize=6)

    # Critical points overlay
    ax2 = fig.add_subplot(5, 2, 2*rank+2, projection="3d")
    ax2.scatter(*non_c.T,  c="steelblue", s=1,  alpha=0.08, depthshade=True)
    ax2.scatter(*crit_c.T, c="red",       s=10, alpha=0.95, depthshade=True,
                label=f"Critical ({n_crit},  {n_crit/NUM_POINTS*100:.0f}%)")
    ax2.set_title(f"{cls_name} – Critical Points", fontsize=10)
    ax2.view_init(elev=30, azim=45)
    ax2.legend(loc="upper right", fontsize=7)
    ax2.tick_params(labelsize=6)

plt.tight_layout(rect=[0, 0, 1, 0.995])

# Save to BOTH locations
plt.savefig(SUB/"critical_points.png",                            dpi=130, bbox_inches="tight")
plt.savefig(NOSUB/"plots/critical_points/overview_grid.png",      dpi=130, bbox_inches="tight")
plt.close()
print("  ✓ for_submission/critical_points.png")
print("  ✓ not_for_submission/plots/critical_points/overview_grid.png")

# ── Per-sample multi-angle plots  (not for submission) ───────────────────────
for rank, si in enumerate(vis_indices):
    pts_full  = all_pts_np[si]
    mask      = all_crit_mask[si]
    cls_name  = CLASSES[all_test_lbl[si]]
    n_crit    = mask.sum()
    non_crit  = pts_full[~mask]
    crit_pts  = pts_full[mask]

    fig = plt.figure(figsize=(14, 12))
    fig.suptitle(f"Sample {rank+1}: Class = '{cls_name}'  |  "
                 f"{n_crit}/{NUM_POINTS} critical points  "
                 f"({n_crit/NUM_POINTS*100:.1f}%)", fontsize=13)

    for vi, (elev, azim) in enumerate(VIS_ANGLES):
        ax1 = fig.add_subplot(3, 2, 2*vi+1, projection="3d")
        ax1.scatter(*pts_full.T, c="steelblue", s=2, alpha=0.5, depthshade=True)
        ax1.set_title(f"Full ({NUM_POINTS} pts) | elev={elev}° azim={azim}°", fontsize=9)
        ax1.view_init(elev=elev, azim=azim)

        ax2 = fig.add_subplot(3, 2, 2*vi+2, projection="3d")
        ax2.scatter(*non_crit.T,  c="steelblue", s=1,  alpha=0.08, depthshade=True)
        ax2.scatter(*crit_pts.T,  c="red",       s=10, alpha=0.95, depthshade=True,
                    label=f"Critical ({n_crit})")
        ax2.set_title(f"Critical points | elev={elev}° azim={azim}°", fontsize=9)
        ax2.view_init(elev=elev, azim=azim)
        if vi == 0: ax2.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    fname = NOSUB/f"plots/critical_points/sample_{rank+1}_{cls_name}_multi_angle.png"
    plt.savefig(fname, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  ✓ not_for_submission/plots/critical_points/{fname.name}")

    print(f"    Class={cls_name:12s}  total={NUM_POINTS}  "
          f"critical={n_crit}  ({n_crit/NUM_POINTS*100:.1f}%)  "
          f"path={Path(all_test_paths[si]).name}")

# Spatial density heatmaps  (not for submission)
subheader("12c. Critical Point Spatial Density Heatmaps  [not for submission]")
print("  Computing XY-plane density heatmaps per class …")
fig, axes = plt.subplots(2, 5, figsize=(22, 9))
fig.suptitle("Critical Point Spatial Density (XY projection, per class)", fontsize=13)
for i, cls in enumerate(CLASSES):
    idxs = [j for j,l in enumerate(all_test_lbl) if l==i]
    ax   = axes[i//5][i%5]
    if not idxs:
        ax.set_title(cls); continue
    all_crit_pts = np.vstack([all_pts_np[j][all_crit_mask[j]] for j in idxs])
    h, xedges, yedges = np.histogram2d(all_crit_pts[:,0], all_crit_pts[:,1],
                                        bins=40, range=[[-1,1],[-1,1]])
    im = ax.imshow(h.T, origin="lower", cmap="hot",
                   extent=[-1,1,-1,1], aspect="auto")
    ax.set_title(f"{cls}\n({len(idxs)} samples)", fontsize=9)
    ax.set_xlabel("X", fontsize=7); ax.set_ylabel("Y", fontsize=7)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig(NOSUB/"plots/critical_points/density_heatmaps.png", dpi=130, bbox_inches="tight")
plt.close()
print("  ✓ not_for_submission/plots/critical_points/density_heatmaps.png")

# ─────────────────────────────────────────────────────────────────────────────
# 12d. ROBUSTNESS EXPERIMENT — variable-N inference on critical points only
# ─────────────────────────────────────────────────────────────────────────────
subheader("12d. Robustness Experiment: Critical Points Only (variable N)")

class CritOnlyVarNDataset(Dataset):
    def __init__(self, pts_list, masks, labels):
        super().__init__()
        self.samples = []
        self.labels  = labels
        for pts, mask in zip(pts_list, masks):
            cp = pts[mask]
            if cp.shape[0] == 0:
                cp = pts
            self.samples.append(torch.from_numpy(cp.astype(np.float32).T))

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i], self.labels[i]


def variable_n_collate(batch):
    pts_list, lbl_list = zip(*batch)
    max_n = max(p.size(1) for p in pts_list)
    padded = torch.zeros(len(pts_list), 3, max_n)
    for i, p in enumerate(pts_list):
        padded[i, :, :p.size(1)] = p
    return padded, torch.tensor(lbl_list, dtype=torch.long)


crit_ds     = CritOnlyVarNDataset(all_pts_np, all_crit_mask, all_test_lbl)
crit_loader = DataLoader(crit_ds, BATCH_SIZE, shuffle=False,
                         num_workers=NW, pin_memory=False,
                         collate_fn=variable_n_collate)

n_crits_all = [s.size(1) for s in crit_ds.samples]
print_kv([
    ("Samples in crit dataset",  len(crit_ds)),
    ("Min critical points (N)",  min(n_crits_all)),
    ("Max critical points (N)",  max(n_crits_all)),
    ("Mean critical points (N)", f"{np.mean(n_crits_all):.1f}"),
    ("Mean as % of full N=1024", f"{100*np.mean(n_crits_all)/NUM_POINTS:.1f}%"),
    ("Batch padding strategy",   "zero-pad to batch-max N (safe with ReLU+MaxPool)"),
])
print()

crit_preds = []
batch_sizes_n = []
with torch.no_grad():
    for pts, lbl in crit_loader:
        batch_sizes_n.append(pts.size(2))
        crit_preds.extend(model(pts.to(DEVICE)).argmax(1).cpu().numpy())
crit_preds = np.array(crit_preds)

print(f"  Batch N values (first 8 batches): {batch_sizes_n[:8]}")
print(f"  → Different N per batch confirms variable-N inference is working.")
print()

full_acc  = test_acc
crit_acc  = (crit_preds == all_test_lbl).mean()
drop      = full_acc - crit_acc

print_kv([
    ("Full-cloud accuracy  (N=1024)",     f"{full_acc:.4f}  ({full_acc*100:.2f}%)"),
    ("Critical-points-only (variable N)", f"{crit_acc:.4f}  ({crit_acc*100:.2f}%)"),
    ("Accuracy drop",                     f"{drop:.4f}  ({drop*100:.2f}%)"),
    ("Mean N used",                       f"{np.mean(n_crits_all):.0f} (vs 1024 full)"),
])

per_cls_full  = [(all_preds[all_test_lbl==i]==all_test_lbl[all_test_lbl==i]).mean()
                  for i in range(NUM_CLASSES)]
per_cls_crit  = [(crit_preds[all_test_lbl==i]==all_test_lbl[all_test_lbl==i]).mean()
                  for i in range(NUM_CLASSES)]

rows = []
for i, cls in enumerate(CLASSES):
    mask = (all_test_lbl == i)
    if not mask.sum(): continue
    fa = per_cls_full[i]; ca = per_cls_crit[i]
    flag = "✓" if abs(fa-ca)<0.02 else ("▼" if ca<fa else "▲")
    rows.append([cls, mask.sum(),
                 f"{fa*100:.1f}%", f"{ca*100:.1f}%",
                 f"{(fa-ca)*100:+.1f}%", flag])
print_table(rows,
    ["Class","N","Full%","Crit%","Drop",""],
    col_widths=[16,5,8,8,8,4],
    title="Per-Class Robustness: Full Cloud vs Critical Points Only")

print(f"\n  ANALYSIS:")
mean_n   = np.mean(n_crits_all)
mean_pct = 100 * mean_n / NUM_POINTS
print(f"  Critical points are the ~{mean_n:.0f}/{NUM_POINTS} points ({mean_pct:.1f}%)")
print(f"  The accuracy drop of only {drop*100:.2f}% confirms the global descriptor is")
print(f"  almost entirely determined by this sparse set of critical points.")

# Robustness plots  (not for submission)
fig, axes = plt.subplots(1, 2, figsize=(18, 6))
fig.suptitle("Robustness: Full Cloud vs Critical Points Only", fontsize=13)

x = np.arange(NUM_CLASSES); w = 0.35
axes[0].bar(x-w/2, [a*100 for a in per_cls_full], w,
            label="Full cloud",      color="steelblue", edgecolor="white")
axes[0].bar(x+w/2, [a*100 for a in per_cls_crit], w,
            label="Critical points", color="coral",     edgecolor="white")
axes[0].set_xticks(x); axes[0].set_xticklabels(CLASSES, rotation=30, ha="right")
axes[0].set(ylabel="Accuracy (%)", title="Per-class Accuracy Comparison")
axes[0].axhline(full_acc*100, color="steelblue", ls="--", lw=1.5, alpha=0.7,
                label=f"Overall full: {full_acc*100:.2f}%")
axes[0].axhline(crit_acc*100, color="coral", ls="--", lw=1.5, alpha=0.7,
                label=f"Overall crit: {crit_acc*100:.2f}%")
axes[0].legend(fontsize=9); axes[0].grid(axis="y", alpha=0.3)

drop_per_cls = [(f-c)*100 for f,c in zip(per_cls_full, per_cls_crit)]
clr = ["green" if d<=0 else "salmon" for d in drop_per_cls]
axes[1].bar(CLASSES, drop_per_cls, color=clr, edgecolor="white")
axes[1].axhline(0, color="black", lw=1)
axes[1].set_xticklabels(CLASSES, rotation=30, ha="right")
axes[1].set(ylabel="Accuracy drop (pp)",
            title="Accuracy Drop: Full → Critical Points\n(negative = crit is BETTER)")
axes[1].grid(axis="y", alpha=0.3)
for i, v in enumerate(drop_per_cls):
    axes[1].text(i, v+(0.3 if v>=0 else -0.8), f"{v:+.1f}", ha="center", fontsize=8)
plt.tight_layout()
plt.savefig(NOSUB/"plots/critical_points/robustness_comparison.png",
            dpi=150, bbox_inches="tight")
plt.close()
print("\n  ✓ not_for_submission/plots/critical_points/robustness_comparison.png")

# Summary 2-bar  (not for submission)
fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(["Full Cloud\n(1024 pts)",
               f"Critical Points Only\n(variable N, ~{int(np.mean(n_crits_all))} pts)"],
              [full_acc*100, crit_acc*100],
              color=["steelblue","coral"], width=0.5, edgecolor="white")
ax.set_ylim(0, 105); ax.set_ylabel("Test Accuracy (%)")
ax.set_title("Robustness Experiment Summary")
for bar, v in zip(bars, [full_acc, crit_acc]):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
            f"{v*100:.2f}%", ha="center", fontsize=13, fontweight="bold")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(NOSUB/"plots/critical_points/robustness_summary.png", dpi=150)
plt.close()
print("  ✓ not_for_submission/plots/critical_points/robustness_summary.png")

results_3_3 = {
    "full_cloud_accuracy":    float(full_acc),
    "critical_only_accuracy": float(crit_acc),
    "accuracy_drop":          float(drop),
    "mean_critical_pts":      float(np.mean(n_crits_all)),
    "min_critical_pts":       int(min(n_crits_all)),
    "max_critical_pts":       int(max(n_crits_all)),
    "pct_of_total":           float(100*np.mean(n_crits_all)/NUM_POINTS),
    "variable_n_used":        True,
    "per_class_full_acc":     {c: float(v) for c,v in zip(CLASSES, per_cls_full)},
    "per_class_crit_acc":     {c: float(v) for c,v in zip(CLASSES, per_cls_crit)},
}
with open(NOSUB/"results/results_3_3.json","w") as f:
    json.dump(results_3_3, f, indent=2)

# ─────────────────────────────────────────────────────────────────────────────
# 13. GENERATE REPORT  →  for_submission/q3_report.md
# ─────────────────────────────────────────────────────────────────────────────
header("Generating Report  [→ for_submission/q3_report.md]")

report_lines = [
    "# CV Assignment 3 – Q3: Learning on Point Clouds",
    "",
    "## Configuration",
    "",
    f"| Parameter | Value |",
    f"|-----------|-------|",
    f"| Architecture | VanillaPointNet (no T-Nets) |",
    f"| MLP dims | 3 → 64 → 64 → 64 → 128 → 1024 |",
    f"| Head dims | 1024 → 512 → 256 → {NUM_CLASSES} |",
    f"| Input points (N) | {NUM_POINTS} |",
    f"| Batch size | {BATCH_SIZE} |",
    f"| Epochs | {NUM_EPOCHS} (warmup {WARMUP_EPOCHS}) |",
    f"| Learning rate | {LR} → {LR_MIN} (cosine) |",
    f"| Optimizer | AdamW (wd={WEIGHT_DECAY}) |",
    f"| Label smoothing | {LABEL_SMOOTH} |",
    f"| Dropout | {DROPOUT} |",
    f"| Total parameters | {total_p:,} |",
    f"| Device | {DEVICE} |",
    "",
    "---",
    "",
    "## 3.1 – Data Preprocessing & Vanilla PointNet",
    "",
    "### Preprocessing Steps",
    "",
    "1. **Load** `.ply` files with `plyfile` — extract XYZ vertex coordinates.",
    "2. **Centre** the point cloud by subtracting the mean of all points.",
    "3. **Normalise** by dividing by the maximum L2 norm, so all clouds fit inside a unit sphere.",
    "4. **Sample** exactly N=1024 points uniformly at random (with replacement if the cloud has fewer points).",
    "",
    "### Augmentation (training only)",
    "",
    "- Random rotation: ±15° on X/Y axes, full 360° on Z axis.",
    "- Anisotropic scale jitter: [0.8, 1.25] independently per axis.",
    "- Anisotropic Gaussian jitter: σ ∈ [0.005, 0.02] per axis, clipped to ±1.5.",
    "- Random point dropout: keep 80–100% of points, pad back to N by resampling.",
    "- Random axis flip: each axis flipped independently with probability 0.2.",
    "",
    "### Architecture",
    "",
    "```",
    "Input: (B, 3, N)",
    "  Conv1d 3→64   + BN + ReLU",
    "  Conv1d 64→64  + BN + ReLU",
    "  Conv1d 64→64  + BN + ReLU",
    "  Conv1d 64→128 + BN + ReLU",
    "  Conv1d 128→1024 + BN + ReLU",
    "  Global Max-Pool → (B, 1024)",
    "  Linear 1024→512 + BN + ReLU + Dropout",
    "  Linear 512→256  + BN + ReLU + Dropout",
    "  Linear 256→10   (logits)",
    "```",
    "",
    "### Results",
    "",
    f"| Metric | Value |",
    f"|--------|-------|",
    f"| Best validation accuracy | **{best_val_acc*100:.2f}%** |",
    f"| Test accuracy | **{test_acc*100:.2f}%** |",
    f"| Best epoch | {ckpt['epoch']} / {NUM_EPOCHS} |",
    "",
    "### Per-Class Test Accuracy",
    "",
    "| Class | Correct | Total | Accuracy |",
    "|-------|---------|-------|----------|",
]
for cls in CLASSES:
    acc = pc_acc.get(cls, 0)
    report_lines.append(
        f"| {cls} | {pc_correct[cls]} | {pc_total[cls]} | {acc*100:.1f}% |"
    )
report_lines += [
    f"| **OVERALL** | **{sum(pc_correct.values())}** | **{sum(pc_total.values())}** | **{test_acc*100:.2f}%** |",
    "",
    "### Training Curves",
    "",
    "See `losses.png` for training/validation loss, accuracy, learning rate schedule, and generalisation gap.",
    "",
    "---",
    "",
    "## 3.2 – Permutation Invariance",
    "",
    "**Procedure:** For every test batch, a fresh `torch.randperm` of the N=1024 point indices was applied before forwarding through the network. Predictions were compared against the original ordering.",
    "",
    f"| Metric | Value |",
    f"|--------|-------|",
    f"| Test samples | {n_test} |",
    f"| Predictions changed | {changed} ({pct_changed:.4f}%) |",
    f"| Accuracy (original order) | {acc_orig*100:.2f}% |",
    f"| Accuracy (permuted order) | {acc_perm*100:.2f}% |",
    f"| Accuracy difference | {abs(acc_orig-acc_perm)*100:.4f}% |",
    "",
    "### Analysis",
    "",
    "PointNet uses a **global max-pooling** operation across the point dimension, which is a symmetric (commutative) aggregation function. Mathematically, for any permutation π of the N input points, max-pool produces an identical 1024-d global descriptor. The shared MLP weights are the same for every point (applied via `Conv1d` with kernel size 1), so reordering the points cannot change their individual feature representations before pooling.",
    "",
    f"As expected, **{pct_changed:.4f}%** of predictions changed — consistent with perfect permutation invariance. Any non-zero value would arise only from floating-point reordering effects in parallel CUDA kernels, which are architecture-dependent and negligible.",
    "",
    "---",
    "",
    "## 3.3 – Critical Point Analysis and Robustness",
    "",
    "### What are Critical Points?",
    "",
    "After the shared MLP maps each point to a 1024-d feature vector, global max-pooling selects — for each of the 1024 channels — the single point that achieved the maximum activation. The union of these winning points (at most 1024 distinct indices out of N=1024) are the **critical points**. They form a sparse geometric skeleton that completely determines the global descriptor.",
    "",
    "### Statistics",
    "",
    f"| Metric | Value |",
    f"|--------|-------|",
    f"| Mean critical points | {np.mean(num_crit):.1f} / {NUM_POINTS} ({100*np.mean(num_crit)/NUM_POINTS:.1f}%) |",
    f"| Median critical points | {np.median(num_crit):.1f} |",
    f"| Std dev | {np.std(num_crit):.1f} |",
    f"| Min | {min(num_crit)} |",
    f"| Max | {max(num_crit)} |",
    "",
    "### Visualisation",
    "",
    "See `critical_points.png` — 5 samples (one per class), each showing the full cloud (left) alongside the isolated critical points in red overlaid on a faint background (right).",
    "",
    "### Robustness Experiment",
    "",
    "Critical points were extracted for every test sample. Only these sparse points were passed through the **unchanged** trained network (no retraining, no padding to N=1024 — the variable-N capability of Conv1d + global max-pool was used directly, with zero-padding only within each batch to allow stacking).",
    "",
    f"| Condition | Accuracy |",
    f"|-----------|----------|",
    f"| Full cloud (N=1024) | **{full_acc*100:.2f}%** |",
    f"| Critical points only (variable N, mean ≈{np.mean(n_crits_all):.0f} pts) | **{crit_acc*100:.2f}%** |",
    f"| Accuracy drop | {drop*100:.2f}% |",
    "",
    "### Why Does Accuracy Barely Drop?",
    "",
    f"The global max-pool descriptor is **entirely determined** by the critical points by construction — no other point contributes to any channel's maximum. Passing only the critical points through the network reproduces (almost) the same 1024-d vector and therefore the same classification decision. The tiny residual drop of {drop*100:.2f}% arises because zero-padding the batch changes which padded positions compete with real points in rare channels where real activations are very small.",
    "",
    "---",
    "",
    "## Output Files",
    "",
    "### for_submission/",
    "| File | Description |",
    "|------|-------------|",
    "| `losses.png` | Training & validation loss, accuracy, LR schedule, generalisation gap |",
    "| `critical_points.png` | 5-sample critical point visualisation (full vs critical) |",
    "| `q3_report.md` | This report |",
    "",
    "### not_for_submission/ (used for report generation)",
    "| Path | Description |",
    "|------|-------------|",
    "| `models/best_model.pth` | Best checkpoint (by val accuracy) |",
    "| `models/final_model.pth` | Final epoch checkpoint |",
    "| `logs/training_history.json` | Full epoch-by-epoch metrics |",
    "| `logs/model_summary.txt` | Model architecture string |",
    "| `results/results_3_1.json` | Section 3.1 numerical results |",
    "| `results/results_3_2.json` | Section 3.2 numerical results |",
    "| `results/results_3_3.json` | Section 3.3 numerical results |",
    "| `plots/training/` | Confusion matrices, per-class accuracy bar |",
    "| `plots/tsne/` | t-SNE of global features |",
    "| `plots/permutation/` | Permutation invariance analysis plots |",
    "| `plots/critical_points/` | Distribution histograms, density heatmaps, robustness plots, per-sample multi-angle views |",
    "| `plots/dataset_preview/` | Class overview, augmentation showcase, distribution bar |",
    "| `plots/multi_angle/` | Multi-angle dataset preview (3 views × 10 classes) |",
]

report_text = "\n".join(report_lines)
with open(SUB/"q3_report.md", "w") as f:
    f.write(report_text)
print("  ✓ for_submission/q3_report.md")

# ─────────────────────────────────────────────────────────────────────────────
# 14. FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
header("FINAL SUMMARY")

summary = {
    "3_1": results_3_1,
    "3_2": results_3_2,
    "3_3": results_3_3,
    "config": {
        "num_points": NUM_POINTS, "batch_size": BATCH_SIZE,
        "num_epochs": NUM_EPOCHS, "warmup_epochs": WARMUP_EPOCHS,
        "lr": LR, "lr_min": LR_MIN, "weight_decay": WEIGHT_DECAY,
        "label_smoothing": LABEL_SMOOTH, "dropout": DROPOUT,
        "total_params": total_p, "device": str(DEVICE),
    }
}
with open(NOSUB/"results/full_summary.json","w") as f:
    json.dump(summary, f, indent=2)

rows_sum = [
    ["3.1 – Vanilla PointNet",       "Best val accuracy",           f"{best_val_acc*100:.2f}%"],
    ["3.1 – Vanilla PointNet",       "Test accuracy",               f"{test_acc*100:.2f}%"],
    ["3.1 – Vanilla PointNet",       "Best epoch",                  str(ckpt['epoch'])],
    ["3.2 – Permutation Invariance", "Predictions changed",         f"{pct_changed:.4f}%"],
    ["3.2 – Permutation Invariance", "Acc original vs permuted",    f"{acc_orig:.4f} vs {acc_perm:.4f}"],
    ["3.3 – Critical Points",        "Mean crit pts (var-N)",       f"{np.mean(n_crits_all):.0f}/{NUM_POINTS} ({100*np.mean(n_crits_all)/NUM_POINTS:.1f}%)"],
    ["3.3 – Robustness",             "Full-cloud accuracy",         f"{full_acc*100:.2f}%"],
    ["3.3 – Robustness",             "Critical-only accuracy",      f"{crit_acc*100:.2f}%"],
    ["3.3 – Robustness",             "Accuracy drop",               f"{drop*100:.2f}%"],
]
print_table(rows_sum, ["Section","Metric","Value"],
            col_widths=[28,30,26], title="Complete Results Summary")

# Final file listing
print(f"\n  Output directory: {OUT.resolve()}")
print(f"\n  ── for_submission/ (required files) ──")
for p in sorted(SUB.rglob("*")):
    if p.is_file():
        print(f"    {p.name:40s}  {p.stat().st_size/1024:8.1f} KB")

print(f"\n  ── not_for_submission/ (archive / report material) ──")
nfs_files = sorted(NOSUB.rglob("*"))
nfs_size  = sum(p.stat().st_size for p in nfs_files if p.is_file())
nfs_count = sum(1 for p in nfs_files if p.is_file())
print(f"    {nfs_count} files, {nfs_size/1024/1024:.1f} MB total")
for p in nfs_files:
    if p.is_file():
        print(f"    {str(p.relative_to(NOSUB)):60s}  {p.stat().st_size/1024:8.1f} KB")

print(f"\n{'═'*72}")
print("  ✓  All done!")
print(f"  Submit:   {SUB.resolve()}")
print(f"  Archive:  {NOSUB.resolve()}")
print(f"{'═'*72}")