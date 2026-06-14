# ==============================================================================
# Multi-Task Learning: Segmentation and Depth Estimation
# ==============================================================================
import os
import glob
import time
import shutil
import random
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split, Subset
import torchvision.transforms.functional as TF

import wandb

# ==============================================================================
# 1. CONFIGURATION & SETUP
# ==============================================================================
class Config:
    # ------------------ SET YOUR DATASET PATH HERE ------------------
    DATASET_PATH = "./Dataset"
    # ----------------------------------------------------------------
    
    # ------------------ WANDB API KEY -------------------------------
    WANDB_API_KEY = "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"
    # ----------------------------------------------------------------

    OUTPUT_DIR = "./mtl_outputs"

    # --- FOR SUBMISSION ---
    SUBMISSION_DIR = os.path.join(OUTPUT_DIR, "for_submission")
    SUB_VANILLA_DIR    = os.path.join(SUBMISSION_DIR, "vanialla_unet")   # matches required folder name
    SUB_NOSKIP_DIR     = os.path.join(SUBMISSION_DIR, "without_skip")
    SUB_RESIDUAL_DIR   = os.path.join(SUBMISSION_DIR, "residual")
    SUB_COMPARE_DIR    = os.path.join(SUBMISSION_DIR, "comparisons")

    # --- NOT FOR SUBMISSION (extra artefacts needed for report) ---
    EXTRA_DIR          = os.path.join(OUTPUT_DIR, "not_for_submission")
    MODELS_DIR         = os.path.join(EXTRA_DIR, "models")
    SAMPLE_VIS_DIR     = os.path.join(EXTRA_DIR, "sample_visualizations")   # individual test samples
    CURVES_FULL_DIR    = os.path.join(EXTRA_DIR, "full_training_curves")     # combined 4-panel curves

    IMG_SIZE = 256
    NUM_CLASSES = 14 
    BATCH_SIZE = 16
    
    EPOCHS = 30
    LR = 1e-4
    PATIENCE_LR = 3
    PATIENCE_ES = 6
    
    VAL_SPLIT = 0.25
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    LAMBDA_SEG   = 1.0
    LAMBDA_DEPTH = 50.0

    # Map internal model names → submission folder names
    SUBMISSION_FOLDER = {
        "Vanilla_MTL_UNet":  SUB_VANILLA_DIR,
        "NoSkip_MTL_UNet":   SUB_NOSKIP_DIR,
        "ResBlock_MTL_UNet": SUB_RESIDUAL_DIR,
    }


# Create all directories
for d in [
    Config.SUB_VANILLA_DIR, Config.SUB_NOSKIP_DIR,
    Config.SUB_RESIDUAL_DIR, Config.SUB_COMPARE_DIR,
    Config.MODELS_DIR, Config.SAMPLE_VIS_DIR, Config.CURVES_FULL_DIR,
]:
    os.makedirs(d, exist_ok=True)

# ==============================================================================
# 2. DATASET DEFINITION (With Data Augmentation)
# ==============================================================================
class MTLDataset(Dataset):
    def __init__(self, root_dir, split='train'):
        self.root = os.path.join(root_dir, split)
        self.split = split
        self.img_dir   = os.path.join(self.root, 'images')
        self.seg_dir   = os.path.join(self.root, 'labels')
        self.depth_dir = os.path.join(self.root, 'depth')
        
        self.filenames = sorted([f for f in os.listdir(self.img_dir) if f.endswith('.png')])
        
    def __len__(self):
        return len(self.filenames)
    
    def __getitem__(self, idx):
        fname = self.filenames[idx]
        
        img   = Image.open(os.path.join(self.img_dir,   fname)).convert('RGB')
        seg   = Image.open(os.path.join(self.seg_dir,   fname)).convert('L')
        depth = Image.open(os.path.join(self.depth_dir, fname)).convert('L')
        
        img   = img.resize((Config.IMG_SIZE, Config.IMG_SIZE), Image.BILINEAR)
        seg   = seg.resize((Config.IMG_SIZE, Config.IMG_SIZE), Image.NEAREST)
        depth = depth.resize((Config.IMG_SIZE, Config.IMG_SIZE), Image.BILINEAR)
        
        # 50% horizontal flip — training only
        if self.split == 'train' and random.random() > 0.5:
            img   = TF.hflip(img)
            seg   = TF.hflip(seg)
            depth = TF.hflip(depth)
        
        img_tensor   = TF.to_tensor(img)
        seg_tensor   = torch.from_numpy(np.array(seg,   dtype=np.int64))
        depth_tensor = TF.to_tensor(depth)
        
        return img_tensor, seg_tensor, depth_tensor


# ==============================================================================
# 3. METRICS (mIoU & RMSE)
# ==============================================================================
def calculate_miou(pred, target, num_classes):
    pred   = torch.argmax(pred, dim=1)
    pred   = pred.view(-1)
    target = target.view(-1)
    ious   = []
    for cls in range(num_classes):
        pred_inds   = pred   == cls
        target_inds = target == cls
        intersection = (pred_inds[target_inds]).long().sum().item()
        union = pred_inds.long().sum().item() + target_inds.long().sum().item() - intersection
        if union == 0:
            ious.append(float('nan'))
        else:
            ious.append(float(intersection) / float(max(union, 1)))
    valid_ious = [iou for iou in ious if not np.isnan(iou)]
    return np.mean(valid_ious) if valid_ious else 0.0


def calculate_rmse(pred, target):
    return torch.sqrt(torch.mean((pred - target) ** 2)).item()


# ==============================================================================
# 4. ARCHITECTURES
# ==============================================================================
class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.conv(x)


class ResBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c),
        )
        self.skip = nn.Identity() if in_c == out_c else nn.Conv2d(in_c, out_c, 1)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.relu(self.conv(x) + self.skip(x))


class VanillaUNetMTL(nn.Module):
    def __init__(self, in_channels=3, num_classes=14):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, 64);  self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(64,  128);         self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConv(128, 256);         self.pool3 = nn.MaxPool2d(2)
        self.enc4 = DoubleConv(256, 512);         self.pool4 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(512, 1024)
        self.up4  = nn.ConvTranspose2d(1024, 512, 2, stride=2); self.dec4 = DoubleConv(1024, 512)
        self.up3  = nn.ConvTranspose2d(512,  256, 2, stride=2); self.dec3 = DoubleConv(512,  256)
        self.up2  = nn.ConvTranspose2d(256,  128, 2, stride=2); self.dec2 = DoubleConv(256,  128)
        self.up1  = nn.ConvTranspose2d(128,  64,  2, stride=2); self.dec1 = DoubleConv(128,  64)
        self.seg_head   = nn.Conv2d(64, num_classes, 1)
        self.depth_head = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2)); e4 = self.enc4(self.pool3(e3))
        b  = self.bottleneck(self.pool4(e4))
        d4 = self.dec4(torch.cat([self.up4(b),  e4], 1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.seg_head(d1), self.depth_head(d1)


class NoSkipUNetMTL(nn.Module):
    def __init__(self, in_channels=3, num_classes=14):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, 64);  self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(64,  128);         self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConv(128, 256);         self.pool3 = nn.MaxPool2d(2)
        self.enc4 = DoubleConv(256, 512);         self.pool4 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(512, 1024)
        self.up4  = nn.ConvTranspose2d(1024, 512, 2, stride=2); self.dec4 = DoubleConv(512, 512)
        self.up3  = nn.ConvTranspose2d(512,  256, 2, stride=2); self.dec3 = DoubleConv(256, 256)
        self.up2  = nn.ConvTranspose2d(256,  128, 2, stride=2); self.dec2 = DoubleConv(128, 128)
        self.up1  = nn.ConvTranspose2d(128,  64,  2, stride=2); self.dec1 = DoubleConv(64,  64)
        self.seg_head   = nn.Conv2d(64, num_classes, 1)
        self.depth_head = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2)); e4 = self.enc4(self.pool3(e3))
        b  = self.bottleneck(self.pool4(e4))
        d4 = self.dec4(self.up4(b));  d3 = self.dec3(self.up3(d4))
        d2 = self.dec2(self.up2(d3)); d1 = self.dec1(self.up1(d2))
        return self.seg_head(d1), self.depth_head(d1)


class ResUNetMTL(nn.Module):
    def __init__(self, in_channels=3, num_classes=14):
        super().__init__()
        self.enc1 = ResBlock(in_channels, 64);  self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ResBlock(64,  128);         self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ResBlock(128, 256);         self.pool3 = nn.MaxPool2d(2)
        self.enc4 = ResBlock(256, 512);         self.pool4 = nn.MaxPool2d(2)
        self.bottleneck = ResBlock(512, 1024)
        self.up4  = nn.ConvTranspose2d(1024, 512, 2, stride=2); self.dec4 = ResBlock(1024, 512)
        self.up3  = nn.ConvTranspose2d(512,  256, 2, stride=2); self.dec3 = ResBlock(512,  256)
        self.up2  = nn.ConvTranspose2d(256,  128, 2, stride=2); self.dec2 = ResBlock(256,  128)
        self.up1  = nn.ConvTranspose2d(128,  64,  2, stride=2); self.dec1 = ResBlock(128,  64)
        self.seg_head   = nn.Conv2d(64, num_classes, 1)
        self.depth_head = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2)); e4 = self.enc4(self.pool3(e3))
        b  = self.bottleneck(self.pool4(e4))
        d4 = self.dec4(torch.cat([self.up4(b),  e4], 1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.seg_head(d1), self.depth_head(d1)


# ==============================================================================
# 5. PLOT HELPERS — produce the four mandatory per-model submission plots
# ==============================================================================
def _save_submission_plots(history, model_name):
    """
    Saves the four plots required for submission into the correct subfolder:
        losses.png, mIOU_plot.png, RMSE_plot.png
    and a placeholder qualitative_results.png (filled in later by test_and_visualize).
    """
    sub_dir = Config.SUBMISSION_FOLDER[model_name]
    epochs  = range(1, len(history['train_loss']) + 1)

    # ---- losses.png ----
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history['train_loss'],      label='Train Combined',       linewidth=2)
    ax.plot(epochs, history['val_loss'],        label='Val Combined',         linewidth=2)
    ax.plot(epochs, history['train_loss_seg'],  label='Train Seg (Scaled)',   linestyle='--')
    ax.plot(epochs, history['val_loss_seg'],    label='Val Seg (Scaled)',     linestyle='--')
    ax.plot(epochs, history['train_loss_depth'],label='Train Depth (Scaled)', linestyle=':')
    ax.plot(epochs, history['val_loss_depth'],  label='Val Depth (Scaled)',   linestyle=':')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.set_title(f'Training & Validation Losses — {model_name}')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(sub_dir, 'losses.png'), dpi=150)
    plt.close(fig)

    # ---- mIOU_plot.png ----
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, history['val_miou'], color='green', linewidth=2, marker='o', markersize=3)
    ax.set_xlabel('Epoch'); ax.set_ylabel('mIoU')
    ax.set_title(f'Validation mIoU — {model_name}')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(sub_dir, 'mIOU_plot.png'), dpi=150)
    plt.close(fig)

    # ---- RMSE_plot.png ----
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, history['val_rmse'], color='red', linewidth=2, marker='o', markersize=3)
    ax.set_xlabel('Epoch'); ax.set_ylabel('RMSE')
    ax.set_title(f'Validation Depth RMSE — {model_name}')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(sub_dir, 'RMSE_plot.png'), dpi=150)
    plt.close(fig)


def _save_full_curves(history, model_name):
    """
    Saves the original 4-panel combined curve plot into not_for_submission.
    """
    epochs = range(1, len(history['train_loss']) + 1)
    fig, axs = plt.subplots(1, 4, figsize=(24, 5))
    fig.suptitle(f'Training Curves: {model_name} (Depth Scaled x{Config.LAMBDA_DEPTH})', fontsize=16)

    axs[0].plot(epochs, history['train_loss'], label='Train')
    axs[0].plot(epochs, history['val_loss'],   label='Validation')
    axs[0].set_title('Combined Loss'); axs[0].legend()

    axs[1].plot(epochs, history['train_loss_seg'],   label='Train Seg (Scaled)',   linestyle='--')
    axs[1].plot(epochs, history['val_loss_seg'],     label='Val Seg (Scaled)',     linestyle='--')
    axs[1].plot(epochs, history['train_loss_depth'], label='Train Depth (Scaled)')
    axs[1].plot(epochs, history['val_loss_depth'],   label='Val Depth (Scaled)')
    axs[1].set_title('Individual Losses (Scaled)'); axs[1].legend()

    axs[2].plot(epochs, history['val_miou'], color='green', label='Val mIoU')
    axs[2].set_title('Segmentation mIoU'); axs[2].legend()

    axs[3].plot(epochs, history['val_rmse'], color='red', label='Val RMSE')
    axs[3].set_title('Depth RMSE'); axs[3].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(Config.CURVES_FULL_DIR, f"{model_name}_full_curves.png"), dpi=150)
    plt.close()


# ==============================================================================
# 6. TRAINING ENGINE
# ==============================================================================
def train_model(model, model_name, train_loader, val_loader):
    print(f"\n[{model_name}] Initialising Training...")
    model = model.to(Config.DEVICE)

    wandb.init(project="Multi-Task-Learning-Assignment", name=model_name, config={
        "learning_rate":    Config.LR,
        "epochs":           Config.EPOCHS,
        "batch_size":       Config.BATCH_SIZE,
        "architecture":     model_name,
        "lambda_seg":       Config.LAMBDA_SEG,
        "lambda_depth":     Config.LAMBDA_DEPTH,
        "optimizer":        "AdamW",
        "data_augmentation":"Horizontal Flips (50%)",
    })

    criterion_seg   = nn.CrossEntropyLoss()
    criterion_depth = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=Config.LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                                     patience=Config.PATIENCE_LR)
    epochs_no_improve = 0
    best_val_loss     = float('inf')

    history = {
        'train_loss': [], 'val_loss': [],
        'train_loss_seg': [], 'train_loss_depth': [],
        'val_loss_seg':   [], 'val_loss_depth':   [],
        'val_miou': [],       'val_rmse': [],
    }

    for epoch in range(Config.EPOCHS):
        current_lr = optimizer.param_groups[0]['lr']

        # -- TRAIN --
        model.train()
        train_losses, train_losses_seg, train_losses_depth = [], [], []

        for imgs, segs, depths in train_loader:
            imgs, segs, depths = (imgs.to(Config.DEVICE),
                                  segs.to(Config.DEVICE),
                                  depths.to(Config.DEVICE))
            optimizer.zero_grad()
            pred_segs, pred_depths = model(imgs)

            loss_seg_raw   = criterion_seg(pred_segs, segs)
            loss_depth_raw = criterion_depth(pred_depths, depths)
            loss = Config.LAMBDA_SEG * loss_seg_raw + Config.LAMBDA_DEPTH * loss_depth_raw

            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            train_losses_seg.append((Config.LAMBDA_SEG   * loss_seg_raw).item())
            train_losses_depth.append((Config.LAMBDA_DEPTH * loss_depth_raw).item())

        # -- VALIDATE --
        model.eval()
        val_losses, val_losses_seg, val_losses_depth = [], [], []
        val_mious, val_rmses = [], []

        with torch.no_grad():
            for imgs, segs, depths in val_loader:
                imgs, segs, depths = (imgs.to(Config.DEVICE),
                                      segs.to(Config.DEVICE),
                                      depths.to(Config.DEVICE))
                pred_segs, pred_depths = model(imgs)

                loss_seg_raw   = criterion_seg(pred_segs, segs)
                loss_depth_raw = criterion_depth(pred_depths, depths)
                loss = Config.LAMBDA_SEG * loss_seg_raw + Config.LAMBDA_DEPTH * loss_depth_raw

                val_losses.append(loss.item())
                val_losses_seg.append((Config.LAMBDA_SEG   * loss_seg_raw).item())
                val_losses_depth.append((Config.LAMBDA_DEPTH * loss_depth_raw).item())

                val_mious.append(calculate_miou(pred_segs, segs, Config.NUM_CLASSES))
                val_rmses.append(calculate_rmse(pred_depths, depths))

        # Aggregate
        e_train_loss  = np.mean(train_losses)
        e_train_seg   = np.mean(train_losses_seg)
        e_train_depth = np.mean(train_losses_depth)
        e_val_loss    = np.mean(val_losses)
        e_val_seg     = np.mean(val_losses_seg)
        e_val_depth   = np.mean(val_losses_depth)
        e_val_miou    = np.mean(val_mious)
        e_val_rmse    = np.mean(val_rmses)

        for k, v in zip(
            ['train_loss','val_loss','train_loss_seg','train_loss_depth',
             'val_loss_seg','val_loss_depth','val_miou','val_rmse'],
            [e_train_loss, e_val_loss, e_train_seg, e_train_depth,
             e_val_seg, e_val_depth, e_val_miou, e_val_rmse]
        ):
            history[k].append(v)

        print(f"Epoch {epoch+1:02d}/{Config.EPOCHS} [LR: {current_lr:.6f}]")
        print(f"  Train  Comb: {e_train_loss:.4f} | Seg: {e_train_seg:.4f} | Depth: {e_train_depth:.4f}")
        print(f"  Val    Comb: {e_val_loss:.4f}   | Seg: {e_val_seg:.4f}   | Depth: {e_val_depth:.4f}"
              f"   || mIoU: {e_val_miou:.4f} | RMSE: {e_val_rmse:.4f}")

        wandb.log({
            "Learning Rate":              current_lr,
            "Train Loss Combined":        e_train_loss,
            "Val Loss Combined":          e_val_loss,
            "Train Loss Seg (Scaled)":    e_train_seg,
            "Val Loss Seg (Scaled)":      e_val_seg,
            "Train Loss Depth (Scaled)":  e_train_depth,
            "Val Loss Depth (Scaled)":    e_val_depth,
            "Validation mIoU":            e_val_miou,
            "Validation RMSE":            e_val_rmse,
        })

        scheduler.step(e_val_loss)

        if e_val_loss < best_val_loss:
            best_val_loss     = e_val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(),
                       os.path.join(Config.MODELS_DIR, f"{model_name}_best.pth"))
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= Config.PATIENCE_ES:
                print(f"--> Early stopping triggered for {model_name} after {epoch+1} epochs!")
                break

    wandb.finish()

    # Save plots
    _save_submission_plots(history, model_name)   # → for_submission/<arch>/
    _save_full_curves(history, model_name)        # → not_for_submission/full_training_curves/

    return history


# ==============================================================================
# 7. TEST, QUALITATIVE RESULTS & INDIVIDUAL SAMPLE VISUALIZATIONS
# ==============================================================================
def test_and_visualize(model, model_name, test_loader, vis_loader):
    print(f"\n[{model_name}] Running Test Metrics & Visualisation...")
    model.load_state_dict(
        torch.load(os.path.join(Config.MODELS_DIR, f"{model_name}_best.pth")))
    model = model.to(Config.DEVICE)
    model.eval()

    sub_dir   = Config.SUBMISSION_FOLDER[model_name]
    extra_dir = os.path.join(Config.SAMPLE_VIS_DIR, model_name)
    os.makedirs(extra_dir, exist_ok=True)

    # ---- Full test-set metrics ----
    test_mious, test_rmses = [], []
    with torch.no_grad():
        for imgs, segs, depths in test_loader:
            imgs, segs, depths = (imgs.to(Config.DEVICE),
                                  segs.to(Config.DEVICE),
                                  depths.to(Config.DEVICE))
            pred_segs, pred_depths = model(imgs)
            test_mious.append(calculate_miou(pred_segs, segs, Config.NUM_CLASSES))
            test_rmses.append(calculate_rmse(pred_depths, depths))

    final_miou = np.mean(test_mious)
    final_rmse = np.mean(test_rmses)
    print(f"  --> Test mIoU: {final_miou:.4f} | Test RMSE: {final_rmse:.4f}")

    # Save numeric results → not_for_submission
    with open(os.path.join(Config.EXTRA_DIR, f"{model_name}_test_results.txt"), "w") as f:
        f.write(f"Test mIoU: {final_miou:.4f}\n")
        f.write(f"Test RMSE: {final_rmse:.4f}\n")

    # ---- Collect up to 10 samples for qualitative grids ----
    all_orig, all_gt_seg, all_pr_seg, all_gt_depth, all_pr_depth = [], [], [], [], []

    with torch.no_grad():
        for imgs, segs, depths in vis_loader:
            imgs, segs, depths = (imgs.to(Config.DEVICE),
                                  segs.to(Config.DEVICE),
                                  depths.to(Config.DEVICE))
            pred_segs, pred_depths = model(imgs)

            for i in range(imgs.size(0)):
                all_orig.append(imgs[i].cpu().permute(1, 2, 0).numpy())
                all_gt_seg.append(segs[i].cpu().numpy())
                all_pr_seg.append(torch.argmax(pred_segs[i], dim=0).cpu().numpy())
                all_gt_depth.append(depths[i, 0].cpu().numpy())
                all_pr_depth.append(pred_depths[i, 0].cpu().numpy())

    n_samples = len(all_orig)

    # ---- FOR SUBMISSION: qualitative_results.png — all samples in one figure ----
    # Layout: each row = one sample, 5 columns
    fig = plt.figure(figsize=(22, 4 * n_samples))
    col_titles = ["Original Image", "GT Mask", "Pred Mask", "GT Depth", "Pred Depth"]

    for row, (orig, gt_seg, pr_seg, gt_d, pr_d) in enumerate(
            zip(all_orig, all_gt_seg, all_pr_seg, all_gt_depth, all_pr_depth)):

        axes = [fig.add_subplot(n_samples, 5, row * 5 + col + 1) for col in range(5)]

        axes[0].imshow(orig)
        axes[1].imshow(gt_seg, cmap='nipy_spectral', vmin=0, vmax=Config.NUM_CLASSES - 1)
        axes[2].imshow(pr_seg, cmap='nipy_spectral', vmin=0, vmax=Config.NUM_CLASSES - 1)
        axes[3].imshow(gt_d,   cmap='jet', vmin=0, vmax=1)
        axes[4].imshow(pr_d,   cmap='jet', vmin=0, vmax=1)

        for ax in axes: ax.axis('off')
        if row == 0:
            for ax, title in zip(axes, col_titles):
                ax.set_title(title, fontsize=13, fontweight='bold', pad=8)

        axes[0].set_ylabel(f"Sample {row + 1}", fontsize=10, rotation=90, labelpad=4)

    fig.suptitle(f"Qualitative Results — {model_name}", fontsize=16, fontweight='bold', y=1.002)
    fig.tight_layout()
    fig.savefig(os.path.join(sub_dir, 'qualitative_results.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ---- NOT FOR SUBMISSION: individual sample PNGs (one file per sample) ----
    for count, (orig, gt_seg, pr_seg, gt_d, pr_d) in enumerate(
            zip(all_orig, all_gt_seg, all_pr_seg, all_gt_depth, all_pr_depth)):

        fig, axs = plt.subplots(1, 5, figsize=(22, 5))
        fig.suptitle(f"Model: {model_name} | Test Sample #{count + 1}",
                     fontsize=16, fontweight='bold')

        axs[0].imshow(orig);                                              axs[0].set_title("Original Image",    pad=12, fontsize=13)
        axs[1].imshow(gt_seg, cmap='nipy_spectral',
                      vmin=0, vmax=Config.NUM_CLASSES - 1);               axs[1].set_title("GT Mask",           pad=12, fontsize=13)
        axs[2].imshow(pr_seg, cmap='nipy_spectral',
                      vmin=0, vmax=Config.NUM_CLASSES - 1);               axs[2].set_title("Pred Mask",         pad=12, fontsize=13)
        axs[3].imshow(gt_d,   cmap='jet', vmin=0, vmax=1);               axs[3].set_title("GT Depth",          pad=12, fontsize=13)
        axs[4].imshow(pr_d,   cmap='jet', vmin=0, vmax=1);               axs[4].set_title("Pred Depth",        pad=12, fontsize=13)

        for ax in axs: ax.axis('off')
        fig.tight_layout()
        fig.subplots_adjust(top=0.85)
        fig.savefig(os.path.join(extra_dir, f"sample_{count + 1}.png"),
                    dpi=150, bbox_inches='tight')
        plt.close(fig)

    print(f"  Saved qualitative_results.png → {sub_dir}")
    print(f"  Saved {n_samples} individual samples → {extra_dir}")


# ==============================================================================
# 8. COMPARISON PLOTS
# ==============================================================================
def save_comparison_plots(all_histories):
    """
    Produces two comparison PNGs into for_submission/comparisons/:
        comparison_plots_if_any.png   — metric curves for all models overlaid
        comparison_results_if_any.png — bar chart of final test metrics
    """
    model_names  = list(all_histories.keys())
    colors       = ['tab:blue', 'tab:orange', 'tab:green']
    compare_dir  = Config.SUB_COMPARE_DIR

    # ---- comparison_plots_if_any.png : overlaid val mIoU & RMSE curves ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Model Comparison — Validation Metrics', fontsize=15, fontweight='bold')

    for name, color in zip(model_names, colors):
        h      = all_histories[name]
        epochs = range(1, len(h['val_miou']) + 1)
        ax1.plot(epochs, h['val_miou'],  label=name, color=color, linewidth=2)
        ax2.plot(epochs, h['val_rmse'],  label=name, color=color, linewidth=2)

    ax1.set_xlabel('Epoch'); ax1.set_ylabel('mIoU');  ax1.set_title('Validation mIoU')
    ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('RMSE');  ax2.set_title('Validation RMSE')
    ax2.legend(); ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(compare_dir, 'comparison_plots_if_any.png'), dpi=150)
    plt.close(fig)

    # ---- comparison_results_if_any.png : bar chart of best val mIoU & min val RMSE ----
    best_mious = [max(all_histories[n]['val_miou']) for n in model_names]
    best_rmses = [min(all_histories[n]['val_rmse']) for n in model_names]

    x      = np.arange(len(model_names))
    width  = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Model Comparison — Best Validation Results', fontsize=15, fontweight='bold')

    bars1 = ax1.bar(x, best_mious, width, color=colors)
    ax1.set_xticks(x); ax1.set_xticklabels(
        [n.replace('_MTL_UNet','').replace('_',' ') for n in model_names], fontsize=9)
    ax1.set_ylabel('Best Val mIoU'); ax1.set_title('Best Validation mIoU')
    ax1.bar_label(bars1, fmt='%.4f', padding=3)
    ax1.grid(True, axis='y', alpha=0.3)

    bars2 = ax2.bar(x, best_rmses, width, color=colors)
    ax2.set_xticks(x); ax2.set_xticklabels(
        [n.replace('_MTL_UNet','').replace('_',' ') for n in model_names], fontsize=9)
    ax2.set_ylabel('Min Val RMSE'); ax2.set_title('Minimum Validation RMSE')
    ax2.bar_label(bars2, fmt='%.4f', padding=3)
    ax2.grid(True, axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(compare_dir, 'comparison_results_if_any.png'), dpi=150)
    plt.close(fig)

    print(f"\nComparison plots saved to {compare_dir}")


# ==============================================================================
# 9. MAIN EXECUTION
# ==============================================================================
def main():
    wandb.login(key=Config.WANDB_API_KEY)

    if not os.path.exists(Config.DATASET_PATH):
        print(f"ERROR: Dataset path '{Config.DATASET_PATH}' not found!")
        return

    # Load data
    full_train_dataset = MTLDataset(Config.DATASET_PATH, split='train')
    test_dataset       = MTLDataset(Config.DATASET_PATH, split='test')

    val_size   = int(len(full_train_dataset) * Config.VAL_SPLIT)
    train_size = len(full_train_dataset) - val_size
    train_subset, val_subset = random_split(full_train_dataset, [train_size, val_size])

    class SplitDataset(Dataset):
        def __init__(self, subset, split):
            self.subset = subset
            self.split  = split
        def __len__(self): return len(self.subset)
        def __getitem__(self, idx):
            self.subset.dataset.split = self.split
            return self.subset[idx]

    train_dataset = SplitDataset(train_subset, split='train')
    val_dataset   = SplitDataset(val_subset,   split='val')

    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE,
                              shuffle=True, drop_last=True)
    val_loader   = DataLoader(val_dataset,   batch_size=Config.BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(test_dataset,  batch_size=4,                 shuffle=False)

    # Fixed random visualisation subset (same 10 samples for all models)
    random_indices = random.sample(range(len(test_dataset)), min(10, len(test_dataset)))
    vis_loader = DataLoader(Subset(test_dataset, random_indices),
                            batch_size=10, shuffle=False)

    models_to_run = {
        "Vanilla_MTL_UNet":  VanillaUNetMTL(num_classes=Config.NUM_CLASSES),
        "NoSkip_MTL_UNet":   NoSkipUNetMTL( num_classes=Config.NUM_CLASSES),
        "ResBlock_MTL_UNet": ResUNetMTL(    num_classes=Config.NUM_CLASSES),
    }

    all_histories = {}
    for name, model in models_to_run.items():
        history = train_model(model, name, train_loader, val_loader)
        test_and_visualize(model, name, test_loader, vis_loader)
        all_histories[name] = history

    # Comparison plots (needs all three histories)
    save_comparison_plots(all_histories)

    # ---- Zip both top-level output directories for easy download ----
    print("\nZipping output directories...")
    shutil.make_archive('For_Submission',     'zip', Config.SUBMISSION_DIR)
    shutil.make_archive('Not_For_Submission', 'zip', Config.EXTRA_DIR)
    print("Done!  'For_Submission.zip' and 'Not_For_Submission.zip' are ready.")

    # Print final directory structure
    print("\nFinal output layout:")
    for root, dirs, files in os.walk(Config.OUTPUT_DIR):
        level = root.replace(Config.OUTPUT_DIR, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f"{indent}{os.path.basename(root)}/")
        sub_indent = ' ' * 2 * (level + 1)
        for f in files:
            print(f"{sub_indent}{f}")


if __name__ == "__main__":
    main()