"""
train.py
========
Trains Faster RCNN (axis-aligned or OBB) on the Scene Text dataset.

Visualizations are saved periodically during training:
  - Objectness heatmaps (GIF: how objectness evolves across FPN levels over training)
  - RPN proposals (GIF: how proposals evolve over training)
  - BBox assignments (static PNG: pos/neg anchor visualization)
  - ROI head outputs (GIF: proposal → final box over training)
  - Training loss curves (PNG: saved after training)

Usage:
  python train.py --config config/st.yaml           # axis-aligned HP set 1
  python train.py --config config/st_hp2.yaml       # axis-aligned HP set 2
  python train.py --config config/st_obb.yaml       # OBB regression
  python train.py --config config/st_obb_multibin.yaml  # OBB multi-bin
"""

import torch
import argparse
import os
import json
import math
import numpy as np
import cv2
import yaml
import random
# tqdm removed — printing epoch summaries instead
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import imageio

from dataset.st import SceneTextDataset
from torch.utils.data.dataloader import DataLoader

import detection
from detection.faster_rcnn import FastRCNNPredictor, OBBFastRCNNPredictor, obb_fasterrcnn_resnet50_fpn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Using device: {device}")


# ============================================================
# Collate
# ============================================================

def collate_function(data):
    return tuple(zip(*data))


# ============================================================
# Augmentation helpers  (applied in training loop, CPU side)
# ============================================================

def augment_batch(images, targets):
    """
    Apply random H-flip and color jitter to a training batch.
    Boxes are kept as float tensors on CPU at this stage.
    """
    import torchvision.transforms.functional as TF
    out_images, out_targets = [], []
    for img, tgt in zip(images, targets):
        # img: C×H×W float tensor in [0,1]
        C, H, W = img.shape

        # ── Random horizontal flip ──
        if random.random() < 0.5:
            img = TF.hflip(img)
            boxes = tgt['bboxes'].clone()
            if boxes.numel() > 0:
                x1 = boxes[:, 0].clone()
                x2 = boxes[:, 2].clone()
                boxes[:, 0] = W - x2
                boxes[:, 2] = W - x1
            tgt = {**tgt, 'bboxes': boxes}
            if 'angles' in tgt:
                # mirror angle: theta -> pi - theta
                tgt = {**tgt, 'angles': (math.pi - tgt['angles']).clamp(0, math.pi - 1e-6)}

        # ── Color jitter (brightness + contrast) ──
        if random.random() < 0.8:
            brightness = random.uniform(0.7, 1.3)
            contrast   = random.uniform(0.7, 1.3)
            img = TF.adjust_brightness(img, brightness)
            img = TF.adjust_contrast(img, contrast)
            img = img.clamp(0.0, 1.0)

        out_images.append(img)
        out_targets.append(tgt)
    return out_images, out_targets


# ============================================================
# Visualization helpers
# ============================================================

COLORMAP_JET = cv2.COLORMAP_JET


def tensor_to_bgr(im_tensor):
    """Convert CHW float tensor [0,1] → HWC uint8 BGR numpy."""
    im_np = im_tensor.permute(1, 2, 0).cpu().numpy()
    im_np = np.clip(im_np * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(im_np, cv2.COLOR_RGB2BGR)


def draw_boxes(img_bgr, boxes, color, thickness=2, max_boxes=None):
    """Draw axis-aligned boxes on BGR image."""
    img = img_bgr.copy()
    if max_boxes is not None:
        boxes = boxes[:max_boxes]
    for box in boxes:
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    return img


def draw_anchors(img_bgr, pos_anchors, neg_anchors, max_per_class=10):
    """Draw positive (green) and negative (red) anchors."""
    img = img_bgr.copy()
    h, w = img.shape[:2]

    def clip_box(box):
        x1, y1, x2, y2 = box
        return (max(0, int(x1)), max(0, int(y1)),
                min(w - 1, int(x2)), min(h - 1, int(y2)))

    if len(pos_anchors) > max_per_class:
        np.random.shuffle(pos_anchors)
        
    for box in pos_anchors[:max_per_class]:
        x1, y1, x2, y2 = clip_box(box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)   # green

    if len(neg_anchors) > max_per_class:
        np.random.shuffle(neg_anchors)
        
    for box in neg_anchors[:max_per_class]:
        x1, y1, x2, y2 = clip_box(box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)   # red

    # Legend
    cv2.putText(img, "POS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 0), 2)
    cv2.putText(img, "NEG", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 255), 2)
    return img


def objectness_heatmap_frame(im_bgr, objectness_logits_per_level, step_label):
    """
    Create a visualization showing objectness heatmaps for all FPN levels.
    Returns a single image tiled with: original | level0 | level1 | ... | levelN
    """
    h, w = im_bgr.shape[:2]
    n_levels = len(objectness_logits_per_level)

    panels = [im_bgr]
    for lvl_idx, logits in enumerate(objectness_logits_per_level):
        # logits shape: (N, num_anchors, H_feat, W_feat) – single image
        prob = torch.sigmoid(logits[0])          # (num_anchors, H, W)
        heat = prob.max(0).values.numpy()        # (H, W)

        # Normalize to [0,255]
        heat_norm = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
        heat_u8 = (heat_norm * 255).astype(np.uint8)

        # Resize to original image size
        heat_resized = cv2.resize(heat_u8, (w, h), interpolation=cv2.INTER_LINEAR)
        heat_color = cv2.applyColorMap(heat_resized, COLORMAP_JET)

        # Blend with original
        blend = cv2.addWeighted(im_bgr, 0.5, heat_color, 0.5, 0)
        cv2.putText(blend, f"L{lvl_idx}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)
        panels.append(blend)

    # Tile horizontally
    tile = np.concatenate(panels, axis=1)

    # Add step label
    label_bar = np.zeros((30, tile.shape[1], 3), dtype=np.uint8)
    cv2.putText(label_bar, step_label, (5, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)
    return np.concatenate([label_bar, tile], axis=0)


def proposals_frame(im_bgr, proposals, step_label, max_proposals=50):
    """Create a frame showing top proposals on the image."""
    img = im_bgr.copy()
    if len(proposals) > 0:
        # Sort by proposal score (if available) – here just take first max_proposals
        for box in proposals[:max_proposals]:
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 128, 0), 1)

    label_bar = np.zeros((30, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(label_bar, f"{step_label} | {len(proposals)} props",
                (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return np.concatenate([label_bar, img], axis=0)


def roi_output_frame(im_bgr, rpn_proposals, final_boxes, final_scores, final_labels,
                     idx2label, step_label, max_boxes=30):
    """
    Create a frame showing:
      - RPN proposals in blue
      - Final ROI head boxes in green with score text
    """
    img = im_bgr.copy()

    def box_iou(b1, b2):
        x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        a1 = (b1[2]-b1[0])*(b1[3]-b1[1])
        a2 = (b2[2]-b2[0])*(b2[3]-b2[1])
        return inter / (a1 + a2 - inter + 1e-6)

    # Draw final detections (green with score) and their matched proposals (blue)
    for i, final_b in enumerate(final_boxes[:max_boxes]):
        best_p = None; best_iou = -1
        for p in rpn_proposals:
            iou = box_iou(final_b, p)
            if iou > best_iou:
                best_iou = iou; best_p = p
        
        if best_p is not None:
            px1, py1, px2, py2 = int(best_p[0]), int(best_p[1]), int(best_p[2]), int(best_p[3])
            cv2.rectangle(img, (px1, py1), (px2, py2), (255, 100, 0), 1)   # blue
            cx_p, cy_p = int((px1 + px2) / 2), int((py1 + py2) / 2)
            
            fx1, fy1, fx2, fy2 = int(final_b[0]), int(final_b[1]), int(final_b[2]), int(final_b[3])
            cv2.rectangle(img, (fx1, fy1), (fx2, fy2), (0, 220, 0), 2)     # green
            cx_f, cy_f = int((fx1 + fx2) / 2), int((fy1 + fy2) / 2)
            
            # Connect centers to show offset
            cv2.line(img, (cx_p, cy_p), (cx_f, cy_f), (255, 255, 255), 1, cv2.LINE_AA)

            if i < len(final_scores) and i < len(final_labels):
                score = final_scores[i] if hasattr(final_scores[i], 'item') else final_scores[i]
                label = final_labels[i] if hasattr(final_labels[i], 'item') else final_labels[i]
                lname = idx2label.get(int(label), str(label))
                text = f"{lname}:{score:.2f}"
                cv2.putText(img, text, (fx1, max(fy1 - 4, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1)

    # Legend
    cv2.putText(img, "PROP (blue) -> FINAL (green)", (5, img.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    label_bar = np.zeros((30, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(label_bar, step_label, (5, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return np.concatenate([label_bar, img], axis=0)


def frames_to_gif(frames, output_path, fps=2):
    """Save a list of BGR numpy frames as a GIF."""
    if not frames:
        return
    rgb_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
    # Ensure all frames same size (pad/crop if needed)
    target_h = max(f.shape[0] for f in rgb_frames)
    target_w = max(f.shape[1] for f in rgb_frames)
    padded = []
    for f in rgb_frames:
        ph = target_h - f.shape[0]
        pw = target_w - f.shape[1]
        f_pad = np.pad(f, ((0, ph), (0, pw), (0, 0)), mode='constant')
        padded.append(f_pad)
    duration = 1.0 / fps
    imageio.mimsave(output_path, padded, duration=duration, loop=0)
    print(f"[VIS] Saved GIF: {output_path}")


# ============================================================
# Quick evaluation helpers (per-epoch mAP / P / R on val batch)
# ============================================================

def _aabb_iou(b1, b2):
    """Axis-aligned IoU between two [x1,y1,x2,y2] boxes."""
    x1 = max(b1[0], b2[0]);  y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2]);  y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-8)


def _compute_map_quick(all_preds, all_gts, iou_threshold=0.5):
    """Lightweight 11-point interpolated mAP across all classes."""
    all_labels = sorted({lbl for gts in all_gts for lbl, boxes in gts.items() if boxes})
    aps = []
    for label in all_labels:
        cls_dets = sorted(
            [(im_idx, det)
             for im_idx, im_dets in enumerate(all_preds)
             if label in im_dets
             for det in im_dets[label]],
            key=lambda k: -k[1][-1])
        num_gts = sum(len(g.get(label, [])) for g in all_gts)
        if num_gts == 0:
            continue
        gt_matched = [[False] * len(g.get(label, [])) for g in all_gts]
        tp = np.zeros(len(cls_dets))
        fp = np.zeros(len(cls_dets))
        for di, (im_idx, dpred) in enumerate(cls_dets):
            best_iou, best_j = -1.0, -1
            for j, gt in enumerate(all_gts[im_idx].get(label, [])):
                iou = _aabb_iou(dpred[:-1], gt)
                if iou > best_iou:
                    best_iou = iou;  best_j = j
            if best_iou >= iou_threshold and best_j >= 0 and not gt_matched[im_idx][best_j]:
                tp[di] = 1;  gt_matched[im_idx][best_j] = True
            else:
                fp[di] = 1
        tpc = np.cumsum(tp);  fpc = np.cumsum(fp)
        rec  = tpc / num_gts
        prec = tpc / np.maximum(tpc + fpc, 1e-8)
        ap = sum(float(prec[rec >= t].max()) if (rec >= t).any() else 0.0
                 for t in np.arange(0.0, 1.01, 0.1)) / 11.0
        aps.append(ap)
    return float(np.mean(aps)) if aps else 0.0


def quick_eval_on_batch(model, val_images, val_targets, idx2label):
    """
    Run AABB mAP / Precision / Recall on the fixed 5-image val batch.
    Uses axis-aligned IoU @ 0.5 (fast proxy; full rotated eval is in evaluate_obb.py).
    Returns dict with 'map', 'precision', 'recall'.
    """
    model.eval()
    all_labels = sorted({
        idx2label[int(l)]
        for t in val_targets
        for l in t['labels'].tolist()
        if idx2label.get(int(l), '') not in ('', 'background')
    })

    all_preds = []
    all_gts   = []

    with torch.no_grad():
        for img, tgt in zip(val_images, val_targets):
            out = model([img], None)[0]

            pred_det = {l: [] for l in all_labels}
            gt_det   = {l: [] for l in all_labels}

            for box, score, lbl in zip(
                    out['boxes'].cpu().numpy(),
                    out['scores'].cpu().numpy(),
                    out['labels'].cpu().numpy()):
                n = idx2label.get(int(lbl), '')
                if n and n in pred_det:
                    pred_det[n].append([*box.tolist(), float(score)])

            boxes  = tgt.get('bboxes', tgt.get('boxes'))
            labels = tgt['labels']
            for box, lbl in zip(boxes, labels):
                n = idx2label.get(int(lbl), '')
                if n and n in gt_det:
                    b = box.tolist() if hasattr(box, 'tolist') else list(box)
                    gt_det[n].append(b)

            all_preds.append(pred_det)
            all_gts.append(gt_det)

    map_val = _compute_map_quick(all_preds, all_gts)

    # Macro precision & recall @ IoU=0.5
    total_tp = total_fp = total_fn = 0
    for lbl in all_labels:
        cls_dets = sorted(
            [(ii, d) for ii, p in enumerate(all_preds) if lbl in p for d in p[lbl]],
            key=lambda k: -k[1][-1])
        gt_matched = [[False] * len(g.get(lbl, [])) for g in all_gts]
        tp_cls = 0
        for ii, dp in cls_dets:
            best_iou, best_j = -1.0, -1
            for j, gt in enumerate(all_gts[ii].get(lbl, [])):
                iou = _aabb_iou(dp[:-1], gt)
                if iou > best_iou:
                    best_iou = iou;  best_j = j
            if best_iou >= 0.5 and best_j >= 0 and not gt_matched[ii][best_j]:
                tp_cls += 1;  gt_matched[ii][best_j] = True
                total_tp += 1
            else:
                total_fp += 1
        total_fn += sum(len(g.get(lbl, [])) for g in all_gts) - tp_cls

    precision = total_tp / (total_tp + total_fp + 1e-8)
    recall    = total_tp / (total_tp + total_fn + 1e-8)

    model.train()
    return {'map': map_val, 'precision': float(precision), 'recall': float(recall)}


def plot_training_curves(log, output_dir, task_name):
    """Plot and save training loss curves, and mAP/P/R if available."""
    epochs = [e['epoch'] for e in log]
    has_map = any('map' in e for e in log)
    has_angle = any('angle' in e for e in log)

    # ── Loss subplots ──────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    loss_keys = ['rpn_cls', 'rpn_loc', 'frcnn_cls', 'frcnn_loc']
    titles = ['RPN Classification Loss', 'RPN Localization Loss',
              'FRCNN Classification Loss', 'FRCNN Localization Loss']
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']

    for ax, key, title, color in zip(axes, loss_keys, titles, colors):
        vals = [e.get(key, 0) for e in log]
        ax.plot(epochs, vals, color=color, linewidth=2, marker='o', markersize=4)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.grid(True, alpha=0.3)
        ax.set_facecolor('#f8f9fa')

    plt.suptitle(f'Training Curves — {task_name}', fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()

    out_path = os.path.join(output_dir, 'training_curves.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[VIS] Saved training curves: {out_path}")

    # ── mAP / Precision / Recall subplot ──────────────────
    if has_map:
        fig3, axes3 = plt.subplots(1, 3, figsize=(18, 5))
        metrics = [
            ('map',       'mAP @ IoU=0.5',  '#8e44ad'),
            ('precision', 'Precision',       '#2980b9'),
            ('recall',    'Recall',          '#27ae60'),
        ]
        for ax, (key, title, color) in zip(axes3, metrics):
            vals = [e.get(key, float('nan')) for e in log]
            ax.plot(epochs, vals, color=color, linewidth=2, marker='o', markersize=5)
            ax.set_title(title, fontsize=13, fontweight='bold')
            ax.set_xlabel('Epoch')
            ax.set_ylim(0, 1.05)
            ax.grid(True, alpha=0.3)
            ax.set_facecolor('#f8f9fa')
        plt.suptitle(f'mAP / Precision / Recall — {task_name}',
                     fontsize=14, fontweight='bold', y=1.01)
        plt.tight_layout()
        map_path = os.path.join(output_dir, 'map_precision_recall_curves.png')
        plt.savefig(map_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[VIS] Saved mAP/P/R curves: {map_path}")

    # ── Angle loss subplot (OBB) ───────────────────────────
    if has_angle:
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        angle_vals = [e.get('angle', 0) for e in log]
        ax2.plot(epochs, angle_vals, color='#9b59b6', linewidth=2,
                 marker='o', markersize=4, label='Angle Loss')
        ax2.set_title('Angle Prediction Loss', fontsize=13, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        angle_path = os.path.join(output_dir, 'angle_loss_curve.png')
        plt.savefig(angle_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[VIS] Saved angle loss curve: {angle_path}")


# ============================================================
# Model builder
# ============================================================

def build_model(config, device):
    """Build either axis-aligned or OBB Faster RCNN from config."""
    dataset_config = config['dataset_params']
    train_config = config['train_params']

    use_obb = train_config.get('use_obb', False)
    num_classes = dataset_config['num_classes']
    min_size = config['model_params'].get('min_im_size', 600)
    max_size = config['model_params'].get('max_im_size', 1000)

    if use_obb:
        angle_mode = train_config.get('angle_mode', 'regression')
        num_angle_bins = train_config.get('num_angle_bins', 12)
        angle_loss_weight = train_config.get('angle_loss_weight', 1.0)

        model = obb_fasterrcnn_resnet50_fpn(
            pretrained_backbone=True,
            num_classes=num_classes,
            min_size=min_size,
            max_size=max_size,
            trainable_backbone_layers=4,    # unfreeze layer2 for text features
            angle_mode=angle_mode,
            num_angle_bins=num_angle_bins,
            angle_loss_weight=angle_loss_weight,
            # RPN params
            rpn_fg_iou_thresh=train_config.get('rpn_fg_iou_thresh', 0.7),
            rpn_bg_iou_thresh=train_config.get('rpn_bg_iou_thresh', 0.3),
            rpn_batch_size_per_image=train_config.get('rpn_batch_size_per_image', 256),
            rpn_positive_fraction=train_config.get('rpn_positive_fraction', 0.5),
            rpn_pre_nms_top_n_train=train_config.get('rpn_pre_nms_top_n_train', 2000),
            rpn_post_nms_top_n_train=train_config.get('rpn_post_nms_top_n_train', 2000),
            rpn_pre_nms_top_n_test=train_config.get('rpn_pre_nms_top_n_test', 1000),
            rpn_post_nms_top_n_test=train_config.get('rpn_post_nms_top_n_test', 1000),
            rpn_nms_thresh=train_config.get('rpn_nms_thresh', 0.7),
            # Box params
            box_score_thresh=train_config.get('box_score_thresh', 0.05),
            box_nms_thresh=train_config.get('box_nms_thresh', 0.5),
            box_detections_per_img=train_config.get('box_detections_per_img', 100),
            box_fg_iou_thresh=train_config.get('box_fg_iou_thresh', 0.5),
            box_bg_iou_thresh=train_config.get('box_bg_iou_thresh', 0.5),
            box_batch_size_per_image=train_config.get('box_batch_size_per_image', 512),
            box_positive_fraction=train_config.get('box_positive_fraction', 0.25),
        )
        print(f"[MODEL] Built OBBFasterRCNN (angle_mode={angle_mode}, "
              f"num_angle_bins={num_angle_bins}, angle_loss_weight={angle_loss_weight})")
    else:
        model = detection.fasterrcnn_resnet50_fpn(
            pretrained=True,
            min_size=min_size,
            max_size=max_size,
            trainable_backbone_layers=4,    # unfreeze layer2 for text features
            rpn_fg_iou_thresh=train_config.get('rpn_fg_iou_thresh', 0.7),
            rpn_bg_iou_thresh=train_config.get('rpn_bg_iou_thresh', 0.3),
            rpn_batch_size_per_image=train_config.get('rpn_batch_size_per_image', 256),
            rpn_positive_fraction=train_config.get('rpn_positive_fraction', 0.5),
            rpn_pre_nms_top_n_train=train_config.get('rpn_pre_nms_top_n_train', 2000),
            rpn_post_nms_top_n_train=train_config.get('rpn_post_nms_top_n_train', 2000),
            rpn_pre_nms_top_n_test=train_config.get('rpn_pre_nms_top_n_test', 1000),
            rpn_post_nms_top_n_test=train_config.get('rpn_post_nms_top_n_test', 1000),
            rpn_nms_thresh=train_config.get('rpn_nms_thresh', 0.7),
            box_score_thresh=train_config.get('box_score_thresh', 0.05),
            box_nms_thresh=train_config.get('box_nms_thresh', 0.5),
            box_detections_per_img=train_config.get('box_detections_per_img', 100),
            box_fg_iou_thresh=train_config.get('box_fg_iou_thresh', 0.5),
            box_bg_iou_thresh=train_config.get('box_bg_iou_thresh', 0.5),
            box_batch_size_per_image=train_config.get('box_batch_size_per_image', 512),
            box_positive_fraction=train_config.get('box_positive_fraction', 0.25),
        )
        model.roi_heads.box_predictor = FastRCNNPredictor(
            model.roi_heads.box_predictor.cls_score.in_features,
            num_classes=num_classes)
        print("[MODEL] Built FasterRCNN (axis-aligned)")

    return model


# ============================================================
# Visualization capture (during training)
# ============================================================

def run_visualization_step(model, val_images, val_targets, val_imgs_bgr,
                            epoch, vis_storage, idx2label, use_obb, task_name):
    """
    Run a fixed val batch through the model in eval mode,
    capture intermediate outputs, and save frames.

    vis_storage: dict with keys 'objectness', 'proposals', 'roi', each a list of per-image lists
    """
    model.eval()

    captured = {}
    hooks = []

    # Hook 1: Capture RPN head objectness logits per FPN level
    def rpn_head_hook(module, input, output):
        logits_list, _ = output
        captured['objectness'] = [l.detach().cpu() for l in logits_list]

    # Hook 2: Capture filtered RPN proposals
    def rpn_hook(module, input, output):
        boxes, _ = output
        captured['proposals'] = [b.detach().cpu().numpy() for b in boxes]

    # Hook 3: Capture ROI head detections
    def roi_hook(module, input, output):
        result, _ = output
        captured['detections'] = [
            {k: v.detach().cpu().numpy() if hasattr(v, 'numpy') else v
             for k, v in r.items()}
            for r in result
        ]

    hooks.append(model.rpn.head.register_forward_hook(rpn_head_hook))
    hooks.append(model.rpn.register_forward_hook(rpn_hook))
    hooks.append(model.roi_heads.register_forward_hook(roi_hook))

    step_label = f"Epoch {epoch}"

    with torch.no_grad():
        model(val_images, None)

    for h in hooks:
        h.remove()

    # ─── Save objectness frames ───
    if 'objectness' in captured:
        for img_idx, im_bgr in enumerate(val_imgs_bgr):
            frame = objectness_heatmap_frame(im_bgr, captured['objectness'], step_label)
            vis_storage['objectness'][img_idx].append(frame)

    # ─── Save proposal frames ───
    if 'proposals' in captured:
        for img_idx, im_bgr in enumerate(val_imgs_bgr):
            if img_idx < len(captured['proposals']):
                props = captured['proposals'][img_idx]
                frame = proposals_frame(im_bgr, props, step_label)
                vis_storage['proposals'][img_idx].append(frame)

    # ─── Save ROI head frames ───
    if 'detections' in captured and 'proposals' in captured:
        for img_idx, im_bgr in enumerate(val_imgs_bgr):
            rpn_props = (captured['proposals'][img_idx]
                         if img_idx < len(captured['proposals']) else [])
            if img_idx < len(captured['detections']):
                det = captured['detections'][img_idx]
                boxes = det.get('boxes', np.zeros((0, 4)))
                scores = det.get('scores', np.zeros(0))
                labels = det.get('labels', np.zeros(0))
            else:
                boxes, scores, labels = np.zeros((0, 4)), [], []

            frame = roi_output_frame(im_bgr, rpn_props, boxes, scores, labels,
                                     idx2label, step_label)
            vis_storage['roi'][img_idx].append(frame)

    model.train()


def run_bbox_assignment_visualization(model, val_images, val_targets,
                                      val_imgs_bgr, output_dir):
    """
    Runs model in train mode on val batch to capture anchor assignments.
    Draws pos (green) / neg (red) anchors (max 10 each) on images.
    """
    model.train()

    captured_assignments = {}

    # Hook into RPN assign_targets_to_anchors
    original_assign = model.rpn.assign_targets_to_anchors

    def patched_assign(anchors, targets):
        result = original_assign(anchors, targets)
        labels, matched_gt_boxes = result
        captured_assignments['labels'] = [l.detach().cpu() for l in labels]
        captured_assignments['anchors'] = [a.detach().cpu() for a in anchors]
        return result

    model.rpn.assign_targets_to_anchors = patched_assign

    # Forward pass in train mode (with targets)
    try:
        with torch.no_grad():
            # Need to prepare targets the same way train loop does
            prep_targets = []
            for t in val_targets:
                pt = {
                    'boxes':  t['boxes'].float().to(device) if 'boxes' in t else t['bboxes'].float().to(device),
                    'labels': t['labels'].long().to(device),
                }
                if 'angles' in t:
                    pt['angles'] = t['angles'].float().to(device)
                prep_targets.append(pt)

            model(val_images, prep_targets)
    except Exception as e:
        print(f"[WARN] BBox assignment viz error: {e}")
        model.rpn.assign_targets_to_anchors = original_assign
        model.eval()
        return

    model.rpn.assign_targets_to_anchors = original_assign

    # Draw assignments for each image
    if 'labels' in captured_assignments and 'anchors' in captured_assignments:
        for img_idx, im_bgr in enumerate(val_imgs_bgr):
            if img_idx >= len(captured_assignments['labels']):
                continue

            lbl = captured_assignments['labels'][img_idx]  # (num_anchors,)
            anc = captured_assignments['anchors'][img_idx]  # (num_anchors, 4)

            pos_mask = lbl == 1
            neg_mask = lbl == 0

            pos_anchors = anc[pos_mask].numpy()
            neg_anchors = anc[neg_mask].numpy()

            # Sort by "centrality" – for variation, just take first 10
            vis_img = draw_anchors(im_bgr, pos_anchors, neg_anchors, max_per_class=10)

            out_path = os.path.join(output_dir, f'img_{img_idx + 1}.png')
            cv2.imwrite(out_path, vis_img)
            print(f"[VIS] Saved bbox assignment: {out_path} "
                  f"(pos={pos_mask.sum()}, neg={neg_mask.sum()})")


# ============================================================
# Main train function
# ============================================================

def train(args):
    # ─── Load config ───
    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)
    print("[CONFIG]", json.dumps(config, indent=2))

    dataset_config = config['dataset_params']
    train_config = config['train_params']
    use_obb = train_config.get('use_obb', False)
    task_name = train_config['task_name']

    # ─── Seeds ───
    seed = train_config.get('seed', 1111)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)

    # ─── Output dirs ───
    ckpt_dir = os.path.join(task_name)
    viz_not_submit = 'not_for_submission'
    viz_submit = 'for_submission'
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(os.path.join(viz_not_submit, 'bb_assignments', task_name), exist_ok=True)
    os.makedirs(os.path.join(viz_not_submit, 'objectness'), exist_ok=True)
    os.makedirs(os.path.join(viz_not_submit, 'object_proposals'), exist_ok=True)
    os.makedirs(os.path.join(viz_not_submit, 'roi_head_outputs'), exist_ok=True)
    os.makedirs(os.path.join(viz_not_submit, 'training_logs'), exist_ok=True)
    os.makedirs(os.path.join(viz_submit, 'oriented_bbox_results'), exist_ok=True)
    os.makedirs(os.path.join(viz_submit, 'visualize_outputs', 'bb_assignments'), exist_ok=True)
    os.makedirs(os.path.join(viz_submit, 'visualize_outputs', 'objectness'), exist_ok=True)
    os.makedirs(os.path.join(viz_submit, 'visualize_outputs', 'object_proposals'), exist_ok=True)
    os.makedirs(os.path.join(viz_submit, 'visualize_outputs', 'roi_head_outputs'), exist_ok=True)

    # ─── Datasets ───
    root_dir = dataset_config['root_dir']
    train_ds = SceneTextDataset('train', root_dir=root_dir, return_angles=use_obb)
    val_ds   = SceneTextDataset('test',  root_dir=root_dir, return_angles=use_obb)

    # num_workers=0 avoids duplicate stdout output from forked worker processes
    # on Kaggle/Linux. Dataset is small (722 imgs) so this is negligible.
    num_workers = train_config.get('num_workers', 0)
    train_loader = DataLoader(train_ds, batch_size=train_config.get('batch_size', 4),
                              shuffle=True, num_workers=num_workers,
                              collate_fn=collate_function)
    val_loader   = DataLoader(val_ds, batch_size=1, shuffle=False,
                              num_workers=0, collate_fn=collate_function)

    # ─── Fixed validation batch for visualization ───
    vis_num = max(5, train_config.get('vis_num_val_images', 5))
    val_iter = iter(val_loader)
    val_vis_ims, val_vis_tgts, val_vis_fnames = [], [], []
    for _ in range(vis_num):
        try:
            ims, tgts, fnames = next(val_iter)
            val_vis_ims.append(ims[0])
            val_vis_tgts.append(tgts[0])
            val_vis_fnames.append(fnames[0])
        except StopIteration:
            break

    val_images_device = [im.float().to(device) for im in val_vis_ims]
    val_imgs_bgr = [tensor_to_bgr(im) for im in val_vis_ims]

    # Pre-scale BGR images to a reasonable display size
    max_display_w = 640
    display_imgs = []
    for img in val_imgs_bgr:
        h, w = img.shape[:2]
        if w > max_display_w:
            scale = max_display_w / w
            img = cv2.resize(img, (max_display_w, int(h * scale)))
        display_imgs.append(img)
    val_imgs_bgr = display_imgs

    # ─── Model ───
    model = build_model(config, device)
    model.train()
    model.to(device)

    # ─── Optimizer & Scheduler ───
    optimizer = torch.optim.SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=float(train_config.get('lr', 1e-4)),
        weight_decay=float(train_config.get('weight_decay', 5e-5)),
        momentum=float(train_config.get('momentum', 0.9)),
    )
    milestones = train_config.get('lr_milestones', [])
    gamma = train_config.get('lr_gamma', 0.1)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=milestones, gamma=gamma)

    # ─── Visualization storage ───
    vis_interval = train_config.get('vis_interval', 5)
    save_gif = train_config.get('save_gif', True)
    vis_storage = {
        'objectness': [[] for _ in range(vis_num)],
        'proposals':  [[] for _ in range(vis_num)],
        'roi':        [[] for _ in range(vis_num)],
    }

    # ─── Training log ───
    idx2label = val_ds.idx2label
    training_log = []
    num_epochs = train_config.get('num_epochs', 30)

    print(f"\n[TRAIN] Starting training for {num_epochs} epochs on {device}")
    print(f"[TRAIN] Train: {len(train_ds)} | Val: {len(val_ds)} images")
    print(f"[TRAIN] OBB mode: {use_obb}")

    # ─── Best-model trackers ───
    # best_map: primary criterion for saving best model (mAP on val batch)
    # best_loss: fallback for early epochs before eval runs
    best_loss = float('inf')
    best_map  = -1.0

    # ============================================================
    # Training loop
    # ============================================================
    for epoch in range(num_epochs):
        model.train()

        rpn_cls_losses   = []
        rpn_loc_losses   = []
        frcnn_cls_losses = []
        frcnn_loc_losses = []
        angle_losses      = []

        for ims, targets, fnames in train_loader:
            optimizer.zero_grad()

            # ── Data augmentation (CPU, before moving to device) ──
            ims_aug, targets_aug = augment_batch(list(ims), list(targets))

            # Prepare targets (move to device after augmentation)
            prep_targets = []
            for t in targets_aug:
                pt = {
                    'boxes':  t['bboxes'].float().to(device),
                    'labels': t['labels'].long().to(device),
                }
                if use_obb and 'angles' in t:
                    pt['angles'] = t['angles'].float().to(device)
                prep_targets.append(pt)

            images = [im.float().to(device) for im in ims_aug]

            try:
                batch_losses = model(images, prep_targets)
            except Exception as e:
                print(f"[WARN] Forward error: {e}")
                continue

            loss = (batch_losses['loss_classifier']
                    + batch_losses['loss_box_reg']
                    + batch_losses['loss_rpn_box_reg']
                    + batch_losses['loss_objectness'])

            if use_obb and 'loss_angle' in batch_losses:
                # ── Angle-loss warmup ──────────────────────────────────────
                # Ramp weight from angle_loss_weight → angle_warmup_target
                # over the first angle_warmup_epochs epochs so the box-
                # detection head can stabilise before angle pressure builds.
                warmup_ep  = train_config.get('angle_warmup_epochs', 0)
                start_w    = train_config.get('angle_loss_weight', 0.3)
                target_w   = train_config.get('angle_warmup_target', start_w)
                if warmup_ep > 0 and epoch < warmup_ep:
                    _angle_w = start_w + (target_w - start_w) * (epoch / warmup_ep)
                else:
                    _angle_w = target_w

                loss += _angle_w * batch_losses['loss_angle']
                angle_losses.append(batch_losses['loss_angle'].item())

            rpn_cls_losses.append(batch_losses['loss_objectness'].item())
            rpn_loc_losses.append(batch_losses['loss_rpn_box_reg'].item())
            frcnn_cls_losses.append(batch_losses['loss_classifier'].item())
            frcnn_loc_losses.append(batch_losses['loss_box_reg'].item())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

        scheduler.step()

        # ─── Epoch summary ───
        ep_log = {
            'epoch':    epoch + 1,
            'lr':       optimizer.param_groups[0]['lr'],
            'rpn_cls':  float(np.mean(rpn_cls_losses)),
            'rpn_loc':  float(np.mean(rpn_loc_losses)),
            'frcnn_cls': float(np.mean(frcnn_cls_losses)),
            'frcnn_loc': float(np.mean(frcnn_loc_losses)),
        }
        if use_obb and angle_losses:
            ep_log['angle'] = float(np.mean(angle_losses))

        training_log.append(ep_log)

        angle_str = f" | Angle: {ep_log['angle']:.4f}" if (use_obb and 'angle' in ep_log) else ""
        print(f"\nEpoch {epoch+1}/{num_epochs} | "
              f"RPN cls: {ep_log['rpn_cls']:.4f} | "
              f"RPN loc: {ep_log['rpn_loc']:.4f} | "
              f"FRCNN cls: {ep_log['frcnn_cls']:.4f} | "
              f"FRCNN loc: {ep_log['frcnn_loc']:.4f}"
              f"{angle_str} | LR: {ep_log['lr']:.6f}", flush=True)

        # Evaluate current loss for best model saving
        # ─── Per-epoch mAP / P / R on fixed val batch (runs BEFORE checkpoint decision) ───
        if val_vis_ims:
            try:
                eval_metrics = quick_eval_on_batch(
                    model, val_images_device, val_vis_tgts, idx2label)
                ep_log['map']       = eval_metrics['map']
                ep_log['precision'] = eval_metrics['precision']
                ep_log['recall']    = eval_metrics['recall']
                print(f"   mAP={ep_log['map']:.4f}  P={ep_log['precision']:.4f}"
                      f"  R={ep_log['recall']:.4f}", flush=True)
            except Exception as e:
                print(f"[WARN] quick_eval failed: {e}")

        # ─── Save checkpoint ───
        # Primary:  save best model by mAP (when eval has run)
        # Fallback: save by training loss for the first few epochs
        current_loss = ep_log['rpn_cls'] + ep_log['rpn_loc'] + ep_log['frcnn_cls'] + ep_log['frcnn_loc']
        if use_obb and 'angle' in ep_log:
            current_loss += ep_log['angle']

        saved_best = False
        if 'map' in ep_log and ep_log['map'] > best_map:
            best_map = ep_log['map']
            best_path = os.path.join(ckpt_dir, f"best_{train_config['ckpt_name']}")
            torch.save(model.state_dict(), best_path)
            print(f" [*] New best model (mAP={best_map:.4f}  loss={current_loss:.4f})",
                  flush=True)
            saved_best = True
        elif not saved_best and current_loss < best_loss:
            # Fallback: no mAP yet, use loss
            best_loss = current_loss
            best_path = os.path.join(ckpt_dir, f"best_{train_config['ckpt_name']}")
            torch.save(model.state_dict(), best_path)
            print(f" [*] New best model by loss ({best_loss:.4f})", flush=True)

        # Also always save latest (last epoch)
        latest_path = os.path.join(ckpt_dir, f"latest_{train_config['ckpt_name']}")
        torch.save(model.state_dict(), latest_path)

        # ─── Visualization frame (every epoch → smooth GIF) ───
        if val_vis_ims:
            run_visualization_step(
                model, val_images_device, val_vis_tgts,
                val_imgs_bgr, epoch + 1, vis_storage,
                idx2label, use_obb, task_name)

    # ============================================================
    # Post-training: assemble GIFs and plots
    # ============================================================

    print("\n[POST] Assembling visualizations...")

    # ─── BBox assignment vis on the FINAL trained model ───
    # Run after training so anchor assignments reflect a trained model.
    if val_vis_ims:
        bb_out_dir = os.path.join(viz_not_submit, 'bb_assignments', task_name)
        print("[VIS] Generating bbox assignment visualization on final model...")
        run_bbox_assignment_visualization(
            model, val_images_device, val_vis_tgts,
            val_imgs_bgr, bb_out_dir)

    # Save training log JSON
    log_path = os.path.join(viz_not_submit, 'training_logs', f'{task_name}_log.json')
    with open(log_path, 'w') as f:
        json.dump(training_log, f, indent=2)
    print(f"[LOG] Saved training log: {log_path}")

    # Plot training curves (for submission)
    submit_curve_dir = os.path.join(viz_submit, 'oriented_bbox_results') if use_obb else viz_not_submit
    plot_training_curves(training_log, submit_curve_dir, task_name)
    # Also save to not_for_submission
    plot_training_curves(training_log, os.path.join(viz_not_submit, 'training_logs'), task_name)

    # Assemble GIFs
    if save_gif and vis_storage['objectness'][0]:
        for img_idx in range(vis_num):
            # Objectness GIF
            if vis_storage['objectness'][img_idx]:
                gif_path = os.path.join(viz_not_submit, 'objectness',
                                        f'{task_name}_img_{img_idx+1}.gif')
                frames_to_gif(vis_storage['objectness'][img_idx], gif_path, fps=2)

            # Proposals GIF
            if vis_storage['proposals'][img_idx]:
                gif_path = os.path.join(viz_not_submit, 'object_proposals',
                                        f'{task_name}_img_{img_idx+1}.gif')
                frames_to_gif(vis_storage['proposals'][img_idx], gif_path, fps=2)

            # ROI head GIF
            if vis_storage['roi'][img_idx]:
                gif_path = os.path.join(viz_not_submit, 'roi_head_outputs',
                                        f'{task_name}_img_{img_idx+1}.gif')
                frames_to_gif(vis_storage['roi'][img_idx], gif_path, fps=2)

    # Final save - also copy best epoch (last epoch) checkpoint to submission dir
    final_ckpt = os.path.join(ckpt_dir, f"latest_{train_config['ckpt_name']}")

    # ─── Copy img_1 and img_2 into for_submission/visualize_outputs ───
    import shutil
    submit_vis_dir = os.path.join(viz_submit, 'visualize_outputs')

    # bb_assignments: img_1.png and img_2.png
    bb_src_dir = os.path.join(viz_not_submit, 'bb_assignments', task_name)
    for idx in range(1, 3):
        src = os.path.join(bb_src_dir, f'img_{idx}.png')
        dst = os.path.join(submit_vis_dir, 'bb_assignments', f'img_{idx}.png')
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f'[SUBMIT] Copied bb_assignment img_{idx}.png')

    # objectness, object_proposals, roi_head_outputs: img_1.gif and img_2.gif
    for vis_type in ('objectness', 'object_proposals', 'roi_head_outputs'):
        not_submit_type_dir = os.path.join(viz_not_submit, vis_type)
        for idx in range(1, 3):
            src = os.path.join(not_submit_type_dir, f'{task_name}_img_{idx}.gif')
            dst = os.path.join(submit_vis_dir, vis_type, f'img_{idx}.gif')
            if os.path.exists(src):
                shutil.copy2(src, dst)
                print(f'[SUBMIT] Copied {vis_type}/img_{idx}.gif')

    print(f"\n[DONE] Final model saved at: {final_ckpt}")
    print("[DONE] Training complete!")


# ============================================================
# Entry point
# ============================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train Faster RCNN (axis-aligned or OBB) on Scene Text dataset')
    parser.add_argument('--config', dest='config_path',
                        default='config/st.yaml', type=str,
                        help='Path to YAML config file')
    args = parser.parse_args()
    train(args)