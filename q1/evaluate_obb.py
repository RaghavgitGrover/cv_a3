"""
evaluate_obb.py
===============
Comprehensive evaluation script for OBB Faster RCNN.

Computes mAP at multiple IoU thresholds (0.25, 0.50, 0.75)
and plots Precision-Recall curves.

Usage:
  python evaluate_obb.py --config config/st_obb.yaml
  python evaluate_obb.py --config config/st_obb_multibin.yaml
  python evaluate_obb.py --config config/st.yaml   # axis-aligned baseline
"""

import torch
import numpy as np
import cv2
import argparse
import random
import os
import json
import yaml
import math
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from dataset.st import SceneTextDataset, obb_to_corners
from torch.utils.data.dataloader import DataLoader
from infer import (load_model_and_dataset, compute_map,
                   get_iou, get_rotated_iou, draw_obb_on_image,
                   decode_obb_from_box_and_angle)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def collect_predictions(model, voc, test_loader, use_obb, device):
    """Run inference on full test set, collect preds and GTs."""
    all_gts   = []
    all_preds = []

    for ims, targets, fnames in tqdm(test_loader, desc="Collecting predictions"):
        im = ims[0].float().to(device).unsqueeze(0)
        target = targets[0]

        gt_bboxes = target['bboxes']
        gt_labels = target['labels']
        gt_angles = target.get('angles', None)

        with torch.no_grad():
            output = model(im, None)[0]

        pred_det = {name: [] for name in voc.label2idx}
        gt_det   = {name: [] for name in voc.label2idx}

        # Predictions
        pred_boxes  = output['boxes'].cpu().numpy()
        pred_scores = output['scores'].cpu().numpy()
        pred_labels = output['labels'].cpu().numpy()
        pred_angles_t = output.get('angles', None)
        if pred_angles_t is not None:
            pred_angles_t = pred_angles_t.cpu().numpy()

        for i, (box, score, label) in enumerate(zip(pred_boxes, pred_scores, pred_labels)):
            lname = voc.idx2label.get(int(label), None)
            if lname is None or lname == 'background':
                continue
            if use_obb and pred_angles_t is not None and i < len(pred_angles_t):
                angle = float(pred_angles_t[i])
                x1, y1, x2, y2 = box
                xc = (x1+x2)/2; yc = (y1+y2)/2; w = x2-x1; h = y2-y1
                pred_det[lname].append([xc, yc, w, h, angle, float(score)])
            else:
                pred_det[lname].append([*box.tolist(), float(score)])

        # GT
        for i, (box, label) in enumerate(zip(gt_bboxes, gt_labels)):
            lname = voc.idx2label.get(int(label), None)
            if lname is None or lname == 'background':
                continue
            if use_obb and gt_angles is not None and i < len(gt_angles):
                x1, y1, x2, y2 = box.tolist()
                angle = float(gt_angles[i])
                xc = (x1+x2)/2; yc = (y1+y2)/2; w = x2-x1; h = y2-y1
                gt_det[lname].append([xc, yc, w, h, angle])
            else:
                gt_det[lname].append(box.tolist())

        all_preds.append(pred_det)
        all_gts.append(gt_det)

    return all_preds, all_gts


def compute_pr_curve(det_boxes, gt_boxes, label, iou_threshold=0.5, use_rotated_iou=False):
    """Compute precision-recall curve for a single class."""
    cls_dets = [
        (im_idx, det)
        for im_idx, im_dets in enumerate(det_boxes)
        if label in im_dets
        for det in im_dets[label]
    ]
    cls_dets = sorted(cls_dets, key=lambda k: -k[1][-1])

    gt_matched = [[False] * len(im_gts.get(label, [])) for im_gts in gt_boxes]
    num_gts = sum(len(im_gts.get(label, [])) for im_gts in gt_boxes)

    tp = [0] * len(cls_dets)
    fp = [0] * len(cls_dets)
    scores = [d[1][-1] for d in cls_dets]

    for det_idx, (im_idx, det_pred) in enumerate(cls_dets):
        im_gts = gt_boxes[im_idx].get(label, [])
        max_iou, max_gt_idx = -1, -1
        for gt_idx, gt_box in enumerate(im_gts):
            if use_rotated_iou:
                iou = get_rotated_iou(det_pred[:-1], gt_box)
            else:
                iou = get_iou(det_pred[:-1], gt_box)
            if iou > max_iou:
                max_iou = iou; max_gt_idx = gt_idx

        if max_iou < iou_threshold or (max_gt_idx >= 0 and gt_matched[im_idx][max_gt_idx]):
            fp[det_idx] = 1
        else:
            tp[det_idx] = 1
            if max_gt_idx >= 0:
                gt_matched[im_idx][max_gt_idx] = True

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    eps = np.finfo(np.float32).eps
    recalls    = tp_cum / np.maximum(num_gts, eps)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, eps)

    return recalls, precisions, scores


def plot_pr_curves(all_preds, all_gts, voc, iou_thresholds, use_obb, output_dir, task_name):
    """Plot Precision-Recall curves at multiple IoU thresholds."""
    classes = [v for v in voc.idx2label.values() if v != 'background']

    fig, axes = plt.subplots(len(classes), len(iou_thresholds),
                              figsize=(6 * len(iou_thresholds), 5 * len(classes)))

    if len(classes) == 1:
        axes = [axes]
    if len(iou_thresholds) == 1:
        axes = [[ax] for ax in axes]

    colors = ['#e74c3c', '#3498db', '#2ecc71']

    for cls_idx, cls_name in enumerate(classes):
        for iou_idx, iou_thr in enumerate(iou_thresholds):
            ax = axes[cls_idx][iou_idx]
            recall, precision, _ = compute_pr_curve(
                all_preds, all_gts, cls_name,
                iou_threshold=iou_thr,
                use_rotated_iou=use_obb)

            ax.plot(recall, precision, color=colors[iou_idx % len(colors)],
                    linewidth=2, label=f'IoU={iou_thr}')
            ax.fill_between(recall, precision, alpha=0.1, color=colors[iou_idx % len(colors)])
            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1.05])
            ax.set_xlabel('Recall', fontsize=11)
            ax.set_ylabel('Precision', fontsize=11)
            ax.set_title(f'{cls_name} @ IoU={iou_thr}', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend()

    plt.suptitle(f'Precision-Recall Curves — {task_name}', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()

    pr_path = os.path.join(output_dir, f'pr_curves_{task_name}.png')
    plt.savefig(pr_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[EVAL] Saved PR curves: {pr_path}")


def evaluate_all_thresholds(args, config):
    """Evaluate mAP at multiple IoU thresholds and plot PR curves."""
    model, voc, test_loader, use_obb = load_model_and_dataset(args, config)
    task_name = config['train_params']['task_name']

    out_dir = os.path.join('not_for_submission', 'eval_results', task_name)
    os.makedirs(out_dir, exist_ok=True)
    submit_dir = os.path.join('for_submission', 'oriented_bbox_results')
    os.makedirs(submit_dir, exist_ok=True)

    print(f"[EVAL] Collecting predictions for {len(voc)} val images...")
    all_preds, all_gts = collect_predictions(model, voc, test_loader, use_obb, device)

    # ─── mAP at multiple thresholds ───
    iou_thresholds = [0.25, 0.50, 0.75]
    results_table = {}

    print(f"\n{'='*60}")
    print(f"  Evaluation: {task_name}")
    print(f"  Mode: {'Oriented (rotated IoU)' if use_obb else 'Axis-aligned (AABB IoU)'}")
    print(f"{'='*60}")

    for iou_thr in iou_thresholds:
        mAP, all_aps = compute_map(
            all_preds, all_gts,
            iou_threshold=iou_thr,
            method='interp',
            use_rotated_iou=use_obb,
        )
        results_table[f'mAP@{iou_thr}'] = {
            'mAP': mAP,
            'per_class': all_aps,
        }
        print(f"\n  mAP @ IoU={iou_thr:.2f}: {mAP:.4f}")
        for cls, ap in sorted(all_aps.items()):
            print(f"    {cls:20s}: {ap:.4f}")

    print(f"\n{'='*60}")

    # ─── Precision & Recall at IoU=0.5 ───
    for cls_name in [v for v in voc.idx2label.values() if v != 'background']:
        recall, precision, scores = compute_pr_curve(
            all_preds, all_gts, cls_name, iou_threshold=0.5, use_rotated_iou=use_obb)

        # Print and log P/R at specific operating points
        if len(scores) > 0:
            # Find the point with highest F1
            f1 = 2 * recall * precision / (recall + precision + 1e-8)
            best_idx = np.argmax(f1)
            print(f"\n  Best F1 for '{cls_name}' @ IoU=0.5:")
            print(f"    Precision: {precision[best_idx]:.4f}")
            print(f"    Recall:    {recall[best_idx]:.4f}")
            print(f"    F1:        {f1[best_idx]:.4f}")
            print(f"    Score thr: {scores[best_idx]:.4f}")

    # ─── Save results ───
    results_path = os.path.join(out_dir, f'eval_results_{task_name}.json')
    with open(results_path, 'w') as f:
        json.dump(results_table, f, indent=2)
    print(f"\n[EVAL] Saved results: {results_path}")

    # ─── Plot PR curves ───
    plot_pr_curves(all_preds, all_gts, voc, iou_thresholds, use_obb, out_dir, task_name)

    # ─── Summary table for submission ───
    summary_path = os.path.join(submit_dir, f'eval_summary_{task_name}.txt')
    with open(summary_path, 'w') as f:
        f.write(f"Evaluation Summary: {task_name}\n")
        f.write(f"Mode: {'Oriented (rotated IoU)' if use_obb else 'Axis-aligned'}\n")
        f.write(f"{'='*50}\n")
        for iou_thr, res in results_table.items():
            f.write(f"\n{iou_thr}: {res['mAP']:.4f}\n")
            for cls, ap in sorted(res['per_class'].items()):
                f.write(f"  {cls}: {ap:.4f}\n")
    print(f"[EVAL] Saved summary: {summary_path}")

    # ─── mAP bar chart ───
    fig, ax = plt.subplots(figsize=(8, 5))
    thresholds = [k for k in results_table.keys()]
    maps = [v['mAP'] for v in results_table.values()]
    bars = ax.bar(thresholds, maps, color=['#e74c3c', '#3498db', '#2ecc71'], alpha=0.85, edgecolor='black')
    ax.bar_label(bars, fmt='%.4f', fontsize=12, fontweight='bold')
    ax.set_ylim(0, min(1.0, max(maps) * 1.3 + 0.1))
    ax.set_ylabel('mAP', fontsize=12)
    ax.set_title(f'mAP at Different IoU Thresholds\n{task_name}', fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    ax.set_facecolor('#f8f9fa')
    plt.tight_layout()
    map_bar_path = os.path.join(submit_dir, f'map_bars_{task_name}.png')
    plt.savefig(map_bar_path, dpi=150)
    plt.close()
    print(f"[EVAL] Saved mAP bar chart: {map_bar_path}")

    return results_table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Comprehensive OBB evaluation')
    parser.add_argument('--config', dest='config_path',
                        default='config/st_obb.yaml', type=str)
    args = parser.parse_args()

    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)

    evaluate_all_thresholds(args, config)
