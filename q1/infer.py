"""
infer.py
========
Inference and evaluation for both axis-aligned and OBB Faster RCNN.

Usage:
  # Infer samples (saves qualitative images)
  python infer.py --config config/st.yaml --infer_samples

  # Evaluate mAP (axis-aligned)
  python infer.py --config config/st.yaml --evaluate

  # Evaluate mAP (OBB)
  python infer.py --config config/st_obb.yaml --evaluate

  # Both
  python infer.py --config config/st_obb.yaml --infer_samples --evaluate
"""

import torch
import numpy as np
import cv2
import argparse
import random
import os
import json
import yaml
from tqdm import tqdm
import math

from dataset.st import SceneTextDataset, obb_to_corners
from torch.utils.data.dataloader import DataLoader

import detection
from detection.faster_rcnn import FastRCNNPredictor, OBBFastRCNNPredictor, obb_fasterrcnn_resnet50_fpn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Using device: {device}")


# ============================================================
# Rotated IoU via Shapely
# ============================================================

def get_rotated_iou(obb1, obb2):
    """
    Compute IoU between two oriented bounding boxes.

    obb = [xc, yc, w, h, angle_rad]  or  [x1, y1, x2, y2]  (axis-aligned)
    """
    try:
        from shapely.geometry import Polygon
    except ImportError:
        raise ImportError("Please install shapely: pip install shapely")

    if len(obb1) == 4:
        # Treat as [x1, y1, x2, y2] -> axis-aligned box
        x1, y1, x2, y2 = obb1
        corners1 = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    else:
        corners1 = obb_to_corners(*obb1[:5])

    if len(obb2) == 4:
        x1, y1, x2, y2 = obb2
        corners2 = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    else:
        corners2 = obb_to_corners(*obb2[:5])

    poly1 = Polygon(corners1)
    poly2 = Polygon(corners2)

    if not (poly1.is_valid and poly2.is_valid):
        poly1 = poly1.buffer(0)
        poly2 = poly2.buffer(0)

    intersection = poly1.intersection(poly2).area
    union = poly1.area + poly2.area - intersection + 1e-8
    return float(intersection / union)


# ============================================================
# Axis-aligned IoU (fallback for AABB mode)
# ============================================================

def get_iou(det, gt):
    det_x1, det_y1, det_x2, det_y2 = det[:4]
    gt_x1,  gt_y1,  gt_x2,  gt_y2  = gt[:4]

    x_left   = max(det_x1, gt_x1)
    y_top    = max(det_y1, gt_y1)
    x_right  = min(det_x2, gt_x2)
    y_bottom = min(det_y2, gt_y2)

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    area_int = (x_right - x_left) * (y_bottom - y_top)
    det_area = (det_x2 - det_x1) * (det_y2 - det_y1)
    gt_area  = (gt_x2  - gt_x1)  * (gt_y2  - gt_y1)
    area_union = float(det_area + gt_area - area_int + 1e-6)
    return area_int / area_union


# ============================================================
# mAP computation
# ============================================================

def compute_map(det_boxes, gt_boxes, iou_threshold=0.5, method='area', use_rotated_iou=False):
    """
    Compute mAP.

    det_boxes: list of dicts per image, each {class_name: [[...coords..., score], ...]}
    gt_boxes:  list of dicts per image, each {class_name: [[...coords...], ...]}
    use_rotated_iou: if True, use Shapely rotated IoU
    """
    gt_labels = {cls for im_gt in gt_boxes for cls in im_gt.keys()}
    gt_labels = sorted(gt_labels)
    all_aps = {}
    aps = []

    for label in gt_labels:
        cls_dets = [
            (im_idx, im_det)
            for im_idx, im_dets in enumerate(det_boxes)
            if label in im_dets
            for im_det in im_dets[label]
        ]
        cls_dets = sorted(cls_dets, key=lambda k: -k[1][-1])

        gt_matched = [[False] * len(im_gts.get(label, []))
                      for im_gts in gt_boxes]
        num_gts = sum(len(im_gts.get(label, [])) for im_gts in gt_boxes)

        tp = [0] * len(cls_dets)
        fp = [0] * len(cls_dets)

        for det_idx, (im_idx, det_pred) in enumerate(cls_dets):
            im_gts = gt_boxes[im_idx].get(label, [])
            max_iou = -1
            max_gt_idx = -1

            for gt_idx, gt_box in enumerate(im_gts):
                if use_rotated_iou:
                    iou = get_rotated_iou(det_pred[:-1], gt_box)
                else:
                    iou = get_iou(det_pred[:-1], gt_box)

                if iou > max_iou:
                    max_iou = iou
                    max_gt_idx = gt_idx

            if max_iou < iou_threshold or (max_gt_idx >= 0 and gt_matched[im_idx][max_gt_idx]):
                fp[det_idx] = 1
            else:
                tp[det_idx] = 1
                if max_gt_idx >= 0:
                    gt_matched[im_idx][max_gt_idx] = True

        tp = np.cumsum(tp)
        fp = np.cumsum(fp)
        eps = np.finfo(np.float32).eps
        recalls = tp / np.maximum(num_gts, eps)
        precisions = tp / np.maximum(tp + fp, eps)

        if method == 'area':
            recalls = np.concatenate(([0.0], recalls, [1.0]))
            precisions = np.concatenate(([0.0], precisions, [0.0]))
            for i in range(precisions.size - 1, 0, -1):
                precisions[i - 1] = np.maximum(precisions[i - 1], precisions[i])
            i = np.where(recalls[1:] != recalls[:-1])[0]
            ap = np.sum((recalls[i + 1] - recalls[i]) * precisions[i + 1])
        else:  # interp
            ap = 0.0
            for pt in np.arange(0, 1 + 1e-3, 0.1):
                p = precisions[recalls >= pt]
                ap += p.max() if p.size > 0 else 0.0
            ap /= 11.0

        if num_gts > 0:
            aps.append(ap)
            all_aps[label] = float(ap)
        else:
            all_aps[label] = float('nan')

    mean_ap = float(sum(aps) / len(aps)) if aps else 0.0
    return mean_ap, all_aps


# ============================================================
# Model loading
# ============================================================

def load_model_and_dataset(args, config):
    dataset_config = config['dataset_params']
    train_config   = config['train_params']
    use_obb = train_config.get('use_obb', False)

    seed = train_config.get('seed', 1111)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)

    root_dir = dataset_config['root_dir']
    test_ds = SceneTextDataset('test', root_dir=root_dir, return_angles=use_obb)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False,
                             collate_fn=lambda x: tuple(zip(*x)))

    num_classes = dataset_config['num_classes']
    min_size = config['model_params'].get('min_im_size', 600)
    max_size = config['model_params'].get('max_im_size', 1000)

    task_name = train_config['task_name']
    ckpt_name = train_config['ckpt_name']
    ckpt_path = os.path.join(task_name, f"latest_{ckpt_name}")

    if not os.path.exists(ckpt_path):
        # Try epoch-named checkpoint
        ckpt_path_alt = os.path.join(task_name, ckpt_name)
        if os.path.exists(ckpt_path_alt):
            ckpt_path = ckpt_path_alt
        else:
            raise FileNotFoundError(
                f"No checkpoint found at {ckpt_path} or {ckpt_path_alt}. "
                "Please train the model first.")

    if use_obb:
        model = obb_fasterrcnn_resnet50_fpn(
            pretrained_backbone=False,
            num_classes=num_classes,
            min_size=min_size,
            max_size=max_size,
            angle_mode=train_config.get('angle_mode', 'regression'),
            num_angle_bins=train_config.get('num_angle_bins', 12),
            box_score_thresh=0.3,
        )
    else:
        model = detection.fasterrcnn_resnet50_fpn(
            pretrained=True,
            min_size=min_size,
            max_size=max_size,
            box_score_thresh=0.3,
        )
        model.roi_heads.box_predictor = FastRCNNPredictor(
            model.roi_heads.box_predictor.cls_score.in_features,
            num_classes=num_classes)

    print(f"[INFER] Loading checkpoint: {ckpt_path}")
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    model.to(device)

    return model, test_ds, test_loader, use_obb


def draw_obb_on_image(img, xc, yc, w, h, angle_rad, color, thickness=2, label_text=None):
    """Draw an oriented bounding box on a BGR image."""
    corners = obb_to_corners(xc, yc, w, h, angle_rad)
    pts = corners.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(img, [pts], isClosed=True, color=color, thickness=thickness)

    if label_text:
        x_label, y_label = int(corners[:, 0].min()), int(corners[:, 1].min()) - 5
        y_label = max(y_label, 15)
        cv2.putText(img, label_text, (x_label, y_label),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return img


def decode_obb_from_box_and_angle(xyxy_box, angle_rad):
    """Convert axis-aligned box + angle to OBB params for visualization."""
    x1, y1, x2, y2 = xyxy_box
    xc = (x1 + x2) / 2
    yc = (y1 + y2) / 2
    w  = x2 - x1
    h  = y2 - y1
    return xc, yc, w, h, angle_rad


# ============================================================
# Inference (qualitative results)
# ============================================================

def infer(args, config):
    model, voc, test_loader, use_obb = load_model_and_dataset(args, config)
    task_name = config['train_params']['task_name']

    output_dir = os.path.join('not_for_submission', 'infer_samples', task_name)
    os.makedirs(output_dir, exist_ok=True)

    submit_dir = os.path.join('for_submission', 'oriented_bbox_results')
    os.makedirs(submit_dir, exist_ok=True)

    # Sample 10 random val images
    seed = config['train_params'].get('infer_seed', config['train_params'].get('seed', 1122))
    random.seed(seed)
    indices = random.sample(range(len(voc)), min(10, len(voc)))

    qual_images = []   # for submission collage

    for sample_count, idx in enumerate(tqdm(indices, desc="Inferring")):
        im_tensor, target, fname = voc[idx]
        im = im_tensor.unsqueeze(0).float().to(device)

        gt_img = cv2.imread(fname)
        if gt_img is None:
            continue

        # ── Draw GT boxes ──
        gt_draw = gt_img.copy()
        for i, box in enumerate(target['bboxes']):
            x1, y1, x2, y2 = [int(v) for v in box.tolist()]
            cv2.rectangle(gt_draw, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if use_obb and 'angles' in target:
            for i, (box, angle) in enumerate(zip(target['bboxes'], target['angles'])):
                x1, y1, x2, y2 = box.tolist()
                xc, yc, w, h, a = decode_obb_from_box_and_angle([x1, y1, x2, y2], angle.item())
                draw_obb_on_image(gt_draw, xc, yc, w, h, a,
                                  color=(0, 255, 0), label_text="GT")

        # ── Run inference ──
        with torch.no_grad():
            output = model(im, None)[0]

        pred_img = gt_img.copy()
        boxes  = output['boxes'].cpu().numpy()
        scores = output['scores'].cpu().numpy()
        labels = output['labels'].cpu().numpy()
        angles = output.get('angles', None)
        if angles is not None:
            angles = angles.cpu().numpy()

        for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
            x1, y1, x2, y2 = [int(v) for v in box]
            label_name = voc.idx2label.get(int(label), str(label))
            text = f"{label_name}:{score:.2f}"

            if use_obb and angles is not None and i < len(angles):
                angle = float(angles[i])
                xc, yc, w, h, a = decode_obb_from_box_and_angle([x1, y1, x2, y2], angle)
                draw_obb_on_image(pred_img, xc, yc, w, h, a,
                                  color=(0, 100, 255),
                                  label_text=text)
            else:
                cv2.rectangle(pred_img, (x1, y1), (x2, y2), (0, 100, 255), 2)
                cv2.putText(pred_img, text, (x1, max(y1 - 5, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 100, 255), 1)

        # Side-by-side GT | Pred
        combined = np.concatenate([gt_draw, pred_img], axis=1)
        cv2.imwrite(os.path.join(output_dir, f'sample_{sample_count:02d}.png'), combined)
        qual_images.append(combined)

    # ── Create qualitative results collage for submission ──
    if qual_images:
        max_w = max(im.shape[1] for im in qual_images)
        padded = [np.pad(im, ((0, 0), (0, max_w - im.shape[1]), (0, 0)), 'constant')
                  for im in qual_images[:4]]
        rows = []
        for i in range(0, len(padded), 2):
            group = padded[i:i+2]
            if len(group) == 2:
                row = np.concatenate(group, axis=0)
            else:
                row = group[0]
            rows.append(row)
        max_rw = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 0), (0, max_rw - r.shape[1]), (0, 0)), 'constant') for r in rows]
        collage = np.concatenate(rows, axis=0)
        collage_path = os.path.join(submit_dir, 'qualitative_results.png')
        cv2.imwrite(collage_path, collage)
        print(f"[INFER] Saved qualitative collage: {collage_path}")

    print(f"[INFER] Saved {len(indices)} sample images to {output_dir}")


# ============================================================
# mAP evaluation
# ============================================================

def evaluate_map(args, config, iou_threshold=0.5):
    model, voc, test_loader, use_obb = load_model_and_dataset(args, config)

    gts = []
    preds = []

    print(f"[EVAL] Evaluating mAP @ IoU={iou_threshold} "
          f"({'rotated' if use_obb else 'axis-aligned'})...")

    for ims, targets, fnames in tqdm(test_loader):
        im = ims[0].float().to(device).unsqueeze(0)
        target = targets[0]

        # GT boxes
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
        pred_angles_out = output.get('angles', None)
        if pred_angles_out is not None:
            pred_angles_out = pred_angles_out.cpu().numpy()

        for i, (box, score, label) in enumerate(zip(pred_boxes, pred_scores, pred_labels)):
            lname = voc.idx2label.get(int(label), None)
            if lname is None or lname == 'background':
                continue
            if use_obb and pred_angles_out is not None and i < len(pred_angles_out):
                angle = float(pred_angles_out[i])
                x1, y1, x2, y2 = box
                xc = (x1 + x2) / 2; yc = (y1 + y2) / 2
                w = x2 - x1; h = y2 - y1
                pred_det[lname].append([xc, yc, w, h, angle, float(score)])
            else:
                pred_det[lname].append([*box.tolist(), float(score)])

        # Ground truth
        for i, (box, label) in enumerate(zip(gt_bboxes, gt_labels)):
            lname = voc.idx2label.get(int(label), None)
            if lname is None or lname == 'background':
                continue
            if use_obb and gt_angles is not None and i < len(gt_angles):
                angle = float(gt_angles[i])
                x1, y1, x2, y2 = box.tolist()
                xc = (x1 + x2) / 2; yc = (y1 + y2) / 2
                w = x2 - x1; h = y2 - y1
                gt_det[lname].append([xc, yc, w, h, angle])
            else:
                gt_det[lname].append(box.tolist())

        gts.append(gt_det)
        preds.append(pred_det)

    mean_ap, all_aps = compute_map(
        preds, gts,
        iou_threshold=iou_threshold,
        method='interp',
        use_rotated_iou=use_obb,
    )

    print(f"\n{'='*50}")
    print(f"  mAP @ IoU={iou_threshold:.2f}: {mean_ap:.4f}")
    print(f"{'='*50}")
    print("  Class-wise AP:")
    for cls, ap in sorted(all_aps.items()):
        print(f"    {cls:20s}: {ap:.4f}")
    print(f"{'='*50}\n")

    return mean_ap, all_aps


# ============================================================
# Entry point
# ============================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Inference and evaluation for Faster RCNN (axis-aligned or OBB)')
    parser.add_argument('--config', dest='config_path',
                        default='config/st.yaml', type=str)
    parser.add_argument('--infer_samples', action='store_true',
                        help='Run inference on random val samples')
    parser.add_argument('--evaluate', action='store_true',
                        help='Evaluate mAP on the full test set')
    parser.add_argument('--iou_threshold', type=float, default=0.5,
                        help='IoU threshold for evaluation')
    args = parser.parse_args()

    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)

    if args.infer_samples:
        infer(args, config)

    if args.evaluate:
        evaluate_map(args, config, iou_threshold=args.iou_threshold)

    if not args.infer_samples and not args.evaluate:
        print("[INFO] No action specified. Use --infer_samples or --evaluate")