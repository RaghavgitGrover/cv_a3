"""
visualize_rpn.py
================
Standalone script to visualize RPN internals on a trained model.

Produces (in not_for_submission/):
  - objectness/img_N.gif     (objectness heatmaps per FPN level)
  - object_proposals/img_N.png  (top proposals)
  - bb_assignments/img_N.png    (positive=green / negative=red anchors)

Usage:
  python visualize_rpn.py --config config/st.yaml
  python visualize_rpn.py --config config/st_hp2.yaml
"""

import argparse
import os
import yaml
import random
import numpy as np
import cv2
import torch
import json
import imageio

from dataset.st import SceneTextDataset
from torch.utils.data.dataloader import DataLoader

import detection
from detection.faster_rcnn import FastRCNNPredictor, obb_fasterrcnn_resnet50_fpn
from infer import load_model_and_dataset

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

COLORMAP_JET = cv2.COLORMAP_JET


# ─────────────────────────────────────────────────────────────
# Helper: tensor to displayable BGR
# ─────────────────────────────────────────────────────────────

def tensor_to_bgr(t):
    im = t.permute(1, 2, 0).cpu().numpy()
    im = np.clip(im * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(im, cv2.COLOR_RGB2BGR)


def resize_display(img, max_w=640):
    h, w = img.shape[:2]
    if w > max_w:
        scale = max_w / w
        img = cv2.resize(img, (max_w, int(h * scale)))
    return img


# ─────────────────────────────────────────────────────────────
# Objectness heatmap (for a single image)
# ─────────────────────────────────────────────────────────────

def objectness_frame_for_image(im_bgr, objectness_per_level, title=""):
    """
    Create a tiled image: [original | heatmap_L0 | heatmap_L1 | ...]
    """
    h, w = im_bgr.shape[:2]
    panels = [im_bgr.copy()]

    for lvl, logits in enumerate(objectness_per_level):
        # logits: (1, num_anchors, H_f, W_f)
        prob = torch.sigmoid(logits[0])      # (num_anchors, H, W)
        heat = prob.max(0).values.cpu().numpy()    # (H, W)

        heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
        heat_u8 = (heat * 255).astype(np.uint8)
        heat_resized = cv2.resize(heat_u8, (w, h), interpolation=cv2.INTER_LINEAR)
        heat_color = cv2.applyColorMap(heat_resized, COLORMAP_JET)

        blend = cv2.addWeighted(im_bgr, 0.45, heat_color, 0.55, 0)
        cv2.putText(blend, f"FPN L{lvl}", (5, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        panels.append(blend)

    tile = np.concatenate(panels, axis=1)

    if title:
        bar = np.zeros((32, tile.shape[1], 3), np.uint8)
        cv2.putText(bar, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    (255, 255, 255), 2)
        tile = np.concatenate([bar, tile], axis=0)

    return tile


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def visualize_rpn(args):
    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)

    dataset_config = config['dataset_params']
    train_config   = config['train_params']
    task_name      = train_config['task_name']
    use_obb        = train_config.get('use_obb', False)

    # ─── Load model ───
    try:
        model, voc, test_loader, use_obb = load_model_and_dataset(args, config)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        return

    model.eval()

    # ─── Load fixed 5 val images ───
    val_ds = SceneTextDataset('test', root_dir=dataset_config['root_dir'],
                               return_angles=use_obb)
    # Take first 5 images
    vis_images = []
    vis_targets = []
    vis_bgrs = []
    for idx in range(min(5, len(val_ds))):
        im_t, tgt, fname = val_ds[idx]
        vis_images.append(im_t.float().unsqueeze(0).to(device))
        vis_targets.append(tgt)
        vis_bgrs.append(resize_display(tensor_to_bgr(im_t)))

    # ─── Output dirs ───
    not_sub = 'not_for_submission'
    obj_dir  = os.path.join(not_sub, 'objectness')
    prop_dir = os.path.join(not_sub, 'object_proposals')
    bb_dir   = os.path.join(not_sub, 'bb_assignments')
    os.makedirs(obj_dir,  exist_ok=True)
    os.makedirs(prop_dir, exist_ok=True)
    os.makedirs(bb_dir,   exist_ok=True)

    # ═══ Part 1: Objectness heatmaps & Proposals ════════════

    for img_idx, (im_tensor, im_bgr) in enumerate(zip(vis_images, vis_bgrs)):
        captured = {}

        def rpn_head_hook(module, input, output):
            logits, _ = output
            captured['objectness'] = [l.detach().cpu() for l in logits]

        def rpn_hook(module, input, output):
            boxes, _ = output
            captured['proposals'] = [b.detach().cpu().numpy() for b in boxes]

        h1 = model.rpn.head.register_forward_hook(rpn_head_hook)
        h2 = model.rpn.register_forward_hook(rpn_hook)

        with torch.no_grad():
            model(im_tensor, None)

        h1.remove(); h2.remove()

        # Objectness image
        if 'objectness' in captured:
            obj_img = objectness_frame_for_image(
                im_bgr, captured['objectness'],
                title=f"Objectness Heatmap — {task_name} | img {img_idx+1}")
            obj_png = os.path.join(obj_dir, f'{task_name}_img_{img_idx+1}_objectness.png')
            cv2.imwrite(obj_png, obj_img)
            print(f"[VIS] Objectness: {obj_png}")

            # Save as GIF with just one frame (real GIF needs a trained model run at intervals)
            obj_rgb = cv2.cvtColor(obj_img, cv2.COLOR_BGR2RGB)
            gif_path = os.path.join(obj_dir, f'img_{img_idx+1}.gif')
            imageio.mimsave(gif_path, [obj_rgb], duration=1.0, loop=0)
            print(f"[VIS] Objectness GIF: {gif_path}")

        # Proposals image
        if 'proposals' in captured and img_idx < len(captured['proposals']):
            props = captured['proposals'][img_idx]
            prop_img = im_bgr.copy()
            for prop in props[:100]:  # top 100
                x1, y1, x2, y2 = int(prop[0]), int(prop[1]), int(prop[2]), int(prop[3])
                cv2.rectangle(prop_img, (x1, y1), (x2, y2), (255, 128, 0), 1)
            cv2.putText(prop_img, f"{len(props)} proposals", (5, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)

            prop_png = os.path.join(prop_dir, f'{task_name}_img_{img_idx+1}_proposals.png')
            cv2.imwrite(prop_png, prop_img)
            print(f"[VIS] Proposals: {prop_png}")

            prop_rgb = cv2.cvtColor(prop_img, cv2.COLOR_BGR2RGB)
            gif_path = os.path.join(prop_dir, f'img_{img_idx+1}.gif')
            imageio.mimsave(gif_path, [prop_rgb], duration=1.0, loop=0)
            print(f"[VIS] Proposals GIF: {gif_path}")

    # ═══ Part 2: BBox Assignments ════════════════════════════

    model.train()
    captured_assign = {}

    original_assign = model.rpn.assign_targets_to_anchors

    def patched_assign(anchors, targets):
        result = original_assign(anchors, targets)
        lbl, matched = result
        captured_assign['labels']  = [l.detach().cpu() for l in lbl]
        captured_assign['anchors'] = [a.detach().cpu() for a in anchors]
        return result

    model.rpn.assign_targets_to_anchors = patched_assign

    try:
        all_im = [im[0].to(device) for im in vis_images]  # List of (1,C,H,W) -> (C,H,W)
        all_im = [im.squeeze(0) for im in vis_images]

        prep_targets = []
        for tgt in vis_targets:
            if 'bboxes' in tgt:
                pt = {'boxes': tgt['bboxes'].float().to(device),
                      'labels': tgt['labels'].long().to(device)}
            else:
                pt = {'boxes': tgt['boxes'].float().to(device),
                      'labels': tgt['labels'].long().to(device)}
            if use_obb and 'angles' in tgt:
                pt['angles'] = tgt['angles'].float().to(device)
            prep_targets.append(pt)

        images_for_assign = [im.float().to(device) for im in all_im]

        with torch.no_grad():
            model(images_for_assign, prep_targets)

    except Exception as e:
        print(f"[WARN] BBox assignment forward error: {e}")

    model.rpn.assign_targets_to_anchors = original_assign
    model.eval()

    if 'labels' in captured_assign:
        print(f"\n[VIS] Saving bbox assignments...")
        for img_idx, im_bgr in enumerate(vis_bgrs):
            if img_idx >= len(captured_assign['labels']):
                continue

            lbl = captured_assign['labels'][img_idx]
            anc = captured_assign['anchors'][img_idx]

            h_img, w_img = im_bgr.shape[:2]

            pos_mask = lbl == 1
            neg_mask = lbl == 0

            pos_anc = anc[pos_mask].numpy()
            neg_anc = anc[neg_mask].numpy()

            print(f"  img_{img_idx+1}: {pos_mask.sum()} positive, {neg_mask.sum()} negative anchors")

            vis_img = im_bgr.copy()

            # Draw top-10 positive anchors (green)
            if len(pos_anc) > 10:
                pos_anc_sample = pos_anc[np.random.choice(len(pos_anc), 10, replace=False)]
            else:
                pos_anc_sample = pos_anc
                
            for box in pos_anc_sample:
                x1, y1, x2, y2 = (int(np.clip(box[0], 0, w_img-1)),
                                   int(np.clip(box[1], 0, h_img-1)),
                                   int(np.clip(box[2], 0, w_img-1)),
                                   int(np.clip(box[3], 0, h_img-1)))
                cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 220, 0), 2)

            # Draw top-10 negative anchors (red)
            if len(neg_anc) > 10:
                neg_anc_sample = neg_anc[np.random.choice(len(neg_anc), 10, replace=False)]
            else:
                neg_anc_sample = neg_anc
                
            for box in neg_anc_sample:
                x1, y1, x2, y2 = (int(np.clip(box[0], 0, w_img-1)),
                                   int(np.clip(box[1], 0, h_img-1)),
                                   int(np.clip(box[2], 0, w_img-1)),
                                   int(np.clip(box[3], 0, h_img-1)))
                cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 0, 220), 2)

            # Legend
            legend_h = 60
            legend = np.zeros((legend_h, vis_img.shape[1], 3), np.uint8)
            cv2.putText(legend, f"GREEN = Positive anchors (top 10 of {pos_mask.sum()})",
                        (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2)
            cv2.putText(legend, f"RED   = Negative anchors (sampled 10 of {neg_mask.sum()})",
                        (5, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 220), 2)

            final = np.concatenate([legend, vis_img], axis=0)
            out_path = os.path.join(bb_dir, f'img_{img_idx+1}.png')
            cv2.imwrite(out_path, final)
            print(f"[VIS] Bbox assignment: {out_path}")

    print("\n[DONE] RPN visualization complete.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Standalone RPN visualization')
    parser.add_argument('--config', dest='config_path',
                        default='config/st.yaml', type=str)
    args = parser.parse_args()
    visualize_rpn(args)
