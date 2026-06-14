"""
visualize_obb_annotations.py
=============================
Visualizes oriented bounding box ground truth annotations for a fixed set of images.

Outputs:
  not_for_submission/annotation_vis/obb_annotations_grid.png

Usage:
  python visualize_obb_annotations.py
"""

import os
import cv2
import json
import math
import random
import numpy as np
import glob

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection

from dataset.st import SceneTextDataset, obb_to_corners, normalize_angle


# ─── Config ───────────────────────────────────────────────────
ROOT_DIR   = 'dataset'
NUM_IMAGES = 6    # number of images to show in grid
SEED       = 42
OUT_DIR    = os.path.join('not_for_submission', 'annotation_vis')
os.makedirs(OUT_DIR, exist_ok=True)


def draw_obb_cv2(img, corners, color=(0, 255, 0), thickness=2):
    """Draw a single OBB (4 corners) on image using OpenCV."""
    pts = corners.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(img, [pts], isClosed=True, color=color, thickness=thickness)
    return img


def visualize_annotations():
    random.seed(SEED)

    # Load dataset
    ds = SceneTextDataset('train', root_dir=ROOT_DIR, return_angles=True)
    print(f"[INFO] Dataset has {len(ds)} training images")

    total = min(NUM_IMAGES, len(ds))
    indices = random.sample(range(len(ds)), total)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    for plot_idx, ds_idx in enumerate(indices):
        im_tensor, targets, fname = ds[ds_idx]

        # Read original image
        img_bgr = cv2.imread(fname)
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        ax = axes[plot_idx]
        ax.imshow(img_rgb)

        bboxes = targets['bboxes'].numpy()     # (N, 4) [x1,y1,x2,y2]
        angles = targets['angles'].numpy()     # (N,)   radians in [0, pi)

        ann_path = ds.annotations[ds_idx]
        with open(ann_path, 'r') as f:
            ann = json.load(f)
            objects = ann['objects']

        for i, obj in enumerate(objects):
            xc = obj['obb']['xc']
            yc = obj['obb']['yc']
            w  = obj['obb']['w']
            h  = obj['obb']['h']
            theta_deg = obj['obb']['theta']
            angle_rad = normalize_angle(theta_deg)

            corners = obb_to_corners(xc, yc, w, h, angle_rad)
            poly = MplPolygon(corners, closed=True, fill=False,
                              edgecolor='lime', linewidth=1.5)
            ax.add_patch(poly)

            # Annotate angle
            ax.text(xc, yc, f"{theta_deg:.0f}°",
                    fontsize=6, color='yellow', ha='center', va='center',
                    fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.1', facecolor='black', alpha=0.3))

        ax.axis('off')
        ax.set_title(f"{os.path.basename(fname)} | {len(objects)} boxes",
                     fontsize=10, fontweight='bold')

    # Remove unused axes
    for idx in range(total, len(axes)):
        axes[idx].axis('off')

    # Legend
    legend_patch = mpatches.Patch(edgecolor='lime', facecolor='none',
                                   linewidth=2, label='OBB (angle in degrees)')
    fig.legend(handles=[legend_patch], loc='lower center', fontsize=12,
               framealpha=0.8, ncol=1)

    plt.suptitle('Scene Text Dataset — Oriented Bounding Box Annotations',
                 fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()

    out_path = os.path.join(OUT_DIR, 'obb_annotations_grid.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[VIS] Saved OBB annotation grid: {out_path}")

    # ─── Also save individual images with OpenCV for comparison ───
    for idx in range(min(2, total)):
        ds_idx = indices[idx]
        _, targets, fname = ds[ds_idx]

        img = cv2.imread(fname)
        if img is None:
            continue

        ann_path = ds.annotations[ds_idx]
        with open(ann_path, 'r') as f:
            ann = json.load(f)
            objects = ann['objects']

        for obj in objects:
            xc = obj['obb']['xc']
            yc = obj['obb']['yc']
            w  = obj['obb']['w']
            h  = obj['obb']['h']
            theta_deg = obj['obb']['theta']
            angle_rad = normalize_angle(theta_deg)
            corners = obb_to_corners(xc, yc, w, h, angle_rad)
            draw_obb_cv2(img, corners, color=(0, 255, 0), thickness=2)

            # Mark center
            cv2.circle(img, (int(xc), int(yc)), 3, (0, 0, 255), -1)

        im_name = os.path.splitext(os.path.basename(fname))[0]
        out_cv = os.path.join(OUT_DIR, f'{im_name}_obb.png')
        cv2.imwrite(out_cv, img)
        print(f"[VIS] Saved: {out_cv}")

    # ─── Angle distribution histogram ───
    all_angles_deg = []
    for ds_idx in range(len(ds)):
        _, _, fname = ds[ds_idx]
        ann_path = ds.annotations[ds_idx]
        with open(ann_path, 'r') as f:
            try:
                ann = json.load(f)
                for obj in ann['objects']:
                    all_angles_deg.append(obj['obb']['theta'])
            except Exception:
                pass

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    ax2.hist(all_angles_deg, bins=36, range=(0, 180), color='#3498db',
             edgecolor='black', alpha=0.8)
    ax2.set_xlabel('OBB Angle (degrees)', fontsize=13)
    ax2.set_ylabel('Frequency', fontsize=13)
    ax2.set_title('Distribution of OBB Angles in Scene Text Dataset',
                  fontsize=14, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_facecolor('#f8f9fa')
    plt.tight_layout()

    hist_path = os.path.join(OUT_DIR, 'angle_distribution.png')
    plt.savefig(hist_path, dpi=150)
    plt.close()
    print(f"[VIS] Saved angle distribution: {hist_path}")
    print(f"[INFO] Total annotations: {len(all_angles_deg)}")
    print(f"[INFO] Angle range: [{min(all_angles_deg):.1f}°, {max(all_angles_deg):.1f}°]")
    print(f"[INFO] Mean angle: {np.mean(all_angles_deg):.1f}°  Std: {np.std(all_angles_deg):.1f}°")


if __name__ == '__main__':
    visualize_annotations()
