# CV Assignment 3 — Q1: Oriented Bounding Boxes via Faster RCNN
## Setup & Training Instructions (GPU System)

---

## 1. Environment Setup

```bash
# Create and activate conda environment
conda create -n cv_a3 python=3.9 -y
conda activate cv_a3

# Install PyTorch with CUDA (adjust cu118 → your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install remaining dependencies
cd /path/to/q1/
pip install -r requirements.txt
```

Verify GPU is detected:
```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

---

## 2. Dataset Setup

The dataset is already in the `dataset/` folder inside `q1/`. Verify:
```bash
ls dataset/img | head -5      # should list .jpg files
ls dataset/annots | head -5   # should list .jpg.json files
```

The configs already have `root_dir: dataset` (relative path), so no changes are needed.

If the dataset path is different on your system, edit `config/st.yaml` and set:
```yaml
dataset_params:
  root_dir: /absolute/path/to/dataset
```

---

## 3. Quick Sanity Check (Run Before Full Training)

```bash
# Test dataset loading
python -c "
from dataset.st import SceneTextDataset
ds = SceneTextDataset('train', 'dataset', return_angles=True)
im, tgt, fname = ds[0]
print('Image shape:', im.shape)
print('Boxes:', tgt['bboxes'].shape)
print('Angles:', tgt['angles'].shape)
print('Sample angles (degrees * pi/180):', tgt['angles'][:3])
print('OK!')
"

# Test OBB annotation visualization
python visualize_obb_annotations.py
# → outputs: not_for_submission/annotation_vis/obb_annotations_grid.png
```

---

## 4. Training (All Experiments)

> **Important:** Run experiments in this order. Each experiment saves a `latest_<name>.pth`
> checkpoint that the evaluation/visualization scripts will load.

### 4.1 — Axis-Aligned Baseline (Hyperparameter Set 1)
```bash
python train.py --config config/st.yaml
```
- Takes ~3–5 hours for 30 epochs on a V100/A100
- Saves checkpoints to `st_axisaligned_hp1/`
- GIFs saved to `not_for_submission/{objectness,object_proposals,roi_head_outputs}/`
- Training curves saved to `for_submission/oriented_bbox_results/training_curves.png`

### 4.2 — Axis-Aligned Baseline (Hyperparameter Set 2)
```bash
python train.py --config config/st_hp2.yaml
```
- Softer RPN thresholds (fg=0.5 vs 0.7), smaller batch, lower LR
- Saves to `st_axisaligned_hp2/`

### 4.3 — OBB with Regression Angle Prediction
```bash
python train.py --config config/st_obb.yaml
```
- Predicts one continuous angle per detection
- Saves to `st_obb_regression/`
- Loss includes `loss_angle` term

### 4.4 — OBB with Multi-Bin Angle Classification
```bash
python train.py --config config/st_obb_multibin.yaml
```
- 12 discrete bins (15° each) for angle prediction
- Saves to `st_obb_multibin/`

---

## 5. Standalone Visualizations (After Training)

After each training run completes, you can generate extra visualizations:

```bash
# RPN visualizations (objectness, proposals, bbox assignments)
python visualize_rpn.py --config config/st.yaml
python visualize_rpn.py --config config/st_hp2.yaml
```

This produces:
- `not_for_submission/objectness/img_1.gif`, `img_2.gif`
- `not_for_submission/object_proposals/img_1.gif`, `img_2.gif`
- `not_for_submission/bb_assignments/img_1.png`, `img_2.png`

---

## 6. Inference (Qualitative Results)

```bash
# Axis-aligned
python infer.py --config config/st.yaml --infer_samples

# OBB (regression)
python infer.py --config config/st_obb.yaml --infer_samples

# OBB (multibin)
python infer.py --config config/st_obb_multibin.yaml --infer_samples
```

Outputs saved to:
- `not_for_submission/infer_samples/<task_name>/sample_00.png` etc.
- `for_submission/oriented_bbox_results/qualitative_results.png` (collage)

---

## 7. Quantitative Evaluation (mAP)

```bash
# Evaluate axis-aligned baseline
python evaluate_obb.py --config config/st.yaml

# Evaluate OBB regression model
python evaluate_obb.py --config config/st_obb.yaml

# Evaluate OBB multi-bin model
python evaluate_obb.py --config config/st_obb_multibin.yaml
```

Each evaluation run computes:
- **mAP @ IoU = 0.25, 0.50, 0.75**
- **Precision-Recall curves** per class at each IoU threshold
- Saves JSON and PNG results to `not_for_submission/eval_results/<task_name>/`
- Saves summary to `for_submission/oriented_bbox_results/`

---

## 8. Full Recommended Run Order (On GPU Server)

```bash
# Step 1: Sanity check
python visualize_obb_annotations.py

# Step 2: Axis-aligned baseline (both HP sets)
python train.py --config config/st.yaml
python visualize_rpn.py --config config/st.yaml
python infer.py --config config/st.yaml --infer_samples --evaluate

python train.py --config config/st_hp2.yaml
python visualize_rpn.py --config config/st_hp2.yaml

# Step 3: OBB training
python train.py --config config/st_obb.yaml
python infer.py --config config/st_obb.yaml --infer_samples --evaluate
python evaluate_obb.py --config config/st_obb.yaml

python train.py --config config/st_obb_multibin.yaml
python infer.py --config config/st_obb_multibin.yaml --infer_samples --evaluate
python evaluate_obb.py --config config/st_obb_multibin.yaml
```

---

## 9. Hyperparameter Tuning Guide

### Angle Loss Weight (Section 1.2)
Edit `st_obb.yaml` → `angle_loss_weight`:
- Start with `1.0` (default)
- If box detection degrades, try `0.1` or `0.5`
- If angle prediction is poor, try `2.0`

### Bin Size for Multi-Bin (Section 1.2)
Edit `st_obb_multibin.yaml` → `num_angle_bins`:
- `12` bins = 15° per bin (default)
- `6` bins = 30° per bin (coarser)
- `18` bins = 10° per bin (finer)

### Learning Rate
- Default: `1e-4` for 30 epochs
- If loss diverges: reduce to `5e-5`
- If training is stable and fast: try `2e-4`

---

## 10. Output File Structure

```
q1/
├── for_submission/
│   └── oriented_bbox_results/
│       ├── training_curves.png          ← Loss curves (for submission)
│       ├── qualitative_results.png       ← GT vs predicted collage
│       ├── eval_summary_*.txt            ← mAP table
│       └── map_bars_*.png                ← mAP bar charts
│
└── not_for_submission/
    ├── bb_assignments/
    │   └── img_1.png, img_2.png          ← Pos/neg anchors
    ├── objectness/
    │   └── img_1.gif, img_2.gif          ← Objectness evolution GIFs
    ├── object_proposals/
    │   └── img_1.gif, img_2.gif          ← Proposal evolution GIFs
    ├── roi_head_outputs/
    │   └── img_1.gif, img_2.gif          ← Proposal→detection GIFs
    ├── training_logs/
    │   └── *_log.json                    ← Full loss logs per epoch
    ├── annotation_vis/
    │   └── obb_annotations_grid.png      ← Dataset OBB visualization
    └── eval_results/
        └── <task_name>/                  ← PR curves, detailed metrics
```

---

## 11. Troubleshooting

### CUDA out of memory
Reduce batch size in train.py line (DataLoader batch_size=4 → 2):
```python
train_loader = DataLoader(train_ds, batch_size=2, ...)
```

### "No checkpoint found" error
Ensure you've run training before inference/evaluation.
Check that the `task_name` in config matches the directory name.

### GIF creation fails
```bash
pip install imageio[ffmpeg]
# or
pip install imageio pillow
```

### Shapely not installed
```bash
pip install shapely
```

### Loss NaN / exploding
- Gradient clipping is already enabled (max_norm=10.0)
- Reduce LR: `lr: 5e-5`
- Check dataset for corrupted images: `python -c "from dataset.st import SceneTextDataset; ds = SceneTextDataset('train','dataset'); [ds[i] for i in range(len(ds))]"`

---

## 12. Expected Training Behavior

| Model | Epoch 1 | Epoch 10 | Epoch 30 | Expected mAP@0.5 |
|-------|---------|----------|----------|-----------------|
| Axis-aligned HP1 | High losses | Converging | Low losses | 0.3–0.5 |
| Axis-aligned HP2 | Slower start | Converging | Low losses | 0.25–0.45 |
| OBB Regression | +angle loss | Converging | Low losses | 0.2–0.4 (rotated) |
| OBB Multibin | +angle loss | Converging | Low losses | 0.2–0.4 (rotated) |

Scene text detection is hard (small, varied-angle text), so mAP values may be lower.
The GIFs will clearly show improvement from random proposals → structured detections.

---

## 13. Zip for Submission

```bash
cd /path/to/q1/
zip -r q1_submission.zip for_submission/ \
    dataset/st.py detection/ train.py infer.py \
    evaluate_obb.py visualize_rpn.py visualize_obb_annotations.py \
    config/ requirements.txt INSTRUCTIONS.md
```
