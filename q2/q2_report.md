# Q2 Report: Multi-Task Learning (Segmentation + Depth)

## Required WandB Links

- Vanilla Multi-Task U-Net: <https://wandb.ai/groverraghav11-iiit-hyderabad/Multi-Task-Learning-Assignment/runs/9pzzt8wg>
- U-Net without Skip Connections: <https://wandb.ai/groverraghav11-iiit-hyderabad/Multi-Task-Learning-Assignment/runs/nvdd1ksi>
- U-Net with Residual Blocks: <https://wandb.ai/groverraghav11-iiit-hyderabad/Multi-Task-Learning-Assignment/runs/ytczak9h>

## Folder Map

- vanialla_unet/
- without_skip/
- residual/
- comparisons/

## What Each Image Represents

For each model folder (vanialla_unet, without_skip, residual):

1. losses.png

- Train/validation loss curves (combined and/or task-wise).

1. mIOU_plot.png

- Segmentation quality trend over epochs.

1. RMSE_plot.png

- Depth error trend over epochs (lower is better).

1. qualitative_results.png

- Side-by-side examples: image, GT mask, predicted mask, GT depth, predicted depth.
- 10 examples should be shown.

There can be more images if you want to show additional insights (e.g. boundary quality, failure cases) or multiple images for a visualization (e.g. individual losses along with total loss).

## 2.1 Vanilla Multi-Task U-Net

- Combined loss used (formula and coefficients):
- Why this combination:
- Final test metrics:
  - mIoU: 0.6912
  - RMSE: 0.0215
  - Final test loss: 0.1078

## 2.2 U-Net without Skip Connections

- Final test metrics:
  - mIoU: 0.6339
  - RMSE: 0.0232
  - Final test loss: 0.1769
- Comparison with vanilla (brief):
  - Segmentation boundaries:
  - Depth quality:

## 2.3 U-Net with Residual Connections

- Residual block summary:
- Final test metrics:
  - mIoU: 0.6778
  - RMSE: 0.0240
  - Final test loss: 0.1150
- Comparison with vanilla (brief):
  - Segmentation boundaries:
  - Depth quality:

## Comparison Table

| Model Variant       | mIoU   | RMSE   | Final Test Loss |
|---------------------|--------|--------|-----------------|
| Vanilla UNet        | 0.6912 | 0.0215 | 0.1078          |
| Without skip UNet   | 0.6339 | 0.0232 | 0.1769          |
| With Residual UNet  | 0.6778 | 0.0240 | 0.1150          |

## Comparison Images (in comparisons/)

- comparison_plots_if_any.png
  - Put cross-model metric comparison (bar/line plot).
- comparison_results_if_any.png
  - Put cross-model qualitative visual comparison.
