# Q1 Report: Faster R-CNN Visualizations and Oriented Bounding Boxes

## Visualizations for Faster R-CNN

Place your visual outputs under `visualize_outputs` using the exact directory and file names below. We expect outputs for exactly two input images (`img_1` and `img_2`). You may change visualization styles but do not change the filenames or directory structure.

```
visualize_outputs
├── bb_assignments
│   ├── img_1.png
│   └── img_2.png
├── object_proposals
│   ├── img_1.gif
│   └── img_2.gif
├── objectness
│   ├── img_1.gif
│   └── img_2.gif
└── roi_head_outputs
   ├── img_1.gif
   └── img_2.gif
```

### Hyperparameters

Document the two hyperparameter sets used to generate the visualizations. Keep each set as a two-column table.

Hyperparameter set 1:

| Variable                    | Value  |
| --------------------------- | ------ |
| learning_rate               | 0.001  |
| weight_decay                | 0.0001 |
| momentum                    | 0.9    |
| lr_milestones               | [12, 17] |
| lr_gamma                    | 0.1    |
| batch_size                  | 4      |
| num_epochs                  | 20     |
| rpn_fg_iou_thresh           | 0.5    |
| rpn_bg_iou_thresh           | 0.2    |
| rpn_batch_size_per_image    | 256    |
| rpn_positive_fraction       | 0.5    |
| rpn_nms_thresh              | 0.7    |
| box_score_thresh            | 0.15   |
| box_nms_thresh              | 0.35   |
| box_detections_per_img      | 200    |
| box_fg_iou_thresh           | 0.5    |
| box_bg_iou_thresh           | 0.4    |
| box_batch_size_per_image    | 512    |
| box_positive_fraction       | 0.25   |

Hyperparameter set 2:

| Variable                    | Value  |
| --------------------------- | ------ |
| learning_rate               | 0.0005 |
| weight_decay                | 0.0001 |
| momentum                    | 0.9    |
| lr_milestones               | [20, 27] |
| lr_gamma                    | 0.1    |
| batch_size                  | 4      |
| num_epochs                  | 20     |
| rpn_fg_iou_thresh           | 0.5    |
| rpn_bg_iou_thresh           | 0.2    |
| rpn_batch_size_per_image    | 128    |
| rpn_positive_fraction       | 0.5    |
| rpn_nms_thresh              | 0.7    |
| box_score_thresh            | 0.20   |
| box_nms_thresh              | 0.40   |
| box_detections_per_img      | 100    |
| box_fg_iou_thresh           | 0.5    |
| box_bg_iou_thresh           | 0.4    |
| box_batch_size_per_image    | 256    |
| box_positive_fraction       | 0.25   |

## Extending Faster R-CNN for Oriented Bounding Boxes

Place oriented-bbox outputs under `oriented_bbox_results` with these files:

```
oriented_bbox_results
├── qualitative_results.png
└── training_curves.png
```

- `training_curves.png`: plots of Precision, Recall and mAP across training epochs.
- `qualitative_results.png`: 6 validation images showing predicted oriented bounding boxes overlaid on ground truth.

### Evaluation tables

Provide mAP, mean precision and mean recall for oriented bounding boxes under the two setups below.

1) Theta predicted via regression — report mAP at multiple IoU thresholds:

| IoU threshold |  mAP  | Mean Precision | Mean Recall |
| ------------: | :---: | :------------: | :---------: |
|          0.25 | 0.648 |     0.321      |    0.525    |
|           0.5 | 0.435 |     0.321      |    0.525    |
|          0.75 | 0.137 |     0.321      |    0.525    |

2) Theta discretized (classification) — report at IoU = 0.5 for several bin counts:

| Total bins for theta |  mAP  | Mean Precision | Mean Recall |
| -------------------: | :---: | :------------: | :---------: |
|                    6 | 0.507 |     0.356      |    0.588    |

Fill in the numeric entries above with your final evaluation results.
