from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import torchvision
from torch import nn, Tensor
from torchvision.ops import boxes as box_ops, roi_align

from . import _utils as det_utils

import numpy as np


# ---------------------------------------------------------------------------
# Angle helpers
# ---------------------------------------------------------------------------

def angle_to_bin(angle_rad, num_bins):
    """Map angle in [0, pi) -> bin index in [0, num_bins)."""
    bin_size = np.pi / num_bins
    idx = int(angle_rad / bin_size)
    return min(idx, num_bins - 1)


def bins_to_angles(bin_indices, num_bins):
    """Map bin indices -> center angles in [0, pi)."""
    bin_size = np.pi / num_bins
    return (bin_indices.float() + 0.5) * bin_size


# ---------------------------------------------------------------------------
# Axis-Aligned Loss
# ---------------------------------------------------------------------------

def fastrcnn_loss(class_logits, box_regression, labels, regression_targets):
    # type: (Tensor, Tensor, List[Tensor], List[Tensor]) -> Tuple[Tensor, Tensor]
    labels = torch.cat(labels, dim=0)
    regression_targets = torch.cat(regression_targets, dim=0)

    classification_loss = F.cross_entropy(class_logits, labels)

    sampled_pos_inds_subset = torch.where(labels > 0)[0]
    labels_pos = labels[sampled_pos_inds_subset]
    N, num_classes = class_logits.shape
    box_regression = box_regression.reshape(N, box_regression.size(-1) // 4, 4)

    box_loss = F.smooth_l1_loss(
        box_regression[sampled_pos_inds_subset, labels_pos],
        regression_targets[sampled_pos_inds_subset],
        beta=1 / 9,
        reduction="sum",
    )
    box_loss = box_loss / labels.numel()

    return classification_loss, box_loss


# ---------------------------------------------------------------------------
# OBB Loss
# ---------------------------------------------------------------------------

def fastrcnn_obb_loss(class_logits, box_regression, angle_pred,
                      labels, regression_targets, angle_targets,
                      angle_mode='regression', num_angle_bins=12,
                      angle_loss_weight=1.0):
    """
    Computes loss for oriented bounding box prediction.

    Args:
        class_logits:        (N, num_classes)
        box_regression:      (N, num_classes * 4)
        angle_pred:          (N, num_classes)           if angle_mode == 'regression'
                              (N, num_classes * num_bins) if angle_mode == 'multibin'
        labels:              List[Tensor]
        regression_targets:  List[Tensor]
        angle_targets:       List[Tensor] – GT angles in [0, pi)
        angle_mode:          'regression' or 'multibin'
        num_angle_bins:      number of bins for multibin mode
        angle_loss_weight:   weight for angle loss term
    """
    labels_cat = torch.cat(labels, dim=0)
    regression_targets_cat = torch.cat(regression_targets, dim=0)
    angle_targets_cat = torch.cat(angle_targets, dim=0)

    # Classification loss
    classification_loss = F.cross_entropy(class_logits, labels_cat)

    # Positive indices
    sampled_pos_inds_subset = torch.where(labels_cat > 0)[0]
    labels_pos = labels_cat[sampled_pos_inds_subset]

    N, num_classes = class_logits.shape
    box_regression = box_regression.reshape(N, box_regression.size(-1) // 4, 4)

    # Box regression loss (only on positives, for the correct class)
    box_loss = F.smooth_l1_loss(
        box_regression[sampled_pos_inds_subset, labels_pos],
        regression_targets_cat[sampled_pos_inds_subset],
        beta=1 / 9,
        reduction="sum",
    )
    box_loss = box_loss / labels_cat.numel()

    # Angle loss
    if sampled_pos_inds_subset.numel() == 0:
        angle_loss = torch.tensor(0.0, device=class_logits.device)
    else:
        gt_angles_pos = angle_targets_cat[sampled_pos_inds_subset]  # [num_pos]

        if angle_mode == 'regression':
            # angle_pred: (N, num_classes) -> pick angle for each GT class
            angle_pred_per_class = angle_pred.reshape(N, num_classes)
            pred_angles_pos = angle_pred_per_class[sampled_pos_inds_subset, labels_pos]  # [num_pos]
            angle_loss = F.smooth_l1_loss(pred_angles_pos, gt_angles_pos,
                                           beta=1 / 9, reduction='mean')

        else:  # multibin
            # angle_pred: (N, num_classes * num_bins)
            angle_pred_per_class = angle_pred.reshape(N, num_classes, num_angle_bins)
            pred_bins = angle_pred_per_class[sampled_pos_inds_subset, labels_pos]  # [num_pos, num_bins]

            # Convert GT angles to bin indices
            bin_size = np.pi / num_angle_bins
            gt_bins = (gt_angles_pos / bin_size).long().clamp(0, num_angle_bins - 1)

            angle_loss = F.cross_entropy(pred_bins, gt_bins)

    total_angle_loss = angle_loss_weight * angle_loss

    return classification_loss, box_loss, total_angle_loss


# ---------------------------------------------------------------------------
# RoIHeads (axis-aligned, unchanged)
# ---------------------------------------------------------------------------

class RoIHeads(nn.Module):
    __annotations__ = {
        "box_coder": det_utils.BoxCoder,
        "proposal_matcher": det_utils.Matcher,
        "fg_bg_sampler": det_utils.BalancedPositiveNegativeSampler,
    }

    def __init__(
        self,
        box_roi_pool,
        box_head,
        box_predictor,
        fg_iou_thresh,
        bg_iou_thresh,
        batch_size_per_image,
        positive_fraction,
        bbox_reg_weights,
        score_thresh,
        nms_thresh,
        detections_per_img,
    ):
        super().__init__()

        self.box_similarity = box_ops.box_iou
        self.proposal_matcher = det_utils.Matcher(fg_iou_thresh, bg_iou_thresh,
                                                   allow_low_quality_matches=False)
        self.fg_bg_sampler = det_utils.BalancedPositiveNegativeSampler(
            batch_size_per_image, positive_fraction)

        if bbox_reg_weights is None:
            bbox_reg_weights = (10.0, 10.0, 5.0, 5.0)
        self.box_coder = det_utils.BoxCoder(bbox_reg_weights)

        self.box_roi_pool = box_roi_pool
        self.box_head = box_head
        self.box_predictor = box_predictor

        self.score_thresh = score_thresh
        self.nms_thresh = nms_thresh
        self.detections_per_img = detections_per_img

    def assign_targets_to_proposals(self, proposals, gt_boxes, gt_labels):
        matched_idxs = []
        labels = []
        for proposals_in_image, gt_boxes_in_image, gt_labels_in_image in zip(
                proposals, gt_boxes, gt_labels):
            if gt_boxes_in_image.numel() == 0:
                device = proposals_in_image.device
                clamped_matched_idxs_in_image = torch.zeros(
                    (proposals_in_image.shape[0],), dtype=torch.int64, device=device)
                labels_in_image = torch.zeros(
                    (proposals_in_image.shape[0],), dtype=torch.int64, device=device)
            else:
                match_quality_matrix = box_ops.box_iou(gt_boxes_in_image, proposals_in_image)
                matched_idxs_in_image = self.proposal_matcher(match_quality_matrix)
                clamped_matched_idxs_in_image = matched_idxs_in_image.clamp(min=0)
                labels_in_image = gt_labels_in_image[clamped_matched_idxs_in_image]
                labels_in_image = labels_in_image.to(dtype=torch.int64)
                bg_inds = matched_idxs_in_image == self.proposal_matcher.BELOW_LOW_THRESHOLD
                labels_in_image[bg_inds] = 0
                ignore_inds = matched_idxs_in_image == self.proposal_matcher.BETWEEN_THRESHOLDS
                labels_in_image[ignore_inds] = -1
            matched_idxs.append(clamped_matched_idxs_in_image)
            labels.append(labels_in_image)
        return matched_idxs, labels

    def subsample(self, labels):
        sampled_pos_inds, sampled_neg_inds = self.fg_bg_sampler(labels)
        sampled_inds = []
        for img_idx, (pos_inds_img, neg_inds_img) in enumerate(
                zip(sampled_pos_inds, sampled_neg_inds)):
            img_sampled_inds = torch.where(pos_inds_img | neg_inds_img)[0]
            sampled_inds.append(img_sampled_inds)
        return sampled_inds

    def add_gt_proposals(self, proposals, gt_boxes):
        proposals = [torch.cat((proposal, gt_box))
                     for proposal, gt_box in zip(proposals, gt_boxes)]
        return proposals

    def check_targets(self, targets):
        if targets is None:
            raise ValueError("targets should not be None")
        if not all(["boxes" in t for t in targets]):
            raise ValueError("Every element of targets should have a boxes key")
        if not all(["labels" in t for t in targets]):
            raise ValueError("Every element of targets should have a labels key")

    def select_training_samples(self, proposals, targets):
        self.check_targets(targets)
        if targets is None:
            raise ValueError("targets should not be None")
        dtype = proposals[0].dtype
        device = proposals[0].device

        gt_boxes = [t["boxes"].to(dtype) for t in targets]
        gt_labels = [t["labels"] for t in targets]

        proposals = self.add_gt_proposals(proposals, gt_boxes)
        matched_idxs, labels = self.assign_targets_to_proposals(proposals, gt_boxes, gt_labels)
        sampled_inds = self.subsample(labels)
        matched_gt_boxes = []
        num_images = len(proposals)
        for img_id in range(num_images):
            img_sampled_inds = sampled_inds[img_id]
            proposals[img_id] = proposals[img_id][img_sampled_inds]
            labels[img_id] = labels[img_id][img_sampled_inds]
            matched_idxs[img_id] = matched_idxs[img_id][img_sampled_inds]

            gt_boxes_in_image = gt_boxes[img_id]
            if gt_boxes_in_image.numel() == 0:
                gt_boxes_in_image = torch.zeros((1, 4), dtype=dtype, device=device)
            matched_gt_boxes.append(gt_boxes_in_image[matched_idxs[img_id]])

        regression_targets = self.box_coder.encode(matched_gt_boxes, proposals)
        return proposals, matched_idxs, labels, regression_targets

    def postprocess_detections(self, class_logits, box_regression, proposals, image_shapes):
        device = class_logits.device
        num_classes = class_logits.shape[-1]

        boxes_per_image = [boxes_in_image.shape[0] for boxes_in_image in proposals]
        pred_boxes = self.box_coder.decode(box_regression, proposals)

        pred_scores = F.softmax(class_logits, -1)

        pred_boxes_list = pred_boxes.split(boxes_per_image, 0)
        pred_scores_list = pred_scores.split(boxes_per_image, 0)

        all_boxes = []
        all_scores = []
        all_labels = []
        for boxes, scores, image_shape in zip(pred_boxes_list, pred_scores_list, image_shapes):
            boxes = box_ops.clip_boxes_to_image(boxes, image_shape)
            labels = torch.arange(num_classes, device=device)
            labels = labels.view(1, -1).expand_as(scores)

            boxes = boxes[:, 1:]
            scores = scores[:, 1:]
            labels = labels[:, 1:]

            boxes = boxes.reshape(-1, 4)
            scores = scores.reshape(-1)
            labels = labels.reshape(-1)

            inds = torch.where(scores > self.score_thresh)[0]
            boxes, scores, labels = boxes[inds], scores[inds], labels[inds]

            keep = box_ops.remove_small_boxes(boxes, min_size=1e-2)
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]

            keep = box_ops.batched_nms(boxes, scores, labels, self.nms_thresh)
            keep = keep[:self.detections_per_img]
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]

            all_boxes.append(boxes)
            all_scores.append(scores)
            all_labels.append(labels)

        return all_boxes, all_scores, all_labels

    def forward(self, features, proposals, image_shapes, targets=None):
        if targets is not None:
            for t in targets:
                floating_point_types = (torch.float, torch.double, torch.half)
                if not t["boxes"].dtype in floating_point_types:
                    raise TypeError(
                        f"target boxes must of float type, instead got {t['boxes'].dtype}")
                if not t["labels"].dtype == torch.int64:
                    raise TypeError(
                        f"target labels must of int64 type, instead got {t['labels'].dtype}")

        if self.training:
            proposals, matched_idxs, labels, regression_targets = \
                self.select_training_samples(proposals, targets)
        else:
            labels = None
            regression_targets = None
            matched_idxs = None

        box_features = self.box_roi_pool(features, proposals, image_shapes)
        box_features = self.box_head(box_features)
        class_logits, box_regression = self.box_predictor(box_features)

        result: List[Dict[str, torch.Tensor]] = []
        losses = {}
        if self.training:
            if labels is None:
                raise ValueError("labels cannot be None")
            if regression_targets is None:
                raise ValueError("regression_targets cannot be None")
            loss_classifier, loss_box_reg = fastrcnn_loss(
                class_logits, box_regression, labels, regression_targets)
            losses = {"loss_classifier": loss_classifier, "loss_box_reg": loss_box_reg}
        else:
            boxes, scores, labels = self.postprocess_detections(
                class_logits, box_regression, proposals, image_shapes)
            num_images = len(boxes)
            for i in range(num_images):
                result.append({
                    "boxes": boxes[i],
                    "labels": labels[i],
                    "scores": scores[i],
                })

        return result, losses


# ---------------------------------------------------------------------------
# OrientedRoIHeads (OBB prediction)
# ---------------------------------------------------------------------------

class OrientedRoIHeads(RoIHeads):
    """
    Extends RoIHeads to predict oriented bounding boxes.
    Only the ROI Head predictor (box_predictor) is expected to be
    an OBBFastRCNNPredictor that also outputs angle predictions.

    The angle_mode and angle_loss_weight are passed in so that the
    loss computation can be customized.
    """

    def __init__(
        self,
        box_roi_pool,
        box_head,
        box_predictor,
        fg_iou_thresh,
        bg_iou_thresh,
        batch_size_per_image,
        positive_fraction,
        bbox_reg_weights,
        score_thresh,
        nms_thresh,
        detections_per_img,
        angle_mode='regression',
        num_angle_bins=12,
        angle_loss_weight=1.0,
    ):
        super().__init__(
            box_roi_pool, box_head, box_predictor,
            fg_iou_thresh, bg_iou_thresh, batch_size_per_image,
            positive_fraction, bbox_reg_weights,
            score_thresh, nms_thresh, detections_per_img,
        )
        self.angle_mode = angle_mode
        self.num_angle_bins = num_angle_bins
        self.angle_loss_weight = angle_loss_weight

    def check_targets(self, targets):
        super().check_targets(targets)
        # Angles are optional at check time (they may not be present in eval)

    def select_training_samples_obb(self, proposals, targets):
        """Like select_training_samples but also extracts GT angles."""
        self.check_targets(targets)
        dtype = proposals[0].dtype
        device = proposals[0].device

        gt_boxes = [t["boxes"].to(dtype) for t in targets]
        gt_labels = [t["labels"] for t in targets]
        # GT angles in [0, pi) — may not be in targets during eval
        gt_angles = [t.get("angles", torch.zeros(t["boxes"].shape[0], device=device))
                     for t in targets]

        proposals = self.add_gt_proposals(proposals, gt_boxes)
        matched_idxs, labels = self.assign_targets_to_proposals(
            proposals, gt_boxes, gt_labels)
        sampled_inds = self.subsample(labels)

        matched_gt_boxes = []
        matched_gt_angles = []
        num_images = len(proposals)
        for img_id in range(num_images):
            img_sampled_inds = sampled_inds[img_id]
            proposals[img_id] = proposals[img_id][img_sampled_inds]
            labels[img_id] = labels[img_id][img_sampled_inds]
            matched_idxs[img_id] = matched_idxs[img_id][img_sampled_inds]

            gt_boxes_in_image = gt_boxes[img_id]
            gt_angles_in_image = gt_angles[img_id]
            if gt_boxes_in_image.numel() == 0:
                gt_boxes_in_image = torch.zeros((1, 4), dtype=dtype, device=device)
                gt_angles_in_image = torch.zeros(1, dtype=dtype, device=device)

            matched_gt_boxes.append(gt_boxes_in_image[matched_idxs[img_id]])
            matched_gt_angles.append(gt_angles_in_image[matched_idxs[img_id]])

        regression_targets = self.box_coder.encode(matched_gt_boxes, proposals)
        return proposals, matched_idxs, labels, regression_targets, matched_gt_angles

    def postprocess_detections_obb(self, class_logits, box_regression, angle_pred,
                                    proposals, image_shapes):
        """Postprocess including angle decoding."""
        device = class_logits.device
        num_classes = class_logits.shape[-1]

        boxes_per_image = [b.shape[0] for b in proposals]
        pred_boxes = self.box_coder.decode(box_regression, proposals)
        pred_scores = F.softmax(class_logits, -1)

        # Decode angles
        if self.angle_mode == 'regression':
            angle_pred_per_class = angle_pred.reshape(-1, num_classes)
        else:
            angle_pred_per_class = angle_pred.reshape(-1, num_classes, self.num_angle_bins)

        pred_boxes_list = pred_boxes.split(boxes_per_image, 0)
        pred_scores_list = pred_scores.split(boxes_per_image, 0)
        if self.angle_mode == 'regression':
            pred_angles_list = angle_pred_per_class.split(boxes_per_image, 0)
        else:
            pred_angles_list = angle_pred_per_class.split(boxes_per_image, 0)

        all_boxes = []
        all_scores = []
        all_labels = []
        all_angles = []

        for boxes, scores, angles, image_shape in zip(
                pred_boxes_list, pred_scores_list, pred_angles_list, image_shapes):
            boxes = box_ops.clip_boxes_to_image(boxes, image_shape)

            labels = torch.arange(num_classes, device=device)
            labels = labels.view(1, -1).expand_as(scores)

            # Remove background
            boxes = boxes[:, 1:]
            scores = scores[:, 1:]
            labels = labels[:, 1:]
            if self.angle_mode == 'regression':
                angles = angles[:, 1:]          # (N, num_classes-1)
            else:
                angles = angles[:, 1:, :]       # (N, num_classes-1, num_bins)

            boxes = boxes.reshape(-1, 4)
            scores = scores.reshape(-1)
            labels = labels.reshape(-1)

            if self.angle_mode == 'regression':
                angles = angles.reshape(-1)
                # Clamp to [0, pi)
                angles = angles.clamp(0.0, np.pi - 1e-6)
            else:
                # Convert logits to angle: argmax -> bin center
                angles = angles.reshape(-1, self.num_angle_bins)
                bin_indices = angles.argmax(dim=-1)
                angles = bins_to_angles(bin_indices, self.num_angle_bins)

            # Filter by score
            inds = torch.where(scores > self.score_thresh)[0]
            boxes, scores, labels, angles = (boxes[inds], scores[inds],
                                              labels[inds], angles[inds])

            # Remove small boxes
            keep = box_ops.remove_small_boxes(boxes, min_size=1e-2)
            boxes, scores, labels, angles = (boxes[keep], scores[keep],
                                              labels[keep], angles[keep])

            # NMS
            keep = box_ops.batched_nms(boxes, scores, labels, self.nms_thresh)
            keep = keep[:self.detections_per_img]
            boxes, scores, labels, angles = (boxes[keep], scores[keep],
                                              labels[keep], angles[keep])

            all_boxes.append(boxes)
            all_scores.append(scores)
            all_labels.append(labels)
            all_angles.append(angles)

        return all_boxes, all_scores, all_labels, all_angles

    def forward(self, features, proposals, image_shapes, targets=None):
        if targets is not None:
            for t in targets:
                floating_point_types = (torch.float, torch.double, torch.half)
                if not t["boxes"].dtype in floating_point_types:
                    raise TypeError(
                        f"target boxes must of float type, instead got {t['boxes'].dtype}")
                if not t["labels"].dtype == torch.int64:
                    raise TypeError(
                        f"target labels must of int64 type, instead got {t['labels'].dtype}")

        if self.training:
            proposals, matched_idxs, labels, regression_targets, angle_targets = \
                self.select_training_samples_obb(proposals, targets)
        else:
            labels = None
            regression_targets = None
            matched_idxs = None
            angle_targets = None

        box_features = self.box_roi_pool(features, proposals, image_shapes)
        box_features = self.box_head(box_features)

        # OBBFastRCNNPredictor returns 3 outputs: scores, bbox_deltas, angle_pred
        class_logits, box_regression, angle_pred = self.box_predictor(box_features)

        result: List[Dict[str, torch.Tensor]] = []
        losses = {}

        if self.training:
            loss_classifier, loss_box_reg, loss_angle = fastrcnn_obb_loss(
                class_logits, box_regression, angle_pred,
                labels, regression_targets, angle_targets,
                angle_mode=self.angle_mode,
                num_angle_bins=self.num_angle_bins,
                angle_loss_weight=1.0,   # weight applied externally in train.py (supports warmup)
            )
            losses = {
                "loss_classifier": loss_classifier,
                "loss_box_reg": loss_box_reg,
                "loss_angle": loss_angle,
            }
        else:
            boxes, scores, det_labels, angles = self.postprocess_detections_obb(
                class_logits, box_regression, angle_pred, proposals, image_shapes)
            num_images = len(boxes)
            for i in range(num_images):
                result.append({
                    "boxes": boxes[i],
                    "labels": det_labels[i],
                    "scores": scores[i],
                    "angles": angles[i],
                })

        return result, losses