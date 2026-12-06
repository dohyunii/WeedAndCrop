"""Masked segmentation losses and confusion-matrix metrics."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class SegmentationLoss(nn.Module):
    """Combine valid-pixel mean CE and macro soft Dice over target-present classes."""

    def __init__(self, cross_entropy_weight: float = 1.0, dice_weight: float = 1.0,
                 ignore_index: int = 255, crop_protection_weight: float = 0.0) -> None:
        super().__init__()
        weights = cross_entropy_weight, dice_weight, crop_protection_weight
        if any(not math.isfinite(weight) or weight < 0 for weight in weights) or not any(weights):
            raise ValueError("Loss weights must be finite, nonnegative, and include a positive term")
        self.cross_entropy_weight = cross_entropy_weight
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index
        self.crop_protection_weight = crop_protection_weight

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return self.components(logits, targets)["loss"]

    def components(self, logits: Tensor, targets: Tensor) -> dict[str, Tensor]:
        """Return the total and unweighted active terms, with zero for disabled terms."""
        if logits.ndim != 4 or targets.shape != (logits.shape[0], *logits.shape[2:]):
            raise ValueError("Expected logits (B,C,H,W) and matching targets (B,H,W)")
        if not logits.is_floating_point() or targets.dtype != torch.long:
            raise ValueError("Expected floating-point logits and int64 targets")
        valid = targets.ne(self.ignore_index)
        if logits.dtype in {torch.float16, torch.bfloat16}:
            logits = logits.float()
        logits = logits.masked_fill(~valid.unsqueeze(1), 0)
        zero = logits.flatten()[:0].sum()
        cross_entropy = zero
        if self.cross_entropy_weight:
            cross_entropy = F.cross_entropy(logits, targets, ignore_index=self.ignore_index, reduction="sum")
            cross_entropy = cross_entropy / valid.sum().clamp_min(1)

        dice_loss = zero
        if self.dice_weight or self.crop_protection_weight:
            probabilities = logits.softmax(dim=1).masked_fill(~valid.unsqueeze(1), 0)
        if self.dice_weight:
            num_classes = logits.shape[1]
            if not self.cross_entropy_weight and torch.any(valid & ((targets < 0) | (targets >= num_classes))):
                raise ValueError("Target class ID is outside the logits' class range")
            class_ids = torch.arange(num_classes, device=targets.device).view(1, -1, 1, 1)
            truth = targets.unsqueeze(1).eq(class_ids) & valid.unsqueeze(1)
            axis = (0, 2, 3)
            target_mass = truth.sum(dim=axis)
            present = target_mass.gt(0)
            intersection = (probabilities * truth).sum(dim=axis)
            denominator = (probabilities.sum(dim=axis) + target_mass).clamp_min(1)
            dice_loss = ((1 - 2 * intersection / denominator) * present).sum() / present.sum().clamp_min(1)

        total = self.cross_entropy_weight * cross_entropy + self.dice_weight * dice_loss
        terms = {"loss": total, "cross_entropy": cross_entropy, "dice_loss": dice_loss}
        if self.crop_protection_weight:
            if logits.shape[1] != 3:
                raise ValueError("Crop protection requires background, crop, and weed logits")
            crop = targets.eq(1) & valid
            penalty = (probabilities[:, 2] * crop).sum() / crop.sum().clamp_min(1)
            terms["crop_protection"] = penalty
            terms["loss"] = total + self.crop_protection_weight * penalty
        return terms


@torch.no_grad()
def confusion_matrix(logits_or_predictions: Tensor, targets: Tensor, *, num_classes: int = 3,
                     ignore_index: int = 255) -> Tensor:
    """Count valid pixels with rows as targets and columns as predicted classes."""
    if num_classes < 1:
        raise ValueError("Number of classes must be positive")
    predictions = logits_or_predictions
    if predictions.ndim == targets.ndim + 1 and targets.ndim == 3:
        if predictions.shape[1] != num_classes:
            raise ValueError("Logit channels must match the number of classes")
        predictions = predictions.argmax(dim=1)
    if targets.ndim not in {2, 3} or predictions.shape != targets.shape:
        raise ValueError("Expected matching class-ID tensors (H,W) or (B,H,W), or batched (B,C,H,W) logits")
    if any(value.is_floating_point() or value.is_complex() for value in (targets, predictions)):
        raise ValueError("Predicted and target labels must be integer IDs")

    valid = targets.ne(ignore_index)
    truth = targets[valid].to(dtype=torch.int64)
    predicted = predictions[valid].to(dtype=torch.int64)
    bad_class = (truth < 0) | (truth >= num_classes) | (predicted < 0) | (predicted >= num_classes)
    if torch.any(bad_class):
        raise ValueError("Class IDs at valid pixels must be within the configured class range")
    return torch.bincount(truth * num_classes + predicted, minlength=num_classes**2).reshape(num_classes, num_classes)


def segmentation_metrics(matrix: Tensor) -> dict[str, Any]:
    """Derive JSON-compatible rates from aggregate confusion counts.

    Undefined rates return None. Mean IoU omits classes with no target or
    predicted pixels. Classes with false positives still contribute zero IoU.
    """
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Expected a nonempty square confusion matrix")
    if matrix.is_floating_point() or matrix.is_complex() or torch.any(matrix < 0):
        raise ValueError("Confusion matrix counts must be nonnegative integers")

    def rate(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    counts = matrix.tolist()
    target_mass = [sum(row) for row in counts]
    predicted_mass = [sum(column) for column in zip(*counts, strict=True)]
    correct = [row[index] for index, row in enumerate(counts)]
    names = ("background", "crop", "weed")
    iou = {
        (names[index] if index < len(names) else f"class_{index}"): rate(tp, target + predicted - tp)
        for index, (tp, target, predicted) in enumerate(zip(correct, target_mass, predicted_mass, strict=True))
    }
    present_ious = [value for value in iou.values() if value is not None]
    has_weed = len(counts) > 2
    return {
        "iou_per_class": iou,
        "mean_iou": sum(present_ious) / len(present_ious) if present_ious else None,
        "weed_iou": iou.get("weed"),
        "weed_recall": rate(correct[2], target_mass[2]) if has_weed else None,
        "weed_precision": rate(correct[2], predicted_mass[2]) if has_weed else None,
        "crop_to_weed_error": rate(counts[1][2], target_mass[1]) if has_weed else None,
        "pixel_accuracy": rate(sum(correct), sum(target_mass)),
    }
