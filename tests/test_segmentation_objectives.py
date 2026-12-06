"""Independent arithmetic checks for the Phase 4 baseline objectives."""

import json
import math

import pytest
import torch
from torch.nn import functional as F

from src.models.objectives import SegmentationLoss, confusion_matrix, segmentation_metrics


def test_masked_ce_and_dice_match_hand_calculation() -> None:
    logits = torch.zeros((1, 3, 1, 3), dtype=torch.float64, requires_grad=True)
    target = torch.tensor([[[1, 2, 255]]])
    criterion = SegmentationLoss(cross_entropy_weight=0.5, dice_weight=2.0)
    result = criterion.components(logits, target)
    assert result["cross_entropy"].item() == pytest.approx(math.log(3))
    assert result["dice_loss"].item() == pytest.approx(0.6)
    assert result["loss"].item() == pytest.approx(0.5 * math.log(3) + 1.2)
    torch.testing.assert_close(criterion(logits, target), result["loss"])


def test_ignored_logits_do_not_affect_loss_or_gradients() -> None:
    logits = torch.tensor([[[[1.0, 0.0, 10.0]], [[3.0, 1.0, -20.0]], [[2.0, 4.0, 11.0]]]], requires_grad=True)
    altered = logits.detach().clone()
    altered[:, :, :, 2] = float("nan")
    altered.requires_grad_()
    target = torch.tensor([[[1, 2, 255]]])
    criterion = SegmentationLoss()
    first, second = criterion(logits, target), criterion(altered, target)
    torch.testing.assert_close(first, second)
    first.backward()
    second.backward()
    torch.testing.assert_close(logits.grad, altered.grad)
    assert torch.count_nonzero(altered.grad[..., 2]).item() == 0
    assert torch.count_nonzero(altered.grad[..., :2]).item() > 0


def test_all_ignored_batch_has_zero_loss_and_gradient_in_bfloat16() -> None:
    logits = torch.randn((2, 3, 4, 4), dtype=torch.bfloat16, requires_grad=True)
    target = torch.full((2, 4, 4), -7, dtype=torch.long)
    result = SegmentationLoss(ignore_index=-7).components(logits, target)
    assert all(value.item() == 0.0 and value.dtype == torch.float32 for value in result.values())
    result["loss"].backward()
    assert torch.count_nonzero(logits.grad).item() == 0


@pytest.mark.parametrize("weights", [(-1.0, 1.0), (0.0, 0.0), (float("inf"), 1.0)])
def test_invalid_weights_are_rejected(weights: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="weights"):
        SegmentationLoss(*weights)


def test_pooled_confusion_and_error_rates_match_exact_counts() -> None:
    truth = torch.tensor([[[0, 0, 1], [1, 1, 2], [2, 2, 255]]])
    predicted = torch.tensor([[[0, 2, 1], [2, 0, 2], [2, 1, 1]]])
    logits = F.one_hot(predicted, num_classes=3).permute(0, 3, 1, 2).float()
    counts = confusion_matrix(logits, truth)
    expected = torch.tensor([[1, 0, 1], [1, 1, 1], [0, 1, 2]])
    torch.testing.assert_close(counts, expected)
    first = confusion_matrix(predicted[0, :1], truth[0, :1])
    second = confusion_matrix(predicted[0, 1:], truth[0, 1:])
    torch.testing.assert_close(first + second, expected)
    metrics = segmentation_metrics(first + second)
    assert metrics["iou_per_class"] == pytest.approx({"background": 1 / 3, "crop": 1 / 4, "weed": 2 / 5})
    assert metrics["mean_iou"] == pytest.approx((1 / 3 + 1 / 4 + 2 / 5) / 3)
    assert metrics["weed_iou"] == pytest.approx(2 / 5)
    assert metrics["weed_recall"] == pytest.approx(2 / 3)
    assert metrics["weed_precision"] == pytest.approx(2 / 4)
    assert metrics["crop_to_weed_error"] == pytest.approx(1 / 3)
    assert metrics["pixel_accuracy"] == pytest.approx(4 / 8)


def test_undefined_metrics_are_none_but_false_positives_have_zero_iou() -> None:
    counts = confusion_matrix(torch.tensor([[0, 2, 99]]), torch.tensor([[0, 1, 255]]))
    metrics = segmentation_metrics(counts)
    assert metrics["weed_iou"] == 0
    assert metrics["weed_recall"] is None
    assert metrics["weed_precision"] == 0
    assert metrics["crop_to_weed_error"] == 1.0
    ignored = confusion_matrix(torch.tensor([[1]]), torch.tensor([[255]]))
    blank = segmentation_metrics(ignored)
    assert set(blank["iou_per_class"].values()) == {None}
    assert blank["mean_iou"] is blank["weed_iou"] is blank["pixel_accuracy"] is None
    assert "null" in json.dumps(blank, allow_nan=False)


def test_confusion_rejects_out_of_range_valid_ids() -> None:
    with pytest.raises(ValueError, match="class range"):
        confusion_matrix(torch.tensor([[4]]), torch.tensor([[0]]))
