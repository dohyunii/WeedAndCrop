"""Pool native-grid weed boundary and semantic component counts."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


class WeedDetailMetrics:
    """Use a 2 px boundary tolerance and a 256 px small-component cutoff."""

    def __init__(self) -> None:
        self.pred_edges = self.true_edges = self.matched_pred = self.matched_true = 0
        self.small_components = self.detected_components = 0
        self.small_pixels = self.detected_pixels = 0

    def update(self, prediction: np.ndarray, target: np.ndarray) -> None:
        valid = target != 255
        true_weed = target == 2
        pred_weed = (prediction == 2) & valid
        true_edge = true_weed & ~ndimage.binary_erosion(true_weed | ~valid, border_value=1)
        pred_edge = pred_weed & ~ndimage.binary_erosion(pred_weed | ~valid, border_value=1)
        self.true_edges += int(true_edge.sum())
        self.pred_edges += int(pred_edge.sum())
        if true_edge.any() and pred_edge.any():
            self.matched_true += int((ndimage.distance_transform_edt(~pred_edge)[true_edge] <= 2).sum())
            self.matched_pred += int((ndimage.distance_transform_edt(~true_edge)[pred_edge] <= 2).sum())

        components, _ = ndimage.label(true_weed, structure=np.ones((3, 3), dtype=bool))
        sizes = np.bincount(components[true_weed])
        hits = np.bincount(components[true_weed & pred_weed], minlength=len(sizes))
        small = (sizes > 0) & (sizes <= 256)
        self.small_components += int(small.sum())
        self.detected_components += int((small & (2 * hits >= sizes)).sum())
        self.small_pixels += int(sizes[small].sum())
        self.detected_pixels += int(hits[small].sum())

    def result(self) -> dict:
        precision = self.matched_pred / self.pred_edges if self.pred_edges else None
        recall = self.matched_true / self.true_edges if self.true_edges else None
        f1 = None
        if self.pred_edges or self.true_edges:
            p, r = precision or 0.0, recall or 0.0
            f1 = 2 * p * r / (p + r) if p + r else 0.0
        return {
            "weed_boundary": {
                "tolerance_pixels": 2, "precision": precision, "recall": recall, "f1": f1,
                "predicted_pixels": self.pred_edges, "target_pixels": self.true_edges,
                "matched_predicted_pixels": self.matched_pred, "matched_target_pixels": self.matched_true,
            },
            "small_weed": {
                "max_component_pixels": 256, "min_detection_coverage": 0.5,
                "target_components": self.small_components, "detected_components": self.detected_components,
                "target_pixels": self.small_pixels, "detected_pixels": self.detected_pixels,
                "component_recall": self.detected_components / self.small_components if self.small_components else None,
                "pixel_recall": self.detected_pixels / self.small_pixels if self.small_pixels else None,
            },
        }
