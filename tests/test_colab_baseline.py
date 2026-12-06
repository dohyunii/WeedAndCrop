"""Check portable identity and safeguards on the full baseline handoff."""

import json
from pathlib import Path

import pytest
import torch

from scripts.train_baseline import _release_identity
from src.models.objectives import segmentation_metrics
from src.training.colab_baseline import export_report


def test_resume_identity_survives_reextraction(tmp_path: Path) -> None:
    expected = {"release_fingerprint": "release", "upstream_commit": "commit"}
    for name, time in (("first", "day-1"), ("relocated", "day-2")):
        root = tmp_path / name
        root.mkdir()
        (root / ".cropandweed-release.json").write_text(
            json.dumps({**expected, "acquired_at_utc": time, "sources": [{"integrity": name}]}), encoding="utf-8",
        )
        assert _release_identity(root) == expected


def test_partial_report_checks_pixel_coverage_and_undefined_precision(tmp_path: Path) -> None:
    plan = {"epochs": 30, "release_fingerprint": "release", "mapping_fingerprint": "map",
            "split_manifest_sha256": "split", "validation_class_pixels": [4, 3, 1]}
    provenance = {"mode": "baseline", "preprocessing": {"mode": "native"}, "release": {"release_fingerprint": "release"},
                  "mapping_fingerprint": "map", "split_manifest_sha256": "split"}
    matrix = [[4, 0, 0], [1, 2, 0], [1, 0, 0]]
    validation = {**segmentation_metrics(torch.tensor(matrix)), "confusion_matrix": matrix}
    history = [{"epoch": 1, "train": {"optimizer_steps": 2}, "validation": validation, "seconds": 1.5}]
    summary = {"provenance": provenance, "epochs_completed": 1, "total_epochs": 30, "final": history[0],
               "precision": "fp16", "run_fingerprint": "run", "best_epoch": 1, "best_weed_iou": 0.0}
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (tmp_path / "history.json").write_text(json.dumps(history), encoding="utf-8")
    report = json.loads(export_report(tmp_path, plan, runtime={}).read_text(encoding="utf-8"))
    assert report["complete"] is False and report["optimizer_steps"] == 2
    assert report["best"]["validation"]["weed_precision"] is None
    with pytest.raises(ValueError, match="cover the frozen validation labels"):
        export_report(tmp_path, {**plan, "validation_class_pixels": [4, 3, 2]}, runtime={})
