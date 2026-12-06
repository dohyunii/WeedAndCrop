"""Validate the portable baseline inputs and export a small validation report."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import yaml

from src.data.acquisition import confirm_installed_checksums, existing_release, load_checksums
from src.data.dataset import load_release_split
from src.data.label_mapping import load_label_mapping
from src.models.objectives import segmentation_metrics
from src.training.patches import file_sha256


def load_plan(project_root: Path) -> dict:
    """Verify the bundled split, label policy, and training schedule."""
    root = Path(project_root)
    plan = json.loads((root / "data/colab_baseline.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((root / "configs/baseline.yaml").read_text(encoding="utf-8"))
    manifest = root / config["data"]["manifest"]
    if (plan["schema_version"] != 1 or plan["epochs"] != config["epochs"]
            or plan["split_manifest_sha256"] != file_sha256(manifest)
            or plan["mapping_fingerprint"] != load_label_mapping(root / "configs/label_mapping.yaml").fingerprint):
        raise ValueError("The setup files differ from the frozen baseline bundle")
    return plan


def verify_baseline_release(project_root: Path, data_root: Path, plan: dict) -> None:
    """Verify that the installed source matches the full frozen training and validation allocation."""
    root = Path(project_root)
    release = existing_release(Path(data_root))
    if release is None or release["release_fingerprint"] != plan["release_fingerprint"]:
        raise ValueError("The extracted data does not match the frozen CropAndWeed release")
    confirm_installed_checksums(release, load_checksums(root / "data/release-checksums.json"))
    config = yaml.safe_load((root / "configs/baseline.yaml").read_text(encoding="utf-8"))
    manifest = root / config["data"]["manifest"]
    mapping = load_label_mapping(root / "configs/label_mapping.yaml")
    for split, key in (("train", "train_images"), ("val", "validation_images")):
        rows = load_release_split(data_root, manifest, split, mapping)
        if len(rows) != plan[key]:
            raise ValueError(f"Unexpected number of images for {split}")


def export_report(run_dir: Path, plan: dict, *, runtime: dict[str, str]) -> Path:
    """Report the completed validation epochs and confirm their pixel coverage."""
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    provenance = summary["provenance"]
    count = summary["epochs_completed"]
    if (provenance["mode"] != "baseline" or provenance["preprocessing"]["mode"] != "native"
            or provenance["split_manifest_sha256"] != plan["split_manifest_sha256"]
            or provenance["mapping_fingerprint"] != plan["mapping_fingerprint"]
            or provenance["release"]["release_fingerprint"] != plan["release_fingerprint"]
            or summary["total_epochs"] != plan["epochs"] or not 1 <= count <= plan["epochs"]
            or [row["epoch"] for row in history] != list(range(1, count + 1))
            or summary["final"] != history[-1]):
        raise ValueError("Saved epoch reports do not match this full-baseline run")

    class_totals = plan["validation_class_pixels"]
    for row in history:
        val = row["validation"]
        matrix = torch.tensor(val["confusion_matrix"], dtype=torch.int64)
        if matrix.shape != (3, 3) or torch.any(matrix < 0) or matrix.sum(dim=1).tolist() != class_totals:
            raise ValueError(f"Validation epoch {row['epoch']} does not cover the frozen validation labels")
        recomputed = segmentation_metrics(matrix)
        for key in ("weed_iou", "weed_recall", "weed_precision", "crop_to_weed_error", "mean_iou"):
            expected, observed = recomputed[key], val[key]
            matches = expected is observed if expected is None or observed is None else math.isclose(
                expected, observed, rel_tol=1e-12, abs_tol=1e-12,
            )
            if not matches:
                raise ValueError(f"Validation epoch {row['epoch']} reported an inconsistent {key}")
    best = max(history, key=lambda row: row["validation"]["weed_iou"])
    if best["epoch"] != summary["best_epoch"] or best["validation"]["weed_iou"] != summary["best_weed_iou"]:
        raise ValueError("Best checkpoint epoch disagrees with validation Weed IoU")

    report = {"mode": "frozen_full_baseline", "complete": count == plan["epochs"], "epochs_completed": count,
              "total_epochs": plan["epochs"], "precision": summary["precision"], "reporting_runtime": runtime,
              "run_fingerprint": summary["run_fingerprint"], "frozen_inputs": plan,
              "optimizer_steps": sum(row["train"]["optimizer_steps"] for row in history),
              "recorded_epoch_seconds": sum(row["seconds"] for row in history), "provenance": provenance,
              "best": best, "final": history[-1], "history": history}
    output = run_dir / "phase4_baseline_report.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output
