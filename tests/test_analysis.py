"""Synthetic checks for the descriptive Phase 1 metrics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.analysis import analyze_dataset, duplicate_candidates
from src.data.inventory import verify_dataset
from src.data.taxonomy import load_taxonomy


def _write_sample(root: Path, sample_id: str, rgb: np.ndarray, mask: np.ndarray, boxes: str) -> None:
    Image.fromarray(rgb).save(root / "images" / f"{sample_id}.jpg")
    Image.fromarray(mask).save(root / "labelIds" / "CropAndWeed" / f"{sample_id}.png")
    (root / "bboxes" / f"{sample_id}.csv").write_text(boxes, encoding="utf-8")
    (root / "params" / f"{sample_id}.csv").write_text("moisture,soil,lighting,separability\n0,0,0,2\n", encoding="utf-8")


def test_fixture_counts_support_and_cross_session_duplicate(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    for folder in ("images", "bboxes", "labelIds/CropAndWeed", "params"):
        (root / folder).mkdir(parents=True)
    rgb = np.full((16, 16, 3), 120, dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[0, 0], mask[9, 9], mask[12, 12], mask[15, 15] = 31, 1, 14, 255
    _write_sample(root, "ave-0001-0001", rgb, mask, "0,0,1,1,31,0,0\n9,9,10,10,1,9,9\n")
    _write_sample(root, "vwg-0001-0001", rgb, np.zeros_like(mask), "")
    invalid = mask.copy()
    invalid[0, 0] = 100
    _write_sample(root, "vwg-0002-0001", rgb + 20, invalid, "")

    output = tmp_path / "analysis"
    inventory = verify_dataset(root, expected_size=(16, 16))
    result = analyze_dataset(inventory, load_taxonomy(), output, patch_sizes=(4, 8, 16), figures=False,
                             provenance="synthetic_fixture")

    assert json.loads(json.dumps(result)) == json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert result["provenance"] == "synthetic_fixture"
    assert result["usable_semantic_images"] == 2
    assert result["inventory"]["issue_codes"]["unknown_mask_ids"] == 1
    assert result["pixels_by_group"] == {"background": 508, "crop": 1, "weed": 1, "ignore": 2, "unknown": 0}
    assert result["image_presence"] == {"Both present": 1, "Neither": 1}
    assert result["images_without_mapped_weed_pixels"] == 1
    assert result["images_without_mapped_crop_pixels"] == 1
    assert result["byte_exact_duplicate_pairs"] == 1
    assert result["duplicate_candidates_cross_session"] == 3

    rows = pd.read_csv(output / "scale_retention.csv").set_index("patch_side")
    assert rows["resized_support_pixels"].to_dict() == {4: 0, 8: 0, 16: 1}
    assert rows["native_patch_support_fraction"].eq(1.0).all()
    labels = pd.read_csv(output / "label_frequencies.csv").set_index("label_id")
    assert labels.loc[100, "pixels_in_decoded_masks"] == 1
    assert labels.loc[100, "pixels_in_usable_masks"] == 0


def test_dhash_search_finds_all_boundary_distance_pairs() -> None:
    images = pd.DataFrame([
        {"image_id": "a", "session_id": "1", "subset": "A", "file_sha256": "a", "dhash64": "0"},
        {"image_id": "b", "session_id": "1", "subset": "A", "file_sha256": "b", "dhash64": "f"},
        {"image_id": "c", "session_id": "2", "subset": "B", "file_sha256": "c", "dhash64": "1f"},
    ])
    pairs = duplicate_candidates(images, threshold=4).set_index(["image_id_a", "image_id_b"])
    assert pairs["dhash_distance"].to_dict() == {("a", "b"): 4, ("b", "c"): 1}
    assert pairs["cross_session"].to_dict() == {("a", "b"): False, ("b", "c"): True}


def test_unavailable_release_reports_no_derived_semantic_statistics(tmp_path: Path) -> None:
    inventory = verify_dataset(tmp_path / "missing", scope="release")
    output = tmp_path / "analysis"
    report = analyze_dataset(inventory, load_taxonomy(), output)
    assert report["analysis_status"] == "no_usable_semantic_pairs"
    assert report["pixels_by_group"] is None
    assert report["images_without_mapped_weed_pixels"] is None
    assert report["inventory"]["issue_codes"] == {"missing_dataset": 1}
    assert not (output / "figures").exists()


def test_annotations_only_support_without_rgb(tmp_path: Path) -> None:
    root = tmp_path / "annotations"
    for folder in ("images", "bboxes", "labelIds/CropAndWeed", "params"):
        (root / folder).mkdir(parents=True)
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[0, 0] = 31
    sample_id = "ave-0001-0001"
    _write_sample(root, sample_id, np.zeros((16, 16, 3), dtype=np.uint8), mask, "0,0,1,1,31,0,0\n")
    (root / "images" / f"{sample_id}.jpg").unlink()
    inventory = verify_dataset(root, scope="annotations", expected_size=(16, 16))
    output = tmp_path / "analysis"
    summary = analyze_dataset(inventory, load_taxonomy(), output, figures=False, patch_sizes=(8,),
                              provenance="synthetic_fixture")
    assert summary["usable_semantic_images"] == 0
    assert summary["usable_semantic_masks"] == 1
    assert summary["pixels_by_group"]["weed"] == 1
    assert summary["rgb_analysis_available"] is False
    assert summary["duplicate_candidates"] is None
    scales = pd.read_csv(output / "scale_retention.csv")
    assert scales["native_support_pixels"].item() == 1
    assert scales["resized_support_pixels"].item() == 0
