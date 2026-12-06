"""Exercise original annotation handling independently of release acquisition."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.data.inventory import read_boxes, read_mask, verify_dataset
from src.data.taxonomy import load_taxonomy


@pytest.fixture
def release_subset(tmp_path: Path) -> Path:
    root = tmp_path / "cropandweed"
    for relative in ("images", "labelIds/CropAndWeed", "bboxes", "params"):
        (root / relative).mkdir(parents=True)
    for stem in ("ave-0001-0001", "vwg-0001-0001"):
        Image.new("RGB", (8, 6), (50, 80, 20)).save(root / "images" / f"{stem}.jpg")
        mask = np.zeros((6, 8), dtype=np.uint8)
        mask[0, :4] = [1, 29, 14, 255]
        Image.fromarray(mask).save(root / "labelIds" / "CropAndWeed" / f"{stem}.png")
        (root / "bboxes" / f"{stem}.csv").write_text("0,0,8,6,255,2,4\n", encoding="utf-8")
        (root / "params" / f"{stem}.csv").write_text(
            "moisture,soil,lighting,separability\n0,1,1,2\n", encoding="utf-8",
        )
    return root


def test_taxonomy_preserves_omissions_and_fallback() -> None:
    taxonomy = load_taxonomy()
    assert len(taxonomy.labels) == 101
    assert (len(taxonomy.crop_ids), len(taxonomy.weed_ids), len(taxonomy.excluded_ids)) == (19, 57, 23)
    assert taxonomy.group(0) == "background"
    assert taxonomy.group(1) == "crop"
    assert taxonomy.group(29) == "weed"
    assert taxonomy.group(14) == taxonomy.group(255) == "ignore"
    assert taxonomy.group(100) == "unknown"


def test_pairs_preserve_raw_ids_and_prefix_session(release_subset: Path, tmp_path: Path) -> None:
    inventory = verify_dataset(release_subset, expected_size=(8, 6))
    assert not inventory.issues
    assert {row.session_id for row in inventory.records} == {"ave-0001", "vwg-0001"}
    assert inventory.records[0].annotation_counts == {0: 44, 1: 1, 14: 1, 29: 1, 255: 1}
    assert inventory.records[0].boxes[0].area == 48
    output = tmp_path / "inventory"
    inventory.write(output)
    report = json.loads((output / "inventory_summary.json").read_text(encoding="utf-8"))
    assert report["observed"]["sessions"] == report["usable_semantic_pairs"] == 2
    with (output / "inventory.csv").open(encoding="utf-8", newline="") as handle:
        first = next(csv.DictReader(handle))
        assert first["image_path"] == "images/ave-0001-0001.jpg"
        assert first["separability"] == "2"
    with pytest.raises(ValueError, match="outside"):
        inventory.write(release_subset / "derived")


def test_reports_missing_and_bad_files(release_subset: Path) -> None:
    (release_subset / "images" / "ave-0001-0001.jpg").write_bytes(b"bad JPEG")
    (release_subset / "bboxes" / "ave-0001-0001.csv").write_text("0,0,8,6,not-an-id,2,4\n", encoding="utf-8")
    (release_subset / "params" / "vwg-0001-0001.csv").unlink()
    Image.new("L", (7, 6), 201).save(release_subset / "labelIds/CropAndWeed/vwg-0001-0001.png")
    inventory = verify_dataset(release_subset, expected_size=(8, 6))
    assert {issue.code for issue in inventory.issues} == {
        "unreadable_image", "invalid_boxes", "missing_params", "unknown_mask_ids", "mask_size_mismatch",
    }
    assert not any(row.usable_semantic for row in inventory.records)
    assert inventory.records[1].annotation_counts == {201: 42}


def test_empty_boxes_and_official_setup_layout(release_subset: Path) -> None:
    boxes = release_subset / "bboxes"
    normalized = boxes / "CropAndWeed"
    normalized.mkdir()
    for path in boxes.glob("*.csv"):
        path.rename(normalized / path.name)
    (normalized / "ave-0001-0001.csv").write_bytes(b"")
    assert read_boxes(normalized / "ave-0001-0001.csv") == []
    inventory = verify_dataset(
        release_subset, expected_size=(8, 6), scope="release",
        expected_counts={"images": 3, "sessions": 2, "instances": 1, "subsets": {"Application": {"images": 1}}},
    )
    assert inventory.records[0].boxes == []
    assert [issue.code for issue in inventory.issues] == ["release_count_mismatch"]


def test_mask_decoder_rejects_color_conversion(tmp_path: Path) -> None:
    path = tmp_path / "color.png"
    Image.new("RGB", (8, 6)).save(path)
    with pytest.raises(ValueError, match="grayscale PNG"):
        read_mask(path)


def test_annotation_scope_excludes_rgb_and_checks_release_counts(release_subset: Path) -> None:
    inventory = verify_dataset(release_subset, expected_size=(8, 6), scope="annotations",
                               expected_counts={"images": 2, "sessions": 2, "instances": 2})
    assert not inventory.issues
    summary = inventory.summary()
    assert summary["observed"]["images"] == summary["usable_semantic_pairs"] == 0
    assert summary["observed"]["annotation_samples"] == summary["observed"]["annotation_sessions"] == 2
    assert summary["decoded_mask_dimensions"] == {"8x6": 2}


def test_audit_flags_geometry_and_metadata_without_losing_semantic_pair(release_subset: Path) -> None:
    original, additional = "ave-0001-0001", "ave-0001-0002"
    for directory, suffix in [("images", ".jpg"), ("labelIds/CropAndWeed", ".png")]:
        stream = release_subset / directory
        (stream / f"{additional}{suffix}").write_bytes((stream / f"{original}{suffix}").read_bytes())
    (release_subset / "bboxes" / f"{additional}.csv").write_text("7,4,7,6,255,8,6\n", encoding="utf-8")
    (release_subset / "params" / f"{additional}.csv").write_text(
        "moisture,soil,lighting,separability\n0,1,0,2\n", encoding="utf-8",
    )
    inventory = verify_dataset(release_subset, expected_size=(8, 6))
    assert {issue.code for issue in inventory.issues} == {
        "invalid_box_geometry", "out_of_frame_stem", "session_param_disagreement",
    }
    assert all(row.usable_semantic for row in inventory.records)


def test_threaded_rgb_screen_matches_serial_inventory(release_subset: Path) -> None:
    serial = verify_dataset(release_subset, expected_size=(8, 6), fingerprint_rgb=True)
    concurrent = verify_dataset(release_subset, expected_size=(8, 6), fingerprint_rgb=True, workers=2)
    assert serial.records == concurrent.records and serial.issues == concurrent.issues
    for row in concurrent.records:
        assert row.file_sha256 == hashlib.sha256(row.image_path.read_bytes()).hexdigest()
        assert len(row.dhash64) == 16
