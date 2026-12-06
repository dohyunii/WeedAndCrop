"""Verify frozen-training Copy-Paste provenance and pixel protection on fixtures."""

import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.data.copy_paste import CopyPasteRejected, TrainingCopyPaste
from src.data.label_mapping import load_label_mapping
from src.data.splits import SplitRow


DONOR = "ave-0001-0001"
RECIPIENT = "ave-0002-0001"
VAL = "ave-0003-0001"
TEST = "ave-0004-0001"


def _pixels(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image)


@pytest.fixture
def release(tmp_path: Path) -> tuple[Path, TrainingCopyPaste]:
    root = tmp_path / "raw"
    for folder in ("images", "masks", "bboxes", "params"):
        (root / folder).mkdir(parents=True)
    manifest = tmp_path / "split_manifest.csv"
    rows = []
    for image_id, split in ((DONOR, "train"), (RECIPIENT, "train"), (VAL, "val"), (TEST, "test")):
        row = SplitRow(split, image_id, image_id[:8], "", image_id[:8], "Application",
                       f"images/{image_id}.jpg", f"masks/{image_id}.png",
                       f"bboxes/{image_id}.csv", f"params/{image_id}.csv")
        rows.append(row)
        rgb = np.full((64, 64, 3), (96, 86, 76), dtype=np.uint8)
        raw = np.zeros(rgb.shape[:2], dtype=np.uint8)
        if image_id == DONOR:
            raw[14:20, 14:24] = 29
            rgb[raw == 29] = (32, 148, 28)
        Image.fromarray(rgb).save(root / row.image_path, quality=100, subsampling=0)
        Image.fromarray(raw).save(root / row.mask_path)
        (root / row.boxes_path).write_text("14,14,23,19,29,18,16\n" if image_id == DONOR else "", encoding="utf-8")
        (root / row.params_path).write_text("moisture,soil,lighting,separability\n1,1,1,1\n", encoding="utf-8")
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(SplitRow.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    mapping = load_label_mapping()
    release = {"release_fingerprint": "a" * 64}
    (root / ".cropandweed-release.json").write_text(json.dumps(release), encoding="utf-8")
    summary = {**release, "mapping_fingerprint": mapping.fingerprint, "status": "frozen", "schema_version": 1,
               "split_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    (manifest.parent / "split_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return root, TrainingCopyPaste(root, manifest, mapping)


def test_paste_changes_exactly_the_component_and_preserves_files(release: tuple[Path, TrainingCopyPaste]) -> None:
    root, engine = release
    assert engine.training_ids == (DONOR, RECIPIENT)
    candidates = engine.inspect_donors(DONOR)
    assert len(candidates.eligible) == 1 and candidates.rejection_counts == {}
    assert candidates.eligible[0].pixels == 60
    recipient_file = root / "masks" / f"{RECIPIENT}.png"
    raw = _pixels(recipient_file)
    raw[5, 5], raw[6, 6], raw[7, 7] = 1, 29, 255
    Image.fromarray(raw).save(recipient_file)
    before = {path: hashlib.sha256(path.read_bytes()).digest() for path in root.rglob("*") if path.is_file()}
    recipient_rgb = _pixels(root / "images" / f"{RECIPIENT}.jpg")
    donor_rgb = _pixels(root / "images" / f"{DONOR}.jpg")
    result = engine.paste(DONOR, 0, RECIPIENT, origin=(25, 25))
    expected = engine.mapping.remap(raw)
    expected[29:35, 29:39] = 2
    np.testing.assert_array_equal(result.mask, expected)
    np.testing.assert_array_equal(result.rgb[29:35, 29:39], donor_rgb[14:20, 14:24])
    pixels = np.ones(raw.shape, dtype=bool)
    pixels[29:35, 29:39] = False
    np.testing.assert_array_equal(result.rgb[pixels], recipient_rgb[pixels])
    assert before == {path: hashlib.sha256(path.read_bytes()).digest() for path in before}


@pytest.mark.parametrize("value", [1, 29, 255])
def test_protects_existing_crop_weed_and_ignore(release: tuple[Path, TrainingCopyPaste], value: int) -> None:
    root, engine = release
    path = root / "masks" / f"{RECIPIENT}.png"
    raw = _pixels(path)
    raw[29, 29] = value
    Image.fromarray(raw).save(path)
    with pytest.raises(CopyPasteRejected, match="destination_annotated_or_nonsoil"):
        engine.paste(DONOR, 0, RECIPIENT, origin=(25, 25))


def test_rejects_border_and_touching_component(release: tuple[Path, TrainingCopyPaste]) -> None:
    root, engine = release
    path = root / "masks" / f"{DONOR}.png"
    raw = _pixels(path)
    raw[17, 24] = 29
    Image.fromarray(raw).save(path)
    assert engine.inspect_donors(DONOR).rejection_counts == {"component_extends_past_box": 1}
    (root / "bboxes" / f"{DONOR}.csv").write_text("0,14,23,19,29,18,16\n", encoding="utf-8")
    assert engine.inspect_donors(DONOR).rejection_counts == {"image_border": 1}


def test_rejects_annotation_overlap_and_separate_components(release: tuple[Path, TrainingCopyPaste]) -> None:
    root, engine = release
    boxes = root / "bboxes" / f"{DONOR}.csv"
    original = boxes.read_text(encoding="utf-8")
    boxes.write_text(original + "23,19,27,24,1,24,21\n", encoding="utf-8")
    assert engine.inspect_donors(DONOR).rejection_counts == {"overlapping_annotation": 1}
    boxes.write_text(original, encoding="utf-8")
    path = root / "masks" / f"{DONOR}.png"
    raw = _pixels(path)
    raw[14:20, 20] = 0
    Image.fromarray(raw).save(path)
    assert engine.inspect_donors(DONOR).rejection_counts == {"multiple_components": 1}


def test_excludes_held_out_images_in_both_roles(release: tuple[Path, TrainingCopyPaste]) -> None:
    _, engine = release
    with pytest.raises(CopyPasteRejected, match="id_outside_frozen_train"):
        engine.inspect_donors(VAL)
    with pytest.raises(CopyPasteRejected, match="id_outside_frozen_train"):
        engine.paste(DONOR, 0, TEST, origin=(25, 25))
    with pytest.raises(CopyPasteRejected, match="id_outside_frozen_train"):
        engine.paste(VAL, 0, RECIPIENT, origin=(25, 25))
    with pytest.raises(CopyPasteRejected, match="shared_recording_group"):
        engine.paste(DONOR, 0, DONOR, origin=(25, 25))


def test_requires_matching_diffuse_light_and_similar_soil(release: tuple[Path, TrainingCopyPaste]) -> None:
    root, engine = release
    path = root / "params" / f"{DONOR}.csv"
    params = "moisture,soil,lighting,separability\n1,1,0,1\n"
    path.write_text(params, encoding="utf-8")
    assert engine.inspect_donors(DONOR).rejection_counts == {"direct_light": 1}
    with pytest.raises(CopyPasteRejected, match="context_mismatch"):
        engine.paste(DONOR, 0, RECIPIENT, origin=(25, 25))
    path.write_text(params.replace("1,1,0,1", "1,1,1,1"), encoding="utf-8")
    Image.new("RGB", (64, 64), (190, 190, 190)).save(root / "images" / f"{RECIPIENT}.jpg")
    with pytest.raises(CopyPasteRejected, match="soil_color_mismatch"):
        engine.paste(DONOR, 0, RECIPIENT, origin=(25, 25))


def test_protects_recipient_boxes_including_soil_pixels(release: tuple[Path, TrainingCopyPaste]) -> None:
    root, engine = release
    (root / "bboxes" / f"{RECIPIENT}.csv").write_text("27,27,28,28,1,28,28\n", encoding="utf-8")
    with pytest.raises(CopyPasteRejected, match="destination_annotated_or_nonsoil"):
        engine.paste(DONOR, 0, RECIPIENT, origin=(25, 25))


def test_random_placement_is_deterministic(release: tuple[Path, TrainingCopyPaste]) -> None:
    _, engine = release
    first = engine.paste(DONOR, 0, RECIPIENT, rng=np.random.default_rng(42))
    second = engine.paste(DONOR, 0, RECIPIENT, rng=np.random.default_rng(42))
    assert first.origin == second.origin
    np.testing.assert_array_equal(first.mask, second.mask)
