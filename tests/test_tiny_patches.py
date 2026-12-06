"""Test the portable patch bank checks used before the Colab run."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.training.patches import TinyPatches, file_sha256


@pytest.fixture
def bank(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.npz"
    images = np.full((2, 4, 4, 3), 127, dtype=np.uint8)
    masks = np.zeros((2, 4, 4), dtype=np.uint8)
    masks[0, 0] = [0, 1, 2, 255]
    np.savez_compressed(path, images=images, masks=masks)
    meta = {"schema_version": 1, "split": "train", "size": 4, "bank_sha256": file_sha256(path),
            "patches": [{"image_id": "ave-0001-0001"}, {"image_id": "vwg-0002-0001"}]}
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    return path


def _load(path: Path) -> TinyPatches:
    return TinyPatches(path, size=4, mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))


def test_patch_bank_preserves_training_labels_and_normalizes_rgb(bank: Path) -> None:
    patches = _load(bank)
    row = patches[0]
    assert len(patches) == 2 and row["image_id"] == "ave-0001-0001"
    assert row["image"].shape == (3, 4, 4) and row["image"].dtype == np.float32
    np.testing.assert_allclose(row["image"], 127 / 255)
    assert row["mask"].dtype == np.int64
    np.testing.assert_array_equal(row["mask"][0], [0, 1, 2, 255])


def test_patch_bank_rejects_mismatches_and_held_out_provenance(bank: Path) -> None:
    metadata = bank.with_suffix(".json")
    original = json.loads(metadata.read_text(encoding="utf-8"))
    for amendment in ({"split": "val"}, {"bank_sha256": "0" * 64}):
        metadata.write_text(json.dumps({**original, **amendment}), encoding="utf-8")
        with pytest.raises(ValueError, match="training provenance"):
            _load(bank)
