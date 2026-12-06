"""Check Phase 2 target mapping and geometry at the dataset entry point."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.data.dataset import CropAndWeedDataset, ImagePair, PreprocessingConfig, load_preprocessing_config
from src.data.label_mapping import load_label_mapping
from src.data.sampling import load_sampling_policy


@pytest.fixture
def pair(tmp_path: Path) -> ImagePair:
    jpg, png = tmp_path / "image.jpg", tmp_path / "mask.png"
    Image.new("RGB", (10, 6), (10, 40, 80)).save(jpg)
    labels = np.zeros((6, 10), dtype=np.uint8)
    labels[1, 2], labels[2, 3], labels[3, 4] = 14, 40, 255
    Image.fromarray(labels).save(png)
    return ImagePair("ave-0001-0001", jpg, png)


def test_whole_mode_batches_ignore_padded_targets(pair: ImagePair) -> None:
    config = PreprocessingConfig(mode="whole", size=10, native_size=(6, 10))
    dataset = CropAndWeedDataset([pair], "val", load_label_mapping(), config)
    sample = dataset[0]
    assert sample["image"].shape == (3, 10, 10) and sample["image"].dtype == np.float32
    assert sample["mask"].dtype == np.int64
    assert sample["output_offset"].tolist() == [2, 0]
    assert sample["valid_size"].tolist() == [6, 10]
    np.testing.assert_array_equal(sample["mask"][:2], 255)
    assert sample["mask"][3, 2] == 1 and sample["mask"][4, 3] == 2 and sample["mask"][5, 4] == 255
    assert load_preprocessing_config("dinov3_native").size == 512


def test_evaluation_tiles_cover_native_mask_and_ignore_padding(pair: ImagePair) -> None:
    config = PreprocessingConfig(size=(7, 4), native_size=(6, 10), overlap=0.25)
    dataset = CropAndWeedDataset([pair], "test", load_label_mapping(), config)
    reconstructed = np.full((6, 10), 255)
    for sample in dataset:
        top, left = sample["source_offset"]
        height, width = sample["valid_size"]
        reconstructed[top:top + height, left:left + width] = sample["mask"][:height, :width]
        assert np.all(sample["mask"][height:] == 255)
    assert np.count_nonzero(reconstructed == 255) == 1
    assert reconstructed[2, 3] == 2


def test_training_weed_crop_is_repeatable_and_keeps_raw_source(pair: ImagePair) -> None:
    config = PreprocessingConfig(size=3, native_size=(6, 10), weed_probability=1.0)
    original = pair.mask_path.read_bytes()
    dataset = CropAndWeedDataset([pair], "train", load_label_mapping(), config)
    first = dataset[0]
    assert np.any(first["mask"] == 2)
    np.testing.assert_array_equal(dataset[0]["source_offset"], first["source_offset"])
    dataset.set_epoch(3)
    assert np.any(dataset[0]["mask"] == 2)
    assert pair.mask_path.read_bytes() == original
    mismatched = CropAndWeedDataset([pair], "train", load_label_mapping(), replace(config, native_size=(7, 10)))
    with pytest.raises(ValueError, match="must both have size"):
        mismatched[0]


def test_training_options_leave_validation_and_test_tiles_deterministic(pair: ImagePair) -> None:
    def unexpected_augmentation(image, mask, *, seed):
        raise AssertionError("Evaluation called a training transformation")

    spec = PreprocessingConfig(size=4, native_size=(6, 10))
    for split in ("val", "test"):
        mapping = load_label_mapping()
        plain = CropAndWeedDataset([pair], split, mapping, spec)
        protected = CropAndWeedDataset([pair], split, mapping, spec, augmentation=unexpected_augmentation,
                                      sampling_policy=load_sampling_policy("class_aware"))
        protected.set_epoch(7)
        for base, check in zip(plain, protected, strict=True):
            for field in ("image", "mask", "source_offset"):
                np.testing.assert_array_equal(base[field], check[field])


def test_training_augmentation_keeps_source_crop_and_uses_independent_seed(pair: ImagePair) -> None:
    seeds = []

    def augmentation(image, mask, *, seed):
        seeds.append(seed)
        return np.full_like(image, 255), mask

    spec = PreprocessingConfig(size=4, native_size=(6, 10))
    policy = load_sampling_policy("uniform")
    mapping = load_label_mapping()
    control = CropAndWeedDataset([pair], "train", mapping, spec, sampling_policy=policy)
    changed = CropAndWeedDataset([pair], "train", mapping, spec, sampling_policy=policy, augmentation=augmentation)
    original, newer = control[0], changed[0]
    np.testing.assert_array_equal(original["source_offset"], newer["source_offset"])
    np.testing.assert_array_equal(original["mask"], newer["mask"])
    assert not np.array_equal(original["image"], newer["image"])
    assert newer["sampling_requested"] == newer["sampling_achieved"] == "random"
    assert newer["sampling_fallback"] is False
    changed[0]
    changed.set_epoch(1)
    changed[0]
    assert seeds[0] == seeds[1] != seeds[2]
