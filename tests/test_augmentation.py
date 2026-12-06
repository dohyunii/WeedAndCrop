"""Verify the label alignment and replay contracts of training augmentations."""

import pickle
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.data.augmentation import DEFAULT_AUGMENTATION, load_augmentation


def _pair(height: int = 72, width: int = 72) -> tuple[np.ndarray, np.ndarray]:
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[height // 8:height // 2, width // 7:width // 2] = 1
    mask[height // 3:height * 7 // 8, width * 3 // 5:width * 7 // 8] = 2
    palette = np.zeros((256, 3), dtype=np.uint8)
    palette[0] = (20, 25, 35)
    palette[1] = (250, 10, 40)
    palette[2] = (5, 245, 40)
    return palette[mask], mask


def _profile(tmp_path: Path, *groups: tuple[str, dict]) -> Path:
    path = tmp_path / "augmentation.yaml"
    path.write_text(yaml.safe_dump({
        "profiles": {"exercise": [name for name, _ in groups]},
        "groups": dict(groups),
    }), encoding="utf-8")
    return path


@pytest.mark.parametrize("shape", [(72, 72), (72, 103)])
def test_orthogonal_transforms_keep_rgb_and_mask_aligned(tmp_path: Path, shape: tuple[int, int]) -> None:
    config = _profile(tmp_path, ("geometric", {name: {"p": 1.0} for name in (
        "horizontal_flip", "vertical_flip", "rotate90",
    )}))
    augment = load_augmentation("exercise", config)
    rgb, mask = _pair(*shape)
    saw_padding = False
    for seed in range(8):
        output, labels = augment(rgb, mask, seed=seed)
        assert output.shape == rgb.shape and labels.shape == mask.shape
        decoded = np.zeros(labels.shape, dtype=np.uint8)
        decoded[output[..., 0] == 250] = 1
        decoded[output[..., 1] == 245] = 2
        decoded[(output == 0).all(axis=-1)] = 255
        np.testing.assert_array_equal(decoded, labels)
        saw_padding |= bool(np.any(labels == 255))
    assert saw_padding == (shape[0] != shape[1])


@pytest.mark.parametrize("name,params", [
    ("scale", {"scale": [0.8, 0.8], "p": 1.0}),
    ("random_crop", {"scale": [0.8, 0.8], "p": 1.0}),
])
def test_resampled_geometry_keeps_mask_labels_and_colored_regions_aligned(
    tmp_path: Path, name: str, params: dict,
) -> None:
    augment = load_augmentation("exercise", _profile(tmp_path, ("geometric", {name: params})))
    rgb, mask = _pair()
    output, labels = augment(rgb, mask, seed=4)
    assert set(np.unique(labels)) <= {0, 1, 2, 255}
    for channel, target in enumerate((1, 2)):
        rgb_region = output[..., channel] > 125
        label_region = labels == target
        agreement = np.count_nonzero(rgb_region & label_region) / np.count_nonzero(rgb_region | label_region)
        assert agreement > 0.9
    if name == "scale":
        assert int(labels[0, 0]) == 255
        np.testing.assert_array_equal(output[0, 0], [0, 0, 0])


@pytest.mark.parametrize("group", ["photometric", "degradation"])
def test_every_image_only_transform_replays_and_keeps_mask_bytes(tmp_path: Path, group: str) -> None:
    published = yaml.safe_load(DEFAULT_AUGMENTATION.read_text(encoding="utf-8"))["groups"][group]
    rgb, mask = _pair()
    mask[:3, :3] = 255
    for name, options in published.items():
        path = _profile(tmp_path, (group, {name: {**options, "p": 1.0}}))
        augment = load_augmentation("exercise", path)
        out, labels = augment(rgb, mask, seed=971)
        rgb_replay, labels_replay = augment(rgb, mask, seed=971)
        assert not np.array_equal(out, rgb), name
        np.testing.assert_array_equal(out, rgb_replay)
        np.testing.assert_array_equal(labels, mask)
        np.testing.assert_array_equal(labels_replay, mask)


def test_combined_profile_replays_after_serialization_and_other_draws() -> None:
    rgb, mask = _pair()
    copy_rgb, copy_mask = rgb.copy(), mask.copy()
    augment = load_augmentation("combined")
    initial = augment(rgb, mask, seed=401)
    for seed in range(5):
        augment(rgb, mask, seed=seed)
    actual = pickle.loads(pickle.dumps(augment))(rgb, mask, seed=401)
    np.testing.assert_array_equal(actual[0], initial[0])
    np.testing.assert_array_equal(actual[1], initial[1])
    np.testing.assert_array_equal(rgb, copy_rgb)
    np.testing.assert_array_equal(mask, copy_mask)


def test_unchanged_geometry_draw_when_image_effects_are_added() -> None:
    rgb, mask = _pair()
    geometry = load_augmentation("geometric")
    combined = load_augmentation("combined")
    for seed in range(6):
        _, geometry_mask = geometry(rgb, mask, seed=seed)
        _, combined_mask = combined(rgb, mask, seed=seed)
        np.testing.assert_array_equal(geometry_mask, combined_mask)


def test_invalid_profile_and_inputs_rejected_without_altering_raw_arrays(tmp_path: Path) -> None:
    rgb, mask = _pair()
    augment = load_augmentation("none")
    output, labels = augment(rgb, mask, seed=0)
    np.testing.assert_array_equal(output, rgb)
    np.testing.assert_array_equal(labels, mask)
    assert augment.changes_geometry is False
    with pytest.raises(ValueError, match="Missing profile"):
        load_augmentation("missing")
    with pytest.raises(ValueError, match="mapped segmentation IDs"):
        augment(rgb, np.full_like(mask, 3), seed=0)
    with pytest.raises(ValueError, match="nonnegative integer"):
        augment(rgb, mask, seed=-1)
    config = _profile(tmp_path, ("photometric", {"shadow": {"p": 1.1}}))
    with pytest.raises(ValueError, match="probability"):
        load_augmentation("exercise", config)


def test_geometry_configuration_cannot_override_mask_interpolation_or_fill(tmp_path: Path) -> None:
    config = _profile(tmp_path, ("geometric", {"scale": {"p": 1, "fill_mask": 0}}))
    augment = load_augmentation("exercise", config)
    with pytest.raises(ValueError, match="fixes arguments.*fill_mask"):
        augment(*_pair(), seed=4)
