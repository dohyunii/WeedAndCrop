"""Geometry and pixel-value tests for deterministic segmentation preprocessing."""

import numpy as np
import pytest

from src.data.preprocessing import normalize_image, resize_whole, restore_logits
from src.data.tiling import LogitBlender, Tile, extract_tile, iter_tiles, sample_training_tile


def test_centered_resize_preserves_every_label_id_and_shape() -> None:
    image = np.full((2, 4, 3), 70, dtype=np.uint8)
    mask = np.array([[0, 1, 2, 255], [2, 1, 255, 0]], dtype=np.uint8)
    original = mask.copy()
    rgb, labels, geometry = resize_whole(image, mask, (9, 8))

    assert geometry.original_size == (2, 4)
    assert geometry.resized_size == (4, 8)
    assert rgb.shape == (9, 8, 3)
    assert labels.shape == (9, 8)
    np.testing.assert_array_equal(labels[geometry.content], mask.repeat(2, axis=0).repeat(2, axis=1))
    assert np.all(labels[:2] == 255) and np.all(labels[6:] == 255)
    assert np.all(rgb[geometry.content] == 70)
    np.testing.assert_array_equal(mask, original)


def test_restore_logits_discards_canvas_border_and_keeps_channels() -> None:
    rgb = np.zeros((5, 9, 3), dtype=np.uint8)
    _, mask, geometry = resize_whole(rgb, None, (8, 7), interpolation="bicubic")
    assert mask is None
    values = np.full((3, *geometry.output_size), 900, dtype=np.float32)
    values[(slice(None), *geometry.content)] = np.array([-1.0, 1.5, 3.5])[:, None, None]

    native = restore_logits(values, geometry)

    assert native.dtype == np.float32 and native.shape == (3, 5, 9)
    np.testing.assert_allclose(native, np.broadcast_to(np.array([-1.0, 1.5, 3.5])[:, None, None], native.shape))


def test_normalize_rescales_rgb_and_uses_channel_specific_values() -> None:
    image = np.array([[[0, 255, 128], [255, 0, 128]]], dtype=np.uint8)
    normalized = normalize_image(image, mean=(0.0, 0.5, 0.25), std=(1.0, 0.5, 0.25))

    assert normalized.shape == (3, 1, 2)
    assert normalized.dtype == np.float32 and normalized.flags.c_contiguous
    np.testing.assert_allclose(normalized[:, 0], [[0, 1], [1, -1], [4 * 128 / 255 - 1] * 2], rtol=1e-6)
    with pytest.raises(ValueError, match="positive"):
        normalize_image(image, std=(1.0, 0.0, 1.0))


@pytest.mark.parametrize("overlap", [0.0, 0.25, 0.9])
def test_grid_is_deterministic_and_covers_nondivisible_edges(overlap: float) -> None:
    shape = (7, 11)
    tiles = list(iter_tiles(shape, (4, 6), overlap=overlap))
    assert tiles == list(iter_tiles(shape, (4, 6), overlap=overlap))
    assert len(set(tiles)) == len(tiles)
    assert tiles[0] == Tile(0, 0, 4, 6) and tiles[-1] == Tile(3, 5, 4, 6)
    covered = np.zeros(shape, dtype=np.uint16)
    for tile in tiles:
        covered[tile.source_slices(shape)] += 1
    assert np.all(covered > 0)


def test_extract_native_patch_aligns_image_and_label_and_ignores_padding() -> None:
    mask = np.arange(15, dtype=np.uint8).reshape(3, 5)
    image = np.repeat(mask[..., None], 3, axis=-1)
    tile = Tile(top=1, left=2, height=4, width=5)
    rgb, labels = extract_tile(image, mask, tile, image_fill=17)

    np.testing.assert_array_equal(rgb[:2, :3, 0], mask[1:, 2:])
    np.testing.assert_array_equal(rgb[:2, :3, 0], labels[:2, :3])
    assert np.all(labels[2:, :] == 255) and np.all(labels[:, 3:] == 255)
    assert np.all(rgb[2:, :] == 17) and np.all(rgb[:, 3:] == 17)


def test_seeded_training_sampler_and_weed_coverage_at_image_border() -> None:
    mask = np.zeros((13, 19), dtype=np.uint8)
    mask[-1, -1] = 2
    rng = np.random.default_rng(21)
    uniform = [sample_training_tile(mask, 6, rng) for _ in range(12)]
    other_rng = np.random.default_rng(21)
    assert uniform == [sample_training_tile(mask, 6, other_rng) for _ in range(12)]
    assert len(set(uniform)) > 1
    for _ in range(12):
        tile = sample_training_tile(mask, 6, rng, weed_probability=1.0)
        assert tile == Tile(7, 13, 6, 6)
        assert np.any(mask[tile.source_slices(mask.shape)] == 2)
    mask[-1, -1] = 255
    empty_fallback = [sample_training_tile(mask, 6, rng, weed_probability=1.0) for _ in range(12)]
    assert len(set(empty_fallback)) > 1


@pytest.mark.parametrize("weighting", ["uniform", "hann"])
def test_overlap_reconstruction_keeps_native_logits_and_ignores_padding(weighting: str) -> None:
    shape = (3, 7)
    native = np.arange(3 * shape[0] * shape[1], dtype=np.float32).reshape(3, *shape)
    blender = LogitBlender(shape, 3, weighting=weighting)

    for tile in iter_tiles(shape, (4, 4)):
        tile_logits = np.full((3, tile.height, tile.width), np.nan, dtype=np.float32)
        source = native[(slice(None), *tile.source_slices(shape))]
        tile_logits[:, :source.shape[1], :source.shape[2]] = source
        blender.add(tile, tile_logits)

    restored = blender.finalize()
    assert restored.shape == (3, *shape) and restored.dtype == np.float32
    np.testing.assert_allclose(restored, native, rtol=1e-6)


def test_uniform_overlap_blends_logits_before_class_selection() -> None:
    blender = LogitBlender((1, 3), 2, weighting="uniform")
    blender.add(Tile(0, 0, 1, 2), np.array([[[3, 3]], [[0, 0]]]))
    with pytest.raises(ValueError, match="cover"):
        blender.finalize()
    blender.add(Tile(0, 1, 1, 2), np.array([[[0, 0]], [[5, 5]]]))
    np.testing.assert_array_equal(blender.finalize().argmax(axis=0), [[0, 1, 1]])
