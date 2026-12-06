"""Native patch sampling, deterministic tiling, and overlap-aware reconstruction."""

from collections.abc import Iterator
from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from src.data.preprocessing import Size, _validate_byte, _validate_mask, _validate_rgb, spatial_size


@dataclass(frozen=True)
class Tile:
    """A patch origin in native coordinates with the requested output dimensions."""

    top: int
    left: int
    height: int
    width: int

    def __post_init__(self) -> None:
        spatial_size((self.height, self.width))
        if any(not isinstance(value, Integral) or isinstance(value, bool) or value < 0 for value in (self.top, self.left)):
            raise ValueError("Tile origin must contain nonnegative integers")

    def source_slices(self, image_size: tuple[int, int]) -> tuple[slice, slice]:
        """Return the tile's unpadded intersection with the image."""
        image_height, image_width = image_size
        if self.top >= image_height or self.left >= image_width:
            raise ValueError(f"Tile origin {(self.top, self.left)} is outside image {image_size}")
        return (
            slice(self.top, min(self.top + self.height, image_height)),
            slice(self.left, min(self.left + self.width, image_width)),
        )


def _tile_origins(length: int, tile_length: int, overlap: float) -> list[int]:
    last = max(0, length - tile_length)
    stride = max(1, round(tile_length * (1 - overlap)))
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def iter_tiles(image_size: Size, tile_size: Size, *, overlap: float = 0.25) -> Iterator[Tile]:
    """Yield row-major tiles with complete coverage and a final edge-aligned tile per axis."""
    height, width = spatial_size(image_size)
    tile_height, tile_width = spatial_size(tile_size)
    if not math.isfinite(overlap) or not 0 <= overlap < 1:
        raise ValueError("Tile overlap must be in [0, 1)")
    tops = _tile_origins(height, tile_height, overlap)
    lefts = _tile_origins(width, tile_width, overlap)
    for top in tops:
        for left in lefts:
            yield Tile(top, left, tile_height, tile_width)


def extract_tile(
    image: NDArray[np.uint8],
    mask: NDArray[np.uint8] | None,
    tile: Tile,
    *,
    ignore_index: int = 255,
    image_fill: int = 0,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8] | None]:
    """Copy an aligned native patch and pad outside-image labels on bottom and right."""
    size = _validate_rgb(image)
    if mask is not None:
        _validate_mask(mask, size)
    _validate_byte(ignore_index, "ignore_index")
    _validate_byte(image_fill, "image_fill")
    source = tile.source_slices(size)
    rgb = image[source]
    patch_size = tile.height, tile.width
    if rgb.shape[:2] == patch_size:
        return rgb.copy(), None if mask is None else mask[source].copy()
    rows, cols = rgb.shape[:2]
    patch = np.full((*patch_size, 3), image_fill, dtype=np.uint8)
    patch[:rows, :cols] = rgb
    if mask is None:
        return patch, None
    labels = np.full(patch_size, ignore_index, dtype=np.uint8)
    labels[:rows, :cols] = mask[source]
    return patch, labels


def sample_training_tile(
    mask: NDArray[np.uint8],
    tile_size: Size,
    rng: np.random.Generator,
    *,
    weed_probability: float = 0.0,
    weed_id: int = 2,
) -> Tile:
    """Sample a uniform crop or a random valid crop around a uniformly selected weed pixel."""
    if mask.ndim != 2:
        raise ValueError("Expected a two-dimensional training mask")
    height, width = spatial_size(mask.shape)
    _validate_mask(mask, (height, width))
    _validate_byte(weed_id, "weed_id")
    tile_height, tile_width = spatial_size(tile_size)
    if not math.isfinite(weed_probability) or not 0 <= weed_probability <= 1:
        raise ValueError("Weed crop probability must be in [0, 1]")
    min_top = min_left = 0
    max_top, max_left = max(0, height - tile_height), max(0, width - tile_width)
    if weed_probability and rng.random() < weed_probability:
        weed_pixels = np.flatnonzero(mask == weed_id)
        if weed_pixels.size:
            row, col = divmod(int(rng.choice(weed_pixels)), width)
            min_top, max_top = max(0, row - tile_height + 1), min(max_top, row)
            min_left, max_left = max(0, col - tile_width + 1), min(max_left, col)
    return Tile(int(rng.integers(min_top, max_top + 1)), int(rng.integers(min_left, max_left + 1)), tile_height, tile_width)


class LogitBlender:
    """Accumulate tile logits before class selection and normalize weights on the native grid."""

    def __init__(self, image_size: Size, num_classes: int, *, weighting: str = "hann") -> None:
        self.image_size = spatial_size(image_size)
        if not isinstance(num_classes, Integral) or isinstance(num_classes, bool) or num_classes <= 0:
            raise ValueError("num_classes must be a positive integer")
        if weighting not in {"uniform", "hann"}:
            raise ValueError("Tile weighting must be 'uniform' or 'hann'")
        self.num_classes = num_classes
        self.weighting = weighting
        self._scores = np.zeros((num_classes, *self.image_size), dtype=np.float32)
        self._weights = np.zeros(self.image_size, dtype=np.float32)
        self._windows: dict[tuple[int, int], NDArray[np.float32]] = {}

    def _window(self, size: tuple[int, int]) -> NDArray[np.float32]:
        if size not in self._windows:
            height, width = size
            if self.weighting == "uniform":
                window = np.ones(size, dtype=np.float32)
            else:
                # Omitting the zero endpoints keeps corner and border weights positive.
                rows = np.hanning(height + 2)[1:-1]
                cols = np.hanning(width + 2)[1:-1]
                window = np.multiply.outer(rows, cols).astype(np.float32)
            self._windows[size] = window
        return self._windows[size]

    def add(self, tile: Tile, logits_chw: NDArray) -> None:
        """Add float logits for one tile, clipping any padded portion."""
        scores = np.asarray(logits_chw, dtype=np.float32)
        expected = self.num_classes, tile.height, tile.width
        if scores.shape != expected:
            raise ValueError(f"Expected CHW tile logits of shape {expected}, got {scores.shape}")
        rows, cols = tile.source_slices(self.image_size)
        clipped_height, clipped_width = rows.stop - rows.start, cols.stop - cols.start
        content = scores[:, :clipped_height, :clipped_width]
        if not np.isfinite(content).all():
            raise ValueError("Tile logits must be finite within image bounds")
        window = self._window((tile.height, tile.width))[:clipped_height, :clipped_width]
        self._scores[:, rows, cols] += content * window
        self._weights[rows, cols] += window

    def finalize(self) -> NDArray[np.float32]:
        """Return native CHW logits after checking the entire frame has valid contributions."""
        if np.any(self._weights == 0):
            raise ValueError("Tiles do not cover every native image pixel")
        return self._scores / self._weights[None, ...]
