"""Seeded train-only patch selection over mapped CropAndWeed labels."""

from dataclasses import dataclass
import math
from numbers import Integral, Real
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
import yaml

from src.data.preprocessing import Size, _validate_mask, spatial_size
from src.data.settings import PROJECT_ROOT
from src.data.tiling import Tile, sample_training_tile


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "sampling.yaml"
SamplingMode = Literal["weed", "small_weed", "random", "crop_dominant"]


@dataclass(frozen=True)
class SamplingPolicy:
    """Mode probabilities and crop-dominant criteria over valid, unpadded pixels."""

    weed_probability: float = 0.0
    random_probability: float = 1.0
    crop_dominant_probability: float = 0.0
    min_crop_fraction: float = 0.02
    max_weed_fraction: float = 0.002
    crop_attempts: int = 16
    max_weed_component_pixels: int | None = None

    def __post_init__(self) -> None:
        probabilities = self.weed_probability, self.random_probability, self.crop_dominant_probability
        fractions = (*probabilities, self.min_crop_fraction, self.max_weed_fraction)
        if any(not isinstance(value, Real) or isinstance(value, bool) or not 0 <= value <= 1 for value in fractions):
            raise ValueError("Probabilities and coverage fractions must be numbers in [0, 1]")
        if not math.isclose(sum(probabilities), 1.0, rel_tol=0, abs_tol=1e-8):
            raise ValueError("Sampling probabilities must sum to one")
        if not isinstance(self.crop_attempts, Integral) or isinstance(self.crop_attempts, bool) or self.crop_attempts < 1:
            raise ValueError("crop_attempts must be a positive integer")
        limit = self.max_weed_component_pixels
        if limit is not None and (not isinstance(limit, Integral) or isinstance(limit, bool) or limit < 1):
            raise ValueError("max_weed_component_pixels must be a positive integer")


@dataclass(frozen=True)
class SamplingDecision:
    """Selected window, attempted mode, and the mode used to obtain it."""

    tile: Tile
    requested: SamplingMode
    achieved: SamplingMode
    fallback_reason: str = ""

    @property
    def fallback(self) -> bool:
        return self.achieved != self.requested


def load_sampling_policy(profile: str, path: Path | None = None) -> SamplingPolicy:
    """Read one named sampling profile from YAML."""
    path = Path(path or DEFAULT_CONFIG)
    try:
        with path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)["profiles"][profile]
        return SamplingPolicy(**config)
    except (KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        raise ValueError(f"Invalid sampling profile {profile!r} in {path}: {error}") from error


def _crop_dominant_tile(mask: NDArray[np.uint8], tile_size: Size, rng: np.random.Generator,
                        policy: SamplingPolicy) -> tuple[Tile | None, str]:
    height, width = mask.shape
    tile_height, tile_width = spatial_size(tile_size)
    crop_pixels = np.flatnonzero(mask == 1)
    if not crop_pixels.size:
        return None, "no_crop_pixels"

    last_top, last_left = max(0, height - tile_height), max(0, width - tile_width)
    for _ in range(policy.crop_attempts):
        row, col = divmod(int(rng.choice(crop_pixels)), width)
        top = int(rng.integers(max(0, row - tile_height + 1), min(last_top, row) + 1))
        left = int(rng.integers(max(0, col - tile_width + 1), min(last_left, col) + 1))
        tile = Tile(top, left, tile_height, tile_width)
        crop = mask[tile.source_slices(mask.shape)]
        crop_count = np.count_nonzero(crop == 1)
        weed_count = np.count_nonzero(crop == 2)
        valid_count = np.count_nonzero(crop != 255)
        if (crop_count > weed_count and crop_count >= policy.min_crop_fraction * valid_count
                and weed_count <= policy.max_weed_fraction * valid_count):
            return tile, ""
    return None, "no_eligible_crop_candidate"


def _small_weed_tile(mask: NDArray[np.uint8], tile_size: Size, rng: np.random.Generator,
                     max_pixels: int) -> Tile | None:
    from scipy import ndimage

    components, count = ndimage.label(mask == 2, structure=np.ones((3, 3), dtype=bool))
    if not count:
        return None
    sizes = np.bincount(components.ravel())[1:]
    eligible = np.flatnonzero((sizes > 0) & (sizes <= max_pixels)) + 1
    if not eligible.size:
        return None
    label = int(rng.choice(eligible))
    # Choose an actual component pixel nearest the centroid, even for concave regions.
    ys, xs = np.nonzero(components == label)
    pixel = ((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2).argmin()
    height, width = spatial_size(tile_size)
    top = int(np.clip(ys[pixel] - height // 2, 0, max(0, mask.shape[0] - height)))
    left = int(np.clip(xs[pixel] - width // 2, 0, max(0, mask.shape[1] - width)))
    return Tile(top, left, height, width)


def sample_patch(mask: NDArray[np.uint8], tile_size: Size, rng: np.random.Generator,
                 policy: SamplingPolicy) -> SamplingDecision:
    """Request a mode and choose one crop from the given training image.

    A random request and any fallback use uniform native crop origins. A weed
    request succeeds when the chosen tile contains at least one weed pixel.
    Crop-dominant requests try seeded candidates around crop pixels. Coverage
    thresholds exclude ignored and padded pixels.
    """
    if policy.weed_probability == policy.crop_dominant_probability == 0:
        return SamplingDecision(sample_training_tile(mask, tile_size, rng), "random", "random")

    _validate_mask(mask, spatial_size(mask.shape))
    total = policy.weed_probability + policy.random_probability + policy.crop_dominant_probability
    draw = rng.random() * total
    if draw < policy.weed_probability:
        if policy.max_weed_component_pixels is not None:
            tile = _small_weed_tile(mask, tile_size, rng, policy.max_weed_component_pixels)
            if tile is not None:
                return SamplingDecision(tile, "small_weed", "small_weed")
            return SamplingDecision(sample_training_tile(mask, tile_size, rng),
                                    "small_weed", "random", "no_small_weed_component")
        tile = sample_training_tile(mask, tile_size, rng, weed_probability=1.0)
        if np.any(mask[tile.source_slices(mask.shape)] == 2):
            return SamplingDecision(tile, "weed", "weed")
        return SamplingDecision(tile, "weed", "random", "no_weed_pixels")
    if draw < policy.weed_probability + policy.random_probability:
        return SamplingDecision(sample_training_tile(mask, tile_size, rng), "random", "random")

    tile, reason = _crop_dominant_tile(mask, tile_size, rng, policy)
    if tile is not None:
        return SamplingDecision(tile, "crop_dominant", "crop_dominant")
    return SamplingDecision(sample_training_tile(mask, tile_size, rng), "crop_dominant", "random", reason)
