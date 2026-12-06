"""Map-style dataset for aligned source images and derived segmentation targets."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image
import yaml

from src.data.inventory import read_mask
from src.data.label_mapping import LabelMapping
from src.data.preprocessing import (IMAGENET_MEAN, IMAGENET_STD, normalize_image, resize_whole, spatial_size)
from src.data.settings import PROJECT_ROOT
from src.data.splits import SUMMARY_NAME, SplitRow, load_split_manifest
from src.data.tiling import Tile, extract_tile, iter_tiles, sample_training_tile

if TYPE_CHECKING:
    from src.data.augmentation import SegmentationAugmentation
    from src.data.sampling import SamplingPolicy


@dataclass(frozen=True)
class PreprocessingConfig:
    mode: str = "native"
    size: int | tuple[int, int] = 512
    native_size: tuple[int, int] = (1088, 1920)
    overlap: float = 0.25
    weed_probability: float = 0.0
    seed: int = 42
    interpolation: str = "bilinear"
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD


def load_preprocessing_config(profile: str, path: Path | None = None) -> PreprocessingConfig:
    """Load the selected preprocessing profile and shared defaults."""
    path = Path(path or PROJECT_ROOT / "configs" / "preprocessing.yaml")
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    try:
        selected = config.pop("profiles")[profile]
        options = {**config, **selected}
        for key in ("native_size", "mean", "std"):
            options[key] = tuple(options[key])
        if isinstance(options["size"], list):
            options["size"] = tuple(options["size"])
        return PreprocessingConfig(**options)
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid preprocessing profile {profile!r} in {path}: {error}") from error


@dataclass(frozen=True)
class ImagePair:
    image_id: str
    image_path: Path
    mask_path: Path


def load_release_split(root: Path, manifest: Path, split: str, mapping: LabelMapping) -> tuple[SplitRow, ...]:
    """Validate a frozen split and bind it to the installed source and label policy."""
    root = Path(root).resolve()
    manifest = Path(manifest)
    rows = load_split_manifest(manifest)
    summary = json.loads((manifest.parent / SUMMARY_NAME).read_text(encoding="utf-8"))
    release = json.loads((root / ".cropandweed-release.json").read_text(encoding="utf-8"))
    if not release.get("release_fingerprint") or summary["release_fingerprint"] != release["release_fingerprint"]:
        raise ValueError("The frozen split belongs to a different source release")
    if summary["mapping_fingerprint"] != mapping.fingerprint:
        raise ValueError("The frozen split belongs to a different label mapping")
    selected = tuple(row for row in rows if row.split == split)
    if not selected:
        raise ValueError(f"Expected a nonempty {split!r} split")
    return selected


def source_path(root: Path, relative: str) -> Path:
    """Resolve a release-relative path within an already resolved source root."""
    path = Path(relative)
    resolved = (root / path).resolve()
    if path.is_absolute() or not relative or not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"Manifest path is missing or outside the source root: {relative!r}")
    return resolved


class CropAndWeedDataset:
    """Load on demand and return NumPy arrays accepted by PyTorch's default collator.

    Evaluation tiles run in image-major order. In whole mode, the returned offsets
    and sizes describe the valid resized region for native-resolution reconstruction.
    Training offsets and sizes describe the source crop or resize before augmentation.
    """

    @classmethod
    def from_manifest(cls, root: Path, manifest: Path, split: str, mapping: LabelMapping,
                      config: PreprocessingConfig, *, augmentation: SegmentationAugmentation | None = None,
                      sampling_policy: SamplingPolicy | None = None) -> CropAndWeedDataset:
        """Construct from a frozen manifest and its matching release."""
        root = Path(root).resolve()
        rows = load_release_split(root, manifest, split, mapping)
        pairs = [ImagePair(row.image_id, source_path(root, row.image_path), source_path(root, row.mask_path))
                 for row in rows]
        return cls(pairs, split, mapping, config, augmentation=augmentation, sampling_policy=sampling_policy)

    def __init__(self, pairs: list[ImagePair], split: str, mapping: LabelMapping, config: PreprocessingConfig, *,
                 augmentation: SegmentationAugmentation | None = None, sampling_policy: SamplingPolicy | None = None,
                 rotate90: bool = False):
        if split not in {"train", "val", "test"} or config.mode not in {"native", "whole"}:
            raise ValueError("Use train, val or test with native or whole preprocessing")
        if not pairs or config.seed < 0 or not 0 <= config.weed_probability <= 1:
            raise ValueError("Dataset requires image pairs, a nonnegative seed and a valid weed crop probability")
        if split == "train" and sampling_policy is not None and config.mode != "native":
            raise ValueError("A patch sampling policy requires native-resolution training")
        if rotate90 and (split != "val" or config.mode != "native"):
            raise ValueError("Rotation stress testing requires native-grid validation")
        self.pairs = tuple(pairs)
        self.split = split
        self.mapping = mapping
        self.config = config
        self.augmentation = augmentation if split == "train" else None
        self.sampling_policy = sampling_policy if split == "train" else None
        self.epoch = 0
        self.source_size = spatial_size(config.native_size)
        self.rotate90 = rotate90
        self.native_size = self.source_size[::-1] if rotate90 else self.source_size
        self.size = spatial_size(config.size)
        self.tiles = tuple(iter_tiles(self.native_size, self.size, overlap=config.overlap)) if (
            config.mode == "native" and split != "train"
        ) else ()
        self._cache: tuple[int, np.ndarray, np.ndarray] | None = None

    def set_epoch(self, epoch: int) -> None:
        """Set the deterministic training crop epoch before constructing the iterator."""
        if epoch < 0:
            raise ValueError("Epoch must be nonnegative")
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.pairs) * max(len(self.tiles), 1)

    def _read_pair(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        if self._cache is not None and self._cache[0] == index:
            return self._cache[1], self._cache[2]
        row = self.pairs[index]
        with Image.open(row.image_path) as source:
            if source.mode != "RGB":
                raise ValueError(f"Expected RGB source image: {row.image_path}")
            image = np.array(source)
        raw = read_mask(row.mask_path)
        if image.shape[:2] != self.source_size or raw.shape != self.source_size:
            raise ValueError(f"Image and mask for {row.image_id} must both have size {self.source_size}")
        mask = self.mapping.remap(raw)
        if self.rotate90:
            image = np.rot90(image).copy()
            mask = np.rot90(mask).copy()
        if self.tiles:
            self._cache = (index, image, mask)
        return image, mask

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        pair_index, tile_index = divmod(index, max(len(self.tiles), 1))
        image, mask = self._read_pair(pair_index)
        source_offset, output_offset = (0, 0), (0, 0)
        decision = None
        if self.config.mode == "whole":
            image, mask, geometry = resize_whole(image, mask, self.size, interpolation=self.config.interpolation)
            output_offset = geometry.top, geometry.left
            valid_size = geometry.resized_size
        else:
            if self.tiles:
                tile = self.tiles[tile_index]
            elif self.sampling_policy is not None:
                from src.data.sampling import sample_patch

                decision = sample_patch(mask, self.size, self._crop_rng(pair_index), self.sampling_policy)
                tile = decision.tile
            else:
                tile = self._training_tile(mask, pair_index)
            image, mask = extract_tile(image, mask, tile)
            source_offset = tile.top, tile.left
            rows, columns = tile.source_slices(self.native_size)
            valid_size = rows.stop - rows.start, columns.stop - columns.start
        if self.augmentation is not None:
            seed = np.random.SeedSequence([self.config.seed, self.epoch, pair_index, 1]).generate_state(1)
            image, mask = self.augmentation(image, mask, seed=int(seed[0]))
        sample = {
            "image_id": self.pairs[pair_index].image_id,
            "image": normalize_image(image, self.config.mean, self.config.std),
            "mask": mask.astype(np.int64),
            "native_size": np.asarray(self.native_size, dtype=np.int64),
            "source_offset": np.asarray(source_offset, dtype=np.int64),
            "output_offset": np.asarray(output_offset, dtype=np.int64),
            "valid_size": np.asarray(valid_size, dtype=np.int64),
        }
        if decision is not None:
            sample.update(sampling_requested=decision.requested, sampling_achieved=decision.achieved,
                          sampling_fallback=decision.fallback, sampling_fallback_reason=decision.fallback_reason)
        return sample

    def _crop_rng(self, source_index: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([self.config.seed, self.epoch, source_index]))

    def _training_tile(self, mask: np.ndarray, source_index: int) -> Tile:
        return sample_training_tile(mask, self.size, self._crop_rng(source_index),
                                    weed_probability=self.config.weed_probability)
