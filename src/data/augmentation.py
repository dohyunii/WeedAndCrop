"""Seeded Albumentations profiles for mapped crop and weed segmentation masks."""

from __future__ import annotations

from copy import deepcopy
from inspect import signature
from numbers import Integral
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
import yaml

from src.data.preprocessing import _validate_mask, _validate_rgb
from src.data.settings import PROJECT_ROOT

if TYPE_CHECKING:
    from albumentations import Compose


DEFAULT_AUGMENTATION = PROJECT_ROOT / "configs" / "augmentation.yaml"
_TRANSFORMS = {
    "geometric": {
        "horizontal_flip": "HorizontalFlip",
        "vertical_flip": "VerticalFlip",
        "rotate90": "RandomRotate90",
        "scale": "Affine",
        "random_crop": "RandomResizedCrop",
    },
    "photometric": {
        "brightness_contrast": "RandomBrightnessContrast",
        "hue_saturation": "HueSaturationValue",
        "gamma": "RandomGamma",
        "shadow": "RandomShadow",
    },
    "degradation": {
        "gaussian_noise": "GaussNoise",
        "gaussian_blur": "GaussianBlur",
        "motion_blur": "MotionBlur",
        "compression": "ImageCompression",
    },
}
# Fixed slots keep an individual transform's draw stable when another group is toggled.
_SEED_SLOTS = {
    name: slot for slot, name in enumerate(
        (name for group in _TRANSFORMS.values() for name in group), start=1,
    )
}


class SegmentationAugmentation:
    """Apply one declared profile to a uint8 RGB image and mapped uint8 mask.

    Each DataLoader worker can reuse its own compiled pipeline. A call takes an
    explicit seed so sample order and worker assignment need no shared RNG state.
    """

    def __init__(self, profile: str, options: dict[str, dict[str, dict[str, Any]]], *,
                 pca_directions: NDArray | None = None):
        self.profile = profile
        self._options = deepcopy(options)
        self._pca_directions = pca_directions
        self._compiled: tuple[tuple[int, int], Compose, tuple[int, ...]] | None = None

    @property
    def changes_geometry(self) -> bool:
        """Whether the profile enables any spatial transform."""
        return any(params.get("p", 1.0) > 0 for params in self._options.get("geometric", {}).values())

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_compiled": None}

    def __call__(
        self, image: NDArray[np.uint8], mask: NDArray[np.uint8], *, seed: int,
    ) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
        shape = _validate_rgb(image)
        _validate_mask(mask, shape)
        if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
            raise ValueError("Augmentation seed must be a nonnegative integer")
        if np.any((mask > 2) & (mask != 255)):
            raise ValueError("Expected mapped segmentation IDs 0, 1, 2 and 255")
        if self._pca_directions is not None:
            rng = np.random.default_rng(seed)
            if rng.random() >= 0.65:
                return image, mask
            offset = self._pca_directions @ rng.normal(0, 0.2, size=3)
            rgb = np.rint(np.clip(image.astype(np.float32) + 255 * offset, 0, 255)).astype(np.uint8)
            return rgb, mask
        if not self._options:
            return image, mask

        if self._compiled is None or self._compiled[0] != shape:
            pipeline, slots = self._build(shape)
            self._compiled = (shape, pipeline, slots)
        _, pipeline, slots = self._compiled
        seeds = np.random.SeedSequence(int(seed)).generate_state(len(_SEED_SLOTS) + 3)
        pipeline.set_random_seed(int(seeds[0]))
        for transform, slot in zip(pipeline.transforms, slots, strict=True):
            transform.set_random_seed(int(seeds[slot]))
        augmented = pipeline(image=image, mask=mask)
        _validate_mask(augmented["mask"], _validate_rgb(augmented["image"]))
        if augmented["mask"].shape != shape:
            raise ValueError("Augmentation changed the configured patch dimensions")
        return augmented["image"], augmented["mask"]

    def _build(self, shape: tuple[int, int]) -> tuple[Compose, tuple[int, ...]]:
        # Albumentations 2.0.8 can check for updates at import time.
        os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
        import albumentations as A
        import cv2

        height, width = shape
        padding = {"border_mode": cv2.BORDER_CONSTANT, "fill": 0, "fill_mask": 255}
        interpolation = {"interpolation": cv2.INTER_LINEAR, "mask_interpolation": cv2.INTER_NEAREST}
        fixed = {
            "scale": {**padding, **interpolation, "keep_ratio": True, "fit_output": False},
            "random_crop": {**interpolation, "size": shape, "ratio": (width / height,) * 2},
        }
        transforms, slots = [], []
        for group, members in _TRANSFORMS.items():
            for name, transform in members.items():
                if name not in self._options.get(group, {}):
                    continue
                params = self._options[group][name]
                required = fixed.get(name, {})
                if reserved := params.keys() & required.keys():
                    raise ValueError(f"Augmentation {name} fixes arguments {sorted(reserved)} for segmentation")
                factory = getattr(A, transform)
                if unexpected := params.keys() - signature(factory).parameters.keys():
                    raise ValueError(f"Unknown parameters {sorted(unexpected)} for augmentation {name}")
                transforms.append(factory(**params, **required))
                slots.append(_SEED_SLOTS[name])
                if name == "rotate90" and height != width:
                    transforms.extend((
                        A.PadIfNeeded(min_height=height, min_width=width, **padding, p=1),
                        A.CenterCrop(height, width, p=1),
                    ))
                    slots.extend((len(_SEED_SLOTS) + 1, len(_SEED_SLOTS) + 2))
        return A.Compose(transforms, strict=True, mask_interpolation=cv2.INTER_NEAREST), tuple(slots)


def load_augmentation(profile: str, path: Path | None = None) -> SegmentationAugmentation:
    """Read a named group combination and its transform parameters from YAML."""
    path = Path(path or DEFAULT_AUGMENTATION)
    try:
        with path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid augmentation YAML in {path}: {error}") from error
    if profile == "color_pca":
        directions = np.asarray(config["color_pca"]["directions"], dtype=np.float32)
        if directions.shape != (3, 3) or not np.isfinite(directions).all():
            raise ValueError("PCA color directions must be a finite 3 × 3 matrix")
        return SegmentationAugmentation(profile, {}, pca_directions=directions)
    try:
        groups = config["groups"]
        selected = config["profiles"][profile]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Missing profile {profile!r} or invalid augmentation YAML in {path}") from error
    if not isinstance(groups, dict) or not isinstance(selected, list):
        raise ValueError("Expected a groups mapping and a profile list of group names")
    if any(not isinstance(group, str) or group not in _TRANSFORMS or group not in groups for group in selected):
        raise ValueError(f"Unknown augmentation group in profile {profile!r}")
    if len(set(selected)) != len(selected):
        raise ValueError(f"Duplicate augmentation group in profile {profile!r}")

    options = {}
    for group in selected:
        members = groups[group]
        if not isinstance(members, dict) or members.keys() - _TRANSFORMS[group].keys():
            raise ValueError(f"Unknown transform or invalid options in augmentation group {group!r}")
        for name, params in members.items():
            if not isinstance(params, dict):
                raise ValueError(f"Expected an options mapping for augmentation {name!r}")
            p = params.get("p", 1.0)
            if not isinstance(p, (int, float)) or isinstance(p, bool) or not 0 <= p <= 1:
                raise ValueError(f"Augmentation {name!r} requires a probability between 0 and 1")
        options[group] = members
    return SegmentationAugmentation(profile, options)
