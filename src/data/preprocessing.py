"""Aligned image and label preprocessing with reversible resize geometry."""

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import NDArray
from PIL import Image


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
Size = int | Sequence[int]


def spatial_size(value: Size) -> tuple[int, int]:
    """Validate a square side or a height-width pair."""
    pair = (value, value) if isinstance(value, Integral) else value
    if not isinstance(pair, Sequence) or len(pair) != 2 or any(
        not isinstance(side, Integral) or isinstance(side, bool) or side <= 0 for side in pair
    ):
        raise ValueError(f"Expected a positive side or (height, width), got {value!r}")
    return int(pair[0]), int(pair[1])


def _validate_rgb(image: NDArray[np.uint8]) -> tuple[int, int]:
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an HWC uint8 RGB image")
    return spatial_size(image.shape[:2])


def _validate_mask(mask: NDArray[np.uint8], image_size: tuple[int, int]) -> None:
    if mask.shape != image_size or mask.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 label mask with shape {image_size}, got {mask.shape}/{mask.dtype}")


def _validate_byte(value: int, name: str) -> None:
    if not isinstance(value, Integral) or isinstance(value, bool) or not 0 <= value <= 255:
        raise ValueError(f"{name} must be an integer in [0, 255]")


@dataclass(frozen=True)
class ResizeGeometry:
    """Native size, resized content, and its position in the padded canvas."""

    original_size: tuple[int, int]
    resized_size: tuple[int, int]
    output_size: tuple[int, int]
    top: int
    left: int

    @property
    def content(self) -> tuple[slice, slice]:
        height, width = self.resized_size
        return slice(self.top, self.top + height), slice(self.left, self.left + width)


def resize_whole(
    image: NDArray[np.uint8],
    mask: NDArray[np.uint8] | None,
    output_size: Size,
    *,
    ignore_index: int = 255,
    image_fill: int = 0,
    interpolation: str = "bilinear",
) -> tuple[NDArray[np.uint8], NDArray[np.uint8] | None, ResizeGeometry]:
    """Fit the whole image to a centered canvas and sample labels with nearest neighbors."""
    height, width = _validate_rgb(image)
    if mask is not None:
        _validate_mask(mask, (height, width))
    _validate_byte(ignore_index, "ignore_index")
    _validate_byte(image_fill, "image_fill")
    methods = {"bilinear": Image.Resampling.BILINEAR, "bicubic": Image.Resampling.BICUBIC}
    if interpolation not in methods:
        raise ValueError("RGB interpolation must be 'bilinear' or 'bicubic'")
    output_height, output_width = spatial_size(output_size)
    scale = min(output_height / height, output_width / width)
    resized_height = min(output_height, max(1, round(height * scale)))
    resized_width = min(output_width, max(1, round(width * scale)))
    geometry = ResizeGeometry(
        (height, width), (resized_height, resized_width), (output_height, output_width),
        (output_height - resized_height) // 2, (output_width - resized_width) // 2,
    )
    pil_size = resized_width, resized_height
    canvas = np.full((*geometry.output_size, 3), image_fill, dtype=np.uint8)
    canvas[geometry.content] = np.asarray(Image.fromarray(image).resize(pil_size, methods[interpolation]))
    if mask is None:
        return canvas, None, geometry
    labels = np.full(geometry.output_size, ignore_index, dtype=np.uint8)
    labels[geometry.content] = np.asarray(Image.fromarray(mask).resize(pil_size, Image.Resampling.NEAREST))
    return canvas, labels, geometry


def restore_logits(logits_chw: NDArray, geometry: ResizeGeometry) -> NDArray[np.float32]:
    """Remove canvas padding and resize scores to the native grid before argmax."""
    scores = np.asarray(logits_chw, dtype=np.float32)
    if scores.ndim != 3 or scores.shape[0] == 0 or scores.shape[1:] != geometry.output_size:
        raise ValueError(f"Expected CHW logits with spatial shape {geometry.output_size}, got {scores.shape}")
    content = scores[(slice(None), *geometry.content)]
    if geometry.resized_size == geometry.original_size:
        return content.copy()
    height, width = geometry.original_size
    return np.stack([
        np.asarray(Image.fromarray(channel).resize((width, height), Image.Resampling.BILINEAR))
        for channel in content
    ])


def normalize_image(
    image: NDArray[np.uint8],
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> NDArray[np.float32]:
    """Scale uint8 RGB to [0, 1], normalize by channel, and return contiguous CHW float32."""
    _validate_rgb(image)
    center = np.asarray(mean, dtype=np.float32)
    scale = np.asarray(std, dtype=np.float32)
    if center.shape != (3,) or scale.shape != (3,):
        raise ValueError("RGB normalization requires three means and three standard deviations")
    if not np.isfinite(center).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Normalization requires finite means and positive finite standard deviations")
    result = np.moveaxis(image, -1, 0).astype(np.float32, order="C")
    result /= 255.0
    result -= center[:, None, None]
    result /= scale[:, None, None]
    return result
