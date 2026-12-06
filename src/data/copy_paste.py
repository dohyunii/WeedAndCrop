"""Guarded offline weed Copy-Paste using training-only semantic components."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.ndimage import label

from src.data.dataset import load_release_split, source_path
from src.data.inventory import Box, read_boxes, read_mask, read_params
from src.data.label_mapping import LabelMapping
from src.data.splits import SplitRow


class CopyPasteRejected(ValueError):
    """A donor or placement failed a Copy-Paste eligibility rule."""


@dataclass(frozen=True)
class CopyPastePolicy:
    min_pixels: int = 16
    max_pixels: int = 4096
    max_box_side: int = 128
    soil_margin: int = 4
    max_soil_rgb_delta: float = 32.0
    require_diffuse_light: bool = True

    def __post_init__(self) -> None:
        for name in ("min_pixels", "max_pixels", "max_box_side", "soil_margin"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.min_pixels > self.max_pixels or not 0 <= self.max_soil_rgb_delta <= 255:
            raise ValueError("Invalid donor area or RGB difference bounds")
        if type(self.require_diffuse_light) is not bool:
            raise ValueError("require_diffuse_light must be boolean")


@dataclass(frozen=True)
class DonorCandidate:
    image_id: str
    box_index: int
    raw_id: int
    pixels: int
    origin: tuple[int, int]
    size: tuple[int, int]


@dataclass(frozen=True)
class DonorAudit:
    eligible: tuple[DonorCandidate, ...]
    rejection_counts: dict[str, int]


@dataclass(frozen=True)
class CopyPasteResult:
    donor: DonorCandidate
    recipient_id: str
    origin: tuple[int, int]
    soil_rgb_delta: float
    rgb: NDArray[np.uint8]
    mask: NDArray[np.uint8]


def _intersects(box: Box, top: int, left: int, h: int, w: int) -> bool:
    bottom, right = top + h, left + w
    box_overlaps = box.left < right and box.right >= left and box.top < bottom and box.bottom >= top
    stem_inside = left <= box.stem_x < right and top <= box.stem_y < bottom
    return box_overlaps or stem_inside


def _source_component(image_id: str, raw: NDArray[np.uint8], boxes: list[Box], box_index: int,
                      policy: CopyPastePolicy) -> tuple[DonorCandidate, NDArray[np.bool_]]:
    box = boxes[box_index]
    img_h, img_w = raw.shape
    if not (0 <= box.left < box.right <= img_w and 0 <= box.top < box.bottom <= img_h):
        raise CopyPasteRejected("invalid_box")
    if not (box.left <= box.stem_x <= box.right and box.top <= box.stem_y <= box.bottom):
        raise CopyPasteRejected("stem_outside_box")
    if max(box.right - box.left + 1, box.bottom - box.top + 1) > policy.max_box_side:
        raise CopyPasteRejected("oversize_box")
    margin = policy.soil_margin
    top, left = box.top - margin, box.left - margin
    bottom, right = box.bottom + margin + 1, box.right + margin + 1
    if top < 0 or left < 0 or bottom > img_h or right > img_w:
        raise CopyPasteRejected("image_border")
    h, w = bottom - top, right - left
    if any(index != box_index and _intersects(other, top, left, h, w) for index, other in enumerate(boxes)):
        raise CopyPasteRejected("overlapping_annotation")
    raw_chip = raw[top:bottom, left:right]
    components, count = label(raw_chip == box.label_id, structure=np.ones((3, 3), dtype=bool))
    if count != 1:
        raise CopyPasteRejected("missing_component" if count == 0 else "multiple_components")
    if components[box.stem_y - top, box.stem_x - left] != 1:
        raise CopyPasteRejected("stem_off_component")
    component = components == 1
    inside_pixels = np.count_nonzero(component[margin:h - margin, margin:w - margin])
    pixels = int(np.count_nonzero(component))
    if inside_pixels != pixels:
        raise CopyPasteRejected("component_extends_past_box")
    if not policy.min_pixels <= pixels <= policy.max_pixels:
        raise CopyPasteRejected("component_size")
    if np.any(raw_chip[~component] != 0):
        raise CopyPasteRejected("nonsoil_donor_context")
    return DonorCandidate(image_id, box_index, box.label_id, pixels, (top, left), (h, w)), component


class TrainingCopyPaste:
    """Build offline composites from split-bound training images and annotations."""

    def __init__(self, root: Path, manifest: Path, mapping: LabelMapping, policy: CopyPastePolicy | None = None):
        self.root = Path(root).resolve()
        self.mapping = mapping
        self.policy = policy or CopyPastePolicy()
        rows = load_release_split(self.root, manifest, "train", mapping)
        self._rows = {row.image_id: row for row in rows}
        self._weed_ids = frozenset(raw_id for raw_id, target in mapping.targets.items() if target == 2)

    @property
    def training_ids(self) -> tuple[str, ...]:
        return tuple(self._rows)

    def _row(self, image_id: str) -> SplitRow:
        try:
            return self._rows[image_id]
        except KeyError as exc:
            raise CopyPasteRejected("id_outside_frozen_train") from exc

    def context(self, image_id: str) -> tuple[str, int, int, int]:
        """Return the released subset, lighting, soil, and moisture codes."""
        row = self._row(image_id)
        metadata = read_params(source_path(self.root, row.params_path))
        return row.subset, metadata["lighting"], metadata["soil"], metadata["moisture"]

    def _annotations(self, row: SplitRow) -> tuple[NDArray[np.uint8], list[Box]]:
        return read_mask(source_path(self.root, row.mask_path)), read_boxes(source_path(self.root, row.boxes_path))

    def _image(self, row: SplitRow, shape: tuple[int, int]) -> NDArray[np.uint8]:
        with Image.open(source_path(self.root, row.image_path)) as image:
            if image.mode != "RGB" or (image.height, image.width) != shape:
                raise ValueError(f"Unexpected RGB shape or mode for {row.image_id}")
            return np.array(image)

    def inspect_donors(self, image_id: str) -> DonorAudit:
        """Assess each mapped weed box in one frozen training image."""
        raw, boxes = self._annotations(self._row(image_id))
        if self.policy.require_diffuse_light and self.context(image_id)[1] != 1:
            count = sum(box.label_id in self._weed_ids for box in boxes)
            return DonorAudit((), {"direct_light": count} if count else {})
        candidates = []
        rejected: Counter[str] = Counter()
        for index, box in enumerate(boxes):
            if box.label_id in self._weed_ids:
                try:
                    candidate, _ = _source_component(image_id, raw, boxes, index, self.policy)
                    candidates.append(candidate)
                except CopyPasteRejected as exc:
                    rejected[str(exc)] += 1
        return DonorAudit(tuple(candidates), dict(rejected))

    def paste(self, donor_id: str, box_index: int, recipient_id: str, *, origin: tuple[int, int] | None = None,
              rng: np.random.Generator | None = None, attempts: int = 32) -> CopyPasteResult:
        """Try one explicit origin or seeded random placements on protected native soil."""
        if (origin is None) == (rng is None) or type(attempts) is not int or attempts < 1:
            raise ValueError("Choose one explicit origin or one random generator and a positive attempt limit")
        if origin is not None and (len(origin) != 2 or any(type(value) is not int for value in origin)):
            raise ValueError("The destination origin must contain integer row and column coordinates")
        donor_row, recipient_row = self._row(donor_id), self._row(recipient_id)
        if donor_row.group_id == recipient_row.group_id:
            raise CopyPasteRejected("shared_recording_group")
        context = self.context(donor_id)
        if context != self.context(recipient_id):
            raise CopyPasteRejected("context_mismatch")
        if self.policy.require_diffuse_light and context[1] != 1:
            raise CopyPasteRejected("direct_light")
        donor_raw, donor_boxes = self._annotations(donor_row)
        if (type(box_index) is not int or not 0 <= box_index < len(donor_boxes)
                or donor_boxes[box_index].label_id not in self._weed_ids):
            raise CopyPasteRejected("not_a_weed_box")
        donor, component = _source_component(donor_id, donor_raw, donor_boxes, box_index, self.policy)
        recipient_raw, recipient_boxes = self._annotations(recipient_row)
        donor_rgb = self._image(donor_row, donor_raw.shape)
        rgb = self._image(recipient_row, recipient_raw.shape)
        if donor_raw.shape != recipient_raw.shape:
            raise CopyPasteRejected("different_native_dimensions")
        h, w = donor.size
        native_h, native_w = recipient_raw.shape
        src_y, src_x = donor.origin
        donor_chip = donor_rgb[src_y:src_y + h, src_x:src_x + w]
        donor_soil = np.median(donor_chip[~component], axis=0)
        origins = [origin] if origin is not None else (
            (int(rng.integers(native_h - h + 1)), int(rng.integers(native_w - w + 1))) for _ in range(attempts)
        )
        reason = "no_eligible_destination"
        for top, left in origins:
            if not (0 <= top <= native_h - h and 0 <= left <= native_w - w):
                reason = "destination_out_of_bounds"
                continue
            area = np.s_[top:top + h, left:left + w]
            if np.any(recipient_raw[area] != 0) or any(_intersects(box, top, left, h, w) for box in recipient_boxes):
                reason = "destination_annotated_or_nonsoil"
                continue
            chip = rgb[area]
            delta = float(np.abs(np.median(chip[~component], axis=0) - donor_soil).max())
            if delta > self.policy.max_soil_rgb_delta:
                reason = "soil_color_mismatch"
                continue
            target = self.mapping.remap(recipient_raw)
            chip[component] = donor_chip[component]
            target_chip = target[area]
            target_chip[component] = 2
            return CopyPasteResult(donor, recipient_id, (top, left), delta, rgb, target)
        raise CopyPasteRejected(reason)
