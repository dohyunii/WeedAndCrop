"""Versioned raw-to-target mapping for CropAndWeed semantic masks."""

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray
import yaml

from src.data.settings import PROJECT_ROOT
from src.data.taxonomy import load_taxonomy


DEFAULT_LABEL_MAPPING = PROJECT_ROOT / "configs" / "label_mapping.yaml"
_TARGETS = frozenset({0, 1, 2, 255})
_UNKNOWN = 254


@dataclass(frozen=True)
class LabelMapping:
    """An immutable, pickleable label lookup with a reproducible fingerprint."""

    version: str
    source_commit: str
    fingerprint: str
    _lookup: bytes

    @property
    def targets(self) -> Mapping[int, int]:
        """Return the known raw IDs and their target values."""
        return MappingProxyType({raw: target for raw, target in enumerate(self._lookup) if target != _UNKNOWN})

    def remap(self, raw: np.ndarray) -> NDArray[np.uint8]:
        """Return a new 2D target mask, preserving the source array."""
        if raw.ndim != 2 or raw.dtype.kind not in "iu":
            raise ValueError("Expected a 2D integer array of raw CropAndWeed IDs")
        if raw.dtype != np.uint8 and raw.size and (raw.min() < 0 or raw.max() > 255):
            raise ValueError("Raw CropAndWeed IDs must be in the byte range 0–255")
        mapped = np.frombuffer(self._lookup, dtype=np.uint8)[raw]
        unknown = mapped == _UNKNOWN
        if unknown.any():
            raise ValueError(f"Unknown raw CropAndWeed IDs: {np.unique(raw[unknown]).tolist()}")
        return mapped


def load_label_mapping(path: Path | None = None) -> LabelMapping:
    """Load a complete four-target remap and validate it against the source IDs."""
    path = Path(path) if path is not None else DEFAULT_LABEL_MAPPING
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid label mapping YAML in {path}: {exc}") from exc
    if not isinstance(config, dict) or not isinstance(version := config.get("version"), str) or not version.strip():
        raise ValueError(f"Expected a nonempty label mapping version in {path}")

    taxonomy = load_taxonomy()
    source_commit = config.get("source_commit")
    if source_commit != taxonomy.source_commit:
        raise ValueError("Label mapping source commit must match the pinned CropAndWeed taxonomy")
    groups = config.get("target_raw_ids")
    if not isinstance(groups, dict) or any(type(key) is not int for key in groups) or groups.keys() != _TARGETS:
        raise ValueError("Target groups must be keyed by 0, 1, 2, and 255")

    targets: dict[int, int] = {}
    for target, raw_ids in groups.items():
        if not isinstance(raw_ids, list) or any(type(raw) is not int for raw in raw_ids):
            raise ValueError(f"Target {target} must list integer raw IDs")
        for raw in raw_ids:
            if raw in targets:
                raise ValueError(f"Raw ID {raw} appears more than once")
            targets[raw] = target
    missing = taxonomy.labels.keys() - targets.keys()
    unexpected = targets.keys() - taxonomy.labels.keys()
    if missing or unexpected:
        raise ValueError(f"Label mapping coverage mismatch. Missing {sorted(missing)}, unexpected {sorted(unexpected)}")
    if groups[0] != [taxonomy.soil_id] or targets[taxonomy.vegetation_id] != 255:
        raise ValueError("Map only Soil to background and keep fallback Vegetation ignored")

    canonical = json.dumps([version, source_commit, sorted(targets.items())], separators=(",", ":"))
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    lookup = bytes(targets.get(raw, _UNKNOWN) for raw in range(256))
    return LabelMapping(version, source_commit, fingerprint, lookup)
