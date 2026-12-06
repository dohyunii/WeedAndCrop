"""Pinned labels and descriptive CropOrWeed2 coverage for Phase 1."""

from dataclasses import dataclass
from pathlib import Path

import yaml

from src.data.settings import PROJECT_ROOT


DEFAULT_TAXONOMY = PROJECT_ROOT / "configs" / "cropandweed_taxonomy.yaml"


@dataclass(frozen=True)
class Taxonomy:
    labels: dict[int, str]
    crop_ids: frozenset[int]
    weed_ids: frozenset[int]
    soil_id: int
    vegetation_id: int
    source_commit: str

    @property
    def excluded_ids(self) -> frozenset[int]:
        """Fine labels omitted from the official binary variant."""
        return frozenset(self.labels) - self.crop_ids - self.weed_ids - {
            self.soil_id, self.vegetation_id,
        }

    def group(self, label_id: int) -> str:
        """Describe official mapping coverage without modifying an annotation."""
        if label_id == self.soil_id:
            return "background"
        if label_id in self.crop_ids:
            return "crop"
        if label_id in self.weed_ids:
            return "weed"
        return "ignore" if label_id in self.labels else "unknown"


def load_taxonomy(path: Path | None = None) -> Taxonomy:
    """Load source names and check that the grouping covers only valid fine IDs."""
    with Path(path or DEFAULT_TAXONOMY).open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    labels = data["labels"]
    soil, vegetation = data["soil_id"], data["vegetation_id"]
    crops = frozenset(data["crop_or_weed2_crop_ids"])
    weeds = frozenset(data["crop_or_weed2_weed_ids"])
    if set(labels) != set(range(100)) | {255} or (soil, vegetation) != (0, 255):
        raise ValueError("Taxonomy must preserve all original CropAndWeed IDs")
    if crops & weeds or (crops | weeds) - (labels.keys() - {soil, vegetation}):
        raise ValueError("CropOrWeed2 groups must be disjoint sets of known fine labels")
    return Taxonomy(labels, crops, weeds, soil, vegetation, data["source_commit"])
