"""Shared Phase 1 configuration and workspace-relative paths."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "data.yaml"


@dataclass(frozen=True)
class Settings:
    dataset_root: Path
    archive_dir: Path
    inventory_dir: Path
    analysis_dir: Path
    taxonomy_path: Path
    expected_size: tuple[int, int]
    expected_counts: dict[str, Any]
    patch_sizes: tuple[int, ...]
    duplicate_hamming_threshold: int


def load_settings(config_path: Path | None = None) -> Settings:
    """Load YAML. Relative paths are resolved against the project root."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG
    try:
        with path.open(encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML settings in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected a settings mapping in {path}")
    if missing := Settings.__dataclass_fields__.keys() - data.keys():
        raise ValueError(f"Missing settings in {path}: {', '.join(sorted(missing))}")

    def configured_path(key: str) -> Path:
        return (PROJECT_ROOT / Path(data[key]).expanduser()).resolve()

    width, height = data["expected_size"]
    patch_sizes = tuple(data["patch_sizes"])
    threshold = data["duplicate_hamming_threshold"]
    if min(width, height) <= 0 or not patch_sizes or min(patch_sizes) <= 0:
        raise ValueError("Image and patch sizes must be positive")
    if not 0 <= threshold <= 6:
        raise ValueError("Duplicate Hamming threshold must be between 0 and 6")
    return Settings(
        dataset_root=configured_path("dataset_root"),
        archive_dir=configured_path("archive_dir"),
        inventory_dir=configured_path("inventory_dir"),
        analysis_dir=configured_path("analysis_dir"),
        taxonomy_path=configured_path("taxonomy_path"),
        expected_size=(width, height),
        expected_counts=data["expected_counts"],
        patch_sizes=patch_sizes,
        duplicate_hamming_threshold=threshold,
    )
