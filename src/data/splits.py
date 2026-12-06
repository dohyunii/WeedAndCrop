"""Build and validate reproducible, grouped CropAndWeed split manifests."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
from typing import Any, Mapping

import numpy as np

from src.data.inventory import PARAM_VALUES, SAMPLE_NAME, SOURCE_IDS, SUBSETS


SPLITS = ("train", "val", "test")
FRACTIONS = (0.70, 0.15, 0.15)
PATH_FIELDS = ("image_path", "mask_path", "boxes_path", "params_path")
SHA256 = re.compile(r"[a-fA-F0-9]{64}")
MANIFEST_NAME = "split_manifest.csv"
SUMMARY_NAME = "split_summary.json"


@dataclass(frozen=True)
class SplitRow:
    split: str
    image_id: str
    session_id: str
    site_id: str
    group_id: str
    subset: str
    image_path: str
    mask_path: str
    boxes_path: str
    params_path: str


@dataclass(frozen=True)
class InventorySample:
    image_id: str
    session_id: str
    subset: str
    paths: dict[str, str]
    counts: dict[int, int]
    environment: dict[str, str]


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not required <= set(fields):
            raise ValueError(f"Unexpected columns in {path}. Required columns: {sorted(required)}")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Malformed CSV row in {path}")
    return rows


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def _valid_identity(image_id: str, session_id: str, subset: str) -> bool:
    return (SAMPLE_NAME.fullmatch(image_id) is not None and session_id == image_id[:8]
            and subset == SUBSETS[image_id[:3]])


def _relative_path(value: str, image_id: str, *, required: bool) -> None:
    path = PurePosixPath(value)
    if not value and not required:
        return
    if not value or path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
        raise ValueError(f"Expected a dataset-relative file path for {image_id}, got {value!r}")
    if path.stem != image_id:
        raise ValueError(f"File path {value!r} does not identify sample {image_id}")


def read_inventory(inventory_path: Path, *, planning: bool = False) -> list[InventorySample]:
    """Read the annotation inventory with complete segmentation pairs required for a freeze."""
    fields = set(PATH_FIELDS) | set(PARAM_VALUES) | {
        "image_id", "session_id", "subset", "raw_id_counts", "usable_semantic", "mask_width", "mask_height",
    }
    records = _read_csv(inventory_path, fields)
    samples = []
    seen = set()
    for row in records:
        image_id, session_id, subset = (row[key] for key in ("image_id", "session_id", "subset"))
        if image_id in seen or not _valid_identity(image_id, session_id, subset):
            raise ValueError(f"Duplicate or invalid inventory sample identity: {image_id}")
        seen.add(image_id)
        paths = {field: row[field] for field in PATH_FIELDS}
        for field, value in paths.items():
            required = field == "mask_path" or (field == "image_path" and not planning)
            _relative_path(value, image_id, required=required)
        if not planning and row["usable_semantic"].lower() != "true":
            raise ValueError(f"Sample does not have a verified image-mask pair: {image_id}")
        data = json.loads(row["raw_id_counts"])
        if not isinstance(data, dict) or not data:
            raise ValueError(f"Missing raw mask histogram for {image_id}")
        if any(key not in {str(label) for label in SOURCE_IDS} or type(value) is not int or value <= 0
               for key, value in data.items()):
            raise ValueError(f"Invalid raw mask histogram for {image_id}")
        width, height = int(row["mask_width"]), int(row["mask_height"])
        if min(width, height) <= 0 or sum(data.values()) != width * height:
            raise ValueError(f"Raw mask histogram does not match mask dimensions for {image_id}")
        environment = {key: row[key] for key in PARAM_VALUES}
        for key, value in environment.items():
            if value and value not in {str(code) for code in PARAM_VALUES[key]}:
                raise ValueError(f"Invalid environment code {key}={value} for {image_id}")
        samples.append(InventorySample(image_id, session_id, subset, paths,
                                       {int(label): count for label, count in data.items()}, environment))
    if not samples:
        raise ValueError("Inventory has no samples")
    return sorted(samples, key=lambda sample: sample.image_id)


def _read_sites(path: Path | None, sessions: set[str]) -> dict[str, str]:
    if path is None:
        return {}
    sites = {}
    for row in _read_csv(path, {"session_id", "site_id"}):
        session, site = row["session_id"], row["site_id"].strip()
        if session not in sessions or session in sites or not site:
            raise ValueError(f"Invalid, duplicate, or blank session-to-site assignment for {session!r}")
        sites[session] = site
    return sites


def _read_hashes(path: Path | None, image_ids: set[str]) -> dict[str, str]:
    if path is None:
        return {}
    hashes = {}
    for row in _read_csv(path, {"image_id", "file_sha256"}):
        image_id, digest = row["image_id"], row["file_sha256"]
        if image_id not in image_ids or image_id in hashes or not SHA256.fullmatch(digest):
            raise ValueError(f"Invalid or duplicate image SHA-256 row for {image_id!r}")
        hashes[image_id] = digest.lower()
    if hashes.keys() != image_ids:
        missing = sorted(image_ids - hashes.keys())
        raise ValueError(f"RGB fingerprint coverage is incomplete ({len(missing)} missing; first {missing[0]})")
    return hashes


def _read_confirmed_pairs(path: Path | None, image_ids: set[str]) -> set[tuple[str, str]]:
    if path is None:
        return set()
    pairs = set()
    for row in _read_csv(path, {"image_id_a", "image_id_b"}):
        first, second = row["image_id_a"], row["image_id_b"]
        if first not in image_ids or second not in image_ids or first == second:
            raise ValueError(f"Invalid confirmed duplicate pair {first!r}, {second!r}")
        pairs.add(tuple(sorted((first, second))))
    return pairs


def _groups(
    samples: list[InventorySample], sites: Mapping[str, str], hashes: Mapping[str, str],
    confirmed_pairs: set[tuple[str, str]],
) -> tuple[dict[str, list[InventorySample]], int, int]:
    """Merge sessions transitively across supplied sites and known duplicate images."""
    roots = {sample.session_id: sample.session_id for sample in samples}
    sessions = {sample.image_id: sample.session_id for sample in samples}

    def find(session: str) -> str:
        while session != roots[session]:
            roots[session] = roots[roots[session]]
            session = roots[session]
        return session

    def merge(first: str, second: str) -> None:
        a, b = sorted((find(first), find(second)))
        roots[b] = a

    by_site: dict[str, str] = {}
    for session, site in sites.items():
        merge(session, by_site.setdefault(site, session))
    by_hash: dict[str, list[str]] = defaultdict(list)
    for image_id, digest in hashes.items():
        by_hash[digest].append(image_id)
    duplicates = [members for members in by_hash.values() if len(members) > 1]
    cross_session = 0
    for members in duplicates:
        represented = sorted({sessions[image_id] for image_id in members})
        cross_session += int(len(represented) > 1)
        for session in represented[1:]:
            merge(represented[0], session)
    for first, second in sorted(confirmed_pairs):
        merge(sessions[first], sessions[second])
    groups: dict[str, list[InventorySample]] = defaultdict(list)
    for sample in samples:
        groups[find(sample.session_id)].append(sample)
    return dict(groups), len(duplicates), cross_session


def _features(samples: list[InventorySample], targets: Mapping[int, int]) -> Counter[str]:
    features: Counter[str] = Counter({"size:images": len(samples)})
    for sample in samples:
        features[f"subset:{sample.subset}"] += 1
        target_pixels: Counter[int] = Counter()
        for label, count in sample.counts.items():
            target_pixels[targets[label]] += count
            if label not in (0, 255):
                features[f"fine:{label}"] += 1
        crop, weed = bool(target_pixels[1]), bool(target_pixels[2])
        presence = {(False, False): "neither", (True, False): "crop_only",
                    (False, True): "weed_only", (True, True): "both"}
        features[f"presence:{presence[crop, weed]}"] += 1
        features["pixels:crop"] += target_pixels[1]
        features["pixels:weed"] += target_pixels[2]
        for parameter, code in sample.environment.items():
            features[f"environment:{parameter}:{code or 'missing'}"] += 1
    return features


def _allocate(
    groups: Mapping[str, list[InventorySample]], features: Mapping[str, Counter[str]], seed: int,
) -> dict[str, str]:
    """Place large groups first and choose the smallest increase in feature imbalance."""
    if len(groups) < len(SPLITS):
        raise ValueError("Fewer than three independent groups after session, site, and duplicate grouping")
    group_ids = sorted(groups)
    columns = sorted(set().union(*(values.keys() for values in features.values())))
    raw = np.array([[features[group][field] for field in columns] for group in group_ids], dtype=float)
    totals = raw.sum(axis=0)
    weights = {"size": 24, "subset": 5, "presence": 5, "pixels": 3, "environment": 3, "fine": 2}
    families = [name.split(":", 1)[0] for name in columns]
    family_sizes = Counter(families)
    scales = np.sqrt([weights[name] / family_sizes[name] for name in families])
    # Limit the influence of features represented in only a handful of images.
    denominator = np.array([max(total, 12) if family == "fine" else max(total, 1)
                            for total, family in zip(totals, families, strict=True)])
    matrix = raw / denominator * scales
    generator = np.random.default_rng(seed)
    ranks = generator.permutation(len(groups))
    order = sorted(range(len(group_ids)), key=lambda index: (-len(groups[group_ids[index]]), int(ranks[index])))
    fractions = np.array(FRACTIONS)[:, None]
    target = fractions * matrix.sum(axis=0)
    totals_by_split = np.zeros_like(target)
    assigned: dict[str, str] = {}
    filled = set()
    for remaining, index in zip(range(len(order), 0, -1), order, strict=True):
        vector = matrix[index]
        delta = np.sum((2 * (totals_by_split - target) * vector + vector**2) / fractions, axis=1)
        empty = set(range(len(SPLITS))) - filled
        eligible = sorted(empty) if remaining == len(empty) else range(len(SPLITS))
        split_index = min(eligible, key=lambda candidate: (float(delta[candidate]), candidate))
        totals_by_split[split_index] += vector
        assigned[group_ids[index]] = SPLITS[split_index]
        filled.add(split_index)
    return assigned


def validate_split_rows(rows: list[SplitRow] | tuple[SplitRow, ...], *, require_images: bool = True) -> None:
    """Reject repeated images and any crossing of session, supplied site, or component."""
    seen = set()
    allocations: dict[tuple[str, str], str] = {}
    for row in rows:
        if row.image_id in seen or not _valid_identity(row.image_id, row.session_id, row.subset):
            raise ValueError(f"Duplicate or invalid manifest sample: {row.image_id}")
        seen.add(row.image_id)
        if row.split not in SPLITS or not row.group_id:
            raise ValueError(f"Invalid split or group for {row.image_id}")
        for field in PATH_FIELDS:
            must_exist = field == "mask_path" or (field == "image_path" and require_images)
            _relative_path(getattr(row, field), row.image_id, required=must_exist)
        for field in ("session_id", "site_id", "group_id"):
            if value := getattr(row, field):
                prior = allocations.setdefault((field, value), row.split)
                if prior != row.split:
                    raise ValueError(f"Split leakage across {field} {value}: {prior} and {row.split}")
    if {row.split for row in rows} != set(SPLITS):
        raise ValueError("Manifest must contain nonempty train, val, and test splits")


def load_split_manifest(path: Path, *, require_frozen: bool = True) -> tuple[SplitRow, ...]:
    """Load a manifest and verify its recorded digest and split constraints."""
    path = Path(path)
    summary = _read_json(path.with_name(SUMMARY_NAME))
    status = summary.get("status")
    if summary.get("schema_version") != 1 or status not in {"frozen", "planning"}:
        raise ValueError(f"Unsupported split metadata for {path}")
    if require_frozen and status != "frozen":
        raise ValueError(f"Planning manifest cannot be used as a frozen split: {path}")
    if summary.get("split_manifest_sha256") != _digest(path):
        raise ValueError(f"Split manifest digest mismatch: {path}")
    fields = set(SplitRow.__dataclass_fields__)
    rows = tuple(SplitRow(**{field: row[field] for field in fields}) for row in _read_csv(path, fields))
    validate_split_rows(rows, require_images=status == "frozen")
    return rows


def _coverage(
    rows: list[SplitRow], features: Mapping[str, Counter[str]], allocations: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, int]]:
    totals: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    observed = Counter()
    for group, counts in features.items():
        totals[allocations[group]].update(counts)
        observed.update(name[5:] for name, count in counts.items() if name.startswith("fine:") and count)
    result = {}
    for split, target in zip(SPLITS, FRACTIONS, strict=True):
        items = [row for row in rows if row.split == split]
        counts = totals[split]
        coverage = {group: {name.split(":", 1)[1]: value for name, value in sorted(counts.items())
                            if name.startswith(group + ":")}
                    for group in ("subset", "presence", "pixels", "environment", "fine")}
        result[split] = {
            "target_fraction": target,
            "image_fraction": len(items) / len(rows),
            "images": len(items),
            "sessions": len({row.session_id for row in items}),
            "verified_sites": len({row.site_id for row in items if row.site_id}),
            "groups": len({row.group_id for row in items}),
            "coverage": coverage,
            "fine_ids_missing_with_three_or_more_independent_groups": sorted(
                int(label) for label, group_count in observed.items()
                if group_count >= len(SPLITS) and label not in coverage["fine"]
            ),
        }
    return result, dict(sorted(observed.items(), key=lambda pair: int(pair[0])))


def create_splits(
    inventory_dir: Path, output_dir: Path, targets: Mapping[int, int], *, mapping_version: str,
    mapping_fingerprint: str, planning: bool = False, seed: int = 42, image_hashes_path: Path | None = None,
    site_map_path: Path | None = None, confirmed_duplicates_path: Path | None = None,
) -> dict[str, Any]:
    """Freeze a paired release split or explicitly create a planning assignment."""
    inventory_path = Path(inventory_dir) / "inventory.csv"
    summary_path = Path(inventory_dir) / "inventory_summary.json"
    inventory_summary = _read_json(summary_path)
    output_dir = Path(output_dir).resolve()
    if output_dir.is_relative_to(Path(inventory_summary["dataset_root"]).resolve()):
        raise ValueError("Place split artifacts outside the raw dataset root")
    if set(targets) != SOURCE_IDS or not set(targets.values()) <= {0, 1, 2, 255}:
        raise ValueError("Expected a complete CropAndWeed source-to-project label mapping")
    if seed < 0:
        raise ValueError("Split seed must be nonnegative")
    manifest = inventory_summary.get("release_manifest") or {}
    fingerprint = manifest.get("release_fingerprint")
    if not planning and (inventory_summary.get("scope") != "release" or manifest.get("scope") != "full"
                         or not isinstance(fingerprint, str) or not SHA256.fullmatch(fingerprint)):
        raise ValueError("Freezing requires a full release-scope inventory with a recorded release fingerprint")
    if not planning and image_hashes_path is None:
        raise ValueError("Freezing requires a complete RGB SHA-256 CSV produced by the release audit")
    audit_hash = (inventory_summary.get("rgb_screen") or {}).get("image_fingerprints_sha256")
    if audit_hash and image_hashes_path is not None and _digest(image_hashes_path) != audit_hash:
        raise ValueError("RGB hashes do not match the CSV recorded by this inventory audit")
    samples = read_inventory(inventory_path, planning=planning)
    image_ids = {sample.image_id for sample in samples}
    session_ids = {sample.session_id for sample in samples}
    if inventory_summary.get("sample_records") != len(samples):
        raise ValueError("Inventory CSV and summary disagree on population size")
    if not planning:
        expected = inventory_summary.get("expected_release_counts") or {}
        if (inventory_summary.get("usable_semantic_pairs") != len(samples) or expected.get("images") != len(samples)
                or expected.get("sessions") != len(session_ids)):
            raise ValueError("Inventory is incomplete against the configured full release counts")
    sites = _read_sites(site_map_path, session_ids)
    hashes = _read_hashes(image_hashes_path, image_ids)
    pairs = _read_confirmed_pairs(confirmed_duplicates_path, image_ids)
    groups, duplicate_hashes, cross_session_hashes = _groups(samples, sites, hashes, pairs)
    features = {group: _features(items, targets) for group, items in groups.items()}
    allocations = _allocate(groups, features, seed)
    rows = [SplitRow(
        split=allocations[group], image_id=sample.image_id, session_id=sample.session_id,
        site_id=sites.get(sample.session_id, ""), group_id=group, subset=sample.subset, **sample.paths,
    ) for group, items in groups.items() for sample in items]
    rows.sort(key=lambda row: (SPLITS.index(row.split), row.image_id))
    validate_split_rows(rows, require_images=not planning)
    if {row.image_id for row in rows} != image_ids:
        raise ValueError("Split manifest does not cover the input inventory")
    split_coverage, fine_id_groups = _coverage(rows, features, allocations)
    csv_stream = io.StringIO(newline="")
    writer = csv.DictWriter(csv_stream, fieldnames=list(SplitRow.__dataclass_fields__), lineterminator="\n")
    writer.writeheader()
    writer.writerows(asdict(row) for row in rows)
    csv_bytes = csv_stream.getvalue().encode("utf-8")
    result = {
        "schema_version": 1,
        "status": "planning" if planning else "frozen",
        "version": output_dir.name,
        "seed": seed,
        "allocation": "largest-group-first, weighted squared deviation across data characteristics",
        "release_fingerprint": fingerprint,
        "inventory_scope": inventory_summary["scope"],
        "inventory_csv_sha256": _digest(inventory_path),
        "mapping_version": mapping_version,
        "mapping_fingerprint": mapping_fingerprint,
        "split_manifest_sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "grouping": {
            "independent_groups": len(groups),
            "largest_group_images": max(map(len, groups.values())),
            "site_map_sha256": _digest(site_map_path) if site_map_path else None,
            "sessions_with_verified_site": len(sites),
            "site_coverage_complete": len(sites) == len(session_ids),
            "image_hashes_csv_sha256": _digest(image_hashes_path) if image_hashes_path else None,
            "images_screened_for_byte_duplicates": len(hashes),
            "repeated_sha256_groups": duplicate_hashes,
            "cross_session_sha256_groups": cross_session_hashes,
            "confirmed_duplicates_csv_sha256": _digest(confirmed_duplicates_path) if confirmed_duplicates_path else None,
            "confirmed_duplicate_pairs": len(pairs),
        },
        "independent_groups_per_fine_id": fine_id_groups,
        "splits": split_coverage,
    }
    summary_bytes = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8")
    files = {MANIFEST_NAME: csv_bytes, SUMMARY_NAME: summary_bytes}
    if output_dir.exists():
        if output_dir.is_dir() and all((output_dir / name).is_file() and (output_dir / name).read_bytes() == payload
                                       for name, payload in files.items()):
            return result
        raise ValueError(f"Split version directory already exists with different contents: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent, prefix=".split-stage-") as staging_dir:
        stage = Path(staging_dir) / "manifest"
        stage.mkdir()
        for name, payload in files.items():
            (stage / name).write_bytes(payload)
        stage.rename(output_dir)
    return result
