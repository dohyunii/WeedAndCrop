"""Read and audit the original CropAndWeed release without changing source files."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image


SUBSETS = {"ave": "Application", "vwg": "Experimental"}
SAMPLE_NAME = re.compile(r"(ave|vwg)-(\d{4})-\d{4}", re.ASCII)
SOURCE_IDS = frozenset(range(100)) | {255}
PARAM_VALUES = {
    "moisture": (0, 1, 2),
    "soil": (0, 1, 2),
    "lighting": (0, 1),
    "separability": (0, 1, 2),
}


@dataclass(frozen=True)
class Box:
    left: int
    top: int
    right: int
    bottom: int
    label_id: int
    stem_x: int
    stem_y: int

    @property
    def area(self) -> int:
        """Geometric endpoint-difference area, a descriptive box proxy."""
        return (self.right - self.left) * (self.bottom - self.top)


@dataclass(frozen=True)
class Issue:
    severity: str
    code: str
    image_id: str | None
    path: str | None
    message: str


@dataclass
class SampleRecord:
    image_id: str
    subset: str
    session_id: str
    image_path: Path | None = None
    mask_path: Path | None = None
    boxes_path: Path | None = None
    params_path: Path | None = None
    width: int | None = None
    height: int | None = None
    image_format: str | None = None
    mask_format: str | None = None
    mask_width: int | None = None
    mask_height: int | None = None
    boxes: list[Box] | None = None
    params: dict[str, int] | None = None
    usable_mask: bool = False
    usable_semantic: bool = False
    annotation_counts: dict[int, int] | None = None
    file_sha256: str | None = None
    dhash64: str | None = None
    has_exif: bool | None = None
    has_gps_exif: bool | None = None


@dataclass
class Inventory:
    root: Path
    scope: str
    records: list[SampleRecord]
    issues: list[Issue]
    expected_counts: dict[str, Any] | None = None
    release_manifest: dict[str, Any] | None = None
    rgb_screen: dict[str, Any] | None = None

    def relative(self, path: Path | None) -> str | None:
        return None if path is None else path.relative_to(self.root).as_posix()

    def add_issue(
        self, code: str, message: str, *, path: Path | None = None,
        image_id: str | None = None, severity: str = "error",
    ) -> None:
        self.issues.append(Issue(severity, code, image_id, self.relative(path), message))

    def summary(self) -> dict[str, Any]:
        """Report observed files, usable records, and raw ID frequencies."""
        observed = _population(self.records)
        observed["subsets"] = {
            subset: _population([row for row in self.records if row.subset == subset])
            for subset in SUBSETS.values()
        }
        raw_pixels: Counter[int] = Counter()
        raw_boxes: Counter[int] = Counter()
        for row in self.records:
            raw_pixels.update(row.annotation_counts or {})
            raw_boxes.update(box.label_id for box in row.boxes or [])
        return {
            "dataset_root": str(self.root),
            "scope": self.scope,
            "observed": observed,
            "expected_release_counts": self.expected_counts,
            "release_manifest": self.release_manifest,
            "rgb_screen": self.rgb_screen,
            "sample_records": len(self.records),
            "usable_masks": sum(row.usable_mask for row in self.records),
            "usable_semantic_pairs": sum(row.usable_semantic for row in self.records),
            "decoded_image_dimensions": dict(Counter(
                f"{row.width}x{row.height}" for row in self.records if row.width is not None
            )),
            "decoded_image_formats": dict(Counter(
                row.image_format for row in self.records if row.image_format is not None
            )),
            "decoded_mask_formats": dict(Counter(
                row.mask_format for row in self.records if row.mask_format is not None
            )),
            "decoded_mask_dimensions": dict(Counter(
                f"{row.mask_width}x{row.mask_height}" for row in self.records if row.mask_width is not None
            )),
            "raw_mask_pixels_by_id": dict(sorted(raw_pixels.items())),
            "raw_box_counts_by_id": dict(sorted(raw_boxes.items())),
            "issue_severities": dict(Counter(issue.severity for issue in self.issues)),
            "issue_codes": dict(Counter(issue.code for issue in self.issues)),
        }

    def write(self, output_dir: Path) -> None:
        """Write the inventory, integrity issues, and machine-readable summary."""
        output_dir = Path(output_dir).resolve()
        if output_dir.is_relative_to(self.root):
            raise ValueError("Keep derived inventory files outside the source dataset root")
        output_dir.mkdir(parents=True, exist_ok=True)
        fields = [
            "image_id", "subset", "session_id", "image_path", "mask_path", "boxes_path",
            "params_path", "width", "height", "image_format", "mask_format", "usable_semantic",
            "mask_width", "mask_height", "usable_mask",
        ]
        with (output_dir / "inventory.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=[*fields, "box_count", *PARAM_VALUES, "raw_id_counts"])
            writer.writeheader()
            for row in self.records:
                entry = {key: getattr(row, key) for key in fields}
                for key in ("image_path", "mask_path", "boxes_path", "params_path"):
                    entry[key] = self.relative(entry[key])
                entry.update(row.params or {})
                entry["box_count"] = None if row.boxes is None else len(row.boxes)
                entry["raw_id_counts"] = json.dumps(row.annotation_counts, sort_keys=True)
                writer.writerow(entry)
        with (output_dir / "issues.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(Issue.__dataclass_fields__))
            writer.writeheader()
            writer.writerows(asdict(issue) for issue in self.issues)
        (output_dir / "inventory_summary.json").write_text(
            json.dumps(self.summary(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )


def _population(records: list[SampleRecord]) -> dict[str, int]:
    images = [row for row in records if row.image_path is not None]
    annotated = [row for row in records if any((row.mask_path, row.boxes_path, row.params_path))]
    return {
        "images": len(images),
        "sessions": len({row.session_id for row in images}),
        "annotation_samples": len(annotated),
        "annotation_sessions": len({row.session_id for row in annotated}),
        "instances": sum(len(row.boxes or []) for row in records),
        "mask_files": sum(row.mask_path is not None for row in records),
        "box_files": sum(row.boxes_path is not None for row in records),
        "params_files": sum(row.params_path is not None for row in records),
    }


def _validate_mask_format(mask: Image.Image) -> None:
    if mask.format != "PNG" or mask.mode != "L":
        raise ValueError(f"Expected a grayscale PNG, got {mask.format} mode {mask.mode}")


def read_mask(path: Path) -> NDArray[np.uint8]:
    """Decode an original 8-bit semantic PNG and retain every pixel ID."""
    with Image.open(path) as mask:
        _validate_mask_format(mask)
        return np.array(mask, dtype=np.uint8)


def image_dhash(image: Image.Image) -> str:
    """Compute the 64-bit grayscale difference hash used by the duplicate screen."""
    thumb = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return np.packbits((thumb[:, 1:] > thumb[:, :-1]).ravel()).tobytes().hex()


def read_boxes(path: Path) -> list[Box]:
    """Read headerless instance rows. An existing empty CSV contains zero boxes."""
    boxes = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        for fields in reader:
            if not fields:
                continue
            try:
                boxes.append(Box(*map(int, fields)))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Line {reader.line_num} must contain seven integers") from exc
    return boxes


def read_params(path: Path) -> dict[str, int]:
    """Read one row of documented environmental codes."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if reader.fieldnames != list(PARAM_VALUES):
            raise ValueError(f"Expected parameter header {','.join(PARAM_VALUES)}")
        rows = list(reader)
    if len(rows) != 1 or None in rows[0] or None in rows[0].values():
        raise ValueError("Expected one complete parameter row")
    values = {key: int(value) for key, value in rows[0].items()}
    for key, value in values.items():
        if value not in PARAM_VALUES[key]:
            raise ValueError(f"Unexpected {key} value {value}. Expected {PARAM_VALUES[key]}")
    return values


def _scan_files(inventory: Inventory, directory: Path, suffix: str) -> dict[str, Path]:
    if not directory.is_dir():
        inventory.add_issue("missing_directory", "Required source directory is missing", path=directory)
        return {}
    files = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() != suffix:
            continue
        if SAMPLE_NAME.fullmatch(path.stem) is None:
            inventory.add_issue("invalid_filename", "Expected ave/vwg-SSSS-IIII", path=path)
        elif path.stem in files:
            inventory.add_issue("duplicate_sample_file", "Multiple files for the same sample and stream", path=path,
                                image_id=path.stem)
        else:
            files[path.stem] = path
    return files


def _inspect_sample(root: Path, scope: str, row: SampleRecord, expected_size: tuple[int, int] | None,
                    fingerprint_rgb: bool) -> list[Issue]:
    issues: list[Issue] = []

    def issue(code: str, message: str, path: Path | None = None, *, severity: str = "error") -> None:
        relative = path.relative_to(root).as_posix() if path is not None else None
        issues.append(Issue(severity, code, row.image_id, relative, message))

    streams = ("mask", "boxes", "params") if scope == "annotations" else ("image", "mask", "boxes", "params")
    for stream in streams:
        if getattr(row, f"{stream}_path") is None:
            issue(f"missing_{stream}", f"No original {stream} file pairs with this sample")

    good_image = False
    if row.image_path is not None:
        try:
            with row.image_path.open("rb") as stream, Image.open(stream) as image:
                image.load()
                row.width, row.height = image.size
                row.image_format = image.format
                if image.format != "JPEG" or image.mode != "RGB":
                    issue("unexpected_image_format", f"Expected RGB JPEG, got {image.format} mode {image.mode}",
                          row.image_path)
                elif expected_size is not None and image.size != expected_size:
                    issue("unexpected_image_size", f"Found {image.size}. Expected {expected_size}", row.image_path)
                else:
                    if fingerprint_rgb:
                        row.dhash64 = image_dhash(image)
                        try:
                            exif = image.getexif()
                            row.has_exif, row.has_gps_exif = bool(exif), 34853 in exif
                        except (OSError, ValueError, SyntaxError) as exc:
                            issue("unreadable_exif", str(exc), row.image_path, severity="warning")
                        stream.seek(0)
                        row.file_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
                    good_image = True
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            issue("unreadable_image", str(exc), row.image_path)

    if row.mask_path is not None:
        try:
            with Image.open(row.mask_path) as mask:
                _validate_mask_format(mask)
                counts = mask.histogram()
                row.mask_format = "PNG"
                row.mask_width, row.mask_height = mask.size
            row.annotation_counts = {label: count for label, count in enumerate(counts) if count}
            unknown = row.annotation_counts.keys() - SOURCE_IDS
            if unknown:
                issue("unknown_mask_ids", f"Undocumented original IDs {sorted(unknown)}", row.mask_path)
            dimensions = row.mask_width, row.mask_height
            aligned = dimensions == (row.width, row.height)
            if row.width is not None and not aligned:
                issue("mask_size_mismatch", f"Image {(row.width, row.height)} and mask {dimensions}",
                      row.mask_path)
            elif row.width is None and expected_size is not None and dimensions != expected_size:
                issue("unexpected_mask_size", f"Found {dimensions}. Expected {expected_size}", row.mask_path)
            row.usable_mask = not unknown and (expected_size is None or dimensions == expected_size)
            row.usable_semantic = good_image and aligned and row.usable_mask
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            issue("invalid_mask", str(exc), row.mask_path)

    if row.boxes_path is not None:
        try:
            row.boxes = read_boxes(row.boxes_path)
            width, height = (row.width, row.height) if row.width is not None else (row.mask_width, row.mask_height)
            for index, box in enumerate(row.boxes, start=1):
                if box.label_id not in SOURCE_IDS - {0}:
                    issue("invalid_box_label", f"Box {index} has ID {box.label_id}", row.boxes_path)
                if width is not None and height is not None:
                    if not (0 <= box.left < box.right <= width and 0 <= box.top < box.bottom <= height):
                        issue("invalid_box_geometry", f"Box {index} has empty or out-of-bounds coordinates",
                              row.boxes_path)
                    if not (0 <= box.stem_x < width and 0 <= box.stem_y < height):
                        issue("out_of_frame_stem", f"Box {index} has stem outside the image",
                              row.boxes_path, severity="warning")
        except (OSError, ValueError, csv.Error) as exc:
            issue("invalid_boxes", str(exc), row.boxes_path)

    if row.params_path is not None:
        try:
            row.params = read_params(row.params_path)
        except (OSError, ValueError, csv.Error) as exc:
            issue("invalid_params", str(exc), row.params_path)
    return issues


def verify_dataset(
    root: Path, *, expected_size: tuple[int, int] | None = (1920, 1088),
    scope: str = "subset", expected_counts: dict[str, Any] | None = None, fingerprint_rgb: bool = False,
    workers: int = 1,
) -> Inventory:
    """Scan either raw TAR layout or the equivalent unmodified official setup layout."""
    if scope not in {"subset", "release", "annotations"}:
        raise ValueError("Scope must be subset, release, or annotations")
    if workers < 1:
        raise ValueError("Verification worker count must be positive")
    if scope != "subset" and expected_counts is None:
        from src.data.settings import load_settings

        expected_counts = load_settings().expected_counts
    root = Path(root).resolve()
    inventory = Inventory(root, scope, [], [], expected_counts if scope != "subset" else None)
    if not root.is_dir():
        inventory.add_issue("missing_dataset", "Dataset root is missing", path=root)
        return inventory

    manifest_path = root / ".cropandweed-release.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("Expected a JSON object")
            inventory.release_manifest = manifest
        except (OSError, ValueError) as exc:
            inventory.add_issue("invalid_release_manifest", str(exc), path=manifest_path)

    image_files = {} if scope == "annotations" else _scan_files(inventory, root / "images", ".jpg")
    mask_files = _scan_files(inventory, root / "labelIds" / "CropAndWeed", ".png")
    boxes_root = root / "bboxes"
    nested_boxes = boxes_root / "CropAndWeed"
    box_files = _scan_files(inventory, nested_boxes if nested_boxes.is_dir() else boxes_root, ".csv")
    if nested_boxes.is_dir() and any(boxes_root.glob("*.csv")):
        inventory.add_issue("mixed_box_layout", "Both raw and official-setup box layouts are present", path=boxes_root)
    params_files = _scan_files(inventory, root / "params", ".csv")
    sample_ids = image_files.keys() | mask_files.keys() | box_files.keys() | params_files.keys()
    if not sample_ids:
        inventory.add_issue("empty_dataset", "No original sample files found", path=root)
    for image_id in sorted(sample_ids):
        inventory.records.append(SampleRecord(
            image_id, SUBSETS[image_id[:3]], image_id[:8], image_files.get(image_id),
            mask_files.get(image_id), box_files.get(image_id), params_files.get(image_id),
        ))

    def inspect(row: SampleRecord) -> list[Issue]:
        return _inspect_sample(root, scope, row, expected_size, fingerprint_rgb)

    if workers == 1:
        for row in inventory.records:
            inventory.issues.extend(inspect(row))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for issues in pool.map(inspect, inventory.records):
                inventory.issues.extend(issues)

    session_params: dict[str, dict[str, int]] = {}
    for row in inventory.records:
        if row.params is not None and session_params.setdefault(row.session_id, row.params) != row.params:
            inventory.add_issue("session_param_disagreement", "Environmental codes vary within the session",
                                path=row.params_path, image_id=row.image_id, severity="warning")

    if scope != "subset" and expected_counts is not None:
        actual = inventory.summary()["observed"]
        for name, expected in [("total", expected_counts), *expected_counts.get("subsets", {}).items()]:
            measured = actual if name == "total" else actual["subsets"][name]
            fields = {"images": "images", "sessions": "sessions", "instances": "instances"}
            if scope == "annotations":
                fields.update(images="annotation_samples", sessions="annotation_sessions")
            for expected_field, observed_field in fields.items():
                if expected_field in expected and measured[observed_field] != expected[expected_field]:
                    inventory.add_issue(
                        "release_count_mismatch", f"{name} {observed_field}: observed {measured[observed_field]}, "
                        f"expected {expected[expected_field]}",
                    )
    return inventory
