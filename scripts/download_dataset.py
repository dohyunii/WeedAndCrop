"""Plan or explicitly acquire the official CropAndWeed release."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import sys

from src.data.acquisition import (
    AcquisitionError,
    GIB,
    MANIFEST_NAME,
    cache_lock,
    confirm_installed_checksums,
    existing_release,
    fetch_source,
    install_release,
    load_checksums,
    plan_sources,
    storage_requirements,
)
from src.data.settings import load_settings


def _parse_reserve(value: str) -> int:
    try:
        gib = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a positive amount in GiB") from error
    if not math.isfinite(gib) or not 0 < gib < sys.maxsize / GIB:
        raise argparse.ArgumentTypeError("expected a positive, representable amount in GiB")
    return math.ceil(gib * GIB)


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="dataset YAML configuration")
    parser.add_argument("--data-root", type=Path, help="override the extracted data root")
    parser.add_argument("--archive-dir", type=Path, help="override the cache directory")
    parser.add_argument("--annotations-only", action="store_true", help="limit the plan or installation to the annotation TAR")
    parser.add_argument("--checksum-manifest", type=Path, help="JSON expected SHA-256 digests or a prior release manifest")
    parser.add_argument("--probe", action="store_true", help="refresh size estimates with HTTP HEAD requests")
    parser.add_argument("--range-mib", type=int, help="use bounded HTTP ranges for image TARs")
    parser.add_argument("--download-workers", type=int, default=1, help="fetch separate official files concurrently")
    parser.add_argument(
        "--required-space-gib", type=_parse_reserve,
        help="minimum free space to require on each destination volume in GiB",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--download", action="store_true", help="confirm download, caching and extraction")
    action.add_argument("--extract-only", action="store_true", help="install from already cached sources without network")
    args = parser.parse_args(argv)
    if args.probe and args.extract_only:
        parser.error("--probe requires network, while --extract-only is offline")
    if not 1 <= args.download_workers <= 4 or (args.range_mib is not None and args.range_mib <= 0):
        parser.error("Use 1 to 4 download workers and a positive range size")
    return args


def main(argv: list[str] | None = None) -> int:
    """Run a read-only plan by default, or execute an explicitly selected action."""
    args = _arguments(argv)
    try:
        settings = load_settings(args.config)
        default_root = settings.dataset_root
        if args.annotations_only:
            default_root = default_root.with_name("official_annotations")
        dataset_root = (args.data_root or default_root).resolve()
        archive_dir = (args.archive_dir or settings.archive_dir).resolve()
        if archive_dir.is_relative_to(dataset_root):
            raise AcquisitionError("The archive cache must be outside the extracted data root")
        checksums = load_checksums(args.checksum_manifest)
        if args.download or args.extract_only:
            if manifest := existing_release(dataset_root, annotations_only=args.annotations_only):
                confirm_installed_checksums(manifest, checksums)
                print(f"{manifest.get('scope', 'full')} scope already installed at {dataset_root}")
                print(f"Release fingerprint {manifest['release_fingerprint']}")
                return 0

        scope = "annotations-only" if args.annotations_only else "full"
        plan = plan_sources(archive_dir, probe=args.probe or args.download, annotations_only=args.annotations_only)
        print(f"Acquisition scope {scope}")
        print(f"Dataset root {dataset_root}")
        print(f"Archive cache {archive_dir}")
        for entry in plan:
            size = f"{entry.bytes:,} bytes" if entry.bytes is not None else "size unknown"
            print(f"  {entry.source.name}  {size}  ({entry.byte_basis})")
            print(f"    {entry.source.url}")
            if entry.partial_bytes:
                print(f"    {entry.partial_bytes:,} partial bytes in cache")
        volumes = storage_requirements(plan, archive_dir, dataset_root, args.required_space_gib)
        for location, required, available in volumes:
            estimate = "unknown" if required is None else f"{required / GIB:.2f} GiB"
            print(f"  {location}  {available / GIB:.2f} GiB free  /  {estimate} estimated required")

        if not (args.download or args.extract_only):
            print("Plan only. Use --download to confirm acquisition or --extract-only to use a populated cache.")
            return 0
        if args.extract_only and (missing := [entry.source.name for entry in plan if not entry.cached]):
            raise AcquisitionError(f"Missing cached sources in {archive_dir}: {', '.join(missing)}")
        for location, required, available in volumes:
            if required is None:
                raise AcquisitionError(f"Storage requirement is unknown for {location}; supply --required-space-gib")
            if available < required:
                raise AcquisitionError(f"Insufficient free space at {location}")

        with cache_lock(archive_dir):
            if args.download:
                def fetch(entry) -> None:
                    source = entry.source
                    if not (archive_dir / source.name).is_file():
                        print(f"Fetching {source.name}", flush=True)
                    range_bytes = None
                    if args.range_mib and source.name.startswith("cropandweed_images"):
                        range_bytes = args.range_mib * 1024**2
                    fetch_source(
                        source, archive_dir, source.pinned_sha256 or checksums.get(source.name), entry.bytes,
                        range_bytes=range_bytes,
                    )
                if args.download_workers == 1:
                    for entry in plan:
                        fetch(entry)
                else:
                    with ThreadPoolExecutor(max_workers=args.download_workers) as pool:
                        list(pool.map(fetch, plan))
            manifest = install_release(archive_dir, dataset_root, checksums, annotations_only=args.annotations_only)
        print(f"Acquisition manifest {dataset_root / MANIFEST_NAME}")
        print(f"Release fingerprint {manifest['release_fingerprint']}")
        return 0
    except (AcquisitionError, OSError, ValueError) as error:
        print(f"Acquisition failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
