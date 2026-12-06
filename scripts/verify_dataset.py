"""Audit original images and annotations and save the dataset inventory."""

import argparse
import hashlib
import sys
from pathlib import Path

from src.data.inventory import verify_dataset
from src.data.settings import load_settings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Phase 1 YAML settings")
    parser.add_argument("--data-root", type=Path, help="Override the source dataset root")
    parser.add_argument("--output-dir", type=Path, help="Override the inventory directory")
    parser.add_argument("--scope", choices=("release", "subset", "annotations"), default="release",
                        help="Full release, a paired subset, or the original annotation tree only")
    parser.add_argument("--allow-other-image-sizes", action="store_true", help="Permit aligned fixtures of other sizes")
    parser.add_argument("--screen-duplicates", action="store_true", help="Write RGB hashes and near-duplicate candidates")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent image and annotation readers")
    args = parser.parse_args()
    if args.screen_duplicates and args.scope == "annotations":
        parser.error("Duplicate screening requires RGB images")
    try:
        settings = load_settings(args.config)
        result = verify_dataset(
            args.data_root or settings.dataset_root, scope=args.scope, expected_counts=settings.expected_counts,
            expected_size=None if args.allow_other_image_sizes else settings.expected_size,
            fingerprint_rgb=args.screen_duplicates, workers=args.workers,
        )
        output = (args.output_dir or settings.inventory_dir).resolve()
        if args.screen_duplicates:
            import pandas as pd

            from src.data.analysis import duplicate_candidates

            fields = ["image_id", "session_id", "subset", "file_sha256", "dhash64", "has_exif", "has_gps_exif"]
            hashes = pd.DataFrame.from_records(
                ({field: getattr(row, field) for field in fields} for row in result.records if row.file_sha256),
                columns=fields,
            )
            if output.is_relative_to(result.root):
                raise ValueError("Keep derived inventory files outside the source dataset root")
            output.mkdir(parents=True, exist_ok=True)
            hashes_path = output / "image_fingerprints.csv"
            hashes.to_csv(hashes_path, index=False)
            candidates = duplicate_candidates(hashes, settings.duplicate_hamming_threshold)
            candidates.to_csv(output / "duplicate_candidates.csv", index=False)
            result.rgb_screen = {
                "image_fingerprints_sha256": hashlib.sha256(hashes_path.read_bytes()).hexdigest(),
                "images": len(hashes), "candidate_pairs": len(candidates),
                "cross_session_pairs": int(candidates["cross_session"].sum()),
                "byte_exact_pairs": int(candidates["byte_exact"].sum()),
                "images_with_exif": int(hashes["has_exif"].eq(True).sum()),
                "images_with_gps_exif": int(hashes["has_gps_exif"].eq(True).sum()),
                "dhash_hamming_threshold": settings.duplicate_hamming_threshold,
            }
            print(f"Screened {len(hashes)} RGB images and found {len(candidates)} duplicate candidates")
        result.write(output)
    except (OSError, ValueError) as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        return 2
    counts = result.summary()
    errors = counts["issue_severities"].get("error", 0)
    warnings = counts["issue_severities"].get("warning", 0)
    if args.scope == "annotations":
        print(f"{counts['observed']['annotation_samples']} annotation IDs, {errors} errors, {warnings} warnings")
    else:
        print(f"{counts['usable_semantic_pairs']} usable image-mask pairs, {errors} errors, {warnings} warnings")
    print(f"Inventory saved to {output.resolve()}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
