"""Create versioned session-disjoint split manifests from the release inventory."""

import argparse
import csv
from pathlib import Path
import sys

from src.data.label_mapping import load_label_mapping
from src.data.settings import load_settings
from src.data.splits import create_splits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Dataset YAML settings")
    parser.add_argument("--inventory-dir", type=Path, help="Directory containing the verified inventory and summary")
    parser.add_argument("--output-dir", type=Path, required=True, help="New version directory for split artifacts")
    parser.add_argument("--mapping", type=Path, help="Versioned Phase 2 label-mapping YAML")
    parser.add_argument("--image-hashes", type=Path, help="Release RGB audit CSV with image_id and file_sha256")
    parser.add_argument("--site-map", type=Path, help="Verified CSV with session_id and site_id")
    parser.add_argument("--confirmed-duplicates", type=Path, help="Reviewed duplicate-pair CSV with image_id_a and image_id_b")
    parser.add_argument("--planning", action="store_true", help="Create a planning manifest for a subset or annotations-only inventory")
    parser.add_argument("--seed", type=int, default=42, help="Stable group-order seed")
    args = parser.parse_args()
    try:
        settings = load_settings(args.config)
        mapping = load_label_mapping(args.mapping)
        summary = create_splits(
            args.inventory_dir or settings.inventory_dir, args.output_dir, mapping.targets,
            mapping_version=mapping.version, mapping_fingerprint=mapping.fingerprint,
            planning=args.planning, seed=args.seed, image_hashes_path=args.image_hashes,
            site_map_path=args.site_map, confirmed_duplicates_path=args.confirmed_duplicates,
        )
    except (OSError, ValueError, KeyError, csv.Error) as error:
        print(f"Split creation failed: {error}", file=sys.stderr)
        return 1
    print(f"{summary['status'].capitalize()} split saved to {args.output_dir.resolve()}")
    for split, report in summary["splits"].items():
        print(f"{split}: {report['images']} images ({report['image_fraction']:.2%}), {report['sessions']} sessions")
    print(f"Grouped {summary['grouping']['cross_session_sha256_groups']} cross-session duplicate byte signatures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
