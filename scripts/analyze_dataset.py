"""Inventory and analyze official CropAndWeed files without altering source annotations."""

import argparse
from pathlib import Path
import sys

import matplotlib

from src.data.analysis import analyze_dataset
from src.data.inventory import verify_dataset
from src.data.settings import load_settings
from src.data.taxonomy import load_taxonomy


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Phase 1 YAML settings")
    parser.add_argument("--data-root", type=Path, help="Override the source dataset path")
    parser.add_argument("--output-dir", type=Path, help="Override the derived analysis directory")
    parser.add_argument("--scope", choices=("release", "subset", "annotations"), default="subset")
    parser.add_argument("--allow-other-image-sizes", action="store_true", help="Permit fixtures with aligned non-release dimensions")
    parser.add_argument("--synthetic", action="store_true", help="Mark measurements as synthetic fixtures")
    parser.add_argument("--no-figures", action="store_true", help="Save CSV and JSON outputs only")
    parser.add_argument("--num-examples", type=int, default=5, help="Maximum selected difficult-example figures")
    args = parser.parse_args()
    if args.synthetic and args.scope == "release":
        parser.error("Synthetic fixtures require subset or annotations scope")
    matplotlib.use("Agg")
    try:
        settings = load_settings(args.config)
        taxonomy = load_taxonomy(settings.taxonomy_path)
        inventory = verify_dataset(
            args.data_root or settings.dataset_root,
            expected_size=None if args.allow_other_image_sizes else settings.expected_size,
            scope=args.scope,
            expected_counts=settings.expected_counts,
        )
        output = (args.output_dir or settings.analysis_dir).resolve()
        provenance = "synthetic_fixture" if args.synthetic else f"official_{args.scope}"
        summary = analyze_dataset(
            inventory, taxonomy, output, patch_sizes=settings.patch_sizes,
            duplicate_hamming_threshold=settings.duplicate_hamming_threshold,
            figures=not args.no_figures, num_examples=args.num_examples, provenance=provenance,
        )
    except (OSError, ValueError) as error:
        print(f"Analysis failed: {error}", file=sys.stderr)
        return 2
    issue_counts = summary["inventory"]["issue_severities"]
    errors = issue_counts.get("error", 0)
    warnings = issue_counts.get("warning", 0)
    annotation_scope = args.scope == "annotations"
    usable = summary["usable_semantic_masks" if annotation_scope else "usable_semantic_images"]
    unit = "semantic masks" if annotation_scope else "image-mask pairs"
    print(f"{provenance}: {usable} usable {unit}, {errors} integrity errors, {warnings} warnings")
    print(f"Analysis saved to {output}")
    return int(bool(errors or not usable))


if __name__ == "__main__":
    raise SystemExit(main())
