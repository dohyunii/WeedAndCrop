"""Measure weed annotation detail under resizing and native crops using training data."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from src.data.analysis import SCALE_COLUMNS, _box_usable, _retention_rows, _scale_summary, _scale_views
from src.data.dataset import load_release_split, source_path
from src.data.inventory import read_boxes, read_mask
from src.data.label_mapping import load_label_mapping
from src.data.settings import PROJECT_ROOT, load_settings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="Frozen Phase 2 split manifest")
    parser.add_argument("--data-root", type=Path, help="Installed RGB release")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "phase2_training_detail")
    parser.add_argument("--mapping", type=Path, help="Mapping policy used by the frozen manifest")
    parser.add_argument("--samples", type=int, default=256, help="Number of training images; 0 uses all")
    parser.add_argument("--seed", type=int, default=42, help="Training-image sampling seed")
    args = parser.parse_args()
    if min(args.samples, args.seed) < 0:
        parser.error("Sample count and seed must be nonnegative")
    settings = load_settings()
    root = (args.data_root or settings.dataset_root).resolve()
    output = args.output_dir.resolve()
    if output.is_relative_to(root):
        parser.error("Keep analysis outputs outside the source dataset")

    try:
        mapping = load_label_mapping(args.mapping)
        training = load_release_split(root, args.manifest, "train", mapping)
        if 0 < args.samples < len(training):
            indices = np.random.default_rng(args.seed).choice(len(training), size=args.samples, replace=False)
            training = tuple(training[index] for index in sorted(indices))
        records = []
        for row in training:
            mask = read_mask(source_path(root, row.mask_path))
            height, width = mask.shape
            views = None
            for index, box in enumerate(read_boxes(source_path(root, row.boxes_path)), start=1):
                if mapping.targets[box.label_id] != 2 or not _box_usable(box, width, height):
                    continue
                same_label = mask[box.top:box.bottom, box.left:box.right] == box.label_id
                support = int(np.count_nonzero(same_label))
                if views is None:
                    views = _scale_views(mask, settings.patch_sizes)
                names = {"image_id": row.image_id, "subset": row.subset, "session_id": row.session_id,
                         "instance_row": index, "label_id": box.label_id}
                records.extend(_retention_rows(mask, box, support, views, names))

        table = pd.DataFrame.from_records(records, columns=SCALE_COLUMNS)
        output.mkdir(parents=True, exist_ok=True)
        table.to_csv(output / "scale_retention.csv", index=False)
        _scale_summary(table).to_csv(output / "scale_summary.csv", index=False)
        metadata = {
            "scope": "train", "manifest": str(args.manifest.resolve()), "mapping_fingerprint": mapping.fingerprint,
            "sample_seed": args.seed, "sample_ids": [row.image_id for row in training], "sizes": settings.patch_sizes,
            "method": "Same-raw-ID mask pixels inside each box, measured after whole resize and in centered native crops",
        }
        (output / "comparison.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Measured {len(training)} training images, outputs at {output}")
    except (OSError, ValueError, KeyError) as error:
        print(f"Preprocessing comparison failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
