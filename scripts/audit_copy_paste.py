"""Audit conservative weed Copy-Paste on a seeded cohort of frozen training images."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from src.data.copy_paste import CopyPasteRejected, CopyPasteResult, TrainingCopyPaste
from src.data.dataset import load_release_split, source_path
from src.data.label_mapping import load_label_mapping
from src.data.settings import PROJECT_ROOT, load_settings


def _gallery(results: list[CopyPasteResult], paths: dict[str, Path], output: Path) -> None:
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(len(results), 4, figsize=(10, 2.45 * len(results)), squeeze=False, layout="constrained")
    palette = np.zeros((256, 3), dtype=np.uint8)
    palette[[0, 1, 2, 255]] = [(51, 42, 35), (67, 162, 77), (203, 49, 59), (150, 150, 150)]
    for row, result in zip(axes, results, strict=True):
        h, w = result.donor.size
        top, left = result.origin
        src_y, src_x = result.donor.origin
        with Image.open(paths[result.donor.image_id]) as donor, Image.open(paths[result.recipient_id]) as before:
            panels = (
                donor.crop((src_x, src_y, src_x + w, src_y + h)),
                before.crop((left, top, left + w, top + h)),
                result.rgb[top:top + h, left:left + w],
                palette[result.mask[top:top + h, left:left + w]],
            )
            for axis, panel in zip(row, panels, strict=True):
                axis.imshow(panel, interpolation="nearest")
                axis.set_xticks([])
                axis.set_yticks([])
        row[0].set_ylabel(str(result.donor.pixels) + " pixels")
    for axis, title in zip(axes[0], ("Donor", "Recipient soil", "Composite", "Target labels"), strict=True):
        axis.set_title(title)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=load_settings().dataset_root)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data/splits/cropandweed-v1/split_manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/phase3_copy_paste")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--examples", type=int, default=6)
    args = parser.parse_args()
    if args.samples < 1 or not 0 <= args.examples <= 12 or args.seed < 0:
        parser.error("Use positive samples, zero to twelve examples, and a nonnegative seed")
    root, output = args.data_root.resolve(), args.output_dir.resolve()
    if output.is_relative_to(root):
        parser.error("Keep audit outputs outside the source dataset")

    matplotlib.use("Agg")
    mapping = load_label_mapping()
    experiment = TrainingCopyPaste(root, args.manifest, mapping)
    rng = np.random.default_rng(args.seed)
    train_ids = experiment.training_ids
    indices = rng.choice(len(train_ids), min(args.samples, len(train_ids)), replace=False)
    cohort = [train_ids[index] for index in sorted(indices)]
    candidate_pool = []
    donor_counts: Counter[str] = Counter()
    contexts = {image_id: experiment.context(image_id) for image_id in cohort}
    context_rows: dict[tuple[str, int, int, int], list[str]] = defaultdict(list)
    for image_id in cohort:
        context_rows[contexts[image_id]].append(image_id)
        report = experiment.inspect_donors(image_id)
        candidate_pool.extend(report.eligible)
        donor_counts.update(report.rejection_counts)

    composites = []
    placement_counts: Counter[str] = Counter()
    if args.examples:
        for donor_index in rng.permutation(len(candidate_pool))[:3 * args.examples]:
            candidate = candidate_pool[donor_index]
            possible = [view for view in context_rows[contexts[candidate.image_id]] if view != candidate.image_id]
            if not possible:
                placement_counts["no_matching_recipient_in_cohort"] += 1
                continue
            for index in rng.permutation(len(possible))[:3]:
                try:
                    result = experiment.paste(candidate.image_id, candidate.box_index, possible[index], rng=rng)
                except CopyPasteRejected as exc:
                    placement_counts[str(exc)] += 1
                else:
                    composites.append(result)
                    break
            if len(composites) == args.examples:
                break

    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "split": "train",
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "mapping_fingerprint": mapping.fingerprint,
        "seed": args.seed,
        "requested_samples": args.samples,
        "requested_examples": args.examples,
        "sample_ids": cohort,
        "policy": asdict(experiment.policy),
        "mapped_weed_boxes": len(candidate_pool) + sum(donor_counts.values()),
        "eligible_donors": len(candidate_pool),
        "donor_rejections": dict(donor_counts),
        "unsuccessful_recipient_attempts": dict(placement_counts),
        "gallery": "composite_gallery.png" if composites else None,
        "examples": [
            {"donor": asdict(item.donor), "recipient_id": item.recipient_id,
             "destination_origin": list(item.origin), "soil_rgb_delta": item.soil_rgb_delta}
            for item in composites
        ],
    }
    if composites:
        required = {image_id for item in composites for image_id in (item.donor.image_id, item.recipient_id)}
        rows = load_release_split(root, args.manifest, "train", mapping)
        paths = {row.image_id: source_path(root, row.image_path) for row in rows if row.image_id in required}
        _gallery(composites, paths, output / "composite_gallery.png")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{len(candidate_pool)}/{summary['mapped_weed_boxes']} eligible donor boxes and {len(composites)} example composites")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
