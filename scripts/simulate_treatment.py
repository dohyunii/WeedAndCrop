"""Simulate circular treatment spots on frozen validation prediction masks."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from src.data.dataset import load_release_split, source_path
from src.data.inventory import read_mask
from src.data.label_mapping import load_label_mapping
from src.data.settings import PROJECT_ROOT
from src.training.patches import file_sha256

RADII = (4, 8, 12)
GUARDS = (-1, 0, 4, 8)
GRID_STEP = 8
ALIGNMENT_OFFSETS = ((0, 0),) + tuple(
    (dy * step, dx * step)
    for step in (2, 4, 8)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))
)


def disk(radius):
    coords = np.arange(-radius, radius + 1)
    return (coords[:, None] ** 2 + coords ** 2 <= radius ** 2).astype(np.uint8)


def dilate(mask, kernel):
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def image_context(target, radii=RADII):
    crop = target == 1
    weed = target == 2
    labels, _ = ndimage.label(weed, structure=np.ones((3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel())
    small = (sizes >= 1) & (sizes <= 256)
    small[0] = False
    context = {}
    for radius in radii:
        kernel = disk(radius)
        valid = ~dilate(target == 255, kernel)
        valid[:radius] = valid[-radius:] = False
        valid[:, :radius] = valid[:, -radius:] = False
        context[radius] = (kernel, valid, dilate(crop, kernel))
    return crop, weed, labels, sizes, small, context


def candidate_centers(prediction):
    candidates = np.zeros(prediction.shape, dtype=bool)
    candidates[GRID_STEP // 2 :: GRID_STEP, GRID_STEP // 2 :: GRID_STEP] = True
    candidates &= prediction == 2
    return candidates


def simulate_image(prediction, target, context):
    crop, weed, labels, sizes, small, footprints = context
    candidates = candidate_centers(prediction)
    predicted_crop = prediction == 1
    for radius, (kernel, valid, crop_overlap) in footprints.items():
        proposed = candidates & valid
        for guard in GUARDS:
            spots = proposed if guard < 0 else proposed & ~dilate(predicted_crop, disk(radius + guard))
            treated = dilate(spots, kernel)
            hits = np.bincount(labels[treated & weed], minlength=len(sizes))
            yield (radius, guard), {
                "spots": int(spots.sum()),
                "spots_touching_crop": int(np.count_nonzero(spots & crop_overlap)),
                "crop_pixels_treated": int(np.count_nonzero(treated & crop)),
                "weed_pixels_treated": int(np.count_nonzero(treated & weed)),
                "background_pixels_treated": int(np.count_nonzero(treated & (target == 0))),
                "treated_pixels": int(treated.sum()),
                "small_regions_reached": int(np.count_nonzero(small & (2 * hits >= sizes))),
                "small_regions": int(small.sum()),
                "weed_pixels": int(weed.sum()),
            }


def shifted_slices(shape, dy, dx):
    def view(length, delta):
        start = max(0, delta)
        return slice(start, start + max(0, length - abs(delta)))

    source = tuple(view(length, -delta) for length, delta in zip(shape, (dy, dx), strict=True))
    destination = tuple(view(length, delta) for length, delta in zip(shape, (dy, dx), strict=True))
    return source, destination


def simulate_alignment(prediction, target, context, radius, guard):
    """Shift accepted centers after applying the crop guard at their intended positions."""
    crop, weed, labels, sizes, small, footprints = context
    kernel, valid, crop_overlap = footprints[radius]
    spots = candidate_centers(prediction) & valid
    if guard >= 0:
        spots &= ~dilate(prediction == 1, disk(radius + guard))
    centers_y, centers_x = np.where(spots)
    treated = dilate(spots, kernel)
    treated_count = int(treated.sum())
    height, width = target.shape
    small_count, weed_count = int(small.sum()), int(weed.sum())
    max_offset = max(max(abs(dy), abs(dx)) for dy, dx in ALIGNMENT_OFFSETS)
    if radius < max_offset:
        # Outside centers can still clip a crop pixel with the visible portion of a spot.
        crop_overlap = dilate(np.pad(crop, max_offset), kernel)
        crop_offset = max_offset
    else:
        crop_offset = 0
    for dy, dx in ALIGNMENT_OFFSETS:
        source, destination = shifted_slices(target.shape, dy, dx)
        visible = treated[source]
        covered = target[destination][visible]
        pixels = np.bincount(covered, minlength=256)
        hits = np.bincount(labels[destination][visible], minlength=len(sizes))
        y, x = centers_y + dy, centers_x + dx
        inside = (y >= 0) & (y < height) & (x >= 0) & (x < width)
        located = (y[inside], x[inside])
        yield (radius, guard, dy, dx), {
            "spots": len(centers_y),
            "spots_touching_crop": int(np.count_nonzero(crop_overlap[y + crop_offset, x + crop_offset])),
            "spots_with_unknown_coverage": len(centers_y) - int(np.count_nonzero(valid[located])),
            "crop_pixels_treated": int(pixels[1]),
            "weed_pixels_treated": int(pixels[2]),
            "background_pixels_treated": int(pixels[0]),
            "treated_pixels": int(pixels[:3].sum()),
            "ignored_pixels_treated": int(pixels[255]),
            "out_of_image_pixels_treated": treated_count - len(covered),
            "small_regions_reached": int(np.count_nonzero(small & (2 * hits >= sizes))),
            "small_regions": small_count,
            "weed_pixels": weed_count,
        }


def fraction(counts, num, den):
    return counts[num] / counts[den] if counts[den] else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True, help="Directory of full validation masks and report.json")
    parser.add_argument("--output", type=Path, required=True, help="New JSON output file")
    parser.add_argument("--alignment", type=int, nargs=2, metavar=("RADIUS", "GUARD"),
                        help="Sweep placement offsets for one footprint radius and crop guard in pixels")
    args = parser.parse_args()
    if args.alignment is not None and (args.alignment[0] not in RADII or args.alignment[1] not in GUARDS):
        parser.error("Use a tested radius (4, 8, or 12) and guard (-1, 0, 4, or 8) for alignment")
    root = args.data_root.resolve()
    if args.output.resolve().is_relative_to(root):
        parser.error("Write the report outside the raw dataset")
    if args.output.exists():
        parser.error("Choose a new output path")
    cv2.setNumThreads(2)
    manifest = PROJECT_ROOT / "data/splits/cropandweed-v1/split_manifest.csv"
    mapping = load_label_mapping()
    rows = load_release_split(root, manifest, "val", mapping)
    source = json.loads((args.masks / "report.json").read_text(encoding="utf-8"))
    if (source["split"] != "val" or source["split_manifest_sha256"] != file_sha256(manifest)
            or source["images"] != [row.image_id for row in rows]):
        raise ValueError("The prediction export must match the full frozen validation split")
    budgets = {}
    confusion = np.zeros((3, 3), dtype=np.int64)
    for index, row in enumerate(rows, 1):
        target = mapping.remap(read_mask(source_path(root, row.mask_path)))
        with Image.open(args.masks / f"{row.image_id}.png") as image:
            prediction = np.asarray(image)
        if prediction.shape != target.shape or not np.isin(prediction, (0, 1, 2)).all():
            raise ValueError(f"Invalid mask for {row.image_id}")
        valid = target != 255
        confusion += np.bincount(3 * target[valid].astype(np.int64) + prediction[valid], minlength=9).reshape(3, 3)
        if args.alignment is None:
            settings = simulate_image(prediction, target, image_context(target))
        else:
            radius, guard = args.alignment
            settings = simulate_alignment(prediction, target, image_context(target, (radius,)), radius, guard)
        for key, counts in settings:
            total = budgets.setdefault(key, dict.fromkeys(counts, 0))
            for field, value in counts.items():
                total[field] += value
        if index % 100 == 0:
            print(f"Simulated {index}/{len(rows)} images", flush=True)
    if confusion.tolist() != source["metrics"]["confusion_matrix"]:
        raise ValueError("Exported masks do not reproduce their reported confusion matrix")
    grid = []
    for (radius, guard, *offset), counts in budgets.items():
        placement = dict(zip(("offset_y_px", "offset_x_px"), offset, strict=True)) if offset else {}
        grid.append({
            "radius_px": radius, "crop_guard_px": None if guard < 0 else guard, **placement, **counts,
            "crop_contacts_per_spot": fraction(counts, "spots_touching_crop", "spots"),
            "weed_pixel_coverage": fraction(counts, "weed_pixels_treated", "weed_pixels"),
            "small_weed_coverage": fraction(counts, "small_regions_reached", "small_regions"),
            "background_fraction_of_treated_area": fraction(counts, "background_pixels_treated", "treated_pixels"),
        })
    report = {
        "split": "val", "image_count": len(rows), "checkpoint": source["checkpoint"], "epoch": source["epoch"],
        "run_fingerprint": source["run_fingerprint"], "split_manifest_sha256": source["split_manifest_sha256"],
        "grid_step_px": GRID_STEP, "settings": grid,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Simulated {len(rows)} validation images. Report at {args.output}")


if __name__ == "__main__":
    main()
