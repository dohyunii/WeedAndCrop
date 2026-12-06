"""Verify and summarize the three validation placement-error reports."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path, PurePosixPath


ARMS = (
    ("protection", "E11 crop protection", "dinov3_crop_protection_v1", 5, 4, "e11_protection"),
    ("small_weed", "Small-weed sampling", "dinov3_small_weed_v1", 8, 8, "dinov3_small_weed_v1"),
    ("combined", "Skip + standard jitter", "dinov3_detail_combined_v1", 9, 8, "dinov3_detail_combined_v1"),
)
RADIUS = 12
DISTANCES = (0, 2, 4, 8)
OFFSETS = {(0, 0)} | {
    offset
    for distance in DISTANCES[1:]
    for offset in ((-distance, 0), (distance, 0), (0, -distance), (0, distance))
}
RATES = {
    "crop_contacts_per_spot": ("spots_touching_crop", "spots"),
    "weed_pixel_coverage": ("weed_pixels_treated", "weed_pixels"),
    "small_weed_coverage": ("small_regions_reached", "small_regions"),
    "background_fraction_of_treated_area": ("background_pixels_treated", "treated_pixels"),
}
COUNT_FIELDS = {
    "crop_pixels_treated", "spots_touching_crop", "spots", "weed_pixels_treated", "weed_pixels",
    "small_regions_reached", "small_regions", "background_pixels_treated", "treated_pixels",
}
ALIGNMENT_COUNTS = {"ignored_pixels_treated", "out_of_image_pixels_treated", "spots_with_unknown_coverage"}
PROVENANCE_FIELDS = ("split", "split_manifest_sha256", "image_count", "grid_step_px")


def verify_counts(row):
    count_fields = COUNT_FIELDS | ALIGNMENT_COUNTS
    if any(type(row[key]) is not int or row[key] < 0 for key in count_fields):
        raise ValueError("Expected nonnegative integer counts")
    pixel_total = sum(row[key] for key in ("crop_pixels_treated", "weed_pixels_treated", "background_pixels_treated"))
    if pixel_total != row["treated_pixels"] or row["spots_with_unknown_coverage"] > row["spots"]:
        raise ValueError("Invalid known treated area or unknown-coverage spot count")
    for metric, (numerator, denominator) in RATES.items():
        num, den = row[numerator], row[denominator]
        value = row[metric]
        if num > den or (den == 0 and value is not None) or (
            den > 0 and (value is None or not math.isclose(value, num / den, abs_tol=1e-12))
        ):
            raise ValueError(f"Inconsistent count or rate for {metric}")


def selected_rows(report, guard):
    rows = {}
    for row in report["settings"]:
        if (row["radius_px"], row["crop_guard_px"]) != (RADIUS, guard):
            continue
        offset = (row["offset_y_px"], row["offset_x_px"])
        if any(type(coordinate) is not int for coordinate in offset) or offset in rows:
            raise ValueError(f"Invalid or duplicate offset {offset}")
        verify_counts(row)
        if row["spots"] == 0 or row["small_regions"] == 0:
            raise ValueError("A selected setting has no spots or small regions to compare")
        rows[offset] = row
    if rows.keys() != OFFSETS:
        raise ValueError(f"Expected all 13 offsets for radius {RADIUS} px and guard {guard} px")
    nominal = rows[(0, 0)]
    if any(nominal[field] for field in ALIGNMENT_COUNTS):
        raise ValueError("Nominal footprints must stay on labeled image pixels")
    for row in rows.values():
        area = sum(row[field] for field in ("treated_pixels", "ignored_pixels_treated", "out_of_image_pixels_treated"))
        if row["spots"] != nominal["spots"] or area != nominal["treated_pixels"]:
            raise ValueError("Shifting must preserve the number of spots and the total footprint union area")
    return rows


def compare_reports(reports, references=None):
    common = None
    fingerprints = set()
    denominators = None
    result = {}
    for key, name, run, epoch, guard, _ in ARMS:
        report = reports[key]
        checkpoint = PurePosixPath(report["checkpoint"].replace("\\", "/"))
        if checkpoint.parts[-2:] != (run, "best.pt") or report["epoch"] != epoch:
            raise ValueError(f"Unexpected checkpoint for {name}")
        provenance = tuple(report[field] for field in PROVENANCE_FIELDS)
        if report["split"] != "val" or common not in (None, provenance):
            raise ValueError("Reports must cover the same validation split, image count, and grid")
        common = provenance
        fingerprint = report["run_fingerprint"]
        if not fingerprint or fingerprint in fingerprints:
            raise ValueError(f"Missing or duplicate run fingerprint for {name}")
        fingerprints.add(fingerprint)
        rows = selected_rows(report, guard)
        for row in rows.values():
            pair = row["small_regions"], row["weed_pixels"]
            if denominators not in (None, pair):
                raise ValueError("Small-region and weed-pixel denominators must match across settings and models")
            denominators = pair
        if references is not None:
            ref = references[key]
            for field in (*PROVENANCE_FIELDS, "checkpoint", "epoch", "run_fingerprint"):
                if ref[field] != report[field]:
                    raise ValueError(f"Alignment report differs from the reference {field} for {name}")
            reference = [row for row in ref["settings"] if (row["radius_px"], row["crop_guard_px"]) == (RADIUS, guard)]
            if len(reference) != 1 or any(rows[(0, 0)][field] != reference[0][field] for field in COUNT_FIELDS):
                raise ValueError(f"Zero-offset counts differ from the reference for {name}")
        result[key] = rows
    return result


def summarize_ranges(rows):
    for distance in DISTANCES:
        directed = {offset: row for offset, row in rows.items() if max(map(abs, offset)) == distance}
        contacts = {offset: row["crop_contacts_per_spot"] * 1000 for offset, row in directed.items()}
        coverage = {offset: row["small_weed_coverage"] * 100 for offset, row in directed.items()}
        worst_contact = max(sorted(contacts), key=contacts.__getitem__)
        worst_coverage = min(sorted(coverage), key=coverage.__getitem__)
        yield distance, (min(contacts.values()), contacts[worst_contact]), (
            coverage[worst_coverage], max(coverage.values())
        ), worst_contact, worst_coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, name, *_ in ARMS:
        parser.add_argument(f"--{key.replace('_', '-')}", type=Path, required=True, help=f"{name} alignment JSON")
    parser.add_argument("--reference-dir", type=Path, help="Verify the zero-offset counts against the prior reports")
    args = parser.parse_args()
    reports = {key: json.loads(getattr(args, key).read_text(encoding="utf-8")) for key, *_ in ARMS}
    references = None
    if args.reference_dir:
        references = {
            key: json.loads((args.reference_dir / f"{stem}_treatment_report.json").read_text(encoding="utf-8"))
            for key, *_, stem in ARMS
        }
    results = compare_reports(reports, references)
    print("Directional ranges and worst offsets (dy, dx)")
    print("Model / shift | Crop contacts per 1,000 spots | Small weed regions reached | Worst offsets, contacts / coverage")
    for key, name, *_ in ARMS:
        for distance, contacts, coverage, worst_contact, worst_coverage in summarize_ranges(results[key]):
            print(f"{name} / {distance} px | {contacts[0]:.3f} to {contacts[1]:.3f} | "
                  f"{coverage[0]:.2f}% to {coverage[1]:.2f}% | {worst_contact} / {worst_coverage}")


if __name__ == "__main__":
    main()
