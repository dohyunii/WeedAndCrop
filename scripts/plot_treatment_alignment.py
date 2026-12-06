"""Plot treatment coverage and crop exposure under simulated placement shifts."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


MODELS = {
    "e11": ("E11 crop protection", "#007a79", "o", 4),
    "e11-guard8": ("E11 crop protection", "#007a79", "o", 8),
    "official-control": ("Official-weight control", "#6753a3", "^", 8),
    "sampling": ("Small-weed sampling", "#9c581b", "s", 8),
    "combined": ("Skip + standard jitter", "#6753a3", "^", 8),
}
RADIUS = 12
SHIFTS = (0, 2, 4, 8)
PANELS = (
    ("contacts", "Spots touching crops", "Per 1,000 treatment spots", max),
    ("coverage", "Small weed regions reached", "Share of small regions", min),
    ("background", "Treatment on background", "Share of treated area", max),
)


def offsets(shift):
    if shift == 0:
        return {(0, 0)}
    return {(0, -shift), (0, shift), (-shift, 0), (shift, 0)}


def read_reports(paths):
    expected_offsets = set().union(*(offsets(shift) for shift in SHIFTS))
    common = None
    models = {}
    for model, path in paths.items():
        report = json.loads(path.read_text(encoding="utf-8"))
        provenance = tuple(report[k] for k in ("split_manifest_sha256", "image_count", "grid_step_px"))
        if report["split"] != "val" or common not in (None, provenance):
            raise ValueError("Reports must describe the same frozen validation split and center grid")
        common = provenance
        guard = MODELS[model][3]
        points = {}
        for row in report["settings"]:
            if (row["radius_px"], row["crop_guard_px"]) != (RADIUS, guard):
                continue
            key = row["offset_y_px"], row["offset_x_px"]
            if key in points:
                raise ValueError(f"Duplicate placement offset {key} in {path}")
            field_map = {
                "contacts": "crop_contacts_per_spot",
                "coverage": "small_weed_coverage",
                "background": "background_fraction_of_treated_area",
            }
            metrics = {name: row[field] for name, field in field_map.items()}
            if any(v is None or not math.isfinite(v) or not 0 <= v <= 1 for v in metrics.values()):
                raise ValueError(f"Expected finite fractions at placement offset {key} in {path}")
            if row["spots"] <= 0 or not math.isclose(
                metrics["contacts"], row["spots_touching_crop"] / row["spots"], abs_tol=1e-12
            ):
                raise ValueError(f"Crop-contact fraction disagrees with its counts at {key} in {path}")
            metrics["contacts"] *= 1000
            points[key] = metrics
        if points.keys() != expected_offsets:
            raise ValueError(f"Missing or unexpected placement offsets for radius {RADIUS} and guard {guard} in {path}")
        models[model] = points
    return models, common[1], common[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for model, (label, *_) in MODELS.items():
        parser.add_argument(f"--{model}", type=Path, help=f"{label} placement report")
    parser.add_argument("--output", type=Path, required=True, help="Output base path for PNG and PDF")
    args = parser.parse_args()
    paths = {model: getattr(args, model.replace("-", "_")) for model in MODELS if getattr(args, model.replace("-", "_")) is not None}
    if not paths:
        parser.error("Provide at least one placement report")
    data, image_count, grid_step = read_reports(paths)
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 5), sharex=True)
    for ax, (key, title, units, worse) in zip(axes, PANELS, strict=True):
        ax.set_title(title, loc="left", fontweight="bold", fontsize=12, pad=10)
        ax.set_ylabel(units, color="#475569")
        ax.set_xlabel("Placement shift (pixels)")
        ax.set_xticks(SHIFTS)
        ax.grid(axis="y", color="#dce2e9", linewidth=.75)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        if key != "contacts":
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        for model, points in data.items():
            label, color, marker, guard = MODELS[model]
            values = [[points[offset][key] for offset in offsets(shift)] for shift in SHIFTS]
            ax.fill_between(SHIFTS, list(map(min, values)), list(map(max, values)), color=color, alpha=.13)
            ax.plot(SHIFTS, list(map(worse, values)), color=color, marker=marker, markersize=4.8,
                    label=f"{label} ({guard} px margin)")
        ax.margins(x=.045, y=.12)
    fig.suptitle("Sensitivity to treatment placement error", x=.08, ha="left", y=.96,
                 fontsize=18, fontweight="bold")
    fig.text(.08, .89, f"{image_count:,} frozen validation images  ·  {RADIUS} px footprint radius  ·  "
             f"{grid_step} px center spacing", fontsize=10, color="#475569")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(.071, .094), ncol=len(handles),
               frameon=False, fontsize=9)
    fig.text(.08, .072, "Lines show the worst direction for each metric. Shading spans the four cardinal directions.",
             fontsize=9, color="#475569")
    fig.text(.08, .032, "Crop guards use planned centers. Coverage uses shifted footprints and requires at least half of each weed region.",
             fontsize=9, color="#475569")
    fig.subplots_adjust(left=.08, right=.98, top=.79, bottom=.25, wspace=.39)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        fig.savefig(args.output.with_suffix(ext), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
