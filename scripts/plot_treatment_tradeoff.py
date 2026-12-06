"""Plot verified validation treatment simulations at a common crop-contact scale."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


MODELS = {
    "e11_protection": ("DINOv3 crop protection", "#007a79"),
    "dinov3_small_weed_v1": ("Small-weed sampling", "#9c581b"),
    "dinov3_detail_combined_v1": ("Skip + standard jitter", "#6753a3"),
}
RADIUS_MARKERS = {4: "o", 8: "s", 12: "^"}
GUARD_STYLES = {None: ("No guard", 1.0), 0: ("0 px", .75), 4: ("4 px", .48), 8: ("8 px", .23)}


def read_reports(directory):
    common = None
    data = []
    for model in MODELS:
        report = json.loads((directory / f"{model}_treatment_report.json").read_text(encoding="utf-8"))
        provenance = tuple(report[k] for k in ("split_manifest_sha256", "image_count", "grid_step_px"))
        if report["split"] != "val" or common not in (None, provenance):
            raise ValueError("Reports must cover the same validation images and grid")
        common = provenance
        settings = {(row["radius_px"], row["crop_guard_px"]): row for row in report["settings"]}
        if len(report["settings"]) != 12 or settings.keys() != {
            (radius, guard) for radius in RADIUS_MARKERS for guard in GUARD_STYLES
        }:
            raise ValueError(f"Unexpected settings for {model}")
        for (radius, guard), row in settings.items():
            data.append({
                "model": model, "radius": radius, "guard": guard,
                "contacts": 1000 * row["spots_touching_crop"] / row["spots"],
                "coverage": row["small_regions_reached"] / row["small_regions"],
                "background": row["background_pixels_treated"] / row["treated_pixels"],
            })
    return data, common[1]


def frontier(data):
    # Sort tied crop-contact rates by best coverage first.
    best = -1.0
    result = []
    for point in sorted(data, key=lambda p: (p["contacts"], -p["coverage"])):
        if point["coverage"] > best:
            result.append(point)
            best = point["coverage"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output base path for PNG and PDF")
    args = parser.parse_args()
    data, image_count = read_reports(args.reports)
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharex=True)
    for ax, key, title, limits in zip(
        axes, ("coverage", "background"), ("Small weed regions reached", "Treated area on background"),
        ((.15, .77), (.07, .39)), strict=True,
    ):
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Spots touching labeled crop per 1,000 treatments")
        ax.set_ylim(*limits)
        ax.set_xlim(1, 5.3)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(color="#e4e7eb", linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        for model, (_, color) in MODELS.items():
            for radius, marker in RADIUS_MARKERS.items():
                series = sorted((p for p in data if (p["model"], p["radius"]) == (model, radius)),
                                key=lambda p: p["contacts"])
                ax.plot([p["contacts"] for p in series], [p[key] for p in series], color=color, alpha=.28)
                for p in series:
                    alpha = GUARD_STYLES[p["guard"]][1]
                    ax.scatter(p["contacts"], p[key], marker=marker, s=58, color=color,
                               alpha=alpha, linewidth=.9, edgecolor=color, zorder=3)
    best = frontier(data)
    axes[0].step([p["contacts"] for p in best] + [axes[0].get_xlim()[1]],
                 [p["coverage"] for p in best] + [best[-1]["coverage"]], where="post",
                 color="#2d3440", linestyle="--", linewidth=1.15, zorder=2)
    model_handles = [Line2D([], [], marker="o", linestyle="none", color=color, label=label)
                     for label, color in MODELS.values()]
    frontier_handle = Line2D([], [], linestyle="--", color="#2d3440", label="Best coverage within budget")
    radius_handles = [Line2D([], [], marker=marker, linestyle="none", color="#394150", label=f"{radius} px")
                      for radius, marker in RADIUS_MARKERS.items()]
    guard_handles = [Line2D([], [], marker="o", linestyle="none", color="#394150", alpha=alpha, label=label)
                     for label, alpha in GUARD_STYLES.values()]
    fig.suptitle("Simulated weed treatment trade-offs", x=.073, ha="left", y=.97, fontsize=18, fontweight="bold")
    fig.text(.073, .908, f"{image_count:,} frozen validation images · 8 px center spacing · 36 tested settings",
             fontsize=10, color="#475569")
    legend_options = dict(loc="upper left", frameon=False, alignment="left",
                          borderaxespad=0, handletextpad=.45, columnspacing=1.35, fontsize=9)
    fig.legend(handles=model_handles, title="Model (color)", bbox_to_anchor=(.074, .240),
               ncol=3, **legend_options)
    fig.legend(handles=[frontier_handle], title="Dashed line (left panel)", bbox_to_anchor=(.675, .240),
               **legend_options)
    fig.legend(handles=radius_handles, title="Footprint radius (shape)", bbox_to_anchor=(.074, .143),
               ncol=3, **legend_options)
    fig.legend(handles=guard_handles, title="Crop guard (marker opacity)", bbox_to_anchor=(.675, .143),
               ncol=4, **legend_options)
    fig.add_artist(Line2D([.074, .975], [.262, .262], transform=fig.transFigure,
                          color="#e4e7eb", linewidth=.8))
    fig.subplots_adjust(left=.074, right=.975, top=.836, bottom=.35, wspace=.19)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        fig.savefig(args.output.with_suffix(ext), dpi=220)
    plt.close(fig)
    for p in best:
        print(p["model"], p["radius"], p["guard"], f'{p["contacts"]:.3f}', f'{p["coverage"]:.2%}')


if __name__ == "__main__":
    main()
