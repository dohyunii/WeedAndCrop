"""Descriptive Phase 1 analysis of original CropAndWeed annotations."""

from __future__ import annotations

import hashlib
import json
import warnings
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image

from src.data.inventory import Box, Inventory, SampleRecord, image_dhash, read_mask
from src.data.taxonomy import Taxonomy


GROUPS = ("background", "crop", "weed", "ignore", "unknown")
COLORS = {
    "background": "#302623",
    "crop": "#298352",
    "weed": "#C33C35",
    "ignore": "#969696",
    "unknown": "#8A68AB",
}
CONTEXT_CODES = {
    "lighting": {0: "Sunny", 1: "Diffuse"},
    "moisture": {0: "Dry", 1: "Medium", 2: "Wet"},
    "soil": {0: "Fine", 1: "Medium", 2: "Coarse"},
    "separability": {0: "Easy", 1: "Medium", 2: "Hard"},
}
SMALL_SUPPORT_REFERENCE = 256
IMAGE_COLUMNS = [
    "image_id", "subset", "session_id", "image_path", "mask_path", "boxes_path",
    "params_path", "image_format", "mask_format", "width", "height", "mask_width", "mask_height",
    "semantic_usable", "mask_usable_for_analysis",
    "image_readable", "boxes_parsed", "params_parsed", "brightness_mean_0_255",
    "brightness_std_0_255", "file_sha256", "dhash64", "vegetation_annotation_present",
    "crop_weed_presence", "crop_weed_dominance", "bbox_rows", "crop_bbox_rows",
    "weed_bbox_rows", "ignore_bbox_rows", "unknown_bbox_rows", "min_weed_support_pixels",
    *CONTEXT_CODES, *[f"{group}_pixels" for group in GROUPS],
]
PIXEL_COLUMNS = ["image_id", "subset", "session_id", "label_id", "group", "pixels", "mask_usable_for_analysis"]
BOX_COLUMNS = [
    "image_id", "subset", "session_id", "instance_row", "label_id", "group", "left",
    "top", "right", "bottom", "stem_x", "stem_y", "bbox_width", "bbox_height",
    "bbox_area", "geometry_usable", "same_label_support_pixels", "overlaps_same_label_box",
]
SCALE_COLUMNS = [
    "image_id", "subset", "session_id", "instance_row", "label_id", "patch_side",
    "native_support_pixels", "resized_width", "resized_height", "resized_support_pixels",
    "resize_support_fraction_of_area_expectation", "native_patch_left", "native_patch_top",
    "native_patch_support_pixels", "native_patch_support_fraction", "native_patch_box_fraction",
]
DUPLICATE_COLUMNS = [
    "image_id_a", "image_id_b", "session_id_a", "session_id_b", "subset_a", "subset_b",
    "cross_session", "cross_subset", "byte_exact", "dhash_distance", "candidate_type",
]


def _rgb_and_fingerprints(path: Path) -> dict:
    """Read native grayscale intensity and a 64-bit horizontal difference hash."""
    with Image.open(path) as image:
        grayscale = image.convert("L")
        pixels = np.asarray(grayscale, dtype=np.uint8)
        dhash = image_dhash(grayscale)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "brightness_mean_0_255": float(pixels.mean()),
        "brightness_std_0_255": float(pixels.std()),
        "file_sha256": digest,
        "dhash64": dhash,
    }


def _boundaries_overlap(a: Box, b: Box) -> bool:
    return max(a.left, b.left) < min(a.right, b.right) and max(a.top, b.top) < min(a.bottom, b.bottom)


def _box_usable(box: Box, width: int | None, height: int | None) -> bool:
    return width is not None and height is not None and (
        0 <= box.left < box.right <= width and 0 <= box.top < box.bottom <= height
    )


def _scale_views(mask: np.ndarray, patch_sizes: tuple[int, ...]) -> dict:
    """Return nearest-neighbor whole-image masks and source coordinates at each scale."""
    height, width = mask.shape
    views = {}
    for side in patch_sizes:
        ratio = min(side / width, side / height)
        out_w, out_h = max(1, round(width * ratio)), max(1, round(height * ratio))
        xs = (2 * np.arange(out_w, dtype=np.int64) + 1) * width // (2 * out_w)
        ys = (2 * np.arange(out_h, dtype=np.int64) + 1) * height // (2 * out_h)
        views[side] = (mask[np.ix_(ys, xs)], xs, ys)
    return views


def _retention_rows(
    mask: np.ndarray, box: Box, support: int, views: dict, identifiers: dict
) -> Iterable[dict]:
    """Measure same-ID support around a box at native and resized resolutions."""
    height, width = mask.shape
    for side, (resized, xs, ys) in views.items():
        x0, x1 = np.searchsorted(xs, (box.left, box.right))
        y0, y1 = np.searchsorted(ys, (box.top, box.bottom))
        resized_support = int(np.count_nonzero(resized[y0:y1, x0:x1] == box.label_id))
        expected = support * (len(xs) / width) * (len(ys) / height)
        patch_left = min(max((box.left + box.right - side) // 2, 0), max(width - side, 0))
        patch_top = min(max((box.top + box.bottom - side) // 2, 0), max(height - side, 0))
        left, top = max(box.left, patch_left), max(box.top, patch_top)
        right, bottom = min(box.right, patch_left + side), min(box.bottom, patch_top + side)
        patch_pixels = int(np.count_nonzero(mask[top:bottom, left:right] == box.label_id))
        box_pixels = (box.right - box.left) * (box.bottom - box.top)
        yield {
            **identifiers,
            "patch_side": side,
            "native_support_pixels": support,
            "resized_width": len(xs),
            "resized_height": len(ys),
            "resized_support_pixels": resized_support,
            "resize_support_fraction_of_area_expectation": resized_support / expected if expected else None,
            "native_patch_left": patch_left,
            "native_patch_top": patch_top,
            "native_patch_support_pixels": patch_pixels,
            "native_patch_support_fraction": patch_pixels / support if support else None,
            "native_patch_box_fraction": (right - left) * (bottom - top) / box_pixels,
        }


def _sample_rows(
    sample: SampleRecord, root: Path, taxonomy: Taxonomy, patch_sizes: tuple[int, ...],
    *, annotations_only: bool,
) -> tuple[dict, list[dict], list[dict], list[dict]]:
    identifiers = {name: getattr(sample, name) for name in ("image_id", "subset", "session_id")}
    mask_usable = sample.usable_mask if annotations_only else sample.usable_semantic
    width = sample.mask_width if annotations_only else sample.width
    height = sample.mask_height if annotations_only else sample.height
    image_row = {
        **identifiers,
        **{
            name: path.relative_to(root).as_posix() if (path := getattr(sample, name)) else None
            for name in ("image_path", "mask_path", "boxes_path", "params_path")
        },
        **{name: getattr(sample, name) for name in ("width", "height", "mask_width", "mask_height", "image_format", "mask_format")},
        "semantic_usable": sample.usable_semantic,
        "mask_usable_for_analysis": mask_usable,
        "image_readable": False,
        "boxes_parsed": sample.boxes is not None,
        "params_parsed": sample.params is not None,
        **(sample.params or {}),
    }
    if sample.image_path is not None and sample.width is not None:
        try:
            image_row.update(_rgb_and_fingerprints(sample.image_path))
            image_row["image_readable"] = True
        except (OSError, ValueError) as error:
            warnings.warn(f"Could not read RGB pixels for {sample.image_id}: {error}", stacklevel=2)

    mask = read_mask(sample.mask_path) if mask_usable and sample.mask_path else None
    counts = sample.annotation_counts
    if counts is None and mask is not None:
        counts = {index: int(count) for index, count in enumerate(np.bincount(mask.ravel())) if count}
    pixel_rows = []
    groups = dict.fromkeys(GROUPS, 0)
    for label_id, count in (counts or {}).items():
        group = taxonomy.group(label_id)
        groups[group] += count
        pixel_rows.append({
            **identifiers, "label_id": label_id, "group": group, "pixels": count,
            "mask_usable_for_analysis": mask_usable,
        })
    if mask is not None:
        crop, weed = groups["crop"], groups["weed"]
        presence = ("Both present" if crop else "Weed only") if weed else ("Crop only" if crop else "Neither")
        dominance = "Weed" if weed > crop else "Crop" if crop > weed else "Equal" if weed else "Neither"
        image_row.update({f"{group}_pixels": count for group, count in groups.items()})
        image_row.update(
            vegetation_annotation_present=bool(sum(groups.values()) - groups["background"]),
            crop_weed_presence=presence,
            crop_weed_dominance=dominance,
        )

    boxes = []
    retention = []
    if sample.boxes is not None:
        image_row.update(bbox_rows=len(sample.boxes))
        usable = [_box_usable(box, width, height) for box in sample.boxes]
        overlaps = set()
        by_label = defaultdict(list)
        for index, box in enumerate(sample.boxes):
            if usable[index]:
                by_label[box.label_id].append((index, box))
        for pairs in by_label.values():
            for (index_a, box_a), (index_b, box_b) in combinations(pairs, 2):
                if _boundaries_overlap(box_a, box_b):
                    overlaps.update((index_a, index_b))
        group_counts = dict.fromkeys(GROUPS, 0)
        positive_weed_supports = []
        views = None
        for index, box in enumerate(sample.boxes):
            group = taxonomy.group(box.label_id)
            group_counts[group] += 1
            box_width, box_height = box.right - box.left, box.bottom - box.top
            support = None
            if mask is not None and usable[index]:
                support = int(np.count_nonzero(mask[box.top:box.bottom, box.left:box.right] == box.label_id))
            per_box = {**identifiers, "instance_row": index + 1, "label_id": box.label_id}
            boxes.append({
                **per_box, "group": group, "left": box.left, "top": box.top, "right": box.right,
                "bottom": box.bottom, "stem_x": box.stem_x, "stem_y": box.stem_y,
                "bbox_width": box_width, "bbox_height": box_height,
                "bbox_area": box_width * box_height if usable[index] else None,
                "geometry_usable": usable[index], "same_label_support_pixels": support,
                "overlaps_same_label_box": index in overlaps,
            })
            if group == "weed" and support is not None:
                if support > 0:
                    positive_weed_supports.append(support)
                if views is None:
                    views = _scale_views(mask, patch_sizes)
                retention.extend(_retention_rows(mask, box, support, views, per_box))
        image_row.update({f"{group}_bbox_rows": count for group, count in group_counts.items() if group != "background"})
        image_row["min_weed_support_pixels"] = min(positive_weed_supports, default=None)
    return image_row, pixel_rows, boxes, retention


def duplicate_candidates(images: pd.DataFrame, threshold: int) -> pd.DataFrame:
    """Find byte-identical files and all dHash candidates within a Hamming radius."""
    if not 0 <= threshold <= 6:
        raise ValueError("Duplicate dHash Hamming threshold must be between 0 and 6")
    parts = threshold + 1
    bounds = [(64 * i // parts, 64 * (i + 1) // parts) for i in range(parts)]
    bands = [defaultdict(list) for _ in bounds]
    digests = defaultdict(list)
    rows = []
    seen = []
    for row in images.dropna(subset=["dhash64", "file_sha256"]).itertuples(index=False):
        value = int(row.dhash64, 16)
        # At most threshold bits differ, so at least one of threshold + 1 bands must match.
        matching = set(digests[row.file_sha256])
        for band, (start, end) in zip(bands, bounds, strict=True):
            key = (value >> start) & ((1 << (end - start)) - 1)
            matching.update(band[key])
            band[key].append(len(seen))
        for index in sorted(matching):
            other, previous_value = seen[index]
            exact = other.file_sha256 == row.file_sha256
            distance = (value ^ previous_value).bit_count()
            if exact or distance <= threshold:
                rows.append({
                    "image_id_a": other.image_id, "image_id_b": row.image_id,
                    "session_id_a": other.session_id, "session_id_b": row.session_id,
                    "subset_a": other.subset, "subset_b": row.subset,
                    "cross_session": other.session_id != row.session_id,
                    "cross_subset": other.subset != row.subset,
                    "byte_exact": exact, "dhash_distance": distance,
                    "candidate_type": "exact_file" if exact else "review_visual_similarity",
                })
        digests[row.file_sha256].append(len(seen))
        seen.append((row, value))
    return pd.DataFrame(rows, columns=DUPLICATE_COLUMNS)


def _label_frequencies(pixel_rows: pd.DataFrame, boxes: pd.DataFrame, taxonomy: Taxonomy) -> pd.DataFrame:
    valid = pixel_rows[pixel_rows["mask_usable_for_analysis"].eq(True)]
    pixel_counts = valid.groupby("label_id")["pixels"].sum().to_dict()
    decoded_counts = pixel_rows.groupby("label_id")["pixels"].sum().to_dict()
    image_counts = valid.groupby("label_id")["image_id"].nunique().to_dict()
    box_counts = boxes.groupby("label_id").size().to_dict()
    box_image_counts = boxes.groupby("label_id")["image_id"].nunique().to_dict()
    total = sum(pixel_counts.values())
    return pd.DataFrame([
        {
            "label_id": label_id,
            "source_label": taxonomy.labels.get(label_id),
            "group": taxonomy.group(label_id),
            "pixels_in_decoded_masks": decoded_counts.get(label_id, 0),
            "pixels_in_usable_masks": pixel_counts.get(label_id, 0),
            "fraction_of_pixels_in_usable_masks": pixel_counts.get(label_id, 0) / total if total else None,
            "usable_masks_with_label": image_counts.get(label_id, 0),
            "bbox_rows": box_counts.get(label_id, 0),
            "images_with_bbox": box_image_counts.get(label_id, 0),
        }
        for label_id in sorted(set(taxonomy.labels) | decoded_counts.keys() | box_counts.keys())
    ])


def _session_summary(images: pd.DataFrame) -> pd.DataFrame:
    """Keep prefixed session IDs alongside their coverage and environmental modes."""
    rows = []
    for (subset, session_id), group in images.groupby(["subset", "session_id"], dropna=False):
        row = {
            "subset": subset,
            "session_id": session_id,
            "image_entries": len(group),
            "readable_rgb_images": int(group["image_readable"].sum()),
            "usable_semantic_images": int(group["semantic_usable"].sum()),
            "usable_semantic_masks": int(group["mask_usable_for_analysis"].sum()),
            "images_with_mapped_weeds": int(group["weed_pixels"].gt(0).sum()),
            "images_with_mapped_crops": int(group["crop_pixels"].gt(0).sum()),
            "brightness_mean_0_255": group["brightness_mean_0_255"].mean(),
        }
        for field in CONTEXT_CODES:
            observed = group[field].dropna().unique()
            row[field] = int(observed[0]) if len(observed) == 1 else None
            row[f"{field}_mixed"] = len(observed) > 1
        rows.append(row)
    columns = [
        "subset", "session_id", "image_entries", "readable_rgb_images", "usable_semantic_images", "usable_semantic_masks",
        "images_with_mapped_weeds", "images_with_mapped_crops", "brightness_mean_0_255",
        *[column for field in CONTEXT_CODES for column in (field, f"{field}_mixed")],
    ]
    return pd.DataFrame(rows, columns=columns)


def _context_distribution(images: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subset, group in images.groupby("subset", dropna=False):
        for field, codes in CONTEXT_CODES.items():
            for code, label in [*codes.items(), (None, "Missing or unusable")]:
                selected = group[group[field].eq(code) if code is not None else group[field].isna()]
                rows.append({
                    "subset": subset, "field": field, "code": code, "label": label,
                    "images": len(selected), "sessions": selected["session_id"].nunique(),
                })
    return pd.DataFrame(rows, columns=["subset", "field", "code", "label", "images", "sessions"])


def _scale_summary(retention: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "patch_side", "population", "weed_boxes_with_support", "resize_missing", "resize_missing_fraction",
        "resize_median_support_pixels", "native_patch_median_support_pixels",
        "native_patch_full_support_fraction", "native_patch_median_support_fraction",
    ]
    rows = []
    positive = retention[retention["native_support_pixels"].gt(0)]
    for side, rows_at_scale in positive.groupby("patch_side"):
        small = rows_at_scale[rows_at_scale["native_support_pixels"].le(SMALL_SUPPORT_REFERENCE)]
        for population, group in (("All positive support", rows_at_scale), ("Small support reference", small)):
            n = len(group)
            missing = int(group["resized_support_pixels"].eq(0).sum())
            rows.append({
                "patch_side": side, "population": population, "weed_boxes_with_support": n,
                "resize_missing": missing, "resize_missing_fraction": missing / n if n else None,
                "resize_median_support_pixels": group["resized_support_pixels"].median() if n else None,
                "native_patch_median_support_pixels": group["native_patch_support_pixels"].median() if n else None,
                "native_patch_full_support_fraction": group["native_patch_support_fraction"].eq(1).mean() if n else None,
                "native_patch_median_support_fraction": group["native_patch_support_fraction"].median() if n else None,
            })
    return pd.DataFrame(rows, columns=columns)


def _difficult_examples(images: pd.DataFrame, num_examples: int) -> pd.DataFrame:
    """Select inspection candidates with named, auditable heuristics."""
    valid = images[images["semantic_usable"].eq(True) & images["image_readable"].eq(True)]
    rules = (
        ("Smallest positive weed support", "min_weed_support_pixels", True, valid),
        ("Largest annotated weed count", "weed_bbox_rows", False, valid[valid["weed_bbox_rows"].gt(0)]),
        ("Most ambiguous or excluded pixels", "ignore_pixels", False, valid[valid["ignore_pixels"].gt(0)]),
        ("Hard separability with weed pixels", "weed_pixels", False, valid[valid["separability"].eq(2) & valid["weed_pixels"].gt(0)]),
        ("Lowest brightness", "brightness_mean_0_255", True, valid),
    )
    selected = []
    used = set()
    for reason, field, ascending, candidates in rules:
        if len(selected) >= num_examples:
            break
        top = candidates[~candidates["image_id"].isin(used)].dropna(subset=[field]).sort_values(
            [field, "image_id"], ascending=[ascending, True]
        ).head(1)
        if not top.empty:
            row = top.iloc[0]
            selected.append({
                "image_id": row["image_id"], "subset": row["subset"], "session_id": row["session_id"],
                "reason": reason, "ranking_field": field, "ranking_value": row[field],
            })
            used.add(row["image_id"])
    return pd.DataFrame(selected, columns=["image_id", "subset", "session_id", "reason", "ranking_field", "ranking_value"])


def _save_figure(figure, output_dir: Path, name: str) -> None:
    from matplotlib import pyplot as plt

    figure.savefig(output_dir / f"{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    figure.savefig(output_dir / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _percent_axis(axis, which: str = "y") -> None:
    from matplotlib.ticker import PercentFormatter

    dimension = axis.yaxis if which == "y" else axis.xaxis
    dimension.set_major_formatter(PercentFormatter(xmax=1, decimals=0))


def _plot_distributions(tables: dict[str, pd.DataFrame], output_dir: Path, *, annotations_only: bool) -> None:
    from matplotlib import pyplot as plt

    pixels, boxes, images = (tables[name] for name in ("pixels_by_label", "instances", "images"))
    pixels = pixels[pixels["mask_usable_for_analysis"].eq(True)]
    semantic = images[images["mask_usable_for_analysis"].eq(True)]
    if not pixels.empty or not boxes.empty:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
        for ax, group, title in (
            (axes[0], pixels.groupby("group")["pixels"].sum(), "Native semantic pixels"),
            (axes[1], boxes.groupby("group").size(), "Parsed bounding-box rows"),
        ):
            if group.empty:
                ax.text(0.5, 0.5, "Unavailable", ha="center", transform=ax.transAxes)
            else:
                data = group.reindex(GROUPS, fill_value=0)
                ax.barh([name.title() for name in data.index], data / data.sum(), color=[COLORS[key] for key in data.index])
            ax.invert_yaxis()
            ax.set_title(title, loc="left")
            _percent_axis(ax, "x")
        _save_figure(fig, output_dir, "class_distributions")

    if not semantic.empty:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
        for ax, field, title, categories in (
            (axes[0], "crop_weed_presence", "Mapped crop and weed presence", ("Neither", "Crop only", "Weed only", "Both present")),
            (axes[1], "crop_weed_dominance", "Pixel dominance among mapped plants", ("Neither", "Equal", "Crop", "Weed")),
        ):
            counts = semantic[field].value_counts().reindex(categories, fill_value=0)
            ax.barh(counts.index, counts, color=["#999999", COLORS["crop"], COLORS["weed"], "#647A83"] if field.endswith("presence") else ["#999999", "#647A83", COLORS["crop"], COLORS["weed"]])
            ax.invert_yaxis()
            ax.set_title(title, loc="left")
            ax.set_xlabel("Semantic masks" if annotations_only else "Images")
        _save_figure(fig, output_dir, "image_presence_and_dominance")

    if not boxes.empty:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
        for ax, column, title in (
            (axes[0], "bbox_area", "Plant sizes by bounding-box area"),
            (axes[1], "same_label_support_pixels", "Weed box sizes by same-label pixel support"),
        ):
            eligible = boxes[boxes[column].gt(0)]
            if eligible.empty:
                ax.text(0.5, 0.5, "Unavailable", ha="center", transform=ax.transAxes)
            else:
                bins = np.geomspace(1, max(2, eligible[column].max() + 1), 26)
                groups = ("weed",) if column.startswith("same_label") else ("crop", "weed", "ignore")
                for group in groups:
                    observed = eligible.loc[eligible["group"].eq(group), column]
                    if not observed.empty:
                        ax.hist(observed, bins=bins, histtype="step", linewidth=2, label=group.title(), color=COLORS[group])
                ax.set_xscale("log")
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(frameon=False)
            ax.set(title=title, xlabel="Native pixel area", ylabel="Bounding-box rows")
        _save_figure(fig, output_dir, "plant_and_weed_sizes")

    if not images.empty:
        sessions = tables["sessions"]
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
        unit = "Usable semantic masks" if annotations_only else "Readable RGB images"
        observed = semantic if annotations_only else images[images["image_readable"].eq(True)]
        subsets = sorted(observed["subset"].dropna().unique())
        axes[0].bar(subsets, [int(observed["subset"].eq(subset).sum()) for subset in subsets], color="#647A83")
        axes[0].set(title="Subset coverage", ylabel=unit)
        session_count_field = "usable_semantic_masks" if annotations_only else "readable_rgb_images"
        axes[1].hist(sessions[session_count_field].dropna(), bins="auto", color="#647A83")
        axes[1].set(title="Session size", xlabel=f"{unit} per session", ylabel="Sessions")
        lighting = images[images["image_readable"].eq(True)]
        for code, name in CONTEXT_CODES["lighting"].items():
            values = lighting.loc[lighting["lighting"].eq(code), "brightness_mean_0_255"].dropna()
            if len(values):
                axes[2].hist(values, bins=np.linspace(0, 255, 18), histtype="step", linewidth=2, label=name)
        values = lighting.loc[lighting["lighting"].isna(), "brightness_mean_0_255"].dropna()
        if len(values):
            axes[2].hist(values, bins=np.linspace(0, 255, 18), histtype="step", linewidth=2, label="Missing lighting")
        if axes[2].get_legend_handles_labels()[0]:
            axes[2].legend(frameon=False)
        if not lighting.empty:
            axes[2].set(title="Brightness by annotated lighting", xlabel="Mean grayscale intensity", ylabel="Images")
        else:
            metadata = tables["environment"]
            categories = metadata[metadata["field"].eq("lighting")].groupby("label")["images"].sum()
            axes[2].barh(categories.index, categories, color="#647A83")
            axes[2].set(title="Annotated lighting", xlabel="Sample records")
        _save_figure(fig, output_dir, "recording_and_brightness")

    frequencies = tables["label_frequencies"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.8), layout="constrained")
    has_species = False
    for ax, group in zip(axes, ("crop", "weed"), strict=True):
        rows = frequencies[frequencies["group"].eq(group) & frequencies["bbox_rows"].gt(0)]
        rows = rows.nlargest(12, "bbox_rows").sort_values("bbox_rows")
        if not rows.empty:
            has_species = True
            names = [f"{name} [{label_id}]" for name, label_id in zip(rows["source_label"], rows["label_id"], strict=True)]
            ax.barh(names, rows["bbox_rows"], color=COLORS[group])
        else:
            ax.text(0.5, 0.5, "Unavailable", ha="center", transform=ax.transAxes)
        ax.set(title=f"Top observed {group} labels", xlabel="Bounding-box rows")
    if has_species:
        _save_figure(fig, output_dir, "frequent_crop_and_weed_labels")
    else:
        plt.close(fig)

    scales = tables["scale_summary"]
    if not scales.empty:
        from matplotlib.ticker import PercentFormatter

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7), layout="constrained")
        for (group, rows), marker in zip(scales.groupby("population"), ("o", "x"), strict=True):
            axes[0].plot(rows["patch_side"], rows["resize_missing_fraction"], marker=marker, label=group)
            axes[1].plot(rows["patch_side"], rows["native_patch_full_support_fraction"], marker=marker, label=group)
        for ax, title in zip(axes[:2], ("Weed boxes without resized support", "Weed boxes with full patch support"), strict=True):
            ax.set(title=title, ylabel="Fraction of eligible weed boxes")
        peak_loss = scales["resize_missing_fraction"].max()
        loss_top = max(0.001, min(1.04, 1.25 * peak_loss))
        axes[0].set_ylim(-0.025 * loss_top, loss_top)
        axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=3 if loss_top < 0.01 else 1))
        least_support = scales["native_patch_full_support_fraction"].min()
        support_span = max(0.02, 1 - least_support)
        axes[1].set_ylim(max(0, 1 - 1.25 * support_span), 1 + 0.06 * support_span)
        axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
        axes[0].legend(frameon=False)
        small = scales[scales["population"].eq("Small support reference")]
        if small["weed_boxes_with_support"].gt(0).any():
            axes[2].plot(small["patch_side"], small["resize_median_support_pixels"], marker="o", label="Resized image")
            axes[2].plot(small["patch_side"], small["native_patch_median_support_pixels"], marker="x", label="Native patch")
            axes[2].legend(frameon=False)
        else:
            axes[2].text(0.5, 0.5, "No small-support boxes", ha="center", transform=axes[2].transAxes)
        axes[2].set(title="Support among small weed boxes", ylabel="Median same-label pixels per box")
        for ax in axes:
            ax.set_xlabel("Maximum side or patch side (px)")
            ax.set_xticks(sorted(scales["patch_side"].unique()))
        _save_figure(fig, output_dir, "weed_support_by_resolution")


def example_figure(sample: SampleRecord, taxonomy: Taxonomy, *, title: str = ""):
    """Display a raw RGB image, semantic IDs, project groups, and annotated boxes."""
    from matplotlib import colormaps
    from matplotlib import pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Patch, Rectangle

    if sample.image_path is None or sample.mask_path is None or not sample.usable_semantic:
        raise ValueError(f"{sample.image_id} has no verified RGB/semantic pair")
    with Image.open(sample.image_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    raw = read_mask(sample.mask_path)
    def rgba_bytes(color: str) -> np.ndarray:
        return np.asarray(to_rgba(color)) * 255

    palette = np.tile(rgba_bytes(COLORS["unknown"]).astype(np.uint8), (256, 1))
    palette[1:100] = colormaps["turbo"](np.linspace(0.05, 0.95, 99), bytes=True)
    palette[0] = rgba_bytes(COLORS["background"])
    palette[255] = rgba_bytes(COLORS["ignore"])
    group_palette = np.asarray([rgba_bytes(COLORS[taxonomy.group(index)]) for index in range(256)], dtype=np.uint8)
    group_mask = group_palette[raw]
    overlay = group_mask.copy()
    overlay[:, :, 3] = np.where(raw == 0, 0, 97)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.7), layout="constrained")
    for ax, pixels, label in zip(
        axes.ravel(), (rgb, palette[raw], group_mask, rgb),
        ("Original RGB", "Raw semantic label IDs", "CropOrWeed2 audit groups", "Semantic overlay and bounding boxes"),
        strict=True,
    ):
        ax.imshow(pixels, interpolation="nearest")
        ax.set_title(label, loc="left")
        ax.axis("off")
    axes[1, 1].imshow(overlay, interpolation="nearest")
    for box in sample.boxes or []:
        if _box_usable(box, sample.width, sample.height):
            group = taxonomy.group(box.label_id)
            axes[1, 1].add_patch(Rectangle(
                (box.left - 0.5, box.top - 0.5), box.right - box.left, box.bottom - box.top,
                linewidth=0.85, edgecolor=COLORS[group], facecolor="none",
            ))
    if sample.boxes is None:
        axes[1, 1].set_title("Semantic overlay (boxes unavailable)", loc="left")
    raw_labels = np.unique(raw).tolist()
    raw_legend = [Patch(color=palette[i] / 255, label=str(i)) for i in raw_labels[:12]]
    raw_legend.extend([Patch(color="white", label=f"+{len(raw_labels) - 12} IDs")] if len(raw_labels) > 12 else [])
    axes[0, 1].legend(handles=raw_legend, ncols=min(5, len(raw_legend)), loc="lower center", fontsize=7, framealpha=0.85)
    groups = {taxonomy.group(index) for index in raw_labels}
    group_legend = [Patch(color=COLORS[group], label=group.title()) for group in GROUPS if group in groups]
    axes[1, 0].legend(handles=group_legend, ncols=min(3, len(group_legend)), loc="lower center", fontsize=8, framealpha=0.85)
    fig.suptitle(f"{sample.image_id}  ·  {sample.subset}" + (f"  ·  {title}" if title else ""))
    return fig


def _plot_examples(
    inventory: Inventory, taxonomy: Taxonomy, examples: pd.DataFrame,
    duplicate_rows: pd.DataFrame, figure_dir: Path,
) -> None:
    from matplotlib import pyplot as plt

    samples = {sample.image_id: sample for sample in inventory.records}
    for row in examples.itertuples(index=False):
        _save_figure(example_figure(samples[row.image_id], taxonomy, title=row.reason), figure_dir, f"example_{row.image_id}")

    pairs = duplicate_rows[duplicate_rows["cross_session"].eq(True)].sort_values(
        ["byte_exact", "dhash_distance", "image_id_a", "image_id_b"], ascending=[False, True, True, True]
    ).head(3)
    if pairs.empty:
        return
    fig, axes = plt.subplots(len(pairs), 2, figsize=(8, 2.6 * len(pairs)), squeeze=False, layout="constrained")
    for (left, right), row in zip(axes, pairs.itertuples(index=False), strict=True):
        for ax, image_id in ((left, row.image_id_a), (right, row.image_id_b)):
            with Image.open(samples[image_id].image_path) as image:
                image.thumbnail((1000, 1000))
                ax.imshow(np.asarray(image.convert("RGB")))
            ax.set_title(f"{image_id}  ·  dHash distance {row.dhash_distance}", loc="left")
            ax.axis("off")
    fig.suptitle("Cross-session duplicate candidates for review")
    _save_figure(fig, figure_dir, "cross_session_duplicate_candidates")


def _count_unique(values: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in values.dropna().value_counts().items()}


def analyze_dataset(
    inventory: Inventory,
    taxonomy: Taxonomy,
    output_dir: Path,
    *,
    patch_sizes: tuple[int, ...] = (448, 512, 768, 1024),
    duplicate_hamming_threshold: int = 4,
    num_examples: int = 5,
    figures: bool = True,
    provenance: str = "official_release",
) -> dict:
    """Run read-only EDA over a verified inventory and save tabular and visual evidence."""
    output_dir = Path(output_dir).resolve()
    if output_dir.is_relative_to(inventory.root):
        raise ValueError("Keep derived analysis outside the original dataset root")
    if not patch_sizes or any(size <= 0 for size in patch_sizes) or len(set(patch_sizes)) != len(patch_sizes):
        raise ValueError("Patch sizes must be unique positive integers")
    if num_examples < 0:
        raise ValueError("The number of examples must be nonnegative")
    if not 0 <= duplicate_hamming_threshold <= 6:
        raise ValueError("Duplicate dHash Hamming threshold must be between 0 and 6")

    annotations_only = inventory.scope == "annotations"
    images, pixels, boxes, scales = [], [], [], []
    for sample in inventory.records:
        image_row, pixel_rows, box_rows, scale_rows = _sample_rows(
            sample, inventory.root, taxonomy, patch_sizes, annotations_only=annotations_only,
        )
        images.append(image_row)
        pixels.extend(pixel_rows)
        boxes.extend(box_rows)
        scales.extend(scale_rows)

    image_df = pd.DataFrame(images, columns=IMAGE_COLUMNS)
    pixel_df = pd.DataFrame(pixels, columns=PIXEL_COLUMNS)
    box_df = pd.DataFrame(boxes, columns=BOX_COLUMNS)
    scale_df = pd.DataFrame(scales, columns=SCALE_COLUMNS)
    duplicate_df = duplicate_candidates(image_df, duplicate_hamming_threshold)
    examples_df = _difficult_examples(image_df, num_examples)
    tables = {
        "images": image_df,
        "pixels_by_label": pixel_df,
        "instances": box_df,
        "scale_retention": scale_df,
        "label_frequencies": _label_frequencies(pixel_df, box_df, taxonomy),
        "sessions": _session_summary(image_df),
        "environment": _context_distribution(image_df),
        "scale_summary": _scale_summary(scale_df),
        "duplicate_candidates": duplicate_df,
        "difficult_examples": examples_df,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    inventory.write(output_dir / "integrity")
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)

    figure_dir = output_dir / "figures"
    if figures and not image_df.empty:
        from matplotlib import pyplot as plt

        figure_dir.mkdir(exist_ok=True)
        with plt.rc_context({
            "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
            "font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
        }):
            _plot_distributions(tables, figure_dir, annotations_only=annotations_only)
            _plot_examples(inventory, taxonomy, examples_df, duplicate_df, figure_dir)

    paired = image_df[image_df["semantic_usable"].eq(True)]
    semantic = image_df[image_df["mask_usable_for_analysis"].eq(True)]
    readable = image_df[image_df["image_readable"].eq(True)]
    valid_pixels = pixel_df[pixel_df["mask_usable_for_analysis"].eq(True)]
    raw_counts = valid_pixels.groupby("group")["pixels"].sum().to_dict()
    known_vegetation = box_df.loc[box_df["group"].isin(["crop", "weed", "ignore"])]
    weed_boxes = box_df[box_df["group"].eq("weed")]
    summary = {
        "analysis_status": "semantic_results_available" if len(semantic) else (
            "no_usable_semantic_masks" if annotations_only else "no_usable_semantic_pairs"
        ),
        "provenance": provenance,
        "dataset_root": str(inventory.root),
        "inventory": inventory.summary(),
        "image_entries": len(image_df),
        "readable_rgb_images": len(readable),
        "usable_semantic_images": len(paired),
        "usable_semantic_masks": len(semantic),
        "parsed_boxes": len(box_df),
        "parsed_weed_boxes": len(weed_boxes),
        "weeds_without_same_label_support": int(weed_boxes["same_label_support_pixels"].eq(0).sum()),
        "weed_boxes_with_overlapping_same_label_boxes": int(weed_boxes["overlaps_same_label_box"].sum()),
        "images_without_mapped_weed_pixels": int(semantic["weed_pixels"].eq(0).sum()) if len(semantic) else None,
        "images_without_mapped_crop_pixels": int(semantic["crop_pixels"].eq(0).sum()) if len(semantic) else None,
        "images_with_excluded_or_ambiguous_pixels": int(semantic["ignore_pixels"].gt(0).sum()) if len(semantic) else None,
        "dimensions_of_readable_images": _count_unique(readable["width"].astype("Int64").astype(str) + "x" + readable["height"].astype("Int64").astype(str)),
        "readable_image_formats": _count_unique(readable["image_format"]),
        "paired_mask_formats": _count_unique(paired["mask_format"]),
        "usable_mask_formats": _count_unique(semantic["mask_format"]),
        "dimensions_of_usable_masks": _count_unique(semantic["mask_width"].astype("Int64").astype(str) + "x" + semantic["mask_height"].astype("Int64").astype(str)),
        "rgb_subsets": _count_unique(readable["subset"]),
        "rgb_sessions_by_subset": _count_unique(readable.drop_duplicates(["subset", "session_id"])["subset"]),
        "image_presence": _count_unique(semantic["crop_weed_presence"]),
        "image_dominance": _count_unique(semantic["crop_weed_dominance"]),
        "pixels_by_group": {group: int(raw_counts.get(group, 0)) for group in GROUPS} if len(semantic) else None,
        "bbox_rows_by_group": _count_unique(box_df["group"]),
        "fine_ids_in_masks": sorted(int(label_id) for label_id in pixel_df["label_id"].unique() if 1 <= label_id <= 99),
        "source_ids_in_vegetation_boxes": sorted(int(label_id) for label_id in known_vegetation["label_id"].unique()),
        "rgb_analysis_available": bool(len(readable)),
        "duplicate_candidates": len(duplicate_df) if len(readable) else None,
        "byte_exact_duplicate_pairs": int(duplicate_df["byte_exact"].sum()) if len(readable) else None,
        "duplicate_candidates_cross_session": int(duplicate_df["cross_session"].sum()) if len(readable) else None,
        "duplicate_candidates_cross_subset": int(duplicate_df["cross_subset"].sum()) if len(readable) else None,
        "dhash_hamming_threshold": duplicate_hamming_threshold,
        "patch_sizes": list(patch_sizes),
        "small_support_reference_native_pixels": SMALL_SUPPORT_REFERENCE,
        "analysis_definitions": {
            "audit_groups": "Conservative raw-ID groups based on CropOrWeed2; omitted fine IDs and ID 255 remain visible as ignore, and unrecognized IDs as unknown.",
            "absence_and_dominance": "Descriptive groups from usable native semantic masks. In an annotations-only run RGB alignment is unavailable. A missing mapped label does not establish biological absence.",
            "box_geometry": "Box widths/areas use right and bottom as exclusive for EDA. Verify the coordinate convention before using geometry downstream.",
            "instance_support": "Same-label semantic pixels within the annotated box are a proxy. Shared pixels may count in multiple overlapping boxes. No pixel-level instance identity is inferred.",
            "resize_and_patch": "Resize fits the whole image into the maximum side. Nearest-neighbor labels measure representation loss. A box-centered native patch is a best-case local view, not an unbiased sampling estimate.",
            "small_support": "A fixed descriptive reference, not a small-weed evaluation threshold. Determine model evaluation thresholds with training data after splitting.",
            "duplicate_candidates": "Byte-identical SHA-256 pairs and perceptual dHash candidates. Visual review is required for the latter. No split manifests are generated or evaluated.",
            "brightness": "Mean and standard deviation of native Pillow grayscale intensities in the 0–255 range.",
        },
        "tables": [f"{name}.csv" for name in tables],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary
