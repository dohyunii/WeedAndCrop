"""Audit Phase 3 patch sampling and transformations with a frozen training split."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from src.data.augmentation import load_augmentation
from src.data.dataset import CropAndWeedDataset, PreprocessingConfig, load_preprocessing_config
from src.data.label_mapping import load_label_mapping
from src.data.sampling import load_sampling_policy
from src.data.settings import PROJECT_ROOT, load_settings


POLICIES = ("uniform", "class_aware")
PROFILES = ("none", "geometric", "photometric", "degradation", "combined")


def _measure(dataset: CropAndWeedDataset, policy: str) -> list[dict]:
    rows = []
    for item in dataset:
        background, crop, weed, ignore = (int(np.count_nonzero(item["mask"] == label)) for label in (0, 1, 2, 255))
        rows.append({
            "policy": policy, "image_id": item["image_id"], "top": int(item["source_offset"][0]),
            "left": int(item["source_offset"][1]), "requested": item["sampling_requested"],
            "achieved": item["sampling_achieved"], "fallback": item["sampling_fallback"],
            "fallback_reason": item["sampling_fallback_reason"],
            "background_pixels": background, "crop_pixels": crop, "weed_pixels": weed,
            "ignore_pixels": ignore, "valid_pixels": background + crop + weed,
        })
    return rows


def _summarize(rows: pd.DataFrame) -> dict:
    result = {}
    for name, group in rows.groupby("policy", sort=False):
        valid = int(group["valid_pixels"].sum())
        result[name] = {
            "patches": len(group), "requested": dict(Counter(group["requested"])),
            "achieved": dict(Counter(group["achieved"])),
            "fallback_by_requested_mode": dict(Counter(group.loc[group["fallback"], "requested"])),
            "fallback_reasons": dict(Counter(group.loc[group["fallback"], "fallback_reason"])),
            "weed_positive_patch_fraction": float(group["weed_pixels"].gt(0).mean()),
            "crop_positive_weed_free_patch_fraction": float(
                (group["crop_pixels"].gt(0) & group["weed_pixels"].eq(0)).mean()
            ),
            "weed_fraction_of_valid_pixels": float(group["weed_pixels"].sum() / valid) if valid else None,
            "crop_fraction_of_valid_pixels": float(group["crop_pixels"].sum() / valid) if valid else None,
        }
    return result


def _save_figure(figure, output: Path, name: str) -> None:
    from matplotlib import pyplot as plt

    for suffix in ("png", "pdf"):
        figure.savefig(output / f"{name}.{suffix}", facecolor="white", dpi=150)
    plt.close(figure)


def _plot_sampling(summary: dict, output: Path) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    keys = ("weed_positive_patch_fraction", "crop_positive_weed_free_patch_fraction", "weed_fraction_of_valid_pixels")
    for axis, selected, labels in zip(
        axes, (keys[:2], keys[2:]), (("Weed present", "Crop present\nwith zero weed"), ("Weed coverage",)), strict=True,
    ):
        x = np.arange(len(selected))
        for index, (profile, name) in enumerate(zip(POLICIES, ("Uniform", "Class-aware"), strict=True)):
            values = [summary[profile][key] or 0 for key in selected]
            bars = axis.bar(x + (index - 0.5) * 0.32, values, width=0.32, label=name)
            axis.bar_label(bars, labels=[f"{value:.1%}" for value in values], padding=3)
        axis.set_xticks(x, labels)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.margins(y=0.19)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Share of patches")
    axes[1].set_ylabel("Share of valid pixels")
    axes[0].legend(frameon=False)
    figure.suptitle(f"Training patches from {summary['uniform']['patches']} seed-selected images")
    _save_figure(figure, output, "sampling_comparison")


def _rgb(item: dict, config: PreprocessingConfig) -> np.ndarray:
    rgb = item["image"].transpose(1, 2, 0) * np.asarray(config.std) + np.asarray(config.mean)
    return np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def _plot_augmentations(dataset: CropAndWeedDataset, examples: list[int], output: Path) -> list[str]:
    from matplotlib import pyplot as plt

    palette = np.zeros((256, 3), dtype=np.uint8)
    palette[1], palette[2], palette[255] = (51, 160, 86), (229, 65, 63), (145, 145, 145)
    figure, axes = plt.subplots(len(examples) * 2, len(PROFILES), figsize=(12, 4.5 * len(examples)),
                               squeeze=False, layout="constrained")
    example_ids = []
    for column, profile in enumerate(PROFILES):
        variant = CropAndWeedDataset(list(dataset.pairs), "train", dataset.mapping, dataset.config,
                                     sampling_policy=dataset.sampling_policy, augmentation=load_augmentation(profile))
        variant.set_epoch(dataset.epoch)
        axes[0, column].set_title(profile.capitalize())
        for row, index in enumerate(examples):
            base, item = dataset[index], variant[index]
            if not np.array_equal(base["source_offset"], item["source_offset"]):
                raise RuntimeError("An augmentation profile changed the source crop")
            if profile in {"none", "photometric", "degradation"} and not np.array_equal(base["mask"], item["mask"]):
                raise RuntimeError(f"{profile} changed a segmentation mask")
            axes[2 * row, column].imshow(_rgb(item, dataset.config))
            axes[2 * row + 1, column].imshow(palette[item["mask"]], interpolation="nearest")
            if column == 0:
                example_ids.append(item["image_id"])
                axes[2 * row, column].set_ylabel(item["image_id"])
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
        axis.spines[:].set_visible(False)
    _save_figure(figure, output, "augmentation_examples")
    return example_ids


def _verify_validation(root: Path, manifest: Path, config: PreprocessingConfig) -> dict:
    mapping = load_label_mapping()
    plain = CropAndWeedDataset.from_manifest(root, manifest, "val", mapping, config)
    supplied_training_options = CropAndWeedDataset(
        list(plain.pairs), "val", mapping, config, augmentation=load_augmentation("combined"),
        sampling_policy=load_sampling_policy("class_aware"),
    )
    supplied_training_options.set_epoch(3)
    indices = (0, len(plain) - 1)
    for index in indices:
        base, probe = plain[index], supplied_training_options[index]
        if any(not np.array_equal(base[key], probe[key]) for key in ("image", "mask", "source_offset")):
            raise RuntimeError("Validation changed when training options and epoch were supplied")
    return {"deterministic": True, "tiles_checked": list(indices)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data/splits/cropandweed-v1/split_manifest.csv")
    parser.add_argument("--data-root", type=Path, help="Installed release root")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/phase3_augmentation")
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--examples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.samples, args.examples) < 1 or args.seed < 0:
        parser.error("Use positive sample and example counts and a nonnegative seed")
    root = (args.data_root or load_settings().dataset_root).resolve()
    output = args.output_dir.resolve()
    if output.is_relative_to(root):
        parser.error("Keep audit outputs outside the raw dataset")
    matplotlib.use("Agg")

    mapping = load_label_mapping()
    config = replace(load_preprocessing_config("dinov3_native"), seed=args.seed)
    full_train = CropAndWeedDataset.from_manifest(root, args.manifest, "train", mapping, config)
    rng = np.random.default_rng(args.seed)
    indices = sorted(rng.choice(len(full_train), min(args.samples, len(full_train)), replace=False).tolist())
    pairs = [full_train.pairs[index] for index in indices]
    datasets = {policy: CropAndWeedDataset(pairs, "train", mapping, config, sampling_policy=load_sampling_policy(policy))
                for policy in POLICIES}
    records = pd.DataFrame([row for policy, dataset in datasets.items() for row in _measure(dataset, policy)])
    result = _summarize(records)
    val_check = _verify_validation(root, args.manifest, config)
    output.mkdir(parents=True, exist_ok=True)
    records.to_csv(output / "patches.csv", index=False)
    _plot_sampling(result, output)
    weed_indices = list(np.flatnonzero(records[records["policy"].eq("class_aware")]["weed_pixels"].to_numpy() > 0))
    example_indices = weed_indices[:args.examples] or list(range(min(args.examples, len(pairs))))
    examples = _plot_augmentations(datasets["class_aware"], example_indices, output)
    summary = {
        "scope": "frozen_train", "seed": args.seed, "crop_size": config.size, "epoch": 0,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "mapping_fingerprint": mapping.fingerprint, "sampling": result, "validation_smoke_check": val_check,
        "config_sha256": {name: hashlib.sha256((PROJECT_ROOT / "configs" / name).read_bytes()).hexdigest()
                          for name in ("augmentation.yaml", "sampling.yaml", "preprocessing.yaml")},
        "packages": {name: version(name) for name in ("albumentations", "opencv-python-headless", "numpy")},
        "example_ids": examples, "example_selection": "First audited class-aware crops with weed support when available",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name, values in result.items():
        print(f"{name}: {values['patches']} patches, weed present in {values['weed_positive_patch_fraction']:.1%}")
    print(f"Outputs saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
