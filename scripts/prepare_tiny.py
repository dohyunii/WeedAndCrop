"""Export reproducible, balanced training patches for the fixed overfit check."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

from src.data.dataset import load_release_split, source_path
from src.data.inventory import read_mask
from src.data.label_mapping import load_label_mapping
from src.data.settings import PROJECT_ROOT, load_settings
from src.data.tiling import extract_tile, sample_training_tile
from src.training.patches import file_sha256


def prepare_bank(root: Path, manifest: Path, output: Path, *, size: int, per_group: int,
                 min_class_pixels: int, seed: int) -> dict:
    """Use one uniform candidate per source and keep the first eligible group matches."""
    if min(size, per_group, min_class_pixels) < 1 or seed < 0:
        raise ValueError("Size, group count and class area must be positive, and seed must be nonnegative")
    if min_class_pixels * 2 > size**2:
        raise ValueError("Requested class area cannot fit both classes in one patch")
    root = Path(root).resolve()
    output = Path(output).resolve()
    if output.is_relative_to(root) or output.suffix != ".npz":
        raise ValueError("Use a .npz output path outside the raw dataset")
    mapping = load_label_mapping()
    rows = load_release_split(root, manifest, "train", mapping)
    groups = ("crop_only", "weed_only", "crop_and_weed")
    chosen = dict.fromkeys(groups, 0)
    rng = np.random.default_rng(seed)
    images, masks, patches = [], [], []
    candidates_considered = 0
    for index in rng.permutation(len(rows)):
        row = rows[index]
        raw = read_mask(source_path(root, row.mask_path))
        mask = mapping.remap(raw)
        tile = sample_training_tile(mask, size, rng)
        _, target = extract_tile(np.broadcast_to(np.uint8(0), (*mask.shape, 3)), mask, tile)
        counts = {name: int(np.count_nonzero(target == label))
                  for name, label in (("background", 0), ("crop", 1), ("weed", 2), ("ignore", 255))}
        candidates_considered += 1
        crop, weed = counts["crop"], counts["weed"]
        if crop >= min_class_pixels and weed >= min_class_pixels:
            group = "crop_and_weed"
        elif crop >= min_class_pixels and weed == 0:
            group = "crop_only"
        elif weed >= min_class_pixels and crop == 0:
            group = "weed_only"
        else:
            continue
        if chosen[group] >= per_group:
            continue
        with Image.open(source_path(root, row.image_path)) as source:
            if source.mode != "RGB" or (source.height, source.width) != mask.shape:
                raise ValueError(f"Expected aligned RGB and target arrays for {row.image_id}")
            image = np.array(source, dtype=np.uint8)
        rgb, aligned = extract_tile(image, mask, tile)
        if not np.array_equal(aligned, target):
            raise ValueError(f"RGB and target crop disagree for {row.image_id}")
        images.append(rgb)
        masks.append(target)
        patches.append({"image_id": row.image_id, "session_id": row.session_id, "group": group,
                        "top": tile.top, "left": tile.left, "pixel_counts": counts})
        chosen[group] += 1
        if sum(chosen.values()) == len(groups) * per_group:
            break
    if min(chosen.values()) != per_group:
        raise ValueError(f"Could not fill patch bank groups, selected {chosen}")

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, images=np.stack(images), masks=np.stack(masks))
    release = json.loads((root / ".cropandweed-release.json").read_text(encoding="utf-8"))
    metadata = {"schema_version": 1, "split": "train", "seed": seed, "size": size,
                "min_class_pixels": min_class_pixels, "candidates_considered": candidates_considered,
                "groups": chosen, "patches": patches, "bank_sha256": file_sha256(output),
                "split_manifest_sha256": file_sha256(manifest), "mapping_fingerprint": mapping.fingerprint,
                "release_fingerprint": release["release_fingerprint"]}
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/baseline.yaml")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tiny = config["tiny"]
    output = args.output or PROJECT_ROOT / tiny["bank"]
    summary = prepare_bank(args.data_root or load_settings().dataset_root, PROJECT_ROOT / config["data"]["manifest"],
                           output, size=config["image_size"], per_group=tiny["patches_per_group"],
                           min_class_pixels=tiny["min_class_pixels"], seed=config["seed"])
    print(f"Saved {len(summary['patches'])} fixed training patches to {output}")
    print(summary["groups"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
