"""Package the tiny probe or frozen full-baseline inputs for personal Colab use."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import yaml

from src.data.acquisition import MANIFEST_NAME, SOURCES, existing_release, load_checksums
from src.data.dataset import load_preprocessing_config
from src.data.label_mapping import load_label_mapping
from src.data.settings import PROJECT_ROOT, load_settings
from src.data.splits import SUMMARY_NAME, load_split_manifest
from src.training.patches import TinyPatches, file_sha256


def _tiny_inputs(config: dict, manifest: Path, summary: dict) -> tuple[dict[str, Path], str]:
    prep = load_preprocessing_config(config["data"]["preprocessing_profile"])
    bank = PROJECT_ROOT / config["tiny"]["bank"]
    patches = TinyPatches(bank, size=config["image_size"], mean=prep.mean, std=prep.std)
    if (summary["status"] != "frozen" or patches.metadata["split_manifest_sha256"] != file_sha256(manifest)
            or patches.metadata["mapping_fingerprint"] != load_label_mapping().fingerprint
            or patches.metadata["release_fingerprint"] != summary["release_fingerprint"]):
        raise ValueError("The patch bank does not match the frozen split, source release, and label mapping")

    return {path.relative_to(PROJECT_ROOT).as_posix(): path for path in (bank, bank.with_suffix(".json"))}, (
        f"{len(patches)} frozen training patches"
    )


def _baseline_inputs(config: dict, manifest: Path, summary: dict) -> tuple[dict[str, Path], dict]:
    settings = load_settings()
    installed = existing_release(settings.dataset_root)
    if installed is None or installed["release_fingerprint"] != summary["release_fingerprint"]:
        raise ValueError("The local audited release must match the frozen split")
    release_path = settings.dataset_root / MANIFEST_NAME
    if set(load_checksums(release_path)) != {source.name for source in SOURCES}:
        raise ValueError("The release manifest must record all official source hashes")
    mapping = load_label_mapping()
    if mapping.fingerprint != summary["mapping_fingerprint"]:
        raise ValueError("Label mapping differs from the frozen split")
    rows = load_split_manifest(manifest)
    train_ids = {row.image_id for row in rows if row.split == "train"}
    val_ids = {row.image_id for row in rows if row.split == "val"}
    inventory = settings.inventory_dir / "inventory.csv"
    if file_sha256(inventory) != summary["inventory_csv_sha256"]:
        raise ValueError("The validation counts must come from the audited inventory used to freeze this split")
    class_totals = [0, 0, 0]
    counted = set()
    with inventory.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            image_id = row["image_id"]
            if image_id not in val_ids:
                continue
            counted.add(image_id)
            for raw, pixels in json.loads(row["raw_id_counts"]).items():
                label = mapping.targets[int(raw)]
                if label != 255:
                    class_totals[label] += pixels
    if counted != val_ids or min(class_totals) <= 0:
        raise ValueError("The audited inventory did not cover all validation images and classes")
    plan = {"schema_version": 1, "epochs": config["epochs"], "train_images": len(train_ids),
            "validation_images": len(val_ids), "validation_class_pixels": class_totals,
            "release_fingerprint": installed["release_fingerprint"], "mapping_fingerprint": mapping.fingerprint,
            "split_manifest_sha256": file_sha256(manifest)}
    files = {path.relative_to(PROJECT_ROOT).as_posix(): path
             for path in (manifest, manifest.parent / SUMMARY_NAME, PROJECT_ROOT / "scripts/download_dataset.py")}
    files["data/release-checksums.json"] = release_path
    return files, plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("tiny", "baseline"), default="tiny")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    name = "tiny" if args.mode == "tiny" else "baseline_logs"
    fallback = PROJECT_ROOT / f"results/phase4_colab/cropandweed_phase4_{name}.zip"
    output = (args.output or fallback).resolve()
    if output.is_relative_to(load_settings().dataset_root) or output.suffix != ".zip":
        parser.error("Use a .zip path outside the raw dataset")
    config = yaml.safe_load((PROJECT_ROOT / "configs/baseline.yaml").read_text(encoding="utf-8"))
    manifest = PROJECT_ROOT / config["data"]["manifest"]
    summary = json.loads((manifest.parent / SUMMARY_NAME).read_text(encoding="utf-8"))
    code = [*sorted((PROJECT_ROOT / "src").rglob("*.py")), *sorted((PROJECT_ROOT / "configs").glob("*.yaml")),
            PROJECT_ROOT / "scripts/__init__.py", PROJECT_ROOT / "scripts/train_baseline.py"]
    files = {path.relative_to(PROJECT_ROOT).as_posix(): path for path in code}
    plan = None
    if args.mode == "tiny":
        extra, description = _tiny_inputs(config, manifest, summary)
    else:
        extra, plan = _baseline_inputs(config, manifest, summary)
        description = f"frozen split with {plan['train_images']} train and {plan['validation_images']} validation images"
    files.update(extra)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix="phase4-colab-", suffix=".zip", delete=False) as stream:
        staged = Path(stream.name)
    try:
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
            for name, path in files.items():
                archive.write(path, name)
            if plan is not None:
                archive.writestr("data/colab_baseline.json", json.dumps(plan, indent=2) + "\n")
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    print(f"Packaged {description}. {output} ({output.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
