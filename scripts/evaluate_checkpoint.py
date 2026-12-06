"""Evaluate a native-grid checkpoint on validation or the locked E11 test split."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image
from torch.utils.data import DataLoader

from scripts.train_baseline import _device_precision, _release_identity
from src.data.dataset import CropAndWeedDataset, PreprocessingConfig, load_release_split, ImagePair, source_path
from src.data.label_mapping import load_label_mapping
from src.data.settings import PROJECT_ROOT
from src.models.dinov3 import DINO_REPO_COMMIT, DinoV3Segmentation, load_encoder
from src.models.resnet_unet import ResNet34UNet
from src.models.weed_metrics import WeedDetailMetrics
from src.training.engine import TrainingConfig, evaluate_native
from src.training.patches import file_sha256


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory for this evaluation")
    parser.add_argument("--dinov3-repo", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--weather", choices=("clean", "shadow", "haze"), default="clean")
    parser.add_argument("--rotate90", action="store_true", help="Rotate validation images and masks 90 degrees counterclockwise")
    parser.add_argument("--limit", type=int, help="Use the first N validation images in manifest order")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--save-masks", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.limit if args.limit is not None else 1) < 1 or args.workers < 0:
        parser.error("Batch size and image limit must be positive; workers must be nonnegative")
    if args.split == "test" and (args.limit is not None or args.device != "cuda" or args.batch_size != 4):
        parser.error("The E11 test protocol requires the full split, CUDA, and batch size four")
    if args.split == "test" and args.weather != "clean":
        parser.error("Synthetic weather is available only for validation")
    if args.rotate90 and (args.split != "val" or args.weather != "clean"):
        parser.error("Rotation is an independent, clean validation stress test")
    root = args.data_root.resolve()
    output = args.output.resolve()
    if output.is_relative_to(root):
        parser.error("Store evaluation outputs outside the raw release")
    directory = args.checkpoint.parent
    run = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
    fingerprint = run.pop("run_fingerprint")
    calculated = hashlib.sha256(json.dumps(run, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()
    if fingerprint != calculated or run["evaluation"] != "native":
        raise ValueError("Expected an intact native-grid run configuration")
    provenance = run["provenance"]
    config = provenance["config"]
    mapping = load_label_mapping()
    manifest = PROJECT_ROOT / config["data"]["manifest"]
    if (file_sha256(manifest) != provenance["split_manifest_sha256"]
            or mapping.fingerprint != provenance["mapping_fingerprint"]
            or _release_identity(root) != provenance["release"]):
        raise ValueError("Dataset release, split, or mapping differs from the training run")
    test_identity = {}
    if args.split == "test":
        protocol_path = PROJECT_ROOT / "configs/e11_test_protocol.json"
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        selected = protocol["checkpoints"].get(fingerprint)
        if (selected is None or provenance["split_manifest_sha256"] != protocol["split_manifest_sha256"]
                or run["config"]["precision"] != "bf16"):
            raise ValueError("This run is outside the frozen E11 test protocol")
        test_identity = {"test_role": selected["role"], "test_protocol_sha256": file_sha256(protocol_path)}
    device, precision = _device_precision(args.device, "fp32" if args.device == "cpu" else run["config"]["precision"])
    training = TrainingConfig(**{**run["config"], "precision": precision})

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["schema_version"] != 1 or checkpoint["run_fingerprint"] != fingerprint:
        raise ValueError("Checkpoint does not belong to this run")
    epoch = checkpoint["epochs_completed"]
    if args.split == "test":
        if epoch != selected["epoch"]:
            raise ValueError(f"Test protocol requires checkpoint epoch {selected['epoch']}")
        test_identity["checkpoint_sha256"] = file_sha256(args.checkpoint)
    rows = load_release_split(root, manifest, args.split, mapping)[:args.limit]
    if args.split == "test" and len(rows) != protocol["image_count"]:
        raise ValueError("Test image count differs from the frozen protocol")
    pairs = [ImagePair(row.image_id, source_path(root, row.image_path), source_path(root, row.mask_path)) for row in rows]
    prep = PreprocessingConfig(**provenance["preprocessing"])
    if args.weather == "clean":
        dataset = CropAndWeedDataset(pairs, args.split, mapping, prep, rotate90=args.rotate90)
    else:
        from src.data.weather import WeatherValidationDataset

        dataset = WeatherValidationDataset(pairs, mapping, prep, args.weather)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda")
    if config["model"] == "resnet34_unet":
        model = ResNet34UNet(num_classes=training.num_classes, weights=None, decoder_channels=config["decoder_channels"])
    elif config["model"] in {"dinov3_vitl16_linear", "dinov3_vitl16_fusion"}:
        if args.dinov3_repo is None or provenance["dinov3"]["source_commit"] != DINO_REPO_COMMIT:
            parser.error("Provide the pinned DINOv3 checkout with --dinov3-repo")
        fusion = config.get("fusion", {})
        model = DinoV3Segmentation(load_encoder(args.dinov3_repo), num_classes=training.num_classes,
                                   blocks=tuple(fusion.get("blocks", [24])),
                                   projection_channels=fusion.get("projection_channels", 128))
        if "spatial_branch" in config:
            from src.models.spatial_branch import SpatialBranch, SpatialSkipDecoder

            model.spatial_branch = SpatialBranch(config["spatial_branch"]["channels"], training.num_classes)
            if config.get("spatial_skip", False):
                model.spatial_skip = SpatialSkipDecoder(fusion["projection_channels"] * len(fusion["blocks"]),
                                                        config["spatial_branch"]["channels"], training.num_classes)
    else:
        raise ValueError(f"Unsupported model {config['model']}")
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    output.mkdir(parents=True)
    details = WeedDetailMetrics()
    images = []

    def collect(image_id, prediction, target):
        prediction = prediction.numpy()
        details.update(prediction, target.numpy())
        images.append(image_id)
        if args.save_masks:
            if Path(image_id).name != image_id or image_id in {".", ".."}:
                raise ValueError(f"Invalid image ID {image_id!r}")
            if args.rotate90:
                import numpy as np

                prediction = np.rot90(prediction, -1)
            Image.fromarray(prediction.astype("uint8")).save(output / f"{image_id}.png")

    start = perf_counter()
    metrics = evaluate_native(model, loader, device=device, config=training, on_image=collect, progress_every=250)
    if images != [row.image_id for row in rows]:
        raise RuntimeError("Evaluation coverage differs from the selected split images")
    report = {"checkpoint": str(args.checkpoint), "epoch": epoch, "run_fingerprint": fingerprint,
              "split_manifest_sha256": provenance["split_manifest_sha256"], "split": args.split, **test_identity,
              "images": images, "precision": precision, "batch_size": args.batch_size,
              "seconds": perf_counter() - start, "metrics": metrics, **details.result()}
    if args.split == "val":
        report["weather"] = args.weather
        report["rotation_degrees_ccw"] = 90 if args.rotate90 else 0
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    split_name = "validation" if args.split == "val" else "test"
    print(f"Evaluated epoch {epoch} on {len(images)} {split_name} images. Report at {output / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
