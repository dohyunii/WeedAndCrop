"""Train the overfit probe, ResNet34 U-Net baseline, or frozen DINOv3 linear head."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
import yaml

from src.data.dataset import CropAndWeedDataset, load_preprocessing_config
from src.data.inventory import read_mask
from src.data.label_mapping import load_label_mapping
from src.data.settings import PROJECT_ROOT, load_settings
from src.models.resnet_unet import ResNet34UNet
from src.training.engine import TrainingConfig, benchmark_training, run_training, seed_training
from src.training.patches import TinyPatches, file_sha256


DEFAULT_CONFIG = PROJECT_ROOT / "configs/baseline.yaml"


def _device_precision(device_name: str, precision: str) -> tuple[torch.device, str]:
    name = ("cuda" if torch.cuda.is_available() else "cpu") if device_name == "auto" else device_name
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Run this command in a GPU session.")
    if precision == "auto":
        if device.type == "cpu":
            return device, "fp32"
        major, _ = torch.cuda.get_device_capability(device)
        return device, "bf16" if major >= 8 and torch.cuda.is_bf16_supported() else "fp16"
    return device, precision


def _release_identity(root: Path) -> dict[str, str]:
    """Bind checkpoints to the verified release independently of extraction time and path."""
    manifest = json.loads((root / ".cropandweed-release.json").read_text(encoding="utf-8"))
    return {name: manifest[name] for name in ("release_fingerprint", "upstream_commit")}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("tiny", "baseline"), default="tiny")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--run-dir", type=Path, help="Checkpoint and report directory")
    output.add_argument("--benchmark-batches", type=int, help="Time a bounded DINOv3 training pass without checkpoints")
    parser.add_argument("--data-root", type=Path, help="Installed release root for baseline mode")
    parser.add_argument("--tiny-bank", type=Path, help="Fixed .npz and sibling JSON for tiny mode")
    parser.add_argument("--dinov3-repo", type=Path, help="Pinned local checkout of the official Meta repository")
    parser.add_argument("--dinov3-weights", type=Path, help="Local official ViT-L/16 LVD-1689M checkpoint")
    parser.add_argument("--init-checkpoint", type=Path, help="Parent checkpoint for partial DINOv3 fine-tuning")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--ssl-blocks", type=Path, help="Initialize the final four blocks from the masked SSL pilot")
    initialization.add_argument("--official-last-blocks", action="store_true",
                                help="Initialize the final four blocks from the official weights for the matched SSL control")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16", "fp16"))
    parser.add_argument("--workers", type=int, help="Override the configured DataLoader worker count")
    parser.add_argument("--eval-batch-size", type=int, help="Change validation batch size only")
    parser.add_argument("--cpu-threads", type=int, help="Limit CPU tensor operation threads")
    parser.add_argument("--progress-every", type=int, default=0, help="Print progress every N training or validation batches")
    parser.add_argument("--resume", action="store_true", help="Continue from the run's last.pt")
    parser.add_argument("--stop-after", type=int, help="Stop after this absolute epoch, keeping the LR schedule")
    args = parser.parse_args()
    if args.workers is not None and args.workers < 0:
        parser.error("--workers must be nonnegative")
    if args.eval_batch_size is not None and (args.eval_batch_size < 1 or args.benchmark_batches is not None):
        parser.error("--eval-batch-size must be positive and requires a training run with validation")
    if args.cpu_threads is not None and args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if args.progress_every < 0:
        parser.error("--progress-every must be nonnegative")
    if args.benchmark_batches is not None and (args.benchmark_batches < 1 or args.resume or args.stop_after is not None):
        parser.error("Benchmark batches must be positive and cannot be combined with --resume or --stop-after")
    return args


def main() -> int:
    args = _parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_name = config["model"]
    dino = model_name in {"dinov3_vitl16_linear", "dinov3_vitl16_fusion"}
    finetune = config.get("fine_tuning")
    if finetune is not None and model_name != "dinov3_vitl16_fusion":
        raise ValueError("Partial fine-tuning requires the DINOv3 fusion model")
    if (finetune is not None) != (args.init_checkpoint is not None):
        raise ValueError("--init-checkpoint is required for partial fine-tuning and its resume")
    reset_blocks = args.ssl_blocks is not None or args.official_last_blocks
    if reset_blocks and (finetune is None or finetune["train_last_blocks"] != 4):
        raise ValueError("SSL initialization and its control require exactly four trainable encoder blocks")
    if (not dino and model_name != "resnet34_unet") or config["optimizer"] != "adamw":
        raise ValueError("Use a supported ResNet34 or DINOv3 model and AdamW optimizer")
    benchmark = args.benchmark_batches is not None
    if dino and (args.mode != "baseline" or args.dinov3_repo is None or args.dinov3_weights is None):
        raise ValueError("DINOv3 requires --mode baseline, --dinov3-repo, and --dinov3-weights")
    if not dino and (benchmark or args.dinov3_repo is not None or args.dinov3_weights is not None):
        raise ValueError("DINOv3 options require a DINOv3 config")
    if (config["num_classes"], config["ignore_index"]) != (3, 255):
        raise ValueError("The frozen mapping uses three classes and ignore ID 255")
    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
    device, precision = _device_precision(args.device, args.precision or config["training"]["precision"])
    print(f"Preparing {args.mode} run on {device} ({precision})", flush=True)
    seed_training(config["seed"])
    data_config = config["data"]
    prep = replace(load_preprocessing_config(data_config["preprocessing_profile"]),
                   mode=data_config["mode"], size=config["image_size"], seed=config["seed"])
    workers = args.workers if args.workers is not None else config["training"]["workers"]
    run_dir = args.run_dir.resolve() if args.run_dir is not None else None
    root = (args.data_root or load_settings().dataset_root).resolve()
    if run_dir is not None and run_dir.is_relative_to(root):
        raise ValueError("Place checkpoints and results outside the raw dataset")
    provenance = {"mode": args.mode, "config": config, "preprocessing": asdict(prep)}
    native_target = None
    eval_set = None
    if args.mode == "tiny":
        tiny = config["tiny"]
        bank = args.tiny_bank or PROJECT_ROOT / tiny["bank"]
        train_set = TinyPatches(bank, size=config["image_size"], mean=prep.mean, std=prep.std)
        eval_set = train_set
        epochs, batch_size = tiny["epochs"], tiny["batch_size"]
        evaluation = "patches"
        provenance["patch_bank"] = train_set.metadata
        provenance["patch_metadata_sha256"] = file_sha256(bank.with_suffix(".json"))
    else:
        from src.data.augmentation import load_augmentation
        from src.data.sampling import load_sampling_policy

        mapping = load_label_mapping()
        manifest = PROJECT_ROOT / data_config["manifest"]
        print("Checking frozen training image paths", flush=True)
        sampling_path = data_config.get("sampling_config", "configs/sampling.yaml")
        policy = load_sampling_policy(data_config["sampling"], PROJECT_ROOT / sampling_path) if prep.mode == "native" else None
        augmentation_path = data_config.get("augmentation_config", "configs/augmentation.yaml")
        augmentation = load_augmentation(data_config["augmentation"], PROJECT_ROOT / augmentation_path)
        train_set = CropAndWeedDataset.from_manifest(root, manifest, "train", mapping, prep,
                                                     sampling_policy=policy, augmentation=augmentation)
        epochs, batch_size = config["epochs"], config["training"]["batch_size"]
        evaluation = prep.mode
        if benchmark:
            count = min(len(train_set), args.benchmark_batches * batch_size)
            train_set = Subset(train_set, range(count))
        else:
            print("Checking frozen validation image paths", flush=True)
            eval_set = CropAndWeedDataset.from_manifest(root, manifest, "val", mapping, prep)
            if prep.mode == "whole":
                mask_paths = {pair.image_id: pair.mask_path for pair in eval_set.pairs}

                def native_target(image_id: str) -> torch.Tensor:
                    return torch.from_numpy(mapping.remap(read_mask(mask_paths[image_id]))).long()

        provenance.update(split_manifest_sha256=file_sha256(manifest), mapping_fingerprint=mapping.fingerprint,
                          release=_release_identity(root),
                          data_policy_sha256={
                              "augmentation.yaml": file_sha256(PROJECT_ROOT / augmentation_path),
                              "sampling.yaml": file_sha256(PROJECT_ROOT / sampling_path),
                          })

    loader_options = {"batch_size": batch_size, "num_workers": workers, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_set, shuffle=True, generator=torch.Generator().manual_seed(config["seed"]),
                              **loader_options)
    provenance["batch_size"] = batch_size
    run_config = TrainingConfig(
        epochs=epochs, learning_rate=config["learning_rate"], weight_decay=config["weight_decay"],
        seed=config["seed"], ce_weight=config["loss"]["cross_entropy"], dice_weight=config["loss"]["dice"],
        ignore_index=config["ignore_index"], num_classes=config["num_classes"], precision=precision,
        scheduler=config["scheduler"],
        encoder_learning_rate=finetune["encoder_learning_rate"] if finetune is not None else None,
        crop_protection_weight=config["loss"].get("crop_protection", 0.0),
    )
    if dino:
        from src.models.dinov3 import DINO_REPO_COMMIT, DINO_WEIGHT_HASH_PREFIX, DinoV3Segmentation, load_encoder

        print("Verifying the official DINOv3 ViT-L/16 weights", flush=True)
        digest = file_sha256(args.dinov3_weights)
        if not digest.startswith(DINO_WEIGHT_HASH_PREFIX):
            raise ValueError(f"Expected the ViT-L/16 LVD-1689M weights with SHA-256 prefix {DINO_WEIGHT_HASH_PREFIX}")
        provenance["dinov3"] = {"source_commit": DINO_REPO_COMMIT, "weights_sha256": digest}
        encoder = load_encoder(args.dinov3_repo)
        if not args.resume and finetune is None:
            encoder.load_state_dict(torch.load(args.dinov3_weights, map_location="cpu", weights_only=True))
        decoder = config["fusion"] if model_name == "dinov3_vitl16_fusion" else {}
        model = DinoV3Segmentation(encoder, num_classes=config["num_classes"],
                                   blocks=tuple(decoder.get("blocks", [24])),
                                   projection_channels=decoder.get("projection_channels", 128),
                                   train_last_blocks=finetune["train_last_blocks"] if finetune is not None else 0)
        spatial = None
        if "spatial_branch" in config:
            from src.models.spatial_branch import SpatialBranch

            spatial = SpatialBranch(config["spatial_branch"]["channels"], config["num_classes"])
        if finetune is not None:
            provenance["parent_checkpoint_sha256"] = file_sha256(args.init_checkpoint)
            if not args.resume:
                parent = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
                if (parent["schema_version"] != 1
                        or parent["run_fingerprint"] != finetune["parent_run_fingerprint"]
                        or parent["epochs_completed"] != finetune["parent_epoch"]):
                    raise ValueError(f"Expected parent epoch {finetune['parent_epoch']} from "
                                     f"run {finetune['parent_run_fingerprint']}")
                if any(name.startswith("spatial_branch.") for name in parent["model"]):
                    model.spatial_branch = spatial
                model.load_state_dict(parent["model"])
                del parent
                print(f"Initialized from parent epoch {finetune['parent_epoch']} "
                      "with a fresh optimizer and schedule", flush=True)
        if reset_blocks:
            provenance["last_block_initialization"] = (
                {"ssl_checkpoint_sha256": file_sha256(args.ssl_blocks)}
                if args.ssl_blocks is not None else {"official_weights_sha256": digest}
            )
            if not args.resume:
                from src.training.masked_features import load_last_blocks

                load_last_blocks(encoder, args.dinov3_weights, args.ssl_blocks,
                                 weights_sha256=digest, manifest_sha256=provenance["split_manifest_sha256"])
                print("Loaded final four blocks for the matched SSL comparison", flush=True)
        model.spatial_branch = spatial
        if config.get("spatial_skip", False):
            from src.models.spatial_branch import SpatialSkipDecoder

            model.spatial_skip = SpatialSkipDecoder(decoder["projection_channels"] * len(decoder["blocks"]),
                                                    config["spatial_branch"]["channels"], config["num_classes"])
    else:
        if args.resume:
            print("Building model for checkpoint resume", flush=True)
        else:
            print(f"Building model with encoder weights {config['weights']}", flush=True)
        model = ResNet34UNet(num_classes=config["num_classes"], weights=None if args.resume else config["weights"],
                             decoder_channels=config["decoder_channels"])
    if benchmark:
        measurements = benchmark_training(model, train_loader, device=device, config=run_config)
        print(json.dumps({**measurements, "provenance": provenance}, indent=2, allow_nan=False))
        return 0

    eval_batch_size = args.eval_batch_size or batch_size
    eval_loader = DataLoader(eval_set, shuffle=False, **{**loader_options, "batch_size": eval_batch_size})
    if args.eval_batch_size is not None:
        print(f"Validation batch size {eval_batch_size}; training batch size {batch_size}", flush=True)
    print(f"{args.mode} on {device}, {precision}, {len(train_set)} training items, {len(eval_set)} evaluation items",
          flush=True)
    summary = run_training(model, train_loader, device=device, run_dir=run_dir, config=run_config,
                           provenance=provenance, eval_loader=eval_loader, evaluation=evaluation,
                           resume=args.resume, stop_after=args.stop_after, native_target=native_target,
                           progress_every=args.progress_every)
    print(f"Completed {summary['epochs_completed']} of {summary['total_epochs']} epochs. Reports at {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
