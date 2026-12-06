"""Train a segmentation model with pooled metrics and epoch-level resume."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from src.data.preprocessing import ResizeGeometry, restore_logits
from src.data.tiling import LogitBlender, Tile
from src.models.objectives import SegmentationLoss, confusion_matrix, segmentation_metrics


@dataclass(frozen=True)
class TrainingConfig:
    """Optimization settings shared by CPU smoke checks and the GPU baseline."""

    epochs: int = 30
    learning_rate: float = 0.0003
    weight_decay: float = 0.01
    seed: int = 42
    ce_weight: float = 1.0
    dice_weight: float = 1.0
    ignore_index: int = 255
    num_classes: int = 3
    precision: str = "fp32"
    scheduler: str = "cosine"
    max_grad_norm: float | None = None
    encoder_learning_rate: float | None = None
    crop_protection_weight: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.epochs, int) or isinstance(self.epochs, bool) or self.epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if self.encoder_learning_rate is not None and not 0 < self.encoder_learning_rate < self.learning_rate:
            raise ValueError("encoder_learning_rate must be positive and lower than learning_rate")
        if not math.isfinite(self.crop_protection_weight) or self.crop_protection_weight < 0:
            raise ValueError("crop_protection_weight must be finite and nonnegative")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if not isinstance(self.seed, int) or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if not isinstance(self.num_classes, int) or self.num_classes <= 0:
            raise ValueError("num_classes must be a positive integer")
        if not isinstance(self.ignore_index, int) or 0 <= self.ignore_index < self.num_classes:
            raise ValueError("ignore_index must be an integer outside the modeled classes")
        if self.precision not in {"fp32", "bf16", "fp16"}:
            raise ValueError("precision must be fp32, bf16, or fp16")
        if self.scheduler not in {"cosine", "none"}:
            raise ValueError("scheduler must be cosine or none")
        if self.max_grad_norm is not None and (not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0):
            raise ValueError("max_grad_norm must be finite and positive")


def seed_training(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch before creating the model and loaders."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class _LossMeans:
    """Average objective values weighted by the number of valid target pixels."""

    def __init__(self) -> None:
        self.totals = dict.fromkeys(("loss", "cross_entropy", "dice_loss"), 0.0)
        self.pixels = 0

    def add(self, parts: dict[str, Tensor], pixels: int) -> None:
        for key in self.totals:
            value = float(parts[key].detach())
            if not math.isfinite(value):
                raise FloatingPointError(f"Nonfinite {key}")
            self.totals[key] += value * pixels
        self.pixels += pixels

    def result(self) -> dict[str, Any]:
        averages = {key: total / self.pixels if self.pixels else None for key, total in self.totals.items()}
        return {**averages, "valid_pixels": self.pixels}


def _forward(model: nn.Module, image: Tensor, device: torch.device, config: TrainingConfig) -> Tensor:
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(config.precision)
    image = image.to(device, dtype=torch.float32, non_blocking=True)
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
        logits = model(image)
    expected = (image.shape[0], config.num_classes, image.shape[-2], image.shape[-1])
    if logits.shape != expected:
        raise ValueError(f"Model produced logits {tuple(logits.shape)} for input {tuple(image.shape)}; expected {expected}")
    return logits.float()


def _first_gradient_norms(model: nn.Module, total: float) -> dict[str, float | None]:
    groups = {"encoder": [], "decoder": []}
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            groups["encoder" if name.startswith("encoder.") else "decoder"].append(parameter.grad.detach().norm())
    return {"total": total, **{name: float(torch.stack(norms).norm()) if norms else None
                               for name, norms in groups.items()}}


def _train_epoch(model: nn.Module, loader: DataLoader, device: torch.device, config: TrainingConfig,
                 criterion: SegmentationLoss, optimizer: torch.optim.Optimizer,
                 scaler: torch.amp.GradScaler, progress_every: int = 0) -> dict[str, Any]:
    model.train()
    means = _LossMeans()
    first_gradient = None
    steps = ignored_batches = skipped_overflow = 0
    for index, batch in enumerate(loader, 1):
        target = batch["mask"].to(device, dtype=torch.long, non_blocking=True)
        valid = int(target.ne(config.ignore_index).sum())
        if not valid:
            ignored_batches += 1
            continue
        optimizer.zero_grad(set_to_none=True)
        parts = criterion.components(_forward(model, batch["image"], device, config), target)
        means.add(parts, valid)
        scaler.scale(parts["loss"]).backward()
        scaler.unscale_(optimizer)
        gradients = [parameter.grad.detach().norm() for parameter in model.parameters() if parameter.grad is not None]
        if not gradients:
            raise RuntimeError("The training loss did not produce any parameter gradients")
        norm = float(torch.stack(gradients).norm())
        if not math.isfinite(norm):
            if not scaler.is_enabled():
                raise FloatingPointError("Nonfinite model gradient")
            scaler.update()
            skipped_overflow += 1
            continue
        if first_gradient is None:
            first_gradient = _first_gradient_norms(model, norm)
        if config.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        steps += 1
        if progress_every and index % progress_every == 0:
            print(f"Training batch {index}/{len(loader)}", flush=True)
    if not steps:
        raise RuntimeError("No optimizer steps completed in this epoch; check the masks and precision settings")
    return {**means.result(), "optimizer_steps": steps, "ignored_batches": ignored_batches,
            "overflow_batches": skipped_overflow, "gradient_norms": first_gradient}


class _NativeFrame:
    """Reassemble one contiguous group of evaluation tiles."""

    def __init__(self, size: tuple[int, int], num_classes: int) -> None:
        self.blender = LogitBlender(size, num_classes)
        self.labels = np.empty(size, dtype=np.int64)
        self.assigned = np.zeros(size, dtype=bool)
        self.origins: set[tuple[int, int]] = set()

    def add(self, origin: tuple[int, int], valid_size: tuple[int, int], logits: np.ndarray, target: np.ndarray) -> None:
        tile = Tile(origin[0], origin[1], target.shape[0], target.shape[1])
        region = tile.source_slices(self.blender.image_size)
        shape = tuple(part.stop - part.start for part in region)
        if origin in self.origins or shape != valid_size:
            raise ValueError("Repeated tile or invalid native tile coverage metadata")
        self.origins.add(origin)
        incoming = target[:shape[0], :shape[1]]
        overlaps = self.assigned[region]
        if np.any(self.labels[region][overlaps] != incoming[overlaps]):
            raise ValueError("Overlapping native tiles disagree on the target labels")
        self.labels[region] = incoming
        self.assigned[region] = True
        self.blender.add(tile, logits)

    def finish(self) -> tuple[Tensor, Tensor]:
        scores = self.blender.finalize()
        return torch.from_numpy(scores).unsqueeze(0), torch.from_numpy(self.labels).unsqueeze(0)


def _pair(values: Tensor) -> tuple[int, int]:
    row, column = values.tolist()
    return int(row), int(column)


@torch.inference_mode()
def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device, config: TrainingConfig,
              criterion: SegmentationLoss, mode: str,
              native_target: Callable[[str], np.ndarray | Tensor] | None, progress_every: int = 0,
              on_image: Callable[[str, Tensor, Tensor], None] | None = None) -> dict[str, Any]:
    model.eval()
    means = _LossMeans()
    counts = torch.zeros((config.num_classes, config.num_classes), dtype=torch.long)
    frame = None
    current_id = None
    visited: set[str] = set()
    fp32_config = replace(config, precision="fp32")
    fp32_retries = 0

    def accumulate(logits: Tensor, target: Tensor, image_id: str | None = None) -> None:
        if on_image is not None and image_id is not None:
            on_image(image_id, logits[0].argmax(dim=0), target[0])
        valid = int(target.ne(config.ignore_index).sum())
        if valid:
            means.add(criterion.components(logits, target), valid)
            counts.add_(confusion_matrix(logits, target, num_classes=config.num_classes,
                                         ignore_index=config.ignore_index).cpu())

    for index, batch in enumerate(loader, 1):
        if progress_every and index % progress_every == 0:
            print(f"Validation batch {index}/{len(loader)}", flush=True)
        logits = _forward(model, batch["image"], device, config)
        if not torch.isfinite(logits).all():
            if config.precision != "fp32":
                fp32_retries += 1
                print(f"Validation batch {index}: retrying nonfinite mixed-precision logits in FP32", flush=True)
                logits = _forward(model, batch["image"], device, fp32_config)
            if config.precision == "fp32" or not torch.isfinite(logits).all():
                raise FloatingPointError(f"Nonfinite logits in validation batch {index} after FP32 evaluation")
        if mode == "patches":
            accumulate(logits, batch["mask"].to(device, dtype=torch.long, non_blocking=True))
            continue
        for i, (image_id, scores) in enumerate(zip(batch["image_id"], logits.cpu().numpy(), strict=True)):
            size = _pair(batch["native_size"][i])
            valid_size = _pair(batch["valid_size"][i])
            if mode == "whole":
                if image_id in visited:
                    raise ValueError("Whole-image validation emitted the same image more than once")
                visited.add(image_id)
                top, left = _pair(batch["output_offset"][i])
                geometry = ResizeGeometry(size, valid_size, scores.shape[-2:], top, left)
                labels = torch.as_tensor(native_target(image_id), dtype=torch.long, device="cpu")
                if labels.shape != size:
                    raise ValueError(f"Native target for {image_id} has shape {tuple(labels.shape)}; expected {size}")
                restored = torch.from_numpy(restore_logits(scores, geometry))
                accumulate(restored.unsqueeze(0), labels.unsqueeze(0), image_id)
            else:
                if image_id != current_id:
                    if frame is not None:
                        accumulate(*frame.finish(), current_id)
                    if image_id in visited:
                        raise ValueError("Native validation tiles must be grouped in image order")
                    visited.add(image_id)
                    frame = _NativeFrame(size, config.num_classes)
                    current_id = image_id
                if frame.blender.image_size != size or _pair(batch["output_offset"][i]) != (0, 0):
                    raise ValueError("Inconsistent native tile geometry")
                origin = _pair(batch["source_offset"][i])
                frame.add(origin, valid_size, scores, batch["mask"][i].numpy())
    if frame is not None:
        accumulate(*frame.finish(), current_id)
    return {**means.result(), **segmentation_metrics(counts), "confusion_matrix": counts.tolist(),
            "fp32_retry_batches": fp32_retries}


def _rng_state(loader: DataLoader, device: torch.device) -> dict[str, Any]:
    algorithm, keys, position, has_gauss, gauss = np.random.get_state()
    return {
        "python": random.getstate(), "numpy": (algorithm, keys.tolist(), position, has_gauss, gauss),
        "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        "loader": loader.generator.get_state() if loader.generator is not None else None,
    }


def _restore_rng(state: dict, loader: DataLoader, device: torch.device) -> None:
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, gauss = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, gauss))
    torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda" and state["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if (loader.generator is None) != (state["loader"] is None):
        raise ValueError("The training loader generator configuration changed on resume")
    if loader.generator is not None:
        loader.generator.set_state(state["loader"])


@contextmanager
def _run_lock(directory: Path) -> Iterator[None]:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".training.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Cannot lock training directory {directory}") from error
        yield


def _publish(path: Path, write: Callable[[Path], Any]) -> None:
    with NamedTemporaryFile(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False) as handle:
        scratch = Path(handle.name)
    try:
        write(scratch)
        scratch.replace(path)
    finally:
        scratch.unlink(missing_ok=True)


def _write_json(path: Path, value: Any) -> None:
    payload = json.dumps(value, indent=2, allow_nan=False) + "\n"
    _publish(path, lambda scratch: scratch.write_text(payload, encoding="utf-8"))


def _save_reports(directory: Path, state: dict, config: TrainingConfig, device: torch.device,
                  provenance: dict) -> dict:
    history = state["history"]
    summary = {
        "epochs_completed": state["epochs_completed"], "total_epochs": config.epochs, "device": str(device),
        "precision": config.precision, "best_epoch": state["best_epoch"], "best_weed_iou": state["best_weed_iou"],
        "initial_validation": state["initial_validation"], "final": history[-1] if history else None,
        "run_fingerprint": state["run_fingerprint"], "provenance": provenance,
    }
    _write_json(directory / "history.json", history)
    _write_json(directory / "summary.json", summary)
    return summary


def _validate_training_device(device: torch.device, config: TrainingConfig) -> None:
    if device.type not in {"cpu", "cuda"} or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Training device {device} is unavailable. Use CPU or an available CUDA runtime")
    if config.precision != "fp32" and device.type != "cuda":
        raise ValueError("Mixed precision requires a CUDA device for this runner")
    if config.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("The CUDA device does not support bfloat16. Select fp16 or fp32")


def evaluate_native(model: nn.Module, loader: DataLoader, *, device: torch.device, config: TrainingConfig,
                    on_image: Callable[[str, Tensor, Tensor], None], progress_every: int = 0) -> dict[str, Any]:
    """Evaluate reconstructed native-size predictions without training or writing checkpoints."""
    _validate_training_device(device, config)
    criterion = SegmentationLoss(cross_entropy_weight=config.ce_weight, dice_weight=config.dice_weight,
                                  ignore_index=config.ignore_index, crop_protection_weight=config.crop_protection_weight)
    return _evaluate(model.to(device), loader, device, config, criterion, "native", None, progress_every, on_image)


def _make_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.AdamW:
    params = model.parameters()
    if config.encoder_learning_rate is not None:
        encoder, decoder = [], []
        for name, param in model.named_parameters():
            if param.requires_grad:
                (encoder if name.startswith("encoder.") else decoder).append(param)
        if not encoder or not decoder:
            raise ValueError("Differential learning rates require trainable encoder and decoder parameters")
        params = [{"params": decoder}, {"params": encoder, "lr": config.encoder_learning_rate}]
    return torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)


def benchmark_training(model: nn.Module, loader: DataLoader, *, device: torch.device,
                       config: TrainingConfig) -> dict[str, Any]:
    """Measure a bounded training pass, including data loading and head updates."""
    _validate_training_device(device, config)
    model.to(device)
    criterion = SegmentationLoss(cross_entropy_weight=config.ce_weight, dice_weight=config.dice_weight,
                                  ignore_index=config.ignore_index, crop_protection_weight=config.crop_protection_weight)
    optimizer = _make_optimizer(model, config)
    scaler = torch.amp.GradScaler("cuda", enabled=config.precision == "fp16")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    metrics = _train_epoch(model, loader, device, config, criterion, optimizer, scaler)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    items = len(loader.dataset)
    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": torch.__version__,
        "precision": config.precision,
        "batch_size": loader.batch_size,
        "workers": loader.num_workers,
        "batches": len(loader),
        "items": items,
        "seconds": seconds,
        "images_per_second": items / seconds,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else None,
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "train": metrics,
    }


def run_training(model: nn.Module, train_loader: DataLoader, *, device: str | torch.device, run_dir: Path,
                 config: TrainingConfig, provenance: dict, eval_loader: DataLoader | None = None,
                 evaluation: str = "patches", native_target: Callable[[str], np.ndarray | Tensor] | None = None,
                 resume: bool = False, stop_after: int | None = None, progress_every: int = 0) -> dict[str, Any]:
    """Run training and publish resumable checkpoints after each completed epoch.

    Use patches for the overfit diagnostic and native or whole for image-level
    validation. An explicit stop epoch leaves the original schedule intact.
    """
    device = torch.device(device)
    _validate_training_device(device, config)
    if evaluation not in {"patches", "native", "whole"}:
        raise ValueError("evaluation must be patches, native, or whole")
    if evaluation == "whole" and (eval_loader is None or native_target is None):
        raise ValueError("Whole-image evaluation requires a loader and the original native target callback")
    if train_loader.persistent_workers:
        raise ValueError("Use nonpersistent workers so epoch-specific training crops reach loader workers")
    if progress_every < 0:
        raise ValueError("progress_every must be nonnegative")
    end = config.epochs if stop_after is None else stop_after
    if not isinstance(end, int) or isinstance(end, bool) or not 1 <= end <= config.epochs:
        raise ValueError("stop_after must describe a completed epoch within the configured schedule")

    identity = {"config": asdict(config), "evaluation": evaluation, "provenance": provenance}
    if config.encoder_learning_rate is None:
        del identity["config"]["encoder_learning_rate"]
    if not config.crop_protection_weight:
        del identity["config"]["crop_protection_weight"]
    serialized = json.dumps(identity, sort_keys=True, allow_nan=False).encode("utf-8")
    fingerprint = hashlib.sha256(serialized).hexdigest()
    directory = Path(run_dir)
    last, best = directory / "last.pt", directory / "best.pt"
    config_path = directory / "run_config.json"

    with _run_lock(directory):
        if not resume:
            completed = (last, best, directory / "summary.json", directory / "history.json")
            if any(path.exists() for path in completed):
                raise FileExistsError(f"Training artifacts already exist in {directory}; use resume or choose a new directory")
            # A retry before the first completed epoch can reuse its original directory.
            if config_path.is_file() and json.loads(config_path.read_text(encoding="utf-8"))["run_fingerprint"] != fingerprint:
                raise ValueError("Saved configuration or dataset provenance differs from this run")
        if resume and not last.is_file():
            raise FileNotFoundError(f"No resumable checkpoint in {directory}")

        model.to(device)
        criterion = SegmentationLoss(cross_entropy_weight=config.ce_weight, dice_weight=config.dice_weight,
                                      ignore_index=config.ignore_index,
                                      crop_protection_weight=config.crop_protection_weight)
        optimizer = _make_optimizer(model, config)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs) if config.scheduler == "cosine" else None
        scaler = torch.amp.GradScaler("cuda", enabled=config.precision == "fp16")

        def evaluate() -> dict[str, Any] | None:
            if eval_loader is None:
                return None
            return _evaluate(model, eval_loader, device, config, criterion, evaluation, native_target, progress_every)

        if resume:
            state = torch.load(last, map_location="cpu", weights_only=True)
            if state["schema_version"] != 1 or state["run_fingerprint"] != fingerprint:
                raise ValueError("Checkpoint configuration or dataset provenance differs from this run")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            if scheduler is not None:
                scheduler.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
            _restore_rng(state["rng"], train_loader, device)
            if state["best_epoch"] == state["epochs_completed"]:
                _publish(best, lambda scratch: shutil.copyfile(last, scratch))
            elif state["best_epoch"] is not None and not best.is_file():
                raise FileNotFoundError(f"The earlier best checkpoint is missing from {directory}")
        else:
            seed_training(config.seed)
            if train_loader.generator is not None:
                train_loader.generator.manual_seed(config.seed)
            state = {"schema_version": 1, "run_fingerprint": fingerprint, "epochs_completed": 0,
                     "history": [], "best_epoch": None, "best_weed_iou": None,
                     "initial_validation": evaluate() if evaluation == "patches" else None}
            _write_json(config_path, {**identity, "run_fingerprint": fingerprint})

        summary = None
        for epoch in range(state["epochs_completed"] + 1, end + 1):
            tick = perf_counter()
            if hasattr(train_loader.dataset, "set_epoch"):
                train_loader.dataset.set_epoch(epoch - 1)
            epoch_lr = optimizer.param_groups[0]["lr"]
            if progress_every:
                print(f"Starting epoch {epoch}/{config.epochs}", flush=True)
            train_metrics = _train_epoch(model, train_loader, device, config, criterion, optimizer, scaler, progress_every)
            validation = evaluate()
            if scheduler is not None:
                scheduler.step()
            result = {"epoch": epoch, "learning_rate": epoch_lr, "train": train_metrics, "validation": validation,
                      "seconds": perf_counter() - tick}
            state["history"].append(result)
            weed_iou = None if validation is None else validation["weed_iou"]
            improved = weed_iou is not None and (state["best_weed_iou"] is None or weed_iou > state["best_weed_iou"])
            if improved:
                state["best_epoch"], state["best_weed_iou"] = epoch, weed_iou
            state.update(epochs_completed=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict() if scheduler is not None else None,
                         scaler=scaler.state_dict(), rng=_rng_state(train_loader, device))
            _publish(last, lambda scratch: torch.save(state, scratch))
            if improved:
                _publish(best, lambda scratch: shutil.copyfile(last, scratch))
            summary = _save_reports(directory, state, config, device, provenance)
            weed_text = "undefined" if weed_iou is None else f"{weed_iou:.4f}"
            print(f"Epoch {epoch}/{config.epochs} | train loss {train_metrics['loss']:.4f} | evaluation weed IoU {weed_text}",
                  flush=True)

        return summary if summary is not None else _save_reports(directory, state, config, device, provenance)
