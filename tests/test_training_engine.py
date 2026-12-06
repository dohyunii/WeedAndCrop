"""Exercise deterministic resume and native-resolution validation on CPU."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.tiling import iter_tiles
from src.models.objectives import SegmentationLoss
from src.training.engine import TrainingConfig, _evaluate, run_training, seed_training


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


class TinySegmentation(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(3, 8, 1)
        self.decoder = nn.Sequential(nn.Dropout(0.1), nn.Conv2d(8, 3, 1))

    def forward(self, image):
        return self.decoder(torch.relu(self.encoder(image)))


def _patch_loaders():
    patches = []
    base = torch.arange(30).reshape(5, 6).remainder(3)
    for shift in range(5):
        mask = base.roll(shift, dims=1)
        image = nn.functional.one_hot(mask, 3).permute(2, 0, 1).float()
        mask[0, 0] = 255
        patches.append({"image": image, "mask": mask})
    train = DataLoader(patches, batch_size=2, shuffle=True, generator=torch.Generator())
    evaluate = DataLoader(patches, batch_size=2)
    return train, evaluate


def _run(directory: Path, config: TrainingConfig, *, resume=False, stop_after=None, provenance=None):
    seed_training(config.seed)
    model = TinySegmentation()
    train, evaluate = _patch_loaders()
    return run_training(model, train, device="cpu", run_dir=directory, config=config,
                        provenance=provenance or {"split": "synthetic"}, eval_loader=evaluate,
                        stop_after=stop_after, resume=resume)


def test_partial_run_resumes_to_same_weights_and_schedule(tmp_path):
    config = TrainingConfig(epochs=5, learning_rate=0.10, seed=31)
    uninterrupted = _run(tmp_path / "complete", config)
    partial = _run(tmp_path / "partial", config, stop_after=2)
    assert partial["epochs_completed"] == 2
    assert partial["total_epochs"] == 5
    assert partial["final"]["train"]["gradient_norms"]["encoder"] > 0
    assert partial["final"]["train"]["gradient_norms"]["decoder"] > 0

    resumed = _run(tmp_path / "partial", config, resume=True)
    assert resumed["epochs_completed"] == 5
    assert resumed["best_weed_iou"] == uninterrupted["best_weed_iou"]
    assert resumed["final"]["validation"]["loss"] < resumed["initial_validation"]["loss"]
    assert resumed["final"]["validation"]["valid_pixels"] == 145
    assert resumed["final"]["validation"]["confusion_matrix"] == uninterrupted["final"]["validation"]["confusion_matrix"]
    continuous_state = torch.load(tmp_path / "complete" / "last.pt", weights_only=True)
    resumed_state = torch.load(tmp_path / "partial" / "last.pt", weights_only=True)
    for key, weight in continuous_state["model"].items():
        torch.testing.assert_close(weight, resumed_state["model"][key], rtol=0, atol=0)
    assert [row["learning_rate"] for row in continuous_state["history"]] == [
        row["learning_rate"] for row in resumed_state["history"]
    ]
    best = torch.load(tmp_path / "partial" / "best.pt", weights_only=True)
    assert best["epochs_completed"] == resumed["best_epoch"]
    assert json.loads((tmp_path / "partial" / "summary.json").read_text()) == resumed


def test_resume_checks_provenance_and_recovers_latest_best(tmp_path):
    config = TrainingConfig(epochs=3, learning_rate=0.01)
    original = _run(tmp_path, config, stop_after=1)
    assert original["best_epoch"] == 1
    checkpoint = (tmp_path / "last.pt").read_bytes()
    with pytest.raises(ValueError, match="provenance"):
        _run(tmp_path, config, resume=True, provenance={"split": "different"})
    with pytest.raises(ValueError, match="configuration"):
        _run(tmp_path, replace(config, epochs=4), resume=True)
    with pytest.raises(FileExistsError, match="artifacts"):
        _run(tmp_path, config)
    assert (tmp_path / "last.pt").read_bytes() == checkpoint
    (tmp_path / "best.pt").unlink()
    recovered = _run(tmp_path, config, resume=True, stop_after=1)
    assert recovered == original
    assert (tmp_path / "best.pt").read_bytes() == checkpoint


def test_retry_before_first_completed_epoch_reuses_matching_config(tmp_path):
    config = TrainingConfig(epochs=3, learning_rate=0.01)
    original = _run(tmp_path, config, stop_after=1)
    for name in ("last.pt", "best.pt", "history.json", "summary.json"):
        (tmp_path / name).unlink()
    with pytest.raises(ValueError, match="provenance"):
        _run(tmp_path, config, provenance={"split": "different"})
    retried = _run(tmp_path, config, stop_after=1)
    assert retried["initial_validation"] == original["initial_validation"]
    assert retried["final"]["validation"] == original["final"]["validation"]


def test_tiled_validation_counts_each_native_pixel_once():
    samples = []
    expected = torch.zeros((3, 3), dtype=torch.long)
    for index, shape in enumerate(((5, 7), (3, 5))):
        true = torch.arange(shape[0] * shape[1]).reshape(shape).remainder(3)
        prediction = true.clone()
        prediction[0, 1] = 2  # crop mistaken as weed
        true[0, 0] = 255
        for target, label in zip(true.flatten(), prediction.flatten(), strict=True):
            if target != 255:
                expected[target, label] += 1
        for tile in iter_tiles(shape, 4, overlap=0.5):
            region = tile.source_slices(shape)
            patch = true[region]
            rows, columns = patch.shape
            image = torch.zeros((3, 4, 4))
            image[:, :rows, :columns] = nn.functional.one_hot(prediction[region], 3).permute(2, 0, 1) * 6
            target = torch.full((4, 4), 255, dtype=torch.long)
            target[:rows, :columns] = patch
            samples.append({"image_id": f"native-{index}", "image": image, "mask": target,
                            "native_size": torch.tensor(shape), "valid_size": torch.tensor((rows, columns)),
                            "source_offset": torch.tensor((tile.top, tile.left)), "output_offset": torch.zeros(2)})

    metrics = _evaluate(nn.Identity(), DataLoader(samples, batch_size=3), torch.device("cpu"), TrainingConfig(),
                        SegmentationLoss(), "native", None)
    assert metrics["valid_pixels"] == 48
    assert metrics["confusion_matrix"] == expected.tolist()
    assert metrics["crop_to_weed_error"] == 2 / int(expected[1].sum())


def test_whole_image_validation_scores_original_targets():
    true = np.ones((4, 8), dtype=np.int64)
    true[0, 0], true[0, 1] = 2, 255
    scores = torch.zeros((3, 4, 4))
    scores[1, 1:3] = 8
    scores[2, [0, 3]] = 9  # letterbox must disappear before scoring
    sample = {"image_id": "whole", "image": scores, "mask": torch.ones((4, 4), dtype=torch.long),
              "native_size": torch.tensor((4, 8)), "valid_size": torch.tensor((2, 4)),
              "output_offset": torch.tensor((1, 0))}

    metrics = _evaluate(nn.Identity(), DataLoader([sample]), torch.device("cpu"), TrainingConfig(),
                        SegmentationLoss(), "whole", lambda _: true)
    assert metrics["confusion_matrix"] == [[0, 0, 0], [0, 30, 0], [0, 1, 0]]
    assert metrics["weed_iou"] == 0.0
    assert metrics["valid_pixels"] == 31
