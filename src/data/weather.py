"""Deterministic synthetic weather for validation-only robustness checks."""

import hashlib

import numpy as np

from src.data.dataset import CropAndWeedDataset


def shift_weather(rgb: np.ndarray, condition: str, image_id: str) -> np.ndarray:
    image = rgb.astype(np.float32)
    if condition == "haze":
        shifted = 0.8 * image + 0.2 * 235
    elif condition == "shadow":
        seed = int.from_bytes(hashlib.sha256(image_id.encode("utf-8")).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        height, width = rgb.shape[:2]
        y = np.linspace(-0.5, 0.5, height, dtype=np.float32)[:, None]
        x = np.linspace(-0.5, 0.5, width, dtype=np.float32)[None, :]
        angle = rng.uniform(0, 2 * np.pi)
        distance = x * np.cos(angle) + y * np.sin(angle) - rng.uniform(-0.10, 0.10)
        blend = np.clip(distance / 0.04 + 0.5, 0, 1)
        shifted = image * (1 - 0.35 * blend[..., None])
    else:
        raise ValueError(f"Unknown weather condition {condition!r}")
    return np.rint(shifted).astype(np.uint8)


class WeatherValidationDataset(CropAndWeedDataset):
    def __init__(self, pairs, mapping, config, condition):
        super().__init__(pairs, "val", mapping, config)
        self.condition = condition

    def _read_pair(self, index):
        if self._cache is not None and self._cache[0] == index:
            return self._cache[1], self._cache[2]
        rgb, mask = super()._read_pair(index)
        rgb = shift_weather(rgb, self.condition, self.pairs[index].image_id)
        self._cache = (index, rgb, mask)
        return rgb, mask
