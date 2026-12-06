"""Read a fixed, manifest-bound training patch bank for overfit diagnostics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from src.data.preprocessing import normalize_image


def file_sha256(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class TinyPatches:
    """A fixed uint8 RGB and target archive with a separate provenance manifest."""

    def __init__(self, path: Path, *, size: int, mean: tuple[float, ...], std: tuple[float, ...]):
        path = Path(path)
        self.metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if (self.metadata.get("schema_version") != 1 or self.metadata.get("split") != "train"
                or self.metadata.get("bank_sha256") != file_sha256(path)):
            raise ValueError("Patch bank does not match its training provenance")
        with np.load(path, allow_pickle=False) as data:
            self.images = data["images"]
            self.masks = data["masks"]
        self.rows = self.metadata["patches"]
        count = len(self.rows)
        if (not count or self.images.shape != (count, size, size, 3) or self.masks.shape != (count, size, size)
                or self.images.dtype != np.uint8 or self.masks.dtype != np.uint8):
            raise ValueError(f"Expected {count} aligned RGB and ID arrays at {size} x {size}")
        if not set(np.unique(self.masks)) <= {0, 1, 2, 255}:
            raise ValueError("Patch bank has unexpected target IDs")
        if self.metadata.get("size") != size:
            raise ValueError("Patch bank size differs from its metadata")
        self.mean, self.std = mean, std

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return {"image_id": self.rows[index]["image_id"],
                "image": normalize_image(self.images[index], self.mean, self.std),
                "mask": self.masks[index].astype(np.int64)}
