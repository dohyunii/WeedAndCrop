"""Frozen Meta DINOv3 ViT-L/16 segmentation models."""

from __future__ import annotations

from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
import subprocess
import sys

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.models.spatial_branch import SpatialBranch, SpatialSkipDecoder


DINO_REPO_COMMIT = "6876159a11b4df116f30f667f8c9888617df0751"
DINO_WEIGHT_HASH_PREFIX = "8aa4cbdd"


def load_encoder(repo: Path) -> nn.Module:
    """Build the pinned LVD-1689M architecture without network or checkpoint I/O."""
    repo = repo.resolve()
    if not (repo / "hubconf.py").is_file():
        raise ValueError(f"Expected a local checkout of Meta DINOv3 at {repo}")
    version = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=False)
    if version.returncode or version.stdout.strip() != DINO_REPO_COMMIT:
        raise ValueError(f"Check out DINOv3 commit {DINO_REPO_COMMIT} in {repo}. {version.stderr.strip()}".rstrip())
    # The checkout's hubconf also imports optional evaluation tasks.
    sys.path.insert(0, str(repo))
    try:
        backbones = import_module("dinov3.hub.backbones")
    finally:
        sys.path.pop(0)
    if not Path(backbones.__file__).resolve().is_relative_to(repo):
        raise ValueError(f"DINOv3 was already imported from outside {repo}")
    return backbones.dinov3_vitl16(pretrained=False)


class DinoV3Segmentation(nn.Module):
    """Decode the last block or fuse multiple normalized spatial feature grids."""

    def __init__(self, encoder: nn.Module, num_classes: int = 3, *,
                 blocks: tuple[int, ...] = (24,), projection_channels: int = 128,
                 train_last_blocks: int = 0):
        super().__init__()
        architecture = (encoder.patch_size, encoder.embed_dim, len(encoder.blocks), encoder.n_storage_tokens)
        if architecture != (16, 1024, 24, 4):
            raise ValueError(f"Expected ViT-L/16 patch size, width, depth, and storage tokens; got {architecture}")
        if not blocks or tuple(sorted(set(blocks))) != blocks or not 1 <= blocks[0] <= blocks[-1] <= 24:
            raise ValueError("Specify distinct one-based DINOv3 blocks in increasing order, from 1 to 24")
        self.encoder = encoder.requires_grad_(False).eval()
        if not 0 <= train_last_blocks < len(encoder.blocks):
            raise ValueError("The trainable block count must leave a frozen encoder prefix")
        self.train_last_blocks = train_last_blocks
        if train_last_blocks:
            self.encoder.blocks[-train_last_blocks:].requires_grad_(True)
        self.layers = tuple(block - 1 for block in blocks)
        self.spatial_branch: SpatialBranch | None = None
        self.spatial_skip: SpatialSkipDecoder | None = None
        if len(blocks) == 1:
            self.head = nn.Conv2d(encoder.embed_dim, num_classes, kernel_size=1)
        else:
            self.projections = nn.ModuleList(
                nn.Sequential(nn.Conv2d(encoder.embed_dim, projection_channels, 1), nn.GELU())
                for _ in blocks
            )
            self.head = nn.Sequential(
                nn.Conv2d(projection_channels * len(blocks), projection_channels, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(projection_channels, num_classes, 1),
            )

    def train(self, mode: bool = True) -> DinoV3Segmentation:
        super().train(mode)
        self.encoder.eval()
        if self.train_last_blocks:
            self.encoder.blocks[-self.train_last_blocks:].train(mode)
        return self

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("DINOv3 expects a batch of RGB images shaped [B, 3, H, W]")
        height, width = images.shape[-2:]
        stride = self.encoder.patch_size
        if height < stride or width < stride or height % stride or width % stride:
            raise ValueError("DINOv3 input height and width must be positive multiples of 16")
        with (nullcontext() if self.training and self.train_last_blocks else torch.no_grad()):
            features = self.encoder.get_intermediate_layers(images, n=self.layers, reshape=True, norm=True)
        expected = (images.shape[0], self.encoder.embed_dim, height // stride, width // stride)
        if len(features) != len(self.layers) or any(grid.shape != expected for grid in features):
            raise ValueError(f"Expected {len(self.layers)} spatial DINOv3 feature grids of shape {expected}")
        if len(self.layers) == 1:
            grid = features[0]
        else:
            grid = torch.cat([project(grid) for project, grid in zip(self.projections, features, strict=True)], dim=1)
        logits = F.interpolate(self.head(grid).float(), size=(height, width), mode="bilinear", align_corners=False)
        if self.spatial_branch is not None:
            if self.spatial_skip is None:
                residual = self.spatial_branch(images).float()
            else:
                half, quarter = self.spatial_branch.features(images)
                residual = self.spatial_branch[-1](quarter).float()
                skip = self.spatial_skip(grid, half, quarter).float()
                logits = logits + F.interpolate(skip, size=(height, width), mode="bilinear", align_corners=False)
            logits = logits + F.interpolate(residual, size=(height, width), mode="bilinear", align_corners=False)
        return logits


# Preserve the existing entry point and checkpoint keys for E06.
DinoV3Linear = DinoV3Segmentation
