"""Predict clean DINOv3 features from masked RGB patches."""

import torch
from torch.nn import functional as F


def masked_feature_loss(student, teacher, images):
    stride = student.patch_size
    batch, _, height, width = images.shape
    rows, cols = height // stride, width // stride
    patch_mask = torch.rand(batch, rows, cols, device=images.device) < 0.4
    patch_mask[:, 0, 0] = True
    pixel_mask = patch_mask.repeat_interleave(stride, dim=1).repeat_interleave(stride, dim=2)
    masked_images = images.masked_fill(pixel_mask.unsqueeze(1), 0)
    with torch.no_grad():
        target, = teacher.get_intermediate_layers(images, n=1, reshape=True, norm=True)
    predicted, = student.get_intermediate_layers(masked_images, n=1, reshape=True, norm=True)
    distance = 1 - F.cosine_similarity(predicted.float(), target.float(), dim=1)
    return distance.masked_select(patch_mask).mean()


def load_last_blocks(encoder, official_weights, ssl_checkpoint, *, weights_sha256, manifest_sha256):
    """Replace the same four parent blocks in either supervised comparison arm."""
    path = official_weights if ssl_checkpoint is None else ssl_checkpoint
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    count = len(encoder.blocks)
    if ssl_checkpoint is None:
        blocks = {}
        for index in range(count - 4, count):
            prefix = f"blocks.{index}."
            for key, value in checkpoint.items():
                if key.startswith(prefix):
                    blocks[f"{index - count + 4}.{key[len(prefix):]}"] = value
    else:
        if (checkpoint["weights_sha256"] != weights_sha256
                or checkpoint["manifest_sha256"] != manifest_sha256):
            raise ValueError("SSL checkpoint must use the same official weights and frozen split")
        blocks = checkpoint["blocks"]
    if not all(torch.isfinite(tensor).all() for tensor in blocks.values()):
        raise ValueError("Found nonfinite values in the initial encoder blocks")
    encoder.blocks[-4:].load_state_dict(blocks, strict=True)
