"""Run a bounded masked-feature adaptation pilot on frozen training images."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from src.data.dataset import load_release_split, source_path
from src.data.label_mapping import load_label_mapping
from src.data.preprocessing import normalize_image
from src.models.dinov3 import DINO_WEIGHT_HASH_PREFIX, load_encoder
from src.training.masked_features import masked_feature_loss
from src.training.patches import file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "dinov3-repo", "dinov3-weights", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=16, choices=range(1, 65), metavar="1-64")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new checkpoint path")
    root = args.data_root.resolve()
    manifest = Path("data/splits/cropandweed-v1/split_manifest.csv")
    rows = load_release_split(root, manifest, "train", load_label_mapping())
    digest = file_sha256(args.dinov3_weights)
    if not digest.startswith(DINO_WEIGHT_HASH_PREFIX):
        raise ValueError("Expected official DINOv3 ViT-L/16 weights")

    torch.manual_seed(42)
    weights = torch.load(args.dinov3_weights, map_location="cpu", weights_only=True)
    teacher = load_encoder(args.dinov3_repo).requires_grad_(False).eval()
    student = load_encoder(args.dinov3_repo).requires_grad_(False).eval()
    for encoder in (teacher, student):
        encoder.load_state_dict(weights)
        encoder.cuda()
    del weights
    blocks = student.blocks[-4:].requires_grad_(True)
    optimizer = torch.optim.AdamW(blocks.parameters(), lr=1e-5)
    rng = np.random.default_rng(42)
    selected = rng.choice(len(rows), size=args.steps, replace=False)
    losses = []
    for index in selected:
        with Image.open(source_path(root, rows[index].image_path)) as source:
            rgb = source.convert("RGB")
            left = int(rng.integers(rgb.width - 224 + 1))
            top = int(rng.integers(rgb.height - 224 + 1))
            crop = np.asarray(rgb.crop((left, top, left + 224, top + 224)))
        image = torch.from_numpy(normalize_image(crop)).unsqueeze(0).cuda()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = masked_feature_loss(student, teacher, image)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(blocks.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        print(f"Step {len(losses)}/{args.steps} | masked feature loss {losses[-1]:.5f}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as checkpoint:
        torch.save({"blocks": blocks.state_dict(), "weights_sha256": digest,
                    "manifest_sha256": file_sha256(manifest), "losses": losses,
                    "training_images": [rows[i].image_id for i in selected]}, checkpoint)
    print(f"Saved adapted final four blocks to {args.output}", flush=True)


if __name__ == "__main__":
    main()
