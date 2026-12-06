"""Build a native-grid qualitative panel from paired E11 validation exports."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
from scipy import ndimage

from src.data.dataset import load_release_split, source_path
from src.data.inventory import read_mask
from src.data.label_mapping import load_label_mapping
from src.training.patches import file_sha256


def load_export(path, manifest, expected_ids):
    with ZipFile(path) as archive:
        report = json.loads(archive.read("report.json"))
        if (report["split"] != "val" or report["epoch"] != 5 or report["images"] != expected_ids
                or report["split_manifest_sha256"] != file_sha256(manifest)):
            raise ValueError(f"Unexpected validation selection in {path}")
        masks = {}
        for image_id in expected_ids:
            with Image.open(BytesIO(archive.read(f"{image_id}.png"))) as image:
                mask = np.asarray(image)
            if mask.ndim != 2 or not np.isin(mask, (0, 1, 2)).all():
                raise ValueError(f"Invalid prediction mask for {image_id}")
            masks[image_id] = mask
    return report, masks


def highlight(rgb, labels):
    image = rgb.astype(np.float32)
    for label, color in ((1, (62, 202, 235)), (2, (255, 119, 52))):
        selected = labels == label
        image[selected] = 0.37 * image[selected] + 0.63 * np.array(color)
    return image.astype(np.uint8)


def peak_window(evidence):
    scores = ndimage.uniform_filter(evidence.astype(np.float32), size=320, mode="constant")
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    top = np.clip(y - 160, 0, evidence.shape[0] - 320)
    left = np.clip(x - 160, 0, evidence.shape[1] - 320)
    return float(scores[y, x]), (slice(top, top + 320), slice(left, left + 320))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "protection", "manifest", "data-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    mapping = load_label_mapping()
    root = args.data_root.resolve()
    rows = load_release_split(root, args.manifest, "val", mapping)[:12]
    ids = [row.image_id for row in rows]
    control_report, control = load_export(args.control, args.manifest, ids)
    protection_report, protection = load_export(args.protection, args.manifest, ids)
    if (Path(control_report["checkpoint"]).parent.name != "dinov3_crop_control_v1"
            or Path(protection_report["checkpoint"]).parent.name != "dinov3_crop_protection_v1"):
        raise ValueError("Expected the E11 control and crop-protection exports in that order")
    kinds = ("Crop errors avoided by protection", "Small weed regions missed by both", "Weed boundary missed by both")
    picks = {}
    totals = [np.zeros((3, 3), dtype=np.int64) for _ in range(2)]
    for row in rows:
        image_id = row.image_id
        target = mapping.remap(read_mask(source_path(root, row.mask_path)))
        a, b = control[image_id], protection[image_id]
        if a.shape != target.shape or b.shape != target.shape:
            raise ValueError(f"Prediction shape differs from annotation for {image_id}")
        valid = target != 255
        for matrix, pred in zip(totals, (a, b), strict=True):
            matrix += np.bincount(3 * target[valid].astype(np.int64) + pred[valid], minlength=9).reshape(3, 3)
        weed = target == 2
        components, _ = ndimage.label(weed, structure=np.ones((3, 3), dtype=bool))
        sizes = np.bincount(components.ravel())
        hits_a = np.bincount(components[a == 2], minlength=len(sizes))
        hits_b = np.bincount(components[b == 2], minlength=len(sizes))
        missed = (sizes <= 256) & (2 * hits_a < sizes) & (2 * hits_b < sizes)
        both_miss = (a != 2) & (b != 2)
        edge = weed & ~ndimage.binary_erosion(weed | ~valid, border_value=1)
        evidence = ((target == 1) & (a == 2) & (b != 2), weed & missed[components] & both_miss, edge & both_miss)
        for kind, mask in zip(kinds, evidence, strict=True):
            score, view = peak_window(mask)
            if score > 0 and (kind not in picks or score > picks[kind][0]):
                picks[kind] = (score, row, view, target[view], a[view], b[view], int(mask[view].sum()))
    for matrix, report in zip(totals, (control_report, protection_report), strict=True):
        if matrix.tolist() != report["metrics"]["confusion_matrix"]:
            raise ValueError("Prediction masks did not reproduce the exported confusion matrix")
    if not picks:
        raise ValueError("No examples met the failure criteria")

    fig, axes = plt.subplots(len(picks), 4, figsize=(10, 2.75 * len(picks)), squeeze=False)
    for axs, kind in zip(axes, (k for k in kinds if k in picks), strict=True):
        _, row, view, target, a, b, count = picks[kind]
        with Image.open(source_path(root, row.image_path)) as image:
            rgb = np.asarray(image.convert("RGB"))[view]
        for ax, panel in zip(axs, (rgb, highlight(rgb, target), highlight(rgb, a), highlight(rgb, b)), strict=True):
            ax.imshow(panel)
            ax.set_axis_off()
        axs[0].text(0, -0.035, f"{row.image_id}\n{kind}", transform=axs[0].transAxes,
                    ha="left", va="top", fontsize=8)
        print(kind, row.image_id, view, count)
    for ax, title in zip(axes[0], ("RGB", "Ground truth", "DINOv3 hybrid control", "DINOv3 crop protection"), strict=True):
        ax.set_title(title, fontsize=11)
    fig.legend(handles=[Patch(color="#3ecaeB", label="Crop"), Patch(color="#ff7734", label="Weed")],
               loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=.025, right=.975, bottom=.09, top=.92, hspace=.33, wspace=.035)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        fig.savefig(args.output.with_suffix(ext), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Verified 12 paired masks per arm. Pooled crop-to-weed errors:", *(int(m[1, 2]) for m in totals))


if __name__ == "__main__":
    main()
