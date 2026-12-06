# Crop and weed semantic segmentation

This project segments background (0), crop (1), and weed (2) in CropAndWeed images. Ambiguous or excluded labels use ignore ID 255. Validation Weed IoU selects checkpoints. The primary E11 control scored **83.49% Weed IoU** on 1,208 held-out images. The matched crop-protection model reduced crop-to-weed pixel errors by **31.9%** on that test split.

## Project contents

| Task | Entry point or artifact |
| --- | --- |
| Dataset acquisition and checks | [Download](scripts/download_dataset.py), [verify](scripts/verify_dataset.py), [EDA notebook](notebooks/01_dataset_eda.ipynb) |
| Mapping, session splits, and preprocessing | [Split CLI](scripts/create_splits.py), [mapping audit](docs/label_mapping.md), [preprocessing notebook](notebooks/02_preprocessing.ipynb) |
| Train-only augmentation and sampling | [Policy audit](scripts/audit_augmentation.py), [augmentation notebook](notebooks/03_augmentation.ipynb) |
| ResNet34 and DINOv3 training | [Training CLI](scripts/train_baseline.py), [baseline notebook](notebooks/04_full_baseline_colab.ipynb), [DINOv3 guide](docs/dinov3.md) |
| Checkpoint evaluation | [Evaluation CLI](scripts/evaluate_checkpoint.py), [protocol and commands](docs/checkpoint_evaluation.md) |
| Treatment simulation and figures | [Simulator](scripts/simulate_treatment.py), [trade-off plot](scripts/plot_treatment_tradeoff.py), [placement-error plot](scripts/plot_treatment_alignment.py) |
| Results and project report | [Experiment log](docs/experiment_log.md), [report PDF](docs/final_report.pdf) |

The repository includes the report PDF and the frozen split manifest and summary. Obtain the official dataset and any pretrained weights separately. Raw data, checkpoints, and generated run outputs stay outside Git.

## Set up dependencies

Use Python 3.11 or newer and run the commands from the project directory. The local audit and tests ran on Python 3.14.7 with CPU dependencies. In Colab, install the requirements into the notebook runtime and set project and dataset paths to suit the runtime or mounted Drive.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

On Linux or macOS, activate the environment with `source .venv/bin/activate`. Open [the EDA notebook](notebooks/01_dataset_eda.ipynb) with the environment's Python kernel in Jupyter, VS Code, or Colab. The notebook uses the bounded sample when available. Select the full dataset directory and `release` scope for corpus analysis.

For training and checkpoint evaluation, use `requirements-training.txt` and a matching PyTorch and torchvision build. Install the CUDA build appropriate to your driver before running GPU commands. The DINOv3 results use BF16 on an RTX A5000. CPU mode is available for validation smoke checks. The Python dependencies cover label processing, augmentation, metrics, and plotting. DINOv3 additionally needs the pinned Meta checkout and, for training, the official ViT-L/16 LVD-1689M checkpoint obtained through Meta. [PyTorch installation](https://pytorch.org/get-started/locally/) · [DINOv3 setup](docs/dinov3.md)

## Train and evaluate

From the project root with the verified release and frozen split installed, launch the ResNet34 baseline with:

```bash
python -u -m scripts.train_baseline --mode baseline --config configs/baseline.yaml \
  --data-root data/raw/cropandweed --device cuda --precision fp16 \
  --run-dir results/baseline_v1 --progress-every 250
```

For an interrupted run with a saved `last.pt`, repeat the command with `--resume` and the same run configuration. The DINOv3 guide documents benchmark and continuation commands. E07–E11 and the follow-up configurations record their architecture, loss, sampling, and any required parent run fingerprint. Use a separate `--run-dir` for each experiment and preserve its `run_config.json` alongside `best.pt`.

```bash
python -u -m scripts.evaluate_checkpoint --split val \
  --checkpoint results/baseline_v1/best.pt --data-root data/raw/cropandweed \
  --device cuda --batch-size 4 --workers 4 --output results/baseline_validation
```

For DINOv3 evaluation, pass `--dinov3-repo` with the pinned checkout path. Use `--device cpu --limit 3` for a bounded validation smoke check or `--save-masks` to export label PNGs. Use a new output directory for each evaluation. The `--split test` command checks the locked E11 protocol and accepts only the two preselected run identities and epochs. [Full evaluation and simulation commands](docs/checkpoint_evaluation.md)

## Plan, acquire, and verify

The default settings live in [configs/data.yaml](configs/data.yaml). Use `--config` for a YAML override or `--data-root`, `--archive-dir`, and `--output-dir` on the relevant commands. Relative YAML paths are resolved against the project directory.

```text
python -m scripts.download_dataset
python -m scripts.download_dataset --probe
```

The first command reports the known source sizes and local free space. The second refreshes estimates with HTTP HEAD requests. The five TAR files and three corrected JPEGs total about **10.69 GiB**. On an empty shared volume, the initial plan estimates **21.44 GiB** for caching and staged extraction, including an allowance for metadata. Check the plan before choosing to acquire the release. [Official download host](https://vitro-testing.com/test-data/) · [Upstream setup](https://github.com/cropandweed/cropandweed-dataset/blob/e471c47971af431f4fb8d7463f6b4c9e2b3b35fa/cnw/setup.py)

```text
python -m scripts.download_dataset --download
python -m scripts.verify_dataset --scope release
python -m scripts.analyze_dataset --scope release
```

Rerun acquisition after an interrupted transfer to resume when the server validator and byte range agree. Use `--extract-only` with a complete cache containing the five official TARs and the three commit-pinned JPEGs. Use `--checksum-manifest` with a JSON mapping of asset names to expected SHA-256 hashes or a prior release manifest. The installed `.cropandweed-release.json` records the digest of each source, the official repository commit, and the release fingerprint. TAR structure and byte counts provide transport checks. The publisher's download listing supplies filenames and links, and version-to-version SHA-256 comparisons use the local manifest. [Official download host](https://vitro-testing.com/test-data/)

Use `--annotations-only` to work with the pinned 105.5 MiB annotation TAR. Use `--extract-only` if it is already cached. Annotation scope audits mask dimensions and IDs, boxes, stems, metadata, and session counts. Use subset scope when verifying paired RGB images and annotations in a smaller sample. Raw files go in `data/raw/`, verification outputs in `data/metadata/`, and EDA artifacts in `results/` by default.

```text
python -m scripts.download_dataset --annotations-only
python -m scripts.download_dataset --annotations-only --download
python -m scripts.verify_dataset --scope annotations --data-root data/raw/official_annotations --output-dir data/metadata/official_annotations
python -m scripts.analyze_dataset --scope annotations --data-root data/raw/official_annotations --output-dir results/phase1_official_annotations
python -m scripts.verify_dataset --scope subset --data-root data/raw/official_sample --output-dir data/metadata/official_sample
python -m scripts.analyze_dataset --scope subset --data-root data/raw/official_sample --output-dir results/phase1_official_sample
```

The verification command writes per-sample inventory and issue CSVs and a summary JSON. The EDA command adds raw label frequencies, class and session distributions, annotation-context tables, duplicate candidates, small-weed resolution comparisons, and PDF and PNG figures. See the [dataset report](docs/dataset_analysis.md) for measurement coverage and interpretation, and [the roadmap](ROADMAP.md) for the review gate before preprocessing.

## Phase 2 preprocessing

The [label mapping audit](docs/label_mapping.md) documents the versioned training targets, the restored fine labels, and the disputed labels assigned to ignore. Original masks remain in the source tree. The dataset derives targets through the mapping as each image is loaded.

```text
python -m scripts.download_dataset --download --range-mib 64 --download-workers 4
python -m scripts.verify_dataset --scope release --screen-duplicates --workers 8
```

The acquisition command above bounds image-archive range requests and fetches the official files concurrently. The RGB audit records exact hashes, perceptual candidates, and EXIF presence. Inspect `issues.csv` and the paired-image count even if verification returns status 1 for the previously measured zero-area boxes. Review cross-session perceptual candidates before freezing the manifest. Add verified links with `--confirmed-duplicates` and a verified `session_id,site_id` table with `--site-map` if available.

```text
python -m scripts.create_splits --inventory-dir data/metadata/cropandweed --image-hashes data/metadata/cropandweed/image_fingerprints.csv --output-dir data/splits/cropandweed-v1
python -m scripts.compare_preprocessing --manifest data/splits/cropandweed-v1/split_manifest.csv
```

The annotation-only plan under `data/splits/cropandweed-annotations-plan-v1` checks balancing and session grouping ahead of the paired audit. Training and the preprocessing comparison require a frozen manifest with matching source and label fingerprints. The comparison defaults to 256 seed-selected training images and supports `--samples 0` for the full training split.

Open [the preprocessing notebook](notebooks/02_preprocessing.ipynb) for a paired-sample geometry check. It shows both preprocessing profiles and can read a frozen training-only comparison. The [profile YAML](configs/preprocessing.yaml) sets normalization, crop size, and overlap. `CropAndWeedDataset.from_manifest` supplies normalized image arrays, integer class masks, and geometry metadata to the PyTorch default collator. Set the training epoch before constructing the iterator and use nonpersistent loader workers when updating the epoch that way.

## Phase 3 augmentation and sampling

Run the paired policy audit and open [the augmentation notebook](notebooks/03_augmentation.ipynb) to inspect the patch summaries and examples.

```text
python -m scripts.audit_augmentation
```

The audit selects 512 frozen training images by default, uses one native 512-pixel crop per image and policy, and records every requested and achieved mode. Use `--samples`, `--seed`, and `--output-dir` to reproduce other bounded audits. A validation smoke check compares deterministic tiles. The experiment output reports patch and pixel composition.

For training, pass `sampling_policy=load_sampling_policy("uniform")` and `augmentation=load_augmentation("none")` to `CropAndWeedDataset.from_manifest`. The two loaders are in `src.data.sampling` and `src.data.augmentation`. [Sampling profiles](configs/sampling.yaml) set the requested mixture and eligibility thresholds. [Augmentation profiles](configs/augmentation.yaml) independently select geometry, photometric effects, and degradation. Train with `geometric`, then `geometric_photometric`, to add one group at a time. The dataset applies both options only to training rows. Create the DataLoader iterator after calling `set_epoch` so workers start with the intended seed.

Run `python -m scripts.audit_copy_paste` for the separate, opt-in [training-only Copy-Paste pilot](docs/copy_paste.md). The pilot stores a summary and a composite gallery under `results/phase3_copy_paste/`.

## Phase 4 baseline and GPU overfit check

The [baseline config](configs/baseline.yaml) defines the ResNet34 U-Net, ImageNet initialization, uniform 512-pixel native crops, AdamW, cosine scheduling, and cross-entropy plus soft Dice. The runner records pooled confusion metrics and saves an epoch-level `last.pt` checkpoint plus the best checkpoint by Weed IoU. The full baseline evaluates validation predictions at native resolution.

Rebuild the portable bundle from this workspace with the following commands.

```text
python -m scripts.prepare_tiny
python -m scripts.package_colab
```

Open [the Phase 4 notebook](notebooks/04_baseline.ipynb) in Colab, select a GPU runtime, then upload `results/phase4_colab/cropandweed_phase4_tiny.zip` when prompted. This private bundle includes the 24 fixed training patches and their provenance. The notebook checks the GPU, runs the first epoch, reopens the checkpoint, and continues the 60-epoch diagnostic. It downloads `phase4_gpu_report.json` for review. Keep the bundle within your own project and compute account. A verified Colab PyTorch and Torchvision pair is sufficient for the tiny run. For a fresh local environment use `requirements-training.txt` with the appropriate build from the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

The 60-epoch probe completed and the full baseline was approved. Open [the full baseline notebook](notebooks/04_full_baseline_colab.ipynb) in Colab, select a GPU runtime, and upload `results/phase4_colab/cropandweed_phase4_baseline_logs.zip` when prompted. The bundle carries the frozen split and source archive SHA-256 hashes. The notebook caches the official archives and checkpoints in Drive and extracts the images to the VM. Plan for about 12 GiB free on Drive and 11 GiB in the VM. On reconnect, rerun the notebook with the same Drive folder. The last completed epoch is the resume point. The training cell streams startup and batch messages and saves them to `training.log` next to the checkpoints. The final cell exports `phase4_baseline_report.json` and keeps the checkpoints in Drive. [Colab runtime and Drive guidance](https://research.google.com/colaboratory/faq.html)

Use `RUN_TRAINING=False` if you want to cache the archives on a CPU runtime first. `EXISTING_DATASET_ROOT` accepts an already verified extraction. To rebuild the code and manifests bundle, run `python -m scripts.package_colab --mode baseline`. The command-line entry point remains `python -m scripts.train_baseline --mode baseline --device cuda --run-dir checkpoints/baseline_v1` with `--resume` for a checkpointed run. Use the same configuration and precision across sessions.

For the frozen DINOv3 ViT-L/16 comparison, follow the [E06 setup and GPU benchmark](docs/dinov3.md).

Use the dataset under the upstream noncommercial terms. Keep source files and image-containing figures in the local ignored directories. Cite the WACV 2023 CropAndWeed paper when reporting results. [Dataset license](https://github.com/cropandweed/cropandweed-dataset/blob/e471c47971af431f4fb8d7463f6b4c9e2b3b35fa/LICENCE) · [WACV paper](https://openaccess.thecvf.com/content/WACV2023/papers/Steininger_The_CropAndWeed_Dataset_A_Multi-Modal_Learning_Approach_for_Efficient_Crop_WACV_2023_paper.pdf)

## Image segmentation demo

Open `notebooks/segmentation_demo.ipynb` in Colab. Upload `notebooks/segmentation_code.zip` and the matching `best.pt` and `run_config.json` from your trained DINOv3 run. Run **Load model**, then **Choose a photo**. The trained weights are stored separately.

The editable deck and speaking script are in [presentation.pptx](docs/presentation.pptx) and [presentation_script.docx](docs/presentation_script.docx).
