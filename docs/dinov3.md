# E06 Frozen DINOv3 linear head

E06 compares frozen DINOv3 ViT-L/16 with the epoch 24 ResNet34 U-Net baseline on the frozen CropAndWeed validation split. The baseline scored 66.10% Weed IoU, 81.44% weed recall, and 12.34% crop-to-weed error.

The encoder uses Meta's ViT-L/16 LVD-1689M weights. The linear head classifies the final block's normalized 32 × 32 spatial grid for each 512 × 512 tile. The official API keeps CLS and all four storage tokens in attention and returns only the spatial tokens to the head. The training loss operates on bilinearly upsampled pixel logits, and validation uses the baseline's native-grid tiling and pooling. The data split, class mapping, uniform crops, disabled augmentation, loss, batch size four, and 30-epoch schedule match the baseline. BF16 is used for the DINOv3 run. [Official DINOv3 code and weights](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751)

## Set up on Backend.AI

1. Request access to Meta's weights and download `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`. The project loads the original Meta `.pth` file and verifies the SHA-256 prefix. The DINOv3 license requires acknowledging use in published research and supplying the license agreement if redistributing covered materials. [Meta weights request](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) · [DINOv3 license](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md)
2. Upload `cropandweed_e06_dinov3.zip` to the root of the private `cropandweed` storage folder. Create a `weights` subfolder there and upload the `.pth` file into it, using SFTP for the large file. Allow about 6 GiB of additional storage for the official weights, both run checkpoints, and checkpoint writes in progress.
3. Start or reopen the interactive CUDA PyTorch session with `cuda02-medium` and mount `cropandweed` read/write. In its terminal, extract the code and clone the pinned upstream source. The following assumes the source has yet to be cloned.

```bash
cd /home/work/cropandweed
python -m zipfile -e cropandweed_e06_dinov3.zip .
git clone https://github.com/facebookresearch/dinov3.git meta_dinov3
git -C meta_dinov3 checkout --detach 6876159a11b4df116f30f667f8c9888617df0751
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(), torch.__version__)'
```

## Run the 16-batch GPU benchmark

The benchmark uses up to 64 crops from the frozen training split. It reports real data-loading and training throughput, peak allocated and reserved CUDA memory, and head gradient norms. It writes no checkpoints. The command saves console output to `e06_benchmark.log`. Send that log for review before the full training run.

```bash
set -o pipefail
python -u -m scripts.train_baseline --mode baseline --config configs/dinov3.yaml \
  --data-root data/raw/cropandweed --device cuda \
  --dinov3-repo meta_dinov3 \
  --dinov3-weights weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \
  --benchmark-batches 16 2>&1 | tee e06_benchmark.log
```

## Start the full run after benchmark review

Use the same inputs and settings and replace `--benchmark-batches 16` with `--run-dir dinov3_linear_v1 --progress-every 250`. For the first full-data check, also add `--stop-after 1`. That writes the first checkpoint and measures a full validation pass while retaining the 30-epoch schedule. To continue, remove `--stop-after 1` and add `--resume`. The run selects `best.pt` by validation Weed IoU and records `history.json` and `summary.json` in `dinov3_linear_v1`.

## E07 frozen multi-layer fusion

E07 compares against the E06 epoch 18 result of 75.24% validation Weed IoU and 0.72% crop-to-weed error. The encoder stays frozen and starts from the same Meta weights. E07 projects the normalized spatial grids from blocks 6, 12, 18, and 24 to 128 channels each, concatenates them, and learns a small convolutional decoder. All four grids have the same spatial resolution. The split, loss, batch size, BF16 precision, and 30-epoch schedule match E06.

Upload `cropandweed_e07_dinov3.zip` to `cropandweed` and reuse the E06 storage mount, source checkout, and weights. Allow roughly 5 GiB of additional storage for E07 checkpoints and temporary writes.

```bash
cd /home/work/cropandweed
python -m zipfile -e cropandweed_e07_dinov3.zip .
set -o pipefail
python -u -m scripts.train_baseline --mode baseline --config configs/dinov3_fusion.yaml \
  --data-root data/raw/cropandweed --device cuda \
  --dinov3-repo meta_dinov3 \
  --dinov3-weights weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \
  --benchmark-batches 16 2>&1 | tee e07_benchmark.log
```

Send `e07_benchmark.log` for review. After the benchmark, use `--run-dir dinov3_fusion_v1 --progress-every 250 --stop-after 1` in place of `--benchmark-batches 16` for the full-data pilot and log to `e07_training.log`.

## E08 partial fine-tuning

E08 starts from E07 epoch 20, keeps the fusion decoder, and trains encoder blocks 21–24 with a learning rate of 0.00001. The decoder uses 0.0001. E08 starts a fresh 10-epoch cosine schedule with the same frozen split, loss, BF16 precision, and training batch size four.

Upload `cropandweed_e08_dinov3.zip` to `cropandweed`. Keep E07's `best.pt` and the official weights in place. Allow about 7 GiB of additional storage for E08 checkpoints and temporary writes. In the `cuda02-medium` terminal, run:

```bash
cd /home/work/cropandweed
python -m zipfile -e cropandweed_e08_dinov3.zip .
set -o pipefail
python -u -m scripts.train_baseline --mode baseline --config configs/dinov3_finetune.yaml \
  --data-root data/raw/cropandweed --device cuda \
  --dinov3-repo meta_dinov3 \
  --dinov3-weights weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \
  --init-checkpoint dinov3_fusion_v1/best.pt --benchmark-batches 16 \
  2>&1 | tee e08_benchmark.log
```

Send the benchmark log to check memory, throughput, and encoder and decoder gradients before the full-data pilot. Use a separate `dinov3_finetune_v1` run directory for training.

## E09 larger native tiles

E09 starts from E08 epoch 8 and uses 768 × 768 tiles for training and validation with the same native pixel scale. It keeps batch size four, four workers, BF16, the last four trainable blocks, and the E08 learning rates on a fresh 10-epoch schedule. A continued 512-pixel run from the same checkpoint would be needed to isolate the effect of tile size from extra training.

Upload `cropandweed_e09_dinov3.zip` to `cropandweed` and extract it over the E08 training code. Keep the E08 checkpoint and the official weights in place. Run the 16-batch benchmark in a `cuda02-medium` session with the same mount:

```bash
cd /home/work/cropandweed
set -o pipefail
python -m zipfile -e cropandweed_e09_dinov3.zip . && \
python -u -m scripts.train_baseline --mode baseline --config configs/dinov3_768.yaml \
  --data-root data/raw/cropandweed --device cuda \
  --dinov3-repo meta_dinov3 \
  --dinov3-weights weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \
  --init-checkpoint dinov3_finetune_v1/best.pt --benchmark-batches 16 \
  2>&1 | tee e09_benchmark.log
```

Review the benchmark before a full-data pilot. Start validation with a conservative batch size because the larger tiles also use more DataLoader shared memory.

## E11 crop-protection loss

Both arms start from E10 epoch 5, including its trained CNN branch, with fresh optimizers and identical 10-epoch schedules. The control uses CE plus Dice. The crop-protection arm adds 0.5 times the mean predicted weed probability on ground-truth crop pixels. The added term is zero on batches without crop pixels and excludes ignored pixels.

Upload `cropandweed_e11_dinov3.zip` and extract it over the E10 code. Run both 16-batch checks from `cropandweed` on the A5000:

```bash
set -o pipefail
for arm in control protection; do
  python -u -m scripts.train_baseline --mode baseline --config "configs/dinov3_crop_${arm}.yaml" \
    --data-root data/raw/cropandweed --device cuda --dinov3-repo meta_dinov3 \
    --dinov3-weights weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \
    --init-checkpoint dinov3_spatial_v1/best.pt --benchmark-batches 16 \
    2>&1 | tee "e11_${arm}_benchmark.log" || break
done
```

For the full-data runs, use separate run directories and keep batch sizes and validation settings matched. Plan about 14 GiB of additional storage for the two runs' checkpoints and temporary files. Compare Weed IoU, weed recall, and crop-to-weed error on the frozen validation split, then measure boundary F1 and small-component recall for both selected checkpoints.

After epoch 1, test a larger validation batch with `--resume --stop-after 2 --eval-batch-size 8`. The training batch stays at four and validation still covers the same native-grid tiles in order. Compare recorded full-epoch times and validation health before using the override for later epochs.
