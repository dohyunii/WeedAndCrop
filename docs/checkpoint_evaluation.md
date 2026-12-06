# Native-grid checkpoint evaluation

The evaluator reads a checkpoint and its adjacent `run_config.json`. It verifies the run fingerprint, frozen split, label mapping, and release, then blends overlapping logits on the original image grid before choosing pixel labels. It supports the native-grid ResNet34 U-Net, E06 linear head, and E07 fusion head. It uses validation images and writes a separate report with optional label-ID PNG masks.

- Weed boundary F1 pools predicted and target inner-boundary pixel matches within two Euclidean pixels. Edges against ignored pixels and the image exterior do not create boundary pixels.
- Small-weed recall uses eight-connected target weed components between 1 and 256 visible pixels. A component is detected if the model predicts weed for at least half its pixels. The report also includes pooled pixel recall within these components. These are semantic components, which can merge adjacent weeds or split partially visible weeds.
- Pooled segmentation metrics use the training runner's native-grid calculation. CUDA uses the checkpoint run's precision. CPU uses FP32.

## Run a small E06 validation check on Backend.AI

Upload `cropandweed_validation_tools.zip` into `cropandweed`. Extract it into a separate directory so an active training session can continue using its current code.

```bash
cd /home/work/cropandweed
python -m zipfile -e cropandweed_validation_tools.zip validation_tools
cd validation_tools
python -u -m scripts.evaluate_checkpoint \
  --checkpoint ../dinov3_linear_v1/best.pt \
  --data-root ../data/raw/cropandweed --dinov3-repo ../meta_dinov3 \
  --output ../e06_validation_smoke --limit 3 --save-masks
```

The output includes `report.json` and three native-resolution masks with pixel IDs 0 for background, 1 for crop, and 2 for weed. The report identifies the exact images in manifest order. The three-image result checks coverage and output geometry. Use a fresh output directory and omit `--limit 3 --save-masks` for the full validation comparison. The E06 and E07 full validation reports can then be compared against each other.

## E11 held-out test

The protocol selects E11 control epoch 5 as the primary checkpoint and E11 crop protection epoch 5 as the comparison. It uses all 1,208 frozen test images and the same native-grid metrics as validation. The evaluator checks the run fingerprint and epoch before opening any test images. It records the protocol and checkpoint SHA-256 hashes in the output report.

Upload `cropandweed_e11_test.zip` to the root of `cropandweed` and extract it once over the current E11 code. Use a separate output directory for each arm.

```bash
cd /home/work/cropandweed
python -m zipfile -e cropandweed_e11_test.zip .
set -o pipefail
arm=control
python -u -m scripts.evaluate_checkpoint --split test \
  --checkpoint "dinov3_crop_${arm}_v1/best.pt" \
  --data-root data/raw/cropandweed --dinov3-repo meta_dinov3 \
  --device cuda --batch-size 4 --workers 4 --output "e11_${arm}_test" \
  2>&1 | tee "e11_${arm}_test.log"
```

Run the same evaluation with `arm=protection` on the second checkpoint. Archive each `report.json` when the log reports 1,208 test images. Keep model selection, thresholds, and metric definitions fixed after viewing test results.

## Treatment-footprint simulation

Use full validation exports that include native-grid PNGs and `report.json`. The simulator checks the frozen image order and verifies the confusion matrix before writing a result. It tests circular radii of 4, 8, and 12 native pixels on the same eight-pixel grid for every model. A predicted-crop guard vetoes spots within the footprint radius plus a 0-, 4-, or 8-pixel margin. Every radius also has an unguarded comparison.

```bash
python -u -m scripts.simulate_treatment --data-root data/raw/cropandweed \
  --masks e11_protection_validation_masks --output e11_protection_treatment_report.json
```

Compare crop contacts per proposed spot, the number of labeled crop pixels in the treated area, weed-pixel coverage, and small-region coverage. A small region is reached when the union of footprints covers at least half its labeled pixels. The simulation assumes perfect alignment between the image and footprints. It does not measure field performance or specify the physical diameter of a nozzle.

### Placement-error stress test

Use `--alignment RADIUS GUARD` with the same mask export to apply a uniform shift of 2, 4, or 8 pixels in each of the four cardinal directions. The crop guard determines the accepted spots before the shift. The evaluator keeps the planned spot count fixed, clips coverage to the available image, and reports spots touching ignored or out-of-image areas as having unknown coverage. The zero-shift result is checked against the existing simulator report.

The comparison uses the 12-pixel footprints on the previously plotted coverage frontier. Use a 4-pixel crop buffer for E11 crop protection and an 8-pixel crop buffer for small-weed sampling and skip plus standard jitter. Each arm uses the same set of offsets. These offsets are scenarios in image pixels and do not imply a measured error distribution for a physical tool.
