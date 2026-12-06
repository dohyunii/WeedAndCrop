# Methodological decisions

## Phase 1

| Decision | Rationale |
| --- | --- |
| Store original annotation IDs and paths in audit outputs. | The upstream `CropOrWeed2` exporter maps omitted labels to its background and skips a mask when it has no mapped species. Both behaviors could hide ambiguous or omitted vegetation in this project. |
| Use the upstream crop and weed membership lists for descriptive grouping. | The pinned mapping covers 76 of 99 fine IDs. Keep the other 23 and raw ID 255 visible in the analysis. The names include growth stages and broad botanical groups. |
| Use `ave-SSSS` and `vwg-SSSS` as session keys. | The subset prefix is necessary to distinguish sessions whose four-digit numbers match. The documented environmental CSV lacks a site identifier. |
| Describe object size by box area and same-label pixel support within a box. | The public archives provide semantic masks, boxes, and stem points. Overlapping objects of the same raw class can contribute to the same support window. |
| Report size sensitivity at 448, 512, 768, and 1024 pixels. | Whole-image nearest-neighbor scaling removes sampling detail, while a native crop keeps sampling density but can truncate an object or omit context. Centered native crops provide a controlled local comparison. |
| Treat exact bytes and 64-bit perceptual hashes as a leakage screen. | Hash matches can flag cross-session candidates. Visual inspection and recording context are needed to judge near duplicates and repeated sites. |
| Record separate coverage for the annotation archive and paired RGB sample. | Annotation totals can be checked independently of the much larger image transfer. The convenience sample is useful for exercising the analysis pipeline and inspecting individual examples. |

[Official README](https://github.com/cropandweed/cropandweed-dataset/blob/e471c47971af431f4fb8d7463f6b4c9e2b3b35fa/README.md) · [Pinned taxonomy](https://github.com/cropandweed/cropandweed-dataset/blob/e471c47971af431f4fb8d7463f6b4c9e2b3b35fa/cnw/utilities/datasets.py) · [Upstream remapper](https://github.com/cropandweed/cropandweed-dataset/blob/e471c47971af431f4fb8d7463f6b4c9e2b3b35fa/cnw/map_dataset.py)

## Phase 2

- Version the target taxonomy separately from the source labels. Restore observed omissions supported by the paper and preserve generic Poppy, fallback vegetation, and unresolved fine IDs as ignore. [Label mapping audit](label_mapping.md)
- Group the full prefixed session identifier, verified site links, and verified duplicate image links transitively. Balance image counts, mapped labels, fine IDs, and recorded conditions. A split can freeze only with a verified release fingerprint and complete matching RGB SHA-256 coverage.
- Treat dHash as a candidate screen. Exact file matches can be linked automatically, and reviewed visually confirmed pairs can be recorded as additional links.
- Keep one extracted copy of the official root README and license when all TAR copies have the same digest. Archive files retain each original copy. Reject conflicting documents and repeated data members.
- Use a 512-pixel native crop and 25% overlap as provisional profile settings. Keep sampling uniform by default and expose the weed-aware probability for controlled comparisons. Padding uses target 255 and masks use nearest-neighbor interpolation.
- Measure weed detail with the frozen training assignment. Record sample IDs and seed for reproducibility, and use label-based support as an annotation proxy.

## Phase 3

- Keep augmentation and class-aware sampling opt-in at the dataset entry point. The control uses uniform 512-pixel native crops. Evaluation uses its existing deterministic geometry.
- Use shared transforms for RGB and labels in geometric augmentation. Use nearest-neighbor interpolation for targets and 255 for new border pixels. Photometric changes and degradation operate on RGB.
- Seed augmentation independently from patch selection. Geometry retains its draw when an image-only group is added. Record training crop metadata before augmentation.
- Treat 50% weed, 30% random, and 20% crop-dominant as request probabilities. The selection records the achieved mode and the reason for any uniform fallback. Crop-dominant uses target pixels and limited weed occupancy. Save model-mined hard negatives for experiments with a trained model.
- Keep Copy-Paste in the opt-in audit. Use isolated same-ID semantic components as approximate instance outlines and match diffuse lighting and soil context. The sunny pilot examples exposed missing cast shadows, and diffuse examples can still contain boundary artifacts. [Copy-Paste audit](copy_paste.md)

## Phase 4

- Use the official ResNet34 `IMAGENET1K_V1` initialization and full-resolution U-Net logits. Validate with the native image grid and pool confusion counts across valid pixels before computing IoU. Undefined per-class or error-rate denominators are recorded as null. [Torchvision ResNet34](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet34.html)
- Keep uniform, unaugmented crops as the baseline control. The tiny diagnostic uses a fixed bank with eight crop-only, eight weed-only, and eight mixed 512-pixel crops from the frozen training split. Evaluate on the diagnostic bank to measure overfitting. Use the held-out validation split for later model comparison.
- Save the optimizer, cosine schedule, random state, and dataset provenance alongside the checkpoint. Exercise continuation after epoch one in Colab. Use validation Weed IoU for full-baseline checkpoint selection.
- Keep archived inputs and checkpoints in Drive and operate on extracted images in the runtime. Use a release fingerprint independent of extraction timestamps for reconnects. Fix FP16 for the Colab baseline so checkpoint precision remains compatible with the Tesla T4 across sessions. Verify the pooled validation class totals against the frozen audited inventory when exporting results. [Colab runtime and Drive guidance](https://research.google.com/colaboratory/faq.html)
- Use epoch 24 as the full-baseline comparison checkpoint. It maximized validation Weed IoU under the frozen selection rule. Keep epoch 30 as the final training checkpoint.

## Phase 5

- Start E06 with Meta's frozen ViT-L/16 LVD-1689M encoder. Use its final block's normalized patch tokens, a trainable 1 × 1 linear classifier, and bilinear logit upsampling. Preserve the frozen train and validation data, native 512-pixel tiles, and baseline batch size of four to match its optimizer step count. Set BF16 for the GPU benchmark and measure capacity before choosing whether to revise the batch size. [Official backbone and token API](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/models/vision_transformer.py)
- Use E06 epoch 18 as the frozen linear-head reference for E07 feature fusion. It maximized validation Weed IoU across the 30-epoch E06 run.
- E07 uses blocks 6, 12, 18, and 24 with independent 128-channel projections and a convolutional fusion head. Keep E06's initial encoder weights, data, loss, and optimization budget for the comparison.
- Start E08 partial fine-tuning from E07 epoch 20. It led on validation Weed IoU and improved on E06 in boundary F1 and small-component recall. Keep ResNet34 as the reference for these two detail metrics.
- For E08, start a fresh 10-epoch cosine schedule and tune the last four blocks at 0.00001 and the fusion decoder at 0.0001. Keep the earlier blocks, patch embedding, and final encoder normalization frozen.
- For E09, start from E08 epoch 8 and increase the training and evaluation tiles to 768 × 768 at native pixel scale. Keep the E08 optimization settings with a fresh schedule. Treat the result as a comparison of checkpoints; a matched 512-pixel continuation is needed to isolate tile size.
- For E10, start from E09 epoch 9 at 768 pixels and add a 32-channel stride-four CNN that predicts residual logits from RGB. Initialize its output layer to zero to preserve E09 logits at initialization. Keep the E09 optimizer settings with a fresh schedule. A matched continuation without the branch is needed to isolate its effect.
- Use E10 epoch 5 as the reference and starting checkpoint for E11. It leads on validation Weed IoU and boundary F1. Track small-component recall alongside crop-to-weed error and overall weed recall.
- E11 adds a crop-conditioned mean weed-probability penalty with coefficient 0.5. Use a matched continuation with coefficient zero from the same E10 checkpoint to account for additional fine-tuning.
- Before opening held-out results, select E11 control epoch 5 as the primary checkpoint by validation Weed IoU and protection epoch 5 as the predefined crop-error comparison. Use the existing native-grid inference and diagnostic definitions on the full frozen test split.
- For exploratory spatial-detail work, compare matched ten-epoch continuations of E11 control epoch 5. Add a zero-initialized logit correction that fuses stride-16 transformer features with stride-four and stride-two CNN skips in the intervention. Keep the loss, tiles, optimization, and frozen validation split matched. The reported E11 held-out evaluation remains fixed.
- Compare mild RGB jitter against the existing spatial-detail control arm with skip fusion disabled. Use brightness and contrast limits of 0.12 at probability 0.5 and hue and saturation shifts of up to 4 and 8 at probability 0.35. Apply the preset only to training crops and keep it in a separate file to preserve the existing checkpoint fingerprints.

## Validation diagnostics

- Evaluate reconstructed native masks on the frozen validation split. Pool weed boundary matches within a two-pixel tolerance and report small-weed recall on eight-connected semantic components of at most 256 visible pixels, detected at 50% target pixel coverage. Keep these definitions fixed for E06 and E07.

- Complete the spatial-detail comparison with a fourth arm combining the existing skip decoder and mild training-only color jitter. Keep the shared parent, ten-epoch schedule, and validation metrics fixed.

- For the matched small-weed follow-up, request component-centered crops with probability 0.5. Sample uniformly among eligible eight-connected weed regions of at most 256 mapped pixels and fall back to uniform native crop origins when none exist. Use E11 control epoch 5, keep the control loss and architecture, and compare on the frozen validation split.

- Test skip fusion with PCA jitter as a separate matched arm, using the same training-only PCA preset, parent, and schedule as PCA alone. Keep the evaluation on frozen validation images.
 

- Freeze the exploratory treatment simulation to validation predictions. Use centers spaced eight native pixels apart where the mask predicts weed, circular radii of 4, 8, and 12 pixels, and either no predicted-crop guard or an extra margin of 0, 4, or 8 pixels beyond the footprint. Exclude windows crossing ignore labels or image borders. Count each spot that touches a labeled crop and pool unique treated pixels; count a small weed component as reached at 50% treatment coverage. These dimensions are in pixels and do not assume a physical nozzle size.

- Stress-test the three previously plotted 12-pixel treatment settings using fixed cardinal shifts of 2, 4, and 8 native pixels after applying each model's crop guard. Use E11's 4-pixel buffer and the two follow-up models' 8-pixel buffers. Keep the denominator at the number of commanded spots and count unknown footprint coverage separately. Compare worst directions per metric on validation only.

- Apply synthetic weather to full validation RGB images before native tiling. Shadow uses a deterministic per-image soft boundary and up to 35% darkening. Haze blends RGB 20% toward a light gray. Keep the original validation labels and disallow weather on the locked test split.

- Rotate each full validation RGB image and mapped mask 90 degrees counterclockwise before tiling, preserving native scale and swapping height and width. Keep weather clean for this arm and compare against each checkpoint's own clean baseline.

## Shadow augmentation ablation

Compare the existing skip-plus-standard-jitter run with a ten-epoch run from the same E11 control parent using the same seed and training recipe. The added training-only transform uses one or two polygon shadows with 20?40% intensity and probability 0.35. Keep validation and checkpoint selection on the established clean protocol. Compare the selected checkpoints on clean and synthetic shadow validation, tracking small-weed detections, crop-to-weed pixels, and Weed IoU. The existing shift evaluation uses a soft-edged shadow, which differs from the training transform.

## Masked feature prediction pilot

Use only RGB crops from the frozen training split. A frozen official DINOv3 teacher provides clean patch features. Adapt the student's last four blocks by minimizing cosine distance on masked patches. Keep the pilot to 16 steps on 224-pixel crops with approximately 40% of patches masked. Evaluate downstream performance only after integrating the adapted blocks into a matched supervised comparison.

The supervised SSL comparison keeps the E11 parent weights outside the last four blocks in both arms. The control resets those blocks to official DINOv3 weights and the SSL arm uses the adapted versions of those same weights. Both use the same skip-plus-jitter configuration. The existing supervised-parent run provides a separate reference.
