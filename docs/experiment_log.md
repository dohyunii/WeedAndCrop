# Experiment log

## Phase 1 data audit

The Phase 1 run records data and annotation evidence. The E00–E12 model ablation registry opens after the preprocessing and baseline review gates. See [the dataset analysis](dataset_analysis.md) for the audited inputs, findings, and output paths.

| Run | Input | Evidence |
| --- | --- | --- |
| Official annotation archive | Pinned annotation TAR with 8,034 masks and 111,953 box rows | Counts match the paper. The verifier flags 149 zero-area fallback boxes and records stem and metadata warnings. Six figures and full annotation tables are available. |
| Paired official sample | Nine paired images over seven sessions with source URLs and hashes | All nine verify cleanly. The notebook and CLI produced annotation overlays, distributions, and scale tables. |
| Synthetic and transport checks | Generated images, original-layout annotations, local TARs, and simulated HTTP responses | 23 tests and five subtests passed. Cases cover corruption, missing files, unknown IDs, duplicate screening, archive safety, checksums, interrupted downloads, and mismatched ranges. |

## Phase 2 preprocessing checks

| Run | Input | Evidence |
| --- | --- | --- |
| Label verification | Nine paired samples and 13 original masks covering restored or disputed fine IDs | Pixel assignments matched the versioned policy and source file hashes stayed identical. |
| Split planning, seed 42 | Full annotation inventory, 8,034 samples and 929 sessions | 5,618 train, 1,208 validation, and 1,208 test assignments with zero cross-split sessions. The plan is marked provisional pending RGB audit and duplicate grouping. |
| Paired geometry check | Official sample `ave-0506-0007` | Batched the four patch sizes with integer masks and rebuilt all 2,088,275 valid pixels from label-derived tiles at native resolution. This checks reconstruction geometry. |
| Synthetic integration | 12 generated RGB and mask pairs across 12 sessions | Audited and froze the fixture, loaded the training split, and ran the detail comparison only on its eight training images. |
| Full RGB verification and split freeze | Installed release `fb8db6fe827094c69c5f84edecc850866f900ca2d9b38af7b72b16a61ef541b6` | Verified 8,034 RGB–mask pairs. dHash screening produced 72 candidates and visual review confirmed no scene overlaps among the 49 cross-session pairs. Frozen split reproduced with zero cross-split sessions. |
| Frozen training detail comparison | All 5,618 training images in `cropandweed-v1` | At 512 pixels, median same-label support was 13 for whole-image resizing and 183 for centered native crops in the small-support group. The exact training allocation and results are recorded in `results/phase2_training_detail/`. |

## Phase 3 augmentation and patch sampling

The sampling audit used the same 512 seed-selected training IDs and one native 512 × 512 crop per policy and source image. Crops were measured before augmentation. No test image was used in these measurements.

| Measure | Uniform | Class-aware |
| --- | ---: | ---: |
| Weed-containing patches | 238 of 512 (46.5%) | 319 of 512 (62.3%) |
| Crop-positive, weed-free patches | 129 of 512 (25.2%) | 113 of 512 (22.1%) |
| Weed share of valid pixels | 2.26% | 2.79% |
| Requested weed / random / crop-dominant | 0 / 512 / 0 | 259 / 152 / 101 |
| Achieved weed / random / crop-dominant | 0 / 512 / 0 | 199 / 274 / 39 |

The 122 fallbacks included 60 images with zero weed pixels, 40 with zero crop pixels, and 22 with no eligible crop-dominant candidate among the sampled windows. Random patches can contain either vegetation class. The counts measure composition and explain the need for a validation comparison under matched training budgets. See `results/phase3_augmentation/` for the manifest digest, per-patch ledger, and figures.

The deterministic validation probe reproduced two official tiles with training options supplied and at a different epoch. The official augmentation gallery and synthetic tests checked mask alignment and RGB-only effects. A six-image PyTorch check reproduced the same augmented data with zero and two workers. The separate [Copy-Paste audit](copy_paste.md) screened 1,371 mapped weed boxes and produced six diffuse-light composites from the verified training split.

## Phase 4 baseline diagnostics

| Check | Input | Evidence |
| --- | --- | --- |
| Pretrained forward | One frozen 512 × 512 training crop | Finite `(1, 3, 512, 512)` logits with official ImageNet weights and matched targets. The model has 24,436,275 parameters. |
| CLI checkpoint and resume | Six official training crops resized to 128 × 128 for two CPU epochs | Six optimizer steps, finite losses and positive encoder and decoder gradient norms. Evaluation loss moved from 1.792 to 1.319 and final Weed IoU was 0.0057. This short run exercised training and recovery. |
| Pooled metrics and exact resume | Synthetic labels and a seeded small model | Expected confusion counts and ignore handling. Interrupted and uninterrupted runs produced identical final weights and learning rates. |
| Colab overfit check | 24 fixed 512 × 512 crops from 24 frozen training sessions | Tesla T4, FP16, 20 epochs, 240 optimizer steps, and resume after epoch one. Loss fell from 1.8300 to 0.8956. Final Weed IoU was 50.21%, recall 60.97%, precision 74.00%, and crop-to-weed error 6.90%. Best Weed IoU was 50.26% at epoch 19. |

The Colab report is saved in `results/phase4_colab/phase4_gpu_report.json`. The patch-bank digest matched the exported data. Confusion-matrix row totals matched all 6,290,295 valid pixels at every reported snapshot, and the derived metrics recomputed exactly within floating-point tolerance. Loss fell each epoch and both model components had nonzero final gradient norms. The final snapshot missed 61,048 of 156,395 labeled weed pixels. A fresh longer run on the same bank with a longer cosine schedule would test whether the remaining gap is due to the short training schedule. These metrics measure fit on the fixed training patches.

A second Colab report recorded the same 20-epoch configuration and 240 optimizer steps, with final Weed IoU of 50.59%.

The 60-epoch Tesla T4 FP16 probe used the same patch bank and completed 720 optimizer steps with resume after epoch one. Final loss was 0.5549, Weed IoU 77.81%, weed recall 89.26%, weed precision 85.85%, and crop-to-weed error 0.09%. Best Weed IoU was 78.02% at epoch 54. Loss was 0.7697 at epoch 20 under the longer cosine schedule. The patch-bank digest, confusion totals, reported metric snapshots, and final gradients were checked. The report is in `results/phase4_colab/phase4_gpu_report_60.json`. The longer probe supports advancing to the full baseline on the frozen split, with held-out validation Weed IoU as the checkpoint metric.

The approved full-baseline handoff targets the frozen 5,618 training and 1,208 validation images. It uses uniform native 512-pixel crops, FP16, batch size four, 30 cosine epochs, and ImageNet initialization. Validation stitches all native tiles and chooses the best epoch by pooled Weed IoU.

The user supplied Colab history through epoch 3, which reported validation Weed IoU of 45.37%. The Backend.AI terminal screenshot showed a successful FP16 resume on the RTX A5000 and completion of epoch 4 with training loss 0.3196 and validation Weed IoU 54.62%. The epoch 4 JSON report and timing have yet to be reviewed.

The user's Backend.AI terminal reported epoch 7 complete at 55.85% validation Weed IoU and 0.2979 training loss. Epoch 8 failed in native-grid validation with nonfinite tile logits before the epoch checkpoint write. The local runner now retries a nonfinite mixed-precision validation batch in FP32, records the retry count, and aborts if the retry still returns nonfinite values. Five existing CPU engine tests passed. The retry has yet to be exercised on the A5000.

The user reported successful completion of epochs 8 and 9. The epoch 9 GPU capture contains 410 samples. Average GPU utilization was 87.7% in 38 samples at 1,961 MiB and 10.2% in 370 samples at 1,979 MiB. Phase labels were unavailable. Epoch timings, validation metrics, and FP32 retry counts remain unverified.

On 2026-11-28, reviewed the completed 30-epoch baseline. The summary matched the history for completion, the final epoch record, and the epoch with the highest validation Weed IoU. Each confusion matrix accounted for 2,522,396,657 valid pixels. Recomputing Weed IoU, weed recall, weed precision, crop-to-weed error, mean IoU, and pixel accuracy from the matrices agreed with the saved values. The reports are archived in the ignored `results/phase4_backendai/baseline_v1/` directory.

| Validation metric | Epoch 24 (selected) | Epoch 30 |
| --- | ---: | ---: |
| Weed IoU | 66.10% | 63.21% |
| Weed recall | 81.44% | 86.38% |
| Weed precision | 77.82% | 70.21% |
| Crop-to-weed error | 12.34% | 24.73% |
| Mean IoU | 80.01% | 76.39% |

The recorded epoch durations total 7.19 hours across Colab and Backend.AI, including 6.19 hours for epochs 4–30 on the A5000. The median epoch took 881 seconds during epochs 4–8 and 814 seconds during epochs 9–30, about 7.6% lower after switching to four loader workers. This was a comparison across successive epochs of one run. All reported epochs from 8 onward recorded zero FP32 validation retries. Epoch 8 recorded 56.24% Weed IoU in 882 seconds, and epoch 9 recorded 53.24% in 814 seconds. Boundary and small-weed metrics were unavailable in these reports.

## Phase 5 E06 frozen DINOv3 linear head

The pinned Meta ViT-L/16 code built a 303,154,176-parameter encoder. One official 512-pixel training crop exercised the official token API on CPU with randomly initialized encoder weights. The API returned a 1,024-channel 32 × 32 spatial grid, one CLS token, and four storage tokens. The 3,075-parameter head returned finite pixel logits of shape `(1, 3, 512, 512)` and completed one optimizer step with a nonzero head gradient and no encoder gradient. This check provides geometry and gradient evidence. Pretrained weight verification, A5000 memory and throughput, and validation scores remain pending.

All 115 tests and 11 subtests passed. The E06 bundle was extracted over a fresh copy of the Phase 4 deployment bundle, and the training CLI opened successfully. The split manifest SHA-256 matched the completed baseline report, and its 5,618 training and 1,208 validation rows matched the configured experiment.

The Backend.AI benchmark used the official pretrained checkpoint and processed 64 training crops in 2.30 seconds on an RTX A5000 with BF16, batch size four, and four workers. It completed all 16 optimizer steps with no ignored or overflow batches and reported a head gradient norm of 5.31 with no encoder gradient. CUDA peak allocated and reserved memory were 1,339 and 1,466 MiB. Release, split, and mapping fingerprints matched the ResNet34 baseline. The archived log is `results/phase5_dinov3/e06_benchmark.log`. Full native-grid validation and epoch runtime remain unmeasured.

E06 epoch 1 completed in 906.48 seconds with 1,405 optimizer steps and zero overflows or FP32 validation retries. On the same validation class totals as the baseline, recomputed metrics were 70.16% Weed IoU, 81.03% weed recall, 83.95% weed precision, 2.19% crop-to-weed error, and 83.25% mean IoU. Release, split, mapping, policy, and pretrained weight provenance checks passed against the baseline or benchmark where applicable. Archive: results/phase5_dinov3/e06_epoch01_summary.json.

The complete E06 history matched the summary and pilot. Recomputed metrics from all 30 confusion matrices agreed with the reports. Each matrix matched the ResNet34 baseline's validation class totals. The 42,150 optimizer steps recorded zero overflow batches and zero FP32 validation retries. Recorded epoch durations totaled 7 h 31 min 55 s with a 15 min 4 s median. The reports are archived in `results/phase5_dinov3/dinov3_linear_v1/`.

| Validation metric | E06 epoch 18 | E06 epoch 30 | ResNet34 U-Net epoch 24 |
| --- | ---: | ---: | ---: |
| Weed IoU | 75.24% | 75.11% | 66.10% |
| Weed recall | 87.13% | 86.56% | 81.44% |
| Weed precision | 84.65% | 85.03% | 77.82% |
| Crop-to-weed error | 0.72% | 0.62% | 12.34% |
| Mean IoU | 86.50% | 86.46% | 80.01% |

Epoch 18 is the E06 checkpoint selected by validation Weed IoU. Checkpoint contents, boundary metrics, small-weed metrics, and held-out test performance were unavailable for this review.

## Phase 5 E07 frozen multi-layer fusion

Verified the four-layer decoder with the pinned official encoder architecture and random encoder weights on one real 512-pixel training crop. One CPU optimizer step produced gradients in all four projections and no encoder gradient. E07 has 1,115,139 trainable parameters. The last-block token output matched the original E06 API call exactly. All 115 tests and 11 subtests passed, and the deployment bundle loaded over the E06 bundle. Pretrained GPU measurements and validation results are pending.

The A5000 benchmark processed 64 crops in 2.38 seconds at 26.87 images/s, with 1,490 MiB peak reserved VRAM. All 16 optimizer steps completed with zero overflows and no encoder gradients. The weights, release, split, and mapping matched E06. The benchmark log is archived at `results/phase5_dinov3/e07_benchmark.log`. Full validation runtime and metrics are pending.

E07 epoch 1 took 917.59 seconds and completed 1,405 optimizer steps without overflow or FP32 validation retries. Recomputed validation Weed IoU was 74.60%, recall 83.10%, precision 87.94%, and crop-to-weed error 0.70%. Validation class totals matched E06 and report provenance matched the E07 benchmark. The pilot is archived at `results/phase5_dinov3/e07_epoch01_summary.json`.

## Native-grid validation diagnostics

The CPU evaluator reconstructed a 1,088 × 1,920 mask with valid label IDs from one real frozen validation image and a synthetic ResNet34 checkpoint. The report counted 2,084,177 valid pixels. The image had zero small weed components. Synthetic perfect and missed weed masks gave expected boundary F1 and small-component recall of 1 and 0. All 115 tests and 11 subtests passed. The Backend.AI validation bundle was prepared for the trained E06 checkpoint, whose new metrics remain pending.

The trained E06 checkpoint reported epoch 18 and matched the run and split fingerprints. The Backend.AI CPU FP32 run covered the first three frozen validation images in manifest order in 132.35 seconds. Weed IoU was 64.85%, weed boundary F1 was 33.74% at two pixels, and none of the four small semantic components met the detection threshold. The model recovered 146 of 831 pixels in those components. Metric arithmetic was verified from the counts. The subset report is archived at `results/phase5_dinov3/e06_validation_smoke_report.json`.

Full validation diagnostics covered the same 1,208 images, 2,522,396,657 valid pixels, and 1,983 small semantic weed components for both checkpoints. Run and manifest fingerprints matched, reported metric arithmetic was checked, and Weed IoU exactly reproduced the training histories. Both passes used batch size four and reported zero FP32 retries.

| Validation metric | ResNet34 epoch 24 | E06 epoch 18 |
| --- | ---: | ---: |
| Weed IoU | 66.10% | 75.24% |
| Weed recall | 81.44% | 87.13% |
| Crop-to-weed error | 12.34% | 0.72% |
| Weed boundary F1 at 2 px | 56.33% | 37.45% |
| Small-component recall | 55.07% (1,092/1,983) | 30.96% (614/1,983) |
| Small-component pixel recall | 52.37% | 33.77% |
| Runtime | 1,202.16 s | 1,273.88 s |

The reports are archived in `results/phase5_dinov3/resnet_validation_full_report.json` and `results/phase5_dinov3/e06_validation_full_report.json`. E07 will use the same diagnostics.

E07 completed 30 epochs in 26,684.62 recorded seconds (median 886.57 seconds). The history, summary, and full validation report identify epoch 20 as the Weed IoU maximum. The standalone BF16 pass covered the same 1,208 images as E06 and ResNet34, reproduced 80.28% Weed IoU, and took 1,263.58 seconds at batch size four. Epoch 30 reached 80.25% Weed IoU. The selected checkpoint recorded 91.58% weed recall, 86.68% weed precision, 0.50% crop-to-weed error, 49.34% boundary F1, and 50.33% small-component recall (998/1,983). Reports are archived in `results/phase5_dinov3/dinov3_fusion_v1/` and `results/phase5_dinov3/e07_validation_full_report.json`. The review used the reports; the checkpoint file was not inspected locally.

## Phase 5 E08 partial fine-tuning

A CPU optimizer step on one real 512-pixel training crop with randomly initialized DINOv3 weights exercised the 51,508,227 trainable parameters. All four unfrozen blocks and the decoder received gradients, with no gradients in blocks 1–20. A synthetic model verified that the two AdamW groups retain their learning-rate ratio under cosine scheduling and can resume from a checkpoint. All 115 tests and 11 subtests passed. E07 checkpoint loading and GPU measurements are pending.

Backend.AI loaded E07 epoch 20 and trained 16 batches on the RTX A5000 with BF16, batch size four, and four workers. Throughput was 22.08 images/s and peak reserved VRAM was 2,922 MiB. All 16 optimizer steps completed with no ignored or overflow batches. Encoder and decoder gradient norms were 0.07065 and 0.09175. The parent run fingerprint, split hash, and mapping fingerprint matched E07. The benchmark log is archived at `results/phase5_dinov3/e08_benchmark.log`.

E08 epoch 1 completed in 944.73 seconds with 1,405 optimizer steps, no overflow batches, and no FP32 validation retries. Recomputed Weed IoU was 79.73%, recall 89.60%, precision 87.86%, and crop-to-weed error 0.29%. Provenance matched the E08 benchmark and validation class totals matched E07. The pilot report is archived at `results/phase5_dinov3/e08_epoch01_summary.json`.

Verified all ten E08 confusion matrices against E07's validation class totals. Epoch 8 was selected at 80.60% Weed IoU, 91.55% recall, 87.07% precision, and 0.39% crop-to-weed error. Epoch 10 reached 80.55% Weed IoU. Recorded epoch durations totaled 9,368.61 seconds, with zero overflows or FP32 validation retries. Reports are archived in `results/phase5_dinov3/dinov3_finetune_v1/`. Boundary and small-component diagnostics await separate evaluation.

The E08 epoch 8 standalone evaluation covered the same 1,208 validation images as E07 and exactly reproduced its training-history confusion matrix. At batch size four it took 1,275.91 seconds and needed zero FP32 retries. Boundary F1 was 49.52% versus 49.34% for E07. Small-component recall was 44.33% (879/1,983) versus 50.33% (998/1,983). Small-component pixel recall was 42.88% versus 48.28%. The verified report is archived at `results/phase5_dinov3/e08_validation_full_report.json`.

## E09 larger native tiles

With randomly initialized official DINOv3 architecture on CPU, one real 768-pixel training crop completed an optimizer step with nonzero encoder gradients. Six validation tiles reconstructed one real 1,088 × 1,920 image and accounted for the expected 2,084,177 valid pixels. All 115 tests and 11 subtests passed. These smoke checks cover geometry and execution. E08 checkpoint loading and A5000 measurements are pending.
 
 

The E09 A5000 benchmark loaded E08 epoch 8 and completed all 16 BF16 steps with batch size four, four workers, and no overflow batches. Throughput was 12.42 images/s and peak reserved VRAM was 3,980 MiB. Release, split, mapping, and parent provenance matched. The log is archived at results/phase5_dinov3/e09_benchmark.log. Full validation is pending.

E09 epoch 1 completed in 1,122.55 seconds with 1,405 optimizer steps, zero overflows, and zero FP32 validation retries. Recomputed validation Weed IoU was 80.46%, weed recall 91.66%, weed precision 86.81%, and crop-to-weed error 0.43%. Validation class totals matched E08 and the run provenance matched the E09 benchmark. The summary is archived at `results/phase5_dinov3/e09_epoch01_summary.json`. Small-weed and boundary metrics await the standalone evaluation.

Verified the ten E09 validation confusion matrices against E08's class totals. Epoch 9 reached the highest Weed IoU at 80.84%, with 91.43% weed recall, 87.46% precision, and 0.31% crop-to-weed error. Epoch 10 reached 80.82% Weed IoU. Recorded epoch durations totaled 11,238.52 seconds, with zero overflows and zero FP32 validation retries. Reports are archived in `results/phase5_dinov3/dinov3_768_v1/`. The standalone diagnostics and checkpoint-file check remain pending.

The E09 epoch 9 BF16 standalone report matched the run fingerprint, exact 1,208-image coverage, and training validation class totals. Its confusion matrix differed from the history by 24 in absolute cell counts across 2,522,396,657 valid pixels, changing Weed IoU by about 0.0000043 percentage points. The standalone loader used batch size four and the training validation command used eight. The cause of the tiny numerical difference was not isolated. The pass took 1,220.55 seconds. Weed boundary F1 reached 50.04%, small-component recall dropped to 41.20% (817/1,983), and small-component pixel recall was 40.56%. The report is archived at `results/phase5_dinov3/e09_validation_full_report.json`. The checkpoint's standalone result can be compared with E08, but a matched 512-pixel continuation is needed to isolate the effect of tile size.
 

## E10 CNN spatial branch

A synthetic 768-pixel check reproduced the parent logits exactly at initialization, observed spatial convolution gradients after two optimizer steps, and strictly reloaded the expanded checkpoint with identical outputs. All 115 tests and 11 subtests passed. Loading E09's trained checkpoint and measuring GPU performance are pending.

The A5000 benchmark loaded E09 epoch 9 and completed all 16 BF16 optimizer steps with no ignored or overflow batches. With batch size four and four workers, throughput was 11.88 images/s and peak reserved VRAM was 4,138 MiB. E09 recorded 12.42 images/s and 3,980 MiB under the same benchmark settings. Release, split, mapping, backbone weights, and parent provenance matched. The log is archived at `results/phase5_dinov3/e10_benchmark.log`.

E10 epoch 1 completed in 1,131.26 seconds with 1,405 optimizer steps and zero overflows or FP32 validation retries. Recomputed metrics were 81.81% Weed IoU, 94.34% weed recall, 86.03% weed precision, and 0.42% crop-to-weed error. Validation class totals matched E09 and provenance matched the E10 benchmark. Boundary and small-component diagnostics are pending. The pilot summary is archived at `results/phase5_dinov3/e10_epoch01_summary.json`.

Verified all ten E10 validation confusion matrices and matched their class totals to E09. Epoch 5 led at 83.99% Weed IoU, 91.95% weed recall, 90.66% weed precision, and 0.29% crop-to-weed error. Epoch 10 reached 83.89% Weed IoU. The recorded durations totaled 11,280.06 seconds, with zero overflows or FP32 validation retries. Reports are archived at `results/phase5_dinov3/dinov3_spatial_v1/`. The checkpoint file and standalone diagnostics remain to be checked.

The standalone E10 epoch 5 report matched the run fingerprint, the exact 1,208 validation images, and the validation class totals. Its confusion matrix differed from the epoch history by six in summed absolute cell counts over 2,522,396,657 valid pixels. Weed IoU remained 83.99% to two decimals. At batch size four the pass took 1,233.06 seconds. Boundary F1 increased from E09's 50.04% to 66.11% and small-component recall increased from 41.20% (817/1,983) to 48.92% (970/1,983). The ResNet34 baseline retained 55.07% small-component recall. This checkpoint comparison includes additional fine-tuning. The verified report is archived at `results/phase5_dinov3/e10_validation_full_report.json`.
 

## E11 crop-protection loss

A synthetic CPU check verified that the added penalty pushes down the weed logit on crop pixels, has zero gradient on weed and ignored pixels, and returns zero without crop targets. All 115 tests and 11 subtests passed. Both configurations use E10 epoch 5 and the same schedule; the GPU checkpoint-load and throughput checks are pending.

Both A5000 benchmarks loaded the same E10 epoch 5 checkpoint digest and used the same frozen split, BF16, batch size four, four workers, and 64 crops. The penalty coefficient was the only configuration difference. Both completed 16 optimizer steps with zero ignored or overflow batches and 4,138 MiB peak reserved VRAM. Throughput was 11.9972 images/s for control and 11.9977 images/s for crop protection. Logs are archived in `results/phase5_dinov3/`. Full validation is pending.

Verified both 10-epoch histories, their summary selections, and metrics recomputed from all 20 confusion matrices. Both arms selected epoch 5 by Weed IoU. Control reached 84.17% Weed IoU, 91.97% weed recall, 90.85% weed precision, and 0.377% crop-to-weed error (155,642 pixels). Protection reached 84.10% Weed IoU, 91.26% recall, 91.47% precision, and 0.187% crop-to-weed error (77,286 pixels). Recorded epoch durations were 11,148.13 and 11,511.83 seconds, with zero overflows or FP32 validation retries in either arm. Reports are archived in `results/phase5_dinov3/dinov3_crop_control_v1/` and `results/phase5_dinov3/dinov3_crop_protection_v1/`. Standalone diagnostics and repeated seeds are pending.
 

Verified the E11 standalone reports against run fingerprints, exact validation image order, class totals, and diagnostic denominators. Both reached 66.83% weed boundary F1 to two decimals. Control detected 951 of 1,983 small components (47.96%) and protection detected 939 (47.35%). Crop-to-weed counts reproduced the histories. Both reports are archived in results/phase5_dinov3/.

## E11 held-out test

Verified the locked protocol hash, checkpoint run fingerprints and epochs, all 1,208 image IDs in manifest order, and metrics from the pooled counts. The two runs covered 2,522,394,436 valid pixels and 2,631 small weed components. Validation selection remains fixed.

| Test metric | Control epoch 5 | Crop protection epoch 5 |
| --- | ---: | ---: |
| Weed IoU | 83.49% | 83.48% |
| Weed recall | 91.70% | 91.10% |
| Weed precision | 90.32% | 90.90% |
| Crop-to-weed error | 0.454% | 0.309% |
| Weed boundary F1 at 2 px | 65.31% | 65.57% |
| Small-component recall | 51.35% (1,351/2,631) | 50.97% (1,341/2,631) |

Crop protection reduced crop pixels labeled weed from 184,840 to 125,845, a 31.9% reduction. Both reports recorded zero FP32 retries. Reports are archived as results/phase5_dinov3/e11_control_test_report.json and results/phase5_dinov3/e11_protection_test_report.json. This is a single paired run, without repeated-seed uncertainty estimates.

## Spatial-detail follow-up

A synthetic 768-pixel check verified exact parent logits before training, gradients through both skip stages and their transformer projection after two steps, and identical outputs after a strict checkpoint reload. The two benchmark configurations differ only in skip-decoder enablement. Trained checkpoint loading and GPU measurements are pending.

Both A5000 arms loaded the same E11 control epoch 5 checkpoint and completed 16 BF16 optimizer steps on 64 crops with no ignored batches or overflows. Control reached 12.05 images/s with 4,138 MiB peak reserved VRAM. Skip reached 11.62 images/s with 4,572 MiB. Configuration differed only by the skip decoder. The logs are archived under results/phase5_dinov3/.

## E11 qualitative validation examples

Verified the checkpoint fingerprints and reproduced both confusion matrices from the 12 exported masks and the frozen annotations. Both runs had zero crop-to-weed errors among 55,252 crop pixels in this subset. Control detected five of eight small regions and protection detected four of eight. The 320-pixel native crops in results/phase5_dinov3/e11_failure_panel.pdf show small regions missed by both on ave-0063-0006 and weed boundary pixels missed by both on ave-0063-0005. The exports and figures are archived locally. These selected examples are qualitative.

## Color-jitter follow-up

The mild color-jitter arm reuses the E11 control epoch 5 parent and differs from the spatial-detail continuation control only in training augmentation. On the first 12 frozen training images at epoch zero, RGB changed on 12 crops, all mapped masks matched exactly, and repeated draws were identical. The default augmentation digest still matches the control benchmark. All 116 tests and 11 subtests passed. The A5000 check and validation results are pending.

The color-jitter A5000 benchmark completed 16 steps on 64 crops with no ignored batches or overflows. It measured 9.08 images/s versus 12.05 images/s for the unaugmented continuation benchmark, with 4,138 MiB peak reserved VRAM for both. The parent checkpoint and training provenance matched apart from the augmentation profile and digest. The log is archived at results/phase5_dinov3/color_jitter_benchmark.log. The short run includes loader startup, and validation effects remain unmeasured.

Verified provenance and confusion matrices for the three epoch-1 pilots. On the same validation class totals, control, skip, and color jitter reached 84.0365%, 84.0730%, and 83.9956% Weed IoU. Crop-to-weed counts were 157,560, 159,528, and 127,169. Weed recall was 92.93%, 92.93%, and 92.53%. Durations were 1,136.16, 1,165.66, and 1,264.66 seconds, with zero overflow batches or FP32 validation retries. The three summaries are archived as control_epoch01_summary.json, skip_epoch01_summary.json, and color_epoch01_summary.json under results/phase5_dinov3/. Small-component recall and boundary F1 are unmeasured.

Verified all 30 reported validation confusion matrices and the summary selections for the three matched continuations. Control epoch 7 reached 84.2457% Weed IoU, 91.7784% weed recall, and 122,287 crop-to-weed pixels. Skip epoch 5 reached 84.6113%, 92.2956%, and 114,154. Color jitter epoch 5 reached 84.2840%, 92.0360%, and 113,458. Recorded epoch durations totaled 11,260.47, 11,414.19, and 12,824.82 seconds, respectively. No run recorded an overflow or FP32 validation retry. The summary and history files are archived by run directory under results/phase5_dinov3/. Native boundaries and small-component recall await standalone validation.

The combined-arm configuration differs from color jitter only by enabling skip fusion. The parent, schedule, and data match the three existing arms. Eleven focused spatial-skip and augmentation tests passed. Bundle integrity was verified. GPU pilot results are pending.

## PCA color follow-up

Fit RGB covariance on 131,072 pixels sampled with seed 42, 1,024 per crop, from 128 evenly spaced training rows in the frozen manifest. Crops used the 768-pixel native epoch-zero dataset. The preset stores eigenvectors scaled by the square roots of their eigenvalues and applies a per-crop RGB offset with independent Gaussian coefficients of standard deviation 0.2 and probability 0.65. On 12 real crops, 7 changed color; all masks were identical and repeat draws matched. The model, parent checkpoint, and schedule match the color-jitter arm. GPU results are pending.

Verified full validation reports for continuation control epoch 7, skip epoch 5, and standard jitter epoch 5 on the same 1,208 images. Weed IoU was 84.25%, 84.61%, and 84.28%; boundary F1 was 67.75%, 68.03%, and 67.11%; small-component detections were 1,053, 1,048, and 954 of 1,983. Both new pilots completed without overflow or FP32 retry. PCA epoch 1 reached 84.13% Weed IoU and 144,827 crop-to-weed pixels; combined epoch 1 reached 84.02% and 127,305. Their results measure the pilot epoch only. Reports and pilot summaries are archived under results/phase5_dinov3/.

Verified the PCA and skip-plus-standard-jitter training histories and logs over SFTP. Both completed 10 epochs with zero overflows or FP32 retries. PCA epoch 5 achieved 84.3162% Weed IoU, 91.5356% weed recall, and 109,430 crop-to-weed pixels. Combined epoch 9 achieved 84.6069%, 92.1875%, and 129,532 pixels. The selected checkpoints exist on Backend.AI. Standalone boundary and small-component reports were absent at inspection.

## Small-weed sampling follow-up

For the first 64 frozen training images at epoch zero, 32 draws requested small components. Seven succeeded and 25 fell back to uniform crop origins. The 32 uniform requests all completed. Successful crops contained weed pixels and repeated offsets matched. This subset is a routing check. All 117 tests and 11 subtests passed. The Backend.AI ZIP matched its local SHA-256 after downloading it again over SFTP. GPU runtime and validation results are pending.

The skip-plus-PCA configuration was checked against PCA-only and uploaded to Backend.AI. The returned ZIP matched the local SHA-256. The PCA-only and skip-plus-standard-jitter standalone reports were still absent at inspection.

The A5000 sampler benchmark completed all 16 BF16 steps with batch size four, four workers, and zero ignored or overflow batches. It reached 10.94 crops/s and 4,138 MiB peak reserved VRAM versus 12.05 crops/s and 4,138 MiB for the unaugmented control. The parent and provenance matched apart from sampling. The log is archived at results/phase5_dinov3/small_weed_benchmark.log. Accuracy remains unmeasured.

SFTP reports confirmed PCA epoch 5 and skip plus standard jitter epoch 9 on the same 1,208 frozen validation images. PCA reached 84.3162% Weed IoU, 67.25% boundary F1 and 846/1,983 small components with 109,430 crop-to-weed pixels. The combined arm reached 84.6069% Weed IoU, 68.27% boundary F1 and 1,120/1,983 small components with 129,532 crop-to-weed pixels. Reports matched the selected runs and recomputed pooled metrics. The small-weed and skip-plus-PCA pilot logs showed validation progress but no summary at inspection.

The small-weed and skip-plus-PCA pilot summaries matched their configs and the control's validation class totals. Recomputed epoch-1 metrics were 83.91% Weed IoU, 93.03% recall, and 155,558 crop-to-weed pixels for small-weed sampling (1,297.92 s), and 84.16%, 92.66%, and 146,829 pixels for skip plus PCA (1,186.86 s). Both recorded zero overflow batches and FP32 retries. The archived summaries are small_weed_current_summary.json and detail_pca_current_summary.json under results/phase5_dinov3/. Small-component recall was not measured.

Both runs completed ten epochs with zero overflows or FP32 validation retries. Recomputed validation metrics for small-weed sampling epoch 8 were 84.2503% Weed IoU, 92.0167% recall, and 118,679 crop-to-weed pixels. Skip plus PCA epoch 7 reached 84.6828%, 92.4700%, and 143,009 pixels. Both selected checkpoints exist on Backend.AI; standalone boundary and small-component reports were absent. Final summaries and histories are archived under results/phase5_dinov3/.

Verified both standalone reports over SFTP against the selected epochs, fingerprints, and image order. Small-weed sampling epoch 8 achieved 84.2503% Weed IoU, 66.99% boundary F1, 1,082/1,983 small components, and 118,679 crop-to-weed pixels. Skip plus PCA epoch 7 achieved 84.6828% Weed IoU, 68.54% boundary F1, 1,120/1,983 small components, and 143,009 crop-to-weed pixels. Skip plus standard jitter matched the small-component count and produced 129,532 crop-to-weed pixels. The two reports are archived under results/phase5_dinov3/.

## Treatment-footprint simulation

The simulator verifies full validation image order and reproduces the prediction export's confusion matrix before publishing results. A synthetic test verified crop contacts, the predicted-crop guard, ignored footprints, and component coverage. One real E11 image verified native-grid execution and accounting across all 12 settings. The uploaded script matched its local hash via SFTP.

Completed the E11 crop-protection reference simulation on all 1,208 frozen validation images. Exported masks reproduced the original confusion matrix. At radius 8 pixels, a 4-pixel predicted-crop margin lowered crop-contact spots from 1,658/615,644 to 880/613,363 and small regions reached from 1,145 to 1,137 out of 1,983. The report is results/phase5_dinov3/e11_protection_treatment_report.json. All 118 tests and 11 subtests passed. This simulation assumes perfect alignment and uses hypothetical pixel footprints.

Retrieved and verified the two follow-up simulations via SFTP. All three reports matched their selected checkpoint fingerprints, frozen split, and 12 footprint/guard settings. At radius 8 px with a 4 px crop margin, E11 protection contacted crop in 880 spots (0.1435%) and reached 1,137 small regions; small-weed sampling had 1,528 contacts (0.2455%) and reached 1,287; skip plus standard jitter had 1,610 contacts (0.2594%) and reached 1,318. These are validation simulations with pixel footprints and perfect image alignment. Both follow-up reports are archived under results/phase5_dinov3/.

The treatment trade-off figure plots all 36 settings and the highest small-region coverage achievable among settings within each simulated crop-contact budget. Under 1.5 contacts per 1,000 spots, E11 crop protection reached 64.25% of small regions. Under 2.25, skip plus standard jitter reached 72.21%. Both points use a 12-pixel radius. Background accounted for 34.77% and 35.67% of treated area, respectively. Figure exports are results/phase5_dinov3/treatment_tradeoff.pdf and .png. The comparison assumes perfect alignment and does not establish a field safety limit.

The placement-error experiment shifted accepted treatment centers by 2, 4, and 8 pixels in four cardinal directions. All three 1,208-image simulations exactly reproduced the original zero-shift counts. At 8 pixels, E11 protection had a worst-direction crop-contact rate of 1.535 per 1,000 and minimum small-region coverage of 57.79%. Small-weed sampling measured 2.177 and 64.15%; skip plus standard jitter measured 2.261 and 66.41%. Worst directions were selected separately per metric. All 119 tests and 11 subtests passed. Reports and treatment_alignment.png/.pdf are archived under results/phase5_dinov3/.

Weather smoke checks verified deterministic RGB changes, exact mask preservation, and identical overlap for two tiles of a real frozen validation image. Five dataset tests passed. The overlay ZIP was built locally. The previously used SFTP endpoint timed out before upload; no shifted GPU metrics are available.

Verified a real validation RGB-mask pair rotated from 1,088 × 1,920 to 1,920 × 1,088, with exact target labels and valid-pixel counts after native reconstruction with synthetic logits. The rotation ZIP round-trip SHA-256 matched on Backend.AI. The GPU evaluations have yet to run.

## Rotation and weather stress tests

Retrieved three E11 control epoch 5 reports over SFTP. They match the clean report fingerprint, frozen validation split, and image order across 1,208 images. Pooled Weed IoU was recomputed from each confusion matrix. The small-weed denominator is 1,983 in all four conditions.

| Condition | Weed IoU | Weed boundary F1 | Small weeds detected | Crop pixels labeled weed |
| --- | ---: | ---: | ---: | ---: |
| Clean | 84.17% | 66.83% | 951 | 155,642 |
| 90-degree counterclockwise rotation | 82.73% | 61.82% | 917 | 163,070 |
| Synthetic shadow | 83.43% | 65.27% | 662 | 168,987 |
| Synthetic haze | 84.00% | 66.63% | 758 | 151,656 |

Rotation produced the largest boundary F1 drop. Synthetic shadow produced the largest decline in small-weed detections. Shifted reports are archived as dinov3_crop_control_v1_*_report.json in results/phase5_dinov3/. Combined-model stress reports were unavailable at retrieval.

Retrieved the skip-plus-standard-jitter epoch 9 stress reports via SFTP and checked their checkpoint fingerprint, epoch, split hash, image order, and confusion-matrix class totals against the clean report. Recomputed pooled Weed IoU. All conditions cover the same 1,208 validation images.

| Condition | Weed IoU | Weed boundary F1 | Small weeds detected out of 1,983 | Crop pixels labeled weed |
| --- | ---: | ---: | ---: | ---: |
| Clean | 84.61% | 68.27% | 1,120 | 129,532 |
| 90-degree counterclockwise rotation | 83.02% | 62.86% | 1,095 | 133,792 |
| Synthetic shadow | 84.03% | 67.13% | 883 | 138,343 |
| Synthetic haze | 84.50% | 68.28% | 1,015 | 126,512 |

Shadow reduced small-weed detections by 237 for skip plus jitter and 289 for E11 control. Rotation reduced Weed IoU by 1.58 and 1.44 percentage points, respectively. The models differ in their training recipes, so these comparisons do not isolate the effects of skip connections and color jitter. The JSON files are archived in results/phase5_dinov3/ under dinov3_detail_combined_v1_*_report.json.

Prepared the shadow augmentation ablation and uploaded both YAML configurations via SFTP. A configuration comparison confirmed that only the augmentation profile changed. Five dataset tests passed. In a synthetic smoke check with 32 seeds, the shadow arm changed RGB relative to jitter alone on 10 draws. Every draw preserved the mask exactly and repeated deterministically. GPU runtime and accuracy are pending.

The shadow augmentation benchmark completed 16 BF16 optimizer steps on the RTX A5000 with batch size four, four workers, and zero ignored or overflow batches. It reached 10.11 crops/s and 4,572 MiB peak reserved GPU memory. The reported augmentation hash matches the local YAML, and the run initialized from the intended E11 control epoch 5 checkpoint. The log is archived at results/phase5_dinov3/detail_shadow_benchmark.log. Accuracy remains unmeasured.

The shadow augmentation run completed ten epochs with zero training overflows and zero validation FP32 retries. Epoch 9 was selected by clean validation Weed IoU, recomputed from the confusion matrix at 84.6349% versus 84.6069% for skip plus jitter. The selected shadow model mislabeled 135,870 clean crop pixels as weed versus 129,532 for skip plus jitter. The selected checkpoint exists on Backend.AI. The standalone clean and shadow validation reports were absent at retrieval. Training history and summary are archived under results/phase5_dinov3/ as detail_shadow_history.json and detail_shadow_summary.json.

Retrieved both standalone shadow-augmentation epoch 9 reports via SFTP. Verified the selected epoch, run fingerprint, weather setting, split hash, image order, and pooled Weed IoU on all 1,208 validation images. The checkpoint achieved 84.6349% clean Weed IoU, 68.34% boundary F1, 1,125/1,983 small components detected, and 135,870 crop-to-weed pixels. Under synthetic shadow it achieved 84.3486% Weed IoU, 67.76% boundary F1, 942/1,983 small components detected, and 142,850 crop-to-weed pixels. Relative to skip plus jitter under shadow, this gained 0.32 percentage points of Weed IoU and 59 small-component detections, with 4,507 additional crop-to-weed pixels. The clean crop-to-weed increase was 6,338 pixels. These are single-run validation results under a simulated shift. Both reports are archived as detail_shadow_clean_report.json and detail_shadow_shift_report.json.

Uploaded the masked feature prediction pilot via SFTP. The CLI help ran successfully and a synthetic CPU check verified finite loss and student gradients with a frozen mock teacher. Backend.AI CUDA execution and checkpoint verification are pending.

Verified rotation and haze reports for shadow augmentation epoch 9 against the clean fingerprint and 1,208 frozen validation image IDs. Under rotation, Weed IoU was 83.0550%, with 1,110/1,983 small components and 165,116 crop-to-weed pixels, versus 83.0218%, 1,095 components, and 133,792 pixels for skip plus jitter. Under haze, the corresponding results were 84.5392%, 1,006 components, and 136,528 pixels, versus 84.4957%, 1,015 components, and 126,512 pixels. Reports are archived as detail_shadow_rotation90_report.json and detail_shadow_haze_report.json.

The masked SSL pilot log recorded all 16 steps and a saved final-four-block checkpoint. Loss on the sampled crops went from 0.59827 at step 1 to 0.29503 at step 16. SFTP confirmed the checkpoint file exists at masked_ssl_pilot/blocks.pt (201,642,279 bytes). Reload and downstream segmentation remain unverified. The log is archived as masked_ssl_pilot.log.

Uploaded matched SSL and official-weight initialization options. Synthetic checks verified both block sources, preservation of the encoder prefix, and rejection of mismatched SSL split provenance. Five dataset tests passed. Real GPU reload and training checks are pending.

Retrieved both SSL comparison benchmarks via SFTP. Provenance matched apart from the last-four-block initialization. Each arm completed 16 BF16 optimizer steps without overflows or ignored batches and reserved 4,572 MiB at peak. Throughput was 10.16 crops/s for SSL and 10.18 crops/s for the official-weight control. The archived logs are ssl_ssl_benchmark.log and ssl_control_benchmark.log under results/phase5_dinov3/. These benchmarks checked initialization and training execution.

Retrieved both matched SSL histories and summaries via SFTP. Confirmed ten epochs, zero training overflows and zero validation FP32 retries per arm. Training provenance was identical apart from final-four-block initialization, which matched the benchmark hashes. Recomputed selected clean metrics from the pooled confusion matrices. SSL epoch 5 reached 84.4183% Weed IoU and 91.7946% weed recall with 119,395 crop pixels labeled weed. Official-weight control epoch 7 reached 84.4457% Weed IoU and 92.5527% weed recall with 93,828 crop pixels labeled weed. Both best.pt files were present on Backend.AI. Standalone clean reports were absent, so small-component recall and boundary F1 remain unmeasured for these arms.

Verified both clean SSL comparison reports against the selected epochs, fingerprints, frozen validation image order, and training-history confusion matrices. Official-weight control epoch 7 reached 84.4457% Weed IoU, 67.5031% weed boundary F1, 1,162/1,983 small components detected, and 93,828 crop-to-weed pixels. Masked SSL epoch 5 reached 84.4183%, 67.5611%, 999/1,983, and 119,395 pixels, respectively. This single-seed result does not support adopting the 16-step masked SSL initialization for the clean validation objectives. Reports are archived as ssl_control_clean_report.json and ssl_ssl_clean_report.json.

Retrieved all three official-weight control epoch 7 stress reports via SFTP and verified checkpoint fingerprint, shift parameters, frozen image order, and recomputed pooled Weed IoU on 1,208 validation images. Weed IoU, small components detected out of 1,983, and crop-to-weed pixels were 84.0914%, 977, and 127,205 under shadow; 84.4153%, 1,070, and 86,640 under haze; and 82.9685%, 1,122, and 102,398 under 90-degree rotation. The control led skip plus jitter and the shadow-augmented model on both small-component detections and crop-to-weed counts across clean and all three shifted conditions. The comparison uses validation data, one seed per run, and simulated shifts. Reports are archived as ssl_control_shadow_report.json, ssl_control_haze_report.json, and ssl_control_rotation90_report.json under results/phase5_dinov3/.

Retrieved the official-weight SSL control epoch 7 treatment report and mask-export report via SFTP. The export matched the clean validation checkpoint fingerprint, image order, and pooled confusion matrix. Verified all 12 footprint settings and recomputed crop contact rates. At a 12-pixel radius and 8-pixel crop guard, official-weight control reached 1,423 small regions at 1.242 crop contacts per 1,000 spots, E11 protection reached 1,267 at 1.175, and skip plus standard jitter reached 1,432 at 2.210. This simulation assumes perfect alignment on the validation image grid. Reports are archived as dinov3_ssl_control_v1_treatment_report.json and ssl_control_treatment_masks_report.json.

Verified the official-weight control alignment report via SFTP on 1,208 validation images and all 13 planned offsets. Every shared zero-shift metric matched the footprint report at radius 12 and guard 8. At 8 pixels, maximum contacts per 1,000 and minimum small regions reached were 1.3003 and 1,316 for official-weight control, 1.5355 and 1,146 for E11 protection with its 4-pixel guard, and 2.2609 and 1,317 for skip plus jitter with its 8-pixel guard. Worst directions were chosen independently per metric. Archive: dinov3_ssl_control_v1_alignment_report.json.

Reused all 1,208 archived E11 protection masks for a local CPU alignment run at radius 12 and guard 8. The simulator reproduced the export confusion matrix, and all shared zero-shift metrics matched the archived footprint simulation. At 8 pixels, E11 protection had a maximum of 1.2228 crop contacts per 1,000 spots and a minimum of 1,136 small regions reached. Official-weight control had 1.3003 and 1,316 at the same settings. Worst directions were selected independently by metric. Archive: e11_protection_guard8_alignment_report.json.

Added a qualitative comparison of E11 protection and skip plus jitter using archived validation masks. Scanned every 25th frozen validation image and selected distinct 320-pixel crops with strong disagreement in both directions for crop errors and weed recovery.
