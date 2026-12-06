# Progress

## 2026-11-26

- Inspected the workspace. It contains course and proposal documents and no existing Git repository, source code, or local CropAndWeed release.
- The Windows host has Python 3.14.7, NumPy, Pandas, Pillow, and Matplotlib. PyTorch reports a CPU build with no available CUDA. The workspace drive had approximately 202 GiB free at inspection.
- Checked the WACV paper and the upstream repository. The published release uses semantic PNGs, bounding boxes and stems, and environmental metadata. The official setup also replaces three corrupted archive JPEGs with corrected GitHub copies.
- Implemented the acquisition CLI, pinned taxonomy, release and subset verifier, EDA, notebook, and automated integrity tests. The default acquisition action is a storage plan. Explicit annotations-only and full-release actions use the same cache.
- Verified nine paired official samples from seven recording sessions. All 36 source files matched their recorded hashes. The verifier reported zero issues, and EDA produced CSVs and PDF and PNG figures.
- Acquired and safely extracted the 105.5 MiB official annotations TAR. The annotation verifier confirmed the paper's sample, box, session, and subset counts. It recorded 149 zero-width or zero-height box rows, 430 out-of-frame stems at image extents, and 248 environmental-code disagreements within sessions. The four large RGB TARs remain the input required for corpus-wide image-dependent checks.
- Completed annotation-only EDA across all 8,034 masks. Saved raw-label and class tables, box and environmental summaries, and six figures in both PNG and PDF. Among the descriptive small-weed group, median same-label support was 13 pixels in a full image resized to a 512-pixel maximum side and 184 in a 512-pixel centered native crop.
- The Phase 1 suite passed 23 tests and five acquisition subtests. The notebook ran seven code cells successfully on the nine paired samples. `pip check` and Python compilation passed.
- Phase 1 is ready for review. The next milestone requires full-image verification, a review of omitted labels, and frozen session-disjoint split manifests.

## Phase 2

- Approved to proceed. The initial storage plan found 197.27 GiB free and estimated 21.33 GiB for the remaining cache and staged extraction. Resumed official image acquisition using validated bounded byte ranges after an open-ended response stalled.
- Created `cropandweed-phase2-v1`. Restored 12 verified fine IDs and marked generic Poppy raw ID 22 as ignore due to contradictory official classifications. Verified the mapping against original masks and checked source hashes.
- Implemented session-disjoint planning and freezing with optional site and confirmed-duplicate links. The annotation-only plan assigns 5,618 train, 1,208 validation, and 1,208 test rows. It has zero session overlap and is marked planning.
- Implemented whole-image resizing, native patches, weed-aware crop selection, deterministic tiling, logit reconstruction, and a dataset loader. Bounded official samples exercised the new geometry and RGB fingerprint checks.
- Installed the full release from cached, integrity-checked TARs and recorded its fingerprint. A bounded-range retry completed the last RGB archive. Extraction now accepts byte-identical copies of the two release documents carried by each TAR.
- Verified all 8,034 RGB–mask pairs at 1920 × 1088. The annotation verifier reported the same 149 box-geometry flags and 678 warnings as the annotation-only audit. RGB screening found zero byte-identical pairs and 72 perceptual candidates. Review of the 49 cross-session candidates confirmed no scene overlaps at the review scale. The release provides no usable site key.
- Froze `cropandweed-v1` with 5,618 training, 1,208 validation, and 1,208 test images across disjoint sets of 649, 141, and 139 sessions. The manifest is bound to the installed release, the RGB audit, and the versioned mapping.
- Completed the four-size detail comparison on all 5,618 frozen training images. For 11,310 small-support weed boxes, median same-label support was 183 native pixels and 13 after whole-image resizing to a 512-pixel maximum side. Two boxes in this group lost all measured support at 512.
- Verified manifest reproduction and loaded a sample through each official split's dataset entry point. All 56 tests and 11 subtests passed. The preprocessing notebook ran all seven code cells. Phase 2 is complete and ready for review.

## Phase 3 · 2026-11-27

- Implemented train-only augmentation profiles and class-aware patch selection on the frozen split. Confirmed local imports and dependency compatibility for Albumentations 2.0.8, OpenCV Headless 5.1.0.95, SciPy 1.18.1, and NumPy 2.5.3.
- Added a training audit and visualization notebook. The sampling audit uses a shared image sample and crop size for both policies, and checks that supplied training options leave validation tiles identical.
- Audited 512 frozen training images at seed 42 and epoch 0. Weed-containing patches increased from 238 of 512 under uniform sampling to 319 of 512 under class-aware sampling. Crop-positive, weed-free patches decreased from 129 to 113. The class-aware policy fell back to uniform 122 times, including 60 requested weed crops and 62 requested crop-dominant crops.
- Audited isolated weed Copy-Paste on 160 frozen training images. The diffuse-light pilot accepted 233 of 1,371 mapped weed boxes and produced six composites. It remains an opt-in audit because bounding boxes and semantic components approximate instance outlines and can retain boundary artifacts.
- All 91 tests and 11 subtests passed. The augmentation notebook ran all five code cells. Six official training examples reproduced across PyTorch DataLoaders with zero and two workers, and epoch 1 changed augmented outputs. Phase 3 is complete. Baseline validation metrics are a Phase 4 experiment.

## Phase 4 · 2026-11-27

- Implemented the configurable ResNet34 U-Net, masked CE and soft Dice, pooled segmentation metrics, native-grid validation, and resumable AdamW training. Verified PyTorch 2.14.1 and Torchvision 0.29.1 CPU compatibility, official ImageNet weight loading, and finite logits for a real 512-pixel training patch.
- Ran a two-epoch CPU smoke check on six 128-pixel derivatives of official training crops. The runner resumed from epoch one, finished six optimizer steps, and recorded positive encoder and decoder gradient norms. Patch evaluation loss moved from 1.792 to 1.319. Weed IoU stayed low in this short diagnostic.
- Exported and verified 24 fixed 512-pixel patches from 24 frozen training sessions. The notebook preview and extracted training entry point passed on CPU. The Tesla T4 run completed 20 FP16 epochs and 240 optimizer steps and resumed after epoch one. Independently verified the report against the exact patch bank and recomputed metrics from all three confusion matrices.
- The 20-epoch GPU probe finished at 50.21% Weed IoU and 60.97% recall. The verified 60-epoch follow-up used the same 24 patches and finished at 77.81% Weed IoU and 89.26% recall after 720 steps and a checkpoint resume. The overfit check is complete. The full baseline is ready to proceed after approval.
- All 113 tests and 11 subtests passed. A synthetic interrupted run reproduced the uninterrupted model weights and learning rates exactly. Dependency and compile checks passed.
- Full baseline approved. Prepared the Colab notebook and a 203 kB code and manifests bundle with the exact source digests. The notebook keeps archives and checkpoints in Drive and validates on all 1,208 held-out images after each epoch. Resume uses the stable release fingerprint across fresh extractions. GPU baseline results are pending Colab execution.
- Verified all four full-baseline notebook code cells in CPU setup mode against the installed release. The bundled validation ledger accounts for 2,522,396,657 valid pixels in the frozen validation split. All 115 tests and 11 subtests passed, including release relocation and report coverage checks.
- Updated the Colab handoff after a silent training cell was reported. The revised notebook forwards child stdout and stderr into the cell and a persistent `training.log`. The runner reports dataset and model setup stages before the first training batch. The Drive checkpoint and archive paths stay the same.
- Resumed the full baseline from the Colab epoch 3 checkpoint on a Backend.AI RTX A5000. The terminal reported epoch 4 complete with training loss 0.3196 and validation Weed IoU 54.62%. Epochs 5 through 30 remain.
- Backend.AI completed epoch 7 with 55.85% validation Weed IoU. Epoch 8 stopped during validation before saving a checkpoint. Added a local FP32 retry for nonfinite mixed-precision validation batches. Deployment and GPU verification are pending.
- The user reported that a subsequent Backend.AI run completed epoch 8. The epoch report is pending, including validation Weed IoU, runtime, and whether the FP32 fallback ran.
- The user reported that epoch 9 completed on Backend.AI. GPU telemetry peaked at 1,979 MiB of VRAM and showed two utilization regimes. Epoch timings and validation metrics are pending.
- On 2026-11-28, verified the 30-epoch baseline reports and recomputed metrics from all 30 validation confusion matrices. Phase 4 baseline review is complete. Epoch 24 is the validation-selected checkpoint with 66.10% Weed IoU, 81.44% weed recall, and 12.34% crop-to-weed error. Epoch 30 reached 63.21% Weed IoU. Checkpoint contents and held-out test metrics were outside this report review.

## Phase 5 · 2026-11-28

- Implemented E06 with a frozen Meta DINOv3 ViT-L/16 encoder, linear pixel classifier, and the existing native-grid validation and checkpoint runner. Verified official token shapes and head-only gradients on a real training crop with a randomly initialized backbone. Prepared a Backend.AI code bundle and bounded GPU benchmark. Pretrained weights and the GPU result are pending.
- Reviewed the pretrained E06 benchmark on the RTX A5000. BF16 with batch size four completed 16 optimizer steps at 27.83 images/s with 1,466 MiB peak reserved VRAM. The full-data pilot epoch is next.
- Verified E06 epoch 1 on the full frozen validation split. It reached 70.16% Weed IoU and 2.19% crop-to-weed error in 906.48 seconds. The remaining 29 epochs await execution.
- Verified all 30 E06 epochs. Epoch 18 was selected with 75.24% validation Weed IoU, 87.13% weed recall, and 0.72% crop-to-weed error. Epoch 30 reached 75.11% Weed IoU. E07 frozen multi-layer fusion is next.
- Implemented and packaged E07 frozen four-layer fusion. Local CPU and deployment checks passed. The A5000 benchmark is pending.
- Verified the E07 A5000 benchmark. BF16 at batch size four completed 16 optimizer steps at 26.87 images/s with 1,490 MiB peak reserved VRAM. The full-data pilot epoch is next.
- Added an optional validation batch size override to test E07 epoch throughput with existing checkpoints. All 115 tests and 11 subtests passed. A5000 timing remains pending.
- E07 epoch 1 completed in 917.59 seconds at 74.60% validation Weed IoU. This is the reference runtime for the larger validation batch trial.
- Prepared native-grid checkpoint evaluation in parallel with E07. Verified the evaluator on one real validation image with a synthetic ResNet34 checkpoint. The trained E06 checkpoint evaluation is pending on Backend.AI.
- Verified the trained E06 epoch 18 checkpoint report on the first three frozen validation images. Full-split diagnostics are pending.
- Verified full validation for ResNet34 epoch 24 and E06 epoch 18 on the same 1,208 images. E06 led on Weed IoU, while ResNet34 led on weed boundary F1 and small-component recall. E07 full-validation diagnostics are pending.
- Verified all 30 E07 epochs and full validation for the selected epoch 20. It reached 80.28% Weed IoU, 49.34% weed boundary F1, and 50.33% small-component recall. E07 epoch 20 is the starting checkpoint for E08 partial fine-tuning.
- Prepared E08 and packaged the 16-batch GPU benchmark. Local CPU checks confirmed gradients in blocks 21–24 and the fusion decoder. E07 checkpoint loading and CUDA measurements are pending on Backend.AI.
- Verified the E08 A5000 benchmark. It loaded E07 epoch 20 and completed all 16 optimizer steps with encoder and decoder gradients, 22.08 images/s, and 2,922 MiB peak reserved VRAM. The full-data pilot epoch is next.
- Verified E08 epoch 1 at 79.73% validation Weed IoU and 0.29% crop-to-weed error in 944.73 seconds. Epochs 2–10 remain.
- Verified all 10 E08 epochs. Epoch 8 led with 80.60% validation Weed IoU. Full-validation boundary and small-component diagnostics are pending.
- Verified full validation for E08 epoch 8 on all 1,208 frozen images. E08 leads Weed IoU and crop protection. E07 retains higher small-component recall.
- Prepared E09 with 768-pixel native tiles and the E08 epoch 8 parent. The CPU crop and stitching checks passed. The A5000 benchmark is next.
- Verified E09's A5000 benchmark at 12.42 images/s and 3,980 MiB peak reserved VRAM. All 16 steps completed without overflows. Full-data pilot pending.
- Verified E09 epoch 1 at 80.46% Weed IoU and 0.43% crop-to-weed error in 1,122.55 seconds. Epochs 2–10 remain.
- Verified all 10 E09 epochs. Epoch 9 leads at 80.84% Weed IoU and 0.31% crop-to-weed error. Boundary and small-component diagnostics are pending.
- Verified E09 epoch 9 on all 1,208 validation images. Boundary F1 reached 50.04% and small-component recall fell to 41.20%. E09 remains the Weed IoU leader and E07 remains the DINOv3 small-component reference.
- Prepared E10 with a stride-four CNN branch and E09 epoch 9 as its parent. Local shape, gradient, and checkpoint checks passed. The A5000 benchmark is pending.
- Verified E10's A5000 benchmark with the E09 epoch 9 checkpoint. It completed 16 steps at 11.88 images/s and 4,138 MiB peak reserved VRAM. The full-data pilot is next.
- Verified E10 epoch 1 at 81.81% validation Weed IoU and 94.34% weed recall in 1,131.26 seconds. Epochs 2–10 remain.
- Verified all ten E10 epochs. Epoch 5 leads with 83.99% Weed IoU and 0.29% crop-to-weed error. Standalone boundary and small-component metrics are pending.
- Verified E10 epoch 5 on all 1,208 validation images. It leads with 83.99% Weed IoU and 66.11% boundary F1. Small-component recall improved over E09 to 48.92%. E10 is the reference checkpoint for E11 crop protection.
- Prepared the paired E11 control and crop-protection runs from E10 epoch 5. CPU loss checks passed; GPU benchmarks are pending.
- Verified both E11 A5000 benchmarks. Each completed all 16 steps from the same E10 checkpoint at 12.00 images/s and 4,138 MiB peak reserved VRAM. Full-data pilots are next.
- Verified both 10-epoch E11 runs. Each selected epoch 5. Crop protection cut crop-to-weed errors from 155,642 to 77,286 pixels while Weed IoU moved from 84.17% to 84.10%. Boundary and small-component diagnostics are pending.
- Verified both E11 epoch 5 standalone reports on the same 1,208 validation images. Boundary F1 was 66.83% for both arms. Small-component recall was 47.96% for control and 47.35% for protection. Control remains the validation Weed IoU leader.
- Locked the held-out test protocol to E11 control epoch 5 and protection epoch 5. The Backend.AI test bundle is ready. Test metrics are pending.
- Verified both E11 held-out reports on all 1,208 frozen test images. The primary control achieved 83.49% Weed IoU. The crop-protection comparison achieved 83.48% and reduced crop-to-weed errors by 58,995 pixels.
- Prepared a follow-up validation ablation with matched continuations from E11 control epoch 5. One arm adds stride-four and stride-two CNN skips to the DINOv3 decoder. Synthetic warm-start, gradient, and reload checks passed. GPU benchmarks are pending.
- Verified both 16-step spatial-detail A5000 benchmarks. The skip decoder ran at 11.62 images/s with 4,572 MiB peak reserved VRAM. Full validation comparisons are pending.
- Verified both E11 prediction exports on the first 12 frozen validation images and generated a qualitative panel for missed small weeds and boundary pixels. The subset contained no crop-to-weed errors.
- Prepared a mild color-jitter arm matched to the spatial-detail continuation control. Verified RGB changes, unchanged masks, and deterministic repeat draws on 12 real training crops. GPU benchmark pending.
- Verified the color-jitter A5000 benchmark against the matched control. It completed all 16 steps at 9.08 images/s and 4,138 MiB peak reserved VRAM. Full-data validation is pending.
- Verified epoch 1 for all three matched continuation arms. Control, skip, and color jitter scored 84.04%, 84.07%, and 84.00% Weed IoU. Color jitter reduced crop-to-weed errors by 30,391 pixels versus control. Small-component and boundary diagnostics are pending.
- Verified all 30 epochs across the three continuation arms. Selected control epoch 7 at 84.25% Weed IoU, skip epoch 5 at 84.61%, and color jitter epoch 5 at 84.28%. Standalone boundary and small-component evaluations remain pending.

- Prepared the combined skip-decoder and color-jitter arm from E11 control epoch 5 with the matched 10-epoch schedule. Focused CPU tests passed; GPU pilot pending.

- Prepared the matched PCA color augmentation arm. Fit the RGB directions on 128 frozen training crops only. Local geometry and deterministic augmentation checks passed. The A5000 pilot is pending.

- Verified full validation for the control, skip, and color-jitter continuations. Skip led Weed IoU at 84.61%; control led small-component recall at 53.10%. PCA and combined pilots completed epoch 1; their full runs remain pending.

- Verified both PCA and skip-plus-jitter runs completed 10 epochs on Backend.AI. Selected PCA epoch 5 and combined epoch 9. Their standalone validation reports are pending.

- Prepared and uploaded the matched small-weed-centered sampling arm. All 117 tests and 11 subtests passed; A5000 benchmark pending.

- Prepared and uploaded skip plus PCA as a matched arm from E11 control epoch 5. Its configuration differs from PCA-only solely by enabling the skip decoder. GPU pilot pending.

- Verified the small-weed sampler benchmark on Backend.AI at 10.94 crops/s and 4,138 MiB peak reserved VRAM. The full-data pilot is pending.

- Verified full validation for PCA and skip plus standard jitter. The combined arm led small-component recall at 56.48% and boundary F1 at 68.27%. Small-weed sampling and skip plus PCA pilots had entered validation when checked.

- Verified both epoch-1 pilots over SFTP. Small-weed sampling reached 83.91% Weed IoU; skip plus PCA reached 84.16%. Both passed without overflow or FP32 retries. Full training and small-component diagnostics are pending.

- Verified both ten-epoch follow-up histories over SFTP. Small-weed sampling selected epoch 8 at 84.25% Weed IoU. Skip plus PCA selected epoch 7 at 84.68%. Their standalone validation reports are pending.

- Verified both standalone reports on all 1,208 frozen validation images. Small-weed sampling detected 1,082 of 1,983 small regions. Skip plus PCA tied skip plus standard jitter at 1,120 and led exploratory Weed IoU and boundary F1.

- Implemented and uploaded the validation-only treatment footprint simulator. A synthetic check and one real E11 image confirmed crop guard behavior and treated-pixel accounting. Full results pending.

- Completed E11 crop-protection treatment simulation on all 1,208 validation images and verified mask and report provenance. The small-weed sampling and skip-plus-jitter comparisons await Backend.AI mask exports and simulation.

- Verified the full mask-export reports for small-weed sampling and skip-plus-jitter. Both covered all 1,208 validation images and reproduced their previous confusion matrices. Treatment reports were absent at inspection.

- Verified all three treatment simulations over the full frozen validation split. At radius 8 and crop margin 4, E11 protection had the fewest crop contacts and skip plus standard jitter reached the most small regions.

- Generated and inspected the treatment trade-off figure for all 36 settings. It links small-region coverage and background exposure to crop contacts per 1,000 simulated spots.

- Completed the placement-error simulation for three checkpoints on all 1,208 validation images and verified exact zero-shift parity. Figure and reports are archived under results/phase5_dinov3/.

- Assembled and verified the five-page final report with the locked E11 comparison, exploratory validation, qualitative failures, and both treatment simulation figures. The PDF and editable HTML are archived under results/phase5_dinov3/.

- Audited the submission checklist. Confirmed source and notebooks cover preprocessing, training, and evaluation. Updated README setup and run commands, expanded the report with experiment rationales and seven original-source references, and verified the seven-page PDF, three embedded figures, and all 45 validation table values.

- Implemented validation-only shadow and haze conditions. Confirmed aligned masks and consistent overlap on a real image. Backend.AI upload timed out; GPU weather evaluation pending.

- Uploaded the weather stress-test bundle to Backend.AI and verified the round-trip SHA-256. Shadow and haze validation jobs are pending.

- Added and uploaded the independent 90-degree rotation validation mode. Real-image rotation and reconstruction were verified locally with synthetic logits. GPU stress results are pending.

- Verified full rotation, shadow, and haze validation for the E11 control checkpoint on 1,208 images. The combined-model reports are still pending retrieval.

- Retrieved and verified all three validation stress reports for skip plus standard color jitter. It outperformed E11 control in absolute Weed IoU, boundary F1, small-weed detections, and crop-to-weed pixel count under all three shifts. Shadow still caused 237 fewer small-weed detections than its own clean baseline.

- Prepared and uploaded the shadow augmentation ablation configs. Five dataset tests passed and a synthetic RGB/mask check verified deterministic application and exact label preservation. GPU benchmark and training are pending.

- Verified the shadow augmentation benchmark on the RTX A5000 via SFTP. All 16 steps completed with zero overflows or skipped batches. Full training and accuracy evaluation are pending.

- Verified all ten shadow augmentation epochs via SFTP. Epoch 9 led clean validation Weed IoU at 84.6349%. Standalone clean and shadow reports were absent at retrieval.

- Verified clean and synthetic-shadow validation reports for shadow augmentation epoch 9 on all 1,208 frozen validation images. Under shadow it detected 59 more small weed components and mislabeled 4,507 more crop pixels as weed than skip plus jitter.

- Implemented and uploaded a bounded masked DINOv3 feature prediction pilot. The synthetic CPU objective and gradient check passed. The GPU pilot and downstream comparison are pending.

- Verified full rotation and haze validation for the shadow-augmented checkpoint and confirmed the 16-step masked SSL pilot produced a checkpoint file on Backend.AI. Downstream SSL evaluation is pending.

- Implemented and uploaded matched SSL and official-weight block initialization for the skip-plus-jitter recipe. Both branches passed synthetic reload checks. GPU benchmarks are pending.

- Verified both matched SSL benchmarks on RTX A5000. Each completed 16 BF16 optimizer steps without overflows or ignored batches. Matched supervised accuracy runs are pending.

- Verified both matched SSL runs completed ten epochs. Clean Weed IoU selected SSL epoch 5 and official-weight control epoch 7. Standalone clean evaluations for small-weed and boundary metrics are pending.

- Verified both full clean SSL validation reports on 1,208 images. The official-weight control detected 163 more small weed components and mislabeled 25,567 fewer crop pixels than masked SSL.

- Verified the official-weight SSL control checkpoint on the full shadow, haze, and rotation validation conditions. Across clean validation and all three shifts, it detected more small weed components and mislabeled fewer crop pixels than skip plus jitter and its shadow-augmented variant.

- Verified the official-weight control treatment simulation on all 1,208 clean validation images. At a 12-pixel radius and 8-pixel crop guard it reached 1,423 of 1,983 small regions with 1.242 simulated crop contacts per 1,000 spots.

- Verified the official-weight control placement-error simulation with exact zero-shift parity. At 8 pixels the worst crop contact rate was 1.3003 per 1,000 spots and minimum small-region coverage was 1,316 of 1,983.

- Completed the matched E11 protection placement-error simulation on local CPU. At an 8-pixel shift with a 12-pixel radius and 8-pixel guard, E11 reached at least 1,136 small regions with at most 1.223 crop contacts per 1,000 spots, versus 1,316 and 1.300 for official-weight control.

- Updated the final report and placement-error figure with the matched crop guard comparison and the shadow augmentation and masked SSL results.

- Expanded the report research question into four measurable subquestions and added four real validation prediction examples.

- Revised the final report around the problems that motivated each model change, with a conclusion tying the locked evaluation to the matched treatment simulation.

- Updated the report and figure labels with descriptive model names, split main and exploratory comparisons, and distinguished proposed explanations from measured effects.
