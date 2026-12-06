# Research roadmap

| Phase | Work | Acceptance criteria |
| --- | --- | --- |
| 1 | Official acquisition, verification, inventory, and EDA | Verify the source contract and exercise the scripts on bounded inputs. Publish available evidence, statistics, figures, and unresolved data requirements. Pause for review. |
| 2 | Label mapping, session split, native patching | Audit omitted labels, freeze reproducible split manifests, test leakage, and compare native and resized label detail without using held-out data for choices. |
| 3 | Augmentation and sampling | Check alignment and validate the effect of configurable transformations and weed-aware sampling on validation data. |
| 4 | ResNet34 U-Net baseline | Pass tiny-subset overfit, metric, and checkpoint-resume checks before approving GPU experiments. |
| 5 | DINOv3 stages | Verify official weights and token APIs, benchmark memory, compare frozen linear head and fusion, then test partial fine-tuning. |
| 6 | CNN spatial branch | Compare hybrid fusion against the same encoder and evaluation protocol. |
| 7 | Losses and crop protection | Measure crop-to-weed errors and weed recall under controlled loss ablations. |
| 8 | Training infrastructure | Support repeatable runs and resumable Colab checkpoints with memory and throughput logs. |
| 9 | Inference | Reconstruct native dimensions with overlap and fused logits. Test border coverage. |
| 10 | Evaluation | Validate pooled metrics, boundary metrics, and instance recall when source support is verified. Evaluate held-out data after choices are fixed. |
| 11 | Ablations | Use fixed manifests, explicit experiment parents, comparable budgets, and repeated seeds as resources permit. |
| 12 | Visualization | Produce reproducible figures, qualitative examples, and failure analysis for the report. |

## Phase 1 implementation order

1. Inspect the workspace, local Python and storage, and the official repository and paper.
2. Record pinned source references and the annotation contract. Implement acquisition planning, acquisition, and integrity checks.
3. Implement dataset inventory, exploratory tables, plots, and the notebook. Test corrupted, ambiguous, and incomplete synthetic samples and inspect bounded official evidence where available.
4. Document source-confirmed properties, measured coverage, and the data needed to complete the full-release analysis. Pause for review.

## Phase 2 implementation order

1. Acquire and verify the full paired release, screen RGB duplicates, and check for reliable site metadata.
2. Resolve fine IDs against the pinned official sources and publish a versioned target mapping.
3. Allocate and validate session-disjoint manifests with site and duplicate groups where supported.
4. Verify aligned resize and native crop paths, deterministic validation and test tiling, and native-resolution reconstruction. Compare weed detail using the training split.

## Phase 3 implementation order

1. Add independently configurable geometry, photometric transforms, and degradation. Check RGB–mask alignment, ignore padding, and deterministic evaluation behavior.
2. Audit uniform and class-aware native crops on the same sampled training IDs. Report requested modes, achieved modes, and fallbacks.
3. Investigate isolated weed Copy-Paste on the frozen training split, and inspect the outputs before including it in a model experiment.
4. Publish the training audit and notebook. Compare effects on segmentation performance in the baseline training phase.

## Phase 4 implementation order

1. Implement the official pretrained ResNet34 encoder and U-Net decoder. Verify input and output geometry, ignored-pixel loss, and pooled confusion metrics on CPU.
2. Check gradient flow, checkpoint writes, and continuation with the local smoke workload. Compare interrupted and uninterrupted runs in a seeded test.
3. Export a fixed, balanced bank of 24 aligned training patches at 512 pixels and run the Colab overfit check with a checkpoint interruption after epoch one.
4. Review the GPU report before starting the 30-epoch baseline. Use validation Weed IoU for checkpoint selection and monitor weed recall and crop-to-weed error.
