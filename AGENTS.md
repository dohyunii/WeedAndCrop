# Crop and Weed Semantic Segmentation

- Follow `ROADMAP.md` and update `PROGRESS.md` after each significant milestone. Record methodological choices in `docs/decisions.md` and experiment evidence in `docs/experiment_log.md`.
- Keep source code in `src/`, command-line entry points in `scripts/`, configurations in `configs/`, and notebooks focused on exploration and invoking reusable modules.
- Keep the archived source files and raw annotations intact. Check dataset layouts, IDs, and metadata against official sources. Report omissions, ambiguity, and invalid labels explicitly.
- Reserve target IDs 0 for background, 1 for crop, 2 for weed, and 255 for ignore. Preserve original IDs alongside derived annotations. Treat the Phase 1 taxonomy groups as descriptive and verify the final mapping before training.
- Group future splits by the full recording-session key and use verified sites where feasible. Keep test data outside preprocessing choices, threshold selection, and model selection.
- Use Weed IoU as the primary checkpoint metric after implementing training. Track crop-to-weed error, weed recall, boundaries, and small-weed performance.
- Check storage and download requirements before bulk acquisition. Obtain approval before expensive training. Keep datasets, results, checkpoints, and credentials out of Git.
- Run relevant tests and inspect real outputs before reporting completion. Mark synthetic evidence as synthetic. Report failed checks and unavailable evidence.
- Phase 1 ends at a review milestone. Wait for approval to start Phase 2.
