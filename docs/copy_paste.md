# Weed Copy-Paste pilot

The opt-in pilot uses the frozen training assignment, original semantic PNGs, and the released box and stem annotations. A candidate is an 8-connected component of one raw weed label within a single annotated box. The stem must be on that component. A four-pixel soil margin and checks for neighboring boxes, other foreground, and components continuing past the box reduce ambiguity. The default area range is 16 to 4,096 pixels, with a 128-pixel maximum box side. These components approximate instance masks from the available annotations. [Official annotation format](https://github.com/cropandweed/cropandweed-dataset) · [SciPy connected-component labeling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html)

Both source images must be in the matching frozen training manifest and come from different recording groups. The pilot preserves native scale, matches subset, lighting, soil, and moisture metadata, and limits the largest channel difference between local median soil colors to 32 RGB intensity levels. The destination window must consist of raw Soil and avoid annotated boxes or stems. The composite changes RGB and the mapped Weed target only on the placed component. It writes derived audit outputs outside the release directory.

```text
python -m scripts.audit_copy_paste --samples 160 --examples 6 --seed 42
```

The seed-42 audit inspected 1,371 weed boxes from 160 official training images. Of these, 862 were under direct light. The default policy admitted 233 donors and produced six composites from different training recording groups. The pilot restricts placement to diffuse light because initial sunny composites showed missing cast shadows. Subsequent diffuse examples showed acceptable leaf placement for inspection, with artifacts still possible at component boundaries and around soil debris. The gallery is a visual audit. Copy-Paste is disabled in the default data loader and would require a controlled validation experiment before adoption.

The audit writes `results/phase3_copy_paste/summary.json` with sampled IDs, release-bound manifest digest, label mapping fingerprint, rejection counts, source components, and recipient coordinates. `composite_gallery.png` shows the source plant, the recipient soil, the composite, and its target mask.
