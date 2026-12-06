# CropAndWeed training label mapping

`configs/label_mapping.yaml` defines `cropandweed-phase2-v1`. Targets are background 0, crop 1, weed 2, and ignore 255. The mapping covers all 101 documented raw IDs in the pinned release. Raw masks and box labels remain available with their original IDs. The fingerprint combines the version, source commit, and sorted raw-to-target pairs. [Pinned fine IDs and `CropOrWeed2` implementation](https://github.com/cropandweed/cropandweed-dataset/blob/e471c47971af431f4fb8d7463f6b4c9e2b3b35fa/cnw/utilities/datasets.py)

## Evidence and decisions

The starting assignments are the 19 crop IDs and 57 weed IDs in the official `CropOrWeed2` code. The published supplement's Crop/Weed column supplies roles for all 12 omitted IDs observed in the annotation archive. Eleven further omitted IDs have neither an observed annotation nor a matched role in the supplement. Keep those IDs at 255 until the dataset authors supply an applicable role. Only raw Soil maps to background. Keep raw Vegetation at ignore because the authors describe it as tiny or ambiguous non-specific vegetation. [Official class table](https://github.com/cropandweed/cropandweed-dataset/blob/e471c47971af431f4fb8d7463f6b4c9e2b3b35fa/cnw/utilities/datasets.py) · [WACV supplement, Tables 6–8](https://openaccess.thecvf.com/content/WACV2023/supplemental/Steininger_The_CropAndWeed_Dataset_WACV_2023_supplemental.pdf) · [WACV paper, §3.1](https://openaccess.thecvf.com/content/WACV2023/papers/Steininger_The_CropAndWeed_Dataset_A_Multi-Modal_Learning_Approach_for_Efficient_Crop_WACV_2023_paper.pdf)

Raw ID 22 is a source disagreement. Supplement Table 6 marks the generic Poppy label (`Papaver`) as Crop, and the pinned code includes it under Weed in `CropOrWeed2`. Supplement Table 8 also places the coarse Poppy category under Weed. This mapping ignores raw 22 and keeps the separate raw ID 85 Red poppy as Weed, consistent with its species role in Table 7. [Pinned `CropOrWeed2` implementation](https://github.com/cropandweed/cropandweed-dataset/blob/e471c47971af431f4fb8d7463f6b4c9e2b3b35fa/cnw/utilities/datasets.py#L222-L227) · [WACV supplement, Tables 6–8](https://openaccess.thecvf.com/content/WACV2023/supplemental/Steininger_The_CropAndWeed_Dataset_WACV_2023_supplemental.pdf)

| Raw ID | Pinned label | Target | Basis | Mask pixels | Box rows |
| ---: | --- | --- | --- | ---: | ---: |
| 14 | Courgette | Crop | Table 6 | 573,248 | 22 |
| 16 | Radish | Ignore | Role unavailable | 0 | 0 |
| 17 | Asparagus | Ignore | Role unavailable | 0 | 0 |
| 19 | Flat leaf parsley | Crop | Table 6 | 2,374,776 | 35 |
| 20 | Curly leaf parsley | Crop | Table 6 | 3,832,344 | 35 |
| 21 | Cowslip | Crop | Table 6 | 6,566,547 | 108 |
| 22 | Poppy | Ignore | Source disagreement | 325,564 | 25 |
| 23 | Hemp | Ignore | Role unavailable | 0 | 0 |
| 25 | Sage | Crop | Table 6 | 114,740 | 23 |
| 28 | Clover | Ignore | Role unavailable | 0 | 0 |
| 40 | Purslane | Weed | Table 6 | 3,376,459 | 70 |
| 43 | Spurge | Ignore | Role unavailable | 0 | 0 |
| 46 | Cleavers | Weed | Table 6 | 151,428 | 35 |
| 53 | Common mugwort | Weed | Table 6 | 10,718 | 2 |
| 55 | Groundsel | Ignore | Role unavailable | 0 | 0 |
| 73 | Creeping crowfoot | Ignore | Role unavailable | 0 | 0 |
| 82 | Wild pansy | Weed | Table 7 | 424,286 | 263 |
| 90 | Manyseeds | Ignore | Role unavailable | 0 | 0 |
| 92 | Chives | Ignore | Role unavailable | 0 | 0 |
| 93 | Garlic | Crop | Table 7 | 4,336 | 2 |
| 95 | Wild carrot | Weed | Table 7 | 511,438 | 69 |
| 97 | Giant fennel | Ignore | Role unavailable | 0 | 0 |
| 98 | Common horsetail | Ignore | Role unavailable | 0 | 0 |
| 99 | Common dandelion | Weed | Table 7 | 14,947 | 1 |
| 255 | Vegetation | Ignore | Fallback vegetation | 7,566,949 | 33,000 |

## Release coverage

These counts apply the versioned mapping to the full official annotation inventory. The class decisions came from the source documents. The inventory counts measure their coverage before manifest creation. Box totals include the original flagged geometries. [Phase 1 dataset analysis](dataset_analysis.md)

| Target | Mask pixels | Box rows |
| --- | ---: | ---: |
| Background | 16,232,771,090 | 0 |
| Crop | 272,415,520 | 20,990 |
| Weed | 269,625,517 | 57,938 |
| Ignore | 7,892,513 | 33,025 |

The 12 restored fine IDs contribute 17,955,267 pixels and 665 box rows. The mapping fingerprint is `1fedd737d3f36a86626e77a053f7e69d4fca01b6feff6cf46d3634d212cecef2`.
