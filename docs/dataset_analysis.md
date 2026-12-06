# CropAndWeed Phase 1 dataset analysis

## Release and annotation format

The WACV 2023 paper reports 8,034 annotated images, 111,953 annotated instances, 929 annotated recording sessions, and 74 plant categories. The paper describes 16 crop and 58 weed categories plus fallback vegetation, and reports analysis at 1920 × 1088. The reported subset breakdown is below. [WACV paper, Table 1 and §3–4](https://openaccess.thecvf.com/content/WACV2023/papers/Steininger_The_CropAndWeed_Dataset_A_Multi-Modal_Learning_Approach_for_Efficient_Crop_WACV_2023_paper.pdf) · [Supplementary taxonomy](https://openaccess.thecvf.com/content/WACV2023/supplemental/Steininger_The_CropAndWeed_Dataset_WACV_2023_supplemental.pdf)

| Published coverage | Experimental | Application | Total |
| --- | ---: | ---: | ---: |
| Images | 4,990 | 3,044 | 8,034 |
| Recording sessions | 665 | 264 | 929 |
| Instances | 66,877 | 45,076 | 111,953 |

| Stream | Released form |
| --- | --- |
| RGB | `images/<stem>.jpg`, checked with fully decoded 1920 × 1088 RGB JPEGs in the paired sample |
| Semantic labels | `labelIds/CropAndWeed/<stem>.png`, single-channel 8-bit IDs |
| Instance boxes and stems | `bboxes/<stem>.csv`, headerless `left,top,right,bottom,label_id,stem_x,stem_y`. The official setup moves these to `bboxes/CropAndWeed/`. A zero-byte CSV can be a valid negative. |
| Environmental data | `params/<stem>.csv`, header `moisture,soil,lighting,separability` and one row of integer codes |
| Sample and session identity | `ave-SSSS-IIII` for Application and `vwg-SSSS-IIII` for Experimental. Use the full prefixed `SSSS` group as the session key. |

The released annotations identify instances with boxes and stem points. Semantic PNGs encode classes. Bounding-box area and same-label pixels within a box are the size measures used here. Overlap between boxes can count the same semantic pixels more than once. Geometry uses endpoint differences for the EDA. Verified box edges can reach column 1920 or row 1088. Individual instance masks and site identifiers have not been verified in the official files. The documented metadata categories describe conditions, and the paper describes additional recording information such as GPS. [Official README](https://github.com/cropandweed/cropandweed-dataset/blob/e471c47971af431f4fb8d7463f6b4c9e2b3b35fa/README.md) · [WACV paper, §3](https://openaccess.thecvf.com/content/WACV2023/papers/Steininger_The_CropAndWeed_Dataset_A_Multi-Modal_Learning_Approach_for_Efficient_Crop_WACV_2023_paper.pdf)

## Taxonomy

The pinned `CropAndWeed` class table defines 101 raw IDs. ID 0 means Soil, IDs 1–99 represent fine labels, and ID 255 means Vegetation. Fine labels can represent growth stages or groups. The 74 published plant categories describe a different unit from raw IDs. `CropOrWeed2` assigns 19 fine IDs to Crop and 57 to Weed. Its mapper assigns omitted values to the derived background and skips a mask with no assigned label. The project verifier and EDA use raw annotations, and the EDA groups omitted fine IDs and Vegetation under an audit-only ignore group. Per-ID tables retain each original value. [Pinned class table](https://github.com/cropandweed/cropandweed-dataset/blob/e471c47971af431f4fb8d7463f6b4c9e2b3b35fa/cnw/utilities/datasets.py) · [Official mapping script](https://github.com/cropandweed/cropandweed-dataset/blob/e471c47971af431f4fb8d7463f6b4c9e2b3b35fa/cnw/map_dataset.py)

The 23 fine IDs outside the official binary mapping are `14, 16, 17, 19, 20, 21, 23, 25, 28, 40, 43, 46, 53, 55, 73, 82, 90, 92, 93, 95, 97, 98, 99`. Examples include courgette, garlic, purslane, and wild carrot. Phase 2 needs a documented review against the supplementary taxonomy before assigning these labels for training. Tiny or visually ambiguous vegetation merits explicit handling because the paper assigns some of those objects to fallback Vegetation. [Pinned class table](https://github.com/cropandweed/cropandweed-dataset/blob/e471c47971af431f4fb8d7463f6b4c9e2b3b35fa/cnw/utilities/datasets.py) · [WACV paper, §3](https://openaccess.thecvf.com/content/WACV2023/papers/Steininger_The_CropAndWeed_Dataset_A_Multi-Modal_Learning_Approach_for_Efficient_Crop_WACV_2023_paper.pdf)

## Official annotation archive

The official annotation TAR contains 8,034 semantic PNGs, 8,034 box CSVs, and 8,034 metadata CSVs. The 110,620,672-byte archive passed staged extraction and TAR integrity checks. Its locally recorded SHA-256 is `52444898ff142e95051c40073121fd509f2dee9e7766eadd8608b52785584041`. The installed snapshot is recorded in `data/raw/official_annotations/.cropandweed-release.json`. The four RGB TARs account for about 10.58 GiB of additional transfer. [Official download host](https://vitro-testing.com/test-data/)

The local inventory confirmed the published counts and subset breakdown using annotation keys, session keys, and box rows. All 8,034 masks decoded as 1920 × 1088 grayscale PNGs and 8,034 metadata CSVs parsed. The masks contain 86 original IDs and the boxes use 85. All observed IDs are documented. See `data/metadata/official_annotations/inventory_summary.json` and `inventory.csv`.

| Audit group | Native mask pixels | Box rows |
| --- | ---: | ---: |
| Background | 16,232,771,090 | 0 |
| Crop | 258,949,529 | 20,765 |
| Weed | 265,461,805 | 57,523 |
| Ignore | 25,522,216 | 33,665 |

The ignore totals include 7,566,949 pixels and 33,000 box rows labeled raw Vegetation. The omitted fine IDs account for 17,955,267 pixels and 665 box rows. The masks divide into 3,012 with weed only, 2,972 with both mapped groups, 1,721 with crop only, and 329 with neither. The 234 soil-only masks correspond exactly to the 234 empty box CSVs. Crop dominates 4,147 masks and weed dominates 3,558, using the count of pixels in each mapped group.

The verifier returned status 1 for 149 boxes in 95 images with zero width or height under the endpoint-difference convention. All 149 are raw-ID 255. It also flagged 430 stems in 190 images exactly at the right or bottom image extent, and 248 parameter disagreements relative to the first sample within their session, across 30 sessions. The raw records are preserved. Use per-image environmental codes for context analysis, and review edge and zero-area annotations before using box geometry for downstream tasks. See `data/metadata/official_annotations/issues.csv` for the affected files and rows.

### Small-weed detail across the annotation archive

Among 57,523 mapped weed boxes, 57,522 have positive same-label semantic support and 10,654 overlap another box of the same raw ID. The overlap can inflate individual support estimates. We used the 15,542 weed boxes with 1–256 same-label pixels as a descriptive small-weed group. Each resize fits the entire image into the listed maximum side and uses nearest-neighbor mask sampling. Centered crops retain the original pixel density.

| Maximum side or crop side | Median resized support | Small boxes losing all resized support | Median centered native crop support | All weed boxes retaining full centered native crop support |
| ---: | ---: | ---: | ---: | ---: |
| 448 | 10 px | 6 | 184 px | 98.50% |
| 512 | 13 px | 4 | 184 px | 98.85% |
| 768 | 29 px | 1 | 184 px | 99.64% |
| 1024 | 52 px | 2 | 184 px | 99.89% |

Every small-group box retained full measured support in the centered native crops. The comparison establishes the pixel sampling effect of a centered window. Typical training crops and model performance still require experiments. See `results/phase1_official_annotations/scale_summary.csv` and `figures/weed_support_by_resolution.pdf`. The 256-pixel descriptive cutoff stays provisional until training data are selected and independent evaluation thresholds are defined.

## Paired official sample

The sample includes the three upstream corrected JPEGs, the first original JPEG of each image TAR, and two legitimate negative images. All nine pair with original masks, box files, and metadata. The verifier found zero errors or warnings. The files cover seven sessions, with two Experimental and seven Application images. `data/raw/official_sample/sample_provenance.json` records URLs, member byte offsets where available, and SHA-256 hashes. All 36 file digests were independently recomputed. The selection is a convenience sample for pipeline verification. [Upstream JPEG corrections](https://github.com/cropandweed/cropandweed-dataset/issues/1)

| Audit group | Native pixels | Box rows |
| --- | ---: | ---: |
| Background | 18,476,772 | 0 |
| Crop | 252,109 | 40 |
| Weed | 56,736 | 36 |
| Ignore | 15,023 | 32 |

Five images contain zero mapped weed pixels and six contain zero mapped crop pixels. The two negatives have distinct JPEGs, all-zero semantic masks, and empty box CSVs. The sample includes one diffuse-light image and eight sunny images. Exact SHA-256 and near-duplicate dHash screening at Hamming distance ≤5 returned zero candidate image pairs. Corpus-wide RGB brightness, RGB alignment, visual difficulty across environments, and duplicate leakage are pending the image archives and split manifests.

Across the 12 weed boxes with positive same-label support of at most 256 pixels, median native support was 175 pixels. Median support after fitting a whole image inside 448, 512, 768, and 1024 pixels was respectively 10, 11.5, 28.5, and 50.5 pixels. Each centered native crop retained the measured support in this sample. The 256-pixel cutoff is a descriptive reference. A future evaluation threshold will be derived from training data. See `results/phase1_official_sample/scale_summary.csv` and `figures/weed_support_by_resolution.pdf` for the paired sample results.

## Preprocessing questions for review

1. Audit omitted fine IDs against the supplementary taxonomy and keep raw 255 as uncertain supervision. Retain a report of how many training labels and pixels each mapping decision affects.
2. Use the prefixed session key when constructing the 70/15/15 split. Check source metadata and RGB duplication for evidence of repeated sites. Inspect flagged cross-session pairs before freezing split manifests.
3. Compare 512-pixel native crops with aspect-preserving whole-image resizing using training and validation data. Track loss of same-label support and truncation for the small end of the weed distribution, and use full native resolution for evaluation.
4. Stratify training and validation diagnostics by mapped plant composition, lighting, and subset. Treat difficult examples and fallback vegetation as separate audit signals when checking crop-to-weed errors.

## Phase 2 full RGB audit

The complete installed release yielded 8,034 usable RGB–mask pairs at 1920 × 1088. The verifier reproduced the same annotation findings as the annotations-only run. No RGB images carried EXIF. The filename convention identifies recording sessions, and a reliable site key remains unavailable.

The RGB screen hashed all files and checked 64-bit dHash pairs through Hamming distance five. It found zero byte-identical image pairs and 72 perceptual candidates. The 49 cross-session candidates were visually inspected in side-by-side contact sheets. Review found no matching plant and soil landmarks sufficient to confirm a shared scene. Similar fields or near duplicates beyond the screen's coverage remain possible. Outputs are in `data/metadata/cropandweed/` and `results/phase2_duplicate_review/`.

The frozen `cropandweed-v1` manifest assigns 5,618 training images from 649 sessions, 1,208 validation images from 141 sessions, and 1,208 test images from 139 sessions. The full prefixed session identifiers are disjoint. The manifest and its source fingerprints are in `data/splits/cropandweed-v1/`. Rare fine-ID coverage is reported per split in `split_summary.json`.

### Frozen training split resolution comparison

The Phase 2 comparison used all 5,618 training images and the `cropandweed-phase2-v1` label mapping. Of 40,964 mapped weed boxes with positive same-raw-ID support and usable geometry, 11,310 had at most 256 support pixels. This descriptive group retained a median of 183 pixels in centered native crops at every size. Whole-image resizing gave medians of 10, 13, 29, and 52 pixels at maximum sides of 448, 512, 768, and 1024. The corresponding counts of boxes with no remaining support were 4, 2, 1, and 1. At 512, centered crops retained all measured support for 98.89% of all positive-support weed boxes and for every box in the descriptive small group. The measurement is based on same-label support in boxes and describes centered windows. Results and the exact training population are recorded in `results/phase2_training_detail/`.
