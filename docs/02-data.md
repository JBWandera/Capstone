# 2. Data: acquisition, cleaning and splitting

Notebooks: [`01_data_acquisition`](../notebooks/01_data_acquisition.ipynb), [`02_data_cleaning_and_split`](../notebooks/02_data_cleaning_and_split.ipynb). Code: `src/afroviewz/data/`. Settings: `configs/sources.yaml`.

## 2.1 Sources

| Source | Region | View | Use | Licence |
|---|---|---|---|---|
| [Road Pothole Images](https://scholar.sun.ac.za/handle/10019.1/97191), Stellenbosch University | South Africa | Dashcam (GoPro), 1600 x 1200 | train, valid, test | CC0 1.0 |
| [pothole-detection-6vpbs](https://universe.roboflow.com/project-etnb9/pothole-detection-6vpbs) | Mixed | Close-up phone photos, some outlines | train, valid, test | CC BY 4.0 |
| [potholes-detection-jbnou](https://universe.roboflow.com/muhammadmoin-arxtl/potholes-detection-jbnou) (the original capstone data) | Mixed | Close-up phone photos | train, valid, test | CC BY 4.0 |
| [Mapillary](https://www.mapillary.com) street photos | Uganda: Kampala, Entebbe, Masaka, Mbale, Lira | Street level, mostly car mounted | never trained on: Uganda scan | CC BY-SA 4.0, credited per photo |

The Ugandan photos were chosen by a reproducible query (`configs/manifests/uganda_mapillary.csv`): photos from 2019 onwards, at least 30 m apart, capped per town (2,000 Kampala, 300 each elsewhere), sampled round robin across capture sequences so no single drive dominates.

## 2.2 One format

Every source is converted to COCO with a single class, `pothole` (`converters.py`). Each image keeps its source, its original split and a **group** key: the original photo for augmented Roboflow copies, and blocks of 50 consecutive frames for the dashcam drives. Groups matter for splitting (2.5).

## 2.3 Cleaning

`coco.clean_annotations` and `build.py`:

* Boxes are clipped to the image; boxes under 4 px a side are dropped; boxes that overlap another box of the same image at IoU 0.95 or more are merged.
* One Roboflow source shipped 3 augmented copies of each photo. Training on copies inflates scores (a copy in train and its twin in test is a leak), so one copy per original is kept: **1,622 baked-in copies dropped**.
* Pothole free dashcam frames are capped at 2,500 so they do not swamp the potholes.

## 2.4 Duplicates

Dashcam drives and re-uploaded datasets repeat scenes. `dedup.py` finds them in two steps:

1. Perceptual hash (pHash) of every image, compared with 8-band bucketing so 7,452 images do not need 27 million comparisons.
2. Every candidate pair is confirmed on pixels (mean absolute difference of 64 x 64 thumbnails). pHash alone chained a whole drive of similar road frames into one cluster of 713 images; the pixel check broke that up (largest cluster now 86).

Result: **1,560 exact repeats removed**, **267 near duplicate clusters** holding 1,025 images kept together. 74 clusters span two sources: the same photo published twice.

![Near duplicate clusters](figures/dedup_clusters.jpg)

## 2.5 The split

`split.grouped_split` assigns whole groups, never single images, to train, valid or test (80 / 10 / 10 per source), balancing both image and box counts. Near duplicate clusters merge their groups first, so a scene and its near copy always land together. The notebook checks this explicitly: *no group and no near duplicate cluster spans two splits.*

| Split | Images | Potholes | Pothole free |
|---|---|---|---|
| train | 4,766 | 6,689 | 1,873 |
| valid | 534 | 907 | 160 |
| test | 592 | 846 | 237 |

Per source in the test split: 445 dashcam frames (488 potholes), 111 + 36 phone photos (256 + 102 potholes).

The exact split the models were trained on is frozen in `configs/manifests/afroviewz-v1_frozen_splits.csv`. Rebuilding the dataset from the sources reproduces it image for image (checked in notebook 07).

## 2.6 Storage

Images are too large for Git. The processed dataset lives in a private Hugging Face dataset repo, with the manifests in this repository so anyone with the sources can rebuild it.
