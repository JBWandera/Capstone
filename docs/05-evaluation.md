# 5. Evaluation

Notebook: [`07_evaluation`](../notebooks/07_evaluation.ipynb). Code: `src/afroviewz/eval/detection.py`.

## 5.1 Method

* **Metric:** COCO mean average precision (pycocotools) on all predictions down to a score of 0.001, the standard way. The original capstone reported mAP after a 0.5 confidence cut, which understates it; every model here, the original included, is scored the same way.
* **mAP50** counts a detection as correct when it overlaps a labelled pothole by at least 50% (IoU 0.5). **mAP50:95** averages strictness from 0.5 to 0.95.
* **Uncertainty:** 95% intervals from 200 bootstrap resamples of the test images. A difference is only called real when the intervals do not overlap.
* **Operating threshold** for precision and recall: the score that maximises F1 on the **validation** split, then applied unchanged to test.
* **Breakdowns:** per source, and per pothole size measured at each model's own input resolution (small under 32 x 32 px, medium up to 96, large above).
* **One test split for all:** 592 images, 846 potholes, frozen before training.

## 5.2 Results

![Test mAP50 of every run, with 95% intervals](figures/results_map50.png)

| Run | Model | Input | mAP50 (95% CI) | mAP50:95 | Precision | Recall | ms per image (L4) |
|---|---|---|---|---|---|---|---|
| E5 | RF-DETR Small, road band crop | 704 | **0.730** (0.689 to 0.778) | **0.413** | 0.755 | 0.701 | 12.4 |
| E5 | RF-DETR Medium, road band crop | 576 | 0.700 (0.653 to 0.747) | 0.387 | 0.709 | 0.695 | 8.6 |
| E4 | RF-DETR Small, road band crop | 512 | 0.694 (0.655 to 0.742) | 0.377 | 0.743 | 0.651 | 8.5 |
| E3 | RF-DETR Small | 704 | 0.667 (0.624 to 0.715) | 0.364 | 0.725 | 0.619 | 13.9 |
| E5 | RF-DETR Nano, road band crop (**app**) | 384 | 0.643 (0.599 to 0.694) | 0.344 | 0.724 | 0.599 | 4.6 |
| E2 | RF-DETR Medium | 576 | 0.628 (0.584 to 0.679) | 0.334 | 0.700 | 0.602 | 9.7 |
| E1 | YOLO26 small (baseline) | 640 | 0.600 (0.556 to 0.648) | 0.313 | 0.641 | 0.585 | 6.9 |
| E2 | RF-DETR Small | 512 | 0.578 (0.542 to 0.627) | 0.313 | 0.659 | 0.582 | 8.0 |
| E2 | RF-DETR Nano | 384 | 0.522 (0.476 to 0.575) | 0.273 | 0.664 | 0.511 | 5.5 |
| E0 | Original capstone model (RF-DETR Base) | 560 | 0.350 (0.304 to 0.422) | | | | |

INT8 version of the app model (devices without WebGPU): mAP50 0.623, mAP50:95 0.333.

## 5.3 What changed the numbers

![Per source mAP50](figures/results_per_source.png)

**Round 1: size alone is not the answer.** Medium beat Small and Nano, but every model was weak on the dashcam frames (Small: 0.46 mAP50) while scoring 0.7 to 0.84 on phone photos. The EDA had predicted this: the dashcam potholes are tiny.

**Round 2: one change at a time on RF-DETR Small.**

* The **road band crop** (E4) raised dashcam mAP50 from 0.46 to 0.66 and overall from 0.578 to 0.694, at the same speed. Its interval (0.655 to 0.742) does not overlap Small's (0.542 to 0.627): a real gain.
* A **704 px input** (E3) raised dashcam mAP50 to 0.61 and overall to 0.667, but made every image 75% slower.

**Round 3: the crop everywhere.**

* Crop and 704 px together (E5 Small) **add up**: 0.730 overall, 0.71 on dashcam frames, and recall on the smallest potholes up from 0.47 to 0.67. Best model.
* Medium with the crop (0.700) is no better than Small with the crop at 512 (0.694): model size is not the bottleneck, the pixels per pothole are.
* Nano with the crop rose from 0.522 to 0.643, better than round 1's Medium while twice as fast. This is the app model.

Recall on small potholes at the operating threshold:

| Run | Small | Medium | Large |
|---|---|---|---|
| E2 RF-DETR Small | 0.47 | 0.61 | 0.87 |
| E4 Small + crop | 0.60 | 0.57 | 0.86 |
| E5 Small 704 + crop | **0.67** | 0.53 | 0.86 |
| E5 Nano + crop (app) | 0.53 | 0.59 | 0.90 |

## 5.4 The original model on the same test

The original capstone checkpoint (RF-DETR Base at 560 px, trained on one Roboflow dataset) scores **0.350 mAP50** (0.304 to 0.422) on the same 592 images:

| | Original model | Best now | App model |
|---|---|---|---|
| All test images | 0.350 | 0.730 | 0.643 |
| Dashcam frames | 0.09 | 0.71 | 0.58 |
| Photo sources it never saw | 0.26 | 0.71 | 0.62 |
| Its own capstone photos | 0.95 (not fair, see below) | 0.88 | 0.82 |

The 0.95 on its own capstone photos is not a fair number: 34 of those 36 test photos were in its original training or validation data. The lesson is the central one of this project: a model trained and tested on one small dataset looked excellent on familiar photos and failed on new roads.

## 5.5 Errors

![Validation precision against recall for every run](figures/pr_curves_valid.png)

The best run's most frequent false alarms are close-up photos crowded with patches, puddles and broken asphalt, where the labels themselves are inconsistent about what counts as one pothole. Its most frequent misses are distant, shallow dashcam potholes a few pixels high.

![Most false alarms](figures/errors_false_alarms.jpg)
![Most missed potholes](figures/errors_missed.jpg)

## 5.6 The browser model matches the trained model

The app does not run PyTorch, so the conversion was tested too: the ONNX model in Python matches PyTorch exactly on 40 test images, and the app in the browser matches the Python ONNX pipeline on the reference photos (section 8). An early bug, where the browser resized images with antialiasing while training did not, shifted scores by up to 0.15 before it was found and fixed.
