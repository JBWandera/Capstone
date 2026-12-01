# 10. The Uganda street scan

The test results in [Evaluation](05-evaluation.md) come from South African dashcam frames and public photo datasets. To see how the app model behaves on Ugandan roads, it was run over 3,200 Ugandan street photos it never saw during training.

**These are model detections, not verified potholes.** Nobody has checked them box by box yet, so this page shows where the app would flag road damage, not how accurate it is.

## Method

* **Photos:** 3,200 street level photos from Mapillary (CC BY-SA 4.0), collected for the planned Uganda holdout set: 2,000 in Kampala and 300 each in Entebbe, Masaka, Mbale and Lira. Each keeps its Mapillary link, photographer and licence.
* **Model:** the app model (RF-DETR Nano, road band crop, fp16 ONNX), with a score threshold of 0.5, stricter than the app's default of 0.35, so the map shows the more confident hits.
* **Same rules as the app:** landscape frames are cut to the road band (35% to 75% of the height), portrait photos are used whole.
* **Script:** [`scripts/scan_uganda.py`](../scripts/scan_uganda.py). It writes `web/public/data/uganda-scan.geojson` (one point per photo with a detection), a small crop of the strongest detection per photo, and the contact sheets below.

## Results

| Area | Photos | Photos with a detection | Share | Detections |
|---|---|---|---|---|
| Kampala | 2,000 | 261 | 13.1% | 319 |
| Entebbe | 300 | 22 | 7.3% | 24 |
| Mbale | 300 | 23 | 7.7% | 23 |
| Lira | 300 | 15 | 5.0% | 15 |
| Masaka | 300 | 14 | 4.7% | 15 |
| **All** | **3,200** | **335** | **10.5%** | **396** |

The points are on the app's map as the blue "Uganda scan" layer. Tapping a point shows the crop, the score, the photographer credit and a link to the full photo on Mapillary.

## What a quick look shows

Highest scoring detections:

![Top scoring detections](figures/uganda_scan_top.jpg)

A random sample of flagged photos:

![Random flagged photos](figures/uganda_scan_random.jpg)

* Many hits are real road damage: potholes on tarmac, eroded murram, broken road edges and water filled holes.
* There are clear false alarms too: a patterned scarf held in front of the camera, a tree against the sky, solar street lights, drains and culverts, and very blurry frames.
* Kampala's higher share fits what you would expect from more photos of busy, worn urban roads, but it may also reflect different photographers and cameras. Without labels it cannot be read as "Kampala has more potholes".

This is the domain shift problem in practice: Ugandan scenes contain objects and road surfaces that the training data rarely shows.

## Next step

Label every flagged photo plus a random sample of photos the model did not flag. That gives real Ugandan precision and recall, and the labelled photos become fine-tuning data. See [Limitations and next steps](09-limitations.md).
