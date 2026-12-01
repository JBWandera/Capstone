# 1. Problem and goals

## The problem

Potholes damage vehicles, slow traffic and cause crashes, and on many Ugandan roads they form faster than they are recorded. Road condition surveys are usually done by people on foot or in slow vehicles, so the picture a maintenance team works from is patchy and quickly out of date.

A phone mounted on a dashboard already sees the road. If it can recognise potholes on its own, every ordinary trip becomes a survey: each pothole is logged with its position, a photo and a confidence score, ready to export.

## Who uses the output

* **Road maintenance teams and municipal engineers** (for example KCCA in Kampala, or district engineers): a map and a GeoJSON or CSV file of detected potholes, to plan repairs.
* **Drivers, boda boda operators and fleet managers**: a live warning and a record of the roads they use.
* **Researchers**: a reproducible pipeline and an open model.

## What the original capstone delivered

The first version (archived in `archive/capstone-v1`) trained one RF-DETR Base model on one public Roboflow dataset, inside one notebook. It reported good numbers on that dataset's own split. Three gaps mattered:

1. **One data source.** Close-up phone photos only, with no dashcam view and no African roads.
2. **No independent test.** The test photos came from the same dataset, and as section 5 shows, 34 of its 36 test photos in our new split had been in its training or validation data.
3. **No product.** No app, no deployment, no way to use the model on a road.

## Goals of the rebuild

| Goal | How it was met |
|---|---|
| A meticulous, documented data science workflow | Seven notebooks, one per stage, backed by a tested Python package (`src/afroviewz`) and these docs |
| Better data | Four sources including South African dashcam footage and 3,200 Ugandan street photos, cleaned and de-duplicated |
| Honest evaluation | A frozen, leak free split; COCO mAP with bootstrap intervals; results per source and per pothole size |
| Better models | 9 trained runs across 3 rounds, best test mAP50 0.730 against 0.350 for the original model on the same images |
| A working product | A web app (photo, video, live camera, map), installable on phones, an Android app, all running the model on the device |
| Reliability for the demo | An automated stress suite on the iPhone engine, a slowed down tablet and a desktop |

Budget: free tiers only (Google Colab, Modal's monthly credit, Hugging Face, Vercel Hobby, GitHub Actions).
