# AfroViewz

**Pothole detection that runs on a phone, and a map of where Uganda's roads are breaking.**

AfroViewz finds potholes in road photos, dashcam video and a live phone camera. The model runs on the device, inside the browser, so it works offline and no footage is uploaded. Each pothole is counted once, pinned to the map with GPS, and exported as GeoJSON or CSV for the engineers who plan repairs.

It began as my MSc Data Science and Analytics capstone at Uganda Christian University and was rebuilt end to end: new data from four sources, a leak free evaluation, nine training runs in three rounds, a web and Android app, a scan of 3,200 Ugandan street photos, and an automated stress test suite.

| | |
|---|---|
| **Try the app** | https://afroviewz.vercel.app (phones, tablets, laptops) |
| **Android app** | [AfroViewz.apk](https://github.com/JBWandera/Capstone/releases/latest/download/AfroViewz.apk) |
| **iPhone** | Open the app in Safari, tap Share, then Add to Home Screen |
| **Model** | [huggingface.co/JBWan94/afroviewz-pothole-detector](https://huggingface.co/JBWan94/afroviewz-pothole-detector) |
| **Documentation** | [docs/](docs/README.md) |
| **Original capstone** | [`archive/capstone-v1`](archive/capstone-v1) and the `v1-capstone` branch |

## Why this project

Road inspection in Uganda, as in many African countries, still depends on an engineer travelling to a road, finding damage by eye and marking it by hand. It is slow, costly and always behind the damage. Meanwhile government vehicles cover every part of the country every day, some already with dashcams. If those vehicles and ordinary phones could flag potholes as they drive, every routine trip would become a road survey, and the records would add up to a road condition database authorities could consult before planning repairs.

The people who would use it are the agencies that inspect, fund and repair roads: in Uganda the Ministry of Works and Transport (which took over UNRA's work in 2024), KCCA and the district road committees; in Kenya KeNHA, KURA, KeRRA, the Kenya Roads Board and the counties.

AfroViewz is the first working piece of that idea: a model small enough for a phone, an app that turns detections into geotagged records, and an honest measure of how well it works. See [Problem and goals](docs/01-problem-and-goals.md).

## Results (test split, 592 images, 846 potholes)

| Run | Model | Input | mAP50 (95% CI) | mAP50:95 | Precision | Recall | ms per image |
|---|---|---|---|---|---|---|---|
| E5 | RF-DETR Small, road band crop | 704 | **0.730** (0.689 to 0.778) | **0.413** | 0.755 | 0.701 | 12.4 |
| E5 | RF-DETR Medium, road band crop | 576 | 0.700 (0.653 to 0.747) | 0.387 | 0.709 | 0.695 | 8.6 |
| E4 | RF-DETR Small, road band crop | 512 | 0.694 (0.655 to 0.742) | 0.377 | 0.743 | 0.651 | 8.5 |
| E3 | RF-DETR Small | 704 | 0.667 (0.624 to 0.715) | 0.364 | 0.725 | 0.619 | 13.9 |
| E5 | RF-DETR Nano, road band crop (**app model**) | 384 | 0.643 (0.599 to 0.694) | 0.344 | 0.724 | 0.599 | 4.6 |
| E2 | RF-DETR Medium | 576 | 0.628 (0.584 to 0.679) | 0.334 | 0.700 | 0.602 | 9.7 |
| E1 | YOLO26 small (comparison only) | 640 | 0.600 (0.556 to 0.648) | 0.313 | 0.641 | 0.585 | 6.9 |
| E2 | RF-DETR Small | 512 | 0.578 (0.542 to 0.627) | 0.313 | 0.659 | 0.582 | 8.0 |
| E2 | RF-DETR Nano | 384 | 0.522 (0.476 to 0.575) | 0.273 | 0.664 | 0.511 | 5.5 |
| E0 | Original capstone model (RF-DETR Base, v1) | 560 | 0.350 (0.304 to 0.422) | | | | |

The app ships the **Nano** model (0.643 mAP50): it is fast enough for live video on a phone. On devices without WebGPU it uses an INT8 version (mAP50 0.623, 36 MB, 2.1 times faster on a processor). Precision and recall at the threshold chosen on the validation split; speed on an NVIDIA L4. Full detail, per source and per pothole size, in [Evaluation](docs/05-evaluation.md).

**Where it started.** The original capstone model scores 0.350 on the same test split, and 0.09 on dashcam frames. Its reported 0.95 came from a test set that overlapped its own training data. That gap is why the dataset and evaluation were rebuilt.

**What moved the numbers.** The exploratory analysis found that 98% of dashcam potholes are under 32 px at the model's input. Cropping dashcam frames to the band of road between 35% and 75% of the image height (the "road band crop") lifted dashcam mAP50 from 0.46 to 0.66 at no cost in speed. See [EDA](docs/03-eda.md) and [Modelling](docs/04-modelling.md).

## The Uganda street scan

The app model was run over 3,200 Ugandan street photos from Mapillary that it never saw in training: Kampala, Entebbe, Masaka, Mbale and Lira. It flagged 335 of them. These are **model detections, not checked by hand**: many are real potholes and broken road edges, and some are clear false alarms such as street lights and drains. They are on the app's map as the blue layer. See [The Uganda street scan](docs/10-uganda-scan.md).

## The app

* **Photo, video and live camera** modes, with a sensitivity slider and a dashcam mode that only looks at the road band.
* **On the device:** ONNX Runtime Web in a Web Worker. WebGPU with the fp16 model where available, INT8 on the processor otherwise. iPhones start in lite mode (processor only), which stays stable in long live sessions.
* **Tracking:** each pothole is counted once across frames.
* **Map and exports:** reports are kept on the device (IndexedDB) and export as GeoJSON or CSV.
* **Tested:** a Playwright suite runs photo, video, a three minute live camera soak, a restart and the map on an iPhone 15 Plus profile, a throttled Android tablet and a laptop. See [Testing](docs/08-testing.md).

Architecture and design choices: [The app](docs/06-app.md). Running the demo: [Demo runbook](docs/demo-runbook.md).

## Documentation

| Page | What it covers |
|---|---|
| [1. Problem and goals](docs/01-problem-and-goals.md) | Why potholes, who uses the output, what "done" meant |
| [2. Data](docs/02-data.md) | Four sources, cleaning, duplicate removal, the frozen leak free split |
| [3. Exploratory data analysis](docs/03-eda.md) | Pothole size, position, shape, image quality, and the decisions they drove |
| [4. Modelling](docs/04-modelling.md) | RF-DETR and the YOLO baseline, the three experiment rounds |
| [5. Evaluation](docs/05-evaluation.md) | Results with confidence intervals, per source and size, error analysis |
| [6. The app](docs/06-app.md) | Architecture, the browser model contract, WebGPU, INT8, map and reports |
| [7. Deployment and MLOps](docs/07-deployment.md) | Training on Modal from GitHub Actions, Hugging Face, Vercel, Android releases |
| [8. Testing](docs/08-testing.md) | Unit tests, browser parity checks, the stress suite and its latest report |
| [9. Limitations and next steps](docs/09-limitations.md) | What the results do not show yet, and what comes next |
| [10. The Uganda street scan](docs/10-uganda-scan.md) | 3,200 Ugandan photos through the app model |
| [11. Hosting on your own server](docs/11-self-hosting.md) | A second copy on a VPS, deployed from GitHub |

## The data science workflow

Each stage is a notebook that runs on Google Colab's free tier.

| # | Notebook | Stage | Open |
|---|---|---|---|
| 01 | Data acquisition | Collect and convert every source | [Colab](https://colab.research.google.com/github/JBWandera/Capstone/blob/main/notebooks/01_data_acquisition.ipynb) |
| 02 | Cleaning, de-duplication, split | Data preparation | [Colab](https://colab.research.google.com/github/JBWandera/Capstone/blob/main/notebooks/02_data_cleaning_and_split.ipynb) |
| 03 | Exploratory data analysis | Data understanding | [Colab](https://colab.research.google.com/github/JBWandera/Capstone/blob/main/notebooks/03_eda.ipynb) |
| 04 | Uganda holdout labelling | Test set construction | [Colab](https://colab.research.google.com/github/JBWandera/Capstone/blob/main/notebooks/04_uganda_holdout.ipynb) |
| 05 | Baselines (v1 model, YOLO26) | Modelling | [Colab](https://colab.research.google.com/github/JBWandera/Capstone/blob/main/notebooks/05_baselines.ipynb) |
| 06 | Training RF-DETR (resumable) | Modelling | [Colab](https://colab.research.google.com/github/JBWandera/Capstone/blob/main/notebooks/06_train_rfdetr.ipynb) |
| 07 | Evaluation and error analysis | Evaluation | [Colab](https://colab.research.google.com/github/JBWandera/Capstone/blob/main/notebooks/07_evaluation.ipynb) |
| 08 | Export to ONNX, fp16 and INT8 | Deployment | [`scripts/`](scripts) and [`src/afroviewz/infer`](src/afroviewz/infer) |

## Data sources

| Source | Region | Use | Licence |
|---|---|---|---|
| [Road Pothole Images](https://scholar.sun.ac.za/handle/10019.1/97191), Stellenbosch University | South Africa | train, valid, test | CC0 1.0 |
| [pothole-detection-6vpbs](https://universe.roboflow.com/project-etnb9/pothole-detection-6vpbs) (Roboflow Universe) | Mixed | train, valid, test | CC BY 4.0 |
| [potholes-detection-jbnou](https://universe.roboflow.com/muhammadmoin-arxtl/potholes-detection-jbnou) (original capstone data) | Mixed | train, valid, test | CC BY 4.0 |
| [Mapillary](https://www.mapillary.com) street photos | Uganda | Uganda scan only, never trained on | CC BY-SA 4.0, credited per photo |

The split (`afroviewz-v1`): train 4,766 images (6,689 potholes, 1,873 pothole free), valid 534 (907, 160), test 592 (846, 237). Near duplicates are kept inside one split. The exact split is frozen in `configs/manifests/afroviewz-v1_frozen_splits.csv`.

## Repository layout

```
configs/            data sources and training settings
src/afroviewz/      the Python package: data, training, evaluation, ONNX inference
notebooks/          the data science workflow, one notebook per stage
modal_app/          GPU training on Modal, launched from GitHub Actions (ops/queue.yaml)
scripts/            export, evaluation and the Uganda scan
web/                the app: Next.js static site, ONNX Runtime Web, MapLibre, Capacitor (Android)
tests/              unit tests (pytest) and the browser stress suite (tests/e2e)
docs/               documentation and figures
archive/capstone-v1 the original capstone notebook, README and proposal
```

## Running it yourself

```bash
pip install -e ".[dev]"
pytest                                   # unit tests

cd web && npm ci && npm run build        # the app, as a static site in web/out

pip install playwright && playwright install chromium webkit
python tests/e2e/stress.py --url https://afroviewz.vercel.app   # the stress suite
```

Everything runs on free tiers: Colab, Modal's monthly credit, Hugging Face, Vercel and GitHub Actions. No keys are stored in the code or the notebooks; they live in GitHub and Modal secrets.

## What comes next

This capstone is the first step. My MSc research at Uganda Christian University continues it into edge computing: how far a vision model can be compressed to run on cheap devices, and whether it still holds up under domain shift, when the roads, cameras and light change. Next on the product side: label the Ugandan photos for a real Ugandan accuracy figure, fine-tune on them, a shared map that merges reports from many phones, and a pilot with a road authority or fleet. See [Limitations and next steps](docs/09-limitations.md).

## Licence

Code: Apache 2.0. Datasets keep their own licences (see above).

## Author

Jude Bwire Wandera, MSc Data Science and Analytics, Uganda Christian University
