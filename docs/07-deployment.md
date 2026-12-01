# 7. Deployment and MLOps

Everything runs on free tiers. Nothing needs a personal computer to be on.

```mermaid
flowchart LR
  Dev[Push to GitHub] --> GA1[Actions: Tests<br/>pytest]
  Dev -->|ops/queue.yaml changed| GA2[Actions: Launch training]
  GA2 --> Modal[Modal GPU<br/>L4, A10 or T4]
  Modal --> HFruns[(Hugging Face<br/>private runs repo)]
  HFruns --> NB7[Notebook 07<br/>evaluation, any laptop or Colab]
  Dev -->|web/ changed on main| Vercel[Vercel<br/>build and host the app]
  Dev -->|web/ changed| GA3[Actions: Android APK]
  GA3 --> Rel[GitHub release<br/>AfroViewz.apk]
  HFpub[(Hugging Face<br/>public model repo)] --> Vercel
  HFpub --> GA3
```

## 7.1 Training

* Experiments are declared in `configs/experiments.yaml`.
* To start runs, list them in `ops/queue.yaml` and push. The `Launch training` workflow deploys `modal_app/train_modal.py` and starts one Modal job per entry.
* Each job downloads the dataset from the private Hugging Face dataset repo, trains with early stopping, evaluates on validation and test, and publishes metrics, checkpoints and predictions to the private `JBWan94/afroviewz-runs` repo every 10 minutes and at the end. A preempted job resumes from its last checkpoint.
* Cost: about 7 GPU hours for all nine runs, inside Modal's free monthly credit.

The same notebooks also run on Google Colab's free GPU for anyone without Modal (`06_train_rfdetr`).

## 7.2 The model for the app

The chosen checkpoint is exported to ONNX on a CPU, converted to fp16 weights (`scripts/onnx_fp16_weights.py`) and INT8 (rfdetr's static quantiser), checked against PyTorch, and published to the public `JBWan94/afroviewz-pothole-detector` repo. The app downloads both files at build time (`web/scripts/prepare-assets.mjs`) and serves them from its own domain, so users never depend on Hugging Face being up.

## 7.3 The web app

Vercel builds `web/` on every push to `main` and serves the static export from its edge network. `web/vercel.json` sets:

* `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless`, so Chrome can run WebAssembly on several threads;
* long cache lifetimes for the model and runtime files.

## 7.4 The Android app

The `Android APK` workflow builds the static export, wraps it with Capacitor, builds a debug APK with Gradle and, on `main`, replaces the `android` release, so this link always gives the newest build:

https://github.com/JBWandera/Capstone/releases/latest/download/AfroViewz.apk

## 7.5 Secrets

Keys live only as GitHub repository secrets (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`) and a Modal secret (`huggingface`). None is in the code or the notebooks. The app and the Android build need none.
