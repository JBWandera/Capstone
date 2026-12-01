# 4. Modelling

Notebooks: [`05_baselines`](../notebooks/05_baselines.ipynb), [`06_train_rfdetr`](../notebooks/06_train_rfdetr.ipynb). Code: `src/afroviewz/train/`, `modal_app/train_modal.py`. Settings: `configs/experiments.yaml`.

## 4.1 Model choice

**RF-DETR** (Roboflow, Apache 2.0; ICLR 2026) is a real time detection transformer with a DINOv2 backbone. Two properties suit this project:

* It needs **no non-maximum suppression**: each of its 300 queries predicts one object, so the output is the same on a server, in the browser and on a phone, with no tuned post-processing step to port.
* It comes in sizes from Nano to Large with the same interface, so speed and accuracy can be traded without changing code.

**YOLO26 small** is trained as a baseline only. Its AGPL licence would force the whole app to be open sourced under AGPL, so it is never shipped.

## 4.2 Training setup

All RF-DETR runs share: AdamW, learning rate 1e-4 (backbone 1.5e-4), cosine schedule with 1 warm-up epoch, effective batch size 16, exponential moving average of weights, at most 25 epochs with **early stopping on validation mAP** (patience 6), seed 42. The best checkpoint by validation mAP is kept. The test split is only touched by notebook 07.

Training ran on Modal (NVIDIA L4) through GitHub Actions (section 7), about 20 to 50 minutes a run. Every run publishes its metrics, checkpoints and test predictions to a Hugging Face model repo, so evaluation never needs a GPU.

## 4.3 The experiments

Changes were made one at a time, so every gain can be attributed.

| Round | Run | Model | Input | Change |
|---|---|---|---|---|
| 0 | E0 | RF-DETR Base | 560 | The original capstone checkpoint, scored on the new split |
| 1 | E1 | YOLO26 small | 640 | Baseline |
| 1 | E2 | RF-DETR Nano, Small, Medium | 384, 512, 576 | Size comparison on the new data |
| 2 | E3 | RF-DETR Small | **704** | Higher input resolution only |
| 2 | E4 | RF-DETR Small | 512 | **Road band crop** only |
| 3 | E5 | RF-DETR Small | 704 | Crop and resolution together |
| 3 | E5 | RF-DETR Medium | 576 | Crop on a bigger model |
| 3 | E5 | RF-DETR Nano | 384 | Crop on the phone sized model |

The road band crop is applied to dashcam frames only (`src/afroviewz/data/roi.py`), in training and at inference, and scored against the original full frame labels: a crop that loses a pothole is counted as a miss. Building the cropped dataset lost no boxes.

## 4.4 From checkpoint to the app

The chosen app model (E5 Nano with the crop) is exported to ONNX and checked against PyTorch on 40 test images: identical pothole counts and scores. Two lighter versions are made for devices:

* **fp16 weights** (59 MB): weights stored at half precision and cast back inside the graph, so results match the full model (top score difference under 0.002). Used on devices with WebGPU.
* **INT8** (36 MB): static quantisation calibrated on 128 training images. 2.1 times faster on one processor core (193 ms against 414 ms), test mAP50 0.623 against 0.643. Used on devices without a usable graphics chip.

Both are published at https://huggingface.co/JBWan94/afroviewz-pothole-detector.
