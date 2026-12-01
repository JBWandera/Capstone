# 6. The app

Code: [`web/`](../web). Live: https://afroviewz.vercel.app

## 6.1 What it does

| Mode | What happens |
|---|---|
| **Photo** | Pick or drop a road photo, or tap *Try a sample photo*. Potholes are boxed with a confidence score. Download the marked-up image or save the potholes to the map; photos without GPS (iPhone strips it in the browser) can be saved with the phone's current location. |
| **Video** | Pick a dashcam or phone clip, or tap *Play the sample drive*. Each pothole is tracked across frames and counted once, with a thumbnail that jumps to its moment. On slow devices the video slows down so the model still checks about 4 frames for every second of road. |
| **Live camera** | The phone's rear camera, about 8 detections a second at most. Each new pothole vibrates the phone (Android) and is saved with its GPS position. |
| **Map** | Your saved potholes (amber), and the Uganda street scan (blue): model detections on 3,200 Mapillary photos, not checked by hand. Export as GeoJSON or CSV. |
| **How it works** | The data science story and results, for anyone using the app. |

**Dashcam mode** (video and live, on by default) sends only the road band, 35% to 75% of the frame height, to the model: the same crop the model was trained with. The rest of the frame is shaded so the user sees what the model looks at.

## 6.2 Architecture

```mermaid
flowchart LR
  subgraph Phone or laptop browser
    UI[Next.js pages<br/>photo, video, live, map] -->|frame pixels, 960 px max| W[Web Worker]
    W -->|boxes, scores| UI
    W --> ORT[onnxruntime-web<br/>WebGPU or WebAssembly]
    ORT --> M1[(fp16 model, 59 MB<br/>graphics chip)]
    ORT --> M2[(INT8 model, 36 MB<br/>processor)]
    UI --> DB[(IndexedDB<br/>reports)]
    UI --> SW[Service worker<br/>offline shell]
  end
  V[Vercel static hosting] --> UI
  HF[Hugging Face<br/>public model repo] -->|at build time| V
  T[OpenFreeMap tiles] --> UI
```

There is no server: the app is a static export, the model runs on the device, and nothing a user records leaves it unless they export it. That makes it free to host, private by design, and usable offline once loaded.

## 6.3 The model contract

`web/src/lib/detector.worker.ts` reproduces `src/afroviewz/infer/onnx_rfdetr.py` exactly:

1. Resize the frame to 384 x 384 with plain bilinear interpolation (no antialiasing, pixel centres aligned as in PyTorch). The resize is written by hand rather than left to the browser's canvas, whose filtering differs between browsers.
2. Scale to 0..1, normalise with the ImageNet mean and standard deviation, lay out as `[1, 3, 384, 384]`.
3. Run the model: `dets` (300 boxes as centre x, centre y, width, height fractions) and `labels` (300 x 2 logits).
4. Score each query by the sigmoid of its best logit, keep scores at or above the threshold (0.35 by default, adjustable with the Sensitivity slider), map boxes back to pixels. No NMS.

## 6.4 Choosing how to run

| Device | Path | Why |
|---|---|---|
| Has a working WebGPU adapter (most recent Chrome on Android and desktop) | fp16 model on the graphics chip | Fastest |
| No WebGPU (older phones, many tablets) | INT8 model on the processor, multithreaded where the page is cross-origin isolated | 2.1 times faster than the full model on a processor |
| iPhone and iPad | INT8 on the processor (lite mode) by default | A live session on Safari's WebGPU crashed the page; the processor path is steady. One tap switches to the graphics chip. |
| Any device after a crash during live mode | Lite mode, switched on automatically at the next start, with a notice | Recovers without the user doing anything |

## 6.5 Keeping it smooth

* **All model work runs in a Web Worker**, so the camera preview, video and buttons never wait for the model. The stress suite measured zero main thread stalls over 200 ms during video detection, even with the processor slowed four times.
* **Frames are read at 960 px at most** (test mAP50 0.638 against 0.643 at full size), keeping memory use flat during long live sessions.
* **Live detection is capped at about 8 a second**, saving battery and heat.
* **Tracking:** an IoU tracker links detections across frames, so a pothole seen in ten frames counts once. Confident detections (score 0.6 or more) count at once, so slow devices that see a pothole only once or twice still count it.

## 6.6 Reports and the map

Reports are stored in the browser's IndexedDB: time, latitude, longitude, GPS accuracy, score, source (photo, video or live) and a small cropped picture. They export as GeoJSON (for QGIS or any GIS tool) or CSV. The map uses MapLibre with free OpenFreeMap tiles.

The Uganda street scan layer (`web/public/data/uganda-scan.geojson`) is built by `scripts/scan_uganda.py`. Each point links to its Mapillary photo and credits the photographer (CC BY-SA 4.0).

## 6.7 Installing

* **Any phone:** open https://afroviewz.vercel.app, then *Add to Home Screen* (Safari on iPhone: Share, Add to Home Screen; Chrome on Android: menu, Install app).
* **Android app:** https://github.com/JBWandera/Capstone/releases/latest/download/AfroViewz.apk. It is the same app wrapped with Capacitor, with the model inside, so it works with no network at all.

## 6.8 Stack

Next.js 16 (static export), React 19, TypeScript, Tailwind CSS 4, onnxruntime-web 1.31, MapLibre GL 6, Capacitor 8 for Android.
