# 8. Testing

Three layers of tests, from the Python package up to the live site on three kinds of device.

## 8.1 Unit tests

`pytest` covers the data pipeline (format conversion, duplicate detection, the grouped split, the frozen manifest) and the evaluation code (COCO mAP, bootstrap confidence intervals). They run on every push through the `Tests` GitHub Actions workflow. Latest run: 13 passed.

## 8.2 Browser parity

The app must give the same answer as the Python evaluation, or the reported mAP would not describe the app. Two checks:

* **Same detections.** Six test photos have reference scores from the Python ONNX wrapper, for both the fp16 and the INT8 model (`tests/e2e/assets/reference.json`). The stress suite runs each photo through the live app and requires the same number of potholes above the threshold. Photos with a score within 0.06 of the threshold are flagged as borderline in the report.
* **Same preprocessing.** The browser resizes with a plain bilinear filter, without antialiasing, to match the ONNX export. An antialiased resize shifted scores by up to 0.15, which is why this matters.
* **Readback size.** Live video is read at 960 px on the long side to save memory. On the test split this costs almost nothing: mAP50 0.643 at full size, 0.644 at 1,280 px, 0.638 at 960 px.

## 8.3 The stress suite

[`tests/e2e/stress.py`](../tests/e2e/stress.py) drives the deployed site with Playwright on three profiles:

| Profile | Browser | What it stands for |
|---|---|---|
| iphone | WebKit, iPhone 15 Plus screen and touch | An iPhone in Safari (lite mode, the default on iPhones) |
| tablet | Chromium, Galaxy Tab S4, processor slowed 4 times | A mid range Android tablet, the device that lagged before |
| desktop | Chromium, 1366 x 900 | The presentation laptop |

Each profile runs five scenarios:

1. **Photo:** the six parity photos, with timing.
2. **Video:** a 12 s dashcam clip from the test split, in dashcam mode, checking it is scanned and the page stays responsive.
3. **Live soak:** three minutes of continuous live camera. The camera is replaced by the same dashcam drive, looping, with GPS set to Kampala. Checks: no crash or reload, potholes counted, reports saved with location, JavaScript memory stable.
4. **Restart:** five live start and stop cycles and twelve quick mode switches, then live must still work.
5. **Map:** every saved report is listed and drawn, and the GeoJSON and CSV exports contain them all.

Any page error fails the run. A failing scenario saves a screenshot and the others still run.

```bash
python tests/e2e/stress.py --url https://afroviewz.vercel.app --skip iphone:video
```

## 8.4 Latest results

Run on 1 December 2026 against the live site: **54 of 54 checks passed**, with the iPhone video scenario not run (see below). Full report: [testing/stress-report.md](testing/stress-report.md).

| Profile | Detector load | Photo (median) | Live detections per s | Live potholes in 3 min | JS memory early, end |
|---|---|---|---|---|---|
| iphone | 14.2 s | 1.0 s | 1.0 | 110 | not reported by WebKit |
| tablet | 10.6 s | 1.2 s | 0.8 | 93 | 15 MB, 8 MB |
| desktop | 7.1 s | 0.7 s | 1.1 | 130 | 13 MB, 11 MB |

The test machine has two processor cores and no graphics chip, so these times are a floor, not what a phone with WebGPU sees. Live pothole counts include the looping clip passing the same potholes again.

## 8.5 Bugs these tests found

* **iPhone live mode reset after a few seconds.** Safari's WebGPU path crashed the page during long live sessions. Fixed by running detection in a Web Worker, capping it at about 8 frames a second, reading frames at 960 px, and making lite mode (INT8 on the processor) the iPhone default. A crash flag switches to lite mode automatically if a live session ever ends unexpectedly.
* **Android tablet lag.** Detection on the main thread blocked the page. Fixed by the worker, the INT8 model (2.1 times faster on a processor) and an adaptive video speed so slow devices still check every stretch of road.
* **Blank map.** The map library's worker failed to load from the static site. Fixed by shipping the worker file and pointing MapLibre at it.
* **Live start reported as a refused permission** when the browser refused to start the preview. The preview now autoplays muted instead, and the real error is logged.
* **Thumbnails misaligned with boxes, and the pothole count reset when seeking.** Fixed by taking the thumbnail from the exact frame that was analysed, and by clearing only the tracks on seek.

## 8.6 What these tests cannot show

* **iPhone video mode.** The Linux build of WebKit used for testing cannot reliably decode video files, so this scenario is skipped for the iPhone profile. Video mode is tested on the other two profiles, and must be checked by hand on a real iPhone.
* **Real Safari and real phones.** Playwright's WebKit is close to Safari but is not Safari on iOS, and the tablet profile is a slowed down laptop processor. Before the presentation, the demo runbook has a hand check on the iPhone.
* **A real camera and GPS.** Both are simulated.
