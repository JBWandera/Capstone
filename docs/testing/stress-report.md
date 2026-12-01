# AfroViewz stress test report

Run 2026-12-01 11:59 UTC against http://localhost:4173, live soak 180 s per profile.

**48 of 54 checks passed.**

| Profile | Detector load | Photo (median) | Video potholes | Live detections per s | Live potholes | JS heap early, end |
|---|---|---|---|---|---|---|
| iphone | 11.9 s | 989 ms | None | 0.9 | 0 | n/a (WebKit does not report it) |
| tablet | 8.0 s | 1261 ms | 1 | 0.8 | 78 | 16.1 MB, 13.4 MB |
| desktop | 6.2 s | 568 ms | 7 | 1.2 | 129 | 16.8 MB, 11.8 MB |

Times come from the test machine (2 processor cores, no graphics chip), so they are slower than a phone with WebGPU.

## iphone

| Check | Result | Detail |
|---|---|---|
| detector loads | pass | 11.9 s, Running on the processor (WebAssembly), lite mode |
| photo photo1.jpg | pass | 2 found, reference 2 (borderline score present), 989 ms |
| photo photo2.jpg | pass | 1 found, reference 1 (borderline score present), 911 ms |
| photo photo3.jpg | pass | 1 found, reference 1, 928 ms |
| photo photo4.jpg | pass | 1 found, reference 1, 1094 ms |
| photo photo5.jpg | pass | 0 found, reference 0, 1031 ms |
| photo photo6.jpg | pass | 5 found, reference 5, 892 ms |
| video scenario | **FAIL** | error: Page.evaluate: NotSupportedError: The operation is not supported. |
| live soak no crash | pass | 180 s without a reload or error |
| live counts potholes | **FAIL** | 0 potholes counted, about 0.9 detections a second |
| live saves reports with GPS | **FAIL** | 0 saved, 0 with location |
| restart scenario | **FAIL** | error: Page.wait_for_selector: Timeout 30000ms exceeded.
Call log:
  - waiting for locator("button:has-text('Stop')") to be visible
 |
| map lists saved potholes | **FAIL** | 0 reports on this device, 0 with location |
| map draws | pass | map canvas rendered |
| map scenario | **FAIL** | error: Page.click: Timeout 30000ms exceeded.
Call log:
  - waiting for locator("button:has-text('GeoJSON')")
    - locator resolved to <button disabled class="px-3 py-1.5 rounded-md border border-line hover: |
| no page errors | pass | none |

## tablet

| Check | Result | Detail |
|---|---|---|
| detector loads | pass | 8.0 s, Running on the processor (WebAssembly) |
| photo photo1.jpg | pass | 2 found, reference 2 (borderline score present), 1713 ms |
| photo photo2.jpg | pass | 1 found, reference 1 (borderline score present), 1203 ms |
| photo photo3.jpg | pass | 1 found, reference 1, 1327 ms |
| photo photo4.jpg | pass | 1 found, reference 1, 1261 ms |
| photo photo5.jpg | pass | 0 found, reference 0, 1230 ms |
| photo photo6.jpg | pass | 5 found, reference 5, 1122 ms |
| video scanned | pass | 1 unique potholes counted over the 12 s drive |
| video stays smooth | pass | 7 main thread tasks over 50 ms, longest 109 ms |
| live soak no crash | pass | 180 s without a reload or error |
| live counts potholes | pass | 78 potholes counted, about 0.8 detections a second |
| live memory stable | pass | JS heap 16 MB early, 13 MB at the end |
| live saves reports with GPS | pass | 78 saved, 78 with location |
| start, stop and switch modes | pass | 5 live start and stop cycles, 12 quick mode switches, live still works |
| map lists saved potholes | pass | 101 reports on this device, 101 with location |
| map draws | pass | map canvas rendered |
| GeoJSON export | pass | 101 features |
| CSV export | pass | 101 rows |
| no page errors | pass | none |

## desktop

| Check | Result | Detail |
|---|---|---|
| detector loads | pass | 6.2 s, Running on the processor (WebAssembly) |
| photo photo1.jpg | pass | 2 found, reference 2 (borderline score present), 1351 ms |
| photo photo2.jpg | pass | 1 found, reference 1 (borderline score present), 541 ms |
| photo photo3.jpg | pass | 1 found, reference 1, 620 ms |
| photo photo4.jpg | pass | 1 found, reference 1, 540 ms |
| photo photo5.jpg | pass | 0 found, reference 0, 568 ms |
| photo photo6.jpg | pass | 5 found, reference 5, 562 ms |
| video scanned | pass | 7 unique potholes counted over the 12 s drive |
| video stays smooth | pass | 0 main thread tasks over 50 ms, longest 0 ms |
| live soak no crash | pass | 180 s without a reload or error |
| live counts potholes | pass | 129 potholes counted, about 1.2 detections a second |
| live memory stable | pass | JS heap 17 MB early, 12 MB at the end |
| live saves reports with GPS | pass | 129 saved, 129 with location |
| start, stop and switch modes | pass | 5 live start and stop cycles, 12 quick mode switches, live still works |
| map lists saved potholes | pass | 140 reports on this device, 140 with location |
| map draws | pass | map canvas rendered |
| GeoJSON export | pass | 140 features |
| CSV export | pass | 140 rows |
| no page errors | pass | none |
