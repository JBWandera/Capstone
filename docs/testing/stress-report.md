# AfroViewz stress test report

Run 2026-12-01 13:47 UTC against https://afroviewz.vercel.app, live soak 180 s per profile.

**54 of 54 checks passed.** Not run: iphone video (see docs/08-testing.md).

| Profile | Detector load | Photo (median) | Video potholes | Live detections per s | Live potholes | JS heap early, end |
|---|---|---|---|---|---|---|
| iphone | 14.2 s | 1014 ms | not run | 1.0 | 110 | n/a (WebKit does not report it) |
| tablet | 10.6 s | 1216 ms | 22 | 0.8 | 93 | 15.1 MB, 8.2 MB |
| desktop | 7.1 s | 673 ms | 31 | 1.1 | 130 | 12.9 MB, 10.9 MB |

Times come from the test machine (2 processor cores, no graphics chip), so they are slower than a phone with WebGPU.

## iphone

| Check | Result | Detail |
|---|---|---|
| detector loads | pass | 14.2 s, Running on the processor (WebAssembly), lite mode |
| photo photo1.jpg | pass | 2 found, reference 2 (borderline score present), 1114 ms |
| photo photo2.jpg | pass | 1 found, reference 1 (borderline score present), 1049 ms |
| photo photo3.jpg | pass | 1 found, reference 1, 1014 ms |
| photo photo4.jpg | pass | 1 found, reference 1, 867 ms |
| photo photo5.jpg | pass | 0 found, reference 0, 1006 ms |
| photo photo6.jpg | pass | 5 found, reference 5, 911 ms |
| live soak no crash | pass | 180 s without a reload or error |
| live counts potholes | pass | 110 potholes counted, about 1.0 detections a second |
| live saves reports with GPS | pass | 110 saved, 110 with location |
| start, stop and switch modes | pass | 5 live start and stop cycles, 12 quick mode switches, live still works |
| map lists saved potholes | pass | 119 reports on this device, 119 with location |
| map draws | pass | map canvas rendered |
| GeoJSON export | pass | 119 features |
| CSV export | pass | 119 rows |
| no page errors | pass | none |
| video scenario | not run | skipped for this profile, see the testing notes |

## tablet

| Check | Result | Detail |
|---|---|---|
| detector loads | pass | 10.6 s, Running on the processor (WebAssembly) |
| photo photo1.jpg | pass | 2 found, reference 2 (borderline score present), 1451 ms |
| photo photo2.jpg | pass | 1 found, reference 1 (borderline score present), 1069 ms |
| photo photo3.jpg | pass | 1 found, reference 1, 1315 ms |
| photo photo4.jpg | pass | 1 found, reference 1, 1062 ms |
| photo photo5.jpg | pass | 0 found, reference 0, 1025 ms |
| photo photo6.jpg | pass | 5 found, reference 5, 1216 ms |
| video scanned | pass | 22 unique potholes counted over the 12 s drive |
| video stays smooth | pass | 34 main thread tasks over 50 ms, longest 162 ms |
| live soak no crash | pass | 180 s without a reload or error |
| live counts potholes | pass | 93 potholes counted, about 0.8 detections a second |
| live memory stable | pass | JS heap 15 MB early, 8 MB at the end |
| live saves reports with GPS | pass | 93 saved, 93 with location |
| start, stop and switch modes | pass | 5 live start and stop cycles, 12 quick mode switches, live still works |
| map lists saved potholes | pass | 120 reports on this device, 120 with location |
| map draws | pass | map canvas rendered |
| GeoJSON export | pass | 120 features |
| CSV export | pass | 120 rows |
| no page errors | pass | none |

## desktop

| Check | Result | Detail |
|---|---|---|
| detector loads | pass | 7.1 s, Running on the processor (WebAssembly) |
| photo photo1.jpg | pass | 2 found, reference 2 (borderline score present), 1241 ms |
| photo photo2.jpg | pass | 1 found, reference 1 (borderline score present), 673 ms |
| photo photo3.jpg | pass | 1 found, reference 1, 593 ms |
| photo photo4.jpg | pass | 1 found, reference 1, 665 ms |
| photo photo5.jpg | pass | 0 found, reference 0, 682 ms |
| photo photo6.jpg | pass | 5 found, reference 5, 591 ms |
| video scanned | pass | 31 unique potholes counted over the 12 s drive |
| video stays smooth | pass | 0 main thread tasks over 50 ms, longest 0 ms |
| live soak no crash | pass | 180 s without a reload or error |
| live counts potholes | pass | 130 potholes counted, about 1.1 detections a second |
| live memory stable | pass | JS heap 13 MB early, 11 MB at the end |
| live saves reports with GPS | pass | 130 saved, 130 with location |
| start, stop and switch modes | pass | 5 live start and stop cycles, 12 quick mode switches, live still works |
| map lists saved potholes | pass | 141 reports on this device, 141 with location |
| map draws | pass | map canvas rendered |
| GeoJSON export | pass | 141 features |
| CSV export | pass | 141 rows |
| no page errors | pass | none |
