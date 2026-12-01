# Demo runbook

How to run the AfroViewz live demo during the presentation, and what to do if something goes wrong. Plan for about six minutes.

## The day before (and again at the rehearsal)

1. On the presentation laptop, open **https://afroviewz.vercel.app** in Chrome or Edge. Wait for "Loading the detector" to finish. The model is now cached, so the app works even if the venue Wi-Fi drops.
2. Click through every step of the script below once on that laptop, on the venue network if possible.
3. Open the map page once, so the map style and the Uganda scan layer are cached too.
4. Check the laptop camera works in the browser (Live camera, Start camera, allow access). Keep a printed pothole photo, or the sample photo open on your phone, to point the camera at.
5. Charge the laptop and the iPhone. Have a phone hotspot ready as a second network.
6. Download the backup recording ([`docs/demo/afroviewz-demo.mp4`](demo/afroviewz-demo.mp4), about a minute of photo, dashcam video and map) to the laptop desktop, so it plays without the internet.

## The script

| Step | Do | Say |
|---|---|---|
| 1. Photo | Photo tab, **Try a sample photo**. Click it again for the next sample. | "This runs entirely in the browser. No photo leaves the device." Point at the boxes and the time in milliseconds. |
| 2. Sensitivity | Move the **Sensitivity** slider down and up. | "Lower finds more, with more false alarms. The default was chosen on the validation split." |
| 3. Video | Video tab, tick **Dashcam mode**, **Play the sample drive**. | "Dashcam mode only looks at the road strip, the shaded part is ignored. Each pothole is counted once, not once per frame." |
| 4. Live | Live camera tab, **Start camera**, point it at the printed pothole. **Stop** when done. | "This is what a phone on a dashboard would do, with GPS added to each detection." |
| 5. Map | Open the map from the top bar. Toggle the **Uganda street scan** layer, click a blue point. | "3,200 Ugandan street photos the model never saw. These are detections, not checked by hand yet." |
| 6. Export | On the map, click **GeoJSON** or **CSV**. | "This is the file a road authority would load into its own GIS." |

## If something goes wrong

| Problem | Do this |
|---|---|
| The page is slow to load or the Wi-Fi is down | The model is cached from the day before, so reload once. If it still fails, switch to the hotspot. |
| Live camera is blocked or black | Click the camera icon in the address bar and allow access, then Start camera again. If it still fails, skip to the map: steps 1 and 3 already show detection. |
| The app feels sluggish | Click **Switch to lite mode** under the sensitivity slider. It uses the processor only and is lighter. |
| "The last live session stopped unexpectedly" | That is the crash guard working: it has switched to lite mode. Carry on. |
| The site is unreachable on every network | Play the backup recording, then show the screenshots on the demo slides. |
| A question about a specific false alarm on the map | That is expected: the scan is model output, not checked. Use it to talk about domain shift and the labelling plan. |

## On the iPhone

Open **https://afroviewz.vercel.app** in Safari, tap Share, then **Add to Home Screen**. On iPhones the app starts in lite mode by default, which is the setting that stays stable for long live sessions. The Android app is at https://github.com/JBWandera/Capstone/releases/latest/download/AfroViewz.apk.
