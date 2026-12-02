# AfroViewz documentation

AfroViewz finds potholes in road photos, dashcam video and a live phone camera, on the device, and puts them on a map that can be exported for road maintenance teams. It began as an MSc data science capstone and was rebuilt end to end: new data, a leak free evaluation, three rounds of experiments, a web app that runs the model in the browser, an Android app, and an automated test suite.

| Page | What it covers |
|---|---|
| [1. Problem and goals](01-problem-and-goals.md) | Why potholes, who uses the output, what "done" meant |
| [2. Data: acquisition, cleaning and splitting](02-data.md) | Four sources, format unification, duplicate removal, the frozen leak free split |
| [3. Exploratory data analysis](03-eda.md) | Pothole size, position, shape, image quality, the Ugandan photos, and the decisions they drove |
| [4. Modelling](04-modelling.md) | RF-DETR and the YOLO baseline, training setup, the three experiment rounds |
| [5. Evaluation](05-evaluation.md) | Test results with confidence intervals, per source and per size, the original model, error analysis |
| [6. The app](06-app.md) | Architecture, the browser model contract, WebGPU, INT8, the worker, map and reports |
| [7. Deployment and MLOps](07-deployment.md) | Training on Modal from GitHub Actions, Hugging Face, Vercel, Android releases |
| [8. Testing](08-testing.md) | Unit tests, browser parity checks, the stress suite and its latest report |
| [9. Limitations and next steps](09-limitations.md) | What the results do not show yet, and what comes next |
| [10. The Uganda street scan](10-uganda-scan.md) | The app model run over 3,200 Ugandan street photos, mapped, with honest caveats |
| [11. Hosting on your own server](11-self-hosting.md) | Running a second copy on a VPS with nginx or Docker and Caddy, deployed from GitHub |
| [Demo runbook](demo-runbook.md) | How to run the live demo, with fallbacks |

## Links

* App: https://afroviewz.vercel.app
* Android app: https://github.com/JBWandera/Capstone/releases/latest/download/AfroViewz.apk
* Model: https://huggingface.co/JBWan94/afroviewz-pothole-detector
* Original capstone: [`archive/capstone-v1`](../archive/capstone-v1) and the `v1-capstone` branch
