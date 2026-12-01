"""Scan the Uganda Mapillary street photos with the AfroViewz app model.

These photos were never used for training. They have no hand checked labels
yet, so the output is *model detections, not verified potholes*: useful to
see where the app would flag road damage across Kampala, Entebbe, Masaka,
Mbale and Lira, and to spot check how it behaves on Ugandan roads.

Writes:
  web/public/data/uganda-scan.geojson   one point per photo with detections
  web/public/data/uganda/<id>.jpg       small crop of the strongest detection
  docs/figures/uganda_scan_*.jpg        contact sheets for the docs and slides

Each photo keeps its Mapillary link, author and licence (CC BY-SA 4.0).

    python scripts/scan_uganda.py --model path/to/afroviewz-nano-roi-fp16.onnx
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afroviewz.infer.onnx_rfdetr import OnnxDetector  # noqa: E402

BAND = (0.35, 0.75)


def detect(det: OnnxDetector, im: Image.Image, thr: float):
    """Same rule as the app's dashcam mode: landscape frames use the road band."""
    w, h = im.size
    if w > h:
        top, bot = round(BAND[0] * h), round(BAND[1] * h)
        r = det(im.crop((0, top, w, bot)), threshold=thr)
        xyxy = r.xyxy.copy()
        xyxy[:, [1, 3]] += top
        return xyxy, r.confidence
    r = det(im, threshold=thr)
    return r.xyxy, r.confidence


def crop(im: Image.Image, b, size=200) -> Image.Image:
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    pad = max(w, h) * 0.8
    box = (max(0, x1 - pad), max(0, y1 - pad * 0.6), min(im.width, x2 + pad), min(im.height, y2 + pad * 0.6))
    c = im.crop(tuple(int(v) for v in box)).copy()
    d = ImageDraw.Draw(c)
    d.rectangle([x1 - box[0], y1 - box[1], x2 - box[0], y2 - box[1]], outline=(245, 165, 36), width=max(2, c.width // 80))
    c.thumbnail((size, size))
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--coco", default="/home/claude/afz/data/interim/uganda_mapillary/coco.json")
    ap.add_argument("--images", default="/home/claude/afz/data/interim/uganda_mapillary/images")
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()

    coco = json.loads(Path(a.coco).read_text())
    det = OnnxDetector(a.model)
    out_dir = ROOT / "web" / "public" / "data" / "uganda"
    out_dir.mkdir(parents=True, exist_ok=True)
    features, per_area, hits = [], {}, []
    for k, im_info in enumerate(coco["images"]):
        im = Image.open(Path(a.images) / im_info["file_name"]).convert("RGB")
        xyxy, conf = detect(det, im, a.threshold)
        area = im_info["area"]
        pa = per_area.setdefault(area, {"photos": 0, "with_detections": 0, "detections": 0})
        pa["photos"] += 1
        if len(conf):
            pa["with_detections"] += 1
            pa["detections"] += len(conf)
            pid = Path(im_info["file_name"]).stem
            best = int(np.argmax(conf))
            crop(im, xyxy[best]).save(out_dir / f"{pid}.jpg", quality=80)
            hits.append((float(conf[best]), pid, im_info["file_name"], [float(v) for v in xyxy[best]]))
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(im_info["lon"], 6), round(im_info["lat"], 6)]},
                "properties": {
                    "id": pid, "area": area, "detections": len(conf), "best_score": round(float(conf.max()), 3),
                    "thumb": f"/data/uganda/{pid}.jpg", "url": im_info["url"],
                    "creator": im_info.get("creator", ""), "license": im_info.get("license", "CC BY-SA 4.0"),
                },
            })
        if k % 200 == 0:
            print(k, "photos scanned,", len(features), "with detections", flush=True)

    summary = {"model": Path(a.model).name, "threshold": a.threshold, "band": BAND, "areas": per_area,
               "photos": len(coco["images"]), "photos_with_detections": len(features)}
    gj = {"type": "FeatureCollection", "summary": summary, "features": features}
    (ROOT / "web" / "public" / "data" / "uganda-scan.geojson").write_text(json.dumps(gj))
    (ROOT / "docs" / "figures").mkdir(parents=True, exist_ok=True)
    # contact sheets: strongest detections, and a random sample for an honest spot check
    rng = np.random.default_rng(0)
    hits.sort(reverse=True)
    for name, pick in (("top", hits[:24]), ("random", [hits[i] for i in rng.choice(len(hits), min(24, len(hits)), replace=False)])):
        tiles = [Image.open(out_dir / f"{h[1]}.jpg").convert("RGB").resize((200, 150)) for h in pick]
        sheet = Image.new("RGB", (200 * 6, 150 * ((len(tiles) + 5) // 6)), (17, 18, 20))
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % 6) * 200, (i // 6) * 150))
        sheet.save(ROOT / "docs" / "figures" / f"uganda_scan_{name}.jpg", quality=85)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
