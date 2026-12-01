import type { Box } from "./detector";

/** Draw boxes on an overlay canvas sized to the displayed media. */
export function drawBoxes(
  canvas: HTMLCanvasElement,
  boxes: (Box & { label?: string })[],
  srcW: number,
  srcH: number,
  band?: [number, number],
): void {
  const dpr = window.devicePixelRatio || 1;
  const cw = canvas.clientWidth;
  const ch = canvas.clientHeight;
  if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
    canvas.width = Math.round(cw * dpr);
    canvas.height = Math.round(ch * dpr);
  }
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cw, ch);
  // object-fit: contain mapping
  const s = Math.min(cw / srcW, ch / srcH);
  const ox = (cw - srcW * s) / 2;
  const oy = (ch - srcH * s) / 2;
  if (band) {
    // Shade what the model is not looking at in dashcam mode.
    ctx.fillStyle = "rgba(0,0,0,0.45)";
    ctx.fillRect(ox, oy, srcW * s, band[0] * srcH * s);
    ctx.fillRect(ox, oy + band[1] * srcH * s, srcW * s, (1 - band[1]) * srcH * s);
    ctx.strokeStyle = "rgba(245,165,36,0.5)";
    ctx.setLineDash([6, 6]);
    ctx.lineWidth = 1;
    ctx.strokeRect(ox, oy + band[0] * srcH * s, srcW * s, (band[1] - band[0]) * srcH * s);
    ctx.setLineDash([]);
  }
  ctx.lineWidth = 2.5;
  ctx.font = "600 12px ui-sans-serif, system-ui, sans-serif";
  for (const b of boxes) {
    const x = ox + b.x1 * s;
    const y = oy + b.y1 * s;
    const w = (b.x2 - b.x1) * s;
    const h = (b.y2 - b.y1) * s;
    ctx.strokeStyle = "#f5a524";
    ctx.fillStyle = "rgba(245,165,36,0.14)";
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 4);
    ctx.fill();
    ctx.stroke();
    const text = b.label ?? `${Math.round(b.score * 100)}%`;
    const tw = ctx.measureText(text).width + 10;
    const ty = y > 20 ? y - 20 : y + h + 2;
    ctx.fillStyle = "#f5a524";
    ctx.beginPath();
    ctx.roundRect(x, ty, tw, 18, 4);
    ctx.fill();
    ctx.fillStyle = "#1a1204";
    ctx.fillText(text, x + 5, ty + 13);
  }
}

/** Burn boxes into a copy of the image for download or sharing. */
export function renderAnnotated(src: CanvasImageSource, w: number, h: number, boxes: Box[]): HTMLCanvasElement {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;
  ctx.drawImage(src, 0, 0, w, h);
  const lw = Math.max(2, Math.round(Math.max(w, h) / 400));
  ctx.lineWidth = lw;
  ctx.font = `600 ${lw * 6}px ui-sans-serif, system-ui, sans-serif`;
  for (const b of boxes) {
    ctx.strokeStyle = "#f5a524";
    ctx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
    const t = `pothole ${Math.round(b.score * 100)}%`;
    const tw = ctx.measureText(t).width + lw * 4;
    ctx.fillStyle = "#f5a524";
    ctx.fillRect(b.x1, Math.max(0, b.y1 - lw * 9), tw, lw * 9);
    ctx.fillStyle = "#1a1204";
    ctx.fillText(t, b.x1 + lw * 2, Math.max(lw * 7, b.y1 - lw * 2));
  }
  return c;
}

/** Copy the current frame into `canvas` (longest side at most maxSide) before
 *  it is analysed, so thumbnails show the frame the model actually saw.
 *  Returns the scale from source pixels to the snapshot. */
export function snapshot(src: HTMLVideoElement, canvas: HTMLCanvasElement, maxSide = 960): number {
  const f = Math.min(1, maxSide / Math.max(src.videoWidth, src.videoHeight));
  const w = Math.round(src.videoWidth * f);
  const h = Math.round(src.videoHeight * f);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  canvas.getContext("2d")!.drawImage(src, 0, 0, w, h);
  return f;
}

/** A 16:9 thumbnail around a box, with the box drawn on. Box in source
 *  pixels; `f` is the snapshot's scale. */
export function boxThumb(snap: HTMLCanvasElement, f: number, b: { x1: number; y1: number; x2: number; y2: number }): string {
  const x1 = b.x1 * f, y1 = b.y1 * f, x2 = b.x2 * f, y2 = b.y2 * f;
  const cw = Math.min(snap.width, Math.max((x2 - x1) * 4, 200));
  const ch = Math.min(snap.height, (cw * 9) / 16);
  const cx = Math.min(Math.max((x1 + x2) / 2 - cw / 2, 0), snap.width - cw);
  const cy = Math.min(Math.max((y1 + y2) / 2 - ch / 2, 0), snap.height - ch);
  const out = document.createElement("canvas");
  out.width = 320;
  out.height = 180;
  const ctx = out.getContext("2d")!;
  ctx.drawImage(snap, cx, cy, cw, ch, 0, 0, 320, 180);
  const k = 320 / cw;
  ctx.strokeStyle = "#f5a524";
  ctx.lineWidth = 3;
  ctx.strokeRect((x1 - cx) * k, (y1 - cy) * k, (x2 - x1) * k, (y2 - y1) * k);
  return out.toDataURL("image/jpeg", 0.75);
}
