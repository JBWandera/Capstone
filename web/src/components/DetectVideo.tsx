"use client";

import { useEffect, useRef, useState } from "react";
import type { PotholeDetector } from "@/lib/detector";
import { BAND, STREAM_MAX_SIDE, toSourceScale } from "@/lib/detector";
import { boxThumb, drawBoxes, snapshot } from "@/lib/draw";
import { IouTracker } from "@/lib/tracker";
import { loadSamples } from "@/lib/samples";

type Hit = { id: number; t: number; score: number; thumb: string };

export function DetectVideo({
  detector,
  threshold,
  dashcam,
}: {
  detector: PotholeDetector;
  threshold: number;
  dashcam: boolean;
}) {
  const video = useRef<HTMLVideoElement>(null);
  const overlay = useRef<HTMLCanvasElement>(null);
  const tracker = useRef(new IouTracker());
  const running = useRef(false);
  const snap = useRef<HTMLCanvasElement | null>(null);
  const thr = useRef(threshold);
  thr.current = threshold;
  const dash = useRef(dashcam);
  dash.current = dashcam;
  const [url, setUrl] = useState<string | null>(null);
  const [count, setCount] = useState(0);
  const [fps, setFps] = useState(0);
  const [hits, setHits] = useState<Hit[]>([]);

  useEffect(() => () => void (url?.startsWith("blob:") && URL.revokeObjectURL(url)), [url]);

  const [credit, setCredit] = useState<string | null>(null);
  const [rate, setRate] = useState(1);

  function reset() {
    setRate(1);
    tracker.current.reset();
    setCount(0);
    setHits([]);
  }

  function onFile(f: File | undefined) {
    if (!f) return;
    reset();
    setCredit(null);
    setUrl(URL.createObjectURL(f));
  }

  async function playSample() {
    const s = await loadSamples();
    reset();
    setCredit(`${s.video.place}. ${s.video.credit}`);
    setUrl(s.video.file);
    setTimeout(() => video.current?.play().catch(() => {}), 300);
  }

  // Process the frame that is on screen, as fast as the device allows.
  async function loop() {
    const v = video.current;
    const c = overlay.current;
    if (!v || !c || running.current) return;
    running.current = true;
    let frames = 0;
    let t0 = performance.now();
    while (!v.paused && !v.ended) {
      if (v.readyState < 2 || !v.videoWidth) {
        await new Promise((r) => requestAnimationFrame(r));
        continue;
      }
      const band = dash.current && v.videoWidth > v.videoHeight ? BAND : undefined;
      snap.current ??= document.createElement("canvas");
      const sf = snapshot(v, snap.current);
      const at = v.currentTime;
      const d = await detector.detect(v, thr.current, band, STREAM_MAX_SIDE);
      const boxes = toSourceScale(d, v);
      const { active, fresh } = tracker.current.update(boxes, v.currentTime * 1000);
      drawBoxes(
        c,
        active.filter((t) => t.confirmed).map((t) => ({ ...t.box, label: `#${t.id}` })),
        v.videoWidth,
        v.videoHeight,
        band,
      );
      if (fresh.length) {
        setCount(tracker.current.confirmedCount);
        const thumbs = fresh.map((t) => ({ id: t.id, t: at, score: t.bestScore, thumb: boxThumb(snap.current!, sf, t.box) }));
        setHits((h) => [...thumbs, ...h].slice(0, 60));
      }
      frames++;
      const now = performance.now();
      if (now - t0 > 1000) {
        const f = (frames * 1000) / (now - t0);
        setFps(f);
        // Slow devices check only a few frames a second. Slow the video down so
        // the model still sees about 4 frames per second of road.
        const target = Math.max(0.25, Math.min(1, Math.floor((f / 4) * 4) / 4));
        if (Math.abs(v.playbackRate - target) > 0.01) {
          v.playbackRate = target;
          setRate(target);
        }
        frames = 0;
        t0 = now;
      }
      await new Promise((r) => requestAnimationFrame(r));
    }
    running.current = false;
  }

  return (
    <div className="space-y-4">
      <label className="block border border-dashed border-line rounded-xl p-6 text-center cursor-pointer hover:border-amber transition-colors">
        <input type="file" accept="video/*" className="hidden" onChange={(e) => onFile(e.target.files?.[0])} />
        <div className="font-medium">Choose a dashcam or phone video</div>
        <div className="text-sm text-muted mt-1">
          Each pothole is tracked across frames and counted once.
        </div>
      </label>

      <div className="flex items-center gap-3 text-sm">
        <button onClick={playSample} className="px-3 py-1.5 rounded-md border border-line hover:border-amber">
          Play the sample drive
        </button>
        {credit && <span className="text-muted text-xs">{credit}</span>}
      </div>

      {url && (
        <div className="relative bg-black rounded-xl overflow-hidden">
          <video
            ref={video}
            src={url}
            controls
            playsInline
            muted
            className="w-full max-h-[70vh] object-contain"
            onPlay={loop}
            onSeeked={() => tracker.current.clearTracks()}
          />
          <canvas ref={overlay} className="absolute inset-0 w-full h-full pointer-events-none" />
        </div>
      )}

      {url && (
        <div className="flex items-center gap-4 text-sm tabular">
          <span>
            <b className="text-amber text-lg">{count}</b> unique pothole{count === 1 ? "" : "s"}
          </span>
          <span className="text-muted">{fps ? `${fps.toFixed(1)} frames per second` : "Press play"}</span>
          {rate < 1 && (
            <span className="text-muted">Playing at {rate}x so the model checks every stretch of road</span>
          )}
        </div>
      )}

      {hits.length > 0 && (
        <div className="grid grid-cols-3 sm:grid-cols-5 gap-2">
          {hits.map((h) => (
            <button
              key={h.id}
              onClick={() => {
                if (video.current) video.current.currentTime = h.t;
              }}
              className="text-left bg-panel rounded-lg overflow-hidden border border-line hover:border-amber"
            >
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={h.thumb} alt={`Pothole ${h.id}`} className="w-full aspect-video object-cover" />
              <div className="px-2 py-1 text-xs text-muted tabular">
                #{h.id} at {h.t.toFixed(1)} s
              </div>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
