"use client";

import { useEffect, useRef, useState } from "react";
import "maplibre-gl/dist/maplibre-gl.css";
import type { GeoJSONSource, Map as MlMap } from "maplibre-gl";
import { Report, clearReports, deleteReport, download, listReports, toCSV, toGeoJSON } from "@/lib/reports";

const STYLE = "https://tiles.openfreemap.org/styles/dark";
const KAMPALA: [number, number] = [32.5825, 0.3276];

type ScanProps = {
  id: string;
  area: string;
  detections: number;
  best_score: number;
  thumb: string;
  url: string;
  creator: string;
  license: string;
};
type ScanSummary = { photos: number; photos_with_detections: number; threshold: number };

export default function MapPage() {
  const el = useRef<HTMLDivElement>(null);
  const map = useRef<MlMap | null>(null);
  const [reports, setReports] = useState<Report[]>([]);
  const [selected, setSelected] = useState<Report | null>(null);
  const [scanPick, setScanPick] = useState<ScanProps | null>(null);
  const [scan, setScan] = useState<ScanSummary | null>(null);
  const [showScan, setShowScan] = useState(true);
  const [loaded, setLoaded] = useState(false);
  const reportsRef = useRef<Report[]>([]);
  reportsRef.current = reports;

  async function refresh() {
    setReports(await listReports());
  }

  useEffect(() => {
    refresh();
  }, []);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const ml = await import("maplibre-gl");
      ml.setWorkerUrl(new URL("/maplibre/maplibre-gl-worker.mjs", location.href).href);
      if (cancelled || !el.current || map.current) return;
      const m = new ml.Map({
        container: el.current,
        style: STYLE,
        center: KAMPALA,
        zoom: 11.3,
        attributionControl: { compact: true },
      });
      m.addControl(new ml.NavigationControl({ showCompass: false }), "top-right");
      m.addControl(new ml.GeolocateControl({ positionOptions: { enableHighAccuracy: true } }), "top-right");
      m.on("load", async () => {
        // Uganda street scan: model detections on Mapillary photos (not hand checked)
        try {
          const gj = await (await fetch("/data/uganda-scan.geojson")).json();
          setScan(gj.summary);
          m.addSource("scan", { type: "geojson", data: gj });
          m.addLayer({
            id: "scan",
            type: "circle",
            source: "scan",
            paint: {
              "circle-radius": ["interpolate", ["linear"], ["zoom"], 9, 2.5, 14, 6],
              "circle-color": "#5fb8ff",
              "circle-opacity": 0.75,
              "circle-stroke-color": "#0b2233",
              "circle-stroke-width": 1,
            },
          });
          m.on("click", "scan", (e) => {
            const p = e.features?.[0]?.properties as ScanProps | undefined;
            if (p) {
              setSelected(null);
              setScanPick(p);
            }
          });
          m.on("mouseenter", "scan", () => (m.getCanvas().style.cursor = "pointer"));
          m.on("mouseleave", "scan", () => (m.getCanvas().style.cursor = ""));
        } catch {
          // the scan layer is optional
        }
        m.addSource("potholes", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
        m.addLayer({
          id: "potholes-halo",
          type: "circle",
          source: "potholes",
          paint: { "circle-radius": 14, "circle-color": "#f5a524", "circle-opacity": 0.18 },
        });
        m.addLayer({
          id: "potholes",
          type: "circle",
          source: "potholes",
          paint: {
            "circle-radius": 6,
            "circle-color": "#f5a524",
            "circle-stroke-color": "#1a1204",
            "circle-stroke-width": 1.5,
          },
        });
        m.on("click", "potholes", (e) => {
          const id = e.features?.[0]?.properties?.id as string | undefined;
          if (id) {
            setScanPick(null);
            setSelected((prev) => reportsRef.current.find((r) => r.id === id) ?? prev);
          }
        });
        m.on("mouseenter", "potholes", () => (m.getCanvas().style.cursor = "pointer"));
        m.on("mouseleave", "potholes", () => (m.getCanvas().style.cursor = ""));
        setLoaded(true);
      });
      map.current = m;
    })();
    return () => {
      cancelled = true;
      map.current?.remove();
      map.current = null;
    };
  }, []);

  useEffect(() => {
    const m = map.current;
    if (!m || !loaded) return;
    const src = m.getSource("potholes") as GeoJSONSource | undefined;
    src?.setData(JSON.parse(toGeoJSON(reports)));
    const pts = reports.filter((r) => r.lat !== null && r.lon !== null);
    if (pts.length) {
      const lons = pts.map((r) => r.lon!);
      const lats = pts.map((r) => r.lat!);
      m.fitBounds(
        [
          [Math.min(...lons), Math.min(...lats)],
          [Math.max(...lons), Math.max(...lats)],
        ],
        { padding: 60, maxZoom: 16, duration: 600 },
      );
    }
  }, [reports, loaded]);

  useEffect(() => {
    const m = map.current;
    if (!m || !loaded || !m.getLayer("scan")) return;
    m.setLayoutProperty("scan", "visibility", showScan ? "visible" : "none");
    if (!showScan) setScanPick(null);
  }, [showScan, loaded]);

  const located = reports.filter((r) => r.lat !== null).length;
  const stamp = new Date().toISOString().slice(0, 10);

  return (
    <div className="pt-6 space-y-4">
      <div className="flex flex-wrap items-end gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Pothole map</h1>
          <p className="text-sm text-muted tabular">
            {reports.length} report{reports.length === 1 ? "" : "s"} on this device, {located} with location
          </p>
        </div>
        <div className="ml-auto flex gap-2 text-sm">
          <button
            disabled={!located}
            onClick={() => download(`afroviewz-potholes-${stamp}.geojson`, toGeoJSON(reports), "application/geo+json")}
            className="px-3 py-1.5 rounded-md border border-line hover:border-amber disabled:opacity-40"
          >
            GeoJSON
          </button>
          <button
            disabled={!reports.length}
            onClick={() => download(`afroviewz-potholes-${stamp}.csv`, toCSV(reports), "text/csv")}
            className="px-3 py-1.5 rounded-md border border-line hover:border-amber disabled:opacity-40"
          >
            CSV
          </button>
          <button
            disabled={!reports.length}
            onClick={async () => {
              if (confirm("Delete all reports on this device?")) {
                await clearReports();
                setSelected(null);
                refresh();
              }
            }}
            className="px-3 py-1.5 rounded-md border border-line hover:border-danger disabled:opacity-40"
          >
            Clear
          </button>
        </div>
      </div>

      <div className="flex flex-wrap gap-x-5 gap-y-1 text-xs text-muted">
        <span className="flex items-center gap-1.5">
          <span className="inline-block w-2.5 h-2.5 rounded-full bg-amber" /> Your reports (this device)
        </span>
        {scan && (
          <label className="flex items-center gap-1.5 cursor-pointer">
            <input type="checkbox" checked={showScan} onChange={(e) => setShowScan(e.target.checked)} className="accent-amber" />
            <span className="inline-block w-2.5 h-2.5 rounded-full" style={{ background: "#5fb8ff" }} /> Uganda street scan:
            the model flagged {scan.photos_with_detections.toLocaleString()} of {scan.photos.toLocaleString()} Mapillary
            photos (not checked by hand)
          </label>
        )}
      </div>

      <div className="relative">
        <div ref={el} className="h-[65vh] rounded-xl overflow-hidden border border-line" />
        {selected && (
          <div className="absolute left-3 bottom-3 w-64 bg-panel border border-line rounded-xl overflow-hidden shadow-xl">
            {selected.thumb && (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={selected.thumb} alt="Detected pothole" className="w-full aspect-video object-cover" />
            )}
            <div className="p-3 text-xs space-y-1 tabular">
              <div>
                <b className="text-amber">{Math.round(selected.score * 100)}%</b> confidence, from {selected.source}
              </div>
              <div className="text-muted">{new Date(selected.createdAt).toLocaleString()}</div>
              {selected.accuracyM !== null && <div className="text-muted">GPS accuracy ±{selected.accuracyM} m</div>}
              <div className="flex gap-2 pt-1">
                <button onClick={() => setSelected(null)} className="text-muted hover:text-ink">
                  Close
                </button>
                <button
                  onClick={async () => {
                    await deleteReport(selected.id);
                    setSelected(null);
                    refresh();
                  }}
                  className="ml-auto text-danger"
                >
                  Delete
                </button>
              </div>
            </div>
          </div>
        )}
        {scanPick && (
          <div className="absolute left-3 bottom-3 w-64 bg-panel border border-line rounded-xl overflow-hidden shadow-xl">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={scanPick.thumb} alt="Model detection on a Mapillary street photo" className="w-full aspect-[4/3] object-cover" />
            <div className="p-3 text-xs space-y-1 tabular">
              <div>
                <b style={{ color: "#5fb8ff" }}>{Math.round(scanPick.best_score * 100)}%</b> model confidence,{" "}
                {scanPick.detections} detection{scanPick.detections === 1 ? "" : "s"}
              </div>
              <div className="text-muted capitalize">{scanPick.area}, not checked by hand</div>
              <div className="text-muted">
                Photo by {scanPick.creator || "a Mapillary contributor"},{" "}
                <a href={scanPick.url} target="_blank" rel="noreferrer" className="underline">
                  Mapillary
                </a>
                , {scanPick.license}
              </div>
              <button onClick={() => setScanPick(null)} className="text-muted hover:text-ink pt-1">
                Close
              </button>
            </div>
          </div>
        )}
      </div>

      {reports.length === 0 && (
        <p className="text-sm text-muted">
          No reports of your own yet. Use the live camera with location on, or save detections from a photo.
        </p>
      )}
    </div>
  );
}
