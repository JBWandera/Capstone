"""AfroViewz end to end and stress tests.

Runs the real app in real browser engines and checks what a user would see:

  iphone   WebKit (the Safari engine), iPhone 15 Plus screen and touch
  tablet   Chromium, Android tablet screen, processor slowed 4x (low end device)
  desktop  Chromium, laptop screen

Scenarios per profile:
  load       the detector downloads and starts
  photo      six test photos: pothole counts match the Python reference
  video      a 12 s dashcam clip from the test split plays and is scanned
  live       live camera soak (simulated camera playing the same drive, GPS in
             Kampala): no crash, potholes counted and saved, memory stable
  restart    live camera stopped and started repeatedly, modes switched
  map        saved potholes appear as pins; GeoJSON and CSV export work

Usage:
  python tests/e2e/stress.py --url https://afroviewz.vercel.app --soak 180
  python tests/e2e/stress.py --url http://localhost:4173 --profiles desktop

Writes a Markdown and JSON report to docs/testing/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from playwright.async_api import Page, async_playwright

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).parent / "assets"
REF = json.loads((ASSETS / "reference.json").read_text())
THRESHOLD = 0.35
KAMPALA = {"latitude": 0.3136, "longitude": 32.5811, "accuracy": 8}

# Replaces the camera with a canvas stream that plays the test drive, so the
# live mode runs exactly as it would in a car.
FAKE_CAMERA = """
(() => {
  const real = navigator.mediaDevices && navigator.mediaDevices.getUserMedia;
  if (!navigator.mediaDevices) Object.defineProperty(navigator, 'mediaDevices', { value: {} });
  const fake = async () => {
    if (window.__e2eFrames) {
      // WebKit: cycle JPEG frames of the same drive, so the test does not depend on
      // the Linux media decoder (real iPhones decode video natively).
      const imgs = await Promise.all(Array.from({length: window.__e2eFrames}, (_, i) => new Promise(res => {
        const im = new Image(); im.onload = () => res(im); im.onerror = () => res(im); im.src = '/__e2e/frames/' + String(i + 1).padStart(3, '0') + '.jpg'; })));
      const c = document.createElement('canvas'); c.width = 1280; c.height = 960;
      const ctx = c.getContext('2d'); let k = 0;
      setInterval(() => { ctx.drawImage(imgs[k], 0, 0, c.width, c.height); k = (k + 1) % imgs.length; }, 200);
      ctx.drawImage(imgs[0], 0, 0, c.width, c.height);
      return c.captureStream(24);
    }
    const blob = await (await fetch('/__e2e/drive.' + (window.__e2eWebm ? 'webm' : 'mp4'))).blob();
    const v = document.createElement('video');
    v.src = URL.createObjectURL(blob); v.muted = true; v.loop = true; v.playsInline = true;
    v.style.cssText = 'position:fixed;width:1px;height:1px;opacity:0;pointer-events:none';
    document.body.appendChild(v);
    for (let i = 0; i < 40 && (v.paused || v.currentTime === 0); i++) {
      try { await v.play(); } catch (e) {}
      await new Promise(r => setTimeout(r, 500));
    }
    const c = document.createElement('canvas'); c.width = 1280; c.height = 960;
    const ctx = c.getContext('2d');
    const draw = () => { ctx.drawImage(v, 0, 0, c.width, c.height); requestAnimationFrame(draw); };
    draw();
    window.__fakeVideo = v;
    return c.captureStream(24);
  };
  // WebKit swaps the MediaDevices instance's own property during load, so patch the prototype too.
  try { Object.defineProperty(MediaDevices.prototype, 'getUserMedia', { value: fake, configurable: true, writable: true }); } catch (e) {}
  navigator.mediaDevices.getUserMedia = fake;
  window.__e2eStart = Date.now();
})();
"""

COUNT_REPORTS = """new Promise((res) => { const r = indexedDB.open('afroviewz', 1);
  r.onupgradeneeded = () => r.result.createObjectStore('reports', {keyPath: 'id'});
  r.onsuccess = () => { const q = r.result.transaction('reports').objectStore('reports').getAll();
    q.onsuccess = () => res({n: q.result.length, located: q.result.filter(x => x.lat !== null).length}); }; })"""

CLEAR_REPORTS = "new Promise(res => { const r = indexedDB.deleteDatabase('afroviewz'); r.onsuccess = r.onerror = r.onblocked = () => res(1); })"


def expected_count(name: str, model: str) -> tuple[int, bool]:
    scores = REF[name][model]
    n = sum(s >= THRESHOLD for s in scores)
    borderline = any(abs(s - THRESHOLD) < 0.06 for s in scores)
    return n, borderline


class Run:
    def __init__(self, profile: str):
        self.profile = profile
        self.checks: list[dict] = []
        self.metrics: dict = {}
        self.errors: list[str] = []
        self.skipped: list[str] = []

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {self.profile:8s} {name}: {detail}", flush=True)


async def wait_ready(page: Page, timeout_s: int = 240) -> str:
    await page.wait_for_selector("text=Choose or drop", timeout=timeout_s * 1000)
    return await page.inner_text("main p.text-xs")


async def heap_mb(page: Page) -> float | None:
    try:
        return round(await page.evaluate("performance.memory.usedJSHeapSize") / 1e6, 1)
    except Exception:
        return None


async def scenario_photo(page: Page, run: Run, model: str) -> None:
    times = []
    for name in sorted(REF):
        await page.set_input_files("input[type=file]", str(ASSETS / name))
        await page.wait_for_function(
            "document.body.innerText.includes(' found in ') && !document.body.innerText.includes('Looking for')",
            timeout=180000,
        )
        await page.wait_for_timeout(250)
        got = int(await page.inner_text("main b.text-amber"))
        ms = int((await page.inner_text("main >> text=found in")).split(" in ")[1].split(" ")[0])
        times.append(ms)
        exp, border = expected_count(name, model)
        ok = got == exp or (border and abs(got - exp) <= 1)
        run.check(f"photo {name}", ok, f"{got} found, reference {exp}{' (borderline score present)' if border else ''}, {ms} ms")
    run.metrics["photo_ms_median"] = sorted(times)[len(times) // 2]


async def scenario_video(page: Page, run: Run, clip: str) -> None:
    await page.click("button:has-text('Video')")
    # Mobile WebKit does not preload media and can reject the first play() while the
    # source is still opening, so press play until the clip is actually running.
    # The Linux WebKit media stack sometimes fails to open a clip at all; reload it
    # up to three times before calling it a failure.
    for attempt in range(3):
        await page.set_input_files("input[type=file]", str(ASSETS / clip))
        await page.wait_for_selector("video")
        state = await page.evaluate("""async () => {
          window.__lt = []; try { new PerformanceObserver(l => l.getEntries().forEach(e => window.__lt.push(e.duration))).observe({type: 'longtask'}); } catch (e) {}
          const v = document.querySelector('video');
          for (let i = 0; i < 30 && !v.error && (v.paused || v.currentTime === 0); i++) {
            try { await v.play(); } catch (e) {}
            await new Promise(r => setTimeout(r, 500));
          }
          return v.error ? 'error ' + v.error.code : (v.paused ? 'paused' : 'playing');
        }""")
        if state == "playing":
            break
    if state != "playing":
        run.check("video scanned", False, f"the test browser could not play the clip ({state}); check this by hand on the device")
        return
    await page.wait_for_function("document.querySelector('video').ended", timeout=180000)
    await page.wait_for_timeout(500)
    text = await page.inner_text("main >> text=unique")
    n = int(text.split()[0])
    lt = await page.evaluate("window.__lt")
    run.metrics["video_unique_potholes"] = n
    run.metrics["video_longtasks_over_200ms"] = sum(1 for x in lt if x > 200)
    run.check("video scanned", n > 0, f"{n} unique potholes counted over the 12 s drive")
    run.check("video stays smooth", sum(1 for x in lt if x > 200) == 0,
              f"{len(lt)} main thread tasks over 50 ms, longest {round(max(lt) if lt else 0)} ms")


async def live_session(page: Page, run: Run, seconds: int, label: str) -> dict:
    await page.click("button:has-text('Live camera')")
    await page.click("button:has-text('Start camera')")
    await page.wait_for_selector("button:has-text('Stop')", timeout=30000)
    marker = await page.evaluate("window.__e2eStart")
    samples = []
    t0 = time.time()
    while time.time() - t0 < seconds:
        await page.wait_for_timeout(min(15000, max(1000, int((seconds - (time.time() - t0)) * 1000))))
        alive = await page.evaluate("window.__e2eStart") == marker
        if not alive:
            run.check(f"{label} no crash", False, f"page reloaded after {round(time.time() - t0)} s")
            return {"crashed": True}
        txt = await page.inner_text("main")
        fps = next((float(w) for w, nxt in zip(txt.split(), txt.split()[1:]) if nxt == "fps"), None)
        samples.append({"t": round(time.time() - t0), "heap_mb": await heap_mb(page), "fps": fps})
    count = int(await page.inner_text("main b.text-amber"))
    await page.click("button:has-text('Stop')")
    return {"crashed": False, "samples": samples, "count": count}


async def scenario_live(page: Page, run: Run, soak: int) -> None:
    await page.evaluate(CLEAR_REPORTS)
    res = await live_session(page, run, soak, "live soak")
    if res["crashed"]:
        return
    s = res["samples"]
    run.check("live soak no crash", True, f"{soak} s without a reload or error")
    fps = [x["fps"] for x in s if x["fps"]]
    run.metrics["live_fps_median"] = sorted(fps)[len(fps) // 2] if fps else None
    run.metrics["live_potholes_counted"] = res["count"]
    run.check("live counts potholes", res["count"] > 0, f"{res['count']} potholes counted, about {run.metrics['live_fps_median']} detections a second")
    heaps = [x["heap_mb"] for x in s if x["heap_mb"] is not None]
    if len(heaps) >= 4:
        early = sum(heaps[1:3]) / 2
        late = sum(heaps[-2:]) / 2
        run.metrics["live_heap_mb_start_end"] = [round(early, 1), round(late, 1)]
        run.check("live memory stable", late - early < 40, f"JS heap {early:.0f} MB early, {late:.0f} MB at the end")
    rep = await page.evaluate(COUNT_REPORTS)
    run.metrics["reports_saved"] = rep
    run.check("live saves reports with GPS", rep["n"] > 0 and rep["located"] == rep["n"], f"{rep['n']} saved, {rep['located']} with location")


async def scenario_restart(page: Page, run: Run) -> None:
    for i in range(5):
        res = await live_session(page, run, 4, f"restart {i + 1}")
        if res["crashed"]:
            return
    for mode in ["Photo", "Video", "Live camera", "Photo", "Live camera", "Video"] * 2:
        await page.click(f"button:has-text('{mode}')")
        await page.wait_for_timeout(150)
    await page.click("button:has-text('Live camera')")
    res = await live_session(page, run, 6, "after switching")
    ok = not res["crashed"] and res["count"] >= 0
    run.check("start, stop and switch modes", ok, "5 live start and stop cycles, 12 quick mode switches, live still works")


async def scenario_map(page: Page, run: Run, base: str) -> None:
    await page.goto(base + "/map/", wait_until="load")
    await page.wait_for_timeout(6000)
    head = await page.inner_text("main p.text-sm")
    located = int(head.split(",")[1].split()[0])
    run.check("map lists saved potholes", located > 0, head)
    pins = await page.evaluate("""(() => { const c = document.querySelector('.maplibregl-canvas'); return !!c && c.width > 0; })()""")
    run.check("map draws", pins, "map canvas rendered")
    async with page.expect_download() as dl:
        await page.click("button:has-text('GeoJSON')")
    path = await (await dl.value).path()
    gj = json.loads(Path(path).read_text())
    run.check("GeoJSON export", len(gj["features"]) == located, f"{len(gj['features'])} features")
    async with page.expect_download() as dl:
        await page.click("button:has-text('CSV')")
    rows = Path(await (await dl.value).path()).read_text().strip().split("\n")
    run.check("CSV export", len(rows) - 1 >= located, f"{len(rows) - 1} rows")


async def run_profile(p, profile: str, base: str, soak: int, skip: set[str] = frozenset()) -> Run:
    run = Run(profile)
    proxy = {"server": os.environ["HTTPS_PROXY"], "bypass": "localhost"} if os.environ.get("HTTPS_PROXY") else None
    common = dict(service_workers="block", ignore_https_errors=True, permissions=["geolocation"], geolocation=KAMPALA, accept_downloads=True)
    if profile == "iphone":
        browser = await p.webkit.launch(proxy=proxy)
        ctx = await browser.new_context(**p.devices["iPhone 15 Plus"], **common)
        model = "int8"
    else:
        exe = "/usr/bin/google-chrome" if Path("/usr/bin/google-chrome").exists() else None
        browser = await p.chromium.launch(executable_path=exe, proxy=proxy,
                                          args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required"])
        if profile == "tablet":
            dev = dict(p.devices["Galaxy Tab S4 landscape"])
            dev.pop("permissions", None)
            ctx = await browser.new_context(**dev, **common)
        else:
            ctx = await browser.new_context(viewport={"width": 1366, "height": 900}, **common)
        model = "int8"  # headless Chromium has no WebGPU here, so it takes the processor path
    # Linux WebKit builds cannot decode H.264 (real iPhones can), so WebKit gets
    # a VP9 WebM copy of the same drive.
    clip = "drive.webm" if profile == "iphone" else "drive.mp4"
    if profile == "iphone":
        n_frames = len(list((ASSETS / "frames").glob("*.jpg")))
        await ctx.add_init_script(f"window.__e2eWebm = true; window.__e2eFrames = {n_frames};")
        await ctx.route("**/__e2e/frames/*.jpg", lambda r, *_: r.fulfill(path=str(ASSETS / "frames" / r.request.url.rsplit("/", 1)[1]), content_type="image/jpeg"))
    await ctx.add_init_script(FAKE_CAMERA)
    for ext, ctype in (("mp4", "video/mp4"), ("webm", "video/webm")):
        await ctx.route(f"**/__e2e/drive.{ext}", lambda r, *_, ext=ext, ctype=ctype: r.fulfill(path=str(ASSETS / f"drive.{ext}"), content_type=ctype))
    page = await ctx.new_page()
    page.on("pageerror", lambda e: run.errors.append(str(e)[:300]))
    if profile == "tablet":
        cdp = await ctx.new_cdp_session(page)
        await cdp.send("Emulation.setCPUThrottlingRate", {"rate": 4})
    t0 = time.time()
    await page.goto(base + "/", wait_until="load")
    status = await wait_ready(page)
    run.metrics["load_s"] = round(time.time() - t0, 1)
    run.check("detector loads", True, f"{run.metrics['load_s']} s, {status.split('.')[0]}")
    for name, fn in [("photo", lambda: scenario_photo(page, run, model)), ("video", lambda: scenario_video(page, run, clip)),
                     ("live", lambda: scenario_live(page, run, soak)), ("restart", lambda: scenario_restart(page, run)),
                     ("map", lambda: scenario_map(page, run, base))]:
        if name in skip:
            run.skipped.append(name)
            print(f"  [SKIP] {profile:8s} {name}: skipped for this profile", flush=True)
            continue
        try:
            await fn()
        except Exception as e:  # a scenario failing must not hide the others
            run.check(f"{name} scenario", False, f"error: {str(e)[:200]}")
            try:
                await page.screenshot(path=f"/tmp/e2e_fail_{profile}_{name}.png")
                print("    debug:", await page.evaluate("JSON.stringify([...document.querySelectorAll('video')].map(v => ({src: v.src.slice(0, 40), rs: v.readyState, err: v.error && v.error.code})))"))
            except Exception:
                pass
            await page.goto(base + "/", wait_until="load")
            await wait_ready(page)
    run.check("no page errors", not run.errors, "; ".join(run.errors[:3]) or "none")
    await browser.close()
    return run


def write_report(runs: list[Run], base: str, soak: int) -> Path:
    out = ROOT / "docs" / "testing"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    total = sum(len(r.checks) for r in runs)
    passed = sum(c["ok"] for r in runs for c in r.checks)
    lines = [f"# AfroViewz stress test report", "", f"Run {stamp} against {base}, live soak {soak} s per profile.", "",
             f"**{passed} of {total} checks passed.**" + (f" Not run: {', '.join(f'{r.profile} {n}' for r in runs for n in r.skipped)} (see docs/08-testing.md)." if any(r.skipped for r in runs) else ""), ""]
    lines += ["| Profile | Detector load | Photo (median) | Video potholes | Live detections per s | Live potholes | JS heap early, end |",
              "|---|---|---|---|---|---|---|"]
    for r in runs:
        m = r.metrics
        heap = m.get("live_heap_mb_start_end")
        lines.append(f"| {r.profile} | {m.get('load_s')} s | {m.get('photo_ms_median')} ms | {m.get('video_unique_potholes', 'not run')} | "
                     f"{m.get('live_fps_median')} | {m.get('live_potholes_counted')} | {f'{heap[0]} MB, {heap[1]} MB' if heap else 'n/a (WebKit does not report it)'} |")
    lines += ["", "Times come from the test machine (2 processor cores, no graphics chip), so they are slower than a phone with WebGPU.", ""]
    for r in runs:
        lines += [f"## {r.profile}", "", "| Check | Result | Detail |", "|---|---|---|"]
        lines += [f"| {c['check']} | {'pass' if c['ok'] else '**FAIL**'} | {c['detail']} |" for c in r.checks]
        lines += [f"| {name} scenario | not run | skipped for this profile, see the testing notes |" for name in r.skipped]
        lines.append("")
    (out / "stress-report.md").write_text("\n".join(lines))
    (out / "stress-report.json").write_text(json.dumps({"run": stamp, "url": base, "soak_s": soak,
        "profiles": [{"profile": r.profile, "checks": r.checks, "metrics": r.metrics, "errors": r.errors} for r in runs]}, indent=1))
    return out / "stress-report.md"


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="https://afroviewz.vercel.app")
    ap.add_argument("--profiles", default="iphone,tablet,desktop")
    ap.add_argument("--soak", type=int, default=180, help="seconds of continuous live camera per profile")
    ap.add_argument("--skip", default="", help="profile:scenario pairs to skip, e.g. iphone:video")
    a = ap.parse_args()
    base = a.url.rstrip("/")
    runs = []
    async with async_playwright() as p:
        for prof in a.profiles.split(","):
            print(f"== {prof}", flush=True)
            runs.append(await run_profile(p, prof, base, a.soak, {x.split(':')[1] for x in a.skip.split(',') if x.startswith(prof + ':')}))
    path = write_report(runs, base, a.soak)
    fails = [c for r in runs for c in r.checks if not c["ok"]]
    print(f"\n{len(fails)} failed checks. Report: {path}")


if __name__ == "__main__":
    asyncio.run(main())
