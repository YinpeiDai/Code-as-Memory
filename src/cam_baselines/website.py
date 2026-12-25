"""A static site for reviewing baseline rollouts.

The methods record observation frames, not video: every held-out episode keeps
the frames its controller actually observed, one manifest per requested
sequence, with the step each frame belongs to. This module orders those frames
by step, composes the cameras side by side, encodes one MP4 per episode, and
writes a small static site that reads the resulting JSON.

Nothing here reads a benchmark's hidden state or rescores anything: an episode's
outcome is the native ``result.json`` the simulator wrote, and the ledger
supplies the frozen digest, so the site can only show what was already scored.

    python -m cam_baselines.website build --method rax --setting robomme_demo_only_25
    python -m cam_baselines.website serve --port 8900
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

DATA_ROOT = Path(os.environ.get("CAM_BASELINES_DATA") or "/shared/CaM_baselines")
#: The site and its media live under the selected run directory, beside the
#: studies they describe, so a published run carries its own evidence.
SITE_ROOT = Path(os.environ.get("CAM_BASELINES_SITE") or (DATA_ROOT / "website"))

#: The capture rate is the controller's observation rate, not the control rate;
#: playing it back faster than real time keeps a 1,300-step episode watchable.
PLAYBACK_FPS = 12
LABEL_HEIGHT = 22
OUTCOMES = ("success", "fail", "timeout", "error")


def study_root(method, setting_name):
    return DATA_ROOT / "studies" / method / setting_name


def layouts(method, setting_name, task):
    """The task's held-out episode directories, in layout order."""
    root = study_root(method, setting_name) / "development" / task / "evaluation"
    return sorted(p for p in root.glob("layout-*") if p.is_dir())


def native_result(layout):
    """The simulator's own record for this episode, or ``None`` if unscored."""
    for recording in sorted(layout.glob("native/results/*/sim/recording")):
        result = recording / "result.json"
        if result.is_file():
            record = json.loads(result.read_text())
            error = recording / "private_native_error.json"
            if error.is_file():
                record["error_message"] = json.loads(error.read_text()).get("error_message")
            record["recording"] = str(recording)
            return record
    return None


def observed_frames(layout):
    """Every observed frame, ordered as the episode ran.

    Sequence manifests overlap -- a controller may re-observe a step -- so the
    frames are keyed by (phase, step) and the last write wins. Reset frames come
    before execution frames because a conditioning video plays before the first
    command.
    """
    workspace = layout / "native/workspace"
    frames = {}
    for manifest_path in workspace.glob("runtime/frames/*/*/seq_*/manifest.json"):
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, ValueError):
            continue
        for frame in manifest.get("frames", []):
            images = {}
            for entry in frame.get("files", []):
                if entry.get("kind") == "rgb":
                    images[entry["camera"]] = workspace / entry["path"]
            if not images:
                continue
            phase = str(frame.get("phase", "exec"))
            step = int(frame.get("step_id", 0))
            frames[(phase, step)] = {
                "phase": phase,
                "step": step,
                "timestamp_s": float(frame.get("timestamp_s", 0.0)),
                "images": images,
            }
    ordered = sorted(frames.values(), key=lambda f: (f["phase"] == "exec", f["step"],
                                                     f["timestamp_s"]))
    return ordered


def compose(frames, cameras):
    """Yield one RGB image per observed frame: the cameras, then a label strip."""
    from PIL import Image, ImageDraw

    width = height = 0
    for frame in frames:
        tiles = [frame["images"][name] for name in cameras if name in frame["images"]]
        if not tiles:
            continue
        opened = []
        for path in tiles:
            try:
                opened.append(Image.open(path).convert("RGB"))
            except (OSError, ValueError):
                opened = []
                break
        if not opened:
            continue
        if not width:
            height = max(image.height for image in opened)
            width = sum(image.width for image in opened)
        canvas = Image.new("RGB", (width, height + LABEL_HEIGHT), (16, 18, 22))
        offset = 0
        for image in opened:
            canvas.paste(image, (offset, 0))
            offset += image.width
        label = f"{frame['phase']}  step {frame['step']}"
        ImageDraw.Draw(canvas).text((6, height + 6), label, fill=(226, 232, 240))
        yield canvas


def encode(frames, cameras, destination, fps=PLAYBACK_FPS):
    """Write one MP4 from the composed frames. Returns the frame count."""
    import numpy as np

    stream = compose(frames, cameras)
    try:
        first = next(stream)
    except StopIteration:
        return 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{first.width}x{first.height}", "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(destination),
    ]
    written = 0
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for image in [first, *stream]:
            process.stdin.write(np.asarray(image, dtype=np.uint8).tobytes())
            written += 1
    except BrokenPipeError:
        pass
    finally:
        # Closing stdin is what tells ffmpeg the stream ended; communicate()
        # would then try to flush the handle it just closed.
        if process.stdin and not process.stdin.closed:
            process.stdin.close()
        errors = process.stderr.read()
        process.stderr.close()
        process.wait()
    if process.returncode:
        raise RuntimeError(f"ffmpeg failed for {destination.name}: {errors.decode()[:400]}")
    return written


def build_episode(job):
    """One episode: its outcome, and the video of what the controller observed."""
    method, setting_name, task, layout_path, cameras, media_root, force = job
    layout = Path(layout_path)
    result = native_result(layout)
    record = {
        "layout": int(layout.name.split("-")[1]),
        "status": (result or {}).get("status"),
        "success": bool((result or {}).get("success")),
        "scorable": (result or {}).get("scorable"),
        "steps": (result or {}).get("steps"),
        "step_limit": (result or {}).get("step_limit"),
        "error_message": (result or {}).get("error_message"),
    }
    relative = Path("media") / method / setting_name / task / f"{layout.name}.mp4"
    destination = Path(media_root).parent / relative
    if destination.is_file() and not force:
        record["video"] = str(relative)
        record["frames"] = None
        return record
    frames = observed_frames(layout)
    try:
        written = encode(frames, cameras, destination)
    except RuntimeError as error:
        record["video_error"] = str(error)
        return record
    record["frames"] = written
    if written:
        record["video"] = str(relative)
    return record


def cameras_for(setting_name):
    """The cameras to stack, overview first. Taken from the method's own catalog."""
    overview = {"robomme": ("front", "wrist"), "mikasa": ("front", "wrist"),
                "rmbench": ("head", "left_wrist", "right_wrist"),
                "arena": ("agentview", "wrist")}
    for prefix, names in overview.items():
        if setting_name.startswith(prefix):
            return names
    return ("front", "wrist")


def task_summary(episodes):
    counts = {name: 0 for name in OUTCOMES}
    for episode in episodes:
        status = episode.get("status")
        if status in counts:
            counts[status] += 1
    scored = sum(counts.values())
    return {"scored": scored, "counts": counts,
            "success_rate": (counts["success"] / scored) if scored else None}


def build(methods=None, settings=None, workers=24, force=False, site=SITE_ROOT):
    """Assemble the site for every study that has held-out episodes."""
    site = Path(site)
    (site / "data").mkdir(parents=True, exist_ok=True)
    index = {"studies": [], "data_root": str(DATA_ROOT)}
    jobs = []
    plan = []
    for study in sorted((DATA_ROOT / "studies").glob("*/*")):
        if not (study / "study.json").is_file():
            continue
        method, setting_name = study.parent.name, study.name
        if methods and method not in methods:
            continue
        if settings and setting_name not in settings:
            continue
        record = json.loads((study / "study.json").read_text())
        cameras = cameras_for(setting_name)
        for task in sorted(record["tasks"]):
            found = layouts(method, setting_name, task)
            if not found:
                continue
            plan.append((method, setting_name, task, len(found)))
            for layout in found:
                jobs.append((method, setting_name, task, str(layout), cameras,
                             str(site / "data"), force))
    print(f"{len(jobs)} episodes across {len(plan)} tasks", flush=True)

    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(build_episode, job): job for job in jobs}
        done = 0
        for future in as_completed(futures):
            method, setting_name, task = futures[future][:3]
            try:
                results.setdefault((method, setting_name, task), []).append(future.result())
            except Exception as error:  # a single bad episode must not lose the rest
                results.setdefault((method, setting_name, task), []).append(
                    {"layout": int(Path(futures[future][3]).name.split("-")[1]),
                     "video_error": f"{type(error).__name__}: {error}"})
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)}", flush=True)

    studies = {}
    for (method, setting_name, task), episodes in sorted(results.items()):
        episodes.sort(key=lambda e: e["layout"])
        payload = {"method": method, "setting": setting_name, "task": task,
                   "cameras": list(cameras_for(setting_name)),
                   "summary": task_summary(episodes), "episodes": episodes}
        path = site / "data" / method / setting_name / f"{task}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=1))
        entry = studies.setdefault((method, setting_name), [])
        entry.append({"task": task, **payload["summary"]})

    for (method, setting_name), tasks in sorted(studies.items()):
        scored = sum(t["scored"] for t in tasks)
        successes = sum(t["counts"]["success"] for t in tasks)
        index["studies"].append({
            "method": method, "setting": setting_name, "tasks": tasks,
            "scored": scored, "successes": successes,
            "success_rate": (successes / scored) if scored else None,
        })
    (site / "data" / "index.json").write_text(json.dumps(index, indent=1))
    write_static(site)
    return index


# --------------------------------------------------------------------------
# The static shell. Two pages: a gallery of task cards, and one detail page
# that keeps its own episode navigation, so a card opens a page and the page
# never sends the reader back to the gallery to see the next episode.
# --------------------------------------------------------------------------

STYLE = """
:root { color-scheme: dark; --bg:#0d1117; --panel:#161b22; --line:#30363d;
        --text:#e6edf3; --muted:#8b949e; --ok:#3fb950; --warn:#d29922;
        --bad:#f85149; --info:#58a6ff; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--text);
       font:14px/1.5 ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; }
header { padding:20px 28px; border-bottom:1px solid var(--line); display:flex;
         align-items:baseline; gap:16px; flex-wrap:wrap; }
h1 { font-size:18px; margin:0; font-weight:620; letter-spacing:.2px; }
.sub { color:var(--muted); font-size:13px; }
main { padding:24px 28px 56px; max-width:1240px; margin:0 auto; }
a { color:var(--info); text-decoration:none; }
a:hover { text-decoration:underline; }
h2 { font-size:15px; margin:30px 0 4px; font-weight:600; }
h2 .meta { color:var(--muted); font-weight:400; font-size:13px; margin-left:8px; }
.cards { display:grid; gap:12px; margin-top:14px;
         grid-template-columns:repeat(auto-fill, minmax(232px, 1fr)); }
.card { background:var(--panel); border:1px solid var(--line); border-radius:8px;
        padding:14px; display:block; color:inherit; }
.card:hover { border-color:var(--info); text-decoration:none; }
.card .name { font-weight:600; margin-bottom:8px; word-break:break-word; }
.rate { font-size:22px; font-weight:650; letter-spacing:-.5px; }
.rate .of { font-size:13px; color:var(--muted); font-weight:400; }
.bar { display:flex; height:6px; border-radius:3px; overflow:hidden; margin:10px 0 8px;
       background:#21262d; }
.bar i { display:block; height:100%; }
.legend { display:flex; gap:10px; flex-wrap:wrap; font-size:12px; color:var(--muted); }
.dot { display:inline-block; width:8px; height:8px; border-radius:2px; margin-right:4px; }
.s-success { background:var(--ok); } .s-fail { background:var(--bad); }
.s-timeout { background:var(--warn); } .s-error { background:#a371f7; }
.layout { display:grid; grid-template-columns:260px 1fr; gap:22px; align-items:start; }
.list { background:var(--panel); border:1px solid var(--line); border-radius:8px;
        max-height:72vh; overflow:auto; }
.list button { width:100%; text-align:left; background:none; border:0;
               border-bottom:1px solid var(--line); color:var(--text); padding:9px 12px;
               cursor:pointer; font:inherit; display:flex; gap:8px; align-items:center; }
.list button:hover { background:#1f2630; }
.list button[aria-current="true"] { background:#1f6feb33; }
video { width:100%; background:#000; border:1px solid var(--line); border-radius:8px;
        image-rendering:pixelated; }
.detail { background:var(--panel); border:1px solid var(--line); border-radius:8px;
          padding:16px; }
.facts { display:grid; grid-template-columns:repeat(auto-fit, minmax(150px,1fr));
         gap:12px; margin:14px 0 0; }
.fact span { display:block; color:var(--muted); font-size:12px; }
.fact b { font-weight:600; }
.err { margin-top:14px; background:#2d1619; border:1px solid #5c2326; color:#ffb4ab;
       border-radius:6px; padding:10px 12px; font-family:ui-monospace, monospace;
       font-size:12px; white-space:pre-wrap; }
.nav { display:flex; gap:8px; margin-top:14px; }
.nav button { background:#21262d; border:1px solid var(--line); color:var(--text);
              border-radius:6px; padding:7px 14px; cursor:pointer; font:inherit; }
.nav button:disabled { opacity:.4; cursor:default; }
.filters { display:flex; gap:6px; padding:10px 12px; border-bottom:1px solid var(--line);
           flex-wrap:wrap; }
.filters button { padding:4px 9px; font-size:12px; border-radius:99px; }
.filters button[aria-pressed="true"] { background:#1f6feb33; border-color:var(--info); }
"""

INDEX_HTML = """<!doctype html>
<meta charset="utf-8"><title>Baseline rollouts</title>
<link rel="stylesheet" href="assets/style.css">
<header>
  <h1>Baseline rollouts</h1>
  <span class="sub">Held-out episodes, as the frozen controller observed them.</span>
</header>
<main id="main">Loading…</main>
<script src="assets/app.js"></script>
<script>renderIndex();</script>
"""

TASK_HTML = """<!doctype html>
<meta charset="utf-8"><title>Rollout</title>
<link rel="stylesheet" href="assets/style.css">
<header>
  <h1 id="title">Rollout</h1>
  <span class="sub" id="subtitle"></span>
  <span class="sub"><a href="index.html">&larr; all tasks</a></span>
</header>
<main id="main">Loading…</main>
<script src="assets/app.js"></script>
<script>renderTask();</script>
"""

APP_JS = """
const OUTCOMES = ['success', 'fail', 'timeout', 'error'];
const pct = (v) => v === null || v === undefined ? '--' : (100 * v).toFixed(1) + '%';

function bar(counts, scored) {
  if (!scored) return '<div class="bar"></div>';
  const parts = OUTCOMES.map((name) => {
    const share = (100 * (counts[name] || 0)) / scored;
    return share ? `<i class="s-${name}" style="width:${share}%"></i>` : '';
  }).join('');
  return `<div class="bar">${parts}</div>`;
}

function legend(counts) {
  return '<div class="legend">' + OUTCOMES.filter((n) => counts[n])
    .map((n) => `<span><i class="dot s-${n}"></i>${n} ${counts[n]}</span>`).join('') + '</div>';
}

async function renderIndex() {
  const index = await (await fetch('data/index.json')).json();
  const main = document.getElementById('main');
  if (!index.studies.length) { main.textContent = 'No scored episodes yet.'; return; }
  main.innerHTML = index.studies.map((study) => {
    const cards = study.tasks.map((task) => `
      <a class="card" href="task.html?method=${study.method}&setting=${study.setting}&task=${encodeURIComponent(task.task)}">
        <div class="name">${task.task}</div>
        <div class="rate">${pct(task.success_rate)}
          <span class="of">${task.counts.success}/${task.scored}</span></div>
        ${bar(task.counts, task.scored)}
        ${legend(task.counts)}
      </a>`).join('');
    return `<section><h2>${study.method} &middot; ${study.setting}
      <span class="meta">${study.successes}/${study.scored} held-out episodes
      &middot; ${pct(study.success_rate)}</span></h2>
      <div class="cards">${cards}</div></section>`;
  }).join('');
}

async function renderTask() {
  const q = new URLSearchParams(location.search);
  const [method, setting, task] = [q.get('method'), q.get('setting'), q.get('task')];
  const data = await (await fetch(`data/${method}/${setting}/${encodeURIComponent(task)}.json`)).json();
  document.getElementById('title').textContent = task;
  document.getElementById('subtitle').textContent =
    `${method} · ${setting} · ${data.summary.counts.success}/${data.summary.scored} ` +
    `(${pct(data.summary.success_rate)}) · cameras: ${data.cameras.join(' | ')}`;

  let filter = 'all';
  let current = 0;
  const main = document.getElementById('main');
  main.innerHTML = `<div class="layout">
    <div class="list"><div class="filters" id="filters"></div><div id="items"></div></div>
    <div class="detail">
      <video id="player" controls autoplay loop muted playsinline></video>
      <div class="facts" id="facts"></div>
      <div id="error"></div>
      <div class="nav">
        <button id="prev">&larr; previous</button>
        <button id="next">next &rarr;</button>
      </div>
    </div></div>`;

  const visible = () => data.episodes.filter((e) => filter === 'all' || e.status === filter);

  function drawFilters() {
    const names = ['all', ...OUTCOMES.filter((n) => data.summary.counts[n])];
    document.getElementById('filters').innerHTML = names.map((n) => {
      const count = n === 'all' ? data.summary.scored : data.summary.counts[n];
      return `<button data-f="${n}" aria-pressed="${filter === n}">${n} ${count}</button>`;
    }).join('');
    document.querySelectorAll('#filters button').forEach((button) => {
      button.onclick = () => { filter = button.dataset.f; current = 0; draw(); };
    });
  }

  function draw() {
    const rows = visible();
    drawFilters();
    document.getElementById('items').innerHTML = rows.map((episode, i) => `
      <button data-i="${i}" aria-current="${i === current}">
        <i class="dot s-${episode.status}"></i>
        <span>layout ${String(episode.layout).padStart(3, '0')}</span>
        <span style="margin-left:auto;color:var(--muted)">${episode.status || '--'}</span>
      </button>`).join('');
    document.querySelectorAll('#items button').forEach((button) => {
      button.onclick = () => { current = Number(button.dataset.i); draw(); };
    });
    const episode = rows[current];
    const player = document.getElementById('player');
    if (!episode) { player.removeAttribute('src'); return; }
    if (episode.video) { player.src = episode.video; player.load(); }
    else { player.removeAttribute('src'); }
    document.getElementById('facts').innerHTML = [
      ['outcome', episode.status || '--'],
      ['layout', String(episode.layout).padStart(3, '0')],
      ['native steps', `${episode.steps ?? '--'} / ${episode.step_limit ?? '--'}`],
      ['observed frames', episode.frames ?? 'cached'],
    ].map(([k, v]) => `<div class="fact"><span>${k}</span><b>${v}</b></div>`).join('');
    document.getElementById('error').innerHTML = episode.error_message
      ? `<div class="err">${episode.error_message}</div>`
      : (episode.video ? '' : '<div class="err">No video for this episode.</div>');
    document.getElementById('prev').disabled = current === 0;
    document.getElementById('next').disabled = current >= rows.length - 1;
    const active = document.querySelector('#items button[aria-current="true"]');
    if (active) active.scrollIntoView({ block: 'nearest' });
  }

  document.getElementById('prev').onclick = () => { if (current > 0) { current--; draw(); } };
  document.getElementById('next').onclick = () => {
    if (current < visible().length - 1) { current++; draw(); }
  };
  document.addEventListener('keydown', (event) => {
    if (event.key === 'ArrowLeft') document.getElementById('prev').click();
    if (event.key === 'ArrowRight') document.getElementById('next').click();
  });
  draw();
}
"""


def write_static(site):
    assets = Path(site) / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "style.css").write_text(STYLE)
    (assets / "app.js").write_text(APP_JS)
    (Path(site) / "index.html").write_text(INDEX_HTML)
    (Path(site) / "task.html").write_text(TASK_HTML)


def serve(site=SITE_ROOT, port=8900, host="127.0.0.1"):
    """Serve the site with range requests, so a video can be scrubbed.

    Python's own static handler answers every request with the whole file, which
    a browser treats as an unseekable stream.
    """
    import functools
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    class RangeHandler(SimpleHTTPRequestHandler):
        def send_head(self):
            header = self.headers.get("Range")
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", header or "")
            if not match:
                return super().send_head()
            path = self.translate_path(self.path)
            if not os.path.isfile(path):
                return super().send_head()
            size = os.path.getsize(path)
            start, end = match.group(1), match.group(2)
            if start == "":
                start, end = max(0, size - int(end or 0)), size - 1
            else:
                start, end = int(start), (int(end) if end else size - 1)
            end = min(end, size - 1)
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return None
            stream = open(path, "rb")
            stream.seek(start)
            self.send_response(206)
            self.send_header("Content-Type", self.guess_type(path))
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            return _Window(stream, end - start + 1)

        def end_headers(self):
            self.send_header("Cache-Control", "no-cache")
            super().end_headers()

        def log_message(self, *_):
            pass

    class _Window:
        """A file restricted to the requested byte range."""

        def __init__(self, stream, remaining):
            self.stream, self.remaining = stream, remaining

        def read(self, size=-1):
            if self.remaining <= 0:
                return b""
            size = self.remaining if size < 0 else min(size, self.remaining)
            data = self.stream.read(size)
            self.remaining -= len(data)
            return data

        def close(self):
            self.stream.close()

    handler = functools.partial(RangeHandler, directory=str(site))
    server = ThreadingHTTPServer((host, port), handler)
    print(f"serving {site} at http://{host}:{port}", flush=True)
    server.serve_forever()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    builder = sub.add_parser("build", help="Encode rollout videos and write the site")
    builder.add_argument("--method", action="append", dest="methods")
    builder.add_argument("--setting", action="append", dest="settings")
    builder.add_argument("--workers", type=int, default=24)
    builder.add_argument("--force", action="store_true", help="Re-encode existing videos")
    builder.add_argument("--site", default=str(SITE_ROOT))

    server = sub.add_parser("serve", help="Serve the built site")
    server.add_argument("--port", type=int, default=8900)
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--site", default=str(SITE_ROOT))

    args = parser.parse_args(argv)
    if args.command == "build":
        if not shutil.which("ffmpeg"):
            raise SystemExit("ffmpeg is required to encode rollouts")
        index = build(methods=args.methods, settings=args.settings, workers=args.workers,
                      force=args.force, site=Path(args.site))
        print(json.dumps({"site": args.site,
                          "studies": [(s["method"], s["setting"], s["scored"])
                                      for s in index["studies"]]}, indent=1))
    elif args.command == "serve":
        serve(site=Path(args.site), port=args.port, host=args.host)
    return 0


if __name__ == "__main__":
    sys.exit(main())
