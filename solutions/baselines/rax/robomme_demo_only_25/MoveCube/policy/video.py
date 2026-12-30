"""Collect the conditioning-video frames available to the controller."""
import glob
import os
import re

import numpy as np

from robot import load_image_file, is_wrist, is_scene

SEARCH_ROOTS = (os.environ.get("MOVECUBE_FRAME_ROOTS", "").split(":") if os.environ.get("MOVECUBE_FRAME_ROOTS")
                else ["/workspace/runtime/autonomous_controller", "/workspace/runtime"])
EXCLUDE = ("/workspace/runtime/experts", "/workspace/runtime/demonstrations")


def _natkey(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def find_frame_files(t_before=None, log=None):
    files = set()
    for root in SEARCH_ROOTS:
        if not os.path.isdir(root):
            continue
        for ext in ("png", "jpg", "jpeg"):
            for p in glob.glob(os.path.join(root, "**", "*." + ext), recursive=True):
                if p.startswith(EXCLUDE):
                    continue
                files.add(p)
    files = sorted(files)
    if t_before is not None:
        files = [p for p in files if os.path.getmtime(p) <= t_before + 1.0]
    # group by run directory: keep only the most recent run dir
    runs = {}
    for p in files:
        m = re.search(r"/runs/([^/]+)/", p)
        key = m.group(1) if m else os.path.dirname(p)
        runs.setdefault(key, []).append(p)
    if not runs:
        return []
    best = max(runs, key=lambda k: max(os.path.getmtime(p) for p in runs[k]))
    sel = runs[best]
    if log:
        log("frame_files", n_total=len(files), n_runs=len(runs), run=best, n_sel=len(sel),
            sample=sorted(sel, key=_natkey)[:6])
    return sel


def split_video(files, log=None):
    """Return (front_frames, wrist_frames, n_steps_hint) for the conditioning video."""
    files = [p for p in files if "depth" not in os.path.basename(p).lower()]
    files = sorted(files, key=_natkey)
    # Prefer files explicitly marked as the conditioning/demo video.
    marks = ("demo", "video", "condition", "reset", "context")
    marked = [p for p in files if any(m in os.path.basename(p).lower() or m in os.path.dirname(p).lower().split("/")[-1]
                                      for m in marks)]
    use = marked if len(marked) >= 6 else files
    front, wrist, steps = [], [], []
    for p in use:
        name = os.path.basename(p).lower()
        img = load_image_file(p)
        if img is None or img.ndim != 3 or img.shape[0] < 64 or not is_scene(img):
            continue
        if "wrist" in name or "hand" in name:
            cam = "wrist"
        elif "front" in name or "base" in name or "third" in name:
            cam = "front"
        else:
            cam = "wrist" if is_wrist(img) else "front"
        (wrist if cam == "wrist" else front).append(img)
        m = re.search(r"step[_-]?(\d+)", name)
        if m:
            steps.append(int(m.group(1)))
    n_steps = None
    if marked and len(marked) >= 6 and steps:
        n_steps = max(steps)
    if log:
        log("video_split", n_use=len(use), n_marked=len(marked), n_front=len(front), n_wrist=len(wrist),
            n_steps=n_steps)
    return front, wrist, n_steps


def split_images(images):
    images = [a for a in images if is_scene(a)]
    front = [a for a in images if not is_wrist(a)]
    wrist = [a for a in images if is_wrist(a)]
    return front, wrist
