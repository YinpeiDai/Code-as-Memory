"""Locate and load the conditioning video (demo) frames: states and image files."""
import glob
import json
import os
import re

import numpy as np

import parse

RUNS_ROOT = "/workspace/runtime/autonomous_controller/runs"
WORKSPACE = "/workspace"
IMG_EXT = (".png", ".jpg", ".jpeg", ".npy", ".npz", ".tif", ".tiff")


def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def classify(keypath, s):
    text = (parse.path_str(keypath) + "/" + s).lower()
    cam = "front" if "front" in text else ("wrist" if "wrist" in text else None)
    if "depth" in text:
        kind = "depth"
    elif "seg" in text or "mask" in text:
        kind = "seg"
    else:
        kind = "rgb"
    return cam, kind


def frame_files(frame):
    files = {}
    for path, v in parse.walk(frame):
        if isinstance(v, str) and v.lower().endswith(IMG_EXT):
            cam, kind = classify(path, v)
            key = "%s_%s" % (cam or "unknown", kind)
            files.setdefault(key, v)
    return files


def frames_from_doc(doc, origin):
    """Best list of frame dicts within a JSON doc."""
    best = None
    best_score = 0
    for path, v in parse.walk(doc):
        if isinstance(v, dict) and len(v) >= 2 and sum(isinstance(x, dict) for x in v.values()) >= 2 \
                and sum(any(ch.isdigit() for ch in str(k)) for k in v) >= len(v) // 2 + 1:
            v = [v[k] for k in sorted(v, key=lambda k: natural_key(str(k)))]
        if isinstance(v, list) and len(v) >= 2 and sum(isinstance(x, dict) for x in v) >= 2:
            dicts = [x for x in v if isinstance(x, dict)]
            n_state = sum(parse.find_state(x) is not None for x in dicts)
            n_img = sum(bool(frame_files(x)) for x in dicts)
            score = 3 * n_state + n_img
            if score > best_score:
                best_score = score
                best = (path, dicts)
    if best is None:
        return None
    path, dicts = best
    frames = []
    for d in dicts:
        frames.append({"state": parse.find_state(d), "files": frame_files(d), "raw_keys": list(d.keys())[:20]})
    return {"origin": origin, "keypath": parse.path_str(path), "frames": frames}


def resolve(s, base_dir):
    cands = []
    if os.path.isabs(s):
        cands.append(s)
    cands += [os.path.join(base_dir, s), os.path.join(WORKSPACE, s), os.path.join(base_dir, os.path.basename(s))]
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


def load_array(path):
    try:
        if path.endswith(".npy"):
            return np.load(path, allow_pickle=False)
        if path.endswith(".npz"):
            z = np.load(path, allow_pickle=False)
            return z[list(z.keys())[0]]
        with open(path, "rb") as f:
            return parse.decode_image_bytes(f.read())
    except Exception:
        return None


def candidate_docs(reply_jsons, log):
    """Yield (origin, doc, base_dir) for every JSON document that might hold the video."""
    seen = set()
    for i, js in enumerate(reply_jsons):
        yield ("reply%d" % i, js, WORKSPACE)
        for _, s in parse.collect_strings(js, lambda x: x.endswith(".json") or "/frames" in x):
            for p in ([s] if os.path.isabs(s) else [os.path.join(WORKSPACE, s)]):
                if os.path.isdir(p):
                    for q in glob.glob(os.path.join(p, "**", "*.json"), recursive=True)[:400]:
                        seen.add(os.path.realpath(q))
                elif os.path.isfile(p):
                    seen.add(os.path.realpath(p))
    try:
        for q in glob.glob(os.path.join(RUNS_ROOT, "**", "*.json"), recursive=True)[:3000]:
            seen.add(os.path.realpath(q))
    except Exception as e:
        log("glob failed: %r" % e)
    manifests = sorted([p for p in seen if os.path.basename(p) == "manifest.json"], key=natural_key)
    others = sorted([p for p in seen if os.path.basename(p) != "manifest.json"], key=natural_key)
    log("video search: %d manifests, %d other json" % (len(manifests), len(others)))
    for p in manifests[:50]:
        log("  manifest: %s" % p)
    for p in manifests:
        try:
            with open(p) as f:
                yield (p, json.load(f), os.path.dirname(p))
        except Exception as e:
            log("bad manifest %s: %r" % (p, e))
    # directories of per-frame json files
    by_dir = {}
    for p in others:
        by_dir.setdefault(os.path.dirname(p), []).append(p)
    for d, ps in by_dir.items():
        if len(ps) >= 3:
            docs = []
            for p in sorted(ps, key=natural_key)[:2000]:
                try:
                    with open(p) as f:
                        docs.append(json.load(f))
                except Exception:
                    pass
            yield (d + "/*.json", {"frames": docs}, d)
        else:
            for p in ps:
                try:
                    with open(p) as f:
                        yield (p, json.load(f), d)
                except Exception:
                    pass


def list_runs(log, limit=60):
    try:
        n = 0
        for root, dirs, files in os.walk(RUNS_ROOT):
            dirs.sort()
            for fn in sorted(files)[:8]:
                p = os.path.join(root, fn)
                log("  file %s (%d B)" % (p, os.path.getsize(p)))
                n += 1
                if n >= limit:
                    return
            if len(files) > 8:
                log("  ... %d files in %s" % (len(files), root))
    except Exception as e:
        log("list_runs failed %r" % e)


def find_video(reply_jsons, cur_state, log):
    list_runs(log)
    """Return the most plausible demo sequence: dict(origin, frames, base_dir, score) or None."""
    best = None
    for origin, doc, base in candidate_docs(reply_jsons, log):
        try:
            seq = frames_from_doc(doc, origin)
        except Exception as e:
            log("frames_from_doc failed %s: %r" % (origin, e))
            continue
        if not seq or len(seq["frames"]) < 2:
            continue
        seq["base_dir"] = base
        frames = seq["frames"]
        states = [f["state"] for f in frames if f["state"] is not None]
        n_front = sum(any(k.startswith("front") or k.startswith("unknown") for k in f["files"]) for f in frames)
        score = len(states) * 3 + n_front
        low = (origin + " " + json.dumps(parse.summarize(doc, 2000))).lower()
        if any(w in low for w in ("reset", "condition", "video", "demo")):
            score += 20
        match = None
        if states and cur_state is not None:
            match = float(np.linalg.norm(states[-1]["pos"] - cur_state["pos"]))
            seq["near_any"] = float(min(np.linalg.norm(x["pos"] - cur_state["pos"]) for x in states))
            if match < 0.03:
                score += 50
            path_len = sum(float(np.linalg.norm(states[i + 1]["pos"] - states[i]["pos"])) for i in range(len(states) - 1))
            seq["path_len"] = path_len
            if path_len > 0.03:
                score += 30
        seq["last_match"] = match
        seq["score"] = score
        log("video cand %s keypath=%s frames=%d states=%d front=%d match=%s path=%s score=%s files0=%s" % (
            origin, seq["keypath"], len(frames), len(states), n_front, match, seq.get("path_len"), score,
            frames[0]["files"]))
        if best is None or score > best["score"]:
            best = seq
    return best
