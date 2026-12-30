"""Locate and analyse the conditioning video frames saved for this run."""
import glob
import json
import os
import re
import time

import numpy as np

from util import log, short, walk, numlist, is_num

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
SEARCH_ROOTS = ["/workspace/runtime/autonomous_controller/runs", "/workspace/runtime", "/workspace/output"]


def _natkey(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def list_sequences():
    """Return list of (seq_dir, manifest_path or None, mtime)."""
    seqs = {}
    for root in SEARCH_ROOTS:
        if not os.path.isdir(root):
            continue
        for pat in ("*/frames/*/manifest.json", "*/frames/manifest.json", "frames/*/manifest.json",
                    "*/*/frames/*/manifest.json", "**/manifest.json"):
            try:
                for m in glob.glob(os.path.join(root, pat), recursive=("**" in pat)):
                    d = os.path.dirname(m)
                    if "demonstrations" in m:
                        continue
                    seqs[d] = (m, os.path.getmtime(m))
            except Exception:
                pass
        if seqs:
            break
    if not seqs:
        # directories containing images under */frames/*
        for root in SEARCH_ROOTS[:1]:
            for d in glob.glob(os.path.join(root, "*", "frames", "*")):
                if os.path.isdir(d):
                    seqs[d] = (None, os.path.getmtime(d))
    return [(d, m, t) for d, (m, t) in seqs.items()]


def parse_manifest(seq_dir, manifest_path):
    """Return list of frames: dicts {idx, front, wrist, state}."""
    frames = []
    man = None
    if manifest_path:
        try:
            with open(manifest_path) as f:
                man = json.load(f)
        except Exception as e:
            log("manifest read error", e)
    if man is not None:
        # Gather dicts that contain image paths
        entries = []
        seen = set()

        def visit(obj, ctxkey=""):
            if isinstance(obj, dict):
                imgs = {}
                for k, v in obj.items():
                    if isinstance(v, str) and v.lower().endswith(IMG_EXT):
                        imgs[str(k)] = v
                    elif isinstance(v, dict):
                        for kk, vv in v.items():
                            if isinstance(vv, str) and vv.lower().endswith(IMG_EXT):
                                imgs[str(k) + "/" + str(kk)] = vv
                            elif isinstance(vv, dict):
                                for k3, v3 in vv.items():
                                    if isinstance(v3, str) and v3.lower().endswith(IMG_EXT):
                                        imgs[str(k) + "/" + str(kk) + "/" + str(k3)] = v3
                if imgs:
                    entries.append((obj, imgs))
                    for v in obj.values():
                        if isinstance(v, list):
                            visit(v, ctxkey)
                    return
                for k, v in obj.items():
                    visit(v, str(k))
            elif isinstance(obj, list):
                for v in obj:
                    if isinstance(v, str) and v.lower().endswith(IMG_EXT):
                        entries.append(({}, {ctxkey: v}))
                    else:
                        visit(v, ctxkey)

        visit(man)
        for order, (obj, imgs) in enumerate(entries):
            fr = {"order": order, "idx": None, "front": None, "wrist": None, "state": None,
                  "front_depth": None}
            for k in ("index", "frame", "frame_index", "i", "step", "t", "frame_id"):
                if k in obj and is_num(obj[k]):
                    fr["idx"] = float(obj[k])
                    break
            for k, v in imgs.items():
                key = (k + " " + v).lower()
                if "depth" in key or "seg" in key:
                    if "front" in key:
                        fr["front_depth"] = v
                    continue
                if "wrist" in key or "hand" in key:
                    fr["wrist"] = fr["wrist"] or v
                elif "front" in key or "base" in key or "third" in key or "agentview" in key:
                    fr["front"] = fr["front"] or v
                elif fr["front"] is None and len(imgs) == 1:
                    fr["front"] = v
            # state
            for _, k, v in walk(obj):
                if isinstance(k, str) and any(s in k.lower() for s in ("state", "proprio")):
                    nl = numlist(v, 8)
                    if nl:
                        fr["state"] = nl
                        break
            frames.append(fr)
    if not frames:
        files = []
        for ext in IMG_EXT:
            files += glob.glob(os.path.join(seq_dir, "**", "*" + ext), recursive=True)
        files = sorted(files, key=_natkey)
        for i, fpath in enumerate(files):
            low = fpath.lower()
            if "depth" in low or "seg" in low:
                continue
            fr = {"order": i, "idx": None, "front": None, "wrist": None, "state": None}
            if "wrist" in os.path.basename(low) or "/wrist" in low:
                fr["wrist"] = fpath
            else:
                fr["front"] = fpath
            frames.append(fr)
    # Resolve paths
    for fr in frames:
        for cam in ("front", "wrist", "front_depth"):
            p = fr.get(cam)
            if p is None:
                continue
            up1 = os.path.dirname(seq_dir)
            up2 = os.path.dirname(up1)
            cands = [p, os.path.join(seq_dir, p), os.path.join("/workspace", p), os.path.join(up1, p),
                     os.path.join(up2, p), os.path.join(seq_dir, os.path.basename(p))]
            found = next((c for c in cands if os.path.isfile(c)), None)
            if found is None:
                g = glob.glob(os.path.join(seq_dir, "**", os.path.basename(p)), recursive=True)
                found = g[0] if g else None
            fr[cam] = found
    # Merge entries that are per-camera into per-frame by idx if needed
    if frames and all(fr["idx"] is not None for fr in frames):
        frames.sort(key=lambda f: (f["idx"], f["order"]))
    return frames, man


def find_conditioning_video(wait_s=20.0, hint_paths=()):
    """Return (frames_front_list[np arrays], states list, info) for the best reset sequence."""
    t0 = time.time()
    seqs = []
    extra = []
    for hp in hint_paths:
        for base in ("", "/workspace"):
            cand = os.path.join(base, hp) if base else hp
            if cand.endswith("manifest.json") and os.path.isfile(cand):
                extra.append((os.path.dirname(cand), cand, os.path.getmtime(cand)))
            elif os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "manifest.json")):
                mp = os.path.join(cand, "manifest.json")
                extra.append((cand, mp, os.path.getmtime(mp)))
    if extra:
        log("video: hint sequences", [e[0] for e in extra])
    while True:
        seqs = list_sequences() + extra
        if seqs or time.time() - t0 > wait_s:
            break
        time.sleep(2.0)
    log("video: %d candidate sequences" % len(seqs))
    # keep only sequences of the newest run directory (this run), unless hinted explicitly
    try:
        def run_of(d):
            parts = d.split(os.sep)
            if "runs" in parts:
                i = parts.index("runs")
                if i + 1 < len(parts):
                    return os.sep.join(parts[:i + 2])
            return d
        env_hint = None
        for k, v in os.environ.items():
            if isinstance(v, str) and "/runs/" in v:
                env_hint = run_of(v.rstrip("/"))
                log("env hint", k, v)
        groups = {}
        for sq in seqs:
            groups.setdefault(run_of(sq[0]), []).append(sq)
        if len(groups) > 1:
            if env_hint and env_hint in groups:
                keep = env_hint
            else:
                keep = max(groups, key=lambda g: max(x[2] for x in groups[g]))
            log("video: %d run groups; using %s" % (len(groups), keep))
            seqs = groups[keep] + [e for e in extra if e not in groups[keep]]
    except Exception as e:
        log("run grouping error", e)
    best = None
    for d, m, mt in sorted(seqs, key=lambda s: s[2]):
        try:
            frames, man = parse_manifest(d, m)
        except Exception as e:
            log("parse_manifest error", d, e)
            continue
        nf = sum(1 for f in frames if f.get("front"))
        name = os.path.basename(d).lower()
        score = nf + (1000 if any(s in name for s in ("reset", "condition", "video", "start")) else 0)
        log("  seq %s manifest=%s frames=%d front=%d states=%d score=%d" % (
            d, bool(m), len(frames), nf, sum(1 for f in frames if f.get("state")), score))
        if man is not None and best is None:
            log("  manifest sample:", short(man, 1500))
        if nf > 0 and (best is None or score > best[0]):
            best = (score, d, frames, man)
    if best is None:
        # video files?
        for d, m, mt in sorted(seqs, key=lambda s: s[2]):
            vids = []
            for ext in (".mp4", ".avi", ".webm", ".mkv", ".mov"):
                vids += glob.glob(os.path.join(d, "**", "*" + ext), recursive=True)
            vids = [v for v in vids if "wrist" not in os.path.basename(v).lower()]
            if vids:
                imgs = read_video_file(sorted(vids, key=lambda v: ("front" not in v.lower(), v))[0])
                if len(imgs) >= 3:
                    log("video: read %d frames from video file in %s" % (len(imgs), d))
                    return {"dir": d, "front": imgs, "states": [None] * len(imgs), "manifest": None}
        return None
    _, d, frames, man = best
    log("video: chose sequence", d)
    import cv2
    imgs, states, wrists = [], [], []
    for fr in frames:
        if not fr.get("front"):
            continue
        a = cv2.imread(fr["front"], cv2.IMREAD_COLOR)
        if a is None:
            continue
        imgs.append(a[:, :, ::-1].copy())
        states.append(fr.get("state"))
    log("video: loaded %d front frames, shape %s" % (len(imgs), imgs[0].shape if imgs else None))
    return {"dir": d, "front": imgs, "states": states, "manifest": man}


def read_video_file(path, max_frames=400):
    import cv2
    imgs = []
    try:
        cap = cv2.VideoCapture(path)
        while len(imgs) < max_frames:
            ok, fr = cap.read()
            if not ok:
                break
            imgs.append(fr[:, :, ::-1].copy())
        cap.release()
    except Exception as e:
        log("read_video_file error", e)
    return imgs


def extra_paths_from_json(objs):
    """Strings in replies that look like frame/manifest paths."""
    out = []
    for j in objs:
        for _, k, v in walk(j):
            if isinstance(v, str) and ("/" in v) and len(v) < 400 and (
                    v.endswith("manifest.json") or "frames" in v or v.lower().endswith(IMG_EXT)):
                out.append(v)
    return out


# ---------------------------------------------------------------- analysis
def grasp_events(states):
    """From per-frame 8-D states detect grasp/release events. Returns list of (kind, xy, frame)."""
    st = [s for s in states if s is not None]
    if len(st) < 5:
        return []
    S = np.array(st, float)
    f = S[:, 6] + S[:, 7]
    fmax = float(np.max(f))
    fmin = float(np.min(f))
    if fmax - fmin < 0.12 * max(abs(fmax), 1e-6):
        return []
    closed = f < fmax - 0.3 * (fmax - fmin)
    ev = []
    for i in range(1, len(f)):
        if closed[i] and not closed[i - 1]:
            # settle point a few frames later
            j = min(len(f) - 1, i + 2)
            ev.append(("grasp", S[j, :3].copy(), i, float(f[min(len(f) - 1, i + 4)]) / max(fmax, 1e-9)))
        elif not closed[i] and closed[i - 1]:
            ev.append(("release", S[i - 1, :3].copy(), i, float(f[i]) / max(fmax, 1e-9)))
    return ev


def target_from_events(ev):
    """Follow the first grasped cube through the events; return final xy or None."""
    tgt = None
    holding = False
    for kind, p, i, fw in ev:
        if kind == "grasp":
            if fw < 0.08:  # closed on nothing (fraction of open width)
                continue
            if tgt is None:
                tgt = p[:2].copy()
                holding = True
            elif np.linalg.norm(p[:2] - tgt) < 0.04:
                holding = True
            else:
                holding = False
        elif kind == "release" and holding:
            tgt = p[:2].copy()
            holding = False
    return tgt


def region_disturbance(frames, pix_lists, final_img=None, transpose=False, thr=18.0):
    """For each object pixel list (u,v), count frames whose region differs from the last frame."""
    if not frames:
        return None
    last = frames[-1].astype(np.float32) if final_img is None else final_img.astype(np.float32)
    first = frames[0].astype(np.float32)
    Hh, Ww = last.shape[:2]
    res = []
    for pix in pix_lists:
        us = np.array([p[0] for p in pix], int)
        vs = np.array([p[1] for p in pix], int)
        if transpose:
            rr, cc = us, vs
        else:
            rr, cc = vs, us
        rr = np.clip(rr, 0, Hh - 1)
        cc = np.clip(cc, 0, Ww - 1)
        cnt_last, cnt_first, last_t, total = 0, 0, -1, 0.0
        dfirst = float(np.abs(first[rr, cc] - last[rr, cc]).mean())
        for t, fr in enumerate(frames):
            a = fr.astype(np.float32)
            if a.shape != last.shape:
                continue
            dl = float(np.abs(a[rr, cc] - last[rr, cc]).mean())
            total += dl
            if dl > thr:
                cnt_last += 1
                last_t = t
        res.append({"cnt": cnt_last, "last_t": last_t, "total": total, "d_first_last": dfirst})
    return res


def region_tablelike(frames, pix_lists, transpose=False, frac_thr=0.5):
    """For each object region count frames where most region pixels look like the surrounding table
    (cube absent from its final spot); arm occlusion looks different from table."""
    if not frames:
        return None
    last = frames[-1].astype(np.float32)
    Hh, Ww = last.shape[:2]
    allmask = np.zeros((Hh, Ww), bool)
    regs = []
    for pix in pix_lists:
        us = np.array([p[0] for p in pix], int)
        vs = np.array([p[1] for p in pix], int)
        rr, cc = (us, vs) if transpose else (vs, us)
        rr = np.clip(rr, 0, Hh - 1); cc = np.clip(cc, 0, Ww - 1)
        regs.append((rr, cc))
        allmask[rr, cc] = True
    import cv2
    allmask_d = cv2.dilate(allmask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    res = []
    for rr, cc in regs:
        r0, r1 = max(0, rr.min() - 8), min(Hh, rr.max() + 9)
        c0, c1 = max(0, cc.min() - 8), min(Ww, cc.max() + 9)
        ring = np.zeros((Hh, Ww), bool)
        ring[r0:r1, c0:c1] = True
        ring &= ~allmask_d
        rp = last[ring]
        if len(rp) < 10:
            res.append({"cnt_table": 0, "max_frac": 0.0})
            continue
        mu = np.median(rp, axis=0)
        sd = float(np.median(np.linalg.norm(rp - mu, axis=1)))
        thr = max(25.0, 3.0 * sd)
        # the region in the final frame must NOT look like table (sanity)
        fin_frac = float((np.linalg.norm(last[rr, cc] - mu, axis=1) < thr).mean())
        cnt, mx = 0, 0.0
        for fr in frames:
            a = fr.astype(np.float32)
            if a.shape != last.shape:
                continue
            frac = float((np.linalg.norm(a[rr, cc] - mu, axis=1) < thr).mean())
            mx = max(mx, frac)
            if frac > max(frac_thr, fin_frac + 0.3):
                cnt += 1
        res.append({"cnt_table": cnt, "max_frac": round(mx, 3), "fin_frac": round(fin_frac, 3),
                    "thr": round(thr, 1)})
    return res
