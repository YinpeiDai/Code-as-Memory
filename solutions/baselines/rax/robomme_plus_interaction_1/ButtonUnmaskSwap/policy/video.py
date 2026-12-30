"""Find conditioning-video frames (if any are reachable) and track cubes/bins through them in 2D."""
import glob, json, os, re
import numpy as np
from obsparse import load_path, walk
from percept import color_score, lab, label
from track import Tracker

IMG_RE = re.compile(r"\.(png|jpg|jpeg|webp)$", re.I)


def _is_front(path):
    p = path.lower()
    if "depth" in p or "wrist" in p or "hand" in p or "mask" in p or "seg" in p:
        return False
    return True


def candidate_paths(meta, log=print):
    found = []
    try:
        for p, v in walk(meta):
            if isinstance(v, str) and len(v) < 500 and (IMG_RE.search(v) or v.endswith("manifest.json")):
                found.append(v)
            elif isinstance(v, str) and len(v) < 500 and ("frames" in v or "video" in v.lower()) and "/" in v:
                found.append(v)
    except Exception:
        pass
    return found


def frames_from_manifest(mpath, log=print):
    try:
        with open(mpath) as f:
            man = json.load(f)
    except Exception:
        return []
    base = os.path.dirname(mpath)
    items = []
    for p, v in walk(man):
        if isinstance(v, str) and IMG_RE.search(v):
            ps = "/".join(map(str, p))
            full = v if os.path.isabs(v) else (os.path.join(base, v) if os.path.exists(os.path.join(base, v)) else os.path.join("/workspace", v))
            items.append((ps, full))
    out = [full for ps, full in items if _is_front(ps + " " + full)]
    return out


def find_video_frames(meta, log=print):
    seqs = []
    # 1) paths in reply meta
    for s in candidate_paths(meta, log):
        full = s if os.path.isabs(s) else os.path.join("/workspace", s)
        if full.endswith("manifest.json") and os.path.isfile(full):
            fr = frames_from_manifest(full, log)
            if fr:
                seqs.append(("meta-manifest:" + full, fr))
        elif os.path.isdir(full):
            fr = sorted([q for q in glob.glob(os.path.join(full, "**", "*"), recursive=True) if IMG_RE.search(q) and _is_front(q)])
            if fr:
                seqs.append(("meta-dir:" + full, fr))
    # 2) run frames directories
    pattern = os.environ.get("BUS_TEST_VIDEO_GLOB") or "/workspace/runtime/autonomous_controller/runs/*/frames"
    roots = sorted(glob.glob(pattern), key=lambda d: os.path.getmtime(d), reverse=True)
    for r in roots[:2]:
        mans = sorted(glob.glob(os.path.join(r, "**", "manifest.json"), recursive=True))
        for m in mans:
            fr = frames_from_manifest(m, log)
            if fr:
                seqs.append(("run-manifest:" + m, fr))
        if not mans:
            fr = sorted([q for q in glob.glob(os.path.join(r, "**", "*"), recursive=True) if IMG_RE.search(q) and _is_front(q)])
            if fr:
                seqs.append(("run-dir:" + r, fr))
    for name, fr in seqs:
        log("video candidate %s: %d frames, first=%s" % (name, len(fr), fr[0] if fr else None))
    # prefer sequences that look like reset/conditioning
    def pri(item):
        n = item[0].lower()
        return (("reset" in n) or ("condition" in n) or ("video" in n) or ("initial" in n), len(item[1]))
    seqs.sort(key=pri, reverse=True)
    return seqs


def load_frames(paths, shape, maxn=400):
    out = []
    if len(paths) > maxn:
        idx = np.linspace(0, len(paths) - 1, maxn).astype(int)
        paths = [paths[i] for i in idx]
    for p in paths:
        a = load_path(p)
        if a is None or a.ndim != 3:
            continue
        a = a[..., :3]
        if a.shape[:2] != tuple(shape):
            continue
        out.append(a.astype(np.uint8))
    return out


def detect2d(img, cube_names, bin_lab, bin_area, excl, bin_thr=20.0, table_lab=None):
    """Return (bin dets list of dict(p, mask, area), cube dict colour->centroid)."""
    cubes = {}
    for cn in cube_names:
        sc = color_score(img, cn) > 0.5
        sc &= ~excl
        lb, n = label(sc)
        best = None
        for i in range(1, n + 1):
            m = lb == i
            a = int(m.sum())
            if a >= 6 and (best is None or a > best[0]):
                vv, uu = np.nonzero(m)
                best = (a, np.array([uu.mean(), vv.mean()]))
        if best is not None:
            cubes[cn] = best[1]
    dets = []
    if bin_lab is not None:
        L = lab(img.astype(float))
        dm = np.linalg.norm(L - bin_lab, axis=-1) < bin_thr
        if table_lab is not None:
            dm &= np.linalg.norm(L - table_lab, axis=-1) > 12
        dm &= ~excl
        lb, n = label(dm)
        for i in range(1, n + 1):
            m = lb == i
            a = int(m.sum())
            if a >= max(8, 0.3 * bin_area) and a <= 6.0 * bin_area:
                vv, uu = np.nonzero(m)
                dets.append(dict(p=np.array([uu.mean(), vv.mean()]), mask=m, area=a, pix=np.stack([uu, vv], 1).astype(float)))
    return dets, cubes


def split_merged(dets, preds, single_area):
    """Split a detection containing >=2 predicted tracks into k parts by k-means seeded at predictions."""
    out = []
    for d in dets:
        m = d["mask"]
        H, W = m.shape
        inside = []
        for k, p in enumerate(preds):
            u, v = int(round(p[0])), int(round(p[1]))
            u0, u1 = max(0, u - 3), min(W, u + 4)
            v0, v1 = max(0, v - 3), min(H, v + 4)
            if u1 > u0 and v1 > v0 and m[v0:v1, u0:u1].any():
                inside.append(k)
        kk = len(inside)
        if kk >= 2 and d["area"] > 1.25 * single_area:
            X = d["pix"]
            C = np.array([preds[k] for k in inside], float)
            for _ in range(8):
                lbl = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), 1)
                for j in range(kk):
                    if (lbl == j).any():
                        C[j] = X[lbl == j].mean(0)
            for j in range(kk):
                sel = lbl == j
                if sel.sum() < 4:
                    continue
                mm = np.zeros_like(m)
                pts = X[sel].astype(int)
                mm[pts[:, 1], pts[:, 0]] = True
                out.append(dict(p=C[j].copy(), mask=mm, area=int(sel.sum()), pix=X[sel], split=True))
        else:
            out.append(d)
    return out


def _cover_fn(tr, p):
    e = tr.get("extra")
    if not e or "mask" not in e:
        return False
    m = e["mask"]
    H, W = m.shape
    u, v = int(round(p[0])), int(round(p[1]))
    u0, u1 = max(0, u - 3), min(W, u + 4)
    v0, v1 = max(0, v - 3), min(H, v + 4)
    return u1 > u0 and v1 > v0 and bool(m[v0:v1, u0:u1].any())


def track_video(frames, cube_names, bin_lab, bin_area, bin_r_px, excl, table_lab=None, expected=None, log=print):
    """Run a 2D tracker through the frames. Returns tracker (in pixel space) or None."""
    if not frames:
        return None
    trk = Tracker(gate=max(14.0, 1.3 * bin_r_px), cover_r=max(8.0, 0.9 * bin_r_px), vanish_frames=2,
                  move_eps=0.8, log=log, name="video", expected=expected, cover_fn=_cover_fn)
    nb_hist = []
    single = float(bin_area)
    areas = []
    for k, img in enumerate(frames):
        dets, cubes = detect2d(img, cube_names, bin_lab, bin_area, excl, table_lab=table_lab)
        if trk.initialized():
            preds = [tr["p"] + tr["v"] for tr in trk.tracks]
            dets = split_merged(dets, preds, single)
        nb_hist.append(len(dets))
        if expected is not None and len(dets) == expected:
            areas.extend([d["area"] for d in dets])
            if len(areas) >= 3 * expected:
                single = float(np.median(areas[-6 * expected:]))
        if not trk.initialized():
            want = expected if expected else 2
            if len(dets) >= want and len(nb_hist) >= 2 and nb_hist[-2] == len(dets):
                trk.init_bins([d["p"] for d in dets], extra=dets)
                log("video: init %d bins at frame %d" % (len(dets), k))
            trk.update([], cubes, t=k)
            continue
        trk.update([d["p"] for d in dets], cubes, t=k, extras=dets)
    log("video: det counts %s" % (nb_hist[:: max(1, len(nb_hist) // 60)],))
    log("video: cubes seen %s" % {c: (np.round(v["p"], 1).tolist(), v["seen"], v["label_bin"]) for c, v in trk.cubes.items()})
    log("video: tracks %s" % trk.summary())
    return trk
