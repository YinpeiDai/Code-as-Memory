"""Conditioning-video discovery and a conservative analysis of the demonstrated insertion.

The benchmark shows a demonstration video before execution ("Insert the peg ... as shown in the video").
The controller looks for those frames on disk (its own run's frames directory, or paths mentioned in
replies), and estimates from the front-camera frames
  * which peg end was inserted (the end whose colour disappears inside the box), and
  * from which side of the box (where the visible rest of the peg sits during the insertion).
Every decision carries a confidence; the controller keeps its default (redder end, peg-side face)
unless the evidence is clear.
"""
import base64
import json
import os
import re
import time

import numpy as np

from ipio import log, walk, decode_image

RUNS_BASE = "/workspace/runtime/autonomous_controller/runs"
IMG_EXT = (".png", ".jpg", ".jpeg", ".npy")
NAME_HINTS = ("reset", "condition", "video", "demo", "context", "prelude", "preview", "prompt", "history")


def _natkey(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def _resolve(p, base):
    if os.path.isabs(p):
        return p
    for b in (base, "/workspace"):
        if b:
            q = os.path.normpath(os.path.join(b, p))
            if os.path.exists(q):
                return q
    return os.path.normpath(os.path.join(base or "/workspace", p))


def _cam_of(s):
    low = s.lower()
    if "wrist" in low or "hand" in low:
        return "wrist"
    if "front" in low or "base" in low or "third" in low or "agent" in low or "main" in low:
        return "front"
    return None


def _skip_name(s):
    low = os.path.basename(s).lower()
    return any(k in low for k in ("depth", "seg", "mask", "normal", "thumb"))


def parse_manifest(mpath):
    """Return ordered [(path, camera_or_None)] listed in a manifest JSON."""
    with open(mpath) as f:
        d = json.load(f)
    base = os.path.dirname(mpath)
    out = []

    def rec(x, cam, kp):
        if isinstance(x, dict):
            c2 = cam
            for ck in ("camera", "cam", "view", "camera_name", "sensor"):
                if isinstance(x.get(ck), str):
                    c2 = _cam_of(x[ck]) or x[ck].lower()
            for k, v in x.items():
                kc = c2
                if isinstance(k, str) and _cam_of(k) and not isinstance(v, (int, float)):
                    kc = _cam_of(k)
                if isinstance(k, str) and any(t in k.lower() for t in ("depth", "seg", "mask")):
                    continue
                rec(v, kc, kp + [str(k)])
        elif isinstance(x, list):
            for v in x:
                rec(v, cam, kp)
        elif isinstance(x, str) and x.lower().endswith(IMG_EXT) and not _skip_name(x):
            c = cam or _cam_of(x) or _cam_of("/".join(kp))
            out.append((_resolve(x, base), c))

    rec(d, None, [])
    return out


def _dir_frames(d):
    try:
        fs = [f for f in os.listdir(d) if f.lower().endswith(IMG_EXT) and not _skip_name(f)]
    except Exception:
        return []
    fs.sort(key=_natkey)
    return [(os.path.join(d, f), _cam_of(f) or _cam_of(d)) for f in fs]


def find_sequences(metas, runs_base=None, max_dirs=400):
    runs_base = runs_base or RUNS_BASE
    """Candidate frame sequences: list of dict(name, frames=[(path, cam)], src, score)."""
    seqs = []
    seen = set()

    def add(name, frames, src):
        frames = [(p, c) for p, c in frames if os.path.isfile(p)]
        key = (name, len(frames))
        if not frames or key in seen:
            return
        seen.add(key)
        low = name.lower()
        score = 2.0 * any(h in low for h in NAME_HINTS)
        seqs.append({"name": name, "frames": frames, "src": src, "score": score})

    # 1) paths mentioned in replies
    for m in metas:
        try:
            for path, v in walk(m):
                if not isinstance(v, str) or len(v) > 600 or "/" not in v:
                    continue
                low = v.lower()
                ps = "/".join(str(x) for x in path)
                if low.endswith(".json") and ("manifest" in low or "frame" in low or "video" in ps):
                    q = _resolve(v, None)
                    if os.path.isfile(q):
                        add(q, parse_manifest(q), "meta-manifest")
                elif any(h in ps or h in low for h in ("video", "condition", "frames", "demo")):
                    q = _resolve(v, None)
                    if os.path.isdir(q):
                        mf = os.path.join(q, "manifest.json")
                        add(q, parse_manifest(mf) if os.path.isfile(mf) else _dir_frames(q), "meta-dir")
        except Exception as ex:
            log("video: meta scan error %r" % ex)
    # 2) the run's frames directory
    try:
        if os.path.isdir(runs_base):
            n = 0
            for root, dirs, files in os.walk(runs_base):
                n += 1
                if n > max_dirs:
                    break
                dirs.sort(key=_natkey)
                if "manifest.json" in files:
                    try:
                        add(root, parse_manifest(os.path.join(root, "manifest.json")), "runs-manifest")
                    except Exception as ex:
                        log("video: manifest error %s %r" % (root, ex))
                imgs = [f for f in files if f.lower().endswith(IMG_EXT)]
                if len(imgs) >= 5 and "manifest.json" not in files:
                    add(root, _dir_frames(root), "runs-dir")
    except Exception as ex:
        log("video: runs scan error %r" % ex)
    return seqs


def _load_img(path):
    if path.lower().endswith(".npy"):
        a = np.load(path)
    else:
        with open(path, "rb") as f:
            a = decode_image(base64.b64encode(f.read()))
    a = np.asarray(a)
    if a.ndim != 3 or a.shape[2] < 3:
        return None
    if a.dtype != np.uint8:
        if a.max() <= 1.0:
            a = (a * 255).clip(0, 255)
        a = a.astype(np.uint8)
    a = a[:, :, :3]
    if a.shape[0] != 256 or a.shape[1] != 256:
        vi = (np.arange(256) * a.shape[0] / 256).astype(int)
        ui = (np.arange(256) * a.shape[1] / 256).astype(int)
        a = a[vi][:, ui]
    return a


def load_front_video(metas, cur_front=None, runs_base=None, max_frames=240, time_budget=60.0):
    """Pick the most plausible conditioning sequence and load its front frames (list of arrays)."""
    t0 = time.time()
    seqs = find_sequences(metas, runs_base)
    for s in seqs[:12]:
        cams = {}
        for _, c in s["frames"]:
            cams[c] = cams.get(c, 0) + 1
        log("video: candidate %s (%s) frames=%d cams=%s score=%.1f" % (s["name"][-90:], s["src"], len(s["frames"]),
                                                                      cams, s["score"]))
    best = None
    for s in seqs:
        fr = [p for p, c in s["frames"] if c in ("front", None)]
        if len(fr) < 6:
            continue
        sc = s["score"] + min(len(fr), 200) / 200.0
        if best is None or sc > best[0]:
            best = (sc, s, fr)
    if best is None:
        log("video: no frame sequence found")
        return None
    s, fr = best[1], best[2]
    if len(fr) > max_frames:
        idx = np.linspace(0, len(fr) - 1, max_frames).astype(int)
        fr = [fr[i] for i in idx]
    imgs = []
    for p in fr:
        if time.time() - t0 > time_budget:
            log("video: load time budget hit")
            break
        try:
            a = _load_img(p)
            if a is not None:
                imgs.append(a)
        except Exception:
            pass
    log("video: loaded %d front frames from %s" % (len(imgs), s["name"][-100:]))
    if len(imgs) < 6:
        return None
    # if the sequence mixes cameras without labels, keep frames that look like the front view
    if cur_front is not None:
        d = np.array([np.abs(a.astype(np.int16) - cur_front.astype(np.int16)).mean() for a in imgs])
        log("video: diff to current front: min=%.1f med=%.1f max=%.1f" % (d.min(), np.median(d), d.max()))
        unlabeled = any(c is None for _, c in s["frames"])
        if unlabeled and d.min() < 10 and np.any(d > 35):
            keep = [a for a, x in zip(imgs, d) if x <= 35]
            log("video: unlabeled cameras; kept %d/%d frames resembling the front view" % (len(keep), len(imgs)))
            imgs = keep
            if len(imgs) < 6:
                return None
    return {"frames": imgs, "name": s["name"], "src": s["src"]}


# ------------------------------------------------------------------------------------------- analysis
def _project(P, X):
    X = np.atleast_2d(X)
    h = np.c_[X, np.ones(len(X))] @ P.T
    return h[:, :2] / h[:, 2:3]


def _cmask(img, c, tol):
    return np.linalg.norm(img.astype(np.float32) - np.asarray(c, np.float32)[None, None], axis=2) < tol


def analyse(video, cur, P, peg, box, hole, table):
    """Return dict(end='head'|'tail'|None, side='near'|'far'|None, conf..., why)."""
    out = {"end": None, "side": None, "why": []}
    frames = video["frames"]
    T = len(frames)
    cur = cur.astype(np.uint8)
    diffs = np.array([np.abs(a.astype(np.int16) - cur.astype(np.int16)).mean() for a in frames])
    same_cam = bool(diffs.min() < 10.0)
    out["same_cam"] = same_cam
    base = cur if same_cam else frames[0]
    # peg end colours in the current image: measured peg pixels plus the model's projected top face
    hd = np.r_[peg["head_dir"][:2], 0.0]
    L, rr = peg["L"], peg["r"]
    uv_l, t_l = [], []
    P3, uv = peg.get("P3"), peg.get("uv")
    if P3 is not None and uv is not None and len(uv) >= 10 and len(P3) == len(uv):
        uv_l.append(np.asarray(uv, float))
        t_l.append((np.asarray(P3) - peg["center"]) @ hd)
    if P is not None:
        side = np.array([-hd[1], hd[0], 0.0])
        tt, ww = np.meshgrid(np.linspace(-0.92 * L, 0.92 * L, 25), np.linspace(-0.7 * rr, 0.7 * rr, 5))
        X = (np.r_[peg["center"][:2], table + 2 * rr][None] + tt.reshape(-1, 1) * hd[None]
             + ww.reshape(-1, 1) * side[None])
        q = _project(P, X)
        ok = np.all(np.isfinite(q), axis=1) & (q[:, 0] >= 0) & (q[:, 0] < 256) & (q[:, 1] >= 0) & (q[:, 1] < 256)
        uv_l.append(q[ok])
        t_l.append(tt.reshape(-1)[ok])
    if not uv_l or sum(len(x) for x in uv_l) < 20:
        out["why"].append("no peg pixels")
        return out
    uv = np.concatenate(uv_l)
    t = np.concatenate(t_l)
    ui = np.clip(uv[:, 0].astype(int), 0, 255)
    vi = np.clip(uv[:, 1].astype(int), 0, 255)
    cols = cur[vi, ui].astype(float)
    n_meas = len(uv_l[0]) if (P3 is not None and uv is not None and len(uv_l) == 2) else (
        len(uv) if P is None else 0)
    meas = np.zeros(len(uv), bool)
    meas[:n_meas] = True
    halves = []
    for m_ in (t > 0.3 * L, t < -0.3 * L):
        mm = m_ & meas
        halves.append(mm if mm.sum() >= 3 else m_)
    mh_, mt_ = halves
    if mh_.sum() < 3 or mt_.sum() < 3:
        out["why"].append("peg halves not visible")
        return out
    ch = np.median(cols[mh_], axis=0)
    ct = np.median(cols[mt_], axis=0)
    sep = float(np.linalg.norm(ch - ct))
    out["col_head"], out["col_tail"] = ch.round().tolist(), ct.round().tolist()
    if sep < 50:
        out["why"].append("end colours too similar (%.0f)" % sep)
        return out
    tol = float(np.clip(0.35 * sep, 30, 55))
    Mh0 = _cmask(base, ch, tol)
    Mt0 = _cmask(base, ct, tol)
    Nh0, Nt0 = int(Mh0.sum()), int(Mt0.sum())
    # rest region: the peg's own pixels now
    rest = np.zeros((256, 256), bool)
    rest[vi, ui] = True
    rest &= (Mh0 | Mt0)
    n_rest = int(rest.sum())
    if n_rest < 15 or Nh0 < 10:
        out["why"].append("peg too small in view (rest=%d, Nh0=%d)" % (n_rest, Nh0))
        return out
    nh_rest = int((rest & Mh0).sum())
    if Nh0 > 4 * nh_rest + 60:
        out["why"].append("head colour not distinctive (Nh0=%d, on peg %d)" % (Nh0, nh_rest))
        return out
    Nh = np.zeros(T)
    Nt = np.zeros(T)
    occ = np.zeros(T)
    for k, a in enumerate(frames):
        mh = _cmask(a, ch, tol)
        mt = _cmask(a, ct, tol)
        Nh[k], Nt[k] = mh.sum(), mt.sum()
        still = np.linalg.norm(a[rest].astype(float) - base[rest].astype(float), axis=1) < 30
        occ[k] = still.mean()
    moved = occ < 0.35
    log("video: same_cam=%s T=%d sep=%.0f tol=%.0f Nh0=%d Nt0=%d rest=%d moved=%d" % (
        same_cam, T, sep, tol, Nh0, Nt0, n_rest, int(moved.sum())))
    log("video: occ=%s" % np.round(occ[:: max(1, T // 40)], 2).tolist())
    log("video: rh=%s" % np.round(Nh[:: max(1, T // 40)] / max(1, Nh0), 2).tolist())
    log("video: rt=%s" % np.round(Nt[:: max(1, T // 40)] / max(1, Nt0), 2).tolist())
    mi = np.nonzero(moved)[0]
    if len(mi) < 4:
        out["why"].append("peg never leaves its rest place in the video")
        return out
    # last contiguous run of moved frames (allow 2-frame gaps)
    runs, cur_run = [], [mi[0]]
    for k in mi[1:]:
        if k - cur_run[-1] <= 3:
            cur_run.append(k)
        else:
            runs.append(cur_run)
            cur_run = [k]
    runs.append(cur_run)
    run = max(runs, key=len)
    if len(run) < 4:
        out["why"].append("moved period too short")
        return out
    n = len(run)
    late = np.array(run[int(n * 0.7):])
    mid = np.array(run[int(n * 0.2):int(n * 0.55)] or run[:max(1, n // 2)])
    rh_late = float(np.median(Nh[late]) / Nh0)
    rh_mid = float(np.median(Nh[mid]) / Nh0)
    rt_late = float(np.median(Nt[late]) / max(1, Nt0))
    rt_mid = float(np.median(Nt[mid]) / max(1, Nt0))
    out.update({"rh_late": rh_late, "rh_mid": rh_mid, "rt_late": rt_late, "rt_mid": rt_mid,
                "late": [int(late[0]), int(late[-1])], "run": [int(run[0]), int(run[-1])]})
    log("video: run=%s late=%s rh mid/late=%.2f/%.2f rt mid/late=%.2f/%.2f" % (
        out["run"], out["late"], rh_mid, rh_late, rt_mid, rt_late))
    # --- grasp cue: the demonstrator grasps off-centre, on the half that stays outside
    lam_g = None
    try:
        Mh_r, Mt_r = rest & Mh0, rest & Mt0
        if Mh_r.sum() >= 5 and Mt_r.sum() >= 5:
            vv, uu = np.nonzero(Mh_r)
            bh = np.array([uu.mean(), vv.mean()])
            vv, uu = np.nonzero(Mt_r)
            bt = np.array([uu.mean(), vv.mean()])
            ab = bh - bt
            lab2 = float(ab @ ab)
            if lab2 > 16.0:
                mid0 = 0.5 * (bh + bt)
                vals = []
                for k in range(max(0, run[0] - 5), run[0]):
                    if not (0.25 <= occ[k] <= 0.97):
                        continue
                    a = frames[k]
                    chg = rest & (np.linalg.norm(a.astype(float) - base.astype(float), axis=2) >= 30)
                    vv, uu = np.nonzero(chg)
                    if len(uu) >= 3:
                        vals.append(((np.c_[uu, vv] - mid0) @ ab) / lab2)
                if vals:
                    lam_g = float(np.median(np.concatenate(vals)))
    except Exception as ex:
        out["why"].append("grasp cue error %r" % ex)
    out["grasp_lambda"] = lam_g
    log("video: grasp cue lambda=%s (head half > 0, tail half < 0)" % (None if lam_g is None else round(lam_g, 2)))
    # --- inserted end
    cand = None
    if rh_mid >= 0.3 and rh_late < 0.25 and rh_late < 0.45 * rh_mid:
        cand = "head"
        out["end"] = "head"
        out["why"].append("head colour vanishes late")
    elif rh_mid >= 0.3 and rh_late >= 0.4 and rh_late >= 0.4 * rh_mid:
        cand = "tail?"
        out["why"].append("head colour stays visible late (tail candidate)")
    else:
        out["why"].append("end undecided")
    # --- side (needs the same camera and a projection); also confirms a tail candidate
    if same_cam and P is not None and hole is not None:
        try:
            sres = _side(frames, base, P, hole, box, late, ch, ct, tol, cand, L)
            out.update(sres)
            if cand == "tail?":
                if sres.get("side") is not None and sres.get("adjacent"):
                    out["end"] = "tail"
                    out["why"].append("head colour sits next to the %s face late" % sres["side"])
                elif lam_g is not None and lam_g > 0.25:
                    out["end"] = "tail"
                    out["why"].append("tail candidate + grasp on the head half")
                else:
                    out["why"].append("tail candidate not confirmed")
        except Exception as ex:
            out["why"].append("side error %r" % ex)
    elif cand == "tail?":
        out["why"].append("tail candidate needs the same camera")
    return out


def _side(frames, base, P, hole, box, late, ch, ct, tol, end, L=0.1):
    n = hole["n"]
    depth = 2.0 * hole["half_box"]
    cA = hole["center"]
    cB = cA + n * depth
    a, b = _project(P, np.array([cA, cB]))
    ab = b - a
    lab = float(np.linalg.norm(ab))
    res = {"side": None}
    if not np.all(np.isfinite(ab)) or lab < 25:
        res["side_why"] = "hole axis nearly along the view (%.1f px)" % lab
        return res
    # visible-outside colour: if the head went in, the tail is outside (and vice versa); unknown -> both
    if end == "head":
        out_cols = [ct]
    elif end in ("tail", "tail?"):
        out_cols = [ch]
    else:
        out_cols = [ch, ct]
    vv, uu = np.mgrid[0:256, 0:256]
    lam_all = (((uu - a[0]) * ab[0] + (vv - a[1]) * ab[1]) / (lab * lab))
    perp = np.abs((uu - a[0]) * ab[1] - (vv - a[1]) * ab[0]) / lab
    band = perp < max(25.0, 1.2 * lab)
    lams = []
    for k in late:
        img = frames[k]
        chg = np.abs(img.astype(np.int16) - base.astype(np.int16)).sum(2) > 60
        m = np.zeros((256, 256), bool)
        for c in out_cols:
            m |= _cmask(img, c, tol)
        m &= chg & band
        if m.sum() >= 5:
            lams.append(lam_all[m])
    if not lams:
        res["side_why"] = "no outside-peg pixels near the box in late frames"
        return res
    lam = np.concatenate(lams)
    med = float(np.median(lam))
    f_far = float((lam > 1.0).mean())
    f_near = float((lam < 0.0).mean())
    res.update({"lam_med": med, "f_far": f_far, "f_near": f_near, "axis_px": lab})
    log("video side: axis %.0f px, lambda median %.2f, far %.2f near %.2f (n=%d)" % (lab, med, f_far, f_near,
                                                                                  len(lam)))
    reach = (2.0 * L + 0.08) / depth  # the outside part of the peg ends within ~2L of the face
    if med > 1.05 and f_far > 0.6:
        res["side"] = "far"
        res["adjacent"] = bool(med < 1.0 + reach)
    elif med < -0.05 and f_near > 0.6:
        res["side"] = "near"
        res["adjacent"] = bool(med > -reach)
    return res
