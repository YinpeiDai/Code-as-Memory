"""Conditioning-video discovery on disk and analysis (cube rest intervals, button press)."""
import json, os, re
import numpy as np
import cv2
from mcpio import log, walk

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")
VID_EXT = (".mp4", ".avi", ".gif", ".webm", ".mkv", ".mov")


def read_video(path, size, max_frames=3000):
    out = []
    try:
        cap = cv2.VideoCapture(path)
        while len(out) < max_frames:
            ok, fr = cap.read()
            if not ok:
                break
            fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            h, w = fr.shape[:2]
            if w >= 2 * h - 2:
                out.append(fr)  # composite; split later
            else:
                out.append(cv2.resize(fr, (size[1], size[0])) if fr.shape[:2] != size else fr)
        cap.release()
    except Exception as e:
        log("read_video failed", path, e)
    return out
ROOTS = [p for p in os.environ.get("VPB_FRAME_ROOTS", "/workspace/runtime/autonomous_controller:/workspace/runtime").split(":") if p]


def natkey(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


SPLIT = {"mode": None}


def _load(path, size=None):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.ndim == 2 or im.dtype != np.uint8:
        return None
    if im.shape[2] == 4:
        im = im[..., :3]
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    if SPLIT["mode"] is not None and w >= 2 * h - 2:
        im = im[:, :w // 2] if SPLIT["mode"] == "left" else im[:, w // 2: 2 * (w // 2)]
    if size is not None and im.shape[:2] != size:
        im = cv2.resize(im, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    return im


def paths_in_json(obj, base_dirs):
    out = []
    for _, k, v in walk(obj):
        if isinstance(v, str) and v.lower().endswith(IMG_EXT):
            for b in base_dirs:
                p = v if os.path.isabs(v) else os.path.join(b, v)
                if os.path.isfile(p):
                    out.append(os.path.normpath(p))
                    break
    return out


def discover(metas, current_front, max_files=200000):
    """Return (frames list of RGB arrays, description)."""
    files = []
    videos = []
    manifests = []
    seen = 0
    dircount = {}
    for root in ROOTS:
        if not os.path.isdir(root):
            continue
        for dp, dn, fn in os.walk(root):
            for f in fn:
                seen += 1
                if seen > max_files:
                    break
                p = os.path.join(dp, f)
                fl = f.lower()
                if fl.endswith(IMG_EXT):
                    files.append(p)
                    dircount[dp] = dircount.get(dp, 0) + 1
                elif fl.endswith(VID_EXT):
                    videos.append(p)
                elif fl.endswith(".json") and ("manifest" in fl or "frames" in dp):
                    manifests.append(p)
        if files:
            break
    log("video discover: %d image files, %d manifests" % (len(files), len(manifests)))
    for d, n in sorted(dircount.items(), key=lambda x: -x[1])[:25]:
        log("   dir %4d %s" % (n, d))
    for m in manifests[:10]:
        log("   manifest", m)
    groups = {}
    # groups from manifests (ordered)
    for m in manifests:
        try:
            j = json.load(open(m))
        except Exception:
            continue
        bases = [os.path.dirname(m), "/workspace"]
        d = os.path.dirname(m)
        for _ in range(4):
            d = os.path.dirname(d)
            bases.append(d)
        ps = paths_in_json(j, bases)
        if ps:
            fr = [p for p in ps if "front" in os.path.basename(p).lower() or "front" in p.lower().split(os.sep)[-2]]
            if not fr:
                fr = [p for p in ps if "wrist" not in p.lower()]
            if fr:
                # dedupe keep order
                seen_p = set()
                fr2 = [p for p in fr if not (p in seen_p or seen_p.add(p))]
                groups["manifest:" + m] = fr2
    # groups from directories
    bydir = {}
    for p in files:
        bydir.setdefault(os.path.dirname(p), []).append(p)
    for d, ps in bydir.items():
        ps = sorted(ps, key=lambda x: natkey(os.path.basename(x)))
        fr = [p for p in ps if "front" in p.lower()]
        if not fr:
            fr = [p for p in ps if "wrist" not in p.lower() and "depth" not in p.lower()]
        if len(fr) >= 2:
            groups["dir:" + d] = fr
    # paths mentioned in reply metadata
    for i, m in enumerate(metas):
        ps = paths_in_json(m, ["/workspace"])
        fr = [p for p in ps if "front" in p.lower()]
        if len(fr) >= 2:
            groups["meta%d" % i] = fr
    H, W = current_front.shape[:2]
    log("video discover: %d video files" % len(videos))
    vid_best = None
    for vp in videos[:20]:
        fr = read_video(vp, (H, W))
        if len(fr) >= 3:
            if fr[0].shape[1] >= 2 * fr[0].shape[0] - 2:
                hw = fr[0].shape[1] // 2
                L = cv2.resize(fr[-1][:, :hw], (W, H)); R = cv2.resize(fr[-1][:, hw:2 * hw], (W, H))
                side = 0 if np.mean(np.abs(L.astype(float) - current_front)) <= np.mean(np.abs(R.astype(float) - current_front)) else 1
                fr = [cv2.resize(f[:, side * hw:(side + 1) * hw], (W, H)) for f in fr]
            dl = float(np.mean(np.abs(fr[-1].astype(float) - current_front.astype(float))))
            df = float(np.mean(np.abs(fr[0].astype(float) - current_front.astype(float))))
            log("   video file %s n=%d dlast=%.1f dfirst=%.1f" % (vp[-100:], len(fr), dl, df))
            if min(dl, df) < 40 and (vid_best is None or len(fr) > len(vid_best[1])):
                if df < dl and dl > df + 5:
                    fr = fr[::-1]
                vid_best = (vp, fr)
    groups = {k: v for k, v in groups.items() if len(v) >= 3}
    if not groups:
        if vid_best:
            return vid_best[1], "video:" + vid_best[0]
        return [], "none"
    # side-by-side composites (front|wrist): decide which half resembles the current front view
    try:
        anyp = next(iter(groups.values()))[-1]
        raw = cv2.imread(anyp)
        if raw is not None and raw.shape[1] >= 2 * raw.shape[0] - 2:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            hw = raw.shape[1] // 2
            L = cv2.resize(raw[:, :hw], (W, H)); R = cv2.resize(raw[:, hw:2 * hw], (W, H))
            dl = np.mean(np.abs(L.astype(float) - current_front)); dr = np.mean(np.abs(R.astype(float) - current_front))
            SPLIT["mode"] = "left" if dl <= dr else "right"
            log("composite frames detected; using", SPLIT["mode"], "half", round(dl, 1), round(dr, 1))
    except Exception as e:
        log("split check failed", e)
    best = None
    for name, ps in groups.items():
        last = _load(ps[-1], (H, W))
        first = _load(ps[0], (H, W))
        if last is None:
            continue
        dl = float(np.mean(np.abs(last.astype(float) - current_front.astype(float))))
        df = float(np.mean(np.abs(first.astype(float) - current_front.astype(float)))) if first is not None else 99
        pri = 0
        nl = name.lower()
        if any(s in nl for s in ("reset", "video", "condition", "demo", "context")):
            pri -= 3
        # matching sequences (end or start equals the current view): prefer the longest
        score = (min(dl, df) + pri) if min(dl, df) >= 15 else (pri - 0.01 * len(ps))
        log("   group %s n=%d dlast=%.1f dfirst=%.1f score=%.2f" % (name[-110:], len(ps), dl, df, score))
        if best is None or score < best[0]:
            best = (score, name, ps, dl, df)
    if best is None:
        return [], "none"
    score, name, ps, dl, df = best
    if vid_best is not None and (min(dl, df) >= 15 or len(vid_best[1]) > len(ps)):
        return vid_best[1], "video:" + vid_best[0]
    if min(dl, df) > 40:
        log("best group does not resemble current front view; ignoring")
        return [], "mismatch"
    frames = []
    for p in ps[:2000]:
        im = _load(p, (H, W))
        if im is not None:
            frames.append(im)
    if df < dl and df < 15 and dl > df + 5:
        frames = frames[::-1]
        log("reversed frame order (first frame matched current)")
    return frames, name


def _runs(flags, min_len=1):
    out = []
    i, N = 0, len(flags)
    while i < N:
        if flags[i]:
            j = i
            while j + 1 < N and flags[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def analyze(frames, cur, cube, button, targets, lab_fn, cube_on=-1):
    """Image-space analysis of the conditioning video.
    rests: [[target_index, start_frame, end_frame]] when cube-coloured changed pixels occupy a target.
    press: (start, end) frames of the strongest button-region disturbance."""
    res = {"n": len(frames)}
    N = len(frames)
    if N < 3:
        return res
    H, W = cur.shape[:2]
    curf = cur.astype(np.float32)
    f0 = frames[0].astype(np.float32)
    # --- cube colour model
    cmask = cube["mask"]
    clab = lab_fn(cur)
    cpix = clab[cmask]
    cref = np.median(cpix, axis=0)
    cd = np.sqrt(((cpix - cref) ** 2).sum(1))
    tol = max(14.0, float(np.percentile(cd, 60)) * 1.5)
    res["cube_lab"] = [round(float(x), 1) for x in cref]
    res["cube_tol"] = round(tol, 1)
    carea = max(4, int(cmask.sum()))
    csize = max(2.0, float(np.sqrt(carea)))
    # --- per-target regions and empty references
    regions, refs = [], []
    for k, t in enumerate(targets):
        m = t["mask"].astype(np.uint8)
        ys, xs = np.nonzero(m)
        # extend upward by ~1.5 cube sizes (cube top projects above the target in a front view)
        ext = int(round(1.5 * csize))
        mm = cv2.dilate(m, np.ones((3, 3), np.uint8))
        up = np.zeros_like(mm)
        up[: H - ext] = mm[ext:] if ext > 0 else mm
        reg = (mm | up)
        reg = cv2.morphologyEx(reg, cv2.MORPH_CLOSE, np.ones((ext + 1, 1), np.uint8)).astype(bool)
        regions.append(reg)
        refs.append(f0 if k == cube_on else curf)
    tinfo = []
    for t in targets:
        ys, xs = np.nonzero(t["mask"])
        tinfo.append((float(xs.mean()), float(ys.mean()) - 0.5 * csize, max(3.0, float(np.sqrt(t["mask"].sum() / np.pi)))))
    cent_ok = np.zeros((len(targets), N), bool)
    occ = np.zeros((len(targets), N))
    for i, f in enumerate(frames):
        ff = f.astype(np.float32)
        fl = lab_fn(f)
        cub = np.sqrt(((fl - cref) ** 2).sum(-1)) < tol
        for k, reg in enumerate(regions):
            ch = np.abs(ff - refs[k]).sum(-1) > 45
            if k == cube_on:
                # reference is the first frame: changed + cube-coloured, or unchanged vs current where cube is now
                pass
            om = cub & reg & (ch if k != cube_on else np.ones_like(ch))
            occ[k, i] = float(om.sum()) / carea
            if om.any():
                yy, xx = np.nonzero(om)
                tx, ty, tr = tinfo[k]
                cent_ok[k, i] = np.hypot(xx.mean() - tx, yy.mean() - ty) < 0.6 * tr + 0.5 * csize
    # for the target the cube currently sits on, cube-coloured pixels count directly but subtract
    # what is cube-coloured in the first frame (static red rings etc.)
    if 0 <= cube_on < len(targets):
        reg = regions[cube_on]
        fl0 = lab_fn(frames[0])
        base = float(((np.sqrt(((fl0 - cref) ** 2).sum(-1)) < tol) & reg).sum()) / carea
        occ[cube_on] = np.maximum(0.0, occ[cube_on] - base)
    res["occ"] = [[round(float(x), 2) for x in row] for row in occ]
    thr = 0.3
    best_k = np.argmax(occ, 0)
    best_v = occ.max(0)
    lab_t = [int(best_k[i]) if (best_v[i] > thr and cent_ok[best_k[i], i]) else -1 for i in range(N)]
    res["assign"] = lab_t
    rests = []
    min_len = 2 if N < 60 else 3
    for k in range(len(targets)):
        for (a, b) in _runs([x == k for x in lab_t], 1):
            rests.append([k, a, b])
    rests.sort(key=lambda r: r[1])
    merged = []
    for r in rests:
        if merged and merged[-1][0] == r[0] and r[1] - merged[-1][2] <= 4:
            merged[-1][2] = r[2]
        else:
            merged.append(list(r))
    if merged:
        longest = max(r[2] - r[1] + 1 for r in merged)
        min_len = max(min_len, int(0.2 * longest))
    res["rests_all"] = [list(r) for r in merged]
    merged = [r for r in merged if r[2] - r[1] + 1 >= min_len]
    res["rests"] = merged
    # --- button press
    press = None
    if button is not None:
        b0 = cv2.dilate(button["mask"].astype(np.uint8), np.ones((3, 3), np.uint8))
        bsz = max(3, int(round(2.0 * np.sqrt(max(1, button["mask"].sum())))))
        up = np.zeros_like(b0)
        up[: H - bsz] = b0[bsz:]
        bm = cv2.morphologyEx(b0 | up, cv2.MORPH_CLOSE, np.ones((bsz + 1, 1), np.uint8)).astype(bool)
        res["btn_region_px"] = int(bm.sum())
        dts, mot = [], []
        prev = None
        for f in frames:
            ff = f.astype(np.float32)
            d_last = float(np.mean(np.abs(ff[bm] - curf[bm])))
            d_first = float(np.mean(np.abs(ff[bm] - f0[bm])))
            dts.append(min(d_last, d_first))
            mot.append(0.0 if prev is None else float(np.mean(np.abs(ff[bm] - prev[bm]))))
            prev = ff
        dts = np.array(dts)
        mot = np.array(mot + [0.0])
        # dwell: occluder present but barely moving between frames (pressing) vs passing through
        mmin = np.minimum(mot[:-1], mot[1:])
        dwell = np.where(mmin < 0.5 * np.maximum(dts, 1e-3), 1.0, 0.4)
        res["btn_dwell"] = [round(float(x), 1) for x in dwell]
        res["btn_d"] = [round(float(x), 1) for x in dts]
        mx = float(dts.max())
        thr_b = max(3.0, 0.35 * mx)
        margin = max(3, N // 40)
        runs = []
        for (a, b) in _runs(list(dts > thr_b)):
            w = 0.5
            for r in merged:
                if r[1] + margin <= a and b <= r[2] - margin:
                    w = 1.0
                    break
                mid = 0.5 * (a + b)
                if abs(mid - r[1]) <= margin or abs(mid - r[2]) <= margin:
                    w = min(w, 0.2)
            runs.append((float((dts[a:b + 1] * dwell[a:b + 1]).sum()) * w, a, b))
        if runs and mx > 3.0:
            runs.sort(reverse=True)
            press = (runs[0][1], runs[0][2])
            res["press_runs"] = runs[:6]
        else:
            d_first = np.array([float(np.mean(np.abs(f.astype(np.float32)[bm] - f0[bm]))) for f in frames])
            d_last = np.array([float(np.mean(np.abs(f.astype(np.float32)[bm] - curf[bm]))) for f in frames])
            if d_first[-1] > 10:
                cp = int(np.argmax(d_first > d_last))
                press = (cp, cp)
    res["press"] = press
    return res


def _pick_for(rests, ps, pe, mode, ordinal):
    if mode == "after":
        after = [r for r in rests if r[1] > pe - 1 and not (r[1] <= ps <= r[2])]
        if not after:
            after = [r for r in rests if r[1] >= ps]
        if len(after) >= ordinal:
            return after[ordinal - 1]
    else:
        before = [r for r in rests if r[1] <= ps]
        if len(before) >= ordinal:
            return before[-ordinal]
    return None


def choose(res, mode, ntargets, ordinal=1):
    """Return ordered candidate target indices, and a reason string."""
    rests = res.get("rests") or []
    press = res.get("press")
    runs = res.get("press_runs") or ([(0.0, press[0], press[1])] if press else [])
    order = []
    why = ""
    if rests and runs:
        best = runs[0][0] if runs else 0
        for sc, ps, pe in runs:
            if sc < 0.25 * best:
                break
            r = _pick_for(rests, ps, pe, mode, ordinal)
            if r is not None:
                order.append(r[0])
                why = "%s-press(%d-%d) rest %s" % (mode, ps, pe, r)
                # second choice: the other interpretation around the same press
                r2 = _pick_for(rests, ps, pe, "after" if mode == "before" else "before", 1)
                if r2 is not None:
                    order.append(r2[0])
                break
    if not order and rests:
        why = "no usable press; rests only"
        ks = [r[0] for r in rests]
        if mode == "after":
            order += ks[::-1]
        else:
            for k in ks[:-1][::-1]:
                order.append(k)
            order.append(ks[-1])
    for r in rests:
        order.append(r[0])
    order += list(range(ntargets))
    seen = set()
    out = [k for k in order if not (k in seen or seen.add(k))]
    return out, why
