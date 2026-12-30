"""Fallback B: recover the demo tool-tip trajectory from front depth frames of the video."""
import numpy as np

import parse
import video

FG_MIN_M = 0.006     # foreground: at least this much closer than the background (m)
LOW_PRESS_M = 0.006  # push near-contact waypoints down by this (tip detection is biased upward near the table)
MIN_FG_PIX = 40


def load_depth_stack(seq, log):
    key = None
    for k in ("front_depth", "unknown_depth"):
        if sum(k in f["files"] for f in seq["frames"]) >= 5:
            key = k
            break
    if key is None:
        log("B: no depth files in video frames")
        return None, None
    idx, arrs = [], []
    cand = [i for i, f in enumerate(seq["frames"]) if f["files"].get(key)]
    if len(cand) > 300:
        keep_i = set(cand[int(j)] for j in np.linspace(0, len(cand) - 1, 300))
    else:
        keep_i = set(cand)
    for i, f in enumerate(seq["frames"]):
        if i not in keep_i:
            continue
        s = f["files"].get(key)
        if not s:
            continue
        p = video.resolve(s, seq["base_dir"])
        if not p:
            continue
        a = video.load_array(p)
        if a is None:
            continue
        a = np.asarray(a, float)
        if a.ndim == 3:
            a = a[..., 0]
        if a.ndim != 2:
            continue
        idx.append(i)
        arrs.append(a)
    if len(arrs) < 5:
        log("B: only %d depth arrays loaded" % len(arrs))
        return None, None
    shp = arrs[-1].shape
    keep = [(i, a) for i, a in zip(idx, arrs) if a.shape == shp]
    log("B: loaded %d depth frames shape %s key %s" % (len(keep), shp, key))
    return [i for i, _ in keep], np.stack([a for _, a in keep])


def parse_points(js, n):
    """List of n world points (or None) from a pixel_to_position reply."""
    best = None
    for path, v in parse.walk(js):
        if isinstance(v, list) and len(v) == n:
            pts = []
            for e in v:
                if parse.is_numlist(e, 3):
                    pts.append(np.array(e, float))
                    continue
                found = None
                if isinstance(e, dict):
                    for kp, x in parse.walk(e):
                        ks = parse.path_str(kp)
                        if parse.is_numlist(x, 3) and any(w in ks for w in ("world", "pos", "point", "xyz")) \
                                and "camera" not in ks and "pixel" not in ks:
                            found = np.array(x, float)
                            break
                pts.append(found)
            if sum(p is not None for p in pts) >= max(3, n // 2):
                best = pts
                break
    return best


def fit_projection(robot, D_now, log):
    """Fit world = d * (A @ [u, v, 1]) + t using the tool on the current observation."""
    _, js = robot.observe()
    sid = parse.step_id(js)
    H, W = D_now.shape
    sel = []
    n_side = min(H, W)
    for fy in np.linspace(0.15, 0.9, 6):
        for fx in np.linspace(0.1, 0.9, 5):
            v, u = int(fy * (n_side - 1)), int(fx * (n_side - 1))
            if np.isfinite(D_now[v, u]) and D_now[v, u] > 0 and np.isfinite(D_now[u, v]) and D_now[u, v] > 0:
                sel.append((u, v))
    if len(sel) < 8:
        log("B: too few valid depth pixels")
        return None
    args = {"selections": [{"camera": "front", "u": float(u), "v": float(v)} for u, v in sel],
            "depth_window_radius": 0}
    if sid is not None:
        args["observation_step_id"] = sid
    else:
        args["observation_step_id"] = 0
    reply = robot.ctx.call("plus_pixel_to_position", **args)
    rj = parse.reply_json(reply)
    pts = parse_points(rj, len(sel))
    if pts is None:
        log("B: could not parse points: %s" % parse.summarize(rj, 800))
        return None
    best = None
    for swap in (False, True):
        rows, ys = [], []
        for (u, v), p in zip(sel, pts):
            if p is None:
                continue
            # swap=True: the tool's u indexes rows, so its depth sample is D_now[u, v]
            d = D_now[u, v] if swap else D_now[v, u]
            rows.append([d * u, d * v, d, 1.0])
            ys.append(p)
        X, Y = np.array(rows), np.array(ys)
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)   # (4,3)
        res = float(np.sqrt(np.mean(np.sum((X @ coef - Y) ** 2, axis=1))))
        log("B: fit swap=%s n=%d rms=%.4f" % (swap, len(ys), res))
        if best is None or res < best[1]:
            best = (coef, res, swap)
    if best[1] > 0.01:
        log("B: projection fit too poor")
        return None
    return best


def tip_track(D, coef, swap, log):
    """Lowest foreground (moving) point per frame, in world coordinates."""
    N, H, W = D.shape
    rows_, cols_ = np.mgrid[0:H, 0:W].astype(float)
    # model input is the tool's (u, v): (col, row) normally, (row, col) when swapped
    uu, vv = (rows_, cols_) if swap else (cols_, rows_)
    hom = np.stack([uu, vv, np.ones_like(uu)], -1)          # (H,W,3)
    A = coef[:3, :]                                         # rows: d*u, d*v, d -> world
    t = coef[3, :]
    ray = hom @ A                                           # world displacement per unit depth (H,W,3)
    mpu = np.linalg.norm(ray, axis=-1)                      # metres per depth unit
    valid = np.isfinite(D) & (D > 0)
    Dv = np.where(valid, D, -np.inf)
    bg = np.max(Dv, axis=0)
    try:
        import cv2
    except Exception:
        cv2 = None
    tips = []
    for i in range(N):
        fg = valid[i] & np.isfinite(bg) & ((bg - D[i]) * mpu > FG_MIN_M)
        if cv2 is not None and fg.sum() > 0:
            n, lab, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
            if n > 1:
                big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                fg = lab == big
        if fg.sum() < MIN_FG_PIX:
            tips.append(None)
            continue
        ys, xs = np.nonzero(fg)
        d = D[i][ys, xs]
        pts = d[:, None] * ray[ys, xs] + t
        order = np.argsort(pts[:, 2])
        low = pts[order[:15]]
        tips.append(np.median(low, axis=0))
    ok = sum(x is not None for x in tips)
    log("B: tip found in %d/%d frames" % (ok, N))
    return tips


def demo_ee_path(robot, seq, log):
    """Return (P (M,3) EE waypoints, None rotations) or None."""
    idx, D = load_depth_stack(seq, log)
    if D is None:
        return None
    fit = fit_projection(robot, D[-1], log)
    if fit is None:
        return None
    coef, res, swap = fit
    tips = tip_track(D, coef, swap, log)
    if tips[-1] is None:
        log("B: no tip in last frame")
        return None
    offset = robot.state["pos"] - tips[-1]
    log("B: tip_now=%s ee_now=%s offset=%s" % (np.round(tips[-1], 4), np.round(robot.state["pos"], 4), np.round(offset, 4)))
    if np.linalg.norm(offset) > 0.5:
        log("B: implausible offset")
        return None
    pts = [p for p in tips if p is not None]
    P = np.array(pts) + offset
    # median filter (window 3) and outlier removal
    if len(P) >= 3:
        Q = P.copy()
        for i in range(1, len(P) - 1):
            Q[i] = np.median(P[i - 1:i + 2], axis=0)
        P = Q
    clean = [P[0]]
    for p in P[1:]:
        if np.linalg.norm(p - clean[-1]) < 0.12:
            clean.append(p)
    P = np.array(clean)
    zmin = float(P[:, 2].min())
    P[P[:, 2] < zmin + 0.012, 2] -= LOW_PRESS_M
    plen = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))) if len(P) > 1 else 0.0
    log("B: path frames=%d length=%.3f zrange=%.3f..%.3f" % (len(P), plen, P[:, 2].min(), P[:, 2].max()))
    if plen < 0.03:
        return None
    return P
