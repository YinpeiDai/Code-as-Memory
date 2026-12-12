"""Perception helpers for VideoRepick (RoboMME-Plus): colour-free, depth-based object detection and tracking.

Objects are found as table-top points inside a height band, fused from the front and wrist RGB-D cameras into a
world XY grid.  No colour thresholds are used because Plus varies object colour/shape, lighting and textures."""

GX0 = -0.45            # world-grid origin (m)
GY0 = -0.45
CELL = 0.005           # grid cell (m)
NG = 180               # grid is NG x NG cells (0.9 m square)
Z_LO = 0.022           # object points used for detection: upper half of ~4.2 cm objects
Z_HI = 0.056
TALL_Z = 0.062         # static scenery taller than objects (occluders); points above this mark exclusion cells
ROBOT_R = 0.07         # xy radius around the TCP ignored while the gripper is low


def _world_points(frame, cam):
    """World XYZ (N,3) of valid depth pixels of one camera, or None."""
    d = getattr(frame, cam + "_depth", None)
    if d is None:
        return None
    d = np.asarray(d)
    K = np.asarray(getattr(frame, cam + "_K"), float)
    E = np.asarray(getattr(frame, cam + "_extrinsic"), float)
    H, W = d.shape[0], d.shape[1]
    z = d.reshape(-1).astype(float) / 1000.0
    ok = z > 0
    idx = np.nonzero(ok)[0]
    z = z[ok]
    u = (idx % W).astype(float)
    v = (idx // W).astype(float)
    x = (u - K[0][2]) * z / K[0][0]
    y = (v - K[1][2]) * z / K[1][1]
    pc = np.stack([x, y, z], -1)
    return (pc - E[:, 3]) @ E[:, :3]


def _world_points_area(frame, cam):
    """World XYZ (N,3) of valid depth pixels plus each pixel's approximate footprint area in cm^2 (z^2/(fx fy))."""
    d = getattr(frame, cam + "_depth", None)
    if d is None:
        return None, None
    d = np.asarray(d)
    K = np.asarray(getattr(frame, cam + "_K"), float)
    E = np.asarray(getattr(frame, cam + "_extrinsic"), float)
    W = d.shape[1]
    z = d.reshape(-1).astype(float) / 1000.0
    ok = z > 0
    idx = np.nonzero(ok)[0]
    z = z[ok]
    u = (idx % W).astype(float)
    v = (idx // W).astype(float)
    x = (u - K[0][2]) * z / K[0][0]
    y = (v - K[1][2]) * z / K[1][1]
    pc = np.stack([x, y, z], -1)
    area = z * z / (K[0][0] * K[1][1]) * 1e4
    return (pc - E[:, 3]) @ E[:, :3], area


def _cells(pts):
    """Grid indices (ix, iy) of world points and an in-grid mask."""
    ix = np.floor((pts[:, 0] - GX0) / CELL).astype(int)
    iy = np.floor((pts[:, 1] - GY0) / CELL).astype(int)
    ok = (ix >= 0) & (ix < NG) & (iy >= 0) & (iy < NG)
    return ix, iy, ok


def _dilate(m, r):
    out = m.copy()
    for _ in range(int(r)):
        p = np.pad(out, 1)
        out = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return out


def _tcp(frame):
    t = getattr(frame, "tcp", None)
    if t is None:
        return None
    return np.asarray(t, float)


def _object_grid(frame, cams=("front", "wrist"), exclude=None, top_only=None):
    """Weighted occupancy grid (NG,NG) of object points from the given cameras; robot and excluded cells removed.

    Cells in `top_only` (the low button footprint) count only points above the button's top (z > 3.75 cm)."""
    g = np.zeros((NG, NG))
    gt = np.zeros((NG, NG)) if top_only is not None else None
    tcp = _tcp(frame)
    for cam in cams:
        P, A = _world_points_area(frame, cam)
        if P is None:
            continue
        m = (P[:, 2] > Z_LO) & (P[:, 2] < Z_HI)
        if tcp is not None and tcp[2] < 0.13:
            # fingers / hand of a low gripper lie in the object band near the TCP
            m = m & (np.hypot(P[:, 0] - tcp[0], P[:, 1] - tcp[1]) > ROBOT_R)
        Q = P[m]
        if len(Q) == 0:
            continue
        ix, iy, ok = _cells(Q)
        # weight = imaged surface area (cm^2), so near/far cameras count alike
        np.add.at(g, (ix[ok], iy[ok]), A[m][ok])
        if gt is not None:
            hi = ok & (Q[:, 2] > 0.0375)
            np.add.at(gt, (ix[hi], iy[hi]), A[m][hi])
    if gt is not None:
        g = np.where(top_only, gt, g)
    if exclude is not None:
        g = np.where(exclude, 0.0, g)
    return g


def _static_exclusion(frame):
    """Cells of tall static scenery (occluders) and the robot base region, dilated. Uses the front camera."""
    ex = np.zeros((NG, NG), bool)
    for cam in ("front",):
        P = _world_points(frame, cam)
        if P is None:
            continue
        tcp = _tcp(frame)
        m = (P[:, 2] > TALL_Z) & (P[:, 2] < 0.6)
        if tcp is not None:
            # the arm hangs above the TCP: only scenery below the fingertips can be static
            m = m & (np.hypot(P[:, 0] - tcp[0], P[:, 1] - tcp[1]) > 0.12) & (P[:, 2] < tcp[2] - 0.02)
        Q = P[m]
        if len(Q):
            ix, iy, ok = _cells(Q)
            ex[ix[ok], iy[ok]] = True
    # robot base / pedestal behind the workspace
    xs = GX0 + (np.arange(NG) + 0.5) * CELL
    ex[xs < -0.42, :] = True
    return _dilate(ex, 3)


def _components(mask):
    """4-connected component labels of a boolean grid (-1 = background)."""
    n = mask.size
    big = n + 1
    lab = np.where(mask, np.arange(n).reshape(mask.shape), big)
    for _ in range(300):
        p = np.pad(lab, 1, constant_values=big)
        nb = np.minimum(np.minimum(p[1:-1, 1:-1], p[:-2, 1:-1]), np.minimum(np.minimum(p[2:, 1:-1], p[1:-1, :-2]), p[1:-1, 2:]))
        nb = np.where(mask, nb, big)
        if (nb == lab).all():
            break
        lab = nb
    return np.where(mask, lab, -1)


def _blobs(g, min_w=1.5):
    """Connected blobs of a weighted grid: list of dict(x, y, w, cells)."""
    mask = g > 0
    if not mask.any():
        return []
    lab = _components(mask)
    ii, jj = np.nonzero(mask)
    ls = lab[ii, jj]
    ws = g[ii, jj]
    out = []
    for l in np.unique(ls):
        s = ls == l
        w = float(ws[s].sum())
        if w < min_w:
            continue
        x = GX0 + (float((ii[s] * ws[s]).sum()) / w + 0.5) * CELL
        y = GY0 + (float((jj[s] * ws[s]).sum()) / w + 0.5) * CELL
        out.append({"x": x, "y": y, "w": w, "cells": int(s.sum())})
    return out


def _grid_xy():
    xs = GX0 + (np.arange(NG) + 0.5) * CELL
    ys = GY0 + (np.arange(NG) + 0.5) * CELL
    return xs, ys


def _track_step(g, tracks, vel, radius=0.028, iters=3):
    """Joint mean-shift update of all tracks on one grid; each cell supports only its nearest predicted track."""
    n = len(tracks)
    if n == 0:
        return tracks, vel, []
    ii, jj = np.nonzero(g > 0)
    xs, ys = _grid_xy()
    px = xs[ii]
    py = ys[jj]
    w = g[ii, jj]
    pred = tracks + vel
    cur = pred.copy()
    support = [0.0] * n
    for _ in range(iters):
        if len(w) == 0:
            break
        d = np.hypot(px[:, None] - cur[None, :, 0], py[:, None] - cur[None, :, 1])
        own = np.argmin(d, 1)
        dm = d[np.arange(len(w)), own]
        for k in range(n):
            s = (own == k) & (dm < radius)
            ws = float(w[s].sum())
            support[k] = ws
            if ws >= 1.0:
                cur[k, 0] = float((px[s] * w[s]).sum()) / ws
                cur[k, 1] = float((py[s] * w[s]).sum()) / ws
    newv = vel.copy()
    for k in range(n):
        if support[k] >= 1.0:
            newv[k] = 0.5 * vel[k] + 0.5 * (cur[k] - tracks[k])
        else:
            cur[k] = tracks[k] + vel[k]
            newv[k] = vel[k] * 0.85
        sp = float(np.hypot(newv[k, 0], newv[k, 1]))
        if sp > 0.012:
            newv[k] = newv[k] * (0.012 / sp)
    return cur, newv, support


def _height_grid(frame, cams=("front", "wrist"), zlo=0.006, zhi=0.06):
    """Max point height per grid cell (0 where empty) from the given cameras, robot near a low TCP removed."""
    h = np.zeros((NG, NG))
    tcp = _tcp(frame)
    for cam in cams:
        P = _world_points(frame, cam)
        if P is None:
            continue
        m = (P[:, 2] > zlo) & (P[:, 2] < zhi)
        if tcp is not None and tcp[2] < 0.13:
            m = m & (np.hypot(P[:, 0] - tcp[0], P[:, 1] - tcp[1]) > ROBOT_R)
        Q = P[m]
        if len(Q) == 0:
            continue
        ix, iy, ok = _cells(Q)
        np.maximum.at(h, (ix[ok], iy[ok]), Q[ok, 2])
    return h


def _find_button(frame, exclude=None, want_mask=False):
    """The button: the widest low blob (max height 2.4-3.9 cm, footprint >= 4.5 cm). Returns [x, y] or None."""
    h = _height_grid(frame)
    if exclude is not None:
        h = np.where(exclude, 0.0, h)
    mask = h > 0.0
    if not mask.any():
        return None
    lab = _components(mask)
    ii, jj = np.nonzero(mask)
    ls = lab[ii, jj]
    best = None
    for l in np.unique(ls):
        s = ls == l
        if s.sum() < 40:
            continue
        zm = float(h[ii[s], jj[s]].max())
        ex = (ii[s].max() - ii[s].min() + 1) * CELL
        ey = (jj[s].max() - jj[s].min() + 1) * CELL
        if zm < 0.024 or zm > 0.039 or min(ex, ey) < 0.045 or max(ex, ey) > 0.12:
            continue
        # centre of the footprint's robust extent
        x = GX0 + (0.5 * (np.percentile(ii[s], 5) + np.percentile(ii[s], 95)) + 0.5) * CELL
        y = GY0 + (0.5 * (np.percentile(jj[s], 5) + np.percentile(jj[s], 95)) + 0.5) * CELL
        n = int(s.sum())
        if best is None or n > best[0]:
            best = (n, float(x), float(y), l)
    if best is None:
        return None
    if want_mask:
        return [best[1], best[2]], _dilate(lab == best[3], 1)
    return [best[1], best[2]]


def _fingers(frame):
    f = getattr(frame, "fingers", None)
    if f is None:
        return None
    a = np.asarray(f, float).reshape(-1)
    if len(a) == 0:
        return None
    return float(a.mean())


def _button_mask(button, r=0.04):
    xs, ys = _grid_xy()
    if button is None:
        return np.zeros((NG, NG), bool)
    return (xs[:, None] - button[0]) ** 2 + (ys[None, :] - button[1]) ** 2 < r * r


def _init_tracks(g):
    """Object seeds from one grid: blob fragments closer than 3 cm are merged, footprints longer than 6.5 cm
    (two touching objects) are split in two along their principal axis."""
    bl = _blobs(g, 1.0)
    if not bl:
        return np.zeros((0, 2))
    xs, ys = _grid_xy()
    mask = g > 0
    ii, jj = np.nonzero(mask)
    cx, cy = xs[ii], ys[jj]
    W = g[ii, jj]
    lab = _components(mask)
    ls = lab[ii, jj]
    # one entry per component: label, centroid, weight
    comps = []
    for l in np.unique(ls):
        s = ls == l
        w = float(W[s].sum())
        comps.append([[int(l)], float((cx[s] * W[s]).sum() / w), float((cy[s] * W[s]).sum() / w), w])
    merged = True
    while merged:
        merged = False
        for a in range(len(comps)):
            for b in range(a + 1, len(comps)):
                A, B = comps[a], comps[b]
                if math.hypot(A[1] - B[1], A[2] - B[2]) < 0.03:
                    w = A[3] + B[3]
                    comps[a] = [A[0] + B[0], (A[1] * A[3] + B[1] * B[3]) / w, (A[2] * A[3] + B[2] * B[3]) / w, w]
                    comps.pop(b)
                    merged = True
                    break
            if merged:
                break
    pts = []
    for c in comps:
        if c[3] < 1.5:
            continue
        s = np.isin(ls, c[0])
        P = np.stack([cx[s], cy[s]], 1)
        w = W[s]
        if len(P) >= 6:
            C = P - (P * w[:, None]).sum(0) / w.sum()
            cov = (C * w[:, None]).T @ C / w.sum()
            ev, evec = np.linalg.eigh(cov)
            ax = evec[:, 1]
            proj = C @ ax
            length = float(np.percentile(proj, 97) - np.percentile(proj, 3))
            if length > 0.065:
                lo = proj < 0
                pts.append(list((P[lo] * w[lo][:, None]).sum(0) / w[lo].sum()))
                pts.append(list((P[~lo] * w[~lo][:, None]).sum(0) / w[~lo].sum()))
                continue
        pts.append([c[1], c[2]])
    return np.array(pts, float).reshape(-1, 2)


def _reacquire(g, tracks, vel, lost):
    """Give each lost track (no support for >= 4 frames) the nearest blob that no live track owns."""
    bl = _blobs(g, 2.0)
    n = 0
    if not bl:
        return tracks, vel, lost, n
    live = [q for q in range(len(tracks)) if lost[q] == 0]
    free = []
    for b in bl:
        if all(math.hypot(b["x"] - tracks[q, 0], b["y"] - tracks[q, 1]) > 0.035 for q in live):
            free.append(b)
    for q in range(len(tracks)):
        if lost[q] < 4 or not free:
            continue
        d = [math.hypot(b["x"] - tracks[q, 0], b["y"] - tracks[q, 1]) for b in free]
        i = int(np.argmin(d))
        if d[i] < 0.15:
            tracks[q] = [free[i]["x"], free[i]["y"]]
            vel[q] = [0.0, 0.0]
            lost[q] = 0
            free.pop(i)
            n += 1
    return tracks, vel, lost, n


def _video_target(frames, button=None, stride=1, button_mask=None):
    """Find the object grasped in the task video and follow it through the shuffle with joint mean-shift tracking.

    Returns dict(found, xy, note, n_objects, tracks)."""
    demo = [f for f in frames if getattr(f, "phase", "") == "demo"]
    if len(demo) < 5:
        return {"found": False, "note": "no video frames"}
    g_i = None
    r_i = None
    for i, f in enumerate(demo):
        fw = _fingers(f)
        t = _tcp(f)
        if fw is None or t is None:
            continue
        if g_i is None and fw < 0.03 and t[2] < 0.08:
            g_i = i
        elif g_i is not None and fw > 0.03:
            r_i = i
            break
    if g_i is None or r_i is None:
        return {"found": False, "note": "no grasp/release in video"}
    rel = _tcp(demo[r_i])[:2].copy()
    # start tracking once the gripper is up and has come to rest (objects are still in place then)
    s_i = None
    first_up = None
    for i in range(r_i, len(demo)):
        t = _tcp(demo[i])
        if t is None or t[2] <= 0.13:
            continue
        if first_up is None:
            first_up = i
        if i >= 3 and t[2] > 0.17:
            t3 = _tcp(demo[i - 3])
            if t3 is not None and float(np.linalg.norm(t[:3] - t3[:3])) < 0.002:
                s_i = i
                break
        if i - first_up > 90:
            s_i = i
            break
    if s_i is None:
        s_i = first_up if first_up is not None else len(demo) - 1
    ex = _static_exclusion(demo[0])
    bm = button_mask
    if bm is None and button is not None:
        bm = _button_mask(button)
    g = _object_grid(demo[s_i], exclude=ex, top_only=bm)
    tracks = _init_tracks(g)
    note = ""
    if len(tracks) == 0:
        return {"found": True, "xy": [float(rel[0]), float(rel[1])], "note": "no objects after release", "n_objects": 0}
    d = np.hypot(tracks[:, 0] - rel[0], tracks[:, 1] - rel[1])
    k = int(np.argmin(d))
    if d[k] > 0.06:
        tracks = np.vstack([tracks, rel[None, :]])
        k = len(tracks) - 1
        note = "target not seen after release"
    vel = np.zeros_like(tracks)
    lost = [0] * len(tracks)
    reacq = 0
    for f in demo[s_i + 1:: max(1, int(stride))]:
        g = _object_grid(f, exclude=ex, top_only=bm)
        tracks, vel, sup = _track_step(g, tracks, vel)
        for q in range(len(tracks)):
            lost[q] = lost[q] + 1 if sup[q] < 1.0 else 0
        if max(lost) >= 4:
            tracks, vel, lost, nre = _reacquire(g, tracks, vel, lost)
            reacq += nre
    if reacq:
        note = (note + "; " if note else "") + "reacquired %d" % reacq
    return {"found": True, "xy": [float(tracks[k, 0]), float(tracks[k, 1])], "note": note, "n_objects": int(len(tracks)),
            "tracks": tracks.tolist(), "k": k}


def _local_points(frame, xy, radius=0.035, cams=("wrist",), zlo=0.028, zhi=0.056):
    """World points of object tops near xy (call with the gripper above zhi, e.g. at the 12/20 cm hover)."""
    out = []
    for cam in cams:
        P = _world_points(frame, cam)
        if P is None:
            continue
        m = (P[:, 2] > zlo) & (P[:, 2] < zhi) & (np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]) < radius)
        out.append(P[m])
    if not out:
        return np.zeros((0, 3))
    return np.concatenate(out, 0)


def _refine(frame, xy, cams=("wrist",), radius=0.035):
    """Recentre on the object near xy from top points: two mean-shift passes. Returns (xy, npts) or (None, n)."""
    c = np.array(xy[:2], float)
    P = _local_points(frame, c, radius, cams)
    n = len(P)
    if n < 15:
        return None, n
    for r in (radius, 0.028):
        P = _local_points(frame, c, r, cams)
        if len(P) < 15:
            break
        c = P[:, :2].mean(0)
    return [float(c[0]), float(c[1])], int(len(P))


def _grasp_yaw(pts, prefer=0.0):
    """Gripper yaw whose closing axis (-sin yaw, cos yaw) spans the object's narrowest width.

    Searches yaw over [-pi/2, pi/2) at 3 degrees; ties within 3 mm favour the yaw nearest `prefer`."""
    if pts is None or len(pts) < 10:
        return float(prefer), None
    q = pts[:, :2] - pts[:, :2].mean(0)
    best = []
    for k in range(60):
        a = -math.pi / 2 + k * math.pi / 60
        w = -q[:, 0] * math.sin(a) + q[:, 1] * math.cos(a)
        ext = float(np.percentile(w, 97) - np.percentile(w, 3))
        best.append((ext, a))
    emin = min(b[0] for b in best)
    cands = [b for b in best if b[0] <= emin + 0.003]
    # gripper yaw is equivalent modulo pi
    a = min(cands, key=lambda b: abs(((b[1] - prefer + math.pi / 2) % math.pi) - math.pi / 2))[1]
    return float(a), float(emin)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi
