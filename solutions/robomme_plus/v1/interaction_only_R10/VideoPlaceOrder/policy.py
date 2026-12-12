"""VideoPlaceOrder policy: watch the video, track targets, place cube on k-th visited target."""

TARGET_Z = 0.008          # table-top height of the flat target discs (m)
CUBE_HALF = 0.02          # half edge of the cubes (m)
GRASP_Z = 0.019           # TCP height used by the expert to grasp / release a cube
SAFE_Z = 0.15             # transit height
TARGET_MATCH = 0.05       # max distance between a release point and a target centre
CUBE_BIAS = 0.007          # measured top-centroid bias toward the front camera (m)
TRACK_GATE = 0.055        # pixel-to-target association radius while tracking
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
            "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4,
            "5th": 5, "6th": 6, "7th": 7, "8th": 8, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
            "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6}
COLORS = ("red", "green", "blue")



def _parse_goal(goal):
    """(colour, k): k >= 1 is the k-th placement; k = -1 last, -2 second to last."""
    text = str(goal or "").lower().replace(",", " ").replace(".", " ").replace("-", " ")
    words = text.split()
    color = None
    for c in COLORS:
        if c in words:
            color = c
            break
    k = None
    for i, w in enumerate(words):
        if w in ("last", "final", "latest", "most"):
            if i >= 2 and words[i - 1] == "to" and words[i - 2] in ORDINALS:
                k = -ORDINALS[words[i - 2]]
            elif w != "most":
                k = -1
            if k is not None:
                break
    if k is None:
        for i, w in enumerate(words):
            if w in ORDINALS and i + 1 < len(words) and words[i + 1].startswith("target"):
                k = ORDINALS[w]
                break
    if k is None:
        for w in words:
            if w in ORDINALS:
                k = ORDINALS[w]
                break
    return color, (k if k is not None else 1)


def _purple(rgb):
    """Purple/magenta target pixels; tolerant to the coloured, time-varying lighting seen in hard episodes
    (dim targets ~(124,60,151), bright ~(253,104,255); lit wood reaches b-g ~61 at most)."""
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    return (b - g > 70) & (r - g > 30) & (b > 100)


def _color_mask(rgb, color):
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    if color == "red":
        return (r > 70) & (g * 10 < r * 3) & (b * 10 < r * 4)
    if color == "green":
        return (g > 70) & (g > r + 35) & (g > b + 35)
    return (b > 70) & (b > r + 45) & (b > g + 45) & (r * 10 < b * 6)


def _held_color(frame):
    """Colour of the cube held between the fingers, from the wrist camera (bottom-centre region)."""
    w = getattr(frame, "wrist_rgb", None)
    if w is None:
        return None
    w = np.asarray(w)
    H, W = w.shape[0], w.shape[1]
    reg = w[int(H * 0.55):, int(W * 0.3):int(W * 0.95)].astype(np.int32)
    r, g, b = reg[..., 0], reg[..., 1], reg[..., 2]
    cnt = {"red": int(((r > 90) & (g < 45) & (b < 45)).sum()),
           "green": int(((g > 90) & (r < 60) & (b < 60)).sum()),
           "blue": int(((b > 90) & (r < 45) & (g < 45)).sum())}
    best = max(cnt, key=lambda c: cnt[c])
    if cnt[best] < 0.03 * reg.shape[0] * reg.shape[1]:
        return None
    return best


def _calib(frame, fallback):
    K = getattr(frame, "front_K", None)
    E = getattr(frame, "front_extrinsic", None)
    if K is None or E is None:
        return fallback
    return (np.asarray(K, float), np.asarray(E, float))


def _plane_points(vs, us, K, E, z0):
    """World XY of pixels (rows vs, cols us) intersected with plane z=z0."""
    R = E[:, :3]
    t = E[:, 3]
    C = -R.T @ t
    dc = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones(len(us))], 1)
    dw = dc @ R
    s = (z0 - C[2]) / np.where(np.abs(dw[:, 2]) < 1e-9, -1e-9, dw[:, 2])
    p = C[None, :] + s[:, None] * dw
    return p[:, :2], s > 0


def _depth_points(frame, mask, K, E):
    d = getattr(frame, "front_depth", None)
    if d is None:
        return None
    d = np.asarray(d)
    vs, us = np.nonzero(mask & (d > 0))
    if len(vs) == 0:
        return np.zeros((0, 3))
    z = d[vs, us].astype(float) / 1000.0
    pc = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], 1)
    return (pc - E[:, 3]) @ E[:, :3]


def _purple_xy(frame, calib):
    """World XY (on the target plane) of purple pixels that lie on the table (depth check removes the
    lit robot arm, which can look purple under coloured light)."""
    K, E = calib
    m = _purple(np.asarray(frame.front_rgb))
    vs, us = np.nonzero(m)
    if len(vs) == 0:
        return np.zeros((0, 2))
    xy, ok = _plane_points(vs.astype(float), us.astype(float), K, E, TARGET_Z)
    d = getattr(frame, "front_depth", None)
    if d is not None:
        z = np.asarray(d)[vs, us].astype(float) / 1000.0
        has = z > 0
        pc = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], 1)
        wz = ((pc - E[:, 3]) @ E[:, :3])[:, 2]
        ok = ok & (~has | (wz < 0.03))
    xy = xy[ok]
    keep = (np.abs(xy[:, 0]) < 0.6) & (np.abs(xy[:, 1]) < 0.6)
    return xy[keep]


def _cluster(pts, radius=0.05, min_n=30):
    out = []
    pts = np.asarray(pts)
    left = np.ones(len(pts), bool)
    while left.any():
        idx = np.flatnonzero(left)
        # seed at the densest remaining point (approximately)
        c = pts[idx[0]]
        for _ in range(8):
            sel = left & (np.sum((pts - c) ** 2, 1) < radius * radius)
            if not sel.any():
                break
            c = pts[sel].mean(0)
        sel = left & (np.sum((pts - c) ** 2, 1) < radius * radius)
        left = left & ~sel
        left[idx[0]] = False
        if sel.sum() >= min_n:
            out.append([float(c[0]), float(c[1]), int(sel.sum())])
    # merge near duplicates
    merged = []
    for c in sorted(out, key=lambda q: -q[2]):
        if all((c[0] - m[0]) ** 2 + (c[1] - m[1]) ** 2 > (0.6 * radius) ** 2 for m in merged):
            merged.append(c)
    return merged


def _detect_targets(frame, calib):
    return _cluster(_purple_xy(frame, calib))


def _release_events(frames):
    """Places in the video where the gripper released a held cube near the table: list of (index, x, y)."""
    out = []
    prev = None
    for i, f in enumerate(frames):
        fg = getattr(f, "fingers", None)
        tcp = getattr(f, "tcp", None)
        if fg is None or tcp is None:
            return None
        w = float(np.mean(np.asarray(fg, float)))
        if prev is not None:
            pw, ptcp = prev
            if 0.008 < pw < 0.03 and w > pw + 0.004 and float(tcp[2]) < 0.08:
                if not out or i - out[-1][0] > 15:
                    out.append((i, float(tcp[0]), float(tcp[1])))
        prev = (w, tcp)
    return out


def _cube_xyz(frame, color, calib):
    """Goal cube centre estimate (x, y, z, yaw, n_pixels) from the front camera or None."""
    K, E = calib
    mask = _color_mask(np.asarray(frame.front_rgb), color)
    if mask.sum() < 8:
        return None
    pts = _depth_points(frame, mask, K, E)
    if pts is not None and len(pts):
        pts = pts[(pts[:, 2] > 0.006) & (pts[:, 2] < 0.07)]   # cube body only (not lit table, not arm)
    if pts is not None and len(pts) >= 8:
        # keep the largest blob
        c = np.median(pts[:, :2], 0)
        near = np.sum((pts[:, :2] - c) ** 2, 1) < 0.04 ** 2
        pts = pts[near]
        top = pts[pts[:, 2] > pts[:, 2].max() - 0.006]
        if len(top) >= 4:
            xy = top[:, :2].mean(0)
            yaw = _square_yaw(top[:, :2])
            cam = -E[:, :3].T @ E[:, 3]
            dv = cam[:2] - xy
            nv = float(np.linalg.norm(dv))
            if nv > 1e-6:
                xy = xy - CUBE_BIAS * dv / nv   # visible front-face rim biases the top centroid toward the camera
            return [float(xy[0]), float(xy[1]), float(pts[:, 2].max()) - CUBE_HALF, yaw, int(len(pts))]
    vs, us = np.nonzero(mask)
    xy, ok = _plane_points(vs.astype(float), us.astype(float), K, E, 2 * CUBE_HALF)
    xy = xy[ok]
    if len(xy) < 4:
        return None
    c = np.median(xy, 0)
    return [float(c[0]), float(c[1]), CUBE_HALF, None, int(len(xy))]


def _square_yaw(xy):
    """Yaw (mod pi/2, in [-pi/4, pi/4)) of a square from its points: minimal bounding-box area."""
    if len(xy) < 6:
        return None
    p = xy - xy.mean(0)
    best, by = None, 0.0
    for k in range(45):
        a = (k * 2.0 - 45.0) * math.pi / 180.0
        ca, sa = math.cos(a), math.sin(a)
        u = p[:, 0] * ca + p[:, 1] * sa
        v = -p[:, 0] * sa + p[:, 1] * ca
        area = (u.max() - u.min()) * (v.max() - v.min())
        if best is None or area < best:
            best, by = area, a
    return float(by)


def _visual_releases(frames, color, calib_of):
    """Fallback when robot state is missing: cube comes to rest (low) and stays >= 8 frames."""
    out = []
    track = []
    for i, f in enumerate(frames):
        c = _cube_xyz(f, color, calib_of(f))
        if c is None or c[2] > 0.035:
            track = []
            continue
        if track and (c[0] - track[-1][1]) ** 2 + (c[1] - track[-1][2]) ** 2 > 0.01 ** 2:
            track = []
        track.append((i, c[0], c[1]))
        if len(track) == 8:
            if not out or (out[-1][1] - c[0]) ** 2 + (out[-1][2] - c[1]) ** 2 > 0.03 ** 2:
                out.append((i, c[0], c[1]))
    return out[1:] if out else out   # first rest is the cube's initial pose


def _track_targets(frames, calib_of, init):
    """Track target centres through the whole video; returns per-frame positions array [T, N, 2]."""
    pos = np.array([[c[0], c[1]] for c in init], float)
    base = np.array([max(c[2], 1) for c in init], float)
    vel = np.zeros_like(pos)
    hist = []
    for f in frames:
        xy = _purple_xy(f, calib_of(f))
        pred = pos + vel
        newpos = pos.copy()
        if len(xy) and len(pos):
            d2 = np.sum((xy[:, None, :] - pred[None, :, :]) ** 2, 2)
            own = np.argmin(d2, 1)
            dmin = d2[np.arange(len(xy)), own]
            for j in range(len(pos)):
                sel = (own == j) & (dmin < TRACK_GATE ** 2)
                n = int(sel.sum())
                if n >= max(12, 0.35 * base[j]):
                    c = xy[sel].mean(0)
                    # refine around the new centre
                    sel2 = np.sum((xy - c) ** 2, 1) < 0.045 ** 2
                    if sel2.sum() >= n * 0.8:
                        c = xy[sel2].mean(0)
                    if np.sum((c - pos[j]) ** 2) > 0.002 ** 2 or n >= 0.7 * base[j]:
                        newpos[j] = c
        vel = 0.5 * vel + 0.5 * (newpos - pos)
        pos = newpos
        hist.append(pos.copy())
    return hist


def _grasp_events(frames):
    """Grasp events in the video: fingers close onto an object near the table: list of (index, x, y)."""
    out = []
    prev = None
    for i, f in enumerate(frames):
        fg = getattr(f, "fingers", None)
        tcp = getattr(f, "tcp", None)
        if fg is None or tcp is None:
            return []
        w = float(np.mean(np.asarray(fg, float)))
        if prev is not None:
            pw = prev
            if pw > 0.03 and 0.008 < w < pw - 0.004 and float(tcp[2]) < 0.08:
                if not out or i - out[-1][0] > 15:
                    out.append((i, float(tcp[0]), float(tcp[1])))
        prev = w
    return out


def _stable_targets(frames, calib_of):
    """Static target centres: per-frame purple clusters pooled over sampled frames; keep clusters that
    appear in at least 40% of the sampled frames (rejects transient flicker frames and arm occlusion)."""
    n = len(frames)
    idx = sorted(set(list(range(0, n, max(1, n // 60))) + list(range(max(0, n - 12), n))))
    pool = []
    for i in idx:
        for c in _detect_targets(frames[i], calib_of(frames[i])):
            pool.append((c[0], c[1], i))
    used = [False] * len(pool)
    out = []
    order = sorted(range(len(pool)), key=lambda q: 0)
    for a in order:
        if used[a]:
            continue
        pts = [b for b in range(len(pool)) if not used[b] and
               (pool[b][0] - pool[a][0]) ** 2 + (pool[b][1] - pool[a][1]) ** 2 < 0.015 ** 2]
        if not pts:
            continue
        cx = float(np.median([pool[b][0] for b in pts]))
        cy = float(np.median([pool[b][1] for b in pts]))
        pts = [b for b in range(len(pool)) if not used[b] and
               (pool[b][0] - cx) ** 2 + (pool[b][1] - cy) ** 2 < 0.015 ** 2]
        if not pts:
            continue
        for b in pts:
            used[b] = True
        nfr = len(set(pool[b][2] for b in pts))
        cx = float(np.median([pool[b][0] for b in pts]))
        cy = float(np.median([pool[b][1] for b in pts]))
        out.append([cx, cy, nfr])
    keep = [c for c in out if c[2] >= 0.4 * len(idx)]
    merged = []
    for c in sorted(keep, key=lambda q: -q[2]):
        if all((c[0] - m[0]) ** 2 + (c[1] - m[1]) ** 2 > 0.03 ** 2 for m in merged):
            merged.append(c)
    return merged, len(idx)


def _cube_color_at(frame, calib, x, y, radius=0.035):
    """Which known cube colour has its estimate nearest (x, y) in this frame (None if none close)."""
    best, bd = None, radius * radius
    for c in COLORS:
        e = _cube_xyz(frame, c, calib)
        if e is None or e[4] < 8:
            continue
        d = (e[0] - x) ** 2 + (e[1] - y) ** 2
        if d < bd:
            best, bd = c, d
    return best


def _best_assignment(P, B):
    """Permutation perm (len(P)) minimising sum |P[i] - B[perm[i]]| (brute force for small N, else greedy)."""
    n = len(P)
    D = np.sqrt(np.sum((np.asarray(P)[:, None, :] - np.asarray(B)[None, :, :]) ** 2, 2))
    if n <= 7:
        best, bc = None, None
        stack = [([], 0.0)]
        while stack:
            perm, c = stack.pop()
            if bc is not None and c >= bc:
                continue
            if len(perm) == n:
                best, bc = perm, c
                continue
            i = len(perm)
            for j in range(n):
                if j not in perm:
                    stack.append((perm + [j], c + float(D[i, j])))
        return best, float(bc)
    perm, used, c = [-1] * n, set(), 0.0
    pairs = sorted((float(D[i, j]), i, j) for i in range(n) for j in range(n))
    for d, i, j in pairs:
        if perm[i] < 0 and j not in used:
            perm[i] = j
            used.add(j)
            c += d
    return perm, c


GRID_RES = 0.005
GRID_X0, GRID_Y0, GRID_NX, GRID_NY = -0.6, -0.6, 240, 240
SUPPORT_R = 9            # cells (0.045 m): purple pixels counted around a predicted target centre
SUPPORT_MIN = 20         # purple pixels needed to call a predicted centre "seen"
SWAP_RB = 0.165          # swap paths bulge out to this half-separation when the pair is closer
RUN_GAP = 8              # static frames that still belong to the same motion run


def _frame_static(dets, base, tol=0.035):
    """True when every detected target cluster sits on a base (rest) position."""
    if not dets:
        return True
    for c in dets:
        if min((c[0] - b[0]) ** 2 + (c[1] - b[1]) ** 2 for b in base) > tol * tol:
            return False
    return True


def _support_grid(xy):
    """Integral image of purple-pixel counts on a world XY grid."""
    g = np.zeros((GRID_NX + 1, GRID_NY + 1), float)
    if len(xy):
        ix = np.floor((xy[:, 0] - GRID_X0) / GRID_RES).astype(int)
        iy = np.floor((xy[:, 1] - GRID_Y0) / GRID_RES).astype(int)
        ok = (ix >= 0) & (ix < GRID_NX) & (iy >= 0) & (iy < GRID_NY)
        h = np.zeros((GRID_NX, GRID_NY), float)
        np.add.at(h, (ix[ok], iy[ok]), 1.0)
        g[1:, 1:] = np.cumsum(np.cumsum(h, 0), 1)
    return g


def _occ_grid(frame, cal):
    """Boolean grid (GRID_NX x GRID_NY): table point at the cell centre is hidden behind something in the
    front depth image (arm, held cube). Cells outside the image count as occluded (unknown)."""
    occ = np.ones((GRID_NX, GRID_NY), bool)
    d = getattr(frame, "front_depth", None)
    if d is None or cal is None:
        return np.zeros((GRID_NX, GRID_NY), bool)
    K, E = cal
    d = np.asarray(d)
    xs = GRID_X0 + (np.arange(GRID_NX) + 0.5) * GRID_RES
    ys = GRID_Y0 + (np.arange(GRID_NY) + 0.5) * GRID_RES
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, TARGET_Z)], 1)
    pc = P @ E[:, :3].T + E[:, 3]
    zc = pc[:, 2]
    good = zc > 1e-6
    u = np.zeros(len(zc), int)
    v = np.zeros(len(zc), int)
    u[good] = np.round(K[0, 0] * pc[good, 0] / zc[good] + K[0, 2]).astype(int)
    v[good] = np.round(K[1, 1] * pc[good, 1] / zc[good] + K[1, 2]).astype(int)
    inside = good & (u >= 0) & (v >= 0) & (u < d.shape[1]) & (v < d.shape[0])
    meas = np.zeros(len(zc))
    meas[inside] = d[v[inside], u[inside]].astype(float) / 1000.0
    o = np.ones(len(zc), bool)
    o[inside] = (meas[inside] > 0) & (meas[inside] < zc[inside] - 0.03)
    o[inside & (meas <= 0)] = False
    occ = o.reshape(GRID_NX, GRID_NY)
    return occ


def _smoothstep_v(u):
    u = np.clip(u, 0.0, 1.0)
    return 3 * u * u - 2 * u * u * u


def _swap_path(bp, bq, s, dr):
    """Vectorised positions (arrays) at progress s of the target moving from rest bp to rest bq on a
    pair-swap path: rotation by dr*pi*s about the pair midpoint; the half-separation moves from its rest
    value toward SWAP_RB at mid-swap (observed for pairs closer and farther than SWAP_RB)."""
    mx, my = (bp[0] + bq[0]) / 2.0, (bp[1] + bq[1]) / 2.0
    vx, vy = bp[0] - mx, bp[1] - my
    r0 = math.sqrt(vx * vx + vy * vy)
    sc = (r0 + (SWAP_RB - r0) * np.sin(math.pi * s)) / max(r0, 1e-6)
    th = dr * math.pi * s
    c, sn = np.cos(th), np.sin(th)
    return mx + sc * (c * vx - sn * vy), my + sc * (sn * vx + c * vy)


def _path_score(G, O, tsa, xs, ys):
    """Fraction of unoccluded frames in which purple supports the predicted centres (xs, ys)."""
    i = np.floor((xs - GRID_X0) / GRID_RES).astype(int)
    j = np.floor((ys - GRID_Y0) / GRID_RES).astype(int)
    inside = (i >= 0) & (i < GRID_NX) & (j >= 0) & (j < GRID_NY)
    i = np.clip(i, 0, GRID_NX - 1)
    j = np.clip(j, 0, GRID_NY - 1)
    i0, i1 = np.clip(i - SUPPORT_R, 0, GRID_NX), np.clip(i + SUPPORT_R + 1, 0, GRID_NX)
    j0, j1 = np.clip(j - SUPPORT_R, 0, GRID_NY), np.clip(j + SUPPORT_R + 1, 0, GRID_NY)
    cnt = G[tsa, i1, j1] - G[tsa, i0, j1] - G[tsa, i1, j0] + G[tsa, i0, j0]
    seen = (cnt >= SUPPORT_MIN) & inside
    occ = O[tsa, i, j] | ~inside
    valid = seen | ~occ
    nv = int(valid.sum())
    if nv < 4:
        return 0.5
    return float(seen.sum()) / nv


def _run_scores(G, O, ts, base, tmid, T, dirs_out=None):
    """S[p][q]: support of the path p->q (q == p: stay at rest) over local frame indices ts.
    dirs_out (dict) receives the better rotation direction of each path."""
    n = len(base)
    tsa = np.asarray(ts, int)
    s = _smoothstep_v((tsa - tmid) / T + 0.5)
    S = [[0.0] * n for _ in range(n)]
    for p in range(n):
        S[p][p] = _path_score(G, O, tsa, np.full(len(tsa), base[p][0]), np.full(len(tsa), base[p][1]))
        for q in range(n):
            if q == p:
                continue
            best, bd = -1.0, 1
            for dr in (1, -1):
                xs, ys = _swap_path(base[p], base[q], s, dr)
                v = _path_score(G, O, tsa, xs, ys)
                if v > best:
                    best, bd = v, dr
            S[p][q] = best
            if dirs_out is not None:
                dirs_out[(p, q)] = bd
    return S


def _top_involutions(S, keep=10, slack=0.5):
    """Involutions (pair swaps) whose summed support is within `slack` of the best, best first."""
    n = len(S)
    pair_ok = [[(S[p][q] + S[q][p]) >= 1.2 for q in range(n)] for p in range(n)]
    found = []
    stack = [(list(range(n)), [-1] * n, 0.0)]
    while stack:
        free, perm, sc = stack.pop()
        if not free:
            found.append((sc, list(perm)))
            continue
        p = free[0]
        rest = free[1:]
        q1 = list(perm)
        q1[p] = p
        stack.append((rest, q1, sc + S[p][p]))
        for q in rest:
            if not pair_ok[p][q]:
                continue
            q2 = list(perm)
            q2[p], q2[q] = q, p
            stack.append(([r for r in rest if r != q], q2, sc + S[p][q] + S[q][p]))
    found.sort(key=lambda a: -a[0])
    if not found:
        return []
    top = found[0][0]
    return [(sc / n, perm) for sc, perm in found[:keep] if sc >= top - slack]


def _joint_cost(xys, occs, lo, base, perm, dirs, tmid, T):
    """Whole-scene consistency of one swap hypothesis: predicted target centres not seen although
    visible (misses) + purple pixels far from every predicted centre (unexplained / 60)."""
    n = len(base)
    ts = [t for t in range(int(tmid - T / 2) - 2, int(tmid + T / 2) + 3) if lo <= t < lo + len(occs)]
    if not ts:
        return 1e9
    tsa = np.asarray(ts, float)
    s = _smoothstep_v((tsa - tmid) / T + 0.5)
    P = np.zeros((len(ts), n, 2))
    for p in range(n):
        q = perm[p]
        if q == p:
            P[:, p, 0], P[:, p, 1] = base[p][0], base[p][1]
        else:
            xs, ys = _swap_path(base[p], base[q], s, dirs.get((p, q), 1))
            P[:, p, 0], P[:, p, 1] = xs, ys
    miss, unexp = 0, 0
    for k, t in enumerate(ts):
        xy = xys[t]
        if len(xy):
            d2 = np.sum((xy[:, None, :] - P[k][None, :, :]) ** 2, 2)
            unexp += int((np.min(d2, 1) > 0.05 ** 2).sum())
            cnt = (d2 < 0.045 ** 2).sum(0)
        else:
            cnt = np.zeros(n)
        O = occs[t - lo]
        for j in range(n):
            if cnt[j] >= SUPPORT_MIN:
                continue
            i = int(math.floor((P[k, j, 0] - GRID_X0) / GRID_RES))
            jj = int(math.floor((P[k, j, 1] - GRID_Y0) / GRID_RES))
            if 0 <= i < GRID_NX and 0 <= jj < GRID_NY and not O[i, jj]:
                miss += 1
    return miss + unexp / 60.0


def _best_involution(S):
    """Pair swaps (matching with singletons) maximising total support; returns (perm, mean score)."""
    n = len(S)
    best = [None, -1.0]
    stack = [(list(range(n)), [-1] * n, 0.0)]
    while stack:
        free, perm, sc = stack.pop()
        if not free:
            if sc > best[1]:
                best[0], best[1] = list(perm), sc
            continue
        p = free[0]
        rest = free[1:]
        q1 = list(perm)
        q1[p] = p
        stack.append((rest, q1, sc + S[p][p]))
        for q in rest:
            q2 = list(perm)
            q2[p], q2[q] = q, p
            stack.append(([r for r in rest if r != q], q2, sc + S[p][q] + S[q][p]))
    return best[0], best[1] / max(1, n)


def _motion_runs(frames, xys, base):
    """Frame spans where a sizeable purple cluster lies away from every rest position (swap in progress)."""
    B = np.asarray(base, float)
    flags = []
    for xy in xys:
        moving = False
        if len(xy):
            d2 = np.min(np.sum((xy[:, None, :] - B[None, :, :]) ** 2, 2), 1)
            far = xy[d2 > 0.05 ** 2]
            if len(far) >= 40:
                dets = _cluster(far, 0.05, 40)
                moving = len(dets) > 0
        flags.append(moving)
    runs = []
    for i, m in enumerate(flags):
        if not m:
            continue
        if runs and i - runs[-1][1] <= RUN_GAP:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return [r for r in runs if r[1] - r[0] >= 3]


def _explain(G, O, lo, hi, base, centres, xys=None):
    """Best (perm, score, T, tmid) over swap timings with run centre in `centres` (frame indices).
    Candidates within a small support margin are re-ranked by the whole-scene joint cost."""
    cands = {}
    for T in (30.0, 33.0, 36.0, 40.0):
        for tmid in centres:
            ts = [t - lo for t in range(int(tmid - T / 2) - 2, int(tmid + T / 2) + 3) if lo <= t < hi]
            if len(ts) < 6:
                continue
            dirs = {}
            S = _run_scores(G, O, ts, base, tmid - lo, T, dirs)
            for sc, perm in _top_involutions(S):
                key = tuple(perm)
                if key not in cands or sc > cands[key][0]:
                    cands[key] = (sc, T, tmid, dirs)
    if not cands:
        return None
    ranked = sorted(cands.items(), key=lambda kv: -kv[1][0])
    best_sc = ranked[0][1][0]
    short = [kv for kv in ranked if kv[1][0] >= best_sc - 0.06][:10]
    if xys is None or len(short) == 1:
        k, v = ranked[0]
        return (list(k), v[0], v[1], v[2])
    best = None
    for k, (sc, T, tmid, dirs) in short:
        c = _joint_cost(xys, O, lo, base, list(k), dirs, tmid, T)
        if best is None or c < best[0]:
            best = (c, list(k), sc, T, tmid)
    return (best[1], best[2], best[3], best[4])


def _track_identities(frames, calib_of, base, ident, events, debug=None):
    """Follow target identities through the swap motions (model based).

    base: rest positions; ident[p] = identity resting at base position p. Each motion run is explained by
    the set of pair swaps whose predicted paths are best supported by purple pixels (occluded predictions
    ignored). Runs longer than one swap are also tried as two consecutive swap sets.
    events: {frame_index: (x, y)} -> identity at the rest position nearest (x, y) at that frame.
    Returns (ident, {frame_index: identity}, n_runs, worst_mean_support)."""
    base = [[float(b[0]), float(b[1])] for b in base]
    n = len(base)
    ident = list(ident)
    xys = [_purple_xy(f, calib_of(f)) for f in frames]
    runs = _motion_runs(frames, xys, base)
    perms = []
    worst = 1.0
    for (s, e) in runs:
        lo, hi = max(0, s - 14), min(len(frames), e + 15)
        G = np.stack([_support_grid(xys[t]) for t in range(lo, hi)])
        O = np.stack([_occ_grid(frames[t], calib_of(frames[t])) for t in range(lo, hi)])
        L = e - s
        mid = (s + e) / 2.0
        if L <= 34:
            cands = [mid - 4, mid - 2, mid, mid + 2]
        else:
            cands = [float(c) for c in range(s + 13, e - 12, 2)] or [mid]
        one = _explain(G, O, lo, hi, base, cands, xys)
        chosen = [(one[3], one[0])]
        sc = one[1]
        if L > 40 and one[1] < 0.97:
            best2 = None
            cache = {}
            for c in range(s + 13, e - 12, 3):
                cache[c] = _explain(G, O, lo, hi, base, [float(c)], None)
            for c1 in range(s + 13, e - 12, 3):
                for c2 in range(c1 + 27, e - 12, 3):
                    a = cache.get(c1)
                    b = cache.get(c2)
                    if a is None or b is None:
                        continue
                    v = (a[1] + b[1]) / 2.0
                    if best2 is None or v > best2[0]:
                        best2 = (v, a, b)
            if best2 is not None and best2[0] > one[1] + 0.03:
                a = _explain(G, O, lo, hi, base, [best2[1][3]], xys) or best2[1]
                b = _explain(G, O, lo, hi, base, [best2[2][3]], xys) or best2[2]
                best2 = (best2[0], a, b)
                chosen = [(best2[1][3], best2[1][0]), (best2[2][3], best2[2][0])]
                sc = best2[0]
        for c in chosen:
            perms.append(c)
        worst = min(worst, sc)
        if debug is not None:
            debug.append([s, e, [c[1] for c in chosen], round(sc, 3), [round(c[0], 1) for c in chosen]])
    perms.sort(key=lambda q: q[0])
    out = {}
    ri = 0
    for t in range(len(frames)):
        while ri < len(perms) and perms[ri][0] <= t:
            perm = perms[ri][1]
            nid = list(ident)
            for p in range(n):
                nid[perm[p]] = ident[p]
            ident = nid
            ri += 1
        if t in events:
            x, y = events[t]
            dd = [(b[0] - x) ** 2 + (b[1] - y) ** 2 for b in base]
            j = int(np.argmin(dd))
            out[t] = ident[j] if dd[j] < TARGET_MATCH ** 2 else None
    return ident, out, len(runs), worst


def _analyze_video(frames, goal):
    color, k = _parse_goal(goal)
    demo = [f for f in frames if getattr(f, "phase", "exec") == "demo"]
    cur = frames[-1]
    base_cal = _calib(cur, None)
    if base_cal is None:
        for f in frames:
            base_cal = _calib(f, None)
            if base_cal is not None:
                break

    def calib_of(f):
        return _calib(f, base_cal)

    info = {"color": color, "k": k, "n_demo": len(demo)}
    targets, nsamp = _stable_targets(frames, calib_of)
    base = [[c[0], c[1]] for c in targets]
    info["targets"] = [[round(c[0], 4), round(c[1], 4)] for c in base]
    info["base"] = base
    info["ident"] = list(range(len(base)))
    if not demo or not base:
        return info
    rel = _release_events(demo)
    if rel is None:
        rel = _visual_releases(demo, color, calib_of)
        info["release_source"] = "visual"
        grasps = []
    else:
        info["release_source"] = "robot_state"
        grasps = _grasp_events(demo)
    info["releases"] = [[i, round(x, 3), round(y, 3)] for (i, x, y) in rel]
    rel_col = []
    for (i, x, y) in rel:
        # colour of the cube carried into this release: wrist camera while holding, majority vote
        g0 = 0
        for (gi, gx, gy) in grasps:
            if gi < i:
                g0 = gi
        votes = {}
        lo = g0 + 5 if grasps else max(0, i - 60)
        hi = i - 2
        stride = max(1, (hi - lo) // 12) if hi > lo else 1
        for j in range(lo, hi, stride):
            fg = getattr(demo[j], "fingers", None)
            if fg is not None and not (0.008 < float(np.mean(np.asarray(fg, float))) < 0.035):
                continue
            c = _held_color(demo[j])
            if c is not None:
                votes[c] = votes.get(c, 0) + 1
        if votes:
            rel_col.append(max(votes, key=lambda c: votes[c]))
        else:
            j = min(len(demo) - 1, i + 12)
            rel_col.append(_cube_color_at(demo[j], calib_of(demo[j]), x, y))
    info["release_colors"] = rel_col
    home = None
    for n_r, (i, x, y) in enumerate(rel):
        if color is not None and rel_col[n_r] is not None and rel_col[n_r] != color:
            continue
        prev = [g for g in grasps if g[0] < i]
        if prev:
            home = (prev[-1][1], prev[-1][2])   # grasp preceding the goal cube's first release = start pose
        break
    events = {}
    for (i, x, y) in rel:
        events[i] = (x, y)
    ident, at, runs, worst = _track_identities(frames, calib_of, base, list(range(len(base))), events)
    info["ident"] = ident
    info["swap_runs"] = runs
    info["swap_cost"] = round(worst, 4)
    seq = []
    for n_r, (i, x, y) in enumerate(rel):
        if color is not None and rel_col[n_r] is not None and rel_col[n_r] != color:
            continue
        dmin = min(math.sqrt((b[0] - x) ** 2 + (b[1] - y) ** 2) for b in base)
        if home is not None and (x - home[0]) ** 2 + (y - home[1]) ** 2 < 0.03 ** 2 and dmin > 0.03:
            continue   # cube returned to its start pose: not a target placement
        tid = at.get(i)
        if tid is None:
            continue
        seq.append(int(tid))
    info["sequence"] = seq
    if seq:
        kk = k - 1 if k > 0 else len(seq) + k
        kk = max(0, min(kk, len(seq) - 1))
        tid = seq[kk]
        p = ident.index(tid)
        tx, ty = float(base[p][0]), float(base[p][1])
        # the expert's release points are centred on targets: refine the rest position with them
        near = [(x, y) for (i, x, y) in rel if (x - tx) ** 2 + (y - ty) ** 2 < 0.025 ** 2]
        if near:
            tx = 0.5 * tx + 0.5 * float(np.mean([q[0] for q in near]))
            ty = 0.5 * ty + 0.5 * float(np.mean([q[1] for q in near]))
        info["target"] = [tx, ty]
        info["target_id"] = tid
    return info


def _fallback_analysis(frames, goal):
    """Used only if the full analysis raises: k-th release position of the goal cube, snapped to a target."""
    color, k = _parse_goal(goal)
    info = {"color": color, "k": k, "sequence": []}
    demo = [f for f in frames if getattr(f, "phase", "exec") == "demo"]
    rel = _release_events(demo) or []
    grasps = _grasp_events(demo)
    if grasps:
        h = grasps[0]
        rel = [r for r in rel if (r[1] - h[1]) ** 2 + (r[2] - h[2]) ** 2 > 0.03 ** 2]
    if rel:
        kk = k - 1 if k > 0 else len(rel) + k
        kk = max(0, min(kk, len(rel) - 1))
        info["target"] = [rel[kk][1], rel[kk][2]]
    return info


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _grasp_yaw(cube_yaw, cur_yaw):
    """Gripper yaw aligned with cube faces, the one of four equivalent closest to the current yaw."""
    if cube_yaw is None:
        return cur_yaw
    best = None
    for q in range(-4, 5):
        y = cube_yaw + q * math.pi / 2
        if best is None or abs(_wrap(y - cur_yaw)) < abs(_wrap(best - cur_yaw)):
            best = y
    return cur_yaw + _wrap(best - cur_yaw)


def _move(robot, x, y, z, yaw, grip, max_step=0.01, settle=40, tol=0.003):
    f = robot.now()
    p = np.asarray(f.tcp, float)
    roll, pitch = float(p[3]), 0.0
    if abs(abs(roll) - math.pi) < 0.5:
        roll = -math.pi if roll < 0 else math.pi
    start = p[:3].copy()
    goal = np.array([x, y, z], float)
    dist = float(np.linalg.norm(goal - start))
    y0 = float(p[5])
    dyaw = _wrap(yaw - y0)
    n = max(1, int(math.ceil(max(dist / max_step, abs(dyaw) / 0.05))))
    for i in range(1, n + 1):
        s = i / n
        q = start + (goal - start) * s
        robot.step(q[0], q[1], q[2], roll, pitch, y0 + dyaw * s, grip)
    for _ in range(settle):
        cur = np.asarray(robot.now().tcp, float)
        if np.linalg.norm(cur[:3] - goal) < tol:
            break
        robot.step(x, y, z, roll, pitch, y0 + dyaw, grip)
    cur = np.asarray(robot.now().tcp, float)
    return float(np.linalg.norm(cur[:3] - goal))


def _hold(robot, grip, n):
    f = robot.now()
    p = np.asarray(f.tcp, float)
    roll = float(p[3])
    if abs(abs(roll) - math.pi) < 0.5:
        roll = -math.pi if roll < 0 else math.pi
    for _ in range(n):
        robot.step(p[0], p[1], p[2], roll, 0.0, p[5], grip)


def act_pick(robot, x, y, yaw, z=GRASP_Z):
    """Open gripper, go above (x, y), descend to grasp height z, close, lift to SAFE_Z.
    Returns finger width after lifting (about 0.018 when a cube is held, ~0 when empty)."""
    _move(robot, robot.now().tcp[0], robot.now().tcp[1], max(SAFE_Z, float(robot.now().tcp[2])), yaw, 1.0)
    _move(robot, x, y, SAFE_Z, yaw, 1.0)
    _move(robot, x, y, z + 0.03, yaw, 1.0)
    err = _move(robot, x, y, z, yaw, 1.0, max_step=0.006)
    _hold(robot, -1.0, 12)
    _move(robot, x, y, SAFE_Z, yaw, -1.0)
    w = float(np.mean(np.asarray(robot.now().fingers, float)))
    return {"finger_width": w, "holding": bool(w > 0.006), "reach_error": err}


def act_place(robot, x, y, yaw, z=GRASP_Z):
    """Carry the held cube at SAFE_Z to above (x, y), descend to z, open, and retreat upward."""
    _move(robot, robot.now().tcp[0], robot.now().tcp[1], SAFE_Z, yaw, -1.0)
    _move(robot, x, y, SAFE_Z, yaw, -1.0)
    _move(robot, x, y, z + 0.03, yaw, -1.0)
    err = _move(robot, x, y, z, yaw, -1.0, max_step=0.005)
    _hold(robot, 1.0, 10)
    _move(robot, x, y, SAFE_Z, yaw, 1.0)
    return {"placed": True, "reach_error": err}


def act_observe(robot):
    """Hold the current pose (gripper open) for a few control steps."""
    _hold(robot, 1.0, 5)
    return {"observed": True}


def perceive_decide(obs, goal, memory, last):
    """Stage machine: analyse the video once (target order + target swaps), pick the goal-colour cube,
    then place it on the remembered k-th target; retry the pick if the grasp is empty."""
    mem = dict(memory)
    stage = mem.get("stage") or "analyse"
    cur = obs.current
    frames = list(obs.frames)
    tcp = np.asarray(cur.tcp, float)
    if stage == "analyse":
        try:
            info = _analyze_video(frames, goal)
        except (ValueError, IndexError, KeyError, TypeError, ZeroDivisionError, ArithmeticError) as exc:
            info = _fallback_analysis(frames, goal)
            info["error"] = str(exc)[:200]
        mem["base"] = info.get("base")
        mem["ident"] = [int(v) for v in info.get("ident", [])]
        mem["target_id"] = info.get("target_id")
        mem["color"] = info.get("color") or "red"
        mem["order"] = [str(s) for s in info.get("sequence", [])]
        mem["target_pos"] = info.get("target")
        mem["notes"] = str({k: info[k] for k in info if k in ("k", "release_source", "sequence", "target_id",
                                                              "n_demo", "targets", "releases", "release_colors")})[:1500]
        mem["attempts"] = 0
        stage = "pick"
    color = mem.get("color") or "red"
    cal = _calib(cur, None)
    if stage == "pick" and last is not None and mem.get("attempts", 0) > 0:
        held = float(np.mean(np.asarray(cur.fingers, float))) > 0.006
        if held:
            stage = "place"
    if stage == "pick":
        if mem.get("attempts", 0) >= 4:
            stage = "done"
        else:
            c = _cube_xyz(cur, color, cal) if cal is not None else None
            if c is None:
                c = mem.get("cube_pos") or [-0.1, 0.0, CUBE_HALF]
                cy = None
            else:
                cy = c[3]
            mem["cube_pos"] = [float(c[0]), float(c[1]), float(c[2])]
            yaw = _grasp_yaw(cy, float(tcp[5]))
            mem["attempts"] = int(mem.get("attempts", 0)) + 1
            mem["stage"] = "pick"
            return {"memory": _mem_out(mem), "act": {"tool": "act_pick",
                    "args": {"x": float(c[0]), "y": float(c[1]), "yaw": float(yaw)}}}
    if stage == "place":
        held = float(np.mean(np.asarray(cur.fingers, float))) > 0.006
        if not held:
            stage = "pick"
            mem["stage"] = "pick"
            return _retry(obs, goal, mem, last)
        t = mem.get("target_pos")
        base, ident, tid = mem.get("base"), mem.get("ident"), mem.get("target_id")
        if t is not None and base and ident and tid is not None and len(frames) > 5 and cal is not None:
            # targets may keep swapping while we pick: update identities over the frames since the last decision
            dbg = []
            nid, _, nr, _ = _track_identities(frames, lambda f: _calib(f, cal), base, ident, {}, dbg)
            if nr and int(tid) in nid:
                mem["ident"] = [int(v) for v in nid]
                p = nid.index(int(tid))
                t = [float(base[p][0]), float(base[p][1])]
                mem["target_pos"] = t
                mem["notes"] = (str(mem.get("notes")) + " | exec swaps " + str(dbg))[:2000]
        if t is None:
            now = _detect_targets(cur, cal) if cal is not None else []
            t = [now[0][0], now[0][1]] if now else [0.0, 0.0]   # no usable video: guess
        mem["stage"] = "done"
        return {"memory": _mem_out(mem), "act": {"tool": "act_place",
                "args": {"x": float(t[0]), "y": float(t[1]), "yaw": float(tcp[5])}}}
    # done: verify the cube rests on the chosen target; otherwise pick it again (bounded attempts)
    t = mem.get("target_pos")
    if t is not None and cal is not None and int(mem.get("attempts", 0)) < 4 and float(tcp[2]) > 0.08:
        c = _cube_xyz(cur, color, cal)
        if c is not None and c[4] >= 20 and c[2] < 0.035 and \
                (c[0] - t[0]) ** 2 + (c[1] - t[1]) ** 2 > 0.035 ** 2:
            mem["notes"] = str(mem.get("notes")) + " | re-pick: cube off target"
            return _retry(obs, goal, mem, last)
    mem["stage"] = "done"
    return {"memory": _mem_out(mem), "act": {"tool": "act_observe", "args": {}}}


def _retry(obs, goal, memory, last):
    """Re-enter the pick stage after a lost grasp (internal helper exposed as a perceive tool)."""
    mem = dict(memory)
    cur = obs.current
    color = mem.get("color") or "red"
    cal = _calib(cur, None)
    c = _cube_xyz(cur, color, cal) if cal is not None else None
    if c is None or int(mem.get("attempts", 0)) >= 4:
        mem["stage"] = "done"
        return {"memory": _mem_out(mem), "act": {"tool": "act_observe", "args": {}}}
    mem["cube_pos"] = [float(c[0]), float(c[1]), float(c[2])]
    mem["attempts"] = int(mem.get("attempts", 0)) + 1
    mem["stage"] = "pick"
    yaw = _grasp_yaw(c[3], float(np.asarray(cur.tcp, float)[5]))
    return {"memory": _mem_out(mem), "act": {"tool": "act_pick",
            "args": {"x": float(c[0]), "y": float(c[1]), "yaw": float(yaw)}}}


MEMORY_FIELDS = ("stage", "color", "order", "target_pos", "cube_pos", "attempts", "notes", "base", "ident",
                 "target_id")


def _mem_out(mem):
    return {k: mem.get(k) for k in MEMORY_FIELDS}
