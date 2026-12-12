"""VideoUnmaskSwap (RoboMME-Plus) policy.

Shell game with many containers: coloured cubes are shown, identical white containers drop onto them, the
containers slide around (during the task video AND for ~60 control steps after execution starts), then the robot
must lift the containers hiding the requested cube colours in the order given by the instruction (non-final ones
are put back).  Containers are tracked in world XY using RGB-D from both cameras; memory carries the tracker state
across decisions until the shuffle settles, then the ordered pick list."""

HOVER_Z = 0.20
GRASP_Z = 0.062       # expert grasp height (all 11 recorded grasps)
RELEASE_Z = 0.070     # expert put-back release height
GRASP_OFFSET = (-0.0055, 0.0)   # world xy: expert commanded/measured TCP - planner grasp point (11/11 grasps,
                                # -0.0051..-0.0057 in x, independent of yaw); top-face centre == planner point
XMIN, XMAX, YMIN, YMAX = -0.45, 0.25, -0.40, 0.40   # table workspace ROI (world, m)
CELL = 0.01           # static-distractor grid cell (m)
BAND_LO, BAND_HI = 0.045, 0.09    # container body band (container top ~0.073 m; cubes top ~0.034 m)
TOP_LO = 0.064        # container top-face points (0.04 m square, centre == expert grasp point within ~1 mm)
CUBE_HI = 0.045
TRACK_R = 0.04
MIN_PTS = 8
COLOR_WORDS = ("red", "green", "blue", "yellow", "orange", "purple", "pink", "cyan", "black", "white", "gray",
               "grey", "brown")
PROTO = {"red": (230, 5, 5), "green": (5, 230, 5), "blue": (5, 5, 230), "yellow": (230, 230, 5),
         "orange": (230, 160, 5), "purple": (175, 80, 215), "pink": (240, 120, 200), "cyan": (5, 230, 230),
         "black": (50, 50, 50), "white": (222, 222, 222), "gray": (140, 140, 140), "grey": (140, 140, 140),
         "brown": (140, 80, 30)}


# ----------------------------------------------------------------------------------------------- goal parsing
def _goal_items(goal):
    """Ordered list of [colour, plural] from e.g. '... the container hiding the red cube, followed by all
    containers hiding green cubes, and finally the one hiding the blue cube.'"""
    text = str(goal).lower()
    for ch in ",.;:!?()":
        text = text.replace(ch, " ")
    toks = text.split()
    out = []
    for i, w in enumerate(toks):
        if w not in COLOR_WORDS:
            continue
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        if not nxt.startswith("cube"):
            continue
        c = "gray" if w == "grey" else w
        plural = nxt.startswith("cubes")
        back = toks[max(0, i - 4):i]
        if "all" in back or "containers" in back:
            plural = True
        out.append([c, bool(plural)])
    if not out:
        for i, w in enumerate(toks):
            if w in COLOR_WORDS:
                out.append(["gray" if w == "grey" else w, False])
    return out


# ------------------------------------------------------------------------------------------------- geometry
def _rays(frame, view, cache):
    K = getattr(frame, view + "_K", None)
    E = getattr(frame, view + "_extrinsic", None)
    if K is None or E is None:
        return None
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    key = view + ":" + ",".join("%.5f" % v for v in E.ravel())
    if key in cache:
        return cache[key]
    d = getattr(frame, view + "_depth", None)
    if d is None:
        return None
    H, W = np.asarray(d).shape
    v, u = np.mgrid[0:H, 0:W]
    dirc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], np.ones((H, W))], -1)
    R = E[:, :3]
    t = E[:, 3]
    D = (dirc.reshape(-1, 3) @ R)        # R^T * dir, row form
    C = -(R.T @ t)
    cache[key] = (D, C)
    return cache[key]


def _points(frame, view, zlo, zhi, cache, with_rgb=False):
    """World points (N,3) [and their RGB] of `view` with zlo < z < zhi inside the table ROI."""
    d = getattr(frame, view + "_depth", None)
    if d is None:
        return (np.zeros((0, 3)), np.zeros((0, 3))) if with_rgb else np.zeros((0, 3))
    r = _rays(frame, view, cache)
    if r is None:
        return (np.zeros((0, 3)), np.zeros((0, 3))) if with_rgb else np.zeros((0, 3))
    D, C = r
    dz = np.asarray(d).reshape(-1)
    idx = np.flatnonzero(dz > 0)
    P = C[None, :] + (dz[idx].astype(float) / 1000.0)[:, None] * D[idx]
    m = (P[:, 2] > zlo) & (P[:, 2] < zhi) & (P[:, 0] > XMIN) & (P[:, 0] < XMAX) & (P[:, 1] > YMIN) & (P[:, 1] < YMAX)
    if with_rgb:
        rgb = np.asarray(getattr(frame, view + "_rgb")).reshape(-1, 3)[idx][m].astype(float)
        return P[m], rgb
    return P[m]


def _both(frame, zlo, zhi, cache, with_rgb=False):
    a = _points(frame, "front", zlo, zhi, cache, with_rgb)
    b = _points(frame, "wrist", zlo, zhi, cache, with_rgb)
    if with_rgb:
        return np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1]])
    return np.concatenate([a, b])


def _cells(P):
    ix = np.floor((P[:, 0] - XMIN) / CELL).astype(int)
    iy = np.floor((P[:, 1] - YMIN) / CELL).astype(int)
    return ix, iy


def _grid_shape():
    return int(math.ceil((XMAX - XMIN) / CELL)) + 1, int(math.ceil((YMAX - YMIN) / CELL)) + 1


def _static_grid(static_xy):
    g = np.zeros(_grid_shape(), dtype=bool)
    if static_xy:
        S = np.asarray(static_xy, dtype=float).reshape(-1, 2)
        ix, iy = _cells(np.c_[S, np.zeros(len(S))])
        ok = (ix >= 0) & (ix < g.shape[0]) & (iy >= 0) & (iy < g.shape[1])
        g[ix[ok], iy[ok]] = True
    return g


def _drop_static(P, grid):
    if len(P) == 0:
        return P
    ix, iy = _cells(P)
    ix = np.clip(ix, 0, grid.shape[0] - 1)
    iy = np.clip(iy, 0, grid.shape[1] - 1)
    return P[~grid[ix, iy]]


def _components(mask):
    H, W = mask.shape
    big = H * W + 1
    lab = np.where(mask, np.arange(H * W).reshape(H, W), big)
    for _ in range(500):
        p = np.pad(lab, 1, constant_values=big)
        nb = np.minimum(np.minimum(p[:-2, 1:-1], p[2:, 1:-1]), np.minimum(p[1:-1, :-2], p[1:-1, 2:]))
        nb = np.minimum(nb, np.minimum(np.minimum(p[:-2, :-2], p[2:, 2:]), np.minimum(p[:-2, 2:], p[2:, :-2])))
        new = np.where(mask, np.minimum(lab, nb), big)
        if (new == lab).all():
            break
        lab = new
    return lab


def _blobs(P, minpts):
    """Connected components of XY occupancy (1 cm cells, 8-neighbour). Returns list of point-index arrays."""
    if len(P) == 0:
        return []
    ix, iy = _cells(P)
    g = np.zeros(_grid_shape(), dtype=bool)
    ix = np.clip(ix, 0, g.shape[0] - 1)
    iy = np.clip(iy, 0, g.shape[1] - 1)
    g[ix, iy] = True
    lab = _components(g)
    ids = lab[ix, iy]
    out = []
    for u in np.unique(ids):
        s = np.flatnonzero(ids == u)
        if len(s) >= minpts:
            out.append(s)
    return out


def _classify(rgb):
    r, g, b = [float(v) for v in rgb]
    mx = max(r, g, b)
    mn = min(r, g, b)
    sat = (mx - mn) / (mx + 1e-6)
    if sat < 0.25:
        if mx > 110:
            return "white"
        if mx < 80:
            return "black"
        return "gray"
    d = mx - mn + 1e-6
    if mx == r:
        h = ((g - b) / d) % 6 * 60
    elif mx == g:
        h = ((b - r) / d + 2) * 60
    else:
        h = ((r - g) / d + 4) * 60
    if h < 20 or h >= 340:
        return "red" if not (r > 200 and b > 120) else "pink"
    if h < 50:
        return "orange" if mx > 120 else "brown"
    if h < 75:
        return "yellow"
    if h < 170:
        return "green"
    if h < 200:
        return "cyan"
    if h < 255:
        return "blue"
    if h < 300:
        return "purple"
    return "pink"


def _orientation(P2):
    """Yaw (rad, in (-pi/4, pi/4]) of a square footprint from xy points via min-area box."""
    best = None
    for a in range(0, 90, 2):
        r = math.radians(a)
        R = np.array([[math.cos(r), math.sin(r)], [-math.sin(r), math.cos(r)]])
        Q = P2 @ R.T
        ext = Q.max(0) - Q.min(0)
        area = ext[0] * ext[1]
        if best is None or area < best[0]:
            best = (area, a)
    a = best[1]
    for da in (-1, 1):
        r = math.radians(a + da)
        R = np.array([[math.cos(r), math.sin(r)], [-math.sin(r), math.cos(r)]])
        Q = P2 @ R.T
        ext = Q.max(0) - Q.min(0)
        if ext[0] * ext[1] < best[0]:
            best = (ext[0] * ext[1], a + da)
    a = best[1] % 90
    if a > 45:
        a -= 90
    return math.radians(a)


# ------------------------------------------------------------------------------------------------- tracking
def _track_step(cent, vel, X):
    pred = cent + vel
    cnt = np.zeros(len(cent), dtype=int)
    if len(X) == 0 or len(cent) == 0:
        return pred, vel * 0.8, cnt
    new = pred.copy()
    for _ in range(2):
        d = np.linalg.norm(X[:, None, :] - new[None, :, :], axis=2)
        lab = np.argmin(d, 1)
        dm = d[np.arange(len(X)), lab]
        for k in range(len(cent)):
            s = (lab == k) & (dm < TRACK_R)
            cnt[k] = int(s.sum())
            if cnt[k] >= MIN_PTS:
                new[k] = X[s].mean(0)
    ok = (cnt >= MIN_PTS)[:, None]
    v = np.where(ok, 0.5 * vel + 0.5 * (new - cent), vel * 0.8)
    return new, v, cnt


def _init_from_video(frames, cache):
    """Find the cube frame (just before containers appear), detect cubes + static distractors, initialise tracks.
    Returns (tracks, colors, rgbs, static_xy, start_index, info) or None."""
    demo = [i for i, f in enumerate(frames) if getattr(f, "phase", "") == "demo"]
    if not demo:
        return None
    # containers drop in all at once: first frame whose band-point count jumps well above the cube-phase level
    nb = max(3, min(20, len(demo) // 10))
    counts = [len(_both(frames[i], BAND_LO, 0.15, cache)) for i in demo[:nb]]
    base = float(np.median(counts)) if counts else 0.0
    jump = None
    for j in range(1, len(demo)):
        c = counts[j] if j < len(counts) else len(_both(frames[demo[j]], BAND_LO, 0.15, cache))
        if c > base + 400 and c > 1.8 * max(base, 1.0):
            jump = j
            break
    if jump is None:
        return None
    cube_i = demo[max(0, jump - 2)]
    cont_i = demo[jump]
    # static distractors (e.g. pillars): object points 0.05-0.15 m tall before the containers exist
    Pt = _both(frames[cube_i], 0.05, 0.15, cache)
    static = []
    if len(Pt):
        ix, iy = _cells(Pt)
        cells = set()
        for a, b in zip(ix.tolist(), iy.tolist()):
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    cells.add((a + da, b + db))
        static = [[XMIN + (a + 0.5) * CELL, YMIN + (b + 0.5) * CELL] for a, b in sorted(cells)]
    grid = _static_grid(static)
    # cubes
    Pc, Cc = _both(frames[cube_i], 0.004, CUBE_HI, cache, with_rgb=True)
    if len(Pc):
        ix, iy = _cells(Pc)
        ix = np.clip(ix, 0, grid.shape[0] - 1)
        iy = np.clip(iy, 0, grid.shape[1] - 1)
        keep = ~grid[ix, iy]
        Pc, Cc = Pc[keep], Cc[keep]
    found = []
    for s in _blobs(Pc, 8):
        Q = Pc[s]
        col = Cc[s]
        top = Q[:, 2] > Q[:, 2].max() - 0.006
        found.append([Q[:, :2].mean(0), len(s), np.median(col[top], 0)])
    found.sort(key=lambda r: -r[1])
    cubes = []
    for r in found:
        if all(np.linalg.norm(c[0] - r[0]) >= 0.04 for c in cubes):
            cubes.append(r)
    tracks = [[float(c[0][0]), float(c[0][1])] for c in cubes]
    rgbs = [[float(v) for v in c[2]] for c in cubes]
    colors = [_classify(c[2]) for c in cubes]
    # containers not explained by a detected cube become tracks of unknown colour
    Xc = _drop_static(_both(frames[cont_i], BAND_LO, BAND_HI, cache), grid)
    for s in _blobs(Xc, 40):
        c = Xc[s][:, :2].mean(0)
        if all(math.hypot(c[0] - t[0], c[1] - t[1]) > 0.045 for t in tracks):
            tracks.append([float(c[0]), float(c[1])])
            rgbs.append([0.0, 0.0, 0.0])
            colors.append("unknown")
    info = {"cube_frame": int(cube_i), "cont_frame": int(cont_i), "n_cubes": len(cubes), "n_tracks": len(tracks),
            "n_static": len(static)}
    return tracks, colors, rgbs, static, cont_i, info


def _run_tracker(frames, start, tracks, vels, static):
    cache = {}
    grid = _static_grid(static)
    cent = np.asarray(tracks, dtype=float).reshape(-1, 2)
    vel = np.asarray(vels, dtype=float).reshape(-1, 2) if vels else np.zeros_like(cent)
    if vel.shape != cent.shape:
        vel = np.zeros_like(cent)
    moved = []
    for i in range(start, len(frames)):
        X = _drop_static(_both(frames[i], BAND_LO, BAND_HI, cache), grid)[:, :2]
        prev = cent.copy()
        cent, vel, cnt = _track_step(cent, vel, X)
        moved.append(float(np.linalg.norm(cent - prev, axis=1).max()) if len(cent) else 0.0)
    return cent, vel, moved


def _refine_targets(frame, tracks, static):
    """Top-face centre and yaw for each track from one (settled) frame. Returns list of [x, y, yaw] or None."""
    cache = {}
    grid = _static_grid(static)
    Pw = _drop_static(_points(frame, "wrist", TOP_LO, BAND_HI, cache), grid)
    Pa = _drop_static(_both(frame, TOP_LO, BAND_HI, cache), grid)
    out = []
    for t in tracks:
        c0 = np.array(t[:2], dtype=float)
        # wrist (top-down) top-face points are unbiased; the oblique front view adds points near the +x edge
        P = Pw if len(Pw) and (np.linalg.norm(Pw[:, :2] - c0, axis=1) < 0.04).sum() >= 30 else Pa
        c = c0
        res = None
        for rad in (0.04, 0.03, 0.03):
            if len(P) == 0:
                break
            Q = P[np.linalg.norm(P[:, :2] - c, axis=1) < rad]
            if len(Q) < 12:
                break
            c = Q[:, :2].mean(0)
            res = Q
        if res is None:
            out.append([float(t[0]), float(t[1]), 0.0])
        else:
            out.append([float(c[0]), float(c[1]), float(_orientation(res[:, :2]))])
    return out


def _order_targets(items, colors, rgbs, cand, start_xy):
    """Ordered [x, y, yaw] list following the instruction; plural items take every matching container."""
    used = set()
    out = []
    labels = []
    cur = np.array(start_xy[:2], dtype=float)
    for colour, plural in items:
        idx = [k for k in range(len(colors)) if colors[k] == colour and k not in used]
        if not idx:
            # fall back to the unused container whose cube colour is closest to the colour prototype
            proto = np.array(PROTO.get(colour, (128, 128, 128)), dtype=float)
            rest = [k for k in range(len(colors)) if k not in used and colors[k] != "unknown"]
            if rest:
                idx = [min(rest, key=lambda k: float(np.linalg.norm(np.array(rgbs[k]) - proto)))]
        if not plural:
            idx = idx[:1] if len(idx) <= 1 else [min(idx, key=lambda k: math.hypot(cand[k][0] - cur[0],
                                                                                  cand[k][1] - cur[1]))]
        rem = list(idx)
        while rem:
            k = min(rem, key=lambda q: math.hypot(cand[q][0] - cur[0], cand[q][1] - cur[1]))
            rem.remove(k)
            used.add(k)
            out.append([float(v) for v in cand[k]])
            labels.append(colour)
            cur = np.array(cand[k][:2], dtype=float)
    return out, labels


# --------------------------------------------------------------------------------------------- decision
def _last_text(last):
    if last is None:
        return ""
    return str(last).lower().replace(" ", "")


def _int(v, d=0):
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else d


def perceive_decide(obs, goal, memory, last):
    """Phase 'watch': on the first decision track all containers through the task video (front + wrist RGB-D,
    world XY), labelled by the cube colour each one covered; keep holding still (act_watch) while the shuffle
    continues after execution starts, tracking the new frames each decision. Once settled, compute top-face
    centre/yaw of every container and the ordered pick list from the instruction. Phase 'pick': lift the
    containers in order (non-final ones are put back); a missed grasp is retried twice."""
    frames = list(obs.frames)
    keys = ("phase", "tracks", "vels", "colors", "rgbs", "static", "targets", "target_colors", "next_index",
            "attempts", "watch_calls", "pending", "note")
    mem = {k: memory.get(k) for k in keys}
    text = _last_text(last)
    phase = mem["phase"]
    if phase is None:
        mem.update({"tracks": [], "vels": [], "colors": [], "rgbs": [], "static": [], "targets": [],
                    "target_colors": [], "next_index": 0, "attempts": 0, "watch_calls": 0, "pending": "none"})
        init = _init_from_video(frames, {})
        if init is None:
            mem["phase"] = "fallback"
            mem["note"] = "no video tracking"
        else:
            tracks, colors, rgbs, static, start, info = init
            cent, vel, moved = _run_tracker(frames, start, tracks, [], static)
            mem["tracks"] = [[float(a), float(b)] for a, b in cent]
            mem["vels"] = [[float(a), float(b)] for a, b in vel]
            mem["colors"] = colors
            mem["rgbs"] = rgbs
            mem["static"] = static
            mem["phase"] = "watch"
            info["colors"] = colors
            info["items"] = _goal_items(goal)
            mem["note"] = str(info)[:400]
        phase = mem["phase"]
        mem["watch_calls"] = 0
        if phase == "watch":
            mem["pending"] = "watch"
            mem["watch_calls"] = 1
            return {"memory": mem, "act": {"tool": "act_watch", "args": {"max_steps": 150, "quiet": 8}}}
    elif phase == "watch":
        cent, vel, moved = _run_tracker(frames, 0, mem["tracks"] or [], mem["vels"] or [], mem["static"] or [])
        mem["tracks"] = [[float(a), float(b)] for a, b in cent]
        mem["vels"] = [[float(a), float(b)] for a, b in vel]
        settled = '"settled":true' in text
        if not settled and len(moved) >= 8 and max(moved[-8:]) < 0.0015:
            settled = True   # tracker sees no container motion over the last 8 frames
        calls = _int(mem["watch_calls"])
        if not settled and calls < 3:
            mem["watch_calls"] = calls + 1
            mem["pending"] = "watch"
            return {"memory": mem, "act": {"tool": "act_watch", "args": {"max_steps": 150, "quiet": 8}}}
        cand = _refine_targets(frames[-1], mem["tracks"], mem["static"] or [])
        tcp = getattr(frames[-1], "tcp", None)
        start_xy = [float(tcp[0]), float(tcp[1])] if tcp is not None else [0.0, 0.0]
        targets, labels = _order_targets(_goal_items(goal), mem["colors"] or [], mem["rgbs"] or [], cand, start_xy)
        mem["targets"] = targets
        mem["target_colors"] = labels
        mem["next_index"] = 0
        mem["attempts"] = 0
        mem["phase"] = "pick"
        mem["pending"] = "none"
        mem["note"] = (str(mem["note"] or "") + " | settled=" + str(settled) + " targets=" + str(labels))[:600]
    elif phase == "fallback":
        pass
    if mem["phase"] == "fallback" and not mem["targets"]:
        cand = _fallback_targets(frames[-1])
        n = max(1, len(_goal_items(goal)))
        mem["targets"] = cand[:n]
        mem["target_colors"] = ["unknown"] * len(mem["targets"])
        mem["phase"] = "pick"
        mem["next_index"] = 0
        mem["attempts"] = 0
    # ---------------------------------------------------------------- pick phase
    nxt = _int(mem["next_index"])
    attempts = _int(mem["attempts"])
    if mem["pending"] == "pick" and text:
        if '"grasped":true' in text:
            nxt += 1
            attempts = 0
        else:
            attempts += 1
            if attempts >= 3:
                nxt += 1
                attempts = 0
    mem["next_index"] = nxt
    mem["attempts"] = attempts
    targets = mem["targets"] or []
    if nxt >= len(targets):
        mem["phase"] = "done"
        mem["pending"] = "hold"
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"gripper": -1.0 if targets else 1.0}}}
    t = targets[nxt]
    final = nxt == len(targets) - 1
    mem["pending"] = "pick"
    return {"memory": mem, "act": {"tool": "act_pick_container",
                                   "args": {"x": float(t[0]), "y": float(t[1]), "yaw": float(t[2]),
                                            "put_back": (not final)}}}


def _fallback_targets(frame):
    P = _both(frame, TOP_LO, BAND_HI, {})
    out = []
    for s in _blobs(P, 20):
        Q = P[s]
        c = Q[:, :2].mean(0)
        out.append([float(c[0]), float(c[1]), float(_orientation(Q[:, :2]))])
    return out


# ------------------------------------------------------------------------------------------------- actions
def _move(robot, target, yaw, grip, max_lin=0.012, max_yaw=0.06, tol=0.003, settle=25):
    f = robot.now()
    p = np.array(f.tcp[:3], dtype=float)
    y0 = float(f.tcp[5])
    goal = np.array(target, dtype=float)
    dy = (yaw - y0 + math.pi) % (2 * math.pi) - math.pi
    n = int(max(1, math.ceil(max(np.linalg.norm(goal - p) / max_lin, abs(dy) / max_yaw))))
    for i in range(1, n + 1):
        q = p + (goal - p) * i / n
        robot.step(q[0], q[1], q[2], math.pi, 0.0, y0 + dy * i / n, grip)
    for _ in range(settle):
        f = robot.now()
        if np.linalg.norm(np.array(f.tcp[:3]) - goal) < tol:
            break
        robot.step(goal[0], goal[1], goal[2], math.pi, 0.0, y0 + dy, grip)
    return robot.now()


def _hold(robot, n, grip):
    f = robot.now()
    p = f.tcp
    for _ in range(n):
        robot.step(p[0], p[1], p[2], math.pi, 0.0, p[5], grip)
    return robot.now()


def _locate_near(frame, x, y, radius=0.035):
    """Container top-face centre/yaw near expected (x, y) from the wrist depth view (top face z > 0.064 m)."""
    P = _points(frame, "wrist", TOP_LO, BAND_HI, {})
    if len(P) < 20:
        return None
    c = np.array([x, y], dtype=float)
    Q = None
    for rad in (radius, 0.03, 0.03):
        R = P[np.linalg.norm(P[:, :2] - c, axis=1) < rad]
        if len(R) < 20:
            break
        Q = R
        c = Q[:, :2].mean(0)
    if Q is None:
        return None
    return [float(c[0]), float(c[1]), float(_orientation(Q[:, :2])), int(len(Q))]


def _yaw_near(yaw, ref):
    """Square symmetry: choose yaw + k*pi/2 closest to ref."""
    best = yaw
    for k in (-2, -1, 0, 1, 2):
        cand = yaw + k * math.pi / 2
        if abs((cand - ref + math.pi) % (2 * math.pi) - math.pi) < abs((best - ref + math.pi) % (2 * math.pi) - math.pi):
            best = cand
    return best


def act_pick_container(robot, x, y, yaw, put_back=False):
    """Hover above (x, y) at 0.2 m, refine the container top-face centre/yaw from the wrist depth view, descend to
    grasp height, close, lift to 0.2 m. If put_back, lower it again, open and retreat to 0.15 m. Returns grasped
    flag and measured finger width."""
    yaw = _yaw_near(yaw, 0.0)
    _move(robot, [x, y, HOVER_Z], yaw, 1.0)
    refined = 0
    for _ in range(2):
        ref = _locate_near(robot.now(), x, y)
        if ref is None or math.hypot(ref[0] - x, ref[1] - y) > 0.03:
            break
        x, y = ref[0], ref[1]
        yaw = _yaw_near(ref[2], yaw)
        refined += 1
        _move(robot, [x, y, HOVER_Z], yaw, 1.0, settle=10)
    x = x + GRASP_OFFSET[0]
    y = y + GRASP_OFFSET[1]
    _move(robot, [x, y, HOVER_Z], yaw, 1.0, settle=5)
    _move(robot, [x, y, GRASP_Z + 0.04], yaw, 1.0)
    _move(robot, [x, y, GRASP_Z], yaw, 1.0, max_lin=0.006, tol=0.002)
    f = _hold(robot, 15, -1.0)
    width = float(np.mean(f.fingers))
    grasped = width > 0.004
    if not grasped:
        _hold(robot, 8, 1.0)
        _move(robot, [x, y, HOVER_Z], yaw, 1.0)
        return {"grasped": False, "finger": width, "x": x, "y": y, "yaw": yaw, "refined": refined}
    _move(robot, [x, y, HOVER_Z], yaw, -1.0)
    f = _hold(robot, 6, -1.0)
    width2 = float(np.mean(f.fingers))
    if width2 < 0.004:
        _hold(robot, 8, 1.0)
        return {"grasped": False, "dropped": True, "finger": width2, "x": x, "y": y}
    if put_back:
        _move(robot, [x, y, RELEASE_Z], yaw, -1.0, max_lin=0.01)
        _hold(robot, 12, 1.0)
        _move(robot, [x, y, 0.15], yaw, 1.0)
    return {"grasped": True, "finger": width2, "x": x, "y": y, "yaw": yaw, "put_back": bool(put_back),
            "refined": refined}


def _change(a, b):
    if a is None or b is None:
        return 0
    return int((np.abs(np.asarray(a, dtype=np.int32) - np.asarray(b, dtype=np.int32)) > 3).sum())


def act_watch(robot, max_steps=150, quiet=8):
    """Hold the current pose (gripper open) while the containers are still being shuffled. Stops once the front
    and wrist depth images have not changed (>3 mm) for `quiet` consecutive steps, or after max_steps. Returns
    steps used and whether the scene settled."""
    f0 = robot.now()
    p = [float(v) for v in f0.tcp]
    prev_f = getattr(f0, "front_depth", None)
    prev_w = getattr(f0, "wrist_depth", None)
    calm = 0
    n = 0
    last_change = 0
    for n in range(1, int(max_steps) + 1):
        robot.step(p[0], p[1], p[2], p[3], p[4], p[5], 1.0)
        f = robot.now()
        cf = getattr(f, "front_depth", None)
        cw = getattr(f, "wrist_depth", None)
        ch = _change(cf, prev_f) + _change(cw, prev_w)
        prev_f, prev_w = cf, cw
        last_change = ch
        calm = calm + 1 if ch <= 5 else 0
        if calm >= quiet:
            return {"settled": True, "steps": n, "last_change": ch}
    return {"settled": False, "steps": n, "last_change": last_change}


def act_hold(robot, gripper=1.0):
    """Hold the current pose for a few steps with the given gripper command (-1 keeps a grasp closed)."""
    _hold(robot, 10, -1.0 if gripper < 0 else 1.0)
    return {"held": True}
