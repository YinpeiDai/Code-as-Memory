"""VideoUnmaskSwap (RoboMME-Plus) policy.

Shell game: coloured cubes are covered by identical white containers that are then shuffled. The video (front +
wrist cameras, robot at a low home pose) shows the cubes, the covering, and most of the shuffle; the shuffle
continues for a while after execution starts. Containers are tracked in WORLD xy (depth back-projection of both
cameras, fused) so that the camera pose change at execution start does not matter. Then the containers hiding the
requested colours are lifted in goal order; all but the last are put back down.
"""

HOVER_Z = 0.20
GRASP_Z = 0.062
RELEASE_Z = 0.070
ROI_X = 0.32
ROI_Y = 0.36
TOP_ZMIN = 0.045      # container top face is at ~0.073 m; cubes are <= 0.034 m
TOP_ZMAX = 0.090
CUBE_ZMIN = 0.006
CUBE_ZMAX = 0.045
GATE_R = 0.040        # m, point-to-track gating radius (top face ~0.05 m square)
MERGE_R = 0.040      # m, fragments of one container top closer than this are merged
SEP_R = 0.085        # m, minimum believable distance between container centres (observed >= 0.097)
REACQ_R = 0.20       # m, re-acquisition radius for a lost track and an unexplained detection
MAX_STEP = 0.010      # m, max believable per-frame container displacement (observed ~0.0045)
GRASP_OFFSET = (-0.006, 0.0)  # m; expert measured TCP at grasp is ~6 mm -x of the visual top centre (9 grasps)
TOP_BAND = 0.008
COLOR_WORDS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "white", "gray", "grey",
               "black", "brown")


# ----------------------------------------------------------------------------------------------- goal parsing

def _goal_targets(goal):
    """Ordered list of [colour, all_flag] from phrases like 'hiding the red cube' / 'all containers hiding green
    cubes'."""
    text = " " + str(goal).lower().replace(",", " ").replace(".", " ").replace(";", " ") + " "
    out = []
    parts = text.split(" hiding ")
    for k in range(1, len(parts)):
        before = parts[k - 1].split(" ")[-6:]
        words = [w for w in parts[k].split(" ") if w]
        if not words:
            continue
        j = 0
        while j < len(words) and words[j] in ("the", "a", "an", "all", "every", "each", "both", "of"):
            j += 1
        if j >= len(words):
            continue
        col = words[j]
        if col == "grey":
            col = "gray"
        if col not in COLOR_WORDS:
            continue
        noun = words[j + 1] if j + 1 < len(words) else ""
        allf = (noun.startswith("cubes") or ("all" in before) or ("every" in before) or ("both" in before)
                or ("all" in words[:j]) or ("both" in words[:j]))
        out.append([col, bool(allf)])
    if not out:
        idx = []
        for c in COLOR_WORDS:
            i = text.find(" " + c + " ")
            if i >= 0:
                idx.append((i, c))
        out = [[c, False] for _, c in sorted(idx)]
    return out


# ----------------------------------------------------------------------------------------------- geometry

def _cam_points(frame, view, zmin, zmax, with_rgb=False):
    """World points (N,3) [and their RGB] of valid depth pixels inside the table ROI with zmin<z<zmax."""
    depth = getattr(frame, view + "_depth", None)
    if depth is None:
        return (np.zeros((0, 3)), np.zeros((0, 3))) if with_rgb else np.zeros((0, 3))
    d = np.asarray(depth)
    vs, us = np.nonzero(d > 0)
    K = np.asarray(getattr(frame, view + "_K"), dtype=float)
    E = np.asarray(getattr(frame, view + "_extrinsic"), dtype=float)
    z = d[vs, us].astype(float) / 1000.0
    x = (us + 0.5 - K[0, 2]) * z / K[0, 0]
    y = (vs + 0.5 - K[1, 2]) * z / K[1, 1]
    P = (np.stack([x, y, z], 1) - E[:, 3]) @ E[:, :3]
    m = (np.abs(P[:, 0]) < ROI_X) & (np.abs(P[:, 1]) < ROI_Y) & (P[:, 2] > zmin) & (P[:, 2] < zmax)
    if with_rgb:
        rgb = np.asarray(getattr(frame, view + "_rgb"))[vs[m], us[m]].astype(float)
        return P[m], rgb
    return P[m]


def _fused(frame, zmin, zmax, with_rgb=False):
    if with_rgb:
        a, ca = _cam_points(frame, "front", zmin, zmax, True)
        b, cb = _cam_points(frame, "wrist", zmin, zmax, True)
        return np.concatenate([a, b]), np.concatenate([ca, cb])
    return np.concatenate([_cam_points(frame, "front", zmin, zmax), _cam_points(frame, "wrist", zmin, zmax)])


def _cells(P2, cell):
    return np.floor(P2 / cell).astype(int)


def _components_xy(P2, cell=0.006, min_pts=1):
    """Connected components of xy points on a grid (8-neighbour cells). Returns list of index arrays."""
    if len(P2) == 0:
        return []
    ij = _cells(P2, cell)
    keys = ij[:, 0] * 100000 + ij[:, 1]
    uk, inv = np.unique(keys, return_inverse=True)
    n = len(uk)
    parent = list(range(n))
    pos = {int(k): i for i, k in enumerate(uk)}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i, k in enumerate(uk):
        k = int(k)
        for dk in (1, 100000 - 1, 100000, 100000 + 1):
            j = pos.get(k + dk)
            if j is not None:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[ra] = rb
    roots = np.array([find(i) for i in range(n)])
    lab = roots[inv]
    out = []
    for r in np.unique(lab):
        sel = np.nonzero(lab == r)[0]
        if len(sel) >= min_pts:
            out.append(sel)
    return out


def _hue_name(rgb):
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    M, m = max(r, g, b), min(r, g, b)
    if M - m < 45:
        if M > 175:
            return "white"
        if M > 85:
            return "gray"
        return "black"
    if M == r:
        h = 60.0 * (((g - b) / (M - m)) % 6.0)
    elif M == g:
        h = 60.0 * ((b - r) / (M - m) + 2.0)
    else:
        h = 60.0 * ((r - g) / (M - m) + 4.0)
    if h < 15 or h >= 335:
        return "red" if (M - m) / max(M, 1.0) > 0.6 or g < 0.55 * r else "pink"
    if h < 48:
        return "orange"
    if h < 72:
        return "yellow"
    if h < 165:
        return "green"
    if h < 195:
        return "cyan"
    if h < 255:
        return "blue"
    if h < 300:
        return "purple"
    return "pink"


def _pixel_names(C):
    """Vectorised colour names (as small ints) for RGB rows; index into COLOR_WORDS-like list NAMES."""
    return [_hue_name(c) for c in C]


def _cubes(frames):
    """Coloured cubes visible before the containers appear: list of [x, y, colour]."""
    pts, cols = [], []
    for f in frames:
        P, C = _fused(f, CUBE_ZMIN, CUBE_ZMAX, True)
        pts.append(P)
        cols.append(C)
    if not pts:
        return []
    P = np.concatenate(pts)
    C = np.concatenate(cols)
    if len(P) == 0:
        return []
    if len(P) > 20000:
        sel = np.arange(0, len(P), int(math.ceil(len(P) / 20000.0)))
        P, C = P[sel], C[sel]
    out = []
    for comp in _components_xy(P[:, :2], 0.006, 8):
        names = {}
        for c in C[comp]:
            n = _hue_name(c)
            names[n] = names.get(n, 0) + 1
        best = sorted(names.items(), key=lambda kv: -kv[1])[0][0]
        out.append([float(P[comp, 0].mean()), float(P[comp, 1].mean()), best, int(len(comp))])
    # merge same-colour fragments of one cube (front/wrist views of one cube can split)
    merged = []
    for c in sorted(out, key=lambda c: -c[3]):
        for m in merged:
            if m[2] == c[2] and math.hypot(m[0] - c[0], m[1] - c[1]) < 0.035:
                w = m[3] + c[3]
                m[0] = (m[0] * m[3] + c[0] * c[3]) / w
                m[1] = (m[1] * m[3] + c[1] * c[3]) / w
                m[3] = w
                break
        else:
            merged.append(list(c))
    return [m[:3] for m in merged if m[3] >= 15]


def _background_cells(frames):
    """Grid cells (0.01 m) occupied by tall static things (z in top band) before containers exist."""
    cells = set()
    for f in frames:
        P = _fused(f, TOP_ZMIN, 0.13)
        for a, b in _cells(P[:, :2], 0.01).tolist():
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    cells.add((a + da) * 100000 + (b + db))
    return cells


def _top_points(frame, bg):
    P = _fused(frame, TOP_ZMIN, TOP_ZMAX)
    if len(P) and bg:
        ij = _cells(P[:, :2], 0.01)
        keys = ij[:, 0] * 100000 + ij[:, 1]
        keep = np.array([int(k) not in bg for k in keys.tolist()], dtype=bool)
        P = P[keep]
    return P


def _detections(P, min_pts=5):
    """Container detections from top-band points: merged grid components -> [[x, y, n], ...]."""
    if len(P) == 0:
        return []
    if len(P) > 6000:
        P = P[::int(math.ceil(len(P) / 6000.0))]
    dets = []
    for comp in _components_xy(P[:, :2], 0.006, min_pts):
        Q = P[comp, :2]
        dets.append([float(Q[:, 0].mean()), float(Q[:, 1].mean()), float(len(comp))])
    dets.sort(key=lambda d: -d[2])
    merged = []
    for d in dets:
        for m in merged:
            if math.hypot(m[0] - d[0], m[1] - d[1]) < MERGE_R:
                w = m[2] + d[2]
                m[0] = (m[0] * m[2] + d[0] * d[2]) / w
                m[1] = (m[1] * m[2] + d[1] * d[2]) / w
                m[2] = w
                break
        else:
            merged.append(list(d))
    return merged


def _track_step(P, cent, vel, lost=None):
    """One tracking update by detection association. P (M,3) top-band points; cent/vel (N,2); lost (N,) frames since
    last match. Containers stay >= ~0.097 m apart, so greedy nearest association with a 0.045 m gate is unambiguous.
    Returns new cent, vel, lost."""
    N = len(cent)
    if lost is None:
        lost = np.zeros(N)
    pred = cent + vel
    dets = _detections(P)
    new = pred.copy()
    vel2 = vel * 0.8
    lost2 = lost + 1
    if dets and N:
        Dm = np.array([[d[0], d[1]] for d in dets])
        D = np.sqrt(((pred[:, None, :] - Dm[None]) ** 2).sum(-1))
        pairs = sorted([(float(D[k, j]), k, j) for k in range(N) for j in range(len(dets))])
        usedk, usedj = set(), set()
        for dist, k, j in pairs:
            if k in usedk or j in usedj:
                continue
            gate = GATE_R + min(0.05, 0.004 * float(lost[k]))
            if dist > gate:
                continue
            usedk.add(k)
            usedj.add(j)
            step = Dm[j] - cent[k]
            nrm = float(np.sqrt((step ** 2).sum()))
            cstep = step * (MAX_STEP / nrm) if nrm > MAX_STEP else step
            new[k] = Dm[j]
            vel2[k] = 0.5 * vel[k] + 0.5 * cstep if lost[k] == 0 else cstep * 0.5
            lost2[k] = 0
        # every container has a track, so a remaining solid detection must be a coasting (lost) container
        for j in range(len(dets)):
            if j in usedj or dets[j][2] < 10:
                continue
            # a fragment next to an already matched container is not a separate container
            if usedk and min(float(np.linalg.norm(Dm[j] - new[k2])) for k2 in usedk) < 0.06:
                continue
            cands = [(float(D[k, j]), k) for k in range(N) if k not in usedk and lost[k] > 0]
            if not cands:
                continue
            dist, k = min(cands)
            if dist > REACQ_R:
                continue
            usedk.add(k)
            usedj.add(j)
            new[k] = Dm[j]
            vel2[k] = vel[k] * 0.0
            lost2[k] = 0
    new[:, 0] = np.clip(new[:, 0], -ROI_X, ROI_X)
    new[:, 1] = np.clip(new[:, 1], -ROI_Y, ROI_Y)
    # containers never come closer than ~0.097 m: push unmatched (coasting) tracks out of other containers
    for k in range(N):
        if lost2[k] == 0:
            continue
        for j in range(N):
            if j == k:
                continue
            dv = new[k] - new[j]
            dd = float(np.sqrt((dv ** 2).sum()))
            if dd < SEP_R:
                if dd < 1e-6:
                    dv = np.array([1.0, 0.0])
                    dd = 1.0
                new[k] = new[j] + dv / dd * SEP_R
    return new, vel2, lost2


def _init_tracks(frame, bg, cubes):
    P = _top_points(frame, bg)
    cents = [np.array(d[:2]) for d in _detections(P, 20)]
    # a merged blob of touching containers: split using cube seeds inside it
    for cb in cubes:
        p = np.array(cb[:2])
        if not cents or min(float(np.linalg.norm(c - p)) for c in cents) > 0.03:
            cents.append(p.copy())
    if not cents:
        return np.zeros((0, 2))
    C = np.array(cents, dtype=float)
    # refine with a few nearest-assignment iterations on the first frame
    return C


def _video_track(frames):
    """Find the cubes, initialise one track per container at container appearance, track to the last frame.
    Returns dict(cent, vel, owners, bg, cubes, f0)."""
    f0 = None
    counts = []
    for i, f in enumerate(frames):
        n = len(_fused(f, TOP_ZMIN, TOP_ZMAX))
        counts.append(n)
    # background (static tall objects) = whatever is in the top band in the very first frames
    base = min(counts[:3]) if counts else 0
    for i, n in enumerate(counts):
        if n > base + 400:
            f0 = i
            break
    if f0 is None:
        return None
    pre = frames[max(0, f0 - 4):f0]
    bg = _background_cells(frames[max(0, f0 - 4):f0]) if f0 > 0 else set()
    cubes = _cubes(pre) if pre else []
    if bg:
        cubes = [c for c in cubes if (int(math.floor(c[0] / 0.01)) * 100000 + int(math.floor(c[1] / 0.01))) not in bg]
    cent = _init_tracks(frames[f0], bg, cubes)
    if len(cent) == 0:
        return None
    vel = np.zeros_like(cent)
    owners = ["none"] * len(cent)
    for cb in cubes:
        d = np.sqrt(((cent - np.array(cb[:2])) ** 2).sum(1))
        k = int(np.argmin(d))
        if d[k] < 0.04 and owners[k] == "none":
            owners[k] = cb[2]
    mind = 1.0
    lost = np.zeros(len(cent))
    maxlost = 0
    for f in frames[f0 + 1:]:
        P = _top_points(f, bg)
        cent, vel, lost = _track_step(P, cent, vel, lost)
        maxlost = max(maxlost, int(lost.max()))
        if len(cent) > 1:
            D = np.sqrt(((cent[:, None] - cent[None]) ** 2).sum(-1)) + np.eye(len(cent))
            mind = min(mind, float(D.min()))
    return {"cent": cent, "vel": vel, "lost": lost, "owners": owners, "bg": bg, "cubes": cubes, "f0": f0,
            "mind": mind, "maxlost": maxlost}


def _bg_to_list(bg):
    return [[float(k // 100000), float(k % 100000)] for k in sorted(bg)][:400]


def _bg_from_list(lst):
    return set(int(round(a)) * 100000 + int(round(b)) for a, b in (lst or []))


def _orientation(P2):
    """Yaw (rad, in (-pi/4, pi/4]) of a square footprint from xy points via min-area box."""
    best = None
    for a in range(0, 90, 1):
        r = math.radians(a)
        R = np.array([[math.cos(r), math.sin(r)], [-math.sin(r), math.cos(r)]])
        Q = P2 @ R.T
        lo = np.percentile(Q, 1, axis=0)
        hi = np.percentile(Q, 99, axis=0)
        ext = hi - lo
        area = ext[0] * ext[1]
        if best is None or area < best[0]:
            best = (area, a)
    a = best[1]
    if a > 45:
        a -= 90
    return math.radians(a)


def _wrist_detect(frame, bg):
    """Container top faces seen by the wrist camera alone: list of [x, y, yaw, n]."""
    P = _cam_points(frame, "wrist", TOP_ZMIN, TOP_ZMAX)
    if len(P) and bg:
        ij = _cells(P[:, :2], 0.01)
        keys = ij[:, 0] * 100000 + ij[:, 1]
        P = P[np.array([int(k) not in bg for k in keys.tolist()], dtype=bool)]
    out = []
    for comp in _components_xy(P[:, :2], 0.006, 25):
        Q = P[comp]
        top = Q[Q[:, 2] > Q[:, 2].max() - TOP_BAND]
        out.append([float(top[:, 0].mean()), float(top[:, 1].mean()), float(_orientation(top[:, :2])), int(len(top))])
    return out


def _locate_near(frame, x, y, radius=0.032):
    """Refine a container's world xy/yaw from the wrist view near expected (x, y) (mean-shift on top-face points)."""
    P = _cam_points(frame, "wrist", TOP_ZMIN, TOP_ZMAX)
    if len(P) < 20:
        return None
    c = np.array([x, y], dtype=float)
    top = None
    for _ in range(6):
        Q = P[np.sqrt(((P[:, :2] - c) ** 2).sum(1)) < radius]
        if len(Q) < 20:
            return None
        top = Q[Q[:, 2] > Q[:, 2].max() - TOP_BAND]
        c2 = top[:, :2].mean(0)
        if np.linalg.norm(c2 - c) < 0.0005:
            c = c2
            break
        c = c2
    return [float(c[0]), float(c[1]), float(_orientation(top[:, :2])), float(top[:, 2].max()), int(len(top))]


# ----------------------------------------------------------------------------------------------- decision

def _flag(text, key):
    """True/False/None for a boolean key inside the (stringified) last act result."""
    for q in ('"', "'"):
        if (q + key + q + ":true") in text:
            return True
        if (q + key + q + ":false") in text:
            return False
    return None


def _empty_mem(mem):
    keys = ("stage", "tracks", "vels", "owners", "bg", "targets", "next_index", "attempts", "waits", "note")
    for k in keys:
        if k not in mem:
            mem[k] = None
    return mem


def _plan(goal, cent, owners):
    """Expand goal colours into ordered track indices."""
    order = []
    for col, allf in _goal_targets(goal):
        ks = [k for k in range(len(owners)) if owners[k] == col and k not in order]
        if not ks:
            # colour never seen (cube occluded before covering): every cube gets a container, so guess an
            # unowned track if one exists
            ks = [k for k in range(len(owners)) if owners[k] == "none" and k not in order][:1]
        if not ks:
            continue
        if not allf:
            ks = ks[:1]
        # visit several same-colour containers nearest-first from the previous target
        prev = cent[order[-1]] if order else np.array([0.0, 0.0])
        while ks:
            ks.sort(key=lambda k: float(np.linalg.norm(cent[k] - prev)))
            k = ks.pop(0)
            order.append(k)
            prev = cent[k]
    return order


def perceive_decide(obs, goal, memory, last):
    """First call: track the white containers through the task video in world xy (front+wrist depth), assigning each
    cube colour to the container placed over it, then wait (act_wait) while the shuffle continues; keep tracking
    through the wait frames. When settled, refine container positions with the wrist view and lift the containers
    hiding the requested colours in goal order (all but the last are put back). Missed grasps are retried."""
    frames = list(obs.frames)
    mem = _empty_mem(dict(memory))
    stage = mem.get("stage") or "start"
    text = "" if last is None else str(last).lower().replace(" ", "")
    if stage == "start":
        tr = _video_track(frames)
        if tr is None:
            mem["stage"] = "fallback"
            mem["note"] = "video tracking failed"
            dets = _wrist_detect(obs.current, set())
            mem["targets"] = [[d[0], d[1], d[2]] for d in dets][:1]
            mem["next_index"] = 0
            mem["attempts"] = 0
            mem["waits"] = 0
            return {"memory": mem, "act": {"tool": "act_wait", "args": {"max_steps": 300}}}
        mem["tracks"] = [[float(c[0]), float(c[1])] for c in tr["cent"]]
        mem["vels"] = [[float(v[0]), float(v[1]), float(l)] for v, l in zip(tr["vel"], tr["lost"])]
        mem["owners"] = list(tr["owners"])
        mem["bg"] = _bg_to_list(tr["bg"])
        mem["stage"] = "wait"
        mem["waits"] = 1
        mem["next_index"] = 0
        mem["attempts"] = 0
        nd = len([f for f in frames if getattr(f, "phase", "") == "demo"])
        mem["note"] = ("frames=%d demo=%d f0=%d n=%d mind=%.3f maxlost=%d cubes=%s" % (len(frames), nd, tr["f0"],
                       len(tr["cent"]), tr["mind"],
                       tr["maxlost"], [[round(c[0], 3), round(c[1], 3), c[2]] for c in tr["cubes"]]))[:600]
        return {"memory": mem, "act": {"tool": "act_wait", "args": {"max_steps": 300}}}
    if stage == "wait":
        bg = _bg_from_list(mem.get("bg"))
        cent = np.array(mem["tracks"], dtype=float)
        V = np.array(mem["vels"], dtype=float)
        vel, lost = V[:, :2], V[:, 2]
        for f in frames:
            P = _top_points(f, bg)
            cent, vel, lost = _track_step(P, cent, vel, lost)
        mem["tracks"] = [[float(c[0]), float(c[1])] for c in cent]
        mem["vels"] = [[float(v[0]), float(v[1]), float(l)] for v, l in zip(vel, lost)]
        settled = _flag(text, "settled") is True
        if not settled and (mem.get("waits") or 0) < 3:
            mem["waits"] = (mem.get("waits") or 0) + 1
            return {"memory": mem, "act": {"tool": "act_wait", "args": {"max_steps": 300}}}
        # snap to static wrist detections (robot at the high start pose sees all containers)
        dets = _wrist_detect(obs.current, bg)
        targets = []
        order = _plan(goal, cent, mem["owners"])
        for k in order:
            c = cent[k]
            best = None
            for d in dets:
                dd = math.hypot(d[0] - c[0], d[1] - c[1])
                if dd < 0.03 and (best is None or dd < best[0]):
                    best = (dd, d)
            if best is not None:
                targets.append([best[1][0], best[1][1], best[1][2]])
            else:
                targets.append([float(c[0]), float(c[1]), 0.0])
        mem["targets"] = targets
        mem["stage"] = "pick"
        mem["note"] = (str(mem.get("note")) + " | order=%s owners=%s" % (order, mem["owners"]))[:900]
        stage = "pick"
        text = ""
    targets = mem.get("targets") or []
    nxt = mem.get("next_index") or 0
    attempts = mem.get("attempts") or 0
    g = _flag(text, "grasped") if text else None
    if mem.get("stage") == "pick" and g is not None:
        if g:
            nxt += 1
            attempts = 0
        else:
            attempts += 1
            if attempts >= 3:
                nxt += 1
                attempts = 0
    mem["next_index"] = nxt
    mem["attempts"] = attempts
    if mem.get("stage") == "fallback":
        mem["stage"] = "pick"
    if not targets:
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"gripper": 1.0}}}
    if nxt >= len(targets):
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"gripper": -1.0}}}
    t = targets[nxt]
    final = nxt == len(targets) - 1
    return {"memory": mem, "act": {"tool": "act_pick_container",
                                   "args": {"x": float(t[0]), "y": float(t[1]), "yaw": float(t[2]),
                                            "put_back": (not final)}}}


# ----------------------------------------------------------------------------------------------- actions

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


def act_wait(robot, max_steps=300):
    """Hold the current pose (gripper open) while the containers are still being shuffled. Stops once the wrist
    image has been static for 20 consecutive steps (or after max_steps). Returns steps and settled flag."""
    f = robot.now()
    p = [float(v) for v in f.tcp]
    prev = np.asarray(f.wrist_rgb).astype(int)
    still = 0
    n = 0
    moving_seen = 0
    while n < max_steps:
        robot.step(p[0], p[1], p[2], math.pi, 0.0, p[5], 1.0)
        n += 1
        cur = np.asarray(robot.now().wrist_rgb).astype(int)
        changed = int((np.abs(cur - prev).max(-1) > 40).sum())
        prev = cur
        if changed < 4:
            still += 1
        else:
            still = 0
            moving_seen += 1
        if still >= 20 and n >= 25:
            return {"steps": n, "settled": True, "moving_frames": moving_seen}
    return {"steps": n, "settled": False, "moving_frames": moving_seen}


def _near_yaw(yaw, ref):
    """Equivalent yaw of a square container (mod pi/2) closest to ref, kept within +-1.3 rad."""
    best = None
    for k in range(-3, 4):
        c = yaw + k * math.pi / 2
        if abs(c) > 1.3:
            continue
        d = abs((c - ref + math.pi) % (2 * math.pi) - math.pi)
        if best is None or d < best[0]:
            best = (d, c)
    return yaw if best is None else best[1]


def act_pick_container(robot, x, y, yaw, put_back=False):
    """Hover above (x, y) at 0.2 m, refine the container centre/yaw from the wrist depth view, descend to grasp
    height, close, lift to 0.2 m. If put_back, lower it again, open and retreat to 0.15 m. Returns grasped flag."""
    yaw = _near_yaw(yaw, float(robot.now().tcp[5]))
    _move(robot, [x, y, HOVER_Z], yaw, 1.0)
    ref = _locate_near(robot.now(), x, y)
    if ref is not None and math.hypot(ref[0] - x, ref[1] - y) < 0.04:
        x, y, yaw = ref[0], ref[1], _near_yaw(ref[2], float(robot.now().tcp[5]))
        _move(robot, [x, y, HOVER_Z], yaw, 1.0)
        ref2 = _locate_near(robot.now(), x, y)
        if ref2 is not None and math.hypot(ref2[0] - x, ref2[1] - y) < 0.02:
            x, y, yaw = ref2[0], ref2[1], _near_yaw(ref2[2], float(robot.now().tcp[5]))
    x = x + GRASP_OFFSET[0]
    y = y + GRASP_OFFSET[1]
    _move(robot, [x, y, HOVER_Z], yaw, 1.0)
    _move(robot, [x, y, GRASP_Z + 0.04], yaw, 1.0)
    _move(robot, [x, y, GRASP_Z], yaw, 1.0, max_lin=0.006, tol=0.002)
    f = _hold(robot, 15, -1.0)
    width = float(np.mean(f.fingers))
    grasped = width > 0.004
    if not grasped:
        _hold(robot, 8, 1.0)
        _move(robot, [x, y, HOVER_Z], yaw, 1.0)
        return {"grasped": False, "finger": width, "x": x, "y": y, "yaw": yaw}
    _move(robot, [x, y, HOVER_Z], yaw, -1.0)
    f = _hold(robot, 10, -1.0)
    width2 = float(np.mean(f.fingers))
    if width2 < 0.004:
        _hold(robot, 8, 1.0)
        return {"grasped": False, "dropped": True, "finger": width2, "x": x, "y": y}
    if put_back:
        _move(robot, [x, y, RELEASE_Z], yaw, -1.0, max_lin=0.01)
        _hold(robot, 12, 1.0)
        _move(robot, [x, y, 0.15], yaw, 1.0)
    return {"grasped": True, "finger": width2, "x": x, "y": y, "yaw": yaw, "put_back": bool(put_back)}


def act_hold(robot, gripper=1.0):
    """Hold the current pose for a few steps with the given gripper command (-1 keeps a grasp closed)."""
    _hold(robot, 10, -1.0 if gripper < 0 else 1.0)
    return {"held": True}
