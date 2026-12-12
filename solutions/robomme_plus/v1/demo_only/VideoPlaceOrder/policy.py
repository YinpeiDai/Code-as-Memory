"""VideoPlaceOrder (RoboMME-Plus) policy.

Watch the task video: purple targets are repeatedly swapped in pairs (each pair rotates 180 deg about its
midpoint in ~33 control frames) while the robot places cubes on targets. The policy keeps target identities
through every swap, records which target identity the goal-colour cube was released on each time, and finally
places the cube on the slot currently holding the k-th visited target identity.
"""

CUBE_HALF = 0.02          # half edge of the cubes (m)
GRASP_Z = 0.019           # TCP height used by the expert to grasp a cube
PLACE_Z = 0.021           # TCP height for releasing a cube onto a flat target
SAFE_Z = 0.15             # transit height
TARGET_Z = 0.005          # plane used to back-project target (disc) pixels
CUBE_BIAS = 0.007         # top-centroid bias of a cube toward the front camera (m)
SLOT_NEAR_FRAC = 0.76     # "target present at slot" disc radius as a fraction of the measured target radius
SLOT_OFF_PAD = 0.008      # points farther than target radius + pad from every slot are moving targets (m)
REL_MATCH = 0.04          # max release-point to slot distance (m)
GRID = 0.004
GLO = -0.8
GN = 400
DEFAULT_K = [[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]]
DEFAULT_E = [[0.0, 1.0, 0.0, 0.0], [0.8944272, 0.0, -0.44721365, -0.08944264],
             [-0.44721377, 0.0, -0.8944272, 0.491935]]
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
            "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "1st": 1, "2nd": 2, "3rd": 3,
            "4th": 4, "5th": 5, "6th": 6, "once": 1, "twice": 2}
COLORS = ("red", "green", "blue")
MEMORY_FIELDS = ("stage", "color", "order", "target_pos", "cube_pos", "attempts", "notes")


# ----------------------------------------------------------------------------------------------- parsing
def _parse_goal(goal):
    text = str(goal or "").lower().replace(",", " ").replace(".", " ")
    words = text.split()
    color = None
    for w in words:
        if w in COLORS:
            color = w
            break
    k = None
    for i, w in enumerate(words):
        if w in ORDINALS and i + 1 < len(words) and words[i + 1].startswith("target"):
            k = ORDINALS[w]
    if k is None:
        for w in words:
            if w in ORDINALS:
                k = ORDINALS[w]
                break
    if k is None and ("last" in words or "final" in words):
        k = -1
    return color, (k if k is not None else 1)


# ----------------------------------------------------------------------------------------------- geometry
def _calib(frame):
    K = getattr(frame, "front_K", None)
    if K is None:
        K = getattr(frame, "front_intrinsic", None)
    E = getattr(frame, "front_extrinsic", None)
    K = np.asarray(K if K is not None else DEFAULT_K, float)
    E = np.asarray(E if E is not None else DEFAULT_E, float)
    if K.shape != (3, 3):
        K = np.asarray(DEFAULT_K, float)
    if E.shape == (4, 4):
        E = E[:3, :]
    if E.shape != (3, 4):
        E = np.asarray(DEFAULT_E, float)
    return K, E


def _pix_to_plane(us, vs, K, E, z0):
    """World XY of pixels on plane z=z0 and their optical-axis depth s (m)."""
    R = E[:, :3]
    C = -R.T @ E[:, 3]
    dc = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones(len(us))], 1)
    dw = dc @ R
    dz = np.where(np.abs(dw[:, 2]) < 1e-9, -1e-9, dw[:, 2])
    s = (z0 - C[2]) / dz
    return C[None, :2] + s[:, None] * dw[:, :2], s


def _purple_mask(rgb):
    im = np.asarray(rgb).astype(np.int32)
    r = im[..., 0]
    g = im[..., 1]
    b = im[..., 2]
    return ((b - g) > 25) & ((r - g) > 25)


def _table_purple(frame, K, E):
    """Image rows, cols and world XY of purple pixels whose depth agrees with the table plane
    (removes the purple-lit robot under coloured lighting)."""
    rgb = getattr(frame, "front_rgb", None)
    if rgb is None:
        z = np.zeros(0, int)
        return z, z, np.zeros((0, 2))
    m = _purple_mask(rgb)
    vs, us = np.nonzero(m)
    xy, s = _pix_to_plane(us.astype(float), vs.astype(float), K, E, TARGET_Z)
    ok = s > 0
    d = getattr(frame, "front_depth", None)
    if d is not None:
        d = np.asarray(d)
        if d.shape[:2] == m.shape:
            dd = d[vs, us].astype(float) / 1000.0
            ok = ok & (dd > 0) & (np.abs(dd - s) < 0.02)
    ok = ok & (np.abs(xy[:, 0]) < 0.7) & (np.abs(xy[:, 1]) < 0.7)
    return vs[ok], us[ok], xy[ok]


def _components(mask, block=2):
    """Connected components (8-neighbour) on a block-downsampled mask; returns block label image."""
    H, W = mask.shape
    h = H // block
    w = W // block
    m = mask[:h * block, :w * block].reshape(h, block, w, block).any(axis=(1, 3))
    big = h * w + 10
    lab = np.where(m, np.arange(h * w).reshape(h, w), big)
    for _ in range(120):
        p = np.pad(lab, 1, constant_values=big)
        nb = np.minimum.reduce([p[1:-1, 1:-1], p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:],
                                p[:-2, :-2], p[:-2, 2:], p[2:, :-2], p[2:, 2:]])
        nb = np.where(m, nb, big)
        if np.array_equal(nb, lab):
            break
        lab = nb
    return lab, big


def _detect_slots(frame, K, E, min_px=25):
    """Resting target discs in one frame: list of [x, y, n_pixels]."""
    vs, us, xy = _table_purple(frame, K, E)
    if len(vs) == 0:
        return []
    shape = np.asarray(frame.front_rgb).shape[:2]
    mask = np.zeros(shape, bool)
    mask[vs, us] = True
    lab, big = _components(mask, 2)
    rr = np.minimum(vs // 2, lab.shape[0] - 1)
    cc = np.minimum(us // 2, lab.shape[1] - 1)
    L = lab[rr, cc]
    out = []
    for i in np.unique(L[L < big]):
        sel = L == i
        if int(sel.sum()) < min_px:
            continue
        c = xy[sel].mean(0)
        out.append([float(c[0]), float(c[1]), int(sel.sum())])
    return out


# ----------------------------------------------------------------------------------------------- swap analysis
def _grid(xy):
    g = np.zeros((GN, GN), bool)
    ij = np.floor((xy - GLO) / GRID).astype(int)
    ok = (ij >= 0).all(1) & (ij < GN).all(1)
    g[ij[ok, 0], ij[ok, 1]] = True
    p = np.pad(g, 1)
    return (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] |
            p[:-2, :-2] | p[2:, 2:] | p[:-2, 2:] | p[2:, :-2])


def _ghit(g, q):
    ij = np.floor((q - GLO) / GRID).astype(int)
    ok = (ij >= 0).all(1) & (ij < GN).all(1)
    h = np.zeros(len(q), bool)
    h[ok] = g[ij[ok, 0], ij[ok, 1]]
    return h


def _target_radius(xy, S):
    """Outer radius of the resting target discs measured in the reference frame (m)."""
    if len(xy) == 0 or len(S) == 0:
        return 0.046
    d = np.sqrt(((xy[:, None, :] - S[None, :, :]) ** 2).sum(-1)).min(1)
    d = d[d < 0.1]
    if len(d) < 20:
        return 0.046
    return float(min(0.08, max(0.02, np.percentile(d, 99))))


def _slot_templates(ref, K, E, S, near_r):
    vs, us, xy = _table_purple(ref, K, E)
    dref = getattr(ref, "front_depth", None)
    out = []
    for k in range(len(S)):
        if len(xy):
            sel = np.sqrt(((xy - S[k]) ** 2).sum(1)) < near_r
        else:
            sel = np.zeros(0, bool)
        tv = vs[sel]
        tu = us[sel]
        td = np.asarray(dref)[tv, tu].astype(float) if dref is not None else np.zeros(len(tv))
        out.append((tv, tu, td))
    return out


def _frame_stats(frame, K, E, S, tmpl, near_r, off_r):
    vs, us, xy = _table_purple(frame, K, E)
    N = len(S)
    if len(xy):
        d = np.sqrt(((xy[:, None, :] - S[None, :, :]) ** 2).sum(-1))
        near = (d < near_r).sum(0).astype(float)
        off = xy[d.min(1) > off_r]
    else:
        near = np.zeros(N)
        off = np.zeros((0, 2))
    occ = np.zeros(N)
    dimg = getattr(frame, "front_depth", None)
    if dimg is not None:
        dimg = np.asarray(dimg).astype(float)
        for k in range(N):
            tv, tu, td = tmpl[k]
            if len(tv) and dimg.shape[:2] == np.asarray(frame.front_rgb).shape[:2]:
                dd = dimg[tv, tu]
                occ[k] = float(((dd > 0) & (dd < td - 20)).mean())
    return near, occ, off


def _matchings(cands, must, limit=2000):
    """All non-empty sets of disjoint slot pairs over cands covering every slot in must."""
    out = []
    stack = [(sorted(cands), [])]
    while stack and len(out) < limit:
        rem, cur = stack.pop()
        if not rem:
            if cur:
                out.append(cur)
            continue
        a = rem[0]
        rest = rem[1:]
        if a not in must:
            stack.append((rest, cur))
        for j in range(len(rest)):
            stack.append((rest[:j] + rest[j + 1:], cur + [(a, rest[j])]))
    return out


def _score_matching(M, S, offs):
    """Point-symmetry score: off-slot purple points whose reflection about their pair midpoint is also purple
    count +1, unexplained points -1."""
    tot = 0.0
    for off, g in offs:
        expl = np.zeros(len(off), bool)
        for a, b in M:
            m = (S[a] + S[b]) / 2.0
            r = float(np.linalg.norm(S[a] - S[b])) / 2.0
            dd = np.linalg.norm(off - m, axis=1)
            ann = (dd > 0.5 * r) & (dd < max(r, 0.16) + 0.06)
            if ann.any():
                h = np.zeros(len(off), bool)
                h[ann] = _ghit(g, 2 * m - off[ann])
                expl = expl | h
        tot += float(expl.sum()) - float((~expl).sum())
    return tot


def _find_swaps(demo, S, ref, Kr, Er):
    """Detect swap events in the video; returns list of [end_index, [(a, b), ...], start, vacated, occluded, margin]."""
    N = len(S)
    if N < 2 or not demo:
        return []
    rvs, rus, rxy = _table_purple(ref, Kr, Er)
    rt = _target_radius(rxy, S)
    near_r = SLOT_NEAR_FRAC * rt
    off_r = rt + SLOT_OFF_PAD
    tmpl = _slot_templates(ref, Kr, Er, S, near_r)
    base = np.array([max(1, len(t[0])) for t in tmpl], float)
    T = len(demo)
    NEAR = np.zeros((T, N))
    OCC = np.zeros((T, N))
    OFF = []
    for i in range(T):
        K, E = _calib(demo[i])
        near, occ, off = _frame_stats(demo[i], K, E, S, tmpl, near_r, off_r)
        NEAR[i] = near / base
        OCC[i] = occ
        OFF.append(off)
    on = np.array([len(o) > 15 for o in OFF])
    spans = []
    i = 0
    while i < T:
        if on[i]:
            j = i
            while j < T and on[j:j + 3].any():
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1
    out = []
    for a, b in spans:
        vac = [k for k in range(N) if int(((NEAR[a:b, k] < 0.3) & (OCC[a:b, k] < 0.15)).sum()) >= 3]
        occ = [k for k in range(N) if int((OCC[a:b, k] >= 0.15).sum()) >= 3 and k not in vac]
        if not vac:
            continue
        if len(vac) + len(occ) > 8:
            occ = []
        offs = [(OFF[i], _grid(OFF[i])) for i in range(a, b) if len(OFF[i])]
        npts = float(sum(len(o) for o, _ in offs))
        Ms = _matchings(sorted(set(vac) | set(occ)), set(vac))
        if not Ms:
            # a vacated slot without a visible partner: allow any other slot as its partner
            Ms = _matchings(list(range(N)), set(vac))
            Ms = [M for M in Ms if all((p[0] in vac) or (p[1] in vac) for p in M)]
        if not Ms:
            continue
        scored = sorted([(_score_matching(M, S, offs) - 0.02 * len(M) * npts, M) for M in Ms],
                        key=lambda z: -z[0])
        margin = scored[0][0] - scored[1][0] if len(scored) > 1 else scored[0][0]
        out.append([b, scored[0][1], a, vac, occ, float(margin)])
    return out


# ----------------------------------------------------------------------------------------------- releases
def _wrist_color(frame):
    im = getattr(frame, "wrist_rgb", None)
    if im is None:
        return None
    im = np.asarray(im).astype(np.int32)
    H, W = im.shape[:2]
    reg = im[int(0.58 * H):, int(0.35 * W):int(0.94 * W)]
    r = reg[..., 0]
    g = reg[..., 1]
    b = reg[..., 2]
    fr = [float(((r > 100) & (r - g > 60) & (r - b > 60)).mean()),
          float(((g > 100) & (g - r > 50) & (g - b > 50)).mean()),
          float(((b > 100) & (b - r > 60) & (b - g > 60)).mean())]
    j = int(np.argmax(fr))
    return COLORS[j] if fr[j] > 0.15 else None


def _release_events(frames):
    """Gripper releases of a held cube near the table: list of (index, x, y, colour or None); None if no state."""
    out = []
    prev = None
    for i, f in enumerate(frames):
        fg = getattr(f, "fingers", None)
        tcp = getattr(f, "tcp", None)
        if fg is None or tcp is None:
            return None
        w = float(np.mean(np.asarray(fg, float)))
        tcp = np.asarray(tcp, float)
        if prev is not None:
            pw, pw2 = prev
            if 0.008 < pw < 0.03 and w > pw + 0.003 and abs(pw - pw2) < 0.003 and float(tcp[2]) < 0.08:
                if not out or i - out[-1][0] > 15:
                    col = _wrist_color(frames[max(0, i - 3)])
                    out.append((i, float(tcp[0]), float(tcp[1]), col))
            prev = (w, pw)
        else:
            prev = (w, w)
    return out


def _cube_xyz(frame, color, K, E):
    """Goal cube centre estimate [x, y, z, yaw, n_pixels] from the front camera, or None."""
    rgb = getattr(frame, "front_rgb", None)
    if rgb is None:
        return None
    mask = _color_mask(np.asarray(rgb), color)
    if mask.sum() < 8:
        return None
    pts = _depth_points(frame, mask, K, E)
    if pts is not None and len(pts) >= 8:
        pts = pts[(pts[:, 2] > 0.012) & (pts[:, 2] < 0.12)]
    if pts is not None:
        if len(pts) < 8:
            return None
        c = np.median(pts[:, :2], 0)
        pts = pts[np.sum((pts[:, :2] - c) ** 2, 1) < 0.04 ** 2]
        if len(pts) >= 6:
            top = pts[pts[:, 2] > pts[:, 2].max() - 0.006]
            if len(top) >= 4:
                xy = top[:, :2].mean(0)
                yaw = _square_yaw(top[:, :2])
                cam = -E[:, :3].T @ E[:, 3]
                dv = cam[:2] - xy
                nv = float(np.linalg.norm(dv))
                if nv > 1e-6:
                    xy = xy - CUBE_BIAS * dv / nv
                return [float(xy[0]), float(xy[1]), float(pts[:, 2].max()) - CUBE_HALF, yaw, int(len(pts))]
        return None
    vs, us = np.nonzero(mask)
    xy, s = _pix_to_plane(us.astype(float), vs.astype(float), K, E, 2 * CUBE_HALF)
    xy = xy[s > 0]
    if len(xy) < 4:
        return None
    c = np.median(xy, 0)
    return [float(c[0]), float(c[1]), CUBE_HALF, None, int(len(xy))]


def _color_mask(rgb, color):
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    if color == "red":
        return (r > 90) & (g < 60) & (b < 60) & (r - g > 60)
    if color == "green":
        return (g > 90) & (r < 80) & (b < 80) & (g - r > 60)
    return (b > 90) & (r < 70) & (g < 70) & (b - r > 60)


def _depth_points(frame, mask, K, E):
    d = getattr(frame, "front_depth", None)
    if d is None:
        return None
    d = np.asarray(d)
    if d.shape[:2] != mask.shape:
        return None
    vs, us = np.nonzero(mask & (d > 0))
    if len(vs) == 0:
        return np.zeros((0, 3))
    z = d[vs, us].astype(float) / 1000.0
    pc = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], 1)
    return (pc - E[:, 3]) @ E[:, :3]


def _square_yaw(xy):
    """Yaw (mod pi/2, in [-pi/4, pi/4)) of a square from its points: minimal bounding-box area."""
    if len(xy) < 6:
        return None
    p = xy - xy.mean(0)
    best = None
    by = 0.0
    for k in range(45):
        a = (k * 2.0 - 45.0) * math.pi / 180.0
        ca = math.cos(a)
        sa = math.sin(a)
        u = p[:, 0] * ca + p[:, 1] * sa
        v = -p[:, 0] * sa + p[:, 1] * ca
        area = (u.max() - u.min()) * (v.max() - v.min())
        if best is None or area < best:
            best = area
            by = a
    return float(by)


def _visual_releases(frames, color, S):
    """Fallback without robot state: goal cube comes to rest on a slot for >= 8 frames."""
    out = []
    run = []
    for i, f in enumerate(frames):
        K, E = _calib(f)
        c = _cube_xyz(f, color, K, E)
        if c is None or c[2] > 0.035:
            run = []
            continue
        if run and (c[0] - run[-1][1]) ** 2 + (c[1] - run[-1][2]) ** 2 > 0.01 ** 2:
            run = []
        run.append((i, c[0], c[1]))
        if len(run) == 8:
            d = np.hypot(S[:, 0] - c[0], S[:, 1] - c[1]) if len(S) else np.zeros(0)
            if len(d) and float(d.min()) < REL_MATCH:
                if not out or (out[-1][1] - c[0]) ** 2 + (out[-1][2] - c[1]) ** 2 > 0.03 ** 2:
                    out.append((i, c[0], c[1], color))
    return out


# ----------------------------------------------------------------------------------------------- video analysis
def _analyze_video(frames, goal):
    color, k = _parse_goal(goal)
    info = {"color": color, "k": k}
    demo = [f for f in frames if getattr(f, "phase", "exec") == "demo"]
    ref = frames[-1]
    info["n_demo"] = len(demo)
    Kr, Er = _calib(ref)
    slots = _detect_slots(ref, Kr, Er)
    if demo:
        K0, E0 = _calib(demo[0])
        alt = _detect_slots(demo[0], K0, E0)
        if len(alt) > len(slots):   # a target hidden/merged in the current frame: use the video's first frame
            slots = alt
            info["slots_from"] = "video_start"
    S = np.array([[c[0], c[1]] for c in slots], float).reshape(-1, 2)
    info["slots"] = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in S]
    if not demo or len(S) == 0:
        return info
    swaps = _find_swaps(demo, S, ref, Kr, Er)
    info["n_swaps"] = len(swaps)
    info["weak_swaps"] = sum(1 for s in swaps if s[5] < 500)
    rel = _release_events(demo)
    if rel is None:
        rel = _visual_releases(demo, color, S)
        info["release_source"] = "visual"
    else:
        info["release_source"] = "robot_state"
    ident = list(range(len(S)))
    queue = [(int(s[0]), 0, s[1]) for s in swaps] + [(int(r[0]), 1, r) for r in rel]
    queue.sort(key=lambda z: (z[0], z[1]))
    seq = []
    others = 0
    for t, kind, dat in queue:
        if kind == 0:
            for a, b in dat:
                ident[a], ident[b] = ident[b], ident[a]
            continue
        _, x, y, col = dat
        d = np.hypot(S[:, 0] - x, S[:, 1] - y)
        j = int(np.argmin(d))
        if float(d[j]) >= REL_MATCH:
            continue
        if col is not None and color is not None and col != color:
            others += 1
            continue
        seq.append(ident[j])
    info["sequence"] = seq
    info["other_cube_places"] = others
    if seq:
        kk = k - 1 if k > 0 else len(seq) - 1
        kk = max(0, min(kk, len(seq) - 1))
        tid = seq[kk]
        slot = ident.index(tid)
        info["target_id"] = int(tid)
        info["target_slot"] = int(slot)
        info["target"] = [float(S[slot][0]), float(S[slot][1])]
    return info


# ----------------------------------------------------------------------------------------------- motion
def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _grasp_yaw(cube_yaw, cur_yaw):
    """Gripper yaw aligned with cube faces: the one of four equivalents closest to the current yaw."""
    if cube_yaw is None:
        return cur_yaw
    best = None
    for q in range(-4, 5):
        y = cube_yaw + q * math.pi / 2
        if best is None or abs(_wrap(y - cur_yaw)) < abs(_wrap(best - cur_yaw)):
            best = y
    return cur_yaw + _wrap(best - cur_yaw)


def _roll_of(p):
    roll = float(p[3])
    if abs(abs(roll) - math.pi) < 0.5:
        roll = math.pi
    return roll


def _move(robot, x, y, z, yaw, grip, max_step=0.01, settle=30, tol=0.004):
    p = np.asarray(robot.now().tcp, float)
    roll = _roll_of(p)
    start = p[:3].copy()
    goal = np.array([x, y, z], float)
    dist = float(np.linalg.norm(goal - start))
    y0 = float(p[5])
    dyaw = _wrap(float(yaw) - y0)
    n = max(1, int(math.ceil(max(dist / max_step, abs(dyaw) / 0.05))))
    for i in range(1, n + 1):
        s = i / n
        q = start + (goal - start) * s
        robot.step(q[0], q[1], q[2], roll, 0.0, y0 + dyaw * s, grip)
    for _ in range(settle):
        cur = np.asarray(robot.now().tcp, float)
        if np.linalg.norm(cur[:3] - goal) < tol:
            break
        robot.step(x, y, z, roll, 0.0, y0 + dyaw, grip)
    cur = np.asarray(robot.now().tcp, float)
    return float(np.linalg.norm(cur[:3] - goal))


def _hold(robot, grip, n):
    p = np.asarray(robot.now().tcp, float)
    roll = _roll_of(p)
    for _ in range(n):
        robot.step(p[0], p[1], p[2], roll, 0.0, p[5], grip)


def _width(robot):
    return float(np.mean(np.asarray(robot.now().fingers, float)))


def _is_holding(frame):
    """Fingers stopped part-way (a 4 cm cube gives ~0.018 per finger; open is 0.04, empty-closed ~0)."""
    fg = getattr(frame, "fingers", None)
    if fg is None:
        return False
    w = float(np.mean(np.asarray(fg, float)))
    return 0.006 < w < 0.034


def act_pick(robot, x, y, yaw, z=GRASP_Z):
    """Open gripper, go above (x, y) at transit height, descend to grasp height z, close, lift to SAFE_Z.
    Returns finger width after lifting (about 0.018 when a cube is held, ~0 when empty)."""
    p = np.asarray(robot.now().tcp, float)
    if float(p[2]) < SAFE_Z - 0.01:
        _move(robot, p[0], p[1], SAFE_Z, float(p[5]), 1.0, settle=10)
    _move(robot, x, y, SAFE_Z, yaw, 1.0)
    _move(robot, x, y, z + 0.03, yaw, 1.0, max_step=0.008, settle=15)
    err = _move(robot, x, y, z, yaw, 1.0, max_step=0.005)
    _hold(robot, -1.0, 15)
    _move(robot, x, y, SAFE_Z, yaw, -1.0, settle=10)
    w = _width(robot)
    return {"finger_width": w, "holding": bool(0.006 < w < 0.034), "reach_error": err}


def act_place(robot, x, y, yaw, z=PLACE_Z):
    """Carry the held cube at SAFE_Z to above (x, y), descend to z, open the gripper and retreat upward."""
    p = np.asarray(robot.now().tcp, float)
    if float(p[2]) < SAFE_Z - 0.01:
        _move(robot, p[0], p[1], SAFE_Z, float(p[5]), -1.0, settle=10)
    _move(robot, x, y, SAFE_Z, yaw, -1.0)
    _move(robot, x, y, z + 0.03, yaw, -1.0, max_step=0.008, settle=15)
    err = _move(robot, x, y, z, yaw, -1.0, max_step=0.004)
    _hold(robot, 1.0, 12)
    _move(robot, x, y, SAFE_Z, yaw, 1.0, settle=10)
    return {"placed": True, "reach_error": err, "finger_width": _width(robot)}


def act_observe(robot):
    """Hold the current pose (gripper open) for a few control steps."""
    _hold(robot, 1.0, 5)
    return {"observed": True}


# ----------------------------------------------------------------------------------------------- decision
def _mem_out(mem):
    return {k: mem.get(k) for k in MEMORY_FIELDS}


def _int(v, d=0):
    if v is None:
        return d
    return int(v)


def _pick_decision(mem, cur, color):
    K, E = _calib(cur)
    c = _cube_xyz(cur, color, K, E)
    tcp = np.asarray(cur.tcp, float)
    if c is None:
        prev = mem.get("cube_pos")
        if prev is None:
            return None
        c = [prev[0], prev[1], CUBE_HALF, None, 0]
    mem["cube_pos"] = [float(c[0]), float(c[1]), float(c[2])]
    mem["attempts"] = _int(mem.get("attempts")) + 1
    mem["stage"] = "pick"
    yaw = _grasp_yaw(c[3], float(tcp[5]))
    return {"memory": _mem_out(mem), "act": {"tool": "act_pick",
            "args": {"x": float(c[0]), "y": float(c[1]), "yaw": float(yaw)}}}


def perceive_decide(obs, goal, memory, last):
    """Stage machine: analyse the video once (pairwise target swaps + release order), pick the goal-colour cube,
    place it on the slot now holding the k-th visited target; retry a failed grasp (max 4 picks)."""
    mem = dict(memory or {})
    stage = mem.get("stage") or "analyse"
    cur = obs.current
    frames = list(obs.frames)
    observe = {"memory": None, "act": {"tool": "act_observe", "args": {}}}
    if stage == "analyse":
        info = _analyze_video(frames, goal)
        mem["color"] = info.get("color") or "red"
        mem["order"] = [str(s) for s in info.get("sequence", [])]
        mem["target_pos"] = info.get("target")
        if mem["target_pos"] is None and info.get("slots"):
            mem["target_pos"] = info["slots"][0]   # no usable video evidence: guess a target
        keys = ("k", "n_demo", "release_source", "n_swaps", "weak_swaps", "sequence", "target_id",
                "target_slot", "other_cube_places", "slots")
        mem["notes"] = str({q: info[q] for q in keys if q in info})[:1500]
        mem["attempts"] = 0
        mem["cube_pos"] = None
        stage = "pick"
        mem["stage"] = "pick"
        d = _pick_decision(mem, cur, mem["color"])
        if d is not None:
            return d
        mem["stage"] = "done"
        observe["memory"] = _mem_out(mem)
        return observe
    color = mem.get("color") or "red"
    held = _is_holding(cur)
    attempts = _int(mem.get("attempts"))
    if stage == "pick":
        if held:
            stage = "place"
        elif attempts < 4:
            d = _pick_decision(mem, cur, color)
            if d is not None:
                return d
            stage = "done"
        else:
            stage = "done"
    if stage == "place":
        if not held:
            if attempts < 4:
                d = _pick_decision(mem, cur, color)
                if d is not None:
                    return d
            mem["stage"] = "done"
            observe["memory"] = _mem_out(mem)
            return observe
        t = mem.get("target_pos")
        if t is None:
            K, E = _calib(cur)
            now = _detect_slots(cur, K, E)
            t = [now[0][0], now[0][1]] if now else [0.0, 0.0]
            mem["target_pos"] = [float(t[0]), float(t[1])]
        mem["stage"] = "placed"
        return {"memory": _mem_out(mem), "act": {"tool": "act_place",
                "args": {"x": float(t[0]), "y": float(t[1]), "yaw": float(np.asarray(cur.tcp, float)[5])}}}
    if stage == "placed":
        # still running after the place: if the cube rests away from the target, pick it again (bounded)
        t = mem.get("target_pos")
        K, E = _calib(cur)
        c = _cube_xyz(cur, color, K, E)
        if held and t is not None:
            mem["stage"] = "place"
            return perceive_decide(obs, goal, mem, last)
        if t is not None and c is not None and attempts < 4 and c[2] < 0.035 and \
                (c[0] - t[0]) ** 2 + (c[1] - t[1]) ** 2 > 0.03 ** 2:
            mem["notes"] = (str(mem.get("notes")) + " | re-pick: cube off target")[:2000]
            d = _pick_decision(mem, cur, color)
            if d is not None:
                return d
        mem["stage"] = "done"
    mem["stage"] = "done"
    observe["memory"] = _mem_out(mem)
    return observe
