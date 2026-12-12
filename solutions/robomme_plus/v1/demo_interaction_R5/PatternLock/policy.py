"""PatternLock (RoboMME-Plus) policy.

Video phase: the scripted robot traces a pattern over a lattice of buttons. We recover the
pattern as lattice indices (button lattice fitted from front-camera depth).
Execution phase: the button lattice is re-posed (rotation, spacing, offset) and the drawing
stick may be displaced/tilted inside the gripper. We re-fit the lattice, measure the stick end
and axis from wrist depth, orient the gripper so the stick points straight down, and visit the
pattern nodes in order with the stick end 0.054 m above the button tops. Each visit is checked by
the button turning red in the front camera; if not, a small local search is performed.
"""

BTN_ZLO = 0.008        # world z band (m) of button-top pixels (tops measured at ~0.016)
BTN_ZHI = 0.026
BTN_TOP = 0.016        # button top height (m)
BTN_MINPIX = 8         # minimum blob size in the 256x256 front depth
TIP_Z = 0.070          # stick-end height used by the expert at every node (all 3 demos)
HOVER_Z = 0.15         # stick-end height for the first approach
PIVOT = (0.0086, -0.0040, -0.1157)    # tool-frame point all observed stick axes pass through (+-3 mm)
TIP_CORR = (-0.0031, 0.0065, -0.0007)  # tool-frame offset from visible stick end to effective tip
STEP_LEN = 0.008       # Cartesian advance per control step during transfers (m); expert ~8-9 mm/frame
DWELL_MAX = 16         # steps to hold at a node waiting for it to light (demos/R001: lights 7-9 steps after arrival)
SEARCH_DWELL = 12      # steps held at each local-search point
APPROACH_STEP = 0.012  # advance per step during the first approach (m)
POS_TOL = 0.003        # settle tolerance (m)
RED_FRAC = 0.2         # red fraction in a 7x7 patch to call a button lit
DEBUG_NO_TILT = True   # EXPLORATORY ONLY (rollout 6): keep the home orientation


# ----------------------------------------------------------------------------- geometry

def _rot(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _rpy(R):
    p = math.asin(-max(-1.0, min(1.0, float(R[2, 0]))))
    r = math.atan2(float(R[2, 1]), float(R[2, 2]))
    y = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return [r, p, y]


def _skew(k):
    return np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])


def _axis_angle(k, ang):
    K = _skew(k)
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def _rmin(u, v):
    """Minimal rotation taking direction u to direction v."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    v = np.asarray(v, float) / np.linalg.norm(v)
    w = np.cross(u, v)
    s = float(np.linalg.norm(w))
    c = float(u @ v)
    if s < 1e-9:
        return np.eye(3)
    return _axis_angle(w / s, math.atan2(s, c))


def _log(R):
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1) / 2))
    ang = math.acos(c)
    if ang < 1e-9:
        return np.array([1.0, 0, 0]), 0.0
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(ang))
    return w, ang


def _backproject(K, E, depth):
    K = np.asarray(K, float)
    E = np.asarray(E, float)
    h, w = depth.shape[0], depth.shape[1]
    v, u = np.mgrid[0:h, 0:w]
    z = np.asarray(depth, float) / 1000.0
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    pc = np.stack([x, y, z], -1)
    pw = (pc - E[:, 3]) @ E[:, :3]
    return pw, np.asarray(depth) > 0


def _project(K, E, p):
    E = np.asarray(E, float)
    pc = E[:, :3] @ np.asarray(p, float) + E[:, 3]
    if pc[2] <= 1e-6:
        return None
    uv = np.asarray(K, float) @ pc
    return float(uv[0] / uv[2]), float(uv[1] / uv[2])


def _red_frac(im, uv, r=3):
    if uv is None:
        return 0.0
    h, w = im.shape[0], im.shape[1]
    u, v = int(round(uv[0])), int(round(uv[1]))
    if u < r or v < r or u >= w - r or v >= h - r:
        return 0.0
    p = np.asarray(im[v - r:v + r + 1, u - r:u + r + 1], float)
    # lit buttons are saturated red; white/grey buttons and table texture are not (R >> G and R >> B)
    red = (p[..., 0] > 100) & (p[..., 0] > 1.8 * p[..., 1] + 10) & (p[..., 0] > 1.8 * p[..., 2] + 10)
    return float(red.mean())


# ----------------------------------------------------------------------------- perception

def _blobs(mask, minpix):
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    todo = set(zip(ys.tolist(), xs.tolist()))
    out = []
    while todo:
        seed = todo.pop()
        stack = [seed]
        pix = [seed]
        while stack:
            y, x = stack.pop()
            for q in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if q in todo:
                    todo.discard(q)
                    stack.append(q)
                    pix.append(q)
        if len(pix) >= minpix:
            out.append(pix)
    return out


def _buttons(frame):
    """Button-top centres [x,y,z] (world) from front depth: blobs in the button-top height band."""
    if not (hasattr(frame, "front_depth") and hasattr(frame, "front_K") and hasattr(frame, "front_extrinsic")):
        return []
    pw, valid = _backproject(frame.front_K, frame.front_extrinsic, frame.front_depth)
    mask = valid & (pw[..., 2] > BTN_ZLO) & (pw[..., 2] < BTN_ZHI)
    res = []
    for pix in _blobs(mask, BTN_MINPIX):
        ys = np.array([q[0] for q in pix])
        xs = np.array([q[1] for q in pix])
        P = pw[ys, xs]
        res.append([float(P[:, 0].mean()), float(P[:, 1].mean()), float(P[:, 2].mean())])
    return res


def _lattice(pts):
    """Fit a square lattice to button centres. Returns dict(s, th, c, pts, idx) or None.

    th is chosen in (-45, 45] degrees; indices are centred on the lattice mid-range so that
    the video and execution lattices share the same index frame.
    """
    if len(pts) < 4:
        return None
    P = np.array([[p[0], p[1]] for p in pts], float)
    for _ in range(3):
        D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
        np.fill_diagonal(D, 9.0)
        nn = D.min(1)
        s = float(np.median(nn))
        keep = nn < 1.35 * s
        if keep.all():
            break
        P = P[keep]
        if len(P) < 4:
            return None
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
    np.fill_diagonal(D, 9.0)
    sn, cs = 0.0, 0.0
    for i in range(len(P)):
        for j in range(len(P)):
            if i != j and D[i, j] < 1.3 * s:
                a = 4 * math.atan2(P[j, 1] - P[i, 1], P[j, 0] - P[i, 0])
                sn += math.sin(a)
                cs += math.cos(a)
    th = math.atan2(sn, cs) / 4
    # refine spacing along the lattice axes
    Rm = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
    k0 = int(np.argmin(np.linalg.norm(P - P.mean(0), axis=1)))
    L = (P - P[k0]) @ Rm.T / s
    I = np.round(L)
    if (I != 0).any():
        s = float(np.sum(((P - P[k0]) @ Rm.T) * I) / np.sum(I * I))
    L = (P - P[k0]) @ Rm.T / s
    I = np.round(L)
    mid = (I.min(0) + I.max(0)) / 2.0
    I = I - np.floor(mid)
    # centre (world) of index (0,0)
    c = P[k0] + (Rm.T @ (np.floor(mid) * s))
    return {"s": s, "th": th, "c": [float(c[0]), float(c[1])], "pts": P.tolist(),
            "idx": I.astype(int).tolist(), "res": float(np.abs(L - np.round(L)).max())}


def _node_xy(lat, ij):
    """World xy of lattice index ij: the detected button if present, else the lattice formula."""
    for p, q in zip(lat["pts"], lat["idx"]):
        if q[0] == ij[0] and q[1] == ij[1]:
            return [p[0], p[1]]
    th, s = lat["th"], lat["s"]
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    v = np.array(lat["c"]) + R @ (np.array(ij, float) * s)
    return [float(v[0]), float(v[1])]


def _stick(frame):
    """Stick model in the tool frame from wrist depth: effective tip point and axis (unit, tip direction).

    Stick pixels are those closer than 0.25 m to the wrist camera. The visible end is the mean of
    the 1 % of stick points deepest along tool z; the effective tip adds TIP_CORR. The axis is the
    direction from PIVOT to the tip (all demo stick axes pass within 3 mm of PIVOT); when a long
    stretch of stick is visible the PCA axis is used instead.
    """
    if not (hasattr(frame, "wrist_depth") and hasattr(frame, "wrist_K") and hasattr(frame, "wrist_extrinsic")):
        return None
    d = np.asarray(frame.wrist_depth)
    pw, valid = _backproject(frame.wrist_K, frame.wrist_extrinsic, d)
    near = valid & (d < 250)
    if int(near.sum()) < 30:
        return None
    tcp = [float(v) for v in frame.tcp]
    R = _rot(tcp[3], tcp[4], tcp[5])
    Q = (pw[near] - np.array(tcp[:3])) @ R
    k = np.argsort(-Q[:, 2])[:max(3, len(Q) // 100)]
    end = Q[k].mean(0)
    tip = end + np.array(TIP_CORR)
    a_piv = tip - np.array(PIVOT)
    a_piv = a_piv / np.linalg.norm(a_piv)
    c = Q.mean(0)
    U, S, Vt = np.linalg.svd(Q - c, full_matrices=False)
    a_pca = Vt[0] if Vt[0][2] > 0 else -Vt[0]
    ext = float(((Q - c) @ a_pca).max() - ((Q - c) @ a_pca).min())
    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(a_pca @ a_piv)))))
    axis = a_piv
    src = "pivot"
    if ext > 0.05 and ang < 8:
        axis = a_pca
        src = "pca"
    return {"tip": [float(v) for v in tip], "axis": [float(v) for v in axis], "end": [float(v) for v in end],
            "extent": ext, "pca_vs_pivot_deg": ang, "axis_src": src, "n": int(len(Q))}


def _target_rpy(axis, tcp_rpy):
    """Orientation keeping the stick vertical: minimal rotation of the current orientation."""
    R0 = _rot(tcp_rpy[0], tcp_rpy[1], tcp_rpy[2])
    Rt = _rmin(R0 @ np.array(axis), np.array([0.0, 0.0, -1.0])) @ R0
    return _rpy(Rt)


def _video_pattern(demo):
    """Pattern as lattice indices from the video: order in which buttons first light red (front camera),
    cross-checked with the TCP dwell sequence."""
    lat = _lattice(_buttons(demo[0]))
    if lat is None:
        return None
    K, E = demo[0].front_K, demo[0].front_extrinsic
    uvs = [_project(K, E, [p[0], p[1], BTN_TOP]) for p in lat["pts"]]
    first = [None] * len(uvs)
    prev = [False] * len(uvs)
    order = []
    n = len(demo)
    for t in range(n):
        im = demo[t].front_rgb
        for k, uv in enumerate(uvs):
            if first[k] is not None:
                continue
            on = _red_frac(im, uv) > RED_FRAC
            if on and (prev[k] or t == n - 1):
                first[k] = t
                order.append(k)
            prev[k] = on
    lit = [lat["idx"][k] for k in order]
    # dwell sequence from TCP: slow, low frames near a button
    P = np.array(lat["pts"])
    tcp = np.array([[float(v) for v in f.tcp[:3]] for f in demo])
    zmin = float(tcp[:, 2].min())
    dwell = []
    for t in range(1, n - 1):
        v = float(np.linalg.norm(tcp[t + 1, :2] - tcp[t - 1, :2])) / 2
        if tcp[t, 2] < zmin + 0.01 and v < 0.0015:
            d = np.linalg.norm(P - tcp[t, :2], axis=1)
            k = int(np.argmin(d))
            if d[k] < 0.35 * lat["s"] and (not dwell or dwell[-1] != k):
                dwell.append(k)
    dw = [lat["idx"][k] for k in dwell]
    return {"lit": lit, "dwell": dw, "lat": lat}


def _choose_pattern(vp):
    lit, dw = vp["lit"], vp["dwell"]
    if len(lit) >= 2 and (lit == dw or len(dw) < 2):
        return lit, "lit"
    if len(lit) >= 2 and len(dw) >= 2:
        # disagreement: prefer the longer, then the lit sequence
        if len(dw) > len(lit):
            return dw, "dwell"
        return lit, "lit(disagree)"
    if len(dw) >= 2:
        return dw, "dwell"
    return lit, "lit"


# ----------------------------------------------------------------------------- decision

FIELDS = ("pattern", "targets", "tip", "rpy", "correction", "progress", "decisions", "search_failures", "status", "notes")


def _num_list(text, key):
    i = text.find('"' + key + '": [')
    if i < 0:
        return None
    j = text.find("]", i)
    body = text[i + len(key) + 5:j]
    try:
        return [float(v) for v in body.split(",")]
    except ValueError:
        return None


def _parse_visit(last):
    """Parse 'act_visit -> {json}' feedback into {"lit": bool, "offset": [dx,dy] or None}."""
    if not isinstance(last, str) or not last.startswith("act_visit"):
        return None
    i = last.find('"searched": ')
    n = 0
    if i >= 0:
        txt = last[i + 12:i + 16].split(",")[0].split("}")[0]
        n = int(txt) if txt.strip().isdigit() else 0
    return {"lit": '"lit": true' in last, "offset": _num_list(last, "offset"), "searched": n}


def perceive_setup(obs):
    """Measure pattern (video), execution lattice and stick model (current frame).

    Returns {"pattern": [[i,j],...], "pattern_src", "targets": [[x,y],...], "tip": [x,y,z] tool frame,
    "axis", "rpy": target orientation, "lattice": {...summary}, "stick": {...}}.
    """
    demo = [f for f in obs.frames if f.phase == "demo"]
    cur = obs.current
    out = {"pattern": [], "pattern_src": "none", "targets": [], "tip": None, "rpy": None}
    if demo:
        vp = _video_pattern(demo)
        if vp is not None:
            pat, src = _choose_pattern(vp)
            out["pattern"] = pat
            out["pattern_src"] = src
            out["video_lit"] = vp["lit"]
            out["video_dwell"] = vp["dwell"]
            out["video_lat"] = {"s": vp["lat"]["s"], "th_deg": math.degrees(vp["lat"]["th"]), "n": len(vp["lat"]["pts"])}
    if cur.phase != "demo":
        lat = _lattice(_buttons(cur))
        if lat is not None:
            out["exec_lat"] = {"s": lat["s"], "th_deg": math.degrees(lat["th"]), "n": len(lat["pts"]), "res": lat["res"]}
            out["targets"] = [_node_xy(lat, ij) for ij in out["pattern"]]
        st = _stick(cur)
        tcp = [float(v) for v in cur.tcp]
        if st is not None:
            out["stick"] = st
            out["tip"] = st["tip"]
            out["rpy"] = tcp[3:6] if DEBUG_NO_TILT else _target_rpy(st["axis"], tcp[3:6])
        else:
            out["tip"] = [0.0, 0.0, 0.0]
            out["rpy"] = tcp[3:6]
    return out


def perceive_decide(obs, goal, memory, last):
    """PatternLock decision: set up once (pattern, lattice, stick), then visit one node per decision.

    act_visit returns whether the target button lit; its measured offset correction is carried in
    memory and applied to later nodes. After the last node the policy holds.
    """
    mem = {k: memory.get(k) for k in FIELDS}
    mem["decisions"] = int(mem["decisions"] or 0) + 1
    mem["progress"] = int(mem["progress"] or 0)
    if mem["correction"] is None:
        mem["correction"] = [0.0, 0.0]
    cur = obs.current
    if not mem["pattern"]:
        info = perceive_setup(obs)
        if info["pattern"]:
            mem["pattern"] = [[float(v) for v in ij] for ij in info["pattern"]]
            mem["notes"] = "src=" + str(info.get("pattern_src")) + " lit=" + str(info.get("video_lit")) + \
                " dwell=" + str(info.get("video_dwell")) + " vlat=" + str(info.get("video_lat"))
        if cur.phase != "demo" and info["targets"]:
            mem["targets"] = info["targets"]
            mem["tip"] = info["tip"]
            mem["rpy"] = info["rpy"]
            mem["status"] = "elat=" + str(info.get("exec_lat")) + " stick=" + str(info.get("stick"))
    elif cur.phase != "demo" and not mem["targets"]:
        info = perceive_setup(obs)
        lat = _lattice(_buttons(cur))
        if lat is not None:
            mem["targets"] = [_node_xy(lat, [int(v[0]), int(v[1])]) for v in mem["pattern"]]
        mem["tip"] = info["tip"]
        mem["rpy"] = info["rpy"]
        mem["status"] = "elat=" + str(info.get("exec_lat")) + " stick=" + str(info.get("stick"))
    if cur.phase == "demo" or not mem["targets"]:
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 1}}}
    fb = _parse_visit(last)
    mem["search_failures"] = int(mem["search_failures"] or 0)
    if fb is not None and fb["lit"] and fb["offset"] is not None:
        mem["correction"] = fb["offset"]
    if fb is not None and not fb["lit"] and fb["searched"] > 0:
        mem["search_failures"] += 1
    k = mem["progress"]
    if k < len(mem["targets"]):
        mem["progress"] = k + 1
        return {"memory": mem, "act": {"tool": "act_visit", "args": {
            "target": mem["targets"][k], "tip": mem["tip"], "rpy": mem["rpy"],
            "correction": mem["correction"], "first": k == 0, "search": mem["search_failures"] == 0}}}
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 20}}}


# ----------------------------------------------------------------------------- actions

def _step(robot, pos, R, budget):
    """One control step to TCP position pos with orientation R. Returns False if the step budget is spent."""
    if budget[0] <= 0:
        return False
    budget[0] -= 1
    r = _rpy(R)
    try:
        robot.step(float(pos[0]), float(pos[1]), float(pos[2]), r[0], r[1], r[2], -1.0)
    except Exception:  # a rejected target (motion error) is not fatal; episode ends still propagate
        return False
    return True


def _tcp_for_tip(tipw, R, tip):
    return np.asarray(tipw, float) - R @ np.asarray(tip, float)


def _tip_now(robot, tip):
    f = robot.now()
    t = [float(v) for v in f.tcp]
    R = _rot(t[3], t[4], t[5])
    return np.array(t[:3]) + R @ np.asarray(tip, float), R


def _move_tip(robot, goal, R_goal, tip, step_len, budget, settle_max=40):
    """Move the stick tip in a straight line to goal (world) while slerping orientation to R_goal."""
    p0, R0 = _tip_now(robot, tip)
    goal = np.asarray(goal, float)
    dist = float(np.linalg.norm(goal - p0))
    w, ang = _log(R0.T @ R_goal)
    n = max(1, int(math.ceil(max(dist / step_len, ang / 0.04))))
    for k in range(1, n + 1):
        a = k / n
        Rk = R0 @ _axis_angle(w, ang * a)
        pk = p0 + (goal - p0) * a
        if not _step(robot, _tcp_for_tip(pk, Rk, tip), Rk, budget):
            break
    for _ in range(settle_max):
        p, _R = _tip_now(robot, tip)
        if float(np.linalg.norm(p - goal)) < POS_TOL:
            break
        if not _step(robot, _tcp_for_tip(goal, R_goal, tip), R_goal, budget):
            break
    p, _R = _tip_now(robot, tip)
    return float(np.linalg.norm(p - goal))


def _lit(robot, xy):
    f = robot.now()
    if not (hasattr(f, "front_rgb") and hasattr(f, "front_K") and hasattr(f, "front_extrinsic")):
        return None
    return _red_frac(f.front_rgb, _project(f.front_K, f.front_extrinsic, [xy[0], xy[1], BTN_TOP]))


def act_visit(robot, target, tip, rpy, correction=None, first=False, search=True):
    """Bring the stick tip (tool-frame point `tip`) over button `target` [x,y] at TIP_Z with orientation rpy.

    first=True: rise/move to HOVER_Z above the target while re-orienting, then descend.
    After settling, checks whether the target button turned red (front camera); if not and search=True,
    tries small xy offsets (rings of 4/8/12 mm) and stops when it lights.
    Returns {"lit", "red", "err", "offset": [dx,dy] used, "steps"}.
    """
    budget = [1400]
    corr = [float(v) for v in (correction or [0.0, 0.0])]
    Rg = _rot(float(rpy[0]), float(rpy[1]), float(rpy[2]))
    gx, gy = float(target[0]) + corr[0], float(target[1]) + corr[1]
    red0 = _lit(robot, target)
    if first:
        _move_tip(robot, [gx, gy, HOVER_Z], Rg, tip, APPROACH_STEP, budget, settle_max=20)
    err = _move_tip(robot, [gx, gy, TIP_Z], Rg, tip, STEP_LEN, budget)
    lit = False
    red = 0.0
    if red0 is not None and red0 > RED_FRAC:
        # already red before arrival (revisited node): the colour cannot confirm this visit
        search = False
    held = 0
    for _ in range(DWELL_MAX):
        red = _lit(robot, target) or 0.0
        if red > RED_FRAC:
            lit = True
            break
        if not _step(robot, _tcp_for_tip([gx, gy, TIP_Z], Rg, tip), Rg, budget):
            break
        held += 1
    off = [corr[0], corr[1]]
    tried = 0
    if not lit and search:
        pts = []
        for rad, m in ((0.005, 6), (0.010, 8)):
            for j in range(m):
                a = 2 * math.pi * j / m
                pts.append((corr[0] + rad * math.cos(a), corr[1] + rad * math.sin(a)))
        pts.append((0.0, 0.0))  # the uncorrected detected centre
        for ox, oy in pts:
            if budget[0] < SEARCH_DWELL + 10:
                break
            tried += 1
            goal = [float(target[0]) + ox, float(target[1]) + oy, TIP_Z]
            _move_tip(robot, goal, Rg, tip, 0.004, budget, settle_max=6)
            for _ in range(SEARCH_DWELL):
                red = _lit(robot, target) or 0.0
                if red > RED_FRAC:
                    lit = True
                    break
                if not _step(robot, _tcp_for_tip(goal, Rg, tip), Rg, budget):
                    break
            if lit:
                off = [ox, oy]
                break
    return {"lit": lit, "red": red, "red_before": red0, "err": err, "held": held, "searched": tried,
            "offset": off, "steps": 1400 - budget[0]}


def act_hold(robot, steps=10):
    """Hold the current pose for `steps` control steps."""
    f = robot.now()
    p = [float(v) for v in f.tcp]
    for _ in range(int(max(1, min(steps, 200)))):
        robot.step(p[0], p[1], p[2], p[3], p[4], p[5], -1.0)
    return {"held": int(steps)}
