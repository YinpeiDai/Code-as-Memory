"""MoveCube (RoboMME-Plus): imitate the demonstrated tool manner, then move the cube onto the target.

Manners seen in the task video: 'hook' (L-hook pull), 'rod' (ball-tipped rod push), 'scoop'
(scoop, carry, tip out), 'cue' (cue resting on a bridge: aim and strike), 'ball' (yellow ball;
held and used as a pusher).  Perception uses RGB-D colour masks back-projected to world XYZ.
"""

BASE_XY = (-0.615, 0.0)
DEFAULT_K = [[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]]
PI = 3.141592653589793
SUCCESS_TOL = 0.018  # stop correcting (cue / scoop): expert successes ended up to ~0.016 from the target centre
FINE_TOL = 0.010  # push-type tools keep correcting above this error


# ----------------------------------------------------------------------------- frame access
def _field(frame, names):
    for n in names:
        v = getattr(frame, n, None)
        if v is not None:
            return v
    return None


def _cam(frame, cam):
    rgb = _field(frame, [cam + "_rgb"])
    depth = _field(frame, [cam + "_depth"])
    E = _field(frame, [cam + "_extrinsic", cam + "_extrinsics", cam + "_E"])
    K = _field(frame, [cam + "_K", cam + "_intrinsic", cam + "_intrinsics"])
    if rgb is None or depth is None or E is None:
        return None
    K = np.asarray(K if K is not None else DEFAULT_K, dtype=float).reshape(3, 3)
    E = np.asarray(E, dtype=float).reshape(3, 4)
    rgb = np.asarray(rgb)
    depth = np.asarray(depth, dtype=float)
    if depth.ndim == 3:
        depth = depth[..., 0]
    return rgb, depth / 1000.0, K, E


def _tcp(frame):
    v = _field(frame, ["tcp", "tcp_pose", "eef_pose"])
    if v is None:
        return None
    v = [float(a) for a in np.asarray(v, dtype=float).ravel()[:6]]
    if len(v) < 6 or not all(math.isfinite(a) for a in v):
        return None
    return v


def _fingers(frame):
    v = _field(frame, ["fingers", "finger_widths", "gripper"])
    if v is None:
        return None
    return float(np.sum(np.asarray(v, dtype=float).ravel()[:2]))


# ----------------------------------------------------------------------------- image processing
def _world(K, E, depth):
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    pc = np.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)
    R = E[:, :3]
    t = E[:, 3]
    return (pc - t) @ R


def _masks(rgb):
    im = rgb.astype(float) / 255.0
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    mx = im.max(-1)
    mn = im.min(-1)
    d = mx - mn + 1e-9
    h = np.where(mx == r, ((g - b) / d) % 6.0, np.where(mx == g, (b - r) / d + 2.0, (r - g) / d + 4.0)) / 6.0
    s = (mx - mn) / (mx + 1e-9)
    v = mx
    R8, G8, B8 = rgb[..., 0].astype(int), rgb[..., 1].astype(int), rgb[..., 2].astype(int)
    M = {}
    M["red"] = (R8 > 120) & (G8 < 50) & (B8 < 50)
    M["purple"] = (h > 0.72) & (h < 0.88) & (s > 0.15) & (v > 0.55)
    M["yellow"] = (h > 0.1) & (h < 0.18) & (s > 0.45) & (v > 0.55)
    M["blue"] = (h > 0.53) & (h < 0.62) & (s > 0.2) & (v > 0.45)
    M["teal"] = (h > 0.45) & (h < 0.53) & (s > 0.3) & (v > 0.3) & (v < 0.75)
    M["dark"] = (s < 0.3) & (v < 0.45) & (h > 0.45) & (h < 0.7)
    M["pink"] = ((h < 0.06) | (h > 0.97)) & (s > 0.25) & (s < 0.5) & (v > 0.75)
    return M


def _label(mask):
    """Connected components (4-neighbour) by min-label propagation with pointer jumping."""
    H, W = mask.shape
    BIG = H * W
    idx = np.arange(H * W).reshape(H, W)
    lab = np.where(mask, idx, BIG)
    for _ in range(400):
        new = lab.copy()
        new[1:, :] = np.minimum(new[1:, :], lab[:-1, :])
        new[:-1, :] = np.minimum(new[:-1, :], lab[1:, :])
        new[:, 1:] = np.minimum(new[:, 1:], lab[:, :-1])
        new[:, :-1] = np.minimum(new[:, :-1], lab[:, 1:])
        new = np.where(mask, new, BIG)
        flat = np.append(new.ravel(), BIG)
        jumped = np.where(mask, flat[np.minimum(new, BIG)], BIG)
        if np.array_equal(jumped, lab):
            break
        lab = jumped
    return lab, BIG


def _components(mask, P, valid, minpix=3):
    m = mask & valid
    if not m.any():
        return []
    lab, BIG = _label(m)
    vals = lab[m]
    pts = P[m]
    uniq, inv, counts = np.unique(vals, return_inverse=True, return_counts=True)
    out = []
    for k in range(len(uniq)):
        if counts[k] < minpix:
            continue
        w = pts[inv == k]
        if float(w[:, 2].max()) > 0.35:
            continue
        xy = w[:, :2] - w[:, :2].mean(0)
        C = xy.T @ xy / max(1, len(w))
        ev, evec = np.linalg.eigh(C)
        top = w[w[:, 2] > float(w[:, 2].max()) - 0.006]
        if len(top) < 3:
            top = w
        out.append({"n": int(counts[k]), "c": top.mean(0), "zmax": float(w[:, 2].max()),
                    "axis": evec[:, 1], "ext": float(np.sqrt(max(ev[1], 0.0)) * 3.46), "pts": w})
    out.sort(key=lambda o: -o["n"])
    return out


def _parse(frame, cam):
    data = _cam(frame, cam)
    if data is None:
        return None
    rgb, depth, K, E = data
    P = _world(K, E, depth)
    valid = (depth > 0.05) & (P[..., 2] > -0.02) & (P[..., 2] < 0.35) & (np.abs(P[..., 0]) < 1.0) & (np.abs(P[..., 1]) < 0.8)
    M = _masks(rgb)
    out = {}
    for k in ["red", "purple", "yellow", "blue", "teal", "dark", "pink"]:
        out[k] = _components(M[k], P, valid, 3)
    return out


# ----------------------------------------------------------------------------- scene interpretation
def _v2(a):
    return np.array([float(a[0]), float(a[1])])


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def _ang(v):
    return float(math.atan2(float(v[1]), float(v[0])))


def _wrap(a):
    return float((a + PI) % (2 * PI) - PI)


def _rot(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _cube(o):
    if o is None:
        return None
    reds = [c for c in o["red"] if c["n"] >= 8]
    if not reds:
        return None
    c = reds[0]
    w = c["pts"]
    top = w[w[:, 2] > c["zmax"] - 0.012]
    if len(top) < 3:
        top = w
    return [float(top[:, 0].mean()), float(top[:, 1].mean()), float(c["zmax"]), int(c["n"])]


def _target(o):
    if o is None or not o["purple"]:
        return None
    main = o["purple"][0]
    if main["n"] < 6:
        return None
    pts = [p["pts"] for p in o["purple"] if np.linalg.norm(p["c"][:2] - main["c"][:2]) < 0.05]
    w = np.concatenate(pts, 0)
    return [float(w[:, 0].mean()), float(w[:, 1].mean()), int(len(w))]


def _teal_tools(o):
    """Teal handles paired one-to-one with the pink end lying along the handle axis.
    End type: flat plate (scoop), raised ball tip (rod) or low bracket (hook)."""
    tools = []
    if o is None:
        return tools
    pairs = []
    handles = [h for h in o["teal"] if h["n"] >= 25 and h["zmax"] <= 0.06]
    pinks = [p for p in o["pink"] if p["n"] >= 6]
    for hi, h in enumerate(handles):
        for pi, p in enumerate(pinks):
            v = p["c"][:2] - h["c"][:2]
            L = float(np.linalg.norm(v))
            if L < 0.07 or L > 0.5:
                continue
            perp = abs(float(v[0] * h["axis"][1] - v[1] * h["axis"][0]))
            score = perp / L
            if score <= 0.35:
                pairs.append((score, hi, pi, L))
    pairs.sort(key=lambda x: x[0])
    used_h = set()
    used_p = set()
    for score, hi, pi, L in pairs:
        if hi in used_h or pi in used_p:
            continue
        used_h.add(hi)
        used_p.add(pi)
        h = handles[hi]
        p = pinks[pi]
        if p["zmax"] < 0.011:
            kind = "scoop"
        elif p["zmax"] > 0.0235:
            kind = "rod"
        else:
            kind = "hook"
        d = (p["c"][:2] - h["c"][:2]) / L
        ax = _unit(h["axis"])
        if float(ax @ d) < 0:
            ax = -ax
        if float(ax @ d) < 0.8:
            ax = d
        lat = np.array([-ax[1], ax[0]])
        rel = p["pts"][:, :2] - h["c"][:2]
        A = rel @ ax
        B = rel @ lat
        bext = float(B[int(np.argmax(np.abs(B)))])
        sb = 1.0 if bext >= 0 else -1.0
        # hook pocket: inside the far cross-bar, midway between shaft and outer prong (from the expert pulls)
        pa = float(A.max()) - 0.038
        pb = bext - sb * 0.039
        pocket = h["c"][:2] + pa * ax + pb * lat
        tools.append({"kind": kind, "handle": [float(h["c"][0]), float(h["c"][1]), float(h["zmax"])],
                      "axis": [float(ax[0]), float(ax[1])], "end": [float(p["c"][0]), float(p["c"][1]), float(p["zmax"])],
                      "L": L, "pocket": [float(pocket[0]), float(pocket[1])], "score": float(score)})
    return tools


def _ball(o):
    if o is None:
        return None
    ys = [c for c in o["yellow"] if c["n"] >= 15 and 0.02 < c["zmax"] < 0.08]
    if not ys:
        return None
    c = ys[0]
    return [float(c["c"][0]), float(c["c"][1]), float(c["zmax"])]


def _cue(o):
    """Post (dark, tall), bridge (two light-blue blocks) and tip (small light-blue ball)."""
    if o is None:
        return None
    posts = [c for c in o["dark"] if c["n"] >= 20 and c["zmax"] > 0.1]
    if not posts:
        return None
    post = posts[0]
    w = post["pts"]
    hi = w[w[:, 2] > 0.06]
    if len(hi) < 3:
        hi = w
    pxy = np.array([float(hi[:, 0].mean()), float(hi[:, 1].mean())])
    blocks = [c for c in o["blue"] if 20 <= c["n"] <= 400 and 0.035 < c["zmax"] < 0.07
              and 0.02 < float(np.linalg.norm(c["c"][:2] - pxy)) < 0.2]
    if not blocks:
        return None
    b0 = blocks[0]
    near = [b for b in blocks if float(np.linalg.norm(b["c"][:2] - b0["c"][:2])) < 0.06]
    bxy = np.mean([b["c"][:2] for b in near[:2]], axis=0)
    u = _unit(bxy - pxy)
    tip = None
    for c in o["blue"]:
        if c["n"] > 60 or c["zmax"] > 0.04:
            continue
        v = c["c"][:2] - bxy
        L = float(np.linalg.norm(v))
        if L < 0.06 or L > 0.5:
            continue
        cosang = float(v @ u) / L
        if cosang < 0.9:
            continue
        if tip is None or cosang > tip[1]:
            tip = (c["c"][:2], cosang)
    return {"post": [float(pxy[0]), float(pxy[1]), float(post["zmax"])], "bridge": [float(bxy[0]), float(bxy[1])],
            "tip": None if tip is None else [float(tip[0][0]), float(tip[0][1])], "nblocks": len(near)}


def _ramp(o):
    if o is None:
        return None
    big = [c for c in o["blue"] if c["n"] > 300]
    if not big:
        return None
    return float(big[0]["zmax"])


def _scene(frame):
    """Best-effort scene summary from the wrist camera (top-down at home) and the front camera."""
    res = {}
    ow = _parse(frame, "wrist")
    of = _parse(frame, "front")
    for name, fn in [("cube", _cube), ("target", _target), ("ball", _ball), ("cue", _cue)]:
        a = fn(ow)
        b = fn(of)
        res[name] = a if a is not None else b
        if name == "target":
            res["target_front"] = b if b is not None else a
    tw = _teal_tools(ow)
    tf = _teal_tools(of)
    kinds = set([t["kind"] for t in tw])
    res["tools"] = tw + [t for t in tf if t["kind"] not in kinds]
    hz = 0.0
    for o in [ow, of]:
        if o is None:
            continue
        r = _ramp(o)
        if r is not None:
            hz = max(hz, r)
        for c in o["dark"]:
            if c["n"] >= 20:
                hz = max(hz, min(c["zmax"], 0.2))
    res["obstacle_z"] = float(hz)
    return res


def _cube_now(frame):
    """Cube [x, y, z, npix, camera]; the fixed front camera is preferred (consistent with target_front)."""
    for cam in ["front", "wrist"]:
        c = _cube(_parse(frame, cam))
        if c is not None and c[3] >= 15:
            return c + [cam]
    return None


# ----------------------------------------------------------------------------- video (task demo) analysis
def _video_manner(frames):
    demo = [f for f in frames if getattr(f, "phase", "") == "demo"]
    info = {"n_demo": len(demo)}
    if len(demo) < 5:
        return "unknown", info
    widths = [_fingers(f) for f in demo]
    tcps = [_tcp(f) for f in demo]
    gi = None
    for i in range(1, len(demo)):
        if widths[i] is not None and widths[i - 1] is not None and widths[i] < 0.07 and widths[i - 1] >= 0.07:
            gi = i
            break
    first = _scene(demo[0])
    info["first_tools"] = [t["kind"] for t in first["tools"]]
    if gi is None or tcps[gi] is None:
        return _video_manner_visual(demo, first, info)
    j = min(len(demo) - 1, gi + 30)
    g = tcps[gi]
    wclosed = widths[j]
    info["grasp"] = [round(g[0], 3), round(g[1], 3), round(g[2], 3)]
    info["width"] = wclosed
    gxy = _v2(g)
    cands = []
    for t in first["tools"]:
        cands.append((float(np.linalg.norm(_v2(t["handle"]) - gxy)), t["kind"]))
    if first["ball"] is not None:
        cands.append((float(np.linalg.norm(_v2(first["ball"]) - gxy)), "ball"))
    if first["cue"] is not None:
        cands.append((float(np.linalg.norm(_v2(first["cue"]["post"]) - gxy)), "cue"))
    cands.sort()
    info["cands"] = [[round(a, 3), b] for a, b in cands[:4]]
    if g[2] > 0.07:
        return "cue", info
    if cands and cands[0][0] < 0.06:
        return cands[0][1], info
    if wclosed is not None and wclosed > 0.034:
        return "ball", info
    if cands:
        return cands[0][1], info
    return "unknown", info


def _video_manner_visual(demo, first, info):
    """Fallback: the object whose position changed most between the first and last video frame."""
    last = _scene(demo[-1])
    best = ("unknown", 0.0)
    for t in first["tools"]:
        moved = min([float(np.linalg.norm(_v2(t["handle"]) - _v2(s["handle"]))) for s in last["tools"] if s["kind"] == t["kind"]] + [0.3])
        if moved > best[1]:
            best = (t["kind"], moved)
    if first["ball"] is not None:
        moved = 0.3 if last["ball"] is None else float(np.linalg.norm(_v2(first["ball"]) - _v2(last["ball"])))
        if moved > best[1]:
            best = ("ball", moved)
    if first["cue"] is not None and last["cue"] is not None:
        a = _ang(_v2(first["cue"]["bridge"]) - _v2(first["cue"]["post"]))
        b = _ang(_v2(last["cue"]["bridge"]) - _v2(last["cue"]["post"]))
        moved = abs(_wrap(a - b)) * 0.25
        if moved > best[1]:
            best = ("cue", moved)
    info["visual_fallback"] = [best[0], round(best[1], 3)]
    return (best[0] if best[1] > 0.03 else "unknown"), info



# ----------------------------------------------------------------------------- Panda kinematics (offline model, verified on recorded joints/TCP)
DH_A = [0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088]
DH_D = [0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0]
DH_AL = [0.0, -PI / 2, PI / 2, PI / 2, -PI / 2, PI / 2, PI / 2]
Q_LO = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]
Q_HI = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]


def _fk(q):
    T = np.eye(4)
    T[0, 3] = BASE_XY[0]
    T[1, 3] = BASE_XY[1]
    for i in range(7):
        ca, sa = math.cos(DH_AL[i]), math.sin(DH_AL[i])
        ct, st = math.cos(q[i]), math.sin(q[i])
        M = np.array([[ct, -st, 0.0, DH_A[i]], [st * ca, ct * ca, -sa, -DH_D[i] * sa],
                      [st * sa, ct * sa, ca, DH_D[i] * ca], [0.0, 0.0, 0.0, 1.0]])
        T = T @ M
    c, s = math.cos(-PI / 4), math.sin(-PI / 4)
    F = np.array([[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.107 + 0.1034], [0.0, 0.0, 0.0, 1.0]])
    return T @ F


def _rmat(pitch, yaw):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    return Rz @ Ry @ Rx


def _pose_err(T, p, R):
    ep = p - T[:3, 3]
    Re = R @ T[:3, :3].T
    w = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]]) * 0.5
    return np.concatenate([ep, w])


def _ik(q0, pos, pitch, yaw, iters=40):
    """Damped least-squares IK from q0 (joint limits clamped). Returns (q, ok)."""
    q = np.array(q0, dtype=float)
    p = np.array(pos, dtype=float)
    R = _rmat(pitch, yaw)
    lo = np.array(Q_LO)
    hi = np.array(Q_HI)
    ok = False
    for _ in range(iters):
        T = _fk(q)
        e = _pose_err(T, p, R)
        if float(np.linalg.norm(e[:3])) < 1e-3 and float(np.linalg.norm(e[3:])) < 5e-3:
            ok = True
            break
        J = np.zeros((6, 7))
        for j in range(7):
            dq = np.zeros(7)
            dq[j] = 1e-4
            J[:, j] = -_pose_err(_fk(q + dq), p, R) / 1e-4 + e / 1e-4
        lam = 0.03
        step = J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(6), e)
        n = float(np.linalg.norm(step))
        if n > 0.4:
            step = step * 0.4 / n
        q = np.clip(q + step, lo, hi)
    if not ok:
        e = _pose_err(_fk(q), p, R)
        ok = float(np.linalg.norm(e[:3])) < 0.012 and float(np.linalg.norm(e[3:])) < 0.03
    return q, ok


def _path_ok(q0, poses, max_lin=0.08, max_ang=0.25):
    """Follow key poses [x, y, z, pitch, yaw] (yaw continuous) from joints q0 with incremental IK."""
    if q0 is None:
        return True, None
    q = np.array(q0, dtype=float)
    prev = None
    for ps in poses:
        if prev is None:
            pieces = [ps]
        else:
            d = math.sqrt(sum((ps[i] - prev[i]) ** 2 for i in range(3)))
            da = max(abs(ps[3] - prev[3]), abs(ps[4] - prev[4]))
            n = int(max(1, math.ceil(d / max_lin), math.ceil(da / max_ang)))
            pieces = [[prev[i] + (ps[i] - prev[i]) * k / n for i in range(5)] for k in range(1, n + 1)]
        for pc in pieces:
            q, ok = _ik(q, pc[:3], pc[3], pc[4])
            if not ok:
                return False, None
        prev = ps
    return True, [float(a) for a in q]


def _joints(frame):
    v = _field(frame, ["joints", "qpos"])
    if v is None:
        return None
    v = np.asarray(v, dtype=float).ravel()
    return [float(a) for a in v[:7]] if len(v) >= 7 else None


# ----------------------------------------------------------------------------- kinematic helpers
def _az(xy):
    return math.atan2(float(xy[1]) - BASE_XY[1], float(xy[0]) - BASE_XY[0])


def _radius(xy):
    return math.hypot(float(xy[0]) - BASE_XY[0], float(xy[1]) - BASE_XY[1])


def _yaw_options(yaw_des, cur_yaw, period):
    opts = []
    for k in range(-3, 4):
        y = yaw_des + k * period
        if abs(y - cur_yaw) <= 2 * PI + 1e-6:
            opts.append(y)
    opts.sort(key=lambda y: abs(y - cur_yaw))
    if not opts:
        opts = [cur_yaw + _wrap(yaw_des - cur_yaw)]
    return opts[:3]


def _reach_ok(xy):
    r = _radius(xy)
    return 0.27 <= r <= 0.76 and abs(float(xy[1])) < 0.62


def _cur5(cur):
    return [float(cur[0]), float(cur[1]), float(cur[2]), float(cur[4]), float(cur[5])]


# ----------------------------------------------------------------------------- planners (segments for act_sequence)
def _seg(x, y, z, pitch, yaw, grip, lin=0.008, ang=0.04, settle=0):
    return {"pose": [float(x), float(y), float(z), float(pitch), float(yaw)], "grip": float(grip),
            "lin": float(lin), "ang": float(ang), "settle": int(settle)}


def _hold(steps, grip):
    return {"hold": int(steps), "grip": float(grip)}


def _segs_poses(segs):
    return [s["pose"] for s in segs if "pose" in s]


def _plan_grasp(pose_xy, z_grasp, yaw_des, cur, q, z_travel, period):
    x, y = float(pose_xy[0]), float(pose_xy[1])
    chosen = None
    for yaw in _yaw_options(yaw_des, cur[5], period):
        segs = [
            _seg(cur[0], cur[1], max(cur[2], z_travel), 0.0, cur[5], 1.0),
            _seg(x, y, z_travel, 0.0, yaw, 1.0),
            _seg(x, y, z_grasp + 0.06, 0.0, yaw, 1.0, lin=0.006),
            _seg(x, y, z_grasp, 0.0, yaw, 1.0, lin=0.003, settle=25),
            _hold(30, -1.0),
        ]
        ok, qe = _path_ok(q, [_cur5(cur)] + _segs_poses(segs))
        if ok:
            chosen = (segs, yaw, qe)
            break
        if chosen is None:
            chosen = (segs, yaw, None)
    return chosen


def _tool_push_plan(mode, end_local, cube, target, cur, q, z_travel, grip_z):
    """mode 'push' (rod tip behind the cube) / 'pull' (hook pocket around the cube) / 'ball' (held ball)."""
    c = _v2(cube)
    g = _v2(target)
    dvec = g - c
    dist = float(np.linalg.norm(dvec))
    u = _unit(dvec)
    e = _v2(end_local)
    ea = _ang(e) if float(np.linalg.norm(e)) > 1e-6 else 0.0
    sx = 1.0 if e[0] >= 0 else -1.0
    if mode == "push":
        # ball tip 5 cm behind the cube centre; rod held across the push (expert used 37 and 88 deg) so a cube
        # that slips toward the handle side meets the shaft
        p0 = c - 0.05 * u
        alphas = [90, -90, 70, -70, 50, -50, 110, -110, 30, -30, 0]
        base_ang = _ang(u)
        extra = 0.004
        zp, pitch = 0.024, 0.05 * sx
    elif mode == "pull":
        # end_local is the hook pocket here; the shaft runs along local +x or -x (sx)
        ea = 0.0 if sx > 0 else PI
        p0 = c.copy()
        alphas = [0, 15, -15, 30, -30, 45, -45]
        base_ang = _ang(u) + PI
        extra = 0.012
        zp, pitch = 0.024, 0.12 * sx
    else:  # ball held at the TCP, fingers perpendicular to the push
        p0 = c - 0.042 * u
        alphas = [0, 180]
        base_ang = _ang(u)
        extra = 0.003
        zp, pitch = max(0.019, grip_z), 0.0
        e = np.array([0.0, 0.0])
        ea = 0.0
    fallback = None
    best = None
    for a in alphas:
        th = base_ang + math.radians(a)
        psi = th - ea
        start = p0 - _rot(e, psi)
        end = start + (dist + extra) * u
        if not (_reach_ok(start) and _reach_ok(end)):
            continue
        for yaw in _yaw_options(psi, cur[5], 2 * PI):
            segs = [
                _seg(cur[0], cur[1], z_travel, 0.0, cur[5], -1.0, lin=0.006),
                _seg(start[0], start[1], z_travel, 0.0, yaw, -1.0, lin=0.007, ang=0.03),
                _seg(start[0], start[1], z_travel, pitch, yaw, -1.0, ang=0.02),
                _seg(start[0], start[1], zp + 0.04, pitch, yaw, -1.0, lin=0.005),
                _seg(start[0], start[1], zp, pitch, yaw, -1.0, lin=0.002, settle=15),
                _seg(end[0], end[1], zp, pitch, yaw, -1.0, lin=0.0018, settle=20),
            ]
            plan = {"segs": segs, "start": [float(start[0]), float(start[1])], "end": [float(end[0]), float(end[1])],
                    "yaw": float(yaw), "dist": float(dist + extra), "zp": float(zp), "pitch": float(pitch), "alpha": a}
            if mode == "push":
                cost = abs(abs(a) - 90) / 90.0
            elif mode == "pull":
                cost = abs(a) / 45.0
            else:
                cost = 0.0
            if mode == "push":
                cost *= 0.5
            for pt in (start, end):
                r = _radius(pt)
                cost += 0.3 * abs(r - 0.45) + 3.0 * max(0.0, r - 0.62) + 3.0 * max(0.0, 0.33 - r)
            cost += 0.1 * abs(yaw - cur[5]) / PI
            if best is not None and cost >= best[0]:
                continue
            ok, qe = _path_ok(q, [_cur5(cur)] + _segs_poses(segs))
            if ok:
                best = (cost, plan)
            elif fallback is None:
                fallback = plan
    if best is not None:
        return best[1]
    return fallback


def _scoop_plan(plate_local, cube, target, cur, q, z_travel, z_scoop):
    """Scoop: slide the tilted plate under the cube, lift, carry, tip the cube out over the target."""
    e = _v2(plate_local)
    ea = _ang(e)
    sx = 1.0 if e[0] >= 0 else -1.0
    c = _v2(cube)
    g = _v2(target)
    p1 = 0.126 * sx
    zc = max(0.17, z_travel - 0.03)
    best = None
    for da in [0, 20, -20, 40, -40, 60, -60]:
        a = _unit(_rot(_unit(c - np.array(BASE_XY)), math.radians(da)))
        psi = _ang(a) - ea
        plate0 = c - 0.078 * a
        tcp0 = plate0 - _rot(e, psi)
        tcp1 = tcp0 + 0.15 * a
        tcp2 = tcp1 + 0.02 * a
        if not (_reach_ok(tcp0) and _reach_ok(tcp2)):
            continue
        for yaw0 in _yaw_options(psi, cur[5], 2 * PI):
            scoop = [
                _seg(cur[0], cur[1], z_travel, 0.0, cur[5], -1.0, lin=0.006),
                _seg(tcp0[0], tcp0[1], z_travel, 0.0, yaw0, -1.0, lin=0.007, ang=0.03),
                _seg(tcp0[0], tcp0[1], z_travel, p1, yaw0, -1.0, ang=0.02),
                _seg(tcp0[0], tcp0[1], z_scoop + 0.04, p1, yaw0, -1.0, lin=0.005),
                _seg(tcp0[0], tcp0[1], z_scoop, p1, yaw0, -1.0, lin=0.002, settle=15),
                _seg(tcp1[0], tcp1[1], z_scoop, p1, yaw0, -1.0, lin=0.002, settle=10),
                _seg(tcp2[0], tcp2[1], z_scoop, 0.19 * sx, yaw0, -1.0, lin=0.001, ang=0.003, settle=10),
                _seg(tcp2[0], tcp2[1], z_scoop + 0.025, 0.06 * sx, yaw0, -1.0, lin=0.001, ang=0.004, settle=10),
                _seg(tcp2[0], tcp2[1], zc, 0.05 * sx, yaw0, -1.0, lin=0.003),
            ]
            ok, qmid = _path_ok(q, [_cur5(cur)] + _segs_poses(scoop))
            if not ok:
                continue
            radial = _ang(g - np.array(BASE_XY))
            for db in [0, 30, -30, 60, -60, 75, -75, 90, -90, 120, -120, 150, -150, 180]:
                f_ang = radial + math.radians(db)
                fwd = np.array([math.cos(f_ang), math.sin(f_ang)])
                psid = f_ang - ea
                tcpd = (g - 0.07 * fwd) - _rot(e, psid)
                if not _reach_ok(tcpd) or _radius(tcpd) < 0.3:
                    continue
                for yawd in _yaw_options(psid, yaw0, 2 * PI):
                    dump = [
                        _seg(tcpd[0], tcpd[1], zc, 0.05 * sx, yawd, -1.0, lin=0.004, ang=0.012),
                        _seg(tcpd[0], tcpd[1], 0.104, 0.05 * sx, yawd, -1.0, lin=0.003, settle=20),
                        _seg(tcpd[0], tcpd[1], 0.135, 0.35 * sx, yawd, -1.0, lin=0.001, ang=0.006, settle=40),
                        _hold(40, -1.0),
                    ]
                    ok2, qe = _path_ok(qmid, [scoop[-1]["pose"]] + _segs_poses(dump))
                    if ok2:
                        return {"segs": scoop + dump, "tcp0": [float(tcp0[0]), float(tcp0[1])],
                                "dump": [float(tcpd[0]), float(tcpd[1])], "yaw0": float(yaw0), "yawd": float(yawd)}
                    if best is None:
                        best = {"segs": scoop + dump, "tcp0": [float(tcp0[0]), float(tcp0[1])],
                                "dump": [float(tcpd[0]), float(tcpd[1])], "yaw0": float(yaw0), "yawd": float(yawd)}
    return best


def _cue_plan(bridge, tip_r, cube, target, cur, q):
    """Rotate the cue about the bridge to aim at the cube, then strike once (stroke = half the travel)."""
    b = _v2(bridge)
    tc = _v2(cur)
    r = float(np.linalg.norm(tc - b))
    phi0 = _ang(b - tc)
    off = cur[5] - phi0
    c = _v2(cube)
    g = _v2(target)
    u1 = _unit(c - b)
    phi1 = phi0 + _wrap(_ang(u1) - phi0)
    n = int(max(2, math.ceil(abs(phi1 - phi0) / 0.006)))
    segs = []
    step = max(1, n // 40)
    ks = list(range(step, n + 1, step))
    if not ks or ks[-1] != n:
        ks.append(n)
    for k in ks:
        ph = phi0 + (phi1 - phi0) * k / n
        p = b - r * np.array([math.cos(ph), math.sin(ph)])
        segs.append(_seg(p[0], p[1], cur[2], cur[4], ph + off, -1.0, lin=0.003, ang=0.006))
    segs[-1]["settle"] = 30
    pstart = b - r * u1
    if tip_r is None:
        tip_r = max(0.12, float(np.linalg.norm(c - b)) - 0.06)
    D = float(np.linalg.norm(g - b)) - tip_r - 0.02
    s = max(0.03, min(0.16, r + 0.02, 0.5 * D))
    pend = pstart + s * u1
    segs.append({"jump": [float(pend[0]), float(pend[1]), float(cur[2]), float(cur[4]), float(phi1 + off)], "grip": -1.0, "hold": 60})
    ok, qe = _path_ok(q, [_cur5(cur)] + _segs_poses(segs) + [segs[-1]["jump"]])
    return {"segs": segs, "stroke": float(s), "D": float(D), "pstart": [float(pstart[0]), float(pstart[1])],
            "pend": [float(pend[0]), float(pend[1])], "yaw": float(phi1 + off), "r": r, "ik_ok": bool(ok),
            "aim": [float(u1[0]), float(u1[1])]}


def _gripper_push_plan(cube, target, cur, q, z_travel):
    """Fallback without a usable tool: push the cube with the closed fingers."""
    c = _v2(cube)
    g = _v2(target)
    u = _unit(g - c)
    dist = float(np.linalg.norm(g - c))
    start = c - 0.045 * u
    end = start + (dist + 0.003) * u
    best = None
    for yaw in _yaw_options(_ang(u) + PI / 2, cur[5], PI):
        segs = [
            _seg(cur[0], cur[1], z_travel, 0.0, cur[5], -1.0, lin=0.006),
            _seg(start[0], start[1], z_travel, 0.0, yaw, -1.0, lin=0.007),
            _seg(start[0], start[1], 0.02, 0.0, yaw, -1.0, lin=0.004, settle=10),
            _seg(end[0], end[1], 0.02, 0.0, yaw, -1.0, lin=0.002, settle=20),
        ]
        ok, qe = _path_ok(q, [_cur5(cur)] + _segs_poses(segs))
        if ok:
            return {"segs": segs}
        if best is None:
            best = {"segs": segs}
    return best


# ----------------------------------------------------------------------------- memory helpers
def _blank_memory():
    return {"phase": "init", "manner": "unknown", "cube": None, "target": None, "target_front": None, "tool": None,
            "grasp": None, "obstacle_z": 0.0, "attempts": 0, "notes": ""}


def _note(mem, s):
    t = (mem.get("notes") or "") + s + "; "
    mem["notes"] = t[-1500:]


def _z_travel(mem):
    oz = mem.get("obstacle_z") or 0.0
    return float(min(0.3, max(0.2, oz + 0.07)))


def _done_check(mem, frame):
    """Measured cube position and its distance to the target, both from the same camera when possible.
    The returned cube is shifted into the planning (wrist-camera) frame of the stored target."""
    c = _cube_now(frame)
    if c is None:
        return None, None
    g = mem["target"]
    gf = mem.get("target_front") or g
    ref = gf if c[4] == "front" else g
    err = math.hypot(c[0] - ref[0], c[1] - ref[1])
    cx = c[0] - ref[0] + g[0]
    cy = c[1] - ref[1] + g[1]
    return [cx, cy, c[2]], err


# ----------------------------------------------------------------------------- policy entry point
def _act(mem, segs):
    return {"memory": mem, "act": {"tool": "act_sequence", "args": {"segments": segs}}}


def perceive_decide(obs, goal, memory, last):
    """MoveCube policy: classify the demonstrated manner from the task video, then grasp the
    matching tool, move the cube onto the target with it, and verify with the cameras."""
    mem = _blank_memory()
    if isinstance(memory, dict):
        for k in mem:
            if memory.get(k) is not None:
                mem[k] = memory[k]
    frame = obs.current
    cur = _tcp(frame)
    if cur is None:
        cur = [-0.06, 0.0, 0.52, PI, 0.0, 0.0]
    q = _joints(frame)
    width = _fingers(frame)
    phase = mem["phase"]

    if phase == "init":
        manner, info = _video_manner(obs.frames)
        sc = _scene(frame)
        _note(mem, "video=" + manner + " " + str(info.get("grasp")) + " cands=" + str(info.get("cands")))
        mem["manner"] = manner
        mem["obstacle_z"] = sc["obstacle_z"]
        if sc["cube"] is None or sc["target"] is None:
            _note(mem, "cube/target not found")
            mem["attempts"] = mem["attempts"] + 1
            if mem["attempts"] >= 3:
                mem["phase"] = "done"
            return _act(mem, [_hold(10, 1.0)])
        mem["cube"] = sc["cube"][:3]
        mem["target"] = sc["target"][:2]
        mem["target_front"] = sc["target_front"][:2]
        mem["attempts"] = 0
        tool = None
        if manner in ("hook", "rod", "scoop"):
            same = [t for t in sc["tools"] if t["kind"] == manner]
            if same:
                t = same[0]
                tool = {"kind": manner, "handle": t["handle"], "axis": t["axis"], "end": t["end"], "pocket": t["pocket"]}
        elif manner == "ball" and sc["ball"] is not None:
            tool = {"kind": "ball", "handle": sc["ball"], "axis": [1.0, 0.0], "end": None}
        elif manner == "cue" and sc["cue"] is not None:
            cu = sc["cue"]
            ax = _unit(_v2(cu["bridge"]) - _v2(cu["post"]))
            tool = {"kind": "cue", "handle": cu["post"], "axis": [float(ax[0]), float(ax[1])],
                    "end": cu["tip"], "bridge": cu["bridge"]}
        if tool is None:
            others = [t for t in sc["tools"] if t["kind"] in ("rod", "hook")]
            if others:
                t = others[0]
                tool = {"kind": t["kind"], "handle": t["handle"], "axis": t["axis"], "end": t["end"], "pocket": t["pocket"]}
                _note(mem, "fallback tool " + t["kind"])
        mem["tool"] = tool
        if tool is None:
            _note(mem, "no tool; gripper push")
            mem["phase"] = "manip"
            mem["grasp"] = None
            plan = _gripper_push_plan(mem["cube"], mem["target"], cur, q, _z_travel(mem))
            return _act(mem, plan["segs"])
        return _decide_grasp(mem, cur, q)

    if phase == "grasping":
        if width is not None and width < 0.006:
            mem["attempts"] = mem["attempts"] + 1
            _note(mem, "grasp missed w=%.3f" % width)
            if mem["attempts"] > 2:
                mem["tool"] = None
                mem["phase"] = "manip"
                mem["attempts"] = 0
                plan = _gripper_push_plan(mem["cube"], mem["target"], cur, q, _z_travel(mem))
                return _act(mem, [_hold(20, 1.0)] + plan["segs"])
            sc = _scene(frame)
            t = mem["tool"]
            if t["kind"] in ("hook", "rod", "scoop"):
                same = [x for x in sc["tools"] if x["kind"] == t["kind"]]
                if same:
                    t["handle"], t["axis"], t["end"], t["pocket"] = same[0]["handle"], same[0]["axis"], same[0]["end"], same[0]["pocket"]
            elif t["kind"] == "ball" and sc["ball"] is not None:
                t["handle"] = sc["ball"]
            mem["tool"] = t
            return _decide_grasp(mem, cur, q, reopen=True)
        mem["phase"] = "manip"
        mem["attempts"] = 0
        _note(mem, "grasped w=%.3f" % (width if width is not None else -1))
        return _decide_manip(mem, cur, q, True)

    if phase == "manip":
        c, err = _done_check(mem, frame)
        if c is not None:
            mem["cube"] = c
        _note(mem, "check err=" + ("none" if err is None else "%.3f" % err))
        kind = (mem["tool"] or {}).get("kind")
        coarse = kind in ("cue", "scoop")
        tol = SUCCESS_TOL if coarse else FINE_TOL
        if err is not None and err < tol:
            mem["phase"] = "done"
            return _decide_finish(mem, cur)
        mem["attempts"] = mem["attempts"] + 1
        limit = 2 if coarse else 3
        if mem["attempts"] > limit:
            mem["phase"] = "done"
            return _decide_finish(mem, cur)
        if err is None:
            # cube not visible: lift clear of the scene and look again
            return _act(mem, [_seg(cur[0], cur[1], min(0.3, cur[2] + 0.08), 0.0, cur[5], _mem_grip(mem), lin=0.004), _hold(10, _mem_grip(mem))])
        return _decide_manip(mem, cur, q, False)

    # done: hold still and let the episode end
    return _act(mem, [_hold(150, _mem_grip(mem))])


def _mem_grip(mem):
    return -1.0 if mem.get("tool") is not None else 1.0


def _decide_grasp(mem, cur, q, reopen=False):
    t = mem["tool"]
    zt = _z_travel(mem)
    k = t["kind"]
    ax = _unit(t["axis"])
    h = _v2(t["handle"])
    if k in ("hook", "rod", "scoop"):
        p = h - 0.006 * ax
        zg = 0.016 if k != "scoop" else 0.026
        segs, yaw, qe = _plan_grasp(p, zg, _ang(ax), cur, q, zt, PI)
    elif k == "ball":
        c = _v2(mem["cube"])
        g = _v2(mem["target"])
        p = h
        zg = max(0.018, float(t["handle"][2]) - 0.02)
        segs, yaw, qe = _plan_grasp(p, zg, _ang(g - c), cur, q, zt, PI)
    else:  # cue: grasp the post top, gripper yaw along the cue
        p = h - 0.01 * ax
        zg = max(0.09, min(0.13, float(t["handle"][2]) - 0.024))
        segs, yaw, qe = _plan_grasp(p, zg, _ang(-ax), cur, q, max(zt, zg + 0.12), PI)
        segs.append(_hold(10, -1.0))
    if k != "cue":
        segs.append(_seg(p[0], p[1], zg + 0.03, 0.0, yaw, -1.0, lin=0.002))
    if reopen:
        segs = [_hold(20, 1.0)] + [dict(sg, grip=1.0) if "pose" in sg and i < 4 else sg for i, sg in enumerate(segs)]
    mem["grasp"] = {"xy": [float(p[0]), float(p[1])], "z": float(zg), "yaw": float(yaw)}
    mem["phase"] = "grasping"
    return _act(mem, segs)


def _decide_manip(mem, cur, q, first):
    t = mem["tool"]
    zt = _z_travel(mem)
    cube = mem["cube"]
    target = mem["target"]
    if t is None:
        plan = _gripper_push_plan(cube, target, cur, q, zt)
        return _act(mem, plan["segs"])
    g = mem["grasp"]
    k = t["kind"]
    gxy = _v2(g["xy"])
    end_local = np.array([0.0, 0.0])
    if t.get("end") is not None:
        end_local = _rot(_v2(t["end"]) - gxy, -g["yaw"])
    if k == "hook" and t.get("pocket") is not None:
        end_local = _rot(_v2(t["pocket"]) - gxy, -g["yaw"])
    if k in ("rod", "hook", "ball"):
        mode = {"rod": "push", "hook": "pull", "ball": "ball"}[k]
        plan = _tool_push_plan(mode, end_local, cube, target, cur, q, zt, g["z"])
        if plan is None:
            _note(mem, "no feasible tool plan; drop tool, push with gripper")
            gp = _gripper_push_plan(cube, target, cur, q, zt)
            segs = [_seg(cur[0], cur[1], g["z"] + 0.01, 0.0, cur[5], -1.0, lin=0.004), _hold(25, 1.0),
                    _seg(cur[0], cur[1], zt, 0.0, cur[5], 1.0)] + gp["segs"]
            mem["tool"] = None
            return _act(mem, segs)
        segs = plan["segs"]
        e = plan["end"]
        segs.append(_seg(e[0], e[1], plan["zp"] + 0.05, 0.0, plan["yaw"], -1.0, lin=0.002, ang=0.01, settle=10))
        _note(mem, "%s start=%s yaw=%.2f a=%d d=%.3f" % (mode, str([round(v, 3) for v in plan["start"]]), plan["yaw"], plan["alpha"], plan["dist"]))
        return _act(mem, segs)
    if k == "scoop":
        plan = _scoop_plan(end_local, cube, target, cur, q, zt, g["z"] + 0.022)
        if plan is None:
            _note(mem, "no scoop plan; push with scoop")
            plan = _tool_push_plan("push", end_local, cube, target, cur, q, zt, g["z"])
            if plan is None:
                mem["phase"] = "done"
                return _decide_finish(mem, cur)
        else:
            _note(mem, "scoop tcp0=%s dump=%s" % (str([round(v, 3) for v in plan["tcp0"]]), str([round(v, 3) for v in plan["dump"]])))
        return _act(mem, plan["segs"])
    # cue
    b = _v2(t["bridge"])
    if first:
        tip_r = None if t.get("end") is None else float(np.linalg.norm(_v2(t["end"]) - b))
        plan = _cue_plan(t["bridge"], tip_r, cube, target, cur, q)
        t["tip_r0"] = tip_r
        t["r"] = plan["r"]
        segs = plan["segs"]
    else:
        r0 = t.get("r") or 0.09
        u = _unit(t["aim"]) if t.get("aim") is not None else _unit(b - _v2(cur))
        back = b - r0 * u
        cur2 = [float(back[0]), float(back[1]), cur[2], cur[3], cur[4], cur[5]]
        plan = _cue_plan(t["bridge"], t.get("tip_r0"), cube, target, cur2, q)
        segs = [_seg(back[0], back[1], cur[2], cur[4], cur[5], -1.0, lin=0.003, settle=20)] + plan["segs"]
    t["stroke"] = plan["stroke"]
    t["aim"] = plan["aim"]
    mem["tool"] = t
    _note(mem, "cue stroke=%.3f D=%.3f r=%.3f ik=%s" % (plan["stroke"], plan["D"], plan["r"], plan["ik_ok"]))
    return _act(mem, segs)


def _decide_finish(mem, cur):
    t = mem.get("tool")
    grip = -1.0 if t is not None else 1.0
    return _act(mem, [_hold(60, grip)])


# ----------------------------------------------------------------------------- action tool
def act_sequence(robot, segments):
    """Execute segments in order. A segment is one of
    {"pose": [x, y, z, pitch, yaw], "grip": g, "lin": m/step, "ang": rad/step, "settle": n}
    (linear interpolation from the previous commanded pose, roll fixed at pi),
    {"hold": n, "grip": g} (hold the last commanded pose for n steps), or
    {"jump": [x, y, z, pitch, yaw], "grip": g, "hold": n} (one-step target jump, then hold).
    Returns the final measured TCP, finger width and step count."""
    f = robot.now()
    t0 = _tcp(f)
    if t0 is None:
        t0 = [-0.06, 0.0, 0.52, PI, 0.0, 0.0]
    cmd = [t0[0], t0[1], t0[2], t0[4], t0[5]]
    steps = 0
    budget = 1450
    errs = []
    for s in segments:
        g = float(s.get("grip", 1.0))
        if "pose" in s:
            tgt = [float(a) for a in s["pose"]]
            lin = max(1e-4, float(s.get("lin", 0.008)))
            ang = max(1e-4, float(s.get("ang", 0.04)))
            d = math.sqrt(sum((tgt[i] - cmd[i]) ** 2 for i in range(3)))
            da = max(abs(tgt[3] - cmd[3]), abs(tgt[4] - cmd[4]))
            n = int(max(1, math.ceil(d / lin), math.ceil(da / ang)))
            n = min(n, max(1, budget - steps - 5))
            for i in range(1, n + 1):
                a = i / n
                p = [cmd[j] + (tgt[j] - cmd[j]) * a for j in range(5)]
                robot.step(p[0], p[1], p[2], PI, p[3], p[4], g)
                steps += 1
            cmd = tgt
            for i in range(int(s.get("settle", 0))):
                if steps >= budget:
                    break
                robot.step(cmd[0], cmd[1], cmd[2], PI, cmd[3], cmd[4], g)
                steps += 1
                m = _tcp(robot.now())
                if m is not None and i >= 3 and math.sqrt(sum((m[j] - cmd[j]) ** 2 for j in range(3))) < 0.003:
                    break
            m = _tcp(robot.now())
            if m is not None:
                errs.append(round(math.sqrt(sum((m[j] - cmd[j]) ** 2 for j in range(3))), 4))
        elif "jump" in s:
            tgt = [float(a) for a in s["jump"]]
            cmd = tgt
            for i in range(int(s.get("hold", 40))):
                if steps >= budget:
                    break
                robot.step(cmd[0], cmd[1], cmd[2], PI, cmd[3], cmd[4], g)
                steps += 1
        else:
            for i in range(int(s.get("hold", 10))):
                if steps >= budget:
                    break
                robot.step(cmd[0], cmd[1], cmd[2], PI, cmd[3], cmd[4], g)
                steps += 1
        if steps >= budget:
            break
    m = _tcp(robot.now())
    return {"tcp": None if m is None else [round(a, 4) for a in m], "fingers": _fingers(robot.now()),
            "steps": steps, "errs": errs[-6:], "cmd": [round(a, 4) for a in cmd]}
