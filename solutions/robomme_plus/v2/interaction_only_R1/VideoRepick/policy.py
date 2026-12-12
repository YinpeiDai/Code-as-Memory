"""VideoRepick (RoboMME-Plus) policy.

Watch the reset video: find the object the robot picks (finger/TCP proprioception), follow it through the
subsequent shuffle of identical objects with front RGB-D multi-object tracking, then pick it up and put it back
down N times (N parsed from the goal), and finally press the button."""

GRASP_Z = 0.019        # grasp / release TCP height (demo grasp at 0.0194 m)
HOVER_Z = 0.15         # transit height
LOOK_Z = 0.12          # wrist-camera refinement height
STEP_XY = 0.008        # max translation per control step
STEP_YAW = 0.06
ROLL = math.pi
OBJ_ZMIN = 0.012       # objects: saturated pixels whose 3-D point lies 1.2-7 cm above the table
OBJ_ZMAX = 0.07
SAT_MIN = 40
TRACK_R = 0.04         # pixel-to-track gating radius (objects are ~4.5 cm wide)
FINGER_REACH = 0.045   # open finger distance from the TCP along the closing axis
NUMBERS = {"once": 1, "one": 1, "two": 2, "twice": 2, "three": 3, "thrice": 3, "four": 4, "five": 5, "six": 6}


def _backproject(depth, K, E):
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth.astype(float) / 1000.0
    x = (u - K[0][2]) * z / K[0][0]
    y = (v - K[1][2]) * z / K[1][1]
    pc = np.stack([x, y, z], -1).reshape(-1, 3)
    E = np.asarray(E, float)
    pw = (pc - E[:, 3]) @ E[:, :3]
    return pw.reshape(H, W, 3), z > 0


def _cam(frame, cam):
    rgb = np.asarray(getattr(frame, cam + "_rgb"))
    K = np.asarray(getattr(frame, cam + "_K"), float)
    E = np.asarray(getattr(frame, cam + "_extrinsic"), float)
    P, ok = _backproject(np.asarray(getattr(frame, cam + "_depth")), K, E)
    return rgb, P, ok


def _obj_mask(frame, cam="front"):
    """Boolean mask + world points of object pixels: saturated colour and elevated above the table."""
    rgb, P, ok = _cam(frame, cam)
    ri = rgb.astype(int)
    sat = ri.max(-1) - ri.min(-1)
    z = P[..., 2]
    m = ok & (z > OBJ_ZMIN) & (z < OBJ_ZMAX) & (sat > SAT_MIN)
    m = m & (P[..., 0] > -0.45) & (P[..., 0] < 0.35) & (np.abs(P[..., 1]) < 0.4)
    return m, P


def _obj_points(frame, cam="front"):
    m, P = _obj_mask(frame, cam)
    return P[m]


def _components(mask):
    """Connected-component labels (4-neighbour) of a boolean mask, cropped for speed."""
    ys, xs = np.nonzero(mask)
    out = np.full(mask.shape, -1)
    if len(ys) == 0:
        return out
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = mask[y0:y1, x0:x1]
    big = m.size + 1
    lab = np.where(m, np.arange(m.size).reshape(m.shape), big)
    for _ in range(400):
        p = np.pad(lab, 1, constant_values=big)
        n = np.minimum(np.minimum(np.minimum(p[1:-1, 1:-1], p[:-2, 1:-1]), np.minimum(p[2:, 1:-1], p[1:-1, :-2])), p[1:-1, 2:])
        n = np.where(m, n, big)
        if (n == lab).all():
            break
        lab = n
    out[y0:y1, x0:x1] = np.where(m, lab, -1)
    return out


def _kmeans_split(pts, k, iters=10):
    """Split world points of one blob into k clusters (farthest-point init)."""
    c = [pts[0, :2]]
    for _ in range(k - 1):
        d = np.min(np.stack([np.hypot(pts[:, 0] - q[0], pts[:, 1] - q[1]) for q in c], 1), 1)
        c.append(pts[int(np.argmax(d)), :2])
    c = np.array(c, float)
    for _ in range(iters):
        d = np.stack([np.hypot(pts[:, 0] - q[0], pts[:, 1] - q[1]) for q in c], 1)
        a = np.argmin(d, 1)
        for j in range(k):
            if (a == j).sum() > 0:
                c[j] = pts[a == j, :2].mean(0)
    return [list(map(float, q)) for q in c]


def _detect_objects(frame, cam="front", min_pix=15):
    """Object centres [[x, y, npix], ...] from connected components; blobs >1.7x the median size are split."""
    m, P = _obj_mask(frame, cam)
    if m.sum() < min_pix:
        return []
    lab = _components(m)
    ls = lab[m]
    pts = P[m]
    blobs = []
    for l in np.unique(ls):
        s = pts[ls == l]
        if len(s) >= min_pix:
            blobs.append(s)
    if not blobs:
        return []
    med = float(np.median([len(b) for b in blobs]))
    out = []
    for s in blobs:
        k = int(round(len(s) / med)) if len(s) > 1.7 * med else 1
        if k > 1:
            for q in _kmeans_split(s, k):
                out.append([q[0], q[1], int(len(s) // k)])
        else:
            xy = s[:, :2].mean(0)
            out.append([float(xy[0]), float(xy[1]), int(len(s))])
    return out


def _kstep(pts, cen, iters=3, rmax=TRACK_R):
    """Nearest-centre assignment of object points to tracks; returns updated centres and point counts."""
    cen = np.array(cen, float)
    cnt = np.zeros(len(cen), int)
    if len(pts) == 0 or len(cen) == 0:
        return cen, cnt
    for _ in range(iters):
        d = np.hypot(pts[:, None, 0] - cen[None, :, 0], pts[:, None, 1] - cen[None, :, 1])
        a = np.argmin(d, 1)
        dm = d[np.arange(len(pts)), a]
        new = cen.copy()
        for k in range(len(cen)):
            s = pts[(a == k) & (dm < rmax)]
            cnt[k] = len(s)
            if len(s) >= 5:
                new[k] = s[:, :2].mean(0)
        cen = new
    return cen, cnt


def _fingers(frame):
    f = getattr(frame, "fingers", None)
    if f is None:
        return None
    return float(np.mean(np.asarray(f, float)))


def _track_demo(frames):
    """Identify the object grasped in the demo and follow it through the shuffle.

    Returns dict(found, xy, objects, note)."""
    demo = [f for f in frames if getattr(f, "phase", "") == "demo"]
    if len(demo) < 5:
        return {"found": False, "note": "no demo frames"}
    g = None
    rel = None
    for i, f in enumerate(demo):
        fw = _fingers(f)
        if fw is None:
            continue
        if g is None and fw < 0.03 and f.tcp[2] < 0.06:
            g = i
        if g is not None and i > g and fw > 0.035:
            rel = i
            break
    if g is None or rel is None:
        return {"found": False, "note": "no grasp/release in demo"}
    init = _detect_objects(demo[0])
    if not init:
        return {"found": False, "note": "no objects in first demo frame"}
    cen = np.array([[o[0], o[1]] for o in init], float)
    start = rel
    while start < len(demo) - 1 and demo[start].tcp[2] < 0.15:
        start += 1
    cen, cnt = _kstep(_obj_points(demo[start]), cen, 5)
    rxy = np.array(demo[rel].tcp[:2], float)
    dists = np.hypot(cen[:, 0] - rxy[0], cen[:, 1] - rxy[1])
    t = int(np.argmin(dists))
    vel = np.zeros_like(cen)
    lost = 0
    minsep = 1.0
    for f in demo[start + 1:]:
        pts = _obj_points(f)
        new, cnt = _kstep(pts, cen + vel, 3)
        vel = 0.6 * vel + 0.4 * (new - cen)
        cen = new
        if cnt[t] < 5:
            lost += 1
        others = [math.hypot(cen[k][0] - cen[t][0], cen[k][1] - cen[t][1]) for k in range(len(cen)) if k != t]
        if others:
            minsep = min(minsep, min(others))
    note = "N=%d g=%d rel=%d start=%d d0=%.3f lost=%d minsep=%.3f" % (len(cen), g, rel, start, float(dists[t]), lost, minsep)
    return {"found": True, "xy": [float(cen[t][0]), float(cen[t][1])],
            "objects": [[float(c[0]), float(c[1])] for c in cen], "note": note}


def _detect_button(frame, cam="front"):
    """White button base: returns [x, y] (midpoint of robust extent) or None."""
    rgb, P, ok = _cam(frame, cam)
    r = rgb[..., 0].astype(int)
    g = rgb[..., 1].astype(int)
    b = rgb[..., 2].astype(int)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    m = ok & (mn > 150) & (mx - mn < 25) & (P[..., 2] > 0.003) & (P[..., 2] < 0.05)
    m = m & (P[..., 0] > -0.45) & (P[..., 0] < 0.4) & (np.abs(P[..., 1]) < 0.4)
    if m.sum() < 15:
        return None
    lab = _components(m)
    ls = lab[m]
    pts = P[m]
    vals, counts = np.unique(ls, return_counts=True)
    s = pts[ls == vals[int(np.argmax(counts))]]
    if len(s) < 15:
        return None
    lo = np.percentile(s[:, :2], 4, axis=0)
    hi = np.percentile(s[:, :2], 96, axis=0)
    c = (lo + hi) / 2.0
    return [float(c[0]), float(c[1])]


def _parse_count(goal):
    g = (goal or "").lower().replace(",", " ").replace(".", " ")
    words = g.split()
    for i, w in enumerate(words):
        if w in ("times", "time") and i > 0:
            p = words[i - 1]
            if p.isdigit():
                return int(p)
            if p in NUMBERS:
                return NUMBERS[p]
    for w in words:
        if w in ("twice", "thrice", "once"):
            return NUMBERS[w]
    return 1


def _refine(frame, xy, cam, radius=0.035):
    """Object centre near xy from one camera's object points (two recentring passes)."""
    pts = _obj_points(frame, cam)
    if len(pts) == 0:
        return None
    c = np.array(xy, float)
    s = None
    for r in (radius, 0.03, 0.03):
        d = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])
        s = pts[d < r]
        if len(s) < 8:
            return None
        c = s[:, :2].mean(0)
    return {"xy": [float(c[0]), float(c[1])], "n": int(len(s))}


def _choose_yaw(frame, xy, cam="front"):
    """Gripper yaw whose finger paths are farthest from neighbouring objects (closing axis is world y at yaw 0)."""
    pts = _obj_points(frame, cam)
    if len(pts) == 0:
        return 0.0, 1.0
    d = np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1])
    oth = pts[d > 0.033][:, :2]
    if len(oth) == 0:
        return 0.0, 1.0
    best = None
    for k in range(-6, 7):
        a = k * math.pi / 12
        ax = np.array([-math.sin(a), math.cos(a)])
        clear = 1.0
        for sgn in (-1.0, 1.0):
            for r in (0.03, 0.04, 0.05):
                p = np.array(xy) + sgn * r * ax
                clear = min(clear, float(np.min(np.hypot(oth[:, 0] - p[0], oth[:, 1] - p[1]))))
        score = min(clear, 0.03) - 0.002 * abs(k)
        if best is None or score > best[0]:
            best = (score, a, clear)
    return best[1], best[2]


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _move(robot, x, y, z, yaw, grip, tol=0.004, settle=40, max_steps=300):
    """Gradual straight-line motion to an absolute TCP target with TCP feedback."""
    f = robot.now()
    cur = np.array(f.tcp[:3], float)
    cyaw = float(f.tcp[5])
    goal = np.array([x, y, z], float)
    cmd = cur.copy()
    cmd_yaw = cyaw
    n = 0
    while n < max_steps:
        dvec = goal - cmd
        dist = float(np.linalg.norm(dvec))
        if dist > STEP_XY:
            cmd = cmd + dvec * (STEP_XY / dist)
        else:
            cmd = goal.copy()
        dy = _wrap(yaw - cmd_yaw)
        cmd_yaw = cmd_yaw + max(-STEP_YAW, min(STEP_YAW, dy))
        f = robot.step(float(cmd[0]), float(cmd[1]), float(cmd[2]), ROLL, 0.0, float(cmd_yaw), grip)
        n += 1
        if dist <= STEP_XY and abs(_wrap(yaw - cmd_yaw)) < 1e-6:
            break
    for _ in range(settle):
        err = float(np.linalg.norm(np.array(f.tcp[:3], float) - goal))
        if err < tol:
            break
        f = robot.step(float(goal[0]), float(goal[1]), float(goal[2]), ROLL, 0.0, float(yaw), grip)
        n += 1
    return f, n


def _grip(robot, grip, steps=12):
    f = robot.now()
    t = f.tcp
    for _ in range(steps):
        f = robot.step(float(t[0]), float(t[1]), float(t[2]), ROLL, 0.0, float(t[5]), grip)
    return f


def _num_after(txt, key):
    i = txt.find('"' + key + '":')
    if i < 0:
        return None
    j = i + len(key) + 3
    k = j
    while k < len(txt) and txt[k] in " -+.0123456789eE":
        k += 1
    t = txt[j:k].strip()
    if not t:
        return None
    try:
        return float(t)
    except ValueError:
        return None


def _parse_last(last):
    """The prior tool outcome, as a dict (dict passthrough, or the JSON text the harness returns)."""
    if isinstance(last, dict):
        return last
    if not isinstance(last, str):
        return None
    out = {}
    if '"grasped": true' in last:
        out["grasped"] = True
    elif '"grasped": false' in last:
        out["grasped"] = False
    for key in ("x", "y"):
        out[key] = _num_after(last, key)
    return out


FIELDS = ("stage", "target", "button", "count", "done", "attempts", "notes")


def perceive_decide(obs, goal, memory, last):
    """VideoRepick state machine.

    First call: parse the repeat count from the goal, find the object grasped in the demo video (TCP/finger
    proprioception), follow it through the shuffle of identical objects with front-camera RGB-D multi-object
    tracking, and locate the white button. Then issue act_repick (one pick-and-put-down per call, retried on a
    miss) until the count is met, then act_press_button."""
    mem = {k: memory.get(k) for k in FIELDS}
    cur = obs.current
    if mem["stage"] is None:
        mem["count"] = _parse_count(goal)
        tr = _track_demo(list(obs.frames))
        notes = [tr.get("note", "")]
        tgt = tr.get("xy") if tr.get("found") else None
        if tgt is not None:
            ref = _refine(cur, tgt, "front")
            if ref is not None and math.hypot(ref["xy"][0] - tgt[0], ref["xy"][1] - tgt[1]) < 0.03:
                tgt = ref["xy"]
            else:
                notes.append("target not confirmed in current frame")
        else:
            dets = _detect_objects(cur, "front")
            tgt = [dets[0][0], dets[0][1]] if dets else [0.0, 0.0]
            notes.append("no demo target; guessed an object")
        mem["target"] = [float(tgt[0]), float(tgt[1])]
        mem["button"] = _detect_button(cur, "front")
        mem["done"] = 0
        mem["attempts"] = 0
        mem["stage"] = "repick"
        mem["notes"] = "; ".join(n for n in notes if n)
    else:
        res = _parse_last(last)
        if mem["stage"] == "repick" and res is not None and "grasped" in res:
            mem["attempts"] = int(mem["attempts"] or 0) + 1
            if res["grasped"]:
                mem["done"] = int(mem["done"] or 0) + 1
            if res.get("x") is not None and res.get("y") is not None:
                if math.hypot(res["x"] - mem["target"][0], res["y"] - mem["target"][1]) < 0.05:
                    mem["target"] = [float(res["x"]), float(res["y"])]
        if mem["stage"] == "repick" and (int(mem["done"] or 0) >= int(mem["count"] or 1)
                                         or int(mem["attempts"] or 0) >= int(mem["count"] or 1) + 3):
            mem["stage"] = "press"
            if mem["button"] is None:
                mem["button"] = _detect_button(cur, "front")
    if mem["stage"] == "repick":
        act = {"tool": "act_repick", "args": {"x": mem["target"][0], "y": mem["target"][1]}}
    else:
        b = mem["button"] or [-0.2, 0.0]
        act = {"tool": "act_press_button", "args": {"x": b[0], "y": b[1]}}
    return {"memory": mem, "act": act}


def act_repick(robot, x, y):
    """Pick the object centred near world (x, y) (metres) and put it back down at the same place.

    Refines the centre with front and wrist RGB-D, picks a yaw whose finger paths avoid neighbours, grasps at
    GRASP_Z, lifts to HOVER_Z, lowers and releases. Returns {"grasped", "x", "y", "yaw", "fingers", ...}."""
    cx, cy = float(x), float(y)
    f = robot.now()
    ref = _refine(f, [cx, cy], "front")
    if ref is not None and math.hypot(ref["xy"][0] - cx, ref["xy"][1] - cy) < 0.04:
        cx, cy = ref["xy"]
    yaw, clear = _choose_yaw(f, [cx, cy], "front")
    f, _ = _move(robot, cx, cy, HOVER_Z, yaw, 1.0)
    f, _ = _move(robot, cx, cy, LOOK_Z, yaw, 1.0)
    ref = _refine(f, [cx, cy], "wrist")
    wrist_shift = None
    if ref is not None and math.hypot(ref["xy"][0] - cx, ref["xy"][1] - cy) < 0.03:
        wrist_shift = [ref["xy"][0] - cx, ref["xy"][1] - cy]
        cx, cy = ref["xy"]
        yaw2, clear2 = _choose_yaw(f, [cx, cy], "wrist")
        if clear2 > clear + 0.005:
            yaw, clear = yaw2, clear2
    f, _ = _move(robot, cx, cy, 0.06, yaw, 1.0)
    f, _ = _move(robot, cx, cy, GRASP_Z, yaw, 1.0, tol=0.003)
    f = _grip(robot, -1.0, 18)
    fw = _fingers(f)
    if fw is not None and fw < 0.004:
        f = _grip(robot, 1.0, 10)
        f, _ = _move(robot, cx, cy, HOVER_Z, yaw, 1.0, tol=0.01, settle=10)
        nxt = _refine(f, [cx, cy], "front", radius=0.05)
        nx, ny = (nxt["xy"] if nxt is not None else [cx, cy])
        return {"grasped": False, "x": nx, "y": ny, "yaw": yaw, "fingers_closed": fw, "clear": clear,
                "wrist_shift": wrist_shift}
    f, _ = _move(robot, cx, cy, HOVER_Z, yaw, -1.0, tol=0.01, settle=10)
    fw2 = _fingers(f)
    grasped = fw2 is None or fw2 > 0.004
    f, _ = _move(robot, cx, cy, 0.05, yaw, -1.0, tol=0.01, settle=5)
    f, _ = _move(robot, cx, cy, GRASP_Z + 0.003, yaw, -1.0, tol=0.003, settle=20)
    f = _grip(robot, 1.0, 12)
    f, _ = _move(robot, cx, cy, HOVER_Z, yaw, 1.0, tol=0.01, settle=10)
    nxt = _refine(f, [cx, cy], "front")
    nx, ny = (nxt["xy"] if nxt is not None else [cx, cy])
    return {"grasped": bool(grasped), "x": nx, "y": ny, "yaw": yaw, "fingers": fw2, "fingers_closed": fw,
            "clear": clear, "wrist_shift": wrist_shift}


def act_press_button(robot, x, y):
    """Close the gripper, move above the button at world (x, y), press down onto it and lift."""
    f = robot.now()
    bx, by = float(x), float(y)
    f, _ = _move(robot, bx, by, HOVER_Z, 0.0, -1.0, tol=0.006)
    loc = _detect_button(f, "wrist")
    if loc is not None and math.hypot(loc[0] - bx, loc[1] - by) < 0.03:
        bx, by = loc
        f, _ = _move(robot, bx, by, HOVER_Z, 0.0, -1.0, tol=0.006)
    f, _ = _move(robot, bx, by, 0.05, 0.0, -1.0, tol=0.006)
    zs = []
    for k in range(60):
        f = robot.step(bx, by, 0.005, ROLL, 0.0, 0.0, -1.0)
        zs.append(float(f.tcp[2]))
        if len(zs) > 8 and abs(zs[-1] - zs[-8]) < 0.0007:
            break
    zmin = min(zs)
    f, _ = _move(robot, bx, by, HOVER_Z, 0.0, -1.0, tol=0.01, settle=5)
    for _ in range(20):
        f = robot.step(bx, by, HOVER_Z, ROLL, 0.0, 0.0, -1.0)
    return {"pressed_to_z": zmin, "x": bx, "y": by}
