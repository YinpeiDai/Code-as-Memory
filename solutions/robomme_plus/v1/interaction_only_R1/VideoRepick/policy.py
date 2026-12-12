"""VideoRepick (RoboMME-Plus) policy.

The task video shows the robot picking one of several identical objects, putting it down, after which the
objects are shuffled. We track every object through the video with front-camera RGB-D (height-above-table
segmentation + k-means tracking with constant-velocity prediction), identify the picked one, then pick it up and
put it down the required number of times and press the button.
"""

HOVER_Z = 0.15         # transit height
GRASP_Z = 0.02         # grasp / release TCP height (expert grasp in the video: 0.019-0.022)
PLACE_Z = 0.022
OBJ_ZMIN = 0.012       # points above this height (table at ~0.001) are object/button points
OBJ_ZMAX = 0.08
SAT_MIN = 30           # max-min channel difference: objects are saturated, button/robot are white/grey
STEP_XY = 0.008        # max translation per control step
STEP_YAW = 0.06
ROLL = math.pi
TRACK_GATE = 0.035
NUMBERS = {"once": 1, "one": 1, "two": 2, "twice": 2, "three": 3, "thrice": 3, "four": 4, "five": 5, "six": 6}


# ----------------------------------------------------------------------------- perception helpers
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


def _sat(rgb):
    r = rgb[..., 0].astype(int)
    g = rgb[..., 1].astype(int)
    b = rgb[..., 2].astype(int)
    return np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)


def _obj_points(frame, cam="front", button=None, zmin=OBJ_ZMIN):
    """World points (n,3) of saturated things above the table (the objects), excluding the gripper region."""
    rgb, P, ok = _cam(frame, cam)
    m = ok & (P[..., 2] > zmin) & (P[..., 2] < OBJ_ZMAX) & (_sat(rgb) > SAT_MIN)
    m = m & (P[..., 0] > -0.5) & (P[..., 0] < 0.4) & (np.abs(P[..., 1]) < 0.45)
    pts = P[m]
    tcp = getattr(frame, "tcp", None)
    if tcp is not None and float(tcp[2]) < 0.13 and len(pts):
        d = np.hypot(pts[:, 0] - float(tcp[0]), pts[:, 1] - float(tcp[1]))
        pts = pts[d > 0.05]
    if button is not None and len(pts):
        d = np.maximum(np.abs(pts[:, 0] - button[0]), np.abs(pts[:, 1] - button[1]))
        pts = pts[d > 0.025]
    return pts


def _grid_clusters(pts, cell=0.006, min_pts=12):
    """Cluster xy points by connected occupied grid cells. Returns list of point arrays."""
    if len(pts) == 0:
        return []
    ij = np.floor(pts[:, :2] / cell).astype(int)
    i0 = ij.min(0)
    ij = ij - i0
    H, W = ij.max(0) + 1
    occ = np.zeros((H + 2, W + 2), bool)
    occ[ij[:, 0] + 1, ij[:, 1] + 1] = True
    big = occ.size + 1
    lab = np.where(occ, np.arange(occ.size).reshape(occ.shape), big)
    for _ in range(300):
        p = np.pad(lab, 1, constant_values=big)
        n = np.minimum(np.minimum(np.minimum(p[1:-1, 1:-1], p[:-2, 1:-1]), np.minimum(p[2:, 1:-1], p[1:-1, :-2])), p[1:-1, 2:])
        n = np.minimum(n, np.minimum(np.minimum(p[:-2, :-2], p[2:, 2:]), np.minimum(p[:-2, 2:], p[2:, :-2])))
        n = np.where(occ, n, big)
        if (n == lab).all():
            break
        lab = n
    pl = lab[ij[:, 0] + 1, ij[:, 1] + 1]
    out = []
    for l in np.unique(pl):
        s = pts[pl == l]
        if len(s) >= min_pts:
            out.append(s)
    return out


def _kmeans(xy, centers, iters=4):
    c = np.array(centers, float)
    for _ in range(iters):
        d = np.hypot(xy[:, None, 0] - c[None, :, 0], xy[:, None, 1] - c[None, :, 1])
        a = np.argmin(d, 1)
        for k in range(len(c)):
            s = xy[a == k]
            if len(s):
                c[k] = s.mean(0)
    return c


def _detect_objects(frame, button=None, cam="front"):
    """Object centres (xy, approx centroid of visible points) in one frame; merged blobs are split by size."""
    pts = _obj_points(frame, cam, button)
    cl = _grid_clusters(pts)
    if not cl:
        return [], pts
    sizes = np.array([len(s) for s in cl], float)
    unit = float(np.median(sizes))
    out = []
    for s in cl:
        k = int(max(1, round(len(s) / max(unit, 1.0))))
        xy = s[:, :2]
        if k == 1:
            out.append(xy.mean(0))
        else:
            # split along principal axis
            mu = xy.mean(0)
            w, V = np.linalg.eigh(np.cov((xy - mu).T))
            ax = V[:, -1]
            proj = (xy - mu) @ ax
            qs = [np.percentile(proj, 100.0 * (j + 0.5) / k) for j in range(k)]
            c = _kmeans(xy, [mu + q * ax for q in qs])
            out.extend(list(c))
    return [np.array(o, float) for o in out], pts


def _detect_button(frame, cam="front"):
    """White button base: [x, y] (robust extent midpoint) or None."""
    rgb, P, ok = _cam(frame, cam)
    r = rgb[..., 0].astype(int)
    g = rgb[..., 1].astype(int)
    b = rgb[..., 2].astype(int)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    m = ok & (mn > 150) & (mx - mn < 25) & (P[..., 2] > 0.003) & (P[..., 2] < 0.05)
    m = m & (P[..., 0] > -0.45) & (P[..., 0] < 0.4) & (np.abs(P[..., 1]) < 0.4)
    tcp = getattr(frame, "tcp", None)
    if tcp is not None and float(tcp[2]) < 0.13:
        m = m & (np.hypot(P[..., 0] - float(tcp[0]), P[..., 1] - float(tcp[1])) > 0.06)
    pts = P[m]
    if len(pts) < 15:
        return None
    cl = _grid_clusters(pts, cell=0.006, min_pts=15)
    if not cl:
        return None
    s = max(cl, key=len)
    lo = np.percentile(s[:, :2], 4, axis=0)
    hi = np.percentile(s[:, :2], 96, axis=0)
    c = (lo + hi) / 2.0
    return [float(c[0]), float(c[1])]


def _fingers(frame):
    f = getattr(frame, "fingers", None)
    if f is None:
        return None
    return float(np.mean(np.asarray(f, float)))


# ----------------------------------------------------------------------------- video tracking
def _find_pick(demo):
    """Index of grasp close and of release in the video (from finger widths and TCP height)."""
    g = None
    rel = None
    for i, f in enumerate(demo):
        fw = _fingers(f)
        tcp = getattr(f, "tcp", None)
        if fw is None or tcp is None:
            continue
        if g is None and fw < 0.03 and float(tcp[2]) < 0.08:
            g = i
        if g is not None and i > g and fw > 0.035:
            rel = i
            break
    return g, rel


def _track_video(frames, button):
    demo = [f for f in frames if getattr(f, "phase", "") == "demo"]
    info = {"found": False}
    if len(demo) < 5:
        info["note"] = "no demo frames"
        return info
    g, rel = _find_pick(demo)
    if g is None or rel is None:
        info["note"] = "no grasp/release found"
        return info
    rel_xy = np.array([float(demo[rel].tcp[0]), float(demo[rel].tcp[1])])
    # start once the gripper has lifted away after release
    s = rel
    while s < len(demo) - 1 and float(demo[s].tcp[2]) < 0.14:
        s += 1
    objs, _ = _detect_objects(demo[s], button)
    if not objs:
        info["note"] = "no objects after release"
        return info
    C = np.array(objs, float)
    d0 = np.hypot(C[:, 0] - rel_xy[0], C[:, 1] - rel_xy[1])
    tgt = int(np.argmin(d0))
    V = np.zeros_like(C)
    lost = np.zeros(len(C), int)
    nlost = 0
    minsep = 1.0
    for f in demo[s + 1:]:
        pts = _obj_points(f, "front", button)
        P = C + V
        if len(pts) < 5:
            C = P
            V = V * 0.8
            continue
        xy = pts[:, :2]
        d = np.hypot(xy[:, None, 0] - P[None, :, 0], xy[:, None, 1] - P[None, :, 1])
        keep = d.min(1) < TRACK_GATE
        xy = xy[keep]
        c = P.copy()
        cnt = np.zeros(len(C), int)
        for _ in range(4):
            d = np.hypot(xy[:, None, 0] - c[None, :, 0], xy[:, None, 1] - c[None, :, 1])
            a = np.argmin(d, 1)
            for k in range(len(c)):
                sel = xy[a == k]
                cnt[k] = len(sel)
                if len(sel) >= 12:
                    c[k] = sel.mean(0)
                else:
                    c[k] = P[k]
        newC = c
        for k in range(len(C)):
            if cnt[k] >= 12:
                step = newC[k] - C[k]
                n = float(np.hypot(step[0], step[1]))
                if n > 0.02:
                    step = step * (0.02 / n)
                    newC[k] = C[k] + step
                V[k] = 0.5 * V[k] + 0.5 * step
                lost[k] = 0
            else:
                V[k] = V[k] * 0.8
                lost[k] += 1
                if k == tgt:
                    nlost += 1
        C = newC
        dt = np.hypot(C[:, 0] - C[tgt, 0], C[:, 1] - C[tgt, 1])
        dt[tgt] = 9.0
        minsep = min(minsep, float(dt.min()))
    info.update({"found": True, "xy": [float(C[tgt, 0]), float(C[tgt, 1])], "n_obj": int(len(C)),
                 "lost": int(nlost), "minsep": round(minsep, 4), "start": int(s),
                 "all": [[round(float(c[0]), 4), round(float(c[1]), 4)] for c in C]})
    return info


# ----------------------------------------------------------------------------- object geometry
def _fit_circle(xy):
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    s = np.linalg.lstsq(A, b, rcond=None)[0]
    c = s[:2]
    r = math.sqrt(max(1e-8, float(s[2] + c @ c)))
    return c, r


def _geometry(pts, xy, radius=0.035):
    """Grasp geometry of the object near xy from world points of its top face.

    The top face of the nearest top-height cluster is analysed with PCA: the gripper closes along the minor axis
    (narrowest direction; for a crescent this runs through its bite, so the pads touch the back and both horns), and
    the TCP goes to the centre of the face's bounding box in that rotated frame.
    Returns {"c": [x, y], "yaw", "width" (extent along the closing direction), "length", "n", "ztop"} or None."""
    if len(pts) == 0:
        return None
    d = np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1])
    near = pts[d < radius]
    if len(near) < 10:
        return None
    zt = float(np.percentile(near[:, 2], 95))
    top = near[near[:, 2] > zt - 0.008]
    cl = _grid_clusters(top, cell=0.004, min_pts=6)
    if not cl:
        return None
    dist = [math.hypot(float(c[:, 0].mean()) - xy[0], float(c[:, 1].mean()) - xy[1]) for c in cl]
    q = cl[int(np.argmin(dist))][:, :2]
    ext = q.max(0) - q.min(0)
    if max(float(ext[0]), float(ext[1])) > 0.06:
        # probably merged with a touching neighbour: keep the part nearest the estimate
        mu = q.mean(0)
        q = q[np.hypot(q[:, 0] - xy[0], q[:, 1] - xy[1]) < 0.024]
        if len(q) < 6:
            return None
    mu = q.mean(0)
    w, V = np.linalg.eigh(np.cov((q - mu).T) + 1e-9 * np.eye(2))
    dmin = V[:, 0]
    dmaj = V[:, 1]
    a = (q - mu) @ dmin
    b = (q - mu) @ dmaj
    a0, a1 = np.percentile(a, 2), np.percentile(a, 98)
    b0, b1 = np.percentile(b, 2), np.percentile(b, 98)
    c = mu + dmin * (a0 + a1) / 2 + dmaj * (b0 + b1) / 2
    yaw = _wrap_half(math.atan2(dmin[0], -dmin[1]))
    return {"c": [float(c[0]), float(c[1])], "yaw": yaw, "width": float(a1 - a0), "length": float(b1 - b0),
            "n": int(len(q)), "ztop": zt}


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _wrap_half(a):
    """Gripper yaw is symmetric under pi: map to [-pi/2, pi/2)."""
    return ((a + math.pi / 2) % math.pi) - math.pi / 2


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


def _nearest(objs, xy, gate):
    if not objs:
        return None
    d = [math.hypot(o[0] - xy[0], o[1] - xy[1]) for o in objs]
    i = int(np.argmin(d))
    if d[i] < gate:
        return objs[i]
    return None


# ----------------------------------------------------------------------------- motion
def _move(robot, x, y, z, yaw, grip, tol=0.004, settle=40, max_steps=300):
    """Gradual straight-line motion to an absolute TCP target with TCP feedback."""
    f = robot.now()
    cmd = np.array(f.tcp[:3], float)
    cmd_yaw = float(f.tcp[5])
    goal = np.array([x, y, z], float)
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


def _choose_yaw(yaw, current):
    """Equivalent gripper yaw (mod pi) closest to the current TCP yaw."""
    best = yaw
    for k in (-1, 0, 1):
        c = yaw + k * math.pi
        if abs(c) <= math.pi * 0.75 and abs(_wrap(c - current)) < abs(_wrap(best - current)):
            best = c
    return best


def _parse_last(last):
    if isinstance(last, dict):
        return last
    if not isinstance(last, str):
        return None
    out = {}
    if '"grasped": true' in last:
        out["grasped"] = True
    elif '"grasped": false' in last:
        out["grasped"] = False
    return out


# ----------------------------------------------------------------------------- policy
def perceive_decide(obs, goal, memory, last):
    """VideoRepick state machine.

    First call: parse the repeat count, locate the button, find the pick in the video from finger/TCP
    proprioception, track all objects through the subsequent shuffle and keep the picked one. Then call act_repick
    (one pick-up-and-put-down per call; misses are retried) until the count is met, then act_press_button."""
    mem = dict(memory)
    for k in ("stage", "target", "color", "button", "count", "done", "attempts", "yaw", "notes"):
        mem.setdefault(k, None)
    cur = obs.current
    if mem["stage"] is None:
        mem["count"] = _parse_count(goal)
        frames = list(obs.frames)
        demo = [f for f in frames if getattr(f, "phase", "") == "demo"]
        button = _detect_button(demo[0] if demo else cur, "front") or _detect_button(cur, "front")
        mem["button"] = button
        tr = _track_video(frames, button)
        notes = [str({k: v for k, v in tr.items() if k != "all"})]
        objs, _ = _detect_objects(cur, button)
        tgt = tr.get("xy") if tr.get("found") else None
        if tgt is not None:
            n = _nearest(objs, tgt, 0.05)
            if n is not None:
                tgt = [float(n[0]), float(n[1])]
            else:
                notes.append("target not snapped")
        elif objs:
            tgt = [float(objs[0][0]), float(objs[0][1])]
            notes.append("no track; guessed first object")
        else:
            tgt = [0.0, 0.0]
            notes.append("no objects seen")
        mem["target"] = [float(tgt[0]), float(tgt[1])]
        mem["color"] = "none"
        mem["done"] = 0
        mem["attempts"] = 0
        mem["stage"] = "repick"
        mem["yaw"] = 0.0
        mem["notes"] = "; ".join(notes)[:900]
    else:
        res = _parse_last(last)
        if mem["stage"] == "repick" and res is not None and "grasped" in res:
            mem["attempts"] = int(mem["attempts"] or 0) + 1
            if res["grasped"]:
                mem["done"] = int(mem["done"] or 0) + 1
        # re-locate the target object in the current scene (it may have shifted when put down)
        objs, _ = _detect_objects(cur, mem["button"])
        n = _nearest(objs, mem["target"], 0.04)
        if n is not None:
            mem["target"] = [float(n[0]), float(n[1])]
        if mem["stage"] == "repick" and (int(mem["done"] or 0) >= int(mem["count"] or 1)
                                         or int(mem["attempts"] or 0) >= int(mem["count"] or 1) + 3):
            mem["stage"] = "press"
            b = _detect_button(cur, "front")
            if b is not None:
                mem["button"] = b
    if mem["stage"] == "repick":
        geo = _geometry(_obj_points(cur, "front", mem["button"]), mem["target"])
        x, y = mem["target"]
        yaw = 0.0
        if geo is not None:
            x, y = geo["c"]
            yaw = geo["yaw"]
        mem["yaw"] = float(yaw)
        act = {"tool": "act_repick", "args": {"x": float(x), "y": float(y), "yaw": float(yaw)}}
    else:
        b = mem["button"] or [-0.2, 0.0]
        act = {"tool": "act_press_button", "args": {"x": b[0], "y": b[1]}}
    return {"memory": mem, "act": act}


def _cam_offset(frame, cam="wrist"):
    """World xy offset of the camera centre from the TCP in this frame."""
    E = np.asarray(getattr(frame, cam + "_extrinsic"), float)
    c = -E[:, :3].T @ E[:, 3]
    return [float(c[0] - frame.tcp[0]), float(c[1] - frame.tcp[1])]


def _choose_grasp_yaw(pts, c, yaw0):
    """Gripper yaw near yaw0 (mod pi) whose two finger pads stay clear of neighbouring object points."""
    if len(pts):
        d = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])
        nb = pts[(d > 0.026) & (d < 0.12)][:, :2]
    else:
        nb = np.zeros((0, 2))
    best = None
    for k in range(12):
        dy = k * math.pi / 12
        if dy > math.pi / 2:
            dy -= math.pi
        yaw = _wrap_half(yaw0 + dy)
        dv = np.array([math.sin(yaw), -math.cos(yaw)])
        pv = np.array([-dv[1], dv[0]])
        clear = 1.0
        if len(nb):
            for sgn in (-1.0, 1.0):
                for t in (-0.01, 0.0, 0.01):
                    p = np.array(c) + sgn * 0.045 * dv + t * pv
                    clear = min(clear, float(np.min(np.hypot(nb[:, 0] - p[0], nb[:, 1] - p[1]))))
        score = -abs(dy) * 0.02 + (0.0 if clear > 0.022 else (clear - 0.022) * 10.0)
        if best is None or score > best[0]:
            best = (score, yaw, clear)
    return best[1], best[2]


def act_repick(robot, x, y, yaw=0.0):
    """Grasp the object whose centre is at world (x, y) (metres) with the gripper closing direction set by yaw
    (radians), lift it to the transit height and put it back down at the same place, then lift away.
    Re-measures the object (centre, C opening, neighbours) with the wrist RGB-D from directly above it.
    Returns {"grasped": bool, "x", "y", "yaw", "fingers_closed", "fingers_lifted", "clear"}."""
    f = robot.now()
    cx, cy = float(x), float(y)
    yaw_c = _choose_yaw(float(yaw), float(f.tcp[5]))
    clear = None
    off = _cam_offset(f)
    # rotate the measured offset to the commanded yaw
    a = yaw_c - float(f.tcp[5])
    off = [off[0] * math.cos(a) - off[1] * math.sin(a), off[0] * math.sin(a) + off[1] * math.cos(a)]
    f, _ = _move(robot, cx - off[0], cy - off[1], HOVER_Z, yaw_c, 1.0, tol=0.005)
    pts = _obj_points(f, "wrist")
    geo = _geometry(pts, [cx, cy])
    if geo is not None and math.hypot(geo["c"][0] - cx, geo["c"][1] - cy) < 0.025:
        cx, cy = geo["c"]
        yaw_g, clear = _choose_grasp_yaw(pts, [cx, cy], geo["yaw"])
        yaw_c = _choose_yaw(yaw_g, float(f.tcp[5]))
    f, _ = _move(robot, cx, cy, HOVER_Z, yaw_c, 1.0, tol=0.005)
    f, _ = _move(robot, cx, cy, 0.06, yaw_c, 1.0)
    f, _ = _move(robot, cx, cy, GRASP_Z, yaw_c, 1.0, tol=0.003)
    f = _grip(robot, -1.0, 18)
    fw = _fingers(f)
    if fw is not None and fw < 0.004:
        f = _grip(robot, 1.0, 10)
        f, _ = _move(robot, cx, cy, HOVER_Z, yaw_c, 1.0, tol=0.01, settle=10)
        return {"grasped": False, "x": cx, "y": cy, "yaw": yaw_c, "fingers_closed": fw, "clear": clear}
    f, _ = _move(robot, cx, cy, HOVER_Z, yaw_c, -1.0, tol=0.01, settle=10)
    fw2 = _fingers(f)
    grasped = fw2 is None or fw2 > 0.004
    f, _ = _move(robot, cx, cy, 0.06, yaw_c, -1.0, tol=0.01, settle=5)
    f, _ = _move(robot, cx, cy, PLACE_Z, yaw_c, -1.0, tol=0.003, settle=20)
    f = _grip(robot, 1.0, 12)
    f, _ = _move(robot, cx, cy, HOVER_Z, yaw_c, 1.0, tol=0.01, settle=10)
    return {"grasped": bool(grasped), "x": cx, "y": cy, "yaw": yaw_c, "fingers_closed": fw,
            "fingers_lifted": fw2, "clear": clear}


def act_press_button(robot, x, y):
    """Close the gripper, move above the button at world (x, y), press down onto it and lift."""
    bx, by = float(x), float(y)
    f, _ = _move(robot, bx, by, HOVER_Z, 0.0, -1.0, tol=0.006)
    f, _ = _move(robot, bx, by, 0.06, 0.0, -1.0, tol=0.006)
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
