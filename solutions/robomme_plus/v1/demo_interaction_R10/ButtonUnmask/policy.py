"""ButtonUnmask (RoboMME-Plus) policy.

Strategy: keep the arm at its high start pose while cubes appear and containers drop
(two waves in the demos), tracking every saturated-colour cube instance with the
top-down wrist camera and the front camera; then press the button; then lift the
container(s) covering the goal cube(s) in goal order, putting each one back except the
last. Containers are localised from wrist depth (top face at z~0.073) at a hover pose.
"""

COLORS = ("red", "green", "blue", "yellow", "orange", "purple")
CUBE_TOP_LO = 0.021        # cube top face z~0.033; button base top z~0.016 (button area also excluded)
CUBE_TOP_HI = 0.050
BIN_TOP_LO = 0.064         # container top face z~0.073 (wrist depth)
BIN_TOP_HI = 0.095
GRASP_DX = -0.0062         # expert grasp TCP is ~6 mm -x of the wrist-measured container top centre
PRESS_DX = -0.005          # expert press TCP is ~5 mm -x of the wrist-measured button base centre
GRASP_Z = 0.063
RELEASE_Z = 0.071
HOVER_Z = 0.20
PRESS_HOVER_Z = 0.15
PRESS_Z = 0.006
WATCH_POSE = [-0.06, 0.0, 0.52, 0.0]
DEFAULT_BUTTON = [-0.18, 0.0]
OBS_Z = 0.30              # observation hover above the button (wrist footprint ~+-0.33 m)
WAVE1_FRAMES = 6          # frames of first-wave cubes to see before leaving the start pose
WAVE2_FRAMES = 2          # frames of second-wave cubes to see before pressing
LEAVE_STEP = 30           # leave the start pose by this native step at the latest
PRESS_STEP = 58           # start the press descent by this step at the latest (R001: fail at step 89 when unpressed; expert contact 78-88)
GAP_FRAMES = 3
WATCH3_POSE = [-0.06, 0.0, 0.45]   # high pose after the press (R002: a third wave appears ~step 99-131)
END_CLEAR = 25            # no cube visible for this many frames => no further waves (inter-wave gaps ~11-12)
END_MIN_STEP = 100
END_MAX_STEP = 300
MATCH_R = 0.03
FRONT_DX = -0.004          # front-camera cube top-face centroids sit ~4-5 mm +x of the wrist/expert estimate


def _cloud(depth, K, E):
    """Back-project an aligned optical-axis depth image (mm) to world XYZ (H,W,3) plus validity."""
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth.astype(float) / 1000.0
    K = np.asarray(K, dtype=float)
    x = (u + 0.5 - K[0][2]) / K[0][0] * z
    y = (v + 0.5 - K[1][2]) / K[1][1] * z
    pc = np.stack([x, y, z], -1)
    E = np.asarray(E, dtype=float)
    pw = (pc - E[:, 3]) @ E[:, :3]
    return pw, z > 0


def _cam(frame, name):
    rgb = getattr(frame, name + "_rgb", None)
    depth = getattr(frame, name + "_depth", None)
    K = getattr(frame, name + "_K", None)
    E = getattr(frame, name + "_extrinsic", None)
    if rgb is None or depth is None or K is None or E is None:
        return None
    P, ok = _cloud(np.asarray(depth), K, E)
    return np.asarray(rgb), P, ok


def _color_labels(rgb):
    """Per-pixel colour class index into COLORS (or -1) from hue/saturation/value."""
    c = rgb.astype(float)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    mx = c.max(2)
    mn = c.min(2)
    d = mx - mn
    sat = d / np.maximum(mx, 1.0)
    val = mx / 255.0
    dd = np.maximum(d, 1e-6)
    h = np.where(mx == r, ((g - b) / dd) % 6.0,
                 np.where(mx == g, (b - r) / dd + 2.0, (r - g) / dd + 4.0)) * 60.0
    ok = (sat > 0.5) & (val > 0.18) & (d > 40)
    lab = np.full(rgb.shape[:2], -1, dtype=int)
    lab[ok & ((h < 14) | (h > 340))] = 0
    lab[ok & (h > 85) & (h < 165)] = 1
    lab[ok & (h > 205) & (h < 255)] = 2
    lab[ok & (h > 48) & (h < 72)] = 3
    lab[ok & (h > 20) & (h < 45)] = 4
    lab[ok & (h > 262) & (h < 320)] = 5
    return lab


def _clusters(pts, radius=0.02, min_pts=4):
    """Greedy mean-shift clustering of world XY points; returns list of (xy, n)."""
    out = []
    pts = np.asarray(pts, dtype=float)
    guard = 0
    while len(pts) >= min_pts and guard < 20:
        guard += 1
        c = np.median(pts, 0)
        for _ in range(6):
            sel = np.linalg.norm(pts - c, axis=1) < radius
            if not sel.any():
                break
            c = pts[sel].mean(0)
        sel = np.linalg.norm(pts - c, axis=1) < radius * 1.3
        if int(sel.sum()) >= min_pts:
            out.append(([float(c[0]), float(c[1])], int(sel.sum())))
        if not sel.any():
            break
        pts = pts[~sel]
    return out


def _detect_cubes(frame):
    """Visible cube top faces: list of (colour, [x, y], npix, source)."""
    found = []
    tcp = np.asarray(frame.tcp, dtype=float)
    for name in ("wrist", "front"):
        if name == "wrist" and float(tcp[2]) < 0.2:
            continue
        cam = _cam(frame, name)
        if cam is None:
            continue
        rgb, P, ok = cam
        lab = _color_labels(rgb)
        zt = P[..., 2]
        base = ok & (zt > CUBE_TOP_LO) & (zt < CUBE_TOP_HI) & (np.abs(P[..., 1]) < 0.45) \
            & (P[..., 0] > -0.45) & (P[..., 0] < 0.35)
        H, W = zt.shape
        band = np.zeros((H, W), dtype=bool)
        band[:5, :] = True
        band[-5:, :] = True
        band[:, :5] = True
        band[:, -5:] = True
        for ci, cname in enumerate(COLORS):
            m = base & (lab == ci)
            if int(m.sum()) < 4:
                continue
            q = P[m]
            qb = P[m & band][:, :2]
            for xy, n in _clusters(q[:, :2], 0.02, 4 if name == "wrist" else 8):
                if len(qb) and float(np.min(np.linalg.norm(qb - np.array(xy), axis=1))) < 0.03:
                    continue  # cut by the image border: centroid would be biased
                # centroid of the top face only (side faces bias oblique views)
                near = np.linalg.norm(q[:, :2] - np.array(xy), axis=1) < 0.026
                qq = q[near]
                if len(qq) >= 3:
                    ztop = float(np.percentile(qq[:, 2], 90))
                    top = qq[qq[:, 2] > ztop - 0.004]
                    if len(top) >= 3:
                        xy = [float(top[:, 0].mean()), float(top[:, 1].mean())]
                if name == "front":
                    xy = [xy[0] + FRONT_DX, xy[1]]
                found.append((cname, xy, n, name))
    return found


def _detect_button(frame):
    """World XY of the button base (flat top z~0.016) from the wrist view if high, else front."""
    tcp = np.asarray(frame.tcp, dtype=float)
    for name in ("wrist", "front"):
        if name == "wrist" and float(tcp[2]) < 0.3:
            continue
        cam = _cam(frame, name)
        if cam is None:
            continue
        rgb, P, ok = cam
        zt = P[..., 2]
        m = ok & (zt > 0.010) & (zt < 0.022) & (P[..., 0] > -0.36) & (P[..., 0] < -0.04) \
            & (np.abs(P[..., 1]) < 0.2)
        if int(m.sum()) < 20:
            continue
        pts = P[m][:, :2]
        c = np.median(pts, 0)
        for _ in range(8):
            sel = np.linalg.norm(pts - c, axis=1) < 0.05
            if int(sel.sum()) < 20:
                break
            c = pts[sel].mean(0)
        if int((np.linalg.norm(pts - c, axis=1) < 0.05).sum()) < 20:
            continue
        return [float(c[0]), float(c[1])], name
    return None, None


def _update_tracks(mem, frame):
    """Merge one frame's cube detections into memory tracks; returns number detected."""
    dets = _detect_cubes(frame)
    cols = mem["cube_colors"]
    xys = mem["cube_xy"]
    votes = mem["cube_votes"]
    fidx = int(mem["frames_seen"])
    used = {"wrist": set(), "front": set()}
    for cname, xy, n, src in dets:
        w = 1.0 if src == "wrist" else 0.6
        best = None
        for k in range(len(cols)):
            if cols[k] != cname or k in used[src]:
                continue
            dist = math.hypot(xys[k][0] - xy[0], xys[k][1] - xy[1])
            if dist < MATCH_R and (best is None or dist < best[0]):
                best = (dist, k)
        if best is None:
            cols.append(cname)
            xys.append([xy[0], xy[1], fidx])
            votes.append(w)
            used[src].add(len(cols) - 1)
        else:
            k = best[1]
            a = 0.35 * w
            xys[k] = [xys[k][0] * (1 - a) + xy[0] * a, xys[k][1] * (1 - a) + xy[1] * a, fidx]
            votes[k] = votes[k] + w
            used[src].add(k)
    return len(dets)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _move(robot, target, grip, step=0.012, rstep=0.06, settle=30, tol=0.004):
    """Interpolate the TCP to target [x,y,z,yaw] with roll=pi, pitch=0, then settle."""
    f = robot.now()
    cur = np.array(f.tcp[:3], dtype=float)
    yaw0 = float(f.tcp[5])
    tgt = np.array(target[:3], dtype=float)
    dyaw = _wrap(float(target[3]) - yaw0)
    n = int(max(1, math.ceil(max(np.linalg.norm(tgt - cur) / step, abs(dyaw) / rstep))))
    for i in range(1, n + 1):
        s = i / n
        p = cur + (tgt - cur) * s
        robot.step(p[0], p[1], p[2], math.pi, 0.0, yaw0 + dyaw * s, grip)
    for _ in range(settle):
        f = robot.now()
        err = np.linalg.norm(np.array(f.tcp[:3], dtype=float) - tgt)
        if err < tol and abs(_wrap(float(f.tcp[5]) - float(target[3]))) < 0.03:
            break
        robot.step(tgt[0], tgt[1], tgt[2], math.pi, 0.0, yaw0 + dyaw, grip)
    return robot.now()


def _hold(robot, grip, n):
    f = robot.now()
    t = f.tcp
    for _ in range(n):
        robot.step(t[0], t[1], t[2], math.pi, 0.0, t[5], grip)
    return robot.now()


def _parse_goal(goal):
    """Ordered pick specs from the instruction: 'red' (one container) or 'all:red'."""
    g = (goal or "").lower().replace(",", " ").replace(".", " ")
    out = []
    parts = g.split("hiding")
    for idx in range(1, len(parts)):
        seg = parts[idx]
        before = parts[idx - 1]
        best = None
        for c in COLORS:
            j = seg.find(c)
            if j >= 0 and (best is None or j < best[0]):
                best = (j, c)
        if best is None:
            continue
        tail = seg[best[0] + len(best[1]):].strip()
        words = before.split()[-3:]
        plural = tail.startswith("cubes") or ("all" in words)
        out.append(("all:" if plural else "") + best[1])
    if not out:
        idx = sorted((g.find(c), c) for c in COLORS if g.find(c) >= 0)
        out = [c for _, c in idx]
    return out


def _build_plan(mem):
    """Expand goal specs into an ordered list of remembered cube positions."""
    cols = mem["cube_colors"]
    xys = mem["cube_xy"]
    votes = mem["cube_votes"]
    good = []
    for k in range(len(cols)):
        if votes[k] < 2.0:
            continue
        if mem.get("button") is not None and math.hypot(xys[k][0] - mem["button"][0],
                                                       xys[k][1] - mem["button"][1]) < 0.04:
            continue  # nothing can sit on the button; navy button bases look blue
        rival = False
        for j in range(len(cols)):
            if j != k and cols[j] != cols[k] and votes[j] >= 3.0 * votes[k] and \
                    math.hypot(xys[k][0] - xys[j][0], xys[k][1] - xys[j][1]) < 0.025:
                rival = True  # weak track at a strongly-seen cube of another colour
        dup = False
        for j in good:
            if cols[j] == cols[k] and math.hypot(xys[k][0] - xys[j][0], xys[k][1] - xys[j][1]) < 0.035:
                dup = True  # same cube tracked twice (distinct containers are >= 0.039 apart)
                if votes[k] > votes[j]:
                    good.remove(j)
                    dup = False
                break
        if not rival and not dup:
            good.append(k)
    used = set()
    plan_xy, plan_col = [], []
    notes = []
    prev = None
    for spec in mem["goal_spec"]:
        allc = spec.startswith("all:")
        c = spec[4:] if allc else spec
        cand = [k for k in good if cols[k] == c and k not in used]
        if not cand:
            notes.append("no " + c + " seen")
            continue
        if allc:
            rest = list(cand)
            while rest:
                if prev is None:
                    rest.sort(key=lambda k: -votes[k])
                else:
                    rest.sort(key=lambda k: math.hypot(xys[k][0] - prev[0], xys[k][1] - prev[1]))
                k = rest.pop(0)
                used.add(k)
                plan_xy.append([xys[k][0], xys[k][1]])
                plan_col.append(c)
                prev = xys[k]
        else:
            cand.sort(key=lambda k: -votes[k])
            k = cand[0]
            used.add(k)
            plan_xy.append([xys[k][0], xys[k][1]])
            plan_col.append(c)
            prev = xys[k]
    return plan_xy, plan_col, "; ".join(notes)


def _label_components(mask):
    """4-connected component labels (0 = background) by iterative min-propagation."""
    H, W = mask.shape
    big = H * W + 1
    lab = np.where(mask, np.arange(H * W).reshape(H, W) + 1, big)
    for _ in range(400):
        p = np.pad(lab, 1, constant_values=big)
        nb = np.minimum(np.minimum(p[:-2, 1:-1], p[2:, 1:-1]), np.minimum(p[1:-1, :-2], p[1:-1, 2:]))
        new = np.where(mask, np.minimum(lab, nb), big)
        if np.array_equal(new, lab):
            break
        lab = new
    return np.where(mask, lab, 0)


def _rect_angle(xy):
    """Yaw (rad, in [-pi/4, pi/4)) of the minimum-area square fitting the points."""
    c = xy.mean(0)
    best = None
    for deg in range(0, 90):
        a = math.radians(deg)
        ca, sa = math.cos(a), math.sin(a)
        p0 = (xy[:, 0] - c[0]) * ca + (xy[:, 1] - c[1]) * sa
        p1 = -(xy[:, 0] - c[0]) * sa + (xy[:, 1] - c[1]) * ca
        e0 = np.percentile(p0, 98) - np.percentile(p0, 2)
        e1 = np.percentile(p1, 98) - np.percentile(p1, 2)
        if best is None or e0 * e1 < best[0]:
            best = (e0 * e1, a, e0, e1)
    a = best[1]
    if a >= math.pi / 4:
        a -= math.pi / 2
    return a, float(best[2]), float(best[3])


def _bin_wrist(frame, guess, max_dist=0.04):
    """Container top-face centre/yaw near guess from the wrist depth; None if not found."""
    cam = _cam(frame, "wrist")
    if cam is None:
        return None
    rgb, P, ok = cam
    zt = P[..., 2]
    gx, gy = float(guess[0]), float(guess[1])
    near = np.hypot(P[..., 0] - gx, P[..., 1] - gy) < 0.09
    m = ok & (zt > BIN_TOP_LO) & (zt < BIN_TOP_HI) & near
    if int(m.sum()) < 60:
        return None
    lab = _label_components(m)
    ids = np.unique(lab[lab > 0])
    best = None
    for i in ids:
        q = P[lab == i]
        if len(q) < 60:
            continue
        c = q[:, :2].mean(0)
        dist = math.hypot(c[0] - gx, c[1] - gy)
        if best is None or dist < best[0]:
            best = (dist, q[:, :2])
    if best is None or best[0] > max_dist:
        return None
    pts = best[1]
    c = pts.mean(0)
    ext = pts.max(0) - pts.min(0)
    if max(ext) > 0.062:
        # merged with a neighbour: mean-shift around the point nearest the guess
        c = np.array([gx, gy])
        for r in (0.035, 0.028, 0.024, 0.024):
            sel = np.linalg.norm(pts - c, axis=1) < r
            if int(sel.sum()) < 30:
                break
            c = pts[sel].mean(0)
        pts = pts[np.linalg.norm(pts - c, axis=1) < 0.026]
        if len(pts) < 30:
            return None
    a, e0, e1 = _rect_angle(pts)
    return [float(c[0]), float(c[1])], a, int(len(pts)), [e0, e1]


def act_watch(robot, steps=6, x=None, y=None, z=None, grip=1.0):
    """Go to (x,y,z) (default: high start pose, wide top-down wrist view) at yaw 0 and hold
    there for `steps` steps with the given gripper command (+1 open, -1 closed)."""
    tx = WATCH_POSE[0] if x is None else float(x)
    ty = WATCH_POSE[1] if y is None else float(y)
    tz = WATCH_POSE[2] if z is None else float(z)
    f = robot.now()
    t = np.asarray(f.tcp, dtype=float)
    if np.linalg.norm(t[:3] - np.array([tx, ty, tz])) > 0.01:
        _move(robot, [tx, ty, tz, 0.0], float(grip), step=0.02, settle=0)
    for _ in range(int(steps)):
        robot.step(tx, ty, tz, math.pi, 0.0, 0.0, float(grip))
    f = robot.now()
    return {"watched": int(steps), "tcp": [float(v) for v in f.tcp[:3]], "step": int(f.step)}


def act_press_button(robot, x, y):
    """Close the gripper above the button base centre (x,y), descend quickly then push down
    until blocked, then rise to the hover height (gripper opens)."""
    px, py = float(x) + PRESS_DX, float(y)
    yaw = 0.0
    f = robot.now()
    t = np.asarray(f.tcp, dtype=float)
    if math.hypot(t[0] - px, t[1] - py) > 0.01 or float(np.sum(f.fingers)) > 0.01:
        _move(robot, [px, py, max(float(t[2]), 0.12), yaw], -1.0, step=0.02, settle=2)
        _hold(robot, -1.0, 5)
    _move(robot, [px, py, 0.06, yaw], -1.0, step=0.02, settle=0)
    # continue from the commanded height (measured TCP lags ~2-3 steps; R005 contact at step 80)
    z = min(float(robot.now().tcp[2]), 0.066)
    last_z = z
    stall = 0
    start = int(robot.now().step)
    for _ in range(60):
        z = max(PRESS_Z, z - 0.008)
        f = robot.step(px, py, z, math.pi, 0.0, yaw, -1.0)
        tz = float(f.tcp[2])
        if tz < 0.04 and abs(tz - last_z) < 0.001:
            stall += 1
        else:
            stall = 0
        last_z = tz
        if stall >= 3 or z <= PRESS_Z:
            break
    for _ in range(40):
        f = robot.step(px, py, PRESS_Z, math.pi, 0.0, yaw, -1.0)
        if float(f.tcp[2]) < 0.04:
            break
    for _ in range(4):
        robot.step(px, py, PRESS_Z, math.pi, 0.0, yaw, -1.0)
    f = robot.now()
    bottom = float(f.tcp[2])
    bottom_step = int(f.step)
    _move(robot, [px, py, PRESS_HOVER_Z, yaw], -1.0, step=0.015, settle=2)
    _hold(robot, 1.0, 5)
    return {"pressed": True, "bottom_z": bottom, "bottom_step": bottom_step, "descent_start": start}


def act_pick_container(robot, x, y, put_back=False):
    """Lift the container covering world point (x,y): hover, localise its top face with the
    wrist depth, descend, grasp and lift. put_back=True lowers it again and releases."""
    guess = [float(x), float(y)]
    f = robot.now()
    yaw = float(f.tcp[5])
    yaw = ((yaw + math.pi / 4) % (math.pi / 2)) - math.pi / 4
    _move(robot, [guess[0] + GRASP_DX, guess[1], HOVER_Z, yaw], 1.0, step=0.018, settle=12)
    xy, src, npts, ext = list(guess), "guess", 0, None
    for it in range(3):
        _hold(robot, 1.0, 2)
        w = _bin_wrist(robot.now(), xy if it else guess, 0.04)
        if w is None:
            break
        if math.hypot(w[0][0] - guess[0], w[0][1] - guess[1]) > 0.045:
            break
        moved = math.hypot(w[0][0] - xy[0], w[0][1] - xy[1])
        xy, yaw, npts, ext = w[0], w[1], w[2], w[3]
        src = "wrist"
        _move(robot, [xy[0] + GRASP_DX, xy[1], HOVER_Z, yaw], 1.0, step=0.012, settle=8)
        if moved < 0.003:
            break
    gx, gy = xy[0] + GRASP_DX, xy[1]
    _move(robot, [gx, gy, GRASP_Z + 0.04, yaw], 1.0, step=0.016, settle=3)
    _move(robot, [gx, gy, GRASP_Z, yaw], 1.0, step=0.006, settle=15, tol=0.003)
    f = _hold(robot, -1.0, 14)
    width = float(np.sum(f.fingers))
    _move(robot, [gx, gy, HOVER_Z, yaw], -1.0, step=0.01, settle=10)
    f = robot.now()
    width2 = float(np.sum(f.fingers))
    held = width > 0.01 and width2 > 0.01
    if put_back and held:
        _move(robot, [gx, gy, RELEASE_Z, yaw], -1.0, step=0.01, settle=10)
        _hold(robot, 1.0, 10)
        _move(robot, [gx, gy, PRESS_HOVER_Z + 0.03, yaw], 1.0, step=0.012, settle=5)
    elif not held:
        _hold(robot, 1.0, 8)
        _move(robot, [gx, gy, HOVER_Z, yaw], 1.0, step=0.012, settle=5)
    return {"held": bool(held), "finger_width": width2, "xy": xy, "yaw": yaw,
            "source": src, "npts": npts, "extent": ext}


def act_hold(robot, steps=20):
    """Hold the gripper state; if holding a container keep it lifted at the hover height."""
    f = robot.now()
    t = np.asarray(f.tcp, dtype=float)
    grip = -1.0 if float(np.sum(f.fingers)) > 0.01 else 1.0
    z = max(float(t[2]), HOVER_Z) if grip < 0 else float(t[2])
    for _ in range(int(steps)):
        robot.step(t[0], t[1], z, math.pi, 0.0, t[5], grip)
    return {"held_pose": True, "grip": grip, "z": float(robot.now().tcp[2])}


FIELDS = ("stage", "goal_spec", "cube_colors", "cube_xy", "cube_votes", "frames_seen",
          "clear_run", "wave", "wave_frames", "button", "plan_xy", "plan_colors",
          "next_index", "retries", "notes")


def _last_held(last):
    if isinstance(last, dict):
        return bool(last.get("held")) if "held" in last else None
    s = str(last) if last is not None else ""
    if '"held": true' in s or "'held': True" in s:
        return True
    if '"held": false' in s or "'held': False" in s:
        return False
    return None


def _observe(mem, frames):
    """Track cubes in every frame; maintain wave counters (cubes visible / gap / visible)."""
    for fr in frames:
        if mem["button"] is None:
            b, src = _detect_button(fr)
            if b is not None:
                mem["button"] = b
        n = _update_tracks(mem, fr)
        mem["frames_seen"] = int(mem["frames_seen"]) + 1
        if n > 0:
            if int(mem["wave"]) == 0 or int(mem["clear_run"]) >= GAP_FRAMES:
                mem["wave"] = int(mem["wave"]) + 1
                mem["wave_frames"] = 0
            mem["wave_frames"] = int(mem["wave_frames"]) + 1
            mem["clear_run"] = 0
        else:
            mem["clear_run"] = int(mem["clear_run"]) + 1


def perceive_decide(obs, goal, memory, last):
    """(1) watch the first cube wave from the high start pose; (2) hover high above the
    button (closed gripper) watching the second wave; (3) press the button before the
    deadline; (4) pick each goal container in order (put back all but the last), retrying
    a missed grasp up to 2 times; then hold."""
    mem = {k: memory.get(k) for k in FIELDS}
    if mem["stage"] is None:
        mem["stage"] = "watch1"
        mem["goal_spec"] = _parse_goal(goal)
        mem["cube_colors"], mem["cube_xy"], mem["cube_votes"] = [], [], []
        mem["frames_seen"], mem["clear_run"], mem["wave"], mem["wave_frames"] = 0, 0, 0, 0
        mem["plan_xy"], mem["plan_colors"] = [], []
        mem["next_index"], mem["retries"] = 0, 0
        phases = sorted(set(str(fr.phase) for fr in obs.frames))
        mem["notes"] = "first obs frames=%d phases=%s" % (len(obs.frames), ",".join(phases))
    step = int(obs.current.step)
    stage = mem["stage"]
    if stage in ("watch1", "watch2", "press", "watch3"):
        _observe(mem, obs.frames)
    bx, by = mem["button"] if mem["button"] is not None else DEFAULT_BUTTON
    if stage == "watch1":
        if (int(mem["wave"]) >= 1 and int(mem["wave_frames"]) >= WAVE1_FRAMES) or step >= LEAVE_STEP:
            mem["stage"] = "watch2"
            stage = "watch2"
        else:
            return {"memory": mem, "act": {"tool": "act_watch", "args": {"steps": 4}}}
    if stage == "watch2":
        w2 = int(mem["wave"]) >= 2 and int(mem["wave_frames"]) >= WAVE2_FRAMES
        if not (w2 or step >= PRESS_STEP):
            n = 6 if step < PRESS_STEP - 8 else 2
            return {"memory": mem, "act": {"tool": "act_watch", "args": {
                "steps": n, "x": bx + PRESS_DX, "y": by, "z": OBS_Z, "grip": -1.0}}}
        mem["stage"] = "press"
        mem["notes"] = str(mem["notes"]) + " | press at step %d wave %d" % (step, int(mem["wave"]))
        return {"memory": mem, "act": {"tool": "act_press_button", "args": {"x": bx, "y": by}}}
    if stage == "press":
        mem["stage"] = "watch3"
        stage = "watch3"
    if stage == "watch3":
        if not ((step >= END_MIN_STEP and int(mem["clear_run"]) >= END_CLEAR) or step >= END_MAX_STEP):
            return {"memory": mem, "act": {"tool": "act_watch", "args": {
                "steps": 6, "x": WATCH3_POSE[0], "y": WATCH3_POSE[1], "z": WATCH3_POSE[2], "grip": 1.0}}}
        mem["notes"] = str(mem["notes"]) + " | watch end step %d waves %d" % (step, int(mem["wave"]))
        plan_xy, plan_col, note = _build_plan(mem)
        mem["plan_xy"], mem["plan_colors"] = plan_xy, plan_col
        mem["notes"] = str(mem["notes"]) + " | plan " + ",".join(plan_col) + (" | " + note if note else "")
        mem["stage"] = "pick"
        mem["next_index"], mem["retries"] = 0, 0
        last = None
    plan = mem["plan_xy"] or []
    i = int(mem["next_index"] or 0)
    if mem["stage"] == "done":
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 20}}}
    h = _last_held(last)
    if h is True:
        i += 1
        mem["retries"] = 0
    elif h is False:
        mem["retries"] = int(mem["retries"] or 0) + 1
        if mem["retries"] > 2:
            i += 1
            mem["retries"] = 0
    mem["next_index"] = i
    if i >= len(plan):
        mem["stage"] = "done"
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 20}}}
    pos = plan[i]
    put_back = i < len(plan) - 1
    return {"memory": mem, "act": {"tool": "act_pick_container",
                                   "args": {"x": float(pos[0]), "y": float(pos[1]),
                                            "put_back": bool(put_back)}}}
