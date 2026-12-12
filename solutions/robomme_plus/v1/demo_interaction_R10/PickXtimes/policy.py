"""PickXtimes (RoboMME-Plus) policy.

Pick the goal-coloured cube and place it on the purple/white target N times, then press the button.
Plus variant: the target may be static (easy) or travel along a closed loop (medium/hard); it stops while
the cube rests on it and resumes when the cube is lifted. Perception: front + wrist RGB-D back-projected
to world coordinates. Placement on a moving target is an ambush: carry the cube to a point of the target's
previously observed path, hold it just above the table and release when the live-tracked target arrives.
"""

XOFF = -0.005          # TCP x minus perceived cube-top x at expert grasps (wrist camera, demos 0-2: 0.005 +- 0.001)
YOFF = 0.0
CARRY_Z = 0.10         # carrying / hover height of TCP
GRASP_Z = 0.019        # expert grasp TCP height (demos 0-2)
RELEASE_Z = 0.038      # expert released 0.032-0.047 above table
PRESS_Z_MIN = 0.004
HOME = (-0.06, 0.0, 0.52)
TARGET_R = 0.038       # outer radius of the target disc (front-camera extent 0.076 m, demo 0)
VR = 0.0085            # usable TCP speed m/step for ETA planning
COUNT_WORDS = {"once": 1, "one": 1, "twice": 2, "two": 2, "three": 3, "thrice": 3, "four": 4, "five": 5,
               "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
COLORS = ("red", "green", "blue", "yellow")
TRACK_MAX = 260
MEM_KEYS = ["stage", "placed", "fails", "n_required", "color", "target", "button", "cube", "grasp_yaw",
            "clock", "track", "presses", "mode"]


def _parse_goal(goal):
    g = str(goal).lower().replace(",", " ").replace(".", " ")
    color = "green"
    best = None
    for c in COLORS:
        k = g.find(c + " cube")
        if k < 0:
            k = g.find(c)
        if k >= 0 and (best is None or k < best):
            best, color = k, c
    n = 1
    words = g.split()
    for i, w in enumerate(words):
        if w == "times" and i > 0:
            p = words[i - 1]
            if p.isdigit():
                n = int(p)
            elif p in COUNT_WORDS:
                n = COUNT_WORDS[p]
        if w in ("once", "twice", "thrice"):
            n = COUNT_WORDS[w]
    return color, max(1, n)


def _backproject(frame, cam, mask):
    depth = getattr(frame, cam + "_depth", None)
    if depth is None:
        return np.zeros((0, 3))
    K = np.asarray(getattr(frame, cam + "_K"), dtype=float)
    E = np.asarray(getattr(frame, cam + "_extrinsic"), dtype=float)
    v, u = np.nonzero(mask)
    if len(v) == 0:
        return np.zeros((0, 3))
    d = np.asarray(depth)[v, u].astype(float) / 1000.0
    ok = d > 0
    u, v, d = u[ok], v[ok], d[ok]
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * d
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * d
    P = np.stack([x, y, d], 1)
    return (P - E[:, 3]) @ E[:, :3]


def _color_mask(rgb, name):
    rgb = np.asarray(rgb)
    r = rgb[..., 0].astype(int)
    g = rgb[..., 1].astype(int)
    b = rgb[..., 2].astype(int)
    if name == "red":
        return (r > 90) & (g * 4 < r) & (b * 4 < r)
    if name == "green":
        return (g > 90) & (r * 4 < g) & (b * 4 < g)
    if name == "blue":
        return (b > 90) & (r * 4 < b) & (g * 4 < b)
    if name == "yellow":
        return (r > 100) & (g > 100) & (np.abs(r - g) * 5 < r) & (b * 4 < g)
    if name == "target":
        return (b > 110) & (r * 100 > b * 55) & (g * 100 < r * 65) & (g * 100 < b * 60)
    return (np.abs(r - g) < 10) & (np.abs(g - b) < 10) & (r > 100)


def _largest_cluster(P, rad, near=None):
    best = None
    rem = P
    for _ in range(6):
        if len(rem) == 0:
            break
        c = rem[0, :2]
        for _ in range(6):
            sel = np.linalg.norm(rem[:, :2] - c, axis=1) < rad
            c = rem[sel, :2].mean(0)
        sel = np.linalg.norm(rem[:, :2] - c, axis=1) < rad
        if near is not None:
            score = -float(np.linalg.norm(c - np.asarray(near[:2], dtype=float))) + 0.0002 * float(sel.sum())
        else:
            score = float(sel.sum())
        if best is None or score > best[0]:
            best = (score, rem[sel])
        rem = rem[~sel]
    return None if best is None else best[1]


def _wrap90(a):
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def _yaw_square(xy):
    xy = xy - xy.mean(0)
    best = None
    for a in np.arange(0.0, 90.0, 1.0):
        th = math.radians(a)
        c, s = math.cos(th), math.sin(th)
        q = xy @ np.array([[c, -s], [s, c]])
        ar = float(np.ptp(q[:, 0]) * np.ptp(q[:, 1]))
        if best is None or ar < best[0]:
            best = (ar, th)
    return _wrap90(best[1])


def _in_ws(P):
    return (P[:, 0] > -0.45) & (P[:, 0] < 0.25) & (np.abs(P[:, 1]) < 0.45)


def _detect_cube(frame, color, near=None, exclude_tcp=False):
    """Top-centre [x, y, z] and yaw of the goal-colour cube (wrist camera first, then front)."""
    tcp = np.asarray(frame.tcp, dtype=float)
    for cam in ("wrist", "front"):
        rgb = getattr(frame, cam + "_rgb", None)
        if rgb is None:
            continue
        P = _backproject(frame, cam, _color_mask(rgb, color))
        if len(P) == 0:
            continue
        P = P[(P[:, 2] > 0.005) & (P[:, 2] < 0.07) & _in_ws(P)]
        if exclude_tcp and len(P):
            P = P[np.linalg.norm(P[:, :2] - tcp[:2], axis=1) > 0.05]
        if near is not None and len(P):
            P = P[np.linalg.norm(P[:, :2] - np.asarray(near[:2], dtype=float), axis=1) < 0.10]
        if len(P) < 15:
            continue
        C = _largest_cluster(P, 0.035, near)
        if C is None or len(C) < 15:
            continue
        top = C[C[:, 2] > C[:, 2].max() - 0.006]
        if len(top) < 8:
            continue
        if C[:, 2].max() > 0.055:
            continue  # cube still in the gripper / lifted
        return [float(top[:, 0].mean()), float(top[:, 1].mean()), float(C[:, 2].max())], float(_yaw_square(top[:, :2]))
    return None, None


def _detect_target_full(frame, near=None):
    """World [x, y] centre of the target disc from the union of front and wrist pixels (or None), pixel count
    and the smaller bbox extent (about 0.076 m when the whole disc is visible; smaller when occluded)."""
    pts = []
    for cam in ("front", "wrist"):
        rgb = getattr(frame, cam + "_rgb", None)
        if rgb is None:
            continue
        P = _backproject(frame, cam, _color_mask(rgb, "target"))
        if len(P):
            P = P[(P[:, 2] > -0.01) & (P[:, 2] < 0.025) & _in_ws(P)]
            if len(P):
                pts.append(P)
    if not pts:
        return None, 0, 0.0
    P = np.concatenate(pts, 0)
    if len(P) < 12:
        return None, len(P), 0.0
    C = _largest_cluster(P, 0.06, near)
    if C is None or len(C) < 12:
        return None, 0 if C is None else len(C), 0.0
    lo = C[:, :2].min(0)
    hi = C[:, :2].max(0)
    c = (lo + hi) / 2
    return [float(c[0]), float(c[1])], len(C), float(np.min(hi - lo))


def _detect_target(frame, near=None):
    """(centre, pixel count) of the target; see _detect_target_full."""
    c, n, _ = _detect_target_full(frame, near)
    return c, n


def _target_reliable(frame):
    """Target centre only when (almost) the whole disc is visible, else None."""
    c, n, ext = _detect_target_full(frame)
    if c is None or n < 40 or ext < 0.058:
        return None
    return c


def _detect_button(frame):
    """Button centre [x, y] from gray/white pixels 2-6 cm high (the cap top is at ~3.3 cm), away from the gripper;
    only when the TCP is high. A looser low-saturation mask is tried if the strict gray mask finds nothing."""
    tcp = np.asarray(frame.tcp, dtype=float)
    if tcp[2] < 0.09:
        return None
    for loose in (False, True):
        for cam in ("front", "wrist"):
            rgb = getattr(frame, cam + "_rgb", None)
            if rgb is None:
                continue
            if loose:
                a = np.asarray(rgb).astype(int)
                mask = (a.max(-1) - a.min(-1) < 28) & (a.min(-1) > 80)
            else:
                mask = _color_mask(rgb, "gray")
            P = _backproject(frame, cam, mask)
            if len(P) == 0:
                continue
            P = P[(P[:, 2] > 0.02) & (P[:, 2] < 0.06) & _in_ws(P)]
            P = P[np.linalg.norm(P[:, :2] - tcp[:2], axis=1) > 0.09] if len(P) else P
            if len(P) < 30:
                continue
            C = _largest_cluster(P, 0.05)
            if C is None or len(C) < 30:
                continue
            c = (C[:, :2].min(0) + C[:, :2].max(0)) / 2
            return [float(c[0]), float(c[1])]
    return None


def _ang(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _move(robot, x, y, z, yaw, grip, vmax=0.012, tol=0.004, settle=30):
    """Gradual straight-line move of the setpoint, then settle on measured TCP."""
    f = robot.now()
    p = np.asarray(f.tcp[:3], dtype=float).copy()
    cy = float(f.tcp[5])
    goal = np.array([x, y, z], dtype=float)
    for _ in range(400):
        d = goal - p
        n = float(np.linalg.norm(d))
        dy = _ang(yaw - cy)
        if n < 1e-6 and abs(dy) < 1e-4:
            break
        if n > vmax:
            d = d * (vmax / n)
        p = p + d
        cy = cy + max(-0.06, min(0.06, dy))
        robot.step(p[0], p[1], p[2], math.pi, 0.0, cy, grip)
    for _ in range(settle):
        m = np.asarray(robot.now().tcp[:3], dtype=float)
        if np.linalg.norm(m - goal) < tol:
            break
        robot.step(goal[0], goal[1], goal[2], math.pi, 0.0, yaw, grip)
    return robot.now()


def _descend_until(robot, x, y, z_min, yaw, grip, vmax=0.008):
    """Lower the setpoint toward z_min; stop on reaching it or on stall (contact)."""
    z_set = float(robot.now().tcp[2])
    hist = []
    for _ in range(200):
        z_set = max(z_min, z_set - vmax)
        robot.step(x, y, z_set, math.pi, 0.0, yaw, grip)
        mz = float(robot.now().tcp[2])
        hist.append(mz)
        if mz < z_min + 0.003:
            break
        if len(hist) > 6 and hist[-6] - mz < 0.001 and (z_set <= z_min + 1e-6 or z_set < mz - 0.003):
            break
    return float(robot.now().tcp[2])


def _hold(robot, x, y, z, yaw, grip, n):
    for _ in range(n):
        robot.step(x, y, z, math.pi, 0.0, yaw, grip)


def act_pick(robot, x, y, yaw):
    """Pick the cube whose TCP grasp point is (x, y) with gripper yaw (rad): hover, descend, close, lift
    to carry height. Returns finger widths after lifting and whether something is held."""
    f = robot.now()
    if f.tcp[2] < CARRY_Z - 0.02:
        _move(robot, f.tcp[0], f.tcp[1], CARRY_Z, float(f.tcp[5]), 1.0)
    _move(robot, x, y, CARRY_Z, yaw, 1.0, tol=0.005)
    _move(robot, x, y, GRASP_Z + 0.025, yaw, 1.0, vmax=0.010)
    _move(robot, x, y, GRASP_Z, yaw, 1.0, vmax=0.005, tol=0.003, settle=20)
    _hold(robot, x, y, GRASP_Z, yaw, -1.0, 12)
    _move(robot, x, y, CARRY_Z, yaw, -1.0, vmax=0.010, tol=0.008, settle=10)
    fw = [float(v) for v in robot.now().fingers]
    return {"fingers": fw, "holding": bool(sum(fw) > 0.01), "tcp": [float(v) for v in robot.now().tcp]}


def _target_hist_vel(hist):
    """Velocity (m/step) by least squares over the recent (t, x, y) detections."""
    if len(hist) < 3:
        return np.zeros(2)
    H = np.asarray(hist[-6:], dtype=float)
    t = H[:, 0] - H[:, 0].mean()
    if float(np.sum(t * t)) < 1e-9:
        return np.zeros(2)
    vx = float(np.sum(t * (H[:, 1] - H[:, 1].mean())) / np.sum(t * t))
    vy = float(np.sum(t * (H[:, 2] - H[:, 2].mean())) / np.sum(t * t))
    return np.array([vx, vy])


def _release_and_verify(robot, x, y, z, yaw, moving, color):
    """Open the gripper, lift, and judge from the target's motion / cube position whether the cube is on it."""
    _hold(robot, x, y, z, yaw, 1.0, 6)
    n0 = len(robot.frames())
    _move(robot, x, y, CARRY_Z, yaw, 1.0, vmax=0.010, tol=0.008, settle=6)
    _hold(robot, x, y, CARRY_Z, yaw, 1.0, 3)
    fr = robot.frames()[n0:]
    pos = []
    pos_rel = []
    for f in fr[::2]:
        c, npx, ext = _detect_target_full(f)
        if c is not None and npx > 40:
            pos.append(c)
            if ext >= 0.058:
                pos_rel.append(c)
    f = robot.now()
    tgt, _ = _detect_target(f)
    cube, _ = _detect_cube(f, color, near=[x - XOFF, y - YOFF])
    spread = None
    use = pos_rel if len(pos_rel) >= 2 else pos
    if len(use) >= 2:
        P = np.asarray(use)
        spread = float(np.max(np.linalg.norm(P - np.median(P, 0), axis=1)))
    dist = None
    if tgt is not None and cube is not None:
        dist = float(np.linalg.norm(np.asarray(cube[:2]) - np.asarray(tgt)))
    if moving:
        # a still-moving target travels >= 4 cm during the lift; a stopped one jitters < 1 cm
        if spread is not None:
            placed = "yes" if spread < 0.015 else "no"
        elif dist is not None:
            placed = "yes" if dist < 0.035 else "no"
        else:
            placed = "unknown"
    else:
        if dist is not None:
            placed = "yes" if dist < 0.045 else "no"   # R004: cube 3.3 cm off-centre was counted
        else:
            placed = "unknown"
    return {"placed": placed, "tcp": [float(v) for v in f.tcp], "target_after": tgt, "cube_after": cube,
            "cube_target_dist": dist, "target_spread": spread, "n_target_obs": len(pos), "n_reliable": len(pos_rel)}


def act_place(robot, x, y, yaw, color="green", moving=False, seg=None, max_wait=330):
    """Place the held cube on the target. (x, y) is the TCP release point: the target centre (static target)
    or an ambush point on the target's observed path (moving=True). For a moving target the cube is held at
    release height and released when the target, matched to `seg` ([x, y, steps-to-ambush] of its previous pass)
    or seen within 1.4 cm, is about to arrive. Returns release info and target motion after release."""
    _move(robot, x, y, CARRY_Z, yaw, -1.0, tol=0.006, settle=10)
    if not moving:
        _move(robot, x, y, RELEASE_Z, yaw, -1.0, vmax=0.008, tol=0.003, settle=20)
        res = _release_and_verify(robot, x, y, RELEASE_Z, yaw, False, color)
        res.update({"released": True, "waited": 0, "mode": "static"})
        return res
    _move(robot, x, y, RELEASE_Z + 0.006, yaw, -1.0, vmax=0.010, tol=0.005, settle=8)
    arrive = len(robot.frames())
    cx, cy_ = x - XOFF, y - YOFF       # where the cube centre is (perceived frame)
    cube = np.array([cx, cy_])
    S = np.asarray(seg, dtype=float) if seg else np.zeros((0, 3))
    hist = []
    est = None                         # (t, steps until the target reaches the cube) from path matching
    waited = 0
    released = False
    reason = "timeout"
    zc = RELEASE_Z
    t = 0
    lat = 3.0
    while waited < max_wait:
        robot.step(cx + XOFF, cy_ + YOFF, zc, math.pi, 0.0, yaw, -1.0)
        t += 1
        waited += 1
        f = robot.now()
        c = _target_reliable(f)
        if c is not None:
            cc = np.asarray(c)
            d_now = float(np.linalg.norm(cc - cube))
            if hist and float(np.linalg.norm(cc - np.asarray(hist[-1][1:]))) > 0.012 * (t - hist[-1][0]) + 0.01:
                hist = []
            hist.append([t, c[0], c[1]])
            if d_now < 0.014:
                released = True
                reason = "direct d_now=%.3f" % d_now
                break
            if len(S):
                dd = np.linalg.norm(S[:, :2] - cc, axis=1)
                i = int(np.argmin(dd))
                if dd[i] < 0.025:
                    est = (t, float(S[i, 2]))
        if est is not None:
            remain = est[1] - (t - est[0])
            if remain <= lat:
                if remain > -6:
                    released = True
                    reason = "path remain=%.1f" % remain
                    break
                est = None             # stale: the target went elsewhere / was lost; wait for the next pass
            continue
        if len(S) == 0 and len(hist) >= 3 and t - hist[-1][0] <= 8:
            v = _target_hist_vel(hist)
            p = np.asarray(hist[-1][1:]) + v * (t - hist[-1][0])
            d_pred = float(np.linalg.norm(p + v * lat - cube))
            if d_pred < 0.012:
                released = True
                reason = "velocity d_pred=%.3f" % d_pred
                break
    if not released:
        _move(robot, cx + XOFF, cy_ + YOFF, CARRY_Z, yaw, -1.0, vmax=0.010, tol=0.008, settle=5)
        print("PLACE timeout arrive=%d waited=%d" % (arrive, waited))
        return {"released": False, "holding": True, "waited": waited, "arrive_steps": arrive, "mode": "moving",
                "tcp": [float(v) for v in robot.now().tcp]}
    res = _release_and_verify(robot, cx + XOFF, cy_ + YOFF, zc, yaw, True, color)
    res.update({"released": True, "waited": waited, "arrive_steps": arrive, "mode": "moving", "reason": reason,
                "release_xy": [cx, cy_]})
    print("PLACE arrive=%d waited=%d %s seg=%d hist=%s" % (arrive, waited, reason, len(S), [[int(h[0]), round(h[1], 3), round(h[2], 3)] for h in hist[-4:]]))
    return res


def act_press(robot, x, y):
    """Close the gripper, go above button TCP point (x, y), press down until contact, then lift."""
    f = robot.now()
    yaw = float(f.tcp[5])
    if f.tcp[2] < CARRY_Z - 0.02:
        _move(robot, f.tcp[0], f.tcp[1], CARRY_Z, yaw, -1.0)
    _hold(robot, f.tcp[0], f.tcp[1], max(CARRY_Z, float(f.tcp[2])), yaw, -1.0, 8)
    _move(robot, x, y, CARRY_Z, yaw, -1.0)
    _move(robot, x, y, 0.06, yaw, -1.0, vmax=0.010)
    z = _descend_until(robot, x, y, PRESS_Z_MIN, yaw, -1.0, vmax=0.006)
    _hold(robot, x, y, max(PRESS_Z_MIN, z - 0.01), yaw, -1.0, 6)
    _move(robot, x, y, CARRY_Z, yaw, -1.0, vmax=0.010)
    return {"pressed_z": z, "tcp": [float(v) for v in robot.now().tcp]}


def act_observe(robot, grip=1.0):
    """Move to the high home viewpoint so the cameras see the whole table (grip -1 keeps a held cube)."""
    f = robot.now()
    if f.tcp[2] < CARRY_Z - 0.02:
        _move(robot, f.tcp[0], f.tcp[1], CARRY_Z, float(f.tcp[5]), grip)
    _move(robot, HOME[0], HOME[1], HOME[2], 0.0, grip, tol=0.01)
    _hold(robot, HOME[0], HOME[1], HOME[2], 0.0, grip, 5)
    return {"tcp": [float(v) for v in robot.now().tcp]}
