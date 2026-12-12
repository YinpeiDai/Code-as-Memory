"""PickXtimes policy: perceive colored cube / target / button with RGB-D, pick-place N times, press button."""

XOFF = -0.005          # measured TCP minus perceived world x at expert grasp/press (25 demos, std 1-4 mm)
YOFF = 0.0
HOVER_Z = 0.15
GRASP_Z = 0.02
PLACE_Z_MIN = 0.008
PRESS_Z_MIN = 0.004
HOME = (-0.06, 0.0, 0.52)
CARRY_Z = 0.10         # carry/track height while following the target
PLACE_Z = 0.026        # TCP release height above the target (cube bottom ~1 cm above disc)
TRACK_STEPS = 360
LEAD = 2.5             # steps of velocity lead (controller lags ~1.5 steps)
XY_VMAX = 0.02         # max setpoint xy change per step while tracking
Z_VDOWN = 0.009
ALIGN_TOL = 0.012
RELEASE_TOL = 0.018
TARGET_FULL = 0.066    # unoccluded disc extent ~0.075-0.079 m
FREEZE_TOL = 0.010     # target displacement over >=6 steps seen from z>=VERIFY_MIN_Z; moving targets travel 3-9 mm/step
VERIFY_MIN_Z = 0.07
VERIFY_HOLD = 10
COUNT_WORDS = {"once": 1, "one": 1, "twice": 2, "two": 2, "three": 3, "thrice": 3, "four": 4, "five": 5,
               "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def _parse_goal(goal):
    """Colour of the cube to move and the number of pick-and-place repetitions from the instruction."""
    g = str(goal).lower()
    color = "red"
    best = None
    for c in ("red", "green", "blue", "yellow"):
        i = g.find(c + " cube")
        if i >= 0 and (best is None or i < best):
            best, color = i, c
    n = None
    words = g.replace(",", " ").replace(".", " ").replace("-", " ").split()
    for i, w in enumerate(words):
        if w in ("times", "time") and i > 0:
            p = words[i - 1]
            if p.isdigit():
                n = int(p)
            elif p in COUNT_WORDS:
                n = COUNT_WORDS[p]
        elif w in ("once", "twice", "thrice") and n is None:
            n = COUNT_WORDS[w]
    return color, max(1, n or 1)


def _backproject(frame, cam, mask):
    depth = getattr(frame, cam + "_depth", None)
    if depth is None:
        return np.zeros((0, 3))
    K = np.asarray(getattr(frame, cam + "_K"), dtype=float)
    E = np.asarray(getattr(frame, cam + "_extrinsic"), dtype=float)
    v, u = np.nonzero(mask)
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
        return (r > 120) & (g < 60) & (b < 60)
    if name == "green":
        return (g > 120) & (r < 80) & (b < 80)
    if name == "blue":
        return (b > 120) & (r < 60) & (g < 60)
    if name == "yellow":
        return (r > 120) & (g > 120) & (b < 60) & (np.abs(r - g) < 60)
    if name == "target":
        return (r > 140) & (b > 170) & (g < 140)
    return (np.abs(r - g) < 10) & (np.abs(g - b) < 10) & (r > 100)


def _largest_cluster(P, rad):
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
        if best is None or sel.sum() > len(best):
            best = rem[sel]
        rem = rem[~sel]
    return best


def _yaw_square(xy):
    xy = xy - xy.mean(0)
    best = None
    for a in np.arange(0.0, 90.0, 0.5):
        th = math.radians(a)
        c, s = math.cos(th), math.sin(th)
        q = xy @ np.array([[c, -s], [s, c]])
        ar = float(np.ptp(q[:, 0]) * np.ptp(q[:, 1]))
        if best is None or ar < best[0]:
            best = (ar, th)
    return _wrap90(best[1])


def _wrap90(a):
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def _detect(frame, color, near=None):
    """World estimates (perceived frame, before TCP offset) of cube, target, button."""
    out = {"cube": None, "cube_yaw": None, "target": None, "button": None}
    for cam in ("wrist", "front"):
        rgb = getattr(frame, cam + "_rgb", None)
        if rgb is None:
            continue
        if out["cube"] is None:
            P = _backproject(frame, cam, _color_mask(rgb, color))
            P = P[(P[:, 2] > 0.008) & (P[:, 2] < 0.07) & (P[:, 0] > -0.45)] if len(P) else P
            if near is not None and len(P):
                P = P[np.linalg.norm(P[:, :2] - np.asarray(near[:2]), axis=1) < 0.08]
            if len(P) >= 15:
                C = _largest_cluster(P, 0.035)
                if C is not None and len(C) >= 15:
                    top = C[C[:, 2] > C[:, 2].max() - 0.006]
                    if len(top) >= 8:
                        out["cube"] = [float(top[:, 0].mean()), float(top[:, 1].mean()), float(C[:, 2].max())]
                        out["cube_yaw"] = float(_yaw_square(top[:, :2]))
        if out["target"] is None:
            P = _backproject(frame, cam, _color_mask(rgb, "target"))
            P = P[(P[:, 2] > -0.02) & (P[:, 2] < 0.03) & (P[:, 0] > -0.45)] if len(P) else P
            if len(P) >= 15:
                C = _largest_cluster(P, 0.06)
                if C is not None and len(C) >= 15:
                    c = (C[:, :2].min(0) + C[:, :2].max(0)) / 2
                    out["target"] = [float(c[0]), float(c[1])]
        if out["button"] is None:
            P = _backproject(frame, cam, _color_mask(rgb, "gray"))
            P = P[(P[:, 2] > 0.02) & (P[:, 2] < 0.06) & (P[:, 0] > -0.45)] if len(P) else P
            if len(P) >= 30:
                C = _largest_cluster(P, 0.05)
                if C is not None and len(C) >= 30:
                    c = (C[:, :2].min(0) + C[:, :2].max(0)) / 2
                    out["button"] = [float(c[0]), float(c[1])]
    return out


def _ang(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _move(robot, x, y, z, yaw, grip, vmax=0.012, tol=0.004, settle=40):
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
    """Pick the cube whose TCP grasp point is (x, y) with gripper yaw (rad): hover, descend, close, lift.
    Returns finger widths after lifting and whether something is held."""
    f = robot.now()
    if f.tcp[2] < HOVER_Z - 0.02:
        _move(robot, f.tcp[0], f.tcp[1], HOVER_Z, float(f.tcp[5]), 1.0)
    _move(robot, x, y, HOVER_Z, yaw, 1.0)
    _hold(robot, x, y, HOVER_Z, yaw, 1.0, 3)
    _move(robot, x, y, GRASP_Z + 0.03, yaw, 1.0, vmax=0.010)
    _move(robot, x, y, GRASP_Z, yaw, 1.0, vmax=0.006, tol=0.003)
    _hold(robot, x, y, GRASP_Z, yaw, -1.0, 15)
    _move(robot, x, y, HOVER_Z, yaw, -1.0, vmax=0.010)
    fw = [float(v) for v in robot.now().fingers]
    return {"fingers": fw, "holding": bool(sum(fw) > 0.01), "tcp": [float(v) for v in robot.now().tcp]}


def _target_cams(frame):
    """Per-camera target-disc centre estimates: list of (cam, full_view, xy, n_points)."""
    ests = []
    for cam in ("wrist", "front"):
        rgb = getattr(frame, cam + "_rgb", None)
        if rgb is None:
            continue
        P = _backproject(frame, cam, _color_mask(rgb, "target"))
        if len(P) == 0:
            continue
        P = P[(P[:, 2] > -0.015) & (P[:, 2] < 0.025) & (P[:, 0] > -0.45)]
        if len(P) < 15:
            continue
        C = _largest_cluster(P, 0.06)
        if C is None or len(C) < 15:
            continue
        lo, hi = C[:, :2].min(0), C[:, :2].max(0)
        ext = hi - lo
        if ext.max() > 0.095:
            continue
        ests.append((cam, bool(ext.min() >= TARGET_FULL), (lo + hi) / 2.0, len(C)))
    return ests


def _target_est(frame):
    """Target-disc centre (world xy) from wrist/front RGB-D. Returns (xy, full_view) or (None, False)."""
    ests = _target_cams(frame)
    if not ests:
        return None, False
    full = [e[2] for e in ests if e[1]]
    if full:
        return np.mean(np.array(full), 0), True
    best = max(ests, key=lambda e: e[3])
    return best[2], False


def _fit_track(hist, k, window=10):
    """Least-squares position/velocity of the target at control step k from recent (k_i, x, y) samples."""
    if not hist:
        return None, np.zeros(2)
    H = np.array([h for h in hist if h[0] >= k - window], dtype=float)
    if len(H) < 3:
        last = hist[-1]
        return np.array([last[1], last[2]]), np.zeros(2)
    t = H[:, 0] - k
    A = np.stack([np.ones_like(t), t], 1)
    sol = np.linalg.lstsq(A, H[:, 1:3], rcond=None)[0]
    v = sol[1]
    sp = float(np.linalg.norm(v))
    if sp > 0.012:
        v = v * (0.012 / sp)
    return sol[0], v


def act_place(robot, x, y, yaw):
    """Carry the held cube onto the (possibly moving) target: track the target disc every step from RGB-D,
    follow it with velocity lead, descend while aligned, release just above it, lift and verify.
    (x, y) is the TCP initial guess. Returns on_target (target stopped / cube on target) and diagnostics."""
    f = robot.now()
    p = np.asarray(f.tcp[:3], dtype=float)
    if p[2] < CARRY_Z - 0.02:
        _move(robot, p[0], p[1], CARRY_Z, float(f.tcp[5]), -1.0, vmax=0.015, settle=0)
    sp = np.asarray(robot.now().tcp[:3], dtype=float).copy()
    sp[2] = max(sp[2], CARRY_Z)
    cy = float(robot.now().tcp[5])
    off = np.array([XOFF, YOFF])
    hist = []
    guess = np.array([x, y], dtype=float) - off
    released = -1
    rel_info = None
    zmin_seen = 1.0
    k = 0
    for k in range(TRACK_STEPS):
        fr = robot.now()
        e, full = _target_est(fr)
        if e is not None:
            hist.append((k, float(e[0]), float(e[1])))
        cen, v = _fit_track(hist, k)
        if cen is None:
            cen = guess
        meas = np.asarray(fr.tcp[:3], dtype=float)
        zmin_seen = min(zmin_seen, float(meas[2]))
        err = float(np.linalg.norm(meas[:2] - (cen + off)))
        if released < 0:
            des = cen + v * LEAD + off
            d = des - sp[:2]
            n = float(np.linalg.norm(d))
            if n > XY_VMAX:
                d = d * (XY_VMAX / n)
            sp[:2] = sp[:2] + d
            fresh = len(hist) > 0 and hist[-1][0] >= k - 4
            if err < ALIGN_TOL and fresh and len(hist) >= 3:
                sp[2] = max(PLACE_Z, sp[2] - Z_VDOWN)
            elif err > 2.5 * ALIGN_TOL:
                sp[2] = min(CARRY_Z, sp[2] + 0.004)
            if meas[2] < PLACE_Z + 0.007 and err < RELEASE_TOL:
                released = k
                rel_info = {"k": k, "err": round(err, 4), "tcp": [round(float(c), 4) for c in meas],
                            "target": [round(float(c), 4) for c in cen], "v": [round(float(c), 4) for c in v]}
            dy = _ang(yaw - cy)
            cy = cy + max(-0.06, min(0.06, dy))
            robot.step(sp[0], sp[1], sp[2], math.pi, 0.0, cy, -1.0)
        else:
            robot.step(sp[0], sp[1], sp[2], math.pi, 0.0, cy, 1.0)
            if k - released >= 8:
                break
    if released < 0:
        # never aligned: release where we are (fallback) so the episode keeps going
        _hold(robot, sp[0], sp[1], sp[2], cy, 1.0, 8)
    # verify: a target that stopped under the cube stays put; a missed moving target keeps travelling
    seen = {}
    lift = []
    z = float(robot.now().tcp[2])
    while z < HOVER_Z - 1e-4:
        z = min(HOVER_Z, z + 0.012)
        lift.append(z)
    for _ in range(VERIFY_HOLD):
        lift.append(HOVER_Z)
    for i, zz in enumerate(lift):
        robot.step(sp[0], sp[1], zz, math.pi, 0.0, cy, 1.0)
        fr = robot.now()
        if float(fr.tcp[2]) < VERIFY_MIN_Z:
            continue  # low views are partially occluded by gripper/cube and bias the disc centre
        for e in _target_cams(fr):
            seen.setdefault(e[0], []).append((i + 1, e[2], e[1]))
    moved = None
    for cam, L in seen.items():
        Lf = [s for s in L if s[2]] if len([s for s in L if s[2]]) >= 2 else L
        if len(Lf) >= 2 and Lf[-1][0] - Lf[0][0] >= 8:
            dd = float(np.linalg.norm(np.asarray(Lf[-1][1]) - np.asarray(Lf[0][1])))
            moved = dd if moved is None else min(moved, dd)
    near = None
    if rel_info is not None:
        near = rel_info["err"]
    # hits were always seen by both cameras right below the gripper; no view -> the target left -> miss
    on = released >= 0 and moved is not None and moved < FREEZE_TOL
    out = {"on_target": bool(on), "released": released >= 0, "cube_xy": [round(float(sp[0] - XOFF), 4), round(float(sp[1] - YOFF), 4)], "target_moved": moved, "rel": rel_info,
           "track_steps": k, "n_est": len(hist), "tcp": [round(float(c), 4) for c in robot.now().tcp]}
    print("PLACE", out)
    return out


def act_press(robot, x, y):
    """Close the gripper, go above button TCP point (x, y), press down until contact, then lift."""
    f = robot.now()
    yaw = float(f.tcp[5])
    if f.tcp[2] < HOVER_Z - 0.02:
        _move(robot, f.tcp[0], f.tcp[1], HOVER_Z, yaw, -1.0)
    _hold(robot, f.tcp[0], f.tcp[1], max(HOVER_Z, float(f.tcp[2])), yaw, -1.0, 8)
    _move(robot, x, y, HOVER_Z, yaw, -1.0)
    _move(robot, x, y, 0.06, yaw, -1.0, vmax=0.010)
    z = _descend_until(robot, x, y, PRESS_Z_MIN, yaw, -1.0, vmax=0.006)
    _hold(robot, x, y, max(PRESS_Z_MIN, z - 0.01), yaw, -1.0, 6)
    _move(robot, x, y, HOVER_Z, yaw, -1.0, vmax=0.010)
    return {"pressed_z": z, "tcp": [float(v) for v in robot.now().tcp]}


def act_observe(robot):
    """Move to the high home viewpoint (gripper open) so the wrist camera sees the whole table."""
    f = robot.now()
    grip = 1.0
    if f.tcp[2] < HOVER_Z - 0.02:
        _move(robot, f.tcp[0], f.tcp[1], HOVER_Z, float(f.tcp[5]), grip)
    _move(robot, HOME[0], HOME[1], HOME[2], 0.0, grip, tol=0.01)
    _hold(robot, HOME[0], HOME[1], HOME[2], 0.0, grip, 5)
    return {"tcp": [float(v) for v in robot.now().tcp]}


def _choose_yaw(cube_yaw, cur):
    if cube_yaw is None:
        return _wrap90(cur)
    best = None
    for k in range(-4, 5):
        a = cube_yaw + k * math.pi / 2
        if -math.pi * 0.75 <= a <= math.pi * 0.75:
            if best is None or abs(_ang(a - cur)) < abs(_ang(best - cur)):
                best = a
    return best


def perceive_decide(obs, goal, memory, last):
    """Stage machine: pick target-colored cube -> place on target, repeated N times (from goal text),
    then press the button. Perception: wrist (fallback front) RGB-D back-projected to world."""
    m = dict(memory)
    color, n = _parse_goal(goal)
    f = obs.current
    stage = m.get("stage") or "start"
    done = int(m.get("placed") or 0)
    fails = int(m.get("fails") or 0)
    det = _detect(f, color, near=None)
    tgt = det["target"] or m.get("target")
    btn = m.get("button") or det["button"]
    if det["button"] is not None and m.get("button") is None:
        btn = det["button"]
    m["target"] = tgt
    m["button"] = btn
    m["n_required"] = n
    cur_yaw = float(f.tcp[5])

    def pick_act(cube, cyaw):
        yaw = _choose_yaw(cyaw, cur_yaw)
        m["grasp_yaw"] = yaw
        return {"tool": "act_pick", "args": {"x": cube[0] + XOFF, "y": cube[1] + YOFF, "yaw": yaw}}

    act = None
    if stage == "picking":
        holding = False
        if isinstance(last, dict):
            holding = bool(last.get("holding"))
        elif isinstance(last, str):
            holding = '"holding": true' in last.replace(" ", "").replace(":", ": ")
        if holding:
            m["stage"] = "placing"
            t = tgt if tgt is not None else [f.tcp[0] - XOFF, f.tcp[1]]
            act = {"tool": "act_place", "args": {"x": t[0] + XOFF, "y": t[1] + YOFF,
                                                 "yaw": float(m.get("grasp_yaw") or cur_yaw)}}
        else:
            fails += 1
            stage = "start"
    elif stage == "placing":
        ok = isinstance(last, str) and '"on_target": true' in last
        if ok:
            done += 1
        else:
            fails += 1
        stage = "start"
        lt = None
        if isinstance(last, str) and '"cube_xy": [' in last:
            seg = last[last.index('"cube_xy": [') + 12:]
            seg = seg[:seg.index("]")].split(",")
            lt = [float(seg[0]), float(seg[1]), 0.04]
        m["last_cube"] = lt if lt is not None else m.get("last_cube")
    elif stage == "pressing":
        fails += 1
        m["stage"] = "pressing" if fails < 4 else "observing"
        b = btn if btn is not None else [f.tcp[0] - XOFF, f.tcp[1]]
        act = {"tool": "act_press", "args": {"x": b[0] + XOFF, "y": b[1] + YOFF}}
    if act is None and stage in ("start", "observing"):
        if done >= n:
            if btn is None:
                m["stage"] = "observing"
                act = {"tool": "act_observe", "args": {}}
            else:
                m["stage"] = "pressing"
                act = {"tool": "act_press", "args": {"x": btn[0] + XOFF, "y": btn[1] + YOFF}}
        else:
            near = m.get("last_cube")
            cube, cyaw = det["cube"], det["cube_yaw"]
            if near is not None and cube is not None:
                d2 = _detect(f, color, near=near)
                if d2["cube"] is not None:
                    cube, cyaw = d2["cube"], d2["cube_yaw"]
            if cube is None or tgt is None:
                if stage == "observing" and cube is None and near is not None:
                    m["stage"] = "picking"
                    act = pick_act(near, None)
                else:
                    m["stage"] = "observing"
                    act = {"tool": "act_observe", "args": {}}
            else:
                m["last_cube"] = cube
                m["stage"] = "picking"
                act = pick_act(cube, cyaw)
    if act is None:
        m["stage"] = "observing"
        act = {"tool": "act_observe", "args": {}}
    m["placed"] = done
    m["fails"] = fails
    keys = ["stage", "placed", "fails", "n_required", "target", "button", "last_cube", "grasp_yaw"]
    return {"memory": {k: m.get(k) for k in keys}, "act": act}
