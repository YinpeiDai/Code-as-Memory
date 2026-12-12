"""PickXtimes (RoboMME-Plus) policy.

Perceive the goal-coloured cube, the (possibly moving) purple target disc and the button with RGB-D;
pick the cube and place it on the target N times (N parsed from the goal), then press the button.
In Plus episodes the target can glide around a closed periodic (elliptical) path and stops only
while the cube rests on it.  The place routine therefore tracks the target every control step,
fits a periodic model x(k)=c+a*cos(wk)+b*sin(wk) (static when it does not move), plans an
interception time, waits at the intercept point and releases the cube so that it lands when the
target arrives.  It then checks that the target stopped under the cube before counting the place.
"""

XOFF = -0.005          # measured TCP minus perceived cube/target world x at expert grasp/press
YOFF = 0.0
HOVER_Z = 0.15
GRASP_Z = 0.02
LIFT_Z = 0.10          # TCP height after a grasp (cube bottom 0.08)
CARRY_Z = 0.08         # TCP height while travelling to the intercept point
REL_Z = 0.042          # TCP height at release (cube bottom ~2 cm above table, as in the demos)
V_XY = 0.010           # max setpoint speed per control step (m)
REL_LEAD = 2           # control steps from the open command until the cube lands
PRESS_Z_MIN = 0.004
HOME = (-0.06, 0.0, 0.52)
COUNT_WORDS = {"once": 1, "one": 1, "twice": 2, "two": 2, "three": 3, "thrice": 3, "four": 4, "five": 5,
               "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}


def _parse_goal(goal):
    g = str(goal).lower()
    color = "red"
    for c in ("red", "green", "blue", "yellow"):
        if (c + " cube") in g:
            color = c
    n = 1
    words = g.replace(",", " ").replace(".", " ").split()
    for i, w in enumerate(words):
        if w == "times" and i > 0:
            p = words[i - 1]
            if p.isdigit():
                n = int(p)
            elif p in COUNT_WORDS:
                n = COUNT_WORDS[p]
        if w in ("twice", "thrice"):
            n = COUNT_WORDS[w]
        if w == "once" and n == 1:
            n = 1
    return color, max(1, n)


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
        return (r > 120) & (g > 120) & (b < 50) & (np.abs(r - g) < 40)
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
    for a in np.arange(0.0, 90.0, 1.0):
        th = math.radians(a)
        c, s = math.cos(th), math.sin(th)
        q = xy @ np.array([[c, -s], [s, c]])
        ar = float(np.ptp(q[:, 0]) * np.ptp(q[:, 1]))
        if best is None or ar < best[0]:
            best = (ar, th)
    return _wrap90(best[1])


def _wrap90(a):
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def _cube_in(frame, cam, color, near=None, near_rad=0.08):
    rgb = getattr(frame, cam + "_rgb", None)
    if rgb is None:
        return None
    P = _backproject(frame, cam, _color_mask(rgb, color))
    if len(P) == 0:
        return None
    P = P[(P[:, 2] > -0.02) & (P[:, 2] < 0.07) & (P[:, 0] > -0.45)]
    if near is not None and len(P):
        P = P[np.linalg.norm(P[:, :2] - np.asarray(near[:2], dtype=float), axis=1) < near_rad]
    if len(P) < 15:
        return None
    C = _largest_cluster(P, 0.035)
    if C is None or len(C) < 15:
        return None
    top = C[C[:, 2] > C[:, 2].max() - 0.006]
    if len(top) < 8:
        return None
    return [float(top[:, 0].mean()), float(top[:, 1].mean()), float(C[:, 2].max()), float(_yaw_square(top[:, :2]))]


def _target_in(frame, cam):
    """Purple target disc in one camera: (centre_xy, fully_visible, n_points)."""
    rgb = getattr(frame, cam + "_rgb", None)
    if rgb is None:
        return None
    mask = _color_mask(rgb, "target")
    if int(mask.sum()) < 25:
        return None
    P = _backproject(frame, cam, mask)
    if len(P) == 0:
        return None
    P = P[(P[:, 2] > -0.02) & (P[:, 2] < 0.03) & (P[:, 0] > -0.45)]
    if len(P) < 25:
        return None
    C = _largest_cluster(P, 0.06)
    if C is None or len(C) < 25:
        return None
    lo = C[:, :2].min(0)
    hi = C[:, :2].max(0)
    ext = hi - lo
    c = (lo + hi) / 2
    good = bool(ext.min() >= 0.93 * ext.max() and ext.max() > 0.05)
    return [float(c[0]), float(c[1]), good, int(len(C))]


def _target_obs(frame):
    """Fused target estimate [x, y, good]; good means an unoccluded disc in at least one camera."""
    ests = []
    for cam in ("front", "wrist"):
        t = _target_in(frame, cam)
        if t is not None:
            ests.append(t)
    if not ests:
        return None
    goods = [e for e in ests if e[2]]
    if goods:
        return [sum(e[0] for e in goods) / len(goods), sum(e[1] for e in goods) / len(goods), True]
    return [ests[0][0], ests[0][1], False]


def _button_in(frame):
    for cam in ("wrist", "front"):
        rgb = getattr(frame, cam + "_rgb", None)
        if rgb is None:
            continue
        P = _backproject(frame, cam, _color_mask(rgb, "gray"))
        P = P[(P[:, 2] > 0.02) & (P[:, 2] < 0.06) & (P[:, 0] > -0.45)] if len(P) else P
        if len(P) >= 30:
            C = _largest_cluster(P, 0.05)
            if C is not None and len(C) >= 30:
                c = (C[:, :2].min(0) + C[:, :2].max(0)) / 2
                return [float(c[0]), float(c[1])]
    return None


def _detect(frame, color, near=None):
    """World estimates (perceived frame, before TCP offset) of cube, target, button."""
    out = {"cube": None, "cube_yaw": None, "target": None, "button": None}
    for cam in ("wrist", "front"):
        c = _cube_in(frame, cam, color, near)
        if c is not None:
            out["cube"] = c[:3]
            out["cube_yaw"] = c[3]
            break
    t = _target_obs(frame)
    if t is not None:
        out["target"] = [t[0], t[1]]
    out["button"] = _button_in(frame)
    return out


# ---------------------------------------------------------------- target motion model

def _fit_full(obs):
    """Fit x=cx+ax*cos(wk)+bx*sin(wk), y likewise (shared w>=0) to good observations [(k,x,y)].
    Returns (path=[cx,cy,ax,bx,ay,by,w], rms, span_rad) or None."""
    if len(obs) < 6:
        return None
    K = np.array([o[0] for o in obs], dtype=float)
    X = np.array([[o[1], o[2]] for o in obs], dtype=float)
    if np.ptp(X[:, 0]) < 0.006 and np.ptp(X[:, 1]) < 0.006:
        m = X.mean(0)
        r = float(np.sqrt(((X - m) ** 2).sum(1).mean()))
        return [float(m[0]), float(m[1]), 0.0, 0.0, 0.0, 0.0, 0.0], r, 99.0
    best = None
    for w in np.arange(0.006, 0.16, 0.0004):
        M = np.stack([np.ones_like(K), np.cos(w * K), np.sin(w * K)], 1)
        sol = np.linalg.lstsq(M, X, rcond=None)[0]
        res = float(((M @ sol - X) ** 2).sum())
        amp = float(np.abs(sol[1:]).max())
        if amp > 0.5:
            continue
        if best is None or res < best[0]:
            best = (res, w, sol)
    if best is None:
        return None
    res, w, sol = best
    path = [float(sol[0, 0]), float(sol[0, 1]), float(sol[1, 0]), float(sol[2, 0]),
            float(sol[1, 1]), float(sol[2, 1]), float(w)]
    return path, math.sqrt(res / len(K)), float(w * (K.max() - K.min()))


def _pred(path, k):
    cx, cy, ax, bx, ay, by, w = path[:7]
    th = w * k
    return np.array([cx + ax * math.cos(th) + bx * math.sin(th), cy + ay * math.cos(th) + by * math.sin(th)])


def _fit_phase(path, obs):
    """Known geometry, unknown time origin: return (path re-anchored to the local step counter, rms)."""
    K = np.array([o[0] for o in obs], dtype=float)
    X = np.array([[o[1], o[2]] for o in obs], dtype=float)
    cx, cy, ax, bx, ay, by, w = path[:7]
    if w <= 0:
        m = X.mean(0)
        return [float(m[0]), float(m[1]), 0.0, 0.0, 0.0, 0.0, 0.0], float(np.sqrt(((X - m) ** 2).sum(1).mean()))
    per = 2 * math.pi / w
    D = np.arange(0.0, per, 0.25)
    th = w * (K[None, :] + D[:, None])
    px = cx + ax * np.cos(th) + bx * np.sin(th)
    py = cy + ay * np.cos(th) + by * np.sin(th)
    err = ((px - X[None, :, 0]) ** 2 + (py - X[None, :, 1]) ** 2).mean(1)
    i = int(np.argmin(err))
    d = float(D[i])
    c, s = math.cos(w * d), math.sin(w * d)
    # a*cos(w(k+d)) + b*sin(w(k+d)) = (a c + b s) cos(wk) + (b c - a s) sin(wk)
    newp = [cx, cy, ax * c + bx * s, bx * c - ax * s, ay * c + by * s, by * c - ay * s, w]
    return newp, float(math.sqrt(err[i]))


def _moving_segment(obs):
    """Drop leading samples taken while the target was still parked (it restarts when the cube is lifted)."""
    if len(obs) < 2:
        return obs
    p0 = obs[0]
    for i in range(1, len(obs)):
        if math.hypot(obs[i][1] - p0[1], obs[i][2] - p0[2]) > 0.006:
            return obs[i:]
    return obs


def _model(st, path_mem):
    """Best current model of target motion in local steps, or None."""
    obs = _moving_segment(st["obs"])
    obs = obs[-120:]
    if len(obs) < 3:
        return None
    span = obs[-1][0] - obs[0][0]
    if path_mem and len(path_mem) >= 7:
        p, rms = _fit_phase(path_mem, obs[-25:])
        if rms < 0.006:
            st["fit"] = ["phase", rms, len(obs)]
            return p
    mem_moving = bool(path_mem and len(path_mem) >= 7 and path_mem[6] > 0
                      and (abs(path_mem[2]) + abs(path_mem[3]) + abs(path_mem[4]) + abs(path_mem[5])) > 0.01)
    if mem_moving and np.ptp([o[1] for o in obs]) < 0.006 and np.ptp([o[2] for o in obs]) < 0.006:
        return None     # a known moving target that has not restarted yet: keep watching
    if len(obs) >= (40 if mem_moving else 10):
        f = _fit_full(obs)
        if f is not None:
            p, rms, ang = f
            if rms < 0.005 and (p[6] == 0.0 or ang > 1.0) and span >= 12:
                st["fit"] = ["full", rms, len(obs)]
                if not path_mem or len(obs) >= 50:
                    st["new_path"] = p
                return p
    return None


# ---------------------------------------------------------------- low-level motion with recording

def _ang(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _step(robot, st, x, y, z, yaw, grip):
    robot.step(x, y, z, math.pi, 0.0, yaw, grip)
    st["k"] += 1
    f = robot.now()
    t = _target_obs(f)
    if t is not None:
        st["raw"].append([st["k"], t[0], t[1]])
        if t[2]:
            st["obs"].append([st["k"], t[0], t[1]])
    st["raw"] = st["raw"][-60:]
    st["obs"] = st["obs"][-300:]
    return f


def _move(robot, st, x, y, z, yaw, grip, vmax=0.012, tol=0.004, settle=40):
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
        _step(robot, st, p[0], p[1], p[2], cy, grip)
    for _ in range(settle):
        m = np.asarray(robot.now().tcp[:3], dtype=float)
        if np.linalg.norm(m - goal) < tol:
            break
        _step(robot, st, goal[0], goal[1], goal[2], yaw, grip)
    return robot.now()


def _hold(robot, st, x, y, z, yaw, grip, n):
    for _ in range(n):
        _step(robot, st, x, y, z, yaw, grip)


def _descend_until(robot, st, x, y, z_min, yaw, grip, vmax=0.008):
    """Lower the setpoint toward z_min; stop on reaching it or on stall (contact)."""
    z_set = float(robot.now().tcp[2])
    hist = []
    for _ in range(200):
        z_set = max(z_min, z_set - vmax)
        _step(robot, st, x, y, z_set, yaw, grip)
        mz = float(robot.now().tcp[2])
        hist.append(mz)
        if mz < z_min + 0.003:
            break
        if len(hist) > 6 and hist[-6] - mz < 0.001 and (z_set <= z_min + 1e-6 or z_set < mz - 0.003):
            break
    return float(robot.now().tcp[2])


def _new_state():
    return {"k": 0, "obs": [], "raw": [], "fit": None, "new_path": None}


# ---------------------------------------------------------------- pick / place routines

def _grasp(robot, st, x, y, yaw, color):
    f = robot.now()
    if f.tcp[2] < CARRY_Z - 0.02:
        _move(robot, st, f.tcp[0], f.tcp[1], CARRY_Z, float(f.tcp[5]), 1.0)
    hz = max(CARRY_Z + 0.02, min(HOVER_Z, float(robot.now().tcp[2])))
    _move(robot, st, x, y, hz, yaw, 1.0)
    # refine the cube estimate from the closer view (only if consistent with the request)
    c = None
    for cam in ("wrist", "front"):
        c = _cube_in(robot.now(), cam, color, near=[x - XOFF, y - YOFF], near_rad=0.03)
        if c is not None:
            break
    if c is not None and abs(c[2] - 0.04) < 0.012:
        nx, ny = c[0] + XOFF, c[1] + YOFF
        if math.hypot(nx - x, ny - y) > 0.003:
            x, y = nx, ny
            _move(robot, st, x, y, hz, yaw, 1.0, tol=0.003)
    _hold(robot, st, x, y, hz, yaw, 1.0, 2)
    _move(robot, st, x, y, GRASP_Z + 0.03, yaw, 1.0, vmax=0.012)
    _move(robot, st, x, y, GRASP_Z, yaw, 1.0, vmax=0.006, tol=0.003)
    _hold(robot, st, x, y, GRASP_Z, yaw, -1.0, 12)
    _move(robot, st, x, y, LIFT_Z, yaw, -1.0, vmax=0.012, settle=6)
    fw = [float(v) for v in robot.now().fingers]
    return bool(sum(fw) > 0.01), fw, [x, y]


def _plan(path, k_now, q, off):
    """Earliest local step at which the robot (setpoint at q) can wait above the target's position."""
    for dk in range(14, 700):
        p = _pred(path, k_now + dk) + off
        need = math.hypot(p[0] - q[0], p[1] - q[1]) / V_XY + 14
        if dk >= need:
            return k_now + dk
    return k_now + 700


def _verify(robot, st, x, y, yaw, path, color):
    """After releasing: lift a little, watch the target; stopped near the cube = placed."""
    k0 = st["k"]
    _move(robot, st, x, y, CARRY_Z + 0.02, yaw, 1.0, vmax=0.010, settle=4)
    _hold(robot, st, x, y, CARRY_Z + 0.02, yaw, 1.0, 6)
    raw = [r for r in st["raw"] if r[0] > k0 + 3]
    disp = None
    if len(raw) >= 3:
        disp = math.hypot(raw[-1][1] - raw[0][1], raw[-1][2] - raw[0][2]) / max(1, raw[-1][0] - raw[0][0])
    tgt = raw[-1][1:] if raw else None
    cube = None
    for near in ([tgt] if tgt is not None else []) + [[x - XOFF, y - YOFF]]:
        for cam in ("front", "wrist"):
            c = _cube_in(robot.now(), cam, color, near=near, near_rad=0.05)
            if c is not None:
                cube = c
                break
        if cube is not None:
            break
    moving = bool(path is not None and path[6] > 0 and (abs(path[2]) + abs(path[3]) + abs(path[4]) + abs(path[5])) > 0.01)
    dist = None
    if cube is not None and tgt is not None:
        dist = math.hypot(cube[0] - tgt[0], cube[1] - tgt[1])
    ok = True
    if moving and disp is not None:
        # a moving target freezes exactly when the cube is registered on it (demos, R002-R004)
        ok = disp < 0.0015
    else:
        if disp is not None and disp > 0.0015:
            ok = False      # target keeps gliding -> the cube did not land on it
        if dist is not None and dist > 0.04:
            ok = False
        if cube is None:
            ok = False      # cube not found on/near the target: it bounced or rolled away
    return ok, disp, dist, cube, tgt


def act_pick_place(robot, x, y, yaw, path=None, color="green"):
    """One cycle: pick the cube at TCP point (x, y) with gripper yaw (rad), then place it on the
    (possibly moving) target by tracking/predicting it.  `path` = previously fitted target path
    [cx,cy,ax,bx,ay,by,w] (or None).  Returns holding, released, placed_ok, the release point, the
    refreshed path fit and diagnostics."""
    st = _new_state()
    out = {"holding": False, "released": False, "placed_ok": False}
    holding, fw, gxy = _grasp(robot, st, x, y, yaw, color)
    out["fingers"] = fw
    out["grasp_xy"] = gxy
    if not holding:
        _move(robot, st, gxy[0], gxy[1], HOVER_Z, yaw, 1.0, settle=4)
        out["path"] = path
        return out
    out["holding"] = True
    off = np.array([XOFF, YOFF])
    f = robot.now()
    sp = np.array([float(f.tcp[0]), float(f.tcp[1]), float(f.tcp[2])])
    model = None
    kstar = None
    tries = 0
    wait = 0
    rel = None
    last_fit = -99
    while st["k"] < 1300 and tries < 5:
        k = st["k"]
        if model is None or k - last_fit >= 4:
            m2 = _model(st, path)
            last_fit = k
            if m2 is not None:
                model = m2
        if model is None:
            wait += 1
            if wait > 160:
                break
            # hover (rising to carry height) and keep observing
            sp[2] = min(LIFT_Z, sp[2] + 0.006)
            _step(robot, st, sp[0], sp[1], sp[2], yaw, -1.0)
            continue
        if kstar is None or kstar - k < REL_LEAD:
            kstar = _plan(model, k, sp[:2], off)
        G = _pred(model, kstar) + off
        d = G - sp[:2]
        n = float(np.linalg.norm(d))
        if n > V_XY:
            d = d * (V_XY / n)
        sp[:2] = sp[:2] + d
        tcp = robot.now().tcp
        err = math.hypot(float(tcp[0]) - G[0], float(tcp[1]) - G[1])
        if kstar - k <= 11 and n < 0.012:
            sp[2] = max(REL_Z, sp[2] - 0.007)
        else:
            sp[2] = max(CARRY_Z, sp[2] - 0.006) if sp[2] > CARRY_Z else min(CARRY_Z, sp[2] + 0.006)
        if kstar - k <= REL_LEAD:
            if err < 0.008 and float(tcp[2]) < REL_Z + 0.012:
                rel = [float(G[0]), float(G[1]), float(err), int(kstar - k)]
                break
            tries += 1
            kstar = None
            continue
        _step(robot, st, sp[0], sp[1], sp[2], yaw, -1.0)
    if rel is None:
        # fall back: put the cube down where the target was last seen
        tgt = st["raw"][-1][1:] if st["raw"] else [sp[0] - XOFF, sp[1] - YOFF]
        G = np.array(tgt) + off
        _move(robot, st, G[0], G[1], CARRY_Z, yaw, -1.0, settle=5)
        _move(robot, st, G[0], G[1], REL_Z, yaw, -1.0, vmax=0.007, settle=5)
        rel = [float(G[0]), float(G[1]), -1.0, -1]
        out["fallback"] = True
    _hold(robot, st, rel[0], rel[1], float(robot.now().tcp[2]), yaw, 1.0, 6)
    out["released"] = True
    ok, disp, dist, cube, tgt = _verify(robot, st, rel[0], rel[1], yaw, model, color)
    out["placed_ok"] = bool(ok)
    out["release"] = rel
    out["cube"] = cube[:3] if cube else [rel[0] - XOFF, rel[1] - YOFF, 0.04]
    out["target_speed"] = disp
    out["cube_target_dist"] = dist
    out["fit"] = st["fit"]
    out["tries"] = tries
    out["steps"] = st["k"]
    newp = st["new_path"] if st["new_path"] is not None else path
    out["path"] = newp
    return out


def act_press(robot, x, y):
    """Close the gripper, go above button TCP point (x, y), press down until contact, then lift."""
    st = _new_state()
    f = robot.now()
    yaw = float(f.tcp[5])
    if f.tcp[2] < HOVER_Z - 0.02:
        _move(robot, st, f.tcp[0], f.tcp[1], HOVER_Z, yaw, -1.0)
    _hold(robot, st, f.tcp[0], f.tcp[1], max(HOVER_Z, float(f.tcp[2])), yaw, -1.0, 8)
    _move(robot, st, x, y, HOVER_Z, yaw, -1.0)
    _move(robot, st, x, y, 0.06, yaw, -1.0, vmax=0.010)
    z = _descend_until(robot, st, x, y, PRESS_Z_MIN, yaw, -1.0, vmax=0.006)
    _hold(robot, st, x, y, max(PRESS_Z_MIN, z - 0.01), yaw, -1.0, 6)
    _move(robot, st, x, y, HOVER_Z, yaw, -1.0, vmax=0.010)
    return {"pressed_z": z, "tcp": [float(v) for v in robot.now().tcp]}


def act_observe(robot):
    """Move to the high home viewpoint (gripper open) so the wrist camera sees the whole table."""
    st = _new_state()
    f = robot.now()
    if f.tcp[2] < HOVER_Z - 0.02:
        _move(robot, st, f.tcp[0], f.tcp[1], HOVER_Z, float(f.tcp[5]), 1.0)
    _move(robot, st, HOME[0], HOME[1], HOME[2], 0.0, 1.0, tol=0.01)
    _hold(robot, st, HOME[0], HOME[1], HOME[2], 0.0, 1.0, 5)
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


def _parse_last(last):
    """Read the previous act result (a 'tool -> json' string or dict) into a small dict."""
    out = {"tool": None}
    if isinstance(last, dict):
        out.update(last)
        return out
    if not isinstance(last, str):
        return out
    s = last
    out["tool"] = s.split(" -> ")[0].strip()
    for key in ("holding", "released", "placed_ok"):
        tag = '"' + key + '": '
        i = s.find(tag)
        if i >= 0:
            out[key] = s[i + len(tag):i + len(tag) + 4] == "true"
    for key in ("path", "cube", "release"):
        tag = '"' + key + '": ['
        i = s.find(tag)
        if i >= 0:
            j = s.find("]", i)
            vals = []
            for tok in s[i + len(tag):j].split(","):
                tok = tok.strip()
                if tok and tok != "null":
                    vals.append(float(tok))
            out[key] = vals
    out["error"] = ("error:" in s[:200]) or ("the tool failed" in s[:300])
    return out


def perceive_decide(obs, goal, memory, last):
    """Stage machine: pick goal-coloured cube and place it on the (moving) target, N times (N from the goal),
    then press the button.  Perception: wrist / front RGB-D back-projected to world."""
    m = dict(memory)
    color, n = _parse_goal(goal)
    f = obs.current
    stage = m.get("stage") or "start"
    done = int(m.get("placed") or 0)
    fails = int(m.get("fails") or 0)
    L = _parse_last(last)
    print("[decide] step", getattr(f, "step", None), "stage", stage, "placed", done, "fails", fails,
          "last", (str(last)[:700] if last is not None else None))
    det = _detect(f, color, near=None)
    if det["target"] is not None:
        m["target"] = det["target"]
    if det["button"] is not None and m.get("button") is None:
        m["button"] = det["button"]
    m["n_required"] = n
    cur_yaw = float(f.tcp[5])
    act = None

    if stage == "cycle":
        if L.get("path"):
            if len(L["path"]) >= 7:
                m["path"] = L["path"][:7]
        if not L.get("holding"):
            fails += 1
        elif L.get("released"):
            if L.get("placed_ok"):
                done += 1
            else:
                fails += 1
            if L.get("cube"):
                m["last_cube"] = L["cube"][:3]
        stage = "start"
    elif stage == "pressing":
        fails += 1
        if fails < 12:
            stage = "start"
        else:
            stage = "observing"

    if done >= n:
        btn = m.get("button")
        if btn is None:
            m["stage"] = "observing"
            act = {"tool": "act_observe", "args": {}}
        else:
            m["stage"] = "pressing"
            act = {"tool": "act_press", "args": {"x": btn[0] + XOFF, "y": btn[1] + YOFF}}
    else:
        near = m.get("last_cube")
        cube, cyaw = None, None
        if near is not None:
            d2 = _detect(f, color, near=near)
            if d2["cube"] is not None:
                cube, cyaw = d2["cube"], d2["cube_yaw"]
        if cube is None:
            cube, cyaw = det["cube"], det["cube_yaw"]
        if cube is None and near is not None and stage == "observing":
            cube, cyaw = near, None
        if cube is None:
            m["stage"] = "observing"
            act = {"tool": "act_observe", "args": {}}
        else:
            yaw = _choose_yaw(cyaw, cur_yaw) if cyaw is not None else float(m.get("grasp_yaw") or _wrap90(cur_yaw))
            m["grasp_yaw"] = yaw
            m["last_cube"] = [float(cube[0]), float(cube[1]), float(cube[2]) if len(cube) > 2 else 0.04]
            m["stage"] = "cycle"
            act = {"tool": "act_pick_place", "args": {"x": cube[0] + XOFF, "y": cube[1] + YOFF, "yaw": yaw,
                                                      "path": m.get("path"), "color": color}}
    m["placed"] = done
    m["fails"] = fails
    keys = ["stage", "placed", "fails", "n_required", "target", "button", "last_cube", "grasp_yaw", "path"]
    return {"memory": {k: m.get(k) for k in keys}, "act": act}
