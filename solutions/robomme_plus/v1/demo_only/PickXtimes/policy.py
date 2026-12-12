"""PickXtimes (RoboMME-Plus) policy.

Pick the goal-coloured cube, put it on the purple target N times (N from the goal text), then press the button.
In Plus medium/hard episodes the target slides along a closed elliptical orbit and freezes when the cube is released
on it; it resumes when the cube is lifted.  Perception is RGB-D back-projection; the orbit (centre, two amplitude
vectors, angular rate per frame) is fitted from observed target tracks and kept in memory; the place action
intercepts the target at a predicted orbit point and releases when the predicted target reaches the held cube.
"""

WRIST_DX = -0.005      # TCP x minus wrist-perceived cube-top centre x at expert grasps (22 grasps, 3 demos)
FRONT_DX = -0.008      # same for the front camera
CUBE_DX = 0.005        # held cube centre = TCP + CUBE_DX in x (inverse of WRIST_DX)
BUTTON_DX = -0.006     # expert press TCP x minus perceived button centre x
HOVER_Z = 0.15
CARRY_Z = 0.12
GRASP_Z = 0.02
REL_Z = 0.036          # TCP height at release (cube bottom ~16 mm, target top ~9 mm); expert released at 32-44 mm
STATIC_REL_Z = 0.034
PRESS_Z_MIN = 0.004
HOME = (-0.06, 0.0, 0.52)
LEAD = 1.5             # target freezes ~1-2 frames after the open command (demo evidence)
VXY = 0.011            # setpoint speed per step (m)
VZ = 0.009
COUNT_WORDS = {"once": 1, "one": 1, "twice": 2, "two": 2, "three": 3, "thrice": 3, "four": 4, "five": 5,
               "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
MEM_KEYS = ["stage", "placed", "fails", "n_required", "target", "button", "last_cube", "grasp_yaw",
            "orbit", "omega", "moving", "presses"]


# ----------------------------------------------------------------------------------------------- parsing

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
        if w in ("twice", "thrice", "once") and "times" not in words:
            n = COUNT_WORDS[w]
    return color, max(1, n)


def _flag(last, key):
    """True/False/None for '"key": true/false' inside the previous outcome text."""
    if last is None:
        return None
    if isinstance(last, dict):
        v = last.get(key)
        return None if v is None else bool(v)
    s = str(last).replace(" ", "")
    if ('"' + key + '":true') in s:
        return True
    if ('"' + key + '":false') in s:
        return False
    return None


# ----------------------------------------------------------------------------------------------- perception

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
        return (r > 150) & (g > 150) & (b < 60)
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
            if not sel.any():
                break
            c = rem[sel, :2].mean(0)
        sel = np.linalg.norm(rem[:, :2] - c, axis=1) < rad
        if best is None or sel.sum() > len(best):
            best = rem[sel]
        rem = rem[~sel]
        if best is not None and len(best) > len(rem):
            break
    return best


def _wrap90(a):
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def _ang(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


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


def _circle_fit(xy):
    if len(xy) < 5:
        return None, 0.0
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    s = np.linalg.lstsq(A, b, rcond=None)[0]
    r2 = float(s[2] + s[0] ** 2 + s[1] ** 2)
    if r2 <= 0:
        return None, 0.0
    return [float(s[0]), float(s[1])], math.sqrt(r2)


def _target_center(frame, cams=("front", "wrist")):
    """World xy of the purple target centre (ring circle fit), or None."""
    for cam in cams:
        rgb = getattr(frame, cam + "_rgb", None)
        if rgb is None:
            continue
        m = _color_mask(rgb, "target")
        if int(m.sum()) < 15:
            continue
        P = _backproject(frame, cam, m)
        if len(P) < 15:
            continue
        P = P[(P[:, 2] > -0.02) & (P[:, 2] < 0.03) & (P[:, 0] > -0.5)]
        if len(P) < 15:
            continue
        if len(P) > 1200:
            P = P[::(len(P) // 1200) + 1]
        C = _largest_cluster(P, 0.05)
        if C is None or len(C) < 15:
            continue
        c, r = _circle_fit(C[:, :2])
        if c is None or r < 0.027 or r > 0.034:
            continue
        return c
    return None


def _detect_cube(frame, color, near=None, near_rad=0.08):
    """TCP grasp point [x, y], top z and yaw of the goal-colour cube resting on the table (not in the gripper)."""
    for cam, dx in (("wrist", WRIST_DX), ("front", FRONT_DX)):
        rgb = getattr(frame, cam + "_rgb", None)
        if rgb is None:
            continue
        m = _color_mask(rgb, color)
        if int(m.sum()) < 15:
            continue
        P = _backproject(frame, cam, m)
        if len(P) == 0:
            continue
        P = P[(P[:, 2] > -0.02) & (P[:, 2] < 0.07) & (P[:, 0] > -0.5)]
        if near is not None and len(P):
            P = P[np.linalg.norm(P[:, :2] - np.asarray(near[:2], dtype=float), axis=1) < near_rad]
        if len(P) < 15:
            continue
        if len(P) > 3000:
            P = P[::(len(P) // 3000) + 1]
        C = _largest_cluster(P, 0.035)
        if C is None or len(C) < 15:
            continue
        top = C[C[:, 2] > C[:, 2].max() - 0.006]
        if len(top) < 8:
            continue
        return {"xy": [float(top[:, 0].mean()) + dx, float(top[:, 1].mean())], "z": float(C[:, 2].max()),
                "yaw": float(_yaw_square(top[:, :2])), "cam": cam}
    return None


def _obstacles(frame, color):
    """Centres [x, y] of other coloured cubes (front view) that the held cube must not be lowered onto."""
    out = []
    rgb = getattr(frame, "front_rgb", None)
    if rgb is None:
        return out
    for c in ("red", "green", "blue", "yellow"):
        if c == color:
            continue
        m = _color_mask(rgb, c)
        if int(m.sum()) < 15:
            continue
        P = _backproject(frame, "front", m)
        P = P[(P[:, 2] > 0.005) & (P[:, 2] < 0.07) & (P[:, 0] > -0.5)] if len(P) else P
        rem = P
        for _ in range(3):
            if len(rem) < 15:
                break
            C = _largest_cluster(rem, 0.035)
            if C is None or len(C) < 15:
                break
            out.append([float(C[:, 0].mean()), float(C[:, 1].mean())])
            keep = np.linalg.norm(rem[:, :2] - C[:, :2].mean(0), axis=1) > 0.04
            rem = rem[keep]
    return out


def _detect_button(frame):
    for cam in ("wrist", "front"):
        rgb = getattr(frame, cam + "_rgb", None)
        if rgb is None:
            continue
        m = _color_mask(rgb, "gray")
        P = _backproject(frame, cam, m)
        P = P[(P[:, 2] > 0.02) & (P[:, 2] < 0.06) & (P[:, 0] > -0.45)] if len(P) else P
        if len(P) >= 30:
            if len(P) > 3000:
                P = P[::(len(P) // 3000) + 1]
            C = _largest_cluster(P, 0.05)
            if C is not None and len(C) >= 30:
                c = (C[:, :2].min(0) + C[:, :2].max(0)) / 2
                span = np.ptp(C[:, :2], 0)
                if span.max() < 0.07:
                    return [float(c[0]), float(c[1])]
    return None


# ----------------------------------------------------------------------------------------------- orbit model

def _moving_flags(ts, P):
    n = len(ts)
    mv = [False] * n
    for i in range(n):
        j = max(0, i - 3)
        if i == j:
            continue
        dt = float(ts[i] - ts[j])
        if dt <= 0 or dt > 40:
            continue
        dd = float(np.linalg.norm(P[i] - P[j]))
        mv[i] = dd / dt > 0.001 and dd > 0.004
    if n > 1 and mv[1]:
        mv[0] = True
    return mv


def _last_run(ts, mv):
    """Index range [a, b) of the last run of moving samples (single still glitches tolerated)."""
    n = len(ts)
    b = n
    while b > 0 and not mv[b - 1]:
        b -= 1
    if b == 0:
        return 0, 0
    a = b - 1
    while a > 0:
        if mv[a - 1] and ts[a] - ts[a - 1] <= 20:
            a -= 1
        elif a >= 2 and mv[a - 2] and ts[a] - ts[a - 2] <= 20:
            a -= 2
        else:
            break
    return a, b


def _fit_orbit(ts, P):
    """Fit p(t) = c + a cos(w t) + b sin(w t). Returns (orbit [[c],[a],[b]], w, rms) or None."""
    ts = np.asarray(ts, dtype=float)
    P = np.asarray(P, dtype=float)
    if len(ts) < 20 or ts[-1] - ts[0] < 45 or float(np.ptp(P, 0).max()) < 0.03:
        return None
    t0 = ts[0]
    tt = ts - t0
    best = None
    for w in np.arange(0.004, 0.2, 0.0005):
        A = np.c_[np.ones(len(tt)), np.cos(w * tt), np.sin(w * tt)]
        s = np.linalg.lstsq(A, P, rcond=None)[0]
        r = float(((A @ s - P) ** 2).sum())
        if best is None or r < best[0]:
            best = (r, float(w), s)
    w0 = best[1]
    for w in np.arange(w0 - 0.0006, w0 + 0.0006, 0.00002):
        A = np.c_[np.ones(len(tt)), np.cos(w * tt), np.sin(w * tt)]
        s = np.linalg.lstsq(A, P, rcond=None)[0]
        r = float(((A @ s - P) ** 2).sum())
        if r < best[0]:
            best = (r, float(w), s)
    rms = math.sqrt(best[0] / len(tt))
    s = best[2]
    orbit = [[float(s[0, 0]), float(s[0, 1])], [float(s[1, 0]), float(s[1, 1])], [float(s[2, 0]), float(s[2, 1])]]
    if 2 * math.pi / best[1] > 6 * (ts[-1] - ts[0]):
        return None  # less than 1/6 of a period observed: extrapolation unreliable
    return orbit, best[1], rms


def _orbit_ok(orbit, omega):
    if orbit is None or omega is None:
        return False
    try:
        return len(orbit) == 3 and all(len(v) == 2 for v in orbit) and float(omega) > 0
    except (TypeError, ValueError):
        return False


def _opos(orbit, th):
    c, a, b = orbit
    return np.array([c[0] + a[0] * math.cos(th) + b[0] * math.sin(th),
                     c[1] + a[1] * math.cos(th) + b[1] * math.sin(th)])


def _phase(orbit, omega, samples, t_ref):
    """Orbit angle at time t_ref best explaining samples [(t, x, y)]; returns (theta, rms)."""
    c, a, b = orbit
    S = np.asarray(samples, dtype=float)
    dt = S[:, 0] - t_ref
    best = None
    grid = np.linspace(0.0, 2 * math.pi, 720, endpoint=False)
    for it in range(2):
        th = grid[:, None] + omega * dt[None, :]
        px = c[0] + a[0] * np.cos(th) + b[0] * np.sin(th)
        py = c[1] + a[1] * np.cos(th) + b[1] * np.sin(th)
        e = ((px - S[None, :, 1]) ** 2 + (py - S[None, :, 2]) ** 2).mean(1)
        k = int(np.argmin(e))
        best = (float(grid[k]), math.sqrt(float(e[k])))
        grid = best[0] + np.linspace(-0.01, 0.01, 41)
    return best


# ----------------------------------------------------------------------------------------------- motion helpers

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


# ----------------------------------------------------------------------------------------------- actions

def act_pick(robot, x, y, yaw, color="green"):
    """Pick the cube whose TCP grasp point is (x, y) with gripper yaw (rad): hover, re-detect the cube with the
    wrist camera, descend, close, lift to carry height. Returns finger widths and whether something is held."""
    f = robot.now()
    if f.tcp[2] < CARRY_Z - 0.02:
        _move(robot, f.tcp[0], f.tcp[1], CARRY_Z + 0.02, float(f.tcp[5]), 1.0)
    _move(robot, x, y, HOVER_Z, yaw, 1.0)
    refined = False
    d = _detect_cube(robot.now(), color, near=[x - WRIST_DX, y], near_rad=0.06)
    if d is not None and d["cam"] == "wrist" and np.linalg.norm(np.array(d["xy"]) - np.array([x, y])) < 0.05:
        x, y = d["xy"]
        yaw = _choose_yaw(d["yaw"], yaw)
        refined = True
        _move(robot, x, y, HOVER_Z, yaw, 1.0, settle=10)
    _move(robot, x, y, GRASP_Z + 0.03, yaw, 1.0, vmax=0.010)
    _move(robot, x, y, GRASP_Z, yaw, 1.0, vmax=0.006, tol=0.003)
    _hold(robot, x, y, GRASP_Z, yaw, -1.0, 12)
    _move(robot, x, y, CARRY_Z, yaw, -1.0, vmax=0.010, settle=5)
    fw = [float(v) for v in robot.now().fingers]
    return {"fingers": fw, "holding": bool(sum(fw) > 0.01), "refined": refined, "yaw": float(yaw),
            "tcp": [float(v) for v in robot.now().tcp]}


def act_place(robot, x, y, yaw, orbit=None, omega=0.0, avoid=None):
    """Put the held cube on the target. (x, y): last seen target centre (world). orbit [[cx,cy],[ax,ay],[bx,by]] and
    omega (rad/frame) describe a moving target p = c + a cos(th) + b sin(th); None for a static target.
    Moving: track the target live, ambush it at a predicted orbit point at release height, open when the predicted
    target (LEAD frames ahead) is closest to the cube. Static: lower onto the target centre and open.
    avoid: optional [[x, y], ...] obstacle centres (other cubes, button) kept >= 6 cm from the ambush point.
    The gripper keeps its current measured yaw (yaw argument is informational).
    Returns released, target_stopped (target motionless after release), and diagnostics."""
    f0 = robot.now()
    sp = np.asarray(f0.tcp[:3], dtype=float).copy()
    cyaw = float(f0.tcp[5])
    model = (orbit, float(omega)) if _orbit_ok(orbit, omega) else None
    hist = []
    phist = []   # unoccluded samples used for the orbit phase
    static_xy = np.array([float(x), float(y)])
    plan = None
    th_ref = None
    t_ref = 0
    released = False
    mode = "moving" if model is not None else "static"
    replans = 0
    still_count = 0
    still_ok = False
    static_wait = 0
    learn_t = 0
    info = {"mode0": mode}
    obst = []
    if isinstance(avoid, (list, tuple)):
        for o in avoid:
            if isinstance(o, (list, tuple)) and len(o) >= 2:
                obst.append([float(o[0]), float(o[1])])
    for _ in range(1300):
        f = robot.now()
        t = len(robot.frames())
        tcp = np.asarray(f.tcp[:3], dtype=float)
        cube = tcp[:2] + np.array([CUBE_DX, 0.0])
        c = _target_center(f)
        if c is not None:
            keep = True
            if mode == "static" and float(np.linalg.norm(tcp[:2] - static_xy)) < 0.04 and still_ok:
                keep = float(np.linalg.norm(static_xy - np.asarray(c))) < 0.004
            if keep:
                hist.append((t, c[0], c[1]))   # all detections: freeze / motion checks and learning
            pk = float(np.linalg.norm(cube - np.asarray(c))) > 0.06 or tcp[2] > 0.09 or not phist
            if model is not None and th_ref is not None:
                pr = _opos(model[0], th_ref + model[1] * (t - t_ref))
                pk = pk and float(np.linalg.norm(pr - np.asarray(c))) < 0.012
            if pk:
                phist.append((t, c[0], c[1]))   # unoccluded, model-consistent samples for the phase
        recent = [h for h in hist if t - h[0] <= 20][-8:]
        precent = [h for h in phist if t - h[0] <= 30][-8:]
        live_still = None
        if len(recent) >= 4 and recent[-1][0] - recent[0][0] >= 4:
            dd = math.hypot(recent[-1][1] - recent[0][1], recent[-1][2] - recent[0][2])
            v = dd / (recent[-1][0] - recent[0][0])
            if v < 0.0006:
                live_still = True
            elif v > 0.001 and dd > 0.01:
                live_still = False
        if live_still is not None:
            still_count = still_count + 1 if live_still else 0
            if live_still:
                still_ok = True
        if mode == "moving" and still_count >= 6:
            mode = "static"   # target froze: place on where it is
            static_xy = np.median(np.asarray(recent)[:, 1:], 0)
        if mode == "static" and live_still is False:
            still_ok = False
            mode = "learn" if model is None else "moving"
            learn_t = t
        if mode == "learn" and t - learn_t > 260:
            mode = "static"   # could not fit an orbit: fall back to the latest observed position
            info["learn_timeout"] = True
        if mode == "learn" and len(hist) >= 20 and len(hist) % 4 == 0:
            H = np.asarray(hist[-200:], dtype=float)
            mv = _moving_flags(H[:, 0], H[:, 1:])
            a, b = _last_run(H[:, 0], mv)
            fit = _fit_orbit(H[a:b, 0], H[a:b, 1:]) if b - a >= 20 else None
            if fit is not None and fit[2] < 0.003:
                model = (fit[0], fit[1])
                info["learned_omega"] = fit[1]
                info["learned_orbit"] = fit[0]
                mode = "moving"
        goal = None
        grip_open = False
        if mode == "moving":
            orb, w = model
            if precent:
                th_ref, prms = _phase(orb, w, precent, t)
                t_ref = t
                info["phase_rms"] = prms
            if th_ref is None and t > 80:
                goal = np.array([orb[0][0], orb[0][1], HOVER_Z])   # target unseen: look from above the orbit
                if t > 300:
                    info["target_unseen"] = True
                    break
            if th_ref is not None:
                th_now = th_ref + w * (t - t_ref)
                if plan is not None and t > plan[1] + 6:
                    plan = None
                    replans += 1
                if plan is None:
                    period = int(2 * math.pi / w) + 2
                    for clear in (0.06, 0.0):
                        for L in range(6, period + 40):
                            P = _opos(orb, th_now + w * L)
                            if clear > 0 and any(math.hypot(P[0] - o[0], P[1] - o[1]) < clear for o in obst):
                                continue
                            g = P - np.array([CUBE_DX, 0.0])
                            need = float(np.linalg.norm(g - sp[:2])) / VXY + max(0.0, sp[2] - REL_Z) / VZ + 7 + LEAD
                            if need <= L:
                                plan = (P, t + L)
                                break
                        if plan is not None:
                            break
                if plan is not None:
                    g = plan[0] - np.array([CUBE_DX, 0.0])
                    near = float(np.linalg.norm(g - sp[:2])) < 0.03
                    goal = np.array([g[0], g[1], REL_Z if near else max(CARRY_Z, min(sp[2], HOVER_Z))])
                    arrived = abs(tcp[2] - REL_Z) < 0.006 and float(np.linalg.norm(tcp[:2] - g)) < 0.008
                    if arrived:
                        d0 = float(np.linalg.norm(_opos(orb, th_now + w * LEAD) - cube))
                        d1 = float(np.linalg.norm(_opos(orb, th_now + w * (LEAD + 1)) - cube))
                        if (d0 <= d1 and d0 < 0.010) or d0 < 0.003:
                            grip_open = True
                            info["pred_offset"] = d0
        elif mode == "learn":
            goal = np.array([sp[0], sp[1], max(CARRY_Z, sp[2])])
        else:  # static
            far = float(np.linalg.norm(tcp[:2] - static_xy)) > 0.04
            if recent and (far or not still_ok):
                static_xy = np.median(np.asarray(recent)[:, 1:], 0)
            g = static_xy - np.array([CUBE_DX, 0.0])
            near = float(np.linalg.norm(g - sp[:2])) < 0.01
            goal = np.array([g[0], g[1], STATIC_REL_Z if near else max(CARRY_Z, min(sp[2], HOVER_Z))])
            if abs(tcp[2] - STATIC_REL_Z) < 0.005 and float(np.linalg.norm(tcp[:2] - g)) < 0.004:
                static_wait += 1
                if still_ok or static_wait > 60:
                    grip_open = True
                    info["pred_offset"] = float(np.linalg.norm(static_xy - cube))
        if grip_open:
            released = True
            info["release_tcp"] = [float(v) for v in tcp]
            break
        if goal is None:
            goal = sp.copy()
        dxy = goal[:2] - sp[:2]
        n = float(np.linalg.norm(dxy))
        if n > VXY:
            dxy = dxy * (VXY / n)
        dz = max(-VZ, min(VZ, goal[2] - sp[2]))
        sp = np.array([sp[0] + dxy[0], sp[1] + dxy[1], sp[2] + dz])
        robot.step(sp[0], sp[1], sp[2], math.pi, 0.0, cyaw, -1.0)
    stopped = None
    if released:
        post = []
        for k in range(8):
            robot.step(sp[0], sp[1], sp[2], math.pi, 0.0, cyaw, 1.0)
            c = _target_center(robot.now())
            if c is not None:
                post.append((len(robot.frames()), c[0], c[1]))
        for k in range(30):
            sp = np.array([sp[0], sp[1], min(HOVER_Z, sp[2] + 0.01)])
            robot.step(sp[0], sp[1], sp[2], math.pi, 0.0, cyaw, 1.0)
            c = _target_center(robot.now())
            if c is not None:
                post.append((len(robot.frames()), c[0], c[1]))
            if sp[2] >= HOVER_Z - 1e-6 and float(robot.now().tcp[2]) > HOVER_Z - 0.01:
                break
        tail = [p for p in post if p[0] >= post[-1][0] - 15] if post else []
        if len(tail) >= 4 and tail[-1][0] - tail[0][0] >= 4:
            dd = math.hypot(tail[-1][1] - tail[0][1], tail[-1][2] - tail[0][2]) / (tail[-1][0] - tail[0][0])
            stopped = bool(dd < 0.0006)
            info["target_after"] = [tail[-1][1], tail[-1][2]]
    fw = [float(v) for v in robot.now().fingers]
    return {"released": released, "target_stopped": stopped, "mode": mode, "replans": replans,
            "holding": bool(sum(fw) > 0.01) and not released, "frames": len(robot.frames()), **info}


def act_press(robot, x, y):
    """Close the gripper, go above button TCP point (x, y), refine on the wrist view, press down until contact, lift."""
    f = robot.now()
    yaw = float(f.tcp[5])
    if f.tcp[2] < HOVER_Z - 0.02:
        _move(robot, f.tcp[0], f.tcp[1], HOVER_Z, yaw, -1.0)
    _hold(robot, f.tcp[0], f.tcp[1], max(HOVER_Z, float(f.tcp[2])), yaw, -1.0, 6)
    _move(robot, x, y, HOVER_Z, yaw, -1.0)
    b = _detect_button(robot.now())
    if b is not None and math.hypot(b[0] + BUTTON_DX - x, b[1] - y) < 0.04:
        x, y = b[0] + BUTTON_DX, b[1]
        _move(robot, x, y, HOVER_Z, yaw, -1.0, settle=10)
    _move(robot, x, y, 0.07, yaw, -1.0, vmax=0.010)
    z = _descend_until(robot, x, y, PRESS_Z_MIN, yaw, -1.0, vmax=0.006)
    _hold(robot, x, y, max(PRESS_Z_MIN, z - 0.01), yaw, -1.0, 6)
    _move(robot, x, y, HOVER_Z, yaw, -1.0, vmax=0.010)
    return {"pressed_z": z, "tcp": [float(v) for v in robot.now().tcp]}


def act_observe(robot):
    """Move to the high home viewpoint (gripper open) so both cameras see the whole table; hold a few frames."""
    f = robot.now()
    if f.tcp[2] < HOVER_Z - 0.02:
        _move(robot, f.tcp[0], f.tcp[1], HOVER_Z, float(f.tcp[5]), 1.0)
    _move(robot, HOME[0], HOME[1], HOME[2], 0.0, 1.0, tol=0.01)
    _hold(robot, HOME[0], HOME[1], HOME[2], 0.0, 1.0, 20)
    return {"tcp": [float(v) for v in robot.now().tcp]}


def act_wait(robot, n=40):
    """Hold the current pose with the gripper state unchanged for n steps (lets the target be observed moving)."""
    f = robot.now()
    g = -1.0 if sum(float(v) for v in f.fingers) < 0.07 else 1.0
    _hold(robot, f.tcp[0], f.tcp[1], f.tcp[2], float(f.tcp[5]), g, int(max(1, min(200, n))))
    return {"tcp": [float(v) for v in robot.now().tcp]}


# ----------------------------------------------------------------------------------------------- decision

def _target_track(frames):
    """[(t, x, y)] target detections; t = frame index within this observation batch."""
    n = len(frames)
    stride = 1 if n <= 400 else (n // 400) + 1
    out = []
    for i in range(0, n, stride):
        c = _target_center(frames[i])
        if c is not None:
            out.append((float(i), c[0], c[1]))
    if n > 1 and (n - 1) % stride != 0:
        c = _target_center(frames[n - 1])
        if c is not None:
            out.append((float(n - 1), c[0], c[1]))
    return out


def perceive_decide(obs, goal, memory, last):
    """Stage machine: pick goal-colour cube -> place on (possibly moving) target, N times (goal text), then press the
    button. Memory keeps progress, the last target/button/cube positions and the fitted target orbit."""
    m = {k: memory.get(k) for k in MEM_KEYS}
    color, n = _parse_goal(goal)
    frames = [fr for fr in obs.frames if getattr(fr, "phase", "") != "demo"]
    if not frames:
        frames = [obs.current]
    f = frames[-1]
    stage = m["stage"] if m["stage"] else "start"
    done = int(m["placed"] or 0)
    fails = int(m["fails"] or 0)
    presses = int(m["presses"] or 0)
    moving = bool(m["moving"]) if m["moving"] is not None else False
    m["n_required"] = n

    # ---- target track, motion and orbit model
    track = _target_track(frames)
    still_tail = None
    if track:
        m["target"] = [track[-1][1], track[-1][2]]
        T = np.asarray(track, dtype=float)
        mv = _moving_flags(T[:, 0], T[:, 1:])
        a, b = _last_run(T[:, 0], mv)
        if b - a >= 8 and T[b - 1, 0] - T[a, 0] >= 10:
            moving = True
        if b - a >= 20:
            fit = _fit_orbit(T[a:b, 0], T[a:b, 1:])
            if fit is not None and fit[2] < 0.003:
                old_ok = _orbit_ok(m["orbit"], m["omega"])
                span = T[b - 1, 0] - T[a, 0]
                if not old_ok or span >= 60:
                    m["orbit"], m["omega"] = fit[0], fit[1]
        tail = [p for p in track if p[0] >= track[-1][0] - 12]
        if len(tail) >= 4 and tail[-1][0] - tail[0][0] >= 6:
            v = math.hypot(tail[-1][1] - tail[0][1], tail[-1][2] - tail[0][2]) / (tail[-1][0] - tail[0][0])
            still_tail = v < 0.0006
    m["moving"] = moving
    if m["button"] is None:
        m["button"] = _detect_button(f)
    tgt = m["target"]
    btn = m["button"]
    cur_yaw = float(f.tcp[5])
    orbit_arg = m["orbit"] if (moving and _orbit_ok(m["orbit"], m["omega"])) else None
    omega_arg = float(m["omega"]) if orbit_arg is not None else 0.0

    def place_act():
        t = tgt if tgt is not None else [float(f.tcp[0]) - CUBE_DX, float(f.tcp[1])]
        y0 = m["grasp_yaw"] if m["grasp_yaw"] is not None else cur_yaw
        m["stage"] = "placing"
        avoid = _obstacles(f, color)
        if btn is not None:
            avoid.append([float(btn[0]), float(btn[1])])
        return {"tool": "act_place", "args": {"x": float(t[0]), "y": float(t[1]), "yaw": float(y0),
                                              "orbit": orbit_arg, "omega": omega_arg, "avoid": avoid}}

    act = None
    if stage == "picking":
        if _flag(last, "holding"):
            act = place_act()
        else:
            fails += 1
            stage = "start"
    elif stage == "placing":
        released = _flag(last, "released")
        stopped = _flag(last, "target_stopped")
        if released:
            ok = stopped is not False
            if stopped is None and still_tail is not None:
                ok = still_tail
            if not moving and tgt is not None:
                cd = _detect_cube(f, color, near=tgt, near_rad=0.05)
                ok = ok and cd is not None
            if ok:
                done += 1
            else:
                fails += 1
            m["last_cube"] = None   # the cube now lies where it was released; search the whole view
            stage = "start"
        elif _flag(last, "holding"):
            act = place_act()
        else:
            fails += 1
            stage = "start"
    elif stage == "pressing":
        presses += 1
        if presses < 4 and btn is not None:
            m["stage"] = "pressing"
            act = {"tool": "act_press", "args": {"x": btn[0] + BUTTON_DX, "y": btn[1]}}
        else:
            m["button"] = None
            stage = "observing"

    if act is None and stage in ("start", "observing"):
        if done >= n:
            if btn is None:
                btn = _detect_button(f)
                m["button"] = btn
            if btn is None:
                m["stage"] = "observing"
                act = {"tool": "act_observe", "args": {}}
            else:
                m["stage"] = "pressing"
                act = {"tool": "act_press", "args": {"x": btn[0] + BUTTON_DX, "y": btn[1]}}
        else:
            near = m["last_cube"]
            cube = None
            if near is not None:
                cube = _detect_cube(f, color, near=[near[0] - WRIST_DX, near[1]], near_rad=0.08)
            if cube is None:
                cube = _detect_cube(f, color)
            if cube is None:
                if stage == "observing" and near is not None:
                    m["stage"] = "picking"
                    yaw = _wrap90(cur_yaw)
                    m["grasp_yaw"] = yaw
                    act = {"tool": "act_pick", "args": {"x": float(near[0]), "y": float(near[1]),
                                                        "yaw": float(yaw), "color": color}}
                else:
                    m["stage"] = "observing"
                    act = {"tool": "act_observe", "args": {}}
            else:
                yaw = _choose_yaw(cube["yaw"], cur_yaw)
                m["last_cube"] = [cube["xy"][0], cube["xy"][1], cube["z"]]
                m["grasp_yaw"] = yaw
                m["stage"] = "picking"
                act = {"tool": "act_pick", "args": {"x": float(cube["xy"][0]), "y": float(cube["xy"][1]),
                                                    "yaw": float(yaw), "color": color}}
    if act is None:
        m["stage"] = "observing"
        act = {"tool": "act_observe", "args": {}}
    m["placed"] = done
    m["fails"] = fails
    m["presses"] = presses
    return {"memory": {k: m.get(k) for k in MEM_KEYS}, "act": act}
