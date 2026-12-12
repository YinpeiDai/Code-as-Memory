"""StopCube policy (RoboMME-Plus): watch the moving cube with the front RGB-D camera, count its
passes over the target disc online, hover just above the button and press so that the press
registers at the predicted closest approach of the N-th pass (N parsed from the goal)."""

ORDINALS = {"first": 1, "once": 1, "second": 2, "twice": 2, "third": 3, "thrice": 3, "fourth": 4,
            "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
            "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
            "eight": 8, "nine": 9, "ten": 10}

PRESS_XY_OFFSET = (-0.002, 0.003)   # press point minus perceived button-top centroid (prior policy)
APPROACH_Z = 0.075                  # via-point height above the button after the fast approach
HOVER_Z = 0.062                     # low hover: press registered at measured TCP z ~0.034-0.040
APPROACH_STEPS = 17
DESCENT_RATE = 0.012                # m per control step during the press
PRESS_FLOOR_Z = 0.0
PRESS_DELAY = 4.0                   # frames from trigger decision to press registration (R002: 81->85)
PASS_ENTER = 0.05                   # cube-target distance that opens a pass window
PASS_RADIUS = 0.03                  # a pass counts if its closest approach is below this
MAX_WAIT_STEPS = 1350


def _parse_count(goal):
    g = str(goal).lower().replace("-", " ")
    words = [w.strip(".,;:!?") for w in g.split()]
    for i, w in enumerate(words):
        if w == "time" or w == "times":
            if i > 0:
                p = words[i - 1]
                if p in ORDINALS:
                    return ORDINALS[p]
                digits = "".join(ch for ch in p if ch.isdigit())
                if digits:
                    return int(digits)
    for w in words:
        if w in ORDINALS and w not in ("one",):
            return ORDINALS[w]
    for w in words:
        digits = "".join(ch for ch in w if ch.isdigit())
        if digits and len(digits) == len(w.rstrip("stndrdth")) and int(digits) > 0:
            return int(digits)
    return 1


def _min_jerk(a, b, n):
    out = []
    for k in range(1, n + 1):
        u = k / float(n)
        s = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
        out.append([a[i] + (b[i] - a[i]) * s for i in range(len(a))])
    return out


def _stamp(frame, counter):
    s = getattr(frame, "step", None)
    try:
        v = float(s)
    except (TypeError, ValueError):
        return float(counter)
    if not math.isfinite(v):
        return float(counter)
    return v


def _fit_circle(P):
    A = np.stack([2 * P[:, 0], 2 * P[:, 1], np.ones(len(P))], 1)
    c = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
    cx = float(c[0])
    cy = float(c[1])
    R = math.sqrt(max(float(c[2]) + cx * cx + cy * cy, 1e-12))
    res = float(np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - R).max())
    return cx, cy, R, res


def _circle_tau(ts, ps, target):
    """Constant-curvature extrapolation: if the last 10 cube positions and the 10 ending 3 frames
    earlier both lie on the same small circle (radius < 0.09 m, residual < 1 mm, radii within 4 mm,
    centres within 4 mm), return (time offset, miss distance) of the closest approach along that
    circle at the recent angular rate; otherwise (None, None)."""
    if len(ts) < 13:
        return None, None
    T = np.asarray(ts[-13:], dtype=float)
    P = np.asarray(ps[-13:], dtype=float)
    if T[-1] - T[0] > 14.5:
        return None, None
    cx, cy, R, res = _fit_circle(P[3:])
    cx2, cy2, R2, res2 = _fit_circle(P[:10])
    if R > 0.09 or res > 0.001 or res2 > 0.001 or abs(R - R2) > 0.004 or math.hypot(cx - cx2, cy - cy2) > 0.004:
        return None, None
    ang = np.unwrap(np.arctan2(P[-6:, 1] - cy, P[-6:, 0] - cx))
    w = np.polyfit(T[-6:] - T[-1], ang, 1)
    u = np.arange(-1.0, 15.0, 0.05)
    a = w[1] + w[0] * u
    d = np.hypot(cx + R * np.cos(a) - target[0], cy + R * np.sin(a) - target[1])
    i = int(np.argmin(d))
    return float(u[i]), float(d[i])


def _predict_closest(ts, ps, target):
    """Predicted (time offset from the latest frame, miss distance) of the cube's closest approach
    to the target: mean of a linear (2-step velocity) and a quadratic (last 5 frames) extrapolation."""
    T = np.asarray(ts[-5:], dtype=float)
    P = np.asarray(ps[-5:], dtype=float)
    tg = np.asarray(target, dtype=float)
    if len(T) < 3:
        return None, None
    tc, mc = _circle_tau(ts, ps, target)
    if tc is not None:
        return tc, mc
    r = P[-1] - tg
    v = (P[-1] - P[-3]) / max(T[-1] - T[-3], 1e-6)
    vv = float(v @ v)
    if vv < 1e-6:
        return None, None
    tau_lin = -float(r @ v) / vv
    miss_lin = float(np.linalg.norm(r + tau_lin * v))
    if len(T) < 5:
        return tau_lin, miss_lin
    s = T - T[-1]
    M = np.stack([s * s, s, np.ones_like(s)], 1)
    cx = np.linalg.lstsq(M, P[:, 0], rcond=None)[0]
    cy = np.linalg.lstsq(M, P[:, 1], rcond=None)[0]
    u = np.arange(-1.0, 15.0, 0.05)
    X = cx[0] * u * u + cx[1] * u + cx[2]
    Y = cy[0] * u * u + cy[1] * u + cy[2]
    d = np.hypot(X - tg[0], Y - tg[1])
    i = int(np.argmin(d))
    tau_q = float(u[i])
    if abs(tau_q - tau_lin) > 2.5:
        return None, None
    return 0.5 * (tau_lin + tau_q), float(d[i])


def _closest_on_poly(T, P, q, vdir=None):
    """Closest point of polyline P (times T) to q, optionally only on segments heading along vdir.
    Returns (distance, interpolated time) or None."""
    best = None
    for i in range(len(T) - 1):
        a = np.asarray(P[i], dtype=float)
        ab = np.asarray(P[i + 1], dtype=float) - a
        L = float(ab @ ab)
        if L < 1e-10:
            continue
        if vdir is not None and float(ab @ vdir) <= 0:
            continue
        u = min(1.0, max(0.0, float((q - a) @ ab) / L))
        dd = float(np.linalg.norm(q - (a + u * ab)))
        if best is None or dd < best[0]:
            best = (dd, float(T[i]) + u * (float(T[i + 1]) - float(T[i])))
    return best


def _template_tau(st, target):
    """Time until the next target pass, from the cube's own earlier approaches to the target:
    match the current and 2-frames-earlier positions (same heading) onto the recorded path that
    ended at one of the last three passes (latest first; a back-and-forth path matches the pass
    before last), and rescale its remaining time by the current speed ratio. None if unusable."""
    passes = st["passes"]
    if not passes or len(st["ts"]) < 4:
        return None
    ps = [np.asarray(p, dtype=float) for p in st["ps"][-4:]]
    tt = st["ts"][-4:]
    if tt[-1] - tt[-3] > 2.5 or tt[-1] - tt[-2] > 1.5 or tt[-3] - tt[-4] > 1.5:
        return None
    for k in range(len(passes) - 1, max(-1, len(passes) - 4), -1):
        tl = passes[k][0]
        if k >= 1:
            W = 0.8 * (tl - passes[k - 1][0])
        else:
            W = min(tl - st["ts"][0], 40.0)
        if W < 4:
            continue
        T = []
        P = []
        for t, p in zip(st["ts"], st["ps"]):
            if tl - W <= t <= tl + 1.5:
                T.append(t)
                P.append(p)
        if len(T) < 4:
            continue
        m0 = _closest_on_poly(T, P, ps[-1], ps[-1] - ps[-2])
        m2 = _closest_on_poly(T, P, ps[-3], ps[-3] - ps[-4])
        if m0 is None or m2 is None or m0[0] > 0.012 or m2[0] > 0.012:
            continue
        rho = (m0[1] - m2[1]) / max(tt[-1] - tt[-3], 1e-6)
        if not (0.6 < rho < 1.6):
            continue
        return (tl - m0[1]) / rho
    return None


def _check_trigger(st, target, count, now_step):
    """Trigger record when the cube is on its count-th approach and its predicted closest
    approach is PRESS_DELAY steps away; otherwise None."""
    if len(st["passes"]) != count - 1 or len(st["ts"]) < 5 or st["ts"][-1] < now_step - 1.5:
        return None
    ps = st["ps"]
    d0 = math.hypot(ps[-1][0] - target[0], ps[-1][1] - target[1])
    d1 = math.hypot(ps[-2][0] - target[0], ps[-2][1] - target[1])
    if d0 > 0.15 or d0 >= d1:
        return None
    tau = None
    src = "template"
    if count >= 2:
        tau = _template_tau(st, target)
    if tau is None:
        src = "extrapolation"
        tau, miss = _predict_closest(st["ts"], ps, target)
        if tau is None or miss is None or miss > PASS_RADIUS:
            return None
    if PRESS_DELAY - 1.2 < tau <= PRESS_DELAY + 0.5:
        return {"step": st["ts"][-1], "tau": tau, "d": d0, "src": src}
    return None


def perceive_decide(obs, goal, memory, last):
    """Single-shot policy: run act_stop_cube once with N parsed from the goal, then hold."""
    n = _parse_count(goal)
    done = bool(memory.get("pressed")) if isinstance(memory, dict) else False
    if done and isinstance(last, str) and '"error"' in last:
        done = False          # perception failure before moving to press; retry
    mem = {"count": n, "pressed": True}
    if done:
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 60}}}
    return {"memory": mem, "act": {"tool": "act_stop_cube", "args": {"count": n}}}


def act_hold(robot, steps=60):
    """Hold the current TCP pose with the gripper closed for `steps` control steps."""
    f = robot.now()
    tcp = [float(v) for v in f.tcp]
    for _ in range(int(steps)):
        robot.step(tcp[0], tcp[1], tcp[2], tcp[3], tcp[4], tcp[5], -1.0)
    return {"held": int(steps)}


def act_stop_cube(robot, count=1):
    """Locate target disc and button (front RGB-D), move to a low hover over the button while
    tracking the cube and counting its passes over the target, then press so that the press
    registers at the predicted closest approach of the count-th pass."""
    f0 = robot.now()
    tcp0 = [float(v) for v in f0.tcp]
    rpy = tcp0[3:6]
    sc = _scene(f0.front_rgb, f0.front_depth, f0.front_K, f0.front_extrinsic)
    scans = 0
    while sc["button"] is None and scans < 30:
        robot.step(tcp0[0], tcp0[1], tcp0[2], rpy[0], rpy[1], rpy[2], -1.0)
        scans += 1
        fr = robot.now()
        sc = _scene(fr.front_rgb, fr.front_depth, fr.front_K, fr.front_extrinsic)
    if sc["button"] is None:
        return {"error": "button not found", "scans": scans}
    button = [float(sc["button"][0]), float(sc["button"][1])]
    press = [button[0] + PRESS_XY_OFFSET[0], button[1] + PRESS_XY_OFFSET[1]]
    target = None
    target_r = 0.035
    if sc["target"] is not None:
        target = [float(sc["target"][0]), float(sc["target"][1])]
        target_r = float(sc["target_r"])
    st = {"ts": [], "ps": [], "passes": [], "inzone": False, "dmin": 9.0, "tmin": 0.0, "n": 0}
    counter = [0]
    backlog = [f0] + robot.frames()

    def record(frames):
        for fr in frames:
            xy, npx = _cube_xy(fr.front_rgb, fr.front_depth, fr.front_K, fr.front_extrinsic, target, button,
                               target_r + 0.008)
            st["n"] += 1
            if xy is None:
                continue
            t = _stamp(fr, counter[0])
            st["ts"].append(t)
            st["ps"].append([xy[0], xy[1]])
            d = math.hypot(xy[0] - target[0], xy[1] - target[1])
            if d < PASS_ENTER:
                if not st["inzone"]:
                    st["inzone"] = True
                    st["dmin"] = d
                    st["tmin"] = t
                elif d < st["dmin"]:
                    st["dmin"] = d
                    st["tmin"] = t
            if st["inzone"] and (d >= PASS_ENTER or d > st["dmin"] + 0.02):
                if st["dmin"] < PASS_RADIUS:
                    j = st["ts"].index(st["tmin"])
                    lo = max(0, j - 2)
                    cp = _closest_on_poly(st["ts"][lo:j + 3], st["ps"][lo:j + 3], np.asarray(target))
                    tp = cp[1] if cp is not None else st["tmin"]
                    st["passes"].append([tp, st["dmin"]])
                st["inzone"] = False
                st["dmin"] = 9.0

    seen = [len(robot.frames())]

    def do_step(x, y, z):
        robot.step(x, y, z, rpy[0], rpy[1], rpy[2], -1.0)
        counter[0] += 1
        fr = robot.frames()
        new = fr[seen[0]:]
        seen[0] = len(fr)
        if not new:
            new = [robot.now()]
        if target is None:
            backlog.extend(new)
            return
        record(new)

    if target is not None:
        record(backlog)
    # 1. fast approach to a via point above the button, settle at the low hover, then wait;
    #    triggering is allowed as soon as the measured TCP is at the hover pose
    plan = _min_jerk(tcp0[:3], [press[0], press[1], APPROACH_Z], APPROACH_STEPS)
    plan += _min_jerk([press[0], press[1], APPROACH_Z], [press[0], press[1], HOVER_Z], 4)
    trig = None
    waited = 0
    while waited < MAX_WAIT_STEPS:
        if target is None:
            fr = robot.now()
            sc2 = _scene(fr.front_rgb, fr.front_depth, fr.front_K, fr.front_extrinsic)
            if sc2["target"] is not None:
                target = [float(sc2["target"][0]), float(sc2["target"][1])]
                target_r = float(sc2["target_r"])
                record(backlog)
        tcp = robot.now().tcp
        ready = (abs(float(tcp[2]) - HOVER_Z) < 0.005 and
                 math.hypot(float(tcp[0]) - press[0], float(tcp[1]) - press[1]) < 0.008)
        if ready and target is not None:
            trig = _check_trigger(st, target, count, counter[0])
            if trig is not None:
                break
        if len(st["passes"]) >= count:
            break
        if waited < len(plan):
            p = plan[waited]
            do_step(p[0], p[1], p[2])
        else:
            do_step(press[0], press[1], HOVER_Z)
        waited += 1
    if trig is None:
        return {"error_soft": "no trigger", "passes": st["passes"], "count": count, "waited": waited}
    # 3. press: ramp down; the episode ends when the press registers
    z = float(robot.now().tcp[2])
    zc = HOVER_Z
    for _ in range(14):
        zc = max(PRESS_FLOOR_Z, zc - DESCENT_RATE)
        do_step(press[0], press[1], zc)
    zlow = float(robot.now().tcp[2])
    for p in _min_jerk([press[0], press[1], zc], [press[0], press[1], HOVER_Z + 0.05], 20):
        do_step(p[0], p[1], p[2])
    return {"target": target, "button": button, "passes": st["passes"], "trigger": trig,
            "z_start": z, "z_low": zlow, "count": count}
