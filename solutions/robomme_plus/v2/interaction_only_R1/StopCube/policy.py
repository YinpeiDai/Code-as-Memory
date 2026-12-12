"""StopCube policy (RoboMME-Plus): watch the moving cube with the front RGB-D camera, count its
passes over the target disc online, hover just above the button and press so that the press
registers at the predicted closest approach of the N-th pass (N parsed from the goal)."""

ORDINALS = {"first": 1, "once": 1, "second": 2, "twice": 2, "third": 3, "thrice": 3, "fourth": 4,
            "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
            "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
            "eight": 8, "nine": 9, "ten": 10}

PRESS_XY_OFFSET = (-0.002, 0.003)   # press point minus perceived button-top centroid (prior policy)
APPROACH_Z = 0.090                  # via-point height above the button after the fast approach
HOVER_Z = 0.062                     # low hover: press registered at measured TCP z ~0.034-0.040
APPROACH_STEPS = 22
DESCENT_RATE = 0.012                # m per control step during the press
PRESS_FLOOR_Z = 0.0
PRESS_DELAY = 5.0                   # steps from trigger decision to press registration (calibrate)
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


def _predict_closest(ts, ps, target):
    """Predicted (time offset from the latest frame, miss distance) of the cube's closest approach
    to the target: mean of a linear (2-step velocity) and a quadratic (last 5 frames) extrapolation."""
    T = np.asarray(ts[-5:], dtype=float)
    P = np.asarray(ps[-5:], dtype=float)
    tg = np.asarray(target, dtype=float)
    if len(T) < 3:
        return None, None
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
    return 0.5 * (tau_lin + tau_q), max(miss_lin, float(d[i]))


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
    tau, miss = _predict_closest(st["ts"], ps, target)
    if tau is None or miss is None or miss > PASS_RADIUS:
        return None
    if -0.5 < tau <= PRESS_DELAY + 0.5:
        return {"step": st["ts"][-1], "tau": tau, "miss": miss, "d": d0}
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
    sc = _scene(f0.front_rgb, f0.front_depth, f0.front_K, f0.front_extrinsic)
    if sc["target"] is None or sc["button"] is None:
        return {"error": "target or button not found", "target": sc["target"], "button": sc["button"]}
    target = [float(sc["target"][0]), float(sc["target"][1])]
    button = [float(sc["button"][0]), float(sc["button"][1])]
    press = [button[0] + PRESS_XY_OFFSET[0], button[1] + PRESS_XY_OFFSET[1]]
    tcp0 = [float(v) for v in f0.tcp]
    rpy = tcp0[3:6]
    st = {"ts": [], "ps": [], "passes": [], "inzone": False, "dmin": 9.0, "tmin": 0.0, "n": 0}
    counter = [0]

    def record(frames):
        for fr in frames:
            xy, npx = _cube_xy(fr.front_rgb, fr.front_depth, fr.front_K, fr.front_extrinsic, target, button)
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
                    st["passes"].append([st["tmin"], st["dmin"]])
                st["inzone"] = False
                st["dmin"] = 9.0

    record([f0])
    seen = [0]

    def do_step(x, y, z):
        robot.step(x, y, z, rpy[0], rpy[1], rpy[2], -1.0)
        counter[0] += 1
        fr = robot.frames()
        new = fr[seen[0]:]
        seen[0] = len(fr)
        if not new:
            new = [robot.now()]
        record(new)

    # 1. fast approach to a via point above the button, settle at the low hover, then wait;
    #    triggering is allowed as soon as the measured TCP is at the hover pose
    plan = _min_jerk(tcp0[:3], [press[0], press[1], APPROACH_Z], APPROACH_STEPS)
    plan += _min_jerk([press[0], press[1], APPROACH_Z], [press[0], press[1], HOVER_Z], 6)
    trig = None
    waited = 0
    while waited < MAX_WAIT_STEPS:
        tcp = robot.now().tcp
        ready = (abs(float(tcp[2]) - HOVER_Z) < 0.008 and
                 math.hypot(float(tcp[0]) - press[0], float(tcp[1]) - press[1]) < 0.012)
        if ready:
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
