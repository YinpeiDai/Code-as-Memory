"""StopCube (RoboMME-Plus) policy.

The cube travels a closed path (circle / ellipse / figure-eight) whose speed changes from lap
to lap, so a single periodic fit cannot time the N-th target pass.  Instead the act tool:
  1. identifies the static button and target disc geometrically (front depth, several frames),
  2. flies to a low hover pose just above the button while tracking the cube every step,
  3. counts target passes online (distance-to-target dips, hysteresis),
  4. once N-1 passes are done, predicts the remaining time to the N-th pass by matching the
     last few cube positions against a previous pass (time-scaled template), and
  5. starts a short, fixed press stroke so the button triggers at the predicted pass.
"""

ORDINALS = {"first": 1, "once": 1, "second": 2, "twice": 2, "third": 3, "thrice": 3,
            "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9,
            "tenth": 10, "eleventh": 11, "twelfth": 12, "one": 1, "two": 2, "three": 3,
            "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
            "eleven": 11, "twelve": 12}

APPROACH_Z = 0.095          # end of the fast approach (above button)
HOVER_Z = 0.060             # wait pose: ~2.5 cm above the button cap top (0.034)
PRESS_STEP = 0.010          # commanded z decrement per press step
PRESS_FLOOR = 0.012
PRESS_LAT = 4               # press steps until the button triggers (z-dynamics model, demos)
LEAD = 0.0                  # trigger at the frame nearest the predicted closest approach (R4, R9)
PRESS_XY_OFFSET = (-0.009, 0.002)   # expert contact xy minus perceived button-cap centroid
APPROACH_STEPS = 34
DESCEND_STEPS = 8
R_IN = 0.035                # cube centre within this of the target centre -> a pass
R_OUT = 0.055               # pass ends once the cube leaves this radius
WAIT_MAX = 1300


def _parse_count(goal):
    g = str(goal).lower().replace("-", " ")
    words = [w.strip(".,;:!?") for w in g.split()]
    for i, w in enumerate(words):
        if w in ("time", "times") and i > 0:
            p = words[i - 1]
            if p in ORDINALS:
                return ORDINALS[p]
            digits = "".join(ch for ch in p if ch.isdigit())
            if digits:
                return int(digits)
    for w in words:
        if w in ORDINALS and w != "one":
            return ORDINALS[w]
    for w in words:
        digits = "".join(ch for ch in w if ch.isdigit())
        if digits and int(digits) > 0:
            return int(digits)
    return 1


def _min_jerk(a, b, n):
    out = []
    for k in range(1, n + 1):
        u = k / float(n)
        s = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
        out.append([a[i] + (b[i] - a[i]) * s for i in range(len(a))])
    return out


def _interp_track(ts, xs, ys):
    """Fill missing cube samples by linear interpolation (gaps <= 4 frames)."""
    ts = np.asarray(ts, dtype=float)
    X = np.asarray(xs, dtype=float)
    Y = np.asarray(ys, dtype=float)
    ok = np.isfinite(X) & np.isfinite(Y)
    if ok.sum() < 2:
        return ts, X, Y, ok
    Xi = np.interp(ts, ts[ok], X[ok])
    Yi = np.interp(ts, ts[ok], Y[ok])
    # distance in frames to nearest valid sample
    idx = np.flatnonzero(ok)
    pos = np.arange(len(ts))
    j = np.clip(np.searchsorted(idx, pos), 1, len(idx) - 1)
    near = np.minimum(np.abs(idx[j] - pos), np.abs(idx[j - 1] - pos))
    good = near <= 4
    Xi[~good] = np.nan
    Yi[~good] = np.nan
    return ts, Xi, Yi, good


def _passes(ts, X, Y, target):
    """Target passes: list of dict(t_min, d_min, i_min, done) using R_IN / R_OUT hysteresis."""
    d = np.hypot(X - target[0], Y - target[1])
    out = []
    inside = False
    cur = None
    for i in range(len(ts)):
        di = d[i]
        if not np.isfinite(di):
            continue
        if not inside:
            if di < R_IN:
                inside = True
                cur = {"i_min": i, "d_min": float(di)}
        else:
            if di < cur["d_min"]:
                cur["i_min"] = i
                cur["d_min"] = float(di)
            if di > R_OUT:
                inside = False
                cur["done"] = True
                out.append(cur)
                cur = None
    if inside and cur is not None:
        cur["done"] = False
        out.append(cur)
    for p in out:
        i = p["i_min"]
        tm = float(ts[i])
        if 0 < i < len(ts) - 1 and np.isfinite(d[i - 1]) and np.isfinite(d[i + 1]):
            a, b, c = d[i - 1] ** 2, d[i] ** 2, d[i + 1] ** 2
            den = a - 2 * b + c
            if den > 1e-12:
                tm = tm + float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
        p["t_min"] = tm
    return out


def _template_predict(ts, X, Y, done_passes, now_i, m=3):
    """Remaining frames until the next closest approach, from time-scaled matching of the last
    m+1 cube positions against the approach segment of each completed pass.

    Returns (remaining, cost, scale) or None.
    """
    if now_i - m < 0:
        return None
    q = np.stack([X[now_i - m:now_i + 1], Y[now_i - m:now_i + 1]], 1)[::-1]  # q[0] = now
    if not np.isfinite(q).all():
        return None
    best = None
    taus = np.arange(-3.0, 45.0, 0.05)
    scales = np.arange(0.5, 1.81, 0.02)
    for j in range(max(0, len(done_passes) - 3), len(done_passes)):
        tm = done_passes[j]["t_min"]
        # template = the approach since the previous pass only (paths like a figure-eight
        # revisit the same places within one lap, which would make the match ambiguous)
        t_lo = tm - 60
        if j > 0:
            t_lo = max(t_lo, done_passes[j - 1]["t_min"] + 2)
        sel = (ts >= t_lo) & (ts <= tm + 6) & np.isfinite(X) & np.isfinite(Y)
        if sel.sum() < 10:
            continue
        tau_k = tm - ts[sel]          # time before the pass (positive = before)
        order = np.argsort(tau_k)
        tk = tau_k[order]
        gx = X[sel][order]
        gy = Y[sel][order]
        # candidate (tau_c, s): point i (i frames ago) <-> template tau = tau_c + s*i
        T = taus[:, None, None] + scales[None, :, None] * np.arange(m + 1)[None, None, :]
        inside = (T >= tk[0]) & (T <= tk[-1])
        px = np.interp(T, tk, gx)
        py = np.interp(T, tk, gy)
        cost = np.mean((px - q[None, None, :, 0]) ** 2 + (py - q[None, None, :, 1]) ** 2, -1)
        cost = np.where(inside.all(-1), cost, np.inf)
        k = int(np.argmin(cost))
        a, b = np.unravel_index(k, cost.shape)
        c = float(cost[a, b])
        if best is None or c < best[1]:
            best = (float(taus[a] / scales[b]), c, float(scales[b]))
    return best


def _kinematic_predict(ts, X, Y, now_i, target, m=4):
    """Fallback: quadratic extrapolation of the recent track; time of closest approach."""
    if now_i - m < 0:
        return None
    t = ts[now_i - m:now_i + 1] - ts[now_i]
    x = X[now_i - m:now_i + 1]
    y = Y[now_i - m:now_i + 1]
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return None
    cx = np.polyfit(t, x, 2)
    cy = np.polyfit(t, y, 2)
    h = np.arange(0.0, 25.0, 0.05)
    d = np.hypot(np.polyval(cx, h) - target[0], np.polyval(cy, h) - target[1])
    k = int(np.argmin(d))
    if k == len(h) - 1:
        return None
    return float(h[k]), float(d[k])


def perceive_decide(obs, goal, memory, last):
    """Single-shot policy: run act_stop_cube once with N parsed from the goal, then hold."""
    n = _parse_count(goal)
    done = bool(memory.get("pressed")) if isinstance(memory, dict) else False
    if done and isinstance(last, str) and ('"error"' in last or "failed" in last):
        done = False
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
    """Identify button/target, hover just above the button while tracking the cube, count
    target passes and press so the button triggers as the cube reaches the target for the
    count-th time.  Returns a timing/perception log."""
    count = max(1, int(count))
    f0 = robot.now()
    tcp0 = [float(v) for v in f0.tcp]
    rpy = tcp0[3:6]
    frames = [f0]
    seen = [0]
    log = {"count": count, "phase0": str(getattr(f0, "phase", "")), "step0": getattr(f0, "step", None)}
    guess = _guess_button(f0)
    button = list(guess["top"]) if guess is not None else None
    target = None
    target_top = None
    ts, xs, ys = [], [], []

    def track(fr, bxy, zlo):
        if bxy is None:
            xs.append(float("nan"))
            ys.append(float("nan"))
        else:
            xy, npx = _cube_xy(fr, bxy, zlo)
            xs.append(xy[0] if xy is not None else float("nan"))
            ys.append(xy[1] if xy is not None else float("nan"))
        ts.append(float(len(ts)))

    def zlo():
        return 0.0225 if target_top is None else max(0.021, target_top + 0.005)

    track(f0, button, zlo())

    def do_step(x, y, z, g):
        robot.step(x, y, z, rpy[0], rpy[1], rpy[2], g)
        fr = robot.frames()
        new = fr[seen[0]:]
        seen[0] = len(fr)
        if not new:
            new = [robot.now()]
        for nf in new[-1:]:
            frames.append(nf)
            track(nf, button, zlo())
        return len(new)

    def press_xy():
        return [button[0] + PRESS_XY_OFFSET[0], button[1] + PRESS_XY_OFFSET[1]]

    # ---- approach: start towards the guessed button, confirm it with static clustering
    start = tcp0[:3]
    if button is None:
        aim = [start[0], start[1], max(start[2], 0.25)]
    else:
        aim = press_xy() + [APPROACH_Z]
    path = _min_jerk(start, aim, APPROACH_STEPS)
    k = 0
    identified = False
    multi = 0
    while k < len(path):
        p = path[k]
        nnew = do_step(p[0], p[1], p[2], -1.0)
        multi = max(multi, nnew)
        k += 1
        if not identified and len(frames) >= 11:
            idx = list(range(0, len(frames), 2))
            r = _identify([frames[i] for i in idx], button)
            if r["button"] is not None:
                identified = True
                nb = list(r["button"]["top"])
                log["button_id"] = [round(nb[0], 4), round(nb[1], 4)]
                if button is None or math.hypot(nb[0] - button[0], nb[1] - button[1]) > 0.01:
                    button = nb
                    cur = [float(v) for v in robot.now().tcp[:3]]
                    path = _min_jerk(cur, press_xy() + [APPROACH_Z], max(12, len(path) - k))
                    k = 0
                    # re-track earlier frames with the corrected button exclusion zone
                    for j in range(len(frames)):
                        xy, npx = _cube_xy(frames[j], button, zlo())
                        xs[j] = xy[0] if xy is not None else float("nan")
                        ys[j] = xy[1] if xy is not None else float("nan")
                else:
                    button = nb
            if r["target"] is not None:
                target = list(r["target"]["top"])
                target_top = float(r["target"]["ztop"])
    if button is None:
        return {"error": "button not found"}
    pxy = press_xy()
    cur = [float(v) for v in robot.now().tcp[:3]]
    for p in _min_jerk(cur, pxy + [HOVER_Z], DESCEND_STEPS):
        do_step(p[0], p[1], p[2], -1.0)
    # ---- target from the whole approach window (more frames, more robust)
    idx = list(range(0, len(frames), 3))
    r = _identify([frames[i] for i in idx], button)
    if r["target"] is not None:
        target = list(r["target"]["top"])
        target_top = float(r["target"]["ztop"])
    extra = 0
    while target is None and extra < 90:
        # keep hovering (and tracking) and retry with a longer frame window; the cube track
        # does not depend on the target, so passes are still counted from frame 0 afterwards
        for _ in range(10):
            do_step(pxy[0], pxy[1], HOVER_Z, -1.0)
        extra += 10
        stride = max(2, len(frames) // 16)
        r = _identify([frames[i] for i in range(0, len(frames), stride)], button)
        if r["target"] is not None:
            target = list(r["target"]["top"])
            target_top = float(r["target"]["ztop"])
    log["target_retry_steps"] = extra
    if target is None:
        return {"error": "target not found", "button": button, "identify": r.get("n_comps")}
    log["button"] = [round(button[0], 4), round(button[1], 4)]
    log["target"] = [round(target[0], 4), round(target[1], 4)]
    log["target_top"] = round(target_top, 4)
    log["ready_t"] = len(ts) - 1
    log["frames_per_step_max"] = multi
    # ---- wait at hover, count passes, predict, fire
    fire_info = None
    waited = 0
    while waited < WAIT_MAX:
        T, X, Y, good = _interp_track(ts, xs, ys)
        ps = _passes(T, X, Y, target)
        done = [p for p in ps if p["done"]]
        now_i = len(T) - 1
        n_done = len(done)
        in_pass = len(ps) > n_done
        if n_done >= count:
            fire_info = {"late": True, "n_done": n_done}
            break
        if n_done == count - 1:
            rem = None
            src = None
            pr = _template_predict(T, X, Y, done, now_i) if done else None
            if pr is not None and pr[1] < 0.006 ** 2:
                rem = pr[0]
                src = "template"
            else:
                kp = _kinematic_predict(T, X, Y, now_i, target)
                if kp is not None and kp[1] < R_IN:
                    rem = kp[0]
                    src = "kinematic"
            if rem is not None and rem < -0.5 and not in_pass:
                rem = None          # matched the receding part of a pass: cube is leaving
            if in_pass and rem is not None and rem < 0:
                rem = 0.0
            if rem is not None and rem - LEAD <= PRESS_LAT + 0.5:
                fire_info = {"t_fire": now_i, "rem": round(rem, 2), "src": src,
                             "pred_trigger": round(now_i + PRESS_LAT, 2),
                             "pred_min": round(now_i + rem, 2),
                             "cost": None if pr is None else pr[1],
                             "scale": None if pr is None else pr[2],
                             "d_now": round(float(math.hypot(X[now_i] - target[0], Y[now_i] - target[1])), 4)}
                break
        do_step(pxy[0], pxy[1], HOVER_Z, -1.0)
        waited += 1
    log["passes"] = [[round(p["t_min"], 2), round(p["d_min"], 4)] for p in ps]
    log["fire"] = fire_info
    log["waited"] = waited
    # ---- press stroke
    zc = HOVER_Z
    zs = []
    for i in range(14):
        zc = max(PRESS_FLOOR, zc - PRESS_STEP)
        do_step(pxy[0], pxy[1], zc, -1.0)
        zs.append(round(float(robot.now().tcp[2]), 4))
    log["press_z"] = zs
    cur = [float(v) for v in robot.now().tcp[:3]]
    for p in _min_jerk(cur, pxy + [0.11], 15):
        do_step(p[0], p[1], p[2], -1.0)
    return log
