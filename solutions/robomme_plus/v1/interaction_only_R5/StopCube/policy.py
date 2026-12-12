"""StopCube (RoboMME-Plus) policy.

The cube circulates on a closed (elliptical) path that passes through the target disc; its angular
speed is constant within a lap but may change between laps.  The policy hovers low above the button,
tracks the cube in every front RGB-D frame, fits the path (conic), converts each observation to a
path phase, counts target passes, and presses with a short (~LEAD-step) push timed with the phase
velocity measured in the current lap so the cube is stopped on the N-th pass.
"""

ORDINALS = {"first": 1, "once": 1, "second": 2, "twice": 2, "third": 3, "thrice": 3, "fourth": 4,
            "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
            "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
            "eight": 8, "nine": 9, "ten": 10}

HOVER_Z = 0.10            # transit height above the button
READY_Z = 0.058           # low hover height (button trigger observed at measured TCP z ~0.034-0.040)
PRESS_CMDS = [0.045, 0.030, -0.015, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # commanded z during the push
LEAD = 3.0                # steps from first push command to the trigger frame (calibrated on rollouts)
PRESS_XY_OFFSET = (-0.002, 0.003)
APPROACH_STEPS = 26
DESCEND_STEPS = 6
REACH_TOL = 0.03
TARGET_FRAMES = 40        # frames (from the episode start) used to detect the static target disc          # a path point within this distance of the target counts as reaching it
MAX_WAIT = 1350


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


def _fit_path(xs, ys):
    """Fit the cube path. Returns dict(c, R (2x2 rows=major,minor axes), a, b, mode) or None.

    mode 'ellipse': conic least squares; mode 'line': PCA with half-range amplitude."""
    P = np.stack([np.asarray(xs, float), np.asarray(ys, float)], 1)
    P = P[np.isfinite(P).all(1)]
    if len(P) < 10:
        return None
    m = P.mean(0)
    C = P - m
    s = float(np.abs(C).max())
    if s < 0.02:
        return None
    U = C / s
    x, y = U[:, 0], U[:, 1]
    D = np.stack([x * x, x * y, y * y, x, y, np.ones_like(x)], 1)
    v = np.linalg.svd(D, full_matrices=False)[2][-1]
    A, B, Cc, Dd, E, F = [float(t) for t in v]
    res = None
    if B * B - 4 * A * Cc < 0:
        M = np.array([[2 * A, B], [B, 2 * Cc]])
        cen = np.linalg.solve(M, [-Dd, -E])
        Q = np.array([[A, B / 2], [B / 2, Cc]])
        k = -(A * cen[0] ** 2 + B * cen[0] * cen[1] + Cc * cen[1] ** 2 + Dd * cen[0] + E * cen[1] + F)
        w, V = np.linalg.eigh(Q)
        if k / w[0] > 0 and k / w[1] > 0:
            ax = np.sqrt(k / w)            # semi-axes along eigenvectors (columns of V)
            order = np.argsort(-ax)
            a = float(ax[order[0]]) * s
            b = float(ax[order[1]]) * s
            R = np.stack([V[:, order[0]], V[:, order[1]]], 0)
            if b > 0.15 * a and a < 0.5:
                res = {"c": (cen * s + m).tolist(), "R": R.tolist(), "a": a, "b": b, "mode": "ellipse"}
    if res is None:
        ax0 = np.linalg.svd(C, full_matrices=False)[2]
        p = C @ ax0[0]
        lo, hi = float(np.percentile(p, 1)), float(np.percentile(p, 99))
        c = m + ax0[0] * (lo + hi) / 2
        res = {"c": c.tolist(), "R": ax0.tolist(), "a": max((hi - lo) / 2, 1e-3), "b": 0.0, "mode": "line"}
    return res


def _phases(fit, xs, ys):
    """Raw path phase (rad, wrapped) of each observation; nan where missing."""
    R = np.asarray(fit["R"], float)
    c = np.asarray(fit["c"], float)
    P = np.stack([np.asarray(xs, float), np.asarray(ys, float)], 1) - c
    pq = P @ R.T
    pn = pq[:, 0] / fit["a"]
    if fit["mode"] == "ellipse":
        qn = pq[:, 1] / fit["b"]
    else:
        pn = np.clip(pn, -1, 1)
        dp = np.gradient(np.where(np.isfinite(pn), pn, 0.0))
        qn = -np.sign(dp) * np.sqrt(np.maximum(0.0, 1 - pn * pn))
    return np.arctan2(qn, pn)


def _unwrap(th):
    out = []
    prev = None
    off = 0.0
    for v in th:
        if not math.isfinite(v):
            out.append(float("nan"))
            continue
        if prev is not None:
            d = v - prev
            while d > math.pi:
                off -= 2 * math.pi
                d -= 2 * math.pi
            while d < -math.pi:
                off += 2 * math.pi
                d += 2 * math.pi
        prev = v
        out.append(v + off)
    return np.asarray(out, float)


def _reach_phases(fit, target):
    """Path phases (in [0, 2pi)) whose path point is a local distance minimum to the target within tol."""
    R = np.asarray(fit["R"], float)
    c = np.asarray(fit["c"], float)
    th = np.linspace(0, 2 * math.pi, 720, endpoint=False)
    pts = c + np.outer(fit["a"] * np.cos(th), R[0]) + np.outer(fit["b"] * np.sin(th), R[1])
    d = np.hypot(pts[:, 0] - target[0], pts[:, 1] - target[1])
    out = []
    n = len(th)
    for i in range(n):
        if d[i] <= d[i - 1] and d[i] < d[(i + 1) % n] and d[i] < REACH_TOL:
            out.append(float(th[i]))
    if not out:
        out.append(float(th[int(np.argmin(d))]))
    return out, float(d.min())


def _count_passes(uth, ts, reach, direction):
    """Number of times the unwrapped phase crossed any reach phase (mod 2pi), and their times."""
    times = []
    ok = np.isfinite(uth)
    idx = np.nonzero(ok)[0]
    for j in range(1, len(idx)):
        i0, i1 = idx[j - 1], idx[j]
        a, b = uth[i0] * direction, uth[i1] * direction
        if b <= a:
            continue
        for r in reach:
            rr = r * direction
            k = math.ceil((a - rr) / (2 * math.pi))
            v = rr + 2 * math.pi * k
            while v <= b:
                if v > a:
                    f = (v - a) / (b - a)
                    times.append(float(ts[i0] + f * (ts[i1] - ts[i0])))
                v += 2 * math.pi
    times.sort()
    return times


def _local_rate(ts, uth, kmax=10):
    """Phase rate from the longest recent window (3..kmax frames) consistent with constant speed."""
    ok = np.isfinite(uth)
    t = np.asarray(ts, float)[ok]
    u = uth[ok]
    if len(t) < 3:
        return None, None
    best = None
    for k in range(3, min(kmax, len(t)) + 1):
        tt = t[-k:]
        uu = u[-k:]
        M = np.stack([tt - tt[-1], np.ones_like(tt)], 1)
        co = np.linalg.lstsq(M, uu, rcond=None)[0]
        rms = float(np.sqrt(np.mean((M @ co - uu) ** 2)))
        if k > 3 and rms > 0.012:
            break
        best = (float(co[0]), float(co[1]), k, rms)
    return best[0], best[1]


def _stamp(frame, counter):
    s = getattr(frame, "step", None)
    try:
        v = float(s)
    except (TypeError, ValueError):
        return float(counter)
    if not math.isfinite(v):
        return float(counter)
    return v


def _plan(ts, xs, ys, target, count):
    """Return dict(next_index, remaining, rate, passes...) from the full track, or None."""
    fit = _fit_path(xs, ys)
    if fit is None:
        return None
    th = _phases(fit, xs, ys)
    uth = _unwrap(th)
    ok = np.isfinite(uth)
    if ok.sum() < 6:
        return None
    rate, u_now = _local_rate(ts, uth)
    if rate is None or abs(rate) < 1e-3:
        return None
    direction = 1.0 if rate > 0 else -1.0
    reach, dmin = _reach_phases(fit, target)
    passes = _count_passes(uth, ts, reach, direction)
    a = u_now * direction
    nxt = None
    for r in reach:
        rr = r * direction
        k = math.ceil((a - rr) / (2 * math.pi))
        v = rr + 2 * math.pi * k
        if v <= a:
            v += 2 * math.pi
        if nxt is None or v < nxt:
            nxt = v
    remaining = (nxt - a) / abs(rate)
    t_last = float(np.asarray(ts, float)[ok][-1])
    return {"passes": len(passes), "pass_times": passes, "next_index": len(passes) + 1,
            "remaining": float(remaining), "rate": float(rate), "t_last": t_last,
            "fit": fit, "dmin": dmin, "n_reach": len(reach)}


def _final_target(tdet):
    """Median of the per-frame disc detections whose area is close to the largest (cube not overlapping)."""
    good = [d for d in tdet if d[0] is not None]
    if not good:
        return None
    nmax = max(d[1] for d in good)
    sel = np.array([d[0] for d in good if d[1] >= 0.8 * nmax], float)
    return [float(np.median(sel[:, 0])), float(np.median(sel[:, 1]))]


def _target_fallback(ts, xs, ys):
    """Assumption (seen in R001-R002): the cube starts on its path opposite the target."""
    fit = _fit_path(xs, ys)
    if fit is None:
        return None
    th = _phases(fit, xs, ys)
    ok = np.nonzero(np.isfinite(th))[0]
    if len(ok) == 0:
        return None
    t0 = float(th[ok[0]]) + math.pi
    R = np.asarray(fit["R"], float)
    c = np.asarray(fit["c"], float)
    p = c + fit["a"] * math.cos(t0) * R[0] + fit["b"] * math.sin(t0) * R[1]
    return [float(p[0]), float(p[1])]


def perceive_decide(obs, goal, memory, last):
    """Single-shot policy: run act_stop_cube once with N parsed from the goal, then hold."""
    n = _parse_count(goal)
    done = bool(memory.get("pressed")) if isinstance(memory, dict) else False
    if done and isinstance(last, str) and '"error"' in last:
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
    """Locate target and button, hover low above the button while tracking the cube, and push the
    button so the trigger lands on the count-th target pass predicted from the current-lap speed."""
    f0 = robot.now()
    bxyz, btop = _button_geo(f0.front_rgb, f0.front_depth, f0.front_K, f0.front_extrinsic)
    tries = 0
    while bxyz is None and tries < 10:
        t = [float(v) for v in f0.tcp]
        robot.step(t[0], t[1], t[2], t[3], t[4], t[5], -1.0)
        f0 = robot.now()
        bxyz, btop = _button_geo(f0.front_rgb, f0.front_depth, f0.front_K, f0.front_extrinsic)
        tries += 1
    if bxyz is None:
        return {"error": "button not found"}
    button = [float(bxyz[0]), float(bxyz[1])]
    press = [button[0] + PRESS_XY_OFFSET[0], button[1] + PRESS_XY_OFFSET[1]]
    tcp0 = [float(v) for v in f0.tcp]
    rpy = tcp0[3:6]
    ts, xs, ys = [], [], []
    tdet = []
    counter = [0]

    def record(frames):
        for fr in frames:
            xy, n = _cube_geo(fr.front_depth, fr.front_K, fr.front_extrinsic, button)
            ts.append(_stamp(fr, counter[0]))
            xs.append(xy[0] if xy is not None else float("nan"))
            ys.append(xy[1] if xy is not None else float("nan"))
            if len(tdet) < TARGET_FRAMES:
                txy, tn = _target_geo(fr.front_depth, fr.front_K, fr.front_extrinsic, button)
                tdet.append((txy, tn))

    record([f0])
    seen = [0]

    def do_step(x, y, z, g):
        robot.step(x, y, z, rpy[0], rpy[1], rpy[2], g)
        counter[0] += 1
        fr = robot.frames()
        new = fr[seen[0]:]
        seen[0] = len(fr)
        if not new:
            new = [robot.now()]
        record(new)

    count = max(1, int(count))
    # 1. approach: transit above the button, then descend to the low ready height
    hz = HOVER_Z
    for p in _min_jerk(tcp0[:3], [press[0], press[1], hz], APPROACH_STEPS):
        do_step(p[0], p[1], p[2], -1.0)
    for p in _min_jerk([press[0], press[1], hz], [press[0], press[1], READY_Z], DESCEND_STEPS):
        do_step(p[0], p[1], p[2], -1.0)
    # 2. wait at the ready height until the count-th pass is LEAD steps away
    target = _final_target(tdet)
    if target is None:
        target = _target_fallback(ts, xs, ys)
    if target is None:
        return {"error": "target not found", "button": button}
    plan = None
    waited = 0
    fired = False
    while waited < MAX_WAIT:
        plan = _plan(ts, xs, ys, target, count)
        if plan is not None and plan["next_index"] >= count and plan["remaining"] <= LEAD + 0.5:
            fired = True
            break
        do_step(press[0], press[1], READY_Z, -1.0)
        waited += 1
    # 3. push
    for z in PRESS_CMDS:
        do_step(press[0], press[1], z, -1.0)
    for p in _min_jerk([press[0], press[1], 0.0], [press[0], press[1], HOVER_Z], 20):
        do_step(p[0], p[1], p[2], -1.0)
    out = {"target": target, "button": button, "fired": fired, "count": count}
    if plan is not None:
        out.update({"passes": plan["passes"], "remaining": plan["remaining"], "rate": plan["rate"],
                    "mode": plan["fit"]["mode"], "dmin": plan["dmin"]})
    return out
