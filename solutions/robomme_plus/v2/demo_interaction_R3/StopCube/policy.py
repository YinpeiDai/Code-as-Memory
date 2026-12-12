"""StopCube policy (RoboMME-Plus): watch the cube travelling along its closed path, hover just
above the button, count the cube's visits to the target disc and press the button so that the
press registers as the cube reaches the target for the N-th time (N parsed from the goal)."""

ORDINALS = {"first": 1, "once": 1, "second": 2, "twice": 2, "third": 3, "thrice": 3, "fourth": 4,
            "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
            "eleventh": 11, "twelfth": 12,
            "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
            "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}

HOVER_Z = 0.07          # TCP hover height above the button cap (cap top ~0.034 m)
APPROACH_Z = 0.13
PRESS_XY_OFFSET = (-0.010, 0.002)   # expert final press TCP minus perceived cap-top centroid (demos 0-2)
Z_TRIG = 0.0366         # registration TCP z: demos untriggered at 0.0376, R001 registered with 0.0356
LEAD = 0.2              # bias the registration frame slightly before the predicted closest approach
C_PRESS = -0.01         # press command: from hover 0.07 the press registers at the 2nd step end
CAP_TOP_REF = 0.0341    # measured cap-top height the constants above refer to
R_IN = 0.035            # a visit = cube centroid within this distance of the target centre
R_OUT = 0.05            # visit ends when the cube is farther than this
INIT_HOLD = 3
APPROACH_STEPS = 24
DESCEND_STEPS = 7
MAX_STEPS = 1450
# Linear TCP-z response fitted on rollout R001 (robot.step command -> measured tcp, rms 2.6e-5 m; also
# fits demos 0-2 with rms <= 9e-5 m), including the step change of the press:
# z[t+1] = z[t] + A*(c[t]-z[t]) + B*(z[t]-z[t-1]) + G*(c[t-1]-z[t])
DYN_A, DYN_B, DYN_G = 0.2473, 0.1909, 0.124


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


def _filled(xs, ys):
    """Linearly interpolate missing (nan) samples; returns Nx2 array (nan where no data at ends)."""
    X = np.asarray(xs, dtype=float)
    Y = np.asarray(ys, dtype=float)
    ok = np.isfinite(X) & np.isfinite(Y)
    if ok.sum() < 2:
        return np.stack([X, Y], 1)
    idx = np.arange(len(X))
    Xi = np.interp(idx, idx[ok], X[ok])
    Yi = np.interp(idx, idx[ok], Y[ok])
    first = int(np.flatnonzero(ok)[0])
    last = int(np.flatnonzero(ok)[-1])
    Xi[:first] = np.nan
    Yi[:first] = np.nan
    Xi[last + 1:] = np.nan
    Yi[last + 1:] = np.nan
    return np.stack([Xi, Yi], 1)


def _visits(xs, ys, target):
    """Completed visits of the cube to the target: list of [t_min, d_min]; plus (inside, d_now).

    A visit starts when the distance drops below R_IN and ends when it rises above R_OUT; it is
    completed once the distance has been increasing after its minimum and is past R_IN."""
    Q = _filled(xs, ys)
    d = np.hypot(Q[:, 0] - target[0], Q[:, 1] - target[1])
    visits = []
    inside = False
    best = None
    for i in range(len(d)):
        di = d[i]
        if not np.isfinite(di):
            continue
        if not inside:
            if di < R_IN:
                inside = True
                best = [i, float(di)]
        else:
            if di < best[1]:
                best = [i, float(di)]
            if di > R_OUT:
                visits.append(best)
                inside = False
                best = None
    cur = None
    if inside:
        cur = best
    dnow = float(d[-1]) if len(d) and np.isfinite(d[-1]) else None
    return visits, cur, dnow, d


def _predict(xs, ys, target, horizon=8.0):
    """Constant turn-rate / constant acceleration extrapolation from the last 3 samples.

    Returns (tau, dmin): frames from the latest sample to the closest approach, and that distance."""
    if len(xs) < 3:
        return None, None
    p = []
    for k in (-3, -2, -1):
        if not (np.isfinite(xs[k]) and np.isfinite(ys[k])):
            return None, None
        p.append(np.array([xs[k], ys[k]], dtype=float))
    v1 = p[1] - p[0]
    v2 = p[2] - p[1]
    s1 = float(np.hypot(v1[0], v1[1]))
    s2 = float(np.hypot(v2[0], v2[1]))
    if s2 < 1e-4:
        return None, None
    h1 = math.atan2(v1[1], v1[0])
    h2 = math.atan2(v2[1], v2[0])
    om = (h2 - h1 + math.pi) % (2 * math.pi) - math.pi
    if s1 < 1e-4:
        om = 0.0
    acc = s2 - s1
    pos = p[2].copy()
    hd = h2
    sp = s2
    tg = np.array(target[:2], dtype=float)
    best_d = float(np.hypot(*(pos - tg)))
    best_t = 0.0
    n = 20
    dt = 1.0 / n
    for k in range(1, int(horizon * n) + 1):
        hd += om * dt
        sp = max(sp + acc * dt, 0.0)
        pos = pos + sp * dt * np.array([math.cos(hd), math.sin(hd)])
        dd = float(np.hypot(*(pos - tg)))
        if dd < best_d:
            best_d = dd
            best_t = k * dt
    return best_t, best_d


def _press_latency(z, zp, cp, c=None, n=12, ztrig=None):
    """Steps until the end-of-step TCP z is below the trigger height when commanding c (model), or None."""
    if c is None:
        c = C_PRESS
    if ztrig is None:
        ztrig = Z_TRIG
    a = float(zp)
    b = float(z)
    prev_c = float(cp)
    for k in range(1, n + 1):
        zn = b + DYN_A * (c - b) + DYN_B * (b - a) + DYN_G * (prev_c - b)
        prev_c = c
        if zn < ztrig:
            return k
        a, b = b, zn
    return None


def _last_int(text, key):
    """Integer value of "key": <int> in a JSON-like result string, or None."""
    if not isinstance(text, str):
        return None
    k = text.find('"' + key + '":')
    if k < 0:
        return None
    rest = text[k + len(key) + 3:].strip()
    num = ""
    for ch in rest:
        if ch.isdigit():
            num += ch
        else:
            break
    return int(num) if num else None


def perceive_decide(obs, goal, memory, last):
    """Run act_stop_cube with N parsed from the goal. If an act ends on its step budget without pressing,
    continue with the remaining visit count (visits already completed are kept in memory); else hold."""
    n = _parse_count(goal)
    mem_in = memory if isinstance(memory, dict) else {}
    started = bool(mem_in.get("pressed"))
    done_before = int(mem_in.get("visits_done") or 0)
    note = mem_in.get("video_note")
    if not note:
        frs = list(obs.frames)
        phases = {}
        for fr in frs:
            ph = str(getattr(fr, "phase", "?"))
            phases[ph] = phases.get(ph, 0) + 1
        st = [getattr(fr, "step", None) for fr in frs]
        note = "frames=%d phases=%s first_step=%s last_step=%s" % (len(frs), str(phases), str(st[0] if st else None),
                                                                    str(st[-1] if st else None))
    done = done_before
    rerun = not started
    if started and isinstance(last, str):
        if '"budget"' in last:
            v = _last_int(last, "visits_done")
            done = done_before + (v or 0)
            rerun = True
        elif '"error"' in last or "failed" in last:
            rerun = True
    mem = {"count": n, "pressed": True, "video_note": note, "visits_done": done}
    if not rerun:
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 60}}}
    return {"memory": mem, "act": {"tool": "act_stop_cube", "args": {"count": max(1, n - done)}}}


def act_hold(robot, steps=60):
    """Hold the current TCP pose with the gripper closed for `steps` control steps."""
    f = robot.now()
    tcp = [float(v) for v in f.tcp]
    for _ in range(int(steps)):
        robot.step(tcp[0], tcp[1], tcp[2], tcp[3], tcp[4], tcp[5], -1.0)
    return {"held": int(steps)}


def act_stop_cube(robot, count=1):
    """Find button (static raised object), cube (moving raised object) and target (static flat disc)
    from front depth; move above the button; count cube visits to the target; press the button so
    that it registers at the count-th visit's closest approach (model-timed, closed loop)."""
    count = max(1, int(count))
    f0 = robot.now()
    tcp0 = [float(v) for v in f0.tcp]
    rpy = tcp0[3:6]
    st = {"t": 0, "seen": 0, "nfr": 0, "occ": None, "bxy": None, "P": None, "valid": None}
    xs, ys = [], []
    zs = [tcp0[2]]
    cmds = [tcp0[2]]
    early = []

    def perceive(fr):
        P, valid = _frame_world(fr)
        st["P"] = P
        st["valid"] = valid
        if st["bxy"] is None:
            early.append((P, valid))
            xs.append(float("nan"))
            ys.append(float("nan"))
            return
        xy, n = _cube_xy(P, valid, st["bxy"])
        xs.append(xy[0] if xy is not None else float("nan"))
        ys.append(xy[1] if xy is not None else float("nan"))
        fm = _flat_mask(P, valid, st["bxy"])
        if st["occ"] is None:
            st["occ"] = fm.astype(float)
        else:
            st["occ"] = st["occ"] + fm
        st["nfr"] += 1

    def do_step(x, y, z, g=-1.0):
        robot.step(x, y, z, rpy[0], rpy[1], rpy[2], g)
        st["t"] += 1
        frs = robot.frames()
        new = frs[st["seen"]:]
        st["seen"] = len(frs)
        fr = new[-1] if new else robot.now()
        perceive(fr)
        zs.append(float(fr.tcp[2]))
        cmds.append(float(z))

    perceive(f0)
    # 1. hold still a few steps; the raised object that did not move is the button
    for _ in range(INIT_HOLD):
        do_step(tcp0[0], tcp0[1], tcp0[2], -1.0)
    button, binfo = _find_button(early[0][0], early[0][1], early[-1][0], early[-1][1])
    k = 0
    while button is None and k < 12:
        do_step(tcp0[0], tcp0[1], tcp0[2], -1.0)
        button, binfo = _find_button(early[0][0], early[0][1], early[-1][0], early[-1][1])
        k += 1
    if button is None:
        return {"error": "button not found", "info": binfo}
    top = _button_top(early[-1][0], early[-1][1], button["xy"]) or [button["xy"][0], button["xy"][1], 0.034]
    st["bxy"] = [top[0], top[1]]
    # re-perceive the stored early frames now that the button is known
    xs[:] = []
    ys[:] = []
    stored = list(early)
    early[:] = []
    for P, valid in stored:
        xy, n = _cube_xy(P, valid, st["bxy"])
        xs.append(xy[0] if xy is not None else float("nan"))
        ys.append(xy[1] if xy is not None else float("nan"))
        fm = _flat_mask(P, valid, st["bxy"])
        st["occ"] = fm.astype(float) if st["occ"] is None else st["occ"] + fm
        st["nfr"] += 1
    stored = None
    press = [top[0] + PRESS_XY_OFFSET[0], top[1] + PRESS_XY_OFFSET[1]]
    # heights relative to the measured cap top (0.0341 m in all demos/rollouts)
    dz = min(max(float(top[2]), 0.02), 0.06) - CAP_TOP_REF
    hover = HOVER_Z + dz
    ztrig = Z_TRIG + dz
    cpress = C_PRESS + dz
    # 2. approach above the button (gripper closed)
    cur = [float(v) for v in robot.now().tcp[:3]]
    for p in _min_jerk(cur, [press[0], press[1], APPROACH_Z], APPROACH_STEPS):
        do_step(p[0], p[1], p[2])
    for p in _min_jerk([press[0], press[1], APPROACH_Z], [press[0], press[1], hover], DESCEND_STEPS):
        do_step(p[0], p[1], p[2])
    target = None
    tgt_t = -100
    committed = False
    commit_t = None
    plan = []
    reason = "budget"
    while st["t"] < MAX_STEPS:
        if target is None or st["t"] - tgt_t >= 5:
            tg = _target_from_occupancy(st["occ"], st["nfr"], st["P"])
            if tg is not None:
                target = tg
                tgt_t = st["t"]
        z = zs[-1]
        zp = zs[-2]
        cp = cmds[-1]
        settled = abs(z - hover) < 0.008 and abs(z - zp) < 0.004
        c = hover
        if committed:
            c = cpress
            if z < ztrig - 0.015:
                reason = "pressed_without_end"
                break
        elif target is not None and settled:
            visits, cur_visit, dnow, dser = _visits(xs, ys, target)
            m = len(visits)
            if m >= count - 1:
                tau, dmin = _predict(xs, ys, target)
                approaching = cur_visit is None or (dnow is not None and dnow <= cur_visit[1] + 1e-6)
                lat = _press_latency(z, zp, cp, cpress, 12, ztrig)
                if tau is not None and dmin is not None and dmin < R_IN and approaching and lat is not None:
                    if tau - LEAD < lat + 0.5:
                        committed = True
                        commit_t = st["t"]
                        c = cpress
                        plan.append([st["t"], round(tau, 2), round(dmin, 4), lat, m, round(dnow, 4)])
        do_step(press[0], press[1], c)
    vis, cur_visit, dnow, dser = _visits(xs, ys, target) if target is not None else ([], None, None, [])
    return {"reason": reason, "visits_done": len(vis), "button": top, "target": target, "visits": vis[:20],
            "count": count,
            "commit_t": commit_t, "plan": plan[-8:], "t": st["t"], "binfo": binfo}
