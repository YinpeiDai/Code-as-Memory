"""StopCube (RoboMME-Plus) policy.

The cube moves along a closed path through the target disc (observed: ellipse, circle, figure-eight);
its speed changes between laps / half-cycles.  The policy hovers low above the button, tracks the cube
in every front RGB-D frame (colour-free geometry), counts target passes from observed distances, and
pushes the button with a short LEAD-step push timed so the trigger lands on the N-th pass.  Time to
the next pass: ellipse phase model when the path is a good ellipse, otherwise alignment with the
previous same-direction traversal of the path (template), otherwise local quadratic extrapolation.
"""

ORDINALS = {"first": 1, "once": 1, "second": 2, "twice": 2, "third": 3, "thrice": 3, "fourth": 4,
            "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
            "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
            "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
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
ELLIPSE_RES = 0.04        # median |normalised radius - 1| for the ellipse (phase) model to be used
PASS_IN = 0.025           # local-model pass: cube within this distance of the target ...
PASS_OUT = 0.04           # ... and a new pass needs the cube to have left beyond this distance
KIN_FRAMES = 6            # frames for the local quadratic extrapolation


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
                cc0 = cen * s + m
                pq = (P - cc0) @ R.T
                rn = np.hypot(pq[:, 0] / a, pq[:, 1] / b)
                if float(np.median(np.abs(rn - 1.0))) < ELLIPSE_RES:
                    res = {"c": cc0.tolist(), "R": R.tolist(), "a": a, "b": b, "mode": "ellipse"}
    if res is None:
        ax0 = np.linalg.svd(C, full_matrices=False)[2]
        # use the PCA axis whose projection oscillates slowest (fewest velocity reversals): for a
        # figure-eight (1:2 Lissajous) this is the 1x component, which passes the crossing point twice per cycle
        rev = []
        for k in range(2):
            p = C @ ax0[k]
            if len(p) >= 5:
                ps = np.convolve(p, np.ones(3) / 3.0, mode="valid")
                v = np.diff(ps)
                amp = float(np.percentile(p, 99) - np.percentile(p, 1))
                v = v[np.abs(v) > 0.002 * max(amp, 1e-3) * 10]
                rev.append(int(np.sum(v[1:] * v[:-1] < 0)) if len(v) > 1 else 0)
            else:
                rev.append(0)
        k = 1 if rev[1] < rev[0] else 0
        ax = ax0[k]
        perp = ax0[1 - k]
        p = C @ ax
        lo, hi = float(np.percentile(p, 1)), float(np.percentile(p, 99))
        c = m + ax * (lo + hi) / 2
        res = {"c": c.tolist(), "R": [ax.tolist(), perp.tolist()], "a": max((hi - lo) / 2, 1e-3), "b": 0.0,
               "mode": "line"}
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
    """Times at which the running maximum of the (direction-signed) unwrapped phase crossed a reach
    phase (mod 2pi).  The running maximum makes backward phase jitter unable to double count a pass."""
    times = []
    ok = np.isfinite(uth)
    idx = np.nonzero(ok)[0]
    if len(idx) == 0:
        return times, -1e9
    run = uth[idx[0]] * direction
    t_run = float(ts[idx[0]])
    for j in range(1, len(idx)):
        i1 = idx[j]
        b = uth[i1] * direction
        if b <= run:
            continue
        a = run
        for r in reach:
            rr = r * direction
            k = math.ceil((a - rr) / (2 * math.pi))
            v = rr + 2 * math.pi * k
            while v <= b:
                if v > a:
                    f = (v - a) / (b - a)
                    times.append(float(t_run + f * (float(ts[i1]) - t_run)))
                v += 2 * math.pi
        run = b
        t_run = float(ts[i1])
    times.sort()
    return times, run


def _local_rate(ts, uth, kmax=10, weights=None):
    """Phase rate from the longest recent window (3..kmax frames) consistent with constant speed.
    Optional weights down-weight noisy phases (line mode near the turning points)."""
    ok = np.isfinite(uth)
    t = np.asarray(ts, float)[ok]
    u = uth[ok]
    wt = np.ones(len(u)) if weights is None else np.asarray(weights, float)[ok]
    if len(t) < 3:
        return None, None
    thr = 0.012
    if len(u) >= 8:
        uu = u[-40:]
        d2 = (uu[2:] - 2 * uu[1:-1] + uu[:-2]) * np.sqrt(wt[-40:][1:-1])
        sig = 1.4826 * float(np.median(np.abs(d2))) / math.sqrt(6.0)
        thr = max(thr, 3.0 * sig)
    best = None
    for k in range(3, min(kmax, len(t)) + 1):
        tt = t[-k:]
        uu = u[-k:]
        ww = np.sqrt(wt[-k:])
        M = np.stack([tt - tt[-1], np.ones_like(tt)], 1)
        co = np.linalg.lstsq(M * ww[:, None], uu * ww, rcond=None)[0]
        r = M @ co - uu
        rms = float(np.sqrt(np.sum(ww * ww * r * r) / max(np.sum(ww * ww), 1e-9)))
        if k > 3 and rms > thr:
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


def _count_local(t, x, y, target):
    """Distance-based pass count with hysteresis on the polyline of observed positions (closest points
    on segments between frames are included, so fast cubes that jump over the zone still count).
    A pass completes once the distance has risen 0.006 m above its in-zone minimum or the cube left the
    zone.  Returns (pass times, nearest frame indices)."""
    samples = []
    prev = None
    for i in range(len(t)):
        if not (math.isfinite(x[i]) and math.isfinite(y[i])):
            continue
        if prev is not None:
            ex = x[i] - x[prev]
            ey = y[i] - y[prev]
            e2 = ex * ex + ey * ey
            if e2 > 1e-12:
                f = ((target[0] - x[prev]) * ex + (target[1] - y[prev]) * ey) / e2
                if 0.0 < f < 1.0:
                    dd = math.hypot(x[prev] + f * ex - target[0], y[prev] + f * ey - target[1])
                    samples.append((float(t[prev] + f * (t[i] - t[prev])), dd, prev if f < 0.5 else i))
        samples.append((float(t[i]), math.hypot(x[i] - target[0], y[i] - target[1]), i))
        prev = i
    times, idxs = [], []
    inside = False
    dmin = 1e9
    best = None
    done = False
    for ts_, v, i in samples:
        if not inside:
            if v < PASS_IN:
                inside, dmin, best, done = True, v, (ts_, i), False
        else:
            if v < dmin and not done:
                dmin, best = v, (ts_, i)
            if not done and v > dmin + 0.006:
                times.append(best[0])
                idxs.append(best[1])
                done = True
            if v > PASS_OUT:
                if not done:
                    times.append(best[0])
                    idxs.append(best[1])
                inside = False
    return times, idxs


def _template_remaining(t, x, y, target, pass_t, pass_i):
    """Time to the next pass by aligning the latest frames with the previous traversal of the same stretch
    (previous pass approached from the same direction).  tau_i = alpha + k*t_i is fitted on the longest
    recent window (3..6 frames) with a small residual; predicted pass at (P_prev - alpha)/k.
    Returns remaining or None."""
    n = len(t)
    if n < 10 or not pass_t:
        return None
    k0 = n - 1
    if not np.isfinite([x[k0], y[k0], x[k0 - 2], y[k0 - 2]]).all():
        return None
    vx = (x[k0] - x[k0 - 2]) / (t[k0] - t[k0 - 2])
    vy = (y[k0] - y[k0 - 2]) / (t[k0] - t[k0 - 2])
    vn = math.hypot(vx, vy)
    if vn < 1e-4:
        return None
    best = None
    for ci in range(len(pass_i) - 1, -1, -1):
        pt, pi = pass_t[ci], pass_i[ci]
        lo = max(0, pi - 40, (pass_i[ci - 1] + 1) if ci > 0 else 0)
        seg = [j for j in range(lo, min(pi + 2, n - 4)) if np.isfinite(x[j]) and np.isfinite(y[j])]
        if len(seg) < 6:
            continue
        sx = np.asarray([x[j] for j in seg])
        sy = np.asarray([y[j] for j in seg])
        st = np.asarray([t[j] for j in seg])
        taus = []
        good = True
        for m in range(1, 7):
            i = n - m
            if i < 0 or not (math.isfinite(x[i]) and math.isfinite(y[i])):
                break
            # nearest point on the template polyline
            bt = None
            for q in range(len(seg) - 1):
                ex = sx[q + 1] - sx[q]
                ey = sy[q + 1] - sy[q]
                e2 = ex * ex + ey * ey
                if e2 < 1e-12:
                    continue
                f = ((x[i] - sx[q]) * ex + (y[i] - sy[q]) * ey) / e2
                f = min(1.0, max(0.0, f))
                dx = sx[q] + f * ex - x[i]
                dy = sy[q] + f * ey - y[i]
                dd = math.hypot(dx, dy)
                # direction agreement with the template segment
                if m < 6 and i >= 1 and math.isfinite(x[i - 1]):
                    cx_ = x[i] - x[i - 1]
                    cy_ = y[i] - y[i - 1]
                    cn = math.hypot(cx_, cy_)
                    if cn > 1e-5 and (cx_ * ex + cy_ * ey) / (cn * math.sqrt(e2)) < 0.7:
                        continue
                if bt is None or dd < bt[0]:
                    bt = (dd, st[q] + f * (st[q + 1] - st[q]))
            if bt is None or bt[0] > 0.008:
                break
            taus.append((t[i], bt[1]))
        if len(taus) < 3:
            continue
        taus = taus[::-1]
        fitb = None
        for w in range(3, len(taus) + 1):
            T = np.asarray([q[0] for q in taus[-w:]]) - t[k0]
            U = np.asarray([q[1] for q in taus[-w:]])
            M = np.stack([np.ones_like(T), T], 1)
            co = np.linalg.lstsq(M, U, rcond=None)[0]
            r = float(np.sqrt(np.mean((M @ co - U) ** 2)))
            if w > 3 and r > max(0.15, 0.0025 / vn):
                break
            fitb = co
        if fitb is None or not (0.3 < fitb[1] < 3.0):
            continue
        if fitb[0] >= pt + 0.5:
            continue
        best = (pt - fitb[0]) / fitb[1]
        break
    return best


def _plan_local(ts, xs, ys, target):
    """Shape-free planner: distance-based pass count; time to the next closest approach from a previous
    traversal of the same stretch (template) or, without one, a quadratic fit of the last positions."""
    t = np.asarray(ts, float)
    x = np.asarray(xs, float)
    y = np.asarray(ys, float)
    d = np.hypot(x - target[0], y - target[1])
    pass_t, pidx = _count_local(t, x, y, target)
    ok = np.isfinite(x) & np.isfinite(y)
    idx = np.nonzero(ok)[0][-KIN_FRAMES:]
    if len(idx) < 4 or t[idx[-1]] - t[idx[0]] > KIN_FRAMES + 2:
        return None
    tt = t[idx] - t[idx[-1]]
    M = np.stack([np.ones_like(tt), tt, tt * tt], 1)
    cx = np.linalg.lstsq(M, x[idx], rcond=None)[0]
    cy = np.linalg.lstsq(M, y[idx], rcond=None)[0]
    sgrid = np.arange(0.0, 12.0, 0.05)
    px = cx[0] + cx[1] * sgrid + cx[2] * sgrid ** 2
    py = cy[0] + cy[1] * sgrid + cy[2] * sgrid ** 2
    dd = np.hypot(px - target[0], py - target[1])
    rem = float("inf")
    for i in range(1, len(sgrid) - 1):
        if dd[i] <= dd[i - 1] and dd[i] < dd[i + 1]:
            if dd[i] < PASS_IN:
                rem = float(sgrid[i])
            break
    src = "quad"
    tr = _template_remaining(t, x, y, target, pass_t, pidx)
    if tr is not None and tr > -0.5 and (not math.isfinite(rem) or abs(tr - rem) < 3.0):
        rem = float(tr)
        src = "template"
    speed = float(math.hypot(cx[1], cy[1]))
    nxt = len(pass_t) + 1
    if rem == float("inf") and dd[0] < PASS_IN and dd[1] > dd[0]:
        nxt = len(pass_t) + 2
    return {"passes": len(pass_t), "pass_times": pass_t, "next_index": nxt, "remaining": rem,
            "rate": speed, "t_last": float(t[idx[-1]]), "fit": {"mode": "local-" + src},
            "dmin": float(np.nanmin(d)) if np.isfinite(d).any() else None, "n_reach": 0}


def _plan(ts, xs, ys, target, count):
    """Pass count from observed distances (shape-free).  Time to the next pass, in order of preference:
    (1) ellipse phase model when the path is a well-fitting ellipse/circle, (2) alignment with the
    previous same-direction traversal (template; lines, figure-eights, other closed paths),
    (3) local quadratic extrapolation."""
    loc = _plan_local(ts, xs, ys, target)
    if loc is None:
        return None
    fit = _fit_path(xs, ys)
    if fit is None or fit["mode"] != "ellipse":
        return loc
    ph = _plan_phase(ts, xs, ys, target, count, fit)
    if ph is None or not math.isfinite(ph["remaining"]):
        return loc
    out = dict(loc)
    out["remaining"] = ph["remaining"]
    out["fit"] = {"mode": "ellipse"}
    out["model_passes"] = ph["passes"]
    return out


def _plan_phase(ts, xs, ys, target, count, fit):
    """Phase-model planner for elliptical paths: dict(next_index, remaining, rate, passes...) or None."""
    th = _phases(fit, xs, ys)
    uth = _unwrap(th)
    ok = np.isfinite(uth)
    if ok.sum() < 6:
        return None
    wts = None
    if fit["mode"] == "line":
        wts = np.maximum(0.03, np.sin(np.where(np.isfinite(th), th, 0.0)) ** 2)
    rate, u_now = _local_rate(ts, uth, weights=wts)
    if rate is None or abs(rate) < 1e-3:
        return None
    direction = 1.0 if rate > 0 else -1.0
    reach, dmin = _reach_phases(fit, target)
    passes, run = _count_passes(uth, ts, reach, direction)
    a = max(u_now * direction, run)     # next reach must lie beyond everything already counted
    nxt = None
    for r in reach:
        rr = r * direction
        k = math.ceil((a - rr) / (2 * math.pi))
        v = rr + 2 * math.pi * k
        if v <= a:
            v += 2 * math.pi
        if nxt is None or v < nxt:
            nxt = v
    remaining = (nxt - u_now * direction) / abs(rate)
    # sanity: the local rate must agree with the robust recent rate (guards against phase noise, e.g.
    # line-mode turning points); otherwise do not fire on this frame.
    uu = uth[ok][-8:]
    if len(uu) >= 6:
        med = float(np.median(np.diff(uu)))
        if med * rate <= 0 or not (0.6 < abs(rate / med) < 1.6):
            remaining = float("inf")
    t_last = float(np.asarray(ts, float)[ok][-1])
    return {"passes": len(passes), "pass_times": passes, "next_index": len(passes) + 1,
            "remaining": float(remaining), "rate": float(rate), "t_last": t_last,
            "fit": fit, "dmin": dmin, "n_reach": len(reach)}


def _should_fire(plan, prev, count):
    """Fire when the count-th pass is <= LEAD+0.5 steps away and the previous frame predicted the same pass
    at (nearly) the same time.  Returns (fire, new_prev)."""
    if plan is None or not math.isfinite(plan["remaining"]):
        return False, None
    pred = plan["t_last"] + plan["remaining"]
    cur = (plan["next_index"], pred)
    if plan["next_index"] < count or plan["remaining"] > LEAD + 0.5:
        return False, cur
    ok = prev is not None and prev[0] == cur[0] and abs(prev[1] - pred) < 1.0
    return ok, cur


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
    prev = None
    while waited < MAX_WAIT:
        plan = _plan(ts, xs, ys, target, count)
        fire, prev = _should_fire(plan, prev, count)
        if fire:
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
