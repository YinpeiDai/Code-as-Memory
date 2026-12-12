"""Target-motion estimation: front-camera target samples (step, x, y, n) and a first-harmonic periodic model."""

PER_MIN = 40.0         # plausible target-motion period range (steps)
PER_MAX = 1000.0
TGT_MIN_FRAC = 0.6     # reject target samples whose pixel count is below this fraction of the batch max (occluded)
STATIC_TOL = 0.006     # 80th-percentile deviation (m) under which the target is treated as static


def _tgt_sample(frame, cam="front"):
    """(x, y, n_points) of the largest target-coloured blob on the table seen by `cam`, or None."""
    rgb = getattr(frame, cam + "_rgb", None)
    if rgb is None:
        return None
    P = _backproject(frame, cam, _color_mask(rgb, "target"))
    if len(P) == 0:
        return None
    P = P[(P[:, 2] > -0.02) & (P[:, 2] < 0.03) & (P[:, 0] > -0.45)]
    if len(P) < 15:
        return None
    C = _largest_cluster(P, 0.06)
    if C is None or len(C) < 15:
        return None
    c = (C[:, :2].min(0) + C[:, :2].max(0)) / 2
    return [float(c[0]), float(c[1]), int(len(C))]


def _collect_samples(frames, stride=2):
    """Front-camera target samples [step, x, y, n] from a list of frames (every `stride`-th plus last)."""
    out = []
    idx = list(range(0, len(frames), stride))
    if len(frames) and idx[-1] != len(frames) - 1:
        idx.append(len(frames) - 1)
    for i in idx:
        f = frames[i]
        s = _tgt_sample(f, "front")
        if s is not None:
            out.append([float(f.step), s[0], s[1], float(s[2])])
    return out


def _clean(S):
    """Drop partially occluded samples (pixel count well below the max of nearby samples)."""
    if len(S) == 0:
        return np.zeros((0, 4))
    A = np.asarray(S, dtype=float)
    keep = np.ones(len(A), dtype=bool)
    for i in range(len(A)):
        near = np.abs(A[:, 0] - A[i, 0]) <= 40
        keep[i] = A[i, 3] >= TGT_MIN_FRAC * A[near, 3].max()
    return A[keep]


def _design(t, per):
    w = 2 * math.pi / per
    return np.stack([np.ones_like(t), np.cos(w * t), np.sin(w * t)], 1)


def _fit_per(t, X, Y, per, iters=3):
    m = np.ones(len(t), dtype=bool)
    cx = cy = None
    r = None
    for _ in range(iters):
        M = _design(t, per)
        if m.sum() < 5:
            break
        cx = np.linalg.lstsq(M[m], X[m], rcond=None)[0]
        cy = np.linalg.lstsq(M[m], Y[m], rcond=None)[0]
        r = np.hypot(M @ cx - X, M @ cy - Y)
        thr = max(0.004, 3.0 * float(np.median(r[m])))
        m = r < thr
    if cx is None:
        return None
    return float(np.median(r[m])) if m.sum() else 1.0, cx, cy, int(m.sum())


def _segments(A, still_v=0.0008, max_gap=10):
    """Split time-sorted clean samples into moving segments; a sample is 'still' when the target moved
    < still_v m/step over its +-4-step neighbourhood. Returns (list of index arrays, still flags)."""
    n = len(A)
    still = np.zeros(n, dtype=bool)
    for i in range(n):
        m = np.abs(A[:, 0] - A[i, 0]) <= 4
        idx = np.nonzero(m)[0]
        dt = A[idx[-1], 0] - A[idx[0], 0]
        if dt >= 3:
            v = math.hypot(A[idx[-1], 1] - A[idx[0], 1], A[idx[-1], 2] - A[idx[0], 2]) / dt
            still[i] = v < still_v
    segs = []
    cur = []
    for i in range(n):
        if still[i] or (cur and A[i, 0] - A[cur[-1], 0] > max_gap):
            if len(cur) >= 3:
                segs.append(np.array(cur))
            cur = [] if still[i] else [i]
            continue
        cur.append(i)
    if len(cur) >= 3:
        segs.append(np.array(cur))
    return segs, still


def _fit_periodic(t, X, Y):
    if len(t) < 8:
        return None
    best = None
    for per in np.geomspace(PER_MIN, PER_MAX, 120):
        f = _fit_per(t, X, Y, float(per), iters=1)
        if f is not None and (best is None or f[0] < best[0]):
            best = (f[0], float(per))
    if best is None:
        return None
    p0 = best[1]
    best = None
    for per in np.linspace(p0 * 0.95, p0 * 1.05, 41):
        f = _fit_per(t, X, Y, float(per), iters=3)
        if f is not None and (best is None or f[0] < best[0]):
            best = (f[0], float(per), f[1], f[2], f[3])
    return best


def _ref_ok(ref):
    return isinstance(ref, (list, tuple)) and len(ref) == 9 and PER_MIN <= float(ref[0]) <= PER_MAX


def _plausible(per, cx, cy):
    amp = math.hypot(cx[1], cx[2]) + math.hypot(cy[1], cy[2])
    return PER_MIN <= per <= PER_MAX and amp < 0.5 and abs(cx[0]) < 0.5 and abs(cy[0]) < 0.5


def _fit_motion(S, ref=None):
    """Model of the target from samples [[step, x, y, n], ...]:
    {"kind": "static", "c"} when it has not moved; otherwise {"kind": "periodic", "per", "cx", "cy", "shift",
    "res", ...}: a first-harmonic closed path fitted on the longest moving segment (the target may pause, e.g.
    while the cube rests on it), with the time shift re-estimated from the latest moving samples, or
    {"kind": "paused", "c"} when the latest samples show the target standing still. None: too little evidence."""
    A = _clean(S)
    if len(A) < 6:
        return None
    A = A[np.argsort(A[:, 0])]
    t, X, Y = A[:, 0], A[:, 1], A[:, 2]
    med = np.array([np.median(X), np.median(Y)])
    dev = np.hypot(X - med[0], Y - med[1])
    span = float(t.max() - t.min())
    if float(np.percentile(dev, 80)) < STATIC_TOL and span >= 15:
        return {"kind": "static", "c": [float(med[0]), float(med[1])], "n": int(len(A)), "span": span}
    segs, still = _segments(A)
    tl = t[-1]
    rec = np.nonzero(t >= tl - 8)[0]
    if len(rec) >= 3 and still[rec].all():
        c = [float(np.median(X[rec])), float(np.median(Y[rec]))]
        return {"kind": "paused", "c": c, "since": float(t[rec[0]]), "n": int(len(A))}
    if not segs:
        return None
    segs = [s for s in segs if len(s) >= 4]
    if not segs:
        return None
    longest = max(segs, key=lambda s: A[s[-1], 0] - A[s[0], 0])
    lspan = float(A[longest[-1], 0] - A[longest[0], 0])
    fit = None
    if len(longest) >= 8 and lspan >= 12 and not (_ref_ok(ref) and float(ref[7]) >= lspan):
        fit = _fit_periodic(t[longest], X[longest], Y[longest])
        if fit is not None and not _plausible(fit[1], fit[2], fit[3]):
            fit = None
    if fit is None and _ref_ok(ref):
        model = {"kind": "periodic", "per": float(ref[0]), "cx": [float(v) for v in ref[1:4]],
                 "cy": [float(v) for v in ref[4:7]], "res": float(ref[8]), "n": int(len(A)), "inl": 0,
                 "seg": [], "shift": 0.0, "tmax": float(tl), "span": float(ref[7]), "from_ref": True}
        others = [s for s in segs if A[s[-1], 0] - A[s[0], 0] >= 8]
        longest = None
    elif fit is None:
        return None
    else:
        res, per, cx, cy, ninl = fit
        model = {"kind": "periodic", "per": per, "cx": [float(v) for v in cx], "cy": [float(v) for v in cy],
                 "res": res, "n": int(len(A)), "inl": ninl,
                 "seg": [float(A[longest[0], 0]), float(A[longest[-1], 0])],
                 "shift": 0.0, "tmax": float(tl), "span": lspan}
        others = [s for s in segs if s[-1] != longest[-1] and A[s[-1], 0] - A[s[0], 0] >= 8]
    if others:
        # joint refit: remove each other segment's time shift (pauses) and refit on all moving samples
        base = lspan if longest is not None else 0.0
        for _ in range(2):
            tu = [t[longest]] if longest is not None else []
            xs = [X[longest]] if longest is not None else []
            ys = [Y[longest]] if longest is not None else []
            for s in others:
                d = _phase_shift(model, t[s], X[s], Y[s])
                tu.append(t[s] - d)
                xs.append(X[s])
                ys.append(Y[s])
            tu = np.concatenate(tu)
            xs = np.concatenate(xs)
            ys = np.concatenate(ys)
            best = None
            for pp in np.linspace(model["per"] * 0.94, model["per"] * 1.06, 49):
                f = _fit_per(tu, xs, ys, float(pp), iters=3)
                if f is not None and (best is None or f[0] < best[0]):
                    best = (f[0], float(pp), f[1], f[2], f[3])
            if best is None or best[0] > 2.5 * model["res"] + 0.002 or not _plausible(best[1], best[2], best[3]):
                break
            nspan = base + float(sum(A[s[-1], 0] - A[s[0], 0] for s in others))
            if model.get("from_ref") and nspan < float(model["span"]):
                break
            model["res"], model["per"] = best[0], best[1]
            model["cx"], model["cy"] = [float(v) for v in best[2]], [float(v) for v in best[3]]
            model["inl"] = best[4]
            model["joint"] = len(others) + 1
            model["span"] = nspan
            model["from_ref"] = False
    model["ref"] = [model["per"]] + list(model["cx"]) + list(model["cy"]) + [float(model["span"]), float(model["res"])]
    # time shift from the latest run of moving samples (after the last still sample or a > 10-step gap)
    start = 0
    for i in range(len(A) - 1, 0, -1):
        if still[i] or A[i, 0] - A[i - 1, 0] > 10:
            start = i + 1 if still[i] else i
            break
    run = np.arange(start, len(A))
    if len(run) == 0:
        run = segs[-1]
    if longest is None or run[-1] != longest[-1] or run[0] != longest[0]:
        sel = run[-15:]
        model["shift"] = _phase_shift(model, t[sel], X[sel], Y[sel])
    sel = run[-10:]
    pr = np.array([_pred(model, tt) for tt in t[sel]])
    model["recent_res"] = float(np.median(np.hypot(pr[:, 0] - X[sel], pr[:, 1] - Y[sel])))
    model["recent_n"] = int(len(sel))
    model["recent_t"] = float(t[sel][-1])
    return model


def _phase_shift(model, t, X, Y):
    """Time shift d minimising the misfit of model(t - d) to the samples (pause-induced phase lag)."""
    per = model["per"]
    best = None
    for d in np.arange(-per / 2, per / 2, 1.0):
        M = _design(t - d, per)
        e = float(np.sum(np.hypot(M @ np.asarray(model["cx"]) - X, M @ np.asarray(model["cy"]) - Y)))
        if best is None or e < best[0]:
            best = (e, d)
    d0 = best[1]
    for d in np.arange(d0 - 1.0, d0 + 1.0, 0.1):
        M = _design(t - d, per)
        e = float(np.sum(np.hypot(M @ np.asarray(model["cx"]) - X, M @ np.asarray(model["cy"]) - Y)))
        if e < best[0]:
            best = (e, d)
    return float(best[1])


def _pred(model, t):
    """Predicted target world xy at step t."""
    if model is None:
        return None
    if model["kind"] in ("static", "paused"):
        return [model["c"][0], model["c"][1]]
    M = _design(np.array([float(t) - model.get("shift", 0.0)]), model["per"])[0]
    return [float(M @ np.asarray(model["cx"])), float(M @ np.asarray(model["cy"]))]


LEAD = 2.5             # command lead (steps): measured TCP lags the setpoint ~1.5 steps, plus one step ahead
Z_APPROACH = 0.07      # TCP height while closing in on the moving target
Z_RELEASE = 0.03       # TCP height at release (held cube bottom ~1 cm above table, ~2 mm above the disc)


def _better_ref(a, b):
    """The reference model backed by the longer moving span."""
    if not _ref_ok(a):
        return b if _ref_ok(b) else None
    if not _ref_ok(b):
        return a
    return b if float(b[7]) > float(a[7]) else a


def _safe_fit(S, ref):
    try:
        return _fit_motion(S, ref)
    except (ValueError, TypeError, IndexError, ArithmeticError, np.linalg.LinAlgError):
        return None


def _place_tracked(robot, S0, yaw, travel_z, max_iter=320, k_start=0, ref=None):
    """Follow the (possibly moving) target with the held cube, lower onto it and release when aligned.
    S0: prior target samples [[step, x, y, n], ...]; new front-camera samples are added every step.
    ref: reference periodic model (from the longest moving span seen so far) used when recent data are short."""
    S = [list(s) for s in S0][-200:]
    k0 = k_start
    model = None
    last_fit = -100
    phase = "approach"
    z_cmd = float(robot.now().tcp[2])
    p_cmd = np.asarray(robot.now().tcp[:2], dtype=float).copy()
    n_open = 0
    best_err = 1.0
    rel = None
    for it in range(max_iter):
        fl = robot.frames()
        for f in fl[k0:]:
            s = _tgt_sample(f, "front")
            if s is not None:
                S.append([float(f.step), s[0], s[1], float(s[2])])
        k0 = len(fl)
        if len(S) > 220:
            S = S[-200:]
        now = robot.now()
        t = float(now.step)
        if phase != "release" and (model is None or it - last_fit >= 4):
            mm = _safe_fit(S, ref)
            if mm is not None:
                model = mm
                if mm.get("ref") is not None:
                    ref = _better_ref(ref, mm["ref"])
            last_fit = it
        tcp = np.asarray(now.tcp[:3], dtype=float)
        if model is None:
            robot.step(tcp[0], tcp[1], max(Z_APPROACH, min(travel_z, z_cmd)), math.pi, 0.0, yaw, -1.0)
            continue
        pn = _pred(model, t)
        pl = _pred(model, t + LEAD)
        goal_now = np.array([pn[0] + XOFF, pn[1] + YOFF])
        goal_lead = np.array([pl[0] + XOFF, pl[1] + YOFF])
        goal_lead = np.clip(goal_lead, [-0.40, -0.40], [0.30, 0.40])
        err = float(np.linalg.norm(tcp[:2] - goal_now))
        grip = -1.0
        if phase == "approach":
            d = goal_lead - p_cmd
            n = float(np.linalg.norm(d))
            p_cmd = goal_lead if n < 0.02 else p_cmd + d * (0.02 / n)
            z_cmd = max(Z_APPROACH, z_cmd - 0.015)
            if err < 0.012 and tcp[2] < Z_APPROACH + 0.01:
                phase = "descend"
        elif phase == "descend":
            p_cmd = goal_lead
            if err > 0.02:
                z_cmd = min(Z_APPROACH, z_cmd + 0.006)
            else:
                z_cmd = max(Z_RELEASE, z_cmd - 0.006)
            best_err = min(best_err, err)
            late = it > max_iter - 40
            if tcp[2] < Z_RELEASE + 0.004 and (err < 0.006 or (late and err < 0.015)):
                phase = "release"
                rel = {"err": err, "tcp": [float(v) for v in tcp], "step": t, "pred": pn}
        if phase == "release":
            if n_open < 2:
                p_cmd = goal_lead      # keep pace while the fingers start to open, then hold still
            grip = 1.0
            n_open += 1
        robot.step(p_cmd[0], p_cmd[1], z_cmd, math.pi, 0.0, yaw, grip)
        if n_open >= 5:
            break
    if rel is None:
        f = robot.now()
        for _ in range(6):
            robot.step(f.tcp[0], f.tcp[1], f.tcp[2], math.pi, 0.0, yaw, 1.0)
        rel = {"err": None, "tcp": [float(v) for v in f.tcp], "step": float(f.step), "timeout": True}
    f = robot.now()
    cube_xy = [float(p_cmd[0]) - XOFF, float(p_cmd[1]) - YOFF]
    k_rel = len(robot.frames())
    _move(robot, f.tcp[0], f.tcp[1], travel_z, yaw, 1.0, vmax=0.015)
    _hold(robot, f.tcp[0], f.tcp[1], travel_z, yaw, 1.0, 6)
    rel["post"] = _post_release(robot.frames()[max(0, k_rel - 2):], cube_xy)
    rel["tcp"] = [float(v) for v in f.tcp]
    rel["cube_xy"] = cube_xy
    rel["model"] = None if model is None else {k: model[k] for k in model if k in ("kind", "per", "res", "n", "c")}
    rel["ref"] = ref
    rel["best_err"] = best_err
    return rel


def _post_release(frames, cube_xy):
    """Did the target stop by the released cube ('paused'), keep moving ('moved') or is it unclear?
    Raw front-camera target detections after the gripper opened (the cube may hide much of the ring):
    paused = the last >= 4 steps of detections stay within 6 mm and lie within 8 cm of the cube;
    moved = the last detections still travel (> 1.5 mm/step over >= 4 steps) or end > 8 cm from the cube."""
    P = []
    for f in frames:
        s = _tgt_sample(f, "front")
        if s is not None:
            P.append([float(f.step), s[0], s[1]])
    if len(P) < 3:
        return "unclear"
    P = np.asarray(P)
    tail = P[P[:, 0] >= P[-1, 0] - 6]
    if len(tail) < 3 or tail[-1, 0] - tail[0, 0] < 4:
        return "unclear"
    tdisp = float(np.max(np.hypot(tail[:, 1] - tail[-1, 1], tail[:, 2] - tail[-1, 2])))
    speed = math.hypot(tail[-1, 1] - tail[0, 1], tail[-1, 2] - tail[0, 2]) / float(tail[-1, 0] - tail[0, 0])
    dist = math.hypot(tail[-1, 1] - cube_xy[0], tail[-1, 2] - cube_xy[1])
    if tdisp < 0.006 and dist < 0.08:
        return "paused"
    if speed > 0.0015 or dist > 0.08:
        return "moved"
    return "unclear"
