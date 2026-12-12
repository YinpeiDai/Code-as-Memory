"""StopCube (RoboMME-Plus) policy.

Watch the cube travel its closed path (line / ellipse / circle / figure-eight in the demos),
count every pass over the target disc from the first execution frame on, hover low above the
button and press so that the button triggers at the predicted time of the N-th pass
(N parsed from the goal).  See policy.md for evidence and uncertainties.
"""

ORDINALS = {"first": 1, "once": 1, "second": 2, "twice": 2, "third": 3, "thrice": 3, "fourth": 4,
            "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
            "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
            "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
            "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}

# --- press geometry / timing (derived from the 3 assigned demos, see task_analysis.md) ---
PRESS_XY_OFFSET = (-0.0087, 0.0019)   # expert final TCP xy minus perceived button-cap centroid
APPROACH_Z = 0.11                     # expert hover height; used as a waypoint above the button
APPROACH_PEAK = 0.028                 # peak commanded step (m) of the min-jerk approach (expert ~0.025)
HOVER_Z = 0.065                       # low hover so the press needs only a short prediction horizon
DESCENT_RATE = 0.013                  # m per step of the commanded descent ramp
Z_FLOOR = 0.012
TRIGGER_Z = 0.0369                    # measured TCP z at which the button fired (0.0362..0.0376)
AIM_LEAD = 0.5                        # aim the trigger this many frames before the predicted pass (expert: -0.6..+1.9)
# TCP z response model fitted on all recorded frames (rms 0.05 mm):
# z[t+1] = z[t] + A (c[t]-z[t]) + B (z[t]-z[t-1]) + G (c[t-1]-z[t])
DYN_A, DYN_B, DYN_G = 0.3824, 0.5841, -0.3581
HIT_IN = 0.025                        # cube-target distance that opens a pass event
HIT_OUT = 0.04                        # distance that closes it (hysteresis)
STEP_BUDGET = 1500


def _parse_count(goal):
    g = str(goal).lower().replace("-", " ")
    words = [w.strip(".,;:!?\"'()") for w in g.split()]
    for i, w in enumerate(words):
        if w in ("time", "times") and i > 0:
            p = words[i - 1]
            if p in ORDINALS:
                return ORDINALS[p]
            digits = "".join(ch for ch in p if ch.isdigit())
            if digits:
                return max(1, int(digits))
    for w in words:
        if w in ("once", "twice", "thrice"):
            return ORDINALS[w]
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


def _roll_convention(r):
    """Measured roll is reported near -pi; the expert commanded the same rotation as +pi."""
    r = float(r)
    return r + 2 * math.pi if r < -math.pi / 2 else r


def _descent_commands(n):
    return [max(HOVER_Z - DESCENT_RATE * (k + 1), Z_FLOOR) for k in range(n)]


def _trigger_steps():
    """Number of descent commands after which the modelled TCP z first drops below TRIGGER_Z."""
    z_prev = HOVER_Z
    z = HOVER_Z
    c_prev = HOVER_Z
    for k, c in enumerate(_descent_commands(40)):
        zn = z + DYN_A * (c - z) + DYN_B * (z - z_prev) + DYN_G * (c_prev - z)
        z_prev, z, c_prev = z, zn, c
        if z < TRIGGER_Z:
            return k + 1
    return 4


# ----------------------------------------------------------------- pass detection / prediction
def _track_arrays(track):
    ts, xy = [], []
    for e in track or []:
        if e is None or len(e) < 3 or e[1] is None or e[2] is None:
            continue
        ts.append(float(e[0]))
        xy.append([float(e[1]), float(e[2])])
    if not ts:
        return np.zeros(0), np.zeros((0, 2))
    ts = np.array(ts)
    xy = np.array(xy)
    order = np.argsort(ts, kind="stable")
    return ts[order], xy[order]


def _dense(ts, P, sub=10):
    """Piecewise-linear resampling between consecutive detections at most 2.5 frames apart."""
    if len(ts) == 0:
        return np.zeros(0), np.zeros((0, 2))
    if len(ts) == 1:
        return ts.copy(), P.copy()
    dt = np.diff(ts)
    good = dt <= 2.5
    u = np.arange(sub) / float(sub)
    a_t = ts[:-1][good]
    a_p = P[:-1][good]
    b_t = ts[1:][good]
    b_p = P[1:][good]
    t = (a_t[:, None] + (b_t - a_t)[:, None] * u[None, :]).reshape(-1)
    p = (a_p[:, None, :] + (b_p - a_p)[:, None, :] * u[None, :, None]).reshape(-1, 2)
    t = np.concatenate([t, ts[-1:]])
    p = np.concatenate([p, P[-1:]], 0)
    order = np.argsort(t, kind="stable")
    return t[order], p[order]


def _refine_hit(ts, P, target, th):
    """Sub-frame pass time from quadratic fits of x(t), y(t) over the 5 nearest detections."""
    if len(ts) < 4:
        return th
    i = int(np.argmin(np.abs(ts - th)))
    lo = max(0, i - 2)
    t = ts[lo:i + 3]
    p = P[lo:i + 3]
    if len(t) < 4 or t[-1] - t[0] > 6.5:
        return th
    cx = np.polyfit(t - th, p[:, 0], 2)
    cy = np.polyfit(t - th, p[:, 1], 2)
    s = np.arange(-1.5, 1.5, 0.01)
    d = np.hypot(np.polyval(cx, s) - target[0], np.polyval(cy, s) - target[1])
    j = int(np.argmin(d))
    if j == 0 or j == len(s) - 1:
        return th
    return float(th + s[j])


def _passes(ts, P, target):
    """Pass events [(time, min_dist, complete)] of the cube over the target, in time order.

    Hysteresis: an event opens below HIT_IN and closes above HIT_OUT.  The last event is
    complete once the distance has clearly risen again after its minimum.  An event whose
    minimum is the very first sample counts only if the cube started on the target (<12 mm)."""
    if target is None or len(ts) == 0:
        return []
    t, p = _dense(ts, P)
    d = np.hypot(p[:, 0] - target[0], p[:, 1] - target[1])
    ins = np.flatnonzero(d < HIT_IN)
    outs = np.flatnonzero(d > HIT_OUT)
    ev = []
    k = 0
    while k < len(ins):
        s = int(ins[k])
        j = int(np.searchsorted(outs, s))
        e = int(outs[j]) if j < len(outs) else len(d)
        seg = d[s:e]
        m = s + int(np.argmin(seg))
        complete = e < len(d) or (d[-1] > d[m] + 0.008 and t[-1] - t[m] >= 0.5)
        ev.append([float(t[m]), float(d[m]), bool(complete)])
        k = int(np.searchsorted(ins, e))
    if ev and ev[0][0] <= t[0] + 1e-9 and ev[0][1] > 0.012:
        ev = ev[1:]
    for e in ev:
        if e[2]:
            e[0] = _refine_hit(ts, P, target, e[0])
    return ev


def _predict_next_pass(ts, P, target, passes, tn):
    """Predicted time of the next pass after frame tn, or (None, reason).

    Analog method: find the most recent earlier moment where the cube was at the same place
    moving the same way (one lap ago), take the time it then needed to reach the target and
    rescale it by the ratio of the past and current speeds.  Fallback: quadratic
    extrapolation of the last 5 detections."""
    t, p = _dense(ts, P)
    if len(t) < 20 or len(ts) < 5:
        return None, "short"
    # predictions are anchored at the latest detection (frames without a detection are skipped)
    tn = float(min(tn, t[-1]))
    pn = p[-1]
    k = int(np.searchsorted(t, tn - 3))
    seg_now = p[k:]
    dtn = float(t[-1] - t[k])
    Ln = float(np.sum(np.linalg.norm(np.diff(seg_now, axis=0), axis=1))) if len(seg_now) > 1 else 0.0
    Ln = Ln / dtn if dtn > 0.5 else 0.0          # current speed (m / frame)
    vn = pn - p[k]
    nv = float(np.linalg.norm(vn))
    comp = [e[0] for e in passes if e[2]]
    if Ln > 1e-4 and nv > 1e-5 and comp:
        dist = np.hypot(p[:, 0] - pn[0], p[:, 1] - pn[1])
        cand = np.flatnonzero((t <= tn - 5) & (t >= t[0] + 3) & (dist < 0.02))
        best = None
        tlast = None
        for i in cand[::-1].tolist():
            ti = float(t[i])
            if tlast is not None and ti < tlast - 4:
                break
            nxt = [h for h in comp if h > ti]
            if not nxt or nxt[0] > tn:
                continue
            between = (t > ti) & (t <= tn)
            if not between.any() or float(dist[between].max()) < 0.03:
                continue
            j = int(np.searchsorted(t, ti - 3))
            vp = p[i] - p[j]
            npv = float(np.linalg.norm(vp))
            if npv < 1e-5 or float(np.dot(vp, vn)) < 0.7 * npv * nv:
                continue
            dtp = float(t[i] - t[j])
            if dtp < 0.5:
                continue
            Lp = float(np.sum(np.linalg.norm(np.diff(p[j:i + 1], axis=0), axis=1))) / dtp
            if Lp < 1e-5:
                continue
            if best is None or float(dist[i]) < best[0]:
                best = (float(dist[i]), ti, nxt[0], Lp)
            if tlast is None:
                tlast = ti
        if best is not None:
            di, ti, h1, Lp = best
            return float(tn + (h1 - ti) * (Lp / Ln)), "analog"
    sel = ts > tn - 5.5
    if sel.sum() >= 4:
        tt = ts[sel] - tn
        pp = P[sel]
        cx = np.polyfit(tt, pp[:, 0], 2)
        cy = np.polyfit(tt, pp[:, 1], 2)
        s = np.arange(0.0, 14.0, 0.02)
        d = np.hypot(np.polyval(cx, s) - target[0], np.polyval(cy, s) - target[1])
        j = int(np.argmin(d))
        if d[j] < 0.03 and 0 < j < len(s) - 1:
            return float(tn + s[j]), "local"
    return None, "none"


# --------------------------------------------------------------------------- memory helpers
def _mem_defaults(memory):
    m = dict(memory) if isinstance(memory, dict) else {}
    out = {
        "count_goal": m.get("count_goal"),
        "hits": m.get("hits"),
        "frame": m.get("frame"),
        "stage": m.get("stage"),
        "button": m.get("button"),
        "target": m.get("target"),
        "verified": m.get("verified"),
        "track": m.get("track"),
    }
    if out["hits"] is None:
        out["hits"] = 0
    if out["stage"] is None:
        out["stage"] = "watch"
    if out["verified"] is None:
        out["verified"] = False
    if out["track"] is None:
        out["track"] = []
    return out


def _last_says_pressed(last):
    if isinstance(last, dict):
        return bool(last.get("pressed"))
    if isinstance(last, str):
        s = last.replace(" ", "").lower()
        return '"pressed":true' in s or "'pressed':true" in s
    return False


def _last_button(last):
    """Button xy reported (and motion-checked) by the previous act_stop_cube, else None.

    `last` is the harness string "act_stop_cube -> {json}" (or a dict in offline tests)."""
    if isinstance(last, dict):
        b = last.get("button")
        if last.get("button_checked") and isinstance(b, (list, tuple)) and len(b) == 2:
            return [float(b[0]), float(b[1])]
        return None
    if not isinstance(last, str) or not last.startswith("act_stop_cube"):
        return None
    s = last.replace(" ", "")
    if '"button_checked":true' not in s:
        return None
    i = s.find('"button":[')
    if i < 0:
        return None
    j = s.find("]", i)
    if j < 0:
        return None
    parts = s[i + len('"button":['):j].split(",")
    if len(parts) != 2:
        return None
    try:
        return [float(parts[0]), float(parts[1])]
    except ValueError:
        return None


def perceive_decide(obs, goal, memory, last):
    """Parse N from the goal, update the cube track / pass count from the new frames, then
    run act_stop_cube (watch, hover, timed press) or act_hold once the press was made."""
    mem = _mem_defaults(memory)
    n = _parse_count(goal)
    mem["count_goal"] = n
    frames = [f for f in obs.frames if getattr(f, "phase", None) != "demo"]
    if not frames:
        frames = [obs.current]
    base = -1 if mem["frame"] is None else int(mem["frame"])
    worlds = [_frame_world(f) for f in frames]
    # the previous act confirmed the button by motion: adopt it (arm may now hide the scene)
    lb = _last_button(last) if base >= 0 else None
    if lb is not None:
        if mem["button"] is None or _dist(lb, mem["button"]) > 0.01:
            mem["target"] = None
            track_reset = True
        else:
            track_reset = False
        mem["button"] = lb
        mem["verified"] = True
        if track_reset:
            mem["track"] = []
    # scene (button / target) from this observation; only on the first call, before the arm
    # comes near the button (a hovering gripper would corrupt the static-object check)
    if mem["button"] is None or (not mem["verified"] and base < 0):
        pick = [worlds[0]] if len(worlds) == 1 else [worlds[0], worlds[-1]]
        sc = _parse_scene(pick)
        if sc["button"] is not None and (mem["button"] is None or sc["verified"]):
            mem["button"] = sc["button"]
            mem["verified"] = bool(sc["verified"])
        if mem["target"] is None and sc["target"] is not None:
            mem["target"] = sc["target"]
    track = list(mem["track"])
    for k, w in enumerate(worlds):
        t = base + 1 + k
        if w[0] is None or mem["button"] is None:
            continue
        c = _cube_xy(w[0], w[1], mem["button"])
        if c is not None:
            track.append([t, round(c[0], 5), round(c[1], 5)])
        if mem["target"] is None:
            g = _target_xy(w[0], w[1], mem["button"], c)
            if g is not None:
                mem["target"] = [round(g[0], 5), round(g[1], 5)]
    mem["track"] = track
    mem["frame"] = base + len(frames)
    if mem["target"] is not None:
        ts, P = _track_arrays(track)
        mem["hits"] = sum(1 for e in _passes(ts, P, mem["target"]) if e[2])
    zs = [float(np.asarray(f.tcp)[2]) for f in frames if getattr(f, "tcp", None) is not None]
    if mem["stage"] == "watch" and base >= 0 and (_last_says_pressed(last) or
                                                  (zs and min(zs) < TRIGGER_Z + 0.002)):
        mem["stage"] = "pressed"
    if mem["stage"] == "pressed":
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 50}}}
    args = {"count": n, "t0": int(mem["frame"]), "track": track, "button": mem["button"],
            "target": mem["target"], "verified": bool(mem["verified"])}
    return {"memory": mem, "act": {"tool": "act_stop_cube", "args": args}}


# ------------------------------------------------------------------------------- actions
def act_hold(robot, steps=50):
    """Hold the current TCP pose with the gripper closed for `steps` control steps."""
    f = robot.now()
    tcp = [float(v) for v in np.asarray(f.tcp)[:6]]
    roll = _roll_convention(tcp[3])
    for _ in range(int(steps)):
        robot.step(tcp[0], tcp[1], tcp[2], roll, tcp[4], tcp[5], -1.0)
    return {"held": int(steps)}


def act_stop_cube(robot, count=1, t0=0, track=None, button=None, target=None, verified=False):
    """Watch the cube (front RGB-D), move to a low hover above the button and press it so the
    button fires at the predicted time of the count-th pass of the cube over the target.

    t0 is the global execution-frame index of robot.now(); track holds earlier detections
    [frame, x, y]; button/target are world xy (re-estimated when None / unverified).
    Returns pressed=True after the press, or status='continue' when the step budget ran out."""
    count = max(1, int(count))
    f0 = robot.now()
    tcp0 = [float(v) for v in np.asarray(f0.tcp)[:6]]
    rpy = [_roll_convention(tcp0[3]), tcp0[4], tcp0[5]]
    tr = [list(e) for e in (track or []) if e is not None and len(e) >= 3]
    state = {"t": int(t0), "seen": 0, "steps": 0}
    scene = {"button": list(button) if button is not None else None,
             "target": list(target) if target is not None else None}
    w0 = _frame_world(f0)
    early = [(int(t0), w0)]
    if scene["button"] is None:
        sc = _parse_scene([w0])
        scene["button"] = sc["button"]
        if scene["target"] is None:
            scene["target"] = sc["target"]
        if sc["button"] is not None and w0[0] is not None and not any(int(e[0]) == int(t0) for e in tr):
            c = _cube_xy(w0[0], w0[1], sc["button"])
            if c is not None:
                tr.append([int(t0), c[0], c[1]])
    if scene["button"] is None:
        for _ in range(3):
            robot.step(tcp0[0], tcp0[1], tcp0[2], rpy[0], rpy[1], rpy[2], -1.0)
        return {"error": "button not found", "pressed": False}

    def observe():
        frs = robot.frames()
        new = frs[state["seen"]:]
        state["seen"] = len(frs)
        for fr in new:
            if getattr(fr, "phase", None) == "demo":
                continue
            state["t"] += 1
            w = _frame_world(fr)
            if len(early) < 6:
                early.append((state["t"], w))
            if w[0] is None:
                continue
            c = _cube_xy(w[0], w[1], scene["button"])
            if c is not None:
                tr.append([state["t"], c[0], c[1]])
            if scene["target"] is None:
                g = _target_xy(w[0], w[1], scene["button"], c)
                if g is not None:
                    scene["target"] = g

    def step(x, y, z, g=-1.0):
        robot.step(x, y, z, rpy[0], rpy[1], rpy[2], g)
        state["steps"] += 1
        observe()

    # 1. confirm which tall object is the (static) button by watching 3 steps
    if not verified:
        for _ in range(3):
            step(tcp0[0], tcp0[1], tcp0[2])
        sc = _parse_scene([early[0][1], early[-1][1]])
        if sc["button"] is not None and _dist(sc["button"], scene["button"]) > 0.01:
            scene["button"] = sc["button"]
            scene["target"] = sc["target"]
            keep = set(int(e[0]) for e in early)
            tr = [e for e in tr if int(e[0]) not in keep]
            for te, w in early:
                if w[0] is not None:
                    c = _cube_xy(w[0], w[1], scene["button"])
                    if c is not None:
                        tr.append([te, c[0], c[1]])
        if scene["target"] is None and sc["target"] is not None:
            scene["target"] = sc["target"]
    bx, by = scene["button"]
    px, py = bx + PRESS_XY_OFFSET[0], by + PRESS_XY_OFFSET[1]

    # 2. approach: above the button at the expert hover height, then down to the low hover
    cur = [float(v) for v in np.asarray(robot.now().tcp)[:3]]
    at_hover = (math.hypot(cur[0] - px, cur[1] - py) < 0.01 and abs(cur[2] - HOVER_Z) < 0.01)
    if not at_hover:
        p1 = [px, py, APPROACH_Z]
        D = math.sqrt(sum((p1[i] - cur[i]) ** 2 for i in range(3)))
        n1 = int(min(80, max(12, math.ceil(1.875 * D / APPROACH_PEAK))))
        for q in _min_jerk(cur, p1, n1):
            step(q[0], q[1], q[2])
        for q in _min_jerk(p1, [px, py, HOVER_Z], 7):
            step(q[0], q[1], q[2])
    for _ in range(3):
        step(px, py, HOVER_Z)

    # 3. hover, count passes, predict the final one, start the press at the right step
    k_trig = _trigger_steps()
    pred = None
    why = ""
    passes = []
    started = False
    while state["steps"] < STEP_BUDGET - 40:
        tn = float(state["t"])
        ts, P = _track_arrays(tr)
        if scene["target"] is not None:
            passes = _passes(ts, P, scene["target"])
            done = sum(1 for e in passes if e[2])
            if done >= count - 1:
                prev = pred
                pred, why = _predict_next_pass(ts, P, scene["target"], passes, tn)
                stable = prev is not None and pred is not None and abs(pred - prev) < 1.0
                fps = max(1, int(round((state["t"] - t0) / float(max(1, state["steps"])))))
                if stable and pred - AIM_LEAD - (tn + k_trig * fps) <= 0.5 * fps:
                    started = True
                    break
        step(px, py, HOVER_Z)
    if not started:
        return {"pressed": False, "status": "continue", "hits": sum(1 for e in passes if e[2]),
                "button": [bx, by], "button_checked": True, "target": scene["target"],
                "t": state["t"]}

    # 4. press: fixed ramp; the button fires ~k_trig steps after the start (model)
    t_start = state["t"]
    zmin = 1.0
    for zc in _descent_commands(k_trig + 5):
        step(px, py, zc)
        zmin = min(zmin, float(np.asarray(robot.now().tcp)[2]))
    for _ in range(5):
        step(px, py, Z_FLOOR)
        zmin = min(zmin, float(np.asarray(robot.now().tcp)[2]))
    # still running: the trigger was not accepted; rise and report
    for q in _min_jerk([px, py, Z_FLOOR], [px, py, HOVER_Z], 8):
        step(q[0], q[1], q[2])
    return {"pressed": True, "count": count, "start_frame": t_start, "pred_pass": pred,
            "pred_mode": why, "k_trig": k_trig, "z_min": zmin,
            "hits": sum(1 for e in passes if e[2]), "button": [bx, by], "button_checked": True,
            "target": scene["target"]}
