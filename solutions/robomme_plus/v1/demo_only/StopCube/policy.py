"""StopCube (RoboMME-Plus) policy.

Goal: "press the button to stop the cube just as it reaches the target for the N-th time".
The cube moves along a closed path (ellipse / circle / figure-8 seen in demos) through the target
disc; its speed changes from lap to lap.  The policy (one act call):
  1. holds still a few steps and finds the button (static, unsaturated raised object) and the
     target disc (static flat disc) from front depth;
  2. moves above the button and lowers to a pre-press height Z_PRE, tracking the cube every step;
  3. counts target passes (local minima of cube-target distance < PASS_IN) from execution start;
  4. predicts the next pass time by matching the current cube state against the previous lap of
     the recorded path (time-warped by the current speed ratio), and fires a fixed 4-step press
     profile so that the button triggers ~LEAD steps before the N-th pass.
"""

ORDINALS = {"first": 1, "once": 1, "second": 2, "twice": 2, "third": 3, "thrice": 3,
            "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9,
            "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14,
            "fifteenth": 15, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}

PRESS_OFFSET = (-0.009, 0.002)   # expert TCP at button trigger minus depth-measured cap centre
HOVER_Z = 0.115
Z_PRE = 0.060                    # pre-press TCP height (trigger occurs at measured z ~0.0365)
# Commanded TCP z after the pre-press hold.  With the controller model fitted on the demos
# (dz = 0.382(u-z) + 0.584 dz_prev - 0.358(u_prev-z)) the measured z is 0.042 after command 3
# and 0.032 after command 4, i.e. the trigger (measured z ~0.0362-0.0376) falls in command 4
# with ~4.5 mm margin on both sides.
PRESS_PROFILE = [0.0475, 0.045, 0.0275, 0.015, 0.015, 0.015, 0.015, 0.015, 0.015, 0.015,
                 0.015, 0.015]
CAP_TOP = 0.0330                 # depth-measured cap top above the table plane (all demos 0.0328-0.0331)
PRESS_LATENCY = 4                # steps from first press command to the trigger (controller model)
LEAD = 0.6                        # aim the trigger this many steps before the predicted pass
PASS_IN = 0.03                   # a pass = local minimum of cube-target distance below this
PASS_OUT = 0.045
MATCH_R = 0.02                   # path-matching radius (m)
MATCH_SAMPLES = 4                # recent samples used to estimate the lap time-warp rate
RATE_MIN = 0.5                   # allowed speed ratio current lap / reference lap
RATE_MAX = 2.0
APPROACH_STEPS = 26
LOWER_STEPS = 6


def _parse_count(goal):
    g = str(goal).lower().replace("-", " ")
    words = [w.strip(".,;:!?\"'") for w in g.split()]
    for i, w in enumerate(words):
        if w in ("time", "times") and i > 0:
            p = words[i - 1]
            if p in ORDINALS:
                return ORDINALS[p]
            digits = "".join(ch for ch in p if ch.isdigit())
            if digits:
                return max(1, int(digits))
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


def _num(v, default):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    return x


def _is_demo(frame):
    ph = getattr(frame, "phase", None)
    return isinstance(ph, str) and ph.lower().startswith("demo")


def _new_state(target, passes_seen, last_pass):
    return {"ts": [], "xs": [], "ys": [], "d": [], "passes": [], "n_prior": int(passes_seen),
            "inside": False, "armed": True, "min_d": 1.0, "min_i": -1, "target": target,
            "last_pass": last_pass, "t_cur": None}


def _finalize(st):
    i = st["min_i"]
    ts = st["ts"]
    d = st["d"]
    tm = ts[i]
    if 1 <= i < len(ts) - 1:
        lo = max(0, i - 2)
        hi = min(len(ts), i + 3)
        tt = np.array(ts[lo:hi], dtype=float)
        dd = np.array(d[lo:hi], dtype=float) ** 2
        if len(tt) >= 3:
            c = np.polyfit(tt - tt.mean(), dd, 2)
            if c[0] > 0:
                cand = -c[1] / (2 * c[0]) + tt.mean()
                if abs(cand - tm) <= 1.0:
                    tm = float(cand)
    lp = st["last_pass"]
    if lp is None or tm > lp + 2.0:
        st["passes"].append(float(tm))
        st["last_pass"] = float(tm)
    st["inside"] = False
    st["armed"] = False
    st["min_d"] = 1.0
    st["min_i"] = -1


def _add_sample(st, t, xy):
    """Append a cube observation and update pass counting.

    A pass is a local minimum of the cube-target distance below PASS_IN.  It is finalized one
    sample after the minimum (distance rising by > 3 mm); a new pass needs the cube to leave
    beyond PASS_OUT first, so one visit is never counted twice."""
    if st["t_cur"] is None or t > st["t_cur"]:
        st["t_cur"] = float(t)      # latest frame stamp, even without a cube detection
    if xy is None:
        return
    if st["ts"] and t <= st["ts"][-1]:
        return
    tg = st["target"]
    dist = math.hypot(xy[0] - tg[0], xy[1] - tg[1])
    st["ts"].append(float(t))
    st["xs"].append(float(xy[0]))
    st["ys"].append(float(xy[1]))
    st["d"].append(float(dist))
    i = len(st["ts"]) - 1
    if not st["armed"]:
        if dist > PASS_OUT:
            st["armed"] = True
        return
    if dist < PASS_IN and i > 0:
        if not st["inside"]:
            st["inside"] = True
            st["min_d"] = dist
            st["min_i"] = i
        elif dist < st["min_d"]:
            st["min_d"] = dist
            st["min_i"] = i
    if st["inside"]:
        if dist > PASS_OUT or (i > st["min_i"] and dist > st["min_d"] + 0.003):
            _finalize(st)


def _passes_done(st):
    """Number of passes completed so far (earlier act calls + this call)."""
    return st["n_prior"] + len(st["passes"])


def _match_run(ts, P, V, pc, vc, lo, hi):
    """Best reference time tau in [lo, hi) where the recorded path passed pc moving like vc.

    Scans backwards from hi and takes the closest sample of the most recent run of samples
    within MATCH_R of pc with a consistent heading; refines by projecting onto the adjacent
    segment.  Returns (tau, distance) or None."""
    n = len(ts)
    sp = math.hypot(vc[0], vc[1])
    best = None
    started = False
    for j in range(n - 2, 0, -1):
        if ts[j] >= hi:
            continue
        if ts[j] < lo:
            break
        dj = math.hypot(P[j, 0] - pc[0], P[j, 1] - pc[1])
        ok = dj < MATCH_R
        if ok:
            vj = V[j]
            spj = math.hypot(vj[0], vj[1])
            if sp > 1e-6 and spj > 1e-6 and (vj[0] * vc[0] + vj[1] * vc[1]) / (sp * spj) < 0.5:
                ok = False
        if ok:
            started = True
            if best is None or dj < best[1]:
                best = (j, dj)
        elif started:
            break
    if best is None:
        return None
    j = best[0]
    k = j + 1 if math.hypot(P[j + 1, 0] - pc[0], P[j + 1, 1] - pc[1]) <= \
        math.hypot(P[j - 1, 0] - pc[0], P[j - 1, 1] - pc[1]) else j - 1
    i0 = min(j, k)
    i1 = max(j, k)
    ab = P[i1] - P[i0]
    L2 = float(ab @ ab)
    u = 0.0
    if L2 > 1e-12:
        u = float(np.clip((np.asarray(pc) - P[i0]) @ ab / L2, 0.0, 1.0))
    return (float(ts[i0] + u * (ts[i1] - ts[i0])), float(best[1]))


def _theil_sen(x, y):
    sl = []
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            if x[j] != x[i]:
                sl.append((y[j] - y[i]) / (x[j] - x[i]))
    if not sl:
        return None
    return float(np.median(sl))


def _predict_next(st):
    """Predicted stamp of the next target pass, or None.  Returns (t_pred, method).

    'lap': the latest samples (after the last counted pass) are matched against the previous
    lap of the recorded path; the matched reference times give a time-warp rate r (the cube's
    speed changes from lap to lap) and the reference time-to-pass is rescaled by r.
    'linear': constant-velocity closest approach (used before a full lap is recorded)."""
    ts = np.array(st["ts"], dtype=float)
    n = len(ts)
    if n < 5:
        return None, "few"
    P = np.stack([np.array(st["xs"]), np.array(st["ys"])], 1)
    V = np.zeros_like(P)
    V[1:-1] = (P[2:] - P[:-2]) / np.maximum(ts[2:] - ts[:-2], 1e-6)[:, None]
    V[0] = V[1]
    V[-1] = (P[-1] - P[-2]) / max(ts[-1] - ts[-2], 1e-6)
    tg = np.array(st["target"], dtype=float)
    t_now = ts[-1]
    passes = st["passes"]
    if passes:
        if t_now - passes[-1] < 2.5:
            return None, "just_passed"
        recent = [c for c in range(n - 1, 1, -1) if ts[c] > passes[-1] + 1.5][:MATCH_SAMPLES]
        if len(recent) >= 2:
            c0 = recent[0]
            vc0 = (P[c0] - P[c0 - 2]) / max(ts[c0] - ts[c0 - 2], 1e-6)
            m0 = _match_run(ts, P, V, P[c0], vc0, -1e9, passes[-1])
            if m0 is not None:
                tt = [ts[c0]]
                uu = [m0[0]]
                for c in recent[1:]:
                    dt_ = ts[c0] - ts[c]
                    vcc = V[c] if c < n - 1 else vc0
                    m = _match_run(ts, P, V, P[c], vcc, m0[0] - RATE_MAX * dt_ - 2.0,
                                   min(passes[-1], m0[0] - RATE_MIN * dt_ + 2.0))
                    if m is not None:
                        tt.append(ts[c])
                        uu.append(m[0])
                if len(tt) >= 2:
                    r = _theil_sen(tt, uu)
                    if r is not None:
                        r = min(max(r, RATE_MIN), RATE_MAX)
                        tau_now = float(np.median([u - r * (t - t_now) for t, u in zip(tt, uu)]))
                        nxt = [p for p in passes if p > tau_now]
                        if nxt and t_now - tau_now > 4.0:
                            tp = t_now + (nxt[0] - tau_now) / r
                            if tp > passes[-1] + 3.0:
                                return tp, "lap"
    # fallback: constant-velocity closest approach over a short horizon
    k = max(0, n - 3)
    v = (P[-1] - P[k]) / max(ts[-1] - ts[k], 1e-6)
    dv = P[-1] - tg
    vv = float(v @ v)
    if vv < 1e-10:
        return None, "still"
    tstar = -float(dv @ v) / vv
    dmin = float(np.linalg.norm(dv + tstar * v))
    if tstar >= -0.5 and dmin < PASS_IN:
        return t_now + tstar, "linear"
    return None, "none"


def _should_fire(st, pred, prev_pred, dt=1.0):
    """Fire now if the trigger (PRESS_LATENCY steps ahead) lands ~LEAD steps before the predicted
    pass, the prediction agrees with the previous step's one (or it is the last chance) and the
    cube's distance is plausible for the predicted time-to-go at its current speed."""
    if pred is None or not st["ts"]:
        return False
    t_cur = st["t_cur"] if st["t_cur"] is not None else st["ts"][-1]
    togo = pred - max(t_cur, st["ts"][-1])
    if togo > (PRESS_LATENCY + LEAD + 0.5) * dt:
        return False
    v_now = 0.0
    if len(st["ts"]) >= 3:
        v_now = math.hypot(st["xs"][-1] - st["xs"][-3], st["ys"][-1] - st["ys"][-3]) / \
            max(st["ts"][-1] - st["ts"][-3], 1e-6)
    if st["d"][-1] > 1.6 * v_now * max(togo, 0.0) + 0.025:
        return False
    if prev_pred is not None and abs(pred - prev_pred) <= 1.0:
        return True
    return togo <= (PRESS_LATENCY + LEAD - 0.5) * dt


def perceive_decide(obs, goal, memory, last):
    """Parse N from the goal; run act_stop_cube once, then hold (or continue if budget ran out)."""
    mem = memory if isinstance(memory, dict) else {}
    n = _parse_count(goal)
    pressed = mem.get("pressed")
    pressed = bool(pressed) if pressed is not None else False
    seen = mem.get("passes_seen")
    seen = int(seen) if isinstance(seen, (int, float)) else 0
    lastp = mem.get("last_pass")
    lastp = float(lastp) if isinstance(lastp, (int, float)) else None
    btn = mem.get("button")
    tgt = mem.get("target")
    calls = mem.get("calls")
    calls = int(calls) if isinstance(calls, (int, float)) else 0
    text = last if isinstance(last, str) else ""
    if calls > 0 and not pressed:
        # previous act call ended without pressing: parse its continuation state
        if '"status": "continue"' in text:
            seen = _int_after(text, '"passes_seen": ', seen)
            lp = _float_after(text, '"last_pass": ', None)
            lastp = lp if lp is not None else lastp
            b = _pair_after(text, '"button": ')
            g = _pair_after(text, '"target": ')
            btn = b if b is not None else btn
            tgt = g if g is not None else tgt
        elif '"status": "pressed"' in text:
            pressed = True
    if calls > 0 and ('"status": "pressed"' in text):
        pressed = True
    mem_out = {"count": n, "pressed": pressed, "passes_seen": seen, "last_pass": lastp,
               "button": btn, "target": tgt, "calls": calls + 1}
    if pressed:
        return {"memory": mem_out, "act": {"tool": "act_hold", "args": {"steps": 50}}}
    args = {"count": n, "passes_seen": seen}
    if lastp is not None:
        args["last_pass"] = lastp
    if isinstance(btn, list) and len(btn) == 2:
        args["button"] = btn
    if isinstance(tgt, list) and len(tgt) == 2:
        args["target"] = tgt
    return {"memory": mem_out, "act": {"tool": "act_stop_cube", "args": args}}


def _float_after(text, key, default):
    i = text.find(key)
    if i < 0:
        return default
    j = i + len(key)
    s = ""
    while j < len(text) and (text[j].isdigit() or text[j] in "-+.eE"):
        s += text[j]
        j += 1
    try:
        return float(s)
    except ValueError:
        return default


def _int_after(text, key, default):
    v = _float_after(text, key, None)
    return int(v) if v is not None else default


def _pair_after(text, key):
    i = text.find(key)
    if i < 0:
        return None
    j = text.find("[", i)
    k = text.find("]", j)
    if j < 0 or k < 0:
        return None
    parts = text[j + 1:k].split(",")
    if len(parts) != 2:
        return None
    try:
        return [float(parts[0]), float(parts[1])]
    except ValueError:
        return None


def act_hold(robot, steps=50):
    """Hold the current TCP pose with the gripper closed for `steps` control steps."""
    f = robot.now()
    tcp = [float(v) for v in f.tcp]
    for _ in range(int(steps)):
        robot.step(tcp[0], tcp[1], tcp[2], tcp[3], tcp[4], tcp[5], -1.0)
    return {"held": int(steps)}


def act_stop_cube(robot, count=1, passes_seen=0, last_pass=None, button=None, target=None,
                  budget=1440):
    """Find button/target, hover above the button at a pre-press height while counting the cube's
    target passes, and press so the button triggers just before the count-th pass. Returns status
    'pressed', 'continue' (step budget used; pass state included) or 'error'."""
    count = int(count)
    f0 = robot.now()
    tcp0 = [float(v) for v in f0.tcp]
    rpy = tcp0[3:6]
    steps = [0]
    seen_frames = [0]
    stamp_ctr = [0.0]
    info = {"count": count}

    def new_frames():
        fr = robot.frames()
        out = fr[seen_frames[0]:]
        seen_frames[0] = len(fr)
        return [f for f in out if not _is_demo(f)]

    def stamp(f):
        s = _num(getattr(f, "step", None), None)
        if s is None:
            stamp_ctr[0] += 1.0
            return stamp_ctr[0]
        stamp_ctr[0] = s
        return s

    def step(x, y, z, g=-1.0):
        robot.step(x, y, z, rpy[0], rpy[1], rpy[2], g)
        steps[0] += 1
        return new_frames()

    # ---- 1. scene: button (static, unsaturated) and target disc ---------------------------
    first = f0
    hold_frames = [f0]
    s_first = _num(getattr(f0, "step", None), None)
    if last_pass is not None and (s_first is None or s_first < float(last_pass)):
        last_pass = None        # stamps not comparable with the earlier call: do not filter by them
    btn = button if (isinstance(button, list) and len(button) == 2) else None
    cap = None
    if btn is None:
        for k in range(12):
            hold_frames.extend(step(tcp0[0], tcp0[1], tcp0[2]))
            if k >= 3:
                b, objs = _identify_button(first, hold_frames[-1])
                if b is not None:
                    btn = [float(b[0]), float(b[1])]
                    cap = _button_top(objs, b)
                    break
        if btn is None:
            return {"status": "error", "error": "button not identified", "passes_seen": int(passes_seen)}
    press = [btn[0] + PRESS_OFFSET[0], btn[1] + PRESS_OFFSET[1]]
    info["button"] = btn
    # press heights are relative to the measured cap top (0.033 m above the table in every demo)
    dzc = 0.0
    if cap is not None and math.isfinite(cap):
        dzc = float(cap) - CAP_TOP
        dzc = 0.0 if abs(dzc) < 0.003 else min(max(dzc, -0.015), 0.015)
    info["cap_shift"] = dzc
    z_pre = Z_PRE + dzc
    hover_z = HOVER_Z + dzc
    profile = [z + dzc for z in PRESS_PROFILE]
    disc_obs = []
    tgt = target if (isinstance(target, list) and len(target) == 2) else None
    pending = []          # (stamp, cube_xy) observed before the target is fixed
    for f in hold_frames:
        c = _cube_xy(f, btn, f.tcp)
        pending.append((stamp(f), c))
        if tgt is None:
            dsc = _disc_xy(f, btn, c)
            if dsc is not None:
                far = 1.0 if c is None else math.hypot(dsc[0] - c[0], dsc[1] - c[1])
                disc_obs.append((dsc, far))

    def disc_estimate():
        good = [d for d, far in disc_obs if far > 0.08]
        use = good if good else [d for d, far in disc_obs]
        if not use:
            return None
        a = np.array(use)
        return [float(np.median(a[:, 0])), float(np.median(a[:, 1]))]

    st = None

    def ingest(frames):
        for f in frames:
            c = _cube_xy(f, btn, f.tcp)
            s = stamp(f)
            if st is None:
                pending.append((s, c))
                dsc = _disc_xy(f, btn, c)
                if dsc is not None:
                    far = 1.0 if c is None else math.hypot(dsc[0] - c[0], dsc[1] - c[1])
                    disc_obs.append((dsc, far))
            else:
                _add_sample(st, s, c)

    if tgt is not None:
        st = _new_state(tgt, passes_seen, last_pass)
        for s, c in pending:
            _add_sample(st, s, c)

    def ensure_state():
        if st is not None:
            return st
        good = [d for d, far in disc_obs if far > 0.08]
        if len(good) >= 3 or len(disc_obs) >= 25:
            g = disc_estimate()
            if g is None:
                return None
            ns_ = _new_state(g, passes_seen, last_pass)
            for s, c in pending:
                _add_sample(ns_, s, c)
            return ns_
        return None

    # ---- 2. approach above the button, then lower to the pre-press height ---------------
    cur = [float(v) for v in robot.now().tcp[:3]]
    if math.hypot(cur[0] - press[0], cur[1] - press[1]) < 0.02 and cur[2] < HOVER_Z + 0.03:
        # already above the button (continuation call): only adjust the height
        n_adj = max(2, int(abs(cur[2] - z_pre) / 0.008) + 1)
        path = _min_jerk(cur, [press[0], press[1], z_pre], n_adj)
    else:
        path = _min_jerk(cur, [press[0], press[1], hover_z], APPROACH_STEPS)
        path += _min_jerk([press[0], press[1], hover_z], [press[0], press[1], z_pre], LOWER_STEPS)
    path += [[press[0], press[1], z_pre]] * 2
    for p in path:
        ingest(step(p[0], p[1], p[2]))
        if st is None:
            st = ensure_state()
    if st is None:
        st = ensure_state()
        if st is None:
            g = disc_estimate()
            if g is None:
                return {"status": "error", "error": "target not found", "button": btn,
                        "passes_seen": int(passes_seen)}
            st = _new_state(g, passes_seen, last_pass)
            for s, c in pending:
                _add_sample(st, s, c)
    info["target"] = st["target"]

    # ---- 3. watch and decide when to fire ----------------------------------------------
    dts = []
    prev_pred = None
    fired = False
    pred = None
    method = None
    t_fire = None
    while steps[0] < int(budget) - len(profile) - 25:
        done = _passes_done(st)
        if st["ts"]:
            pred, method = _predict_next(st)
            t_now = st["t_cur"] if st["t_cur"] is not None else st["ts"][-1]
            if done >= count:
                fired = True            # missed the pass: press anyway (best effort)
                info["late"] = True
            elif done == count - 1 and pred is not None:
                dt = float(np.median(dts)) if dts else 1.0
                fired = _should_fire(st, pred, prev_pred, dt)
            prev_pred = pred
            if fired:
                t_fire = t_now
                break
        prev_t = st["t_cur"]
        ingest(step(press[0], press[1], z_pre))
        if prev_t is not None and st["t_cur"] is not None and st["t_cur"] > prev_t:
            dts.append(st["t_cur"] - prev_t)
    if not fired:
        return {"status": "continue", "passes_seen": _passes_done(st), "last_pass": st["last_pass"],
                "button": btn, "target": st["target"], "steps": steps[0]}

    # ---- 4. press (episode normally ends during PRESS_LATENCY-th command) -----------------
    info.update({"status": "pressed", "t_fire": t_fire, "pred_pass": pred, "method": method,
                 "passes_seen": _passes_done(st), "pass_times": [round(p, 2) for p in st["passes"]]})
    for z in profile:
        step(press[0], press[1], z)
    info["z_end"] = float(robot.now().tcp[2])
    for p in _min_jerk([press[0], press[1], profile[-1]], [press[0], press[1], z_pre], 10):
        step(p[0], p[1], p[2])
    return info
