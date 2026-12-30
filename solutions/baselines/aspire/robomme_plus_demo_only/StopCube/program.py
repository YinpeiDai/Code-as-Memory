import math

# StopCube (RoboMME-Plus): press the button just as the moving cube reaches the target for the N-th time.
# The cube runs around a closed path (ellipse / circle / figure-8) whose speed is re-drawn per segment,
# so no global periodic model holds. Strategy: track the cube every tick (SAM3 + depth), count its
# passes over the target empirically, and predict only the next pass a few ticks ahead by time-warping
# the recent track onto the track recorded around an earlier pass in the same direction. A free-air
# descent at press speed measures the arm lag, and the press starts so the button trigger height is
# crossed at the predicted N-th pass.

S = {
    "t": 0,
    "variant": None,
    "term": False,
    "obs": [],
    "last_obs_t": -10,
    "cube_prompt": "cube",
    "miss": 0,
    "nmiss": 0,
    "allow_localize": True,
    "emb": None,
    "passes": [],
    "pred": None,
    "last_tgt_t": 0,
}
REPORT = {"events": []}


def note(msg):
    print("[t=" + str(S["t"]) + "] " + str(msg))


def event(key, value):
    REPORT[key] = value
    note(str(key) + ": " + str(value))


# ---------------------------------------------------------------- task parsing
def parse_count(text):
    words = {
        "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
        "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "once": 1, "twice": 2, "thrice": 3,
        "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
        "nine": 9, "ten": 10,
    }
    clean = text.lower()
    for ch in [",", ".", ";", ":", "!", "?", "-"]:
        clean = clean.replace(ch, " ")
    toks = clean.split()

    def tok_value(tok):
        if tok in words:
            return words[tok]
        digits = ""
        for ch in tok:
            if ch in "0123456789":
                digits = digits + ch
            else:
                break
        if len(digits) > 0:
            return int(digits)
        return None

    for i in range(len(toks)):
        if toks[i].startswith("time") and i > 0:
            v = tok_value(toks[i - 1])
            if v is not None:
                return v
    for tok in toks:
        if tok in ["once", "twice", "thrice"]:
            return words[tok]
    for tok in toks:
        v = tok_value(tok)
        if v is not None and tok in words:
            return v
    return None


# ---------------------------------------------------------------- robot helpers
def robot_state():
    return get_robot_state()


def ee_position():
    st = robot_state()
    p = st.end_effector_poses["primary"].position
    return [float(p[0]), float(p[1]), float(p[2])]


def current_joints():
    st = robot_state()
    return [float(v) for v in st.joint_positions["primary"]]


def make_action(joints, grip, variant, emb):
    if variant == 0:
        cmd = ArmCommand("joint_position", joints, gripper_position=grip, embodiment=emb)
        return RobotAction(arms={"primary": cmd})
    if variant == 1:
        cmd = ArmCommand("joint_position", joints, gripper_position=grip)
        return RobotAction(arms={"primary": cmd}, embodiment=emb)
    if variant == 2:
        cmd = ArmCommand("joint_position", joints, gripper_position=grip)
        return RobotAction(arms={"primary": cmd})
    cmd = ArmCommand("joint_position", joints, grip)
    return RobotAction({"primary": cmd})


def check_terminal(res):
    for name in ["terminated", "truncated"]:
        val = None
        try:
            if name == "terminated":
                val = res.terminated
            else:
                val = res.truncated
        except Exception:
            val = None
        flag = False
        try:
            flag = val is True or str(val) == "True"
        except Exception:
            flag = False
        if flag:
            S["term"] = True
            note("environment reported " + name)


def tick(joints, grip):
    """Advance exactly one control tick toward an absolute joint target. Returns True if a tick ran."""
    if S["term"]:
        return False
    jl = [float(v) for v in joints]
    emb = S["emb"]
    if emb is None:
        try:
            emb = robot_state().embodiment
            S["emb"] = emb
        except Exception:
            emb = None
    if S["variant"] == "mtj":
        try:
            r = move_to_joints(jl, tolerance=0.000001, max_steps=1)
            n = 1
            try:
                n = int(r.steps_executed)
            except Exception:
                n = 1
            S["t"] = S["t"] + n
            check_terminal(r)
            return n > 0
        except Exception as exc:
            note("move_to_joints tick failed: " + str(exc))
            return False
    variants = [0, 1, 2, 3]
    if S["variant"] is not None:
        variants = [S["variant"]]
    for var in variants:
        try:
            act = make_action(jl, grip, var, emb)
            r = step(act)
        except Exception as exc:
            if S["variant"] is None:
                note("step variant " + str(var) + " raised: " + str(exc))
            continue
        okv = None
        err = None
        try:
            okv = r.ok
        except Exception:
            okv = None
        try:
            err = r.error
        except Exception:
            err = None
        good = True
        if okv is False:
            good = False
        if okv is None and err is not None:
            good = False
        if not good:
            note("step variant " + str(var) + " returned error: " + str(err))
            continue
        if S["variant"] is None:
            note("using step variant " + str(var))
            S["variant"] = var
        S["t"] = S["t"] + 1
        check_terminal(r)
        return True
    if S["variant"] is None:
        note("all step variants failed; falling back to move_to_joints ticks")
        S["variant"] = "mtj"
        try:
            r = close_gripper()
            try:
                S["t"] = S["t"] + int(r.steps_executed)
            except Exception:
                pass
        except Exception as exc:
            note("close_gripper failed: " + str(exc))
        return tick(joints, grip)
    return False


def ik_for(pos, quat, frame, seed):
    pose = Pose((float(pos[0]), float(pos[1]), float(pos[2])), quat, frame)
    try:
        ik = solve_ik(pose, seed_joints=seed)
    except Exception as exc:
        note("solve_ik raised: " + str(exc))
        return None
    okv = True
    try:
        okv = bool(ik.ok)
    except Exception:
        okv = True
    if not okv:
        return None
    sol = None
    try:
        sol = ik.joint_positions
    except Exception:
        sol = None
    if sol is None:
        try:
            sol = ik.solution
        except Exception:
            sol = None
    if sol is None:
        try:
            sol = ik.joints
        except Exception:
            sol = None
    if sol is None:
        return None
    try:
        sol = sol["primary"]
    except Exception:
        pass
    return [float(v) for v in sol]


# ---------------------------------------------------------------- perception helpers
def quant(vals, frac):
    ordered = sorted(vals)
    if len(ordered) == 0:
        return 0.0
    idx = int((len(ordered) - 1) * frac)
    return ordered[idx]


def cloud_summary(cand, cam):
    pc = None
    try:
        pc = cand["pc"]
    except Exception:
        pc = None
    if pc is None:
        obj = cand["obj"]
        try:
            pc = mask_to_point_cloud(obj, cam, target_frame=BASE)
        except Exception:
            pc = None
        if pc is None:
            try:
                pc = mask_to_point_cloud(obj.mask, cam, target_frame=BASE)
            except Exception:
                return None
    try:
        pts = pc.points
    except Exception:
        return None
    if pts is None:
        return None
    xs = []
    ys = []
    zs = []
    for p in pts:
        x = float(p[0])
        y = float(p[1])
        z = float(p[2])
        if x == x and y == y and z == z:
            xs.append(x)
            ys.append(y)
            zs.append(z)
    n = len(xs)
    if n < 5:
        return None
    ztop = quant(zs, 0.97)
    tx = 0.0
    ty = 0.0
    tn = 0
    for i in range(n):
        if zs[i] >= ztop - 0.006:
            tx += xs[i]
            ty += ys[i]
            tn += 1
    if tn == 0:
        tn = 1
    return {
        "n": n,
        "x": quant(xs, 0.5), "y": quant(ys, 0.5), "z": quant(zs, 0.5),
        "ztop": ztop, "zlow": quant(zs, 0.05),
        "topx": tx / tn, "topy": ty / tn,
        "ex": quant(xs, 0.95) - quant(xs, 0.05),
        "ey": quant(ys, 0.95) - quant(ys, 0.05),
        "ez": quant(zs, 0.95) - quant(zs, 0.05),
    }


def candidates(cam, prompt):
    """List of {"obj", "score"[, "pc"]} for a text prompt, best first."""
    seg = None
    try:
        seg = segment_text(cam, prompt)
    except Exception as exc:
        note("segment_text raised for '" + prompt + "': " + str(exc))
        seg = None
    out = []
    if seg is not None:
        okv = True
        try:
            okv = bool(seg.ok)
        except Exception:
            okv = True
        if okv:
            items = None
            try:
                items = list(seg.segmentations)
            except Exception:
                items = None
            if items is not None:
                for it in items:
                    sc = 0.0
                    try:
                        sc = float(it.score)
                    except Exception:
                        sc = 0.0
                    out.append({"obj": it, "score": sc})
            else:
                masks = None
                scores = None
                try:
                    masks = list(seg.masks)
                except Exception:
                    masks = None
                try:
                    scores = [float(v) for v in seg.scores]
                except Exception:
                    scores = None
                if masks is not None:
                    for i in range(len(masks)):
                        sc = 0.0
                        if scores is not None and i < len(scores):
                            sc = scores[i]
                        out.append({"obj": masks[i], "score": sc})
    if len(out) == 0 and S["allow_localize"]:
        try:
            loc = localize_object(prompt, camera_name=cam, target_frame=BASE)
            if bool(loc.ok):
                out.append({"obj": loc.segmentation, "score": 0.5, "pc": loc.point_cloud})
        except Exception as exc:
            note("localize_object fallback failed for '" + prompt + "': " + str(exc))
    return out


def cand_score(c):
    try:
        return float(c["score"])
    except Exception:
        return 0.0


def dist2(ax, ay, bx, by):
    return math.sqrt((ax - bx) * (ax - bx) + (ay - by) * (ay - by))


# ---------------------------------------------------------------- pass counting + short-horizon prediction
# ---- pure-python pass counter + short-horizon pass predictor (copied verbatim into the program)

D_ENTER = 0.035   # a closest approach below this counts as "reaching the target"
D_EXIT = 0.05     # the cube must leave beyond this before another pass can be counted


def seg_closest(ax, ay, bx, by, tx, ty):
    """closest approach of segment a->b to point t: (u in [0,1], distance)."""
    vx = bx - ax
    vy = by - ay
    L2 = vx * vx + vy * vy
    u = 0.0
    if L2 > 1e-12:
        u = ((tx - ax) * vx + (ty - ay) * vy) / L2
    if u < 0.0:
        u = 0.0
    if u > 1.0:
        u = 1.0
    px = ax + u * vx
    py = ay + u * vy
    return (u, math.sqrt((px - tx) * (px - tx) + (py - ty) * (py - ty)))


def find_passes(obs, tx, ty, max_gap):
    """Scan the track; return (completed passes [(t_min, d_min)], current pass state)."""
    passes = []
    armed = True
    in_pass = False
    best = None
    n = len(obs)
    if n == 0:
        return (passes, None)
    d0 = math.sqrt((obs[0][1] - tx) ** 2 + (obs[0][2] - ty) ** 2)
    if d0 < D_EXIT and n >= 2:
        d1 = math.sqrt((obs[1][1] - tx) ** 2 + (obs[1][2] - ty) ** 2)
        if d1 >= d0:
            # starting inside the zone and receding: that pass's minimum is behind t=0, not counted
            armed = False
            if d0 < D_ENTER:
                in_pass = True
                best = (obs[0][0], d0, True)
    for i in range(1, n):
        a = obs[i - 1]
        b = obs[i]
        if b[0] - a[0] > max_gap:
            # too long an occlusion to interpolate: judge only the endpoint
            u = 1.0
            d = math.sqrt((b[1] - tx) ** 2 + (b[2] - ty) ** 2)
        else:
            u, d = seg_closest(a[1], a[2], b[1], b[2], tx, ty)
        tm = a[0] + u * (b[0] - a[0])
        dend = math.sqrt((b[1] - tx) ** 2 + (b[2] - ty) ** 2)
        if d < D_ENTER and (armed or in_pass):
            if not in_pass:
                in_pass = True
                armed = False
                best = (tm, d, False)
            elif d < best[1]:
                best = (tm, d, best[2])
        if in_pass and dend > D_EXIT:
            if not best[2]:
                passes.append((best[0], best[1]))
            in_pass = False
            best = None
        if (not in_pass) and dend > D_EXIT:
            armed = True
    cur = None
    if in_pass:
        cur = best
    return (passes, cur)


def lin_fit(ts, vs, ws):
    sw = 0.0
    st = 0.0
    sv = 0.0
    stt = 0.0
    stv = 0.0
    for i in range(len(ts)):
        w = ws[i]
        sw += w
        st += w * ts[i]
        sv += w * vs[i]
        stt += w * ts[i] * ts[i]
        stv += w * ts[i] * vs[i]
    den = sw * stt - st * st
    if abs(den) < 1e-12:
        return None
    a = (sw * stv - st * sv) / den
    c = (sv - a * st) / sw
    return (a, c)


def project_on_template(px, py, tmpl):
    """closest point of (px,py) on template polyline [(t,x,y)...]: (template time, residual)."""
    best = None
    for i in range(1, len(tmpl)):
        a = tmpl[i - 1]
        b = tmpl[i]
        u, d = seg_closest(a[1], a[2], b[1], b[2], px, py)
        if best is None or d < best[1]:
            best = (a[0] + u * (b[0] - a[0]), d)
    return best


def template_min_time(tmpl, tx, ty):
    best = None
    for i in range(1, len(tmpl)):
        a = tmpl[i - 1]
        b = tmpl[i]
        u, d = seg_closest(a[1], a[2], b[1], b[2], tx, ty)
        if best is None or d < best[1]:
            best = (a[0] + u * (b[0] - a[0]), d)
    return best


def obs_window(obs, t0, t1):
    return [o for o in obs if o[0] >= t0 - 1e-9 and o[0] <= t1 + 1e-9]


def predict_by_template(obs, passes, tx, ty, now, info):
    """Predict the time of the next closest approach by time-warping the recent track onto the
    track recorded around an earlier pass in the same direction. Returns (t_pred, quality) or None."""
    t_last = passes[len(passes) - 1][0] if len(passes) > 0 else obs[0][0]
    far = None
    for o in obs:
        if o[0] >= t_last and o[0] <= now + 1e-9:
            d = math.sqrt((o[1] - tx) ** 2 + (o[2] - ty) ** 2)
            if far is None or d > far[1]:
                far = (o[0], d)
    t_from = now - 8.0
    if far is not None and far[0] > t_from and far[0] < now - 3.5:
        # speed is re-drawn around the far turn: only time-warp the approach after it
        t_from = far[0]
    recent = [o for o in obs if o[0] >= t_from - 1e-9 and o[0] <= now + 1e-9]
    if len(recent) < 4:
        return None
    info["t_from"] = t_from
    best = None
    for j in range(len(passes)):
        tp = passes[j][0]
        prev_tp = passes[j - 1][0] if j > 0 else obs[0][0] - 1.0
        back = min(30.0, max(6.0, 0.8 * (tp - prev_tp)))
        tmpl = obs_window(obs, tp - back, tp + 3.0)
        if len(tmpl) < 5:
            continue
        tmin = template_min_time(tmpl, tx, ty)
        if tmin is None:
            continue
        taus = []
        res = []
        for o in recent:
            pr = project_on_template(o[1], o[2], tmpl)
            taus.append(pr[0])
            res.append(pr[1])
        # local template speed at the newest projection (m per template tick)
        tn = taus[len(taus) - 1]
        vt = None
        for i in range(1, len(tmpl)):
            if tmpl[i][0] >= tn - 1e-9:
                a0 = tmpl[i - 1]
                b0 = tmpl[i]
                dt0 = max(1e-6, b0[0] - a0[0])
                vt = math.sqrt((b0[1] - a0[1]) ** 2 + (b0[2] - a0[2]) ** 2) / dt0
                break
        if vt is None or vt < 1e-4:
            continue
        thr = 0.2 + 0.003 / vt
        # time-warp tau = a t + c on the newest points; prefer the longest window that stays linear
        # (a speed change inside the window shows up as a residual), never fewer than 4 points
        fit = None
        k = min(8, len(recent))
        while k >= 4:
            ts = [o[0] for o in recent[len(recent) - k:]]
            vs = taus[len(taus) - k:]
            ws = [1.0 for t in ts]
            fit = lin_fit(ts, vs, ws)
            if fit is None:
                break
            mx = 0.0
            for i in range(len(ts)):
                mx = max(mx, abs(fit[0] * ts[i] + fit[1] - vs[i]))
            if mx < thr or k == 4:
                break
            k -= 1
        if fit is None:
            continue
        a = fit[0]
        c = fit[1]
        if a < 0.3 or a > 3.0:
            continue
        tau_now = a * now + c
        if tau_now > tmin[0] + 1.0:
            continue
        # the oldest used point must project inside the template, not onto its start
        if taus[len(taus) - k] <= tmpl[0][0] + 0.2:
            continue
        rres = sum(res[len(res) - k:]) / k
        tpred = now + (tmin[0] - tau_now) / a
        if best is None or rres < best[1]:
            best = (tpred, rres, j, a, k)
    if best is None or best[1] > 0.006:
        return None
    if best[0] < now - 1.0:
        return None
    info["tmpl"] = best[2]
    info["speed_ratio"] = round(best[3], 3)
    info["k"] = best[4]
    info["res_mm"] = round(best[1] * 1000.0, 1)
    return (best[0], best[1])


def predict_by_extrapolation(obs, tx, ty, now, info):
    """Fallback: quadratic extrapolation of x(t), y(t) over the newest points."""
    recent = [o for o in obs if o[0] >= now - 6.0 and o[0] <= now + 1e-9]
    if len(recent) < 3:
        return None
    t0 = recent[len(recent) - 1][0]

    def qfit(vals):
        # least squares v = p0 + p1 s + p2 s^2, s = t - t0
        m = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        r = [0.0, 0.0, 0.0]
        for i in range(len(recent)):
            s = recent[i][0] - t0
            row = [1.0, s, s * s]
            for p in range(3):
                r[p] += row[p] * vals[i]
                for q in range(3):
                    m[p][q] += row[p] * row[q]
        if len(recent) == 3 or True:
            m[2][2] += 1e-3  # mild damping of the curvature term
        sol = solve3(m, r)
        return sol

    px = qfit([o[1] for o in recent])
    py = qfit([o[2] for o in recent])
    if px is None or py is None:
        return None
    best = None
    s = 0.0
    while s <= 8.0:
        x = px[0] + px[1] * s + px[2] * s * s
        y = py[0] + py[1] * s + py[2] * s * s
        d = math.sqrt((x - tx) ** 2 + (y - ty) ** 2)
        if best is None or d < best[1]:
            best = (t0 + s, d)
        s += 0.1
    if best is None or best[1] > 0.015:
        return None
    if best[0] >= t0 + 8.0:
        return None
    info["extrap_dmin_mm"] = round(best[1] * 1000.0, 1)
    return (best[0], best[1])


def solve3(m, r):
    a = m[0][0]
    b = m[0][1]
    c = m[0][2]
    d = m[1][0]
    e = m[1][1]
    f = m[1][2]
    g = m[2][0]
    h = m[2][1]
    k = m[2][2]
    det = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-15:
        return None
    x0 = (r[0] * (e * k - f * h) - b * (r[1] * k - f * r[2]) + c * (r[1] * h - e * r[2])) / det
    x1 = (a * (r[1] * k - f * r[2]) - r[0] * (d * k - f * g) + c * (d * r[2] - r[1] * g)) / det
    x2 = (a * (e * r[2] - r[1] * h) - b * (d * r[2] - r[1] * g) + r[0] * (d * h - e * g)) / det
    return [x0, x1, x2]


# ---------------------------------------------------------------- scene objects (t = 0)
def fmt_sm(sm):
    return {
        "n": sm["n"], "xyz": [round(sm["x"], 4), round(sm["y"], 4), round(sm["z"], 4)],
        "top": [round(sm["topx"], 4), round(sm["topy"], 4), round(sm["ztop"], 4)],
        "ext": [round(sm["ex"], 3), round(sm["ey"], 3), round(sm["ez"], 3)],
    }


def summaries(prompt, maxn):
    out = []
    cands = candidates(CAM, prompt)
    for c in cands[:maxn]:
        sm = cloud_summary(c, CAM)
        if sm is None or sm["n"] < 6:
            continue
        sm["score"] = cand_score(c)
        sm["prompt"] = prompt
        out.append(sm)
    return out


def target_better(new, cur):
    """prefer the more confident, less occluded view of the same disc"""
    if cur is None or len(cur) == 0:
        return True
    if dist2(new["x"], new["y"], cur["x"], cur["y"]) > 0.05:
        return new["score"] > 2.0 * cur["score"] and new["score"] > 0.2
    return new["score"] > cur["score"] or new["n"] > 1.15 * cur["n"]


def maybe_refine_target():
    """re-detect the target while the cube is well clear of it (the cube can occlude part of it)."""
    if len(TARGET) == 0 or len(S["obs"]) == 0:
        return
    if S["t"] - S["last_tgt_t"] < 12:
        return
    lastc = S["obs"][len(S["obs"]) - 1]
    if lastc[0] < S["t"] - 1 or dist2(lastc[1], lastc[2], TARGET["x"], TARGET["y"]) < 0.08:
        return
    S["last_tgt_t"] = S["t"]
    t2 = find_target()
    if t2 is not None and target_better(t2, TARGET):
        set_target(t2, "refined")


def set_target(sm, why):
    old = None
    if len(TARGET) > 0:
        old = dict(TARGET)
    TARGET.clear()
    TARGET.update(sm)
    msg = "target " + why + ": " + str(fmt_sm(sm)) + " score=" + str(round(sm["score"], 3))
    if old is not None:
        msg = msg + " shift_mm=" + str(round(1000.0 * dist2(sm["x"], sm["y"], old["x"], old["y"]), 1))
    note(msg)
    REPORT["target"] = fmt_sm(sm)
    if len(S["obs"]) > 0:
        update_passes()


def find_target():
    """The target is the flat disc: best 'target'-like candidate with a thin height profile."""
    best = None
    for prompt in ["target", "bullseye target", "round target", "circular target", "bullseye"]:
        for sm in summaries(prompt, 5):
            exy = max(sm["ex"], sm["ey"])
            if exy < 0.02 or exy > 0.13:
                continue
            if sm["ez"] > 0.012:
                continue
            if sm["ztop"] > HOME_Z - 0.25:
                continue
            note("target cand '" + prompt + "' score=" + str(round(sm["score"], 3)) + " " + str(fmt_sm(sm)))
            if best is None or sm["score"] > best["score"]:
                best = sm
        if best is not None:
            break
    return best


def tall_ok(sm, tgt):
    """objects standing clearly above the target disc but far below the robot (cube, button cap)."""
    if tgt is None or len(tgt) == 0:
        return sm["ztop"] < HOME_Z - 0.25
    if sm["ztop"] < tgt["ztop"] + 0.006:
        return False
    if sm["ztop"] > tgt["ztop"] + 0.05:
        return False
    return True


def cube_like(sm, tgt):
    if sm is None or sm["n"] < 6:
        return False
    if max(sm["ex"], sm["ey"]) > 0.09:
        return False
    return tall_ok(sm, tgt)


def nearest(sms, x, y):
    best = None
    for sm in sms:
        d = dist2(sm["topx"], sm["topy"], x, y)
        if best is None or d < best[0]:
            best = (d, sm)
    return best


def identify_cube_and_button(snap0, snapk, tgt):
    """snap0/snapk: tall candidate summaries at t=0 and after a few still ticks.
    The cube is the candidate that moved; static candidates (the button cap) have a twin at t=0."""
    moved = None
    for sk in snapk:
        nb = nearest(snap0, sk["topx"], sk["topy"])
        if nb is None:
            continue
        if nb[0] > 0.005 and nb[0] < 0.12:
            if moved is None or sk["score"] > moved["score"]:
                moved = sk
    return moved


def find_button(cube_xy_list, tgt):
    best = None
    pool = []
    for prompt in ["button", "push button", "round button", "white button", "grey button"]:
        for sm in summaries(prompt, 5):
            exy = max(sm["ex"], sm["ey"])
            if exy < 0.02 or exy > 0.16:
                continue
            if not tall_ok(sm, tgt):
                continue
            if tgt is not None and len(tgt) > 0 and dist2(sm["topx"], sm["topy"], tgt["x"], tgt["y"]) < 0.04:
                continue
            near_cube = False
            for c in cube_xy_list:
                if dist2(sm["topx"], sm["topy"], c[0], c[1]) < 0.04:
                    near_cube = True
            if near_cube:
                continue
            note("button cand '" + prompt + "' score=" + str(round(sm["score"], 3)) + " " + str(fmt_sm(sm)))
            pool.append(sm)
            if best is None or sm["score"] > best["score"]:
                best = sm
        if best is not None:
            break
    if best is not None:
        # a mask may cover only the plate or only the cap: take the highest cap among overlapping masks
        for other in pool:
            if dist2(other["topx"], other["topy"], best["topx"], best["topy"]) < 0.03 and other["ztop"] > best["ztop"] + 0.003:
                note("raising cap top from overlapping mask: " + str(round(other["ztop"], 4)))
                best["ztop"] = other["ztop"]
                best["topx"] = other["topx"]
                best["topy"] = other["topy"]
    return best


# ---------------------------------------------------------------- cube tracking
def cube_cands():
    out = []
    prompts = [S["cube_prompt"]]
    if S["miss"] >= 3:
        prompts = [S["cube_prompt"]] + [p for p in CUBE_PROMPTS if p != S["cube_prompt"]]
    for prompt in prompts:
        for sm in summaries(prompt, 4):
            if not cube_like(sm, TARGET):
                continue
            if BUTTON is not None and dist2(sm["topx"], sm["topy"], BUTTON["cx"], BUTTON["cy"]) < 0.035:
                continue
            if len(TARGET) > 0 and sm["ez"] < 0.006 and dist2(sm["x"], sm["y"], TARGET["x"], TARGET["y"]) < 0.03:
                continue
            out.append(sm)
        if len(out) > 0:
            if prompt != S["cube_prompt"]:
                note("switching cube prompt to '" + prompt + "'")
                S["cube_prompt"] = prompt
            break
    return out


def observe_cube():
    tnow = float(S["t"])
    if S["last_obs_t"] == S["t"]:
        return None
    S["last_obs_t"] = S["t"]
    cands = cube_cands()
    obs = S["obs"]
    chosen = None
    if len(cands) > 0:
        if len(obs) == 0:
            chosen = cands[0]
        else:
            last = obs[len(obs) - 1]
            vx = 0.0
            vy = 0.0
            if len(obs) >= 2:
                prev = obs[len(obs) - 2]
                dtp = last[0] - prev[0]
                if dtp > 0 and dtp <= 3:
                    vx = (last[1] - prev[1]) / dtp
                    vy = (last[2] - prev[2]) / dtp
            dt = tnow - last[0]
            px = last[1] + vx * dt
            py = last[2] + vy * dt
            gate = 0.025 + 0.02 * dt
            if S["miss"] >= 6:
                gate = 10.0
            bestd = None
            for sm in cands:
                dd = dist2(sm["topx"], sm["topy"], px, py)
                if dd < gate and (bestd is None or dd < bestd):
                    bestd = dd
                    chosen = sm
    if chosen is None:
        S["miss"] = S["miss"] + 1
        S["nmiss"] = S["nmiss"] + 1
        return None
    S["miss"] = 0
    obs.append((tnow, chosen["topx"], chosen["topy"]))
    return chosen


def update_passes():
    if len(TARGET) == 0:
        return
    res = find_passes(S["obs"], TARGET["x"], TARGET["y"], 4.0)
    passes = res[0]
    if len(passes) != len(S["passes"]):
        for k in range(len(S["passes"]), len(passes)):
            note("PASS #" + str(k + 1) + " at t=" + str(round(passes[k][0], 2)) + " dmin_mm=" + str(round(passes[k][1] * 1000.0, 1)))
        REPORT["passes"] = [[round(p[0], 2), round(p[1] * 1000.0, 1)] for p in passes]
    S["passes"] = passes


def predict_next():
    """Predicted time of the next closest approach (the N-th pass if N-1 are done)."""
    if len(TARGET) == 0:
        return None
    now = float(S["t"])
    obs = S["obs"]
    if len(obs) == 0 or obs[len(obs) - 1][0] < now - 2.5:
        return None
    info = {}
    p = predict_by_template(obs, S["passes"], TARGET["x"], TARGET["y"], now, info)
    src = "template"
    if p is None:
        p = predict_by_extrapolation(obs, TARGET["x"], TARGET["y"], now, info)
        src = "extrapolation"
    if p is None:
        return None
    if p[0] < now - 1.0:
        return None
    # the cube has to be closing in on the target
    last = obs[len(obs) - 1]
    dnow = dist2(last[1], last[2], TARGET["x"], TARGET["y"])
    info["src"] = src
    info["d_now_mm"] = round(dnow * 1000.0, 1)
    S["pred"] = (now, p[0], info)
    return p[0]


def drive(joints, grip):
    ran = tick(joints, grip)
    observe_cube()
    maybe_refine_target()
    update_passes()
    return ran


def target_pass_due():
    """(due, t_pred) for the N-th pass given the measured press lag."""
    if len(S["passes"]) < COUNT - 1:
        return (False, None)
    tp = predict_next()
    if tp is None:
        # keep a very recent prediction alive through a single missed detection
        pr = S["pred"]
        if pr is not None and float(S["t"]) - pr[0] <= 2.0 and len(S["passes"]) == pr[2].get("npass", -1):
            tp = pr[1]
        else:
            return (False, None)
    else:
        S["pred"][2]["npass"] = len(S["passes"])
    if float(S["t"]) + 0.5 > tp - JSTAR:
        return (True, tp)
    return (False, tp)


def dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def settle(joints, goal, max_ticks, allow_break):
    prev = ee_position()
    for k in range(max_ticks):
        if allow_break and target_pass_due()[0]:
            break
        if not drive(joints, 0.0):
            break
        cur = ee_position()
        moved = dist3(cur, prev)
        prev = cur
        if dist3(cur, goal) < 0.004 and moved < 0.0008:
            break
    return ee_position()


# ================================================================== main
result = REPORT
COUNT = 2
BUTTON = None
TARGET = {}
JSTAR = 3.5
BASE = "robot_base"
CAM = "front"
HOME_Z = 10.0
CUBE_PROMPTS = ["cube", "small cube", "block", "box", "small block"]

try:
    ctx = get_task_context()
    LANG = str(ctx.language)
    event("language", LANG)
    cnt = parse_count(LANG)
    if cnt is None:
        cnt = 2
        note("could not parse count from language; defaulting to 2")
    COUNT = int(cnt)
    event("count", COUNT)
    try:
        meta = cam_robomme.get_controller_metadata()
        note("controller metadata: " + str(meta)[:1500])
    except Exception as exc:
        note("controller metadata unavailable: " + str(exc))
    try:
        tmeta = cam_robomme.get_task_metadata()
        note("task metadata: " + str(tmeta)[:1500])
    except Exception as exc:
        note("task metadata unavailable: " + str(exc))
    try:
        video = cam_robomme.get_conditioning_video()
        try:
            note("conditioning video frames: " + str(len(video)))
        except Exception:
            note("conditioning video (no len): " + str(video)[:300])
    except Exception as exc:
        note("conditioning video unavailable: " + str(exc))

    st0 = robot_state()
    try:
        BASE = st0.base_frame
    except Exception:
        BASE = "robot_base"
    try:
        obs0 = get_observation()
        keys = [str(k) for k in obs0.cameras.keys()]
        note("cameras: " + str(keys))
        if CAM not in keys:
            for k in keys:
                if "front" in k:
                    CAM = k
                    break
        if CAM not in keys:
            for k in keys:
                if "wrist" not in k and "hand" not in k:
                    CAM = k
                    break
    except Exception as exc:
        note("camera discovery failed: " + str(exc))
    event("camera", CAM)
    home_pose = st0.end_effector_poses["primary"]
    ee_frame = None
    try:
        ee_frame = home_pose.frame
    except Exception:
        ee_frame = None
    event("frames", {"base_frame": str(BASE), "ee_frame": str(ee_frame)})
    if ee_frame is not None and str(ee_frame) != str(BASE):
        # keep perception, IK targets and measured EE positions in one frame
        probe_ok = False
        try:
            probe = candidates(CAM, "target")
            if len(probe) > 0:
                pc = mask_to_point_cloud(probe[0]["obj"], CAM, target_frame=ee_frame)
                probe_ok = len(pc.points) > 0
        except Exception as exc:
            note("projection into ee frame failed: " + str(exc))
        if probe_ok:
            BASE = ee_frame
            note("using ee frame for all geometry: " + str(BASE))
        else:
            note("WARNING: ee frame differs from base frame and projection into it failed")
    QUAT = [float(v) for v in home_pose.quaternion_wxyz]
    P0 = [float(v) for v in home_pose.position]
    J0 = [float(v) for v in st0.joint_positions["primary"]]
    HOME_Z = P0[2]
    event("home_ee", [round(v, 4) for v in P0])

    # ---- target (flat disc) and cube (the tall candidate that moves), observed while holding still.
    # Cube candidates are recorded from t=0 even before the target is known, so that a pass that is
    # already under way at t=0 is still counted.
    snaps = [(S["t"], summaries("cube", 5))]
    t2 = find_target()
    if t2 is not None:
        set_target(t2, "found")
    cube_sm = None
    holds = 0
    while holds < 10 and not S["term"]:
        tick(J0, 0.0)
        holds += 1
        snaps.append((S["t"], summaries("cube", 5)))
        t2 = find_target()
        if t2 is not None and target_better(t2, TARGET):
            set_target(t2, "found")
        if len(TARGET) == 0:
            continue
        if holds >= 2:
            s0 = [sm for sm in snaps[0][1] if cube_like(sm, TARGET)]
            sm2 = [sm for sm in snaps[len(snaps) - 3][1] if cube_like(sm, TARGET)]
            sk = [sm for sm in snaps[len(snaps) - 1][1] if cube_like(sm, TARGET)]
            if holds == 2:
                note("t=0 tall cube-like cands: " + str([fmt_sm(sm) for sm in s0]))
            mv = identify_cube_and_button(s0, sk, TARGET)
            if mv is None:
                mv = identify_cube_and_button(sm2, sk, TARGET)
            if mv is not None:
                cube_sm = mv
                break
    if len(TARGET) == 0:
        raise ValueError("target not found")
    S["last_tgt_t"] = S["t"]
    snaps = [(sn[0], [sm for sm in sn[1] if cube_like(sm, TARGET)]) for sn in snaps]
    snap0 = snaps[0][1]
    if cube_sm is None:
        note("no moving candidate found; falling back to best cube score")
        best = None
        for sm in snaps[len(snaps) - 1][1]:
            if best is None or sm["score"] > best["score"]:
                best = sm
        cube_sm = best
    if cube_sm is None:
        raise ValueError("cube not found")
    event("cube_identified", fmt_sm(cube_sm))
    # back-fill the track from the snapshots (newest first, nearest-neighbour chaining)
    chain = []
    ref = (cube_sm["topx"], cube_sm["topy"])
    for idx in range(len(snaps) - 1, -1, -1):
        nb = nearest(snaps[idx][1], ref[0], ref[1])
        if nb is not None and nb[0] < 0.07:
            chain.append((float(snaps[idx][0]), nb[1]["topx"], nb[1]["topy"]))
            ref = (nb[1]["topx"], nb[1]["topy"])
    chain.reverse()
    for o in chain:
        S["obs"].append(o)
    S["last_obs_t"] = S["t"]
    cube_xy = [(o[1], o[2]) for o in chain]
    event("track_seed", [[o[0], round(o[1], 4), round(o[2], 4)] for o in chain])

    # ---- button: tall, static, not the cube, not the target
    bsm = find_button(cube_xy, TARGET)
    if bsm is None:
        # static tall candidates from the cube snapshots are the next best evidence
        for sm in snap0:
            if dist2(sm["topx"], sm["topy"], cube_sm["topx"], cube_sm["topy"]) > 0.05:
                still = False
                for sk in snaps[len(snaps) - 1][1]:
                    if dist2(sk["topx"], sk["topy"], sm["topx"], sm["topy"]) < 0.005:
                        still = True
                if still and (bsm is None or sm["score"] > bsm["score"]):
                    bsm = sm
    if bsm is None:
        raise ValueError("button not found")
    BUTTON = {"cx": bsm["topx"], "cy": bsm["topy"], "ztop": bsm["ztop"], "sm": bsm}
    event("button", fmt_sm(bsm))
    update_passes()

    # ---- press geometry from the observed button cap
    cap_top = BUTTON["ztop"]
    BX = BUTTON["cx"]
    BY = BUTTON["cy"]
    Z_TRIG = cap_top + 0.003
    Z_HOVER = Z_TRIG + 0.022
    Z_BOTTOM = cap_top - 0.012
    V_DESC = 0.015
    DROP = 0.045
    Z_HIGH = Z_HOVER + DROP
    JSTAR = (Z_HOVER - Z_TRIG) / V_DESC + 1.5
    event("press_geometry", {"cap_top": round(cap_top, 4), "xy": [round(BX, 4), round(BY, 4)],
                             "hover": round(Z_HOVER, 4), "high": round(Z_HIGH, 4), "bottom": round(Z_BOTTOM, 4)})

    # ---- approach: Cartesian line home -> above button (Z_HIGH), one tick per waypoint
    Pstart = ee_position()
    goal = [BX, BY, Z_HIGH]
    dist = dist3(Pstart, goal)
    nwp = int(max(15, math.ceil(dist / 0.015)))
    seed = current_joints()
    approach_ok = 0
    for k in range(1, nwp + 1):
        tau = float(k) / nwp
        sig = 0.5 - 0.5 * math.cos(math.pi * tau)
        wp = [Pstart[i] + sig * (goal[i] - Pstart[i]) for i in range(3)]
        sol = ik_for(wp, QUAT, BASE, seed)
        if sol is None:
            continue
        seed = sol
        approach_ok += 1
        drive(sol, 0.0)
    j_high = ik_for(goal, QUAT, BASE, seed)
    if j_high is None:
        note("IK failed at high hover; trying move_to_pose")
        r = move_to_pose(Pose((goal[0], goal[1], goal[2]), QUAT, BASE), tolerance=0.01, max_steps=200)
        try:
            S["t"] = S["t"] + int(r.steps_executed)
        except Exception:
            pass
        j_high = current_joints()
    pos = settle(j_high, goal, 7, True)
    event("at_high", {"pos": [round(v, 4) for v in pos], "waypoints_ok": approach_ok, "of": nwp})

    # ---- descent waypoints (IK chain) from a given start height
    def descent_joints(x, y, z_start, z_end, delta, seed_j):
        seq = []
        sj = seed_j
        k = 1
        while True:
            z = z_start - V_DESC * (k + delta)
            last = False
            if z > z_start:
                z = z_start
            if z <= z_end:
                z = z_end
                last = True
            sol = ik_for([x, y, z], QUAT, BASE, sj)
            if sol is not None:
                seq.append((z, sol))
                sj = sol
            if last or k > 40:
                break
            k += 1
        return seq

    j_hover = ik_for([BX, BY, Z_HOVER], QUAT, BASE, j_high)
    if j_hover is None:
        raise ValueError("IK failed at hover")

    # ---- calibration: the final approach Z_HIGH -> Z_HOVER runs at press speed and measures the lag
    jstar_meas = None
    seq = descent_joints(BX, BY, Z_HIGH, Z_HOVER, 0.0, j_high)
    z_virtual = Z_HIGH - (Z_HOVER - Z_TRIG)
    zprev = ee_position()[2]
    zs_cal = [zprev]
    kk = 0
    for item in seq:
        drive(item[1], 0.0)
        kk += 1
        zc = ee_position()[2]
        zs_cal.append(zc)
        if jstar_meas is None and zc <= z_virtual and zprev > z_virtual:
            jstar_meas = (kk - 1) + (zprev - z_virtual) / max(1e-6, zprev - zc)
        zprev = zc
    extra = 0
    while jstar_meas is None and extra < 10:
        drive(j_hover, 0.0)
        kk += 1
        extra += 1
        zc = ee_position()[2]
        zs_cal.append(zc)
        if zc <= z_virtual and zprev > z_virtual:
            jstar_meas = (kk - 1) + (zprev - z_virtual) / max(1e-6, zprev - zc)
        zprev = zc
    event("calibration_z", [round(v, 4) for v in zs_cal])
    if jstar_meas is not None and jstar_meas > 0.5 and jstar_meas < 12.0:
        JSTAR = jstar_meas
    event("jstar", {"measured": jstar_meas, "used": JSTAR})
    pos = settle(j_hover, [BX, BY, Z_HOVER], 10, True)
    event("at_hover", {"pos": [round(v, 4) for v in pos], "t": S["t"], "passes": len(S["passes"])})

    # ---- wait for the N-th pass
    started = False
    delta = 0.0
    guard = 0
    while not S["term"]:
        due = target_pass_due()
        if due[0]:
            b_real = due[1] - JSTAR
            delta = max(-0.5, min(2.0, float(S["t"]) - b_real))
            started = True
            event("press_decision", {"t": S["t"], "t_pred": round(due[1], 2), "b_real": round(b_real, 2),
                                     "delta": round(delta, 2), "passes_done": len(S["passes"]),
                                     "pred_info": S["pred"][2] if S["pred"] is not None else None})
            break
        if S["t"] > 1450:
            note("timeout waiting for the pass; pressing now")
            started = True
            break
        drive(j_hover, 0.0)
        guard += 1
        if guard % 25 == 0:
            note("waiting: passes=" + str(len(S["passes"])) + " nobs=" + str(len(S["obs"])) +
                 " pred=" + str(S["pred"]))

    # ---- the press
    if started and not S["term"]:
        hov = ee_position()
        seq = descent_joints(BX, BY, Z_HOVER, Z_BOTTOM, delta, j_hover)
        t_start = S["t"]
        zs_press = [hov[2]]
        trig_t = None
        zprev = hov[2]
        for item in seq:
            if not tick(item[1], 0.0):
                break
            zc = ee_position()[2]
            zs_press.append(zc)
            if trig_t is None and zc <= Z_TRIG and zprev > Z_TRIG:
                trig_t = (S["t"] - 1) + (zprev - Z_TRIG) / max(1e-6, zprev - zc)
            zprev = zc
        j_bottom = seq[len(seq) - 1][1] if len(seq) > 0 else j_hover
        for k in range(6):
            if not tick(j_bottom, 0.0):
                break
            zc = ee_position()[2]
            zs_press.append(zc)
            if trig_t is None and zc <= Z_TRIG and zprev > Z_TRIG:
                trig_t = (S["t"] - 1) + (zprev - Z_TRIG) / max(1e-6, zprev - zc)
            zprev = zc
        event("press", {"t_start": t_start, "z": [round(v, 4) for v in zs_press],
                        "est_trigger_t": None if trig_t is None else round(trig_t, 2),
                        "predicted_t": None if S["pred"] is None else round(S["pred"][1], 2)})
        # observe whether the cube stopped
        after = []
        for k in range(3):
            if S["term"]:
                break
            sm = None
            try:
                cs = cube_cands()
                if len(cs) > 0:
                    sm = cs[0]
            except Exception:
                sm = None
            if sm is not None:
                after.append({"t": S["t"], "xy": [round(sm["topx"], 4), round(sm["topy"], 4)],
                              "d_target_mm": round(1000.0 * dist2(sm["topx"], sm["topy"], TARGET["x"], TARGET["y"]), 1)})
            if not tick(j_bottom, 0.0):
                break
        event("cube_after_press", after)
        # lift clear of the button
        lift = descent_joints(BX, BY, Z_HOVER, Z_BOTTOM, 0.0, j_hover)
        for item in reversed(lift):
            if not tick(item[1], 0.0):
                break
        for k in range(3):
            if not tick(j_hover, 0.0):
                break
    REPORT["status"] = "completed"
except Exception as exc:
    REPORT["status"] = "error"
    REPORT["error"] = str(exc)
    note("ERROR: " + str(exc))

REPORT["ticks"] = S["t"]
REPORT["n_obs"] = len(S["obs"])
REPORT["n_miss"] = S["nmiss"]
REPORT["passes_final"] = [[round(p[0], 2), round(p[1] * 1000.0, 1)] for p in S["passes"]]
result = REPORT
