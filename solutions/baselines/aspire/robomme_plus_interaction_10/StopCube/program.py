import math

# StopCube (RoboMME-Plus): press the button just as the moving cube reaches the target for the N-th time.
# v07: up to 4 harmonics when a single frequency cannot explain the path (figure-eight with
#      non-uniform speed needed K=4: rms 17 mm at K=2 -> 3 mm at K=4).
# v06: trigger height cap top + 6.5 mm (bracketed from the termination tick of three presses).
# v05: path model may carry a 2nd harmonic (figure-eight paths cross the target twice per cycle);
#      K=1 unless a single frequency cannot explain the track.
# v04: press timed to cap contact (trigger height = cap top + 1 mm).
# v03: table height from the target disk (v02 took it from a robot-base mask).
# v02: the cube's path may be a closed loop (one pass per cycle) or a line (two), and its cycle time drifts.
#  - scene: target = flat disk at table height; cube = the raised object that moves while we watch a few
#    ticks; button = a raised object that stays put.
#  - tracking: windowed sinusoid model per axis (ellipse/line) refit on the last ~1.2 cycles; passes are
#    local minima of the modelled cube-target distance below the target radius (detections fail near
#    the target, so the model, not the raw detections, decides).
#  - press: start the descent JSTAR ticks before the predicted N-th pass.

S = {
    "t": 0,
    "variant": None,
    "term": False,
    "obs": [],
    "last_obs_t": -10,
    "cube_prompt": "cube",
    "miss": 0,
    "allow_localize": False,
    "emb": None,
    "passes": [],
    "model": None,
    "Hg": None,
    "Kg": 1,
    "k1_bad": 0,
    "Hg_t": 0,
    "scan": None,
    "last_pred": None,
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
    if abs(det) < 1e-12:
        return None
    x0 = (r[0] * (e * k - f * h) - b * (r[1] * k - f * r[2]) + c * (r[1] * h - e * r[2])) / det
    x1 = (a * (r[1] * k - f * r[2]) - r[0] * (d * k - f * g) + c * (d * r[2] - r[1] * g)) / det
    x2 = (a * (e * r[2] - r[1] * h) - b * (d * r[2] - r[1] * g) + r[0] * (d * h - e * g)) / det
    return [x0, x1, x2]



# ---------------------------------------------------------------- periodic model of the cube path
# p(t) = C + B cos(wt) + D sin(wt) per axis: an ellipse (closed loop) or a line oscillation.
# The cycle time drifts between cycles, so the model is refit on a window of the last ~1.5 cycles.
def gauss_solve(m, rs):
    """Solve m x = r for several right-hand sides (lists). Returns list of solutions or None."""
    n = len(m)
    a = [list(m[i]) + [r[i] for r in rs] for i in range(n)]
    nr = len(rs)
    for col in range(n):
        piv = col
        for r in range(col + 1, n):
            if abs(a[r][col]) > abs(a[piv][col]):
                piv = r
        if abs(a[piv][col]) < 1e-12:
            return None
        if piv != col:
            tmp = a[col]
            a[col] = a[piv]
            a[piv] = tmp
        for r in range(n):
            if r != col:
                fac = a[r][col] / a[col][col]
                if fac != 0.0:
                    for c in range(col, n + nr):
                        a[r][c] -= fac * a[col][c]
    return [[a[i][n + j] / a[i][i] for i in range(n)] for j in range(nr)]


def basis(K, w, tt):
    v = [1.0]
    for k in range(1, K + 1):
        v.append(math.cos(k * w * tt))
        v.append(math.sin(k * w * tt))
    return v


def fit_at(H, obs, K):
    """Least-squares Fourier fit (K harmonics of half-period H) of both axes."""
    w = math.pi / H
    m = 1 + 2 * K
    A = [[0.0] * m for i in range(m)]
    rx = [0.0] * m
    ry = [0.0] * m
    mx = obs[0][1]
    my = obs[0][2]
    sxx = 0.0
    syy = 0.0
    for o in obs:
        v = basis(K, w, o[0])
        x = o[1] - mx
        y = o[2] - my
        for i in range(m):
            vi = v[i]
            rx[i] += vi * x
            ry[i] += vi * y
            Ai = A[i]
            for j in range(i, m):
                Ai[j] += vi * v[j]
        sxx += x * x
        syy += y * y
    for i in range(m):
        for j in range(i):
            A[i][j] = A[j][i]
    sol = gauss_solve(A, [rx, ry])
    if sol is None:
        return None
    bx = sol[0]
    by = sol[1]
    rss = sxx + syy
    for i in range(m):
        rss -= bx[i] * rx[i] + by[i] * ry[i]
    bx[0] += mx
    by[0] += my
    return {"H": H, "K": K, "rss": rss, "n": len(obs), "bx": bx, "by": by}


def model_pos(f, tt):
    v = basis(f["K"], math.pi / f["H"], tt)
    x = 0.0
    y = 0.0
    for i in range(len(v)):
        x += f["bx"][i] * v[i]
        y += f["by"][i] * v[i]
    return (x, y)


def fit_search(obs, h_lo, h_hi, K):
    if len(obs) < 3 + 4 * K:
        return None
    res = []
    H = h_lo
    while H <= h_hi:
        r = fit_at(H, obs, K)
        if r is not None:
            res.append(r)
        H = H * 1.015
    if len(res) == 0:
        return None
    best = res[0]
    for r in res:
        if r["rss"] < best["rss"]:
            best = r
    # a K-harmonic model also fits at a multiple of the true period: prefer the shortest near-tie
    floor = max(best["rss"], 0.0) * 1.5 + len(obs) * 0.002 * 0.002
    for i in range(len(res)):
        r = res[i]
        if r["rss"] <= floor and r["H"] < best["H"] * 0.9:
            locmin = (i == 0 or res[i - 1]["rss"] >= r["rss"]) and (i == len(res) - 1 or res[i + 1]["rss"] >= r["rss"])
            if locmin:
                best = r
                break
    H0 = best["H"]
    H = H0 * 0.98
    while H <= H0 * 1.02:
        r = fit_at(H, obs, K)
        if r is not None and r["rss"] < best["rss"]:
            best = r
        H = H * 1.001
    best["rms"] = math.sqrt(max(0.0, best["rss"]) / len(obs))
    return best


def robust_fit(obs, h_lo, h_hi, K):
    f = fit_search(obs, h_lo, h_hi, K)
    if f is None:
        return None
    for rpass in range(2):
        resid = []
        for o in obs:
            p = model_pos(f, o[0])
            resid.append(dist2(p[0], p[1], o[1], o[2]))
        lim = max(0.010, 3.0 * quant(resid, 0.5))
        keep = [obs[i] for i in range(len(obs)) if resid[i] <= lim]
        if len(keep) == len(obs) or len(keep) < 3 + 4 * K:
            break
        f2 = fit_search(keep, max(H_MIN, f["H"] * 0.95), f["H"] * 1.05, K)
        if f2 is None:
            break
        f2["dropped"] = len(obs) - len(keep)
        f = f2
    amp = 0.0
    for i in range(1, len(f["bx"])):
        amp += f["bx"][i] * f["bx"][i] + f["by"][i] * f["by"][i]
    f["amp"] = math.sqrt(amp)
    return f


H_MIN = 4.0
H_MAX = 220.0
K_MAX = 4
WIN_H = 2.4
RMS_OK = 0.014


def update_model():
    obs = S["obs"]
    if len(obs) < 8:
        return None
    tnow = S["t"]
    if S["Hg"] is None or tnow - S["Hg_t"] >= 16:
        recent = [o for o in obs if o[0] >= tnow - 240]
        span = recent[len(recent) - 1][0] - recent[0][0]
        chosen = None
        # single-frequency path (ellipse/line) first; harmonics only if that cannot explain it
        g = robust_fit(recent, H_MIN, H_MAX, 1)
        if g is not None and g["rms"] < 0.008 and span >= 1.6 * g["H"]:
            chosen = g
        elif S["Hg"] is None or S["k1_bad"] >= 12:
            prev = g
            for K in range(2, K_MAX + 1):
                if len(recent) < 3 + 4 * K + 4:
                    break
                gK = robust_fit(recent, H_MIN, H_MAX, K)
                if gK is None or span < 2.0 * gK["H"]:
                    break
                if prev is not None and gK["rms"] > 0.6 * prev["rms"]:
                    break
                prev = gK
                if gK["rms"] < 0.004:
                    break
            if prev is not None and prev["K"] >= 2 and prev["rms"] < 0.012 and span >= 2.0 * prev["H"]:
                chosen = prev
        if chosen is not None:
            if S["Hg"] is None or abs(chosen["H"] - S["Hg"]) > 0.1 * S["Hg"] or chosen["K"] != S["Kg"]:
                note("global period: H=" + str(round(chosen["H"], 2)) + " K=" + str(chosen["K"]) +
                     " rms_mm=" + str(round(1000.0 * chosen["rms"], 2)))
            S["Hg"] = chosen["H"]
            S["Kg"] = chosen["K"]
            S["Hg_t"] = tnow
    if S["Hg"] is None:
        S["model"] = None
        return None
    Hg = S["Hg"]
    win = [o for o in obs if o[0] >= tnow - max(WIN_H * Hg, 20.0)]
    if len(win) < 8:
        win = obs[-8:]
    f = robust_fit(win, max(H_MIN, 0.85 * Hg), 1.18 * Hg, S["Kg"])
    if f is None:
        return None
    span = win[len(win) - 1][0] - win[0][0]
    f["span"] = span
    f["ok"] = f["rms"] < RMS_OK and span >= 1.5 * f["H"] and f["amp"] > 0.01 and f["n"] >= 8
    S["model"] = f
    if f["ok"]:
        S["k1_bad"] = 0
        scan_passes(f, tnow)
    else:
        S["k1_bad"] = S["k1_bad"] + 1
    return f


def pass_radius():
    if TARGET is None:
        return 0.03
    r = 0.5 * max(TARGET["ex"], TARGET["ey"])
    return max(0.02, min(0.045, r))


def model_dist(f, tt):
    p = model_pos(f, tt)
    return dist2(p[0], p[1], TARGET["x"], TARGET["y"])


def scan_events(f, t_from, t_to, armed, prev_d, dd):
    """Walk the model forward from t_from to t_to (step 0.2). A pass is a local minimum of the
    cube-target distance below the target radius while armed; re-arm once beyond 1.25 R.
    Returns (passes, armed, prev_d, dd, t_end)."""
    R = pass_radius()
    out = []
    tt = t_from
    while tt <= t_to + 1e-9:
        d = model_dist(f, tt)
        if prev_d is not None:
            ndd = d - prev_d
            if armed and dd is not None and dd < 0.0 and ndd >= 0.0 and prev_d < R:
                out.append((tt - 0.2, prev_d))
                armed = False
            if (not armed) and d > 1.25 * R:
                armed = True
            dd = ndd
        prev_d = d
        tt += 0.2
    return (out, armed, prev_d, dd, tt - 0.2)


def scan_passes(f, tnow):
    st = S["scan"]
    if st is None:
        d0 = model_dist(f, 0.0)
        st = {"t": 0.0, "armed": d0 > pass_radius(), "prev_d": None, "dd": None}
        event("scan_start", {"d0_mm": round(1000.0 * d0, 1), "armed": st["armed"], "t": tnow,
                             "H": round(f["H"], 2), "rms_mm": round(1000.0 * f["rms"], 2)})
    t_to = tnow - 1.0
    if t_to <= st["t"]:
        S["scan"] = st
        return
    res = scan_events(f, st["t"], t_to, st["armed"], st["prev_d"], st["dd"])
    for ev in res[0]:
        gap_ok = len(S["passes"]) == 0 or ev[0] - S["passes"][len(S["passes"]) - 1] >= 0.5 * f["H"]
        if not gap_ok:
            note("ignoring pass candidate at " + str(round(ev[0], 2)) + " (too close to the previous pass)")
        if ev[0] > 0.3 and gap_ok:
            S["passes"].append(round(ev[0], 2))
            event("pass_" + str(len(S["passes"])), {"t": round(ev[0], 2), "dmin_mm": round(1000.0 * ev[1], 1),
                                                    "H": round(f["H"], 2), "rms_mm": round(1000.0 * f["rms"], 2),
                                                    "now": tnow})
    S["scan"] = {"t": res[4] + 0.2, "armed": res[1], "prev_d": res[2], "dd": res[3]}


def predict_next_pass():
    """Time of the next (not yet counted) pass according to the current model, or None."""
    f = S["model"]
    st = S["scan"]
    if f is None or not f["ok"] or st is None:
        return None
    res = scan_events(f, st["t"], st["t"] + 2.2 * f["H"] + 2.0, st["armed"], st["prev_d"], st["dd"])
    for ev in res[0]:
        if len(S["passes"]) == 0 or ev[0] - S["passes"][len(S["passes"]) - 1] >= 0.5 * f["H"]:
            return ev
    return None


# ---------------------------------------------------------------- scene identification
TARGET_PROMPTS = ["purple target", "target", "bullseye target", "circular target"]
BUTTON_PROMPTS = ["button", "push button"]
CUBE_PROMPTS = ["cube", "block"]


def snapshot(prompts, maxc, kind):
    dets = []
    for prompt in prompts:
        cands = candidates(CAM, prompt)
        for c in cands[:maxc]:
            sm = cloud_summary(c, CAM)
            if sm is None or sm["n"] < 8:
                continue
            dets.append({"sm": sm, "score": cand_score(c), "prompt": prompt, "kind": kind})
    return dets


def cluster_dets(dets):
    cl = []
    for d in dets:
        sm = d["sm"]
        best = None
        for c in cl:
            dd = dist2(sm["topx"], sm["topy"], c["x"], c["y"])
            if dd < 0.025 and (best is None or dd < best[0]):
                best = (dd, c)
        if best is None:
            cl.append({"x": sm["topx"], "y": sm["topy"], "members": [d], "static": 0})
        else:
            best[1]["members"].append(d)
    for c in cl:
        c["score"] = {"target": 0.0, "button": 0.0, "cube": 0.0}
        for d in c["members"]:
            if d["score"] > c["score"][d["kind"]]:
                c["score"][d["kind"]] = d["score"]
        hi = None
        for d in c["members"]:
            if hi is None or d["sm"]["ztop"] > hi["sm"]["ztop"]:
                hi = d
        c["ztop"] = hi["sm"]["ztop"]
        c["capx"] = hi["sm"]["topx"]
        c["capy"] = hi["sm"]["topy"]
        c["ez_min"] = min(d["sm"]["ez"] for d in c["members"])
        c["exy"] = max(max(d["sm"]["ex"], d["sm"]["ey"]) for d in c["members"])
    return cl


def cl_brief(c):
    return {"xy": [round(c["x"], 4), round(c["y"], 4)], "ztop": round(c["ztop"], 4),
            "ez_min": round(c["ez_min"], 4), "exy": round(c["exy"], 3), "static": c["static"],
            "sc": {k: round(v, 3) for k, v in c["score"].items()}}


def identify_scene(J0):
    """Target = flat disk at table height. Cube = the raised object that moves. Button = a raised
    object that stays put (re-detected in place), preferring the best 'button' score."""
    dets0 = snapshot(TARGET_PROMPTS, 4, "target") + snapshot(BUTTON_PROMPTS, 4, "button") + snapshot(CUBE_PROMPTS, 4, "cube")
    if len(dets0) == 0:
        raise ValueError("nothing segmented at t=0")
    cl = cluster_dets(dets0)
    # target: among strong 'target' detections, the lowest (a flat disk lying on the table)
    tmax = 0.0
    for c in cl:
        if c["exy"] >= 0.02 and c["exy"] <= 0.14 and c["score"]["target"] > tmax:
            tmax = c["score"]["target"]
    target = None
    for c in cl:
        if c["exy"] < 0.02 or c["exy"] > 0.14 or c["score"]["target"] < 0.5 * tmax or tmax <= 0.0:
            continue
        if target is None or c["ztop"] < target["ztop"] - 0.004 or (abs(c["ztop"] - target["ztop"]) <= 0.004 and c["score"]["target"] > target["score"]["target"]):
            target = c
    if target is not None:
        table_z = target["ztop"]
    else:
        table_z = quant([d["sm"]["zlow"] for d in dets0 if d["sm"]["n"] >= 15], 0.5)
    raised_min = table_z + 0.008
    moving = []
    for k in range(5):
        for j in range(2):
            tick(J0, 0.0)
        dk = snapshot(["cube"], 4, "cube") + snapshot(["button"], 3, "button")
        for d in dk:
            sm = d["sm"]
            if sm["ztop"] < raised_min or max(sm["ex"], sm["ey"]) > 0.09:
                continue
            near = None
            for c in cl:
                dd = dist2(sm["topx"], sm["topy"], c["x"], c["y"])
                if near is None or dd < near[0]:
                    near = (dd, c)
            if near is not None and near[0] < 0.008:
                near[1]["static"] = near[1]["static"] + 1
            elif d["kind"] == "cube" and d["score"] >= 0.15 and (near is None or near[0] > 0.015):
                moving.append((float(S["t"]), sm, d["score"]))
        if len(moving) >= 2 and k >= 1:
            break
    note("clusters: " + str([cl_brief(c) for c in cl]))
    note("table_z=" + str(round(table_z, 4)) + " moving=" + str([(m[0], round(m[1]["topx"], 4), round(m[1]["topy"], 4), round(m[2], 2)) for m in moving]))
    # cube's t=0 cluster: raised, not static, nearest to the first moving detection
    cube_cl = None
    if len(moving) > 0:
        m0 = moving[0][1]
        for c in cl:
            if c["ztop"] < raised_min or c["static"] > 0:
                continue
            dd = dist2(c["x"], c["y"], m0["topx"], m0["topy"])
            if dd < 0.12 and (cube_cl is None or dd < cube_cl[0]):
                cube_cl = (dd, c)
    if cube_cl is not None:
        cube_cl = cube_cl[1]
    button = None
    for c in cl:
        if c is cube_cl or c is target or c["ztop"] < raised_min or c["ztop"] > table_z + 0.07 or c["exy"] > 0.16:
            continue
        if target is not None and dist2(c["x"], c["y"], target["x"], target["y"]) < 0.05:
            continue
        if len(moving) > 0 and c["static"] == 0:
            far = True
            for m in moving:
                if dist2(c["x"], c["y"], m[1]["topx"], m[1]["topy"]) < 0.03:
                    far = False
            if not far:
                continue
        sc = c["score"]["button"] + (0.5 if c["static"] > 0 else 0.0)
        if button is None or sc > button[0]:
            button = (sc, c)
    if button is not None:
        button = button[1]
    return target, button, cube_cl, moving, table_z


def cube_ok(sm):
    if sm is None or sm["n"] < 6:
        return False
    if max(sm["ex"], sm["ey"]) > 0.09:
        return False
    if sm["z"] < TABLE_Z + 0.004 or sm["z"] > TABLE_Z + 0.045:
        return False
    if sm["ztop"] < TABLE_Z + 0.008:
        return False
    if dist2(sm["topx"], sm["topy"], BUTTON["cx"], BUTTON["cy"]) < 0.04:
        return False
    if TARGET is not None and dist2(sm["topx"], sm["topy"], TARGET["x"], TARGET["y"]) > 0.6:
        return False
    return True


def observe_cube():
    tnow = S["t"]
    pred = None
    f = S["model"]
    if f is not None and f["ok"]:
        pred = model_pos(f, float(tnow))
    elif len(S["obs"]) > 0:
        last = S["obs"][len(S["obs"]) - 1]
        pred = (last[1], last[2])
    S["last_obs_t"] = tnow
    valid = []
    cands = candidates(CAM, S["cube_prompt"])
    for c in cands[:4]:
        sm = cloud_summary(c, CAM)
        if cube_ok(sm):
            valid.append(sm)
    chosen = None
    if len(valid) > 0:
        chosen = valid[0]
        if pred is not None:
            bestd = None
            for sm in valid:
                dd = dist2(sm["topx"], sm["topy"], pred[0], pred[1])
                if bestd is None or dd < bestd:
                    bestd = dd
                    chosen = sm
            gate = 0.06
            if f is None or not f["ok"]:
                gate = 0.12
            if bestd > gate:
                chosen = None
    if chosen is None:
        S["miss"] = S["miss"] + 1
        return None
    S["miss"] = 0
    S["obs"].append((float(tnow), chosen["topx"], chosen["topy"]))
    return chosen


# ---------------------------------------------------------------- motion with observation
def obs_interval():
    if len(S["passes"]) >= COUNT - 1:
        return 1
    return 2


def drive(joints, grip):
    ran = tick(joints, grip)
    if S["t"] - S["last_obs_t"] >= obs_interval():
        if observe_cube() is not None:
            update_model()
    return ran


def press_plan():
    if len(S["passes"]) >= COUNT:
        return float(S["t"])
    if len(S["passes"]) == COUNT - 1:
        pr = predict_next_pass()
        if pr is not None:
            S["last_pred"] = [round(pr[0], 2), round(1000.0 * pr[1], 1)]
            return pr[0] - JSTAR
    return None


def press_due(margin):
    b = press_plan()
    if b is None:
        return False
    return S["t"] >= b - margin


def dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def settle(joints, goal, max_ticks):
    prev = ee_position()
    for k in range(max_ticks):
        if press_due(0.0):
            break
        if not drive(joints, 0.0):
            break
        cur = ee_position()
        moved = dist3(cur, prev)
        prev = cur
        if dist3(cur, goal) < 0.004 and moved < 0.0008:
            break
    return ee_position()


def model_brief():
    f = S["model"]
    if f is None:
        return None
    return {"H": round(f["H"], 2), "rms_mm": round(1000.0 * f["rms"], 2), "ok": f["ok"], "n": f["n"],
            "span": round(f.get("span", 0.0), 1), "amp_mm": round(1000.0 * f["amp"], 1)}


# ================================================================== main
result = REPORT
COUNT = 2
BUTTON = None
TARGET = None
TABLE_Z = 0.0
JSTAR = 5.0
BASE = "robot_base"
CAM = "front"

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
        tmeta = cam_robomme.get_task_metadata()
        note("task metadata: " + str(tmeta))
    except Exception as exc:
        note("task metadata unavailable: " + str(exc))
    try:
        video = cam_robomme.get_conditioning_video()
        note("conditioning video frames: " + str(len(video)))
        if len(video) > 0:
            fr = video[0]
            note("video frame type: " + str(type(fr)) + " repr: " + str(fr)[:400])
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
        if CAM not in keys:
            for k in keys:
                if "wrist" not in k and "hand" not in k:
                    CAM = k
                    break
    except Exception as exc:
        note("camera discovery failed: " + str(exc))
    home_pose = st0.end_effector_poses["primary"]
    QUAT = [float(v) for v in home_pose.quaternion_wxyz]
    P0 = [float(v) for v in home_pose.position]
    J0 = [float(v) for v in st0.joint_positions["primary"]]
    event("home_ee", [round(v, 4) for v in P0])

    # ---- scene identification (a few ticks of watching to tell the moving cube from the button)
    tcl, bcl, ccl, moving, table_z = identify_scene(J0)
    TABLE_Z = table_z
    if bcl is None:
        raise ValueError("button not identified")
    BUTTON = {"cx": bcl["capx"], "cy": bcl["capy"], "ztop": bcl["ztop"]}
    event("button", cl_brief(bcl))
    if tcl is not None:
        tm = None
        for d in tcl["members"]:
            if d["kind"] == "target" and (tm is None or d["score"] > tm["score"]):
                tm = d
        TARGET = {"x": tm["sm"]["x"], "y": tm["sm"]["y"], "ex": tm["sm"]["ex"], "ey": tm["sm"]["ey"]}
        event("target", {"xy": [round(TARGET["x"], 4), round(TARGET["y"], 4)],
                         "ext": [round(TARGET["ex"], 3), round(TARGET["ey"], 3)],
                         "radius_mm": round(1000.0 * pass_radius(), 1), "prompt": tm["prompt"]})
    else:
        raise ValueError("target not identified")
    if ccl is not None:
        cm = None
        for d in ccl["members"]:
            if d["kind"] == "cube" and (cm is None or d["score"] > cm["score"]):
                cm = d
        if cm is not None:
            S["obs"].append((0.0, cm["sm"]["topx"], cm["sm"]["topy"]))
    for m in moving:
        S["obs"].append((m[0], m[1]["topx"], m[1]["topy"]))
    S["obs"] = sorted(S["obs"])
    S["cube_prompt"] = "cube"
    S["last_obs_t"] = S["t"]
    event("cube_track_seed", [(o[0], round(o[1], 4), round(o[2], 4)) for o in S["obs"]])

    # ---- press geometry from the observed button cap
    cap_top = BUTTON["ztop"]
    BX = BUTTON["cx"]
    BY = BUTTON["cy"]
    # the button registers on contact: bracketed from three presses, the EE height at trigger is
    # ~6.5 mm above the observed (depth) cap top
    Z_TRIG = cap_top + 0.0065
    Z_HOVER = cap_top + 0.03
    Z_BOTTOM = cap_top - 0.03
    DROP = Z_HOVER - Z_BOTTOM
    V_DESC = 0.01
    JSTAR = (Z_HOVER - Z_TRIG) / V_DESC + 1.5
    event("press_geometry", {"cap_top": round(cap_top, 4), "xy": [round(BX, 4), round(BY, 4)],
                             "hover": round(Z_HOVER, 4), "jstar": round(JSTAR, 2)})

    # ---- approach: Cartesian line home -> hover above the button, one tick per waypoint
    goal = [BX, BY, Z_HOVER]
    dist = dist3(P0, goal)
    nwp = int(max(15, math.ceil(dist / 0.02)))
    seed = J0
    approach_ok = 0
    for k in range(1, nwp + 1):
        tau = float(k) / nwp
        sig = 0.5 - 0.5 * math.cos(math.pi * tau)
        wp = [P0[i] + sig * (goal[i] - P0[i]) for i in range(3)]
        sol = ik_for(wp, QUAT, BASE, seed)
        if sol is None:
            continue
        seed = sol
        approach_ok += 1
        drive(sol, 0.0)
    j_hover = ik_for(goal, QUAT, BASE, seed)
    if j_hover is None:
        raise ValueError("IK failed at hover")
    pos = settle(j_hover, goal, 20)
    event("at_hover", {"pos": [round(v, 4) for v in pos], "waypoints_ok": approach_ok, "of": nwp,
                       "passes": S["passes"], "model": model_brief()})

    def descent_joints(x, y, z_start, delta, seed_j):
        seq = []
        sj = seed_j
        k = 1
        while True:
            z = z_start - V_DESC * (k + delta)
            last = False
            if z <= z_start - DROP:
                z = z_start - DROP
                last = True
            sol = ik_for([x, y, z], QUAT, BASE, sj)
            if sol is not None:
                seq.append((z, sol))
                sj = sol
            if last or k > 40:
                break
            k += 1
        return seq

    # ---- wait for the N-th pass
    started = False
    delta = 0.0
    guard = 0
    while not S["term"]:
        b_real = press_plan()
        if b_real is not None and S["t"] >= b_real - 1e-6:
            delta = max(0.0, min(1.0, S["t"] - b_real))
            started = True
            event("press_decision", {"t": S["t"], "b_real": round(b_real, 2), "delta": round(delta, 2),
                                     "passes": S["passes"], "pred": S["last_pred"], "model": model_brief()})
            break
        if S["t"] > 1400:
            note("timeout waiting for the pass; pressing now")
            started = True
            break
        drive(j_hover, 0.0)
        guard += 1
        if guard % 20 == 0:
            note("waiting passes=" + str(S["passes"]) + " model=" + str(model_brief()) + " nobs=" + str(len(S["obs"])))

    # ---- the press
    if started and not S["term"]:
        hov = ee_position()
        seq = descent_joints(BX, BY, Z_HOVER, delta, j_hover)
        t_start = S["t"]
        zs_press = [hov[2]]
        trig_t = None
        zprev = hov[2]
        for item in seq:
            tick(item[1], 0.0)
            zc = ee_position()[2]
            zs_press.append(zc)
            if trig_t is None and zc <= Z_TRIG and zprev > Z_TRIG:
                trig_t = (S["t"] - 1) + (zprev - Z_TRIG) / max(1e-6, zprev - zc)
            zprev = zc
        j_bottom = seq[len(seq) - 1][1] if len(seq) > 0 else j_hover
        for k in range(8):
            if not tick(j_bottom, 0.0):
                break
            zc = ee_position()[2]
            zs_press.append(zc)
            if trig_t is None and zc <= Z_TRIG and zprev > Z_TRIG:
                trig_t = (S["t"] - 1) + (zprev - Z_TRIG) / max(1e-6, zprev - zc)
            zprev = zc
        event("press", {"t_start": t_start, "z": [round(v, 4) for v in zs_press],
                        "est_trigger_t": None if trig_t is None else round(trig_t, 2), "pred": S["last_pred"]})
        after = []
        for k in range(3):
            sm = None
            try:
                cands = candidates(CAM, S["cube_prompt"])
                for c in cands[:3]:
                    sm2 = cloud_summary(c, CAM)
                    if cube_ok(sm2):
                        sm = sm2
                        break
            except Exception:
                sm = None
            if sm is not None:
                after.append({"t": S["t"], "xy": [round(sm["topx"], 4), round(sm["topy"], 4)],
                              "d_target": round(dist2(sm["topx"], sm["topy"], TARGET["x"], TARGET["y"]), 4)})
            if not tick(j_bottom, 0.0):
                break
            tick(j_bottom, 0.0)
        event("cube_after_press", after)
        lift = descent_joints(BX, BY, Z_HOVER, 0.0, j_hover)
        for item in reversed(lift):
            if not tick(item[1], 0.0):
                break
        for k in range(4):
            if not tick(j_hover, 0.0):
                break
    REPORT["status"] = "completed"
except Exception as exc:
    REPORT["status"] = "error"
    REPORT["error"] = str(exc)
    note("ERROR: " + str(exc))

REPORT["ticks"] = S["t"]
REPORT["passes"] = S["passes"]
REPORT["model"] = model_brief()
REPORT["n_obs"] = len(S["obs"])
REPORT["obs_mm"] = [[int(o[0]), int(round(1000.0 * o[1])), int(round(1000.0 * o[2]))] for o in S["obs"]]
result = REPORT
