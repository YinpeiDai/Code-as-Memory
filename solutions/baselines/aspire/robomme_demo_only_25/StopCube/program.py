import math

# StopCube: press the button just as the oscillating cube reaches the target for the N-th time.
# Strategy: track the cube every 1-2 ticks with SAM3 + depth, fit a sinusoid p(t) = C + B cos(wt) + D sin(wt),
# predict the N-th crossing of the target, calibrate the arm's descent lag with a free-air mock press,
# and start the real press so that the button trigger height is passed at the predicted crossing time.

S = {
    "t": 0,
    "variant": None,
    "term": False,
    "obs": [],
    "last_obs_t": -10,
    "fit": None,
    "fitH": None,
    "cube_prompt": None,
    "miss": 0,
    "nfit": 0,
    "allow_localize": True,
    "emb": None,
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


# ---------------------------------------------------------------- scene localization (t = 0)
def find_button():
    best = None
    valid = []
    for prompt in ["button", "white button", "push button", "round button"]:
        cands = candidates(CAM, prompt)
        for c in cands[:4]:
            sm = cloud_summary(c, CAM)
            if sm is None or sm["n"] < 15:
                continue
            exy = max(sm["ex"], sm["ey"])
            if exy < 0.02 or exy > 0.16:
                continue
            if sm["ztop"] > HOME_Z - 0.25:
                continue
            sc = cand_score(c)
            note("button cand '" + prompt + "' score=" + str(round(sc, 3)) + " " + str(fmt_sm(sm)))
            valid.append(sm)
            if best is None or sc > best[0]:
                best = (sc, sm, prompt)
        if best is not None:
            break
    if best is not None:
        # a mask may cover only the plate or only the cap: take the highest cap among overlapping masks
        sm = best[1]
        for other in valid:
            if dist2(other["topx"], other["topy"], sm["topx"], sm["topy"]) < 0.04 and other["ztop"] > sm["ztop"] + 0.004:
                note("raising cap top from overlapping mask: " + str(round(other["ztop"], 4)))
                sm["ztop"] = other["ztop"]
                sm["topx"] = other["topx"]
                sm["topy"] = other["topy"]
    return best


def fmt_sm(sm):
    return {
        "n": sm["n"], "xyz": [round(sm["x"], 4), round(sm["y"], 4), round(sm["z"], 4)],
        "top": [round(sm["topx"], 4), round(sm["topy"], 4), round(sm["ztop"], 4)],
        "ext": [round(sm["ex"], 3), round(sm["ey"], 3), round(sm["ez"], 3)],
    }


def find_target(button):
    best = None
    for prompt in ["target", "bullseye target", "purple target", "round target", "circular target"]:
        cands = candidates(CAM, prompt)
        for c in cands[:5]:
            sm = cloud_summary(c, CAM)
            if sm is None or sm["n"] < 10:
                continue
            exy = max(sm["ex"], sm["ey"])
            if exy < 0.02 or exy > 0.13:
                continue
            if sm["ez"] > 0.008:
                continue
            if sm["ztop"] > HOME_Z - 0.25:
                continue
            if button is not None and dist2(sm["x"], sm["y"], button["cx"], button["cy"]) < 0.05:
                continue
            sc = cand_score(c)
            note("target cand '" + prompt + "' score=" + str(round(sc, 3)) + " " + str(fmt_sm(sm)))
            if best is None or sc > best[0]:
                best = (sc, sm, prompt)
        if best is not None:
            break
    return best


def cube_ok(sm, button, table_z, target):
    if sm is None or sm["n"] < 6:
        return False
    exy = max(sm["ex"], sm["ey"])
    if exy > 0.09:
        return False
    if table_z is not None:
        if sm["z"] < table_z + 0.004 or sm["z"] > table_z + 0.045:
            return False
    if button is not None and dist2(sm["topx"], sm["topy"], button["cx"], button["cy"]) < 0.045:
        return False
    if target is not None and sm["ez"] < 0.006 and dist2(sm["x"], sm["y"], target["x"], target["y"]) < 0.03:
        return False
    # the cube slides on the table around the target; anything far away is a different object
    if target is not None and dist2(sm["topx"], sm["topy"], target["x"], target["y"]) > 0.6:
        return False
    if button is not None and dist2(sm["topx"], sm["topy"], button["cx"], button["cy"]) > 1.0:
        return False
    return True


CUBE_PROMPTS = ["cube", "small cube", "block", "box", "small block"]


def find_cube_initial(button, table_z, target):
    for prompt in CUBE_PROMPTS:
        cands = candidates(CAM, prompt)
        for c in cands[:4]:
            sm = cloud_summary(c, CAM)
            if not cube_ok(sm, button, table_z, target):
                continue
            note("cube cand '" + prompt + "' score=" + str(round(cand_score(c), 3)) + " " + str(fmt_sm(sm)))
            return (prompt, sm)
    return None


# ---------------------------------------------------------------- cube tracking + sinusoid fit
def predict_pos(tt):
    f = S["fit"]
    if f is None:
        return None
    w = math.pi / f["H"]
    c = math.cos(w * tt)
    s = math.sin(w * tt)
    return (f["cx"] + f["bx"] * c + f["dx"] * s, f["cy"] + f["by"] * c + f["dy"] * s)


def observe_cube():
    tnow = S["t"]
    pred = None
    if S["fit"] is not None and S["fit"]["mature"]:
        pred = predict_pos(tnow)
    elif len(S["obs"]) > 0:
        last = S["obs"][len(S["obs"]) - 1]
        pred = (last[1], last[2])
    prompts = [S["cube_prompt"]]
    if S["miss"] >= 4:
        prompts = [S["cube_prompt"]] + [p for p in CUBE_PROMPTS if p != S["cube_prompt"]]
    chosen = None
    for prompt in prompts:
        valid = []
        cands = candidates(CAM, prompt)
        for c in cands[:3]:
            sm = cloud_summary(c, CAM)
            if cube_ok(sm, BUTTON, TABLE_Z, TARGET):
                valid.append(sm)
        if len(valid) > 0:
            chosen = valid[0]
            if pred is not None and len(valid) > 1:
                bestd = None
                for sm in valid:
                    dd = dist2(sm["topx"], sm["topy"], pred[0], pred[1])
                    if bestd is None or dd < bestd:
                        bestd = dd
                        chosen = sm
            if prompt != S["cube_prompt"]:
                note("switching cube prompt to '" + prompt + "'")
                S["cube_prompt"] = prompt
            break
    S["last_obs_t"] = tnow
    if chosen is None:
        S["miss"] = S["miss"] + 1
        return None
    S["miss"] = 0
    S["obs"].append((float(tnow), chosen["topx"], chosen["topy"]))
    return chosen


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


def fit_once(H, obs, mx, my):
    w = math.pi / H
    n = 0.0
    sc = 0.0
    ss = 0.0
    scc = 0.0
    sss = 0.0
    scs = 0.0
    sx = 0.0
    sxc = 0.0
    sxs = 0.0
    sy = 0.0
    syc = 0.0
    sys = 0.0
    sxx = 0.0
    syy = 0.0
    for o in obs:
        c = math.cos(w * o[0])
        s = math.sin(w * o[0])
        x = o[1] - mx
        y = o[2] - my
        n += 1.0
        sc += c
        ss += s
        scc += c * c
        sss += s * s
        scs += c * s
        sx += x
        sxc += x * c
        sxs += x * s
        sy += y
        syc += y * c
        sys += y * s
        sxx += x * x
        syy += y * y
    m = [[n, sc, ss], [sc, scc, scs], [ss, scs, sss]]
    bxv = solve3(m, [sx, sxc, sxs])
    byv = solve3(m, [sy, syc, sys])
    if bxv is None or byv is None:
        return None
    rss = sxx - (bxv[0] * sx + bxv[1] * sxc + bxv[2] * sxs) + syy - (byv[0] * sy + byv[1] * syc + byv[2] * sys)
    return (rss, bxv, byv)


def fit_sinusoid(obs, h_lo, h_hi, h_step):
    if len(obs) < 8:
        return None
    mx = sum(o[1] for o in obs) / len(obs)
    my = sum(o[2] for o in obs) / len(obs)
    best = None
    H = h_lo
    while H <= h_hi:
        r = fit_once(H, obs, mx, my)
        if r is not None and (best is None or r[0] < best[0]):
            best = (r[0], H, r[1], r[2])
        H += h_step
    if best is None:
        return None
    H0 = best[1]
    H = max(20.0, H0 - 1.5 * h_step)
    while H <= H0 + 1.5 * h_step:
        r = fit_once(H, obs, mx, my)
        if r is not None and r[0] < best[0]:
            best = (r[0], H, r[1], r[2])
        H += h_step / 20.0
    rss, H, bx, by = best
    rms = math.sqrt(max(0.0, rss) / len(obs))
    return {
        "H": H, "rms": rms,
        "cx": bx[0] + mx, "bx": bx[1], "dx": bx[2],
        "cy": by[0] + my, "by": by[1], "dy": by[2],
    }


def crossing_times(f, count, tx, ty):
    """Return (list of first `count` times t>0 where the cube passes the target, info)."""
    # principal direction of the oscillation
    a = f["bx"] * f["bx"] + f["dx"] * f["dx"]
    b = f["bx"] * f["by"] + f["dx"] * f["dy"]
    c = f["by"] * f["by"] + f["dy"] * f["dy"]
    ang = 0.5 * math.atan2(2.0 * b, a - c)
    ux = math.cos(ang)
    uy = math.sin(ang)
    bu = ux * f["bx"] + uy * f["by"]
    du = ux * f["dx"] + uy * f["dy"]
    amp = math.sqrt(bu * bu + du * du)
    info = {"amp": amp, "used_target": False}
    a0 = 0.0
    if tx is not None:
        a0t = ux * (f["cx"] - tx) + uy * (f["cy"] - ty)
        perp = abs(-uy * (tx - f["cx"]) + ux * (ty - f["cy"]))
        info["target_along"] = a0t
        info["target_perp"] = perp
        if abs(a0t) < 0.5 * amp and perp < 0.04:
            a0 = a0t
            info["used_target"] = True
    if amp < 1e-6:
        return ([], info)
    theta = math.atan2(du, bu)
    alpha = math.acos(max(-1.0, min(1.0, -a0 / amp)))
    w = math.pi / f["H"]
    # count from the cube's last turning point at or before t = 0 (t ~ 0 when the cube starts at rest)
    m = math.floor((0.5 * w - theta) / math.pi)
    t_ext = (theta + m * math.pi) / w
    info["t_extreme0"] = t_ext
    roots = []
    for k in range(-3, count + 4):
        for sgn in [1.0, -1.0]:
            tr = (theta + sgn * alpha + 2.0 * math.pi * k) / w
            if tr > t_ext + 0.5:
                roots.append(tr)
    roots = sorted(roots)
    return (roots[:count], info)


def refit():
    obs = S["obs"]
    if len(obs) < 8:
        return None
    prev = S["fitH"]
    if S["fit"] is None or not S["fit"]["mature"]:
        prev = None
    if prev is None:
        f = fit_sinusoid(obs, 30.0, 400.0, 1.0)
    else:
        f = fit_sinusoid(obs, max(25.0, prev * 0.8), prev * 1.25, 0.5)
    if f is None:
        return None
    # robust passes: drop observations far from the current fit and refit (wrong-object detections)
    for rpass in range(3):
        w = math.pi / f["H"]
        keep = []
        resid = []
        for o in obs:
            px = f["cx"] + f["bx"] * math.cos(w * o[0]) + f["dx"] * math.sin(w * o[0])
            py = f["cy"] + f["by"] * math.cos(w * o[0]) + f["dy"] * math.sin(w * o[0])
            resid.append(dist2(px, py, o[1], o[2]))
        lim = max(0.015, 3.0 * quant(resid, 0.5))
        for i in range(len(obs)):
            if resid[i] <= lim:
                keep.append(obs[i])
        if len(keep) < 8 or len(keep) == len(obs):
            break
        if rpass == 0 and prev is None:
            f2 = fit_sinusoid(keep, 30.0, 400.0, 1.0)
        else:
            f2 = fit_sinusoid(keep, max(25.0, f["H"] * 0.85), f["H"] * 1.15, 0.25)
        if f2 is None:
            break
        f2["dropped"] = len(obs) - len(keep)
        f = f2
    span = obs[len(obs) - 1][0] - obs[0][0]
    tx = None
    ty = None
    if TARGET is not None:
        tx = TARGET["x"]
        ty = TARGET["y"]
    roots, info = crossing_times(f, COUNT, tx, ty)
    f["roots"] = roots
    f["info"] = info
    f["span"] = span
    f["mature"] = (
        len(obs) >= 15 and span >= 1.2 * f["H"] and f["rms"] < 0.012 and info["amp"] > 0.04
        and len(roots) >= COUNT and f["H"] >= 25.0
    )
    f["tN"] = roots[COUNT - 1] if len(roots) >= COUNT else None
    S["fit"] = f
    S["fitH"] = f["H"]
    S["nfit"] = S["nfit"] + 1
    return f


def fit_summary(f):
    if f is None:
        return None
    return {
        "H": round(f["H"], 2), "rms_mm": round(f["rms"] * 1000.0, 2), "span": round(f["span"], 1),
        "amp": round(f["info"]["amp"], 4), "mature": f["mature"],
        "tN": None if f["tN"] is None else round(f["tN"], 2),
        "roots": [round(r, 1) for r in f["roots"]],
        "used_target": f["info"]["used_target"],
        "target_along_mm": round(1000.0 * f["info"].get("target_along", 0.0), 1),
        "nobs": len(S["obs"]),
        "phase0_cos": round(phase0(f), 3),
        "t_extreme0": round(f["info"].get("t_extreme0", 0.0), 2),
    }


def phase0(f):
    # cos-component share of the oscillation at t=0: +-1 means the cube started at an extreme
    a = math.sqrt(f["bx"] * f["bx"] + f["by"] * f["by"])
    d = math.sqrt(f["dx"] * f["dx"] + f["dy"] * f["dy"])
    if a + d < 1e-9:
        return 0.0
    return a / math.sqrt(a * a + d * d)


# ---------------------------------------------------------------- motion with observation
def maybe_observe(every):
    if S["t"] - S["last_obs_t"] >= every:
        observe_cube()


def obs_interval():
    f = S["fit"]
    if f is not None and f["mature"] and f["tN"] is not None:
        if f["tN"] - JSTAR - S["t"] < 22.0:
            return 1
    return 2


def drive(joints, grip):
    ran = tick(joints, grip)
    maybe_observe(obs_interval())
    if S["nfit"] == 0 or S["t"] % 10 == 0 or obs_interval() == 1:
        if len(S["obs"]) >= 8:
            refit()
    return ran


def press_due(margin):
    f = S["fit"]
    if f is not None and f["mature"] and f["tN"] is not None:
        return S["t"] >= f["tN"] - JSTAR - margin
    return False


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


def dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


# ================================================================== main
result = REPORT
COUNT = 2
BUTTON = None
TARGET = None
TABLE_Z = None
JSTAR = 6.0
BASE = "robot_base"
CAM = "front"
HOME_Z = 10.0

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
        note("controller metadata: " + str(meta))
    except Exception as exc:
        note("controller metadata unavailable: " + str(exc))
    try:
        tmeta = cam_robomme.get_task_metadata()
        note("task metadata: " + str(tmeta))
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
            probe = candidates(CAM, "button")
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

    # ---- scene localization at t = 0
    bres = find_button()
    if bres is None:
        raise ValueError("button not found")
    bsm = bres[1]
    BUTTON = {"cx": bsm["topx"], "cy": bsm["topy"], "ztop": bsm["ztop"], "sm": bsm}
    event("button", fmt_sm(bsm))
    tres = find_target(BUTTON)
    if tres is not None:
        TARGET = tres[1]
        TABLE_Z = TARGET["z"]
        event("target", fmt_sm(TARGET))
    else:
        note("target not found; will use the oscillation centre")
        TABLE_Z = bsm["zlow"]
    cres = find_cube_initial(BUTTON, TABLE_Z, TARGET)
    if cres is None:
        cres = find_cube_initial(BUTTON, None, TARGET)
    if cres is None:
        raise ValueError("cube not found")
    S["cube_prompt"] = cres[0]
    S["obs"].append((0.0, cres[1]["topx"], cres[1]["topy"]))
    S["last_obs_t"] = 0
    event("cube0", fmt_sm(cres[1]))

    # ---- press geometry from the observed button cap
    cap_top = BUTTON["ztop"]
    BX = BUTTON["cx"]
    BY = BUTTON["cy"]
    Z_TRIG = cap_top - 0.004
    Z_HOVER = cap_top + 0.03
    Z_BOTTOM = cap_top - 0.03
    DROP = Z_HOVER - Z_BOTTOM
    Z_HIGH = Z_HOVER + DROP
    V_DESC = 0.01
    JSTAR = (Z_HOVER - Z_TRIG) / V_DESC + 1.5
    event("press_geometry", {"cap_top": round(cap_top, 4), "xy": [round(BX, 4), round(BY, 4)],
                             "hover": round(Z_HOVER, 4), "high": round(Z_HIGH, 4), "bottom": round(Z_BOTTOM, 4)})

    # ---- approach: Cartesian line home -> above button (Z_HIGH), one tick per waypoint
    goal = [BX, BY, Z_HIGH]
    dist = dist3(P0, goal)
    nwp = int(max(15, math.ceil(dist / 0.011)))
    seed = J0
    j_high = None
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
    j_high = ik_for(goal, QUAT, BASE, seed)
    if j_high is None:
        note("IK failed at high hover; trying move_to_pose")
        r = move_to_pose(Pose((goal[0], goal[1], goal[2]), QUAT, BASE), tolerance=0.01, max_steps=200)
        try:
            S["t"] = S["t"] + int(r.steps_executed)
        except Exception:
            pass
        j_high = current_joints()
    pos = settle(j_high, goal, 12)
    event("at_high", {"pos": [round(v, 4) for v in pos], "waypoints_ok": approach_ok, "of": nwp})
    event("fit_after_approach", fit_summary(S["fit"]))

    # ---- descent waypoints (IK chain) from a given start height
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

    j_hover = ik_for([BX, BY, Z_HOVER], QUAT, BASE, j_high)
    if j_hover is None:
        raise ValueError("IK failed at hover")

    # ---- free-air calibration of the press timing (skip if the crossing is imminent)
    skip_cal = False
    f = S["fit"]
    if f is not None and f["mature"] and f["tN"] is not None:
        if f["tN"] - JSTAR - S["t"] < 30.0:
            skip_cal = True
    jstar_meas = None
    if not skip_cal:
        seq = descent_joints(BX, BY, Z_HIGH, 0.0, j_high)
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
        while jstar_meas is None and extra < 12:
            drive(j_hover, 0.0)
            kk += 1
            extra += 1
            zc = ee_position()[2]
            zs_cal.append(zc)
            if zc <= z_virtual and zprev > z_virtual:
                jstar_meas = (kk - 1) + (zprev - z_virtual) / max(1e-6, zprev - zc)
            zprev = zc
        event("calibration_z", [round(v, 4) for v in zs_cal])
        if jstar_meas is not None and jstar_meas > 1.0 and jstar_meas < 20.0:
            JSTAR = jstar_meas
        event("jstar", {"measured": jstar_meas, "used": JSTAR})
    else:
        note("skipping calibration; crossing imminent")
    pos = settle(j_hover, [BX, BY, Z_HOVER], 15)
    event("at_hover", [round(v, 4) for v in pos])

    # ---- wait for the N-th crossing
    started = False
    delta = 0.0
    guard = 0
    while not S["term"]:
        f = S["fit"]
        if f is not None and f["mature"] and f["tN"] is not None:
            b_real = f["tN"] - JSTAR
            if S["t"] >= b_real - 1e-6:
                delta = min(1.0, S["t"] - b_real)
                started = True
                event("press_decision", {"t": S["t"], "b_real": round(b_real, 2), "delta": round(delta, 2),
                                         "fit": fit_summary(f)})
                break
        if S["t"] > 1150:
            note("timeout waiting for a mature prediction; pressing now")
            started = True
            break
        drive(j_hover, 0.0)
        guard += 1
        if guard % 20 == 0:
            note("waiting fit=" + str(fit_summary(S["fit"])))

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
                        "est_trigger_t": None if trig_t is None else round(trig_t, 2),
                        "predicted_tN": None if S["fit"] is None else S["fit"]["tN"]})
        # observe whether the cube stopped
        after = []
        for k in range(3):
            sm = None
            try:
                cands = candidates(CAM, S["cube_prompt"])
                for c in cands[:3]:
                    sm2 = cloud_summary(c, CAM)
                    if cube_ok(sm2, BUTTON, TABLE_Z, TARGET):
                        sm = sm2
                        break
            except Exception:
                sm = None
            if sm is not None:
                d = None
                if TARGET is not None:
                    d = round(dist2(sm["topx"], sm["topy"], TARGET["x"], TARGET["y"]), 4)
                after.append({"t": S["t"], "xy": [round(sm["topx"], 4), round(sm["topy"], 4)], "d_target": d})
            if not tick(j_bottom, 0.0):
                break
            tick(j_bottom, 0.0)
        event("cube_after_press", after)
        # lift back up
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
REPORT["final_fit"] = fit_summary(S["fit"])
REPORT["n_obs"] = len(S["obs"])
result = REPORT
