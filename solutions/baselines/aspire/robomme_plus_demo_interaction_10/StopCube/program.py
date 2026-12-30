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
    if target is not None and sm["ztop"] < target["ztop"] + 0.008:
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



# ================================================================ v01: online pass counting + phase matching
# The cube runs around a closed path (line, circle, ellipse, figure-8 ...) that crosses the target.
# Every tick: observe the cube, record the cube-target distance, detect a "pass" as a local minimum of
# that distance below R_PASS.  The time of the next pass is predicted by matching the cube's current
# position/heading against the recorded history (the same point on an earlier lap) and adding the time
# that earlier lap took from there to its pass.  The press starts when that remaining time equals the
# calibrated descent lag JSTAR.
R_PASS = 0.03
P = {"d": [], "passes": [], "armed": True, "pred_log": []}


def observe_cube():
    tnow = S["t"]
    pred = None
    if len(S["obs"]) > 1:
        a = S["obs"][len(S["obs"]) - 1]
        b = S["obs"][len(S["obs"]) - 2]
        dt = max(1.0, a[0] - b[0])
        k = (tnow - a[0]) / dt
        pred = (a[1] + k * (a[1] - b[1]), a[2] + k * (a[2] - b[2]))
    elif len(S["obs"]) > 0:
        last = S["obs"][len(S["obs"]) - 1]
        pred = (last[1], last[2])
    prompts = [S["cube_prompt"]]
    if S["miss"] >= 3:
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
    # reject a jump that is physically implausible relative to the extrapolation (wrong object)
    if pred is not None and len(S["obs"]) > 2:
        if dist2(chosen["topx"], chosen["topy"], pred[0], pred[1]) > 0.08:
            S["miss"] = S["miss"] + 1
            note("rejecting cube jump " + str(round(dist2(chosen["topx"], chosen["topy"], pred[0], pred[1]), 3)))
            if S["miss"] < 3:
                return None
    S["miss"] = 0
    S["obs"].append((float(tnow), chosen["topx"], chosen["topy"]))
    update_passes()
    return chosen


def tdist(o):
    return dist2(o[1], o[2], TX, TY)


def update_passes():
    obs = S["obs"]
    n = len(obs)
    if n < 3:
        return
    a = obs[n - 3]
    b = obs[n - 2]
    c = obs[n - 1]
    da = tdist(a)
    db = tdist(b)
    dc = tdist(c)
    if db < R_PASS + 0.012 and len(P["passes"]) > 0 and not P["armed"]:
        return
    if db >= R_PASS + 0.012:
        P["armed"] = True
    if db < da and db <= dc and db < R_PASS and P["armed"]:
        # parabolic refinement of the minimum time (non-uniform spacing handled approximately)
        den = da - 2.0 * db + dc
        off = 0.0
        if den > 1e-9:
            off = 0.5 * (da - dc) / den
        off = max(-0.5, min(0.5, off))
        if off >= 0:
            tp = b[0] + off * (c[0] - b[0])
        else:
            tp = b[0] + off * (b[0] - a[0])
        P["passes"].append(tp)
        P["armed"] = False
        event("pass_" + str(len(P["passes"])), {"t": round(tp, 2), "dmin_mm": round(1000.0 * db, 1)})


def pass_after(t0):
    for tp in P["passes"]:
        if tp > t0:
            return tp
    return None


def predict_next_pass():
    """Predicted absolute time of the next pass, or None. Returns (t_pred, method, match_dist)."""
    obs = S["obs"]
    n = len(obs)
    if n < 3:
        return None
    c = obs[n - 1]
    p = obs[n - 2]
    if c[0] != float(S["t"]):
        return None
    dtc = max(1.0, c[0] - p[0])
    vcx = (c[1] - p[1]) / dtc
    vcy = (c[2] - p[2]) / dtc
    vc = math.sqrt(vcx * vcx + vcy * vcy)
    # best match per earlier lap (grouped by the pass that followed it); average the good ones
    groups = {}
    if len(P["passes"]) > 0:
        lastp = P["passes"][len(P["passes"]) - 1]
        for i in range(1, n - 3):
            o = obs[i]
            if o[0] >= lastp:
                break
            q = obs[i - 1]
            dq = max(1.0, o[0] - q[0])
            vx = (o[1] - q[1]) / dq
            vy = (o[2] - q[2]) / dq
            if vx * vcx + vy * vcy <= 0.3 * vc * math.sqrt(vx * vx + vy * vy):
                continue
            d = dist2(o[1], o[2], c[1], c[2])
            tp = pass_after(o[0])
            if tp is None:
                continue
            key = str(round(tp, 3))
            if key not in groups or d < groups[key][0]:
                groups[key] = (d, i, tp)
    preds = []
    for key in groups:
        d, i, tp = groups[key]
        o = obs[i]
        frac_t = o[0]
        if i + 1 < n:
            o2 = obs[i + 1]
            sx = o2[1] - o[1]
            sy = o2[2] - o[2]
            ss = sx * sx + sy * sy
            if ss > 1e-9:
                fr = ((c[1] - o[1]) * sx + (c[2] - o[2]) * sy) / ss
                fr = max(-0.6, min(1.6, fr))
                frac_t = o[0] + fr * (o2[0] - o[0])
        if tp > frac_t:
            preds.append((d, c[0] + (tp - frac_t)))
    preds = sorted(preds)
    if len(preds) > 0 and preds[0][0] < 0.025:
        good = [pp[1] for pp in preds if pp[0] < 0.016]
        if len(good) == 0:
            good = [preds[0][1]]
        return (sum(good) / len(good), "phase" + str(len(good)), preds[0][0])
    # fallback: straight-line closest approach with current velocity
    if vc > 1e-4:
        rx = TX - c[1]
        ry = TY - c[2]
        tr = (rx * vcx + ry * vcy) / (vc * vc)
        if tr > 0:
            perp = abs(rx * vcy - ry * vcx) / vc
            if perp < R_PASS:
                return (c[0] + tr, "linear", perp)
    return None


# ---------------------------------------------------------------- motion with observation
def drive(joints, grip):
    ran = tick(joints, grip)
    observe_cube()
    return ran


def dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def press_due_now():
    if len(P["passes"]) != COUNT - 1:
        return len(P["passes"]) >= COUNT
    pr = predict_next_pass()
    if pr is None:
        return False
    return pr[0] - S["t"] <= JSTAR + 1.5


def settle(joints, goal, max_ticks, check_press=False):
    prev = ee_position()
    for k in range(max_ticks):
        if check_press and press_due_now():
            note("press due during settle; leaving settle early")
            break
        if not drive(joints, 0.0):
            break
        cur = ee_position()
        moved = dist3(cur, prev)
        prev = cur
        if dist3(cur, goal) < 0.004 and moved < 0.0008:
            break
    return ee_position()


# ================================================================ v02: geometric + motion scene identification
SCENE_PROMPTS = ["button", "push button", "white button", "target", "round target", "circular target",
                 "bullseye target", "cube", "small cube", "block"]


def kind_of(prompt):
    if "button" in prompt:
        return "button"
    if "target" in prompt:
        return "target"
    return "cube"


def scene_items(prompts):
    items = []
    for prompt in prompts:
        cands = candidates(CAM, prompt)
        for c in cands[:5]:
            sm = cloud_summary(c, CAM)
            if sm is None or sm["n"] < 8:
                continue
            exy = max(sm["ex"], sm["ey"])
            if exy < 0.012 or exy > 0.09:
                continue
            if sm["ztop"] > HOME_Z - 0.25:
                continue
            items.append({"kind": kind_of(prompt), "prompt": prompt, "score": cand_score(c), "sm": sm})
    return items


def cluster_items(items):
    clusters = []
    for it in items:
        sm = it["sm"]
        best = None
        for cl in clusters:
            d = dist2(sm["x"], sm["y"], cl["x"], cl["y"])
            if d < 0.035 and (best is None or d < best[0]):
                best = (d, cl)
        if best is None:
            clusters.append({"x": sm["x"], "y": sm["y"], "members": [it]})
        else:
            cl = best[1]
            cl["members"].append(it)
            m = len(cl["members"])
            cl["x"] = cl["x"] + (sm["x"] - cl["x"]) / m
            cl["y"] = cl["y"] + (sm["y"] - cl["y"]) / m
    return clusters


def cluster_stats(cl, table_z):
    zt = sorted([m["sm"]["ztop"] for m in cl["members"]])
    cl["ztop_med"] = zt[len(zt) // 2]
    cl["ztop_max"] = zt[len(zt) - 1]
    sc = {"button": 0.0, "target": 0.0, "cube": 0.0}
    for m in cl["members"]:
        if m["score"] > sc[m["kind"]]:
            sc[m["kind"]] = m["score"]
    cl["scores"] = sc
    cl["flat"] = cl["ztop_med"] - table_z < 0.009
    return cl


def cl_fmt(cl):
    return {"xy": [round(cl["x"], 4), round(cl["y"], 4)], "n": len(cl["members"]),
            "ztop_med": round(cl["ztop_med"], 4), "ztop_max": round(cl["ztop_max"], 4), "flat": cl["flat"],
            "scores": {k: round(v, 3) for k, v in cl["scores"].items()}}


def identify_scene():
    items0 = scene_items(SCENE_PROMPTS)
    if len(items0) == 0:
        raise ValueError("no scene candidates")
    zl = sorted([it["sm"]["zlow"] for it in items0])
    table_z = zl[len(zl) // 10]
    cls = cluster_items(items0)
    for cl in cls:
        cluster_stats(cl, table_z)
        note("cluster " + str(cl_fmt(cl)))
    # motion test: two ticks later, which clusters are still where they were?
    j_now = current_joints()
    for k in range(2):
        tick(j_now, 0.0)
    items1 = scene_items(["button", "target", "cube", "small cube", "push button", "round target"])
    static = []
    moving = []
    for cl in cls:
        stay = False
        for it in items1:
            sm = it["sm"]
            if abs(sm["ztop"] - cl["ztop_med"]) > 0.008:
                continue
            if dist2(sm["x"], sm["y"], cl["x"], cl["y"]) < 0.012:
                stay = True
                break
        if stay:
            static.append(cl)
        else:
            moving.append(cl)
    note("static: " + str([cl_fmt(c)["xy"] for c in static]) + " moving: " + str([cl_fmt(c)["xy"] for c in moving]))
    pool = static
    if len(pool) < 2:
        note("WARNING: motion test found fewer than 2 static clusters; using all clusters")
        pool = cls
    # target: the static object with the lowest top surface (a flat ring); target score breaks near-ties
    target = None
    for strict in [True, False]:
        for cl in pool:
            tsm = target_summary(cl)
            okshape = min(tsm["ex"], tsm["ey"]) >= 0.025 and max(tsm["ex"], tsm["ey"]) <= 0.09
            if strict and (len(cl["members"]) < 2 or not okshape):
                continue
            key = cl["ztop_med"] - 0.004 * cl["scores"]["target"]
            if target is None or key < target[0]:
                target = (key, cl)
        if target is not None:
            break
    target = target[1]
    tz = target["ztop_med"]
    # button: a static object clearly higher than the target ring, not the moving cube
    button = None
    for cl in pool:
        if cl is target:
            continue
        rise = cl["ztop_med"] - tz
        if rise < 0.008 or rise > 0.08:
            continue
        if dist2(cl["x"], cl["y"], target["x"], target["y"]) < 0.04:
            continue
        key = cl["scores"]["button"] + 0.01 * len(cl["members"]) - 0.5 * cl["scores"]["cube"]
        if button is None or key > button[0]:
            button = (key, cl)
    note("target cluster " + str(cl_fmt(target)) + " button cluster " + str(None if button is None else cl_fmt(button[1])))
    return {"table_z": table_z, "target": target,
            "button": None if button is None else button[1], "moving": moving, "items1": items1}


def button_summary(cl):
    # cap: the highest member near the cluster centre; press at its top-face centre
    best = None
    for m in cl["members"]:
        sm = m["sm"]
        if dist2(sm["topx"], sm["topy"], cl["x"], cl["y"]) > 0.035:
            continue
        if best is None or sm["ztop"] > best["ztop"]:
            best = sm
    if best is None:
        best = cl["members"][0]["sm"]
    return best


def target_summary(cl):
    # prefer the best-scoring flat member from a target prompt; otherwise the flattest member
    best = None
    for m in cl["members"]:
        sm = m["sm"]
        if sm["ez"] > 0.008:
            continue
        key = m["score"] + (1.0 if m["kind"] == "target" else 0.0)
        if best is None or key > best[0]:
            best = (key, sm)
    if best is None:
        for m in cl["members"]:
            sm = m["sm"]
            if best is None or -sm["ez"] > best[0]:
                best = (-sm["ez"], sm)
    return best[1]


# ================================================================== main
result = REPORT
COUNT = 2
BUTTON = None
TARGET = None
TABLE_Z = None
TX = 0.0
TY = 0.0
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
        note("conditioning video repr: " + str(video)[:600])
        try:
            note("conditioning video len: " + str(len(video)))
            fr0 = video[0]
            note("frame0 repr: " + str(fr0)[:400])
        except Exception as exc:
            note("video introspection failed: " + str(exc))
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
    QUAT = [float(v) for v in home_pose.quaternion_wxyz]
    P0 = [float(v) for v in home_pose.position]
    J0 = [float(v) for v in st0.joint_positions["primary"]]
    HOME_Z = P0[2]
    event("home_ee", [round(v, 4) for v in P0])

    # ---- scene identification by geometry (flat = target) and motion (static raised = button)
    scene = identify_scene()
    if scene["button"] is None:
        raise ValueError("button not found")
    if scene["target"] is None:
        raise ValueError("target not found; cannot count passes")
    bsm = button_summary(scene["button"])
    BUTTON = {"cx": bsm["topx"], "cy": bsm["topy"], "ztop": bsm["ztop"], "sm": bsm}
    event("button", fmt_sm(bsm))
    TARGET = target_summary(scene["target"])
    TABLE_Z = TARGET["z"]
    TX = TARGET["x"]
    TY = TARGET["y"]
    event("target", fmt_sm(TARGET))
    event("table_z", round(scene["table_z"], 4))
    cres = find_cube_initial(BUTTON, TABLE_Z, TARGET)
    if cres is None:
        cres = find_cube_initial(BUTTON, None, TARGET)
    if cres is None:
        raise ValueError("cube not found")
    S["cube_prompt"] = cres[0]
    S["obs"].append((float(S["t"]), cres[1]["topx"], cres[1]["topy"]))
    S["last_obs_t"] = S["t"]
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
    nwp = int(max(12, math.ceil(dist / 0.02)))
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
    j_high = ik_for(goal, QUAT, BASE, seed)
    if j_high is None:
        raise ValueError("IK failed at high hover")
    pos = settle(j_high, goal, 4)
    event("at_high", {"pos": [round(v, 4) for v in pos], "waypoints_ok": approach_ok, "of": nwp})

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
            if z > z_start:
                z = z_start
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

    # ---- free-air calibration of the press timing: the same descent profile one DROP higher
    seq = descent_joints(BX, BY, Z_HIGH, 0.0, j_high)
    z_virtual = Z_HIGH - (Z_HOVER - Z_TRIG)
    zprev = ee_position()[2]
    zs_cal = [zprev]
    kk = 0
    jstar_meas = None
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
    jdef = JSTAR
    if jstar_meas is not None and abs(jstar_meas - jdef) < 1.0:
        JSTAR = jstar_meas
    event("jstar", {"measured": jstar_meas, "used": JSTAR})
    pos = settle(j_hover, [BX, BY, Z_HOVER], 8, True)
    event("at_hover", {"pos": [round(v, 4) for v in pos], "passes_so_far": len(P["passes"])})

    # ---- wait for the moment the remaining time to the COUNT-th pass equals JSTAR
    started = False
    delta = 0.0
    guard = 0
    while not S["term"]:
        npass = len(P["passes"])
        if npass >= COUNT:
            note("WARNING: target pass count already reached " + str(npass) + " before pressing")
            break
        if npass == COUNT - 1:
            pr = predict_next_pass()
            if pr is not None:
                rem = pr[0] - S["t"]
                P["pred_log"].append([S["t"], round(rem, 2), pr[1], round(pr[2], 4)])
                if rem <= JSTAR + 0.5:
                    delta = max(-0.9, min(1.0, JSTAR - rem))
                    started = True
                    event("press_decision", {"t": S["t"], "rem": round(rem, 2), "method": pr[1],
                                             "match_mm": round(1000.0 * pr[2], 1), "delta": round(delta, 2),
                                             "jstar": round(JSTAR, 2), "passes": P["passes"]})
                    break
        if S["t"] > 1400:
            note("timeout")
            break
        drive(j_hover, 0.0)
        guard += 1

    # ---- the press
    if started and not S["term"]:
        hov = ee_position()
        seq = descent_joints(BX, BY, Z_HOVER, delta, j_hover)
        t_start = S["t"]
        zs_press = [hov[2]]
        trig_t = None
        zprev = hov[2]
        for item in seq:
            drive(item[1], 0.0)
            zc = ee_position()[2]
            zs_press.append(zc)
            if trig_t is None and zc <= Z_TRIG and zprev > Z_TRIG:
                trig_t = (S["t"] - 1) + (zprev - Z_TRIG) / max(1e-6, zprev - zc)
            zprev = zc
            if S["term"]:
                break
        j_bottom = seq[len(seq) - 1][1] if len(seq) > 0 else j_hover
        for k in range(10):
            if S["term"]:
                break
            if not drive(j_bottom, 0.0):
                break
            zc = ee_position()[2]
            zs_press.append(zc)
            if trig_t is None and zc <= Z_TRIG and zprev > Z_TRIG:
                trig_t = (S["t"] - 1) + (zprev - Z_TRIG) / max(1e-6, zprev - zc)
            zprev = zc
        event("press", {"t_start": t_start, "z": [round(v, 4) for v in zs_press],
                        "est_trigger_t": None if trig_t is None else round(trig_t, 2),
                        "passes": [round(v, 2) for v in P["passes"]]})
        if not S["term"]:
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
REPORT["n_obs"] = len(S["obs"])
REPORT["passes"] = [round(v, 2) for v in P["passes"]]
REPORT["pred_log"] = P["pred_log"][-30:]
REPORT["track"] = [[int(o[0]), round(o[1], 4), round(o[2], 4)] for o in S["obs"]]
result = REPORT
