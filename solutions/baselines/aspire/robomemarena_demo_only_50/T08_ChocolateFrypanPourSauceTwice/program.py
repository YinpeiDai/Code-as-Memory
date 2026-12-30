# T08 ChocolateFrypanPourSauceTwice -- v00_initial
# Pick chocolate -> drop in frypan -> pick sauce bottle -> tilt over pan twice (finish tilted, as the demos do).
# All object positions/sizes come from runtime perception; only generic relative offsets are tuned.
import math

LOG = []
STATE = {"steps": 0, "terminated": False}
report = {}


def log(a, b=None, c=None, d=None, e=None, f=None, g=None, h=None, i=None, j=None):
    parts = [a, b, c, d, e, f, g, h, i, j]
    text = " ".join(str(p) for p in parts if p is not None)
    LOG.append(text)
    print(text)


# ---------------------------------------------------------------- small math helpers
def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 0:
        return 0.0
    idx = int((len(ordered) - 1) * fraction)
    return ordered[idx]


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def qnorm(q):
    n = math.sqrt(sum(float(c) * float(c) for c in q))
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    return tuple(float(c) / n for c in q)


def qaxis(axis, angle):
    n = math.sqrt(sum(c * c for c in axis))
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    s = math.sin(angle / 2.0)
    return (math.cos(angle / 2.0), axis[0] / n * s, axis[1] / n * s, axis[2] / n * s)


def qrotate(q, v):
    p = (0.0, v[0], v[1], v[2])
    qc = (q[0], -q[1], -q[2], -q[3])
    r = qmul(qmul(q, p), qc)
    return (r[1], r[2], r[3])


def level_orientation(q):
    """Rotate q minimally so that its tool z-axis points straight down (keeps yaw convention)."""
    q = qnorm(q)
    a = qrotate(q, (0.0, 0.0, 1.0))
    b = (0.0, 0.0, -1.0)
    cross = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    dot = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
    ang = math.acos(dot)
    if ang < 1e-6:
        return q
    if math.sqrt(sum(c * c for c in cross)) < 1e-9:
        return q
    return qnorm(qmul(qaxis(cross, ang), q))


# ---------------------------------------------------------------- robot helpers
def check_terminal(res):
    flag = False
    for name in ("terminated", "truncated", "done", "terminal"):
        try:
            if name == "terminated":
                val = res.terminated
            elif name == "truncated":
                val = res.truncated
            elif name == "done":
                val = res.done
            else:
                val = res.terminal
            if val:
                flag = True
        except Exception:
            pass
    if flag:
        STATE["terminated"] = True
    return flag


def note_result(tag, res):
    ok = False
    status = "?"
    steps = 0
    try:
        ok = bool(res.ok)
    except Exception:
        pass
    try:
        status = str(res.status)
    except Exception:
        pass
    try:
        steps = int(res.steps_executed)
    except Exception:
        pass
    STATE["steps"] = STATE["steps"] + steps
    err = ""
    if not ok:
        try:
            err = str(res.error)[:300]
        except Exception:
            err = ""
    term = check_terminal(res)
    log("[" + tag + "] ok=" + str(ok) + " status=" + status + " steps=" + str(steps)
        + " total=" + str(STATE["steps"]) + (" TERMINAL" if term else "") + (" err=" + err if err else ""))
    return ok, steps, err


def ee_pose():
    st = get_robot_state()
    return st.end_effector_poses["primary"]


def go(tag, position, quat, tol=0.015, max_steps=400, retries=1):
    """Move the end effector to a pose; re-issue on non-convergence. Returns ok."""
    if STATE["terminated"]:
        log("[" + tag + "] skipped: episode terminated")
        return False
    pose = Pose((float(position[0]), float(position[1]), float(position[2])), qnorm(quat), BASE)
    ok = False
    for attempt in range(retries + 1):
        try:
            res = move_to_pose(pose, tolerance=tol, max_steps=max_steps)
        except Exception as exc:
            log("[" + tag + "] exception " + str(exc)[:300])
            return False
        ok, steps, err = note_result(tag + "#" + str(attempt), res)
        if ok or STATE["terminated"]:
            break
        if "exceeds max_steps" in err:
            max_steps = max_steps * 2
        elif steps == 0:
            # IK / planning failure: nothing will change on a plain retry
            break
    return ok


def gripper(tag, close):
    if STATE["terminated"]:
        return False
    try:
        if close:
            res = close_gripper()
        else:
            res = open_gripper()
    except Exception as exc:
        log("[" + tag + "] exception " + str(exc)[:300])
        return False
    ok, steps, err = note_result(tag, res)
    return ok


def build_action(variant, joints, gpos, emb):
    if variant == 0:
        return RobotAction(arms={"primary": ArmCommand("joint_position", joints, gripper_position=gpos)})
    if variant == 1:
        return RobotAction(arms={"primary": ArmCommand("joint_position", joints, gripper_position=gpos)}, embodiment=emb)
    return RobotAction(arms={"primary": ArmCommand("joint_position", joints, gripper_position=gpos, embodiment=emb)})


def hold(tag, ticks, grip_closed, fallback_pose=None):
    """Advance time while holding the current joint configuration."""
    if STATE["terminated"]:
        return 0
    done = 0
    gpos = 0.0 if grip_closed else 1.0
    try:
        st = get_robot_state()
        joints = [float(j) for j in st.joint_positions["primary"]]
        emb = None
        try:
            emb = st.embodiment
        except Exception:
            emb = None
        action = None
        for variant in range(3):
            try:
                cand = build_action(variant, joints, gpos, emb)
                sres = step(cand)
            except Exception as exc:
                log("[" + tag + "] action variant " + str(variant) + " rejected: " + str(exc)[:200])
                continue
            sok = True
            try:
                sok = bool(sres.ok)
            except Exception:
                sok = True
            if sok:
                action = cand
                done = 1
                check_terminal(sres)
                break
            try:
                log("[" + tag + "] step variant " + str(variant) + " not ok: " + str(sres.error)[:200])
            except Exception:
                pass
        if action is not None:
            for tick in range(ticks - 1):
                if STATE["terminated"]:
                    log("[" + tag + "] TERMINAL during hold at tick " + str(done))
                    break
                try:
                    sres = step(action)
                except Exception as exc:
                    log("[" + tag + "] step exception " + str(exc)[:200])
                    break
                done = done + 1
                check_terminal(sres)
    except Exception as exc:
        log("[" + tag + "] hold setup exception " + str(exc)[:200])
    STATE["steps"] = STATE["steps"] + done
    if done == 0 and fallback_pose is not None and not STATE["terminated"]:
        # step() unusable: spend the time with small alternating moves around the held pose
        before = STATE["steps"]
        for rep in range(10):
            if STATE["terminated"] or STATE["steps"] - before >= ticks:
                break
            target = fallback_pose[rep % len(fallback_pose)]
            go(tag + "-fallback" + str(rep), target[0], target[1], tol=0.01, max_steps=200, retries=0)
        done = STATE["steps"] - before
    log("[" + tag + "] held " + str(done) + " ticks, total=" + str(STATE["steps"]))
    return done


# ---------------------------------------------------------------- perception helpers
def cloud_points(cloud):
    pts = []
    try:
        for p in cloud.points:
            pts.append((float(p[0]), float(p[1]), float(p[2])))
    except Exception:
        pass
    return pts


def summarize(pts, table_z):
    zs_all = [p[2] for p in pts]
    top_all = quantile(zs_all, 0.95)
    cut = table_z + 0.4 * (top_all - table_z)
    body = [p for p in pts if p[2] > cut]
    if len(body) < 10:
        body = pts
    xs = [p[0] for p in body]
    ys = [p[1] for p in body]
    zs = zs_all
    x_lo = quantile(xs, 0.05)
    x_hi = quantile(xs, 0.95)
    y_lo = quantile(ys, 0.05)
    y_hi = quantile(ys, 0.95)
    top = quantile(zs, 0.95)
    cx = 0.5 * (x_lo + x_hi)
    cy = 0.5 * (y_lo + y_hi)
    # top-face centroid: unbiased by the viewing direction for boxes and upright cylinders
    face = [p for p in pts if p[2] > top - 0.01]
    if len(face) >= 8:
        fx = sum(p[0] for p in face) / len(face)
        fy = sum(p[1] for p in face) / len(face)
        if abs(fx - cx) < 0.03 and abs(fy - cy) < 0.03:
            cx, cy = fx, fy
    return {
        "cx": cx,
        "cy": cy,
        "x_lo": x_lo, "x_hi": x_hi, "y_lo": y_lo, "y_hi": y_hi,
        "top": top,
        "low": quantile(zs, 0.05),
        "height": top - table_z,
        "span": max(x_hi - x_lo, y_hi - y_lo),
        "n": len(pts),
    }


def candidate_clouds(prompt):
    """All segment_text candidates for a prompt, projected to base-frame point lists."""
    out = []
    try:
        seg = segment_text(CAM, prompt)
    except Exception as exc:
        log("segment_text exception " + prompt + ": " + str(exc)[:200])
        return out
    try:
        ok = bool(seg.ok)
    except Exception:
        ok = False
    if not ok:
        return out
    cands = []
    try:
        cands = list(seg.segmentations)
    except Exception:
        cands = []
    for rank, cand in enumerate(cands[:6]):
        score = 0.0
        try:
            score = float(cand.score)
        except Exception:
            score = 0.0
        cloud = None
        try:
            cloud = mask_to_point_cloud(cand, CAM, target_frame=BASE)
        except Exception:
            try:
                cloud = mask_to_point_cloud(cand.mask, CAM, target_frame=BASE)
            except Exception as exc:
                log("mask_to_point_cloud failed " + prompt + ": " + str(exc)[:200])
                cloud = None
        if cloud is None:
            continue
        pts = cloud_points(cloud)
        if len(pts) >= 15:
            out.append({"prompt": prompt, "rank": rank, "score": score, "pts": pts})
    return out


def localize_top1(prompt):
    try:
        found = localize_object(prompt, camera_name=CAM, target_frame=BASE)
    except Exception as exc:
        log("localize exception " + prompt + ": " + str(exc)[:200])
        return None
    try:
        if not found.ok:
            return None
    except Exception:
        return None
    pts = cloud_points(found.point_cloud)
    if len(pts) < 15:
        return None
    return {"prompt": prompt, "rank": 0, "score": 0.0, "pts": pts}


def find_object(name, prompts, table_z, accept):
    """Try prompts in order; return the best candidate whose geometry passes accept()."""
    fallback = None
    for prompt in prompts:
        cands = candidate_clouds(prompt)
        if len(cands) == 0:
            single = localize_top1(prompt)
            if single is not None:
                cands = [single]
        best = None
        for cand in cands:
            info = summarize(cand["pts"], table_z)
            cand["info"] = info
            good = accept(info)
            log("  " + name + " cand '" + prompt + "' r" + str(cand["rank"]) + " s=" + str(round(cand["score"], 3))
                + " c=(" + str(round(info["cx"], 3)) + "," + str(round(info["cy"], 3)) + ") h="
                + str(round(info["height"], 3)) + " span=" + str(round(info["span"], 3)) + " n=" + str(info["n"])
                + (" OK" if good else ""))
            if good and (best is None or cand["score"] > best["score"]):
                best = cand
            if fallback is None:
                fallback = cand
        if best is not None:
            return best
    if fallback is not None:
        log("  " + name + ": no candidate passed geometry check, using first candidate")
    return fallback


def estimate_table_z():
    vals = []
    for prompt in ("table", "wooden table top"):
        found = localize_top1(prompt)
        if found is not None:
            zs = [p[2] for p in found["pts"]]
            vals.append(quantile(zs, 0.5))
            break
    if len(vals) > 0:
        return vals[0]
    return None


def circle3(a, b, c):
    """Circle through three xy points: (cx, cy, r) or None."""
    ax, ay = a[0], a[1]
    bx, by = b[0], b[1]
    cx, cy = c[0], c[1]
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return None
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    r = math.sqrt((ax - ux) ** 2 + (ay - uy) ** 2)
    return (ux, uy, r)


def pan_center(pts, table_z):
    """Pan body centre: RANSAC circle fit to the pan wall points (the handle is a line, an outlier)."""
    wall = [p for p in pts if p[2] > table_z + 0.006]
    if len(wall) < 30:
        wall = pts
    n = len(wall)
    stride = max(1, n // 300)
    sub = [wall[i] for i in range(0, n, stride)]
    m = len(sub)
    seed = [12345]

    def rnd(k):
        seed[0] = (seed[0] * 1103515245 + 12345) % 2147483648
        return seed[0] % k

    best = None
    best_score = -1
    for it in range(400):
        a = sub[rnd(m)]
        b = sub[rnd(m)]
        c = sub[rnd(m)]
        circ = circle3(a, b, c)
        if circ is None:
            continue
        if circ[2] < 0.04 or circ[2] > 0.16:
            continue
        score = 0
        for p in sub:
            dist = math.sqrt((p[0] - circ[0]) ** 2 + (p[1] - circ[1]) ** 2)
            if abs(dist - circ[2]) < 0.008:
                score += 1
        if score > best_score:
            best_score = score
            best = circ
    if best is None:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return quantile(xs, 0.5), quantile(ys, 0.5), 0.08
    # refine: least-squares (Kasa) fit on inliers
    cx, cy, r = best
    for it in range(3):
        inl = [p for p in sub if abs(math.sqrt((p[0] - cx) ** 2 + (p[1] - cy) ** 2) - r) < 0.01]
        if len(inl) < 10:
            break
        sxx = sxy = syy = sx = sy = 0.0
        bxv = byv = bv = 0.0
        for p in inl:
            x, y = p[0], p[1]
            zz = x * x + y * y
            sxx += x * x
            sxy += x * y
            syy += y * y
            sx += x
            sy += y
            bxv += x * zz
            byv += y * zz
            bv += zz
        k = float(len(inl))
        # solve [sxx sxy sx; sxy syy sy; sx sy k] [D E F]^T = -[bxv byv bv]^T  for x^2+y^2+Dx+Ey+F=0
        mat = [[sxx, sxy, sx, -bxv], [sxy, syy, sy, -byv], [sx, sy, k, -bv]]
        okm = True
        for col in range(3):
            piv = col
            for row in range(col + 1, 3):
                if abs(mat[row][col]) > abs(mat[piv][col]):
                    piv = row
            if abs(mat[piv][col]) < 1e-12:
                okm = False
                break
            tmp = mat[col]
            mat[col] = mat[piv]
            mat[piv] = tmp
            for row in range(3):
                if row != col:
                    fct = mat[row][col] / mat[col][col]
                    for cc in range(4):
                        mat[row][cc] -= fct * mat[col][cc]
        if not okm:
            break
        dd = mat[0][3] / mat[0][0]
        ee = mat[1][3] / mat[1][1]
        ff = mat[2][3] / mat[2][2]
        ncx = -dd / 2.0
        ncy = -ee / 2.0
        rr = ncx * ncx + ncy * ncy - ff
        if rr <= 0:
            break
        nr = math.sqrt(rr)
        if nr < 0.04 or nr > 0.16 or abs(ncx - cx) > 0.05 or abs(ncy - cy) > 0.05:
            break
        cx, cy, r = ncx, ncy, nr
    log("pan circle fit: inliers", best_score, "of", m, "centre", round(cx, 3), round(cy, 3), "r", round(r, 3))
    return cx, cy, r


def accept_pan(i):
    return i["span"] > 0.11 and i["height"] < 0.12


def accept_choc(i):
    return i["height"] < 0.06 and i["span"] < 0.13


def accept_bottle(i):
    return 0.045 < i["height"] < 0.16 and i["span"] < 0.12


def still_on_table(prompt, x, y, max_top):
    """Return info of a candidate that is still resting at (x, y), else None."""
    found = None
    for cand in candidate_clouds(prompt):
        info = summarize(cand["pts"], TABLE)
        if abs(info["cx"] - x) < 0.04 and abs(info["cy"] - y) < 0.04 and info["top"] < max_top:
            found = info
    return found


def pick(name, prompt, info, grasp_z, lift_z, max_top):
    """Top-down pick with one verified retry. Returns True if the object left the table."""
    x, y = info["cx"], info["cy"]
    top = info["top"]
    for attempt in range(2):
        go(name + "-pre", (x, y, top + 0.10), Q_DOWN, retries=0)
        go(name + "-grasp", (x, y, grasp_z), Q_DOWN, tol=0.01)
        gripper(name + "-close", True)
        go(name + "-lift", (x, y, lift_z), Q_DOWN)
        if STATE["terminated"]:
            return False
        still = still_on_table(prompt, x, y, max_top)
        if still is None:
            return True
        log(name + " still on table -> retry at", round(still["cx"], 3), round(still["cy"], 3), round(still["top"], 3))
        if attempt == 1 or STATE["steps"] > 1000:
            break
        gripper(name + "-reopen", False)
        grasp_z = max(TABLE + 0.005, grasp_z + (still["top"] - top) - 0.003)
        x, y, top = still["cx"], still["cy"], still["top"]
    return False


# ---------------------------------------------------------------- main program
CAM = "agentview"
BASE = get_robot_state().base_frame
try:
    report["task"] = get_task_context().language
except Exception:
    report["task"] = "?"
log("task:", report["task"], "base:", BASE)
try:
    log("controller:", str(cam_robomemarena.get_controller_metadata())[:1500])
except Exception as exc:
    log("controller metadata unavailable", str(exc)[:200])

home_pose = ee_pose()
Q_DOWN = level_orientation(home_pose.quaternion_wxyz)
log("home ee", [round(float(c), 3) for c in home_pose.position], "q", [round(float(c), 3) for c in home_pose.quaternion_wxyz],
    "q_down", [round(c, 3) for c in Q_DOWN])

phase = "perception"
try:
    # ---------------- perception, arm at home (clean view)
    table_guess = estimate_table_z()
    log("table z (table prompt):", table_guess)
    tz = table_guess if table_guess is not None else 0.0

    pan = find_object("pan", ("frying pan", "black frying pan", "pan", "skillet"), tz,
                      accept_pan)
    if pan is None:
        raise ValueError("pan not found")
    pan_low = quantile([p[2] for p in pan["pts"]], 0.05)
    if table_guess is None or abs(table_guess - pan_low) > 0.03:
        tz = pan_low
    choc = find_object("chocolate", ("chocolate pudding box", "chocolate box", "chocolate", "small brown box"), tz,
                       accept_choc)
    bottle = find_object("bottle", ("tomato sauce bottle", "ketchup bottle", "sauce bottle", "red and green can", "bottle"),
                         tz, accept_bottle)
    # table height: median of independent estimates (table mask, low quantiles of object clouds)
    estimates = [pan_low]
    if table_guess is not None:
        estimates.append(table_guess)
    for obj in (choc, bottle):
        if obj is not None:
            estimates.append(quantile([p[2] for p in obj["pts"]], 0.03))
    TABLE = quantile(estimates, 0.5) if len(estimates) % 2 == 1 else 0.5 * (
        sorted(estimates)[len(estimates) // 2 - 1] + sorted(estimates)[len(estimates) // 2])
    log("table estimates", [round(e, 3) for e in estimates], "->", round(TABLE, 3))
    report["table_z"] = TABLE
    if choc is not None:
        choc["info"] = summarize(choc["pts"], TABLE)
    if bottle is not None:
        bottle["info"] = summarize(bottle["pts"], TABLE)
    if choc is None:
        raise ValueError("chocolate not found")
    if bottle is None:
        raise ValueError("sauce bottle not found")

    PX, PY, PR = pan_center(pan["pts"], TABLE)
    pinfo = summarize(pan["pts"], TABLE)
    if abs(PX - pinfo["cx"]) > 0.10 or abs(PY - pinfo["cy"]) > 0.10:
        log("pan circle fit implausible, using cloud box centre")
        PX, PY = pinfo["cx"], pinfo["cy"]
    pan_top = quantile([p[2] for p in pan["pts"]], 0.97)
    ci = choc["info"]
    bi = bottle["info"]
    report["pan"] = [round(PX, 3), round(PY, 3), round(PR, 3), round(pan_top, 3)]
    report["choc"] = [round(ci["cx"], 3), round(ci["cy"], 3), round(ci["top"], 3)]
    report["bottle"] = [round(bi["cx"], 3), round(bi["cy"], 3), round(bi["top"], 3)]
    log("PAN", report["pan"], "CHOC", report["choc"], "BOTTLE", report["bottle"], "TABLE", round(TABLE, 3))

    # ---------------- 1. chocolate -> pan
    phase = "chocolate"
    gripper("open", False)
    TRANSIT = TABLE + 0.25
    choc_grasp_z = max(TABLE + 0.006, ci["top"] - 0.016)
    choc_ok = pick("choc", choc["prompt"], ci, choc_grasp_z, TRANSIT, TABLE + 0.05)
    report["choc_grasp_verified"] = choc_ok

    go("pan-above", (PX, PY, TRANSIT), Q_DOWN)
    go("pan-drop", (PX, PY, TABLE + 0.13), Q_DOWN)
    gripper("choc-release", False)
    hold("settle-choc", 10, False)
    go("pan-up", (PX, PY, TRANSIT), Q_DOWN, retries=0)

    # ---------------- 2. pick sauce bottle
    phase = "bottle"
    bottle_grasp_z = TABLE + 0.5 * (bi["top"] - TABLE)
    bottle_ok = pick("bottle", bottle["prompt"], bi, bottle_grasp_z, TABLE + 0.30, bi["top"] + 0.03)
    report["bottle_grasp_verified"] = bottle_ok

    # ---------------- 3. pour twice over the pan
    phase = "pour"
    POUR_Z = TABLE + 0.35
    pour_xy = (PX + 0.03, PY - 0.01)
    pour_pos = (pour_xy[0], pour_xy[1], POUR_Z)
    tilt_q = qnorm(qmul(qaxis((0.0, 1.0, 0.0), math.radians(-55.0)), Q_DOWN))
    tilt_more = qnorm(qmul(qaxis((0.0, 1.0, 0.0), math.radians(-60.0)), Q_DOWN))
    go("pour-above", pour_pos, Q_DOWN)
    pours = 0
    for k in range(2):
        if STATE["terminated"]:
            break
        tag = "pour" + str(k + 1)
        tilted = go(tag + "-tilt", pour_pos, tilt_q, tol=0.015)
        hold_q = tilt_q
        if not tilted and not STATE["terminated"]:
            alt_q = qnorm(qmul(qaxis((0.0, 1.0, 0.0), math.radians(-50.0)), Q_DOWN))
            tilted = go(tag + "-tilt-alt", (pour_pos[0], pour_pos[1], POUR_Z + 0.03), alt_q, tol=0.02)
            hold_q = alt_q
        pours += 1
        if k == 0:
            # first pour: comparable in length to the demonstrations' first pour
            hold(tag + "-hold", 40, True, [(pour_pos, tilt_more), (pour_pos, hold_q)])
            if STATE["terminated"]:
                break
            go(tag + "-upright", pour_pos, Q_DOWN, retries=0)
            hold(tag + "-rest", 25, True)
        else:
            # second pour: the demonstrations end (task success) while still tilted; keep pouring
            # until the episode terminates or a generous hold has elapsed, and finish tilted.
            budget = max(0, min(200, 2450 - STATE["steps"]))
            hold(tag + "-hold", budget, True, [(pour_pos, tilt_more), (pour_pos, hold_q)])
    report["pours"] = pours

    phase = "done"
except Exception as exc:
    log("program stopped in phase", phase, ":", str(exc)[:400])
    report["exception"] = str(exc)[:400]

report["phase"] = phase
report["terminated_seen"] = STATE["terminated"]
report["steps_counted"] = STATE["steps"]
report["log_tail"] = LOG[-60:]
result = report
