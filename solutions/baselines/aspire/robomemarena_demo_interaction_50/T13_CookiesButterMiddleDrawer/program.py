import math

LOG = []

def log(*parts):
    LOG.append(" ".join(str(p) for p in parts))

# ---------------- generic helpers ----------------
def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]

def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)

def qaxis(axis, angle):
    n = math.sqrt(sum(c * c for c in axis))
    s = math.sin(angle / 2.0)
    return (math.cos(angle / 2.0), axis[0] / n * s, axis[1] / n * s, axis[2] / n * s)

def qrot(q, v):
    w, x, y, z = q
    r = qmul(qmul(q, (0.0, v[0], v[1], v[2])), (w, -x, -y, -z))
    return (r[1], r[2], r[3])

def fmt(v):
    return [round(float(c), 3) for c in v]

def cloud_stats(points):
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    zs = [float(p[2]) for p in points]
    return {
        "n": len(points),
        "med": (quantile(xs, 0.5), quantile(ys, 0.5), quantile(zs, 0.5)),
        "lo": (quantile(xs, 0.05), quantile(ys, 0.05), quantile(zs, 0.05)),
        "hi": (quantile(xs, 0.95), quantile(ys, 0.95), quantile(zs, 0.95)),
    }

def rgb_to_hsv(r, g, b):
    mx = max(r, g, b)
    mn = min(r, g, b)
    v = mx
    if mx <= 0:
        return 0.0, 0.0, 0.0
    s = (mx - mn) / mx
    if mx == mn:
        return 0.0, s, v
    if mx == r:
        h = ((g - b) / (mx - mn)) % 6.0
    elif mx == g:
        h = (b - r) / (mx - mn) + 2.0
    else:
        h = (r - g) / (mx - mn) + 4.0
    return h / 6.0, s, v

def color_features(colors):
    n = 0
    yellow = 0
    red = 0
    dark = 0
    for c in colors:
        r = float(c[0])
        g = float(c[1])
        b = float(c[2])
        if max(r, g, b) > 1.5:
            r = r / 255.0
            g = g / 255.0
            b = b / 255.0
        h, s, v = rgb_to_hsv(r, g, b)
        n += 1
        if 0.09 <= h <= 0.19 and s > 0.45 and v > 0.55:
            yellow += 1
        if (h < 0.06 or h > 0.94) and s > 0.5 and v > 0.3:
            red += 1
        if v < 0.25:
            dark += 1
    if n == 0:
        return {"yellow": 0.0, "red": 0.0, "dark": 0.0}
    return {"yellow": yellow / n, "red": red / n, "dark": dark / n}

report = {}
ctx = get_task_context()
report["language"] = ctx.language

state0 = get_robot_state()
base = state0.base_frame
home_q = tuple(float(c) for c in state0.end_effector_poses["primary"].quaternion_wxyz)
home_joints = [float(j) for j in state0.joint_positions["primary"]]
log("home ee", fmt(state0.end_effector_poses["primary"].position), fmt(home_q))

PLANNED = MotionStrategy(trajectory_planner="curobo")

def err_text(res):
    try:
        return str(res.error)[:300]
    except Exception:
        return ""

GRIP = [1.0]

def quat_angle(a, b):
    dot = abs(sum(a[k] * b[k] for k in range(4)))
    dot = min(1.0, dot)
    return 2.0 * math.acos(dot)

EMB = state0.embodiment

def make_action(target):
    cmd = ArmCommand("joint_position", target, gripper_position=GRIP[0], embodiment=EMB)
    return RobotAction(arms={"primary": cmd})

STEPS = [0]

def hold_until(target, pos, q, label, tol, rot_tol, max_ticks):
    perr = 9.0
    rerr = 9.0
    hist = []
    ticks = 0
    for t in range(max_ticks):
        ee = get_robot_state().end_effector_poses["primary"]
        p = ee.position
        perr = math.sqrt(sum((float(p[k]) - float(pos[k])) ** 2 for k in range(3)))
        rerr = quat_angle(tuple(float(c) for c in ee.quaternion_wxyz), tuple(q))
        if perr < tol and rerr < rot_tol:
            break
        hist.append(perr + 0.1 * rerr)
        if len(hist) > 10 and hist[-10] - hist[-1] < 0.0005:
            break
        r = step(make_action(target))
        ticks += 1
        STEPS[0] += 1
        if not r.ok:
            log("HOLD", label, "step rejected", err_text(r))
            break
        if r.terminated or r.truncated:
            raise ValueError("episode ended")
    return perr, rerr, ticks

def servo(pos, q, label, tol=0.006, rot_tol=0.06, max_ticks=40, quiet=False):
    pose = Pose(tuple(float(c) for c in pos), tuple(q), base)
    plan = plan_motion(pose)
    if not plan.ok:
        ik = solve_ik(pose, seed_joints=home_joints)
        log("   plan failed", label, err_text(plan), "home-seeded ik", ik.ok)
        if not ik.ok:
            return False
        plan = plan_motion([float(j) for j in ik.joint_positions])
        if not plan.ok:
            log("   joint plan failed", label, err_text(plan))
            return False
    wps = plan.trajectory.joint_positions
    n = len(wps)
    for k in range(1, n):
        r = step(make_action([float(j) for j in wps[k]]))
        STEPS[0] += 1
        if not r.ok:
            log("SERVO", label, "step rejected", err_text(r))
            return False
        if r.terminated or r.truncated:
            raise ValueError("episode ended")
    final = [float(j) for j in wps[n - 1]]
    perr, rerr, ticks = hold_until(final, pos, q, label, tol, rot_tol, max_ticks)
    if not quiet:
        log("SERVO", label, "wps", n, "hold", ticks, "perr", round(perr, 4), "rerr", round(rerr, 3), "total", STEPS[0])
    return perr < max(tol * 3, 0.02)

def goto(pos, q, label, planned=False, tol=0.006, steps=40):
    return servo(pos, q, label, tol=tol, max_ticks=min(steps, 40))

def linear(start, end, q, label, seg=0.03, tol=0.006, seg_ticks=12):
    dist = math.sqrt(sum((end[k] - start[k]) ** 2 for k in range(3)))
    n = max(1, int(math.ceil(dist / seg)))
    for i in range(1, n):
        f = float(i) / n
        wp = tuple(start[k] + (end[k] - start[k]) * f for k in range(3))
        servo(wp, q, label + " wp%d" % i, tol=0.012, max_ticks=2, quiet=True)
    return servo(end, q, label, tol=tol, max_ticks=40)

def set_grip(open_it):
    if open_it:
        r = open_gripper()
        GRIP[0] = 1.0
    else:
        r = close_gripper()
        GRIP[0] = 0.0
    try:
        STEPS[0] += int(r.steps_executed)
    except Exception:
        pass
    return r

def candidates(camera, prompt, limit=6, want_colors=False):
    found = segment_text(camera, prompt)
    out = []
    if not found.ok:
        log("SEG", camera, prompt, "not ok")
        return out
    for cand in found.segmentations[:limit]:
        pts = []
        cols = []
        try:
            cloud = mask_to_point_cloud(cand, camera, target_frame=base)
            pts = cloud.points
            if want_colors:
                try:
                    cols = cloud.colors
                except Exception as exc:
                    log("   colors unavailable", exc)
        except Exception as exc:
            log("   cloud failed", exc)
        entry = {"cand": cand, "pts": pts, "score": float(cand.score), "cols": cols}
        if len(pts) > 0:
            entry["stats"] = cloud_stats(pts)
        else:
            entry["stats"] = {"n": 0}
        if want_colors and len(cols) > 0:
            entry["color"] = color_features(cols)
        out.append(entry)
        st = entry["stats"]
        log("SEG", camera, prompt, round(entry["score"], 3), "box", fmt(cand.box_xyxy), "n", st["n"],
            "med", fmt(st["med"]) if st["n"] else "-", "hi_z", round(st["hi"][2], 3) if st["n"] else "-",
            "color", entry.get("color", "-"))
    return out

def min_area_rect(points):
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    best = None
    for deg in range(0, 90):
        a = math.radians(deg)
        ca = math.cos(a)
        sa = math.sin(a)
        us = [xs[i] * ca + ys[i] * sa for i in range(len(xs))]
        vs = [-xs[i] * sa + ys[i] * ca for i in range(len(xs))]
        u0 = quantile(us, 0.02)
        u1 = quantile(us, 0.98)
        v0 = quantile(vs, 0.02)
        v1 = quantile(vs, 0.98)
        area = (u1 - u0) * (v1 - v0)
        if best is None or area < best[0]:
            best = (area, a, (u0 + u1) / 2.0, (v0 + v1) / 2.0, (u1 - u0) / 2.0, (v1 - v0) / 2.0)
    return best

def open_drawer_once(hp, d, q_side, pull):
    pull_end = (hp[0] + d[0] * 0.01 - d[0] * pull, hp[1] + d[1] * 0.01 - d[1] * pull, hp[2])
    set_grip(True)
    pre = (hp[0] - d[0] * 0.12, hp[1] - d[1] * 0.12, hp[2])
    goto(pre, q_side, "handle pre", steps=200)
    grasp_p = (hp[0] + d[0] * 0.01, hp[1] + d[1] * 0.01, hp[2])
    linear(pre, grasp_p, q_side, "handle grasp", seg=0.03)
    cg = set_grip(False)
    g_closed = float(get_robot_state().gripper_positions["primary"])
    log("close handle", cg.ok, cg.status, round(g_closed, 3))
    if g_closed >= 0.1:
        linear(grasp_p, pull_end, q_side, "pull", seg=0.02, tol=0.01, seg_ticks=8)
    pulled = tuple(float(c) for c in get_robot_state().end_effector_poses["primary"].position)
    log("PULLED to", fmt(pulled))
    set_grip(True)
    back = (pulled[0] - d[0] * 0.07, pulled[1] - d[1] * 0.07, pulled[2])
    goto(back, q_side, "back off", tol=0.015, steps=60)
    goto((back[0], back[1], back[2] + 0.15), q_side, "lift off handle", tol=0.02, steps=80)
    return pulled

def drawer_displacement(hp, d):
    found = [c for c in candidates("agentview", "drawer handle", 6) if c["score"] > 0.4 and c["stats"]["n"] >= 5]
    if not found:
        return None, None
    best = min(found, key=lambda c: abs(c["stats"]["med"][2] - hp[2]))
    m = best["stats"]["med"]
    disp = -((m[0] - hp[0]) * d[0] + (m[1] - hp[1]) * d[1])
    return disp, m

# ================= stage 1: open the middle drawer =================
cab = candidates("agentview", "wooden cabinet", 1)
handles = [c for c in candidates("agentview", "drawer handle", 6) if c["score"] > 0.4 and c["stats"]["n"] >= 5]
handles = sorted(handles, key=lambda c: c["stats"]["med"][2])
uniq = []
for c in handles:
    if not uniq or abs(c["stats"]["med"][2] - uniq[-1]["stats"]["med"][2]) > 0.03:
        uniq.append(c)
log("handle z levels", [round(u["stats"]["med"][2], 3) for u in uniq])
drawer_ok = False
pulled = None
approach = None
if uniq and cab and cab[0]["stats"]["n"] > 50:
    handle = uniq[len(uniq) // 2]
    hp = handle["stats"]["med"]
    area, ang, uc, vc, ha, hb = min_area_rect(cab[0]["pts"])
    ax1 = (math.cos(ang), math.sin(ang))
    ax2 = (-math.sin(ang), math.cos(ang))
    hu = hp[0] * ax1[0] + hp[1] * ax1[1] - uc
    hv = hp[0] * ax2[0] + hp[1] * ax2[1] - vc
    log("cab rect deg", round(math.degrees(ang), 1), "half", round(ha, 3), round(hb, 3), "handle rel", round(hu, 3), round(hv, 3))
    if abs(hu) / max(ha, 1e-3) > abs(hv) / max(hb, 1e-3):
        sgn = 1.0 if hu > 0 else -1.0
        d = (-sgn * ax1[0], -sgn * ax1[1])
        depth = 2.0 * ha
    else:
        sgn = 1.0 if hv > 0 else -1.0
        d = (-sgn * ax2[0], -sgn * ax2[1])
        depth = 2.0 * hb
    PULL = min(0.30, max(0.10, depth))
    CAB_TOP = cab[0]["stats"]["hi"][2]
    log("cabinet depth along pull", round(depth, 3), "pull", round(PULL, 3), "cabinet top", round(CAB_TOP, 3))
    report["pull"] = round(PULL, 3)
    approach = (d[0], d[1], 0.0)
    log("HANDLE", fmt(hp), "approach", fmt(approach))
    q0 = qmul(home_q, qaxis((1, 0, 0), math.pi / 2))
    z0 = qrot(q0, (0, 0, 1))
    q_side = qmul(qaxis((0, 0, 1), math.atan2(d[1], d[0]) - math.atan2(z0[1], z0[0])), q0)
    HP0 = hp
    pulled = open_drawer_once(hp, d, q_side, pull=PULL)
    drawer_ok = True
report["drawer_ok"] = drawer_ok

# ================= stage 2: identify cookies and butter =================
small = []
for c in candidates("agentview", "box", 8):
    st = c["stats"]
    if st["n"] < 10:
        continue
    span = max(st["hi"][0] - st["lo"][0], st["hi"][1] - st["lo"][1])
    away = True
    if cab and cab[0]["stats"]["n"] > 0:
        cm = cab[0]["stats"]
        away = not (cm["lo"][0] - 0.05 < st["med"][0] < cm["hi"][0] + 0.05 and cm["lo"][1] - 0.05 < st["med"][1] < cm["hi"][1] + 0.05)
    if span < 0.2 and away:
        small.append(c)
log("small objects", [fmt(c["stats"]["med"]) for c in small])

objects = []
if small:
    xs = [c["stats"]["med"][0] for c in small]
    ys = [c["stats"]["med"][1] for c in small]
    cx = (min(xs) + max(xs)) / 2.0
    cy = (min(ys) + max(ys)) / 2.0
    table_z = min(c["stats"]["lo"][2] for c in small)
    for h in (0.30,):
        goto((cx - 0.04, cy, table_z + h), home_q, "overview %.2f" % h, tol=0.01, steps=200)
        boxes = candidates("wrist", "box", 8, want_colors=True)
        cook = candidates("wrist", "box of cookies", 4)
        for b in boxes:
            st = b["stats"]
            if st["n"] < 15 or st["hi"][2] > table_z + 0.15:
                continue
            cs = 0.0
            for k in cook:
                if k["stats"]["n"] > 0 and math.hypot(k["stats"]["med"][0] - st["med"][0], k["stats"]["med"][1] - st["med"][1]) < 0.03:
                    cs = max(cs, k["score"])
            merged = False
            for o in objects:
                if math.hypot(o["med"][0] - st["med"][0], o["med"][1] - st["med"][1]) < 0.04:
                    merged = True
                    o["cookie"] = max(o["cookie"], cs)
                    if h < o["h"]:
                        o["pts"] = b["pts"]
                        o["med"] = st["med"]
                        o["color"] = b.get("color", o["color"])
                        o["h"] = h
            if not merged:
                objects.append({"med": st["med"], "pts": b["pts"], "cookie": cs, "color": b.get("color", {"yellow": 0.0, "red": 0.0, "dark": 0.0}), "h": h})
if drawer_ok:
    disp, newh = drawer_displacement(HP0, approach)
    log("DRAWER CHECK displacement", disp, "handle now", fmt(newh) if newh else None)
    report["drawer_disp"] = round(disp, 3) if disp is not None else None
    if disp is not None and disp < 0.08:
        report["drawer_retry"] = 1
        pulled = open_drawer_once(newh, approach, q_side, pull=max(0.05, PULL - disp))
        disp2, newh2 = drawer_displacement(HP0, approach)
        log("DRAWER RECHECK displacement", disp2)
        if newh2 is not None:
            pulled = (newh2[0], newh2[1], pulled[2])

for o in objects:
    log("OBJECT", fmt(o["med"]), "cookie", round(o["cookie"], 3), "color", o["color"])

cookie_order = sorted(objects, key=lambda o: -o["cookie"])
report["candidate_count"] = len(objects)

# ================= stage 3: pick and drop =================
def footprint_major(points):
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs) / len(xs)
    syy = sum((y - my) ** 2 for y in ys) / len(ys)
    sxy = sum((xs[i] - mx) * (ys[i] - my) for i in range(len(xs))) / len(xs)
    return 0.5 * math.atan2(2 * sxy, sxx - syy)

def grasp_from_points(pts):
    zs = [float(p[2]) for p in pts]
    top = quantile(zs, 0.95)
    core = [p for p in pts if float(p[2]) > top - 0.015]
    if len(core) < 8:
        core = pts
    cx = quantile([p[0] for p in core], 0.5)
    cy = quantile([p[1] for p in core], 0.5)
    major = footprint_major(core)
    fy = qrot(home_q, (0, 1, 0))
    dyaw = major + math.pi / 2 - math.atan2(fy[1], fy[0])
    while dyaw > math.pi / 2:
        dyaw -= math.pi
    while dyaw < -math.pi / 2:
        dyaw += math.pi
    return cx, cy, top, dyaw

def closeup(cx, cy, top, prompt, want_colors):
    best = None
    for c in candidates("wrist", prompt, 6, want_colors=want_colors):
        st = c["stats"]
        if st["n"] < 20 or st["hi"][2] > top + 0.05:
            continue
        dist = math.hypot(st["med"][0] - cx, st["med"][1] - cy)
        key = c["score"]
        if dist < 0.05 and (best is None or key > best[0]):
            best = (key, c)
    return best

FALLBACK = []

def approach_object(label, obj, prompt, accept):
    cx, cy, top, dyaw = grasp_from_points(obj["pts"])
    q_down = qmul(qaxis((0, 0, 1), dyaw), home_q)
    log("APPROACH", label, fmt((cx, cy, top)), "dyaw", round(math.degrees(dyaw), 1))
    goto((cx, cy, top + 0.15), q_down, label + " pre", tol=0.01, steps=200)
    best = closeup(cx, cy, top, prompt, True)
    if best is None:
        log("closeup found nothing for", label)
        return None
    c = best[1]
    ok = accept(c)
    log("CLOSEUP", label, "score", round(c["score"], 3), "color", c.get("color", "-"), "accept", ok)
    FALLBACK.append(c)
    if not ok:
        return None
    return c

def pick_and_drop(label, cand, drop_point, table_z):
    held = False
    for attempt in range(2):
        cx, cy, top, dyaw = grasp_from_points(cand["pts"])
        q_down = qmul(qaxis((0, 0, 1), dyaw), home_q)
        log("PICK", label, "attempt", attempt, fmt((cx, cy, top)), "dyaw", round(math.degrees(dyaw), 1))
        set_grip(True)
        above = (cx, cy, top + 0.10)
        goto(above, q_down, label + " pre2", tol=0.01, steps=100)
        height = top - table_z
        gz = top - min(0.02, max(0.008, height * 0.5))
        linear(above, (cx, cy, gz), q_down, label + " grasp", seg=0.03)
        cg = set_grip(False)
        lift = (cx, cy, top + 0.12)
        linear((cx, cy, gz), lift, q_down, label + " lift", seg=0.04, tol=0.015)
        g = float(get_robot_state().gripper_positions["primary"])
        log("after lift gripper", label, round(g, 3))
        if g >= 0.1:
            held = True
            break
        report[label + "_regrasp"] = attempt + 1
        set_grip(True)
        goto((cx, cy, top + 0.15), home_q, label + " re-look", tol=0.01, steps=60)
        best = closeup(cx, cy, top, "box", False)
        if best is None:
            log("re-look found nothing", label)
            break
        cand = best[1]
    if not held:
        return False
    hover = (drop_point[0], drop_point[1], max(lift[2], drop_point[2] + 0.03))
    here = tuple(float(c) for c in get_robot_state().end_effector_poses["primary"].position)
    linear(here, hover, q_down, label + " hover", seg=0.05, tol=0.015, seg_ticks=8)
    goto(drop_point, q_down, label + " drop", tol=0.01, steps=80)
    set_grip(True)
    goto((drop_point[0], drop_point[1], drop_point[2] + 0.06), q_down, label + " retreat", tol=0.02, steps=40)
    return True

if drawer_ok and objects:
    d = approach
    lateral = (0.0, 0.0)
    drop_z = CAB_TOP + 0.03
    opening = -((pulled[0] - HP0[0]) * d[0] + (pulled[1] - HP0[1]) * d[1])
    opening = min(PULL, max(0.08, opening))
    report["opening"] = round(opening, 3)
    drop1 = (pulled[0] + d[0] * 0.5 * opening, pulled[1] + d[1] * 0.5 * opening, drop_z)
    drop2 = (pulled[0] + d[0] * 0.9 * opening, pulled[1] + d[1] * 0.9 * opening, drop_z)
    log("DROP POINTS", fmt(drop1), fmt(drop2))
    table_z = min(c["stats"]["lo"][2] for c in small)
    set_grip(True)
    chosen = None
    while FALLBACK:
        FALLBACK.pop()
    for o in cookie_order[:3]:
        c = approach_object("cookies", o, "box of cookies", lambda c: c["score"] >= 0.7)
        if c is not None:
            chosen = (o, c)
            break
    if chosen is None and FALLBACK and cookie_order:
        log("cookies: no close-up accepted, using best overview candidate")
        chosen = (cookie_order[0], FALLBACK[0])
        cx0, cy0, top0, dy0 = grasp_from_points(FALLBACK[0]["pts"])
        goto((cx0, cy0, top0 + 0.15), home_q, "cookies fallback pre", tol=0.01, steps=200)
    if chosen is not None:
        try:
            report["first_pick"] = pick_and_drop("cookies", chosen[1], drop1, table_z)
        except Exception as exc:
            log("first pick failed", exc)
    rest = [o for o in objects if chosen is None or o is not chosen[0]]
    butter_order = sorted(rest, key=lambda o: (-round(o["color"]["yellow"], 3), o["color"]["dark"]))
    chosen2 = None
    while FALLBACK:
        FALLBACK.pop()
    for o in butter_order[:3]:
        c = approach_object("butter", o, "box", lambda c: c.get("color", {"yellow": 0.0})["yellow"] >= 0.02)
        if c is not None:
            chosen2 = (o, c)
            break
    if chosen2 is None and FALLBACK and butter_order:
        log("butter: no close-up accepted, using best overview candidate")
        chosen2 = (butter_order[0], FALLBACK[0])
        cx0, cy0, top0, dy0 = grasp_from_points(FALLBACK[0]["pts"])
        goto((cx0, cy0, top0 + 0.15), home_q, "butter fallback pre", tol=0.01, steps=200)
    if chosen2 is not None:
        try:
            report["second_pick"] = pick_and_drop("butter", chosen2[1], drop2, table_z)
        except Exception as exc:
            log("second pick failed", exc)

report["servo_steps"] = STEPS[0]
report["log"] = LOG
result = report
