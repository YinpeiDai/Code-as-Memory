import math
# v05: v04 + fallback prompts when the primary prompt finds nothing.
# v04: v03 + deeper cookie insertion (relative to handle grasp point).
# v03: own Cartesian executor (seeded IK per tick + step(), stop on EE-pose convergence) replacing
# move_to_pose, whose joint-space convergence check never passes under the OSC adapter and idles
# ~120 ticks per call. Task logic as v02.
report = {"log": []}

def log(*items):
    msg = " ".join(str(i) for i in items)
    report["log"].append(msg)

def q(values, frac):
    s = sorted(float(v) for v in values)
    return s[int((len(s) - 1) * frac)]

def summary(pts):
    return {
        "n": len(pts),
        "x": [round(q([a[0] for a in pts], f), 3) for f in (0.02, 0.5, 0.98)],
        "y": [round(q([a[1] for a in pts], f), 3) for f in (0.02, 0.5, 0.98)],
        "z": [round(q([a[2] for a in pts], f), 3) for f in (0.02, 0.5, 0.98)],
    }

def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)

def rotx(deg):
    h = math.radians(deg) / 2.0
    return (math.cos(h), math.sin(h), 0.0, 0.0)

def qdot(a, b):
    return sum(a[i] * b[i] for i in range(4))

def qangle(a, b):
    d = min(1.0, abs(qdot(a, b)))
    return 2.0 * math.acos(d)

def slerp(a, b, t):
    d = qdot(a, b)
    if d < 0.0:
        b = tuple(-v for v in b)
        d = -d
    if d > 0.9995:
        r = tuple(a[i] + t * (b[i] - a[i]) for i in range(4))
    else:
        th = math.acos(d)
        s0 = math.sin((1.0 - t) * th) / math.sin(th)
        s1 = math.sin(t * th) / math.sin(th)
        r = tuple(s0 * a[i] + s1 * b[i] for i in range(4))
    n = math.sqrt(sum(v * v for v in r))
    return tuple(v / n for v in r)

state0 = get_robot_state()
BASE = state0.base_frame
EMB = state0.embodiment
DOWN = (0.0, 1.0, 0.0, 0.0)                 # gripper approach -z, fingers close along y
SIDE = (0.5, -0.5, 0.5, 0.5)                # gripper approach +y, fingers close along x
report["language"] = get_task_context().language
GRIP = {"cmd": 1.0}

def now():
    return round(float(get_robot_state().timestamp_s), 2)

def ik_joints(res):
    try:
        return [float(v) for v in res.joint_positions]
    except Exception:
        pass
    try:
        return [float(v) for v in res.joint_positions["primary"]]
    except Exception:
        pass
    return [float(v) for v in res.solution]

def send(joints):
    return step(RobotAction(arms={"primary": ArmCommand("joint_position", list(joints),
                                                        gripper_position=GRIP["cmd"], embodiment=EMB)}))

def goto(name, pos, quat, lin=0.008, ang=0.04, tol=0.006, rtol=0.06, settle=30):
    st = get_robot_state()
    p0 = [float(v) for v in st.end_effector_poses["primary"].position]
    q0 = tuple(float(v) for v in st.end_effector_poses["primary"].quaternion_wxyz)
    seed = [float(v) for v in st.joint_positions["primary"]]
    pos = [float(v) for v in pos]
    dist = math.sqrt(sum((pos[i] - p0[i]) ** 2 for i in range(3)))
    angd = qangle(q0, quat)
    n = int(max(1, math.ceil(dist / lin), math.ceil(angd / ang)))
    fails = 0
    for k in range(1, n + 1):
        t = float(k) / n
        pk = tuple(p0[i] + t * (pos[i] - p0[i]) for i in range(3))
        qk = slerp(q0, quat, t)
        res = solve_ik(Pose(pk, qk, BASE), seed_joints=seed)
        if res.ok:
            seed = ik_joints(res)
        else:
            fails += 1
        send(seed)
    used = 0
    perr = 9.0
    rerr = 9.0
    for i in range(settle):
        e = get_robot_state().end_effector_poses["primary"]
        perr = math.sqrt(sum((pos[j] - float(e.position[j])) ** 2 for j in range(3)))
        rerr = qangle(tuple(float(v) for v in e.quaternion_wxyz), quat)
        if perr < tol and rerr < rtol:
            break
        send(seed)
        used += 1
    e = get_robot_state().end_effector_poses["primary"]
    log("GOTO", name, [round(v, 3) for v in pos], "n", n, "settle", used, "ikfail", fails,
        "perr", round(perr, 4), "rerr", round(rerr, 3),
        "ee", [round(float(v), 3) for v in e.position], "t", now())
    return perr

def hold(ticks):
    j = [float(v) for v in get_robot_state().joint_positions["primary"]]
    for i in range(ticks):
        send(j)

def grip_close(name):
    close_gripper()
    GRIP["cmd"] = 0.0
    log("CLOSE", name, round(float(get_robot_state().gripper_positions["primary"]), 3), "t", now())

def grip_open(name):
    open_gripper()
    GRIP["cmd"] = 1.0
    log("OPEN", name, round(float(get_robot_state().gripper_positions["primary"]), 3), "t", now())

def locate(prompt, cam, pick=None):
    seg = segment_text(cam, prompt)
    if not seg.ok or len(seg.segmentations) == 0:
        log("SEG fail", prompt, cam)
        return None
    cands = []
    for c in seg.segmentations[:5]:
        cands.append((round(float(c.score), 3), [round(float(v), 1) for v in c.box_xyxy]))
    log("SEG", prompt, cam, cands)
    chosen = seg.segmentations[0] if pick is None else pick(seg.segmentations)
    if chosen is None:
        return None
    pc = mask_to_point_cloud(chosen, cam, target_frame=BASE)
    pts = pc.points
    if len(pts) < 10:
        log("LOC few points", prompt, cam, len(pts))
        return None
    s = summary(pts)
    s["box"] = [float(v) for v in chosen.box_xyxy]
    log("LOC", prompt, cam, s)
    return s

def locate_any(prompts, cam, pick=None):
    for p in prompts:
        r = locate(p, cam, pick=pick)
        if r is not None:
            return r
    return None

def overlap_frac(b, other):
    x1, y1, x2, y2 = b
    cx1, cy1, cx2, cy2 = other
    ix = max(0.0, min(x2, cx2) - max(x1, cx1))
    iy = max(0.0, min(y2, cy2) - max(y1, cy1))
    return ix * iy / max(1.0, (x2 - x1) * (y2 - y1))

def main():
    # ---------------- perception at home ----------------
    cookies = locate_any(("box of cookies", "cookies box", "cookies"), "agentview")
    handle = locate_any(("microwave door handle", "handle"), "agentview")
    micro = locate_any(("microwave", "microwave oven"), "agentview")
    if cookies is None or handle is None or micro is None:
        raise ValueError("initial perception failed")
    cbox = cookies["box"]
    mbox = micro["box"]

    def bottle_pick(segs):
        for c in segs[:5]:
            b = [float(v) for v in c.box_xyxy]
            if overlap_frac(b, cbox) > 0.3 or overlap_frac(b, mbox) > 0.3:
                continue
            if (b[2] - b[0]) * (b[3] - b[1]) > 2000:
                continue
            return c
        return None

    sauce = locate_any(("bottle", "tomato sauce bottle", "ketchup bottle", "sauce"), "agentview", pick=bottle_pick)
    if sauce is None:
        raise ValueError("sauce not found")

    cookies_w = locate("box of cookies", "wrist")
    if cookies_w is not None and abs(cookies_w["x"][1] - cookies["x"][1]) < 0.06 and abs(cookies_w["y"][1] - cookies["y"][1]) < 0.06:
        cookie_xy = (cookies_w["x"][1], cookies_w["y"][1])
    else:
        cookie_xy = (cookies["x"][1], cookies["y"][1])
    cookie_top = cookies["z"][2]
    cookie_low = cookies["z"][0]
    log("COOKIE xy", cookie_xy, "top", cookie_top)

    # ---------------- grasp sauce ----------------
    sx, sy = sauce["x"][1], sauce["y"][1]
    s_top = sauce["z"][2]
    s_bottom = sauce["z"][0]
    grip_open("start")
    goto("sauce_pre", (sx, sy, s_top + 0.16), DOWN)
    ref = locate("bottle", "wrist")
    if ref is not None and abs(ref["x"][1] - sx) < 0.05 and abs(ref["y"][1] - sy) < 0.05:
        sx, sy = ref["x"][1], ref["y"][1]
    log("SAUCE xy", sx, sy, "top", s_top, "bottom", s_bottom)
    grasp_z = max(s_bottom + 0.02, s_top - 0.035)
    goto("sauce_pre2", (sx, sy, s_top + 0.07), DOWN)
    goto("sauce_grasp", (sx, sy, grasp_z), DOWN, lin=0.006, tol=0.005)
    grip_close("sauce")
    goto("sauce_lift", (sx, sy, s_top + 0.25), DOWN)

    # ---------------- pour twice ----------------
    pour_z = cookie_top + 0.22
    goto("pour_above", (cookie_xy[0], cookie_xy[1], pour_z), DOWN)
    tilt = qmul(rotx(45.0), DOWN)
    for k in range(2):
        goto("pour_tilt_%d" % k, (cookie_xy[0], cookie_xy[1], pour_z), tilt, ang=0.03, tol=0.01, rtol=0.05)
        hold(25)
        goto("pour_untilt_%d" % k, (cookie_xy[0], cookie_xy[1], pour_z), DOWN, ang=0.03, tol=0.01, rtol=0.05)
        hold(5)
    log("GRIP after pour", round(float(get_robot_state().gripper_positions["primary"]), 3))

    # ---------------- put sauce back ----------------
    goto("sauce_back_above", (sx, sy, s_top + 0.12), DOWN)
    goto("sauce_back_down", (sx, sy, grasp_z + 0.02), DOWN, lin=0.006, settle=15)
    grip_open("sauce")
    goto("sauce_back_up", (sx, sy, s_top + 0.12), DOWN)

    # ---------------- open microwave door ----------------
    hx, hy, hz = handle["x"][1], handle["y"][0], handle["z"][1]
    hinge = (micro["x"][0] + 0.02, hy + 0.03)
    radius = math.sqrt((hx - hinge[0]) ** 2 + (hy - hinge[1]) ** 2)
    phi0 = math.atan2(hy - hinge[1], hx - hinge[0])
    log("HANDLE", hx, hy, hz, "HINGE", hinge, "r", round(radius, 3), "phi0", round(math.degrees(phi0), 1))
    goto("rotate_side", (hx - 0.08, hy - 0.25, hz + 0.08), SIDE, ang=0.035, tol=0.01, rtol=0.06)
    goto("handle_pre", (hx, hy - 0.12, hz), SIDE)
    goto("handle_grasp", (hx, hy + 0.01, hz), SIDE, lin=0.006, tol=0.006, settle=20)
    grip_close("handle")
    nseg = 20
    for k in range(1, nseg + 1):
        phi = phi0 - math.radians(100.0) * k / nseg
        px = hinge[0] + radius * math.cos(phi)
        py = hinge[1] + radius * math.sin(phi)
        goto("door_arc_%d" % k, (px, py, hz), SIDE, lin=0.006, tol=0.015, settle=4)
    grip_open("door")
    cur = [float(v) for v in get_robot_state().end_effector_poses["primary"].position]
    goto("door_retreat", (cur[0] - 0.03, cur[1] - 0.10, cur[2]), SIDE, tol=0.015, settle=10)
    goto("door_up", (cur[0] - 0.03, cur[1] - 0.10, cur[2] + 0.12), SIDE, tol=0.015, settle=10)

    # ---------------- grasp cookies ----------------
    goto("cookie_transit", (cookie_xy[0] - 0.08, cookie_xy[1] + 0.12, cookie_top + 0.25), DOWN, ang=0.035, tol=0.015)
    goto("cookie_pre", (cookie_xy[0], cookie_xy[1], cookie_top + 0.15), DOWN)
    cw = locate("box of cookies", "wrist")
    cx, cy = cookie_xy
    if cw is not None and abs(cw["x"][1] - cx) < 0.05 and abs(cw["y"][1] - cy) < 0.05:
        cx, cy = cw["x"][1], cw["y"][1]
    c_grasp_z = max(cookie_low, cookie_top - 0.015)
    goto("cookie_pre2", (cx, cy, cookie_top + 0.06), DOWN)
    goto("cookie_grasp", (cx, cy, c_grasp_z), DOWN, lin=0.005, tol=0.005, settle=20)
    grip_close("cookie")
    goto("cookie_lift", (cx, cy, cookie_top + 0.28), DOWN)

    # ---------------- insert into microwave ----------------
    ix = hx - 0.05
    iz = micro["z"][2] - 0.05
    goto("insert_stage", (ix, hy - 0.40, iz + 0.10), DOWN, tol=0.015)
    goto("insert_rotate", (ix, hy - 0.40, iz + 0.10), SIDE, ang=0.035, tol=0.015, rtol=0.06)
    goto("insert_front", (ix, hy - 0.28, iz + 0.04), SIDE, tol=0.01)
    goto("insert_in", (ix, hy - 0.10, iz), SIDE, lin=0.006, tol=0.01, settle=10)
    goto("insert_deep", (ix, hy - 0.015, iz), SIDE, lin=0.004, tol=0.01, settle=20)
    log("GRIP final", round(float(get_robot_state().gripper_positions["primary"]), 3))
    hold(20)

try:
    main()
    report["completed"] = True
except Exception as exc:
    report["error"] = str(exc)
    log("EXC", exc)
log("END t", now())
result = report
