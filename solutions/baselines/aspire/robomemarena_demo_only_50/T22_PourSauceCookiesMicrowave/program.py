# T22_PourSauceCookiesMicrowave -- v04_cookie_grasp_depth
# Pour tomato sauce over the cookies twice (tilt the held can above the cookies),
# set the can back down, open the microwave door by pulling its handle on an arc,
# then pick the cookie box and push it into the microwave.
#
# All object positions come from agentview RGB-D perception at runtime.  The only
# constants are generic relative offsets (grasp depth below a perceived top, approach
# stand-offs, tilt angle, arc sweep) tuned from the demonstrations' relative geometry.
import math

LOG = []
REPORT = {"stage": "start"}
STEPS = {"n": 0}
STEP_BUDGET = 2450


def log(*parts):
    text = " ".join(str(p) for p in parts)
    LOG.append(text)
    print(text)


# ---------------------------------------------------------------- math helpers
def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    k = int(round((len(ordered) - 1) * fraction))
    return ordered[max(0, min(len(ordered) - 1, k))]


def qnorm(q):
    n = math.sqrt(sum(c * c for c in q))
    return tuple(c / n for c in q)


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def qslerp(a, b, t):
    dot = sum(x * y for x, y in zip(a, b))
    if dot < 0.0:
        b = tuple(-c for c in b)
        dot = -dot
    if dot > 0.9995:
        return qnorm(tuple(x + t * (y - x) for x, y in zip(a, b)))
    th = math.acos(max(-1.0, min(1.0, dot)))
    s = math.sin(th)
    wa = math.sin((1.0 - t) * th) / s
    wb = math.sin(t * th) / s
    return qnorm(tuple(wa * x + wb * y for x, y in zip(a, b)))


def qangle(a, b):
    dot = abs(sum(x * y for x, y in zip(qnorm(a), qnorm(b))))
    return 2.0 * math.acos(max(-1.0, min(1.0, dot)))


def rot_x(angle):
    return (math.cos(angle / 2.0), math.sin(angle / 2.0), 0.0, 0.0)


# Gripper pointing straight down (fingers close along base y).
Q_DOWN = rot_x(math.pi)
# Gripper pointing along +y (towards the microwave front), fingers close along x.
Q_SIDE = qnorm((0.5, -0.5, 0.5, 0.5))
TILT_RAD = 0.82  # ~47 deg tilt about base x while above the cookies


def lerp(a, b, t):
    return tuple(x + t * (y - x) for x, y in zip(a, b))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


# ---------------------------------------------------------------- robot helpers
BASE = get_robot_state().base_frame


def ee_pose():
    st = get_robot_state()
    p = st.end_effector_poses["primary"]
    return tuple(float(v) for v in p.position), tuple(float(v) for v in p.quaternion_wxyz)


def res_steps(res):
    try:
        return int(res.steps_executed)
    except Exception:
        return 0


def res_done(res):
    try:
        if bool(res.terminated):
            return True
    except Exception:
        pass
    try:
        if bool(res.done):
            return True
    except Exception:
        pass
    return False


def finished(label):
    return ValueError("FINISHED:" + str(label))


def is_finished(exc):
    return str(exc).startswith("FINISHED")


def account(res, label):
    n = res_steps(res)
    STEPS["n"] += n
    if res_done(res):
        log("episode terminated during", label, "steps", STEPS["n"])
        raise finished(label)
    return n


def move(pos, quat, tol=0.02, max_steps=250, label="move"):
    if STEPS["n"] > STEP_BUDGET:
        raise finished("step budget")
    pose = Pose(tuple(float(v) for v in pos), tuple(float(v) for v in quat), BASE)
    res = None
    for attempt in range(2):
        try:
            if attempt == 1 and res is not None and res_steps(res) == 0:
                res = move_to_pose(pose, tolerance=tol, max_steps=max_steps + 150,
                                   strategy=MotionStrategy(pose_planner="curobo-integrated"))
            else:
                res = move_to_pose(pose, tolerance=tol, max_steps=max_steps)
        except Exception as exc:
            log("move exception", label, exc)
            res = None
            continue
        account(res, label)
        if res.ok:
            return True
    try:
        err = str(res.error) if res is not None else "none"
        status = str(res.status) if res is not None else "none"
    except Exception:
        err = "?"
        status = "?"
    log("move not ok", label, [round(v, 3) for v in pos], status, err[:200])
    return False


def path(points_quats, tol_mid=0.03, tol_end=0.015, label="path"):
    ok = True
    for i, pq in enumerate(points_quats):
        last = i == len(points_quats) - 1
        ok = move(pq[0], pq[1], tol=tol_end if last else tol_mid, label=label + str(i)) and ok
    return ok


def linear(p_to, q_to, n, tol_end=0.015, label="lin"):
    p0, q0 = ee_pose()
    wps = []
    for k in range(1, n + 1):
        t = k / float(n)
        wps.append((lerp(p0, p_to, t), qslerp(q0, q_to, t)))
    return path(wps, tol_end=tol_end, label=label)


HOLD_MODE = {"ok": True}


def hold(ticks, grip):
    """Advance time with the arm held at its measured joints."""
    if HOLD_MODE["ok"]:
        try:
            st = get_robot_state()
            q = [float(v) for v in st.joint_positions["primary"]]
            for tick in range(ticks):
                try:
                    cmd = ArmCommand("joint_position", q, gripper_position=grip)
                except TypeError:
                    cmd = ArmCommand("joint_position", q, gripper_position=grip,
                                     embodiment=st.embodiment)
                sr = step(RobotAction(arms={"primary": cmd}))
                STEPS["n"] += 1
                if res_done(sr):
                    raise finished("hold")
            return
        except Exception as exc:
            if is_finished(exc):
                raise
            log("hold via step failed, fallback", exc)
            HOLD_MODE["ok"] = False
    # Fallback: tiny back-and-forth vertical motion to pass time in place.
    p, qq = ee_pose()
    move(add(p, (0.0, 0.0, 0.006)), qq, tol=0.004, max_steps=60, label="hold_up")
    move(p, qq, tol=0.004, max_steps=60, label="hold_dn")


def grip_close(label):
    res = close_gripper()
    account(res, label)
    return res


def grip_open(label):
    res = open_gripper()
    account(res, label)
    return res


# ---------------------------------------------------------------- perception
def cloud_points(pc):
    out = []
    try:
        for p in pc.points:
            x, y, z = float(p[0]), float(p[1]), float(p[2])
            if x == x and y == y and z == z:
                out.append((x, y, z))
    except Exception:
        pass
    return out


def clean(points, radius, zband=0.25):
    if len(points) < 10:
        return points
    mx = quantile([p[0] for p in points], 0.5)
    my = quantile([p[1] for p in points], 0.5)
    mz = quantile([p[2] for p in points], 0.5)
    keep = [p for p in points
            if (p[0] - mx) ** 2 + (p[1] - my) ** 2 <= radius * radius and abs(p[2] - mz) <= zband]
    return keep if len(keep) >= 10 else points


def stats(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    return {
        "n": len(points),
        "cx": 0.5 * (quantile(xs, 0.05) + quantile(xs, 0.95)),
        "cy": 0.5 * (quantile(ys, 0.05) + quantile(ys, 0.95)),
        "x_lo": quantile(xs, 0.02), "x_hi": quantile(xs, 0.98),
        "y_lo": quantile(ys, 0.02), "y_hi": quantile(ys, 0.98),
        "z_lo": quantile(zs, 0.02), "z_hi": quantile(zs, 0.98),
        "dx": quantile(xs, 0.95) - quantile(xs, 0.05),
        "dy": quantile(ys, 0.95) - quantile(ys, 0.05),
        "dz": quantile(zs, 0.98) - quantile(zs, 0.02),
    }


def candidate_clouds(prompt, radius):
    """Yield (score, points) for the top-1 localize result, then each SAM candidate."""
    out = []
    try:
        loc = localize_object(prompt, camera_name="agentview", target_frame=BASE)
        if loc.ok:
            pts = clean(cloud_points(loc.point_cloud), radius)
            if len(pts) >= 15:
                out.append((1.0, pts))
    except Exception as exc:
        log("localize exception", prompt, exc)
    try:
        seg = segment_text("agentview", prompt)
        if seg.ok:
            cands = list(seg.segmentations)[:6]
            for cand in cands:
                pc = None
                try:
                    pc = mask_to_point_cloud(cand, "agentview", target_frame=BASE)
                except Exception:
                    try:
                        pc = mask_to_point_cloud(cand.mask, "agentview", target_frame=BASE)
                    except Exception:
                        pc = None
                if pc is None:
                    continue
                pts = clean(cloud_points(pc), radius)
                if len(pts) < 15:
                    continue
                try:
                    sc = float(cand.score)
                except Exception:
                    sc = 0.5
                out.append((sc, pts))
    except Exception as exc:
        log("segment exception", prompt, exc)
    return out


def find(prompts, radius, accept, label):
    for prompt in prompts:
        for sc, pts in candidate_clouds(prompt, radius):
            s = stats(pts)
            if accept(s):
                s["prompt"] = prompt
                s["points"] = pts
                log("found", label, "via", str(prompt), "n", s["n"],
                    "c", round(s["cx"], 3), round(s["cy"], 3), "z", round(s["z_lo"], 3), round(s["z_hi"], 3),
                    "ext", round(s["dx"], 3), round(s["dy"], 3), round(s["dz"], 3))
                return s
            log("reject", label, str(prompt), "ext", round(s["dx"], 3), round(s["dy"], 3), round(s["dz"], 3),
                "c", round(s["cx"], 3), round(s["cy"], 3))
    return None


def perceive():
    sauce = find(("tomato sauce can", "tomato sauce", "sauce can", "can"), 0.07,
                 lambda s: 0.035 <= s["dz"] <= 0.16 and s["dx"] < 0.13 and s["dy"] < 0.13, "sauce")
    if sauce is None:
        raise ValueError("sauce can not found")

    def cookie_ok(s):
        far = (s["cx"] - sauce["cx"]) ** 2 + (s["cy"] - sauce["cy"]) ** 2 > 0.05 ** 2
        return far and s["dz"] < 0.045 and 0.02 <= max(s["dx"], s["dy"]) <= 0.16

    cookies = find(("cookies box", "box of cookies", "cookies", "cookie box", "small red box"), 0.07,
                   cookie_ok, "cookies")
    if cookies is None:
        raise ValueError("cookies not found")
    table_z = min(cookies["z_lo"], sauce["z_lo"]) - 0.003
    micro = find(("microwave", "black microwave oven", "microwave oven"), 0.35,
                 lambda s: (max(s["dx"], s["dy"]) > 0.15 and s["dz"] > 0.08
                            and s["z_lo"] > table_z - 0.03 and s["z_hi"] < table_z + 0.45), "microwave")
    if micro is None:
        raise ValueError("microwave not found")
    return sauce, cookies, micro, table_z


def handle_from_microwave(micro, table_z):
    pts = [p for p in micro["points"] if p[2] > table_z + 0.03]
    if len(pts) < 30:
        pts = micro["points"]
    ylo = quantile([p[1] for p in pts], 0.01)
    bar = [p for p in pts if p[1] < ylo + 0.015]
    if len(bar) >= 8:
        bx = [p[0] for p in bar]
        bz = [p[2] for p in bar]
        span_x = quantile(bx, 0.95) - quantile(bx, 0.05)
        span_z = quantile(bz, 0.95) - quantile(bz, 0.05)
        log("handle bar n", len(bar), "span_x", round(span_x, 3), "span_z", round(span_z, 3), "ylo", round(ylo, 3))
        if span_x < 0.05 and span_z > 0.05:
            hx = quantile(bx, 0.5)
            hz = 0.5 * (quantile(bz, 0.05) + quantile(bz, 0.95))
            # Grasp slightly inboard of the visible bar face, slightly above its middle,
            # with the fingertips ~1 cm past the bar front.
            return (hx - 0.022, ylo + 0.011, hz + 0.022), "bar"
    # Fallback: handle sits near the free (+x) edge of the door face.
    face = [p for p in pts if p[1] < ylo + 0.04]
    fx_hi = quantile([p[0] for p in face], 0.98)
    top = quantile([p[2] for p in pts], 0.98)
    return (fx_hi - 0.12, ylo - 0.024, top - 0.063), "face"


# ---------------------------------------------------------------- task phases
def phase_pour(sauce, cookies, table_z):
    REPORT["stage"] = "grasp_sauce"
    grip_open("open0")
    s_top = sauce["z_hi"]
    g_s = (sauce["cx"], sauce["cy"], s_top - 0.036)
    REPORT["sauce_grasp"] = [round(v, 3) for v in g_s]
    linear((g_s[0], g_s[1], g_s[2] + 0.15), Q_DOWN, 1, tol_end=0.02, label="pre_sauce")
    linear(g_s, Q_DOWN, 2, tol_end=0.01, label="desc_sauce")
    grip_close("close_sauce")
    hold(3, 0.0)
    linear((g_s[0], g_s[1], g_s[2] + 0.30), Q_DOWN, 1, tol_end=0.03, label="lift_sauce")

    REPORT["stage"] = "pour"
    c_top = cookies["z_hi"]
    pour_z = c_top + 0.238
    above = (cookies["cx"], cookies["cy"], pour_z)
    linear((cookies["cx"], cookies["cy"], g_s[2] + 0.30), Q_DOWN, 1, tol_end=0.03, label="to_cookies")
    linear(above, Q_DOWN, 1, tol_end=0.015, label="pour_height")
    tilted = rot_x(math.pi + TILT_RAD)
    pour_pos = add(above, (0.008, -0.012, 0.004))
    for k in range(2):
        REPORT["stage"] = "pour_%d" % (k + 1)
        linear(pour_pos, tilted, 2, tol_end=0.02, label="tilt%d_" % k)
        hold(25, 0.0)
        linear(above, Q_DOWN, 1, tol_end=0.02, label="untilt%d_" % k)
        hold(12, 0.0)
        log("pour", k + 1, "done; steps", STEPS["n"])
    REPORT["pours"] = 2

    REPORT["stage"] = "place_sauce"
    place = (g_s[0], g_s[1], g_s[2] + 0.025)
    linear((place[0], place[1], place[2] + 0.10), Q_DOWN, 1, tol_end=0.02, label="above_place")
    linear(place, Q_DOWN, 1, tol_end=0.015, label="place")
    grip_open("release_sauce")
    linear((place[0], place[1], place[2] + 0.17), Q_DOWN, 1, tol_end=0.03, label="retreat_sauce")


def phase_door(handle):
    REPORT["stage"] = "approach_handle"
    hx, hy, hz = handle
    p0, q0 = ee_pose()
    pre = (hx, hy - 0.19, hz)
    mid = (0.5 * (p0[0] + pre[0]), 0.5 * (p0[1] + pre[1]), max(p0[2], pre[2]) )
    wps = []
    for k in range(1, 3):
        t = k / 2.0
        wps.append((lerp(p0, mid, t), qslerp(q0, Q_SIDE, 0.5 * t)))
    for k in range(1, 3):
        t = k / 2.0
        wps.append((lerp(mid, pre, t), qslerp(q0, Q_SIDE, 0.5 + 0.5 * t)))
    path(wps, tol_end=0.02, label="to_pre_handle")
    linear((hx, hy - 0.08, hz), Q_SIDE, 2, tol_end=0.015, label="approach_handle")
    linear(handle, Q_SIDE, 2, tol_end=0.01, label="reach_handle")
    grip_close("close_handle")
    hold(5, 0.0)

    REPORT["stage"] = "pull_door"
    p_now, q_now = ee_pose()
    # Hinge offset relative to the grasped handle (demo arc fit: ~0.27 m door radius,
    # hinge behind and to -x of the handle).
    hinge = (p_now[0] - 0.258, p_now[1] + 0.083)
    r0 = math.sqrt((p_now[0] - hinge[0]) ** 2 + (p_now[1] - hinge[1]) ** 2)
    a0 = math.atan2(p_now[1] - hinge[1], p_now[0] - hinge[0])
    a1 = math.radians(-113.0)
    n = 8
    wps = []
    for k in range(1, n + 1):
        a = a0 + (a1 - a0) * k / float(n)
        r = r0 + 0.013 * min(1.0, k / 2.0)  # demo tcp arc runs ~1.3 cm outside the grasp radius
        wps.append(((hinge[0] + r * math.cos(a), hinge[1] + r * math.sin(a), p_now[2]), Q_SIDE))
    path(wps, tol_mid=0.03, tol_end=0.03, label="pull")
    grip_open("release_handle")
    p_end, q_end = ee_pose()
    ux = math.cos(a1)
    uy = math.sin(a1)
    retreat = (p_end[0] + 0.11 * ux, p_end[1] + 0.11 * uy, p_end[2] - 0.015)
    linear(retreat, Q_SIDE, 2, tol_end=0.03, label="slide_off_handle")
    REPORT["door_pulled"] = True


def relocate_cookies(cookies, sauce_xy):
    def ok(s):
        near = (s["cx"] - cookies["cx"]) ** 2 + (s["cy"] - cookies["cy"]) ** 2 < 0.06 ** 2
        far = (s["cx"] - sauce_xy[0]) ** 2 + (s["cy"] - sauce_xy[1]) ** 2 > 0.05 ** 2
        return near and far and s["dz"] < 0.045 and 0.02 <= max(s["dx"], s["dy"]) <= 0.16
    try:
        again = find((cookies["prompt"], "cookies box", "cookies"), 0.07, ok, "cookies_again")
    except Exception as exc:
        log("relocate exception", exc)
        again = None
    return again if again is not None else cookies


def phase_cookies(cookies, handle, table_z):
    REPORT["stage"] = "to_cookies"
    p0, q0 = ee_pose()
    turn = add(p0, (0.06, 0.035, 0.045))
    path([(add(p0, (0.03, 0.017, 0.022)), qslerp(q0, Q_DOWN, 0.5)), (turn, Q_DOWN)],
         tol_end=0.03, label="turn_down")
    c_top = cookies["z_hi"]
    gz = c_top - 0.012  # fingertip centre ~1.2 cm below the perceived box top
    g_c = (cookies["cx"], cookies["cy"], gz)
    REPORT["cookie_grasp"] = [round(v, 3) for v in g_c]
    linear((g_c[0], g_c[1], gz + 0.20), Q_DOWN, 2, tol_end=0.02, label="pre_cookies")
    grip_open("open_cookies")
    linear((g_c[0], g_c[1], gz + 0.06), Q_DOWN, 1, tol_end=0.015, label="desc_cookies_a")
    linear(g_c, Q_DOWN, 1, tol_end=0.008, label="desc_cookies_b")
    grip_close("close_cookies")
    hold(3, 0.0)
    linear((g_c[0], g_c[1], gz + 0.29), Q_DOWN, 1, tol_end=0.03, label="lift_cookies")

    REPORT["stage"] = "insert"
    hx, hy, hz = handle
    ix = hx - 0.052
    start = (ix, hy - 0.40, hz + 0.14)
    linear(start, Q_DOWN, 1, tol_end=0.02, label="to_insert_start")
    linear(start, Q_SIDE, 2, tol_end=0.02, label="rotate_side")
    wps = [((ix, hy - 0.29, hz + 0.062), Q_SIDE),
           ((ix, hy - 0.16, hz + 0.027), Q_SIDE),
           ((ix, hy - 0.09, hz + 0.018), Q_SIDE),
           ((ix, hy - 0.058, hz + 0.014), Q_SIDE)]
    path(wps, tol_mid=0.025, tol_end=0.02, label="insert")
    log("insert reached demo depth; steps", STEPS["n"])
    path([((ix, hy - 0.03, hz + 0.013), Q_SIDE), ((ix, hy + 0.0, hz + 0.012), Q_SIDE)],
         tol_mid=0.02, tol_end=0.02, label="insert_deep")
    grip_open("release_cookies")
    p_e, q_e = ee_pose()
    linear((p_e[0], p_e[1] - 0.15, p_e[2]), Q_SIDE, 2, tol_end=0.03, label="withdraw")
    REPORT["stage"] = "done"


# ---------------------------------------------------------------- main
try:
    ctx = get_task_context()
    REPORT["language"] = str(ctx.language)
    log("task:", ctx.language)
    p_init, q_init = ee_pose()
    log("base frame", BASE, "ee init", [round(v, 3) for v in p_init], [round(v, 3) for v in q_init],
        "angle to Q_DOWN deg", round(math.degrees(qangle(q_init, Q_DOWN)), 1))
    sauce, cookies, micro, table_z = perceive()
    sauce_xy = (sauce["cx"], sauce["cy"])
    handle, hmode = handle_from_microwave(micro, table_z)
    log("table_z", round(table_z, 3), "handle", [round(v, 3) for v in handle], hmode,
        "cookies-sauce", round(cookies["cx"] - sauce["cx"], 3), round(cookies["cy"] - sauce["cy"], 3))
    REPORT["handle"] = [round(v, 3) for v in handle]
    REPORT["handle_mode"] = hmode
    phase_pour(sauce, cookies, table_z)
    phase_door(handle)
    cookies = relocate_cookies(cookies, sauce_xy)
    phase_cookies(cookies, handle, table_z)
except Exception as exc:
    if is_finished(exc):
        REPORT["finished"] = str(exc)
        log("finished:", exc)
    else:
        REPORT["error"] = str(exc)[:300]
        log("ERROR at stage", REPORT["stage"], exc)

REPORT["steps"] = STEPS["n"]
REPORT["log_tail"] = LOG[-40:]
result = REPORT
