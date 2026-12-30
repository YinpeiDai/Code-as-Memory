# v12: obstacle-aware approach/lift heights from the perceived table objects (arm swept a tall box onto the target).
# v11: transit mid-waypoint radius clamped to >= 0.45 m (avoid folding elbow to its lower limit).
# v10: reach-aware tilt (hand leans toward base on far picks/drops) + short lift, to keep elbow margin.
# v09: gripper actuation via own step loop holding the last IK target (adapter hold drifts posture), grasp slightly above table.
# v08: inward transit waypoint + lower lift (avoid elbow-limit extension), refine after planned moves.
# v07: low drop (handle_z+0.10) and inward retreat after release, to keep the elbow off its straight-arm singularity.
# v06: optional lift after release (reach limit), drop slightly nearer.
# v05: joint-interpolated plan for large reorientations (direct OSC servo got stuck in joint limits).
# v04: reach-limited heights over the drawer, handle column filter, box-like filter for chocolate.
# v03: multi-seed IK (current, home, earlier solutions) + longer servo caps.
# v02: step()-based Cartesian servo (stop on position error, not joint error) + colour-based chocolate pick.
import math

report = {"log": []}

def log(*items):
    report["log"].append(" ".join(str(i) for i in items))

def q(values, fraction):
    ordered = sorted(float(v) for v in values)
    return ordered[int((len(ordered) - 1) * fraction)]

def stats(points):
    return {
        "lo": [q([p[k] for p in points], 0.05) for k in range(3)],
        "med": [q([p[k] for p in points], 0.5) for k in range(3)],
        "hi": [q([p[k] for p in points], 0.95) for k in range(3)],
        "n": len(points),
    }

def r3(v):
    return [round(float(x), 3) for x in v]

ctx = get_task_context()
report["language"] = ctx.language
state0 = get_robot_state()
base = state0.base_frame
EMB = state0.embodiment

HORIZ = [math.cos(-math.pi / 4), math.sin(-math.pi / 4), 0.0, 0.0]   # approach along +y

def down_quat(yaw):
    return [0.0, math.cos(yaw / 2.0), math.sin(yaw / 2.0), 0.0]       # Rz(yaw) * Rx(180)

def mat_to_quat(m):
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2
        return [0.25 * S, (m[2][1] - m[1][2]) / S, (m[0][2] - m[2][0]) / S, (m[1][0] - m[0][1]) / S]
    if m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        S = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        return [(m[2][1] - m[1][2]) / S, 0.25 * S, (m[0][1] + m[1][0]) / S, (m[0][2] + m[2][0]) / S]
    if m[1][1] > m[2][2]:
        S = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        return [(m[0][2] - m[2][0]) / S, (m[0][1] + m[1][0]) / S, 0.25 * S, (m[1][2] + m[2][1]) / S]
    S = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
    return [(m[1][0] - m[0][1]) / S, (m[0][2] + m[2][0]) / S, (m[1][2] + m[2][1]) / S, 0.25 * S]

def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

def tilted_down_quat(yaw, tilt, px, py):
    """Top-down grasp with fingers along Rz(yaw)*(0,-1,0), tilted about the finger axis by
    `tilt` rad so the hand leans toward the robot base (approach points away from base)."""
    xg = [math.cos(yaw), math.sin(yaw), 0.0]
    yg = [math.sin(yaw), -math.cos(yaw), 0.0]
    zg = [0.0, 0.0, -1.0]
    r = math.sqrt(px * px + py * py)
    best = None
    for b in (tilt, -tilt):
        c, sn = math.cos(b), math.sin(b)
        kz = cross(yg, zg)
        kx = cross(yg, xg)
        z2 = [zg[i] * c + kz[i] * sn for i in range(3)]
        x2 = [xg[i] * c + kx[i] * sn for i in range(3)]
        outward = (z2[0] * px + z2[1] * py) / max(r, 1e-6)
        if best is None or outward > best[0]:
            best = (outward, x2, z2)
    x2, z2 = best[1], best[2]
    m = [[x2[0], yg[0], z2[0]], [x2[1], yg[1], z2[1]], [x2[2], yg[2], z2[2]]]
    return mat_to_quat(m)

TILT_RADIUS = 0.6
TILT = math.radians(25.0)

def reach_quat(yaw, px, py):
    if math.sqrt(px * px + py * py) > TILT_RADIUS:
        return tilted_down_quat(yaw, TILT, px, py)
    return tilted_down_quat(yaw, 0.0, px, py)

GRIP = {"v": 1.0}
LAST = {"t": None}

def steps_used():
    return get_task_context().metadata["episode_steps_used"]

def eef():
    return get_robot_state().end_effector_poses["primary"].position

def dist(a, b):
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))

def command(target):
    act = None
    try:
        act = RobotAction(arms={"primary": ArmCommand("joint_position", target, gripper_position=GRIP["v"], embodiment=EMB)})
    except Exception:
        act = RobotAction(arms={"primary": ArmCommand("joint_position", target, gripper_position=GRIP["v"])})
    return step(act)

SEEDS = [[float(v) for v in state0.joint_positions["primary"]]]

def solve_multi(pos, quat, label):
    pose = Pose((pos[0], pos[1], pos[2]), quat, base)
    cur = [float(v) for v in get_robot_state().joint_positions["primary"]]
    tried = 0
    for seed in [cur] + list(reversed(SEEDS)):
        tried += 1
        ik = solve_ik(pose, seed_joints=seed)
        if ik.ok:
            sol = [float(v) for v in ik.joint_positions]
            SEEDS.append(sol)
            if len(SEEDS) > 12:
                SEEDS.pop(1)
            if tried > 1:
                log("IK", label, "solved with seed #", tried)
            return sol
    log("DRIVE", label, "IK FAIL all seeds", r3(pos), str(ik.error)[:160])
    return None

def drive(pos, quat, label, tol=0.006, max_steps=90, stall=8, must=True):
    target = solve_multi(pos, quat, label)
    if target is None:
        if must:
            raise ValueError("IK failed for " + label)
        return None
    LAST["t"] = target
    hist = []
    n = 0
    err = dist(eef(), pos)
    for i in range(max_steps):
        res = command(target)
        n += 1
        p = eef()
        err = dist(p, pos)
        hist.append(err)
        if err < tol:
            break
        if len(hist) > stall and hist[-stall - 1] - err < 0.002:
            break
        try:
            if res.terminated or res.truncated:
                log("DRIVE", label, "episode ended")
                break
        except Exception:
            pass
    log("DRIVE", label, "tgt", r3(pos), "at", r3(eef()), "err", round(err, 4), "n", n, "used", steps_used(), "j4", round(float(get_robot_state().joint_positions["primary"][3]), 2))
    return err

def drive_planned(pos, quat, label, tol=0.01, max_settle=60, stall=8):
    pose = Pose((pos[0], pos[1], pos[2]), quat, base)
    plan = plan_motion(pose)
    if not plan.ok:
        sol = solve_multi(pos, quat, label)
        if sol is None:
            raise ValueError("IK failed for " + label)
        plan = plan_motion(sol)
        if not plan.ok:
            log("PLAN", label, "joint-goal plan failed", str(plan.error)[:160])
            return drive(pos, quat, label, tol=tol, max_steps=max_settle + 60)
    wps = [[float(v) for v in wp] for wp in plan.trajectory.joint_positions]
    for wp in wps:
        command(wp)
    target = wps[-1]
    LAST["t"] = target
    hist = []
    err = dist(eef(), pos)
    n = len(wps)
    for i in range(max_settle):
        if err < tol:
            break
        command(target)
        n += 1
        err = dist(eef(), pos)
        hist.append(err)
        if len(hist) > stall and hist[-stall - 1] - err < 0.002:
            break
    SEEDS.append(target)
    if err > 2.0 * tol:
        log("PLANNED", label, "refine from err", round(err, 4))
        err2 = drive(pos, quat, label + " refine", tol=tol, max_steps=40, must=False)
        if err2 is not None:
            err = err2
    log("PLANNED", label, "wps", len(wps), "tgt", r3(pos), "at", r3(eef()), "err", round(err, 4), "n", n, "used", steps_used(), "j4", round(float(get_robot_state().joint_positions["primary"][3]), 2))
    return err

def drive_first(options, quat, label, tol=0.01, max_steps=90, required=True):
    for i, pos in enumerate(options):
        out = drive(pos, quat, label + "#" + str(i), tol=tol, max_steps=max_steps, must=(required and i == len(options) - 1))
        if out is not None:
            return out
    return None

def candidates(camera, prompt, keep=8):
    seg = segment_text(camera, prompt)
    out = []
    if not seg.ok:
        log("SEG fail", camera, prompt)
        return out
    for c in seg.segmentations[:keep]:
        try:
            pc = mask_to_point_cloud(c, camera, target_frame=base)
            pts = pc.points
        except Exception as exc:
            log("pc exc", str(exc)[:120])
            continue
        if len(pts) < 5:
            continue
        info = stats(pts)
        info["score"] = float(c.score)
        info["box"] = [float(v) for v in c.box_xyxy]
        info["bright"] = None
        try:
            cols = pc.colors
            if cols is not None and len(cols) == len(pts):
                tot = 0.0
                for col in cols:
                    tot += (float(col[0]) + float(col[1]) + float(col[2])) / 3.0
                info["bright"] = tot / len(cols)
        except Exception as exc:
            info["bright_exc"] = str(exc)[:80]
        out.append(info)
    log("SEG", camera, prompt, [(round(i["score"], 3), [round(v) for v in i["box"]], r3(i["med"]), i["bright"] if i["bright"] is None else round(i["bright"], 3)) for i in out])
    return out

def same(a, b, tol=0.03):
    return abs(a["med"][0] - b["med"][0]) < tol and abs(a["med"][1] - b["med"][1]) < tol

# ---------------- perception at home (clean view) ----------------
handles_raw = candidates("agentview", "drawer handle")
handles = []
for h in sorted(handles_raw, key=lambda c: -c["score"]):
    if h["score"] < 0.3:
        continue
    if any(abs(h["med"][2] - k["med"][2]) < 0.03 and same(h, k, 0.06) for k in handles):
        continue
    handles.append(h)
anchor = handles[0] if handles else None
if anchor is not None:
    handles = [h for h in handles if abs(h["med"][0] - anchor["med"][0]) < 0.05 and abs(h["med"][1] - anchor["med"][1]) < 0.05]
handles.sort(key=lambda c: -c["med"][2])
report["handles"] = [r3(h["med"]) for h in handles]
if len(handles) < 2:
    raise ValueError("fewer than two drawer handles found")
lowest_handle_z = handles[-1]["med"][2]

pool = []
for prompt in ["box of cookies", "chocolate bar", "small box"]:
    for c in candidates("agentview", prompt):
        if c["med"][2] > lowest_handle_z:      # on/in the cabinet, not on the table
            continue
        match = None
        for p in pool:
            if same(p, c, 0.02):
                match = p
        if match is None:
            c["scores"] = {prompt: c["score"]}
            pool.append(c)
        else:
            match["scores"][prompt] = max(match["scores"].get(prompt, 0.0), c["score"])
            if match["bright"] is None:
                match["bright"] = c["bright"]
report["pool"] = [(r3(c["med"]), r3(c["hi"]), {k: round(v, 3) for k, v in c["scores"].items()}, c["bright"] if c["bright"] is None else round(c["bright"], 3)) for c in pool]

cook_ranked = sorted([c for c in pool if "box of cookies" in c["scores"]], key=lambda c: -c["scores"]["box of cookies"])
if not cook_ranked:
    raise ValueError("cookies not found")
cookies = cook_ranked[0]
others = [c for c in pool if not same(c, cookies, 0.02)]
with_col = [c for c in others if c["bright"] is not None and c["scores"].get("chocolate bar", 0.0) >= 0.1]
if with_col:
    chocolate = min(with_col, key=lambda c: c["bright"])
    report["choc_rule"] = "darkest"
else:
    others.sort(key=lambda c: -c["scores"].get("chocolate bar", 0.0))
    chocolate = others[0]
    report["choc_rule"] = "sam"
report["cookies"] = [r3(cookies["lo"]), r3(cookies["hi"])]
report["chocolate"] = [r3(chocolate["lo"]), r3(chocolate["hi"])]

# ---------------- skills ----------------
def actuate(value, max_ticks=16):
    GRIP["v"] = value
    if LAST["t"] is None:
        if value > 0.5:
            open_gripper()
        else:
            close_gripper()
        return get_robot_state().gripper_positions["primary"]
    prev = get_robot_state().gripper_positions["primary"]
    still = 0
    for tick in range(max_ticks):
        command(LAST["t"])
        g = get_robot_state().gripper_positions["primary"]
        if value > 0.5 and g > 0.95:
            break
        if abs(g - prev) < 0.004 and tick >= 3:
            still += 1
            if still >= 2:
                break
        else:
            still = 0
        prev = g
    return get_robot_state().gripper_positions["primary"]

def set_open():
    return actuate(1.0)

def set_closed():
    return actuate(0.0)

def open_drawer(h, label):
    hx, hy, hz = h["med"]
    drive_planned((hx, hy - 0.11, hz), HORIZ, label + " pre", tol=0.01)
    drive((hx, hy + 0.005, hz), HORIZ, label + " grasp", tol=0.005, max_steps=40)
    w = set_closed()
    log(label, "handle grip", round(w, 3))
    start = eef()
    drive((hx, start[1] - 0.17, hz), HORIZ, label + " pull", tol=0.006, max_steps=70)
    pulled = eef()
    set_open()
    drive((hx, pulled[1] - 0.07, hz + 0.01), HORIZ, label + " retreat", tol=0.01, max_steps=40)
    log(label, "opened by", round(start[1] - pulled[1], 3))
    return start, pulled

def path_clear(p0, p1, obstacles, exclude, margin_xy=0.075, margin_z=0.08):
    for k in range(11):
        t = k / 10.0
        px = p0[0] + (p1[0] - p0[0]) * t
        py = p0[1] + (p1[1] - p0[1]) * t
        pz = p0[2] + (p1[2] - p0[2]) * t
        for o in obstacles:
            if exclude is not None and same(o, exclude, 0.02):
                continue
            ddx = max(0.0, abs(px - o["med"][0]) - 0.5 * (o["hi"][0] - o["lo"][0]))
            ddy = max(0.0, abs(py - o["med"][1]) - 0.5 * (o["hi"][1] - o["lo"][1]))
            if math.sqrt(ddx * ddx + ddy * ddy) < margin_xy and pz < o["hi"][2] + margin_z:
                return False
    return True

def mid_point(cur, hx, dy, hz):
    mx = 0.5 * (cur[0] + hx)
    my = 0.5 * (cur[1] + dy)
    r = math.sqrt(mx * mx + my * my)
    shrink = max(0.45, r - 0.15) / r if r > 1e-6 else 1.0
    shrink = min(1.0, shrink)
    return (mx * shrink, my * shrink, max(cur[2], hz + 0.10))

def grasp_object(obj, label, dest):
    ox, oy = obj["med"][0], obj["med"][1]
    top = obj["hi"][2]
    bottom = obj["lo"][2]
    gz = max(bottom + 0.008, top - 0.010)
    dx = obj["hi"][0] - obj["lo"][0]
    dy = obj["hi"][1] - obj["lo"][1]
    yaw = 0.0 if dy <= dx else math.pi / 2
    quat = reach_quat(yaw, ox, oy)
    log(label, "quat", r3(quat))
    log(label, "grasp z", round(gz, 3), "dx", round(dx, 3), "dy", round(dy, 3), "yaw", yaw)
    clear_z = max([o["hi"][2] for o in pool if not same(o, obj, 0.02)] + [gz]) + 0.10
    cur = eef()
    above_z = gz + 0.12
    for cand in (gz + 0.12, gz + 0.18, clear_z):
        above_z = cand
        if path_clear(cur, (ox, oy, cand), pool, obj):
            break
    log(label, "above z", round(above_z, 3), "clear z", round(clear_z, 3))
    try:
        drive_planned((ox, oy, above_z), quat, label + " above", tol=0.01)
    except Exception as exc:
        log(label, "above failed, fallback", str(exc)[:80])
        drive_planned((ox, oy, gz + 0.12), quat, label + " above2", tol=0.01)
    drive((ox, oy, gz), quat, label + " descend", tol=0.005, max_steps=60)
    w = set_closed()
    log(label, "grip after close", round(w, 3))
    hx, front_y, hz = dest
    lift_z = gz + 0.05
    for cand in (gz + 0.05, gz + 0.10, clear_z):
        lift_z = cand
        p_lift = (ox, oy, cand)
        if path_clear(p_lift, mid_point(p_lift, hx, front_y + 0.09, hz), pool, obj):
            break
    log(label, "lift z", round(lift_z, 3))
    drive((ox, oy, lift_z), quat, label + " lift", tol=0.015, max_steps=40)
    return yaw, w

def drop_into(yaw, hx, front_y, hz, label):
    dy = front_y + 0.09
    quat = reach_quat(yaw, hx, dy)
    cur = eef()
    drive(mid_point(cur, hx, dy, hz), quat, label + " mid", tol=0.03, max_steps=80, must=False)
    drive_first([(hx, dy, hz + 0.10), (hx, dy - 0.02, hz + 0.10), (hx - 0.02, dy - 0.03, hz + 0.09)], quat, label + " over", tol=0.012, max_steps=120)
    set_open()
    drive_first([(hx - 0.04, dy - 0.14, hz + 0.10), (hx - 0.06, dy - 0.16, hz + 0.08)], quat, label + " retreat", tol=0.015, max_steps=60, required=False)

def close_drawer(hx, start_y, pulled_y, hz, label):
    drive_planned((hx, pulled_y - 0.12, hz + 0.06), HORIZ, label + " pre", tol=0.015)
    drive((hx, pulled_y - 0.04, hz), HORIZ, label + " align", tol=0.01, max_steps=40)
    set_closed()
    drive((hx, start_y + 0.01, hz), HORIZ, label + " push", tol=0.006, max_steps=70)
    set_open()
    drive((hx, start_y - 0.08, hz), HORIZ, label + " back", tol=0.015, max_steps=40)

# ---------------- task ----------------
try:
    top_h = handles[0]
    second_h = handles[1]
    s1, p1 = open_drawer(top_h, "top")
    report["top_open"] = [r3(s1), r3(p1)]

    quat, w1 = grasp_object(cookies, "cookies", (top_h["med"][0], p1[1], top_h["med"][2]))
    report["cookie_grip"] = round(w1, 3)
    drop_into(quat, top_h["med"][0], p1[1], top_h["med"][2], "cookies")

    close_drawer(top_h["med"][0], s1[1], p1[1], top_h["med"][2], "closetop")

    s2, p2 = open_drawer(second_h, "second")
    report["second_open"] = [r3(s2), r3(p2)]

    quat2, w2 = grasp_object(chocolate, "choc", (second_h["med"][0], p2[1], second_h["med"][2]))
    report["choc_grip"] = round(w2, 3)
    drop_into(quat2, second_h["med"][0], p2[1], second_h["med"][2], "choc")
    for settle in range(10):
        command([float(v) for v in get_robot_state().joint_positions["primary"]])
except Exception as exc:
    report["error"] = str(exc)[:500]
report["steps_used"] = steps_used()
result = report
