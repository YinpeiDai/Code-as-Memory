import math

# Pick butter -> drop in frying pan -> grasp milk carton -> tilt it over the pan twice.
# All object positions/sizes come from agentview segmentation + depth at runtime.

LOG = []


def log(*items):
    LOG.append(" ".join(str(i) for i in items))


# ---------------------------------------------------------------- math helpers
def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def qaxis(axis, angle):
    s = math.sin(angle / 2.0)
    return (math.cos(angle / 2.0), axis[0] * s, axis[1] * s, axis[2] * s)


def qconj(q):
    return (q[0], -q[1], -q[2], -q[3])


def qrot(q, v):
    r = qmul(qmul(q, (0.0, v[0], v[1], v[2])), qconj(q))
    return (r[1], r[2], r[3])


def qangle(a, b):
    d = abs(sum(float(x) * float(y) for x, y in zip(a, b)))
    return 2.0 * math.acos(min(1.0, d))


def topdown_quat(yaw):
    # gripper z down, fingers close along gripper y; yaw about base z
    return qmul(qaxis((0.0, 0.0, 1.0), yaw), qaxis((1.0, 0.0, 0.0), math.pi))


def wrap_half_pi(angle):
    while angle > math.pi / 2:
        angle -= math.pi
    while angle <= -math.pi / 2:
        angle += math.pi
    return angle


def min_area_yaw(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    best = None
    for k in range(30):
        ang = k * (math.pi / 2) / 30.0
        c = math.cos(ang)
        s = math.sin(ang)
        us = [x * c + y * s for x, y in zip(xs, ys)]
        vs = [-x * s + y * c for x, y in zip(xs, ys)]
        eu = quantile(us, 0.95) - quantile(us, 0.05)
        ev = quantile(vs, 0.95) - quantile(vs, 0.05)
        if best is None or eu * ev < best[0]:
            best = (eu * ev, ang, eu, ev)
    return best


# ---------------------------------------------------------------- robot helpers
base_frame = get_robot_state().base_frame
report = {"task": get_task_context().language, "log": LOG}
GRIP = {"cmd": 1.0}
DONE = {"terminated": False}


def eef_pose():
    st = get_robot_state()
    p = st.end_effector_poses["primary"]
    return st, [float(v) for v in p.position], [float(v) for v in p.quaternion_wxyz]


def send(joints, st):
    try:
        cmd = ArmCommand("joint_position", list(joints), gripper_position=GRIP["cmd"],
                         embodiment=st.embodiment)
    except Exception:
        cmd = ArmCommand("joint_position", list(joints), gripper_position=GRIP["cmd"])
    res = step(RobotAction(arms={"primary": cmd}))
    try:
        if res.terminated or res.truncated:
            DONE["terminated"] = True
    except Exception:
        pass
    return res


def servo(pos, quat, label, max_ticks=90, pos_tol=0.005, ang_tol=0.03):
    """Solve IK once, then command that joint target each tick until the measured tool pose
    converges (the arm is redundant, so joint-space convergence is not checked)."""
    if DONE["terminated"]:
        return True
    st, p0, q0 = eef_pose()
    target = Pose(tuple(pos), tuple(quat), base_frame)
    ik = solve_ik(target, seed_joints=list(st.joint_positions["primary"]))
    if not ik.ok:
        try:
            msg = str(ik.error.message)
        except Exception:
            msg = "?"
        log("IKFAIL", label, [round(v, 3) for v in pos], msg)
        return False
    joints = list(ik.joint_positions)
    ticks = 0
    best = None
    stall = 0
    perr = 1.0
    aerr = 1.0
    while ticks < max_ticks:
        send(joints, st)
        ticks += 1
        if DONE["terminated"]:
            break
        st, p, q = eef_pose()
        perr = math.sqrt(sum((p[k] - pos[k]) ** 2 for k in range(3)))
        aerr = qangle(q, quat)
        if perr < pos_tol and aerr < ang_tol:
            break
        score = perr + 0.05 * aerr
        if best is None or score < best - 0.0005:
            best = score
            stall = 0
        else:
            stall += 1
            if stall >= 8:
                break
    log("SERVO", label, "ticks", ticks, "perr", round(perr, 4), "aerr", round(aerr, 3),
        "pos", [round(v, 3) for v in pos])
    return perr < 0.02 and aerr < 0.1


def hold(ticks):
    st = get_robot_state()
    for k in range(ticks):
        if DONE["terminated"]:
            return
        send(st.joint_positions["primary"], st)


def grip_close(label):
    GRIP["cmd"] = 0.0
    if DONE["terminated"]:
        return 0.0
    r = close_gripper()
    hold(4)
    w = float(get_robot_state().gripper_positions["primary"])
    try:
        log("CLOSE", label, r.status, "width", round(w, 3))
    except Exception:
        log("CLOSE", label, "width", round(w, 3))
    return w


def grip_open(label):
    GRIP["cmd"] = 1.0
    if DONE["terminated"]:
        return
    open_gripper()
    hold(4)
    log("OPEN", label)


# ---------------------------------------------------------------- perception
def cloud_of(candidate, camera="agentview"):
    pc = mask_to_point_cloud(candidate, camera, target_frame=base_frame)
    return [tuple(float(c) for c in p) for p in pc.points]


def candidates(prompts, camera="agentview"):
    out = []
    for prompt in prompts:
        seg = segment_text(camera, prompt)
        if not seg.ok:
            log("SEGFAIL", prompt)
            continue
        for idx, cand in enumerate(seg.segmentations[:5]):
            try:
                score = float(cand.score)
            except Exception:
                score = 0.0
            pts = cloud_of(cand, camera)
            if len(pts) < 15:
                continue
            zs = [p[2] for p in pts]
            out.append({
                "prompt": prompt, "score": score, "n": len(pts),
                "cx": quantile([p[0] for p in pts], 0.5),
                "cy": quantile([p[1] for p in pts], 0.5),
                "zlo": quantile(zs, 0.03), "ztop": quantile(zs, 0.97), "pts": pts,
            })
    return out


pan_c = candidates(["frying pan", "black pan"])
if not pan_c:
    raise ValueError("pan not found")
pan = max(pan_c, key=lambda c: c["score"])
pan_pts = pan["pts"]
xs = [p[0] for p in pan_pts]
ys = [p[1] for p in pan_pts]
xlo, xhi, xmed = quantile(xs, 0.02), quantile(xs, 0.98), quantile(xs, 0.5)
ylo, yhi, ymed = quantile(ys, 0.02), quantile(ys, 0.98), quantile(ys, 0.5)
# round body + handle: center sits one body-diameter from the end opposite the handle
if (yhi - ylo) >= (xhi - xlo):
    diam = xhi - xlo
    pcx = (xlo + xhi) / 2.0
    pcy = ylo + diam / 2.0 if (ymed - ylo) < (yhi - ymed) else yhi - diam / 2.0
else:
    diam = yhi - ylo
    pcy = (ylo + yhi) / 2.0
    pcx = xlo + diam / 2.0 if (xmed - xlo) < (xhi - xmed) else xhi - diam / 2.0
pan_top = quantile([p[2] for p in pan_pts], 0.97)
pan_low = quantile([p[2] for p in pan_pts], 0.03)
log("PAN", round(pcx, 3), round(pcy, 3), "diam", round(diam, 3), "top", round(pan_top, 3),
    "low", round(pan_low, 3), "score", round(pan["score"], 3))

def find_objects():
    box_c = candidates(["butter", "milk carton", "small box", "carton"])
    objs = []
    for c in box_c:
        dpan = math.hypot(c["cx"] - pcx, c["cy"] - pcy)
        if dpan < diam * 0.5 or dpan > 0.6:
            continue
        if abs(c["zlo"] - pan_low) > 0.03:
            continue
        topz = [p for p in c["pts"] if p[2] > c["ztop"] - 0.012]
        if len(topz) < 5:
            topz = c["pts"]
        ex = quantile([p[0] for p in topz], 0.95) - quantile([p[0] for p in topz], 0.05)
        ey = quantile([p[1] for p in topz], 0.95) - quantile([p[1] for p in topz], 0.05)
        if max(ex, ey) > 0.14:
            continue
        c["cx"] = quantile([p[0] for p in topz], 0.5)
        c["cy"] = quantile([p[1] for p in topz], 0.5)
        h = c["ztop"] - c["zlo"]
        c["body"] = [p for p in c["pts"] if p[2] > c["zlo"] + 0.3 * h]
        merged = False
        for o in objs:
            if math.hypot(o["cx"] - c["cx"], o["cy"] - c["cy"]) < 0.03:
                merged = True
                if c["score"] > o["score"]:
                    o.update(c)
        if not merged:
            objs.append(dict(c))
    log("OBJS", [(o["prompt"], round(o["score"], 2), round(o["cx"], 3), round(o["cy"], 3),
                  round(o["ztop"] - o["zlo"], 3)) for o in objs])
    objs.sort(key=lambda o: o["ztop"] - o["zlo"])
    return objs


objs = find_objects()
if len(objs) < 2:
    raise ValueError("need butter and milk candidates")
butter = objs[0]
milk = objs[-1]
table_z = quantile([butter["zlo"], milk["zlo"], pan_low], 0.5)
log("BUTTER", round(butter["cx"], 3), round(butter["cy"], 3), round(butter["ztop"], 3))
log("MILK", round(milk["cx"], 3), round(milk["cy"], 3), round(milk["ztop"], 3), "table", round(table_z, 3))


def relocate(obj, label):
    """Re-perceive after a failed grasp: nearest compact candidate of similar height."""
    found = find_objects()
    h0 = obj["ztop"] - obj["zlo"]
    best = None
    for o in found:
        h = o["ztop"] - o["zlo"]
        if abs(h - h0) > max(0.02, 0.4 * h0):
            continue
        d = math.hypot(o["cx"] - obj["cx"], o["cy"] - obj["cy"])
        if d < 0.2 and (best is None or d < best[0]):
            best = (d, o)
    if best is None:
        log("RELOCATE none", label)
        return obj
    log("RELOCATE", label, round(best[1]["cx"], 3), round(best[1]["cy"], 3))
    return best[1]


def grasp_yaw(obj):
    pts = obj["body"] if len(obj["body"]) >= 8 else obj["pts"]
    area, ang, eu, ev = min_area_yaw(pts)
    short_dir = ang if eu < ev else ang + math.pi / 2
    # topdown_quat(yaw) closes fingers along direction (yaw - 90deg)
    yaw = wrap_half_pi(short_dir + math.pi / 2)
    log("YAW", round(eu, 3), round(ev, 3), round(ang, 3), "->", round(yaw, 3))
    return yaw


# ---------------------------------------------------------------- butter -> pan
EMPTY_W = 0.1   # normalized width below which the jaw closed on nothing


def pick(obj, grip_depth, label, clear_z):
    """Top-down pick with verification after close and after lift; re-perceive and retry."""
    for attempt in range(3):
        q = topdown_quat(grasp_yaw(obj))
        gz = max(table_z + 0.004, obj["ztop"] - grip_depth)
        grip_open(label + " pre")
        servo((obj["cx"], obj["cy"], clear_z), q, "above " + label, pos_tol=0.01)
        servo((obj["cx"], obj["cy"], gz + 0.05), q, "pre " + label)
        servo((obj["cx"], obj["cy"], gz), q, "grip " + label, pos_tol=0.004)
        w = grip_close(label)
        st, eg, qg = eef_pose()
        if w > EMPTY_W:
            servo((obj["cx"], obj["cy"], gz + 0.08), q, "lift " + label, pos_tol=0.01)
            w2 = float(get_robot_state().gripper_positions["primary"])
            if w2 > EMPTY_W:
                report[label + "_width"] = w2
                report[label + "_attempts"] = attempt + 1
                return obj, q, eg
            log("LOST after lift", label, round(w2, 3))
        grip_open(label + " retry")
        servo((obj["cx"], obj["cy"], clear_z), q, "clear " + label, pos_tol=0.01)
        obj = relocate(obj, label)
    raise ValueError("could not grasp " + label)


grip_open("start")
safe_z = max(table_z + 0.22, butter["ztop"] + 0.15)
butter, bq, beg = pick(butter, 0.025, "butter", safe_z)
bgrip_z = beg[2]
servo((butter["cx"], butter["cy"], safe_z), bq, "lift butter", pos_tol=0.01)
servo((pcx, pcy, safe_z), bq, "above pan", pos_tol=0.01)
release_z = pan_top + 0.05 + (butter["ztop"] - bgrip_z)
servo((pcx, pcy, release_z), bq, "release butter")
grip_open("butter")
hold(6)
servo((pcx, pcy, safe_z), bq, "retreat pan", pos_tol=0.01)

# ---------------------------------------------------------------- milk
msafe = milk["ztop"] + 0.10
milk, mq, eg = pick(milk, 0.035, "milk", msafe)
milk_center = (milk["cx"], milk["cy"], (milk["ztop"] + table_z) / 2.0)
off_grip = qrot(qconj(mq), (milk_center[0] - eg[0], milk_center[1] - eg[1], milk_center[2] - eg[2]))
log("MILKOFF", [round(v, 3) for v in off_grip])

pour_center = (pcx, pcy, pan_top + 0.20)
lift_z = pour_center[2] + (eg[2] - milk_center[2])
servo((milk["cx"], milk["cy"], lift_z), mq, "lift milk high", pos_tol=0.01)


def eef_for(tilt):
    q = qmul(mq, qaxis((1.0, 0.0, 0.0), tilt))
    o = qrot(q, off_grip)
    return (pour_center[0] - o[0], pour_center[1] - o[1], pour_center[2] - o[2]), q


p0, q0 = eef_for(0.0)
servo(p0, q0, "milk over pan", pos_tol=0.01)
TILT = math.radians(65.0)
sign = 1.0
for s in (1.0, -1.0):
    p, q = eef_for(s * TILT)
    if solve_ik(Pose(p, q, base_frame)).ok:
        sign = s
        break
log("SIGN", sign)
for pour_index in range(2):
    p, q = eef_for(sign * TILT * 0.5)
    servo(p, q, "tilt half %d" % pour_index, pos_tol=0.01, ang_tol=0.06)
    p, q = eef_for(sign * TILT)
    servo(p, q, "tilt full %d" % pour_index, pos_tol=0.01, ang_tol=0.04)
    hold(10)
    if pour_index == 0:
        p, q = eef_for(sign * TILT * 0.5)
        servo(p, q, "untilt half", pos_tol=0.01, ang_tol=0.06)
        servo(p0, q0, "upright", pos_tol=0.01, ang_tol=0.04)
        hold(8)
hold(15)
report["terminated_seen"] = DONE["terminated"]
try:
    report["sim_time_s"] = float(get_robot_state().timestamp_s)
except Exception:
    pass
result = report
