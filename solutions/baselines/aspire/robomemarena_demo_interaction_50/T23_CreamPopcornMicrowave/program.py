import math

# v04: v03 + grasp-miss retries (boxes, handle), microwave candidate consistent with handle,
# box candidate height filter.
# v03: v02 + fixed-orientation door arc (yawing hit joint limits), higher handle grasp,
# expert-like up-and-out retreat after the door, stall detection.
# v02 notes: own pure-pursuit executor (Cartesian waypoints -> chained IK -> step()), converging on
# end-effector pose error instead of joint error (move_to_pose burns 120 steps per call on
# OSC null-space drift). Door arc pull, then pick / rotate / insert each box.
report = {"task": get_task_context().language, "log": []}
FLAGS = {"done": False, "steps": 0, "grip": 1.0}


def log(msg):
    report["log"].append(str(msg))


def q(vals, f):
    s = sorted(float(v) for v in vals)
    if len(s) == 0:
        return 0.0
    return s[int((len(s) - 1) * f)]


def axis(points, k):
    return [float(p[k]) for p in points]


def r3(v):
    return [round(float(x), 4) for x in v]


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def qyaw(angle):
    return (math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0))


def qangle(a, b):
    dot = abs(sum(a[i] * b[i] for i in range(4)))
    dot = min(1.0, dot)
    return 2.0 * math.acos(dot)


def qslerp(a, b, t):
    dot = sum(a[i] * b[i] for i in range(4))
    if dot < 0:
        b = tuple(-x for x in b)
        dot = -dot
    if dot > 0.9995:
        out = [a[i] + t * (b[i] - a[i]) for i in range(4)]
    else:
        th = math.acos(dot)
        s0 = math.sin((1 - t) * th) / math.sin(th)
        s1 = math.sin(t * th) / math.sin(th)
        out = [s0 * a[i] + s1 * b[i] for i in range(4)]
    n = math.sqrt(sum(x * x for x in out))
    return tuple(x / n for x in out)


state0 = get_robot_state()
base = state0.base_frame
EMB = state0.embodiment
home_joints = [float(v) for v in state0.joint_positions["primary"]]
home_pos = [float(v) for v in state0.end_effector_poses["primary"].position]
TOP = (0.0, 1.0, 0.0, 0.0)            # tool z down, fingers close along base y
SIDE = (0.5, -0.5, 0.5, 0.5)          # tool z along +y, fingers close along x


def cur_pose():
    st = get_robot_state()
    p = st.end_effector_poses["primary"]
    return [float(v) for v in p.position], tuple(float(v) for v in p.quaternion_wxyz), [float(v) for v in st.joint_positions["primary"]]


def make_cmd(joints, grip):
    try:
        return ArmCommand("joint_position", list(joints), gripper_position=grip, embodiment=EMB)
    except Exception:
        return ArmCommand("joint_position", list(joints), gripper_position=grip)


def do_step(joints):
    if FLAGS["done"]:
        return False
    res = step(RobotAction(arms={"primary": make_cmd(joints, FLAGS["grip"])}))
    FLAGS["steps"] += 1
    term = False
    try:
        term = bool(res.terminated) or bool(res.truncated)
    except Exception:
        term = False
    if term or not bool(res.ok):
        FLAGS["done"] = True
        log("episode ended at step %d (ok=%s)" % (FLAGS["steps"], str(res.ok)))
        return False
    return True


def ik(pos, quat, seed):
    res = solve_ik(Pose(tuple(pos), tuple(quat), base), seed_joints=list(seed))
    if res.ok:
        return [float(v) for v in res.joint_positions]
    return None


def servo(pos, quat, lin=0.01, ang=0.05, look=4, tol_p=0.006, tol_a=0.06, settle=40, stall=15, label=""):
    """Pure pursuit along a straight Cartesian path with slerped orientation."""
    if FLAGS["done"]:
        return False
    p0, q0, j0 = cur_pose()
    dist = math.sqrt(sum((pos[i] - p0[i]) ** 2 for i in range(3)))
    dang = qangle(q0, quat)
    n = max(1, int(math.ceil(max(dist / lin, dang / ang))))
    wps = []
    sols = []
    seed = j0
    for i in range(1, n + 1):
        t = i / float(n)
        p = [p0[k] + t * (pos[k] - p0[k]) for k in range(3)]
        qq = qslerp(q0, quat, t)
        s = ik(p, qq, seed)
        if s is None:
            s = ik(p, qq, home_joints)
        wps.append((p, qq))
        sols.append(s)
        if s is not None:
            seed = s
    if sols[-1] is None:
        log("servo %s: final IK failed" % label)
        return False
    last = None
    for i in range(n):
        if sols[i] is None:
            sols[i] = last
        last = sols[i] if sols[i] is not None else last
    first_ok = None
    for i in range(n):
        if sols[i] is not None:
            first_ok = i
            break
    for i in range(n):
        if sols[i] is None:
            sols[i] = sols[first_ok]
    idx = -1
    budget = 2 * n + settle + 10
    used = 0
    hist = []
    while used < budget:
        cp, cq, cj = cur_pose()
        perr = math.sqrt(sum((pos[k] - cp[k]) ** 2 for k in range(3)))
        aerr = qangle(cq, quat)
        if perr < tol_p and aerr < tol_a:
            return True
        hist.append(perr / lin + aerr / ang)
        if len(hist) > stall and hist[-1 - stall] - hist[-1] < 0.3:
            log("servo %s: stalled perr=%.4f aerr=%.3f at=%s" % (label, perr, aerr, r3(cp)))
            return False
        # progress: closest waypoint ahead of current index
        best = idx
        bestd = None
        for i in range(max(0, idx), min(n, idx + look + 4)):
            d = math.sqrt(sum((wps[i][0][k] - cp[k]) ** 2 for k in range(3))) / lin + qangle(wps[i][1], cq) / ang
            if bestd is None or d < bestd:
                bestd = d
                best = i
        idx = max(idx, best)
        cmd = min(n - 1, idx + look)
        if not do_step(sols[cmd]):
            return False
        used += 1
    cp, cq, cj = cur_pose()
    log("servo %s: not converged perr=%.4f aerr=%.3f at=%s" % (label, math.sqrt(sum((pos[k] - cp[k]) ** 2 for k in range(3))), qangle(cq, quat), r3(cp)))
    return False


def grip_open():
    FLAGS["grip"] = 1.0
    if not FLAGS["done"]:
        open_gripper()


def grip_close():
    FLAGS["grip"] = 0.0
    if not FLAGS["done"]:
        close_gripper()


def cloud_of(cam, cand):
    return mask_to_point_cloud(cand, cam, target_frame=base)


def colour_score(pc):
    try:
        cols = pc.colors
        if cols is None or len(cols) == 0:
            return None
        rs = sum(float(c[0]) for c in cols) / len(cols)
        bs = sum(float(c[2]) for c in cols) / len(cols)
        return rs - bs
    except Exception as exc:
        log("colors unavailable %s" % exc)
        return None


def box_candidates(cam, zmax=None):
    seg = segment_text(cam, "small box")
    out = []
    if not seg.ok:
        return out
    for cand in seg.segmentations[:6]:
        if float(cand.score) < 0.3:
            continue
        pc = cloud_of(cam, cand)
        pts = pc.points
        if len(pts) < 20:
            continue
        c = (q(axis(pts, 0), 0.5), q(axis(pts, 1), 0.5), q(axis(pts, 2), 0.5))
        if zmax is not None and c[2] > zmax:
            continue
        dup = False
        for other in out:
            if abs(other["c"][0] - c[0]) < 0.03 and abs(other["c"][1] - c[1]) < 0.03:
                dup = True
        if dup:
            continue
        out.append({
            "c": c,
            "zlo": q(axis(pts, 2), 0.03),
            "zhi": q(axis(pts, 2), 0.97),
            "col": colour_score(pc),
            "score": float(cand.score),
        })
    return out


# ---------------- perception at home ----------------
handle_seg = segment_text("agentview", "microwave door handle")
if not handle_seg.ok or len(handle_seg.segmentations) == 0:
    raise ValueError("no handle")
hp = cloud_of("agentview", handle_seg.segmentations[0]).points
hzs = axis(hp, 2)
handle = (q(axis(hp, 0), 0.5), q(axis(hp, 1), 0.5), 0.5 * (q(hzs, 0.5) + q(hzs, 0.9)))
report["handle"] = r3(handle)
report["handle_zq"] = r3([q(hzs, f) for f in (0.05, 0.25, 0.5, 0.75, 0.95)])
report["handle_xq"] = r3([q(axis(hp, 0), f) for f in (0.05, 0.5, 0.95)])

mw_seg = segment_text("agentview", "microwave")
if not mw_seg.ok or len(mw_seg.segmentations) == 0:
    raise ValueError("no microwave")
hb = [float(v) for v in handle_seg.segmentations[0].box_xyxy]
hcx = 0.5 * (hb[0] + hb[2])
hcy = 0.5 * (hb[1] + hb[3])
mw_pick = mw_seg.segmentations[0]
for cand in mw_seg.segmentations[:6]:
    bx = [float(v) for v in cand.box_xyxy]
    inside = bx[0] - 3 <= hcx <= bx[2] + 3 and bx[1] - 3 <= hcy <= bx[3] + 3
    big = (bx[2] - bx[0]) > 2.0 * (hb[2] - hb[0])
    if inside and big:
        mw_pick = cand
        break
mp = cloud_of("agentview", mw_pick).points
mys = axis(mp, 1)
ymin = q(mys, 0.02)
front = [p for p in mp if float(p[1]) < ymin + 0.03]
mw_zlo = q(axis(mp, 2), 0.02)
mw_zhi = q(axis(mp, 2), 0.98)
report["mw_x"] = r3((q(axis(mp, 0), 0.02), q(axis(mp, 0), 0.98)))
report["mw_y"] = r3((ymin, q(mys, 0.98)))
report["mw_z"] = r3((mw_zlo, mw_zhi))
report["front_x"] = r3((q(axis(front, 0), 0.02), q(axis(front, 0), 0.98)))

cands = box_candidates("wrist", zmax=mw_zlo + 0.05)
report["box_cands"] = [{"c": r3(x["c"]), "zlo": round(x["zlo"], 4), "zhi": round(x["zhi"], 4), "col": x["col"], "s": round(x["score"], 3)} for x in cands]
if len(cands) < 2:
    raise ValueError("fewer than two boxes")
cands = sorted(cands, key=lambda x: -x["score"])[:2]
if cands[0]["col"] is None or cands[1]["col"] is None:
    raise ValueError("cannot tell boxes apart")
if cands[0]["col"] > cands[1]["col"]:
    popcorn, cream = cands[0], cands[1]
else:
    popcorn, cream = cands[1], cands[0]
report["cream"] = r3(cream["c"])
report["popcorn"] = r3(popcorn["c"])

# ---------------- door: hinge model ----------------
hinge = (q(axis(front, 0), 0.03), q(axis(front, 1), 0.5))
grasp_h = (handle[0], handle[1] + 0.005, handle[2])
radius = math.sqrt((grasp_h[0] - hinge[0]) ** 2 + (grasp_h[1] - hinge[1]) ** 2)
theta0 = math.atan2(grasp_h[1] - hinge[1], grasp_h[0] - hinge[0])
report["hinge"] = r3(hinge)
report["radius"] = round(radius, 4)

grip_open()
servo((grasp_h[0], grasp_h[1] - 0.10, grasp_h[2]), SIDE, lin=0.015, look=4, label="pre-handle")
servo(grasp_h, SIDE, lin=0.01, look=3, tol_p=0.006, label="handle")
grip_close()
report["handle_grip"] = round(float(get_robot_state().gripper_positions["primary"]), 4)
if report["handle_grip"] < 0.15 and not FLAGS["done"]:
    log("handle grasp missed; retrying")
    grip_open()
    servo((grasp_h[0], grasp_h[1] - 0.08, grasp_h[2]), SIDE, lin=0.015, tol_p=0.01, label="handle-backoff")
    servo((grasp_h[0], grasp_h[1] + 0.01, grasp_h[2]), SIDE, lin=0.01, look=3, tol_p=0.006, label="handle-retry")
    grip_close()
    report["handle_grip_retry"] = round(float(get_robot_state().gripper_positions["primary"]), 4)
report["eef_at_handle"] = r3(cur_pose()[0])
report["steps_at_handle"] = FLAGS["steps"]

open_deg = 110.0
ARC_YAW_FRAC = 0.0
n_arc = 23
for k in range(1, n_arc + 1):
    dth = -math.radians(open_deg) * k / n_arc
    th = theta0 + dth
    pos = (hinge[0] + radius * math.cos(th), hinge[1] + radius * math.sin(th), grasp_h[2])
    quat = qmul(qyaw(ARC_YAW_FRAC * dth), SIDE)
    servo(pos, quat, lin=0.01, ang=0.05, look=3, tol_p=0.015, tol_a=0.12, settle=4, label="arc%d" % k)
report["eef_after_arc"] = r3(cur_pose()[0])
report["steps_after_arc"] = FLAGS["steps"]
grip_open()
cp, cq, cj = cur_pose()
servo((cp[0] + 0.02, cp[1] - 0.03, cp[2] + 0.04), cq, tol_p=0.012, tol_a=0.1, label="release-up")
cp, cq, cj = cur_pose()
servo((cp[0] + 0.10, cp[1] - 0.12, cp[2] + 0.06), qslerp(cq, TOP, 0.5), lin=0.015, tol_p=0.02, tol_a=0.12, label="retreat")
servo((home_pos[0], home_pos[1], home_pos[2]), TOP, lin=0.015, tol_p=0.02, tol_a=0.1, label="home")
report["steps_after_door"] = FLAGS["steps"]

insert_z = mw_zlo + 0.6 * (mw_zhi - mw_zlo)
report["insert_z"] = round(insert_z, 4)
placed = {}


def pick_and_insert(obj, name, ins_x, ins_y):
    c = obj["c"]
    servo((c[0], c[1], c[2] + 0.15), TOP, lin=0.015, tol_p=0.01, label=name + "-above")
    best = None
    for cc in box_candidates("wrist", zmax=mw_zlo + 0.05):
        d = math.sqrt((cc["c"][0] - c[0]) ** 2 + (cc["c"][1] - c[1]) ** 2)
        if d < 0.05 and (best is None or d < best[0]):
            best = (d, cc)
    zhi = obj["zhi"]
    if best is not None:
        c = best[1]["c"]
        zhi = best[1]["zhi"]
        report[name + "_refined"] = r3(c)
        report[name + "_refined_zhi"] = round(zhi, 4)
    else:
        log(name + " refine failed")
    for attempt in range(3):
        grip_open()
        gz = zhi - 0.01
        servo((c[0], c[1], gz + 0.08), TOP, lin=0.015, tol_p=0.006, label=name + "-pre")
        servo((c[0], c[1], gz), TOP, lin=0.01, look=3, tol_p=0.005, label=name + "-grasp")
        grip_close()
        g = float(get_robot_state().gripper_positions["primary"])
        report[name + "_grip"] = round(g, 4)
        if g >= 0.15 or FLAGS["done"]:
            break
        log("%s grasp missed (grip %.3f), attempt %d" % (name, g, attempt))
        grip_open()
        servo((c[0], c[1], gz + 0.15), TOP, lin=0.015, tol_p=0.01, label=name + "-regrasp-up")
        again = None
        for cc in box_candidates("wrist", zmax=mw_zlo + 0.05):
            d = math.sqrt((cc["c"][0] - c[0]) ** 2 + (cc["c"][1] - c[1]) ** 2)
            if d < 0.08 and (again is None or d < again[0]):
                again = (d, cc)
        if again is not None:
            c = again[1]["c"]
            zhi = again[1]["zhi"]
            report[name + "_relocalized"] = r3(c)
    servo((c[0], c[1], insert_z), TOP, lin=0.015, tol_p=0.015, label=name + "-lift")
    stage = (ins_x, ins_y - 0.28, insert_z)
    servo(stage, TOP, lin=0.015, tol_p=0.015, label=name + "-stage")
    servo(stage, SIDE, ang=0.05, tol_p=0.015, tol_a=0.08, label=name + "-rotate")
    servo((ins_x, ins_y, insert_z), SIDE, lin=0.01, look=4, tol_p=0.01, tol_a=0.08, label=name + "-insert")
    placed[name] = r3(cur_pose()[0])
    report[name + "_insert_eef"] = placed[name]
    report[name + "_steps"] = FLAGS["steps"]
    grip_open()
    cp2 = cur_pose()[0]
    servo((cp2[0], ins_y - 0.22, cp2[2]), SIDE, lin=0.015, tol_p=0.02, tol_a=0.1, label=name + "-out")
    cp2 = cur_pose()[0]
    servo((cp2[0], cp2[1], cp2[2] + 0.06), SIDE, lin=0.015, tol_p=0.02, tol_a=0.1, label=name + "-up")


# cream goes deep into the cavity, popcorn in front of it
cream_x = handle[0] - 0.06
cream_y = handle[1] + 0.06
pick_and_insert(cream, "cream", cream_x, cream_y)
pick_and_insert(popcorn, "popcorn", cream_x - 0.03, cream_y - 0.06)

report["final_eef"] = r3(cur_pose()[0])
report["steps_total"] = FLAGS["steps"]
result = report
