# v01: same demo-structured plan as v00, but
#  - motion via own Cartesian-converging servo (solve_ik + step), because move_to_pose's
#    joint-space convergence check never converges on this OSC embodiment (burns max_steps);
#  - microwave y reference uses the 10% quantile (2% picks up the protruding handle);
#  - butter/chocolate located with the wrist camera (agentview masks are ~70 px, score 0.02).
import math

report = {"log": []}


def log(*args):
    msg = " ".join(str(a) for a in args)
    print(msg)
    report["log"].append(msg)


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    return ordered[int((len(ordered) - 1) * fraction)]


def r3(v):
    return [round(float(x), 3) for x in v]


state0 = get_robot_state()
base_frame = state0.base_frame
embodiment = state0.embodiment
log("language:", get_task_context().language)

TOP_DOWN = (0.0, 1.0, 0.0, 0.0)
HORIZ = (0.5, -0.5, 0.5, 0.5)  # approach +y, fingers along x

status = {"ended": False, "steps": 0, "cmd_form": None}


def quat_angle(q1, q2):
    d = abs(sum(float(a) * float(b) for a, b in zip(q1, q2)))
    d = min(1.0, d)
    return 2.0 * math.acos(d)


def make_action(q, grip, form):
    if form == 0:
        return RobotAction(arms={"primary": ArmCommand("joint_position", q, gripper_position=grip, embodiment=embodiment)})
    if form == 1:
        return RobotAction(arms={"primary": ArmCommand("joint_position", q, gripper_position=grip)}, embodiment=embodiment)
    return RobotAction(arms={"primary": ArmCommand("joint_position", q, gripper_position=grip, embodiment=embodiment)},
                       embodiment=embodiment)


def step_ok(res):
    try:
        return bool(res.ok)
    except Exception:
        return True


def do_step(q, grip):
    if status["ended"]:
        return False
    res = None
    if status["cmd_form"] is None:
        for form in (0, 1, 2):
            try:
                res = step(make_action(q, grip, form))
            except Exception as exc:
                log("step form", form, "raised", exc)
                continue
            if step_ok(res):
                status["cmd_form"] = form
                log("step form", form, "works")
                break
            log("step form", form, "not ok", res.error)
            res = None
        if res is None:
            status["ended"] = True
            return False
    else:
        try:
            res = step(make_action(q, grip, status["cmd_form"]))
        except Exception as exc:
            log("step raised:", exc)
            status["ended"] = True
            return False
    status["steps"] += 1
    ok = step_ok(res)
    term = False
    try:
        term = bool(res.terminated) or bool(res.truncated)
    except Exception:
        term = False
    if (not ok) or term:
        status["ended"] = True
        try:
            log("step ended: ok", ok, "term", term, "err", res.error)
        except Exception:
            log("step ended")
        return False
    return True


def servo(pos, quat, grip, ptol=0.006, atol=0.06, max_steps=80, label="", allow_partial=False):
    if status["ended"]:
        return False
    target = Pose(tuple(float(v) for v in pos), quat, base_frame)
    ik = solve_ik(target)
    if not ik.ok and allow_partial:
        cur = get_robot_state().end_effector_poses["primary"].position
        for frac in (0.8, 0.6, 0.4):
            p2 = tuple(float(cur[i]) + frac * (float(pos[i]) - float(cur[i])) for i in range(3))
            ik = solve_ik(Pose(p2, quat, base_frame))
            if ik.ok:
                log("servo", label, "partial target frac", frac, r3(p2))
                pos = p2
                break
    if not ik.ok:
        log("servo", label, "IK failed", ik.error)
        return False
    q = [float(v) for v in ik.joint_positions]
    n = 0
    perr = 9.0
    aerr = 9.0
    best = 9.0
    best_n = 0
    stalled = False
    while n < max_steps:
        eef = get_robot_state().end_effector_poses["primary"]
        p = eef.position
        perr = math.sqrt(sum((float(p[i]) - float(pos[i])) ** 2 for i in range(3)))
        aerr = quat_angle(eef.quaternion_wxyz, quat)
        if perr < ptol and aerr < atol:
            break
        if perr < best - 0.002:
            best = perr
            best_n = n
        elif n - best_n > 12 and aerr < atol:
            stalled = True
            break
        if not do_step(q, grip):
            break
        n += 1
    log("servo", label, "n", n, "perr", round(perr, 4), "aerr", round(aerr, 3), "tgt", r3(pos), "tot", status["steps"],
        "STALLED" if stalled else "")
    return perr < ptol and aerr < atol


def hold(grip, ticks):
    q = [float(v) for v in get_robot_state().joint_positions["primary"]]
    for i in range(ticks):
        if not do_step(q, grip):
            return


def path(points, quat, grip, ptol=0.015, atol=0.12, final_ptol=0.006, max_steps=60, label=""):
    for i, p in enumerate(points):
        last = i == len(points) - 1
        servo(p, quat, grip, ptol=final_ptol if last else ptol, atol=0.06 if last else atol,
              max_steps=max_steps, label=label + str(i))


def cloud(camera, query):
    found = localize_object(query, camera_name=camera, target_frame=base_frame)
    if not found.ok:
        log("localize failed", camera, query, found.error)
        return None
    pts = [tuple(float(c) for c in p) for p in found.point_cloud.points]
    log("localize", camera, query, "n=", len(pts))
    return pts


def describe(name, pts):
    for axis in range(3):
        log(name, "axis", axis, [round(quantile([p[axis] for p in pts], f), 4) for f in (0.0, 0.02, 0.1, 0.5, 0.9, 0.98, 1.0)])


def box_center(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return ((quantile(xs, 0.05) + quantile(xs, 0.95)) / 2.0, (quantile(ys, 0.05) + quantile(ys, 0.95)) / 2.0,
            quantile(zs, 0.95), quantile(xs, 0.95) - quantile(xs, 0.05), quantile(ys, 0.95) - quantile(ys, 0.05))


# ---------------- perception: microwave (agentview) ----------------
mw = cloud("agentview", "microwave")
if mw is None or len(mw) < 50:
    raise ValueError("microwave not found")
describe("mw", mw)
M = (quantile([p[0] for p in mw], 0.98), quantile([p[1] for p in mw], 0.10), quantile([p[2] for p in mw], 0.98))
log("M ref", r3(M))


def mrel(dx, dy, dz):
    return (M[0] + dx, M[1] + dy, M[2] + dz)


# ---------------- perception: objects (wrist camera, colour disambiguation) ----------------
def find_boxes(camera, want=2):
    """Both small boxes on the table: SAM 'chocolate' returns both with high score; split by colour."""
    objs = []
    for prompt, min_score in (("chocolate", 0.2), ("box", 0.05), ("butter", 0.02)):
        if len(objs) >= want:
            break
        found = segment_text(camera, prompt)
        if not found.ok:
            log("segment failed", prompt, found.error)
            continue
        add_boxes(camera, found, min_score, objs)
    return objs


def add_boxes(camera, found, min_score, objs):
    for cand in list(found.segmentations)[:8]:
        try:
            score = float(cand.score)
        except Exception:
            score = 0.0
        if score < min_score:
            continue
        pc = mask_to_point_cloud(cand, camera, target_frame=base_frame)
        pts = [tuple(float(c) for c in p) for p in pc.points]
        cols = None
        try:
            cols = [tuple(float(c) for c in col) for col in pc.colors]
        except Exception:
            cols = None
        keep = [i for i in range(len(pts)) if pts[i][2] < M[2] - 0.12]
        if len(keep) < 15:
            continue
        kp = [pts[i] for i in keep]
        c = box_center(kp)
        if c[3] > 0.15 or c[4] > 0.15:
            continue
        bright = None
        if cols is not None and len(cols) == len(pts):
            kc = [cols[i] for i in keep]
            bright = [sum(col[j] for col in kc) / len(kc) for j in range(3)]
        dup = False
        for o in objs:
            if abs(o["c"][0] - c[0]) < 0.02 and abs(o["c"][1] - c[1]) < 0.02:
                dup = True
        if dup:
            continue
        objs.append({"c": c, "rgb": bright, "score": score, "n": len(kp)})
        log("box cand", camera, "score", round(score, 3), "c", r3(c), "rgb", None if bright is None else r3(bright), "n", len(kp))


def brightness(o):
    if o["rgb"] is None:
        return 0.0
    return sum(o["rgb"])


def contains_other(o, objs):
    c = o["c"]
    for other in objs:
        if other is o:
            continue
        oc = other["c"]
        if abs(oc[0] - c[0]) < c[3] / 2.0 and abs(oc[1] - c[1]) < c[4] / 2.0:
            return True
    return False


def identify(objs):
    if len(objs) > 2:
        objs = [o for o in objs if not contains_other(o, objs)]
    if len(objs) < 2:
        return None, None
    objs = sorted(objs, key=lambda o: -o["score"])[:2]
    a, b = objs[0], objs[1]
    if brightness(a) >= brightness(b):
        return a["c"], b["c"]
    return b["c"], a["c"]


boxes = find_boxes("wrist")
butter0, choc0 = identify(boxes)
if butter0 is not None:
    mid = ((butter0[0] + choc0[0]) / 2.0, (butter0[1] + choc0[1]) / 2.0, max(butter0[2], choc0[2]))
    servo((mid[0], mid[1], mid[2] + 0.25), TOP_DOWN, 1.0, ptol=0.01, max_steps=100, label="view_pair")
    b2 = find_boxes("wrist")
    bb, cc = identify(b2)
    if bb is not None:
        butter0, choc0 = bb, cc
log("butter0", None if butter0 is None else r3(butter0), "choc0", None if choc0 is None else r3(choc0))

# ---------------- stage 1: door ----------------
OPEN = 1.0
CLOSED = 0.0


def grip_now():
    return float(get_robot_state().gripper_positions["primary"])


def door_metric(tag):
    pts = cloud("agentview", "microwave")
    if not pts:
        return None
    ys = [p[1] for p in pts if p[2] > 0.06]
    outside = [p for p in pts if p[1] < M[1] - 0.08 and p[2] > 0.06]
    q02 = quantile(ys, 0.02) if ys else None
    band = [p[0] for p in pts if M[1] - 0.20 < p[1] < M[1] - 0.10 and p[2] > 0.06]
    bx = quantile(band, 0.5) if band else None
    log("door metric", tag, "n", len(pts), "outside", len(outside), "yq02 rel", None if q02 is None else round(q02 - M[1], 3),
        "band x rel", None if bx is None else round(bx - M[0], 3), "band n", len(band))
    return len(outside)


def open_door(tag):
    servo(mrel(-0.13, -0.129, -0.063), HORIZ, OPEN, ptol=0.015, atol=0.12, label=tag + "handle_far")
    hooked = False
    ex_ok = 0.0
    ey_ok = 0.0
    for attempt, (ex, ey) in enumerate([(0.0, 0.0), (0.0, 0.015), (0.012, 0.012), (-0.012, 0.012)]):
        if status["ended"]:
            break
        path([mrel(-0.13 + ex, -0.087, -0.064), mrel(-0.105 + ex, -0.054, -0.061), mrel(-0.078 + ex, -0.037 + ey, -0.06),
              mrel(-0.075 + ex, -0.027 + ey, -0.062)], HORIZ, OPEN, final_ptol=0.005, label=tag + "handle" + str(attempt) + "_")
        close_gripper()
        g = grip_now()
        log("handle attempt", tag, attempt, "offset", ex, ey, "gripper", round(g, 3))
        if g > 0.15:
            hooked = True
            ex_ok = ex
            ey_ok = ey
            break
        open_gripper()
        servo(mrel(-0.075 + ex, -0.09, -0.062), HORIZ, OPEN, ptol=0.01, atol=0.1, label=tag + "handle_backout")
    pull = [(-0.098, -0.033), (-0.137, -0.098), (-0.185, -0.153), (-0.231, -0.191), (-0.277, -0.217),
            (-0.324, -0.234), (-0.379, -0.236), (-0.429, -0.228), (-0.463, -0.222), (-0.49, -0.21)]
    for i, (dx, dy) in enumerate(pull):
        servo(mrel(dx + ex_ok, dy + ey_ok, -0.062), HORIZ, CLOSED, ptol=0.02 if i < len(pull) - 1 else 0.01, atol=0.12,
              max_steps=60, label=tag + "pull" + str(i), allow_partial=i >= 7)
    open_gripper()
    servo(mrel(-0.43, -0.28, -0.04), HORIZ, OPEN, ptol=0.02, atol=0.2, label=tag + "backoff")
    return hooked


report["hooked"] = open_door("d1_")
m1 = door_metric("after_pull")
report["door_outside_pts"] = m1
if m1 is not None and m1 < 60 and not status["ended"]:
    log("door does not look open; retrying door sequence")
    report["hooked2"] = open_door("d2_")
    report["door_outside_pts2"] = door_metric("after_retry")

# widen the opening: go around the free edge and push the door's inner face toward the hinge side
servo(mrel(-0.47, -0.37, -0.05), HORIZ, OPEN, ptol=0.02, atol=0.2, label="push_out")
close_gripper()
servo(mrel(-0.40, -0.37, 0.0), TOP_DOWN, CLOSED, ptol=0.02, atol=0.1, label="push_rot")
servo(mrel(-0.25, -0.37, 0.0), TOP_DOWN, CLOSED, ptol=0.02, atol=0.1, label="push_side")
servo(mrel(-0.25, -0.37, -0.12), TOP_DOWN, CLOSED, ptol=0.015, atol=0.1, label="push_down")
servo(mrel(-0.25, -0.20, -0.12), TOP_DOWN, CLOSED, ptol=0.012, atol=0.1, label="push_in")
servo(mrel(-0.33, -0.20, -0.12), TOP_DOWN, CLOSED, ptol=0.015, atol=0.1, label="push0")
servo(mrel(-0.42, -0.20, -0.12), TOP_DOWN, CLOSED, ptol=0.015, atol=0.1, label="push1", allow_partial=True)
servo(mrel(-0.36, -0.20, -0.12), TOP_DOWN, CLOSED, ptol=0.02, atol=0.1, label="push_back")
servo(mrel(-0.30, -0.20, 0.06), TOP_DOWN, CLOSED, ptol=0.02, atol=0.1, label="push_up")
open_gripper()
report["door_outside_pts_push"] = door_metric("after_push")


# ---------------- pick helper ----------------
def pick(rough, label):
    if rough is None:
        log("no rough location for", label)
        return False
    rx, ry, rtop = rough[0], rough[1], rough[2]
    for attempt in range(3):
        if status["ended"]:
            return False
        servo((rx, ry, rtop + 0.20), TOP_DOWN, OPEN, ptol=0.01, atol=0.06, max_steps=100, label=label + "_view")
        best = None
        for o in find_boxes("wrist", want=1):
            d = math.sqrt((o["c"][0] - rx) ** 2 + (o["c"][1] - ry) ** 2)
            if d < 0.04 and (best is None or d < best[0]):
                best = (d, o["c"])
        yaw_q = TOP_DOWN
        if best is not None:
            rx, ry, rtop = best[1][0], best[1][1], best[1][2]
            if best[1][3] < best[1][4]:
                yaw_q = (0.0, 0.70710678, 0.70710678, 0.0)  # fingers along x when the box is narrow in x
        log(label, "attempt", attempt, "grasp center", r3((rx, ry, rtop)), "refined", best is not None, "quat", yaw_q)
        servo((rx, ry, rtop + 0.06), yaw_q, OPEN, ptol=0.008, label=label + "_pre")
        servo((rx, ry, rtop - 0.013 - 0.005 * attempt), yaw_q, OPEN, ptol=0.005, max_steps=60, label=label + "_grasp")
        close_gripper()
        g = grip_now()
        servo((rx, ry, rtop + 0.10), yaw_q, CLOSED, ptol=0.01, label=label + "_lift")
        g2 = grip_now()
        log(label, "gripper after close", round(g, 3), "after lift", round(g2, 3))
        if g2 > 0.15:
            return True
        open_gripper()
    return False


# ---------------- stage 2: butter ----------------
report["butter_held"] = pick(butter0, "butter")
servo(mrel(-0.169, -0.333, -0.089), TOP_DOWN, CLOSED, ptol=0.015, atol=0.1, label="transit")
servo(mrel(-0.169, -0.333, -0.089), HORIZ, CLOSED, ptol=0.01, atol=0.06, label="rotate")
path([mrel(-0.167, -0.227, -0.071), mrel(-0.175, -0.118, -0.054), mrel(-0.178, -0.046, -0.046),
      mrel(-0.172, 0.01, -0.047), mrel(-0.157, 0.029, -0.063)], HORIZ, CLOSED, label="insert_butter")
open_gripper()
path([mrel(-0.155, 0.013, -0.063), mrel(-0.142, -0.059, -0.067), mrel(-0.13, -0.115, -0.072),
      mrel(-0.126, -0.13, 0.064)], HORIZ, OPEN, ptol=0.02, final_ptol=0.015, label="retreat")

# ---------------- stage 3: chocolate ----------------
report["choc_held"] = pick(choc0, "choc")
servo(mrel(-0.17, -0.43, -0.09), TOP_DOWN, CLOSED, ptol=0.015, atol=0.1, label="transit2")
servo(mrel(-0.17, -0.43, -0.09), HORIZ, CLOSED, ptol=0.01, atol=0.06, label="rotate2")
CX = -0.14
path([mrel(CX, -0.33, -0.07), mrel(CX, -0.23, -0.055), mrel(CX, -0.13, -0.05),
      mrel(CX, -0.07, -0.05), mrel(CX, -0.03, -0.055), mrel(CX, -0.03, -0.064)], HORIZ, CLOSED, label="insert_choc")
if not status["ended"]:
    open_gripper()
    hold(OPEN, 10)
    servo(mrel(CX, -0.15, -0.06), HORIZ, OPEN, ptol=0.02, label="retreat2")
if not status["ended"]:
    log("not ended after chocolate placement: pushing deeper")
    close_gripper()
    path([mrel(CX, -0.12, -0.06), mrel(CX, -0.04, -0.06), mrel(CX, 0.0, -0.06)], HORIZ, CLOSED, label="push_choc")
    servo(mrel(CX, -0.15, -0.06), HORIZ, CLOSED, ptol=0.02, label="retreat3")

report["steps_total"] = status["steps"]
report["ended"] = status["ended"]
result = report
