# ShellGameTouch: remember where the ball is at reset, wait for the cups to come down,
# then touch (press onto) the cup that covers the ball.
import math

report = {"stage": "start", "log": []}


def log(msg):
    print(msg)
    report["log"].append(str(msg))


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    return ordered[int((len(ordered) - 1) * fraction)]


def result_done(res):
    for name in ("terminated", "truncated", "done"):
        try:
            if name == "terminated" and bool(res.terminated):
                return True
            if name == "truncated" and bool(res.truncated):
                return True
            if name == "done" and bool(res.done):
                return True
        except Exception:
            pass
    return False


def result_steps(res):
    try:
        return int(res.steps_executed)
    except Exception:
        return 0


def result_status(res):
    try:
        return str(res.status)
    except Exception:
        return "?"


def ee_pose():
    st = get_robot_state()
    return st.end_effector_poses["primary"]


last_ee = [None]


def ee_pos():
    try:
        p = ee_pose().position
        last_ee[0] = (float(p[0]), float(p[1]), float(p[2]))
    except Exception as exc:
        log("robot state read failed: %s" % exc)
    return last_ee[0]


def cloud_points(mask, camera, frame):
    try:
        pc = mask_to_point_cloud(mask, camera, target_frame=frame)
        return [(float(q[0]), float(q[1]), float(q[2])) for q in pc.points]
    except Exception as exc:
        log("cloud failed %s frame=%s: %s" % (camera, frame, exc))
    try:
        pc = mask_to_point_cloud(mask, camera, target_frame=get_robot_state().base_frame)
        return [(float(q[0]), float(q[1]), float(q[2])) for q in pc.points]
    except Exception as exc:
        log("cloud failed %s base frame: %s" % (camera, exc))
        return []


def candidates(camera, prompt):
    try:
        found = segment_text(camera, prompt)
    except Exception as exc:
        log("segment_text error %s %s: %s" % (camera, prompt, exc))
        return []
    try:
        if not found.ok:
            return []
        return list(found.segmentations)[:8]
    except Exception:
        return []


def summarize(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    return {
        "n": len(points),
        "center": (quantile(xs, 0.5), quantile(ys, 0.5), quantile(zs, 0.5)),
        "xr": quantile(xs, 0.95) - quantile(xs, 0.05),
        "yr": quantile(ys, 0.95) - quantile(ys, 0.05),
        "zr": quantile(zs, 0.95) - quantile(zs, 0.05),
        "zlo": quantile(zs, 0.05),
        "zhi": quantile(zs, 0.95),
    }


def find_ball(camera, frame):
    """Small, compact red object; returns (center, summary) or None."""
    best = None
    for prompt in ("red ball", "small red ball", "red sphere", "red dot"):
        for cand in candidates(camera, prompt):
            pts = cloud_points(cand, camera, frame)
            if len(pts) < 3:
                continue
            s = summarize(pts)
            size = max(s["xr"], s["yr"], s["zr"])
            log("ball cand %s '%s' n=%d center=%s size=%.3f" % (camera, prompt, s["n"], str(s["center"]), size))
            if size > 0.06:
                continue
            if best is None or size < best[1]:
                best = (s, size)
        if best is not None:
            return best[0]
    return None


def find_cups(camera, frame, floor_z):
    """Return list of point lists for tall cup-like objects standing on the table.
    floor_z: observed ball height; a cup must reach down near it (rejects the gripper)."""
    cups = []
    for prompt in ("red cup", "cup", "red mug", "mug"):
        for cand in candidates(camera, prompt):
            pts = cloud_points(cand, camera, frame)
            if len(pts) < 20:
                continue
            s = summarize(pts)
            if s["zr"] < 0.03 or s["xr"] > 0.3 or s["yr"] > 0.3:
                continue
            if floor_z is not None and s["zlo"] > floor_z + 0.04:
                continue
            cups.append(pts)
        if cups:
            return cups
    return cups


def solve_joints(position, quat, frame, seed):
    pose = Pose(tuple(position), tuple(quat), frame)
    try:
        ik = solve_ik(pose, seed_joints=seed)
    except Exception as exc:
        log("solve_ik exception: %s" % exc)
        return None
    try:
        if not ik.ok:
            log("solve_ik not ok: %s" % str(ik.error))
            return None
    except Exception:
        pass
    try:
        return [float(v) for v in ik.joint_positions]
    except Exception:
        pass
    try:
        return [float(v) for v in ik.solution]
    except Exception:
        pass
    return None


state = {"steps": 0, "done": False}
STEP_BUDGET = 30


def drive(joints, max_steps, tolerance=0.01):
    if state["done"]:
        return None
    left = STEP_BUDGET - state["steps"]
    if left <= 0:
        return None
    try:
        res = move_to_joints(joints, tolerance=tolerance, max_steps=min(max_steps, left))
    except Exception as exc:
        log("move_to_joints exception: %s" % exc)
        return None
    state["steps"] += result_steps(res)
    if result_done(res):
        state["done"] = True
        log("episode terminal after %d steps" % state["steps"])
    return res


def dist(a, b):
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))


try:
    ctx = get_task_context()
    report["language"] = str(ctx.language)
    log("language: %s" % ctx.language)
except Exception as exc:
    log("context error: %s" % exc)

try:
    log("controller: %s" % str(cam_mikasa.get_controller_metadata()))
except Exception as exc:
    log("controller meta error: %s" % exc)

rs = get_robot_state()
pose0 = rs.end_effector_poses["primary"]
frame = pose0.frame
quat = tuple(float(v) for v in pose0.quaternion_wxyz)
start = ee_pos()
joints0 = [float(v) for v in rs.joint_positions["primary"]]
log("ee frame=%s start=%s quat=%s" % (frame, str(start), str(quat)))

# ---- 1. Where is the ball (visible only during the cue)? ----
ball = None
front_ball = find_ball("front", frame)
wrist_ball = find_ball("wrist", frame)
if front_ball is not None and wrist_ball is not None:
    fc = front_ball["center"]
    wc = wrist_ball["center"]
    if math.sqrt((fc[0] - wc[0]) ** 2 + (fc[1] - wc[1]) ** 2) < 0.04:
        ball = tuple(0.5 * (fc[i] + wc[i]) for i in range(3))
    else:
        ball = fc
elif front_ball is not None:
    ball = front_ball["center"]
elif wrist_ball is not None:
    ball = wrist_ball["center"]
report["ball"] = ball
log("ball estimate: %s (front=%s wrist=%s)" % (
    str(ball),
    str(front_ball["center"] if front_ball else None),
    str(wrist_ball["center"] if wrist_ball else None)))

# ---- 2. Wait for the cups (cue commands are zeroed), drifting laterally above the ball ----
cups = []
if ball is not None:
    lateral = solve_joints((ball[0], ball[1], start[2]), quat, frame, joints0)
else:
    lateral = None
for wait_tick in range(9):
    cups = find_cups("front", frame, ball[2] if ball is not None else None)
    if cups:
        break
    if lateral is not None:
        res = drive(lateral, 1, tolerance=0.002)
        log("wait tick %d status=%s steps=%d" % (wait_tick, result_status(res) if res else None, state["steps"]))
    else:
        break
    if state["done"]:
        break
log("cups found: %d after %d steps" % (len(cups), state["steps"]))

if ball is None and cups:
    # Cue was missed: no information, choose the cup nearest the scene centre line.
    centers = [summarize(c)["center"] for c in cups]
    centers.sort(key=lambda c: abs(c[1]))
    ball = (centers[0][0], centers[0][1], quantile([p[2] for p in cups[0]], 0.05))
    log("no ball seen; guessing cup at %s" % str(ball))

if ball is None:
    raise ValueError("ball never localized")

# ---- 3. Height of the cup covering the ball ----
near = []
for pts in cups:
    for p in pts:
        if math.sqrt((p[0] - ball[0]) ** 2 + (p[1] - ball[1]) ** 2) < 0.05:
            near.append(p)
top_z = None
if len(near) >= 10:
    top_z = quantile([p[2] for p in near], 0.95)
if top_z is None or top_z - ball[2] < 0.02 or top_z - ball[2] > 0.3:
    log("cup top unusable (%s); falling back to relative estimate" % str(top_z))
    top_z = None
report["cup_top_z"] = top_z
target_xy = (ball[0], ball[1])
log("target xy=%s top_z=%s" % (str(target_xy), str(top_z)))

# ---- 4. Hover above the cup, then press down onto it ----
if top_z is not None:
    hover_z = top_z + 0.035
    press_z = top_z - 0.03
else:
    hover_z = ball[2] + 0.15
    press_z = ball[2] + 0.02

seed = [float(v) for v in get_robot_state().joint_positions["primary"]]
hover = (target_xy[0], target_xy[1], hover_z)
hover_j = solve_joints(hover, quat, frame, seed)
if hover_j is None:
    hover = (target_xy[0], target_xy[1], hover_z + 0.03)
    hover_j = solve_joints(hover, quat, frame, seed)
if hover_j is not None:
    for hop in range(10):
        if state["done"] or state["steps"] >= STEP_BUDGET:
            break
        res = drive(hover_j, 2, tolerance=0.01)
        here = ee_pos()
        if here is None:
            break
        log("hover hop %d ee=%s err=%.3f steps=%d" % (hop, str(here), dist(here, hover), state["steps"]))
        if res is None or dist(here, hover) < 0.025:
            break
else:
    log("no IK for hover")

press = (target_xy[0], target_xy[1], press_z)
press_j = solve_joints(press, quat, frame, hover_j if hover_j is not None else seed)
if press_j is not None:
    last_z = start[2]
    if ee_pos() is not None:
        last_z = ee_pos()[2]
    stalls = 0
    for hop in range(8):
        if state["done"] or state["steps"] >= STEP_BUDGET:
            break
        res = drive(press_j, 1, tolerance=0.005)
        here = ee_pos()
        if here is None:
            break
        log("press hop %d ee=%s steps=%d" % (hop, str(here), state["steps"]))
        if res is None:
            break
        if last_z - here[2] < 0.003:
            stalls += 1
        last_z = here[2]
        if stalls >= 3:
            break
else:
    log("no IK for press")

# If not finished, lift slightly and press again with whatever budget remains.
if not state["done"] and state["steps"] < STEP_BUDGET and press_j is not None and hover_j is not None:
    for retry in range(3):
        if state["done"] or state["steps"] >= STEP_BUDGET:
            break
        drive(hover_j, 2, tolerance=0.01)
        drive(press_j, 3, tolerance=0.005)
        log("retry %d ee=%s steps=%d" % (retry, str(ee_pos()), state["steps"]))

report["stage"] = "finished"
report["steps"] = state["steps"]
report["terminal_seen"] = state["done"]
result = report
