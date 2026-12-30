import math

report = {"log": []}


def log(*args):
    s = " ".join(str(a) for a in args)
    print(s)
    report["log"].append(s[:400])


ctx = get_task_context()
log("language:", ctx.language)
try:
    cmeta = cam_mikasa.get_controller_metadata()
    for key in cmeta:
        print("CTRL", key, "=", cmeta[key])
except Exception as exc:
    log("controller meta err", exc)
try:
    log("task meta:", cam_mikasa.get_task_metadata())
except Exception as exc:
    log("task meta err", exc)

state = get_robot_state()
base = state.base_frame
log("base frame", base, "embodiment", state.embodiment)
ee0 = state.end_effector_poses["primary"]
quat0 = tuple(float(v) for v in ee0.quaternion_wxyz)
log("ee0", list(ee0.position), quat0, ee0.frame)
try:
    log("joints0", list(state.joint_positions["primary"]))
except Exception as exc:
    log("joint read err", exc)


def median(vals):
    s = sorted(vals)
    return s[len(s) // 2] if s else None


def quant(vals, q):
    s = sorted(vals)
    return s[int((len(s) - 1) * q)] if s else None


def cloud_pts(seg_or_mask, cam="front"):
    pc = mask_to_point_cloud(seg_or_mask, cam, target_frame=base)
    return [(float(p[0]), float(p[1]), float(p[2])) for p in pc.points]


# ---------- 1. find the ball while the cue is shown ----------
ball = None
ball_seg = None
for prompt in ("red ball", "small red ball", "red sphere"):
    seg = segment_text("front", prompt)
    if not seg.ok:
        log("seg fail", prompt)
        continue
    best = None
    for cand in seg.segmentations[:5]:
        try:
            x1, y1, x2, y2 = (float(v) for v in cand.box_xyxy)
        except Exception:
            continue
        area = (x2 - x1) * (y2 - y1)
        log("ball cand", prompt, round(float(cand.score), 3), [round(x1), round(y1), round(x2), round(y2)])
        if area > 900:
            continue
        if best is None or float(cand.score) > float(best.score):
            best = cand
    if best is not None:
        pts = cloud_pts(best)
        if len(pts) >= 3:
            ball = (median([p[0] for p in pts]), median([p[1] for p in pts]), median([p[2] for p in pts]))
            ball_seg = best
            log("ball", prompt, ball, "npts", len(pts))
            break
if ball is None:
    raise ValueError("ball not found")
ball_z0 = ball[2]


# ---------- stepping helpers ----------
step_count = [0]
done = [False]
cmd_form = [None]


EMB = state.embodiment
JOINT_NAMES = None
try:
    JOINT_NAMES = list(state.joint_names["primary"])
except Exception as exc:
    log("joint_names err", exc)
log("joint names", JOINT_NAMES)
forms = ["mtj"]


def cur_joints():
    return [float(v) for v in get_robot_state().joint_positions["primary"]]


def check_term(res):
    try:
        if bool(res.terminated):
            done[0] = True
    except Exception:
        pass
    try:
        if bool(res.truncated):
            done[0] = True
    except Exception:
        pass


def do_step(joints, grip):
    j = [float(v) for v in joints]
    while forms:
        form = forms[0]
        try:
            if form == "traj":
                traj = Trajectory([j], 0.05, JOINT_NAMES, "interpolation", False, cur_joints(),
                                  arm="primary", gripper_positions=[grip], embodiment=EMB)
                res = execute_trajectory(traj)
            else:
                res = move_to_joints(j, tolerance=0.001, max_steps=1)
        except Exception as exc:
            log("step form", form, "raised", exc)
            forms.pop(0)
            continue
        n = 0
        try:
            n = int(res.steps_executed)
        except Exception:
            pass
        if n == 0 and not res.ok:
            log("step form", form, "failed", res.error)
            forms.pop(0)
            continue
        step_count[0] += max(n, 1)
        check_term(res)
        return res
    raise ValueError("no working step form")


def ik_for(pos, seed=None):
    pose = Pose(tuple(float(v) for v in pos), quat0, base)
    r = solve_ik(pose) if seed is None else solve_ik(pose, seed_joints=seed)
    if not r.ok:
        log("ik fail", pos, r.error)
        return None
    return list(r.joint_positions)


def tcp():
    return tuple(float(v) for v in get_robot_state().end_effector_poses["primary"].position)


def cups_present():
    pts = cloud_pts(ball_seg)
    if len(pts) < 3:
        return False
    zm = median([p[2] for p in pts])
    return zm - ball_z0 > 0.02


# ---------- 2. wait for cups while moving above the ball ----------
hover = (ball[0], ball[1], ball_z0 + 0.15)
hover_j = ik_for(hover)
if hover_j is None:
    raise ValueError("hover ik failed")

GRIP_CLOSED = 0.0
cup_top = None
cup_xy = None
max_wait = 12
while not done[0] and step_count[0] < max_wait:
    if cups_present():
        log("cups present at step", step_count[0])
        break
    do_step(hover_j, GRIP_CLOSED)
    log("wait step", step_count[0], "tcp", [round(v, 3) for v in tcp()])

# ---------- 3. localize the cup over the ball ----------
best_cup = None
best_d = None
for prompt in ("red cup", "red mug", "cup"):
    seg = segment_text("front", prompt)
    if not seg.ok:
        continue
    for cand in seg.segmentations[:6]:
        pts = cloud_pts(cand)
        if len(pts) < 20:
            continue
        top = quant([p[2] for p in pts], 0.97)
        toppts = [p for p in pts if p[2] > top - 0.012]
        cx = median([p[0] for p in toppts])
        cy = median([p[1] for p in toppts])
        d = math.hypot(cx - ball[0], cy - ball[1])
        log("cup cand", prompt, round(float(cand.score), 3), "c", round(cx, 3), round(cy, 3), "top", round(top, 3), "d", round(d, 3), "n", len(pts))
        if d < 0.08 and top - ball_z0 > 0.03 and (best_d is None or d < best_d):
            best_d = d
            best_cup = (cx, cy, top)
    if best_cup is not None:
        break

if best_cup is None:
    log("cup not localized; using ball xy and fallback height")
    best_cup = None
if best_cup is None:
    # no cup top measured: hover above the ball and press toward the ball height;
    # the covering cup stops the hand on contact
    cx, cy, top = ball[0], ball[1], ball_z0 + 0.03
    hover_top = ball_z0 + 0.12
else:
    cx, cy, top = best_cup
    hover_top = top + 0.04
# target xy: blend toward ball xy (ball is under the cup centre)
tx = 0.5 * (cx + ball[0])
ty = 0.5 * (cy + ball[1])
log("target cup", tx, ty, top)

above = (tx, ty, hover_top)
press = (tx, ty, top - 0.03)
above_j = ik_for(above, hover_j)
press_j = ik_for(press, above_j)
if above_j is None or press_j is None:
    raise ValueError("touch ik failed")

phase = "above"
while not done[0] and step_count[0] < 40:
    p = tcp()
    if phase == "above" and math.hypot(p[0] - tx, p[1] - ty) < 0.015:
        phase = "press"
        log("switch to press at step", step_count[0])
    do_step(above_j if phase == "above" else press_j, GRIP_CLOSED)
    log("step", step_count[0], phase, "tcp", [round(v, 3) for v in tcp()])

report["ball"] = ball
report["cup"] = best_cup
report["steps"] = step_count[0]
report["final_tcp"] = tcp()
result = report
