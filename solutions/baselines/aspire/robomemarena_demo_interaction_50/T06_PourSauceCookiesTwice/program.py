import math

# v01: v00 with redaction-safe log keys (the recorder redacts any key containing "cookie"); behaviour unchanged.
# Every pose below comes from runtime perception plus generic relative offsets/tilt angles.

report = {"events": []}


def log(key, value):
    report[key] = value
    print("LOG", key, value)


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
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


def rot_y(deg):
    h = math.radians(deg) / 2.0
    return (math.cos(h), 0.0, math.sin(h), 0.0)


def fmt(p):
    return [round(float(v), 4) for v in p]


ctx = get_task_context()
log("language", ctx.language)
try:
    log("controller", cam_robomemarena.get_controller_metadata())
except Exception as exc:
    log("controller_error", str(exc))
try:
    log("task_meta", cam_robomemarena.get_task_metadata())
except Exception as exc:
    log("task_meta_error", str(exc))

state = get_robot_state()
base = state.base_frame
ee0 = state.end_effector_poses["primary"]
home_q = tuple(float(v) for v in ee0.quaternion_wxyz)
log("base_frame", base)
log("ee_home", {"pos": fmt(ee0.position), "q": fmt(home_q), "frame": ee0.frame})
try:
    log("gripper0", state.gripper_positions)
except Exception as exc:
    log("gripper0_error", str(exc))
log("embodiment", state.embodiment)


def locate(prompts, camera="agentview"):
    for prompt in prompts:
        try:
            found = localize_object(prompt, camera_name=camera, target_frame=base)
        except Exception as exc:
            print("locate exception", prompt, exc)
            continue
        n = 0
        if found.ok:
            n = len(found.point_cloud.points)
        print("locate", camera, prompt, found.ok, n)
        if found.ok and n >= 20:
            return prompt, found
    return None, None


def summarize(found):
    pts = found.point_cloud.points
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return {
        "n": len(pts),
        "x": [round(quantile(xs, f), 4) for f in (0.05, 0.5, 0.95)],
        "y": [round(quantile(ys, f), 4) for f in (0.05, 0.5, 0.95)],
        "z": [round(quantile(zs, f), 4) for f in (0.02, 0.5, 0.98)],
    }


def top_center(found, band=0.012):
    pts = found.point_cloud.points
    zs = [float(p[2]) for p in pts]
    ztop = quantile(zs, 0.97)
    sel = [p for p in pts if float(p[2]) >= ztop - band]
    if len(sel) < 5:
        sel = pts
    cx = sum(float(p[0]) for p in sel) / len(sel)
    cy = sum(float(p[1]) for p in sel) / len(sel)
    return cx, cy, ztop


BOTTLE_PROMPTS = ("tomato sauce bottle", "sauce bottle", "ketchup bottle", "bottle")
COOKIE_PROMPTS = ("cookies", "cookie box", "box of cookies", "biscuits")
DRAINER_PROMPTS = ("bowl drainer", "dish drainer", "dish rack", "metal basket")

bp, bottle = locate(BOTTLE_PROMPTS)
cp, cookies = locate(COOKIE_PROMPTS)
dp, drainer = locate(DRAINER_PROMPTS)
if bottle is None:
    raise ValueError("bottle not found")
if cookies is None:
    raise ValueError("cookies not found")
log("bottle", {"prompt": bp, "summary": summarize(bottle)})
log("pour_target", {"prompt": cp, "summary": summarize(cookies)})
if drainer is not None:
    log("drainer", {"prompt": dp, "summary": summarize(drainer)})

bx, by, btop = top_center(bottle)
bzs = [float(p[2]) for p in bottle.point_cloud.points]
bbot = quantile(bzs, 0.02)
log("bottle_top_center", fmt((bx, by, btop, bbot)))

cpts = cookies.point_cloud.points
cx = quantile((p[0] for p in cpts), 0.5)
cy = quantile((p[1] for p in cpts), 0.5)
cz = quantile((p[2] for p in cpts), 0.9)
log("pour_target_center", fmt((cx, cy, cz)))


def pose(x, y, z, q=home_q):
    return Pose((float(x), float(y), float(z)), tuple(q), base)


def go(name, target, tol=0.015, steps=300, strategy=None):
    if strategy is None:
        res = move_to_pose(target, tolerance=tol, max_steps=steps)
    else:
        res = move_to_pose(target, tolerance=tol, max_steps=steps, strategy=strategy)
    st = get_robot_state()
    ee = st.end_effector_poses["primary"]
    info = {
        "ok": bool(res.ok),
        "steps": res.steps_executed,
        "target": fmt(target.position),
        "reached": fmt(ee.position),
        "q": fmt(ee.quaternion_wxyz),
    }
    try:
        info["status"] = str(res.status)
    except Exception:
        pass
    if not res.ok:
        try:
            info["error"] = str(res.error)
        except Exception:
            pass
    try:
        info["terminated"] = bool(res.terminated)
    except Exception:
        pass
    report["events"].append({name: info})
    print("MOVE", name, info)
    return res


def hold(n, grip):
    st = get_robot_state()
    joints = list(st.joint_positions["primary"])
    last = None
    for tick in range(n):
        try:
            cmd = ArmCommand("joint_position", joints, gripper_position=grip, embodiment=st.embodiment)
        except Exception:
            cmd = ArmCommand("joint_position", joints, gripper_position=grip)
        last = step(RobotAction(arms={"primary": cmd}))
        try:
            if last.terminated or last.truncated:
                print("HOLD terminal at tick", tick)
                return last
        except Exception:
            pass
    return last


# ---------------- grasp ----------------
r = open_gripper()
print("open", r.ok, r.steps_executed)
pre = pose(bx, by, btop + 0.15)
go("pregrasp", pre)

# refine with the wrist camera from directly above
wp, wfound = locate(BOTTLE_PROMPTS, camera="wrist")
if wfound is not None:
    wx, wy, wtop = top_center(wfound)
    log("wrist_bottle", {"prompt": wp, "top_center": fmt((wx, wy, wtop)), "summary": summarize(wfound)})
    if abs(wx - bx) < 0.04 and abs(wy - by) < 0.04:
        bx, by = wx, wy
        go("pregrasp_refined", pose(bx, by, btop + 0.15))

height = btop - bbot
grasp_z = max(bbot + 0.025, btop - 0.035)
log("grasp_z", fmt((grasp_z, height)))
go("grasp_mid", pose(bx, by, grasp_z + 0.06))
go("grasp", pose(bx, by, grasp_z), tol=0.01)
r = close_gripper()
print("close", r.ok, r.steps_executed)
st = get_robot_state()
try:
    log("gripper_after_close", st.gripper_positions)
except Exception:
    pass

go("lift", pose(bx, by, grasp_z + 0.25))

# ---------------- pour twice ----------------
TILT = 50.0
tilt_q = qmul(rot_y(-TILT), home_q)
up_xyz = (cx - 0.03, cy, cz + 0.28)
tilt_xyz = (cx + 0.04, cy - 0.05, cz + 0.44)

go("above_target", pose(up_xyz[0], up_xyz[1], up_xyz[2]), tol=0.02)
for k in range(2):
    go("tilt_%d" % k, pose(tilt_xyz[0], tilt_xyz[1], tilt_xyz[2], tilt_q), tol=0.02)
    h = hold(60, 0.0)
    st = get_robot_state()
    log("tilt_%d_state" % k, {"pos": fmt(st.end_effector_poses["primary"].position),
                              "q": fmt(st.end_effector_poses["primary"].quaternion_wxyz)})
    go("upright_%d" % k, pose(up_xyz[0], up_xyz[1], up_xyz[2]), tol=0.02)
    hold(10, 0.0)

# ---------------- place into drainer ----------------
if drainer is not None:
    dpts = drainer.point_cloud.points
    dx = quantile((p[0] for p in dpts), 0.5)
    dy = quantile((p[1] for p in dpts), 0.5)
    dtop = quantile((p[2] for p in dpts), 0.95)
    log("drainer_center", fmt((dx, dy, dtop)))
    go("above_drainer", pose(dx, dy, dtop + 0.25), tol=0.02)
    go("into_drainer", pose(dx, dy, dtop + 0.08), tol=0.02)
    open_gripper()
    hold(15, 1.0)
    go("retreat", pose(dx, dy, dtop + 0.25), tol=0.03)

result = report
