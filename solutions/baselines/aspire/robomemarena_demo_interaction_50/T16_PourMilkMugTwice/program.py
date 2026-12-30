import math

# ---------------- generic tunables (relative offsets / timings only) ----------------
GRASP_BELOW_TOP = 0.04      # grasp point below observed milk top
PREGRASP_UP = 0.12
LIFT_ABOVE_TABLE_TOP = 0.30 # transit height above mug top
POUR_ABOVE_MUG_TOP = 0.28   # tcp height above mug top while pouring
POUR_OFFSET_XY = (0.045, 0.025)  # tcp offset from mug centre (spout swings back over mug)
TILT_DEG = 62.0
HOLD_TILT_TICKS = 45
HOLD_UPRIGHT_TICKS = 15

report = {}
log = []


def note(*args):
    text = " ".join(str(a) for a in args)
    log.append(text)
    print(text)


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


def qaxis(axis, deg):
    h = math.radians(deg) / 2.0
    s = math.sin(h)
    return (math.cos(h), axis[0] * s, axis[1] * s, axis[2] * s)


ctx = get_task_context()
note("language:", ctx.language)
try:
    note("controller:", cam_robomemarena.get_controller_metadata())
except Exception as exc:
    note("controller meta err", exc)
try:
    note("task meta:", cam_robomemarena.get_task_metadata())
except Exception as exc:
    note("task meta err", exc)

state = get_robot_state()
base = state.base_frame
home_pose = state.end_effector_poses["primary"]
home_joints = list(state.joint_positions["primary"])
note("base frame", base, "home eef", home_pose.position, home_pose.quaternion_wxyz)
note("embodiment", state.embodiment, "gripper", state.gripper_positions)


def locate(queries):
    for q in queries:
        found = localize_object(q, camera_name="agentview", target_frame=base)
        n = len(found.point_cloud.points) if found.ok else 0
        note("localize", q, found.ok, n)
        if found.ok and n >= 20:
            pts = found.point_cloud.points
            return q, found, pts
    return None, None, None


def summary(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return {
        "cx": quantile(xs, 0.5), "cy": quantile(ys, 0.5),
        "zlo": quantile(zs, 0.03), "zhi": quantile(zs, 0.97),
        "xlo": quantile(xs, 0.03), "xhi": quantile(xs, 0.97),
        "ylo": quantile(ys, 0.03), "yhi": quantile(ys, 0.97),
    }


mq, milk, milk_pts = locate(("milk carton", "milk box", "milk"))
gq, mug, mug_pts = locate(("red mug", "mug", "cup"))
dq, drainer, drainer_pts = locate(("dish drainer", "bowl drainer", "metal basket", "dish rack"))
if milk is None or mug is None:
    raise ValueError("milk or mug not found")
ms = summary(milk_pts)
gs = summary(mug_pts)
ds = summary(drainer_pts) if drainer is not None else None
note("milk", ms)
note("mug", gs)
note("drainer", ds)
report["milk"] = ms
report["mug"] = gs
report["drainer"] = ds

# top-down canonical orientation in base frame: gripper z down
down = (0.0, 1.0, 0.0, 0.0)


def go(pos, quat, tol=0.01, steps=200, label=""):
    res = move_to_pose(Pose(tuple(pos), quat, base), tolerance=tol, max_steps=steps)
    eef = get_robot_state().end_effector_poses["primary"]
    note("move", label, res.ok, res.status, res.steps_executed, "eef", [round(v, 3) for v in eef.position])
    if not res.ok:
        try:
            note("   err", res.error)
        except Exception:
            pass
    return res


def hold(ticks, grip):
    st = get_robot_state()
    q = st.joint_positions["primary"]
    last = None
    for tick in range(ticks):
        try:
            cmd = ArmCommand("joint_position", q, gripper_position=grip, embodiment=st.embodiment)
        except Exception:
            cmd = ArmCommand("joint_position", q, gripper_position=grip)
        last = step(RobotAction(arms={"primary": cmd}))
        try:
            if last.terminated or last.truncated:
                note("terminated during hold at tick", tick)
                return True
        except Exception:
            pass
    return False


open_gripper()
gx, gy = ms["cx"], ms["cy"]
gz = ms["zhi"] - GRASP_BELOW_TOP
go((gx, gy, gz + PREGRASP_UP), down, 0.01, 250, "pregrasp")
go((gx, gy, gz), down, 0.008, 200, "grasp")
cg = close_gripper()
note("close", cg.ok, cg.status, get_robot_state().gripper_positions)

transit_z = gs["zhi"] + LIFT_ABOVE_TABLE_TOP
go((gx, gy, transit_z), down, 0.015, 250, "lift")

after_q, after, after_pts = locate(("milk carton", "milk box", "milk"))
if after is not None:
    note("milk after lift", summary(after_pts))

px = gs["cx"] + POUR_OFFSET_XY[0]
py = gs["cy"] + POUR_OFFSET_XY[1]
pz = gs["zhi"] + POUR_ABOVE_MUG_TOP
go((px, py, pz), down, 0.01, 250, "above_mug")

tilted = qmul(qaxis((0.0, 1.0, 0.0), -TILT_DEG), down)


def joints_now():
    return list(get_robot_state().joint_positions["primary"])


def servo(q, label, tries=3):
    res = None
    for attempt in range(tries):
        res = move_to_joints(q, tolerance=0.02, max_steps=150)
        note("servo", label, attempt, res.ok, res.status, res.steps_executed)
        st = str(res.status)
        if res.ok or "TERMINATED" in st:
            break
    return res


def reach(pos, quat, label, stored):
    """Reach a pose: replay a stored joint solution if we have one, else IK with fallbacks."""
    if stored.get(label) is not None:
        return servo(stored[label], label)
    res = go(pos, quat, 0.02, 200, label)
    if res.ok or "TIMEOUT" in str(res.status) or "TERMINATED" in str(res.status):
        return res
    # IK failed: try other seeds
    seeds = [joints_now(), home_joints]
    for seed in seeds:
        try:
            ik = solve_ik(Pose(tuple(pos), quat, base), seed_joints=seed)
            note("ik retry", label, ik.ok)
            if ik.ok:
                sol = None
                try:
                    sol = list(ik.joint_positions)
                except Exception:
                    try:
                        sol = list(ik.solution)
                    except Exception:
                        sol = None
                if sol is not None and len(sol) == 7:
                    return servo(sol, label)
        except Exception as exc:
            note("ik retry error", exc)
    # staged: go half way first, then full
    half = qmul(qaxis((0.0, 1.0, 0.0), -TILT_DEG / 2.0), down)
    go(pos, half, 0.03, 150, label + "_half")
    return go(pos, quat, 0.02, 200, label + "_retry")


stored = {}
done = False
for pour in range(3):
    res = reach((px, py, pz), tilted, "tilt", stored)
    if "TERMINATED" in str(res.status):
        done = True
        break
    stored["tilt"] = joints_now()
    done = hold(HOLD_TILT_TICKS, 0.0)
    eef = get_robot_state().end_effector_poses["primary"]
    note("tilted eef", eef.position, eef.quaternion_wxyz)
    if done:
        break
    res = reach((px, py, pz), down, "upright", stored)
    if "TERMINATED" in str(res.status):
        done = True
        break
    stored["upright"] = joints_now()
    done = hold(HOLD_UPRIGHT_TICKS, 0.0)
    if done:
        break

report["terminated_after_pour"] = done
if not done and ds is not None:
    dx, dy = ds["cx"], ds["cy"]
    go((dx, dy, ds["zhi"] + 0.25), down, 0.02, 300, "above_drainer")
    go((dx, dy, ds["zhi"] + 0.10), down, 0.02, 200, "lower_drainer")
    open_gripper()
    hold(20, 1.0)
    go((dx, dy, ds["zhi"] + 0.25), down, 0.02, 200, "retreat")

report["log"] = log
result = report
