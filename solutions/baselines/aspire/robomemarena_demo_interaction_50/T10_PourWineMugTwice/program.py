# v03_camera_dir: v02 + visible-surface centre correction along the observed camera->object direction.
# v02_cloud_filter: v01 + reject stray cloud points far from the object median before quantiles.
# v01_fast_servo: short capped joint servos verified by EE pose error; step() with embodiment. grasp wine bottle with a horizontal side grasp, carry it beside the mug,
# tilt 90 deg so the mouth is over the mug, untilt, tilt again.
import math

report = {}


def log(key, value):
    report[key] = value
    print(key, value)


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]


def mat_to_quat(m):
    # m: rows; returns wxyz
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2][1] - m[1][2]) / s
        y = (m[0][2] - m[2][0]) / s
        z = (m[1][0] - m[0][1]) / s
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        w = (m[2][1] - m[1][2]) / s
        x = 0.25 * s
        y = (m[0][1] + m[1][0]) / s
        z = (m[0][2] + m[2][0]) / s
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        w = (m[0][2] - m[2][0]) / s
        x = (m[0][1] + m[1][0]) / s
        y = 0.25 * s
        z = (m[1][2] + m[2][1]) / s
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        w = (m[1][0] - m[0][1]) / s
        x = (m[0][2] + m[2][0]) / s
        y = (m[1][2] + m[2][1]) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / n, x / n, y / n, z / n)


def cols_to_quat(cx, cy, cz):
    m = [[cx[0], cy[0], cz[0]], [cx[1], cy[1], cz[1]], [cx[2], cy[2], cz[2]]]
    return mat_to_quat(m)


def slerp(q0, q1, t):
    d = sum(a * b for a, b in zip(q0, q1))
    if d < 0:
        q1 = tuple(-v for v in q1)
        d = -d
    if d > 0.9995:
        q = tuple(a + t * (b - a) for a, b in zip(q0, q1))
    else:
        th = math.acos(d)
        s0 = math.sin((1 - t) * th) / math.sin(th)
        s1 = math.sin(t * th) / math.sin(th)
        q = tuple(s0 * a + s1 * b for a, b in zip(q0, q1))
    n = math.sqrt(sum(v * v for v in q))
    return tuple(v / n for v in q)


ctx = get_task_context()
log("language", ctx.language)
try:
    log("controller", dict(cam_robomemarena.get_controller_metadata()))
except Exception as exc:
    log("controller_err", str(exc))
try:
    log("task_meta", dict(cam_robomemarena.get_task_metadata()))
except Exception as exc:
    log("task_meta_err", str(exc))

state = get_robot_state()
base = state.base_frame
ee0 = state.end_effector_poses["primary"]
log("base_frame", base)
log("ee0", [list(ee0.position), list(ee0.quaternion_wxyz), ee0.frame])
log("joints0", list(state.joint_positions["primary"]))

cam_pos = None
try:
    obs = get_observation()
    cams = obs.cameras
    log("camera_names", list(cams.keys()))
    av = cams["agentview"]
    try:
        cam_pos = [float(v) for v in av.camera_pose.position]
        log("agentview_cam_pos", cam_pos)
    except Exception as exc:
        log("cam_pose_err", str(exc))
    try:
        log("av_attrs", str(av)[:600])
    except Exception:
        pass
except Exception as exc:
    log("obs_err", str(exc))


def locate(queries):
    for q in queries:
        found = localize_object(q, camera_name="agentview", target_frame=base)
        n = len(found.point_cloud.points) if found.ok else 0
        print("localize", q, found.ok, n)
        if found.ok and n >= 20:
            return q, found
    return None, None


bq, bottle = locate(("wine bottle", "dark green bottle", "bottle"))
mq, mug = locate(("mug", "coffee mug", "cup"))
if bottle is None or mug is None:
    raise ValueError("perception failed")

def filter_cloud(pts, radius, zspan):
    mxv = quantile((p[0] for p in pts), 0.5)
    myv = quantile((p[1] for p in pts), 0.5)
    mzv = quantile((p[2] for p in pts), 0.5)
    kept = [p for p in pts
            if (p[0] - mxv) ** 2 + (p[1] - myv) ** 2 < radius * radius and abs(p[2] - mzv) < zspan]
    return kept if len(kept) >= 20 else list(pts)


bp = filter_cloud(bottle.point_cloud.points, 0.06, 0.15)
mp = filter_cloud(mug.point_cloud.points, 0.10, 0.15)
log("cloud_sizes", [len(bottle.point_cloud.points), len(bp), len(mug.point_cloud.points), len(mp)])
for name, pts in (("bottle", bp), ("mug", mp)):
    log(name + "_q", [[round(quantile((p[i] for p in pts), f), 4) for i in range(3)] for f in (0.02, 0.1, 0.5, 0.9, 0.98)])

# Visible surface faces the camera (camera is on the +x side of the table, looking back at the robot).
b_lo = quantile((p[2] for p in bp), 0.03)
b_hi = quantile((p[2] for p in bp), 0.98)
b_h = b_hi - b_lo
b_width = quantile((p[1] for p in bp), 0.95) - quantile((p[1] for p in bp), 0.05)
b_r = max(0.012, min(0.03, 0.5 * b_width))


def away_from_camera(x, y, dist):
    # the cloud is the camera-facing surface; push the centre estimate away from the camera
    if cam_pos is None:
        return x - dist, y
    dx = x - cam_pos[0]
    dy = y - cam_pos[1]
    n = math.sqrt(dx * dx + dy * dy)
    if n < 1e-6:
        return x, y
    return x + dist * dx / n, y + dist * dy / n


bx, by = away_from_camera(quantile((p[0] for p in bp), 0.5), quantile((p[1] for p in bp), 0.5), b_r)
log("bottle_est", [bx, by, b_lo, b_hi, b_r])

m_top = quantile((p[2] for p in mp), 0.98)
m_width = quantile((p[1] for p in mp), 0.95) - quantile((p[1] for p in mp), 0.05)
mx, my = away_from_camera(quantile((p[0] for p in mp), 0.5),
                          0.5 * (quantile((p[1] for p in mp), 0.1) + quantile((p[1] for p in mp), 0.9)), 0.015)
log("mug_est", [mx, my, m_top, m_width])

# Orientations (base frame assumed axis-aligned with the table frame).
# grasp: approach (z) along +y, gripper x pointing down, fingers close along x.
q_grasp = cols_to_quat((0, 0, -1), (-1, 0, 0), (0, 1, 0))
# pour: rotate grasp by -90 deg about x -> approach down, bottle mouth along +y.
q_pour = cols_to_quat((0, -1, 0), (-1, 0, 0), (0, 0, -1))


def P(x, y, z, q):
    return Pose((x, y, z), q, base)


def pose_err(pose):
    ee = get_robot_state().end_effector_poses["primary"]
    dp = math.sqrt(sum((a - b) ** 2 for a, b in zip(ee.position, pose.position)))
    d = abs(sum(a * b for a, b in zip(ee.quaternion_wxyz, pose.quaternion_wxyz)))
    ang = 2.0 * math.acos(min(1.0, d))
    return dp, ang, ee


def servo(pose, tol=0.01, steps=20, label="", tries=3):
    cur = get_robot_state().joint_positions["primary"]
    ik = solve_ik(pose, seed_joints=list(cur))
    if not ik.ok:
        print("IK fail", label, ik.error)
        return False
    target = list(ik.joint_positions)
    ok = False
    used = 0
    for attempt in range(tries):
        res = move_to_joints(target, tolerance=0.02, max_steps=steps)
        used += res.steps_executed
        dp, ang, ee = pose_err(pose)
        if dp < tol and ang < 0.05:
            ok = True
            break
    print("servo", label, ok, used, round(dp, 4), round(ang, 3), [round(v, 3) for v in ee.position])
    return ok


def move_path(start, end, q0, q1, n, tol=0.015, steps=15, label=""):
    ok = True
    for i in range(1, n + 1):
        t = i / float(n)
        pos = tuple(a + t * (b - a) for a, b in zip(start, end))
        ok = servo(P(pos[0], pos[1], pos[2], slerp(q0, q1, t)), tol=tol, steps=steps, label=label + str(i), tries=1 if i < n else 3) and ok
    return ok


open_gripper()
grasp_z = b_lo + 0.25 * b_h
above_z = b_hi + 0.12
cur = get_robot_state().end_effector_poses["primary"]
start = tuple(cur.position)
q_start = tuple(cur.quaternion_wxyz)
# go above the bottle, rotating into the side-grasp orientation
move_path(start, (bx, by, above_z), q_start, q_grasp, 4, label="pre")
servo(P(bx, by, above_z, q_grasp), tol=0.01, steps=25, label="pre_final")
# descend vertically
move_path((bx, by, above_z), (bx, by, grasp_z), q_grasp, q_grasp, 4, label="desc")
servo(P(bx, by, grasp_z, q_grasp), tol=0.008, steps=25, label="grasp_final")
g = close_gripper()
log("close", [g.ok, g.steps_executed])
try:
    log("gripper_after_close", str(get_robot_state().gripper_positions))
except Exception as exc:
    log("gripper_state_err", str(exc))

lift_z = grasp_z + 0.28
move_path((bx, by, grasp_z), (bx, by, lift_z), q_grasp, q_grasp, 3, label="lift")

# pour location: bottle mouth (b_hi above the grasp point) over the mug centre
L = b_hi - grasp_z
pour_x = mx
pour_y = my - L
pour_z = m_top + 0.12
log("pour_target", [pour_x, pour_y, pour_z, L])
move_path((bx, by, lift_z), (pour_x, pour_y, pour_z + 0.02), q_grasp, q_grasp, 4, label="transit")
servo(P(pour_x, pour_y, pour_z, q_grasp), tol=0.01, steps=25, label="pour_ready")


def hold(n):
    st = get_robot_state()
    j = list(st.joint_positions["primary"])
    for k in range(n):
        try:
            step(RobotAction(arms={"primary": ArmCommand("joint_position", j, gripper_position=0.0, embodiment=st.embodiment)}))
        except Exception as exc:
            print("hold step err", exc)
            move_to_joints(j, tolerance=0.005, max_steps=n)
            return


for rep in range(2):
    move_path((pour_x, pour_y, pour_z), (pour_x, pour_y, pour_z), q_grasp, q_pour, 6, label="tilt%d_" % rep)
    ee = get_robot_state().end_effector_poses["primary"]
    log("tilted_%d" % rep, [list(ee.position), list(ee.quaternion_wxyz)])
    hold(40)
    move_path((pour_x, pour_y, pour_z), (pour_x, pour_y, pour_z), q_pour, q_grasp, 6, label="untilt%d_" % rep)
    hold(15)

ee = get_robot_state().end_effector_poses["primary"]
log("final_ee", [list(ee.position), list(ee.quaternion_wxyz)])
result = report
