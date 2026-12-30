# v02_prompts: high-confidence SAM prompts (can / silver box), skip probe, stop on episode end.
# (from v01) correct visible-surface centre bias toward the camera; prompt probe logging.
# (from v00) grasp sauce bottle top-down, pour over frypan twice (tilt ~48 deg about
# gripper y), then drop into bowl drainer. All object positions from perception.
import math

report = {}

def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    return ordered[int((len(ordered) - 1) * fraction)]

def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)

def qaxis(axis, deg):
    h = math.radians(deg) / 2.0
    s = math.sin(h)
    return (math.cos(h), axis[0] * s, axis[1] * s, axis[2] * s)

def zaxis(q):
    w, x, y, z = q
    return (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))

ctx = get_task_context()
report["language"] = ctx.language
print("LANG", ctx.language)
try:
    print("TASKMETA", dict(cam_robomemarena.get_task_metadata()))
except Exception as exc:
    print("TASKMETA err", exc)
try:
    print("CTRLMETA", dict(cam_robomemarena.get_controller_metadata()))
except Exception as exc:
    print("CTRLMETA err", exc)

state = get_robot_state()
base = state.base_frame
ee0 = state.end_effector_poses["primary"]
print("BASE", base, "EE0", ee0.position, ee0.quaternion_wxyz, "zaxis", zaxis(ee0.quaternion_wxyz))
print("JOINTS0", state.joint_positions["primary"])
try:
    print("GRIP0", state.gripper_positions)
except Exception as exc:
    print("GRIP0 err", exc)

def locate(queries):
    for q in queries:
        found = localize_object(q, camera_name="agentview", target_frame=base)
        n = len(found.point_cloud.points) if found.ok else 0
        print("LOC", q, found.ok, n)
        if found.ok and n >= 20:
            return found
    return None

bottle = locate(("can", "red can", "tomato sauce bottle", "bottle"))
pan = locate(("frying pan", "frypan", "pan"))
drainer = locate(("silver box", "dish rack", "bowl drainer", "metal basket"))
if bottle is None or pan is None:
    raise ValueError("localization failed")

bp = bottle.point_cloud.points
med = (quantile([p[0] for p in bp], 0.5), quantile([p[1] for p in bp], 0.5))
# The agentview camera sees only the camera-facing half of the bottle, so the cloud median is
# biased toward the camera horizontally. Shift back by ~0.75 radius, radius from the spread
# perpendicular to the camera direction.
cam_pos = get_observation().cameras["agentview"].camera_pose.position
ux = float(cam_pos[0]) - med[0]
uy = float(cam_pos[1]) - med[1]
un = math.sqrt(ux * ux + uy * uy)
ux, uy = ux / un, uy / un
perp = [(-uy) * p[0] + ux * p[1] for p in bp]
radius = 0.5 * (quantile(perp, 0.97) - quantile(perp, 0.03))
radius = max(0.015, min(0.05, radius))
b_center = (med[0] - 0.75 * radius * ux, med[1] - 0.75 * radius * uy)
report["bottle_med"] = [round(v, 4) for v in med]
report["bottle_radius"] = round(radius, 4)
report["bottle_center"] = [round(v, 4) for v in b_center]
b_top = quantile([p[2] for p in bp], 0.95)
b_low = quantile([p[2] for p in bp], 0.05)
pp = pan.point_cloud.points
pan_c = (quantile([p[0] for p in pp], 0.5), quantile([p[1] for p in pp], 0.5), quantile([p[2] for p in pp], 0.5))
pan_low = quantile([p[2] for p in pp], 0.05)
print("BOTTLE", b_center, "top", b_top, "low", b_low, "geom", bottle.geometry.pose.position, bottle.geometry.extents)
print("PAN", pan_c, "low", pan_low, "geom", pan.geometry.pose.position, pan.geometry.extents)
if drainer is not None:
    dp = drainer.point_cloud.points
    dr_c = (quantile([p[0] for p in dp], 0.5), quantile([p[1] for p in dp], 0.5))
    dr_top = quantile([p[2] for p in dp], 0.95)
    print("DRAINER", dr_c, "top", dr_top, "geom", drainer.geometry.pose.position, drainer.geometry.extents)

down = ee0.quaternion_wxyz
table_z = pan_low
grasp_z = max(b_top - 0.03, table_z + 0.03)

open_gripper()
pre = Pose((b_center[0], b_center[1], grasp_z + 0.15), down, base)
r = move_to_pose(pre, tolerance=0.02, max_steps=300)
print("PRE", r.ok, r.status)
# log-only: wrist-camera estimate of the bottle centre from above
try:
    wl = localize_object("can", camera_name="wrist", target_frame=base)
    if wl.ok and len(wl.point_cloud.points) >= 20:
        wp = wl.point_cloud.points
        report["wrist_bottle"] = [round(quantile([p[0] for p in wp], 0.5), 4), round(quantile([p[1] for p in wp], 0.5), 4), round(quantile([p[2] for p in wp], 0.95), 4), len(wp)]
except Exception as exc:
    report["wrist_bottle"] = str(exc)[:100]
r = move_to_pose(Pose((b_center[0], b_center[1], grasp_z), down, base), tolerance=0.01, max_steps=300)
print("GRASP", r.ok, r.status)
r = close_gripper()
report["grip_closed"] = round(float(get_robot_state().gripper_positions["primary"]), 3)

lift_z = table_z + 0.36
r = move_to_pose(Pose((b_center[0], b_center[1], lift_z), down, base), tolerance=0.02, max_steps=300)
report["grip_lifted"] = round(float(get_robot_state().gripper_positions["primary"]), 3)

# pour orientation: rotate about local y so gripper z tilts toward +x
tilt_a = qmul(down, qaxis((0.0, 1.0, 0.0), 48.0))
tilt_b = qmul(down, qaxis((0.0, 1.0, 0.0), -48.0))
tilt = tilt_a if zaxis(tilt_a)[0] > zaxis(tilt_b)[0] else tilt_b
print("TILT zaxis", zaxis(tilt))

above_pan = Pose((pan_c[0] + 0.035, pan_c[1] - 0.07, pan_low + 0.30), down, base)
pour_pose = Pose((pan_c[0] + 0.055, pan_c[1] - 0.06, pan_low + 0.32), tilt, base)

ended = False
for k in range(2):
    if ended:
        break
    r = move_to_pose(above_pan, tolerance=0.02, max_steps=300)
    print("ABOVE_PAN", k, r.ok, r.status)
    r = move_to_pose(pour_pose, tolerance=0.02, max_steps=300)
    if r.terminated or r.truncated:
        ended = True
        report["ended_in_pour"] = k
        break
    st = get_robot_state()
    sr = None
    for tick in range(40):
        try:
            cmd = ArmCommand("joint_position", st.joint_positions["primary"], gripper_position=0.0, embodiment=st.embodiment)
        except Exception:
            cmd = ArmCommand("joint_position", st.joint_positions["primary"], gripper_position=0.0)
        sr = step(RobotAction(arms={"primary": cmd}))
        if sr.terminated or sr.truncated:
            ended = True
            report["ended_in_pour"] = k
            break
    if ended:
        break
    r = move_to_pose(above_pan, tolerance=0.02, max_steps=300)
    report["grip_after_pour" + str(k)] = round(float(get_robot_state().gripper_positions["primary"]), 3)

if drainer is not None and not ended:
    r = move_to_pose(Pose((dr_c[0], dr_c[1], dr_top + 0.20), down, base), tolerance=0.02, max_steps=300)
    print("ABOVE_DR", r.ok, r.status)
    r = move_to_pose(Pose((dr_c[0], dr_c[1], dr_top + 0.10), down, base), tolerance=0.02, max_steps=300)
    print("LOWER_DR", r.ok, r.status)
    open_gripper()

report["done"] = True
result = report
