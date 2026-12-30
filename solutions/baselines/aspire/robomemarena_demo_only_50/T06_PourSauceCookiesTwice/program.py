import math

# T06 Pour sauce over cookies twice.
# Strategy (from 50 demonstrations): top-down grasp of the sauce bottle, lift, move
# above the cookies, tilt the gripper ~45-50 deg about the base y axis (approach axis
# swings toward +x), hold, return upright, tilt again and hold. Every demo ends ~33
# control steps into the second held tilt, so the program ends holding the 2nd pour.
# All positions are relative to perceived objects; offsets are generic relative
# offsets measured as the demonstrations' mean relative pose.

CAM = "agentview"
report = {"phase": "start"}
log = []


def note(msg):
    print(msg)
    log.append(str(msg))


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 0:
        return 0.0
    idx = int((len(ordered) - 1) * fraction)
    return ordered[idx]


def rpy_to_quat(roll_deg, pitch_deg, yaw_deg):
    # R = Rz(yaw) @ Ry(pitch) @ Rx(roll), returns wxyz
    r = math.radians(roll_deg) * 0.5
    p = math.radians(pitch_deg) * 0.5
    y = math.radians(yaw_deg) * 0.5
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    yq = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return (w, x, yq, z)


def quat_to_xaxis(q):
    w, x, y, z = (float(v) for v in q)
    return (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))


def quat_to_zaxis(q):
    w, x, y, z = (float(v) for v in q)
    return (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))


state0 = get_robot_state()
base_frame = state0.base_frame
try:
    embodiment = state0.embodiment
except Exception:
    embodiment = None
language = ""
try:
    language = str(get_task_context().language)
except Exception:
    language = ""
note("task: " + language)
report["task"] = language

try:
    note("controller: " + str(cam_robomemarena.get_controller_metadata())[:1500])
except Exception as exc:
    note("controller metadata unavailable: " + str(exc))

home_pose = state0.end_effector_poses["primary"]
home_q = home_pose.quaternion_wxyz
hx = quat_to_xaxis(home_q)
hz = quat_to_zaxis(home_q)
note("home pos " + str([round(float(v), 3) for v in home_pose.position]) + " x-axis " + str([round(v, 3) for v in hx]) + " z-axis " + str([round(v, 3) for v in hz]))
# Gripper yaw at home (fingers along base y in demos). Used to express the
# demo-relative offsets / tilt axis in the base frame should it be yawed.
if abs(hz[2]) > 0.8:
    yaw_b = math.degrees(math.atan2(hx[1], hx[0]))
else:
    yaw_b = 0.0
if abs(yaw_b) < 15.0:
    yaw_b = 0.0
note("yaw_b " + str(round(yaw_b, 2)))
cyaw = math.cos(math.radians(yaw_b))
syaw = math.sin(math.radians(yaw_b))


def rot_off(dx, dy):
    return (cyaw * dx - syaw * dy, syaw * dx + cyaw * dy)


def down_quat(tilt_deg=0.0):
    # tilt about the (yaw-corrected) y axis so the approach axis swings toward +x
    return rpy_to_quat(180.0, -tilt_deg, yaw_b)


def mk_pose(pos, tilt_deg=0.0):
    return Pose((float(pos[0]), float(pos[1]), float(pos[2])), down_quat(tilt_deg), base_frame)


def is_done(res):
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


episode_over = [False]


used_steps = [0]


def count_steps(res):
    try:
        used_steps[0] += int(res.steps_executed)
    except Exception:
        pass


def move(pos, tilt_deg=0.0, tol=0.015, steps=300, label="", retry=True):
    if episode_over[0]:
        return None
    target = mk_pose(pos, tilt_deg)
    res = None
    try:
        res = move_to_pose(target, tolerance=tol, max_steps=steps)
    except Exception as exc:
        note("move_to_pose exception " + label + ": " + str(exc))
        return None
    count_steps(res)
    ok = False
    try:
        ok = bool(res.ok)
    except Exception:
        ok = False
    if is_done(res):
        episode_over[0] = True
        note("episode terminated during " + label)
        return res
    if not ok:
        err = ""
        try:
            err = str(res.error)[:300]
        except Exception:
            err = ""
        note("move " + label + " not ok: " + err)
        if not retry or used_steps[0] > 1900:
            return res
        # one retry with looser tolerance (moves accumulate)
        try:
            res2 = move_to_pose(target, tolerance=tol * 2.0, max_steps=steps)
            count_steps(res2)
            if is_done(res2):
                episode_over[0] = True
            if bool(res2.ok):
                res = res2
                ok = True
        except Exception as exc:
            note("retry exception " + label + ": " + str(exc))
    if res is not None and is_done(res):
        episode_over[0] = True
        note("episode terminated during " + label)
    return res


def current_joints():
    st = get_robot_state()
    return list(float(v) for v in st.joint_positions["primary"])


def make_action(joints, grip):
    cmd = None
    if embodiment is not None:
        try:
            cmd = ArmCommand("joint_position", list(joints), gripper_position=grip, embodiment=embodiment)
        except Exception:
            cmd = None
    if cmd is None:
        try:
            cmd = ArmCommand("joint_position", list(joints), gripper_position=grip)
        except Exception:
            cmd = ArmCommand("joint_position", list(joints), grip)
    act = None
    if embodiment is not None:
        try:
            act = RobotAction(arms={"primary": cmd}, embodiment=embodiment)
        except Exception:
            act = None
    if act is None:
        try:
            act = RobotAction(arms={"primary": cmd})
        except Exception:
            act = RobotAction({"primary": cmd})
    return act


def hold(ticks, grip=0.0, label="hold"):
    """Hold the current joint configuration for `ticks` control steps."""
    if episode_over[0]:
        return 0
    joints = current_joints()
    done_ticks = 0
    failed = False
    act = None
    try:
        act = make_action(joints, grip)
    except Exception as exc:
        note("make_action failed: " + str(exc))
        failed = True
    if not failed:
        for tick in range(ticks):
            try:
                sres = step(act)
            except Exception as exc:
                note("step exception in " + label + ": " + str(exc))
                failed = True
                break
            done_ticks += 1
            used_steps[0] += 1
            if is_done(sres):
                episode_over[0] = True
                note("episode terminated during " + label + " tick " + str(tick))
                break
            try:
                if sres.ok is False:
                    note("step not ok in " + label + ": " + str(sres.error)[:200])
                    failed = True
                    break
            except Exception:
                pass
    if failed and not episode_over[0]:
        # fallback: servo to the same joints with an unreachable tolerance
        remaining = ticks - done_ticks
        while remaining > 0 and not episode_over[0]:
            chunk = min(remaining, 100)
            try:
                r = move_to_joints(joints, tolerance=0.00001, max_steps=chunk)
                n = 0
                try:
                    n = int(r.steps_executed)
                except Exception:
                    n = chunk
                used_steps[0] += n
                if is_done(r):
                    episode_over[0] = True
                if n <= 0:
                    break
                remaining -= n
                done_ticks += n
            except Exception as exc:
                note("move_to_joints hold exception: " + str(exc))
                break
    note(label + " ticks " + str(done_ticks))
    return done_ticks


# ---------------------------------------------------------------- perception
def cloud_stats(points):
    pts = [(float(p[0]), float(p[1]), float(p[2])) for p in points]
    n = len(pts)
    if n == 0:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    st = {
        "n": n,
        "pts": pts,
        "cx": quantile(xs, 0.5),
        "cy": quantile(ys, 0.5),
        "cz": quantile(zs, 0.5),
        "zlo": quantile(zs, 0.03),
        "zhi": quantile(zs, 0.97),
        "xext": quantile(xs, 0.95) - quantile(xs, 0.05),
        "yext": quantile(ys, 0.95) - quantile(ys, 0.05),
    }
    st["zext"] = st["zhi"] - st["zlo"]
    return st


def candidates(prompts):
    out = []
    for prompt in prompts:
        try:
            seg = segment_text(CAM, prompt)
        except Exception as exc:
            note("segment_text exception " + prompt + ": " + str(exc))
            continue
        try:
            if not seg.ok:
                continue
            cands = list(seg.segmentations)[:6]
        except Exception:
            continue
        for rank, cand in enumerate(cands):
            score = 0.0
            try:
                score = float(cand.score)
            except Exception:
                score = 0.0
            try:
                pc = mask_to_point_cloud(cand, CAM, target_frame=base_frame)
                st = cloud_stats(pc.points)
            except Exception as exc:
                note("mask_to_point_cloud exception: " + str(exc))
                st = None
            if st is None or st["n"] < 12:
                continue
            st["prompt"] = prompt
            st["score"] = score
            st["rank"] = rank
            out.append(st)
            note("cand " + prompt + " r" + str(rank) + " s=" + str(round(score, 3)) + " n=" + str(st["n"]) + " c=" + str([round(st["cx"], 3), round(st["cy"], 3), round(st["cz"], 3)]) + " ext=" + str([round(st["xext"], 3), round(st["yext"], 3), round(st["zext"], 3)]))
    if len(out) == 0:
        # fallback: the composed localizer (segmentation + projection)
        for prompt in prompts:
            try:
                loc = localize_object(prompt, camera_name=CAM, target_frame=base_frame)
                if not loc.ok:
                    continue
                st = cloud_stats(loc.point_cloud.points)
            except Exception as exc:
                note("localize_object exception " + prompt + ": " + str(exc))
                continue
            if st is None or st["n"] < 12:
                continue
            st["prompt"] = prompt
            st["score"] = 0.5
            st["rank"] = 0
            out.append(st)
            note("loc " + prompt + " n=" + str(st["n"]) + " c=" + str([round(st["cx"], 3), round(st["cy"], 3), round(st["cz"], 3)]) + " ext=" + str([round(st["xext"], 3), round(st["yext"], 3), round(st["zext"], 3)]))
    return out


def remove_outliers(st, radius):
    # keep points within radius (xy) of the median centre, recompute stats
    pts = [p for p in st["pts"] if math.hypot(p[0] - st["cx"], p[1] - st["cy"]) < radius]
    if len(pts) < 10:
        return st
    st2 = cloud_stats(pts)
    for key in ("prompt", "score", "rank"):
        st2[key] = st[key]
    return st2


COOKIE_PROMPTS = ("cookie box", "box of cookies", "cookies", "biscuit box", "small red box", "snack box")
BOTTLE_PROMPTS = ("tomato sauce bottle", "tomato sauce", "sauce bottle", "red and green can", "can", "bottle")


def find_cookies():
    best = None
    for st in candidates(COOKIE_PROMPTS[:3]) or candidates(COOKIE_PROMPTS[3:]):
        st = remove_outliers(st, 0.09)
        # cookies: a flat box lying on the table
        if st["zext"] > 0.035 or st["xext"] > 0.16 or st["yext"] > 0.16:
            continue
        key = st["score"] - 0.05 * st["rank"]
        if best is None or key > best["key"]:
            st["key"] = key
            best = st
    return best


def drop_high(st, height):
    pts = [p for p in st["pts"] if p[2] < st["zlo"] + height]
    if len(pts) < 10:
        return st
    st2 = cloud_stats(pts)
    for key in ("prompt", "score", "rank"):
        st2[key] = st[key]
    return st2


def find_bottle(exclude=None, table_z=None):
    best = None
    for st in candidates(BOTTLE_PROMPTS[:3]) or candidates(BOTTLE_PROMPTS[3:]):
        st = remove_outliers(drop_high(st, 0.16), 0.07)
        # must stand on the table (rejects gripper / held-bottle masks)
        if table_z is not None and st["zlo"] > table_z + 0.04:
            continue
        # bottle: upright, taller than a flat box, narrow
        if st["zext"] < 0.03 or st["xext"] > 0.13 or st["yext"] > 0.13:
            continue
        if exclude is not None and math.hypot(st["cx"] - exclude[0], st["cy"] - exclude[1]) < 0.05:
            continue
        key = st["score"] - 0.05 * st["rank"]
        if best is None or key > best["key"]:
            st["key"] = key
            best = st
    return best


def bottle_center(st):
    # the top cap is fully visible from the elevated camera; its centroid is an
    # unbiased xy centre (the side surface centroid is biased toward the camera)
    top = st["zhi"]
    cap = [p for p in st["pts"] if p[2] > top - 0.008]
    if len(cap) < 5:
        cap = [p for p in st["pts"] if p[2] > top - 0.015]
    if len(cap) < 3:
        return (st["cx"], st["cy"], top)
    xs = [p[0] for p in cap]
    ys = [p[1] for p in cap]
    mx = 0.5 * (quantile(xs, 0.05) + quantile(xs, 0.95))
    my = 0.5 * (quantile(ys, 0.05) + quantile(ys, 0.95))
    return (mx, my, top)


cookies = find_cookies()
if cookies is None:
    raise ValueError("cookies not found")
cookie = (cookies["cx"], cookies["cy"], cookies["cz"])
note("cookie centre " + str([round(v, 3) for v in cookie]))
report["cookie"] = [round(v, 3) for v in cookie]

bottle = find_bottle(exclude=cookie, table_z=cookie[2])
if bottle is None:
    raise ValueError("sauce bottle not found")
bc = bottle_center(bottle)
note("bottle centre " + str([round(v, 3) for v in bc]) + " zlo " + str(round(bottle["zlo"], 3)))
report["bottle"] = [round(v, 3) for v in bc]


# ------------------------------------------------------------ demo-relative offsets
def rel(dx, dy, dz):
    ox, oy = rot_off(dx, dy)
    return (cookie[0] + ox, cookie[1] + oy, cookie[2] + dz)


PRE_TILT = rel(-0.015, 0.015, 0.31)     # upright, just before tilting
POUR = rel(0.037, -0.049, 0.407)        # tilted pour pose (TCP)
BETWEEN = rel(-0.025, 0.003, 0.27)      # upright between the two pours
TRANSIT_Z = cookie[2] + 0.35
POUR_TILT = 50.0


# ------------------------------------------------------------------- grasp
def grasp_bottle(center):
    top = center[2]
    grasp_z = top - 0.034
    floor = bottle["zlo"] + 0.02
    if grasp_z < floor:
        grasp_z = floor
    gx, gy = center[0], center[1]
    note("grasp at " + str([round(gx, 3), round(gy, 3), round(grasp_z, 3)]))
    try:
        count_steps(open_gripper())
    except Exception as exc:
        note("open_gripper exception: " + str(exc))
    move((gx, gy, top + 0.12), 0.0, tol=0.02, label="pregrasp_high")
    move((gx, gy, top + 0.05), 0.0, tol=0.01, label="pregrasp")
    move((gx, gy, grasp_z), 0.0, tol=0.008, label="grasp")
    try:
        cres = close_gripper()
        count_steps(cres)
        note("close_gripper ok=" + str(cres.ok) + " status=" + str(cres.status))
    except Exception as exc:
        note("close_gripper exception: " + str(exc))
    hold(5, 0.0, "grip_settle")
    move((gx, gy, grasp_z + 0.06), 0.0, tol=0.015, label="lift1")
    move((gx, gy, TRANSIT_Z), 0.0, tol=0.02, label="lift2")
    return (gx, gy, grasp_z)


def gripper_width():
    try:
        st = get_robot_state()
        return st.gripper_positions["primary"]
    except Exception:
        pass
    try:
        st = get_robot_state()
        return st.grippers["primary"]
    except Exception:
        return None


grasp_xyz = grasp_bottle(bc)
note("gripper after lift: " + str(gripper_width()))

# verify: is a bottle still standing at the original place?
try:
    left_behind = find_bottle(exclude=cookie, table_z=cookie[2])
    if left_behind is not None:
        lc = bottle_center(left_behind)
        near = math.hypot(lc[0] - bc[0], lc[1] - bc[1]) < 0.05
        on_table = lc[2] < bc[2] + 0.05
        note("post-lift bottle " + str([round(v, 3) for v in lc]) + " near=" + str(near) + " on_table=" + str(on_table))
        if near and on_table:
            report["regrasp"] = True
            note("grasp failed; retrying")
            open_gripper()
            move((lc[0], lc[1], lc[2] + 0.12), 0.0, tol=0.02, label="retry_high")
            again = find_bottle(exclude=cookie, table_z=cookie[2])
            if again is not None:
                bottle = again
                bc = bottle_center(again)
            else:
                bc = lc
            grasp_xyz = grasp_bottle(bc)
except Exception as exc:
    note("verification skipped: " + str(exc))

report["phase"] = "transport"
# transit at height to above the pre-tilt pose, then settle at the pre-tilt pose
move((PRE_TILT[0], PRE_TILT[1], TRANSIT_Z), 0.0, tol=0.02, label="transit")
move(PRE_TILT, 0.0, tol=0.015, label="pre_tilt")


def tilt_path(start, end, a0, a1, n, label):
    for i in range(1, n + 1):
        f = float(i) / n
        pos = (start[0] + (end[0] - start[0]) * f,
               start[1] + (end[1] - start[1]) * f,
               start[2] + (end[2] - start[2]) * f)
        ang = a0 + (a1 - a0) * f
        move(pos, ang, tol=0.015, steps=250, label=label + str(i), retry=(i == n))
        if episode_over[0]:
            return


# ------------------------------------------------------------------ pour 1
report["phase"] = "pour1"
tilt_path(PRE_TILT, POUR, 0.0, POUR_TILT, 4, "tilt1_")
hold(70, 0.0, "pour1_hold")
# ----------------------------------------------------------- back upright
report["phase"] = "upright"
tilt_path(POUR, BETWEEN, POUR_TILT, 0.0, 4, "untilt_")
hold(25, 0.0, "upright_hold")
# ------------------------------------------------------------------ pour 2
report["phase"] = "pour2"
tilt_path(BETWEEN, POUR, 0.0, POUR_TILT, 4, "tilt2_")
note("steps used before final hold: " + str(used_steps[0]))
hold(max(60, min(200, 2450 - used_steps[0])), 0.0, "pour2_hold")

report["phase"] = "done"
report["episode_over_seen"] = episode_over[0]
report["steps_counted"] = used_steps[0]
try:
    fin = get_robot_state().end_effector_poses["primary"]
    report["final_pos"] = [round(float(v), 3) for v in fin.position]
    report["final_zaxis"] = [round(v, 3) for v in quat_to_zaxis(fin.quaternion_wxyz)]
except Exception:
    pass
report["log"] = log[-60:]
result = report
