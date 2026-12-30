# T19_SauceMilkJuiceCabinet -- v05_lower_transit
# Sequential pick-and-place of the objects named in the instruction, from the
# cabinet they stand on (cabinet1) to the top of the other cabinet (cabinet2).
#
# Perception:
#   * agentview + "cabinet" prompt  -> both cabinet top surfaces (height, xy bounds)
#   * wrist camera looking straight down from above cabinet1 + generic prompts
#     ("object", "box", "bottle") -> instance masks of the remaining objects
#   * identity of each instance from its colours (SAM text labels are unreliable
#     for these small products): milk = red carton, orange juice = orange/yellow
#     carton, tomato sauce = dark lid seen from above; joint assignment over the
#     objects that are still on cabinet1.
# Motion: top-down grasps with PyRoki IK + joint interpolation, staged through
# high waypoints; gripper yaw chosen from neighbour clearance.
import math

BUDGET_STEPS = 2500
STATE = {"steps": 0, "terminated": False, "moves": 0, "events": [], "placed": []}


def note(msg):
    print(msg)
    if len(STATE["events"]) < 300:
        STATE["events"].append(str(msg)[:300])


def stop_episode(reason):
    raise ValueError("STOP_EPISODE " + str(reason))


def is_stop(exc):
    return "STOP_EPISODE" in str(exc)


# ---------------------------------------------------------------- utilities
def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = int(round((len(ordered) - 1) * fraction))
    return ordered[max(0, min(len(ordered) - 1, index))]


def median(values):
    return quantile(values, 0.5)


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_norm(q):
    n = math.sqrt(sum(v * v for v in q))
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    return tuple(v / n for v in q)


def quat_to_matrix(q):
    w, x, y, z = quat_norm(q)
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def wrap_angle(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


# ---------------------------------------------------------------- robot state
def robot_state():
    return get_robot_state()


def ee_pose():
    st = robot_state()
    pose = st.end_effector_poses["primary"]
    pos = tuple(float(v) for v in pose.position)
    quat = tuple(float(v) for v in pose.quaternion_wxyz)
    return pos, quat


def gripper_reading():
    st = robot_state()
    try:
        g = st.gripper_positions["primary"]
        try:
            return [float(v) for v in g]
        except Exception:
            return float(g)
    except Exception:
        pass
    try:
        g = st.grippers["primary"]
        try:
            return float(g.position)
        except Exception:
            return str(g)[:120]
    except Exception:
        pass
    return None


def result_steps(res):
    if res is None:
        return 0
    try:
        return int(res.steps_executed)
    except Exception:
        return 0


def result_ok(res):
    if res is None:
        return False
    try:
        return bool(res.ok)
    except Exception:
        return False


def result_error(res):
    if res is None:
        return "none"
    text = ""
    try:
        text = str(res.status)
    except Exception:
        text = ""
    try:
        text = text + " | " + str(res.error)[:400]
    except Exception:
        pass
    return text


def check_terminal(res):
    flags = []
    for probe in range(2):
        try:
            if probe == 0:
                value = res.terminated
            else:
                value = res.truncated
            flags.append(value is True)
        except Exception:
            pass
    if any(flags):
        STATE["terminated"] = True
        note("episode reported terminal flags " + str(flags) + " after " + str(STATE["steps"]) + " steps")
        stop_episode("terminated")


def account(res, label):
    n = result_steps(res)
    STATE["steps"] += n
    STATE["moves"] += 1
    if res is not None:
        check_terminal(res)
    if STATE["steps"] >= BUDGET_STEPS - 5:
        STATE["terminated"] = True
        stop_episode("step budget exhausted")
    return n


# ---------------------------------------------------------------- frames / orientation
INIT_STATE = robot_state()
BASE = INIT_STATE.base_frame
try:
    HOME_JOINTS = [float(v) for v in INIT_STATE.joint_positions["primary"]]
except Exception:
    HOME_JOINTS = None
HOME_POS, HOME_QUAT = ee_pose()
HOME_R = quat_to_matrix(HOME_QUAT)
HOME_YAW = math.atan2(HOME_R[1][0], HOME_R[0][0])
REF_YAW = round(HOME_YAW / (math.pi / 2)) * (math.pi / 2)
note("base_frame=" + str(BASE) + " home_pos=" + str([round(v, 4) for v in HOME_POS]) +
     " home_quat=" + str([round(v, 4) for v in HOME_QUAT]) + " home_zaxis=" +
     str([round(HOME_R[i][2], 3) for i in range(3)]) + " home_yaw=" + str(round(HOME_YAW, 3)))


# Pure top-down gripper (z axis straight down) when the home pose is already close to it;
# otherwise keep the home tilt and only rotate about the base z axis.
CANONICAL = HOME_R[2][2] < -0.95


def detect_wrist_camera():
    names = []
    try:
        obs = get_observation()
        try:
            names = [str(k) for k in obs.cameras.keys()]
        except Exception:
            names = [str(k) for k in obs.cameras]
    except Exception as exc:
        note("camera listing failed: " + str(exc)[:120])
    note("cameras: " + str(names))
    for n in names:
        if "wrist" in n.lower() or "eye_in_hand" in n.lower() or "hand" in n.lower():
            return n
    return "wrist"


WRIST = detect_wrist_camera()


def orientation_for_yaw(yaw):
    if CANONICAL:
        return quat_norm((0.0, math.cos(yaw / 2), math.sin(yaw / 2), 0.0))
    delta = wrap_angle(yaw - HOME_YAW)
    qz = (math.cos(delta / 2), 0.0, 0.0, math.sin(delta / 2))
    return quat_norm(quat_mul(qz, HOME_QUAT))


def finger_axis(yaw):
    r = quat_to_matrix(orientation_for_yaw(yaw))
    ux, uy = r[0][1], r[1][1]
    n = math.sqrt(ux * ux + uy * uy) or 1.0
    return (ux / n, uy / n)


def camera_axis(yaw):
    r = quat_to_matrix(orientation_for_yaw(yaw))
    ux, uy = r[0][0], r[1][0]
    n = math.sqrt(ux * ux + uy * uy) or 1.0
    return (ux / n, uy / n)


def yaw_candidates():
    a = REF_YAW
    b1 = a + math.pi / 2
    b2 = a - math.pi / 2
    # the perpendicular option nearest to the home wrist angle
    b = b1 if abs(wrap_angle(b1 - HOME_YAW)) < abs(wrap_angle(b2 - HOME_YAW)) else b2
    return [a, b]


# ---------------------------------------------------------------- motion
def move_once(pos, quat, tol, max_steps, strategy):
    pose = Pose(tuple(float(v) for v in pos), tuple(float(v) for v in quat), BASE)
    try:
        if strategy is None:
            res = move_to_pose(pose, tolerance=tol, max_steps=max_steps)
        else:
            res = move_to_pose(pose, tolerance=tol, max_steps=max_steps, strategy=strategy)
    except Exception as exc:
        if is_stop(exc):
            raise
        note("move_to_pose raised: " + str(exc)[:300])
        return None
    return res


def extract_joints(ik):
    for probe in range(3):
        try:
            if probe == 0:
                raw = ik.joint_positions
            elif probe == 1:
                raw = ik.solution
            else:
                raw = ik.joints
            try:
                raw = raw["primary"]
            except Exception:
                pass
            vals = [float(v) for v in raw]
            if len(vals) >= 7:
                return vals[:7]
        except Exception:
            pass
    return None


def move_ik_fallback(pos, quat, tol):
    pose = Pose(tuple(float(v) for v in pos), tuple(float(v) for v in quat), BASE)
    try:
        ik = solve_ik(pose)
    except Exception as exc:
        note("solve_ik raised: " + str(exc)[:200])
        return False
    if not result_ok(ik):
        note("solve_ik failed: " + result_error(ik))
        return False
    joints = extract_joints(ik)
    if joints is None:
        note("IK result has no joint field")
        return False
    for rep in range(3):
        try:
            res = move_to_joints(joints, tolerance=0.01, max_steps=150)
        except Exception as exc:
            if is_stop(exc):
                raise
            note("move_to_joints raised: " + str(exc)[:200])
            return False
        account(res, "joints")
        cur, cq = ee_pose()
        if dist3(cur, pos) <= tol:
            return True
    return dist3(ee_pose()[0], pos) <= tol * 2


def goto(pos, yaw, tol=0.01, label="", max_steps=300, holding=False):
    quat = orientation_for_yaw(yaw)
    steps_before = STATE["steps"]
    reached = False
    accept = tol * 1.5 + 0.004
    for attempt in range(2):
        res = move_once(pos, quat, tol, max_steps, None)
        account(res, label)
        cur, cq = ee_pose()
        err = dist3(cur, pos)
        if err <= accept:
            reached = True
            break
        text = result_error(res)
        note("goto " + label + " attempt " + str(attempt) + " ok=" + str(result_ok(res)) +
             " err=" + str(round(err, 4)) + " steps=" + str(result_steps(res)) + " " + text[:300])
        if "max_steps" in text and result_steps(res) == 0:
            max_steps = max_steps * 2
    if not reached:
        reached = move_ik_fallback(pos, quat, accept + 0.004)
    if not reached and not holding:
        # a stretched configuration poisons the IK seed: reset at home, then retry once
        note("goto " + label + " failed; resetting at home")
        home_reset()
        res = move_once(pos, quat, tol, max_steps, None)
        account(res, label + "-after-home")
        reached = dist3(ee_pose()[0], pos) <= accept + 0.004
    cur, cq = ee_pose()
    note("goto " + label + " target=" + str([round(v, 3) for v in pos]) + " reached=" +
         str([round(v, 3) for v in cur]) + " ok=" + str(reached) + " used=" + str(STATE["steps"] - steps_before) +
         " total=" + str(STATE["steps"]))
    return reached


SAFE = {"joints": None}


def current_joints():
    try:
        return [float(v) for v in robot_state().joint_positions["primary"]]
    except Exception:
        return None


def home_reset():
    # prefer the recorded high configuration above home; the low home pose sits
    # between the cabinet tops and a servo path to it can sweep through them
    if SAFE["joints"] is not None:
        for rep in range(3):
            try:
                res = move_to_joints(SAFE["joints"], tolerance=0.01, max_steps=150)
            except Exception as exc:
                if is_stop(exc):
                    raise
                note("move_to_joints(safe) raised: " + str(exc)[:200])
                break
            account(res, "safe")
            if result_ok(res):
                return True
        return False
    for rep in range(3):
        try:
            res = go_home()
        except Exception as exc:
            if is_stop(exc):
                raise
            note("go_home raised: " + str(exc)[:200])
            return False
        account(res, "home")
        if dist3(ee_pose()[0], HOME_POS) < 0.02:
            return True
    return False


def ik_position_error(ik):
    try:
        diag = ik.diagnostics
        for key in diag:
            if "position_error" in str(key):
                return float(diag[key])
    except Exception:
        pass
    return None


def reachable(pos, yaw):
    pose = Pose(tuple(float(v) for v in pos), orientation_for_yaw(yaw), BASE)
    ik = None
    try:
        ik = solve_ik(pose, seed_joints=HOME_JOINTS)
    except Exception:
        try:
            ik = solve_ik(pose)
        except Exception as exc:
            note("reachability IK raised: " + str(exc)[:150])
            return True
    if not result_ok(ik):
        return False
    err = ik_position_error(ik)
    if err is not None and err > 0.004:
        return False
    return True


def highest_reachable(x, y, yaw, levels):
    for z in levels:
        if reachable((x, y, z), yaw):
            return z
    return levels[-1]


def goto_path(pos, yaw, tol=0.015, label="", seg=0.25, holding=False):
    """Straight-line Cartesian path split into segments of at most `seg` metres."""
    cur, cq = ee_pose()
    d = dist3(cur, pos)
    n = int(math.ceil(d / seg)) if d > seg else 1
    ok = True
    for i in range(1, n + 1):
        f = float(i) / n
        wp = (cur[0] + (pos[0] - cur[0]) * f, cur[1] + (pos[1] - cur[1]) * f, cur[2] + (pos[2] - cur[2]) * f)
        last = i == n
        ok = goto(wp, yaw, tol if last else max(tol, 0.03), label + "#" + str(i), 300, holding)
    return ok


def gripper(open_it):
    try:
        res = open_gripper() if open_it else close_gripper()
    except Exception as exc:
        if is_stop(exc):
            raise
        note("gripper call raised: " + str(exc)[:200])
        return None
    account(res, "gripper")
    note(("open" if open_it else "close") + " gripper ok=" + str(result_ok(res)) + " steps=" +
         str(result_steps(res)) + " reading=" + str(gripper_reading()))
    return res


# ---------------------------------------------------------------- perception
def seg_candidates(camera, prompt):
    try:
        found = segment_text(camera, prompt)
    except Exception as exc:
        note("segment_text raised " + camera + "/" + prompt + ": " + str(exc)[:200])
        return []
    try:
        if not bool(found.ok):
            return []
    except Exception:
        pass
    try:
        return list(found.segmentations)
    except Exception:
        return []


def cand_score(c):
    try:
        return float(c.score)
    except Exception:
        return 0.0


def cand_box(c):
    try:
        return [float(v) for v in c.box_xyxy]
    except Exception:
        return None


def to_rgb_list(colors):
    out = []
    try:
        for c in colors:
            out.append((float(c[0]), float(c[1]), float(c[2])))
    except Exception:
        return None
    if not out:
        return None
    mx = max(max(c) for c in out)
    if mx > 1.5:
        out = [(c[0] / 255.0, c[1] / 255.0, c[2] / 255.0) for c in out]
    return out


IMAGE_CACHE = {}


def camera_image(camera):
    if camera in IMAGE_CACHE:
        return IMAGE_CACHE[camera]
    img = None
    try:
        obs = get_observation(camera_names=[camera])
        frame = obs.cameras[camera]
        for probe in range(4):
            try:
                if probe == 0:
                    img = frame.rgb
                elif probe == 1:
                    img = frame.image
                elif probe == 2:
                    img = frame.color
                else:
                    img = frame["rgb"]
                if img is not None:
                    break
            except Exception:
                img = None
    except Exception as exc:
        note("get_observation failed: " + str(exc)[:200])
    IMAGE_CACHE[camera] = img
    return img


def colors_from_image(c, camera):
    img = camera_image(camera)
    if img is None:
        return None
    mask = None
    for probe in range(3):
        try:
            if probe == 0:
                mask = c.mask
            elif probe == 1:
                mask = c.mask_array
            else:
                mask = c.segmentation
            if mask is not None:
                break
        except Exception:
            mask = None
    if mask is None:
        return None
    box = cand_box(c)
    try:
        h = len(mask)
        w = len(mask[0])
    except Exception:
        return None
    if box is None:
        x1, y1, x2, y2 = 0, 0, w - 1, h - 1
    else:
        x1 = max(0, int(box[0]) - 1)
        y1 = max(0, int(box[1]) - 1)
        x2 = min(w - 1, int(box[2]) + 1)
        y2 = min(h - 1, int(box[3]) + 1)
    out = []
    try:
        for r in range(y1, y2 + 1):
            mrow = mask[r]
            irow = img[r]
            for col in range(x1, x2 + 1):
                if mrow[col]:
                    px = irow[col]
                    out.append((float(px[0]), float(px[1]), float(px[2])))
    except Exception as exc:
        note("image colour extraction failed: " + str(exc)[:150])
        return None
    return to_rgb_list(out)


def cand_cloud(c, camera):
    pc = None
    try:
        pc = mask_to_point_cloud(c, camera, target_frame=BASE)
    except Exception as exc:
        try:
            pc = mask_to_point_cloud(c.mask, camera, target_frame=BASE)
        except Exception as exc2:
            note("mask_to_point_cloud failed: " + str(exc)[:150])
            return None, None
    try:
        raw = pc.points
        pts = [(float(p[0]), float(p[1]), float(p[2])) for p in raw]
    except Exception as exc:
        note("point cloud unreadable: " + str(exc)[:150])
        return None, None
    colors = None
    for probe in range(3):
        try:
            if probe == 0:
                colors = pc.colors
            elif probe == 1:
                colors = pc.rgb
            else:
                colors = pc.point_colors
            if colors is not None:
                colors = to_rgb_list(colors)
                if colors is not None and len(colors) == len(pts):
                    break
                colors = None
        except Exception:
            colors = None
    if colors is None:
        colors = colors_from_image(c, camera)
    return pts, colors


def colour_features(colors):
    if not colors:
        return None
    red = 0
    orange = 0
    dark = 0
    for (r, g, b) in colors:
        mx = max(r, g, b)
        mn = min(r, g, b)
        v = mx
        s = (mx - mn) / mx if mx > 1e-6 else 0.0
        d = mx - mn
        if d < 1e-6:
            h = 0.0
        elif mx == r:
            h = 60.0 * (((g - b) / d) % 6.0)
        elif mx == g:
            h = 60.0 * ((b - r) / d + 2.0)
        else:
            h = 60.0 * ((r - g) / d + 4.0)
        if v < 0.25:
            dark += 1
        if (h < 15.0 or h > 340.0) and s > 0.5 and v > 0.3:
            red += 1
        elif 15.0 <= h < 70.0 and s > 0.45 and v > 0.4:
            orange += 1
    n = float(len(colors))
    return {"red": red / n, "orange": orange / n, "dark": dark / n}


def describe_object(pts, colors, support_z):
    zs = [p[2] for p in pts]
    zt = quantile(zs, 0.95)
    top = [p for p in pts if p[2] > zt - 0.02]
    if len(top) < 8:
        return None
    body_idx = [i for i in range(len(pts)) if pts[i][2] > support_z + 0.015]
    body = [pts[i] for i in body_idx]
    if len(body) < 8:
        return None
    xs = [p[0] for p in body]
    ys = [p[1] for p in body]
    info = {
        "x": median([p[0] for p in top]),
        "y": median([p[1] for p in top]),
        "zt": zt,
        "ext_x": quantile(xs, 0.95) - quantile(xs, 0.05),
        "ext_y": quantile(ys, 0.95) - quantile(ys, 0.05),
        "n": len(body),
        "feat": None,
    }
    if colors is not None and len(colors) == len(pts):
        info["feat"] = colour_features([colors[i] for i in body_idx])
    elif colors is not None:
        info["feat"] = colour_features(colors)
    return info


def detect_objects(camera, support, prompts):
    """Instances standing on `support` (a cabinet dict) seen from `camera`."""
    sz = support["top"]
    found = []
    for prompt in prompts:
        for c in seg_candidates(camera, prompt)[:6]:
            pts, colors = cand_cloud(c, camera)
            if not pts or len(pts) < 15:
                continue
            info = describe_object(pts, colors, sz)
            if info is None:
                continue
            rise = info["zt"] - sz
            inside = (support["lo"][0] - 0.04 <= info["x"] <= support["hi"][0] + 0.04 and
                      support["lo"][1] - 0.04 <= info["y"] <= support["hi"][1] + 0.04)
            good = (0.03 <= rise <= 0.13 and 0.02 <= info["ext_x"] <= 0.085 and
                    0.02 <= info["ext_y"] <= 0.085 and inside)
            info["score"] = cand_score(c)
            info["prompt"] = prompt
            if not good:
                continue
            info["quality"] = min(info["ext_x"], 0.06) * min(info["ext_y"], 0.06)
            merged = False
            for other in found:
                if dist2((info["x"], info["y"]), (other["x"], other["y"])) < 0.03:
                    merged = True
                    if info["quality"] > other["quality"] + 1e-5:
                        for key in list(info.keys()):
                            other[key] = info[key]
                    break
            if not merged:
                found.append(info)
        if len(found) >= 3 and prompt != prompts[0]:
            break
    for info in found:
        note("  obj@" + camera + " xy=(" + str(round(info["x"], 3)) + "," + str(round(info["y"], 3)) +
             ") rise=" + str(round(info["zt"] - sz, 3)) + " ext=(" + str(round(info["ext_x"], 3)) + "," +
             str(round(info["ext_y"], 3)) + ") n=" + str(info["n"]) + " feat=" +
             str(dict((k, round(v, 2)) for k, v in info["feat"].items()) if info["feat"] else None) +
             " " + info["prompt"] + ":" + str(round(info["score"], 2)))
    return found


def detect_cabinets():
    cabinets = []
    for prompt in ("cabinet", "black cabinet", "wooden cabinet", "nightstand", "drawer cabinet"):
        for c in seg_candidates("agentview", prompt)[:5]:
            pts, colors = cand_cloud(c, "agentview")
            if not pts or len(pts) < 150:
                continue
            zs = [p[2] for p in pts]
            zt = quantile(zs, 0.97)
            top = [p for p in pts if p[2] > zt - 0.012]
            if len(top) < 60:
                continue
            xs = [p[0] for p in top]
            ys = [p[1] for p in top]
            lo = (quantile(xs, 0.03), quantile(ys, 0.03))
            hi = (quantile(xs, 0.97), quantile(ys, 0.97))
            ex = hi[0] - lo[0]
            ey = hi[1] - lo[1]
            if ex < 0.10 or ey < 0.10 or ex > 0.55 or ey > 0.55:
                continue
            cab = {"top": zt, "lo": lo, "hi": hi, "cx": (lo[0] + hi[0]) / 2, "cy": (lo[1] + hi[1]) / 2,
                   "score": cand_score(c), "prompt": prompt, "n": len(top)}
            dup = False
            for other in cabinets:
                if dist2((cab["cx"], cab["cy"]), (other["cx"], other["cy"])) < 0.12:
                    dup = True
                    break
            if not dup:
                cabinets.append(cab)
        pairs = 0
        for i in range(len(cabinets)):
            for j in range(i + 1, len(cabinets)):
                if abs(cabinets[i]["top"] - cabinets[j]["top"]) < 0.06:
                    pairs += 1
        if pairs >= 1:
            break
    for cab in cabinets:
        note("cabinet " + cab["prompt"] + ":" + str(round(cab["score"], 2)) + " top=" + str(round(cab["top"], 3)) +
             " lo=" + str([round(v, 3) for v in cab["lo"]]) + " hi=" + str([round(v, 3) for v in cab["hi"]]) +
             " n=" + str(cab["n"]))
    return cabinets


# ---------------------------------------------------------------- identity
def identity_kind(name):
    text = name.lower()
    if "milk" in text:
        return "red"
    if "juice" in text or "orange" in text:
        return "orange"
    if "sauce" in text or "ketchup" in text or "tomato" in text:
        return "darktop"
    return "unknown"


def identity_score(info, kind):
    f = info["feat"]
    if f is None:
        return 0.0
    red = f["red"]
    org = f["orange"]
    if kind == "red":
        return red - org
    if kind == "orange":
        return org - red
    if kind == "darktop":
        return f["dark"] * 0.5 - 2.0 * (red + org)
    return 0.0


def permutations(items, k):
    if k == 0:
        return [[]]
    out = []
    for i in range(len(items)):
        rest = items[:i] + items[i + 1:]
        for tail in permutations(rest, k - 1):
            out.append([items[i]] + tail)
    return out


def choose_target(objs, remaining_names, target_name):
    """Joint colour assignment of the remaining objects to detected instances."""
    if not objs:
        return None
    have_colour = all(o["feat"] is not None for o in objs)
    kinds = [identity_kind(n) for n in remaining_names]
    if have_colour and "unknown" not in kinds:
        k = min(len(kinds), len(objs))
        best = None
        best_score = -1e9
        idx = list(range(len(objs)))
        for perm in permutations(idx, k):
            s = 0.0
            for j in range(k):
                s += identity_score(objs[perm[j]], kinds[j])
            if s > best_score:
                best_score = s
                best = perm
        tpos = remaining_names.index(target_name)
        if best is not None and tpos < len(best):
            chosen = objs[best[tpos]]
            note("colour assignment " + str(remaining_names) + " -> " +
                 str([(round(objs[b]["x"], 3), round(objs[b]["y"], 3)) for b in best]) + " score=" + str(round(best_score, 3)))
            return chosen
        # target fell outside the assignment: take its best individual match
        kind = identity_kind(target_name)
        ranked = sorted([(identity_score(o, kind), i) for i, o in enumerate(objs)])
        return objs[ranked[-1][1]]
    # fallback without colour: geometric + text cues
    note("no colour features; using geometric/text fallback")
    kind = identity_kind(target_name)
    if kind == "darktop" or len(objs) == 1:
        ranked = sorted([(o["zt"] + 0.5 * (o["ext_x"] + o["ext_y"]), i) for i, o in enumerate(objs)])
        return objs[ranked[-1][1]]
    return None


def text_fallback(camera, support, target_name, objs):
    """Match the target's own text prompt to an already-detected instance."""
    cands = detect_objects(camera, support, (target_name, target_name + " carton", target_name + " bottle"))
    if not cands:
        return None
    best = None
    for c in cands:
        if best is None or c["score"] > best["score"]:
            best = c
    return best


# ---------------------------------------------------------------- grasp geometry
def finger_clearance(target, others, yaw):
    ux, uy = finger_axis(yaw)
    vx, vy = -uy, ux
    worst = 1.0
    for o in others:
        dx = o["x"] - target["x"]
        dy = o["y"] - target["y"]
        a = dx * ux + dy * uy
        b = dx * vx + dy * vy
        r = 0.5 * max(o["ext_x"], o["ext_y"], 0.045) + 0.004
        for sign in (1.0, -1.0):
            # finger rectangle along the closing axis: [0.032, 0.062] x [-0.012, 0.012]
            aa = a * sign
            ca = 0.0
            if aa < 0.032:
                ca = 0.032 - aa
            elif aa > 0.062:
                ca = aa - 0.062
            cb = max(0.0, abs(b) - 0.012)
            gap = math.sqrt(ca * ca + cb * cb) - r
            worst = min(worst, gap)
    return worst


def choose_yaw(target, others):
    cands = yaw_candidates()
    scores = [finger_clearance(target, others, y) for y in cands]
    # width of the object along each candidate closing axis
    widths = []
    for y in cands:
        ux, uy = finger_axis(y)
        widths.append(abs(ux) * target["ext_x"] + abs(uy) * target["ext_y"])
    note("yaw clearance ref=" + str(round(scores[0], 3)) + " perp=" + str(round(scores[1], 3)) +
         " widths=" + str([round(w, 3) for w in widths]))
    # an elongated footprint (e.g. a carton lying down) must be closed across its short side
    if widths[0] > 0.066 and widths[1] < widths[0] - 0.015 and scores[1] > -0.01:
        return cands[1]
    if widths[1] > 0.066 and widths[0] < widths[1] - 0.015 and scores[0] > -0.01:
        return cands[0]
    if scores[0] < 0.004 and scores[1] > scores[0] + 0.006 and widths[1] < 0.07:
        return cands[1]
    return cands[0]


# ---------------------------------------------------------------- task setup
def parse_objects(language):
    text = language.strip()
    low = text.lower()
    start = 0
    for key in ("pick and place ", "move ", "place ", "put "):
        if key in low:
            start = low.index(key) + len(key)
            break
    end = len(text)
    for key in (" from ", " onto ", " into ", " to "):
        if key in low[start:]:
            end = start + low[start:].index(key)
            break
    seg = text[start:end].replace(", and ", ", ").replace(" and ", ", ")
    names = [s.strip().strip(".") for s in seg.split(",")]
    names = [n for n in names if n]
    clean = []
    for n in names:
        if n.lower().startswith("the "):
            n = n[4:]
        clean.append(n)
    return clean


def observe_pose(cab, z):
    off = 0.05
    ax, ay = camera_axis(REF_YAW)
    return (cab["cx"] - off * ax, cab["cy"] - off * ay, z)


# Colour-word prompts that pick out each product in the top-down wrist view.
DESCRIPTOR = {"red": "red box", "orange": "yellow box", "darktop": "round lid"}


def descriptor_candidates(camera, support, kind):
    prompt = DESCRIPTOR.get(kind)
    out = []
    if prompt is None:
        return out
    sz = support["top"]
    for c in seg_candidates(camera, prompt)[:5]:
        pts, colors = cand_cloud(c, camera)
        if not pts or len(pts) < 15:
            continue
        info = describe_object(pts, colors, sz)
        if info is None:
            continue
        rise = info["zt"] - sz
        if not (0.03 <= rise <= 0.13 and 0.015 <= info["ext_x"] <= 0.085 and 0.015 <= info["ext_y"] <= 0.085):
            continue
        if not (support["lo"][0] - 0.04 <= info["x"] <= support["hi"][0] + 0.04 and
                support["lo"][1] - 0.04 <= info["y"] <= support["hi"][1] + 0.04):
            continue
        info["score"] = cand_score(c)
        info["prompt"] = prompt
        info["quality"] = min(info["ext_x"], 0.06) * min(info["ext_y"], 0.06)
        out.append(info)
    for info in out:
        note("  desc '" + prompt + "' xy=(" + str(round(info["x"], 3)) + "," + str(round(info["y"], 3)) + ") score=" +
             str(round(info["score"], 2)))
    return out


def nearest(objs, x, y, limit):
    best = None
    bd = limit
    for o in objs:
        d = dist2((o["x"], o["y"]), (x, y))
        if d < bd:
            bd = d
            best = o
    return best


def find_target_in(camera, cab1, remaining, name):
    objs = detect_objects(camera, cab1, ("object", "box", "bottle"))
    kind = identity_kind(name)
    have_colour = len(objs) > 0 and all(o["feat"] is not None for o in objs)
    by_colour = choose_target(objs, remaining, name) if have_colour else None
    desc = descriptor_candidates(camera, cab1, kind)
    by_desc = None
    desc_score = 0.0
    if desc:
        top = desc[0]
        for d in desc:
            if d["score"] > top["score"]:
                top = d
        desc_score = top["score"]
        by_desc = nearest(objs, top["x"], top["y"], 0.03)
        if by_desc is None:
            by_desc = top
            objs.append(top)
    note("identity " + name + ": colour=" + (str((round(by_colour["x"], 3), round(by_colour["y"], 3))) if by_colour else "none") +
         " descriptor=" + (str((round(by_desc["x"], 3), round(by_desc["y"], 3))) if by_desc else "none") +
         " desc_score=" + str(round(desc_score, 2)))
    if by_colour is not None and by_desc is not None:
        if by_colour is by_desc:
            return by_colour, objs
        if desc_score >= 0.45:
            note("colour and descriptor disagree; trusting descriptor")
            return by_desc, objs
        note("colour and descriptor disagree; trusting colour")
        return by_colour, objs
    if by_colour is not None:
        return by_colour, objs
    if by_desc is not None and desc_score >= 0.15:
        return by_desc, objs
    if objs:
        fallback = choose_target(objs, remaining, name)
        if fallback is not None:
            return fallback, objs
        if by_desc is not None:
            return by_desc, objs
    return None, objs


def find_target(cab1, remaining, name, look_pos):
    target, objs = find_target_in(WRIST, cab1, remaining, name)
    if target is None:
        note("wrist identification failed for " + name + "; trying agentview")
        target, objs = find_target_in("agentview", cab1, remaining, name)
    return target, objs


def main():
    ctx = get_task_context()
    language = str(ctx.language)
    note("language: " + language)
    try:
        note("controller: " + str(cam_robomemarena.get_controller_metadata())[:1500])
    except Exception as exc:
        note("controller metadata unavailable: " + str(exc)[:100])
    names = parse_objects(language)
    if len(names) == 0:
        raise ValueError("could not parse object list from instruction")
    note("objects in order: " + str(names))

    cabinets = detect_cabinets()
    if len(cabinets) < 2:
        raise ValueError("fewer than two cabinets found")
    best_pair = None
    best_val = -1e9
    for i in range(len(cabinets)):
        for j in range(i + 1, len(cabinets)):
            a = cabinets[i]
            b = cabinets[j]
            if abs(a["top"] - b["top"]) > 0.06:
                continue
            if dist2((a["cx"], a["cy"]), (b["cx"], b["cy"])) < 0.18:
                continue
            val = a["score"] + b["score"]
            if val > best_val:
                best_val = val
                best_pair = (a, b)
    if best_pair is None:
        raise ValueError("no plausible cabinet pair")
    cab_a, cab_b = best_pair

    counts = []
    for cab in (cab_a, cab_b):
        objs = detect_objects("agentview", cab, ("object",))
        counts.append(len(objs))
    note("agentview object counts on the two cabinets: " + str(counts))

    gripper(True)
    z_top = max(cab_a["top"], cab_b["top"])
    z_high = z_top + 0.20
    levels = [z_top + 0.20, z_top + 0.17, z_top + 0.14]
    if goto((HOME_POS[0], HOME_POS[1], z_high), REF_YAW, 0.02, "lift-home"):
        SAFE["joints"] = current_joints()

    if counts[0] == counts[1]:
        goto(observe_pose(cab_a, z_high), REF_YAW, 0.015, "look-a")
        IMAGE_CACHE.clear()
        na = len(detect_objects(WRIST, cab_a, ("object",)))
        goto(observe_pose(cab_b, z_high), REF_YAW, 0.015, "look-b")
        IMAGE_CACHE.clear()
        nb = len(detect_objects(WRIST, cab_b, ("object",)))
        counts = [na, nb]
        note("wrist object counts: " + str(counts))
    if counts[0] >= counts[1]:
        cab1, cab2 = cab_a, cab_b
    else:
        cab1, cab2 = cab_b, cab_a
    note("cabinet1 center=(" + str(round(cab1["cx"], 3)) + "," + str(round(cab1["cy"], 3)) + ") cabinet2 center=(" +
         str(round(cab2["cx"], 3)) + "," + str(round(cab2["cy"], 3)) + ")")

    # placement slots on cabinet2: a row along the base x axis, centred
    half_x = 0.5 * (cab2["hi"][0] - cab2["lo"][0])
    half_y = 0.5 * (cab2["hi"][1] - cab2["lo"][1])
    step_x = min(0.08, max(0.0, half_x - 0.035))
    n_obj = len(names)
    slots = []
    for k in range(n_obj):
        if n_obj == 1:
            off = 0.0
        else:
            off = -step_x + 2.0 * step_x * k / (n_obj - 1)
        sx = cab2["cx"] + off
        sy = cab2["cy"]
        sz = highest_reachable(sx, sy, REF_YAW, levels)
        slots.append((sx, sy, sz))
    look_z = highest_reachable(observe_pose(cab1, z_high)[0], observe_pose(cab1, z_high)[1], REF_YAW, levels)
    note("slots " + str([(round(s[0], 3), round(s[1], 3), round(s[2], 3)) for s in slots]) + " half=(" +
         str(round(half_x, 3)) + "," + str(round(half_y, 3)) + ") look_z=" + str(round(look_z, 3)))

    placed = []
    remaining = list(names)
    per_object = []
    for k in range(n_obj):
        name = names[k]
        steps_at_start = STATE["steps"]
        guess = per_object[-1] if per_object else 400
        left = n_obj - k
        econ = STATE["steps"] + left * guess > BUDGET_STEPS - 100
        if econ:
            note("economy mode for " + name + " (steps " + str(STATE["steps"]) + ", per-object " + str(guess) + ")")
        seg_len = 0.6 if econ else 0.3
        held = False
        target_grasp_rel = 0.04
        for attempt in range(2):
            look = observe_pose(cab1, look_z)
            goto_path(look, REF_YAW, 0.02, "look-" + str(k), seg_len)
            IMAGE_CACHE.clear()
            target, objs = find_target(cab1, remaining, name, look)
            if target is None:
                note("target " + name + " not found")
                break
            others = [o for o in objs if o is not target]
            yaw = choose_yaw(target, others)
            tx, ty, zt = target["x"], target["y"], target["zt"]
            pre_z = zt + 0.08
            goto((tx, ty, pre_z), yaw, 0.012, "pregrasp-" + str(k))
            # close-up refinement from the pre-grasp height (skipped in economy mode)
            IMAGE_CACHE.clear()
            near = [] if econ else detect_objects(WRIST, cab1, ("object",))
            best = None
            for o in near:
                d = dist2((o["x"], o["y"]), (tx, ty))
                if abs(o["zt"] - zt) > 0.015:
                    continue
                if d < 0.03 and (best is None or d < dist2((best["x"], best["y"]), (tx, ty))):
                    best = o
            if best is not None:
                shift = dist2((best["x"], best["y"]), (tx, ty))
                note("refined target by " + str(round(shift, 3)))
                tx, ty = best["x"], best["y"]
                others2 = [o for o in near if o is not best]
                if others2:
                    yaw2 = choose_yaw(best, others2)
                    if yaw2 != yaw:
                        note("yaw changed after refinement")
                        yaw = yaw2
                        shift = 1.0
                if shift > 0.006:
                    goto((tx, ty, zt + 0.06), yaw, 0.012, "pregrasp-fix-" + str(k))
            grasp_z = max(zt - 0.035, cab1["top"] + 0.028)
            goto((tx, ty, grasp_z), yaw, 0.008, "grasp-" + str(k))
            gripper(False)
            goto((tx, ty, look_z), yaw, 0.02, "lift-" + str(k), 300, True)
            # verify: is the target still standing at its old place?
            IMAGE_CACHE.clear()
            after = detect_objects(WRIST, cab1, ("object",))
            still = None
            for o in after:
                if dist2((o["x"], o["y"]), (tx, ty)) < 0.03:
                    still = o
            if still is not None:
                note("grasp check: " + name + " still on cabinet1 -> retry")
                gripper(True)
                continue
            held = True
            target_grasp_rel = grasp_z - cab1["top"]
            break
        if not held:
            note("giving up on " + name + "; continuing")
            continue
        sx, sy, sz = slots[k]
        goto_path((sx, sy, sz), REF_YAW, 0.02, "transit-" + str(k), seg_len, True)
        release_z = cab2["top"] + target_grasp_rel + 0.02
        goto((sx, sy, release_z), REF_YAW, 0.012, "release-" + str(k), 300, True)
        gripper(True)
        goto((sx, sy, sz), REF_YAW, 0.025, "retreat-" + str(k))
        placed.append(name)
        STATE["placed"] = list(placed)
        per_object.append(STATE["steps"] - steps_at_start)
        remaining = [n for n in remaining if n != name]
        note("placed " + name + " (" + str(STATE["steps"] - steps_at_start) + " steps for this object, total " +
             str(STATE["steps"]) + ")")
    return placed


status = "completed"
try:
    main()
except Exception as exc:
    if is_stop(exc):
        status = "stopped: " + str(exc)[:200]
    else:
        status = "error: " + str(exc)[:300]
    note(status)

result = {
    "status": status,
    "placed": STATE["placed"],
    "steps": STATE["steps"],
    "moves": STATE["moves"],
    "events": STATE["events"][-80:],
}
print(result["status"], result["steps"])
