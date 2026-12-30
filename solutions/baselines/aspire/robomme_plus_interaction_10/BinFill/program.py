import math

# BinFill: put the instructed number of coloured cubes into the bin, then press the button.
# Everything task-dependent (cube / bin / button positions, heights, yaw, sizes, colours to
# pick, counts) is derived at runtime from the instruction and from perception. Constants
# below are generic relative offsets, speeds, tolerances and step limits.

ARM = "primary"
FRONT = "front"
WRIST = "wrist"

STEP_LIMIT = 1300          # native per-episode control-step cap (overridden by metadata if found)
PRESS_RESERVE = 110        # steps kept back for pressing the button
SPEED_FREE = 0.026         # m per control tick, free-space transit
SPEED_CARRY = 0.018        # m per control tick, carrying a cube
SPEED_APPROACH = 0.008     # m per control tick, final approach
JOINT_STEP = 0.07          # rad per control tick, joint-space moves
SEG_LEN = 0.04             # m between IK waypoints on a Cartesian line

PRE_GRASP_ABOVE_TOP = 0.09   # pre-grasp TCP height above the cube top (wrist view height)
CARRY_ABOVE_RIM = 0.09       # carry / release TCP height above the bin rim
PRESS_BELOW_TOP = 0.025      # commanded press depth below the button top
HOLD_FRACTION = 0.18         # gripper reading / open reading above this => something held

COLOR_WORDS = ["red", "green", "blue", "yellow", "purple", "orange", "white", "black", "cyan", "magenta",
               "pink"]
COLOR_KEY = {"magenta": "purple", "pink": "purple"}
SORTABLE = ("red", "green", "blue", "yellow", "orange", "purple", "cyan")
NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}

S = {"limit": STEP_LIMIT, "steps": 0, "over": False, "mode": None, "servo_ok": True, "yaw": 0.0, "grip": 1.0,
     "g_open": None, "consec_err": 0, "fallback_moves": 0, "servo_moves": 0,
     "grip_informative": False}
REPORT = {"events": []}


def note(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(REPORT["events"]) < 400:
        REPORT["events"].append(text)


# ---------------------------------------------------------------- small math helpers

def quantile(values, fraction):
    ordered = sorted(values)
    if len(ordered) == 0:
        return None
    index = int(round((len(ordered) - 1) * fraction))
    index = max(0, min(len(ordered) - 1, index))
    return ordered[index]


def median(values):
    return quantile(values, 0.5)


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def lerp_list(a, b, f):
    return [a[i] + (b[i] - a[i]) * f for i in range(len(a))]


def max_abs_diff(a, b):
    m = 0.0
    for i in range(min(len(a), len(b))):
        d = abs(a[i] - b[i])
        if d > m:
            m = d
    return m


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def wrap_quarter(angle):
    # map an angle to [-pi/4, pi/4) (a cube is symmetric under 90 degree rotations)
    q = math.pi / 2.0
    a = angle
    while a >= q / 2.0:
        a -= q
    while a < -q / 2.0:
        a += q
    return a


def to_float(v):
    try:
        return float(v)
    except Exception:
        pass
    try:
        total = 0.0
        count = 0
        for x in v:
            total += float(x)
            count += 1
        if count > 0:
            return total
    except Exception:
        pass
    try:
        return float(v.position)
    except Exception:
        pass
    return None


def is_true(x):
    return x is True or str(x) == "True"


# ---------------------------------------------------------------- geometry from point clouds

def color_class(rgb, scale):
    r = rgb[0] / scale
    g = rgb[1] / scale
    b = rgb[2] / scale
    if r > 0.35 and r > 2.5 * g and r > 2.5 * b:
        return "red"
    if g > 0.30 and g > 2.0 * r and g > 2.0 * b:
        return "green"
    if b > 0.30 and b > 2.0 * r and b > 2.0 * g:
        return "blue"
    if r > 0.45 and g > 0.45 and b < 0.6 * min(r, g):
        if g > 0.75 * r:
            return "yellow"
        return "orange"
    if r > 0.5 and g > 0.2 * r and g < 0.75 * r and b < 0.35 * r:
        return "orange"
    if r > 0.3 and b > 0.3 and g < 0.5 * min(r, b):
        return "purple"
    if g > 0.3 and b > 0.3 and r < 0.5 * min(g, b):
        return "cyan"
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx - mn < 0.12:
        if mx > 0.75:
            return "white"
        if mx > 0.25:
            return "gray"
        return "black"
    return "other"


def color_scale(cols):
    m = 0.0
    count = 0
    for c in cols:
        for v in c:
            if v > m:
                m = v
        count += 1
        if count > 200:
            break
    if m > 1.5:
        return 255.0
    return 1.0


def cloud_lists(pc, max_points=4000):
    """Return (points, colors-or-None) as python lists of tuples (uniformly subsampled)."""
    pts = []
    try:
        raw_pts = pc.points
        n = len(raw_pts)
        stride = 1
        if n > max_points:
            stride = int(math.ceil(float(n) / float(max_points)))
        for i in range(0, n, stride):
            p = raw_pts[i]
            pts.append((float(p[0]), float(p[1]), float(p[2])))
    except Exception:
        return [], None
    cols = None
    try:
        raw = pc.colors
        if raw is not None and len(raw) == n:
            tmp = []
            for i in range(0, n, stride):
                c = raw[i]
                tmp.append((float(c[0]), float(c[1]), float(c[2])))
            if len(tmp) == len(pts) and len(tmp) > 0:
                cols = tmp
    except Exception:
        cols = None
    return pts, cols


def filter_by_color(pts, cols, color):
    """Keep points whose colour matches; returns (points, fraction or None)."""
    key = COLOR_KEY.get(color, color)
    if cols is None or key not in SORTABLE:
        return pts, None
    scale = color_scale(cols)
    keep = []
    for i in range(len(pts)):
        if color_class(cols[i], scale) == key:
            keep.append(pts[i])
    frac = float(len(keep)) / float(max(1, len(pts)))
    return keep, frac


def min_area_yaw(xy):
    """Yaw (in [-pi/4, pi/4)) of the minimum-area bounding rectangle, plus its two extents."""
    if len(xy) < 6:
        return None
    cx = sum(p[0] for p in xy) / len(xy)
    cy = sum(p[1] for p in xy) / len(xy)
    best = None
    deg = 0
    candidates = [d * 3.0 for d in range(30)]
    for pass_index in range(2):
        for d in candidates:
            th = math.radians(d)
            c = math.cos(th)
            s = math.sin(th)
            us = []
            vs = []
            for p in xy:
                dx = p[0] - cx
                dy = p[1] - cy
                us.append(dx * c + dy * s)
                vs.append(-dx * s + dy * c)
            eu = quantile(us, 0.98) - quantile(us, 0.02)
            ev = quantile(vs, 0.98) - quantile(vs, 0.02)
            area = eu * ev
            if best is None or area < best[0]:
                best = (area, d, eu, ev)
        centre_deg = best[1]
        candidates = [centre_deg + k * 0.5 for k in range(-6, 7)]
    yaw = wrap_quarter(math.radians(best[1]))
    return (yaw, best[2], best[3])


def cube_geometry(pts, cols, color):
    """Analyse a cube candidate cloud. Returns dict or None."""
    if len(pts) < 4:
        return None
    use, frac = filter_by_color(pts, cols, color)
    if frac is not None and (frac < 0.25 or len(use) < 4):
        return {"reject": "colour", "frac": frac, "n": len(pts)}
    zs = [p[2] for p in use]
    top = quantile(zs, 0.9)
    face = [p for p in use if p[2] >= top - 0.008]
    if len(face) < 3:
        face = use
    x = median([p[0] for p in face])
    y = median([p[1] for p in face])
    low = quantile(zs, 0.03)
    xs = [p[0] for p in use]
    ys = [p[1] for p in use]
    spread = max(quantile(xs, 0.95) - quantile(xs, 0.05), quantile(ys, 0.95) - quantile(ys, 0.05))
    return {"x": x, "y": y, "top": top, "low": low, "n": len(use), "frac": frac,
            "spread": spread, "face": face}


# ---------------------------------------------------------------- robot state access

def robot_state():
    return get_robot_state()


def ee_position(st=None):
    if st is None:
        st = robot_state()
    p = st.end_effector_poses[ARM].position
    return [float(p[0]), float(p[1]), float(p[2])]


def joint_list(st=None):
    if st is None:
        st = robot_state()
    return [float(x) for x in st.joint_positions[ARM]]


def gripper_reading(st=None):
    if st is None:
        try:
            st = robot_state()
        except Exception:
            return None
    v = None
    try:
        v = st.gripper_positions[ARM]
    except Exception:
        v = None
    if v is None:
        try:
            v = st.grippers[ARM]
        except Exception:
            v = None
    if v is None:
        try:
            v = st.gripper_states[ARM]
        except Exception:
            v = None
    if v is None:
        try:
            v = st.gripper_widths[ARM]
        except Exception:
            v = None
    if v is None:
        try:
            v = st.gripper[ARM]
        except Exception:
            v = None
    if v is None:
        return None
    return to_float(v)


def gripper_ratio():
    g = gripper_reading()
    if g is None or S["g_open"] is None or S["g_open"] <= 1e-6:
        return None
    ratio = g / S["g_open"]
    note("gripper ratio", round(ratio, 3))
    return ratio


def holding_object():
    """True / False when the gripper reading is usable, None otherwise."""
    ratio = gripper_ratio()
    if ratio is None:
        return None
    return ratio > HOLD_FRACTION and ratio < 0.97


# ---------------------------------------------------------------- low-level control

def result_failed(r):
    try:
        if r.ok is False:
            return True
    except Exception:
        pass
    try:
        if r.error is not None:
            return True
    except Exception:
        pass
    return False


def result_terminal(r):
    try:
        if is_true(r.terminated):
            return True
    except Exception:
        pass
    try:
        if is_true(r.truncated):
            return True
    except Exception:
        pass
    try:
        if is_true(r.done):
            return True
    except Exception:
        pass
    return False


def add_exec_steps(r):
    if r is None:
        return
    try:
        n = int(r.steps_executed)
        S["steps"] += max(0, n)
    except Exception:
        pass
    if result_terminal(r):
        S["over"] = True


def build_action(q, g, variant):
    target = [float(v) for v in q]
    if variant == 0:
        return RobotAction(arms={ARM: ArmCommand("joint_position", target, gripper_position=g,
                                                 embodiment=S["emb"])})
    if variant == 1:
        return RobotAction(arms={ARM: ArmCommand("joint_position", target, gripper_position=g)})
    if variant == 2:
        return RobotAction({ARM: ArmCommand("joint_position", target, gripper_position=g)})
    return RobotAction(arms={ARM: ArmCommand("joint_position", target, g)})


def send(q, g):
    if S["over"]:
        raise Exception("EPISODE_OVER")
    if S["steps"] >= S["limit"]:
        S["over"] = True
        raise Exception("EPISODE_OVER")
    if S["mode"] is None:
        order = [0, 1, 2, 3]
    else:
        order = [S["mode"]]
    last = None
    for variant in order:
        try:
            action = build_action(q, g, variant)
        except Exception as exc:
            last = "build " + str(variant) + ": " + str(exc)
            continue
        try:
            r = step(action)
        except Exception as exc:
            last = "step " + str(variant) + ": " + str(exc)
            if S["mode"] is not None:
                S["consec_err"] += 1
                if S["consec_err"] >= 3:
                    S["over"] = True
                    raise Exception("EPISODE_OVER")
            continue
        S["steps"] += 1
        if result_failed(r):
            err = "?"
            try:
                err = str(r.error)
            except Exception:
                pass
            last = "result " + str(variant) + ": " + err
            if S["mode"] is None:
                continue
            S["consec_err"] += 1
            if S["consec_err"] >= 3:
                S["servo_ok"] = False
                raise Exception("SERVO_BROKEN " + last)
            return r
        if S["mode"] is None:
            note("action variant", variant, "accepted")
        S["mode"] = variant
        S["consec_err"] = 0
        S["grip"] = g
        S["last_q"] = [float(v) for v in q]
        if result_terminal(r):
            S["over"] = True
            raise Exception("EPISODE_OVER")
        return r
    if S["mode"] is None:
        S["servo_ok"] = False
        raise Exception("SERVO_BROKEN " + str(last))
    return None


def yaw_quat(yaw):
    qz = (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))
    return quat_mul(qz, S["home_quat"])


def make_pose(pos, yaw):
    return Pose((float(pos[0]), float(pos[1]), float(pos[2])), yaw_quat(yaw), S["frame"])


def ik_joints(r):
    q = None
    try:
        q = r.joint_positions
    except Exception:
        q = None
    if q is None:
        try:
            q = r.joints
        except Exception:
            q = None
    if q is None:
        try:
            q = r.solution
        except Exception:
            q = None
    if q is None:
        return None
    try:
        q = q[ARM]
    except Exception:
        pass
    out = []
    try:
        for v in q:
            out.append(float(v))
    except Exception:
        return None
    n = len(S["q_home"])
    if len(out) < n:
        return None
    return out[:n]


def solve(pos, yaw, seed):
    pose = make_pose(pos, yaw)
    seeds = [seed, None]
    for sd in seeds:
        try:
            if sd is None:
                r = solve_ik(pose)
            else:
                r = solve_ik(pose, seed_joints=[float(v) for v in sd])
        except Exception as exc:
            note("solve_ik raised", str(exc)[:160])
            continue
        ok = False
        try:
            ok = bool(r.ok)
        except Exception:
            ok = False
        if not ok:
            continue
        q = ik_joints(r)
        if q is not None:
            return q
    return None


def fallback_move(pos, yaw, tol):
    S["fallback_moves"] += 1
    try:
        r = move_to_pose(make_pose(pos, yaw), tolerance=max(0.01, tol), max_steps=160)
    except Exception as exc:
        note("move_to_pose raised", str(exc)[:160])
        return False
    add_exec_steps(r)
    if S["over"]:
        raise Exception("EPISODE_OVER")
    S["yaw"] = yaw
    ok = False
    try:
        ok = bool(r.ok)
    except Exception:
        ok = False
    return ok


def move_line(target, yaw, speed, tol=0.008, settle_min=2, settle_max=12, label=""):
    """Straight Cartesian line to target (TCP), yaw relative to the start orientation."""
    if not S["servo_ok"]:
        return fallback_move(target, yaw, tol)
    st = robot_state()
    p0 = ee_position(st)
    q_start = joint_list(st)
    y0 = S["yaw"]
    d = dist3(p0, target)
    nseg = max(1, int(math.ceil(d / SEG_LEN)), int(math.ceil(abs(yaw - y0) / 0.35)))
    waypoints = []
    seed = q_start
    for k in range(1, nseg + 1):
        f = float(k) / float(nseg)
        p = lerp_list(p0, target, f)
        yk = y0 + (yaw - y0) * f
        q = solve(p, yk, seed)
        if q is None:
            note("IK failed on line", label, "waypoint", k, "of", nseg, [round(v, 3) for v in p])
            return fallback_move(target, yaw, tol)
        waypoints.append(q)
        seed = q
    seg = d / float(nseg)
    qa = q_start
    g = S["grip"]
    try:
        for q in waypoints:
            ticks = max(1, int(math.ceil(seg / max(1e-4, speed))),
                        int(math.ceil(max_abs_diff(q, qa) / JOINT_STEP)))
            for t in range(1, ticks + 1):
                send(lerp_list(qa, q, float(t) / float(ticks)), g)
            qa = q
        err = 1.0
        for t in range(settle_max):
            if t >= settle_min:
                err = dist3(ee_position(), target)
                if err < tol:
                    break
            send(waypoints[-1], g)
        err = dist3(ee_position(), target)
    except Exception as exc:
        if str(exc).startswith("SERVO_BROKEN"):
            note("servo broken, switching to move_to_pose:", str(exc)[:160])
            return fallback_move(target, yaw, tol)
        raise exc
    S["yaw"] = yaw
    S["servo_moves"] += 1
    if err > 3.0 * tol:
        note("line", label, "residual error", round(err, 4))
    if err > 0.05 and S["servo_moves"] <= 2 and d > 0.1:
        note("servo did not track (error", round(err, 3), "); switching to move_to_pose")
        S["servo_ok"] = False
        return fallback_move(target, yaw, tol)
    return err < 3.0 * tol


def move_joints(q_target, label=""):
    if not S["servo_ok"]:
        try:
            r = move_to_joints(q_target, tolerance=0.02, max_steps=150)
            add_exec_steps(r)
        except Exception as exc:
            note("move_to_joints raised", str(exc)[:160])
        if S["over"]:
            raise Exception("EPISODE_OVER")
        S["yaw"] = 0.0
        return True
    qa = joint_list()
    ticks = max(1, int(math.ceil(max_abs_diff(q_target, qa) / JOINT_STEP)))
    g = S["grip"]
    try:
        for t in range(1, ticks + 1):
            send(lerp_list(qa, q_target, float(t) / float(ticks)), g)
        for t in range(10):
            if t >= 2 and max_abs_diff(joint_list(), q_target) < 0.02:
                break
            send(q_target, g)
    except Exception as exc:
        if str(exc).startswith("SERVO_BROKEN"):
            S["servo_ok"] = False
            return move_joints(q_target, label)
        raise exc
    S["yaw"] = 0.0
    return True


def hold(ticks):
    q = S.get("last_q")
    if q is None:
        q = joint_list()
    for t in range(ticks):
        if S["servo_ok"]:
            try:
                send(q, S["grip"])
            except Exception as exc:
                if str(exc).startswith("SERVO_BROKEN"):
                    return
                raise exc


def set_grip(close):
    r = None
    try:
        if close:
            r = close_gripper()
        else:
            r = open_gripper()
    except Exception as exc:
        note("gripper call raised", str(exc)[:160])
        r = None
    add_exec_steps(r)
    S["grip"] = 0.0 if close else 1.0
    if S["over"]:
        raise Exception("EPISODE_OVER")
    if r is None or result_failed(r):
        # drive the gripper through explicit ticks instead
        note("gripper call failed; stepping gripper target", S["grip"])
        hold(12)
    else:
        hold(2)


# ---------------------------------------------------------------- perception

def seg_candidates(camera, prompt):
    try:
        s = segment_text(camera, prompt)
    except Exception as exc:
        note("segment_text raised", camera, prompt, str(exc)[:160])
        return []
    try:
        if not s.ok:
            return []
    except Exception:
        pass
    items = []
    try:
        for c in s.segmentations:
            items.append(c)
    except Exception:
        items = []
    if len(items) == 0:
        try:
            for m in s.masks:
                items.append(m)
        except Exception:
            items = []
    scores = None
    try:
        scores = [float(v) for v in s.scores]
    except Exception:
        scores = None
    out = []
    for i in range(min(len(items), 12)):
        c = items[i]
        score = None
        try:
            score = float(c.score)
        except Exception:
            score = None
        if score is None and scores is not None and i < len(scores):
            score = scores[i]
        if score is None:
            score = 0.5
        pc = None
        try:
            pc = mask_to_point_cloud(c, camera, target_frame=S["cloud_frame"])
        except Exception as exc:
            note("mask_to_point_cloud raised", S["cloud_frame"], str(exc)[:120])
            pc = None
        if pc is None and S["cloud_frame"] != S["base"]:
            S["cloud_frame"] = S["base"]
            note("falling back to base frame for clouds")
            try:
                pc = mask_to_point_cloud(c, camera, target_frame=S["cloud_frame"])
            except Exception as exc:
                note("mask_to_point_cloud raised", str(exc)[:120])
                pc = None
        if pc is None:
            continue
        pts, cols = cloud_lists(pc)
        if len(pts) < 4:
            continue
        out.append({"score": score, "pts": pts, "cols": cols, "prompt": prompt})
    return out


def in_bin(x, y):
    b = S.get("bin")
    if b is None:
        return False
    return dist2((x, y), (b["x"], b["y"])) < b["radius"]


def near_button(x, y):
    b = S.get("button")
    if b is None:
        return False
    return dist2((x, y), (b["x"], b["y"])) < 0.025


def table_z():
    t = S.get("table_z")
    if t is None:
        return 0.0
    return t


def cube_prompts(color):
    return [color + " cube", color + " block", "small " + color + " cube"]


def detect_cubes(color, camera, min_score, max_prompts=3):
    found = []
    for prompt in cube_prompts(color)[:max_prompts]:
        cands = seg_candidates(camera, prompt)
        for c in cands:
            geo = cube_geometry(c["pts"], c["cols"], color)
            if geo is None or geo.get("reject") is not None:
                continue
            if c["score"] < min_score and geo["frac"] is None:
                continue
            if c["score"] < 0.08:
                continue
            geo["score"] = c["score"]
            geo["color"] = color
            found.append(geo)
        if len(found) > 0:
            break
    # de-duplicate
    found_sorted = sorted([(-f["score"], i) for i, f in enumerate(found)])
    unique = []
    for neg, i in found_sorted:
        f = found[i]
        dup = False
        for u in unique:
            if dist2((u["x"], u["y"]), (f["x"], f["y"])) < 0.02:
                dup = True
                break
        if not dup:
            unique.append(f)
    return unique


def valid_table_cube(c):
    tz = table_z()
    h = c["top"] - tz
    if h < -0.01 or h > 0.15:
        return False
    if in_bin(c["x"], c["y"]):
        return False
    if near_button(c["x"], c["y"]):
        return False
    if c["spread"] > 0.09:
        return False
    return True


def choose_cube(color):
    cands = [c for c in detect_cubes(color, FRONT, 0.3) if valid_table_cube(c)]
    if len(cands) == 0:
        return None, []
    others = []
    for oc in COLORS_IN_SCENE:
        if oc == color:
            others.extend(cands)
        else:
            others.extend([c for c in detect_cubes(oc, FRONT, 0.3, 1)])
    best = None
    for c in cands:
        iso = 0.2
        for o in others:
            d = dist2((c["x"], c["y"]), (o["x"], o["y"]))
            if d < 0.015:
                continue
            if d < iso:
                iso = d
        key = min(iso, 0.075) * 10.0 + 0.5 * c["score"]
        c["iso"] = iso
        if best is None or key > best[0]:
            best = (key, c)
    note("cube candidates", color, len(cands), "chosen",
         [round(best[1]["x"], 3), round(best[1]["y"], 3), round(best[1]["top"], 3)],
         "score", round(best[1]["score"], 3), "iso", round(best[1]["iso"], 3))
    return best[1], others


def refine_cube(color, x, y):
    cands = detect_cubes(color, WRIST, 0.25)
    best = None
    for c in cands:
        d = dist2((c["x"], c["y"]), (x, y))
        if d > 0.045:
            continue
        if best is None or d < best[0]:
            best = (d, c)
    if best is None:
        note("wrist refine: no match near", round(x, 3), round(y, 3), "cands", len(cands))
        return None, cands
    c = best[1]
    rect = min_area_yaw([(p[0], p[1]) for p in c["face"]])
    if rect is not None:
        c["yaw"] = rect[0]
        c["size"] = 0.5 * (rect[1] + rect[2])
    else:
        c["yaw"] = None
        c["size"] = None
    note("wrist refine", [round(c["x"], 3), round(c["y"], 3), round(c["top"], 3)],
         "yaw", None if c["yaw"] is None else round(math.degrees(c["yaw"]), 1),
         "size", None if c["size"] is None else round(c["size"], 3), "shift", round(best[0], 3))
    if c["size"] is not None and (c["size"] > 0.07 or c["size"] < 0.015):
        note("wrist refine rejected: implausible size (merged or partial mask)")
        return None, cands
    if best[0] > 0.035:
        note("wrist refine rejected: shift too large")
        return None, cands
    return c, cands


def cube_still_on_table(color, x, y, top):
    """After lifting, look down with the wrist camera: is the cube still lying where we grasped?"""
    cands = detect_cubes(color, WRIST, 0.25, 2)
    for c in cands:
        if dist2((c["x"], c["y"]), (x, y)) < 0.022 and abs(c["top"] - top) < 0.012:
            return True
    return False


def finger_clearance(x, y, yaw, others):
    # fingers close along the gripper's lateral axis, which is world y at yaw 0
    ax = -math.sin(yaw)
    ay = math.cos(yaw)
    worst = 1.0
    for o in others:
        dx = o["x"] - x
        dy = o["y"] - y
        dd = math.sqrt(dx * dx + dy * dy)
        if dd < 0.015 or dd > 0.12:
            continue
        along = abs(dx * ax + dy * ay)
        perp = abs(-dx * ay + dy * ax)
        if perp < 0.035:
            if along < worst:
                worst = along
    return worst


def find_bin(camera=FRONT):
    prompts = ["bin", "wooden box", "open box", "square container", "box", "brown box", "tray"]
    best = None
    for prompt in prompts:
        for c in seg_candidates(camera, prompt):
            pts = c["pts"]
            if len(pts) < 20:
                continue
            zs = [p[2] for p in pts]
            top = quantile(zs, 0.95)
            rim = [p for p in pts if p[2] >= top - 0.01]
            if len(rim) < 8:
                continue
            xs = [p[0] for p in rim]
            ys = [p[1] for p in rim]
            x0 = quantile(xs, 0.03)
            x1 = quantile(xs, 0.97)
            y0 = quantile(ys, 0.03)
            y1 = quantile(ys, 0.97)
            ext = max(x1 - x0, y1 - y0)
            h = top - quantile(zs, 0.03)
            if S.get("table_z") is not None:
                h = top - table_z()
            if ext < 0.04 or ext > 0.3 or h < 0.015 or h > 0.2:
                continue
            cand = {"x": 0.5 * (x0 + x1), "y": 0.5 * (y0 + y1), "top": top, "low": quantile(zs, 0.03),
                    "radius": 0.5 * ext * 1.2 + 0.01, "ext": ext, "score": c["score"], "prompt": prompt}
            if best is None or c["score"] > best["score"]:
                best = cand
        if best is not None and best["score"] >= 0.3:
            break
    return best


def button_geometry(pts, cols):
    zs = [p[2] for p in pts]
    top = quantile(zs, 0.97)
    cap = [p for p in pts if p[2] >= top - 0.005]
    if len(cap) < 3:
        cap = pts
    x = median([p[0] for p in cap])
    y = median([p[1] for p in cap])
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ext = max(quantile(xs, 0.95) - quantile(xs, 0.05), quantile(ys, 0.95) - quantile(ys, 0.05))
    grey = None
    if cols is not None:
        scale = color_scale(cols)
        n = 0
        for c in cols:
            k = color_class(c, scale)
            if k == "white" or k == "gray":
                n += 1
        grey = float(n) / float(max(1, len(cols)))
    return {"x": x, "y": y, "top": top, "ext": ext, "grey": grey}


def find_button(camera, near=None):
    prompts = ["button", "gray button", "round button", "white button", "push button"]
    best = None
    for prompt in prompts:
        for c in seg_candidates(camera, prompt):
            if len(c["pts"]) < 4:
                continue
            geo = button_geometry(c["pts"], c["cols"])
            h = geo["top"] - table_z()
            if geo["ext"] > 0.1 or h > 0.08 or h < -0.01:
                continue
            if geo["grey"] is not None and geo["grey"] < 0.3:
                continue
            if in_bin(geo["x"], geo["y"]):
                continue
            if near is not None and dist2((geo["x"], geo["y"]), near) > 0.05:
                continue
            geo["score"] = c["score"]
            geo["prompt"] = prompt
            if best is None or c["score"] > best["score"]:
                best = geo
        if best is not None and best["score"] >= 0.3:
            break
    return best


def estimate_table():
    for prompt in ["table", "wooden table", "table surface"]:
        cands = seg_candidates(FRONT, prompt)
        best = None
        for c in cands:
            if len(c["pts"]) < 200:
                continue
            if best is None or len(c["pts"]) > len(best["pts"]):
                best = c
        if best is not None:
            zs = [p[2] for p in best["pts"]]
            return median(zs)
    return None


# ---------------------------------------------------------------- task logic

def parse_goal(text):
    words = []
    cur = ""
    for ch in text.lower():
        if ch.isalnum():
            cur += ch
        else:
            if cur:
                words.append(cur)
            cur = ""
    if cur:
        words.append(cur)
    goal = []
    for i in range(len(words)):
        w = words[i]
        if w in COLOR_WORDS and i + 1 < len(words) and words[i + 1] in ("cube", "cubes", "block", "blocks"):
            n = 1
            if i >= 1:
                prev = words[i - 1]
                if prev in NUMBER_WORDS:
                    n = NUMBER_WORDS[prev]
                elif prev.isdigit():
                    n = int(prev)
            goal.append([w, n])
    return goal


def steps_left():
    return S["limit"] - S["steps"]


def go_observe():
    if dist3(ee_position(), S["home_pos"]) > 0.02 or abs(S["yaw"]) > 0.05:
        move_joints(S["q_home"], "home")


def grasp_height(top, half):
    # half: perceived half side of the cube; without it grasp a generic margin below the top face
    if half is None:
        z = top - 0.015
    else:
        z = min(top - half, top - 0.012)
    floor = min(table_z() + 0.01, top - 0.015)
    return max(z, floor)


OBS_GAP = 8               # ticks between the two front observations used for the belt velocity
CMD_LEAD = 1              # ticks of lead when commanding a moving target
STATIC_DISP = 0.006       # displacement (m) over OBS_GAP below which a cube counts as static
END_MARGIN = 0.06         # grasp must complete this far (m) before the belt's exit end
DESCENT_SPEED = 0.009    # m per tick, tracked descent
CLOSE_TICKS = 6
LIFT_TRACK_TICKS = 8


def cpos(c, t):
    v = c.get("v", (0.0, 0.0))
    return (c["x"] + v[0] * (t - c["t"]), c["y"] + v[1] * (t - c["t"]))


def observe_targets(colors):
    t = S["steps"]
    out = []
    for color in colors:
        for c in detect_cubes(color, FRONT, 0.3):
            if valid_table_cube(c):
                c["t"] = t
                out.append(c)
    return out


def assign_velocities(a, m, b, dt):
    """Per-cube velocity from three observations a, m, b (spacing dt each): a chain a->m->b of
    same-colour cubes whose two displacements agree. Cubes without a chain use the belt estimate."""
    radius = 0.012 * dt + 0.015
    moving = []
    for cb in b:
        best = None
        for cm in m:
            if cm["color"] != cb["color"]:
                continue
            d2 = (cb["x"] - cm["x"], cb["y"] - cm["y"])
            if math.sqrt(d2[0] ** 2 + d2[1] ** 2) > radius:
                continue
            for ca in a:
                if ca["color"] != cb["color"]:
                    continue
                d1 = (cm["x"] - ca["x"], cm["y"] - ca["y"])
                if math.sqrt(d1[0] ** 2 + d1[1] ** 2) > radius:
                    continue
                e = math.sqrt((d1[0] - d2[0]) ** 2 + (d1[1] - d2[1]) ** 2)
                if best is None or e < best[0]:
                    best = (e, d1, d2)
        cb["v"] = None
        if best is not None and best[0] < 0.007:
            dx = 0.5 * (best[1][0] + best[2][0])
            dy = 0.5 * (best[1][1] + best[2][1])
            if math.sqrt(dx * dx + dy * dy) < STATIC_DISP * 0.5:
                cb["v"] = (0.0, 0.0)
                S["static_chains"] = S.get("static_chains", 0) + 1
            else:
                cb["v"] = (dx / dt, dy / dt)
                moving.append(cb["v"])
    if len(moving) > 0:
        vx = median([v[0] for v in moving])
        vy = median([v[1] for v in moving])
        if S.get("belt_v") is None or S.get("belt_v") == (0.0, 0.0):
            S["belt_v"] = (vx, vy)
        else:
            S["belt_v"] = (0.5 * S["belt_v"][0] + 0.5 * vx, 0.5 * S["belt_v"][1] + 0.5 * vy)
    elif S.get("belt_v") is None and S.get("static_chains", 0) >= 2:
        S["belt_v"] = (0.0, 0.0)
    gv = S.get("belt_v")
    for cb in b:
        if cb["v"] is None:
            cb["v"] = (0.0, 0.0) if gv is None else gv
    note("velocities", [[cb["color"], round(cb["v"][0], 5), round(cb["v"][1], 5)] for cb in b],
         "belt", None if gv is None else [round(gv[0], 5), round(gv[1], 5)])


def find_belt_end():
    v = S.get("belt_v")
    if v is None:
        return None
    mag = math.sqrt(v[0] ** 2 + v[1] ** 2)
    if mag < 1e-5:
        return None
    ux = v[0] / mag
    uy = v[1] / mag
    best = None
    for prompt in ["conveyor belt", "gray conveyor belt", "gray mat", "belt"]:
        for c in seg_candidates(FRONT, prompt):
            pts = [p for p in c["pts"] if p[2] < table_z() + 0.06]
            if len(pts) < 100:
                continue
            proj = [p[0] * ux + p[1] * uy for p in pts]
            lat = [-p[0] * uy + p[1] * ux for p in pts]
            lo = quantile(proj, 0.02)
            hi = quantile(proj, 0.98)
            if hi - lo < 0.15:
                continue
            if best is None or len(pts) > best[0]:
                best = (len(pts), lo, hi, prompt, quantile(lat, 0.02), quantile(lat, 0.98))
        if best is not None:
            break
    if best is None:
        note("belt not segmented")
        return None
    note("belt", best[3], "start", round(best[1], 3), "end", round(best[2], 3), "along",
         [round(ux, 3), round(uy, 3)])
    note("belt lateral", round(best[4], 3), round(best[5], 3))
    return {"u": (ux, uy), "end": best[2], "start": best[1], "lat0": best[4], "lat1": best[5]}


def on_belt(c):
    belt = S.get("belt")
    if belt is None:
        return True
    ux, uy = belt["u"]
    a = c["x"] * ux + c["y"] * uy
    l = -c["x"] * uy + c["y"] * ux
    return belt["lat0"] - 0.01 <= l <= belt["lat1"] + 0.01 and belt["start"] - 0.05 <= a <= belt["end"] + 0.02


def plan_intercept(c, p_tcp):
    """Ticks until the gripper is above the cube, and until the grasp completes."""
    t_now = S["steps"]
    pre_z = c["top"] + PRE_GRASP_ABOVE_TOP
    T = 0
    for it in range(4):
        P = cpos(c, t_now + T)
        d = dist3(p_tcp, (P[0], P[1], pre_z))
        T = int(math.ceil(d / SPEED_FREE)) + 4
    descent = int(math.ceil((PRE_GRASP_ABOVE_TOP + 0.02) / DESCENT_SPEED)) + 2
    Tc = T + descent + CLOSE_TICKS + 3
    return T, Tc


def choose_target(cands):
    p_tcp = ee_position()
    belt = S.get("belt")
    best = None
    for c in cands:
        T, Tc = plan_intercept(c, p_tcp)
        P = cpos(c, S["steps"] + Tc)
        v = c.get("v", (0.0, 0.0))
        moving = math.sqrt(v[0] ** 2 + v[1] ** 2) > 1e-5
        slack = 10.0
        if moving:
            if belt is not None:
                slack = belt["end"] - END_MARGIN - (P[0] * belt["u"][0] + P[1] * belt["u"][1])
            else:
                slack = 0.5 - Tc * math.sqrt(v[0] ** 2 + v[1] ** 2)
            if slack < 0:
                continue
        r = math.sqrt(P[0] ** 2 + P[1] ** 2)
        if r < 0.25 or r > 0.82:
            continue
        iso = 0.2
        for o in cands:
            d = dist2((c["x"], c["y"]), (o["x"], o["y"]))
            if d < 0.015:
                continue
            if d < iso:
                iso = d
        c["iso"] = iso
        c["T"] = T
        c["slack"] = slack
        if moving:
            key = -slack + 0.3 * min(iso, 0.075)
        else:
            key = -10.0 + min(iso, 0.075) * 10.0 + 0.5 * c["score"]
            key = key - 1.0          # moving cubes (deadline) first
        if best is None or key > best[0]:
            best = (key, c)
    if best is None:
        return None
    c = best[1]
    note("target", c["color"], [round(c["x"], 3), round(c["y"], 3), round(c["top"], 3)], "v",
         [round(c["v"][0], 5), round(c["v"][1], 5)], "T", c["T"], "slack", round(c["slack"], 3),
         "iso", round(c["iso"], 3), "of", len(cands))
    return c


def track(anchor, z0, z1, yaw0, yaw1, ticks, g, converge=True):
    """Follow the predicted cube track for `ticks` ticks while z and yaw interpolate."""
    st = robot_state()
    q = joint_list(st)
    p = ee_position(st)
    c0 = cpos(anchor, S["steps"])
    off = (p[0] - c0[0], p[1] - c0[1]) if converge else (0.0, 0.0)
    ticks = max(1, ticks)
    for k in range(1, ticks + 1):
        f = float(k) / float(ticks)
        c = cpos(anchor, S["steps"] + 1 + CMD_LEAD)
        x = c[0] + off[0] * (1.0 - f)
        y = c[1] + off[1] * (1.0 - f)
        z = z0 + (z1 - z0) * f
        yw = yaw0 + (yaw1 - yaw0) * f
        qn = solve((x, y, z), yw, q)
        if qn is None:
            note("track IK failed at", [round(x, 3), round(y, 3), round(z, 3)])
            S["yaw"] = yw
            return False
        send(qn, g)
        q = qn
    S["yaw"] = yaw1
    return True


def pick_cycle(colors):
    """Observe, choose the most urgent reachable needed cube, grasp it on the move, drop it in the bin.
    Returns (outcome, colour) with outcome in 'placed', 'none', 'failed'."""
    if not S.get("at_bin"):
        go_observe()
    S["at_bin"] = False
    bv = S.get("belt_v")
    if bv is None or math.sqrt(bv[0] ** 2 + bv[1] ** 2) < 1e-5:
        a = observe_targets(colors)
        hold(OBS_GAP // 2)
        m = observe_targets(colors)
        hold(OBS_GAP - OBS_GAP // 2)
        b = observe_targets(colors)
        if len(b) == 0:
            return "none", None
        assign_velocities(a, m, b, float(OBS_GAP // 2))
    else:
        b = observe_targets(colors)
        for c in b:
            c["v"] = S["belt_v"] if on_belt(c) else (0.0, 0.0)
        note("observed", len(b), "using belt v", [round(S["belt_v"][0], 5), round(S["belt_v"][1], 5)])
        if len(b) == 0:
            return "none", None
    v = S.get("belt_v")
    if v is not None and math.sqrt(v[0] ** 2 + v[1] ** 2) > 1e-5 and not S.get("belt_tried"):
        S["belt_tried"] = True
        S["belt"] = find_belt_end()
    cube = choose_target(b)
    if cube is None:
        return "none", None
    color = cube["color"]
    top = cube["top"]
    pre_z = top + PRE_GRASP_ABOVE_TOP
    P = cpos(cube, S["steps"] + cube["T"])
    move_line((P[0], P[1], pre_z), 0.0, SPEED_FREE, tol=0.012, settle_min=1, settle_max=3, label="pre-grasp")
    t_w = S["steps"]
    pp = cpos(cube, t_w)
    ref, wrist_cands = refine_cube(color, pp[0], pp[1])
    anchor = {"x": pp[0], "y": pp[1], "t": t_w, "v": cube["v"]}
    if ref is None:
        # the cube is not where the prediction put it (e.g. it started moving after the front
        # observation): re-anchor on the nearest same-colour wrist detection
        near = None
        for o in wrist_cands:
            d = dist2((o["x"], o["y"]), pp)
            if d < 0.15 and abs(o["top"] - top) < 0.03 and (near is None or d < near[0]):
                near = (d, o)
        if near is not None:
            o = near[1]
            rect = min_area_yaw([(p[0], p[1]) for p in o["face"]])
            if rect is not None and 0.015 < 0.5 * (rect[1] + rect[2]) < 0.07:
                o["yaw"] = rect[0]
                o["size"] = 0.5 * (rect[1] + rect[2])
                ref = o
                note("wrist re-anchor on nearest", color, [round(o["x"], 3), round(o["y"], 3)], "off",
                     round(near[0], 3))
                # measure this cube's own velocity with a second wrist look a few ticks later
                hold(4)
                t_w2 = S["steps"]
                ref2, wc2 = refine_cube(color, o["x"], o["y"])
                if ref2 is not None and t_w2 > t_w:
                    nv = ((ref2["x"] - o["x"]) / float(t_w2 - t_w), (ref2["y"] - o["y"]) / float(t_w2 - t_w))
                    if math.sqrt(nv[0] ** 2 + nv[1] ** 2) * (t_w2 - t_w) < 0.003:
                        nv = (0.0, 0.0)
                    note("wrist two-shot velocity", [round(nv[0], 5), round(nv[1], 5)])
                    ref = ref2
                    wrist_cands = wc2
                    t_w = t_w2
                    anchor = {"x": ref2["x"], "y": ref2["y"], "t": t_w2, "v": nv}
                    S["two_shot"] = True
    yaw = 0.0
    size = None
    two_shot = S.get("two_shot", False)
    S["two_shot"] = False
    if ref is not None:
        anchor["x"] = ref["x"]
        anchor["y"] = ref["y"]
        if abs(ref["top"] - top) < 0.03:
            top = ref["top"]
        if ref["yaw"] is not None:
            yaw = ref["yaw"]
        size = ref["size"]
        vv = cube["v"]
        dt = float(t_w - cube["t"])
        disp = dist2((ref["x"], ref["y"]), (cube["x"], cube["y"]))
        if two_shot:
            pass
        elif dt > 5 and math.sqrt(vv[0] ** 2 + vv[1] ** 2) <= 1e-5 and disp > 0.02:
            nv = ((ref["x"] - cube["x"]) / dt, (ref["y"] - cube["y"]) / dt)
            note("cube moved although predicted static; long-baseline velocity",
                 [round(nv[0], 5), round(nv[1], 5)])
            anchor["v"] = nv
        elif dt > 5 and math.sqrt(vv[0] ** 2 + vv[1] ** 2) > 1e-5:
            nv = ((ref["x"] - cube["x"]) / dt, (ref["y"] - cube["y"]) / dt)
            rel = math.sqrt((nv[0] - vv[0]) ** 2 + (nv[1] - vv[1]) ** 2) / math.sqrt(vv[0] ** 2 + vv[1] ** 2)
            note("long-baseline velocity", [round(nv[0], 5), round(nv[1], 5)], "rel diff", round(rel, 3))
            if rel < 0.3:
                anchor["v"] = nv
                S["belt_v"] = (0.7 * S["belt_v"][0] + 0.3 * nv[0], 0.7 * S["belt_v"][1] + 0.3 * nv[1])
    else:
        rect = min_area_yaw([(p[0], p[1]) for p in cube["face"]])
        if rect is not None:
            yaw = rect[0]
            size = 0.5 * (rect[1] + rect[2])
    # finger orientation: clearance against every cube seen by the wrist (relative positions are
    # preserved on the belt)
    neigh = []
    for o in wrist_cands:
        if dist2((o["x"], o["y"]), (anchor["x"], anchor["y"])) > 0.015:
            neigh.append(o)
    for o in seg_generic_cubes(WRIST):
        if dist2((o["x"], o["y"]), (anchor["x"], anchor["y"])) > 0.015:
            neigh.append(o)
    alt = yaw + math.pi / 2.0 if yaw < 0 else yaw - math.pi / 2.0
    c_main = finger_clearance(anchor["x"], anchor["y"], yaw, neigh)
    c_alt = finger_clearance(anchor["x"], anchor["y"], alt, neigh)
    if c_alt > c_main + 0.01 and c_main < 0.08:
        yaw = alt
    half = None
    if size is not None and size > 0.02 and size < 0.07:
        half = 0.5 * size
    grasp_z = grasp_height(top, half)
    note("grasp", color, "anchor", [round(anchor["x"], 3), round(anchor["y"], 3)], "z", round(grasp_z, 3),
         "yaw", round(math.degrees(yaw), 1), "clear", round(c_main, 3), round(c_alt, 3), "n_neigh", len(neigh))
    z_now = ee_position()[2]
    n_desc = int(math.ceil((z_now - grasp_z) / DESCENT_SPEED)) + 1
    track(anchor, z_now, grasp_z, S["yaw"], yaw, n_desc, 1.0, converge=True)
    track(anchor, grasp_z, grasp_z, yaw, yaw, 2, 1.0, converge=False)
    c_pred = cpos(anchor, S["steps"])
    p_ee = ee_position()
    note("tracking error at grasp", round(dist2(p_ee, c_pred), 4), "z", round(p_ee[2], 3))
    track(anchor, grasp_z, grasp_z, yaw, yaw, CLOSE_TICKS, 0.0, converge=False)
    S["grip"] = 0.0
    track(anchor, grasp_z, grasp_z + 0.06, yaw, yaw, LIFT_TRACK_TICKS, 0.0, converge=False)
    ratio = gripper_ratio()
    b_ = S["bin"]
    carry_z = max(b_["top"] + CARRY_ABOVE_RIM, table_z() + 0.13, grasp_z + 0.1)
    held = None
    if ratio is not None:
        held = ratio > HOLD_FRACTION and ratio < 0.97
    if held is None:
        p_ee = ee_position()
        move_line((p_ee[0], p_ee[1], carry_z), yaw, SPEED_APPROACH * 1.4, tol=0.012, settle_max=3, label="lift")
        held = not cube_still_on_table(color, anchor["x"], anchor["y"], top)
    if not held:
        note("grasp missed", color)
        set_grip(False)
        return "failed", color
    move_line((b_["x"], b_["y"], carry_z), yaw, SPEED_CARRY, tol=0.01, settle_min=1, settle_max=5, label="to-bin")
    h = holding_object()
    set_grip(False)
    hold(2)
    S["at_bin"] = True
    if h is False:
        note("cube lost during transport")
        return "failed", color
    return "placed", color


def seg_generic_cubes(camera):
    out = []
    for c in seg_candidates(camera, "cube"):
        geo = cube_geometry(c["pts"], None, None)
        if geo is None or geo.get("reject") is not None:
            continue
        if geo["spread"] > 0.08:
            continue
        out.append(geo)
    return out

def press_button():
    btn = S.get("button")
    if btn is None:
        go_observe()
        btn = find_button(FRONT)
    if btn is None:
        note("button not found")
        return False
    S["button"] = btn
    if S["grip"] > 0.5:
        set_grip(True)
    above_z = btn["top"] + 0.10
    move_line((btn["x"], btn["y"], above_z), 0.0, SPEED_FREE, tol=0.01, label="above-button")
    ref = find_button(WRIST, near=(btn["x"], btn["y"]))
    x = btn["x"]
    y = btn["y"]
    top = btn["top"]
    if ref is not None:
        note("wrist button", [round(ref["x"], 3), round(ref["y"], 3), round(ref["top"], 3)])
        x = ref["x"]
        y = ref["y"]
        if abs(ref["top"] - top) < 0.03:
            top = max(top, ref["top"])
        move_line((x, y, above_z), 0.0, SPEED_APPROACH, tol=0.008, label="above-button-refined")
    note("press target", [round(x, 3), round(y, 3)], "top", round(top, 3))
    move_line((x, y, top + 0.02), 0.0, SPEED_FREE * 0.75, tol=0.008, label="pre-press")
    move_line((x, y, top - PRESS_BELOW_TOP), 0.0, 0.004, tol=0.004, settle_min=4, settle_max=8,
              label="press")
    move_line((x, y, top + 0.10), 0.0, SPEED_FREE * 0.75, tol=0.02, settle_max=4, label="release-button")
    return True


COLORS_IN_SCENE = ["red", "green", "blue"]


def main():
    ctx = get_task_context()
    language = str(ctx.language)
    REPORT["language"] = language
    note("task:", language)
    try:
        meta = cam_robomme.get_controller_metadata()
        note("controller metadata:", str(meta)[:600])
    except Exception as exc:
        note("controller metadata unavailable", str(exc)[:100])
    try:
        tmeta = cam_robomme.get_task_metadata()
        note("task metadata:", str(tmeta)[:400])
        ms = None
        try:
            ms = tmeta.get("max_steps")
        except Exception:
            try:
                ms = tmeta.max_steps
            except Exception:
                ms = None
        if ms is not None and int(ms) > 200:
            S["limit"] = int(ms) - 15
            note("step limit from metadata", S["limit"])
    except Exception as exc:
        note("task metadata unavailable", str(exc)[:100])
    try:
        video = cam_robomme.get_conditioning_video()
        n = 0
        try:
            n = len(video)
        except Exception:
            n = -1
        note("conditioning video length", n)
    except Exception as exc:
        note("conditioning video unavailable", str(exc)[:100])

    goal = parse_goal(language)
    if len(goal) == 0:
        note("could not parse goal; defaulting to one red cube")
        goal = [["red", 1]]
    REPORT["goal"] = goal
    for g in goal:
        if g[0] not in COLORS_IN_SCENE:
            COLORS_IN_SCENE.append(g[0])

    st = robot_state()
    S["base"] = st.base_frame
    try:
        S["emb"] = st.embodiment
    except Exception:
        S["emb"] = None
    ee = st.end_effector_poses[ARM]
    S["frame"] = ee.frame
    S["cloud_frame"] = S["frame"]
    S["home_quat"] = tuple(float(v) for v in ee.quaternion_wxyz)
    S["home_pos"] = ee_position(st)
    S["q_home"] = joint_list(st)
    note("base frame", S["base"], "ee frame", S["frame"], "home", [round(v, 3) for v in S["home_pos"]],
         "quat", [round(v, 3) for v in S["home_quat"]])
    S["g_open"] = gripper_reading(st)
    note("gripper open reading", S["g_open"])

    # establish the per-tick joint command path with a harmless hold
    try:
        send(S["q_home"], 1.0)
    except Exception as exc:
        if str(exc).startswith("EPISODE_OVER"):
            raise exc
        note("servo path unavailable:", str(exc)[:200])
        S["servo_ok"] = False
    q_check = solve(S["home_pos"], 0.0, S["q_home"])
    if q_check is not None:
        note("IK self-check joint diff", round(max_abs_diff(q_check, S["q_home"]), 4))
    else:
        note("IK self-check failed")

    seg_table = estimate_table()
    lows = []
    for color in COLORS_IN_SCENE:
        for c in detect_cubes(color, FRONT, 0.3, 1):
            lows.append(c["low"])
    cube_table = None
    if len(lows) > 0:
        cube_table = quantile(lows, 0.1)
    S["table_z"] = None
    S["bin"] = find_bin()
    bin_table = None
    if S["bin"] is not None:
        bin_table = S["bin"]["low"]
    estimates = [v for v in (seg_table, cube_table, bin_table) if v is not None]
    if len(estimates) >= 3:
        S["table_z"] = median(estimates)
    elif len(estimates) >= 1:
        S["table_z"] = min(estimates)
    else:
        S["table_z"] = 0.0
    note("table z: segmentation", seg_table, "cube lows", cube_table, "bin low", bin_table,
         "->", S["table_z"])
    S["button"] = find_button(FRONT)
    if S["bin"] is None:
        S["bin"] = find_bin(WRIST)
    note("bin", None if S["bin"] is None else [round(S["bin"]["x"], 3), round(S["bin"]["y"], 3),
                                                round(S["bin"]["top"], 3), round(S["bin"]["ext"], 3)])
    note("button", None if S["button"] is None else [round(S["button"]["x"], 3),
                                                      round(S["button"]["y"], 3), round(S["button"]["top"], 3)])
    if S["bin"] is None:
        raise ValueError("bin not found")

    remaining = {}
    order = []
    for g in goal:
        if g[0] not in remaining:
            remaining[g[0]] = 0
            order.append(g[0])
        remaining[g[0]] += g[1]
    placed = {}
    for c in order:
        placed[c] = 0
    failures = 0
    waits = 0
    while True:
        todo = [c for c in order if placed[c] < remaining[c]]
        if len(todo) == 0:
            break
        if steps_left() < PRESS_RESERVE + 60:
            note("step budget low; stopping picks")
            break
        outcome, color = pick_cycle(todo)
        note("pick", color, "->", outcome, "steps", S["steps"])
        if outcome != "none":
            S["observed_from_home"] = False
        if outcome == "placed":
            placed[color] += 1
        elif outcome == "none":
            waits += 1
            if not S.get("observed_from_home"):
                S["observed_from_home"] = True
                continue
            hold(8)
        else:
            failures += 1
            if failures > 10:
                note("too many failures")
                break
    REPORT["placed"] = placed
    REPORT["required"] = remaining
    pressed = press_button()
    REPORT["pressed"] = pressed


try:
    main()
except Exception as exc:
    msg = str(exc)
    REPORT["stopped"] = msg[:300]
    print("program stopped:", msg[:300])
REPORT["steps_counted"] = S["steps"]
REPORT["fallback_moves"] = S["fallback_moves"]
REPORT["events"] = REPORT["events"][-120:]
result = REPORT
