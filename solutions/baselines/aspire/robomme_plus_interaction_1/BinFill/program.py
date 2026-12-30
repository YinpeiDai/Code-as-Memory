import math

# BinFill: put the instructed number of coloured cubes into the bin, then press the button.
# Everything task-dependent (cube / bin / button positions, heights, yaw, sizes, colours to
# pick, counts) is derived at runtime from the instruction and from perception. Constants
# below are generic relative offsets, speeds, tolerances and step limits.

ARM = "primary"
FRONT = "front"
WRIST = "wrist"

STEP_LIMIT = 1400          # own cap, kept below the native 1500-step episode limit
PRESS_RESERVE = 110        # steps kept back for pressing the button
SPEED_FREE = 0.018         # m per control tick, free-space transit
SPEED_CARRY = 0.012        # m per control tick, carrying a cube
SPEED_APPROACH = 0.008     # m per control tick, final approach
JOINT_STEP = 0.05          # rad per control tick, joint-space moves
SEG_LEN = 0.04             # m between IK waypoints on a Cartesian line

PRE_GRASP_ABOVE_TOP = 0.09   # pre-grasp TCP height above the cube top (wrist view height)
CARRY_ABOVE_RIM = 0.09       # carry / release TCP height above the bin rim
PRESS_BELOW_TOP = 0.025      # commanded press depth below the button top
HOLD_FRACTION = 0.18         # gripper reading / open reading above this => something held

COLOR_WORDS = ["red", "green", "blue", "yellow", "purple", "orange", "pink", "white", "black"]
NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}

S = {"steps": 0, "over": False, "mode": None, "servo_ok": True, "yaw": 0.0, "grip": 1.0,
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
    """Hue/saturation colour class; tolerant of lighting and tint variation."""
    r = rgb[0] / scale
    g = rgb[1] / scale
    b = rgb[2] / scale
    mx = max(r, g, b)
    mn = min(r, g, b)
    delta = mx - mn
    sat = 0.0 if mx <= 1e-6 else delta / mx
    if mx < 0.10:
        return "black"
    if sat < 0.22 or delta < 0.06:
        if mx > 0.75:
            return "white"
        if mx > 0.25:
            return "gray"
        return "black"
    if mx == r:
        hue = 60.0 * (((g - b) / delta) % 6.0)
    elif mx == g:
        hue = 60.0 * ((b - r) / delta + 2.0)
    else:
        hue = 60.0 * ((r - g) / delta + 4.0)
    if hue < 0:
        hue += 360.0
    if hue < 18.0 or hue >= 335.0:
        return "red"
    if hue < 40.0:
        return "orange"
    if hue < 72.0:
        return "yellow"
    if hue < 170.0:
        return "green"
    if hue < 260.0:
        return "blue"
    if hue < 300.0:
        return "purple"
    return "pink"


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
    if cols is None or color not in ("red", "green", "blue", "yellow", "orange", "purple", "pink"):
        return pts, None
    scale = color_scale(cols)
    keep = []
    for i in range(len(pts)):
        if color_class(cols[i], scale) == color:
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
    if S["steps"] >= STEP_LIMIT:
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
    if color == "any":
        return ["cube", "block", "small cube"]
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
    if c["size"] is not None and (c["size"] > 0.056 or c["size"] < 0.015):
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
    prompts = ["button", "gray button", "round button", "white button", "push button", "red button"]
    best = None
    best_any = None
    for prompt in prompts:
        for c in seg_candidates(camera, prompt):
            if len(c["pts"]) < 4:
                continue
            geo = button_geometry(c["pts"], c["cols"])
            h = geo["top"] - table_z()
            if geo["ext"] > 0.1 or h > 0.08 or h < -0.01:
                continue
            if in_bin(geo["x"], geo["y"]):
                continue
            if near is not None and dist2((geo["x"], geo["y"]), near) > 0.05:
                continue
            if best_any is None or c["score"] > best_any["score"]:
                geo["score"] = c["score"]
                geo["prompt"] = prompt
                best_any = geo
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
    if best is None and best_any is not None and best_any["score"] >= 0.3:
        note("button: no grey candidate; using best-scoring", best_any["prompt"], round(best_any["score"], 3))
        best = best_any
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
    nouns = ("cube", "cubes", "block", "blocks")
    goal = []
    used = set()
    for i in range(len(words)):
        w = words[i]
        if w not in COLOR_WORDS or i in used:
            continue
        # colour followed (within two words) by a cube noun: "two red cubes", "red colored cubes"
        noun_at = None
        for j in range(i + 1, min(len(words), i + 3)):
            if words[j] in nouns:
                noun_at = j
                break
        # or a cube noun shortly before: "two cubes of red colour"
        if noun_at is None:
            for j in range(max(0, i - 3), i):
                if words[j] in ("cube", "cubes", "block", "blocks"):
                    noun_at = j
                    break
        if noun_at is None:
            continue
        n = None
        lo = min(i, noun_at)
        for j in range(lo - 1, max(-1, lo - 3), -1):
            if words[j] in NUMBER_WORDS:
                n = NUMBER_WORDS[words[j]]
                break
            if words[j].isdigit():
                n = int(words[j])
                break
        if n is None:
            n = 1
        used.add(i)
        goal.append([w, n])
    if len(goal) == 0:
        # colourless instruction: "put three cubes into the bin"
        for i in range(len(words)):
            if words[i] in ("cube", "cubes", "block", "blocks") and i >= 1:
                prev = words[i - 1]
                if prev in NUMBER_WORDS or prev.isdigit():
                    n = NUMBER_WORDS[prev] if prev in NUMBER_WORDS else int(prev)
                    goal.append(["any", n])
                    break
    return goal


def steps_left():
    return STEP_LIMIT - S["steps"]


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


def pick_and_place(color):
    """One attempt cycle for a cube of `color`. Returns 'placed', 'none', or 'failed'."""
    go_observe()
    cube, others = choose_cube(color)
    if cube is None:
        return "none"
    x = cube["x"]
    y = cube["y"]
    top = cube["top"]
    pre_z = top + PRE_GRASP_ABOVE_TOP
    move_line((x, y, pre_z), 0.0, SPEED_FREE, tol=0.01, label="pre-grasp")
    ref, wrist_cands = refine_cube(color, x, y)
    yaw = 0.0
    size = None
    if ref is not None:
        x = ref["x"]
        y = ref["y"]
        if abs(ref["top"] - top) < 0.03:
            top = ref["top"]
        if ref["yaw"] is not None:
            yaw = ref["yaw"]
        size = ref["size"]
    else:
        rect = min_area_yaw([(p[0], p[1]) for p in cube["face"]])
        if rect is not None:
            yaw = rect[0]
            size = 0.5 * (rect[1] + rect[2])
    # choose between the two finger orientations that align with the cube faces
    alt = yaw + math.pi / 2.0 if yaw < 0 else yaw - math.pi / 2.0
    neigh = [o for o in others if dist2((o["x"], o["y"]), (x, y)) > 0.015]
    c_main = finger_clearance(x, y, yaw, neigh)
    c_alt = finger_clearance(x, y, alt, neigh)
    if c_alt > c_main + 0.01 and c_main < 0.08:
        yaw = alt
    half = None
    if size is not None and size > 0.02 and size < 0.07:
        half = 0.5 * size
    grasp_z = grasp_height(top, half)
    note("grasp target", [round(x, 3), round(y, 3), round(grasp_z, 3)], "yaw",
         round(math.degrees(yaw), 1), "top", round(top, 3))
    b = S["bin"]
    carry_z = max(b["top"] + CARRY_ABOVE_RIM, table_z() + 0.13, grasp_z + 0.1)
    held = False
    for attempt in range(3):
        move_line((x, y, grasp_z + 0.05), yaw, SPEED_FREE, tol=0.008, label="above-grasp")
        move_line((x, y, grasp_z), yaw, SPEED_APPROACH, tol=0.006, settle_max=10, label="grasp")
        set_grip(True)
        ratio = gripper_ratio()
        move_line((x, y, carry_z), yaw, SPEED_APPROACH * 1.4, tol=0.01, label="lift")
        if ratio is not None and ratio > HOLD_FRACTION and ratio < 0.97:
            S["grip_informative"] = True
            held = True
        else:
            if ratio is not None and S["grip_informative"]:
                on_table = True
            else:
                on_table = cube_still_on_table(color, x, y, top)
            if not on_table:
                note("gripper reading inconclusive (", ratio, "); cube not seen on table -> treat as held")
                held = True
        if held:
            break
        note("grasp missed, attempt", attempt)
        set_grip(False)
        if attempt == 2 or steps_left() < PRESS_RESERVE + 60:
            break
        ref2, wc = refine_cube(color, x, y)
        if ref2 is None:
            return "failed"
        x = ref2["x"]
        y = ref2["y"]
        if abs(ref2["top"] - top) < 0.03:
            top = ref2["top"]
            grasp_z = grasp_height(top, half)
        if ref2["yaw"] is not None:
            yaw = ref2["yaw"]
    if not held:
        return "failed"
    move_line((b["x"], b["y"], carry_z), yaw, SPEED_CARRY, tol=0.008, settle_max=14, label="to-bin")
    h = None
    if S["grip_informative"]:
        h = holding_object()
    set_grip(False)
    hold(3)
    if h is False:
        note("cube lost during transport")
        return "failed"
    return "placed"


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
        note("controller metadata:", str(meta)[:1500])
    except Exception as exc:
        note("controller metadata unavailable", str(exc)[:100])
    try:
        tmeta = cam_robomme.get_task_metadata()
        note("task metadata:", str(tmeta)[:1500])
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
        try:
            note("conditioning video type", str(type(video)), str(video)[:300])
        except Exception:
            pass
        try:
            first = video[0]
            note("conditioning frame 0:", str(type(first)), str(first)[:300])
        except Exception as exc:
            note("conditioning frame inspect failed", str(exc)[:100])
    except Exception as exc:
        note("conditioning video unavailable", str(exc)[:100])

    goal = parse_goal(language)
    if len(goal) == 0:
        note("could not parse goal; defaulting to one cube of any colour")
        goal = [["any", 1]]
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
        if steps_left() < PRESS_RESERVE:
            note("step budget low; stopping picks")
            break
        color = todo[0]
        outcome = pick_and_place(color)
        note("pick", color, "->", outcome, "steps", S["steps"])
        if outcome == "placed":
            placed[color] += 1
        elif outcome == "none":
            # try another colour first, else wait for cubes to appear
            other_done = False
            for c2 in todo[1:]:
                if steps_left() < PRESS_RESERVE:
                    break
                o2 = pick_and_place(c2)
                note("pick", c2, "->", o2, "steps", S["steps"])
                if o2 == "placed":
                    placed[c2] += 1
                    other_done = True
                    break
            if not other_done:
                waits += 1
                if waits > 12:
                    note("giving up waiting for cubes")
                    break
                hold(20)
        else:
            failures += 1
            if failures > 6:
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
