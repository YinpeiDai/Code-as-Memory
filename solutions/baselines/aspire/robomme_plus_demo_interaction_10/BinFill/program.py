import math

# BinFill: put the instructed number of coloured cubes into the bin, then press the button.
# Everything task-dependent (cube / bin / button positions, heights, yaw, sizes, colours to
# pick, counts) is derived at runtime from the instruction and from perception. Constants
# below are generic relative offsets, speeds, tolerances and step limits.

ARM = "primary"
FRONT = "front"
WRIST = "wrist"

STEP_LIMIT = 1480          # native per-episode control-step cap is 1500; keep a small margin
PRESS_RESERVE = 110        # steps kept back for pressing the button
SPEED_FREE = 0.022         # m per control tick, free-space transit
SPEED_CARRY = 0.015        # m per control tick, carrying a cube
SPEED_APPROACH = 0.008     # m per control tick, final approach
JOINT_STEP = 0.06          # rad per control tick, joint-space moves
SEG_LEN = 0.04             # m between IK waypoints on a Cartesian line

PRE_GRASP_ABOVE_TOP = 0.09   # pre-grasp TCP height above the cube top (wrist view height)
CARRY_ABOVE_RIM = 0.09       # carry / release TCP height above the bin rim
PRESS_BELOW_TOP = 0.025      # commanded press depth below the button top
HOLD_FRACTION = 0.18         # gripper reading / open reading above this => something held
SAT_MIN = 0.7                # saturation above which a pixel counts as a cube colour (table is ~0.3-0.75 at hue 10-30)

COLOR_WORDS = ["red", "green", "blue", "yellow", "purple", "orange", "cyan", "magenta", "pink", "white", "black"]
COLOR_ALIAS = {"magenta": "purple", "pink": "purple"}
NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}

S = {"steps": 0, "over": False, "mode": None, "servo_ok": True, "yaw": 0.0, "grip": 1.0,
     "v": (0.0, 0.0), "v_n": 0, "seen_along": [], "belt_pts": None, "cmd_pos": None, "blacklist": [],
     "g_open": None, "consec_err": 0, "fallback_moves": 0, "servo_moves": 0,
     "grip_informative": False}
REPORT = {"events": []}


def note(*parts):
    text = "[" + str(S["steps"]) + "] " + " ".join(str(p) for p in parts)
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
    # Hue/saturation classification: invariant to global brightness (dimmed lighting).
    r = rgb[0] / scale
    g = rgb[1] / scale
    b = rgb[2] / scale
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx < 0.05:
        return "black"
    sat = (mx - mn) / mx
    if sat < SAT_MIN:
        if sat < 0.2:
            if mx > 0.75:
                return "white"
            if mx > 0.2:
                return "gray"
            return "black"
        return "other"
    d = mx - mn
    if mx == r:
        h = 60.0 * (((g - b) / d) % 6.0)
    elif mx == g:
        h = 60.0 * ((b - r) / d + 2.0)
    else:
        h = 60.0 * ((r - g) / d + 4.0)
    if h < 20.0 or h >= 340.0:
        return "red"
    if h < 50.0:
        return "orange"
    if h < 90.0:
        return "yellow"
    if h < 150.0:
        return "green"
    if h < 210.0:
        return "cyan"
    if h < 270.0:
        return "blue"
    return "purple"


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
    if cols is None or color not in ("red", "green", "blue", "yellow", "orange", "cyan", "purple"):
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
    for i in range(min(len(items), 16)):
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


def detect_any_cubes(camera):
    found = []
    for prompt in ["cube", "small block"]:
        for c in seg_candidates(camera, prompt):
            if c["score"] < 0.15:
                continue
            geo = cube_geometry(c["pts"], None, None)
            if geo is None or geo.get("reject") is not None:
                continue
            if geo["spread"] > 0.07:
                continue
            # a cube sits on the support surface and is saturated-coloured: rejects the gripper's
            # own grey fingers seen by the wrist camera, the button, and table patches
            h = geo["top"] - table_z()
            if h < 0.015 or h > 0.10:
                continue
            if c["cols"] is None:
                continue
            scale = color_scale(c["cols"])
            chroma = 0
            for col in c["cols"]:
                if color_class(col, scale) in ("red", "orange", "yellow", "green", "cyan", "blue", "purple"):
                    chroma += 1
            if chroma < 0.5 * len(c["cols"]):
                continue
            geo["score"] = c["score"]
            geo["color"] = "any"
            found.append(geo)
        if len(found) >= 3:
            break
    return found


def valid_table_cube(c):
    r = math.sqrt(c["x"] * c["x"] + c["y"] * c["y"])
    if r < REACH_MIN or r > REACH_MAX:
        return False
    if not moving():
        for bad in S["blacklist"]:
            if dist2(bad, (c["x"], c["y"])) < 0.03:
                return False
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
    others = list(cands)
    for oc in COLORS_IN_SCENE:
        if oc != color:
            others.extend([c for c in detect_cubes(oc, FRONT, 0.3, 1)])
    # distractor cubes of any colour (the scene may hold colours the goal never names)
    others.extend(detect_any_cubes(FRONT))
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
            goal.append([COLOR_ALIAS.get(w, w), n])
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


# ---------------------------------------------------------------- moving-belt support
# Cubes may ride a conveyor. Every perception result is time-stamped with the control step it
# was taken at; positions are extrapolated with a belt velocity estimated at runtime from
# repeated detections (zero velocity reduces everything to the static behaviour).

LEAD_TICKS = 2             # controller lag compensation when tracking a moving target
TRACK_LAT_STEP = 0.014     # max lateral pursuit step per tick (on top of the belt motion)
TRACK_YAW_STEP = 0.06      # rad per tick wrist rotation while tracking
END_MARGIN = 0.02          # a cube must still be this far before the belt end when grasped
MOVING_SPEED = 0.0004      # m per step; slower than this the scene is treated as static
VEL_GAP = 6                # ticks between the two detections used to measure belt velocity
VEL_GAP_FIRST = 10         # longer baseline for the very first velocity sample
YAW_LIMIT = 0.9            # preferred wrist yaw range (~52 deg): wider yaws hit joint-7 limits when carrying sideways
YAW_LIMIT_ALT = 1.2        # a neighbour-avoiding alternative yaw may go this far
REACH_MIN = 0.28           # horizontal distance from the arm base below which a cube is not a target
REACH_MAX = 0.85


def vel():
    return S["v"]


def moving():
    v = S["v"]
    return math.sqrt(v[0] * v[0] + v[1] * v[1]) > MOVING_SPEED


def pred(c, at_step):
    v = S["v"]
    dt = at_step - c["t"]
    return (c["x"] + v[0] * dt, c["y"] + v[1] * dt)


def along(p):
    v = S["v"]
    sp = math.sqrt(v[0] * v[0] + v[1] * v[1])
    if sp < 1e-9:
        return 0.0
    return (p[0] * v[0] + p[1] * v[1]) / sp


def belt_end():
    """Downstream end of the belt along the motion direction (None if unknown)."""
    if not moving():
        return None
    ends = []
    b = S.get("belt_pts")
    if b:
        ends.append(quantile([along(p) for p in b], 0.995))
    if len(ends) == 0:
        if len(S["seen_along"]) > 0:
            return max([along(p) for p in S["seen_along"]])
        return None
    return ends[0]


def find_belt():
    best = None
    for prompt in ["conveyor belt", "gray striped mat", "gray mat", "gray platform"]:
        for c in seg_candidates(FRONT, prompt):
            pts = c["pts"]
            if len(pts) < 100:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ext = max(quantile(xs, 0.98) - quantile(xs, 0.02), quantile(ys, 0.98) - quantile(ys, 0.02))
            if ext < 0.25 or ext > 1.5:
                continue
            if best is None or c["score"] > best[0]:
                best = (c["score"], pts, ext, prompt)
        if best is not None and best[0] >= 0.3:
            break
    if best is None:
        note("belt: no mat/belt segmentation")
        return None
    pts = best[1]
    stride = max(1, len(pts) // 600)
    sub = [(p[0], p[1]) for p in pts[::stride]]
    note("belt segmented by", best[3], "score", round(best[0], 3), "ext", round(best[2], 3), "pts", len(sub))
    return sub


def detect_all_colors(colors):
    out = []
    for col in colors:
        for c in detect_cubes(col, FRONT, 0.3, 1):
            c["t"] = S["steps"]
            out.append(c)
    return out


def update_velocity(d1, d2):
    dt = 0
    if len(d1) > 0 and len(d2) > 0:
        dt = d2[0]["t"] - d1[0]["t"]
    if dt <= 0:
        return False
    vxs = []
    vys = []
    for b in d2:
        best = None
        for a in d1:
            if a["color"] != b["color"]:
                continue
            d = dist2((a["x"], a["y"]), (b["x"], b["y"]))
            if d > 0.012 * dt + 0.01:
                continue
            if best is None or d < best[0]:
                best = (d, a)
        if best is None:
            continue
        a = best[1]
        vxs.append((b["x"] - a["x"]) / dt)
        vys.append((b["y"] - a["y"]) / dt)
    if len(vxs) == 0:
        return False
    vx = median(vxs)
    vy = median(vys)
    if S["v_n"] == 0:
        S["v"] = (vx, vy)
    else:
        w = 0.5 if S["v_n"] < 3 else 0.3
        S["v"] = (S["v"][0] * (1 - w) + vx * w, S["v"][1] * (1 - w) + vy * w)
    S["v_n"] += 1
    note("velocity sample", [round(vx, 5), round(vy, 5)], "from", len(vxs), "matches over", dt,
         "ticks -> v", [round(S["v"][0], 5), round(S["v"][1], 5)])
    return True


def refine_velocity(c_old, c_new):
    dt = c_new["t"] - c_old["t"]
    if dt < 12 or S["v_n"] == 0:
        return
    vx = (c_new["x"] - c_old["x"]) / dt
    vy = (c_new["y"] - c_old["y"]) / dt
    if abs(vx - S["v"][0]) + abs(vy - S["v"][1]) > 0.0015:
        note("velocity refine rejected", [round(vx, 5), round(vy, 5)])
        return
    S["v"] = (0.6 * S["v"][0] + 0.4 * vx, 0.6 * S["v"][1] + 0.4 * vy)
    note("velocity refined ->", [round(S["v"][0], 5), round(S["v"][1], 5)])


def refine_at(color, guess, radius):
    cands = detect_cubes(color, WRIST, 0.25)
    best = None
    for c in cands:
        d = dist2((c["x"], c["y"]), guess)
        if d > radius:
            continue
        if best is None or d < best[0]:
            best = (d, c)
    if best is None:
        note("wrist refine: no", color, "near", [round(guess[0], 3), round(guess[1], 3)], "cands", len(cands))
        return None, cands
    c = best[1]
    c["t"] = S["steps"]
    rect = min_area_yaw([(p[0], p[1]) for p in c["face"]])
    c["yaw"] = None
    c["size"] = None
    if rect is not None:
        c["yaw"] = rect[0]
        c["size"] = 0.5 * (rect[1] + rect[2])
    note("wrist refine", [round(c["x"], 3), round(c["y"], 3), round(c["top"], 3)],
         "yaw", None if c["yaw"] is None else round(math.degrees(c["yaw"]), 1),
         "size", None if c["size"] is None else round(c["size"], 3), "shift", round(best[0], 3))
    if c["size"] is not None and (c["size"] > 0.056 or c["size"] < 0.015):
        note("wrist refine: implausible size, keeping position only")
        c["yaw"] = None
        c["size"] = None
    for o in cands:
        o["t"] = S["steps"]
    return c, cands


def servo_track(ref, z_goal, yaw_goal, grip, max_ticks, dwell, desc_step, label=""):
    """Per-tick IK pursuit of a (possibly moving) target ref at height z_goal."""
    cmd = S.get("cmd_pos")
    if cmd is None or dist3(cmd, ee_position()) > 0.03:
        cmd = ee_position()
    cmd = [cmd[0], cmd[1], cmd[2]]
    yaw_cmd = S["yaw"]
    seed = S.get("last_q")
    if seed is None:
        seed = joint_list()
    v = S["v"]
    sp = math.sqrt(v[0] * v[0] + v[1] * v[1])
    settled = 0
    lat_err = 1.0
    S["grip"] = grip
    for k in range(max_ticks):
        want = pred(ref, S["steps"] + LEAD_TICKS)
        dx = want[0] - cmd[0]
        dy = want[1] - cmd[1]
        dd = math.sqrt(dx * dx + dy * dy)
        lim = TRACK_LAT_STEP + sp
        if dd > lim:
            dx *= lim / dd
            dy *= lim / dd
        cmd[0] += dx
        cmd[1] += dy
        lat_err = dist2(want, cmd)
        dyaw = yaw_goal - yaw_cmd
        if abs(dyaw) > TRACK_YAW_STEP:
            dyaw = TRACK_YAW_STEP if dyaw > 0 else -TRACK_YAW_STEP
        yaw_cmd += dyaw
        yaw_done = abs(yaw_goal - yaw_cmd) < 0.02
        if cmd[2] > z_goal:
            if lat_err < 0.015 and abs(yaw_goal - yaw_cmd) < 0.3:
                cmd[2] = max(z_goal, cmd[2] - desc_step)
        elif cmd[2] < z_goal:
            cmd[2] = min(z_goal, cmd[2] + desc_step)
        q = solve(cmd, yaw_cmd, seed)
        if q is None:
            note("track IK failed", label, [round(c, 3) for c in cmd])
            q = seed
        else:
            seed = q
        send(q, grip)
        if abs(cmd[2] - z_goal) < 1e-4 and lat_err < 0.004 and yaw_done:
            settled += 1
            if settled >= dwell:
                break
    S["yaw"] = yaw_cmd
    S["cmd_pos"] = cmd
    ee = ee_position()
    want = pred(ref, S["steps"])
    note("track", label, "ticks", k + 1, "ee", [round(c, 3) for c in ee], "target",
         [round(want[0], 3), round(want[1], 3), round(z_goal, 3)])
    return dist2(ee, want), ee[2] - z_goal


def feasible(c, extra_ticks, margin=None):
    """Will cube c still be on the belt (with margin) after extra_ticks more steps?"""
    if margin is None:
        margin = END_MARGIN
    end = belt_end()
    if end is None:
        return True
    p = pred(c, S["steps"] + extra_ticks)
    return along(p) < end - margin


def approach_ticks(c):
    p = pred(c, S["steps"])
    d = dist3(ee_position(), (p[0], p[1], c["top"] + PRE_GRASP_ABOVE_TOP))
    return int(d / SPEED_FREE) + 12


def neighbour_offsets(c, pool):
    rel = []
    for o in pool:
        if abs(o["t"] - c["t"]) > 0:
            po = pred(o, c["t"])
        else:
            po = (o["x"], o["y"])
        d = dist2(po, (c["x"], c["y"]))
        if d < 0.015 or d > 0.12:
            continue
        rel.append({"x": po[0] - c["x"], "y": po[1] - c["y"]})
    return rel


def nearest_yaw(yaw, current):
    """Equivalent cube yaw (90-degree symmetry) closest to the current wrist yaw, within limits."""
    best = None
    for k in (-2, -1, 0, 1, 2):
        y = yaw + k * math.pi / 2.0
        if abs(y) > YAW_LIMIT:
            continue
        d = abs(y - current)
        if best is None or d < best[0]:
            best = (d, y)
    if best is None:
        return yaw
    return best[1]


def wrist_neighbours(ref):
    pool = []
    for o in detect_any_cubes(WRIST):
        o["t"] = S["steps"]
        pool.append(o)
    return pool


def pick_moving(cube, pool):
    """One pick-and-place cycle on a (possibly moving) cube. Returns placed/failed/late."""
    color = cube["color"]
    top = cube["top"]
    hover_z = top + PRE_GRASP_ABOVE_TOP
    yaw = 0.0
    rect = min_area_yaw([(p[0], p[1]) for p in cube["face"]])
    if rect is not None:
        yaw = nearest_yaw(rect[0], S["yaw"])
    t_app = approach_ticks(cube)
    p_arr = pred(cube, S["steps"] + t_app)
    note("approach", color, "pred arrival", [round(p_arr[0], 3), round(p_arr[1], 3)], "in", t_app, "ticks")
    move_line((p_arr[0], p_arr[1], hover_z), yaw, SPEED_FREE, tol=0.012, settle_max=4, label="pre-grasp")
    S["cmd_pos"] = None
    guess = pred(cube, S["steps"])
    ref, wc = refine_at(color, guess, 0.05)
    if ref is None:
        ref, wc = refine_at(color, guess, 0.09)
    if ref is None:
        return "failed"
    refine_velocity(cube, ref)
    if abs(ref["top"] - top) < 0.03:
        top = ref["top"]
    size = ref["size"]
    if ref["yaw"] is not None:
        yaw = ref["yaw"]
    if not feasible(ref, 24, 0.0):
        note("cube will leave the belt before the grasp completes")
        return "late"
    # finger orientation: avoid closing onto a neighbour of any colour (same-instant positions);
    # otherwise use the equivalent yaw needing the least wrist rotation
    pool_w = [o for o in wc if o is not ref] + wrist_neighbours(ref)
    neigh = neighbour_offsets(ref, pool_w)
    y_a = nearest_yaw(yaw, S["yaw"])
    y_b = y_a + math.pi / 2.0 if y_a < 0.0 else y_a - math.pi / 2.0
    if abs(y_b) > YAW_LIMIT_ALT:
        y_b = None
    yaw = y_a
    if y_b is not None:
        c_a = finger_clearance(0.0, 0.0, y_a, neigh)
        c_b = finger_clearance(0.0, 0.0, y_b, neigh)
        if c_b > c_a + 0.01 and c_a < 0.08:
            yaw = y_b
        note("finger clearance", round(c_a, 3), "alt", round(c_b, 3), "neighbours", len(neigh),
             "yaw", round(math.degrees(yaw), 1))
    half = None
    if size is not None and size > 0.02 and size < 0.07:
        half = 0.5 * size
    grasp_z = grasp_height(top, half)
    b = S["bin"]
    carry_z = max(b["top"] + CARRY_ABOVE_RIM, table_z() + 0.13, grasp_z + 0.1)
    for attempt in range(3):
        note("grasp", color, "attempt", attempt, "z", round(grasp_z, 3), "yaw", round(math.degrees(yaw), 1))
        servo_track(ref, hover_z - 0.04, yaw, 1.0, 30, 1, SPEED_FREE, label="align")
        lat, dz = servo_track(ref, grasp_z, yaw, 1.0, 30, 2, SPEED_APPROACH, label="descend")
        if dz > 0.02:
            note("descent blocked (", round(dz, 3), "above grasp height)")
        servo_track(ref, grasp_z, yaw, 0.0, 9, 99, SPEED_APPROACH, label="close")
        ratio = gripper_ratio()
        servo_track(ref, grasp_z + 0.03, yaw, 0.0, 6, 1, 0.01, label="unstick")
        held = ratio is not None and ratio > HOLD_FRACTION
        if ratio is None:
            held = True
        if held:
            break
        note("grasp missed, attempt", attempt, "ratio", ratio)
        S["grip"] = 1.0
        servo_track(ref, hover_z, yaw, 1.0, 14, 1, 0.012, label="re-hover")
        if steps_left() < PRESS_RESERVE + 80:
            return "failed"
        guess = pred(ref, S["steps"])
        ref2, wc = refine_at(color, guess, 0.06)
        if ref2 is None:
            return "failed"
        ref = ref2
        if abs(ref["top"] - top) < 0.03:
            top = ref["top"]
            grasp_z = grasp_height(top, half)
        if ref["yaw"] is not None:
            yaw = nearest_yaw(ref["yaw"], S["yaw"])
        if not feasible(ref, 24, 0.0):
            return "late"
    if not held:
        set_grip(False)
        return "failed"
    S["cmd_pos"] = None
    ee = ee_position()
    move_line((ee[0], ee[1], carry_z), S["yaw"], SPEED_APPROACH * 1.6, tol=0.012, settle_max=3, label="lift")
    r2 = gripper_ratio()
    if r2 is not None and r2 < HOLD_FRACTION:
        note("cube slipped during lift")
        set_grip(False)
        return "failed"
    move_line((b["x"], b["y"], carry_z), 0.0, SPEED_CARRY, tol=0.01, settle_max=10, label="to-bin")
    h = holding_object()
    set_grip(False)
    hold(3)
    if h is False:
        note("cube lost during transport")
        return "failed"
    return "placed"


def gather_candidates(needed_colors):
    """Detect needed-colour cubes twice (VEL_GAP ticks apart) to measure belt velocity."""
    d1 = detect_all_colors(needed_colors)
    others1 = detect_all_colors([c for c in COLORS_IN_SCENE if c not in needed_colors])
    if len(d1) + len(others1) > 0 and S["v_n"] < 3:
        hold(VEL_GAP_FIRST if S["v_n"] == 0 else VEL_GAP)
        d2 = detect_all_colors(needed_colors)
        others2 = detect_all_colors([c for c in COLORS_IN_SCENE if c not in needed_colors])
        update_velocity(d1 + others1, d2 + others2)
        if len(d2) == 0 and len(d1) > 0:
            d2 = d1
    else:
        d2 = d1
        others2 = others1
    for c in d2 + others2:
        S["seen_along"].append((c["x"], c["y"]))
    if len(S["seen_along"]) > 200:
        S["seen_along"] = S["seen_along"][-200:]
    valid = [c for c in d2 if valid_table_cube(c)]
    return valid, d2 + others2


def choose_target(cands):
    """Most downstream cube that can still be caught (strict margin first, then any chance)."""
    best = None
    for c in cands:
        t_need = approach_ticks(c) + 28
        if not feasible(c, t_need):
            continue
        if moving():
            key = along(pred(c, S["steps"]))
        else:
            key = c["score"]
        if best is None or key > best[0]:
            best = (key, c)
    if best is not None:
        return best[1]
    for c in cands:
        t_need = approach_ticks(c) + 26
        if not feasible(c, t_need, 0.0):
            note("skip", c["color"], "cube at", [round(c["x"], 3), round(c["y"], 3)], "- cannot be caught before belt end")
            continue
        if moving():
            key = along(pred(c, S["steps"]))
        else:
            key = c["score"]
        if best is None or key > best[0]:
            best = (key, c)
    if best is None:
        return None
    return best[1]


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
    S["belt_pts"] = find_belt()
    failures = 0
    waits = 0
    while True:
        todo = [c for c in order if placed[c] < remaining[c]]
        if len(todo) == 0:
            break
        if steps_left() < PRESS_RESERVE:
            note("step budget low; stopping picks")
            break
        at_home = dist3(ee_position(), S["home_pos"]) < 0.03
        cands, seen = gather_candidates(todo)
        target = choose_target(cands)
        if target is None and not at_home:
            go_observe()
            cands, seen = gather_candidates(todo)
            target = choose_target(cands)
        if target is None:
            waits += 1
            if waits % 5 == 1:
                note("waiting for a reachable", todo, "cube; steps", S["steps"], "cands", len(cands))
            hold(6)
            continue
        note("target", target["color"], [round(target["x"], 3), round(target["y"], 3), round(target["top"], 3)],
             "score", round(target["score"], 3), "v", [round(S["v"][0], 5), round(S["v"][1], 5)],
             "belt end", belt_end())
        s_before = S["steps"]
        outcome = pick_moving(target, seen)
        note("pick", target["color"], "->", outcome, "steps", S["steps"])
        if outcome == "failed":
            S["blacklist"].append((target["x"], target["y"]))
            if S["steps"] - s_before < 3:
                hold(4)
        if outcome == "placed":
            placed[target["color"]] += 1
        elif outcome == "failed":
            failures += 1
            if failures > 8:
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
REPORT["velocity"] = [S["v"][0], S["v"][1]]
REPORT["events"] = REPORT["events"][-120:]
result = REPORT
