import math

# BinFill (RoboMME-Plus): put the instructed number of coloured cubes into the bin, then press the button.
# Everything task-dependent (cube / bin / button positions, heights, yaw, sizes, colours to pick, counts,
# and the velocity of a moving conveyor if there is one) is derived at runtime from the instruction and
# from perception. Constants below are generic relative offsets, speeds, tolerances and step limits.
#
# v01 vs v00: lighting-invariant colour classes; cubes may ride a moving belt, so every detection is
# time-tagged with the program's own control-tick counter (perception does not advance time), a belt
# velocity is estimated from repeated detections, and the grasp is a tracked trajectory (align, descend,
# close while moving with the cube); wrap-aware cube choice; step limit taken from controller metadata.

ARM = "primary"
FRONT = "front"
WRIST = "wrist"

STEP_LIMIT = 1485          # native per-episode control-step cap (overridden by metadata if found)
PRESS_RESERVE = 110        # steps kept back for pressing the button
SPEED_FREE = 0.018         # m per control tick, free-space transit
SPEED_CARRY = 0.012        # m per control tick, carrying a cube
SPEED_APPROACH = 0.008     # m per control tick, final approach
SPEED_ALIGN = 0.011        # m per control tick, aligning over a (possibly moving) cube
JOINT_STEP = 0.05          # rad per control tick, joint-space moves
SEG_LEN = 0.04             # m between IK waypoints on a Cartesian line
LEAD_TICKS = 2             # command a tracked reference this many ticks ahead (controller lag)
WP_EVERY = 3               # ticks between IK knots on a tracked trajectory
PRE_CLOSE_SETTLE = 4       # ticks at grasp height before the gripper closes
CLOSE_TICKS = 6            # ticks the gripper is commanded closed while still tracking
MOVING_SPEED = 0.0002      # m per tick; slower than this counts as a static scene
WRAP_MARGIN = 0.05         # m kept before the downstream end of the belt at grasp completion

PRE_GRASP_ABOVE_TOP = 0.09   # pre-grasp TCP height above the cube top (wrist view height)
ALIGN_ABOVE_GRASP = 0.06     # height above the grasp point for the align phase
CARRY_ABOVE_RIM = 0.09       # carry / release TCP height above the bin rim
PRESS_BELOW_TOP = 0.025      # commanded press depth below the button top
HOLD_FRACTION = 0.18         # gripper reading / open reading above this => something held
MAX_CUBE_SPREAD = 0.065      # m; larger single-cube masks are merged / not a cube
MAX_CUBE_HEIGHT = 0.10       # m above table; higher = carried or not on the work surface

COLOR_WORDS = ["red", "green", "blue", "yellow", "purple", "orange", "white", "black"]
NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}

S = {"steps": 0, "over": False, "mode": None, "servo_ok": True, "yaw": 0.0, "grip": 1.0,
     "g_open": None, "consec_err": 0, "fallback_moves": 0, "servo_moves": 0,
     "grip_informative": False, "vel": (0.0, 0.0), "moving": False, "anchors": [],
     "belt_end": None, "at_home": True, "limit": STEP_LIMIT}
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


def trimmed_mean(values, cut):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return None
    k = int(n * cut)
    core = ordered[k:n - k]
    if len(core) == 0:
        core = ordered
    return sum(core) / float(len(core))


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
    # chromaticity based (ratios, not absolute levels) so it holds under dim and bright lighting
    r = rgb[0] / scale
    g = rgb[1] / scale
    b = rgb[2] / scale
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx < 0.06:
        return "black"
    sat = (mx - mn) / mx
    if sat < 0.25:
        if mx > 0.75:
            return "white"
        if mx > 0.12:
            return "gray"
        return "black"
    if r >= g and r >= b and g < 0.4 * r and b < 0.4 * r:
        return "red"
    if g >= r and g >= b and r < 0.55 * g and b < 0.55 * g:
        return "green"
    if b >= r and b >= g and r < 0.55 * b and g < 0.55 * b:
        return "blue"
    if g >= 0.8 * r and g <= 1.25 * r and b < 0.4 * min(r, g):
        return "yellow"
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
    if cols is None or color not in ("red", "green", "blue", "yellow"):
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
    x = trimmed_mean([p[0] for p in face], 0.15)
    y = trimmed_mean([p[1] for p in face], 0.15)
    low = quantile(zs, 0.03)
    xs = [p[0] for p in use]
    ys = [p[1] for p in use]
    spread = max(quantile(xs, 0.95) - quantile(xs, 0.05), quantile(ys, 0.95) - quantile(ys, 0.05))
    return {"x": x, "y": y, "top": top, "low": low, "n": len(use), "frac": frac,
            "spread": spread, "face": face, "t": S["steps"]}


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


def make_spec(anchor, z0, yaw0, n0):
    """Tracked reference. anchor: dict with x, y, t (tick the x/y were observed). The reference starts at
    the current TCP pose, reaches (anchor at arrival, z0, yaw0) after n0 ticks, then follows the anchor
    (which moves with the belt velocity) through further phases appended with add_phase()."""
    st = robot_state()
    return {"p0": ee_position(st), "q0": joint_list(st), "y0": S["yaw"], "t0": S["steps"],
            "ax": anchor["x"], "ay": anchor["y"], "at": anchor["t"], "vel": S["vel"],
            "phases": [[n0, z0, yaw0]], "freeze": None, "g_before": S["grip"], "close_at": None,
            "g_after": S["grip"]}


def add_phase(spec, n, z, yaw, ease_out=False):
    spec["phases"].append([max(1, int(n)), z, yaw, ease_out])


def spec_total(spec):
    total = 0
    for ph in spec["phases"]:
        total += ph[0]
    return total


def anchor_at(spec, t):
    k = t
    if spec["freeze"] is not None and k > spec["freeze"]:
        k = spec["freeze"]
    dt = spec["t0"] + k - spec["at"]
    return (spec["ax"] + spec["vel"][0] * dt, spec["ay"] + spec["vel"][1] * dt)


def ref_eval(spec, t):
    ph = spec["phases"]
    n0 = ph[0][0]
    if t <= n0:
        f = float(t) / float(max(1, n0))
        a = anchor_at(spec, n0)
        end = (a[0], a[1], ph[0][1])
        p = lerp_list(spec["p0"], end, f)
        return (p[0], p[1], p[2], spec["y0"] + (ph[0][2] - spec["y0"]) * f)
    tt = n0
    zprev = ph[0][1]
    yprev = ph[0][2]
    for i in range(1, len(ph)):
        n = ph[i][0]
        if t <= tt + n:
            f = float(t - tt) / float(n)
            if len(ph[i]) > 3 and ph[i][3]:
                f = 1.0 - (1.0 - f) * (1.0 - f)
            a = anchor_at(spec, t)
            return (a[0], a[1], zprev + (ph[i][1] - zprev) * f, yprev + (ph[i][2] - yprev) * f)
        tt += n
        zprev = ph[i][1]
        yprev = ph[i][2]
    a = anchor_at(spec, t)
    return (a[0], a[1], zprev, yprev)


def spec_grip(spec, t):
    if spec["close_at"] is not None and t >= spec["close_at"]:
        return spec["g_after"]
    return spec["g_before"]


def plan_first_phase(spec, speed, min_ticks):
    """Duration of phase 0 so that the arm arrives where the anchor will be, limited by Cartesian speed
    and per-tick joint change. Returns False when no IK exists for the arrival pose."""
    ph = spec["phases"][0]
    p0 = spec["p0"]
    q0 = spec["q0"]
    a = anchor_at(spec, min_ticks)
    n = max(min_ticks, int(math.ceil(dist3(p0, (a[0], a[1], ph[1])) / speed)))
    for it in range(4):
        a = anchor_at(spec, n)
        tgt = (a[0], a[1], ph[1])
        q = solve(tgt, ph[2], q0)
        if q is None:
            return False
        n2 = max(min_ticks, int(math.ceil(dist3(p0, tgt) / speed)),
                 int(math.ceil(max_abs_diff(q, q0) / JOINT_STEP)))
        if abs(n2 - n) <= 1:
            ph[0] = max(n, n2)
            return True
        n = n2
    ph[0] = n
    return True


def run_spec(spec, extra=0, label=""):
    """Execute a tracked reference for spec_total + extra ticks. IK is solved at knots every WP_EVERY
    ticks (reference evaluated LEAD_TICKS ahead to absorb controller lag), joints are interpolated
    linearly per tick. Nothing is executed if any knot fails. Returns True when executed."""
    n_ticks = max(1, spec_total(spec) + int(extra))
    if not S["servo_ok"]:
        p = ref_eval(spec, n_ticks)
        S["grip"] = spec_grip(spec, n_ticks)
        return fallback_move((p[0], p[1], p[2]), p[3], 0.01)
    q_start = joint_list()
    knots = list(range(WP_EVERY, n_ticks + 1, WP_EVERY))
    if len(knots) == 0 or knots[-1] != n_ticks:
        knots.append(n_ticks)
    qs = []
    seed = q_start
    prev = 0
    for k in knots:
        p = ref_eval(spec, k + LEAD_TICKS)
        q = solve((p[0], p[1], p[2]), p[3], seed)
        if q is None:
            note("IK failed on track", label, "tick", k, "of", n_ticks, [round(v, 3) for v in p[:3]])
            return False
        jump = max_abs_diff(q, seed)
        if jump > JOINT_STEP * 2.5 * (k - prev) + 0.15:
            note("IK jump on track", label, "tick", k, round(jump, 3))
            return False
        qs.append(q)
        seed = q
        prev = k
    qa = q_start
    prev = 0
    try:
        for i in range(len(knots)):
            k = knots[i]
            for t in range(prev + 1, k + 1):
                send(lerp_list(qa, qs[i], float(t - prev) / float(k - prev)), spec_grip(spec, t))
            qa = qs[i]
            prev = k
    except Exception as exc:
        if str(exc).startswith("SERVO_BROKEN"):
            note("servo broken during track", label, str(exc)[:120])
            p = ref_eval(spec, n_ticks)
            return fallback_move((p[0], p[1], p[2]), p[3], 0.01)
        raise exc
    S["yaw"] = ref_eval(spec, n_ticks)[3]
    S["servo_moves"] += 1
    S["at_home"] = False
    return True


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
        return ["cube", "block"]
    return [color + " cube", color + " block", "small " + color + " cube"]


def any_cubes():
    """Cubes of any colour (distractors included) as neighbours for isolation / finger clearance."""
    out = []
    for c in detect_cubes("any", FRONT, 0.3, 1):
        if valid_table_cube(c):
            out.append(c)
    return out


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
    if h < -0.01 or h > MAX_CUBE_HEIGHT:
        return False
    if in_bin(c["x"], c["y"]):
        return False
    if near_button(c["x"], c["y"]):
        return False
    if c["spread"] > MAX_CUBE_SPREAD:
        return False
    return True


# ---------------------------------------------------------------- belt motion model

def predict_xy(c, k):
    """Position of detection c (time-tagged at tick c['t']) at absolute tick k."""
    v = S["vel"]
    dt = k - c["t"]
    return (c["x"] + v[0] * dt, c["y"] + v[1] * dt)


def belt_dir():
    v = S["vel"]
    sp = math.sqrt(v[0] * v[0] + v[1] * v[1])
    if sp < 1e-9:
        return None
    return (v[0] / sp, v[1] / sp)


def along(xy):
    u = belt_dir()
    if u is None:
        return 0.0
    return xy[0] * u[0] + xy[1] * u[1]


def colour_cubes(colors):
    out = []
    for col in colors:
        for c in detect_cubes(col, FRONT, 0.3, 1):
            if valid_table_cube(c):
                out.append(c)
    return out


def match_pairs(A, B, vel, max_d):
    pairs = []
    for a in A:
        best = None
        for b in B:
            if b["color"] != a["color"]:
                continue
            dt = b["t"] - a["t"]
            if dt <= 0:
                continue
            px = a["x"] + vel[0] * dt
            py = a["y"] + vel[1] * dt
            d = dist2((px, py), (b["x"], b["y"]))
            if d < max_d and (best is None or d < best[0]):
                best = (d, b)
        if best is not None:
            pairs.append((a, best[1]))
    return pairs


def vel_from_pairs(pairs):
    vx = []
    vy = []
    for a, b in pairs:
        dt = float(b["t"] - a["t"])
        vx.append((b["x"] - a["x"]) / dt)
        vy.append((b["y"] - a["y"]) / dt)
    return (median(vx), median(vy))


def set_velocity(v, label):
    sp = math.sqrt(v[0] * v[0] + v[1] * v[1])
    if sp < MOVING_SPEED:
        S["vel"] = (0.0, 0.0)
        S["moving"] = False
    else:
        S["vel"] = (v[0], v[1])
        S["moving"] = True
    note("velocity", label, [round(v[0] * 1000, 3), round(v[1] * 1000, 3)], "mm/tick -> moving", S["moving"])


def estimate_velocity(colors):
    """Two-stage estimate: short gap with nearest matching, then long gap with predicted matching."""
    A = colour_cubes(colors)
    if len(A) == 0:
        return False
    hold(6)
    B = colour_cubes(colors)
    p1 = match_pairs(A, B, (0.0, 0.0), 0.03)
    if len(p1) == 0:
        note("velocity: no short-gap matches", len(A), len(B))
        return False
    v1 = vel_from_pairs(p1)
    hold(12)
    C = colour_cubes(colors)
    p2 = match_pairs(A, C, v1, 0.02)
    v = v1
    if len(p2) > 0:
        v = vel_from_pairs(p2)
    hold(18)
    D = colour_cubes(colors)
    p3 = match_pairs(A, D, v, 0.015)
    if len(p3) > 0:
        v = vel_from_pairs(p3)
    note("velocity pairs", len(p1), len(p2), len(p3))
    set_velocity(v, "initial")
    S["anchors"] = (A + D)[-60:]
    update_belt_end(A + B + C + D)
    return True


def refine_velocity(dets):
    """Long-baseline refinement against earlier detections (propagated with the current estimate)."""
    if len(dets) == 0:
        return
    old = [a for a in S["anchors"] if dets[0]["t"] - a["t"] >= 50 and dets[0]["t"] - a["t"] <= 220]
    if len(old) > 0:
        pairs = match_pairs(old, dets, S["vel"], 0.012)
        if len(pairs) >= 2:
            v = vel_from_pairs(pairs)
            if abs(v[0] - S["vel"][0]) < 0.0006 and abs(v[1] - S["vel"][1]) < 0.0006:
                if S["moving"] or math.sqrt(v[0] ** 2 + v[1] ** 2) < 0.001:
                    set_velocity(v, "refined(" + str(len(pairs)) + ")")
    S["anchors"] = (S["anchors"] + dets)[-60:]
    update_belt_end(dets)


def update_belt_end(dets):
    if not S["moving"]:
        return
    for c in dets:
        s = along((c["x"], c["y"]))
        if S.get("seen_max") is None or s > S["seen_max"]:
            S["seen_max"] = s


def downstream_limit():
    if not S["moving"]:
        return None
    if S.get("belt_end") is not None:
        return S["belt_end"]
    if S.get("seen_max") is not None:
        return S["seen_max"] + 0.03
    return None


def find_belt():
    """Extent of the moving surface along the motion direction (downstream end), if segmentable."""
    best = None
    for prompt in ["conveyor belt", "gray mat", "dark gray mat", "black mat", "gray platform"]:
        for c in seg_candidates(FRONT, prompt):
            pts = c["pts"]
            if len(pts) < 300:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ext = max(quantile(xs, 0.98) - quantile(xs, 0.02), quantile(ys, 0.98) - quantile(ys, 0.02))
            if ext < 0.25 or ext > 1.5:
                continue
            if c["cols"] is not None:
                scale = color_scale(c["cols"])
                neutral = 0
                for col in c["cols"]:
                    if color_class(col, scale) in ("gray", "black", "white"):
                        neutral += 1
                if neutral < 0.5 * len(c["cols"]):
                    continue
            if best is None or len(pts) > best[0]:
                best = (len(pts), pts, prompt)
        if best is not None:
            break
    if best is None:
        note("belt not segmented")
        return None
    ss = [along((p[0], p[1])) for p in best[1]]
    end = quantile(ss, 0.98)
    note("belt", best[2], "points", best[0], "downstream end (along)", round(end, 3),
         "upstream", round(quantile(ss, 0.02), 3))
    return end


def est_ticks_to_grasp(c):
    """Rough ticks from now until the gripper has closed on cube c (used for wrap checks / ranking)."""
    p = ee_position()
    xy = predict_xy(c, S["steps"] + 30)
    d = dist3(p, (xy[0], xy[1], c["top"] + PRE_GRASP_ABOVE_TOP))
    return int(d / SPEED_FREE) + 6 + 12 + 10 + PRE_CLOSE_SETTLE + CLOSE_TICKS + 4


def choose_cube(color, quiet=False):
    raw = detect_cubes(color, FRONT, 0.3)
    cands = [c for c in raw if valid_table_cube(c)]
    if len(cands) == 0:
        return None, []
    refine_velocity(cands)
    others = []
    for oc in COLORS_IN_SCENE:
        if oc == color:
            others.extend(cands)
        else:
            others.extend([c for c in detect_cubes(oc, FRONT, 0.3, 1)])
    others.extend(any_cubes())
    limit = downstream_limit()
    best = None
    skipped = 0
    for c in cands:
        T = est_ticks_to_grasp(c)
        c["T"] = T
        if S["moving"] and limit is not None:
            done_xy = predict_xy(c, S["steps"] + T + 8)
            if along(done_xy) > limit - WRAP_MARGIN:
                skipped += 1
                continue
        iso = 0.2
        for o in others:
            d = dist2((c["x"], c["y"]), (o["x"], o["y"]))
            if d < 0.015:
                continue
            if d < iso:
                iso = d
        key = min(iso, 0.075) * 10.0 + 0.5 * c["score"] - 0.3 * (T / 100.0)
        c["iso"] = iso
        if best is None or key > best[0]:
            best = (key, c)
    if best is None:
        note("cube candidates", color, len(cands), "all too close to the downstream end")
        return None, others
    note("cube candidates", color, len(cands), "skipped", skipped, "chosen",
         [round(best[1]["x"], 3), round(best[1]["y"], 3), round(best[1]["top"], 3)], "at tick", best[1]["t"],
         "score", round(best[1]["score"], 3), "iso", round(best[1]["iso"], 3), "T", best[1]["T"])
    return best[1], others


def refine_cube(color, x, y):
    """Wrist-camera refinement around (x, y) = predicted position now. Detection is time-tagged."""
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
    """After lifting, look down with the wrist camera: is the cube still lying where (x, y) predicts?"""
    cands = detect_cubes(color, WRIST, 0.25, 2)
    for c in cands:
        if dist2((c["x"], c["y"]), (x, y)) < 0.03 and abs(c["top"] - top) < 0.012:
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
    S["at_home"] = True


def grasp_height(top, half):
    # half: perceived half side of the cube; without it grasp a generic margin below the top face
    if half is None:
        z = top - 0.015
    else:
        z = min(top - half, top - 0.012)
    floor = min(table_z() + 0.01, top - 0.015)
    return max(z, floor)


def propagate(objs, k):
    out = []
    for o in objs:
        xy = predict_xy(o, k)
        out.append({"x": xy[0], "y": xy[1]})
    return out


def too_late(anchor, ticks):
    """Would the cube pass the downstream end (and wrap) before `ticks` from now?"""
    limit = downstream_limit()
    if limit is None:
        return False
    return along(predict_xy(anchor, S["steps"] + ticks)) > limit - 0.5 * WRAP_MARGIN


def grasp_yaw(anchor, others, k):
    yaw = 0.0
    size = None
    if anchor.get("yaw") is not None:
        yaw = anchor["yaw"]
        size = anchor.get("size")
    else:
        rect = min_area_yaw([(p[0], p[1]) for p in anchor["face"]])
        if rect is not None:
            yaw = rect[0]
            size = 0.5 * (rect[1] + rect[2])
    # choose between the two finger orientations that align with the cube faces
    axy = predict_xy(anchor, k)
    alt = yaw + math.pi / 2.0 if yaw < 0 else yaw - math.pi / 2.0
    neigh = [o for o in propagate(others, k) if dist2((o["x"], o["y"]), axy) > 0.015]
    c_main = finger_clearance(axy[0], axy[1], yaw, neigh)
    c_alt = finger_clearance(axy[0], axy[1], alt, neigh)
    if c_alt > c_main + 0.01 and c_main < 0.08:
        yaw = alt
    return yaw, size


def pick_and_place(color, cube, others):
    """One attempt cycle for a chosen (time-tagged) cube. Returns 'placed', 'skip', or 'failed'."""
    top = cube["top"]
    # 1. arrive above where the cube will be (wrist view height), then keep pace with it
    spec = make_spec(cube, top + PRE_GRASP_ABOVE_TOP, 0.0, 10)
    ok = plan_first_phase(spec, SPEED_FREE, 8)
    if ok:
        ok = run_spec(spec, 3, "pre-grasp")
    if not ok:
        note("tracked pre-grasp failed; static move to predicted position")
        xy = predict_xy(cube, S["steps"] + 30)
        move_line((xy[0], xy[1], top + PRE_GRASP_ABOVE_TOP), 0.0, SPEED_FREE, tol=0.012, label="pre-grasp")
    k1 = S["steps"]
    pxy = predict_xy(cube, k1)
    ref, wrist_cands = refine_cube(color, pxy[0], pxy[1])
    anchor = cube
    if ref is not None:
        anchor = ref
        if abs(ref["top"] - top) < 0.03:
            top = ref["top"]
    yaw, size = grasp_yaw(anchor, others, S["steps"])
    half = None
    if size is not None and size > 0.02 and size < 0.07:
        half = 0.5 * size
    grasp_z = grasp_height(top, half)
    b = S["bin"]
    carry_z = max(b["top"] + CARRY_ABOVE_RIM, table_z() + 0.13, grasp_z + 0.1)
    held = False
    for attempt in range(2):
        nB = max(8, int(math.ceil(1.5 * ALIGN_ABOVE_GRASP / SPEED_APPROACH)))
        if too_late(anchor, 12 + nB + PRE_CLOSE_SETTLE + CLOSE_TICKS):
            note("cube about to leave the belt; abandoning it")
            return "skip"
        axy = predict_xy(anchor, S["steps"])
        note("grasp target now", [round(axy[0], 3), round(axy[1], 3), round(grasp_z, 3)], "yaw",
             round(math.degrees(yaw), 1), "top", round(top, 3), "vel(mm/tick)",
             [round(S["vel"][0] * 1000, 2), round(S["vel"][1] * 1000, 2)])
        # 2. align above the moving cube, 3. descend with it, 4. close while still moving with it
        za = grasp_z + ALIGN_ABOVE_GRASP
        spec = make_spec(anchor, za, yaw, 6)
        if not plan_first_phase(spec, SPEED_ALIGN, 5):
            note("align pose unreachable")
            return "skip"
        add_phase(spec, nB, grasp_z, yaw, True)
        add_phase(spec, PRE_CLOSE_SETTLE + CLOSE_TICKS, grasp_z, yaw)
        spec["close_at"] = spec["phases"][0][0] + nB + PRE_CLOSE_SETTLE + 1
        spec["g_after"] = 0.0
        if not run_spec(spec, 0, "grasp"):
            note("tracked grasp could not be planned")
            return "skip"
        S["grip"] = 0.0
        ratio = gripper_ratio()
        # 5. lift: keep pace with the belt for a few ticks, then straight up
        lift = make_spec(anchor, grasp_z + 0.02, yaw, 4)
        lift["freeze"] = 4
        nD = max(8, int(math.ceil((carry_z - grasp_z) / (SPEED_APPROACH * 1.4))))
        add_phase(lift, nD, carry_z, yaw)
        if not run_spec(lift, 3, "lift"):
            here = ee_position()
            move_line((here[0], here[1], carry_z), yaw, SPEED_APPROACH * 1.4, tol=0.01, label="lift")
        if ratio is not None and ratio > HOLD_FRACTION and ratio < 0.97:
            S["grip_informative"] = True
            held = True
        else:
            if ratio is not None and S["grip_informative"]:
                on_table = True
            else:
                pxy = predict_xy(anchor, S["steps"])
                on_table = cube_still_on_table(color, pxy[0], pxy[1], top)
            if not on_table:
                note("gripper reading inconclusive (", ratio, "); cube not seen on table -> treat as held")
                held = True
        if held:
            break
        note("grasp missed, attempt", attempt, "ratio", ratio)
        set_grip(False)
        if attempt == 1 or steps_left() < PRESS_RESERVE + 60:
            break
        pxy = predict_xy(anchor, S["steps"])
        ref2, wc = refine_cube(color, pxy[0], pxy[1])
        if ref2 is None:
            return "failed"
        anchor = ref2
        if abs(ref2["top"] - top) < 0.03:
            top = ref2["top"]
            grasp_z = grasp_height(top, half)
        yaw, size2 = grasp_yaw(anchor, others, S["steps"])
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


def read_step_limit(meta):
    keys = ["max_episode_steps", "max_steps", "step_limit", "episode_step_limit", "max_native_steps",
            "native_step_limit", "max_control_steps", "horizon"]
    containers = [meta]
    for k in ["episode", "limits", "control", "task"]:
        try:
            containers.append(meta[k])
        except Exception:
            pass
    for cont in containers:
        for k in keys:
            v = None
            try:
                v = cont[k]
            except Exception:
                v = None
            if v is None:
                try:
                    v = getattr(cont, k)
                except Exception:
                    v = None
            if v is None:
                continue
            try:
                n = int(v)
            except Exception:
                continue
            if n > 200 and n < 100000:
                return n
    return None


def main():
    ctx = get_task_context()
    language = str(ctx.language)
    REPORT["language"] = language
    note("task:", language)
    try:
        meta = cam_robomme.get_controller_metadata()
        note("controller metadata:", str(meta)[:600])
        lim = read_step_limit(meta)
        if lim is not None:
            S["limit"] = min(S["limit"], lim - 12)
            note("step limit from metadata", lim, "-> using", S["limit"])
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

    # belt motion: time-tagged detections at two gaps (cubes may still be spawning: wait for some)
    vel_colors = []
    for c in COLORS_IN_SCENE + ["yellow"]:
        if c not in vel_colors:
            vel_colors.append(c)
    got = False
    for i in range(14):
        if estimate_velocity(vel_colors):
            got = True
            break
        hold(12)
    if not got:
        note("no velocity estimate; assuming a static scene")
    if S["moving"]:
        end = find_belt()
        if end is not None and S.get("seen_max") is not None and end < S["seen_max"] - 0.01:
            note("belt end", round(end, 3), "upstream of observed cubes; ignoring it")
            end = None
        S["belt_end"] = end
    REPORT["velocity_mm_per_tick"] = [round(S["vel"][0] * 1000, 3), round(S["vel"][1] * 1000, 3)]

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
    skips = 0
    waits = 0
    while True:
        todo = [c for c in order if placed[c] < remaining[c]]
        if len(todo) == 0:
            break
        if steps_left() < PRESS_RESERVE:
            note("step budget low; stopping picks")
            break
        cube = None
        others = []
        color = None
        for pass_index in range(2):
            for c in todo:
                cube, others = choose_cube(c)
                if cube is not None:
                    color = c
                    break
            if cube is not None or S["at_home"]:
                break
            # nothing usable from here (arm may occlude the view): observe from home
            go_observe()
        if cube is None:
            waits += 1
            if waits % 10 == 1:
                note("no usable target cube yet; waiting (", waits, ")")
            hold(10)
            continue
        outcome = pick_and_place(color, cube, others)
        note("pick", color, "->", outcome, "steps", S["steps"])
        if outcome == "placed":
            placed[color] += 1
        elif outcome == "skip":
            skips += 1
            if skips > 10:
                note("too many skipped cubes")
                break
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
