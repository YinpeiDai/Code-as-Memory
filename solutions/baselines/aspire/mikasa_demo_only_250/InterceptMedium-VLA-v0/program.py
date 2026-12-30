import math

# ---------------------------------------------------------------------------
# InterceptMedium: deflect a rolling ball into the target with an angled
# static "wall" made of the (nearly closed) gripper fingers.
# All scene quantities (target centre, table height, ball centre, radius and
# velocity) are perceived at runtime; constants below are generic tolerances,
# robot-geometry guesses and control margins.
# ---------------------------------------------------------------------------

CAM = "front"
BALL_PROMPTS = ["red ball", "ball", "small red sphere"]
TARGET_PROMPTS = ["target", "red and white target", "bullseye", "red circle", "circular target on the table"]

GRIP_SPEED = 0.030       # conservative per-axis TCP speed (m / native step)
HOVER_DZ = 0.065         # transit height above table (fingertips clear the ball)
WALL_DZ = 0.013          # TCP height above table while acting as a wall
FINGER_HALF = 0.011      # robot geometry guess: TCP -> finger side face (along hand x)
GRIP_CMD = 0.12          # nearly closed: finger gap smaller than the ball
OPEN_FINGER_OFFSET = 0.047  # used only if fingers stay open (fallback geometry)
DEFLECT_PREF = 38.0      # preferred deflection angle (deg)
DEFLECT_MIN = 12.0
DEFLECT_MAX = 72.0
BIAS_DEG = 11.0          # restitution/friction hedge: aim the wall tangent past the target
HOLD_FRAC = 0.70         # path passes within this fraction of the perceived target radius -> leave it alone
REACH_FRAC = 0.90        # conservative fraction of the perceived target radius used for timing
tol = {"hold": 0.07, "reach": 0.09}   # replaced from the perceived target extent below
ARRIVE_MARGIN = 2        # steps of slack before the ball reaches the contact point
FREEZE_STEPS = 2         # stop updating the wall this many steps before contact
EVENT_TOL = 0.012        # observation-prediction gap that marks a velocity change
OUTLIER_TOL = 0.07
SLOW_SPEED = 0.004       # m/step: below this treat the ball as (nearly) stopped

report = {"events": [], "plans": []}


# ----------------------------- small vector helpers ------------------------
def v2(a):
    return [float(a[0]), float(a[1])]


def sub2(a, b):
    return [a[0] - b[0], a[1] - b[1]]


def add2(a, b):
    return [a[0] + b[0], a[1] + b[1]]


def mul2(a, s):
    return [a[0] * s, a[1] * s]


def dot2(a, b):
    return a[0] * b[0] + a[1] * b[1]


def cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def norm2(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1])


def unit2(a):
    n = norm2(a)
    if n < 1e-9:
        return [1.0, 0.0]
    return [a[0] / n, a[1] / n]


def rot2(a, ang):
    c = math.cos(ang)
    s = math.sin(ang)
    return [c * a[0] - s * a[1], s * a[0] + c * a[1]]


def wrap(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def quantile(vals, frac):
    s = sorted(vals)
    if len(s) == 0:
        return 0.0
    i = int(round((len(s) - 1) * frac))
    return s[max(0, min(len(s) - 1, i))]


# ----------------------------- linear algebra ------------------------------
def solve_linear(A, b):
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = col
        for r in range(col + 1, n):
            if abs(M[r][col]) > abs(M[piv][col]):
                piv = r
        if abs(M[piv][col]) < 1e-12:
            return None
        tmp = M[col]
        M[col] = M[piv]
        M[piv] = tmp
        for r in range(n):
            if r != col:
                f = M[r][col] / M[col][col]
                for c in range(col, n + 1):
                    M[r][c] -= f * M[col][c]
    return [M[i][n] / M[i][i] for i in range(n)]


def sphere_fit(pts):
    # |p|^2 = 2 c.p + k  (k = r^2 - |c|^2)
    AtA = [[0.0] * 4 for i in range(4)]
    Atb = [0.0] * 4
    for p in pts:
        row = [2.0 * p[0], 2.0 * p[1], 2.0 * p[2], 1.0]
        rhs = p[0] * p[0] + p[1] * p[1] + p[2] * p[2]
        for i in range(4):
            Atb[i] += row[i] * rhs
            for j in range(4):
                AtA[i][j] += row[i] * row[j]
    sol = solve_linear(AtA, Atb)
    if sol is None:
        return None
    c = [sol[0], sol[1], sol[2]]
    r2 = sol[3] + c[0] * c[0] + c[1] * c[1] + c[2] * c[2]
    if r2 <= 0:
        return None
    return c, math.sqrt(r2)


def robust_sphere(pts):
    if len(pts) < 8:
        return None
    fit = sphere_fit(pts)
    if fit is None:
        return None
    for it in range(2):
        c, r = fit
        res = []
        for p in pts:
            d = math.sqrt((p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 + (p[2] - c[2]) ** 2)
            res.append(abs(d - r))
        thr = max(0.003, quantile(res, 0.8))
        keep = [pts[i] for i in range(len(pts)) if res[i] <= thr]
        if len(keep) < 8:
            break
        f2 = sphere_fit(keep)
        if f2 is None:
            break
        fit = f2
    return fit


# ----------------------------- robot state ---------------------------------
def robot_state():
    return get_robot_state()


def base_frame_of(state):
    try:
        return state.base_frame
    except Exception:
        return "robot_base"


def ee_pose(state):
    try:
        return state.end_effector_poses["primary"]
    except Exception:
        pass
    return state.end_effector_poses


def ee_position(state):
    p = ee_pose(state)
    return [float(p.position[0]), float(p.position[1]), float(p.position[2])]


def ee_yaw(state):
    try:
        q = ee_pose(state).quaternion_wxyz
        w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        r00 = 1.0 - 2.0 * (y * y + z * z)
        r10 = 2.0 * (x * y + w * z)
        return math.atan2(r10, r00)
    except Exception:
        return 0.0


def joints_of(state):
    try:
        return [float(v) for v in state.joint_positions["primary"]]
    except Exception:
        pass
    return [float(v) for v in state.joint_positions]


def gripper_of(state):
    for attempt in range(3):
        try:
            if attempt == 0:
                g = state.gripper_positions["primary"]
            elif attempt == 1:
                g = state.grippers["primary"]
            else:
                g = state.gripper_positions
            try:
                return float(g)
            except Exception:
                pass
            try:
                return float(g.position)
            except Exception:
                pass
            try:
                return float(g[0])
            except Exception:
                pass
        except Exception:
            pass
    return None


def embodiment_of(state):
    try:
        return state.embodiment
    except Exception:
        return None


def down_quat(yaw):
    # R = Rz(yaw) * Rx(pi): tool z points down, hand x = (cos yaw, sin yaw)
    return [0.0, math.cos(yaw / 2.0), math.sin(yaw / 2.0), 0.0]


# ----------------------------- perception ----------------------------------
def candidates_of(seg):
    try:
        if not seg.ok:
            return []
    except Exception:
        pass
    for attempt in range(2):
        try:
            if attempt == 0:
                cands = list(seg.segmentations)
            else:
                cands = list(seg.masks)
            if len(cands) > 0:
                return cands
        except Exception:
            pass
    return []


def cloud_points(cand, frame):
    pc = None
    try:
        pc = mask_to_point_cloud(cand, CAM, target_frame=frame)
    except Exception:
        pc = None
    if pc is None:
        try:
            pc = mask_to_point_cloud(cand.mask, CAM, target_frame=frame)
        except Exception:
            pc = None
    if pc is None:
        return []
    pts = []
    try:
        for p in pc.points:
            pts.append([float(p[0]), float(p[1]), float(p[2])])
    except Exception:
        return []
    return pts


def find_target(frame):
    best = None
    for prompt in TARGET_PROMPTS:
        try:
            seg = segment_text(CAM, prompt)
        except Exception:
            continue
        cands = candidates_of(seg)
        for cand in cands[:4]:
            pts = cloud_points(cand, frame)
            if len(pts) < 30:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            zs = [p[2] for p in pts]
            zr = quantile(zs, 0.9) - quantile(zs, 0.1)
            ex = quantile(xs, 0.98) - quantile(xs, 0.02)
            ey = quantile(ys, 0.98) - quantile(ys, 0.02)
            if zr > 0.02 or ex < 0.04 or ey < 0.04 or ex > 0.45 or ey > 0.45:
                continue
            centre = [0.5 * (quantile(xs, 0.98) + quantile(xs, 0.02)),
                      0.5 * (quantile(ys, 0.98) + quantile(ys, 0.02))]
            score = 0.0
            try:
                score = float(cand.score)
            except Exception:
                score = 0.0
            item = {"c": centre, "z": quantile(zs, 0.5), "ext": [ex, ey], "score": score, "prompt": prompt,
                    "n": len(pts)}
            if best is None or item["score"] > best["score"]:
                best = item
        if best is not None:
            return best
    # fallback: localize_object
    for prompt in TARGET_PROMPTS:
        try:
            loc = localize_object(prompt, camera_name=CAM, target_frame=frame)
            if loc.ok:
                pts = [[float(p[0]), float(p[1]), float(p[2])] for p in loc.point_cloud.points]
                if len(pts) >= 30:
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    zs = [p[2] for p in pts]
                    return {"c": [quantile(xs, 0.5), quantile(ys, 0.5)], "z": quantile(zs, 0.5),
                            "ext": [quantile(xs, 0.98) - quantile(xs, 0.02), quantile(ys, 0.98) - quantile(ys, 0.02)],
                            "score": 0.0, "prompt": prompt + "(loc)", "n": len(pts)}
        except Exception:
            pass
    return None


def ball_from_points(pts, table_z):
    if len(pts) < 8:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    ex = quantile(xs, 0.95) - quantile(xs, 0.05)
    ey = quantile(ys, 0.95) - quantile(ys, 0.05)
    if ex > 0.09 or ey > 0.09:
        return None
    if table_z is not None and quantile(zs, 0.9) < table_z + 0.012:
        return None   # flat thing on the table (e.g. target ring)
    fit = robust_sphere(pts)
    if fit is not None:
        c, r = fit
        ok = 0.010 <= r <= 0.040
        if ok and table_z is not None:
            ok = (c[2] - table_z) > 0.4 * r and (c[2] - table_z) < 2.0 * r + 0.01
        if ok and abs(c[0] - quantile(xs, 0.5)) < 0.04 and abs(c[1] - quantile(ys, 0.5)) < 0.04:
            return {"c": [c[0], c[1], c[2]], "r": r, "n": len(pts), "fit": True}
    # fallback: centroid (biased toward the camera by a few mm)
    return {"c": [sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)],
            "r": max(0.012, min(0.035, 0.5 * max(ex, ey))), "n": len(pts), "fit": False}


def find_ball(frame, table_z, predicted):
    best = None
    for prompt in BALL_PROMPTS:
        try:
            seg = segment_text(CAM, prompt)
        except Exception:
            continue
        cands = candidates_of(seg)
        for cand in cands[:4]:
            pts = cloud_points(cand, frame)
            b = ball_from_points(pts, table_z)
            if b is None:
                continue
            score = 0.0
            try:
                score = float(cand.score)
            except Exception:
                score = 0.0
            b["score"] = score
            b["prompt"] = prompt
            if predicted is not None:
                b["score"] = score - 5.0 * norm2(sub2(b["c"], predicted))
            if best is None or b["score"] > best["score"]:
                best = b
        if best is not None:
            return best
    return None


# ----------------------------- tracking ------------------------------------
def fit_track(track):
    # track: list of (k, [x, y, z]); returns (pos_at_last_k, vel, k_last) or None
    if len(track) == 0:
        return None
    if len(track) == 1:
        return {"p": v2(track[0][1]), "v": None, "k": track[0][0], "n": 1}
    pts = track[-10:]
    n = float(len(pts))
    mk = 0.0
    mx = 0.0
    my = 0.0
    for t in pts:
        mk += t[0] / n
        mx += t[1][0] / n
        my += t[1][1] / n
    skk = 0.0
    sxk = 0.0
    syk = 0.0
    for t in pts:
        skk += (t[0] - mk) ** 2
        sxk += (t[0] - mk) * (t[1][0] - mx)
        syk += (t[0] - mk) * (t[1][1] - my)
    if skk < 1e-9:
        return {"p": v2(pts[-1][1]), "v": None, "k": pts[-1][0], "n": len(pts)}
    vx = sxk / skk
    vy = syk / skk
    kl = pts[-1][0]
    return {"p": [mx + vx * (kl - mk), my + vy * (kl - mk)], "v": [vx, vy], "k": kl, "n": len(pts)}


def predict(est, k):
    if est is None:
        return None
    if est["v"] is None:
        return est["p"]
    return add2(est["p"], mul2(est["v"], k - est["k"]))


# ----------------------------- planning ------------------------------------
def travel_steps(P, W, table_z):
    hover_z = table_z + HOVER_DZ
    wall_z = table_z + WALL_DZ * 0.5
    dxy = max(abs(P[0] - W[0]), abs(P[1] - W[1]))
    if dxy < 0.012:
        return int(math.ceil(max(0.0, P[2] - wall_z) / GRIP_SPEED))
    lift = 0.0
    if P[2] < hover_z - 0.02:
        lift = (hover_z - P[2]) / GRIP_SPEED
    t1 = max(dxy, max(0.0, P[2] - hover_z)) / GRIP_SPEED
    t2 = (hover_z - wall_z) / GRIP_SPEED
    return int(math.ceil(lift + t1 + t2)) + 1


def wall_geometry(C, n, sgn, r_ball, open_fingers):
    # TCP position so that the ball centre at contact is C, touching a face with normal n.
    d = r_ball + FINGER_HALF
    W = sub2(C, mul2(n, d))
    if open_fingers:
        # aim at the finger that lies "behind" along the outgoing direction
        t = rot2(n, -sgn * math.pi / 2.0)   # outgoing tangent direction
        W = add2(W, mul2(t, OPEN_FINGER_OFFSET))
    return W


def yaw_for_normal(n, cur_yaw):
    y1 = math.atan2(n[1], n[0])
    y2 = wrap(y1 + math.pi)
    if abs(wrap(y1 - cur_yaw)) <= abs(wrap(y2 - cur_yaw)):
        return y1
    return y2


def heading_in(p, v, T, k, max_steps):
    rel = sub2(T, p)
    if norm2(rel) < tol["reach"]:
        return True
    sp = norm2(v)
    if sp < 1e-6:
        return False
    vh = mul2(v, 1.0 / sp)
    along = dot2(rel, vh)
    perp = abs(cross2(vh, rel))
    if along <= 0 or perp > tol["hold"]:
        return False
    rr = tol["reach"]
    tt = (along - math.sqrt(max(0.0, rr * rr - perp * perp))) / sp
    return k + tt < max_steps - 1


def plan_wall(p, v, k, P, T, table_z, r_ball, cur_yaw, max_steps, kc_prev, open_fingers):
    sp = norm2(v)
    vh = mul2(v, 1.0 / sp)
    best = None
    taus = list(range(1, max(2, max_steps - k)))
    for tau in taus:
        C = add2(p, mul2(v, tau))
        dvec = sub2(T, C)
        D = norm2(dvec)
        if D < tol["reach"]:
            break
        dh = mul2(dvec, 1.0 / D)
        delta = math.atan2(cross2(vh, dh), dot2(vh, dh))
        ad = abs(math.degrees(delta))
        if ad < DEFLECT_MIN or ad > DEFLECT_MAX:
            continue
        sgn = 1.0 if delta > 0 else -1.0
        bias = min(BIAS_DEG, ad / 3.0)
        dw = delta - sgn * math.radians(bias)
        u_out = rot2(vh, dw)
        n = rot2(u_out, sgn * math.pi / 2.0)
        if dot2(n, vh) >= -0.05:
            continue
        W = wall_geometry(C, n, sgn, r_ball, open_fingers)
        need = travel_steps(P, W, table_z)
        kept = kc_prev is not None and (k + tau) == kc_prev
        margin = 0 if kept else ARRIVE_MARGIN
        if tau < need + margin:
            continue
        out_speed = max(0.005, sp * math.sin(math.radians(90.0 - ad + bias)) * 0.8)
        finish = k + tau + (D - tol["reach"]) / out_speed
        cost = abs(ad - DEFLECT_PREF) + 0.15 * tau
        if finish > max_steps - 1:
            cost += 100.0
        if kept:
            cost -= 8.0   # hysteresis: keep the committed contact time
        item = {"tau": tau, "kc": k + tau, "C": C, "n": n, "W": W, "delta": math.degrees(delta),
                "yaw": yaw_for_normal(n, cur_yaw), "need": need, "cost": cost, "D": D}
        if best is None or item["cost"] < best["cost"]:
            best = item
    return best


# ----------------------------- actuation -----------------------------------
step_mode = {"mode": None}


def make_pose(xyz, yaw, frame):
    return Pose([float(xyz[0]), float(xyz[1]), float(xyz[2])], down_quat(yaw), frame)


def ik_joints(res):
    for attempt in range(6):
        try:
            if attempt == 0:
                q = res.joint_positions
            elif attempt == 1:
                q = res.solution
            elif attempt == 2:
                q = res.joints
            elif attempt == 3:
                q = res.positions
            elif attempt == 4:
                q = res.joint_solution
            else:
                q = res.q
            try:
                q = q["primary"]
            except Exception:
                pass
            q = [float(x) for x in q]
            if len(q) > 7:
                q = q[:7]
            if len(q) < 7:
                continue
            return q
        except Exception:
            pass
    return None


def solve_pose(xyz, yaw, frame, seed):
    for attempt in range(2):
        try:
            if attempt == 0:
                res = solve_ik(make_pose(xyz, yaw, frame), seed_joints=seed)
            else:
                res = solve_ik(make_pose(xyz, wrap(yaw + math.pi), frame), seed_joints=seed)
            if res.ok:
                q = ik_joints(res)
                if q is not None:
                    return q
        except Exception as exc:
            print("ik exception", str(exc)[:200])
    return None


def step_is_terminal(res):
    flags = []
    for attempt in range(4):
        try:
            if attempt == 0:
                flags.append(bool(res.terminated))
            elif attempt == 1:
                flags.append(bool(res.truncated))
            elif attempt == 2:
                flags.append(bool(res.done))
            else:
                flags.append(bool(res.terminal))
        except Exception:
            pass
    return any(flags)


def step_error(res):
    try:
        if res.ok is False:
            return "not ok: " + str(res.error)[:200]
    except Exception:
        pass
    try:
        if res.error is not None:
            return str(res.error)[:200]
    except Exception:
        pass
    return None


def do_step(q, grip, emb):
    """Advance exactly one native tick toward joint target q. Returns (terminal, stepped)."""
    modes = ["cmd_emb", "cmd", "action_emb", "servo"]
    if step_mode["mode"] is not None:
        modes = [step_mode["mode"]] + [m for m in modes if m != step_mode["mode"]]
    for mode in modes:
        try:
            if mode == "servo":
                res = move_to_joints(q, tolerance=0.001, max_steps=1)
            else:
                if mode == "cmd_emb":
                    cmd = ArmCommand("joint_position", q, gripper_position=grip, embodiment=emb)
                    act = RobotAction(arms={"primary": cmd})
                elif mode == "cmd":
                    cmd = ArmCommand("joint_position", q, gripper_position=grip)
                    act = RobotAction(arms={"primary": cmd})
                else:
                    cmd = ArmCommand("joint_position", q, gripper_position=grip)
                    act = RobotAction(arms={"primary": cmd}, embodiment=emb)
                res = step(act)
            err = step_error(res)
            if err is not None and mode != "servo":
                print("step mode", mode, "error", err)
                continue
            if step_mode["mode"] != mode:
                print("step mode ->", mode)
                step_mode["mode"] = mode
            return step_is_terminal(res), True
        except Exception as exc:
            print("step mode", mode, "exception", str(exc)[:200])
    return False, False


# ----------------------------- main ----------------------------------------
ctx = get_task_context()
try:
    report["task"] = ctx.language
except Exception:
    report["task"] = "?"
print("task:", report["task"])

MAX_STEPS = 60
try:
    md = cam_mikasa.get_controller_metadata()
    print("controller metadata:", str(md)[:1500])
except Exception as exc:
    print("no controller metadata", str(exc)[:200])
try:
    tmd = cam_mikasa.get_task_metadata()
    print("task metadata:", str(tmd)[:1500])
    for key in ["max_episode_steps", "max_steps", "step_budget", "horizon"]:
        try:
            val = int(tmd[key])
            if 10 <= val <= 1000:
                MAX_STEPS = val
                print("max steps from metadata", key, val)
                break
        except Exception:
            pass
except Exception as exc:
    print("no task metadata", str(exc)[:200])

state0 = robot_state()
frame = base_frame_of(state0)
emb = embodiment_of(state0)
g_open = gripper_of(state0)
if g_open is None or g_open <= 1e-6:
    g_open = 1.0
print("frame", frame, "embodiment", emb, "ee", ee_position(state0), "yaw", ee_yaw(state0),
      "gripper(raw at reset)", g_open, "joints", joints_of(state0))

target = find_target(frame)
if target is None:
    print("target not found at reset")
T = None
table_z = None
if target is not None:
    T = target["c"]
    table_z = target["z"]
    trad = 0.5 * min(target["ext"][0], target["ext"][1])
    tol["reach"] = REACH_FRAC * trad
    tol["hold"] = HOLD_FRAC * trad
    print("target", target, "tol", tol)

track = []
outliers = 0
plan = None
kc_commit = None
mode = "stage"
k = 0
last_q = joints_of(state0)
grip_cmd = GRIP_CMD
r_ball = None
r_fit_seen = False
push_phase = False
contacts = 0
cached = {"key": None, "q": None}
servo_grip_sent = False

while k < MAX_STEPS:
    st = robot_state()
    P = ee_position(st)
    cur_yaw = ee_yaw(st)
    q_now = joints_of(st)
    graw = gripper_of(st)
    gnow = None if graw is None else graw / g_open
    open_fingers = gnow is not None and gnow > 0.6 and k > 6

    if T is None:
        target = find_target(frame)
        if target is not None:
            T = target["c"]
            table_z = target["z"]
            trad = 0.5 * min(target["ext"][0], target["ext"][1])
            tol["reach"] = REACH_FRAC * trad
            tol["hold"] = HOLD_FRAC * trad
            print("target (late)", target, "tol", tol)
    tz = table_z if table_z is not None else 0.0

    est = fit_track(track)
    pred = predict(est, k)
    ball = find_ball(frame, table_z, pred)
    if ball is not None:
        bxy = v2(ball["c"])
        if r_ball is None or (ball["fit"] and not r_fit_seen):
            r_ball = ball["r"]
            r_fit_seen = r_fit_seen or ball["fit"]
        elif ball["fit"]:
            r_ball = 0.8 * r_ball + 0.2 * ball["r"]
        if pred is not None and est["v"] is not None:
            gap = norm2(sub2(bxy, pred))
            if gap > OUTLIER_TOL:
                outliers += 1
                if outliers >= 3:
                    track = [(k, ball["c"])]
                    outliers = 0
                    plan = None
                    kc_commit = None
                    report["events"].append(["reset", k])
            elif gap > EVENT_TOL:
                report["events"].append(["velocity_change", k, round(gap, 4)])
                print("k", k, "ball velocity change, gap", round(gap, 4))
                track = [(k, ball["c"])]
                plan = None
                kc_commit = None
                push_phase = False
                outliers = 0
                contacts += 1
            else:
                track.append((k, ball["c"]))
                outliers = 0
        else:
            track.append((k, ball["c"]))
    est = fit_track(track)
    rb = r_ball if r_ball is not None else 0.02
    obs_age = 99 if len(track) == 0 else k - track[-1][0]

    hover_z = tz + max(HOVER_DZ, 2.0 * rb + 0.02)
    wall_z = tz + min(WALL_DZ, 0.65 * rb)
    setpoint = None
    yaw_sp = cur_yaw
    low = P[2] < hover_z - 0.015

    if T is None or est is None:
        mode = "stage"
        if T is not None:
            setpoint = [T[0], T[1], hover_z]
        else:
            setpoint = [P[0], P[1], max(hover_z, P[2] - 0.03)]
    elif est["v"] is None or (contacts > 0 and est["n"] < 3) or obs_age > 2:
        # not enough fresh evidence to act: stage (before any contact) or hold still
        mode = "wait"
        if contacts == 0 and plan is None and not low:
            bpos = est["p"]
            stage = add2(T, mul2(sub2(bpos, T), 0.4))
            setpoint = [stage[0], stage[1], hover_z]
        elif plan is not None and contacts == 0:
            setpoint = [plan["W"][0], plan["W"][1], wall_z if low else P[2]]
            yaw_sp = plan["yaw"]
        else:
            setpoint = None
    else:
        bp = predict(est, k)
        bv = est["v"]
        sp = norm2(bv)
        rel = sub2(T, bp)
        vh = unit2(bv)
        perp = abs(cross2(vh, rel))
        along = dot2(rel, vh)
        aimed = along > 0 and perp < tol["hold"]
        if heading_in(bp, bv, T, k, MAX_STEPS):
            mode = "hold"
            setpoint = None
        else:
            newplan = None
            use_push = sp < SLOW_SPEED or (aimed and sp < 0.012)
            if not use_push:
                frozen = plan is not None and (plan["kc"] - k) <= FREEZE_STEPS and plan["kc"] >= k
                if frozen:
                    newplan = plan
                else:
                    newplan = plan_wall(bp, bv, k, P, T, tz, rb, cur_yaw, MAX_STEPS, kc_commit, open_fingers)
                    if newplan is not None:
                        if plan is None or newplan["kc"] != plan["kc"]:
                            print("k", k, "plan kc", newplan["kc"], "delta", round(newplan["delta"], 1),
                                  "W", [round(x, 3) for x in newplan["W"]], "need", newplan["need"],
                                  "D", round(newplan["D"], 3), "ball", [round(x, 3) for x in bp],
                                  "v", [round(x, 4) for x in bv])
                            report["plans"].append([k, newplan["kc"], round(newplan["delta"], 1)])
                        kc_commit = newplan["kc"]
                    elif plan is not None and plan["kc"] < k:
                        plan = None
                        kc_commit = None
                    if newplan is None and sp < 0.012:
                        use_push = True
            if use_push:
                mode = "push"
                lead = add2(bp, bv)
                dh = unit2(sub2(T, lead))
                dpush = rb + FINGER_HALF
                pre = sub2(lead, mul2(dh, dpush + 0.035))
                yaw_sp = yaw_for_normal(dh, cur_yaw)
                dpre = max(abs(P[0] - pre[0]), abs(P[1] - pre[1]))
                if not push_phase:
                    if dpre > 0.012:
                        if low and dpre < 0.03:
                            setpoint = [pre[0], pre[1], wall_z]
                        else:
                            setpoint = [pre[0], pre[1], hover_z]
                    else:
                        setpoint = [pre[0], pre[1], wall_z]
                        if P[2] < wall_z + 0.012:
                            push_phase = True
                if push_phase:
                    goal = sub2(lead, mul2(dh, dpush - 0.015))
                    setpoint = [goal[0], goal[1], wall_z]
            elif newplan is not None:
                mode = "wall"
                plan = newplan
                W = plan["W"]
                yaw_sp = plan["yaw"]
                dxy = max(abs(P[0] - W[0]), abs(P[1] - W[1]))
                if low:
                    if dxy < 0.04:
                        setpoint = [W[0], W[1], wall_z]
                    else:
                        setpoint = [W[0], W[1], hover_z]
                else:
                    if dxy < 0.015 or dxy <= (P[2] - hover_z):
                        setpoint = [W[0], W[1], wall_z]
                    else:
                        setpoint = [W[0], W[1], hover_z]
            else:
                mode = "no_plan"
                if contacts == 0:
                    ahead = add2(bp, mul2(bv, 6))
                    setpoint = [ahead[0], ahead[1], hover_z]
                else:
                    setpoint = None

    q_cmd = last_q
    if setpoint is not None:
        key = (round(setpoint[0], 4), round(setpoint[1], 4), round(setpoint[2], 4), round(yaw_sp, 3))
        if cached["key"] == key and cached["q"] is not None:
            q_cmd = cached["q"]
        else:
            q_sol = solve_pose(setpoint, yaw_sp, frame, q_now)
            if q_sol is not None:
                q_cmd = q_sol
                cached["key"] = key
                cached["q"] = q_sol
            else:
                print("k", k, "IK failed for", setpoint, yaw_sp)
    last_q = q_cmd

    if k < 3 or k % 5 == 0:
        print("k", k, "mode", mode, "P", [round(x, 3) for x in P], "ball",
              None if ball is None else [round(x, 3) for x in ball["c"]],
              "v", None if (est is None or est["v"] is None) else [round(x, 4) for x in est["v"]],
              "grip", None if gnow is None else round(gnow, 3))
    if step_mode["mode"] == "servo" and not servo_grip_sent:
        servo_grip_sent = True
        try:
            set_grippers({"primary": grip_cmd})
            k += 1
            print("servo mode: sent one-tick gripper target")
        except Exception as exc:
            print("set_grippers failed", str(exc)[:200])
        continue
    terminal, stepped = do_step(q_cmd, grip_cmd, emb)
    if not stepped:
        print("could not step; abort")
        report["abort"] = k
        break
    k += 1
    if terminal:
        print("terminal after step", k)
        report["terminal_step"] = k
        break

report["steps"] = k
report["mode"] = mode
report["contacts_seen"] = contacts
report["target"] = T
report["r_ball"] = r_ball
report["step_mode"] = step_mode["mode"]
result = report
