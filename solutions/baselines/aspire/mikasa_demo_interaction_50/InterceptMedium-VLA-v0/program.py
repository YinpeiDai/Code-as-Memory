# v13: v12 + lateral target that also guarantees arrival within the remaining ticks, contact lead 0.15.
# v12: v10 with the gripper CLOSED (flat finger face, no notch) to test whether the notch is what
# strips the ball's along-path speed after contact.
# v10: v09 with gentler incremental lateral push aimed at 75% of the setpoint (undershoot is
# correctable from the pushing side, overshoot is not).
# v09: lateral-steering escort. Frame frozen on the ball's free-rolling path (a0 along, n0 toward
# target side). Hand matches the ball's along-path velocity (no friction) and pushes only laterally
# until lateral speed = v_along * lateral_offset / along_distance to target. Contact planned early.
# v08: v07 with one segment_text call per tick (fallback prompt only when lost), <=3 candidates.
# v07: velocity-matched escort pusher.
# v06 contacts happened with the hand at rest along the ball's path, so side-contact friction
# killed the ball's along-path speed (or it rebounded). v07 escorts: the hand moves alongside
# the ball at the ball's own velocity with a lateral gap, closes the gap gently, then pushes
# along dv = w*g - v_ball (g = unit(target - ball)); circle recovery kept.
import math

CAM = "front"
report = {"log": []}


def log(*parts):
    text = " ".join(str(p) for p in parts)
    report["log"].append(text[:600])


def median(values):
    vals = sorted(float(v) for v in values)
    if not vals:
        return 0.0
    return vals[len(vals) // 2]


def quant(values, q):
    vals = sorted(float(v) for v in values)
    return vals[int((len(vals) - 1) * q)]


def r3(v):
    return [round(float(x), 3) for x in v]


def unit(x, y):
    n = math.sqrt(x * x + y * y)
    if n < 1e-9:
        return (0.0, 0.0), 0.0
    return (x / n, y / n), n


def wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


ctx = get_task_context()
log("LANGUAGE:", ctx.language)
state = get_robot_state()
base_frame = state.base_frame
embodiment = state.embodiment
ee0 = state.end_effector_poses["primary"]
quat0 = ee0.quaternion_wxyz
log("EE0", r3(ee0.position), r3(quat0))


def describe(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    return {
        "c": (median(xs), median(ys), median(zs)),
        "ext": (quant(xs, 0.95) - quant(xs, 0.05), quant(ys, 0.95) - quant(ys, 0.05), quant(zs, 0.95) - quant(zs, 0.05)),
        "zmax": quant(zs, 0.95),
        "n": len(points),
    }


def find_objects(prompt, max_cands=6):
    out = []
    seg = segment_text(CAM, prompt)
    if not seg.ok:
        return out
    for cand in seg.segmentations[:max_cands]:
        try:
            pts = mask_to_point_cloud(cand, CAM, target_frame=base_frame).points
        except Exception as exc:
            log("cloud err", exc)
            continue
        if len(pts) < 3:
            continue
        info = describe(pts)
        info["score"] = float(cand.score)
        out.append(info)
    return out


# ---------------- target ----------------
target = None
for prompt in ("red and white bullseye target", "target", "red white circle on table"):
    cands = find_objects(prompt)
    flat = [c for c in cands if c["ext"][2] < 0.03 and c["ext"][0] > 0.06 and c["ext"][1] > 0.06]
    if flat:
        flat.sort(key=lambda c: -c["score"])
        target = flat[0]
        break
if target is None:
    raise ValueError("target not found")
T = (target["c"][0], target["c"][1])
table_z = target["c"][2]
log("TARGET", r3(T), "table_z", round(table_z, 4), "ext", r3(target["ext"]))


def find_ball(pred, prompts=("red ball",)):
    valid = []
    for prompt in prompts:
        for c in find_objects(prompt, 3):
            if c["ext"][0] > 0.08 or c["ext"][1] > 0.08:
                continue
            h = c["c"][2] - table_z
            if h < 0.004 or h > 0.07 or c["zmax"] > table_z + 0.09:
                continue
            valid.append(c)
        if valid:
            break
    if not valid:
        return None
    if pred is not None:
        def dist(c):
            return math.sqrt((c["c"][0] - pred[0]) ** 2 + (c["c"][1] - pred[1]) ** 2)
        valid.sort(key=dist)
        if dist(valid[0]) > 0.10:
            return None
        return valid[0]
    valid.sort(key=lambda c: -c["score"])
    return valid[0]


def fit_velocity(hist):
    pts = hist
    if len(pts) < 2:
        return None
    n = len(pts)
    mt = sum(p[0] for p in pts) / n
    mx = sum(p[1] for p in pts) / n
    my = sum(p[2] for p in pts) / n
    stt = sum((p[0] - mt) ** 2 for p in pts)
    if stt <= 0:
        return None
    vx = sum((p[0] - mt) * (p[1] - mx) for p in pts) / stt
    vy = sum((p[0] - mt) * (p[2] - my) for p in pts) / stt
    return (vx, vy)


def yaw_quat(theta):
    cw = math.cos(theta / 2.0)
    sw = math.sin(theta / 2.0)
    w0, x0, y0, z0 = (float(v) for v in quat0)
    return (cw * w0 - sw * z0, cw * x0 - sw * y0, cw * y0 + sw * x0, cw * z0 + sw * w0)


def command(xyz, theta, grip):
    st = get_robot_state()
    seed = st.joint_positions["primary"]
    ee = st.end_effector_poses["primary"].position
    tx, ty, tz = float(xyz[0]), float(xyz[1]), float(xyz[2])
    ik = None
    for frac in (1.0, 0.6, 0.3):
        gx = ee[0] + (tx - ee[0]) * frac
        gy = ee[1] + (ty - ee[1]) * frac
        gz = ee[2] + (tz - ee[2]) * frac
        ik = solve_ik(Pose((gx, gy, gz), yaw_quat(theta), base_frame), seed_joints=seed)
        if ik.ok:
            break
        log("IK fail frac", frac, r3((gx, gy, gz)), round(theta, 2))
    if ik is None or not ik.ok:
        # hold position rather than ending the episode
        ik = solve_ik(Pose((ee[0], ee[1], max(ee[2], table_z + Z_PUSH)), yaw_quat(theta), base_frame), seed_joints=seed)
        if not ik.ok:
            return None
    cmd = ArmCommand("joint_position", ik.joint_positions, gripper_position=grip, embodiment=embodiment)
    return step(RobotAction(arms={"primary": cmd}))


def terminal(res):
    try:
        if res.terminated or res.truncated:
            return True
    except Exception:
        pass
    return False


# generic relative parameters
Z_PUSH = 0.02           # tcp height above table while pushing
W_DES = 0.028           # desired ball speed toward the target, m per control tick
CONTACT_LEAD = 0.15     # first contact this far (along track) before the target's projection
ESCORT_TICKS = 5.0      # escort starts this many ticks before the planned contact
HOLD_TICKS = 2          # escort ticks at full gap before closing (hand reaches ball speed)
VLAT_MAX = 0.035        # cap on the commanded lateral ball speed (m/tick)
VLAT_SCALE = 0.75       # aim below the setpoint; later ticks top up
TIME_MARGIN = 4.0       # ticks kept in reserve before the episode limit
ENTER_DIST = 0.07       # lateral offset at which the ball is safely inside the goal region
K_LAT = 0.7             # lateral velocity-error feed-forward gain
AMBUSH_GAP = 0.03       # lateral clearance between hand and ball while waiting / escorting
CLOSE_RATE = 0.012      # lateral gap closed per tick during the escort
PUSH_DEPTH = 0.0        # press this far into the ball along the push direction
K_DV = 1.0              # feed-forward of the desired velocity change into the hand goal
LOOKAHEAD = 1.7         # ticks of ball prediction (compensates the ~0.6/tick tracking lag)
TRAIL_GAP = 0.03        # extra gap when trailing without pushing
DV_MIN = 0.004          # below this velocity error, trail instead of pushing
CIRCLE_CLEAR = 0.035
BEHIND_TOL = 1.2
CIRCLE_STEP = 0.8
MAX_YAW = 1.0

history = []
ball_v = None
radius = None
r_samples = []
pushing = False
escort_tick = None
frame = None
theta = 0.0
grip = 0.0
steps_done = 0
for tick in range(60):
    st = get_robot_state()
    ee = st.end_effector_poses["primary"].position
    pred = None
    if history:
        last = history[-1]
        if ball_v is not None:
            pred = (last[1] + ball_v[0] * (tick - last[0]), last[2] + ball_v[1] * (tick - last[0]))
        elif tick - last[0] <= 2:
            pred = (last[1], last[2])
    ball = find_ball(pred)
    if ball is None and history and tick - history[-1][0] >= 3:
        ball = find_ball(None, ("small red sphere", "red ball"))
        if ball is not None and pred is not None:
            if math.sqrt((ball["c"][0] - pred[0]) ** 2 + (ball["c"][1] - pred[1]) ** 2) > 0.15:
                ball = None
    if ball is not None:
        if history and ball_v is None and (tick - history[-1][0]) > 0:
            jump = math.sqrt((ball["c"][0] - history[-1][1]) ** 2 + (ball["c"][1] - history[-1][2]) ** 2) / (tick - history[-1][0])
            if jump > 0.07:
                history = []
        history.append((tick, ball["c"][0], ball["c"][1]))
        if ball["n"] >= 15:
            r_samples.append(0.5 * ball["ext"][1] / 0.9)
        if r_samples:
            radius = median(r_samples)
    if len(history) >= 2:
        fitted = fit_velocity(history[-3:] if pushing else history[-5:])
        if fitted is not None:
            ball_v = fitted
    if radius is not None:
        grip = 0.0
    c = (radius if radius is not None else 0.02) + 0.012
    mode = "descend"
    goal = (ee[0], ee[1], table_z + 0.08)
    bpos = None
    if ball is not None:
        bpos = (ball["c"][0], ball["c"][1])
    elif history and ball_v is not None and tick - history[-1][0] <= 5:
        last = history[-1]
        bpos = (last[1] + ball_v[0] * (tick - last[0]), last[2] + ball_v[1] * (tick - last[0]))
    dvtxt = None
    if bpos is not None and ball_v is not None:
        bx, by = bpos
        (ux, uy), speed = unit(ball_v[0], ball_v[1])
        if frame is None:
            if speed < 1e-4:
                ux, uy = 0.0, 1.0
            nx, ny = -uy, ux
            if (T[0] - bx) * nx + (T[1] - by) * ny < 0:
                nx, ny = -nx, -ny
            along = (T[0] - bx) * ux + (T[1] - by) * uy
            s_c = along - CONTACT_LEAD
            theta = math.atan2(ny, nx)
            escort_dist = ESCORT_TICKS * speed
            if s_c <= escort_dist:
                frame = (ux, uy, nx, ny)
                escort_tick = tick
                log("FRAME", r3(frame), "along", round(along, 3), "speed", round(speed, 4))
            else:
                mode = "ambush"
                s_a = s_c - escort_dist + LOOKAHEAD * speed
                ax = bx + ux * s_a - nx * (c + AMBUSH_GAP)
                ay = by + uy * s_a - ny * (c + AMBUSH_GAP)
                goal = (ax, ay, table_z + Z_PUSH)
        if frame is not None:
            ax0, ay0, nx, ny = frame
            v_al = ball_v[0] * ax0 + ball_v[1] * ay0
            v_lat = ball_v[0] * nx + ball_v[1] * ny
            px = bx + ball_v[0] * LOOKAHEAD
            py = by + ball_v[1] * LOOKAHEAD
            L = (T[0] - px) * ax0 + (T[1] - py) * ay0
            Dl = (T[0] - px) * nx + (T[1] - py) * ny
            if L > 0.03:
                vlat_aim = VLAT_SCALE * max(0.0, min(VLAT_MAX, max(v_al, 0.0) * Dl / L))
            else:
                vlat_aim = VLAT_SCALE * VLAT_MAX if Dl > 0.0 else 0.0
            ticks_left = max(1.0, 60.0 - tick - TIME_MARGIN)
            vlat_time = max(0.0, (Dl - ENTER_DIST) / ticks_left)
            vlat_des = min(VLAT_MAX, max(vlat_aim, vlat_time))
            dvl = vlat_des - v_lat
            dvtxt = round(dvl, 4)
            k = tick - escort_tick
            theta = math.atan2(ny, nx)
            if not pushing:
                gap = AMBUSH_GAP - CLOSE_RATE * max(0, k - HOLD_TICKS)
                if gap <= 0.0:
                    pushing = True
                else:
                    mode = "escort"
                    goal = (px - nx * (c + gap), py - ny * (c + gap), table_z + Z_PUSH)
            if pushing:
                if dvl > DV_MIN:
                    mode = "push"
                    off = -(c - PUSH_DEPTH) + K_LAT * dvl
                else:
                    mode = "trail"
                    off = -(c + TRAIL_GAP * 0.5)
                # hand side check: must stay on the -n side of the ball
                side = (ee[0] - bx) * nx + (ee[1] - by) * ny
                if side > -0.5 * c:
                    mode = "reside"
                    off = -(c + CIRCLE_CLEAR)
                goal = (px + nx * off, py + ny * off, table_z + Z_PUSH)
            if ball is None:
                mode = mode + "-pred"
    elif frame is not None:
        mode = "lost"
        goal = (ee[0], ee[1], table_z + Z_PUSH)
    theta = max(-MAX_YAW, min(MAX_YAW, theta))
    dist_xy = math.sqrt((goal[0] - ee[0]) ** 2 + (goal[1] - ee[1]) ** 2)
    gz = goal[2]
    if mode == "ambush" and dist_xy > 0.08:
        gz = max(gz, table_z + 0.06)
    res = command((goal[0], goal[1], gz), theta, grip)
    steps_done += 1
    log("TICK", tick, mode, "ee", r3(ee), "goal", r3((goal[0], goal[1], gz)), "yaw", round(theta, 2),
        "ball", None if ball is None else r3(ball["c"]), "v", None if ball_v is None else [round(v, 4) for v in ball_v],
        "dv", dvtxt, "r", None if radius is None else round(radius, 4))
    if res is None:
        log("command failed")
        break
    if terminal(res):
        log("TERMINAL at tick", tick)
        break

report["steps"] = steps_done
result = report
