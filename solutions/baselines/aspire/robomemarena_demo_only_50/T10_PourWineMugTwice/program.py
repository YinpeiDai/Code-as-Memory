# T10_PourWineMugTwice -- v03_prompts_hold
# Grasp the wine bottle with a horizontal side grasp, carry it over the mug, tilt it 90 deg
# (mouth toward the mug) and hold, set it upright and back off, then pour a second time.
# Every object position comes from perception at runtime; constants below are relative
# offsets/tolerances (tuned from the demonstrations' object-relative expert poses).
import math

report = {"version": "v03_prompts_hold", "events": []}


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    report["events"].append(text)


# ---------------------------------------------------------------- small linear algebra
def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def matvec(a, v):
    return [sum(a[i][k] * v[k] for k in range(3)) for i in range(3)]


def transpose(a):
    return [[a[j][i] for j in range(3)] for i in range(3)]


def rot_x(theta):
    c = math.cos(theta)
    s = math.sin(theta)
    return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]


def rot_z(theta):
    c = math.cos(theta)
    s = math.sin(theta)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def quat_to_mat(q):
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def mat_to_quat(m):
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
    if w < 0:
        n = -n
    return [w / n, x / n, y / n, z / n]


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]


# ---------------------------------------------------------------- frames
state0 = get_robot_state()
base_frame = state0.base_frame
embodiment = state0.embodiment
home_pose = state0.end_effector_poses["primary"]
home_joints = [float(v) for v in state0.joint_positions["primary"]]
log("task:", get_task_context().language)
log("base_frame:", base_frame, "embodiment:", embodiment)
log("home ee pos:", [round(float(v), 4) for v in home_pose.position], "quat:", [round(float(v), 4) for v in home_pose.quaternion_wxyz])
try:
    log("controller metadata:", cam_robomemarena.get_controller_metadata())
except Exception as exc:
    log("controller metadata unavailable:", exc)

# Robot calibration reference (not scene geometry): the home end-effector orientation the
# offsets below were measured against, wxyz, from the demonstrations' first frame (home joints
# are identical in every demonstration). If the public EE frame reports a different home
# orientation, treat the difference as a constant EE-frame offset C and right-multiply it onto
# every orientation target: R_target_public = R_target_reference * C.
REF_HOME = quat_to_mat([-0.00001, 0.9996, 0.00025, -0.0284])
home_mat = quat_to_mat(home_pose.quaternion_wxyz)
EE_OFFSET = matmul(transpose(REF_HOME), home_mat)
offset_angle = math.degrees(math.acos(max(-1.0, min(1.0, (EE_OFFSET[0][0] + EE_OFFSET[1][1] + EE_OFFSET[2][2] - 1.0) / 2.0))))
log("home orientation vs reference (deg):", round(offset_angle, 2))
if offset_angle < 4.0:
    EE_OFFSET = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
else:
    log("applying EE-frame offset", EE_OFFSET)
report["home_offset_deg"] = offset_angle


def offset(v):
    return [float(v[0]), float(v[1]), float(v[2])]


# Side grasp: approach (gripper z) along +y, gripper x pointing down, fingers close along x.
SIDE = [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]
UPRIGHT = matmul(SIDE, EE_OFFSET)


def tilted(deg):
    # rotate about the finger axis (x) so the bottle mouth swings toward +y (the mug side)
    return matmul(matmul(rot_x(-math.radians(deg)), SIDE), EE_OFFSET)


def make_pose(pos, mat):
    return Pose([float(pos[0]), float(pos[1]), float(pos[2])], mat_to_quat(mat), base_frame)


# ---------------------------------------------------------------- motion helpers
PLANNED = MotionStrategy(trajectory_planner="curobo")
steps_used = [0]
STEP_SOFT_LIMIT = 1900
terminated = [False]


def ee_position():
    return [float(v) for v in get_robot_state().end_effector_poses["primary"].position]


def check_terminal(res):
    try:
        if bool(res.terminated):
            terminated[0] = True
    except Exception:
        pass
    try:
        if bool(res.truncated):
            terminated[0] = True
    except Exception:
        pass


def count(res):
    try:
        steps_used[0] += int(res.steps_executed)
    except Exception:
        pass
    check_terminal(res)


def go(label, pos, mat, tol=0.015, max_steps=300, strategy=None, retries=1):
    if terminated[0]:
        return False
    target = make_pose(pos, mat)
    ok = False
    cap = max_steps
    for attempt in range(retries + 1):
        err = ""
        executed = 0
        try:
            if strategy is None:
                res = move_to_pose(target, tolerance=tol, max_steps=cap)
            else:
                res = move_to_pose(target, tolerance=tol, max_steps=cap, strategy=strategy)
            count(res)
            ok = bool(res.ok)
            try:
                executed = int(res.steps_executed)
            except Exception:
                executed = -1
            if not ok:
                try:
                    err = str(res.error)
                except Exception:
                    err = "?"
            log("move", label, "attempt", attempt, "cap", cap, "ok", ok, "steps", executed, "total", steps_used[0], err[:240])
        except Exception as exc:
            err = str(exc)
            log("move", label, "attempt", attempt, "exception", err[:240])
            ok = False
        if ok or terminated[0]:
            break
        if "max_steps" in err or "exceeds" in err:
            cap = cap * 2
            continue
        # a servo that stopped short is accepted when the fingertip point is close enough
        try:
            here = ee_position()
            dist = math.sqrt(sum((here[k] - float(pos[k])) ** 2 for k in range(3)))
        except Exception:
            dist = 1.0
        log("move", label, "position error after failure", round(dist, 4))
        if dist < 0.02:
            ok = True
            break
        if steps_used[0] > STEP_SOFT_LIMIT:
            break
    return ok


def transit(label, pos, mat):
    # free-space transit: collision-aware plan first, then explicit fallback to interpolation
    if go(label + "/curobo", pos, mat, tol=0.015, max_steps=500, strategy=PLANNED, retries=1):
        return True
    return go(label + "/interp", pos, mat, tol=0.015, max_steps=400, retries=2)


def hold(label, ticks, gripper):
    """Advance time holding the current joint target with an explicit gripper command."""
    if terminated[0]:
        return
    joints = [float(v) for v in get_robot_state().joint_positions["primary"]]
    done = 0
    mode = 0
    for tick in range(ticks):
        if terminated[0]:
            break
        try:
            if mode == 0:
                action = RobotAction(arms={"primary": ArmCommand("joint_position", joints, gripper_position=gripper, embodiment=embodiment)})
            else:
                action = RobotAction(arms={"primary": ArmCommand("joint_position", joints, gripper_position=gripper)})
            res = step(action)
            done += 1
            check_terminal(res)
        except TypeError as exc:
            if mode == 0:
                mode = 1
                continue
            log("hold", label, "step type error", str(exc)[:200])
            break
        except Exception as exc:
            log("hold", label, "step exception", str(exc)[:200])
            break
    if done < ticks and not terminated[0]:
        # fallback: servo to the same joints with an unreachable tolerance to spend ticks
        try:
            res = move_to_joints(joints, tolerance=0.00001, max_steps=ticks - done)
            check_terminal(res)
            done += int(res.steps_executed)
        except Exception as exc:
            log("hold", label, "fallback exception", str(exc)[:200])
    steps_used[0] += done
    log("hold", label, "ticks", done, "total", steps_used[0], "terminated", terminated[0])


# ---------------------------------------------------------------- perception helpers
CAMERA = "agentview"


def cloud_points(candidate, camera):
    try:
        pc = mask_to_point_cloud(candidate, camera, target_frame=base_frame)
        return [[float(p[0]), float(p[1]), float(p[2])] for p in pc.points]
    except Exception as exc:
        log("mask_to_point_cloud failed:", str(exc)[:200])
        return []


def candidates(prompts, camera, limit=6):
    found = []
    for prompt in prompts:
        try:
            seg = segment_text(camera, prompt)
        except Exception as exc:
            log("segment_text exception", prompt, str(exc)[:200])
            continue
        if not seg.ok:
            log("segment_text not ok", prompt)
            continue
        index = 0
        for cand in seg.segmentations[:limit]:
            try:
                score = float(cand.score)
            except Exception:
                score = 0.0
            pts = cloud_points(cand, camera)
            found.append({"prompt": prompt, "rank": index, "score": score, "points": pts})
            index += 1
    return found


def filter_object(points, table_z, radius, max_height):
    pts = [p for p in points if p[2] > table_z + 0.006 and p[2] < table_z + max_height]
    if len(pts) < 5:
        return pts
    for iteration in range(3):
        cx = quantile([p[0] for p in pts], 0.5)
        cy = quantile([p[1] for p in pts], 0.5)
        kept = [p for p in pts if (p[0] - cx) ** 2 + (p[1] - cy) ** 2 < radius * radius]
        if len(kept) < 5:
            break
        pts = kept
    return pts


def summarize(pts, table_z):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return {
        "x": quantile(xs, 0.5),
        "y": quantile(ys, 0.5),
        "top": quantile(zs, 0.95),
        "height": quantile(zs, 0.95) - table_z,
        "spread_x": quantile(xs, 0.9) - quantile(xs, 0.1),
        "spread_y": quantile(ys, 0.9) - quantile(ys, 0.1),
        "n": len(pts),
    }


def pick_object(name, prompts, table_z, radius, min_h, max_h, max_spread, camera, exclude=None):
    best = None
    first = None
    for cand in candidates(prompts, camera):
        pts = filter_object(cand["points"], table_z, radius, 0.35)
        if len(pts) < 8:
            continue
        info = summarize(pts, table_z)
        info["prompt"] = cand["prompt"]
        info["score"] = cand["score"]
        plausible = min_h <= info["height"] <= max_h and info["spread_x"] <= max_spread and info["spread_y"] <= max_spread
        if exclude is not None and (info["x"] - exclude["x"]) ** 2 + (info["y"] - exclude["y"]) ** 2 < 0.05 * 0.05:
            plausible = False
        log(name, "candidate", cand["prompt"], cand["rank"], "score", round(cand["score"], 3), "n", info["n"],
            "xy", round(info["x"], 4), round(info["y"], 4), "h", round(info["height"], 4),
            "spread", round(info["spread_x"], 3), round(info["spread_y"], 3), "plausible", plausible)
        if first is None:
            first = info
        if plausible and (best is None or info["score"] > best["score"]):
            best = info
    if best is None:
        best = first
    return best


def estimate_table(camera, objects_low):
    table_z = None
    for cand in candidates(("table", "dining table", "wooden table"), camera, limit=3):
        pts = cand["points"]
        if len(pts) < 50:
            continue
        z = quantile([p[2] for p in pts], 0.5)
        log("table candidate", cand["prompt"], "n", len(pts), "median z", round(z, 4))
        if objects_low is None or (objects_low - 0.05 <= z <= objects_low + 0.01):
            table_z = z
            break
    if table_z is None and objects_low is not None:
        table_z = objects_low - 0.006
    return table_z


def raw_low(prompts, camera):
    lows = []
    for cand in candidates(prompts, camera, limit=1):
        if len(cand["points"]) >= 8:
            lows.append(quantile([p[2] for p in cand["points"]], 0.05))
    return lows


def perceive(camera):
    lows = raw_low(("wine bottle", "bottle", "mug"), camera)
    low = min(lows) if lows else None
    table_z = estimate_table(camera, low)
    if table_z is None:
        return None
    log("table z:", round(table_z, 4), "object low:", low)
    bottle = pick_object("bottle", ("wine bottle", "dark green wine bottle", "bottle", "black bottle", "glass bottle"), table_z,
                         0.05, 0.07, 0.30, 0.09, camera)
    mug = pick_object("mug", ("mug", "yellow mug", "coffee mug", "cup"), table_z,
                      0.08, 0.04, 0.20, 0.16, camera, exclude=bottle)
    if bottle is None or mug is None:
        return None
    return {"table": table_z, "bottle": bottle, "mug": mug}


# ---------------------------------------------------------------- task
result = report
try:
    open_gripper()
    scene = perceive(CAMERA)
    if scene is None:
        log("agentview perception failed; trying wrist camera")
        scene = perceive("wrist")
    if scene is None:
        raise ValueError("could not localize bottle/mug/table")
    table_z = scene["table"]
    bottle = scene["bottle"]
    mug = scene["mug"]
    log("bottle:", bottle)
    log("mug:", mug)
    report["bottle"] = [bottle["x"], bottle["y"], bottle["top"]]
    report["mug"] = [mug["x"], mug["y"], mug["top"]]
    report["table_z"] = table_z

    # --- grasp geometry (relative to the observed bottle and table plane)
    g_off = offset([-0.018, -0.004, 0.0])
    grasp = [bottle["x"] + g_off[0], bottle["y"] + g_off[1], table_z + 0.034]
    hover = [grasp[0], grasp[1] - 0.0, table_z + 0.22]
    bottle_len = bottle["top"] - grasp[2]          # grasp point to bottle top
    if bottle_len < 0.06 or bottle_len > 0.25:
        log("implausible bottle length", bottle_len, "-> clamped")
        bottle_len = min(0.25, max(0.06, bottle_len))
    log("grasp", grasp, "bottle_len", round(bottle_len, 4))

    # --- pour geometry (relative to the observed mug): mouth over the mug centre
    rim = mug["top"]
    p_off = offset([-0.012, -bottle_len, 0.0])
    pour = [mug["x"] + p_off[0], mug["y"] + p_off[1], rim + 0.118]
    pre_off = offset([-0.016, 0.045, 0.018])
    prepour = [pour[0] + pre_off[0], pour[1] + pre_off[1], pour[2] + pre_off[2]]
    r_off = offset([-0.093, 0.010, 0.0])
    retreat = [mug["x"] + r_off[0], mug["y"] + r_off[1], rim + 0.102]
    carry_z = max(table_z + 0.26, prepour[2])
    log("pour", pour, "prepour", prepour, "retreat", retreat, "carry_z", round(carry_z, 4))

    # --- approach and grasp
    transit("hover", hover, UPRIGHT)
    for frac in (0.45, 0.8):
        z = hover[2] + (grasp[2] - hover[2]) * frac
        go("descend", [grasp[0], grasp[1], z], UPRIGHT, tol=0.015, max_steps=300)
    go("grasp", grasp, UPRIGHT, tol=0.01, max_steps=300)
    try:
        res = close_gripper()
        count(res)
        log("close_gripper ok", res.ok, "status", res.status, "steps", res.steps_executed)
    except Exception as exc:
        log("close_gripper exception", str(exc)[:200])

    # --- lift straight up
    go("lift1", [grasp[0], grasp[1], table_z + 0.12], UPRIGHT, tol=0.015, max_steps=300)
    go("lift2", [grasp[0], grasp[1], carry_z], UPRIGHT, tol=0.015, max_steps=300)

    # grasp check: is a bottle still standing on the table where it was?
    try:
        again = pick_object("recheck", ("wine bottle", "bottle"), table_z, 0.05, 0.07, 0.30, 0.09, CAMERA)
        if again is not None:
            standing = (abs(again["x"] - bottle["x"]) < 0.04 and abs(again["y"] - bottle["y"]) < 0.04
                        and again["top"] < bottle["top"] + 0.03)
            log("post-lift bottle", again, "still standing:", standing)
            report["missed_grasp"] = standing
            if standing:
                # one retry from a fresh observation
                open_gripper()
                bottle = again
                grasp = [bottle["x"] + g_off[0], bottle["y"] + g_off[1], table_z + 0.034]
                go("re-hover", [grasp[0], grasp[1], table_z + 0.22], UPRIGHT, tol=0.015, max_steps=300)
                go("re-descend", [grasp[0], grasp[1], table_z + 0.11], UPRIGHT, tol=0.015, max_steps=300)
                go("re-grasp", grasp, UPRIGHT, tol=0.01, max_steps=300)
                res = close_gripper()
                count(res)
                go("re-lift1", [grasp[0], grasp[1], table_z + 0.12], UPRIGHT, tol=0.015, max_steps=300)
                go("re-lift2", [grasp[0], grasp[1], carry_z], UPRIGHT, tol=0.015, max_steps=300)
    except Exception as exc:
        log("grasp check exception", str(exc)[:200])

    # --- carry to the pre-pour pose (holding: interpolation, staged)
    here = ee_position()
    mid = [(here[0] + prepour[0]) / 2.0, (here[1] + prepour[1]) / 2.0, carry_z]
    go("carry-mid", mid, UPRIGHT, tol=0.02, max_steps=300)
    go("carry-above", [prepour[0], prepour[1], carry_z], UPRIGHT, tol=0.02, max_steps=300)
    go("prepour1", prepour, UPRIGHT, tol=0.012, max_steps=300)

    def tilt_between(label, start, end, angles):
        n = len(angles)
        for index in range(n):
            frac = (index + 1) / float(n)
            pos = [start[k] + (end[k] - start[k]) * frac for k in range(3)]
            go(label + "-" + str(angles[index]), pos, tilted(angles[index]), tol=0.015, max_steps=300)

    # --- pour 1
    tilt_between("pour1", prepour, pour, (30, 60, 90))
    hold("pour1", 60, 0.0)

    # --- upright, back off, return
    tilt_between("upright1", pour, prepour, (60, 30, 0))
    if steps_used[0] < STEP_SOFT_LIMIT - 300:
        go("retreat", retreat, UPRIGHT, tol=0.015, max_steps=300, retries=0)
        go("prepour2", prepour, UPRIGHT, tol=0.012, max_steps=300, retries=0)
    else:
        log("step budget low: skipping retreat between pours")

    # --- pour 2 (stay tilted over the mug at the end, as the expert does)
    tilt_between("pour2", prepour, pour, (30, 60, 90))
    hold("pour2", 80, 0.0)
    report["completed"] = True
except Exception as exc:
    log("program exception:", str(exc)[:300])
    report["completed"] = False

report["steps_used"] = steps_used[0]
report["terminated_seen"] = terminated[0]
result = report
