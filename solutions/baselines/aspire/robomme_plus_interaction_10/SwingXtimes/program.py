import math

# SwingXtimes: pick the named cube, swing it right-target -> left-target N times,
# put it down on the left target, then press the button.
# Every pose is derived at runtime from perception; only generic relative offsets are constants.

report = {"version": "v07_persistent_follow", "events": []}
STEP_BUDGET = 1300
steps_used = [0]


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    if len(report["events"]) < 200:
        report["events"].append(text)


def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    index = int(round((len(ordered) - 1) * fraction))
    return ordered[max(0, min(len(ordered) - 1, index))]


def median(values):
    return quantile(values, 0.5)


def neg_score_key(item):
    return -item["score"]


def y_key(item):
    return item["y"]


def is_colorful(info):
    rgb = info["rgb"]
    if rgb is None:
        return None
    hi = max(rgb)
    lo = min(rgb)
    if hi <= 0:
        return False
    return (hi - lo) > 0.35 * hi


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def qz(angle):
    return (math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0))


def quat_yaw(q):
    w, x, y, z = q
    c0x = 1.0 - 2.0 * (y * y + z * z)
    c0y = 2.0 * (x * y + w * z)
    return math.atan2(c0y, c0x)


def wrap45(angle_deg):
    a = angle_deg % 90.0
    if a > 45.0:
        a -= 90.0
    return a


# ---------------------------------------------------------------- context
ctx = get_task_context()
language = str(ctx.language)
lang = language.lower()
log("language:", language)
try:
    log("controller:", str(cam_robomme.get_controller_metadata())[:1500])
except Exception as exc:
    log("controller metadata failed:", exc)
try:
    log("task meta:", str(cam_robomme.get_task_metadata())[:3000])
except Exception as exc:
    log("task metadata failed:", exc)


# ---------------------------------------------------------------- conditioning video
try:
    log("conditioning video frames:", len(cam_robomme.get_conditioning_video()))
except Exception as exc:
    log("conditioning video error", str(exc)[:200])

color = None
words = lang.replace(",", " ").replace(".", " ").split()
for i, word in enumerate(words):
    if word in ("cube", "block") and i > 0:
        color = words[i - 1]
        break
if color is None:
    for cand in ("red", "green", "blue", "yellow", "purple", "orange"):
        if cand in words:
            color = cand
            break
if color is None:
    color = "red"

NUMBER_WORDS = {"once": 1, "one": 1, "twice": 2, "two": 2, "thrice": 3, "three": 3, "four": 4,
                "five": 5, "six": 6}
cycles = 1
if "repeat" in lang:
    for i, word in enumerate(words):
        if word in ("times", "time") and i > 0:
            prev = words[i - 1]
            if prev in NUMBER_WORDS:
                cycles = NUMBER_WORDS[prev]
            else:
                try:
                    cycles = int(prev)
                except Exception:
                    pass
        elif word in ("once", "twice", "thrice"):
            cycles = NUMBER_WORDS[word]
cycles = max(1, min(6, cycles))
report["color"] = color
report["cycles"] = cycles
log("color", color, "cycles", cycles)

# ---------------------------------------------------------------- robot / cameras
state0 = get_robot_state()
base = state0.base_frame
home_pose = state0.end_effector_poses["primary"]
home_q = tuple(float(v) for v in home_pose.quaternion_wxyz)
home_pos = tuple(float(v) for v in home_pose.position)
home_yaw = quat_yaw(home_q)
log("base frame", base, "home pos", [round(v, 4) for v in home_pos], "home q",
    [round(v, 4) for v in home_q], "home yaw deg", round(math.degrees(home_yaw), 1))

camera_names = []
try:
    obs0 = get_observation()
    camera_names = [str(k) for k in obs0.cameras.keys()]
except Exception as exc:
    log("observation camera listing failed:", exc)
log("cameras:", camera_names)


def pick_camera(keyword, default):
    for name in camera_names:
        if keyword in name.lower():
            return name
    return default


WRIST = pick_camera("wrist", "wrist")
FRONT = pick_camera("front", "front")
CAMERAS = [WRIST, FRONT]
# objects the arm can act on lie within this horizontal radius of the home TCP; drops robot-base masks
WORKSPACE_RADIUS = 0.42


def gripper_value():
    try:
        st = get_robot_state()
    except Exception:
        return None
    for attempt in range(3):
        try:
            if attempt == 0:
                val = st.gripper_positions["primary"]
            elif attempt == 1:
                val = st.grippers["primary"]
            else:
                val = st.gripper_position["primary"]
        except Exception:
            continue
        try:
            return float(val)
        except Exception:
            try:
                return float(val[0])
            except Exception:
                continue
    return None


# ---------------------------------------------------------------- perception
def candidates(camera, prompt, max_count=6, workspace=True):
    out = []
    try:
        seg = segment_text(camera, prompt)
    except Exception as exc:
        log("segment_text error", camera, prompt, exc)
        return out
    try:
        if not seg.ok:
            log("segment_text not ok", camera, prompt)
            return out
    except Exception:
        pass
    items = None
    try:
        items = list(seg.segmentations)
    except Exception:
        try:
            items = list(seg.masks)
        except Exception:
            items = []
    scores = None
    try:
        scores = list(seg.scores)
    except Exception:
        scores = None
    for index, item in enumerate(items[:max_count]):
        score = None
        try:
            score = float(item.score)
        except Exception:
            try:
                score = float(scores[index])
            except Exception:
                score = 0.5
        try:
            cloud = mask_to_point_cloud(item, camera, target_frame=base)
        except Exception as exc:
            log("mask_to_point_cloud error", camera, prompt, exc)
            continue
        pts = []
        try:
            for p in cloud.points:
                x = float(p[0])
                y = float(p[1])
                z = float(p[2])
                if x == x and y == y and z == z:
                    pts.append((x, y, z))
        except Exception as exc:
            log("point read error", exc)
            continue
        cols = None
        for color_attempt in range(2):
            if cols is not None:
                break
            try:
                if color_attempt == 0:
                    raw = cloud.colors
                else:
                    raw = cloud.rgb
                if raw is not None and len(raw) == len(pts):
                    cols = [(float(c[0]), float(c[1]), float(c[2])) for c in raw]
            except Exception:
                cols = None
        if len(pts) < 8:
            continue
        info = describe(pts, cols)
        if info is None:
            continue
        if workspace and math.hypot(info["x"] - home_pos[0], info["y"] - home_pos[1]) > WORKSPACE_RADIUS:
            continue
        info["score"] = score
        info["prompt"] = prompt
        info["camera"] = camera
        out.append(info)
    return out


def describe(pts, cols):
    mx = median([p[0] for p in pts])
    my = median([p[1] for p in pts])
    mz = median([p[2] for p in pts])
    kept = []
    kept_cols = []
    for i, p in enumerate(pts):
        if abs(p[0] - mx) < 0.08 and abs(p[1] - my) < 0.08 and abs(p[2] - mz) < 0.08:
            kept.append(p)
            if cols is not None:
                kept_cols.append(cols[i])
    if len(kept) < 8:
        return None
    xs = [p[0] for p in kept]
    ys = [p[1] for p in kept]
    zs = [p[2] for p in kept]
    info = {
        "n": len(kept),
        "x": median(xs),
        "y": median(ys),
        "z05": quantile(zs, 0.05),
        "z10": quantile(zs, 0.10),
        "z50": quantile(zs, 0.5),
        "z90": quantile(zs, 0.90),
        "z95": quantile(zs, 0.95),
        "ext": max(quantile(xs, 0.95) - quantile(xs, 0.05), quantile(ys, 0.95) - quantile(ys, 0.05)),
        "pts": kept,
        "rgb": None,
    }
    if kept_cols:
        info["rgb"] = (sum(c[0] for c in kept_cols) / len(kept_cols),
                       sum(c[1] for c in kept_cols) / len(kept_cols),
                       sum(c[2] for c in kept_cols) / len(kept_cols))
    return info


def short(info):
    return {"cam": info["camera"], "prompt": info["prompt"], "score": round(info["score"], 3), "n": info["n"],
            "xy": (round(info["x"], 3), round(info["y"], 3)), "z10": round(info["z10"], 4),
            "z90": round(info["z90"], 4), "ext": round(info["ext"], 3),
            "rgb": None if info["rgb"] is None else tuple(round(v, 2) for v in info["rgb"])}


def color_matches(info, name):
    rgb = info["rgb"]
    if rgb is None:
        return None
    r, g, b = rgb
    if name == "red":
        return r > 1.4 * g and r > 1.4 * b
    if name == "green":
        return g > 1.25 * r and g > 1.25 * b
    if name == "blue":
        return b > 1.4 * r and b > 1.25 * g
    return None


# --- table height
table_z = None
for cam in (FRONT, WRIST):
    if table_z is not None:
        break
    for prompt in ("wooden table", "table"):
        found = candidates(cam, prompt, max_count=1, workspace=False)
        if found:
            table_z = found[0]["z50"]
            log("table from", cam, prompt, round(table_z, 4), "n", found[0]["n"])
            break

# --- pool all scene candidates
cube_cands = []
for cam in CAMERAS:
    for prompt in (color + " cube", color + " block"):
        cube_cands += candidates(cam, prompt, max_count=3)
target_cands = []
for cam in CAMERAS:
    for prompt in ("white round target", "round target disc", "white disc"):
        target_cands += candidates(cam, prompt, max_count=5)
button_cands = []
for cam in CAMERAS:
    for prompt in ("button", "white square button with gray cap"):
        button_cands += candidates(cam, prompt, max_count=4)

for info in cube_cands:
    log("cube cand", short(info))
for info in target_cands:
    log("target cand", short(info))
for info in button_cands:
    log("button cand", short(info))

object_lows = [info["z05"] for info in target_cands + button_cands + cube_cands]
if table_z is not None and object_lows:
    lowest = min(object_lows)
    if table_z > lowest + 0.01 or table_z < lowest - 0.05:
        log("table estimate", round(table_z, 4), "inconsistent with lowest object point", round(lowest, 4))
        table_z = None
if table_z is None:
    lows = object_lows
    if lows:
        table_z = min(lows)
        log("table from lowest candidate point", round(table_z, 4))
    else:
        table_z = home_pos[2] - 0.5
        log("table fallback from home height", round(table_z, 4))
report["table_z"] = round(table_z, 4)

# --- cube selection
best_cube = None
best_key = None
for info in cube_cands:
    top = info["z90"] - table_z
    if top < 0.015 or top > 0.09:
        continue
    if info["ext"] > 0.09:
        continue
    match = color_matches(info, color)
    if match is False:
        continue
    key = info["score"] + (0.5 if match else 0.0) + (0.1 if info["camera"] == WRIST else 0.0)
    if best_key is None or key > best_key:
        best_key = key
        best_cube = info
if best_cube is None:
    log("cube not found with primary prompts; trying fallbacks")
    for prompt in (color + " box", color + " object", "small cube", "cube"):
        for cam in CAMERAS:
            for info in candidates(cam, prompt, max_count=5):
                log("cube cand", short(info))
                top = info["z90"] - table_z
                if top < 0.015 or top > 0.09 or info["ext"] > 0.09:
                    continue
                if color_matches(info, color) is False:
                    continue
                if best_cube is None or info["score"] > best_cube["score"]:
                    best_cube = info
        if best_cube is not None:
            break
if best_cube is None:
    for prompt in (color + " cube", "cube"):
        for cam in CAMERAS:
            try:
                loc = localize_object(prompt, camera_name=cam, target_frame=base)
                if loc.ok and len(loc.point_cloud.points) >= 8:
                    pts = [(float(p[0]), float(p[1]), float(p[2])) for p in loc.point_cloud.points]
                    info = describe(pts, None)
                    if info is not None:
                        info["score"] = 0.0
                        info["prompt"] = prompt
                        info["camera"] = cam
                        best_cube = info
                        break
            except Exception as exc:
                log("localize cube error", exc)
        if best_cube is not None:
            break
if best_cube is None:
    raise ValueError("cube not found")
log("cube chosen", short(best_cube))


def cube_yaw_deg(info):
    pts = info["pts"]
    top = quantile([p[2] for p in pts], 0.95)
    tops = [p for p in pts if p[2] > top - 0.008]
    if len(tops) < 8:
        tops = pts
    best = None
    for deg in range(0, 90, 2):
        a = math.radians(deg)
        c = math.cos(a)
        s = math.sin(a)
        us = [p[0] * c + p[1] * s for p in tops]
        vs = [-p[0] * s + p[1] * c for p in tops]
        area = (quantile(us, 0.97) - quantile(us, 0.03)) * (quantile(vs, 0.97) - quantile(vs, 0.03))
        if best is None or area < best[0]:
            best = (area, deg)
    return best[1]


def cube_center(info):
    pts = info["pts"]
    top = quantile([p[2] for p in pts], 0.95)
    tops = [p for p in pts if p[2] > top - 0.008]
    if len(tops) < 8:
        tops = pts
    xs = [p[0] for p in tops]
    ys = [p[1] for p in tops]
    return ((quantile(xs, 0.03) + quantile(xs, 0.97)) / 2.0, (quantile(ys, 0.03) + quantile(ys, 0.97)) / 2.0, top)


# --- button selection: consensus over cameras and prompts
button = None
bclusters = []
for info in button_cands:
    top = info["z95"] - table_z
    if top < 0.018 or top > 0.07:
        continue
    if info["ext"] > 0.12 or info["ext"] < 0.02:
        continue
    if math.hypot(info["x"] - best_cube["x"], info["y"] - best_cube["y"]) < 0.03:
        continue
    if color_matches(info, color):
        continue
    if is_colorful(info):
        continue
    key = info["score"] + (0.3 if 0.05 <= info["ext"] <= 0.1 else 0.0)
    placed = False
    for cl in bclusters:
        if math.hypot(info["x"] - cl["x"], info["y"] - cl["y"]) < 0.04:
            cl["members"].append(info)
            cl["score"] += key
            placed = True
            break
    if not placed:
        bclusters.append({"x": info["x"], "y": info["y"], "score": key, "members": [info]})
bclusters = sorted(bclusters, key=neg_score_key)
for cl in bclusters:
    log("button cluster", round(cl["x"], 3), round(cl["y"], 3), "score", round(cl["score"], 3),
        "members", len(cl["members"]))
if bclusters:
    best_members = bclusters[0]["members"]
    pooled = []
    for m in best_members:
        pooled += m["pts"]
    button = describe(pooled, None)
    if button is not None:
        button["score"] = bclusters[0]["score"]
        button["prompt"] = "cluster"
        button["camera"] = "pooled"
        log("button chosen", short(button))

# --- targets
def choose_targets(cands):
    flat = []
    for info in cands:
        top = info["z90"] - table_z
        if top > 0.0125 or top < -0.01:
            continue
        if info["ext"] < 0.03 or info["ext"] > 0.13:
            continue
        if math.hypot(info["x"] - best_cube["x"], info["y"] - best_cube["y"]) < 0.035:
            continue
        if button is not None and math.hypot(info["x"] - button["x"], info["y"] - button["y"]) < 0.045:
            continue
        if is_colorful(info):
            continue
        flat.append(info)
    clusters = []
    for info in flat:
        placed = False
        for cl in clusters:
            if math.hypot(info["x"] - cl["x"], info["y"] - cl["y"]) < 0.035:
                cl["members"].append(info)
                cl["score"] += info["score"]
                cl["x"] = sum(m["x"] for m in cl["members"]) / len(cl["members"])
                cl["y"] = sum(m["y"] for m in cl["members"]) / len(cl["members"])
                placed = True
                break
        if not placed:
            clusters.append({"x": info["x"], "y": info["y"], "score": info["score"], "members": [info]})
    clusters = sorted(clusters, key=neg_score_key)
    for cl in clusters:
        log("target cluster", round(cl["x"], 3), round(cl["y"], 3), "score", round(cl["score"], 3),
            "members", len(cl["members"]))
    picked = []
    for cl in clusters:
        if all(math.hypot(cl["x"] - o["x"], cl["y"] - o["y"]) > 0.1 for o in picked):
            picked.append(cl)
        if len(picked) == 2:
            break
    return picked


chosen = choose_targets(target_cands)
if len(chosen) < 2:
    log("fewer than two targets from primary prompts; trying fallback prompts")
    for prompt in ("target", "white circle", "bullseye", "round white pad", "white plate"):
        for cam in CAMERAS:
            extra = candidates(cam, prompt, max_count=5)
            for info in extra:
                log("target cand", short(info))
            target_cands += extra
        chosen = choose_targets(target_cands)
        if len(chosen) >= 2:
            break
if len(chosen) < 2:
    raise ValueError("fewer than two targets found")
right_t, left_t = sorted(chosen, key=y_key)
target_top = max(quantile([m["z90"] for m in right_t["members"] + left_t["members"]], 0.5), table_z)
log("right target", round(right_t["x"], 3), round(right_t["y"], 3), "left target", round(left_t["x"], 3),
    round(left_t["y"], 3), "target top", round(target_top, 4))

if button is None:
    # fall back: highest non-cube, non-target white object
    best_key = None
    for info in button_cands + target_cands:
        top = info["z95"] - table_z
        if top < 0.018 or top > 0.07 or info["ext"] > 0.12:
            continue
        if is_colorful(info):
            continue
        if any(math.hypot(info["x"] - t["x"], info["y"] - t["y"]) < 0.04 for t in (right_t, left_t)):
            continue
        if math.hypot(info["x"] - best_cube["x"], info["y"] - best_cube["y"]) < 0.03:
            continue
        if best_key is None or top > best_key:
            best_key = top
            button = info
    if button is not None:
        log("button fallback", short(button))

report["right_target"] = (round(right_t["x"], 3), round(right_t["y"], 3))
report["left_target"] = (round(left_t["x"], 3), round(left_t["y"], 3))

# ---------------------------------------------------------------- motion helpers (v03)
# This benchmark's native controller takes a TCP target each tick; the adapter maps a joint command to
# that TCP through forward kinematics. The arm's real joints therefore settle in the native solver's
# configuration, not the IK one, and move_to_pose/execute_trajectory's joint-space convergence check
# never passes (observed joint errors 0.02-0.99 rad with the TCP on target). Drive the TCP directly:
# interpolate a Cartesian path, solve IK per waypoint (seeded from the previous one) and step() it,
# then verify convergence on the measured TCP position.
emb = state0.embodiment
gripper_cmd = [1.0]
ended = [False]
MAX_LIN_STEP = 0.015      # metres per control tick
MAX_ANG_STEP = math.radians(4.0)


def cur_pose():
    st = get_robot_state()
    p = st.end_effector_poses["primary"]
    q = [float(v) for v in st.joint_positions["primary"]]
    return (tuple(float(v) for v in p.position), tuple(float(v) for v in p.quaternion_wxyz), q)


def qdot(a, b):
    return sum(a[i] * b[i] for i in range(4))


def slerp(a, b, t):
    d = qdot(a, b)
    if d < 0.0:
        b = tuple(-v for v in b)
        d = -d
    if d > 0.9995:
        out = tuple(a[i] + t * (b[i] - a[i]) for i in range(4))
    else:
        th = math.acos(max(-1.0, min(1.0, d)))
        s = math.sin(th)
        wa = math.sin((1.0 - t) * th) / s
        wb = math.sin(t * th) / s
        out = tuple(wa * a[i] + wb * b[i] for i in range(4))
    n = math.sqrt(sum(v * v for v in out))
    return tuple(v / n for v in out)


def make_action(q, g):
    target = [float(v) for v in q]
    try:
        cmd = ArmCommand("joint_position", target, gripper_position=float(g), embodiment=emb)
    except Exception:
        cmd = ArmCommand("joint_position", target, gripper_position=float(g))
    try:
        return RobotAction({"primary": cmd}, embodiment=emb)
    except Exception:
        return RobotAction({"primary": cmd})


step_errors = [0]


def do_step(q, g):
    if ended[0]:
        return False
    try:
        res = step(make_action(q, g))
    except Exception as exc:
        step_errors[0] += 1
        if step_errors[0] <= 5:
            log("step error", str(exc)[:300])
        return False
    steps_used[0] += 1
    term = False
    try:
        term = bool(res.terminated) or bool(res.truncated)
    except Exception:
        term = False
    try:
        if not res.ok:
            err = ""
            try:
                err = str(res.error)[:200]
            except Exception:
                err = ""
            if "ended" in err or "terminat" in err or "truncat" in err:
                term = True
            if step_errors[0] < 5:
                step_errors[0] += 1
                log("step not ok", err)
    except Exception:
        pass
    if term:
        ended[0] = True
        log("episode ended at step", steps_used[0])
    return not term


def ik(pos, quat, seed):
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), tuple(float(v) for v in quat), base)
    try:
        r = solve_ik(target, seed_joints=seed)
        if r.ok:
            return [float(v) for v in r.joint_positions]
    except Exception as exc:
        log("ik error", str(exc)[:200])
    return None


def go(pos, quat, label, tol=0.01, max_steps=150, retry_steps=250, check_tcp=True, lin_step=None):
    if ended[0]:
        log("skip", label, "(episode ended)")
        return False
    lin = MAX_LIN_STEP if lin_step is None else lin_step
    p0, q0, j0 = cur_pose()
    dist = math.sqrt(sum((pos[i] - p0[i]) ** 2 for i in range(3)))
    d = abs(qdot(q0, quat))
    ang = 2.0 * math.acos(max(-1.0, min(1.0, d)))
    n = int(max(dist / lin, ang / MAX_ANG_STEP)) + 1
    n = max(2, min(n, max_steps))
    seed = j0
    last = None
    fails = 0
    for k in range(1, n + 1):
        t = float(k) / n
        # smooth start/stop
        s = t * t * (3.0 - 2.0 * t)
        wp = tuple(p0[i] + s * (pos[i] - p0[i]) for i in range(3))
        wq = slerp(q0, quat, s)
        sol = ik(wp, wq, seed)
        if sol is None:
            fails += 1
            continue
        seed = sol
        last = sol
        if not do_step(sol, gripper_cmd[0]):
            break
    settle = 0
    err = tcp_error(pos)
    if last is not None:
        while not ended[0] and settle < 12 and err is not None and err > max(tol, 0.004):
            do_step(last, gripper_cmd[0])
            settle += 1
            err = tcp_error(pos)
    log("move", label, "n", n, "settle", settle, "ik_fail", fails, "total", steps_used[0], "tcp_err",
        None if err is None else round(err, 4))
    return err is not None and err < max(tol, 0.012) * 2


def tcp_error(pos):
    try:
        ee = get_robot_state().end_effector_poses["primary"].position
        return math.sqrt(sum((float(ee[i]) - float(pos[i])) ** 2 for i in range(3)))
    except Exception:
        return None


def hold(nsteps, label):
    p0, q0, j0 = cur_pose()
    sol = ik(p0, q0, j0)
    if sol is None:
        sol = j0
    for k in range(nsteps):
        if not do_step(sol, gripper_cmd[0]):
            break
    log("hold", label, nsteps, "total", steps_used[0])


def grip(action, label):
    if ended[0]:
        return
    try:
        if action == "close":
            res = close_gripper()
            gripper_cmd[0] = 0.0
        else:
            res = open_gripper()
            gripper_cmd[0] = 1.0
        n = int(res.steps_executed)
        steps_used[0] += n
        log("gripper", label, action, "ok", bool(res.ok), "steps", n, "total", steps_used[0], "value",
            gripper_value())
    except Exception as exc:
        log("gripper error", label, exc)

# ---------------------------------------------------------------- swing order from the instruction
first_side = None
for word in words:
    w = word.replace("-side", "").replace("-", " ").split()
    if not w:
        continue
    if w[0] in ("left", "right"):
        first_side = w[0]
        break
if first_side is None:
    first_side = "right"
if first_side == "right":
    first_t, second_t = right_t, left_t
else:
    first_t, second_t = left_t, right_t
log("swing order: first", first_side, (round(first_t["x"], 3), round(first_t["y"], 3)), "second",
    (round(second_t["x"], 3), round(second_t["y"], 3)), "cycles", cycles)
report["first_side"] = first_side


def seg_dist(px, py, ax, ay, bx, by):
    dx = bx - ax
    dy = by - ay
    L = dx * dx + dy * dy
    if L < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


# ---------------------------------------------------------------- pick
LIFT = 0.15
SWING = 0.10
RELEASE = 0.05

cx, cy, ctop = cube_center(best_cube)
yaw_deg = cube_yaw_deg(best_cube)
delta = wrap45(yaw_deg - math.degrees(home_yaw))
grasp_q = qmul(qz(math.radians(delta)), home_q)
log("cube centre", round(cx, 4), round(cy, 4), "top", round(ctop, 4), "yaw", yaw_deg, "delta", delta)

held = False
attempt = 0
while attempt < 2 and not held and not ended[0]:
    attempt += 1
    grasp_z = table_z + 0.5 * (ctop - table_z)
    grip("open", "pre-grasp")
    go((cx, cy, table_z + LIFT), grasp_q, "above cube", tol=0.008)
    go((cx, cy, grasp_z + 0.04), grasp_q, "pre-grasp descent", tol=0.006)
    go((cx, cy, grasp_z), grasp_q, "grasp descent", tol=0.004, lin_step=0.008)
    grip("close", "grasp")
    # rotate back to the home orientation while lifting: carrying with a yawed hand left the cube
    # several cm off the visually observed target (18 and 42 deg grasps failed, 0 deg succeeded)
    go((cx, cy, table_z + LIFT), home_q, "lift", tol=0.01, lin_step=0.01)
    gv = gripper_value()
    held = True
    if gv is not None and gv > 0.05:
        log("gripper reading suggests held", gv)
    else:
        still_on_table = False
        lifted = False
        retry = None
        for cam in (FRONT, WRIST):
            for info in candidates(cam, color + " cube", max_count=4):
                if color_matches(info, color) is False:
                    continue
                if info["z90"] > ctop + 0.05:
                    lifted = True
                elif abs(info["z90"] - ctop) < 0.015 and info["ext"] < 0.09:
                    still_on_table = True
                    retry = info
        log("verify grasp: gripper", gv, "lifted", lifted, "still on table", still_on_table)
        if still_on_table and not lifted and retry is not None:
            held = False
            cx, cy, ctop = cube_center(retry)
            yaw_deg = cube_yaw_deg(retry)
            delta = wrap45(yaw_deg - math.degrees(home_yaw))
            grasp_q = qmul(qz(math.radians(delta)), home_q)
            log("regrasp at", round(cx, 4), round(cy, 4), "top", round(ctop, 4), "delta", delta)
report["grasp_attempts"] = attempt
report["held"] = held

# ---------------------------------------------------------------- swing
swing_z = table_z + SWING
# keep the first transit from passing over the second target before the first one is visited
if seg_dist(second_t["x"], second_t["y"], cx, cy, first_t["x"], first_t["y"]) < 0.10:
    mx = (cx + first_t["x"]) / 2.0
    my = (cy + first_t["y"]) / 2.0
    ox = mx - second_t["x"]
    oy = my - second_t["y"]
    norm = math.hypot(ox, oy)
    if norm < 1e-6:
        ox, oy, norm = 1.0, 0.0, 1.0
    wx = second_t["x"] + ox / norm * 0.14
    wy = second_t["y"] + oy / norm * 0.14
    go((wx, wy, table_z + LIFT), home_q, "detour around second target", tol=0.03)

# Mechanism (observed in the front video): a target can jump ~6 cm when the carried cube arrives over
# it, and a visit only registers once the cube rests over the target's *current* position. Only the
# most recently registered target is shown red. So every visit is closed-loop: arrive, wait for a
# possible jump, re-localize the target from the wrist camera, follow it, dwell, then confirm the
# target turned red (relative to the other one) before moving on.
JUMP_WAIT = 6
DWELL = 10
JUMP_GATE = 0.09
carry_q = home_q


def relocalize(t, other, label):
    # returns (x, y) of target t observed now, or None
    for cam in (WRIST, FRONT):
        best = None
        for prompt in ("round target", "white round target"):
            for info in candidates(cam, prompt, max_count=4):
                if info["z90"] - table_z > 0.022 or info["ext"] < 0.03 or info["ext"] > 0.1:
                    continue
                if button is not None and math.hypot(info["x"] - button["x"], info["y"] - button["y"]) < 0.04:
                    continue
                dd = math.hypot(info["x"] - t["x"], info["y"] - t["y"])
                # observed jumps are ~6 cm per event; a farther "target" was a light-blob false positive
                if dd > JUMP_GATE:
                    continue
                rgb = info["rgb"]
                if rgb is not None and is_colorful(info) and not (rgb[0] > 1.5 * rgb[1] and rgb[0] > 1.5 * rgb[2]):
                    continue
                if math.hypot(info["x"] - other["x"], info["y"] - other["y"]) < dd:
                    continue
                key = dd - 0.02 * info["score"]
                if best is None or key < best[0]:
                    best = (key, info)
            if best is not None:
                break
        if best is not None:
            info = best[1]
            log("relocalize", label, cam, (round(info["x"], 3), round(info["y"], 3)), "was",
                (round(t["x"], 3), round(t["y"], 3)), "n", info["n"])
            return (info["x"], info["y"])
    log("relocalize", label, "not seen")
    return None


def redness(t):
    best = None
    for prompt in ("round target", "target"):
        for info in candidates(FRONT, prompt, max_count=4):
            if info["z90"] - table_z > 0.022 or info["rgb"] is None:
                continue
            dd = math.hypot(info["x"] - t["x"], info["y"] - t["y"])
            if dd < 0.05 and (best is None or dd < best[0]):
                best = (dd, info)
        if best is not None:
            break
    if best is None:
        return None
    r, g, b = best[1]["rgb"]
    return r / (0.5 * (g + b) + 1.0)


def registered(t, other, label):
    rc = redness(t)
    ro = redness(other)
    log("redness", label, "current", None if rc is None else round(rc, 2), "other",
        None if ro is None else round(ro, 2))
    if rc is None:
        return None
    if ro is None:
        return rc > 1.5
    return rc > 1.5 and rc > 1.25 * ro


LOOK_UP = 0.08


def look(t, other, label):
    # relocalize at the hover height; if the target is not visible, climb for a wider wrist view
    seen = relocalize(t, other, label)
    if seen is None and not ended[0]:
        p0, q0, j0 = cur_pose()
        go((p0[0], p0[1], swing_z + LOOK_UP), carry_q, "look up " + label, tol=0.01)
        seen = relocalize(t, other, label + " (high)")
        if seen is None:
            # last resort: look from above the last known position
            go((t["x"], t["y"], swing_z + LOOK_UP), carry_q, "look over " + label, tol=0.01)
            seen = relocalize(t, other, label + " (high, over)")
    return seen


def visit(t, other, label):
    go((t["x"], t["y"], swing_z), carry_q, label, tol=0.006)
    if ended[0]:
        return
    unknown = 0
    for attempt_i in range(8):
        if ended[0] or STEP_BUDGET - steps_used[0] < 40:
            return
        hold(JUMP_WAIT, "jump wait " + label)
        if ended[0]:
            return
        if attempt_i == 0 and registered(t, other, label + " (on arrival)"):
            return
        seen = look(t, other, label)
        p0, q0, j0 = cur_pose()
        if seen is not None:
            off = math.hypot(seen[0] - p0[0], seen[1] - p0[1])
            if off > 0.02 or abs(p0[2] - swing_z) > 0.02:
                t["x"] = seen[0]
                t["y"] = seen[1]
                go((t["x"], t["y"], swing_z), carry_q, "follow " + label, tol=0.006)
                continue
        elif abs(p0[2] - swing_z) > 0.02:
            go((t["x"], t["y"], swing_z), carry_q, "back over " + label, tol=0.006)
        hold(DWELL, "dwell " + label)
        if ended[0]:
            return
        reg = registered(t, other, label)
        if reg:
            return
        if reg is None:
            unknown += 1
            if unknown >= 2:
                log("registration unobservable for", label, "- moving on")
                return
        log("visit not confirmed", label, "- retrying")
    log("giving up confirmation for", label)


for cycle in range(cycles):
    if ended[0]:
        break
    visit(first_t, second_t, "%s target %d" % (first_side, cycle + 1))
    visit(second_t, first_t, "second target %d" % (cycle + 1))

# ---------------------------------------------------------------- put down on the last target
go((second_t["x"], second_t["y"], table_z + RELEASE), carry_q, "lower onto last target", tol=0.008,
   lin_step=0.01)
grip("open", "release")
go((second_t["x"], second_t["y"], table_z + LIFT), carry_q, "retreat", tol=0.02)

# ---------------------------------------------------------------- press button
if button is None and not ended[0]:
    for cam in CAMERAS:
        for prompt in ("button", "gray button", "push button", "white square base", "white box"):
            for info in candidates(cam, prompt):
                top = info["z95"] - table_z
                if 0.018 < top < 0.07 and info["ext"] < 0.12 and not is_colorful(info):
                    if all(math.hypot(info["x"] - t["x"], info["y"] - t["y"]) > 0.04 for t in (right_t, left_t)):
                        button = info
                        break
            if button is not None:
                break
        if button is not None:
            break
if button is None and not ended[0]:
    for cam in (FRONT, WRIST):
        try:
            loc = localize_object("button", camera_name=cam, target_frame=base)
            if loc.ok and len(loc.point_cloud.points) >= 8:
                pts = [(float(p[0]), float(p[1]), float(p[2])) for p in loc.point_cloud.points]
                info = describe(pts, None)
                if info is not None:
                    info["score"] = 0.0
                    info["prompt"] = "localize button"
                    info["camera"] = cam
                    button = info
                    log("button from localize_object", short(button))
                    break
        except Exception as exc:
            log("localize button error", exc)
if button is None and not ended[0]:
    raise ValueError("button not found")

if button is not None and not ended[0]:
    btop = button["z95"]
    cap_pts = [p for p in button["pts"] if p[2] > table_z + 0.6 * (btop - table_z)]
    if len(cap_pts) >= 5:
        bx = median([p[0] for p in cap_pts])
        by = median([p[1] for p in cap_pts])
    else:
        bx = button["x"]
        by = button["y"]
    log("button centre", round(bx, 4), round(by, 4), "top", round(btop, 4), "cap pts", len(cap_pts))
    report["button"] = (round(bx, 3), round(by, 3))

    # the button may have been displaced as well: re-observe it from the front camera
    for info in candidates(FRONT, "white square button with gray cap", max_count=3):
        top = info["z95"] - table_z
        if 0.018 < top < 0.07 and 0.02 < info["ext"] < 0.12 and math.hypot(info["x"] - bx, info["y"] - by) < 0.12:
            capn = [p for p in info["pts"] if p[2] > table_z + 0.6 * (info["z95"] - table_z)]
            if len(capn) >= 5:
                nbx = median([p[0] for p in capn])
                nby = median([p[1] for p in capn])
                log("button re-observed", round(nbx, 4), round(nby, 4), "shift", round(math.hypot(nbx - bx, nby - by), 4))
                bx, by = nbx, nby
            break
    grip("close", "for button")
    go((bx, by, table_z + LIFT), home_q, "above button", tol=0.01)
    go((bx, by, btop + 0.03), home_q, "pre-press", tol=0.006)
    go((bx, by, btop - 0.025), home_q, "press button", tol=0.004, lin_step=0.006, check_tcp=False)
    hold(5, "press hold")
    go((bx, by, table_z + LIFT), home_q, "release button", tol=0.03)

report["steps_used"] = steps_used[0]
report["ended"] = ended[0]
log("done, steps used", steps_used[0], "ended", ended[0])
result = report
