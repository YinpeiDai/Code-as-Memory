import math

# ButtonUnmaskSwap (RoboMME-Plus): remember which cube sits where at tick 0, follow every
# container through the shuffle with a per-tick depth tracker (front camera), press the
# buttons once the scene is still, then lift the containers hiding the requested cubes in order.

LOGS = []


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(LOGS) < 500:
        LOGS.append(text)


report = {"stage": "start"}
S = {
    "tick": 0, "mode": None, "variant": None, "terminal": False, "grip": 1.0,
    "track_on": False, "emb": None, "arm_mode": "joint_position", "dither": 1.0,
}

# ----------------------------------------------------------------------------- utils


def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    idx = int((len(ordered) - 1) * fraction)
    return ordered[idx]


def dist2(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def qrot(q, v):
    p = (0.0, v[0], v[1], v[2])
    qc = (q[0], -q[1], -q[2], -q[3])
    r = qmul(qmul(q, p), qc)
    return (r[1], r[2], r[3])


def qyaw(theta):
    return (math.cos(theta / 2.0), 0.0, 0.0, math.sin(theta / 2.0))


def quat_to_mat(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w = w / n
    x = x / n
    y = y / n
    z = z / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def as_list(x):
    try:
        return x.tolist()
    except Exception:
        return [v for v in x]


def is_terminal(res):
    flag = False
    try:
        if res.terminated is True or res.terminated == 1:
            flag = True
    except Exception:
        pass
    try:
        if res.truncated is True or res.truncated == 1:
            flag = True
    except Exception:
        pass
    return flag


def steps_of(res, default):
    try:
        return int(res.steps_executed)
    except Exception:
        return default


def note_result(res, default_steps):
    S["tick"] += steps_of(res, default_steps)
    if is_terminal(res):
        S["terminal"] = True
        log("TERMINAL flag seen at tick", S["tick"])


# ----------------------------------------------------------------------------- state

state0 = get_robot_state()
BASE = state0.base_frame
try:
    S["emb"] = state0.embodiment
except Exception:
    S["emb"] = None
Q_DOWN = tuple(float(v) for v in state0.end_effector_poses["primary"].quaternion_wxyz)
P_START = tuple(float(v) for v in state0.end_effector_poses["primary"].position)
J_HOME = [float(v) for v in state0.joint_positions["primary"]]
FINGER_AXIS = qrot(Q_DOWN, (0.0, 1.0, 0.0))
ALPHA0 = math.atan2(FINGER_AXIS[1], FINGER_AXIS[0])
log("base", BASE, "emb", S["emb"], "p_start", [round(v, 3) for v in P_START], "alpha0", round(ALPHA0, 3))

language = ""
try:
    language = str(get_task_context().language)
except Exception as exc:
    log("no task context", exc)
report["language"] = language
log("language:", language)

COLOR_WORDS = ["red", "green", "blue", "yellow", "orange", "purple", "violet", "pink", "magenta",
               "cyan", "brown", "black", "gray", "grey", "white"]


def parse_targets(text):
    words = text.lower().replace(",", " ").replace(".", " ").replace(";", " ").split()
    found = []
    for i in range(len(words) - 2):
        if words[i] == "hiding" and words[i + 1] == "the":
            found.append(words[i + 2])
    if not found:
        for i in range(len(words) - 1):
            if words[i] in COLOR_WORDS and words[i + 1] in ("cube", "block", "cubes", "blocks"):
                found.append(words[i])
    return found


def parse_button_count(text):
    t = text.lower()
    if "both buttons" in t or "two buttons" in t:
        return 2
    if "three buttons" in t:
        return 3
    if "buttons" in t:
        return 2
    if "button" in t:
        return 1
    return 0


TARGETS = parse_targets(language)
N_BUTTONS = parse_button_count(language)
report["targets"] = TARGETS
report["n_buttons"] = N_BUTTONS
log("targets", TARGETS, "buttons wanted", N_BUTTONS)

try:
    meta = cam_robomme.get_controller_metadata()
    mtext = str(meta)
    if "joint_position" not in mtext:
        for cand in ("joint_positions", "absolute_joint_position", "joint_pos"):
            if cand in mtext:
                S["arm_mode"] = cand
                break
except Exception as exc:
    log("controller meta failed", exc)

# ----------------------------------------------------------------------------- colour helpers

HUE_BINS = [("red", 0, 15), ("orange", 15, 40), ("yellow", 40, 75), ("green", 75, 160), ("cyan", 160, 200),
            ("blue", 200, 255), ("purple", 255, 290), ("magenta", 290, 340), ("red", 340, 361)]
COLOR_ALIAS = {"violet": ["purple"], "pink": ["magenta", "red"], "grey": ["gray"]}


def color_classes(color):
    return COLOR_ALIAS.get(color, [color])


def classify_px(r, g, b, scale):
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx < 0.16 * scale:
        return "black"
    sat = (mx - mn) / float(mx)
    if sat >= 0.42 and mx >= 0.22 * scale:
        d = float(mx - mn)
        if mx == r:
            h = 60.0 * (((g - b) / d) % 6.0)
        elif mx == g:
            h = 60.0 * ((b - r) / d + 2.0)
        else:
            h = 60.0 * ((r - g) / d + 4.0)
        for name, lo, hi in HUE_BINS:
            if lo <= h < hi:
                return name
        return None
    if sat < 0.18:
        if mn >= 0.68 * scale:
            return "white"
        if mx < 0.3 * scale:
            return "black"
        return "gray"
    return None


CANON_HUE = {"red": 0.0, "orange": 32.0, "yellow": 58.0, "green": 120.0, "cyan": 180.0, "blue": 235.0,
             "purple": 280.0, "violet": 280.0, "magenta": 305.0, "pink": 330.0, "brown": 25.0}


def hsv_of(rgbs):
    """HSV (deg, 0..1, 0..1) of the per-channel median colour of a pixel list (0..255)."""
    if not rgbs:
        return None
    r = quantile([c[0] for c in rgbs], 0.5) / 255.0
    g = quantile([c[1] for c in rgbs], 0.5) / 255.0
    b = quantile([c[2] for c in rgbs], 0.5) / 255.0
    mx = max(r, g, b)
    mn = min(r, g, b)
    d = mx - mn
    h = 0.0
    if d > 1e-6:
        if mx == r:
            h = 60.0 * (((g - b) / d) % 6.0)
        elif mx == g:
            h = 60.0 * ((b - r) / d + 2.0)
        else:
            h = 60.0 * ((r - g) / d + 4.0)
    sat = d / mx if mx > 1e-6 else 0.0
    return (h, sat, mx)


def color_distance(color, hsv):
    """0 = perfect match; ~1 = clearly another colour."""
    if hsv is None:
        return 9.0
    h, sat, val = hsv
    if color in ("black",):
        return val + 0.3 * sat
    if color in ("white",):
        return (1.0 - val) + sat
    if color in ("gray", "grey", "silver"):
        return abs(val - 0.55) + sat
    if color in CANON_HUE:
        dh = abs(h - CANON_HUE[color]) % 360.0
        if dh > 180.0:
            dh = 360.0 - dh
        pen = 0.0
        if sat < 0.35:
            pen += (0.35 - sat) * 3.0
        if val < 0.2:
            pen += (0.2 - val) * 3.0
        if color == "brown" and val > 0.7:
            pen += val - 0.7
        if color == "orange" or color == "brown":
            pass
        return dh / 90.0 + pen
    return 9.0


# ----------------------------------------------------------------------------- low level motion


def cur_joints():
    st = get_robot_state()
    return [float(v) for v in st.joint_positions["primary"]]


def ee_pos():
    st = get_robot_state()
    return tuple(float(v) for v in st.end_effector_poses["primary"].position)


def make_action(target, grip, variant):
    mode = S["arm_mode"]
    emb = S["emb"]
    if variant == 1:
        cmd = ArmCommand(mode, list(target), gripper_position=grip, embodiment=emb)
        return RobotAction(arms={"primary": cmd})
    if variant == 0:
        cmd = ArmCommand(mode, list(target), gripper_position=grip, embodiment=emb)
        return RobotAction(arms={"primary": cmd}, embodiment=emb)
    if variant == 2:
        cmd = ArmCommand(mode, list(target), gripper_position=grip)
        return RobotAction(arms={"primary": cmd}, embodiment=emb)
    if variant == 3:
        cmd = ArmCommand(mode, list(target), gripper_position=grip)
        return RobotAction(arms={"primary": cmd})
    cmd = ArmCommand(mode, list(target), grip)
    return RobotAction({"primary": cmd})


def step_ok(res):
    try:
        err = res.error
        if err is not None and str(err) not in ("", "None"):
            return False
    except Exception:
        pass
    try:
        if res.ok is False:
            return False
    except Exception:
        pass
    return True


def after_tick():
    if S["track_on"] and not S["terminal"]:
        try:
            track_tick()
        except Exception as exc:
            S["track_err"] = S.get("track_err", 0) + 1
            if S["track_err"] <= 5:
                log("track_tick raised", str(exc)[:300])


def tick_once(target, grip):
    if S["terminal"]:
        return False
    S["last_target"] = list(target)
    S["grip_cmd"] = grip
    if S["mode"] != "mtj":
        variants = [S["variant"]] if S["variant"] is not None else [1, 0, 2, 3, 4]
        for variant in variants:
            try:
                res = step(make_action(target, grip, variant))
            except Exception as exc:
                if S["variant"] is None:
                    log("step variant", variant, "raised", str(exc)[:200])
                    continue
                log("step raised", str(exc)[:200])
                S["raises"] = S.get("raises", 0) + 1
                if "terminat" in str(exc).lower() or "done" in str(exc).lower() or S["raises"] >= 3:
                    S["terminal"] = True
                return False
            if step_ok(res) or S["variant"] is not None:
                S["raises"] = 0
                if S["variant"] is None:
                    log("step variant", variant, "accepted")
                S["variant"] = variant
                S["mode"] = "step"
                note_result(res, 1)
                after_tick()
                return True
            try:
                log("step variant", variant, "error", str(res.error)[:200])
            except Exception:
                log("step variant", variant, "not ok")
        if S["variant"] is None:
            log("all step variants failed; using move_to_joints servo")
            S["mode"] = "mtj"
    try:
        res = move_to_joints(list(target), tolerance=0.0005, max_steps=1)
        note_result(res, 1)
        after_tick()
    except Exception as exc:
        log("move_to_joints raised", str(exc)[:200])
        return False
    return True


def settle(goal, grip, ticks=12, tol=0.012):
    for k in range(ticks):
        if S["terminal"]:
            return
        q = cur_joints()
        if max(abs(q[i] - goal[i]) for i in range(len(goal))) < tol:
            return
        tick_once(goal, grip)


def hold(ticks, grip):
    goal = S.get("last_target") or cur_joints()
    for k in range(ticks):
        if S["terminal"]:
            return
        target = list(goal)
        if S["mode"] == "mtj":
            S["dither"] = -S["dither"]
            target[6] = target[6] + 0.003 * S["dither"]
        before = S["tick"]
        tick_once(target, grip)
        if S["tick"] == before:
            S["tick"] += 1


def ik(pos, quat, seed):
    try:
        res = solve_ik(Pose(tuple(pos), tuple(quat), BASE), seed_joints=seed)
    except Exception as exc:
        log("solve_ik raised", str(exc)[:200])
        return None
    try:
        if not res.ok:
            return None
        return [float(v) for v in res.joint_positions]
    except Exception:
        return None


def move_cart(target, quat, grip, lin_step=0.02, speed=0.010, settle_ticks=10):
    """Straight-line Cartesian move: IK every lin_step metres, <= speed metres per tick."""
    if S["terminal"]:
        return False
    start = ee_pos()
    length = math.sqrt(sum((target[i] - start[i]) ** 2 for i in range(3)))
    nseg = max(1, int(math.ceil(length / lin_step)))
    seed = cur_joints()
    waypoints = []
    for s in range(1, nseg + 1):
        f = s / float(nseg)
        p = [start[i] + (target[i] - start[i]) * f for i in range(3)]
        sol = ik(p, quat, seed)
        if sol is None:
            continue
        waypoints.append(sol)
        seed = sol
    if not waypoints:
        log("move_cart: IK failed everywhere for", target)
        return False
    last_ok = ik(target, quat, seed)
    if last_ok is None:
        log("move_cart: final IK failed for", target, "using last waypoint")
    per_seg_ticks = max(1, int(math.ceil((length / nseg) / speed)))
    cur = cur_joints()
    for goal in waypoints:
        delta = max(abs(goal[i] - cur[i]) for i in range(len(goal)))
        n = max(per_seg_ticks, int(math.ceil(delta / 0.035)))
        for k in range(1, n + 1):
            if S["terminal"]:
                return False
            tick_once([cur[i] + (goal[i] - cur[i]) * k / n for i in range(len(goal))], grip)
        cur = list(goal)
    settle(waypoints[-1], grip, ticks=settle_ticks)
    return last_ok is not None


def move_joints_ticks(goal, grip, max_dq=0.03):
    cur = cur_joints()
    delta = max(abs(goal[i] - cur[i]) for i in range(len(goal)))
    n = max(1, int(math.ceil(delta / max_dq)))
    for k in range(1, n + 1):
        if S["terminal"]:
            return
        tick_once([cur[i] + (goal[i] - cur[i]) * k / n for i in range(len(goal))], grip)
    settle(goal, grip, ticks=8)


def gripper_ticks(grip, ticks):
    """Command the gripper through per-tick steps (keeps the tracker running)."""
    goal = S.get("last_target") or cur_joints()
    for k in range(ticks):
        if S["terminal"]:
            return
        tick_once(list(goal), grip)
    S["grip"] = grip


def do_close():
    gripper_ticks(0.0, 16)


def do_open():
    gripper_ticks(1.0, 14)


# ----------------------------------------------------------------------------- perception (SAM, used only at tick 0)


def seg_list(found):
    try:
        if not found.ok:
            return []
    except Exception:
        pass
    try:
        return list(found.segmentations)
    except Exception:
        pass
    try:
        return list(found.masks)
    except Exception:
        return []


def cand_score(cand):
    try:
        return float(cand.score)
    except Exception:
        return 0.0


def cloud_xy(cand, cam):
    try:
        pc = mask_to_point_cloud(cand, cam, target_frame=BASE)
        pts = pc.points
        n = len(pts)
    except Exception as exc:
        log("mask_to_point_cloud raised", str(exc)[:160])
        return None
    if n < 4:
        return None
    stride = max(1, n // 800)
    xs = []
    ys = []
    zs = []
    for i in range(0, n, stride):
        p = pts[i]
        xs.append(float(p[0]))
        ys.append(float(p[1]))
        zs.append(float(p[2]))
    return (quantile(xs, 0.5), quantile(ys, 0.5), quantile(zs, 0.95), len(xs))


def segment(cam, prompt):
    try:
        return seg_list(segment_text(cam, prompt))
    except Exception as exc:
        log("segment_text raised", prompt, str(exc)[:160])
        return []


# ----------------------------------------------------------------------------- depth camera model

CAM = {"ok": False}


def read_front():
    obs = get_observation(["front"])
    return obs.cameras["front"]


def setup_camera(camobs):
    K = as_list(camobs.intrinsics)
    pose = camobs.camera_pose
    pos = [float(v) for v in as_list(pose.position)]
    quat = [float(v) for v in as_list(pose.quaternion_wxyz)]
    CAM["fx"] = float(K[0][0])
    CAM["fy"] = float(K[1][1])
    CAM["cx"] = float(K[0][2])
    CAM["cy"] = float(K[1][2])
    CAM["t"] = pos
    CAM["R"] = quat_to_mat(quat)
    try:
        CAM["frame"] = str(pose.frame)
    except Exception:
        CAM["frame"] = "?"
    CAM["ok"] = True
    log("camera fx", CAM["fx"], "cx", CAM["cx"], "cy", CAM["cy"], "t", [round(v, 3) for v in pos], "frame", CAM["frame"])


def ray(u, v):
    a = (u - CAM["cx"]) / CAM["fx"]
    b = (v - CAM["cy"]) / CAM["fy"]
    R = CAM["R"]
    return (R[0][0] * a + R[0][1] * b + R[0][2],
            R[1][0] * a + R[1][1] * b + R[1][2],
            R[2][0] * a + R[2][1] * b + R[2][2])


def build_rays(h, w, stride):
    rays = []
    for v in range(0, h, stride):
        for u in range(0, w, stride):
            d = ray(u, v)
            rays.append((v, u, d[0], d[1], d[2]))
    return rays


def project(depth_rows, rays, zlo, zhi, dmax=1.5):
    """World points (x, y, z, v, u) for ray samples whose depth lands in [zlo, zhi]."""
    tx = CAM["t"][0]
    ty = CAM["t"][1]
    tz = CAM["t"][2]
    out = []
    for r in rays:
        d = depth_rows[r[0]][r[1]]
        if d <= 0.0 or d > dmax:
            continue
        z = tz + d * r[4]
        if z < zlo or z > zhi:
            continue
        out.append((tx + d * r[2], ty + d * r[3], z, r[0], r[1]))
    return out


def grid_clusters(points, cell=0.006, min_n=4):
    """Connected components of points on an xy grid (8-connectivity)."""
    cells = {}
    for i in range(len(points)):
        p = points[i]
        key = (int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell)))
        if key in cells:
            cells[key].append(i)
        else:
            cells[key] = [i]
    seen = set()
    clusters = []
    for key in cells:
        if key in seen:
            continue
        stack = [key]
        seen.add(key)
        members = []
        while stack:
            k = stack.pop()
            members.extend(cells[k])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nk = (k[0] + dx, k[1] + dy)
                    if nk in cells and nk not in seen:
                        seen.add(nk)
                        stack.append(nk)
        if len(members) >= min_n:
            clusters.append([points[i] for i in members])
    return clusters


def summarize(cluster):
    zs = [p[2] for p in cluster]
    ztop = quantile(zs, 0.95)
    top = [p for p in cluster if p[2] > ztop - 0.008]
    if len(top) < 3:
        top = cluster
    cx = sum(p[0] for p in top) / len(top)
    cy = sum(p[1] for p in top) / len(top)
    spread = quantile([dist2(p, (cx, cy)) for p in cluster], 0.9)
    return {"xy": (cx, cy), "ztop": ztop, "n": len(cluster), "spread": spread, "top": top}


# ----------------------------------------------------------------------------- tracker

TR = {"tracks": [], "min_pts": 12, "top_band": 0.02, "crowd_k": 1.45, "alpha_min": 0.1, "max_coast": 30,
      "crowd_on": 1.1, "crowd_off": 1.3, "post_ticks": 8, "swap_ratio": 0.75, "lo": None, "hi": None, "radius": 0.04, "H": None, "landed": False, "moving_seen": False,
      "still": 0, "last_motion_tick": None, "first_motion_tick": None, "rays": None, "samples": 0,
      "maxdisp_hist": []}


def arm_exclusion():
    """xy disc around the tool when the fingertips are low enough to enter the container band.
    (The tool reference sits at the fingertips; every other arm link is above it, hence above the band.)"""
    try:
        p = ee_pos()
    except Exception:
        return None
    if TR["hi"] is not None and p[2] < TR["hi"] + 0.02:
        return (p[0], p[1], 0.065)
    return None


def band_points(depth_rows, exclude=True):
    pts = project(depth_rows, TR["rays"], TR["lo"], TR["hi"])
    ex = arm_exclusion() if exclude else None
    if ex is not None:
        pts = [p for p in pts if math.hypot(p[0] - ex[0], p[1] - ex[1]) > ex[2]]
    return pts


def mean_shift(pts, tracks, radius, iters=3):
    return mean_shift_from(pts, [(t["pos"][0] + t["vel"][0], t["pos"][1] + t["vel"][1]) for t in tracks], radius, iters)


def mean_shift_from(pts, centers, radius, iters=3):
    groups = None
    r2 = radius * radius
    for it in range(iters):
        groups = [[] for c in centers]
        for p in pts:
            best = -1
            bd = r2
            for i in range(len(centers)):
                dx = p[0] - centers[i][0]
                dy = p[1] - centers[i][1]
                dd = dx * dx + dy * dy
                if dd < bd:
                    bd = dd
                    best = i
            if best >= 0:
                groups[best].append(p)
        new_centers = []
        for i in range(len(centers)):
            g = groups[i]
            if len(g) >= TR["min_pts"]:
                new_centers.append((sum(p[0] for p in g) / len(g), sum(p[1] for p in g) / len(g)))
            else:
                new_centers.append(centers[i])
        centers = new_centers
    return centers, groups


def rot(v, ang):
    c = math.cos(ang)
    s = math.sin(ang)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1])


def predict(t):
    """Constant speed, constant turn-rate prediction (swaps follow arcs)."""
    if t.get("coast"):
        v = rot(t["vel"], t.get("omega", 0.0))
    else:
        v = t["vel"]
    return (t["pos"][0] + v[0], t["pos"][1] + v[1]), v


def track_tick():
    cam = read_front()
    depth = as_list(cam.depth_m)
    pts = band_points(depth)
    TR["samples"] += 1
    tracks = TR["tracks"]
    preds = []
    pvels = []
    for t in tracks:
        pp, pv = predict(t)
        preds.append(pp)
        pvels.append(pv)
    for i in range(len(tracks)):
        tracks[i]["pred"] = preds[i]
    centers, groups = mean_shift_from(pts, preds, TR["radius"])
    maxdisp = 0.0
    nseen = 0
    width = TR.get("width")
    for i in range(len(tracks)):
        t = tracks[i]
        g = groups[i]
        old = t["pos"]
        crowd = min([dist2(preds[i], preds[j]) for j in range(len(tracks)) if j != i] or [1.0])
        crowded = width is not None and TR.get("calibrated") and crowd < TR["crowd_k"] * width
        if crowded and t.get("coast") and t.get("coast_n", 0) >= TR["max_coast"]:
            crowded = False
        if len(g) >= TR["min_pts"]:
            nseen += 1
            meas = centers[i]
            if crowded:
                alpha = max(TR["alpha_min"], (crowd - 0.6 * width) / ((TR["crowd_k"] - 0.6) * width))
                alpha = min(1.0, alpha)
                TR["crowded_updates"] = TR.get("crowded_updates", 0) + 1
                if not t.get("coast"):
                    t["coast"] = True
                    t["coast_n"] = 0
                    hs = t.get("hist", [])
                    if len(hs) >= 7:
                        v_long = ((hs[-1][0] - hs[-7][0]) / 6.0, (hs[-1][1] - hs[-7][1]) / 6.0)
                        a1 = math.atan2(hs[-1][1] - hs[-4][1], hs[-1][0] - hs[-4][0])
                        a0 = math.atan2(hs[-4][1] - hs[-7][1], hs[-4][0] - hs[-7][0])
                        dang = a1 - a0
                        while dang > math.pi:
                            dang -= 2 * math.pi
                        while dang < -math.pi:
                            dang += 2 * math.pi
                        if math.hypot(v_long[0], v_long[1]) > 0.0008:
                            om = max(-0.3, min(0.3, dang / 3.0))
                            # velocity at the newest sample: rotate the mid-window mean by half a window of turn
                            pvels[i] = rot(v_long, om * 3.0)
                            preds[i] = (old[0] + pvels[i][0], old[1] + pvels[i][1])
                            t["omega"] = om
                        else:
                            t["omega"] = 0.0
                t["coast_n"] = t.get("coast_n", 0) + 1
                new = (preds[i][0] + alpha * (meas[0] - preds[i][0]), preds[i][1] + alpha * (meas[1] - preds[i][1]))
                # keep the pre-crowding speed and turn rate while overlapped
                t["vel"] = (pvels[i][0] * 0.985, pvels[i][1] * 0.985)
                t["omega"] = t.get("omega", 0.0) * 0.97
            else:
                new = meas
                d = (new[0] - old[0], new[1] - old[1])
                nv = (0.6 * d[0] + 0.4 * t["vel"][0], 0.6 * d[1] + 0.4 * t["vel"][1])
                sp_old = math.hypot(t["vel"][0], t["vel"][1])
                sp_new = math.hypot(nv[0], nv[1])
                if sp_old > 0.0008 and sp_new > 0.0008:
                    dang = math.atan2(nv[1], nv[0]) - math.atan2(t["vel"][1], t["vel"][0])
                    while dang > math.pi:
                        dang -= 2 * math.pi
                    while dang < -math.pi:
                        dang += 2 * math.pi
                    t["omega"] = 0.7 * t.get("omega", 0.0) + 0.3 * max(-0.3, min(0.3, dang))
                else:
                    t["omega"] = 0.0
                t["vel"] = nv
                if t.get("coast") and crowd >= TR["crowd_k"] * (width or 0.0):
                    t["coast_n"] = 0
                t["coast"] = False
            dd = (new[0] - old[0], new[1] - old[1])
            t["pos"] = new
            if not t.get("coast"):
                hs = t.get("hist", [])
                hs.append(new)
                t["hist"] = hs[-10:]
            else:
                t["hist"] = []
            t["npts"] = len(g)
            t["miss"] = 0
            t["seen"] = t.get("seen", 0) + 1
            if t["seen"] > 2:
                maxdisp = max(maxdisp, math.hypot(dd[0], dd[1]))
        else:
            t["miss"] = t.get("miss", 0) + 1
            t["pos"] = preds[i]
            t["vel"] = (pvels[i][0] * 0.9, pvels[i][1] * 0.9)
            t["max_miss"] = max(t.get("max_miss", 0), t["miss"])
    # container top height and band once they have landed
    if not TR["landed"] and nseen >= max(1, int(0.75 * len(tracks))) and len(pts) > 30:
        zs = [p[2] for p in pts]
        TR["H"] = quantile(zs, 0.97)
        TR["hi"] = TR["H"] + 0.02
        TR["landed"] = True
        TR["land_tick"] = S["tick"]
        log("containers landed at tick", S["tick"], "H", round(TR["H"], 4), "band", round(TR["lo"], 4), round(TR["hi"], 4),
            "seen", nseen, "of", len(tracks))
    if TR["landed"] and not TR.get("calibrated") and S["tick"] >= TR["land_tick"] + 6:
        TR["calibrated"] = True
        zs = [p[2] for p in pts]
        if len(zs) > 30:
            TR["H"] = quantile(zs, 0.97)
            TR["hi"] = TR["H"] + 0.02
        spreads = []
        for i in range(len(tracks)):
            g = groups[i]
            if len(g) >= TR["min_pts"]:
                c = tracks[i]["pos"]
                spreads.append(quantile([dist2(p, c) for p in g], 0.9))
        if spreads:
            sp = quantile(spreads, 0.5)
            TR["radius"] = min(0.07, max(0.03, 1.2 * sp))
            TR["spread"] = sp
            # q90 radius of a square footprint is ~0.65 of its side
            TR["width"] = sp / 0.65
        if TR["top_band"] is not None:
            TR["lo"] = max(TR["lo"], TR["H"] - TR["top_band"])
        log("tracker calibrated at tick", S["tick"], "H", round(TR["H"], 4), "spread", TR.get("spread"), "width", TR.get("width"),
            "radius", round(TR["radius"], 4), "band", round(TR["lo"], 4), round(TR["hi"], 4))
    if TR["landed"]:
        TR["maxdisp_hist"].append(round(maxdisp, 4))
        if maxdisp > 0.0015:
            TR["still"] = 0
            TR["last_motion_tick"] = S["tick"]
            if not TR["moving_seen"]:
                TR["moving_seen"] = True
                TR["first_motion_tick"] = S["tick"]
                log("container motion started at tick", S["tick"])
        else:
            TR["still"] += 1
    if TR.get("calibrated"):
        for t in tracks:
            ha = t.get("hall")
            if ha is None:
                ha = {}
                t["hall"] = ha
            ha[S["tick"]] = t["pos"]
        pair_events(tracks)
    # minimum pairwise distance between tracks (identity-risk diagnostic)
    md = None
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            d = dist2(tracks[i]["pos"], tracks[j]["pos"])
            if md is None or d < md:
                md = d
    if md is not None:
        TR["min_gap"] = md if TR.get("min_gap") is None else min(TR["min_gap"], md)
    if TR["samples"] % 5 == 1:
        print("TK", S["tick"], len(pts), round(maxdisp, 4), " ".join(
            str(round(t["pos"][0], 3)) + "," + str(round(t["pos"][1], 3)) + ":" + str(t.get("npts", 0) if t.get("miss", 0) == 0 else -t.get("miss", 0))
            for t in tracks))


def pos_at(t, tick):
    ha = t.get("hall") or {}
    for dt in range(0, 4):
        if (tick - dt) in ha:
            return ha[tick - dt]
        if (tick + dt) in ha:
            return ha[tick + dt]
    return None


def extrap3(p1, p4, p7, steps):
    """Constant speed / turn-rate extrapolation from three samples 3 ticks apart (p1 newest)."""
    if p1 is None or p4 is None or p7 is None:
        return None, 0.0
    v = ((p1[0] - p7[0]) / 6.0, (p1[1] - p7[1]) / 6.0)
    sp = math.hypot(v[0], v[1])
    om = 0.0
    if math.hypot(p1[0] - p4[0], p1[1] - p4[1]) > 0.002 and math.hypot(p4[0] - p7[0], p4[1] - p7[1]) > 0.002:
        dang = math.atan2(p1[1] - p4[1], p1[0] - p4[0]) - math.atan2(p4[1] - p7[1], p4[0] - p7[0])
        while dang > math.pi:
            dang -= 2 * math.pi
        while dang < -math.pi:
            dang += 2 * math.pi
        om = max(-0.3, min(0.3, dang / 3.0))
    v = rot(v, om * 3.0)
    p = p1
    for k in range(steps):
        p = (p[0] + v[0], p[1] + v[1])
        v = rot(v, om)
    return p, sp


def pair_events(tracks):
    width = TR.get("width") or 0.05
    on = TR["crowd_on"] * width
    off = TR["crowd_off"] * width
    tick = S["tick"]
    ev = TR.setdefault("events", {})
    n = len(tracks)
    for i in range(n):
        for j in range(i + 1, n):
            key = str(i) + "-" + str(j)
            d = dist2(tracks[i]["pos"], tracks[j]["pos"])
            e = ev.get(key)
            if e is None or e.get("done"):
                if d < on:
                    ev[key] = {"i": i, "j": j, "start": tick, "end": None, "sep": 0, "dmin": d}
                continue
            e["dmin"] = min(e["dmin"], d)
            if e["end"] is None:
                if d > off:
                    e["sep"] += 1
                    if e["sep"] >= 3:
                        e["end"] = tick
                else:
                    e["sep"] = 0
            elif tick >= e["end"] + TR["post_ticks"]:
                resolve_event(tracks, e)
                e["done"] = True


def resolve_event(tracks, e):
    """Momentum test across an overlap: forward from before it, backward from after it."""
    i = e["i"]
    j = e["j"]
    t0 = e["start"] - 1
    t1 = e["end"] + 1
    ti = tracks[i]
    tj = tracks[j]
    fi, si = extrap3(pos_at(ti, t0), pos_at(ti, t0 - 3), pos_at(ti, t0 - 6), t1 - t0)
    fj, sj = extrap3(pos_at(tj, t0), pos_at(tj, t0 - 3), pos_at(tj, t0 - 6), t1 - t0)
    bi, ui = extrap3(pos_at(ti, t1), pos_at(ti, t1 + 3), pos_at(ti, t1 + 6), t1 - t0)
    bj, uj = extrap3(pos_at(tj, t1), pos_at(tj, t1 + 3), pos_at(tj, t1 + 6), t1 - t0)
    ai1 = pos_at(ti, t1)
    aj1 = pos_at(tj, t1)
    ai0 = pos_at(ti, t0)
    aj0 = pos_at(tj, t0)
    rec = {"i": i, "j": j, "start": e["start"], "end": e["end"], "dmin": round(e["dmin"], 4)}
    keep = 0.0
    swap = 0.0
    terms = 0
    if fi is not None and fj is not None and ai1 is not None and aj1 is not None and max(si, sj) >= 0.0008:
        keep += dist2(fi, ai1) + dist2(fj, aj1)
        swap += dist2(fi, aj1) + dist2(fj, ai1)
        terms += 1
    if bi is not None and bj is not None and ai0 is not None and aj0 is not None and max(ui, uj) >= 0.0008:
        keep += dist2(bi, ai0) + dist2(bj, aj0)
        swap += dist2(bi, aj0) + dist2(bj, ai0)
        terms += 1
    if terms == 0:
        rec["decision"] = "skip"
    else:
        rec["keep"] = round(keep, 4)
        rec["swap"] = round(swap, 4)
        rec["terms"] = terms
        if swap < TR["swap_ratio"] * keep:
            li = ti["label"]
            ti["label"] = tj["label"]
            tj["label"] = li
            rec["decision"] = "swap"
        else:
            rec["decision"] = "keep"
    TR.setdefault("resolved", []).append(rec)
    if rec["decision"] != "skip" or e["dmin"] < 0.7 * (TR.get("width") or 0.05):
        log("pair event", rec)


def refresh_tracks(iters=4):
    """Static re-estimate of every track from one fresh depth frame (no velocity)."""
    cam = read_front()
    depth = as_list(cam.depth_m)
    pts = band_points(depth)
    for t in TR["tracks"]:
        t["vel"] = (0.0, 0.0)
    centers, groups = mean_shift(pts, TR["tracks"], TR["radius"], iters=iters)
    for i in range(len(TR["tracks"])):
        if len(groups[i]) >= TR["min_pts"]:
            TR["tracks"][i]["pos"] = centers[i]
            TR["tracks"][i]["npts"] = len(groups[i])
    return pts, groups


# ----------------------------------------------------------------------------- grasp geometry


def rect_angle(xy_points):
    """Edge direction (radians, in [0, pi/2)) of the min-area bounding rectangle."""
    if len(xy_points) < 5:
        return None
    cx = sum(p[0] for p in xy_points) / len(xy_points)
    cy = sum(p[1] for p in xy_points) / len(xy_points)
    pts = [(p[0] - cx, p[1] - cy) for p in xy_points]
    best = None
    for deg in range(0, 90, 3):
        t = math.radians(deg)
        c = math.cos(t)
        s = math.sin(t)
        us = [p[0] * c + p[1] * s for p in pts]
        vs = [-p[0] * s + p[1] * c for p in pts]
        area = (max(us) - min(us)) * (max(vs) - min(vs))
        if best is None or area < best[0]:
            best = (area, deg)
    center = best[1]
    for deg10 in range(center * 10 - 25, center * 10 + 26, 5):
        t = math.radians(deg10 / 10.0)
        c = math.cos(t)
        s = math.sin(t)
        us = [p[0] * c + p[1] * s for p in pts]
        vs = [-p[0] * s + p[1] * c for p in pts]
        area = (max(us) - min(us)) * (max(vs) - min(vs))
        if area < best[0]:
            best = (area, deg10 / 10.0)
    ang = math.radians(best[1])
    while ang < 0:
        ang += math.pi / 2
    while ang >= math.pi / 2:
        ang -= math.pi / 2
    return ang


def wrap_half_pi(theta):
    """Wrap a yaw offset into [-pi/2, pi/2) (a parallel jaw is symmetric under pi)."""
    while theta >= math.pi / 2:
        theta -= math.pi
    while theta < -math.pi / 2:
        theta += math.pi
    return theta


def quat_for_axis(axis_angle):
    """Tool orientation whose finger axis points along world yaw axis_angle."""
    theta = wrap_half_pi(axis_angle - ALPHA0)
    return qmul(qyaw(theta), Q_DOWN)


def segment_clearance(center, axis_angle, half_len, others):
    ax = math.cos(axis_angle)
    ay = math.sin(axis_angle)
    best = None
    for o in others:
        dx = o[0] - center[0]
        dy = o[1] - center[1]
        s = dx * ax + dy * ay
        if s > half_len:
            s = half_len
        if s < -half_len:
            s = -half_len
        d = math.hypot(dx - s * ax, dy - s * ay)
        if best is None or d < best:
            best = d
    return best if best is not None else 1.0


def choose_grasp_axis(center, edge_angle, others):
    """Of the two box-aligned finger axes, pick the one whose open fingers clear neighbours best."""
    cands = []
    base = edge_angle if edge_angle is not None else ALPHA0
    for k in range(2):
        a = base + k * math.pi / 2
        clr = segment_clearance(center, a, 0.045, others)
        turn = abs(wrap_half_pi(a - ALPHA0))
        cands.append((clr, -turn, a))
    cands = sorted(cands, reverse=True)
    if abs(cands[0][0] - cands[1][0]) < 0.004:
        cands = sorted(cands, key=lambda c: -c[1])
    return cands[0][2], cands[0][0]


def choose_press_axis(center, others):
    """Yaw for pressing: keep the long hand body (along the finger axis) away from containers."""
    best = None
    for deg in range(0, 180, 15):
        a = math.radians(deg)
        clr = segment_clearance(center, a, 0.11, others)
        turn = abs(wrap_half_pi(a - ALPHA0))
        key = (round(clr, 3), -turn)
        if best is None or key > best[0]:
            best = (key, a)
    return best[1], best[0][0]


# ----------------------------------------------------------------------------- program


def scene_tick0():
    camobs = read_front()
    setup_camera(camobs)
    depth = as_list(camobs.depth_m)
    rgb = as_list(camobs.rgb)
    h = len(depth)
    w = len(depth[0])
    scale = 255.0
    S["img"] = (h, w)
    coarse = build_rays(h, w, 2)
    allpts = project(depth, coarse, -1.0, 1.0, dmax=1.2)
    zs = sorted(p[2] for p in allpts)
    zmed = quantile(zs, 0.5)
    near = [z for z in zs if abs(z - zmed) < 0.02]
    table_z = quantile(near, 0.5)
    log("table z (depth)", round(table_z, 4), "from", len(near), "of", len(allpts))
    fine = build_rays(h, w, 1)
    objs = project(depth, fine, table_z + 0.008, table_z + 0.15, dmax=1.2)
    clusters = grid_clusters(objs, cell=0.006, min_n=8)
    # stitch fragments of one object (top face vs side face) whose centres nearly coincide
    merged = True
    while merged:
        merged = False
        sums = [summarize(cl) for cl in clusters]
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if dist2(sums[i]["xy"], sums[j]["xy"]) < 0.022:
                    clusters[i] = clusters[i] + clusters[j]
                    clusters.pop(j)
                    merged = True
                    break
            if merged:
                break
    objects = []
    sizes = sorted(len(cl) for cl in clusters)
    n_min = max(20, int(0.2 * quantile(sizes, 0.5))) if sizes else 20
    for cl in clusters:
        sm = summarize(cl)
        rel = sm["ztop"] - table_z
        sm["hsv"] = hsv_of([rgb[p[3]][p[4]] for p in sm["top"]])
        sm["rel"] = rel
        ok = sm["spread"] < 0.055 and 0.012 < rel < 0.07 and sm["n"] >= n_min
        hsv = sm["hsv"]
        log("obj", (round(sm["xy"][0], 3), round(sm["xy"][1], 3)), "rel", round(rel, 3), "n", sm["n"],
            "spread", round(sm["spread"], 3), "hsv", (round(hsv[0]), round(hsv[1], 2), round(hsv[2], 2)) if hsv else None, "ok", ok)
        if ok:
            objects.append(sm)
    return table_z, objects, depth


def find_buttons(objects, n_wanted):
    """Buttons are the tick-0 objects SAM scores highest for a button prompt."""
    votes = {}
    for i in range(len(objects)):
        votes[i] = 0.0
    for prompt in ("button", "push button", "round button"):
        cands = segment("front", prompt)
        for cand in cands[:8]:
            c = cloud_xy(cand, "front")
            if c is None:
                continue
            bi = None
            bd = 0.03
            for i in range(len(objects)):
                d = dist2(objects[i]["xy"], (c[0], c[1]))
                if d < bd:
                    bd = d
                    bi = i
            log("button cand", prompt, round(cand_score(cand), 3), (round(c[0], 3), round(c[1], 3)), "-> obj", bi)
            if bi is not None:
                votes[bi] = max(votes.get(bi, 0.0), cand_score(cand))
        if len([i for i in votes if votes[i] > 0.0]) >= n_wanted + 1:
            break
    med_spread = quantile([o["spread"] for o in objects], 0.5) if objects else 0.0
    for i in votes:
        hsv = objects[i].get("hsv")
        if hsv is not None:
            votes[i] = votes[i] + (0.05 if hsv[1] < 0.25 else -0.1)
        if objects[i]["spread"] > 1.4 * med_spread:
            votes[i] = votes[i] + 0.2
    ranked = sorted(votes.keys(), key=lambda i: -votes[i])
    log("button votes", {i: round(votes[i], 3) for i in votes})
    return ranked[:n_wanted], votes


def sam_colour_vote(objects, cube_idx, color):
    for prompt in (color + " cube", color + " block"):
        cands = segment("front", prompt)
        for cand in cands[:3]:
            c = cloud_xy(cand, "front")
            if c is None:
                continue
            bi = None
            bd = 0.03
            for i in cube_idx:
                d = dist2(objects[i]["xy"], (c[0], c[1]))
                if d < bd:
                    bd = d
                    bi = i
            if bi is not None:
                return (round(cand_score(cand), 3), bi)
    return None


def colour_assign(objects, cube_idx, targets):
    """Map each target colour to a distinct cube object: greedy on pixel-colour distance, SAM as tie-break."""
    out = {}
    pairs = []
    for color in targets:
        ds = sorted((color_distance(color, objects[i]["hsv"]), i) for i in cube_idx)
        log("colour", color, "distances", [(round(d, 3), i) for d, i in ds[:3]])
        for d, i in ds:
            pairs.append((d, color, i))
    pairs = sorted(pairs)
    used = set()
    for d, color, i in pairs:
        if color in out or i in used:
            continue
        if d > 0.45:
            continue
        out[color] = i
        used.add(i)
    for color in targets:
        if color in out:
            continue
        vote = sam_colour_vote(objects, cube_idx, color)
        log("colour", color, "no confident pixel match; sam vote", vote)
        if vote is not None and vote[1] not in used:
            out[color] = vote[1]
            used.add(vote[1])
        else:
            for d, c2, i in pairs:
                if c2 == color and i not in used:
                    out[color] = i
                    used.add(i)
                    break
    return out


def wait_for_still(min_still, min_tick, cap_tick, need_motion_by, grip):
    """Hold position until the containers have been still for min_still ticks."""
    guard = 0
    while not S["terminal"] and guard < 2000:
        guard += 1
        t = S["tick"]
        if t >= cap_tick:
            log("wait cap reached at tick", t)
            return False
        if t >= min_tick and TR["landed"]:
            if TR["moving_seen"] and TR["still"] >= min_still:
                return True
            if not TR["moving_seen"] and t >= need_motion_by and TR["still"] >= min_still:
                log("no container motion by tick", t)
                return True
        hold(1, grip)
    return False


def press_button(b, others, hover_z):
    axis, clr = choose_press_axis(b["xy"], others)
    quat = quat_for_axis(axis)
    log("press button at", (round(b["xy"][0], 3), round(b["xy"][1], 3)), "axis", round(math.degrees(axis)), "clearance", round(clr, 3))
    if not move_cart((b["xy"][0], b["xy"][1], hover_z), quat, 0.0, speed=0.012):
        log("press: rotated hover IK failed; using default orientation")
        quat = Q_DOWN
        move_cart((b["xy"][0], b["xy"][1], hover_z), quat, 0.0, speed=0.012)
    move_cart((b["xy"][0], b["xy"][1], b["ztop"] + 0.012), quat, 0.0, lin_step=0.02, speed=0.008, settle_ticks=4)
    move_cart((b["xy"][0], b["xy"][1], b["ztop"] - 0.03), quat, 0.0, lin_step=0.01, speed=0.004, settle_ticks=8)
    hold(6, 0.0)
    move_cart((b["xy"][0], b["xy"][1], hover_z), quat, 0.0, speed=0.010)


def container_points(xy, radius, exclude=True):
    cam = read_front()
    depth = as_list(cam.depth_m)
    pts = band_points(depth, exclude)
    return [p for p in pts if math.hypot(p[0] - xy[0], p[1] - xy[1]) < radius]


def lift_container(ti):
    """Grasp track ti's container from above and lift it.  Returns info dict."""
    tracks = TR["tracks"]
    t = tracks[ti]
    pts, groups = refresh_tracks()
    g = groups[ti] if groups is not None else []
    info = {"track": ti, "xy0": (round(t["pos"][0], 4), round(t["pos"][1], 4)), "npts": len(g)}
    if len(g) >= TR["min_pts"]:
        sm = summarize(g)
        xy = sm["xy"]
        top = sm["ztop"]
        angle = rect_angle([(p[0], p[1]) for p in sm["top"]])
    else:
        xy = t["pos"]
        top = TR["H"]
        angle = None
    others = [tracks[j]["pos"] for j in range(len(tracks)) if j != ti]
    axis, clr = choose_grasp_axis(xy, angle, others)
    quat = quat_for_axis(axis)
    info["xy"] = (round(xy[0], 4), round(xy[1], 4))
    info["top"] = round(top, 4)
    info["edge_deg"] = round(math.degrees(angle), 1) if angle is not None else None
    info["axis_deg"] = round(math.degrees(axis), 1)
    info["clearance"] = round(clr, 3)
    log("lift track", ti, info)
    above = (xy[0], xy[1], top + 0.08)
    grasp_z = top - 0.012
    lift_z = TABLE_Z + 0.20
    if S["grip"] < 0.5:
        do_open()
    if not move_cart(above, quat, 1.0, speed=0.012):
        log("lift: rotated approach IK failed; trying the other box axis / default orientation")
        alt = quat_for_axis(axis + math.pi / 2)
        if move_cart(above, alt, 1.0, speed=0.012):
            quat = alt
        else:
            quat = Q_DOWN
            move_cart(above, quat, 1.0, speed=0.012)
    move_cart((xy[0], xy[1], grasp_z), quat, 1.0, lin_step=0.01, speed=0.006, settle_ticks=15)
    do_close()
    move_cart((xy[0], xy[1], lift_z), quat, 0.0, speed=0.008)
    hold(6, 0.0)
    info["quat"] = quat
    info["grasp_xy"] = xy
    info["grasp_top"] = top
    if not S["terminal"]:
        left = container_points(xy, 0.03, exclude=False)
        info["left_pts"] = len(left)
        info["lifted"] = len(left) < max(TR["min_pts"], 0.3 * len(g))
    return info


def put_back(info):
    xy = info["grasp_xy"]
    top = info["grasp_top"]
    quat = info["quat"]
    move_cart((xy[0], xy[1], top - 0.006), quat, 0.0, lin_step=0.01, speed=0.006)
    do_open()
    move_cart((xy[0], xy[1], top + 0.10), quat, 1.0, speed=0.010)


TABLE_Z = 0.0
try:
    # ---- tick 0: everything is still visible
    TABLE_Z, OBJECTS, DEPTH0 = scene_tick0()
    report["table_z"] = TABLE_Z
    btn_idx, btn_votes = find_buttons(OBJECTS, max(N_BUTTONS, 1))
    cube_idx = [i for i in range(len(OBJECTS)) if i not in btn_idx]
    log("buttons", [(round(OBJECTS[i]["xy"][0], 3), round(OBJECTS[i]["xy"][1], 3)) for i in btn_idx],
        "cubes", len(cube_idx))
    report["buttons"] = [[round(OBJECTS[i]["xy"][0], 3), round(OBJECTS[i]["xy"][1], 3), round(OBJECTS[i]["ztop"], 3)] for i in btn_idx]
    report["cubes"] = [[round(OBJECTS[i]["xy"][0], 3), round(OBJECTS[i]["xy"][1], 3)] for i in cube_idx]
    MAPPING = colour_assign(OBJECTS, cube_idx, TARGETS)
    report["colour_to_obj"] = {c: [round(OBJECTS[MAPPING[c]]["xy"][0], 3), round(OBJECTS[MAPPING[c]]["xy"][1], 3)] for c in MAPPING}
    log("colour mapping", report["colour_to_obj"])

    # ---- tracker: one track per cube, starting where the container will land
    cube_top = quantile([OBJECTS[i]["ztop"] for i in cube_idx], 0.9) if cube_idx else TABLE_Z + 0.035
    TR["lo"] = cube_top + 0.015
    TR["hi"] = TABLE_Z + 0.25
    xs = [OBJECTS[i]["xy"][0] for i in range(len(OBJECTS))]
    ys = [OBJECTS[i]["xy"][1] for i in range(len(OBJECTS))]
    margin = 0.2
    box = (min(xs) - margin, max(xs) + margin, min(ys) - margin, max(ys) + margin)
    rays_all = build_rays(S["img"][0], S["img"][1], 1)
    plane_z = (TR["lo"] + TABLE_Z + 0.08) / 2.0
    roi = []
    for r in rays_all:
        if r[4] >= -1e-6:
            continue
        s = (plane_z - CAM["t"][2]) / r[4]
        x = CAM["t"][0] + s * r[2]
        y = CAM["t"][1] + s * r[3]
        if box[0] <= x <= box[1] and box[2] <= y <= box[3]:
            roi.append(r)
    TR["rays"] = roi
    log("tracker roi rays", len(roi), "box", [round(v, 3) for v in box], "band lo", round(TR["lo"], 4))
    for k in range(len(cube_idx)):
        i = cube_idx[k]
        TR["tracks"].append({"pos": OBJECTS[i]["xy"], "vel": (0.0, 0.0), "obj": i, "label": i, "miss": 0})
    BUTTONS = [OBJECTS[i] for i in btn_idx]

    # ---- watch the shuffle from the start pose (arm out of the camera's way)
    report["stage"] = "shuffle"
    S["track_on"] = True
    gripper_ticks(0.0, 4)
    finished = wait_for_still(min_still=35, min_tick=40, cap_tick=600, need_motion_by=200, grip=0.0)
    report["shuffle"] = {"finished": finished, "tick": S["tick"], "first_motion": TR["first_motion_tick"],
                         "last_motion": TR["last_motion_tick"], "landed": TR.get("land_tick"), "H": TR["H"],
                         "min_gap": TR.get("min_gap"), "max_miss": [t.get("max_miss", 0) for t in TR["tracks"]]}
    log("shuffle", report["shuffle"])

    # ---- press the buttons (keep tracking in case anything still moves)
    report["stage"] = "buttons"
    hover_z = TABLE_Z + 0.16
    if TR["H"] is not None:
        hover_z = max(hover_z, TR["H"] + 0.09)
    order = sorted(BUTTONS, key=lambda b: -b["xy"][1])
    for b in order:
        if S["terminal"]:
            break
        others = [t["pos"] for t in TR["tracks"]]
        press_button(b, others, hover_z)
        log("pressed button at tick", S["tick"])
    if not S["terminal"]:
        p_now = ee_pos()
        move_cart((p_now[0], p_now[1], hover_z + 0.12), Q_DOWN, 0.0, speed=0.012, settle_ticks=4)
    move_joints_ticks(J_HOME, 0.0)
    TR["still"] = 0
    TR["moving_seen"] = False
    t_now = S["tick"]
    cap_after = min(t_now + 400, max(t_now + 40, 1500 - 520))
    wait_for_still(min_still=25, min_tick=t_now + 10, cap_tick=cap_after, need_motion_by=t_now + 30, grip=0.0)
    S["track_on"] = False
    log("tracks after buttons", [(round(t["pos"][0], 3), round(t["pos"][1], 3)) for t in TR["tracks"]])

    # ---- lift the containers in the requested order
    report["stage"] = "picking"
    # resolve any overlap event still open, then map colours to the tracks now carrying their labels
    for key in TR.get("events", {}):
        e = TR["events"][key]
        if not e.get("done") and e.get("end") is not None:
            resolve_event(TR["tracks"], e)
            e["done"] = True
    report["pair_events"] = [r for r in TR.get("resolved", []) if r["decision"] != "skip"][:40]
    track_of = {}
    for c in MAPPING:
        for k in range(len(TR["tracks"])):
            if TR["tracks"][k]["label"] == MAPPING[c]:
                track_of[c] = k
    report["track_of"] = track_of
    log("track_of", track_of, "labels", [t["label"] for t in TR["tracks"]])
    picks = []
    for k in range(len(TARGETS)):
        if S["terminal"]:
            break
        color = TARGETS[k]
        last = k == len(TARGETS) - 1
        if color not in track_of:
            log("no track for colour", color, "- guessing an unmapped track")
            known = set(track_of.values())
            options = [i for i in range(len(TR["tracks"])) if i not in known]
            if not options:
                break
            ti = options[0]
        else:
            ti = track_of[color]
        info = lift_container(ti)
        info["color"] = color
        if not S["terminal"] and info.get("lifted") is False:
            log("container did not come up; retrying once")
            do_open()
            move_cart((info["grasp_xy"][0], info["grasp_xy"][1], info["grasp_top"] + 0.10), info["quat"], 1.0, speed=0.010)
            info = lift_container(ti)
            info["color"] = color
            info["retry"] = True
        info["terminal_after_lift"] = S["terminal"]
        picks.append({kk: info[kk] for kk in info if kk not in ("quat",)})
        if S["terminal"]:
            break
        if not last:
            put_back(info)
            # park out of the camera's view so the next container is measured unoccluded
            move_joints_ticks(J_HOME, 1.0)
    report["picks"] = picks
    report["stage"] = "done"
except Exception as exc:
    report["error"] = str(exc)[:500]
    log("program exception:", str(exc)[:500])

report["ticks"] = S["tick"]
report["terminal"] = S["terminal"]
report["step_variant"] = S["variant"]
report["log_tail"] = LOGS[-60:]
result = report
