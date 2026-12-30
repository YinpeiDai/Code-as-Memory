import math

# ButtonUnmaskSwap: remember cube colours under containers, track container swaps
# while pressing both buttons, then lift the container(s) hiding the requested cubes.

LOGS = []


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(LOGS) < 600:
        LOGS.append(text)


report = {"stage": "start"}
S = {
    "tick": 0, "mode": None, "variant": None, "terminal": False, "grip": 1.0,
    "last_obs": -1000, "track_on": False, "obs_every": 2, "emb": None,
    "arm_mode": "joint_position", "track_from": 34, "dither": 1.0,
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


def permutations(items, k):
    if k == 0:
        return [[]]
    out = []
    for i in range(len(items)):
        rest = items[:i] + items[i + 1:]
        for tail in permutations(rest, k - 1):
            out.append([items[i]] + tail)
    return out


def is_terminal(res):
    flag = False
    for name in ("terminated", "truncated", "done"):
        try:
            if name == "terminated":
                v = res.terminated
            elif name == "truncated":
                v = res.truncated
            else:
                v = res.done
            if v is True or v == 1:
                flag = True
        except Exception:
            pass
    return flag


def steps_of(res, default):
    try:
        n = int(res.steps_executed)
        return n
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
FINGER_AXIS = qrot(Q_DOWN, (0.0, 1.0, 0.0))
ALPHA0 = math.atan2(FINGER_AXIS[1], FINGER_AXIS[0])
log("base", BASE, "emb", S["emb"], "q_down", Q_DOWN, "p_start", P_START)

language = ""
try:
    language = str(get_task_context().language)
except Exception as exc:
    log("no task context", exc)
report["language"] = language
log("language:", language)


def parse_targets(text):
    words = text.lower().replace(",", " ").replace(".", " ").split()
    found = []
    for i in range(len(words) - 2):
        if words[i] == "hiding" and words[i + 1] == "the":
            found.append(words[i + 2])
    return found


TARGETS = parse_targets(language)
report["targets"] = TARGETS
log("targets", TARGETS)

try:
    meta = cam_robomme.get_controller_metadata()
    mtext = str(meta)
    log("controller meta:", mtext[:1500])
    if "joint_position" not in mtext:
        for cand in ("joint_positions", "absolute_joint_position", "joint_pos"):
            if cand in mtext:
                S["arm_mode"] = cand
                break
except Exception as exc:
    log("controller meta failed", exc)

try:
    tmeta = cam_robomme.get_task_metadata()
    log("task meta:", str(tmeta)[:800])
except Exception as exc:
    log("task meta failed", exc)

VIDEO = None
try:
    VIDEO = cam_robomme.get_conditioning_video()
    try:
        log("video len", len(VIDEO))
    except Exception:
        log("video type str", str(VIDEO)[:300])
except Exception as exc:
    log("conditioning video failed", exc)

# ----------------------------------------------------------------------------- low level motion


def cur_joints():
    st = get_robot_state()
    return [float(v) for v in st.joint_positions["primary"]]


def make_action(target, grip, variant):
    mode = S["arm_mode"]
    emb = S["emb"]
    if variant == 0:
        cmd = ArmCommand(mode, list(target), gripper_position=grip, embodiment=emb)
        return RobotAction(arms={"primary": cmd}, embodiment=emb)
    if variant == 1:
        cmd = ArmCommand(mode, list(target), gripper_position=grip, embodiment=emb)
        return RobotAction(arms={"primary": cmd})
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


def tick_once(target, grip):
    if S["terminal"]:
        return False
    S["last_target"] = list(target)
    if S["mode"] != "mtj":
        variants = [S["variant"]] if S["variant"] is not None else [0, 1, 2, 3, 4]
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
            if step_ok(res):
                S["raises"] = 0
                if S["variant"] is None:
                    log("step variant", variant, "accepted")
                S["variant"] = variant
                S["mode"] = "step"
                note_result(res, 1)
                return True
            if S["variant"] is None:
                try:
                    log("step variant", variant, "error", str(res.error)[:200])
                except Exception:
                    log("step variant", variant, "not ok")
                continue
            note_result(res, 1)
            return True
        if S["variant"] is None:
            log("all step variants failed; using move_to_joints servo")
            S["mode"] = "mtj"
    try:
        res = move_to_joints(list(target), tolerance=0.0005, max_steps=1)
        note_result(res, 1)
    except Exception as exc:
        log("move_to_joints raised", str(exc)[:200])
        return False
    return True


def maybe_observe():
    if S["track_on"] and S["tick"] >= S["track_from"] and S["tick"] - S["last_obs"] >= S["obs_every"]:
        S["last_obs"] = S["tick"]
        track_sample()


def run_joint_path(waypoints, grip, max_dq=0.035):
    """Interpolate through joint waypoints, one control tick at a time."""
    cur = cur_joints()
    for goal in waypoints:
        delta = max(abs(goal[i] - cur[i]) for i in range(len(goal)))
        n = max(1, int(math.ceil(delta / max_dq)))
        for k in range(1, n + 1):
            if S["terminal"]:
                return False
            target = [cur[i] + (goal[i] - cur[i]) * k / n for i in range(len(goal))]
            tick_once(target, grip)
            maybe_observe()
        cur = list(goal)
    return True


def settle(goal, grip, ticks=12, tol=0.012):
    for k in range(ticks):
        if S["terminal"]:
            return
        q = cur_joints()
        if max(abs(q[i] - goal[i]) for i in range(len(goal))) < tol:
            return
        tick_once(goal, grip)
        maybe_observe()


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
        maybe_observe()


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


def ee_pos():
    st = get_robot_state()
    return tuple(float(v) for v in st.end_effector_poses["primary"].position)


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
            maybe_observe()
        cur = list(goal)
    settle(waypoints[-1], grip, ticks=settle_ticks)
    return last_ok is not None


def do_close():
    try:
        res = close_gripper()
        note_result(res, 10)
    except Exception as exc:
        log("close_gripper raised", str(exc)[:200])
    S["grip"] = 0.0


def do_open():
    try:
        res = open_gripper()
        note_result(res, 10)
    except Exception as exc:
        log("open_gripper raised", str(exc)[:200])
    S["grip"] = 1.0


# ----------------------------------------------------------------------------- perception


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


def cloud_of(cand, cam):
    try:
        pc = mask_to_point_cloud(cand, cam, target_frame=BASE)
    except Exception as exc:
        log("mask_to_point_cloud raised", str(exc)[:160])
        return None, None
    try:
        pts = pc.points
        n = len(pts)
    except Exception:
        return None, None
    stride = max(1, n // 1500)
    out = []
    for i in range(0, n, stride):
        p = pts[i]
        out.append((float(p[0]), float(p[1]), float(p[2])))
    cols = None
    try:
        cc = pc.colors
        if cc is not None and len(cc) == n:
            cols = []
            for i in range(0, n, stride):
                c = cc[i]
                cols.append((float(c[0]), float(c[1]), float(c[2])))
    except Exception:
        cols = None
    return out, cols


def segment(cam, prompt):
    try:
        return seg_list(segment_text(cam, prompt))
    except Exception as exc:
        log("segment_text raised", prompt, str(exc)[:160])
        return []


SCENE = {"table_z": None, "buttons": [], "cubes": {}, "tops": []}


def estimate_table_z():
    for prompt in ("table", "wooden table", "table surface"):
        cands = segment("front", prompt)
        for cand in cands[:2]:
            pts, cols = cloud_of(cand, "front")
            if pts and len(pts) > 200:
                z = quantile([p[2] for p in pts], 0.5)
                log("table z from", prompt, round(z, 4), "n", len(pts))
                return z
    return None


def color_matches(cols, color):
    if not cols:
        return None
    r = sum(c[0] for c in cols) / len(cols)
    g = sum(c[1] for c in cols) / len(cols)
    b = sum(c[2] for c in cols) / len(cols)
    chans = {"red": (r, g, b), "green": (g, r, b), "blue": (b, r, g)}
    if color not in chans:
        return None
    main, o1, o2 = chans[color]
    return main > 1.8 * max(o1, o2)


def detect_cubes(cam, colors):
    found = {}
    for color in colors:
        best = None
        for prompt in (color + " cube", color + " block", color + " square"):
            cands = segment(cam, prompt)
            for cand in cands[:4]:
                pts, cols = cloud_of(cand, cam)
                if not pts or len(pts) < 4:
                    continue
                zs = [p[2] for p in pts]
                ztop = quantile(zs, 0.95)
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                cx = quantile(xs, 0.5)
                cy = quantile(ys, 0.5)
                spread = max(dist2((p[0], p[1]), (cx, cy)) for p in pts)
                if spread > 0.05:
                    continue
                if SCENE["table_z"] is not None:
                    rel = ztop - SCENE["table_z"]
                    if rel < 0.012 or rel > 0.065:
                        continue
                cm = color_matches(cols, color)
                if cm is False:
                    continue
                score = cand_score(cand) + (0.5 if cm else 0.0)
                if best is None or score > best["score"]:
                    best = {"xy": (cx, cy), "ztop": ztop, "zlow": quantile(zs, 0.05),
                            "score": score, "n": len(pts), "colour_ok": cm}
            if best is not None and best["score"] > 0.3:
                break
        if best is not None:
            found[color] = best
    # resolve two colours landing on the same object: keep higher score
    names = sorted(found.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = names[i]
            b = names[j]
            if a in found and b in found and dist2(found[a]["xy"], found[b]["xy"]) < 0.02:
                if found[a]["score"] >= found[b]["score"]:
                    found.pop(b)
                else:
                    found.pop(a)
    return found


def detect_buttons(cam):
    best = []
    for prompt in ("button", "white button", "push button", "gray button", "round button"):
        cands = segment(cam, prompt)
        got = []
        for cand in cands[:6]:
            pts, cols = cloud_of(cand, cam)
            if not pts or len(pts) < 8:
                continue
            zs = [p[2] for p in pts]
            ztop = quantile(zs, 0.97)
            cx = quantile([p[0] for p in pts], 0.5)
            cy = quantile([p[1] for p in pts], 0.5)
            spread = quantile([dist2((p[0], p[1]), (cx, cy)) for p in pts], 0.9)
            if spread > 0.06:
                continue
            if SCENE["table_z"] is not None:
                rel = ztop - SCENE["table_z"]
                if rel < 0.008 or rel > 0.06:
                    continue
            near_cube = False
            for c in SCENE["cubes"].values():
                if dist2(c["xy"], (cx, cy)) < 0.045:
                    near_cube = True
            if near_cube:
                continue
            capz = ztop
            cap = [p for p in pts if p[2] > capz - 0.006]
            if len(cap) >= 3:
                cx = sum(p[0] for p in cap) / len(cap)
                cy = sum(p[1] for p in cap) / len(cap)
            dup = False
            for g in got:
                if dist2(g["xy"], (cx, cy)) < 0.04:
                    dup = True
            if not dup:
                got.append({"xy": (cx, cy), "top": capz, "score": cand_score(cand)})
        if len(got) >= 2:
            got = sorted(got, key=lambda g: -g["score"])[:2]
            return got
        if len(got) > len(best):
            best = got
    return best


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

def grasp_quat(angle):
    if angle is None:
        return Q_DOWN
    theta = angle - ALPHA0
    theta = theta - (math.pi / 2) * math.floor((theta + math.pi / 4) / (math.pi / 2))
    return qmul(qyaw(theta), Q_DOWN)

def components(pts, cell=0.006, min_n=6):
    grid = {}
    for i in range(len(pts)):
        key = (int(math.floor(pts[i][0] / cell)), int(math.floor(pts[i][1] / cell)))
        if key in grid:
            grid[key].append(i)
        else:
            grid[key] = [i]
    seen = set()
    comps = []
    for key in grid:
        if key in seen:
            continue
        seen.add(key)
        stack = [key]
        members = []
        while stack:
            k = stack.pop()
            members.extend(grid[k])
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    nk = (k[0] + da, k[1] + db)
                    if nk in grid and nk not in seen:
                        seen.add(nk)
                        stack.append(nk)
        if len(members) >= min_n:
            comps.append([pts[i] for i in members])
    return comps


def comp_summary(c):
    cx = sum(p[0] for p in c) / len(c)
    cy = sum(p[1] for p in c) / len(c)
    ext = quantile([dist2(p, (cx, cy)) for p in c], 0.9)
    return (cx, cy), ext


def classify_rgb(r, g, b):
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx < 55:
        return "black"
    s = (mx - mn) / float(mx)
    if s < 0.22:
        if mx > 140:
            return "white"
        if mx > 80:
            return "gray"
        return "black"
    if mx == r:
        h = 60.0 * (((g - b) / float(mx - mn)) % 6.0)
    elif mx == g:
        h = 60.0 * ((b - r) / float(mx - mn) + 2.0)
    else:
        h = 60.0 * ((r - g) / float(mx - mn) + 4.0)
    if h < 14 or h >= 335:
        return "red"
    if h < 45:
        return "orange"
    if h < 72:
        return "yellow"
    if h < 165:
        return "green"
    if h < 195:
        return "cyan"
    if h < 255:
        return "blue"
    if h < 300:
        return "purple"
    return "pink"


SYN = {"grey": "gray", "violet": "purple", "magenta": "pink"}



# ============================================================================= depth perception
# SAM returns at most five masks per prompt, which cannot cover eight or more identical
# containers.  Back-project the calibrated depth images (`depth_m`) of the front and wrist
# cameras into the robot base frame every tick and work with height bands.  The wrist camera,
# looking straight down from the observation pose, is not blocked by occluders in front of the
# front camera; the front camera covers the time the arm spends at the buttons.

CAMRAYS = {}
BASE_R2 = 0.2 * 0.2      # robot pedestal around the base origin
TALL_CELL = 0.02         # grid for "tall object" exclusion (occluders, arm links)
HAND_ALONG = 0.12        # half-extent of the hand exclusion box along the finger axis
HAND_PERP = 0.045        # half-extent across it


def quat_mat(q):
    w, x, y, z = q
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )


def to_rows(arr):
    try:
        return arr.tolist()
    except Exception:
        return [list(r) for r in arr]


def cam_depth(cam):
    try:
        return cam.depth_m
    except Exception:
        return cam.depth


def get_cams(names):
    try:
        obs = get_observation(camera_names=list(names))
    except Exception:
        obs = get_observation()
    return obs.cameras


def setup_cam(name):
    cam = get_cams([name])[name]
    K = cam.intrinsics
    fx = float(K[0][0])
    fy = float(K[1][1])
    cx = float(K[0][2])
    cy = float(K[1][2])
    rows = to_rows(cam_depth(cam))
    H = len(rows)
    W = len(rows[0])
    mx = 0.0
    for v in range(0, H, 16):
        for u in range(0, W, 16):
            d = rows[v][u]
            if d == d and d > mx:
                mx = d
    scale = 0.001 if mx > 50.0 else 1.0
    rays = {}
    for stride in (1, 2):
        rr = []
        for v in range(0, H, stride):
            yc = (v + 0.5 - cy) / fy
            for u in range(0, W, stride):
                rr.append((v, u, (u + 0.5 - cx) / fx, yc))
        rays[stride] = rr
    CAMRAYS[name] = {"rays": rays, "scale": scale, "H": H, "W": W}
    log("camera", name, "f", fx, fy, "c", cx, cy, "HxW", H, W, "depth max", round(mx, 3), "scale", scale)


def tcp_now():
    """TCP position plus the horizontal finger-axis direction (for the hand exclusion box)."""
    try:
        pose = get_robot_state().end_effector_poses["primary"]
        p = pose.position
        q = tuple(float(v) for v in pose.quaternion_wxyz)
        a = qrot(q, (0.0, 1.0, 0.0))
        n = math.hypot(a[0], a[1])
        if n < 1e-6:
            a = (1.0, 0.0)
        else:
            a = (a[0] / n, a[1] / n)
        return (float(p[0]), float(p[1]), float(p[2]), a[0], a[1])
    except Exception:
        return None


def cam_points(cam, name, stride, zlo, zhi, tall_z, tcp, with_px=False):
    """Band points [zlo, zhi] of one camera; drops the gripper neighbourhood, the robot pedestal and
    anything in a grid cell that also holds points above tall_z (occluders, arm links)."""
    info = CAMRAYS[name]
    scale = info["scale"]
    pose = cam.camera_pose
    P = tuple(float(v) for v in pose.position)
    R = quat_mat(tuple(float(v) for v in pose.quaternion_wxyz))
    r00, r01, r02 = R[0]
    r10, r11, r12 = R[1]
    r20, r21, r22 = R[2]
    rows = to_rows(cam_depth(cam))
    band = []
    tall = set()
    for ray in info["rays"][stride]:
        d = rows[ray[0]][ray[1]]
        if not (d > 0.0) or d > 1e4:
            continue
        d = d * scale
        X = ray[2] * d
        Y = ray[3] * d
        z = P[2] + r20 * X + r21 * Y + r22 * d
        if z < zlo:
            continue
        x = P[0] + r00 * X + r01 * Y + r02 * d
        y = P[1] + r10 * X + r11 * Y + r12 * d
        if x * x + y * y < BASE_R2:
            continue
        if tcp is not None and z > tcp[2] - 0.015:
            ex = x - tcp[0]
            ey = y - tcp[1]
            along = ex * tcp[3] + ey * tcp[4]
            perp = -ex * tcp[4] + ey * tcp[3]
            if -HAND_ALONG < along < HAND_ALONG and -HAND_PERP < perp < HAND_PERP:
                continue
        if z > tall_z:
            if z < tall_z + 0.15:
                tall.add((int(math.floor(x / TALL_CELL)), int(math.floor(y / TALL_CELL))))
            continue
        if z > zhi:
            continue
        if with_px:
            band.append((x, y, z, ray[0], ray[1]))
        else:
            band.append((x, y, z))
    if tall:
        dil = set()
        for c in tall:
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    dil.add((c[0] + da, c[1] + db))
        band = [p for p in band
                if (int(math.floor(p[0] / TALL_CELL)), int(math.floor(p[1] / TALL_CELL))) not in dil]
    return band, P


def wrist_usable(P):
    # any height at which the hand is not down among the containers; the gripper itself is
    # removed by the TCP neighbourhood filter
    return P[2] > SCENE["table_z"] + 0.12


def fused_points(zlo, zhi, tall_z, stride=2):
    cams = get_cams(["front", "wrist"])
    tcp = tcp_now()
    out = []
    used = []
    for name in ("front", "wrist"):
        if name not in CAMRAYS:
            continue
        try:
            cam = cams[name]
        except Exception:
            continue
        if name == "wrist":
            P = tuple(float(v) for v in cam.camera_pose.position)
            if not wrist_usable(P):
                continue
        pts, P = cam_points(cam, name, stride, zlo, zhi, tall_z, tcp)
        out.extend(pts)
        used.append((name, len(pts)))
    return out, used


def depth_cubes(table_z, name):
    cam = get_cams([name])[name]
    pts, P = cam_points(cam, name, 1, table_z + 0.008, table_z + 0.065, table_z + 0.12, tcp_now(), with_px=True)
    rgb = None
    try:
        rgb = to_rows(cam.rgb)
    except Exception as exc:
        log("rgb unavailable", str(exc)[:120])
    comps = components(pts, cell=0.006, min_n=10)
    cubes = []
    for c in comps:
        xy, ext = comp_summary(c)
        top = quantile([p[2] for p in c], 0.9)
        near_button = any(dist2(b["xy"], xy) < 0.035 for b in SCENE["buttons"])
        label = None
        med = None
        if rgb is not None:
            cols = []
            for p in c:
                try:
                    px = rgb[p[3]][p[4]]
                    cols.append((float(px[0]), float(px[1]), float(px[2])))
                except Exception:
                    pass
            if cols:
                if max(max(cc) for cc in cols) <= 1.0:
                    cols = [(cc[0] * 255, cc[1] * 255, cc[2] * 255) for cc in cols]
                med = (quantile([cc[0] for cc in cols], 0.5), quantile([cc[1] for cc in cols], 0.5),
                       quantile([cc[2] for cc in cols], 0.5))
                label = classify_rgb(med[0], med[1], med[2])
        entry = {"xy": xy, "ext": ext, "n": len(c), "top": top, "label": label,
                 "rgb": [int(v) for v in med] if med else None}
        keep = not near_button and ext <= 0.03
        log(name, "blob", (round(xy[0], 3), round(xy[1], 3)), "n", len(c), "ext", round(ext, 3),
            "h", round(top - table_z, 3), "label", label, "rgb", entry["rgb"], "near_button", near_button,
            "keep", keep)
        if keep:
            cubes.append(entry)
    return cubes


# ============================================================================= tracker

TR = {"tracks": [], "init": False, "band": None, "tall_z": None, "hist": [], "first_tick": None,
      "last_move": None, "cont_top": None, "nobs": 0, "lost": 0}


def kmeans_update(pts, gate=0.045, iters=2, min_n=4):
    tracks = TR["tracks"]
    centers = [(t["pos"][0] + t["vel"][0], t["pos"][1] + t["vel"][1]) for t in tracks]
    counts = [0] * len(tracks)
    for it in range(iters):
        sx = [0.0] * len(tracks)
        sy = [0.0] * len(tracks)
        counts = [0] * len(tracks)
        for p in pts:
            best = -1
            bd = gate
            for k in range(len(centers)):
                d = abs(p[0] - centers[k][0]) + abs(p[1] - centers[k][1])
                if d < bd:
                    bd = d
                    best = k
            if best >= 0:
                sx[best] += p[0]
                sy[best] += p[1]
                counts[best] += 1
        newc = []
        for k in range(len(centers)):
            if counts[k] >= min_n:
                newc.append((sx[k] / counts[k], sy[k] / counts[k]))
            else:
                newc.append(centers[k])
        centers = newc
    return centers, counts


def track_init(pts):
    comps = components(pts, cell=0.01, min_n=8)
    blobs = [comp_summary(c)[0] for c in comps]
    seeds = []
    for c in SCENE["dcubes"]:
        seeds.append((c["xy"], c["label"]))
    for b in blobs:
        if any(dist2(bb["xy"], b) < 0.04 for bb in SCENE["buttons"]):
            continue
        if all(dist2(b, s[0]) > 0.03 for s in seeds):
            seeds.append((b, "extra"))
    TR["tracks"] = [{"pos": s[0], "vel": (0.0, 0.0), "seen": 0, "miss": 0, "seed": s[0], "label": s[1]}
                    for s in seeds]
    centers, counts = kmeans_update(pts, gate=0.05, iters=3)
    kept = []
    for k in range(len(TR["tracks"])):
        t = TR["tracks"][k]
        if counts[k] >= 6:
            t["pos"] = centers[k]
            t["seen"] = 1
            kept.append(t)
        else:
            log("init: seed", t["label"], (round(t["seed"][0], 3), round(t["seed"][1], 3)), "has", counts[k],
                "container points; dropped")
    TR["tracks"] = kept
    TR["init"] = True
    TR["first_tick"] = S["tick"]
    log("tracks initialised at tick", S["tick"], "n", len(kept), "components", len(blobs),
        [(t["label"], round(t["pos"][0], 3), round(t["pos"][1], 3)) for t in kept])


def orphan_check(pts):
    """A container blob that no track explains, seen repeatedly, adopts the nearest track that
    has lost its own container (missing points for a while)."""
    comps = components(pts, cell=0.01, min_n=15)
    orphans = []
    for c in comps:
        xy, ext = comp_summary(c)
        if ext > 0.04:
            continue
        if all(dist2(xy, t["pos"]) > 0.035 for t in TR["tracks"]):
            orphans.append(xy)
    keep = []
    for xy in orphans:
        cnt = 1
        for o in TR.get("orphans", []):
            if dist2(o[0], xy) < 0.03:
                cnt = o[1] + 1
        keep.append((xy, cnt))
    TR["orphans"] = keep
    for o in keep:
        if o[1] < 3:
            continue
        lost = [k for k in range(len(TR["tracks"])) if TR["tracks"][k]["miss"] >= 6]
        if not lost:
            continue
        k = min(lost, key=lambda kk: dist2(TR["tracks"][kk]["pos"], o[0]))
        t = TR["tracks"][k]
        log("orphan blob", (round(o[0][0], 3), round(o[0][1], 3)), "adopted by lost track", k, t["label"],
            "from", (round(t["pos"][0], 3), round(t["pos"][1], 3)), "tick", S["tick"])
        TR["adoptions"] = TR.get("adoptions", 0) + 1
        t["pos"] = o[0]
        t["vel"] = (0.0, 0.0)
        t["miss"] = 0
        TR["orphans"] = [oo for oo in TR["orphans"] if oo is not o]


def track_sample():
    if TR["band"] is None:
        return
    zlo, zhi = TR["band"]
    pts, used = fused_points(zlo, zhi, TR["tall_z"])
    TR["nobs"] += 1
    if not TR["init"]:
        if len(pts) >= 60:
            ztop = quantile([p[2] for p in pts], 0.9)
            TR["cont_top"] = ztop
            lo = max(zlo, ztop - 0.014)
            TR["band"] = (lo, ztop + 0.012)
            TR["tall_z"] = ztop + 0.03
            log("container tops at", round(ztop, 4), "band", round(lo, 4), round(ztop + 0.012, 4),
                "tick", S["tick"], "pts", len(pts), used)
            pts = [p for p in pts if lo <= p[2] <= ztop + 0.012]
            track_init(pts)
        return
    centers, counts = kmeans_update(pts)
    # two tracks converging on one container: the weaker one keeps its last position
    frozen = set()
    for i in range(len(TR["tracks"])):
        for j in range(i + 1, len(TR["tracks"])):
            if dist2(centers[i], centers[j]) < 0.02:
                weak = i if counts[i] < counts[j] else j
                frozen.add(weak)
    for k in range(len(TR["tracks"])):
        t = TR["tracks"][k]
        old = t["pos"]
        if k in frozen:
            t["vel"] = (0.0, 0.0)
            t["miss"] += 1
            t["frozen"] = t.get("frozen", 0) + 1
            TR["frozen_events"] = TR.get("frozen_events", 0) + 1
            continue
        if counts[k] >= 4:
            nv = (centers[k][0] - old[0], centers[k][1] - old[1])
            t["vel"] = (0.6 * nv[0] + 0.4 * t["vel"][0], 0.6 * nv[1] + 0.4 * t["vel"][1])
            t["pos"] = centers[k]
            t["miss"] = 0
            t["seen"] += 1
        else:
            t["pos"] = (old[0] + t["vel"][0], old[1] + t["vel"][1])
            t["vel"] = (t["vel"][0] * 0.7, t["vel"][1] * 0.7)
            t["miss"] += 1
            TR["lost"] = max(TR["lost"], t["miss"])
    if TR["nobs"] % 3 == 0:
        orphan_check(pts)
    for i in range(len(TR["tracks"])):
        for j in range(i + 1, len(TR["tracks"])):
            d = dist2(TR["tracks"][i]["pos"], TR["tracks"][j]["pos"])
            if d < TR.get("min_gap", 1.0):
                TR["min_gap"] = d
                TR["min_gap_tick"] = S["tick"]
    TR["hist"].append((S["tick"], [t["pos"] for t in TR["tracks"]]))
    if len(TR["hist"]) > 40:
        TR["hist"] = TR["hist"][-40:]
    old_entry = None
    for h in TR["hist"]:
        if S["tick"] - h[0] >= 12:
            old_entry = h
    if old_entry is not None:
        disp = max(dist2(old_entry[1][k], TR["tracks"][k]["pos"]) for k in range(len(TR["tracks"])))
        if disp > 0.006:
            TR["last_move"] = S["tick"]
    if S["tick"] % 10 == 0 or S["tick"] < TR["first_tick"] + 3:
        line = " ".join("%d:(%.3f,%.3f)n%d" % (k, TR["tracks"][k]["pos"][0], TR["tracks"][k]["pos"][1], counts[k])
                        for k in range(len(TR["tracks"])))
        log("t", S["tick"], "pts", len(pts), used, line)
        if len(report["trace"]) < 200:
            report["trace"].append([S["tick"]] + [[round(t["pos"][0], 3), round(t["pos"][1], 3), counts[k]]
                                                  for k, t in enumerate(TR["tracks"])])


def maybe_observe():
    if S["track_on"] and S["tick"] - S["last_obs"] >= S["obs_every"]:
        S["last_obs"] = S["tick"]
        try:
            track_sample()
        except Exception as exc:
            S["track_err"] = S.get("track_err", 0) + 1
            if S["track_err"] < 5:
                log("track_sample raised", str(exc)[:300])


# ============================================================================= picking


def container_at(xy, radius=0.035):
    if TR["band"] is None:
        return None
    zlo, zhi = TR["band"]
    pts, used = fused_points(zlo, zhi, TR["tall_z"])
    near = [p for p in pts if dist2(p, xy) < radius]
    if len(near) < 6:
        return None
    cx = sum(p[0] for p in near) / len(near)
    cy = sum(p[1] for p in near) / len(near)
    near2 = [p for p in pts if dist2(p, (cx, cy)) < radius]
    if len(near2) >= 6:
        near = near2
        cx = sum(p[0] for p in near) / len(near)
        cy = sum(p[1] for p in near) / len(near)
    top = quantile([p[2] for p in near], 0.9)
    topface = [(p[0], p[1]) for p in near if p[2] > top - 0.008]
    angle = rect_angle(topface) if len(topface) >= 8 else None
    return {"xy": (cx, cy), "top": top, "angle": angle, "n": len(near), "used": used}


def approach_and_lift(xy, top, angle):
    quat = grasp_quat(angle)
    above = (xy[0], xy[1], top + 0.08)
    grasp_z = top - 0.012
    lift_z = SCENE["table_z"] + 0.20
    if S["grip"] < 0.5:
        do_open()
    move_cart(above, quat, 1.0, speed=0.014)
    move_cart((xy[0], xy[1], grasp_z), quat, 1.0, lin_step=0.01, speed=0.006, settle_ticks=12)
    do_close()
    move_cart((xy[0], xy[1], lift_z), quat, 0.0, speed=0.010)
    hold(6, 0.0)
    return quat, grasp_z


def put_back(xy, top, quat):
    move_cart((xy[0], xy[1], top - 0.006), quat, 0.0, lin_step=0.01, speed=0.006)
    do_open()
    move_cart((xy[0], xy[1], top + 0.08), quat, 1.0, speed=0.012)


def pick_container(xy, top_guess, place_back):
    info = {"track_xy": (round(xy[0], 4), round(xy[1], 4))}
    det = container_at(xy)
    if det is not None:
        xy = det["xy"]
        top = det["top"]
        angle = det["angle"]
        info["used"] = det["used"]
    else:
        top = top_guess
        angle = None
        log("pick: no fresh container near", xy)
    info["xy"] = (round(xy[0], 4), round(xy[1], 4))
    info["top"] = round(top, 4)
    info["angle"] = angle
    quat = Q_DOWN
    attempts = 0
    while attempts < 2 and not S["terminal"]:
        attempts += 1
        quat, grasp_z = approach_and_lift(xy, top, angle)
        if S["terminal"]:
            break
        still = container_at(xy, radius=0.025)
        info["lifted_" + str(attempts)] = still is None
        if still is None:
            break
        log("container still on table after lift attempt", attempts, still["xy"], still["n"])
        do_open()
        move_cart((xy[0], xy[1], top + 0.10), quat, 1.0, speed=0.010)
        xy = still["xy"]
        top = still["top"]
        if still["angle"] is not None:
            angle = still["angle"]
    info["quat"] = quat
    info["terminal_after_lift"] = S["terminal"]
    if S["terminal"]:
        return info
    if place_back:
        put_back(xy, top, quat)
    return info


# ============================================================================= program

report["trace"] = []
try:
    if VIDEO:
        try:
            log("conditioning video has", len(VIDEO), "frames; first:", str(VIDEO[0])[:800])
        except Exception as exc:
            log("conditioning video inspect failed", str(exc)[:200])
    setup_cam("front")
    setup_cam("wrist")
    SCENE["table_z"] = estimate_table_z()
    camf = get_cams(["front"])["front"]
    allpts, P = cam_points(camf, "front", 2, -0.2, 0.3, 5.0, None)
    if allpts:
        dz = quantile([p[2] for p in allpts], 0.3)
        log("depth table z (30th pct)", round(dz, 4), "sam", SCENE["table_z"])
        if SCENE["table_z"] is None or abs(SCENE["table_z"] - dz) > 0.02:
            SCENE["table_z"] = dz
    tz = SCENE["table_z"]

    SCENE["cubes"] = detect_cubes("front", TARGETS) if TARGETS else {}
    for k in SCENE["cubes"]:
        c = SCENE["cubes"][k]
        log("sam cube", k, "xy", (round(c["xy"][0], 3), round(c["xy"][1], 3)), "score", round(c["score"], 3),
            "colour_ok", c["colour_ok"])
    SCENE["buttons"] = detect_buttons("front")
    if len(SCENE["buttons"]) < 2:
        wb = detect_buttons("wrist")
        if len(wb) > len(SCENE["buttons"]):
            SCENE["buttons"] = wb
    report["buttons"] = [[round(b["xy"][0], 3), round(b["xy"][1], 3), round(b["top"], 3)] for b in SCENE["buttons"]]
    log("buttons", report["buttons"], "table_z", tz)

    SCENE["dcubes"] = depth_cubes(tz, "wrist")
    if len(SCENE["dcubes"]) < 2:
        fc = depth_cubes(tz, "front")
        if len(fc) > len(SCENE["dcubes"]):
            SCENE["dcubes"] = fc
    report["dcubes"] = [[round(c["xy"][0], 3), round(c["xy"][1], 3), c["label"]] for c in SCENE["dcubes"]]
    cube_h = 0.035
    if SCENE["dcubes"]:
        cube_h = quantile([c["top"] for c in SCENE["dcubes"]], 0.5) - tz
    log("cube height", round(cube_h, 4), "n depth cubes", len(SCENE["dcubes"]))

    target_xy = {}
    for color in TARGETS:
        cname = SYN.get(color, color)
        lab = [c for c in SCENE["dcubes"] if c["label"] == cname]
        if cname in ("white", "gray"):
            lab = lab or [c for c in SCENE["dcubes"] if c["label"] in ("white", "gray")]
        samc = SCENE["cubes"].get(color)
        chosen = None
        if len(lab) == 1:
            chosen = lab[0]["xy"]
        elif len(lab) > 1 and samc is not None:
            chosen = min(lab, key=lambda c: dist2(c["xy"], samc["xy"]))["xy"]
        elif len(lab) > 1:
            chosen = lab[0]["xy"]
        elif samc is not None:
            if SCENE["dcubes"]:
                nb = min(SCENE["dcubes"], key=lambda c: dist2(c["xy"], samc["xy"]))
                chosen = nb["xy"] if dist2(nb["xy"], samc["xy"]) < 0.03 else samc["xy"]
            else:
                chosen = samc["xy"]
        if samc is not None and chosen is not None and dist2(chosen, samc["xy"]) > 0.03:
            log("colour", color, "depth label and SAM disagree", chosen, samc["xy"])
        target_xy[color] = chosen
        log("target", color, "cube at", chosen, "label matches", len(lab))
    report["target_xy"] = {k: ([round(v[0], 3), round(v[1], 3)] if v else None) for k, v in target_xy.items()}

    TR["band"] = (tz + cube_h + 0.015, tz + 0.20)
    TR["tall_z"] = tz + 0.20
    S["track_on"] = True
    S["obs_every"] = 1
    S["last_obs"] = -1000
    maybe_observe()
    # keep the arm at the observation pose until the containers are down and tracked
    guard = 0
    while not TR["init"] and guard < 60 and not S["terminal"]:
        guard += 1
        hold(1, 0.0)

    # ---- press both buttons (tracking every tick meanwhile)
    report["stage"] = "buttons"
    buttons = sorted(SCENE["buttons"], key=lambda b: -b["xy"][1])
    for bi in range(len(buttons)):
        b = buttons[bi]
        hover = (b["xy"][0], b["xy"][1], tz + 0.15)
        move_cart(hover, Q_DOWN, 0.0, speed=0.018, settle_ticks=4)
        move_cart((b["xy"][0], b["xy"][1], b["top"] + 0.01), Q_DOWN, 0.0, lin_step=0.02, speed=0.015, settle_ticks=2)
        move_cart((b["xy"][0], b["xy"][1], b["top"] - 0.03), Q_DOWN, 0.0, lin_step=0.01, speed=0.005, settle_ticks=6)
        hold(3, 0.0)
        move_cart(hover, Q_DOWN, 0.0, speed=0.015, settle_ticks=2)
        log("pressed button", bi, "tick", S["tick"])
    # back to the observation pose: the wrist camera sees every container from above
    move_cart(P_START, Q_DOWN, 0.0, speed=0.018, settle_ticks=6)
    log("back at observation pose tick", S["tick"])

    # ---- wait for the shuffle to finish
    report["stage"] = "waiting"
    guard = 0
    while not S["terminal"] and guard < 1400:
        guard += 1
        t = S["tick"]
        if TR["init"] and TR["last_move"] is not None and t - TR["last_move"] >= 25:
            break
        if TR["init"] and TR["last_move"] is None and t - TR["first_tick"] >= 100:
            log("no container motion seen")
            break
        if t >= 950:
            log("waiting cap reached")
            break
        hold(1, 0.0)
    S["track_on"] = False
    log("shuffle over at tick", S["tick"], "last move", TR["last_move"], "min gap", TR.get("min_gap"),
        "at", TR.get("min_gap_tick"), "max consecutive miss", TR["lost"])
    report["tracker"] = {"n": len(TR["tracks"]), "first": TR["first_tick"], "last_move": TR["last_move"],
                         "min_gap": TR.get("min_gap"), "min_gap_tick": TR.get("min_gap_tick"),
                         "lost": TR["lost"], "band": TR["band"], "nobs": TR["nobs"], "cont_top": TR["cont_top"],
                         "frozen_events": TR.get("frozen_events", 0), "adoptions": TR.get("adoptions", 0)}

    # ---- map target cubes to tracks by their seed
    mapping = {}
    used_tr = set()
    for color in TARGETS:
        xy = target_xy.get(color)
        if xy is None or not TR["tracks"]:
            continue
        order = sorted(range(len(TR["tracks"])), key=lambda k: dist2(TR["tracks"][k]["seed"], xy))
        for k in order:
            if k not in used_tr:
                mapping[color] = k
                used_tr.add(k)
                break
        k = mapping.get(color)
        if k is not None:
            log("colour", color, "-> track", k, "seed", TR["tracks"][k]["seed"], "d",
                round(dist2(TR["tracks"][k]["seed"], xy), 4), "final", TR["tracks"][k]["pos"])
    report["mapping"] = mapping
    report["target_frozen"] = {c: TR["tracks"][mapping[c]].get("frozen", 0) for c in mapping}

    report["stage"] = "picking"
    picks = []
    top_guess = TR["cont_top"] if TR["cont_top"] is not None else tz + 0.07
    for ti in range(len(TARGETS)):
        if S["terminal"]:
            break
        color = TARGETS[ti]
        last = ti == len(TARGETS) - 1
        if color not in mapping:
            log("no track for", color)
            break
        tr = TR["tracks"][mapping[color]]
        info = pick_container(tr["pos"], top_guess, place_back=not last)
        info["color"] = color
        picks.append(info)
        log("pick", info)
    report["picks"] = picks
    if not S["terminal"]:
        hold(10, 0.0)
    report["stage"] = "done"
except Exception as exc:
    report["error"] = str(exc)[:500]
    log("program exception:", str(exc)[:500])

report["ticks"] = S["tick"]
report["terminal"] = S["terminal"]
report["step_mode"] = S["mode"]
report["step_variant"] = S["variant"]
report["log_tail"] = LOGS[-150:]
result = report
