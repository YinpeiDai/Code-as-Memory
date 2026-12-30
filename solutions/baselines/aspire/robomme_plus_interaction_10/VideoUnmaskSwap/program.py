import math
# v01: depth-based container tracking in table XY, continued live after the video
# until the containers stop moving; multi-instance colours; own step-level execution.

COLOR_WORDS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple")
SYNONYMS = {"magenta": "purple", "violet": "purple", "pink": "purple", "teal": "cyan"}
CAMERA = "front"
CAMS = ("front", "wrist")
OCC_CELL = 0.01
STRIDE = 2                 # pixel stride for tracking
BAND_LO = 0.045            # m above table: container band lower edge (cube tops reach ~0.035)
BAND_HI = 0.12             # m above table: band upper edge (robot is above)
CUBE_LO = 0.006
CUBE_HI = 0.05
CUBE_MERGE = 0.04          # m: same-colour fragments closer than this are one cube
GATE = 0.045               # m: points farther than this from a track are ignored
MIN_TRACK_PTS = 6
PRE_GRASP_ABOVE_TOP = 0.08
GRASP_BELOW_TOP = 0.0125
LIFT_ABOVE_GRASP = 0.14
PLACE_ABOVE_GRASP = 0.005
TOP_BAND = 0.007
JOINT_STEP = 0.06          # rad per control tick for own interpolation

report = {"log": [], "steps": {}}


def log(msg):
    print(msg)
    try:
        report["log"].append(str(msg)[:400])
    except Exception:
        pass


def to_list(x):
    try:
        return x.tolist()
    except Exception:
        return x


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]


def dist2(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


# ------------------------- language -----------------------------------------
def words_of(text):
    words = []
    cur = ""
    for ch in str(text).lower():
        if ch.isalpha():
            cur += ch
        else:
            if cur:
                words.append(cur)
            cur = ""
    if cur:
        words.append(cur)
    return [SYNONYMS.get(w, w) for w in words]


def parse_targets(text):
    """List of (color, all_instances) in the requested order."""
    words = words_of(text)
    targets = []
    for i in range(len(words)):
        if words[i] == "hiding":
            for j in range(i + 1, min(i + 5, len(words))):
                if words[j] in COLOR_WORDS:
                    plural = False
                    if j + 1 < len(words) and words[j + 1] in ("cubes", "blocks", "ones"):
                        plural = True
                    for k in range(max(0, i - 4), j):
                        if words[k] in ("all", "every", "each", "both"):
                            plural = True
                    targets.append((words[j], plural))
                    break
    if not targets:
        for w in words:
            if w in COLOR_WORDS and w not in [t[0] for t in targets]:
                targets.append((w, False))
    return targets


def classify_hue(r, g, b):
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx < 60 or mx - mn < 50:
        return None
    d = float(mx - mn)
    if mx == r:
        hue = 60.0 * (((g - b) / d) % 6.0)
    elif mx == g:
        hue = 60.0 * ((b - r) / d + 2.0)
    else:
        hue = 60.0 * ((r - g) / d + 4.0)
    if d / float(mx) < 0.5:
        return None
    if hue < 15.0 or hue >= 340.0:
        return "red"
    if hue < 50.0:
        return "orange"
    if hue < 75.0:
        return "yellow"
    if hue < 160.0:
        return "green"
    if hue < 200.0:
        return "cyan"
    if hue < 260.0:
        return "blue"
    return "purple"


# ------------------------- camera geometry ----------------------------------
def quat_to_R(q):
    w, x, y, z = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def cam_from(camobs):
    """Camera calibration from a CameraObservation: center, rotation, intrinsics."""
    pose = camobs.camera_pose
    K = to_list(camobs.intrinsics)
    c = {"pos": [float(v) for v in to_list(pose.position)],
         "R": quat_to_R([float(v) for v in to_list(pose.quaternion_wxyz)]),
         "fx": float(K[0][0]), "fy": float(K[1][1]), "cx": float(K[0][2]), "cy": float(K[1][2]),
         "frame": "?"}
    try:
        c["frame"] = str(pose.frame)
    except Exception:
        pass
    return c


def ray_grid(c, h, w, stride):
    """Per sampled pixel: (u, v, rx, ry, rz) with ray direction in base frame per unit depth."""
    R = c["R"]
    out = []
    for v in range(0, h, stride):
        yn = (v - c["cy"]) / c["fy"]
        for u in range(0, w, stride):
            xn = (u - c["cx"]) / c["fx"]
            out.append((u, v,
                        R[0][0] * xn + R[0][1] * yn + R[0][2],
                        R[1][0] * xn + R[1][1] * yn + R[1][2],
                        R[2][0] * xn + R[2][1] * yn + R[2][2]))
    return out


def repr_fields(x):
    """Top-level keyword field names in a dataclass-style repr."""
    s = str(x)
    depth = 0
    names = []
    cur = ""
    for ch in s:
        if ch in "([{":
            depth += 1
            cur = ""
            continue
        if ch in ")]}":
            depth -= 1
            cur = ""
            continue
        if depth == 1:
            if ch.isalnum() or ch == "_":
                cur += ch
            elif ch == "=":
                if cur and cur not in names:
                    names.append(cur)
                cur = ""
            else:
                cur = ""
    return names


def depth_attr(camobs, which):
    if which == 0:
        return camobs.depth_m
    if which == 1:
        return camobs.depth_image
    if which == 2:
        return camobs.depth_map
    if which == 3:
        return camobs.depth_meters
    if which == 4:
        return camobs.depth_mm
    if which == 5:
        return camobs.depths
    if which == 6:
        return camobs.distance
    if which == 7:
        return camobs.range_m
    if which == 8:
        return camobs.z
    if which == 9:
        return camobs["depth"]
    if which == 10:
        return camobs.depth
    if which == 11:
        return camobs.depth_array
    if which == 12:
        return camobs.depth_raw
    return None


DEPTH_WHICH = [None]


def raw_depth(camobs):
    if DEPTH_WHICH[0] is not None:
        return depth_attr(camobs, DEPTH_WHICH[0])
    for which in range(13):
        try:
            d = depth_attr(camobs, which)
        except Exception:
            continue
        if d is None:
            continue
        try:
            if len(d) >= 16:
                DEPTH_WHICH[0] = which
                log("depth accessor " + str(which))
                return d
        except Exception:
            pass
    return None


def depth_rows(camobs):
    raw = raw_depth(camobs)
    if raw is None:
        return None
    d = to_list(raw)
    try:
        if len(d[0][0]) >= 1:
            d = [[px[0] for px in row] for row in d]
    except Exception:
        pass
    return d


DEPTH_SCALE = [None]


def depth_scale(d):
    if DEPTH_SCALE[0] is None:
        vals = []
        h = len(d)
        w = len(d[0])
        for v in range(0, h, 16):
            for u in range(0, w, 16):
                vals.append(float(d[v][u]))
        med = quantile(vals, 0.5)
        DEPTH_SCALE[0] = 0.001 if med > 20.0 else 1.0
    return DEPTH_SCALE[0]


def band_points(d, c, grid, z_lo, z_hi):
    """Base-frame (x, y, z, u, v) of sampled pixels whose height lies in [z_lo, z_hi]."""
    s = depth_scale(d)
    px = c["pos"][0]
    py = c["pos"][1]
    pz = c["pos"][2]
    out = []
    for (u, v, rx, ry, rz) in grid:
        dd = d[v][u]
        if dd <= 0:
            continue
        dd = dd * s
        z = pz + dd * rz
        if z < z_lo or z > z_hi:
            continue
        out.append((px + dd * rx, py + dd * ry, z, u, v))
    return out


def table_height(d, c, grid):
    pts = band_points(d, c, grid, -1.0, 1.0)
    zs = [p[2] for p in pts]
    # the table is the dominant low plane
    return quantile(zs, 0.3)


# ------------------------- clustering ---------------------------------------
def grid_clusters(pts, cell):
    grid = {}
    for p in pts:
        key = (int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell)))
        grid.setdefault(key, []).append(p)
    remaining = set(grid.keys())
    out = []
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        comp = [seed]
        while stack:
            a, b = stack.pop()
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    q = (a + da, b + db)
                    if q in remaining:
                        remaining.discard(q)
                        stack.append(q)
                        comp.append(q)
        out.append([p for key in comp for p in grid[key]])
    return out


def mean_xy(pts):
    n = float(len(pts))
    return (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n)


def update_tracks(pts, pred):
    """Nearest-centre assignment with gating, iterated (k-means seeded by prediction)."""
    c = [tuple(p) for p in pred]
    n = len(c)
    counts = [0] * n
    for it in range(3):
        sx = [0.0] * n
        sy = [0.0] * n
        cnt = [0] * n
        g2 = GATE * GATE
        for p in pts:
            bk = -1
            bd = g2
            for k in range(n):
                d = (p[0] - c[k][0]) ** 2 + (p[1] - c[k][1]) ** 2
                if d < bd:
                    bd = d
                    bk = k
            if bk >= 0:
                sx[bk] += p[0]
                sy[bk] += p[1]
                cnt[bk] += 1
        newc = []
        for k in range(n):
            if cnt[k] >= MIN_TRACK_PTS:
                newc.append((sx[k] / cnt[k], sy[k] / cnt[k]))
            else:
                newc.append(c[k])
        c = newc
        counts = cnt
    return c, counts


def tracker_step(T, pts):
    pos = T["pos"]
    vel = T["vel"]
    pred = [(pos[k][0] + vel[k][0], pos[k][1] + vel[k][1]) for k in range(len(pos))]
    newp, counts = update_tracks(pts, pred)
    mv = 0.0
    for k in range(len(newp)):
        if counts[k] < MIN_TRACK_PTS:
            # unsupported (occluded): coast on a damped velocity, never run away
            vel[k] = (0.6 * vel[k][0], 0.6 * vel[k][1])
            newp[k] = (pos[k][0] + vel[k][0], pos[k][1] + vel[k][1])
            continue
        vx = newp[k][0] - pos[k][0]
        vy = newp[k][1] - pos[k][1]
        mv = max(mv, math.sqrt(vx * vx + vy * vy))
        vel[k] = (0.5 * vel[k][0] + 0.5 * vx, 0.5 * vel[k][1] + 0.5 * vy)
    T["pos"] = newp
    T["counts"] = counts
    return mv


# ------------------------- video access -------------------------------------
def get_video():
    try:
        return cam_robomme.get_conditioning_video()
    except Exception as exc:
        log("get_conditioning_video() failed: " + str(exc)[:200])
    try:
        return cam_robomme.get_conditioning_video(CAMERA)
    except Exception as exc:
        log("get_conditioning_video(cam) failed: " + str(exc)[:200])
    return None


def frame_list(video):
    try:
        n = len(video)
        video[0].cameras
        return video
    except Exception:
        pass
    for name in ("frames", "observations"):
        try:
            if name == "frames":
                seq = video.frames
            else:
                seq = video.observations
            seq[0].cameras
            return seq
        except Exception:
            pass
    return None


def front_of(obs):
    try:
        return obs.cameras[CAMERA]
    except Exception:
        return None


def rgb_rows(camobs):
    t = to_list(camobs.rgb)
    try:
        first = t[0][0][0]
        if not str(first).lstrip("-").isdigit():
            mx = 0.0
            for v in range(0, len(t), 16):
                for u in range(0, len(t[0]), 16):
                    mx = max(mx, float(t[v][u][0]), float(t[v][u][1]), float(t[v][u][2]))
            sc = 255.0 if mx <= 1.0 else 1.0
            t = [[(int(p[0] * sc), int(p[1] * sc), int(p[2] * sc)) for p in row] for row in t]
    except Exception:
        pass
    return t


def tidy_cubes(cubes, drop_specks=True):
    """Merge same-colour fragments of one cube and drop specks."""
    merged = []
    keyed = sorted([(-cubes[i]["n"], i) for i in range(len(cubes))])
    for (negn, ci) in keyed:
        cb = cubes[ci]
        host = None
        for m in merged:
            if m["color"] == cb["color"] and dist2(m["xy"], cb["xy"]) < CUBE_MERGE * CUBE_MERGE:
                host = m
                break
        if host is None:
            merged.append(dict(cb))
        else:
            tot = float(host["n"] + cb["n"])
            host["xy"] = ((host["xy"][0] * host["n"] + cb["xy"][0] * cb["n"]) / tot,
                          (host["xy"][1] * host["n"] + cb["xy"][1] * cb["n"]) / tot)
            host["n"] = int(tot)
    if not merged or not drop_specks:
        return merged
    big = max(m["n"] for m in merged)
    return [m for m in merged if m["n"] >= 0.2 * big or m["n"] >= 8]


def detect_cubes(camobs, c, grid, table_z):
    d = depth_rows(camobs)
    rgb = rgb_rows(camobs)
    pts = band_points(d, c, grid, table_z + CUBE_LO, table_z + CUBE_HI)
    by_color = {}
    for p in pts:
        px = rgb[p[4]][p[3]]
        name = classify_hue(int(px[0]), int(px[1]), int(px[2]))
        if name is not None:
            by_color.setdefault(name, []).append(p)
    cubes = []
    for name in by_color:
        for comp in grid_clusters(by_color[name], 0.006):
            if len(comp) >= 3:
                m = mean_xy(comp)
                sr = 0
                sg = 0
                sb = 0
                for p in comp:
                    px = rgb[p[4]][p[3]]
                    sr += int(px[0])
                    sg += int(px[1])
                    sb += int(px[2])
                nn = len(comp)
                cubes.append({"color": name, "xy": m, "n": nn, "rgb": (sr // nn, sg // nn, sb // nn)})
    return cubes


# ------------------------- robot helpers ------------------------------------
def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def quat_yaw_of_x_axis(q):
    w, x, y, z = q
    return math.atan2(2.0 * (x * y + w * z), 1.0 - 2.0 * (y * y + z * z))


def wrap_quarter(angle):
    q = math.pi / 2.0
    a = angle
    while a >= q / 2.0:
        a -= q
    while a < -q / 2.0:
        a += q
    return a


def rect_fit(xy):
    best = None
    for deg in range(0, 90, 2):
        a = math.radians(deg)
        c = math.cos(a)
        s = math.sin(a)
        xs = sorted(p[0] * c + p[1] * s for p in xy)
        ys = sorted(-p[0] * s + p[1] * c for p in xy)
        lo = int((len(xs) - 1) * 0.03)
        hi = int((len(xs) - 1) * 0.97)
        wa = xs[hi] - xs[lo]
        wb = ys[hi] - ys[lo]
        area = wa * wb
        if best is None or area < best[0]:
            mx = 0.5 * (xs[hi] + xs[lo])
            my = 0.5 * (ys[hi] + ys[lo])
            best = (area, a, mx * c - my * s, mx * s + my * c, wa, wb)
    return (best[1], best[2], best[3], best[4], best[5])


def joints_now():
    st = get_robot_state()
    return [float(v) for v in to_list(st.joint_positions["primary"])], st


def ee_pos():
    st = get_robot_state()
    return [float(v) for v in to_list(st.end_effector_poses["primary"].position)]


def gripper_value():
    try:
        return float(get_robot_state().gripper_positions["primary"])
    except Exception:
        return None


STEP_COUNT = [0]
EMB = [None]
LAST_OBS = [None]
DONE = [False]


def hold_step(joints, grip):
    try:
        cmd = ArmCommand("joint_position", list(joints), gripper_position=grip, embodiment=EMB[0])
    except Exception:
        cmd = ArmCommand("joint_position", list(joints), gripper_position=grip)
    if DONE[0]:
        return None
    res = step(RobotAction(arms={"primary": cmd}))
    STEP_COUNT[0] += 1
    try:
        LAST_OBS[0] = res.observation
    except Exception:
        pass
    try:
        if res.terminated or res.truncated:
            DONE[0] = True
            log("episode terminated at program step " + str(STEP_COUNT[0]))
    except Exception:
        pass
    return res


def plan_waypoints(pose):
    try:
        pr = plan_motion(pose)
    except Exception as exc:
        log("plan_motion exception " + str(exc)[:200])
        return None
    try:
        if not pr.ok:
            log("plan_motion failed " + str(pr.error)[:200])
            return None
        wps = to_list(pr.trajectory.joint_positions)
        return [[float(v) for v in w] for w in wps]
    except Exception as exc:
        log("plan read exception " + str(exc)[:200])
        return None


def move(xyz, quat, label, grip, tol=0.006, settle=8, rate=JOINT_STEP):
    """Plan a joint path to the pose, step it at a bounded joint rate, settle on the goal."""
    pose = Pose(tuple(float(v) for v in xyz), tuple(float(v) for v in quat), BASE_FRAME)
    wps = plan_waypoints(pose)
    n0 = STEP_COUNT[0]
    if wps is None or not wps:
        try:
            res = move_to_pose(pose, tolerance=0.01, max_steps=60)
            try:
                STEP_COUNT[0] += int(res.steps_executed)
            except Exception:
                pass
        except Exception as exc:
            log(label + " move_to_pose exception " + str(exc)[:200])
        report["steps"][label] = STEP_COUNT[0] - n0
        return False
    goal = wps[-1]
    cur, st = joints_now()
    # re-interpolate from the measured joints at a bounded rate
    dmax = max(abs(goal[i] - cur[i]) for i in range(7))
    n = max(1, int(math.ceil(dmax / rate)))
    for k in range(1, n + 1):
        f = float(k) / n
        hold_step([cur[i] + (goal[i] - cur[i]) * f for i in range(7)], grip)
    err = 1.0
    for s in range(settle):
        p = ee_pos()
        err = math.sqrt(sum((p[i] - xyz[i]) ** 2 for i in range(3)))
        if err < tol:
            break
        hold_step(goal, grip)
    p = ee_pos()
    err = math.sqrt(sum((p[i] - xyz[i]) ** 2 for i in range(3)))
    report["steps"][label] = STEP_COUNT[0] - n0
    if err > 0.015:
        log(label + " final ee error " + str(round(err, 4)) + " at " + str([round(v, 3) for v in p]))
    return err < 0.015


def close_grip():
    try:
        res = close_gripper()
        STEP_COUNT[0] += int(res.steps_executed)
    except Exception as exc:
        log("close_gripper exception " + str(exc)[:160])


def open_grip():
    try:
        res = open_gripper()
        STEP_COUNT[0] += int(res.steps_executed)
    except Exception as exc:
        log("open_gripper exception " + str(exc)[:160])


def grasp_quat(yaw_target):
    delta = wrap_quarter(yaw_target - HOME_YAW)
    half = 0.5 * delta
    return quat_mul((math.cos(half), 0.0, 0.0, math.sin(half)), HOME_QUAT)


def pick_container(geo, label):
    q = grasp_quat(geo["yaw"])
    top = geo["top_z"]
    cx = geo["cx"]
    cy = geo["cy"]
    grasp_z = top - GRASP_BELOW_TOP
    open_grip()
    g_open = gripper_value()
    move((cx, cy, top + PRE_GRASP_ABOVE_TOP), q, label + "_pre", 1.0, tol=0.008)
    move((cx, cy, grasp_z), q, label + "_descend", 1.0, tol=0.005, settle=10)
    close_grip()
    g = gripper_value()
    log(label + " gripper after close=" + str(g) + " open=" + str(g_open))
    held = True
    if g is not None and g_open is not None and g < 0.15 * g_open:
        held = False
        log(label + " grasp looks empty; retrying lower")
        open_grip()
        move((cx, cy, grasp_z - 0.008), q, label + "_redescend", 1.0, tol=0.005)
        close_grip()
        g = gripper_value()
        log(label + " gripper after re-close=" + str(g))
        held = g is None or g >= 0.15 * g_open
    move((cx, cy, grasp_z + LIFT_ABOVE_GRASP), q, label + "_lift", 0.0, tol=0.01, rate=0.5 * JOINT_STEP)
    return {"held": held, "grasp_z": grasp_z, "q": q, "cx": cx, "cy": cy, "g": g}


def put_back(info, label):
    q = info["q"]
    move((info["cx"], info["cy"], info["grasp_z"] + PLACE_ABOVE_GRASP), q, label + "_lower", 0.0,
         tol=0.006, rate=0.5 * JOINT_STEP)
    open_grip()
    move((info["cx"], info["cy"], info["grasp_z"] + PRE_GRASP_ABOVE_TOP + GRASP_BELOW_TOP), q,
         label + "_retreat", 1.0, tol=0.01, settle=3)


# ------------------------- main ---------------------------------------------
STATE0 = get_robot_state()
BASE_FRAME = STATE0.base_frame
EMB[0] = STATE0.embodiment
EE_POSE0 = STATE0.end_effector_poses["primary"]
HOME_QUAT = tuple(float(c) for c in to_list(EE_POSE0.quaternion_wxyz))
qw, qx, qy, qz0 = HOME_QUAT
if 1.0 - 2.0 * (qx * qx + qy * qy) > -0.9:
    HOME_QUAT = (0.0, 1.0, 0.0, 0.0)
HOME_YAW = quat_yaw_of_x_axis(HOME_QUAT)
HOME_JOINTS = [float(v) for v in to_list(STATE0.joint_positions["primary"])]

language = get_task_context().language
targets = parse_targets(language)
report["language"] = language
report["targets"] = targets
log("task: " + str(language) + " targets=" + str(targets))

video = get_video()
frames = frame_list(video)
if frames is None:
    raise ValueError("no conditioning video frames")
NF = len(frames)
report["video_frames"] = NF


def cam_obs(obs, name):
    try:
        return obs.cameras[name]
    except Exception:
        return None


GRID_CACHE = {}


def cam_grid(camobs, stride):
    """(calibration, ray grid) for this camera pose; cached because cameras are mostly static."""
    c = cam_from(camobs)
    key = (stride, round(c["pos"][0], 4), round(c["pos"][1], 4), round(c["pos"][2], 4),
           round(c["R"][0][0], 4), round(c["R"][1][1], 4), round(c["R"][2][2], 4),
           round(c["R"][0][1], 4), round(c["R"][1][2], 4))
    if key not in GRID_CACHE:
        d = depth_rows(camobs)
        GRID_CACHE[key] = (c, ray_grid(c, len(d), len(d[0]), stride))
    return GRID_CACHE[key]


def obs_points(obs, z_lo, z_hi, stride, cams=CAMS):
    out = []
    for name in cams:
        co = cam_obs(obs, name)
        if co is None:
            continue
        try:
            d = depth_rows(co)
            if d is None:
                continue
            c, grid = cam_grid(co, stride)
            out.extend(band_points(d, c, grid, z_lo, z_hi))
        except Exception as exc:
            log("points from " + name + " failed: " + str(exc)[:160])
    return out


f0 = frames[0]
co0 = cam_obs(f0, "front")
try:
    log("camobs fields " + str(repr_fields(co0)))
except Exception:
    pass
c_front, g_front = cam_grid(co0, STRIDE)
TABLE_Z = table_height(depth_rows(co0), c_front, g_front)
report["table_z"] = round(TABLE_Z, 4)
ZLO = TABLE_Z + BAND_LO
ZHI = TABLE_Z + BAND_HI
log("frames=" + str(NF) + " table_z=" + str(round(TABLE_Z, 4)))

# static tall occluders standing on the table at frame 0: footprint cells excluded
OCC = set()
allp = obs_points(f0, ZLO, TABLE_Z + 1.0, STRIDE)
cellmax = {}
cellmin = {}
cellband = {}
cellabove = {}
for p in allp:
    key = (int(math.floor(p[0] / OCC_CELL)), int(math.floor(p[1] / OCC_CELL)))
    if p[2] > cellmax.get(key, -1.0):
        cellmax[key] = p[2]
    if p[2] < cellmin.get(key, 9.0):
        cellmin[key] = p[2]
    if p[2] <= ZHI:
        cellband[key] = cellband.get(key, 0) + 1
    elif p[2] <= ZHI + 0.05:
        cellabove[key] = cellabove.get(key, 0) + 1
# a standing occluder rises from the table; the robot hangs above it
tall = set(k for k in cellband if k in cellabove and cellmin.get(k, 9.0) < ZLO + 0.02)
# grow tall cells through connected band cells (the occluder's lower faces)
for key in list(tall):
    for da in (-1, 0, 1):
        for db in (-1, 0, 1):
            OCC.add((key[0] + da, key[1] + db))
report["occluder_cells"] = len(OCC)
if tall:
    log("occluder x range " + str((min(k[0] for k in tall) * OCC_CELL, max(k[0] for k in tall) * OCC_CELL)) + " y range " + str((min(k[1] for k in tall) * OCC_CELL, max(k[1] for k in tall) * OCC_CELL)))
for name in CAMS:
    co = cam_obs(f0, name)
    if co is not None:
        cc, gg = cam_grid(co, 8)
        zz = [p[2] for p in band_points(depth_rows(co), cc, gg, -1.0, 2.0)]
        log("cam " + name + " pos " + str([round(v, 3) for v in cc["pos"]]) + " z quantiles " + str([round(quantile(zz, q), 3) for q in (0.05, 0.3, 0.5, 0.9)]))
log("static occluder cells " + str(len(OCC)) + " (band cells at frame0 " + str(len(cellband)) + ")")


def not_occ(p):
    return (int(math.floor(p[0] / OCC_CELL)), int(math.floor(p[1] / OCC_CELL))) not in OCC


def frame_pts(obs):
    return [p for p in obs_points(obs, ZLO, ZHI, STRIDE) if not_occ(p)]


# cubes from every camera, merged
raw_cubes = []
for name in CAMS:
    co = cam_obs(f0, name)
    if co is None:
        continue
    try:
        c, grid1 = cam_grid(co, 1)
        found = tidy_cubes(detect_cubes(co, c, grid1, TABLE_Z))
        for cb in found:
            cb["cam"] = name
        raw_cubes.extend(found)
    except Exception as exc:
        log("cube detection on " + name + " failed " + str(exc)[:160])
cubes = tidy_cubes(raw_cubes, False)
report["cubes"] = [{"color": cb["color"], "xy": (round(cb["xy"][0], 3), round(cb["xy"][1], 3)), "n": cb["n"]} for cb in cubes]
log("raw cubes: " + str([(cb["cam"], cb["color"], round(cb["xy"][0], 3), round(cb["xy"][1], 3), cb["n"], cb.get("rgb")) for cb in raw_cubes]))
log("cubes: " + str(report["cubes"]))
if not cubes:
    raise ValueError("no cubes detected in the first frame")


def covered_count(pts):
    covered = 0
    for cb in cubes:
        cnt = 0
        for p in pts:
            if dist2(p, cb["xy"]) < 0.04 * 0.04:
                cnt += 1
        if cnt >= 2 * MIN_TRACK_PTS:
            covered += 1
    return covered


start = None
best_cov = (-1, None)
for i in range(1, NF):
    cov = covered_count(frame_pts(frames[i]))
    if cov > best_cov[0]:
        best_cov = (cov, i)
    if cov >= len(cubes):
        start = i
        break
    if i > 300 and best_cov[0] > 0:
        break
if start is None:
    start = best_cov[1]
    log("not every cube got covered; starting at best frame " + str(start) + " covered " + str(best_cov[0]))
if start is None:
    raise ValueError("containers never covered the cubes")
T = {"pos": [cb["xy"] for cb in cubes], "vel": [(0.0, 0.0) for cb in cubes],
     "counts": [0 for cb in cubes], "color": [cb["color"] for cb in cubes]}


LANDING = {}


def add_extra_tracks(pts):
    left = [p for p in pts if min(dist2(p, q) for q in T["pos"]) > (GATE + 0.01) ** 2]
    added = 0
    for comp in grid_clusters(left, 0.008):
        if len(comp) >= 4 * MIN_TRACK_PTS:
            T["pos"].append(mean_xy(comp))
            T["vel"].append((0.0, 0.0))
            T["counts"].append(0)
            T["color"].append(None)
            LANDING[len(T["pos"]) - 1] = mean_xy(comp)
            added += 1
    return added


report["start_frame"] = start
for name in CAMS:
    log("start-frame band points from " + name + ": " + str(len(obs_points(frames[start], ZLO, ZHI, STRIDE, (name,)))))
max_mv = 0.0
low = [0] * 64
for i in range(start, NF):
    pts = frame_pts(frames[i])
    if i == start + 4:
        n_add = add_extra_tracks(pts)
        log("extra tracks " + str(n_add) + " at frame " + str(i) + "; total " + str(len(T["pos"])))
    mv = tracker_step(T, pts)
    if mv > max_mv:
        max_mv = mv
    for k in range(len(T["pos"])):
        if T["counts"][k] < MIN_TRACK_PTS:
            low[k] += 1
report["n_tracks"] = len(T["pos"])
report["video_max_step"] = round(max_mv, 4)
report["unsupported_frames"] = low[:len(T["pos"])]
log("video tracked from " + str(start) + "; max step " + str(round(max_mv, 4)) + " unsupported frames per track " + str(low[:len(T["pos"])]))
log("tracks at video end: " + str([(T["color"][k], round(T["pos"][k][0], 3), round(T["pos"][k][1], 3)) for k in range(len(T["pos"]))]))

# --- keep watching live until the containers are still -------------------------
still = 0
watched = 0
hist_mv = []
while watched < 200 and not DONE[0]:
    hold_step(HOME_JOINTS, 1.0)
    watched += 1
    obs = LAST_OBS[0]
    if obs is None or cam_obs(obs, "front") is None:
        obs = get_observation()
    mv = tracker_step(T, frame_pts(obs))
    hist_mv.append(round(mv, 4))
    if mv < 0.0008:
        still += 1
    else:
        still = 0
    if still >= 12 and watched >= 15:
        break
report["live_watch_steps"] = watched
report["live_mv"] = hist_mv
log("live watch steps " + str(watched))
log("tracks final: " + str([(T["color"][k], round(T["pos"][k][0], 3), round(T["pos"][k][1], 3), T["counts"][k]) for k in range(len(T["pos"]))]))

# --- localize every container from full-resolution depth of both cameras -------
obs = get_observation()
pts_full = [p for p in obs_points(obs, ZLO, ZHI, 1) if not_occ(p)]
geos = []
for k in range(len(T["pos"])):
    mine = []
    for p in pts_full:
        dk = dist2(p, T["pos"][k])
        if dk < GATE * GATE:
            own = True
            for j in range(len(T["pos"])):
                if j != k and dist2(p, T["pos"][j]) < dk:
                    own = False
                    break
            if own:
                mine.append(p)
    geo = None
    if len(mine) >= 15:
        top = quantile([p[2] for p in mine], 0.92)
        band = [(p[0], p[1]) for p in mine if top - TOP_BAND <= p[2] <= top + 0.01]
        if len(band) >= 8:
            ang, cx, cy, wa, wb = rect_fit(band)
            geo = {"top_z": top, "cx": cx, "cy": cy, "yaw": ang, "sides": (wa, wb), "n_top": len(band)}
    if geo is None:
        # top height filled in below from the containers that did localize
        geo = {"top_z": None, "cx": T["pos"][k][0], "cy": T["pos"][k][1], "yaw": 0.0,
               "sides": (0.0, 0.0), "n_top": 0,
               "own_top": quantile([p[2] for p in mine], 0.95) if mine else None}
        log("track " + str(k) + " fell back to the track centre")
    geos.append(geo)
good_tops = [g["top_z"] for g in geos if g["top_z"] is not None]
for g in geos:
    if g["top_z"] is None:
        if good_tops:
            g["top_z"] = quantile(good_tops, 0.5)
        elif g.get("own_top") is not None:
            g["top_z"] = g["own_top"]
        else:
            g["top_z"] = quantile([p[2] for p in pts_full], 0.95) if pts_full else ZHI
report["geos"] = [{"color": T["color"][k], "cx": round(geos[k]["cx"], 4), "cy": round(geos[k]["cy"], 4),
                   "top": round(geos[k]["top_z"], 4), "yaw": round(math.degrees(geos[k]["yaw"]), 1),
                   "sides": (round(geos[k]["sides"][0], 4), round(geos[k]["sides"][1], 4)),
                   "n_top": geos[k]["n_top"]} for k in range(len(geos))]
log("geos: " + str(report["geos"]))

# --- which unclaimed containers landed where no camera could see the table? ----
F0_VIEWS = []
for name in CAMS:
    co = cam_obs(f0, name)
    if co is None:
        continue
    try:
        F0_VIEWS.append((cam_from(co), depth_rows(co)))
    except Exception as exc:
        log("frame0 view " + name + " failed " + str(exc)[:120])


def seen_at(c, d, x, y, z):
    R = c["R"]
    wx = x - c["pos"][0]
    wy = y - c["pos"][1]
    wz = z - c["pos"][2]
    xc = R[0][0] * wx + R[1][0] * wy + R[2][0] * wz
    yc = R[0][1] * wx + R[1][1] * wy + R[2][1] * wz
    zc = R[0][2] * wx + R[1][2] * wy + R[2][2] * wz
    if zc <= 0.01:
        return False
    u = int(round(c["fx"] * xc / zc + c["cx"]))
    v = int(round(c["fy"] * yc / zc + c["cy"]))
    if v < 0 or v >= len(d) or u < 0 or u >= len(d[0]):
        return False
    meas = float(d[v][u]) * depth_scale(d)
    return meas >= zc - 0.012


def hidden_score(xy):
    n = 0
    hid = 0
    for dx in (-0.01, 0.0, 0.01):
        for dy in (-0.01, 0.0, 0.01):
            n += 1
            vis = False
            for (c, d) in F0_VIEWS:
                if seen_at(c, d, xy[0] + dx, xy[1] + dy, TABLE_Z + 0.005):
                    vis = True
                    break
            if not vis:
                hid += 1
    return float(hid) / n


HIDDEN = {}
for k in range(len(T["pos"])):
    if T["color"][k] is None:
        spot = LANDING.get(k, T["pos"][k])
        HIDDEN[k] = hidden_score(spot)
report["hidden_scores"] = dict((str(k), round(HIDDEN[k], 2)) for k in HIDDEN)
log("unclaimed containers: landing-spot hidden fraction " + str(report["hidden_scores"]))

# --- build the pick order ------------------------------------------------------
order = []
for (color, plural) in targets:
    ks = [k for k in range(len(T["color"])) if T["color"][k] == color and k not in order]
    if not ks:
        # never seen: by elimination it hides under a container no visible cube claimed
        ks = [k for k in range(len(T["color"])) if T["color"][k] is None and k not in order]
        log("no track for colour " + color + "; unclaimed candidates " + str(ks))
        if not ks:
            continue
        # most hidden landing spot first: a visible empty spot means an empty container
        best = ks[0]
        for kk in ks:
            if HIDDEN.get(kk, 0.0) > HIDDEN.get(best, 0.0):
                best = kk
        ks = [best]
    if not plural:
        ks = ks[:1]
    last = order[-1] if order else None
    while ks:
        if last is None:
            ref = (float(EE_POSE0.position[0]), float(EE_POSE0.position[1]))
        else:
            ref = (geos[last]["cx"], geos[last]["cy"])
        best = ks[0]
        for kk in ks:
            if dist2(ref, (geos[kk]["cx"], geos[kk]["cy"])) < dist2(ref, (geos[best]["cx"], geos[best]["cy"])):
                best = kk
        order.append(best)
        ks.remove(best)
        last = best
report["order"] = [(k, T["color"][k]) for k in order]
log("pick order: " + str(report["order"]) + " steps so far " + str(STEP_COUNT[0]))

report["picks"] = []
for idx in range(len(order)):
    if DONE[0]:
        break
    k = order[idx]
    info = pick_container(geos[k], "pick" + str(idx))
    report["picks"].append({"track": k, "color": T["color"][k], "held": info["held"], "g": info["g"],
                            "steps": STEP_COUNT[0]})
    if idx < len(order) - 1 and not DONE[0]:
        put_back(info, "place" + str(idx))

report["total_steps"] = STEP_COUNT[0]
result = report
