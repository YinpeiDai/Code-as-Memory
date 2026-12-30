import math

# PickHighlight v01.
# Task (from language at reset): press the button, then pick up every highlighted cube one by one,
# then press the button again.
#   1. Enumerate all table objects from the front depth image (deprojected through the public
#      camera pose/intrinsics); SAM text detection caps at 5 results, depth does not.
#   2. Identify the button among the objects (SAM "button" vote + geometry/colour cues).
#   3. Press the button while capturing a front frame every control tick; return home and keep
#      observing. Score each cube by localized colour change vs. the pre-press baseline, ignoring
#      pixels whose depth says the arm is in front of them (occlusion).
#   4. Pick each highlighted cube (top-down, yaw aligned, wrist-camera refined), lift, put it back.
#   5. Press the button again.
# Motion uses solve_ik + per-tick step() with end-effector convergence checks (move_to_pose waits
# for a joint-space convergence that the redundant arm never reaches, wasting ~100 ticks a move).

report = {"version": "v02_robust_highlight", "notes": []}


def log(*parts):
    print(" ".join(str(p) for p in parts))


def note(text):
    log("NOTE:", text)
    report["notes"].append(str(text)[:300])


def short(value, limit=600):
    try:
        text = str(value)
    except Exception:
        text = "<unprintable>"
    if len(text) > limit:
        text = text[:limit] + "...(" + str(len(text)) + " chars)"
    return text.replace("\n", " ")


def to_list(value):
    try:
        return value.tolist()
    except Exception:
        pass
    try:
        return list(value)
    except Exception:
        return value


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 0:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]


def median(values):
    return quantile(values, 0.5)


def dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


# ----------------------------------------------------------------------------------------------
# Context
# ----------------------------------------------------------------------------------------------
language = ""
try:
    language = str(get_task_context().language)
except Exception as exc:
    note("get_task_context failed: " + short(exc))
report["language"] = language
log("LANGUAGE:", language)

state0 = get_robot_state()
base_frame = state0.base_frame
embodiment = state0.embodiment
home_joints = [float(v) for v in to_list(state0.joint_positions["primary"])]
ee0 = state0.end_effector_poses["primary"]
home_pos = [float(v) for v in to_list(ee0.position)]
log("BASE_FRAME:", base_frame, "EMBODIMENT:", embodiment, "HOME_POS:", [round(v, 4) for v in home_pos])

FRONT = "front"
WRIST = "wrist"
try:
    names = [str(k) for k in get_observation().cameras.keys()]
    log("CAMERAS:", names)
    if FRONT not in names:
        for name in names:
            if "wrist" not in name and "hand" not in name:
                FRONT = name
                break
    if WRIST not in names:
        for name in names:
            if "wrist" in name or "hand" in name:
                WRIST = name
                break
except Exception as exc:
    note("camera listing failed: " + short(exc))

# ----------------------------------------------------------------------------------------------
# Quaternion helpers (wxyz)
# ----------------------------------------------------------------------------------------------


def q_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def q_norm(q):
    n = math.sqrt(sum(float(v) * float(v) for v in q))
    return tuple(float(v) / n for v in q)


def quat_to_R(q):
    w, x, y, z = q_norm(q)
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


ee_quat0 = q_norm([float(v) for v in to_list(ee0.quaternion_wxyz)])
R0 = quat_to_R(ee_quat0)
# columns of R are the local axes in the base frame
local_axes = [(R0[0][k], R0[1][k], R0[2][k]) for k in range(3)]
down_quat = ee_quat0
if min(a[2] for a in local_axes) > -0.9:
    down_quat = (0.0, 1.0, 0.0, 0.0)
    note("initial EE not pointing down; using (0,1,0,0)")
Rd = quat_to_R(down_quat)
down_axes = [(Rd[0][k], Rd[1][k], Rd[2][k]) for k in range(3)]
horizontal = [a for a in down_axes if abs(a[2]) < 0.5]
ref_h = horizontal[0] if len(horizontal) > 0 else (1.0, 0.0, 0.0)
ref_yaw = math.atan2(ref_h[1], ref_h[0])


def wrap_quarter(angle):
    quarter = math.pi / 2.0
    return ((angle + quarter / 2.0) % quarter) - quarter / 2.0


def grasp_quat_for(cube_yaw):
    delta = wrap_quarter(cube_yaw - ref_yaw)
    return q_norm(q_mul((math.cos(delta / 2.0), 0.0, 0.0, math.sin(delta / 2.0)), down_quat))


# ----------------------------------------------------------------------------------------------
# Camera reading and depth deprojection
# ----------------------------------------------------------------------------------------------


def read_camera(name):
    obs = get_observation([name])
    cam = obs.cameras[name]
    out = {"rgb": None, "depth": None, "K": None, "R": None, "t": None, "cam": cam}
    try:
        out["rgb"] = cam.rgb
    except Exception:
        pass
    try:
        out["depth"] = cam.depth
    except Exception:
        pass
    try:
        out["K"] = to_list(cam.intrinsics)
    except Exception:
        pass
    try:
        pose = cam.camera_pose
        out["R"] = quat_to_R([float(v) for v in to_list(pose.quaternion_wxyz)])
        out["t"] = [float(v) for v in to_list(pose.position)]
        out["pose_frame"] = str(pose.frame)
    except Exception:
        pass
    return out


def depth_scale(depth_rows):
    # metres expected; convert millimetres if values look like it
    sample = []
    for v in range(0, len(depth_rows), 16):
        for u in range(0, len(depth_rows[0]), 16):
            d = float(depth_rows[v][u])
            if d > 0:
                sample.append(d)
    if len(sample) > 0 and median(sample) > 20.0:
        return 0.001
    return 1.0


def deproject_all(depth, K, R, t, scale):
    fx = float(K[0][0])
    fy = float(K[1][1])
    cx = float(K[0][2])
    cy = float(K[1][2])
    H = len(depth)
    W = len(depth[0])
    out = []
    for v in range(H):
        row = depth[v]
        yn = (v + 0.5 - cy) / fy
        orow = []
        for u in range(W):
            d = float(row[u]) * scale
            if not (d > 0.0 and d < 10.0):
                orow.append(None)
                continue
            xn = (u + 0.5 - cx) / fx
            pcx = xn * d
            pcy = yn * d
            orow.append((R[0][0] * pcx + R[0][1] * pcy + R[0][2] * d + t[0],
                         R[1][0] * pcx + R[1][1] * pcy + R[1][2] * d + t[1],
                         R[2][0] * pcx + R[2][1] * pcy + R[2][2] * d + t[2]))
        out.append(orow)
    return out


def estimate_table_z(xyz, min_x):
    zs = []
    for v in range(0, len(xyz), 4):
        for u in range(0, len(xyz[0]), 4):
            p = xyz[v][u]
            if p is not None and p[0] > min_x and abs(p[2]) < 0.3:
                zs.append(p[2])
    if len(zs) == 0:
        return 0.0
    zs.sort()
    return zs[int(len(zs) * 0.4)]


def find_objects(xyz, table_z, min_h, max_h, min_x, link, min_pix):
    H = len(xyz)
    W = len(xyz[0])
    mask = [[False] * W for v in range(H)]
    for v in range(H):
        for u in range(W):
            p = xyz[v][u]
            if p is None:
                continue
            h = p[2] - table_z
            if min_h < h < max_h and p[0] > min_x:
                mask[v][u] = True
    seen = [[False] * W for v in range(H)]
    comps = []
    for v0 in range(H):
        for u0 in range(W):
            if not mask[v0][u0] or seen[v0][u0]:
                continue
            stack = [(v0, u0)]
            seen[v0][u0] = True
            pix = []
            while len(stack) > 0:
                v, u = stack.pop()
                pix.append((v, u))
                p = xyz[v][u]
                for dv, du in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nv = v + dv
                    nu = u + du
                    if 0 <= nv < H and 0 <= nu < W and mask[nv][nu] and not seen[nv][nu]:
                        q = xyz[nv][nu]
                        if abs(q[0] - p[0]) + abs(q[1] - p[1]) + abs(q[2] - p[2]) < link:
                            seen[nv][nu] = True
                            stack.append((nv, nu))
            if len(pix) >= min_pix:
                comps.append(pix)
    return comps


def min_area_rect(xy):
    best = None
    for step_index in range(30):
        angle = math.radians(step_index * 3.0)
        ca = math.cos(angle)
        sa = math.sin(angle)
        us = [x * ca + y * sa for (x, y) in xy]
        vs = [-x * sa + y * ca for (x, y) in xy]
        u0 = quantile(us, 0.005)
        u1 = quantile(us, 0.995)
        v0 = quantile(vs, 0.005)
        v1 = quantile(vs, 0.995)
        area = (u1 - u0) * (v1 - v0)
        if best is None or area < best[0]:
            best = (area, angle, u0, u1, v0, v1)
    area, angle, u0, u1, v0, v1 = best
    um = 0.5 * (u0 + u1)
    vm = 0.5 * (v0 + v1)
    ca = math.cos(angle)
    sa = math.sin(angle)
    return (um * ca - vm * sa, um * sa + vm * ca, angle, u1 - u0, v1 - v0)


def object_geometry(pix, xyz, rgb_rows, table_z):
    pts = [xyz[v][u] for (v, u) in pix]
    zs = [p[2] for p in pts]
    top = quantile(zs, 0.97)
    top_xy = [(p[0], p[1]) for p in pts if p[2] > top - 0.006]
    if len(top_xy) < 10:
        top_xy = [(p[0], p[1]) for p in pts]
    cx, cy, yaw, su, sv = min_area_rect(top_xy)
    fx0, fy0, fyaw, fu, fv = min_area_rect([(p[0], p[1]) for p in pts])
    sat = 0.0
    mean_rgb = [0.0, 0.0, 0.0]
    if rgb_rows is not None:
        total = 0.0
        for (v, u) in pix:
            px = rgb_rows[v][u]
            r = float(px[0])
            g = float(px[1])
            b = float(px[2])
            mx = max(r, g, b)
            mn = min(r, g, b)
            total += (mx - mn) / max(1.0, mx)
            mean_rgb[0] += r
            mean_rgb[1] += g
            mean_rgb[2] += b
        sat = total / max(1, len(pix))
        mean_rgb = [c / max(1, len(pix)) for c in mean_rgb]
    us = [u for (v, u) in pix]
    vs = [v for (v, u) in pix]
    return {"cx": cx, "cy": cy, "yaw": yaw, "su": su, "sv": sv, "top": top, "height": top - table_z,
            "foot": max(fu, fv), "foot_min": min(fu, fv), "ntop": len(top_xy), "n": len(pix), "sat": sat,
            "rgb": [int(c) for c in mean_rgb], "box": (min(us), min(vs), max(us), max(vs)),
            "mean_xy": (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))}


def kmeans_split(pix, xyz, k):
    pts = [xyz[v][u] for (v, u) in pix]
    # deterministic init: spread along the principal x/y extent
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    axis = 0 if span_x >= span_y else 1
    ranked = sorted((pts[i][axis], i) for i in range(len(pts)))
    centers = []
    for j in range(k):
        idx = ranked[int((j + 0.5) * len(ranked) / k)][1]
        centers.append((pts[idx][0], pts[idx][1]))
    assign = [0] * len(pts)
    for iteration in range(12):
        for i, p in enumerate(pts):
            best = 0
            best_d = None
            for j, c in enumerate(centers):
                d = (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2
                if best_d is None or d < best_d:
                    best_d = d
                    best = j
            assign[i] = best
        new_centers = []
        for j in range(k):
            members = [pts[i] for i in range(len(pts)) if assign[i] == j]
            if len(members) == 0:
                new_centers.append(centers[j])
            else:
                new_centers.append((sum(m[0] for m in members) / len(members),
                                    sum(m[1] for m in members) / len(members)))
        centers = new_centers
    groups = [[] for j in range(k)]
    for i in range(len(pix)):
        groups[assign[i]].append(pix[i])
    return [g for g in groups if len(g) > 0]


def scan_objects(camera, max_h=0.08, min_x=0.12):
    data = read_camera(camera)
    if data["depth"] is None or data["K"] is None or data["R"] is None:
        note("camera %s lacks depth/intrinsics/pose" % camera)
        return None
    depth_rows = to_list(data["depth"])
    try:
        if len(depth_rows[0][0]) == 1:
            depth_rows = [[d[0] for d in row] for row in depth_rows]
    except Exception:
        pass
    scale = depth_scale(depth_rows)
    xyz = deproject_all(depth_rows, data["K"], data["R"], data["t"], scale)
    table_z = estimate_table_z(xyz, min_x)
    rgb_rows = None
    try:
        rgb_rows = to_list(data["rgb"])
    except Exception:
        rgb_rows = None
    comps = find_objects(xyz, table_z, 0.006, max_h, min_x, 0.012, 15)
    objects = []
    for pix in comps:
        objects.append({"pix": pix, "geo": object_geometry(pix, xyz, rgb_rows, table_z)})
    return {"objects": objects, "table_z": table_z, "xyz": xyz, "rgb": rgb_rows, "depth": depth_rows,
            "scale": scale, "data": data}


# ----------------------------------------------------------------------------------------------
# SAM helpers (only used as a vote for the button and as a fallback)
# ----------------------------------------------------------------------------------------------


def seg_candidates(camera, prompt):
    out = []
    try:
        found = segment_text(camera, prompt)
    except Exception as exc:
        note("segment_text raised: " + short(exc, 200))
        return out
    try:
        items = list(found.segmentations)
    except Exception:
        items = []
    for cand in items:
        try:
            box = [float(v) for v in to_list(cand.box_xyxy)]
        except Exception:
            continue
        try:
            score = float(cand.score)
        except Exception:
            score = 0.0
        out.append({"cand": cand, "box": box, "score": score})
    log("SEG", camera, prompt, [(round(c["score"], 3), [int(v) for v in c["box"]]) for c in out])
    return out


def frac_in_box(pix, box, margin=1.0):
    inside = 0
    for (v, u) in pix:
        if box[0] - margin <= u <= box[2] + margin and box[1] - margin <= v <= box[3] + margin:
            inside += 1
    return float(inside) / max(1, len(pix))


# ----------------------------------------------------------------------------------------------
# 1) Scene scan
# ----------------------------------------------------------------------------------------------
scene = scan_objects(FRONT)
if scene is None:
    raise ValueError("front camera depth unavailable; cannot enumerate objects")
table_z = scene["table_z"]
objects = scene["objects"]
log("TABLE_Z:", round(table_z, 4), "N_OBJECTS:", len(objects))
for i, o in enumerate(objects):
    g = o["geo"]
    log("OBJ", i, "box", g["box"], "n", g["n"], "xy", round(g["cx"], 4), round(g["cy"], 4),
        "top", round(g["top"], 4), "su/sv", round(g["su"], 4), round(g["sv"], 4), "foot",
        round(g["foot"], 4), "sat", round(g["sat"], 3), "rgb", g["rgb"], "yaw", round(math.degrees(g["yaw"]), 1))

# button vote from SAM
button_votes = [0.0] * len(objects)
for prompt in ("button", "round button", "white button"):
    for c in seg_candidates(FRONT, prompt):
        for i, o in enumerate(objects):
            f = frac_in_box(o["pix"], c["box"])
            if f > 0.5:
                button_votes[i] = max(button_votes[i], c["score"] + 0.05)
cube_votes = [0.0] * len(objects)
for c in seg_candidates(FRONT, "cube"):
    for i, o in enumerate(objects):
        if frac_in_box(o["pix"], c["box"]) > 0.6:
            cube_votes[i] = max(cube_votes[i], c["score"])

med_top = median([o["geo"]["top"] for o in objects]) if len(objects) > 0 else 0.04
med_foot = median([o["geo"]["foot"] for o in objects]) if len(objects) > 0 else 0.045
med_sat = median([o["geo"]["sat"] for o in objects]) if len(objects) > 0 else 0.3
button_scores = []
for i, o in enumerate(objects):
    g = o["geo"]
    s = 0.0
    max_vote = max(button_votes) if len(button_votes) > 0 else 0.0
    if max_vote > 0 and button_votes[i] >= max_vote - 1e-9:
        s += 1.5
    elif button_votes[i] > 0:
        s += 0.5
    if g["foot"] > 1.3 * med_foot:
        s += 1.0
    if abs(g["top"] - med_top) > 0.005:
        s += 0.5
    if g["sat"] < 0.5 * med_sat:
        s += 1.0
    if cube_votes[i] > 0.5:
        s -= 1.0
    button_scores.append(s)
button_index = None
if len(objects) > 0:
    best = max(button_scores)
    if best >= 1.5:
        button_index = button_scores.index(best)
log("BUTTON_SCORES:", [round(s, 2) for s in button_scores], "votes", [round(v, 3) for v in button_votes],
    "cube_votes", [round(v, 3) for v in cube_votes], "-> button", button_index)
if button_index is None:
    raise ValueError("button not identified")
button = objects[button_index]
bg = button["geo"]
# cap centre: highest points of the button
bpts = [scene["xyz"][v][u] for (v, u) in button["pix"]]
cap = [p for p in bpts if p[2] > bg["top"] - 0.006]
button_xy = (sum(p[0] for p in cap) / len(cap), sum(p[1] for p in cap) / len(cap))
button_top = bg["top"]
log("BUTTON:", [round(v, 4) for v in button_xy], "cap_top", round(button_top, 4), "ncap", len(cap))

# cubes: remaining objects with cube-like geometry; split merged blobs
cube_list = []
others = [o for i, o in enumerate(objects) if i != button_index]
ref_size = median([max(o["geo"]["su"], o["geo"]["sv"]) for o in others]) if len(others) > 0 else 0.04
ref_top = median([o["geo"]["top"] for o in others]) if len(others) > 0 else 0.04
for o in others:
    g = o["geo"]
    area_ratio = (g["su"] * g["sv"]) / max(1e-6, ref_size * ref_size)
    if area_ratio > 1.6 and g["n"] > 30:
        k = min(4, int(round(area_ratio)))
        parts = kmeans_split(o["pix"], scene["xyz"], k)
        note("splitting merged object at %s into %d" % (str(g["box"]), len(parts)))
        for part in parts:
            pg = object_geometry(part, scene["xyz"], scene["rgb"], table_z)
            cube_list.append({"pix": part, "geo": pg})
        continue
    if g["height"] < 0.4 * (ref_top - table_z) or g["height"] > 2.0 * (ref_top - table_z) + 0.01:
        log("SKIP non-cube object", g["box"], "height", round(g["height"], 4))
        continue
    cube_list.append(o)
cubes = cube_list
for i, c in enumerate(cubes):
    c["id"] = i
log("N_CUBES:", len(cubes))
report["cubes"] = [{"id": c["id"], "xy": (round(c["geo"]["cx"], 4), round(c["geo"]["cy"], 4)),
                    "top": round(c["geo"]["top"], 4), "box": c["geo"]["box"]} for c in cubes]
report["button"] = {"xy": (round(button_xy[0], 4), round(button_xy[1], 4)), "top": round(button_top, 4)}
if len(cubes) == 0:
    raise ValueError("no cubes found")

# ----------------------------------------------------------------------------------------------
# 2) Per-cube pixel sets for highlight analysis (front camera, image coordinates)
# ----------------------------------------------------------------------------------------------
IMG_H = len(scene["xyz"])
IMG_W = len(scene["xyz"][0])
label = [[-1] * IMG_W for v in range(IMG_H)]
for i, c in enumerate(cubes):
    for (v, u) in c["pix"]:
        label[v][u] = i
blocked = [[False] * IMG_W for v in range(IMG_H)]
for o in objects:
    for (v, u) in o["pix"]:
        for dv in (-1, 0, 1):
            for du in (-1, 0, 1):
                nv = v + dv
                nu = u + du
                if 0 <= nv < IMG_H and 0 <= nu < IMG_W:
                    blocked[nv][nu] = True
for (v, u) in button["pix"]:
    for dv in range(-4, 5):
        for du in range(-4, 5):
            nv = v + dv
            nu = u + du
            if 0 <= nv < IMG_H and 0 <= nu < IMG_W:
                blocked[nv][nu] = True
win_x0 = IMG_W
win_y0 = IMG_H
win_x1 = 0
win_y1 = 0
cube_sets = []
for i, c in enumerate(cubes):
    inner = list(c["pix"])
    ring_set = set()
    for (v, u) in c["pix"]:
        for dv in range(-4, 5):
            for du in range(-4, 5):
                nv = v + dv
                nu = u + du
                if 0 <= nv < IMG_H and 0 <= nu < IMG_W and not blocked[nv][nu]:
                    ring_set.add((nv, nu))
    ring = sorted(ring_set)
    cube_sets.append((inner, ring))
    for (v, u) in inner + ring:
        win_x0 = min(win_x0, u)
        win_y0 = min(win_y0, v)
        win_x1 = max(win_x1, u + 1)
        win_y1 = max(win_y1, v + 1)
log("WINDOW:", win_x0, win_y0, win_x1, win_y1)
base_rgb = scene["rgb"]
base_depth = scene["depth"]
depth_s = scene["scale"]

# ----------------------------------------------------------------------------------------------
# 3) Motion primitives
# ----------------------------------------------------------------------------------------------
STEP_LIMIT = 1500
steps_used = [0]
terminated = [False]
use_step = [True]
frames_stats = []  # per captured tick: list of per-cube tuples
capture_phase = ["none"]
COLOR_THR = 30
OCC_THR = 0.02


def current_joints():
    return [float(v) for v in to_list(get_robot_state().joint_positions["primary"])]


def ee_position():
    return [float(v) for v in to_list(get_robot_state().end_effector_poses["primary"].position)]


def gripper_value():
    try:
        return float(get_robot_state().gripper_positions["primary"])
    except Exception:
        return None


def make_action(q, grip):
    cmd = None
    try:
        cmd = ArmCommand("joint_position", list(q), gripper_position=float(grip), embodiment=embodiment)
    except Exception:
        cmd = ArmCommand("joint_position", list(q), gripper_position=float(grip))
    try:
        return RobotAction({"primary": cmd})
    except Exception:
        return RobotAction(arms={"primary": cmd})


def check_terminal(res):
    for flag in range(2):
        try:
            if flag == 0 and bool(res.terminated):
                terminated[0] = True
            if flag == 1 and bool(res.truncated):
                terminated[0] = True
        except Exception:
            pass


def capture_frame():
    try:
        data = read_camera(FRONT)
    except Exception as exc:
        note("capture failed: " + short(exc, 200))
        return
    try:
        rgb_win = data["rgb"][win_y0:win_y1, win_x0:win_x1].tolist()
        dep_win = data["depth"][win_y0:win_y1, win_x0:win_x1].tolist()
    except Exception:
        try:
            rgb_full = to_list(data["rgb"])
            dep_full = to_list(data["depth"])
            rgb_win = [row[win_x0:win_x1] for row in rgb_full[win_y0:win_y1]]
            dep_win = [row[win_x0:win_x1] for row in dep_full[win_y0:win_y1]]
        except Exception as exc:
            note("capture crop failed: " + short(exc, 200))
            return
    stats = []
    for i in range(len(cubes)):
        inner, ring = cube_sets[i]
        per = []
        for group in (inner, ring):
            valid = 0
            changed = 0
            raw_changed = 0
            abs_total = 0.0
            signed = 0.0
            for (v, u) in group:
                d = dep_win[v - win_y0][u - win_x0]
                try:
                    d = float(d) * depth_s
                except Exception:
                    d = float(d[0]) * depth_s
                b = float(base_depth[v][u]) * depth_s
                px = rgb_win[v - win_y0][u - win_x0]
                bp = base_rgb[v][u]
                diff = abs(int(px[0]) - int(bp[0])) + abs(int(px[1]) - int(bp[1])) + abs(int(px[2]) - int(bp[2]))
                if diff > COLOR_THR or abs(d - b) > 0.005:
                    raw_changed += 1
                if d < b - OCC_THR:
                    continue
                valid += 1
                abs_total += diff
                if diff > COLOR_THR:
                    changed += 1
                    signed += (int(px[0]) + int(px[1]) + int(px[2])) - (int(bp[0]) + int(bp[1]) + int(bp[2]))
            n = max(1, len(group))
            per.append((float(valid) / n, float(changed) / max(1, valid), signed / max(1, changed) / 3.0,
                        float(raw_changed) / n, abs_total / max(1, valid)))
        stats.append(per)
    frames_stats.append({"phase": capture_phase[0], "tick": steps_used[0], "stats": stats})


def tick(q, grip, capture):
    if terminated[0] or steps_used[0] >= STEP_LIMIT - 2:
        return False
    res = step(make_action(q, grip))
    steps_used[0] += 1
    ok = True
    try:
        ok = bool(res.ok)
    except Exception:
        ok = True
    if not ok:
        try:
            note("step not ok: " + short(res.error, 300))
        except Exception:
            note("step not ok")
    check_terminal(res)
    if capture:
        capture_frame()
    return ok


def solve(position, quat):
    target = Pose(tuple(float(v) for v in position), tuple(quat), base_frame)
    try:
        ik = solve_ik(target)
    except Exception as exc:
        note("solve_ik raised: " + short(exc, 200))
        return None
    try:
        if not bool(ik.ok):
            note("solve_ik failed: " + short(ik.error, 200))
            return None
        return [float(v) for v in to_list(ik.joint_positions)]
    except Exception as exc:
        note("solve_ik result unreadable: " + short(exc, 200))
        return None


def reach_fallback(position, quat, label_text, tolerance, capture=False):
    target = Pose(tuple(float(v) for v in position), tuple(quat), base_frame)
    for cap in (40, 120):
        if terminated[0]:
            return False
        try:
            res = move_to_pose(target, tolerance=0.01, max_steps=cap)
        except Exception as exc:
            note("move_to_pose raised: " + short(exc, 200))
            return False
        steps = 0
        try:
            steps = int(res.steps_executed)
        except Exception:
            steps = 0
        steps_used[0] += steps
        check_terminal(res)
        if steps > 0:
            break
    if capture:
        capture_frame()
    d = dist3(ee_position(), position)
    log("REACH_FB", label_text, "dist", round(d, 4), "steps", steps_used[0])
    return d < max(0.02, tolerance)


def reach(position, quat, grip, label_text, tolerance=0.006, rad_per_tick=0.05, settle=8, capture=False):
    if terminated[0]:
        return False
    start = steps_used[0]
    if use_step[0]:
        goal = solve(position, quat)
        if goal is not None:
            try:
                cur = current_joints()
                delta = max(abs(goal[k] - cur[k]) for k in range(7))
                n = max(1, int(math.ceil(delta / rad_per_tick)))
                for k in range(1, n + 1):
                    q = [cur[j] + (goal[j] - cur[j]) * k / n for j in range(7)]
                    if not tick(q, grip, capture):
                        break
                d = dist3(ee_position(), position)
                s = 0
                while d > tolerance and s < settle and not terminated[0]:
                    tick(goal, grip, capture)
                    s += 1
                    d = dist3(ee_position(), position)
                log("REACH", label_text, "dist", round(d, 4), "ticks", steps_used[0] - start, "total", steps_used[0],
                    "term", terminated[0])
                return d < max(0.015, 2.5 * tolerance)
            except Exception as exc:
                note("step-based reach failed (" + label_text + "): " + short(exc, 300))
                use_step[0] = False
    return reach_fallback(position, quat, label_text, tolerance, capture)


def hold(grip, ticks, capture=False):
    try:
        q = current_joints()
    except Exception:
        return
    for k in range(ticks):
        if terminated[0]:
            return
        if use_step[0]:
            try:
                tick(q, grip, capture)
                continue
            except Exception as exc:
                note("hold step failed: " + short(exc, 200))
                use_step[0] = False
        return


def gripper(open_it, label_text):
    if terminated[0]:
        return
    try:
        res = open_gripper() if open_it else close_gripper()
    except Exception as exc:
        note("gripper raised: " + short(exc, 200))
        return
    steps = 0
    try:
        steps = int(res.steps_executed)
    except Exception:
        steps = 0
    steps_used[0] += steps
    check_terminal(res)
    log("GRIPPER", label_text, "steps", steps, "total", steps_used[0], "value", gripper_value())


def press_button(label_text, capture):
    hover = (button_xy[0], button_xy[1], button_top + 0.07)
    press = (button_xy[0], button_xy[1], button_top - 0.015)
    gripper(False, label_text + "_close")
    capture_phase[0] = "pre"
    reach(hover, down_quat, 0.0, label_text + "_hover", tolerance=0.006, capture=capture)
    if capture:
        hold(0.0, 2, capture=True)
    capture_phase[0] = "press"
    reach(press, down_quat, 0.0, label_text + "_down", tolerance=0.004, rad_per_tick=0.03, settle=4,
          capture=capture)
    log("PRESS_DEPTH", label_text, [round(v, 4) for v in ee_position()])
    hold(0.0, 3, capture=capture)
    capture_phase[0] = "post"
    reach(hover, down_quat, 0.0, label_text + "_up", tolerance=0.01, rad_per_tick=0.04, settle=2,
          capture=capture)


# ----------------------------------------------------------------------------------------------
# 4) Press the button, observing
# ----------------------------------------------------------------------------------------------
press_button("press1", True)
# return to the exact home joint configuration (the baseline image was taken there)
capture_phase[0] = "return"
start_return = steps_used[0]
try:
    cur = current_joints()
    delta = max(abs(home_joints[k] - cur[k]) for k in range(7))
    n_return = max(1, int(math.ceil(delta / 0.05)))
    for k in range(1, n_return + 1):
        if terminated[0]:
            break
        tick([cur[j] + (home_joints[j] - cur[j]) * k / n_return for j in range(7)], 0.0, True)
except Exception as exc:
    note("joint return home failed: " + short(exc, 200))
    reach(home_pos, down_quat, 0.0, "home_observe_fb", tolerance=0.008, settle=6, capture=True)
log("RETURN ticks", steps_used[0] - start_return, "dist", round(dist3(ee_position(), home_pos), 4))


def frame_score(per, phase="post"):
    # while the arm is parked at its (baseline) home pose nothing robot-related can differ from the
    # baseline, so any colour or depth change counts; elsewhere only unoccluded colour change counts
    best = 0.0
    for (valid, changed, signed, raw_changed, mean_abs) in per:
        if phase == "hold":
            best = max(best, raw_changed)
        if valid >= 0.6:
            best = max(best, changed)
    return best


def frame_soft(per):
    best = 0.0
    for (valid, changed, signed, raw_changed, mean_abs) in per:
        if valid >= 0.6:
            best = max(best, mean_abs)
    return best


seen_any = False
quiet = 0
hold_ticks = 0
for k in range(110):
    if terminated[0]:
        break
    if dist3(ee_position(), home_pos) < 0.01:
        capture_phase[0] = "hold"
        hold_ticks += 1
    else:
        capture_phase[0] = "return"
    if use_step[0]:
        try:
            tick(home_joints, 0.0, True)
        except Exception as exc:
            note("observation tick failed: " + short(exc, 200))
            use_step[0] = False
    if not use_step[0]:
        # sparse fallback: advance time with the joint servo, observe after each call
        try:
            res = move_to_joints(home_joints, tolerance=0.002, max_steps=2)
            n_steps = int(res.steps_executed)
            steps_used[0] += n_steps
            check_terminal(res)
            capture_frame()
            if n_steps == 0 and k > 5:
                break
        except Exception as exc:
            note("fallback observation failed: " + short(exc, 200))
            break
    if len(frames_stats) == 0:
        break
    last = frames_stats[len(frames_stats) - 1]["stats"]
    active = max(frame_score(per, capture_phase[0]) for per in last)
    if active > 0.15:
        seen_any = True
        quiet = 0
    else:
        quiet += 1
    if seen_any and quiet >= 4 and hold_ticks >= 8:
        break
    if not seen_any and hold_ticks >= 50:
        break
log("OBSERVE_DONE ticks", steps_used[0], "frames", len(frames_stats), "seen_any", seen_any, "hold_ticks", hold_ticks)

# ----------------------------------------------------------------------------------------------
# 5) Score cubes
# ----------------------------------------------------------------------------------------------


def digit(x):
    d = int(x * 9.99)
    return str(max(0, min(9, d)))


scores = []
onsets = []
soft_scores = []
for i in range(len(cubes)):
    pre_vals = []
    post_vals = []
    post_ticks = []
    soft_pre = []
    soft_post = []
    for f in frames_stats:
        s = frame_score(f["stats"][i], f["phase"])
        if f["phase"] == "pre":
            pre_vals.append(s)
            soft_pre.append(frame_soft(f["stats"][i]))
        else:
            post_vals.append(s)
            post_ticks.append(f["tick"])
            soft_post.append(frame_soft(f["stats"][i]))
    soft_sorted = sorted(soft_post, reverse=True)
    soft = soft_sorted[1] if len(soft_sorted) >= 2 else (soft_sorted[0] if len(soft_sorted) == 1 else 0.0)
    soft_scores.append(max(0.0, soft - (max(soft_pre) if len(soft_pre) > 0 else 0.0)))
    ordered = sorted(post_vals, reverse=True)
    if len(ordered) >= 2:
        post = ordered[1]
    elif len(ordered) == 1:
        post = ordered[0]
    else:
        post = 0.0
    pre = max(pre_vals) if len(pre_vals) > 0 else 0.0
    score = max(0.0, post - 0.5 * pre)
    onset = None
    for j in range(len(post_vals)):
        if post_vals[j] >= max(0.15, 0.5 * post):
            onset = post_ticks[j]
            break
    scores.append(score)
    onsets.append(onset)
    log("CUBE", i, "xy", round(cubes[i]["geo"]["cx"], 3), round(cubes[i]["geo"]["cy"], 3), "score", round(score, 3),
        "pre", round(pre, 3), "onset", onset, "soft", round(soft_scores[i], 2))
    log("  inner_changed", "".join(digit(f["stats"][i][0][1]) if f["stats"][i][0][0] >= 0.6 else "." for f in frames_stats))
    log("  ring_changed ", "".join(digit(f["stats"][i][1][1]) if f["stats"][i][1][0] >= 0.6 else "." for f in frames_stats))
    log("  inner_valid  ", "".join(digit(f["stats"][i][0][0]) for f in frames_stats))
    log("  inner_raw    ", "".join(digit(f["stats"][i][0][3]) for f in frames_stats))
    log("  inner_abs    ", [int(f["stats"][i][0][4]) for f in frames_stats])
    log("  inner_signed ", [int(f["stats"][i][0][2]) for f in frames_stats if f["stats"][i][0][1] > 0.3][:12])
log("PHASES", "".join(f["phase"][0] for f in frames_stats))

selected = []
top_score = max(scores) if len(scores) > 0 else 0.0
if top_score >= 0.3:
    selected = [i for i in range(len(cubes)) if scores[i] >= max(0.15, 0.4 * top_score)]
elif top_score >= 0.08:
    selected = [i for i in range(len(cubes)) if scores[i] >= 0.5 * top_score]
    note("weak highlight evidence (top %.3f); using relative threshold" % top_score)
else:
    # subtle highlight: fall back to mean absolute colour difference, largest-gap split
    top_soft = max(soft_scores) if len(soft_scores) > 0 else 0.0
    note("no thresholded highlight evidence (top %.3f); soft scores top %.2f" % (top_score, top_soft))
    ranked = sorted([(soft_scores[i], i) for i in range(len(cubes))], reverse=True)
    values = [r[0] for r in ranked] + [0.0]
    best_gap = -1.0
    best_k = 1
    for k in range(1, len(values)):
        gap = values[k - 1] - values[k]
        if gap > best_gap:
            best_gap = gap
            best_k = k
    selected = [ranked[k][1] for k in range(best_k)]

# order: by onset, ties (within 3 ticks) by travel distance
remaining = list(selected)
ordered_sel = []
cur_xy = (home_pos[0], home_pos[1])
while len(remaining) > 0:
    earliest = min((onsets[i] if onsets[i] is not None else 10 ** 6) for i in remaining)
    group = [i for i in remaining if (onsets[i] if onsets[i] is not None else 10 ** 6) <= earliest + 3]
    best = None
    best_d = None
    for i in group:
        d = math.hypot(cubes[i]["geo"]["cx"] - cur_xy[0], cubes[i]["geo"]["cy"] - cur_xy[1])
        if best_d is None or d < best_d:
            best_d = d
            best = i
    ordered_sel.append(best)
    remaining.remove(best)
    cur_xy = (cubes[best]["geo"]["cx"], cubes[best]["geo"]["cy"])
selected = ordered_sel
log("SELECTED:", selected, "scores", [round(s, 3) for s in scores])
report["scores"] = [round(s, 3) for s in scores]
report["soft_scores"] = [round(s, 2) for s in soft_scores]
report["onsets"] = onsets
report["selected"] = selected
report["observe_frames"] = len(frames_stats)

# ----------------------------------------------------------------------------------------------
# 6) Pick each highlighted cube
# ----------------------------------------------------------------------------------------------


def refine_with_wrist(cx, cy):
    wscene = scan_objects(WRIST, max_h=0.07, min_x=0.12)
    if wscene is None:
        return None
    best = None
    for o in wscene["objects"]:
        g = o["geo"]
        d = math.hypot(g["cx"] - cx, g["cy"] - cy)
        if d < 0.025 and 0.025 < max(g["su"], g["sv"]) < 0.07 and (best is None or d < best[0]):
            best = (d, g)
    if best is None:
        return None
    return best[1]


picks = []
HOVER_DZ = 0.10
LIFT_DZ = 0.10
gripper(True, "open_for_picks")
for pick_index, cube_id in enumerate(selected):
    if terminated[0]:
        note("terminated before pick %d" % pick_index)
        break
    if steps_used[0] > STEP_LIMIT - 200:
        note("step budget low before pick %d" % pick_index)
        break
    g = cubes[cube_id]["geo"]
    entry = {"cube": cube_id, "start": steps_used[0]}
    cx = g["cx"]
    cy = g["cy"]
    yaw = g["yaw"]
    top = g["top"]
    height = max(0.01, top - table_z)
    hover_z = top + HOVER_DZ
    quat = grasp_quat_for(yaw)
    reach((cx, cy, hover_z), quat, 1.0, "hover_%d" % pick_index, tolerance=0.006)
    refined = None
    try:
        refined = refine_with_wrist(cx, cy)
    except Exception as exc:
        note("wrist refine raised: " + short(exc, 200))
    if refined is not None:
        log("  REFINED", round(refined["cx"], 4), round(refined["cy"], 4), "yaw", round(math.degrees(refined["yaw"]), 1),
            "from", round(cx, 4), round(cy, 4), round(math.degrees(yaw), 1), "ntop", refined["ntop"])
        cx = refined["cx"]
        cy = refined["cy"]
        if refined["ntop"] >= 30:
            yaw = refined["yaw"]
        quat = grasp_quat_for(yaw)
        entry["refined"] = True
        reach((cx, cy, hover_z), quat, 1.0, "hover_aligned_%d" % pick_index, tolerance=0.005)
    grasp_z = max(top - min(0.5 * height, 0.02), table_z + 0.008)
    reach((cx, cy, grasp_z), quat, 1.0, "descend_%d" % pick_index, tolerance=0.004, rad_per_tick=0.035, settle=6)
    gripper(False, "close_%d" % pick_index)
    width = gripper_value()
    if width is not None and width < 0.1 and not terminated[0]:
        note("missed cube %d (gripper %.3f); retrying once" % (cube_id, width))
        gripper(True, "reopen_%d" % pick_index)
        reach((cx, cy, hover_z), quat, 1.0, "retry_hover_%d" % pick_index, tolerance=0.006)
        refined = None
        try:
            refined = refine_with_wrist(cx, cy)
        except Exception:
            refined = None
        if refined is not None:
            cx = refined["cx"]
            cy = refined["cy"]
            if refined["ntop"] >= 30:
                yaw = refined["yaw"]
            quat = grasp_quat_for(yaw)
        reach((cx, cy, grasp_z), quat, 1.0, "retry_descend_%d" % pick_index, tolerance=0.004, rad_per_tick=0.035,
              settle=6)
        gripper(False, "retry_close_%d" % pick_index)
        width = gripper_value()
    entry["width"] = width
    reach((cx, cy, grasp_z + LIFT_DZ), quat, 0.0, "lift_%d" % pick_index, tolerance=0.01, rad_per_tick=0.04, settle=3)
    entry["width_lifted"] = gripper_value()
    if terminated[0]:
        entry["result"] = "terminated_after_lift"
        picks.append(entry)
        break
    reach((cx, cy, grasp_z + 0.004), quat, 0.0, "lower_%d" % pick_index, tolerance=0.006, rad_per_tick=0.04,
          settle=3)
    gripper(True, "release_%d" % pick_index)
    reach((cx, cy, hover_z), quat, 1.0, "retreat_%d" % pick_index, tolerance=0.015, settle=2)
    entry["result"] = "done"
    entry["ticks"] = steps_used[0] - entry["start"]
    picks.append(entry)
    log("PICK_DONE", entry)
report["picks"] = picks

# ----------------------------------------------------------------------------------------------
# 7) Press the button again to stop
# ----------------------------------------------------------------------------------------------
if not terminated[0]:
    press_button("press2", False)
    hold(0.0, 3, capture=False)
report["steps_used"] = steps_used[0]
report["terminated_seen"] = terminated[0]
log("REPORT:", report)
result = report
