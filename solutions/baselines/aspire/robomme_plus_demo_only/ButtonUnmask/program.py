import math

# ButtonUnmask (RoboMME-Plus).
# Mechanism here: the cubes are NOT in the conditioning video. They appear on the table in
# timed waves during execution and are covered by white containers a few dozen ticks later;
# a wave can repeat. So the program holds the arm still at its start pose (the wrist camera
# then looks straight down at the whole table), watches every few ticks, tracks every
# coloured cube blob, and records which cubes vanish (= got covered). When no new cube has
# appeared for a quiet period after the last cover, it presses the button and lifts the
# containers that sit on the remembered positions of the named cubes, in instruction order.

REPORT = {"log": [], "errors": []}


def log(*parts):
    text = " ".join(str(part) for part in parts)
    print(text)
    if len(REPORT["log"]) < 400:
        REPORT["log"].append(text[:400])


def note_error(where, exc):
    text = where + ": " + str(exc)[:300]
    print("ERROR", text)
    if len(REPORT["errors"]) < 60:
        REPORT["errors"].append(text)


# ----------------------------------------------------------------------------- tunables (generic)

OBS_CAM = "wrist"          # overhead view from the start pose; front is the fallback
ALT_CAM = "front"
WAIT_TICKS = 3             # ticks advanced between two observations
QUIET_TICKS = 26           # no new cube and no cover for this long after a cover -> done
MAX_OBS_TICKS = 420        # hard cap on the observation phase
NO_CUBE_TICKS = 150        # nothing ever appeared by then -> give up watching
MIN_BLOB = 8               # pixels
MATCH_PX = 10.0
GRASP_DEPTH = 0.012        # below the container top
PRESS_DEPTH = 0.010        # below the button top
APPROACH = 0.10            # above the container / button top
LIFT = 0.11
PREGRASP_WIDTH = 0.8       # normalized gripper opening for the approach
STEP_LIMIT = 1500


# ----------------------------------------------------------------------------- generic helpers

def is_str(node):
    try:
        node.upper
        return True
    except Exception:
        return False


def dims(node):
    if is_str(node):
        return None
    try:
        shape = node.shape
        return [int(value) for value in shape]
    except Exception:
        pass
    out = []
    cur = node
    for level in range(5):
        if is_str(cur):
            return None
        try:
            count = len(cur)
        except Exception:
            break
        if count == 0:
            return None
        out.append(count)
        try:
            cur = cur[0]
        except Exception:
            return None
    try:
        float(cur)
    except Exception:
        return None
    return out


def is_image_dims(shape):
    return shape is not None and len(shape) == 3 and (shape[2] == 3 or shape[2] == 4) and shape[0] >= 32 and shape[1] >= 32


def obj_children(node):
    out = []
    try:
        out.append(("frames", node.frames))
    except Exception:
        pass
    try:
        out.append(("observations", node.observations))
    except Exception:
        pass
    try:
        out.append(("observation", node.observation))
    except Exception:
        pass
    try:
        out.append(("cameras", node.cameras))
    except Exception:
        pass
    try:
        out.append(("camera_observations", node.camera_observations))
    except Exception:
        pass
    try:
        out.append(("images", node.images))
    except Exception:
        pass
    try:
        out.append(("image", node.image))
    except Exception:
        pass
    try:
        out.append(("rgb", node.rgb))
    except Exception:
        pass
    try:
        out.append(("color", node.color))
    except Exception:
        pass
    try:
        out.append(("front", node.front))
    except Exception:
        pass
    try:
        out.append(("wrist", node.wrist))
    except Exception:
        pass
    try:
        out.append(("front_rgb", node.front_rgb))
    except Exception:
        pass
    try:
        out.append(("wrist_rgb", node.wrist_rgb))
    except Exception:
        pass
    try:
        out.append(("video", node.video))
    except Exception:
        pass
    try:
        out.append(("videos", node.videos))
    except Exception:
        pass
    try:
        out.append(("steps", node.steps))
    except Exception:
        pass
    try:
        out.append(("obs", node.obs))
    except Exception:
        pass
    try:
        out.append(("views", node.views))
    except Exception:
        pass
    try:
        out.append(("camera_frames", node.camera_frames))
    except Exception:
        pass
    try:
        out.append(("rgb_frames", node.rgb_frames))
    except Exception:
        pass
    try:
        out.append(("pixels", node.pixels))
    except Exception:
        pass
    try:
        out.append(("data", node.data))
    except Exception:
        pass
    return out


def children(node):
    keys = None
    try:
        keys = list(node.keys())
    except Exception:
        keys = None
    if keys is not None:
        out = []
        for key in keys:
            try:
                out.append((str(key), node[key]))
            except Exception:
                pass
        return out
    return obj_children(node)


def seq_len(node):
    if is_str(node):
        return 0
    try:
        count = len(node)
        node[0]
        return count
    except Exception:
        return 0


def add_stream(streams, order, path, images):
    if path not in streams:
        streams[path] = []
        order.append(path)
    for image in images:
        streams[path].append(image)


def collect(node, path, depth, streams, order):
    if depth > 7 or is_str(node):
        return
    shape = dims(node)
    if shape is not None:
        if is_image_dims(shape):
            add_stream(streams, order, path, [node])
        elif len(shape) == 4 and (shape[3] == 3 or shape[3] == 4) and shape[1] >= 32 and shape[2] >= 32:
            frames = []
            for index in range(shape[0]):
                try:
                    frame = node[index]
                except Exception:
                    break
                if is_image_dims(dims(frame)):
                    frames.append(frame)
            add_stream(streams, order, path, frames)
        return
    kids = children(node)
    if len(kids) > 0:
        for name, value in kids:
            collect(value, path + "/" + name, depth + 1, streams, order)
        return
    count = seq_len(node)
    for index in range(min(count, 2000)):
        try:
            element = node[index]
        except Exception:
            break
        collect(element, path + "[*]", depth + 1, streams, order)


def cam_path_score(path, cam):
    low = path.lower()
    score = 0
    if cam in low:
        score += 6
    for other in ("front", "wrist", "hand", "eye"):
        if other != cam and other in low and cam not in low:
            score -= 6
    if "rgb" in low or "color" in low or "image" in low:
        score += 1
    for bad in ("depth", "seg", "mask", "normal"):
        if bad in low:
            score -= 10
    return score


def image_rows(image):
    try:
        return image.tolist()
    except Exception:
        return image


def image_scale(rows, height, width):
    peak = 0.0
    for v in range(0, height, max(1, height // 16)):
        for u in range(0, width, max(1, width // 16)):
            try:
                pixel = rows[v][u]
                value = max(float(pixel[0]), float(pixel[1]), float(pixel[2]))
            except Exception:
                continue
            if value > peak:
                peak = value
    if peak <= 1.5:
        return 255.0
    return 1.0


def median(values):
    ordered = sorted(values)
    if len(ordered) == 0:
        return None
    return ordered[len(ordered) // 2]


def quantile(values, fraction):
    ordered = sorted(values)
    if len(ordered) == 0:
        return None
    return ordered[int((len(ordered) - 1) * fraction)]


# ----------------------------------------------------------------------------- quaternions

def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def qnorm(q):
    n = math.sqrt(sum(value * value for value in q))
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    return tuple(value / n for value in q)


def qz(angle):
    return (math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0))


def rot_of(q):
    w, x, y, z = q
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )


def wrap_pi(angle):
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle


# ----------------------------------------------------------------------------- robot state

STATE0 = get_robot_state()
BASE = STATE0.base_frame
try:
    START_JOINTS = [float(value) for value in STATE0.joint_positions["primary"]]
except Exception:
    START_JOINTS = None
EE0 = STATE0.end_effector_poses["primary"]
EE0_POS = [float(v) for v in EE0.position]
Q0 = qnorm(tuple(float(value) for value in EE0.quaternion_wxyz))
R0 = rot_of(Q0)
if R0[2][2] > -0.9:
    Q0 = qnorm(qmul(qz(math.atan2(R0[1][0], R0[0][0])), (0.0, 1.0, 0.0, 0.0)))
    R0 = rot_of(Q0)
YAW0 = math.atan2(R0[1][0], R0[0][0])
log("start ee", [round(v, 3) for v in EE0_POS], "q0", [round(v, 3) for v in Q0], "frame", BASE, "joints", START_JOINTS)

STEPS = {"total": 0}


def note_steps(res):
    count = 0
    try:
        count = int(res.steps_executed)
    except Exception:
        count = 0
    STEPS["total"] += count
    return count


def grip_quat(yaw_deg):
    if yaw_deg is None:
        return Q0
    base_angle = math.radians(yaw_deg)
    best = None
    for k in range(-4, 5):
        cand = base_angle + k * math.pi / 2.0
        delta = wrap_pi(cand - YAW0)
        if best is None or abs(delta) < abs(best):
            best = delta
    return qnorm(qmul(qz(best), Q0))


def move(pos, quat, tol=0.01, steps=200, retry=True, label=""):
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), tuple(float(v) for v in quat), BASE)
    ok = False
    why = ""
    try:
        res = move_to_pose(target, tolerance=tol, max_steps=steps)
        note_steps(res)
        ok = bool(res.ok)
        if not ok:
            try:
                why = str(res.status) + " " + str(res.error)
            except Exception:
                why = ""
            log("move", label, "not ok:", why[:240])
    except Exception as exc:
        why = str(exc)
        log("move", label, "exception", why[:240])
    if not ok and retry and STEPS["total"] < STEP_LIMIT - 20:
        retry_steps = steps
        if "exceed" in why.lower():
            retry_steps = steps * 2
        try:
            res = move_to_pose(target, tolerance=tol * 2.0, max_steps=retry_steps)
            note_steps(res)
            ok = bool(res.ok)
            log("move retry", label, ok)
        except Exception as exc:
            log("move retry", label, "exception", str(exc)[:200])
    log("move", label, [round(float(v), 3) for v in pos], "ok", ok, "steps", STEPS["total"])
    return ok


def ee_pos():
    try:
        return [float(v) for v in get_robot_state().end_effector_poses["primary"].position]
    except Exception:
        return None


GSTATE = {"open": True}


def do_open(width=None):
    if GSTATE["open"]:
        return
    GSTATE["open"] = True
    if width is not None:
        try:
            res = set_gripper(width)
            note_steps(res)
            try:
                if bool(res.ok):
                    return
                log("set_gripper", width, "not ok", str(res.status)[:120])
            except Exception:
                return
        except Exception as exc:
            log("set_gripper exception", str(exc)[:160])
    try:
        note_steps(open_gripper())
    except Exception as exc:
        log("open exception", str(exc)[:200])


def do_close():
    GSTATE["open"] = False
    try:
        note_steps(close_gripper())
    except Exception as exc:
        log("close exception", str(exc)[:200])


def gripper_reading():
    state = get_robot_state()
    value = None
    try:
        value = state.gripper_positions["primary"]
    except Exception:
        value = None
    if value is None:
        try:
            value = state.grippers["primary"]
        except Exception:
            value = None
    if value is None:
        try:
            value = state.gripper_position["primary"]
        except Exception:
            value = None
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        pass
    try:
        return sum(abs(float(v)) for v in value)
    except Exception:
        pass
    try:
        return float(value.position)
    except Exception:
        return None


GRIP_OPEN0 = None
try:
    GRIP_OPEN0 = gripper_reading()
except Exception:
    GRIP_OPEN0 = None
log("gripper reading at start", GRIP_OPEN0)


# ----------------------------------------------------------------------------- waiting in place

Q_START = tuple(float(value) for value in EE0.quaternion_wxyz)
WAIT = {"sign": 1.0, "mode": "joints", "amp": 0.003, "fails": 0, "n": WAIT_TICKS, "calls": 0}


def wait_ticks(count):
    # advance simulated time while holding the start pose: tiny alternating wrist-roll offset
    # via the joint servo; falls back to a tiny vertical pose jiggle. Adapts its per-call cap
    # when a call advances nothing.
    done = 0
    WAIT["calls"] += 1
    n = max(count, WAIT["n"])
    if WAIT["mode"] == "joints" and START_JOINTS is not None:
        target = list(START_JOINTS)
        target[len(target) - 1] = target[len(target) - 1] + WAIT["sign"] * WAIT["amp"]
        WAIT["sign"] = -WAIT["sign"]
        try:
            res = move_to_joints(target, tolerance=0.0002, max_steps=n)
            done = note_steps(res)
        except Exception as exc:
            note_error("move_to_joints wait", exc)
            done = 0
        if done <= 0:
            WAIT["fails"] += 1
            WAIT["amp"] = min(WAIT["amp"] * 2.0, 0.02)
            WAIT["n"] = min(WAIT["n"] * 2, 24)
            if WAIT["fails"] >= 4:
                log("joint wait advances nothing; switching to pose jiggle")
                WAIT["mode"] = "pose"
                WAIT["fails"] = 0
                WAIT["n"] = WAIT_TICKS
        return done
    if WAIT["mode"] == "pose":
        lift = 0.004 if WAIT["sign"] > 0 else 0.0
        WAIT["sign"] = -WAIT["sign"]
        pos = (EE0_POS[0], EE0_POS[1], EE0_POS[2] + lift)
        try:
            res = move_to_pose(Pose(pos, Q_START, BASE), tolerance=0.0005, max_steps=n)
            done = note_steps(res)
        except Exception as exc:
            note_error("move_to_pose wait", exc)
            done = 0
        if done <= 0:
            WAIT["fails"] += 1
            WAIT["n"] = min(WAIT["n"] * 2, 40)
            if WAIT["fails"] >= 8:
                WAIT["mode"] = "none"
        return done
    return 0


# ----------------------------------------------------------------------------- images / colour

def camera_image(cam):
    obs = None
    try:
        obs = get_observation([cam])
    except Exception:
        try:
            obs = get_observation()
        except Exception as exc:
            note_error("get_observation", exc)
            return None
    streams = {}
    order = []
    try:
        collect(obs, "obs", 0, streams, order)
    except Exception as exc:
        note_error("collect(obs)", exc)
    best = None
    best_score = None
    for path in order:
        if len(streams[path]) == 0:
            continue
        score = cam_path_score(path, cam)
        if best_score is None or score > best_score:
            best_score = score
            best = path
    if best is None or best_score is None or best_score < 0:
        return None
    return streams[best][-1]


COLOR_WORDS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink")
LOW_SAT_COLORS = ("purple", "pink")


def pixel_color(r, g, b):
    mx = r
    if g > mx:
        mx = g
    if b > mx:
        mx = b
    mn = r
    if g < mn:
        mn = g
    if b < mn:
        mn = b
    if mx < 64.0:
        return None
    d = mx - mn
    if d < 0.45 * mx:
        return None
    s = d / mx
    if mx == r:
        h = 60.0 * (((g - b) / d) % 6.0)
    elif mx == g:
        h = 60.0 * ((b - r) / d + 2.0)
    else:
        h = 60.0 * ((r - g) / d + 4.0)
    if h < 15.0 or h >= 345.0:
        name = "red"
    elif h < 48.0:
        name = "orange"
    elif h < 75.0:
        name = "yellow"
    elif h < 165.0:
        name = "green"
    elif h < 200.0:
        name = "cyan"
    elif h < 260.0:
        name = "blue"
    elif h < 320.0:
        name = "purple"
    else:
        name = "pink"
    if name in LOW_SAT_COLORS:
        if s < 0.45:
            return None
    elif s < 0.85:
        return None
    return name


def find_blobs(image):
    shape = dims(image)
    if not is_image_dims(shape):
        return None, None
    height = shape[0]
    width = shape[1]
    rows = image_rows(image)
    scale = image_scale(rows, height, width)
    labels = {}
    for v in range(height):
        row = rows[v]
        for u in range(width):
            pixel = row[u]
            try:
                name = pixel_color(float(pixel[0]) * scale, float(pixel[1]) * scale, float(pixel[2]) * scale)
            except Exception:
                name = None
            if name is not None:
                labels[(u, v)] = name
    blobs = []
    seen = set()
    for key in list(labels.keys()):
        if key in seen:
            continue
        name = labels[key]
        stack = [key]
        seen.add(key)
        pixels = []
        while len(stack) > 0:
            cur = stack.pop()
            pixels.append(cur)
            cu = cur[0]
            cv = cur[1]
            for nb in ((cu + 1, cv), (cu - 1, cv), (cu, cv + 1), (cu, cv - 1), (cu + 1, cv + 1), (cu - 1, cv - 1), (cu + 1, cv - 1), (cu - 1, cv + 1)):
                if nb in seen:
                    continue
                if labels.get(nb) == name:
                    seen.add(nb)
                    stack.append(nb)
        if len(pixels) < MIN_BLOB:
            continue
        su = sum(p[0] for p in pixels) / float(len(pixels))
        sv = sum(p[1] for p in pixels) / float(len(pixels))
        blobs.append({"color": name, "u": su, "v": sv, "pixels": pixels, "n": len(pixels)})
    return blobs, (width, height)


# ----------------------------------------------------------------------------- point clouds

MASKFMT = {"mode": None, "dead": False}


def cloud_pts(cloud):
    try:
        raw = cloud.points
    except Exception:
        return []
    try:
        raw = raw.tolist()
    except Exception:
        pass
    pts = []
    try:
        for p in raw:
            pts.append((float(p[0]), float(p[1]), float(p[2])))
    except Exception:
        pass
    return pts


def build_mask(pixels, size, as_int):
    width = size[0]
    height = size[1]
    on = 1 if as_int else True
    off = 0 if as_int else False
    rows = [[off] * width for index in range(height)]
    for p in pixels:
        u = int(p[0])
        v = int(p[1])
        if 0 <= u < width and 0 <= v < height:
            rows[v][u] = on
    return rows


def full_mask(size, as_int):
    width = size[0]
    height = size[1]
    on = 1 if as_int else True
    return [[on] * width for index in range(height)]


def project(pixels, size, cam):
    # pixels None -> whole image. Tries a bool mask, then an int mask, and remembers what works.
    if MASKFMT["dead"] or size is None:
        return None
    modes = ["bool", "int"]
    if MASKFMT["mode"] is not None:
        modes = [MASKFMT["mode"]]
    for mode in modes:
        try:
            if pixels is None:
                mask = full_mask(size, mode == "int")
            else:
                mask = build_mask(pixels, size, mode == "int")
            cloud = mask_to_point_cloud(mask, cam, target_frame=BASE)
            pts = cloud_pts(cloud)
            MASKFMT["mode"] = mode
            return pts
        except Exception as exc:
            note_error("mask_to_point_cloud(" + mode + ")", exc)
    if MASKFMT["mode"] is None:
        MASKFMT["dead"] = True
    return None


def blob_xyz(blob, size, cam):
    pts = project(blob["pixels"], size, cam)
    if pts is None or len(pts) < 3:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return {"x": median(xs), "y": median(ys), "z": median(zs), "top": quantile(zs, 0.9), "n": len(pts)}


def seg_list(segset):
    try:
        if not segset.ok:
            return []
    except Exception:
        pass
    try:
        return list(segset.segmentations)
    except Exception:
        return []


def cand_box(cand):
    try:
        box = cand.box_xyxy
        return [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
    except Exception:
        return None


def cand_score(cand):
    try:
        return float(cand.score)
    except Exception:
        return 0.0


def cand_cloud(cand, cam):
    try:
        pts = cloud_pts(mask_to_point_cloud(cand, cam, target_frame=BASE))
        if len(pts) > 0:
            return pts
    except Exception as exc:
        note_error("mask_to_point_cloud(cand)", exc)
    try:
        pts = cloud_pts(mask_to_point_cloud(cand.mask, cam, target_frame=BASE))
        if len(pts) > 0:
            return pts
    except Exception as exc:
        note_error("mask_to_point_cloud(cand.mask)", exc)
    return []


def blob_xyz_sam(blob, cam):
    # fallback: point-prompt SAM at the blob centre, keep a small mask that contains the blob
    u = blob["u"]
    v = blob["v"]
    try:
        found = segment_points(cam, [[float(u), float(v)]])
        cands = seg_list(found)
    except Exception as exc:
        note_error("segment_points cube", exc)
        cands = []
    best = None
    for cand in cands[:5]:
        box = cand_box(cand)
        if box is not None:
            if not (box[0] - 3 <= u <= box[2] + 3 and box[1] - 3 <= v <= box[3] + 3):
                continue
            if (box[2] - box[0]) > 40 or (box[3] - box[1]) > 40:
                continue
        pts = cand_cloud(cand, cam)
        if len(pts) < 3:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if quantile(xs, 0.95) - quantile(xs, 0.05) > 0.08 or quantile(ys, 0.95) - quantile(ys, 0.05) > 0.08:
            continue
        zs = [p[2] for p in pts]
        best = {"x": median(xs), "y": median(ys), "z": median(zs), "top": quantile(zs, 0.9), "n": len(pts)}
        break
    return best


# ----------------------------------------------------------------------------- task parsing

def parse_targets(text):
    # -> list of {"color": c, "all": bool} in instruction order
    low = text.lower()
    clean = ""
    for ch in low:
        if ch in ",.;:!?()":
            clean += " "
        else:
            clean += ch
    words = [w for w in clean.split(" ") if len(w) > 0]
    targets = []
    all_flag = False
    index = 0
    while index < len(words):
        word = words[index]
        if word == "all" or word == "every" or word == "each":
            all_flag = True
        if word.startswith("hid") or word.startswith("cover") or word == "under" or word == "beneath" or word == "concealing":
            color = None
            for look in range(index + 1, min(index + 6, len(words))):
                cand = words[look]
                if cand == "grey":
                    cand = "gray"
                if cand in COLOR_WORDS:
                    color = cand
                    break
            if color is not None:
                plural = False
                for look in range(index + 1, min(index + 7, len(words))):
                    if words[look] == "cubes" or words[look] == "blocks":
                        plural = True
                targets.append({"color": color, "all": all_flag or plural})
                all_flag = False
        index += 1
    return targets


LANG = ""
try:
    LANG = str(get_task_context().language)
except Exception as exc:
    note_error("get_task_context", exc)
TARGETS = parse_targets(LANG)
NEED_BUTTON = "button" in LANG.lower()
REPORT["language"] = LANG
REPORT["targets"] = TARGETS
log("language:", LANG, "targets:", TARGETS)
try:
    log("controller:", str(cam_robomme.get_controller_metadata())[:800])
except Exception as exc:
    log("controller metadata failed", str(exc)[:120])
try:
    log("task meta:", str(cam_robomme.get_task_metadata())[:400])
except Exception as exc:
    log("task metadata failed", str(exc)[:120])


# ----------------------------------------------------------------------------- button (found before anything moves)

def geom_of(pts, band=0.006):
    if pts is None or len(pts) < 8:
        return None
    zs = [p[2] for p in pts]
    top = quantile(zs, 0.95)
    tops = [p for p in pts if p[2] > top - band]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(tops) >= 4:
        cx = sum(p[0] for p in tops) / len(tops)
        cy = sum(p[1] for p in tops) / len(tops)
    else:
        cx = median(xs)
        cy = median(ys)
    return {"cx": cx, "cy": cy, "top": top, "n": len(pts), "ntop": len(tops),
            "ext_x": quantile(xs, 0.95) - quantile(xs, 0.05),
            "ext_y": quantile(ys, 0.95) - quantile(ys, 0.05)}


def table_height(cam):
    image = camera_image(cam)
    shape = dims(image)
    if not is_image_dims(shape):
        return None, None
    size = (shape[1], shape[0])
    pts = project(None, size, cam)
    if pts is None or len(pts) < 100:
        return None, pts
    zs = [p[2] for p in pts]
    return median(zs), pts


def locate_button(cam, table_z):
    prompts = ("button", "push button", "round button", "button on the table")
    best = None
    best_key = None
    for prompt in prompts:
        try:
            found = segment_text(cam, prompt)
            cands = seg_list(found)
        except Exception as exc:
            note_error("segment_text button", exc)
            cands = []
        for cand in cands[:6]:
            g = geom_of(cand_cloud(cand, cam))
            if g is None:
                continue
            if g["ext_x"] > 0.14 or g["ext_y"] > 0.14:
                continue
            if table_z is not None and (g["top"] > table_z + 0.15 or g["top"] < table_z + 0.004):
                continue
            key = cand_score(cand)
            log("button cand", cam, prompt, round(key, 3), {k: round(v, 4) for k, v in g.items()})
            if best_key is None or key > best_key:
                best_key = key
                best = g
        if best is not None:
            break
    return best


def all_clusters(pts, link):
    remaining = list(pts)
    out = []
    guard = 0
    while len(remaining) > 0 and guard < 40:
        guard += 1
        seed = remaining[0]
        part = cluster_from(remaining, seed[0], seed[1], link)
        out.append(part)
        taken = set(part)
        remaining = [p for p in remaining if p not in taken]
    return out


def refine_button(bg, scene, table_z):
    # press the highest part (the cap) of whatever stands at the button location
    if bg is None or scene is None:
        return bg
    local = [p for p in scene if (p[0] - bg["cx"]) ** 2 + (p[1] - bg["cy"]) ** 2 < 0.03 * 0.03]
    if table_z is not None:
        local = [p for p in local if p[2] < table_z + 0.15]
    if len(local) < 8:
        return bg
    top = quantile([p[2] for p in local], 0.95)
    cap = [p for p in local if p[2] > top - 0.006]
    if len(cap) < 4:
        return bg
    out = dict(bg)
    out["cx"] = sum(p[0] for p in cap) / len(cap)
    out["cy"] = sum(p[1] for p in cap) / len(cap)
    out["top"] = top
    out["ntop"] = len(cap)
    log("button refined from depth", gsum(out))
    return out


def button_from_geometry(scene, table_z):
    # before any cube appears the button is the only low compact object on the table
    if scene is None or table_z is None:
        return None
    low = [p for p in scene if table_z + 0.006 < p[2] < table_z + 0.08]
    if len(low) < 8 or len(low) > 20000:
        return None
    best = None
    for part in all_clusters(low, 0.012):
        if len(part) < 15:
            continue
        g = geom_of(part)
        if g is None or g["ext_x"] > 0.12 or g["ext_y"] > 0.12 or g["ext_x"] < 0.015 or g["ext_y"] < 0.015:
            continue
        if g["top"] < table_z + 0.012:
            continue
        log("geometric button candidate", gsum(g))
        if best is None or g["n"] > best["n"]:
            best = g
    return best


# ----------------------------------------------------------------------------- observation phase

def video_summary():
    try:
        video = cam_robomme.get_conditioning_video()
    except Exception as exc:
        log("get_conditioning_video failed", str(exc)[:160])
        return None
    streams = {}
    order = []
    try:
        collect(video, "video", 0, streams, order)
    except Exception as exc:
        note_error("collect(video)", exc)
    info = {}
    for path in order:
        info[path] = len(streams[path])
    log("conditioning video streams", info)
    return streams


TRACKS = []
OBS = {"cam": OBS_CAM, "size": None, "last_new": 0, "last_cover": None, "covers": 0, "frames": 0, "first_cube": None}


def update_tracks(blobs, size, cam, tick):
    matched = set()
    for blob in blobs:
        best = None
        best_d = None
        for index, tr in enumerate(TRACKS):
            if tr["color"] != blob["color"] or index in matched:
                continue
            d = math.hypot(tr["u"] - blob["u"], tr["v"] - blob["v"])
            limit = MATCH_PX if not tr["hidden"] else MATCH_PX * 0.6
            if d < limit and (best_d is None or d < best_d):
                best_d = d
                best = index
        if best is not None:
            tr = TRACKS[best]
            matched.add(best)
            if tr["hidden"]:
                log("track", best, tr["color"], "reappeared at tick", tick)
                tr["hidden"] = False
            tr["seen"] += 1
            tr["missing"] = 0
            tr["last"] = tick
            tr["u"] = 0.5 * tr["u"] + 0.5 * blob["u"]
            tr["v"] = 0.5 * tr["v"] + 0.5 * blob["v"]
            if blob["n"] >= tr["n"] * 0.8:
                tr["pixels"] = blob["pixels"]
                tr["n"] = blob["n"]
            if tr["xyz"] is None and tr["tries"] < 3:
                tr["tries"] += 1
                tr["xyz"] = blob_xyz(blob, size, cam)
                if tr["xyz"] is None:
                    tr["xyz"] = blob_xyz_sam(blob, cam)
            continue
        tr = {"color": blob["color"], "u": blob["u"], "v": blob["v"], "pixels": blob["pixels"], "n": blob["n"],
              "seen": 1, "missing": 0, "first": tick, "last": tick, "hidden": False, "hidden_at": None,
              "xyz": None, "tries": 1, "dropped": False}
        tr["xyz"] = blob_xyz(blob, size, cam)
        if tr["xyz"] is None:
            tr["xyz"] = blob_xyz_sam(blob, cam)
        TRACKS.append(tr)
        matched.add(len(TRACKS) - 1)
        OBS["last_new"] = tick
        if OBS["first_cube"] is None:
            OBS["first_cube"] = tick
        log("new track", len(TRACKS) - 1, blob["color"], "px", round(blob["u"], 1), round(blob["v"], 1), "n", blob["n"], "tick", tick,
            "xyz", None if tr["xyz"] is None else (round(tr["xyz"]["x"], 3), round(tr["xyz"]["y"], 3), round(tr["xyz"]["top"], 3)))
    covered_now = 0
    for index, tr in enumerate(TRACKS):
        if index in matched or tr["hidden"] or tr["dropped"]:
            continue
        tr["missing"] += 1
        if tr["missing"] >= 2:
            if tr["seen"] >= 2 or (WAIT["n"] > 6 and tr["n"] >= MIN_BLOB * 2):
                tr["hidden"] = True
                tr["hidden_at"] = tick
                covered_now += 1
            else:
                tr["dropped"] = True
    if covered_now > 0:
        OBS["covers"] += 1
        OBS["last_cover"] = tick
        log("cover event at tick", tick, "hidden now", [(i, t["color"]) for i, t in enumerate(TRACKS) if t["hidden"]])


def observe_phase():
    tick = 0
    cam = OBS["cam"]
    loops = 0
    while loops < 700:
        loops += 1
        image = camera_image(cam)
        blobs = None
        size = None
        if image is not None:
            try:
                blobs, size = find_blobs(image)
            except Exception as exc:
                note_error("find_blobs", exc)
                blobs = None
        if blobs is None:
            if OBS["frames"] == 0 and cam == OBS_CAM:
                log("no usable image from", cam, "- switching to", ALT_CAM)
                cam = ALT_CAM
                OBS["cam"] = cam
                continue
        else:
            OBS["size"] = size
            OBS["frames"] += 1
            update_tracks(blobs, size, cam, tick)
        # stop rules
        if OBS["last_cover"] is not None:
            quiet_since = max(OBS["last_cover"], OBS["last_new"])
            visible = [t for t in TRACKS if not t["hidden"] and not t["dropped"] and t["last"] >= tick - max(WAIT_TICKS, WAIT["n"]) * 2 - 1 and t["first"] > OBS["last_cover"]]
            if tick - quiet_since >= QUIET_TICKS and len(visible) == 0:
                log("observation done at tick", tick, "covers", OBS["covers"])
                break
        if OBS["first_cube"] is None and tick >= NO_CUBE_TICKS:
            log("no cube ever appeared by tick", tick)
            break
        if tick >= MAX_OBS_TICKS:
            log("observation cap reached at tick", tick)
            break
        done = wait_ticks(WAIT_TICKS)
        if done <= 0:
            if WAIT["mode"] == "none":
                log("cannot advance time in place; stopping observation")
                break
        tick += max(done, 0)
    return tick


# ----------------------------------------------------------------------------- containers

def min_rect_angle(xy):
    if len(xy) < 5:
        return None
    mx = sum(p[0] for p in xy) / len(xy)
    my = sum(p[1] for p in xy) / len(xy)
    centred = [(p[0] - mx, p[1] - my) for p in xy]

    def area(deg):
        t = math.radians(deg)
        c = math.cos(t)
        s = math.sin(t)
        us = [x * c + y * s for (x, y) in centred]
        vs = [-x * s + y * c for (x, y) in centred]
        return (max(us) - min(us)) * (max(vs) - min(vs))

    best_deg = 0.0
    best_area = None
    for step_index in range(45):
        deg = step_index * 2.0
        value = area(deg)
        if best_area is None or value < best_area:
            best_area = value
            best_deg = deg
    lo = best_deg - 2.0
    for step_index in range(17):
        deg = lo + step_index * 0.25
        value = area(deg)
        if value < best_area:
            best_area = value
            best_deg = deg
    while best_deg < 0:
        best_deg += 90.0
    while best_deg >= 90.0:
        best_deg -= 90.0
    return best_deg


def cluster_from(pts, sx, sy, link):
    # points connected (xy distance < link) to the point nearest (sx, sy)
    if len(pts) == 0:
        return []
    grid = {}
    seed = None
    seed_d = None
    for index, p in enumerate(pts):
        key = (int(math.floor(p[0] / link)), int(math.floor(p[1] / link)))
        if key in grid:
            grid[key].append(index)
        else:
            grid[key] = [index]
        d = (p[0] - sx) ** 2 + (p[1] - sy) ** 2
        if seed_d is None or d < seed_d:
            seed_d = d
            seed = index
    visited = set([seed])
    stack = [seed]
    out = []
    while len(stack) > 0:
        i = stack.pop()
        p = pts[i]
        out.append(p)
        kx = int(math.floor(p[0] / link))
        ky = int(math.floor(p[1] / link))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cell = grid.get((kx + dx, ky + dy))
                if cell is None:
                    continue
                for j in cell:
                    if j in visited:
                        continue
                    q = pts[j]
                    if (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 < link * link:
                        visited.add(j)
                        stack.append(j)
    return out


def container_from_cloud(pts, cx, cy, ref_top, radius=0.032, top_window=None, link=0.010):
    # top surface of the tallest object sitting on (cx, cy), restricted to the connected patch
    if pts is None:
        return None
    near = []
    r2 = radius * radius
    for p in pts:
        if abs(p[0] - cx) < radius and abs(p[1] - cy) < radius and (p[0] - cx) ** 2 + (p[1] - cy) ** 2 < r2:
            if top_window is None or abs(p[2] - top_window) < 0.025:
                near.append(p)
    if len(near) < 10:
        return None
    zs = [p[2] for p in near]
    top = quantile(zs, 0.92)
    if ref_top is not None and top < ref_top + 0.01:
        return None
    tops = cluster_from([p for p in near if p[2] > top - 0.008], cx, cy, link)
    if len(tops) < 6:
        return None
    mx = sum(p[0] for p in tops) / len(tops)
    my = sum(p[1] for p in tops) / len(tops)
    # second pass centred on the top patch
    if math.hypot(mx - cx, my - cy) < 0.015:
        band = [p for p in pts if (p[0] - mx) ** 2 + (p[1] - my) ** 2 < r2 and abs(p[2] - top) < 0.008]
        tops2 = cluster_from(band, mx, my, link)
        if len(tops2) >= len(tops) * 0.7:
            tops = tops2
            mx = sum(p[0] for p in tops) / len(tops)
            my = sum(p[1] for p in tops) / len(tops)
    yaw = min_rect_angle([(p[0], p[1]) for p in tops])
    return {"cx": mx, "cy": my, "top": top, "yaw": yaw, "ntop": len(tops), "n": len(near)}


def container_sam(u, v, cam, ref_top):
    best = None
    try:
        found = segment_points(cam, [[float(u), float(v)]])
        cands = seg_list(found)
    except Exception as exc:
        note_error("segment_points container", exc)
        cands = []
    for cand in cands[:5]:
        pts = cand_cloud(cand, cam)
        g = geom_of(pts, 0.008)
        if g is None or g["ext_x"] > 0.10 or g["ext_y"] > 0.10:
            continue
        if ref_top is not None and g["top"] < ref_top + 0.01:
            continue
        tops = [p for p in pts if p[2] > g["top"] - 0.008]
        yaw = min_rect_angle([(p[0], p[1]) for p in tops])
        best = {"cx": g["cx"], "cy": g["cy"], "top": g["top"], "yaw": yaw, "ntop": len(tops), "n": g["n"]}
        break
    return best


def gsum(g):
    if g is None:
        return None
    out = {}
    for k in g:
        try:
            out[k] = round(float(g[k]), 4)
        except Exception:
            out[k] = g[k]
    return out


# ----------------------------------------------------------------------------- manipulation

def press_button(bg):
    top = bg["top"]
    above = (bg["cx"], bg["cy"], top + APPROACH)
    do_close()
    move(above, Q0, tol=0.015, steps=250, label="above-button")
    move((bg["cx"], bg["cy"], top - PRESS_DEPTH), Q0, tol=0.006, steps=90, retry=False, label="press")
    move((bg["cx"], bg["cy"], top + 0.06), Q0, tol=0.02, steps=150, retry=False, label="release-button")


GRIP = {"trust": True}


def held_now():
    width = gripper_reading()
    if width is None:
        return None, None
    if GRIP_OPEN0 is not None and GRIP_OPEN0 > 0:
        return width > 0.1 * GRIP_OPEN0, width
    return width > 0.004, width


def refine_from_wrist(g):
    # wrist close-up from the pre-grasp pose; accept only a consistent estimate
    try:
        image = camera_image("wrist")
        shape = dims(image)
        if not is_image_dims(shape):
            return g
        size = (shape[1], shape[0])
        pts = project(None, size, "wrist")
        r = container_from_cloud(pts, g["cx"], g["cy"], None, 0.032, g["top"], 0.005)
        if r is None:
            log("refine: nothing")
            return g
        if math.hypot(r["cx"] - g["cx"], r["cy"] - g["cy"]) > 0.015 or abs(r["top"] - g["top"]) > 0.015 or r["ntop"] < 20:
            log("refine rejected", gsum(r), "vs", gsum(g))
            return g
        log("refine accepted", gsum(r), "was", gsum(g))
        return r
    except Exception as exc:
        note_error("refine", exc)
        return g


def grasp_container(g, label):
    quat = grip_quat(g["yaw"])
    do_open(PREGRASP_WIDTH)
    move((g["cx"], g["cy"], g["top"] + APPROACH), quat, tol=0.012, steps=300, label=label + "-above")
    g2 = refine_from_wrist(g)
    if g2 is not g:
        # descend straight to the refined pose; the correction is small (<= 1.5 cm)
        g = g2
        quat = grip_quat(g["yaw"])
    move((g["cx"], g["cy"], g["top"] - GRASP_DEPTH), quat, tol=0.006, steps=150, label=label + "-descend")
    do_close()
    held, width = held_now()
    log(label, "gripper after close", width, "held", held)
    if held is False and GRIP["trust"] and STEPS["total"] < STEP_LIMIT - 150:
        do_open(PREGRASP_WIDTH)
        move((g["cx"], g["cy"], g["top"] + 0.04), quat, tol=0.015, steps=100, retry=False, label=label + "-reapproach")
        g3 = refine_from_wrist(g)
        g = g3
        quat = grip_quat(g["yaw"])
        move((g["cx"], g["cy"], g["top"] - GRASP_DEPTH), quat, tol=0.006, steps=120, label=label + "-descend2")
        do_close()
        held, width = held_now()
        log(label, "retry gripper after close", width, "held", held)
        if held is False:
            GRIP["trust"] = False
            log("gripper reading not trusted for further retries")
    move((g["cx"], g["cy"], g["top"] - GRASP_DEPTH + LIFT), quat, tol=0.015, steps=150, label=label + "-lift")
    return g, quat, held


def put_back(g, quat, label):
    move((g["cx"], g["cy"], g["top"] - GRASP_DEPTH + 0.004), quat, tol=0.008, steps=150, label=label + "-putdown")
    do_open(PREGRASP_WIDTH)
    move((g["cx"], g["cy"], g["top"] + 0.05), quat, tol=0.02, steps=120, retry=False, label=label + "-retreat")


# ----------------------------------------------------------------------------- main

def choose_jobs():
    hidden = [t for t in TRACKS if t["hidden"]]
    used = set()
    jobs = []
    for item in TARGETS:
        cands = []
        for index, tr in enumerate(TRACKS):
            if tr["hidden"] and tr["color"] == item["color"] and index not in used:
                cands.append(index)
        if len(cands) == 0:
            log("no hidden cube of colour", item["color"])
            jobs.append({"color": item["color"], "tracks": []})
            continue
        if item["all"]:
            # merge duplicates that sit on the same spot
            chosen = []
            for index in cands:
                dup = False
                for other in chosen:
                    a = TRACKS[index]["xyz"]
                    b = TRACKS[other]["xyz"]
                    if a is not None and b is not None and math.hypot(a["x"] - b["x"], a["y"] - b["y"]) < 0.03:
                        dup = True
                if not dup:
                    chosen.append(index)
            for index in chosen:
                used.add(index)
            jobs.append({"color": item["color"], "tracks": chosen, "all": True})
        else:
            pick = None
            for index in cands:
                if pick is None or TRACKS[index]["seen"] > TRACKS[pick]["seen"]:
                    pick = index
            used.add(pick)
            jobs.append({"color": item["color"], "tracks": [pick], "all": False})
    log("hidden tracks", [(i, t["color"], t["hidden_at"]) for i, t in enumerate(TRACKS) if t["hidden"]])
    log("jobs", jobs)
    return jobs


def container_for_track(index, scene_pts, cam):
    tr = TRACKS[index]
    xyz = tr["xyz"]
    g = None
    if xyz is not None and scene_pts is not None:
        g = container_from_cloud(scene_pts, xyz["x"], xyz["y"], xyz["top"])
        if g is not None and math.hypot(g["cx"] - xyz["x"], g["cy"] - xyz["y"]) > 0.02:
            log("container centre far from cube; using cube xy", gsum(g))
            g["cx"] = xyz["x"]
            g["cy"] = xyz["y"]
    if g is None:
        size = OBS["size"]
        ref = None if xyz is None else xyz["top"]
        g = container_sam(tr["u"], tr["v"], cam, ref)
        if g is not None and xyz is not None and math.hypot(g["cx"] - xyz["x"], g["cy"] - xyz["y"]) > 0.03:
            log("sam container too far from cube", gsum(g))
            g = None
    log("container for track", index, tr["color"], "cube", None if xyz is None else (round(xyz["x"], 3), round(xyz["y"], 3)), "->", gsum(g))
    return g


def main():
    table_z = None
    scene0 = None
    try:
        table_z, scene0 = table_height(OBS_CAM)
    except Exception as exc:
        note_error("table_height", exc)
    log("table z", table_z, "scene points", None if scene0 is None else len(scene0))
    REPORT["table_z"] = table_z

    button = None
    if NEED_BUTTON:
        try:
            button = locate_button(OBS_CAM, table_z)
            if button is None:
                button = locate_button(ALT_CAM, table_z)
        except Exception as exc:
            note_error("locate_button", exc)
    if NEED_BUTTON:
        if button is None:
            try:
                button = button_from_geometry(scene0, table_z)
            except Exception as exc:
                note_error("button_from_geometry", exc)
        try:
            button = refine_button(button, scene0, table_z)
        except Exception as exc:
            note_error("refine_button", exc)
    REPORT["button"] = gsum(button)
    log("button", gsum(button))

    streams = None
    try:
        streams = video_summary()
    except Exception as exc:
        note_error("video_summary", exc)

    ticks = 0
    try:
        ticks = observe_phase()
    except Exception as exc:
        note_error("observe_phase", exc)
    REPORT["observe_ticks"] = ticks
    REPORT["wait"] = {"mode": WAIT["mode"], "n": WAIT["n"], "calls": WAIT["calls"], "fails": WAIT["fails"]}
    REPORT["tracks"] = [{"color": t["color"], "u": round(t["u"], 1), "v": round(t["v"], 1), "first": t["first"],
                         "last": t["last"], "hidden": t["hidden"], "seen": t["seen"],
                         "xyz": None if t["xyz"] is None else (round(t["xyz"]["x"], 3), round(t["xyz"]["y"], 3), round(t["xyz"]["top"], 3))}
                        for t in TRACKS]
    log("steps after observation", STEPS["total"])

    cam = OBS["cam"]
    scene = None
    try:
        image = camera_image(cam)
        shape = dims(image)
        if is_image_dims(shape):
            size = (shape[1], shape[0])
            scene = project(None, size, cam)
    except Exception as exc:
        note_error("scene cloud", exc)

    jobs = choose_jobs()
    containers = {}
    for job in jobs:
        for index in job["tracks"]:
            try:
                containers[index] = container_for_track(index, scene, cam)
            except Exception as exc:
                note_error("container_for_track", exc)
                containers[index] = None
    # fallback: a container we could not fit sits on its cube; all containers share one height
    found_tops = [g["top"] for g in containers.values() if g is not None]
    for index in list(containers.keys()):
        if containers[index] is not None:
            continue
        xyz = TRACKS[index]["xyz"]
        if xyz is None:
            continue
        top = None
        if len(found_tops) > 0:
            top = median(found_tops)
        elif scene is not None:
            local = [p[2] for p in scene if (p[0] - xyz["x"]) ** 2 + (p[1] - xyz["y"]) ** 2 < 0.02 * 0.02]
            if len(local) >= 5 and quantile(local, 0.9) > xyz["top"] + 0.01:
                top = quantile(local, 0.9)
        if top is not None:
            containers[index] = {"cx": xyz["x"], "cy": xyz["y"], "top": top, "yaw": None, "ntop": 0, "n": 0}
            log("fallback container for track", index, gsum(containers[index]))
    REPORT["containers"] = {str(k): gsum(v) for k, v in containers.items()}

    if NEED_BUTTON:
        if button is not None:
            try:
                press_button(button)
            except Exception as exc:
                note_error("press_button", exc)
        else:
            log("button not found; skipping press")

    plan = []
    for job in jobs:
        group = [index for index in job["tracks"] if containers.get(index) is not None]
        if len(group) > 1:
            # nearest-first inside an "all" group
            here = ee_pos()
            ordered = []
            rest = list(group)
            while len(rest) > 0:
                best = None
                best_d = None
                for index in rest:
                    g = containers[index]
                    d = 0.0 if here is None else math.hypot(g["cx"] - here[0], g["cy"] - here[1])
                    if best_d is None or d < best_d:
                        best_d = d
                        best = index
                ordered.append(best)
                rest = [i for i in rest if i != best]
                here = [containers[best]["cx"], containers[best]["cy"]]
            group = ordered
        for index in group:
            plan.append((job["color"], index))
    log("pick plan", plan)

    picked = []
    for order_index, entry in enumerate(plan):
        color = entry[0]
        index = entry[1]
        last = order_index == len(plan) - 1
        if STEPS["total"] > STEP_LIMIT - 60:
            log("out of steps before", color)
            break
        label = "pick" + str(order_index) + "-" + color
        try:
            g, quat, held = grasp_container(containers[index], label)
            picked.append({"color": color, "track": index, "held": held, "container": gsum(g)})
            if not last:
                put_back(g, quat, label)
        except Exception as exc:
            note_error("pick " + label, exc)
    REPORT["picked"] = picked


try:
    main()
except Exception as exc:
    note_error("main", exc)
REPORT["steps"] = STEPS["total"]
log("done; steps", STEPS["total"])
result = REPORT
