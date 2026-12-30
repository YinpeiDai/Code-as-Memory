import math

# ButtonUnmask: press the button, then pick up the container(s) hiding the named cube(s).
# Memory: cube positions are read from the conditioning video (front camera, before the
# containers cover them); the cube pixel is then used as a point prompt on the current
# front image, which lands on the container that now covers it.

CAM = "front"
REPORT = {"log": []}


def log(*parts):
    text = " ".join(str(part) for part in parts)
    print(text)
    if len(REPORT["log"]) < 200:
        REPORT["log"].append(text[:400])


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
        out.append(("front_rgb", node.front_rgb))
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
    for index in range(count):
        try:
            element = node[index]
        except Exception:
            break
        collect(element, path + "[*]", depth + 1, streams, order)


def path_score(path):
    low = path.lower()
    score = 0
    if "front" in low:
        score += 4
    if "rgb" in low or "color" in low or "image" in low:
        score += 1
    for bad in ("wrist", "hand", "eye", "depth", "seg", "mask"):
        if bad in low:
            score -= 6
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


def classify(r, g, b):
    if r > 120 and g * 3 < r and b * 3 < r:
        return "red"
    if g > 120 and r * 2 < g and b * 2 < g:
        return "green"
    if b > 120 and r * 2 < b and g * 2 < b:
        return "blue"
    return None


def color_pixels(image, stride=1):
    shape = dims(image)
    if not is_image_dims(shape):
        return None
    height = shape[0]
    width = shape[1]
    rows = image_rows(image)
    scale = image_scale(rows, height, width)
    found = {"red": [], "green": [], "blue": []}
    for v in range(0, height, stride):
        row = rows[v]
        for u in range(0, width, stride):
            pixel = row[u]
            try:
                r = float(pixel[0]) * scale
                g = float(pixel[1]) * scale
                b = float(pixel[2]) * scale
            except Exception:
                continue
            name = classify(r, g, b)
            if name is not None:
                found[name].append((u, v))
    found["size"] = (width, height)
    return found


def median(values):
    ordered = sorted(values)
    if len(ordered) == 0:
        return None
    return ordered[len(ordered) // 2]


def robust_centroid(pixels):
    mu = median([p[0] for p in pixels])
    mv = median([p[1] for p in pixels])
    near = [p for p in pixels if abs(p[0] - mu) <= 10 and abs(p[1] - mv) <= 10]
    if len(near) == 0:
        near = pixels
    return (sum(p[0] for p in near) / len(near), sum(p[1] for p in near) / len(near))


def image_diff(image_a, image_b):
    sa = dims(image_a)
    sb = dims(image_b)
    if not is_image_dims(sa) or not is_image_dims(sb) or sa[0] != sb[0] or sa[1] != sb[1]:
        return None
    ra = image_rows(image_a)
    rb = image_rows(image_b)
    ka = image_scale(ra, sa[0], sa[1])
    kb = image_scale(rb, sb[0], sb[1])
    total = 0.0
    count = 0
    for v in range(0, sa[0], 8):
        for u in range(0, sa[1], 8):
            try:
                for c in range(3):
                    total += abs(float(ra[v][u][c]) * ka - float(rb[v][u][c]) * kb)
                count += 3
            except Exception:
                pass
    if count == 0:
        return None
    return total / count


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

def robot_state():
    return get_robot_state()


STATE0 = robot_state()
BASE = STATE0.base_frame
try:
    START_JOINTS = [float(value) for value in STATE0.joint_positions["primary"]]
except Exception:
    START_JOINTS = None
EE0 = STATE0.end_effector_poses["primary"]
Q0 = qnorm(tuple(float(value) for value in EE0.quaternion_wxyz))
R0 = rot_of(Q0)
if R0[2][2] > -0.9:
    # not pointing down: build a canonical top-down orientation (roll = pi about base x)
    Q0 = qnorm(qmul(qz(math.atan2(R0[1][0], R0[0][0])), (0.0, 1.0, 0.0, 0.0)))
    R0 = rot_of(Q0)
YAW0 = math.atan2(R0[1][0], R0[0][0])
log("start ee", [round(float(v), 3) for v in EE0.position], "q0", [round(v, 3) for v in Q0], "yaw0", round(YAW0, 3), "frame", BASE)

STEPS = {"total": 0}


def note_steps(res):
    try:
        STEPS["total"] += int(res.steps_executed)
    except Exception:
        pass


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
    if not ok and retry:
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


def do_open():
    try:
        note_steps(open_gripper())
    except Exception as exc:
        log("open exception", str(exc)[:200])


def do_close():
    try:
        note_steps(close_gripper())
    except Exception as exc:
        log("close exception", str(exc)[:200])


def gripper_reading():
    state = robot_state()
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


# ----------------------------------------------------------------------------- perception helpers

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


def cand_score(cand):
    try:
        return float(cand.score)
    except Exception:
        return 0.0


def cand_box(cand):
    try:
        box = cand.box_xyxy
        return [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
    except Exception:
        return None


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


def cloud_of(cand):
    try:
        pts = cloud_pts(mask_to_point_cloud(cand, CAM, target_frame=BASE))
        if len(pts) > 0:
            return pts
    except Exception as exc:
        log("mask_to_point_cloud(cand) failed", str(exc)[:160])
    try:
        pts = cloud_pts(mask_to_point_cloud(cand.mask, CAM, target_frame=BASE))
        if len(pts) > 0:
            return pts
    except Exception as exc:
        log("mask_to_point_cloud(mask) failed", str(exc)[:160])
    return []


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


def geom(pts, top_band=0.008, top_q=0.95):
    if len(pts) < 10:
        return None
    zs = [p[2] for p in pts]
    top = quantile(zs, top_q)
    tops = [p for p in pts if p[2] > top - top_band]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(tops) >= 8:
        cx = sum(p[0] for p in tops) / len(tops)
        cy = sum(p[1] for p in tops) / len(tops)
        yaw = min_rect_angle([(p[0], p[1]) for p in tops])
    else:
        cx = median(xs)
        cy = median(ys)
        yaw = None
    return {
        "cx": cx, "cy": cy, "top": top, "yaw": yaw, "n": len(pts), "ntop": len(tops),
        "ext_x": quantile(xs, 0.95) - quantile(xs, 0.05),
        "ext_y": quantile(ys, 0.95) - quantile(ys, 0.05),
        "low": quantile(zs, 0.05),
    }


def compact(g, limit=0.10):
    return g is not None and g["n"] >= 15 and g["ext_x"] < limit and g["ext_y"] < limit


def gsum(g):
    if g is None:
        return None
    return {k: (round(v, 4) if v is not None and k != "n" and k != "ntop" else v) for k, v in g.items()}


def current_front_image():
    obs = None
    try:
        obs = get_observation([CAM])
    except Exception:
        try:
            obs = get_observation()
        except Exception as exc:
            log("get_observation failed", str(exc)[:160])
            return None
    streams = {}
    order = []
    try:
        collect(obs, "obs", 0, streams, order)
    except Exception as exc:
        log("collect(obs) failed", str(exc)[:160])
    best = None
    best_score = None
    for path in order:
        if len(streams[path]) == 0:
            continue
        score = path_score(path)
        if best_score is None or score > best_score:
            best_score = score
            best = path
    if best is None:
        return None
    return streams[best][-1]


def text_candidates(prompts, limit=10):
    out = []
    for prompt in prompts:
        try:
            found = segment_text(CAM, prompt)
        except Exception as exc:
            log("segment_text failed", prompt, str(exc)[:120])
            continue
        cands = seg_list(found)
        for cand in cands[:limit]:
            pts = cloud_of(cand)
            g = geom(pts)
            if g is None:
                continue
            out.append({"prompt": prompt, "score": cand_score(cand), "box": cand_box(cand), "g": g})
        if len(out) > 0:
            break
    return out


CONTAINER_PROMPTS = ("white box", "white container", "white cube", "box", "container")


def container_candidates(min_top=None):
    out = []
    for item in text_candidates(CONTAINER_PROMPTS):
        g = item["g"]
        if not compact(g, 0.09):
            continue
        if min_top is not None and g["top"] < min_top:
            continue
        duplicate = False
        for other in out:
            if math.hypot(other["g"]["cx"] - g["cx"], other["g"]["cy"] - g["cy"]) < 0.025:
                duplicate = True
        if not duplicate:
            out.append(item)
    return out


CONT_CACHE = {}


def cached_containers(min_top):
    key = str(min_top)
    if key not in CONT_CACHE:
        CONT_CACHE[key] = container_candidates(min_top)
    return CONT_CACHE[key]


def container_at_pixel(u, v, min_top=None):
    best = None
    for order_index in range(2):
        prompt = [[float(u), float(v)]] if order_index == 0 else [[float(v), float(u)]]
        try:
            found = segment_points(CAM, prompt)
            cands = seg_list(found)
        except Exception as exc:
            log("segment_points failed", str(exc)[:160])
            cands = []
        for cand in cands[:5]:
            box = cand_box(cand)
            if box is not None and not (box[0] - 4 <= u <= box[2] + 4 and box[1] - 4 <= v <= box[3] + 4):
                log("point-prompt cand box", box, "does not contain", round(u, 1), round(v, 1))
                continue
            g = geom(cloud_of(cand))
            log("point-prompt cand", order_index, round(u, 1), round(v, 1), gsum(g))
            if not compact(g, 0.09):
                continue
            if min_top is not None and g["top"] < min_top:
                continue
            if best is None or g["n"] > best["n"]:
                best = g
        if best is not None:
            break
    if best is not None:
        # hedge against a partial point-prompt mask: prefer a fuller text-prompt mask of the same object
        near = None
        near_d = None
        for item in cached_containers(min_top):
            d = math.hypot(item["g"]["cx"] - best["cx"], item["g"]["cy"] - best["cy"])
            if d < 0.035 and (near_d is None or d < near_d):
                near_d = d
                near = item["g"]
        if near is not None:
            if near["top"] > best["top"] + 0.008 or (abs(near["top"] - best["top"]) <= 0.008 and near["ntop"] > best["ntop"] * 1.5):
                log("using fuller text mask", gsum(near), "instead of", gsum(best))
                return near
        return best
    # fallback: text candidates whose box contains the pixel (smallest box), else nearest box centre
    cands = cached_containers(min_top)
    pick = None
    pick_key = None
    for item in cands:
        box = item["box"]
        if box is None:
            continue
        inside = box[0] - 3 <= u <= box[2] + 3 and box[1] - 3 <= v <= box[3] + 3
        area = (box[2] - box[0]) * (box[3] - box[1])
        dist = math.hypot((box[0] + box[2]) / 2.0 - u, (box[1] + box[3]) / 2.0 - v)
        key = (0 if inside else 1, area if inside else dist)
        if pick_key is None or key < pick_key:
            pick_key = key
            pick = item
    if pick is not None:
        log("container via text fallback", pick["prompt"], gsum(pick["g"]))
        return pick["g"]
    return None


# ----------------------------------------------------------------------------- task parsing

def parse_targets(text):
    low = text.lower()
    targets = []
    marker = "hiding the "
    start = 0
    while True:
        index = low.find(marker, start)
        if index < 0:
            break
        rest = low[index + len(marker):]
        end = rest.find(" cube")
        if end < 0:
            end = rest.find(",")
        word = rest[:end].strip() if end >= 0 else rest.strip()
        if " " in word:
            word = word.split(" ")[-1]
        targets.append(word)
        start = index + len(marker)
    return targets


LANG = str(get_task_context().language)
TARGETS = parse_targets(LANG)
NEED_BUTTON = "button" in LANG.lower()
REPORT["language"] = LANG
REPORT["targets"] = TARGETS
log("language:", LANG, "targets:", TARGETS)
try:
    log("controller:", str(cam_robomme.get_controller_metadata())[:600])
except Exception as exc:
    log("controller metadata failed", str(exc)[:120])
try:
    log("task meta:", str(cam_robomme.get_task_metadata())[:400])
except Exception as exc:
    log("task metadata failed", str(exc)[:120])


# ----------------------------------------------------------------------------- memory: conditioning video

def read_video_streams():
    video = None
    try:
        video = cam_robomme.get_conditioning_video()
    except Exception as exc:
        log("get_conditioning_video() failed", str(exc)[:160])
        try:
            video = cam_robomme.get_conditioning_video(CAM)
        except Exception as exc2:
            log("get_conditioning_video(front) failed", str(exc2)[:160])
            return {}, []
    log("video repr:", str(video)[:300])
    streams = {}
    order = []
    try:
        collect(video, "video", 0, streams, order)
    except Exception as exc:
        log("collect(video) failed", str(exc)[:160])
    for path in order:
        log("video stream", path, "frames", len(streams[path]))
    return streams, order


def cube_pixels_from_video(current_image):
    streams, order = read_video_streams()
    ranked = []
    for path in order:
        if len(streams[path]) == 0:
            continue
        diff = None
        if current_image is not None:
            try:
                diff = image_diff(streams[path][-1], current_image)
            except Exception:
                diff = None
        ranked.append((path_score(path) - (0 if diff is None else diff / 10.0), path, diff))
    ranked = sorted(ranked, reverse=True)
    for score, path, diff in ranked:
        frames = streams[path]
        if len(frames) > 80:
            picked = []
            for k in range(80):
                picked.append(frames[int(k * (len(frames) - 1) / 79.0)])
            frames = picked
        best = {}
        size = None
        for frame in frames:
            try:
                found = color_pixels(frame, 2)
            except Exception as exc:
                log("color scan failed", str(exc)[:120])
                found = None
            if found is None:
                continue
            size = found["size"]
            for name in ("red", "green", "blue"):
                count = len(found[name])
                if count >= 4 and (name not in best or count >= best[name][0]):
                    best[name] = (count, frame)
        result = {}
        for name in best:
            fine = color_pixels(best[name][1], 1)
            if fine is None or len(fine[name]) < 6:
                continue
            centre = robust_centroid(fine[name])
            result[name] = {"u": centre[0], "v": centre[1], "count": len(fine[name]), "size": fine["size"]}
        log("stream", path, "diff_to_current", diff, "cubes", {k: (round(r["u"], 1), round(r["v"], 1), r["count"]) for k, r in result.items()})
        if len(result) > 0:
            return result, path
    return {}, None


CURRENT = current_front_image()
CUR_SIZE = None
CUR_COLORS = None
if CURRENT is not None:
    try:
        CUR_COLORS = color_pixels(CURRENT, 2)
        CUR_SIZE = CUR_COLORS["size"]
    except Exception as exc:
        log("current color scan failed", str(exc)[:160])
log("current image size", CUR_SIZE, "visible colors", None if CUR_COLORS is None else {k: len(CUR_COLORS[k]) for k in ("red", "green", "blue")})

CUBES = {}
CUBE_SOURCE = None
try:
    CUBES, CUBE_SOURCE = cube_pixels_from_video(CURRENT)
except Exception as exc:
    log("video cube extraction failed", str(exc)[:200])
REPORT["cube_pixels"] = {k: (round(v["u"], 1), round(v["v"], 1)) for k, v in CUBES.items()}
REPORT["cube_source"] = CUBE_SOURCE

# cubes still visible now -> containers have not covered them yet; remember the current pixels
COVERED_NOW = True
if CUR_COLORS is not None:
    for name in TARGETS:
        if name in ("red", "green", "blue") and len(CUR_COLORS[name]) >= 6:
            COVERED_NOW = False
            if name not in CUBES:
                centre = robust_centroid(CUR_COLORS[name])
                CUBES[name] = {"u": centre[0], "v": centre[1], "count": len(CUR_COLORS[name]), "size": CUR_COLORS["size"]}
log("covered now:", COVERED_NOW)


def scaled_pixel(name):
    info = CUBES[name]
    u = info["u"]
    v = info["v"]
    if CUR_SIZE is not None and info["size"] is not None and info["size"][0] > 0 and info["size"][1] > 0:
        u = u * CUR_SIZE[0] / float(info["size"][0])
        v = v * CUR_SIZE[1] / float(info["size"][1])
    return u, v


# ----------------------------------------------------------------------------- button

def locate_button(max_top=None):
    prompts = ("button", "push button", "gray button", "round button", "white button")
    best = None
    best_key = None
    for prompt in prompts:
        items = text_candidates((prompt,))
        for item in items:
            g = item["g"]
            if not compact(g, 0.12):
                continue
            if max_top is not None and g["top"] > max_top:
                continue
            key = item["score"]
            if best_key is None or key > best_key:
                best_key = key
                best = item
        if best is not None:
            break
    if best is None:
        return None
    pts_g = best["g"]
    log("button", best["prompt"], round(best["score"], 3), gsum(pts_g))
    return best


def button_target(item):
    # press the cap: the highest points of the button cloud
    return item["g"]


def press_button(bg):
    cap = bg
    top = cap["top"]
    above = (cap["cx"], cap["cy"], top + 0.10)
    do_close()
    move(above, Q0, tol=0.015, steps=250, label="above-button")
    move((cap["cx"], cap["cy"], top - 0.010), Q0, tol=0.01, steps=150, retry=False, label="press")
    move(above, Q0, tol=0.02, steps=200, label="release-button")


# ----------------------------------------------------------------------------- containers

HELD_MIN = 0.004
GRIP = {"last": None}


def color_count_now(name):
    if name not in ("red", "green", "blue"):
        return None
    image = current_front_image()
    if image is None:
        return None
    found = color_pixels(image, 2)
    if found is None:
        return None
    return len(found[name])


def lifted_ok(name, width):
    # the hidden cube becomes visible once its container is lifted (stride-2 count)
    count = color_count_now(name)
    log("verify lift", name, "cube pixels", count, "gripper", width)
    if count is not None:
        return count >= 5
    if width is not None:
        return width > HELD_MIN
    return None


def grasp_container(g, label):
    quat = grip_quat(g["yaw"])
    top = g["top"]
    do_open()
    move((g["cx"], g["cy"], top + 0.10), quat, tol=0.015, steps=250, label=label + "-above")
    move((g["cx"], g["cy"], top - 0.012), quat, tol=0.01, steps=150, label=label + "-descend")
    do_close()
    width = gripper_reading()
    move((g["cx"], g["cy"], top + 0.13), quat, tol=0.02, steps=200, label=label + "-lift")
    log(label, "gripper reading after close", width)
    GRIP["last"] = width
    held = None
    if width is not None:
        held = width > HELD_MIN
    return held


def place_back(g, label):
    quat = grip_quat(g["yaw"])
    top = g["top"]
    move((g["cx"], g["cy"], top - 0.008), quat, tol=0.01, steps=200, label=label + "-putback")
    do_open()
    move((g["cx"], g["cy"], top + 0.09), quat, tol=0.02, steps=200, label=label + "-retreat")


def relocate_near(g, min_top):
    best = None
    best_d = None
    for item in container_candidates(min_top):
        d = math.hypot(item["g"]["cx"] - g["cx"], item["g"]["cy"] - g["cy"])
        if d < 0.07 and (best_d is None or d < best_d):
            best_d = d
            best = item["g"]
    return best


def pick_with_retry(g, label, min_top, name):
    width = grasp_container(g, label)
    held = lifted_ok(name, GRIP["last"])
    if held is False:
        log(label, "grasp looks empty; retrying")
        do_open()
        again = relocate_near(g, min_top)
        if again is not None:
            g = again
        grasp_container(g, label + "-retry")
        held = lifted_ok(name, GRIP["last"])
    return g, held


def cube_seen_now(name, cg):
    image = current_front_image()
    if image is not None:
        found = color_pixels(image, 2)
        if found is not None and name in found:
            return len(found[name]) >= 4
    for item in text_candidates((name + " cube",)):
        g = item["g"]
        if item["score"] >= 0.3 and math.hypot(g["cx"] - cg["cx"], g["cy"] - cg["cy"]) < 0.06 and g["top"] < cg["top"] - 0.02:
            return True
    return False


# ----------------------------------------------------------------------------- main

def localize_targets(min_top):
    found = {}
    for name in TARGETS:
        if name in CUBES:
            u, v = scaled_pixel(name)
            g = container_at_pixel(u, v, min_top)
            log("target", name, "pixel", round(u, 1), round(v, 1), "container", gsum(g))
            if g is not None:
                found[name] = g
    return found


REPORT["covered_now"] = COVERED_NOW
CONTAINERS = {}
BUTTON = None

if COVERED_NOW:
    CONTAINERS = localize_targets(None)
cont_tops = [g["top"] for g in CONTAINERS.values()]
button_item = None
if NEED_BUTTON:
    max_top = None
    if len(cont_tops) > 0:
        max_top = min(cont_tops) - 0.02
    button_item = locate_button(max_top)
    if button_item is None and max_top is not None:
        button_item = locate_button(None)
if button_item is not None:
    BUTTON = button_target(button_item)
    # containers must be clearly taller than the button
    for name in list(CONTAINERS.keys()):
        if CONTAINERS[name]["top"] < BUTTON["top"] + 0.015:
            log("discarding container for", name, "- not taller than button")
            CONTAINERS.pop(name)
REPORT["button"] = gsum(BUTTON)

if NEED_BUTTON:
    if BUTTON is not None:
        press_button(BUTTON)
    else:
        log("button not found; skipping press")
    do_open()

MIN_TOP = None
if BUTTON is not None:
    MIN_TOP = BUTTON["top"] + 0.015

if len(CONTAINERS) < len([t for t in TARGETS if t in CUBES]):
    # containers were not there (or not found) at the start: clear the view and look again
    if START_JOINTS is not None:
        try:
            note_steps(move_to_joints(START_JOINTS, tolerance=0.02, max_steps=200))
        except Exception as exc:
            log("move_to_joints failed", str(exc)[:160])
    for wait_round in range(4):
        image = current_front_image()
        visible = False
        if image is not None:
            found = color_pixels(image, 2)
            if found is not None:
                for name in TARGETS:
                    if name in found and len(found[name]) >= 6:
                        visible = True
        if not visible:
            break
        log("cubes still visible; waiting")
        ee = robot_state().end_effector_poses["primary"].position
        move((float(ee[0]), float(ee[1]), float(ee[2]) + 0.02), Q0, tol=0.02, steps=40, retry=False, label="wait")
    again = localize_targets(MIN_TOP)
    for name in again:
        if name not in CONTAINERS:
            CONTAINERS[name] = again[name]

REPORT["containers"] = {k: gsum(v) for k, v in CONTAINERS.items()}

picked = []
peek_pool = None
for index, name in enumerate(TARGETS):
    last = index == len(TARGETS) - 1
    label = "target" + str(index) + "-" + name
    g = CONTAINERS.get(name)
    if g is not None:
        g, held = pick_with_retry(g, label, MIN_TOP, name)
        picked.append({"color": name, "held": held, "container": gsum(g)})
        if not last:
            place_back(g, label)
        continue
    # fallback without memory: peek under candidate containers
    log("no memory for", name, "- peeking")
    if peek_pool is None:
        peek_pool = [item["g"] for item in container_candidates(MIN_TOP)]
    found_here = None
    for k, cg in enumerate(list(peek_pool)):
        skip = False
        for other in CONTAINERS.values():
            if math.hypot(other["cx"] - cg["cx"], other["cy"] - cg["cy"]) < 0.03:
                skip = True
        if skip:
            continue
        grasp_container(cg, label + "-peek" + str(k))
        if cube_seen_now(name, cg):
            found_here = cg
            CONTAINERS[name] = cg
            break
        place_back(cg, label + "-peek" + str(k))
        if STEPS["total"] > 1100:
            break
    picked.append({"color": name, "peeked": found_here is not None})
    if found_here is not None and not last:
        place_back(found_here, label)

REPORT["picked"] = picked
REPORT["steps"] = STEPS["total"]
log("done; steps", STEPS["total"])
result = REPORT
