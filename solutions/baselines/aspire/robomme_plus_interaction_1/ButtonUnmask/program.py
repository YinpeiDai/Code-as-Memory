import math

# v02: live reveal observed from home (no conditioning video); see notes/CHANGELOG.md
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


# hue centre (deg) and half-width for chromatic names; achromatic names handled separately

def hsv(r, g, b):
    mx = max(r, g, b)
    mn = min(r, g, b)
    d = mx - mn
    if d <= 1e-6:
        return 0.0, 0.0, mx
    if mx == r:
        h = 60.0 * (((g - b) / d) % 6.0)
    elif mx == g:
        h = 60.0 * ((b - r) / d + 2.0)
    else:
        h = 60.0 * ((r - g) / d + 4.0)
    return h, d / mx, mx



def components(pixels, stride):
    # 8-connected components on a (possibly strided) pixel list
    have = set(pixels)
    seen = set()
    comps = []
    for p in pixels:
        if p in seen:
            continue
        seen.add(p)
        queue = [p]
        head = 0
        while head < len(queue):
            cu, cv = queue[head]
            head += 1
            for du in (-stride, 0, stride):
                for dv in (-stride, 0, stride):
                    q = (cu + du, cv + dv)
                    if q in have and q not in seen:
                        seen.add(q)
                        queue.append(q)
        comps.append(queue)
    keyed = sorted([(-len(comp), index) for index, comp in enumerate(comps)])
    return [comps[pair[1]] for pair in keyed]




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
    return {k: (round(v, 4) if v is not None and k != "n" and k != "ntop" else v) for k, v in g.items() if k != "quat"}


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


def text_candidates(prompts, limit=12):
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
        if not compact(g, 0.10):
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
            if not compact(g, 0.10):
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

# ----------------------------------------------------------------------------- task parsing

PALETTE = (("red", 0.0), ("orange", 33.0), ("yellow", 58.0), ("green", 120.0), ("cyan", 182.0),
           ("blue", 235.0), ("purple", 280.0), ("pink", 322.0))
ALIAS = {"crimson": "red", "maroon": "red", "scarlet": "red", "gold": "yellow", "golden": "yellow",
         "lime": "green", "teal": "cyan", "turquoise": "cyan", "aqua": "cyan", "navy": "blue",
         "violet": "purple", "indigo": "purple", "lavender": "purple", "magenta": "pink",
         "brown": "orange", "grey": "gray", "silver": "gray"}
KNOWN = set([p[0] for p in PALETTE] + list(ALIAS.keys()) + ["gray", "white", "black"])


def canon(name):
    return ALIAS.get(name, name)


def parse_targets(text):
    low = text.lower()
    for ch in ",.;:!?()":
        low = low.replace(ch, " ")
    words = low.split()
    targets = []
    for index, word in enumerate(words):
        if word.startswith("cube") and index > 0:
            pick = None
            if words[index - 1] in KNOWN:
                pick = words[index - 1]
            elif index > 1 and words[index - 2] in KNOWN:
                pick = words[index - 2]
            if pick is not None:
                targets.append(canon(pick))
    if len(targets) == 0:
        for word in words:
            if word in KNOWN:
                targets.append(canon(word))
    return targets


LANG = str(get_task_context().language)
TARGETS = parse_targets(LANG)
NEED_BUTTON = "button" in LANG.lower()
REPORT["language"] = LANG
REPORT["targets"] = TARGETS
log("language:", LANG, "targets:", TARGETS)
try:
    log("controller:", str(cam_robomme.get_controller_metadata())[:300])
except Exception as exc:
    log("controller metadata failed", str(exc)[:120])
try:
    log("task meta:", str(cam_robomme.get_task_metadata())[:500])
except Exception as exc:
    log("task metadata failed", str(exc)[:120])


# ----------------------------------------------------------------------------- live observation

def pixel_label(r, g, b):
    mx = max(r, g, b)
    mn = min(r, g, b)
    d = mx - mn
    if d >= 40 and d >= 0.45 * mx:
        h, s, v = hsv(r, g, b)
        best = None
        best_d = None
        for name, centre in PALETTE:
            dist = abs(((h - centre) + 180.0) % 360.0 - 180.0)
            if best_d is None or dist < best_d:
                best_d = dist
                best = name
        return best
    if mx > 0 and d < 0.12 * mx:
        if 85 < mx < 175:
            return "gray"
        if mx < 50:
            return "black"
        if mn > 175:
            return "white"
    return None


def scan_blobs(image, background, min_change=70, strict=False):
    # colour blobs among pixels that changed w.r.t. the background frame (any table texture);
    # strict=True: no background, only strongly saturated pixels (cubes, not wood)
    shape = dims(image)
    if not is_image_dims(shape):
        return {}
    height = shape[0]
    width = shape[1]
    rows = image_rows(image)
    ks = image_scale(rows, height, width)
    brow = None
    kb = 1.0
    if background is not None:
        bshape = dims(background)
        if bshape is not None and bshape[0] == height and bshape[1] == width:
            brow = image_rows(background)
            kb = image_scale(brow, height, width)
    pix = {}
    for v in range(height):
        row = rows[v]
        brow_v = brow[v] if brow is not None else None
        for u in range(width):
            p = row[u]
            r = float(p[0]) * ks
            g = float(p[1]) * ks
            b = float(p[2]) * ks
            if brow_v is not None:
                q = brow_v[u]
                change = abs(r - float(q[0]) * kb) + abs(g - float(q[1]) * kb) + abs(b - float(q[2]) * kb)
                if change < min_change:
                    continue
            elif strict:
                mx = max(r, g, b)
                if mx < 60 or (mx - min(r, g, b)) < 0.85 * mx:
                    continue
            label = pixel_label(r, g, b)
            if label is None or label == "white":
                continue
            if label not in pix:
                pix[label] = []
            pix[label].append((u, v))
    out = {}
    max_n = 0.03 * width * height
    for label in pix:
        for comp in components(pix[label], 1):
            if len(comp) < 8:
                break
            if len(comp) > max_n:
                continue
            us = [p[0] for p in comp]
            vs = [p[1] for p in comp]
            span = max(max(us) - min(us), max(vs) - min(vs))
            if span > 0.2 * max(width, height):
                continue
            if label == "gray" and len(comp) > 300:
                continue
            if label not in out:
                out[label] = []
            out[label].append({"u": sum(us) / float(len(comp)), "v": sum(vs) / float(len(comp)), "n": len(comp), "span": span})
    return out


HOLD = {"joints": START_JOINTS, "grip": 0.0, "step_ok": True}
TERMINATED = {"flag": False}


def advance(ticks):
    # hold the arm still and let the scene evolve
    for tick in range(ticks):
        if HOLD["step_ok"] and HOLD["joints"] is not None:
            try:
                res = step(RobotAction({"primary": ArmCommand("joint_position", list(HOLD["joints"]), gripper_position=HOLD["grip"])}))
                STEPS["total"] += 1
                term = False
                try:
                    term = bool(res.terminated) or bool(res.truncated)
                except Exception:
                    term = False
                if term:
                    TERMINATED["flag"] = True
                    log("episode terminated during observation")
                    return False
                continue
            except Exception as exc:
                log("step() failed, falling back to small moves:", str(exc)[:240])
                HOLD["step_ok"] = False
        ee = robot_state().end_effector_poses["primary"].position
        dz = 0.01 if tick % 2 == 0 else -0.01
        move((float(ee[0]), float(ee[1]), float(ee[2]) + dz), Q0, tol=0.02, steps=8, retry=False, label="hold")
        return True
    return True


def cube_xyz(name, u, v):
    # 3D position of a visible cube: point prompt at its pixel, small cloud
    best = None
    for order_index in range(2):
        prompt = [[float(u), float(v)]] if order_index == 0 else [[float(v), float(u)]]
        try:
            cands = seg_list(segment_points(CAM, prompt))
        except Exception as exc:
            log("cube segment_points failed", str(exc)[:160])
            cands = []
        for cand in cands[:5]:
            box = cand_box(cand)
            if box is not None and not (box[0] - 3 <= u <= box[2] + 3 and box[1] - 3 <= v <= box[3] + 3):
                continue
            pts = cloud_of(cand)
            g = geom(pts)
            if g is None or g["ext_x"] > 0.06 or g["ext_y"] > 0.06 or g["n"] < 5:
                continue
            if best is None or g["ext_x"] + g["ext_y"] < best["ext_x"] + best["ext_y"]:
                best = g
        if best is not None:
            break
    if best is None:
        for item in text_candidates((name + " cube",), 8):
            box = item["box"]
            g = item["g"]
            if box is None or not (box[0] - 3 <= u <= box[2] + 3 and box[1] - 3 <= v <= box[3] + 3):
                continue
            if g["ext_x"] > 0.06 or g["ext_y"] > 0.06:
                continue
            best = g
            break
    if best is None:
        return None
    return {"x": best["cx"], "y": best["cy"], "top": best["top"], "ext": round(max(best["ext_x"], best["ext_y"]), 4)}


SEEN = {}
COVERED = {}


def update_memory(blobs, tick):
    for name in TARGETS:
        rec = SEEN.get(name)
        cands = blobs.get(name, [])
        blob = cands[0] if len(cands) > 0 else None
        if blob is not None and rec is not None and len(cands) > 1:
            # keep following the same cube if several blobs share the colour
            blob = None
            for cand in cands:
                if math.hypot(cand["u"] - rec["u"], cand["v"] - rec["v"]) < 15:
                    blob = cand
                    break
            if blob is None:
                blob = cands[0]
        if blob is None:
            if rec is not None:
                rec["missing"] += 1
                if rec["missing"] >= 2 and name not in COVERED:
                    COVERED[name] = tick
                    log("tick", tick, name, "covered (last seen", rec["tick"], ")")
            continue
        if rec is None:
            rec = {"u": blob["u"], "v": blob["v"], "n": blob["n"], "max_n": blob["n"], "tick": tick,
                   "first": tick, "missing": 0, "hits": 1, "xyz": None, "xyz_uv": None}
            SEEN[name] = rec
            log("tick", tick, name, "appeared at", round(blob["u"], 1), round(blob["v"], 1), "n", blob["n"])
            continue
        rec["missing"] = 0
        rec["hits"] += 1
        if name in COVERED:
            log("tick", tick, name, "visible again")
            COVERED.pop(name)
        if blob["n"] >= 0.6 * rec["max_n"]:
            rec["u"] = blob["u"]
            rec["v"] = blob["v"]
            rec["n"] = blob["n"]
            rec["tick"] = tick
        if blob["n"] > rec["max_n"]:
            rec["max_n"] = blob["n"]
        if blob["n"] >= 0.8 * rec["max_n"] and rec["hits"] >= 2:
            moved = rec["xyz_uv"] is None or math.hypot(rec["xyz_uv"][0] - blob["u"], rec["xyz_uv"][1] - blob["v"]) > 2.5
            if moved:
                xyz = cube_xyz(name, blob["u"], blob["v"])
                if xyz is not None:
                    rec["xyz"] = xyz
                    rec["xyz_uv"] = (blob["u"], blob["v"])
                    log("tick", tick, name, "3D", xyz, "at px", round(blob["u"], 1), round(blob["v"], 1))


def observe(background, max_ticks, poll=3, label="obs"):
    tick = 0
    still = 0
    prev = None
    while tick < max_ticks and not TERMINATED["flag"]:
        if not advance(poll):
            break
        tick += poll
        image = current_front_image()
        if image is None:
            continue
        blobs = scan_blobs(image, background)
        update_memory(blobs, STEPS["total"])
        change = None
        if prev is not None:
            change = image_diff(image, prev)
        prev = image
        if change is not None and change < 0.6:
            still += 1
        else:
            still = 0
        if tick % 15 == 0:
            log(label, "tick", STEPS["total"], "change", None if change is None else round(change, 2), "blobs",
                {k: [(round(b["u"]), round(b["v"]), b["n"]) for b in blobs[k][:3]] for k in blobs})
        seen_all = len([t for t in TARGETS if t in SEEN]) == len(TARGETS)
        covered_all = len([t for t in TARGETS if t in COVERED]) == len(TARGETS)
        chroma_left = len([k for k in blobs if k not in ("gray", "black")]) > 0
        if seen_all and covered_all and not chroma_left and still >= 8:
            log(label, "done: all targets seen and covered, no cube left uncovered, scene still; tick", STEPS["total"])
            return "covered"
        if seen_all and covered_all and still >= 40:
            log(label, "done: all targets covered (other colours remain); tick", STEPS["total"])
            return "covered"
        if len(SEEN) > 0 and still >= 40:
            log(label, "scene still for long with uncovered/unseen targets; tick", STEPS["total"])
            return "stalled"
        if len(SEEN) == 0 and still >= 60 and tick >= 150:
            log(label, "nothing appearing; tick", STEPS["total"])
            return "empty"
    return "timeout"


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
    log("button", best["prompt"], round(best["score"], 3), gsum(best["g"]))
    return best["g"]


def press_button(cap):
    top = cap["top"]
    above = (cap["cx"], cap["cy"], top + 0.10)
    do_close()
    move(above, Q0, tol=0.015, steps=150, label="above-button")
    move((cap["cx"], cap["cy"], top - 0.015), Q0, tol=0.008, steps=60, retry=False, label="press")
    try:
        log("press reached ee z", round(float(robot_state().end_effector_poses["primary"].position[2]), 4), "button top", round(top, 4))
    except Exception:
        pass
    move(above, Q0, tol=0.02, steps=120, label="release-button")


# ----------------------------------------------------------------------------- containers

HELD_MIN = 0.08


FINGER_OFFSET = 0.045


def finger_clearance(g, quat, others):
    rot = rot_of(quat)
    ax = rot[0][1]
    ay = rot[1][1]
    norm = math.hypot(ax, ay)
    if norm < 1e-6:
        return None
    ax /= norm
    ay /= norm
    best = None
    for sign in (-1.0, 1.0):
        fx = g["cx"] + sign * FINGER_OFFSET * ax
        fy = g["cy"] + sign * FINGER_OFFSET * ay
        for o in others:
            d = math.hypot(o[0] - fx, o[1] - fy)
            if best is None or d < best:
                best = d
    return best


def grasp_quat(g):
    # of the two face-aligned yaws, keep the default unless its fingers land on a neighbour
    base = grip_quat(g["yaw"])
    others = []
    for item in cached_containers(MIN_TOP):
        og = item["g"]
        d = math.hypot(og["cx"] - g["cx"], og["cy"] - g["cy"])
        if 0.03 < d < 0.15:
            others.append((og["cx"], og["cy"]))
    if len(others) == 0:
        return base
    alt = qnorm(qmul(qz(math.pi / 2.0), base))
    cb = finger_clearance(g, base, others)
    ca = finger_clearance(g, alt, others)
    log("finger clearance base", None if cb is None else round(cb, 3), "alt", None if ca is None else round(ca, 3))
    if cb is not None and ca is not None and cb < 0.045 and ca > cb + 0.01:
        return alt
    return base


def grasp_container(g, label):
    quat = grasp_quat(g)
    g["quat"] = quat
    top = g["top"]
    do_open()
    move((g["cx"], g["cy"], top + 0.09), quat, tol=0.02, steps=150, label=label + "-above")
    move((g["cx"], g["cy"], top - 0.013), quat, tol=0.01, steps=100, label=label + "-descend")
    do_close()
    width = gripper_reading()
    log(label, "gripper reading after close", width)
    if width is not None and width < HELD_MIN:
        return False
    move((g["cx"], g["cy"], top + 0.12), quat, tol=0.02, steps=120, label=label + "-lift")
    return True


def place_back(g, label):
    quat = g.get("quat", grip_quat(g["yaw"]))
    top = g["top"]
    move((g["cx"], g["cy"], top - 0.008), quat, tol=0.012, steps=120, label=label + "-putback")
    do_open()
    move((g["cx"], g["cy"], top + 0.09), quat, tol=0.02, steps=120, label=label + "-retreat")


def container_for(name, min_top):
    rec = SEEN.get(name)
    if rec is None:
        return None
    u, v = rec["u"], rec["v"]
    xyz = rec["xyz"]
    g = container_at_pixel(u, v, min_top)
    if xyz is None:
        log("container for", name, "(pixel only)", gsum(g))
        return g
    d = None
    if g is not None:
        d = math.hypot(g["cx"] - xyz["x"], g["cy"] - xyz["y"])
    if g is None or d > 0.03:
        near = None
        near_d = None
        for item in cached_containers(min_top):
            dd = math.hypot(item["g"]["cx"] - xyz["x"], item["g"]["cy"] - xyz["y"])
            if near_d is None or dd < near_d:
                near_d = dd
                near = item["g"]
        log("container for", name, "point-prompt d", None if d is None else round(d, 3), "nearest text d", None if near_d is None else round(near_d, 3))
        if near is not None and (d is None or near_d < d):
            g = near
            d = near_d
    if g is None:
        return None
    if d > 0.04:
        # containers were dropped onto the cubes: trust the remembered cube position
        log("container for", name, "far from cube memory; using cube xy", round(d, 3))
        g = dict(g)
        g["cx"] = xyz["x"]
        g["cy"] = xyz["y"]
    log("container for", name, gsum(g), "cube", xyz)
    return g


def relocate_near(g, min_top):
    best = None
    best_d = None
    for item in container_candidates(min_top):
        d = math.hypot(item["g"]["cx"] - g["cx"], item["g"]["cy"] - g["cy"])
        if d < 0.04 and (best_d is None or d < best_d):
            best_d = d
            best = item["g"]
    return best


# ----------------------------------------------------------------------------- main

BACKGROUND = current_front_image()
BUTTON = None
if NEED_BUTTON:
    BUTTON = locate_button(None)

STATIC = {}
if BACKGROUND is not None:
    # cubes already on the table at the first observation (no clean background)
    STATIC = scan_blobs(BACKGROUND, None, strict=True)
    log("static saturated blobs at start", {k: [(round(b["u"]), round(b["v"]), b["n"]) for b in STATIC[k][:3]] for k in STATIC})
    for name in TARGETS:
        if name in STATIC and name != "gray":
            blob = STATIC[name][0]
            SEEN[name] = {"u": blob["u"], "v": blob["v"], "n": blob["n"], "max_n": blob["n"], "tick": 0, "first": 0,
                          "missing": 0, "hits": 2, "xyz": cube_xyz(name, blob["u"], blob["v"]), "xyz_uv": (blob["u"], blob["v"])}
            log("target", name, "already visible at start", SEEN[name])

status = observe(BACKGROUND, 420, 3, "obs")
pressed = False
if status == "stalled" and NEED_BUTTON and BUTTON is not None:
    # maybe the covering is triggered by the button: press, return home, keep watching
    press_button(BUTTON)
    pressed = True
    if START_JOINTS is not None:
        try:
            note_steps(move_to_joints(START_JOINTS, tolerance=0.02, max_steps=150))
        except Exception as exc:
            log("move_to_joints failed", str(exc)[:160])
    status = observe(BACKGROUND, 240, 3, "obs2")
elif status == "stalled":
    log("stalled without a usable button; continuing")
REPORT["observe_status"] = status
REPORT["seen"] = {k: {"u": round(v["u"], 1), "v": round(v["v"], 1), "xyz": v["xyz"], "first": v["first"], "last": v["tick"]} for k, v in SEEN.items()}
REPORT["covered"] = COVERED
log("observation", status, "steps", STEPS["total"], "seen", REPORT["seen"], "covered", COVERED)

MIN_TOP = None
if BUTTON is not None:
    MIN_TOP = BUTTON["top"] + 0.015

CONTAINERS = {}
for name in TARGETS:
    if name in CONTAINERS:
        continue
    g = container_for(name, MIN_TOP)
    if g is not None:
        CONTAINERS[name] = g
REPORT["containers"] = {k: gsum(v) for k, v in CONTAINERS.items()}

if NEED_BUTTON and not pressed and not TERMINATED["flag"]:
    if BUTTON is None:
        BUTTON = locate_button(None if len(CONTAINERS) == 0 else min([g["top"] for g in CONTAINERS.values()]) - 0.02)
    if BUTTON is not None:
        press_button(BUTTON)
    else:
        log("button not found; skipping press")
REPORT["button"] = gsum(BUTTON)

picked = []
for index, name in enumerate(TARGETS):
    if TERMINATED["flag"]:
        break
    last = index == len(TARGETS) - 1
    label = "target" + str(index) + "-" + name
    g = CONTAINERS.get(name)
    if g is None:
        log("no container for", name, "- cannot pick safely")
        picked.append({"color": name, "held": None})
        continue
    held = grasp_container(g, label)
    if not held:
        log(label, "empty close; retrying once")
        do_open()
        ee = robot_state().end_effector_poses["primary"].position
        move((float(ee[0]), float(ee[1]), g["top"] + 0.09), grip_quat(g["yaw"]), tol=0.02, steps=80, retry=False, label=label + "-up")
        again = relocate_near(g, MIN_TOP)
        if again is not None:
            g = again
        held = grasp_container(g, label + "-retry")
    picked.append({"color": name, "held": held, "container": gsum(g), "steps": STEPS["total"]})
    if not last:
        place_back(g, label)

REPORT["picked"] = picked
REPORT["steps"] = STEPS["total"]
log("done; steps", STEPS["total"])
result = REPORT
