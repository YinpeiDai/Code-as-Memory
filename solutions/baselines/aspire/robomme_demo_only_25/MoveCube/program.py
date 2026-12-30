import math

# MoveCube (RoboMME): watch the conditioning video, then move the cube to the
# target "in the same manner as before".  Three manners exist in the demos:
#   push : gripper fully closed, cube pushed along the table with the fingers
#   peg  : the long stick is grasped and used as a broom to sweep the cube
#   pick : cube grasped top-down, carried and placed on the target
# The manner is read from the conditioning video (wrist-camera finger gap,
# then robot-state gripper width, then front-camera peg motion).

LOG = []


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    if len(LOG) < 300:
        LOG.append(text[:300])


REPORT = {"version": "v01_motion_fallbacks"}

# ---------------------------------------------------------------------------
# Generic structure discovery (no getattr available: explicit name table)
# ---------------------------------------------------------------------------
ATTR_NAMES = (
    "frames", "observations", "observation", "obs", "cameras", "camera_observations",
    "images", "image", "rgb", "color", "wrist", "front", "robot_state", "robot_states",
    "state", "states", "proprio", "proprioception", "gripper", "grippers", "gripper_position",
    "gripper_positions", "gripper_state", "gripper_states", "gripper_width", "gripper_widths",
    "fingers", "finger_positions", "steps", "video", "videos", "sequence", "camera_frames",
    "wrist_rgb", "front_rgb", "rgb_frames", "camera_images", "records", "samples", "items_list",
)


def get_attr(obj, name):
    if name == "frames":
        return obj.frames
    if name == "observations":
        return obj.observations
    if name == "observation":
        return obj.observation
    if name == "obs":
        return obj.obs
    if name == "cameras":
        return obj.cameras
    if name == "camera_observations":
        return obj.camera_observations
    if name == "images":
        return obj.images
    if name == "image":
        return obj.image
    if name == "rgb":
        return obj.rgb
    if name == "color":
        return obj.color
    if name == "wrist":
        return obj.wrist
    if name == "front":
        return obj.front
    if name == "robot_state":
        return obj.robot_state
    if name == "robot_states":
        return obj.robot_states
    if name == "state":
        return obj.state
    if name == "states":
        return obj.states
    if name == "proprio":
        return obj.proprio
    if name == "proprioception":
        return obj.proprioception
    if name == "gripper":
        return obj.gripper
    if name == "grippers":
        return obj.grippers
    if name == "gripper_position":
        return obj.gripper_position
    if name == "gripper_positions":
        return obj.gripper_positions
    if name == "gripper_state":
        return obj.gripper_state
    if name == "gripper_states":
        return obj.gripper_states
    if name == "gripper_width":
        return obj.gripper_width
    if name == "gripper_widths":
        return obj.gripper_widths
    if name == "fingers":
        return obj.fingers
    if name == "finger_positions":
        return obj.finger_positions
    if name == "steps":
        return obj.steps
    if name == "video":
        return obj.video
    if name == "videos":
        return obj.videos
    if name == "sequence":
        return obj.sequence
    if name == "camera_frames":
        return obj.camera_frames
    if name == "wrist_rgb":
        return obj.wrist_rgb
    if name == "front_rgb":
        return obj.front_rgb
    if name == "rgb_frames":
        return obj.rgb_frames
    if name == "camera_images":
        return obj.camera_images
    if name == "records":
        return obj.records
    if name == "samples":
        return obj.samples
    if name == "items_list":
        return obj.items_list
    raise ValueError("unknown attribute " + name)


def shape_of(obj):
    try:
        return tuple(int(v) for v in obj.shape)
    except Exception:
        return None


def is_string(obj):
    try:
        return str(obj) == obj
    except Exception:
        return False


def is_image(obj):
    shp = shape_of(obj)
    if shp is not None:
        return len(shp) == 3 and shp[2] in (3, 4) and shp[0] >= 32 and shp[1] >= 32
    try:
        if is_string(obj):
            return False
        if len(obj) >= 32 and len(obj[0]) >= 32 and len(obj[0][0]) in (3, 4):
            float(obj[0][0][0])
            return True
    except Exception:
        pass
    return False


def walk(obj, path, depth, out, budget):
    if budget[0] <= 0 or depth > 6:
        return
    budget[0] -= 1
    if is_image(obj):
        out.append(("img", path))
        return
    shp = shape_of(obj)
    if shp is not None:
        if len(shp) == 4 and shp[3] in (3, 4):
            out.append(("imgseq", path))
        elif len(shp) == 0:
            out.append(("num", path))
        else:
            out.append(("arr", path))
        return
    if is_string(obj):
        return
    keys = None
    try:
        keys = list(obj.keys())
    except Exception:
        keys = None
    if keys is not None:
        for key in keys[:60]:
            try:
                child = obj[key]
            except Exception:
                continue
            walk(child, path + [("k", key)], depth + 1, out, budget)
        return
    try:
        float(obj)
        out.append(("num", path))
        return
    except Exception:
        pass
    seq_len = None
    try:
        seq_len = len(obj)
    except Exception:
        seq_len = None
    if seq_len is not None and seq_len > 0:
        try:
            first = obj[0]
            if is_image(first):
                out.append(("imgseq", path))
            else:
                walk(first, path + [("i", seq_len)], depth + 1, out, budget)
        except Exception:
            pass
    for name in ATTR_NAMES:
        try:
            child = get_attr(obj, name)
        except Exception:
            continue
        if child is None:
            continue
        walk(child, path + [("a", name)], depth + 1, out, budget)


def path_text(path):
    parts = []
    for step in path:
        if step[0] == "k":
            parts.append("[" + str(step[1]) + "]")
        elif step[0] == "a":
            parts.append("." + str(step[1]))
        else:
            parts.append("[*" + str(step[1]) + "]")
    return "".join(parts)


def eval_path(root, path, expand_last=False):
    current = [root]
    for step in path:
        following = []
        for item in current:
            try:
                if step[0] == "k":
                    following.append(item[step[1]])
                elif step[0] == "a":
                    following.append(get_attr(item, step[1]))
                else:
                    count = len(item)
                    for index in range(count):
                        following.append(item[index])
            except Exception:
                pass
        current = following
    if expand_last:
        expanded = []
        for item in current:
            try:
                count = len(item)
                for index in range(count):
                    expanded.append(item[index])
            except Exception:
                pass
        current = expanded
    return current


# ---------------------------------------------------------------------------
# Image helpers (works on read-only arrays or nested lists)
# ---------------------------------------------------------------------------
def image_dims(img):
    shp = shape_of(img)
    if shp is not None:
        return shp[0], shp[1]
    return len(img), len(img[0])


def row_list(img, row):
    data = img[row]
    try:
        return data.tolist()
    except Exception:
        return [list(px) for px in data]


def image_scale(img):
    height, width = image_dims(img)
    peak = 0.0
    for row in (height // 4, height // 2, (3 * height) // 4):
        values = row_list(img, row)
        for px in values[:: max(1, width // 32)]:
            peak = max(peak, float(px[0]), float(px[1]), float(px[2]))
    return 255.0 if peak > 1.5 else 1.0


def finger_metric(img, scale):
    """Right edge (in 256-px units) of the left finger's dark pad, median over rows."""
    height, width = image_dims(img)
    dark = 70.0 * scale / 255.0
    values = []
    for base_row in (205, 210, 215, 220, 225, 230, 235):
        row = int(base_row * height / 256.0)
        if row >= height:
            continue
        px = row_list(img, row)
        x = 0
        while x < width and max(px[x][0], px[x][1], px[x][2]) >= dark:
            x += 1
        if x >= width:
            continue
        while x < width - 1 and max(px[x + 1][0], px[x + 1][1], px[x + 1][2]) < dark:
            x += 1
        values.append(x * 256.0 / width)
    if not values:
        return None
    values.sort()
    return values[len(values) // 2]


def classify_from_wrist(images):
    count = len(images)
    if count == 0:
        return None, {}
    stride = 1
    if count > 200:
        stride = 2
    scale = image_scale(images[count // 2])
    metrics = []
    for index in range(0, count, stride):
        try:
            value = finger_metric(images[index], scale)
        except Exception:
            value = None
        if value is not None:
            metrics.append(value)
    info = {"frames": count, "measured": len(metrics), "scale": scale}
    if len(metrics) < 3:
        return None, info
    push_n = len([v for v in metrics if 168.0 <= v <= 215.0])
    peg_n = len([v for v in metrics if 138.0 <= v < 168.0])
    pick_n = len([v for v in metrics if 110.0 <= v < 138.0])
    open_n = len([v for v in metrics if 75.0 <= v < 110.0])
    need = 3 if len(metrics) >= 60 else 1
    info.update({"push_n": push_n, "peg_n": peg_n, "pick_n": pick_n, "open_n": open_n,
                 "max": max(metrics), "min": min(metrics)})
    sane = open_n >= max(1, len(metrics) // 5)
    info["sane"] = sane
    label = None
    if push_n >= need:
        label = "push"
    elif peg_n >= need:
        label = "peg"
    elif pick_n >= need:
        label = "pick"
    if not sane:
        info["label_unsane"] = label
        return None, info
    return label, info


def is_peg_color(r, g, b, scale):
    r = r * 255.0 / scale
    g = g * 255.0 / scale
    b = b * 255.0 / scale
    return (abs(r - 215.0) < 25.0 and abs(g - 107.0) < 20.0 and abs(b - 82.0) < 20.0
            and b > 0.70 * g and r > 1.8 * g and r < 2.3 * g)


def is_cube_color(r, g, b, scale):
    r = r * 255.0 / scale
    g = g * 255.0 / scale
    b = b * 255.0 / scale
    return r > 120.0 and g < 45.0 and b < 45.0


def is_target_color(r, g, b, scale):
    r = r * 255.0 / scale
    g = g * 255.0 / scale
    b = b * 255.0 / scale
    return b > g + 40.0 and b > r - 30.0


def color_pixels(img, kind, scale, stride=2):
    height, width = image_dims(img)
    found = []
    for row in range(0, height, stride):
        px = row_list(img, row)
        for col in range(0, width, stride):
            p = px[col]
            r = float(p[0])
            g = float(p[1])
            b = float(p[2])
            if kind == "peg":
                hit = is_peg_color(r, g, b, scale)
            elif kind == "cube":
                hit = is_cube_color(r, g, b, scale)
            else:
                hit = is_target_color(r, g, b, scale)
            if hit:
                found.append((col, row))
    return found


def classify_from_front(images):
    # the last frame is the first execution observation (a new layout): drop it
    frames = images[:-1]
    count = len(frames)
    if count < 4:
        return None, {}
    scale = image_scale(frames[0])
    height, width = image_dims(frames[0])
    base = color_pixels(frames[0], "peg", scale, 3)
    cube0 = color_pixels(frames[0], "cube", scale, 2)
    stride = max(1, count // 40)
    moved = 0
    biggest = 0.0
    cube_ratios = []
    for index in range(0, count, stride):
        if len(base) >= 5:
            pix = color_pixels(frames[index], "peg", scale, 3)
            if len(pix) >= 0.5 * len(base):
                u = sum(p[0] for p in pix) / len(pix)
                v = sum(p[1] for p in pix) / len(pix)
                cu = sum(p[0] for p in base) / len(base)
                cv = sum(p[1] for p in base) / len(base)
                shift = math.sqrt((u - cu) ** 2 + (v - cv) ** 2) * 256.0 / width
                biggest = max(biggest, shift)
                if shift > 12.0:
                    moved += 1
        if len(cube0) >= 5:
            cube_ratios.append(len(color_pixels(frames[index], "cube", scale, 2)) / float(len(cube0)))
    grow = quantile(cube_ratios, 0.95) if cube_ratios else 0.0
    info = {"moved": moved, "max_shift": biggest, "cube_grow": grow, "frames": count}
    if biggest > 40.0 and moved >= 3:
        return "peg", info
    if len(cube0) >= 5:
        if grow > 1.2:
            return "pick", info
        return "push", info
    return None, info


def flatten_number(value):
    shp = shape_of(value)
    try:
        if shp is not None and len(shp) > 0:
            items = value.tolist()
            flat = []
            for item in items:
                try:
                    flat.append(float(item))
                except Exception:
                    for sub in item:
                        flat.append(float(sub))
            if not flat:
                return None
            if len(flat) == 2:
                return flat[0] + flat[1]
            return flat[0]
        return float(value)
    except Exception:
        return None


def classify_from_gripper(values):
    clean = [v for v in values if v is not None]
    if len(clean) < 4:
        return None, {}
    high = max(clean)
    low = min(clean)
    distinct = len(set(round(v, 3) for v in clean))
    info = {"min": low, "max": high, "distinct": distinct, "n": len(clean)}
    if low < -1e-3 or high <= 1e-6 or distinct < 4:
        return None, info
    ratio = low / high
    info["ratio"] = ratio
    if ratio < 0.11:
        return "push", info
    if ratio < 0.34:
        return "peg", info
    if ratio < 0.80:
        return "pick", info
    return None, info


def determine_manner():
    votes = {}
    try:
        video = cam_robomme.get_conditioning_video()
    except Exception as exc:
        log("conditioning video unavailable:", exc)
        return None, votes
    try:
        log("video repr:", str(video)[:600])
    except Exception:
        pass
    try:
        log("video len:", len(video))
    except Exception:
        try:
            video.keys()
        except Exception:
            try:
                video = list(video)
                log("video materialized from iterator:", len(video))
            except Exception as exc:
                log("video not iterable", exc)
    found = []
    walk(video, [], 0, found, [4000])
    paths = [(kind, path_text(path)) for kind, path in found]
    log("video paths:", paths[:40])
    votes["paths"] = [k + ":" + p for k, p in paths[:30]]
    wrist_entries = []
    front_entries = []
    grip_entries = []
    for kind, path in found:
        text = path_text(path).lower()
        if kind in ("img", "imgseq") and "depth" not in text and "seg" not in text and "mask" not in text:
            if "wrist" in text or "hand" in text:
                wrist_entries.append((kind, path))
            elif "front" in text or "agent" in text or "base" in text:
                front_entries.append((kind, path))
        if kind in ("num", "arr") and ("grip" in text or "finger" in text):
            if "command" not in text and "action" not in text and "target" not in text:
                grip_entries.append((kind, path))
    image_label = None
    for kind, path in wrist_entries:
        images = eval_path(video, path, expand_last=(kind == "imgseq"))
        label, info = classify_from_wrist(images)
        log("wrist classification", path_text(path), label, info)
        votes["wrist"] = [label, str(info)[:300]]
        if label is not None:
            image_label = label
            break
    grip_label = None
    for kind, path in grip_entries:
        values = [flatten_number(v) for v in eval_path(video, path)]
        label, info = classify_from_gripper(values)
        log("gripper classification", path_text(path), label, info)
        votes["gripper_" + path_text(path)[-40:]] = [label, str(info)[:200]]
        if label is not None:
            grip_label = label
            break
    if image_label is not None:
        if grip_label is not None and grip_label != image_label:
            log("WARNING wrist/gripper disagree", image_label, grip_label)
        return image_label, votes
    if grip_label is not None:
        return grip_label, votes
    for kind, path in front_entries:
        images = eval_path(video, path, expand_last=(kind == "imgseq"))
        label, info = classify_from_front(images)
        log("front classification", path_text(path), label, info)
        votes["front"] = [label, str(info)[:200]]
        if label is not None:
            return label, votes
        break
    return None, votes


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = int((len(ordered) - 1) * fraction)
    return ordered[index]


def cloud_points(cloud):
    try:
        pts = cloud.points
    except Exception:
        return []
    try:
        pts = pts.tolist()
    except Exception:
        pass
    out = []
    try:
        count = len(pts)
    except Exception:
        return []
    stride = max(1, count // 4000)
    for index in range(0, count, stride):
        p = pts[index]
        try:
            x = float(p[0])
            y = float(p[1])
            z = float(p[2])
        except Exception:
            continue
        if x == x and y == y and z == z and abs(x) < 5 and abs(y) < 5 and abs(z) < 5:
            out.append((x, y, z))
    return out


def keep_near_median(points, radius):
    if not points:
        return points
    mx = quantile([p[0] for p in points], 0.5)
    my = quantile([p[1] for p in points], 0.5)
    return [p for p in points if (p[0] - mx) ** 2 + (p[1] - my) ** 2 <= radius * radius]


def principal_axis(points):
    n = len(points)
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    sxx = sum((p[0] - mx) ** 2 for p in points) / n
    syy = sum((p[1] - my) ** 2 for p in points) / n
    sxy = sum((p[0] - mx) * (p[1] - my) for p in points) / n
    angle = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    return mx, my, angle


def min_area_yaw(points):
    """Yaw in (-pi/4, pi/4] of the minimum-area bounding square of xy points."""
    best = None
    best_angle = 0.0
    for step in range(45):
        angle = math.radians(step * 2.0)
        c = math.cos(angle)
        s = math.sin(angle)
        us = [p[0] * c + p[1] * s for p in points]
        vs = [-p[0] * s + p[1] * c for p in points]
        area = (quantile(us, 0.97) - quantile(us, 0.03)) * (quantile(vs, 0.97) - quantile(vs, 0.03))
        if best is None or area < best:
            best = area
            best_angle = angle
    if best_angle > math.pi / 4:
        best_angle -= math.pi / 2
    return best_angle


def analyze_cube(points):
    pts = keep_near_median(points, 0.05)
    if len(pts) < 15:
        return None
    zs = [p[2] for p in pts]
    top = quantile(zs, 0.95)
    low = quantile(zs, 0.02)
    size = top - low
    top_pts = [p for p in pts if p[2] > top - 0.006]
    if len(top_pts) < 5:
        return None
    cx = sum(p[0] for p in top_pts) / len(top_pts)
    cy = sum(p[1] for p in top_pts) / len(top_pts)
    span_x = quantile([p[0] for p in top_pts], 0.95) - quantile([p[0] for p in top_pts], 0.05)
    span_y = quantile([p[1] for p in top_pts], 0.95) - quantile([p[1] for p in top_pts], 0.05)
    yaw = min_area_yaw(top_pts)
    info = {"x": cx, "y": cy, "top": top, "low": low, "size": size, "yaw": yaw,
            "span": max(span_x, span_y), "n": len(pts)}
    info["valid"] = 0.02 <= size <= 0.08 and info["span"] <= 0.09
    return info


def analyze_target(points):
    pts = keep_near_median(points, 0.08)
    if len(pts) < 15:
        return None
    zs = [p[2] for p in pts]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    span = max(quantile(xs, 0.97) - quantile(xs, 0.03), quantile(ys, 0.97) - quantile(ys, 0.03))
    zspan = quantile(zs, 0.95) - quantile(zs, 0.05)
    info = {"x": 0.5 * (quantile(xs, 0.03) + quantile(xs, 0.97)),
            "y": 0.5 * (quantile(ys, 0.03) + quantile(ys, 0.97)),
            "z": quantile(zs, 0.5), "span": span, "zspan": zspan, "n": len(pts)}
    info["valid"] = 0.025 <= span <= 0.13 and zspan <= 0.02
    return info


def analyze_peg(points):
    pts = keep_near_median(points, 0.18)
    if len(pts) < 15:
        return None
    zs = [p[2] for p in pts]
    top = quantile(zs, 0.95)
    low = quantile(zs, 0.02)
    top_pts = [p for p in pts if p[2] > top - 0.006]
    if len(top_pts) < 8:
        return None
    mx, my, angle = principal_axis(top_pts)
    ux = math.cos(angle)
    uy = math.sin(angle)
    along = [(p[0] - mx) * ux + (p[1] - my) * uy for p in top_pts]
    across = [-(p[0] - mx) * uy + (p[1] - my) * ux for p in top_pts]
    a_lo = quantile(along, 0.01)
    a_hi = quantile(along, 0.99)
    length = a_hi - a_lo
    width = quantile(across, 0.95) - quantile(across, 0.05)
    mid = 0.5 * (a_lo + a_hi)
    cx = mx + mid * ux
    cy = my + mid * uy
    # orient the axis away from the robot (positive x in the base frame)
    if ux < 0:
        ux = -ux
        uy = -uy
    info = {"x": cx, "y": cy, "ux": ux, "uy": uy, "length": length, "width": width,
            "top": top, "low": low, "n": len(pts)}
    info["valid"] = 0.10 <= length <= 0.40 and width <= 0.06 and (top - low) <= 0.045
    return info


# ---------------------------------------------------------------------------
# Perception
# ---------------------------------------------------------------------------
CFG = {"base": "world"}
FRONT_IMAGE = {"img": None, "scale": 255.0}


def seg_candidates(segset):
    try:
        if not segset.ok:
            return []
    except Exception:
        pass
    try:
        return list(segset.segmentations)[:5]
    except Exception:
        pass
    try:
        return list(segset.masks)[:5]
    except Exception:
        return []


def candidate_score(cand):
    try:
        return float(cand.score)
    except Exception:
        return 0.0


def analyze(kind, points):
    if kind == "cube":
        return analyze_cube(points)
    if kind == "target":
        return analyze_target(points)
    return analyze_peg(points)


def box_contains(cand, seed):
    if seed is None:
        return True
    try:
        box = cand.box_xyxy
        x1 = float(box[0])
        y1 = float(box[1])
        x2 = float(box[2])
        y2 = float(box[3])
    except Exception:
        return True
    return x1 - 3 <= seed[0] <= x2 + 3 and y1 - 3 <= seed[1] <= y2 + 3


def evaluate_segset(kind, segset, source, seed=None):
    results = []
    for cand in seg_candidates(segset):
        if not box_contains(cand, seed):
            log("candidate box misses seed", source, seed)
            continue
        cloud = None
        try:
            cloud = mask_to_point_cloud(cand, "front", target_frame=CFG["base"])
        except Exception as exc:
            log("mask_to_point_cloud failed", source, exc)
            try:
                cloud = mask_to_point_cloud(cand.mask, "front", target_frame=CFG["base"])
            except Exception as exc2:
                log("mask_to_point_cloud(mask) failed", source, exc2)
                cloud = None
        if cloud is None:
            continue
        pts = cloud_points(cloud)
        info = analyze(kind, pts)
        if info is None:
            continue
        info["source"] = source
        info["score"] = candidate_score(cand)
        results.append(info)
    return results


def refresh_front_image():
    try:
        obs = get_observation()
    except Exception as exc:
        log("get_observation failed", exc)
        FRONT_IMAGE["img"] = None
        return None
    found = []
    walk(obs, [], 0, found, [600])
    chosen = None
    for kind, path in found:
        text = path_text(path).lower()
        if kind == "img" and "front" in text and "depth" not in text and "seg" not in text:
            chosen = path
            break
    if chosen is None:
        FRONT_IMAGE["img"] = None
        log("front image path not found; paths:", [path_text(p) for k, p in found][:20])
        return None
    images = eval_path(obs, chosen)
    if not images:
        FRONT_IMAGE["img"] = None
        return None
    FRONT_IMAGE["img"] = images[0]
    FRONT_IMAGE["scale"] = image_scale(images[0])
    return images[0]


def seed_points(kind):
    img = FRONT_IMAGE["img"]
    if img is None:
        return []
    try:
        pix = color_pixels(img, kind, FRONT_IMAGE["scale"], 2)
    except Exception as exc:
        log("color scan failed", exc)
        return []
    if len(pix) < 3:
        return []
    mu = quantile([p[0] for p in pix], 0.5)
    mv = quantile([p[1] for p in pix], 0.5)
    best = None
    best_d = None
    for p in pix:
        d = (p[0] - mu) ** 2 + (p[1] - mv) ** 2
        if best_d is None or d < best_d:
            best_d = d
            best = p
    return [best]


TEXT_PROMPTS = {
    "cube": ("red cube", "red block", "cube"),
    "target": ("purple and white target", "purple target", "round target", "target"),
    "peg": ("pink stick", "long stick", "peg", "wooden stick", "rod"),
}


def pick_best(kind, results):
    valid = [r for r in results if r.get("valid")]
    if not valid:
        return None
    return valid[0]


def sort_by_score(results):
    ordered = []
    for item in results:
        position = 0
        while position < len(ordered) and ordered[position]["score"] >= item["score"]:
            position += 1
        ordered.insert(position, item)
    return ordered


def detect(kind):
    results = []
    for seed in seed_points(kind):
        for order in ((seed[0], seed[1]), (seed[1], seed[0])):
            try:
                segset = segment_points("front", [[order[0], order[1]]])
            except Exception as exc:
                log("segment_points failed", kind, exc)
                continue
            found = evaluate_segset(kind, segset, "point" + str(order), seed)
            results.extend(found)
            if [r for r in found if r.get("valid")]:
                break
    best = pick_best(kind, results)
    if best is None:
        for prompt in TEXT_PROMPTS[kind]:
            try:
                segset = segment_text("front", prompt)
            except Exception as exc:
                log("segment_text failed", prompt, exc)
                continue
            found = evaluate_segset(kind, segset, "text:" + prompt)
            found = sort_by_score(found)
            results.extend(found)
            best = pick_best(kind, found)
            if best is not None:
                break
    log("detect", kind, "best:", best, "| candidates:", len(results))
    if best is None and results:
        log("detect", kind, "no valid; first candidate:", results[0])
    return best


# ---------------------------------------------------------------------------
# Motion helpers
# ---------------------------------------------------------------------------
STEPS = {"total": 0, "terminal": False}
CORRECTION_STEP_LIMIT = 800
RESIDUAL_OK = 0.02
OPEN = {"width": None}
HOME = {"quat": (0.0, 1.0, 0.0, 0.0)}


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def yaw_quat(yaw):
    qz = (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))
    return quat_mul(qz, HOME["quat"])


def wrap_half_pi(angle):
    while angle > math.pi / 2:
        angle -= math.pi
    while angle <= -math.pi / 2:
        angle += math.pi
    return angle


def note_result(res, label):
    steps = 0
    try:
        steps = int(res.steps_executed)
    except Exception:
        steps = 0
    STEPS["total"] += steps
    status = ""
    try:
        status = str(res.status)
    except Exception:
        status = ""
    for flag in ("terminated", "truncated", "done"):
        try:
            if flag == "terminated" and bool(res.terminated):
                STEPS["terminal"] = True
            if flag == "truncated" and bool(res.truncated):
                STEPS["terminal"] = True
            if flag == "done" and bool(res.done):
                STEPS["terminal"] = True
        except Exception:
            pass
    ok = False
    try:
        ok = bool(res.ok)
    except Exception:
        ok = False
    err = ""
    if not ok:
        try:
            err = str(res.error)[:200]
        except Exception:
            err = ""
    log("motion", label, "ok", ok, "steps", steps, "total", STEPS["total"], "status", status, err)
    return ok, steps


def current_xyz():
    state = get_robot_state()
    pose = state.end_effector_poses["primary"]
    p = pose.position
    return (float(p[0]), float(p[1]), float(p[2]))


def make_pose(x, y, z, yaw):
    quat = yaw_quat(yaw)
    try:
        return Pose((x, y, z), quat, CFG["base"])
    except Exception:
        return Pose(position=(x, y, z), quaternion_wxyz=quat, frame=CFG["base"])


def attempt(x, y, z, yaw, label, tol, max_steps, strategy=None):
    try:
        pose = make_pose(x, y, z, yaw)
    except Exception as exc:
        log("pose construction failed", exc)
        return False, 0
    try:
        if strategy is None:
            res = move_to_pose(pose, tolerance=tol, max_steps=max_steps)
        else:
            res = move_to_pose(pose, tolerance=tol, max_steps=max_steps, strategy=strategy)
    except Exception as exc:
        log("move_to_pose exception", label, exc)
        return False, 0
    return note_result(res, label + " -> (%.3f, %.3f, %.3f, yaw %.2f)" % (x, y, z, yaw))


def goto(x, y, z, yaw, label, tol=0.01, max_steps=250, alt_yaws=(), free=False):
    if STEPS["terminal"]:
        return False
    ok, steps = attempt(x, y, z, yaw, label, tol, max_steps)
    if ok or steps > 0 or STEPS["terminal"]:
        return ok
    # nothing executed: the plan was refused (IK, length).  Try a midpoint first.
    try:
        cx, cy, cz = current_xyz()
        attempt(0.5 * (cx + x), 0.5 * (cy + y), max(z, 0.5 * (cz + z)), yaw, label + " midpoint", 0.02, max_steps)
        ok, steps = attempt(x, y, z, yaw, label + " retry", tol, max_steps)
    except Exception as exc:
        log("midpoint retry exception", label, exc)
    if ok or steps > 0 or STEPS["terminal"]:
        return ok
    for other in alt_yaws:
        ok, steps = attempt(x, y, z, other, label + " alt-yaw", tol, max_steps)
        if ok or steps > 0 or STEPS["terminal"]:
            return ok
    if free:
        try:
            strategy = MotionStrategy(trajectory_planner="curobo")
            ok, steps = attempt(x, y, z, yaw, label + " curobo", tol, max(max_steps, 300), strategy)
        except Exception as exc:
            log("curobo fallback exception", exc)
    return ok


def flips(yaw):
    out = []
    for delta in (math.pi, -math.pi):
        other = yaw + delta
        if -math.pi <= other <= math.pi:
            out.append(other)
    return tuple(out)


def quarter_turns(yaw):
    return (yaw + math.pi / 2, yaw - math.pi / 2)


def linear(x0, y0, x1, y1, z, yaw, label, seg=0.04, tol=0.012):
    dist = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
    count = max(1, int(math.ceil(dist / seg)))
    for index in range(1, count + 1):
        if STEPS["terminal"]:
            return
        f = float(index) / count
        goto(x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, z, yaw, label + " %d/%d" % (index, count),
             tol=tol, max_steps=120)


def gripper_open():
    if STEPS["terminal"]:
        return
    try:
        note_result(open_gripper(), "open_gripper")
    except Exception as exc:
        log("open_gripper exception", exc)


def gripper_close():
    if STEPS["terminal"]:
        return
    try:
        note_result(close_gripper(), "close_gripper")
    except Exception as exc:
        log("close_gripper exception", exc)


def gripper_width():
    try:
        state = get_robot_state()
    except Exception:
        return None
    for name in ("gripper_positions", "grippers", "gripper_position", "gripper_state", "gripper"):
        try:
            value = get_attr(state, name)
        except Exception:
            continue
        try:
            value = value["primary"]
        except Exception:
            pass
        number = flatten_number(value)
        if number is not None:
            return number
    return None


# ---------------------------------------------------------------------------
# Manners
# ---------------------------------------------------------------------------
def surface_z(cube):
    return cube["low"]


def push_with_gripper(cube, target, first=True):
    table = surface_z(cube)
    size = max(0.02, min(0.06, cube["top"] - table))
    dx = target["x"] - cube["x"]
    dy = target["y"] - cube["y"]
    dist = math.sqrt(dx * dx + dy * dy)
    if dist < 1e-4:
        return
    ux = dx / dist
    uy = dy / dist
    yaw = wrap_half_pi(math.atan2(uy, ux))
    back = 0.5 * size + 0.03
    lead = 0.5 * size
    sx = cube["x"] - back * ux
    sy = cube["y"] - back * uy
    ex = target["x"] - lead * ux
    ey = target["y"] - lead * uy
    zp = table + 0.5 * size
    hover = cube["top"] + 0.06
    log("push plan", "start", (sx, sy), "end", (ex, ey), "z", zp, "yaw", yaw)
    goto(sx, sy, hover, yaw, "push hover", tol=0.015, alt_yaws=flips(yaw), free=True)
    if first:
        gripper_close()
    goto(sx, sy, zp, yaw, "push descend", tol=0.01, alt_yaws=flips(yaw))
    linear(sx, sy, ex, ey, zp, yaw, "push")
    # back off slightly so the fingers do not drag the cube, then lift
    goto(ex - 0.02 * ux, ey - 0.02 * uy, zp, yaw, "push backoff", tol=0.015)
    goto(ex - 0.02 * ux, ey - 0.02 * uy, 0.30 + table, yaw, "push lift", tol=0.02, alt_yaws=flips(yaw), free=True)


def pick_cube(cube, target):
    table = surface_z(cube)
    size = max(0.02, min(0.06, cube["top"] - table))
    yaw = cube["yaw"]
    grasp_z = table + 0.5 * size
    hover = cube["top"] + 0.11
    gripper_open()
    goto(cube["x"], cube["y"], hover, yaw, "pick hover", tol=0.015, alt_yaws=quarter_turns(yaw), free=True)
    goto(cube["x"], cube["y"], grasp_z, yaw, "pick descend", tol=0.008, alt_yaws=quarter_turns(yaw))
    gripper_close()
    width = gripper_width()
    log("gripper width after close", width, "open width", OPEN["width"])
    goto(cube["x"], cube["y"], hover, yaw, "pick lift", tol=0.015, alt_yaws=flips(yaw))
    return width


def missed(width, fraction):
    if width is None or OPEN["width"] is None or OPEN["width"] <= 1e-6:
        return False
    return width < fraction * OPEN["width"]


def place_cube(cube, target):
    table = surface_z(cube)
    size = max(0.02, min(0.06, cube["top"] - table))
    yaw = cube["yaw"]
    hover = cube["top"] + 0.11
    goto(target["x"], target["y"], hover, yaw, "carry", tol=0.015, alt_yaws=flips(yaw))
    place_z = max(target["z"], table) + 0.5 * size + 0.004
    goto(target["x"], target["y"], place_z, yaw, "place descend", tol=0.01, alt_yaws=flips(yaw))
    gripper_open()
    goto(target["x"], target["y"], 0.30 + table, yaw, "place lift", tol=0.02, alt_yaws=flips(yaw), free=True)


def pick_cycle(cube, target):
    width = pick_cube(cube, target)
    if missed(width, 0.15) and not STEPS["terminal"]:
        log("cube grasp looks empty; retrying once")
        gripper_open()
        again = reobserve_cube()
        if again is not None:
            cube = again
        width = pick_cube(cube, target)
    place_cube(cube, target)


def grasp_peg(peg, table):
    ux = peg["ux"]
    uy = peg["uy"]
    length = max(0.12, min(0.35, peg["length"]))
    gx = peg["x"] - 0.26 * length * ux
    gy = peg["y"] - 0.26 * length * uy
    yaw = math.atan2(uy, ux)
    thick = max(0.008, min(0.04, peg["top"] - table))
    gz = max(table + 0.006, peg["top"] - 0.5 * thick)
    log("peg grasp", (gx, gy, gz), "yaw", yaw, "length", length)
    gripper_open()
    # the grasp yaw defines which side the held peg extends to: never flip it
    goto(gx, gy, table + 0.20, yaw, "peg hover", tol=0.015, free=True)
    goto(gx, gy, gz, yaw, "peg descend", tol=0.008)
    gripper_close()
    width = gripper_width()
    log("gripper width after peg close", width, "open width", OPEN["width"])
    goto(gx, gy, table + 0.20, yaw, "peg lift", tol=0.02)
    return length, thick, width


def sweep_with_peg(cube, target, length, thick, table):
    size = max(0.02, min(0.06, cube["top"] - table))
    dx = target["x"] - cube["x"]
    dy = target["y"] - cube["y"]
    dist = math.sqrt(dx * dx + dy * dy)
    if dist < 1e-4:
        return None
    ux = dx / dist
    uy = dy / dist
    # peg must lie perpendicular to the push, extending away from the robot
    px = uy
    py = -ux
    if px < 0 or (abs(px) < 1e-6 and py < 0):
        px = -px
        py = -py
    yaw = math.atan2(py, px)
    reach = 0.53 * length
    back = 0.5 * size + 0.5 * thick + 0.065
    lead = 0.5 * size + 0.5 * thick - 0.005
    sx = cube["x"] - back * ux - reach * px
    sy = cube["y"] - back * uy - reach * py
    ex = target["x"] - lead * ux - reach * px
    ey = target["y"] - lead * uy - reach * py
    zp = table + 0.5 * size
    log("peg sweep plan", "start", (sx, sy), "end", (ex, ey), "z", zp, "yaw", yaw)
    goto(sx, sy, table + 0.20, yaw, "sweep hover", tol=0.02)
    goto(sx, sy, zp, yaw, "sweep descend", tol=0.01)
    linear(sx, sy, ex, ey, zp, yaw, "sweep")
    bx = ex - 0.05 * ux
    by = ey - 0.05 * uy
    goto(bx, by, zp, yaw, "sweep backoff", tol=0.015)
    goto(bx, by, table + 0.30, yaw, "sweep lift", tol=0.02)
    return (bx, by, zp, yaw)


def residual(cube, target):
    return math.sqrt((cube["x"] - target["x"]) ** 2 + (cube["y"] - target["y"]) ** 2)


def reobserve_cube():
    refresh_front_image()
    return detect("cube")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    try:
        ctx = get_task_context()
        REPORT["language"] = str(ctx.language)
        log("task language:", ctx.language)
    except Exception as exc:
        log("task context failed", exc)
    try:
        log("controller metadata:", str(cam_robomme.get_controller_metadata())[:800])
    except Exception as exc:
        log("controller metadata failed", exc)
    try:
        log("task metadata:", str(cam_robomme.get_task_metadata())[:800])
    except Exception as exc:
        log("task metadata failed", exc)
    state = get_robot_state()
    try:
        CFG["base"] = state.base_frame
    except Exception:
        CFG["base"] = "world"
    try:
        q = state.end_effector_poses["primary"].quaternion_wxyz
        HOME["quat"] = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
        p = state.end_effector_poses["primary"].position
        log("home ee", (float(p[0]), float(p[1]), float(p[2])), HOME["quat"], "frame", CFG["base"])
    except Exception as exc:
        log("ee pose read failed", exc)
    OPEN["width"] = gripper_width()
    log("initial gripper", OPEN["width"])

    manner, votes = determine_manner()
    REPORT["manner_votes"] = votes
    if manner is None:
        manner = "push"
        REPORT["manner_default"] = True
    REPORT["manner"] = manner
    log("MANNER:", manner)

    refresh_front_image()
    cube = detect("cube")
    target = detect("target")
    peg = detect("peg") if manner == "peg" else None
    REPORT["cube"] = cube
    REPORT["target"] = target
    REPORT["peg"] = peg
    if cube is None or target is None:
        raise ValueError("cube or target not localized")
    table = surface_z(cube)
    REPORT["initial_residual"] = residual(cube, target)

    tries = 0
    if manner == "pick":
        pick_cycle(cube, target)
        while tries < 2 and not STEPS["terminal"] and STEPS["total"] < CORRECTION_STEP_LIMIT:
            now = reobserve_cube()
            if now is None:
                break
            err = residual(now, target)
            log("pick residual", err)
            REPORT["residual_" + str(tries)] = err
            if err < RESIDUAL_OK or err > 0.25:
                break
            tries += 1
            pick_cycle(now, target)
    elif manner == "peg":
        if peg is None:
            raise ValueError("peg not localized")
        length, thick, width = grasp_peg(peg, table)
        if missed(width, 0.08) and not STEPS["terminal"]:
            log("peg grasp looks empty; retrying once")
            gripper_open()
            refresh_front_image()
            again = detect("peg")
            if again is not None:
                peg = again
            length, thick, width = grasp_peg(peg, table)
        last = sweep_with_peg(cube, target, length, thick, table)
        while tries < 2 and not STEPS["terminal"] and STEPS["total"] < CORRECTION_STEP_LIMIT:
            now = reobserve_cube()
            if now is None:
                break
            err = residual(now, target)
            log("peg residual", err)
            REPORT["residual_" + str(tries)] = err
            if err < RESIDUAL_OK or err > 0.25:
                break
            tries += 1
            out = sweep_with_peg(now, target, length, thick, table)
            if out is not None:
                last = out
        if last is not None and not STEPS["terminal"]:
            goto(last[0], last[1], last[2] + 0.01, last[3], "peg set down", tol=0.02)
        gripper_open()
    else:
        push_with_gripper(cube, target, first=True)
        while tries < 2 and not STEPS["terminal"] and STEPS["total"] < CORRECTION_STEP_LIMIT:
            now = reobserve_cube()
            if now is None:
                break
            err = residual(now, target)
            log("push residual", err)
            REPORT["residual_" + str(tries)] = err
            if err < RESIDUAL_OK or err > 0.25:
                break
            tries += 1
            push_with_gripper(now, target, first=False)
        gripper_open()
    REPORT["corrections"] = tries


try:
    main()
    REPORT["completed"] = True
except Exception as exc:
    REPORT["completed"] = False
    REPORT["error"] = str(exc)[:400]
    log("program error:", exc)

REPORT["steps_total"] = STEPS["total"]
REPORT["log_tail"] = LOG[-60:]
result = REPORT
