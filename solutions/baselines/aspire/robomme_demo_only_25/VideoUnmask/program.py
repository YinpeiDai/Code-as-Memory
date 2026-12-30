import math

# VideoUnmask: the conditioning video shows coloured cubes, then white containers drop
# over them and stay still.  Remember where each cube was (pixel in the static front
# camera), find the container now covering that pixel, lift it.  Multi-target
# instructions ("..., finally pick up another container hiding the X cube") put the
# first container back down before lifting the next.

CAMERA = "front"
COLOR_WORDS = ("red", "green", "blue", "yellow", "purple", "cyan", "magenta", "orange")
report = {"log": []}


NOARG = "<<none>>"


def log(a, b1=NOARG, b2=NOARG, b3=NOARG, b4=NOARG, b5=NOARG, b6=NOARG, b7=NOARG, b8=NOARG, b9=NOARG, b10=NOARG, b11=NOARG, b12=NOARG, b13=NOARG, b14=NOARG, b15=NOARG, b16=NOARG, b17=NOARG):
    text = " ".join(str(p) for p in (a, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17) if not (is_text(p) and p == NOARG))
    print(text)
    if len(report["log"]) < 400:
        report["log"].append(text[:300])


# ---------------------------------------------------------------- generic introspection
def shape_of(obj):
    try:
        shp = obj.shape
        return tuple(int(s) for s in shp)
    except Exception:
        return None


def is_text(obj):
    try:
        obj + ""
        return True
    except Exception:
        pass
    try:
        obj + b""
        return True
    except Exception:
        return False


def image_layout(obj):
    """Return 'hwc', 'chw' or None."""
    shp = shape_of(obj)
    if shp is not None:
        if len(shp) == 3 and shp[2] in (3, 4) and shp[0] >= 32 and shp[1] >= 32:
            return "hwc"
        if len(shp) == 3 and shp[0] in (3, 4) and shp[1] >= 32 and shp[2] >= 32:
            return "chw"
        return None
    if is_text(obj):
        return None
    try:
        if len(obj) >= 32 and len(obj[0]) >= 32 and len(obj[0][0]) in (3, 4):
            float(obj[0][0][0])
            return "hwc"
    except Exception:
        return None
    return None


def attr_children(obj):
    out = []
    try:
        out.append(("frames", obj.frames))
    except Exception:
        pass
    try:
        out.append(("observations", obj.observations))
    except Exception:
        pass
    try:
        out.append(("cameras", obj.cameras))
    except Exception:
        pass
    try:
        out.append(("images", obj.images))
    except Exception:
        pass
    try:
        out.append(("rgb", obj.rgb))
    except Exception:
        pass
    try:
        out.append(("color", obj.color))
    except Exception:
        pass
    try:
        out.append(("image", obj.image))
    except Exception:
        pass
    try:
        out.append(("front", obj.front))
    except Exception:
        pass
    try:
        out.append(("video", obj.video))
    except Exception:
        pass
    try:
        out.append(("data", obj.data))
    except Exception:
        pass
    try:
        out.append(("steps", obj.steps))
    except Exception:
        pass
    try:
        out.append(("observation", obj.observation))
    except Exception:
        pass
    try:
        out.append(("obs", obj.obs))
    except Exception:
        pass
    try:
        out.append(("camera_images", obj.camera_images))
    except Exception:
        pass
    try:
        out.append(("rgb_frames", obj.rgb_frames))
    except Exception:
        pass
    try:
        out.append(("rgb_image", obj.rgb_image))
    except Exception:
        pass
    try:
        out.append(("color_image", obj.color_image))
    except Exception:
        pass
    try:
        out.append(("pixels", obj.pixels))
    except Exception:
        pass
    try:
        out.append(("img", obj.img))
    except Exception:
        pass
    try:
        out.append(("frame", obj.frame))
    except Exception:
        pass
    try:
        out.append(("sensor_data", obj.sensor_data))
    except Exception:
        pass
    try:
        out.append(("views", obj.views))
    except Exception:
        pass
    try:
        out.append(("camera", obj.camera))
    except Exception:
        pass
    try:
        out.append(("array", obj.array))
    except Exception:
        pass
    try:
        out.append(("value", obj.value))
    except Exception:
        pass
    return out


def collect_images(obj, path, depth, out):
    if len(out) >= 1500 or depth > 7 or obj is None:
        return
    lay = image_layout(obj)
    if lay is not None:
        out.append((path, obj, lay))
        return
    shp = shape_of(obj)
    if shp is not None:
        if len(shp) == 4 and shp[3] in (3, 4) and shp[1] >= 32:
            for i in range(shp[0]):
                out.append((path + "[" + str(i) + "]", obj[i], "hwc"))
            return
        if len(shp) == 4 and shp[1] in (3, 4) and shp[2] >= 32:
            for i in range(shp[0]):
                out.append((path + "[" + str(i) + "]", obj[i], "chw"))
            return
        if len(shp) <= 3:
            return
    if is_text(obj):
        return
    try:
        float(obj)
        return
    except Exception:
        pass
    keys = None
    try:
        keys = list(obj.keys())
    except Exception:
        keys = None
    if keys is not None:
        for key in keys:
            try:
                child = obj[key]
            except Exception:
                continue
            collect_images(child, path + "/" + str(key), depth + 1, out)
        return
    children = attr_children(obj)
    if children:
        for name, child in children:
            collect_images(child, path + "." + name, depth + 1, out)
        return
    try:
        count = len(obj)
    except Exception:
        count = None
    if count is None:
        # iterator-only container
        try:
            i = 0
            for child in obj:
                collect_images(child, path + "<" + str(i) + ">", depth + 1, out)
                i += 1
                if i >= 2000:
                    break
        except Exception:
            pass
        return
    for i in range(min(count, 2000)):
        try:
            child = obj[i]
        except Exception:
            break
        collect_images(child, path + "[" + str(i) + "]", depth + 1, out)


def to_rows(img, lay):
    """Nested [H][W][3] list of 0..255 numbers."""
    rows = None
    try:
        rows = img.tolist()
    except Exception:
        rows = None
    if rows is None:
        try:
            rows = [list(list(px) for px in row) for row in img]
        except Exception:
            rows = None
    if rows is None:
        return None
    if lay == "chw":
        ch = len(rows)
        h = len(rows[0])
        w = len(rows[0][0])
        rows = [[[rows[c][v][u] for c in range(3)] for u in range(w)] for v in range(h)]
        if ch < 3:
            return None
    # scale floats in [0, 1]
    peak = 0.0
    h = len(rows)
    w = len(rows[0])
    for v in range(0, h, 8):
        for u in range(0, w, 8):
            px = rows[v][u]
            peak = max(peak, float(px[0]), float(px[1]), float(px[2]))
    if peak <= 1.5:
        rows = [[[255.0 * float(px[0]), 255.0 * float(px[1]), 255.0 * float(px[2])] for px in row] for row in rows]
    return rows


def path_kind(path):
    p = path.lower()
    if "depth" in p or "seg" in p or "mask" in p or "normal" in p:
        return "skip"
    if "wrist" in p or "hand" in p or "gripper" in p:
        return "wrist"
    if "front" in p or "base" in p or "agent" in p or "third" in p or "static" in p:
        return "front"
    return "unknown"


def grid_diff(rows_a, rows_b):
    h = min(len(rows_a), len(rows_b))
    w = min(len(rows_a[0]), len(rows_b[0]))
    if len(rows_a) != len(rows_b) or len(rows_a[0]) != len(rows_b[0]):
        return None
    total = 0.0
    count = 0
    for v in range(4, h, 12):
        for u in range(4, w, 12):
            pa = rows_a[v][u]
            pb = rows_b[v][u]
            total += abs(float(pa[0]) - float(pb[0])) + abs(float(pa[1]) - float(pb[1])) + abs(float(pa[2]) - float(pb[2]))
            count += 3
    if count == 0:
        return None
    return total / count


# ---------------------------------------------------------------- colour detection
def color_match(name, r, g, b, strict):
    k = 0.35 if strict else 0.55
    lo = 90 if strict else 60
    if name == "red":
        return r > lo and g < k * r and b < k * r
    if name == "green":
        return g > lo and r < (k + 0.1) * g and b < (k + 0.1) * g
    if name == "blue":
        return b > lo and r < (k + 0.1) * b and g < (k + 0.1) * b
    if name == "yellow":
        return r > 140 and g > 0.85 * r and b < 0.35 * r
    if name == "purple" or name == "magenta":
        return r > lo and b > lo and g < k * min(r, b)
    if name == "cyan":
        return g > lo and b > lo and r < k * min(g, b)
    if name == "orange":
        return False
    return False


def detect_color(rows, name, strict):
    h = len(rows)
    w = len(rows[0])
    us = []
    vs = []
    for v in range(h):
        row = rows[v]
        for u in range(w):
            px = row[u]
            if color_match(name, float(px[0]), float(px[1]), float(px[2]), strict):
                us.append(u)
                vs.append(v)
    if len(us) < 6:
        return None
    su = sorted(us)
    sv = sorted(vs)
    mu = su[len(su) // 2]
    mv = sv[len(sv) // 2]
    # keep the blob around the median, recompute the mean
    ku = []
    kv = []
    for i in range(len(us)):
        if abs(us[i] - mu) <= 14 and abs(vs[i] - mv) <= 14:
            ku.append(us[i])
            kv.append(vs[i])
    if len(ku) < 6:
        return None
    return (sum(ku) / len(ku), sum(kv) / len(kv), len(ku), len(us))


# ---------------------------------------------------------------- math helpers
def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_yaw(q):
    w, x, y, z = q
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + w * z)
    return math.atan2(r10, r00)


def wrap(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    idx = int(round((len(ordered) - 1) * fraction))
    return ordered[max(0, min(len(ordered) - 1, idx))]


def cloud_list(pc):
    try:
        pts = pc.points
    except Exception:
        return []
    try:
        pts = pts.tolist()
    except Exception:
        pass
    out = []
    try:
        for p in pts:
            out.append((float(p[0]), float(p[1]), float(p[2])))
    except Exception:
        return out
    return out


def rect_fit(xy):
    """Minimum-area bounding rectangle: (yaw in [0, 90deg), cx, cy, w, h)."""
    best = None
    for step in range(90):
        a = math.radians(step)
        c = math.cos(a)
        s = math.sin(a)
        us = [p[0] * c + p[1] * s for p in xy]
        vs = [-p[0] * s + p[1] * c for p in xy]
        u0 = quantile(us, 0.02)
        u1 = quantile(us, 0.98)
        v0 = quantile(vs, 0.02)
        v1 = quantile(vs, 0.98)
        area = (u1 - u0) * (v1 - v0)
        if best is None or area < best[0]:
            best = (area, a, u0, u1, v0, v1)
    area, a, u0, u1, v0, v1 = best
    c = math.cos(a)
    s = math.sin(a)
    uc = 0.5 * (u0 + u1)
    vc = 0.5 * (v0 + v1)
    cx = uc * c - vc * s
    cy = uc * s + vc * c
    return (a, cx, cy, u1 - u0, v1 - v0)


# ---------------------------------------------------------------- segmentation helpers
def seg_candidates(segset):
    out = []
    try:
        if not segset.ok:
            return out
    except Exception:
        pass
    items = None
    try:
        items = list(segset.segmentations)
    except Exception:
        items = None
    if items is not None:
        for cand in items[:12]:
            box = None
            score = 0.0
            try:
                box = [float(x) for x in cand.box_xyxy]
            except Exception:
                box = None
            try:
                score = float(cand.score)
            except Exception:
                score = 0.0
            out.append({"mask": cand, "box": box, "score": score})
        return out
    try:
        masks = list(segset.masks)
    except Exception:
        return out
    boxes = []
    scores = []
    try:
        boxes = list(segset.boxes)
    except Exception:
        boxes = []
    try:
        scores = list(segset.scores)
    except Exception:
        scores = []
    for i in range(min(len(masks), 12)):
        box = None
        if i < len(boxes):
            try:
                box = [float(x) for x in boxes[i]]
            except Exception:
                box = None
        score = 0.0
        if i < len(scores):
            try:
                score = float(scores[i])
            except Exception:
                score = 0.0
        out.append({"mask": masks[i], "box": box, "score": score})
    return out


project_errors = [0]


def raw_masks(mask):
    out = []
    try:
        out.append(mask.mask)
    except Exception:
        pass
    try:
        out.append(mask.binary_mask)
    except Exception:
        pass
    try:
        out.append(mask.segmentation)
    except Exception:
        pass
    return out


def project(mask, frame):
    tries = [mask] + raw_masks(mask)
    for item in tries:
        try:
            pc = mask_to_point_cloud(item, CAMERA, target_frame=frame)
        except Exception as exc:
            if project_errors[0] < 6:
                log("mask_to_point_cloud failed", exc)
            project_errors[0] += 1
            continue
        pts = cloud_list(pc)
        if pts:
            return pts
    return []


def spread_xy(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return max(quantile(xs, 0.9) - quantile(xs, 0.1), quantile(ys, 0.9) - quantile(ys, 0.1))


def median_xy(pts):
    return (quantile([p[0] for p in pts], 0.5), quantile([p[1] for p in pts], 0.5))


def box_contains(box, u, v, margin):
    return box is not None and box[0] - margin <= u <= box[2] + margin and box[1] - margin <= v <= box[3] + margin


# ---------------------------------------------------------------- main program
context = get_task_context()
language = str(context.language)
report["task"] = language
log("language:", language)
low = language.lower()
targets_colors = []
positions = []
for name in COLOR_WORDS:
    idx = low.find(name + " cube")
    if idx < 0:
        idx = low.find(name)
    if idx >= 0:
        positions.append((idx, name))
positions = sorted(positions)
for idx, name in positions:
    if name not in targets_colors:
        targets_colors.append(name)
if not targets_colors:
    targets_colors = ["red"]
report["target_colors"] = targets_colors
log("target colours in order:", targets_colors)

state = get_robot_state()
base_frame = state.base_frame
home_pose = state.end_effector_poses["primary"]
frame = base_frame
ee_frame = base_frame
try:
    ee_frame = home_pose.frame
except Exception:
    ee_frame = base_frame
same_frame = str(ee_frame) == str(base_frame)
home_q = tuple(float(x) for x in home_pose.quaternion_wxyz)
home_pos = tuple(float(x) for x in home_pose.position)
home_yaw = quat_yaw(home_q)
log("base_frame", base_frame, "ee frame", ee_frame, "same", same_frame, "home pos", home_pos, "home q", home_q)

try:
    log("controller metadata:", str(cam_robomme.get_controller_metadata())[:600])
except Exception as exc:
    log("controller metadata failed", exc)
try:
    log("task metadata:", str(cam_robomme.get_task_metadata())[:400])
except Exception as exc:
    log("task metadata failed", exc)

# --- current front image (for resolution and stream identification)
current_rows = None
try:
    obs = get_observation([CAMERA])
    found = []
    collect_images(obs, "obs", 0, found)
    log("observation images:", [(p, shape_of(o), l) for p, o, l in found][:6])
    pick = None
    for p, o, l in found:
        if path_kind(p) == "front":
            pick = (o, l)
            break
    if pick is None:
        for p, o, l in found:
            if path_kind(p) != "skip" and path_kind(p) != "wrist":
                pick = (o, l)
                break
    if pick is not None:
        current_rows = to_rows(pick[0], pick[1])
except Exception as exc:
    log("observation image read failed", exc)
cur_h = 256
cur_w = 256
if current_rows is not None:
    cur_h = len(current_rows)
    cur_w = len(current_rows[0])
log("current front size", cur_w, cur_h)

# --- conditioning video: find each target cube's pixel in an early front frame
cube_px = {}
try:
    video = cam_robomme.get_conditioning_video()
    try:
        log("video summary:", str(video)[:300])
    except Exception:
        pass
    frames = []
    collect_images(video, "video", 0, frames)
    log("video image count", len(frames), "first paths", [(p, shape_of(o), l) for p, o, l in frames[:4]])
    fronts = [(p, o, l) for p, o, l in frames if path_kind(p) == "front"]
    if not fronts:
        unknown = [(p, o, l) for p, o, l in frames if path_kind(p) == "unknown"]
        if not unknown:
            unknown = [(p, o, l) for p, o, l in frames if path_kind(p) != "skip"]
        fronts = unknown
        if current_rows is not None and len(unknown) > 1:
            # unlabelled streams: keep the frames that look like the current front view
            scored = []
            for idx in range(min(len(unknown), 12)):
                rows = to_rows(unknown[idx][1], unknown[idx][2])
                d = None if rows is None else grid_diff(rows, current_rows)
                scored.append((idx, d))
            known = [d for idx, d in scored if d is not None]
            if known:
                best_d = min(known)
                keep_idx = [idx for idx, d in scored if d is not None and d <= best_d * 1.5 + 8.0]
                if len(keep_idx) < len(scored):
                    # the streams interleave: keep the same position pattern for the rest
                    period = None
                    if len(keep_idx) >= 2:
                        period = keep_idx[1] - keep_idx[0]
                    if period is not None and period > 1:
                        fronts = [unknown[idx] for idx in range(keep_idx[0], len(unknown), period)]
                    else:
                        fronts = [unknown[idx] for idx in keep_idx]
                log("unlabelled stream scores", scored[:8], "kept", len(fronts))
    log("front-like frames", len(fronts))
    # scan early frames; the cubes are visible before the containers drop
    limit = max(6, len(fronts) // 2)
    checked = 0
    for strict in (True, False):
        for fi in range(min(len(fronts), limit)):
            missing = [c for c in targets_colors if c not in cube_px]
            if not missing:
                break
            p, o, l = fronts[fi]
            rows = to_rows(o, l)
            if rows is None:
                continue
            checked += 1
            vh = len(rows)
            vw = len(rows[0])
            for c in missing:
                hit = detect_color(rows, c, strict)
                if hit is not None:
                    u = hit[0] * cur_w / vw
                    v = hit[1] * cur_h / vh
                    cube_px[c] = (u, v)
                    log("cube", c, "at video frame", fi, p, "px", round(u, 1), round(v, 1), "n", hit[2], "/", hit[3], "strict", strict)
        if all(c in cube_px for c in targets_colors):
            break
    log("checked frames", checked)
except Exception as exc:
    log("conditioning video failed", exc)
report["cube_px"] = cube_px

# --- gather container candidates from text segmentation (whole-object masks)
text_cands = []
for prompt in ("white box", "white container", "white cube", "box"):
    try:
        segset = segment_text(CAMERA, prompt)
    except Exception as exc:
        log("segment_text failed", prompt, exc)
        continue
    cands = seg_candidates(segset)
    log("segment_text", prompt, "->", len(cands), [(c["box"], round(c["score"], 3)) for c in cands][:8])
    for cand in cands:
        if cand["score"] < 0.05:
            continue
        pts = project(cand["mask"], frame)
        if len(pts) < 15:
            continue
        sp = spread_xy(pts)
        if sp > 0.10:
            continue
        mxy = median_xy(pts)
        duplicate = False
        for other in text_cands:
            oxy = median_xy(other["points"])
            if math.sqrt((mxy[0] - oxy[0]) ** 2 + (mxy[1] - oxy[1]) ** 2) < 0.02:
                duplicate = True
                break
        if duplicate:
            continue
        cand["points"] = pts
        cand["prompt"] = prompt
        text_cands.append(cand)
    if len(text_cands) >= 8:
        break
log("usable text candidates", len(text_cands))

all_points = []
for cand in text_cands:
    all_points.extend(cand["points"])


def fit_container(center_xy, half, extra_points):
    pool = [p for p in all_points + extra_points if abs(p[0] - center_xy[0]) <= half and abs(p[1] - center_xy[1]) <= half]
    if len(pool) < 10:
        return None
    zs = sorted((p[2] for p in pool), reverse=True)
    rank = max(2, int(0.03 * len(zs)))
    ztop = zs[min(rank, len(zs) - 1)]
    zlow = quantile([p[2] for p in pool], 0.05)
    top = [p for p in pool if p[2] >= ztop - 0.007]
    if len(top) < 6:
        return {"center": median_xy(pool), "ztop": ztop, "zlow": zlow, "yaw": None, "n_top": len(top), "n": len(pool)}
    a, cx, cy, w, h = rect_fit([(p[0], p[1]) for p in top])
    return {"center": (cx, cy), "ztop": ztop, "zlow": zlow, "yaw": a, "w": w, "h": h, "n_top": len(top), "n": len(pool)}


def fit_degenerate(fit):
    if fit is None or fit["yaw"] is None:
        return True
    big = max(fit["w"], fit["h"])
    small = min(fit["w"], fit["h"])
    return big <= 0 or small < 0.6 * big


def locate_container(color):
    if color not in cube_px:
        return None
    u, v = cube_px[color]
    approx = None
    extra = []
    # 1) point prompt at the remembered cube pixel: whatever covers it now is the container
    for dv in (0, -4, -8):
        pu = int(round(u))
        pv = int(round(v)) + dv
        if pv < 0:
            continue
        try:
            segset = segment_points(CAMERA, [[pu, pv]])
        except Exception as exc:
            log("segment_points failed", exc)
            continue
        cands = seg_candidates(segset)
        log("segment_points", color, (pu, pv), "->", [(c["box"], round(c["score"], 3)) for c in cands][:4])
        for cand in cands[:3]:
            pts = project(cand["mask"], frame)
            if len(pts) < 10:
                continue
            sp = spread_xy(pts)
            zr = quantile([p[2] for p in pts], 0.95) - quantile([p[2] for p in pts], 0.05)
            log("   point cand spread", round(sp, 3), "zrange", round(zr, 3), "n", len(pts))
            if sp <= 0.09:
                if approx is not None:
                    mxy = median_xy(pts)
                    if math.sqrt((mxy[0] - approx[0]) ** 2 + (mxy[1] - approx[1]) ** 2) > 0.05:
                        continue
                extra.extend(pts)
                if approx is None:
                    approx = median_xy(pts)
    # 2) text candidates whose box contains the pixel
    best = None
    for cand in text_cands:
        box = cand["box"]
        if box is None:
            continue
        cu = 0.5 * (box[0] + box[2])
        cv = 0.5 * (box[1] + box[3])
        d = math.sqrt((cu - u) ** 2 + (cv - v) ** 2)
        inside = box_contains(box, u, v, 2.0)
        key = (0 if inside else 1, d)
        if best is None or key < best[0]:
            best = (key, cand)
    text_xy = None
    if best is not None and (best[0][0] == 0 or best[0][1] < 25):
        text_xy = median_xy(best[1]["points"])
    log("approx from point prompt", approx, "from text box", text_xy)
    if approx is None:
        approx = text_xy
    elif text_xy is not None:
        dd = math.sqrt((approx[0] - text_xy[0]) ** 2 + (approx[1] - text_xy[1]) ** 2)
        if dd > 0.06:
            log("point prompt and text box disagree by", round(dd, 3), "- trusting text box")
            approx = text_xy
            extra = []
    if approx is None:
        return None
    fit = fit_container(approx, 0.055, extra)
    if fit_degenerate(fit):
        # the prompts so far only hit side faces: probe around the pixel for the top face
        log("container fit degenerate", fit, "- probing a point grid")
        for dv in (-12, -6, 0, 6):
            for du in (-7, 0, 7):
                if du == 0 and dv in (0, -4, -8):
                    continue
                pu = int(round(u)) + du
                pv = int(round(v)) + dv
                if pu < 0 or pv < 0 or pu >= cur_w or pv >= cur_h:
                    continue
                try:
                    cands = seg_candidates(segment_points(CAMERA, [[pu, pv]]))
                except Exception as exc:
                    log("segment_points failed", exc)
                    continue
                for cand in cands[:2]:
                    pts = project(cand["mask"], frame)
                    if len(pts) < 10 or spread_xy(pts) > 0.09:
                        continue
                    mxy = median_xy(pts)
                    if math.sqrt((mxy[0] - approx[0]) ** 2 + (mxy[1] - approx[1]) ** 2) > 0.05:
                        continue
                    extra.extend(pts)
        fit = fit_container(approx, 0.055, extra)
    if fit is None:
        return None
    fit2 = fit_container(fit["center"], 0.04, extra)
    if fit2 is not None and fit2["n_top"] >= 6 and not fit_degenerate(fit2):
        fit = fit2
    log("container fit", color, fit)
    return fit


plans = []
for color in targets_colors:
    fit = None
    try:
        fit = locate_container(color)
    except Exception as exc:
        log("locate failed", color, exc)
    plans.append((color, fit))

# fall back: any container not already chosen, so a missing video still attempts the task
for i in range(len(plans)):
    if plans[i][1] is None and text_cands:
        used = [p[1]["center"] for p in plans if p[1] is not None]
        for cand in text_cands:
            c = median_xy(cand["points"])
            if all(math.sqrt((c[0] - q[0]) ** 2 + (c[1] - q[1]) ** 2) > 0.06 for q in used):
                fit = fit_container(c, 0.05, [])
                if fit is not None:
                    log("FALLBACK container for", plans[i][0], fit)
                    plans[i] = (plans[i][0], fit)
                    break
report["plans"] = [(c, None if f is None else {"center": f["center"], "ztop": f["ztop"], "yaw": f["yaw"]}) for c, f in plans]


# ---------------------------------------------------------------- motion helpers
steps_used = [0]


def ee_pos():
    if not same_frame:
        return None
    try:
        return tuple(float(x) for x in get_robot_state().end_effector_poses["primary"].position)
    except Exception:
        return None


def gripper_value():
    st = get_robot_state()
    val = None
    try:
        val = st.gripper_positions["primary"]
    except Exception:
        val = None
    if val is None:
        try:
            val = st.grippers["primary"]
        except Exception:
            val = None
    if val is None:
        try:
            val = st.gripper_position
        except Exception:
            val = None
    if val is None:
        return None
    try:
        return float(val)
    except Exception:
        pass
    try:
        vals = [float(x) for x in val]
        return sum(vals) / len(vals)
    except Exception:
        pass
    try:
        return float(val.position)
    except Exception:
        return None


def result_steps(res):
    try:
        return int(res.steps_executed)
    except Exception:
        return 0


def move(pos, quat, tol, max_steps, label, free_space):
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), quat, frame)
    attempts = [(None, max_steps)]
    if free_space:
        attempts.append((MotionStrategy(trajectory_planner="curobo"), max_steps + 100))
    attempts.append((None, max_steps + 150))
    for strategy, ms in attempts:
        try:
            if strategy is None:
                res = move_to_pose(target, tolerance=tol, max_steps=ms)
            else:
                res = move_to_pose(target, tolerance=tol, max_steps=ms, strategy=strategy)
        except Exception as exc:
            log("move", label, "raised", exc)
            continue
        steps_used[0] += result_steps(res)
        now = ee_pos()
        err = None
        if now is not None:
            err = math.sqrt(sum((now[i] - pos[i]) ** 2 for i in range(3)))
        status = ""
        try:
            status = str(res.status)
        except Exception:
            status = ""
        ok = False
        try:
            ok = bool(res.ok)
        except Exception:
            ok = False
        log("move", label, "ok", ok, status, "steps", result_steps(res), "err", None if err is None else round(err, 4))
        if not ok:
            try:
                log("   error:", str(res.error)[:300])
            except Exception:
                pass
        if ok or (err is not None and err <= max(tol * 1.5, 0.008)):
            return True
        if result_steps(res) > 0 and err is not None and err < 0.03:
            # moved most of the way; one more short correction with the same planner
            try:
                res2 = move_to_pose(target, tolerance=tol, max_steps=120)
                steps_used[0] += result_steps(res2)
                now = ee_pos()
                if now is not None:
                    err = math.sqrt(sum((now[i] - pos[i]) ** 2 for i in range(3)))
                log("move", label, "correction err", None if err is None else round(err, 4))
                if err is not None and err <= max(tol * 1.5, 0.008):
                    return True
            except Exception as exc:
                log("correction raised", exc)
    return False


def grasp_quat(fit):
    yaw_t = home_yaw
    if fit["yaw"] is not None:
        best = None
        for k in range(-4, 5):
            cand = fit["yaw"] + k * math.pi / 2.0
            d = abs(wrap(cand - home_yaw))
            if best is None or d < best[0]:
                best = (d, cand)
        yaw_t = best[1]
    delta = wrap(yaw_t - home_yaw)
    qz = (math.cos(delta / 2.0), 0.0, 0.0, math.sin(delta / 2.0))
    return qmul(qz, home_q)


GRASP_BELOW_TOP = 0.014
PRE_ABOVE_TOP = 0.10
LIFT = 0.14


def pick(fit, label):
    cx, cy = fit["center"]
    ztop = fit["ztop"]
    quat = grasp_quat(fit)
    gz = ztop - GRASP_BELOW_TOP
    open_gripper()
    open_val = gripper_value()
    move((cx, cy, ztop + PRE_ABOVE_TOP), quat, 0.01, 200, label + " pre-grasp", True)
    move((cx, cy, gz), quat, 0.005, 120, label + " descend", False)
    closed = close_gripper()
    try:
        log(label, "close_gripper ok", closed.ok, "status", closed.status, "steps", result_steps(closed), "diag", str(closed.diagnostics)[:200])
    except Exception:
        pass
    closed_val = gripper_value()
    log(label, "gripper open", open_val, "after close", closed_val)
    empty = False
    if open_val is not None and closed_val is not None and open_val > 0:
        empty = closed_val / open_val < 0.12
    if empty:
        log(label, "grasp looks empty - retrying lower")
        open_gripper()
        move((cx, cy, gz + 0.03), quat, 0.008, 120, label + " regrasp up", False)
        move((cx, cy, gz - 0.008), quat, 0.005, 120, label + " regrasp down", False)
        close_gripper()
        log(label, "after regrasp", gripper_value())
    move((cx, cy, gz + LIFT), quat, 0.01, 120, label + " lift", False)
    return (cx, cy, gz, quat)


def put_back(grasp, label):
    cx, cy, gz, quat = grasp
    move((cx, cy, gz + 0.006), quat, 0.006, 120, label + " lower", False)
    open_gripper()
    move((cx, cy, gz + PRE_ABOVE_TOP), quat, 0.01, 120, label + " retreat", False)


picked = []
for i in range(len(plans)):
    color, fit = plans[i]
    if fit is None:
        log("no container for", color, "- skipping")
        continue
    try:
        grasp = pick(fit, color)
        picked.append(color)
        if i < len(plans) - 1:
            put_back(grasp, color)
    except Exception as exc:
        log("pick sequence failed", color, exc)

report["picked"] = picked
report["steps_used"] = steps_used[0]
report["final_ee"] = ee_pos()
result = report
