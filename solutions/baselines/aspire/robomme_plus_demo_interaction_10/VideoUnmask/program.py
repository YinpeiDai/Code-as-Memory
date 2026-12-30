import math

# VideoUnmask (RoboMME-Plus): the conditioning video shows coloured cubes appearing one
# after another, each soon covered by a white container.  Tall pillars can hide part of
# the table from the front camera, so cubes are tracked in BOTH video cameras (front and
# wrist; the arm is parked during the video, so both views are static).  Each cube track's
# pixel is resolved, in the same camera at execution start, to the container now covering
# it (segment_points -> point cloud).  Instructions may ask for "all containers hiding X
# cubes": every distinct track of that colour is picked.  Each container is lifted, put
# back, and the last one is held.

report = {"log": []}
NOARG = "<<none>>"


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


def log(a, b1=NOARG, b2=NOARG, b3=NOARG, b4=NOARG, b5=NOARG, b6=NOARG, b7=NOARG, b8=NOARG, b9=NOARG, b10=NOARG, b11=NOARG, b12=NOARG, b13=NOARG, b14=NOARG, b15=NOARG, b16=NOARG, b17=NOARG, b18=NOARG, b19=NOARG, b20=NOARG):
    text = " ".join(str(p) for p in (a, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20) if not (is_text(p) and p == NOARG))
    print(text)
    if len(report["log"]) < 600:
        report["log"].append(text[:400])


# ================================================================ BEGIN PURE
def shape_of(obj):
    try:
        shp = obj.shape
        return tuple(int(s) for s in shp)
    except Exception:
        return None


def image_layout(obj):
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


COLOR_WORDS = ("red", "green", "blue", "yellow", "purple", "orange", "cyan", "magenta", "pink")


COLOR_MODE = {"sat": 0.8, "red_hi": 13.0}


def pixel_color(r, g, b):
    """Name of a strongly saturated cube colour, or None (table/containers/robot)."""
    mx = r
    if g > mx:
        mx = g
    if b > mx:
        mx = b
    if mx < 45:
        return None
    mn = r
    if g < mn:
        mn = g
    if b < mn:
        mn = b
    d = mx - mn
    if d < COLOR_MODE["sat"] * mx:
        return None
    if mx == r:
        h = 60.0 * (((g - b) / d) % 6.0)
    elif mx == g:
        h = 60.0 * ((b - r) / d + 2.0)
    else:
        h = 60.0 * ((r - g) / d + 4.0)
    if h < COLOR_MODE["red_hi"] or h >= 340.0:
        return "red"
    if 28.0 <= h < 48.0:
        return "orange"
    if 50.0 <= h < 70.0:
        return "yellow"
    if 80.0 <= h < 165.0:
        return "green"
    if 170.0 <= h < 195.0:
        return "cyan"
    if 200.0 <= h < 262.0:
        return "blue"
    if 268.0 <= h < 330.0:
        return "purple"
    return None


def detect_blobs(rows, stride, wanted):
    """Connected components of wanted-colour pixels on a strided grid.
    rows: [H][W][3] (already strided by `stride` if pre-sliced, see caller).
    Returns list of (colour, u, v, n) in the coordinates of `rows`."""
    h = len(rows)
    w = len(rows[0])
    hits = {}
    for v in range(h):
        row = rows[v]
        for u in range(w):
            px = row[u]
            c = pixel_color(float(px[0]), float(px[1]), float(px[2]))
            if c is not None and c in wanted:
                hits[(u, v)] = c
    blobs = []
    seen = {}
    for key in hits:
        if key in seen:
            continue
        col = hits[key]
        stack = [key]
        seen[key] = True
        us = []
        vs = []
        while stack:
            cu, cv = stack.pop()
            us.append(cu)
            vs.append(cv)
            for du in (-1, 0, 1):
                for dv in (-1, 0, 1):
                    nb = (cu + du, cv + dv)
                    if nb in hits and nb not in seen and hits[nb] == col:
                        seen[nb] = True
                        stack.append(nb)
        if len(us) >= 2:
            blobs.append((col, sum(us) / len(us), sum(vs) / len(vs), len(us), [(us[i], vs[i]) for i in range(min(len(us), 400))]))
    return blobs


def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    idx = int(round((len(ordered) - 1) * fraction))
    return ordered[max(0, min(len(ordered) - 1, idx))]


# ---- camera geometry (pure python; conventions are verified at runtime, not assumed)
CONVENTIONS = ("w2c", "c2w", "w2c_gl", "c2w_gl")


def mat_rows(m):
    try:
        m = m.tolist()
    except Exception:
        pass
    try:
        out = [[float(x) for x in row] for row in m]
    except Exception:
        out = None
    if out is None:
        try:
            flat = [float(x) for x in m]
        except Exception:
            return None
        n = 4 if len(flat) in (12, 16) else 3
        out = [flat[i:i + n] for i in range(0, len(flat), n)]
    return out


def backproject(u, v, d, K, E, conv):
    fx = K[0][0]
    fy = K[1][1]
    cx = K[0][2]
    cy = K[1][2]
    x = (u - cx) / fx * d
    y = (v - cy) / fy * d
    z = d
    if conv.endswith("_gl"):
        y = -y
        z = -z
    R = [E[0][:3], E[1][:3], E[2][:3]]
    t = [E[0][3], E[1][3], E[2][3]]
    if conv.startswith("w2c"):
        q = (x - t[0], y - t[1], z - t[2])
        return (R[0][0] * q[0] + R[1][0] * q[1] + R[2][0] * q[2],
                R[0][1] * q[0] + R[1][1] * q[1] + R[2][1] * q[2],
                R[0][2] * q[0] + R[1][2] * q[1] + R[2][2] * q[2])
    return (R[0][0] * x + R[0][1] * y + R[0][2] * z + t[0],
            R[1][0] * x + R[1][1] * y + R[1][2] * z + t[1],
            R[2][0] * x + R[2][1] * y + R[2][2] * z + t[2])


def project_world(P, K, E, conv):
    R = [E[0][:3], E[1][:3], E[2][:3]]
    t = [E[0][3], E[1][3], E[2][3]]
    if conv.startswith("w2c"):
        c = [R[i][0] * P[0] + R[i][1] * P[1] + R[i][2] * P[2] + t[i] for i in range(3)]
    else:
        q = (P[0] - t[0], P[1] - t[1], P[2] - t[2])
        c = [R[0][i] * q[0] + R[1][i] * q[1] + R[2][i] * q[2] for i in range(3)]
    if conv.endswith("_gl"):
        c = [c[0], -c[1], -c[2]]
    if c[2] <= 1e-6:
        return None
    return (K[0][0] * c[0] / c[2] + K[0][2], K[1][1] * c[1] / c[2] + K[1][2], c[2])


def depth_scale(depth_rows):
    peak = 0.0
    for row in depth_rows[::4]:
        for d in row[::4]:
            val = depth_raw(d)
            if val > peak:
                peak = val
    return 0.001 if peak > 20.0 else 1.0


def depth_raw(d):
    try:
        return float(d)
    except Exception:
        pass
    try:
        return float(d[0])
    except Exception:
        return 0.0


def depth_at(depth_rows, gu, gv, scale):
    return depth_raw(depth_rows[gv][gu]) * scale


def choose_conv(depth_rows, stride, K, E, scale):
    """The convention under which the image's table pixels form a flat horizontal plane
    below the camera."""
    best = None
    h = len(depth_rows)
    w = len(depth_rows[0])
    for conv in CONVENTIONS:
        zs = []
        for gv in range(2, h, max(1, h // 16)):
            for gu in range(2, w, max(1, w // 16)):
                d = depth_at(depth_rows, gu, gv, scale)
                if d <= 0.01 or d > 5.0:
                    continue
                P = backproject(gu * stride, gv * stride, d, K, E, conv)
                zs.append(P[2])
        if len(zs) < 20:
            continue
        lo = quantile(zs, 0.1)
        mid = quantile(zs, 0.5)
        cam = backproject(K[0][2], K[1][2], 0.0, K, E, conv)
        above = cam[2] > mid + 0.05
        spread = mid - lo
        key = (0 if above else 1, spread)
        if best is None or key < best[0]:
            best = (key, conv, mid)
    if best is None:
        return None, None
    return best[1], best[0]


def update_tracks(tracks, cam, frame_idx, blobs, scale, radius):
    for col, u, v, n, members in blobs:
        fu = u * scale
        fv = v * scale
        best = None
        for tr in tracks:
            if tr["cam"] != cam or tr["color"] != col:
                continue
            d = math.sqrt((tr["u"] - fu) ** 2 + (tr["v"] - fv) ** 2)
            if d <= radius and (best is None or d < best[0]):
                best = (d, tr)
        if best is None:
            tracks.append({"cam": cam, "color": col, "u": fu, "v": fv, "n": n, "frames": 1, "first": frame_idx, "last": frame_idx, "obs": [(frame_idx, fu, fv, n)]})
        else:
            tr = best[1]
            tr["frames"] += 1
            tr["last"] = frame_idx
            tr["obs"].append((frame_idx, fu, fv, n))
            if n >= tr["n"]:
                tr["n"] = n
                tr["u"] = fu
                tr["v"] = fv
    return tracks


def parse_goal(text):
    """Ordered list of [colour, 'all'|'one'] groups from the instruction."""
    low = text.lower()
    hits = []
    for name in COLOR_WORDS:
        start = 0
        while True:
            idx = low.find(name, start)
            if idx < 0:
                break
            end = idx + len(name)
            ok_left = idx == 0 or not low[idx - 1].isalpha()
            ok_right = end >= len(low) or not low[end].isalpha()
            if ok_left and ok_right:
                hits.append((idx, name))
            start = end
    hits = sorted(hits)
    groups = []
    prev_end = 0
    for i in range(len(hits)):
        idx, name = hits[i]
        before = low[prev_end:idx]
        after = low[idx + len(name): idx + len(name) + 8]
        plural = (" all " in (" " + before)) or after.startswith(" cubes") or ("containers" in before)
        if name in ("magenta", "pink"):
            name = "purple"
        groups.append([name, "all" if plural else "one"])
        prev_end = idx + len(name)
    return groups
# ================================================================ END PURE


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
        out.append(("wrist", obj.wrist))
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
    return out


def collect_images(obj, path, depth, out):
    if len(out) >= 2000 or depth > 7 or obj is None:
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


def path_kind(path):
    p = path.lower()
    if "depth" in p or "seg" in p or "mask" in p or "normal" in p:
        return "skip"
    if "wrist" in p or "hand" in p or "gripper" in p:
        return "wrist"
    if "front" in p or "base" in p or "agent" in p or "third" in p or "static" in p:
        return "front"
    return "unknown"


def frame_index(path):
    i = path.find("[")
    j = path.find("<")
    if i < 0 or (0 <= j < i):
        i = j
    if i < 0:
        return None
    k = i + 1
    digits = ""
    while k < len(path) and path[k].isdigit():
        digits += path[k]
        k += 1
    if not digits:
        return None
    return int(digits)


def strided_rows(img, lay, stride):
    """[h][w][3] list sampled every `stride` pixels; returns (rows, stride_used)."""
    rows = None
    if lay == "hwc":
        try:
            rows = img[::stride, ::stride].tolist()
        except Exception:
            rows = None
        if rows is not None and len(rows) > 0:
            return scale_rows(rows), stride
    try:
        full = img.tolist()
    except Exception:
        try:
            full = [list(list(px) for px in row) for row in img]
        except Exception:
            return None, stride
    if lay == "chw":
        h = len(full[0])
        w = len(full[0][0])
        rows = [[[full[c][v][u] for c in range(3)] for u in range(0, w, stride)] for v in range(0, h, stride)]
    else:
        rows = [[full[v][u] for u in range(0, len(full[0]), stride)] for v in range(0, len(full), stride)]
    return scale_rows(rows), stride


def scale_rows(rows):
    peak = 0.0
    for v in range(0, len(rows), 4):
        for u in range(0, len(rows[0]), 4):
            px = rows[v][u]
            peak = max(peak, float(px[0]), float(px[1]), float(px[2]))
    if peak <= 1.5:
        return [[[255.0 * float(px[0]), 255.0 * float(px[1]), 255.0 * float(px[2])] for px in row] for row in rows]
    return rows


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
    return math.atan2(2.0 * (x * y + w * z), 1.0 - 2.0 * (y * y + z * z))


def wrap(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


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
    for step in range(0, 90, 2):
        a = math.radians(step)
        c = math.cos(a)
        s = math.sin(a)
        us = [p[0] * c + p[1] * s for p in xy]
        vs = [-p[0] * s + p[1] * c for p in xy]
        u0 = quantile(us, 0.03)
        u1 = quantile(us, 0.97)
        v0 = quantile(vs, 0.03)
        v1 = quantile(vs, 0.97)
        area = (u1 - u0) * (v1 - v0)
        if best is None or area < best[0]:
            best = (area, a, u0, u1, v0, v1)
    area, a, u0, u1, v0, v1 = best
    c = math.cos(a)
    s = math.sin(a)
    uc = 0.5 * (u0 + u1)
    vc = 0.5 * (v0 + v1)
    return (a, uc * c - vc * s, uc * s + vc * c, u1 - u0, v1 - v0)


def median_xy(pts):
    return (quantile([p[0] for p in pts], 0.5), quantile([p[1] for p in pts], 0.5))


def spread_xy(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return max(quantile(xs, 0.95) - quantile(xs, 0.05), quantile(ys, 0.95) - quantile(ys, 0.05))


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


# ---------------------------------------------------------------- segmentation helpers
def seg_candidates(segset, limit):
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
        for cand in items[:limit]:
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
    for i in range(min(len(masks), limit)):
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


def project(mask, camera):
    tries = [mask]
    try:
        tries.append(mask.mask)
    except Exception:
        pass
    for item in tries:
        try:
            pc = mask_to_point_cloud(item, camera, target_frame=frame)
        except Exception as exc:
            if project_errors[0] < 6:
                log("mask_to_point_cloud failed", exc)
            project_errors[0] += 1
            continue
        pts = cloud_list(pc)
        if pts:
            return pts
    return []


def fit_top(pts, table_z):
    """Fit the container's top face: centre, top height, yaw, size."""
    if table_z is not None:
        # anything this far above the table is the robot, not a tabletop container
        pts = [p for p in pts if p[2] < table_z + 0.25]
    if len(pts) < 8:
        return None
    zs = sorted((p[2] for p in pts), reverse=True)
    ztop = zs[min(max(2, int(0.03 * len(zs))), len(zs) - 1)]
    if table_z is not None and ztop - table_z < 0.02:
        return None
    top = [p for p in pts if p[2] >= ztop - 0.008]
    fit = {"ztop": ztop, "n": len(pts), "n_top": len(top), "yaw": None}
    if len(top) >= 8:
        a, cx, cy, w, h = rect_fit([(p[0], p[1]) for p in top])
        fit["center"] = (cx, cy)
        fit["w"] = w
        fit["h"] = h
        big = max(w, h)
        if big > 0 and min(w, h) > 0.6 * big:
            fit["yaw"] = a
    else:
        fit["center"] = median_xy(top)
    return fit


def container_at_pixel(camera, u, v, table_z):
    """Segment whatever covers pixel (u, v) now and fit it as a container."""
    best = None
    for du, dv in ((0, 0), (0, -3), (0, 3), (-3, 0), (3, 0)):
        pu = int(round(u + du))
        pv = int(round(v + dv))
        try:
            segset = segment_points(camera, [[pu, pv]])
        except Exception as exc:
            log("segment_points failed", camera, exc)
            continue
        cands = seg_candidates(segset, 3)
        for ci in range(len(cands)):
            cand = cands[ci]
            pts = project(cand["mask"], camera)
            if len(pts) < 10:
                continue
            sp = spread_xy(pts)
            fit = fit_top(pts, table_z)
            log("   pt", camera, (pu, pv), "cand", ci, "score", round(cand["score"], 3), "box", cand["box"], "n", len(pts), "spread", round(sp, 3), "fit", None if fit is None else (round(fit["center"][0], 3), round(fit["center"][1], 3), round(fit["ztop"], 3), fit["yaw"]))
            if fit is None or sp > 0.085 or sp < 0.015:
                continue
            key = (0 if fit["yaw"] is not None else 1, ci, -cand["score"])
            if best is None or key < best[0]:
                best = (key, fit)
        if best is not None and best[0][0] == 0:
            break
    return None if best is None else best[1]


# ================================================================ main program
context = get_task_context()
language = str(context.language)
report["task"] = language
log("language:", language)
groups = parse_goal(language)
if not groups:
    groups = [["red", "one"]]
report["groups"] = groups
log("goal groups:", groups)
wanted = [g[0] for g in groups]

state = get_robot_state()
frame = state.base_frame
home_pose = state.end_effector_poses["primary"]
home_q = tuple(float(x) for x in home_pose.quaternion_wxyz)
home_pos = tuple(float(x) for x in home_pose.position)
home_yaw = quat_yaw(home_q)
log("base_frame", frame, "home pos", home_pos, "home q", home_q)
log("robot state:", str(state)[:700])

try:
    log("controller metadata:", str(cam_robomme.get_controller_metadata())[:1500])
except Exception as exc:
    log("controller metadata failed", exc)
try:
    log("task metadata:", str(cam_robomme.get_task_metadata())[:800])
except Exception as exc:
    log("task metadata failed", exc)

cam_names = []
try:
    obs = get_observation()
    log("observation:", str(obs)[:1500])
    try:
        cam_names = [str(k) for k in obs.cameras.keys()]
    except Exception as exc:
        log("obs.cameras keys failed", exc)
    try:
        for k in cam_names:
            log("camera", k, ":", str(obs.cameras[k])[:900])
    except Exception as exc:
        log("camera describe failed", exc)
except Exception as exc:
    log("get_observation failed", exc)
log("camera names", cam_names)
FRONT = "front"
WRIST = "wrist"
for k in cam_names:
    kl = k.lower()
    if "wrist" in kl or "hand" in kl:
        WRIST = k
    elif "front" in kl:
        FRONT = k

cur_size = {}
try:
    obs2 = get_observation()
    found = []
    collect_images(obs2, "obs", 0, found)
    log("observation images:", [(p, shape_of(o), l) for p, o, l in found][:8])
    for p, o, l in found:
        kind = path_kind(p)
        shp = shape_of(o)
        if kind in ("front", "wrist") and shp is not None and kind not in cur_size:
            if l == "hwc":
                cur_size[kind] = (shp[1], shp[0])
            else:
                cur_size[kind] = (shp[2], shp[1])
except Exception as exc:
    log("observation image read failed", exc)
log("current sizes", cur_size)

# ---------------------------------------------------------------- camera poses
def quat_R(q):
    w, x, y, z = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def cam_model(co):
    """(C, R, K, gl) for a CameraObservation: camera centre and camera->base rotation.
    gl=True when the pose follows the look-down-minus-z convention."""
    try:
        pose = co.camera_pose
        C = [float(v) for v in pose.position]
        q = [float(v) for v in pose.quaternion_wxyz]
    except Exception:
        return None
    K = mat_rows(co.intrinsics)
    if K is None:
        return None
    R = quat_R(q)
    # this tabletop camera must look down: decide the optical-axis sign from the pose
    gl = R[2][2] > 0.0
    return (C, R, K, gl)


def pixel_ray(model, u, v):
    C, R, K, gl = model
    dc = [(u - K[0][2]) / K[0][0], (v - K[1][2]) / K[1][1], 1.0]
    if gl:
        dc = [dc[0], -dc[1], -1.0]
    d = [R[i][0] * dc[0] + R[i][1] * dc[1] + R[i][2] * dc[2] for i in range(3)]
    n = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
    return C, [d[0] / n, d[1] / n, d[2] / n]


def ray_plane(model, u, v, z):
    C, d = pixel_ray(model, u, v)
    if abs(d[2]) < 1e-6:
        return None
    s = (z - C[2]) / d[2]
    if s <= 0:
        return None
    return (C[0] + s * d[0], C[1] + s * d[1], z)


def triangulate(ma, ua, va, mb, ub, vb):
    Ca, da = pixel_ray(ma, ua, va)
    Cb, db = pixel_ray(mb, ub, vb)
    w0 = [Ca[i] - Cb[i] for i in range(3)]
    a = sum(da[i] * da[i] for i in range(3))
    b = sum(da[i] * db[i] for i in range(3))
    c = sum(db[i] * db[i] for i in range(3))
    d = sum(da[i] * w0[i] for i in range(3))
    e = sum(db[i] * w0[i] for i in range(3))
    den = a * c - b * b
    if abs(den) < 1e-9:
        return None
    sc = (b * e - c * d) / den
    tc = (a * e - b * d) / den
    pa = [Ca[i] + sc * da[i] for i in range(3)]
    pb = [Cb[i] + tc * db[i] for i in range(3)]
    gap = math.sqrt(sum((pa[i] - pb[i]) ** 2 for i in range(3)))
    return ([(pa[i] + pb[i]) / 2.0 for i in range(3)], gap)


def project_model(model, P):
    C, R, K, gl = model
    q = [P[i] - C[i] for i in range(3)]
    c = [R[0][i] * q[0] + R[1][i] * q[1] + R[2][i] * q[2] for i in range(3)]
    if gl:
        c = [c[0], -c[1], -c[2]]
    if c[2] <= 1e-6:
        return None
    return (K[0][0] * c[0] / c[2] + K[0][2], K[1][1] * c[1] / c[2] + K[1][2])


def obs_cams(o):
    try:
        cams = o.cameras
    except Exception:
        return None
    out = {}
    try:
        for k in cams.keys():
            out[str(k)] = cams[k]
    except Exception:
        return None
    return out


def cam_key(name):
    n = name.lower()
    if "wrist" in n or "hand" in n:
        return "wrist"
    return "front"


# ---------------------------------------------------------------- conditioning video
fstep = 1
tracks = []
models = {}          # cam -> model during the video (the arm is parked, so one per cam)
video_n = 0
try:
    video = cam_robomme.get_conditioning_video()
    vframes = list(video)
    video_n = len(vframes)
    log("video frames", video_n)
    try:
        c0 = obs_cams(vframes[0])
        for k in c0:
            log("video cam", k, "fields:", str(c0[k])[:200].replace("\n", " "))
            try:
                dshape = shape_of(c0[k].depth)
                log("   depth attribute shape", dshape)
            except Exception as exc:
                log("   no depth attribute", exc)
    except Exception as exc:
        log("video frame describe failed", exc)
    fstep = 1 if video_n <= 120 else 2
    if video_n > 300:
        fstep = 3
    for fi in range(0, video_n, fstep):
        cams = obs_cams(vframes[fi])
        if cams is None:
            continue
        for name in cams:
            co = cams[name]
            key = cam_key(name)
            try:
                img = co.rgb
            except Exception:
                continue
            lay = image_layout(img)
            if lay is None:
                continue
            model = cam_model(co)
            if model is not None:
                if key in models and math.sqrt(sum((models[key][0][i] - model[0][i]) ** 2 for i in range(3))) > 0.003:
                    log("camera", key, "not at its video pose at frame", fi, "- frame skipped")
                    continue
                if key not in models:
                    models[key] = model
                    log("camera", key, "centre", [round(v, 3) for v in model[0]], "optical axis", [round(model[1][i][2], 3) for i in range(3)], "gl", model[3], "K", model[2])
            rows, stride = strided_rows(img, lay, 2)
            if rows is None:
                continue
            blobs = detect_blobs(rows, stride, wanted)
            update_tracks(tracks, key, fi, blobs, float(stride), 7.0)
except Exception as exc:
    log("conditioning video failed", exc)

tracks = [t for t in tracks if t["frames"] >= 2 and t["n"] >= 3]
missing = [c for c in wanted if not any(t["color"] == c for t in tracks)]
if missing and video_n > 0:
    # washed-out or tinted lighting: retry only the missing colours with a lower
    # saturation bar and a red window kept clear of the wooden table's hue
    log("no video detections for", missing, "- relaxed colour pass")
    COLOR_MODE["sat"] = 0.5
    COLOR_MODE["red_hi"] = 7.0
    extra_tracks = []
    try:
        for fi in range(0, video_n, fstep):
            cams = obs_cams(vframes[fi])
            if cams is None:
                continue
            for name in cams:
                co = cams[name]
                key = cam_key(name)
                model = cam_model(co)
                if model is not None and key in models and math.sqrt(sum((models[key][0][i] - model[0][i]) ** 2 for i in range(3))) > 0.003:
                    continue
                try:
                    img = co.rgb
                except Exception:
                    continue
                lay = image_layout(img)
                if lay is None:
                    continue
                rows, stride = strided_rows(img, lay, 2)
                if rows is None:
                    continue
                blobs = [b for b in detect_blobs(rows, stride, missing) if b[3] <= 300]
                update_tracks(extra_tracks, key, fi, blobs, float(stride), 7.0)
    except Exception as exc:
        log("relaxed pass failed", exc)
    COLOR_MODE["sat"] = 0.8
    COLOR_MODE["red_hi"] = 13.0
    extra_tracks = [t for t in extra_tracks if t["frames"] >= 3 and t["n"] >= 3 and (t["last"] - t["first"]) < 0.6 * video_n]
    log("relaxed pass tracks", len(extra_tracks))
    tracks = tracks + extra_tracks
log("pixel tracks kept", len(tracks))
for t in tracks:
    log("  track", t["cam"], t["color"], "px", (round(t["u"], 1), round(t["v"], 1)), "n", t["n"], "frames", t["frames"], "span", (t["first"], t["last"]))

# ---------------------------------------------------------------- table height
table_z = None
try:
    loc = localize_object("wooden table", camera_name=FRONT, target_frame=frame)
    tpts = cloud_list(loc.point_cloud)
    if len(tpts) > 50:
        table_z = quantile([p[2] for p in tpts], 0.5)
    log("table z", table_z, "from", len(tpts), "points")
except Exception as exc:
    log("table localize failed", exc)

# ---------------------------------------------------------------- cube height (runtime)
tri_z = []
pairs = []
if "wrist" in models and "front" in models:
    for ta in tracks:
        if ta["cam"] != "wrist":
            continue
        for tb in tracks:
            if tb["cam"] != "front" or tb["color"] != ta["color"]:
                continue
            if abs(ta["first"] - tb["first"]) > 3 * fstep or abs(ta["last"] - tb["last"]) > 3 * fstep:
                continue
            tri = triangulate(models["wrist"], ta["u"], ta["v"], models["front"], tb["u"], tb["v"])
            if tri is None:
                continue
            log("  triangulated", ta["color"], [round(v, 3) for v in tri[0]], "gap", round(tri[1], 4))
            if tri[1] < 0.012:
                tri_z.append(tri[0][2])
                pairs.append((ta, tb, tri[0]))
plane_z = None
if tri_z:
    plane_z = quantile(tri_z, 0.5)
    log("cube centre height from triangulation", round(plane_z, 4), "n", len(tri_z))
if plane_z is None and table_z is not None and "wrist" in models:
    # apparent size of the cubes in the top-down wrist view
    est = []
    H = models["wrist"][0][2] - table_z
    f_ = models["wrist"][2][0][0]
    for t in tracks:
        if t["cam"] == "wrist":
            side = math.sqrt(4.0 * t["n"])
            s = side * H / (f_ + side)
            est.append(table_z + 0.5 * s)
    if est:
        plane_z = quantile(est, 0.5)
        log("cube centre height from apparent size", round(plane_z, 4))
if plane_z is None:
    # no runtime estimate of the cube height: intersect the rays with the table plane
    plane_z = table_z if table_z is not None else 0.0
    log("cube centre height FALLBACK (table plane)", plane_z)

# ---------------------------------------------------------------- tracks -> 3D cubes
cube3d = []   # {"color", "P", "tracks", "first"}
for t in tracks:
    if t["cam"] not in models:
        continue
    P = ray_plane(models[t["cam"]], t["u"], t["v"], plane_z)
    if P is None:
        continue
    t["P"] = P
for t in [z[2] for z in sorted([(0 if x["cam"] == "wrist" else 1, i, x) for i, x in enumerate(tracks)])]:
    if "P" not in t:
        continue
    best = None
    for c in cube3d:
        if c["color"] != t["color"] or any(m["cam"] == t["cam"] for m in c["tracks"]):
            continue
        if any(abs(m["first"] - t["first"]) > 3 * fstep for m in c["tracks"]):
            continue
        d = dist2(c["P"], t["P"])
        if d < 0.035 and (best is None or d < best[0]):
            best = (d, c)
    if best is None:
        cube3d.append({"color": t["color"], "P": t["P"], "tracks": [t], "first": t["first"]})
    else:
        best[1]["tracks"].append(t)
        best[1]["first"] = min(best[1]["first"], t["first"])
for c in cube3d:
    log("cube", c["color"], "at", [round(v, 3) for v in c["P"]], "seen by", [m["cam"] for m in c["tracks"]], "first", c["first"])

# ---------------------------------------------------------------- cubes -> containers
now_model = {}
try:
    ocams = obs_cams(get_observation())
    for name in ocams:
        m = cam_model(ocams[name])
        if m is not None:
            now_model[cam_key(name)] = m
except Exception as exc:
    log("current camera models failed", exc)
log("current cameras", [(k, [round(v, 3) for v in now_model[k][0]]) for k in now_model])

cubes = []  # {"color", "center", "fit", "obs", "first"}
for c in [z[2] for z in sorted([(x["first"], i, x) for i, x in enumerate(cube3d)])]:
    fit = None
    for key in ("wrist", "front"):
        if key not in now_model:
            continue
        uv = project_model(now_model[key], c["P"])
        if uv is None or not (2 <= uv[0] < 254 and 2 <= uv[1] < 254):
            log("   cube", c["color"], "projects outside", key, uv)
            continue
        log("resolving cube", c["color"], [round(v, 3) for v in c["P"]], "via", key, "px", (round(uv[0], 1), round(uv[1], 1)))
        fit = container_at_pixel(WRIST if key == "wrist" else FRONT, uv[0], uv[1], table_z)
        if fit is not None and dist2(fit["center"], c["P"]) > 0.045:
            log("   fit too far from cube estimate", round(dist2(fit["center"], c["P"]), 3))
            fit = None
        if fit is not None:
            break
    if fit is None:
        log("   no container fit for cube", c["color"], "- using the cube estimate itself")
        fit = {"center": (c["P"][0], c["P"][1]), "ztop": None, "yaw": None, "n": 0, "n_top": 0}
    dup = None
    for o in cubes:
        if dist2(o["center"], fit["center"]) < 0.02:
            dup = o
    if dup is not None:
        log("   container already assigned to", dup["color"], "- merging/skipping")
        continue
    cubes.append({"color": c["color"], "center": fit["center"], "fit": fit, "obs": sum(m["frames"] for m in c["tracks"]), "first": c["first"]})

if not cubes and tracks:
    log("FALLBACK: resolving front pixel tracks directly")
    for t in [z[2] for z in sorted([(x["first"], i, x) for i, x in enumerate(tracks)])]:
        if t["cam"] != "front":
            continue
        fit = container_at_pixel(FRONT, t["u"], t["v"], table_z)
        if fit is None:
            continue
        if any(dist2(o["center"], fit["center"]) < 0.02 for o in cubes):
            continue
        cubes.append({"color": t["color"], "center": fit["center"], "fit": fit, "obs": t["frames"], "first": t["first"]})

ztops = [c["fit"]["ztop"] for c in cubes if c["fit"]["ztop"] is not None]
common_ztop = quantile(ztops, 0.5) if ztops else None
for c in cubes:
    if c["fit"]["ztop"] is None:
        c["fit"]["ztop"] = common_ztop
    log("cube container", c["color"], "center", (round(c["center"][0], 3), round(c["center"][1], 3)), "ztop", c["fit"]["ztop"], "yaw", c["fit"]["yaw"], "obs", c["obs"], "first", c["first"])

# ---------------------------------------------------------------- plan
used = []
plan = []
for col, mode in groups:
    cands = [c for c in cubes if c["color"] == col and not any(c is u for u in used)]
    if not cands:
        log("no container found for", col, mode)
        continue
    if mode == "one":
        cands = [z[3] for z in sorted([(-c["obs"], c["first"], i, c) for i, c in enumerate(cands)])][:1]
    for c in cands:
        used.append(c)
    plan.append((col, mode, cands))
log("plan:", [(col, mode, [(round(c["center"][0], 3), round(c["center"][1], 3)) for c in cs]) for col, mode, cs in plan])
report["plan"] = [(col, mode, [(round(c["center"][0], 3), round(c["center"][1], 3)) for c in cs]) for col, mode, cs in plan]

# ---------------------------------------------------------------- motion helpers
steps_used = [0]


def ee_pos():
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


JOINT_TOL = 0.04


def move_api(pos, quat, tol, max_steps, label):
    """tol: TCP position tolerance in metres (the API tolerance is joint-space)."""
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), quat, frame)
    for attempt in range(3):
        try:
            res = move_to_pose(target, tolerance=JOINT_TOL, max_steps=max_steps)
        except Exception as exc:
            log("move", label, "raised", exc)
            return False
        steps_used[0] += result_steps(res)
        now = ee_pos()
        err = None
        if now is not None:
            err = math.sqrt(sum((now[i] - pos[i]) ** 2 for i in range(3)))
        ok = False
        try:
            ok = bool(res.ok)
        except Exception:
            ok = False
        log("move", label, "ok", ok, "steps", result_steps(res), "total", steps_used[0], "err", None if err is None else round(err, 4))
        if not ok:
            try:
                log("   status", res.status, "error:", str(res.error)[:240])
            except Exception:
                pass
            try:
                if bool(res.terminated) or bool(res.truncated):
                    return False
            except Exception:
                pass
        if err is not None and err <= tol:
            return True
        if err is None and ok:
            return True
        if result_steps(res) == 0:
            max_steps = max_steps + 100
        else:
            max_steps = 60
    return False


grip_cmd = [1.0]
use_step = [True]
episode_over = [False]
EMB = None
try:
    EMB = get_robot_state().embodiment
except Exception:
    EMB = None
MAX_JOINT_STEP = 0.05


def current_q():
    try:
        return [float(x) for x in get_robot_state().joint_positions["primary"]]
    except Exception:
        return None


def make_action(q, g):
    cmd = None
    if EMB is not None:
        try:
            cmd = ArmCommand("joint_position", [float(x) for x in q], gripper_position=float(g), embodiment=EMB)
        except Exception:
            cmd = None
    if cmd is None:
        cmd = ArmCommand("joint_position", [float(x) for x in q], gripper_position=float(g))
    return RobotAction({"primary": cmd})


def step_ok(r):
    try:
        if bool(r.terminated) or bool(r.truncated):
            episode_over[0] = True
            return False
    except Exception:
        pass
    try:
        if r.error is not None:
            log("   step error", str(r.error)[:200])
            return False
    except Exception:
        pass
    return True


def tcp_err(pos):
    now = ee_pos()
    if now is None:
        return None
    return math.sqrt(sum((now[i] - pos[i]) ** 2 for i in range(3)))


def move_step(pos, quat, tol, label):
    """Joint-interpolated motion streamed one control tick at a time: no fixed-tolerance
    joint convergence servo, the TCP position is what is checked.  Returns True/False,
    or None when this path is unavailable (caller falls back to move_to_pose)."""
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), quat, frame)
    q0 = current_q()
    if q0 is None:
        return None
    try:
        ik = solve_ik(target, seed_joints=q0)
    except Exception as exc:
        log("solve_ik raised", exc)
        return None
    try:
        if not ik.ok:
            log("move", label, "IK failed", str(ik.error)[:200])
            return None
        q1 = [float(x) for x in ik.joint_positions]
    except Exception as exc:
        log("IK result unreadable", exc)
        return None
    dmax = max(abs(q1[i] - q0[i]) for i in range(len(q0)))
    n = max(1, int(math.ceil(dmax / MAX_JOINT_STEP)))
    ticks = 0
    for k in range(1, n + 1):
        qk = [q0[i] + (q1[i] - q0[i]) * k / n for i in range(len(q0))]
        try:
            r = step(make_action(qk, grip_cmd[0]))
        except Exception as exc:
            log("step raised", exc)
            if ticks == 0:
                use_step[0] = False
                return None
            return False
        ticks += 1
        if not step_ok(r):
            if ticks == 1 and not episode_over[0]:
                use_step[0] = False
                return None
            steps_used[0] += ticks
            return False
    err = tcp_err(pos)
    settle = 0
    while err is not None and err > tol and settle < 12:
        try:
            r = step(make_action(q1, grip_cmd[0]))
        except Exception as exc:
            log("step raised", exc)
            break
        settle += 1
        if not step_ok(r):
            break
        err = tcp_err(pos)
    steps_used[0] += ticks + settle
    log("move", label, "ticks", ticks, "+settle", settle, "total", steps_used[0], "err", None if err is None else round(err, 4))
    return err is not None and err <= max(tol, 0.004) * 2.0


def move(pos, quat, tol, max_steps, label):
    if episode_over[0]:
        return False
    if use_step[0]:
        res = move_step(pos, quat, tol, label)
        if res is not None:
            return res
        log("move", label, "falling back to move_to_pose")
    return move_api(pos, quat, tol, max_steps, label)


def do_open():
    grip_cmd[0] = 1.0
    return open_gripper()


def do_close():
    grip_cmd[0] = 0.0
    return close_gripper()


def grasp_quat(yaw):
    yaw_t = home_yaw
    if yaw is not None:
        best = None
        for k in range(-4, 5):
            cand = yaw + k * math.pi / 2.0
            d = abs(wrap(cand - home_yaw))
            if best is None or d < best[0]:
                best = (d, cand)
        yaw_t = best[1]
    delta = wrap(yaw_t - home_yaw)
    return qmul((math.cos(delta / 2.0), 0.0, 0.0, math.sin(delta / 2.0)), home_q)


GRASP_BELOW_TOP = 0.011
HOVER_ABOVE_TOP = 0.10
PRE_ABOVE_TOP = 0.04


def refine(fit, label):
    """From the hover pose, re-segment containers in the wrist view and take the one
    nearest the expected centre."""
    try:
        ocams = obs_cams(get_observation())
        wm = None
        for name in ocams:
            if cam_key(name) == "wrist":
                wm = cam_model(ocams[name])
        if wm is not None:
            zq = fit["ztop"] - 0.005 if fit["ztop"] is not None else (table_z if table_z is not None else plane_z)
            uv = project_model(wm, (fit["center"][0], fit["center"][1], zq))
            if uv is not None and 2 <= uv[0] < 254 and 2 <= uv[1] < 254:
                f2 = container_at_pixel(WRIST, uv[0], uv[1], table_z)
                if f2 is not None and dist2(f2["center"], fit["center"]) < 0.03:
                    log(label, "refined (point) centre", (round(f2["center"][0], 3), round(f2["center"][1], 3)), "ztop", round(f2["ztop"], 3), "yaw", f2["yaw"], "moved", round(dist2(f2["center"], fit["center"]), 3))
                    if f2["yaw"] is None:
                        f2["yaw"] = fit["yaw"]
                    return f2
                log(label, "point refine rejected", None if f2 is None else round(dist2(f2["center"], fit["center"]), 3))
    except Exception as exc:
        log(label, "point refine failed", exc)
    best = None
    for prompt in ("white box", "white container"):
        try:
            segset = segment_text(WRIST, prompt)
        except Exception as exc:
            log("refine segment_text failed", exc)
            continue
        cands = seg_candidates(segset, 10)
        for cand in cands:
            if cand["score"] < 0.1:
                continue
            pts = project(cand["mask"], WRIST)
            if len(pts) < 20:
                continue
            sp = spread_xy(pts)
            if sp > 0.085 or sp < 0.015:
                continue
            f2 = fit_top(pts, table_z)
            if f2 is None:
                continue
            d = dist2(f2["center"], fit["center"])
            if d < 0.035 and (best is None or d < best[0]):
                best = (d, f2)
        if best is not None:
            break
    if best is None:
        log(label, "refine: no matching container, keep estimate")
        return fit
    f2 = best[1]
    log(label, "refined centre", (round(f2["center"][0], 3), round(f2["center"][1], 3)), "ztop", round(f2["ztop"], 3), "yaw", f2["yaw"], "moved", round(best[0], 3))
    if f2["yaw"] is None:
        f2["yaw"] = fit["yaw"]
    return f2


def pick(fit, label):
    cx, cy = fit["center"]
    ztop = fit["ztop"]
    quat = grasp_quat(fit["yaw"])
    do_open()
    if ztop is None:
        # no container height measured anywhere: look from a conservative height first
        base_z = table_z if table_z is not None else plane_z
        move((cx, cy, base_z + 2.0 * HOVER_ABOVE_TOP), quat, 0.012, 200, label + " high look")
        fit = refine(fit, label)
        if fit["ztop"] is None:
            log(label, "container height still unknown - skipping")
            return None
        ztop = fit["ztop"]
    move((cx, cy, ztop + HOVER_ABOVE_TOP), quat, 0.012, 200, label + " hover")
    fit = refine(fit, label)
    cx, cy = fit["center"]
    ztop = fit["ztop"]
    quat = grasp_quat(fit["yaw"])
    gz = ztop - GRASP_BELOW_TOP
    move((cx, cy, gz), quat, 0.005, 100, label + " descend")
    open_val = 1.0
    res = do_close()
    steps_used[0] += result_steps(res)
    closed_val = gripper_value()
    log(label, "gripper after close", closed_val)
    if closed_val is not None and closed_val < 0.08:
        log(label, "grasp looks empty - re-localising and retrying")
        do_open()
        move((cx, cy, gz + 0.06), quat, 0.012, 80, label + " back off")
        fit = refine(fit, label)
        cx, cy = fit["center"]
        quat = grasp_quat(fit["yaw"])
        gz = fit["ztop"] - GRASP_BELOW_TOP - 0.004
        move((cx, cy, gz), quat, 0.005, 100, label + " descend again")
        res = do_close()
        steps_used[0] += result_steps(res)
        closed_val = gripper_value()
        log(label, "gripper after second close", closed_val)
    move((cx, cy, gz + 0.13), quat, 0.015, 100, label + " lift")
    return (cx, cy, gz, quat, closed_val)


def put_back(grasp, label):
    cx, cy, gz, quat, cv = grasp
    move((cx, cy, gz + 0.004), quat, 0.006, 100, label + " lower")
    res = do_open()
    steps_used[0] += result_steps(res)
    move((cx, cy, gz + 0.10), quat, 0.015, 80, label + " retreat")


sequence = []
for col, mode, cs in plan:
    remaining = list(cs)
    here = ee_pos()
    while remaining:
        if here is None:
            nxt = remaining[0]
        else:
            nxt = [z[2] for z in sorted([(dist2(c["center"], here), i, c) for i, c in enumerate(remaining)])][0]
        remaining = [c for c in remaining if c is not nxt]
        sequence.append((col, nxt))
        here = nxt["center"]
log("pick sequence:", [(col, (round(c["center"][0], 3), round(c["center"][1], 3))) for col, c in sequence])

picked = []
for i in range(len(sequence)):
    col, c = sequence[i]
    label = col + "#" + str(i)
    try:
        grasp = pick(c["fit"], label)
        if grasp is None:
            continue
        picked.append((label, grasp[4]))
        if i < len(sequence) - 1:
            put_back(grasp, label)
    except Exception as exc:
        log("pick sequence failed", label, exc)

report["picked"] = picked
report["steps_used"] = steps_used[0]
report["final_ee"] = ee_pos()
result = report
