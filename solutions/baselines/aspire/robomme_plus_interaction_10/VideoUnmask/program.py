import math

# VideoUnmask (RoboMME-Plus): the conditioning video reveals coloured cubes phase by phase,
# each later covered by a white container; extra decoy containers and occluding posts may be
# present.  Cubes are located in 3D from every video frame (front + wrist, RGB-D, per-frame
# camera pose), clustered into instances, and each target instance is matched to the nearest
# container found in the current scene (top-down wrist view first).  Targets are lifted in
# instruction order; "all containers hiding X cubes" lifts every X instance.  Each container
# but the last is put back down before the next pick.

COLOR_WORDS = ("red", "green", "blue", "yellow", "purple", "cyan", "magenta", "orange", "pink")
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



def spread_xy(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return max(quantile(xs, 0.9) - quantile(xs, 0.1), quantile(ys, 0.9) - quantile(ys, 0.1))


def median_xy(pts):
    return (quantile([p[0] for p in pts], 0.5), quantile([p[1] for p in pts], 0.5))


# ---------------------------------------------------------------- colour + camera geometry
def hsv(r, g, b):
    mx = max(r, g, b)
    mn = min(r, g, b)
    d = mx - mn
    s = 0.0 if mx <= 0 else d / mx
    if d <= 0:
        return (0.0, s, mx)
    if mx == r:
        h = 60.0 * (((g - b) / d) % 6.0)
    elif mx == g:
        h = 60.0 * ((b - r) / d + 2.0)
    else:
        h = 60.0 * ((r - g) / d + 4.0)
    return (h, s, mx)


HUE_RANGES = {
    "red": ((340.0, 360.0), (0.0, 10.0)),
    "orange": ((15.0, 38.0),),
    "yellow": ((42.0, 70.0),),
    "green": ((75.0, 165.0),),
    "cyan": ((170.0, 200.0),),
    "blue": ((200.0, 255.0),),
    "purple": ((255.0, 295.0),),
    "magenta": ((295.0, 340.0),),
    "pink": ((295.0, 345.0),),
}
SAT_MIN = 0.5
VAL_MIN = 45


def classify(px, names):
    h, s, v = hsv(float(px[0]), float(px[1]), float(px[2]))
    if s < SAT_MIN or v < VAL_MIN:
        return None
    for name in names:
        for lo, hi in HUE_RANGES.get(name, ()):
            if lo <= h <= hi:
                return name
    return None


def to_rgb_rows(arr):
    try:
        rows = arr.tolist()
    except Exception:
        rows = [list(list(p) for p in row) for row in arr]
    peak = 0.0
    for v in range(0, len(rows), 16):
        for u in range(0, len(rows[0]), 16):
            peak = max(peak, float(rows[v][u][0]), float(rows[v][u][1]), float(rows[v][u][2]))
    if peak <= 1.5:
        rows = [[[255.0 * float(p[0]), 255.0 * float(p[1]), 255.0 * float(p[2])] for p in row] for row in rows]
    return rows


def to_depth_rows(arr):
    try:
        rows = arr.tolist()
    except Exception:
        rows = [list(row) for row in arr]
    try:
        rows[0][0][0]
        rows = [[float(p[0]) for p in row] for row in rows]
    except Exception:
        pass
    return rows


def quat_R(q):
    w, x, y, z = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def cam_model(camobs):
    K = camobs.intrinsics
    try:
        K = K.tolist()
    except Exception:
        K = [list(r) for r in K]
    pose = camobs.camera_pose
    t = tuple(float(x) for x in pose.position)
    R = quat_R(tuple(float(x) for x in pose.quaternion_wxyz))
    return {"fx": float(K[0][0]), "fy": float(K[1][1]), "cx": float(K[0][2]), "cy": float(K[1][2]), "R": R, "t": t,
            "frame": str(pose.frame)}


CONVS = (("cv", "z"), ("cv", "range"), ("gl", "z"), ("gl", "range"))


def pix_to_base(m, u, v, d, conv, scale):
    d = d * scale
    x = (u - m["cx"]) / m["fx"]
    y = (v - m["cy"]) / m["fy"]
    if conv[1] == "range":
        n = math.sqrt(x * x + y * y + 1.0)
        z = d / n
    else:
        z = d
    if conv[0] == "cv":
        pc = (x * z, y * z, z)
    else:
        pc = (x * z, -y * z, -z)
    R = m["R"]
    t = m["t"]
    return (R[0][0] * pc[0] + R[0][1] * pc[1] + R[0][2] * pc[2] + t[0],
            R[1][0] * pc[0] + R[1][1] * pc[1] + R[1][2] * pc[2] + t[1],
            R[2][0] * pc[0] + R[2][1] * pc[1] + R[2][2] * pc[2] + t[2])


def calibrate(m, drows, label):
    """Pick the camera convention that makes the scene's dominant surface flat and horizontal."""
    h = len(drows)
    w = len(drows[0])
    samples = []
    for v in range(4, h, 10):
        for u in range(4, w, 10):
            d = float(drows[v][u])
            if d > 0 and d == d:
                samples.append((u, v, d))
    if not samples:
        return (("cv", "z"), 1.0)
    med = quantile([s[2] for s in samples], 0.5)
    scale = 0.001 if med > 20.0 else 1.0
    best = None
    for conv in CONVS:
        zs = [pix_to_base(m, u, v, d, conv, scale)[2] for u, v, d in samples]
        zmed = quantile(zs, 0.5)
        # fraction of samples on a horizontal plane at the median height
        near = sum(1 for z in zs if abs(z - zmed) < 0.01)
        frac = near / float(len(zs))
        key = (frac, -abs(zmed))
        log("calib", label, conv, "plane frac", round(frac, 3), "z med", round(zmed, 4))
        if best is None or key > best[0]:
            best = (key, conv)
    return (best[1], scale)


def field_names(text):
    names = []
    cur = ""
    for ch in text:
        if ch.isalnum() or ch == "_":
            cur += ch
            continue
        if ch == "=" and cur and not cur[0].isdigit() and cur not in names:
            names.append(cur)
        cur = ""
    return names


# ---------------------------------------------------------------- instruction parsing
context = get_task_context()
language = str(context.language)
report["task"] = language
log("language:", language)
low = language.lower()
mentions = []
for name in COLOR_WORDS:
    start = 0
    while True:
        idx = low.find(name, start)
        if idx < 0:
            break
        mentions.append((idx, name))
        start = idx + len(name)
mentions = sorted(mentions)
targets = []  # list of (colour, want_all)
prev_end = 0
for idx, name in mentions:
    clause = low[prev_end:idx]
    want_all = ("all " in clause) or ((name + " cubes") in low[idx:idx + len(name) + 7])
    if not any(t[0] == name for t in targets):
        targets.append((name, want_all))
    prev_end = idx + len(name)
report["targets"] = targets
log("targets (colour, all):", targets)
target_names = [t[0] for t in targets]
scan_names = list(target_names) + [c for c in COLOR_WORDS if c not in target_names]

state = get_robot_state()
base_frame = state.base_frame
home_pose = state.end_effector_poses["primary"]
frame = base_frame
home_q = tuple(float(x) for x in home_pose.quaternion_wxyz)
home_pos = tuple(float(x) for x in home_pose.position)
home_yaw = quat_yaw(home_q)
same_frame = True
try:
    same_frame = str(home_pose.frame) == str(base_frame)
except Exception:
    same_frame = True
log("base_frame", base_frame, "home pos", home_pos, "home q", home_q)
try:
    log("controller metadata:", str(cam_robomme.get_controller_metadata())[:1500])
except Exception as exc:
    log("controller metadata failed", exc)

# ---------------------------------------------------------------- containers in the current scene
def project_cam(mask, cam):
    tries = [mask] + raw_masks(mask)
    for item in tries:
        try:
            pc = mask_to_point_cloud(item, cam, target_frame=frame)
        except Exception as exc:
            if project_errors[0] < 6:
                log("mask_to_point_cloud failed", exc)
            project_errors[0] += 1
            continue
        pts = cloud_list(pc)
        if pts:
            return pts
    return []


def gather_containers(cam):
    found = []
    for prompt in ("white cube", "white box", "white container", "container", "box"):
        if prompt in ("container", "box") and len(found) >= 2:
            break
        try:
            segset = segment_text(cam, prompt)
        except Exception as exc:
            log("segment_text failed", cam, prompt, exc)
            continue
        cands = seg_candidates(segset)
        log("segment_text", cam, prompt, "->", len(cands), [(None if c["box"] is None else [round(b) for b in c["box"]], round(c["score"], 3)) for c in cands][:12])
        for cand in cands:
            if cand["score"] < 0.03:
                continue
            pts = project_cam(cand["mask"], cam)
            pts = [p for p in pts if -0.02 < p[2] < 0.2]
            if len(pts) < 12:
                continue
            sp = spread_xy(pts)
            zs = [p[2] for p in pts]
            ztop = quantile(zs, 0.97)
            if sp > 0.08 or ztop < 0.02 or ztop > 0.15:
                continue
            mxy = median_xy(pts)
            dup = None
            for other in found:
                oxy = other["xy"]
                if math.sqrt((mxy[0] - oxy[0]) ** 2 + (mxy[1] - oxy[1]) ** 2) < 0.025:
                    dup = other
                    break
            if dup is not None:
                dup["points"].extend(pts)
                continue
            found.append({"xy": mxy, "points": list(pts), "box": cand["box"], "cam": cam, "prompt": prompt, "score": cand["score"],
                          "c3": (mxy[0], mxy[1], quantile(zs, 0.5))})
    return found


def fit_points(pool):
    if len(pool) < 10:
        return None
    zs = sorted((p[2] for p in pool), reverse=True)
    rank = max(2, int(0.03 * len(zs)))
    ztop = zs[min(rank, len(zs) - 1)]
    zlow = quantile([p[2] for p in pool], 0.03)
    top = [p for p in pool if p[2] >= ztop - 0.007]
    if len(top) < 6:
        return {"center": median_xy(pool), "ztop": ztop, "zlow": zlow, "yaw": None, "n_top": len(top), "n": len(pool)}
    a, cx, cy, w, h = rect_fit([(p[0], p[1]) for p in top])
    return {"center": (cx, cy), "ztop": ztop, "zlow": zlow, "yaw": a, "w": w, "h": h, "n_top": len(top), "n": len(pool)}


per_cam = {}
containers = []
for cam in ("wrist", "front"):
    got = gather_containers(cam)
    per_cam[cam] = got
    log("camera", cam, "container candidates", len(got), [(round(g["xy"][0], 3), round(g["xy"][1], 3), len(g["points"])) for g in got])
    for g in got:
        dup = None
        for c in containers:
            if math.sqrt((g["xy"][0] - c["xy"][0]) ** 2 + (g["xy"][1] - c["xy"][1]) ** 2) < 0.03:
                dup = c
                break
        if dup is None:
            containers.append({"xy": g["xy"], "points": list(g["points"]), "cam": cam})
        elif dup["cam"] == cam:
            dup["points"].extend(g["points"])

zlows = []
for c in containers:
    pool = [p for p in c["points"] if abs(p[0] - c["xy"][0]) <= 0.035 and abs(p[1] - c["xy"][1]) <= 0.035]
    fit = fit_points(pool)
    if fit is None:
        fit = fit_points(c["points"])
    c["fit"] = fit
    if fit is not None:
        c["xy"] = fit["center"]
        zlows.append(fit["zlow"])
    log("container", c["cam"], "xy", (round(c["xy"][0], 3), round(c["xy"][1], 3)), "fit", fit)
table_z = quantile(zlows, 0.5) if zlows else 0.0
if table_z is None:
    table_z = 0.0
log("table z estimate", round(table_z, 4))

# ---------------------------------------------------------------- camera convention from the current scene
current_models = {}
for cam in ("front", "wrist"):
    try:
        obs_now = get_observation([cam])
        co_now = obs_now.cameras[cam]
        current_models[cam] = cam_model(co_now)
        log("current", cam, "camera fields:", field_names(str(co_now)))
    except Exception as exc:
        log("current camera model failed", cam, exc)


def base_to_pix(m, X, conv):
    R = m["R"]
    t = m["t"]
    d = (X[0] - t[0], X[1] - t[1], X[2] - t[2])
    pc = (R[0][0] * d[0] + R[1][0] * d[1] + R[2][0] * d[2],
          R[0][1] * d[0] + R[1][1] * d[1] + R[2][1] * d[2],
          R[0][2] * d[0] + R[1][2] * d[1] + R[2][2] * d[2])
    if conv == "cv":
        if pc[2] <= 1e-6:
            return None
        return (m["fx"] * pc[0] / pc[2] + m["cx"], m["fy"] * pc[1] / pc[2] + m["cy"])
    if pc[2] >= -1e-6:
        return None
    return (m["fx"] * pc[0] / (-pc[2]) + m["cx"], m["fy"] * (-pc[1]) / (-pc[2]) + m["cy"])


def choose_conv():
    score = {"cv": 0, "gl": 0}
    for cam in ("front", "wrist"):
        m = current_models.get(cam)
        if m is None:
            continue
        for g in per_cam.get(cam, []):
            box = g["box"]
            if box is None:
                continue
            for conv in ("cv", "gl"):
                p = base_to_pix(m, g["c3"], conv)
                if p is not None and box[0] - 3 <= p[0] <= box[2] + 3 and box[1] - 3 <= p[1] <= box[3] + 3:
                    score[conv] += 1
    log("camera convention votes", score)
    return "gl" if score["gl"] > score["cv"] else "cv"


CONV = choose_conv()


def ray_to_plane(m, u, v, conv, zplane):
    x = (u - m["cx"]) / m["fx"]
    y = (v - m["cy"]) / m["fy"]
    dc = (x, y, 1.0) if conv == "cv" else (x, -y, -1.0)
    R = m["R"]
    dw = (R[0][0] * dc[0] + R[0][1] * dc[1] + R[0][2] * dc[2],
          R[1][0] * dc[0] + R[1][1] * dc[1] + R[1][2] * dc[2],
          R[2][0] * dc[0] + R[2][1] * dc[1] + R[2][2] * dc[2])
    t = m["t"]
    if abs(dw[2]) < 1e-6:
        return None
    s = (zplane - t[2]) / dw[2]
    if s <= 0:
        return None
    return (t[0] + s * dw[0], t[1] + s * dw[1], zplane)


CUBE_PLANE = table_z + 0.012

# ---------------------------------------------------------------- conditioning video -> cube instances
video = []
try:
    video = list(cam_robomme.get_conditioning_video())
except Exception as exc:
    log("conditioning video failed", exc)
log("video frames", len(video))
events = []
moving_frames = []


def video_cam(obs, cam):
    try:
        return obs.cameras[cam]
    except Exception:
        return None


for cam in ("front", "wrist"):
    if not video:
        break
    last = video_cam(video[-1], cam)
    if last is None:
        continue
    try:
        log("video", cam, "camera fields:", field_names(str(last)), "obs fields:", field_names(str(video[-1]))[:40])
    except Exception:
        pass
    try:
        final_rows = to_rgb_rows(last.rgb)
    except Exception as exc:
        log("no rgb for", cam, exc)
        continue
    H = len(final_rows)
    W = len(final_rows[0])
    first_rows = final_rows
    try:
        first_rows = to_rgb_rows(video_cam(video[0], cam).rgb)
    except Exception:
        first_rows = final_rows
    # colours already common in the first frame are scene background (e.g. a wooden table);
    # for those a cube pixel must also differ from the first frame
    bg_count = {}
    total = 0
    for v in range(0, H, 2):
        for u in range(0, W, 2):
            total += 1
            c0 = classify(first_rows[v][u], scan_names)
            if c0 is not None:
                bg_count[c0] = bg_count.get(c0, 0) + 1
    background = [c for c in bg_count if bg_count[c] > 0.003 * total]
    log("camera", cam, "first-frame colour counts", bg_count, "background colours", background)
    static_model = None
    try:
        static_model = cam_model(last)
    except Exception as exc:
        log("video frame has no usable camera pose", cam, exc)
    if static_model is None and cam == "front":
        static_model = current_models.get(cam)  # the front camera is fixed
    n = len(video)
    for fi in range(0, n, 3):
        co = video_cam(video[fi], cam)
        if co is None:
            continue
        try:
            rows = to_rgb_rows(co.rgb)
        except Exception:
            continue
        samples = {}
        for v in range(0, H, 2):
            row = rows[v]
            frow = final_rows[v]
            for u in range(0, W, 2):
                c = classify(row[u], scan_names)
                if c is None:
                    continue
                if classify(frow[u], (c,)) == c:
                    continue
                if c in background and classify(first_rows[v][u], (c,)) == c:
                    continue
                samples.setdefault(c, []).append((u, v))
        if not samples:
            continue
        m = static_model
        try:
            m = cam_model(co)
        except Exception:
            m = static_model
        if cam != "front":
            # a moving camera's recorded pose may lag its image: only trust stationary frames
            moving = False
            for nb in (fi - 1, fi + 1):
                if nb < 0 or nb >= n:
                    continue
                try:
                    mn = cam_model(video_cam(video[nb], cam))
                except Exception:
                    continue
                dt = math.sqrt(sum((mn["t"][k] - m["t"][k]) ** 2 for k in range(3)))
                dr = sum(abs(mn["R"][a][b] - m["R"][a][b]) for a in range(3) for b in range(3))
                if dt > 0.002 or dr > 0.01:
                    moving = True
            if moving:
                moving_frames.append(fi)
                continue
        for c in samples:
            pts = samples[c]
            clusters = []
            for p in pts:
                placed = False
                for cl in clusters:
                    if abs(p[0] - cl["u"]) <= 12 and abs(p[1] - cl["v"]) <= 12:
                        cl["pts"].append(p)
                        k = len(cl["pts"])
                        cl["u"] = cl["u"] + (p[0] - cl["u"]) / k
                        cl["v"] = cl["v"] + (p[1] - cl["v"]) / k
                        placed = True
                        break
                if not placed:
                    clusters.append({"u": p[0], "v": p[1], "pts": [p]})
            for cl in clusters:
                if len(cl["pts"]) < 2:
                    continue
                u0 = max(0, min(p[0] for p in cl["pts"]) - 3)
                u1 = min(W - 1, max(p[0] for p in cl["pts"]) + 3)
                v0 = max(0, min(p[1] for p in cl["pts"]) - 3)
                v1 = min(H - 1, max(p[1] for p in cl["pts"]) + 3)
                xyz = []
                us = []
                vs = []
                for v in range(v0, v1 + 1):
                    for u in range(u0, u1 + 1):
                        if classify(rows[v][u], (c,)) != c or classify(final_rows[v][u], (c,)) == c:
                            continue
                        if c in background and classify(first_rows[v][u], (c,)) == c:
                            continue
                        us.append(u)
                        vs.append(v)
                        if m is not None:
                            q = ray_to_plane(m, u + 0.5, v + 0.5, CONV, CUBE_PLANE)
                            if q is not None:
                                xyz.append(q)
                if len(us) < 4:
                    continue
                pos = None
                if len(xyz) >= 3:
                    pos = (quantile([q[0] for q in xyz], 0.5), quantile([q[1] for q in xyz], 0.5), CUBE_PLANE)
                events.append({"c": c, "cam": cam, "fi": fi, "xyz": pos, "n": len(us),
                               "uv": (sum(us) / len(us), sum(vs) / len(vs))})

log("wrist frames skipped as moving:", moving_frames)
wp = []
for fi in range(0, len(video), 6):
    try:
        mm = cam_model(video_cam(video[fi], "wrist"))
        wp.append((fi, tuple(round(x, 3) for x in mm["t"])))
    except Exception:
        break
log("wrist camera positions:", wp)
for e in events[:150]:
    log("event", e["c"], e["cam"], e["fi"], "n", e["n"], "uv", (round(e["uv"][0], 1), round(e["uv"][1], 1)),
        "xyz", None if e["xyz"] is None else tuple(round(x, 3) for x in e["xyz"]))

instances = []
for e in events:
    if e["xyz"] is None:
        continue
    best = None
    for inst in instances:
        if inst["c"] != e["c"]:
            continue
        d = math.sqrt((inst["x"] - e["xyz"][0]) ** 2 + (inst["y"] - e["xyz"][1]) ** 2)
        if d < 0.035 and (best is None or d < best[0]):
            best = (d, inst)
    if best is None:
        instances.append({"c": e["c"], "x": e["xyz"][0], "y": e["xyz"][1], "n": e["n"],
                          "frames": set([e["fi"]]), "cams": set([e["cam"]]), "pts": [e["xyz"]], "w": [e["n"]]})
    else:
        inst = best[1]
        inst["pts"].append(e["xyz"])
        inst["w"].append(e["n"])
        inst["n"] += e["n"]
        inst["frames"].add(e["fi"])
        inst["cams"].add(e["cam"])
        tw = float(sum(inst["w"]))
        inst["x"] = sum(p[0] * wt for p, wt in zip(inst["pts"], inst["w"])) / tw
        inst["y"] = sum(p[1] * wt for p, wt in zip(inst["pts"], inst["w"])) / tw
for inst in instances:
    log("instance", inst["c"], "xy", (round(inst["x"], 3), round(inst["y"], 3)), "n", inst["n"],
        "frames", len(inst["frames"]), "first", min(inst["frames"]), "cams", sorted(inst["cams"]))
report["instances"] = [(i["c"], round(i["x"], 3), round(i["y"], 3), i["n"], len(i["frames"])) for i in instances]

def container_at(x, y):
    """Point-prompt the current images at a remembered cube location to recover a container
    that text segmentation (top-5 only) did not return."""
    for cam in ("wrist", "front"):
        m = current_models.get(cam)
        if m is None:
            continue
        for dz in (0.06, 0.035):
            p = base_to_pix(m, (x, y, table_z + dz), CONV)
            if p is None or p[0] < 0 or p[1] < 0 or p[0] >= 255 or p[1] >= 255:
                continue
            try:
                cands = seg_candidates(segment_points(cam, [[int(round(p[0])), int(round(p[1]))]]))
            except Exception as exc:
                log("segment_points failed", cam, exc)
                continue
            for cand in cands[:3]:
                pts = [q for q in project_cam(cand["mask"], cam) if -0.02 < q[2] < 0.2]
                if len(pts) < 12:
                    continue
                sp = spread_xy(pts)
                ztop = quantile([q[2] for q in pts], 0.97)
                mxy = median_xy(pts)
                dd = math.sqrt((mxy[0] - x) ** 2 + (mxy[1] - y) ** 2)
                log("   point prompt", cam, (round(p[0]), round(p[1])), "spread", round(sp, 3), "ztop", round(ztop, 3), "xy", (round(mxy[0], 3), round(mxy[1], 3)), "d", round(dd, 3))
                if sp > 0.08 or ztop < 0.02 or ztop > 0.15 or dd > 0.05:
                    continue
                pool = [q for q in pts if abs(q[0] - mxy[0]) <= 0.035 and abs(q[1] - mxy[1]) <= 0.035]
                fit = fit_points(pool)
                if fit is None:
                    continue
                return {"xy": fit["center"], "points": pts, "cam": cam + "-point", "fit": fit}
    return None


def cand_dist(c, inst):
    return math.sqrt((c["xy"][0] - inst["x"]) ** 2 + (c["xy"][1] - inst["y"]) ** 2)


# ---------------------------------------------------------------- assignment
HUE_NEIGHBOURS = {
    "orange": ("yellow", "red"),
    "yellow": ("orange",),
    "purple": ("magenta", "pink", "blue"),
    "magenta": ("purple", "pink"),
    "pink": ("magenta", "purple"),
    "cyan": ("blue", "green"),
    "blue": ("cyan", "purple"),
    "red": ("orange", "magenta"),
    "green": ("cyan",),
}
MIN_FRAMES = 4  # sampled every 3rd frame: a revealed cube stays visible for ~30 frames
MIN_PIXELS = 30
plan = []
for colour, want_all in targets:
    names = [colour]
    if not any(i["c"] == colour for i in instances):
        # colour naming at a hue boundary (e.g. orange/yellow): accept an adjacent hue
        # name that the instruction does not use for anything else
        for nb in HUE_NEIGHBOURS.get(colour, ()):
            if nb not in target_names and any(i["c"] == nb for i in instances):
                log("no", colour, "instance; using adjacent hue", nb)
                names = [nb]
                break
    mine = [i for i in instances if i["c"] in names]
    # both cameras count: occluding posts can hide a cube from the front view that the
    # wrist view still sees (and vice versa)
    mine = [pair[2] for pair in sorted([(-i["n"], k, i) for k, i in enumerate(mine)])]
    strong = [i for i in mine if len(i["frames"]) >= MIN_FRAMES and i["n"] >= MIN_PIXELS]
    if not strong:
        strong = mine[:1]
    if not want_all:
        strong = strong[:1]
    chosen = []
    for inst in strong:
        best = None
        for c in containers:
            if c["fit"] is None:
                continue
            d = cand_dist(c, inst)
            if best is None or d < best[0]:
                best = (d, c)
        if best is None or best[0] > 0.03:
            extra = container_at(inst["x"], inst["y"])
            if extra is not None:
                d = cand_dist(extra, inst)
                log("point-prompt container for", colour, (round(extra["xy"][0], 3), round(extra["xy"][1], 3)), "d", round(d, 3))
                dup = None
                for c in containers:
                    if math.sqrt((extra["xy"][0] - c["xy"][0]) ** 2 + (extra["xy"][1] - c["xy"][1]) ** 2) < 0.025:
                        dup = c
                if dup is None:
                    containers.append(extra)
                    if best is None or d < best[0]:
                        best = (d, extra)
        if best is None or best[0] > 0.05:
            log("no container near", colour, "instance", (round(inst["x"], 3), round(inst["y"], 3)), "best", None if best is None else round(best[0], 3))
            continue
        if any(best[1] is ch for ch in chosen):
            continue
        log("assign", colour, "instance", (round(inst["x"], 3), round(inst["y"], 3)), "-> container", (round(best[1]["xy"][0], 3), round(best[1]["xy"][1], 3)), "d", round(best[0], 3))
        chosen.append(best[1])
    for c in chosen:
        plan.append((colour, c["fit"]))
report["plan"] = [(c, f["center"], f["ztop"]) for c, f in plan]
# diagnostics only: does point prompting recover containers for the other instances?
diag_n = 0
for inst in instances:
    if inst["c"] in target_names or "front" not in inst["cams"] or len(inst["frames"]) < MIN_FRAMES or diag_n >= 2:
        continue
    diag_n += 1
    got = container_at(inst["x"], inst["y"])
    log("diag point-prompt", inst["c"], (round(inst["x"], 3), round(inst["y"], 3)), "->", None if got is None else (round(got["xy"][0], 3), round(got["xy"][1], 3)))
log("plan", report["plan"])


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


GRIP = [1.0]
FAST = {"enabled": True, "failures": 0, "ended": False}
SETTLE_STEPS = 8


def step_ended(res):
    for probe in (0, 1, 2):
        try:
            if probe == 0 and bool(res.terminated):
                return True
            if probe == 1 and bool(res.truncated):
                return True
            if probe == 2 and bool(res.done):
                return True
        except Exception:
            pass
    return False


EMBODIMENT = None
try:
    EMBODIMENT = get_robot_state().embodiment
except Exception:
    EMBODIMENT = None


def make_action(joints, grip):
    if EMBODIMENT is not None:
        try:
            return RobotAction({"primary": ArmCommand("joint_position", joints, gripper_position=grip, embodiment=EMBODIMENT)})
        except TypeError:
            pass
        try:
            return RobotAction({"primary": ArmCommand("joint_position", joints, gripper_position=grip)}, embodiment=EMBODIMENT)
        except TypeError:
            pass
    return RobotAction({"primary": ArmCommand("joint_position", joints, gripper_position=grip)})


def fast_move(pos, quat, label):
    """Execute a planned joint trajectory waypoint by waypoint through step(), with a short
    settle, instead of waiting on a joint-convergence check the redundant arm never meets
    (the native TCP controller drifts in the null space while the tool is on target)."""
    if not FAST["enabled"]:
        return False
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), quat, frame)
    try:
        pr = plan_motion(target)
    except Exception as exc:
        log("fast", label, "plan raised", exc)
        return False
    try:
        if not pr.ok:
            log("fast", label, "plan failed", str(pr.error)[:200])
            return False
        jp = pr.trajectory.joint_positions
        try:
            wps = jp.tolist()
        except Exception:
            wps = [list(w) for w in jp]
    except Exception as exc:
        log("fast", label, "no trajectory", exc)
        return False
    if not wps or len(wps) > 400:
        return False
    seq = wps + [wps[-1]] * SETTLE_STEPS
    done = 0
    for wp in seq:
        try:
            res = step(make_action([float(x) for x in wp], GRIP[0]))
        except Exception as exc:
            log("fast", label, "step raised", exc)
            FAST["failures"] += 1
            if done == 0:
                FAST["enabled"] = FAST["failures"] < 2
            return False
        ok = True
        try:
            ok = bool(res.ok)
        except Exception:
            ok = True
        if not ok:
            try:
                log("fast", label, "step not ok", str(res.error)[:200])
            except Exception:
                pass
            FAST["failures"] += 1
            if done == 0:
                FAST["enabled"] = FAST["failures"] < 2
            return False
        done += 1
        steps_used[0] += 1
        if step_ended(res):
            FAST["ended"] = True
            log("fast", label, "episode ended after", done, "steps")
            return True
    now = ee_pos()
    err = None if now is None else math.sqrt(sum((now[i] - pos[i]) ** 2 for i in range(3)))
    log("fast", label, "waypoints", len(wps), "steps", done, "err", None if err is None else round(err, 4))
    return err is not None and err <= 0.015


def fmove(pos, quat, tol, max_steps, label, free_space):
    if fast_move(pos, quat, label):
        return True
    if FAST["ended"]:
        return False
    return move(pos, quat, tol, max_steps, label, free_space)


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
    GRIP[0] = 1.0
    open_val = gripper_value()
    fmove((cx, cy, ztop + PRE_ABOVE_TOP), quat, 0.01, 200, label + " pre-grasp", True)
    move((cx, cy, gz), quat, 0.005, 120, label + " descend", False)
    closed = close_gripper()
    GRIP[0] = 0.0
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
        GRIP[0] = 1.0
        move((cx, cy, gz + 0.03), quat, 0.008, 120, label + " regrasp up", False)
        move((cx, cy, gz - 0.008), quat, 0.005, 120, label + " regrasp down", False)
        close_gripper()
        GRIP[0] = 0.0
        log(label, "after regrasp", gripper_value())
    fmove((cx, cy, gz + LIFT), quat, 0.01, 120, label + " lift", False)
    return (cx, cy, gz, quat)


def put_back(grasp, label):
    cx, cy, gz, quat = grasp
    move((cx, cy, gz + 0.006), quat, 0.006, 120, label + " lower", False)
    open_gripper()
    GRIP[0] = 1.0
    fmove((cx, cy, gz + PRE_ABOVE_TOP), quat, 0.01, 120, label + " retreat", False)


picked = []
for i in range(len(plan)):
    colour, fit = plan[i]
    if FAST["ended"]:
        break
    try:
        grasp = pick(fit, colour + str(i))
        picked.append(colour)
        if i < len(plan) - 1:
            put_back(grasp, colour + str(i))
    except Exception as exc:
        log("pick sequence failed", colour, exc)

report["picked"] = picked
report["steps_used"] = steps_used[0]
report["final_ee"] = ee_pos()

result = report
