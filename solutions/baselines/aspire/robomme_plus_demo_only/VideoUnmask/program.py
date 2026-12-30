import math

# VideoUnmask (RoboMME-Plus).  The conditioning video shows coloured cubes appearing a few at
# a time; white/grey containers then drop over them and stay still.  Two tall pillars can
# stand between the front camera and the table, so a cube may be visible only to the wrist
# camera, which sits still and low over the table during the video.
#   * cube tracks are collected from every video frame of both streams (a track must vanish
#     by the end of the video: hidden cubes do, static colour false positives do not);
#   * the low video wrist view is registered to the current (higher) wrist view with a
#     scale+translation fitted on cube -> container correspondences, so a wrist-seen cube
#     maps to the container now covering it; that container is segmented live in the wrist
#     camera and projected to the base frame;
#   * front-seen cubes are also located the v00 way (point prompt at the remembered front
#     pixel) and used as a cross-check / fallback;
#   * "all containers hiding X cubes" picks every distinct container of that colour.
# Containers are lifted in instruction order and put back down, except the last one.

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
    if len(out) >= 6000 or depth > 7 or obj is None:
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
                if i >= 6000:
                    break
        except Exception:
            pass
        return
    for i in range(min(count, 6000)):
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



def project_cam(mask, cam, frame):
    tries = [mask] + raw_masks(mask)
    for item in tries:
        try:
            pc = mask_to_point_cloud(item, cam, target_frame=frame)
        except Exception as exc:
            if project_errors[0] < 8:
                log("mask_to_point_cloud failed", cam, exc)
            project_errors[0] += 1
            continue
        pts = cloud_list(pc)
        if pts:
            return pts
    return []


def project(mask, frame):
    return project_cam(mask, CAMERA, frame)


def spread_xy(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return max(quantile(xs, 0.9) - quantile(xs, 0.1), quantile(ys, 0.9) - quantile(ys, 0.1))


def median_xy(pts):
    return (quantile([p[0] for p in pts], 0.5), quantile([p[1] for p in pts], 0.5))


def box_contains(box, u, v, margin):
    return box is not None and box[0] - margin <= u <= box[2] + margin and box[1] - margin <= v <= box[3] + margin


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


# ---------------------------------------------------------------- pixel classification
def classify(px):
    r = float(px[0])
    g = float(px[1])
    b = float(px[2])
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx < 55 or mx - mn < 45:
        return None
    if r >= mx and g < 0.45 * r and b < 0.45 * r:
        return "red"
    if g >= mx and r < 0.45 * g and b < 0.45 * g:
        return "green"
    if b >= mx and r < 0.45 * b and g < 0.45 * b:
        return "blue"
    if r > 60 and b > 60 and g < 0.6 * min(r, b):
        return "purple"
    if g > 60 and b > 60 and r < 0.6 * min(g, b):
        return "cyan"
    if r > 120 and g > 0.8 * r and b < 0.4 * r:
        return "yellow"
    return None


def color_blobs(rows, stride, min_cells):
    h = len(rows)
    w = len(rows[0])
    cells = {}
    for v in range(0, h, stride):
        row = rows[v]
        for u in range(0, w, stride):
            c = classify(row[u])
            if c is not None:
                cells[(u, v)] = c
    blobs = []
    seen = set()
    for key in list(cells.keys()):
        if key in seen:
            continue
        col = cells[key]
        stack = [key]
        seen.add(key)
        members = []
        while stack:
            cur = stack.pop()
            members.append(cur)
            for du in (-stride, 0, stride):
                for dv in (-stride, 0, stride):
                    nb = (cur[0] + du, cur[1] + dv)
                    if nb in cells and nb not in seen and cells[nb] == col:
                        seen.add(nb)
                        stack.append(nb)
        if len(members) >= min_cells:
            n = len(members)
            blobs.append({
                "color": col,
                "u": sum(m[0] for m in members) / n,
                "v": sum(m[1] for m in members) / n,
                "n": n * stride * stride,
            })
    return blobs


def build_tracks(sampled, stride, min_cells, join_px, label):
    """sampled: list of (t, rows) in time order, t in [0, 1]."""
    tracks = []
    for t, rows in sampled:
        for b in color_blobs(rows, stride, min_cells):
            best = None
            for tr in tracks:
                if tr["color"] != b["color"]:
                    continue
                d = dist2((tr["u"], tr["v"]), (b["u"], b["v"]))
                if d <= join_px and (best is None or d < best[0]):
                    best = (d, tr)
            if best is None:
                tracks.append({"color": b["color"], "u": b["u"], "v": b["v"], "n": b["n"], "first": t, "last": t, "hits": 1, "cam": label})
            else:
                tr = best[1]
                tr["last"] = t
                tr["hits"] += 1
                if b["n"] > tr["n"]:
                    tr["u"] = b["u"]
                    tr["v"] = b["v"]
                    tr["n"] = b["n"]
    return tracks


def valid_tracks(tracks, final_t, sparse, min_px):
    out = []
    for tr in tracks:
        if tr["last"] >= final_t - 1e-9:
            continue  # still visible at the end: not a hidden cube (or a static false positive)
        if tr["n"] < min_px:
            continue
        if tr["hits"] < 2 and not sparse:
            continue
        out.append(tr)
    return out


def sample_stream(frames, max_count, cur_w, cur_h):
    """frames: list of (path, obj, layout). Returns list of (t, rows) incl. the last frame."""
    n = len(frames)
    if n == 0:
        return []
    stride = max(1, int(math.ceil(n / float(max_count))))
    idxs = list(range(0, n, stride))
    for extra in (n - 2, n - 1):
        if extra >= 0 and extra not in idxs:
            idxs.append(extra)
    idxs = sorted(idxs)
    out = []
    for i in idxs:
        rows = to_rows(frames[i][1], frames[i][2])
        if rows is None:
            continue
        out.append((i / float(max(1, n - 1)), rows))
    return out


# ---------------------------------------------------------------- container blobs in a top-down wrist image
def is_container_px(px):
    r = float(px[0])
    g = float(px[1])
    b = float(px[2])
    mx = max(r, g, b)
    mn = min(r, g, b)
    return mx > 75 and (mx - mn) < 0.3 * mx


def container_blobs(rows):
    h = len(rows)
    w = len(rows[0])
    mask = set()
    for v in range(h):
        row = rows[v]
        for u in range(w):
            if is_container_px(row[u]):
                mask.add((u, v))
    blobs = []
    seen = set()
    for key in list(mask):
        if key in seen:
            continue
        stack = [key]
        seen.add(key)
        members = []
        border = False
        while stack:
            cur = stack.pop()
            members.append(cur)
            if cur[0] <= 1 or cur[1] <= 1 or cur[0] >= w - 2 or cur[1] >= h - 2:
                border = True
            for nb in ((cur[0] + 1, cur[1]), (cur[0] - 1, cur[1]), (cur[0], cur[1] + 1), (cur[0], cur[1] - 1)):
                if nb in mask and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        if len(members) < 20 or border:
            continue
        n = len(members)
        blobs.append({"u": sum(m[0] for m in members) / n, "v": sum(m[1] for m in members) / n, "n": n, "pix": members})
    if not blobs:
        return [], mask
    med = quantile([b["n"] for b in blobs], 0.5)
    keep = [b for b in blobs if 0.3 * med <= b["n"] <= 3.0 * med]
    return keep, mask


# ---------------------------------------------------------------- low-wrist -> current-wrist registration
def eval_hyp(a, tu, tv, lpts, hpts, rad):
    used = set()
    score = 0
    cost = 0.0
    pairs = []
    for k in range(len(lpts)):
        mu = a * lpts[k][0] + tu
        mv = a * lpts[k][1] + tv
        best = None
        for m in range(len(hpts)):
            d = math.sqrt((mu - hpts[m][0]) ** 2 + (mv - hpts[m][1]) ** 2)
            if best is None or d < best[0]:
                best = (d, m)
        if best is not None and best[0] < rad and best[1] not in used:
            used.add(best[1])
            score += 1
            cost += best[0]
            pairs.append((k, best[1]))
        else:
            cost += rad
    return score, cost, pairs


def refine(lpts, hpts, pairs):
    if len(pairs) < 2:
        return None
    lu = sum(lpts[k][0] for k, m in pairs) / len(pairs)
    lv = sum(lpts[k][1] for k, m in pairs) / len(pairs)
    hu = sum(hpts[m][0] for k, m in pairs) / len(pairs)
    hv = sum(hpts[m][1] for k, m in pairs) / len(pairs)
    num = 0.0
    den = 0.0
    for k, m in pairs:
        num += (lpts[k][0] - lu) * (hpts[m][0] - hu) + (lpts[k][1] - lv) * (hpts[m][1] - hv)
        den += (lpts[k][0] - lu) ** 2 + (lpts[k][1] - lv) ** 2
    if den <= 1e-6:
        return None
    a = num / den
    if a <= 0:
        return None
    return (a, hu - a * lu, hv - a * lv)


def overlap_score(a, tu, tv, lsamples, hmask, w, h):
    hit = 0
    tot = 0
    for u, v, cls in lsamples:
        mu = int(round(a * u + tu))
        mv = int(round(a * v + tv))
        if mu < 0 or mv < 0 or mu >= w or mv >= h:
            continue
        tot += 1
        inside = (mu, mv) in hmask
        if inside == cls:
            hit += 1
    if tot < 20:
        return 0.0
    return hit / float(tot)


def register(lpts, hpts, rad, lsamples, hmask, w, h):
    hyps = []
    nl = len(lpts)
    nh = len(hpts)
    for i in range(nl):
        for j in range(nl):
            if i == j:
                continue
            dlu = lpts[j][0] - lpts[i][0]
            dlv = lpts[j][1] - lpts[i][1]
            dl = math.sqrt(dlu * dlu + dlv * dlv)
            if dl < 12:
                continue
            angl = math.atan2(dlv, dlu)
            for p in range(nh):
                for q in range(nh):
                    if p == q:
                        continue
                    dhu = hpts[q][0] - hpts[p][0]
                    dhv = hpts[q][1] - hpts[p][1]
                    dh = math.sqrt(dhu * dhu + dhv * dhv)
                    if dh < 4:
                        continue
                    if abs(wrap(math.atan2(dhv, dhu) - angl)) > 0.22:
                        continue
                    a = dh / dl
                    tu = hpts[p][0] - a * lpts[i][0]
                    tv = hpts[p][1] - a * lpts[i][1]
                    score, cost, pairs = eval_hyp(a, tu, tv, lpts, hpts, rad)
                    hyps.append((score, -cost, a, tu, tv, pairs))
    if not hyps:
        return None
    hyps = sorted(hyps, reverse=True)
    # refine the best few, then rank by (inliers, mask agreement)
    ranked = []
    seen_keys = []
    for hyp in hyps[:60]:
        score, negcost, a, tu, tv, pairs = hyp
        ref = refine(lpts, hpts, pairs)
        if ref is not None:
            a, tu, tv = ref
            score, cost, pairs = eval_hyp(a, tu, tv, lpts, hpts, rad)
            negcost = -cost
        key = (round(a, 2), round(tu / 3.0), round(tv / 3.0))
        if key in seen_keys:
            continue
        seen_keys.append(key)
        ov = overlap_score(a, tu, tv, lsamples, hmask, w, h)
        ranked.append((score + 2.0 * ov, score, ov, negcost, a, tu, tv, pairs))
        if len(ranked) >= 25:
            break
    ranked = sorted(ranked, reverse=True)
    best = ranked[0]
    second = ranked[1] if len(ranked) > 1 else None
    return {"a": best[4], "tu": best[5], "tv": best[6], "score": best[1], "overlap": best[2], "cost": -best[3],
            "pairs": best[7], "n_l": nl, "n_h": nh,
            "second": None if second is None else (round(second[0], 3), second[1], round(second[2], 3), round(second[4], 3), round(second[5], 1), round(second[6], 1))}


# ---------------------------------------------------------------- main program
context = get_task_context()
language = str(context.language)
report["task"] = language
log("language:", language)
low = language.lower()

# instruction -> ordered (colour, mode) segments; mode "all" for "all containers hiding X cubes"
segments = []
positions = []
for name in COLOR_WORDS:
    start = 0
    while True:
        idx = low.find(name, start)
        if idx < 0:
            break
        start = idx + len(name)
        before_ch = low[idx - 1: idx] if idx > 0 else " "
        after_ch = low[idx + len(name): idx + len(name) + 1]
        if before_ch.isalpha() or after_ch.isalpha():
            continue
        positions.append((idx, name))
positions = sorted(positions)
for k in range(len(positions)):
    idx, name = positions[k]
    after = low[idx + len(name): idx + len(name) + 8]
    prev_end = 0
    if k > 0:
        prev_end = positions[k - 1][0] + len(positions[k - 1][1])
    before = low[prev_end: idx]
    mode = "one"
    if after.strip().startswith("cubes") or "all " in before or "every " in before:
        mode = "all"
    colour = name
    if colour == "magenta":
        colour = "purple"
    segments.append((colour, mode))
if not segments:
    segments = [("red", "one")]
report["segments"] = segments
log("instruction segments:", segments)
target_set = []
for c, m in segments:
    if c not in target_set:
        target_set.append(c)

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

WRIST = "wrist"
try:
    meta = cam_robomme.get_controller_metadata()
    log("controller metadata:", str(meta)[:700])
    try:
        cams = list(meta["cameras"])
        for cname in cams:
            cn = str(cname)
            if len(cn) > 40 or "{" in cn or " " in cn:
                continue
            if "wrist" in cn.lower() or "hand" in cn.lower():
                WRIST = cn
            if "front" in cn.lower():
                CAMERA = cn
    except Exception:
        pass
except Exception as exc:
    log("controller metadata failed", exc)
try:
    log("task metadata:", str(cam_robomme.get_task_metadata())[:500])
except Exception as exc:
    log("task metadata failed", exc)
log("cameras used: front", CAMERA, "wrist", WRIST)


def current_image(cam, want):
    try:
        obs = get_observation([cam])
    except Exception as exc:
        log("get_observation failed", cam, exc)
        return None
    found = []
    collect_images(obs, "obs", 0, found)
    log("observation images for", cam, [(p, shape_of(o), l) for p, o, l in found][:6])
    pick_img = None
    for p, o, l in found:
        if path_kind(p) == want:
            pick_img = (o, l)
            break
    if pick_img is None:
        for p, o, l in found:
            if path_kind(p) == "unknown":
                pick_img = (o, l)
                break
    if pick_img is None:
        return None
    return to_rows(pick_img[0], pick_img[1])


current_rows = None
try:
    current_rows = current_image(CAMERA, "front")
except Exception as exc:
    log("front image read failed", exc)
wrist_rows = None
try:
    wrist_rows = current_image(WRIST, "wrist")
except Exception as exc:
    log("wrist image read failed", exc)
cur_h = 256
cur_w = 256
if current_rows is not None:
    cur_h = len(current_rows)
    cur_w = len(current_rows[0])
log("current front size", cur_w, cur_h, "wrist available", wrist_rows is not None)

# ---------------------------------------------------------------- conditioning video
front_frames = []
wrist_frames = []
try:
    video = cam_robomme.get_conditioning_video()
    try:
        log("video summary:", str(video)[:300])
    except Exception:
        pass
    try:
        keys = list(video.keys())
        log("video keys:", keys[:20])
    except Exception:
        pass
    frames = []
    collect_images(video, "video", 0, frames)
    log("video image count", len(frames), "first paths", [(p, shape_of(o), l) for p, o, l in frames[:4]], "last", [p for p, o, l in frames[-2:]])
    front_frames = [(p, o, l) for p, o, l in frames if path_kind(p) == "front"]
    wrist_frames = [(p, o, l) for p, o, l in frames if path_kind(p) == "wrist"]
    if not front_frames:
        unknown = [(p, o, l) for p, o, l in frames if path_kind(p) == "unknown"]
        if not unknown:
            unknown = [(p, o, l) for p, o, l in frames if path_kind(p) != "skip"]
        front_frames = unknown
        if current_rows is not None and len(unknown) > 1:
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
                    period = None
                    if len(keep_idx) >= 2:
                        period = keep_idx[1] - keep_idx[0]
                    if period is not None and period > 1:
                        front_frames = [unknown[idx] for idx in range(keep_idx[0], len(unknown), period)]
                        if period == 2 and not wrist_frames:
                            wrist_frames = [unknown[idx] for idx in range(1 - keep_idx[0] % 2, len(unknown), 2)]
                    else:
                        front_frames = [unknown[idx] for idx in keep_idx]
                log("unlabelled stream scores", scored[:8], "kept", len(front_frames), "other", len(wrist_frames))
    log("front frames", len(front_frames), "wrist frames", len(wrist_frames))
except Exception as exc:
    log("conditioning video failed", exc)

# drop wrist frames that show the current (execution) wrist view: they are not the low video pose
wrist_low = []
if wrist_frames:
    for item in wrist_frames:
        wrist_low.append(item)
    if wrist_rows is None and len(wrist_frames) >= 2:
        # the video ends with the first execution observation: use it as the current wrist view
        wrist_rows = to_rows(wrist_frames[-1][1], wrist_frames[-1][2])
        wrist_low = wrist_frames[:-1]
        log("current wrist image taken from the last video frame")
    elif wrist_rows is not None:
        trimmed = []
        tail_start = max(0, len(wrist_frames) - 4)
        for idx in range(len(wrist_frames)):
            if idx >= tail_start:
                rows = to_rows(wrist_frames[idx][1], wrist_frames[idx][2])
                d = None if rows is None else grid_diff(rows, wrist_rows)
                log("wrist frame", idx, "diff to current wrist", None if d is None else round(d, 1))
                if d is not None and d < 6.0:
                    continue
            trimmed.append(wrist_frames[idx])
        wrist_low = trimmed

front_tracks = []
wrist_tracks = []
try:
    fs = sample_stream(front_frames, 80, cur_w, cur_h)
    if fs:
        vh = len(fs[0][1])
        vw = len(fs[0][1][0])
        raw = build_tracks(fs, 2, 3, 6.0, "front")
        sparse = len(fs) < 20
        front_tracks = valid_tracks(raw, fs[-1][0], sparse, 12)
        for tr in front_tracks:
            tr["u"] = tr["u"] * cur_w / vw
            tr["v"] = tr["v"] * cur_h / vh
        log("front raw tracks", len(raw), "valid", [(t["color"], round(t["u"]), round(t["v"]), t["n"], round(t["first"], 3), round(t["last"], 3), t["hits"]) for t in front_tracks])
except Exception as exc:
    log("front tracking failed", exc)
wl_rows_last = None
try:
    ws = sample_stream(wrist_low, 70, cur_w, cur_h)
    if ws:
        raw = build_tracks(ws, 3, 5, 12.0, "wrist")
        sparse = len(ws) < 20
        wrist_tracks = valid_tracks(raw, ws[-1][0], sparse, 60)
        wl_rows_last = ws[-1][1]
        log("wrist raw tracks", len(raw), "valid", [(t["color"], round(t["u"]), round(t["v"]), t["n"], round(t["first"], 3), round(t["last"], 3), t["hits"]) for t in wrist_tracks])
except Exception as exc:
    log("wrist tracking failed", exc)
report["front_tracks"] = [(t["color"], round(t["u"], 1), round(t["v"], 1), round(t["first"], 3)) for t in front_tracks]
report["wrist_tracks"] = [(t["color"], round(t["u"], 1), round(t["v"], 1), round(t["first"], 3)) for t in wrist_tracks]

# ---------------------------------------------------------------- registration of the low wrist view
reg = None
hblobs = []
try:
    if wrist_rows is not None and len(wrist_tracks) >= 2:
        hblobs, hmask = container_blobs(wrist_rows)
        log("current wrist container blobs", len(hblobs), [(round(b["u"]), round(b["v"]), b["n"]) for b in hblobs][:20])
        if len(hblobs) >= 2:
            med_n = quantile([b["n"] for b in hblobs], 0.5)
            rad = max(4.0, 0.55 * math.sqrt(med_n))
            lsamples = []
            if wl_rows_last is not None:
                lh = len(wl_rows_last)
                lw = len(wl_rows_last[0])
                for v in range(2, lh, 6):
                    for u in range(2, lw, 6):
                        lsamples.append((u, v, is_container_px(wl_rows_last[v][u])))
            lpts = [(t["u"], t["v"]) for t in wrist_tracks]
            hpts = [(b["u"], b["v"]) for b in hblobs]
            reg = register(lpts, hpts, rad, lsamples, hmask, len(wrist_rows[0]), len(wrist_rows))
            log("registration", None if reg is None else dict((k, reg[k]) for k in reg if k != "pairs"), "rad", round(rad, 1))
            if reg is not None and reg["score"] < 2:
                log("registration too weak; wrist route disabled")
                reg = None
except Exception as exc:
    log("registration failed", exc)
    reg = None
report["registration"] = None if reg is None else {"a": reg["a"], "tu": reg["tu"], "tv": reg["tv"], "score": reg["score"], "overlap": reg["overlap"], "n_l": reg["n_l"], "n_h": reg["n_h"]}

# ---------------------------------------------------------------- front text candidates (as v00)
text_cands = []
for prompt in ("white box", "white container", "box"):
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
        zs = [p[2] for p in pts]
        mxy = median_xy(pts)
        duplicate = False
        for other in text_cands:
            if dist2(mxy, median_xy(other["points"])) < 0.02:
                duplicate = True
                break
        if duplicate:
            continue
        cand["points"] = pts
        cand["prompt"] = prompt
        text_cands.append(cand)
    if len(text_cands) >= 10:
        break
log("usable text candidates", len(text_cands))

all_points = []
for cand in text_cands:
    all_points.extend(cand["points"])


def fit_container(center_xy, half, pool):
    pool = [p for p in pool if abs(p[0] - center_xy[0]) <= half and abs(p[1] - center_xy[1]) <= half]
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


def tall_points(pts):
    """A pillar/occluder mask spans far more height than a container."""
    zs = [p[2] for p in pts]
    return quantile(zs, 0.95) - quantile(zs, 0.05) > 0.12


def locate_front(u, v, label):
    approx = None
    extra = []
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
        log("front segment_points", label, (pu, pv), "->", [(c["box"], round(c["score"], 3)) for c in cands][:4])
        for cand in cands[:3]:
            pts = project(cand["mask"], frame)
            if len(pts) < 10:
                continue
            sp = spread_xy(pts)
            log("   point cand spread", round(sp, 3), "n", len(pts), "tall", tall_points(pts))
            if sp <= 0.09 and not tall_points(pts):
                if approx is not None:
                    if dist2(median_xy(pts), approx) > 0.05:
                        continue
                extra.extend(pts)
                if approx is None:
                    approx = median_xy(pts)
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
    log("front approx from point prompt", approx, "from text box", text_xy)
    if approx is None:
        approx = text_xy
    elif text_xy is not None:
        if dist2(approx, text_xy) > 0.06:
            log("point prompt and text box disagree - trusting text box")
            approx = text_xy
            extra = []
    if approx is None:
        return None
    fit = fit_container(approx, 0.055, all_points + extra)
    if fit_degenerate(fit):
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
                    continue
                for cand in cands[:2]:
                    pts = project(cand["mask"], frame)
                    if len(pts) < 10 or spread_xy(pts) > 0.09 or tall_points(pts):
                        continue
                    if dist2(median_xy(pts), approx) > 0.05:
                        continue
                    extra.extend(pts)
        fit = fit_container(approx, 0.055, all_points + extra)
    if fit is None:
        return None
    fit2 = fit_container(fit["center"], 0.04, all_points + extra)
    if fit2 is not None and fit2["n_top"] >= 6 and not fit_degenerate(fit2):
        fit = fit2
    fit["route"] = "front"
    log("front container fit", label, fit)
    return fit


wrist_text = [False, []]


def locate_wrist(track, label):
    if reg is None or wrist_rows is None or not hblobs:
        return None
    mu = reg["a"] * track["u"] + reg["tu"]
    mv = reg["a"] * track["v"] + reg["tv"]
    best = None
    for b in hblobs:
        d = math.sqrt((b["u"] - mu) ** 2 + (b["v"] - mv) ** 2)
        if best is None or d < best[0]:
            best = (d, b)
    med_n = quantile([b["n"] for b in hblobs], 0.5)
    limit = 1.2 * math.sqrt(med_n)
    log("wrist map", label, "low px", (round(track["u"]), round(track["v"])), "-> current px", (round(mu, 1), round(mv, 1)), "nearest blob", None if best is None else (round(best[1]["u"]), round(best[1]["v"]), round(best[0], 1)), "limit", round(limit, 1))
    if best is None or best[0] > limit:
        return None
    blob = best[1]
    pts_all = []
    approx = None
    for pu, pv in ((blob["u"], blob["v"]), (mu, mv)):
        try:
            segset = segment_points(WRIST, [[int(round(pu)), int(round(pv))]])
        except Exception as exc:
            log("wrist segment_points failed", exc)
            continue
        cands = seg_candidates(segset)
        log("wrist segment_points", label, (round(pu), round(pv)), "->", [(c["box"], round(c["score"], 3)) for c in cands][:3])
        for cand in cands[:3]:
            pts = project_cam(cand["mask"], WRIST, frame)
            if len(pts) < 10:
                continue
            sp = spread_xy(pts)
            log("   wrist cand spread", round(sp, 3), "n", len(pts), "tall", tall_points(pts))
            if sp > 0.09 or tall_points(pts):
                continue
            mxy = median_xy(pts)
            if approx is not None and dist2(mxy, approx) > 0.04:
                continue
            if approx is None:
                approx = mxy
            pts_all.extend(pts)
        if approx is not None:
            break
    if approx is None:
        # text candidates in the wrist view whose box holds the blob centre
        if not wrist_text[0]:
            wrist_text[0] = True
            for prompt in ("white box", "box"):
                try:
                    wrist_text[1].extend(seg_candidates(segment_text(WRIST, prompt)))
                except Exception as exc:
                    log("wrist segment_text failed", prompt, exc)
            log("wrist text candidates", len(wrist_text[1]))
        boxed = []
        for cand in wrist_text[1]:
            box = cand["box"]
            if box_contains(box, blob["u"], blob["v"], 1.0):
                boxed.append(((box[2] - box[0]) * (box[3] - box[1]), len(boxed), cand))
        for area, k, cand in sorted(boxed)[:3]:
            pts = project_cam(cand["mask"], WRIST, frame)
            if len(pts) >= 10 and spread_xy(pts) <= 0.09 and not tall_points(pts):
                approx = median_xy(pts)
                pts_all.extend(pts)
                log("wrist text fallback used", label, cand["box"])
                break
    if approx is None:
        # project the blob's own pixel mask
        h = len(wrist_rows)
        w = len(wrist_rows[0])
        grid = [[False] * w for r in range(h)]
        for (pu, pv) in blob["pix"]:
            grid[pv][pu] = True
        pts = []
        try:
            pts = cloud_list(mask_to_point_cloud(grid, WRIST, target_frame=frame))
        except Exception as exc:
            log("raw blob projection failed", exc)
        log("wrist raw blob projection", label, len(pts))
        if len(pts) >= 10 and spread_xy(pts) <= 0.09:
            approx = median_xy(pts)
            pts_all.extend(pts)
    if approx is None:
        return None
    fit = fit_container(approx, 0.05, pts_all)
    if fit is None:
        return None
    fit2 = fit_container(fit["center"], 0.04, pts_all)
    if fit2 is not None and fit2["n_top"] >= 6 and not fit_degenerate(fit2):
        fit = fit2
    fit["route"] = "wrist"
    fit["blob"] = (round(blob["u"]), round(blob["v"]))
    log("wrist container fit", label, fit)
    return fit


# ---------------------------------------------------------------- cube candidates from both views
cands_all = []
for tr in wrist_tracks:
    if tr["color"] in target_set:
        cands_all.append({"color": tr["color"], "first": tr["first"], "last": tr["last"], "w": tr, "f": None})
for tr in front_tracks:
    if tr["color"] not in target_set:
        continue
    match = None
    for c in cands_all:
        if c["color"] != tr["color"] or c["f"] is not None or c["w"] is None:
            continue
        if tr["first"] <= c["last"] + 0.03 and c["first"] <= tr["last"] + 0.03:
            gap = abs(tr["first"] - c["first"])
            if match is None or gap < match[0]:
                match = (gap, c)
    if match is not None:
        match[1]["f"] = tr
    else:
        cands_all.append({"color": tr["color"], "first": tr["first"], "last": tr["last"], "w": None, "f": tr})

agree = 0
disagree = 0
for k in range(len(cands_all)):
    c = cands_all[k]
    label = c["color"] + "#" + str(k)
    fw = None
    ff = None
    try:
        if c["w"] is not None:
            fw = locate_wrist(c["w"], label)
    except Exception as exc:
        log("wrist locate failed", label, exc)
    try:
        if c["f"] is not None:
            ff = locate_front(c["f"]["u"], c["f"]["v"], label)
    except Exception as exc:
        log("front locate failed", label, exc)
    c["fw"] = fw
    c["ff"] = ff
    if fw is not None and ff is not None:
        d = dist2(fw["center"], ff["center"])
        log("cross-check", label, "wrist vs front", round(d, 3))
        if d < 0.035:
            agree += 1
        else:
            disagree += 1
log("cross-check agree", agree, "disagree", disagree)
report["cross_check"] = (agree, disagree)
wrist_trusted = reg is not None and agree >= 1 and agree > disagree and reg["score"] >= 3
extra_cands = []
for c in cands_all:
    fit = None
    if c["fw"] is not None and c["ff"] is not None:
        if dist2(c["fw"]["center"], c["ff"]["center"]) < 0.035:
            fit = c["fw"]
        else:
            fit = c["ff"]
            if wrist_trusted and dist2(c["fw"]["center"], c["ff"]["center"]) > 0.05:
                # two same-colour cubes in one window, each seen by one camera only
                extra_cands.append({"color": c["color"], "first": c["first"] + 1e-4, "last": c["last"], "w": c["w"], "f": None, "fw": c["fw"], "ff": None, "fit": c["fw"]})
                log("keeping wrist and front locations as separate", c["color"], "instances")
    elif c["fw"] is not None:
        fit = c["fw"]
    elif c["ff"] is not None:
        fit = c["ff"]
    c["fit"] = fit

cands_all = cands_all + extra_cands

# merge candidates that ended on the same container
instances = []
for c in cands_all:
    if c["fit"] is None:
        continue
    dup = None
    for inst in instances:
        if inst["color"] == c["color"] and dist2(inst["fit"]["center"], c["fit"]["center"]) < 0.03:
            dup = inst
    if dup is not None:
        if c["first"] < dup["first"]:
            dup["first"] = c["first"]
        continue
    instances.append({"color": c["color"], "first": c["first"], "fit": c["fit"], "both": c["w"] is not None and c["f"] is not None})
log("instances", [(i["color"], round(i["first"], 3), i["fit"]["route"], (round(i["fit"]["center"][0], 3), round(i["fit"]["center"][1], 3))) for i in instances])

plans = []
used = []
for colour, mode in segments:
    pool = [inst for inst in instances if inst["color"] == colour and inst not in used]
    order = sorted([(inst["first"], k) for k, inst in enumerate(pool)])
    pool = [pool[k] for f, k in order]
    if not pool:
        plans.append((colour, None))
        continue
    if mode == "one":
        plans.append((colour, pool[0]["fit"]))
        used.append(pool[0])
    else:
        for inst in pool:
            plans.append((colour, inst["fit"]))
            used.append(inst)

# fall back: any container not already chosen, so a missing detection still attempts the task
for i in range(len(plans)):
    if plans[i][1] is None and text_cands:
        taken = [p[1]["center"] for p in plans if p[1] is not None]
        for cand in text_cands:
            c = median_xy(cand["points"])
            if all(dist2(c, q) > 0.06 for q in taken):
                fit = fit_container(c, 0.05, all_points)
                if fit is not None:
                    fit["route"] = "fallback"
                    log("FALLBACK container for", plans[i][0], fit)
                    plans[i] = (plans[i][0], fit)
                    break
plans = [p for p in plans if p[1] is not None]
report["plans"] = [(c, {"center": f["center"], "ztop": f["ztop"], "yaw": f["yaw"], "route": f["route"]}) for c, f in plans]
log("plans", report["plans"])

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
LIFT = 0.11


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
    move((cx, cy, gz + 0.07), quat, 0.01, 100, label + " retreat", False)



picked = []
for i in range(len(plans)):
    color, fit = plans[i]
    try:
        grasp = pick(fit, color + "#" + str(i))
        picked.append(color)
        if i < len(plans) - 1:
            put_back(grasp, color + "#" + str(i))
    except Exception as exc:
        log("pick sequence failed", color, exc)
    log("steps used so far", steps_used[0])

report["picked"] = picked
report["steps_used"] = steps_used[0]
report["final_ee"] = ee_pos()
result = report
