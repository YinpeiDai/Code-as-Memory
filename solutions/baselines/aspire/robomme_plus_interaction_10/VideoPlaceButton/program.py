import math

# Pure-python video analysis helpers (no imports except math). Pasted into the program.
# Frames are nested lists rows[y][x] = [r, g, b].

def is_purple(p):
    r = p[0]
    g = p[1]
    b = p[2]
    return b > 150 and r > 120 and g < r - 30 and g < b - 30


def is_white(p):
    return p[0] > 200 and p[1] > 200 and p[2] > 200


def cube_color_test(color):
    if color == "red":
        def test(p):
            return p[0] > 90 and p[1] * 2.5 < p[0] and p[2] * 2.5 < p[0]
    elif color == "green":
        def test(p):
            return p[1] > 90 and p[0] * 2.0 < p[1] and p[2] * 2.0 < p[1]
    elif color == "blue":
        def test(p):
            return p[2] > 90 and p[0] * 2.5 < p[2] and p[1] * 2.5 < p[2]
    elif color == "yellow":
        def test(p):
            return p[0] > 120 and p[1] > 120 and p[2] * 2.5 < min(p[0], p[1])
    else:
        def test(p):
            return False
    return test


def components(mask_pts):
    # mask_pts: set of (x, y). 4-connected components -> list of (cx, cy, n, pts)
    remaining = set(mask_pts)
    out = []
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        pts = [seed]
        while stack:
            x, y = stack.pop()
            for q in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if q in remaining:
                    remaining.remove(q)
                    stack.append(q)
                    pts.append(q)
        sx = 0.0
        sy = 0.0
        for q in pts:
            sx += q[0]
            sy += q[1]
        out.append((sx / len(pts), sy / len(pts), len(pts), pts))
    return out


def find_discs(frame, y0=0, sc=1.0):
    # Target discs = groups of concentric purple components (outer ring, mid ring, dot).
    h = len(frame)
    w = len(frame[0])
    pts = set()
    for y in range(y0, h):
        row = frame[y]
        for x in range(w):
            p = row[x]
            if p[2] > 150 and p[0] > 120 and p[1] < p[0] - 30 and p[1] < p[2] - 30:
                pts.add((x, y))
    comps = [c for c in components(pts) if c[2] >= 3]
    n = len(comps)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            dx = comps[i][0] - comps[j][0]
            dy = comps[i][1] - comps[j][1]
            if dx * dx + dy * dy < (2.5 * sc) ** 2:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    discs = []
    for members in groups.values():
        total = sum(comps[i][2] for i in members)
        if len(members) >= 2 and total >= 20 * sc * sc:
            # center: mean of member centroids (dot + rings are concentric)
            cx = sum(comps[i][0] for i in members) / len(members)
            cy = sum(comps[i][1] for i in members) / len(members)
            big = max(comps[i][2] for i in members)
            discs.append([cx, cy, total, big, len(members)])
    # Fallback: big single components far from any disc (inner parts hidden)
    for members in groups.values():
        if len(members) == 1:
            c = comps[members[0]]
            if c[2] >= 60 * sc * sc:
                far = True
                for d in discs:
                    if (d[0] - c[0]) ** 2 + (d[1] - c[1]) ** 2 < (12 * sc) ** 2:
                        far = False
                if far:
                    discs.append([c[0], c[1], c[2], c[2], 1])
    discs.sort()
    return discs


def cube_centroid(frame, test, stride=2, box=None):
    h = len(frame)
    w = len(frame[0])
    x0, y0, x1, y1 = 0, 0, w, h
    if box is not None:
        x0 = max(0, int(box[0]))
        y0 = max(0, int(box[1]))
        x1 = min(w, int(box[2]))
        y1 = min(h, int(box[3]))
    sx = 0.0
    sy = 0.0
    n = 0
    for y in range(y0, y1, stride):
        row = frame[y]
        for x in range(x0, x1, stride):
            if test(row[x]):
                sx += x
                sy += y
                n += 1
    if n == 0:
        return None
    return (sx / n, sy / n, n)


def cube_components(frame, test):
    h = len(frame)
    w = len(frame[0])
    pts = set()
    for y in range(h):
        row = frame[y]
        for x in range(w):
            if test(row[x]):
                pts.add((x, y))
    comps = components(pts)
    keyed = [(-c[2], k) for k, c in enumerate(comps)]
    keyed.sort()
    comps = [comps[k] for (negsize, k) in keyed]
    return comps


def slot_pixels(frame, cx, cy, r):
    out = []
    ri = int(r) + 1
    h = len(frame)
    w = len(frame[0])
    for y in range(int(cy) - ri, int(cy) + ri + 1):
        if y < 0 or y >= h:
            continue
        for x in range(int(cx) - ri, int(cx) + ri + 1):
            if x < 0 or x >= w:
                continue
            if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                out.append((x, y))
    return out


def pix_class(p):
    if p[2] > 150 and p[0] > 120 and p[1] < p[0] - 30 and p[1] < p[2] - 30:
        return 1
    if p[0] > 200 and p[1] > 200 and p[2] > 200:
        return 2
    return 0


def analyze_video(nframes, full, sub, crop, color):
    """full(i) -> nested list frame; sub(i) -> 2x-subsampled nested list; crop(i,x0,y0,x1,y1) -> nested list."""
    info = {}
    n = nframes
    last = full(n - 1)
    h = len(last)
    w = len(last[0])
    info["hw"] = [h, w]
    sc = w / 256.0
    rate = min(1.0, n / 750.0)
    info["rate"] = round(rate, 3)
    discs = find_discs(last, 0, sc)
    info["slots"] = [[round(d[0], 1), round(d[1], 1), d[2]] for d in discs]
    if len(discs) == 0:
        info["error"] = "no discs"
        return info
    slots = [(d[0], d[1]) for d in discs]
    min_sep = 1e9
    for i in range(len(slots)):
        for j in range(i + 1, len(slots)):
            dd = ((slots[i][0] - slots[j][0]) ** 2 + (slots[i][1] - slots[j][1]) ** 2) ** 0.5
            min_sep = min(min_sep, dd)
    test = cube_color_test(color)
    comps = cube_components(last, test)
    if comps:
        info["cube_last"] = [round(comps[0][0], 1), round(comps[0][1], 1), comps[0][2]]
    # --- cube trajectory on 2x-subsampled frames ---
    fstep = 2
    if n > 1200:
        fstep = 3
    if rate < 0.55:
        fstep = 1
    traj = []
    for i in range(0, n, fstep):
        fr = sub(i)
        c = cube_centroid(fr, test, 1)
        if c is not None:
            c = (c[0] * 2.0, c[1] * 2.0, c[2])
        traj.append((i, c))
    ref_n = 0
    for i, c in traj[:5]:
        if c is not None:
            ref_n = max(ref_n, c[2])
    if comps:
        ref_n = max(ref_n, comps[0][2] / 4.0)
    visit_r = min(10.0 * sc, 0.45 * min_sep) if min_sep < 1e8 else 10.0 * sc
    runs = []
    prev = None
    for i, c in traj:
        ok = c is not None and c[2] >= 0.5 * ref_n
        k = -1
        if ok and prev is not None:
            moved = ((c[0] - prev[0]) ** 2 + (c[1] - prev[1]) ** 2) ** 0.5
            if moved < 1.0 * sc:
                best = -1
                bd = 1e9
                for si in range(len(slots)):
                    dd = ((c[0] - slots[si][0]) ** 2 + (c[1] + 2.0 * sc - slots[si][1]) ** 2) ** 0.5
                    if dd < bd:
                        bd = dd
                        best = si
                if bd < visit_r:
                    k = best
        if ok:
            prev = c
        if k >= 0:
            if runs and runs[-1][0] == k and i - runs[-1][2] <= max(3, int(30 * rate)):
                runs[-1][2] = i
                runs[-1][3] += 1
            else:
                runs.append([k, i, i, 1])
    min_run = max(2, int(4 * rate * 2.0 / fstep + 0.5))
    runs = [r for r in runs if r[3] >= min_run]
    visits = []
    for r in runs:
        if visits and visits[-1][0] == r[0]:
            visits[-1][2] = r[2]
            visits[-1][3] += r[3]
        else:
            visits.append(list(r))
    info["visits"] = visits
    park = None
    if comps:
        px = comps[0][0]
        py = comps[0][1]
        for idx in range(len(traj) - 1, -1, -1):
            i, c = traj[idx]
            if c is None or ((c[0] - px) ** 2 + (c[1] - py) ** 2) ** 0.5 > 3.0 * sc:
                park = i + fstep
                break
        if park is None:
            park = 0
    info["park"] = park
    t0 = 0
    if visits:
        t0 = visits[-1][2]
    if park is not None:
        t0 = max(t0, park)
    t0 = min(n - 1, t0 + int(30 * rate))
    info["swap_t0"] = t0
    r_score = max(3.0 * sc, min(6.0 * sc, 0.3 * min_sep)) if min_sep < 1e8 else 6.0 * sc
    bx0 = max(0, int(min(s[0] for s in slots) - r_score - 2))
    by0 = max(0, int(min(s[1] for s in slots) - r_score - 2))
    bx1 = min(w, int(max(s[0] for s in slots) + r_score + 3))
    by1 = min(h, int(max(s[1] for s in slots) + r_score + 3))
    slot_pts = [slot_pixels(last, s[0], s[1], r_score) for s in slots]
    ref_cls = [[pix_class(last[y][x]) for (x, y) in pts] for pts in slot_pts]
    rel_pts = [[(x - bx0, y - by0) for (x, y) in pts] for pts in slot_pts]
    lows = []
    for i in range(t0, n):
        fr = crop(i, bx0, by0, bx1, by1)
        low = []
        for si in range(len(slots)):
            pts = rel_pts[si]
            rc = ref_cls[si]
            same = 0
            for k in range(len(pts)):
                x, y = pts[k]
                if pix_class(fr[y][x]) == rc[k]:
                    same += 1
            score = same / float(max(1, len(pts)))
            if score < 0.2:
                low.append(si)
        lows.append((i, low))
    windows = []
    for i, low in lows:
        if low:
            if windows and i - windows[-1][1] <= max(1, int(3 * rate)):
                windows[-1][1] = i
                for si in low:
                    windows[-1][2][si] = windows[-1][2].get(si, 0) + 1
                    if si not in windows[-1][3]:
                        windows[-1][3][si] = i
            else:
                cnt = {}
                onset = {}
                for si in low:
                    cnt[si] = 1
                    onset[si] = i
                windows.append([i, i, cnt, onset])
    swaps = []
    for wdw in windows:
        cand = [si for si in wdw[2] if wdw[2][si] >= max(2, int(8 * rate))]
        keyed = [(wdw[3][si], si) for si in cand]
        keyed.sort()
        cand = [si for (onset, si) in keyed]
        k = 0
        while k + 1 < len(cand):
            swaps.append((wdw[0], cand[k], cand[k + 1]))
            k += 2
    info["swap_windows"] = [[wd[0], wd[1], wd[2]] for wd in windows]
    info["swaps"] = swaps
    return info


def resolve_target(info, before):
    visits = info.get("visits", [])
    if len(visits) == 0:
        return None
    if before:
        k = visits[0][0]
        tv = visits[0][1]
    else:
        if len(visits) >= 2:
            k = visits[1][0]
            tv = visits[1][1]
        else:
            k = visits[0][0]
            tv = visits[0][1]
    for t, a, b in info.get("swaps", []):
        if t > tv:
            if k == a:
                k = b
            elif k == b:
                k = a
    return k

# ---------------------------------------------------------------------------
# Program body (appended after vidlib helpers). Only `import math` allowed.
# ---------------------------------------------------------------------------

report = {"version": "v05"}


def log(*parts):
    try:
        print(" ".join(str(p) for p in parts))
    except Exception:
        pass


# ---------------- generic accessors (no getattr available) ----------------

def fetch(o, name):
    if o is None:
        return None
    try:
        return o[name]
    except Exception:
        pass
    try:
        if name == "frames":
            return o.frames
        if name == "observations":
            return o.observations
        if name == "video":
            return o.video
        if name == "front":
            return o.front
        if name == "front_rgb":
            return o.front_rgb
        if name == "cameras":
            return o.cameras
        if name == "rgb":
            return o.rgb
        if name == "images":
            return o.images
        if name == "image":
            return o.image
        if name == "color":
            return o.color
        if name == "steps":
            return o.steps
        if name == "data":
            return o.data
        if name == "observation":
            return o.observation
        if name == "obs":
            return o.obs
        if name == "camera_frames":
            return o.camera_frames
        if name == "pixels":
            return o.pixels
        if name == "rgb_frames":
            return o.rgb_frames
    except Exception:
        pass
    return None


def follow(o, path):
    cur = o
    for name in path:
        cur = fetch(cur, name)
        if cur is None:
            return None
    return cur


def looks_like_image(x):
    try:
        h = len(x)
        row = x[0]
        w = len(row)
        px = row[0]
        c = len(px)
        v = float(px[0])
        return h >= 32 and w >= 32 and (c == 3 or c == 4) and v == v
    except Exception:
        return False


IMAGE_PATHS = [
    [],
    ["front_rgb"],
    ["cameras", "front", "rgb"],
    ["cameras", "front", "image"],
    ["cameras", "front", "color"],
    ["cameras", "front"],
    ["front", "rgb"],
    ["front", "image"],
    ["front", "color"],
    ["front"],
    ["rgb", "front"],
    ["images", "front"],
    ["images", "front_rgb"],
    ["observation", "cameras", "front", "rgb"],
    ["observation", "front_rgb"],
    ["observation", "front", "rgb"],
    ["obs", "cameras", "front", "rgb"],
    ["obs", "front_rgb"],
    ["rgb"],
    ["image"],
    [1],
    [1, "front_rgb"],
    [1, "cameras", "front", "rgb"],
    [1, "front", "rgb"],
    [1, "front"],
    [0, "front_rgb"],
    [0, "cameras", "front", "rgb"],
    [0, "front"],
    ["observation", "cameras", "front"],
    ["cameras", "front_rgb"],
]

SEQ_PATHS = [
    [],
    ["frames"],
    ["observations"],
    ["video"],
    ["front"],
    ["front_rgb"],
    ["cameras", "front"],
    ["cameras", "front", "rgb"],
    ["rgb", "front"],
    ["images", "front"],
    ["frames", "front"],
    ["frames", "front_rgb"],
    ["video", "front"],
    ["video", "frames"],
    ["camera_frames", "front"],
    ["rgb_frames", "front"],
    ["steps"],
    ["data"],
    ["observations", "front"],
    [0],
]


def resolve_video(v):
    for sp in SEQ_PATHS:
        seq = follow(v, sp)
        if seq is None:
            continue
        try:
            n = len(seq)
        except Exception:
            continue
        if n < 10:
            continue
        try:
            first = seq[0]
            lastitem = seq[n - 1]
        except Exception:
            continue
        for ip in IMAGE_PATHS:
            img0 = follow(first, ip)
            if img0 is None or not looks_like_image(img0):
                continue
            img1 = follow(lastitem, ip)
            if img1 is None or not looks_like_image(img1):
                continue
            return seq, sp, ip, n
    return None


def generic_rows(img, ys, xs):
    out = []
    for y in ys:
        row = img[y]
        try:
            rl = row.tolist()
            out.append([rl[x] for x in xs])
            continue
        except Exception:
            pass
        out.append([[row[x][0], row[x][1], row[x][2]] for x in xs])
    return out


def to_nested(img, mode, box, scale):
    out = None
    try:
        if mode == "sub":
            out = img[::2, ::2].tolist()
        elif mode == "crop":
            out = img[box[1]:box[3], box[0]:box[2]].tolist()
        else:
            out = img.tolist()
    except Exception:
        out = None
    if out is None:
        h = len(img)
        w = len(img[0])
        if mode == "sub":
            out = generic_rows(img, range(0, h, 2), range(0, w, 2))
        elif mode == "crop":
            out = generic_rows(img, range(box[1], min(h, box[3])), range(box[0], min(w, box[2])))
        else:
            out = generic_rows(img, range(h), range(w))
    if scale != 1.0:
        out = [[[px[0] * scale, px[1] * scale, px[2] * scale] for px in row] for row in out]
    return out


VID = {}


def vid_img(i):
    return follow(VID["seq"][i], VID["ip"])


def vid_full(i):
    return to_nested(vid_img(i), "full", None, VID["scale"])


def vid_sub(i):
    return to_nested(vid_img(i), "sub", None, VID["scale"])


def vid_crop(i, x0, y0, x1, y1):
    return to_nested(vid_img(i), "crop", (x0, y0, x1, y1), VID["scale"])


# ---------------- language ----------------

def parse_language(text):
    t = str(text).lower()
    color = None
    best = 10 ** 9
    for c in ("red", "green", "blue", "yellow", "purple", "orange", "white", "black", "pink", "cyan"):
        k = t.find(c + " cube")
        if k >= 0 and k < best:
            best = k
            color = c
    if color is None:
        for c in ("red", "green", "blue", "yellow"):
            if t.find(c) >= 0:
                color = c
                break
    before = False
    if t.find("before the button") >= 0 or t.find("before pressing") >= 0:
        before = True
    elif t.find("after the button") >= 0 or t.find("after pressing") >= 0:
        before = False
    elif t.find("before") >= 0 and t.find("after") < 0:
        before = True
    return color, before


# ---------------- perception helpers ----------------

def seg_list(segset):
    out = []
    if segset is None:
        return out
    try:
        if not segset.ok:
            return out
    except Exception:
        pass
    segs = None
    try:
        segs = segset.segmentations
    except Exception:
        segs = None
    if segs is not None:
        for c in segs:
            box = None
            score = 0.0
            try:
                box = [float(v) for v in c.box_xyxy]
            except Exception:
                box = None
            try:
                score = float(c.score)
            except Exception:
                score = 0.0
            out.append([c, box, score])
        return out
    try:
        masks = segset.masks
        boxes = None
        scores = None
        try:
            boxes = segset.boxes
        except Exception:
            boxes = None
        try:
            scores = segset.scores
        except Exception:
            scores = None
        for k in range(len(masks)):
            box = None
            score = 0.0
            try:
                box = [float(v) for v in boxes[k]]
            except Exception:
                box = None
            try:
                score = float(scores[k])
            except Exception:
                score = 0.0
            out.append([masks[k], box, score])
    except Exception:
        pass
    return out


def cloud_points(cand):
    try:
        pc = mask_to_point_cloud(cand, "front", target_frame=BASE)
    except Exception as exc:
        log("mask_to_point_cloud failed", exc)
        return []
    try:
        pts = pc.points
    except Exception:
        return []
    try:
        pts = pts.tolist()
    except Exception:
        pts = [list(p) for p in pts]
    good = []
    for p in pts:
        try:
            x = float(p[0])
            y = float(p[1])
            z = float(p[2])
        except Exception:
            continue
        if x == x and y == y and z == z and abs(x) < 5 and abs(y) < 5 and abs(z) < 5:
            good.append((x, y, z))
    return good


def quantile(vals, q):
    s = sorted(vals)
    if not s:
        return None
    return s[int((len(s) - 1) * q)]


def median_xyz(pts):
    return (quantile([p[0] for p in pts], 0.5), quantile([p[1] for p in pts], 0.5), quantile([p[2] for p in pts], 0.5))


def box_center(b):
    return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)


def segment_all(prompts):
    cands = []
    for pr in prompts:
        try:
            s = segment_text("front", pr)
        except Exception as exc:
            log("segment_text failed", pr, exc)
            continue
        lst = seg_list(s)
        log("segment_text", pr, "n", len(lst), [[round(v, 1) for v in c[1]] if c[1] else None for c in lst[:6]], [round(c[2], 2) for c in lst[:6]])
        for c in lst:
            c.append(pr)
            cands.append(c)
    return cands


def pick_by_pixel(cands, px, max_area):
    """Candidate whose box contains pixel px with smallest area; else nearest box center."""
    best = None
    best_key = None
    for c in cands:
        b = c[1]
        if b is None:
            continue
        area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        if area > max_area:
            continue
        cx, cy = box_center(b)
        d = ((cx - px[0]) ** 2 + (cy - px[1]) ** 2) ** 0.5
        inside = b[0] - 1 <= px[0] <= b[2] + 1 and b[1] - 1 <= px[1] <= b[3] + 1
        key = (0 if inside else 1, d, -c[2])
        if best_key is None or key < best_key:
            best_key = key
            best = c
    return best, best_key


def object_from_pixel(px, prompts, max_area, max_extent, label):
    """World points of the object seen at image pixel px (front camera)."""
    cands = segment_all(prompts)
    tried = []
    c, key = pick_by_pixel(cands, px, max_area)
    if c is not None and key[1] < 15.0:
        pts = cloud_points(c[0])
        ext = extent_xy(pts)
        log(label, "text-candidate", c[3], [round(v, 1) for v in c[1]], "key", [round(k, 2) for k in key], "pts", len(pts), "ext", ext)
        if len(pts) >= 5 and ext < max_extent:
            return pts, "text"
        tried.append("text-bad")
    # point prompt fallback; try (x, y) and then (y, x) ordering
    for order in ((px[0], px[1]), (px[1], px[0])):
        try:
            s = segment_points("front", [[float(order[0]), float(order[1])]])
        except Exception as exc:
            log(label, "segment_points failed", exc)
            continue
        lst = seg_list(s)
        for cc in lst[:3]:
            b = cc[1]
            if b is not None:
                inside = b[0] - 2 <= px[0] <= b[2] + 2 and b[1] - 2 <= px[1] <= b[3] + 2
                if not inside:
                    continue
            pts = cloud_points(cc[0])
            ext = extent_xy(pts)
            log(label, "point-candidate", order, b, "pts", len(pts), "ext", ext)
            if len(pts) >= 5 and ext < max_extent:
                return pts, "points"
    return [], "none"


def solve3(m, r):
    # Cramer's rule for 3x3
    def det(a):
        return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
    d = det(m)
    if abs(d) < 1e-12:
        return None
    out = []
    for col in range(3):
        mm = [list(row) for row in m]
        for rr in range(3):
            mm[rr][col] = r[rr]
        out.append(det(mm) / d)
    return out


def affine_from_candidates(prompts, px):
    cands = segment_all(prompts)
    rows = []
    for c in cands:
        if c[1] is None:
            continue
        pts = cloud_points(c[0])
        if len(pts) < 5 or extent_xy(pts) > 0.1:
            continue
        u, v = box_center(c[1])
        w = median_xyz(pts)
        rows.append((u, v, w[0], w[1]))
    if len(rows) < 3:
        return None
    ata = [[0.0] * 3 for k in range(3)]
    atx = [0.0] * 3
    aty = [0.0] * 3
    for u, v, x, y in rows:
        a = (u, v, 1.0)
        for i in range(3):
            for j in range(3):
                ata[i][j] += a[i] * a[j]
            atx[i] += a[i] * x
            aty[i] += a[i] * y
    cx = solve3(ata, atx)
    cy = solve3(ata, aty)
    if cx is None or cy is None:
        return None
    return (cx[0] * px[0] + cx[1] * px[1] + cx[2], cy[0] * px[0] + cy[1] * px[1] + cy[2])


def extent_xy(pts):
    if not pts:
        return 99.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return max(quantile(xs, 0.95) - quantile(xs, 0.05), quantile(ys, 0.95) - quantile(ys, 0.05))


# ---------------- pose helpers ----------------

def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def qrot(q, v):
    w, x, y, z = q
    p = (0.0, v[0], v[1], v[2])
    qc = (w, -x, -y, -z)
    r = qmul(qmul(q, p), qc)
    return (r[1], r[2], r[3])


def qyaw(deg):
    a = math.radians(deg) * 0.5
    return (math.cos(a), 0.0, 0.0, math.sin(a))


def cube_yaw_deg(pts, top_z):
    top = [p for p in pts if p[2] > top_z - 0.008]
    if len(top) < 6:
        top = pts
    if len(top) < 6:
        return 0.0
    mx = sum(p[0] for p in top) / len(top)
    my = sum(p[1] for p in top) / len(top)
    best = 0.0
    best_area = None
    for k in range(30):
        ang = k * 3.0
        c = math.cos(math.radians(ang))
        s = math.sin(math.radians(ang))
        us = [(p[0] - mx) * c + (p[1] - my) * s for p in top]
        vs = [-(p[0] - mx) * s + (p[1] - my) * c for p in top]
        area = (quantile(us, 0.97) - quantile(us, 0.03)) * (quantile(vs, 0.97) - quantile(vs, 0.03))
        if best_area is None or area < best_area:
            best_area = area
            best = ang
    return best


def wrap90(a):
    while a >= 90.0:
        a -= 180.0
    while a < -90.0:
        a += 180.0
    return a


def make_pose(xyz, q):
    return Pose((float(xyz[0]), float(xyz[1]), float(xyz[2])), (float(q[0]), float(q[1]), float(q[2]), float(q[3])), BASE)


def go(xyz, q, tol, steps, label):
    res = None
    for attempt in range(2):
        try:
            res = move_to_pose(make_pose(xyz, q), tolerance=tol, max_steps=steps)
        except Exception as exc:
            log("move", label, "exception", exc)
            return False
        nexec = -1
        try:
            nexec = int(res.steps_executed)
        except Exception:
            nexec = -1
        okk = False
        try:
            okk = bool(res.ok)
        except Exception:
            okk = False
        if okk or nexec != 0:
            break
        err = ""
        try:
            err = str(res.error)[:300]
        except Exception:
            pass
        log("move", label, "not executed; retry with more steps", err)
        steps = steps * 3
    ok = False
    try:
        ok = bool(res.ok)
    except Exception:
        ok = False
    st = "?"
    try:
        st = str(res.status)
    except Exception:
        pass
    n = "?"
    try:
        n = res.steps_executed
    except Exception:
        pass
    log("move", label, [round(v, 3) for v in xyz], "ok", ok, "status", st, "steps", n)
    return ok


def gripper_value():
    st = get_robot_state()
    for name in ("gripper_positions", "grippers", "gripper"):
        try:
            if name == "gripper_positions":
                g = st.gripper_positions
            elif name == "grippers":
                g = st.grippers
            else:
                g = st.gripper
        except Exception:
            continue
        try:
            v = g["primary"]
        except Exception:
            v = g
        try:
            return float(v)
        except Exception:
            pass
        try:
            return float(v[0])
        except Exception:
            pass
        try:
            return float(v.position)
        except Exception:
            pass
    return None


def ee_pose():
    try:
        st = get_robot_state()
        p = st.end_effector_poses["primary"]
        try:
            log("ee frame", str(p.frame))
        except Exception:
            pass
        return [float(v) for v in p.position], [float(v) for v in p.quaternion_wxyz]
    except Exception as exc:
        log("ee pose read failed", exc)
        return None, [0.0, 1.0, 0.0, 0.0]


def ik_ok(xyz, q):
    try:
        r = solve_ik(make_pose(xyz, q))
        return bool(r.ok)
    except Exception as exc:
        log("solve_ik exception", exc)
        return True


def safe_call(fn, label):
    try:
        r = fn()
        try:
            log(label, "ok", r.ok, "steps", r.steps_executed)
        except Exception:
            pass
        return r
    except Exception as exc:
        log(label, "exception", exc)
        return None


# ---------------------------------------------------------------------------
# vidlib2: pure-python conditioning-video analysis (only `math` needed).
# Frames are accessed through callables that return nested lists [y][x][rgb].
# ---------------------------------------------------------------------------

def color_dist(p, c):
    return max(abs(p[0] - c[0]), abs(p[1] - c[1]), abs(p[2] - c[2]))


def learn_ring_color(frame, boxes):
    """Dominant saturated colour inside the SAM target boxes (the ring colour)."""
    hist = {}
    light = {}
    h = len(frame)
    w = len(frame[0])
    for b in boxes:
        x0 = max(0, int(b[0]))
        y0 = max(0, int(b[1]))
        x1 = min(w, int(b[2]) + 1)
        y1 = min(h, int(b[3]) + 1)
        for y in range(y0, y1):
            row = frame[y]
            for x in range(x0, x1):
                p = row[x]
                mx = max(p[0], p[1], p[2])
                mn = min(p[0], p[1], p[2])
                key = (int(p[0]) // 12, int(p[1]) // 12, int(p[2]) // 12)
                if mx - mn > 45:
                    hist[key] = hist.get(key, 0) + 1
                elif mn > 150:
                    light[key] = light.get(key, 0) + 1
    if not hist:
        return None
    best = None
    bn = 0
    for k in hist:
        # merge neighbouring bins
        n = 0
        for dk0 in (-1, 0, 1):
            for dk1 in (-1, 0, 1):
                for dk2 in (-1, 0, 1):
                    n += hist.get((k[0] + dk0, k[1] + dk1, k[2] + dk2), 0)
        if n > bn:
            bn = n
            best = k
    # refine: mean of pixels in the 3x3x3 neighbourhood
    sr = [0.0, 0.0, 0.0]
    cnt = 0
    for b in boxes:
        x0 = max(0, int(b[0]))
        y0 = max(0, int(b[1]))
        x1 = min(w, int(b[2]) + 1)
        y1 = min(h, int(b[3]) + 1)
        for y in range(y0, y1):
            row = frame[y]
            for x in range(x0, x1):
                p = row[x]
                key = (int(p[0]) // 12, int(p[1]) // 12, int(p[2]) // 12)
                if abs(key[0] - best[0]) <= 1 and abs(key[1] - best[1]) <= 1 and abs(key[2] - best[2]) <= 1:
                    sr[0] += p[0]
                    sr[1] += p[1]
                    sr[2] += p[2]
                    cnt += 1
    if cnt == 0:
        return None
    return [sr[0] / cnt, sr[1] / cnt, sr[2] / cnt, bn]


def blob_groups(pts, link):
    """Cluster pixel coords (set of (x,y)) with chebyshev link distance."""
    remaining = set(pts)
    out = []
    offs = []
    for dy in range(-link, link + 1):
        for dx in range(-link, link + 1):
            if dx != 0 or dy != 0:
                offs.append((dx, dy))
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        members = [seed]
        while stack:
            x, y = stack.pop()
            for dx, dy in offs:
                q = (x + dx, y + dy)
                if q in remaining:
                    remaining.remove(q)
                    stack.append(q)
                    members.append(q)
        sx = 0.0
        sy = 0.0
        for q in members:
            sx += q[0]
            sy += q[1]
        out.append([sx / len(members), sy / len(members), len(members)])
    return out


def ring_blobs(sub, ox, oy, step, ring, tol, light=None, ltol=12):
    """Blobs of ring-coloured (+ light-ring) pixels in a crop. Returns full-res centres
    and the number of ring-coloured pixels (full-res units)."""
    pts = {}
    for yy in range(len(sub)):
        row = sub[yy]
        for xx in range(len(row)):
            p = row[xx]
            if abs(p[0] - ring[0]) <= tol and abs(p[1] - ring[1]) <= tol and abs(p[2] - ring[2]) <= tol:
                pts[(xx, yy)] = 1
            elif light is not None and abs(p[0] - light[0]) <= ltol and abs(p[1] - light[1]) <= ltol and abs(p[2] - light[2]) <= ltol:
                pts[(xx, yy)] = 0
    link = 1
    if light is None:
        link = 2 if step >= 2 else 3
    remaining = set(pts.keys())
    offs = []
    for dy in range(-link, link + 1):
        for dx in range(-link, link + 1):
            if dx != 0 or dy != 0:
                offs.append((dx, dy))
    out = []
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        sx = 0.0
        sy = 0.0
        nall = 0
        nring = 0
        while stack:
            q0 = stack.pop()
            sx += q0[0]
            sy += q0[1]
            nall += 1
            nring += pts[q0]
            for dx, dy in offs:
                q = (q0[0] + dx, q0[1] + dy)
                if q in remaining:
                    remaining.remove(q)
                    stack.append(q)
        if nring > 0:
            out.append([ox + sx / nall * step, oy + sy / nall * step, nring * step * step])
    return out


def find_slots(frame, ring, tol, min_px, light=None):
    bl = ring_blobs(frame, 0, 0, 1, ring, tol, light)
    return [b for b in bl if b[2] >= min_px]


def exact_color_fallback(frame):
    """Most frequent exact saturated colour (targets are rendered unlit/flat)."""
    hist = {}
    for row in frame:
        for p in row:
            mx = max(p[0], p[1], p[2])
            mn = min(p[0], p[1], p[2])
            if mx - mn > 45:
                k = (int(p[0]), int(p[1]), int(p[2]))
                hist[k] = hist.get(k, 0) + 1
    best = None
    bn = 0
    for k in hist:
        if hist[k] > bn:
            bn = hist[k]
            best = k
    if best is None:
        return None
    return [best[0], best[1], best[2], bn]


def learn_light_color(frame, ring, tol):
    """Most frequent exact bright low-saturation colour adjacent to ring pixels."""
    hist = {}
    h = len(frame)
    w = len(frame[0])
    for y in range(1, h - 1):
        row = frame[y]
        for x in range(1, w - 1):
            p = row[x]
            if abs(p[0] - ring[0]) <= tol and abs(p[1] - ring[1]) <= tol and abs(p[2] - ring[2]) <= tol:
                for q in (row[x + 1], row[x - 1], frame[y + 1][x], frame[y - 1][x]):
                    mx = max(q[0], q[1], q[2])
                    mn = min(q[0], q[1], q[2])
                    if mn > 150 and mx - mn < 40:
                        k = (int(q[0]), int(q[1]), int(q[2]))
                        hist[k] = hist.get(k, 0) + 1
    best = None
    bn = 0
    for k in hist:
        if hist[k] > bn:
            bn = hist[k]
            best = k
    if best is None or bn < 20:
        return None
    return [best[0], best[1], best[2], bn]


def mask_count(sub, test):
    n = 0
    sx = 0.0
    sy = 0.0
    for yy in range(len(sub)):
        row = sub[yy]
        for xx in range(len(row)):
            if test(row[xx]):
                n += 1
                sx += xx
                sy += yy
    if n == 0:
        return None
    return (sx / n, sy / n, n)


def track_window(frames, w0, w1, gate):
    """Link moving blobs across sampled frames w0..w1 into tracks [(i, x, y), ...]."""
    tracks = []
    for idx in range(w0, w1 + 1):
        i, missing, moving, c = frames[idx]
        cand = []
        for ti in range(len(tracks)):
            tr = tracks[ti]
            if idx - tr[0] > 4:
                continue
            pts = tr[1]
            lx = pts[-1][1]
            ly = pts[-1][2]
            vx = 0.0
            vy = 0.0
            if len(pts) >= 2:
                di = float(max(1, pts[-1][3] - pts[-2][3]))
                vx = (pts[-1][1] - pts[-2][1]) / di
                vy = (pts[-1][2] - pts[-2][2]) / di
            gap = idx - tr[0]
            px = lx + vx * gap
            py = ly + vy * gap
            for bi in range(len(moving)):
                d = math.hypot(moving[bi][0] - px, moving[bi][1] - py)
                if d < gate * (1.0 + 0.5 * (gap - 1)):
                    cand.append((d, ti, bi))
        cand.sort()
        usedt = set()
        usedb = set()
        for d, ti, bi in cand:
            if ti in usedt or bi in usedb:
                continue
            usedt.add(ti)
            usedb.add(bi)
            tracks[ti][0] = idx
            tracks[ti][1].append((i, moving[bi][0], moving[bi][1], idx))
        for bi in range(len(moving)):
            if bi not in usedb:
                tracks.append([idx, [(i, moving[bi][0], moving[bi][1], idx)]])
    return [t[1] for t in tracks]


def matchings(items, k):
    """All sets of k disjoint unordered pairs drawn from items."""
    out = []
    if k == 0:
        return [[]]
    if len(items) < 2 * k:
        return []
    first = items[0]
    rest = items[1:]
    # first unused
    for m in matchings(rest, k):
        out.append(m)
    for j in range(len(rest)):
        other = rest[j]
        remain = rest[:j] + rest[j + 1:]
        for m in matchings(remain, k - 1):
            out.append([(first, other)] + m)
    return out


def detect_swaps(frames, S, log, gate=12.0):
    """frames: list of (i, missing, moving, cube).  For every window with moving discs:
    involved slots come from how often each slot is empty; the number of simultaneous pairs from
    the moving-blob count; the pairing from tracked blob endpoints."""
    ns = len(S)
    windows = []
    for idx in range(len(frames)):
        moving = frames[idx][2]
        if moving:
            if windows and idx - windows[-1][1] <= 3:
                windows[-1][1] = idx
            else:
                windows.append([idx, idx])
    swaps = []
    for w0, w1 in windows:
        nfr = w1 - w0 + 1
        if nfr < 4:
            log("swap window too short", frames[w0][0], frames[w1][0], nfr)
            continue
        miss = {}
        nmov = []
        for idx in range(w0, w1 + 1):
            for k in frames[idx][1]:
                miss[k] = miss.get(k, 0) + 1
            nmov.append(len(frames[idx][2]))
        kp = 1
        for kk in (2, 3):
            hi = 0
            for c in nmov:
                if c >= 2 * kk - 1:
                    hi += 1
            if hi >= 0.3 * nfr:
                kp = kk
        inv = [k for k in range(ns) if miss.get(k, 0) >= 0.5 * nfr]
        if len(inv) < 2 * kp:
            keyed = [(-miss.get(k, 0), k) for k in range(ns)]
            keyed.sort()
            inv = [k for (m, k) in keyed[:2 * kp] if m < 0]
        if len(inv) < 2:
            log("swap window without two empty slots", frames[w0][0], frames[w1][0], nfr, miss)
            continue
        if len(inv) < 2 * kp:
            kp = len(inv) // 2
        tracks = [tr for tr in track_window(frames, w0, w1, gate) if len(tr) >= 3]
        travel = 0.0
        for tr in tracks:
            travel = max(travel, math.hypot(tr[-1][1] - tr[0][1], tr[-1][2] - tr[0][2]))
        if travel < 8.0:
            log("swap window static (occlusion, not a swap)", frames[w0][0], frames[w1][0], nfr, "travel", round(travel, 1))
            continue
        best = None
        bcost = None
        for m in matchings(inv, kp):
            cost = 0.0
            for tr in tracks:
                f0 = tr[0]
                f1 = tr[-1]
                cb = 60.0
                for (a, b) in m:
                    for (u, v) in ((a, b), (b, a)):
                        c = math.hypot(f0[1] - S[u][0], f0[2] - S[u][1]) + math.hypot(f1[1] - S[v][0], f1[2] - S[v][1])
                        cb = min(cb, c)
                cost += cb
            for (a, b) in m:
                cost -= 20.0 * (miss.get(a, 0) + miss.get(b, 0)) / float(nfr)
            if bcost is None or cost < bcost:
                bcost = cost
                best = m
        if best is None:
            continue
        for (a, b) in best:
            swaps.append([frames[w0][0], frames[w1][0], min(a, b), max(a, b), kp, len(inv)])
        if len(inv) > 2 * kp or kp > 1:
            desc = [[int(tr[0][1]), int(tr[0][2]), int(tr[-1][1]), int(tr[-1][2]), len(tr)] for tr in tracks]
            log("swap window", frames[w0][0], frames[w1][0], "pairs", kp, "inv", inv, "->", best, "cost", round(bcost, 1), "tracks", desc)
    return swaps


def analyze_video2(n, crop_sub, ring, tol, slots, cube_test, button_box, log, light=None, sstep=1):
    """crop_sub(i, x0, y0, x1, y1, step) -> nested list of the subsampled crop.
    slots: list of [x, y, npx] (full-res).  Returns info dict."""
    info = {}
    S = [(s[0], s[1]) for s in slots]
    ns = len(S)
    min_sep = 1e9
    for i in range(ns):
        for j in range(i + 1, ns):
            min_sep = min(min_sep, math.hypot(S[i][0] - S[j][0], S[i][1] - S[j][1]))
    max_sep = 0.0
    for i in range(ns):
        for j in range(i + 1, ns):
            max_sep = max(max_sep, math.hypot(S[i][0] - S[j][0], S[i][1] - S[j][1]))
    info["min_sep"] = round(min_sep, 1)
    min_slot_px = min(s[2] for s in slots)
    margin = 0.55 * max_sep + 10
    bx0 = int(max(0, min(s[0] for s in S) - margin))
    by0 = int(max(0, min(s[1] for s in S) - margin))
    bx1 = int(min(256, max(s[0] for s in S) + margin))
    by1 = int(min(256, max(s[1] for s in S) + margin))
    if button_box is not None:
        bx0 = int(max(0, min(bx0, button_box[0] - 2)))
        by0 = int(max(0, min(by0, button_box[1] - 2)))
        bx1 = int(min(256, max(bx1, button_box[2] + 3)))
        by1 = int(min(256, max(by1, button_box[3] + 3)))
    info["crop"] = [bx0, by0, bx1, by1]
    fstep = 2 if n <= 2500 else 3
    present_r = max(4.0, 0.15 * min_sep)
    moving_r = max(6.0, 0.2 * min_sep)
    frames = []
    ref_btn = None
    for i in range(0, n, fstep):
        sub = crop_sub(i, bx0, by0, bx1, by1, sstep)
        blobs = ring_blobs(sub, bx0, by0, sstep, ring, tol, light)
        blobs = [b for b in blobs if b[2] >= 0.25 * min_slot_px]
        missing = []
        for k in range(ns):
            ok = False
            for b in blobs:
                if math.hypot(b[0] - S[k][0], b[1] - S[k][1]) <= present_r:
                    ok = True
            if not ok:
                missing.append(k)
        moving = []
        for b in blobs:
            dd = min(math.hypot(b[0] - s[0], b[1] - s[1]) for s in S)
            if dd > moving_r and b[2] >= 0.45 * min_slot_px:
                moving.append((b[0], b[1]))
        c = mask_count(sub, cube_test)
        if c is not None:
            c = (bx0 + c[0] * sstep, by0 + c[1] * sstep, c[2] * sstep * sstep)
        frames.append((i, missing, moving, c))
        if moving or (i % 20 == 0):
            log("vf", i, "miss", missing, "mov", [[int(m[0]), int(m[1])] for m in moving],
                "cube", None if c is None else [int(c[0]), int(c[1]), int(c[2])])
    info["nframes_sampled"] = len(frames)
    info["swaps"] = detect_swaps(frames, S, log, 6.0 * fstep)
    # ---------------- cube visits ----------------
    ref_n = 0
    for f in frames[:3]:
        if f[3] is not None:
            ref_n = max(ref_n, f[3][2])
    if frames[-1][3] is not None:
        ref_n = max(ref_n, frames[-1][3][2])
    visit_r = min(12.0, 0.45 * min_sep)
    runs = []
    prev = None
    for i, missing, moving, c in frames:
        k = -1
        ok = c is not None and c[2] >= 0.45 * ref_n
        if ok and prev is not None:
            moved = math.hypot(c[0] - prev[0], c[1] - prev[1])
            if moved < 1.5:
                bd = 1e9
                best = -1
                for si in range(ns):
                    dd = math.hypot(c[0] - S[si][0], c[1] + 2.0 - S[si][1])
                    if dd < bd:
                        bd = dd
                        best = si
                if bd < visit_r:
                    k = best
        prev = c if ok else prev
        if k >= 0:
            if runs and runs[-1][0] == k and i - runs[-1][2] <= 12:
                runs[-1][2] = i
                runs[-1][3] += 1
            else:
                runs.append([k, i, i, 1])
    runs = [r for r in runs if r[3] >= 3]
    # merge runs on the same slot unless the cube was actually seen away from it in between
    # (the arm often hides a resting cube, e.g. while it presses the button)
    seen = []
    for i, missing, moving, c in frames:
        if c is not None and c[2] >= 0.45 * ref_n:
            seen.append((i, c[0], c[1]))
    visits = []
    for r in runs:
        if visits and visits[-1][0] == r[0]:
            k = r[0]
            away = False
            for (i, x, y) in seen:
                if visits[-1][2] < i < r[1] and math.hypot(x - S[k][0], y + 2.0 - S[k][1]) > 1.5 * visit_r:
                    away = True
                    break
            if not away:
                visits[-1][2] = r[2]
                visits[-1][3] += r[3]
                continue
        visits.append(list(r))
    visits = [v for v in visits if v[3] >= 8]
    # after dropping short runs, collapse neighbours on the same slot again
    merged = []
    for v in visits:
        if merged and merged[-1][0] == v[0]:
            k = v[0]
            away = False
            for (i, x, y) in seen:
                if merged[-1][2] < i < v[1] and math.hypot(x - S[k][0], y + 2.0 - S[k][1]) > 1.5 * visit_r:
                    away = True
                    break
            if not away:
                merged[-1][2] = v[2]
                merged[-1][3] += v[3]
                continue
        merged.append(v)
    visits = merged
    info["visits"] = visits
    # ---------------- button press ----------------
    info["button_t"] = None
    if button_box is not None:
        last = crop_sub(n - 1, int(button_box[0]), int(button_box[1]), int(button_box[2]) + 1, int(button_box[3]) + 1, 1)
        tl = []
        for i in range(0, n, fstep):
            cur = crop_sub(i, int(button_box[0]), int(button_box[1]), int(button_box[2]) + 1, int(button_box[3]) + 1, 1)
            tot = 0
            ch = 0
            for yy in range(len(last)):
                for xx in range(len(last[yy])):
                    p = cur[yy][xx]
                    q = last[yy][xx]
                    tot += 1
                    if abs(p[0] - q[0]) + abs(p[1] - q[1]) + abs(p[2] - q[2]) > 60:
                        ch += 1
            tl.append((i, ch / float(max(1, tot))))
        bruns = []
        for i, fr in tl:
            if fr > 0.3:
                if bruns and i - bruns[-1][1] <= 4:
                    bruns[-1][1] = i
                    bruns[-1][2] += 1
                    bruns[-1][3] = max(bruns[-1][3], fr)
                else:
                    bruns.append([i, i, 1, fr])
        info["button_runs"] = bruns
        if bruns:
            bestr = None
            for r in bruns:
                if bestr is None or r[2] > bestr[2]:
                    bestr = r
            info["button_t"] = 0.5 * (bestr[0] + bestr[1])
    return info


def resolve_target2(info, mode, log):
    """mode: (which, rel) with which in {'first','last'} and rel in {'before','after','none'}."""
    visits = info.get("visits", [])
    if not visits:
        return None, "no visits"
    tb = info.get("button_t")
    which, rel = mode
    chosen = None
    why = ""
    if tb is not None and rel in ("before", "after"):
        if rel == "after":
            cand = [v for v in visits if v[1] > tb]
        else:
            cand = [v for v in visits if v[1] < tb]
        if cand:
            if which == "last" or (rel == "before" and which != "first"):
                chosen = cand[-1]
            else:
                chosen = cand[0]
            why = "button_t"
    if chosen is None:
        # fallback: inherited ordering assumption (one placement before the press)
        if rel == "before":
            chosen = visits[0]
        else:
            chosen = visits[1] if len(visits) >= 2 else visits[0]
        why = "order-fallback"
    k = chosen[0]
    tv = chosen[1]
    hist = [k]
    for s in info.get("swaps", []):
        if s[1] > tv:
            if k == s[2]:
                k = s[3]
            elif k == s[3]:
                k = s[2]
            hist.append(k)
    log("resolve: chosen visit", chosen, "via", why, "slot history", hist)
    return k, why

# ===================== v01 additions =====================

def vid_crop_sub(i, x0, y0, x1, y1, s):
    img = vid_img(i)
    out = None
    try:
        out = img[y0:y1:s, x0:x1:s].tolist()
    except Exception:
        out = None
    if out is None:
        h = len(img)
        w = len(img[0])
        out = generic_rows(img, range(y0, min(h, y1), s), range(x0, min(w, x1), s))
    if VID["scale"] != 1.0:
        sc = VID["scale"]
        out = [[[px[0] * sc, px[1] * sc, px[2] * sc] for px in row] for row in out]
    return out


def parse_mode(text):
    t = str(text).lower()
    rel = "none"
    ka = t.find("after")
    kb = t.find("before")
    if ka >= 0 and (kb < 0 or ka < kb):
        rel = "after"
    elif kb >= 0:
        rel = "before"
    which = "first"
    if t.find("last") >= 0 or t.find("final") >= 0 or t.find("most recent") >= 0 or t.find("right before") >= 0 or t.find("just before") >= 0:
        which = "last"
    if t.find("first") >= 0:
        which = "first"
    if rel == "before" and t.find("first") < 0 and which != "last":
        which = "last-default"
    return which, rel


def small_boxes(prompts, max_area, min_area):
    out = []
    for c in segment_all(prompts):
        b = c[1]
        if b is None:
            continue
        area = (b[2] - b[0]) * (b[3] - b[1])
        if area > max_area or area < min_area:
            continue
        dup = False
        for o in out:
            ob = o[1]
            ix = max(0.0, min(b[2], ob[2]) - max(b[0], ob[0]))
            iy = max(0.0, min(b[3], ob[3]) - max(b[1], ob[1]))
            if ix * iy > 0.5 * area:
                dup = True
        if not dup:
            out.append(c)
    return out


# ===================== main =====================

ctx = get_task_context()
LANG = str(ctx.language)
COLOR, BEFORE = parse_language(LANG)
MODE = parse_mode(LANG)
report["language"] = LANG
report["color"] = COLOR
report["mode"] = MODE
log("language:", LANG, "| color", COLOR, "| mode", MODE)

STATE0 = get_robot_state()
BASE = STATE0.base_frame
try:
    log("controller:", str(cam_robomme.get_controller_metadata())[:300])
except Exception as exc:
    log("controller metadata failed", exc)

# ---------- current-scene SAM: targets (ring colour) and button ----------
tgt_cands = small_boxes(["target", "round target"], 2500.0, 30.0)
tgt_boxes = [c[1] for c in tgt_cands]
log("target boxes", [[round(v, 1) for v in b] for b in tgt_boxes])
btn_cands = small_boxes(["button"], 2500.0, 20.0)
btn_box = None
log("button candidates", [[round(v, 1) for v in c[1]] + [round(c[2], 2)] for c in btn_cands])

target_px = None
cube_px = None
info = {}
try:
    video = cam_robomme.get_conditioning_video()
    rv = resolve_video(video)
    if rv is None:
        log("could not resolve video frames")
        report["video"] = "unresolved"
    else:
        seq, sp, ip, n = rv
        VID["seq"] = seq
        VID["ip"] = ip
        VID["scale"] = 1.0
        last = vid_full(n - 1)
        mx = 0.0
        for row in last[::16]:
            for px in row[::16]:
                mx = max(mx, float(px[0]), float(px[1]), float(px[2]))
        if mx <= 1.5:
            VID["scale"] = 255.0
            last = vid_full(n - 1)
        report["video"] = {"n": n, "hw": [len(last), len(last[0])]}
        log("video resolved", report["video"])
        ring = None
        if tgt_boxes:
            ring = learn_ring_color(last, tgt_boxes)
        log("ring colour (sam boxes)", ring)
        tol = 25
        light = None
        slots = []
        if ring is not None:
            light = learn_light_color(last, ring, tol)
            slots = find_slots(last, ring, tol, 40, light)
        if len(slots) < 2:
            ring = exact_color_fallback(last)
            log("ring colour (exact fallback)", ring)
            if ring is not None:
                light = learn_light_color(last, ring, tol)
                slots = find_slots(last, ring, tol, 40, light)
        log("light colour", light)
        report["ring"] = ring
        report["light"] = light
        if ring is not None:
            log("slots", [[round(s[0], 1), round(s[1], 1), s[2]] for s in slots])
            # button: best-scoring SAM candidate that is not one of the target discs
            bbest = None
            for c in btn_cands:
                bc = box_center(c[1])
                on_slot = False
                for s in slots:
                    if math.hypot(bc[0] - s[0], bc[1] - s[1]) < 8.0:
                        on_slot = True
                if on_slot:
                    continue
                if bbest is None or c[2] > bbest[2]:
                    bbest = c
            if bbest is not None:
                btn_box = bbest[1]
            log("button box", btn_box)
            report["button_box"] = btn_box
            if len(slots) >= 2:
                if btn_box is not None:
                    bb = [max(0, btn_box[0] + 1), max(0, btn_box[1] + 1), min(255, btn_box[2] - 1), min(255, btn_box[3] - 1)]
                else:
                    bb = None
                info = analyze_video2(n, vid_crop_sub, ring, tol, slots, cube_color_test(COLOR), bb, log, light, 1)
                log("video info:", info)
                report["video_info"] = {"slots": [[round(s[0], 1), round(s[1], 1)] for s in slots], "visits": info.get("visits"),
                                        "swaps": info.get("swaps"), "button_t": info.get("button_t"),
                                        "button_runs": info.get("button_runs")}
                k, why = resolve_target2(info, MODE, log)
                report["resolve_why"] = why
                if k is not None:
                    target_px = (slots[k][0], slots[k][1])
        comps = cube_components(last, cube_color_test(COLOR))
        if comps:
            cube_px = (comps[0][0], comps[0][1])
except Exception as exc:
    log("video analysis exception", exc)
    report["video_error"] = str(exc)

log("target_px", target_px, "cube_px", cube_px)
report["target_px"] = target_px
report["cube_px"] = cube_px

# ---------- localize cube ----------
cube_prompts = [str(COLOR) + " cube", str(COLOR) + " block"]
cube_pts = []
if cube_px is not None:
    cube_pts, how = object_from_pixel(cube_px, cube_prompts, 2500.0, 0.09, "cube")
    report["cube_how"] = how
if len(cube_pts) < 8:
    found = None
    for pr in cube_prompts:
        try:
            lo = localize_object(pr, camera_name="front", target_frame=BASE)
            if lo.ok:
                pts = cloud_points(lo.segmentation)
                if len(pts) >= 8:
                    found = pts
                    break
        except Exception as exc:
            log("localize cube failed", exc)
    if found is not None:
        cube_pts = found
        report["cube_how"] = "localize"
if len(cube_pts) < 8:
    raise ValueError("cube not localized")

cube_top = quantile([p[2] for p in cube_pts], 0.9)
cube_top_pts = [p for p in cube_pts if p[2] > cube_top - 0.004]
if len(cube_top_pts) >= 5:
    cube_c = median_xyz(cube_top_pts)
else:
    cube_c = median_xyz(cube_pts)
log("cube center", cube_c, "top", cube_top, "n", len(cube_pts))


# ---------- localize target ----------
target_prompts = ["target", "round target", "bullseye target"]
target_pts = []
if target_px is not None:
    target_pts, how = object_from_pixel(target_px, target_prompts, 3000.0, 0.12, "target")
    report["target_how"] = how
    if len(target_pts) < 5:
        est = affine_from_candidates(target_prompts + cube_prompts, target_px)
        if est is not None:
            log("target from affine pixel->xy map", est)
            target_pts = [(est[0], est[1], quantile([p[2] for p in cube_pts], 0.03))] * 8
            report["target_how"] = "affine"
if len(target_pts) < 5:
    # no video answer: fall back to best text candidate (guess)
    cands = segment_all(target_prompts[:1])
    for c in cands:
        pts = cloud_points(c[0])
        if len(pts) >= 8 and extent_xy(pts) < 0.12:
            target_pts = pts
            report["target_how"] = "guess"
            break
if len(target_pts) < 5:
    raise ValueError("target not localized")
tgt_c = median_xyz(target_pts)
table_z = quantile([p[2] for p in target_pts], 0.5)
log("target center", tgt_c, "table_z", table_z)
report["target_xyz"] = [round(v, 4) for v in tgt_c]
report["cube_xyz"] = [round(v, 4) for v in cube_c]

# ---------- grasp geometry ----------
cube_bottom = quantile([p[2] for p in cube_pts], 0.03)
if cube_bottom > table_z + 0.01 or cube_bottom < table_z - 0.03:
    cube_bottom = table_z - 0.005
cube_h = max(0.02, min(0.08, cube_top - cube_bottom))
grasp_z = cube_bottom + 0.5 * cube_h
grasp_z = max(grasp_z, cube_bottom + 0.012)
log("cube height", cube_h, "bottom", cube_bottom, "grasp_z", grasp_z)

pos0, q_home = ee_pose()
log("home ee", pos0, q_home)

yaw0 = cube_yaw_deg(cube_pts, cube_top)
# other cubes as obstacles for the fingers
others = []
try:
    oc = segment_all(["cube"])
    for c in oc:
        if c[1] is None:
            continue
        pts = cloud_points(c[0])
        if len(pts) < 5 or extent_xy(pts) > 0.09:
            continue
        cc = median_xyz(pts)
        if ((cc[0] - cube_c[0]) ** 2 + (cc[1] - cube_c[1]) ** 2) ** 0.5 > 0.025:
            others.append(cc)
except Exception as exc:
    log("other cubes failed", exc)
log("other cubes", others)

yaw_cands = []
for extra in (0.0, 90.0):
    yaw = wrap90(yaw0 + extra)
    for flip in (0.0,):
        q = qmul(qyaw(yaw), q_home)
        axis = qrot(q, (0.0, 1.0, 0.0))
        nrm = (axis[0] ** 2 + axis[1] ** 2) ** 0.5
        if nrm < 1e-6:
            continue
        ax = (axis[0] / nrm, axis[1] / nrm)
        clear = 1.0
        for o in others:
            for sgn in (1.0, -1.0):
                fx = cube_c[0] + sgn * ax[0] * 0.04
                fy = cube_c[1] + sgn * ax[1] * 0.04
                d = ((fx - o[0]) ** 2 + (fy - o[1]) ** 2) ** 0.5
                clear = min(clear, d)
        score = min(clear, 0.05) * 10.0 - abs(yaw) / 900.0
        log("grasp yaw cand", yaw, "clear", round(clear, 3), "score", round(score, 4))
        yaw_cands.append((score, yaw, q))
yaw_cands.sort()
yaw_cands.reverse()
q_grasp = q_home
for score, yaw, q in yaw_cands:
    g_ok = ik_ok((cube_c[0], cube_c[1], grasp_z), q)
    p_ok = ik_ok((tgt_c[0], tgt_c[1], grasp_z + 0.01), q)
    log("ik check yaw", yaw, g_ok, p_ok)
    if g_ok and p_ok:
        q_grasp = q
        report["grasp_yaw"] = yaw
        break

# ---------- pick ----------
hover = table_z + 0.13
safe_call(open_gripper, "open")
gv_open = gripper_value()
log("gripper open value", gv_open)
cx = cube_c[0]
cy = cube_c[1]
go((cx, cy, hover), q_grasp, 0.02, 200, "pre-grasp")
go((cx, cy, grasp_z), q_grasp, 0.008, 150, "grasp")
safe_call(close_gripper, "close")
gv = gripper_value()
log("gripper after close", gv)
go((cx, cy, hover), q_grasp, 0.02, 150, "lift")
gv2 = gripper_value()
log("gripper after lift", gv2)
report["gripper_after_lift"] = gv2

held = True
if gv2 is not None and gv_open is not None and gv_open > 0:
    if gv2 < 0.12 * gv_open:
        held = False
if not held:
    log("grasp appears empty; retrying once")
    safe_call(open_gripper, "open")
    pts2 = []
    for pr in cube_prompts:
        try:
            lo = localize_object(pr, camera_name="front", target_frame=BASE)
            if lo.ok:
                pts2 = cloud_points(lo.segmentation)
                if len(pts2) >= 8:
                    break
        except Exception:
            pass
    if len(pts2) >= 8:
        c2 = median_xyz(pts2)
        cx = c2[0]
        cy = c2[1]
    go((cx, cy, grasp_z + 0.04), q_grasp, 0.012, 150, "re-approach")
    go((cx, cy, grasp_z - 0.003), q_grasp, 0.008, 120, "re-grasp")
    safe_call(close_gripper, "close")
    go((cx, cy, hover), q_grasp, 0.02, 150, "re-lift")
    report["regrasp"] = True

# ---------- place ----------
tx = tgt_c[0]
ty = tgt_c[1]
go((tx, ty, hover), q_grasp, 0.015, 200, "above-target")
place_z = max(table_z, cube_bottom) + (grasp_z - cube_bottom) + 0.006
go((tx, ty, place_z), q_grasp, 0.01, 150, "place")
safe_call(open_gripper, "open")
go((tx, ty, place_z + 0.08), q_grasp, 0.03, 100, "retreat")

report["done"] = True
result = report
