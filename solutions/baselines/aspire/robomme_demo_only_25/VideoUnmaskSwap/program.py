import math
# Pure-python video tracker for the shell game (no imports; spliced into programs).
# Frame format expected by these helpers: rows[v][u] -> (r, g, b) ints 0..255.

TRACK_STRIDE = 2
GREY_MIN = 120          # containers are neutral grey/white
GREY_SPREAD = 25        # max(r,g,b) - min(r,g,b) for neutral pixels
MIN_BLOB_PX = 6         # in stride-grid pixels
MIN_BLOB_FULL = 20      # in full-resolution pixels
CUBE_MIN_PX = 3


def classify_color(r, g, b):
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx < 90 or mx - mn < 70:
        return None
    d = float(mx - mn)
    if mx == r:
        hue = 60.0 * (((g - b) / d) % 6.0)
    elif mx == g:
        hue = 60.0 * ((b - r) / d + 2.0)
    else:
        hue = 60.0 * ((r - g) / d + 4.0)
    sat = d / float(mx)
    if sat < 0.6:
        return None
    if hue < 10.0 or hue >= 340.0:
        # the wooden table is orange (hue ~20-30); red cube has g,b both tiny
        if g < 0.45 * r and b < 0.45 * r and abs(g - b) < 0.25 * r:
            return "red"
        return None
    if 45.0 <= hue < 70.0:
        return "yellow"
    if 85.0 <= hue < 160.0:
        return "green"
    if 170.0 <= hue < 200.0:
        return "cyan"
    if 200.0 <= hue < 260.0:
        return "blue"
    if 265.0 <= hue < 330.0:
        return "purple"
    return None


def is_grey(r, g, b):
    mn = min(r, g, b)
    return mn >= GREY_MIN and max(r, g, b) - mn <= GREY_SPREAD


def frame_pixels(rows, stride, bg):
    """Return (grey_set, color_points) on the stride grid. bg: set of (gu, gv) to ignore."""
    grey = set()
    colors = {}
    h = len(rows)
    w = len(rows[0])
    gv = 0
    for v in range(0, h, stride):
        row = rows[v]
        gu = 0
        for u in range(0, w, stride):
            px = row[u]
            r = px[0]
            g = px[1]
            b = px[2]
            mn = r if r < g else g
            if b < mn:
                mn = b
            mx = r if r > g else g
            if b > mx:
                mx = b
            if mn >= GREY_MIN and mx - mn <= GREY_SPREAD:
                if (gu, gv) not in bg:
                    grey.add((gu, gv))
            elif mx - mn >= 70:
                name = classify_color(r, g, b)
                if name is not None:
                    colors.setdefault(name, []).append((gu, gv))
            gu += 1
        gv += 1
    return grey, colors


def components(pixels, conn8=True):
    """Connected components of a set of pixels -> list of lists."""
    remaining = set(pixels)
    comps = []
    if conn8:
        nbrs = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    else:
        nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1))
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        comp = [seed]
        while stack:
            cu, cv = stack.pop()
            for nb in nbrs:
                q = (cu + nb[0], cv + nb[1])
                if q in remaining:
                    remaining.discard(q)
                    stack.append(q)
                    comp.append(q)
        comps.append(comp)
    return comps


def fine_grey(rows, coarse, stride, bg_full, pad):
    """Full-resolution neutral pixels inside the bounding box of the coarse detections."""
    out = set()
    if not coarse:
        return out
    h = len(rows)
    w = len(rows[0])
    u0 = max(0, min(p[0] for p in coarse) * stride - pad)
    u1 = min(w - 1, max(p[0] for p in coarse) * stride + stride + pad)
    v0 = max(0, min(p[1] for p in coarse) * stride - pad)
    v1 = min(h - 1, max(p[1] for p in coarse) * stride + stride + pad)
    for v in range(v0, v1 + 1):
        row = rows[v]
        for u in range(u0, u1 + 1):
            px = row[u]
            r = px[0]
            g = px[1]
            b = px[2]
            mn = r if r < g else g
            if b < mn:
                mn = b
            mx = r if r > g else g
            if b > mx:
                mx = b
            if mn >= GREY_MIN and mx - mn <= GREY_SPREAD:
                if (u, v) not in bg_full:
                    out.add((u, v))
    return out


def centroid(points):
    n = float(len(points))
    return (sum(p[0] for p in points) / n, sum(p[1] for p in points) / n)


def dist2(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def assign_rec(rows_pts, cols_pts, i, used, acc, cost, best):
    if best[0] is not None and cost >= best[0]:
        return
    if i == len(rows_pts):
        best[0] = cost
        best[1] = list(acc)
        return
    for j in range(len(cols_pts)):
        if j in used:
            continue
        used.add(j)
        acc.append(j)
        assign_rec(rows_pts, cols_pts, i + 1, used, acc, cost + dist2(rows_pts[i], cols_pts[j]), best)
        acc.pop()
        used.discard(j)


def best_assignment(rows_pts, cols_pts):
    """Brute-force min-cost injective assignment rows->cols (small sizes). Returns list of col idx."""
    best = [None, None]
    assign_rec(rows_pts, cols_pts, 0, set(), [], 0.0, best)
    return best[1]


def kmeans_split(points, centers, iters=6):
    centers = [tuple(c) for c in centers]
    for it in range(iters):
        groups = [[] for c in centers]
        for p in points:
            bi = 0
            bd = None
            for ci in range(len(centers)):
                d = dist2(p, centers[ci])
                if bd is None or d < bd:
                    bd = d
                    bi = ci
            groups[bi].append(p)
        newc = []
        for ci in range(len(centers)):
            if groups[ci]:
                newc.append(centroid(groups[ci]))
            else:
                newc.append(centers[ci])
        centers = newc
    return centers


def track_video(n_frames, get_rows, stride=TRACK_STRIDE):
    """Track containers through the conditioning video (full-resolution pixel coordinates).

    Returns dict: ok, n_containers, cube_track {color: track index}, final_px [(u, v)],
    cube_px {color: (u, v)}, start_frame, diag, history.
    """
    diag = {}
    if n_frames < 2:
        return {"ok": False, "error": "no frames"}
    # background: neutral pixels already present in the first frame (robot base, rails)
    rows0 = get_rows(0)
    grey0, colors0 = frame_pixels(rows0, stride, set())
    bg = set()
    for (gu, gv) in grey0:
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                bg.add((gu + du, gv + dv))
    bg_full = set()
    fine0 = fine_grey(rows0, grey0, stride, set(), 2)
    for (u, v) in fine0:
        for du in (-3, -2, -1, 0, 1, 2, 3):
            for dv in (-3, -2, -1, 0, 1, 2, 3):
                bg_full.add((u + du, v + dv))
    per_frame = []
    for fi in range(n_frames):
        rows = rows0 if fi == 0 else get_rows(fi)
        if rows is None:
            continue
        grey, colors = frame_pixels(rows, stride, bg)
        coarse = [c for c in components(grey) if len(c) >= MIN_BLOB_PX]
        cpts = [p for c in coarse for p in c]
        fine = fine_grey(rows, cpts, stride, bg_full, 3)
        comps = [c for c in components(fine, False) if len(c) >= MIN_BLOB_FULL]
        per_frame.append((comps, colors))
    counts = [len(pf[0]) for pf in per_frame]
    diag["blob_counts"] = counts
    start = None
    for i in range(len(counts)):
        if counts[i] > 0:
            start = i
            break
    if start is None:
        return {"ok": False, "error": "no containers seen", "diag": diag}
    # cube colours from the last container-free frame (fall back to earlier ones)
    cubes = {}
    for i in range(start - 1, -1, -1):
        colors = per_frame[i][1]
        found = {}
        for name in colors:
            comps_c = components(colors[name])
            big = max(comps_c, key=len)
            if len(big) >= CUBE_MIN_PX:
                c = centroid(big)
                found[name] = ((c[0] + 0.5) * stride, (c[1] + 0.5) * stride)
        if found:
            cubes = found
            break
    diag["cube_px"] = cubes
    # number of containers: largest blob count persisting >= 3 consecutive frames
    n = 0
    run_val = None
    run_len = 0
    for c in counts[start:]:
        if c == run_val:
            run_len += 1
        else:
            run_val = c
            run_len = 1
        if run_len >= 3 and c > n:
            n = c
    if n == 0:
        n = max(counts)
    # area cross-check: unit area = median blob area in frames showing n blobs
    unit_areas = []
    for i in range(start, len(per_frame)):
        if counts[i] == n:
            for c in per_frame[i][0]:
                unit_areas.append(len(c))
    n_area = n
    if unit_areas:
        unit_areas.sort()
        unit = float(unit_areas[len(unit_areas) // 2])
        totals = sorted(sum(len(c) for c in per_frame[i][0]) for i in range(start, len(per_frame)))
        total = float(totals[len(totals) // 2])
        n_area = int(total / unit + 0.5)
    diag["n_count"] = n
    diag["n_area"] = n_area
    if n_area > n:
        n = n_area
    if n < len(cubes):
        n = len(cubes)
    diag["n_containers"] = n
    # initial centres at cube centroids (containers drop onto cubes); extras farthest-point
    comps = per_frame[start][0]
    allpts = [p for c in comps for p in c]
    names = sorted(cubes.keys())
    init = [cubes[name] for name in names]
    while len(init) < n:
        far = None
        fd = -1.0
        for p in allpts:
            d = min(dist2(p, c) for c in init) if init else 0.0
            if d > fd:
                fd = d
                far = p
        init.append(far)
    init = init[:n]
    centers = kmeans_split(allpts, init, iters=10)
    cube_pts = [cubes[name] for name in names]
    assign = best_assignment(cube_pts, centers) if cube_pts else []
    cube_track = {}
    for k in range(len(names)):
        cube_track[names[k]] = assign[k]
    tracks = [list(c) for c in centers]
    vel = [[0.0, 0.0] for c in centers]
    history = [[tuple(c) for c in centers]]
    merges = 0
    for i in range(start + 1, len(per_frame)):
        comps = per_frame[i][0]
        if not comps:
            history.append([tuple(t) for t in tracks])
            continue
        pred = [(tracks[k][0] + vel[k][0], tracks[k][1] + vel[k][1]) for k in range(n)]
        ccent = [centroid(c) for c in comps]
        if len(comps) >= n:
            owner = best_assignment(pred, ccent)
            newpos = [ccent[owner[k]] for k in range(n)]
        else:
            owner = []
            for k in range(n):
                bj = 0
                bd = None
                for j in range(len(comps)):
                    d = min_dist2_to_comp(pred[k], comps[j], ccent[j])
                    if bd is None or d < bd:
                        bd = d
                        bj = j
                owner.append(bj)
            groups = {}
            for k in range(n):
                groups.setdefault(owner[k], []).append(k)
            newpos = [None] * n
            for j in groups:
                ks = groups[j]
                if len(ks) == 1:
                    newpos[ks[0]] = ccent[j]
                else:
                    merges += 1
                    split = kmeans_split(comps[j], [pred[k] for k in ks], iters=5)
                    for idx in range(len(ks)):
                        newpos[ks[idx]] = split[idx]
        for k in range(n):
            nv = (newpos[k][0] - tracks[k][0], newpos[k][1] - tracks[k][1])
            vel[k] = [0.5 * vel[k][0] + 0.5 * nv[0], 0.5 * vel[k][1] + 0.5 * nv[1]]
            tracks[k] = [newpos[k][0], newpos[k][1]]
        history.append([tuple(t) for t in tracks])
    diag["merge_events"] = merges
    final_px = [(t[0], t[1]) for t in tracks]
    # final-frame pixel sets per track (nearest-centre partition of the last frame's blobs)
    final_pixels = [[] for k in range(n)]
    last_comps = per_frame[-1][0]
    for comp in last_comps:
        for pnt in comp:
            bk = 0
            bd = None
            for k in range(n):
                d = dist2(pnt, final_px[k])
                if bd is None or d < bd:
                    bd = d
                    bk = k
            final_pixels[bk].append(pnt)
    return {
        "ok": True,
        "n_containers": n,
        "cube_track": cube_track,
        "final_px": final_px,
        "final_pixels": final_pixels,
        "cube_px": cubes,
        "start_frame": start,
        "diag": diag,
        "history": history,
    }


def min_dist2_to_comp(p, comp, cen):
    """Squared distance from p to the nearest pixel of a component (sampled)."""
    best = dist2(p, cen)
    step = max(1, len(comp) // 60)
    for idx in range(0, len(comp), step):
        d = dist2(p, comp[idx])
        if d < best:
            best = d
    return best

# ---------------------------------------------------------------------------
# Program body: watch the conditioning video, track which container hides each
# cube, then lift the requested container(s) in order.
# ---------------------------------------------------------------------------

CAMERA = "front"
COLOR_WORDS = ("red", "green", "blue", "yellow", "purple", "cyan")
PRE_GRASP_ABOVE_TOP = 0.08      # m above container top for the staged approach
GRASP_BELOW_TOP = 0.0125        # m below container top where the fingers close
LIFT_ABOVE_GRASP = 0.14         # m lift after grasp
PLACE_ABOVE_GRASP = 0.005       # m release height when putting a container back
TOP_BAND = 0.007                # m band below top used as the top-face point set

report = {"steps": {}, "log": []}


def log(msg):
    print(msg)
    try:
        report["log"].append(str(msg)[:400])
    except Exception:
        pass


# ------------------------- language -----------------------------------------
def parse_targets(text):
    words = []
    cur = ""
    for ch in str(text).lower():
        if ch.isalpha():
            cur += ch
        else:
            if cur:
                words.append(cur)
            cur = ""
    if cur:
        words.append(cur)
    targets = []
    for i in range(len(words)):
        if words[i] == "hiding":
            for j in range(i + 1, min(i + 4, len(words))):
                if words[j] in COLOR_WORDS:
                    targets.append(words[j])
                    break
    if not targets:
        for w in words:
            if w in COLOR_WORDS and w not in targets:
                targets.append(w)
    return targets


# ------------------------- video access -------------------------------------
def to_list(x):
    try:
        return x.tolist()
    except Exception:
        return x


def image_rows(x):
    """Interpret x as an RGB image; return rows[v][u] -> (r, g, b) ints, else None."""
    if x is None:
        return None
    try:
        if len(x) < 16:
            if len(x) not in (3, 4):
                return None
    except Exception:
        return None
    t = to_list(x)
    try:
        h = len(t)
        w = len(t[0])
        c = len(t[0][0])
    except Exception:
        return None
    try:
        if h >= 16 and w >= 16 and c in (3, 4):
            rows = t
            chw = False
        elif h in (3, 4) and w >= 16 and c >= 16:
            rows = None
            chw = True
        else:
            return None
        # scale check on a sample of pixels
        mx = 0.0
        if chw:
            for v in range(0, w, max(1, w // 8)):
                for u in range(0, c, max(1, c // 8)):
                    mx = max(mx, float(t[0][v][u]), float(t[1][v][u]), float(t[2][v][u]))
        else:
            for v in range(0, h, max(1, h // 8)):
                for u in range(0, w, max(1, w // 8)):
                    p = t[v][u]
                    mx = max(mx, float(p[0]), float(p[1]), float(p[2]))
        scale = 255.0 if mx <= 1.0 else 1.0
        if chw:
            out = []
            for v in range(w):
                out.append([(int(t[0][v][u] * scale), int(t[1][v][u] * scale), int(t[2][v][u] * scale)) for u in range(c)])
            return out
        first = rows[0][0][0]
        is_int = str(first).lstrip("-").isdigit()
        if scale != 1.0 or not is_int:
            out = []
            for row in rows:
                out.append([(int(p[0] * scale), int(p[1] * scale), int(p[2] * scale)) for p in row])
            return out
        return rows
    except Exception:
        return None


def mapping_keys(x):
    try:
        return [k for k in x.keys()]
    except Exception:
        return None


def key_rank(k):
    s = str(k).lower()
    score = 0
    if "front" in s:
        score -= 10
    if "rgb" in s or "color" in s or "image" in s or "frame" in s:
        score -= 5
    if "depth" in s or "wrist" in s or "seg" in s or "mask" in s or "hand" in s:
        score += 20
    return score


ATTR_NAMES = ("front", "rgb", "front_rgb", "cameras", "images", "image", "observation",
              "obs", "frame", "data", "color", "pixels", "rgb_image", "color_image",
              "front_image")


def child_candidates(x):
    out = []
    keys = mapping_keys(x)
    if keys is not None:
        for k in sorted(keys, key=key_rank):
            if key_rank(k) >= 20:
                continue
            try:
                out.append(x[k])
            except Exception:
                pass
    for name in ATTR_NAMES:
        try:
            c = attr_get(x, name)
            if c is not None:
                out.append(c)
        except Exception:
            pass
    return out


def find_front_rows(x, depth=0):
    rows = image_rows(x)
    if rows is not None:
        return rows
    if depth >= 4:
        return None
    for child in child_candidates(x):
        rows = find_front_rows(child, depth + 1)
        if rows is not None:
            return rows
    return None


def frame_path(x, depth=0):
    """Return the access path (list of selectors) from one frame item to its front image."""
    if image_rows(x) is not None:
        return []
    if depth >= 4:
        return None
    keys = mapping_keys(x)
    if keys is not None:
        for k in sorted(keys, key=key_rank):
            if key_rank(k) >= 20:
                continue
            try:
                child = x[k]
            except Exception:
                continue
            sub = frame_path(child, depth + 1)
            if sub is not None:
                return [("key", k)] + sub
    for name in ATTR_NAMES:
        child = None
        try:
            child = attr_get(x, name)
        except Exception:
            child = None
        if child is None:
            continue
        sub = frame_path(child, depth + 1)
        if sub is not None:
            return [("attr", name)] + sub
    return None


def attr_get(x, name):
    if name == "front":
        return x.front
    if name == "rgb":
        return x.rgb
    if name == "front_rgb":
        return x.front_rgb
    if name == "cameras":
        return x.cameras
    if name == "images":
        return x.images
    if name == "image":
        return x.image
    if name == "observation":
        return x.observation
    if name == "obs":
        return x.obs
    if name == "frame":
        return x.frame
    if name == "data":
        return x.data
    if name == "color":
        return x.color
    if name == "pixels":
        return x.pixels
    if name == "rgb_image":
        return x.rgb_image
    if name == "color_image":
        return x.color_image
    if name == "front_image":
        return x.front_image
    if name == "frames":
        return x.frames
    if name == "video":
        return x.video
    if name == "observations":
        return x.observations
    return None


def follow(x, path):
    for kind, sel in path:
        if kind == "key":
            x = x[sel]
        else:
            x = attr_get(x, sel)
    return x


def sequence_len(x):
    try:
        n = len(x)
    except Exception:
        return None
    if n < 2:
        return None
    try:
        x[0]
        x[n - 1]
    except Exception:
        return None
    return n


def locate_frame_sequence(video, depth=0):
    """Find (sequence, path) such that follow(sequence[i], path) is the front RGB of frame i."""
    if video is None or depth > 3:
        return None
    n = sequence_len(video)
    if n is not None and mapping_keys(video) is None:
        try:
            path = frame_path(video[0])
        except Exception:
            path = None
        if path is not None:
            return (video, path)
    keys = mapping_keys(video)
    children = []
    if keys is not None:
        for k in sorted(keys, key=key_rank):
            if key_rank(k) >= 20:
                continue
            try:
                children.append(video[k])
            except Exception:
                pass
    for name in ("frames", "video", "observations", "front", "images", "rgb", "front_rgb", "data"):
        try:
            c = attr_get(video, name)
            if c is not None:
                children.append(c)
        except Exception:
            pass
    for c in children:
        found = locate_frame_sequence(c, depth + 1)
        if found is not None:
            return found
    return None


def describe(x, depth=0):
    s = ""
    try:
        s = str(x)[:160]
    except Exception:
        s = "<unprintable>"
    keys = mapping_keys(x)
    if keys is not None:
        s += " keys=" + str(keys[:12])
    try:
        s += " len=" + str(len(x))
    except Exception:
        pass
    return s


def get_video():
    attempts = []
    video = None
    try:
        video = cam_robomme.get_conditioning_video()
    except Exception as exc:
        attempts.append("noarg: " + str(exc)[:200])
        try:
            video = cam_robomme.get_conditioning_video(CAMERA)
        except Exception as exc2:
            attempts.append("camarg: " + str(exc2)[:200])
            try:
                video = cam_robomme.get_conditioning_video(camera_name=CAMERA)
            except Exception as exc3:
                attempts.append("kwarg: " + str(exc3)[:200])
    report["video_attempts"] = attempts
    return video


# ------------------------- geometry helpers ---------------------------------
def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def quat_yaw_of_x_axis(q):
    w, x, y, z = q
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + w * z)
    return math.atan2(r10, r00)


def wrap_quarter(angle):
    """Wrap an angle to [-pi/4, pi/4) (square symmetry)."""
    q = math.pi / 2.0
    a = angle
    while a >= q / 2.0:
        a -= q
    while a < -q / 2.0:
        a += q
    return a


def rect_fit(xy):
    """Min-area rectangle over 1-degree steps. Returns (angle_rad, cx, cy, side_a, side_b)."""
    best = None
    for deg in range(0, 90):
        a = math.radians(deg)
        c = math.cos(a)
        s = math.sin(a)
        xs = sorted(p[0] * c + p[1] * s for p in xy)
        ys = sorted(-p[0] * s + p[1] * c for p in xy)
        lo = int((len(xs) - 1) * 0.03)
        hi = int((len(xs) - 1) * 0.97)
        wa = xs[hi] - xs[lo]
        wb = ys[hi] - ys[lo]
        area = wa * wb
        if best is None or area < best[0]:
            mx = 0.5 * (xs[hi] + xs[lo])
            my = 0.5 * (ys[hi] + ys[lo])
            cx = mx * c - my * s
            cy = mx * s + my * c
            best = (area, a, cx, cy, wa, wb)
    return (best[1], best[2], best[3], best[4], best[5])


def cloud_points(pc):
    pts = []
    try:
        raw = to_list(pc.points)
    except Exception:
        return pts
    for p in raw:
        try:
            pts.append((float(p[0]), float(p[1]), float(p[2])))
        except Exception:
            pass
    return pts


def geometry_from_xy(xy, top, n_all):
    ang, cx, cy, wa, wb = rect_fit(xy)
    return {"top_z": top, "cx": cx, "cy": cy, "yaw": ang, "sides": (wa, wb),
            "n_top": len(xy), "n": n_all}


def top_band(points):
    if len(points) < 15:
        return None, []
    zs = [p[2] for p in points]
    top = quantile(zs, 0.92)
    band = [(p[0], p[1]) for p in points if top - TOP_BAND <= p[2] <= top + 0.01]
    return top, band


def container_geometry(points):
    """Top-face based container estimate from a base-frame point cloud."""
    top, band = top_band(points)
    if top is None or len(band) < 8:
        return None
    return geometry_from_xy(band, top, len(points))


def top_clusters(points):
    """Split the top-face band into XY clusters (one per container top)."""
    top, band = top_band(points)
    if top is None or len(band) < 8:
        return []
    cell = 0.005
    grid = {}
    for p in band:
        key = (int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell)))
        grid.setdefault(key, []).append(p)
    comps = components(set(grid.keys()))
    out = []
    for comp in comps:
        xy = [p for key in comp for p in grid[key]]
        if len(xy) >= 8:
            out.append(geometry_from_xy(xy, top, len(points)))
    return out


def plausible(geo):
    if geo is None:
        return False
    wa, wb = geo["sides"]
    big = max(wa, wb)
    small = min(wa, wb)
    if small <= 0.0 or small < 0.6 * big:
        return False
    if REF_SIDE[0] is not None:
        return 0.6 * REF_SIDE[0] <= big <= 1.35 * REF_SIDE[0]
    return 0.015 <= big <= 0.065


def box_of(seg):
    try:
        b = to_list(seg.box_xyxy)
        return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    except Exception:
        return None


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


def seg_points(seg):
    try:
        pc = mask_to_point_cloud(seg, CAMERA, target_frame=BASE_FRAME)
    except Exception as exc:
        log("mask_to_point_cloud failed: " + str(exc)[:200])
        try:
            pc = mask_to_point_cloud(seg.mask, CAMERA, target_frame=BASE_FRAME)
        except Exception as exc2:
            log("mask_to_point_cloud(seg.mask) failed: " + str(exc2)[:200])
            return []
    return cloud_points(pc)


def geometry_from_seg(seg):
    return container_geometry(seg_points(seg))


REF_SIDE = [None]
TEXT_CACHE = {}
OWN_MASK_OK = [None]


def text_candidates():
    """All white-container text segmentations with their geometry (cached: scene is static)."""
    if "all" in TEXT_CACHE:
        return TEXT_CACHE["all"]
    out = []
    for prompt in ("white box", "white container"):
        try:
            found = segment_text(CAMERA, prompt)
        except Exception as exc:
            log("segment_text error " + str(exc)[:120])
            continue
        segs = seg_list(found)
        for seg in segs[:10]:
            b = box_of(seg)
            if b is None:
                continue
            pts = seg_points(seg)
            out.append({"box": b, "points": pts, "geo": container_geometry(pts), "prompt": prompt})
        if out:
            break
    TEXT_CACHE["all"] = out
    return out


def solve3(m, r):
    """Solve a 3x3 linear system by Gaussian elimination; None if singular."""
    a = [list(m[i]) + [r[i]] for i in range(3)]
    for col in range(3):
        piv = col
        for rr in range(col + 1, 3):
            if abs(a[rr][col]) > abs(a[piv][col]):
                piv = rr
        if abs(a[piv][col]) < 1e-9:
            return None
        a[col], a[piv] = a[piv], a[col]
        for rr in range(3):
            if rr != col:
                fct = a[rr][col] / a[col][col]
                for cc in range(col, 4):
                    a[rr][cc] -= fct * a[col][cc]
    return [a[i][3] / a[i][i] for i in range(3)]


def pixel_to_xy_map():
    """Affine image->table map fitted from single-container text candidates (>= 3 needed)."""
    pairs = []
    for c in text_candidates():
        if c["geo"] is not None:
            b = c["box"]
            pu = 0.5 * (b[0] + b[2])
            pv = 0.5 * (b[1] + b[3])
            dup = False
            for q in pairs:
                if abs(q[0] - pu) < 2.0 and abs(q[1] - pv) < 2.0:
                    dup = True
            if not dup:
                pairs.append((pu, pv, c["geo"]["cx"], c["geo"]["cy"]))
    if len(pairs) < 3:
        return None
    m = [[0.0] * 3 for i in range(3)]
    rx = [0.0] * 3
    ry = [0.0] * 3
    for (pu, pv, x, y) in pairs:
        f = (pu, pv, 1.0)
        for i in range(3):
            for j in range(3):
                m[i][j] += f[i] * f[j]
            rx[i] += f[i] * x
            ry[i] += f[i] * y
    cx = solve3(m, rx)
    cy = solve3(m, ry)
    if cx is None or cy is None:
        return None
    return (cx, cy)


def own_mask_points(own_pixels, hw):
    if not own_pixels or hw is None or OWN_MASK_OK[0] is False:
        return []
    h, w = hw
    rows = [[False] * w for i in range(h)]
    for (pu, pv) in own_pixels:
        if 0 <= pv < h and 0 <= pu < w:
            rows[pv][pu] = True
    pts = []
    try:
        pc = mask_to_point_cloud(rows, CAMERA, target_frame=BASE_FRAME)
        pts = cloud_points(pc)
        OWN_MASK_OK[0] = True
    except Exception as exc:
        OWN_MASK_OK[0] = False
        log("own-mask projection unsupported: " + str(exc)[:160])
    return pts


def localize_container_at(u, v, own_pixels, hw):
    """Segment the container under image pixel (u, v) and estimate its geometry."""
    clouds = []
    hint = None
    own = own_mask_points(own_pixels, hw)
    if own:
        g = container_geometry(own)
        clouds.append(own)
        if g is not None:
            hint = (g["cx"], g["cy"])
        if plausible(g):
            g["source"] = "own_mask"
            return g
    plaus = []
    try:
        segs = seg_list(segment_points(CAMERA, [[float(u), float(v)]]))
    except Exception as exc:
        log("segment_points error " + str(exc)[:120])
        segs = []
    for seg in segs[:3]:
        b = box_of(seg)
        if b is not None and not (b[0] - 2 <= u <= b[2] + 2 and b[1] - 2 <= v <= b[3] + 2):
            continue
        pts = seg_points(seg)
        if not pts:
            continue
        clouds.append(pts)
        g = container_geometry(pts)
        if plausible(g):
            g["source"] = "points"
            plaus.append((0, 0.0, g))
    for c in text_candidates():
        b = c["box"]
        if not (b[0] - 1 <= u <= b[2] + 1 and b[1] - 1 <= v <= b[3] + 1):
            continue
        clouds.append(c["points"])
        if plausible(c["geo"]):
            d = math.sqrt((0.5 * (b[0] + b[2]) - u) ** 2 + (0.5 * (b[1] + b[3]) - v) ** 2)
            g = dict(c["geo"])
            g["source"] = "text:" + c["prompt"]
            plaus.append((1, d, g))
    if hint is None:
        amap = pixel_to_xy_map()
        if amap is not None:
            ax, ay = amap
            hint = (ax[0] * u + ax[1] * v + ax[2], ay[0] * u + ay[1] * v + ay[2])
    if plaus:
        best_i = 0
        best_key = None
        for i in range(len(plaus)):
            item = plaus[i]
            if hint is not None:
                key = ((item[2]["cx"] - hint[0]) ** 2 + (item[2]["cy"] - hint[1]) ** 2, 0.0)
            else:
                key = (float(item[0]), item[1])
            if best_key is None or key < best_key:
                best_key = key
                best_i = i
        return plaus[best_i][2]
    # merged masks: split the top faces into per-container clusters
    best = None
    for pts in clouds:
        for g in top_clusters(pts):
            if not plausible(g):
                continue
            if hint is not None:
                score = (g["cx"] - hint[0]) ** 2 + (g["cy"] - hint[1]) ** 2
            else:
                score = -float(g["n_top"])
            if best is None or score < best[0]:
                g["source"] = "cluster"
                best = (score, g)
    if best is not None:
        return best[1]
    for pts in clouds:
        g = container_geometry(pts)
        if g is not None:
            g["source"] = "unchecked"
            return g
    return None


# ------------------------- robot helpers ------------------------------------
def gripper_value():
    try:
        st = get_robot_state()
    except Exception:
        return None
    for which in range(4):
        try:
            if which == 0:
                g = st.gripper_positions["primary"]
            elif which == 1:
                g = st.grippers["primary"]
            elif which == 2:
                g = st.gripper_position
            else:
                g = st.gripper_state["primary"]
            g = to_list(g)
            try:
                return float(g)
            except Exception:
                return float(g[0])
        except Exception:
            pass
    return None


def count_steps(res):
    try:
        return int(res.steps_executed)
    except Exception:
        return 0


TOTAL_STEPS = [0]


def move(pose_xyz, quat, label, tol=0.01, max_steps=200):
    pose = Pose(tuple(float(c) for c in pose_xyz), tuple(float(c) for c in quat), POSE_FRAME)
    res = None
    try:
        res = move_to_pose(pose, tolerance=tol, max_steps=max_steps)
    except Exception as exc:
        log(label + " move exception " + str(exc)[:200])
        return False
    n = count_steps(res)
    TOTAL_STEPS[0] += n
    ok = False
    try:
        ok = bool(res.ok)
    except Exception:
        ok = False
    if not ok:
        err = ""
        try:
            err = str(res.error)[:200]
        except Exception:
            pass
        log(label + " not ok steps=" + str(n) + " err=" + err)
        if n == 0 and "max_steps" in err:
            # the plan was longer than the cap: allow a longer execution once
            try:
                res1 = move_to_pose(pose, tolerance=tol, max_steps=2 * max_steps)
                n1 = count_steps(res1)
                TOTAL_STEPS[0] += n1
                n += n1
                ok = bool(res1.ok)
                log(label + " longer retry ok=" + str(ok) + " steps=" + str(n1))
            except Exception as exc:
                log(label + " longer retry exception " + str(exc)[:200])
        if n == 0 and not ok:
            # nothing moved: retry once with a planned transit
            try:
                res2 = move_to_pose(pose, tolerance=tol, max_steps=max_steps,
                                    strategy=MotionStrategy(trajectory_planner="curobo"))
                TOTAL_STEPS[0] += count_steps(res2)
                ok = bool(res2.ok)
                log(label + " curobo retry ok=" + str(ok))
            except Exception as exc:
                log(label + " curobo retry exception " + str(exc)[:200])
    report["steps"][label] = n
    return ok


def grasp_quat(yaw_target):
    """Rotate the home (downward) orientation about base z to align fingers with the box."""
    delta = wrap_quarter(yaw_target - HOME_YAW)
    half = 0.5 * delta
    qz = (math.cos(half), 0.0, 0.0, math.sin(half))
    return quat_mul(qz, HOME_QUAT)


def pick_container(geo, label):
    q = grasp_quat(geo["yaw"])
    top = geo["top_z"]
    cx = geo["cx"]
    cy = geo["cy"]
    grasp_z = top - GRASP_BELOW_TOP
    try:
        open_gripper()
    except Exception as exc:
        log("open_gripper exception " + str(exc)[:120])
    g_open = gripper_value()
    move((cx, cy, top + PRE_GRASP_ABOVE_TOP), q, label + "_pre", tol=0.015, max_steps=250)
    move((cx, cy, grasp_z), q, label + "_descend", tol=0.008, max_steps=150)
    try:
        cres = close_gripper()
        TOTAL_STEPS[0] += count_steps(cres)
    except Exception as exc:
        log("close_gripper exception " + str(exc)[:120])
    g = gripper_value()
    log(label + " gripper after close=" + str(g))
    held = True
    empty_below = None
    if g_open is not None and g_open > 0.0:
        empty_below = 0.15 * g_open
    if g is not None and empty_below is not None and g < empty_below:
        held = False
        # missed: open, go a little lower once
        log(label + " grasp looks empty; retrying lower")
        try:
            open_gripper()
        except Exception:
            pass
        move((cx, cy, grasp_z - 0.008), q, label + "_redescend", tol=0.008, max_steps=120)
        try:
            close_gripper()
        except Exception:
            pass
        g = gripper_value()
        log(label + " gripper after re-close=" + str(g))
        held = g is None or g >= empty_below
    move((cx, cy, grasp_z + LIFT_ABOVE_GRASP), q, label + "_lift", tol=0.015, max_steps=200)
    return {"held": held, "grasp_z": grasp_z, "q": q, "cx": cx, "cy": cy}


def put_back(info, label):
    q = info["q"]
    move((info["cx"], info["cy"], info["grasp_z"] + PLACE_ABOVE_GRASP), q, label + "_lower",
         tol=0.01, max_steps=200)
    try:
        open_gripper()
    except Exception as exc:
        log("open_gripper exception " + str(exc)[:120])
    move((info["cx"], info["cy"], info["grasp_z"] + PRE_GRASP_ABOVE_TOP + GRASP_BELOW_TOP), q,
         label + "_retreat", tol=0.015, max_steps=150)


SEQ = [None]
FPATH = [None]


def get_rows(i):
    try:
        return image_rows(follow(SEQ[0][i], FPATH[0]))
    except Exception:
        return None


# ------------------------- main ---------------------------------------------
STATE0 = get_robot_state()
BASE_FRAME = STATE0.base_frame
EE_POSE0 = STATE0.end_effector_poses["primary"]
EE_FRAME = EE_POSE0.frame
POSE_FRAME = BASE_FRAME
HOME_QUAT = tuple(float(c) for c in to_list(EE_POSE0.quaternion_wxyz))
# the grasp needs the tool z axis pointing down; fall back to a canonical downward
# orientation (180 deg about x) when the start orientation is tilted
qw, qx, qy, qz0 = HOME_QUAT
tool_z_down = 1.0 - 2.0 * (qx * qx + qy * qy)
report["home_tool_z"] = round(tool_z_down, 3)
if tool_z_down > -0.9:
    HOME_QUAT = (0.0, 1.0, 0.0, 0.0)
HOME_YAW = quat_yaw_of_x_axis(HOME_QUAT)

language = get_task_context().language
targets = parse_targets(language)
report["language"] = language
report["targets"] = targets
report["base_frame"] = str(BASE_FRAME)
report["ee_frame"] = str(EE_FRAME)
log("task: " + str(language) + " targets=" + str(targets))
try:
    report["controller"] = str(cam_robomme.get_controller_metadata())[:600]
except Exception as exc:
    report["controller"] = "error " + str(exc)[:200]

# --- 1. read the conditioning video and track the containers -----------------
track = None
video = get_video()
report["video_desc"] = describe(video)
log("video: " + report["video_desc"])
found_seq = None
try:
    found_seq = locate_frame_sequence(video)
except Exception as exc:
    log("locate_frame_sequence exception " + str(exc)[:200])
if found_seq is not None:
    SEQ[0], FPATH[0] = found_seq
    seq = SEQ[0]
    fpath = FPATH[0]
    n_frames = len(seq)
    report["video_frames"] = n_frames
    report["frame_path"] = str(fpath)
    try:
        report["frame0_desc"] = describe(seq[0])
    except Exception:
        pass

    rows_last = get_rows(n_frames - 1)
    if rows_last is not None:
        report["frame_hw"] = (len(rows_last), len(rows_last[0]))
    try:
        track = track_video(n_frames, get_rows)
    except Exception as exc:
        log("track_video exception " + str(exc)[:300])
        track = None
else:
    log("could not locate a frame sequence in the conditioning video")

if track is not None and track.get("ok"):
    report["track"] = {
        "n_containers": track["n_containers"],
        "cube_track": track["cube_track"],
        "final_px": [(round(p[0], 1), round(p[1], 1)) for p in track["final_px"]],
        "cube_px": track["cube_px"],
        "start_frame": track["start_frame"],
        "merges": track["diag"].get("merge_events"),
        "n_count": track["diag"].get("n_count"),
        "n_area": track["diag"].get("n_area"),
    }
    log("track: " + str(report["track"]))
else:
    if track is not None:
        report["track_error"] = str(track.get("error"))
    log("tracking unavailable: " + str(report.get("track_error")))

# pixel scale between video frames and the live camera (normally identical)
scale_u = 1.0
scale_v = 1.0
try:
    obs = get_observation([CAMERA])
    live = find_front_rows(obs)
    if live is not None and report.get("frame_hw") is not None:
        hv, wv = report["frame_hw"]
        scale_v = float(len(live)) / float(hv)
        scale_u = float(len(live[0])) / float(wv)
        report["live_hw"] = (len(live), len(live[0]))
except Exception as exc:
    log("live observation read failed " + str(exc)[:160])

# --- 2. localize each requested container before the arm enters the view ----
cands0 = text_candidates()
sides0 = sorted(max(c["geo"]["sides"]) for c in cands0 if plausible(c["geo"]))
if sides0:
    REF_SIDE[0] = sides0[len(sides0) // 2]
report["text_candidates"] = len(cands0)
report["ref_side"] = REF_SIDE[0]
plan = []
used_tracks = []
track_ok = track is not None and track.get("ok")
hw_live = report.get("live_hw") or report.get("frame_hw")
same_res = abs(scale_u - 1.0) < 1e-6 and abs(scale_v - 1.0) < 1e-6
for color in targets:
    pix = None
    kk = None
    if track_ok and color in track["cube_track"]:
        kk = track["cube_track"][color]
    elif track_ok:
        # colour not seen in the video: take a container not assigned to any seen cube
        for k in range(len(track["final_px"])):
            if k not in used_tracks and k not in track["cube_track"].values():
                kk = k
                break
    geo = None
    if kk is not None:
        used_tracks.append(kk)
        p = track["final_px"][kk]
        pix = (p[0] * scale_u, p[1] * scale_v)
        own = track["final_pixels"][kk] if same_res else []
        try:
            geo = localize_container_at(pix[0], pix[1], own, hw_live)
        except Exception as exc:
            log("localize exception " + str(exc)[:300])
            geo = None
    if geo is None:
        # no tracking: fall back to a plausible white container not chosen already
        for c in cands0:
            if not plausible(c["geo"]):
                continue
            taken = False
            for (pc_color, pgeo, pentry) in plan:
                if pgeo is not None and (pgeo["cx"] - c["geo"]["cx"]) ** 2 + (pgeo["cy"] - c["geo"]["cy"]) ** 2 < 0.02 ** 2:
                    taken = True
            if taken:
                continue
            geo = dict(c["geo"])
            geo["source"] = "untracked"
            break
    entry = {"color": color, "pixel": pix, "track": kk}
    if geo is not None:
        entry["geo"] = {"top_z": round(geo["top_z"], 4), "cx": round(geo["cx"], 4),
                        "cy": round(geo["cy"], 4), "yaw_deg": round(math.degrees(geo["yaw"]), 1),
                        "sides": (round(geo["sides"][0], 4), round(geo["sides"][1], 4)),
                        "n_top": geo["n_top"], "source": geo.get("source")}
    log("target " + color + ": " + str(entry))
    plan.append((color, geo, entry))
report["plan"] = [e for (c, g, e) in plan]

# --- 3. pick the containers in order ------------------------------------------
report["picks"] = []
for idx in range(len(plan)):
    color, geo, entry = plan[idx]
    if geo is None:
        log("no geometry for " + color + "; skipping")
        report["picks"].append({"color": color, "skipped": True})
        continue
    try:
        info = pick_container(geo, "pick" + str(idx))
    except Exception as exc:
        log("pick exception " + str(exc)[:300])
        report["picks"].append({"color": color, "error": str(exc)[:200]})
        break
    report["picks"].append({"color": color, "held": info["held"]})
    if idx < len(plan) - 1:
        try:
            put_back(info, "place" + str(idx))
        except Exception as exc:
            log("put_back exception " + str(exc)[:300])
            break

report["total_steps"] = TOTAL_STEPS[0]
result = report
