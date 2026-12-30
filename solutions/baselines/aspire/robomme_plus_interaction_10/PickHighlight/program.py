# PickHighlight v07: v06 + cube pixels found by height above the table (depth) instead of hue contrast with the table, so table-coloured cubes are tracked too.
import math

# ----------------------------------------------------------------------------- perception library
# Pure-Python cube tracker (no imports beyond math).  Concatenated into the robot programs and
# also exec'd by tools/offline_track.py against recorded frames.
#
# Cube pixels: saturated pixels whose hue is far from the table's hue (table hue measured from the
# image itself, so this does not assume a cube colour).  Tracks: one per cube, updated every frame
# by assigning each cube pixel to the nearest predicted track centre (hue breaks ties).

PER = {
    "table_hue": None,
    "white_thr": 205,
    "tracks": [],
    "frame": 0,
    "ref": None,          # reference rows (first frame) for highlight change detection
    "img_w": 256,
    "img_h": 256,
    "motion_hist": [],    # per-frame max displacement of well-visible tracks
}

SAT_MIN = 0.12
HUE_GAP = 32.0
HUE_SCALE = 25.0   # degrees of hue difference that cost as much as one track radius


def hue_of(r, g, b):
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
    c = mx - mn
    if mx < 40 or c < 16 or c < SAT_MIN * mx:
        return -1.0
    if mx == r:
        h = 60.0 * (((g - b) / float(c)) % 6.0)
    elif mx == g:
        h = 60.0 * ((b - r) / float(c) + 2.0)
    else:
        h = 60.0 * ((r - g) / float(c) + 4.0)
    return h


def hue_dist(a, b):
    d = abs(a - b) % 360.0
    return d if d <= 180.0 else 360.0 - d


def estimate_table(rows):
    """Table hue and brightness from the lower third of the image (table fills it in this view)."""
    h = len(rows)
    w = len(rows[0])
    hues = []
    mins = []
    for y in range(int(h * 0.62), h, 3):
        row = rows[y]
        for x in range(0, w, 3):
            px = row[x]
            hh = hue_of(px[0], px[1], px[2])
            if hh >= 0:
                hues.append(hh)
            mins.append(min(px[0], px[1], px[2]))
    hues.sort()
    mins.sort()
    th = hues[len(hues) // 2] if hues else 40.0
    m99 = mins[int(0.995 * (len(mins) - 1))] if mins else 180
    PER["table_hue"] = th
    PER["white_thr"] = max(195, min(240, m99 + 30))
    return th


def is_cube_px(px):
    hh = hue_of(px[0], px[1], px[2])
    if hh < 0:
        return -1.0
    if hue_dist(hh, PER["table_hue"]) < HUE_GAP:
        return -1.0
    return hh


def fg_hue(px, u, v):
    """Hue of a cube pixel, -1 otherwise.  With depth: anything 1.2-16 cm above the table that is
    not grey/white/black (the robot, the button and the highlight discs are unsaturated).
    Without depth: saturated pixels whose hue differs from the table's."""
    D = PER.get("depth")
    kz = PER.get("kz")
    if D is None or kz is None:
        return is_cube_px(px)
    d = D[v][u]
    if d <= 0.05 or d > 5.0:
        return -1.0
    hgt = d * kz[v][u] + PER["kz_t"] - PER["table_z"]
    if hgt < 0.012 or hgt > 0.16:
        return -1.0
    r = px[0]
    g = px[1]
    b = px[2]
    mx = max(r, g, b)
    mn = min(r, g, b)
    c = mx - mn
    if mx < 30 or c < 20 or c < 0.12 * mx:
        return -1.0
    if mx == r:
        return 60.0 * (((g - b) / float(c)) % 6.0)
    if mx == g:
        return 60.0 * ((b - r) / float(c) + 2.0)
    return 60.0 * ((r - g) / float(c) + 4.0)


def set_depth(rows, table_z):
    """Install the current depth image (metres, rows of floats) for fg_hue."""
    if rows is None:
        PER["depth"] = None
        return
    try:
        float(rows[0][0])
    except Exception:
        rows = [[float(c[0]) for c in row] for row in rows]
    PER["depth"] = rows
    PER["table_z"] = table_z
    if PER.get("kz") is None and CAMM["R"] is not None:
        R = CAMM["R"]
        h = len(rows)
        w = len(rows[0])
        kz = []
        for v in range(h):
            a = R[2][1] * (v - CAMM["cy"]) / CAMM["fy"] + R[2][2]
            kz.append([R[2][0] * (u - CAMM["cx"]) / CAMM["fx"] + a for u in range(w)])
        PER["kz"] = kz
        PER["kz_t"] = CAMM["t"][2]


def is_white(px):
    mn = min(px[0], px[1], px[2])
    mx = max(px[0], px[1], px[2])
    return mn >= PER["white_thr"] and mx - mn < 30


def circ_mean(hs):
    sx = 0.0
    sy = 0.0
    for h in hs:
        sx += math.cos(math.radians(h))
        sy += math.sin(math.radians(h))
    a = math.degrees(math.atan2(sy, sx))
    return a % 360.0


def components(rows, x0, y0, x1, y1, min_size):
    """Connected components (4-neighbour) of cube pixels inside a box; returns lists of (x,y,h)."""
    w = x1 - x0
    h = y1 - y0
    lab = [[-2.0] * w for k in range(h)]
    for yy in range(h):
        row = rows[y0 + yy]
        lr = lab[yy]
        for xx in range(w):
            lr[xx] = fg_hue(row[x0 + xx], x0 + xx, y0 + yy)
    seen = [[False] * w for k in range(h)]
    comps = []
    for yy in range(h):
        for xx in range(w):
            if seen[yy][xx] or lab[yy][xx] < 0:
                continue
            stack = [(xx, yy)]
            seen[yy][xx] = True
            pts = []
            while stack:
                cx, cy = stack.pop()
                pts.append((cx + x0, cy + y0, lab[cy][cx]))
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if 0 <= nx < w and 0 <= ny < h and not seen[ny][nx] and lab[ny][nx] >= 0:
                        seen[ny][nx] = True
                        stack.append((nx, ny))
            if len(pts) >= min_size:
                comps.append(pts)
    return comps


def kmeans_split(pts, k):
    """Split one blob into k clusters on (x, y, hue) - farthest-point init, a few Lloyd steps."""
    centres = [(pts[0][0], pts[0][1])]
    sx = sum(p[0] for p in pts) / float(len(pts))
    sy = sum(p[1] for p in pts) / float(len(pts))
    far = pts[0]
    fd = -1.0
    for p in pts:
        dd = (p[0] - sx) ** 2 + (p[1] - sy) ** 2
        if dd > fd:
            fd = dd
            far = p
    centres = [(far[0], far[1])]
    while len(centres) < k:
        best = None
        bd = -1.0
        for p in pts:
            d = min((p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 for c in centres)
            if d > bd:
                bd = d
                best = p
        centres.append((best[0], best[1]))
    groups = []
    for it in range(8):
        groups = [[] for c in centres]
        for p in pts:
            bi = 0
            bd = None
            for i, c in enumerate(centres):
                d = (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2
                if bd is None or d < bd:
                    bd = d
                    bi = i
            groups[bi].append(p)
        newc = []
        for i, g in enumerate(groups):
            if g:
                newc.append((sum(p[0] for p in g) / float(len(g)), sum(p[1] for p in g) / float(len(g))))
            else:
                newc.append(centres[i])
        centres = newc
    return [g for g in groups if g]


def make_track(pts, ident):
    n = len(pts)
    cx = sum(p[0] for p in pts) / float(n)
    cy = sum(p[1] for p in pts) / float(n)
    return {
        "id": ident,
        "x": cx,
        "y": cy,
        "vx": 0.0,
        "vy": 0.0,
        "area0": float(n),
        "area": float(n),
        "r": math.sqrt(n / math.pi),
        "hue": circ_mean([p[2] for p in pts]),
        "vis": 1.0,
        "hl": 0.0,         # best highlight score seen
        "hl_now": 0.0,
        "held": False,
        "picked": False,
        "pts": pts,
        "lost": 0,
    }


def init_tracks(rows):
    h = len(rows)
    w = len(rows[0])
    PER["img_h"] = h
    PER["img_w"] = w
    estimate_table(rows)
    comps = components(rows, 0, 0, w, h, 25)
    if not comps:
        PER["tracks"] = []
        return []
    areas = sorted(len(c) for c in comps)
    # typical single-cube area: median of the components (most are single cubes)
    single = float(areas[len(areas) // 2])
    if len(areas) >= 3:
        single = float(areas[(len(areas) - 1) // 2])
    tracks = []
    small = float(areas[len(areas) // 4])
    r_single = math.sqrt(small / math.pi)
    PER["r_single"] = r_single
    for c in comps:
        k = int(math.floor(len(c) / small + 0.5))
        if k < 1:
            k = 1
        if k > 4:
            k = 4
        groups = [c]
        while k > 1:
            gs = [g for g in kmeans_split(c, k) if len(g) >= 15]
            if len(gs) == k and min_sep(gs) >= 1.5 * r_single:
                groups = gs
                break
            k -= 1
        for g in groups:
            tracks.append(make_track(g, len(tracks)))
    PER["tracks"] = tracks
    PER["ref"] = rows
    PER["single_area"] = single
    return tracks


def roi_box(tracks, margin):
    if not tracks:
        return (0, 0, PER["img_w"], PER["img_h"])
    x0 = min(t["x"] - 2.5 * t["r"] for t in tracks) - margin
    x1 = max(t["x"] + 2.5 * t["r"] for t in tracks) + margin
    y0 = min(t["y"] - 2.5 * t["r"] for t in tracks) - margin
    y1 = max(t["y"] + 2.5 * t["r"] for t in tracks) + margin
    return (max(0, int(x0)), max(0, int(y0)), min(PER["img_w"], int(x1) + 1), min(PER["img_h"], int(y1) + 1))


def update_tracks(rows, want_highlight=False, row_offset=0, held_px=None, exclude=None):
    """Advance every track by one frame.  rows may be a horizontal band starting at row_offset.
    held_px: image position of the gripper-held cube (its track follows the gripper).
    exclude: image points near which track motion is not counted (the arm)."""
    tracks = PER["tracks"]
    PER["frame"] += 1
    if not tracks:
        return 0.0
    x0, y0, x1, y1 = roi_box(tracks, 6)
    hb = len(rows)
    preds = []
    for t in tracks:
        if t["held"] and held_px is not None:
            preds.append((held_px[0], held_px[1]))
        else:
            preds.append((t["x"] + t["vx"], t["y"] + t["vy"]))
    assigned = [[] for t in tracks]
    whites = [0 for t in tracks]
    ref = PER["ref"]
    for y in range(y0, y1):
        ry = y - row_offset
        if ry < 0 or ry >= hb:
            continue
        row = rows[ry]
        for x in range(x0, x1):
            px = row[x]
            hh = fg_hue(px, x, y)
            if hh < 0:
                if want_highlight and is_white(px):
                    refpx = ref[y][x] if ref is not None else None
                    if refpx is None or not is_white(refpx):
                        # nearest track (normalised distance) within 2.6 radii
                        bi = -1
                        bd = 6.8
                        for i in range(len(tracks)):
                            p = preds[i]
                            d = ((x - p[0]) ** 2 + (y - p[1]) ** 2) / (tracks[i]["r"] ** 2)
                            if d < bd:
                                bd = d
                                bi = i
                        if bi >= 0:
                            whites[bi] += 1
                continue
            bi = -1
            bd = None
            for i in range(len(tracks)):
                t = tracks[i]
                p = preds[i]
                dd = ((x - p[0]) ** 2 + (y - p[1]) ** 2) / (t["r"] ** 2)
                if dd > 4.0:
                    continue
                hd = hue_dist(hh, t["hue"]) / HUE_SCALE
                c = dd + hd * hd
                if bd is None or c < bd:
                    bd = c
                    bi = i
            if bi >= 0:
                assigned[bi].append((x, y, hh))
    # second pass: recompute centres, re-assign pixels once against the new centres
    allpts = []
    for lst in assigned:
        allpts.extend(lst)
    centres = []
    for i, t in enumerate(tracks):
        lst = assigned[i]
        if t["held"] and held_px is not None:
            centres.append(preds[i])
        elif len(lst) >= 0.3 * t["area0"]:
            centres.append((sum(p[0] for p in lst) / float(len(lst)), sum(p[1] for p in lst) / float(len(lst))))
        else:
            centres.append(preds[i])
    assigned2 = [[] for t in tracks]
    for p in allpts:
        bi = -1
        bd = None
        for i in range(len(tracks)):
            t = tracks[i]
            c0 = centres[i]
            dd = ((p[0] - c0[0]) ** 2 + (p[1] - c0[1]) ** 2) / (t["r"] ** 2)
            if dd > 4.0:
                continue
            hd = hue_dist(p[2], t["hue"]) / HUE_SCALE
            c = dd + hd * hd
            if bd is None or c < bd:
                bd = c
                bi = i
        if bi >= 0:
            assigned2[bi].append(p)
    maxmove = 0.0
    for i, t in enumerate(tracks):
        lst = assigned2[i]
        n = len(lst)
        t["area"] = float(n)
        t["vis"] = n / t["area0"] if t["area0"] > 0 else 0.0
        if t["held"] and held_px is not None:
            t["vx"] = 0.0
            t["vy"] = 0.0
            t["x"] = held_px[0]
            t["y"] = held_px[1]
            if n >= 8:
                t["pts"] = lst
            continue
        near_arm = False
        if exclude:
            for e in exclude:
                if e is not None and abs(e[0] - t["x"]) < 26 and abs(e[1] - t["y"]) < 26:
                    near_arm = True
                    break
        if n >= 0.3 * t["area0"] and n >= 8:
            nx = sum(p[0] for p in lst) / float(n)
            ny = sum(p[1] for p in lst) / float(n)
            dx = nx - t["x"]
            dy = ny - t["y"]
            if t["vis"] >= 0.75 and not t["held"] and not near_arm:
                mv = math.sqrt(dx * dx + dy * dy)
                if mv > maxmove:
                    maxmove = mv
            t["vx"] = 0.5 * t["vx"] + 0.5 * dx
            t["vy"] = 0.5 * t["vy"] + 0.5 * dy
            t["x"] = nx
            t["y"] = ny
            t["pts"] = lst
            t["lost"] = 0
            if t["vis"] >= 0.85 and not near_arm:
                # slowly adapt the reference area (cubes nearer the camera look bigger)
                t["area0"] = 0.9 * t["area0"] + 0.1 * n
        else:
            t["vx"] *= 0.5
            t["vy"] *= 0.5
            t["lost"] += 1
        if want_highlight:
            sc = whites[i] / max(1.0, t["area0"])
            t["hl_now"] = sc
    PER["motion_hist"].append(maxmove)
    if len(PER["motion_hist"]) > 400:
        PER["motion_hist"] = PER["motion_hist"][-400:]
    return maxmove


def track_summary():
    return [(t["id"], round(t["x"], 1), round(t["y"], 1), int(t["area"]), round(t["vis"], 2), int(t["hue"]), round(t["hl"], 2)) for t in PER["tracks"]]


# ----------------------------------------------------------------------------- 3D helpers
CAMM = {"fx": 128.0, "fy": 128.0, "cx": 128.0, "cy": 128.0, "R": None, "t": None}


def quat_to_R(q):
    w, x, y, z = q
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]


def set_camera(K, pos, quat):
    CAMM["fx"] = float(K[0][0])
    CAMM["fy"] = float(K[1][1])
    CAMM["cx"] = float(K[0][2])
    CAMM["cy"] = float(K[1][2])
    CAMM["R"] = quat_to_R([float(v) for v in quat])
    CAMM["t"] = [float(v) for v in pos]


def deproject(u, v, d):
    R = CAMM["R"]
    t = CAMM["t"]
    xc = (u - CAMM["cx"]) / CAMM["fx"] * d
    yc = (v - CAMM["cy"]) / CAMM["fy"] * d
    return (
        R[0][0] * xc + R[0][1] * yc + R[0][2] * d + t[0],
        R[1][0] * xc + R[1][1] * yc + R[1][2] * d + t[1],
        R[2][0] * xc + R[2][1] * yc + R[2][2] * d + t[2],
    )


def project(p):
    R = CAMM["R"]
    t = CAMM["t"]
    q = (p[0] - t[0], p[1] - t[1], p[2] - t[2])
    xc = R[0][0] * q[0] + R[1][0] * q[1] + R[2][0] * q[2]
    yc = R[0][1] * q[0] + R[1][1] * q[1] + R[2][1] * q[2]
    zc = R[0][2] * q[0] + R[1][2] * q[1] + R[2][2] * q[2]
    if zc <= 1e-6:
        return None
    return (CAMM["fx"] * xc / zc + CAMM["cx"], CAMM["fy"] * yc / zc + CAMM["cy"])


def pts3d(pix, depth):
    out = []
    for p in pix:
        d = depth[int(p[1])][int(p[0])]
        try:
            d = float(d)
        except Exception:
            d = float(d[0])
        if d <= 0.05 or d > 5.0:
            continue
        out.append(deproject(p[0], p[1], d))
    return out


def qtile(vals, f):
    s = sorted(vals)
    if not s:
        return 0.0
    i = int((len(s) - 1) * f)
    return s[max(0, min(len(s) - 1, i))]


def min_area_rect(xy):
    best = None
    for deg in range(0, 90, 3):
        a = math.radians(deg)
        c = math.cos(a)
        s = math.sin(a)
        us = [p[0] * c + p[1] * s for p in xy]
        vs = [-p[0] * s + p[1] * c for p in xy]
        eu = qtile(us, 0.97) - qtile(us, 0.03)
        ev = qtile(vs, 0.97) - qtile(vs, 0.03)
        if best is None or eu * ev < best[0]:
            best = (eu * ev, a, eu, ev)
    a0 = best[1]
    for k in range(-3, 4):
        a = a0 + math.radians(0.5 * k)
        c = math.cos(a)
        s = math.sin(a)
        us = [p[0] * c + p[1] * s for p in xy]
        vs = [-p[0] * s + p[1] * c for p in xy]
        eu = qtile(us, 0.97) - qtile(us, 0.03)
        ev = qtile(vs, 0.97) - qtile(vs, 0.03)
        if eu * ev < best[0]:
            best = (eu * ev, a, eu, ev)
    return best[1], best[2], best[3]


def min_sep(groups):
    cs = [(sum(p[0] for p in g) / float(len(g)), sum(p[1] for p in g) / float(len(g))) for g in groups]
    best = 1e9
    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            d = math.sqrt((cs[i][0] - cs[j][0]) ** 2 + (cs[i][1] - cs[j][1]) ** 2)
            if d < best:
                best = d
    return best


def blob_extent(pix, depth):
    if depth is None:
        P = points_for_pixels(pix)
    else:
        P = pts3d(pix, depth)
    if len(P) < 10:
        return None
    a, eu, ev = min_area_rect([(p[0], p[1]) for p in P])
    return (max(eu, ev), min(eu, ev))


def init_tracks_3d(rows, depth):
    """Like init_tracks, but splits a blob into k cubes when its 3D footprint is k cubes long."""
    h = len(rows)
    w = len(rows[0])
    PER["img_h"] = h
    PER["img_w"] = w
    estimate_table(rows)
    comps = components(rows, 0, 0, w, h, 25)
    ext = []
    for c in comps:
        ext.append(blob_extent(c, depth))
    minors = sorted(e[1] for e in ext if e is not None)
    edge = minors[len(minors) // 2] if minors else None
    PER["edge_est"] = edge
    singles = sorted(len(c) for i, c in enumerate(comps) if ext[i] is not None and edge is not None and ext[i][0] < 1.4 * edge)
    if not singles:
        singles = sorted(len(c) for c in comps)
    r_single = math.sqrt(singles[len(singles) // 2] / math.pi)
    PER["r_single"] = r_single
    tracks = []
    for i, c in enumerate(comps):
        k = 1
        if edge is not None and ext[i] is not None and edge > 0.005:
            k = int(math.floor(ext[i][0] / (edge * 1.15) + 0.5))
            if k < 1:
                k = 1
            if k > 4:
                k = 4
            # a lone blob much bigger in both directions is probably 2x2 or so: allow by area as well
        groups = [c]
        while k > 1:
            gs = [g for g in kmeans_split(c, k) if len(g) >= 15]
            if len(gs) == k and min_sep(gs) >= 1.5 * r_single:
                groups = gs
                break
            k -= 1
        for g in groups:
            tracks.append(make_track(g, len(tracks)))
    PER["tracks"] = tracks
    PER["ref"] = rows
    PER["single_area"] = sorted(t["area0"] for t in tracks)[len(tracks) // 2] if tracks else 0
    PER["blob_ext"] = [(round(e[0], 3), round(e[1], 3)) if e else None for e in ext]
    return tracks


def reacquire(rows):
    """Re-attach lost tracks to cube blobs that no visible track explains (call only when the
    arm is out of the way and nothing is moving).  Returns the list of (track id, x, y)."""
    tracks = PER["tracks"]
    lost = [t for t in tracks if t["vis"] < 0.3 and not t["held"]]
    if not lost:
        return []
    h = len(rows)
    w = len(rows[0])
    comps = components(rows, 0, 0, w, h, 25)
    vis = [t for t in tracks if t["vis"] >= 0.3]
    free = []
    for c in comps:
        cx = sum(p[0] for p in c) / float(len(c))
        cy = sum(p[1] for p in c) / float(len(c))
        claimed = 0
        for t in vis:
            if abs(t["x"] - cx) < 2.2 * t["r"] and abs(t["y"] - cy) < 2.2 * t["r"]:
                claimed += 1
        rs = PER.get("r_single", 7.0)
        n_expect = max(1, int(math.floor(len(c) / (math.pi * rs * rs) + 0.5)))
        if claimed < n_expect:
            free.append((cx, cy, c))
    out = []
    for cx, cy, c in free:
        if not lost:
            break
        best = None
        for t in lost:
            d = (t["x"] - cx) ** 2 + (t["y"] - cy) ** 2
            if best is None or d < best[0]:
                best = (d, t)
        t = best[1]
        t["x"] = cx
        t["y"] = cy
        t["vx"] = 0.0
        t["vy"] = 0.0
        t["pts"] = c
        t["vis"] = 1.0
        t["lost"] = 0
        lost = [o for o in lost if o is not t]
        out.append((t["id"], round(cx, 1), round(cy, 1)))
    return out

# ============================================================================= robot program
CAM = "front"
ARM = "primary"
LOG = []


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(LOG) < 600:
        LOG.append(text[:300])


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def qrot(q, v):
    r = qmul(qmul(q, (0.0, v[0], v[1], v[2])), (q[0], -q[1], -q[2], -q[3]))
    return (r[1], r[2], r[3])


def qz(a):
    return (math.cos(a / 2.0), 0.0, 0.0, math.sin(a / 2.0))


def wrap(a, period):
    return (a + period / 2.0) % period - period / 2.0


def nlerp(q0, q1, f):
    d = sum(q0[i] * q1[i] for i in range(4))
    s = 1.0 if d >= 0 else -1.0
    q = [q0[i] * (1 - f) + s * q1[i] * f for i in range(4)]
    n = math.sqrt(sum(v * v for v in q))
    return tuple(v / n for v in q)


def qangle(q0, q1):
    d = abs(sum(q0[i] * q1[i] for i in range(4)))
    d = min(1.0, d)
    return 2.0 * math.acos(d)


S = {
    "t": 0,
    "terminated": False,
    "q": None,          # last commanded joints
    "pos": None,        # last commanded TCP position
    "quat": None,       # last commanded TCP orientation
    "grip": 1.0,
    "hl_phase": False,
    "moving_run": 0,
    "still_run": 0,
    "in_event": False,
    "events": [],       # [start, end, clean]
    "parked": True,
    "held_id": None,
    "max_steps": 1500,
    "cmd_mode": None,
}


def to_list(a):
    try:
        return a.tolist()
    except Exception:
        return [list(r) for r in a]


def cam_of(obs):
    cams = obs.cameras
    return cams[CAM]


def robot_ee():
    st = get_robot_state()
    p = st.end_effector_poses[ARM]
    return [float(v) for v in p.position], st


def gripper_pos(st):
    try:
        return float(st.gripper_positions[ARM])
    except Exception:
        return None


def make_cmd(q, g):
    try:
        cmd = ArmCommand("joint_position", list(q), gripper_position=float(g), embodiment=EMB)
    except Exception:
        cmd = ArmCommand("joint_position", list(q), gripper_position=float(g))
    return RobotAction(arms={ARM: cmd})


def arm_exclusion():
    pts = []
    if S["pos"] is None or CAMM["R"] is None:
        return pts
    p = S["pos"]
    for dz in (0.0, 0.06, 0.14, 0.24):
        pts.append(project((p[0], p[1], p[2] + dz)))
    # the arm links run back toward the base
    for f in (0.25, 0.5):
        pts.append(project((p[0] * (1 - f), p[1] * (1 - f), p[2] + 0.1 + 0.2 * f)))
    return pts


def held_pixel():
    if S["held_id"] is None:
        return None
    ee, st = robot_ee()
    return project((ee[0], ee[1], ee[2] + 0.012))


def perceive(obs=None):
    if obs is None:
        obs = get_observation([CAM])
    cam = cam_of(obs)
    rows = to_list(cam.rgb)
    if DEPTH["mode"] == "attr":
        try:
            set_depth(depth_rows(cam), TABLE["z"])
        except Exception as exc:
            log("depth update failed", str(exc)[:150])
            set_depth(None, 0.0)
    mv = update_tracks(rows, want_highlight=S["hl_phase"], held_px=held_pixel(), exclude=arm_exclusion())
    t = S["t"]
    if S["hl_phase"] and mv < 0.3:
        for tr in PER["tracks"]:
            if tr["hl_now"] > tr["hl"]:
                tr["hl"] = tr["hl_now"]
    # event bookkeeping
    if mv > 0.5:
        S["moving_run"] += 1
        S["still_run"] = 0
    else:
        if mv < 0.3:
            S["still_run"] += 1
        S["moving_run"] = 0
    if not S["in_event"] and S["moving_run"] >= (2 if S["parked"] else 3):
        S["in_event"] = True
        S["events"].append([t - 2, None, S["parked"]])
        log("t=%d event start (parked=%s)" % (t - 2, S["parked"]))
    if S["parked"] and not S["in_event"] and S["still_run"] >= 3 and S["t"] - S.get("last_reacq", -99) >= 8:
        if any(tr["vis"] < 0.3 and not tr["held"] for tr in PER["tracks"]):
            S["last_reacq"] = t
            got = reacquire(rows)
            if got:
                log("t=%d reacquired lost tracks %s" % (t, got))
    if S["in_event"] and S["still_run"] >= 3:
        S["in_event"] = False
        S["events"][-1][1] = t - 3
        S["last_end"] = t
        log("t=%d event end; tracks %s" % (t - 6, track_summary()))
    return mv


def tick(q, g, n=1):
    for k in range(n):
        if S["terminated"]:
            return False
        res = step(make_cmd(q, g))
        ok = True
        try:
            ok = bool(res.ok)
        except Exception:
            ok = True
        if not ok:
            S["step_fail"] = S.get("step_fail", 0) + 1
            err = ""
            try:
                err = str(res.error)[:300]
            except Exception:
                pass
            log("step failed (%d): %s" % (S["step_fail"], err))
            if S["step_fail"] >= 3:
                raise Exception("step() keeps failing: " + err)
            continue
        S["step_fail"] = 0
        S["t"] += 1
        S["q"] = list(q)
        S["grip"] = g
        try:
            if bool(res.terminated) or bool(res.truncated):
                S["terminated"] = True
                log("t=%d environment terminated/truncated" % S["t"])
        except Exception:
            pass
        obs = None
        try:
            obs = res.observation
            cam_of(obs).rgb
        except Exception:
            obs = None
        perceive(obs)
        if S["t"] >= S["max_steps"] - 1:
            S["terminated"] = True
    return not S["terminated"]


def make_pose(pos, quat):
    return Pose((float(pos[0]), float(pos[1]), float(pos[2])), (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])), BASE)


def ik(pos, quat, seed):
    try:
        r = solve_ik(make_pose(pos, quat), seed_joints=list(seed) if seed is not None else None)
        if bool(r.ok):
            return [float(v) for v in to_list(r.joint_positions)]
    except Exception as exc:
        log("ik raised", str(exc)[:150])
    try:
        r = solve_ik(make_pose(pos, quat))
        if bool(r.ok):
            return [float(v) for v in to_list(r.joint_positions)]
    except Exception as exc:
        log("ik raised", str(exc)[:150])
    return None


def move_lin(pos, quat, speed, label, tol=0.004, settle=6, abort=None):
    """Straight-line TCP move, IK per waypoint, one tick per waypoint; returns 'ok'|'abort'|'fail'."""
    p0 = S["pos"]
    q0 = S["quat"]
    dist = math.sqrt(sum((pos[i] - p0[i]) ** 2 for i in range(3)))
    ang = qangle(q0, quat)
    n = int(max(1, math.ceil(dist / speed), math.ceil(ang / 0.12)))
    seed = S["q"]
    for i in range(1, n + 1):
        f = i / float(n)
        # ease in/out to soften the start and stop
        fe = f * f * (3 - 2 * f) if n >= 4 else f
        p = [p0[k] + (pos[k] - p0[k]) * fe for k in range(3)]
        qq = nlerp(q0, quat, fe)
        sol = ik(p, qq, seed)
        if sol is None:
            log("[%s] IK failed at waypoint %d/%d" % (label, i, n))
            return "fail"
        seed = sol
        S["pos"] = p
        S["quat"] = qq
        if not tick(sol, S["grip"]):
            return "fail"
        if abort is not None and abort():
            log("[%s] aborted at t=%d" % (label, S["t"]))
            return "abort"
    for k in range(settle):
        ee, st = robot_ee()
        err = math.sqrt(sum((ee[i] - pos[i]) ** 2 for i in range(3)))
        if err < tol:
            break
        if not tick(S["q"], S["grip"]):
            return "fail"
    ee, st = robot_ee()
    err = math.sqrt(sum((ee[i] - pos[i]) ** 2 for i in range(3)))
    log("[%s] t=%d n=%d err=%.4f" % (label, S["t"], n, err))
    return "ok"


def set_grip(g, label, max_ticks=10):
    last = None
    for k in range(max_ticks):
        if not tick(S["q"], g):
            break
        ee, st = robot_ee()
        gp = gripper_pos(st)
        if last is not None and gp is not None and abs(gp - last) < 0.003 and k >= 2:
            break
        last = gp
    ee, st = robot_ee()
    gp = gripper_pos(st)
    log("[%s] t=%d gripper=%s" % (label, S["t"], gp))
    return gp


# ----------------------------------------------------------------------------- scheduling
def period_estimate():
    # real shuffles last a while; brief arm-induced blips do not count
    starts = [e[0] for e in S["events"] if e[1] is None or e[1] - e[0] >= 15]
    diffs = []
    for i in range(1, len(starts)):
        d = starts[i] - starts[i - 1]
        if d >= 40:
            diffs.append(d)
    if not diffs:
        return None
    pmin = float(min(diffs))
    # diffs may span several periods if a shuffle was missed; fold them back
    per = []
    for d in diffs:
        m = max(1, int(math.floor(d / pmin + 0.5)))
        per.append(d / float(m))
    per.sort()
    return per[len(per) // 2] if len(per) >= 3 else per[0]


def event_duration():
    ds = [e[1] - e[0] for e in S["events"] if e[1] is not None]
    if not ds:
        return 45
    return max(ds)


def real_events():
    out = []
    for i, e in enumerate(S["events"]):
        if e[1] is None:
            if S["in_event"] and i == len(S["events"]) - 1:
                out.append(e)
        elif e[1] - e[0] >= 15:
            out.append(e)
    return out


def next_event_start():
    P = period_estimate()
    rv = real_events()
    if P is None or not rv:
        return None
    last = rv[-1][0]
    if S["t"] - last > 2.2 * P:
        # shuffles seem to have stopped (or were missed): no prediction
        return None
    nxt = last + P
    while nxt + event_duration() < S["t"]:
        nxt += P
    return nxt


def window_left():
    """Ticks until the next predicted shuffle (None = unknown)."""
    if S["in_event"]:
        return 0
    if S.get("pred_off") is not None and S["pred_off"] == len(S["events"]):
        return None
    nxt = next_event_start()
    if nxt is None:
        return None
    return nxt - S["t"]


def wait_quiet(max_wait, label):
    """Hold at the current pose until no shuffle is in progress (and one has settled)."""
    n0 = S["t"]
    while S["in_event"] and S["t"] - n0 < max_wait and not S["terminated"]:
        tick(S["q"], S["grip"])
    return not S["in_event"]


def wait_for_event_cycle(max_wait, label):
    """Hold until a shuffle starts and finishes (or max_wait passes); returns True if one happened."""
    n0 = S["t"]
    if S["in_event"]:
        while S["in_event"] and S["t"] - n0 < max_wait and not S["terminated"]:
            tick(S["q"], S["grip"])
        return not S["in_event"]
    k0 = len(S["events"])
    while S["t"] - n0 < max_wait and not S["terminated"]:
        if len(S["events"]) > k0 and not S["in_event"]:
            return True
        tick(S["q"], S["grip"])
    return len(S["events"]) > k0 and not S["in_event"]


# ----------------------------------------------------------------------------- geometry
DEPTH = {"mode": None, "attr": None, "mask_kind": None}
DEPTH_ATTRS = ("depth", "depth_m", "depth_image", "depth_map", "depth_meters", "depth_array", "distance")


def depth_rows(cam):
    names = DEPTH_ATTRS if DEPTH["attr"] is None else (DEPTH["attr"],)
    for nm in names:
        d = None
        try:
            if nm == "depth":
                d = cam.depth
            elif nm == "depth_m":
                d = cam.depth_m
            elif nm == "depth_image":
                d = cam.depth_image
            elif nm == "depth_map":
                d = cam.depth_map
            elif nm == "depth_meters":
                d = cam.depth_meters
            elif nm == "depth_array":
                d = cam.depth_array
            else:
                d = cam.distance
        except Exception:
            d = None
        if d is None:
            try:
                d = cam[nm]
            except Exception:
                d = None
        if d is None:
            continue
        try:
            rows = to_list(d)
            if len(rows) >= 16:
                DEPTH["attr"] = nm
                return rows
        except Exception:
            pass
    return None


def points_for_pixels(pix, obs=None):
    """3D base-frame points for a set of image pixels (x, y, ...)."""
    if not pix:
        return []
    if DEPTH["mode"] in (None, "attr"):
        if obs is None:
            obs = get_observation([CAM])
        rows = depth_rows(cam_of(obs))
        if rows is not None:
            if DEPTH["mode"] is None:
                log("depth via attribute", DEPTH["attr"])
            DEPTH["mode"] = "attr"
            return pts3d(pix, rows)
        if DEPTH["mode"] is None:
            log("no depth attribute; camera repr:", str(cam_of(obs))[:400])
            DEPTH["mode"] = "mask"
    # documented path: project our own pixel mask through mask_to_point_cloud
    h = PER["img_h"]
    w = PER["img_w"]
    for kind in ((DEPTH["mask_kind"],) if DEPTH["mask_kind"] else ("bool", "int")):
        if kind == "bool":
            m = [[False] * w for k in range(h)]
            for p in pix:
                m[int(p[1])][int(p[0])] = True
        else:
            m = [[0] * w for k in range(h)]
            for p in pix:
                m[int(p[1])][int(p[0])] = 1
        try:
            pc = mask_to_point_cloud(m, CAM, target_frame=BASE)
            pts = [(float(q[0]), float(q[1]), float(q[2])) for q in to_list(pc.points)]
            if DEPTH["mask_kind"] is None:
                log("depth via own mask (%s): %d px -> %d pts" % (kind, len(pix), len(pts)))
            DEPTH["mask_kind"] = kind
            return pts
        except Exception as exc:
            log("mask_to_point_cloud(%s) failed: %s" % (kind, str(exc)[:200]))
    # last resort: SAM point prompt at the pixel centroid
    try:
        u = sum(p[0] for p in pix) / float(len(pix))
        v = sum(p[1] for p in pix) / float(len(pix))
        segs = seg_list(segment_points(CAM, [[float(u), float(v)]]))
        if segs:
            return cloud(segs[0]["mask"])
    except Exception as exc:
        log("segment_points fallback failed", str(exc)[:150])
    return []


def track_geometry(tr, obs=None):
    pix = tr["pts"]
    P = points_for_pixels(pix, obs)
    if len(P) < 12:
        return None
    zs = [p[2] for p in P]
    top = qtile(zs, 0.95)
    face = [p for p in P if p[2] > top - 0.007]
    if len(face) < 6:
        ranked = sorted([(-p[2], i) for i, p in enumerate(P)])
        face = [P[i] for nz, i in ranked[: max(6, len(P) // 4)]]
    cx = sum(p[0] for p in face) / len(face)
    cy = sum(p[1] for p in face) / len(face)
    yaw, eu, ev = min_area_rect([(p[0], p[1]) for p in face])
    edge = max(eu, ev)
    return {"x": cx, "y": cy, "top": top, "yaw": yaw, "edge": edge, "n": len(P)}


def table_height(obs):
    h = PER["img_h"]
    w = PER["img_w"]
    pix = []
    for y in range(int(h * 0.55), int(h * 0.85), 6):
        for x in range(int(w * 0.2), int(w * 0.8), 6):
            pix.append((x, y))
    P = points_for_pixels(pix, obs)
    zs = [p[2] for p in P]
    return qtile(zs, 0.5) if zs else 0.0


# ----------------------------------------------------------------------------- SAM helpers (button)
def seg_list(found):
    out = []
    try:
        if not bool(found.ok):
            return out
    except Exception:
        pass
    try:
        segs = list(found.segmentations)
    except Exception:
        segs = None
    if segs is not None:
        for s in segs:
            box = None
            try:
                box = [float(v) for v in s.box_xyxy]
            except Exception:
                try:
                    box = [float(v) for v in s.box]
                except Exception:
                    box = None
            try:
                sc = float(s.score)
            except Exception:
                sc = 0.0
            out.append({"box": box, "score": sc, "mask": s})
        return out
    try:
        masks = list(found.masks)
    except Exception:
        return out
    try:
        boxes = list(found.boxes)
    except Exception:
        boxes = [None] * len(masks)
    try:
        scores = list(found.scores)
    except Exception:
        scores = [0.0] * len(masks)
    for i in range(len(masks)):
        box = None
        try:
            box = [float(v) for v in boxes[i]]
        except Exception:
            box = None
        out.append({"box": box, "score": float(scores[i]) if scores[i] is not None else 0.0, "mask": masks[i]})
    return out


def cloud(mask_obj):
    for attempt in range(2):
        try:
            if attempt == 0:
                pc = mask_to_point_cloud(mask_obj, CAM, target_frame=BASE)
            else:
                pc = mask_to_point_cloud(mask_obj.mask, CAM, target_frame=BASE)
            pts = [(float(p[0]), float(p[1]), float(p[2])) for p in to_list(pc.points)]
            if pts:
                return pts
        except Exception as exc:
            if attempt == 1:
                log("mask_to_point_cloud failed", str(exc)[:150])
    return []


def find_button(rows0):
    best = None
    for prompt in ("button", "white button", "round button on a white base", "white box"):
        try:
            cands = seg_list(segment_text(CAM, prompt))
        except Exception as exc:
            log("segment_text failed", str(exc)[:150])
            cands = []
        log("seg '%s': %s" % (prompt, [(round(c["score"], 2), [int(v) for v in c["box"]] if c["box"] else None) for c in cands[:5]]))
        for c in cands:
            if c["box"] is None:
                continue
            bw = c["box"][2] - c["box"][0]
            bh = c["box"][3] - c["box"][1]
            if bw > 60 or bh > 60 or bw < 3 or bh < 3:
                continue
            u = int((c["box"][0] + c["box"][2]) / 2)
            v = int((c["box"][1] + c["box"][3]) / 2)
            px = rows0[min(len(rows0) - 1, max(0, v))][min(len(rows0[0]) - 1, max(0, u))]
            if is_cube_px(px) >= 0:
                continue
            # not on top of a tracked cube
            on_cube = False
            for tr in PER["tracks"]:
                if abs(tr["x"] - u) < tr["r"] * 1.2 and abs(tr["y"] - v) < tr["r"] * 1.2:
                    on_cube = True
            if on_cube:
                continue
            pts = cloud(c["mask"])
            if len(pts) < 15:
                continue
            zs = [p[2] for p in pts]
            top = qtile(zs, 0.97)
            if top - TABLE["z"] < 0.008 or top - TABLE["z"] > 0.15:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            cand = {"x": (qtile(xs, 0.05) + qtile(xs, 0.95)) / 2.0, "y": (qtile(ys, 0.05) + qtile(ys, 0.95)) / 2.0,
                    "top": top, "score": c["score"], "prompt": prompt, "box": c["box"]}
            if best is None or cand["score"] > best["score"]:
                best = cand
        if best is not None:
            break
    return best


# ----------------------------------------------------------------------------- actions
def press_button(label):
    if BUTTON is None:
        log("no button known; cannot press")
        return False
    bx, by, bt = BUTTON["x"], BUTTON["y"], BUTTON["top"]
    above = (bx, by, bt + 0.06)
    S["parked"] = False
    r = move_lin(above, HOME_QUAT, 0.03, label + "-above", tol=0.006, settle=2)
    if r == "fail":
        return False
    set_grip(0.0, label + "-close", max_ticks=3)
    move_lin((bx, by, bt + 0.012), HOME_QUAT, 0.016, label + "-pre", tol=0.005, settle=1)
    move_lin((bx, by, bt - 0.02), HOME_QUAT, 0.006, label + "-press", tol=0.003, settle=4)
    tick(S["q"], 0.0, 3)
    ee, st = robot_ee()
    log("[%s] pressed; tcp z=%.4f button top=%.4f" % (label, ee[2], bt))
    move_lin(above, HOME_QUAT, 0.025, label + "-up", tol=0.008, settle=0)
    return True


def compute_watch():
    """A low parking pose over the cube cluster whose image projection stays above every cube."""
    trs = [t for t in PER["tracks"] if not t["held"]]
    if not trs or CAMM["R"] is None:
        return list(HOME_POS)
    top_row = min(t["y"] - 2.0 * t["r"] for t in trs)
    limit = top_row - 10.0
    P = points_for_pixels([(int(t["x"]), int(t["y"])) for t in trs])
    if not P:
        return list(HOME_POS)
    mx = sum(p[0] for p in P) / len(P) - 0.05
    my = sum(p[1] for p in P) / len(P)
    z = 0.18
    while z < HOME_POS[2]:
        ok = True
        for dy in (-0.06, 0.0, 0.06):
            pp = project((mx, my + dy, z))
            if pp is None or pp[1] > limit:
                ok = False
        if ok:
            return [mx, my, z + 0.02]
        z += 0.01
    return list(HOME_POS)


def go_watch(label):
    w = compute_watch()
    r = move_lin(w, HOME_QUAT, 0.035, label, tol=0.01, settle=2)
    if r == "fail":
        r = move_lin(HOME_POS, HOME_QUAT, 0.035, label + "-home", tol=0.01, settle=2)
    S["parked"] = True
    S["watch"] = w
    return r


def seg_ticks(d, speed, settle):
    return int(math.ceil(max(0.0, d) / speed)) + settle


def dist3(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def pick_cost(frm, geo):
    pre = (geo["x"], geo["y"], geo["top"] + 0.045)
    gz = grasp_z(geo)
    w = S.get("watch") or compute_watch()
    c = seg_ticks(dist3(frm, pre), 0.04, 1) + 2
    c += seg_ticks(pre[2] - gz, 0.02, 2) + 3
    c += 2 * seg_ticks(0.08, 0.03, 0) + 1 + 1 + 3
    c += seg_ticks(0.05, 0.035, 0) + seg_ticks(dist3(pre, w), 0.035, 2) + 2
    return c


def press_cost(frm):
    if BUTTON is None:
        return 0
    above = (BUTTON["x"], BUTTON["y"], BUTTON["top"] + 0.06)
    w = S.get("watch") or compute_watch()
    return 2 * seg_ticks(dist3(frm, above), 0.03, 1) + 3 + 3 + 6 + 3 + 4 + 4


def grasp_z(geo):
    h = geo["top"] - TABLE["z"]
    return TABLE["z"] + max(0.010, 0.3 * h)


def window_ok(cost):
    """True if an action of `cost` ticks fits before the next predicted shuffle; when quiet windows
    are always shorter than the action, go right at the start of a window (best effort)."""
    wl = window_left()
    if wl is None:
        return True
    if wl >= cost:
        return True
    P = period_estimate()
    D = event_duration()
    if P is not None and P - D - 6 < cost and S["t"] - S.get("last_end", -999) <= 6:
        log("t=%d quiet windows (%d) shorter than action (%d): going at window start" % (S["t"], P - D, cost))
        return True
    return False


def grasp_quat(geo, tr):
    base = wrap(geo["yaw"] - HOME_AXIS, math.pi / 2.0)
    others = [t for t in PER["tracks"] if t is not tr]
    best = None
    for k in (0, 1, -1):
        d = base + k * math.pi / 2.0
        if abs(d) > math.radians(100):
            continue
        q = qmul(qz(d), HOME_QUAT)
        axis = qrot(q, (0.0, 1.0, 0.0))
        clr = 1.0
        for o in others:
            og = o.get("geo")
            if og is None:
                continue
            for sgn in (1.0, -1.0):
                fx = geo["x"] + sgn * (geo["edge"] / 2 + 0.02) * axis[0]
                fy = geo["y"] + sgn * (geo["edge"] / 2 + 0.02) * axis[1]
                dd = math.sqrt((fx - og["x"]) ** 2 + (fy - og["y"]) ** 2)
                clr = min(clr, dd)
        score = clr - 0.01 * abs(d)
        if best is None or (best[2] < 0.035 and clr > best[2] + 0.01):
            best = (q, d, clr)
    return best


def pick(tr):
    """One full pick of a tracked cube; returns 'picked' | 'missed' | 'abort' | 'fail'."""
    obs = get_observation([CAM])
    geo = track_geometry(tr, obs)
    if geo is None:
        log("no geometry for track", tr["id"])
        return "fail"
    edge0 = PER.get("edge_est") or geo["edge"]
    hh = geo["top"] - TABLE["z"]
    if tr["vis"] < 0.6 or geo["edge"] < 0.6 * edge0 or geo["edge"] > 1.8 * edge0 or hh < 0.5 * edge0 or hh > 1.6 * edge0:
        log("implausible target track %d vis=%.2f edge=%.3f h=%.3f (edge est %.3f); skipping for now" % (tr["id"], tr["vis"], geo["edge"], hh, edge0))
        return "skip"
    tr["geo"] = geo
    for o in PER["tracks"]:
        if o is not tr and o.get("geo") is None:
            o["geo"] = track_geometry(o, obs)
    q, d, clr = grasp_quat(geo, tr)
    h = geo["top"] - TABLE["z"]
    gz = grasp_z(geo)
    hover = geo["top"] + 0.045
    log("pick track %d at (%.3f,%.3f) top=%.3f h=%.3f edge=%.3f yaw=%.1f dyaw=%.1f clr=%.3f gz=%.3f" % (
        tr["id"], geo["x"], geo["y"], geo["top"], h, geo["edge"], math.degrees(geo["yaw"]), math.degrees(d), clr, gz))
    u0, v0 = tr["x"], tr["y"]

    def target_moved():
        if S["in_event"]:
            return True
        return math.sqrt((tr["x"] - u0) ** 2 + (tr["y"] - v0) ** 2) > 0.8 * tr["r"] and tr["vis"] > 0.5

    S["parked"] = False
    if S["grip"] < 0.9:
        set_grip(1.0, "open", max_ticks=5)
    r = move_lin((geo["x"], geo["y"], hover), q, 0.04, "hover-%d" % tr["id"], tol=0.006, settle=1, abort=target_moved)
    if r != "ok":
        return r
    r = move_lin((geo["x"], geo["y"], gz), q, 0.02, "descend-%d" % tr["id"], tol=0.004, settle=2, abort=target_moved)
    if r != "ok":
        move_lin((geo["x"], geo["y"], hover), q, 0.03, "retreat-%d" % tr["id"], tol=0.01, settle=1)
        return r
    gp = set_grip(0.0, "grasp-%d" % tr["id"], max_ticks=6)
    S["held_id"] = tr["id"]
    tr["held"] = True
    move_lin((geo["x"], geo["y"], gz + 0.08), q, 0.03, "lift-%d" % tr["id"], tol=0.01, settle=0)
    ee, st = robot_ee()
    gp2 = gripper_pos(st)
    held = gp2 is not None and gp2 > 0.08
    log("after lift gripper=%s held=%s" % (gp2, held))
    tick(S["q"], 0.0, 1)
    # place back where it came from
    move_lin((geo["x"], geo["y"], gz + 0.008), q, 0.03, "place-%d" % tr["id"], tol=0.006, settle=1)
    set_grip(1.0, "release-%d" % tr["id"], max_ticks=3)
    S["held_id"] = None
    tr["held"] = False
    move_lin((geo["x"], geo["y"], hover), q, 0.035, "up-%d" % tr["id"], tol=0.01, settle=0)
    return "picked" if held else "missed"


# ============================================================================= main
ctx = get_task_context()
LANG = str(ctx.language)
log("language:", LANG)
try:
    meta = cam_robomme.get_task_metadata()
    S["max_steps"] = int(meta["max_steps"])
    log("task metadata:", str(meta)[:300])
except Exception as exc:
    log("task metadata failed", str(exc)[:150])

st0 = get_robot_state()
BASE = st0.base_frame
EMB = st0.embodiment
hp = st0.end_effector_poses[ARM]
HOME_POS = [float(v) for v in hp.position]
HOME_QUAT = tuple(float(v) for v in hp.quaternion_wxyz)
S["pos"] = list(HOME_POS)
S["quat"] = HOME_QUAT
S["q"] = [float(v) for v in to_list(st0.joint_positions[ARM])]
fa = qrot(HOME_QUAT, (0.0, 1.0, 0.0))
HOME_AXIS = math.atan2(fa[1], fa[0])
log("home", [round(v, 3) for v in HOME_POS], "quat", [round(v, 3) for v in HOME_QUAT], "axis deg", round(math.degrees(HOME_AXIS), 1))

obs0 = get_observation([CAM])
cam0 = cam_of(obs0)
set_camera(to_list(cam0.intrinsics), [float(v) for v in cam0.camera_pose.position], [float(v) for v in cam0.camera_pose.quaternion_wxyz])
rows0 = to_list(cam0.rgb)
PER["img_h"] = len(rows0)
PER["img_w"] = len(rows0[0])
try:
    TABLE = {"z": table_height(obs0)}
except Exception as exc:
    log("table height failed", str(exc)[:200])
    TABLE = {"z": 0.0}
log("table z %.4f" % TABLE["z"])

# conditioning video (frames end with the first execution observation)
video = []
try:
    vid = cam_robomme.get_conditioning_video()
    try:
        video = list(vid)
    except Exception:
        try:
            video = list(vid.frames)
        except Exception:
            video = []
except Exception as exc:
    log("conditioning video failed", str(exc)[:150])
log("conditioning video frames:", len(video))


def video_rows(el):
    for attempt in range(6):
        try:
            if attempt == 0:
                img = cam_of(el).rgb
            elif attempt == 1:
                img = el[CAM]
            elif attempt == 2:
                img = el["rgb"]
            elif attempt == 3:
                img = el.rgb
            elif attempt == 4:
                img = el[CAM].rgb
            else:
                img = el
            rows = to_list(img)
            if len(rows) == len(rows0) and len(rows[0]) == len(rows0[0]) and len(rows[0][0]) >= 3:
                return rows
        except Exception:
            pass
    return None


vframes = []
for el in video:
    r = video_rows(el)
    if r is not None:
        vframes.append(r)
log("usable video frames:", len(vframes))

if len(vframes) >= 2:
    init_tracks(vframes[0])
    S["hl_phase"] = True
    for r in vframes[1:]:
        perceive_mv = update_tracks(r, want_highlight=True)
        if perceive_mv < 0.3:
            for tr in PER["tracks"]:
                tr["hl"] = max(tr["hl"], tr["hl_now"])
    log("after video tracks:", track_summary())
else:
    if DEPTH["mode"] == "attr":
        set_depth(depth_rows(cam0), TABLE["z"])
        log("cube pixels from depth (height above table) + saturation")
    try:
        init_tracks_3d(rows0, None)
    except Exception as exc:
        log("3d init failed (%s); area-based init" % str(exc)[:200])
        init_tracks(rows0)
log("init tracks:", track_summary(), "edge", PER.get("edge_est"), "blob ext", PER.get("blob_ext"))

BUTTON = find_button(rows0)
log("button:", BUTTON)

WATCH = list(HOME_POS)
HL_THR = 0.35

# ---------------------------------------------------------------- highlight phase
S["hl_phase"] = True
seen = any(t["hl"] >= HL_THR for t in PER["tracks"])
peak = 0.0
low_run = 0
t_hl0 = S["t"]
while not S["terminated"] and S["t"] - t_hl0 < 130:
    tick(S["q"], 1.0)
    tot = sum(t["hl_now"] for t in PER["tracks"])
    if tot > peak:
        peak = tot
    if any(t["hl"] >= HL_THR for t in PER["tracks"]):
        seen = True
    if seen and tot < 0.25 * peak:
        low_run += 1
    else:
        low_run = 0
    if seen and (low_run >= 2 or S["in_event"]):
        break
    if S["t"] % 10 == 0:
        log("t=%d hl_now %s" % (S["t"], [round(t["hl_now"], 2) for t in PER["tracks"]]))
S["hl_phase"] = False
HIGHLIGHT = [t for t in PER["tracks"] if t["hl"] >= HL_THR]
log("t=%d highlight phase done: seen=%s peak=%.2f highlighted=%s" % (S["t"], seen, peak, [(t["id"], round(t["hl"], 2)) for t in HIGHLIGHT]))

pressed_first = False
if not HIGHLIGHT:
    # maybe the highlight follows the button press
    pressed_first = press_button("press0")
    go_watch("watch0")
    S["hl_phase"] = True
    for k in range(100):
        if not tick(S["q"], 1.0):
            break
        if any(t["hl"] >= HL_THR for t in PER["tracks"]) and sum(t["hl_now"] for t in PER["tracks"]) < 0.1:
            break
    S["hl_phase"] = False
    HIGHLIGHT = [t for t in PER["tracks"] if t["hl"] >= HL_THR]
    log("after press highlight:", [(t["id"], round(t["hl"], 2)) for t in HIGHLIGHT])

# ---------------------------------------------------------------- first shuffle
shuffles = wait_for_event_cycle(90, "first-shuffle")
log("t=%d first shuffle observed=%s events=%s" % (S["t"], shuffles, S["events"]))

PRESS_LEN = 55
PICK_LEN = 86
if not pressed_first:
    wait_quiet(80, "pre-press")
    try:
        pressed_first = press_button("press1")
    except Exception as exc:
        log("press raised", str(exc)[:300])
    go_watch("watch1")

# ---------------------------------------------------------------- picks
todo = list(HIGHLIGHT)
attempts = {}
skipped = {}
stall = {"n": 0}
loop_guard = {"t": -1, "n": 0}
while todo and not S["terminated"]:
    if S["t"] == loop_guard["t"]:
        loop_guard["n"] += 1
        if loop_guard["n"] >= 3:
            tick(S["q"], S["grip"])
            loop_guard["n"] = 0
    else:
        loop_guard["n"] = 0
    loop_guard["t"] = S["t"]
    remaining = S["max_steps"] - S["t"]
    if remaining < PRESS_LEN + 30:
        log("t=%d out of time for further picks" % S["t"])
        break
    if S["in_event"]:
        wait_quiet(80, "between")
        continue
    wl = window_left()
    if shuffles and wl is None and period_estimate() is None:
        # period unknown yet: watch one more shuffle
        wait_for_event_cycle(200, "learn-period")
        log("t=%d period estimate %s events %s" % (S["t"], period_estimate(), S["events"]))
        if period_estimate() is None:
            shuffles = False
        continue
    # nearest highlighted cube to the arm, and what its pick costs
    ee, st = robot_ee()
    best = None
    cands = [t for t in todo if t["vis"] >= 0.6 and not skipped.get(t["id"])]
    for tr in cands:
        g = None
        try:
            g = track_geometry(tr)
        except Exception:
            g = None
        if g is None:
            continue
        ref = S.get("watch") or ee
        d = (g["x"] - ref[0]) ** 2 + (g["y"] - ref[1]) ** 2
        if best is None or d < best[0]:
            best = (d, tr, g)
    cost = pick_cost(ee, best[2]) if best is not None else PICK_LEN
    if not window_ok(cost):
        # not enough quiet time left: hold until the next shuffle has come and gone
        if not S["parked"]:
            go_watch("watch-wait")
            continue
        log("t=%d window left %s < cost %d; waiting" % (S["t"], wl, cost))
        k0 = len(S["events"])
        wait_for_event_cycle(max(10, wl + 25), "wait-window")
        if len(S["events"]) == k0 and not S["in_event"]:
            # the predicted shuffle did not come: stop predicting until the next real one
            S["pred_off"] = len(S["events"])
            log("t=%d predicted shuffle did not appear; prediction off until next shuffle" % S["t"])
        continue
    if best is None:
        if not S["parked"]:
            go_watch("watch-for-visibility")
        tick(S["q"], S["grip"], 4)
        skipped.clear()
        stall["n"] += 1
        if stall["n"] > 60:
            log("t=%d targets stay invisible; giving up on %s" % (S["t"], [t["id"] for t in todo]))
            break
        continue
    stall["n"] = 0
    tr = best[1]
    log("t=%d window left %s, pick cost %d for track %d" % (S["t"], wl, cost, tr["id"]))
    t_start = S["t"]
    try:
        res = pick(tr)
    except Exception as exc:
        log("pick raised", str(exc)[:300])
        res = "fail"
        S["held_id"] = None
        tr["held"] = False
    log("t=%d pick track %d -> %s (took %d ticks); tracks %s" % (S["t"], tr["id"], res, S["t"] - t_start, track_summary()))
    if res == "skip":
        skipped[tr["id"]] = True
        continue
    skipped.clear()
    attempts[tr["id"]] = attempts.get(tr["id"], 0) + 1
    if res == "picked" or attempts[tr["id"]] >= 3:
        todo = [t for t in todo if t is not tr]
        tr["picked"] = res == "picked"
    # the next iteration decides whether another pick fits from here; otherwise it parks first
    if not todo or S["in_event"]:
        go_watch("watch-after-%d" % tr["id"])

# ---------------------------------------------------------------- final press
if not S["terminated"]:
    if S["in_event"]:
        wait_quiet(80, "pre-final")
    ee, st = robot_ee()
    pc = press_cost(ee)
    wl = window_left()
    if not window_ok(pc) and S["max_steps"] - S["t"] > (wl or 0) + 140:
        if not S["parked"]:
            go_watch("watch-pre-final")
        wait_for_event_cycle(max(10, (window_left() or 0) + 25), "pre-final-window")
        if S["in_event"]:
            wait_quiet(80, "pre-final2")
    try:
        press_button("press-final")
    except Exception as exc:
        log("final press raised", str(exc)[:300])
    if not S["terminated"]:
        go_watch("watch-final")
        tick(S["q"], 1.0, 5)

log("done t=%d terminated=%s events=%s" % (S["t"], S["terminated"], S["events"]))
result = {
    "language": LANG,
    "highlighted": [(t["id"], round(t["hl"], 2)) for t in HIGHLIGHT],
    "picked": [t["id"] for t in PER["tracks"] if t.get("picked")],
    "events": S["events"],
    "button": BUTTON,
    "ticks": S["t"],
    "terminated": S["terminated"],
    "log_tail": LOG[-60:],
}
