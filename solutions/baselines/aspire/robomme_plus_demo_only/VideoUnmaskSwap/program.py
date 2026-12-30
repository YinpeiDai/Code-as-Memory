import math
# Pure-python shell-game tracker v02 (no imports; spliced into the robot program).
# Frame format: rows[v][u] -> (r, g, b) ints 0..255.
# Two passes: (1) per-frame foreground extraction + cube detection, stored compactly;
# (2) multi-target tracking over the stored point lists, with an explicit occluder model.

ST = 2                  # stride of the analysis grid (full-res px per grid px)
CONT_MIN = 85           # min channel of a container pixel
CONT_SPREAD = 22        # max(r,g,b)-min(r,g,b) of a container pixel
BG_DIFF = 45            # sum |p - bg| needed to call a pixel foreground
CUBE_DIFF = 60
ORPHAN_R = 0.6         # orphan = farther than ORPHAN_R * assignment radius from every visible track
ORPHAN_MIN = 0.25     # min orphan blob size (fraction of a container blob)
ORPHAN_PERSIST = 3     # frames an orphan blob must persist
HIDDEN_W = 0.5         # distance discount for never-seen (start-hidden) tracks
JUMP_PX = 250           # changed non-table grid px between frames => camera/arm jump


def hue_name(r, g, b):
    mx = max(r, g, b)
    mn = min(r, g, b)
    d = mx - mn
    if mx < 70:
        return "black"
    if d < 25:
        if mn >= 110:
            return "white"
        return None
    if d < 60:
        return None
    df = float(d)
    if mx == r:
        hue = 60.0 * (((g - b) / df) % 6.0)
    elif mx == g:
        hue = 60.0 * ((b - r) / df + 2.0)
    else:
        hue = 60.0 * ((r - g) / df + 4.0)
    sat = df / float(mx)
    if sat < 0.45:
        return None
    if hue < 15.0 or hue >= 340.0:
        return "red"
    if hue < 50.0:
        return "orange"
    if hue < 75.0:
        return "yellow"
    if hue < 160.0:
        return "green"
    if hue < 200.0:
        return "cyan"
    if hue < 262.0:
        return "blue"
    if hue < 340.0:
        return "purple"
    return None


def grid_of(rows):
    out = []
    for v in range(0, len(rows), ST):
        row = rows[v]
        out.append([row[u] for u in range(0, len(row), ST)])
    return out


def is_table(p):
    r = p[0]
    g = p[1]
    b = p[2]
    return r > g and g > b and r - b >= 45


FG_MODE = ["neutral"]   # "generic": any non-table pixel that differs from the empty scene


def fg_points(grid, bgg):
    if FG_MODE[0] == "generic":
        return fg_points_generic(grid, bgg)
    pts = []
    for gv in range(len(grid)):
        row = grid[gv]
        brow = bgg[gv]
        for gu in range(len(row)):
            p = row[gu]
            r = p[0]
            g = p[1]
            b = p[2]
            mn = r if r < g else g
            if b < mn:
                mn = b
            if mn < CONT_MIN:
                continue
            mx = r if r > g else g
            if b > mx:
                mx = b
            if mx - mn > CONT_SPREAD:
                continue
            q = brow[gu]
            if abs(r - q[0]) + abs(g - q[1]) + abs(b - q[2]) < BG_DIFF:
                continue
            pts.append((gu, gv))
    return pts


def fg_points_generic(grid, bgg):
    pts = []
    for gv in range(len(grid)):
        row = grid[gv]
        brow = bgg[gv]
        for gu in range(len(row)):
            p = row[gu]
            q = brow[gu]
            if abs(p[0] - q[0]) + abs(p[1] - q[1]) + abs(p[2] - q[2]) < BG_DIFF + 15:
                continue
            if is_table(p):
                continue
            if max(p[0], p[1], p[2]) < 60:
                continue
            pts.append((gu, gv))
    return pts


def components(pixels, conn8=True):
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


def centroid(points):
    n = float(len(points))
    return (sum(p[0] for p in points) / n, sum(p[1] for p in points) / n)


def dist2(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def cube_size_key(c):
    return -c[2]


def detect_cubes(grid, bgg):
    by = {}
    for gv in range(len(grid)):
        row = grid[gv]
        brow = bgg[gv]
        for gu in range(len(row)):
            p = row[gu]
            q = brow[gu]
            if abs(p[0] - q[0]) + abs(p[1] - q[1]) + abs(p[2] - q[2]) < CUBE_DIFF:
                continue
            name = hue_name(p[0], p[1], p[2])
            if name is None:
                continue
            by.setdefault(name, []).append((gu, gv))
    cubes = []
    for name in by:
        for comp in components(by[name]):
            if len(comp) >= 3:
                cubes.append((name, centroid(comp), len(comp)))
    merged = []
    for c in sorted(cubes, key=cube_size_key):
        hit = None
        for m in merged:
            if m[0] == c[0] and dist2(m[1], c[1]) < 16.0:
                hit = m
        if hit is None:
            merged.append([c[0], c[1], c[2]])
        else:
            tot = hit[2] + c[2]
            hit[1] = ((hit[1][0] * hit[2] + c[1][0] * c[2]) / tot, (hit[1][1] * hit[2] + c[1][1] * c[2]) / tot)
            hit[2] = tot
    return [(m[0], m[1], m[2]) for m in merged]


# ---------------------------------------------------------------- pass 1 -----
def tk_new(rows0):
    bgg = grid_of(rows0)
    gh = len(bgg)
    gw = len(bgg[0])
    occ = set()
    for gv in range(gh):
        for gu in range(gw):
            if not is_table(bgg[gv][gu]):
                occ.add((gu, gv))
    T = {"bg": bgg, "gh": gh, "gw": gw, "occ": occ, "phase": "pre", "prev": None,
         "base": None, "n_fed": 1, "cubes": [], "counts": [], "pts": [], "log": [],
         "start": None, "jumps": [], "last_grid": None}
    return T


def nontable_change(T, grid):
    prev = T["last_grid"]
    if prev is None:
        return 0
    n = 0
    for (gu, gv) in T["occ"]:
        p = grid[gv][gu]
        q = prev[gv][gu]
        if abs(p[0] - q[0]) + abs(p[1] - q[1]) + abs(p[2] - q[2]) >= 60:
            n += 1
    return n


def rebase(T, grid, pts_prev):
    """The arm/camera jumped: re-learn the background of non-table pixels away from containers."""
    keep = set()
    for (gu, gv) in pts_prev:
        for du in (-3, -2, -1, 0, 1, 2, 3):
            for dv in (-3, -2, -1, 0, 1, 2, 3):
                keep.add((gu + du, gv + dv))
    bgg = T["bg"]
    n = 0
    for (gu, gv) in T["occ"]:
        if (gu, gv) in keep:
            continue
        bgg[gv][gu] = grid[gv][gu]
        n += 1
    return n


def tk_feed(T, rows):
    grid = grid_of(rows)
    T["n_fed"] += 1
    if T["phase"] == "pre":
        pts = fg_points(grid, T["bg"])
        T["counts"].append(len(pts))
        if T["base"] is None:
            T["base"] = len(pts)
        if len(pts) >= 2 * T["base"] + 80:
            src = T["prev"] if T["prev"] is not None else grid
            T["cubes"] = detect_cubes(src, T["bg"])
            T["start"] = T["n_fed"] - 1
            T["log"].append(("start", T["start"], [(c[0], (round(c[1][0], 1), round(c[1][1], 1)), c[2]) for c in T["cubes"]]))
            T["phase"] = "track"
            T["pts"].append(pts)
            T["prev"] = None
        else:
            T["prev"] = grid
        T["last_grid"] = grid
        return len(pts)
    ch = nontable_change(T, grid)
    if ch >= JUMP_PX:
        prev_pts = T["pts"][-1] if T["pts"] else []
        nb = rebase(T, grid, prev_pts)
        T["jumps"].append((T["n_fed"] - 1, ch, nb))
        T["log"].append(("jump", T["n_fed"] - 1, ch, nb))
    pts = fg_points(grid, T["bg"])
    T["counts"].append(len(pts))
    T["pts"].append(pts)
    T["last_grid"] = grid
    return len(pts)


def recent_motion(T, window):
    """Max frame-to-frame change of the foreground over the last `window` frames (grid px)."""
    P = T["pts"]
    if len(P) < window + 1:
        return None
    worst = 0
    for i in range(len(P) - window, len(P)):
        a = set(P[i])
        b = set(P[i - 1])
        d = len(a ^ b)
        if d > worst:
            worst = d
    return worst


# ---------------------------------------------------------------- pass 2 -----
def near_occ(occ, c, r):
    cu = int(round(c[0]))
    cv = int(round(c[1]))
    for du in range(-r, r + 1):
        for dv in range(-r, r + 1):
            if (cu + du, cv + dv) in occ:
                return True
    return False


def init_tracks(TR, pts, cubes, n_hidden):
    centers = [c[1] for c in cubes]
    if not centers or not pts:
        return False
    groups = [[] for c in centers]
    for it in range(6):
        groups = [[] for c in centers]
        for p in pts:
            bi = 0
            bd = 1e18
            for k in range(len(centers)):
                d = dist2(p, centers[k])
                if d < bd:
                    bd = d
                    bi = k
            if bd < 100.0:
                groups[bi].append(p)
        centers = [centroid(groups[k]) if len(groups[k]) >= 3 else centers[k] for k in range(len(centers))]
    sizes = sorted(len(g) for g in groups if len(g) >= 3)
    unit = float(sizes[(len(sizes) * 2) // 3]) if sizes else 60.0
    TR["unit"] = unit
    for k in range(len(cubes)):
        vis = len(groups[k]) >= 0.25 * unit
        TR["tracks"].append({"c": centers[k], "v": (0.0, 0.0), "n": len(groups[k]),
                             "size": max(float(len(groups[k])), 0.6 * unit), "state": "vis" if vis else "occ",
                             "cube": cubes[k][0], "cube_px": cubes[k][1], "since": 0, "coast": 0,
                             "origin": "cube"})
    occ_pts = list(TR["occ_core"])
    oc = centroid(occ_pts) if occ_pts else (TR["gw"] / 2.0, TR["gh"] / 2.0)
    for h in range(n_hidden):
        TR["tracks"].append({"c": oc, "v": (0.0, 0.0), "n": 0, "size": unit, "state": "occ",
                             "cube": None, "cube_px": None, "since": 0, "coast": 0,
                             "origin": "hidden", "start_hidden": True})
    return True


def occ_core_of(occ):
    best = []
    for comp in components(occ):
        top = False
        for (gu, gv) in comp:
            if gv <= 1:
                top = True
                break
        if not top and len(comp) >= 20:
            best.extend(comp)
    return set(best)


def track_all(T, n_hidden=0, upto=None, hist=None, n_expected=None):
    """Run the tracker over the stored foreground point lists."""
    P = T["pts"]
    if upto is None:
        upto = len(P)
    gh = T["gh"]
    gw = T["gw"]
    # occluder core: non-table pixels of the empty scene below the top rows (the robot body
    # occupies the top; containers pass in front of it, never behind it)
    occ = T["occ"]
    TR = {"tracks": [], "unit": None, "log": [], "occ": occ, "occ_core": occ_core_of(occ), "gw": gw, "gh": gh,
          "pending": []}
    if not init_tracks(TR, P[0], T["cubes"], n_hidden):
        return None
    TR["n_expected"] = len(T["cubes"]) + n_hidden if n_expected is None else n_expected
    unit = TR["unit"]
    rad = 0.85 * math.sqrt(unit) + 2.0
    rad2 = rad * rad
    tracks = TR["tracks"]
    for fi in range(1, upto):
        pts = P[fi]
        act = [k for k in range(len(tracks)) if tracks[k]["state"] == "vis"]
        centers = {}
        for k in act:
            t = tracks[k]
            centers[k] = (t["c"][0] + t["v"][0], t["c"][1] + t["v"][1])
        groups = {}
        orphans = []
        for it in range(3):
            groups = {}
            for k in act:
                groups[k] = []
            orphans = []
            for p in pts:
                bi = -1
                bd = rad2
                for k in act:
                    c = centers[k]
                    d = (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2
                    if d < bd:
                        bd = d
                        bi = k
                if bi < 0:
                    orphans.append(p)
                else:
                    groups[bi].append(p)
            newc = {}
            for k in act:
                g = groups[k]
                newc[k] = centroid(g) if len(g) >= 3 else centers[k]
            centers = newc
        for k in act:
            t = tracks[k]
            n = len(groups[k])
            t["n"] = n
            if n < 0.2 * t["size"] or n < 3:
                # lost support: behind the occluder, or hidden by / merged into a neighbour
                t["coast"] += 1
                t["v"] = (0.5 * t["v"][0], 0.5 * t["v"][1])
                if near_occ(occ, t["c"], 3):
                    t["state"] = "occ"
                    t["since"] = fi
                    t["v"] = (0.0, 0.0)
                    TR["log"].append(("hide", fi, k, (round(t["c"][0], 1), round(t["c"][1], 1))))
                elif t["coast"] > 40:
                    t["state"] = "occ"
                    t["since"] = fi
                    t["v"] = (0.0, 0.0)
                    TR["log"].append(("lost", fi, k, (round(t["c"][0], 1), round(t["c"][1], 1))))
                continue
            t["coast"] = 0
            c = centers[k]
            dx = c[0] - t["c"][0]
            dy = c[1] - t["c"][1]
            lim = 2.0
            dd = math.sqrt(dx * dx + dy * dy)
            if dd > lim:
                dx *= lim / dd
                dy *= lim / dd
            w = 0.4 if n >= 0.5 * t["size"] else 0.1
            t["v"] = ((1.0 - w) * t["v"][0] + w * dx, (1.0 - w) * t["v"][1] + w * dy)
            t["c"] = (t["c"][0] + dx, t["c"][1] + dy)
            if n > t["size"]:
                t["size"] = 0.9 * t["size"] + 0.1 * n
            else:
                t["size"] = 0.99 * t["size"] + 0.01 * n
            if t["size"] > 1.5 * unit:
                t["size"] = 1.5 * unit
            if t["size"] < 0.5 * unit:
                t["size"] = 0.5 * unit
        if hist is not None:
            hist.append([(t["c"][0], t["c"][1], t["state"]) for t in tracks])
        # orphan mass: foreground not explained by the core of any visible track
        vis = [k for k in range(len(tracks)) if tracks[k]["state"] == "vis"]
        ro2 = (ORPHAN_R * rad) ** 2
        orphans = []
        for p in pts:
            far = True
            for k in vis:
                c = tracks[k]["c"]
                if (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 < ro2:
                    far = False
                    break
            if far:
                orphans.append(p)
        if not orphans:
            TR["pending"] = []
            continue
        comps = [c for c in components(orphans) if len(c) >= ORPHAN_MIN * unit]
        newpend = []
        for comp in comps:
            cc = centroid(comp)
            cnt = 1
            for (pc, pn) in TR["pending"]:
                if dist2(pc, cc) < 9.0:
                    cnt = max(cnt, pn + 1)
            if cnt < ORPHAN_PERSIST:
                newpend.append((cc, cnt))
                continue
            hidden = [k for k in range(len(tracks)) if tracks[k]["state"] == "occ"]
            if hidden:
                best = None
                for k in hidden:
                    t = tracks[k]
                    if t["origin"] == "hidden":
                        d = HIDDEN_W * dist2(cc, t["c"])
                    else:
                        d = dist2(cc, t["c"])
                    if best is None or d < best[0]:
                        best = (d, k)
                t = tracks[best[1]]
                t["state"] = "vis"
                t["c"] = cc
                t["v"] = (0.0, 0.0)
                t["n"] = len(comp)
                t["coast"] = 0
                if t["origin"] == "hidden":
                    t["origin"] = "hidden_seen"
                TR["log"].append(("emerge", fi, best[1], round(math.sqrt(best[0]), 1)))
            elif len(tracks) < TR["n_expected"] or TR["n_expected"] <= 0:
                tracks.append({"c": cc, "v": (0.0, 0.0), "n": len(comp), "size": max(float(len(comp)), 0.6 * unit),
                               "state": "vis", "cube": None, "cube_px": None, "since": fi, "coast": 0,
                               "origin": "spawn"})
                TR["log"].append(("spawn", fi, len(tracks) - 1, (round(cc[0], 1), round(cc[1], 1))))
        TR["pending"] = newpend
    return TR


def count_wrist_containers(rows):
    """Count neutral blobs (containers seen from above) in a top-down wrist image."""
    h = len(rows)
    w = len(rows[0])
    pix = set()
    for v in range(0, h):
        row = rows[v]
        for u in range(0, w):
            p = row[u]
            mn = min(p[0], p[1], p[2])
            mx = max(p[0], p[1], p[2])
            if mn >= 110 and mx - mn <= 8:
                pix.add((u, v))
    comps = components(pix, False)
    areas = []
    for c in comps:
        if len(c) < 30:
            continue
        border = False
        for (u, v) in c:
            if u <= 1 or v <= 1 or u >= w - 2 or v >= h - 2:
                border = True
                break
        if border:
            continue
        areas.append(len(c))
    if not areas:
        return None, []
    srt = sorted(areas)
    unit = float(srt[len(srt) // 2])
    n = 0
    for a in areas:
        k = int(a / unit + 0.5)
        if k < 1:
            k = 1 if a >= 0.4 * unit else 0
        n += k
    return n, srt
CAMERA = "front"
COLOR_WORDS = ("red", "green", "blue", "yellow", "purple", "cyan", "orange", "black", "white")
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


PROJ_KIND = [None]
PROJ_FAILS = []


def project_once(mask, cam, kind):
    if kind == 0:
        return mask_to_point_cloud(mask, cam, target_frame=BASE_FRAME)
    if kind == 1:
        return mask_to_point_cloud(mask, cam, frame=BASE_FRAME)
    if kind == 2:
        return mask_to_point_cloud(mask, cam, BASE_FRAME)
    return mask_to_point_cloud(mask, cam)


def project_mask(mask, cam):
    """mask_to_point_cloud with the first call signature that works (cached)."""
    kinds = [PROJ_KIND[0]] if PROJ_KIND[0] is not None else [0, 1, 2, 3]
    last = None
    for kind in kinds:
        try:
            pc = project_once(mask, cam, kind)
        except Exception as exc:
            last = str(exc)[:160]
            if len(PROJ_FAILS) < 8:
                PROJ_FAILS.append(str(kind) + ": " + last)
            continue
        ok = True
        try:
            if pc.ok is False:
                ok = False
        except Exception:
            pass
        if not ok:
            continue
        PROJ_KIND[0] = kind
        return pc
    if PROJ_KIND[0] is not None and len(kinds) == 1:
        # the cached signature failed for this mask; try the rest once
        for kind in (0, 1, 2, 3):
            if kind == PROJ_KIND[0]:
                continue
            try:
                return project_once(mask, cam, kind)
            except Exception:
                pass
    raise ValueError("mask_to_point_cloud failed: " + str(last))


def seg_points(seg):
    try:
        pc = project_mask(seg, CAMERA)
    except Exception as exc:
        log("mask_to_point_cloud failed: " + str(exc)[:200])
        try:
            pc = project_mask(seg.mask, CAMERA)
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
    for prompt in ("white box", "white container", "gray box", "box"):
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
        pc = project_mask(rows, CAMERA)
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


# ---------------------------------------------------------------------------
# Main: watch the conditioning video, keep watching live while the containers are
# still being shuffled, then lift the requested containers in order.
# ---------------------------------------------------------------------------
WRIST = "wrist"
HOLD_MIN = 12            # live ticks always observed
HOLD_MAX = 170           # cap on live observation ticks
STILL_TICKS = 15         # consecutive motionless ticks that end the shuffle
STILL_PX = 3             # grid px of foreground change counted as motionless
STEP_LIMIT = 1500        # native per-episode cap (controller metadata may refine it)


def clause_split(text):
    t = str(text).lower()
    for sep in (" followed by ", " and finally ", " finally ", " and then ", " then ", ";", ","):
        t = t.replace(sep, "|")
    return [c for c in t.split("|") if c.strip()]


def words_of(text):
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
    return words


def parse_clauses(text):
    """[(colour, take_all)] in the order the instruction lists them."""
    out = []
    for cl in clause_split(text):
        ws = words_of(cl)
        cols = []
        for i in range(len(ws)):
            if ws[i] in COLOR_WORDS:
                nxt = ws[i + 1:i + 3]
                if "cube" in nxt or "cubes" in nxt or "block" in nxt or "blocks" in nxt:
                    cols.append(ws[i])
        if not cols:
            for i in range(len(ws)):
                if ws[i] in COLOR_WORDS:
                    nxt = ws[i + 1:i + 2]
                    if not ("container" in nxt or "containers" in nxt or "box" in nxt or "cup" in nxt):
                        cols.append(ws[i])
        if not cols:
            continue
        take_all = ("all" in ws) or ("every" in ws) or ("containers" in ws and "cubes" in ws)
        for c in cols:
            out.append((c, take_all))
    if not out:
        for w in words_of(text):
            if w in COLOR_WORDS:
                out.append((w, False))
    return out


def cam_key_rank(k, cam):
    s = str(k).lower()
    score = 0
    if cam in s:
        score -= 10
    for other in ("front", "wrist", "hand"):
        if other != cam and other in s and cam not in s:
            score += 20
    if "rgb" in s or "color" in s or "image" in s:
        score -= 5
    if "depth" in s or "seg" in s or "mask" in s:
        score += 20
    return score


CAM_ATTRS = ("cameras", "images", "rgb", "image", "color", "observation", "obs", "data", "pixels")


def cam_attr(x, name, cam):
    if name == "cam":
        if cam == "front":
            return x.front
        if cam == "wrist":
            return x.wrist
        return None
    return attr_get(x, name)


def find_cam_rows(x, cam, depth=0):
    rows = image_rows(x)
    if rows is not None:
        return rows
    if depth >= 4 or x is None:
        return None
    keys = mapping_keys(x)
    if keys is not None:
        for k in sorted(keys, key=key_rank_front if cam == "front" else key_rank_wrist):
            if cam_key_rank(k, cam) >= 20:
                continue
            try:
                child = x[k]
            except Exception:
                continue
            rows = find_cam_rows(child, cam, depth + 1)
            if rows is not None:
                return rows
    for name in ("cam",) + CAM_ATTRS:
        child = None
        try:
            child = cam_attr(x, name, cam)
        except Exception:
            child = None
        if child is None:
            continue
        rows = find_cam_rows(child, cam, depth + 1)
        if rows is not None:
            return rows
    return None


def key_rank_front(k):
    return cam_key_rank(k, "front")


def key_rank_wrist(k):
    return cam_key_rank(k, "wrist")


def live_rows(cam):
    try:
        obs = get_observation([cam])
    except Exception as exc:
        log("get_observation(" + cam + ") failed: " + str(exc)[:160])
        try:
            obs = get_observation()
        except Exception as exc2:
            log("get_observation() failed: " + str(exc2)[:160])
            return None
    try:
        return find_cam_rows(obs, cam)
    except Exception as exc:
        log("find_cam_rows failed: " + str(exc)[:160])
        return None


HOLD_KIND = [None]
HOLD_FAILS = []


def current_joints():
    st = get_robot_state()
    q = None
    for which in range(4):
        try:
            if which == 0:
                raw = st.joint_positions["primary"]
            elif which == 1:
                raw = st.joints["primary"]
            elif which == 2:
                raw = st.joint_positions
            else:
                raw = st.arms["primary"].joint_positions
            q = [float(c) for c in to_list(raw)]
            if len(q) >= 6:
                break
            q = None
        except Exception:
            q = None
    emb = None
    try:
        emb = st.embodiment
    except Exception:
        emb = None
    return q, emb


def make_hold(kind, q, emb):
    mode = kind[0]
    if kind[1] == "emb":
        cmd = ArmCommand(mode, q, gripper_position=1.0, embodiment=emb)
    else:
        cmd = ArmCommand(mode, q, gripper_position=1.0)
    if kind[2] == "kw":
        return RobotAction(arms={"primary": cmd})
    return RobotAction({"primary": cmd})


HOLD_KINDS = (("joint_position", "emb", "kw"), ("joint_position", "plain", "kw"),
              ("joint_position", "plain", "pos"), ("joint_position", "emb", "pos"),
              ("absolute_joint_position", "plain", "kw"), ("joint_positions", "plain", "kw"),
              ("joint", "plain", "kw"), ("joints", "plain", "kw"))


def step_ok(res):
    try:
        if res.ok is False:
            return False
    except Exception:
        pass
    return True


def hold_tick(q, emb):
    """Advance one control tick holding the arm still. Returns (ok, result)."""
    kinds = [HOLD_KIND[0]] if HOLD_KIND[0] is not None else list(HOLD_KINDS) + [("servo", "", "")]
    for kind in kinds:
        if kind[0] == "servo":
            try:
                res = move_to_joints(q, tolerance=1e-7, max_steps=1)
            except Exception as exc:
                if len(HOLD_FAILS) < 12:
                    HOLD_FAILS.append("servo: " + str(exc)[:160])
                continue
            if count_steps(res) < 1:
                if len(HOLD_FAILS) < 12:
                    HOLD_FAILS.append("servo: 0 steps")
                continue
            HOLD_KIND[0] = kind
            return True, res
        try:
            res = step(make_hold(kind, q, emb))
        except Exception as exc:
            if len(HOLD_FAILS) < 12:
                HOLD_FAILS.append(str(kind) + ": " + str(exc)[:160])
            continue
        if not step_ok(res):
            err = ""
            try:
                err = str(res.error)[:160]
            except Exception:
                pass
            if len(HOLD_FAILS) < 12:
                HOLD_FAILS.append(str(kind) + " not ok: " + err)
            continue
        HOLD_KIND[0] = kind
        return True, res
    return False, None


def terminal(res):
    for which in range(3):
        try:
            if which == 0:
                v = res.terminated
            elif which == 1:
                v = res.truncated
            else:
                v = res.done
            if v is True:
                return True
        except Exception:
            pass
    return False


def frame_from_step(res):
    if res is None:
        return None
    for which in range(2):
        try:
            ob = res.observation if which == 0 else res.final_observation
            rows = find_cam_rows(ob, CAMERA)
            if rows is not None:
                return rows
        except Exception:
            pass
    return live_rows(CAMERA)


def watch_live(T):
    """Hold the arm and keep tracking until the containers stop moving."""
    info = {"ticks": 0, "mode": None, "still_at": None}
    q, emb = current_joints()
    if q is None:
        info["mode"] = "no-joints"
    still = 0
    for tick in range(HOLD_MAX if q is not None else 0):
        ok, res = hold_tick(q, emb)
        if not ok:
            info["mode"] = "step-failed"
            break
        info["mode"] = "step"
        info["ticks"] += 1
        TOTAL_STEPS[0] += max(1, count_steps(res))
        rows = frame_from_step(res)
        if rows is None:
            info["mode"] = "no-frame"
            break
        if len(rows) != len(T["bg"]) * ST and (len(rows) + ST - 1) // ST != len(T["bg"]):
            info["mode"] = "res-mismatch"
            info["live_hw"] = (len(rows), len(rows[0]))
            break
        tk_feed(T, rows)
        mv = recent_motion(T, 1)
        if mv is not None and mv <= STILL_PX:
            still += 1
        else:
            still = 0
        if terminal(res):
            info["terminal"] = True
            break
        if tick + 1 >= HOLD_MIN and still >= STILL_TICKS:
            info["still_at"] = tick + 1
            break
    if info["mode"] not in ("step", "res-mismatch"):
        # fallback: small vertical moves; observe after each (coarser time sampling)
        info["fallback"] = 0
        try:
            p0 = get_robot_state().end_effector_poses["primary"]
            pos0 = [float(c) for c in to_list(p0.position)]
            quat0 = tuple(float(c) for c in to_list(p0.quaternion_wxyz))
        except Exception as exc:
            info["fallback_error"] = str(exc)[:160]
            return info
        still = 0
        for k in range(40):
            dz = 0.01 if k % 2 == 0 else 0.0
            try:
                r = move_to_pose(Pose((pos0[0], pos0[1], pos0[2] + dz), quat0, POSE_FRAME), tolerance=0.004, max_steps=30)
                TOTAL_STEPS[0] += count_steps(r)
            except Exception as exc:
                info["fallback_error"] = str(exc)[:160]
                break
            rows = live_rows(CAMERA)
            if rows is None:
                break
            if (len(rows) + ST - 1) // ST != len(T["bg"]):
                break
            tk_feed(T, rows)
            info["fallback"] += 1
            mv = recent_motion(T, 1)
            if mv is not None and mv <= STILL_PX:
                still += 1
            else:
                still = 0
            if k >= 6 and still >= 3:
                break
    return info


def final_groups(T, TR):
    """Full-resolution pixel sets of each visible track in the last stored frame."""
    pts = T["pts"][-1] if T["pts"] else []
    tracks = TR["tracks"]
    rad = 0.85 * math.sqrt(TR["unit"]) + 2.0
    groups = [[] for t in tracks]
    for p in pts:
        bi = -1
        bd = rad * rad
        for k in range(len(tracks)):
            if tracks[k]["state"] != "vis":
                continue
            d = dist2(p, tracks[k]["c"])
            if d < bd:
                bd = d
                bi = k
        if bi >= 0:
            groups[bi].append(p)
    full = []
    for g in groups:
        fp = []
        for (gu, gv) in g:
            for du in range(ST):
                for dv in range(ST):
                    fp.append((gu * ST + du, gv * ST + dv))
        full.append(fp)
    return full


def cube_blob_key(k):
    return -TRK[0][k]["cube_n"]


TRK = [None]
GEO_CACHE = {}


def mask_points_cam(pixels, hw, cam):
    """Base-frame points of an own pixel mask on camera `cam` (None when unsupported)."""
    if not pixels or hw is None:
        return []
    h, w = hw
    rows = [[False] * w for i in range(h)]
    for (pu, pv) in pixels:
        if 0 <= pv < h and 0 <= pu < w:
            rows[pv][pu] = True
    try:
        pc = project_mask(rows, cam)
        return cloud_points(pc)
    except Exception as exc:
        log("mask projection failed on " + cam + ": " + str(exc)[:160])
        return None


def wrist_blobs(rows):
    h = len(rows)
    w = len(rows[0])
    pix = set()
    for v in range(h):
        row = rows[v]
        for u in range(w):
            p = row[u]
            mn = min(p[0], p[1], p[2])
            mx = max(p[0], p[1], p[2])
            if mn >= 110 and mx - mn <= 8:
                pix.add((u, v))
    out = []
    for c in components(pix, False):
        if len(c) < 30:
            continue
        border = False
        for (u, v) in c:
            if u <= 1 or v <= 1 or u >= w - 2 or v >= h - 2:
                border = True
                break
        if not border:
            out.append(c)
    return out


def fit_affine(pairs):
    """Least-squares (u, v) -> (x, y) affine map from >= 3 pairs (pu, pv, x, y)."""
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
    ax = solve3(m, rx)
    ay = solve3(m, ry)
    if ax is None or ay is None:
        return None
    return (ax, ay)


def resolve_hidden(TR, groups_full, hw):
    """Containers seen from above (wrist) that no visible front track explains."""
    out = {"unmatched": [], "visible_xy": {}, "affine": None}
    vis_pairs = []
    for k in range(len(TR["tracks"])):
        t = TR["tracks"][k]
        if t["state"] != "vis" or groups_full is None or not groups_full[k]:
            continue
        pu = t["c"][0] * ST + ST / 2.0
        pv = t["c"][1] * ST + ST / 2.0
        try:
            g = localize_container_at(pu, pv, groups_full[k], hw)
        except Exception as exc:
            log("localize (visible) failed " + str(exc)[:120])
            g = None
        if g is None or not plausible(g):
            continue
        GEO_CACHE[k] = g
        out["visible_xy"][k] = (g["cx"], g["cy"])
        vis_pairs.append((t["c"][0] * ST + ST / 2.0, t["c"][1] * ST + ST / 2.0, g["cx"], g["cy"]))
    out["affine"] = fit_affine(vis_pairs)
    wr = live_rows(WRIST)
    if wr is None:
        return out
    whw = (len(wr), len(wr[0]))
    for blob in wrist_blobs(wr):
        pts = mask_points_cam(blob, whw, WRIST)
        if not pts:
            continue
        g = container_geometry(pts)
        if g is None or not plausible(g):
            continue
        near = False
        for k in out["visible_xy"]:
            xy = out["visible_xy"][k]
            if (xy[0] - g["cx"]) ** 2 + (xy[1] - g["cy"]) ** 2 < 0.03 ** 2:
                near = True
                break
        if not near:
            g["source"] = "wrist_unmatched"
            out["unmatched"].append(g)
    return out

# ------------------------- main ---------------------------------------------
STATE0 = get_robot_state()
BASE_FRAME = STATE0.base_frame
EE_POSE0 = STATE0.end_effector_poses["primary"]
EE_FRAME = EE_POSE0.frame
POSE_FRAME = BASE_FRAME
HOME_QUAT = tuple(float(c) for c in to_list(EE_POSE0.quaternion_wxyz))
qw, qx, qy, qz0 = HOME_QUAT
tool_z_down = 1.0 - 2.0 * (qx * qx + qy * qy)
report["home_tool_z"] = round(tool_z_down, 3)
if tool_z_down > -0.9:
    HOME_QUAT = (0.0, 1.0, 0.0, 0.0)
HOME_YAW = quat_yaw_of_x_axis(HOME_QUAT)

language = get_task_context().language
clauses = parse_clauses(language)
report["language"] = language
report["clauses"] = clauses
log("task: " + str(language) + " clauses=" + str(clauses))
try:
    report["controller"] = str(cam_robomme.get_controller_metadata())[:600]
except Exception as exc:
    report["controller"] = "error " + str(exc)[:200]

# --- 1. conditioning video ----------------------------------------------------
T = None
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
    n_frames = len(SEQ[0])
    report["video_frames"] = n_frames
    report["frame_path"] = str(FPATH[0])
    try:
        report["frame0_desc"] = describe(SEQ[0][0])
    except Exception:
        pass
    rows0 = get_rows(0)
    if rows0 is not None:
        report["frame_hw"] = (len(rows0), len(rows0[0]))
        try:
            T = tk_new(rows0)
            bad = 0
            for i in range(1, n_frames):
                r = get_rows(i)
                if r is None:
                    bad += 1
                    continue
                tk_feed(T, r)
            report["video_bad_frames"] = bad
            if T["phase"] != "track":
                # containers never appeared as neutral blobs: retry colour-agnostic
                log("neutral detector found no containers; retrying generic foreground")
                FG_MODE[0] = "generic"
                T = tk_new(rows0)
                for i in range(1, n_frames):
                    r = get_rows(i)
                    if r is not None:
                        tk_feed(T, r)
                report["fg_mode"] = "generic"
        except Exception as exc:
            log("video pass exception " + str(exc)[:300])
            T = None
else:
    log("could not locate a frame sequence in the conditioning video")

if T is not None:
    report["video_track"] = {"phase": T["phase"], "start": T["start"], "jumps": T["jumps"],
                             "cubes": [(c[0], (round(c[1][0], 1), round(c[1][1], 1)), c[2]) for c in T["cubes"]],
                             "n_pts_frames": len(T["pts"])}
    log("video pass: " + str(report["video_track"]))

# --- 2. live: count containers from above, keep watching until still ---------
wrist_count = None
wrist_areas = None
try:
    wr = live_rows(WRIST)
    if wr is not None:
        wrist_count, wrist_areas = count_wrist_containers(wr)
except Exception as exc:
    log("wrist count failed " + str(exc)[:160])
report["wrist_count_start"] = wrist_count
live = {}
if T is not None and T["phase"] == "track":
    try:
        live = watch_live(T)
    except Exception as exc:
        log("watch_live exception " + str(exc)[:300])
        live = {"error": str(exc)[:200]}
report["live"] = live
report["hold_fails"] = HOLD_FAILS
report["proj_fails"] = PROJ_FAILS
report["hold_kind"] = str(HOLD_KIND[0])
log("live: " + str(live) + " hold=" + str(HOLD_KIND[0]) + " fails=" + str(HOLD_FAILS[:3]))
try:
    wr = live_rows(WRIST)
    if wr is not None:
        wc2, wa2 = count_wrist_containers(wr)
        report["wrist_count_end"] = wc2
        report["wrist_areas_end"] = wa2[:20] if wa2 else wa2
        if wc2 is not None:
            wrist_count = wc2
except Exception as exc:
    log("wrist count (end) failed " + str(exc)[:160])

# --- 3. tracking pass ----------------------------------------------------------
TR = None
n_hidden = 0
if T is not None and T["phase"] == "track":
    ncubes = len(T["cubes"])
    if wrist_count is not None and ncubes <= wrist_count <= ncubes + 3:
        n_hidden = wrist_count - ncubes
    try:
        TR = track_all(T, n_hidden)
    except Exception as exc:
        log("track_all exception " + str(exc)[:300])
        TR = None
report["n_hidden"] = n_hidden
groups_full = None
if TR is not None:
    TRK[0] = TR["tracks"]
    for k in range(len(TR["tracks"])):
        TR["tracks"][k]["cube_n"] = 0
        for c in T["cubes"]:
            if c[0] == TR["tracks"][k]["cube"] and TR["tracks"][k]["cube_px"] == c[1]:
                TR["tracks"][k]["cube_n"] = c[2]
    try:
        groups_full = final_groups(T, TR)
    except Exception as exc:
        log("final_groups exception " + str(exc)[:200])
        groups_full = None
    report["tracks"] = [{"cube": t["cube"], "origin": t["origin"], "state": t["state"],
                         "px": (round(t["c"][0] * ST + ST / 2.0, 1), round(t["c"][1] * ST + ST / 2.0, 1)),
                         "n": t["n"]} for t in TR["tracks"]]
    report["track_events"] = [e for e in TR["log"] if e[0] in ("emerge", "spawn", "lost")][:40]
    log("tracks: " + str(report["tracks"]))

# --- 4. targets -> tracks -> geometry (before the arm enters the view) --------
cands0 = text_candidates()
sides0 = sorted(max(c["geo"]["sides"]) for c in cands0 if plausible(c["geo"]))
if sides0:
    REF_SIDE[0] = sides0[len(sides0) // 2]
report["text_candidates"] = len(cands0)
report["ref_side"] = REF_SIDE[0]
hidden_info = None
hw_live = report.get("frame_hw")
scale_u = 1.0
scale_v = 1.0
live_front = live_rows(CAMERA)
if live_front is not None and report.get("frame_hw") is not None:
    hv, wv = report["frame_hw"]
    scale_v = float(len(live_front)) / float(hv)
    scale_u = float(len(live_front[0])) / float(wv)
    hw_live = (len(live_front), len(live_front[0]))
report["live_scale"] = (scale_u, scale_v)
same_res = abs(scale_u - 1.0) < 1e-6 and abs(scale_v - 1.0) < 1e-6
need_hidden = False
if TR is not None:
    for (color, take_all) in clauses:
        for k in range(len(TR["tracks"])):
            t = TR["tracks"][k]
            if t["state"] != "vis" and (t["cube"] == color or t["cube"] is None):
                need_hidden = True
if need_hidden and same_res:
    try:
        hidden_info = resolve_hidden(TR, groups_full, hw_live)
        report["hidden_resolve"] = {"unmatched": [(round(g["cx"], 3), round(g["cy"], 3)) for g in hidden_info["unmatched"]],
                                    "n_visible_xy": len(hidden_info["visible_xy"]),
                                    "affine": hidden_info["affine"] is not None}
        log("hidden resolve: " + str(report["hidden_resolve"]) + " vis=" + str([(k, round(hidden_info["visible_xy"][k][0], 3), round(hidden_info["visible_xy"][k][1], 3)) for k in hidden_info["visible_xy"]]))
    except Exception as exc:
        log("resolve_hidden exception " + str(exc)[:300])
        hidden_info = None
plan = []
used = []
for (color, take_all) in clauses:
    ks = []
    if TR is not None:
        ks = [k for k in range(len(TR["tracks"])) if TR["tracks"][k]["cube"] == color and k not in used]
        if not take_all and len(ks) > 1:
            ks = sorted(ks, key=cube_blob_key)[:1]
        if not ks:
            # colour never seen: it was hidden from the camera; use a container that was
            pool = []
            for pref in ("hidden_seen", "hidden", "spawn"):
                for k in range(len(TR["tracks"])):
                    if TR["tracks"][k]["origin"] == pref and k not in used and k not in pool:
                        pool.append(k)
            ks = pool[:1]
    if not ks:
        ks = [None]
    for kk in ks:
        geo = None
        pix = None
        kk_done = False
        if kk is not None and TR["tracks"][kk]["state"] != "vis" and hidden_info is not None and hidden_info["unmatched"]:
            t = TR["tracks"][kk]
            guess = None
            if hidden_info["affine"] is not None:
                ax, ay = hidden_info["affine"]
                pu = t["c"][0] * ST + ST / 2.0
                pv = t["c"][1] * ST + ST / 2.0
                guess = (ax[0] * pu + ax[1] * pv + ax[2], ay[0] * pu + ay[1] * pv + ay[2])
            best = None
            for g in hidden_info["unmatched"]:
                if g.get("taken"):
                    continue
                d = 0.0 if guess is None else (g["cx"] - guess[0]) ** 2 + (g["cy"] - guess[1]) ** 2
                if best is None or d < best[0]:
                    best = (d, g)
            if best is not None:
                best[1]["taken"] = True
                geo = dict(best[1])
                used.append(kk)
                pix = None
                kk_done = True
        if kk is not None and geo is None:
            used.append(kk)
            t = TR["tracks"][kk]
            pix = ((t["c"][0] * ST + ST / 2.0) * scale_u, (t["c"][1] * ST + ST / 2.0) * scale_v)
            own = groups_full[kk] if (groups_full is not None and same_res and t["state"] == "vis") else []
            try:
                if kk in GEO_CACHE:
                    geo = GEO_CACHE[kk]
                else:
                    geo = localize_container_at(pix[0], pix[1], own, hw_live)
            except Exception as exc:
                log("localize exception " + str(exc)[:300])
                geo = None
        if geo is None:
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
        if kk is not None:
            entry["track_state"] = TR["tracks"][kk]["state"]
            entry["track_origin"] = TR["tracks"][kk]["origin"]
        if geo is not None:
            entry["geo"] = {"top_z": round(geo["top_z"], 4), "cx": round(geo["cx"], 4),
                            "cy": round(geo["cy"], 4), "yaw_deg": round(math.degrees(geo["yaw"]), 1),
                            "sides": (round(geo["sides"][0], 4), round(geo["sides"][1], 4)),
                            "n_top": geo["n_top"], "source": geo.get("source")}
        log("target " + color + ": " + str(entry))
        plan.append((color, geo, entry))
report["plan"] = [e for (c, g, e) in plan]

# --- 5. pick the containers in order --------------------------------------------
report["picks"] = []
for idx in range(len(plan)):
    color, geo, entry = plan[idx]
    if geo is None:
        log("no geometry for " + color + "; skipping")
        report["picks"].append({"color": color, "skipped": True})
        continue
    if TOTAL_STEPS[0] > STEP_LIMIT - 60:
        log("step budget nearly exhausted; stopping before " + color)
        report["picks"].append({"color": color, "skipped": "budget"})
        break
    try:
        info = pick_container(geo, "pick" + str(idx))
    except Exception as exc:
        log("pick exception " + str(exc)[:300])
        report["picks"].append({"color": color, "error": str(exc)[:200]})
        break
    report["picks"].append({"color": color, "held": info["held"], "steps_so_far": TOTAL_STEPS[0]})
    if idx < len(plan) - 1:
        try:
            put_back(info, "place" + str(idx))
        except Exception as exc:
            log("put_back exception " + str(exc)[:300])
            break

report["total_steps"] = TOTAL_STEPS[0]
report["proj_kind"] = PROJ_KIND[0]
report["proj_fails"] = PROJ_FAILS
result = report
