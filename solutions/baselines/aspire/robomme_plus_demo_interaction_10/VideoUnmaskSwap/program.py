import math
# ---------------------------------------------------------------------------
# Multi-camera depth-based top-down container tracker (pure python; spliced
# into programs).  Each camera: point = C + d * (M @ (u, v, 1)), d = optical
# depth in metres.  Foreground = pixels that got closer than in the empty
# first frame of the conditioning video.
# A "frame" is a list with one (depth_rows, rgb_rows_or_None) per camera.
# ---------------------------------------------------------------------------
TK_CELL = 0.005          # grid cell for blob connectivity (m)
CUBE_ZLO = 0.010         # cube pixels: above the table ...
CUBE_ZHI = 0.045         # ... and below the container tops
CONT_Z = 0.050           # container pixels: above any cube
TOP_BAND = 0.012         # top-face band below the container top
CHANGE_M = 0.004         # foreground: this much closer than in frame 0
TK_RADIUS = 0.028        # point ownership radius around a track
TK_MIN_PTS = 6           # weighted points needed to count as observed
TK_COAST_DECAY = 0.5
TK_RECOVER_FRAC = 0.3
TK_GATE_GROW = 0.004     # m per missed frame
TK_GATE_MAX = 0.15
TK_STILL_M = 0.0015
TK_MIN_SEP = 0.032       # closer track centres than this are one container
CUBE_MERGE_M = 0.035     # same cube seen by two cameras (partial views shift centroids)      # per-frame motion below which a track is still


def tk_cam(M, C, W, H, stride):
    AX = []
    AY = []
    AZ = []
    for v in range(H):
        AX.append([M[0][0] * u + M[0][1] * v + M[0][2] for u in range(W)])
        AY.append([M[1][0] * u + M[1][1] * v + M[1][2] for u in range(W)])
        AZ.append([M[2][0] * u + M[2][1] * v + M[2][2] for u in range(W)])
    return {"AX": AX, "AY": AY, "AZ": AZ, "C": C, "W": W, "H": H, "stride": stride,
            "d0": None}


def tk_points(cam, ci, depth, zlo, zhi, use_d0=True):
    """Foreground points of one camera with zlo < z < zhi: (x, y, z, u, v, cam, w)."""
    AX = cam["AX"]
    AY = cam["AY"]
    AZ = cam["AZ"]
    cx, cy, cz = cam["C"]
    d0 = cam["d0"] if use_d0 else None
    s = cam["stride"]
    w = float(s * s) * cam.get("weight", 1.0)
    pts = []
    if d0 is None:
        # no empty reference view: height band only, minus the static-structure footprint
        excl = cam.get("excl_xy") or set()
        for v in range(0, cam["H"], s):
            drow = depth[v]
            azr = AZ[v]
            for u in range(0, cam["W"], s):
                d = drow[u]
                if d > 0.0:
                    z = cz + d * azr[u]
                    if zlo < z < zhi:
                        x = cx + d * AX[v][u]
                        y = cy + d * AY[v][u]
                        if (int(math.floor(x / TK_CELL)), int(math.floor(y / TK_CELL))) in excl:
                            continue
                        pts.append((x, y, z, u, v, ci, w))
        return pts
    for v in range(0, cam["H"], s):
        drow = depth[v]
        brow = d0[v]
        azr = AZ[v]
        for u in range(0, cam["W"], s):
            d = drow[u]
            if d > 0.0 and brow[u] - d > CHANGE_M:
                z = cz + d * azr[u]
                if zlo < z < zhi:
                    pts.append((cx + d * AX[v][u], cy + d * AY[v][u], z, u, v, ci, w))
    return pts


def tk_all_points(cams, frame, zlo, zhi):
    pts = []
    for ci in range(len(cams)):
        if frame[ci] is None or frame[ci][0] is None:
            continue
        pts.extend(tk_points(cams[ci], ci, frame[ci][0], zlo, zhi))
    return pts


def tk_components(cells):
    remaining = set(cells)
    comps = []
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        comp = [seed]
        while stack:
            a, b = stack.pop()
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    q = (a + da, b + db)
                    if q in remaining:
                        remaining.discard(q)
                        stack.append(q)
                        comp.append(q)
        comps.append(comp)
    return comps


def tk_blobs(pts, min_w):
    grid = {}
    for p in pts:
        key = (int(math.floor(p[0] / TK_CELL)), int(math.floor(p[1] / TK_CELL)))
        grid.setdefault(key, []).append(p)
    out = []
    for comp in tk_components(grid.keys()):
        bp = [p for key in comp for p in grid[key]]
        wsum = sum(p[6] for p in bp)
        if wsum < min_w:
            continue
        out.append({"x": sum(p[0] * p[6] for p in bp) / wsum,
                    "y": sum(p[1] * p[6] for p in bp) / wsum,
                    "w": wsum, "cells": len(comp), "pts": bp})
    return out


def tk_d2(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def tk_color_name(r, g, b):
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx < 40:
        return "black"
    d = float(mx - mn)
    sat = d / float(mx) if mx > 0 else 0.0
    if sat < 0.25:
        if mn > 150:
            return "white"
        if mx < 70:
            return "black"
        return "gray"
    if mx == r:
        hue = 60.0 * (((g - b) / d) % 6.0)
    elif mx == g:
        hue = 60.0 * ((b - r) / d + 2.0)
    else:
        hue = 60.0 * ((r - g) / d + 4.0)
    if hue < 15.0 or hue >= 335.0:
        return "red"
    if hue < 50.0:
        return "orange"
    if hue < 75.0:
        return "yellow"
    if hue < 165.0:
        return "green"
    if hue < 200.0:
        return "cyan"
    if hue < 260.0:
        return "blue"
    if hue < 300.0:
        return "purple"
    return "pink"


def tk_find_cubes(cams, frame):
    """Cube detections from every camera, merged in XY; colour by pixel votes."""
    dets = []
    for ci in range(len(cams)):
        if frame[ci] is None or frame[ci][1] is None:
            continue
        depth, rgb = frame[ci]
        # the video may already show the cubes in its first frame: height band + static mask
        pts = tk_points(cams[ci], ci, depth, CUBE_ZLO, CUBE_ZHI, False)
        bypix = {}
        for p in pts:
            bypix[(p[3], p[4])] = p
        remaining = set(bypix.keys())
        s = cams[ci]["stride"]
        while remaining:
            seed = remaining.pop()
            stack = [seed]
            comp = [seed]
            while stack:
                a, b = stack.pop()
                for q in ((a + s, b), (a - s, b), (a, b + s), (a, b - s)):
                    if q in remaining:
                        remaining.discard(q)
                        stack.append(q)
                        comp.append(q)
            if len(comp) < 4:
                continue
            votes = {}
            for q in comp:
                px = rgb[q[1]][q[0]]
                name = tk_color_name(int(px[0]), int(px[1]), int(px[2]))
                votes[name] = votes.get(name, 0) + 1
            bp = [bypix[q] for q in comp]
            ztop = max(p[2] for p in bp) - 0.008
            tp = [p for p in bp if p[2] >= ztop] or bp
            n = float(len(tp))
            dets.append({"x": sum(p[0] for p in tp) / n, "y": sum(p[1] for p in tp) / n,
                         "n": len(comp), "votes": votes, "cam": ci})
    # merge detections of the same cube seen by several cameras
    cubes = []
    order = []
    for dt in dets:
        pos = 0
        while pos < len(order) and order[pos]["n"] >= dt["n"]:
            pos += 1
        order.insert(pos, dt)
    for dt in order:
        host = None
        for c in cubes:
            if tk_d2((dt["x"], dt["y"]), (c["x"], c["y"])) < CUBE_MERGE_M ** 2:
                host = c
                break
        if host is None:
            cubes.append({"x": dt["x"], "y": dt["y"], "n": dt["n"], "votes": dict(dt["votes"]),
                          "cams": [dt["cam"]]})
        else:
            host["cams"].append(dt["cam"])
            for name in dt["votes"]:
                host["votes"][name] = host["votes"].get(name, 0) + dt["votes"][name]
    out = []
    for c in cubes:
        best = None
        for name in c["votes"]:
            if best is None or c["votes"][name] > c["votes"][best]:
                best = name
        c["color"] = best
        out.append(c)
    return out


def tk_init(cams, get_frame, n_video):
    """Calibrate background, find cubes and the container-appearance frame, seed tracks."""
    f0 = get_frame(0)
    for ci in range(len(cams)):
        cams[ci]["d0"] = f0[ci][0] if f0[ci] is not None else None
    diag = {}

    def cont_w(i):
        return sum(p[6] for p in tk_all_points(cams, get_frame(i), CONT_Z, 0.20))
    lo = 0
    hi = n_video - 1
    if cont_w(hi) < 40:
        return {"ok": False, "error": "no containers in the last video frame", "diag": diag}
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if cont_w(mid) >= 40:
            hi = mid
        else:
            lo = mid
    first = hi
    diag["first_container_frame"] = first
    cubes = tk_find_cubes(cams, get_frame(lo))
    diag["cubes"] = [(c["color"], round(c["x"], 3), round(c["y"], 3), c["n"], c["cams"])
                     for c in cubes]
    pf = tk_all_points(cams, get_frame(first), CONT_Z, 0.20)
    zs = sorted(p[2] for p in pf)
    top = zs[int(0.95 * (len(zs) - 1))]
    diag["top_z"] = round(top, 4)
    st = {"cams": cams, "top": top, "ztop": top - TOP_BAND, "diag": diag, "events": [],
          "hist": [], "frames": [], "first": first, "cubes": cubes, "nframes": 0}
    blobs0 = tk_blobs(tk_all_points(cams, get_frame(first), top - TOP_BAND, top + 0.03), 3)
    ws = sorted(b["w"] for b in blobs0)
    unit = ws[len(ws) // 2] if ws else 10.0
    st["unit"] = unit
    diag["unit_w"] = round(unit, 1)
    tracks = []
    for c in cubes:
        tracks.append({"x": c["x"], "y": c["y"], "vx": 0.0, "vy": 0.0, "cube": c["color"],
                       "seen": 0, "miss": 0, "maxmiss": 0, "still": 0})
    for b in blobs0:
        if b["w"] < 0.5 * unit:
            continue
        near = min([tk_d2((b["x"], b["y"]), (t["x"], t["y"])) for t in tracks] or [1.0])
        if near > 0.025 ** 2:
            tracks.append({"x": b["x"], "y": b["y"], "vx": 0.0, "vy": 0.0, "cube": None,
                           "seen": 0, "miss": 0, "maxmiss": 0, "still": 0})
    st["tracks"] = tracks
    diag["n_tracks"] = len(tracks)
    st["ok"] = True
    return st


def tk_static_xy(cam, depth0, depth_live, zmin):
    """XY cells of tall structures that did not move between two views of one static camera."""
    AX = cam["AX"]
    AY = cam["AY"]
    AZ = cam["AZ"]
    cx, cy, cz = cam["C"]
    cells = set()
    for v in range(0, cam["H"], cam["stride"]):
        r0 = depth0[v]
        r1 = depth_live[v]
        for u in range(0, cam["W"], cam["stride"]):
            d = r1[u]
            if d > 0.0 and abs(r0[u] - d) < CHANGE_M:
                z = cz + d * AZ[v][u]
                if z > zmin:
                    a = int(math.floor((cx + d * AX[v][u]) / TK_CELL))
                    b = int(math.floor((cy + d * AY[v][u]) / TK_CELL))
                    for da in (-1, 0, 1):
                        for db in (-1, 0, 1):
                            cells.add((a + da, b + db))
    return cells


def tk_step(st, frame, label, cams=None):
    tracks = st["tracks"]
    unit = st["unit"]
    if cams is None:
        cams = st["cams"]
    pts = tk_all_points(cams, frame, st["ztop"], st["top"] + 0.03)
    R2 = TK_RADIUS ** 2
    for t in tracks:
        t["px"] = t["x"] + t["vx"]
        t["py"] = t["y"] + t["vy"]
    cur = [(t["px"], t["py"]) for t in tracks]
    owned = None
    active = [True] * len(tracks)
    for it in range(4):
        owned = [[] for t in tracks]
        for p in pts:
            bk = -1
            bd = R2
            for k in range(len(cur)):
                if not active[k]:
                    continue
                dd = (p[0] - cur[k][0]) ** 2 + (p[1] - cur[k][1]) ** 2
                if dd < bd:
                    bd = dd
                    bk = k
            if bk >= 0:
                owned[bk].append(p)
        newc = []
        for k in range(len(tracks)):
            o = owned[k]
            ws = sum(p[6] for p in o)
            if ws >= TK_MIN_PTS:
                newc.append((sum(p[0] * p[6] for p in o) / ws, sum(p[1] * p[6] for p in o) / ws))
            else:
                newc.append(cur[k])
        cur = newc
        # two containers cannot overlap: the weaker of two close tracks is a duplicate
        wts = [sum(p[6] for p in owned[k]) for k in range(len(tracks))]
        for a in range(len(tracks)):
            for b in range(a + 1, len(tracks)):
                if not (active[a] and active[b]):
                    continue
                if wts[a] < TK_MIN_PTS or wts[b] < TK_MIN_PTS:
                    continue
                if tk_d2(cur[a], cur[b]) < TK_MIN_SEP ** 2:
                    loser = a if wts[a] < wts[b] else b
                    active[loser] = False
                    cur[loser] = (tracks[loser]["px"], tracks[loser]["py"])
                    st["events"].append((label, loser, tracks[loser]["cube"], "dup",
                                         a if loser == b else b))
    for k in range(len(tracks)):
        if not active[k]:
            owned[k] = []
    ok_min = max(TK_MIN_PTS, 0.15 * unit)
    good = [sum(p[6] for p in owned[k]) >= ok_min for k in range(len(tracks))]
    claimed = set()
    for k in range(len(tracks)):
        if good[k]:
            for p in owned[k]:
                claimed.add((p[3], p[4], p[5]))
    free = [p for p in pts if (p[3], p[4], p[5]) not in claimed]
    if free:
        fblobs = [b for b in tk_blobs(free, 3) if b["w"] >= TK_RECOVER_FRAC * unit]
        pairs = []
        for bi in range(len(fblobs)):
            b = fblobs[bi]
            for k in range(len(tracks)):
                if good[k]:
                    continue
                t = tracks[k]
                gate = TK_RADIUS + TK_GATE_GROW * (t["miss"] + 1)
                if gate > TK_GATE_MAX:
                    gate = TK_GATE_MAX
                dd = tk_d2((b["x"], b["y"]), (t["px"], t["py"]))
                if dd < gate * gate:
                    pairs.append((dd, bi, k))
        pairs.sort()
        used_b = set()
        used_k = set()
        for (dd, bi, k) in pairs:
            if bi in used_b or k in used_k:
                continue
            used_b.add(bi)
            used_k.add(k)
            owned[k] = fblobs[bi]["pts"]
            cur[k] = (fblobs[bi]["x"], fblobs[bi]["y"])
            good[k] = True
            t = tracks[k]
            alts = [kk for (d2b, bb, kk) in pairs if bb == bi and kk != k]
            st["events"].append((label, k, t["cube"], t["miss"], round(math.sqrt(dd), 3),
                                 round(fblobs[bi]["w"], 1), alts))
            t["vx"] = 0.0
            t["vy"] = 0.0
            t["x"] = cur[k][0]
            t["y"] = cur[k][1]
    for k in range(len(tracks)):
        t = tracks[k]
        if good[k]:
            nvx = cur[k][0] - t["x"]
            nvy = cur[k][1] - t["y"]
            if nvx * nvx + nvy * nvy < TK_STILL_M ** 2:
                t["still"] += 1
            else:
                t["still"] = 0
            t["vx"] = 0.5 * t["vx"] + 0.5 * nvx
            t["vy"] = 0.5 * t["vy"] + 0.5 * nvy
            t["x"], t["y"] = cur[k]
            t["seen"] += 1
            t["miss"] = 0
        else:
            t["x"] = t["px"]
            t["y"] = t["py"]
            t["vx"] *= TK_COAST_DECAY
            t["vy"] *= TK_COAST_DECAY
            t["miss"] += 1
            if t["miss"] > t["maxmiss"]:
                t["maxmiss"] = t["miss"]
    st["nframes"] += 1
    st["frames"].append(label)
    st["hist"].append([(round(t["x"], 4), round(t["y"], 4)) for t in tracks])
    return st


def tk_all_still(st, n):
    """True when every recently observed track has been still for n frames."""
    for t in st["tracks"]:
        if t["miss"] == 0 and t["still"] < n:
            return False
    return True

# ===========================================================================
# Program body (v04): fuse front + wrist depth to track every container
# through the conditioning video AND the first execution ticks (containers
# keep moving after the video ends), then lift the requested containers.
# ===========================================================================
COLOR_WORDS = ("red", "green", "blue", "yellow", "purple", "cyan", "orange", "pink",
               "white", "black", "gray", "grey", "brown")
COLOR_ALIASES = {"grey": ("gray", "white"), "gray": ("gray", "white"), "white": ("white", "gray"),
                 "purple": ("purple", "pink"), "pink": ("pink", "purple"), "cyan": ("cyan", "blue"),
                 "brown": ("orange",)}
VIDEO_FRAME_STEP = 1           # every frame: association is much more reliable than every 2nd
LIVE_TICKS_PER_FRAME = 1
LIVE_MIN_FRAMES = 12
LIVE_MAX_FRAMES = 300
STILL_FRAMES = 16
GRIP_OPEN = 0.72               # pre-narrowed jaw (normalized); the container is much narrower
PRE_ABOVE_TOP = 0.07
GRASP_BELOW_TOP = 0.009
LIFT_HEIGHT = 0.13
PLACE_ABOVE = 0.004

report = {"log": []}


def log(msg):
    print(msg)
    try:
        report["log"].append(str(msg)[:600])
    except Exception:
        pass


def to_list(x):
    try:
        return x.tolist()
    except Exception:
        return x


def parse_targets(text):
    """[(colour, take_all)] in the order the instruction names them."""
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
    start = 0
    for i in range(len(words)):
        if words[i] == "then":
            start = i + 1
            break
    out = []
    seg_all = False
    for i in range(start, len(words)):
        w = words[i]
        if w in ("all", "every", "each"):
            seg_all = True
        if w in COLOR_WORDS:
            plural = i + 1 < len(words) and words[i + 1] in ("cubes", "blocks")
            out.append((w, seg_all or plural))
            seg_all = False
    return out


# ------------------------- linear algebra -----------------------------------
def quat_to_mat(q):
    w, x, y, z = [float(c) for c in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def mat_t(a):
    return [[a[j][i] for j in range(3)] for i in range(3)]


def mat_inv3(m):
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    return [[(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
            [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
            [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]]


def solve_n(A, b):
    n = len(b)
    a = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = col
        for r in range(col + 1, n):
            if abs(a[r][col]) > abs(a[piv][col]):
                piv = r
        if abs(a[piv][col]) < 1e-12:
            return None
        a[col], a[piv] = a[piv], a[col]
        for r in range(n):
            if r != col:
                fct = a[r][col] / a[col][col]
                for cc in range(col, n + 1):
                    a[r][cc] -= fct * a[col][cc]
    return [a[i][n] / a[i][i] for i in range(n)]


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


def fit_camera(cam_name, depth_rows, W, H):
    """Fit point = C + M @ (u d, v d, d) from single-pixel mask_to_point_cloud probes."""
    feats = []
    targets = []
    for (fu, fv) in ((0.2, 0.45), (0.5, 0.45), (0.8, 0.45), (0.2, 0.7), (0.5, 0.7), (0.8, 0.7),
                     (0.2, 0.95), (0.5, 0.95), (0.8, 0.95), (0.35, 0.6), (0.65, 0.85)):
        u = int(fu * (W - 1))
        v = int(fv * (H - 1))
        d = float(depth_rows[v][u])
        if not (d > 0.0 and d < 5.0):
            continue
        mask = [[False] * W for r in range(H)]
        mask[v][u] = True
        try:
            pts = cloud_points(mask_to_point_cloud(mask, cam_name, target_frame=BASE_FRAME))
        except Exception as exc:
            log("fit probe failed " + str(exc)[:160])
            continue
        if len(pts) != 1:
            continue
        feats.append((1.0, u * d, v * d, d))
        targets.append(pts[0])
    if len(feats) < 5:
        return None
    sol = []
    for axis in range(3):
        A = [[sum(f[i] * f[j] for f in feats) for j in range(4)] for i in range(4)]
        b = [sum(feats[k][i] * targets[k][axis] for k in range(len(feats))) for i in range(4)]
        x = solve_n(A, b)
        if x is None:
            return None
        sol.append(x)
    C = [sol[0][0], sol[1][0], sol[2][0]]
    M = [[sol[a][1], sol[a][2], sol[a][3]] for a in range(3)]
    res = 0.0
    for k in range(len(feats)):
        f = feats[k]
        for a in range(3):
            pr = C[a] + M[a][0] * f[1] + M[a][1] * f[2] + M[a][2] * f[3]
            res = max(res, abs(pr - targets[k][a]))
    return {"C": C, "M": M, "res": res, "n": len(feats)}


def cam_from_pose(pose, K, P):
    """Camera model from a published camera_pose, with the axis convention P learned live."""
    Rq = quat_to_mat(to_list(pose.quaternion_wxyz))
    R = mat_mul(Rq, P)
    M = mat_mul(R, mat_inv3(K))
    C = [float(c) for c in to_list(pose.position)]
    return C, M


def learn_convention(pose, K, fit):
    """P = Rq^T R_fit rounded to a signed permutation; None if it does not look like one."""
    Rq = quat_to_mat(to_list(pose.quaternion_wxyz))
    Rfit = mat_mul(fit["M"], K)
    P = mat_mul(mat_t(Rq), Rfit)
    Pr = [[0.0] * 3 for i in range(3)]
    for i in range(3):
        j = 0
        for c in (1, 2):
            if abs(P[i][c]) > abs(P[i][j]):
                j = c
        Pr[i][j] = 1.0 if P[i][j] > 0 else -1.0
    err = max(abs(P[i][j] - Pr[i][j]) for i in range(3) for j in range(3))
    C = [float(c) for c in to_list(pose.position)]
    cerr = math.sqrt(sum((C[a] - fit["C"][a]) ** 2 for a in range(3)))
    return Pr, err, cerr


def cam_obs(obs, name):
    try:
        return obs.cameras[name]
    except Exception:
        return None


# ------------------------- robot helpers ------------------------------------
TOTAL = {"steps": 0}


def joints_now():
    st = get_robot_state()
    return [float(q) for q in to_list(st.joint_positions["primary"])]


def ee_now():
    st = get_robot_state()
    p = st.end_effector_poses["primary"]
    return [float(c) for c in to_list(p.position)], [float(c) for c in to_list(p.quaternion_wxyz)]


def grip_now():
    try:
        return float(get_robot_state().gripper_positions["primary"])
    except Exception:
        return None


STEP_ERR = {"n": 0}


def send(q, grip):
    cmd = ArmCommand("joint_position", [float(c) for c in q], gripper_position=float(grip),
                     embodiment=EMBODIMENT)
    res = step(RobotAction({"primary": cmd}))
    TOTAL["steps"] += 1
    ok = True
    try:
        ok = bool(res.ok)
    except Exception:
        ok = True
    if not ok:
        STEP_ERR["n"] += 1
        if STEP_ERR["n"] <= 3:
            try:
                log("step failed: " + str(res.error)[:300])
            except Exception:
                log("step failed")
    return res


def hold(n, grip):
    q = joints_now()
    last = None
    for k in range(n):
        last = send(q, grip)
    return last


IK_OFF = [0.0, 0.0, 0.0]
IK_CHECKED = {"done": False}


def go_pose(pos, quat, grip, label, speed=0.012, min_steps=6, settle=3, tol=0.006):
    ok = go_pose_once(pos, quat, grip, label, speed, min_steps, settle, tol)
    if not IK_CHECKED["done"]:
        # one-time check that IK targets the same point the robot state reports
        IK_CHECKED["done"] = True
        p1, qq1 = ee_now()
        r = [pos[a] - p1[a] for a in range(3)]
        rn = math.sqrt(sum(c * c for c in r))
        report["ik_check"] = [round(c, 4) for c in r]
        if rn > 0.02:
            for a in range(3):
                IK_OFF[a] = r[a]
            log("IK target offset detected " + str(report["ik_check"]) + "; compensating")
            ok = go_pose_once(pos, quat, grip, label + "_fix", speed, min_steps, settle, tol)
    return ok


def go_pose_once(pos, quat, grip, label, speed=0.012, min_steps=6, settle=3, tol=0.006):
    """IK to the pose, then interpolate joint targets ourselves (smoothstep), then settle."""
    tgt = [pos[a] + IK_OFF[a] for a in range(3)]
    pose = Pose(tuple(float(c) for c in tgt), tuple(float(c) for c in quat), BASE_FRAME)
    q0 = joints_now()
    ik = None
    try:
        ik = solve_ik(pose, seed_joints=q0)
    except Exception as exc:
        log(label + " ik exception " + str(exc)[:200])
        return False
    ok = False
    try:
        ok = bool(ik.ok)
    except Exception:
        ok = False
    if not ok:
        try:
            log(label + " ik failed " + str(ik.error)[:200])
        except Exception:
            log(label + " ik failed")
        return False
    q1 = ik_joints(ik)
    if q1 is None:
        log(label + " ik result has no joints: " + str(ik)[:300])
        return False
    p0, qq0 = ee_now()
    dist = math.sqrt(sum((pos[a] - p0[a]) ** 2 for a in range(3)))
    jd = max(abs(q1[j] - q0[j]) for j in range(7))
    n = int(max(min_steps, dist / speed, jd / 0.08)) + 1
    for k in range(1, n + 1):
        s = float(k) / n
        s = s * s * (3.0 - 2.0 * s)
        send([q0[j] + (q1[j] - q0[j]) * s for j in range(7)], grip)
    for k in range(settle):
        send(q1, grip)
    p1, qq1 = ee_now()
    err = math.sqrt(sum((pos[a] - p1[a]) ** 2 for a in range(3)))
    extra = 0
    while err > tol and extra < 12:
        send(q1, grip)
        extra += 1
        p1, qq1 = ee_now()
        err = math.sqrt(sum((pos[a] - p1[a]) ** 2 for a in range(3)))
    report.setdefault("moves", []).append((label, n + settle + extra, round(err, 4)))
    return err <= 2.5 * tol


def ik_joints(ik):
    for which in range(5):
        try:
            if which == 0:
                v = ik.joint_positions
            elif which == 1:
                v = ik.solution
            elif which == 2:
                v = ik.joints
            elif which == 3:
                v = ik.joint_solution
            else:
                v = ik.q
            v = [float(c) for c in to_list(v)]
            if len(v) >= 7:
                return v[:7]
        except Exception:
            pass
    return None


def yaw_quat(yaw):
    """Tool z down, fingers closing along base-frame direction yaw (relative to HOME orientation)."""
    delta = yaw - HOME_YAW
    while delta > math.pi / 2:
        delta -= math.pi
    while delta < -math.pi / 2:
        delta += math.pi
    h = 0.5 * delta
    qz = (math.cos(h), 0.0, 0.0, math.sin(h))
    a = qz
    b = HOME_QUAT
    return (a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0])


def quat_yaw_of_y_axis(q):
    """Base-frame yaw of the tool y axis (the finger closing direction on a Panda hand)."""
    R = quat_to_mat(q)
    return math.atan2(R[1][1], R[0][1])


def square_yaw(pts, cx, cy):
    """Edge direction of a square top face (mod 90 deg) by minimum-area fit."""
    best = None
    for deg in range(0, 90, 2):
        a = math.radians(deg)
        c = math.cos(a)
        s = math.sin(a)
        xs = sorted((p[0] - cx) * c + (p[1] - cy) * s for p in pts)
        ys = sorted(-(p[0] - cx) * s + (p[1] - cy) * c for p in pts)
        lo = int(0.03 * (len(xs) - 1))
        hi = int(0.97 * (len(xs) - 1))
        area = (xs[hi] - xs[lo]) * (ys[hi] - ys[lo])
        if best is None or area < best[0]:
            best = (area, a, xs[hi] - xs[lo], ys[hi] - ys[lo])
    return best[1], best[2], best[3]


def finger_quat(phi):
    """Orientation with the tool pointing down and the fingers closing along base yaw phi."""
    delta = phi - HOME_FINGER_YAW
    while delta > math.pi / 2:
        delta -= math.pi
    while delta < -math.pi / 2:
        delta += math.pi
    h = 0.5 * delta
    a = (math.cos(h), 0.0, 0.0, math.sin(h))
    b = HOME_QUAT
    q = (a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
         a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
         a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
         a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0])
    return q, delta


# ------------------------- main ---------------------------------------------
STATE0 = get_robot_state()
BASE_FRAME = STATE0.base_frame
EMBODIMENT = STATE0.embodiment
EE0 = STATE0.end_effector_poses["primary"]
HOME_QUAT = tuple(float(c) for c in to_list(EE0.quaternion_wxyz))
Rh = quat_to_mat(HOME_QUAT)
report["home_tool_z"] = round(Rh[2][2], 3)
if Rh[2][2] > -0.9:
    HOME_QUAT = (0.0, 1.0, 0.0, 0.0)
HOME_FINGER_YAW = quat_yaw_of_y_axis(HOME_QUAT)
language = get_task_context().language
targets = parse_targets(language)
report["language"] = language
report["targets"] = targets
log("task: " + str(language) + " targets=" + str(targets))

# --- 1. live calibration ---------------------------------------------------
obs0 = get_observation()
cams_live_info = {}
P_conv = None
for cname in ("front", "wrist"):
    co = cam_obs(obs0, cname)
    if co is None:
        continue
    K = [[float(c) for c in row] for row in to_list(co.intrinsics)]
    depth = to_list(co.depth_m)
    H = len(depth)
    W = len(depth[0])
    fit = fit_camera(cname, depth, W, H)
    info = {"K": K, "W": W, "H": H, "fit": fit, "depth": depth}
    if fit is not None:
        log("fit " + cname + " res=" + str(round(fit["res"], 5)) + " n=" + str(fit["n"]) +
            " C=" + str([round(c, 3) for c in fit["C"]]))
        try:
            Pc, perr, cerr = learn_convention(co.camera_pose, K, fit)
            info["P"] = Pc
            log("convention " + cname + " P=" + str(Pc) + " err=" + str(round(perr, 4)) +
                " cerr=" + str(round(cerr, 4)))
            if perr < 0.05 and cerr < 0.01 and P_conv is None:
                P_conv = Pc
        except Exception as exc:
            log("camera_pose unavailable for " + cname + ": " + str(exc)[:160])
    cams_live_info[cname] = info
report["P_conv"] = P_conv

# --- 2. conditioning video -------------------------------------------------
video = cam_robomme.get_conditioning_video()
n_video = len(video)
report["video_frames"] = n_video
vcams = []
vnames = []
fi = cams_live_info.get("front")
if fi is not None and fi["fit"] is not None:
    vcams.append(tk_cam(fi["fit"]["M"], fi["fit"]["C"], fi["W"], fi["H"], 1))
    vnames.append("front")
wi = cams_live_info.get("wrist")
video_wrist = False
WRIST_P0 = [None]
if wi is not None and P_conv is not None:
    try:
        cw0 = cam_obs(video[0], "wrist")
        cwm = cam_obs(video[n_video // 2], "wrist")
        pa = [float(c) for c in to_list(cw0.camera_pose.position)]
        pb = [float(c) for c in to_list(cwm.camera_pose.position)]
        WRIST_P0[0] = pa
        moved = math.sqrt(sum((pa[a] - pb[a]) ** 2 for a in range(3)))
        log("video wrist pose start " + str([round(c, 3) for c in pa]) + " mid-video moved " + str(round(moved, 4)))
        if moved < 0.002:
            Cw, Mw = cam_from_pose(cw0.camera_pose, wi["K"], P_conv)
            c = tk_cam(Mw, Cw, wi["W"], wi["H"], 2)
            c["weight"] = 0.2
            vcams.append(c)
            vnames.append("wrist")
            video_wrist = True
    except Exception as exc:
        log("video wrist unavailable: " + str(exc)[:200])
report["video_cams"] = vnames

VCACHE = {}


def video_frame(i):
    if i in VCACHE:
        return VCACHE[i]
    ob = video[i]
    fr = []
    for nm in vnames:
        co = cam_obs(ob, nm)
        if co is None:
            fr.append(None)
            continue
        if nm == "wrist":
            # the wrist camera model is only valid while the arm holds its video pose
            try:
                pp = [float(c) for c in to_list(co.camera_pose.position)]
                if math.sqrt(sum((pp[a] - WRIST_P0[0][a]) ** 2 for a in range(3))) > 0.002:
                    fr.append(None)
                    continue
            except Exception:
                fr.append(None)
                continue
        fr.append((to_list(co.depth_m), to_list(co.rgb)))
    if len(VCACHE) > 6:
        VCACHE.clear()
    VCACHE[i] = fr
    return fr


EXCL = set()
if vcams and fi is not None and fi["fit"] is not None:
    try:
        f0v = video_frame(0)
        EXCL = tk_static_xy(vcams[0], f0v[0][0], fi["depth"], 0.005)
    except Exception as exc:
        log("static mask failed " + str(exc)[:200])
for c in vcams:
    c["excl_xy"] = EXCL
report["excl_cells"] = len(EXCL)
st = None
if vcams:
    try:
        st = tk_init(vcams, video_frame, n_video)
    except Exception as exc:
        log("tk_init exception " + str(exc)[:300])
        st = None
if st is not None and st.get("ok"):
    log("init " + str(st["diag"]))
    i = st["first"]
    while i < n_video:
        tk_step(st, video_frame(i), i)
        i += VIDEO_FRAME_STEP
    log("video tracked frames=" + str(st["nframes"]))
else:
    log("tracker init failed: " + str(st.get("error") if st else None))

# --- 3. keep tracking live until the containers stop --------------------------
live_frames = 0
if st is not None and st.get("ok"):
    lcams = []
    lnames = []
    excl = EXCL
    if fi is not None and fi["fit"] is not None:
        c = tk_cam(fi["fit"]["M"], fi["fit"]["C"], fi["W"], fi["H"], 1)
        c["excl_xy"] = excl
        lcams.append(c)
        lnames.append("front")
    if wi is not None and wi["fit"] is not None:
        c = tk_cam(wi["fit"]["M"], wi["fit"]["C"], wi["W"], wi["H"], 1)
        c["weight"] = 0.5
        c["excl_xy"] = excl
        lcams.append(c)
        lnames.append("wrist")
    qhold = joints_now()
    ob = obs0
    while live_frames < LIVE_MAX_FRAMES:
        fr = []
        for nm in lnames:
            co = cam_obs(ob, nm)
            fr.append((to_list(co.depth_m), None) if co is not None else None)
        tk_step(st, fr, "L" + str(live_frames), lcams)
        live_frames += 1
        if live_frames >= LIVE_MIN_FRAMES and tk_all_still(st, STILL_FRAMES):
            break
        for k in range(LIVE_TICKS_PER_FRAME):
            send(qhold, 1.0)
        ob = get_observation()
    LIVE_CAMS = lcams
    LIVE_NAMES = lnames
    log("live frames=" + str(live_frames) + " steps=" + str(TOTAL["steps"]))
report["live_frames"] = live_frames

# --- 4. choose the containers ---------------------------------------------------
plan = []
if st is not None and st.get("ok"):
    tracks = st["tracks"]
    report["tracks"] = [(k, t["cube"], round(t["x"], 3), round(t["y"], 3), t["miss"], t["maxmiss"])
                        for k, t in enumerate(tracks)]
    used = set()
    last_xy = None
    for (color, take_all) in targets:
        names = COLOR_ALIASES.get(color, (color,))
        cand = [k for k in range(len(tracks)) if tracks[k]["cube"] in names and k not in used]
        if not cand:
            cand = [k for k in range(len(tracks)) if tracks[k]["cube"] is None and k not in used]
            if cand:
                log("colour " + color + " not seen; using an unexplained container")
        if not cand:
            log("no container for " + color)
            continue
        chosen = cand if take_all else [cand[0]]
        if not take_all and len(cand) > 1:
            log("several " + color + " containers; taking the first")
        # visit several in nearest-neighbour order
        order = []
        rest = list(chosen)
        while rest:
            if last_xy is None:
                k = rest[0]
            else:
                k = rest[0]
                for kk in rest:
                    if tk_d2((tracks[kk]["x"], tracks[kk]["y"]), last_xy) < tk_d2((tracks[k]["x"], tracks[k]["y"]), last_xy):
                        k = kk
            rest.remove(k)
            order.append(k)
            last_xy = (tracks[k]["x"], tracks[k]["y"])
        for k in order:
            used.add(k)
            plan.append((color, k))
report["plan"] = [(c, k) for (c, k) in plan]
log("plan " + str(report["plan"]))


def refine_target(k, pts):
    """Top-face points of track k (from the settled home-pose view) -> centre and edge yaw."""
    t = st["tracks"][k]
    mine = [p for p in pts if (p[0] - t["x"]) ** 2 + (p[1] - t["y"]) ** 2 < 0.026 ** 2]
    others = [(tt["x"], tt["y"]) for kk, tt in enumerate(st["tracks"]) if kk != k]
    if len(mine) < 8:
        return t["x"], t["y"], None, others, len(mine)
    ws = sum(p[6] for p in mine)
    cx = sum(p[0] * p[6] for p in mine) / ws
    cy = sum(p[1] * p[6] for p in mine) / ws
    mine = [p for p in pts if (p[0] - cx) ** 2 + (p[1] - cy) ** 2 < 0.026 ** 2]
    ws = sum(p[6] for p in mine)
    cx = sum(p[0] * p[6] for p in mine) / ws
    cy = sum(p[1] * p[6] for p in mine) / ws
    a, sa, sb = square_yaw(mine, cx, cy)
    return cx, cy, (a, sa, sb), others, len(mine)


def choose_phi(cx, cy, edge, others):
    """Closing direction normal to a face; pick the one whose finger pads land farthest from neighbours."""
    if edge is None:
        base = HOME_FINGER_YAW
    else:
        base = edge[0]
    best = None
    half = 0.5 * GRIP_OPEN * 0.08 + 0.01
    for phi in (base, base + math.pi / 2):
        c = math.cos(phi)
        s = math.sin(phi)
        clear = 1.0
        for sign in (-1.0, 1.0):
            fx = cx + sign * half * c
            fy = cy + sign * half * s
            for (ox, oy) in others:
                d = math.sqrt((fx - ox) ** 2 + (fy - oy) ** 2)
                if d < clear:
                    clear = d
        q, delta = finger_quat(phi)
        key = (round(clear, 3), -abs(delta))
        if best is None or key > best[0]:
            best = (key, phi, q, clear, delta)
    return best[1], best[2], best[3], best[4]


# --- 5. measure every planned container once, while the arm still clears both views
REFINED = {}
if plan:
    ob = get_observation()
    fr = []
    for nm in LIVE_NAMES:
        co = cam_obs(ob, nm)
        fr.append((to_list(co.depth_m), None) if co is not None else None)
    settled_pts = tk_all_points(LIVE_CAMS, fr, st["ztop"], st["top"] + 0.03)
    for (color, k) in plan:
        REFINED[k] = refine_target(k, settled_pts)

# --- 6. pick them in order -------------------------------------------------------
picks = []
for idx in range(len(plan)):
    color, k = plan[idx]
    cx, cy, edge, others, npts = REFINED[k]
    phi, q, clear, delta = choose_phi(cx, cy, edge, others)
    top = st["top"]
    info = {"color": color, "track": k, "xy": (round(cx, 4), round(cy, 4)), "npts": npts,
            "edge": None if edge is None else (round(math.degrees(edge[0]), 1), round(edge[1], 4), round(edge[2], 4)),
            "phi_deg": round(math.degrees(phi), 1), "clear": round(clear, 3), "delta_deg": round(math.degrees(delta), 1)}
    log("pick " + str(idx) + " " + str(info))
    go_pose((cx, cy, top + PRE_ABOVE_TOP), q, GRIP_OPEN, "pre" + str(idx), tol=0.008)
    go_pose((cx, cy, top - GRASP_BELOW_TOP), q, GRIP_OPEN, "down" + str(idx), speed=0.008, tol=0.005)
    try:
        cr = close_gripper()
        TOTAL["steps"] += int(cr.steps_executed)
    except Exception as exc:
        log("close exception " + str(exc)[:160])
    hold(4, 0.0)
    g = grip_now()
    info["grip_closed"] = None if g is None else round(g, 3)
    if g is not None and g < 0.15:
        # jaw closed on nothing: back off and try the other pair of faces once
        log("empty grasp on pick " + str(idx) + "; retrying with the other face pair")
        try:
            orr = open_gripper()
            TOTAL["steps"] += int(orr.steps_executed)
        except Exception as exc:
            log("open exception " + str(exc)[:160])
        q2, delta2 = finger_quat(phi + math.pi / 2)
        go_pose((cx, cy, top + PRE_ABOVE_TOP), q2, GRIP_OPEN, "repre" + str(idx), tol=0.008)
        go_pose((cx, cy, top - GRASP_BELOW_TOP - 0.004), q2, GRIP_OPEN, "redown" + str(idx), speed=0.008, tol=0.005)
        try:
            cr = close_gripper()
            TOTAL["steps"] += int(cr.steps_executed)
        except Exception as exc:
            log("close exception " + str(exc)[:160])
        hold(4, 0.0)
        q = q2
        g = grip_now()
        info["grip_reclosed"] = None if g is None else round(g, 3)
    go_pose((cx, cy, top - GRASP_BELOW_TOP + LIFT_HEIGHT), q, 0.0, "lift" + str(idx), speed=0.01, tol=0.01)
    g2 = grip_now()
    info["grip_lifted"] = None if g2 is None else round(g2, 3)
    picks.append(info)
    log("picked " + str(info))
    if idx < len(plan) - 1:
        go_pose((cx, cy, top - GRASP_BELOW_TOP + PLACE_ABOVE), q, 0.0, "place" + str(idx), speed=0.01, tol=0.006)
        try:
            orr = open_gripper()
            TOTAL["steps"] += int(orr.steps_executed)
        except Exception as exc:
            log("open exception " + str(exc)[:160])
        go_pose((cx, cy, top + PRE_ABOVE_TOP), q, GRIP_OPEN, "retreat" + str(idx), tol=0.01)
report["picks"] = picks
report["total_steps"] = TOTAL["steps"]
if st is not None:
    report["events"] = [str(e) for e in st.get("events", [])][-60:]
    report["diag"] = st.get("diag")
result = report
