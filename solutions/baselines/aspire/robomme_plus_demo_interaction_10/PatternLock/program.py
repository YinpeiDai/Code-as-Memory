import math

# PatternLock (RoboMME-Plus): the conditioning video shows a stick tracing a
# pattern over a button grid; buttons turn red when the stick tip dwells on them.
# In execution the grid is re-scaled / rotated / moved and the stick is mounted
# at a different angle, so poses cannot be replayed.  Instead:
#   1. fit pixel->3D unprojection of the front camera against mask_to_point_cloud
#   2. detect raised button tops in depth (demo first frame and live), fit lattices
#   3. decode the demo pattern as grid indices (order buttons turn red; robot-state
#      dwell points as cross-check)
#   4. measure the stick tip (lowest robot point in front depth) relative to the TCP
#   5. trace the same indices on the live lattice with the tip at the demo hover
#      height, dwelling at every button, correcting the tip offset in closed loop.

ARM = "primary"
FRONT = "front"
notes = []


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(notes) < 500:
        notes.append(text[:400])


def short(v, n=300):
    try:
        return str(v)[:n]
    except Exception:
        return "<unprintable>"


# ----------------------------------------------------------------- generic access
def item(v, key):
    try:
        return v[key]
    except Exception:
        return None


def keys_of(v):
    try:
        return [k for k in v.keys()]
    except Exception:
        return None


def to_list(v):
    if v is None:
        return None
    try:
        return v.tolist()
    except Exception:
        pass
    try:
        return [x for x in v]
    except Exception:
        return None


def floats(v):
    v = to_list(v)
    if v is None:
        return None
    try:
        out = [float(x) for x in v]
    except Exception:
        return None
    for x in out:
        if x != x or abs(x) > 1e6:
            return None
    return out


def arm_entry(v):
    if v is None:
        return None
    r = item(v, ARM)
    if r is not None:
        return r
    ks = keys_of(v)
    if ks:
        if len(ks) == 1:
            return item(v, ks[0])
        return None
    return v


def pos_of(p):
    if p is None:
        return None
    try:
        q = floats(p.position)
        if q is not None and len(q) >= 3:
            return q[:3]
    except Exception:
        pass
    r = item(p, "position")
    if r is not None:
        q = floats(r)
        if q is not None and len(q) >= 3:
            return q[:3]
    q = floats(p)
    if q is not None and len(q) >= 3:
        return q[:3]
    return None


def quat_of(p):
    if p is None:
        return None
    try:
        q = floats(p.quaternion_wxyz)
        if q is not None and len(q) == 4:
            return q
    except Exception:
        pass
    r = item(p, "quaternion_wxyz")
    if r is not None:
        q = floats(r)
        if q is not None and len(q) == 4:
            return q
    q = floats(p)
    if q is not None and len(q) == 7:
        return q[3:7]
    return None


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return None
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def dist(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(min(len(a), len(b)))))


def solve_n(a, b):
    n = len(b)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = c
        for r in range(c + 1, n):
            if abs(m[r][c]) > abs(m[piv][c]):
                piv = r
        if abs(m[piv][c]) < 1e-15:
            return None
        tmp = m[c]
        m[c] = m[piv]
        m[piv] = tmp
        for r in range(n):
            if r != c:
                fct = m[r][c] / m[c][c]
                for k in range(c, n + 1):
                    m[r][k] -= fct * m[c][k]
    return [m[i][n] / m[i][i] for i in range(n)]


def lstsq(rows, rhs):
    k = len(rows[0])
    ata = [[0.0] * k for i in range(k)]
    atb = [0.0] * k
    for r, y in zip(rows, rhs):
        for i in range(k):
            atb[i] += r[i] * y
            for j in range(k):
                ata[i][j] += r[i] * r[j]
    return solve_n(ata, atb)


# ----------------------------------------------------------------- camera access
def cam_of(obs, name):
    for getter in ("cameras", "images", "observations"):
        holder = None
        try:
            if getter == "cameras":
                holder = obs.cameras
            elif getter == "images":
                holder = obs.images
            else:
                holder = obs.observations
        except Exception:
            holder = item(obs, getter)
        if holder is not None:
            c = item(holder, name)
            if c is not None:
                return c
    c = item(obs, name)
    if c is not None:
        return c
    return None


def cam_field(cam, names):
    for n in names:
        v = None
        try:
            if n == "rgb":
                v = cam.rgb
            elif n == "image":
                v = cam.image
            elif n == "color":
                v = cam.color
            elif n == "depth":
                v = cam.depth
            elif n == "depth_m":
                v = cam.depth_m
            elif n == "intrinsics":
                v = cam.intrinsics
            elif n == "intrinsic":
                v = cam.intrinsic
            elif n == "intrinsic_matrix":
                v = cam.intrinsic_matrix
            elif n == "K":
                v = cam.K
            elif n == "camera_matrix":
                v = cam.camera_matrix
        except Exception:
            v = None
        if v is None:
            v = item(cam, n)
        if v is not None:
            return v
    return None


def frame_arrays(f, cam_name):
    """(rgb, depth, intrinsics) for a camera from an Observation-like or flat dict frame."""
    rgb = depth = intr = None
    cam = cam_of(f, cam_name)
    if cam is not None:
        rgb = cam_field(cam, ["rgb", "image", "color"])
        depth = cam_field(cam, ["depth", "depth_m"])
        intr = cam_field(cam, ["intrinsics", "intrinsic", "intrinsic_matrix", "K", "camera_matrix"])
    if rgb is None:
        rgb = item(f, cam_name + "_rgb")
    if depth is None:
        depth = item(f, cam_name + "_depth")
    if intr is None:
        intr = item(f, cam_name + "_intrinsics")
        if intr is None:
            intr = item(f, cam_name + "_camera_intrinsic")
    return rgb, depth, intr


def principal_point(intr, h, w):
    if intr is not None:
        for kx, ky in (("cx", "cy"), ("ppx", "ppy")):
            try:
                if kx == "cx":
                    return float(intr.cx), float(intr.cy)
            except Exception:
                pass
            a = item(intr, kx)
            b = item(intr, ky)
            if a is not None and b is not None:
                try:
                    return float(a), float(b)
                except Exception:
                    pass
        m = to_list(intr)
        try:
            if len(m) == 3 and len(m[0]) == 3:
                return float(m[0][2]), float(m[1][2])
        except Exception:
            pass
        try:
            if len(m) == 9:
                return float(m[2]), float(m[5])
            if len(m) == 4:
                return float(m[2]), float(m[3])
        except Exception:
            pass
    return w / 2.0, h / 2.0


def depth_rows(depth):
    d = to_list(depth)
    if d is None:
        return None
    nested = False
    try:
        x = d[0][0][0]
        nested = True
    except Exception:
        nested = False
    if nested:
        d = [[px[0] for px in row] for row in d]
    return d


def rgb_rows(rgb):
    return to_list(rgb)


def full_mask(h, w, pix):
    s = set(pix)
    return [[((y, x) in s) for x in range(w)] for y in range(h)]


def cloud_points(pc):
    pts = None
    try:
        pts = pc.points
    except Exception:
        pts = item(pc, "points")
    pts = to_list(pts)
    if pts is None:
        return []
    out = []
    for p in pts:
        q = floats(p)
        if q is not None and len(q) >= 3:
            out.append(q[:3])
    return out


# ----------------------------------------------------------------- unprojection model
UNP = {"A": None, "cx": 128.0, "cy": 128.0, "inv": None}


def fit_unprojection(D, h, w, cx, cy, base_frame):
    """world = A * [(u-cx)d, (v-cy)d, d, 1] fitted to mask_to_point_cloud samples."""
    rows = []
    rhs = [[], [], []]
    for gy in range(5):
        for gx in range(5):
            v = int(h * (0.30 + 0.16 * gy))
            u = int(w * (0.12 + 0.19 * gx))
            v = max(2, min(h - 3, v))
            u = max(2, min(w - 3, u))
            pix = []
            cs = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    d = D[v + dy][u + dx]
                    if d is None or d <= 0:
                        continue
                    pix.append((v + dy, u + dx))
                    cs.append([(u + dx - cx) * d, (v + dy - cy) * d, d])
            if len(pix) < 9:
                continue
            # skip depth discontinuities
            ds = [c[2] for c in cs]
            if max(ds) - min(ds) > 0.03 * max(abs(x) for x in ds):
                continue
            try:
                pc = mask_to_point_cloud(full_mask(h, w, pix), FRONT, target_frame=base_frame)
                pts = cloud_points(pc)
            except Exception as exc:
                log("calib mask_to_point_cloud raised", short(exc, 200))
                pts = []
            if len(pts) < 3:
                continue
            m = [sum(p[i] for p in pts) / len(pts) for i in range(3)]
            c = [sum(x[i] for x in cs) / len(cs) for i in range(3)]
            rows.append([c[0], c[1], c[2], 1.0])
            for i in range(3):
                rhs[i].append(m[i])
    if len(rows) < 6:
        log("unprojection fit: too few samples", len(rows))
        return False
    A = []
    for i in range(3):
        sol = lstsq(rows, rhs[i])
        if sol is None:
            return False
        A.append(sol)
    err = []
    for r, k in zip(rows, range(len(rows))):
        pr = [sum(A[i][j] * r[j] for j in range(4)) for i in range(3)]
        err.append(dist(pr, [rhs[0][k], rhs[1][k], rhs[2][k]]))
    rms = math.sqrt(sum(e * e for e in err) / len(err))
    log("unprojection fit samples", len(rows), "rms", round(rms, 5), "max", round(max(err), 5))
    M = [[A[i][j] for j in range(3)] for i in range(3)]
    inv = mat3_inv(M)
    UNP["A"] = A
    UNP["cx"] = cx
    UNP["cy"] = cy
    UNP["inv"] = inv
    return rms < 0.01


def mat3_inv(m):
    a, b, c = m[0]
    d, e, f = m[1]
    g, hh, i = m[2]
    det = a * (e * i - f * hh) - b * (d * i - f * g) + c * (d * hh - e * g)
    if abs(det) < 1e-18:
        return None
    return [[(e * i - f * hh) / det, (c * hh - b * i) / det, (b * f - c * e) / det],
            [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
            [(d * hh - e * g) / det, (b * g - a * hh) / det, (a * e - b * d) / det]]


def unproject(u, v, d):
    A = UNP["A"]
    c0 = (u - UNP["cx"]) * d
    c1 = (v - UNP["cy"]) * d
    return [A[0][0] * c0 + A[0][1] * c1 + A[0][2] * d + A[0][3],
            A[1][0] * c0 + A[1][1] * c1 + A[1][2] * d + A[1][3],
            A[2][0] * c0 + A[2][1] * c1 + A[2][2] * d + A[2][3]]


def project(p):
    A = UNP["A"]
    inv = UNP["inv"]
    if inv is None:
        return None
    r = [p[i] - A[i][3] for i in range(3)]
    c = [sum(inv[i][j] * r[j] for j in range(3)) for i in range(3)]
    if abs(c[2]) < 1e-9:
        return None
    return [c[0] / c[2] + UNP["cx"], c[1] / c[2] + UNP["cy"]]


def unproject_image(D, h, w, box=None):
    """dict-free grid of world points (None for invalid)."""
    A = UNP["A"]
    r0, r1, c0, c1 = 0, h, 0, w
    if box is not None:
        r0 = max(0, box[0]); r1 = min(h, box[1]); c0 = max(0, box[2]); c1 = min(w, box[3])
    cx = UNP["cx"]
    cy = UNP["cy"]
    a00, a01, a02, a03 = A[0]
    a10, a11, a12, a13 = A[1]
    a20, a21, a22, a23 = A[2]
    out = {}
    for v in range(r0, r1):
        row = D[v]
        yv = v - cy
        for u in range(c0, c1):
            d = row[u]
            if d is None or d <= 0:
                continue
            x0 = (u - cx) * d
            x1 = yv * d
            out[(v, u)] = (a00 * x0 + a01 * x1 + a02 * d + a03,
                           a10 * x0 + a11 * x1 + a12 * d + a13,
                           a20 * x0 + a21 * x1 + a22 * d + a23)
    return out


# ----------------------------------------------------------------- button detection
def table_height(P):
    hist = {}
    for k in P:
        z = P[k][2]
        b = int(math.floor(z / 0.002))
        hist[b] = hist.get(b, 0) + 1
    best = None
    for b in hist:
        if best is None or hist[b] > hist[best]:
            best = b
    # refine with neighbours
    zs = [P[k][2] for k in P if abs(P[k][2] - (best + 0.5) * 0.002) < 0.003]
    return median(zs)


def detect_buttons(P, h, w):
    tz = table_height(P)
    band = set()
    tall = set()
    for k in P:
        dz = P[k][2] - tz
        if 0.006 < dz < 0.035:
            band.add(k)
        elif dz >= 0.045:
            tall.add(k)
    comps = []
    left = set(band)
    while left:
        seed = left.pop()
        comp = [seed]
        stack = [seed]
        while stack:
            y, x = stack.pop()
            for nb in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if nb in left:
                    left.discard(nb)
                    comp.append(nb)
                    stack.append(nb)
        comps.append(comp)
    out = []
    for comp in comps:
        if len(comp) < 4:
            continue
        pts = [P[k] for k in comp]
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        ext = max(math.sqrt((p[0] - mx) ** 2 + (p[1] - my) ** 2) for p in pts)
        if ext > 0.035:
            continue
        adj_tall = 0
        for (y, x) in comp:
            for nb in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1), (y + 2, x), (y - 2, x)):
                if nb in tall:
                    adj_tall += 1
                    break
        if adj_tall > 0.2 * len(comp):
            continue
        zs = sorted(p[2] for p in pts)
        top = zs[int(0.8 * (len(zs) - 1))]
        pv = sum(k[0] for k in comp) / float(len(comp))
        pu = sum(k[1] for k in comp) / float(len(comp))
        out.append({"xy": [mx, my], "top": top, "n": len(comp), "px": [pu, pv]})
    return tz, out


def fit_lattice(cands):
    """Fit a square lattice to candidate button centres.
    Returns dict with origin o, axis vectors A1/A2 (one spacing each), index range, members."""
    pts = [c["xy"] for c in cands]
    n = len(pts)
    if n < 6:
        return None
    nnd = []
    for i in range(n):
        best = None
        for j in range(n):
            if i != j:
                d = dist(pts[i], pts[j])
                if best is None or d < best:
                    best = d
        nnd.append(best)
    s0 = median(nnd)
    sc = 0.0
    ss = 0.0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = dist(pts[i], pts[j])
            if 0.75 * s0 < d < 1.25 * s0:
                th = math.atan2(pts[j][1] - pts[i][1], pts[j][0] - pts[i][0])
                sc += math.cos(4.0 * th)
                ss += math.sin(4.0 * th)
    theta = math.atan2(ss, sc) / 4.0
    a1 = [math.cos(theta), math.sin(theta)]
    a2 = [-math.sin(theta), math.cos(theta)]
    # spacing refinement from neighbour projections
    comps = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = dist(pts[i], pts[j])
            if 0.75 * s0 < d < 1.25 * s0:
                dx = pts[j][0] - pts[i][0]
                dy = pts[j][1] - pts[i][1]
                comps.append(max(abs(dx * a1[0] + dy * a1[1]), abs(dx * a2[0] + dy * a2[1])))
    s = median(comps) if comps else s0
    idx = []
    for ax in (a1, a2):
        us = [(p[0] * ax[0] + p[1] * ax[1]) / s for p in pts]
        cs = sum(math.cos(2 * math.pi * u) for u in us)
        sn = sum(math.sin(2 * math.pi * u) for u in us)
        fr = math.atan2(sn, cs) / (2 * math.pi)
        idx.append([int(round(u - fr)) for u in us])
    # keep the densest index window per axis (largest consistent block)
    members = list(range(n))
    for a in range(2):
        vals = [idx[a][m] for m in members]
        counts = {}
        for v in vals:
            counts[v] = counts.get(v, 0) + 1
        good = set(v for v in counts if counts[v] >= 2)
        members = [m for m in members if idx[a][m] in good]
    if len(members) < 6:
        return None
    # contiguous range check: drop isolated index values separated by gaps
    for a in range(2):
        vals = sorted(set(idx[a][m] for m in members))
        best_run = []
        run = [vals[0]]
        for v in vals[1:]:
            if v == run[-1] + 1:
                run.append(v)
            else:
                if len(run) > len(best_run):
                    best_run = run
                run = [v]
        if len(run) > len(best_run):
            best_run = run
        keep = set(best_run)
        members = [m for m in members if idx[a][m] in keep]
    imin = min(idx[0][m] for m in members)
    jmin = min(idx[1][m] for m in members)
    I = [idx[0][m] - imin for m in members]
    J = [idx[1][m] - jmin for m in members]
    rows = [[1.0, float(I[k]), float(J[k])] for k in range(len(members))]
    fx = lstsq(rows, [pts[m][0] for m in members])
    fy = lstsq(rows, [pts[m][1] for m in members])
    if fx is None or fy is None:
        return None
    res = []
    for k in range(len(members)):
        px = fx[0] + fx[1] * I[k] + fx[2] * J[k]
        py = fy[0] + fy[1] * I[k] + fy[2] * J[k]
        res.append(math.sqrt((px - pts[members[k]][0]) ** 2 + (py - pts[members[k]][1]) ** 2))
    tops = [cands[m]["top"] for m in members]
    lat = {"o": [fx[0], fy[0]], "A1": [fx[1], fy[1]], "A2": [fx[2], fy[2]],
           "ni": max(I) + 1, "nj": max(J) + 1, "members": members, "I": I, "J": J,
           "rms": math.sqrt(sum(r * r for r in res) / len(res)), "spacing": s,
           "theta_deg": theta * 180.0 / math.pi, "top": median(tops)}
    return lat


def cell_xy(lat, i, j):
    return [lat["o"][0] + lat["A1"][0] * i + lat["A2"][0] * j,
            lat["o"][1] + lat["A1"][1] * i + lat["A2"][1] * j]


def nearest_cell(lat, xy):
    best = None
    for i in range(lat["ni"]):
        for j in range(lat["nj"]):
            d = dist(cell_xy(lat, i, j), xy)
            if best is None or d < best[0]:
                best = (d, i, j)
    return best


def describe_lattice(name, lat):
    log(name, "lattice", lat["ni"], "x", lat["nj"], "members", len(lat["members"]),
        "rms", round(lat["rms"], 4), "theta", round(lat["theta_deg"], 2),
        "A1", [round(x, 4) for x in lat["A1"]], "A2", [round(x, 4) for x in lat["A2"]],
        "o", [round(x, 4) for x in lat["o"]], "top", round(lat["top"], 4))


# ----------------------------------------------------------------- red decode
def is_red(px):
    r = px[0]
    g = px[1]
    b = px[2]
    return r > 110 and g < 80 and b < 80 and r - max(g, b) > 70


def red_count(rows, u, v, rad):
    n = 0
    h = len(rows)
    w = len(rows[0])
    for y in range(max(0, v - rad), min(h, v + rad + 1)):
        row = rows[y]
        for x in range(max(0, u - rad), min(w, u + rad + 1)):
            if is_red(row[x]):
                n += 1
    return n


def window_rows(rgb, v0, v1, u0, u1):
    """sub-image as nested lists, works for numpy-like and lists."""
    try:
        sub = rgb[v0:v1, u0:u1]
        return sub.tolist()
    except Exception:
        pass
    out = []
    for row in to_list(rgb)[v0:v1]:
        r = to_list(row)[u0:u1]
        out.append([to_list(p) for p in r])
    return out


def red_in_window(rgb, u, v, rad):
    sub = window_rows(rgb, max(0, v - rad), v + rad + 1, max(0, u - rad), u + rad + 1)
    n = 0
    for row in sub:
        for px in row:
            if is_red(px):
                n += 1
    return n


# ----------------------------------------------------------------- robot helpers
def current_state():
    st = get_robot_state()
    q = floats(arm_entry(st.joint_positions))
    eep = None
    try:
        eep = arm_entry(st.end_effector_poses)
    except Exception:
        eep = None
    return st, q, eep


STEPPER = {"variant": None, "ticks": 0, "terminated": False, "errors": 0}
TICK_BUDGET = 1490


EMB = {"name": None}


def build_action(q, variant):
    tgt = [float(x) for x in q]
    emb = EMB["name"]
    if variant == 0:
        return RobotAction(arms={ARM: ArmCommand("joint_position", tgt, gripper_position=0.0)},
                           embodiment=emb)
    if variant == 1:
        return RobotAction(arms={ARM: ArmCommand("joint_position", tgt, gripper_position=0.0,
                                                 embodiment=emb)})
    return RobotAction({ARM: ArmCommand("joint_position", tgt, 0.0)}, emb)


def tick(q):
    if STEPPER["terminated"] or STEPPER["ticks"] >= TICK_BUDGET:
        return False
    variants = [STEPPER["variant"]] if STEPPER["variant"] is not None else [0, 1, 2]
    for v in variants:
        try:
            r = step(build_action(q, v))
        except Exception as exc:
            STEPPER["errors"] += 1
            if STEPPER["errors"] <= 6:
                log("step variant", v, "raised", short(exc, 200))
            continue
        ok = True
        term = False
        try:
            ok = bool(r.ok)
        except Exception:
            ok = True
        for nm in ("terminated", "truncated"):
            try:
                if nm == "terminated" and bool(r.terminated):
                    term = True
                if nm == "truncated" and bool(r.truncated):
                    term = True
            except Exception:
                pass
        if not ok and STEPPER["variant"] is None:
            err = None
            try:
                err = r.error
            except Exception:
                pass
            log("step variant", v, "not ok", short(err, 200))
            if term:
                STEPPER["terminated"] = True
                return False
            continue
        STEPPER["variant"] = v
        STEPPER["ticks"] += 1
        if term:
            STEPPER["terminated"] = True
            log("episode signalled termination at tick", STEPPER["ticks"])
            for nm in ("diagnostics", "error", "info"):
                try:
                    if nm == "diagnostics":
                        log("  step diagnostics", short(r.diagnostics, 600))
                    elif nm == "error":
                        log("  step error", short(r.error, 300))
                    else:
                        log("  step info", short(r.info, 300))
                except Exception:
                    pass
        return True
    return False


def maxabs(a, b):
    return max(abs(a[i] - b[i]) for i in range(min(len(a), len(b))))


def densify(q_from, qs, max_delta):
    out = []
    prev = list(q_from)
    for q in qs:
        d = maxabs(q, prev)
        if d < 1e-6:
            continue
        n = max(1, int(math.ceil(d / max_delta)))
        for k in range(1, n + 1):
            t = k / float(n)
            out.append([prev[i] + t * (q[i] - prev[i]) for i in range(len(q))])
        prev = list(q)
    return out


def settle(q, max_ticks=30, still=0.0004):
    last = None
    calm = 1
    for n in range(max_ticks):
        if not tick(q):
            return n
        st, qc, eep = current_state()
        p = pos_of(eep)
        if last is not None and p is not None and dist(p, last) < still:
            calm += 1
            if calm >= 2:
                return n + 1
        else:
            calm = 0
        last = p
    return max_ticks


def dwell(q, n):
    for k in range(n):
        if not tick(q):
            return


POSE = {"frame": None, "quat": None}


# ----------------------------------------------------------------- rotations
def q2m(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def m2q(m):
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s]
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        q = [(m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s]
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        q = [(m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s]
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        q = [(m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s]
    n = math.sqrt(sum(x * x for x in q))
    return [x / n for x in q]


def mm(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def mv(a, v):
    return [sum(a[i][k] * v[k] for k in range(3)) for i in range(3)]


def mt(a):
    return [[a[j][i] for j in range(3)] for i in range(3)]


def rodrigues(axis, ang):
    n = math.sqrt(sum(x * x for x in axis))
    if n < 1e-12:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    x, y, z = [a / n for a in axis]
    c = math.cos(ang)
    s = math.sin(ang)
    C = 1 - c
    return [[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C]]


def slerp(q0, q1, t):
    d = sum(q0[i] * q1[i] for i in range(4))
    if d < 0:
        q1 = [-x for x in q1]
        d = -d
    if d > 0.9995:
        q = [q0[i] + t * (q1[i] - q0[i]) for i in range(4)]
    else:
        th = math.acos(d)
        s0 = math.sin((1 - t) * th) / math.sin(th)
        s1 = math.sin(t * th) / math.sin(th)
        q = [s0 * q0[i] + s1 * q1[i] for i in range(4)]
    n = math.sqrt(sum(x * x for x in q))
    return [x / n for x in q]


def quat_angle(q0, q1):
    d = abs(sum(q0[i] * q1[i] for i in range(4)))
    return 2 * math.acos(min(1.0, d))


# ----------------------------------------------------------------- motion
def ik(pos, seed, quat=None):
    if quat is None:
        quat = POSE["quat"]
    pose = Pose(position=[float(x) for x in pos], quaternion_wxyz=[float(x) for x in quat],
                frame=POSE["frame"])
    try:
        if seed is not None:
            r = solve_ik(pose, seed_joints=list(seed))
        else:
            r = solve_ik(pose)
        if r.ok:
            q = floats(r.joint_positions)
            if q is None:
                q = floats(arm_entry(r.joint_positions))
            return q
        if STEPPER.get("ikfail", 0) < 8:
            STEPPER["ikfail"] = STEPPER.get("ikfail", 0) + 1
            log("solve_ik failed", [round(x, 4) for x in pos], short(r.error, 200))
    except Exception as exc:
        log("solve_ik raised", short(exc, 200))
    return None


def move_pose(p_to, quat_to=None, vmax=0.026, acc=0.005, wmax=0.06):
    """Cartesian straight line (trapezoidal speed) with slerped orientation; one IK per tick,
    seeded with the measured joints.  Returns last commanded joints."""
    if quat_to is None:
        quat_to = POSE["quat"]
    st, q, eep = current_state()
    p0 = pos_of(eep)
    q0 = POSE["quat"]
    L = dist(p0, p_to)
    ang = quat_angle(q0, quat_to)
    n_rot = int(math.ceil(ang / wmax))
    s = 0.0
    v = 0.0
    k = 0
    last = None
    fails = 0
    while True:
        k += 1
        if L > 1e-6:
            v = min(vmax, v + acc, max(acc, math.sqrt(2.0 * acc * max(0.0, L - s))))
            s = min(L, s + v)
            t = s / L
        else:
            t = 1.0
        tr = 1.0 if n_rot == 0 else min(1.0, k / float(n_rot))
        p = [p0[i] + t * (p_to[i] - p0[i]) for i in range(3)]
        qq = slerp(q0, quat_to, tr) if n_rot > 0 else quat_to
        st, qm, eep = current_state()
        qc = ik(p, qm, qq)
        if qc is None:
            fails += 1
            if fails > 5:
                log("move_pose: IK failing, abort at", [round(x, 4) for x in p])
                break
        else:
            last = qc
            if not tick(qc):
                break
        if t >= 1.0 and tr >= 1.0:
            break
        if k > 400:
            break
    POSE["quat"] = list(quat_to)
    if last is not None:
        settle(last, 8, 0.0006)
    return last


# ----------------------------------------------------------------- tip measurement
def live_depth():
    obs = get_observation([FRONT])
    rgb, depth, intr = frame_arrays(obs, FRONT)
    return rgb, depth_rows(depth)


def measure_tip(tcp, btop, D, h, w, want_dir=False, near=None):
    """Lowest robot point near the TCP (or, with `near`, within 2 cm of the predicted tip),
    above the button tops; optional stick axis fitted on all robot points around the tip."""
    pr = project(tcp if near is None else near)
    box = None
    if pr is not None:
        u0 = int(pr[0])
        v0 = int(pr[1])
        box = (v0 - 70, v0 + 90, u0 - 80, u0 + 80)
    P = unproject_image(D, h, w, box)
    allc = []
    for k in P:
        p = P[k]
        if p[2] < btop + 0.012 or p[2] > tcp[2] + 0.25:
            continue
        if math.sqrt((p[0] - tcp[0]) ** 2 + (p[1] - tcp[1]) ** 2) > 0.16:
            continue
        allc.append(p)
    cand = allc
    if near is not None:
        cand = [p for p in allc if math.sqrt((p[0] - near[0]) ** 2 + (p[1] - near[1]) ** 2) <= 0.02
                and p[2] >= near[2] - 0.02]
    if not cand:
        return None, None
    zmin = min(p[2] for p in cand)
    low = [p for p in cand if p[2] < zmin + 0.004]
    lx = sum(p[0] for p in low) / len(low)
    ly = sum(p[1] for p in low) / len(low)
    spread = max(math.sqrt((p[0] - lx) ** 2 + (p[1] - ly) ** 2) for p in low)
    prof = []
    for k in range(6):
        zl = zmin + 0.006 * k
        sl = [p for p in allc if zl <= p[2] < zl + 0.006 and
              math.sqrt((p[0] - lx) ** 2 + (p[1] - ly) ** 2) < 0.04]
        if sl:
            prof.append([round(zl, 3), len(sl), round(sum(p[0] for p in sl) / len(sl), 4),
                         round(sum(p[1] for p in sl) / len(sl), 4)])
    direction = None
    if want_dir:
        zr = want_dir if want_dir is not True else 0.035
        sel = []
        for p in allc:
            dz = p[2] - zmin
            if 0.004 <= dz <= zr:
                if math.sqrt((p[0] - lx) ** 2 + (p[1] - ly) ** 2) < 0.018:
                    sel.append(p)
        fx = fy = None
        for rnd in range(3):
            if len(sel) < 10:
                break
            rows = [[1.0, p[2] - zmin] for p in sel]
            fx = lstsq(rows, [p[0] for p in sel])
            fy = lstsq(rows, [p[1] for p in sel])
            if fx is None or fy is None:
                break
            res = []
            for p in sel:
                dz = p[2] - zmin
                res.append(math.sqrt((p[0] - fx[0] - fx[1] * dz) ** 2 + (p[1] - fy[0] - fy[1] * dz) ** 2))
            keep = [sel[k] for k in range(len(sel)) if res[k] < 0.004]
            if len(keep) == len(sel):
                break
            sel = keep
        if fx is not None and fy is not None and len(sel) >= 10:
            n = math.sqrt(fx[1] ** 2 + fy[1] ** 2 + 1.0)
            direction = [fx[1] / n, fy[1] / n, 1.0 / n]
            # visible straight run: highest inlier above the tip
            run = max(p[2] for p in sel) - zmin
            direction.append(run)
            log("stick axis from", len(sel), "pts run", round(run, 3), ": slope", round(fx[1], 3),
                round(fy[1], 3), "tilt deg", round(math.degrees(math.acos(direction[2])), 2))
    log("tip measure: cand", len(cand), "low", len(low), "spread", round(spread, 4), "profile", prof)
    return [lx, ly, zmin - 0.002], direction


def tcp_now():
    st, q, eep = current_state()
    return pos_of(eep)


def rotate_about_tip(tip, off, Rc):
    """Apply world rotation Rc to the hand, keeping the tip fixed; returns new offset."""
    Rcur = q2m(POSE["quat"])
    Rnew = mm(Rc, Rcur)
    off_local = mv(mt(Rcur), off)
    off_new = mv(Rnew, off_local)
    p_new = [tip[i] - off_new[i] for i in range(3)]
    qn = m2q(Rnew)
    move_pose(p_new, qn)
    return off_new


VERT = {"axis": None}


def verticalize(btop, iters=4):
    """Iteratively rotate the hand about the stick tip until the stick axis is vertical.
    A fitted axis is trusted when tilt <= 20 deg and the visible straight run is long;
    otherwise (stick hidden under the gripper) take a 15 deg step toward the hand axis,
    i.e. against the tip's lateral offset, and measure again from the new view."""
    tcp = tcp_now()
    rgb, Dm = live_depth()
    tip, u = measure_tip(tcp, btop, Dm, len(Dm), len(Dm[0]), 0.035)
    if tip is None:
        log("verticalize: tip not found")
        return None
    off = [tip[i] - tcp[i] for i in range(3)]
    tip0 = list(tip)
    hand_axis_xy = [tcp[0], tcp[1]]
    steps_done = 0
    fits_done = 0
    for it in range(iters):
        tilt = None
        if u is not None:
            tilt = math.acos(max(-1.0, min(1.0, u[2])))
        reliable = u is not None and tilt <= math.radians(20.0) and u[3] >= 0.022
        if reliable and tilt < math.radians(3.0 if fits_done == 0 else 5.0):
            log("verticalize it", it, ": tilt", round(math.degrees(tilt), 2), "deg -> done")
            return off
        if reliable and fits_done >= 1 and tilt > math.radians(9.0):
            log("verticalize it", it, ": residual", round(math.degrees(tilt), 2), "deg implausible -> stop")
            return off
        if not reliable and (steps_done >= 2 or fits_done >= 1):
            log("verticalize it", it, ": no reliable axis after", steps_done, "steps /", fits_done,
                "fits -> stop")
            return off
        if reliable:
            fits_done += 1
            axis = [u[1], -u[0], 0.0]
            ang = tilt
            how = "fit"
        else:
            # direction from the tip toward the hand axis (current hand pose)
            Rh = q2m(POSE["quat"])
            a_dir = mv(Rh, [0.0, 0.0, -1.0])  # hand approach axis reversed = up the hand
            tcp_c = tcp_now()
            # hand axis point at tip height
            if abs(a_dir[2]) > 1e-6:
                t = (tip[2] - tcp_c[2]) / a_dir[2]
            else:
                t = 0.0
            hx = tcp_c[0] + a_dir[0] * t
            hy = tcp_c[1] + a_dir[1] * t
            vx = hx - tip[0]
            vy = hy - tip[1]
            nv = math.sqrt(vx * vx + vy * vy)
            if nv < 0.004:
                log("verticalize it", it, ": unreliable fit and no lateral offset -> stop")
                return off
            axis = [vy / nv, -vx / nv, 0.0]
            ang = math.radians(15.0)
            how = "step toward hand axis"
            steps_done += 1
        log("verticalize it", it, how, "rotate", round(math.degrees(ang), 2), "deg about",
            [round(x, 3) for x in axis])
        off = rotate_about_tip(tip, off, rodrigues(axis, ang))
        if VERT["axis"] is None:
            VERT["axis"] = list(axis)
        tcp = tcp_now()
        pred = [tcp[i] + off[i] for i in range(3)]
        rgb, Dm = live_depth()
        tip2, u = measure_tip(tcp, btop, Dm, len(Dm), len(Dm[0]), 0.026, pred)
        if tip2 is not None and dist(tip2, pred) < 0.015:
            off = [tip2[i] - tcp[i] for i in range(3)]
            tip = tip2
        else:
            log("verticalize: re-measure rejected", tip2 and [round(x, 4) for x in tip2],
                "pred", [round(x, 4) for x in pred])
            tip = pred
            u = None
    return off


# ----------------------------------------------------------------- video decoding
def resolve_frames(video):
    for k in ("frames", "observations", "steps"):
        c = None
        try:
            if k == "frames":
                c = video.frames
            elif k == "observations":
                c = video.observations
            else:
                c = video.steps
        except Exception:
            c = item(video, k)
        if c is not None:
            lst = to_list(c)
            if lst is not None and len(lst) >= 2:
                return lst
    lst = None
    try:
        lst = [x for x in video]
    except Exception:
        lst = None
    if lst is not None and len(lst) >= 2 and keys_of(video) is None:
        return lst
    return None


def frame_tcp(f):
    st = None
    for k in ("robot_state", "state", "robot"):
        try:
            if k == "robot_state":
                st = f.robot_state
            elif k == "state":
                st = f.state
            else:
                st = f.robot
        except Exception:
            st = item(f, k)
        if st is not None:
            break
    src = st if st is not None else f
    for nm in ("end_effector_poses", "end_effector_pose", "eef_pose", "ee_pose", "tcp_pose"):
        v = None
        try:
            if nm == "end_effector_poses":
                v = src.end_effector_poses
            elif nm == "end_effector_pose":
                v = src.end_effector_pose
        except Exception:
            v = None
        if v is None:
            v = item(src, nm)
        if v is not None:
            p = pos_of(arm_entry(v))
            if p is None:
                p = pos_of(v)
            if p is not None:
                return p
    return None


def decode_demo(frames, h, w):
    """Return (sequence of (i,j), demo lattice, hover height) from the conditioning video."""
    rgb0, dep0, intr0 = frame_arrays(frames[0], FRONT)
    D0 = depth_rows(dep0)
    log("video frame0: rgb", rgb0 is not None, "depth", D0 is not None)
    if D0 is None:
        return None, None, None
    P0 = unproject_image(D0, h, w)
    tz0, cands = detect_buttons(P0, h, w)
    log("demo frame0 table z", round(tz0, 4), "button candidates", len(cands))
    lat = fit_lattice(cands)
    if lat is None:
        log("demo lattice fit failed")
        return None, None, None
    describe_lattice("demo", lat)
    # pixel windows for each cell
    cells = []
    for i in range(lat["ni"]):
        for j in range(lat["nj"]):
            xy = cell_xy(lat, i, j)
            pr = project([xy[0], xy[1], lat["top"]])
            if pr is None:
                continue
            cells.append((i, j, int(round(pr[0])), int(round(pr[1]))))
    # red decode over the demo part of the video (exclude final = execution start)
    rad = 3
    base = {}
    for (i, j, u, v) in cells:
        base[(i, j)] = red_in_window(rgb0, u, v, rad)
    lit_order = []
    lit_frame = {}
    nf = len(frames)
    max_lit = 0
    dark = 0
    for fi in range(1, nf - 1):
        rgb, dep, intr = frame_arrays(frames[fi], FRONT)
        if rgb is None:
            continue
        now = []
        for (i, j, u, v) in cells:
            c = red_in_window(rgb, u, v, rad)
            if c >= base[(i, j)] + 6:
                now.append((i, j))
        max_lit = max(max_lit, len(now))
        for c in now:
            if c not in lit_frame:
                lit_frame[c] = fi
                lit_order.append(c)
    log("red decode order", lit_order, "frames", [lit_frame[c] for c in lit_order])
    # robot-state dwell decode
    tcps = [frame_tcp(f) for f in frames[:-1]]
    dwell_seq = []
    dwell_z = []
    dwell_bad = 0
    if all(t is not None for t in tcps) and len(tcps) > 5:
        zmin = min(t[2] for t in tcps)
        still = 0
        for k in range(1, len(tcps)):
            sp = dist(tcps[k], tcps[k - 1])
            if sp < 0.001 and tcps[k][2] < zmin + 0.01:
                still += 1
            else:
                still = 0
            if still == 3:
                nc = nearest_cell(lat, tcps[k][:2])
                if len(dwell_z) < 12:
                    try:
                        rgbk, depk, intrk = frame_arrays(frames[k], FRONT)
                        Dk = depth_rows(depk)
                        tipk, nk = measure_tip(tcps[k], lat["top"], Dk, h, w)
                        if tipk is not None:
                            dwell_z.append(tipk[2])
                            log("demo dwell tip", [round(x, 4) for x in tipk], "tcp",
                                [round(x, 4) for x in tcps[k]])
                    except Exception as exc:
                        log("demo tip measure error", short(exc, 200))
                if nc[0] < 0.35 * lat["spacing"]:
                    if not dwell_seq or dwell_seq[-1] != (nc[1], nc[2]):
                        dwell_seq.append((nc[1], nc[2]))
                else:
                    dwell_bad += 1
                    log("dwell away from cell", [round(x, 3) for x in tcps[k]], "d", round(nc[0], 4))
        log("dwell decode", dwell_seq, "dwell z", [round(z, 4) for z in dwell_z[:12]])
    else:
        log("no robot states in video frames", sum(1 for t in tcps if t is not None), "of", len(tcps))
    hover = None
    if dwell_z:
        hover = median(dwell_z) - lat["top"]
        log("demo hover height above button tops", round(hover, 4))
    seq = lit_order
    if len(dwell_seq) >= 2 and not dwell_bad:
        if dwell_seq != lit_order:
            log("red and dwell decodes differ; using dwell (robot states are exact)")
        seq = dwell_seq
    elif len(lit_order) < 2 and len(dwell_seq) >= 2:
        seq = dwell_seq
    return seq, lat, hover


# ----------------------------------------------------------------- main
result = {"ok": False}
try:
    ctx = get_task_context()
    log("language:", short(ctx.language, 400))
except Exception as exc:
    log("task context error", short(exc))
try:
    log("controller meta:", short(cam_robomme.get_controller_metadata(), 2500))
except Exception as exc:
    log("controller meta error", short(exc))
try:
    log("task meta:", short(cam_robomme.get_task_metadata(), 1500))
except Exception as exc:
    log("task meta error", short(exc))

st0, q_start, eep_start = current_state()
p_start = pos_of(eep_start)
POSE["quat"] = quat_of(eep_start)
try:
    POSE["frame"] = eep_start.frame
except Exception:
    POSE["frame"] = None
try:
    EMB["name"] = st0.embodiment
except Exception:
    EMB["name"] = None
log("embodiment", EMB["name"])
BASE = None
try:
    BASE = st0.base_frame
except Exception:
    BASE = None
if POSE["frame"] is None:
    POSE["frame"] = BASE
log("start q", [round(x, 3) for x in q_start], "tcp", [round(x, 4) for x in p_start],
    "quat", POSE["quat"], "frame", POSE["frame"], "base", BASE)
log("robot state repr:", short(st0, 800))

obs0 = get_observation([FRONT])
log("observation repr:", short(obs0, 1200))
cam0 = cam_of(obs0, FRONT)
log("front camera repr:", short(cam0, 1500))
rgb_live, dep_live, intr_live = frame_arrays(obs0, FRONT)
D = depth_rows(dep_live)
h = len(D)
w = len(D[0])
cx, cy = principal_point(intr_live, h, w)
log("live depth", h, "x", w, "principal", cx, cy, "intr", short(intr_live, 200),
    "sample depth", D[h // 2][w // 2], D[h - 10][w // 2])

video = None
frames = None
try:
    video = cam_robomme.get_conditioning_video()
    log("video repr:", short(video, 800))
    log("video keys:", short(keys_of(video), 300))
    frames = resolve_frames(video)
except Exception as exc:
    log("conditioning video error", short(exc, 300))
if frames:
    log("video frames", len(frames))
    log("frame0 repr:", short(frames[0], 1500))
    log("frame0 keys:", short(keys_of(frames[0]), 300))
    result["video_frames"] = len(frames)

calib_ok = fit_unprojection(D, h, w, cx, cy, BASE)
result["calib_ok"] = calib_ok

seq = None
lat_d = None
hover = None
lat_e = None
if UNP["A"] is not None:
    P = unproject_image(D, h, w)
    tz, cands = detect_buttons(P, h, w)
    log("live table z", round(tz, 4), "button candidates", len(cands))
    lat_e = fit_lattice(cands)
    if lat_e is not None:
        describe_lattice("exec", lat_e)
    if frames:
        try:
            seq, lat_d, hover = decode_demo(frames, h, w)
        except Exception as exc:
            log("demo decode error", short(exc, 300))

if hover is None or not (0.015 < hover < 0.1):
    log("hover height fallback (was", hover, ")")
    hover = 0.053
result["sequence"] = seq
result["hover"] = hover

def est_ticks(xy_targets, n):
    """Ticks needed to finish the pattern from target n (motion + settle + dwell)."""
    tot = 0
    for k in range(n, len(xy_targets) - 1):
        d = dist(xy_targets[k], xy_targets[k + 1])
        tot += int(math.ceil(d / 0.026)) + 21
    return tot


def lit_at(lat, i, j, btop):
    xy = cell_xy(lat, i, j)
    pr = project([xy[0], xy[1], btop])
    if pr is None:
        return -1
    obs = get_observation([FRONT])
    rgb_n, dd, ii = frame_arrays(obs, FRONT)
    return red_in_window(rgb_n, int(round(pr[0])), int(round(pr[1])), 3)


def lit_all(lat, btop):
    obs = get_observation([FRONT])
    rgb_n, dd, ii = frame_arrays(obs, FRONT)
    out = []
    for i in range(lat["ni"]):
        for j in range(lat["nj"]):
            xy = cell_xy(lat, i, j)
            pr = project([xy[0], xy[1], btop])
            if pr is not None and red_in_window(rgb_n, int(round(pr[0])), int(round(pr[1])), 3) >= 4:
                out.append((i, j))
    return out


if seq and lat_e is not None and lat_d is not None:
    if lat_d["ni"] != lat_e["ni"] or lat_d["nj"] != lat_e["nj"]:
        log("WARNING lattice sizes differ demo", lat_d["ni"], lat_d["nj"], "exec", lat_e["ni"], lat_e["nj"])
    btop = lat_e["top"]
    ztip = btop + hover
    xy_targets = [cell_xy(lat_e, i, j) for (i, j) in seq]
    log("exec targets xy", [[round(x, 4) for x in t] for t in xy_targets], "tip z", round(ztip, 4))
    # 1. measure + verticalize above the grid centre, stick far above the buttons
    ctr = cell_xy(lat_e, (lat_e["ni"] - 1) / 2.0, (lat_e["nj"] - 1) / 2.0)
    meas = [ctr[0], ctr[1], btop + 0.16]
    log("measurement pose", [round(x, 4) for x in meas])
    move_pose(meas)
    off = verticalize(btop, 4)
    tcp = tcp_now()
    if off is None:
        log("tip not found; assuming tip 0.05 below TCP")
        off = [0.0, 0.0, -0.05]
    log("tcp", [round(x, 4) for x in tcp], "offset", [round(x, 4) for x in off],
        "quat", [round(x, 4) for x in POSE["quat"]], "ticks", STEPPER["ticks"])
    result["offset0"] = off
    lit_seen = []
    for n in range(len(seq)):
        T = [xy_targets[n][0], xy_targets[n][1], ztip]
        move_pose([T[i] - off[i] for i in range(3)])
        tcp = tcp_now()
        pred = [tcp[i] + off[i] for i in range(3)]
        rgb_m, D_m = live_depth()
        tip, u = measure_tip(tcp, btop, D_m, h, w, False, pred)
        if tip is not None and dist(tip, pred) < 0.012:
            err = [tip[0] - T[0], tip[1] - T[1], tip[2] - T[2]]
            log("target", n, seq[n], "tip err", [round(x, 4) for x in err], "ticks", STEPPER["ticks"])
            en = math.sqrt(err[0] ** 2 + err[1] ** 2)
            if en > 0.003 or abs(err[2]) > 0.005:
                off = [tip[i] - tcp[i] for i in range(3)]
                move_pose([T[i] - off[i] for i in range(3)])
        else:
            log("target", n, seq[n], "tip measurement rejected", tip and [round(x, 4) for x in tip],
                "pred", [round(x, 4) for x in pred], "ticks", STEPPER["ticks"])
        st, qd, eep = current_state()
        dwell(qd, 3)
        rc = lit_at(lat_e, seq[n][0], seq[n][1], btop)
        remaining_moves = len(seq) - 1 - n
        if rc < 4 and not STEPPER["terminated"] and n == 0:
            # registration needs the stick close to vertical (~5 deg): search the hand
            # orientation about the tip, watching the target's light.
            a1 = VERT["axis"] if VERT["axis"] is not None else [1.0, 0.0, 0.0]
            na = math.sqrt(a1[0] ** 2 + a1[1] ** 2)
            a1 = [a1[0] / na, a1[1] / na, 0.0]
            a2 = [-a1[1], a1[0], 0.0]
            d1 = [(a1[0] + a2[0]) / math.sqrt(2.0), (a1[1] + a2[1]) / math.sqrt(2.0), 0.0]
            d2 = [(a1[0] - a2[0]) / math.sqrt(2.0), (a1[1] - a2[1]) / math.sqrt(2.0), 0.0]
            cands = [(a1, 6.0), (a1, -6.0), (a2, 6.0), (a2, -6.0), (a1, 12.0), (a1, -12.0),
                     (a2, 12.0), (a2, -12.0), (d1, 8.5), (d1, -8.5), (d2, 8.5), (d2, -8.5)]
            cur = None
            found = False
            for ax_c, ang_c in cands:
                if STEPPER["terminated"] or STEPPER["ticks"] + 12 > 446 - est_ticks(xy_targets, n):
                    log("orientation search: tick budget reached")
                    break
                # undo previous candidate, apply new one (about the tip)
                tcp = tcp_now()
                tipp = [tcp[i] + off[i] for i in range(3)]
                Rstep = rodrigues(ax_c, math.radians(ang_c))
                if cur is not None:
                    Rstep = mm(Rstep, rodrigues(cur[0], math.radians(-cur[1])))
                off = rotate_about_tip(tipp, off, Rstep)
                cur = (ax_c, ang_c)
                tcp = tcp_now()
                pred = [tcp[i] + off[i] for i in range(3)]
                rgb_m, D_m = live_depth()
                tipm, um = measure_tip(tcp, btop, D_m, h, w, False, pred)
                if tipm is not None and dist(tipm, pred) < 0.012:
                    err = [tipm[i] - T[i] for i in range(3)]
                    if math.sqrt(err[0] ** 2 + err[1] ** 2) > 0.003 or abs(err[2]) > 0.005:
                        off = [tipm[i] - tcp[i] for i in range(3)]
                        move_pose([T[i] - off[i] for i in range(3)])
                st, qd, eep = current_state()
                dwell(qd, 3)
                rc = lit_at(lat_e, seq[n][0], seq[n][1], btop)
                log("orientation search", [round(x, 3) for x in ax_c], ang_c, "deg -> red px", rc,
                    "ticks", STEPPER["ticks"])
                if rc >= 4:
                    found = True
                    break
            if not found and cur is not None:
                tcp = tcp_now()
                tipp = [tcp[i] + off[i] for i in range(3)]
                off = rotate_about_tip(tipp, off, rodrigues(cur[0], math.radians(-cur[1])))
                log("orientation search failed; back to the measured orientation")
        elif rc < 4 and not STEPPER["terminated"] and STEPPER["ticks"] + 4 < 446 - est_ticks(xy_targets, n):
            dwell(qd, 4)
            rc2 = lit_at(lat_e, seq[n][0], seq[n][1], btop)
            log("target", n, "not lit after dwell (", rc, ") -> extra dwell", rc2)
            rc = rc2
        lit_seen.append(rc)
        if STEPPER["terminated"]:
            log("terminated after target", n)
            break
    log("red px per target", lit_seen, "ticks", STEPPER["ticks"])
    result["lit_counts"] = lit_seen
    try:
        result["lit_final"] = lit_all(lat_e, btop)
        log("lit at end", result["lit_final"])
    except Exception as exc:
        log("lit_all error", short(exc, 200))
    result["ok"] = True
else:
    log("missing decode: seq", seq, "lat_e", lat_e is not None, "lat_d", lat_d is not None)

st_end, q_end, eep_end = current_state()
result["final_tcp"] = pos_of(eep_end)
result["ticks"] = STEPPER["ticks"]
result["log"] = notes[-150:]
