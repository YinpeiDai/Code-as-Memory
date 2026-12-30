# PickHighlight v01 (RoboMME-Plus): white discs highlight some cubes for ~20-40 ticks after reset, then the
# cubes are repeatedly shuffled (groups of cubes swap places along arcs, ~35 ticks per shuffle, with a fixed
# quiet gap between shuffles).  The instruction is: press the button, pick up every highlighted cube one by
# one, press the button again.
#
# Approach:
#   * every control tick is driven by step() so that every frame can be observed;
#   * cubes are segmented from the front depth image against a fitted table plane (1/d affine in pixels),
#     and tracked tick by tick in image space (top-face centroids);
#   * highlighted cubes = white ring around the cube footprint while the discs are visible;
#   * pixel -> base-frame xy through a homography fitted at t0 from cube top-face clouds;
#   * the arm stays high (out of the camera's line of sight to the table) whenever a shuffle is running or
#     predicted, and goes low (grasp / place / press) only inside predicted quiet windows.
import math

CAM = "front"
ARM = "primary"
report = {"log": []}


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(report["log"]) < 600:
        report["log"].append(text[:300])


# ============================================================================ small math
def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    idx = int((len(ordered) - 1) * fraction)
    return ordered[max(0, min(len(ordered) - 1, idx))]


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
    p = (0.0, v[0], v[1], v[2])
    qc = (q[0], -q[1], -q[2], -q[3])
    r = qmul(qmul(q, p), qc)
    return (r[1], r[2], r[3])


def qz(angle):
    return (math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0))


def wrap(angle, period):
    return (angle + period / 2.0) % period - period / 2.0


def solve_linear(A, b):
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = c
        for r in range(c + 1, n):
            if abs(M[r][c]) > abs(M[piv][c]):
                piv = r
        M[c], M[piv] = M[piv], M[c]
        if abs(M[c][c]) < 1e-14:
            return None
        for r in range(n):
            if r != c:
                fct = M[r][c] / M[c][c]
                if fct != 0.0:
                    for k in range(c, n + 1):
                        M[r][k] -= fct * M[c][k]
    return [M[i][n] / M[i][i] for i in range(n)]


# ============================================================================ robot state
STATE = {"ticks": 0, "terminated": False, "q_cmd": None, "grip_cmd": 1.0, "embodiment": None, "reserve": 75,
         "step_fail": 0, "max_ticks": 1500}


def robot_state():
    return get_robot_state()


def joints_now():
    st = robot_state()
    return [float(v) for v in st.joint_positions[ARM]]


def ee_pose_now():
    return robot_state().end_effector_poses[ARM]


def gripper_now():
    st = robot_state()
    val = None
    for attempt in range(3):
        try:
            if attempt == 0:
                val = st.gripper_positions[ARM]
            elif attempt == 1:
                val = st.grippers[ARM]
            else:
                val = st.gripper_state[ARM]
            break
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


# ============================================================================ frames
FRAME = {"rgb_mode": None, "depth_mode": None, "fail": 0, "logged": False}


def nested(arr):
    try:
        return arr.tolist()
    except Exception:
        pass
    try:
        return [list(r) for r in arr]
    except Exception:
        return None


def camera_of(obs):
    cams = None
    try:
        cams = obs.cameras
    except Exception:
        cams = None
    if cams is None:
        try:
            cams = obs["cameras"]
        except Exception:
            cams = None
    if cams is None:
        return None
    for key in (CAM, CAM + "_rgb", CAM + "_camera"):
        try:
            return cams[key]
        except Exception:
            pass
    return None


def rgb_of(cam):
    img = None
    for attempt in range(4):
        try:
            if attempt == 0:
                img = cam.rgb
            elif attempt == 1:
                img = cam.image
            elif attempt == 2:
                img = cam["rgb"]
            else:
                img = cam.color
        except Exception:
            img = None
        if img is not None:
            break
    if img is None:
        return None
    rows = nested(img)
    if rows is None or len(rows) < 16:
        return None
    try:
        px = rows[len(rows) // 2][len(rows[0]) // 2]
        if len(px) < 3:
            return None
    except Exception:
        return None
    # normalise floats in [0,1] to 0..255
    peak = 0.0
    for y in range(0, len(rows), 16):
        for x in range(0, len(rows[0]), 16):
            p = rows[y][x]
            m = max(float(p[0]), float(p[1]), float(p[2]))
            if m > peak:
                peak = m
    if peak <= 1.0001:
        rows = [[[float(p[0]) * 255.0, float(p[1]) * 255.0, float(p[2]) * 255.0] for p in row] for row in rows]
    return rows


def depth_of(cam):
    d = None
    for attempt in range(4):
        try:
            if attempt == 0:
                d = cam.depth
            elif attempt == 1:
                d = cam["depth"]
            elif attempt == 2:
                d = cam.depth_image
            else:
                d = cam.depth_m
        except Exception:
            d = None
        if d is not None:
            break
    if d is None:
        return None
    rows = nested(d)
    if rows is None or len(rows) < 16:
        return None
    first = rows[0][0]
    flat = True
    try:
        float(first)
    except Exception:
        flat = False
    if not flat:
        rows = [[float(p[0]) for p in row] for row in rows]
    return rows


def grab():
    """(rgb rows, depth rows) of the current front image, or (None, None)."""
    try:
        obs = get_observation([CAM])
    except Exception:
        try:
            obs = get_observation()
        except Exception as exc:
            FRAME["fail"] += 1
            if FRAME["fail"] < 4:
                log("get_observation failed", str(exc)[:200])
            return None, None
    cam = camera_of(obs)
    if cam is None:
        FRAME["fail"] += 1
        if FRAME["fail"] < 4:
            log("no camera entry; obs:", str(obs)[:300])
        return None, None
    if not FRAME["logged"]:
        FRAME["logged"] = True
        log("camera entry:", str(cam)[:500])
    rgb = rgb_of(cam)
    dep = depth_of(cam)
    return rgb, dep


# ============================================================================ depth-plane perception
def fit_plane(depth, box, keep, stride):
    x0, y0, x1, y1 = box
    S = [[0.0] * 3 for i in range(3)]
    B = [0.0, 0.0, 0.0]
    n = 0
    for v in range(y0, y1 + 1, stride):
        row = depth[v]
        for u in range(x0, x1 + 1, stride):
            d = row[u]
            if not (d > 0) or not keep(u, v):
                continue
            y = 1.0 / d
            vec = (float(u), float(v), 1.0)
            for i in range(3):
                B[i] += vec[i] * y
                for j in range(3):
                    S[i][j] += vec[i] * vec[j]
            n += 1
    if n < 50:
        return None
    return solve_linear(S, B)


def table_plane(depth):
    h = len(depth)
    w = len(depth[0])
    box = (0, 0, w - 1, h - 1)
    coef = fit_plane(depth, box, lambda u, v: True, 2)
    for it in range(4):
        if coef is None:
            return None
        c0 = coef
        coef = fit_plane(depth, box, lambda u, v: abs(depth[v][u] * (c0[0] * u + c0[1] * v + c0[2]) - 1.0) < 0.01, 2)
    return coef


def saturation(px):
    return max(px[0], px[1], px[2]) - min(px[0], px[1], px[2])


def is_white(px):
    mn = min(px[0], px[1], px[2])
    return mn > 175 and max(px[0], px[1], px[2]) - mn < 35


PERC = {"coef": None, "htop": None, "lo": None, "hi": None, "roi": None, "sat_min": 18, "w": 256, "h": 256}


def hfrac(depth, u, v):
    a, b, c = PERC["coef"]
    d = depth[v][u]
    if not (d > 0):
        return -1.0
    return 1.0 - d * (a * u + b * v + c)


def components(rgb, depth, box, lo, hi, sat_min, min_px, keep_pixels, arm_out=None):
    x0, y0, x1, y1 = box
    a, b, c = PERC["coef"]
    arm_hf = PERC.get("arm_hf")
    if arm_hf is None:
        arm_out = None
    on = {}
    for v in range(y0, y1 + 1):
        drow = depth[v]
        crow = rgb[v]
        base = b * v + c
        for u in range(x0, x1 + 1):
            d = drow[u]
            if not (d > 0):
                continue
            hf = 1.0 - d * (a * u + base)
            if hf < lo or hf > hi:
                if arm_out is not None and hf > arm_hf:
                    # higher than any cube top: robot arm / hand
                    arm_out.add((u, v))
                continue
            px = crow[u]
            if max(px[0], px[1], px[2]) - min(px[0], px[1], px[2]) < sat_min:
                continue
            on[(u, v)] = hf
    comps = []
    seen = set()
    for key in on:
        if key in seen:
            continue
        stack = [key]
        seen.add(key)
        pix = []
        hmax = 0.0
        while stack:
            p = stack.pop()
            pix.append(p)
            hf = on[p]
            if hf > hmax:
                hmax = hf
            for q in ((p[0] + 1, p[1]), (p[0] - 1, p[1]), (p[0], p[1] + 1), (p[0], p[1] - 1)):
                if q in on and q not in seen:
                    seen.add(q)
                    stack.append(q)
        if len(pix) >= min_px:
            cnt = len(pix)
            us = [p[0] for p in pix]
            vs = [p[1] for p in pix]
            comp = {"u": sum(us) / float(cnt), "v": sum(vs) / float(cnt), "n": cnt, "hmax": hmax,
                    "box": (min(us), min(vs), max(us), max(vs))}
            if keep_pixels:
                comp["pix"] = pix
            comps.append(comp)
    return comps


def top_dets(rgb, depth, keep_pixels):
    arm = set()
    dets = components(rgb, depth, PERC["roi"], PERC["lo"], PERC["hi"], PERC["sat_min"], 4, keep_pixels, arm)
    TRK["arm_set"] = arm
    return dets


def expected_size(u, v):
    """Expected top-face pixel count at (u, v): scales with 1/depth^2 of the table plane."""
    a, b, c = PERC["coef"]
    inv = a * u + b * v + c
    return PERC["size_k"] * inv * inv


def ring_scores(rgb0, rgb1, depth, tracks, raise_lo, radius, ring_w):
    h = len(depth)
    w = len(depth[0])
    out = {}
    for t in tracks:
        cu = int(round(t["u"]))
        cv = int(round(t["v"]))
        x0 = max(0, cu - radius - ring_w)
        x1 = min(w - 1, cu + radius + ring_w)
        y0 = max(0, cv - radius - ring_w)
        y1 = min(h - 1, cv + radius + ring_w)
        raised = set()
        for v in range(y0, y1 + 1):
            for u in range(x0, x1 + 1):
                if hfrac(depth, u, v) > raise_lo:
                    raised.add((u, v))
        start = (cu, cv)
        if start not in raised:
            best = None
            for p in raised:
                dd = (p[0] - cu) ** 2 + (p[1] - cv) ** 2
                if best is None or dd < best[0]:
                    best = (dd, p)
            if best is None or best[0] > 9:
                out[t["id"]] = 0.0
                continue
            start = best[1]
        blob = set([start])
        stack = [start]
        while stack:
            p = stack.pop()
            for q in ((p[0] + 1, p[1]), (p[0] - 1, p[1]), (p[0], p[1] + 1), (p[0], p[1] - 1)):
                if q in raised and q not in blob and abs(q[0] - cu) <= radius and abs(q[1] - cv) <= radius:
                    blob.add(q)
                    stack.append(q)
        ring = set()
        for p in blob:
            for du in range(-ring_w, ring_w + 1):
                for dv in range(-ring_w, ring_w + 1):
                    q = (p[0] + du, p[1] + dv)
                    if q in blob or q in raised:
                        continue
                    if 0 <= q[0] < w and 0 <= q[1] < h:
                        ring.add(q)
        white = 0
        for q in ring:
            if disc_pixel(rgb0, rgb1, depth, q[0], q[1]):
                white += 1
        out[t["id"]] = white / float(max(1, len(ring)))
    return out


def disc_pixel(rgb0, rgb1, depth, u, v):
    """A highlight disc pixel: turned white, or a thin raised layer appeared on bare table (lighting-independent)."""
    p1 = rgb1[v][u]
    p0 = rgb0[v][u]
    if is_white(p1) and not is_white(p0) and (p1[0] + p1[1] + p1[2]) - (p0[0] + p0[1] + p0[2]) > 60:
        return True
    dep0 = LIVE.get("dep0")
    if dep0 is None or depth is None:
        return False
    h1 = hfrac(depth, u, v)
    if h1 < 0.12 * PERC["htop"] or h1 > 0.38 * PERC["htop"]:
        return False
    h0 = hfrac(dep0, u, v)
    if h0 > 0.05 * PERC["htop"] or h0 < -0.05 * PERC["htop"]:
        return False
    # flat-ish and brighter-or-equal (a disc never darkens the table much)
    return (p1[0] + p1[1] + p1[2]) - (p0[0] + p0[1] + p0[2]) > -30


def new_white_count(rgb0, rgb1, box, depth):
    x0, y0, x1, y1 = box
    n = 0
    for v in range(y0, y1 + 1, 2):
        for u in range(x0, x1 + 1, 2):
            if disc_pixel(rgb0, rgb1, depth, u, v):
                n += 1
    return n


# ============================================================================ tracker
TRK = {"tracks": [], "gate": 6.0, "regate": 30.0, "moving": [], "last_dets": [], "arm_px": None, "arm_r": 28.0}


def trk_init(dets, tick):
    TRK["tracks"] = []
    for i, d in enumerate(dets):
        TRK["tracks"].append({"id": i, "u": d["u"], "v": d["v"], "n": d["n"], "n0": d["n"], "seen": tick,
                              "hl": False, "ring": 0.0, "done": False, "held": False, "moved": -1000,
                              "attempts": 0})


def det_near_arm(d):
    arm = TRK.get("arm_set")
    if arm and "box" in d:
        # the hand close to the camera covers far more than a disc around the TCP pixel:
        # any detection touching pixels higher than a cube top may be partially occluded
        x0, y0, x1, y1 = d["box"]
        m = 3
        for v in range(y0 - m, y1 + m + 1):
            for u in range(x0 - m, x1 + m + 1):
                if (u, v) in arm:
                    return True
    ap = TRK.get("arm_px")
    if ap is None:
        return False
    r = TRK["arm_r"] * PERC["w"] / 256.0
    if (d["u"] - ap[0]) ** 2 + (d["v"] - ap[1]) ** 2 < r * r:
        return True
    # the forearm rises from the gripper towards the robot base at the far (top) edge of the image
    if abs(d["u"] - ap[0]) < 1.2 * r and d["v"] < ap[1]:
        return True
    return False


def consolidate(tick, why):
    """One-to-one re-association of every free track with the current detections (all cubes visible)."""
    dets = TRK["last_dets"]
    tracks = [t for t in TRK["tracks"] if not t["held"]]
    if len(dets) != len(tracks):
        CONS["skipped"] += 1
        if CONS["skipped"] <= 6:
            log("consolidate(%s) skipped at %d: %d dets vs %d tracks" % (why, tick, len(dets), len(tracks)))
        return False
    pairs = []
    for i, t in enumerate(tracks):
        for j, d in enumerate(dets):
            pairs.append(((t["u"] - d["u"]) ** 2 + (t["v"] - d["v"]) ** 2, i, j))
    pairs.sort()
    used_t = set()
    used_d = set()
    moves = []
    for dist2, i, j in pairs:
        if i in used_t or j in used_d:
            continue
        t = tracks[i]
        d = dets[j]
        if dist2 > 4.0:
            moves.append((t["id"], round(math.sqrt(dist2), 1), t["hl"], t["done"]))
        t["u"] = d["u"]
        t["v"] = d["v"]
        t["n"] = d["n"]
        t["seen"] = tick
        used_t.add(i)
        used_d.add(j)
    CONS["runs"] += 1
    if moves:
        CONS["fixes"] += 1
        log("consolidate(%s) at %d moved tracks:" % (why, tick), moves)
    return True


CONS = {"runs": 0, "fixes": 0, "skipped": 0}


def trk_update(dets, tick):
    tracks = [t for t in TRK["tracks"] if not t["held"]]
    pairs = []
    for i, t in enumerate(tracks):
        pu = t["u"] + t.get("vu", 0.0)
        pv = t["v"] + t.get("vv", 0.0)
        for j, d in enumerate(dets):
            du = pu - d["u"]
            dv = pv - d["v"]
            dist2 = du * du + dv * dv
            if dist2 <= TRK["regate"] * TRK["regate"]:
                pairs.append((dist2, i, j))
    pairs.sort()
    used_t = set()
    used_d = set()
    moving = 0
    for phase in (0, 1):
        g2 = TRK["gate"] * TRK["gate"] if phase == 0 else TRK["regate"] * TRK["regate"]
        for dist2, i, j in pairs:
            if i in used_t or j in used_d or dist2 > g2:
                continue
            t = tracks[i]
            if phase == 1 and t["seen"] >= tick - 1:
                continue
            d = dets[j]
            if phase == 1 and det_near_arm(d):
                continue
            disp2 = (d["u"] - t["u"]) ** 2 + (d["v"] - t["v"]) ** 2
            size_ok = d["n"] >= 0.7 * t["n0"]
            # slow motion (arc start / end) shows as displacement accumulated over three ticks
            slow = False
            hist = t.get("hist")
            if phase == 0 and hist and hist[0][0] == tick - 3 and t["seen"] == tick - 1:
                slow = (d["u"] - hist[0][1]) ** 2 + (d["v"] - hist[0][2]) ** 2 > 2.25
            if phase == 0 and (disp2 > 1.0 or slow) and size_ok:
                if not det_near_arm(d):
                    moving += 1
                    t["moved"] = tick
            if phase == 0 and t["seen"] == tick - 1:
                t["vu"] = 0.5 * t.get("vu", 0.0) + 0.5 * (d["u"] - t["u"])
                t["vv"] = 0.5 * t.get("vv", 0.0) + 0.5 * (d["v"] - t["v"])
            else:
                t["vu"] = 0.0
                t["vv"] = 0.0
            t["u"] = d["u"]
            t["v"] = d["v"]
            t["n"] = d["n"]
            t["seen"] = tick
            h = t.get("hist") or []
            h.append((tick, d["u"], d["v"]))
            t["hist"] = h[-4:]
            used_t.add(i)
            used_d.add(j)
    for t in tracks:
        if t["seen"] != tick:
            t["hist"] = []
            t["vu"] = 0.0
            t["vv"] = 0.0
    TRK["last_dets"] = dets
    return moving


# ============================================================================ shuffle timing
SHUF = {"active": False, "starts": [], "ends": [], "hist": [], "quiet_run": 0, "last_motion": -1000,
        "gap_default": 44, "dur_default": 40, "min_dur": 18, "min_gap": 25}


def shuffle_observe(moving, tick):
    flag = moving >= 1
    SHUF["hist"].append(flag)
    if len(SHUF["hist"]) > 6:
        SHUF["hist"] = SHUF["hist"][-6:]
    if flag:
        SHUF["last_motion"] = tick
    recent = SHUF["hist"][-3:]
    if not SHUF["active"]:
        if sum(1 for f in recent if f) >= 2:
            SHUF["active"] = True
            if SHUF["ends"] and len(SHUF["ends"]) == len(SHUF["starts"]) and tick - 2 - SHUF["ends"][-1] < 12:
                # motion resumed right after an end: that end was a lull inside the same shuffle
                SHUF["ends"].pop()
                log("shuffle resumed ~%d (reopened)" % (tick - 2))
            else:
                SHUF["starts"].append(tick - 2)
                log("shuffle start ~%d (moving=%d)" % (tick - 2, moving))
    else:
        if tick - SHUF["last_motion"] >= 4:
            SHUF["active"] = False
            dur = SHUF["last_motion"] - SHUF["starts"][-1]
            if dur < SHUF["min_dur"]:
                # transient (arm occlusion jitter), not a shuffle
                SHUF["starts"].pop()
                log("discarded short motion event (dur %d) at %d" % (dur, SHUF["last_motion"]))
            else:
                SHUF["ends"].append(SHUF["last_motion"])
                log("shuffle end %d (dur %d)" % (SHUF["last_motion"], dur))
                SHUF["need_cons"] = True


def shuffle_gap():
    gaps = []
    for k in range(1, len(SHUF["starts"])):
        if k - 1 < len(SHUF["ends"]):
            g = SHUF["starts"][k] - SHUF["ends"][k - 1]
            if g >= SHUF["min_gap"]:
                gaps.append(g)
    if not gaps:
        return None
    return min(gaps)


def shuffle_duration():
    durs = []
    for k in range(len(SHUF["ends"])):
        durs.append(SHUF["ends"][k] - SHUF["starts"][k])
    durs = [d for d in durs if d > 15]
    if not durs:
        return SHUF["dur_default"]
    return max(durs)


def quiet_left(tick):
    """Ticks until the next shuffle is expected to start (0 while one is running)."""
    if SHUF["active"]:
        return 0
    if not SHUF["ends"]:
        return 999
    g = shuffle_gap()
    if g is None:
        g = SHUF["gap_default"]
    nxt = SHUF["ends"][-1] + g
    return nxt - tick


# ============================================================================ geometry: pixel -> base xy
GEO = {"H": None, "Hinv": None, "ztop": None, "edge": None, "table": None}


def fit_homography(pairs):
    # pairs: [((u, v), (x, y))]; normalised pixels for conditioning
    A = [[0.0] * 8 for i in range(8)]
    B = [0.0] * 8
    for (u, v), (x, y) in pairs:
        un = u / 256.0
        vn = v / 256.0
        rows = [([un, vn, 1.0, 0.0, 0.0, 0.0, -un * x, -vn * x], x),
                ([0.0, 0.0, 0.0, un, vn, 1.0, -un * y, -vn * y], y)]
        for r, rhs in rows:
            for i in range(8):
                B[i] += r[i] * rhs
                for j in range(8):
                    A[i][j] += r[i] * r[j]
    h = solve_linear(A, B)
    if h is None:
        return None
    return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]]


def apply_h(H, u, v):
    un = u / 256.0
    vn = v / 256.0
    w = H[2][0] * un + H[2][1] * vn + H[2][2]
    return ((H[0][0] * un + H[0][1] * vn + H[0][2]) / w, (H[1][0] * un + H[1][1] * vn + H[1][2]) / w)


def inv3(M):
    a, b, c = M[0]
    d, e, f = M[1]
    g, h, i = M[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-18:
        return None
    return [[(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
            [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
            [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]]


def xy_to_px(x, y):
    Hi = GEO["Hinv"]
    w = Hi[2][0] * x + Hi[2][1] * y + Hi[2][2]
    un = (Hi[0][0] * x + Hi[0][1] * y + Hi[0][2]) / w
    vn = (Hi[1][0] * x + Hi[1][1] * y + Hi[1][2]) / w
    return (un * 256.0, vn * 256.0)


def min_area_yaw(pts):
    best = None
    for deg in range(0, 90, 3):
        t = math.radians(deg)
        c = math.cos(t)
        s = math.sin(t)
        us = [p[0] * c + p[1] * s for p in pts]
        vs = [-p[0] * s + p[1] * c for p in pts]
        area = (max(us) - min(us)) * (max(vs) - min(vs))
        if best is None or area < best[0]:
            best = (area, t, max(us) - min(us), max(vs) - min(vs))
    t0 = best[1]
    for k in range(-6, 7):
        t = t0 + math.radians(0.5 * k)
        c = math.cos(t)
        s = math.sin(t)
        us = [p[0] * c + p[1] * s for p in pts]
        vs = [-p[0] * s + p[1] * c for p in pts]
        area = (max(us) - min(us)) * (max(vs) - min(vs))
        if area < best[0]:
            best = (area, t, max(us) - min(us), max(vs) - min(vs))
    return best[1], best[2], best[3]


def cloud_from_mask_obj(mask_obj):
    base = robot_state().base_frame
    for attempt in range(3):
        try:
            if attempt == 0:
                pc = mask_to_point_cloud(mask_obj, CAM, target_frame=base)
            elif attempt == 1:
                pc = mask_to_point_cloud(mask_obj.mask, CAM, target_frame=base)
            else:
                pc = mask_to_point_cloud(mask_obj, CAM)
            pts = [(float(p[0]), float(p[1]), float(p[2])) for p in pc.points]
            if pts:
                return pts
        except Exception as exc:
            if attempt == 2 and CLOUD["errs"] < 6:
                CLOUD["errs"] += 1
                log("mask_to_point_cloud failed:", str(exc)[:200])
    return []


CLOUD = {"custom_ok": None, "errs": 0}


def custom_mask(pixels):
    h = PERC["h"]
    w = PERC["w"]
    m = [[False] * w for y in range(h)]
    for p in pixels:
        m[p[1]][p[0]] = True
    return m


def seg_list(found):
    out = []
    try:
        if not bool(found.ok):
            return out
    except Exception:
        pass
    segs = None
    try:
        segs = list(found.segmentations)
    except Exception:
        segs = None
    if segs is not None:
        for s in segs:
            box = None
            score = 0.0
            try:
                box = [float(v) for v in s.box_xyxy]
            except Exception:
                try:
                    box = [float(v) for v in s.box]
                except Exception:
                    box = None
            try:
                score = float(s.score)
            except Exception:
                score = 0.0
            out.append({"box": box, "score": score, "mask": s})
        return out
    masks = None
    boxes = None
    scores = None
    try:
        masks = list(found.masks)
    except Exception:
        masks = None
    try:
        boxes = list(found.boxes)
    except Exception:
        boxes = None
    try:
        scores = list(found.scores)
    except Exception:
        scores = None
    if masks is None:
        return out
    for i in range(len(masks)):
        box = None
        score = 0.0
        try:
            box = [float(v) for v in boxes[i]]
        except Exception:
            box = None
        try:
            score = float(scores[i])
        except Exception:
            score = 0.0
        out.append({"box": box, "score": score, "mask": masks[i]})
    return out


def top_face_points(pixels, u, v):
    """3D base-frame points of a cube top face given its pixels; custom mask first, SAM point second."""
    pts = []
    if CLOUD["custom_ok"] is not False:
        try:
            pts = cloud_from_mask_obj(custom_mask(pixels))
        except Exception as exc:
            pts = []
            log("custom mask cloud raised", str(exc)[:200])
        if CLOUD["custom_ok"] is None:
            CLOUD["custom_ok"] = len(pts) >= 4
            log("custom-mask point clouds usable:", CLOUD["custom_ok"], len(pts))
        if len(pts) >= 4:
            return pts, "custom"
    try:
        found = segment_points(CAM, [[float(u), float(v)]])
    except Exception as exc:
        log("segment_points failed", str(exc)[:200])
        return [], "none"
    cands = seg_list(found)
    if not cands:
        return [], "none"
    pts = cloud_from_mask_obj(cands[0]["mask"])
    if len(pts) < 10:
        return [], "none"
    zs = [p[2] for p in pts]
    top = quantile(zs, 0.97)
    face = [p for p in pts if p[2] > top - 0.006]
    return face, "sam"


def calibrate_geometry(rgb, depth, dets):
    """Fit pixel->base-xy homography of the cube-top plane from the static scene at t0."""
    strict = components(rgb, depth, PERC["roi"], PERC["lo2"], PERC["hi"], PERC["sat_min"], 4, True)
    pairs = []
    tops = []
    edges = []
    for d in strict:
        if d["n"] < 6:
            continue
        pts, how = top_face_points(d["pix"], d["u"], d["v"])
        if len(pts) < 4:
            continue
        zs = [p[2] for p in pts]
        zmed = quantile(zs, 0.5)
        face = [p for p in pts if abs(p[2] - zmed) < 0.008]
        if len(face) < 4:
            continue
        cx = sum(p[0] for p in face) / len(face)
        cy = sum(p[1] for p in face) / len(face)
        pairs.append(((d["u"], d["v"]), (cx, cy)))
        tops.append(zmed)
        if how == "sam" or how == "custom":
            yaw, eu, ev = min_area_yaw([(p[0], p[1]) for p in face])
            edges.append(max(eu, ev))
        if len(pairs) >= 12:
            break
    log("homography pairs:", len(pairs), "tops", [round(z, 3) for z in tops[:12]])
    if len(pairs) < 5:
        return False
    H = fit_homography(pairs)
    if H is None:
        return False
    errs = []
    for (u, v), (x, y) in pairs:
        px, py = apply_h(H, u, v)
        errs.append(math.sqrt((px - x) ** 2 + (py - y) ** 2))
    log("homography residuals mm:", [round(1000 * e, 1) for e in errs])
    # drop outliers once
    if max(errs) > 0.006 and len(pairs) > 6:
        keep = [pairs[i] for i in range(len(pairs)) if errs[i] <= max(0.004, quantile(errs, 0.6) * 2.0)]
        if len(keep) >= 5:
            H2 = fit_homography(keep)
            if H2 is not None:
                H = H2
                log("homography refit on", len(keep), "pairs")
    GEO["H"] = H
    GEO["Hinv"] = inv3(H)
    GEO["ztop"] = quantile(tops, 0.5)
    GEO["edge"] = quantile(edges, 0.5) if edges else None
    return True


def cube_pose_from_pixels(pix):
    """Top-face xy centre and yaw (mod 90 deg) of a cube from its strict top-face pixels."""
    pts = [apply_h(GEO["H"], p[0], p[1]) for p in pix]
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    yaw, eu, ev = min_area_yaw(pts)
    return cx, cy, yaw, max(eu, ev)


def blob_near(rgb, depth, u, v, radius):
    """Strict top-face blob nearest (u, v) within a window."""
    w = PERC["w"]
    h = PERC["h"]
    box = (max(0, int(u) - radius), max(0, int(v) - radius), min(w - 1, int(u) + radius), min(h - 1, int(v) + radius))
    comps = components(rgb, depth, box, PERC["lo2"], PERC["hi"], PERC["sat_min"], 4, True)
    best = None
    for c in comps:
        dd = (c["u"] - u) ** 2 + (c["v"] - v) ** 2
        if best is None or dd < best[0]:
            best = (dd, c)
    if best is None or best[0] > 36:
        return None
    return best[1]


# ============================================================================ motion
def ik_joints(res):
    for attempt in range(4):
        try:
            if attempt == 0:
                q = res.joint_positions
            elif attempt == 1:
                q = res.joints
            elif attempt == 2:
                q = res.solution
            else:
                q = res.q
            if q is None:
                continue
            try:
                q = q[ARM]
            except Exception:
                pass
            q = [float(x) for x in q]
            if len(q) >= 7:
                return q[:7]
        except Exception:
            pass
    return None


IKLOG = {"n": 0}


def make_pose(pos, quat):
    return Pose((float(pos[0]), float(pos[1]), float(pos[2])),
                (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])), robot_state().base_frame)


def ik(pos, quat, seed):
    try:
        res = solve_ik(make_pose(pos, quat), seed_joints=seed)
    except Exception as exc:
        log("solve_ik raised", str(exc)[:200])
        return None
    ok = False
    try:
        ok = bool(res.ok)
    except Exception:
        ok = False
    if IKLOG["n"] < 2:
        IKLOG["n"] += 1
        log("ik result:", str(res)[:400])
    if not ok:
        try:
            log("ik failed for", [round(v, 3) for v in pos], str(res.error)[:200])
        except Exception:
            log("ik failed for", [round(v, 3) for v in pos])
        return None
    return ik_joints(res)


def send(q, grip):
    if STATE["terminated"]:
        return False
    if STATE["ticks"] >= STATE["max_ticks"] - 1:
        STATE["terminated"] = True
        return False
    action = None
    try:
        cmd = ArmCommand("joint_position", list(q), gripper_position=float(grip), embodiment=STATE["embodiment"])
        action = RobotAction(arms={ARM: cmd})
    except Exception:
        try:
            cmd = ArmCommand("joint_position", list(q), gripper_position=float(grip))
            action = RobotAction(arms={ARM: cmd})
        except Exception as exc:
            log("cannot build action", str(exc)[:200])
            STATE["terminated"] = True
            return False
    try:
        res = step(action)
    except Exception as exc:
        STATE["step_fail"] += 1
        log("step raised", str(exc)[:200])
        if STATE["step_fail"] > 3:
            STATE["terminated"] = True
        return False
    STATE["ticks"] += 1
    STATE["q_cmd"] = list(q)
    STATE["grip_cmd"] = grip
    try:
        if bool(res.terminated) or bool(res.truncated):
            STATE["terminated"] = True
            log("episode terminated at tick", STATE["ticks"])
    except Exception:
        pass
    after_tick()
    return True


def hold(n, grip=None):
    g = STATE["grip_cmd"] if grip is None else grip
    q = STATE["q_cmd"] if STATE["q_cmd"] is not None else joints_now()
    for k in range(n):
        if not send(q, g):
            return


MOT = {"max_dq": 0.05, "abort": None, "v_per_dq": 0.40, "ik_fail": 0}


def quat_slerp(q0, q1, f):
    dot = sum(q0[i] * q1[i] for i in range(4))
    if dot < 0:
        q1 = tuple(-v for v in q1)
        dot = -dot
    if dot > 0.9995:
        q = [q0[i] + (q1[i] - q0[i]) * f for i in range(4)]
    else:
        th = math.acos(min(1.0, dot))
        s0 = math.sin((1 - f) * th) / math.sin(th)
        s1 = math.sin(f * th) / math.sin(th)
        q = [s0 * q0[i] + s1 * q1[i] for i in range(4)]
    n = math.sqrt(sum(v * v for v in q))
    return tuple(v / n for v in q)


def quat_angle(q0, q1):
    dot = abs(sum(q0[i] * q1[i] for i in range(4)))
    return 2.0 * math.acos(min(1.0, dot))


def tcp_cmd_now():
    if STATE.get("tcp_cmd") is None:
        p = ee_pose_now()
        STATE["tcp_cmd"] = tuple(float(v) for v in p.position)
        STATE["quat_cmd"] = tuple(float(v) for v in p.quaternion_wxyz)
    return STATE["tcp_cmd"], STATE["quat_cmd"]


def path_ticks(pos, quat, v):
    p0, q0 = tcp_cmd_now()
    dist = math.sqrt(sum((pos[i] - p0[i]) ** 2 for i in range(3)))
    ang = quat_angle(q0, quat)
    return max(1, int(math.ceil(max(dist / v, ang / 0.08))))


def cart_move(pos, quat, grip, v, settle_max, tol, abort_check):
    """Straight-line TCP motion (smoothstep profile, average speed v m/tick), one IK solve per tick."""
    p0, q0 = tcp_cmd_now()
    n = path_ticks(pos, quat, v)
    last_q = None
    for k in range(1, n + 1):
        f = k / float(n)
        if n > 3:
            f = f * f * (3.0 - 2.0 * f)
        p = tuple(p0[i] + (pos[i] - p0[i]) * f for i in range(3))
        q = quat_slerp(q0, quat, f)
        seed = STATE["q_cmd"] if STATE["q_cmd"] is not None else joints_now()
        qj = ik(p, q, seed)
        if qj is None:
            MOT["ik_fail"] += 1
            if k < n:
                continue
            return False
        last_q = qj
        if not send(qj, grip):
            return False
        STATE["tcp_cmd"] = p
        STATE["quat_cmd"] = q
        if abort_check is not None and abort_check():
            return False
    if last_q is None:
        return False
    for k in range(settle_max):
        m = ee_pose_now().position
        err = math.sqrt(sum((float(m[i]) - pos[i]) ** 2 for i in range(3)))
        if err < tol:
            break
        if not send(last_q, grip):
            return False
        if abort_check is not None and abort_check():
            return False
    return True


def goto(pos, quat, grip, max_dq=None, settle_tol=0.004, settle_max=3, abort_check=None):
    v = (max_dq if max_dq is not None else MOT["max_dq"]) * MOT["v_per_dq"]
    return cart_move(pos, quat, grip, v, settle_max, settle_tol, abort_check)


def ticks_for(pos, quat, max_dq):
    v = max_dq * MOT["v_per_dq"]
    return path_ticks(pos, quat, v), None


def set_grip(value, n):
    q = STATE["q_cmd"] if STATE["q_cmd"] is not None else joints_now()
    for k in range(n):
        if not send(q, value):
            return


# ============================================================================ per-tick hook
LIVE = {"rgb0": None, "rgb": None, "depth": None, "hl_phase": "waiting", "hl_frames": 0, "white_seen": 0,
        "white_gone": 0, "tracking": False}


def after_tick():
    if not LIVE["tracking"]:
        return
    rgb, dep = grab()
    if rgb is None or dep is None:
        return
    LIVE["rgb"] = rgb
    LIVE["depth"] = dep
    dets = top_dets(rgb, dep, False)
    TRK["arm_px"] = None
    if GEO["Hinv"] is not None and STATE["q_cmd"] is not None and LIVE.get("arm_low") is not None:
        try:
            p = ee_pose_now().position
            if float(p[2]) < LIVE["arm_low"]:
                TRK["arm_px"] = xy_to_px(float(p[0]), float(p[1]))
        except Exception:
            TRK["arm_px"] = None
    moving = trk_update(dets, STATE["ticks"])
    if LIVE["hl_phase"] != "done":
        highlight_step(rgb, dep)
    shuffle_observe(moving, STATE["ticks"])
    tk = STATE["ticks"]
    if SHUF["active"] or tk - SHUF["last_motion"] < 6 or tk % 5 == 0:
        print("TRK %d %s" % (tk, " ".join("%d,%d%s" % (int(round(t["u"])), int(round(t["v"])), "" if t["seen"] == tk else ("h" if t["held"] else "x")) for t in TRK["tracks"])))
    if SHUF.get("need_cons") and not SHUF["active"] and TRK["arm_px"] is None:
        SHUF["need_cons"] = False
        consolidate(STATE["ticks"], "shuffle-end")
        log("HL tracks at %d:" % STATE["ticks"], [(t["id"], round(t["u"]), round(t["v"]), t["done"], STATE["ticks"] - t["seen"]) for t in TRK["tracks"] if t["hl"]])


def highlight_step(rgb, dep):
    cnt = new_white_count(LIVE["rgb0"], rgb, PERC["roi"], dep)
    if cnt >= 20:
        LIVE["white_seen"] += 1
        LIVE["white_gone"] = 0
        if LIVE["white_seen"] >= 2 and LIVE["white_seen"] % 3 == 2 and not SHUF["active"] and not SHUF["starts"]:
            scores = ring_scores(LIVE["rgb0"], rgb, dep, TRK["tracks"], PERC["ring_lo"], PERC["ring_r"], 4)
            for t in TRK["tracks"]:
                s = scores.get(t["id"], 0.0)
                if s > t["ring"]:
                    t["ring"] = s
            LIVE["hl_frames"] += 1
            if LIVE["hl_frames"] <= 3 or LIVE["hl_frames"] % 10 == 0:
                log("tick %d white=%d ring:" % (STATE["ticks"], cnt), [(t["id"], round(t["ring"], 2)) for t in TRK["tracks"]])
    else:
        if LIVE["white_seen"] > 0:
            LIVE["white_gone"] += 1
            if LIVE["white_gone"] >= 3:
                LIVE["hl_phase"] = "done"
                finalize_highlights()


def finalize_highlights():
    for t in TRK["tracks"]:
        t["hl"] = t["ring"] >= 0.3
    log("highlighted tracks:", [(t["id"], round(t["ring"], 2), round(t["u"]), round(t["v"])) for t in TRK["tracks"] if t["hl"]])
    report["n_highlighted"] = sum(1 for t in TRK["tracks"] if t["hl"])


# ============================================================================ program
ctx = get_task_context()
language = ""
try:
    language = str(ctx.language)
except Exception:
    language = ""
report["language"] = language
log("language:", language)
try:
    log("controller:", str(cam_robomme.get_controller_metadata())[:700])
except Exception as exc:
    log("controller metadata failed", str(exc)[:200])
try:
    log("task metadata:", str(cam_robomme.get_task_metadata())[:400])
except Exception as exc:
    log("task metadata failed", str(exc)[:200])

st0 = robot_state()
try:
    STATE["embodiment"] = st0.embodiment
except Exception:
    STATE["embodiment"] = None
home_q = [float(v) for v in st0.joint_positions[ARM]]
STATE["q_cmd"] = list(home_q)
home_pose = st0.end_effector_poses[ARM]
home_quat = tuple(float(v) for v in home_pose.quaternion_wxyz)
home_pos = tuple(float(v) for v in home_pose.position)
finger_axis = qrot(home_quat, (0.0, 1.0, 0.0))
home_axis_angle = math.atan2(finger_axis[1], finger_axis[0])
g_open = gripper_now()
log("home pos", [round(v, 3) for v in home_pos], "quat", [round(v, 3) for v in home_quat], "frame", st0.base_frame,
    "gripper", g_open, "axis deg", round(math.degrees(home_axis_angle), 1))
try:
    vid = cam_robomme.get_conditioning_video()
    try:
        log("conditioning video frames:", len(vid))
    except Exception:
        log("conditioning video:", str(vid)[:200])
except Exception as exc:
    log("conditioning video failed", str(exc)[:200])

rgb0, dep0 = grab()
if rgb0 is None or dep0 is None:
    log("FATAL: no rgb/depth from front camera", rgb0 is None, dep0 is None)
PERC["h"] = len(rgb0)
PERC["w"] = len(rgb0[0])
log("image", PERC["w"], "x", PERC["h"], "depth sample", dep0[PERC["h"] - 10][PERC["w"] // 2], dep0[PERC["h"] // 3][PERC["w"] // 2])
PERC["coef"] = table_plane(dep0)
log("table plane", PERC["coef"])
full = (0, 0, PERC["w"] - 1, PERC["h"] - 1)
loose = components(rgb0, dep0, full, 0.03, 0.5, PERC["sat_min"], 15, False)
hts = sorted(c["hmax"] for c in loose)
PERC["htop"] = hts[len(hts) // 2] if hts else 0.1
PERC["lo"] = 0.72 * PERC["htop"]
PERC["lo2"] = 0.88 * PERC["htop"]
PERC["hi"] = 1.3 * PERC["htop"]
PERC["arm_hf"] = 1.5 * PERC["htop"]
PERC["ring_lo"] = 0.4 * PERC["htop"]
mx0 = min(c["box"][0] for c in loose)
my0 = min(c["box"][1] for c in loose)
mx1 = max(c["box"][2] for c in loose)
my1 = max(c["box"][3] for c in loose)
marg = int(25 * PERC["w"] / 256.0)
PERC["roi"] = (max(0, mx0 - marg), max(0, my0 - marg), min(PERC["w"] - 1, mx1 + marg), min(PERC["h"] - 1, my1 + marg))
PERC["ring_r"] = int(20 * PERC["w"] / 256.0)
dets0 = top_dets(rgb0, dep0, False)
sizes = [d["n"] / max(1e-9, (PERC["coef"][0] * d["u"] + PERC["coef"][1] * d["v"] + PERC["coef"][2]) ** 2) for d in dets0]
PERC["size_k"] = quantile(sizes, 0.5) if sizes else 1.0
log("loose blobs", len(loose), "htop", round(PERC["htop"], 4), "roi", PERC["roi"], "cubes", len(dets0),
    "sizes", sorted(d["n"] for d in dets0))
trk_init(dets0, 0)
LIVE["rgb0"] = rgb0
LIVE["dep0"] = dep0
LIVE["tracking"] = True

geo_ok = calibrate_geometry(rgb0, dep0, dets0)
log("geometry calibrated:", geo_ok, "ztop", GEO["ztop"], "edge", GEO["edge"])

# ---------------------------------------------------------------- button
button = None
for prompt in ("button", "white button", "white square button"):
    try:
        found = segment_text(CAM, prompt)
    except Exception as exc:
        log("segment_text failed", str(exc)[:200])
        continue
    best = None
    for cand in seg_list(found):
        if cand["box"] is None:
            continue
        b = cand["box"]
        if max(abs(x) for x in b) <= 1.5:
            b = [b[0] * PERC["w"], b[1] * PERC["h"], b[2] * PERC["w"], b[3] * PERC["h"]]
        cu = (b[0] + b[2]) / 2.0
        cv = (b[1] + b[3]) / 2.0
        if b[2] - b[0] > 60 or b[3] - b[1] > 60:
            continue
        # reject cubes: a tracked cube centre inside the box
        cube_inside = False
        for t in TRK["tracks"]:
            if b[0] <= t["u"] <= b[2] and b[1] <= t["v"] <= b[3]:
                cube_inside = True
        if cube_inside:
            continue
        if best is None or cand["score"] > best["score"]:
            best = cand
            best["c"] = (cu, cv)
    if best is None:
        continue
    pts = cloud_from_mask_obj(best["mask"])
    if len(pts) < 15:
        continue
    zs = [p[2] for p in pts]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    button = {"x": (quantile(xs, 0.05) + quantile(xs, 0.95)) / 2.0, "y": (quantile(ys, 0.05) + quantile(ys, 0.95)) / 2.0,
              "top": quantile(zs, 0.98), "bottom": quantile(zs, 0.02), "n": len(pts), "px": best["c"]}
    log("button via '%s':" % prompt, {k: (round(v, 4) if k != "px" else v) for k, v in button.items()})
    break
report["button"] = None if button is None else (round(button["x"], 3), round(button["y"], 3), round(button["top"], 3))

table_z = None
if GEO["ztop"] is not None and GEO["edge"] is not None:
    table_z = GEO["ztop"] - GEO["edge"]
elif GEO["ztop"] is not None:
    table_z = GEO["ztop"] - 0.04
if button is not None and table_z is not None and button["bottom"] < table_z - 0.01:
    log("button bottom below table estimate", button["bottom"], table_z)
log("table z estimate", table_z)
GEO["table"] = table_z

# heights (relative to the table)
PARK_DZ = 0.28
LIFT_DZ = PARK_DZ
park_z = (table_z if table_z is not None else 0.0) + PARK_DZ


def park_height(x):
    # an arm point at height z occludes table points farther from the camera; staying high keeps the
    # occluded region beyond the cube field.  (constant: relative offset, tuned generically)
    return park_z


# ---------------------------------------------------------------- 1. highlights, arm at home
while not STATE["terminated"] and STATE["ticks"] < 140:
    hold(1, 1.0)
    if LIVE["hl_phase"] == "done":
        break
if LIVE["hl_phase"] != "done":
    LIVE["hl_phase"] = "done"
    finalize_highlights()
log("phase1 done at tick", STATE["ticks"], "shuffles", SHUF["starts"], SHUF["ends"])


# ---------------------------------------------------------------- helpers using the tracker
def track_xy(t):
    return apply_h(GEO["H"], t["u"], t["v"])


def grasp_quat(yaw, x, y):
    """Top-down orientation with the finger axis aligned to a cube face, choosing the side with more clearance."""
    base = wrap(yaw - home_axis_angle, math.pi / 2.0)
    options = []
    for k in (0, 1, -1):
        d = base + k * math.pi / 2.0
        if abs(d) > math.radians(135):
            continue
        q = qmul(qz(d), home_quat)
        axis = qrot(q, (0.0, 1.0, 0.0))
        clearance = 1.0
        for t in TRK["tracks"]:
            if t["held"]:
                continue
            ox, oy = track_xy(t)
            if (ox - x) ** 2 + (oy - y) ** 2 < 0.01 ** 2:
                continue
            for sign in (1.0, -1.0):
                fx = x + sign * 0.045 * axis[0]
                fy = y + sign * 0.045 * axis[1]
                dist = math.sqrt((fx - ox) ** 2 + (fy - oy) ** 2)
                if dist < clearance:
                    clearance = dist
        options.append((d, q, clearance))
    best = options[0]
    for opt in options[1:]:
        if best[2] < 0.04 and opt[2] > best[2] + 0.01:
            best = opt
    return best[1], best[0], best[2]


def time_up():
    return STATE["ticks"] > STATE["max_ticks"] - STATE["reserve"]


def stall_limit():
    g = shuffle_gap()
    if g is None:
        g = SHUF["gap_default"]
    return 2 * (g + shuffle_duration()) + 20


def quiet_ok(need, waited):
    if SHUF["active"] or STATE["ticks"] - SHUF["last_motion"] < 3:
        return False
    if quiet_left(STATE["ticks"]) >= need:
        return True
    # prediction looks broken (no window for two periods): fall back to "no motion right now"
    if waited > stall_limit():
        if not SHUF.get("stall_logged"):
            SHUF["stall_logged"] = True
            log("timing prediction stalled at %d; acting on observed quiet only" % STATE["ticks"])
        return STATE["ticks"] - SHUF["last_motion"] >= 6
    return False


def wait_quiet(need, limit):
    """Hold until a quiet window with at least `need` ticks is predicted. Returns True when ready."""
    start = STATE["ticks"]
    while not STATE["terminated"] and STATE["ticks"] - start < limit:
        if time_up():
            return False
        if quiet_ok(need, STATE["ticks"] - start):
            return True
        hold(1)
    return False


def shuffle_started_abort():
    return SHUF["active"]


def press_button(label):
    if button is None:
        log("no button; cannot press", label)
        return False
    bx = button["x"]
    by = button["y"]
    top = button["top"]
    log("press", label, "at", round(bx, 3), round(by, 3), round(top, 3), "tick", STATE["ticks"])
    goto((bx, by, top + 0.10), home_quat, 0.0)
    goto((bx, by, top + 0.02), home_quat, 0.0, max_dq=0.04)
    goto((bx, by, top - 0.02), home_quat, 0.0, max_dq=0.02, settle_max=6)
    hold(3, 0.0)
    goto((bx, by, top + 0.10), home_quat, 0.0)
    return True


def free_spot(x, y, exclude_id):
    best = None
    cands = [(x, y)]
    for r in (0.05, 0.08, 0.11):
        for k in range(8):
            a = k * math.pi / 4.0
            cands.append((x + r * math.cos(a), y + r * math.sin(a)))
    for cx, cy in cands:
        dmin = 1.0
        for t in TRK["tracks"]:
            if t["id"] == exclude_id:
                continue
            ox, oy = track_xy(t)
            d = math.sqrt((ox - cx) ** 2 + (oy - cy) ** 2)
            if d < dmin:
                dmin = d
        if button is not None:
            d = math.sqrt((button["x"] - cx) ** 2 + (button["y"] - cy) ** 2) - 0.03
            if d < dmin:
                dmin = d
        if dmin >= 0.07:
            return cx, cy
        if best is None or dmin > best[0]:
            best = (dmin, cx, cy)
    return best[1], best[2]


# ---------------------------------------------------------------- 2. first press
if not STATE["terminated"]:
    if button is not None:
        goto((button["x"], button["y"], park_z), home_quat, 0.0)
    # wait for the first shuffle to finish (it starts when the highlights vanish)
    w0 = STATE["ticks"]
    while not STATE["terminated"] and STATE["ticks"] - w0 < 70 and not SHUF["ends"]:
        hold(1)
    if button is not None:
        n_press, qq = ticks_for((button["x"], button["y"], button["top"] - 0.02), home_quat, 0.04)
        wait_quiet((n_press if n_press else 12) + 10, 150)
    press_button("start")
    # get out of the camera's line of sight
    goto((button["x"] if button else home_pos[0], button["y"] if button else home_pos[1], park_z), home_quat, 1.0)

# ---------------------------------------------------------------- 3. pick the highlighted cubes
GRASP = {"picked": 0, "fails": 0, "aborts": 0}
END_RESERVE = 70
COST = {"grasp": [], "place": []}
LIFT_DZ = 0.15
zc_all = GEO["ztop"] - 0.5 * (GEO["edge"] if GEO["edge"] else 0.04) if GEO["ztop"] is not None else 0.02
hover_z = (GEO["ztop"] if GEO["ztop"] is not None else 0.04) + 0.07
lift_z = (table_z if table_z is not None else 0.0) + LIFT_DZ
LIVE["arm_low"] = park_z - 0.05


def next_target():
    cur = ee_pose_now().position
    best = None
    for t in TRK["tracks"]:
        if not t["hl"] or t["done"] or t["attempts"] >= 6:
            continue
        x, y = track_xy(t)
        # least-tried first (a cube that keeps failing is retried after the others), then nearest
        d = (t["attempts"], (x - cur[0]) ** 2 + (y - cur[1]) ** 2)
        if best is None or d < best[0]:
            best = (d, t)
    return None if best is None else best[1]


def need_grasp(z_from):
    fast = 0.06 * MOT["v_per_dq"]
    return int(math.ceil(max(0.0, z_from - zc_all - 0.035) / fast)) + 4 + 3 + 4 + 4


RELEASE_DZ = 0.03


def need_place(z_from):
    v = 0.06 * MOT["v_per_dq"]
    return int(math.ceil(max(0.0, z_from - zc_all - RELEASE_DZ) / v)) + 1 + 3 + 3 + 2


def est_cost(kind, fallback):
    vals = COST[kind]
    if not vals:
        return fallback
    return max(vals[-3:])


def fresh_pose(t):
    blob = blob_near(LIVE["rgb"], LIVE["depth"], t["u"], t["v"], 12)
    if blob is None:
        return None
    cx, cy, yaw, ext = cube_pose_from_pixels(blob["pix"])
    quat, dyaw, clr = grasp_quat(yaw, cx, cy)
    return cx, cy, quat, dyaw, clr


def cur_xy():
    p = ee_pose_now().position
    return float(p[0]), float(p[1]), float(p[2])


def wait_above(t, need, limit):
    """At park height, follow the target until a quiet window of `need` ticks is predicted."""
    start = STATE["ticks"]
    x, y = track_xy(t)
    goto((x, y, park_z), home_quat, STATE["grip_cmd"])
    while not STATE["terminated"] and STATE["ticks"] - start < limit:
        if time_up():
            return False
        if quiet_ok(need, STATE["ticks"] - start):
            return True
        nx, ny = track_xy(t)
        if (nx - x) ** 2 + (ny - y) ** 2 > 0.03 ** 2 and not SHUF["active"]:
            x, y = nx, ny
            goto((x, y, park_z), home_quat, STATE["grip_cmd"])
        else:
            hold(1)
    return False


def lower_and_release(t, px, py, quat):
    t0 = STATE["ticks"]
    goto((px, py, zc_all + RELEASE_DZ), quat, 0.0, max_dq=0.06, settle_max=1)
    set_grip(1.0, 3)
    t["held"] = False
    if GEO["Hinv"] is not None:
        u, v = xy_to_px(px, py)
        t["u"] = u
        t["v"] = v
        t["seen"] = STATE["ticks"] - 5
    goto((px, py, hover_z), quat, 1.0, max_dq=0.06, settle_max=0)
    COST["place"].append(STATE["ticks"] - t0)
    log("placed track", t["id"], "at", round(px, 3), round(py, 3), "tick", STATE["ticks"], "cost", STATE["ticks"] - t0)


while geo_ok and not STATE["terminated"]:
    if STATE["ticks"] > STATE["max_ticks"] - STATE["reserve"] - 40:
        log("out of time for more cubes at tick", STATE["ticks"])
        break
    t = next_target()
    if t is None:
        break
    x, y = track_xy(t)
    g_need = need_grasp(hover_z)
    n_tr, qq = ticks_for((x, y, hover_z), home_quat, MOT["max_dq"])
    n_tr = n_tr if n_tr else 15
    ql = quiet_left(STATE["ticks"])
    log("target track", t["id"], "xy", round(x, 3), round(y, 3), "tick", STATE["ticks"], "quiet_left", ql, "transit", n_tr, "need", g_need)
    if SHUF["active"] or ql < n_tr + g_need + 2:
        if not wait_above(t, need_grasp(park_z), 260):
            log("no quiet window for track", t["id"])
            t["attempts"] += 1
            continue
    if TRK["arm_px"] is None:
        consolidate(STATE["ticks"], "pre-grasp")
    pose = fresh_pose(t)
    if pose is None:
        t["invisible"] = t.get("invisible", 0) + 3
        if t["invisible"] % 15 == 3:
            log("target blob %d not visible (seen %d, now %d); holding" % (t["id"], t["seen"], STATE["ticks"]))
        cx2, cy2, cz2 = cur_xy()
        if cz2 < park_z - 0.03:
            goto((cx2, cy2, park_z), home_quat, 1.0)
        hold(3)
        if t["invisible"] > 90:
            t["attempts"] += 1
            t["invisible"] = 0
        continue
    cx, cy, quat, dyaw, clr = pose
    t["attempts"] += 1
    log("grasp track %d at (%.3f,%.3f,%.3f) yaw %.1f clr %.3f quiet %d tick %d" % (t["id"], cx, cy, zc_all, math.degrees(dyaw), clr, quiet_left(STATE["ticks"]), STATE["ticks"]))
    t0 = STATE["ticks"]
    ok1 = goto((cx, cy, zc_all + 0.035), quat, 1.0, max_dq=0.06, settle_max=1, abort_check=shuffle_started_abort)
    ok2 = ok1 and goto((cx, cy, zc_all), quat, 1.0, max_dq=0.03, settle_max=3, abort_check=shuffle_started_abort)
    if not ok2:
        GRASP["aborts"] += 1
        log("grasp aborted (shuffle or motion) at tick", STATE["ticks"])
        goto((cx, cy, park_z), quat, 1.0)
        continue
    set_grip(0.0, 4)
    COST["grasp"].append(STATE["ticks"] - t0)
    g_closed = gripper_now()
    t["held"] = True
    goto((cx, cy, lift_z), quat, 0.0, max_dq=0.05, settle_max=2)
    g_lift = gripper_now()
    holding = True
    if g_open is not None and g_open > 0 and g_lift is not None and g_lift < 0.12 * g_open:
        holding = False
    log("gripper closed %s lifted %s holding %s tick %d grasp cost %d" % (g_closed, g_lift, holding, STATE["ticks"], COST["grasp"][-1]))
    if not holding:
        GRASP["fails"] += 1
        t["held"] = False
        set_grip(1.0, 3)
        continue
    t["done"] = True
    GRASP["picked"] += 1
    hold(1)
    p_need = need_place(lift_z)
    if not SHUF["active"] and quiet_left(STATE["ticks"]) >= p_need:
        lower_and_release(t, cx, cy, quat)
    else:
        p_need = need_place(park_z)
        goto((cx, cy, park_z), quat, 0.0)
        wait_quiet(p_need, 260)
        px, py = free_spot(cx, cy, t["id"])
        n_mv, qq = ticks_for((px, py, park_z), quat, MOT["max_dq"])
        if (n_mv or 0) > 2:
            goto((px, py, park_z), quat, 0.0)
        if SHUF["active"] or quiet_left(STATE["ticks"]) < p_need:
            wait_quiet(p_need, 260)
            px, py = free_spot(cx, cy, t["id"])
        lower_and_release(t, px, py, quat)
    if SHUF["active"] or quiet_left(STATE["ticks"]) < 8:
        cx2, cy2, cz2 = cur_xy()
        goto((cx2, cy2, park_z), home_quat, 1.0)

report["picked"] = GRASP["picked"]
report["fails"] = GRASP["fails"]
report["aborts"] = GRASP["aborts"]
report["costs"] = COST
report["consolidate"] = CONS

# ---------------------------------------------------------------- 4. final press
if not STATE["terminated"]:
    press_button("stop")
    hold(5, 0.0)

report["ticks"] = STATE["ticks"]
report["terminated"] = STATE["terminated"]
report["shuffles"] = list(zip(SHUF["starts"], SHUF["ends"]))
report["tracks"] = [(t["id"], t["hl"], t["done"], round(t["ring"], 2)) for t in TRK["tracks"]]
log("done: picked", GRASP["picked"], "ticks", STATE["ticks"])
result = {k: v for k, v in report.items() if k != "log"}
result["log_tail"] = report["log"][-60:]
