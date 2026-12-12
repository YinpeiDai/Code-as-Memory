"""BinFill (RoboMME-Plus) policy.

Parse the goal's colour counts, then repeatedly pick a needed-colour cube and drop it
into the bin, counting verified releases in memory, and finally press the button.
Plus variants seen in the demos: static table (easy) or a conveyor belt that carries
cubes in +y at a per-episode speed (medium/hard), distractor colours (yellow, cyan,
orange, magenta), lighting changes and randomised bin/button positions.
Cubes are tracked with a constant-velocity model (velocity measured from images),
the grasp is refined with the wrist RGB-D camera while hovering above the cube.
"""

COLORS = ("red", "green", "blue")
ALL_COLORS = ("red", "green", "blue", "yellow", "cyan", "orange", "magenta")
HUES = {"red": ((345.0, 361.0), (0.0, 12.0)), "green": ((85.0, 155.0),), "blue": ((210.0, 265.0),),
        "yellow": ((50.0, 72.0),), "cyan": ((170.0, 198.0),), "orange": ((28.0, 46.0),),
        "magenta": ((285.0, 332.0),)}
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
           "a": 1, "an": 1, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8}
# expert TCP sits this far (world x) from the perceived top-face centre (demo grasps, all yaws):
# table cubes (top z 0.040): front -0.009, wrist -0.005; belt cubes (top z 0.055): front -0.004,
# wrist -0.001.  Interpolated linearly in the measured top height.
FRONT_OFF_X = -0.009
WRIST_OFF_X = -0.005
BELT_OFF_SHIFT = 0.0042
# expert press point relative to the wrist-perceived button cap centre (-0.009..-0.020, -0.006..0)
BUTTON_OFF = (-0.012, -0.003)
CUBE = 0.04
HOVER_Z = 0.13
CARRY_Z = 0.18
HOME = (-0.06, 0.0, 0.45)
ROLL = math.pi
GAIN = 0.39          # measured first-order TCP response per step (tcp += GAIN*(cmd-tcp))
LEAD = 1.0 / GAIN    # steps of feed-forward needed to track a constant-velocity target
REACH_X = (-0.30, 0.15)
REACH_Y = 0.27
BASE_XY = (-0.615, 0.0)   # robot base (seen at x~-0.57 in the front camera; TCP home x=-0.06)
MAX_RADIUS = 0.78


# ----------------------------------------------------------------------------- parsing
def _parse_goal(goal):
    text = str(goal).lower().replace(",", " ").replace(".", " ").replace(";", " ")
    words = text.split()
    want = []
    for i, w in enumerate(words):
        base = w[:-1] if w.endswith("s") else w
        if base == "cube" and i >= 2 and words[i - 1] in COLORS and words[i - 2] in NUMBERS:
            want.extend([words[i - 1]] * NUMBERS[words[i - 2]])
    if not want:
        # fallback: a colour word directly before "cube(s)" without a count means one cube
        for i, w in enumerate(words):
            base = w[:-1] if w.endswith("s") else w
            if base == "cube" and i >= 1 and words[i - 1] in COLORS:
                want.append(words[i - 1])
    return want


def _last_text(last):
    if last is None:
        return ""
    if isinstance(last, dict):
        parts = []
        for k, v in last.items():
            parts.append('"%s": %s' % (k, ('"%s"' % v) if isinstance(v, str) else str(v)))
        return "{" + ", ".join(parts) + "}"
    return str(last)


def _floats_after(text, key, n):
    """Parse the first n numbers of the list following "key" in a JSON-like text, or None."""
    k = text.find('"%s"' % key)
    if k < 0:
        return None
    i = text.find("[", k)
    j = text.find("]", i)
    if i < 0 or j < 0 or i - k > len(key) + 6:
        return None
    vals = []
    for s in text[i + 1:j].split(","):
        s = s.strip()
        if not s:
            continue
        try:
            vals.append(float(s))
        except ValueError:
            return None
    if len(vals) < n:
        return None
    return vals[:n]


def _str_after(text, key):
    k = text.find('"%s": "' % key)
    if k < 0:
        return None
    i = k + len(key) + 5
    j = text.find('"', i)
    return text[i:j] if j > i else None


# ----------------------------------------------------------------------------- perception
def _world_points(K, E, depth):
    """HxWx3 world points from optical-axis depth (mm); invalid depth gives NaN."""
    K = np.asarray(K, float)
    E = np.asarray(E, float)
    H, W = depth.shape
    d = np.asarray(depth, float) / 1000.0
    v, u = np.mgrid[0:H, 0:W].astype(float)
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * d
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * d
    pc = np.stack([x, y, d], -1) - E[:, 3]
    P = pc @ E[:, :3]
    P[d <= 0] = np.nan
    return P


def _hsv(rgb):
    im = np.asarray(rgb, float) / 255.0
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    mx = im.max(2)
    mn = im.min(2)
    d = mx - mn + 1e-9
    h = np.where(mx == r, np.mod((g - b) / d, 6.0), np.where(mx == g, (b - r) / d + 2.0, (r - g) / d + 4.0)) * 60.0
    s = (mx - mn) / (mx + 1e-9)
    return h, s, mx


def _color_mask(h, s, v, color):
    m = np.zeros(h.shape, bool)
    for lo, hi in HUES[color]:
        m |= (h >= lo) & (h < hi)
    return m & (s > 0.45) & (v > 0.10)


def _label(mask):
    """4-connected component labels of a boolean mask (0 = background)."""
    H, W = mask.shape
    lab = np.where(mask, np.arange(1, H * W + 1).reshape(H, W), 0)
    for _ in range(300):
        m = lab.copy()
        m[1:, :] = np.maximum(m[1:, :], lab[:-1, :])
        m[:-1, :] = np.maximum(m[:-1, :], lab[1:, :])
        m[:, 1:] = np.maximum(m[:, 1:], lab[:, :-1])
        m[:, :-1] = np.maximum(m[:, :-1], lab[:, 1:])
        m = np.where(mask, m, 0)
        if np.array_equal(m, lab):
            break
        lab = m
    return lab


def _components(mask, minpix):
    if not mask.any():
        return []
    rows = np.flatnonzero(mask.any(1))
    cols = np.flatnonzero(mask.any(0))
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    sub = mask[r0:r1, c0:c1]
    lab = _label(sub)
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    out = []
    for i, c in zip(ids, counts):
        if c >= minpix:
            full = np.zeros(mask.shape, bool)
            full[r0:r1, c0:c1] = lab == i
            out.append(full)
    return out


def _cam(frame, cam):
    return (getattr(frame, cam + "_rgb"), getattr(frame, cam + "_depth"),
            getattr(frame, cam + "_K"), getattr(frame, cam + "_extrinsic"))


def _detect_cubes(frame, cam, colors, minpix=4):
    """Cube top faces of the given colours seen by camera `cam` ('front' or 'wrist').
    Returns dicts: color, xy (TCP grasp coordinates, bias-corrected), z (top), n, pts (top xy)."""
    rgb, depth, K, E = _cam(frame, cam)
    if depth is None:
        return []
    P = _world_points(K, E, depth)
    z = np.nan_to_num(P[..., 2], nan=-1.0)
    x = np.nan_to_num(P[..., 0], nan=-9.0)
    h, s, v = _hsv(rgb)
    ok = (z > 0.028) & (z < 0.08) & (x > -0.5)
    off0 = FRONT_OFF_X if cam == "front" else WRIST_OFF_X
    out = []
    for c in colors:
        comps = _components(_color_mask(h, s, v, c) & ok, minpix)
        if cam == "wrist":
            comps = [p for comp in comps for p in _split(comp, P)]
        for comp in comps:
            pts = P[comp]
            top = float(np.percentile(pts[:, 2], 90))
            sel = pts[pts[:, 2] > top - 0.007]
            if len(sel) < 3:
                sel = pts
            zt = float(np.median(sel[:, 2]))
            off = off0 + BELT_OFF_SHIFT * min(1.0, max(0.0, (zt - 0.041) / 0.014))
            out.append({"color": c, "xy": [float(np.mean(sel[:, 0])) + off, float(np.mean(sel[:, 1]))],
                        "z": float(np.median(sel[:, 2])), "n": int(len(sel)), "pts": sel[:, :2]})
    return out


def _erode(mask):
    m = mask.copy()
    m[1:, :] &= mask[:-1, :]
    m[:-1, :] &= mask[1:, :]
    m[:, 1:] &= mask[:, :-1]
    m[:, :-1] &= mask[:, 1:]
    m[0, :] = False
    m[-1, :] = False
    m[:, 0] = False
    m[:, -1] = False
    return m


def _split(comp, P):
    """Separate touching same-colour cubes by erosion when the blob is wider than one cube."""
    pts = P[comp][:, :2]
    if len(pts) < 20 or float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))) < 0.065:
        return [comp]
    m = comp
    for _ in range(15):
        m = _erode(m)
        parts = _components(m, 15)
        if len(parts) >= 2:
            return parts
        if not parts:
            break
    return [comp]


def _split_big(cubes):
    """Drop detections that are obviously several touching cubes (kept as obstacles only)."""
    good, big = [], []
    for c in cubes:
        p = c["pts"]
        ext = float(max(np.ptp(p[:, 0]), np.ptp(p[:, 1]))) if len(p) else 0.0
        (big if ext > 0.075 else good).append(c)
    return good, big


def _detect_bin_button(frame):
    """Bin centre (dark interior + rim) and button centre (neutral cap) from the front camera."""
    rgb, depth, K, E = _cam(frame, "front")
    P = _world_points(K, E, depth)
    z = np.nan_to_num(P[..., 2], nan=-1.0)
    X = np.nan_to_num(P[..., 0], nan=-9.0)
    Y = np.nan_to_num(P[..., 1], nan=-9.0)
    h, s, v = _hsv(rgb)
    table = np.abs(z) < 0.004
    tv = float(np.median(v[table])) if table.sum() > 50 else 0.5
    thr = min(0.10, 0.4 * tv)
    dark = (v < thr) & (z > -0.01) & (z < 0.045) & (X > -0.5)
    bin_xy = None
    comps = _components(dark, 12)
    if comps:
        big = max(comps, key=lambda m: int(m.sum()))
        c = np.mean(P[big][:, :2], 0)
        dist = np.hypot(X - c[0], Y - c[1])
        rim = (z > 0.02) & (z < 0.065) & (s < 0.55) & (s > 0.08) & (dist < 0.09) & ~dark
        if rim.sum() >= 20:
            c2 = np.mean(P[rim][:, :2], 0)
            if np.hypot(c2[0] - c[0], c2[1] - c[1]) < 0.05:
                c = c2
        bin_xy = [float(c[0]) + FRONT_OFF_X, float(c[1])]
    button_xy = None
    neutral = (s < 0.1) & (z > 0.022) & (z < 0.045) & (X > -0.5)
    if bin_xy is not None:
        neutral &= np.hypot(X - bin_xy[0], Y - bin_xy[1]) > 0.07
    comps = [m for m in _components(neutral, 12)
             if float(max(np.ptp(P[m][:, 0]), np.ptp(P[m][:, 1]))) < 0.08]
    if comps:
        big = max(comps, key=lambda m: int(m.sum()))
        c = np.mean(P[big][:, :2], 0)
        button_xy = [float(c[0]), float(c[1])]
    return bin_xy, button_xy


def _blob_centroids(frame):
    """Centroids (xy, colour) of all saturated cube tops seen by the front camera."""
    rgb, depth, K, E = _cam(frame, "front")
    if depth is None:
        return []
    P = _world_points(K, E, depth)
    z = np.nan_to_num(P[..., 2], nan=-1.0)
    x = np.nan_to_num(P[..., 0], nan=-9.0)
    h, s, v = _hsv(rgb)
    ok = (z > 0.03) & (z < 0.075) & (x > -0.5) & (s > 0.45) & (v > 0.1)
    out = []
    for comp in _components(ok, 5):
        pts = P[comp]
        hh = float(np.median(h[comp]))
        out.append((float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1])), hh, int(comp.sum())))
    return out


def _estimate_velocity(frames):
    """Belt velocity [vx, vy] per control step from front-camera cube tracks over the recent
    execution frames (one frame per step assumed). Returns (v, matches) or (None, 0)."""
    ex = [f for f in frames if getattr(f, "phase", "") != "demo"]
    if len(ex) < 6:
        return None, 0
    ex = ex[-25:]
    gap = 3
    idx = list(range(0, len(ex) - gap, gap))[-6:]
    disp = []
    for i in idx:
        a = _blob_centroids(ex[i])
        b = _blob_centroids(ex[i + gap])
        if not a or not b:
            continue
        for bx, by, bh, bn in b:
            best = None
            for ax, ay, ah, an in a:
                dh = abs(((bh - ah) + 180.0) % 360.0 - 180.0)
                if dh > 15 or abs(bn - an) > 0.5 * max(bn, an):
                    continue
                d = math.hypot(bx - ax, by - ay)
                if best is None or d < best[0]:
                    best = (d, bx - ax, by - ay)
            if best is not None and best[0] < 0.03:
                disp.append([best[1] / gap, best[2] / gap])
    if len(disp) < 3:
        return None, len(disp)
    d = np.array(disp)
    med = np.median(d, 0)
    keep = np.hypot(d[:, 0] - med[0], d[:, 1] - med[1]) < 0.0012
    if keep.sum() < 3:
        return None, int(keep.sum())
    v = np.mean(d[keep], 0)
    if math.hypot(v[0], v[1]) < 0.0003:
        v = np.zeros(2)
    return [float(v[0]), float(v[1])], int(keep.sum())


def _reachable(xy, margin=0.0):
    """Inside the workspace the expert used (belt/table area within comfortable arm reach)."""
    x, y = float(xy[0]), float(xy[1])
    return (REACH_X[0] < x < REACH_X[1] + margin and abs(y) < REACH_Y + margin
            and math.hypot(x - BASE_XY[0], y - BASE_XY[1]) < MAX_RADIUS + margin)


def _cube_vel(cb, v):
    """Belt velocity for cubes standing on the belt (top ~0.055); table cubes (top ~0.040) are static."""
    if cb["z"] < 0.047:
        return np.zeros(2)
    return np.array(v, float)


def _clear(cb, everyone):
    xy = np.array(cb["xy"])
    best = 1.0
    for o in everyone:
        if o is cb:
            continue
        d = float(np.hypot(*(np.array(o["xy"]) - xy)))
        if d > 0.012:
            best = min(best, d)
    return best


def _choose_target(cands, everyone, tcp, vel, bin_xy, button_xy, avoid, relax=False):
    """Most convenient reachable cube: short travel, enough belt runway, clear of neighbours."""
    v = np.array(vel if vel is not None else [0.0, 0.0], float)
    speed = float(np.hypot(v[0], v[1]))
    best = None
    for cb in cands:
        xy = np.array(cb["xy"], float)
        if bin_xy is not None and np.hypot(*(xy - np.array(bin_xy))) < (0.055 if relax else 0.07):
            continue
        if button_xy is not None and np.hypot(*(xy - np.array(button_xy))) < (0.04 if relax else 0.05):
            continue
        if not relax and any(np.hypot(*(xy - np.array(a[:2]))) < 0.03 for a in (avoid or []) if speed < 0.0005):
            continue
        vc = _cube_vel(cb, v)
        travel = float(np.hypot(*(xy - np.array(tcp[:2])))) / 0.016 + 45.0
        gxy = xy + vc * travel
        if not _reachable(gxy):
            continue
        # also require some extra runway for the wrist refinement and descent
        later = xy + vc * (travel + 30.0)
        if float(np.hypot(vc[0], vc[1])) > 0 and not _reachable(later, 0.03):
            continue
        clear = _clear(cb, everyone)
        score = -travel * 0.002 + min(clear, 0.08) * 3.0 + 0.0005 * min(cb["n"], 200)
        if clear < 0.045 and not relax:
            score -= 0.5
        if best is None or score > best[0]:
            best = (score, cb)
    return None if best is None else best[1]


def _merge(front, wrist):
    out = list(wrist)
    for f in front:
        if all(np.hypot(f["xy"][0] - w["xy"][0], f["xy"][1] - w["xy"][1]) > 0.03 or f["color"] != w["color"]
               for w in wrist):
            out.append(f)
    return out


# ----------------------------------------------------------------------------- decision
def perceive_decide(obs, goal, memory, last):
    """Parse the goal once, locate bin/button, track belt velocity, then pick-place the
    remaining colours one cube at a time (count only verified releases), finally press."""
    f = obs.current
    mem = dict(memory)
    if mem.get("remaining") is None:
        mem["remaining"] = _parse_goal(goal)
    for k, d in (("placed", []), ("failures", 0), ("avoid", []), ("waits", 0), ("presses", 0),
                 ("status", "start")):
        if mem.get(k) is None:
            mem[k] = d
    if mem.get("bin") is None or mem.get("button") is None:
        b, k = _detect_bin_button(f)
        if mem.get("bin") is None and b is not None:
            mem["bin"] = b
        if mem.get("button") is None and k is not None:
            mem["button"] = k
    remaining = list(mem["remaining"])
    text = _last_text(last)
    placed_c = _str_after(text, "placed_color")
    if placed_c is not None:
        if placed_c in remaining:
            remaining.remove(placed_c)
        mem["placed"] = list(mem["placed"]) + [placed_c]
        mem["avoid"] = []
        mem["waits"] = 0
    elif "grasp_failed_at" in text:
        mem["failures"] = int(mem["failures"]) + 1
        xy = _floats_after(text, "grasp_failed_at", 2)
        if xy is not None:
            mem["avoid"] = (list(mem["avoid"]) + [xy])[-3:]
    if "pressed" in text:
        mem["presses"] = int(mem["presses"]) + 1
    mem["remaining"] = remaining
    # belt velocity: wrist measurement from the last pick if supplied, else front-camera tracks
    vw = _floats_after(text, "belt_v_mm", 2)
    if vw is not None:
        vw = [vw[0] / 1000.0, vw[1] / 1000.0]
        if math.hypot(vw[0], vw[1]) < 0.0003:
            vw = None  # a static (table) cube says nothing about the belt; keep the camera estimate
    vf, nf = _estimate_velocity(list(obs.frames))
    if vw is not None:
        mem["belt_v"] = vw
    elif vf is not None and (mem.get("belt_v") is None or nf >= 4):
        mem["belt_v"] = vf

    def out(tool, args, status):
        mem["status"] = status
        return {"memory": {"remaining": mem["remaining"], "placed": mem["placed"], "bin": mem.get("bin"),
                           "button": mem.get("button"), "belt_v": mem.get("belt_v"),
                           "failures": mem["failures"], "avoid": mem["avoid"], "waits": mem["waits"],
                           "presses": mem["presses"], "status": status},
                "act": {"tool": tool, "args": args}}

    if mem.get("bin") is None or (not remaining and mem.get("button") is None):
        mem["waits"] = int(mem["waits"]) + 1
        return out("act_observe", {"steps": 10, "go_home": True}, "looking for bin/button")
    if not remaining:
        k = int(mem["presses"])
        # first press at the expert-like offset; retries press the cap centre, then deeper
        off = [BUTTON_OFF[0], BUTTON_OFF[1]] if k == 0 else ([0.0, 0.0] if k == 1 else [-0.006, -0.002])
        return out("act_press_button", {"button_xy": mem["button"], "depth": 0.022 if k == 0 else 0.012,
                                        "offset": off}, "pressing button (try %d)" % (k + 1))
    colors = sorted(set(remaining))
    if mem.get("belt_v") is None:
        mem["waits"] = int(mem["waits"]) + 1
        return out("act_observe", {"steps": 12, "go_home": False, "until_colors": colors, "max_steps": 150},
                   "measuring belt motion")
    tcp = [float(a) for a in f.tcp]
    front = _detect_cubes(f, "front", ALL_COLORS)
    wrist = _detect_cubes(f, "wrist", ALL_COLORS, minpix=20) if tcp[2] > 0.15 else []
    everyone = _merge(front, wrist)
    good, big = _split_big(everyone)
    cands = [c for c in good if c["color"] in colors and c["n"] >= 5]
    if not cands:
        cands = [c for c in big if c["color"] in colors]
    relax = int(mem["waits"]) >= 3
    tgt = _choose_target(cands, everyone, tcp, mem["belt_v"], mem["bin"], mem["button"], mem["avoid"], relax)
    if tgt is None and cands:
        mem["waits"] = int(mem["waits"]) + 1
        return out("act_observe", {"steps": 20, "go_home": False}, "target cubes not graspable yet")
    if tgt is None:
        mem["waits"] = int(mem["waits"]) + 1
        home = tcp[2] < 0.3 or abs(tcp[0] - HOME[0]) > 0.05 or abs(tcp[1] - HOME[1]) > 0.05
        return out("act_observe", {"steps": 12, "go_home": bool(home), "until_colors": colors,
                                   "max_steps": 120 if int(mem["waits"]) < 12 else 300},
                   "waiting for %s cubes" % "/".join(colors))
    mem["waits"] = 0
    others = [[float(c["xy"][0]), float(c["xy"][1])] for c in everyone if c is not tgt][:30]
    vt = _cube_vel(tgt, mem["belt_v"])
    return out("act_pick_place", {"color": tgt["color"], "xy": tgt["xy"], "top_z": tgt["z"],
                                  "vel": [float(vt[0]), float(vt[1])], "bin_xy": mem["bin"], "others": others,
                                  "wanted": colors},
               "picking %s" % tgt["color"])


# ----------------------------------------------------------------------------- control
def _step(robot, st, x, y, z, yaw, grip):
    st["n"] = st["n"] + 1
    st["cmd"] = [float(x), float(y), float(z), float(yaw)]
    st["grip"] = float(grip)
    return robot.step(float(x), float(y), float(z), ROLL, 0.0, float(yaw), float(grip))


def _new_state(robot):
    f = robot.now()
    t = [float(a) for a in f.tcp]
    return {"n": 0, "cmd": [t[0], t[1], t[2], t[5]], "grip": 1.0}


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _carrot(st, goal, yaw, vmax, wmax=0.08):
    c = np.array(st["cmd"][:3], float)
    g = np.array(goal, float)
    d = g - c
    n = float(np.linalg.norm(d))
    if n > vmax:
        d = d * (vmax / n)
    dy = _wrap(yaw - st["cmd"][3])
    dy = max(-wmax, min(wmax, dy))
    p = c + d
    return [float(p[0]), float(p[1]), float(p[2]), st["cmd"][3] + dy]


def _move(robot, st, goal, yaw, grip, vmax=0.02, tol=0.006, settle=15):
    """Straight carrot move to a fixed target; returns the last frame."""
    for _ in range(400):
        c = _carrot(st, goal, yaw, vmax)
        _step(robot, st, c[0], c[1], c[2], c[3], grip)
        if np.linalg.norm(np.array(st["cmd"][:3]) - np.array(goal)) < 1e-6 and abs(_wrap(st["cmd"][3] - yaw)) < 1e-6:
            break
    for _ in range(settle):
        f = robot.now()
        if np.linalg.norm(np.array(f.tcp[:3], float) - np.array(goal)) < tol:
            break
        _step(robot, st, goal[0], goal[1], goal[2], yaw, grip)
    return robot.now()


def _hold(robot, st, n, grip):
    c = st["cmd"]
    for _ in range(n):
        _step(robot, st, c[0], c[1], c[2], c[3], grip)
    return robot.now()


def _rect_angle(xy):
    """Edge angle (rad, in [-pi/4, pi/4)) of a square from its top-face points."""
    c = xy.mean(0)
    best = None
    for deg in range(-45, 45, 3):
        a = math.radians(deg)
        ca, sa = math.cos(a), math.sin(a)
        p = (xy - c) @ np.array([[ca, -sa], [sa, ca]])
        area = float(np.ptp(p[:, 0]) * np.ptp(p[:, 1]))
        if best is None or area < best[0]:
            best = (area, a)
    a0 = best[1]
    for deg in (-1.0, 1.0, -2.0, 2.0):
        a = a0 + math.radians(deg)
        ca, sa = math.cos(a), math.sin(a)
        p = (xy - c) @ np.array([[ca, -sa], [sa, ca]])
        area = float(np.ptp(p[:, 0]) * np.ptp(p[:, 1]))
        if area < best[0]:
            best = (area, a)
    return best[1]


def _choose_yaw(center, angle, others, cur_yaw):
    """Grasp yaw (cube edge angle mod 90 deg) whose finger sweep has the most clearance."""
    best = None
    for k in (-2, -1, 0, 1, 2):
        yaw = angle + k * math.pi / 2
        if abs(yaw) > math.radians(100):
            continue
        d = np.array([math.sin(yaw), -math.cos(yaw)])
        nrm = np.array([math.cos(yaw), math.sin(yaw)])
        conflicts = 0
        if len(others):
            rel = others - np.array(center)
            far = np.hypot(rel[:, 0], rel[:, 1]) > 0.03
            along = np.abs(rel @ d)
            perp = np.abs(rel @ nrm)
            conflicts = int(np.sum(far & (along < 0.075) & (perp < 0.03)))
        cost = conflicts * 1.0 + 0.05 * abs(_wrap(yaw - cur_yaw)) + 0.01 * abs(yaw)
        if best is None or cost < best[0]:
            best = (cost, yaw, conflicts)
    return best[1], best[2]


def _wrist_find(frame, color, pred, radius=0.035, minpix=25):
    """Wrist-camera top face of `color` nearest to `pred`; (xy, z, n, pts) or None."""
    cs = _detect_cubes(frame, "wrist", [color], minpix=minpix)
    best = None
    for c in cs:
        d = float(np.hypot(c["xy"][0] - pred[0], c["xy"][1] - pred[1]))
        if d < radius and (best is None or d < best[0]):
            best = (d, c)
    return None if best is None else best[1]


def _held_color(frame):
    """Colour of the cube between the fingers (large blob very close to the wrist camera)."""
    rgb, depth, K, E = _cam(frame, "wrist")
    if depth is None:
        return None, 0
    d = np.asarray(depth, float)
    near = (d > 0) & (d < 100)
    h, s, v = _hsv(rgb)
    best = (None, 0)
    for c in ALL_COLORS:
        n = int((_color_mask(h, s, v, c) & near).sum())
        if n > best[1]:
            best = (c, n)
    return best if best[1] >= 800 else (None, best[1])


def _width(frame):
    return float(np.mean(np.asarray(frame.fingers, float)))


def act_observe(robot, steps=12, go_home=False, until_colors=None, max_steps=150):
    """Optionally move high above the workspace (clear front view), then hold still with the
    gripper open for at least `steps` control steps (so cube motion can be measured). When
    `until_colors` is given, keep holding (up to `max_steps`) until the front camera sees a
    cube of one of those colours inside the reachable area."""
    st = _new_state(robot)
    f = robot.now()
    if go_home:
        if f.tcp[2] < 0.12:
            _move(robot, st, [f.tcp[0], f.tcp[1], 0.16], st["cmd"][3], 1.0, vmax=0.015, settle=3)
        _move(robot, st, list(HOME), 0.0, 1.0, vmax=0.025, settle=4)
    _hold(robot, st, int(max(4, min(80, steps))), 1.0)
    seen = None
    if until_colors:
        cols = [c for c in until_colors if c in ALL_COLORS]
        waited = 0
        limit = int(max(0, min(600, max_steps)))
        while waited < limit:
            cs = [c for c in _detect_cubes(robot.now(), "front", cols)
                  if c["n"] >= 5 and _reachable(c["xy"], 0.03)]
            if cs:
                seen = cs[0]["color"]
                break
            _hold(robot, st, 6, 1.0)
            waited += 6
        if seen is not None:
            _hold(robot, st, 3, 1.0)
    return {"viewed": True, "steps": st["n"], "seen": seen}


def act_pick_place(robot, color, xy, vel, bin_xy, top_z=0.055, others=None, wanted=None):
    """Intercept a (possibly moving) cube seen at `xy` at the start of this action and moving
    with `vel` [m/step]: hover above it, refine its position/velocity/yaw with the wrist camera,
    descend while tracking, grasp, lift, verify colour and finger width, carry over `bin_xy`, release.
    Returns placed_color on a verified release, otherwise grasp_failed_at [x, y]; belt_v_mm is the
    wrist-measured velocity in mm/step when available."""
    st = _new_state(robot)
    wanted = list(wanted or [color])
    est = {"p": np.array(xy, float), "t": 0, "v": np.array(vel if vel is not None else [0.0, 0.0], float)}
    rel_others = np.array(others, float) - np.array(xy, float) if others else np.zeros((0, 2))

    def pred(t):
        return est["p"] + est["v"] * (t - est["t"])

    f = robot.now()
    yaw = float(f.tcp[5])
    if f.tcp[2] < 0.11:
        _move(robot, st, [f.tcp[0], f.tcp[1], 0.15], yaw, 1.0, vmax=0.015, settle=2)
    # --- approach: chase the predicted cube position at hover height
    arrived = False
    for _ in range(160):
        g = pred(st["n"] + 1 + LEAD)
        c = _carrot(st, [g[0], g[1], HOVER_Z], yaw, 0.022)
        f = _step(robot, st, c[0], c[1], c[2], c[3], 1.0)
        p = pred(st["n"])
        if np.hypot(f.tcp[0] - p[0], f.tcp[1] - p[1]) < 0.012 and abs(f.tcp[2] - HOVER_Z) < 0.012:
            arrived = True
            break
        if not _reachable(p, 0.05):
            break
    if not arrived:
        return {"grasp_failed_at": [float(v) for v in pred(st["n"])], "reason": "could not reach hover"}
    # --- wrist refinement (position, velocity, edge angle)
    meas = []
    angle = None
    for k in range(4):
        fr = robot.now()
        cb = _wrist_find(fr, color, pred(st["n"]), radius=0.04 if not meas else 0.025)
        if cb is not None:
            meas.append((st["n"], np.array(cb["xy"], float), cb["z"], cb["n"]))
            angle = _rect_angle(cb["pts"])
            est["p"] = np.array(cb["xy"], float)
            est["t"] = st["n"]
            if len(meas) >= 2:
                t0, p0 = meas[0][0], meas[0][1]
                if st["n"] - t0 >= 4:
                    vw = (est["p"] - p0) / float(st["n"] - t0)
                    if float(np.hypot(vw[0], vw[1])) < 0.0004 and float(np.hypot(est["v"][0], est["v"][1])) < 0.0004:
                        vw = np.zeros(2)
                    if np.hypot(*(vw - est["v"])) < 0.004:
                        est["v"] = vw
        if k == 3:
            break
        tgt_yaw = yaw if angle is None else _choose_yaw(est["p"], angle, rel_others + est["p"], yaw)[0]
        for _ in range(3):
            g = pred(st["n"] + 1 + LEAD)
            c = _carrot(st, [g[0], g[1], HOVER_Z], tgt_yaw, 0.02)
            _step(robot, st, c[0], c[1], c[2], c[3], 1.0)
    if not meas:
        return {"grasp_failed_at": [float(v) for v in pred(st["n"])], "reason": "cube not seen by wrist camera"}
    vel_out = [float(est["v"][0]) * 1000.0, float(est["v"][1]) * 1000.0] if len(meas) >= 2 else None
    yaw_g, conflicts = _choose_yaw(est["p"], angle, rel_others + est["p"], yaw)
    topz = float(np.median([m[2] for m in meas]))
    gz = max(0.012, min(0.07, topz - CUBE / 2))
    # rotate to the grasp yaw while tracking
    for _ in range(20):
        g = pred(st["n"] + 1 + LEAD)
        c = _carrot(st, [g[0], g[1], HOVER_Z], yaw_g, 0.02)
        f = _step(robot, st, c[0], c[1], c[2], c[3], 1.0)
        if abs(_wrap(f.tcp[5] - yaw_g)) < 0.05 and abs(_wrap(st["cmd"][3] - yaw_g)) < 1e-6:
            break
    # --- descend while tracking, one more wrist correction on the way
    corrected = False
    for _ in range(40):
        g = pred(st["n"] + 1 + LEAD)
        c = _carrot(st, [g[0], g[1], gz], yaw_g, 0.012)
        f = _step(robot, st, c[0], c[1], c[2], c[3], 1.0)
        if not corrected and f.tcp[2] < 0.10:
            corrected = True
            cb = _wrist_find(f, color, pred(st["n"]), radius=0.02, minpix=60)
            if cb is not None:
                est["p"] = np.array(cb["xy"], float)
                est["t"] = st["n"]
        if f.tcp[2] < gz + 0.005:
            break
    # --- close while tracking
    for _ in range(9):
        g = pred(st["n"] + 1 + LEAD)
        _step(robot, st, g[0], g[1], gz, yaw_g, -1.0)
    # --- lift (track the first few steps so the gripper does not drag)
    for i in range(30):
        if i < 5:
            g = pred(st["n"] + 1 + LEAD)
            goal = [g[0], g[1], CARRY_Z]
        else:
            goal = [st["cmd"][0], st["cmd"][1], CARRY_Z]
        c = _carrot(st, goal, yaw_g, 0.014)
        f = _step(robot, st, c[0], c[1], c[2], c[3], -1.0)
        if f.tcp[2] > CARRY_Z - 0.03:
            break
    f = robot.now()
    width = _width(f)
    gxy = [float(st["cmd"][0]), float(st["cmd"][1])]
    if width < 0.008:
        _hold(robot, st, 4, 1.0)
        return {"grasp_failed_at": gxy, "reason": "empty gripper", "finger": width,
                "conflicts": conflicts, "belt_v_mm": vel_out}
    held, npx = _held_color(f)
    if held is not None and held != color and held not in wanted:
        # wrong cube: put it back down outside the bin
        _move(robot, st, [st["cmd"][0], st["cmd"][1], 0.10], yaw_g, -1.0, vmax=0.015, settle=2)
        _hold(robot, st, 6, 1.0)
        _move(robot, st, [st["cmd"][0], st["cmd"][1], 0.16], yaw_g, 1.0, vmax=0.015, settle=2)
        return {"grasp_failed_at": gxy, "reason": "wrong colour held: %s" % held, "belt_v_mm": vel_out}
    if held is None:
        held = color
    _move(robot, st, [bin_xy[0], bin_xy[1], CARRY_Z], yaw_g, -1.0, vmax=0.022, tol=0.008, settle=12)
    f = robot.now()
    width = _width(f)
    if width < 0.008:
        _hold(robot, st, 3, 1.0)
        return {"grasp_failed_at": gxy, "reason": "cube dropped in transit", "belt_v_mm": vel_out}
    _hold(robot, st, 8, 1.0)
    return {"placed_color": held, "grasp_xy": gxy, "yaw": float(yaw_g), "finger_before_release": width,
            "belt_v_mm": vel_out, "steps": st["n"]}


def act_press_button(robot, button_xy, depth=0.022, offset=None):
    """Close the gripper, move above the button, refine the cap centre with the wrist camera,
    push down slowly at cap centre + `offset` [dx, dy] to TCP height `depth` and come back up."""
    off = list(offset) if offset is not None else list(BUTTON_OFF)
    st = _new_state(robot)
    f = robot.now()
    if f.tcp[2] < 0.12:
        _move(robot, st, [f.tcp[0], f.tcp[1], 0.16], st["cmd"][3], 1.0, vmax=0.015, settle=2)
    bx, by = float(button_xy[0]), float(button_xy[1])
    f = _move(robot, st, [bx + off[0], by + off[1], 0.13], 0.0, -1.0, vmax=0.022, tol=0.006, settle=10)
    P = _world_points(f.wrist_K, f.wrist_extrinsic, f.wrist_depth)
    z = np.nan_to_num(P[..., 2], nan=-1.0)
    h, s, v = _hsv(f.wrist_rgb)
    dist = np.hypot(np.nan_to_num(P[..., 0], nan=9.0) - bx, np.nan_to_num(P[..., 1], nan=9.0) - by)
    cap = (s < 0.1) & (z > 0.024) & (z < 0.045) & (dist < 0.05)
    refined = False
    if cap.sum() >= 100:
        c = np.mean(P[cap][:, :2], 0)
        bx, by = float(c[0]), float(c[1])
        refined = True
    tx, ty = bx + off[0], by + off[1]
    _move(robot, st, [tx, ty, 0.13], 0.0, -1.0, vmax=0.015, tol=0.004, settle=8)
    _hold(robot, st, 3, -1.0)
    _move(robot, st, [tx, ty, 0.07], 0.0, -1.0, vmax=0.012, settle=2)
    _move(robot, st, [tx, ty, float(depth)], 0.0, -1.0, vmax=0.004, tol=0.003, settle=12)
    _hold(robot, st, 8, -1.0)
    _move(robot, st, [tx, ty, 0.15], 0.0, -1.0, vmax=0.012, settle=3)
    return {"pressed": True, "button_xy": [bx, by], "refined": refined}
