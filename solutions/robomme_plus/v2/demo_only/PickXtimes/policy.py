"""PickXtimes (RoboMME-Plus): pick the goal-coloured cube, place it on the purple target N times, press the button.

Plus differences handled here (from the assigned demos): the target disk may MOVE along a closed path while the
cube is not resting on it (it stops when the cube is released onto it), table textures vary (grey/wood), and extra
distractor cubes (e.g. yellow) can appear. The place action therefore tracks the target in closed loop every step.
"""

XOFF = -0.0055        # measured TCP minus perceived cube-top centre x at expert grasps (69 hover views, std ~0.5 mm)
YOFF = 0.0
TARGET_R = 0.0385     # outer radius of the purple target ring (circle fits on demo frames: 0.038-0.039 m)
CARRY_Z = 0.16        # lift / travel height (expert lifts to ~0.168)
GRASP_Z = 0.02        # TCP z at expert grasps 0.017-0.022
RELEASE_Z = 0.037     # TCP z at expert releases 0.032-0.044
PRESS_Z_MIN = 0.004
HOME = (-0.06, 0.0, 0.52)
LEAD = 2.5            # controller lag in steps (measured TCP follows commanded pose ~2-3 steps later)
KP_TRACK = 0.5        # extra correction on measured TCP-vs-target error while tracking
COUNT_WORDS = {"once": 1, "one": 1, "twice": 2, "two": 2, "three": 3, "thrice": 3, "four": 4, "five": 5,
               "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
COLORS = ("red", "green", "blue", "yellow")
MEM_KEYS = ["stage", "placed", "fails", "n_required", "color", "target", "button", "last_cube", "grasp_yaw",
            "presses"]


# ----------------------------------------------------------------------------------------------- parsing
def _parse_goal(goal):
    g = str(goal).lower().replace(",", " ").replace(".", " ")
    words = g.split()
    color = "green"
    best = None
    for c in COLORS:
        k = g.find(c + " cube")
        if k < 0:
            k = g.find(c)
        if k >= 0 and (best is None or k < best):
            best, color = k, c
    n = None
    for i, w in enumerate(words):
        if w in ("times", "time") and i > 0:
            p = words[i - 1]
            if p.isdigit():
                n = int(p)
            elif p in COUNT_WORDS:
                n = COUNT_WORDS[p]
        if w in ("twice", "thrice") and n is None:
            n = COUNT_WORDS[w]
    if n is None:
        n = 1
    return color, max(1, int(n))


def _last_val(last, key):
    """Read one scalar (number/bool) or flat number list from the JSON text of the previous act result."""
    if isinstance(last, dict):
        return last.get(key)
    if not isinstance(last, str):
        return None
    tag = '"' + key + '": '
    k = last.find(tag)
    if k < 0:
        return None
    s = last[k + len(tag):]
    if s.startswith("["):
        e = s.find("]")
        if e < 0:
            return None
        out = []
        for tok in s[1:e].split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok == "null":
                out.append(None)
                continue
            try:
                out.append(float(tok))
            except ValueError:
                return None
        return out
    e = len(s)
    for ch in (",", "}"):
        j = s.find(ch)
        if 0 <= j < e:
            e = j
    tok = s[:e].strip()
    if tok == "true":
        return True
    if tok == "false":
        return False
    if tok == "null":
        return None
    if tok.startswith('"'):
        return tok.strip('"')
    try:
        return float(tok)
    except ValueError:
        return None


# ----------------------------------------------------------------------------------------------- perception
def _cloud(frame, cam):
    """World XYZ for every pixel of one camera (H, W, 3) and validity mask, or (None, None)."""
    depth = getattr(frame, cam + "_depth", None)
    rgb = getattr(frame, cam + "_rgb", None)
    if depth is None or rgb is None:
        return None, None
    d = np.asarray(depth).astype(float) / 1000.0
    K = np.asarray(getattr(frame, cam + "_K"), dtype=float)
    E = np.asarray(getattr(frame, cam + "_extrinsic"), dtype=float)
    H, W = d.shape[0], d.shape[1]
    u = np.arange(W, dtype=float)[None, :] + 0.5
    v = np.arange(H, dtype=float)[:, None] + 0.5
    x = (u - K[0, 2]) / K[0, 0] * d
    y = (v - K[1, 2]) / K[1, 1] * d
    P = np.stack([x, y, d], -1)
    Pw = (P - E[:, 3]) @ E[:, :3]
    return Pw, d > 0


def _color_mask(rgb, name):
    rgb = np.asarray(rgb)
    r = rgb[..., 0].astype(int)
    g = rgb[..., 1].astype(int)
    b = rgb[..., 2].astype(int)
    if name == "red":
        return (r > 120) & (g < 60) & (b < 60)
    if name == "green":
        return (g > 120) & (r < 80) & (b < 80)
    if name == "blue":
        return (b > 120) & (r < 60) & (g < 60)
    if name == "yellow":
        return (r > 120) & (g > 120) & (b < 60) & (np.abs(r - g) < 50)
    if name == "target":
        return (r > 140) & (b > 170) & (g < 140)
    return (np.abs(r - g) < 10) & (np.abs(g - b) < 10) & (r > 100)


def _largest_cluster(P, rad):
    best = None
    rem = P
    for _ in range(6):
        if len(rem) == 0:
            break
        c = rem[0, :2]
        for _ in range(6):
            sel = np.linalg.norm(rem[:, :2] - c, axis=1) < rad
            c = rem[sel, :2].mean(0)
        sel = np.linalg.norm(rem[:, :2] - c, axis=1) < rad
        if best is None or sel.sum() > len(best):
            best = rem[sel]
        rem = rem[~sel]
    return best


def _wrap90(a):
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def _ang(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _yaw_square(xy):
    xy = xy - xy.mean(0)
    best = None
    for a in np.arange(0.0, 90.0, 1.0):
        th = math.radians(a)
        c, s = math.cos(th), math.sin(th)
        q = xy @ np.array([[c, -s], [s, c]])
        ar = float(np.ptp(q[:, 0]) * np.ptp(q[:, 1]))
        if best is None or ar < best[0]:
            best = (ar, th)
    return _wrap90(best[1])


def _kasa(P):
    A = np.concatenate([2.0 * P, np.ones((len(P), 1))], 1)
    b = (P ** 2).sum(1)
    s = np.linalg.lstsq(A, b, rcond=None)[0]
    c = s[:2]
    r2 = float(s[2] + c @ c)
    return c, math.sqrt(max(r2, 0.0))


def _fit_fixed_r(P, c):
    c = np.array(c, dtype=float)
    for _ in range(10):
        d = P - c
        n = np.linalg.norm(d, axis=1) + 1e-9
        J = -d / n[:, None]
        step = np.linalg.lstsq(J, -(n - TARGET_R), rcond=None)[0]
        c = c + step
        if float(np.linalg.norm(step)) < 1e-5:
            break
    res = np.abs(np.linalg.norm(P - c, axis=1) - TARGET_R)
    return c, float(np.median(res))


def _target_cam(frame, cam, Pw=None, ok=None):
    """Target centre from the OUTER edge of the purple ring (pixels touching bare table), circle fit.
    Robust to the held cube / gripper occluding part of the ring. Returns (xy, n_edge) or (None, n)."""
    rgb = getattr(frame, cam + "_rgb", None)
    if rgb is None:
        return None, 0
    if Pw is None:
        Pw, ok = _cloud(frame, cam)
    if Pw is None:
        return None, 0
    z = Pw[..., 2]
    M = _color_mask(rgb, "target") & ok & (z > 0.002) & (z < 0.02)
    if int(M.sum()) < 10:
        return None, int(M.sum())
    T = ok & (z < 0.0045) & (z > -0.01)
    N = np.zeros(T.shape, dtype=bool)
    N[1:, :] |= T[:-1, :]
    N[:-1, :] |= T[1:, :]
    N[:, 1:] |= T[:, :-1]
    N[:, :-1] |= T[:, 1:]
    B = Pw[M & N][:, :2]
    allp = Pw[M][:, :2]
    if len(B) < 8:
        return None, len(B)
    # keep the cluster around the bulk of purple pixels (single target)
    C = _largest_cluster(np.concatenate([allp, np.zeros((len(allp), 1))], 1), 0.06)
    cen = C[:, :2].mean(0)
    B = B[np.linalg.norm(B - cen, axis=1) < 0.07]
    if len(B) < 8:
        return None, len(B)
    c, r = _kasa(B)
    if not (0.033 < r < 0.045) or float(np.linalg.norm(c - cen)) > 0.05:
        c, res = _fit_fixed_r(B, cen)
        if res > 0.004:
            return None, len(B)
    d = B - c
    res = float(np.median(np.abs(np.linalg.norm(d, axis=1) - TARGET_R)))
    ang = np.arctan2(d[:, 1], d[:, 0])
    bins = np.floor((ang + math.pi) / (2 * math.pi) * 12).astype(int) % 12
    cover = len(set(bins.tolist()))
    if cover < 5 or res > 0.003:
        return None, len(B)       # too little of the ring edge visible (e.g. target at image border)
    return [float(c[0]), float(c[1])], len(B) * cover / 12.0


def _target(frame):
    """Best target estimate: wrist camera if it sees enough ring edge, else front camera."""
    cw, nw = _target_cam(frame, "wrist")
    if cw is not None and nw >= 40:
        return cw, nw, "wrist"
    cf, nf = _target_cam(frame, "front")
    if cf is not None and (cw is None or nf >= nw):
        return cf, nf, "front"
    if cw is not None:
        return cw, nw, "wrist"
    return None, 0, None


def _cube_cam(frame, cam, color, near=None, near_rad=0.06):
    rgb = getattr(frame, cam + "_rgb", None)
    if rgb is None:
        return None, None, 0
    Pw, ok = _cloud(frame, cam)
    if Pw is None:
        return None, None, 0
    P = Pw[_color_mask(rgb, color) & ok]
    if len(P):
        P = P[(P[:, 2] > -0.02) & (P[:, 2] < 0.07) & (P[:, 0] > -0.5) & (P[:, 0] < 0.4)]
    if near is not None and len(P):
        P = P[np.linalg.norm(P[:, :2] - np.asarray(near[:2], dtype=float), axis=1) < near_rad]
    if len(P) < 15:
        return None, None, len(P)
    C = _largest_cluster(P, 0.035)
    if C is None or len(C) < 15:
        return None, None, 0
    top = C[C[:, 2] > C[:, 2].max() - 0.004]
    if len(top) < 6:
        return None, None, len(top)
    xy = [float(top[:, 0].mean()), float(top[:, 1].mean()), float(C[:, 2].max())]
    return xy, float(_yaw_square(top[:, :2])), len(top)


def _cube(frame, color, near=None, near_rad=0.06):
    """Goal-colour cube top centre (world) and yaw; wrist camera first (closer), front as fallback."""
    best = (None, None, 0)
    for cam in ("wrist", "front"):
        c, y, n = _cube_cam(frame, cam, color, near, near_rad)
        if c is not None and n >= 15:
            return c, y
        if c is not None and n > best[2]:
            best = (c, y, n)
    return best[0], best[1]


def _button(frame):
    """Button (white plate + grey cap, top ~0.033 m) centre from grey/white pixels 0.02-0.05 m above table."""
    out = []
    for cam in ("wrist", "front"):
        rgb = getattr(frame, cam + "_rgb", None)
        if rgb is None:
            continue
        Pw, ok = _cloud(frame, cam)
        if Pw is None:
            continue
        P = Pw[_color_mask(rgb, "gray") & ok]
        if len(P):
            P = P[(P[:, 2] > 0.02) & (P[:, 2] < 0.05) & (P[:, 0] > -0.5) & (P[:, 0] < 0.4)]
        if len(P) >= 30:
            C = _largest_cluster(P, 0.05)
            if C is not None and len(C) >= 30:
                c = (C[:, :2].min(0) + C[:, :2].max(0)) / 2
                out.append([float(c[0]), float(c[1])])
    if not out:
        return None
    return [float(np.mean([o[0] for o in out])), float(np.mean([o[1] for o in out]))]


def _holding(fingers):
    """Fingers stop at ~0.019-0.022 m each on the 0.04 m cube; 0.04 = open, ~0 = closed on nothing."""
    fw = [float(v) for v in fingers]
    if not fw:
        return False
    a = sum(fw) / len(fw)
    return bool(0.007 < a < 0.034)


def _off(yaw):
    """TCP-minus-object offset rotated with the gripper yaw (demos only show yaw ~ 0)."""
    c, s = math.cos(yaw), math.sin(yaw)
    return XOFF * c - YOFF * s, XOFF * s + YOFF * c


# ----------------------------------------------------------------------------------------------- motion
def _tcp(robot):
    f = robot.now()
    return np.asarray(f.tcp, dtype=float)


def _move(robot, x, y, z, yaw, grip, vmax=0.015, tol=0.004, settle=30):
    """Straight-line setpoint motion at <= vmax per step, then settle on the measured TCP."""
    t = _tcp(robot)
    p = t[:3].copy()
    cy = float(t[5])
    goal = np.array([x, y, z], dtype=float)
    for _ in range(400):
        d = goal - p
        n = float(np.linalg.norm(d))
        dy = _ang(yaw - cy)
        if n < 1e-6 and abs(dy) < 1e-4:
            break
        if n > vmax:
            d = d * (vmax / n)
        p = p + d
        cy = cy + max(-0.06, min(0.06, dy))
        robot.step(p[0], p[1], p[2], math.pi, 0.0, cy, grip)
    for _ in range(settle):
        m = _tcp(robot)[:3]
        if np.linalg.norm(m - goal) < tol:
            break
        robot.step(goal[0], goal[1], goal[2], math.pi, 0.0, yaw, grip)
    return robot.now()


def _hold(robot, x, y, z, yaw, grip, n):
    for _ in range(n):
        robot.step(x, y, z, math.pi, 0.0, yaw, grip)


def _goto_above(robot, x, y, z, yaw, grip):
    """Rise to travel height if needed, translate at that height, then go to z."""
    t = _tcp(robot)
    far = float(np.hypot(t[0] - x, t[1] - y)) > 0.03
    if far and t[2] < CARRY_Z - 0.02:
        _move(robot, t[0], t[1], CARRY_Z, float(t[5]), grip, tol=0.01, settle=5)
    if far:
        _move(robot, x, y, max(z, CARRY_Z - 0.01), yaw, grip, vmax=0.018, tol=0.006, settle=10)
    _move(robot, x, y, z, yaw, grip, tol=0.004, settle=20)


def _descend_until(robot, x, y, z_min, yaw, grip, vmax=0.006):
    """Lower the setpoint toward z_min; stop on reaching it or on stall (contact)."""
    z_set = float(_tcp(robot)[2])
    hist = []
    for _ in range(200):
        z_set = max(z_min, z_set - vmax)
        robot.step(x, y, z_set, math.pi, 0.0, yaw, grip)
        mz = float(_tcp(robot)[2])
        hist.append(mz)
        if mz < z_min + 0.003:
            break
        if len(hist) > 6 and hist[-6] - mz < 0.001 and (z_set <= z_min + 1e-6 or z_set < mz - 0.004):
            break
    return float(_tcp(robot)[2])


# ----------------------------------------------------------------------------------------------- actions
def act_pick(robot, x, y, yaw, color="green"):
    """Pick the cube whose perceived top centre is (x, y) world m, gripper yaw (rad): go above, re-detect the cube
    with the wrist camera, descend, close, lift to carry height. Returns finger widths and whether it is held."""
    ox, oy = _off(yaw)
    _goto_above(robot, x + ox, y + oy, CARRY_Z, yaw, 1.0)
    _hold(robot, x + ox, y + oy, CARRY_Z, yaw, 1.0, 2)
    c, cy = _cube(robot.now(), color, near=[x, y], near_rad=0.05)
    refined = False
    if c is not None:
        x, y = c[0], c[1]
        if cy is not None:
            yaw = _wrap90(cy)
        refined = True
        ox, oy = _off(yaw)
        _move(robot, x + ox, y + oy, CARRY_Z - 0.01, yaw, 1.0, vmax=0.012, tol=0.004, settle=10)
    _move(robot, x + ox, y + oy, GRASP_Z + 0.025, yaw, 1.0, vmax=0.016, tol=0.006, settle=6)
    _move(robot, x + ox, y + oy, GRASP_Z, yaw, 1.0, vmax=0.008, tol=0.003, settle=12)
    _hold(robot, x + ox, y + oy, GRASP_Z, yaw, -1.0, 8)
    _move(robot, x + ox, y + oy, CARRY_Z, yaw, -1.0, vmax=0.014, tol=0.01, settle=4)
    fw = [float(v) for v in robot.now().fingers]
    return {"holding": _holding(fw), "fingers": fw, "cube": [float(x), float(y)], "yaw": float(yaw),
            "refined": refined, "tcp": [float(v) for v in robot.now().tcp]}


def act_place(robot, tx, ty, yaw, color="green"):
    """Carry the held cube onto the (possibly moving) purple target, tracking it every step from RGB-D:
    feed-forward on its estimated velocity, descend when aligned, release over it, lift. (tx, ty) is the last
    known target centre. Returns release info, the target/cube positions afterwards and whether the target
    still moves (it stopped in every demo once the cube was placed on it)."""
    ox, oy = _off(yaw)
    t = _tcp(robot)
    sp = t[:3].copy()
    hist = []
    c = np.array([tx, ty], dtype=float)
    v = np.zeros(2)
    released = False
    rel_err = None
    rel_k = None
    lost = 0
    low = 0
    for k in range(420):
        f = robot.now()
        det, n, cam = _target(f)
        if det is not None:
            hist.append((k, det[0], det[1]))
            hist = hist[-8:]
            c = np.array(det, dtype=float)
            lost = 0
            old = [h for h in hist if k - 6 <= h[0] <= k - 3]
            if old:
                h0 = old[0]
                dt = float(k - h0[0])
                v = (c - np.array([h0[1], h0[2]])) / dt
                sv = float(np.linalg.norm(v))
                if sv > 0.012:
                    v = v * (0.012 / sv)
                if sv < 0.0008:
                    v = np.zeros(2)
        else:
            lost += 1
            c = c + v
        if lost > 40:
            break
        tcp = np.asarray(f.tcp, dtype=float)
        want = c + np.array([ox, oy])
        e2 = want - tcp[:2]
        err = float(np.linalg.norm(e2))
        # feed-forward on target velocity + mild correction of the measured tracking error (lag mismatch)
        corr = e2 * KP_TRACK if err < 0.03 else np.zeros(2)
        aim = want + v * LEAD + corr
        d = aim - sp[:2]
        dn = float(np.linalg.norm(d))
        lim = 0.022
        if dn > lim:
            d = d * (lim / dn)
        sp[0] += d[0]
        sp[1] += d[1]
        if err < 0.015 and lost == 0:
            sp[2] = max(RELEASE_Z, sp[2] - 0.012)
        elif lost > 3 or err > 0.03:
            sp[2] = min(0.09, sp[2] + 0.006) if sp[2] < 0.09 else sp[2]   # back off / regain the view
        if tcp[2] < RELEASE_Z + 0.006 and sp[2] <= RELEASE_Z + 1e-6:
            low += 1
        else:
            low = 0
        thr = min(0.016, 0.006 + 0.0003 * max(0, low - 10))
        if low > 0 and err < thr and lost == 0:
            released = True
            rel_err = err
            rel_k = k
            break
        robot.step(sp[0], sp[1], sp[2], math.pi, 0.0, yaw, -1.0)
    if not released:
        # give up tracking for this call: keep holding, lift back to carry height, let the policy retry
        tcp = _tcp(robot)
        _move(robot, tcp[0], tcp[1], CARRY_Z, yaw, -1.0, vmax=0.014, tol=0.01, settle=4)
        tcp = _tcp(robot)
        return {"released": False, "holding": _holding(robot.now().fingers),
                "target": [float(c[0]), float(c[1])], "tcp": [float(v_) for v_ in tcp], "placed_ok": False}
    tcp = _tcp(robot)
    _hold(robot, tcp[0], tcp[1], tcp[2], yaw, 1.0, 6)
    _move(robot, tcp[0], tcp[1], CARRY_Z, yaw, 1.0, vmax=0.014, tol=0.01, settle=4)
    s1 = []
    for _ in range(3):
        d1, _n1, _c1 = _target(robot.now())
        if d1 is not None:
            s1.append(d1)
        robot.step(tcp[0], tcp[1], CARRY_Z, math.pi, 0.0, yaw, 1.0)
    _hold(robot, tcp[0], tcp[1], CARRY_Z, yaw, 1.0, 6)
    s2 = []
    for _ in range(3):
        robot.step(tcp[0], tcp[1], CARRY_Z, math.pi, 0.0, yaw, 1.0)
        d2, _n2, _c2 = _target(robot.now())
        if d2 is not None:
            s2.append(d2)
    f2 = robot.now()
    t1 = [float(np.mean([p[0] for p in s1])), float(np.mean([p[1] for p in s1]))] if s1 else None
    t2 = [float(np.mean([p[0] for p in s2])), float(np.mean([p[1] for p in s2]))] if s2 else None
    tgt = t2 if t2 is not None else (t1 if t1 is not None else [float(c[0]), float(c[1])])
    moving = None
    if t1 is not None and t2 is not None:
        # ~9 steps apart; demo targets move >= 2.5 mm/step, static estimates jitter < 1 mm
        moving = bool(math.hypot(t2[0] - t1[0], t2[1] - t1[1]) > 0.01)
    cube, _cy = _cube(f2, color, near=[float(tcp[0] - ox), float(tcp[1] - oy)], near_rad=0.07)
    dist = None
    if cube is not None:
        dist = float(math.hypot(cube[0] - tgt[0], cube[1] - tgt[1]))
    ok = bool(dist is not None and dist < 0.03 and moving is not True)
    return {"released": True, "placed_ok": ok, "dist": dist, "target_moving": moving,
            "release_err": float(rel_err), "steps": int(rel_k), "target": [float(v_) for v_ in tgt],
            "cube": None if cube is None else [float(cube[0]), float(cube[1])],
            "holding": _holding(robot.now().fingers), "tcp": [float(v_) for v_ in robot.now().tcp]}


def act_press(robot, x, y):
    """Close the gripper, go above the button centre (x, y), press down until contact/stall, then lift."""
    t = _tcp(robot)
    yaw = 0.0
    ox, oy = _off(yaw)
    _hold(robot, t[0], t[1], t[2], float(t[5]), -1.0, 6)
    _goto_above(robot, x + ox, y + oy, 0.10, yaw, -1.0)
    z = _descend_until(robot, x + ox, y + oy, PRESS_Z_MIN, yaw, -1.0, vmax=0.006)
    _hold(robot, x + ox, y + oy, max(PRESS_Z_MIN, z - 0.01), yaw, -1.0, 6)
    _move(robot, x + ox, y + oy, CARRY_Z, yaw, -1.0, vmax=0.012, tol=0.01, settle=4)
    return {"pressed_z": z, "tcp": [float(v) for v in robot.now().tcp]}


def act_observe(robot):
    """Move to the high home viewpoint (gripper open) so the wrist camera sees the whole table."""
    t = _tcp(robot)
    if t[2] < CARRY_Z - 0.02:
        _move(robot, t[0], t[1], CARRY_Z, float(t[5]), 1.0, tol=0.01, settle=5)
    _move(robot, HOME[0], HOME[1], HOME[2], 0.0, 1.0, vmax=0.02, tol=0.01, settle=20)
    _hold(robot, HOME[0], HOME[1], HOME[2], 0.0, 1.0, 4)
    return {"tcp": [float(v) for v in robot.now().tcp]}


# ----------------------------------------------------------------------------------------------- decision
def _init_mem(memory):
    m = {}
    for k in MEM_KEYS:
        m[k] = memory.get(k) if isinstance(memory, dict) else None
    if m["stage"] is None:
        m["stage"] = "start"
    for k in ("placed", "fails", "presses"):
        if m[k] is None:
            m[k] = 0
        m[k] = int(m[k])
    return m


def perceive_decide(obs, goal, memory, last):
    """Stage machine. start/observe -> pick (goal-colour cube) -> place (track the possibly moving target, verify
    the cube rests on a stopped target) -> repeat until `placed` == N parsed from the goal -> press the button.
    Memory: progress counters, goal parse, last cube / target / button positions, grasp yaw."""
    m = _init_mem(memory)
    color, n = _parse_goal(goal)
    m["color"] = color
    m["n_required"] = n
    f = obs.current
    stage = m["stage"]
    cur_yaw = float(np.asarray(f.tcp, dtype=float)[5])

    tdet, _tn, _tc = _target(f)
    if tdet is not None:
        m["target"] = [float(tdet[0]), float(tdet[1])]
    if m["button"] is None:
        b = _button(f)
        if b is not None:
            m["button"] = b

    def find_cube():
        near = m["last_cube"]
        c, cy = (None, None)
        if near is not None:
            c, cy = _cube(f, color, near=near, near_rad=0.08)
        if c is None:
            c, cy = _cube(f, color)
        return c, cy

    def pick_act(c, cy):
        yaw = _wrap90(cy) if cy is not None else _wrap90(cur_yaw)
        m["grasp_yaw"] = float(yaw)
        m["last_cube"] = [float(c[0]), float(c[1])]
        m["stage"] = "pick"
        return {"tool": "act_pick", "args": {"x": float(c[0]), "y": float(c[1]), "yaw": float(yaw), "color": color}}

    def place_act():
        t = m["target"]
        if t is None:
            t = [float(f.tcp[0]), float(f.tcp[1])]
        m["stage"] = "place"
        gy = m["grasp_yaw"] if m["grasp_yaw"] is not None else cur_yaw
        return {"tool": "act_place", "args": {"tx": float(t[0]), "ty": float(t[1]), "yaw": float(gy), "color": color}}

    def press_act():
        b = m["button"]
        m["stage"] = "press"
        m["presses"] = int(m["presses"]) + 1
        return {"tool": "act_press", "args": {"x": float(b[0]), "y": float(b[1])}}

    def observe_act():
        m["stage"] = "observe"
        return {"tool": "act_observe", "args": {}}

    act = None
    holding_now = _holding(f.fingers) and float(f.tcp[2]) > 0.06

    if stage == "pick":
        held = _last_val(last, "holding")
        cxy = _last_val(last, "cube")
        if isinstance(cxy, list) and len(cxy) >= 2 and cxy[0] is not None:
            m["last_cube"] = [float(cxy[0]), float(cxy[1])]
        y_used = _last_val(last, "yaw")
        if isinstance(y_used, float):
            m["grasp_yaw"] = float(y_used)
        if held is True or (held is None and holding_now):
            act = place_act()
        else:
            m["fails"] = int(m["fails"]) + 1
            stage = "start"
    elif stage == "place":
        ok = _last_val(last, "placed_ok")
        cxy = _last_val(last, "cube")
        if isinstance(cxy, list) and len(cxy) >= 2 and cxy[0] is not None:
            m["last_cube"] = [float(cxy[0]), float(cxy[1])]
        if ok is True:
            m["placed"] = int(m["placed"]) + 1
            m["presses"] = 0
            stage = "start"
        else:
            released = _last_val(last, "released")
            held = _last_val(last, "holding")
            if released is False and (held is True or holding_now):
                act = place_act()           # tracking gave up while still holding: try again
            else:
                m["fails"] = int(m["fails"]) + 1
                stage = "start"
    elif stage == "press":
        # the episode did not end after the press: re-detect the button and press again
        b = _button(f)
        if b is not None and m["button"] is not None and math.hypot(b[0] - m["button"][0], b[1] - m["button"][1]) < 0.04:
            m["button"] = b
        if int(m["presses"]) < 2 and m["button"] is not None:
            act = press_act()
        else:
            stage = "start"

    if act is None:
        if int(m["placed"]) >= n and int(m["presses"]) < 2:
            if m["button"] is not None:
                act = press_act()
            elif stage != "observe":
                act = observe_act()
            else:
                b = _button(f)
                if b is not None:
                    m["button"] = b
                    act = press_act()
                else:
                    act = observe_act()
        else:
            if holding_now and stage != "pick":
                act = place_act()
            else:
                c, cy = find_cube()
                if c is not None:
                    act = pick_act(c, cy)
                else:
                    act = observe_act()
    return {"memory": {k: m.get(k) for k in MEM_KEYS}, "act": act}
