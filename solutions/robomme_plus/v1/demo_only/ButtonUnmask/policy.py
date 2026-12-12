"""ButtonUnmask (RoboMME-Plus) policy.

Plus variant observed in the assigned demos: coloured cubes are revealed in timed
waves (each visible ~32 steps, then containers drop onto them, next wave ~12 steps
later), several distractor colours, many containers, multiple cubes of one colour
("all containers hiding green cubes"), and a tall pillar that occludes the front
camera.  Strategy: (1) hold the high start pose, whose wrist camera sees the whole
table top-down, and record every cube sighting until the reveal has ended;
(2) press the button; (3) lift the containers over the goal-coloured cubes in goal
order, putting each back except the final one.
"""

COLOR_NAMES = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "black")
COLOR_ALIASES = {"violet": "purple", "magenta": "pink"}
CUBE_Z_LO = 0.02            # cube top faces are at z~0.030-0.034 m; button base <=0.017
CUBE_Z_HI = 0.05
TRACK_RADIUS = 0.035         # one cube spans up to ~0.047 m (rotated top face); same-colour cubes under
                            # different containers are >= ~0.038 m apart
BIN_TOP_LO = 0.064          # container top surface is at z~0.072-0.073 m
BIN_TOP_HI = 0.09
BIN_RADIUS = 0.026
GRASP_DX = -0.0063          # expert grasp TCP is 6.3+-0.5 mm -x of the wrist-measured container centre
PRESS_DX = -0.003           # expert press TCP is ~3 mm -x of the wrist-measured plunger centre
GRASP_Z = 0.063
HOVER_Z = 0.20
PRESS_HOVER_Z = 0.15
PRESS_Z = 0.006
QUIET_FRAMES = 30           # reveal is over when no new cube appeared this long after a cover
WATCH_CAP = 420             # never watch longer than this many frames
WATCH_CHUNK = 20
DEFAULT_BUTTON = [-0.17, 0.0]


# ----------------------------------------------------------------------------- geometry

def _cloud(depth, K, E):
    """Back-project an aligned optical-axis depth image (mm) to world XYZ (H,W,3) and validity."""
    depth = np.asarray(depth)
    H, W = depth.shape
    K = np.asarray(K, dtype=float)
    v, u = np.mgrid[0:H, 0:W]
    z = depth.astype(float) / 1000.0
    x = (u + 0.5 - K[0][2]) / K[0][0] * z
    y = (v + 0.5 - K[1][2]) / K[1][1] * z
    pc = np.stack([x, y, z], -1)
    E = np.asarray(E, dtype=float)
    pw = (pc - E[:, 3]) @ E[:, :3]
    return pw, z > 0


def _cam(frame, name):
    """(rgb, world cloud, valid) for camera 'front' or 'wrist', or None when missing."""
    rgb = getattr(frame, name + "_rgb", None)
    depth = getattr(frame, name + "_depth", None)
    K = getattr(frame, name + "_K", None)
    E = getattr(frame, name + "_extrinsic", None)
    if rgb is None or depth is None or K is None or E is None:
        return None
    P, ok = _cloud(depth, K, E)
    return np.asarray(rgb), P, ok


def _hsv(rgb):
    c = rgb.astype(float) / 255.0
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    mx = c.max(2)
    mn = c.min(2)
    d = mx - mn + 1e-9
    h = np.where(mx == r, ((g - b) / d) % 6.0,
                 np.where(mx == g, (b - r) / d + 2.0, (r - g) / d + 4.0)) * 60.0
    s = (mx - mn) / (mx + 1e-9)
    return h, s, mx


def _hue_name(h):
    if h < 20 or h >= 330:
        return "red"
    if h < 50:
        return "orange"
    if h < 80:
        return "yellow"
    if h < 170:
        return "green"
    if h < 200:
        return "cyan"
    if h < 260:
        return "blue"
    if h < 305:
        return "purple"
    return "pink"


def _clusters(xy, radius, min_pts):
    """Greedy mean-shift clustering of Nx2 points; returns list of (centre, count)."""
    out = []
    pts = xy
    guard = 0
    while len(pts) >= min_pts and guard < 40:
        guard += 1
        c = pts[0]
        for _ in range(4):
            sel = pts[np.linalg.norm(pts - c, axis=1) < radius]
            if len(sel) == 0:
                break
            c = sel.mean(0)
        d = np.linalg.norm(pts - c, axis=1)
        member = d < radius
        if not member.any():
            member = np.zeros(len(pts), dtype=bool)
            member[0] = True
        if int(member.sum()) >= min_pts:
            out.append(([float(c[0]), float(c[1])], int(member.sum())))
        pts = pts[~member]
    return out


def _detect_cubes(frame, cams=("wrist", "front")):
    """Coloured cube sightings [(colour, [x,y], npix, cam)] from one frame.

    Pixels: saturated (s>0.45, v>0.3) or black (v<0.2), world z in [0.02,0.05]
    (cube top faces), inside the table area."""
    out = []
    tcp = np.asarray(frame.tcp, dtype=float) if hasattr(frame, "tcp") else None
    for cam in cams:
        got = _cam(frame, cam)
        if got is None:
            continue
        rgb, P, ok = got
        h, s, v = _hsv(rgb)
        geo = ok & (P[..., 2] > CUBE_Z_LO) & (P[..., 2] < CUBE_Z_HI) \
            & (P[..., 0] > -0.45) & (P[..., 0] < 0.45) & (np.abs(P[..., 1]) < 0.55)
        if tcp is not None and float(tcp[2]) < 0.2:
            # gripper fingers (black) near the table are not cubes
            geo = geo & (np.hypot(P[..., 0] - tcp[0], P[..., 1] - tcp[1]) > 0.07)
        chrom = geo & (s > 0.45) & (v > 0.3)
        black = geo & (v < 0.2)
        min_pts = 6 if cam == "wrist" else 4
        if chrom.any():
            hh = h[chrom]
            q = P[chrom][:, :2]
            names = np.array([_hue_name(float(x)) for x in hh])
            for name in COLOR_NAMES[:-1]:
                sel = names == name
                if int(sel.sum()) >= min_pts:
                    for c, n in _clusters(q[sel], 0.03, min_pts):
                        out.append((name, c, n, cam))
        if int(black.sum()) >= min_pts:
            for c, n in _clusters(P[black][:, :2], 0.03, min_pts):
                out.append(("black", c, n, cam))
    return out


def _detect_button(frame):
    """World XY of the button plunger top (highest part of the only low raised object
    near the robot side of the table), measured preferably in the top-down wrist view."""
    for cam in ("wrist", "front"):
        got = _cam(frame, cam)
        if got is None:
            continue
        rgb, P, ok = got
        area = ok & (P[..., 0] > -0.40) & (P[..., 0] < -0.05) & (np.abs(P[..., 1]) < 0.2)
        m = area & (P[..., 2] > 0.004) & (P[..., 2] < 0.045)
        if int(m.sum()) < 20:
            continue
        q = P[m]
        tall = P[area & (P[..., 2] > 0.05) & (P[..., 2] < 0.1)][:, :2]
        cl = _clusters(q[:, :2], 0.05, 20)
        # a resting container (top at ~0.073 m) is not the button
        cl = [a for a in cl if len(tall) == 0 or
              int((np.linalg.norm(tall - np.array(a[0]), axis=1) < 0.03).sum()) < 20]
        if not cl:
            continue
        cl.sort(key=lambda a: -a[1])
        c = np.array(cl[0][0])
        q = q[np.linalg.norm(q[:, :2] - c, axis=1) < 0.06]
        zt = float(np.percentile(q[:, 2], 95))
        top = q[q[:, 2] > zt - 0.004]
        if len(top) < 5:
            continue
        return [float(top[:, 0].mean()), float(top[:, 1].mean())]
    return None


def _detect_obstacle(frame):
    """Tall static obstacle (e.g. the pillar) as [xmin, ymin, xmax, ymax, ztop] or None.
    Uses both views; ignores points near the robot TCP."""
    tcp = np.asarray(frame.tcp, dtype=float)
    pts = []
    for cam in ("wrist", "front"):
        got = _cam(frame, cam)
        if got is None:
            continue
        rgb, P, ok = got
        m = ok & (P[..., 2] > 0.1) & (P[..., 2] < 0.6) & (np.abs(P[..., 0]) < 0.5) \
            & (np.abs(P[..., 1]) < 0.6) \
            & (np.hypot(P[..., 0] - tcp[0], P[..., 1] - tcp[1]) > 0.15)
        if int(m.sum()) > 0:
            pts.append(P[m])
    if not pts:
        return None
    q = np.concatenate(pts, 0)
    if len(q) < 50:
        return None
    cl = _clusters(q[:, :2], 0.08, 50)
    if not cl:
        return None
    cl.sort(key=lambda a: -a[1])
    c = np.array(cl[0][0])
    q = q[np.linalg.norm(q[:, :2] - c, axis=1) < 0.12]
    return [float(np.percentile(q[:, 0], 2)), float(np.percentile(q[:, 1], 2)),
            float(np.percentile(q[:, 0], 98)), float(np.percentile(q[:, 1], 98)),
            float(np.percentile(q[:, 2], 99))]


# ----------------------------------------------------------------------------- goal

def _color_in(text):
    """(index, colour) of the first colour word in text, or None."""
    best = None
    words = list(COLOR_NAMES) + list(COLOR_ALIASES)
    for w in words:
        j = text.find(w)
        if j >= 0 and (best is None or j < best[0]):
            best = (j, COLOR_ALIASES.get(w, w))
    return best


def _parse_goal(goal):
    """[[colour, 'one'|'all'], ...] in goal order from 'hiding the X cube' / 'all containers
    hiding X cubes' phrases."""
    g = (goal or "").lower().replace(",", " , ").replace(".", " . ")
    items = []
    pos = 0
    prev_end = 0
    while True:
        k = g.find("hiding", pos)
        if k < 0:
            break
        rest = g[k + 6:]
        nxt = rest.find("hiding")
        seg = rest if nxt < 0 else rest[:nxt]
        best = _color_in(seg)
        if best is not None:
            j, col = best
            before = g[prev_end:k]
            after = seg[j:j + 25]
            mode = "one"
            if (" all " in " " + before + " ") or ("every" in before) or ("cubes" in after.split(",")[0]):
                mode = "all"
            items.append([col, mode])
            prev_end = k + 6 + j
        pos = k + 6
    if not items:
        found = []
        for w in list(COLOR_NAMES) + list(COLOR_ALIASES):
            j = g.find(w)
            if j >= 0:
                found.append((j, COLOR_ALIASES.get(w, w)))
        found.sort()
        items = [[c, "one"] for _, c in found]
    return items


# ----------------------------------------------------------------------------- memory helpers

def _update_tracks(tracks, sightings, frame_no):
    """tracks: list of [colour, xw_sum, yw_sum, nw, xf_sum, yf_sum, nf, first, last]."""
    for col, c, n, cam in sightings:
        best = None
        for i, t in enumerate(tracks):
            if t[0] != col:
                continue
            p = _track_xy(t)
            d = math.hypot(p[0] - c[0], p[1] - c[1])
            if d < TRACK_RADIUS and (best is None or d < best[0]):
                best = (d, i)
        if best is None:
            t = [col, 0.0, 0.0, 0, 0.0, 0.0, 0, frame_no, frame_no]
            tracks.append(t)
        else:
            t = tracks[best[1]]
        if cam == "wrist":
            t[1] += c[0]
            t[2] += c[1]
            t[3] += 1
        else:
            t[4] += c[0]
            t[5] += c[1]
            t[6] += 1
        t[8] = frame_no
    return tracks


def _merge_tracks(tracks):
    """Merge same-colour tracks whose centres are closer than TRACK_RADIUS."""
    out = []
    for t in sorted(tracks, key=lambda a: -_track_n(a)):
        p = _track_xy(t)
        hit = None
        for u in out:
            if u[0] == t[0]:
                q = _track_xy(u)
                if math.hypot(p[0] - q[0], p[1] - q[1]) < TRACK_RADIUS:
                    hit = u
                    break
        if hit is None:
            out.append(list(t))
        else:
            for k in (1, 2, 3, 4, 5, 6):
                hit[k] += t[k]
            hit[7] = min(hit[7], t[7])
            hit[8] = max(hit[8], t[8])
    return out


def _track_xy(t):
    if t[3] >= 2 or (t[3] >= 1 and t[6] == 0):
        return [t[1] / t[3], t[2] / t[3]]
    if t[6] >= 1:
        return [t[4] / t[6], t[5] / t[6]]
    return [t[1] / max(1, t[3]), t[2] / max(1, t[3])]


def _track_n(t):
    return int(t[3]) + int(t[6])


# ----------------------------------------------------------------------------- motion

def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _move(robot, target, grip, step=0.012, rstep=0.06, settle=40, tol=0.004):
    """Interpolate the TCP to target [x,y,z,yaw] (roll=pi, pitch=0), then settle."""
    f = robot.now()
    cur = np.array(f.tcp[:3], dtype=float)
    yaw0 = float(f.tcp[5])
    tgt = np.array(target[:3], dtype=float)
    dyaw = _wrap(float(target[3]) - yaw0)
    n = int(max(1, math.ceil(max(np.linalg.norm(tgt - cur) / step, abs(dyaw) / rstep))))
    for i in range(1, n + 1):
        s = i / n
        p = cur + (tgt - cur) * s
        robot.step(p[0], p[1], p[2], math.pi, 0.0, yaw0 + dyaw * s, grip)
    for _ in range(settle):
        f = robot.now()
        err = np.linalg.norm(np.array(f.tcp[:3], dtype=float) - tgt)
        if err < tol and abs(_wrap(float(f.tcp[5]) - float(target[3]))) < 0.03:
            break
        robot.step(tgt[0], tgt[1], tgt[2], math.pi, 0.0, float(target[3]), grip)
    return robot.now()


def _seg_near_box(a, b, box, margin):
    """True when the xy segment a->b passes within margin of the obstacle rectangle."""
    for k in range(21):
        s = k / 20.0
        x = a[0] + (b[0] - a[0]) * s
        y = a[1] + (b[1] - a[1]) * s
        dx = max(box[0] - x, 0.0, x - box[2])
        dy = max(box[1] - y, 0.0, y - box[3])
        if math.hypot(dx, dy) < margin:
            return True
    return False


def _travel(robot, target, grip, obstacle, step=0.012):
    """Move to target [x,y,z,yaw]. If the straight xy path passes close to a known tall
    obstacle (pillar), detour on the robot side (-x) of it at the current/target height."""
    f = robot.now()
    a = [float(f.tcp[0]), float(f.tcp[1])]
    b = [float(target[0]), float(target[1])]
    if obstacle and len(obstacle) >= 5 and _seg_near_box(a, b, obstacle, 0.11) \
            and not _seg_near_box(b, b, obstacle, 0.11) and not _seg_near_box(a, a, obstacle, 0.11):
        wx = min(a[0], b[0], float(obstacle[0]) - 0.13)
        zt = max(float(f.tcp[2]), float(target[2]))
        _move(robot, [a[0], a[1], zt, float(f.tcp[5])], grip, step=step, settle=3)
        _move(robot, [wx, a[1], zt, float(f.tcp[5])], grip, step=step, settle=3)
        _move(robot, [wx, b[1], zt, target[3]], grip, step=step, settle=3)
    return _move(robot, target, grip, step=step)


def _hold(robot, grip, n):
    f = robot.now()
    t = f.tcp
    for _ in range(n):
        robot.step(t[0], t[1], t[2], math.pi, 0.0, t[5], grip)
    return robot.now()


# ----------------------------------------------------------------------------- containers

def _rect_angle(xy):
    """Yaw (rad, in [-pi/4, pi/4)) of the minimum-area square fitting the points."""
    c = xy.mean(0)
    best = None
    for deg in range(0, 90):
        a = math.radians(deg)
        ca, sa = math.cos(a), math.sin(a)
        p0 = (xy[:, 0] - c[0]) * ca + (xy[:, 1] - c[1]) * sa
        p1 = -(xy[:, 0] - c[0]) * sa + (xy[:, 1] - c[1]) * ca
        e0 = np.percentile(p0, 97) - np.percentile(p0, 3)
        e1 = np.percentile(p1, 97) - np.percentile(p1, 3)
        area = e0 * e1
        if best is None or area < best[0]:
            best = (area, a)
    a = best[1]
    if a >= math.pi / 4:
        a -= math.pi / 2
    return a


def _bin_wrist(frame, guess, min_pts=150):
    """Container top centre/yaw near guess from the wrist depth; (xy, yaw, npts) or None."""
    got = _cam(frame, "wrist")
    if got is None:
        return None
    rgb, P, ok = got
    m = ok & (P[..., 2] > BIN_TOP_LO) & (P[..., 2] < BIN_TOP_HI)
    pts = P[m][:, :2]
    if len(pts) < min_pts:
        return None
    c = np.array(guess, dtype=float)
    for radius in (0.03, BIN_RADIUS, BIN_RADIUS, BIN_RADIUS):
        sel = pts[np.linalg.norm(pts - c, axis=1) < radius]
        if len(sel) < min_pts:
            return None
        c = sel.mean(0)
    sel = pts[np.linalg.norm(pts - c, axis=1) < BIN_RADIUS + 0.002]
    return [float(c[0]), float(c[1])], _rect_angle(sel), int(len(sel))


def _bin_front(frame, guess, min_pts=25):
    """Fallback container estimate from the front view (may be occluded by the pillar)."""
    got = _cam(frame, "front")
    if got is None:
        return None
    rgb, P, ok = got
    m = ok & (P[..., 2] > BIN_TOP_LO) & (P[..., 2] < BIN_TOP_HI)
    pts = P[m][:, :2]
    if len(pts) < min_pts:
        return None
    c = np.array(guess, dtype=float)
    for radius in (0.03, BIN_RADIUS, BIN_RADIUS):
        sel = pts[np.linalg.norm(pts - c, axis=1) < radius]
        if len(sel) < min_pts:
            return None
        c = sel.mean(0)
    sel = pts[np.linalg.norm(pts - c, axis=1) < BIN_RADIUS + 0.002]
    # front-view centroids sit ~2.5 mm +x of the wrist-measured centre (side faces)
    return [float(c[0]) - 0.0025, float(c[1])], _rect_angle(sel), int(len(sel))


# ----------------------------------------------------------------------------- act tools

def act_watch(robot, steps=20):
    """Hold the current (high start) pose with the gripper open for `steps` control steps
    so the cameras can watch cubes being revealed and covered."""
    f = robot.now()
    t = [float(v) for v in f.tcp]
    n = int(max(1, min(200, steps)))
    for _ in range(n):
        robot.step(t[0], t[1], t[2], math.pi, 0.0, t[5], 1.0)
    return {"watched": n, "tcp_z": float(robot.now().tcp[2])}


def act_press_button(robot, x, y, obstacle=None):
    """Close the gripper above the button plunger (x,y), push down until blocked, rise again."""
    yaw = 0.0
    px, py = float(x) + PRESS_DX, float(y)
    _travel(robot, [px, py, PRESS_HOVER_Z, yaw], 1.0, obstacle, step=0.015)
    _hold(robot, -1.0, 8)
    last_z = float(robot.now().tcp[2])
    z = last_z
    stall = 0
    for _ in range(90):
        z = max(PRESS_Z, z - 0.008)
        f = robot.step(px, py, z, math.pi, 0.0, yaw, -1.0)
        tz = float(f.tcp[2])
        if tz < 0.035 and abs(tz - last_z) < 0.0015:
            stall += 1
        else:
            stall = 0
        last_z = tz
        if stall >= 3 or tz < 0.026:
            break
    _hold(robot, -1.0, 4)
    bottom = float(robot.now().tcp[2])
    _move(robot, [px, py, PRESS_HOVER_Z, yaw], -1.0, step=0.012, settle=10)
    _hold(robot, 1.0, 6)
    return {"pressed": True, "bottom_z": bottom}


def act_pick_container(robot, x, y, put_back=False, obstacle=None):
    """Lift the container covering world point (x,y): hover, refine centre/yaw in the
    top-down wrist view, descend, grasp, lift to 0.20 m. put_back=True lowers it again
    and releases (used before a further pick)."""
    guess = [float(x), float(y)]
    f = robot.now()
    _travel(robot, [guess[0] + GRASP_DX, guess[1], HOVER_Z, float(f.tcp[5])], 1.0, obstacle, step=0.014)
    xy, yaw, src, npts = guess, 0.0, "cube_only", 0
    for it in range(3):
        w = _bin_wrist(robot.now(), xy)
        if w is None or np.linalg.norm(np.array(w[0]) - np.array(guess)) > 0.03:
            break
        moved = float(np.linalg.norm(np.array(w[0]) - np.array(xy)))
        xy, yaw, npts = w[0], w[1], w[2]
        src = "wrist"
        _move(robot, [xy[0] + GRASP_DX, xy[1], HOVER_Z, yaw], 1.0, settle=15)
        if moved < 0.002 and it > 0:
            break
    if src == "wrist":
        w = _bin_wrist(robot.now(), xy)
        if w is not None and np.linalg.norm(np.array(w[0]) - np.array(guess)) <= 0.03:
            xy, yaw, npts = w[0], w[1], w[2]
    else:
        w = _bin_front(robot.now(), guess)
        if w is not None and np.linalg.norm(np.array(w[0]) - np.array(guess)) <= 0.03:
            xy, yaw, npts = w[0], w[1], w[2]
            src = "front"
            _move(robot, [xy[0] + GRASP_DX, xy[1], HOVER_Z, yaw], 1.0, settle=15)
    gx, gy = xy[0] + GRASP_DX, xy[1]
    _move(robot, [gx, gy, GRASP_Z + 0.03, yaw], 1.0, step=0.01, settle=10)
    _move(robot, [gx, gy, GRASP_Z, yaw], 1.0, step=0.005, settle=20)
    f = _hold(robot, -1.0, 10)
    width = float(np.sum(f.fingers))
    held = width > 0.01
    _move(robot, [gx, gy, HOVER_Z, yaw], -1.0, step=0.01, settle=10)
    f = robot.now()
    width2 = float(np.sum(f.fingers))
    held = held and width2 > 0.01
    if put_back and held:
        _move(robot, [gx, gy, GRASP_Z + 0.008, yaw], -1.0, step=0.01, settle=10)
        _hold(robot, 1.0, 10)
        _move(robot, [gx, gy, HOVER_Z, yaw], 1.0, step=0.012, settle=5)
    elif not held:
        _hold(robot, 1.0, 8)
        _move(robot, [gx, gy, HOVER_Z, yaw], 1.0, step=0.012, settle=5)
    return {"held": bool(held), "finger_width": width2, "xy": xy,
            "yaw": yaw, "source": src, "npts": npts}


def act_observe(robot):
    """Hold the current pose for a few steps, keeping the gripper closed if it holds something."""
    f = robot.now()
    w = float(np.sum(f.fingers))
    holding = 0.01 < w < 0.07
    _hold(robot, -1.0 if holding else 1.0, 5)
    return {"observed": True, "holding": bool(holding)}


def act_go_watch(robot, x, y, z):
    """Return to the high watching pose (x,y,z) with the gripper open, then hold 10 steps."""
    _move(robot, [float(x), float(y), float(z), 0.0], 1.0, step=0.015, settle=15)
    _hold(robot, 1.0, 10)
    return {"watching_from": [float(x), float(y), float(z)]}


# ----------------------------------------------------------------------------- decision

FIELDS = ("stage", "goal_items", "tracks", "button", "obstacle", "home", "frames_seen",
          "vis_history", "covers", "last_visible", "press_frame", "rewatched", "plan",
          "next_index", "retries", "decisions", "notes")


def _visible_count(sightings):
    """Number of distinct cube blobs in one frame (wrist preferred, else front)."""
    w = [s for s in sightings if s[3] == "wrist"]
    use = w if w else sightings
    return len(use)


def _build_plan(items, tracks, start_xy):
    """List of [x, y, put_back, colour] in goal order."""
    used = set()
    plan = []
    for col, mode in items:
        cands = [(i, t) for i, t in enumerate(tracks) if t[0] == col and i not in used]
        if not cands:
            continue
        nmax = max(_track_n(t) for _, t in cands)
        good = [(i, t) for i, t in cands if _track_n(t) >= max(2, 0.2 * nmax)]
        if not good:
            good = cands
        if mode == "one":
            good.sort(key=lambda a: -_track_n(a[1]))
            sel = [good[0]]
        else:
            sel = []
            cur = list(start_xy if not plan else plan[-1][:2])
            rem = list(good)
            while rem:
                rem.sort(key=lambda a: math.hypot(_track_xy(a[1])[0] - cur[0], _track_xy(a[1])[1] - cur[1]))
                sel.append(rem.pop(0))
                cur = _track_xy(sel[-1][1])
        for i, t in sel:
            used.add(i)
            p = _track_xy(t)
            plan.append([float(p[0]), float(p[1]), 1, col])
    if plan:
        plan[-1][2] = 0
    return plan


def _observe_frames(mem, frames):
    """Update cube tracks and the per-frame visible-blob history from frames."""
    tracks = mem["tracks"]
    hist = list(mem["vis_history"])
    btn = mem["button"]
    for fr in frames:
        n = int(mem["frames_seen"])
        s = _detect_cubes(fr)
        if btn is not None:
            s = [a for a in s if math.hypot(a[1][0] - btn[0], a[1][1] - btn[1]) > 0.045]
        tracks = _update_tracks(tracks, s, n)
        hist.append(_visible_count(s))
        mem["frames_seen"] = n + 1
    mem["tracks"] = _merge_tracks(tracks)
    mem["vis_history"] = hist[-(WATCH_CAP + 400):]
    return mem


def _reveal_state(hist):
    """(covers, last_visible_index, visible_now) from the visible-blob history.
    'Visible' means more blobs than the minimum ever seen (permanent distractors)."""
    base = min(hist) if hist else 0
    covers = 0
    last_vis = -1
    state = False
    for i, c in enumerate(hist):
        v = c > base
        if v:
            last_vis = i
        if state and not v:
            covers += 1
        state = v
    return covers, last_vis, state


def perceive_decide(obs, goal, memory, last):
    """Stages: watch (hold the high start pose, record cube sightings until the reveal is
    over) -> press (button) -> [re-watch from high if cubes were still being revealed]
    -> pick (each planned container; put back all but the last; retry a missed grasp up
    to twice) -> done (observe, keeping any held container)."""
    mem = {k: (memory or {}).get(k) for k in FIELDS}
    if mem["goal_items"] is None:
        mem["goal_items"] = _parse_goal(goal)
    for k, v in (("tracks", []), ("frames_seen", 0), ("vis_history", []), ("covers", 0),
                 ("last_visible", -1), ("press_frame", -1), ("rewatched", False),
                 ("next_index", 0), ("retries", 0), ("decisions", 0), ("notes", ""),
                 ("stage", "watch")):
        if mem[k] is None:
            mem[k] = v
    mem["decisions"] = int(mem["decisions"]) + 1
    frames = list(obs.frames)
    cur = obs.current
    if mem["home"] is None:
        t0 = frames[-1].tcp
        mem["home"] = [float(t0[0]), float(t0[1]), max(0.35, float(t0[2]))]

    if mem["stage"] in ("watch", "press"):
        if mem["button"] is None:
            b = _detect_button(frames[0]) or _detect_button(cur)
            if b is not None:
                mem["button"] = b
        if mem["obstacle"] is None:
            ob = _detect_obstacle(frames[0])
            mem["obstacle"] = ob if ob is not None else []
        mem = _observe_frames(mem, frames)
        covers, last_vis, state = _reveal_state(mem["vis_history"])
        mem["covers"] = covers
        mem["last_visible"] = last_vis

    if mem["stage"] == "watch":
        nf = int(mem["frames_seen"])
        quiet = nf - 1 - int(mem["last_visible"])
        done = False
        if mem["covers"] >= 1 and quiet >= QUIET_FRAMES:
            done = True
        if nf >= WATCH_CAP:
            done = True
        if nf >= 150 and len(mem["tracks"]) == 0:
            done = True
        if int(mem["decisions"]) >= 24:
            done = True
        if not done:
            return {"memory": mem, "act": {"tool": "act_watch", "args": {"steps": WATCH_CHUNK}}}
        mem["stage"] = "press"
        mem["press_frame"] = nf
        mem["notes"] = "watched %d frames, %d tracks, %d covers" % (nf, len(mem["tracks"]), mem["covers"])
        if mem["rewatched"]:
            # the button was already pressed; go straight to picking
            last = '{"pressed": true}'
        else:
            bx, by = mem["button"] if mem["button"] is not None else DEFAULT_BUTTON
            return {"memory": mem, "act": {"tool": "act_press_button",
                                           "args": {"x": float(bx), "y": float(by),
                                                    "obstacle": mem["obstacle"] or None}}}

    if mem["stage"] == "press":
        nf = int(mem["frames_seen"])
        new_tracks = [t for t in mem["tracks"] if int(t[7]) >= int(mem["press_frame"])]
        recent = int(mem["last_visible"]) >= int(mem["press_frame"])
        if (new_tracks or recent) and not mem["rewatched"] and int(mem["decisions"]) < 24:
            # cubes still being revealed after the press: watch again from the high pose
            mem["rewatched"] = True
            mem["stage"] = "watch"
            mem["notes"] = (mem["notes"] or "") + "; reveal continued after press, re-watching"
            h = mem["home"]
            return {"memory": mem, "act": {"tool": "act_go_watch",
                                           "args": {"x": h[0], "y": h[1], "z": h[2]}}}
        mem["stage"] = "pick"
        tcp = cur.tcp
        mem["plan"] = _build_plan(mem["goal_items"], mem["tracks"], [float(tcp[0]), float(tcp[1])])
        mem["next_index"] = 0
        mem["retries"] = 0
        mem["notes"] = (mem["notes"] or "") + "; plan " + str(
            [[round(p[0], 3), round(p[1], 3), p[2], p[3]] for p in mem["plan"]])
        if not mem["plan"]:
            mem["notes"] = mem["notes"] + "; no goal cube seen"
    elif mem["stage"] == "pick":
        i = int(mem["next_index"])
        lt = str(last) if last is not None else ""
        if "held" in lt:
            if ('"held": true' in lt) or ("'held': True" in lt):
                i += 1
                mem["retries"] = 0
            else:
                mem["retries"] = int(mem["retries"]) + 1
                if mem["retries"] > 2:
                    i += 1
                    mem["retries"] = 0
        elif lt.startswith("the tool failed") or lt.startswith("error"):
            mem["retries"] = int(mem["retries"]) + 1
            if mem["retries"] > 2:
                i += 1
                mem["retries"] = 0
        mem["next_index"] = i
    plan = mem["plan"] or []
    i = int(mem["next_index"])
    if mem["stage"] != "pick" or i >= len(plan):
        mem["stage"] = "done"
        return {"memory": mem, "act": {"tool": "act_observe", "args": {}}}
    p = plan[i]
    put_back = bool(p[2]) and i < len(plan) - 1
    return {"memory": mem, "act": {"tool": "act_pick_container",
                                   "args": {"x": float(p[0]), "y": float(p[1]),
                                            "put_back": put_back,
                                            "obstacle": mem["obstacle"] or None}}}
