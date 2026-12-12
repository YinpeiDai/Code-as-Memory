"""VideoRepick (RoboMME-Plus) policy: follow the object picked in the task video through the shuffle,
pick it up and put it down N times, then press the button."""

HOVER_Z = 0.15          # transit / observation height
GRASP_Z = 0.022         # expert grasp TCP heights 0.019-0.032 for 4 cm tall objects
PLACE_Z = 0.03          # release height when putting the object down
BUTTON_DX = -0.007      # expert press point sits ~7 mm -x of the button-housing top-face centre (3/3 demos)
STEP_XY = 0.008
STEP_YAW = 0.06
ROLL = math.pi
NUMBERS = {"once": 1, "one": 1, "two": 2, "twice": 2, "three": 3, "thrice": 3, "four": 4, "five": 5, "six": 6}
FIELDS = ("stage", "target", "button", "count", "done", "attempts", "yaw", "band", "topz", "notes")
DEFAULT_TOP = 0.041


def _parse_count(goal):
    g = (goal or "").lower().replace(",", " ").replace(".", " ")
    words = g.split()
    for i, w in enumerate(words):
        if w in ("times", "time") and i > 0:
            p = words[i - 1]
            if p.isdigit():
                return int(p)
            if p in NUMBERS:
                return NUMBERS[p]
    for w in words:
        if w in ("twice", "thrice", "once"):
            return NUMBERS[w]
    return 1


def _fingers(frame):
    f = getattr(frame, "fingers", None)
    if f is None:
        return None
    return float(np.mean(np.asarray(f, float)))


def _step_of(f, default):
    s = getattr(f, "step", None)
    if isinstance(s, (int, float)):
        return int(s)
    return default


def _track_video(frames):
    """Find the object grasped and released in the task video (TCP/finger proprioception), then follow every
    object through the shuffle with RGB-D top-face k-means tracking. Returns dict(found, xy, note, n)."""
    demo = [f for f in frames if getattr(f, "phase", "") == "demo"]
    if len(demo) < 5:
        demo = list(frames)
    g = None
    rel = None
    for i, f in enumerate(demo):
        fw = _fingers(f)
        tcp = getattr(f, "tcp", None)
        if fw is None or tcp is None:
            continue
        if g is None and fw < 0.03 and float(tcp[2]) < 0.07:
            g = i
        if g is not None and i > g and fw > 0.035:
            rel = i
            break
    if g is None or rel is None:
        return {"found": False, "note": "no grasp/release in video (%d frames)" % len(demo)}
    rxy = [float(demo[rel].tcp[0]), float(demo[rel].tcp[1])]
    start = None
    for i in range(rel, len(demo)):
        if float(demo[i].tcp[2]) > 0.15:
            start = i
            break
    if start is None:
        start = len(demo) - 1
    # height of the released object (object tops are 4.0-4.2 cm in all demos); adapt the band if it differs
    band = None
    topz = DEFAULT_TOP
    allp = _top_points(demo[start], ("front", "wrist"), 0.008, 0.2, tcp_excl=False)
    if len(allp):
        near = allp[np.hypot(allp[:, 0] - rxy[0], allp[:, 1] - rxy[1]) < 0.025]
        if len(near) >= 10:
            h = float(np.percentile(near[:, 2], 90))
            if abs(h - DEFAULT_TOP) > 0.006 and h > 0.012:
                topz = h
                bxy = _detect_button(demo[start]) if h < 0.04 else None
                band = [max(0.008, h - 0.006), h + 0.015,
                        None if bxy is None else bxy[0], None if bxy is None else bxy[1]]
    cl = _cluster(_scene_points(demo[start], band=band))
    if not cl:
        return {"found": False, "note": "no objects after release"}
    dist = [math.hypot(c[0] - rxy[0], c[1] - rxy[1]) for c in cl]
    k = int(np.argmin(dist))
    tracks = [[c[0], c[1], 0.0, 0.0, 0] for c in cl]
    last = _step_of(demo[start], start)
    gaps = []
    maxmiss = 0
    for j in range(start + 1, len(demo)):
        f = demo[j]
        s = _step_of(f, j)
        gap = max(1, s - last)
        last = s
        gaps.append(gap)
        tracks = _track_step(tracks, _scene_points(f, band=band), gap=gap)
        maxmiss = max(maxmiss, tracks[k][4])
    note = "video %d frames, grasp@%d release@%d init@%d, %d objects, target init d=%.3f, max gap %d, target max miss %d" % (
        len(demo), g, rel, start, len(cl), dist[k], max(gaps) if gaps else 0, maxmiss)
    if band is not None:
        note += ", adapted height band %.3f-%.3f (top %.3f)" % (band[0], band[1], topz)
    return {"found": True, "xy": [tracks[k][0], tracks[k][1]], "note": note, "n": len(cl),
            "release_xy": rxy, "band": band, "topz": topz}


def _nearest(cl, xy, maxd):
    if not cl:
        return None
    d = [math.hypot(c[0] - xy[0], c[1] - xy[1]) for c in cl]
    i = int(np.argmin(d))
    if d[i] > maxd:
        return None
    return cl[i]


def _num_after(txt, key):
    i = txt.find('"' + key + '":')
    if i < 0:
        return None
    j = i + len(key) + 3
    k = j
    while k < len(txt) and txt[k] in " -+.0123456789eE":
        k += 1
    t = txt[j:k].strip()
    if not t:
        return None
    try:
        return float(t)
    except ValueError:
        return None


def _parse_last(last):
    if isinstance(last, dict):
        return last
    if not isinstance(last, str):
        return None
    out = {}
    if '"grasped": true' in last:
        out["grasped"] = True
    elif '"grasped": false' in last:
        out["grasped"] = False
    if '"placed": true' in last:
        out["placed"] = True
    for key in ("x", "y", "yaw"):
        out[key] = _num_after(last, key)
    return out


def perceive_decide(obs, goal, memory, last):
    """VideoRepick state machine.

    First call: parse the repetition count from the goal, find the object grasped in the task video (from TCP and
    finger proprioception), follow all objects through the video's shuffle with fused front+wrist RGB-D top-face
    tracking, snap the target to the current scene, and locate the button. Then act_repick (one pick-up and
    put-down per call, retried if the grasp misses) until the count is met, then act_press_button."""
    mem = {k: memory.get(k) for k in FIELDS}
    cur = obs.current
    repress = mem["stage"] == "press"
    if mem["stage"] is None:
        mem["count"] = _parse_count(goal)
        tr = _track_video(list(obs.frames))
        notes = [tr.get("note", "")]
        mem["band"] = tr.get("band")
        mem["topz"] = float(tr.get("topz") or DEFAULT_TOP)
        cl = _detect_objects(cur, band=mem["band"])
        tgt = None
        if tr.get("found"):
            tgt = tr["xy"]
            loc, _ = _locate(cur, tgt, 0.03, mem["band"])
            if loc is not None:
                tgt = loc
            else:
                c = _nearest(cl, tgt, 0.04)
                if c is not None:
                    tgt = [c[0], c[1]]
                notes.append("target not localised competitively")
        if tgt is None:
            if cl:
                tgt = [cl[0][0], cl[0][1]]
                notes.append("no video target; guessed first object")
            else:
                tgt = [0.0, 0.0]
                notes.append("no objects seen")
        mem["target"] = [float(tgt[0]), float(tgt[1])]
        mem["button"] = _detect_button(cur)
        mem["done"] = 0
        mem["attempts"] = 0
        mem["yaw"] = 0.0
        mem["stage"] = "repick"
        notes.append("%d objects now" % len(cl))
        mem["notes"] = "; ".join(n for n in notes if n)
    else:
        res = _parse_last(last)
        if mem["stage"] == "repick" and res is not None and "grasped" in res:
            mem["attempts"] = int(mem["attempts"] or 0) + 1
            if res["grasped"]:
                mem["done"] = int(mem["done"] or 0) + 1
            if res.get("x") is not None and res.get("y") is not None:
                if math.hypot(res["x"] - mem["target"][0], res["y"] - mem["target"][1]) < 0.05:
                    mem["target"] = [float(res["x"]), float(res["y"])]
            if res.get("yaw") is not None:
                mem["yaw"] = float(res["yaw"])
        if mem["stage"] == "repick" and (int(mem["done"] or 0) >= int(mem["count"] or 1)
                                         or int(mem["attempts"] or 0) >= int(mem["count"] or 1) + 3):
            mem["stage"] = "press"
            if mem["button"] is None:
                mem["button"] = _detect_button(cur)
    if mem["stage"] == "repick":
        act = {"tool": "act_repick", "args": {"x": mem["target"][0], "y": mem["target"][1],
                                              "top_z": float(mem["topz"] or DEFAULT_TOP), "band": mem["band"]}}
    else:
        b = mem["button"] or [-0.2, 0.0]
        act = {"tool": "act_press_button", "args": {"x": b[0] + BUTTON_DX, "y": b[1], "refine": bool(repress)}}
    return {"memory": mem, "act": act}


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _move(robot, x, y, z, yaw, grip, tol=0.004, settle=40, max_steps=300):
    """Gradual straight-line motion to an absolute TCP target with TCP feedback."""
    f = robot.now()
    cur = np.array(f.tcp[:3], float)
    cyaw = float(f.tcp[5])
    goal = np.array([x, y, z], float)
    cmd = cur.copy()
    cmd_yaw = cyaw
    n = 0
    while n < max_steps:
        dvec = goal - cmd
        dist = float(np.linalg.norm(dvec))
        if dist > STEP_XY:
            cmd = cmd + dvec * (STEP_XY / dist)
        else:
            cmd = goal.copy()
        dy = _wrap(yaw - cmd_yaw)
        cmd_yaw = cmd_yaw + max(-STEP_YAW, min(STEP_YAW, dy))
        f = robot.step(float(cmd[0]), float(cmd[1]), float(cmd[2]), ROLL, 0.0, float(cmd_yaw), grip)
        n += 1
        if dist <= STEP_XY and abs(_wrap(yaw - cmd_yaw)) < 1e-6:
            break
    for _ in range(settle):
        err = float(np.linalg.norm(np.array(f.tcp[:3], float) - goal))
        if err < tol:
            break
        f = robot.step(float(goal[0]), float(goal[1]), float(goal[2]), ROLL, 0.0, float(yaw), grip)
        n += 1
    return f, n


def _grip(robot, grip, steps=12):
    f = robot.now()
    t = f.tcp
    for _ in range(steps):
        f = robot.step(float(t[0]), float(t[1]), float(t[2]), ROLL, 0.0, float(t[5]), grip)
    return f


def _choose_yaw(yaw, current):
    """Equivalent gripper yaw (mod pi) closest to the current TCP yaw, kept in [-pi/2, pi/2]."""
    best = None
    for k in (-2, -1, 0, 1, 2):
        c = yaw + k * math.pi
        if abs(c) <= math.pi / 2 + 1e-6 and (best is None or abs(c - current) < abs(best - current)):
            best = c
    return yaw if best is None else best


def _locate(frame, xy, radius=0.03, band=None):
    """Refine an object top-face centre near xy (fused cameras), competing with the other detected objects so a
    touching neighbour does not bias it. Returns (xy, top points) or (None, None)."""
    p = _scene_points(frame, band=band)
    if len(p) < 6:
        return None, None
    cl = _cluster(p)
    seeds = [[c[0], c[1], 0.0, 0.0, 0] for c in cl if math.hypot(c[0] - xy[0], c[1] - xy[1]) > 0.012]
    seeds.append([float(xy[0]), float(xy[1]), 0.0, 0.0, 0])
    k = len(seeds) - 1
    for _ in range(3):
        seeds = _track_step(seeds, p, gap=1, radius=radius)
        for t in seeds:
            t[2] = 0.0
            t[3] = 0.0
    if seeds[k][4] > 0:
        return None, None
    c = seeds[k][:2]
    if math.hypot(c[0] - xy[0], c[1] - xy[1]) > radius + 0.01:
        return None, None
    others = np.array([t[:2] for j, t in enumerate(seeds) if j != k], float).reshape(-1, 2)
    d0 = np.hypot(p[:, 0] - c[0], p[:, 1] - c[1])
    m = d0 < 0.028
    if len(others):
        do = np.min(np.hypot(p[:, None, 0] - others[None, :, 0], p[:, None, 1] - others[None, :, 1]), 1)
        m &= d0 < do
    return [float(c[0]), float(c[1])], p[m]


def _grasp_yaw(frame, c, tpts, current):
    """Choose a gripper yaw whose finger paths avoid neighbouring objects/button points and whose closing
    width over the target is small. Fingers close along (sin yaw, -cos yaw)."""
    p = _top_points(frame, ("wrist", "front"), 0.008, OBJ_ZMAX, tcp_excl=False)
    q = p[:, :2] - np.array(c)[None, :] if len(p) else np.zeros((0, 2))
    r = np.hypot(q[:, 0], q[:, 1]) if len(q) else np.zeros(0)
    nb = q[(r > 0.026) & (r < 0.09)] if len(q) else q
    tq = tpts[:, :2] - np.array(c)[None, :] if tpts is not None and len(tpts) else np.zeros((0, 2))
    best = None
    for k in range(18):
        a = math.radians(10 * k) - math.pi / 2
        ax = (math.sin(a), -math.cos(a))
        bx = (math.cos(a), math.sin(a))
        if len(nb):
            s = nb[:, 0] * ax[0] + nb[:, 1] * ax[1]
            w = nb[:, 0] * bx[0] + nb[:, 1] * bx[1]
            hits = int(((np.abs(s) > 0.028) & (np.abs(s) < 0.065) & (np.abs(w) < 0.016)).sum())
        else:
            hits = 0
        if len(tq):
            st = tq[:, 0] * ax[0] + tq[:, 1] * ax[1]
            width = float(np.percentile(st, 97) - np.percentile(st, 3))
        else:
            width = 0.0
        cy = _choose_yaw(a, current)
        cost = hits * 1.0 + width * 20.0 + abs(cy - current) * 0.3
        if best is None or cost < best[0]:
            best = (cost, cy, hits, width)
    return best[1], best[2], best[3]


def act_repick(robot, x, y, top_z=0.041, band=None):
    """Pick up the object whose top-face centre is near world (x, y) (metres) and put it back down there.
    top_z: object top height (m); band: None or [zlo, zhi, bx, by] segmentation band for non-default heights.
    Re-localises the object from a hover pose with the cameras and picks a collision-free gripper yaw.
    Returns {"grasped": bool, "x", "y" (object position after put-down), "yaw", "fingers"}."""
    grasp_z = min(0.045, max(0.012, float(top_z) - 0.019))
    place_z = grasp_z + 0.008
    f = robot.now()
    cx, cy = float(x), float(y)
    yaw_c = float(f.tcp[5])
    f, _ = _move(robot, cx, cy, HOVER_Z, yaw_c, 1.0, tol=0.006, settle=20)
    loc, tp = _locate(f, [cx, cy], 0.035, band)
    if loc is not None:
        cx, cy = loc
        f, _ = _move(robot, cx, cy, HOVER_Z, yaw_c, 1.0, tol=0.005, settle=20)
        loc2, tp2 = _locate(f, [cx, cy], 0.03, band)
        if loc2 is not None:
            cx, cy = loc2
            tp = tp2
    yaw_g, hits, width = _grasp_yaw(f, [cx, cy], tp, float(f.tcp[5]))
    f, _ = _move(robot, cx, cy, HOVER_Z, yaw_g, 1.0, tol=0.005, settle=20)
    f, _ = _move(robot, cx, cy, grasp_z + 0.04, yaw_g, 1.0, tol=0.004, settle=20)
    f, _ = _move(robot, cx, cy, grasp_z, yaw_g, 1.0, tol=0.003, settle=30)
    f = _grip(robot, -1.0, 20)
    fw = _fingers(f)
    if fw is not None and fw < 0.002:
        f = _grip(robot, 1.0, 10)
        f, _ = _move(robot, cx, cy, HOVER_Z, yaw_g, 1.0, tol=0.01, settle=10)
        loc, _ = _locate(f, [cx, cy], 0.04, band)
        if loc is not None:
            cx, cy = loc
        return {"grasped": False, "x": cx, "y": cy, "yaw": yaw_g, "fingers": fw, "hits": hits, "width": width}
    f, _ = _move(robot, cx, cy, HOVER_Z, yaw_g, -1.0, tol=0.01, settle=10)
    fw2 = _fingers(f)
    grasped = fw2 is None or fw2 > 0.002
    f, _ = _move(robot, cx, cy, grasp_z + 0.04, yaw_g, -1.0, tol=0.006, settle=10)
    f, _ = _move(robot, cx, cy, place_z, yaw_g, -1.0, tol=0.004, settle=20)
    f = _grip(robot, 1.0, 15)
    f, _ = _move(robot, cx, cy, HOVER_Z, yaw_g, 1.0, tol=0.01, settle=10)
    loc, _ = _locate(f, [cx, cy], 0.04, band)
    nx, ny = (loc if loc is not None else (cx, cy))
    return {"grasped": bool(grasped), "x": nx, "y": ny, "yaw": yaw_g, "fingers": fw2, "fingers_closed": fw,
            "grasp_xy": [cx, cy], "hits": hits, "width": width}


def act_press_button(robot, x, y, refine=False):
    """Close the gripper, move above the button press point (x, y), press down onto it and lift.
    refine=True (a repeated press): re-detect the button from the hover pose first."""
    f = robot.now()
    bx, by = float(x), float(y)
    f, _ = _move(robot, bx, by, HOVER_Z, 0.0, -1.0, tol=0.006)
    if refine:
        b = _detect_button(f)
        if b is not None and math.hypot(b[0] + BUTTON_DX - bx, b[1] - by) < 0.03:
            bx, by = b[0] + BUTTON_DX, b[1]
            f, _ = _move(robot, bx, by, HOVER_Z, 0.0, -1.0, tol=0.006)
    f, _ = _move(robot, bx, by, 0.06, 0.0, -1.0, tol=0.005)
    zs = []
    zc = 0.06
    for k in range(80):
        zc = max(0.012, zc - 0.003)
        f = robot.step(bx, by, zc, ROLL, 0.0, 0.0, -1.0)
        zs.append(float(f.tcp[2]))
        if len(zs) > 10 and abs(zs[-1] - zs[-8]) < 0.0005 and zc <= 0.03:
            break
    zmin = min(zs)
    for _ in range(10):
        f = robot.step(bx, by, zc, ROLL, 0.0, 0.0, -1.0)
    f, _ = _move(robot, bx, by, HOVER_Z, 0.0, -1.0, tol=0.01, settle=5)
    return {"pressed_to_z": zmin, "x": bx, "y": by}
