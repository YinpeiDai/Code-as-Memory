"""VideoRepick (RoboMME-Plus): find the object grasped in the task video, follow it through the shuffle of identical
objects, pick it up and put it down N times, then press the button.

Perception is colour-free (depth height bands fused from the front and wrist RGB-D cameras, see vision.py), because
Plus varies object shape/colour, lighting, table texture and adds tall occluders."""

GRASP_DX = -0.007      # expert grasp TCP sits ~7.5 mm -x of the wrist-camera object-top centroid (6/6 demo grasps)
GRASP_Z = 0.027        # expert grasp TCP height (measured 0.026-0.031)
PLACE_Z = 0.032        # release height: object bottom ~at the table, no pressing
HOVER_Z = 0.20         # expert transit / lift height
MID_Z = 0.12           # second refinement height
BUTTON_DX = -0.0045    # expert press TCP sits ~4.5 mm -x of the measured button footprint centre (3/3)
PRESS_Z = 0.007        # expert press target height
STEP_XY = 0.008        # max translation per control step
STEP_YAW = 0.06
ROLL = math.pi
HELD_MIN = 0.003       # finger width (m) above which the gripper holds something (expert holds 0.008-0.017)
NUMBERS = {"once": 1, "one": 1, "two": 2, "twice": 2, "three": 3, "thrice": 3, "four": 4, "five": 5, "six": 6,
           "seven": 7, "eight": 8, "nine": 9, "ten": 10}
FIELDS = ("stage", "target", "others", "button", "count", "done", "attempts", "yaw", "notes")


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


def _bool_after(txt, key):
    if '"' + key + '": true' in txt:
        return True
    if '"' + key + '": false' in txt:
        return False
    return None


def _parse_last(last):
    """The prior act outcome as a dict (dict passthrough, or the JSON text the harness returns); None if unusable."""
    if isinstance(last, dict):
        return last
    if not isinstance(last, str) or not last.startswith("{"):
        return None
    out = {}
    for key in ("grasped", "lifted", "pressed"):
        b = _bool_after(last, key)
        if b is not None:
            out[key] = b
    for key in ("x", "y", "yaw", "fingers"):
        out[key] = _num_after(last, key)
    return out


def _scene_blobs(frame):
    """Object blobs (x, y, w) in the current frame from both cameras, button footprint counted by tops only."""
    ex = _static_exclusion(frame)
    bres = _find_button(frame, ex, True)
    bm = bres[1] if bres is not None else None
    g = _object_grid(frame, exclude=ex, top_only=bm)
    return _blobs(g, 1.5), (bres[0] if bres is not None else None)


def perceive_decide(obs, goal, memory, last):
    """VideoRepick state machine.

    First call: parse the repeat count, locate the button, find the object grasped in the task video (TCP/finger
    proprioception), follow it through the shuffle by joint mean-shift tracking of all objects (depth-only), snap to
    the current scene and remember the other objects. Then act_repick (one verified pick-and-put-down per call, the
    target's post-release position is re-measured) until the count is met, then act_press_button."""
    mem = {}
    for k in FIELDS:
        mem[k] = memory.get(k) if isinstance(memory, dict) else None
    frames = list(obs.frames)
    cur = obs.current
    if mem["stage"] is None:
        mem["count"] = int(_parse_count(goal))
        notes = []
        blobs, button = _scene_blobs(cur)
        if button is None:
            for f in frames[:1]:
                bb = _find_button(f, _static_exclusion(f))
                if bb is not None:
                    button = bb
        bmask = None
        if frames:
            bres = _find_button(frames[0], _static_exclusion(frames[0]), True)
            if bres is not None:
                bmask = bres[1]
        tr = _video_target(frames, button, 1, bmask)
        notes.append(tr.get("note", ""))
        tgt = tr.get("xy") if tr.get("found") else None
        pts = [[b["x"], b["y"]] for b in blobs]
        if tgt is not None and pts:
            d = [math.hypot(p[0] - tgt[0], p[1] - tgt[1]) for p in pts]
            i = int(np.argmin(d))
            if d[i] < 0.05:
                tgt = pts[i]
            else:
                notes.append("target %.3f m from nearest blob" % d[i])
        if tgt is None:
            if pts:
                tgt = pts[0]
                notes.append("no video target; guessed first object")
            else:
                tgt = [0.0, 0.0]
                notes.append("no objects seen")
        others = [p for p in pts if math.hypot(p[0] - tgt[0], p[1] - tgt[1]) > 0.02]
        # tracked positions separate objects that touch (one blob) at the end of the video
        k = tr.get("k")
        for q, p in enumerate(tr.get("tracks") or []):
            if q == k or math.hypot(p[0] - tgt[0], p[1] - tgt[1]) < 0.03:
                continue
            if all(math.hypot(p[0] - o[0], p[1] - o[1]) > 0.02 for o in others):
                others.append(p)
        mem["target"] = [float(tgt[0]), float(tgt[1])]
        mem["others"] = [[float(p[0]), float(p[1])] for p in others]
        mem["button"] = None if button is None else [float(button[0]), float(button[1])]
        mem["done"] = 0
        mem["attempts"] = 0
        mem["yaw"] = float(_tcp(cur)[5]) if _tcp(cur) is not None else 0.0
        mem["stage"] = "repick"
        mem["notes"] = "; ".join(n for n in notes if n) + "; objects %d" % len(pts)
    else:
        res = _parse_last(last)
        if mem["stage"] == "repick":
            mem["attempts"] = int(mem["attempts"] or 0) + 1
            if res is not None:
                if res.get("lifted"):
                    mem["done"] = int(mem["done"] or 0) + 1
                if res.get("x") is not None and res.get("y") is not None:
                    mem["target"] = [float(res["x"]), float(res["y"])]
                if res.get("yaw") is not None:
                    mem["yaw"] = float(res["yaw"])
            else:
                mem["notes"] = (str(mem["notes"] or "") + "; repick result unusable")[-600:]
            if int(mem["done"] or 0) >= int(mem["count"] or 1) or int(mem["attempts"]) >= int(mem["count"] or 1) + 3:
                mem["stage"] = "press"
                mem["attempts"] = 0
                if mem["button"] is None:
                    bb = _find_button(cur, _static_exclusion(cur))
                    mem["button"] = None if bb is None else [float(bb[0]), float(bb[1])]
        elif mem["stage"] == "press":
            mem["attempts"] = int(mem["attempts"] or 0) + 1
            if res is not None and res.get("x") is not None and res.get("y") is not None:
                mem["button"] = [float(res["x"]), float(res["y"])]
    if mem["stage"] == "repick":
        act = {"tool": "act_repick", "args": {"x": float(mem["target"][0]), "y": float(mem["target"][1]),
                                              "yaw": float(mem["yaw"] if mem["yaw"] is not None else 0.0),
                                              "others": mem["others"] or [], "button": mem["button"]}}
    else:
        b = mem["button"] or [-0.2, 0.0]
        act = {"tool": "act_press_button", "args": {"x": float(b[0]), "y": float(b[1])}}
    return {"memory": mem, "act": act}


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
    """Equivalent gripper yaw (mod pi) closest to the current TCP yaw, kept in [-pi, pi]."""
    best = None
    for k in (-2, -1, 0, 1, 2):
        c = yaw + k * math.pi
        if abs(c) <= math.pi + 1e-6 and (best is None or abs(_wrap(c - current)) < abs(_wrap(best - current))):
            best = c
    return float(yaw if best is None else best)


def _relocate(robot, rel_xy, others, button=None):
    """After a release: the target is the blob nearest the release point that is not one of the other objects
    (nor the button)."""
    f = robot.now()
    blobs, _ = _scene_blobs(f)
    cand = []
    for b in blobs:
        if button is not None and math.hypot(b["x"] - button[0], b["y"] - button[1]) < 0.045:
            continue
        if all(math.hypot(b["x"] - o[0], b["y"] - o[1]) > 0.03 for o in others):
            cand.append(b)
    if not cand:
        return None, 0
    d = [math.hypot(b["x"] - rel_xy[0], b["y"] - rel_xy[1]) for b in cand]
    i = int(np.argmin(d))
    if d[i] > 0.25:
        return None, len(cand)
    return [cand[i]["x"], cand[i]["y"]], len(cand)


def act_repick(robot, x, y, yaw=0.0, others=None, button=None):
    """Pick the object near world (x, y) (object centre estimate, metres) and put it back down at the same place.

    Refines position and grasp yaw (narrowest top width) with the wrist RGB-D at 20 cm and 12 cm, grasps, verifies
    the fingers hold something, lifts to 20 cm, puts it down, opens and re-measures where the object came to rest
    (the release can push it), ignoring the positions in `others` (the other objects) and `button` ([x, y] or null).
    Returns {"grasped", "lifted", "x", "y", "yaw", "fingers", "moved"}."""
    others = [list(o)[:2] for o in (others or []) if o is not None and len(o) >= 2]
    button = list(button)[:2] if button is not None and len(button) >= 2 else None
    f = robot.now()
    cx, cy = float(x), float(y)
    yaw_c = _choose_yaw(float(yaw), float(f.tcp[5]))
    f, _ = _move(robot, cx + GRASP_DX, cy, HOVER_Z, yaw_c, 1.0, tol=0.006)
    for hz in (HOVER_Z, MID_Z):
        c, npts = _refine(f, [cx, cy])
        if c is not None and math.hypot(c[0] - cx, c[1] - cy) < 0.04:
            cx, cy = c
            P = _local_points(f, [cx, cy], 0.03)
            a, w = _grasp_yaw(P, float(f.tcp[5]))
            if w is not None:
                yaw_c = _choose_yaw(a, float(f.tcp[5]))
        if hz == HOVER_Z:
            f, _ = _move(robot, cx + GRASP_DX, cy, MID_Z, yaw_c, 1.0, tol=0.005)
    gx, gy = cx + GRASP_DX, cy
    f, _ = _move(robot, gx, gy, 0.06, yaw_c, 1.0, tol=0.004)
    f, _ = _move(robot, gx, gy, GRASP_Z, yaw_c, 1.0, tol=0.003, settle=25)
    f = _grip(robot, -1.0, 12)
    fw = _fingers(f)
    if fw is not None and fw < HELD_MIN:
        # closed on nothing: reopen, back off and re-measure the object (not counted as a repetition)
        f = _grip(robot, 1.0, 10)
        f, _ = _move(robot, gx, gy, HOVER_Z, yaw_c, 1.0, tol=0.01, settle=10)
        c, _ = _refine(f, [cx, cy], radius=0.05)
        if c is not None:
            cx, cy = c
        return {"grasped": False, "lifted": False, "x": cx, "y": cy, "yaw": yaw_c, "fingers": fw, "moved": False}
    f, _ = _move(robot, gx, gy, HOVER_Z, yaw_c, -1.0, tol=0.01, settle=10)
    fw2 = _fingers(f)
    lifted = fw2 is None or fw2 > HELD_MIN
    # put it back down where it was
    f, _ = _move(robot, gx, gy, 0.06, yaw_c, -1.0, tol=0.006, settle=5)
    f, _ = _move(robot, gx, gy, PLACE_Z, yaw_c, -1.0, tol=0.003, settle=20)
    f = _grip(robot, 1.0, 12)
    for _ in range(8):
        f = robot.step(float(gx), float(gy), float(PLACE_Z), ROLL, 0.0, float(yaw_c), 1.0)
    f, _ = _move(robot, gx, gy, HOVER_Z, yaw_c, 1.0, tol=0.01, settle=10)
    for _ in range(5):
        f = robot.step(float(gx), float(gy), float(HOVER_Z), ROLL, 0.0, float(yaw_c), 1.0)
    nx, ny = cx, cy
    moved = False
    loc, ncand = _relocate(robot, [cx, cy], others, button)
    if loc is not None:
        if math.hypot(loc[0] - cx, loc[1] - cy) > 0.015:
            moved = True
        nx, ny = loc
    c, _ = _refine(robot.now(), [nx, ny], radius=0.04)
    if c is not None and math.hypot(c[0] - nx, c[1] - ny) < 0.04:
        nx, ny = c
    return {"grasped": True, "lifted": bool(lifted), "x": nx, "y": ny, "yaw": yaw_c, "fingers": fw2, "moved": moved}


def act_press_button(robot, x, y):
    """Close the gripper, move above the button at world (x, y) (footprint centre), refine it with the wrist
    camera, press down onto it and lift. Returns {"pressed_to_z", "x", "y"}."""
    bx, by = float(x), float(y)
    f, _ = _move(robot, bx + BUTTON_DX, by, 0.15, 0.0, -1.0, tol=0.006)
    bb = _find_button(f, _static_exclusion(f))
    if bb is not None and math.hypot(bb[0] - bx, bb[1] - by) < 0.03:
        bx, by = bb
        f, _ = _move(robot, bx + BUTTON_DX, by, 0.15, 0.0, -1.0, tol=0.006)
    f, _ = _move(robot, bx + BUTTON_DX, by, 0.05, 0.0, -1.0, tol=0.006)
    zs = []
    for k in range(60):
        f = robot.step(bx + BUTTON_DX, by, PRESS_Z, ROLL, 0.0, 0.0, -1.0)
        zs.append(float(f.tcp[2]))
        if len(zs) > 8 and abs(zs[-1] - zs[-8]) < 0.0007:
            break
    zmin = min(zs)
    f, _ = _move(robot, bx + BUTTON_DX, by, 0.15, 0.0, -1.0, tol=0.01, settle=5)
    for _ in range(10):
        f = robot.step(bx + BUTTON_DX, by, 0.15, ROLL, 0.0, 0.0, -1.0)
    return {"pressed_to_z": zmin, "x": bx, "y": by}
