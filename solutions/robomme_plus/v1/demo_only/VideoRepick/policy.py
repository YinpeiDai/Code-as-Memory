"""VideoRepick (RoboMME-Plus): find the object picked in the task video, follow it through the video shuffle with
fused front+wrist RGB-D geometry (objects are identical in colour/shape, so identity comes only from motion
continuity), then pick it up and put it down N times and finally press the button."""

GRASP_DX = -0.008      # expert TCP sits ~6-11 mm -x of the camera-measured object / button centre (3/3 demos)
OBJ_TOP = 0.040        # default object top-face height (all 3 demos: 0.040-0.041 m)
HOVER_Z = 0.20         # expert transit / lift height (0.19-0.22 m)
STEP = 0.009           # max commanded translation per control step
STEP_YAW = 0.06
ROLL = math.pi
R_TRACK = 0.025        # point-to-track gate radius
V_MAX = 0.009          # max per-frame object speed (measured 99th pct 0.006-0.007)
NUMBERS = {"once": 1, "one": 1, "two": 2, "twice": 2, "three": 3, "thrice": 3, "four": 4, "five": 5, "six": 6}


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _fingers(frame):
    f = getattr(frame, "fingers", None)
    if f is None:
        return None
    return float(np.mean(np.asarray(f, float)))


def _tcp(frame):
    return np.asarray(frame.tcp, float)


def _cloud(frame, cam, sub=1):
    """World points (N,3) of one camera's valid depth pixels inside the table workspace."""
    d = getattr(frame, cam + "_depth", None)
    if d is None:
        return np.zeros((0, 3))
    d = np.asarray(d)
    if d.ndim == 3:
        d = d[..., 0]
    K = np.asarray(getattr(frame, cam + "_K"), float)
    E = np.asarray(getattr(frame, cam + "_extrinsic"), float)
    if sub > 1:
        d = d[::sub, ::sub]
        K = K.copy()
        K[0, 0] = K[0, 0] / sub
        K[1, 1] = K[1, 1] / sub
        K[0, 2] = K[0, 2] / sub
        K[1, 2] = K[1, 2] / sub
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    z = d.astype(float).reshape(-1) / 1000.0
    x = (u.reshape(-1) - K[0, 2]) * z / K[0, 0]
    y = (v.reshape(-1) - K[1, 2]) * z / K[1, 1]
    pc = np.stack([x, y, z], -1)
    pw = (pc - E[:, 3]) @ E[:, :3]
    m = (z > 0) & (np.abs(pw[:, 0]) < 0.45) & (np.abs(pw[:, 1]) < 0.45) & (pw[:, 2] > -0.01)
    return pw[m]


def _no_gripper(P, frame, radius=0.07):
    """Drop points that may belong to the gripper (or an object held in it): near the TCP in xy and no more than
    3.5 cm below it."""
    if len(P) == 0:
        return P
    t = _tcp(frame)
    d = np.hypot(P[:, 0] - t[0], P[:, 1] - t[1])
    return P[(d >= radius) | (P[:, 2] < t[2] - 0.035)]


def _top_xy(frame, ztop, button=None, cams=("front", "wrist")):
    """XY of object top-face points (height band around ztop) from the given cameras."""
    out = []
    for cam in cams:
        P = _cloud(frame, cam)
        if len(P) == 0:
            continue
        P = P[(P[:, 2] > ztop - 0.005) & (P[:, 2] < ztop + 0.007)]
        P = _no_gripper(P, frame)
        if button is not None and abs(ztop - 0.0335) < 0.007 and len(P):
            P = P[np.maximum(np.abs(P[:, 0] - button[0]), np.abs(P[:, 1] - button[1])) > 0.045]
        out.append(P[:, :2])
    if not out:
        return np.zeros((0, 2))
    return np.concatenate(out, 0)


def _cluster(P, r=0.022, minpts=15, maxn=1400):
    """Greedy density-seeded mean-shift clustering of xy points; returns [(centre[2], n, ptsxy)]."""
    P = np.asarray(P, float).reshape(-1, 2)
    if len(P) > maxn:
        P = P[np.linspace(0, len(P) - 1, maxn).astype(int)]
    out = []
    if len(P) < minpts:
        return out
    rem = np.ones(len(P), bool)
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    close = D < r
    for _ in range(40):
        if rem.sum() < minpts:
            break
        cnt = (close & rem[None, :]).sum(1)
        cnt[~rem] = -1
        i = int(np.argmax(cnt))
        if cnt[i] < minpts:
            break
        c = P[i].copy()
        for _ in range(4):
            dd = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
            s = rem & (dd < r)
            if s.sum() == 0:
                break
            c = P[s].mean(0)
        dd = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
        s = rem & (dd < r * 1.2)
        q = P[s]
        rem = rem & ~s
        if len(q) >= minpts:
            out.append((c, int(len(q)), q))
    return out


def _estimate_ztop(frame, button):
    """Object top-face height: dominant flat height in the top-down wrist view, away from the button."""
    P = _cloud(frame, "wrist")
    if len(P) == 0:
        return OBJ_TOP
    P = _no_gripper(P, frame)
    P = P[(P[:, 2] > 0.02) & (P[:, 2] < 0.10)]
    if button is not None and len(P):
        P = P[np.maximum(np.abs(P[:, 0] - button[0]), np.abs(P[:, 1] - button[1])) > 0.05]
    if len(P) < 30:
        return OBJ_TOP
    h, b = np.histogram(P[:, 2], bins=np.arange(0.02, 0.1001, 0.002))
    k = int(np.argmax(h))
    z = float(b[k] + 0.001)
    if abs(z - OBJ_TOP) <= 0.004:
        return OBJ_TOP
    return z


def _detect_button(frame):
    """Button: a raised cap (z~0.033) centred on a flat ~7 cm base (z~0.016). Returns [x, y] of the cap or None."""
    best = None
    for cam in ("wrist", "front"):
        P = _cloud(frame, cam)
        if len(P) == 0:
            continue
        P = _no_gripper(P, frame)
        base = P[(P[:, 2] > 0.010) & (P[:, 2] < 0.022)][:, :2]
        cap = P[(P[:, 2] > 0.027) & (P[:, 2] < 0.038)][:, :2]
        if len(base) < 20 or len(cap) < 8:
            continue
        if len(cap) > 1500:
            cap = cap[np.linspace(0, len(cap) - 1, 1500).astype(int)]
        if len(base) > 3000:
            base = base[np.linspace(0, len(base) - 1, 3000).astype(int)]
        D = np.hypot(cap[:, None, 0] - base[None, :, 0], cap[:, None, 1] - base[None, :, 1])
        ring = ((D > 0.022) & (D < 0.045)).sum(1)      # base surface surrounds the cap on every side
        Dc = np.hypot(cap[:, None, 0] - cap[None, :, 0], cap[:, None, 1] - cap[None, :, 1])
        i = int(np.argmax(ring))
        if ring[i] < 15:
            continue
        c = cap[i].copy()
        for _ in range(4):
            s = np.hypot(cap[:, 0] - c[0], cap[:, 1] - c[1]) < 0.02
            c = cap[s].mean(0)
        sb = np.hypot(base[:, 0] - c[0], base[:, 1] - c[1]) < 0.05
        score = float(ring[i])
        if best is None or score > best[0]:
            best = (score, [float(c[0]), float(c[1])], int(sb.sum()))
    if best is None:
        return None
    return best[1]


def _grasp_release(demo):
    """Indices (grasp, release) of the expert's pick in the task video, from finger widths and TCP height."""
    g = None
    for i, f in enumerate(demo):
        w = _fingers(f)
        if w is None:
            continue
        if g is None and w < 0.035 and _tcp(f)[2] < 0.10:
            g = i
        if g is not None and i > g and w > 0.037:
            return g, i
    return g, None


def _vanish_pick(demo, ztop, button):
    """Fallback without proprioception: before the shuffle starts (many objects leave their initial places), the
    initial object missing from its place most often was the picked one. Returns (start frame, its xy)."""
    ref = [c[0] for c in _cluster(_top_xy(demo[0], ztop, button))]
    if not ref:
        return None, None
    K = len(ref)
    miss = np.zeros(K, int)
    lastmiss = np.zeros(K, int)
    stop = int(len(demo) * 0.6)
    for i in range(0, int(len(demo) * 0.6), 2):
        P = _top_xy(demo[i], ztop, button)
        gone = []
        for k, c in enumerate(ref):
            ok = len(P) > 0 and int((np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < 0.02).sum()) >= 8
            if not ok:
                gone.append(k)
        if len(gone) >= max(3, K // 2):
            stop = i
            break
        for k in gone:
            miss[k] += 1
            lastmiss[k] = i
    k = int(np.argmax(miss))
    if miss[k] == 0:
        return None, None
    s0 = max(int(lastmiss[k]) + 2, stop - 4)
    return min(len(demo) - 1, s0), [float(ref[k][0]), float(ref[k][1])]


def _video_frames(frames):
    """Task-video frames (phase 'demo'); if none are labelled but many frames precede the current one, use them."""
    demo = [f for f in frames if getattr(f, "phase", "") in ("demo", "video")]
    if len(demo) < 5 and len(frames) > 50:
        demo = list(frames[:-1])
    return demo


def _track_video(frames, ztop, button):
    """Follow every object from just after the video pick to the end of the video; return the picked one."""
    demo = _video_frames(frames)
    if len(demo) < 5:
        return {"found": False, "note": "no video frames"}
    g, rel = _grasp_release(demo)
    note = ""
    if g is not None:
        if rel is None:
            rel = g
        s0 = None
        for i in range(rel + 1, len(demo)):
            if _tcp(demo[i])[2] >= 0.16:
                s0 = i
                break
        if s0 is None:
            s0 = min(len(demo) - 1, rel + 30)
        rx = _tcp(demo[rel])[:2] - np.array([GRASP_DX, 0.0])
    else:
        s0, rx = _vanish_pick(demo, ztop, button)
        if s0 is None:
            return {"found": False, "note": "no pick in video"}
        rx = np.array(rx, float)
        note = "vanish-fallback "
    init = [c[0] for c in _cluster(_top_xy(demo[s0], ztop, button))]
    if not init:
        return {"found": False, "note": "no objects after pick"}
    pos = np.array(init, float)
    K = len(pos)
    ref = [c[0] for c in _cluster(_top_xy(demo[0], ztop, button))]
    dist = np.hypot(pos[:, 0] - rx[0], pos[:, 1] - rx[1])
    moved = np.ones(K, bool)
    if ref and g is not None:
        R0 = np.array(ref, float)
        moved = np.hypot(pos[:, None, 0] - R0[None, :, 0], pos[:, None, 1] - R0[None, :, 1]).min(1) > 0.012
    cand = [k for k in range(K) if moved[k] and dist[k] < 0.05]
    if cand:
        tgt = cand[int(np.argmin([dist[k] for k in cand]))]
    else:
        tgt = int(np.argmin(dist))
    vel = np.zeros_like(pos)
    lost = np.zeros(K, int)
    tlost = 0
    reacq = 0
    prev_step = None
    for i in range(s0, len(demo)):
        st = getattr(demo[i], "step", None)
        gap = 1
        if isinstance(st, (int, float)) and isinstance(prev_step, (int, float)) and 0 < st - prev_step <= 6:
            gap = int(st - prev_step)
        prev_step = st
        rt = R_TRACK + 0.0025 * (gap - 1)
        vmax = V_MAX * gap
        P = _top_xy(demo[i], ztop, button)
        pred = pos + vel
        c = pred.copy()
        matched = np.zeros(K, bool)
        orphan = np.zeros((0, 2))
        if len(P):
            for _ in range(3):
                D = np.hypot(P[:, None, 0] - c[None, :, 0], P[:, None, 1] - c[None, :, 1])
                a = np.argmin(D, 1)
                dm = D[np.arange(len(P)), a]
                for k in range(K):
                    s = (a == k) & (dm < rt)
                    if s.sum() >= 8:
                        c[k] = P[s].mean(0)
                        matched[k] = True
                    else:
                        c[k] = pred[k]
                        matched[k] = False
            D = np.hypot(P[:, None, 0] - c[None, :, 0], P[:, None, 1] - c[None, :, 1])
            orphan = P[D.min(1) > rt * 1.3]
        nv = 0.6 * vel + 0.4 * (c - pos)
        sp = np.hypot(nv[:, 0], nv[:, 1])
        nv = nv * np.minimum(1.0, vmax / np.maximum(sp, 1e-9))[:, None]
        vel = np.where(matched[:, None], nv, vel * 0.8)
        pos = np.where(matched[:, None], c, pred)
        lost = np.where(matched, 0, lost + 1)
        if not matched[tgt]:
            tlost += 1
        if len(orphan) >= 15 and (lost > 0).any():
            for q in _cluster(orphan):
                cands = [k for k in range(K) if lost[k] > 0]
                if not cands:
                    break
                dd = [float(np.hypot(q[0][0] - pos[k][0], q[0][1] - pos[k][1])) for k in cands]
                j = int(np.argmin(dd))
                k = cands[j]
                if dd[j] < 0.03 + 0.006 * lost[k] * gap:
                    pos[k] = q[0]
                    vel[k] = 0.0
                    lost[k] = 0
                    if k == tgt:
                        reacq += 1
    others = [[float(p[0]), float(p[1])] for k, p in enumerate(pos) if k != tgt]
    return {"found": True, "xy": [float(pos[tgt][0]), float(pos[tgt][1])], "others": others,
            "note": note + "K=%d s0=%d tgt_lost_frames=%d reacq=%d" % (K, s0, tlost, reacq)}


def _locate(frame, xy, ztop, button=None, radius=0.035, cams=("wrist", "front")):
    """Object cluster nearest to xy in the current frame: {"xy", "n", "pts"} or None."""
    P = _top_xy(frame, ztop, button, cams)
    if len(P) == 0:
        return None
    d = np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1])
    P = P[d < radius + 0.04]
    cl = _cluster(P, minpts=8)
    if not cl:
        return None
    dd = [float(np.hypot(c[0][0] - xy[0], c[0][1] - xy[1])) for c in cl]
    j = int(np.argmin(dd))
    if dd[j] > radius:
        return None
    return {"xy": [float(cl[j][0][0]), float(cl[j][0][1])], "n": cl[j][1], "pts": cl[j][2]}


def _parse_count(goal):
    g = (goal or "").lower().replace(",", " ").replace(".", " ")
    words = g.split()
    for i, w in enumerate(words):
        if w in ("times", "time") and i > 0:
            p = words[i - 1]
            if p.isdigit():
                return max(1, int(p))
            if p in NUMBERS:
                return NUMBERS[p]
    for w in words:
        if w in ("twice", "thrice", "once"):
            return NUMBERS[w]
    return 1


def _held_in(frames):
    """True when some frame shows the gripper raised (>0.10 m) with fingers resting on an object."""
    for f in frames:
        w = _fingers(f)
        if w is not None and 0.004 < w < 0.034 and _tcp(f)[2] > 0.10:
            return True
    return False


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
        return {}
    out = {}
    if '"grasped": true' in last:
        out["grasped"] = True
    elif '"grasped": false' in last:
        out["grasped"] = False
    if '"placed": true' in last:
        out["placed"] = True
    for key in ("x", "y", "px", "py"):
        out[key] = _num_after(last, key)
    return out


FIELDS = ("stage", "target", "button", "count", "done", "attempts", "ztop", "others", "notes")


def perceive_decide(obs, goal, memory, last):
    """VideoRepick state machine.

    First call: parse the repeat count, find the object grasped in the task video (finger/TCP proprioception),
    follow every identical-looking object through the shuffle with front+wrist depth tracking, snap the target to
    the current scene, and detect the button geometrically. Then issue act_repick (one pick + put-down per call,
    retried on a miss) until the count is met, then act_press_button (repeated with small offsets if needed)."""
    mem = {}
    for k in FIELDS:
        mem[k] = memory.get(k) if isinstance(memory, dict) else None
    frames = list(obs.frames)
    cur = obs.current
    if mem["stage"] not in ("repick", "press") or not isinstance(mem["target"], list) or len(mem["target"]) < 2:
        notes = []
        mem["count"] = _parse_count(goal)
        button = _detect_button(cur)
        if button is None:
            for f in frames[::-1][:5]:
                button = _detect_button(f)
                if button is not None:
                    break
        demo = _video_frames(frames)
        ztop = OBJ_TOP
        if demo:
            ztop = _estimate_ztop(demo[0], button)
        tr = _track_video(frames, ztop, button)
        notes.append(tr.get("note", ""))
        tgt = tr.get("xy") if tr.get("found") else None
        loc = None
        if tgt is not None:
            loc = _locate(cur, tgt, ztop, button, radius=0.04)
        if loc is None:
            cl = _cluster(_top_xy(cur, ztop, button))
            if cl:
                if tgt is None:
                    # no usable video: guess the object nearest the workspace centre
                    tgt = [0.0, 0.0]
                    notes.append("target guessed")
                dd = [float(np.hypot(c[0][0] - tgt[0], c[0][1] - tgt[1])) for c in cl]
                j = int(np.argmin(dd))
                tgt = [float(cl[j][0][0]), float(cl[j][0][1])]
                notes.append("snap %.3f" % dd[j])
            elif tgt is None:
                tgt = [-0.05, 0.0]
                notes.append("no objects seen")
        else:
            tgt = loc["xy"]
        mem["target"] = [float(tgt[0]), float(tgt[1])]
        mem["button"] = button
        mem["ztop"] = float(ztop)
        mem["others"] = tr.get("others") or []
        mem["done"] = 0
        mem["attempts"] = 0
        mem["stage"] = "repick"
        mem["notes"] = "; ".join(n for n in notes if n)
    else:
        res = _parse_last(last)
        mem["done"] = int(mem["done"] or 0)
        mem["attempts"] = int(mem["attempts"] or 0)
        mem["count"] = int(mem["count"] or 1)
        if mem["stage"] == "repick":
            mem["attempts"] += 1
            grasped = res.get("grasped")
            if grasped is None:
                grasped = _held_in(frames)
            if grasped:
                mem["done"] += 1
            nx, ny = res.get("px"), res.get("py")
            if nx is None or ny is None:
                nx, ny = res.get("x"), res.get("y")
            if nx is not None and ny is not None and mem["target"] is not None:
                if math.hypot(nx - mem["target"][0], ny - mem["target"][1]) < 0.06:
                    mem["target"] = [float(nx), float(ny)]
            loc = _locate(cur, mem["target"], float(mem["ztop"] or OBJ_TOP), mem["button"], radius=0.035)
            if loc is not None:
                mem["target"] = loc["xy"]
            if mem["done"] >= mem["count"] or mem["attempts"] >= mem["count"] + 3:
                mem["stage"] = "press"
                if mem["button"] is None:
                    mem["button"] = _detect_button(cur)
                mem["attempts"] = 0
        elif mem["stage"] == "press":
            mem["attempts"] += 1
    if mem["stage"] == "repick":
        args = {"x": float(mem["target"][0]), "y": float(mem["target"][1]), "ztop": float(mem["ztop"] or OBJ_TOP)}
        if isinstance(mem["button"], list) and len(mem["button"]) >= 2:
            args["button_x"] = float(mem["button"][0])
            args["button_y"] = float(mem["button"][1])
        act = {"tool": "act_repick", "args": args}
    else:
        b = mem["button"] or [-0.19, 0.0]
        k = int(mem["attempts"] or 0)
        offs = [(0.0, 0.0), (0.008, 0.0), (-0.008, 0.0), (0.0, 0.008), (0.0, -0.008)]
        o = offs[k % len(offs)]
        act = {"tool": "act_press_button", "args": {"x": float(b[0]) + o[0], "y": float(b[1]) + o[1]}}
    return {"memory": mem, "act": act}


def _move(robot, x, y, z, yaw, grip, tol=0.004, settle=40, max_steps=400, step=STEP):
    """Gradual straight-line motion to an absolute TCP target with TCP feedback."""
    f = robot.now()
    cmd = np.array(f.tcp[:3], float)
    cmd_yaw = float(f.tcp[5])
    goal = np.array([x, y, z], float)
    n = 0
    while n < max_steps:
        dvec = goal - cmd
        dist = float(np.linalg.norm(dvec))
        if dist > step:
            cmd = cmd + dvec * (step / dist)
        else:
            cmd = goal.copy()
        dy = _wrap(yaw - cmd_yaw)
        cmd_yaw = cmd_yaw + max(-STEP_YAW, min(STEP_YAW, dy))
        f = robot.step(float(cmd[0]), float(cmd[1]), float(cmd[2]), ROLL, 0.0, float(cmd_yaw), grip)
        n += 1
        if dist <= step and abs(_wrap(yaw - cmd_yaw)) < 1e-6:
            break
    for _ in range(settle):
        err = float(np.linalg.norm(np.array(f.tcp[:3], float) - goal))
        if err < tol:
            break
        f = robot.step(float(goal[0]), float(goal[1]), float(goal[2]), ROLL, 0.0, float(yaw), grip)
        n += 1
    return f, n


def _grip(robot, grip, steps=14):
    f = robot.now()
    t = f.tcp
    for _ in range(steps):
        f = robot.step(float(t[0]), float(t[1]), float(t[2]), ROLL, 0.0, float(t[5]), grip)
    return f


def _choose_yaw(c, pts, others, current):
    """Gripper yaw (closing axis = (-sin, cos)) that keeps the open fingers clear of neighbouring objects and
    closes across the object's narrower side; ties go to the yaw nearest the current one."""
    best = None
    for kdeg in range(-90, 90, 6):
        a = math.radians(kdeg)
        ax = np.array([-math.sin(a), math.cos(a)])
        pp = np.array([math.cos(a), math.sin(a)])
        clear = 0.08
        for o in others:
            rel = np.array(o, float) - c
            along = abs(float(rel @ ax))
            perp = abs(float(rel @ pp))
            # finger blocks ~[0.035, 0.06] along the axis, +-0.012 across it; neighbour radius ~0.02
            da = max(0.0, max(0.035 - along, along - 0.06))
            dp = max(0.0, perp - 0.012)
            clear = min(clear, math.hypot(da, dp))
        width = 0.0
        if pts is not None and len(pts) > 5:
            q = (pts - c) @ ax
            width = float(np.percentile(q, 97) - np.percentile(q, 3))
        cost = -min(clear, 0.03) * 10.0 + max(0.0, width - 0.06) * 10.0 + 0.002 * abs(_wrap(a - current))
        if best is None or cost < best[0]:
            best = (cost, a, clear, width)
    return best[1], best[2], best[3]


def _neighbours(frame, c, ztop, button, exclude_r=0.03):
    P = _top_xy(frame, ztop, button)
    if len(P) == 0:
        return []
    d = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
    P = P[(d > exclude_r) & (d < 0.12)]
    return [list(q[0]) for q in _cluster(P, minpts=8)]


def act_repick(robot, x, y, ztop=0.04, button_x=None, button_y=None):
    """Pick the object whose top-face centre is near world (x, y) (metres; ztop = top-face height) and put it back
    down at the same place. Refines position from the wrist RGB-D on the way down and picks a collision-free yaw.
    Returns {"grasped": bool, "x", "y" (grasped object centre), "px", "py" (put-down centre), "fingers", ...}."""
    ztop = float(ztop)
    cx, cy = float(x), float(y)
    f = robot.now()
    yaw0 = float(f.tcp[5])
    zg = max(0.012, ztop - 0.012)
    f, _ = _move(robot, cx + GRASP_DX, cy, HOVER_Z, yaw0, 1.0, tol=0.008, settle=15)
    pts = None
    for hz in (0.12,):
        loc = _locate(f, [cx, cy], ztop, None, radius=0.035)
        if loc is not None:
            cx, cy = loc["xy"]
            pts = loc["pts"]
        f, _ = _move(robot, cx + GRASP_DX, cy, hz, yaw0, 1.0, tol=0.006, settle=15)
        loc = _locate(f, [cx, cy], ztop, None, radius=0.025, cams=("wrist",))
        if loc is not None:
            cx, cy = loc["xy"]
            pts = loc["pts"]
    c = np.array([cx, cy])
    others = _neighbours(f, c, ztop, None)
    if button_x is not None and button_y is not None:
        # button cap (and its 7 cm base) as obstacles for the open fingers
        bxy = np.array([float(button_x), float(button_y)])
        if float(np.hypot(*(bxy - c))) < 0.15:
            others = others + [list(bxy), list(bxy + [0.02, 0.0]), list(bxy - [0.02, 0.0]),
                               list(bxy + [0.0, 0.02]), list(bxy - [0.0, 0.02])]
    yaw, clear, width = _choose_yaw(c, pts, others, yaw0)
    if pts is not None and len(pts) > 5:
        # centre of the object's extent in the gripper frame (C-shapes: centroid is biased to the solid side)
        ax = np.array([-math.sin(yaw), math.cos(yaw)])
        pp = np.array([math.cos(yaw), math.sin(yaw)])
        qa = (pts - c) @ ax
        qp = (pts - c) @ pp
        ma = 0.5 * (np.percentile(qa, 97) + np.percentile(qa, 3))
        mp = 0.5 * (np.percentile(qp, 97) + np.percentile(qp, 3))
        if abs(ma) < 0.012 and abs(mp) < 0.012:
            c = c + ma * ax + mp * pp
    gx, gy = float(c[0]) + GRASP_DX, float(c[1])
    f, _ = _move(robot, gx, gy, 0.12, yaw, 1.0, tol=0.006, settle=15)
    f, _ = _move(robot, gx, gy, zg + 0.03, yaw, 1.0, tol=0.006, settle=10, step=0.007)
    f, _ = _move(robot, gx, gy, zg, yaw, 1.0, tol=0.003, settle=25, step=0.004)
    f = _grip(robot, -1.0, 16)
    fw = _fingers(f)
    if fw is not None and fw < 0.003:
        f = _grip(robot, 1.0, 12)
        f, _ = _move(robot, gx, gy, HOVER_Z, yaw, 1.0, tol=0.01, settle=10)
        return {"grasped": False, "x": float(c[0]), "y": float(c[1]), "yaw": yaw, "fingers": fw,
                "clear": clear, "reason": "closed on nothing"}
    f, _ = _move(robot, gx, gy, HOVER_Z, yaw, -1.0, tol=0.01, settle=10)
    fw2 = _fingers(f)
    held = fw2 is None or fw2 > 0.003
    # put it back down where it was
    f, _ = _move(robot, gx, gy, zg + 0.03, yaw, -1.0, tol=0.006, settle=10)
    f, _ = _move(robot, gx, gy, zg - 0.004, yaw, -1.0, tol=0.003, settle=12, step=0.004)
    f = _grip(robot, 1.0, 16)
    f, _ = _move(robot, gx, gy, zg + 0.05, yaw, 1.0, tol=0.01, settle=5, step=0.006)
    f, _ = _move(robot, gx, gy, HOVER_Z, yaw, 1.0, tol=0.01, settle=10)
    out = {"grasped": bool(held), "x": float(c[0]), "y": float(c[1]), "yaw": yaw, "fingers": fw2,
           "fingers_closed": fw, "clear": clear, "width": width}
    loc = _locate(f, [float(c[0]), float(c[1])], ztop, None, radius=0.04)
    if loc is not None:
        out["px"], out["py"] = loc["xy"]
    return out


def act_press_button(robot, x, y):
    """Close the gripper, move above the button cap at world (x, y), press straight down onto it and lift."""
    bx, by = float(x), float(y)
    f = robot.now()
    f, _ = _move(robot, float(f.tcp[0]), float(f.tcp[1]), max(float(f.tcp[2]), 0.15), 0.0, -1.0, tol=0.01,
                 settle=5)
    f, _ = _move(robot, bx + GRASP_DX, by, 0.15, 0.0, -1.0, tol=0.006)
    loc = _detect_button(f)
    if loc is not None and math.hypot(loc[0] - bx, loc[1] - by) < 0.03:
        bx, by = loc
        f, _ = _move(robot, bx + GRASP_DX, by, 0.15, 0.0, -1.0, tol=0.006)
    f, _ = _move(robot, bx + GRASP_DX, by, 0.06, 0.0, -1.0, tol=0.006)
    zs = []
    z = 0.06
    for k in range(80):
        z = max(0.005, z - 0.004)
        f = robot.step(bx + GRASP_DX, by, z, ROLL, 0.0, 0.0, -1.0)
        zs.append(float(f.tcp[2]))
        if len(zs) > 10 and abs(zs[-1] - zs[-8]) < 0.0007 and z < zs[-1] - 0.01:
            break
    zmin = min(zs)
    f, _ = _move(robot, bx + GRASP_DX, by, 0.15, 0.0, -1.0, tol=0.01, settle=5)
    return {"pressed_to_z": zmin, "x": bx, "y": by}
