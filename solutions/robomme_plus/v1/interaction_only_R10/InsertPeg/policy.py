"""InsertPeg policy (RoboMME-Plus): imitate the demo video, but re-locate the hole.

Plus evidence (attempt 1): the reset scene equals the video scene, yet the box hole in
execution was ~1 cm away from where the video peg went in.  The policy therefore follows the
demonstrated path only up to a stand-off pose in front of the box, measures the hole floor in
the wrist depth image in both the demo frame and the live frame at that same pose, shifts the
remaining insertion path by the measured hole displacement and inserts with stall detection.

Original RoboMME notes:

Evidence (25 assigned recordings): the execution scene is reset to exactly the
same configuration as the instruction video, and the expert execution repeats
the demo trajectory (TCP deviation <= 5.6 cm max, typically < 1 mm).  The
policy therefore reconstructs the demonstrated TCP path (from the demo frames'
tcp, or from the wrist-camera extrinsic through a fixed hand-eye transform)
and the grasp moment (finger widths), then tracks that path with a small
velocity lead and a final push along the demonstrated insertion direction.
"""

# Hand-eye: wrist camera pose expressed in the TCP frame (derived from recordings,
# std 0 over all 25 episodes).  cam_R_in_tcp maps camera axes to TCP axes.
_CAM_OFF = [0.0465, -0.0200, -0.0674]
_CAM_R = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
_OPEN_W = 0.04          # finger width when open
_CLOSE_THR = 0.03       # finger width below which the demo gripper is closed
_LEAD = 0.5             # velocity lead fitted on expert commands vs measured tcp
_PUSH_EXTRA = 0.08     # extra push beyond the demonstrated end (m)
_PUSH_STEP = 0.0015     # push increment per control step (m)


def _rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _R_to_rpy(R):
    p = math.asin(max(-1.0, min(1.0, -float(R[2, 0]))))
    r = math.atan2(float(R[2, 1]), float(R[2, 2]))
    y = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return [r, p, y]


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _tcp_from_wrist_extrinsic(E):
    """World TCP pose [x,y,z,r,p,y] from a 3x4 world-to-wrist-camera matrix."""
    E = np.asarray(E, dtype=float)
    Rw, tw = E[:, :3], E[:, 3]
    Rc = Rw.T
    pc = -Rw.T @ tw
    Rt = Rc @ np.array(_CAM_R).T
    pt = pc - Rt @ np.array(_CAM_OFF)
    return [float(pt[0]), float(pt[1]), float(pt[2])] + _R_to_rpy(Rt)


def _frame_pose(f, source):
    if source == "tcp":
        v = getattr(f, "tcp", None)
        if v is None:
            return None
        v = np.asarray(v, dtype=float).ravel()
        if v.size < 6 or not np.isfinite(v[:6]).all():
            return None
        return [float(x) for x in v[:6]]
    E = getattr(f, "wrist_extrinsic", None)
    if E is None:
        return None
    E = np.asarray(E, dtype=float)
    if E.shape != (3, 4) or not np.isfinite(E).all():
        return None
    return _tcp_from_wrist_extrinsic(E)


def _finger(f):
    v = getattr(f, "fingers", None)
    if v is None:
        return None
    v = np.asarray(v, dtype=float).ravel()
    if v.size == 0 or not np.isfinite(v).all():
        return None
    return float(np.mean(v))


def _unwrap_rows(P):
    P = np.array(P, dtype=float)
    for k in (3, 4, 5):
        for i in range(1, len(P)):
            P[i, k] = P[i - 1, k] + _wrap(P[i, k] - P[i - 1, k])
    return P


def _build_reference(demo_frames):
    """Per-control-step reference [x,y,z,r,p,y,closed] and close index from demo frames."""
    for source in ("tcp", "wrist"):
        rows = []
        for f in demo_frames:
            pose = _frame_pose(f, source)
            if pose is None:
                continue
            rows.append((int(f.step), pose, _finger(f)))
        if len(rows) < 10:
            continue
        rows.sort(key=lambda r: r[0])
        steps, poses, fing = [], [], []
        for s, p, w in rows:
            if steps and s == steps[-1]:
                continue
            steps.append(s); poses.append(p); fing.append(w)
        P = _unwrap_rows(poses)
        travel = float(np.sum(np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1)))
        if travel < 0.05:
            continue                    # no informative motion in this source
        st = np.array(steps, dtype=float)
        grid = np.arange(st[0], st[-1] + 1.0)
        Q = np.stack([np.interp(grid, st, P[:, k]) for k in range(6)], 1)
        if all(w is not None for w in fing):
            W = np.interp(grid, st, np.array(fing, dtype=float))
            idx = [i for i in range(len(W)) if W[i] < _CLOSE_THR]
            close = idx[0] if idx else -1
        else:
            close = -1
        if close < 0:
            # no finger evidence: grasp at the first lowest-z dwell in the first half
            half = max(2, len(Q) // 2)
            close = int(np.argmin(Q[:half, 2])) + 3
        ref = []
        for i in range(len(Q)):
            ref.append([float(v) for v in Q[i]] + [1.0 if i >= close else 0.0])
        return {"source": source, "ref": ref, "close": int(close), "travel": travel}
    return None


def _push_plan(ref):
    """Final insertion push: (unit xy direction, low-segment start index, insertion z).

    The demonstrated insertion happens after the last transport (z > 0.1 m) and
    descent; the peg slides along the gripper's yaw axis, the sign is taken from
    the demonstrated low-height displacement."""
    P = _unwrap_rows([r[:6] for r in ref])
    n = len(P)
    hi = [i for i in range(n) if P[i, 2] > 0.1]
    k = hi[-1] if hi else 0
    low = P[k:, 2]
    zmin = float(np.min(low))
    j = k
    while j < n - 1 and P[j, 2] > zmin + 0.006:
        j += 1
    zins = float(np.median(P[j:min(n, j + 10), 2]))
    yaw = float(P[j, 5])
    u = np.array([math.cos(yaw), math.sin(yaw)])
    disp = P[-1, :2] - P[j, :2]
    if float(np.linalg.norm(disp)) < 0.01:
        return None, j, zins
    sgn = 1.0 if float(disp @ u) >= 0 else -1.0
    return [float(sgn * u[0]), float(sgn * u[1])], int(j), zins


def _cmd(robot, pose, grip, stats):
    try:
        return robot.step(pose[0], pose[1], pose[2], pose[3], pose[4], pose[5], grip)
    except Exception as e:     # IK/motion rejection; EpisodeEnd is not an Exception
        stats["rejected"] += 1
        stats["last_error"] = str(e)[:120]
        if "1500" in str(e):
            raise
        return robot.now()


def _pos_err(f, pose):
    return float(np.linalg.norm(np.asarray(f.tcp, dtype=float)[:3] - np.asarray(pose[:3])))




# --------------------------------------------------------------------------------------
# Plus additions: hole localisation from wrist depth and offset-corrected insertion
# --------------------------------------------------------------------------------------
_SETTLE = 12            # hold steps before a depth measurement
_STALL = 0.008          # along-axis lag (m) that counts as a jam
_INSERT_EXTRA = 0.02    # push beyond demonstrated end (m)
_MAX_OFF = 0.03         # largest believable hole displacement (m)
_RETRACT = 0.025        # back-off distance after a jam (m)


def _backproject(depth, K, E):
    """World points (N,3) of valid pixels of an int16-mm optical-axis depth image."""
    D = np.asarray(depth, dtype=float)
    K = np.asarray(K, dtype=float)
    E = np.asarray(E, dtype=float)
    H, W = D.shape
    z = D / 1000.0
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    pc = np.stack([x.ravel(), y.ravel(), z.ravel()], 1)
    ok = D.ravel() > 0
    pc = pc[ok]
    return (pc - E[:, 3]) @ E[:, :3]


def _axes(u):
    u3 = np.array([u[0], u[1], 0.0])
    u3 = u3 / max(1e-9, float(np.linalg.norm(u3)))
    v3 = np.array([-u3[1], u3[0], 0.0])
    return u3, v3


def _cloud(f):
    dep = getattr(f, "wrist_depth", None)
    K = getattr(f, "wrist_K", None)
    E = getattr(f, "wrist_extrinsic", None)
    T = getattr(f, "tcp", None)
    if dep is None or K is None or E is None or T is None:
        return None, None
    return _backproject(dep, K, E), np.asarray(T, dtype=float).ravel()


def _peg_measure(Q, T, u):
    """Held peg from its top face in wrist depth (relative to the TCP, along axis u / lateral v).

    Returns top (z of top face above TCP at the tip), cv (lateral centre at the tip), sz/sv
    (top-face slope along u in z and v, rad), tip (along-axis tip distance), or None."""
    u3, v3 = _axes(u)
    rel = Q - T[:3]
    qu = rel @ u3
    qv = rel @ v3
    qz = rel[:, 2]
    s0 = (np.abs(qv) < 0.008) & (qu > 0.0) & (qu < 0.06) & (qz > 0.0) & (qz < 0.03)
    if int(s0.sum()) < 50:
        return None
    zs = np.round(qz[s0] * 1000.0)
    vals, cnt = np.unique(zs, return_counts=True)
    top = float(vals[int(np.argmax(cnt))]) / 1000.0
    peg = (np.abs(qz - top) < 0.003) & (np.abs(qv) < 0.016) & (qu > -0.03) & (qu < 0.15)
    if int(peg.sum()) < 50:
        return None
    pu = qu[peg]
    us = np.sort(pu)
    gaps = np.where(np.diff(us) > 0.003)[0]
    seg_end = us[gaps[0]] if len(gaps) else us[-1]
    tip = float(seg_end)
    rows = []
    b = float(np.percentile(pu, 1))
    while b < tip - 0.004:
        sb = peg & (qu >= b) & (qu < min(b + 0.008, tip - 0.002))
        if int(sb.sum()) > 15:
            rows.append([b + 0.004, float(np.percentile(qv[sb], 2)), float(np.percentile(qv[sb], 98)),
                         float(np.median(qz[sb]))])
        b += 0.008
    if len(rows) < 3:
        return None
    A = np.array(rows)
    cz = np.polyfit(A[:, 0], A[:, 3], 1)
    cv = np.polyfit(A[:, 0], 0.5 * (A[:, 1] + A[:, 2]), 1)
    # height: mean of the whole top face (1 mm depth quantisation makes slopes/extrapolation unreliable;
    # the mean keeps the sub-mm information of mixed quantisation levels)
    face = peg & (qu < tip - 0.002)
    return {"top": float(np.mean(qz[face])), "cv": float(cv[0] * tip + cv[1]),
            "sz": float(cz[0]), "sv": float(cv[0]), "tip": tip,
            "wid": float(np.median(A[:, 2] - A[:, 1]))}


def _hole_measure(Q, T, u, tip=0.0):
    """Hole floor seen through the opening ahead of the peg tip (wrist depth).

    The floor is the largest horizontal patch below the TCP height beyond the box-face line,
    ahead of the peg tip.  Returns world floor z (hz), world lateral edges lo/hi (median over
    3 mm along-axis bins near the opening) with their spread (lo_sd/hi_sd), width, n."""
    u3, v3 = _axes(u)
    rel = Q - T[:3]
    qu = rel @ u3
    qv = rel @ v3
    qz = Q[:, 2]
    zt = float(T[2])
    sel = (np.abs(qv) < 0.04) & (qz > 0.012) & (qz < zt - 0.002) & (qu > max(0.02, tip + 0.002)) & (qu < 0.25)
    if int(sel.sum()) < 30 or zt - 0.002 - 0.012 < 0.003:
        return None
    bins = np.arange(0.012, zt - 0.002 + 1e-9, 0.001)
    h, b = np.histogram(qz[sel], bins=bins)
    best = None
    for k in np.argsort(-h)[:5]:
        zm = b[k] + 0.0005
        c = sel & (np.abs(qz - zm) < 0.0012)
        if int(c.sum()) < 30:
            continue
        u0 = float(np.percentile(qu[c], 2))
        fl = c & (qu > u0 + 0.003)
        if int(fl.sum()) < 20:
            continue
        uf = float(np.percentile(qu[fl], 2))
        lo, hi = [], []
        bb = uf
        while bb < uf + 0.015:
            sb = fl & (qu >= bb) & (qu < bb + 0.003)
            if int(sb.sum()) > 5:
                lo.append(float(np.percentile(qv[sb], 2)))
                hi.append(float(np.percentile(qv[sb], 98)))
            bb += 0.003
        if len(lo) < 2:
            continue
        tv = float(T[:3] @ v3)
        r = {"hz": float(np.mean(qz[fl])), "lo": tv + float(np.median(lo)), "hi": tv + float(np.median(hi)),
             "lo_sd": float(np.std(lo)), "hi_sd": float(np.std(hi)), "n": int(fl.sum()), "uf": uf}
        r["width"] = r["hi"] - r["lo"]
        if r["width"] < 0.010 or r["width"] > 0.035:
            continue
        if best is None or r["n"] > best["n"]:
            best = r
    return best


def _scene_measure(f, u):
    """Peg + hole measurement of one frame; None when either is missing."""
    Q, T = _cloud(f)
    if Q is None:
        return None
    p = _peg_measure(Q, T, u)
    if p is None:
        return None
    h = _hole_measure(Q, T, u, p["tip"])
    if h is None:
        return None
    _, v3 = _axes(u)
    return {"tz": float(T[2]), "tv": float(T[:3] @ v3), "top": p["top"], "cv": p["cv"], "sz": p["sz"],
            "sv": p["sv"], "tip": p["tip"], "hz": h["hz"], "lo": h["lo"], "hi": h["hi"],
            "lo_sd": h["lo_sd"], "hi_sd": h["hi_sd"], "width": h["width"], "n": h["n"], "uf": h["uf"]}


def _rel_geometry(m, edge):
    """Peg-relative-to-hole quantities: [tip-top height above floor, peg centre minus hole edge, sz, sv]."""
    if edge == "lo":
        ev = m["lo"]
    elif edge == "hi":
        ev = m["hi"]
    else:
        ev = 0.5 * (m["lo"] + m["hi"])
    return [m["tz"] + m["top"] - m["hz"], m["tv"] + m["cv"] - ev, m["sz"], m["sv"]]


def _axis_rot(a, ang):
    a = np.asarray(a, dtype=float)
    a = a / max(1e-12, float(np.linalg.norm(a)))
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def _corrected_pose(row, off, rot, u):
    """Reference row pose shifted by world offset and rotated by rot=[about v, about z] (rad)."""
    u3, v3 = _axes(u)
    R = _rpy_to_R(float(row[3]), float(row[4]), float(row[5]))
    R = _axis_rot([0.0, 0.0, 1.0], float(rot[1])) @ _axis_rot(v3, float(rot[0])) @ R
    rpy = _R_to_rpy(R)
    out = [float(row[0]) + off[0], float(row[1]) + off[1], float(row[2]) + off[2]] + rpy
    # keep angles continuous with the reference
    for i in (3, 4, 5):
        out[i] = float(row[i]) + _wrap(out[i] - float(row[i]))
    return out


def _insert_axis(ref, j):
    """Unit horizontal insertion axis from the demonstrated low segment ref[j:]."""
    P = np.array([r[:3] for r in ref], dtype=float)
    disp = P[-1, :2] - P[j, :2]
    if float(np.linalg.norm(disp)) < 0.01:
        return None
    d = disp / float(np.linalg.norm(disp))
    return [float(d[0]), float(d[1])]


def _rel_of(ms, edge):
    R = np.array([_rel_geometry(m, edge) for m in ms])
    return [float(x) for x in np.median(R, 0)]


def _pooled_rel(ms, edge):
    """Relative geometry pooled over frames: heights averaged before differencing so that the
    1 mm depth quantisation of the flat hole floor is dithered by the TCP height changes."""
    tz_top = float(np.mean([m["tz"] + m["top"] for m in ms]))
    hz = float(np.mean([m["hz"] for m in ms]))
    r = _rel_of(ms, edge)
    r[0] = tz_top - hz
    return r


def _demo_reference(demo_frames, j, u, step0):
    """Demo peg-vs-hole geometry around the frame of the insertion segment where the hole floor is
    best visible (still clearly before the peg tip reaches the face)."""
    good = []
    for f in demo_frames:
        k = int(f.step) - step0
        if k < j:
            continue
        m = _scene_measure(f, u)
        if m is None or m["uf"] - m["tip"] < 0.008:
            continue
        good.append((k, m))
    if not good:
        return None
    kbest, mbest = max(good, key=lambda km: km[1]["n"])
    win = [m for k, m in good if abs(k - kbest) <= 6]
    lo_sd = float(np.median([m["lo_sd"] for m in win]))
    hi_sd = float(np.median([m["hi_sd"] for m in win]))
    edge = "lo" if lo_sd <= hi_sd else "hi"
    return {"k": int(kbest), "rel": _pooled_rel(win, edge), "edge": edge, "count": len(win),
            "sd": [lo_sd, hi_sd], "gap": float(np.median([m["uf"] - m["tip"] for m in win]))}


def _settled_measures(frames, u, count=24):
    """Scene measurements of the settled exec frames among the last `count` frames."""
    fr = [f for f in list(frames)[-count:] if getattr(f, "phase", "") != "demo"]
    out = []
    for i in range(1, len(fr)):
        a = np.asarray(fr[i].tcp, dtype=float)
        b = np.asarray(fr[i - 1].tcp, dtype=float)
        if float(np.linalg.norm(a[:3] - b[:3])) > 0.0002:
            continue
        m = _scene_measure(fr[i], u)
        if m is not None:
            out.append(m)
    return out


def _correction(ms, mem):
    """Errors of live peg-vs-hole geometry against the demo and the pose correction they imply."""
    rel = _pooled_rel(ms, mem["edge"])
    d = mem["demo_rel"]
    ez = rel[0] - d[0]
    ev = rel[1] - d[1]
    th = 0.0    # tilt from the quantised top face is not trustworthy (attempt 6); no pitch correction
    ph = float(np.clip(d[3] - rel[3], -0.03, 0.03))
    if abs(ph) < 0.002:
        ph = 0.0
    L = float(np.median([m["tip"] for m in ms]))
    dz = -ez + L * th
    dv = -ev - L * ph
    return {"ez": ez, "ev": ev, "th": th, "ph": ph, "dz": dz, "dv": dv, "n": len(ms)}


_FIELDS = ("ref", "close_index", "source", "stage", "axis", "k_meas", "demo_rel", "edge", "offset",
           "rot", "rounds", "tries", "gap", "notes")
_PROBES = [[0.0, 0.0], [0.0004, 0.0], [-0.0004, 0.0], [0.0008, 0.0], [-0.0008, 0.0],
           [0.0012, 0.0], [-0.0012, 0.0], [0.0, 0.0006], [0.0, -0.0006]]


def _target(mem):
    return _corrected_pose(mem["ref"][mem["k_meas"]], mem["offset"], mem["rot"], mem["axis"])


def perceive_decide(obs, goal, memory, last):
    """Stage machine.  1) act_follow_demo: replay the video's path (same peg, same end, same box
    side) to a stand-off pose in front of the box.  2) measure peg-in-hand and hole floor/wall in
    wrist depth, compare with the demo frame at that pose, correct position/tilt (act_move_to with
    height dithering) and repeat until aligned.  3) act_insert along the demonstrated axis with jam
    detection; on a jam back off to the stand-off pose, re-measure and retry with a small bias."""
    mem = {k: memory.get(k) for k in _FIELDS}
    stage = mem["stage"]
    if stage is None:
        demo = [f for f in obs.frames if getattr(f, "phase", "") == "demo"]
        built = _build_reference(demo) if demo else None
        if built is None:
            mem["stage"] = "no_demo"
            return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 30}}}
        ref = built["ref"]
        step0 = int(min(int(f.step) for f in demo))
        _, j, _ = _push_plan(ref)
        axis = _insert_axis(ref, j)
        mem.update(ref=ref, close_index=built["close"], source=built["source"], tries=0, rounds=0,
                   notes="", offset=[0.0, 0.0, 0.0], rot=[0.0, 0.0])
        dref = _demo_reference(demo, j, axis, step0) if axis is not None else None
        if dref is None:
            mem["stage"] = "follow"
            return {"memory": mem, "act": {"tool": "act_follow_demo",
                                           "args": {"ref": ref, "close_index": built["close"]}}}
        mem.update(axis=[axis[0], axis[1], 0.0], k_meas=dref["k"], demo_rel=dref["rel"], edge=dref["edge"],
                   stage="measure", gap=dref["gap"])     # demo gap = fallback if live measurement fails
        mem["notes"] = "demo k%d rel %.4f %.4f %.4f %.4f edge %s n%d" % (
            dref["k"], dref["rel"][0], dref["rel"][1], dref["rel"][2], dref["rel"][3], dref["edge"], dref["count"])
        return {"memory": mem, "act": {"tool": "act_follow_demo",
                                       "args": {"ref": ref, "close_index": built["close"],
                                                "end_index": dref["k"], "settle": 0, "dither": 1}}}
    if stage == "follow":
        mem["stage"] = "push"
        return {"memory": mem, "act": {"tool": "act_push", "args": {"ref": mem["ref"], "extra": 0.03}}}
    if stage == "measure":
        ms = _settled_measures(obs.frames, mem["axis"])
        rounds = int(mem["rounds"] or 0) + 1
        mem["rounds"] = rounds
        if len(ms) < 2:
            mem["notes"] = (mem["notes"] or "") + "|r%d nomeas" % rounds
            done = True
        else:
            c = _correction(ms, mem)
            mem["gap"] = float(np.median([m["uf"] - m["tip"] for m in ms]))
            _, v3 = _axes(mem["axis"])
            mem["notes"] = (mem["notes"] or "") + "|r%d ez%.4f ev%.4f th%.4f ph%.4f n%d" % (
                rounds, c["ez"], c["ev"], c["th"], c["ph"], c["n"])
            small = abs(c["ez"]) < 0.0004 and abs(c["ev"]) < 0.0004 and c["th"] == 0.0 and c["ph"] == 0.0
            done = small or rounds >= 3
            if not small:
                off = mem["offset"]
                mem["offset"] = [off[0] + c["dv"] * v3[0], off[1] + c["dv"] * v3[1], off[2] + c["dz"]]
                mem["rot"] = [mem["rot"][0] + c["th"], mem["rot"][1] + c["ph"]]
            if abs(mem["offset"][2]) > _MAX_OFF or math.hypot(mem["offset"][0], mem["offset"][1]) > _MAX_OFF:
                mem["notes"] += " clamp"
                mem["offset"] = [float(np.clip(x, -_MAX_OFF, _MAX_OFF)) for x in mem["offset"]]
        if not done:
            return {"memory": mem, "act": {"tool": "act_move_to",
                                           "args": {"pose": _target(mem), "grip": -1.0, "settle": 0, "dither": 1}}}
        mem["stage"] = "insert"
        gap = mem["gap"] if mem["gap"] is not None else -1.0
        return {"memory": mem, "act": {"tool": "act_insert",
                                       "args": {"ref": mem["ref"], "start": int(mem["k_meas"]),
                                                "offset": mem["offset"], "rot": mem["rot"], "axis": mem["axis"],
                                                "extra": _INSERT_EXTRA, "gap": float(gap), "probes": _PROBES}}}
    if stage == "insert":
        jam = isinstance(last, str) and '"stalled": true' in last
        if jam and int(mem["tries"] or 0) < 1:
            mem["tries"] = int(mem["tries"] or 0) + 1
            mem["rounds"] = 1       # allow up to two correction rounds on retry
            mem["stage"] = "measure"
            return {"memory": mem, "act": {"tool": "act_retract",
                                           "args": {"axis": mem["axis"], "pose": _target(mem)}}}
        mem["stage"] = "hold"
        return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 40}}}
    mem["stage"] = "hold"
    return {"memory": mem, "act": {"tool": "act_hold", "args": {"steps": 40}}}


def _dither_hold(robot, pose, grip, stats, levels=4, each=5):
    """Hold `pose` while stepping its height over a 1 mm span (depth-quantisation dithering)."""
    for lv in range(int(levels)):
        q = list(pose)
        q[2] = float(pose[2]) + 0.001 * ((lv + 0.5) / levels - 0.5)
        for i in range(int(each)):
            _cmd(robot, q, grip, stats); stats["steps"] += 1
    for i in range(3):
        _cmd(robot, pose, grip, stats); stats["steps"] += 1


def act_follow_demo(robot, ref, close_index, end_index=-1, settle=0, dither=0):
    """Track the demonstrated per-step TCP reference [x,y,z,r,p,y,closed] with a velocity
    lead up to ref[end_index] (whole path if -1), waiting at the grasp pose before closing,
    then hold the last pose for `settle` steps (and a 1 mm height-dither hold if dither)."""
    stats = {"rejected": 0, "last_error": None, "steps": 0, "grasp_wait": 0}
    R = _unwrap_rows([r[:6] for r in ref])
    closed = [r[6] > 0.5 for r in ref]
    n = len(R) if int(end_index) < 0 else min(len(R), int(end_index) + 1)
    f = robot.now()
    cur = np.array([float(v) for v in f.tcp[:6]])
    gap = _pos_err(f, R[0])
    nap = int(min(200, max(0, math.ceil(gap / 0.004))))
    for j in range(nap):
        a = (j + 1.0) / nap
        p = cur.copy()
        p[:3] = (1 - a) * cur[:3] + a * R[0, :3]
        for kk in (3, 4, 5):
            p[kk] = cur[kk] + a * _wrap(R[0, kk] - cur[kk])
        _cmd(robot, p, 1.0, stats); stats["steps"] += 1
    for i in range(n - 1):
        nxt = R[i + 1]
        tgt = nxt + _LEAD * (nxt - R[i])
        grip = -1.0 if closed[i + 1] else 1.0
        if closed[i + 1] and not closed[i]:
            for w in range(40):
                if _pos_err(robot.now(), R[i + 1]) < 0.003:
                    break
                _cmd(robot, R[i + 1], 1.0, stats); stats["grasp_wait"] += 1; stats["steps"] += 1
        _cmd(robot, tgt, grip, stats); stats["steps"] += 1
    last_grip = -1.0 if closed[n - 1] else 1.0
    for i in range(int(max(0, settle))):
        _cmd(robot, R[n - 1], last_grip, stats); stats["steps"] += 1
    if dither:
        _dither_hold(robot, [float(x) for x in R[n - 1]], last_grip, stats)
    f = robot.now()
    stats["final_err"] = _pos_err(f, R[n - 1])
    stats["fingers"] = _finger(f)
    return stats


def act_move_to(robot, pose, grip=-1.0, speed=0.002, settle=10, dither=0):
    """Move the TCP linearly to absolute pose [x,y,z,r,p,y] at `speed` m/step with gripper
    command `grip`, then hold for `settle` steps (plus a 1 mm height-dither hold if dither)."""
    stats = {"rejected": 0, "last_error": None, "steps": 0}
    f = robot.now()
    cur = np.array([float(v) for v in f.tcp[:6]])
    tgt = np.array([float(v) for v in pose[:6]])
    dist = float(np.linalg.norm(tgt[:3] - cur[:3]))
    n = int(min(300, max(1, math.ceil(dist / max(1e-4, speed)))))
    for j in range(n):
        a = (j + 1.0) / n
        p = cur.copy()
        p[:3] = (1 - a) * cur[:3] + a * tgt[:3]
        for kk in (3, 4, 5):
            p[kk] = cur[kk] + a * _wrap(tgt[kk] - cur[kk])
        _cmd(robot, p, grip, stats); stats["steps"] += 1
    for j in range(int(max(0, settle))):
        _cmd(robot, tgt, grip, stats); stats["steps"] += 1
    if dither:
        _dither_hold(robot, [float(x) for x in tgt], grip, stats)
    stats["final_err"] = _pos_err(robot.now(), tgt)
    stats["fingers"] = _finger(robot.now())
    return stats


def _resample_path(P, u3, step):
    """Monotone along-axis resampling of corrected path rows P (N,6): returns (S, rows)."""
    base = P[0, :3]
    S = [0.0]
    rows = [P[0]]
    for i in range(1, len(P)):
        si = float((P[i, :3] - base) @ u3)
        if si > S[-1] + 1e-4:
            S.append(si)
            rows.append(P[i])
    S = np.array(S)
    rows = np.array(rows)
    if len(S) < 2:
        return S, rows
    grid = np.arange(0.0, S[-1] + 1e-9, step)
    out = np.stack([np.interp(grid, S, rows[:, k]) for k in range(6)], 1)
    return grid, out


def _pose_at(G, Q, s, u3):
    """Pose on resampled path at along-axis coordinate s (linear extrapolation beyond the end)."""
    if s <= G[-1]:
        return np.array([float(np.interp(s, G, Q[:, k])) for k in range(6)])
    q = Q[-1].copy()
    q[:3] = q[:3] + u3 * (s - G[-1])
    return q


def _track(robot, G, Q, u3, s0, s1, rate, lag_max, dz, dv, v3, stats):
    """Move along the path from s0 to s1 at `rate` m/step with lateral/vertical shift (dv, dz).
    Returns (reached s, stalled)."""
    n = int(max(1, math.ceil(abs(s1 - s0) / rate)))
    base = _pose_at(G, Q, s0, u3)
    base[:3] = base[:3] + v3 * dv + np.array([0.0, 0.0, dz])
    for i in range(n):
        s = s0 + (s1 - s0) * (i + 1.0) / n
        q = _pose_at(G, Q, s, u3)
        q[:3] = q[:3] + v3 * dv + np.array([0.0, 0.0, dz])
        _cmd(robot, q, -1.0, stats); stats["steps"] += 1
        now = np.asarray(robot.now().tcp[:3], dtype=float)
        got = s0 + float((now - base[:3]) @ u3)
        if s1 > s0 and s - got > lag_max:
            return got, True
    now = np.asarray(robot.now().tcp[:3], dtype=float)
    return s0 + float((now - base[:3]) @ u3), False


def act_insert(robot, ref, start, offset, axis, rot=None, extra=0.02, gap=-1.0,
               probes=None):
    """Insert along the corrected demonstrated path (ref[start:] + world `offset`, re-oriented by
    rot=[about v, about z]) and `extra` m beyond its end.  If `gap` (tip-to-face distance at the
    stand-off, m) is known, the entrance is probed: approach to 4 mm before the face, advance
    slowly; on a jam back off and retry with the next [dz, dv] shift of `probes` (m).  After entry,
    a stall triggers small height adjustments.  Reports entered, stalled, probe used, depth."""
    stats = {"rejected": 0, "last_error": None, "steps": 0, "stalled": False, "entered": False,
             "probe": None, "tried": 0}
    rot = rot or [0.0, 0.0]
    off = [float(offset[0]), float(offset[1]), float(offset[2])]
    u3, v3 = _axes(axis)
    R = _unwrap_rows([r[:6] for r in ref])
    P = np.array([_corrected_pose(R[i], off, rot, axis) for i in range(int(start), len(R))])
    P = _unwrap_rows(P)
    G, Q = _resample_path(P, u3, 0.001)
    if len(G) < 2:
        return stats
    s_end = float(G[-1] + max(0.0, float(extra)))
    f = robot.now()
    s_now = float((np.asarray(f.tcp[:3], dtype=float) - Q[0, :3]) @ u3)
    probes = probes or [[0.0, 0.0]]
    if gap is None or gap <= 0.0:
        probes = [[0.0, 0.0]]
        s_face = 0.0
        s_pre = max(0.0, s_now)
    else:
        s_face = float(gap)
        s_pre = max(0.0, s_face - 0.004)
    # free approach to the pre-entry point
    s_now, _ = _track(robot, G, Q, u3, max(0.0, s_now), s_pre, 0.002, 1.0, 0.0, 0.0, v3, stats)
    entered = False
    dz = dv = 0.0
    for pi in range(len(probes)):
        dz, dv = float(probes[pi][0]), float(probes[pi][1])
        stats["tried"] = pi + 1
        # shift at the pre-entry point
        cur = np.asarray(robot.now().tcp[:6], dtype=float)
        tgt = _pose_at(G, Q, s_pre, u3)
        tgt[:3] = tgt[:3] + v3 * dv + np.array([0.0, 0.0, dz])
        m = int(max(2, math.ceil(float(np.linalg.norm(tgt[:3] - cur[:3])) / 0.0005)))
        for j in range(min(m, 30)):
            a = (j + 1.0) / min(m, 30)
            q = cur.copy()
            q[:3] = (1 - a) * cur[:3] + a * tgt[:3]
            for kk in (3, 4, 5):
                q[kk] = cur[kk] + a * _wrap(tgt[kk] - cur[kk])
            _cmd(robot, q, -1.0, stats); stats["steps"] += 1
        for j in range(2):
            _cmd(robot, tgt, -1.0, stats); stats["steps"] += 1
        if gap is None or gap <= 0.0:
            entered = True
            break
        got, stalled = _track(robot, G, Q, u3, s_pre, s_face + 0.008, 0.001, 0.0025, dz, dv, v3, stats)
        if not stalled:
            entered = True
            stats["probe"] = [dz, dv]
            break
        # back off to the pre-entry point
        _track(robot, G, Q, u3, got, s_pre, 0.002, 1.0, dz, dv, v3, stats)
    stats["entered"] = entered
    if not entered:
        stats["stalled"] = True
        stats["depth"] = 0.0
        return stats
    s_cur = s_face + 0.008 if (gap is not None and gap > 0.0) else s_pre
    adj = [0.0, 0.0003, -0.0003, 0.0006, -0.0006]
    ai = 0
    while s_cur < s_end - 1e-4:
        got, stalled = _track(robot, G, Q, u3, s_cur, s_end, 0.0015, 0.005, dz + adj[ai], dv, v3, stats)
        if not stalled:
            s_cur = s_end
            break
        ai += 1
        if ai >= len(adj):
            stats["stalled"] = True
            s_cur = got
            break
        back = max(s_face, got - 0.003)
        _track(robot, G, Q, u3, got, back, 0.001, 1.0, dz + adj[ai - 1], dv, v3, stats)
        s_cur = back
    hold = _pose_at(G, Q, min(s_cur, s_end), u3)
    hold[:3] = hold[:3] + v3 * dv + np.array([0.0, 0.0, dz + adj[min(ai, len(adj) - 1)]])
    for i in range(15):
        _cmd(robot, hold, -1.0, stats); stats["steps"] += 1
    stats["depth"] = float(s_cur - s_face)
    stats["fingers"] = _finger(robot.now())
    return stats


def act_retract(robot, axis, pose, dist=0.004):
    """After a jam: back off `dist` m against `axis`, then return to the stand-off `pose`
    (gripper closed) and do a height-dither hold for re-measurement."""
    stats = {"rejected": 0, "last_error": None, "steps": 0}
    u3, _ = _axes(axis)
    f = robot.now()
    cur = np.array([float(v) for v in f.tcp[:6]])
    p = cur.copy()
    n = int(max(1, math.ceil(float(dist) / 0.001)))
    for j in range(n):
        p = cur.copy()
        p[:3] = cur[:3] - u3 * float(dist) * (j + 1.0) / n
        _cmd(robot, p, -1.0, stats); stats["steps"] += 1
    tgt = np.array([float(v) for v in pose[:6]])
    m = int(min(200, max(1, math.ceil(float(np.linalg.norm(tgt[:3] - p[:3])) / 0.002))))
    for j in range(m):
        a = (j + 1.0) / m
        q = p.copy()
        q[:3] = (1 - a) * p[:3] + a * tgt[:3]
        for kk in (3, 4, 5):
            q[kk] = p[kk] + a * _wrap(tgt[kk] - p[kk])
        _cmd(robot, q, -1.0, stats); stats["steps"] += 1
    _dither_hold(robot, [float(x) for x in tgt], -1.0, stats)
    stats["fingers"] = _finger(robot.now())
    return stats


def act_push(robot, ref, extra=0.08):
    """Continue the demonstrated final insertion push along the peg axis by
    `extra` metres beyond the demonstrated end (gripper closed), then hold."""
    stats = {"rejected": 0, "last_error": None, "steps": 0}
    R = _unwrap_rows([r[:6] for r in ref])
    d, j, zins = _push_plan(ref)
    last = R[-1].copy()
    ori = R[j, 3:6]
    if d is None:
        for i in range(30):
            _cmd(robot, last, -1.0, stats); stats["steps"] += 1
        stats["pushed"] = 0.0
        return stats
    nstep = int(max(1, math.ceil(extra / _PUSH_STEP)))
    p = list(last)
    for i in range(nstep):
        s = (i + 1.0) * _PUSH_STEP
        p = [last[0] + d[0] * s, last[1] + d[1] * s, zins, ori[0], ori[1], ori[2]]
        _cmd(robot, p, -1.0, stats); stats["steps"] += 1
    for i in range(40):
        _cmd(robot, p, -1.0, stats); stats["steps"] += 1
    stats["pushed"] = extra
    stats["dir"] = d
    return stats


def act_hold(robot, steps=30):
    """Hold the current TCP pose (gripper state from finger width) for `steps` steps."""
    f = robot.now()
    w = _finger(f)
    grip = -1.0 if (w is not None and w < _CLOSE_THR) else 1.0
    p = [float(v) for v in f.tcp[:6]]
    stats = {"rejected": 0, "last_error": None, "steps": 0}
    for j in range(int(max(1, min(200, steps)))):
        _cmd(robot, p, grip, stats); stats["steps"] += 1
    return stats
