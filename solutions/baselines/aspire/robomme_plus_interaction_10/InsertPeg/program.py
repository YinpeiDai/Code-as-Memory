import math

# v09: hole edges refined from raw face points and through-opening rays (sub-mm instead of a 2 mm
# grid), and the insertion is searched with short probes (back 4 mm, shift, push 1 cm past the
# face) on a dense spiral (1, 2, 3 mm rings) around the estimate.
# Failure mode (v08): the opening is barely larger than the peg; 2 mm-grid estimates disagreed by
# ~4 mm and a sparse 1.2 mm cross of retries never entered.
# v08: the hole is located from its full outline (enclosed gap in the face-point grid) in views
# with the peg moved 4 cm sideways, so the peg no longer hides part of the opening.
# Failure mode (v07): the opening seen past the peg was truncated (measured narrower than the
# peg), so the centre estimate was off by more than the clearance and every retry hit the face.
# v07: v06 with the wrist depth attribute fixed (v06 crashed: no .depth on CameraObservation).
# v06: if the bias-corrected replay of the expert's insertion meets the box face instead of the
# hole, back off along the expert path, read the wrist depth, find the hole opening on the face
# (points behind the face plane, ray-traced back onto it) and the in-hand peg, and shift the
# expert's insertion path by (hole centre - peg centre).  Failure mode: in this benchmark the hole
# is not where the expert's peg went (v05: identical hard stop for every sub-mm offset; v04
# paired images: video shows the hole rim at the peg tip, the execution shows plain face).
# v05: the final approach and insertion are replayed in Cartesian space with the measured
# tracking bias removed (commanding the expert's *measured* poses reproduces them minus the
# controller's static sag), with early jam detection and retries from 1.5 cm back along the
# expert path with sub-millimetre perpendicular offsets.
# Failure mode: peg jams 0-6 mm into the insertion although arm state and in-hand peg pose
# match the video (v04 paired wrist images + depth fit), offsets of 2-9 mm were far too coarse.
# v04: v03 + settle before closing + paired wrist-image capture (ours vs video at the same
# frame) to measure the in-hand peg offset + wider perpendicular insertion search (+-3/6 mm).
# Failure mode: peg tip lands on the box face beside the hole (in-hand pose differs from the
# expert's, the expert refined its insert pose with the true peg pose).
# v03: conditioning-video replay, one control step per video frame, plus an insertion search.
# Failure modes addressed:
#  - v02: execute_trajectory waits ~120 steps per segment for a joint convergence that never
#    comes (the native controller tracks the TCP, not the joints) -> replay through step().
#    Static rests of the video are compressed to save steps against the native deadline.
#  - v02: the peg jammed ~3 cm short of the video's final insertion depth -> after the replay,
#    if the TCP is short of the video's final pose along the push direction, retract a little,
#    shift by a small offset perpendicular to the push direction and push again.
# Every pose comes from the conditioning video or the live robot state at runtime.

REPORT = {"version": "v09_refined_hole_spiral_probe", "notes": []}
STATE = {"steps": 0, "ended": False, "emb": None}
HEX = "0123456789abcdef"


def note(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(REPORT["notes"]) < 200:
        REPORT["notes"].append(text[:300])


def r3(v):
    return [round(float(x), 4) for x in v]


def vec7(x):
    try:
        x = x["primary"]
    except Exception:
        pass
    return [float(v) for v in x][:7]


def maxabs(a, b):
    return max(abs(a[i] - b[i]) for i in range(min(len(a), len(b))))


def dist3(a, b):
    return math.sqrt(sum((a[k] - b[k]) ** 2 for k in range(3)))


def dot3(a, b):
    return sum(a[k] * b[k] for k in range(3))


def unit(v):
    n = math.sqrt(sum(x * x for x in v))
    if n < 1e-9:
        return None
    return [x / n for x in v]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return [aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw]


def qconj(q):
    return [q[0], -q[1], -q[2], -q[3]]


def qalign(q, ref):
    """Return q or -q, whichever is closer to ref."""
    if sum(q[i] * ref[i] for i in range(4)) < 0:
        return [-v for v in q]
    return list(q)


def qang(q):
    w = min(1.0, abs(q[0]))
    return 2.0 * math.acos(w)


def qnorm(q):
    n = math.sqrt(sum(v * v for v in q))
    return [v / n for v in q]


def dump_img(rgb, tag, stride):
    try:
        rows = rgb.tolist()
    except Exception:
        return
    parts = []
    for y in range(0, len(rows), stride):
        row = rows[y]
        for x in range(0, len(row), stride):
            p = row[x]
            for ch in range(3):
                v = int(p[ch])
                parts.append(HEX[v // 16] + HEX[v % 16])
    print("IMG", tag, (len(rows) + stride - 1) // stride, (len(rows[0]) + stride - 1) // stride, "".join(parts))


def dump_depth(cam, tag, stride):
    obs = get_observation()
    dep = None
    for nm in ("depth", "depth_m", "depth_image"):
        try:
            if nm == "depth":
                dep = obs.cameras[cam].depth
            elif nm == "depth_m":
                dep = obs.cameras[cam].depth_m
            else:
                dep = obs.cameras[cam].depth_image
            break
        except Exception:
            dep = None
    if dep is None:
        note("no depth attr")
        return
    try:
        rows = dep.tolist()
    except Exception:
        note("depth tolist fail")
        return
    out = []
    for y in range(0, len(rows), stride):
        r = rows[y]
        line = []
        for x in range(0, len(r), stride):
            v = r[x]
            try:
                v = v[0]
            except Exception:
                pass
            line.append(str(int(float(v) * 1000)))
        out.append(",".join(line))
    print("DEP", tag, ";".join(out))


def capture(video, i, tag):
    try:
        obs = get_observation()
        dump_img(obs.cameras["wrist"].rgb, "our_wrist_" + tag, 2)
        dump_img(video[i].cameras["wrist"].rgb, "vid_wrist_" + tag, 2)
        dump_depth("wrist", "our_wrist_" + tag, 4)
        note("captured", tag, "frame", i, "tcp", r3(tcp()))
    except Exception as exc:
        note("capture exc", str(exc)[:120])



def find_hole(pts, cam, s_lo, s_hi, note):
    """pts: list of (s, l, h, wz) points relative to the TCP in a (fwd=du, lat, up) frame.
    cam: (s, l, h) of the camera centre.  The face plane is searched for in [s_lo, s_hi].
    Returns dict with face and hole estimates, or None."""
    bins = {}
    for p in pts:
        s, l, h, wz = p
        if s_lo <= s <= s_hi and wz > 0.004 and abs(l) < 0.15:
            b = int(math.floor(s * 1000.0))
            if b not in bins:
                bins[b] = []
            bins[b].append(h)
    if not bins:
        note("hole: no face candidates")
        return None
    best = None
    for b in bins:
        hs = []
        for bb in (b - 1, b, b + 1):
            if bb in bins:
                hs = hs + bins[bb]
        hs.sort()
        spread = hs[int(0.9 * (len(hs) - 1))] - hs[int(0.1 * (len(hs) - 1))]
        if spread < 0.012:
            continue
        c = len(hs)
        if best is None or c > best[0]:
            best = (c, b)
    if best is None:
        note("hole: no vertical face found")
        return None
    if best[0] < 25:
        note("hole: weak face peak", best)
        return None
    sel = [p[0] for p in pts if abs(p[0] - (best[1] + 0.5) / 1000.0) < 0.0018 and p[3] > 0.004]
    s_face = sum(sel) / len(sel)
    face = [p for p in pts if abs(p[0] - s_face) < 0.0025 and p[3] > 0.003]
    if len(face) < 25:
        note("hole: few face points", len(face))
        return None
    ls = sorted(p[1] for p in face)
    hs = sorted(p[2] for p in face)
    n = len(face)
    lmin = ls[int(0.01 * n)]
    lmax = ls[int(0.99 * n) - 1]
    hmin = hs[int(0.01 * n)]
    hmax = hs[int(0.99 * n) - 1]
    hole = []
    for p in pts:
        s, l, h, wz = p
        if s > s_face + 0.0025 and s < s_face + 0.25 and wz > 0.004:
            ds = s - cam[0]
            if ds <= 1e-6:
                continue
            t = (s_face - cam[0]) / ds
            lq = cam[1] + t * (l - cam[1])
            hq = cam[2] + t * (h - cam[2])
            if lmin + 0.003 < lq < lmax - 0.003 and hmin + 0.002 < hq < hmax - 0.002:
                hole.append((lq, hq))
    res = {"s_face": s_face, "n_face": n, "face_l": (lmin, lmax), "face_h": (hmin, hmax), "n_hole": len(hole)}
    if len(hole) < 6:
        return res
    hl = sorted(q[0] for q in hole)
    hh = sorted(q[1] for q in hole)
    m = len(hole)
    l1 = hl[int(0.02 * m)]
    l2 = hl[int(0.98 * m) - 1] if m > 1 else hl[0]
    h1 = hh[int(0.02 * m)]
    h2 = hh[int(0.98 * m) - 1] if m > 1 else hh[0]
    res.update({"hole_l": (l1, l2), "hole_h": (h1, h2)})
    return res


def find_peg(pts):
    """In-hand peg: horizontal top face just in front of the fingers (s 2-5 cm)."""
    near = [p for p in pts if 0.02 < p[0] < 0.05 and abs(p[1]) < 0.03 and -0.03 < p[2] < 0.02 and p[3] > 0.004]
    if len(near) < 6:
        return None
    hs = sorted(p[2] for p in near)
    htop = hs[len(hs) // 2]
    top = [p for p in near if abs(p[2] - htop) < 0.002]
    ls = sorted(p[1] for p in top)
    l1 = ls[0]
    l2 = ls[-1]
    lc = 0.5 * (l1 + l2)
    half = 0.5 * (l2 - l1)
    # tip: furthest point of the top face, following it forward
    along = [p for p in pts if abs(p[2] - htop) < 0.002 and abs(p[1] - lc) < half + 0.001 and p[0] > 0.02 and p[3] > 0.004]
    along.sort()
    s_tip = 0.05
    for p in along:
        if p[0] <= s_tip + 0.006:
            if p[0] > s_tip:
                s_tip = p[0]
    return {"htop": htop, "l": (l1, l2), "lc": lc, "half": half, "n": len(top), "s_tip": s_tip}


def hole_outline(pts, s_face, exp_l, exp_h, note):
    """Largest enclosed gap in the face-point occupancy grid near (exp_l, exp_h)."""
    face = [p for p in pts if abs(p[0] - s_face) < 0.0025 and p[3] > 0.003]
    if len(face) < 50:
        return None
    cell = 0.002
    cellh = 0.0025
    occ = {}
    lmn = 1e9
    lmx = -1e9
    hmn = 1e9
    hmx = -1e9
    for p in face:
        i = int(math.floor(p[1] / cell))
        j = int(math.floor(p[2] / cellh))
        occ[(i, j)] = 1
        lmn = min(lmn, i)
        lmx = max(lmx, i)
        hmn = min(hmn, j)
        hmx = max(hmx, j)
    reach = 20
    enclosed = {}
    for i in range(lmn + 1, lmx):
        for j in range(hmn + 1, hmx):
            if (i, j) in occ:
                continue
            okl = False
            okr = False
            oku = False
            okd = False
            for k in range(1, reach):
                if not okl and (i - k, j) in occ:
                    okl = True
                if not okr and (i + k, j) in occ:
                    okr = True
                if not oku and (i, j + k) in occ:
                    oku = True
                if not okd and (i, j - k) in occ:
                    okd = True
                if okl and okr and oku and okd:
                    break
            if okl and okr and oku and okd:
                enclosed[(i, j)] = 1
    # connected components
    seen = {}
    comps = []
    for c0 in enclosed:
        if c0 in seen:
            continue
        stack = [c0]
        seen[c0] = 1
        comp = []
        while stack:
            c = stack.pop()
            comp.append(c)
            for dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (c[0] + dc[0], c[1] + dc[1])
                if nb in enclosed and nb not in seen:
                    seen[nb] = 1
                    stack.append(nb)
        comps.append(comp)
    best = None
    for comp in comps:
        if len(comp) < 20:
            continue
        il = [c[0] for c in comp]
        jh = [c[1] for c in comp]
        l1 = (min(il)) * cell
        l2 = (max(il) + 1) * cell
        h1 = (min(jh)) * cellh
        h2 = (max(jh) + 1) * cellh
        cl = 0.5 * (l1 + l2)
        ch = 0.5 * (h1 + h2)
        dist = math.sqrt((cl - exp_l) ** 2 + (ch - exp_h) ** 2)
        note("gap comp n", len(comp), "l", round(l1, 4), round(l2, 4), "h", round(h1, 4), round(h2, 4), "dist", round(dist, 4))
        score = len(comp) - 10000.0 * dist
        if best is None or score > best[0]:
            best = (score, cl, ch, l2 - l1, h2 - h1, len(comp))
    return best


def hole_refine(pts, crel, s_face, box, note):
    """Refine a rough hole bbox (l1, l2, h1, h2) on the face plane s=s_face using face points
    bordering the gap and camera rays that pass through the opening."""
    l1, l2, h1, h2 = box
    lc = 0.5 * (l1 + l2)
    hc = 0.5 * (h1 + h2)
    face = []
    inner = []
    for p in pts:
        s, l, h, wz = p
        if wz <= 0.003:
            continue
        if abs(s - s_face) < 0.0025:
            face.append((l, h))
        elif s > s_face + 0.0025 and s < s_face + 0.25:
            ds = s - crel[0]
            if ds <= 1e-6:
                continue
            t = (s_face - crel[0]) / ds
            lq = crel[1] + t * (l - crel[1])
            hq = crel[2] + t * (h - crel[2])
            if l1 - 0.004 < lq < l2 + 0.004 and h1 - 0.004 < hq < h2 + 0.004:
                inner.append((lq, hq))
    mh = 0.25 * (h2 - h1)
    ml = 0.25 * (l2 - l1)
    def edge(face_vals, inner_vals, side):
        # side -1: lower edge (face max below, inner min); +1: upper edge (face min above, inner max)
        fv = None
        iv = None
        if face_vals:
            fv = max(face_vals) if side < 0 else min(face_vals)
        if inner_vals:
            iv = min(inner_vals) if side < 0 else max(inner_vals)
        if fv is not None and iv is not None:
            return 0.5 * (fv + iv)
        if fv is not None:
            return fv
        return iv
    band_h = [q for q in face if hc - mh < q[1] < hc + mh]
    band_l = [q for q in face if lc - ml < q[0] < lc + ml]
    in_h = [q for q in inner if hc - mh < q[1] < hc + mh]
    in_l = [q for q in inner if lc - ml < q[0] < lc + ml]
    left = edge([q[0] for q in band_h if l1 - 0.006 < q[0] < lc], [q[0] for q in in_h], -1)
    right = edge([q[0] for q in band_h if lc < q[0] < l2 + 0.006], [q[0] for q in in_h], 1)
    bottom = edge([q[1] for q in band_l if h1 - 0.006 < q[1] < hc], [q[1] for q in in_l], -1)
    top = edge([q[1] for q in band_l if hc < q[1] < h2 + 0.006], [q[1] for q in in_l], 1)
    note("refine edges l", left, right, "h", bottom, "top", top, "n face", len(face), "n inner", len(inner))
    if left is None or right is None or top is None:
        return None
    width = right - left
    if bottom is None:
        bottom = top - width
    return {"lc": 0.5 * (left + right), "hc": 0.5 * (bottom + top), "w": width, "hgt": top - bottom,
            "hc_top": top - 0.5 * width}


def qmat(q):
    w, x, y, z = qnorm(q)
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def wrist_points(du, lat, stride):
    obs = get_observation()
    cam = obs.cameras["wrist"]
    dep = None
    for nm in ("depth_m", "depth_image", "depth"):
        try:
            if nm == "depth_m":
                dep = cam.depth_m
            elif nm == "depth_image":
                dep = cam.depth_image
            else:
                dep = cam.depth
            break
        except Exception:
            dep = None
    if dep is None:
        note("no depth attribute on wrist camera")
        return [], (0.0, 0.0, 0.0)
    dep = dep.tolist()
    K = cam.intrinsics
    fx = float(K[0][0])
    fy = float(K[1][1])
    cx = float(K[0][2])
    cy = float(K[1][2])
    C = [float(v) for v in cam.camera_pose.position]
    Rm = qmat([float(v) for v in cam.camera_pose.quaternion_wxyz])
    T = tcp()
    pts = []
    for v in range(0, len(dep), stride):
        row = dep[v]
        for u in range(0, len(row), stride):
            z = row[u]
            try:
                z = float(z[0])
            except Exception:
                z = float(z)
            if not (0.01 < z < 2.0):
                continue
            X = (u + 0.5 - cx) / fx * z
            Y = (v + 0.5 - cy) / fy * z
            w0 = Rm[0][0] * X + Rm[0][1] * Y + Rm[0][2] * z + C[0] - T[0]
            w1 = Rm[1][0] * X + Rm[1][1] * Y + Rm[1][2] * z + C[1] - T[1]
            w2 = Rm[2][0] * X + Rm[2][1] * Y + Rm[2][2] * z + C[2] - T[2]
            pts.append((w0 * du[0] + w1 * du[1] + w2 * du[2], w0 * lat[0] + w1 * lat[1] + w2 * lat[2], w2, w2 + T[2]))
    d = [C[k] - T[k] for k in range(3)]
    crel = (dot3(d, du), dot3(d, lat), d[2])
    return pts, crel


def tcp():
    ee = get_robot_state().end_effector_poses["primary"]
    return [float(v) for v in ee.position]


def joints():
    return vec7(get_robot_state().joint_positions)


def gripper():
    return float(get_robot_state().gripper_positions["primary"])


def step_to(target, grip):
    if STATE["ended"]:
        return False
    try:
        res = step(RobotAction({"primary": ArmCommand("joint_position", [float(v) for v in target], float(grip),
                                                      embodiment=STATE["emb"])}))
    except Exception as exc:
        note("step exception", str(exc)[:200])
        STATE["ended"] = True
        return False
    try:
        if not res.ok:
            note("step not ok", str(res.error)[:200])
            STATE["ended"] = True
            return False
    except Exception:
        pass
    STATE["steps"] += 1
    try:
        if res.terminated or res.truncated:
            STATE["ended"] = True
            note("episode ended at step", STATE["steps"], "terminated", res.terminated, "truncated", res.truncated)
    except Exception:
        pass
    return not STATE["ended"]


def lerp_joints(a, b, t):
    return [a[i] + (b[i] - a[i]) * t for i in range(7)]


def move_lin(target_j, grip, nsteps, start_j=None):
    a = start_j if start_j is not None else joints()
    nsteps = max(1, int(nsteps))
    for k in range(1, nsteps + 1):
        if not step_to(lerp_joints(a, target_j, k / float(nsteps)), grip):
            return False
    return True


def ik(pos, quat, seed):
    try:
        res = solve_ik(Pose([float(v) for v in pos], qnorm(quat), "robot_base"), seed_joints=seed)
    except Exception as exc:
        note("ik exception", str(exc)[:160])
        return None
    if not res.ok:
        return None
    return vec7(res.joint_positions)


def run():
    ctx = get_task_context()
    note("language:", ctx.language)
    st = get_robot_state()
    STATE["emb"] = st.embodiment
    cur = vec7(st.joint_positions)

    video = cam_robomme.get_conditioning_video()
    n = len(video)
    J = []
    G = []
    P = []
    Q = []
    for i in range(n):
        rs = video[i].robot_state
        J.append(vec7(rs.joint_positions))
        G.append(float(rs.gripper_positions["primary"]))
        ee = rs.end_effector_poses["primary"]
        P.append([float(v) for v in ee.position])
        Q.append([float(v) for v in ee.quaternion_wxyz])
    note("video frames", n, "start match", round(maxabs(J[0], cur), 4))
    for i in range(0, n, 4):
        print("VID", i, r3(P[i]), round(G[i], 3))

    obs = get_observation()
    for cam in ("front", "wrist"):
        try:
            A = obs.cameras[cam].rgb.tolist()
            B = video[0].cameras[cam].rgb.tolist()
            tot = 0
            big = 0
            cnt = 0
            for y in range(0, len(A), 4):
                for x in range(0, len(A[0]), 4):
                    for ch in range(3):
                        dd = abs(int(A[y][x][ch]) - int(B[y][x][ch]))
                        tot += dd
                        cnt += 1
                        if dd > 30:
                            big += 1
            note("start-scene diff", cam, "mean", round(tot / float(cnt), 3), "n>30", big)
            REPORT["scene_diff_" + cam] = round(tot / float(cnt), 3)
        except Exception as exc:
            note("diff exc", str(exc)[:100])

    # gripper close frame: first frame where the measured jaw starts dropping
    c = None
    for i in range(1, n):
        if G[i] < G[0] - 0.05:
            c = i - 1
            break
    if c is None:
        REPORT["status"] = "no gripper close in video"
        return
    e = n - 1
    # end of motion: last frame that differs from the final frame
    while e > c + 1 and dist3(P[e - 1], P[n - 1]) < 0.0005 and maxabs(J[e - 1], J[n - 1]) < 0.002:
        e -= 1
    note("close idx", c, "motion end idx", e, "of", n - 1)
    REPORT["close_idx"] = c
    REPORT["end_idx"] = e

    # frame schedule: compress static rests (keep a hold after the close)
    sched = []
    rest_run = 0
    for i in range(1, e + 1):
        moving = maxabs(J[i], J[i - 1]) > 0.0004 or dist3(P[i], P[i - 1]) > 0.0002 or abs(G[i] - G[i - 1]) > 0.003
        if c < i <= c + 14:
            moving = True  # let the grasp settle exactly as long as the video's close took
        if moving:
            rest_run = 0
        else:
            rest_run += 1
        if rest_run <= 4:
            sched.append(i)
    note("schedule frames", len(sched), "of", e)

    zend0 = P[e][2]
    ia0 = e
    while ia0 > c and abs(P[ia0][2] - zend0) < 0.006:
        ia0 -= 1
    f_pre = ia0 + 1
    note("final descent ends at frame", f_pre)
    REPORT["f_pre"] = f_pre

    # joint replay up to the end of the final descent
    for i in sched:
        if i > f_pre:
            break
        g = 1.0 if i <= c else 0.0
        if i == c + 1:
            for k in range(12):
                if dist3(tcp(), P[c]) < 0.0008:
                    break
                if not step_to(J[c], 1.0):
                    break
            note("pre-close tcp err", round(dist3(tcp(), P[c]), 4))
        if not step_to(J[i], g):
            break
    for k in range(6):
        if not step_to(J[f_pre], 0.0):
            break
    st = get_robot_state().end_effector_poses["primary"]
    pa = [float(v) for v in st.position]
    qa = qnorm([float(v) for v in st.quaternion_wxyz])
    bias = [P[f_pre][k] - pa[k] for k in range(3)]
    qb = qnorm(qmul(qalign(Q[f_pre], qa), qconj(qa)))
    note("tracking bias at pre-insert (mm)", [round(1000 * v, 2) for v in bias], "rot deg",
         round(math.degrees(qang(qb)), 3), "steps", STATE["steps"])
    REPORT["bias_mm"] = [round(1000 * v, 2) for v in bias]

    du = unit([P[e][0] - P[f_pre][0], P[e][1] - P[f_pre][1], 0.0])
    if du is None:
        REPORT["status"] = "no push segment"
        return
    up = [0.0, 0.0, 1.0]
    lat = unit(cross(du, up))
    pf = P[e]

    # frames of the final segment (compress static rests)
    seg = []
    rr = 0
    for i in range(f_pre + 1, e + 1):
        if dist3(P[i], P[i - 1]) > 0.0002 or qang(qmul(qalign(Q[i], Q[i - 1]), qconj(Q[i - 1]))) > 0.001:
            rr = 0
        else:
            rr += 1
        if rr <= 3:
            seg.append(i)
    STATE["seed"] = joints()

    def target_at(i, off):
        pos = [P[i][k] + bias[k] + off[0] * up[k] + off[1] * lat[k] for k in range(3)]
        q = qnorm(qmul(qb, Q[i]))
        return pos, q

    def cart_replay(k0, off):
        """Command the expert's final path (bias corrected, offset) from frame k0. Returns jam frame or None."""
        hist = []
        for i in seg:
            if i < k0:
                continue
            pos, q = target_at(i, off)
            sol = ik(pos, q, STATE["seed"])
            if sol is None:
                continue
            STATE["seed"] = sol
            if not step_to(sol, 0.0):
                return i
            now = tcp()
            ref = [P[i][k] + off[0] * up[k] + off[1] * lat[k] for k in range(3)]
            hist.append(ref)
            if len(hist) > 5:
                hist.pop(0)
            if len(hist) >= 4 and min(dist3(now, h) for h in hist) > 0.004:
                return i
        pos, q = target_at(e, off)
        sol = ik([pos[k] + 0.006 * du[k] for k in range(3)], q, STATE["seed"])
        if sol is not None:
            STATE["seed"] = sol
            for k in range(8):
                if not step_to(sol, 0.0):
                    break
        return None

    def deficit():
        now = tcp()
        return dot3([pf[k] - now[k] for k in range(3)], du)

    def retreat_to(dist_back, ref_frame, off):
        kb = ref_frame
        while kb > f_pre + 1 and dist3(P[kb], P[ref_frame]) < dist_back:
            kb -= 1
        pos, q = target_at(kb, off)
        sol = ik(pos, q, STATE["seed"])
        if sol is None:
            note("retreat ik fail")
            return None
        move_lin(sol, 0.0, 10)
        for k in range(4):
            step_to(sol, 0.0)
        STATE["seed"] = sol
        return kb

    def look(tag):
        pts, crel = wrist_points(du, lat, 2)
        peg = find_peg(pts)
        if peg is None:
            note(tag, "peg not found", len(pts))
            return None
        res = find_hole(pts, crel, peg["s_tip"] - 0.004, peg["s_tip"] + 0.12, note)
        note(tag, "peg htop", round(peg["htop"], 4), "half", round(peg["half"], 4), "lc", round(peg["lc"], 4),
             "s_tip", round(peg["s_tip"], 4), "n", peg["n"])
        note(tag, "face/hole", str(res)[:400])
        return (peg, res)

    tries = 0
    k0 = f_pre + 1
    jam = cart_replay(k0, (0.0, 0.0))
    tries += 1
    dfc = deficit()
    note("replay insertion: jam frame", jam, "deficit", round(dfc, 4), "tcp", r3(tcp()), "steps", STATE["steps"])
    REPORT["first_deficit"] = round(dfc, 4)
    off = (0.0, 0.0)
    if not (jam is None and dfc < 0.005) and not STATE["ended"]:
        ref = jam if jam is not None else e
        cands = []
        refined = []
        t_face = dfc
        kb = retreat_to(0.025, ref, (0.0, 0.0))
        peg0 = None
        if kb is not None and not STATE["ended"]:
            try:
                pts, crel = wrist_points(du, lat, 2)
                peg0 = find_peg(pts)
                if peg0 is not None:
                    res0 = find_hole(pts, crel, peg0["s_tip"] - 0.004, peg0["s_tip"] + 0.12, note)
                    note("centre view peg", round(peg0["htop"], 4), round(peg0["half"], 4), round(peg0["lc"], 4),
                         "face/hole", str(res0)[:300])
            except Exception as exc:
                note("centre view exception", str(exc)[:200])
        if peg0 is not None:
            pc_l = peg0["lc"]
            pc_h = peg0["htop"] - peg0["half"]
            for shift in (0.04, -0.04):
                if STATE["ended"]:
                    break
                kb = retreat_to(0.025, ref, (0.0, shift))
                if kb is None:
                    continue
                try:
                    pts, crel = wrist_points(du, lat, 1)
                    peg = find_peg(pts)
                    s_lo = (peg["s_tip"] if peg is not None else peg0["s_tip"]) - 0.004
                    res = find_hole(pts, crel, s_lo, s_lo + 0.12, note)
                    if res is None:
                        continue
                    best = hole_outline(pts, res["s_face"], pc_l - shift, pc_h, note)
                    note("side view", shift, "s_face", round(res["s_face"], 4), "outline", str(best)[:200])
                    if best is not None:
                        score, cl, ch, wl, wh, n = best
                        ref2 = hole_refine(pts, crel, res["s_face"], (cl - 0.5 * wl, cl + 0.5 * wl, ch - 0.5 * wh, ch + 0.5 * wh), note)
                        if ref2 is not None and 2.0 * peg0["half"] - 0.002 < ref2["w"] < 2.0 * peg0["half"] + 0.012:
                            refined.append((ref2["hc_top"] - pc_h, ref2["lc"] + shift - pc_l, ref2["w"]))
                            note("refined hole offset up/lat mm", round(1000 * (ref2["hc_top"] - pc_h), 2),
                                 round(1000 * (ref2["lc"] + shift - pc_l), 2), "width mm", round(1000 * ref2["w"], 2))
                        ok = 2.0 * peg0["half"] - 0.001 < wl < 2.0 * peg0["half"] + 0.015 and \
                            2.0 * peg0["half"] - 0.001 < wh < 2.0 * peg0["half"] + 0.015
                        cands.append((1 if ok else 0, n, ch - pc_h, cl + shift - pc_l, wl, kb))
                        note("hole outline width", round(wl, 4), "height", round(wh, 4), "ok", ok,
                             "offset up/lat mm", round(1000 * (ch - pc_h), 1), round(1000 * (cl + shift - pc_l), 1))
                except Exception as exc:
                    note("side view exception", str(exc)[:200])
        if refined:
            off = (sum(r[0] for r in refined) / len(refined), sum(r[1] for r in refined) / len(refined))
            REPORT["hole_offset_mm"] = [round(1000 * off[0], 2), round(1000 * off[1], 2)]
            REPORT["hole_width_mm"] = round(1000 * refined[0][2], 2)
            note("using refined offset", REPORT["hole_offset_mm"], "from", len(refined), "views")
            if abs(off[0]) > 0.05 or abs(off[1]) > 0.06:
                note("implausible hole offset; ignoring")
                off = (0.0, 0.0)
        elif cands:
            cands.sort()
            best = cands[-1]
            off = (best[2], best[3])
            REPORT["hole_offset_mm"] = [round(1000 * off[0], 1), round(1000 * off[1], 1)]
            REPORT["hole_width_mm"] = round(1000 * best[4], 1)
            if abs(off[0]) > 0.05 or abs(off[1]) > 0.06:
                note("implausible hole offset; ignoring")
                off = (0.0, 0.0)
        else:
            note("no hole found; keeping expert path")
        # insertion line: the expert's last 3 cm of motion
        kq = e
        while kq > f_pre + 1 and dist3(P[kq], P[e]) < 0.03:
            kq -= 1
        dins = unit([P[e][k] - P[kq][k] for k in range(3)])
        if dins is None:
            dins = du
        qfin = qnorm(qmul(qb, Q[e]))

        def pose_t(t, o):
            return [P[e][k] + bias[k] + o[0] * up[k] + o[1] * lat[k] - t * dins[k] for k in range(3)]

        def go(pos, n):
            sol = ik(pos, qfin, STATE["seed"])
            if sol is None:
                return False
            STATE["seed"] = sol
            move_lin(sol, 0.0, n)
            return True

        def dfc_ins():
            now = tcp()
            return dot3([P[e][k] + bias[k] - now[k] for k in range(3)], dins)

        rings = [(0.0, 0.0)]
        for rad in (0.001, 0.002, 0.003):
            for kk in range(8):
                ang = kk * math.pi / 4.0
                rings.append((rad * math.sin(ang), rad * math.cos(ang)))
        note("probe start: t_face", round(t_face, 4), "offset", [round(1000 * v, 2) for v in off])
        prev = (0.0, 0.0)
        entered = False
        for dlt in rings:
            if STATE["ended"] or STATE["steps"] > 1440:
                break
            o2 = (off[0] + dlt[0], off[1] + dlt[1])
            tries += 1
            if not go(pose_t(t_face + 0.005, prev), 4):
                continue
            if not go(pose_t(t_face + 0.005, o2), 3):
                continue
            t = t_face + 0.004
            while t > t_face - 0.010 and not STATE["ended"]:
                t -= 0.001
                sol = ik(pose_t(t, o2), qfin, STATE["seed"])
                if sol is None:
                    break
                STATE["seed"] = sol
                step_to(sol, 0.0)
            step_to(STATE["seed"], 0.0)
            step_to(STATE["seed"], 0.0)
            d_now = dfc_ins()
            prev = o2
            note("probe", tries, "offset mm", [round(1000 * v, 2) for v in o2], "deficit", round(d_now, 4),
                 "steps", STATE["steps"])
            if d_now < t_face - 0.003:
                entered = True
                note("peg entered the hole at offset", [round(1000 * v, 2) for v in o2])
                REPORT["entered_offset_mm"] = [round(1000 * v, 2) for v in o2]
                while t > -0.005 and not STATE["ended"]:
                    t -= 0.0012
                    sol = ik(pose_t(t, o2), qfin, STATE["seed"])
                    if sol is None:
                        break
                    STATE["seed"] = sol
                    step_to(sol, 0.0)
                for k in range(8):
                    step_to(STATE["seed"], 0.0)
                note("after insertion deficit", round(dfc_ins(), 4), "steps", STATE["steps"])
                break
        REPORT["entered"] = entered
    REPORT["tries"] = tries
    REPORT["final_deficit"] = round(deficit(), 4)
    if not STATE["ended"]:
        jh = STATE["seed"]
        for k in range(10):
            if not step_to(jh, 0.0):
                break
    note("final tcp", r3(tcp()), "deficit", round(deficit(), 4), "steps", STATE["steps"], "ended", STATE["ended"])
    try:
        obs = get_observation()
        dump_img(obs.cameras["wrist"].rgb, "final_wrist", 2)
    except Exception:
        pass
    REPORT["status"] = "done"


try:
    run()
except Exception as exc:
    REPORT["status"] = "exception"
    REPORT["error"] = str(exc)[:300]
    print("program exception", str(exc)[:300])

REPORT["steps"] = STATE["steps"]
result = REPORT
