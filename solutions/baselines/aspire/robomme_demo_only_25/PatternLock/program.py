import math

# PatternLock: watch the conditioning video (the stick traces a path over a
# button grid), then retrace the same path with the stick.
#
# Decoding, in order of preference:
#   A. robot states recorded in the conditioning video (joints and/or EE poses)
#      -> replay the demonstrated stick path through dense keyframes.
#   B. front-camera RGB only -> order in which buttons turn red, each button
#      lifted to 3D through the current depth (mask_to_point_cloud), then a
#      Cartesian walk at the current stick height.
# Every pose/pixel used comes from the runtime video / observation.

ARM = "primary"
FRONT = "front"
notes = []


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(notes) < 400:
        notes.append(text[:300])


def short(v, n=200):
    try:
        return str(v)[:n]
    except Exception:
        return "<unprintable>"


# ----------------------------------------------------------------- generic access
def as_list(v):
    if v is None:
        return None
    try:
        n = len(v)
    except Exception:
        return None
    out = []
    try:
        for i in range(n):
            out.append(v[i])
    except Exception:
        return None
    return out


def floats(v):
    if v is None:
        return None
    try:
        v = v.tolist()
    except Exception:
        pass
    try:
        out = [float(x) for x in v]
    except Exception:
        return None
    for x in out:
        if x != x or abs(x) > 1e6:
            return None
    return out


def keys_of(v):
    try:
        return [k for k in v.keys()]
    except Exception:
        return None


def item(v, key):
    try:
        return v[key]
    except Exception:
        return None


def arm_entry(v):
    """A per-arm mapping or the value itself."""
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
    """Position xyz from a Pose, a mapping, or a flat vector."""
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


def robot_state_of(f):
    for k in ("robot_state", "state", "robot"):
        try:
            if k == "robot_state":
                v = f.robot_state
            elif k == "state":
                v = f.state
            else:
                v = f.robot
            if v is not None:
                return v
        except Exception:
            pass
        v = item(f, k)
        if v is not None:
            return v
    return None


def joints_from(src, n_joints):
    if src is None:
        return None
    cands = []
    try:
        cands.append(src.joint_positions)
    except Exception:
        pass
    for k in ("joint_positions", "joints", "qpos", "joint_position", "joint_states"):
        r = item(src, k)
        if r is not None:
            cands.append(r)
    for c in cands:
        q = floats(arm_entry(c))
        if q is None:
            q = floats(c)
        if q is not None and len(q) >= n_joints:
            return q[:n_joints]
    return None


def ee_from(src):
    """(position, quaternion or None) from a state-like or dict-like source."""
    if src is None:
        return None
    cands = []
    try:
        cands.append(src.end_effector_poses)
    except Exception:
        pass
    try:
        cands.append(src.end_effector_pose)
    except Exception:
        pass
    for k in ("end_effector_poses", "end_effector_pose", "ee_pose", "eef_pose",
              "tcp_pose", "tcp", "tcp_position", "eef_pos", "ee_position"):
        r = item(src, k)
        if r is not None:
            cands.append(r)
    for c in cands:
        e = arm_entry(c)
        p = pos_of(e)
        if p is None:
            p = pos_of(c)
            e = c
        if p is not None:
            return (p, quat_of(e))
    return None


def frame_joints(f, n_joints):
    q = joints_from(robot_state_of(f), n_joints)
    if q is None:
        q = joints_from(f, n_joints)
    return q


def frame_ee(f):
    e = ee_from(robot_state_of(f))
    if e is None:
        e = ee_from(f)
    return e


def image_shape(img):
    try:
        s = [int(x) for x in img.shape]
        return s
    except Exception:
        pass
    try:
        return [len(img), len(img[0]), len(img[0][0])]
    except Exception:
        return None


def is_rgb(img):
    s = image_shape(img)
    return s is not None and len(s) == 3 and s[2] >= 3 and s[0] >= 16 and s[1] >= 16


def rgb_of_camera(c):
    if c is None:
        return None
    for k in ("rgb", "image", "color"):
        try:
            if k == "rgb":
                v = c.rgb
            elif k == "image":
                v = c.image
            else:
                v = c.color
            if v is not None and is_rgb(v):
                return v
        except Exception:
            pass
        v = item(c, k)
        if v is not None and is_rgb(v):
            return v
    if is_rgb(c):
        return c
    return None


def frame_rgb(f, cam):
    holders = []
    try:
        holders.append(f.cameras)
    except Exception:
        pass
    try:
        holders.append(f.images)
    except Exception:
        pass
    for k in ("cameras", "images", "rgb"):
        r = item(f, k)
        if r is not None:
            holders.append(r)
    for h in holders:
        img = rgb_of_camera(item(h, cam))
        if img is not None:
            return img
    for k in (cam + "_rgb", cam + "_image", cam):
        img = rgb_of_camera(item(f, k))
        if img is not None:
            return img
    if is_rgb(f):
        return f
    return None


def resolve_frames(video):
    """Return a list of per-frame objects from whatever the video container is."""
    cands = []
    for k in ("frames", "observations", "steps", "obs"):
        try:
            if k == "frames":
                cands.append(video.frames)
            elif k == "observations":
                cands.append(video.observations)
            elif k == "steps":
                cands.append(video.steps)
            else:
                cands.append(video.obs)
        except Exception:
            pass
        r = item(video, k)
        if r is not None:
            cands.append(r)
    cands.append(video)
    for c in cands:
        lst = as_list(c)
        if lst is not None and len(lst) >= 2:
            return lst
    # columnar mapping: {field: sequence over time}
    ks = keys_of(video)
    if ks:
        cols = {}
        n = None
        for k in ks:
            seq = as_list(item(video, k))
            if seq is not None and len(seq) >= 2:
                cols[k] = seq
                if n is None or len(seq) > n:
                    n = len(seq)
        if cols and n:
            out = []
            for i in range(n):
                d = {}
                for k in cols:
                    if len(cols[k]) == n:
                        d[k] = cols[k][i]
                out.append(d)
            # camera-keyed nested mapping, e.g. {"front": {"rgb": [...]}}
            return out
    return None


# ----------------------------------------------------------------- geometry utils
def dist(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(min(len(a), len(b)))))


def maxabs(a, b):
    return max(abs(a[i] - b[i]) for i in range(min(len(a), len(b))))


def point_seg_dist(p, a, b, metric):
    ab = [b[i] - a[i] for i in range(len(a))]
    ap = [p[i] - a[i] for i in range(len(a))]
    den = sum(x * x for x in ab)
    t = 0.0
    if den > 1e-12:
        t = sum(ab[i] * ap[i] for i in range(len(a))) / den
        t = max(0.0, min(1.0, t))
    proj = [a[i] + t * ab[i] for i in range(len(a))]
    return metric(p, proj)


def douglas_peucker(pts, tol, metric):
    keep = set([0, len(pts) - 1])
    stack = [(0, len(pts) - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo < 2:
            continue
        best = -1.0
        bi = -1
        for i in range(lo + 1, hi):
            d = point_seg_dist(pts[i], pts[lo], pts[hi], metric)
            if d > best:
                best = d
                bi = i
        if best > tol:
            keep.add(bi)
            stack.append((lo, bi))
            stack.append((bi, hi))
    return sorted(keep)


def select_keyframes(pts, metric, corner_tol, spacing):
    """Corners (DP) + low-speed dwell points + fixed path spacing + last."""
    n = len(pts)
    keep = set(douglas_peucker(pts, corner_tol, metric))
    sp = [0.0] + [metric(pts[i], pts[i - 1]) for i in range(1, n)]
    vmax = max(sp) if sp else 0.0
    for i in range(1, n - 1):
        if sp[i] <= sp[i - 1] and sp[i] <= sp[i + 1] and sp[i] < 0.3 * vmax:
            # dwell: keep only if it is away from the previous kept point
            keep.add(i)
    acc = 0.0
    for i in range(1, n):
        acc += sp[i]
        if acc >= spacing:
            keep.add(i)
            acc = 0.0
    keep.add(n - 1)
    ks = sorted(keep)
    # drop keyframes that do not move (dwell duplicates)
    out = [ks[0]]
    for i in ks[1:]:
        if metric(pts[i], pts[out[-1]]) > 0.15 * spacing or i == ks[-1]:
            out.append(i)
    return out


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


def servo_joints(target, tol=0.01, max_steps=60):
    try:
        r = move_to_joints(list(target), tolerance=tol, max_steps=max_steps)
    except Exception as exc:
        log("move_to_joints raised", short(exc))
        return False, 0
    ok = False
    steps = 0
    try:
        ok = bool(r.ok)
    except Exception:
        pass
    try:
        steps = int(r.steps_executed)
    except Exception:
        pass
    return ok, steps


def make_pose(pos, quat, frame):
    return Pose(position=list(pos), quaternion_wxyz=list(quat), frame=frame)


def reach_pose(pos, quat, frame, seed):
    """IK to a pose then joint servo; falls back to move_to_pose."""
    pose = make_pose(pos, quat, frame)
    q = None
    try:
        if seed is not None:
            ik = solve_ik(pose, seed_joints=list(seed))
        else:
            ik = solve_ik(pose)
        if ik.ok:
            q = floats(ik.joint_positions)
            if q is None:
                q = floats(arm_entry(ik.joint_positions))
    except Exception as exc:
        log("solve_ik raised", short(exc))
    if q is not None:
        ok, steps = servo_joints(q, 0.01, 60)
        if not ok:
            ok, s2 = servo_joints(q, 0.015, 40)
            steps += s2
        return ok, steps, q
    try:
        r = move_to_pose(pose, tolerance=0.01, max_steps=120)
        st, qc, eep = current_state()
        return bool(r.ok), int(r.steps_executed), qc
    except Exception as exc:
        log("move_to_pose raised", short(exc))
    return False, 0, seed


# ----------------------------------------------------------------- red-button decode
def red_pixels(img):
    """List of (row, col) of saturated red pixels."""
    try:
        r = img[:, :, 0]
        g = img[:, :, 1]
        b = img[:, :, 2]
        m = (r > 150) & (g < 60) & (b < 60)
        nz = m.nonzero()
        rows = [int(x) for x in nz[0].tolist()]
        cols = [int(x) for x in nz[1].tolist()]
        return list(zip(rows, cols))
    except Exception:
        pass
    try:
        data = img.tolist()
    except Exception:
        data = img
    out = []
    h = len(data)
    for y in range(h):
        row = data[y]
        for x in range(len(row)):
            px = row[x]
            if px[0] > 150 and px[1] < 60 and px[2] < 60:
                out.append((y, x))
    return out


def clusters(pix):
    """8-connected components -> list of (row, col, size, pixels)."""
    left = set(pix)
    out = []
    while left:
        seed = left.pop()
        comp = [seed]
        stack = [seed]
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nb = (y + dy, x + dx)
                    if nb in left:
                        left.discard(nb)
                        comp.append(nb)
                        stack.append(nb)
        cy = sum(p[0] for p in comp) / float(len(comp))
        cx = sum(p[1] for p in comp) / float(len(comp))
        out.append((cy, cx, len(comp), comp))
    return out


def decode_red_sequence(images, min_px=5, sep_px=6.0):
    seq = []  # [cy, cx, best_size]
    for img in images:
        for c in clusters(red_pixels(img)):
            if c[2] < min_px:
                continue
            hit = -1
            for j in range(len(seq)):
                if (seq[j][0] - c[0]) ** 2 + (seq[j][1] - c[1]) ** 2 <= sep_px * sep_px:
                    hit = j
                    break
            if hit < 0:
                seq.append([c[0], c[1], c[2]])
            elif c[2] > seq[hit][2]:
                seq[hit] = [c[0], c[1], c[2]]
    return seq


# ----------------------------------------------------------------- 3D lifting
def cloud_points(pc):
    pts = None
    try:
        pts = pc.points
    except Exception:
        pts = item(pc, "points")
    if pts is None:
        return []
    try:
        pts = pts.tolist()
    except Exception:
        pass
    out = []
    try:
        for p in pts:
            q = floats(p)
            if q is not None and len(q) >= 3:
                out.append(q[:3])
    except Exception:
        return []
    return out


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return None
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def is_button_top(px):
    """Flat-shaded button face: red, or bright low-saturation grey/white."""
    if px is None:
        return False
    if px[0] > 150 and px[1] < 60 and px[2] < 60:
        return True
    lo = min(px)
    hi = max(px)
    return hi - lo <= 6 and lo >= 140


def lift_by_sam(cy, cx, frame):
    try:
        seg = segment_points(FRONT, [[int(round(cx)), int(round(cy))]])
        cand = seg.segmentations[0]
        pc = cloud_for(cand, frame)
        allp = cloud_points(pc)
        if 3 <= len(allp) <= 600:
            return [median([p[0] for p in allp]), median([p[1] for p in allp]),
                    median([p[2] for p in allp])]
        log("sam lift rejected, points", len(allp))
    except Exception as exc:
        log("segment_points lift raised", short(exc, 160))
    return None


def image_rows(img):
    try:
        return img.tolist()
    except Exception:
        return img


def detect_button_faces(rows, h, w, box):
    """Blobs of flat-shaded button-face pixels inside box (r0, r1, c0, c1)."""
    r0, r1, c0, c1 = box
    pix = []
    for y in range(max(0, r0), min(h, r1 + 1)):
        row = rows[y]
        for x in range(max(0, c0), min(w, c1 + 1)):
            px = row[x]
            p = [int(px[0]), int(px[1]), int(px[2])]
            if is_button_top(p):
                pix.append((y, x))
    out = []
    for c in clusters(pix):
        if 6 <= c[2] <= 150:
            out.append(c)
    return out


LIFT = {"frames": None}


def cloud_for(mask, frame):
    """mask_to_point_cloud trying the EE frame, then the base frame, then default."""
    cands = LIFT["frames"]
    if cands is None:
        cands = [frame]
        try:
            bf = get_robot_state().base_frame
            if bf not in cands:
                cands.append(bf)
        except Exception:
            pass
        cands.append(None)
    last = None
    for fr in cands:
        try:
            if fr is None:
                pc = mask_to_point_cloud(mask, FRONT)
            else:
                pc = mask_to_point_cloud(mask, FRONT, target_frame=fr)
            if LIFT["frames"] is None:
                LIFT["frames"] = [fr]
                log("point clouds in frame", fr)
            return pc
        except Exception as exc:
            last = exc
    raise ValueError("mask_to_point_cloud failed: " + short(last, 200))


def lift_correspondence(comp, h, w, frame):
    """(mean pixel, mean 3D) for a set of face pixels."""
    pts = []
    sel = comp
    if len(sel) > 40:
        cy = sum(p[0] for p in sel) / float(len(sel))
        cx = sum(p[1] for p in sel) / float(len(sel))
        dec = sorted([((p[0] - cy) ** 2 + (p[1] - cx) ** 2, p) for p in sel])
        sel = [d[1] for d in dec[:40]]
    chosen = set(sel)
    for mode in ("bool", "int"):
        mask = []
        for y in range(h):
            row = []
            for x in range(w):
                on = (y, x) in chosen
                row.append(on if mode == "bool" else (1 if on else 0))
            mask.append(row)
        try:
            pc = cloud_for(mask, frame)
            pts = cloud_points(pc)
        except Exception as exc:
            if LIFT.get("warned", 0) < 4:
                LIFT["warned"] = LIFT.get("warned", 0) + 1
                log("mask_to_point_cloud(" + mode + ") raised", short(exc, 160))
            pts = []
        if pts:
            break
    if len(pts) < max(3, len(sel) // 3):
        return None
    zs = [p[2] for p in pts]
    zm = median(zs)
    keep = [p for p in pts if abs(p[2] - zm) < 0.01]
    if len(keep) < 3:
        return None
    cy = sum(p[0] for p in sel) / float(len(sel))
    cx = sum(p[1] for p in sel) / float(len(sel))
    X = sum(p[0] for p in keep) / float(len(keep))
    Y = sum(p[1] for p in keep) / float(len(keep))
    Z = sum(p[2] for p in keep) / float(len(keep))
    return [cy, cx, X, Y, Z]


def solve_n(a, b):
    n = len(b)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = c
        for r in range(c + 1, n):
            if abs(m[r][c]) > abs(m[piv][c]):
                piv = r
        if abs(m[piv][c]) < 1e-12:
            return None
        tmp = m[c]
        m[c] = m[piv]
        m[piv] = tmp
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                for k in range(c, n + 1):
                    m[r][k] -= f * m[c][k]
    return [m[i][n] / m[i][i] for i in range(n)]


def fit_plane_map(corr, h, w):
    """Pixel (row, col) -> world (x, y) on the button-face plane.
    Homography when >= 6 correspondences, otherwise affine."""
    su = w / 2.0
    sv = h / 2.0
    data = [((c[1] - su) / su, (c[0] - sv) / sv, c[2], c[3]) for c in corr]
    if len(data) >= 6:
        # x = (h0 u + h1 v + h2) / (h6 u + h7 v + 1); same denominator for y
        ata = [[0.0] * 8 for i in range(8)]
        atb = [0.0] * 8
        for u, v, X, Y in data:
            for row, rhs in (([u, v, 1.0, 0.0, 0.0, 0.0, -u * X, -v * X], X),
                             ([0.0, 0.0, 0.0, u, v, 1.0, -u * Y, -v * Y], Y)):
                for i in range(8):
                    for j in range(8):
                        ata[i][j] += row[i] * row[j]
                    atb[i] += row[i] * rhs
        hh = solve_n(ata, atb)
        if hh is not None:
            def apply_h(r, c):
                u = (c - su) / su
                v = (r - sv) / sv
                den = hh[6] * u + hh[7] * v + 1.0
                return [(hh[0] * u + hh[1] * v + hh[2]) / den,
                        (hh[3] * u + hh[4] * v + hh[5]) / den]
            return apply_h, "homography"
    if len(data) >= 3:
        ata = [[0.0] * 3 for i in range(3)]
        atx = [0.0] * 3
        aty = [0.0] * 3
        for u, v, X, Y in data:
            row = [u, v, 1.0]
            for i in range(3):
                for j in range(3):
                    ata[i][j] += row[i] * row[j]
                atx[i] += row[i] * X
                aty[i] += row[i] * Y
        ax = solve_n(ata, atx)
        ay = solve_n(ata, aty)
        if ax is not None and ay is not None:
            def apply_a(r, c):
                u = (c - su) / su
                v = (r - sv) / sv
                return [ax[0] * u + ax[1] * v + ax[2], ay[0] * u + ay[1] * v + ay[2]]
            return apply_a, "affine"
    return None, None


def lattice_snap(offsets):
    """Snap planar displacements (relative to button 0) onto a square lattice whose
    axis angle and spacing are estimated from the consecutive moves."""
    moves = []
    prev = [0.0, 0.0]
    for o in offsets:
        moves.append([o[0] - prev[0], o[1] - prev[1]])
        prev = o
    moves = [m for m in moves if math.sqrt(m[0] ** 2 + m[1] ** 2) > 1e-4]
    if not moves:
        return None
    sc = 0.0
    ss = 0.0
    for m in moves:
        th = math.atan2(m[1], m[0])
        ln = math.sqrt(m[0] ** 2 + m[1] ** 2)
        sc += ln * math.cos(8.0 * th)
        ss += ln * math.sin(8.0 * th)
    phi0 = math.atan2(ss, sc) / 8.0
    best = None
    for phi in (0.0, math.pi / 4.0, phi0, phi0 + math.pi / 4.0):
        a1 = [math.cos(phi), math.sin(phi)]
        a2 = [-math.sin(phi), math.cos(phi)]
        comps = []
        for m in moves:
            comps.append([m[0] * a1[0] + m[1] * a1[1], m[0] * a2[0] + m[1] * a2[1]])
        s = median([max(abs(c[0]), abs(c[1])) for c in comps])
        if s is None or s < 1e-3:
            continue
        res = 0.0
        for c in comps:
            for v in c:
                res += (v - s * round(v / s)) ** 2
        if abs(phi) < 1e-9:
            res *= 0.5
        if best is None or res < best[0]:
            best = (res, phi, s, a1, a2)
    if best is None:
        return None
    res, phi, s, a1, a2 = best
    snapped = []
    for o in offsets:
        c1 = o[0] * a1[0] + o[1] * a1[1]
        c2 = o[0] * a2[0] + o[1] * a2[1]
        i = round(c1 / s)
        j = round(c2 / s)
        snapped.append([s * (i * a1[0] + j * a2[0]), s * (i * a1[1] + j * a2[1])])
    log("lattice phi(deg)", round(phi * 180.0 / math.pi, 2), "spacing", round(s, 4),
        "rms residual", round(math.sqrt(res / (2.0 * len(moves))), 4))
    return snapped


# ----------------------------------------------------------------- per-tick streaming
STEPPER = {"variant": None, "emb": None, "ticks": 0, "terminated": False, "errors": 0}
TICK_BUDGET = 1250


def build_action(q, grip, variant):
    emb = STEPPER["emb"]
    tgt = [float(x) for x in q]
    if variant == 0:
        return RobotAction(arms={ARM: ArmCommand("joint_position", tgt, gripper_position=grip,
                                                 embodiment=emb)})
    if variant == 1:
        return RobotAction(arms={ARM: ArmCommand("joint_position", tgt, gripper_position=grip)})
    if variant == 2:
        return RobotAction(arms={ARM: ArmCommand("joint_position", tgt, gripper_position=grip)},
                           embodiment=emb)
    return RobotAction({ARM: ArmCommand("joint_position", tgt, grip)})


def step_flags(r):
    ok = True
    try:
        ok = bool(r.ok)
    except Exception:
        ok = True
    term = False
    try:
        if bool(r.terminated):
            term = True
    except Exception:
        pass
    try:
        if bool(r.truncated):
            term = True
    except Exception:
        pass
    try:
        if bool(r.done):
            term = True
    except Exception:
        pass
    return ok, term


def tick(q, grip=0.0):
    if STEPPER["terminated"] or STEPPER["ticks"] >= TICK_BUDGET:
        return False
    if STEPPER["variant"] is not None:
        variants = [STEPPER["variant"]]
    else:
        variants = [0, 1, 2, 3]
    for v in variants:
        try:
            r = step(build_action(q, grip, v))
        except Exception as exc:
            STEPPER["errors"] += 1
            if STEPPER["errors"] <= 6:
                log("step variant", v, "raised", short(exc, 200))
            continue
        ok, term = step_flags(r)
        if not ok and STEPPER["variant"] is None:
            err = None
            try:
                err = r.error
            except Exception:
                err = None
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
        return True
    return False


def stepper_ready(q_now):
    if STEPPER["variant"] is not None:
        return True
    ok = tick(q_now, 0.0)
    log("step() probe", ok, "variant", STEPPER["variant"])
    return ok and STEPPER["variant"] is not None


def densify(q_from, qs, max_delta):
    out = []
    prev = list(q_from)
    for q in qs:
        d = maxabs(q, prev)
        n = max(1, int(math.ceil(d / max_delta)))
        if d < 1e-6:
            continue
        for k in range(1, n + 1):
            t = k / float(n)
            out.append([prev[i] + t * (q[i] - prev[i]) for i in range(len(q))])
        prev = list(q)
    return out


def stream(qs):
    for q in qs:
        if not tick(q, 0.0):
            return False
    return True


def hold(q, max_ticks, still=0.0006):
    last = None
    for n in range(max_ticks):
        if not tick(q, 0.0):
            return n
        st, qc, eep = current_state()
        p = pos_of(eep)
        if last is not None and p is not None and dist(p, last) < still:
            return n + 1
        last = p
    return max_ticks


def ik_chain(poses, frame, seed):
    """Joint solutions for consecutive poses, each seeded by the previous one."""
    out = []
    for pos, quat in poses:
        pose = make_pose(pos, quat, frame)
        q = None
        try:
            if seed is not None:
                ik = solve_ik(pose, seed_joints=list(seed))
            else:
                ik = solve_ik(pose)
            if ik.ok:
                q = floats(ik.joint_positions)
                if q is None:
                    q = floats(arm_entry(ik.joint_positions))
            else:
                log("solve_ik failed at", [round(x, 4) for x in pos], short(ik.error, 160))
        except Exception as exc:
            log("solve_ik raised", short(exc, 160))
        if q is None:
            return None
        out.append(q)
        seed = q
    return out


# ----------------------------------------------------------------- strategies
def replay_states(frames, n_joints):
    st, q0, eep0 = current_state()
    p0 = pos_of(eep0)
    js = [frame_joints(f, n_joints) for f in frames]
    es = [frame_ee(f) for f in frames]
    have_j = all(j is not None for j in js)
    have_e = all(e is not None for e in es)
    log("state decode: joints", have_j, "ee", have_e, "frames", len(frames))
    if not have_j and not have_e:
        return None

    def same(i, j_ref, e_ref):
        if have_j and j_ref is not None:
            return maxabs(js[i], j_ref) < 0.004
        if have_e and e_ref is not None:
            return dist(es[i][0], e_ref) < 0.003
        return False

    # The video ends with the first execution observation (reset to the start):
    # strip trailing frames equal to the start state.
    j_first = js[0] if have_j else None
    e_first = es[0][0] if have_e else None
    k = len(frames) - 1
    while k > 0 and (same(k, q0 if have_j else None, p0) or same(k, j_first, e_first)):
        k -= 1
    # a teleport (reset jump) in the last few frames also ends the demonstration
    def step_len(i):
        if have_j:
            return maxabs(js[i], js[i - 1])
        return dist(es[i][0], es[i - 1][0])
    if k >= 3:
        lens = sorted(step_len(i) for i in range(1, k + 1))
        typical = lens[int(0.9 * (len(lens) - 1))]
        lim = max(6.0 * typical, 0.06 if have_j else 0.03)
        for i in range(k, max(1, k - 3), -1):
            if step_len(i) > lim:
                log("state decode: jump of", round(step_len(i), 4), "at frame", i, "-> cut")
                k = i - 1
                break
    trimmed = k + 1
    if trimmed < 2:
        log("state decode: video never leaves the start state")
        return None
    i0 = 0
    found = False
    for i in range(trimmed):
        near = False
        if have_j and q0 is not None:
            near = maxabs(js[i], q0) < 0.01
        elif have_e and p0 is not None:
            near = dist(es[i][0], p0) < 0.005
        if near:
            found = True
            i0 = i
        elif found:
            break
    if not found:
        i0 = 0
        log("state decode: no video frame matches the current start; replaying from frame 0")
    if have_j and q0 is not None and maxabs(js[i0], q0) > 0.05:
        log("state decode: video joints disagree with the live start by",
            round(maxabs(js[i0], q0), 4), "-> ignoring video joints")
        have_j = False
        if not have_e:
            return None
    js = js[i0:trimmed]
    es = es[i0:trimmed]
    trimmed = trimmed - i0
    if trimmed < 2:
        log("state decode: nothing after the start frame")
        return None
    log("state decode: using frames", i0, "..", k, "of", len(frames))
    plan = {"have_j": have_j, "have_e": have_e, "joints": None, "ee": None}
    if have_j:
        plan["joints"] = [js[i] for i in range(trimmed)]
        path_len = sum(maxabs(js[i], js[i - 1]) for i in range(1, trimmed))
        log("joint path length (sum max-abs)", round(path_len, 4),
            "start offset", round(maxabs(js[0], q0), 4) if q0 is not None else None)
        if path_len < 0.03:
            return None
    if have_e:
        pts = [es[i][0] for i in range(trimmed)]
        off = [0.0, 0.0, 0.0]
        if p0 is not None:
            off = [p0[i] - pts[0][i] for i in range(3)]
            log("start ee", [round(x, 4) for x in p0], "video ee0",
                [round(x, 4) for x in pts[0]], "video end", [round(x, 4) for x in pts[-1]])
            if math.sqrt(sum(x * x for x in off)) < 0.01:
                off = [0.0, 0.0, 0.0]
            else:
                log("video EE frame offset applied", [round(x, 4) for x in off])
        pts = [[p[i] + off[i] for i in range(3)] for p in pts]
        path_len = sum(dist(pts[i], pts[i - 1]) for i in range(1, trimmed))
        log("ee path length", round(path_len, 4))
        if path_len < 0.02 and not have_j:
            return None
        plan["ee"] = [(pts[i], es[i][1]) for i in range(trimmed)]
    return plan


def execute_state_plan(plan):
    st, q, eep = current_state()
    frame = None
    quat_now = quat_of(eep)
    try:
        frame = eep.frame
    except Exception:
        frame = None
    if frame is None:
        try:
            frame = st.base_frame
        except Exception:
            frame = "world"
    streaming = stepper_ready(q)
    if plan["have_j"]:
        qs = plan["joints"]
        if streaming:
            dense = densify(q, qs, 0.02)
            log("streaming", len(dense), "joint ticks from", len(qs), "video frames")
            stream(dense)
            settle = hold(qs[-1], 25)
            log("hold ticks", settle, "total ticks", STEPPER["ticks"])
            return "stream_joints"
        keys = select_keyframes(qs, maxabs, 0.004, 0.04)
        servo_keyframes([qs[i] for i in keys])
        return "servo_joints"
    # EE only: IK through keyframes of the demonstrated stick path
    ee = plan["ee"]
    pts = [p for p, qq in ee]
    keys = select_keyframes(pts, dist, 0.002, 0.01)
    poses = []
    for i in keys:
        quat = ee[i][1] if ee[i][1] is not None else quat_now
        poses.append((pts[i], quat))
    sol = ik_chain(poses, frame, q)
    if sol is None:
        log("IK chain failed; servoing poses one by one")
        seed = q
        for pos, quat in poses:
            ok, s, seed = reach_pose(pos, quat, frame, seed)
        return "pose_servo"
    if streaming:
        st, q, eep = current_state()
        dense = densify(q, sol, 0.015)
        log("streaming", len(dense), "ticks through", len(sol), "IK keyframes")
        stream(dense)
        hold(sol[-1], 25)
        return "stream_ik"
    servo_keyframes(sol)
    return "servo_ik"


def servo_keyframes(qs):
    used = 0
    for n, qk in enumerate(qs):
        last = n == len(qs) - 1
        ok, s = servo_joints(qk, 0.01, 40 if last else 12)
        used += s
        if used > TICK_BUDGET:
            log("servo budget hit at keyframe", n)
            break
    log("servo keyframes", len(qs), "steps", used)


def decode_images(frames):
    imgs = []
    for f in frames:
        img = frame_rgb(f, FRONT)
        if img is not None:
            imgs.append(img)
    log("image decode: front frames", len(imgs), "of", len(frames))
    if len(imgs) < 2:
        return None, None
    seq = decode_red_sequence(imgs)
    log("red sequence px", [(round(s[0], 1), round(s[1], 1), s[2]) for s in seq])
    return seq, imgs[-1]


def execute_image_plan(seq, cur_img):
    st, q, eep = current_state()
    p0 = pos_of(eep)
    quat = quat_of(eep)
    frame = None
    try:
        frame = eep.frame
    except Exception:
        frame = None
    if frame is None:
        try:
            frame = st.base_frame
        except Exception:
            frame = "world"
    shp = image_shape(cur_img)
    h, w = shp[0], shp[1]
    rows = image_rows(cur_img)
    r0 = int(min(s[0] for s in seq)) - 40
    r1 = int(max(s[0] for s in seq)) + 40
    c0 = int(min(s[1] for s in seq)) - 40
    c1 = int(max(s[1] for s in seq)) + 40
    faces = detect_button_faces(rows, h, w, (r0, r1, c0, c1))
    log("button-face blobs in live image", len(faces))
    corr = []
    for c in faces[:40]:
        k = lift_correspondence(c[3], h, w, frame)
        if k is not None:
            corr.append(k)
    zs = [k[4] for k in corr]
    zm = median(zs) if zs else None
    if zm is not None:
        # button faces share one height; drop robot/other surfaces
        corr = [k for k in corr if abs(k[4] - zm) < 0.008]
    log("plane correspondences", len(corr), "face height", None if zm is None else round(zm, 4))
    mapper, kind = fit_plane_map(corr, h, w)
    if mapper is not None:
        err = []
        for k in corr:
            m = mapper(k[0], k[1])
            err.append(math.sqrt((m[0] - k[2]) ** 2 + (m[1] - k[3]) ** 2))
        log("plane map", kind, "fit rms", round(math.sqrt(sum(e * e for e in err) / len(err)), 4))
        pts = [mapper(s[0], s[1]) for s in seq]
    else:
        log("image plan: no pixel->plane map; trying point-prompt segmentation lifts")
        pts = []
        for s in seq:
            p = lift_by_sam(s[0], s[1], frame)
            if p is None:
                log("image plan: button at", [round(s[0], 1), round(s[1], 1)], "not lifted")
                return None
            pts.append([p[0], p[1]])
    log("mapped buttons", [[round(x, 4) for x in p] for p in pts])
    offs = [[pts[i][0] - pts[0][0], pts[i][1] - pts[0][1]] for i in range(1, len(pts))]
    snapped = lattice_snap(offs)
    if snapped is None:
        snapped = offs
    for i in range(len(offs)):
        dx = snapped[i][0] - offs[i][0]
        dy = snapped[i][1] - offs[i][1]
        if math.sqrt(dx * dx + dy * dy) > 0.02:
            log("button", i + 1, "snap moved it by", round(math.sqrt(dx * dx + dy * dy), 4))
    z = p0[2]
    streaming = stepper_ready(q)
    used = 0
    seed = q
    cur = [p0[0], p0[1]]
    for i in range(len(snapped)):
        tgt = [p0[0] + snapped[i][0], p0[1] + snapped[i][1]]
        d = math.sqrt((tgt[0] - cur[0]) ** 2 + (tgt[1] - cur[1]) ** 2)
        nsub = max(1, int(math.ceil(d / 0.02)))
        poses = []
        for k in range(1, nsub + 1):
            t = k / float(nsub)
            poses.append(([cur[0] + t * (tgt[0] - cur[0]), cur[1] + t * (tgt[1] - cur[1]), z], quat))
        sol = None
        if streaming:
            sol = ik_chain(poses, frame, seed)
        if sol is not None:
            st1, qn, e1 = current_state()
            stream(densify(qn, sol, 0.012))
            hold(sol[-1], 12)
            seed = sol[-1]
        else:
            for pos, qu in poses:
                ok, s, seed = reach_pose(pos, qu, frame, seed)
                used += s
        st2, q2, eep2 = current_state()
        log("button", i + 1, "target", [round(x, 4) for x in tgt], "ee now",
            [round(x, 4) for x in (pos_of(eep2) or [])], "ticks", STEPPER["ticks"])
        cur = tgt
        if STEPPER["terminated"]:
            log("episode terminated; stopping")
            break
    return used + STEPPER["ticks"]


# ----------------------------------------------------------------- main
result = {"strategy": None, "ok": False}
try:
    ctx = get_task_context()
    log("language:", short(ctx.language, 300))
except Exception as exc:
    log("task context error", short(exc))
try:
    log("controller meta:", short(cam_robomme.get_controller_metadata(), 600))
except Exception as exc:
    log("controller meta error", short(exc))
try:
    log("task meta:", short(cam_robomme.get_task_metadata(), 400))
except Exception as exc:
    log("task meta error", short(exc))

st0, q_start, eep_start = current_state()
n_joints = len(q_start) if q_start is not None else 7
try:
    STEPPER["emb"] = st0.embodiment
except Exception:
    STEPPER["emb"] = None
log("start joints", [round(x, 4) for x in (q_start or [])], "ee", short(eep_start, 200))
try:
    log("grippers", short(st0.gripper_positions, 100))
except Exception:
    pass

frames = None
try:
    video = cam_robomme.get_conditioning_video()
    log("video repr:", short(video, 300))
    log("video keys:", short(keys_of(video), 300))
    frames = resolve_frames(video)
except Exception as exc:
    log("conditioning video error", short(exc, 300))
if frames:
    log("frames", len(frames), "frame0 repr:", short(frames[0], 300))
    log("frame0 keys:", short(keys_of(frames[0]), 300))
    result["video_frames"] = len(frames)

# keep the stick clamped
try:
    gr = close_gripper()
    log("close_gripper", short(gr.ok), short(gr.steps_executed))
except Exception as exc:
    log("close_gripper error", short(exc))

done = False
if frames:
    plan = None
    try:
        plan = replay_states(frames, n_joints)
    except Exception as exc:
        log("state decode error", short(exc, 300))
        plan = None
    if plan:
        mode = None
        try:
            mode = execute_state_plan(plan)
        except Exception as exc:
            log("state plan execution error", short(exc, 300))
        result["strategy"] = "state_replay:" + str(mode)
        result["ticks"] = STEPPER["ticks"]
        result["ok"] = mode is not None
        done = mode is not None
        if not done:
            # never restart from a different decoder once the arm has moved
            stm, qm, eem = current_state()
            pm = pos_of(eem)
            p_start = pos_of(eep_start)
            moved = STEPPER["ticks"] > 2
            if pm is not None and p_start is not None and dist(pm, p_start) > 0.01:
                moved = True
            if moved:
                log("state replay failed after the arm moved; not switching decoders")
                done = True
    if not done:
        seq = None
        cur_img = None
        try:
            seq, cur_img = decode_images(frames)
        except Exception as exc:
            log("image decode error", short(exc, 300))
        try:
            obs_now = get_observation([FRONT])
            img_now = frame_rgb(obs_now, FRONT)
            if img_now is not None:
                if image_shape(img_now) == image_shape(cur_img) or cur_img is None:
                    cur_img = img_now
                    log("using live front image for lifting")
        except Exception as exc:
            log("get_observation error", short(exc, 200))
        if seq is not None and len(seq) >= 2 and cur_img is not None:
            result["strategy"] = "red_button_sequence"
            result["buttons"] = len(seq)
            try:
                used = execute_image_plan(seq, cur_img)
                if used is not None:
                    result["steps"] = used
                    result["ok"] = True
                    done = True
            except Exception as exc:
                log("image plan error", short(exc, 300))
if not done:
    log("no usable pattern decoded")

st_end, q_end, eep_end = current_state()
result["final_ee"] = pos_of(eep_end)
result["log"] = notes[-60:]
