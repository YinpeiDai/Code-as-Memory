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
    plan = {"have_j": have_j, "have_e": have_e, "joints": None, "ee": None, "ee_raw": None}
    if have_e:
        plan["ee_raw"] = [es[i][0] for i in range(trimmed)]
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


# ----------------------------------------------------------------- retimed replay
# The native task has its own deadline (observed: termination at tick 450 while the
# 1:1 replay of a long demonstration was still running).  Keep the demonstrated
# geometry exactly (video joint path), drop the demonstrator's idle time, and walk
# each segment between demonstrated stops at a speed sized to the tick budget.
TARGET_TICKS = 430
V_DESC = 0.015     # m per tick, free-space descent
V_MIN = 0.006
V_MAX = 0.016
HOLD = 8           # ticks held at each demonstrated stop (buttons activate ~5-7 ticks after arrival)
MERGE_R = 0.03     # stops closer than this are one button (grid pitch ~9 cm); keep the later
RAMP = 3
STOP_SPEED = 0.0012  # m per frame: slower than this in the video = a stop


def fk_points(plan, n):
    if plan.get("ee_raw") is not None:
        return plan["ee_raw"]
    return None


def find_stops(pts):
    n = len(pts)
    sp = [0.0] + [dist(pts[i], pts[i - 1]) for i in range(1, n)]
    sm = []
    for i in range(n):
        lo = max(1, i - 1)
        hi = min(n - 1, i + 1)
        vals = [sp[k] for k in range(lo, hi + 1)]
        sm.append(sum(vals) / float(len(vals)))
    zmin = min(p[2] for p in pts)
    low = [p[2] < zmin + 0.015 for p in pts]
    first_low = 0
    while first_low < n and not low[first_low]:
        first_low += 1
    stops = []
    i = first_low
    while i < n:
        if low[i] and sm[i] < STOP_SPEED:
            j = i
            while j + 1 < n and low[j + 1] and sm[j + 1] < STOP_SPEED:
                j += 1
            best = i
            for k in range(i, j + 1):
                if sm[k] < sm[best]:
                    best = k
            stops.append(best)
            i = j + 1
        else:
            i += 1
    if not stops or stops[-1] != n - 1:
        stops.append(n - 1)
    # merge stops closer than 4 mm in space (keep the later one)
    merged = []
    for k in stops:
        if merged and dist(pts[k][:2], pts[merged[-1]][:2]) < MERGE_R:
            merged[-1] = k
        else:
            merged.append(k)
    return merged, first_low


def trap_profile(m, r):
    """Cumulative fractions for m ticks: linear ramp up/down over r ticks, ending near rest."""
    w = []
    for k in range(1, m + 1):
        w.append(min(1.0, k / float(r + 1), (m + 1 - k) / float(r + 1)))
    tot = sum(w)
    out = []
    acc = 0.0
    for x in w:
        acc += x
        out.append(acc / tot)
    return out


def interp_frames(js, cum, s):
    lo = 0
    hi = len(cum) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if cum[mid] <= s:
            lo = mid
        else:
            hi = mid
    span = cum[hi] - cum[lo]
    t = 0.0 if span < 1e-12 else (s - cum[lo]) / span
    t = max(0.0, min(1.0, t))
    return [js[lo][i] + t * (js[hi][i] - js[lo][i]) for i in range(len(js[lo]))]


def retimed_replay(js, pts, q_now):
    n = len(js)
    cum = [0.0]
    for i in range(1, n):
        cum.append(cum[-1] + dist(pts[i], pts[i - 1]))
    stops, first_low = find_stops(pts)
    desc_len = cum[first_low] if first_low < n else 0.0
    draw_len = cum[-1] - desc_len
    desc_ticks = int(math.ceil(desc_len / V_DESC)) + RAMP + 4
    hold = HOLD
    nseg = len(stops)
    avail = TARGET_TICKS - desc_ticks - hold * nseg - RAMP * nseg
    v = draw_len / float(max(40, avail)) * 1.08
    if v > V_MAX:
        hold = HOLD - 1
        avail = TARGET_TICKS - desc_ticks - hold * nseg - RAMP * nseg
        v = draw_len / float(max(40, avail)) * 1.05
    v = max(V_MIN, min(V_MAX, v))
    est = desc_ticks + nseg * (hold + RAMP) + int(draw_len / v) + 8
    log("retime: estimated ticks", est)
    log("retime: frames", n, "stops", len(stops), "first_low", first_low, "desc_len", round(desc_len, 3),
        "draw_len", round(draw_len, 3), "v", round(v, 4), "hold", hold)
    log("retime: stop points", [[round(x, 3) for x in pts[k][:2]] for k in stops])
    # segments: start -> first_low (descent), then between stops
    bounds = [0]
    if 0 < first_low < stops[0]:
        bounds.append(first_low)
    bounds += stops
    # live start to video frame 0
    lead = densify(q_now, [js[0]], 0.03)
    if not stream(lead):
        return False
    for b in range(1, len(bounds)):
        a = bounds[b - 1]
        e = bounds[b]
        L = cum[e] - cum[a]
        vel = V_DESC if e <= first_low else v
        r = RAMP if L > 0.01 else 1
        m = max(2, int(math.ceil(L / vel)) + r)
        fr = trap_profile(m, r)
        qs = []
        for k in range(m):
            qs.append(interp_frames(js, cum, cum[a] + L * fr[k]))
        qs[-1] = list(js[e])
        if not stream(qs):
            return False
        if e in stops:
            for h in range(hold):
                if not tick(js[e], 0.0):
                    return False
        if STEPPER["terminated"]:
            return True
    log("retime: path done at tick", STEPPER["ticks"])
    for h in range(20):
        if not tick(js[-1], 0.0):
            break
    return True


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
            pts = plan.get("ee_raw")
            if pts is not None and len(pts) == len(qs):
                retimed_replay(qs, pts, q)
                log("retimed replay ticks", STEPPER["ticks"], "terminated", STEPPER["terminated"])
                return "stream_joints_retimed"
            dense = densify(q, qs, 0.04)
            log("streaming", len(dense), "joint ticks from", len(qs), "video frames (no ee)")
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


# ----------------------------------------------------------------- grid re-indexing
# Plus variation (observed): the button grid is re-posed and re-scaled between the
# demonstration and execution.  Buttons are found from depth (raised discs above the
# table) in video frame 0 and in the live frame; the demonstrated stops are mapped to
# (row, col) lattice indices in the video grid and retraced on the live button with
# the same indices.
G_HOLD = 9
G_V = 0.008        # m per tick nominal transit speed
G_VMAX = 0.016
G_BUDGET = 425
G_RAMP = 3


def cam_parts(camobs):
    depth = None
    for k in ("depth", "depth_m", "depth_image"):
        try:
            if k == "depth":
                depth = camobs.depth
            elif k == "depth_m":
                depth = camobs.depth_m
            else:
                depth = camobs.depth_image
        except Exception:
            depth = item(camobs, k)
        if depth is not None:
            break
    K = None
    pose = None
    try:
        K = camobs.intrinsics
    except Exception:
        K = item(camobs, "intrinsics")
    try:
        pose = camobs.camera_pose
    except Exception:
        pose = item(camobs, "camera_pose")
    return depth, K, pose


def front_cam(f):
    for holder in ("cameras",):
        try:
            c = f.cameras[FRONT]
            return c
        except Exception:
            pass
    return item(item(f, "cameras"), FRONT)


def quat_to_R(q):
    w, x, y, z = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def detect_buttons(camobs, tag):
    depth, K, pose = cam_parts(camobs)
    if depth is None or K is None or pose is None:
        log("grid", tag, "missing depth/intrinsics/pose", depth is None, K is None, pose is None)
        return None
    try:
        drows = depth.tolist()
    except Exception:
        drows = depth
    try:
        Kl = K.tolist()
    except Exception:
        Kl = K
    fx = float(Kl[0][0]); fy = float(Kl[1][1]); cx = float(Kl[0][2]); cy = float(Kl[1][2])
    t = pos_of(pose)
    R = quat_to_R(quat_of(pose))
    h = len(drows)
    w = len(drows[0])
    pts = {}
    zs = []
    for r in range(h):
        row = drows[r]
        for c in range(w):
            d = row[c]
            try:
                d = float(d)
            except Exception:
                d = float(d[0])
            if not (d > 0.05 and d < 4.0):
                continue
            xc = (c - cx) / fx * d
            yc = (r - cy) / fy * d
            X = t[0] + R[0][0] * xc + R[0][1] * yc + R[0][2] * d
            Y = t[1] + R[1][0] * xc + R[1][1] * yc + R[1][2] * d
            Z = t[2] + R[2][0] * xc + R[2][1] * yc + R[2][2] * d
            pts[(r, c)] = (X, Y, Z)
            if (r + c) % 7 == 0:
                zs.append(Z)
    if not zs:
        return None
    ztab = median(zs)
    raised = [k for k in pts if 0.006 < pts[k][2] - ztab < 0.05 and pts[k][0] > 0.12]
    comps = clusters(raised)
    btn = []
    for comp in comps:
        n = comp[2]
        if n < 12 or n > 600:
            continue
        ps = [pts[k] for k in comp[3]]
        ext = max(max(p[0] for p in ps) - min(p[0] for p in ps), max(p[1] for p in ps) - min(p[1] for p in ps))
        if ext < 0.012 or ext > 0.07:
            continue
        top = max(p[2] for p in ps)
        tp = [p for p in ps if p[2] > top - 0.004]
        X = sum(p[0] for p in tp) / len(tp)
        Y = sum(p[1] for p in tp) / len(tp)
        btn.append([X, Y, top, n])
    log("grid", tag, "table z", round(ztab, 4), "buttons", len(btn))
    return btn


def lattice_index(btn, tag):
    pts = [(b[0], b[1]) for b in btn]
    n = len(pts)
    if n < 4:
        return None
    nn = []
    for i in range(n):
        best = None
        for j in range(n):
            if i == j:
                continue
            d = math.sqrt((pts[i][0] - pts[j][0]) ** 2 + (pts[i][1] - pts[j][1]) ** 2)
            if best is None or d < best[0]:
                best = (d, pts[j][0] - pts[i][0], pts[j][1] - pts[i][1])
        nn.append(best)
    pitch = median([b[0] for b in nn])
    sc = 0.0
    ss = 0.0
    for d, dx, dy in nn:
        if d < 1.5 * pitch:
            th = math.atan2(dy, dx)
            sc += math.cos(4.0 * th)
            ss += math.sin(4.0 * th)
    phi = math.atan2(ss, sc) / 4.0      # in (-45, 45] deg: axis closest to world x
    a1 = (math.cos(phi), math.sin(phi))
    a2 = (-math.sin(phi), math.cos(phi))
    s1 = [p[0] * a1[0] + p[1] * a1[1] for p in pts]
    s2 = [p[0] * a2[0] + p[1] * a2[1] for p in pts]
    m1 = min(s1)
    m2 = min(s2)
    idx = {}
    res = 0.0
    for i in range(n):
        u = (s1[i] - m1) / pitch
        v = (s2[i] - m2) / pitch
        key = (int(round(u)), int(round(v)))
        res = max(res, abs(u - round(u)), abs(v - round(v)))
        if key in idx:
            log("grid", tag, "duplicate lattice index", key)
            return None
        idx[key] = i
    log("grid", tag, "pitch", round(pitch, 4), "phi deg", round(phi * 180 / math.pi, 2),
        "max index residual", round(res, 3), "shape", max(k[0] for k in idx) + 1, "x", max(k[1] for k in idx) + 1)
    if res > 0.3:
        return None
    return {"idx": idx, "pitch": pitch, "phi": phi, "pts": pts}


def decode_stop_indices(plan, vgrid, vbtn):
    pts = plan["ee_raw"]
    stops, first_low = find_stops(pts)
    inv = {}
    for k in vgrid["idx"]:
        inv[vgrid["idx"][k]] = k
    seq = []
    for s in stops:
        p = pts[s]
        best = None
        for i in range(len(vgrid["pts"])):
            q = vgrid["pts"][i]
            d = math.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2)
            if best is None or d < best[0]:
                best = (d, i)
        if best[0] > 0.35 * vgrid["pitch"]:
            log("grid: stop", s, [round(x, 3) for x in p], "is", round(best[0], 3), "from any button; skipped")
            continue
        key = inv[best[1]]
        if seq and seq[-1][0] == key:
            continue
        seq.append((key, s, round(best[0], 4)))
    return seq, stops


def contact_offset(plan, stops, vbtn_top):
    """Commanded TCP height above the button tops, from the demonstration."""
    pts = plan["ee_raw"]
    zmin = min(p[2] for p in pts)
    draw = [p[2] for p in pts if p[2] < zmin + 0.015]
    zlow = sorted(draw)[int(0.1 * (len(draw) - 1))] if draw else zmin
    return zlow - vbtn_top


def cart_segment(p_from, p_to, quat, frame, seed, v):
    L = dist(p_from, p_to)
    r = G_RAMP if L > 0.01 else 1
    m = max(2, int(math.ceil(L / v)) + r)
    fr = trap_profile(m, r)
    poses = []
    for f in fr:
        poses.append(([p_from[i] + f * (p_to[i] - p_from[i]) for i in range(3)], quat))
    return ik_chain(poses, frame, seed)


def run_grid_plan(live_targets, z_cmd, quat, frame, q_now):
    n = len(live_targets)
    path = 0.0
    for i in range(1, n):
        path += dist(live_targets[i], live_targets[i - 1])
    st, q, eep = current_state()
    p0 = pos_of(eep)
    first = [live_targets[0][0], live_targets[0][1], z_cmd]
    above = [first[0], first[1], z_cmd + 0.06]
    desc = dist(p0, above)
    desc_ticks = int(desc / 0.015) + 12
    hold = G_HOLD
    avail = G_BUDGET - desc_ticks - 10 - n * (hold + G_RAMP)
    v = G_V
    if avail > 20 and path / avail > v:
        v = path / avail * 1.05
    v = min(v, G_VMAX)
    log("grid plan: buttons", n, "path", round(path, 3), "v", round(v, 4), "hold", hold,
        "z_cmd", round(z_cmd, 4), "est ticks", desc_ticks + 10 + n * (hold + G_RAMP) + int(path / v))
    if not stepper_ready(q):
        return False
    # free-space approach above the first button, then straight down
    sol = cart_segment(p0, above, quat, frame, q, 0.015)
    if sol is None:
        log("grid plan: IK failed for approach")
        return False
    stream(sol)
    sol = cart_segment(above, first, quat, frame, sol[-1], 0.006)
    if sol is None:
        log("grid plan: IK failed for descent")
        return False
    stream(sol)
    seed = sol[-1]
    for k in range(hold):
        tick(seed, 0.0)
    cur = first
    for i in range(1, n):
        if STEPPER["terminated"]:
            break
        tgt = [live_targets[i][0], live_targets[i][1], z_cmd]
        sol = cart_segment(cur, tgt, quat, frame, seed, v)
        if sol is None:
            log("grid plan: IK failed for segment", i)
            return False
        stream(sol)
        seed = sol[-1]
        for k in range(hold):
            if not tick(seed, 0.0):
                break
        st2, q2, e2 = current_state()
        log("grid plan: button", i, "target", [round(x, 3) for x in tgt], "ee",
            [round(x, 3) for x in (pos_of(e2) or [])], "tick", STEPPER["ticks"], "term", STEPPER["terminated"])
        cur = tgt
    for k in range(10):
        if not tick(seed, 0.0):
            break
    return True


# ----------------------------------------------------------------- stick-tip calibration
# Plus variation (observed): the drawing stick sits differently in the gripper from
# episode to episode (it appears displaced in the wrist view at the same reported pose),
# so the reported TCP is not where the stick tip is.  The tip is measured from front
# depth as the lowest robot point near the TCP, in the video (demo stick) and live.
PROBE_UP = 0.06
TIP_R = 0.16


def deproject(camobs):
    depth, K, pose = cam_parts(camobs)
    if depth is None or K is None or pose is None:
        return None
    try:
        drows = depth.tolist()
    except Exception:
        drows = depth
    try:
        Kl = K.tolist()
    except Exception:
        Kl = K
    fx = float(Kl[0][0]); fy = float(Kl[1][1]); cx = float(Kl[0][2]); cy = float(Kl[1][2])
    t = pos_of(pose)
    R = quat_to_R(quat_of(pose))
    out = []
    for r in range(len(drows)):
        row = drows[r]
        for c in range(len(row)):
            d = row[c]
            try:
                d = float(d)
            except Exception:
                d = float(d[0])
            if not (d > 0.05 and d < 4.0):
                continue
            xc = (c - cx) / fx * d
            yc = (r - cy) / fy * d
            out.append((t[0] + R[0][0] * xc + R[0][1] * yc + R[0][2] * d,
                        t[1] + R[1][0] * xc + R[1][1] * yc + R[1][2] * d,
                        t[2] + R[2][0] * xc + R[2][1] * yc + R[2][2] * d, r, c))
    return out


def find_tip(camobs, tcp, ztab, btop, tag):
    pts = deproject(camobs)
    if not pts:
        log("tip", tag, "no depth")
        return None
    cand = []
    for p in pts:
        if p[2] < btop + 0.012 or p[2] > tcp[2] + 0.03:
            continue
        if p[0] < 0.12:
            continue
        if (p[0] - tcp[0]) ** 2 + (p[1] - tcp[1]) ** 2 > TIP_R * TIP_R:
            continue
        cand.append(p)
    if len(cand) < 3:
        log("tip", tag, "too few robot points near the TCP", len(cand))
        return None
    zmin = min(p[2] for p in cand)
    low = [p for p in cand if p[2] < zmin + 0.006]
    tip = [sum(p[0] for p in low) / len(low), sum(p[1] for p in low) / len(low), zmin]
    off = [tip[i] - tcp[i] for i in range(3)]
    log("tip", tag, "robot pts", len(cand), "low pts", len(low), "tip", [round(x, 4) for x in tip],
        "tcp", [round(x, 4) for x in tcp], "offset", [round(x, 4) for x in off],
        "px", [(p[3], p[4]) for p in low[:4]])
    return off


def video_tip_offset(frames, pts, ztab, btop, stop_frames):
    """Tip offset of the demonstrator's stick, measured only at demonstrated stops, where
    the arm is at rest (moving frames bias the image-vs-state pairing)."""
    offs = []
    for k in stop_frames[:4]:
        if 0 <= k < len(frames):
            o = find_tip(front_cam(frames[k]), pts[k], ztab, btop, "video%d" % k)
            if o is not None:
                offs.append(o)
    if not offs:
        return None
    med = [median([o[i] for o in offs]) for i in range(3)]
    spread = max(math.sqrt((o[0] - med[0]) ** 2 + (o[1] - med[1]) ** 2 + (o[2] - med[2]) ** 2) for o in offs)
    log("video tip offset median", [round(x, 4) for x in med], "spread", round(spread, 4), "n", len(offs))
    if spread > 0.01 and len(offs) >= 3:
        offs.sort(key=lambda o: math.sqrt((o[0] - med[0]) ** 2 + (o[1] - med[1]) ** 2 + (o[2] - med[2]) ** 2))
        offs = offs[:len(offs) - 1]
        med = [median([o[i] for o in offs]) for i in range(3)]
    return med


def live_tip_offset(tcp_cmd, ztab, btop, tag):
    obs = get_observation([FRONT])
    st, q, eep = current_state()
    tcp = pos_of(eep)
    return find_tip(front_cam(obs), tcp, ztab, btop, tag)


def run_grid_plan2(live_targets, z_contact_demo, dv, quat, frame, ztab, ltop, vtop):
    """live_targets: desired TIP xy on live buttons.  z_contact_demo: demo TCP z at stops."""
    n = len(live_targets)
    path = 0.0
    for i in range(1, n):
        path += dist(live_targets[i], live_targets[i - 1])
    st, q, eep = current_state()
    p0 = pos_of(eep)
    if not stepper_ready(q):
        return False
    # Demo TCP sat over the buttons at contact; correct the live TCP by how much the live
    # stick tip sits differently from the demo stick tip (relative, cancels view bias).
    corr = [0.0, 0.0, 0.0]
    first = live_targets[0]
    zbase = z_contact_demo + (ltop - vtop)
    probe = [first[0], first[1], zbase + PROBE_UP]
    sol = cart_segment(p0, probe, quat, frame, q, 0.015)
    if sol is None:
        log("grid plan: IK failed for probe approach")
        return False
    stream(sol)
    seed = sol[-1]
    for k in range(4):
        tick(seed, 0.0)
    cur = probe
    measured = False
    for it in range(3):
        dl = live_tip_offset(cur, ztab, ltop, "live%d" % it)
        if dl is None:
            break
        ref = dv if dv is not None else [0.0, 0.0, dl[2]]
        newc = [dl[i] - ref[i] for i in range(3)]
        measured = True
        change = math.sqrt((newc[0] - corr[0]) ** 2 + (newc[1] - corr[1]) ** 2)
        corr = newc
        tgt = [first[0] - corr[0], first[1] - corr[1], cur[2]]
        log("calib iter", it, "correction", [round(x, 4) for x in corr], "change", round(change, 4))
        if math.sqrt((tgt[0] - cur[0]) ** 2 + (tgt[1] - cur[1]) ** 2) < 0.003:
            break
        sol = cart_segment(cur, tgt, quat, frame, seed, 0.01)
        if sol is None:
            log("grid plan: IK failed for probe correction")
            return False
        stream(sol)
        seed = sol[-1]
        for k in range(4):
            tick(seed, 0.0)
        cur = tgt
    if abs(corr[2]) > 0.05:
        log("calib: z correction implausible, ignoring", round(corr[2], 4))
        corr[2] = 0.0
    z_cmd = zbase - corr[2]
    log("calib: measured", measured, "tcp correction", [round(x, 4) for x in corr],
        "demo offset", None if dv is None else [round(x, 4) for x in dv], "z_cmd", round(z_cmd, 4))
    tcp_targets = [[t[0] - corr[0], t[1] - corr[1], z_cmd] for t in live_targets]
    used = STEPPER["ticks"]
    hold = G_HOLD
    avail = G_BUDGET - used - 12 - n * (hold + G_RAMP)
    v = G_V
    if avail > 20 and path / avail > v:
        v = path / avail * 1.05
    v = min(v, G_VMAX)
    log("grid plan: buttons", n, "path", round(path, 3), "v", round(v, 4), "ticks so far", used,
        "est total", used + 12 + n * (hold + G_RAMP) + int(path / v))
    sol = cart_segment(cur, tcp_targets[0], quat, frame, seed, 0.006)
    if sol is None:
        log("grid plan: IK failed for descent")
        return False
    stream(sol)
    seed = sol[-1]
    for k in range(hold):
        tick(seed, 0.0)
    curp = tcp_targets[0]
    for i in range(1, n):
        if STEPPER["terminated"]:
            break
        sol = cart_segment(curp, tcp_targets[i], quat, frame, seed, v)
        if sol is None:
            log("grid plan: IK failed for segment", i)
            return False
        stream(sol)
        seed = sol[-1]
        for k in range(hold):
            if not tick(seed, 0.0):
                break
        st2, q2, e2 = current_state()
        log("grid plan: button", i, "tcp target", [round(x, 3) for x in tcp_targets[i]], "ee",
            [round(x, 3) for x in (pos_of(e2) or [])], "tick", STEPPER["ticks"], "term", STEPPER["terminated"])
        curp = tcp_targets[i]
    for k in range(10):
        if not tick(seed, 0.0):
            break
    return True


# ----------------------------------------------------------------- activation feedback
# A registered button turns red in the front camera.  Use it as feedback: calibrate the
# TCP correction on the first button by trying candidates until it lights, and hold at
# every button until it lights (bounded), instead of trusting an open-loop offset.
ACT_MIN = 3
ACT_MAX = 14
ACT_RED = 5
CAND_WAIT = 11


def project_px(camobs, p):
    depth, K, pose = cam_parts(camobs)
    try:
        Kl = K.tolist()
    except Exception:
        Kl = K
    t = pos_of(pose)
    R = quat_to_R(quat_of(pose))
    d = [p[i] - t[i] for i in range(3)]
    c = [R[0][j] * d[0] + R[1][j] * d[1] + R[2][j] * d[2] for j in range(3)]
    if c[2] <= 1e-6:
        return None
    u = float(Kl[0][0]) * c[0] / c[2] + float(Kl[0][2])
    v = float(Kl[1][1]) * c[1] / c[2] + float(Kl[1][2])
    return (int(round(v)), int(round(u)))


def red_in_window(img, rc, rad=4):
    if rc is None:
        return 0
    n = 0
    h = 256
    w = 256
    try:
        s = image_shape(img)
        h = s[0]
        w = s[1]
    except Exception:
        pass
    for r in range(rc[0] - rad, rc[0] + rad + 1):
        if r < 0 or r >= h:
            continue
        row = img[r]
        for c in range(rc[1] - rad, rc[1] + rad + 1):
            if c < 0 or c >= w:
                continue
            px = row[c]
            R0 = int(px[0]); G0 = int(px[1]); B0 = int(px[2])
            if R0 > 140 and G0 < 90 and B0 < 90 and R0 - max(G0, B0) > 70:
                n += 1
    return n


def live_red(rc):
    try:
        obs = get_observation([FRONT])
        return red_in_window(frame_rgb(obs, FRONT), rc)
    except Exception as exc:
        log("live_red error", short(exc, 120))
        return 0


def wait_lit(rc, base, seed, min_ticks, max_ticks):
    for k in range(max_ticks):
        if not tick(seed, 0.0):
            return False, k
        if k + 1 >= min_ticks:
            if live_red(rc) - base >= ACT_RED:
                return True, k + 1
    return False, max_ticks


def run_grid_plan3(live_btns, z_contact_demo, dv, quat, frame, ztab, ltop, vtop):
    """live_btns: [x, y, top] of live buttons in demonstrated order."""
    n = len(live_btns)
    obs0 = get_observation([FRONT])
    cam0 = front_cam(obs0)
    img0 = frame_rgb(obs0, FRONT)
    rcs = [project_px(cam0, [b[0], b[1], b[2]]) for b in live_btns]
    bases = [red_in_window(img0, rc) for rc in rcs]
    log("activation: button pixels", rcs, "baseline red", bases)
    path = 0.0
    for i in range(1, n):
        path += dist(live_btns[i][:2], live_btns[i - 1][:2])
    st, q, eep = current_state()
    p0 = pos_of(eep)
    if not stepper_ready(q):
        return False
    zbase = z_contact_demo + (ltop - vtop)
    first = live_btns[0]
    probe = [first[0], first[1], zbase + PROBE_UP]
    sol = cart_segment(p0, probe, quat, frame, q, 0.015)
    if sol is None:
        log("grid plan: IK failed for probe approach")
        return False
    stream(sol)
    seed = sol[-1]
    for k in range(4):
        tick(seed, 0.0)
    m = None
    dl = live_tip_offset(probe, ztab, ltop, "live")
    if dl is not None:
        ref = dv if dv is not None else [0.0, 0.0, dl[2]]
        m = [dl[i] - ref[i] for i in range(3)]
        if abs(m[2]) > 0.05:
            m[2] = 0.0
    log("activation: measured relative stick correction", None if m is None else [round(x, 4) for x in m])
    # candidate corrections (dx, dy, dz) subtracted from the button-centred TCP target
    cands = []
    if m is not None and math.sqrt(m[0] ** 2 + m[1] ** 2) + abs(m[2]) > 0.004:
        cands.append([m[0], m[1], m[2]])
        cands.append([m[0], m[1], 0.0])
    cands.append([0.0, 0.0, 0.0])
    if m is not None:
        cands.append([m[0], m[1], m[2] + 0.012])
    cands.append([0.0, 0.0, 0.012])
    mx = m[0] if m is not None else 0.0
    my = m[1] if m is not None else 0.0
    for k in range(6):
        a = k * math.pi / 3.0
        cands.append([mx + 0.015 * math.cos(a), my + 0.015 * math.sin(a), 0.0])
    budget_cal = 200
    cur = probe
    corr = None
    for ci in range(len(cands)):
        c = cands[ci]
        tgt = [first[0] - c[0], first[1] - c[1], zbase - c[2]]
        sol = cart_segment(cur, tgt, quat, frame, seed, 0.006)
        if sol is None:
            log("activation: IK failed for candidate", ci)
            continue
        stream(sol)
        seed = sol[-1]
        cur = tgt
        lit, waited = wait_lit(rcs[0], bases[0], seed, ACT_MIN, CAND_WAIT)
        log("activation: candidate", ci, [round(x, 4) for x in c], "lit", lit, "waited", waited, "tick", STEPPER["ticks"])
        if lit:
            corr = c
            break
        if STEPPER["terminated"] or STEPPER["ticks"] > budget_cal:
            break
    if corr is None:
        corr = cands[0]
        log("activation: no candidate lit button 1; using", [round(x, 4) for x in corr])
    z_cmd = zbase - corr[2]
    tcp_targets = [[b[0] - corr[0], b[1] - corr[1], z_cmd] for b in live_btns]
    used = STEPPER["ticks"]
    avail = G_BUDGET + 15 - used - 10 - (n - 1) * (8 + G_RAMP)
    v = G_V
    if avail > 20 and path / avail > v:
        v = path / avail * 1.05
    v = min(v, G_VMAX)
    log("grid plan: buttons", n, "path", round(path, 3), "v", round(v, 4), "ticks so far", used)
    curp = cur
    for i in range(1, n):
        if STEPPER["terminated"]:
            break
        sol = cart_segment(curp, tcp_targets[i], quat, frame, seed, v)
        if sol is None:
            log("grid plan: IK failed for segment", i)
            return False
        stream(sol)
        seed = sol[-1]
        curp = tcp_targets[i]
        lit, waited = wait_lit(rcs[i], bases[i], seed, ACT_MIN, ACT_MAX)
        log("grid plan: button", i, "lit", lit, "waited", waited, "tick", STEPPER["ticks"], "term", STEPPER["terminated"])
    for k in range(10):
        if not tick(seed, 0.0):
            break
    return True


# ----------------------------------------------------------------- unchanged-scene replay
def grids_match(vgrid, lgrid, vbtn, lbtn):
    if abs(vgrid["pitch"] - lgrid["pitch"]) > 0.03 * vgrid["pitch"]:
        return False
    if abs(vgrid["phi"] - lgrid["phi"]) > 1.5 * math.pi / 180.0:
        return False
    if len(vbtn) != len(lbtn):
        return False
    worst = 0.0
    for b in vbtn:
        best = None
        for c in lbtn:
            d = math.sqrt((b[0] - c[0]) ** 2 + (b[1] - c[1]) ** 2)
            if best is None or d < best:
                best = d
        worst = max(worst, best)
    log("grid: unchanged-scene check worst button displacement", round(worst, 4))
    return worst < 0.01


def retimed_replay_fb(js, pts, q_now, stop_px, bases):
    """Retimed replay of the demonstrated joint path; at each demonstrated stop on a
    button, hold until that button lights in the front camera (bounded)."""
    n = len(js)
    cum = [0.0]
    for i in range(1, n):
        cum.append(cum[-1] + dist(pts[i], pts[i - 1]))
    stops, first_low = find_stops(pts)
    desc_len = cum[first_low] if first_low < n else 0.0
    draw_len = cum[-1] - desc_len
    desc_ticks = int(math.ceil(desc_len / V_DESC)) + RAMP + 4
    nseg = len(stops)
    exp_hold = 9
    avail = TARGET_TICKS - desc_ticks - exp_hold * nseg - RAMP * nseg
    v = draw_len / float(max(40, avail)) * 1.08
    v = max(V_MIN, min(V_MAX, v))
    log("retime-fb: frames", n, "stops", nseg, "draw_len", round(draw_len, 3), "v", round(v, 4))
    bounds = [0]
    if 0 < first_low < stops[0]:
        bounds.append(first_low)
    bounds += stops
    lead = densify(q_now, [js[0]], 0.03)
    if not stream(lead):
        return False
    for b in range(1, len(bounds)):
        a = bounds[b - 1]
        e = bounds[b]
        L = cum[e] - cum[a]
        vel = V_DESC if e <= first_low else v
        r = RAMP if L > 0.01 else 1
        m = max(2, int(math.ceil(L / vel)) + r)
        fr = trap_profile(m, r)
        qs = [interp_frames(js, cum, cum[a] + L * fr[k]) for k in range(m)]
        qs[-1] = list(js[e])
        if not stream(qs):
            return False
        if e in stops:
            rc = stop_px.get(e)
            if rc is not None:
                left = TARGET_TICKS + 25 - STEPPER["ticks"]
                lit, waited = wait_lit(rc, bases.get(e, 0), js[e], ACT_MIN, max(ACT_MIN, min(16, left)))
                log("retime-fb: stop", e, "lit", lit, "waited", waited, "tick", STEPPER["ticks"])
            else:
                for h in range(HOLD):
                    if not tick(js[e], 0.0):
                        return False
        if STEPPER["terminated"]:
            return True
    log("retime-fb: path done at tick", STEPPER["ticks"])
    for h in range(20):
        if not tick(js[-1], 0.0):
            break
    return True


def grid_strategy(frames):
    plan = replay_states(frames, n_joints)
    if not plan or plan.get("ee_raw") is None:
        log("grid: no EE path in video")
        return None
    vbtn = detect_buttons(front_cam(frames[0]), "video")
    obs = get_observation([FRONT])
    lbtn = detect_buttons(front_cam(obs), "live")
    if not vbtn or not lbtn:
        return None
    vgrid = lattice_index(vbtn, "video")
    lgrid = lattice_index(lbtn, "live")
    if vgrid is None or lgrid is None:
        return None
    seq, stops = decode_stop_indices(plan, vgrid, vbtn)
    log("grid: demonstrated button indices", [(k[0], k[2]) for k in seq])
    if plan.get("have_j") and plan.get("joints") is not None and grids_match(vgrid, lgrid, vbtn, lbtn):
        obs0 = get_observation([FRONT])
        cam0 = front_cam(obs0)
        img0 = frame_rgb(obs0, FRONT)
        stop_px = {}
        bases = {}
        allstops, fl = find_stops(plan["ee_raw"])
        for e in allstops:
            p = plan["ee_raw"][e]
            best = None
            for b in lbtn:
                d = math.sqrt((p[0] - b[0]) ** 2 + (p[1] - b[1]) ** 2)
                if best is None or d < best[0]:
                    best = (d, b)
            if best is not None and best[0] < 0.35 * lgrid["pitch"]:
                rc = project_px(cam0, [best[1][0], best[1][1], best[1][2]])
                stop_px[e] = rc
                bases[e] = red_in_window(img0, rc)
        log("grid: scene unchanged -> retimed replay with activation feedback; stop pixels", stop_px)
        st, q, eep = current_state()
        if not stepper_ready(q):
            return None
        retimed_replay_fb(plan["joints"], plan["ee_raw"], q, stop_px, bases)
        return "replay_feedback"
    if len(seq) < 2:
        log("grid: fewer than 2 decoded buttons")
        return None
    targets = []
    lbtns = []
    for key, s, d in seq:
        if key not in lgrid["idx"]:
            log("grid: index", key, "missing in live grid")
            return None
        targets.append(lgrid["pts"][lgrid["idx"][key]])
        lb = lbtn[lgrid["idx"][key]]
        lbtns.append([lb[0], lb[1], lb[2]])
    vtop = median([b[2] for b in vbtn])
    ltop = median([b[2] for b in lbtn])
    pts = plan["ee_raw"]
    zst = sorted([pts[k[1]][2] for k in seq])
    z_contact_demo = zst[len(zst) // 2]
    ztab = 0.0
    dv = None
    try:
        dv = video_tip_offset(frames, pts, ztab, vtop, [k[1] for k in seq])
    except Exception as exc:
        log("video tip offset error", short(exc, 200))
    log("grid: live tip targets", [[round(x, 3) for x in t] for t in targets], "vtop", round(vtop, 4),
        "ltop", round(ltop, 4), "demo contact z", round(z_contact_demo, 4), "demo tip offset", dv)
    st, q, eep = current_state()
    quat = quat_of(eep)
    frame = None
    try:
        frame = eep.frame
    except Exception:
        frame = st.base_frame
    ok = run_grid_plan3(lbtns, z_contact_demo, dv, quat, frame, ztab, ltop, vtop)
    return "grid_index_tip" if ok else "grid_index_failed"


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
    gmode = None
    try:
        gmode = grid_strategy(frames)
    except Exception as exc:
        log("grid strategy error", short(exc, 300))
    if gmode is not None:
        result["strategy"] = gmode
        result["ticks"] = STEPPER["ticks"]
        result["ok"] = gmode in ("grid_index_tip", "replay_feedback")
        done = True
    elif STEPPER["ticks"] > 0:
        log("grid strategy aborted after moving; falling back from the current state")
if frames and not done:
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
