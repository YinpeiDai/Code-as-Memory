import math

# PatternLock (RoboMME-Plus), v06 = v05 + expert-like node dwell (8 ticks).
# v05 = v04 + leaner servo fallback when step() is unusable.
# v04 = v03 + adaptive white / ratio-red colour tests.
# v03: v01 + the stick is straightened to vertical
# (direction from the vertical-gripper view only; offset predicted, then verified).
# The conditioning video traces a pattern over a 5x5 button grid; at execution the
# grid may be scaled / rotated / shifted and the drawing stick may sit at an angle in
# the gripper. So the pattern is decoded in grid-index space and replayed on the live
# grid, with the stick tip located by depth perception.
#   1. live grid: white button blobs in the front image, lifted to 3D, 5x5 lattice fit
#      (row index along the axis nearest +x, column along +y) + pixel->button-plane map.
#   2. demo grid: first video frame's button blobs through the same pixel->plane map
#      (static front camera), lattice fit.
#   3. pattern: order in which buttons turn red in the video (robot states as backup),
#      snapped to demo lattice indices.
#   4. stick: lowest points of the depth cloud just below the TCP give the tip, their
#      principal axis the stick direction; the gripper is rotated (minimal rotation) so
#      the stick hangs vertically, then the tip offset is re-measured.
#   5. draw: straight lines between the live nodes at a constant tip height.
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
    if r is None:
        r = item(p, "pose")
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
              "tcp_pose", "tcp", "tcp_position", "eef_pos", "ee_position",
              "eef_state_raw", "eef_state", "ee_state", "tcp_state"):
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

def image_rows(img):
    try:
        return img.tolist()
    except Exception:
        return img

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

# ----------------------------------------------------------------- per-tick streaming
STEPPER = {"variant": None, "emb": None, "ticks": 0, "terminated": False, "errors": 0}
TICK_BUDGET = 1400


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
        STEPPER["last"] = [float(x) for x in q]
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


# =================================================================== v01 additions
# Grid perception, demo-pattern decoding in grid-index space, stick-tip calibration.

TOUCH_ABOVE_TOP = 0.048     # stick-tip height above the button tops while drawing
CAL_ABOVE_TOP = 0.13        # tip height above the button tops for the first tip measurement
HOVER_ABOVE_TOUCH = 0.05    # pre-touch hover above the drawing height
DRAW_STEP_M = 0.008         # Cartesian advance per control tick while drawing
TRANSIT_STEP_M = 0.014      # Cartesian advance per control tick in free space
WAYPOINT_M = 0.02           # IK waypoint spacing along straight lines
NODE_DWELL = 8              # ticks held at each pattern node (expert holds ~10)
FALLBACK_WAYPOINT_M = 0.05  # waypoint spacing when per-tick streaming is unavailable
VERTICAL_TOL_DEG = 3.0      # straighten the stick when it leans more than this


def img_dims(img):
    s = image_shape(img)
    if s is None or len(s) < 2:
        return None
    return s[0], s[1]


ROWS_CACHE = {"id": None, "rows": None}


WHITE = {"t": 200}


def color_pixels(img, kind, roi):
    """(row, col) pixels of a colour class inside roi = (r0, r1, c0, c1), end-exclusive."""
    dims = img_dims(img)
    if dims is None:
        return []
    h, w = dims
    r0 = max(0, int(roi[0]))
    r1 = min(h, int(roi[1]))
    c0 = max(0, int(roi[2]))
    c1 = min(w, int(roi[3]))
    if r1 <= r0 or c1 <= c0:
        return []
    try:
        sub = img[r0:r1, c0:c1]
        rr = sub[:, :, 0]
        gg = sub[:, :, 1]
        bb = sub[:, :, 2]
        if kind == "red":
            m = (rr > 90) & (rr > gg * 2.5) & (rr > bb * 2.5)
        else:
            t = WHITE["t"]
            m = (rr >= t) & (gg >= t) & (bb >= t)
        nz = m.nonzero()
        ys = nz[0].tolist()
        xs = nz[1].tolist()
        return [(int(ys[k]) + r0, int(xs[k]) + c0) for k in range(len(ys))]
    except Exception:
        pass
    rows = image_rows(img)
    out = []
    t = WHITE["t"]
    for y in range(r0, r1):
        row = rows[y]
        for x in range(c0, c1):
            px = row[x]
            r = px[0]
            g = px[1]
            b = px[2]
            if kind == "red":
                if r > 90 and r > 2.5 * g and r > 2.5 * b:
                    out.append((y, x))
            elif r >= t and g >= t and b >= t:
                out.append((y, x))
    return out


def merge_blobs(blobs, rad):
    """Greedy merge of pixel clusters whose centroids lie within rad px (rings of one button)."""
    order = sorted([(-b[2], k) for k, b in enumerate(blobs)])
    groups = []
    for negsize, k in order:
        b = blobs[k]
        hit = -1
        for gi in range(len(groups)):
            g = groups[gi]
            if (g["cy"] - b[0]) ** 2 + (g["cx"] - b[1]) ** 2 <= rad * rad:
                hit = gi
                break
        if hit < 0:
            groups.append({"cy": b[0], "cx": b[1], "n": b[2], "pix": list(b[3])})
        else:
            g = groups[hit]
            tot = g["n"] + b[2]
            g["cy"] = (g["cy"] * g["n"] + b[0] * b[2]) / float(tot)
            g["cx"] = (g["cx"] * g["n"] + b[1] * b[2]) / float(tot)
            g["n"] = tot
            g["pix"].extend(b[3])
    return groups


def white_buttons(img, roi=None):
    dims = img_dims(img)
    if dims is None:
        return []
    if roi is None:
        roi = (0, dims[0], 0, dims[1])
    pix = color_pixels(img, "white", roi)
    if len(pix) > 30000:
        log("white pixels implausibly many", len(pix))
        return []
    bl = [b for b in clusters(pix) if b[2] <= 400]
    groups = merge_blobs(bl, 4.5)
    return [g for g in groups if 3 <= g["n"] <= 320]


def blank_mask(h, w):
    row = [False] * w
    return [row for y in range(h)]


def pixel_mask(pix, h, w):
    rows = {}
    for p in pix:
        rows.setdefault(p[0], []).append(p[1])
    blank = [False] * w
    mask = []
    for y in range(h):
        if y in rows:
            r = [False] * w
            for x in rows[y]:
                if 0 <= x < w:
                    r[x] = True
            mask.append(r)
        else:
            mask.append(blank)
    return mask


def cloud_from_pixels(pix, h, w, frame):
    for mode in ("bool", "int"):
        m = pixel_mask(pix, h, w)
        if mode == "int":
            m = [[1 if v else 0 for v in r] for r in m]
        try:
            pc = cloud_for(m, frame)
            pts = cloud_points(pc)
            if pts:
                return pts
        except Exception as exc:
            if LIFT.get("warned", 0) < 4:
                LIFT["warned"] = LIFT.get("warned", 0) + 1
                log("mask_to_point_cloud(" + mode + ") raised", short(exc, 160))
    return []


def lift_group(g, h, w, frame):
    pts = cloud_from_pixels(g["pix"], h, w, frame)
    if len(pts) < 2:
        return None
    zm = median([p[2] for p in pts])
    keep = [p for p in pts if abs(p[2] - zm) < 0.006]
    if len(keep) < 2:
        return None
    return [sum(p[0] for p in keep) / len(keep), sum(p[1] for p in keep) / len(keep),
            median([p[2] for p in keep])]


# ----------------------------------------------------------------- lattice fit
def solve3(ata, atb):
    return solve_n(ata, atb)


def fit_affine_idx(lab, pts):
    """(i, j) -> (x, y) affine least squares; returns 2 x 3 coefficients."""
    ata = [[0.0] * 3 for k in range(3)]
    atx = [0.0] * 3
    aty = [0.0] * 3
    for (i, j), p in zip(lab, pts):
        row = [1.0, float(i), float(j)]
        for a in range(3):
            for b in range(3):
                ata[a][b] += row[a] * row[b]
            atx[a] += row[a] * p[0]
            aty[a] += row[a] * p[1]
    cx = solve_n(ata, atx)
    cy = solve_n(ata, aty)
    if cx is None or cy is None:
        return None
    return [cx, cy]


def lattice_node(lat, i, j):
    A = lat["A"]
    return [A[0][0] + A[0][1] * i + A[0][2] * j, A[1][0] + A[1][1] * i + A[1][2] * j]


def fit_lattice(pts, name, n_side=5):
    """Fit an n_side x n_side square lattice to planar points with outliers / gaps.
    Row index i grows along the lattice axis closest to +x, column j along +y."""
    n = len(pts)
    if n < 6:
        log(name, "lattice: too few points", n)
        return None
    nn = []
    for a in range(n):
        best = None
        for b in range(n):
            if a == b:
                continue
            d = dist(pts[a], pts[b])
            if d > 1e-4 and (best is None or d < best):
                best = d
        if best is not None:
            nn.append(best)
    s0 = median(nn)
    if s0 is None or s0 < 0.01:
        log(name, "lattice: bad spacing", s0)
        return None
    sc = 0.0
    ss = 0.0
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            dx = pts[b][0] - pts[a][0]
            dy = pts[b][1] - pts[a][1]
            d = math.sqrt(dx * dx + dy * dy)
            if 0.75 * s0 <= d <= 1.25 * s0:
                th = math.atan2(dy, dx)
                sc += math.cos(4.0 * th)
                ss += math.sin(4.0 * th)
    theta = math.atan2(ss, sc) / 4.0
    u = [math.cos(theta), math.sin(theta)]
    v = [-math.sin(theta), math.cos(theta)]
    best_fit = None
    for it in range(3):
        aa = [(p[0] * u[0] + p[1] * u[1]) / s0 for p in pts]
        bb = [(p[0] * v[0] + p[1] * v[1]) / s0 for p in pts]
        pa = math.atan2(sum(math.sin(2 * math.pi * x) for x in aa),
                        sum(math.cos(2 * math.pi * x) for x in aa)) / (2 * math.pi)
        pb = math.atan2(sum(math.sin(2 * math.pi * x) for x in bb),
                        sum(math.cos(2 * math.pi * x) for x in bb)) / (2 * math.pi)
        ia = [int(round(x - pa)) for x in aa]
        ib = [int(round(x - pb)) for x in bb]
        res = [math.sqrt((aa[k] - pa - ia[k]) ** 2 + (bb[k] - pb - ib[k]) ** 2) for k in range(n)]
        inl = [k for k in range(n) if res[k] < 0.25]
        if len(inl) < 5:
            log(name, "lattice: too few inliers", len(inl))
            return None
        # choose the n_side x n_side window holding the most inliers
        lo_a = min(ia[k] for k in inl)
        hi_a = max(ia[k] for k in inl)
        lo_b = min(ib[k] for k in inl)
        hi_b = max(ib[k] for k in inl)
        ma = sum(ia[k] for k in inl) / float(len(inl))
        mb = sum(ib[k] for k in inl) / float(len(inl))
        win = None
        for i0 in range(hi_a - n_side + 1, lo_a + 1):
            for j0 in range(hi_b - n_side + 1, lo_b + 1):
                cnt = 0
                for k in inl:
                    if i0 <= ia[k] < i0 + n_side and j0 <= ib[k] < j0 + n_side:
                        cnt += 1
                cen = (i0 + (n_side - 1) / 2.0 - ma) ** 2 + (j0 + (n_side - 1) / 2.0 - mb) ** 2
                key = (cnt, -cen)
                if win is None or key > win[0]:
                    win = (key, i0, j0)
        if win is None:
            # extent narrower than the window in some axis: anchor at the centroid
            win = ((len(inl), 0.0), int(round(ma - (n_side - 1) / 2.0)),
                   int(round(mb - (n_side - 1) / 2.0)))
        i0 = win[1]
        j0 = win[2]
        lab = []
        lp = []
        for k in inl:
            if i0 <= ia[k] < i0 + n_side and j0 <= ib[k] < j0 + n_side:
                lab.append((ia[k] - i0 + 1, ib[k] - j0 + 1))
                lp.append(pts[k])
        if len(lab) < 5:
            return None
        A = fit_affine_idx(lab, lp)
        if A is None:
            return None
        lat = {"A": A, "n": len(lab), "labels": lab, "pts": lp}
        err = [dist(lattice_node(lat, l[0], l[1]), p) for l, p in zip(lab, lp)]
        lat["rms"] = math.sqrt(sum(e * e for e in err) / len(err))
        # refine spacing / angle from the affine columns for the next pass
        ci = [A[0][1], A[1][1]]
        cj = [A[0][2], A[1][2]]
        s_new = 0.5 * (math.sqrt(ci[0] ** 2 + ci[1] ** 2) + math.sqrt(cj[0] ** 2 + cj[1] ** 2))
        lat["spacing"] = s_new
        lat["theta"] = math.atan2(ci[1], ci[0])
        rows_seen = len(set(l[0] for l in lab))
        cols_seen = len(set(l[1] for l in lab))
        lat["rows_seen"] = rows_seen
        lat["cols_seen"] = cols_seen
        best_fit = lat
        if abs(s_new - s0) < 0.002 * s0 or s_new < 0.01:
            break
        s0 = s_new
        th = math.atan2(ci[1], ci[0])
        if abs(th) <= math.pi / 4.0 + 0.2:
            theta = th
            u = [math.cos(theta), math.sin(theta)]
            v = [-math.sin(theta), math.cos(theta)]
    if best_fit is not None:
        log(name, "lattice: inliers", best_fit["n"], "of", n, "spacing", round(best_fit["spacing"], 4),
            "theta(deg)", round(best_fit["theta"] * 180.0 / math.pi, 2), "rms", round(best_fit["rms"], 4),
            "rows/cols seen", best_fit["rows_seen"], best_fit["cols_seen"],
            "node(1,1)", [round(x, 4) for x in lattice_node(best_fit, 1, 1)],
            "node(5,5)", [round(x, 4) for x in lattice_node(best_fit, n_side, n_side)])
    return best_fit


def nearest_node(lat, p, n_side=5):
    best = None
    for i in range(1, n_side + 1):
        for j in range(1, n_side + 1):
            d = dist(lattice_node(lat, i, j), p)
            if best is None or d < best[0]:
                best = (d, (i, j))
    return best


# ----------------------------------------------------------------- live grid
def live_grid(img, frame):
    dims = img_dims(img)
    if dims is None:
        log("live grid: no image")
        return None
    h, w = dims
    groups = white_buttons(img)
    log("live grid: white groups", len(groups))
    corr = []
    for g in groups[:70]:
        p = lift_group(g, h, w, frame)
        if p is not None:
            corr.append([g["cy"], g["cx"], p[0], p[1], p[2], g])
    if len(corr) < 6:
        log("live grid: lifted", len(corr))
        return None
    zs = sorted(c[4] for c in corr)
    # button tops: the most populated 8 mm height band
    best = None
    for z in zs:
        cnt = sum(1 for zz in zs if abs(zz - z) < 0.004)
        if best is None or cnt > best[0]:
            best = (cnt, z)
    zb = median([zz for zz in zs if abs(zz - best[1]) < 0.004])
    corr = [c for c in corr if abs(c[4] - zb) < 0.006]
    log("live grid: lifted on button plane", len(corr), "z_top", round(zb, 4))
    lat = fit_lattice([[c[2], c[3]] for c in corr], "live")
    if lat is None:
        return None
    # keep only lattice inliers for the pixel -> plane map
    inl = []
    for c in corr:
        nd = nearest_node(lat, [c[2], c[3]])
        if nd[0] < 0.25 * lat["spacing"]:
            inl.append(c)
    mapper, kind = fit_plane_map([[c[0], c[1], c[2], c[3], c[4]] for c in inl], h, w)
    if mapper is not None:
        err = []
        for c in inl:
            m = mapper(c[0], c[1])
            err.append(math.sqrt((m[0] - c[2]) ** 2 + (m[1] - c[3]) ** 2))
        log("pixel->plane map", kind, "from", len(inl), "rms", round(math.sqrt(sum(e * e for e in err) / len(err)), 4))
    lat["z_top"] = zb
    lat["mapper"] = mapper
    lat["px_box"] = (min(c[0] for c in inl), max(c[0] for c in inl),
                     min(c[1] for c in inl), max(c[1] for c in inl))
    return lat


def demo_grid(img, mapper):
    groups = white_buttons(img)
    pts = []
    pix = []
    for g in groups:
        pts.append(mapper(g["cy"], g["cx"]))
        pix.append((g["cy"], g["cx"]))
    log("demo grid: white groups", len(groups))
    lat = fit_lattice(pts, "demo")
    if lat is None:
        return None
    ok_pix = []
    for k in range(len(pts)):
        nd = nearest_node(lat, pts[k])
        if nd[0] < 0.25 * lat["spacing"]:
            ok_pix.append(pix[k])
    if ok_pix:
        lat["px_box"] = (min(p[0] for p in ok_pix), max(p[0] for p in ok_pix),
                         min(p[1] for p in ok_pix), max(p[1] for p in ok_pix))
    return lat


# ----------------------------------------------------------------- pattern decode
def red_pattern(frames, lat, mapper, budget_frames):
    n = len(frames)
    box = lat.get("px_box")
    roi = None
    if box is not None:
        roi = (box[0] - 25, box[1] + 26, box[2] - 25, box[3] + 26)
    stride = 1
    if n > budget_frames:
        stride = int(math.ceil(n / float(budget_frames)))
    seq = []
    when = []
    seen_frames = 0
    for k in range(0, n, stride):
        img = frame_rgb(frames[k], FRONT)
        if img is None:
            continue
        seen_frames += 1
        dims = img_dims(img)
        r = roi if roi is not None else (0, dims[0], 0, dims[1])
        pix = color_pixels(img, "red", r)
        if len(pix) < 4:
            continue
        groups = merge_blobs(clusters(pix), 9.0)
        cands = []
        for g in groups:
            if g["n"] < 4:
                continue
            p = mapper(g["cy"], g["cx"])
            nd = nearest_node(lat, p)
            if nd[0] < 0.35 * lat["spacing"]:
                cands.append((-g["n"], nd[1]))
        for c in sorted(cands):
            if c[1] not in seq:
                seq.append(c[1])
                when.append(k)
    log("red pattern: frames scanned", seen_frames, "stride", stride, "nodes", seq, "at frames", when)
    return seq


def frame_positions(frames):
    pts = []
    for f in frames:
        e = frame_ee(f)
        if e is None:
            return None
        pts.append(e[0])
    return pts


def state_pattern(frames, lat):
    pts = frame_positions(frames)
    if pts is None or len(pts) < 5:
        log("state pattern: no EE positions in the video")
        return []
    zmin = min(p[2] for p in pts)
    sp = [0.0] + [dist(pts[k], pts[k - 1]) for k in range(1, len(pts))]
    mv = sorted(x for x in sp if x > 1e-5)
    if not mv:
        return []
    vref = mv[int(0.9 * (len(mv) - 1))]
    runs = []
    cur = None
    for k in range(len(pts)):
        node = None
        if pts[k][2] < zmin + 0.015:
            nd = nearest_node(lat, pts[k])
            if nd[0] < 0.3 * lat["spacing"]:
                node = nd[1]
        if cur is not None and node == cur["node"] and node is not None:
            cur["k1"] = k
            cur["vmin"] = min(cur["vmin"], sp[k])
        else:
            if cur is not None and cur["node"] is not None:
                runs.append(cur)
            cur = {"node": node, "k0": k, "k1": k, "vmin": sp[k]}
    if cur is not None and cur["node"] is not None:
        runs.append(cur)
    seq = []
    for r in runs:
        if r["vmin"] <= 0.3 * vref and r["k1"] - r["k0"] >= 1:
            if r["node"] not in seq:
                seq.append(r["node"])
    log("state pattern: zmin", round(zmin, 4), "runs", len(runs), "nodes", seq)
    return seq


def is_subsequence(a, b):
    k = 0
    for x in b:
        if k < len(a) and a[k] == x:
            k += 1
    return k == len(a)


# ----------------------------------------------------------------- stick tip
def full_cloud(frame):
    obs_dims = None
    try:
        obs = get_observation([FRONT])
        img = frame_rgb(obs, FRONT)
        obs_dims = img_dims(img)
    except Exception as exc:
        log("full cloud: observation error", short(exc, 160))
    if obs_dims is None:
        return None
    h, w = obs_dims
    row = [True] * w
    mask = [row for y in range(h)]
    try:
        return cloud_for(mask, frame)
    except Exception as exc:
        log("full cloud: mask_to_point_cloud error", short(exc, 160))
    try:
        mask = [[1] * w for y in range(h)]
        return cloud_for(mask, frame)
    except Exception as exc:
        log("full cloud: int mask error", short(exc, 160))
    return None


def measure_stick(tcp, z_floor, frame, center=None, half=0.10, zlo=-0.07, zhi=0.05):
    """Locate the stick in the front depth cloud inside a box around center (default the
    TCP): |dx|, |dy| <= half, center_z + zlo <= z <= center_z + zhi, z >= z_floor.
    Returns {"off": tip - tcp, "tip", "dir": unit stick direction (top -> tip) or None}."""
    pc = full_cloud(frame)
    if pc is None:
        return None
    if center is None:
        center = tcp
    lo = [center[0] - half, center[1] - half, max(center[2] + zlo, z_floor)]
    hi = [center[0] + half, center[1] + half, center[2] + zhi]
    pts = None
    try:
        cp = crop_point_cloud(pc, lo, hi)
        pts = cloud_points(cp)
    except Exception as exc:
        log("crop_point_cloud raised", short(exc, 160))
        pts = None
    if pts is None or len(pts) == 0:
        allp = cloud_points(pc)
        pts = [p for p in allp if lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1]
               and lo[2] <= p[2] <= hi[2]]
    if len(pts) < 5:
        log("stick: too few points", len(pts))
        return None
    zs = sorted(p[2] for p in pts)
    z0 = zs[min(2, len(zs) - 1)]
    low = [p for p in pts if p[2] < z0 + 0.008]
    if len(low) < 2:
        return None
    tip = [sum(p[0] for p in low) / len(low), sum(p[1] for p in low) / len(low), z0]
    off = [tip[k] - tcp[k] for k in range(3)]
    out = {"off": off, "tip": tip, "dir": None, "tilt": None}
    if math.sqrt(off[0] ** 2 + off[1] ** 2) > 0.10 or off[2] < -0.06 or off[2] > 0.06:
        log("stick: implausible tip offset", [round(x, 4) for x in off])
        return None
    # stick axis: principal direction of the points in the lowest 5 cm, linked to the tip
    seg = [p for p in pts if p[2] < z0 + 0.05 and dist(p[:2], tip[:2]) < 0.06]
    direc = None
    rms = None
    for it in range(3):
        if len(seg) < 8:
            break
        c = [sum(p[k] for p in seg) / len(seg) for k in range(3)]
        cov = [[0.0] * 3 for k in range(3)]
        for p in seg:
            d = [p[k] - c[k] for k in range(3)]
            for a in range(3):
                for b in range(3):
                    cov[a][b] += d[a] * d[b]
        v = [0.0, 0.0, 1.0]
        for k in range(60):
            nv = [sum(cov[a][b] * v[b] for b in range(3)) for a in range(3)]
            nn = math.sqrt(sum(x * x for x in nv))
            if nn < 1e-12:
                break
            v = [x / nn for x in nv]
        if v[2] > 0:
            v = [-x for x in v]
        res = []
        for p in seg:
            d = [p[k] - c[k] for k in range(3)]
            t = sum(d[k] * v[k] for k in range(3))
            res.append(math.sqrt(max(0.0, sum(x * x for x in d) - t * t)))
        rms = math.sqrt(sum(r * r for r in res) / len(res))
        ts = [sum((p[k] - c[k]) * v[k] for k in range(3)) for p in seg]
        span = max(ts) - min(ts)
        direc = v
        keep = [seg[k] for k in range(len(seg)) if res[k] < max(0.005, 2.5 * rms)]
        if len(keep) == len(seg):
            break
        seg = keep
    if direc is not None:
        tilt = math.acos(max(-1.0, min(1.0, -direc[2]))) * 180.0 / math.pi
        ok_dir = rms is not None and rms < 0.008 and span > 0.03 and tilt < 50.0
        log("stick: points", len(pts), "axis pts", len(seg), "tip", [round(x, 4) for x in tip],
            "offset", [round(x, 4) for x in off], "dir", [round(x, 3) for x in direc],
            "tilt(deg)", round(tilt, 2), "rms", round(rms, 4), "span", round(span, 4), "ok", ok_dir)
        if ok_dir:
            out["dir"] = direc
            out["tilt"] = tilt
    else:
        log("stick: tip only", [round(x, 4) for x in tip], "offset", [round(x, 4) for x in off])
    return out


# ----------------------------------------------------------------- quaternions (wxyz)
def qmul(a, b):
    return [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]]


def qnorm(q):
    n = math.sqrt(sum(x * x for x in q))
    return [x / n for x in q]


def qrot(q, v):
    r = qmul(qmul(q, [0.0, v[0], v[1], v[2]]), [q[0], -q[1], -q[2], -q[3]])
    return [r[1], r[2], r[3]]


def q_to_down(direc):
    """Minimal world-frame rotation taking unit vector direc onto (0, 0, -1)."""
    d = [0.0, 0.0, -1.0]
    ax = [direc[1] * d[2] - direc[2] * d[1], direc[2] * d[0] - direc[0] * d[2],
          direc[0] * d[1] - direc[1] * d[0]]
    s = math.sqrt(sum(x * x for x in ax))
    c = sum(direc[k] * d[k] for k in range(3))
    ang = math.atan2(s, c)
    if s < 1e-9:
        return [1.0, 0.0, 0.0, 0.0]
    ax = [x / s for x in ax]
    h = 0.5 * ang
    return [math.cos(h), ax[0] * math.sin(h), ax[1] * math.sin(h), ax[2] * math.sin(h)]


def qlerp(a, b, t):
    if sum(a[k] * b[k] for k in range(4)) < 0:
        b = [-x for x in b]
    return qnorm([(1.0 - t) * a[k] + t * b[k] for k in range(4)])


# ----------------------------------------------------------------- Cartesian motion
def ee_now():
    st, q, eep = current_state()
    return q, pos_of(eep)


def cart_line(p_from, p_to, quat, frame, step_m, max_dq, settle, quat_to=None):
    """Straight Cartesian line from p_from to p_to; orientation blended quat -> quat_to."""
    q, pnow = ee_now()
    d = dist(p_from, p_to)
    nwp = max(1, int(math.ceil(d / WAYPOINT_M)))
    if quat_to is not None:
        dq_ang = 2.0 * math.acos(min(1.0, abs(sum(quat[k] * quat_to[k] for k in range(4)))))
        nwp = max(nwp, int(math.ceil(dq_ang / 0.08)))
    poses = []
    for k in range(1, nwp + 1):
        t = k / float(nwp)
        qu = quat if quat_to is None else qlerp(quat, quat_to, t)
        poses.append(([p_from[i] + t * (p_to[i] - p_from[i]) for i in range(3)], qu))
    sol = ik_chain(poses, frame, q)
    if sol is not None and stepper_ready(q):
        prev_q = list(q)
        prev_p = list(p_from)
        dense = []
        for k in range(len(sol)):
            dp = dist(poses[k][0], prev_p)
            dqm = maxabs(sol[k], prev_q)
            nt = max(1, int(math.ceil(dp / step_m)), int(math.ceil(dqm / max_dq)))
            for m in range(1, nt + 1):
                t = m / float(nt)
                dense.append([prev_q[i] + t * (sol[k][i] - prev_q[i]) for i in range(len(prev_q))])
            prev_q = sol[k]
            prev_p = poses[k][0]
        stream(dense)
        hold(sol[-1], settle)
        return True
    if sol is None:
        log("cart_line: IK chain failed; servoing waypoints")
    # servo fallback: coarser waypoints, loose tolerance between them, tight at the end
    every = max(1, int(round(FALLBACK_WAYPOINT_M / WAYPOINT_M)))
    idx = [k for k in range(len(poses)) if (k + 1) % every == 0 or k == len(poses) - 1]
    seed = q
    ok_all = True
    for k in idx:
        pos, qu = poses[k]
        last = k == len(poses) - 1
        qk = None
        if sol is not None:
            qk = sol[k]
        else:
            try:
                ik = solve_ik(make_pose(pos, qu, frame), seed_joints=list(seed))
                if ik.ok:
                    qk = floats(ik.joint_positions)
                    if qk is None:
                        qk = floats(arm_entry(ik.joint_positions))
            except Exception as exc:
                log("solve_ik raised", short(exc, 160))
        if qk is None:
            ok, s, seed = reach_pose(pos, qu, frame, seed)
            ok_all = ok_all and ok
            continue
        if last:
            ok, s = servo_joints(qk, 0.01, 60)
        else:
            ok, s = servo_joints(qk, 0.03, 25)
        STEPPER["servo_steps"] = STEPPER.get("servo_steps", 0) + s
        ok_all = ok_all and (ok or not last)
        seed = qk
    return ok_all


def dwell(n):
    q = STEPPER.get("last")
    if q is None:
        q, p = ee_now()
    if STEPPER["variant"] is not None:
        for k in range(n):
            if not tick(q, 0.0):
                break


# ----------------------------------------------------------------- drawing
def plan_ticks(targets, step_m):
    tot = 0.0
    for k in range(1, len(targets)):
        tot += dist(targets[k], targets[k - 1])
    return tot / step_m + len(targets) * (NODE_DWELL + 10)


def ik_all_ok(targets, off, z_tcp, quat, frame):
    st, q, eep = current_state()
    seed = q
    for t in targets:
        pose = make_pose([t[0] - off[0], t[1] - off[1], z_tcp], quat, frame)
        try:
            ik = solve_ik(pose, seed_joints=list(seed))
            if not ik.ok:
                return False
            qq = floats(ik.joint_positions)
            if qq is None:
                qq = floats(arm_entry(ik.joint_positions))
            if qq is not None:
                seed = qq
        except Exception as exc:
            log("ik precheck raised", short(exc, 160))
            return False
    return True


def safe_measure(p, z_floor, frame, tag, center=None, half=0.10, zlo=-0.07, zhi=0.05):
    try:
        return measure_stick(p, z_floor, frame, center, half, zlo, zhi)
    except Exception as exc:
        log("stick measurement", tag, "error", short(exc, 200))
    return None


def straighten(meas, quat, targets, z_tip, frame):
    """Rotation that makes the measured stick vertical, if it is sensible and reachable."""
    if meas is None or meas["dir"] is None or meas["tilt"] is None:
        return None
    if meas["tilt"] < VERTICAL_TOL_DEG:
        return None
    qc = q_to_down(meas["dir"])
    qn = qnorm(qmul(qc, quat))
    offn = qrot(qc, meas["off"])
    if not ik_all_ok(targets, offn, z_tip - offn[2], qn, frame):
        log("straighten: IK precheck failed for the straightened orientation; keeping it")
        return None
    return qn, offn


def draw_pattern(targets, z_top, frame, quat):
    z_tip = z_top + TOUCH_ABOVE_TOP
    z_floor = z_top + 0.025
    draw_step = DRAW_STEP_M
    need = plan_ticks(targets, draw_step) + 200
    if need > TICK_BUDGET - STEPPER["ticks"]:
        scale = need / float(max(100, TICK_BUDGET - STEPPER["ticks"]))
        draw_step = min(0.016, draw_step * scale)
        log("tick budget: drawing step raised to", round(draw_step, 4))
    n1 = targets[0]
    q, p = ee_now()
    p_cal = [n1[0], n1[1], z_top + CAL_ABOVE_TOP]
    cart_line(p, p_cal, quat, frame, TRANSIT_STEP_M, 0.03, 20)
    q, p = ee_now()
    log("calibration pose reached", [round(x, 4) for x in (p or [])], "ticks", STEPPER["ticks"])
    quat_use = quat
    rotated = False
    off = [0.0, 0.0, 0.0]
    m1 = safe_measure(p, z_floor, frame, 1)
    if m1 is not None:
        off = m1["off"]
        st1 = straighten(m1, quat, targets, z_tip, frame)
        if st1 is not None:
            quat_use, off = st1
            rotated = True
            log("straightening stick: tilt", round(m1["tilt"], 2), "quat", [round(x, 4) for x in quat_use],
                "predicted offset", [round(x, 4) for x in off])
    p_hov = [n1[0] - off[0], n1[1] - off[1], z_tip + HOVER_ABOVE_TOUCH - off[2]]
    cart_line(p, p_hov, quat, frame, TRANSIT_STEP_M, 0.03, 15, quat_to=quat_use)
    q, p = ee_now()
    if rotated:
        # verify near the predicted tip only: a tilted gripper's body can dip below the tip
        pred = [p[k] + off[k] for k in range(3)]
        m2 = safe_measure(p, z_floor, frame, 2, pred, 0.03, -0.03, 0.04)
        if m2 is not None and dist(m2["tip"], pred) < 0.02:
            log("tip after straightening: measured", [round(x, 4) for x in m2["tip"]],
                "predicted", [round(x, 4) for x in pred])
            off = m2["off"]
        else:
            log("tip after straightening not confirmed; using the predicted offset")
    else:
        m2 = safe_measure(p, z_floor, frame, 2)
        if m2 is not None:
            if m1 is not None and dist(m1["off"], m2["off"]) < 0.015:
                off = [0.5 * (m1["off"][k] + m2["off"][k]) for k in range(3)]
            elif m1 is None:
                off = m2["off"]
            else:
                log("tip measurements disagree; keeping the first (clearer view)")
    result["tip_offset"] = [round(x, 4) for x in off]
    result["quat_used"] = [round(x, 4) for x in quat_use]
    log("tip offset used", [round(x, 4) for x in off], "quat", [round(x, 4) for x in quat_use])
    cur = [n1[0] - off[0], n1[1] - off[1], z_tip - off[2]]
    cart_line(p, cur, quat_use, frame, DRAW_STEP_M, 0.02, 12)
    dwell(NODE_DWELL)
    q, p = ee_now()
    log("node 1 tip at", [round(p[k] + off[k], 4) for k in range(3)] if p else None,
        "target", [round(x, 4) for x in n1], "ticks", STEPPER["ticks"])
    for k in range(1, len(targets)):
        t = targets[k]
        nxt = [t[0] - off[0], t[1] - off[1], z_tip - off[2]]
        cart_line(cur, nxt, quat_use, frame, draw_step, 0.025, 12)
        dwell(NODE_DWELL)
        cur = nxt
        q, p = ee_now()
        log("node", k + 1, "tip at", [round(p[m] + off[m], 4) for m in range(3)] if p else None,
            "target", [round(x, 4) for x in t], "ticks", STEPPER["ticks"])
        if STEPPER["terminated"]:
            log("episode terminated after node", k + 1)
            break
    return True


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

st0, q_start, eep_start = current_state()
n_joints = len(q_start) if q_start is not None else 7
try:
    STEPPER["emb"] = st0.embodiment
except Exception:
    STEPPER["emb"] = None
FRAME = None
try:
    FRAME = eep_start.frame
except Exception:
    FRAME = None
if FRAME is None:
    try:
        FRAME = st0.base_frame
    except Exception:
        FRAME = "world"
QUAT0 = quat_of(eep_start)
if QUAT0 is None:
    QUAT0 = [0.0, 1.0, 0.0, 0.0]   # tool pointing straight down
    log("start orientation unreadable; assuming tool-down")
log("start joints", [round(x, 4) for x in (q_start or [])], "ee", short(eep_start, 200), "frame", FRAME)

frames = None
try:
    video = cam_robomme.get_conditioning_video()
    log("video repr:", short(video, 300))
    log("video keys:", short(keys_of(video), 300))
    frames = resolve_frames(video)
except Exception as exc:
    log("conditioning video error", short(exc, 300))
if frames:
    log("frames", len(frames), "frame0 keys:", short(keys_of(frames[0]), 300))
    result["video_frames"] = len(frames)

img_live = None
try:
    obs_now = get_observation([FRONT])
    img_live = frame_rgb(obs_now, FRONT)
except Exception as exc:
    log("get_observation error", short(exc, 200))
if img_live is None and frames:
    img_live = frame_rgb(frames[-1], FRONT)
    log("live image taken from the last video frame")

live = None
for wt in (200, 170, 140):
    WHITE["t"] = wt
    cand = None
    try:
        if img_live is not None:
            cand = live_grid(img_live, FRAME)
    except Exception as exc:
        log("live grid error", short(exc, 300))
    if cand is not None and (live is None or cand["n"] > live["n"]):
        live = cand
        live["white_t"] = wt
    if live is not None and live["n"] >= 20 and live.get("mapper") is not None:
        break
if live is not None:
    WHITE["t"] = live["white_t"]
    log("live grid chosen at white threshold", live["white_t"], "inliers", live["n"])

demo = None
seq = []
if live is not None and live.get("mapper") is not None and frames:
    try:
        for wt in [live["white_t"]] + [x for x in (200, 170, 140) if x != live["white_t"]]:
            WHITE["t"] = wt
            for k in range(min(3, len(frames))):
                dimg = frame_rgb(frames[k], FRONT)
                if dimg is None:
                    continue
                cand = demo_grid(dimg, live["mapper"])
                if cand is not None and cand["n"] >= 12 and (demo is None or cand["n"] > demo["n"]):
                    demo = cand
                if demo is not None and demo["n"] >= 20:
                    break
            if demo is not None and demo["n"] >= 20:
                break
    except Exception as exc:
        log("demo grid error", short(exc, 300))
        demo = None
    if demo is not None:
        ratio = demo["spacing"] / live["spacing"]
        log("grid scale exec/demo", round(1.0 / ratio, 3), "rotation(deg)",
            round((live["theta"] - demo["theta"]) * 180.0 / math.pi, 2))
        red = []
        stp = []
        try:
            red = red_pattern(frames, demo, live["mapper"], 1000)
        except Exception as exc:
            log("red pattern error", short(exc, 300))
        try:
            stp = state_pattern(frames, demo)
        except Exception as exc:
            log("state pattern error", short(exc, 300))
        if len(red) >= 2:
            seq = red
            result["pattern_source"] = "red"
            if len(stp) > len(red) and is_subsequence(red, stp):
                seq = stp
                result["pattern_source"] = "states(superset of red)"
        elif len(stp) >= 2:
            seq = stp
            result["pattern_source"] = "states"
        if red and stp and red != stp:
            log("pattern sources disagree: red", red, "states", stp)
    else:
        # demo grid unreadable: assume the grid did not move between demo and execution
        try:
            seq = red_pattern(frames, live, live["mapper"], 1000)
            result["pattern_source"] = "red_on_live_grid"
        except Exception as exc:
            log("red-on-live pattern error", short(exc, 300))
            seq = []

done = False
if live is not None and len(seq) >= 2:
    targets = [lattice_node(live, ij[0], ij[1]) for ij in seq]
    result["strategy"] = "grid_pattern"
    result["pattern"] = [list(x) for x in seq]
    log("pattern", seq, "targets", [[round(x, 4) for x in t] for t in targets])
    try:
        draw_pattern(targets, live["z_top"], FRAME, QUAT0)
        done = True
        result["ok"] = True
    except Exception as exc:
        log("draw error", short(exc, 300))
        done = True

if not done and frames:
    log("falling back to replaying the demonstrated states")
    try:
        gr = close_gripper()
    except Exception as exc:
        log("close_gripper error", short(exc))
    plan = None
    try:
        plan = replay_states(frames, n_joints)
    except Exception as exc:
        log("state decode error", short(exc, 300))
    if plan:
        mode = None
        try:
            mode = execute_state_plan(plan)
        except Exception as exc:
            log("state plan execution error", short(exc, 300))
        result["strategy"] = "state_replay:" + str(mode)
        result["ok"] = mode is not None
        done = mode is not None
if not done:
    log("no usable pattern decoded")

st_end, q_end, eep_end = current_state()
result["final_ee"] = pos_of(eep_end)
result["ticks"] = STEPPER["ticks"]
result["servo_steps"] = STEPPER.get("servo_steps", 0)
result["log"] = notes[-80:]
