import math

# RouteStick (RoboMME-Plus).  The conditioning video shows the stick-holding arm tracing a
# route between the round targets that alternate with upright boards; execution happens on a
# re-laid-out board (target spacing scaled, row rotated and shifted), and on some layouts a
# board slides aside for a few seconds when the stick reaches a target next to it.
# Policy: recover the demonstrated stick (TCP) path from the conditioning video, find where the
# demonstration dwelt (the visited targets), detect the execution targets from the front
# depth cloud, fit the planar similarity that carries demo targets onto execution targets,
# map the whole demonstrated path through it, and drive it with per-tick joint targets solved
# by IK.  At each target arrival the program holds briefly and, if the front depth shows a
# board displaced from where it stood at the start, keeps holding until it is back.

GRIP = 0.0             # normalized gripper target: 0 closed (the stick stays held)
LEAD = 1.5             # ticks the command leads the recorded state
MAX_TICK_DELTA = 0.03  # rad per tick; larger joint steps are subdivided
JUMP = 0.15
HOLD_TICKS = 20
MAX_TICKS = 1460       # native budget is 1500 control steps
START_DWELL = 60       # ticks held on the starting target before the route begins
ARRIVE_DWELL = 10      # extra ticks held on every later target arrival
CHANGE_PX = 30         # newly occupied board-height pixels that count as a moved board
MAX_BOARD_WAIT = 160   # ticks; a board excursion lasts roughly 5-6 s at 20 Hz

report = {"task": None, "mode": None, "notes": []}


def note(msg):
    print(msg)
    if len(report["notes"]) < 90:
        report["notes"].append(str(msg)[:300])


# ---------------------------------------------------------------- accessors
def a_frames(o):
    return o.frames
def a_observations(o):
    return o.observations
def a_steps(o):
    return o.steps
def a_data(o):
    return o.data
def a_robot_state(o):
    return o.robot_state
def a_robot(o):
    return o.robot
def a_state(o):
    return o.state
def a_states(o):
    return o.states
def a_joint_positions(o):
    return o.joint_positions
def a_joints(o):
    return o.joints
def a_qpos(o):
    return o.qpos
def a_end_effector_poses(o):
    return o.end_effector_poses
def a_tcp(o):
    return o.tcp
def a_tcp_pose(o):
    return o.tcp_pose
def a_position(o):
    return o.position
def a_observation(o):
    return o.observation
def a_obs(o):
    return o.obs
def a_proprio(o):
    return o.proprio
def a_arms(o):
    return o.arms
def a_eef(o):
    return o.eef
def a_ee_pose(o):
    return o.ee_pose
def a_robot_states(o):
    return o.robot_states
def a_joint_states(o):
    return o.joint_states
def a_metadata(o):
    return o.metadata
def a_video(o):
    return o.video
def a_records(o):
    return o.records

def a_cameras(o):
    return o.cameras
def a_rgb(o):
    return o.rgb
def a_image(o):
    return o.image
def a_images(o):
    return o.images
def a_color(o):
    return o.color
def a_front(o):
    return o.front
def a_front_rgb(o):
    return o.front_rgb
def a_joint_state(o):
    return o.joint_state
def a_eef_state(o):
    return o.eef_state
def a_end_effector_pose(o):
    return o.end_effector_pose
def a_tcp_position(o):
    return o.tcp_position
def a_pose(o):
    return o.pose


ATTRS = [
    ("frames", a_frames), ("observations", a_observations), ("steps", a_steps),
    ("data", a_data), ("robot_state", a_robot_state), ("robot", a_robot),
    ("state", a_state), ("states", a_states), ("joint_positions", a_joint_positions),
    ("joints", a_joints), ("qpos", a_qpos), ("end_effector_poses", a_end_effector_poses),
    ("tcp", a_tcp), ("tcp_pose", a_tcp_pose), ("position", a_position),
    ("observation", a_observation), ("obs", a_obs), ("proprio", a_proprio),
    ("arms", a_arms), ("eef", a_eef), ("ee_pose", a_ee_pose),
    ("robot_states", a_robot_states), ("joint_states", a_joint_states),
    ("metadata", a_metadata), ("video", a_video), ("records", a_records),
    ("cameras", a_cameras),
    ("rgb", a_rgb),
    ("image", a_image),
    ("images", a_images),
    ("color", a_color),
    ("front", a_front),
    ("front_rgb", a_front_rgb),
    ("joint_state", a_joint_state),
    ("eef_state", a_eef_state),
    ("end_effector_pose", a_end_effector_pose),
    ("tcp_position", a_tcp_position),
    ("pose", a_pose),
]


def to_mapping_keys(o):
    try:
        ks = list(o.keys())
        return ks
    except Exception:
        return None


def get_shape(o):
    try:
        shp = o.shape
        return [int(s) for s in shp]
    except Exception:
        return None


def is_number(x):
    try:
        if x is True or x is False:
            return False
        float(x)
        s = str(x)
        return len(s) < 40
    except Exception:
        return False


def seq_len(o):
    if to_mapping_keys(o) is not None:
        return None
    try:
        s = str(o)
        if len(s) > 0 and (s[0] == "'" or s[0] == '"'):
            pass
    except Exception:
        pass
    try:
        if o + "" == o:   # strings are not sequences of frames
            return None
    except Exception:
        pass
    try:
        n = len(o)
        o[0] if n > 0 else None
        return n
    except Exception:
        return None


def numeric_vector(o):
    """Return a list of floats if o is a short flat numeric vector, else None."""
    shp = get_shape(o)
    if shp is not None:
        if len(shp) != 1 or shp[0] < 3 or shp[0] > 16:
            return None
        try:
            return [float(v) for v in o.tolist()]
        except Exception:
            pass
    n = seq_len(o)
    if n is None or n < 3 or n > 16:
        return None
    out = []
    for i in range(n):
        if not is_number(o[i]):
            return None
        out.append(float(o[i]))
    return out


def numeric_matrix(o):
    """Return list of float rows if o is an (N, d) numeric matrix, else None."""
    shp = get_shape(o)
    if shp is not None:
        if len(shp) != 2 or shp[1] < 3 or shp[1] > 16 or shp[0] < 2:
            return None
        try:
            return [[float(v) for v in row] for row in o.tolist()]
        except Exception:
            return None
    n = seq_len(o)
    if n is None or n < 2:
        return None
    first = numeric_vector(o[0])
    if first is None:
        return None
    rows = []
    for i in range(n):
        r = numeric_vector(o[i])
        if r is None or len(r) != len(first):
            return None
        rows.append(r)
    return rows


def explore(o, path, depth, out, budget):
    """Collect (path, kind, value) for numeric vectors/matrices and frame lists."""
    if depth > 6 or budget[0] <= 0:
        return
    budget[0] -= 1
    shp = get_shape(o)
    if shp is not None and len(shp) >= 3:
        out.append((path, "image", shp))
        return
    if shp is not None and len(shp) == 2 and shp[0] * shp[1] > 200000:
        out.append((path, "bigarray", shp))
        return
    vec = numeric_vector(o)
    if vec is not None:
        out.append((path, "vector", vec))
        return
    mat = numeric_matrix(o)
    if mat is not None:
        out.append((path, "matrix", mat))
        return
    ks = to_mapping_keys(o)
    if ks is not None:
        for k in ks:
            try:
                child = o[k]
            except Exception:
                continue
            explore(child, path + [("key", k)], depth + 1, out, budget)
        return
    n = seq_len(o)
    if n is not None and n > 0:
        out.append((path, "sequence", n))
        explore(o[0], path + [("idx", 0)], depth + 1, out, budget)
        return
    # contract object: try known attributes
    found_attr = False
    for name, fn in ATTRS:
        try:
            child = fn(o)
        except Exception:
            continue
        if child is None:
            continue
        found_attr = True
        explore(child, path + [("attr", name)], depth + 1, out, budget)
    for meth in ("to_dict", "model_dump", "as_dict"):
        try:
            if meth == "to_dict":
                d = o.to_dict()
            elif meth == "model_dump":
                d = o.model_dump()
            else:
                d = o.as_dict()
        except Exception:
            continue
        explore(d, path + [("call", meth)], depth + 1, out, budget)
        break


ATTR_FN = {}
for attr_pair in ATTRS:
    ATTR_FN[attr_pair[0]] = attr_pair[1]


def follow(o, path):
    cur = o
    for kind, key in path:
        if kind == "key":
            cur = cur[key]
        elif kind == "idx":
            cur = cur[key]
        elif kind == "attr":
            cur = ATTR_FN[key](cur)
        elif kind == "call":
            if key == "to_dict":
                cur = cur.to_dict()
            elif key == "model_dump":
                cur = cur.model_dump()
            else:
                cur = cur.as_dict()
    return cur


def path_str(path):
    parts = []
    for kind, key in path:
        if kind == "idx":
            parts.append("[" + str(key) + "]")
        else:
            parts.append("." + str(key))
    return "".join(parts)


def series_from_candidates(video, cands):
    """Turn exploration hits into named series: list of (name, rows)."""
    series = []
    processed = 0
    for path, kind, value in cands:
        if kind == "vector":
            if len(value) not in (3, 6, 7, 8, 9) or processed >= 40:
                continue
            processed += 1
        if kind == "matrix":
            has_idx = False
            for step_part in path:
                if step_part[0] == "idx":
                    has_idx = True
            if not has_idx:
                series.append((path_str(path), value))
        elif kind == "vector":
            # find the frame-sequence index in the path (first ("idx", 0))
            pos = None
            for i in range(len(path)):
                if path[i][0] == "idx":
                    pos = i
                    break
            if pos is None:
                continue
            try:
                seq = follow(video, path[:pos])
                n = len(seq)
            except Exception:
                continue
            rows = []
            ok = True
            for fi in range(n):
                try:
                    v = numeric_vector(follow(seq[fi], path[pos + 1:]))
                except Exception:
                    v = None
                if v is None:
                    ok = False
                    break
                rows.append(v)
            if ok and len(rows) >= 2:
                series.append((path_str(path[:pos]) + "[*]" + path_str(path[pos + 1:]), rows))
    return series


def maxabs(a, b):
    m = 0.0
    for i in range(min(len(a), len(b))):
        d = abs(a[i] - b[i])
        if d > m:
            m = d
    return m


def adaptive_jump(rows, floor):
    deltas = sorted(maxabs(rows[i], rows[i - 1]) for i in range(1, len(rows)))
    if not deltas:
        return floor
    p90 = deltas[int(0.9 * (len(deltas) - 1))]
    return max(floor, 3.0 * p90)


def drop_trailing_start(rows, ref, tol):
    """The video ends with the first execution observation; drop that frame."""
    if len(rows) > 3 and maxabs(rows[-1], ref) < tol:
        return rows[:-1]
    return rows


def longest_continuous(rows, jump):
    best_s, best_e = 0, 0
    s = 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or maxabs(rows[i], rows[i - 1]) > jump:
            if i - s > best_e - best_s:
                best_s, best_e = s, i
            s = i
    return rows[best_s:best_e]



NUM_CHARS = "0123456789.-+eE"


def parse_vector_after(text, pos):
    """Parse the first bracketed run of numbers at or after pos. Returns (vector, end_pos)."""
    lb = text.find("[", pos)
    if lb < 0 or lb - pos > 40:
        return None, pos + 1
    # skip nested opening brackets
    i = lb
    while i < len(text) and text[i] == "[":
        i += 1
    rb = text.find("]", i)
    if rb < 0:
        return None, pos + 1
    body = text[i:rb]
    if "[" in body or "..." in body:
        return None, rb
    vals = []
    tok = ""
    for ch in body + ",":
        if ch in NUM_CHARS:
            tok += ch
        else:
            if tok:
                try:
                    vals.append(float(tok))
                except Exception:
                    return None, rb
                tok = ""
            elif ch not in " ,\n\t\r(":
                if ch == ")":
                    continue
                return None, rb
    return vals, rb


def repr_series(text, token, dims):
    rows = []
    pos = 0
    while True:
        j = text.find(token, pos)
        if j < 0:
            break
        vec, endp = parse_vector_after(text, j + len(token))
        if vec is not None and len(vec) in dims:
            rows.append(vec)
        pos = max(endp, j + len(token))
    return rows


# ---------------------------------------------------------------- robot io
def robot_joints():
    st = get_robot_state()
    q = st.joint_positions["primary"]
    return [float(v) for v in q]


def is_terminal(res):
    for fn in (term_a, term_b, term_c, term_d):
        try:
            if bool(fn(res)):
                return True
        except Exception:
            pass
    return False
def term_a(r):
    return r.terminated
def term_b(r):
    return r.truncated
def term_c(r):
    return r.done
def term_d(r):
    return r.terminal


EXEC = {"mode": None, "embodiment": None, "ticks": 0, "stopped": False, "last": None}


def send(target):
    """One control tick toward an absolute joint target. Returns False when the episode ended."""
    if EXEC["stopped"]:
        return False
    tgt = [float(v) for v in target[:7]]
    modes = [EXEC["mode"]] if EXEC["mode"] is not None else ["step_emb", "step", "servo"]
    last_err = None
    for mode in modes:
        try:
            if mode == "step_emb":
                cmd = ArmCommand("joint_position", tgt, gripper_position=GRIP, embodiment=EXEC["embodiment"])
                res = step(RobotAction(arms={"primary": cmd}))
            elif mode == "step":
                cmd = ArmCommand("joint_position", tgt, gripper_position=GRIP)
                res = step(RobotAction(arms={"primary": cmd}))
            else:
                res = move_to_joints(tgt, tolerance=0.05, max_steps=1)
            try:
                err = res.error
            except Exception:
                err = None
            okv = True
            try:
                okv = bool(res.ok)
            except Exception:
                okv = True
            if mode != "servo" and (not okv) and err is not None and EXEC["mode"] is None:
                last_err = err
                continue
            if EXEC["mode"] is None:
                EXEC["mode"] = mode
                note("control mode " + mode)
            EXEC["ticks"] += 1
            if is_terminal(res):
                EXEC["stopped"] = True
                note("episode terminated after " + str(EXEC["ticks"]) + " ticks")
                return False
            return True
        except Exception as exc:
            last_err = exc
            if EXEC["mode"] is not None:
                note("control error: " + str(exc)[:200])
                EXEC["stopped"] = True
                return False
    note("no control mode worked: " + str(last_err)[:200])
    EXEC["stopped"] = True
    return False


def densify(rows, max_delta):
    dense = [rows[0]]
    for i in range(1, len(rows)):
        a = rows[i - 1]
        b = rows[i]
        m = int(math.ceil(maxabs(a, b) / max_delta))
        if m < 1:
            m = 1
        for k in range(1, m + 1):
            t = float(k) / m
            dense.append([a[j] + (b[j] - a[j]) * t for j in range(7)])
    return dense


def sample(dense, t):
    if t <= 0:
        return dense[0]
    if t >= len(dense) - 1:
        return dense[-1]
    i = int(math.floor(t))
    f = t - i
    a = dense[i]
    b = dense[i + 1]
    return [a[j] + (b[j] - a[j]) * f for j in range(7)]


def replay(path_rows):
    q0 = robot_joints()
    rows = [r[:7] for r in path_rows]
    # approach the start of the demonstrated path if the arm is not already there
    if maxabs(q0, rows[0]) > 0.01:
        note("start offset " + str(round(maxabs(q0, rows[0]), 4)) + " rad; prepending approach")
        rows = [q0] + rows
    dense = densify(rows, MAX_TICK_DELTA)
    note("replay ticks " + str(len(dense)))
    k = 0
    while k < len(dense) and EXEC["ticks"] < MAX_TICKS:
        if not send(sample(dense, k + LEAD)):
            return
        k += 1
    final = dense[-1]
    for h in range(HOLD_TICKS):
        if EXEC["ticks"] >= MAX_TICKS:
            break
        if not send(final):
            return
        try:
            if maxabs(robot_joints(), final) < 0.004:
                break
        except Exception:
            pass


# ---------------------------------------------------------------- tcp -> joints
def tcp_rows_to_joints(align_rows, path_pts, q0):
    st = get_robot_state()
    base = st.base_frame
    ee = st.end_effector_poses["primary"]
    cur = [float(v) for v in ee.position]
    quat = [float(v) for v in ee.quaternion_wxyz]
    # the video ends with the first execution observation: align its frame to the robot's
    ref_first = align_rows[0][:3]
    ref_last = align_rows[-1][:3]
    d_first = math.sqrt(sum((cur[i] - ref_first[i]) ** 2 for i in range(3)))
    d_last = math.sqrt(sum((cur[i] - ref_last[i]) ** 2 for i in range(3)))
    ref = ref_last if d_last <= d_first else ref_first
    off = [cur[i] - ref[i] for i in range(3)]
    note("tcp frame offset " + str([round(v, 4) for v in off]))
    pts = [[r[i] + off[i] for i in range(3)] for r in path_pts]
    joints = []
    seed = q0
    stride = 1
    if len(pts) > 400:
        stride = 2
    idxs = list(range(0, len(pts), stride))
    if idxs[-1] != len(pts) - 1:
        idxs.append(len(pts) - 1)
    fails = 0
    for i in idxs:
        p = pts[i]
        try:
            ik = solve_ik(Pose((p[0], p[1], p[2]), (quat[0], quat[1], quat[2], quat[3]), base), seed_joints=seed)
        except Exception as exc:
            fails += 1
            if fails < 3:
                note("solve_ik error " + str(exc)[:150])
            continue
        if not ik.ok:
            fails += 1
            continue
        q = [float(v) for v in ik.joint_positions][:7]
        joints.append(q)
        seed = q
    note("ik failures " + str(fails))
    return joints


def tcp_token(lname):
    for bad in ("action", "quaternion", "vel", "rgb", "depth", "extrinsic", "intrinsic", "_k", "camera", "target", "goal"):
        if bad in lname:
            return False
    for good in ("tcp", "eef", "end_effector", "ee_pos", "ee_pose", "position", "pose"):
        if good in lname:
            return True
    return False



# ---------------------------------------------------------------- generic helpers
def tolist_any(o):
    try:
        return o.tolist()
    except Exception:
        pass
    try:
        return [tolist_any(o[i]) for i in range(len(o))]
    except Exception:
        return o


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def dist3(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def median(vals):
    s = sorted(vals)
    if not s:
        return None
    return s[len(s) // 2]


def quantile(vals, q):
    s = sorted(vals)
    if not s:
        return None
    i = int(q * (len(s) - 1))
    return s[i]


def r4(v):
    try:
        return [round(float(x), 4) for x in v]
    except Exception:
        return v


# ---------------------------------------------------------------- similarity (2D, complex form)
def apply_sim(T, p):
    # T = (mr, mi, tx, ty): p' = m * p + t (complex multiplication)
    mr, mi, tx, ty = T
    return [mr * p[0] - mi * p[1] + tx, mi * p[0] + mr * p[1] + ty]


def sim_from_two(a, b, c, d):
    # map a->c and b->d
    ux = b[0] - a[0]
    uy = b[1] - a[1]
    vx = d[0] - c[0]
    vy = d[1] - c[1]
    den = ux * ux + uy * uy
    if den < 1e-9:
        return None
    # m = v / u
    mr = (vx * ux + vy * uy) / den
    mi = (vy * ux - vx * uy) / den
    tx = c[0] - (mr * a[0] - mi * a[1])
    ty = c[1] - (mi * a[0] + mr * a[1])
    return (mr, mi, tx, ty)


def sim_lsq(src, dst):
    n = len(src)
    if n < 2:
        return None
    ax = sum(p[0] for p in src) / n
    ay = sum(p[1] for p in src) / n
    bx = sum(p[0] for p in dst) / n
    by = sum(p[1] for p in dst) / n
    num_r = 0.0
    num_i = 0.0
    den = 0.0
    for i in range(n):
        px = src[i][0] - ax
        py = src[i][1] - ay
        qx = dst[i][0] - bx
        qy = dst[i][1] - by
        # (q) * conj(p)
        num_r += qx * px + qy * py
        num_i += qy * px - qx * py
        den += px * px + py * py
    if den < 1e-9:
        return None
    mr = num_r / den
    mi = num_i / den
    tx = bx - (mr * ax - mi * ay)
    ty = by - (mi * ax + mr * ay)
    return (mr, mi, tx, ty)


def sim_scale(T):
    return math.sqrt(T[0] * T[0] + T[1] * T[1])


def sim_angle_deg(T):
    return math.degrees(math.atan2(T[1], T[0]))


# ---------------------------------------------------------------- Panda kinematics (fallback when the video only has joints)
PANDA_DH = [(0.0, 0.333, 0.0), (0.0, 0.0, -math.pi / 2), (0.0, 0.316, math.pi / 2),
            (0.0825, 0.0, math.pi / 2), (-0.0825, 0.384, -math.pi / 2), (0.0, 0.0, math.pi / 2),
            (0.088, 0.0, math.pi / 2)]


def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def dh_mat(a, d, al, th):
    ca = math.cos(al)
    sa = math.sin(al)
    ct = math.cos(th)
    st = math.sin(th)
    return [[ct, -st, 0.0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0.0, 0.0, 0.0, 1.0]]


def panda_flange(q):
    M = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    for i in range(7):
        a, d, al = PANDA_DH[i]
        M = mat_mul(M, dh_mat(a, d, al, q[i]))
    M = mat_mul(M, dh_mat(0.0, 0.107, 0.0, 0.0))
    return M


def fk_tool(q, tool_len):
    M = panda_flange(q)
    return [M[i][3] + M[i][2] * tool_len for i in range(3)]


# ---------------------------------------------------------------- robot state
def ee_pose_now():
    st = get_robot_state()
    ee = st.end_effector_poses["primary"]
    pos = [float(v) for v in tolist_any(ee.position)]
    quat = None
    try:
        quat = [float(v) for v in tolist_any(ee.quaternion_wxyz)]
    except Exception:
        quat = None
    if quat is None or len(quat) != 4:
        try:
            quat = [float(v) for v in tolist_any(ee.orientation)]
        except Exception:
            quat = None
    if quat is None or len(quat) != 4:
        quat = [0.0, 1.0, 0.0, 0.0]
    return pos, quat


def base_frame_name():
    try:
        return get_robot_state().base_frame
    except Exception:
        return "robot_base"


# ---------------------------------------------------------------- point clouds
SCENE = {"H": None, "W": None, "mask": None, "baseline": None, "table_z": 0.0, "mask_kind": None}


def camera_dims(cam):
    H = None
    W = None
    try:
        obs = get_observation([cam])
        cams = obs.cameras
        c = cams[cam]
        img = None
        for fn in (cam_rgb_a, cam_rgb_b, cam_rgb_c, cam_rgb_d):
            try:
                img = fn(c)
                if img is not None:
                    break
            except Exception:
                img = None
        if img is not None:
            shp = get_shape(img)
            if shp is not None and len(shp) >= 2:
                H = shp[0]
                W = shp[1]
    except Exception as exc:
        note("camera dims via observation failed: " + str(exc)[:120])
    return H, W


def cam_rgb_a(c):
    return c.rgb
def cam_rgb_b(c):
    return c.image
def cam_rgb_c(c):
    return c.color
def cam_rgb_d(c):
    return c["rgb"]


def pc_points(pc):
    for fn in (pc_pts_a, pc_pts_b, pc_pts_c):
        try:
            p = fn(pc)
            if p is not None:
                return tolist_any(p)
        except Exception:
            pass
    return None
def pc_pts_a(pc):
    return pc.points
def pc_pts_b(pc):
    return pc.xyz
def pc_pts_c(pc):
    return pc.positions


def full_cloud(cam, frame):
    """Project every pixel of the camera into `frame`. Returns list of [x,y,z] or None."""
    if SCENE["mask"] is None:
        H, W = camera_dims(cam)
        if H is None:
            H, W = 256, 256
            note("camera dims unknown; assuming 256x256")
        SCENE["H"] = H
        SCENE["W"] = W
        SCENE["mask"] = [[True for u in range(W)] for v in range(H)]
    try:
        pc = mask_to_point_cloud(SCENE["mask"], cam, target_frame=frame)
    except Exception as exc:
        note("mask_to_point_cloud(full) failed: " + str(exc)[:200])
        try:
            pc = mask_to_point_cloud(SCENE["mask"], cam, frame)
        except Exception as exc2:
            note("mask_to_point_cloud(full, positional) failed: " + str(exc2)[:200])
            return None
    pts = pc_points(pc)
    if pts is None or len(pts) < 100:
        try:
            note("full cloud empty; error " + str(pc.error)[:200])
        except Exception:
            note("full cloud empty")
        return None
    return pts


def estimate_table_z(pts):
    # mode of z over 2 mm bins
    hist = {}
    for p in pts:
        z = p[2]
        if not (z > -5.0 and z < 5.0):
            continue
        k = int(math.floor(z / 0.002))
        hist[k] = hist.get(k, 0) + 1
    best = None
    for k in hist:
        if best is None or hist[k] > hist[best]:
            best = k
    if best is None:
        return 0.0
    return (best + 0.5) * 0.002


def grid_components(points, cell):
    cells = {}
    for i in range(len(points)):
        p = points[i]
        key = (int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell)))
        if key in cells:
            cells[key].append(i)
        else:
            cells[key] = [i]
    seen = set()
    comps = []
    for key in cells:
        if key in seen:
            continue
        stack = [key]
        seen.add(key)
        members = []
        while stack:
            k = stack.pop()
            members.extend(cells[k])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nk = (k[0] + dx, k[1] + dy)
                    if nk in cells and nk not in seen:
                        seen.add(nk)
                        stack.append(nk)
        comps.append(members)
    return comps


def detect_targets_geometric(pts, center_xy, table_z):
    """Flat round targets: compact clusters 0.7-4 cm above the table, away from tall objects."""
    low = []
    high = []
    for p in pts:
        if not (p[2] > -5.0 and p[2] < 5.0 and p[0] > -5.0 and p[0] < 5.0 and p[1] > -5.0 and p[1] < 5.0):
            continue
        if dist2(p, center_xy) > 0.75:
            continue
        h = p[2] - table_z
        if 0.007 < h < 0.040:
            low.append(p)
        elif 0.045 <= h < 0.30:
            high.append(p)
    note("geometric detector: low pts " + str(len(low)) + " high pts " + str(len(high)))
    # high-point occupancy grid for adjacency rejection
    hcell = {}
    for p in high:
        hcell[(int(math.floor(p[0] / 0.01)), int(math.floor(p[1] / 0.01)))] = True
    comps = grid_components(low, 0.008)
    cands = []
    for members in comps:
        if len(members) < 8:
            continue
        cx = sum(low[i][0] for i in members) / len(members)
        cy = sum(low[i][1] for i in members) / len(members)
        ext = max(dist2(low[i], [cx, cy]) for i in members)
        topz = quantile([low[i][2] for i in members], 0.9)
        near_high = 0
        kx = int(math.floor(cx / 0.01))
        ky = int(math.floor(cy / 0.01))
        for dx in (-3, -2, -1, 0, 1, 2, 3):
            for dy in (-3, -2, -1, 0, 1, 2, 3):
                if (kx + dx, ky + dy) in hcell:
                    near_high += 1
        ok = ext <= 0.03 and near_high == 0
        note("  target cand n=" + str(len(members)) + " c=" + str(r4([cx, cy])) + " ext=" + str(round(ext, 3)) +
             " near_high=" + str(near_high) + " top=" + str(round(topz - table_z, 3)) + (" OK" if ok else " rej"))
        if ok:
            cands.append([cx, cy, topz, len(members)])
    return cands, high


def detect_targets_sam(frame, table_z):
    out = []
    for prompt in ("white round button", "small white disc", "round target marker", "white circle"):
        try:
            seg = segment_text("front", prompt)
        except Exception as exc:
            note("segment_text error " + str(exc)[:120])
            continue
        try:
            if not seg.ok:
                continue
            cands = seg.segmentations
        except Exception:
            continue
        found = []
        for k in range(min(len(cands), 12)):
            try:
                pc = mask_to_point_cloud(cands[k], "front", target_frame=frame)
                pts = pc_points(pc)
            except Exception:
                continue
            if pts is None or len(pts) < 5:
                continue
            zs = [p[2] for p in pts]
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            ext = max(dist2(p, [cx, cy]) for p in pts)
            topz = quantile(zs, 0.9)
            if topz - table_z < 0.05 and ext < 0.04:
                dup = False
                for f in found:
                    if dist2(f, [cx, cy]) < 0.03:
                        dup = True
                if not dup:
                    found.append([cx, cy, topz, len(pts)])
        note("sam prompt '" + prompt + "' -> " + str(len(found)) + " targets")
        if len(found) >= 3:
            return found
        if len(found) > len(out):
            out = found
    return out


def line_filter(cands):
    """Keep candidates consistent with one line (targets are laid out along a row)."""
    if len(cands) <= 3:
        return cands
    pts = cands
    for it in range(3):
        n = len(pts)
        mx = sum(p[0] for p in pts) / n
        my = sum(p[1] for p in pts) / n
        sxx = sum((p[0] - mx) ** 2 for p in pts)
        syy = sum((p[1] - my) ** 2 for p in pts)
        sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
        ang = 0.5 * math.atan2(2 * sxy, sxx - syy)
        dx = math.cos(ang)
        dy = math.sin(ang)
        res = [abs(-(p[0] - mx) * dy + (p[1] - my) * dx) for p in pts]
        worst = max(range(n), key=lambda_free_index(res))
        if res[worst] > 0.04 and n > 3:
            pts = [pts[i] for i in range(n) if i != worst]
        else:
            break
    return pts


def lambda_free_index(res):
    def key(i):
        return res[i]
    return key


# ---------------------------------------------------------------- demo trajectory analysis
def find_dwells(path, route_z):
    """Return list of (start_index, end_index, xy) for still segments at route height."""
    out = []
    n = len(path)
    i = 1
    while i < n:
        sp = dist2(path[i], path[i - 1])
        if sp < 0.0015 and abs(path[i][2] - route_z) < 0.025:
            j = i
            while j + 1 < n and dist2(path[j + 1], path[j]) < 0.0015 and abs(path[j + 1][2] - route_z) < 0.025:
                j += 1
            s = i - 1
            xy = [sum(path[k][0] for k in range(s, j + 1)) / (j + 1 - s), sum(path[k][1] for k in range(s, j + 1)) / (j + 1 - s)]
            out.append([s, j, xy])
            i = j + 1
        else:
            i += 1
    # merge dwells that are at the same place and adjacent in time (descent jitter)
    merged = []
    for d in out:
        if merged and dist2(merged[-1][2], d[2]) < 0.02 and d[0] - merged[-1][1] < 8:
            merged[-1][1] = d[1]
        else:
            merged.append(d)
    return merged


def cluster_points(xys, radius):
    cl = []
    for p in xys:
        hit = None
        for c in cl:
            if dist2([c[0] / c[2], c[1] / c[2]], p) < radius:
                hit = c
                break
        if hit is None:
            cl.append([p[0], p[1], 1])
        else:
            hit[0] += p[0]
            hit[1] += p[1]
            hit[2] += 1
    return [[c[0] / c[2], c[1] / c[2]] for c in cl]


# ---------------------------------------------------------------- demo image targets (tie-breaker only)
def demo_image_targets(img, exec_pts, W, H, table_z):
    """Bright unsaturated blobs in the first demo frame, located through the execution cloud
    at the same pixels (fixed camera).  Approximate (about 1 cm bias); used only to rank
    correspondence hypotheses."""
    try:
        rows = tolist_any(img)
        if len(rows) != H or len(rows[0]) != W:
            note("demo image dims mismatch")
            return []
    except Exception as exc:
        note("demo image unreadable: " + str(exc)[:100])
        return []
    if exec_pts is None or len(exec_pts) != H * W:
        note("exec cloud is not one point per pixel; demo image targets skipped")
        return []
    sel = []
    scale = 1.0
    try:
        mxall = 0.0
        for v in range(0, H, 16):
            for u in range(0, W, 16):
                px = rows[v][u]
                m = max(float(px[0]), float(px[1]), float(px[2]))
                if m > mxall:
                    mxall = m
        if mxall <= 1.0:
            scale = 255.0
    except Exception:
        return []
    for v in range(H):
        row = rows[v]
        for u in range(W):
            px = row[u]
            r = float(px[0]) * scale
            g = float(px[1]) * scale
            b = float(px[2]) * scale
            mx = max(r, g, b)
            mn = min(r, g, b)
            if mx > 150 and (mx - mn) < 0.03 * mx:
                p = exec_pts[v * W + u]
                if p[2] - table_z < 0.03 and p[2] - table_z > -0.03:
                    sel.append([p[0], p[1], 0.0])
    comps = grid_components(sel, 0.008)
    out = []
    for members in comps:
        if len(members) < 10:
            continue
        cx = sum(sel[i][0] for i in members) / len(members)
        cy = sum(sel[i][1] for i in members) / len(members)
        ext = max(dist2(sel[i], [cx, cy]) for i in members)
        if ext < 0.035:
            out.append([cx, cy])
    note("demo image targets " + str([r4(p) for p in out]))
    return out


# ---------------------------------------------------------------- correspondence
def choose_transform(visited, exec_t, img_t):
    if len(visited) < 2 or len(exec_t) < 2:
        return None, "insufficient targets"
    best_pair = None
    bd = -1.0
    for i in range(len(visited)):
        for j in range(len(visited)):
            if i != j:
                d = dist2(visited[i], visited[j])
                if d > bd:
                    bd = d
                    best_pair = (i, j)
    pa = visited[best_pair[0]]
    pb = visited[best_pair[1]]
    cen = [sum(p[0] for p in visited) / len(visited), sum(p[1] for p in visited) / len(visited)]
    hyps = []
    for c in range(len(exec_t)):
        for d in range(len(exec_t)):
            if c == d:
                continue
            T = sim_from_two(pa, pb, exec_t[c], exec_t[d])
            if T is None:
                continue
            s = sim_scale(T)
            ang = sim_angle_deg(T)
            if s < 0.7 or s > 1.4 or abs(ang) > 30.0:
                continue
            res = 0.0
            for v in visited:
                q = apply_sim(T, v)
                res += min(dist2(q, e) for e in exec_t)
            res /= len(visited)
            disp = dist2(apply_sim(T, cen), cen)
            img_term = 0.0
            if img_t:
                acc = 0.0
                for v in img_t:
                    q = apply_sim(T, v)
                    acc += min(0.1, min(dist2(q, e) for e in exec_t))
                img_term = acc / len(img_t)
            hyps.append([res, disp, img_term, T])
    if not hyps:
        return None, "no plausible hypothesis"
    rmin = min(h[0] for h in hyps)
    good = [h for h in hyps if h[0] <= rmin + 0.008 and h[0] < 0.025]
    if not good:
        return None, "residual too large " + str(round(rmin, 4))
    good.sort(key=hyp_key)
    for h in good[:4]:
        note("hyp res=" + str(round(h[0], 4)) + " disp=" + str(round(h[1], 3)) + " img=" + str(round(h[2], 3)) +
             " scale=" + str(round(sim_scale(h[3]), 3)) + " rot=" + str(round(sim_angle_deg(h[3]), 1)))
    T = good[0][3]
    # refine with all nearest matches
    src = []
    dst = []
    for v in visited:
        q = apply_sim(T, v)
        k = min(range(len(exec_t)), key=lambda_free_dist(exec_t, q))
        if dist2(q, exec_t[k]) < 0.03:
            src.append(v)
            dst.append(exec_t[k])
    if len(src) >= 2:
        T2 = sim_lsq(src, dst)
        if T2 is not None and 0.7 < sim_scale(T2) < 1.4 and abs(sim_angle_deg(T2)) < 30.0:
            T = T2
    return T, "ok"


def hyp_key(h):
    return h[1] + 2.0 * h[2]


def lambda_free_dist(pts, q):
    def key(i):
        return dist2(pts[i], q)
    return key


# ---------------------------------------------------------------- control
def drive(target):
    """Command `target`, subdividing from the last command so no tick moves a joint more than
    MAX_TICK_DELTA."""
    last = EXEC["last"]
    if last is None:
        last = target
    m = int(math.ceil(maxabs(last, target) / MAX_TICK_DELTA))
    if m < 1:
        m = 1
    for sub in range(1, m + 1):
        if EXEC["ticks"] >= MAX_TICKS:
            return False
        t = float(sub) / m
        q = [last[j] + (target[j] - last[j]) * t for j in range(7)]
        if not send(q):
            return False
        EXEC["last"] = q
    return True


def hold_ticks(q, n):
    if not drive(q):
        return False
    for k in range(n):
        if EXEC["ticks"] >= MAX_TICKS:
            return False
        if not send(q):
            return False
    return True


IKCORR = [0.0, 0.0, 0.0]


def probe_ik(tcp, quat, frame, q_now):
    """Solve IK for the pose the arm already holds.  If the solution's flange differs from the
    current flange, the IK model places a different tool point; shift every target to match."""
    q = solve_point(tcp, quat, frame, q_now)
    STATS["solved"] = 0
    if q is None:
        note("ik probe failed")
        return
    try:
        fa = panda_flange(q_now)
        fb = panda_flange(q)
        d = [fb[i][3] - fa[i][3] for i in range(3)]
    except Exception as exc:
        note("ik probe fk failed " + str(exc)[:100])
        return
    note("ik probe joint diff " + str(round(maxabs(q, q_now), 4)) + " flange delta " + str(r4(d)))
    if math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) > 0.006 and maxabs(q, q_now) > 0.01:
        for i in range(3):
            IKCORR[i] = -d[i]
        note("applying ik target correction " + str(r4(IKCORR)))


def solve_point(p, quat, frame, seed):
    p = [p[0] + IKCORR[0], p[1] + IKCORR[1], p[2] + IKCORR[2]]
    try:
        ik = solve_ik(Pose((p[0], p[1], p[2]), (quat[0], quat[1], quat[2], quat[3]), frame), seed_joints=seed)
    except Exception as exc:
        STATS["ik_err"] += 1
        if STATS["ik_err"] < 3:
            note("solve_ik error " + str(exc)[:150])
        return None
    try:
        if not ik.ok:
            STATS["ik_fail"] += 1
            return None
        q = [float(v) for v in tolist_any(ik.joint_positions)][:7]
    except Exception:
        STATS["ik_fail"] += 1
        return None
    if seed is not None and STATS["solved"] > 0 and maxabs(q, seed) > 0.8:
        STATS["ik_jump"] += 1
        return None
    STATS["solved"] += 1
    return q


STATS = {"ik_err": 0, "ik_fail": 0, "ik_jump": 0, "solved": 0}


def joints_for_points(points, quat, frame, seed, stride, must):
    """IK at every `stride`-th point (and at indices in `must`); linear joint interpolation between."""
    n = len(points)
    idxs = list(range(0, n, stride))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)
    sset = set(idxs)
    for m in must:
        if 0 <= m < n and m not in sset:
            sset.add(m)
    idxs = sorted(sset)
    solved = {}
    cur = seed
    for i in idxs:
        q = solve_point(points[i], quat, frame, cur)
        if q is not None:
            solved[i] = q
            cur = q
    keys = sorted(solved.keys())
    if len(keys) < 2:
        return None
    gap = 0
    for i in range(1, len(keys)):
        if keys[i] - keys[i - 1] > gap:
            gap = keys[i] - keys[i - 1]
    note("ik solved " + str(len(keys)) + "/" + str(len(idxs)) + " largest index gap " + str(gap))
    out = []
    kp = 0
    for i in range(n):
        while kp + 1 < len(keys) and keys[kp + 1] <= i:
            kp += 1
        a = keys[kp]
        if i <= keys[0]:
            out.append(solved[keys[0]])
            continue
        if kp + 1 >= len(keys):
            out.append(solved[keys[-1]])
            continue
        b = keys[kp + 1]
        t = float(i - a) / float(b - a)
        qa = solved[a]
        qb = solved[b]
        out.append([qa[j] + (qb[j] - qa[j]) * t for j in range(7)])
    return out


def cart_segment(p0, p1, step_len):
    d = dist3(p0, p1)
    n = max(1, int(math.ceil(d / step_len)))
    return [[p0[j] + (p1[j] - p0[j]) * float(k) / n for j in range(3)] for k in range(1, n + 1)]


# ---------------------------------------------------------------- board motion watch
WATCH = {"enabled": False, "base": None, "line": None, "checks": 0, "waits": 0, "wait_ticks": 0, "reserve": 0}


def seg_dist(p, a, b):
    vx = b[0] - a[0]
    vy = b[1] - a[1]
    L = vx * vx + vy * vy
    if L < 1e-9:
        return dist2(p, a)
    t = ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / L
    t = max(0.0, min(1.0, t))
    return dist2(p, [a[0] + vx * t, a[1] + vy * t])


def changed_count(frame):
    cur = full_cloud("front", frame)
    base = WATCH["base"]
    if cur is None or base is None or len(cur) != len(base):
        return None
    tz = SCENE["table_z"]
    try:
        tcp, q = ee_pose_now()
    except Exception:
        tcp = [0.0, 0.0, 0.0]
    a, b = WATCH["line"]
    cnt = 0
    for i in range(0, len(cur), 2):
        p = cur[i]
        h = p[2] - tz
        if not (h >= 0.03 and h <= 0.10):
            continue
        if dist2(p, tcp) < 0.04:
            continue
        if seg_dist(p, a, b) > 0.14:
            continue
        pb = base[i]
        if (pb[2] - tz) < 0.02 or dist3(p, pb) > 0.02:
            cnt += 1
    WATCH["checks"] += 1
    if WATCH["checks"] <= 40:
        note("board check " + str(WATCH["checks"]) + " tick " + str(EXEC["ticks"]) + " changed px " + str(cnt))
    return cnt


def settle_at(q, dwell, label, frame):
    """Hold at a target; if a board is seen moving, keep holding until it is back."""
    if not hold_ticks(q, dwell):
        return False
    if not WATCH["enabled"]:
        return True
    c = changed_count(frame)
    if c is None:
        return True
    moved = c > CHANGE_PX
    if not moved:
        if not hold_ticks(q, 6):
            return False
        c2 = changed_count(frame)
        moved = c2 is not None and c2 > CHANGE_PX
        c = c2
    if not moved:
        return True
    note("board motion seen at " + label + " (" + str(c) + " px); waiting")
    WATCH["waits"] += 1
    waited = 0
    clean = 0
    timed_out = True
    while waited < MAX_BOARD_WAIT and EXEC["ticks"] + WATCH["reserve"] < MAX_TICKS:
        if not hold_ticks(q, 6):
            return False
        waited += 6
        c = changed_count(frame)
        if c is None:
            timed_out = False
            break
        if c <= CHANGE_PX // 2:
            clean += 1
            if clean >= 2:
                timed_out = False
                break
        else:
            clean = 0
    WATCH["wait_ticks"] += waited
    if timed_out:
        # a change that never goes away is not a board excursion; stop paying for it
        WATCH["enabled"] = False
        note("board watch disabled after an unresolved wait")
    note("board wait done after " + str(waited) + " ticks (last count " + str(c) + ")")
    return True

# ---------------------------------------------------------------- main
def pick_series(series, q_start, tcp_start):
    joint_best = None
    tcp_best = None
    for name, rows in series:
        lname = name.lower()
        d = len(rows[0])
        bad = ("vel" in lname) or ("action" in lname) or ("torque" in lname) or ("target" in lname) or ("goal" in lname)
        if 7 <= d <= 9 and len(rows) >= 5:
            dist = min(maxabs(rows[0][:7], q_start), maxabs(rows[-1][:7], q_start))
            named = ("joint" in lname) or ("qpos" in lname)
            score = dist + (0.0 if named else 0.05) + (0.03 if bad else 0.0)
            note("joint series " + name + " n=" + str(len(rows)) + " d=" + str(d) + " dist=" + str(round(dist, 4)))
            if dist < 0.08 and (joint_best is None or score < joint_best[0]):
                joint_best = (score, name, rows)
        if d in (3, 6, 7) and len(rows) >= 5 and tcp_token(lname) and not bad:
            if d == 7 and (("joint" in lname) or ("qpos" in lname)):
                continue
            # height must agree with the current TCP at one end (frame offsets are planar)
            dz = min(abs(rows[0][2] - tcp_start[2]), abs(rows[-1][2] - tcp_start[2]))
            note("tcp series " + name + " n=" + str(len(rows)) + " d=" + str(d) + " dz=" + str(round(dz, 4)))
            if dz < 0.05 and (tcp_best is None or dz < tcp_best[0]):
                tcp_best = (dz, name, rows)
    return joint_best, tcp_best


def find_front_image(video, cands):
    for path, kind, value in cands:
        if kind != "image":
            continue
        ps = path_str(path).lower()
        if "depth" in ps or "wrist" in ps or "seg" in ps:
            continue
        if not ("front" in ps or "rgb" in ps or "image" in ps or "color" in ps):
            continue
        if len(value) != 3 or value[2] not in (3, 4):
            continue
        try:
            img = follow(video, path)
            note("demo front image at " + path_str(path) + " shape " + str(value))
            return img, value
        except Exception:
            continue
    return None, None


def main():
    try:
        report["task"] = get_task_context().language
    except Exception as exc:
        report["task"] = "unavailable: " + str(exc)[:100]
    note("task: " + str(report["task"]))
    try:
        st0 = get_robot_state()
        EXEC["embodiment"] = st0.embodiment
    except Exception:
        EXEC["embodiment"] = None
    try:
        note("controller metadata: " + str(cam_robomme.get_controller_metadata())[:600])
    except Exception as exc:
        note("controller metadata unavailable: " + str(exc)[:120])
    frame = base_frame_name()
    q_start = robot_joints()
    tcp_start, quat_start = ee_pose_now()
    note("frame " + str(frame) + " q_start " + str(r4(q_start)) + " tcp " + str(r4(tcp_start)) + " quat " + str(r4(quat_start)))

    # ---------------- conditioning video
    video = None
    try:
        video = cam_robomme.get_conditioning_video()
    except Exception as exc:
        note("get_conditioning_video() failed: " + str(exc)[:200])
        try:
            video = cam_robomme.get_conditioning_video("front")
        except Exception as exc2:
            note("get_conditioning_video('front') failed: " + str(exc2)[:200])
    note("video repr: " + str(video)[:400])
    cands = []
    if video is not None:
        explore(video, [], 0, cands, [500])
    for path, kind, value in cands[:50]:
        if kind == "vector":
            note("cand " + path_str(path) + " vector len " + str(len(value)))
        elif kind == "matrix":
            note("cand " + path_str(path) + " matrix " + str(len(value)) + "x" + str(len(value[0])))
        else:
            note("cand " + path_str(path) + " " + kind + " " + str(value))
    series = series_from_candidates(video, cands) if video is not None else []
    joint_best, tcp_best = pick_series(series, q_start, tcp_start)

    demo = None
    jrows = None
    if joint_best is not None:
        jrows = [r[:7] for r in joint_best[2]]
    if tcp_best is not None:
        rows = [r[:3] for r in tcp_best[2]]
        ref = rows[-1] if dist3(rows[-1], rows[0]) < 0.03 or abs(rows[-1][2] - tcp_start[2]) < abs(rows[0][2] - tcp_start[2]) else rows[0]
        off = [tcp_start[i] - ref[i] for i in range(3)]
        note("tcp series " + tcp_best[1] + " offset " + str(r4(off)))
        demo = [[r[0] + off[0], r[1] + off[1], r[2] + off[2]] for r in rows]
        report["mode"] = "tcp:" + tcp_best[1]
        if jrows is not None and len(jrows) == len(demo):
            # cross-check the chosen TCP series against forward kinematics of the joint series
            try:
                fl = panda_flange(q_start)
                c = [tcp_start[i] - fl[i][3] for i in range(3)]
                bad = 0
                worst = 0.0
                for i in range(0, len(jrows), 5):
                    M = panda_flange(jrows[i])
                    d = dist3([M[0][3] + c[0], M[1][3] + c[1], M[2][3] + c[2]], demo[i])
                    if d > worst:
                        worst = d
                    if d > 0.02:
                        bad += 1
                note("tcp/fk cross-check worst " + str(round(worst, 4)) + " bad " + str(bad))
                if bad > 0.2 * (len(jrows) / 5.0):
                    note("tcp series disagrees with joint kinematics; using fk path")
                    demo = []
                    for q in jrows:
                        M = panda_flange(q)
                        demo.append([M[0][3] + c[0], M[1][3] + c[1], M[2][3] + c[2]])
                    report["mode"] = "fk:" + joint_best[1]
            except Exception as exc:
                note("cross-check failed " + str(exc)[:100])
    elif jrows is not None:
        try:
            fl = panda_flange(q_start)
            c = [tcp_start[i] - fl[i][3] for i in range(3)]
            note("fk calibration offset " + str(r4(c)))
            demo = []
            for q in jrows:
                M = panda_flange(q)
                demo.append([M[0][3] + c[0], M[1][3] + c[1], M[2][3] + c[2]])
            report["mode"] = "fk:" + joint_best[1]
        except Exception as exc:
            note("fk failed " + str(exc)[:120])
            demo = None
    if demo is None or len(demo) < 10:
        note("no demonstrated TCP path recovered")
        report["mode"] = "none"
        if jrows is not None:
            note("falling back to raw joint replay")
            report["mode"] = "joint_replay_fallback"
            rows = drop_trailing_start(jrows, q_start, 0.02)
            replay(longest_continuous(rows, adaptive_jump(rows, JUMP)))
        return

    # ---------------- route structure from the demonstrated path
    zs = sorted(p[2] for p in demo)
    zmin = zs[0]
    route_z = median([z for z in zs if z < zmin + 0.02])
    end_idx = len(demo) - 1
    while end_idx > 0 and abs(demo[end_idx][2] - route_z) > 0.025:
        end_idx -= 1
    dwells = find_dwells(demo[:end_idx + 1], route_z)
    note("route z " + str(round(route_z, 4)) + " path end " + str(end_idx) + " of " + str(len(demo)) + " dwells " + str(len(dwells)))
    if not dwells:
        start_idx = 0
        while start_idx < end_idx and abs(demo[start_idx][2] - route_z) > 0.01:
            start_idx += 1
        arrivals = []
    else:
        start_idx = dwells[0][1]
        arrivals = [d[0] for d in dwells[1:]]
    visit_xy = [d[2] for d in dwells]
    visited = cluster_points(visit_xy, 0.03)
    note("demo visits " + str([r4(v) for v in visit_xy]))
    report["demo_targets"] = [r4(v) for v in visited]

    # ---------------- execution scene: targets
    exec_pts = full_cloud("front", frame)
    exec_t = []
    board_top = None
    if exec_pts is not None:
        SCENE["table_z"] = estimate_table_z(exec_pts)
        note("cloud " + str(len(exec_pts)) + " pts; table z " + str(round(SCENE["table_z"], 4)))
        try:
            cand_t, high = detect_targets_geometric(exec_pts, tcp_start, SCENE["table_z"])
            exec_t = line_filter(cand_t)
        except Exception as exc:
            note("geometric detection failed " + str(exc)[:150])
            exec_t = []
            high = []
    if len(exec_t) < 3:
        note("geometric targets " + str(len(exec_t)) + "; trying segmentation")
        try:
            sam_t = line_filter(detect_targets_sam(frame, SCENE["table_z"]))
            if len(sam_t) > len(exec_t):
                exec_t = sam_t
        except Exception as exc:
            note("sam detection failed " + str(exc)[:150])
    note("exec targets " + str([r4(t[:2]) for t in exec_t]))
    report["exec_targets"] = [r4(t[:2]) for t in exec_t]

    if len(exec_t) >= 2 and exec_pts is not None:
        # end points of the target row, for the board watch region and board height
        best = None
        for i in range(len(exec_t)):
            for j in range(len(exec_t)):
                d = dist2(exec_t[i], exec_t[j])
                if best is None or d > best[0]:
                    best = (d, i, j)
        a = exec_t[best[1]]
        b = exec_t[best[2]]
        WATCH["line"] = ([a[0], a[1]], [b[0], b[1]])
        try:
            hs = [p[2] for p in high if seg_dist(p, a, b) < 0.10]
            if len(hs) > 20:
                board_top = quantile(hs, 0.99)
                note("board top z " + str(round(board_top, 4)))
        except Exception:
            board_top = None
        WATCH["base"] = exec_pts
        WATCH["enabled"] = True

    # ---------------- demo image tie-breaker
    img_t = []
    try:
        img, shp = find_front_image(video, cands)
        if img is not None and SCENE["H"] is not None and shp[0] == SCENE["H"] and shp[1] == SCENE["W"]:
            img_t = demo_image_targets(img, exec_pts, SCENE["W"], SCENE["H"], SCENE["table_z"])
    except Exception as exc:
        note("demo image targets failed " + str(exc)[:150])

    T = None
    why = "no exec targets"
    if len(exec_t) >= 2:
        T, why = choose_transform(visited, [t[:2] for t in exec_t], img_t)
    if T is None:
        note("layout transform unavailable (" + why + "); using identity")
        T = (1.0, 0.0, 0.0, 0.0)
        report["transform"] = "identity:" + why
    else:
        report["transform"] = [round(sim_scale(T), 4), round(sim_angle_deg(T), 2), round(T[2], 4), round(T[3], 4)]
        note("transform scale " + str(round(sim_scale(T), 4)) + " rot " + str(round(sim_angle_deg(T), 2)) + " t " + str(r4(T[2:])))
        for v in visited:
            q = apply_sim(T, v)
            note("  demo target " + str(r4(v)) + " -> " + str(r4(q)) + " nearest exec " +
                 str(round(min(dist2(q, e) for e in exec_t), 4)))

    # ---------------- mapped route
    route = []
    for i in range(start_idx, end_idx + 1):
        p = demo[i]
        xy = apply_sim(T, p)
        route.append([xy[0], xy[1], p[2]])
    arr_local = [a - start_idx for a in arrivals if start_idx < a <= end_idx]
    start_pt = route[0]
    hover_z = route_z + 0.09
    if board_top is not None:
        hover_z = max(hover_z, board_top + 0.06)
    hover_z = min(hover_z, tcp_start[2])
    hover = [start_pt[0], start_pt[1], hover_z]
    approach = cart_segment(tcp_start, hover, 0.006) + cart_segment(hover, start_pt, 0.004)
    note("start " + str(r4(start_pt)) + " hover z " + str(round(hover_z, 3)) + " approach pts " + str(len(approach)) +
         " route pts " + str(len(route)) + " arrivals " + str(arr_local))

    try:
        probe_ik(tcp_start, quat_start, frame, q_start)
    except Exception as exc:
        note("ik probe error " + str(exc)[:100])
    qa = joints_for_points(approach, quat_start, frame, q_start, 3, [len(approach) - 1])
    if qa is None:
        note("approach IK failed")
        return
    qr = joints_for_points(route, quat_start, frame, qa[-1], 2, arr_local + [0])
    note("ik stats " + str(STATS))
    if qr is None:
        note("route IK failed")
        return

    # ---------------- execute
    EXEC["last"] = q_start
    for q in qa:
        if not drive(q):
            return
    if EXEC["stopped"]:
        return
    WATCH["reserve"] = int(1.3 * len(qr)) + 200
    settle_at(qr[0], START_DWELL, "start", frame)
    arr_set = set(arr_local)
    k = 0
    n = len(qr)
    while k < n - 1 and not EXEC["stopped"] and EXEC["ticks"] < MAX_TICKS:
        k += 1
        b = sample(qr, min(float(n - 1), k + LEAD))
        if not drive(b):
            break
        if k in arr_set:
            # ticks still needed for the rest of the route (with margin) bound any board wait
            WATCH["reserve"] = int(1.3 * (n - k)) + ARRIVE_DWELL * len(arr_set) + HOLD_TICKS
            settle_at(qr[k], ARRIVE_DWELL, "arrival " + str(k), frame)
    if not EXEC["stopped"]:
        hold_ticks(qr[-1], HOLD_TICKS)
    try:
        tcp_end, qq = ee_pose_now()
        report["final_tcp"] = r4(tcp_end)
        if exec_t:
            report["final_nearest_target"] = round(min(dist2(tcp_end, e) for e in exec_t), 4)
    except Exception:
        pass


try:
    main()
except Exception as main_exc:
    report["error"] = str(main_exc)[:400]
    print("program error: " + str(main_exc)[:400])
report["ticks"] = EXEC["ticks"]
report["control_mode"] = EXEC["mode"]
report["board_watch"] = {"checks": WATCH["checks"], "waits": WATCH["waits"], "wait_ticks": WATCH["wait_ticks"]}
result = report
