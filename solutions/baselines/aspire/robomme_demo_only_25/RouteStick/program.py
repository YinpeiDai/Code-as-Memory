import math

# RouteStick: the conditioning video shows the arm sweeping its attached stick
# around the sticks on the table; execution starts from the same arm pose and the
# expert's execution repeats the demonstrated path exactly.  Policy: recover the
# demonstrated arm trajectory from the conditioning video (joint states when the
# video carries them, otherwise TCP positions solved through IK) and replay it
# tick by tick with the stick kept gripped.

GRIP = 0.0            # normalized gripper target: 0 closed (the stick stays held)
LEAD = 1.5            # ticks the command leads the recorded state (expert actions led observations by ~1.5 ticks)
MAX_TICK_DELTA = 0.03 # rad per tick; denser segments are interpolated
JUMP = 0.15           # rad between consecutive frames that marks a discontinuity
HOLD_TICKS = 25
MAX_TICKS = 1250

report = {"task": None, "mode": None, "notes": []}


def note(msg):
    print(msg)
    if len(report["notes"]) < 60:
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


EXEC = {"mode": None, "embodiment": None, "ticks": 0, "stopped": False}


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


# ---------------------------------------------------------------- main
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
        note("controller metadata: " + str(cam_robomme.get_controller_metadata())[:800])
    except Exception as exc:
        note("controller metadata unavailable: " + str(exc)[:120])
    q_start = robot_joints()
    note("q_start " + str([round(v, 3) for v in q_start]))

    video = None
    try:
        video = cam_robomme.get_conditioning_video()
    except Exception as exc:
        note("get_conditioning_video() failed: " + str(exc)[:200])
        try:
            video = cam_robomme.get_conditioning_video("front")
        except Exception as exc2:
            note("get_conditioning_video('front') failed: " + str(exc2)[:200])

    note("video repr: " + str(video)[:600])

    cands = []
    if video is not None:
        explore(video, [], 0, cands, [400])
    for path, kind, value in cands[:40]:
        if kind in ("vector",):
            note("cand " + path_str(path) + " vector len " + str(len(value)))
        elif kind == "matrix":
            note("cand " + path_str(path) + " matrix " + str(len(value)) + "x" + str(len(value[0])))
        else:
            note("cand " + path_str(path) + " " + kind + " " + str(value))

    series = series_from_candidates(video, cands) if video is not None else []

    joint_choice = None
    tcp_choice = None
    best_j = None
    for name, rows in series:
        lname = name.lower()
        d = len(rows[0])
        if 7 <= d <= 9 and len(rows) >= 5:
            dist = min(maxabs(rows[0][:7], q_start), maxabs(rows[-1][:7], q_start))
            named = ("joint" in lname) or ("qpos" in lname)
            bad = ("vel" in lname) or ("action" in lname) or ("torque" in lname)
            score = dist + (0.0 if named else 0.05) + (0.03 if bad else 0.0)
            note("joint series " + name + " n=" + str(len(rows)) + " d=" + str(d) + " dist=" + str(round(dist, 4)))
            if dist < 0.08 and (best_j is None or score < best_j[0]):
                best_j = (score, name, rows)
        if d in (3, 6, 7) and len(rows) >= 5 and tcp_choice is None:
            if tcp_token(lname):
                tcp_choice = (name, rows)

    if best_j is None and tcp_choice is None and video is not None:
        try:
            text = str(video)
        except Exception:
            text = ""
        note("repr length " + str(len(text)))
        for token in ("joint_positions", "joint_pos", "joint_state", "joints", "qpos"):
            rows = repr_series(text, token, (7, 8, 9))
            if len(rows) >= 5:
                dist = min(maxabs(rows[0][:7], q_start), maxabs(rows[-1][:7], q_start))
                note("repr joint series " + token + " n=" + str(len(rows)) + " dist=" + str(round(dist, 4)))
                if dist < 0.08:
                    best_j = (dist, "repr:" + token, rows)
                    break
        if best_j is None:
            for token in ("tcp", "eef", "end_effector_poses", "position"):
                rows = repr_series(text, token, (3, 6, 7))
                if len(rows) >= 5:
                    note("repr tcp series " + token + " n=" + str(len(rows)))
                    tcp_choice = ("repr:" + token, rows)
                    break

    if best_j is not None:
        joint_choice = (best_j[1], best_j[2])

    path_rows = None
    if joint_choice is not None:
        report["mode"] = "joint_replay:" + joint_choice[0]
        rows = [r[:7] for r in joint_choice[1]]
        rows = drop_trailing_start(rows, q_start, 0.02)
        jump = adaptive_jump(rows, JUMP)
        path_rows = longest_continuous(rows, jump)
        note("jump threshold " + str(round(jump, 3)))
        note("joint replay from " + joint_choice[0] + " frames " + str(len(rows)) + " kept " + str(len(path_rows)))
    elif tcp_choice is not None:
        report["mode"] = "tcp_ik_replay:" + tcp_choice[0]
        trows = [r[:3] for r in tcp_choice[1]]
        # keep the longest continuous run (drops the trailing first-execution frame jump)
        trimmed = drop_trailing_start(trows, trows[-1], 1e-9)
        trimmed = longest_continuous(trimmed, adaptive_jump(trimmed, 0.08))
        jrows = tcp_rows_to_joints(trows, trimmed, q_start)
        note("tcp ik replay frames " + str(len(trows)) + " kept " + str(len(trimmed)) + " solved " + str(len(jrows)))
        if len(jrows) >= 2:
            path_rows = longest_continuous(jrows, 0.6)
    else:
        report["mode"] = "none"
        note("no usable trajectory in the conditioning video")

    if path_rows is not None and len(path_rows) >= 2:
        replay(path_rows)

    report["ticks"] = EXEC["ticks"]
    report["control_mode"] = EXEC["mode"]
    try:
        report["final_joints"] = [round(v, 4) for v in robot_joints()]
    except Exception:
        pass


try:
    main()
except Exception as main_exc:
    report["error"] = str(main_exc)[:400]
    print("program error: " + str(main_exc)[:400])
result = report
