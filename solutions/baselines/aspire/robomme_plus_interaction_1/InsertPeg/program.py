import math

# InsertPeg (RoboMME): "watch the video, then grasp the same end of the same peg you've
# picked before and insert it into the same side of the box".
#
# Evidence from the 25 demonstrations: the execution phase starts from exactly the scene the
# conditioning video starts from, and a successful execution repeats the video's motion
# (approach, descend, close, lift, transport, descend, push).  So this program reads the
# robot trajectory out of the conditioning video at runtime and re-executes it with dense
# joint waypoints, closing the gripper where the video's gripper closed and pushing slightly
# past the video's final pose.  Nothing about the scene is hardcoded: every pose comes from
# the conditioning video returned by the public extension at runtime.

REPORT = {"version": "v02_step_replay", "notes": [], "diag": {}}
COUNT = {"steps": 0, "calls": 0, "terminated": False}
STEP_BUDGET = 1500
STEP_MARGIN = 10


def note(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(REPORT["notes"]) < 400:
        REPORT["notes"].append(text[:600])


# ----------------------------------------------------------------------------------------
# Generic structure probing (no isinstance / getattr in the sandbox)
# ----------------------------------------------------------------------------------------

def is_str(x):
    try:
        x + ""
        return True
    except Exception:
        return False


def is_dict(x):
    try:
        x.keys()
        x.items()
        return True
    except Exception:
        return False


def kind(x):
    if x is None:
        return "none"
    if x is True or x is False:
        return "num"
    if is_str(x):
        return "str"
    if is_dict(x):
        return "dict"
    try:
        len(x)
        return "seq"
    except Exception:
        pass
    try:
        float(x)
        return "num"
    except Exception:
        pass
    return "obj"


def shape_of(x):
    try:
        s = x.shape
        return tuple(int(v) for v in s)
    except Exception:
        return None


def to_plain(x, depth=0):
    """Convert small array-likes to nested lists of floats."""
    try:
        return x.tolist()
    except Exception:
        pass
    k = kind(x)
    if k == "num":
        return float(x)
    if k == "seq" and depth < 4:
        return [to_plain(v, depth + 1) for v in x]
    return x


def probe_attrs(o):
    found = []
    try:
        found.append(("frames", o.frames))
    except Exception:
        pass
    try:
        found.append(("observations", o.observations))
    except Exception:
        pass
    try:
        found.append(("observation", o.observation))
    except Exception:
        pass
    try:
        found.append(("obs", o.obs))
    except Exception:
        pass
    try:
        found.append(("steps", o.steps))
    except Exception:
        pass
    try:
        found.append(("records", o.records))
    except Exception:
        pass
    try:
        found.append(("data", o.data))
    except Exception:
        pass
    try:
        found.append(("video", o.video))
    except Exception:
        pass
    try:
        found.append(("images", o.images))
    except Exception:
        pass
    try:
        found.append(("rgb", o.rgb))
    except Exception:
        pass
    try:
        found.append(("depth", o.depth))
    except Exception:
        pass
    try:
        found.append(("cameras", o.cameras))
    except Exception:
        pass
    try:
        found.append(("robot_state", o.robot_state))
    except Exception:
        pass
    try:
        found.append(("robot_states", o.robot_states))
    except Exception:
        pass
    try:
        found.append(("robot", o.robot))
    except Exception:
        pass
    try:
        found.append(("state", o.state))
    except Exception:
        pass
    try:
        found.append(("states", o.states))
    except Exception:
        pass
    try:
        found.append(("proprio", o.proprio))
    except Exception:
        pass
    try:
        found.append(("joint_positions", o.joint_positions))
    except Exception:
        pass
    try:
        found.append(("joints", o.joints))
    except Exception:
        pass
    try:
        found.append(("joint_state", o.joint_state))
    except Exception:
        pass
    try:
        found.append(("joint_states", o.joint_states))
    except Exception:
        pass
    try:
        found.append(("qpos", o.qpos))
    except Exception:
        pass
    try:
        found.append(("end_effector_poses", o.end_effector_poses))
    except Exception:
        pass
    try:
        found.append(("end_effector_pose", o.end_effector_pose))
    except Exception:
        pass
    try:
        found.append(("ee_pose", o.ee_pose))
    except Exception:
        pass
    try:
        found.append(("eef_pose", o.eef_pose))
    except Exception:
        pass
    try:
        found.append(("eef_state", o.eef_state))
    except Exception:
        pass
    try:
        found.append(("tcp", o.tcp))
    except Exception:
        pass
    try:
        found.append(("tcp_pose", o.tcp_pose))
    except Exception:
        pass
    try:
        found.append(("pose", o.pose))
    except Exception:
        pass
    try:
        found.append(("poses", o.poses))
    except Exception:
        pass
    try:
        found.append(("position", o.position))
    except Exception:
        pass
    try:
        found.append(("quaternion_wxyz", o.quaternion_wxyz))
    except Exception:
        pass
    try:
        found.append(("grippers", o.grippers))
    except Exception:
        pass
    try:
        found.append(("gripper", o.gripper))
    except Exception:
        pass
    try:
        found.append(("gripper_positions", o.gripper_positions))
    except Exception:
        pass
    try:
        found.append(("gripper_position", o.gripper_position))
    except Exception:
        pass
    try:
        found.append(("gripper_state", o.gripper_state))
    except Exception:
        pass
    try:
        found.append(("gripper_states", o.gripper_states))
    except Exception:
        pass
    try:
        found.append(("fingers", o.fingers))
    except Exception:
        pass
    try:
        found.append(("actions", o.actions))
    except Exception:
        pass
    try:
        found.append(("action", o.action))
    except Exception:
        pass
    try:
        found.append(("joint_action", o.joint_action))
    except Exception:
        pass
    try:
        found.append(("timestamps", o.timestamps))
    except Exception:
        pass
    try:
        found.append(("timestamp", o.timestamp))
    except Exception:
        pass
    try:
        found.append(("phase", o.phase))
    except Exception:
        pass
    try:
        found.append(("is_demo", o.is_demo))
    except Exception:
        pass
    try:
        found.append(("metadata", o.metadata))
    except Exception:
        pass
    try:
        found.append(("info", o.info))
    except Exception:
        pass
    try:
        found.append(("intrinsics", o.intrinsics))
    except Exception:
        pass
    try:
        found.append(("extrinsics", o.extrinsics))
    except Exception:
        pass
    try:
        found.append(("frame", o.frame))
    except Exception:
        pass
    try:
        found.append(("names", o.names))
    except Exception:
        pass
    try:
        found.append(("joint_names", o.joint_names))
    except Exception:
        pass
    try:
        found.append(("camera_names", o.camera_names))
    except Exception:
        pass
    if not found:
        try:
            found.append(("to_dict", o.to_dict()))
        except Exception:
            pass
    if not found:
        try:
            found.append(("as_dict", o.as_dict()))
        except Exception:
            pass
    if not found:
        try:
            found.append(("model_dump", o.model_dump()))
        except Exception:
            pass
    if not found:
        try:
            found.append(("as_list", list(o)))
        except Exception:
            pass
    return found


BIG = 4096


def collect(x, path, depth, out):
    """Flatten a structure into path -> leaf tuples."""
    k = kind(x)
    if depth > 7:
        return
    if k == "none":
        return
    if k == "str":
        out[path] = ("str", str(x)[:80])
        return
    if k == "num":
        try:
            out[path] = ("num", float(x))
        except Exception:
            pass
        return
    if k == "dict":
        try:
            keys = list(x.keys())
        except Exception:
            keys = []
        for key in keys[:64]:
            try:
                collect(x[key], path + "/" + str(key), depth + 1, out)
            except Exception:
                pass
        return
    if k == "seq":
        shp = shape_of(x)
        if shp is not None:
            size = 1
            for s in shp:
                size = size * s
            if len(shp) == 0:
                try:
                    out[path] = ("num", float(x))
                except Exception:
                    pass
                return
            if size > BIG or len(shp) >= 3:
                out[path] = ("arr", x, shp)
                return
            plain = to_plain(x)
            if len(shp) == 1:
                try:
                    out[path] = ("vec", [float(v) for v in plain])
                except Exception:
                    pass
                return
            if len(shp) == 2:
                try:
                    out[path] = ("mat", [[float(v) for v in row] for row in plain])
                except Exception:
                    pass
                return
            return
        try:
            n = len(x)
        except Exception:
            return
        if n == 0:
            return
        try:
            first = x[0]
        except Exception:
            try:
                x = list(x)
                first = x[0]
            except Exception:
                return
        fk = kind(first)
        if fk == "num":
            try:
                out[path] = ("vec", [float(v) for v in x])
            except Exception:
                pass
            return
        if fk == "seq":
            fshp = shape_of(first)
            if fshp is not None and len(fshp) >= 2:
                out[path] = ("rec", x, n)
                return
            try:
                flen = len(first)
            except Exception:
                flen = 0
            if 0 < flen <= 16 and kind(first[0]) == "num":
                try:
                    rows = [[float(v) for v in row] for row in x]
                    out[path] = ("mat", rows)
                    return
                except Exception:
                    pass
            out[path] = ("rec", x, n)
            return
        if fk in ("dict", "obj"):
            out[path] = ("rec", x, n)
            return
        return
    # generic object
    for name, val in probe_attrs(x):
        try:
            collect(val, path + "." + name, depth + 1, out)
        except Exception:
            pass


def fetch_video():
    video = None
    errors = []
    try:
        video = cam_robomme.get_conditioning_video()
    except Exception as exc:
        errors.append("noarg:" + str(exc)[:120])
    if video is None:
        try:
            video = cam_robomme.get_conditioning_video("front")
        except Exception as exc:
            errors.append("front:" + str(exc)[:120])
    if errors:
        note("video fetch errors", errors)
    return video


def describe(top):
    keys = sorted(top.keys())
    for key in keys[:80]:
        leaf = top[key]
        if leaf[0] == "vec":
            note("  leaf", key, "vec", len(leaf[1]), [round(v, 3) for v in leaf[1][:9]])
        elif leaf[0] == "mat":
            note("  leaf", key, "mat", len(leaf[1]), "x", len(leaf[1][0]) if leaf[1] else 0)
        elif leaf[0] == "arr":
            note("  leaf", key, "arr", leaf[2])
        elif leaf[0] == "rec":
            note("  leaf", key, "records", leaf[2])
        else:
            note("  leaf", key, leaf[0], leaf[1])


def build_series(video):
    """Return (n_frames, series) where series maps path -> list (per frame) of plain values."""
    top = {}
    collect(video, "", 0, top)
    note("video top-level leaves:", len(top))
    describe(top)
    series = {}
    images = {}
    recs = [(key, leaf) for key, leaf in top.items() if leaf[0] == "rec"]
    n_frames = 0
    shown = 0
    for key, leaf in recs[:8]:
        frames = leaf[1]
        n = leaf[2]
        if n < 3:
            continue
        if n > n_frames:
            n_frames = n
        note("record list", key, "frames", n)
        for i in range(n):
            try:
                rec = frames[i]
            except Exception:
                continue
            flat = {}
            collect(rec, "", 0, flat)
            if i == 0 and shown < 3:
                shown += 1
                note("frame record leaves:", len(flat))
                describe(flat)
            for pkey, pleaf in flat.items():
                skey = key + "|" + pkey
                if pleaf[0] in ("num", "vec", "mat"):
                    if skey not in series:
                        series[skey] = [None] * n
                    series[skey][i] = pleaf[1]
                elif pleaf[0] == "arr":
                    if skey not in images:
                        images[skey] = [None] * n
                    images[skey][i] = pleaf[1]
    # top-level matrices / arrays indexed by time
    for key, leaf in top.items():
        if leaf[0] == "mat" and len(leaf[1]) >= 3:
            rows = leaf[1]
            series["@" + key] = rows
            if n_frames == 0:
                n_frames = len(rows)
        elif leaf[0] == "arr":
            shp = leaf[2]
            if len(shp) == 2 and shp[1] <= 16 and shp[0] >= 3:
                try:
                    rows = to_plain(leaf[1])
                    series["@" + key] = [[float(v) for v in row] for row in rows]
                    if n_frames == 0:
                        n_frames = shp[0]
                except Exception:
                    pass
            elif len(shp) >= 3:
                images["@" + key] = leaf[1]
        elif leaf[0] == "vec" and len(leaf[1]) >= 10:
            series["@" + key] = [[v] for v in leaf[1]]
    return n_frames, series, images


def as_vec(value):
    if value is None:
        return None
    if kind(value) == "num":
        return [float(value)]
    try:
        if len(value) > 0 and kind(value[0]) == "seq":
            flat = []
            for row in value:
                for v in row:
                    flat.append(float(v))
            return flat
        return [float(v) for v in value]
    except Exception:
        return None


def series_vectors(values):
    out = []
    for v in values:
        out.append(as_vec(v))
    return out


def maxabs(a, b):
    m = 0.0
    for i in range(min(len(a), len(b))):
        d = abs(a[i] - b[i])
        if d > m:
            m = d
    return m


def fill_gaps(vecs):
    """Forward/backward fill missing frames; return None if mostly missing."""
    present = [v for v in vecs if v is not None]
    if len(present) < max(3, len(vecs) // 2):
        return None
    out = list(vecs)
    last = None
    for i in range(len(out)):
        if out[i] is None:
            out[i] = last
        else:
            last = out[i]
    nxt = None
    for i in range(len(out) - 1, -1, -1):
        if out[i] is None:
            out[i] = nxt
        else:
            nxt = out[i]
    return out


# ----------------------------------------------------------------------------------------
# Quaternion helpers (wxyz)
# ----------------------------------------------------------------------------------------

def qnorm(q):
    n = math.sqrt(sum(v * v for v in q))
    if n < 1e-9:
        return [1.0, 0.0, 0.0, 0.0]
    return [v / n for v in q]


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]


def qconj(q):
    return [q[0], -q[1], -q[2], -q[3]]


def qrot(q, v):
    p = [0.0, v[0], v[1], v[2]]
    r = qmul(qmul(q, p), qconj(q))
    return [r[1], r[2], r[3]]


def qangle(a, b):
    d = abs(sum(a[i] * b[i] for i in range(4)))
    d = min(1.0, d)
    return 2.0 * math.acos(d)


def rpy_to_q(r, p, y):
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    return qnorm([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                  cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def mat_to_q(m):
    # m: 3x3 rows
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return qnorm([0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s])
    if m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        return qnorm([(m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s])
    if m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        return qnorm([(m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s])
    s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
    return qnorm([(m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s])


# ----------------------------------------------------------------------------------------
# Robot state
# ----------------------------------------------------------------------------------------

def current_joints():
    st = get_robot_state()
    try:
        return vec7(st.joint_positions)
    except Exception:
        return None


def current_ee():
    st = get_robot_state()
    pose = None
    try:
        pose = st.end_effector_poses["primary"]
    except Exception:
        try:
            pose = st.end_effector_pose
        except Exception:
            pose = None
    if pose is None:
        return None
    try:
        return ([float(v) for v in pose.position], qnorm([float(v) for v in pose.quaternion_wxyz]), pose.frame)
    except Exception:
        return None


def vec7(x):
    if x is None:
        return None
    if is_dict(x):
        try:
            x = x["primary"]
        except Exception:
            try:
                x = list(x.values())[0]
            except Exception:
                return None
    try:
        out = [float(v) for v in x][:7]
    except Exception:
        return None
    if len(out) != 7:
        return None
    return out


def ik_joints(ik):
    try:
        v = vec7(ik.joint_positions)
        if v is not None:
            return v
    except Exception:
        pass
    try:
        v = vec7(ik.solution)
        if v is not None:
            return v
    except Exception:
        pass
    try:
        v = vec7(ik.joints)
        if v is not None:
            return v
    except Exception:
        pass
    try:
        v = vec7(ik.joint_solution)
        if v is not None:
            return v
    except Exception:
        pass
    try:
        v = vec7(ik.q)
        if v is not None:
            return v
    except Exception:
        pass
    return None


def result_terminated(res):
    flag = False
    try:
        if res.terminated:
            flag = True
    except Exception:
        pass
    try:
        if res.truncated:
            flag = True
    except Exception:
        pass
    try:
        if res.done:
            flag = True
    except Exception:
        pass
    return flag


def result_steps(res):
    try:
        return int(res.steps_executed)
    except Exception:
        return 0


def budget_left():
    return STEP_BUDGET - STEP_MARGIN - COUNT["steps"]


def servo(target, tol, max_steps):
    if COUNT["terminated"]:
        return None
    max_steps = int(min(max_steps, max(1, budget_left())))
    if max_steps <= 1:
        return None
    try:
        res = move_to_joints([float(v) for v in target], tolerance=tol, max_steps=max_steps)
    except Exception as exc:
        note("move_to_joints exception", str(exc)[:200])
        return None
    COUNT["calls"] += 1
    COUNT["steps"] += result_steps(res)
    if result_terminated(res):
        COUNT["terminated"] = True
        note("episode terminated after", COUNT["steps"], "steps")
    return res


def settle(target, tol, max_steps, attempts):
    res = None
    prev_err = None
    for attempt in range(attempts):
        res = servo(target, tol, max_steps)
        if res is None:
            return res
        try:
            if res.ok:
                return res
        except Exception:
            return res
        cur = current_joints()
        if cur is None:
            return res
        err = maxabs(cur, target)
        if err <= tol * 1.5:
            return res
        if prev_err is not None and err > 0.8 * prev_err:
            note("settle stagnated at joint error", round(err, 4))
            return res
        prev_err = err
    return res


# ----------------------------------------------------------------------------------------
# Trajectory analysis
# ----------------------------------------------------------------------------------------

def joint_speed(J):
    v = [0.0]
    for i in range(1, len(J)):
        v.append(maxabs(J[i], J[i - 1]))
    return v


def motion_segments(J, thr):
    """Return list of (start, end) index pairs of motion segments separated by rest."""
    v = joint_speed(J)
    segs = []
    start = None
    for i in range(1, len(J)):
        moving = v[i] > thr
        if moving and start is None:
            start = i - 1
        if (not moving) and start is not None:
            if i - 1 - start >= 2:
                segs.append((start, i - 1))
            start = None
    if start is not None:
        segs.append((start, len(J) - 1))
    return segs


def pick_joint_series(series, n_frames, cur_j):
    best = None
    for key, values in series.items():
        vecs = fill_gaps(series_vectors(values))
        if vecs is None or len(vecs) < 3:
            continue
        lens = set(len(v) for v in vecs if v is not None)
        if len(lens) != 1:
            continue
        dim = list(lens)[0]
        if dim not in (7, 8, 9):
            continue
        low = key.lower()
        score = 0
        if "joint" in low or "qpos" in low:
            score += 2
        if "vel" in low or "action" in low or "target" in low or "cmd" in low or "command" in low:
            score -= 3
        if "torque" in low or "effort" in low:
            score -= 3
        match_first = cur_j is not None and maxabs(vecs[0][:7], cur_j) < 0.05
        match_last = cur_j is not None and maxabs(vecs[-1][:7], cur_j) < 0.05
        if match_first or match_last:
            score += 5
        # must move substantially
        spread = 0.0
        for v in vecs:
            spread = max(spread, maxabs(v[:7], vecs[0][:7]))
        if spread < 0.2:
            continue
        note("joint candidate", key, "dim", dim, "score", score, "match", match_first, match_last)
        if best is None or score > best[0]:
            best = (score, key, vecs)
    if best is None or best[0] < 2:
        return None, None
    return best[1], best[2]


def pick_gripper_series(series, n_expected, demo_end):
    cands = []
    for key, values in series.items():
        if len(values) != n_expected:
            continue
        vecs = fill_gaps(series_vectors(values))
        if vecs is None:
            continue
        lens = set(len(v) for v in vecs)
        if len(lens) != 1:
            continue
        dim = list(lens)[0]
        low = key.lower()
        if ("time" in low) or ("stamp" in low) or ("index" in low) or ("phase" in low) or ("demo" in low) or ("step" in low.split("/")[-1].split(".")[-1]):
            continue
        named = ("grip" in low) or ("finger" in low)
        if dim <= 2:
            if named or dim == 1 or dim == 2:
                cands.append((key, [v[0] for v in vecs], named))
        elif dim in (8, 9) and ("joint" in low or "qpos" in low or "action" in low):
            cands.append((key + "[7]", [v[7] for v in vecs], True))
    best = None
    for key, vals, named in cands:
        v0 = vals[0]
        rng = 0.0
        for v in vals[: demo_end + 1]:
            rng = max(rng, abs(v - v0))
        if rng < 1e-3:
            continue
        closed = [abs(v - v0) > 0.5 * rng for v in vals]
        c = None
        for i in range(1, demo_end + 1):
            if closed[i]:
                c = i
                break
        if c is None:
            continue
        frac = sum(1 for i in range(c, demo_end + 1) if closed[i]) / float(demo_end + 1 - c)
        tail = sorted(vals[c: demo_end + 1])
        vclosed = tail[len(tail) // 2]
        two_level = 0
        for v in vals[: demo_end + 1]:
            if abs(v - v0) <= 0.2 * rng or abs(v - vclosed) <= 0.2 * rng:
                two_level += 1
        two_level = two_level / float(demo_end + 1)
        valid = (c >= 0.1 * demo_end) and (c <= 0.75 * demo_end) and frac >= 0.8 and two_level >= 0.85
        low = key.lower()
        score = (3 if named else 0) + (5 if valid else 0)
        if "action" in low:
            score -= 1
        note("gripper candidate", key, "close idx", c, "closed frac", round(frac, 2), "two-level", round(two_level, 2), "score", score)
        if best is None or score > best[0]:
            best = (score, key, c)
    if best is None or best[0] < 5:
        return None, None
    return best[1], best[2]


def pick_pose_series(series, cur_ee):
    """Return (key, list of (pos, quat)) for a TCP / end-effector pose series."""
    cands = []
    keys = list(series.keys())
    for key in keys:
        low = key.lower()
        if "camera" in low or "extrinsic" in low or "intrinsic" in low or "cam" in low.split("/")[-1]:
            continue
        if low.endswith("position") and not ("joint" in low or "gripper" in low):
            qkey = key[: len(key) - len("position")] + "quaternion_wxyz"
            if qkey in series:
                pv = fill_gaps(series_vectors(series[key]))
                qv = fill_gaps(series_vectors(series[qkey]))
                if pv is not None and qv is not None and len(pv[0]) == 3 and len(qv[0]) == 4:
                    cands.append((key, [(pv[i], qnorm(qv[i])) for i in range(len(pv))], 3))
            continue
        posey = ("tcp" in low) or ("eef" in low) or ("ee_" in low) or ("end_effector" in low) or ("pose" in low)
        if not posey:
            continue
        vecs = fill_gaps(series_vectors(series[key]))
        if vecs is None:
            continue
        lens = set(len(v) for v in vecs)
        if len(lens) != 1:
            continue
        dim = list(lens)[0]
        if "action" in low or "target" in low:
            continue
        if dim == 7:
            seq_wxyz = [(v[:3], qnorm(v[3:7])) for v in vecs]
            seq_xyzw = [(v[:3], qnorm([v[6], v[3], v[4], v[5]])) for v in vecs]
            choice = seq_wxyz
            if cur_ee is not None:
                if qangle(seq_xyzw[0][1], cur_ee[1]) + 1e-3 < qangle(seq_wxyz[0][1], cur_ee[1]):
                    choice = seq_xyzw
            cands.append((key, choice, 2))
        elif dim == 6:
            cands.append((key, [(v[:3], rpy_to_q(v[3], v[4], v[5])) for v in vecs], 2))
        elif dim in (12, 16):
            out = []
            for v in vecs:
                m = [[v[0], v[1], v[2]], [v[4], v[5], v[6]], [v[8], v[9], v[10]]]
                out.append(([v[3], v[7], v[11]], mat_to_q(m)))
            cands.append((key, out, 1))
    best = None
    for key, poses, pri in cands:
        spread = 0.0
        for p, q in poses:
            spread = max(spread, maxabs(p, poses[0][0]))
        if spread < 0.05:
            continue
        note("pose candidate", key, "pri", pri, "spread", round(spread, 3))
        if best is None or pri > best[0]:
            best = (pri, key, poses)
    if best is None:
        return None, None
    return best[1], best[2]


def find_demo_end(J):
    """Index of the last demonstration frame before the reset back to the start state."""
    n = len(J)
    last = J[n - 1]
    if maxabs(last, J[0]) < 0.03:
        i = n - 1
        while i > 0 and maxabs(J[i], last) < 0.03:
            i -= 1
        return i
    return n - 1


def find_demo_end_pose(P):
    n = len(P)
    last = P[n - 1][0]
    if maxabs(last, P[0][0]) < 0.01:
        i = n - 1
        while i > 0 and maxabs(P[i][0], last) < 0.01:
            i -= 1
        return i
    return n - 1


def grasp_from_z(P, demo_end):
    zs = [P[i][0][2] for i in range(demo_end + 1)]
    zmin = min(zs)
    for i in range(demo_end + 1):
        if zs[i] <= zmin + 0.004:
            return i
    return None


def rest_threshold(v, floor):
    return max(floor, 0.06 * max(v))


def grasp_from_segments(J, demo_end):
    """Joint-only fallback: the grasp is the rest between a descend segment and the lift
    segment that retraces it (lift ends where the descent started: hover above the object)."""
    v = joint_speed(J)
    thr = rest_threshold(v[: demo_end + 1], 0.0025)
    segs = motion_segments(J[: demo_end + 1], thr)
    note("motion segments", segs, "rest threshold", round(thr, 4))
    best = None
    for k in range(len(segs) - 1):
        a0, a1 = segs[k]
        b0, b1 = segs[k + 1]
        length = sum(v[b0 + 1: b1 + 1])
        if length < 0.05 or a1 >= 0.7 * demo_end:
            continue
        back = min(maxabs(J[i], J[b1]) for i in range(a0, a1 + 1))
        mirror = back / length
        if best is None or mirror < best[0]:
            best = (mirror, a1)
    if best is not None and best[0] < 0.45:
        note("grasp from descend/lift mirror score", round(best[0], 3))
        return best[1]
    if len(segs) >= 2:
        return segs[1][1]
    return None


# ----------------------------------------------------------------------------------------
# Replay
# ----------------------------------------------------------------------------------------

def choose_waypoints(J, a, b, spacing_far, spacing_near, near_from, keys):
    idx = []
    last = J[a]
    for i in range(a + 1, b + 1):
        spacing = spacing_near if i >= near_from else spacing_far
        if i == b or (i in keys) or maxabs(J[i], last) >= spacing:
            idx.append(i)
            last = J[i]
    return idx


def last_rest_before(v, idx, thr, min_path):
    """Start of the motion segment ending at idx: the latest frame i < idx that begins a rest
    run (v[i] and v[i-1] at rest) with at least min_path of motion between i and idx."""
    path = 0.0
    i = idx
    while i > 1:
        path += v[i]
        i -= 1
        if path >= min_path and v[i] <= thr and v[i - 1] <= thr:
            return i
    return 1


def extra_push(start_pose, probe_pose):
    if start_pose is None or probe_pose is None:
        note("extra push skipped: no push poses")
        return
    d = [probe_pose[0][k] - start_pose[0][k] for k in range(3)]
    n = math.sqrt(sum(v * v for v in d))
    if n < 0.005:
        note("extra push skipped: push direction too short", round(n, 4))
        return
    d = [v / n for v in d]
    now = current_ee()
    if now is None:
        return
    REPORT["push_dir"] = [round(v, 3) for v in d]
    seed = current_joints()
    for dist in (0.012, 0.025):
        target = [now[0][k] + d[k] * dist for k in range(3)]
        try:
            ik = solve_ik(Pose(target, start_pose[1], now[2]), seed_joints=seed)
        except Exception as exc:
            note("extra push IK exception", str(exc)[:120])
            return
        if not ik.ok:
            note("extra push IK failed at", dist)
            return
        sol = ik_joints(ik)
        if sol is None:
            note("extra push: IK result has no readable joints")
            return
        servo(sol, 0.006, 20)
        seed = sol
        if COUNT["terminated"]:
            return
    after = current_ee()
    if after is not None:
        moved = sum((after[0][k] - now[0][k]) * d[k] for k in range(3))
        note("extra push moved", round(moved, 4), "m along push direction")
        REPORT["extra_push_m"] = round(moved, 4)


def replay(J, c, e, v, thr, min_path):
    n = len(J)
    keys = set()
    for i in range(1, e):
        if v[i] > thr and v[i + 1] <= thr:
            keys.add(i)
    grasp_seg_start = last_rest_before(v, c, thr, min_path)
    push_seg_start = last_rest_before(v, e, thr, min_path)
    note("grasp idx", c, "grasp segment start", grasp_seg_start, "demo end", e, "push segment start", push_seg_start,
         "rest keys", sorted(keys))
    REPORT["grasp_index"] = c
    REPORT["demo_end"] = e
    REPORT["push_start"] = push_seg_start
    if 0 < grasp_seg_start < c:
        keys.add(grasp_seg_start)
    if c < push_seg_start < e:
        keys.add(push_seg_start)

    try:
        COUNT["steps"] += result_steps(open_gripper())
    except Exception as exc:
        note("open_gripper exception", str(exc)[:120])

    # Phase 1: approach and descend to the grasp configuration.
    wps = choose_waypoints(J, 0, c, 0.06, 0.02, grasp_seg_start, keys)
    note("phase1 waypoints", len(wps))
    for i in wps:
        if COUNT["terminated"]:
            break
        if i == c:
            settle(J[i], 0.004, 50, 3)
        elif i in keys:
            settle(J[i], 0.01, 30, 1)
        else:
            servo(J[i], 0.025, 8)
    cur = current_joints()
    if cur is not None:
        note("grasp joint error", round(maxabs(cur, J[c]), 4))
    ee = current_ee()
    if ee is not None:
        REPORT["diag"]["ee_at_grasp"] = [round(v, 4) for v in ee[0]] + [round(v, 4) for v in ee[1]]
        note("ee at grasp", REPORT["diag"]["ee_at_grasp"])
    REPORT["steps_before_close"] = COUNT["steps"]

    # Close.
    try:
        res = close_gripper()
        COUNT["steps"] += result_steps(res)
        note("close_gripper ok", res.ok, "steps", result_steps(res))
    except Exception as exc:
        note("close_gripper exception", str(exc)[:160])
    # Hold still for the remaining frames the video spent at rest after closing.
    hold_until = c
    while hold_until + 1 <= e and maxabs(J[hold_until + 1], J[c]) < 0.003:
        hold_until += 1
    REPORT["hold_frames"] = hold_until - c

    # Phase 2: lift, transport, descend, push.
    wps = choose_waypoints(J, hold_until, e, 0.06, 0.02, push_seg_start, keys)
    note("phase2 waypoints", len(wps))
    probe_at = push_seg_start + max(2, (e - push_seg_start) // 3)
    push_start_pose = None
    push_probe_pose = None
    for i in wps:
        if COUNT["terminated"]:
            break
        if i == e:
            settle(J[i], 0.006, 40, 2)
        elif i == push_seg_start:
            settle(J[i], 0.006, 40, 2)
        elif i in keys:
            settle(J[i], 0.01, 30, 1)
        elif i >= push_seg_start:
            servo(J[i], 0.012, 10)
        else:
            servo(J[i], 0.025, 8)
        if i == push_seg_start or (push_start_pose is None and i > push_seg_start):
            push_start_pose = current_ee()
        elif push_probe_pose is None and i >= probe_at and i > push_seg_start:
            push_probe_pose = current_ee()
    cur = current_joints()
    if cur is not None:
        note("final joint error vs video end", round(maxabs(cur, J[e]), 4))

    # The video stops the instant the insertion registers, often while the expert is still
    # pushing against contact (its command ran well past the measured pose).  Keep pushing a
    # little further along the free-motion push direction at the push-start orientation.
    if not COUNT["terminated"]:
        extra_push(push_start_pose, push_probe_pose)
    REPORT["steps_total"] = COUNT["steps"]
    ee = current_ee()
    if ee is not None:
        REPORT["diag"]["ee_at_end"] = [round(v, 4) for v in ee[0]] + [round(v, 4) for v in ee[1]]
        note("ee at end", REPORT["diag"]["ee_at_end"])


def poses_to_joints(P, idx_list, cur_ee, cur_j):
    """IK every selected video pose after mapping the video frame onto the robot's frame."""
    ref = P[0]
    # D = current * inverse(ref)
    dq = qnorm(qmul(cur_ee[1], qconj(ref[1])))
    rp = qrot(dq, ref[0])
    dt = [cur_ee[0][k] - rp[k] for k in range(3)]
    note("video->robot frame offset", [round(v, 3) for v in dt], "rot deg", round(math.degrees(qangle(dq, [1, 0, 0, 0])), 2))
    joints = {}
    seed = cur_j
    frame = cur_ee[2]
    for i in idx_list:
        p, q = P[i]
        tp = qrot(dq, p)
        tp = [tp[k] + dt[k] for k in range(3)]
        tq = qnorm(qmul(dq, q))
        try:
            ik = solve_ik(Pose(tp, tq, frame), seed_joints=seed)
            sol = ik_joints(ik) if ik.ok else None
            if sol is not None:
                joints[i] = sol
                seed = sol
            else:
                COUNT["ik_fail"] = COUNT.get("ik_fail", 0) + 1
                if COUNT["ik_fail"] <= 5:
                    note("IK failed frame", i)
        except Exception as exc:
            note("IK exception frame", i, str(exc)[:120])
    return joints



# ----------------------------------------------------------------------------------------
# Diagnostics (no control time): scene-vs-video comparison and perception probes.
# Logged only; they never change what the replay does.
# ----------------------------------------------------------------------------------------

def img_rows(img):
    try:
        return img.tolist()
    except Exception:
        pass
    try:
        return [list(r) for r in img]
    except Exception:
        return None


def grid_sample(img, n=24):
    rows = img_rows(img)
    if rows is None:
        return None
    try:
        H = len(rows)
        W = len(rows[0])
    except Exception:
        return None
    out = []
    for a in range(n):
        r = int((a + 0.5) * H / n)
        row = rows[r]
        for b in range(n):
            c = int((b + 0.5) * W / n)
            px = row[c]
            try:
                out.append([float(v) for v in px])
            except Exception:
                try:
                    out.append([float(px)])
                except Exception:
                    out.append([0.0])
    return out


def sample_diff(a, b):
    if a is None or b is None or len(a) != len(b):
        return None
    tot = 0.0
    big = 0
    for i in range(len(a)):
        pa = a[i]
        pb = b[i]
        m = min(len(pa), len(pb))
        if m == 0:
            continue
        d = sum(abs(pa[k] - pb[k]) for k in range(m)) / m
        tot += d
        if d > 25.0:
            big += 1
    return [round(tot / len(a), 3), round(big / float(len(a)), 3)]


def camera_entry(obs, name):
    cams = None
    try:
        cams = obs.cameras
    except Exception:
        try:
            cams = obs.images
        except Exception:
            cams = None
    if cams is None:
        return None
    try:
        return cams[name]
    except Exception:
        return None


def cam_rgb(cam):
    for attempt in range(4):
        try:
            if attempt == 0:
                return cam.rgb
            if attempt == 1:
                return cam.image
            if attempt == 2:
                return cam.color
            return cam["rgb"]
        except Exception:
            pass
    return None


def cam_depth(cam):
    for attempt in range(2):
        try:
            if attempt == 0:
                return cam.depth
            return cam["depth"]
        except Exception:
            pass
    return None


def frame_of(stream, i):
    try:
        return stream[i]
    except Exception:
        return None


def scene_compare(images, n_frames, demo_end):
    """Compare video image streams (first, demo end, last frame) with the live cameras."""
    out = {}
    live = {}
    try:
        obs = get_observation()
    except Exception as exc:
        note("diag get_observation exception", str(exc)[:160])
        return out
    for cname in ("front", "wrist"):
        cam = camera_entry(obs, cname)
        if cam is None:
            note("diag live camera missing", cname)
            continue
        try:
            note("diag live camera", cname, "attrs", [k for k, v in probe_attrs(cam)][:20])
        except Exception:
            pass
        rgb = cam_rgb(cam)
        dep = cam_depth(cam)
        live[cname + "/rgb"] = grid_sample(rgb) if rgb is not None else None
        live[cname + "/depth"] = grid_sample(dep) if dep is not None else None
        note("diag live", cname, "rgb shape", shape_of(rgb), "depth shape", shape_of(dep))
    for key in sorted(images.keys())[:12]:
        stream = images[key]
        try:
            T = len(stream)
        except Exception:
            continue
        f0 = frame_of(stream, 0)
        shp = shape_of(f0)
        note("diag video stream", key, "frames", T, "frame shape", shp)
        if shp is None or len(shp) < 2 or shp[0] < 32:
            continue
        idxs = [0, min(T - 1, max(0, demo_end)), T - 1]
        samples = [grid_sample(frame_of(stream, i)) for i in idxs]
        low = key.lower()
        is_depth = ("depth" in low) or (len(shp) == 2) or (len(shp) == 3 and shp[2] == 1)
        rec = {"frames": T, "first_vs_end": sample_diff(samples[0], samples[1]),
               "first_vs_last": sample_diff(samples[0], samples[2])}
        for lk, lv in live.items():
            if lv is None:
                continue
            if is_depth != lk.endswith("/depth"):
                continue
            rec["first_vs_live:" + lk] = sample_diff(samples[0], lv)
            rec["last_vs_live:" + lk] = sample_diff(samples[2], lv)
        note("diag compare", key, rec)
        out[key] = rec
    return out


def cloud_stats(pc):
    try:
        pts = pc.points
    except Exception:
        return None
    try:
        pts = pts.tolist()
    except Exception:
        pass
    try:
        n = len(pts)
    except Exception:
        return None
    if n == 0:
        return {"n": 0}
    xs = sorted(float(p[0]) for p in pts)
    ys = sorted(float(p[1]) for p in pts)
    zs = sorted(float(p[2]) for p in pts)

    def q(v, f):
        return round(v[int((len(v) - 1) * f)], 4)
    return {"n": n, "med": [q(xs, 0.5), q(ys, 0.5), q(zs, 0.5)],
            "lo": [q(xs, 0.05), q(ys, 0.05), q(zs, 0.05)], "hi": [q(xs, 0.95), q(ys, 0.95), q(zs, 0.95)]}


def probe_prompts(prompts, cam, tag, max_cands=4):
    out = {}
    try:
        base = get_robot_state().base_frame
    except Exception:
        base = "world"
    for p in prompts:
        try:
            s = segment_text(cam, p)
        except Exception as exc:
            note("diag seg exception", tag, p, str(exc)[:160])
            continue
        try:
            ok = bool(s.ok)
        except Exception:
            ok = False
        cands = []
        try:
            segs = list(s.segmentations)
        except Exception:
            segs = []
        for cand in segs[:max_cands]:
            info = {}
            try:
                info["score"] = round(float(cand.score), 3)
            except Exception:
                pass
            try:
                info["box"] = [round(float(v), 1) for v in cand.box_xyxy]
            except Exception:
                pass
            try:
                info["label"] = str(cand.label)[:40]
            except Exception:
                pass
            pc = None
            try:
                pc = mask_to_point_cloud(cand, cam, target_frame=base)
            except Exception:
                try:
                    pc = mask_to_point_cloud(cand.mask, cam, target_frame=base)
                except Exception as exc:
                    info["pc_err"] = str(exc)[:80]
            if pc is not None:
                info["cloud"] = cloud_stats(pc)
                try:
                    g = estimate_geometry(pc)
                    info["geom_pos"] = [round(float(v), 4) for v in g.pose.position]
                    info["geom_quat"] = [round(float(v), 3) for v in g.pose.quaternion_wxyz]
                    info["extents"] = [round(float(v), 4) for v in g.extents]
                except Exception as exc:
                    info["geom_err"] = str(exc)[:80]
            cands.append(info)
        note("diag seg", tag, cam, str(p), "ok", ok, "n", len(segs), cands)
        out[p] = {"ok": ok, "n": len(segs), "cands": cands}
    return out


def diag_seg(label, prompts, tag):
    try:
        REPORT["diag"][label] = probe_prompts(prompts, "front", tag)
    except Exception as exc:
        note("diag", label, "exception", str(exc)[:200])


def diag_scene(images, n_frames, e):
    try:
        REPORT["diag"]["scene_compare"] = scene_compare(images, n_frames, e)
    except Exception as exc:
        note("diag scene_compare exception", str(exc)[:200])


# ----------------------------------------------------------------------------------------
# v02: per-frame step replay
# ----------------------------------------------------------------------------------------

CTRL = {"mode": "step", "emb": None, "step_ok": 0, "tick_steps": 0}


def make_action(target, grip):
    t = [float(v) for v in target]
    cmd = None
    if CTRL["emb"] is not None:
        try:
            cmd = ArmCommand("joint_position", t, gripper_position=float(grip), embodiment=CTRL["emb"])
        except Exception as exc:
            note("ArmCommand with embodiment failed", str(exc)[:120])
            cmd = None
    if cmd is None:
        cmd = ArmCommand("joint_position", t, gripper_position=float(grip))
    try:
        return RobotAction(arms={"primary": cmd})
    except Exception:
        return RobotAction({"primary": cmd})


def servo_once(target):
    if budget_left() <= 0:
        return False
    try:
        res = move_to_joints([float(v) for v in target], tolerance=0.5, max_steps=1)
    except Exception as exc:
        note("move_to_joints exception", str(exc)[:200])
        return False
    COUNT["calls"] += 1
    COUNT["steps"] += result_steps(res)
    if result_terminated(res):
        COUNT["terminated"] = True
        note("episode terminated after", COUNT["steps"], "steps")
    return True


def tick(target, grip):
    """One control step toward a joint target with an explicit gripper command."""
    if COUNT["terminated"] or budget_left() <= 0:
        return False
    if CTRL["mode"] == "servo":
        return servo_once(target)
    try:
        res = step(make_action(target, grip))
    except Exception as exc:
        note("step exception -> servo fallback", str(exc)[:200])
        CTRL["mode"] = "servo"
        return servo_once(target)
    ok = True
    try:
        ok = bool(res.ok)
    except Exception:
        ok = True
    if not ok:
        err = None
        try:
            err = str(res.error)[:200]
        except Exception:
            pass
        note("step not ok", err)
        if CTRL["step_ok"] == 0:
            note("step unusable -> servo fallback")
            CTRL["mode"] = "servo"
            return servo_once(target)
        CTRL["fail_run"] = CTRL.get("fail_run", 0) + 1
        if CTRL["fail_run"] >= 5:
            note("step failing repeatedly; stopping control")
            COUNT["terminated"] = True
        return False
    CTRL["fail_run"] = 0
    CTRL["step_ok"] += 1
    COUNT["steps"] += 1
    CTRL["tick_steps"] += 1
    if result_terminated(res):
        COUNT["terminated"] = True
        note("episode terminated after", COUNT["steps"], "steps")
    return True


def tcp_err(P, i):
    if P is None:
        return None
    ee = current_ee()
    if ee is None:
        return None
    p = P[i][0]
    return math.sqrt(sum((ee[0][k] - p[k]) ** 2 for k in range(3)))


def converge(J, P, i, grip, tol_m, max_ticks, min_ticks):
    n = 0
    err = tcp_err(P, i)
    while n < max_ticks and not COUNT["terminated"]:
        if n >= min_ticks and err is not None and err <= tol_m:
            break
        if not tick(J[i], grip):
            break
        n += 1
        err = tcp_err(P, i)
    return n, err


def push_more(P, e, grip):
    """Continue a little further along the video's final approach direction."""
    if P is None:
        note("extra push skipped: no pose series")
        return
    j = e
    while j > 0:
        dd = math.sqrt(sum((P[e][0][k] - P[j][0][k]) ** 2 for k in range(3)))
        if dd >= 0.02:
            break
        j -= 1
    d = [P[e][0][k] - P[j][0][k] for k in range(3)]
    n = math.sqrt(sum(v * v for v in d))
    if n < 0.01:
        note("extra push skipped: final approach too short", round(n, 4))
        return
    d = [v / n for v in d]
    REPORT["push_dir"] = [round(v, 3) for v in d]
    REPORT["push_from_frame"] = j
    ee0 = current_ee()
    if ee0 is None:
        return
    base = P[e][0]
    quat = P[e][1]
    frame = ee0[2]
    seed = current_joints()
    for dist in (0.01, 0.02):
        if COUNT["terminated"]:
            break
        target = [base[k] + d[k] * dist for k in range(3)]
        try:
            ik = solve_ik(Pose(target, quat, frame), seed_joints=seed)
        except Exception as exc:
            note("extra push IK exception", str(exc)[:120])
            return
        sol = ik_joints(ik) if ik.ok else None
        if sol is None:
            note("extra push IK failed at", dist)
            return
        seed = sol
        for k in range(10):
            if not tick(sol, grip):
                break
            ee = current_ee()
            if ee is not None and math.sqrt(sum((ee[0][m] - target[m]) ** 2 for m in range(3))) < 0.002:
                break
    ee1 = current_ee()
    if ee1 is not None:
        moved = sum((ee1[0][k] - ee0[0][k]) * d[k] for k in range(3))
        REPORT["extra_push_m"] = round(moved, 4)
        note("extra push moved", round(moved, 4), "m along final approach")


def replay_steps(J, P, c, e):
    try:
        CTRL["emb"] = get_robot_state().embodiment
    except Exception:
        CTRL["emb"] = None
    note("embodiment", CTRL["emb"], "grasp frame", c, "demo end", e, "pose series", P is not None)
    REPORT["grasp_index"] = c
    REPORT["demo_end"] = e
    try:
        COUNT["steps"] += result_steps(open_gripper())
    except Exception as exc:
        note("open_gripper exception", str(exc)[:120])

    cur = current_joints()
    if cur is not None:
        gap = maxabs(cur, J[0])
        if gap > 0.02:
            n = int(gap / 0.03) + 1
            note("aligning to video start over", n, "steps, gap", round(gap, 3))
            for k in range(1, n + 1):
                a = k / float(n)
                tick([cur[m] + a * (J[0][m] - cur[m]) for m in range(7)], 1.0)
            converge(J, P, 0, 1.0, 0.003, 15, 0)

    # Phase 1: approach and descend, one step per video frame, gripper open.
    lag_extra = 0
    for i in range(1, c + 1):
        if COUNT["terminated"]:
            break
        tick(J[i], 1.0)
        err = tcp_err(P, i)
        if err is not None and err > 0.02 and lag_extra < 40:
            n, err = converge(J, P, i, 1.0, 0.01, 3, 0)
            lag_extra += n
    n, err = converge(J, P, c, 1.0, 0.002, 25, 2)
    REPORT["grasp_converge_ticks"] = n
    REPORT["grasp_tcp_err"] = round(err, 4) if err is not None else None
    REPORT["steps_before_close"] = COUNT["steps"]
    note("at grasp: steps", COUNT["steps"], "tcp err", REPORT["grasp_tcp_err"], "converge ticks", n)

    if not COUNT["terminated"]:
        try:
            res = close_gripper()
            COUNT["steps"] += result_steps(res)
            note("close_gripper ok", res.ok, "steps", result_steps(res))
            try:
                note("close diagnostics", str(res.diagnostics)[:200])
            except Exception:
                pass
            if result_terminated(res):
                COUNT["terminated"] = True
        except Exception as exc:
            note("close_gripper exception", str(exc)[:160])

    # Skip the frames the video spent at rest while its gripper closed (close_gripper did that).
    h = c
    while h + 1 <= e and maxabs(J[h + 1], J[c]) < 0.003:
        h += 1
    REPORT["hold_frames_skipped"] = h - c

    # Phase 2: lift, transport, descend, insert; gripper closed.
    for i in range(h + 1, e + 1):
        if COUNT["terminated"]:
            break
        tick(J[i], 0.0)
        err = tcp_err(P, i)
        if err is not None and err > 0.02 and lag_extra < 80:
            n, err = converge(J, P, i, 0.0, 0.01, 3, 0)
            lag_extra += n
    REPORT["lag_extra_ticks"] = lag_extra
    n, err = converge(J, P, e, 0.0, 0.002, 20, 1)
    REPORT["end_tcp_err"] = round(err, 4) if err is not None else None
    note("at video end: steps", COUNT["steps"], "tcp err", REPORT["end_tcp_err"], "lag extra", lag_extra)
    if not COUNT["terminated"]:
        push_more(P, e, 0.0)
    ee = current_ee()
    if ee is not None:
        REPORT["ee_at_end"] = [round(v, 4) for v in ee[0]]
        note("ee at end", REPORT["ee_at_end"])
    REPORT["control_mode"] = CTRL["mode"]
    REPORT["steps_total"] = COUNT["steps"]


def run():
    ctx = None
    try:
        ctx = get_task_context()
        REPORT["language"] = ctx.language
        note("language:", ctx.language)
    except Exception as exc:
        note("task context exception", str(exc)[:120])
    try:
        meta = cam_robomme.get_controller_metadata()
        note("controller metadata:", str(meta)[:2500])
    except Exception as exc:
        note("controller metadata exception", str(exc)[:120])
    try:
        tmeta = cam_robomme.get_task_metadata()
        note("task metadata:", str(tmeta)[:2500])
    except Exception as exc:
        note("task metadata exception", str(exc)[:120])

    cur_j = current_joints()
    cur_ee = current_ee()
    note("current joints", [round(v, 3) for v in cur_j] if cur_j else None)
    if cur_ee is not None:
        note("current ee", [round(v, 3) for v in cur_ee[0]], [round(v, 3) for v in cur_ee[1]], cur_ee[2])

    video = fetch_video()
    if video is None:
        REPORT["status"] = "no conditioning video"
        return
    n_frames, series, images = build_series(video)
    note("frames", n_frames, "series", len(series), "image streams", len(images))
    REPORT["video_frames"] = n_frames
    REPORT["series_keys"] = sorted(series.keys())[:40]
    REPORT["image_keys"] = sorted(images.keys())[:20]


    jkey, J = pick_joint_series(series, n_frames, cur_j)
    pkey, P = pick_pose_series(series, cur_ee)
    note("joint series", jkey, "pose series", pkey)
    REPORT["joint_series"] = jkey
    REPORT["pose_series"] = pkey

    if J is not None:
        J = [v[:7] for v in J]
        e = find_demo_end(J)
        note("video joints: n", len(J), "demo end", e, "J0 vs now", round(maxabs(J[0], cur_j), 4) if cur_j else None,
             "Jlast vs now", round(maxabs(J[-1], cur_j), 4) if cur_j else None)
        gkey, c = pick_gripper_series(series, len(J), e)
        REPORT["gripper_series"] = gkey
        if c is None and P is not None and len(P) == len(J):
            c = grasp_from_z(P, e)
            note("grasp index from pose z-min", c)
        if c is None:
            c = grasp_from_segments(J, e)
            note("grasp index from motion segments", c)
        if c is None or c <= 0 or c >= e:
            REPORT["status"] = "could not find grasp frame"
            return
        REPORT["mode"] = "joint step replay"
        PA = P if (P is not None and len(P) == len(J)) else None
        replay_steps(J, PA, c, e)
        REPORT["status"] = "replayed"
        return

    if P is not None and cur_ee is not None and cur_j is not None:
        e = find_demo_end_pose(P)
        gkey, c = pick_gripper_series(series, len(P), e)
        REPORT["gripper_series"] = gkey
        if c is None:
            c = grasp_from_z(P, e)
            note("grasp index from pose z-min", c)
        if c is None or c <= 0 or c >= e:
            REPORT["status"] = "could not find grasp frame (pose mode)"
            return
        # IK every frame (consecutive frames that did not move reuse the previous solution, so
        # rest periods stay exact rests for the segment analysis).
        idx = []
        lastp = None
        for i in range(0, e + 1):
            if lastp is None or maxabs(P[i][0], lastp[0]) >= 0.0015 or qangle(P[i][1], lastp[1]) >= 0.01:
                idx.append(i)
                lastp = P[i]
        joints = poses_to_joints(P, idx, cur_ee, cur_j)
        if c not in joints and len(joints) > 0:
            note("grasp frame IK missing; nearest used")
        Jd = []
        prev = cur_j
        for i in range(0, e + 1):
            if i in joints:
                prev = joints[i]
            Jd.append(prev)
        Jd[0] = cur_j
        REPORT["mode"] = "pose replay"
        vp = [0.0]
        for i in range(1, e + 1):
            vp.append(max(maxabs(P[i][0], P[i - 1][0]), 0.3 * qangle(P[i][1], P[i - 1][1])))
        replay(Jd, c, e, vp, rest_threshold(vp, 0.001), 0.02)
        REPORT["status"] = "replayed (pose)"
        return

    REPORT["status"] = "no usable robot trajectory in conditioning video"


try:
    run()
except Exception as exc:
    REPORT["status"] = "exception"
    REPORT["error"] = str(exc)[:300]
    print("program exception", str(exc)[:300])

REPORT["steps_counted"] = COUNT["steps"]
result = REPORT
