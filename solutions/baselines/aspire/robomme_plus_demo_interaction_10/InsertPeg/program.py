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

REPORT = {"version": "v00_initial", "notes": []}
COUNT = {"steps": 0, "calls": 0, "terminated": False, "budget": 800}
STEP_BUDGET = 800
STEP_MARGIN = 20


def note(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(REPORT["notes"]) < 120:
        REPORT["notes"].append(text[:300])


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
    return COUNT["budget"] - STEP_MARGIN - COUNT["steps"]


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
# v02: frame-rate replay of the conditioning video (one video frame per control tick).
#   * The adapter converts joint commands into TCP targets, so joint-space convergence is
#     meaningless; every convergence test is in end-effector space against the video's own
#     EE poses (same public frame).
#   * Free-space segments lead the video by LEAD frames to cancel tracking lag.
#   * Contact-critical segments (final grasp descent, final insertion) are EE-gated: the
#     next frame is commanded only once the EE is within tolerance of the current one.
#   * The grasp closes only after the arm is static at the video grasp pose (the in-hand
#     peg offset is set at closure).
#   * If the insertion stalls, back off along the insertion axis and retry with the path
#     shifted toward the side the peg was deflected to.
# ----------------------------------------------------------------------------------------

LEAD = 2
STATE = {"emb": None}


def arm_command(target, grip):
    tgt = [float(v) for v in target]
    try:
        return ArmCommand("joint_position", tgt, gripper_position=float(grip), embodiment=STATE["emb"])
    except Exception:
        return ArmCommand("joint_position", tgt, gripper_position=float(grip))


def tick(target, grip):
    if COUNT["terminated"] or budget_left() <= 0:
        return False
    try:
        res = step(RobotAction(arms={"primary": arm_command(target, grip)}))
    except Exception as exc:
        note("step exception", str(exc)[:200])
        return False
    COUNT["steps"] += 1
    ok = True
    try:
        ok = True if res.ok else False
    except Exception:
        pass
    if not ok:
        try:
            note("step not ok", str(res.error)[:200])
        except Exception:
            note("step not ok")
        return False
    if result_terminated(res):
        COUNT["terminated"] = True
        note("episode terminated after", COUNT["steps"], "steps")
    return True


def vsub(a, b):
    return [a[k] - b[k] for k in range(3)]


def vadd(a, b):
    return [a[k] + b[k] for k in range(3)]


def vdot(a, b):
    return sum(a[k] * b[k] for k in range(3))


def vnorm(a):
    return math.sqrt(vdot(a, a))


def vscale(a, s):
    return [a[k] * s for k in range(3)]


def ee_pos():
    now = current_ee()
    return None if now is None else now[0]


def ee_err(target_pos):
    p = ee_pos()
    if p is None or target_pos is None:
        return None
    return vnorm(vsub(p, target_pos))


def free_replay(J, a, b, e, grip):
    """Frames a..b, one tick each, leading by LEAD frames (never past b's segment end e)."""
    for t in range(a, b + 1):
        if COUNT["terminated"]:
            return False
        if not tick(J[min(t + LEAD, e)], grip):
            return False
    return True


def gated_frame(target_j, target_p, grip, tol, max_extra):
    if not tick(target_j, grip):
        return None
    err = ee_err(target_p)
    extra = 0
    while err is not None and err > tol and extra < max_extra and not COUNT["terminated"]:
        if not tick(target_j, grip):
            return err
        extra += 1
        err = ee_err(target_p)
    return err


def settle_pose(target_j, target_p, grip, tol, max_ticks):
    prev = None
    used = 0
    for i in range(max_ticks):
        if not tick(target_j, grip):
            break
        used += 1
        p = ee_pos()
        if p is None:
            break
        err = vnorm(vsub(p, target_p))
        still = prev is not None and vnorm(vsub(p, prev)) < 0.0002
        prev = p
        if err < tol and still:
            break
    return used


def insertion_axis(P, e, back):
    j = e
    while j > 0 and vnorm(vsub(P[e][0], P[j][0])) < back:
        j -= 1
    d = vsub(P[e][0], P[j][0])
    n = vnorm(d)
    if n < 0.01:
        return None
    return vscale(d, 1.0 / n)


def first_frame_within(P, lo, e, radius):
    """Earliest frame k >= lo such that every frame from k to e stays within radius of P[e]."""
    k = e
    while k > lo and vnorm(vsub(P[k - 1][0], P[e][0])) < radius:
        k -= 1
    return k


def ik_path(P, J, frames, offset):
    out = {}
    seed = J[frames[0]]
    fails = 0
    for i in frames:
        tp = vadd(P[i][0], offset)
        try:
            ik = solve_ik(Pose(tp, P[i][1], P[i][2]), seed_joints=J[i])
            sol = ik_joints(ik) if ik.ok else None
        except Exception as exc:
            sol = None
            note("ik exception", str(exc)[:120])
        if sol is None:
            fails += 1
            continue
        out[i] = sol
    if fails:
        note("ik_path failures", fails, "of", len(frames))
    return out


def run_insertion(J, P, a, e, u, offset, tag):
    """EE-gated pass over frames a..e with a positional offset.  Returns (status, frame, deflection)."""
    frames = []
    last = None
    for i in range(a, e + 1):
        if last is None or i == e or vnorm(vsub(P[i][0], P[last][0])) >= 0.0012:
            frames.append(i)
            last = i
    if offset is None:
        targets = {i: J[i] for i in frames}
        offset = [0.0, 0.0, 0.0]
    else:
        targets = ik_path(P, J, frames, offset)
    lag_count = 0
    worst = 0.0
    for i in frames:
        if COUNT["terminated"]:
            return "terminated", i, None
        if budget_left() < 25:
            return "budget", i, None
        tj = targets.get(i)
        if tj is None:
            continue
        tp = vadd(P[i][0], offset)
        err = gated_frame(tj, tp, 0.0, 0.0015, 2)
        if err is None:
            return "tick_failed", i, None
        if err > worst:
            worst = err
        if err > 0.003:
            lag_count += 1
        else:
            lag_count = 0
        if lag_count >= 4:
            p = ee_pos()
            dv = vsub(p, tp)
            along = vdot(dv, u) if u is not None else 0.0
            perp = vsub(dv, vscale(u, along)) if u is not None else dv
            note(tag, "blocked at frame", i, "err mm", round(err * 1000, 1), "along mm", round(along * 1000, 1),
                 "perp mm", [round(v * 1000, 1) for v in perp])
            return "blocked", i, perp
    note(tag, "insertion pass complete; worst gated err mm", round(worst * 1000, 1))
    return "done", e, None


def back_off(P, J, i, u, offset, dist):
    """Retreat along the video path to the frame `dist` before frame i (with offset)."""
    j = i
    while j > 0 and vnorm(vsub(P[i][0], P[j][0])) < dist:
        j -= 1
    tp = vadd(P[j][0], offset)
    # retreat in small steps along -u from the current pose to stay inside the approach corridor
    sols = ik_path(P, J, [j], offset)
    tj = sols.get(j, J[j])
    settle_pose(tj, tp, 0.0, 0.002, 30)
    return j


def final_push(P, J, e, u, offset):
    if u is None:
        return
    base = vadd(P[e][0], offset)
    for dist in (0.004, 0.008):
        if COUNT["terminated"] or budget_left() < 20:
            return
        tp = vadd(base, vscale(u, dist))
        try:
            ik = solve_ik(Pose(tp, P[e][1], P[e][2]), seed_joints=J[e])
        except Exception as exc:
            note("push IK exception", str(exc)[:150])
            return
        sol = ik_joints(ik) if ik.ok else None
        if sol is None:
            note("push IK failed", dist)
            return
        before = ee_pos()
        settle_pose(sol, tp, 0.0, 0.0012, 15)
        after = ee_pos()
        if before is not None and after is not None:
            note("final push", dist, "moved mm", round(vdot(vsub(after, before), u) * 1000, 1))


# ----------------------------------------------------------------------------------------
# v03 additions
#   * In-hand offset measurement: in every demonstration the video's peg keeps a constant
#     depth from the wrist camera through closure, so any shift of the peg's top surface
#     measured in our own wrist RGB-D between "static at grasp pose, open" and "closed, same
#     pose" is the in-hand offset relative to the video.  The insertion path is shifted
#     to cancel it.
#   * In-contact search: if the insertion stalls, probe offsets on rings around the current
#     offset (retract a few mm, shift, push a few mm) and continue with the first that
#     advances along the insertion axis.
# ----------------------------------------------------------------------------------------


def mat3_from_q(q):
    w, x, y, z = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def wrist_camera():
    try:
        obs = get_observation(["wrist"])
        cam = obs.cameras["wrist"]
        pose = cam.camera_pose
        K = to_plain(cam.intrinsics)
        return ([float(v) for v in pose.position], qnorm([float(v) for v in pose.quaternion_wxyz]), K)
    except Exception as exc:
        note("wrist camera read failed", str(exc)[:150])
        return None


def project(cam, pw):
    t, q, K = cam
    R = mat3_from_q(q)
    d = vsub(pw, t)
    xc = R[0][0] * d[0] + R[1][0] * d[1] + R[2][0] * d[2]
    yc = R[0][1] * d[0] + R[1][1] * d[1] + R[2][1] * d[2]
    zc = R[0][2] * d[0] + R[1][2] * d[1] + R[2][2] * d[2]
    if zc <= 1e-4:
        return None
    return [K[0][0] * xc / zc + K[0][2], K[1][1] * yc / zc + K[1][2]]


def cloud_points(pc):
    try:
        pts = pc.points
    except Exception:
        return []
    out = []
    try:
        n = len(pts)
    except Exception:
        return []
    stride = 1 if n <= 6000 else n // 6000 + 1
    for i in range(0, n, stride):
        try:
            p = pts[i]
            out.append([float(p[0]), float(p[1]), float(p[2])])
        except Exception:
            pass
    return out


def quantile(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    k = int(q * (len(s) - 1))
    return s[k]


def measure_peg_top(tag):
    """Height of the grasped-peg top surface near the TCP, from wrist RGB-D."""
    ee = current_ee()
    cam = wrist_camera()
    if ee is None or cam is None:
        return None
    tcp = ee[0]
    best = None
    for dz in (0.008, 0.004, 0.012):
        px = project(cam, [tcp[0], tcp[1], tcp[2] + dz])
        if px is None:
            continue
        try:
            seg = segment_points("wrist", [[px[0], px[1]]])
        except Exception as exc:
            note(tag, "segment_points exception", str(exc)[:150])
            continue
        try:
            cands = seg.segmentations
        except Exception:
            cands = []
        if not seg.ok or not cands:
            continue
        for cand in list(cands)[:3]:
            try:
                pc = mask_to_point_cloud(cand, "wrist", target_frame=ee[2])
            except Exception as exc:
                note(tag, "mask_to_point_cloud exception", str(exc)[:150])
                continue
            pts = cloud_points(pc)
            near = [p for p in pts if (p[0] - tcp[0]) ** 2 + (p[1] - tcp[1]) ** 2 < 0.025 ** 2 and p[2] > tcp[2] - 0.003]
            if len(near) < 30:
                continue
            zs = [p[2] for p in near]
            ztop = quantile(zs, 0.7)
            top = [p for p in near if abs(p[2] - ztop) < 0.003]
            cx = sum(p[0] for p in top) / len(top)
            cy = sum(p[1] for p in top) / len(top)
            res = {"z": ztop, "xy": [cx, cy], "n": len(near), "px": [round(px[0], 1), round(px[1], 1)],
                   "zspread": round((quantile(zs, 0.9) - quantile(zs, 0.1)) * 1000, 2)}
            if best is None or res["n"] > best["n"]:
                best = res
        if best is not None:
            break
    if best is not None:
        note(tag, "peg top z rel tcp mm", round((best["z"] - tcp[2]) * 1000, 2), "n", best["n"], "px", best["px"],
             "zspread mm", best["zspread"])
        best["tcp"] = tcp
    else:
        note(tag, "peg top measurement failed")
    return best


def perp_basis(u):
    up = [0.0, 0.0, 1.0]
    v = vsub(up, vscale(u, vdot(up, u)))
    n = vnorm(v)
    if n < 1e-6:
        v = [1.0, 0.0, 0.0]
        n = 1.0
    v = vscale(v, 1.0 / n)
    w = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    return v, w


def ik_pose(pos, quat, frame, seed):
    try:
        ik = solve_ik(Pose(pos, quat, frame), seed_joints=seed)
        return ik_joints(ik) if ik.ok else None
    except Exception as exc:
        note("ik exception", str(exc)[:120])
        return None


def contact_search(P, J, i_b, u, base_offset):
    """Probe offsets around base_offset at the stall frame; return the offset that advanced."""
    v, w = perp_basis(u)
    blocked_at = ee_pos()
    s_block = vdot(blocked_at, u)
    # video frame matching the actual axial progress (not the frame that was being commanded)
    j = i_b
    while j > 1 and vdot(vsub(vadd(P[j][0], base_offset), blocked_at), u) > 0.0:
        j -= 1
    i_b = j
    REPORT["search_frame"] = j
    q = P[i_b][1]
    fr = P[i_b][2]
    cands = []
    for r in (0.0015, 0.003):
        for ang in (90, 45, 135, 0, 180, 270, 315, 225):
            a = math.radians(ang)
            cands.append([r * math.cos(a), r * math.sin(a)])   # (lateral w, vertical v)
    tried = 0
    for lat, vert in cands:
        if COUNT["terminated"] or budget_left() < 30:
            break
        o = vadd(base_offset, vadd(vscale(v, vert), vscale(w, lat)))
        back = vadd(vadd(P[i_b][0], o), vscale(u, -0.003))
        fwd = vadd(vadd(P[i_b][0], o), vscale(u, 0.004))
        jb = ik_pose(back, q, fr, J[i_b])
        jf = ik_pose(fwd, q, fr, J[i_b])
        if jb is None or jf is None:
            continue
        tried += 1
        for k in range(4):
            tick(jb, 0.0)
        for k in range(8):
            tick(jf, 0.0)
        p = ee_pos()
        prog = vdot(p, u) - s_block
        if prog > 0.0022:
            note("contact search hit after", tried, "probes; offset mm", [round(x * 1000, 1) for x in o],
                 "progress mm", round(prog * 1000, 1))
            return o, i_b
    note("contact search exhausted;", tried, "probes")
    return None, i_b


def qtile(vals, q):
    s = sorted(vals)
    if not s:
        return None
    k = int(q * (len(s) - 1))
    return s[k]


def analyze_alignment(pts, tcp, u):
    """pts: list of [x,y,z] in a z-up frame; tcp: [x,y,z]; u: horizontal unit insertion axis.
    Returns dict with dl, dh (hole centre minus peg centre, lateral / vertical, metres) or None."""
    w = [-u[1], u[0], 0.0]
    nw = (w[0] ** 2 + w[1] ** 2) ** 0.5
    w = [w[0] / nw, w[1] / nw, 0.0]
    zs = [p[2] for p in pts]
    if len(zs) < 500:
        return None, "too few points"
    table_z = qtile(zs, 0.10)
    S = []
    for p in pts:
        if p[2] < table_z + 0.004:
            continue
        rx, ry, rz = p[0] - tcp[0], p[1] - tcp[1], p[2] - tcp[2]
        s = rx * u[0] + ry * u[1] + rz * u[2]
        if s < 0.015 or s > 0.30:
            continue
        l = rx * w[0] + ry * w[1]
        if l < -0.05 or l > 0.05:
            continue
        S.append((s, l, rz))
    pegc = sorted(t[0] for t in S if -0.02 < t[2] < 0.02 and -0.02 < t[1] < 0.02)
    if len(pegc) < 50:
        return None, "no peg points"
    s_tip = None
    for i in range(len(pegc) - 1):
        if pegc[i + 1] - pegc[i] > 0.004:
            s_tip = pegc[i]
            break
    if s_tip is None:
        return None, "no peg/face gap"
    peg = [t for t in S if t[0] <= s_tip and -0.02 < t[2] < 0.02 and -0.02 < t[1] < 0.02]
    h_top = qtile([t[2] for t in peg], 0.80)
    topl = [t[1] for t in peg if abs(t[2] - h_top) < 0.002]
    if len(topl) < 20:
        return None, "no peg top"
    lmin, lmax = qtile(topl, 0.01), qtile(topl, 0.99)
    pw = lmax - lmin
    l_p = 0.5 * (lmin + lmax)
    h_p = h_top - pw / 2.0
    box = [t for t in S if t[0] > s_tip + 0.002]
    if len(box) < 50:
        return None, "no box points"
    smin = min(t[0] for t in box)
    nb = 80
    hist = [0] * nb
    for t in box:
        k = int((t[0] - smin) / 0.001)
        if 0 <= k < nb:
            hist[k] += 1
    kbest = 0
    for k in range(nb):
        if hist[k] > hist[kbest]:
            kbest = k
    s_face = smin + (kbest + 0.5) * 0.001
    h_boxtop = qtile([t[2] for t in box], 0.97)
    inner = [t for t in box if t[0] > s_face + 0.004 and t[2] < h_boxtop - 0.006 and abs(t[1] - l_p) < 0.03]
    if len(inner) < 10:
        return None, "no hole interior"
    h_bot = qtile([t[2] for t in inner], 0.03)
    l_c = qtile([t[1] for t in inner], 0.5)
    face = [t for t in box if abs(t[0] - s_face) < 0.0025]
    above = [t[2] for t in face if abs(t[1] - l_c) < 0.004 and t[2] > h_bot + 0.004]
    if len(above) < 3:
        return None, "no face above hole"
    h_te = min(above)
    band = [t for t in face if h_bot + 0.003 < t[2] < h_te - 0.003]
    left = [t[1] for t in band if t[1] < l_c]
    right = [t[1] for t in band if t[1] > l_c]
    if len(left) < 3 or len(right) < 3:
        return None, "no hole side edges"
    l_l = max(left)
    l_r = min(right)
    l_h = 0.5 * (l_l + l_r)
    h_h = 0.5 * (h_bot + h_te)
    res = {"dl": l_h - l_p, "dh": h_h - h_p, "peg_w": pw, "hole_w": l_r - l_l, "hole_h": h_te - h_bot,
           "s_tip": s_tip, "s_face": s_face, "n": len(S)}
    return res, "ok"


# ----------------------------------------------------------------------------------------
# v04: the hole's position on the box face differs between the conditioning video and the
# execution (in all three demonstrations the execution hole is several mm away from the
# video's), so the replayed insertion line must be re-aimed from live perception.  From a
# pre-insertion pose (peg tip ~1-2 cm short of the face) the wrist RGB-D sees the peg's top
# surface and the hole (face-gap edges + hole floor).  The program shifts the remaining
# insertion path so that the measured hole-minus-peg offset matches the alignment the
# demonstrations had at the same stage (lateral 0, vertical -0.5 mm), re-measures once,
# then inserts with EE gating and a fine in-contact search as fallback.
# ----------------------------------------------------------------------------------------

ALIGN_TARGET_DL = 0.0
ALIGN_TARGET_DH = -0.0005


def wrist_cloud(frame):
    """All valid wrist-camera depth points in `frame`."""
    H, W = 256, 256
    try:
        obs = get_observation(["wrist"])
        cam = obs.cameras["wrist"]
        shp = None
        try:
            shp = cam.depth_shape
        except Exception:
            shp = None
        if shp is None:
            shp = shape_of(cam.rgb)
        if shp is not None:
            H, W = int(shp[0]), int(shp[1])
    except Exception as exc:
        note("wrist observation failed", str(exc)[:150])
    mask = [[True] * W for rr in range(H)]
    pc = None
    try:
        pc = mask_to_point_cloud(mask, "wrist", target_frame=frame)
    except Exception as exc:
        note("full-mask point cloud failed", str(exc)[:200])
        pc = None
    pts = []
    if pc is not None:
        try:
            raw = to_plain(pc.points)
            for p in raw:
                if p[2] == p[2] and abs(p[0]) < 5 and abs(p[1]) < 5 and abs(p[2]) < 5:
                    pts.append([float(p[0]), float(p[1]), float(p[2])])
        except Exception as exc:
            note("point read failed", str(exc)[:150])
    if len(pts) < 500:
        # fallback: union of segmentation masks (box + peg)
        note("falling back to segmentation masks for the wrist cloud; points so far", len(pts))
        pts = []
        for prompt in ("box", "peg", "cube", "table"):
            try:
                seg = segment_text("wrist", prompt)
                if not seg.ok:
                    continue
                for cand in list(seg.segmentations)[:4]:
                    try:
                        pcc = mask_to_point_cloud(cand, "wrist", target_frame=frame)
                        pts.extend(cloud_points(pcc))
                    except Exception:
                        pass
            except Exception as exc:
                note("segment_text", prompt, "failed", str(exc)[:120])
    return pts


def measure_alignment(u, tag):
    ee = current_ee()
    if ee is None:
        return None
    pts = wrist_cloud(ee[2])
    res, msg = analyze_alignment(pts, ee[0], u)
    if res is None:
        note(tag, "alignment measurement failed:", msg, "points", len(pts))
        return None
    ok = (0.008 < res["peg_w"] < 0.05 and res["hole_w"] > res["peg_w"] and res["hole_w"] < res["peg_w"] + 0.012
          and abs(res["hole_h"] - res["hole_w"]) < 0.004)
    note(tag, "align dl mm", round(res["dl"] * 1000, 2), "dh mm", round(res["dh"] * 1000, 2), "peg w", round(res["peg_w"] * 1000, 1),
         "hole w/h", round(res["hole_w"] * 1000, 1), round(res["hole_h"] * 1000, 1), "tip/face", round(res["s_tip"], 3),
         round(res["s_face"], 3), "plausible", ok)
    if not ok:
        return None
    return res


def correction_from(res, u):
    w = [-u[1], u[0], 0.0]
    nw = math.sqrt(w[0] ** 2 + w[1] ** 2)
    w = [w[0] / nw, w[1] / nw, 0.0]
    a = res["dl"] - ALIGN_TARGET_DL
    b = res["dh"] - ALIGN_TARGET_DH
    return vadd(vscale(w, a), [0.0, 0.0, b])


def move_offset_frame(P, J, i, offset, tol, ticks):
    sol = ik_path(P, J, [i], offset).get(i)
    if sol is None:
        return False
    settle_pose(sol, vadd(P[i][0], offset), 0.0, tol, ticks)
    return True


def run():
    try:
        ctx = get_task_context()
        REPORT["language"] = ctx.language
        note("language:", ctx.language)
    except Exception as exc:
        note("task context exception", str(exc)[:120])
    st = get_robot_state()
    try:
        STATE["emb"] = st.embodiment
    except Exception:
        STATE["emb"] = None
    cur_j = current_joints()
    cur_ee = current_ee()

    video = fetch_video()
    if video is None:
        REPORT["status"] = "no conditioning video"
        return
    n_frames, series, images = build_series(video)
    jkey, J = pick_joint_series(series, n_frames, cur_j)
    pkey, P = pick_pose_series(series, cur_ee)
    note("joint series", jkey, "pose series", pkey, "frames", n_frames)
    if J is None or P is None or len(P) != len(J):
        REPORT["status"] = "no joint/pose series"
        return
    COUNT["budget"] = int(min(800, 1300 - len(J) - 70))
    J = [v[:7] for v in J]
    fr = cur_ee[2] if cur_ee is not None else "robot_base"
    P = [(p, q, fr) for (p, q) in P]
    e = find_demo_end(J)
    gkey, c = pick_gripper_series(series, len(J), e)
    if c is None:
        c = grasp_from_z(P, e)
    if c is None or c <= 5 or c >= e:
        REPORT["status"] = "could not find grasp frame"
        return
    hold_until = c
    while hold_until + 1 <= e and vnorm(vsub(P[hold_until + 1][0], P[c][0])) < 0.0015:
        hold_until += 1
    u = insertion_axis(P, e, 0.03)
    if u is not None:
        u = [u[0], u[1], 0.0]
        nu = vnorm(u)
        u = vscale(u, 1.0 / nu) if nu > 1e-6 else None
    k_ins = first_frame_within(P, hold_until + 1, e, 0.15)
    k_grasp = max(1, c - 25)
    # measurement frames: first frames along the video path within these distances of the end
    meas = []
    for dist in (0.055, 0.05, 0.045, 0.04):
        k = first_frame_within(P, k_ins, e, dist)
        if k_ins < k < e and k not in meas:
            meas.append(k)
    REPORT.update({"grasp_index": c, "hold_until": hold_until, "demo_end": e, "insert_from": k_ins,
                   "insert_axis": [round(x, 3) for x in u] if u else None, "budget": COUNT["budget"], "meas_frames": meas})
    note("grasp frame", c, "hold until", hold_until, "insert from", k_ins, "measure at", meas, "demo end", e, "axis",
         REPORT["insert_axis"], "budget", COUNT["budget"])

    # A. free-space approach
    if not free_replay(J, 1, k_grasp - 1, k_grasp, 1.0):
        REPORT["status"] = "approach failed"
        return
    # B. gated final descent, settle static, close
    worst = 0.0
    for i in range(k_grasp, c + 1):
        err = gated_frame(J[min(i + 1, c)], P[i][0], 1.0, 0.0015, 2)
        if err is None:
            break
        worst = max(worst, err)
    used = settle_pose(J[c], P[c][0], 1.0, 0.0004, 20)
    REPORT["grasp_err_mm"] = round((ee_err(P[c][0]) or 0) * 1000, 2)
    note("grasp descent worst err mm", round(worst * 1000, 1), "settle ticks", used, "grasp err mm", REPORT["grasp_err_mm"])
    for i in range(max(8, hold_until - c)):
        if not tick(J[c], 0.0):
            break
    note("closed; steps so far", COUNT["steps"])
    # C. lift and transport (free)
    if not free_replay(J, hold_until + 1, k_ins - 1, k_ins, 0.0):
        REPORT["status"] = "transport failed"
        return
    note("transport done; err at insert start mm", round((ee_err(P[k_ins - 1][0]) or 0) * 1000, 1), "steps", COUNT["steps"])
    if u is None:
        REPORT["status"] = "no insertion axis"
        return
    # D1. approach the pre-insertion poses along the video path, measure alignment
    offset = [0.0, 0.0, 0.0]
    start = k_ins
    k_m = None
    for k in meas:
        for i in range(start, k + 1):
            if COUNT["terminated"]:
                break
            gated_frame(J[i], P[i][0], 0.0, 0.0015, 2)
        start = k + 1
        settle_pose(J[k], P[k][0], 0.0, 0.0008, 12)
        res = measure_alignment(u, "meas@%d" % k)
        if res is not None:
            k_m = k
            offset = correction_from(res, u)
            break
    if k_m is not None:
        if vnorm(offset) > 0.012:
            note("correction too large, clipped", [round(x * 1000, 1) for x in offset])
            offset = vscale(offset, 0.012 / vnorm(offset))
        note("first correction mm", [round(x * 1000, 2) for x in offset])
        if move_offset_frame(P, J, k_m, offset, 0.0006, 15):
            res2 = measure_alignment(u, "re-meas@%d" % k_m)
            if res2 is not None:
                d2 = correction_from(res2, u)
                if vnorm(d2) < 0.004:
                    offset = vadd(offset, d2)
                    note("refined correction mm", [round(x * 1000, 2) for x in offset], "residual mm",
                         [round(x * 1000, 2) for x in d2])
                    if vnorm(d2) > 0.0004:
                        move_offset_frame(P, J, k_m, offset, 0.0006, 10)
        REPORT["align_offset_mm"] = [round(x * 1000, 2) for x in offset]
        ins_from = k_m
    else:
        note("no alignment measurement; inserting along the video line")
        ins_from = start
    note("insertion from frame", ins_from, "offset mm", [round(x * 1000, 2) for x in offset], "steps", COUNT["steps"])
    # D2. gated insertion with fine in-contact search on stall
    use = None if vnorm(offset) < 1e-6 else offset
    status, at, perp = run_insertion(J, P, ins_from, e, u, use, "pass0")
    searches = 0
    while status == "blocked" and searches < 2 and budget_left() > 60 and not COUNT["terminated"]:
        searches += 1
        found, j_b = contact_search_fine(P, J, at, u, offset)
        if found is None:
            break
        offset = found
        status, at, perp = run_insertion(J, P, j_b, e, u, offset, "pass-s%d" % searches)
    REPORT["insert_status"] = status
    REPORT["insert_offset_mm"] = [round(x * 1000, 2) for x in offset]
    if status == "done" and not COUNT["terminated"]:
        final_push(P, J, e, u, offset)
    REPORT["final_err_mm"] = round((ee_err(vadd(P[e][0], offset)) or 0) * 1000, 1)
    REPORT["status"] = "replayed"


def contact_search_fine(P, J, i_b, u, base_offset):
    v, w = perp_basis(u)
    blocked_at = ee_pos()
    s_block = vdot(blocked_at, u)
    j = i_b
    while j > 1 and vdot(vsub(vadd(P[j][0], base_offset), blocked_at), u) > 0.0:
        j -= 1
    i_b = j
    q = P[i_b][1]
    fr = P[i_b][2]
    tried = 0
    for r in (0.0006, 0.0012):
        for ang in (90, 270, 0, 180, 45, 135, 225, 315):
            if COUNT["terminated"] or budget_left() < 30:
                break
            a = math.radians(ang)
            o = vadd(base_offset, vadd(vscale(v, r * math.sin(a)), vscale(w, r * math.cos(a))))
            back = vadd(vadd(P[i_b][0], o), vscale(u, -0.003))
            fwd = vadd(vadd(P[i_b][0], o), vscale(u, 0.004))
            jb = ik_pose(back, q, fr, J[i_b])
            jf = ik_pose(fwd, q, fr, J[i_b])
            if jb is None or jf is None:
                continue
            tried += 1
            for k in range(4):
                tick(jb, 0.0)
            for k in range(8):
                tick(jf, 0.0)
            prog = vdot(ee_pos(), u) - s_block
            if prog > 0.0022:
                note("fine search hit after", tried, "probes; offset mm", [round(x * 1000, 2) for x in o])
                return o, i_b
    note("fine search exhausted;", tried, "probes")
    return None, i_b


try:
    run()
except Exception as exc:
    REPORT["status"] = "exception"
    REPORT["error"] = str(exc)[:300]
    print("program exception", str(exc)[:300])

REPORT["version"] = "v05_hole_alignment_fixnames"
REPORT["steps_counted"] = COUNT["steps"]
result = REPORT
