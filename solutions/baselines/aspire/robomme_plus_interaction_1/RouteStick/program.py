# RouteStick v01: read the conditioning video, then replay the demonstrated
# joint/gripper trajectory (budget-aware frame subsampling for long demos).
# Everything task-dependent is derived at runtime from public APIs.
import math

report = {}

ATTR_NAMES = [
    "frames", "observations", "observation", "obs", "steps", "data", "cameras", "images",
    "rgb", "depth", "robot_state", "robot_states", "state", "states", "joint_positions",
    "joints", "qpos", "end_effector_poses", "gripper_positions", "grippers", "gripper",
    "actions", "action", "metadata", "timestamps", "timestamp", "camera_names", "fps",
    "position", "quaternion_wxyz", "frame", "front", "wrist", "image", "info", "task_context",
    "language", "intrinsics", "extrinsics", "embodiment", "base_frame", "joint_names",
    "names", "joint_velocities", "length", "camera", "segment", "phase", "label",
]


def attr(obj, name):
    if name == "frames":
        return obj.frames
    if name == "observations":
        return obj.observations
    if name == "observation":
        return obj.observation
    if name == "obs":
        return obj.obs
    if name == "steps":
        return obj.steps
    if name == "data":
        return obj.data
    if name == "cameras":
        return obj.cameras
    if name == "images":
        return obj.images
    if name == "rgb":
        return obj.rgb
    if name == "depth":
        return obj.depth
    if name == "robot_state":
        return obj.robot_state
    if name == "robot_states":
        return obj.robot_states
    if name == "state":
        return obj.state
    if name == "states":
        return obj.states
    if name == "joint_positions":
        return obj.joint_positions
    if name == "joints":
        return obj.joints
    if name == "qpos":
        return obj.qpos
    if name == "end_effector_poses":
        return obj.end_effector_poses
    if name == "gripper_positions":
        return obj.gripper_positions
    if name == "grippers":
        return obj.grippers
    if name == "gripper":
        return obj.gripper
    if name == "actions":
        return obj.actions
    if name == "action":
        return obj.action
    if name == "metadata":
        return obj.metadata
    if name == "timestamps":
        return obj.timestamps
    if name == "timestamp":
        return obj.timestamp
    if name == "camera_names":
        return obj.camera_names
    if name == "fps":
        return obj.fps
    if name == "position":
        return obj.position
    if name == "quaternion_wxyz":
        return obj.quaternion_wxyz
    if name == "frame":
        return obj.frame
    if name == "front":
        return obj.front
    if name == "wrist":
        return obj.wrist
    if name == "image":
        return obj.image
    if name == "info":
        return obj.info
    if name == "task_context":
        return obj.task_context
    if name == "language":
        return obj.language
    if name == "intrinsics":
        return obj.intrinsics
    if name == "extrinsics":
        return obj.extrinsics
    if name == "embodiment":
        return obj.embodiment
    if name == "base_frame":
        return obj.base_frame
    if name == "joint_names":
        return obj.joint_names
    if name == "names":
        return obj.names
    if name == "joint_velocities":
        return obj.joint_velocities
    if name == "length":
        return obj.length
    if name == "camera":
        return obj.camera
    if name == "segment":
        return obj.segment
    if name == "phase":
        return obj.phase
    if name == "label":
        return obj.label
    raise ValueError("no such attr " + name)


def access(obj, name):
    try:
        return obj[name]
    except Exception:
        pass
    return attr(obj, name)


def is_str(x):
    try:
        x + ""
        return True
    except Exception:
        return False


def keys_of(x):
    if is_str(x):
        return None
    try:
        return list(x.keys())
    except Exception:
        return None


def len_of(x):
    if is_str(x):
        return None
    try:
        return len(x)
    except Exception:
        return None


def shape_of(x):
    try:
        return tuple(int(v) for v in x.shape)
    except Exception:
        return None


def is_number(x):
    if is_str(x):
        return False
    if len_of(x) is not None:
        return False
    try:
        float(x)
        return True
    except Exception:
        return False


HEAVY = ["frames", "observations", "steps", "data", "cameras", "images", "rgb", "depth",
         "front", "wrist", "image", "states", "robot_states", "actions"]


def describe(x, label, depth):
    try:
        if x is None:
            print("DESC", label, "None")
            return
        if is_str(x):
            print("DESC", label, "STR", x[:400])
            return
        ks = keys_of(x)
        if ks is not None:
            print("DESC", label, "DICT n=%d keys=%s" % (len(ks), str([str(k) for k in ks[:60]])))
            if depth > 0:
                for k in ks[:40]:
                    describe(x[k], label + "." + str(k), depth - 1)
            return
        shp = shape_of(x)
        if shp is not None:
            dt = "?"
            try:
                dt = str(x.dtype)
            except Exception:
                pass
            total = 1
            for v in shp:
                total = total * v
            if total <= 40:
                vals = "?"
                try:
                    vals = str(x.tolist())
                except Exception:
                    pass
                print("DESC", label, "ARRAY shape=%s dtype=%s vals=%s" % (str(shp), dt, vals))
            else:
                print("DESC", label, "ARRAY shape=%s dtype=%s" % (str(shp), dt))
            return
        n = len_of(x)
        if n is not None:
            allnum = n <= 40 and all(is_number(x[i]) for i in range(n))
            if allnum:
                print("DESC", label, "SEQ len=%d vals=%s" % (n, str([float(x[i]) for i in range(n)])))
                return
            print("DESC", label, "SEQ len=%d" % n)
            if n > 0 and depth > 0:
                describe(x[0], label + "[0]", depth - 1)
                if n > 1:
                    describe(x[n - 1], label + "[%d]" % (n - 1), depth - 1)
            return
        if is_number(x):
            print("DESC", label, "NUM", str(x))
            return
        found = []
        for name in ATTR_NAMES:
            try:
                attr(x, name)
                found.append(name)
            except Exception:
                pass
        heavy = any(name in HEAVY for name in found)
        print("DESC", label, "OBJ attrs=%s" % str(found))
        if not heavy:
            s = str(x)
            print("DESC", label, "STR(obj)", s[:1500])
        if depth > 0:
            for name in found:
                try:
                    describe(attr(x, name), label + "." + name, depth - 1)
                except Exception as err:
                    print("DESC", label + "." + name, "ERR", str(err)[:200])
    except Exception as err:
        print("DESC", label, "DESCRIBE-ERR", str(err)[:300])


def deep_find(obj, names, depth):
    for nm in names:
        try:
            v = access(obj, nm)
            if v is not None:
                return v
        except Exception:
            pass
    if depth <= 0:
        return None
    children = []
    ks = keys_of(obj)
    if ks is not None:
        for k in ks[:30]:
            try:
                children.append(obj[k])
            except Exception:
                pass
    else:
        for nm in ["robot_state", "state", "observation", "obs", "robot", "proprio", "agent", "data", "info"]:
            try:
                children.append(access(obj, nm))
            except Exception:
                pass
    for child in children:
        if child is None or is_str(child):
            continue
        r = deep_find(child, names, depth - 1)
        if r is not None:
            return r
    return None


def primary_of(v):
    ks = keys_of(v)
    if ks is not None:
        if "primary" in ks:
            return v["primary"]
        if len(ks) > 0:
            return v[ks[0]]
    return v


def to_floats(v):
    v = primary_of(v)
    try:
        v = v.tolist()
    except Exception:
        pass
    n = len_of(v)
    if n is None:
        return None
    out = []
    for i in range(n):
        if not is_number(v[i]):
            return None
        out.append(float(v[i]))
    return out


def to_scalar(v):
    v = primary_of(v)
    if is_number(v):
        return float(v)
    try:
        return float(attr(v, "position"))
    except Exception:
        pass
    fl = to_floats(v)
    if fl is not None and len(fl) > 0:
        return sum(fl) / len(fl)
    return None


def eef_pos(v):
    v = primary_of(v)
    try:
        return [float(a) for a in attr(v, "position")]
    except Exception:
        pass
    fl = to_floats(v)
    if fl is not None and len(fl) >= 3:
        return fl[:3]
    return None


def fmt(vals):
    if vals is None:
        return "None"
    return "[" + ",".join("%.4f" % a for a in vals) + "]"


def img_hex(rgb, stride):
    try:
        rows = rgb.tolist()
    except Exception:
        rows = rgb
    h = len(rows)
    w = len(rows[0])
    scale = 1.0
    mx = 0.0
    for y in range(0, h, max(1, h // 8)):
        for x in range(0, w, max(1, w // 8)):
            for c in range(3):
                mx = max(mx, float(rows[y][x][c]))
    if mx <= 1.0:
        scale = 255.0
    parts = []
    for y in range(0, h, stride):
        row = rows[y]
        for x in range(0, w, stride):
            p = row[x]
            r = int(min(255, max(0, float(p[0]) * scale)))
            g = int(min(255, max(0, float(p[1]) * scale)))
            b = int(min(255, max(0, float(p[2]) * scale)))
            parts.append("%02x%02x%02x" % (r, g, b))
    return (w + stride - 1) // stride, (h + stride - 1) // stride, "".join(parts)


def find_rgb(frame, cam_hint):
    # returns an HxWx3 array-like for the requested camera, or None
    cands = []
    for top in ["cameras", "images", "rgb", "observation", "obs"]:
        try:
            cands.append(access(frame, top))
        except Exception:
            pass
    cands.append(frame)
    for c in cands:
        ks = keys_of(c)
        if ks is None:
            continue
        for k in ks:
            if cam_hint in str(k).lower():
                v = c[k]
                shp = shape_of(v)
                if shp is not None and len(shp) == 3:
                    return v
                for nm in ["rgb", "image", "color"]:
                    try:
                        vv = access(v, nm)
                        shp = shape_of(vv)
                        if shp is not None and len(shp) == 3:
                            return vv
                        if len_of(vv) is not None and len_of(vv[0]) is not None:
                            return vv
                    except Exception:
                        pass
                if len_of(v) is not None and len_of(v[0]) is not None and len_of(v[0][0]) is not None:
                    return v
    return None


# ---------------------------------------------------------------- context
ctx = get_task_context()
language = ""
try:
    language = str(ctx.language)
except Exception:
    pass
print("LANGUAGE:", language)
report["language"] = language
describe(ctx, "ctx", 1)

try:
    tmeta = cam_robomme.get_task_metadata()
    describe(tmeta, "task_meta", 2)
except Exception as err:
    print("task_meta ERR", str(err)[:300])
try:
    cmeta = cam_robomme.get_controller_metadata()
    describe(cmeta, "ctrl_meta", 3)
except Exception as err:
    print("ctrl_meta ERR", str(err)[:300])

state0 = get_robot_state()
print("STATE0:", str(state0)[:3000])
embodiment = None
try:
    embodiment = state0.embodiment
except Exception:
    pass
base_frame = "world"
try:
    base_frame = state0.base_frame
except Exception:
    pass
cur_q = to_floats(state0.joint_positions)
print("CUR_Q", fmt(cur_q), "embodiment", str(embodiment), "base_frame", str(base_frame))

obs0 = get_observation()
describe(obs0, "obs0", 3)
cam_names = []
try:
    cam_names = [str(k) for k in obs0.cameras.keys()]
except Exception:
    pass
print("CAM_NAMES", cam_names)
front_cam = "front"
for cn in cam_names:
    if "front" in cn.lower():
        front_cam = cn

# ---------------------------------------------------------------- video
video = None
try:
    video = cam_robomme.get_conditioning_video()
except Exception as err:
    print("VIDEO ERR", str(err)[:500])
describe(video, "video", 4)

frames = None
if video is not None:
    if keys_of(video) is None and len_of(video) is not None:
        frames = video
    else:
        for nm in ["frames", "observations", "steps", "data"]:
            try:
                f = access(video, nm)
                if len_of(f) is not None and keys_of(f) is None:
                    frames = f
                    break
            except Exception:
                pass
nframes = len_of(frames) if frames is not None else None
print("NFRAMES", nframes)
report["nframes"] = nframes

QN = ["joint_positions", "qpos", "joints", "joint_position", "robot_qpos"]
GN = ["gripper_positions", "gripper_position", "grippers", "gripper", "gripper_state", "gripper_width", "gripper_qpos"]
EN = ["end_effector_poses", "end_effector_pose", "eef_pose", "ee_pose", "tcp_pose", "eef_poses"]

Q = []
G = []
E = []
if frames is not None and nframes:
    for i in range(nframes):
        fr = frames[i]
        q = None
        g = None
        e = None
        try:
            qv = deep_find(fr, QN, 3)
            if qv is not None:
                q = to_floats(qv)
        except Exception:
            q = None
        try:
            gv = deep_find(fr, GN, 3)
            if gv is not None:
                g = to_scalar(gv)
        except Exception:
            g = None
        try:
            ev = deep_find(fr, EN, 3)
            if ev is not None:
                e = eef_pos(ev)
        except Exception:
            e = None
        Q.append(q)
        G.append(g)
        E.append(e)
elif video is not None:
    # columnar layout: per-key sequences
    try:
        qv = primary_of(deep_find(video, QN, 3))
        n = len_of(qv)
        if n is not None and n > 0 and len_of(qv[0]) is not None:
            for i in range(n):
                Q.append(to_floats(qv[i]))
    except Exception as err:
        print("columnar Q ERR", str(err)[:200])
    try:
        gv = primary_of(deep_find(video, GN, 3))
        n = len_of(gv)
        if n is not None:
            for i in range(n):
                G.append(to_scalar(gv[i]))
    except Exception as err:
        print("columnar G ERR", str(err)[:200])
    try:
        ev = primary_of(deep_find(video, EN, 3))
        n = len_of(ev)
        if n is not None:
            for i in range(n):
                E.append(eef_pos(ev[i]))
    except Exception as err:
        print("columnar E ERR", str(err)[:200])

print("STATE_COUNTS q=%d g=%d e=%d" % (sum(1 for q in Q if q is not None), sum(1 for g in G if g is not None), sum(1 for e in E if e is not None)))
for i in range(max(len(Q), len(E), len(G))):
    q = Q[i] if i < len(Q) else None
    g = G[i] if i < len(G) else None
    e = E[i] if i < len(E) else None
    print("TRAJ %d q=%s g=%s e=%s" % (i, fmt(q), "None" if g is None else "%.4f" % g, fmt(e)))

# ---------------------------------------------------------------- replay
def qdist(a, b):
    return max(abs(a[i] - b[i]) for i in range(min(len(a), len(b), 7)))


def make_action(target, grip, variant):
    if variant == 0:
        return RobotAction(arms={"primary": ArmCommand("joint_position", target, gripper_position=grip, embodiment=embodiment)})
    if variant == 1:
        return RobotAction(arms={"primary": ArmCommand("joint_position", target, gripper_position=grip)}, embodiment=embodiment)
    return RobotAction(arms={"primary": ArmCommand("joint_position", target, gripper_position=grip)})


RS = {"variant": None, "terminated": False, "steps": 0}


def do_step(target, grip):
    variants = [RS["variant"]] if RS["variant"] is not None else [0, 1, 2]
    last_err = None
    for vt in variants:
        try:
            act = make_action(target, grip, vt)
            res = step(act)
        except Exception as err:
            last_err = str(err)[:300]
            continue
        okv = True
        try:
            okv = bool(res.ok)
        except Exception:
            pass
        if not okv:
            try:
                last_err = str(res.error)[:300]
            except Exception:
                last_err = "step not ok"
            if RS["variant"] is None:
                continue
        if RS["variant"] is None:
            RS["variant"] = vt
            print("STEP variant chosen", vt, "first result:", str(res)[:1500])
        RS["steps"] = RS["steps"] + 1
        term = False
        try:
            term = bool(res.terminated) or bool(res.truncated)
        except Exception:
            pass
        if term:
            RS["terminated"] = True
        return True
    print("STEP FAILED", last_err)
    return False


replayed = False
valid = [i for i in range(len(Q)) if Q[i] is not None]
if cur_q is not None and len(valid) >= 5:
    qs = [Q[i] for i in valid]
    gs = [G[i] if i < len(G) else None for i in valid]
    # discontinuities
    jumps = []
    for k in range(len(qs) - 1):
        d = qdist(qs[k], qs[k + 1])
        if d > 0.12:
            jumps.append(k)
    motion = max(qdist(qs[0], qs[k]) for k in range(len(qs)))
    print("DEMO jumps", jumps, "motion", "%.3f" % motion, "d(cur,first)", "%.3f" % qdist(cur_q, qs[0]), "d(cur,last)", "%.3f" % qdist(cur_q, qs[len(qs) - 1]))
    report["jumps"] = jumps
    report["demo_motion"] = motion
    # contiguous chunks between jumps; demo = chunk with the most motion
    bounds = []
    st = 0
    for j in jumps:
        bounds.append((st, j))
        st = j + 1
    bounds.append((st, len(qs) - 1))
    best = None
    best_m = -1.0
    for b in bounds:
        m = max(qdist(qs[b[0]], qs[k]) for k in range(b[0], b[1] + 1))
        print("CHUNK", b, "motion %.3f" % m)
        if m > best_m:
            best_m = m
            best = b
    demo = qs[best[0]:best[1] + 1]
    dgs = gs[best[0]:best[1] + 1]
    # step budget from public task metadata; subsample frames only if the demo cannot fit
    remaining = 1500
    try:
        remaining = int(ctx.metadata["episode_steps_remaining"])
    except Exception:
        try:
            remaining = int(ctx.metadata["max_steps"])
        except Exception:
            remaining = 1500
    budget = remaining - 40
    report["step_budget"] = budget
    usable = budget - 30
    if len(demo) - 1 > usable and usable > 10:
        stride = int(math.ceil(float(len(demo) - 1) / usable))
        idx = list(range(0, len(demo), stride))
        if idx[len(idx) - 1] != len(demo) - 1:
            idx.append(len(demo) - 1)
        print("SUBSAMPLE demo frames", len(demo), "stride", stride, "->", len(idx))
        demo = [demo[k] for k in idx]
        dgs = [dgs[k] for k in idx]
        report["subsample_stride"] = stride
    report["demo_chunk"] = [best[0], best[1]]
    seg_motion = best_m
    if seg_motion > 0.05:
        # gripper command: binarize between observed extremes, with lookahead
        gvals = [g for g in dgs if g is not None]
        gbin = [None for g in dgs]
        if len(gvals) > 0 and max(gvals) - min(gvals) > 0.05 * max(1e-6, abs(max(gvals))):
            mid = 0.5 * (max(gvals) + min(gvals))
            last = None
            for k in range(len(dgs)):
                if dgs[k] is not None:
                    last = 1.0 if dgs[k] > mid else 0.0
                gbin[k] = last
            # start the commanded transition where the measured jaw starts to move
            eps = 0.03 * (max(gvals) - min(gvals))
            gcmd = [gbin[k] for k in range(len(gbin))]
            for k in range(1, len(gbin)):
                if gbin[k] is not None and gbin[k - 1] is not None and gbin[k] != gbin[k - 1]:
                    j = k - 1
                    while j > 0 and dgs[j] is not None and dgs[j - 1] is not None and abs(dgs[j] - dgs[j - 1]) > eps and k - j < 20:
                        j = j - 1
                    for m in range(j, k):
                        gcmd[m] = gbin[k]
        else:
            gcmd = [None for g in dgs]
        print("GRIPCMD", [gcmd[k] for k in range(0, len(gcmd), 5)])
        if qdist(cur_q, demo[0]) > 0.05:
            print("Robot not at demo start; moving there first")
            try:
                plan = plan_motion(demo[0], strategy=MotionStrategy(trajectory_planner="curobo"))
                if plan.ok:
                    ex = execute_trajectory(plan.trajectory)
                    print("move-to-start curobo", str(ex.ok), str(ex.status))
                else:
                    print("curobo to start failed", str(plan.error)[:400])
                    mv = move_to_joints(demo[0], tolerance=0.02, max_steps=200)
                    print("move_to_joints start", str(mv.ok))
            except Exception as err:
                print("move-to-start ERR", str(err)[:300])
        # interpolate so each tick moves at most max_delta rad
        total = 0.0
        for k in range(1, len(demo)):
            total = total + qdist(demo[k - 1], demo[k])
        max_delta = 0.03
        if total / max_delta + len(demo) > budget - 60:
            max_delta = max(0.03, total / max(1.0, budget - 60.0 - len(demo)))
        print("REPLAY frames", len(demo), "total path %.3f" % total, "max_delta %.4f" % max_delta)
        prev_g = gcmd[0]
        for k in range(1, len(demo)):
            if RS["terminated"] or RS["steps"] >= budget:
                break
            a = demo[k - 1]
            b = demo[k]
            nsub = int(math.ceil(qdist(a, b) / max_delta))
            if nsub < 1:
                nsub = 1
            ok = True
            for sidx in range(1, nsub + 1):
                f = float(sidx) / nsub
                tgt = [a[i] + f * (b[i] - a[i]) for i in range(7)]
                ok = do_step(tgt, gcmd[k])
                if not ok or RS["terminated"]:
                    break
            if not ok:
                break
            if gcmd[k] is not None and prev_g is not None and gcmd[k] != prev_g:
                # dwell so the jaw finishes its transition before the arm moves on
                for t in range(12):
                    if RS["terminated"] or RS["steps"] >= budget:
                        break
                    do_step(b[:7], gcmd[k])
            prev_g = gcmd[k]
        # settle at final demo pose
        for t in range(10):
            if RS["terminated"] or RS["steps"] >= budget:
                break
            do_step(demo[len(demo) - 1][:7], gcmd[len(gcmd) - 1])
        replayed = True
    else:
        print("Demo segment has no robot motion; no replay")
else:
    print("No joint states in video; no replay")

report["replayed"] = replayed
report["steps_done"] = RS["steps"]
report["terminated"] = RS["terminated"]
try:
    fin = get_robot_state()
    print("FINAL_Q", fmt(to_floats(fin.joint_positions)))
    print("FINAL_STATE", str(fin)[:1500])
except Exception as err:
    print("final state ERR", str(err)[:200])

result = report
