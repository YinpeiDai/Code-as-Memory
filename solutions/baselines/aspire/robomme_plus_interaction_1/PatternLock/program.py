import math

# PatternLock v01: exact per-frame replay of the conditioning-video demonstration.
# The conditioning video is a sequence of Observations whose robot_state records the
# demonstrator drawing the pattern with the attached stick.  Re-executing those joint
# states one control tick per frame reproduces the pattern; at frames where the demo
# dwells (on a target) we step until the measured tool converges onto the demo pose,
# so corners are not cut.

report = {"version": "v01_frame_replay"}

DWELL_SPEED = 0.0015      # m/frame: demo tool speed below this is a dwell (on a target)
DWELL_TOL = 0.003         # m: converge this close to the demo tool at dwell frames
DWELL_EXTRA = 4           # max extra ticks per dwell frame
FINAL_HOLD = 10           # ticks holding the final demo configuration
MAX_REPLAY_FRAMES = 1100  # keep inside the native step budget


def trunc(x, n=600):
    try:
        s = str(x)
    except Exception:
        s = "<unprintable>"
    if len(s) > n:
        return s[:n] + "..."
    return s


def vec(x):
    try:
        return [float(v) for v in x.tolist()]
    except Exception:
        return [float(v) for v in x]


def dist(a, b):
    return math.sqrt(sum((a[k] - b[k]) * (a[k] - b[k]) for k in range(3)))


def dist_xy(a, b):
    return math.sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]))


def tcp_now():
    e = get_robot_state().end_effector_poses["primary"]
    return vec(e.position), vec(e.quaternion_wxyz)


def terminal(res):
    for g in (lambda r: r.terminated, lambda r: r.truncated):
        try:
            if bool(g(res)):
                return True
        except Exception:
            pass
    return False


state0 = get_robot_state()
base_frame = state0.base_frame
embodiment = state0.embodiment
try:
    report["language"] = str(get_task_context().language)
except Exception:
    pass
print("LANGUAGE", report.get("language"))

# ---------------------------------------------------------------- read the demo
video = cam_robomme.get_conditioning_video()
frames = []
try:
    frames = list(video)
except Exception:
    frames = []
if frames:
    try:
        frames[0].robot_state
    except Exception:
        try:
            frames = list(video["frames"])
        except Exception:
            pass

J = []
P = []
G = []
for fr in frames:
    try:
        rs = fr.robot_state
        j = vec(rs.joint_positions["primary"])
        p = vec(rs.end_effector_poses["primary"].position)
    except Exception:
        continue
    g = None
    try:
        g = float(rs.gripper_positions["primary"])
    except Exception:
        g = None
    J.append(j)
    P.append(p)
    G.append(g)
print("DEMO frames", len(frames), "with state", len(J))
report["demo_frames"] = len(J)
if len(J) < 2:
    raise ValueError("conditioning video carries no robot-state trajectory")

g_now = 0.0
try:
    g_now = float(state0.gripper_positions["primary"])
except Exception:
    pass
for i in range(len(G)):
    if G[i] is None:
        G[i] = g_now

stride = 1
while len(J) / stride > MAX_REPLAY_FRAMES:
    stride += 1
idx = list(range(0, len(J), stride))
if idx[-1] != len(J) - 1:
    idx.append(len(J) - 1)

speed = [0.0] * len(P)
for i in range(1, len(P)):
    speed[i] = dist(P[i], P[i - 1])
dwell = [False] * len(P)
for i in range(1, len(P)):
    nxt = speed[i + 1] if i + 1 < len(P) else 0.0
    dwell[i] = speed[i] < DWELL_SPEED and nxt < DWELL_SPEED

# keypoints: centre frame of each dwell run (for the post-hoc check only)
keys = []
i = 1
while i < len(P):
    if dwell[i]:
        k = i
        while k + 1 < len(P) and dwell[k + 1]:
            k += 1
        keys.append((i + k) // 2)
        i = k + 1
    else:
        i += 1
zs = [p[2] for p in P]
print("DEMO z range %.4f..%.4f" % (min(zs), max(zs)))
print("DEMO dwell keypoints", [(k, "%.4f %.4f %.4f" % (P[k][0], P[k][1], P[k][2])) for k in keys])
report["demo_keypoints"] = [[round(v, 4) for v in P[k]] for k in keys]

# ---------------------------------------------------------------- go to the demo start
p_now, q_now = tcp_now()
j_now = vec(get_robot_state().joint_positions["primary"])
jdiff = max(abs(j_now[k] - J[0][k]) for k in range(7))
print("START tcp", p_now, "demo start", P[0], "joint diff %.4f" % jdiff)
if jdiff > 0.01:
    # if the tool is low (near the drawing surface) lift straight up before re-homing,
    # so the transit cannot sweep the stick across the pattern
    if p_now[2] < min(zs) + 0.06:
        r = move_to_pose(Pose((p_now[0], p_now[1], p_now[2] + 0.08), tuple(q_now), base_frame), tolerance=0.01, max_steps=120)
        print("LIFT", trunc(r.ok), trunc(r.steps_executed))
    for attempt in range(3):
        r = move_to_joints(J[0], tolerance=0.01, max_steps=150)
        print("TO_DEMO_START", attempt, trunc(r.ok), trunc(r.steps_executed))
        if r.ok:
            break


# ---------------------------------------------------------------- replay
def make_action(j, g):
    try:
        cmd = ArmCommand("joint_position", list(j), gripper_position=g, embodiment=embodiment)
    except TypeError:
        cmd = ArmCommand("joint_position", list(j), gripper_position=g)
    try:
        return RobotAction(arms={"primary": cmd})
    except TypeError:
        return RobotAction({"primary": cmd})


stopped = False
executed = []


def tick(i):
    # one control tick toward demo frame i; returns False when the episode ended
    if use_step_box[0]:
        try:
            res = step(make_action(J[i], G[i]))
            ok = True
            try:
                ok = bool(res.ok)
            except Exception:
                ok = True
            if not ok:
                print("STEP not ok; switching to move_to_joints", trunc(res, 800))
                use_step_box[0] = False
            else:
                counter[0] += 1
                if terminal(res):
                    return False
                return True
        except Exception as exc:
            print("STEP exception; switching to move_to_joints", trunc(exc, 800))
            use_step_box[0] = False
    res = move_to_joints(J[i], tolerance=0.004, max_steps=2)
    try:
        counter[0] += int(res.steps_executed)
    except Exception:
        counter[0] += 1
    if terminal(res):
        return False
    return True


use_step_box = [True]
counter = [0]
max_err_dwell = 0.0
for i in idx:
    if not tick(i):
        stopped = True
        print("EPISODE ended during replay at frame", i)
        break
    p, q = tcp_now()
    executed.append(p)
    if use_step_box[0] and not dwell[i] and dist(P[i], P[0]) > 0.03:
        # sanity: one-tick stepping must actually track the demo
        if dist(p, P[0]) < 0.005 or dist(p, P[i]) > 0.05:
            print("STEP mode not tracking (err %.4f); switching to move_to_joints" % dist(p, P[i]))
            use_step_box[0] = False
            for c in range(3):
                r = move_to_joints(J[i], tolerance=0.01, max_steps=60)
                if r.ok:
                    break
            p, q = tcp_now()
            executed.append(p)
    if dwell[i]:
        extra = 0
        err = dist(p, P[i])
        while err > DWELL_TOL and extra < DWELL_EXTRA:
            if not tick(i):
                stopped = True
                break
            extra += 1
            p, q = tcp_now()
            executed.append(p)
            err = dist(p, P[i])
        if err > max_err_dwell:
            max_err_dwell = err
        if stopped:
            break
    if i % 20 == 0:
        print("REPLAY frame", i, "tcp %.4f %.4f %.4f" % (p[0], p[1], p[2]), "demo %.4f %.4f %.4f" % (P[i][0], P[i][1], P[i][2]), "ticks", counter[0])

if not stopped:
    for h in range(FINAL_HOLD):
        if not tick(len(J) - 1):
            break
        p, q = tcp_now()
        executed.append(p)

# ---------------------------------------------------------------- check
misses = []
for k in keys:
    best = 1e9
    for p in executed:
        d = dist(p, P[k])
        if d < best:
            best = d
    misses.append(round(best, 4))
p, q = tcp_now()
print("KEYPOINT closest approach (m)", misses)
print("FINAL tcp %.4f %.4f %.4f" % (p[0], p[1], p[2]), "demo end %.4f %.4f %.4f" % (P[-1][0], P[-1][1], P[-1][2]))
print("TICKS", counter[0], "step_mode", use_step_box[0], "max dwell err %.4f" % max_err_dwell)
report["keypoint_closest"] = misses
report["ticks"] = counter[0]
report["step_mode"] = use_step_box[0]
report["final_error"] = round(dist(p, P[-1]), 4)
result = report
