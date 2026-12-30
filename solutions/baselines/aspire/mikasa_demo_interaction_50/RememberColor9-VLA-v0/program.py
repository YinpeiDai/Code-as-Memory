import math
# RememberColor9: remember cue cube colour (front camera pixels), wait for the 9 cubes,
# touch the cube of the same colour with a closed gripper.
LOG = []
def log(*parts):
    msg = " ".join(str(p) for p in parts)
    print(msg)
    LOG.append(msg[:4000])

CAM = "front"
COLOR_TOL = 15.0
PRESS_DEPTH = 0.02   # command below the observed top face so contact is reached at full speed

def get_rgb_rows(obs):
    cam = obs.cameras[CAM]
    img = None
    try:
        img = cam.rgb
    except Exception as e:
        log("no cam.rgb", e)
    if img is None:
        return None
    try:
        return img.tolist()
    except Exception as e:
        log("tolist failed", e)
    return [[[int(img[r][c][k]) for k in range(3)] for c in range(len(img[0]))] for r in range(len(img))]

def cube_pixels(rows):
    out = []
    for r in range(len(rows)):
        row = rows[r]
        for c in range(len(row)):
            px = row[c]
            mx = max(px[0], px[1], px[2])
            mn = min(px[0], px[1], px[2])
            if mx >= 120 and mn <= 40 and mx - mn >= 100:
                out.append((r, c, px[0], px[1], px[2]))
    return out

def pctl(vals, q):
    s = sorted(vals)
    i = int(round(q * (len(s) - 1)))
    return s[i]

def components(pix):
    keys = set((p[0], p[1]) for p in pix)
    seen = set()
    comps = []
    for k in keys:
        if k in seen:
            continue
        stack = [k]
        seen.add(k)
        comp = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nb = (cur[0] + dr, cur[1] + dc)
                    if nb in keys and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
        comps.append(comp)
    comps.sort(key=lambda cc: -len(cc))
    return comps

def is_done(res):
    flags = []
    for name in ("terminated", "truncated"):
        try:
            v = res.terminated if name == "terminated" else res.truncated
            flags.append(bool(v))
        except Exception:
            flags.append(False)
    return flags[0] or flags[1]

ACTION_FORM = [None]

def make_action(joints, gripper, emb, form):
    if form == 0:
        return RobotAction(arms={"primary": ArmCommand("joint_position", joints, gripper_position=gripper)}, embodiment=emb)
    if form == 1:
        return RobotAction(arms={"primary": ArmCommand("joint_position", joints, gripper_position=gripper, embodiment=emb)})
    return RobotAction(arms={"primary": ArmCommand("joint_position", joints, gripper_position=gripper, embodiment=emb)}, embodiment=emb)

def send(joints, gripper):
    emb = get_robot_state().embodiment
    if ACTION_FORM[0] is None:
        ACTION_FORM[0] = 1
    if ACTION_FORM[0] is not None:
        res = step(make_action(joints, gripper, emb, ACTION_FORM[0]))
        if not res.ok:
            raise ValueError("step failed: " + str(res.error)[:300])
        return res
    last = None
    for form in (0, 1, 2):
        try:
            act = make_action(joints, gripper, emb, form)
        except Exception as e:
            log("form", form, "construct failed", e)
            continue
        res = step(act)
        if res.ok:
            ACTION_FORM[0] = form
            log("action form", form, "accepted")
            return res
        last = res
        log("form", form, "rejected", str(res.error)[:200])
    raise ValueError("no action form accepted")

def hold_step(gripper):
    st = get_robot_state()
    return send(st.joint_positions["primary"], gripper)

status = "start"
try:
    ctx = get_task_context()
    log("LANG", ctx.language)
    try:
        log("META", str(ctx.metadata)[:600])
    except Exception as e:
        log("meta err", e)
    try:
        log("CTRL", str(cam_mikasa.get_controller_metadata())[:3000])
    except Exception as e:
        log("ctrl err", e)
    try:
        log("TASKMETA", str(cam_mikasa.get_task_metadata())[:1500])
    except Exception as e:
        log("taskmeta err", e)

    st0 = get_robot_state()
    base = st0.base_frame
    ee0 = st0.end_effector_poses["primary"]
    log("EE0", [round(float(v), 4) for v in ee0.position], [round(float(v), 4) for v in ee0.quaternion_wxyz], base)

    obs = get_observation()
    rows = get_rgb_rows(obs)
    cue_pix = cube_pixels(rows)
    log("cue pixels", len(cue_pix))
    if len(cue_pix) < 5:
        raise ValueError("no cue cube visible at reset")
    cue = [pctl([p[2 + k] for p in cue_pix], 0.9) for k in range(3)]
    log("CUE colour", cue)

    # wait: cue -> empty -> cubes
    phase = "cue"
    steps_used = 0
    for t in range(20):
        res = hold_step(1.0)
        steps_used += 1
        if is_done(res):
            log("terminated during wait")
            break
        rows = get_rgb_rows(get_observation())
        pix = cube_pixels(rows)
        log("wait", t, len(pix))
        if phase == "cue" and len(pix) == 0:
            phase = "empty"
        if len(pix) > 4 * len(cue_pix) + 100:
            phase = "cubes"
            break
    log("phase", phase, "steps", steps_used)
    if phase != "cubes":
        raise ValueError("cubes never appeared")

    match = []
    for p in pix:
        d = math.sqrt((p[2] - cue[0]) ** 2 + (p[3] - cue[1]) ** 2 + (p[4] - cue[2]) ** 2)
        if d < COLOR_TOL:
            match.append(p)
    comps = components(match)
    log("match comps", [len(cc) for cc in comps[:6]])
    if not comps:
        raise ValueError("no matching cube")
    tgt = comps[0]
    rr = sum(k[0] for k in tgt) / len(tgt)
    cc = sum(k[1] for k in tgt) / len(tgt)
    log("target px", round(rr, 1), round(cc, 1))
    tset = set(tgt)
    H = len(rows)
    W = len(rows[0])
    mask = [[((r, c) in tset) for c in range(W)] for r in range(H)]
    center = None
    try:
        pc = mask_to_point_cloud(mask, CAM, target_frame=base)
        pts = pc.points
        n = len(pts)
        sx = sum(float(p[0]) for p in pts) / n
        sy = sum(float(p[1]) for p in pts) / n
        sz = sum(float(p[2]) for p in pts) / n
        zmax = max(float(p[2]) for p in pts)
        center = [sx, sy, sz]
        log("PC own mask", n, [round(v, 4) for v in center], round(zmax, 4))
    except Exception as e:
        log("own mask pc failed", e)
    try:
        seg = segment_points(CAM, [[int(round(cc)), int(round(rr))]])
        log("segpts ok", seg.ok, len(seg.segmentations))
        pc2 = mask_to_point_cloud(seg.segmentations[0], CAM, target_frame=base)
        pts2 = pc2.points
        n2 = len(pts2)
        c2 = [sum(float(p[k]) for p in pts2) / n2 for k in range(3)]
        log("PC sam mask", n2, [round(v, 4) for v in c2])
        if center is None:
            center = c2
    except Exception as e:
        log("segment_points path failed", e)
    if center is None:
        raise ValueError("no 3D target")

    goal = [center[0], center[1], center[2] - PRESS_DEPTH]
    quat = [float(v) for v in ee0.quaternion_wxyz]
    log("GOAL", [round(v, 4) for v in goal])
    done = False
    last_q = None
    for t in range(25):
        st = get_robot_state()
        ee = st.end_effector_poses["primary"]
        pos = [float(v) for v in ee.position]
        err = math.sqrt(sum((pos[k] - goal[k]) ** 2 for k in range(3)))
        ik = solve_ik(Pose(goal, quat, base), seed_joints=st.joint_positions["primary"])
        if ik.ok:
            last_q = ik.joint_positions
        else:
            log("IK fail", t, str(ik.error)[:300])
            if t == 0:
                break
        res = send(last_q, 0.0)
        log("move", t, [round(v, 4) for v in pos], "err", round(err, 4), "ok", res.ok if True else None)
        if is_done(res):
            log("TERMINATED at move step", t)
            done = True
            break
    status = "done" if done else "no_termination"
except Exception as e:
    log("EXC", e)
    status = "error: " + str(e)[:300]

result = {"status": status, "log": LOG}
