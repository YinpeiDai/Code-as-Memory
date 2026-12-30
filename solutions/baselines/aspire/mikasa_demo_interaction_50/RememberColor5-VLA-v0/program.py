# v02: v01 + top-face xy centre, saturation-gated cue choice, prompt fallbacks.
import math

CAM = "front"
DBG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    DBG.append(s[:600])


state0 = get_robot_state()
BASE = state0.base_frame
EMB = state0.embodiment
log("LANG", get_task_context().language)


def mean_list(rows):
    n = len(rows)
    if n == 0:
        return None
    k = len(rows[0])
    return [sum(float(r[i]) for r in rows) / n for i in range(k)]


def chroma(col):
    s = col[0] + col[1] + col[2] + 1e-6
    return [col[0] / s, col[1] / s, col[2] / s]


def saturation(col):
    ch = chroma(col)
    return max(ch) - min(ch)


def cube_candidates(prompt="cube", min_score=0.2):
    seg = segment_text(CAM, prompt)
    out = []
    if not seg.ok:
        log("seg fail", seg.error)
        return out
    for cand in seg.segmentations:
        score = float(cand.score)
        if score < min_score:
            continue
        box = [float(v) for v in cand.box_xyxy]
        bw = box[2] - box[0]
        bh = box[3] - box[1]
        if bw > 40 or bh > 40:
            continue
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        dup = False
        for o in out:
            if abs(o["px"][0] - cx) < 5 and abs(o["px"][1] - cy) < 5:
                dup = True
        if dup:
            continue
        pc = mask_to_point_cloud(cand, CAM, target_frame=BASE)
        pts = pc.points
        if len(pts) < 3:
            continue
        col = None
        try:
            col = mean_list(pc.colors)
        except Exception as e:
            log("colors err", e)
        c = mean_list(pts)
        zmax = max(float(p[2]) for p in pts)
        top = [p for p in pts if float(p[2]) > zmax - 0.008]
        if len(top) >= 3:
            tc = mean_list(top)
        else:
            tc = c
        if col is None or saturation(col) < 0.4:
            continue
        out.append({"score": score, "px": [cx, cy], "n": len(pts), "center": c, "top": tc,
                    "zmax": zmax, "color": col})
    return out


def arm_action(target, grip):
    cmd = ArmCommand("joint_position", list(target), gripper_position=grip, embodiment=EMB)
    return RobotAction(arms={"primary": cmd})


cands0 = []
for prompt in ("cube", "small colored cube", "block"):
    cands0 = cube_candidates(prompt, min_score=0.05)
    if len(cands0) > 0:
        break
cue = None
for c in cands0:
    log("cue cand", round(c["score"], 3), [round(v, 3) for v in c["center"]], c["color"])
    if c["color"] is None:
        continue
    if cue is None or c["score"] > cue["score"]:
        cue = c
log("CUE", cue)

joints0 = list(state0.joint_positions["primary"])
terminated = False
steps_used = 0
cands = []
for tick in range(18):
    r = step(arm_action(joints0, 0.0))
    if not r.ok:
        log("step fail", r.error)
        break
    steps_used += 1
    if r.terminated or r.truncated:
        terminated = True
        break
    cands = cube_candidates()
    if len(cands) < 3 and tick > 0:
        alt = cube_candidates("small colored cube")
        if len(alt) > len(cands):
            cands = alt
    log("tick", tick, "n", len(cands), [round(c["score"], 2) for c in cands])
    if len(cands) >= 3:
        break

best = None
bestd = None
if cue is not None and cue["color"] is not None:
    cc = chroma(cue["color"])
    for c in cands:
        if c["color"] is None:
            continue
        ch = chroma(c["color"])
        d = sum((ch[i] - cc[i]) ** 2 for i in range(3))
        log("cand", [round(v, 3) for v in c["center"]], "top", [round(v, 3) for v in c["top"]], "ch", [round(v, 3) for v in ch],
            "d", round(d, 4), "zmax", round(c["zmax"], 3))
        if bestd is None or d < bestd:
            best = c
            bestd = d
log("TARGET", best)

moved = 0
if best is not None and not terminated:
    st = get_robot_state()
    q = list(st.end_effector_poses["primary"].quaternion_wxyz)
    tx, ty = best["top"][0], best["top"][1]
    tz = best["zmax"] - 0.01
    goal = Pose([tx, ty, tz], q, BASE)
    ik = solve_ik(goal, seed_joints=list(st.joint_positions["primary"]))
    log("IK", ik.ok, ik.error)
    if ik.ok:
        tgt = list(ik.joint_positions)
        for k in range(25):
            r = step(arm_action(tgt, 0.0))
            if not r.ok:
                log("move step fail", r.error)
                break
            steps_used += 1
            moved += 1
            p = get_robot_state().end_effector_poses["primary"].position
            log("move", k, [round(float(v), 3) for v in p])
            if r.terminated or r.truncated:
                log("terminated at move", k)
                break

result = {"steps": steps_used, "moved": moved, "debug": DBG}
