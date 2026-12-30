# RememberColor9: observe the cue cube's colour, wait through the blank phase,
# then touch (press the closed gripper onto) the cube of the same colour.
# Everything task-dependent (colours, pixel blobs, 3D target) is perceived at runtime.
import math

LOG = []


def log(*parts):
    msg = " ".join(str(p) for p in parts)
    LOG.append(msg)
    print(msg)


# ---------------------------------------------------------------- accessors
def to_list(arr):
    try:
        return arr.tolist()
    except Exception:
        pass
    try:
        return [list(row) for row in arr]
    except Exception:
        return None


def camera_record(obs, name):
    cams = None
    try:
        cams = obs.cameras
    except Exception:
        cams = None
    if cams is None:
        try:
            cams = obs["cameras"]
        except Exception:
            cams = None
    if cams is None:
        return None
    try:
        return cams[name]
    except Exception:
        pass
    try:
        for key in cams:
            if name in str(key):
                return cams[key]
    except Exception:
        pass
    return None


def camera_rgb(cam):
    if cam is None:
        return None
    arr = None
    for attempt in range(6):
        try:
            if attempt == 0:
                arr = cam.rgb
            elif attempt == 1:
                arr = cam.image
            elif attempt == 2:
                arr = cam.color
            elif attempt == 3:
                arr = cam["rgb"]
            elif attempt == 4:
                arr = cam.rgb_image
            else:
                arr = cam["image"]
        except Exception:
            arr = None
        if arr is not None:
            break
    if arr is None:
        return None
    data = to_list(arr)
    if not data:
        return None
    try:
        px = data[0][0]
        if len(px) < 3:
            return None
        # normalise to 0..255
        peak = 0.0
        for row in data[:: max(1, len(data) // 16)]:
            for p in row[:: max(1, len(row) // 16)]:
                peak = max(peak, float(p[0]), float(p[1]), float(p[2]))
        if peak <= 1.5:
            data = [[[255.0 * float(c) for c in p[:3]] for p in row] for row in data]
    except Exception:
        return None
    return data


def get_rgb(name):
    try:
        obs = get_observation([name])
    except Exception:
        try:
            obs = get_observation()
        except Exception as exc:
            log("get_observation failed", exc)
            return None
    return camera_rgb(camera_record(obs, name))


# ---------------------------------------------------------------- colour blobs
MIN_CH = 25     # a saturated cube colour has one channel near zero; the wood table never does
MAX_CH = 70
MIN_BLOB = 6
SPAN_MAX = 0.075   # one cube seen from any side; larger means two cubes or table leaked in


def find_blobs(rgb):
    """Connected components of strongly saturated pixels. Returns list of dicts."""
    if rgb is None:
        return []
    h = len(rgb)
    w = len(rgb[0])
    mark = [[0] * w for row in range(h)]
    for y in range(h):
        row = rgb[y]
        mrow = mark[y]
        for x in range(w):
            p = row[x]
            r = p[0]
            g = p[1]
            b = p[2]
            lo = min(r, g, b)
            hi = max(r, g, b)
            if lo < MIN_CH and hi > MAX_CH:
                # hue class = which channels are lit; adjacent cubes of different hue stay apart
                cut = 0.45 * hi
                mrow[x] = 1 + (1 if r > cut else 0) + (2 if g > cut else 0) + (4 if b > cut else 0)
    seen = [[False] * w for row in range(h)]
    blobs = []
    for y0 in range(h):
        for x0 in range(w):
            cls = mark[y0][x0]
            if cls == 0 or seen[y0][x0]:
                continue
            stack = [(y0, x0)]
            seen[y0][x0] = True
            pix = []
            while stack:
                y, x = stack.pop()
                pix.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    yy = y + dy
                    xx = x + dx
                    if 0 <= yy < h and 0 <= xx < w and mark[yy][xx] == cls and not seen[yy][xx]:
                        seen[yy][xx] = True
                        stack.append((yy, xx))
            if len(pix) >= MIN_BLOB:
                blobs.append(describe_blob(rgb, pix))
    return blobs


def describe_blob(rgb, pix):
    vals = []
    sx = 0.0
    sy = 0.0
    for (y, x) in pix:
        p = rgb[y][x]
        vals.append((max(p[0], p[1], p[2]), p[0], p[1], p[2]))
        sx += x
        sy += y
    vals.sort(key=lambda v: v[0])
    keep = vals[int(len(vals) * 0.7):]
    if not keep:
        keep = vals
    n = float(len(keep))
    desc = (sum(v[1] for v in keep) / n, sum(v[2] for v in keep) / n, sum(v[3] for v in keep) / n)
    return {"pix": pix, "n": len(pix), "desc": desc, "u": sx / len(pix), "v": sy / len(pix)}


def colour_dist(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def colour_name(desc):
    r, g, b = desc
    hi = max(r, g, b)
    on = [c > 0.45 * hi for c in (r, g, b)]
    dark = hi < 200
    if on == [True, False, False]:
        return "dark red" if dark else "red"
    if on == [False, True, False]:
        return "green"
    if on == [False, False, True]:
        return "blue"
    if on == [False, True, True]:
        return "teal" if dark else "cyan"
    if on == [True, False, True]:
        return "magenta"
    if on == [True, True, False]:
        return "orange" if g < 0.85 * r else "yellow"
    return "colored"


# ---------------------------------------------------------------- robot helpers
def robot_state():
    return get_robot_state()


def joints_now(state):
    try:
        return [float(v) for v in state.joint_positions["primary"]]
    except Exception:
        pass
    try:
        return [float(v) for v in state.joint_positions]
    except Exception:
        return None


def ee_pose(state):
    for attempt in range(6):
        pose = None
        try:
            if attempt == 0:
                pose = state.ee_poses["primary"]
            elif attempt == 1:
                pose = state.end_effector_poses["primary"]
            elif attempt == 2:
                pose = state.eef_poses["primary"]
            elif attempt == 3:
                pose = state.ee_pose
            elif attempt == 4:
                pose = state.end_effector_pose
            else:
                pose = state.tcp_poses["primary"]
        except Exception:
            pose = None
        if pose is not None:
            try:
                pos = [float(v) for v in pose.position]
                quat = [float(v) for v in pose.quaternion_wxyz]
                return pos, quat
            except Exception:
                continue
    return None, None


def base_frame_name(state):
    try:
        return state.base_frame
    except Exception:
        return "robot_base"


def embodiment_name(state):
    try:
        return state.embodiment
    except Exception:
        return None


def ik_joints(res):
    for attempt in range(4):
        try:
            if attempt == 0:
                j = res.joint_positions
            elif attempt == 1:
                j = res.joints
            elif attempt == 2:
                j = res.solution
            else:
                j = res.q
            if j is not None:
                try:
                    j = j["primary"]
                except Exception:
                    pass
                return [float(v) for v in j]
        except Exception:
            continue
    return None


def is_terminal(res):
    for attempt in range(4):
        try:
            if attempt == 0:
                flag = res.terminated
            elif attempt == 1:
                flag = res.truncated
            elif attempt == 2:
                flag = res.done
            else:
                flag = res.terminal
            if bool(flag):
                return True
        except Exception:
            continue
    return False


MODES = ["joint_position", "joint_positions", "absolute_joint_position", "joint"]
MODE_IDX = [0]
STEPS = [0]
FINISHED = [False]
SERVO_ONLY = [False]


def make_command(mode, target, grip, emb):
    if emb is not None:
        try:
            return ArmCommand(mode, target, gripper_position=grip, embodiment=emb)
        except Exception:
            pass
    return ArmCommand(mode, target, gripper_position=grip)


def step_error(res):
    try:
        err = res.error
    except Exception:
        return None
    if err:
        return err
    return None


def servo_tick(target):
    try:
        r = move_to_joints(target, tolerance=0.001, max_steps=1)
        STEPS[0] += 1
        if is_terminal(r):
            FINISHED[0] = True
            log("episode terminal after servo tick", STEPS[0])
        return r
    except Exception as exc:
        log("servo tick failed", exc)
        return None


def step_to(target, grip):
    """One native control tick towards an absolute joint target."""
    if FINISHED[0]:
        return None
    state = robot_state()
    emb = embodiment_name(state)
    if target is None:
        target = joints_now(state)
    if SERVO_ONLY[0]:
        return servo_tick(target)
    while MODE_IDX[0] < len(MODES):
        mode = MODES[MODE_IDX[0]]
        res = None
        try:
            res = step(RobotAction(arms={"primary": make_command(mode, target, grip, emb)}))
        except Exception as exc:
            log("step exception with mode", mode, exc)
            MODE_IDX[0] += 1
            continue
        err = step_error(res)
        STEPS[0] += 1
        if err:
            log("step error with mode", mode, err)
            text = str(err).lower()
            if "mode" in text or "unsupported" in text or "invalid" in text:
                MODE_IDX[0] += 1
                continue
        if is_terminal(res):
            FINISHED[0] = True
            log("episode terminal after step", STEPS[0])
        return res
    log("step() unusable, switching to servo ticks")
    SERVO_ONLY[0] = True
    return servo_tick(target)


# ---------------------------------------------------------------- 3D localisation
def cloud_points(pc):
    for attempt in range(3):
        try:
            if attempt == 0:
                pts = pc.points
            elif attempt == 1:
                pts = pc.xyz
            else:
                pts = pc["points"]
            pts = to_list(pts)
            if pts is not None:
                return [p for p in pts if len(p) >= 3]
        except Exception:
            continue
    return []


def summarize_points(pts):
    """Top-face centre of a cube from its observed surface points."""
    if len(pts) < 4:
        return None
    zs = sorted(p[2] for p in pts)
    top = zs[int(0.95 * (len(zs) - 1))]
    face = [p for p in pts if p[2] >= top - 0.006]
    if len(face) < 3:
        face = pts
    cx = sum(p[0] for p in face) / len(face)
    cy = sum(p[1] for p in face) / len(face)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    return {"x": cx, "y": cy, "top": top, "span": span, "n": len(pts)}


def blob_mask(blob, h, w):
    mask = [[False] * w for row in range(h)]
    for (y, x) in blob["pix"]:
        mask[y][x] = True
    return mask


def localize_blob(blob, cam, h, w, frame, cname):
    # 1) the exact perceived pixel mask
    try:
        pc = mask_to_point_cloud(blob_mask(blob, h, w), cam, target_frame=frame)
        s = summarize_points(cloud_points(pc))
        if s is not None and s["span"] < SPAN_MAX:
            log("localized via pixel mask", cam, s)
            return s
        log("pixel-mask cloud rejected", s)
    except Exception as exc:
        log("pixel-mask projection failed", exc)
    # 2) SAM from a point prompt at the blob centroid
    try:
        seg = segment_points(cam, [[blob["u"], blob["v"]]])
        cands = []
        try:
            cands = list(seg.segmentations)
        except Exception:
            try:
                cands = list(seg.masks)
            except Exception:
                cands = []
        for cand in cands[:3]:
            try:
                pc = mask_to_point_cloud(cand, cam, target_frame=frame)
                s = summarize_points(cloud_points(pc))
                if s is not None and s["span"] < SPAN_MAX:
                    log("localized via point prompt", cam, s)
                    return s
            except Exception as exc:
                log("point-prompt projection failed", exc)
    except Exception as exc:
        log("segment_points failed", exc)
    # 3) text query with the perceived colour name
    for q in (cname + " cube", cname + " block"):
        try:
            loc = localize_object(q, camera_name=cam, target_frame=frame)
            if loc.ok:
                s = summarize_points(cloud_points(loc.point_cloud))
                if s is not None and s["span"] < SPAN_MAX:
                    log("localized via text", q, s)
                    return s
        except Exception as exc:
            log("localize_object failed", q, exc)
    return None


def cloud_colours(pc):
    for attempt in range(3):
        try:
            if attempt == 0:
                cols = pc.colors
            elif attempt == 1:
                cols = pc.rgb
            else:
                cols = pc["colors"]
            cols = to_list(cols)
            if cols:
                peak = max(max(c[0], c[1], c[2]) for c in cols)
                if peak <= 1.5:
                    cols = [[255.0 * c[0], 255.0 * c[1], 255.0 * c[2]] for c in cols]
                return cols
        except Exception:
            continue
    return []


def sam_cubes(cam, frame):
    """Fallback when raw RGB is unreadable: SAM instances + coloured point clouds."""
    out = []
    for prompt in ("cube", "small colored cube"):
        try:
            seg = segment_text(cam, prompt)
            cands = list(seg.segmentations)
        except Exception as exc:
            log("segment_text failed", prompt, exc)
            continue
        for cand in cands[:12]:
            try:
                pc = mask_to_point_cloud(cand, cam, target_frame=frame)
                cols = cloud_colours(pc)
                loc = summarize_points(cloud_points(pc))
            except Exception:
                continue
            if loc is None or not cols or loc["span"] > SPAN_MAX:
                continue
            vals = sorted(cols, key=lambda c: max(c[0], c[1], c[2]))
            keep = vals[int(len(vals) * 0.7):] or vals
            n = float(len(keep))
            desc = (sum(c[0] for c in keep) / n, sum(c[1] for c in keep) / n, sum(c[2] for c in keep) / n)
            if min(desc) > 0.5 * max(desc):
                continue   # unsaturated: not one of the coloured cubes
            dup = False
            for o in out:
                if abs(o["loc"]["x"] - loc["x"]) < 0.015 and abs(o["loc"]["y"] - loc["y"]) < 0.015:
                    dup = True
            if not dup:
                out.append({"desc": desc, "loc": loc, "n": loc["n"]})
        if out:
            break
    return out


# ---------------------------------------------------------------- main
CAMS = ["wrist", "front"]
result = {"status": "started"}

try:
    ctx = get_task_context()
    try:
        log("language:", ctx.language)
    except Exception:
        pass
    try:
        log("controller:", cam_mikasa.get_controller_metadata())
    except Exception as exc:
        log("no controller metadata", exc)

    state0 = robot_state()
    frame = base_frame_name(state0)
    home = joints_now(state0)
    log("base frame", frame, "home joints", home)
    pos0, quat0 = ee_pose(state0)
    log("ee pose", pos0, quat0)

    # ---- 1. memorise the cue colour (one saturated blob per camera)
    cue = {}
    rgb_ok = False
    for cam in CAMS:
        if get_rgb(cam) is not None:
            rgb_ok = True
    sam_mode = not rgb_ok
    if sam_mode:
        log("raw RGB unavailable; using SAM colour fallback")
        for cam in CAMS:
            found = sam_cubes(cam, frame)
            if found:
                cue[cam] = max(found, key=lambda b: b["n"])["desc"]
    else:
        for wait in range(4):
            for cam in CAMS:
                if cam in cue:
                    continue
                blobs = find_blobs(get_rgb(cam))
                if len(blobs) >= 1 and len(blobs) <= 2:
                    best = max(blobs, key=lambda b: b["n"])
                    cue[cam] = best["desc"]
            if cue:
                break
            step_to(home, 0.0)
    log("cue colours", cue)
    result["cue"] = cue

    # ---- 2. wait (hold) until the choice cubes appear
    scene = {}
    watch = CAMS[0]
    for cam in CAMS:
        if cam in cue:
            watch = cam
            break
    for wait in range(20):
        if FINISHED[0]:
            break
        if sam_mode:
            found = sam_cubes(watch, frame)
            if len(found) >= 3:
                scene[watch] = found
                break
            step_to(home, 0.0)
            continue
        blobs = find_blobs(get_rgb(watch))
        if len(blobs) >= 3:
            scene[watch] = blobs
            break
        step_to(home, 0.0)
    log("choice phase reached after", STEPS[0], "steps")
    for cam in CAMS:
        if cam in scene or cam not in cue:
            continue
        if sam_mode:
            scene[cam] = sam_cubes(cam, frame)
        else:
            scene[cam] = find_blobs(get_rgb(cam))

    # ---- 3. pick the cube whose colour matches the cue
    choice = None
    for cam in CAMS:
        blobs = scene.get(cam, [])
        if cam not in cue or not blobs:
            continue
        ranked = sorted(blobs, key=lambda b: colour_dist(b["desc"], cue[cam]))
        d0 = colour_dist(ranked[0]["desc"], cue[cam])
        d1 = colour_dist(ranked[1]["desc"], cue[cam]) if len(ranked) > 1 else 999.0
        log("camera", cam, "blobs", len(blobs), "best dist", round(d0, 1), "second", round(d1, 1),
            "desc", [round(c) for c in ranked[0]["desc"]])
        if choice is None or d0 < choice["d"]:
            choice = {"cam": cam, "blob": ranked[0], "d": d0}
        if d0 < 25.0 and len(blobs) >= 8:
            break
    if choice is None:
        raise ValueError("no colour match")
    cname = colour_name(choice["blob"]["desc"])
    log("chosen", cname, "in", choice["cam"], "dist", round(choice["d"], 1))
    result["target_colour"] = cname

    # ---- 4. 3D location of the chosen cube
    if sam_mode:
        tgt = choice["blob"]["loc"]
    else:
        tgt = None
    rgb_c = None if sam_mode else get_rgb(choice["cam"])
    if tgt is None and rgb_c is None:
        raise ValueError("no image to localize from")
    if tgt is None:
        tgt = localize_blob(choice["blob"], choice["cam"], len(rgb_c), len(rgb_c[0]), frame, cname)
    if tgt is None and not sam_mode:
        # try the same colour in the other camera
        other = CAMS[1] if choice["cam"] == CAMS[0] else CAMS[0]
        blobs = scene.get(other, [])
        if other in cue and blobs:
            ranked = sorted(blobs, key=lambda b: colour_dist(b["desc"], cue[other]))
            rgb_o = get_rgb(other)
            tgt = localize_blob(ranked[0], other, len(rgb_o), len(rgb_o[0]), frame, cname)
    if tgt is None:
        raise ValueError("could not localize target cube")
    result["target"] = tgt

    # ---- 5. press the closed gripper down onto the cube's top face
    state = robot_state()
    pos, quat = ee_pose(state)
    if quat is None:
        quat = [0.0, 1.0, 0.0, 0.0]   # tool pointing straight down
    hover = [tgt["x"], tgt["y"], tgt["top"] + 0.05]
    press = [tgt["x"], tgt["y"], tgt["top"] - 0.03]
    seed = joints_now(state)

    def ik_for(p, seed_j):
        try:
            r = solve_ik(Pose(p, quat, frame), seed_joints=seed_j)
            if r.ok:
                return ik_joints(r)
            log("ik failed", p, r.error)
        except Exception as exc:
            log("ik exception", p, exc)
        return None

    q_hover = ik_for(hover, seed)
    q_press = ik_for(press, q_hover if q_hover is not None else seed)
    if q_press is None:
        press = [tgt["x"], tgt["y"], tgt["top"] - 0.005]
        q_press = ik_for(press, q_hover if q_hover is not None else seed)
    log("ik hover ok", q_hover is not None, "press ok", q_press is not None)
    if q_press is None and q_hover is None:
        raise ValueError("no IK for target")

    phase = "hover" if q_hover is not None else "press"
    for tick in range(30):
        if FINISHED[0]:
            break
        if phase == "hover":
            p_now, q_now = ee_pose(robot_state())
            close = False
            if p_now is not None:
                dist = math.sqrt(sum((p_now[i] - hover[i]) ** 2 for i in range(3)))
                close = dist < 0.04 or p_now[2] < hover[2] + 0.015
            else:
                close = tick >= 7
            if close and q_press is not None:
                phase = "press"
                log("switch to press at tick", tick, "ee", p_now)
        target = q_hover if phase == "hover" else q_press
        res = step_to(target, 0.0)
        if res is None and not FINISHED[0]:
            log("no tick executed; stopping")
            break
    p_end, q_end = ee_pose(robot_state())
    log("final ee", p_end, "steps", STEPS[0], "terminal", FINISHED[0])
    result["status"] = "done"
    result["final_ee"] = p_end
except Exception as exc:
    log("program error", exc)
    result["status"] = "error"
    result["error"] = str(exc)

result["steps"] = STEPS[0]
result["terminal"] = FINISHED[0]
result["log"] = LOG[-40:]
