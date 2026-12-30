import math

# VideoPlaceOrder (RoboMME-Plus), v05: the identical bullseye targets SWAP positions during the
# conditioning video, so the answer is a target identity, not a location.  The program
#   1. reads the robot trajectory of the video -> the named cube's drops (release poses, times),
#   2. calibrates a pixel -> table-plane map from the current targets (pixel centroid <-> 3D centre),
#   3. detects the purple targets in the video frames and infers every pairwise swap (a swapping pair
#      stays point-symmetric about its midpoint while the line through them turns half a turn),
#   4. follows the identity of the k-th drop target to its current position and places the cube there.
# Every pose is derived at runtime from the video and perception; no world coordinates are hard-coded.

report = {"log": []}


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(report["log"]) < 300:
        report["log"].append(text[:400])


# ----------------------------------------------------------------------------- generic access

ATTR = {
    "robot_state": lambda o: o.robot_state,
    "robot": lambda o: o.robot,
    "wrist": lambda o: o.wrist,
    "state": lambda o: o.state,
    "end_effector_poses": lambda o: o.end_effector_poses,
    "ee_poses": lambda o: o.ee_poses,
    "position": lambda o: o.position,
    "quaternion_wxyz": lambda o: o.quaternion_wxyz,
    "frame": lambda o: o.frame,
    "gripper_positions": lambda o: o.gripper_positions,
    "grippers": lambda o: o.grippers,
    "gripper_position": lambda o: o.gripper_position,
    "gripper": lambda o: o.gripper,
    "gripper_widths": lambda o: o.gripper_widths,
    "gripper_states": lambda o: o.gripper_states,
    "cameras": lambda o: o.cameras,
    "images": lambda o: o.images,
    "rgb": lambda o: o.rgb,
    "image": lambda o: o.image,
    "frames": lambda o: o.frames,
    "observations": lambda o: o.observations,
    "steps": lambda o: o.steps,
    "data": lambda o: o.data,
    "tcp": lambda o: o.tcp,
    "fingers": lambda o: o.fingers,
    "tcp_quaternion_wxyz": lambda o: o.tcp_quaternion_wxyz,
    "observation": lambda o: o.observation,
    "base_frame": lambda o: o.base_frame,
    "pose": lambda o: o.pose,
    "eef_pose": lambda o: o.eef_pose,
    "ee_pose": lambda o: o.ee_pose,
    "tcp_pose": lambda o: o.tcp_pose,
    "end_effector_pose": lambda o: o.end_effector_pose,
    "robot_states": lambda o: o.robot_states,
    "states": lambda o: o.states,
    "front": lambda o: o.front,
    "points": lambda o: o.points,
    "segmentations": lambda o: o.segmentations,
    "box_xyxy": lambda o: o.box_xyxy,
    "score": lambda o: o.score,
    "ok": lambda o: o.ok,
    "steps_executed": lambda o: o.steps_executed,
    "status": lambda o: o.status,
    "language": lambda o: o.language,
    "joint_positions": lambda o: o.joint_positions,
    "depth": lambda o: o.depth,
}


def get(obj, name):
    """Mapping key first, then a literal attribute accessor. Returns None when absent."""
    if obj is None:
        return None
    try:
        value = obj[name]
        if value is not None:
            return value
    except Exception:
        pass
    try:
        fn = ATTR[name]
    except Exception:
        return None
    try:
        return fn(obj)
    except Exception:
        return None


def get_any(obj, names):
    for name in names:
        value = get(obj, name)
        if value is not None:
            return value
    return None


def short(obj, n=300):
    try:
        return str(obj)[:n]
    except Exception:
        return "<unprintable>"


def as_floats(value):
    try:
        return [float(v) for v in value]
    except Exception:
        pass
    try:
        return [float(v) for v in value.tolist()]
    except Exception:
        return None


def as_scalar(value):
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        pass
    vals = as_floats(value)
    if vals:
        return sum(vals) / len(vals)
    return None


def pick_arm(container):
    """Value for the primary arm from a mapping (or the first value / element)."""
    if container is None:
        return None
    for key in ("primary", "left", "right", 0):
        try:
            value = container[key]
            if value is not None:
                return value
        except Exception:
            pass
    try:
        for key in container.keys():
            return container[key]
    except Exception:
        pass
    try:
        for value in container.values():
            return value
    except Exception:
        pass
    return container


def seq_len(obj):
    try:
        return len(obj)
    except Exception:
        return None


# ----------------------------------------------------------------------------- math helpers

def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def qz(angle):
    return (math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0))


def qnorm(q):
    n = math.sqrt(sum(v * v for v in q))
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    return tuple(v / n for v in q)


def yaw_of_quat(q):
    w, x, y, z = q
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + z * w)
    return math.atan2(r10, r00)


def wrap_quarter(angle):
    """Cube is symmetric under 90 deg yaw: reduce to [-pi/4, pi/4]."""
    quarter = math.pi / 2.0
    return angle - quarter * round(angle / quarter)


def median(values):
    vals = sorted(values)
    if not vals:
        return None
    return vals[len(vals) // 2]


def quantile(values, fraction):
    vals = sorted(values)
    if not vals:
        return None
    return vals[int((len(vals) - 1) * fraction)]


def dist2(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


# ----------------------------------------------------------------------------- task language

ORDINALS = {
    "first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4,
    "fifth": 5, "5th": 5, "sixth": 6, "6th": 6, "seventh": 7, "eighth": 8, "last": -1,
    "final": -1,
}
COLORS = ("blue", "red", "green", "yellow", "purple", "orange", "white", "black", "pink", "cyan")


def parse_language(text):
    words = text.lower().replace(",", " ").replace(".", " ").split()
    color = None
    ordinal = None
    for i, w in enumerate(words):
        if w in COLORS and color is None and i + 1 < len(words) and words[i + 1].startswith("cube"):
            color = w
        if w in ORDINALS and ordinal is None:
            if i + 1 < len(words) and words[i + 1].startswith("target"):
                ordinal = ORDINALS[w]
    if ordinal is None:
        for w in words:
            if w in ORDINALS:
                ordinal = ORDINALS[w]
                break
    if color is None:
        for w in words:
            if w in COLORS:
                color = w
                break
    return color, ordinal


# ----------------------------------------------------------------------------- video access

def video_frames(video):
    """Return an indexable list of per-frame objects."""
    for name in ("frames", "observations", "steps", "data"):
        inner = get(video, name)
        if inner is not None and seq_len(inner):
            try:
                inner[0]
                return list(inner)
            except Exception:
                pass
    n = seq_len(video)
    if n:
        try:
            video[0]
            return list(video)
        except Exception:
            pass
    # columnar mapping of stacked arrays
    try:
        keys = list(video.keys())
    except Exception:
        keys = []
    if keys:
        length = None
        for key in keys:
            try:
                ln = len(video[key])
            except Exception:
                continue
            if ln and ln > 5 and (length is None or ln > length):
                length = ln
        if length:
            log("video looks columnar; keys", keys[:40], "len", length)
            frames = []
            for i in range(length):
                row = {}
                for key in keys:
                    try:
                        col = video[key]
                        if len(col) == length:
                            row[key] = col[i]
                    except Exception:
                        pass
                frames.append(row)
            return frames
    return []


def pose_of_state(rs):
    """(position[3], quaternion_wxyz or None, yaw or None, frame) from a RobotState-like object."""
    poses = get_any(rs, ("end_effector_poses", "ee_poses"))
    pose = pick_arm(poses) if poses is not None else None
    if pose is None:
        pose = get_any(rs, ("end_effector_pose", "eef_pose", "ee_pose", "tcp_pose", "pose"))
    if pose is not None:
        pos = as_floats(get(pose, "position"))
        quat = as_floats(get(pose, "quaternion_wxyz"))
        frame = get(pose, "frame")
        if pos is None:
            vals = as_floats(pose)
            if vals and len(vals) >= 3:
                pos = vals[:3]
                if len(vals) == 7:
                    quat = vals[3:7]
                elif len(vals) == 6:
                    return pos, None, vals[5], frame
        if pos is not None and len(pos) >= 3:
            yaw = yaw_of_quat(quat) if quat and len(quat) == 4 else None
            return pos[:3], quat, yaw, frame
    tcp = as_floats(get(rs, "tcp"))
    if tcp and len(tcp) >= 3:
        quat = as_floats(get(rs, "tcp_quaternion_wxyz"))
        yaw = None
        if quat and len(quat) == 4:
            yaw = yaw_of_quat(quat)
        elif len(tcp) >= 6:
            yaw = tcp[5]
        return tcp[:3], quat, yaw, None
    return None


def gripper_of_state(rs):
    for name in ("gripper_positions", "grippers", "gripper_widths", "gripper_states",
                 "gripper_position", "gripper", "fingers"):
        value = get(rs, name)
        if value is None:
            continue
        arm_value = pick_arm(value)
        inner = get(arm_value, "position")
        scalar = as_scalar(inner if inner is not None else arm_value)
        if scalar is not None:
            return scalar
    return None


def frame_robot(frame):
    rs = get_any(frame, ("robot_state", "state", "robot", "robot_states", "states"))
    if rs is None:
        obs = get(frame, "observation")
        if obs is not None:
            rs = get_any(obs, ("robot_state", "state", "robot"))
    candidates = [rs, frame] if rs is not None else [frame]
    for cand in candidates:
        pose = pose_of_state(cand)
        if pose is not None:
            return pose, gripper_of_state(cand)
    return None, None


def frame_front_rgb(frame):
    holders = [frame]
    obs = get(frame, "observation")
    if obs is not None:
        holders.append(obs)
    for holder in holders:
        direct = get_any(holder, ("front_rgb",))
        if direct is not None:
            return direct
        cams = get_any(holder, ("cameras", "images"))
        if cams is not None:
            cam = None
            for key in ("front", "front_camera", "base_camera", "agentview"):
                try:
                    cam = cams[key]
                    break
                except Exception:
                    cam = None
            if cam is None:
                try:
                    for key in cams.keys():
                        if "front" in str(key):
                            cam = cams[key]
                            break
                except Exception:
                    pass
            if cam is not None:
                rgb = get_any(cam, ("rgb", "image"))
                return rgb if rgb is not None else cam
        for name in ("rgb", "front"):
            holder2 = get(holder, name)
            if holder2 is None:
                continue
            inner = get_any(holder2, ("front", "rgb", "image"))
            if inner is not None and looks_like_image(inner):
                return inner
            if looks_like_image(holder2):
                return holder2
    if looks_like_image(frame):
        return frame
    return None


def looks_like_image(arr):
    try:
        px = arr[0][0]
        return len(px) == 3 and len(arr) >= 32 and len(arr[0]) >= 32
    except Exception:
        return False


# ----------------------------------------------------------------------------- event extraction (state path)

def extract_state_events(samples):
    """samples: list of dicts {pos, yaw, g}. Returns (releases, grasp_zs, method)."""
    zs = [s["pos"][2] for s in samples]
    zmin = min(zs)
    zmax = max(zs)
    gs = [s["g"] for s in samples if s["g"] is not None]
    log("state samples", len(samples), "z range", round(zmin, 3), round(zmax, 3),
        "gripper samples", len(gs), "g range", (round(min(gs), 4), round(max(gs), 4)) if gs else None)
    releases = []
    grasp_zs = []
    report["gripper_hold_level"] = None
    if len(gs) >= 0.8 * len(samples) and gs and max(gs) - min(gs) > 1e-4:
        gmax = max(gs)
        gmin = min(gs)
        thresh = gmin + 0.8 * (gmax - gmin)
        hold_levels = []
        holding = []
        for s in samples:
            g = s["g"]
            holding.append(g is not None and g < thresh)
        i = 0
        n = len(samples)
        while i < n:
            if not holding[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and holding[j + 1]:
                j += 1
            start = samples[i]
            before = samples[i - 1] if i > 0 else start
            close_pos = start["pos"] if start["pos"][2] <= before["pos"][2] else before["pos"]
            end = samples[j]
            after = samples[j + 1] if j + 1 < n else end
            rel = end if end["pos"][2] <= after["pos"][2] else after
            seg_g = [samples[k]["g"] for k in range(i, j + 1)]
            seg_g_med = median(seg_g)
            moved = dist2(close_pos, rel["pos"])
            low_close = close_pos[2] < zmin + 0.06
            empty = seg_g_med is not None and (seg_g_med - gmin) < 0.08 * (gmax - gmin)
            log("closed segment", i, j, "close", [round(v, 3) for v in close_pos],
                "release", [round(v, 3) for v in rel["pos"]], "moved", round(moved, 3),
                "g_med", round(seg_g_med, 4), "low_close", low_close, "empty", empty)
            if low_close and moved > 0.03:
                grasp_zs.append(close_pos[2])
                hold_levels.append(seg_g_med)
                releases.append({"pos": rel["pos"], "yaw": rel["yaw"], "index": rel["index"],
                                 "grasp": close_pos, "grasp_yaw": start["yaw"]})
            i = j + 1
        if releases:
            level = median(hold_levels)
            if level is not None and level - gmin > 0.15 * (gmax - gmin):
                # gripper readings are measured widths: holding a cube is visibly wider than empty
                report["gripper_hold_level"] = level
                report["gripper_empty_level"] = gmin
            return releases, grasp_zs, "gripper"
    # z-only fallback: low visits, merge, drop visits flanked by the same location (button)
    low_thresh = zmin + 0.04
    visits = []
    i = 0
    n = len(samples)
    while i < n:
        if samples[i]["pos"][2] > low_thresh:
            i += 1
            continue
        j = i
        while j + 1 < n and samples[j + 1]["pos"][2] <= low_thresh:
            j += 1
        seg = samples[i:j + 1]
        low = min(seg, key=lambda s: s["pos"][2])
        visits.append({"pos": low["pos"], "yaw": low["yaw"], "index": low["index"]})
        i = j + 1
    merged = []
    for v in visits:
        if merged and dist2(merged[-1]["pos"], v["pos"]) < 0.025:
            continue
        merged.append(v)
    changed = True
    while changed:
        changed = False
        for k in range(1, len(merged) - 1):
            if dist2(merged[k - 1]["pos"], merged[k + 1]["pos"]) < 0.025:
                log("dropping flanked visit (button press?)", [round(v, 3) for v in merged[k]["pos"]])
                merged = merged[:k] + merged[k + 2:]
                changed = True
                break
    log("z-visits", [[round(v, 3) for v in m["pos"][:2]] for m in merged])
    if len(merged) >= 2:
        for k in range(1, len(merged)):
            releases.append({"pos": merged[k]["pos"], "yaw": merged[k]["yaw"],
                             "index": merged[k]["index"], "grasp": merged[k - 1]["pos"],
                             "grasp_yaw": merged[k - 1]["yaw"]})
        grasp_zs = [m["pos"][2] for m in merged[:-1]]
    return releases, grasp_zs, "zvisits"


# ----------------------------------------------------------------------------- pixel path (fallback)

def color_test(color):
    if color == "blue":
        return lambda r, g, b: b > 100 and b > r + 70 and b > g + 70
    if color == "green":
        return lambda r, g, b: g > 100 and g > r + 70 and g > b + 70
    if color == "red":
        return lambda r, g, b: r > 100 and g < 45 and b < 45 and r > 2 * g + 60
    if color == "yellow":
        return lambda r, g, b: r > 150 and g > 150 and b < 60
    return lambda r, g, b: False


def to_rows(rgb):
    try:
        return rgb.tolist()
    except Exception:
        pass
    try:
        return [list(row) for row in rgb]
    except Exception:
        return None


def pixel_track(frames, color):
    test = color_test(color)
    n = len(frames)
    stride_t = max(1, n // 220)
    track = []
    for t in range(0, n, stride_t):
        rgb = frame_front_rgb(frames[t])
        if rgb is None:
            continue
        rows = to_rows(rgb)
        if not rows:
            continue
        h = len(rows)
        su = 0.0
        sv = 0.0
        cnt = 0
        vmax = 0
        for v in range(0, h, 2):
            row = rows[v]
            for u in range(0, len(row), 2):
                px = row[u]
                if test(px[0], px[1], px[2]):
                    su += u
                    sv += v
                    cnt += 1
                    if v > vmax:
                        vmax = v
        if cnt > 0:
            track.append({"t": t, "u": su / cnt, "v": sv / cnt, "n": cnt, "vmax": vmax})
        else:
            track.append({"t": t, "u": None, "v": None, "n": 0, "vmax": 0})
    return track, stride_t


def pixel_rests(track, min_duration):
    counts = [p["n"] for p in track if p["n"] > 0]
    if not counts:
        return []
    ref = quantile(counts, 0.5)
    rests = []
    k = 0
    m = len(track)
    while k < m:
        p = track[k]
        if p["n"] < 0.5 * ref or p["u"] is None:
            k += 1
            continue
        j = k
        while (j + 1 < m and track[j + 1]["u"] is not None and track[j + 1]["n"] >= 0.5 * ref
               and abs(track[j + 1]["u"] - p["u"]) < 2.0 and abs(track[j + 1]["v"] - p["v"]) < 2.0):
            j += 1
        if j - k + 1 >= 2 and track[j]["t"] - track[k]["t"] >= min_duration:
            seg = track[k:j + 1]
            rests.append({"u": median([s["u"] for s in seg]), "v": median([s["v"] for s in seg]),
                          "t0": seg[0]["t"], "t1": seg[-1]["t"]})
        k = j + 1
    merged = []
    for r in rests:
        if merged and abs(merged[-1]["u"] - r["u"]) < 4 and abs(merged[-1]["v"] - r["v"]) < 4:
            merged[-1]["t1"] = r["t1"]
            continue
        merged.append(r)
    return merged


# ----------------------------------------------------------------------------- perception (current scene)

def cloud_points(mask, camera, frame):
    try:
        pc = mask_to_point_cloud(mask, camera, target_frame=frame)
    except Exception as exc:
        log("mask_to_point_cloud failed", short(exc, 120))
        return []
    pts = get(pc, "points")
    if pts is None:
        return []
    try:
        return [(float(p[0]), float(p[1]), float(p[2])) for p in pts]
    except Exception:
        return []


def cloud_center(pts):
    zs = [p[2] for p in pts]
    ztop = quantile(zs, 0.95)
    zlow = quantile(zs, 0.05)
    # the top face is seen without the perspective bias of the camera-facing side face
    top = [p for p in pts if p[2] >= ztop - 0.008]
    use = top if len(top) >= 8 else pts
    xs = [p[0] for p in use]
    ys = [p[1] for p in use]
    cx = 0.5 * (quantile(xs, 0.1) + quantile(xs, 0.9))
    cy = 0.5 * (quantile(ys, 0.1) + quantile(ys, 0.9))
    return (cx, cy, ztop, zlow)


def top_face_yaw(pts):
    """Yaw (mod 90 deg) of the cube's top face from a minimum-area rectangle fit."""
    zs = [p[2] for p in pts]
    ztop = quantile(zs, 0.95)
    top = [(p[0], p[1]) for p in pts if p[2] >= ztop - 0.008]
    if len(top) < 30:
        return None
    best = None
    best_area = None
    for k in range(30):
        ang = k * (math.pi / 2.0) / 30.0
        c = math.cos(ang)
        sn = math.sin(ang)
        us = [c * x + sn * y for x, y in top]
        vs = [-sn * x + c * y for x, y in top]
        area = (quantile(us, 0.95) - quantile(us, 0.05)) * (quantile(vs, 0.95) - quantile(vs, 0.05))
        if best_area is None or area < best_area:
            best_area = area
            best = ang
    return best


def find_cube_candidates(color, frame):
    prompts = []
    if color:
        prompts.append(color + " cube")
        prompts.append(color + " block")
    prompts.append("cube")
    out = []
    for prompt in prompts:
        try:
            seg = segment_text("front", prompt)
        except Exception as exc:
            log("segment_text error", prompt, short(exc, 120))
            continue
        segs = get(seg, "segmentations")
        if not get(seg, "ok") or not segs:
            continue
        for cand in list(segs)[:6]:
            pts = cloud_points(cand, "front", frame)
            if len(pts) < 15:
                continue
            c = cloud_center(pts)
            score = as_scalar(get(cand, "score"))
            out.append({"center": c, "score": score, "prompt": prompt, "n": len(pts),
                        "yaw": top_face_yaw(pts)})
        if out:
            break
    log("cube candidates", [(p["prompt"], [round(v, 3) for v in p["center"]], p["score"]) for p in out])
    return out


def find_targets_px():
    boxes = []
    for prompt in ("purple target", "target", "bullseye", "purple circle"):
        try:
            seg = segment_text("front", prompt)
        except Exception:
            continue
        segs = get(seg, "segmentations")
        if not get(seg, "ok") or not segs:
            continue
        for cand in list(segs)[:10]:
            box = as_floats(get(cand, "box_xyxy"))
            if not box or len(box) != 4:
                continue
            boxes.append({"box": box, "seg": cand, "prompt": prompt})
        if len(boxes) >= 2:
            break
    # concentric rings of one target come back as separate boxes: keep the largest per center
    boxes = sorted(boxes, key=lambda b: -(b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]))
    kept = []
    for b in boxes:
        x1, y1, x2, y2 = b["box"]
        if (x2 - x1) > 80 or (y2 - y1) > 80:
            continue
        cu = 0.5 * (x1 + x2)
        cv = 0.5 * (y1 + y2)
        dup = False
        for k in kept:
            if abs(k["cu"] - cu) < 7 and abs(k["cv"] - cv) < 7:
                dup = True
                break
        if not dup:
            b["cu"] = cu
            b["cv"] = cv
            kept.append(b)
    return kept


# ----------------------------------------------------------------------------- motion helpers

def move(position, quat, frame, tol=0.015, steps=250, label=""):
    target = Pose((float(position[0]), float(position[1]), float(position[2])), tuple(quat), frame)
    try:
        res = move_to_pose(target, tolerance=tol, max_steps=steps)
    except Exception as exc:
        log("move_to_pose exception", label, short(exc, 200))
        res = None
    ok = bool(get(res, "ok")) if res is not None else False
    executed = get(res, "steps_executed")
    if not ok:
        log("move", label, "not ok; status", short(get(res, "status"), 80), "steps", executed,
            "err", short(get(res, "error") if res is not None else None, 200))
        try:
            if executed is None or int(executed) == 0:
                res2 = move_to_pose(target, tolerance=tol, max_steps=steps,
                                    strategy=MotionStrategy(trajectory_planner="curobo"))
                ok = bool(get(res2, "ok"))
                log("move", label, "curobo retry ok", ok, "steps", get(res2, "steps_executed"))
        except Exception as exc:
            log("curobo retry exception", label, short(exc, 200))
    else:
        log("move", label, "ok steps", executed)
    return ok


def current_pose():
    st = get_robot_state()
    pose, g = frame_robot(st)
    return pose, g





# ---------------------------------------------------------------- pure-python core (pasted into the program)
# Everything here works on plain lists; no numpy.  Pixel coordinates are (u = column, v = row).


def core_log(*parts):
    try:
        log(*parts)
    except Exception:
        print(*parts)


def is_purple(r, g, b, k):
    # bullseye targets: purple rings (blue and red both well above green); k relaxes the margins
    return b > g + 45 * k and r > g + 25 * k and b > r - 10


OFFS = (-1, 0, 1)


def merge_concentric(blobs, tol=5.0):
    """Rings of one bullseye can come apart into concentric components: merge by centroid."""
    out = []
    for b in sorted(blobs, key=lambda b: -b["n"]):
        host = None
        for o in out:
            if abs(o["u"] - b["u"]) < tol and abs(o["v"] - b["v"]) < tol:
                host = o
                break
        if host is None:
            out.append({"u": b["u"], "v": b["v"], "n": b["n"], "w": b["w"], "h": b["h"]})
        else:
            tot = host["n"] + b["n"]
            host["u"] = (host["u"] * host["n"] + b["u"] * b["n"]) / tot
            host["v"] = (host["v"] * host["n"] + b["v"] * b["n"]) / tot
            host["n"] = tot
    return out


def detect_blobs(rows, roi, step=2, k=1.0):
    """Connected purple components on a step-subsampled grid inside roi=(u0,v0,u1,v1).
    Returns list of dicts {u, v, n (full-res pixel estimate), w, h}."""
    u0, v0, u1, v1 = roi
    us = list(range(u0, u1, step))
    vs = list(range(v0, v1, step))
    W = len(us)
    H = len(vs)
    grid = [None] * H
    for j in range(H):
        row = rows[vs[j]]
        line = [False] * W
        for i in range(W):
            px = row[us[i]]
            r = px[0]
            g = px[1]
            b = px[2]
            if b > g + 40 * k and r > g + 25 * k:
                line[i] = True
        grid[j] = line
    seen = [[False] * W for _ in range(H)]
    out = []
    for j in range(H):
        gl = grid[j]
        for i in range(W):
            if not gl[i] or seen[j][i]:
                continue
            stack = [(j, i)]
            seen[j][i] = True
            su = 0.0
            sv = 0.0
            cnt = 0
            imin = i
            imax = i
            jmin = j
            jmax = j
            while stack:
                cj, ci = stack.pop()
                su += ci
                sv += cj
                cnt += 1
                if ci < imin:
                    imin = ci
                if ci > imax:
                    imax = ci
                if cj < jmin:
                    jmin = cj
                if cj > jmax:
                    jmax = cj
                # 8-connectivity with a one-cell gap bridge (rings separated by a white ring)
                for dj in OFFS:
                    nj = cj + dj
                    if nj < 0 or nj >= H:
                        continue
                    gn = grid[nj]
                    sn = seen[nj]
                    for di in OFFS:
                        ni = ci + di
                        if ni < 0 or ni >= W:
                            continue
                        if gn[ni] and not sn[ni]:
                            sn[ni] = True
                            stack.append((nj, ni))
            out.append({"u": u0 + step * su / cnt, "v": v0 + step * sv / cnt, "n": cnt * step * step,
                        "w": (imax - imin + 1) * step, "h": (jmax - jmin + 1) * step})
    return merge_concentric(out)


def dist(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def cluster_rest_positions(samples_world, n_frames, merge=0.03, min_frac=0.3):
    """samples_world: list of (x, y, t, size).  Rest positions are where blobs sit in many frames.
    Returns [(x, y, support)], centred on the fully visible (largest) detections."""
    clusters = []
    for x, y, t, n in samples_world:
        best = None
        bd = None
        for c in clusters:
            d = math.sqrt((c["x"] - x) ** 2 + (c["y"] - y) ** 2)
            if d < merge and (bd is None or d < bd):
                bd = d
                best = c
        if best is None:
            clusters.append({"x": x, "y": y, "sx": x, "sy": y, "n": 1, "ts": {t: 1}, "pts": [(n, x, y)]})
        else:
            best["sx"] += x
            best["sy"] += y
            best["n"] += 1
            best["ts"][t] = 1
            best["pts"].append((n, x, y))
            if best["n"] <= 50:
                best["x"] = best["sx"] / best["n"]
                best["y"] = best["sy"] / best["n"]
    if not clusters:
        return []
    top = max(len(c["ts"]) for c in clusters)
    rest = []
    for c in clusters:
        if len(c["ts"]) < min_frac * top:
            continue
        pts = sorted(c["pts"])
        big = pts[int(0.6 * (len(pts) - 1)):]
        xs = sorted(p[1] for p in big)
        ys = sorted(p[2] for p in big)
        rest.append((xs[len(xs) // 2], ys[len(ys) // 2], len(c["ts"])))
    merged = []
    for r in sorted(rest, key=lambda r: -r[2]):
        ok = True
        for m in merged:
            if math.sqrt((m[0] - r[0]) ** 2 + (m[1] - r[1]) ** 2) < merge:
                ok = False
                break
        if ok:
            merged.append(r)
    return merged


def line_angle(p, q):
    return math.atan2(q[1] - p[1], q[0] - p[0])


def wrap_half(a):
    """wrap an orientation difference into (-pi/2, pi/2] (lines are unoriented)."""
    while a > math.pi / 2:
        a -= math.pi
    while a <= -math.pi / 2:
        a += math.pi
    return a


def best_chain(pool, max_dt=12, rate_lo=2.0, rate_hi=11.0):
    """Longest chain of (t, err, phi) hits in which the line angle rotates steadily in one sense
    (a swap turns the pair's line by half a turn at a roughly constant rate)."""
    n = len(pool)
    lo = math.radians(rate_lo)
    hi = math.radians(rate_hi)
    best_len = {}
    prev = {}
    for b in range(n):
        for sign in (1, -1):
            best_len[(b, sign)] = 1
            prev[(b, sign)] = None
        for a in range(b - 1, -1, -1):
            dt = pool[b][0] - pool[a][0]
            if dt > max_dt:
                break
            if dt <= 0:
                continue
            pa = pool[a][2]
            pb = pool[b][2]
            if pa * pb < 0 and abs(pa) + abs(pb) < math.pi / 2:
                continue  # the line passed through the pair's own direction: that swap ended
            d = wrap_half(pb - pa)
            rate = abs(d) / dt
            if rate < lo or rate > hi:
                continue
            sign = 1 if d > 0 else -1
            if best_len[(a, sign)] + 1 > best_len[(b, sign)]:
                best_len[(b, sign)] = best_len[(a, sign)] + 1
                prev[(b, sign)] = a
    best = None
    for key in best_len:
        if best is None or best_len[key] > best_len[best]:
            best = key
    if best is None:
        return []
    chain = []
    cur = best[0]
    sign = best[1]
    while cur is not None:
        chain.append(cur)
        cur = prev[(cur, sign)]
    chain.reverse()
    return chain


def follow_blob(obs, idx, p, direction, rest, rest_tol, max_samples=30):
    """Follow one moving blob through the sampled frames (constant-velocity prediction) until it
    settles on a rest position; returns that position's index or None when the track is lost."""
    vx = 0.0
    vy = 0.0
    lost = 0
    settle = None
    q = idx
    for _ in range(max_samples):
        q2 = q + direction
        if q2 < 0 or q2 >= len(obs):
            return None
        dt = abs(obs[q2][0] - obs[q][0]) or 1
        q = q2
        pred = (p[0] + vx * dt, p[1] + vy * dt)
        best = None
        bd = None
        for c in obs[q][1]:
            d = dist(c, pred)
            if bd is None or d < bd:
                bd = d
                best = c
        if best is None or bd > 0.006 * dt + 0.02:
            lost += 1
            p = pred
            settle = None
            if lost > 3:
                return None
            continue
        lost = 0
        nvx = (best[0] - p[0]) / dt
        nvy = (best[1] - p[1]) / dt
        moved = dist(best, p)
        vx = 0.5 * vx + 0.5 * nvx
        vy = 0.5 * vy + 0.5 * nvy
        p = best
        k = None
        for r in range(len(rest)):
            if dist(p, rest[r]) < rest_tol:
                k = r
                break
        if k is not None and moved < 0.002 * dt + 0.002:
            if settle == k:
                return k
            settle = k
        else:
            settle = None
    return None


def infer_swaps(obs, rest, rest_tol=0.02, mid_tol=0.015, run_gap=18, min_frames=3, min_sweep_deg=40.0,
                debug=False, gate=0.25, rate_lo=2.0, max_dt=12):
    """obs: list of (t, [(x, y), ...]) world positions of target blobs per sampled frame.
    rest: list of (x, y) rest positions.  A swap of targets i and j moves the two point-symmetrically
    about their midpoint while the line through them rotates by half a turn, so two moving blobs
    whose midpoint is the pair's midpoint are evidence, and the accumulated rotation of the line
    through them counts how many swaps of that pair happened in a run of evidence.
    Returns a time-ordered list of swaps {i, j, t0, t1, frames, sweep}."""
    n = len(rest)
    pairs_all = []
    for i in range(n):
        for j in range(i + 1, n):
            m = ((rest[i][0] + rest[j][0]) / 2.0, (rest[i][1] + rest[j][1]) / 2.0)
            pairs_all.append((i, j, m, dist(rest[i], rest[j]), line_angle(rest[i], rest[j])))
    hits = {}
    tindex = {}
    for q in range(len(obs)):
        tindex[obs[q][0]] = q
    for t, pts in obs:
        mv = []
        for p in pts:
            dmin = None
            for r in rest:
                d = dist(p, r)
                if dmin is None or d < dmin:
                    dmin = d
            if dmin is not None and rest_tol <= dmin < gate:
                mv.append(p)
        k = len(mv)
        if k < 2:
            continue
        best_for_pair = {}
        for a in range(k):
            for b in range(a + 1, k):
                pa = mv[a]
                pb = mv[b]
                mid = ((pa[0] + pb[0]) / 2.0, (pa[1] + pb[1]) / 2.0)
                s = dist(pa, pb)
                for (i, j, m, sep, ang) in pairs_all:
                    e = dist(mid, m)
                    if e < mid_tol and 0.6 * sep < s < 3.0 * sep:
                        phi = wrap_half(line_angle(pa, pb) - ang)
                        if (i, j) not in best_for_pair or e < best_for_pair[(i, j)][0]:
                            best_for_pair[(i, j)] = (e, phi, pa, pb)
        for key in best_for_pair:
            lst = hits.get(key)
            if lst is None:
                lst = []
                hits[key] = lst
            bf = best_for_pair[key]
            lst.append((t, bf[0], bf[1], bf[2], bf[3]))
    if debug:
        for key in sorted(hits):
            print("    hits", key, [(h[0], round(h[1], 3), int(math.degrees(h[2]))) for h in hits[key]])
    swaps = []
    for key in hits:
        pool = sorted(hits[key])
        while len(pool) >= min_frames:
            chain = best_chain(pool, max_dt=max_dt, rate_lo=rate_lo)
            if len(chain) < min_frames:
                break
            run = [pool[c] for c in chain]
            sweep = 0.0
            for q in range(1, len(run)):
                sweep += abs(wrap_half(run[q][2] - run[q - 1][2]))
            sweep = math.degrees(sweep)
            err = sum(r[1] for r in run) / len(run)
            rec = {"i": key[0], "j": key[1], "t0": run[0][0], "t1": run[-1][0], "frames": len(run),
                   "err": err, "sweep": sweep, "phi0": math.degrees(run[0][2]),
                   "phi1": math.degrees(run[-1][2]), "score": len(run) - 0.5 * err / mid_tol,
                   "count": 1}
            if debug:
                print("    chain", key, rec["t0"], rec["t1"], "frames", len(run), "sweep %.0f" % sweep,
                      "phi %.0f..%.0f" % (rec["phi0"], rec["phi1"]), "err %.4f" % err, "count", rec["count"])
            if sweep >= min_sweep_deg:
                ends = []
                ia = tindex.get(run[0][0])
                ib = tindex.get(run[-1][0])
                if ia is not None:
                    for q in (run[0][3], run[0][4]):
                        ends.append(follow_blob(obs, ia, q, -1, rest, rest_tol))
                if ib is not None:
                    for q in (run[-1][3], run[-1][4]):
                        ends.append(follow_blob(obs, ib, q, 1, rest, rest_tol))
                good = sum(1 for k in ends if k is not None and k in key)
                bad = sum(1 for k in ends if k is not None and k not in key)
                rec["ends_good"] = good
                rec["ends_bad"] = bad
                rec["score"] += 2.0 * good - 3.0 * bad
                if debug:
                    print("      ends", ends, "good", good, "bad", bad)
                if not (bad >= 2 and good <= bad):
                    swaps.append(rec)
            used = {}
            for c in chain:
                used[c] = 1
            pool = [pool[q] for q in range(len(pool)) if q not in used]
    swaps.sort(key=lambda s: -s["score"])
    kept = []
    for s in swaps:
        ok = True
        for k2 in kept:
            share = s["i"] in (k2["i"], k2["j"]) or s["j"] in (k2["i"], k2["j"])
            overlap = not (s["t1"] < k2["t0"] - 2 or s["t0"] > k2["t1"] + 2)
            if share and overlap:
                ok = False
                break
        if ok:
            kept.append(s)
    kept.sort(key=lambda s: 0.5 * (s["t0"] + s["t1"]))
    return kept


def transports(samples):
    """samples: list of {pos, yaw, g, t}.  Returns [(grasp_pos, grasp_yaw, release_pos, release_yaw, t_grasp, t_release)]."""
    gs = [s["g"] for s in samples if s["g"] is not None]
    zs = [s["pos"][2] for s in samples]
    zmin = min(zs)
    out = []
    if not gs or max(gs) - min(gs) < 1e-4:
        return out
    gmax = max(gs)
    gmin = min(gs)
    thresh = gmin + 0.8 * (gmax - gmin)
    n = len(samples)
    holding = [(s["g"] is not None and s["g"] < thresh) for s in samples]
    i = 0
    while i < n:
        if not holding[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and holding[j + 1]:
            j += 1
        start = samples[i]
        before = samples[i - 1] if i > 0 else start
        close = start if start["pos"][2] <= before["pos"][2] else before
        end = samples[j]
        after = samples[j + 1] if j + 1 < n else end
        rel = end if end["pos"][2] <= after["pos"][2] else after
        seg_g = sorted(samples[k]["g"] for k in range(i, j + 1))
        g_med = seg_g[len(seg_g) // 2]
        empty = (g_med - gmin) < 0.08 * (gmax - gmin)
        low = close["pos"][2] < zmin + 0.06
        moved = dist(close["pos"], rel["pos"])
        if low and moved > 0.03 and j + 1 < n:
            out.append({"grasp": close["pos"], "grasp_yaw": close["yaw"], "release": rel["pos"],
                        "release_yaw": rel["yaw"], "t_grasp": close["t"], "t_release": rel["t"],
                        "empty": empty, "g_med": g_med})
        i = j + 1
    return out

# ============================================================================= v01 additions

# ----------------------------------------------------------------------------- frame access (h5-style keys too)

def frame_rgb(frame):
    rgb = frame_front_rgb(frame)
    if rgb is not None:
        return rgb
    for name in ("front_rgb", "rgb_front", "front_image"):
        v = get(frame, name)
        if v is not None:
            return v
    obs = get(frame, "obs")
    if obs is not None:
        return frame_rgb(obs)
    return None


def frame_pose_gripper(frame):
    """(pos[3], yaw, quat or None) and gripper scalar (larger = more open) from any frame layout."""
    pose, g = frame_robot(frame)
    holders = [frame]
    for name in ("obs", "observation"):
        h = get(frame, name)
        if h is not None:
            holders.append(h)
    if pose is None:
        for h in holders:
            es = as_floats(get(h, "eef_state"))
            if es and len(es) >= 6:
                pose = (es[:3], None, es[5], None)
                break
            raw = get(h, "eef_state_raw")
            if raw is not None:
                pos = as_floats(get(raw, "pose"))
                quat = as_floats(get(raw, "quat"))
                if pos and len(pos) >= 3:
                    yaw = yaw_of_quat(quat) if quat and len(quat) == 4 else None
                    pose = (pos[:3], quat, yaw, None)
                    break
    if g is None:
        for h in holders:
            gs = get(h, "gripper_state")
            sc = as_scalar(gs) if gs is not None else None
            if sc is not None:
                g = sc
                break
            cl = get(h, "is_gripper_close")
            if cl is not None:
                try:
                    g = 0.0 if bool(cl) else 1.0
                    break
                except Exception:
                    pass
    return pose, g


def rgb_rows(rgb):
    rows = to_rows(rgb)
    if rows is None:
        return None
    try:
        px = rows[0][0]
        if len(px) < 3:
            return None
    except Exception:
        return None
    # float images in [0, 1]: rescale once
    try:
        h = len(rows)
        w = len(rows[0])
        peak = 0.0
        for v in range(0, h, max(1, h // 8)):
            for u in range(0, w, max(1, w // 8)):
                for c in range(3):
                    if rows[v][u][c] > peak:
                        peak = rows[v][u][c]
        if peak <= 1.0:
            rows = [[[255.0 * px[0], 255.0 * px[1], 255.0 * px[2]] for px in row] for row in rows]
    except Exception:
        pass
    return rows


def image_size(rows):
    try:
        return len(rows[0]), len(rows)
    except Exception:
        return None, None


# ----------------------------------------------------------------------------- small linear algebra

def solve_linear(A, b):
    """Gaussian elimination with partial pivoting; A is n x n (lists)."""
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-12:
            return None
        M[c], M[piv] = M[piv], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                if f != 0.0:
                    for k in range(c, n + 1):
                        M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] for i in range(n)]


def fit_homography(src, dst):
    """Least-squares homography src(u, v) -> dst(x, y) with h33 = 1 (needs >= 4 points)."""
    if len(src) < 4:
        return None
    su = sum(p[0] for p in src) / len(src)
    sv = sum(p[1] for p in src) / len(src)
    ss = sum(math.sqrt((p[0] - su) ** 2 + (p[1] - sv) ** 2) for p in src) / len(src) or 1.0
    dx = sum(p[0] for p in dst) / len(dst)
    dy = sum(p[1] for p in dst) / len(dst)
    ds = sum(math.sqrt((p[0] - dx) ** 2 + (p[1] - dy) ** 2) for p in dst) / len(dst) or 1.0
    AtA = [[0.0] * 8 for _ in range(8)]
    Atb = [0.0] * 8
    for (u, v), (x, y) in zip(src, dst):
        u = (u - su) / ss
        v = (v - sv) / ss
        x = (x - dx) / ds
        y = (y - dy) / ds
        rows = ([u, v, 1.0, 0.0, 0.0, 0.0, -u * x, -v * x], x), ([0.0, 0.0, 0.0, u, v, 1.0, -u * y, -v * y], y)
        for a, bb in rows:
            for i in range(8):
                Atb[i] += a[i] * bb
                ai = a[i]
                if ai != 0.0:
                    Ai = AtA[i]
                    for j in range(8):
                        Ai[j] += ai * a[j]
    if len(src) == 4:
        for i in range(8):
            AtA[i][i] += 1e-12
    h = solve_linear(AtA, Atb)
    if h is None:
        return None
    return {"h": h, "su": su, "sv": sv, "ss": ss, "dx": dx, "dy": dy, "ds": ds}


def fit_affine(src, dst):
    if len(src) < 3:
        return None
    AtA = [[0.0] * 3 for _ in range(3)]
    bx = [0.0] * 3
    by = [0.0] * 3
    for (u, v), (x, y) in zip(src, dst):
        a = [u, v, 1.0]
        for i in range(3):
            bx[i] += a[i] * x
            by[i] += a[i] * y
            for j in range(3):
                AtA[i][j] += a[i] * a[j]
    cx = solve_linear(AtA, bx)
    cy = solve_linear(AtA, by)
    if cx is None or cy is None:
        return None
    return {"affine": (cx, cy)}


def apply_map(H, u, v):
    if "affine" in H:
        cx, cy = H["affine"]
        return (cx[0] * u + cx[1] * v + cx[2], cy[0] * u + cy[1] * v + cy[2])
    h = H["h"]
    u = (u - H["su"]) / H["ss"]
    v = (v - H["sv"]) / H["ss"]
    w = h[6] * u + h[7] * v + 1.0
    if abs(w) < 1e-9:
        w = 1e-9
    x = (h[0] * u + h[1] * v + h[2]) / w
    y = (h[3] * u + h[4] * v + h[5]) / w
    return (x * H["ds"] + H["dx"], y * H["ds"] + H["dy"])


def map_residuals(H, src, dst):
    return [dist(apply_map(H, s[0], s[1]), d) for s, d in zip(src, dst)]


# ----------------------------------------------------------------------------- calibration from the current scene

def blob_filter(blobs, scale):
    out = []
    for b in blobs:
        if b["n"] >= 24 * scale * scale and b["w"] <= 44 * scale and b["h"] <= 30 * scale:
            out.append(b)
    return out


def detect_targets(rows, scale, roi, k=1.0):
    step = max(1, int(round(2 * scale)))
    bl = detect_blobs(rows, roi, step=step, k=k)
    # merge_concentric inside detect_blobs uses a 256-px tolerance; repeat with the scaled one
    bl = merge_concentric(bl, tol=5.0 * scale)
    return blob_filter(bl, scale)


def seg_list(segset):
    segs = get(segset, "segmentations")
    if segs is None:
        return []
    try:
        return list(segs)
    except Exception:
        return []


def box_of(seg):
    box = as_floats(get(seg, "box_xyxy"))
    if box and len(box) == 4:
        return box
    return None


def world_of_mask(seg, frame):
    pts = cloud_points(seg, "front", frame)
    if len(pts) < 8:
        return None, len(pts)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return (0.5 * (quantile(xs, 0.1) + quantile(xs, 0.9)), 0.5 * (quantile(ys, 0.1) + quantile(ys, 0.9)),
            quantile(zs, 0.5)), len(pts)


def calibrate_from_targets(blobs, frame, scale):
    """Pixel centroid of each detected target <-> its 3D centre (point-prompted SAM mask + depth)."""
    src = []
    dst = []
    zs = []
    for b in blobs:
        u = b["u"]
        v = b["v"]
        best = None
        iu = int(round(u))
        iv = int(round(v))
        for pts in ([[iu, iv]], [[iv, iu]]):
            try:
                ss = segment_points("front", pts)
            except Exception as exc:
                log("segment_points error", short(exc, 150))
                continue
            for seg in seg_list(ss)[:3]:
                box = box_of(seg)
                if box is None:
                    continue
                bw = box[2] - box[0]
                bh = box[3] - box[1]
                if not (box[0] - 2 <= u <= box[2] + 2 and box[1] - 2 <= v <= box[3] + 2):
                    continue
                if bw > 3.0 * b["w"] + 8 * scale or bh > 3.0 * b["h"] + 8 * scale:
                    continue
                c, npts = world_of_mask(seg, frame)
                if c is not None:
                    best = c
                    break
            if best is not None:
                break
        if best is not None:
            src.append((u, v))
            dst.append((best[0], best[1]))
            zs.append(best[2])
    log("calibration correspondences (point prompts)", len(src), "of", len(blobs))
    if len(src) < 4:
        # text prompts: match mask boxes to blob centroids
        for prompt in ("purple target", "target", "bullseye", "purple circle"):
            try:
                ss = segment_text("front", prompt)
            except Exception as exc:
                log("segment_text error", prompt, short(exc, 120))
                continue
            for seg in seg_list(ss)[:12]:
                box = box_of(seg)
                if box is None:
                    continue
                cu = 0.5 * (box[0] + box[2])
                cv = 0.5 * (box[1] + box[3])
                for b in blobs:
                    if abs(b["u"] - cu) < 6 * scale and abs(b["v"] - cv) < 6 * scale:
                        if any(abs(s[0] - b["u"]) < 1 and abs(s[1] - b["v"]) < 1 for s in src):
                            continue
                        c, npts = world_of_mask(seg, frame)
                        if c is not None:
                            src.append((b["u"], b["v"]))
                            dst.append((c[0], c[1]))
                            zs.append(c[2])
                        break
            if len(src) >= len(blobs):
                break
        log("calibration correspondences (after text prompts)", len(src))
    H = None
    if len(src) >= 4:
        H = fit_homography(src, dst)
        if H is not None:
            res = map_residuals(H, src, dst)
            log("homography residuals", [round(r, 4) for r in res])
            # drop one gross outlier and refit
            if len(src) >= 6 and max(res) > 0.02:
                k = res.index(max(res))
                src2 = src[:k] + src[k + 1:]
                dst2 = dst[:k] + dst[k + 1:]
                H2 = fit_homography(src2, dst2)
                if H2 is not None and max(map_residuals(H2, src2, dst2)) < max(res):
                    H = H2
                    src = src2
                    dst = dst2
                    log("homography refit without outlier", k)
    if H is None and len(src) >= 3:
        H = fit_affine(src, dst)
        log("using affine pixel->table map")
    return H, src, dst, zs


# ----------------------------------------------------------------------------- main (v01)

def main():
    ctx = get_task_context()
    language = str(get(ctx, "language") or "")
    report["language"] = language
    color, ordinal = parse_language(language)
    log("language:", language, "| color", color, "ordinal", ordinal)
    if ordinal is None:
        ordinal = 1

    state = get_robot_state()
    base_frame = get(state, "base_frame")
    cur, cur_g = frame_robot(state)
    if cur is None:
        raise ValueError("cannot read current end-effector pose")
    cur_pos, cur_q, cur_yaw, ee_frame = cur
    frame = ee_frame if ee_frame is not None else base_frame
    if cur_q is None:
        raise ValueError("current pose has no quaternion")
    log("current ee", [round(v, 3) for v in cur_pos], "q", [round(v, 3) for v in cur_q],
        "frame", frame, "gripper", cur_g, "base_frame", base_frame)
    try:
        log("controller metadata", short(cam_robomme.get_controller_metadata(), 500))
    except Exception as exc:
        log("controller metadata error", short(exc, 100))
    try:
        log("task metadata", short(cam_robomme.get_task_metadata(), 500))
    except Exception as exc:
        log("task metadata error", short(exc, 100))

    video = None
    try:
        video = cam_robomme.get_conditioning_video()
    except Exception as exc:
        log("get_conditioning_video error", short(exc, 300))
        try:
            video = cam_robomme.get_conditioning_video("front")
        except Exception as exc2:
            log("get_conditioning_video('front') error", short(exc2, 300))
    log("video repr", short(video, 300))
    frames = video_frames(video) if video is not None else []
    log("video frames", len(frames))
    if frames:
        log("frame0 repr", short(frames[0], 400))

    # ---------------- robot trajectory of the video
    samples = []
    for idx in range(len(frames)):
        pose, g = frame_pose_gripper(frames[idx])
        if pose is None:
            continue
        samples.append({"pos": pose[0], "yaw": pose[2], "g": g, "index": idx, "t": idx})
    log("frames with robot pose", len(samples))
    # time base: convert frame indices to native control steps if the video is subsampled
    factor = 1
    if len(samples) > 20:
        steps = [dist3(samples[k]["pos"], samples[k - 1]["pos"]) for k in range(1, len(samples))]
        moving = [d for d in steps if d > 1e-4]
        if len(moving) > 10:
            q90 = quantile(moving, 0.9)
            ratio = q90 / 0.012
            if ratio > 1.6:
                factor = int(round(ratio))
            log("per-frame motion q90", round(q90, 4), "time factor", factor)
    for s in samples:
        s["t"] = s["index"] * factor
    report["time_factor"] = factor

    offset = (0.0, 0.0, 0.0)
    yaw_ref = None
    if samples:
        first = samples[0]["pos"]
        last = samples[-1]["pos"]
        d_first = dist3(cur_pos, first)
        d_last = dist3(cur_pos, last)
        ref = samples[-1] if d_last <= d_first else samples[0]
        offset = tuple(cur_pos[k] - ref["pos"][k] for k in range(3))
        yaw_ref = ref["yaw"]
        if dist3(offset, (0.0, 0.0, 0.0)) < 0.01:
            offset = (0.0, 0.0, 0.0)
        log("video/current alignment d_first", round(d_first, 4), "d_last", round(d_last, 4),
            "offset", [round(v, 4) for v in offset], "yaw_ref", yaw_ref)
    trans = transports(samples) if len(samples) >= 10 else []
    for x in trans:
        x["grasp"] = [x["grasp"][k] + offset[k] for k in range(3)]
        x["release"] = [x["release"][k] + offset[k] for k in range(3)]
    log("transports", [([round(v, 3) for v in x["grasp"][:2]], [round(v, 3) for v in x["release"][:2]],
                        x["t_grasp"], x["t_release"]) for x in trans])
    report["n_transports"] = len(trans)

    # ---------------- current scene: targets and calibration
    cur_rgb = None
    try:
        obs = get_observation()
        cur_rgb = frame_rgb(obs)
    except Exception as exc:
        log("get_observation error", short(exc, 150))
    if cur_rgb is None and frames:
        cur_rgb = frame_rgb(frames[-1])
    cur_rows = rgb_rows(cur_rgb) if cur_rgb is not None else None
    if cur_rows is None:
        raise ValueError("no current front image")
    W, Himg = image_size(cur_rows)
    scale = W / 256.0
    roi = (0, 0, W, int(0.8 * Himg))
    cur_blobs = detect_targets(cur_rows, scale, roi)
    det_k = 1.0
    if len(cur_blobs) < 3:
        for kk in (0.75, 0.5):
            alt = detect_targets(cur_rows, scale, roi, k=kk)
            log("relaxed colour margins", kk, "->", len(alt), "targets")
            if len(alt) > len(cur_blobs):
                cur_blobs = alt
                det_k = kk
            if len(cur_blobs) >= 3:
                break
    log("image", W, Himg, "current target blobs", [(round(b["u"], 1), round(b["v"], 1), b["n"]) for b in cur_blobs])
    report["n_targets_seen"] = len(cur_blobs)
    Hmap, csrc, cdst, czs = calibrate_from_targets(cur_blobs, frame, scale)
    table_z = median(czs) if czs else None
    report["calibrated"] = Hmap is not None

    cube_cands = find_cube_candidates(color, frame)

    # ---------------- swap tracking over the video
    places_final = None
    goal_xy = None
    goal_src = None
    drops = []
    if Hmap is not None and frames:
        n = len(frames)
        stride = max(2, int(math.ceil(n / 1400.0)))
        if factor > 1:
            stride = max(1, int(round(stride / float(factor))))
        obs_list = []
        allpts = []
        ok_frames = 0
        obs_all = {}
        dense = n <= 3200
        for idx in range(n):
            if not dense and idx % stride and idx != n - 1:
                continue
            rows = rgb_rows(frame_rgb(frames[idx]))
            if rows is None:
                continue
            ok_frames += 1
            bl = detect_targets(rows, scale, roi, k=det_k)
            pts = [apply_map(Hmap, b["u"], b["v"]) for b in bl]
            obs_all[idx] = (idx * factor, pts)
            if idx % stride:
                continue
            obs_list.append((idx * factor, pts))
            for p, b in zip(pts, bl):
                allpts.append((p[0], p[1], idx * factor, b["n"]))
        log("tracked frames", ok_frames, "stride", stride)
        rest = cluster_rest_positions(allpts, len(obs_list))
        restxy = [(r[0], r[1]) for r in rest]
        # the scene now is at rest: snap clusters to the current detections
        cur_world = [apply_map(Hmap, b["u"], b["v"]) for b in cur_blobs]
        for k in range(len(restxy)):
            best = None
            for p in cur_world:
                if dist(p, restxy[k]) < 0.03 and (best is None or dist(p, restxy[k]) < dist(best, restxy[k])):
                    best = p
            if best is not None:
                restxy[k] = best
        for p in cur_world:
            if all(dist(p, r) >= 0.03 for r in restxy):
                restxy.append(p)
        log("rest positions", [(round(r[0], 3), round(r[1], 3)) for r in restxy])
        report["rest"] = [[round(r[0], 4), round(r[1], 4)] for r in restxy]
        # several tolerance settings vote on the answer (the inference is cheap next to detection)
        grid = []
        for mt in (0.015, 0.012, 0.02):
            for rt in (0.02, 0.015, 0.025):
                for rl in (2.0, 1.5, 3.0):
                    grid.append((mt, rt, rl))
        runs = []
        obs_lists = [obs_list] + [[obs_all[i] for i in sorted(obs_all) if i % stride == off] for off in range(1, stride)]
        for (mt, rt, rl, ol) in [(a[0], a[1], a[2], ol) for ol in obs_lists for a in grid]:
            obs_list = ol
            if len(obs_list) < 10 or len(restxy) < 2:
                break
            try:
                sw = infer_swaps(ol, restxy, rest_tol=rt, mid_tol=mt, rate_lo=rl)
            except Exception as exc:
                log("infer_swaps error", short(exc, 200))
                continue
            runs.append(sw)
        swaps = runs[0] if runs else []
        log("swaps (default settings)", [(sw["i"], sw["j"], sw["t0"], sw["t1"], sw["frames"], int(sw["sweep"]))
                                        for sw in swaps])
        report["n_swaps"] = len(swaps)

        drops = cube_drops(trans, restxy, cube_cands, color, frames, Hmap)
        log("drops (rest index, t)", [(d["k"], d["t"]) for d in drops])
        report["drops"] = [(d["k"], d["t"]) for d in drops]
        if drops:
            if ordinal == -1 or ordinal > len(drops):
                d = drops[-1]
                log("ordinal", ordinal, "beyond", len(drops), "drops; using last")
            else:
                d = drops[ordinal - 1]
            votes = {}
            default_q = None
            for sw in runs:
                ident = list(range(len(restxy)))
                who = None
                for x in sw:
                    if who is None and x["t1"] >= d["t"]:
                        who = ident[d["k"]]
                    i = x["i"]
                    j = x["j"]
                    ident[i], ident[j] = ident[j], ident[i]
                if who is None:
                    who = ident[d["k"]]
                q = ident.index(who)
                if default_q is None:
                    default_q = q
                votes[q] = votes.get(q, 0) + 1
            if not votes:
                default_q = d["k"]
                votes[d["k"]] = 1
            q = max(votes, key=lambda key: (votes[key], 1 if key == default_q else 0))
            log("answer votes (rest index: count)", votes)
            report["votes"] = {str(key): votes[key] for key in votes}
            goal_xy = restxy[q]
            goal_src = "tracked"
            log("goal: drop", ordinal, "at rest", d["k"], "now at rest", q, [round(v, 3) for v in goal_xy])
            # prefer the measured 3D centre of that target
            for s, w in zip(csrc, cdst):
                if dist(apply_map(Hmap, s[0], s[1]), goal_xy) < 0.02:
                    goal_xy = w
                    break
    if goal_xy is None:
        # fallback: where the cube was released on its k-th drop (ignores target swaps)
        dl = [x for x in trans]
        if len(dl) >= 2:
            cand = dl[:-1]
            pick = cand[ordinal - 1] if 0 < ordinal <= len(cand) else cand[-1]
            goal_xy = (pick["release"][0], pick["release"][1])
            goal_src = "release-position fallback"
        elif cdst:
            goal_xy = cdst[0]
            goal_src = "first target fallback"
    if goal_xy is None:
        raise ValueError("no goal")
    report["goal_xy"] = [round(goal_xy[0], 4), round(goal_xy[1], 4)]
    report["goal_src"] = goal_src

    # ---------------- the cube now
    chain = report.get("chain")
    cube_xy = None
    cube_top = None
    cube_yaw_seen = None
    origin = report.get("cube_origin")
    best = None
    if cube_cands:
        if origin is not None:
            best = min(cube_cands, key=lambda c: dist(c["center"], origin))
            if dist(best["center"], origin) > 0.08:
                best = None
        if best is None and origin is None:
            best = max(cube_cands, key=lambda c: (c["score"] or 0.0))
    moved = False
    if origin is not None:
        cube_xy = (origin[0], origin[1])
        if best is not None and dist(best["center"], origin) > 0.025:
            cube_xy = (best["center"][0], best["center"][1])
            moved = True
        log("cube origin from the video", [round(v, 3) for v in origin], "moved", moved)
    elif best is not None:
        cube_xy = (best["center"][0], best["center"][1])
    if best is not None:
        cube_top = best["center"][2]
        cube_yaw_seen = best["yaw"]
        log("cube perceived", [round(v, 3) for v in best["center"]])
    if cube_xy is None:
        raise ValueError("cube not located")

    grasp_zs = [x["grasp"][2] for x in trans]
    grasp_z = median(grasp_zs) if grasp_zs else None
    if grasp_z is None:
        if cube_top is not None:
            tz = table_z if table_z is not None else cube_top - 0.04
            grasp_z = tz + 0.5 * (cube_top - tz)
        else:
            raise ValueError("no grasp height")
    rel_zs = [d["z"] for d in drops] if drops else []
    place_z = median(rel_zs) if rel_zs else grasp_z
    place_z = max(place_z, grasp_z - 0.004) + 0.006

    grasp_q = tuple(cur_q)
    ref_yaw = yaw_ref if yaw_ref is not None else cur_yaw
    dyaw = None
    cy = report.get("cube_rest_yaw")
    if cy is not None and ref_yaw is not None and not moved:
        dyaw = wrap_quarter(cy - ref_yaw)
        log("grasp yaw from the video put-back", round(cy, 3))
    elif cube_yaw_seen is not None and ref_yaw is not None:
        dyaw = wrap_quarter(cube_yaw_seen - ref_yaw)
        log("grasp yaw from perception", round(cube_yaw_seen, 3))
    if dyaw is not None:
        grasp_q = qnorm(qmul(qz(dyaw), cur_q))
        report["grasp_dyaw"] = round(dyaw, 3)
    report["cube_xy"] = [round(cube_xy[0], 4), round(cube_xy[1], 4)]
    report["grasp_z"] = round(grasp_z, 4)
    report["place_z"] = round(place_z, 4)
    hover = grasp_z + 0.13
    log("plan: cube", report["cube_xy"], "grasp_z", report["grasp_z"], "goal", report["goal_xy"],
        "place_z", report["place_z"])

    # ---------------- pick
    open_gripper()
    move((cube_xy[0], cube_xy[1], hover), grasp_q, frame, tol=0.02, steps=250, label="above-cube")
    move((cube_xy[0], cube_xy[1], grasp_z + 0.05), grasp_q, frame, tol=0.015, steps=100, label="pre-grasp")
    move((cube_xy[0], cube_xy[1], grasp_z), grasp_q, frame, tol=0.008, steps=100, label="grasp")
    close_gripper()
    after_pose, after_g = current_pose()
    log("gripper after close", after_g, "open reading", cur_g)
    move((cube_xy[0], cube_xy[1], hover), grasp_q, frame, tol=0.02, steps=150, label="lift")

    # ---------------- place
    gx, gy = goal_xy[0], goal_xy[1]
    move((gx, gy, hover), grasp_q, frame, tol=0.015, steps=250, label="above-goal")
    move((gx, gy, place_z + 0.04), grasp_q, frame, tol=0.01, steps=100, label="pre-place")
    move((gx, gy, place_z), grasp_q, frame, tol=0.008, steps=100, label="place")
    open_gripper()
    move((gx, gy, place_z + 0.08), grasp_q, frame, tol=0.03, steps=80, label="retreat")
    report["done"] = True


def dist3(a, b):
    return math.sqrt(sum((a[k] - b[k]) ** 2 for k in range(3)))


def cube_drops(trans, restxy, cube_cands, color, frames, Hmap):
    """Follow the named cube through the video's transports; return its drops on targets in order."""
    if not trans:
        return []
    # chains: a transport continues a chain when it grasps where the previous one released
    chains = []
    for x in trans:
        placed = False
        for ch in chains:
            if dist(ch[-1]["release"], x["grasp"]) < 0.04:
                ch.append(x)
                placed = True
                break
        if not placed:
            chains.append([x])
    # one cube may have several chains only if something else moved it; merge chains by origin
    log("chains", [([round(v, 3) for v in ch[0]["grasp"][:2]], len(ch)) for ch in chains])
    chosen = None
    if cube_cands:
        best = None
        for ch in chains:
            o = ch[0]["grasp"]
            for c in cube_cands:
                d = dist(o, c["center"])
                if d < 0.06 and (best is None or d < best[0]):
                    best = (d, ch)
        if best is not None:
            chosen = best[1]
            log("chain chosen by perceived cube, origin distance", round(best[0], 3))
    if chosen is None and frames and Hmap is not None and color:
        chosen = chain_by_pixel_color(chains, color, frames, Hmap)
    if chosen is None:
        chosen = max(chains, key=lambda ch: len(ch))
        log("chain chosen by length (no colour evidence)")
    report["cube_origin"] = (chosen[0]["grasp"][0], chosen[0]["grasp"][1])
    last = chosen[-1]
    if dist(last["release"], chosen[0]["grasp"]) < 0.04:
        # put back where it started: the release pose is where it rests now
        report["cube_origin"] = (last["release"][0], last["release"][1])
        report["cube_rest_yaw"] = last["release_yaw"]
    else:
        report["cube_rest_yaw"] = chosen[0]["grasp_yaw"]
    out = []
    for x in chosen:
        r = x["release"]
        k = min(range(len(restxy)), key=lambda q: dist(restxy[q], r))
        if dist(restxy[k], r) < 0.04 and dist(r, chosen[0]["grasp"]) > 0.03:
            out.append({"k": k, "t": x["t_release"], "z": r[2], "d": dist(restxy[k], r)})
    return out


def invert_map_point(Hmap, x, y, W):
    """Pixel of a table point by search (the map is monotone; a coarse-to-fine grid is enough)."""
    best = None
    step = W / 16.0
    cu = W / 2.0
    cv = W / 2.0
    for _ in range(6):
        for a in range(-8, 9):
            for b in range(-8, 9):
                u = cu + a * step
                v = cv + b * step
                p = apply_map(Hmap, u, v)
                d = dist(p, (x, y))
                if best is None or d < best[0]:
                    best = (d, u, v)
        cu = best[1]
        cv = best[2]
        step /= 4.0
    return best[1], best[2]


def chain_by_pixel_color(chains, color, frames, Hmap):
    test = color_test(color)
    rows = rgb_rows(frame_rgb(frames[0]))
    if rows is None:
        return None
    W, Hh = image_size(rows)
    best = None
    for ch in chains:
        o = ch[0]["grasp"]
        u, v = invert_map_point(Hmap, o[0], o[1], W)
        cnt = 0
        r = int(8 * W / 256)
        for vv in range(int(v) - 2 * r, int(v) + r):
            if vv < 0 or vv >= Hh:
                continue
            for uu in range(int(u) - r, int(u) + r):
                if 0 <= uu < W:
                    px = rows[vv][uu]
                    if test(px[0], px[1], px[2]):
                        cnt += 1
        log("chain origin", [round(o[0], 3), round(o[1], 3)], "pixel", (round(u), round(v)), color, "pixels", cnt)
        if cnt > 3 and (best is None or cnt > best[0]):
            best = (cnt, ch)
    return best[1] if best else None


try:
    main()
except Exception as exc:
    report["error"] = short(exc, 400)
    print("program error:", short(exc, 400))

result = report
