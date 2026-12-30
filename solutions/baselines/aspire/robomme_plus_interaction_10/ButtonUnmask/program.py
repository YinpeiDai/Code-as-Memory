import math

# ButtonUnmask (RoboMME-Plus) v07: drop small off-hue fragments touching a bigger cube blob. v06: reveal waves arrive ~44 ticks apart and there can be a third
# (seen at tick ~100); keep watching until no plausible new cube for 50 ticks. v05: wider button-base exclusion (5 cm). v04: members of an 'all containers hiding X cubes' group are set down
# beside their cube (keeping it unmasked) instead of back over it.
# v03 (fast stepped moves, table-hue band, artifact filters); v02: press the button immediately (there is a press deadline) while
# observing every tick; track cube instances per colour.
# The conditioning video is empty here; the coloured cubes are
# revealed live during the first ticks of execution and are then covered by white containers.
# So: hold the arm still and watch the front camera tick by tick from step 0, remember where
# each coloured cube was (3D, from public depth + calibration), then press the button and pick
# the containers covering the named cubes, in the instructed order.

CAM = "front"
REPORT = {"log": []}


def log(*parts):
    text = " ".join(str(part) for part in parts)
    print(text)
    if len(REPORT["log"]) < 300:
        REPORT["log"].append(text[:400])


def median(values):
    ordered = sorted(values)
    if len(ordered) == 0:
        return None
    return ordered[len(ordered) // 2]


def quantile(values, fraction):
    ordered = sorted(values)
    if len(ordered) == 0:
        return None
    return ordered[int((len(ordered) - 1) * fraction)]


# ----------------------------------------------------------------------------- quaternions

def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def qnorm(q):
    n = math.sqrt(sum(value * value for value in q))
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    return tuple(value / n for value in q)


def qz(angle):
    return (math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0))


def rot_of(q):
    w, x, y, z = q
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )


def wrap_pi(angle):
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle


# ----------------------------------------------------------------------------- robot state

STATE0 = get_robot_state()
BASE = STATE0.base_frame
START_JOINTS = [float(value) for value in STATE0.joint_positions["primary"]]
EE0 = STATE0.end_effector_poses["primary"]
Q0 = qnorm(tuple(float(value) for value in EE0.quaternion_wxyz))
R0 = rot_of(Q0)
if R0[2][2] > -0.9:
    Q0 = qnorm(qmul(qz(math.atan2(R0[1][0], R0[0][0])), (0.0, 1.0, 0.0, 0.0)))
    R0 = rot_of(Q0)
YAW0 = math.atan2(R0[1][0], R0[0][0])
log("start ee", [round(float(v), 3) for v in EE0.position], "q0", [round(v, 3) for v in Q0], "frame", BASE)

STEPS = {"total": 0}


def note_steps(res):
    try:
        STEPS["total"] += int(res.steps_executed)
    except Exception:
        pass


def grip_quat(yaw_deg):
    if yaw_deg is None:
        return Q0
    base_angle = math.radians(yaw_deg)
    best = None
    for k in range(-4, 5):
        cand = base_angle + k * math.pi / 2.0
        delta = wrap_pi(cand - YAW0)
        if best is None or abs(delta) < abs(best):
            best = delta
    return qnorm(qmul(qz(best), Q0))


def move(pos, quat, tol=0.01, steps=200, retry=True, label=""):
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), tuple(float(v) for v in quat), BASE)
    ok = False
    why = ""
    try:
        res = move_to_pose(target, tolerance=tol, max_steps=steps)
        note_steps(res)
        ok = bool(res.ok)
        if not ok:
            try:
                why = str(res.status) + " " + str(res.error)
            except Exception:
                why = ""
            log("move", label, "not ok:", why[:240])
    except Exception as exc:
        why = str(exc)
        log("move", label, "exception", why[:240])
    if not ok and retry and "ended" not in why.lower() and "terminated" not in why.lower():
        retry_steps = steps
        if "exceed" in why.lower():
            retry_steps = steps * 2
        try:
            res = move_to_pose(target, tolerance=tol * 2.0, max_steps=retry_steps)
            note_steps(res)
            ok = bool(res.ok)
            log("move retry", label, ok)
        except Exception as exc:
            log("move retry", label, "exception", str(exc)[:200])
    log("move", label, [round(float(v), 3) for v in pos], "ok", ok, "steps", STEPS["total"])
    return ok


GRIP = {"cmd": 1.0}


def do_open():
    GRIP["cmd"] = 1.0
    try:
        note_steps(open_gripper())
    except Exception as exc:
        log("open exception", str(exc)[:200])


def do_close():
    GRIP["cmd"] = 0.0
    try:
        note_steps(close_gripper())
    except Exception as exc:
        log("close exception", str(exc)[:200])


# ----------------------------------------------------------------------------- camera access

def cam_of(obs, name=None):
    if name is None:
        name = CAM
    cams = obs.cameras
    try:
        return cams[name]
    except Exception:
        pass
    for key in list(cams.keys()):
        if name in str(key):
            return cams[key]
    return None


def to_rows(arr):
    try:
        return arr.tolist()
    except Exception:
        return arr


def cam_rgb(cam):
    try:
        return to_rows(cam.rgb)
    except Exception:
        pass
    try:
        return to_rows(cam.image)
    except Exception:
        return None


def cam_depth(cam):
    try:
        return to_rows(cam.depth)
    except Exception:
        pass
    try:
        return to_rows(cam.depth_m)
    except Exception:
        return None


def cam_model(cam):
    k = to_rows(cam.intrinsics)
    pose = cam.camera_pose
    pos = [float(v) for v in pose.position]
    quat = qnorm(tuple(float(v) for v in pose.quaternion_wxyz))
    return {"fx": float(k[0][0]), "fy": float(k[1][1]), "cx": float(k[0][2]), "cy": float(k[1][2]),
            "R": rot_of(quat), "t": pos, "frame": str(pose.frame)}


def pix_to_world(model, u, v, z):
    # OpenCV pinhole, depth is z-depth in metres (verified against the button location)
    xc = (u - model["cx"]) / model["fx"] * z
    yc = (v - model["cy"]) / model["fy"] * z
    R = model["R"]
    t = model["t"]
    return (
        R[0][0] * xc + R[0][1] * yc + R[0][2] * z + t[0],
        R[1][0] * xc + R[1][1] * yc + R[1][2] * z + t[1],
        R[2][0] * xc + R[2][1] * yc + R[2][2] * z + t[2],
    )


def pixel_scale(rows):
    peak = 0.0
    h = len(rows)
    w = len(rows[0])
    for v in range(0, h, max(1, h // 16)):
        for u in range(0, w, max(1, w // 16)):
            p = rows[v][u]
            value = max(float(p[0]), float(p[1]), float(p[2]))
            if value > peak:
                peak = value
    if peak <= 1.5:
        return 255.0
    return 1.0


def hsv(r, g, b):
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx <= 0:
        return 0.0, 0.0, 0.0
    d = mx - mn
    s = d / mx
    if d <= 1e-6:
        return 0.0, s, mx
    if mx == r:
        h = 60.0 * (((g - b) / d) % 6.0)
    elif mx == g:
        h = 60.0 * ((b - r) / d + 2.0)
    else:
        h = 60.0 * ((r - g) / d + 4.0)
    return h, s, mx


def hue_dist(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def hue_name(h):
    if h >= 345 or h < 13:
        return "red"
    if h < 48:
        return "orange"
    if h < 75:
        return "yellow"
    if h < 160:
        return "green"
    if h < 195:
        return "cyan"
    if h < 255:
        return "blue"
    if h < 300:
        return "purple"
    return "pink"


SYNONYMS = {"violet": "purple", "magenta": "pink", "teal": "cyan", "lime": "green", "gold": "yellow", "crimson": "red", "navy": "blue"}


COLOURS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink")

# ----------------------------------------------------------------------------- task parsing


def colour_in(fragment):
    words = fragment.replace(",", " ").replace(".", " ").replace(";", " ").split()
    for word in words:
        w = SYNONYMS.get(word, word)
        if w in COLOURS:
            return w
    return None


def parse_targets(text):
    # ordered list of {"colour", "all"}; "all containers hiding green cubes" -> all=True
    low = text.lower()
    marker = "hiding"
    pieces = low.split(marker)
    targets = []
    for k in range(1, len(pieces)):
        after = pieces[k]
        before = pieces[k - 1]
        cut = len(before)
        for sep in (",", " then ", " followed by "):
            pos = before.rfind(sep)
            if pos >= 0 and len(before) - pos < cut:
                cut = len(before) - pos
        lead = before[len(before) - cut:]
        stop = len(after)
        for sep in (",", " then ", " followed", " and "):
            pos = after.find(sep)
            if pos >= 0 and pos < stop:
                stop = pos
        colour = colour_in(after[:stop])
        if colour is None:
            colour = colour_in(after)
        if colour is None:
            continue
        lead_words = lead.replace(",", " ").split()
        every = ("all" in lead_words) or ("every" in lead_words) or ("each" in lead_words) or ("cubes" in after[:stop].split())
        targets.append({"colour": colour, "all": every})
    return targets


LANG = str(get_task_context().language)
TARGETS = parse_targets(LANG)
TARGET_COLOURS = [t["colour"] for t in TARGETS]
NEED_BUTTON = "button" in LANG.lower()
REPORT["language"] = LANG
REPORT["targets"] = TARGETS
log("language:", LANG, "targets:", TARGETS)
try:
    log("task meta:", str(cam_robomme.get_task_metadata())[:300])
except Exception as exc:
    log("task metadata failed", str(exc)[:120])



# ----------------------------------------------------------------------------- perception helpers

def seg_list(segset):
    try:
        if not segset.ok:
            return []
    except Exception:
        pass
    try:
        return list(segset.segmentations)
    except Exception:
        return []


def cand_score(cand):
    try:
        return float(cand.score)
    except Exception:
        return 0.0


def cand_box(cand):
    try:
        box = cand.box_xyxy
        return [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
    except Exception:
        return None


def cloud_pts(cloud):
    try:
        raw = cloud.points
    except Exception:
        return []
    try:
        raw = raw.tolist()
    except Exception:
        pass
    pts = []
    try:
        for p in raw:
            pts.append((float(p[0]), float(p[1]), float(p[2])))
    except Exception:
        pass
    return pts


def cloud_of(cand):
    try:
        pts = cloud_pts(mask_to_point_cloud(cand, CAM, target_frame=BASE))
        if len(pts) > 0:
            return pts
    except Exception as exc:
        log("mask_to_point_cloud(cand) failed", str(exc)[:160])
    try:
        pts = cloud_pts(mask_to_point_cloud(cand.mask, CAM, target_frame=BASE))
        if len(pts) > 0:
            return pts
    except Exception as exc:
        log("mask_to_point_cloud(mask) failed", str(exc)[:160])
    return []


def min_rect_angle(xy):
    if len(xy) < 5:
        return None
    mx = sum(p[0] for p in xy) / len(xy)
    my = sum(p[1] for p in xy) / len(xy)
    centred = [(p[0] - mx, p[1] - my) for p in xy]

    def area(deg):
        t = math.radians(deg)
        c = math.cos(t)
        s = math.sin(t)
        us = [x * c + y * s for (x, y) in centred]
        vs = [-x * s + y * c for (x, y) in centred]
        return (max(us) - min(us)) * (max(vs) - min(vs))

    best_deg = 0.0
    best_area = None
    for step_index in range(45):
        deg = step_index * 2.0
        value = area(deg)
        if best_area is None or value < best_area:
            best_area = value
            best_deg = deg
    lo = best_deg - 2.0
    for step_index in range(17):
        deg = lo + step_index * 0.25
        value = area(deg)
        if value < best_area:
            best_area = value
            best_deg = deg
    while best_deg < 0:
        best_deg += 90.0
    while best_deg >= 90.0:
        best_deg -= 90.0
    return best_deg


def geom(pts, top_band=0.008, top_q=0.95):
    if len(pts) < 10:
        return None
    zs = [p[2] for p in pts]
    top = quantile(zs, top_q)
    tops = [p for p in pts if p[2] > top - top_band]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(tops) >= 8:
        cx = sum(p[0] for p in tops) / len(tops)
        cy = sum(p[1] for p in tops) / len(tops)
        yaw = min_rect_angle([(p[0], p[1]) for p in tops])
    else:
        cx = median(xs)
        cy = median(ys)
        yaw = None
    return {
        "cx": cx, "cy": cy, "top": top, "yaw": yaw, "n": len(pts), "ntop": len(tops),
        "ext_x": quantile(xs, 0.95) - quantile(xs, 0.05),
        "ext_y": quantile(ys, 0.95) - quantile(ys, 0.05),
        "low": quantile(zs, 0.05),
    }


def compact(g, limit=0.10):
    return g is not None and g["n"] >= 15 and g["ext_x"] < limit and g["ext_y"] < limit


def gsum(g):
    if g is None:
        return None
    return {k: (round(v, 4) if v is not None and k != "n" and k != "ntop" else v) for k, v in g.items()}


def text_candidates(prompts, limit=12):
    out = []
    for prompt in prompts:
        try:
            found = segment_text(CAM, prompt)
        except Exception as exc:
            log("segment_text failed", prompt, str(exc)[:120])
            continue
        cands = seg_list(found)
        for cand in cands[:limit]:
            g = geom(cloud_of(cand))
            if g is None:
                continue
            out.append({"prompt": prompt, "score": cand_score(cand), "box": cand_box(cand), "g": g})
        if len(out) > 0:
            break
    return out


CONTAINER_PROMPTS = ("white box", "white container", "white cube", "box", "container")


def container_candidates(min_top=None):
    out = []
    for item in text_candidates(CONTAINER_PROMPTS):
        g = item["g"]
        if not compact(g, 0.09):
            continue
        if min_top is not None and g["top"] < min_top:
            continue
        duplicate = False
        for other in out:
            if math.hypot(other["g"]["cx"] - g["cx"], other["g"]["cy"] - g["cy"]) < 0.025:
                duplicate = True
        if not duplicate:
            out.append(item)
    return out


def container_at_pixel(u, v, min_top=None):
    best = None
    try:
        cands = seg_list(segment_points(CAM, [[float(u), float(v)]]))
    except Exception as exc:
        log("segment_points failed", str(exc)[:160])
        cands = []
    for cand in cands[:5]:
        g = geom(cloud_of(cand))
        if not compact(g, 0.09):
            continue
        if min_top is not None and g["top"] < min_top:
            continue
        if best is None or g["n"] > best["n"]:
            best = g
    return best


# ----------------------------------------------------------------------------- button

def locate_button(max_top=None):
    prompts = ("button", "push button", "gray button", "round button", "white button")
    best = None
    best_key = None
    for prompt in prompts:
        for item in text_candidates((prompt,)):
            g = item["g"]
            if not compact(g, 0.12):
                continue
            if max_top is not None and g["top"] > max_top:
                continue
            key = item["score"]
            if best_key is None or key > best_key:
                best_key = key
                best = item
        if best is not None:
            break
    if best is None:
        return None
    log("button", best["prompt"], round(best["score"], 3), gsum(best["g"]))
    return best["g"]




# ----------------------------------------------------------------------------- containers

def grasp_container(g, label):
    quat = grip_quat(g["yaw"])
    top = g["top"]
    do_open()
    fast_move((g["cx"], g["cy"], top + 0.07), quat, label=label + "-above")
    fast_move((g["cx"], g["cy"], top - 0.012), quat, label=label + "-descend", speed=0.008)
    do_close()
    fast_move((g["cx"], g["cy"], top + 0.13), quat, label=label + "-lift", speed=0.01, tol=0.01)


def place_back(g, label):
    quat = grip_quat(g["yaw"])
    top = g["top"]
    fast_move((g["cx"], g["cy"], top - 0.006), quat, label=label + "-putback", speed=0.01, tol=0.006)
    do_open()
    fast_move((g["cx"], g["cy"], top + 0.08), quat, label=label + "-retreat", tol=0.01)


# ----------------------------------------------------------------------------- live observer

STRIDE = 2
MIN_BLOB = 8
WATCH_CAMS = ("front", "wrist")


def ref_from(rows):
    scale = pixel_scale(rows)
    ref = []
    for v in range(0, len(rows), STRIDE):
        row = rows[v]
        out = []
        for u in range(0, len(row), STRIDE):
            p = row[u]
            r = float(p[0]) * scale
            g = float(p[1]) * scale
            b = float(p[2]) * scale
            hh, ss, vv = hsv(r, g, b)
            out.append((r, g, b, hh, ss))
        ref.append(out)
    # hue band of the (saturated) table surface: pixels in this band are never cubes
    hues = []
    for out in ref:
        for q in out:
            if q[4] > 0.3 and max(q[0], q[1], q[2]) > 45:
                hues.append(q[3])
    band = None
    if len(hues) > 200:
        # circular-safe: measure the spread around the median
        mid = median(hues)
        offs = sorted([((h - mid + 180.0) % 360.0) - 180.0 for h in hues])
        lo = offs[int(0.01 * (len(offs) - 1))]
        hi = offs[int(0.99 * (len(offs) - 1))]
        if hi - lo < 40.0:
            band = (mid, lo - 5.0, hi + 5.0)
    return {"grid": ref, "scale": scale, "band": band}


def in_band(h, band):
    if band is None:
        return False
    off = ((h - band[0] + 180.0) % 360.0) - 180.0
    return band[1] <= off <= band[2]


def detect(rows, ref, use_ref=True):
    # changed vs the empty-scene reference, saturated, hue unlike the reference pixel (rejects
    # shadows, the gray arm, white containers, gray occluders) -> connected components per colour
    scale = ref["scale"]
    grid = ref["grid"]
    label = {}
    for gv in range(len(grid)):
        v = gv * STRIDE
        row = rows[v]
        rrow = grid[gv]
        for gu in range(len(rrow)):
            p = row[gu * STRIDE]
            r = float(p[0]) * scale
            g = float(p[1]) * scale
            b = float(p[2]) * scale
            q = rrow[gu]
            if use_ref and abs(r - q[0]) + abs(g - q[1]) + abs(b - q[2]) < 70:
                continue
            hh, ss, vv = hsv(r, g, b)
            if ss < 0.42 or vv < 45:
                continue
            if in_band(hh, ref["band"]):
                continue
            if use_ref and q[4] > 0.3 and hue_dist(hh, q[3]) < 11:
                continue
            if not use_ref and ref["band"] is None:
                continue
            label[(gu, gv)] = (hue_name(hh), hh)
    seen = {}
    blobs = []
    for key in label:
        if key in seen:
            continue
        name = label[key][0]
        stack = [key]
        seen[key] = True
        comp = []
        while len(stack) > 0:
            cur = stack.pop()
            comp.append(cur)
            for du in (-1, 0, 1):
                for dv in (-1, 0, 1):
                    nb = (cur[0] + du, cur[1] + dv)
                    if nb in label and nb not in seen and label[nb][0] == name:
                        seen[nb] = True
                        stack.append(nb)
        if len(comp) < MIN_BLOB:
            continue
        pix = [(c[0] * STRIDE, c[1] * STRIDE) for c in comp]
        blobs.append({"name": name, "n": len(comp), "pix": pix,
                      "u": sum(p[0] for p in pix) / len(pix), "v": sum(p[1] for p in pix) / len(pix),
                      "hue": median([label[c][1] for c in comp])})
    # a shaded face of one cube can split off as a small blob of a neighbouring hue name
    keep = []
    for i in range(len(blobs)):
        b = blobs[i]
        fragment = False
        for j in range(len(blobs)):
            o = blobs[j]
            if j == i or o["name"] == b["name"]:
                continue
            if o["n"] >= 1.5 * b["n"] and math.hypot(o["u"] - b["u"], o["v"] - b["v"]) < 8.0:
                fragment = True
        if not fragment:
            keep.append(b)
    return keep


def locate_3d(depth, model, pix):
    pts = []
    for (u, v) in pix:
        try:
            z = float(depth[v][u])
        except Exception:
            continue
        if z <= 0.05 or z > 5.0:
            continue
        pts.append(pix_to_world(model, u + 0.5, v + 0.5, z))
    if len(pts) < 2:
        return None
    return (median([p[0] for p in pts]), median([p[1] for p in pts]), median([p[2] for p in pts]))


INSTANCES = []  # {"name", "xyz": {cam: xyz}, "max_n": {cam: n}, "u", "v", "first", "last"}
OBS = {"ref": {}, "refpose": {}, "tick": 0, "last_any": None, "last_new": None, "log_every": 10}


def inst_xyz(inst):
    if "wrist" in inst["xyz"]:
        return inst["xyz"]["wrist"]
    for key in inst["xyz"]:
        return inst["xyz"][key]
    return None


def observe(cams=None):
    # cams: which cameras to use this tick (the wrist camera only while the arm is at the
    # pose where its reference was captured)
    if cams is None:
        cams = ("front",)
    if len(cams) == 0:
        return
    t = OBS["tick"]
    try:
        obs = get_observation()
    except Exception as exc:
        log("get_observation failed", str(exc)[:160])
        return
    summary = []
    for name in cams:
        cam = cam_of(obs, name)
        if cam is None:
            continue
        rows = cam_rgb(cam)
        if rows is None:
            continue
        if name not in OBS["ref"]:
            OBS["ref"][name] = ref_from(rows)
            model = cam_model(cam)
            OBS["refpose"][name] = model["t"]
            log("reference", name, "tick", t, "cam pos", [round(v, 3) for v in model["t"]], "f", model["fx"], "frame", model["frame"], "table band", OBS["ref"][name]["band"])
            continue
        model = cam_model(cam)
        rp = OBS["refpose"][name]
        moved = math.sqrt(sum((model["t"][i] - rp[i]) ** 2 for i in range(3)))
        use_ref = moved < 0.002
        if not use_ref and OBS["ref"][name]["band"] is None:
            continue
        blobs = detect(rows, OBS["ref"][name], use_ref)
        if len(blobs) == 0:
            continue
        depth = cam_depth(cam)
        OBS["last_any"] = t
        for blob in blobs:
            summary.append((name, blob["name"], blob["n"]))
            xyz = None
            if depth is not None:
                xyz = locate_3d(depth, model, blob["pix"])
            if xyz is None:
                continue
            if BUTTON is not None and math.hypot(xyz[0] - BUTTON["cx"], xyz[1] - BUTTON["cy"]) < 0.05:
                continue
            match = None
            match_d = None
            for inst in INSTANCES:
                if inst["name"] != blob["name"]:
                    continue
                ref_xyz = inst_xyz(inst)
                d = math.hypot(ref_xyz[0] - xyz[0], ref_xyz[1] - xyz[1])
                if d < 0.035 and (match_d is None or d < match_d):
                    match = inst
                    match_d = d
            if match is None:
                INSTANCES.append({"name": blob["name"], "xyz": {name: xyz}, "max_n": {name: blob["n"]}, "u": None, "v": None, "first": t, "last": t})
                if xyz[2] >= TABLE_Z + 0.02 and blob["n"] >= 10:
                    OBS["last_new"] = t
                if name == "front":
                    INSTANCES[-1]["u"] = blob["u"]
                    INSTANCES[-1]["v"] = blob["v"]
                log("tick", t, name, "new", blob["name"], "n", blob["n"], "px", round(blob["u"], 1), round(blob["v"], 1), "xyz", [round(c, 3) for c in xyz], "hue", round(blob["hue"], 1))
                continue
            match["last"] = t
            best_n = match["max_n"].get(name, 0)
            if blob["n"] > best_n:
                match["max_n"][name] = blob["n"]
                best_n = blob["n"]
            if blob["n"] >= 0.75 * best_n:
                match["xyz"][name] = xyz
                if name == "front":
                    match["u"] = blob["u"]
                    match["v"] = blob["v"]
    if t % OBS["log_every"] == 0:
        log("tick", t, "visible", summary)


# ----------------------------------------------------------------------------- stepped motion

EMBODIMENT = None
try:
    EMBODIMENT = STATE0.embodiment
except Exception:
    EMBODIMENT = None
TICK_MODE = {"mode": "step", "ended": False}


def make_action(joints, grip):
    if EMBODIMENT is not None:
        try:
            return RobotAction({"primary": ArmCommand("joint_position", list(joints), gripper_position=float(grip), embodiment=EMBODIMENT)})
        except Exception:
            pass
    return RobotAction({"primary": ArmCommand("joint_position", list(joints), gripper_position=float(grip))})


def tick(joints, grip, cams):
    # advance one control tick toward `joints`, then observe the scene
    if TICK_MODE["ended"]:
        return False
    if grip is None:
        grip = GRIP["cmd"]
    if TICK_MODE["mode"] == "joints":
        try:
            note_steps(move_to_joints(list(joints), tolerance=0.0001, max_steps=1))
        except Exception as exc:
            log("fallback tick failed", str(exc)[:200])
            return False
    else:
        try:
            res = step(make_action(joints, grip))
            ok = True
            try:
                ok = bool(res.ok)
            except Exception:
                ok = True
            if not ok:
                log("step not ok; switching to joint-servo ticks", str(res.error)[:200])
                TICK_MODE["mode"] = "joints"
                return tick(joints, grip, cams)
            STEPS["total"] += 1
            try:
                if res.terminated or res.truncated:
                    log("step reports terminal at tick", OBS["tick"] + 1)
                    TICK_MODE["ended"] = True
            except Exception:
                pass
        except Exception as exc:
            log("step failed; switching to joint-servo ticks", str(exc)[:200])
            TICK_MODE["mode"] = "joints"
            return tick(joints, grip, cams)
    OBS["tick"] += 1
    observe(cams)
    return not TICK_MODE["ended"]


def current_joints():
    return [float(v) for v in get_robot_state().joint_positions["primary"]]


def ik_for(pos, quat, seed):
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), tuple(float(v) for v in quat), BASE)
    try:
        res = solve_ik(target, seed_joints=list(seed))
        if res.ok:
            return [float(v) for v in res.joint_positions]
        log("ik not ok", str(res.error)[:200])
    except Exception as exc:
        log("ik exception", str(exc)[:200])
    return None


def glide(goal, ticks, grip, cams=("front",)):
    start = current_joints()
    for k in range(1, ticks + 1):
        f = k / float(ticks)
        f = f * f * (3.0 - 2.0 * f)
        target = [start[i] + (goal[i] - start[i]) * f for i in range(len(start))]
        if not tick(target, grip, cams):
            return False
    return True


def hold(ticks, grip, joints, cams=("front",)):
    for k in range(ticks):
        if not tick(joints, grip, cams):
            return False
    return True


def ee_pos():
    return [float(v) for v in get_robot_state().end_effector_poses["primary"].position]


def quat_angle(a, b):
    dot = abs(sum(a[i] * b[i] for i in range(4)))
    if dot > 1.0:
        dot = 1.0
    return 2.0 * math.acos(dot)


def fast_move(pos, quat, label="", speed=0.012, settle=14, tol=0.004, cams=()):
    # IK once, glide in joint space one tick at a time, then hold until the TCP has arrived
    if TICK_MODE["ended"]:
        return False
    state = get_robot_state()
    seed = [float(v) for v in state.joint_positions["primary"]]
    goal = ik_for(pos, quat, seed)
    if goal is None:
        log("fast_move", label, "IK failed; using move_to_pose")
        return move(pos, quat, tol=0.03, steps=120, label=label)
    ee = state.end_effector_poses["primary"]
    here = [float(v) for v in ee.position]
    dist = math.sqrt(sum((here[i] - pos[i]) ** 2 for i in range(3)))
    ang = quat_angle(qnorm(tuple(float(v) for v in ee.quaternion_wxyz)), qnorm(tuple(quat)))
    ticks = int(max(4, dist / speed, ang / 0.07, joint_gap(seed, goal) / 0.06)) + 1
    glide(goal, ticks, None, cams)
    err = None
    for k in range(settle):
        cur = ee_pos()
        err = math.sqrt(sum((cur[i] - pos[i]) ** 2 for i in range(3)))
        if err < tol:
            break
        if not tick(goal, None, cams):
            break
    cur = ee_pos()
    err = math.sqrt(sum((cur[i] - pos[i]) ** 2 for i in range(3)))
    log("fast_move", label, [round(float(v), 3) for v in pos], "ticks", ticks, "err", round(err, 4), "steps", STEPS["total"])
    return err < 0.02


def joint_gap(a, b):
    return max(abs(a[i] - b[i]) for i in range(len(a)))


# ----------------------------------------------------------------------------- main: watch + press

BUTTON = None
if NEED_BUTTON:
    BUTTON = locate_button(None)
observe(WATCH_CAMS)  # references of the scene before anything is revealed
TABLE_Z = 0.0
try:
    cam0 = cam_of(get_observation(), "front")
    d0 = cam_depth(cam0)
    m0 = cam_model(cam0)
    zs0 = []
    for v in range(0, len(d0), 8):
        for u in range(0, len(d0[v]), 8):
            z = float(d0[v][u])
            if 0.05 < z < 5.0:
                zs0.append(pix_to_world(m0, u + 0.5, v + 0.5, z)[2])
    TABLE_Z = median(zs0)
except Exception as exc:
    log("table z estimate failed", str(exc)[:160])
log("table z", round(TABLE_Z, 4))

# 1) hold still at the start pose (wide wrist view) while the first cubes appear
hold(18, 1.0, START_JOINTS, WATCH_CAMS)

# 2) press the button early (the episode ends if it is not pressed in time), front camera only
pressed = False
if BUTTON is not None:
    top = BUTTON["top"]
    j_above = ik_for((BUTTON["cx"], BUTTON["cy"], top + 0.05), Q0, START_JOINTS)
    j_press = None
    if j_above is not None:
        j_press = ik_for((BUTTON["cx"], BUTTON["cy"], top - 0.012), Q0, j_above)
    if j_above is not None and j_press is not None:
        glide(j_above, 14, 0.0)
        glide(j_press, 6, 0.0)
        hold(4, 0.0, j_press)
        log("press reached ee", [round(v, 3) for v in ee_pos()], "button top", round(top, 4), "tick", OBS["tick"])
        glide(j_above, 4, 0.0)
        pressed = True
    else:
        log("button IK failed; falling back to move_to_pose press")
        do_close()
        move((BUTTON["cx"], BUTTON["cy"], top + 0.08), Q0, tol=0.015, steps=250, label="above-button")
        move((BUTTON["cx"], BUTTON["cy"], top - 0.012), Q0, tol=0.01, steps=40, retry=False, label="press")
        move((BUTTON["cx"], BUTTON["cy"], top + 0.08), Q0, tol=0.02, steps=200, label="release-button")
        pressed = True
elif NEED_BUTTON:
    log("button not found")

# 3) back to the start pose and keep watching with both cameras until everything is covered
glide(START_JOINTS, 10, 1.0)
hold(3, 1.0, START_JOINTS)
gap = joint_gap(current_joints(), START_JOINTS)
log("back at start, joint gap", round(gap, 4), "tick", OBS["tick"])
cams_now = WATCH_CAMS
QUIET = 50
HIDDEN = 12
CAP = 240


def plausible(inst):
    xyz = inst_xyz(inst)
    if xyz is None or xyz[2] < TABLE_Z + 0.02:
        return False
    if inst["last"] - inst["first"] > 75:
        return False
    return max(inst["max_n"].values()) >= 10


while OBS["tick"] < CAP and not TICK_MODE["ended"]:
    t = OBS["tick"]
    good = [inst for inst in INSTANCES if plausible(inst)]
    seen_all = all(any(inst["name"] == c for inst in good) for c in TARGET_COLOURS)
    hidden = all(t - inst["last"] >= HIDDEN for inst in good if inst["name"] in TARGET_COLOURS)
    calm = OBS["last_new"] is not None and t - OBS["last_new"] >= QUIET
    if seen_all and hidden and calm:
        break
    if not tick(START_JOINTS, 1.0, cams_now):
        break
log("watch finished at tick", OBS["tick"], "steps", STEPS["total"])
REPORT["instances"] = [{"name": i["name"], "xyz": {k: [round(c, 4) for c in v] for k, v in i["xyz"].items()}, "max_n": i["max_n"], "first": i["first"], "last": i["last"]} for i in INSTANCES]
for item in REPORT["instances"]:
    log("instance", item)


# ----------------------------------------------------------------------------- container localisation

SCAN = {"cells": None, "table": None}


def free_spot(cx, cy, others):
    # a clear patch of observed table near (cx, cy) to set a lifted container down on
    cells = SCAN["cells"]
    table = SCAN["table"]
    if cells is None or table is None:
        return None
    raised = []
    flat = []
    k = 0
    for key, p in cells.items():
        k += 1
        if table + 0.015 < p[2] < table + 0.13:
            raised.append((p[0], p[1]))
        elif abs(p[2] - table) < 0.008 and k % 3 == 0:
            flat.append((p[0], p[1]))
    for o in others:
        raised.append((o[0], o[1]))
    if BUTTON is not None:
        raised.append((BUTTON["cx"], BUTTON["cy"]))
    best = None
    best_key = None
    for ix in range(15):
        x = 0.36 + ix * 0.025
        for iy in range(25):
            y = -0.30 + iy * 0.025
            d_home = math.hypot(x - cx, y - cy)
            if d_home < 0.10 or d_home > 0.25:
                continue
            clear = None
            for q in raised:
                d = math.hypot(q[0] - x, q[1] - y)
                if clear is None or d < clear:
                    clear = d
            if clear is not None and clear < 0.08:
                continue
            seen_flat = 0
            for q in flat:
                if math.hypot(q[0] - x, q[1] - y) < 0.05:
                    seen_flat += 1
            if seen_flat < 25:
                continue
            key = (d_home, -seen_flat)
            if best_key is None or key < best_key:
                best_key = key
                best = (x, y)
    log("free spot near", round(cx, 3), round(cy, 3), "->", best, "raised", len(raised), "flat", len(flat))
    return best


def place_aside(g, spot, label):
    quat = grip_quat(g["yaw"])
    top = g["top"]
    fast_move((spot[0], spot[1], top + 0.13), quat, label=label + "-carry", tol=0.01)
    fast_move((spot[0], spot[1], top - 0.004), quat, label=label + "-setdown", speed=0.01, tol=0.006)
    do_open()
    fast_move((spot[0], spot[1], top + 0.08), quat, label=label + "-retreat", tol=0.01)


def wrist_container(cx, cy):
    # container top face from the wrist depth image: flood-fill the top-height band starting
    # at the cell nearest the remembered cube position
    try:
        cam = cam_of(get_observation(), "wrist")
        depth = cam_depth(cam)
        model = cam_model(cam)
    except Exception as exc:
        log("wrist obs failed", str(exc)[:160])
        return None
    if depth is None:
        return None
    cells = {}
    allz = []
    SCAN["cells"] = cells
    for v in range(0, len(depth), STRIDE):
        row = depth[v]
        for u in range(0, len(row), STRIDE):
            z = float(row[u])
            if z <= 0.03 or z > 3.0:
                continue
            p = pix_to_world(model, u + 0.5, v + 0.5, z)
            cells[(u // STRIDE, v // STRIDE)] = p
            allz.append(p[2])
    if len(allz) < 50:
        return None
    table = median(allz)
    SCAN["table"] = table
    near = [(k, p) for k, p in cells.items() if math.hypot(p[0] - cx, p[1] - cy) < 0.05 and table + 0.02 < p[2] < table + 0.16]
    if len(near) < 10:
        log("wrist container: too few raised points near", round(cx, 3), round(cy, 3), len(near), "table", round(table, 4))
        return None
    top = quantile([p[2] for k, p in near], 0.9)
    band = {}
    for k, p in cells.items():
        if abs(p[2] - top) < 0.012 and math.hypot(p[0] - cx, p[1] - cy) < 0.09:
            band[k] = p
    seed = None
    seed_d = None
    for k, p in band.items():
        d = math.hypot(p[0] - cx, p[1] - cy)
        if seed_d is None or d < seed_d:
            seed_d = d
            seed = k
    if seed is None:
        return None
    comp = []
    seen = {seed: True}
    stack = [seed]
    while len(stack) > 0:
        cur = stack.pop()
        comp.append(band[cur])
        zc = band[cur][2]
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                nb = (cur[0] + du, cur[1] + dv)
                if nb in band and nb not in seen and abs(band[nb][2] - zc) < 0.006:
                    seen[nb] = True
                    stack.append(nb)
    if len(comp) < 10:
        return None
    xs = [p[0] for p in comp]
    ys = [p[1] for p in comp]
    g = {"cx": sum(xs) / len(xs), "cy": sum(ys) / len(ys), "top": quantile([p[2] for p in comp], 0.9),
         "yaw": min_rect_angle([(p[0], p[1]) for p in comp]), "n": len(comp), "ntop": len(comp),
         "ext_x": max(xs) - min(xs), "ext_y": max(ys) - min(ys), "low": table}
    log("wrist container", gsum(g), "seed dist", round(seed_d, 4))
    if g["ext_x"] > 0.1 or g["ext_y"] > 0.1 or math.hypot(g["cx"] - cx, g["cy"] - cy) > 0.045:
        log("wrist container rejected")
        return None
    return g


def match_front(xyz, u, v, pool, used, min_top):
    cx, cy, cz = xyz
    best = None
    best_d = None
    for item in pool:
        g = item["g"]
        if any(math.hypot(g["cx"] - o["cx"], g["cy"] - o["cy"]) < 0.025 for o in used):
            continue
        d = math.hypot(g["cx"] - cx, g["cy"] - cy)
        if best_d is None or d < best_d:
            best_d = d
            best = g
    source = "text"
    if (best is None or best_d > 0.03) and u is not None:
        pg = container_at_pixel(u, v, min_top)
        if pg is not None:
            pd = math.hypot(pg["cx"] - cx, pg["cy"] - cy)
            if best is None or pd < best_d:
                best = pg
                best_d = pd
                source = "point"
    log("front match", [round(c, 3) for c in xyz], "->", gsum(best), "dist", None if best_d is None else round(best_d, 4), source)
    if best is not None and best_d < 0.05:
        return best
    return None


MIN_TOP = None
if BUTTON is not None:
    MIN_TOP = BUTTON["top"] + 0.015
POOL = container_candidates(MIN_TOP)
log("front text containers", len(POOL))

PLAN = []
for gi, spec in enumerate(TARGETS):
    insts = [i for i in INSTANCES if i["name"] == spec["colour"] and plausible(i)]
    if not spec["all"] and len(insts) > 1:
        biggest = insts[0]
        for cand in insts:
            if sum(cand["max_n"].values()) > sum(biggest["max_n"].values()):
                biggest = cand
        insts = [biggest]
    if len(insts) == 0:
        log("no memory for", spec["colour"])
        PLAN.append({"colour": spec["colour"], "inst": None, "group": gi, "all": spec["all"], "group_last": True})
        continue
    for k, inst in enumerate(insts):
        PLAN.append({"colour": spec["colour"], "inst": inst, "group": gi, "all": spec["all"], "group_last": k == len(insts) - 1})
REPORT["plan"] = [{"colour": p["colour"], "xyz": None if p["inst"] is None else [round(c, 3) for c in inst_xyz(p["inst"])]} for p in PLAN]
log("plan", REPORT["plan"])

if NEED_BUTTON and not pressed:
    log("button was not pressed")

do_open()
picked = []
USED = []
for index, item in enumerate(PLAN):
    last = index == len(PLAN) - 1
    label = "pick" + str(index) + "-" + item["colour"]
    inst = item["inst"]
    if inst is None:
        log("no memory for", item["colour"], "- stopping (a wrong lift ends the episode)")
        picked.append({"colour": item["colour"], "skipped": True})
        break
    xyz = inst_xyz(inst)
    fast_move((xyz[0], xyz[1], TABLE_Z + 0.19), Q0, label=label + "-hover")
    g = wrist_container(xyz[0], xyz[1])
    source = "wrist"
    if g is None:
        g = match_front(xyz, inst["u"], inst["v"], POOL, USED, MIN_TOP)
        source = "front"
    if g is None:
        log("no container found for", item["colour"], "- stopping")
        picked.append({"colour": item["colour"], "skipped": True})
        break
    USED.append(g)
    grasp_container(g, label)
    picked.append({"colour": item["colour"], "container": gsum(g), "source": source})
    if TICK_MODE["ended"]:
        break
    if not last:
        spot = None
        if item["all"] or not item["group_last"]:
            others = [inst_xyz(o) for o in INSTANCES if plausible(o)]
            spot = free_spot(g["cx"], g["cy"], others)
        if spot is not None:
            place_aside(g, spot, label)
        else:
            place_back(g, label)

REPORT["picked"] = picked
REPORT["steps"] = STEPS["total"]
log("done; steps", STEPS["total"])
result = REPORT
