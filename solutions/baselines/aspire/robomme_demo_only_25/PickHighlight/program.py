# PickHighlight v00: press the button, then pick up every cube that was highlighted by a white
# disc on the table.  Highlights are visible in the live front camera only during the first
# ~100 control ticks, so the program detects them before moving the arm.
import math

CAM = "front"
ARM = "primary"
report = {"log": []}


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(report["log"]) < 400:
        report["log"].append(text[:400])


# ----------------------------------------------------------------------------- small math
def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    idx = int((len(ordered) - 1) * fraction)
    return ordered[max(0, min(len(ordered) - 1, idx))]


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def qrot(q, v):
    p = (0.0, v[0], v[1], v[2])
    qc = (q[0], -q[1], -q[2], -q[3])
    r = qmul(qmul(q, p), qc)
    return (r[1], r[2], r[3])


def qz(angle):
    return (math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0))


def wrap(angle, period):
    # wrap to [-period/2, period/2)
    return (angle + period / 2.0) % period - period / 2.0


# ----------------------------------------------------------------------------- robot state
STATE = {"ticks": 0, "terminated": False}


def robot_state():
    return get_robot_state()


def joints_now():
    st = robot_state()
    return [float(v) for v in st.joint_positions[ARM]]


def ee_pose_now():
    st = robot_state()
    return st.end_effector_poses[ARM]


def gripper_now():
    st = robot_state()
    for attempt in range(4):
        try:
            if attempt == 0:
                val = st.gripper_positions[ARM]
            elif attempt == 1:
                val = st.grippers[ARM]
            elif attempt == 2:
                val = st.gripper_position[ARM]
            else:
                val = st.gripper_state[ARM]
            try:
                return float(val)
            except Exception:
                try:
                    return float(val[0])
                except Exception:
                    try:
                        return float(val.position)
                    except Exception:
                        pass
        except Exception:
            pass
    return None


def note_result(res, label):
    steps = 0
    try:
        steps = int(res.steps_executed)
    except Exception:
        steps = 0
    STATE["ticks"] += steps
    term = False
    for attempt in range(3):
        try:
            if attempt == 0:
                term = term or bool(res.terminated)
            elif attempt == 1:
                term = term or bool(res.truncated)
            else:
                term = term or ("terminat" in str(res.status).lower())
        except Exception:
            pass
    ok = False
    try:
        ok = bool(res.ok)
    except Exception:
        ok = False
    status = ""
    try:
        status = str(res.status)
    except Exception:
        status = ""
    err = ""
    try:
        if res.error is not None:
            err = str(res.error)[:200]
    except Exception:
        err = ""
    if term:
        STATE["terminated"] = True
    log("[%s] ok=%s status=%s steps=%d ticks=%d term=%s %s" % (label, ok, status, steps, STATE["ticks"], term, err))
    return ok, steps, status + " " + err


HOLD = {"mode": None}


def hold(n, gripper_value):
    """Advance n control ticks holding the measured joints."""
    if n <= 0:
        return
    q = joints_now()
    done = 0
    cmd = None
    if HOLD["mode"] != "servo":
        try:
            try:
                cmd = ArmCommand("joint_position", q, gripper_position=gripper_value, embodiment=robot_state().embodiment)
            except Exception:
                cmd = ArmCommand("joint_position", q, gripper_position=gripper_value)
            action = RobotAction(arms={ARM: cmd})
            for tick in range(n):
                res = step(action)
                done += 1
                try:
                    if bool(res.terminated) or bool(res.truncated):
                        STATE["terminated"] = True
                        break
                except Exception:
                    pass
            HOLD["mode"] = "step"
        except Exception as exc:
            log("hold via step failed after", done, "ticks:", str(exc)[:200])
            HOLD["mode"] = "servo"
    STATE["ticks"] += done
    if done < n and not STATE["terminated"]:
        before = STATE["ticks"]
        try:
            res = move_to_joints(q, tolerance=0.00001, max_steps=n - done)
            note_result(res, "hold-servo")
        except Exception as exc:
            log("hold via move_to_joints failed:", str(exc)[:200])
        if STATE["ticks"] == before and not STATE["terminated"]:
            # last resort: a gripper toggle always advances time
            try:
                if gripper_value > 0.5:
                    note_result(close_gripper(), "hold-toggle-close")
                    note_result(open_gripper(), "hold-toggle-open")
                else:
                    note_result(open_gripper(), "hold-toggle-open")
                    note_result(close_gripper(), "hold-toggle-close")
            except Exception as exc:
                log("hold via gripper toggle failed:", str(exc)[:200])


# ----------------------------------------------------------------------------- images
def to_rows(img):
    rows = None
    try:
        rows = img.tolist()
    except Exception:
        rows = None
    if rows is None:
        try:
            rows = [[[px[0], px[1], px[2]] for px in row] for row in img]
        except Exception:
            rows = None
    if rows is None:
        return None
    try:
        h = len(rows)
        w = len(rows[0])
        c = len(rows[0][0])
        if h < 32 or w < 32 or c < 3:
            return None
    except Exception:
        return None
    # normalise to 0..255
    peak = 0.0
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            px = rows[y][x]
            m = max(float(px[0]), float(px[1]), float(px[2]))
            if m > peak:
                peak = m
    if peak <= 1.0001:
        rows = [[[float(px[0]) * 255.0, float(px[1]) * 255.0, float(px[2]) * 255.0] for px in row] for row in rows]
    return rows


def camera_entry(obs, name):
    cams = None
    for attempt in range(3):
        try:
            if attempt == 0:
                cams = obs.cameras
            elif attempt == 1:
                cams = obs.images
            else:
                cams = obs["cameras"]
            if cams is not None:
                break
        except Exception:
            cams = None
    if cams is None:
        return None
    for key in (name, name + "_rgb", name + "_camera"):
        try:
            return cams[key]
        except Exception:
            pass
    return None


def image_from_camera(cam):
    if cam is None:
        return None
    for attempt in range(7):
        img = None
        try:
            if attempt == 0:
                img = cam.rgb
            elif attempt == 1:
                img = cam.image
            elif attempt == 2:
                img = cam["rgb"]
            elif attempt == 3:
                img = cam.color
            elif attempt == 4:
                img = cam.rgb_image
            elif attempt == 5:
                img = cam["image"]
            else:
                img = cam
        except Exception:
            img = None
        if img is None:
            continue
        rows = to_rows(img)
        if rows is not None:
            return rows
    return None


def front_rgb():
    try:
        obs = get_observation([CAM])
    except Exception:
        try:
            obs = get_observation()
        except Exception as exc:
            log("get_observation failed:", str(exc)[:200])
            return None
    return image_from_camera(camera_entry(obs, CAM))


def white_integral(rows):
    h = len(rows)
    w = len(rows[0])
    integ = [[0] * (w + 1) for y in range(h + 1)]
    for y in range(h):
        row = rows[y]
        acc = 0
        above = integ[y]
        cur = integ[y + 1]
        for x in range(w):
            px = row[x]
            r = px[0]
            g = px[1]
            b = px[2]
            mn = min(r, g, b)
            mx = max(r, g, b)
            if mn > 190 and mx - mn < 40:
                acc += 1
            cur[x + 1] = above[x + 1] + acc
    return integ


def strip_fraction(integ, x0, x1, y0, y1):
    h = len(integ) - 1
    w = len(integ[0]) - 1
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(w - 1, x1)
    y1 = min(h - 1, y1)
    if x1 < x0 or y1 < y0:
        return 0.0
    total = integ[y1 + 1][x1 + 1] - integ[y0][x1 + 1] - integ[y1 + 1][x0] + integ[y0][x0]
    return float(total) / float((x1 - x0 + 1) * (y1 - y0 + 1))


def ring_score(integ, box, scale):
    x0, y0, x1, y1 = box
    gap = max(1, int(round(1 * scale)))
    wid = max(2, int(round(3 * scale)))
    left = strip_fraction(integ, x0 - gap - wid + 1, x0 - gap, y0, y1)
    right = strip_fraction(integ, x1 + gap, x1 + gap + wid - 1, y0, y1)
    bottom = strip_fraction(integ, x0, x1, y1 + gap, y1 + gap + wid - 1)
    return min(left, right, bottom), (round(left, 2), round(right, 2), round(bottom, 2))


def cube_color(px):
    r = px[0]
    g = px[1]
    b = px[2]
    if r > 90 and r > 2 * g and r > 2 * b:
        return 1
    if g > 90 and g > 1.6 * r and g > 1.6 * b:
        return 2
    if b > 90 and b > 2 * r and b > 2 * g:
        return 3
    return 0


COLOR_NAMES = {1: "red", 2: "green", 3: "blue"}


def color_components(rows, min_size):
    h = len(rows)
    w = len(rows[0])
    lab = [[cube_color(rows[y][x]) for x in range(w)] for y in range(h)]
    seen = [[False] * w for y in range(h)]
    comps = []
    for y in range(h):
        for x in range(w):
            c = lab[y][x]
            if c == 0 or seen[y][x]:
                continue
            stack = [(x, y)]
            seen[y][x] = True
            xs = []
            ys = []
            while stack:
                cx, cy = stack.pop()
                xs.append(cx)
                ys.append(cy)
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if 0 <= nx < w and 0 <= ny < h and not seen[ny][nx] and lab[ny][nx] == c:
                        seen[ny][nx] = True
                        stack.append((nx, ny))
            if len(xs) >= min_size:
                comps.append({
                    "color": COLOR_NAMES[c],
                    "xs": xs,
                    "ys": ys,
                    "n": len(xs),
                    "box": (min(xs), min(ys), max(xs), max(ys)),
                    "center": (sum(xs) / float(len(xs)), sum(ys) / float(len(ys))),
                })
    return comps, lab


def tight_box(comps, box, pad):
    """Bounding box of the colour component that best fills `box` (clipped to box +/- pad)."""
    x0, y0, x1, y1 = box
    best = None
    best_n = 0
    for comp in comps:
        bx0, by0, bx1, by1 = comp["box"]
        if bx1 < x0 - pad or bx0 > x1 + pad or by1 < y0 - pad or by0 > y1 + pad:
            continue
        n = 0
        for i in range(len(comp["xs"])):
            if x0 <= comp["xs"][i] <= x1 and y0 <= comp["ys"][i] <= y1:
                n += 1
        if n > best_n:
            best_n = n
            best = comp
    if best is None or best_n < 10:
        return None
    xs = []
    ys = []
    for i in range(len(best["xs"])):
        px = best["xs"][i]
        py = best["ys"][i]
        if x0 - pad <= px <= x1 + pad and y0 - pad <= py <= y1 + pad:
            xs.append(px)
            ys.append(py)
    return (min(xs), min(ys), max(xs), max(ys))


def cube_ring(cand, comps, integ, scale):
    if cand.get("pxbox") is not None:
        bi = cand["pxbox"]
    else:
        bi = box_int(cand["box"])
    tb = tight_box(comps, bi, int(2 * scale))
    if tb is None:
        # no red/green/blue pixels inside this box: not a cube we can verify (robot, button, ...)
        return 0.0, None, bi
    score, sides = ring_score(integ, tb, scale)
    return score, sides, tb


# ----------------------------------------------------------------------------- segmentation
def seg_list(found):
    out = []
    try:
        if not bool(found.ok):
            return out
    except Exception:
        pass
    segs = None
    try:
        segs = list(found.segmentations)
    except Exception:
        segs = None
    if segs is not None:
        for s in segs:
            box = None
            score = 0.0
            try:
                box = [float(v) for v in s.box_xyxy]
            except Exception:
                try:
                    box = [float(v) for v in s.box]
                except Exception:
                    box = None
            try:
                score = float(s.score)
            except Exception:
                score = 0.0
            out.append({"box": pixel_box(box), "score": score, "mask": s})
        return out
    masks = None
    boxes = None
    scores = None
    try:
        masks = list(found.masks)
    except Exception:
        masks = None
    try:
        boxes = list(found.boxes)
    except Exception:
        boxes = None
    try:
        scores = list(found.scores)
    except Exception:
        scores = None
    if masks is None:
        return out
    for i in range(len(masks)):
        box = None
        score = 0.0
        try:
            box = [float(v) for v in boxes[i]]
        except Exception:
            box = None
        try:
            score = float(scores[i])
        except Exception:
            score = 0.0
        out.append({"box": pixel_box(box), "score": score, "mask": masks[i]})
    return out


IMG = {"w": 256, "h": 256}


def pixel_box(box):
    if box is None:
        return None
    if max(abs(v) for v in box) <= 1.5:
        return [box[0] * IMG["w"], box[1] * IMG["h"], box[2] * IMG["w"], box[3] * IMG["h"]]
    return box


def seg_text(prompt):
    try:
        found = segment_text(CAM, prompt)
    except Exception as exc:
        log("segment_text failed", prompt, str(exc)[:200])
        return []
    cands = seg_list(found)
    log("segment_text '%s': %d cands %s" % (prompt, len(cands), [(round(c["score"], 2), [int(v) for v in c["box"]] if c["box"] else None) for c in cands[:8]]))
    return cands


def seg_point(u, v):
    try:
        found = segment_points(CAM, [[float(u), float(v)]])
    except Exception as exc:
        log("segment_points failed", str(exc)[:200])
        return []
    return seg_list(found)


def cloud_points(mask_obj):
    base = robot_state().base_frame
    pc = None
    for attempt in range(3):
        try:
            if attempt == 0:
                pc = mask_to_point_cloud(mask_obj, CAM, target_frame=base)
            elif attempt == 1:
                pc = mask_to_point_cloud(mask_obj.mask, CAM, target_frame=base)
            else:
                pc = mask_to_point_cloud(mask_obj, CAM)
            pts = [(float(p[0]), float(p[1]), float(p[2])) for p in pc.points]
            if len(pts) > 0:
                return pts
        except Exception as exc:
            if attempt == 2:
                log("mask_to_point_cloud failed:", str(exc)[:200])
    return []


def box_center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def box_int(box):
    return (int(round(box[0])), int(round(box[1])), int(round(box[2])) - 1, int(round(box[3])) - 1)


def inside(pt, box, pad):
    return box[0] - pad <= pt[0] <= box[2] + pad and box[1] - pad <= pt[1] <= box[3] + pad


def min_area_yaw(pts):
    best = None
    for deg in range(0, 90, 2):
        t = math.radians(deg)
        c = math.cos(t)
        s = math.sin(t)
        us = [p[0] * c + p[1] * s for p in pts]
        vs = [-p[0] * s + p[1] * c for p in pts]
        eu = max(us) - min(us)
        ev = max(vs) - min(vs)
        area = eu * ev
        if best is None or area < best[0]:
            best = (area, t, eu, ev)
    # refine around the best angle in 0.5 degree steps
    t0 = best[1]
    for k in range(-4, 5):
        t = t0 + math.radians(0.5 * k)
        c = math.cos(t)
        s = math.sin(t)
        us = [p[0] * c + p[1] * s for p in pts]
        vs = [-p[0] * s + p[1] * c for p in pts]
        eu = max(us) - min(us)
        ev = max(vs) - min(vs)
        if eu * ev < best[0]:
            best = (eu * ev, t, eu, ev)
    return best[1], best[2], best[3]


def cube_geometry(pts):
    """Top-face centre, yaw (mod 90 deg), top z, bottom z, edge length from a cube cloud."""
    if len(pts) < 15:
        return None
    zs = [p[2] for p in pts]
    top = quantile(zs, 0.97)
    bottom = quantile(zs, 0.03)
    face = [p for p in pts if p[2] > top - 0.006]
    if len(face) < 6:
        ranked = sorted([(-p[2], i) for i, p in enumerate(pts)])
        face = [pts[i] for negz, i in ranked[: max(6, len(pts) // 4)]]
    cx = sum(p[0] for p in face) / len(face)
    cy = sum(p[1] for p in face) / len(face)
    yaw, eu, ev = min_area_yaw([(p[0], p[1]) for p in face])
    edge = max(eu, ev)
    if top - bottom < 0.4 * edge:
        bottom = top - edge
    return {"x": cx, "y": cy, "yaw": yaw, "top": top, "bottom": bottom, "edge": edge, "nface": len(face), "n": len(pts)}


# ----------------------------------------------------------------------------- motion
def make_pose(pos, quat):
    return Pose((float(pos[0]), float(pos[1]), float(pos[2])), (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])), robot_state().base_frame)


def move(pos, quat, label, tolerance=0.01, max_steps=250):
    if STATE["terminated"]:
        return False
    try:
        res = move_to_pose(make_pose(pos, quat), tolerance=tolerance, max_steps=max_steps)
    except Exception as exc:
        log("[%s] move_to_pose raised %s" % (label, str(exc)[:200]))
        return False
    ok, steps, text = note_result(res, label)
    if not ok and steps == 0 and "max_steps" in text and not STATE["terminated"]:
        try:
            res = move_to_pose(make_pose(pos, quat), tolerance=tolerance, max_steps=max_steps * 3)
            ok, steps, text = note_result(res, label + "-retry")
        except Exception as exc:
            log("[%s] retry raised %s" % (label, str(exc)[:200]))
    return ok


def gripper_cmd(open_it, label):
    if STATE["terminated"]:
        return
    try:
        res = open_gripper() if open_it else close_gripper()
        note_result(res, label)
    except Exception as exc:
        log("[%s] gripper raised %s" % (label, str(exc)[:200]))


# ============================================================================= program
ctx = get_task_context()
language = ""
try:
    language = str(ctx.language)
except Exception:
    language = ""
report["language"] = language
log("language:", language)
try:
    log("controller:", str(cam_robomme.get_controller_metadata())[:600])
except Exception as exc:
    log("controller metadata failed", str(exc)[:200])
try:
    log("task metadata:", str(cam_robomme.get_task_metadata())[:400])
except Exception as exc:
    log("task metadata failed", str(exc)[:200])

state0 = robot_state()
home_pose = state0.end_effector_poses[ARM]
home_quat = tuple(float(v) for v in home_pose.quaternion_wxyz)
home_pos = tuple(float(v) for v in home_pose.position)
log("home pos", [round(v, 3) for v in home_pos], "quat", [round(v, 3) for v in home_quat], "frame", state0.base_frame)
# finger closing axis of the home orientation (Panda fingers move along the hand y axis)
finger_axis = qrot(home_quat, (0.0, 1.0, 0.0))
home_axis_angle = math.atan2(finger_axis[1], finger_axis[0])
g_open = gripper_now()
log("home finger axis angle deg", round(math.degrees(home_axis_angle), 1), "gripper", g_open)

# ---------------------------------------------------------------- 1. initial perception (t = 0)
rows0 = front_rgb()
pixels_ok = rows0 is not None
log("pixel access:", pixels_ok)
img_h = len(rows0) if pixels_ok else 256
img_w = len(rows0[0]) if pixels_ok else 256
IMG["w"] = img_w
IMG["h"] = img_h
scale = img_w / 256.0

cube_prompts = ("red cube", "green cube", "blue cube", "cube")
sam_cubes = []
for prompt in cube_prompts:
    for cand in seg_text(prompt):
        if cand["box"] is None or cand["score"] < 0.2:
            continue
        bw = cand["box"][2] - cand["box"][0]
        bh = cand["box"][3] - cand["box"][1]
        if bw < 3 * scale or bh < 3 * scale or bw > 45 * scale or bh > 45 * scale:
            continue
        c = box_center(cand["box"])
        dup = False
        for other in sam_cubes:
            oc = box_center(other["box"])
            if abs(oc[0] - c[0]) < 5 * scale and abs(oc[1] - c[1]) < 5 * scale:
                dup = True
                if cand["score"] > other["score"]:
                    other["box"] = cand["box"]
                    other["score"] = cand["score"]
                    other["mask"] = cand["mask"]
                break
        if not dup:
            cand["prompt"] = prompt
            sam_cubes.append(cand)
log("sam cube candidates:", len(sam_cubes))

button = None
button_box = None
for prompt in ("button", "white button", "white square button", "white box"):
    cands = seg_text(prompt)
    best = None
    for cand in cands:
        if cand["box"] is None:
            continue
        c = box_center(cand["box"])
        if pixels_ok:
            # the button is white/grey, not a saturated cube colour
            px = rows0[int(min(img_h - 1, max(0, c[1])))][int(min(img_w - 1, max(0, c[0])))]
            if cube_color(px) != 0:
                continue
        if best is None or cand["score"] > best["score"]:
            best = cand
    if best is not None:
        pts = cloud_points(best["mask"])
        if len(pts) >= 20:
            zs = [p[2] for p in pts]
            top = quantile(zs, 0.98)
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            button = {
                "x": (quantile(xs, 0.02) + quantile(xs, 0.98)) / 2.0,
                "y": (quantile(ys, 0.02) + quantile(ys, 0.98)) / 2.0,
                "top": top,
                "bottom": quantile(zs, 0.02),
                "n": len(pts),
            }
            button_box = best["box"]
            log("button via '%s':" % prompt, {k: round(v, 4) for k, v in button.items()})
            break
# drop cube candidates that are really the button
if button_box is not None:
    bc = box_center(button_box)
    sam_cubes = [c for c in sam_cubes if not inside(box_center(c["box"]), button_box, 0) and not inside(bc, c["box"], 0)]

# cube 3D geometry for every candidate (scene is static and unoccluded now)
for cand in sam_cubes:
    cand["geo"] = cube_geometry(cloud_points(cand["mask"]))
sam_cubes = [c for c in sam_cubes if c["geo"] is not None]
log("cubes with geometry:", [(c["prompt"], round(c["geo"]["x"], 3), round(c["geo"]["y"], 3), round(c["geo"]["top"], 3)) for c in sam_cubes])

# ---------------------------------------------------------------- 2. wait for and read highlights
highlighted = []
detection = "none"
if pixels_ok:
    comps0, lab0 = color_components(rows0, int(15 * scale * scale))
    log("colour components at t0:", [(c["color"], c["n"], c["box"]) for c in comps0])
    # make sure every colour component has a SAM cube (point prompt for those SAM missed)
    for comp in comps0:
        covered = False
        for cand in sam_cubes:
            if inside(comp["center"], cand["box"], 2 * scale):
                covered = True
                break
        if covered:
            continue
        if button_box is not None and inside(comp["center"], button_box, 0):
            continue
        for cand in seg_point(comp["center"][0], comp["center"][1]):
            if cand["box"] is None:
                continue
            geo = cube_geometry(cloud_points(cand["mask"]))
            if geo is not None:
                cand["geo"] = geo
                cand["pxbox"] = comp["box"]
                cand["prompt"] = "point:" + comp["color"]
                sam_cubes.append(cand)
                log("added cube from colour component", comp["color"], comp["box"])
                break

    waited = 0
    for attempt in range(9):
        wait = 15 if attempt == 0 else 10
        hold(wait, 1.0)
        waited += wait
        rows = front_rgb()
        if rows is None:
            break
        integ = white_integral(rows)
        comps, lab = color_components(rows, int(15 * scale * scale))
        scored = []
        for cand in sam_cubes:
            score, sides, tb = cube_ring(cand, comps, integ, scale)
            cand["ring"] = score
            cand["tb"] = tb
            scored.append((round(score, 2), sides, cand["prompt"], tb))
        log("t+%d ring scores:" % waited, scored)
        hits = [c for c in sam_cubes if c["ring"] >= 0.12]
        if hits:
            highlighted = hits
            detection = "pixel-ring@%d" % waited
            # a second look a few ticks later guards against a partially drawn first frame
            hold(5, 1.0)
            waited += 5
            rows = front_rgb()
            if rows is not None:
                integ = white_integral(rows)
                comps, lab = color_components(rows, int(15 * scale * scale))
                for cand in sam_cubes:
                    score, sides, tb = cube_ring(cand, comps, integ, scale)
                    cand["ring"] = max(cand["ring"], score)
                highlighted = [c for c in sam_cubes if c["ring"] >= 0.12]
            break
        if waited > 80:
            break

def video_frames():
    try:
        vid = cam_robomme.get_conditioning_video()
    except Exception as exc:
        log("conditioning video failed:", str(exc)[:200])
        return []
    log("conditioning video:", str(vid)[:300])
    seq = None
    for attempt in range(6):
        try:
            if attempt == 0:
                seq = vid.frames
            elif attempt == 1:
                seq = vid["frames"]
            elif attempt == 2:
                seq = vid[CAM]
            elif attempt == 3:
                seq = vid[CAM + "_rgb"]
            elif attempt == 4:
                seq = vid.front
            else:
                seq = vid
            n = len(seq)
            if n > 0:
                break
            seq = None
        except Exception:
            seq = None
    if seq is None:
        return []
    n = len(seq)
    picks = sorted(set([int(i * (n - 1) / 11.0) for i in range(12)])) if n > 12 else list(range(n))
    frames = []
    for i in picks:
        el = None
        try:
            el = seq[i]
        except Exception:
            continue
        rows = None
        for attempt in range(7):
            try:
                if attempt == 0:
                    img = el
                elif attempt == 1:
                    img = el[CAM]
                elif attempt == 2:
                    img = el[CAM + "_rgb"]
                elif attempt == 3:
                    img = el.rgb
                elif attempt == 4:
                    img = el["rgb"]
                elif attempt == 5:
                    img = image_from_camera(camera_entry(el, CAM))
                else:
                    img = el.image
                if img is None:
                    continue
                rows = to_rows(img) if attempt != 5 else img
                if rows is not None:
                    break
            except Exception:
                rows = None
        if rows is not None and len(rows) == img_h and len(rows[0]) == img_w:
            frames.append(rows)
    log("conditioning frames usable:", len(frames), "of", n)
    return frames


if not highlighted and pixels_ok:
    for rows in video_frames():
        integ = white_integral(rows)
        comps, lab = color_components(rows, int(15 * scale * scale))
        for cand in sam_cubes:
            score, sides, tb = cube_ring(cand, comps, integ, scale)
            cand["ring"] = max(cand.get("ring", 0.0), score)
    highlighted = [c for c in sam_cubes if c.get("ring", 0.0) >= 0.12]
    if highlighted:
        detection = "video-ring"

if not highlighted:
    # SAM-only fallback: look for the white discs themselves
    if not pixels_ok:
        hold(20, 1.0)
    discs = []
    for prompt in ("white circle", "white disc", "white circular area on the table"):
        for cand in seg_text(prompt):
            if cand["box"] is None or cand["score"] < 0.2:
                continue
            if button_box is not None:
                bc = box_center(button_box)
                if inside(bc, cand["box"], 0) or inside(box_center(cand["box"]), button_box, 0):
                    continue
            discs.append(cand)
        if discs:
            break
    for cube in sam_cubes:
        cc = box_center(cube["box"])
        cw = cube["box"][2] - cube["box"][0]
        for disc in discs:
            dw = disc["box"][2] - disc["box"][0]
            if inside(cc, disc["box"], 0) and dw > 1.2 * cw:
                highlighted.append(cube)
                break
    if highlighted:
        detection = "sam-disc"
def dedupe_by_tight_box(cands):
    """Two SAM boxes resolving to the same colour blob are one cube: keep the tighter SAM box."""
    kept = []
    for cand in cands:
        tb = cand.get("tb")
        clash = None
        if tb is not None:
            for other in kept:
                ob = other.get("tb")
                if ob is not None and abs(ob[0] - tb[0]) <= 3 and abs(ob[1] - tb[1]) <= 3 and abs(ob[2] - tb[2]) <= 3 and abs(ob[3] - tb[3]) <= 3:
                    clash = other
                    break
        if clash is None:
            kept.append(cand)
            continue
        def excess(c):
            b = c["box"]
            t = c["tb"]
            return abs((b[2] - b[0]) * (b[3] - b[1]) - (t[2] - t[0] + 1) * (t[3] - t[1] + 1))
        if excess(cand) < excess(clash):
            kept = [cand if k is clash else k for k in kept]
    return kept


highlighted = dedupe_by_tight_box(highlighted)
log("detection:", detection, "highlighted:", [(c["prompt"], round(c["geo"]["x"], 3), round(c["geo"]["y"], 3)) for c in highlighted])
report["detection"] = detection
report["highlighted"] = [(c["prompt"], round(c["geo"]["x"], 3), round(c["geo"]["y"], 3)) for c in highlighted]

# ---------------------------------------------------------------- 3. press the button
if button is not None:
    above_btn = (button["x"], button["y"], button["top"] + 0.12)
    move(above_btn, home_quat, "above-button")
    gripper_cmd(False, "close-for-press")
    move((button["x"], button["y"], button["top"] + 0.02), home_quat, "pre-press", tolerance=0.01)
    move((button["x"], button["y"], button["top"] - 0.03), home_quat, "press", tolerance=0.01, max_steps=60)
    move((button["x"], button["y"], button["top"] - 0.03), home_quat, "press-hold", tolerance=0.01, max_steps=20)
    move(above_btn, home_quat, "lift-from-button")
    gripper_cmd(True, "open-after-press")
    report["button"] = (round(button["x"], 3), round(button["y"], 3), round(button["top"], 3))
else:
    log("button not found; skipping press")
    report["button"] = None


# ---------------------------------------------------------------- 4. pick every highlighted cube
def grasp_quat(geo, others):
    # candidate yaws equivalent for a cube (mod 90 deg); choose the one with most finger clearance
    base = wrap(geo["yaw"] - home_axis_angle, math.pi / 2.0)
    options = []
    for k in (0, 1, -1):
        d = base + k * math.pi / 2.0
        if abs(d) > math.radians(135):
            continue
        q = qmul(qz(d), home_quat)
        axis = qrot(q, (0.0, 1.0, 0.0))
        clearance = 1.0
        for o in others:
            for sign in (1.0, -1.0):
                fx = geo["x"] + sign * 0.045 * axis[0]
                fy = geo["y"] + sign * 0.045 * axis[1]
                dist = math.sqrt((fx - o["x"]) ** 2 + (fy - o["y"]) ** 2)
                if dist < clearance:
                    clearance = dist
        options.append((d, q, clearance))
    best = options[0]
    for opt in options[1:]:
        if best[2] < 0.05 and opt[2] > best[2] + 0.01:
            best = opt
    return best[1], best[0], best[2]


def relocalize(geo, prompt, max_shift):
    prompts = [prompt] if prompt and not prompt.startswith("point:") else []
    if prompt and prompt.startswith("point:"):
        prompts = [prompt.split(":")[1] + " cube"]
    prompts.append("cube")
    best = None
    for p in prompts:
        for cand in seg_text(p):
            if cand["box"] is None:
                continue
            g = cube_geometry(cloud_points(cand["mask"]))
            if g is None:
                continue
            d = math.sqrt((g["x"] - geo["x"]) ** 2 + (g["y"] - geo["y"]) ** 2)
            if abs(g["top"] - geo["top"]) > 0.3 * geo["edge"]:
                continue
            if d < max_shift and (best is None or d < best[0]):
                best = (d, g)
        if best is not None:
            break
    return best[1] if best is not None else None


order = []
remaining = list(highlighted)
cur = (button["x"], button["y"]) if button is not None else (home_pos[0], home_pos[1])
while remaining:
    best_i = 0
    best_d = None
    for i, c in enumerate(remaining):
        d = (c["geo"]["x"] - cur[0]) ** 2 + (c["geo"]["y"] - cur[1]) ** 2
        if best_d is None or d < best_d:
            best_d = d
            best_i = i
    nxt = remaining.pop(best_i)
    order.append(nxt)
    cur = (nxt["geo"]["x"], nxt["geo"]["y"])

picked = 0
for idx, cube in enumerate(order):
    if STATE["terminated"]:
        break
    geo = cube["geo"]
    others = [c["geo"] for c in sam_cubes if c is not cube]
    success = False
    for attempt in range(2):
        if STATE["terminated"]:
            break
        quat, dyaw, clearance = grasp_quat(geo, others)
        height = geo["top"] - geo["bottom"]
        grasp_z = geo["bottom"] + 0.5 * height
        hover_z = geo["top"] + 0.11
        log("cube %d attempt %d: xy=(%.3f,%.3f) top=%.3f grasp_z=%.3f dyaw=%.1f clr=%.3f" % (idx, attempt, geo["x"], geo["y"], geo["top"], grasp_z, math.degrees(dyaw), clearance))
        gripper_cmd(True, "open-before-grasp")
        move((geo["x"], geo["y"], hover_z), quat, "hover-%d" % idx)
        move((geo["x"], geo["y"], grasp_z), quat, "descend-%d" % idx, tolerance=0.008, max_steps=150)
        gripper_cmd(False, "grasp-%d" % idx)
        g_after = gripper_now()
        move((geo["x"], geo["y"], hover_z), quat, "lift-%d" % idx)
        if STATE["terminated"]:
            success = True
            break
        g_lift = gripper_now()
        log("gripper after close", g_after, "after lift", g_lift)
        suspect = False
        if g_open is not None and g_open > 0 and g_lift is not None and g_lift < 0.1 * g_open:
            suspect = True
        if not suspect:
            success = True
            break
        # the jaw reads closed: confirm visually that the cube is still on the table
        newgeo = relocalize(geo, cube.get("prompt", ""), 0.06)
        if newgeo is None:
            log("gripper reads closed but the cube is gone from the table; treating as held")
            success = True
            break
        log("grasp missed; cube still on table at (%.3f,%.3f); retrying" % (newgeo["x"], newgeo["y"]))
        geo = newgeo
    if STATE["terminated"]:
        picked += 1
        break
    if success:
        picked += 1
        if idx < len(order) - 1:
            # put the cube back where it was and free the gripper for the next one
            move((geo["x"], geo["y"], grasp_z + 0.008), quat, "place-%d" % idx)
            gripper_cmd(True, "release-%d" % idx)
            move((geo["x"], geo["y"], hover_z), quat, "retreat-%d" % idx)
        else:
            hold(10, 0.0)

report["picked"] = picked
report["ticks"] = STATE["ticks"]
report["terminated"] = STATE["terminated"]
log("done: picked", picked, "of", len(order), "ticks", STATE["ticks"], "terminated", STATE["terminated"])
result = {k: v for k, v in report.items() if k != "log"}
result["log_tail"] = report["log"][-40:]
