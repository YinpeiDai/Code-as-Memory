import math


REPORT = {"log": []}


def log(*parts):
    text = " ".join(str(part) for part in parts)
    print(text)
    if len(REPORT["log"]) < 200:
        REPORT["log"].append(text[:400])

# ----------------------------------------------------------------------------- generic helpers

def is_str(node):
    try:
        node.upper
        return True
    except Exception:
        return False


def dims(node):
    if is_str(node):
        return None
    try:
        shape = node.shape
        return [int(value) for value in shape]
    except Exception:
        pass
    out = []
    cur = node
    for level in range(5):
        if is_str(cur):
            return None
        try:
            count = len(cur)
        except Exception:
            break
        if count == 0:
            return None
        out.append(count)
        try:
            cur = cur[0]
        except Exception:
            return None
    try:
        float(cur)
    except Exception:
        return None
    return out


def is_image_dims(shape):
    return shape is not None and len(shape) == 3 and (shape[2] == 3 or shape[2] == 4) and shape[0] >= 32 and shape[1] >= 32


def obj_children(node):
    out = []
    try:
        out.append(("frames", node.frames))
    except Exception:
        pass
    try:
        out.append(("observations", node.observations))
    except Exception:
        pass
    try:
        out.append(("observation", node.observation))
    except Exception:
        pass
    try:
        out.append(("cameras", node.cameras))
    except Exception:
        pass
    try:
        out.append(("camera_observations", node.camera_observations))
    except Exception:
        pass
    try:
        out.append(("images", node.images))
    except Exception:
        pass
    try:
        out.append(("image", node.image))
    except Exception:
        pass
    try:
        out.append(("rgb", node.rgb))
    except Exception:
        pass
    try:
        out.append(("color", node.color))
    except Exception:
        pass
    try:
        out.append(("front", node.front))
    except Exception:
        pass
    try:
        out.append(("front_rgb", node.front_rgb))
    except Exception:
        pass
    try:
        out.append(("video", node.video))
    except Exception:
        pass
    try:
        out.append(("videos", node.videos))
    except Exception:
        pass
    try:
        out.append(("steps", node.steps))
    except Exception:
        pass
    try:
        out.append(("obs", node.obs))
    except Exception:
        pass
    try:
        out.append(("views", node.views))
    except Exception:
        pass
    try:
        out.append(("camera_frames", node.camera_frames))
    except Exception:
        pass
    try:
        out.append(("rgb_frames", node.rgb_frames))
    except Exception:
        pass
    try:
        out.append(("pixels", node.pixels))
    except Exception:
        pass
    try:
        out.append(("data", node.data))
    except Exception:
        pass
    return out


def children(node):
    keys = None
    try:
        keys = list(node.keys())
    except Exception:
        keys = None
    if keys is not None:
        out = []
        for key in keys:
            try:
                out.append((str(key), node[key]))
            except Exception:
                pass
        return out
    return obj_children(node)


def seq_len(node):
    if is_str(node):
        return 0
    try:
        count = len(node)
        node[0]
        return count
    except Exception:
        return 0


def add_stream(streams, order, path, images):
    if path not in streams:
        streams[path] = []
        order.append(path)
    for image in images:
        streams[path].append(image)


def collect(node, path, depth, streams, order):
    if depth > 7 or is_str(node):
        return
    shape = dims(node)
    if shape is not None:
        if is_image_dims(shape):
            add_stream(streams, order, path, [node])
        elif len(shape) == 4 and (shape[3] == 3 or shape[3] == 4) and shape[1] >= 32 and shape[2] >= 32:
            frames = []
            for index in range(shape[0]):
                try:
                    frame = node[index]
                except Exception:
                    break
                if is_image_dims(dims(frame)):
                    frames.append(frame)
            add_stream(streams, order, path, frames)
        return
    kids = children(node)
    if len(kids) > 0:
        for name, value in kids:
            collect(value, path + "/" + name, depth + 1, streams, order)
        return
    count = seq_len(node)
    for index in range(count):
        try:
            element = node[index]
        except Exception:
            break
        collect(element, path + "[*]", depth + 1, streams, order)


def path_score(path):
    low = path.lower()
    score = 0
    if "front" in low:
        score += 4
    if "rgb" in low or "color" in low or "image" in low:
        score += 1
    for bad in ("wrist", "hand", "eye", "depth", "seg", "mask"):
        if bad in low:
            score -= 6
    return score


def image_rows(image):
    try:
        return image.tolist()
    except Exception:
        return image


def image_scale(rows, height, width):
    peak = 0.0
    for v in range(0, height, max(1, height // 16)):
        for u in range(0, width, max(1, width // 16)):
            try:
                pixel = rows[v][u]
                value = max(float(pixel[0]), float(pixel[1]), float(pixel[2]))
            except Exception:
                continue
            if value > peak:
                peak = value
    if peak <= 1.5:
        return 255.0
    return 1.0


def classify(r, g, b):
    if r > 120 and g * 3 < r and b * 3 < r:
        return "red"
    if g > 120 and r * 2 < g and b * 2 < g:
        return "green"
    if b > 120 and r * 2 < b and g * 2 < b:
        return "blue"
    return None


def color_pixels(image, stride=1):
    shape = dims(image)
    if not is_image_dims(shape):
        return None
    height = shape[0]
    width = shape[1]
    rows = image_rows(image)
    scale = image_scale(rows, height, width)
    found = {"red": [], "green": [], "blue": []}
    for v in range(0, height, stride):
        row = rows[v]
        for u in range(0, width, stride):
            pixel = row[u]
            try:
                r = float(pixel[0]) * scale
                g = float(pixel[1]) * scale
                b = float(pixel[2]) * scale
            except Exception:
                continue
            name = classify(r, g, b)
            if name is not None:
                found[name].append((u, v))
    found["size"] = (width, height)
    return found


def median(values):
    ordered = sorted(values)
    if len(ordered) == 0:
        return None
    return ordered[len(ordered) // 2]


def robust_centroid(pixels):
    mu = median([p[0] for p in pixels])
    mv = median([p[1] for p in pixels])
    near = [p for p in pixels if abs(p[0] - mu) <= 10 and abs(p[1] - mv) <= 10]
    if len(near) == 0:
        near = pixels
    return (sum(p[0] for p in near) / len(near), sum(p[1] for p in near) / len(near))


def image_diff(image_a, image_b):
    sa = dims(image_a)
    sb = dims(image_b)
    if not is_image_dims(sa) or not is_image_dims(sb) or sa[0] != sb[0] or sa[1] != sb[1]:
        return None
    ra = image_rows(image_a)
    rb = image_rows(image_b)
    ka = image_scale(ra, sa[0], sa[1])
    kb = image_scale(rb, sb[0], sb[1])
    total = 0.0
    count = 0
    for v in range(0, sa[0], 8):
        for u in range(0, sa[1], 8):
            try:
                for c in range(3):
                    total += abs(float(ra[v][u][c]) * ka - float(rb[v][u][c]) * kb)
                count += 3
            except Exception:
                pass
    if count == 0:
        return None
    return total / count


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


# ============================================================================= ButtonUnmask (RoboMME-Plus)
# Cubes are revealed on the table DURING execution in waves and each wave is then covered by
# white containers. Distractor colours, a front-view occluder and multiple same-colour cubes occur.
# Strategy: hold the arm at its start pose (wrist camera looks straight down over the whole
# table), watch for newly appearing coloured blobs (changed w.r.t. the step-0 baseline), record
# each cube's pixel + 3D position, press the button, watch again, then lift the container
# covering each requested cube in the instructed order (putting back all but the last).

WCAM = "wrist"
FCAM = "front"

STATE0 = get_robot_state()
BASE = STATE0.base_frame
try:
    EMB = STATE0.embodiment
except Exception:
    EMB = None
try:
    START_JOINTS = [float(value) for value in STATE0.joint_positions["primary"]]
except Exception:
    START_JOINTS = None
EE0 = STATE0.end_effector_poses["primary"]
Q0 = qnorm(tuple(float(value) for value in EE0.quaternion_wxyz))
R0 = rot_of(Q0)
if R0[2][2] > -0.9:
    Q0 = qnorm(qmul(qz(math.atan2(R0[1][0], R0[0][0])), (0.0, 1.0, 0.0, 0.0)))
    R0 = rot_of(Q0)
YAW0 = math.atan2(R0[1][0], R0[0][0])
log("start ee", [round(float(v), 3) for v in EE0.position], "q0", [round(v, 3) for v in Q0], "frame", BASE, "emb", EMB)

STEPS = {"total": 0, "ticks": 0}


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


GRIP = {"cmd": 1.0}
END = {"done": False}
IKLOG = {"n": 0}


def note_end(res):
    try:
        if bool(res.terminated) or bool(res.truncated):
            END["done"] = True
    except Exception:
        pass


def do_open():
    GRIP["cmd"] = 1.0
    try:
        res = open_gripper()
        note_steps(res)
        note_end(res)
    except Exception as exc:
        log("open exception", str(exc)[:200])


def do_close():
    GRIP["cmd"] = 0.0
    try:
        res = close_gripper()
        note_steps(res)
        note_end(res)
    except Exception as exc:
        log("close exception", str(exc)[:200])


def gripper_reading():
    try:
        return float(get_robot_state().gripper_positions["primary"])
    except Exception:
        return None


def send(joints):
    # one control tick toward an absolute joint target (the adapter turns it into a TCP target)
    if END["done"]:
        return False
    try:
        res = step(RobotAction(arms={"primary": ArmCommand("joint_position", [float(v) for v in joints],
                                                           gripper_position=GRIP["cmd"], embodiment=EMB)}))
    except Exception as exc:
        log("step failed", str(exc)[:200])
        END["done"] = True
        return False
    STEPS["total"] += 1
    STEPS["ticks"] += 1
    note_end(res)
    return True


def hold(ticks, grip=None, joints=None):
    if grip is not None:
        GRIP["cmd"] = grip
    if joints is None:
        joints = HOLD_JOINTS["q"]
    for tick in range(ticks):
        if not send(joints):
            return


def ik_solution(res):
    try:
        if not bool(res.ok):
            return None
    except Exception:
        pass
    for k in range(4):
        try:
            if k == 0:
                sol = res.joint_positions
            elif k == 1:
                sol = res.solution
            elif k == 2:
                sol = res.joints
            else:
                sol = res.q
            out = [float(v) for v in sol]
            if len(out) >= 7:
                return out[:7]
        except Exception:
            pass
    if IKLOG["n"] < 2:
        IKLOG["n"] += 1
        log("cannot read IK result", str(res)[:300])
    return None


def slerp(qa, qb, s):
    dot = sum(qa[k] * qb[k] for k in range(4))
    if dot < 0:
        qb = tuple(-v for v in qb)
        dot = -dot
    if dot > 0.9995:
        return qnorm(tuple(qa[k] + s * (qb[k] - qa[k]) for k in range(4)))
    th = math.acos(min(1.0, dot))
    sa = math.sin((1 - s) * th) / math.sin(th)
    sb = math.sin(s * th) / math.sin(th)
    return qnorm(tuple(sa * qa[k] + sb * qb[k] for k in range(4)))


def tcp_now():
    st = get_robot_state()
    ee = st.end_effector_poses["primary"]
    p = tuple(float(v) for v in ee.position)
    q = qnorm(tuple(float(v) for v in ee.quaternion_wxyz))
    j = [float(v) for v in st.joint_positions["primary"]]
    return p, q, j


HOLD_JOINTS = {"q": START_JOINTS}


def move(pos, quat, speed=0.015, label="", settle_max=8, tol=0.006):
    # Cartesian straight-line move: per-tick waypoints solved with IK and streamed with step()
    if END["done"]:
        return False
    t0 = STEPS["total"]
    p0, q0, seed = tcp_now()
    q1 = qnorm(tuple(float(v) for v in quat))
    dist = math.sqrt(sum((float(pos[k]) - p0[k]) ** 2 for k in range(3)))
    dot = abs(sum(q0[k] * q1[k] for k in range(4)))
    ang = 2.0 * math.acos(min(1.0, dot))
    n = int(max(2, math.ceil(dist / speed), math.ceil(ang / 0.08)))
    fails = 0
    last = seed
    for k in range(1, n + 1):
        s = k / float(n)
        p = tuple(p0[i] + s * (float(pos[i]) - p0[i]) for i in range(3))
        q = slerp(q0, q1, s)
        sol = None
        try:
            sol = ik_solution(solve_ik(Pose(p, q, BASE), seed_joints=last))
        except Exception as exc:
            if fails < 2:
                log("ik exception", label, str(exc)[:160])
            sol = None
        if sol is None:
            fails += 1
            continue
        last = sol
        if not send(sol):
            break
    err = None
    for tick in range(settle_max):
        p, q, j = tcp_now()
        err = math.sqrt(sum((float(pos[i]) - p[i]) ** 2 for i in range(3)))
        if err < tol and tick >= 1:
            break
        if not send(last):
            break
    HOLD_JOINTS["q"] = last
    log("move", label, [round(float(v), 3) for v in pos], "n", n, "ikfail", fails, "err", None if err is None else round(err, 4),
        "took", STEPS["total"] - t0, "at", STEPS["total"])
    return err is not None and err < 0.02



# ----------------------------------------------------------------------------- images

def camera_image(cam):
    obs = None
    try:
        obs = get_observation([cam])
    except Exception as exc:
        log("get_observation failed", cam, str(exc)[:160])
        return None
    streams = {}
    order = []
    try:
        collect(obs, "obs", 0, streams, order)
    except Exception as exc:
        log("collect(obs) failed", str(exc)[:160])
    best = None
    best_score = None
    for path in order:
        if len(streams[path]) == 0:
            continue
        low = path.lower()
        score = 0
        if cam in low:
            score += 5
        if "rgb" in low or "color" in low or "image" in low:
            score += 1
        for bad in ("depth", "seg", "mask"):
            if bad in low:
                score -= 8
        other = FCAM if cam == WCAM else WCAM
        if other in low:
            score -= 6
        if best_score is None or score > best_score:
            best_score = score
            best = path
    if best is None:
        return None
    return image_rows(streams[best][-1])


def hue_class(r, g, b):
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx < 40:
        return None
    d = mx - mn
    s = d / mx
    if s < 0.55:
        return None
    if mx == r:
        h = (60.0 * (g - b) / d) % 360.0
    elif mx == g:
        h = 60.0 * (b - r) / d + 120.0
    else:
        h = 60.0 * (r - g) / d + 240.0
    if h < 9 or h >= 340:
        if s > 0.8:
            return "red"
        return None
    if h < 26:
        return None
    if h < 45:
        return "orange"
    if h < 75:
        return "yellow"
    if h < 170:
        return "green"
    if h < 200:
        return "cyan"
    if h < 265:
        return "blue"
    return "purple"


def find_blobs(rows, base_rows, min_px=25):
    height = len(rows)
    width = len(rows[0])
    lab = {}
    for v in range(height):
        row = rows[v]
        brow = base_rows[v] if base_rows is not None else None
        for u in range(width):
            p = row[u]
            r = int(p[0])
            g = int(p[1])
            b = int(p[2])
            if max(r, g, b) - min(r, g, b) < 40:
                continue
            if brow is not None:
                q = brow[u]
                if abs(r - int(q[0])) + abs(g - int(q[1])) + abs(b - int(q[2])) < 60:
                    continue
            c = hue_class(r, g, b)
            if c is not None:
                lab[v * width + u] = c
    seen = {}
    out = []
    for key in lab:
        if key in seen:
            continue
        c = lab[key]
        stack = [key]
        seen[key] = True
        pts = []
        while len(stack) > 0:
            cur = stack.pop()
            pts.append(cur)
            cu = cur % width
            cv = cur // width
            for dv in (-1, 0, 1):
                for du in (-1, 0, 1):
                    nu = cu + du
                    nv = cv + dv
                    if nu < 0 or nv < 0 or nu >= width or nv >= height:
                        continue
                    nk = nv * width + nu
                    if nk in lab and nk not in seen and lab[nk] == c:
                        seen[nk] = True
                        stack.append(nk)
        if len(pts) >= min_px:
            us = [k % width for k in pts]
            vs = [k // width for k in pts]
            out.append({"color": c, "n": len(pts), "u": sum(us) / float(len(us)), "v": sum(vs) / float(len(vs)),
                        "pix": pts, "w": width, "h": height,
                        "bw": max(us) - min(us) + 1, "bh": max(vs) - min(vs) + 1})
    return out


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


def median(values):
    ordered = sorted(values)
    if len(ordered) == 0:
        return None
    return ordered[len(ordered) // 2]


MASK_MODE = {"own": True}


def blob_xyz(blob, cam):
    # 3D centre of a pixel blob, from the public depth projection
    pts = []
    if MASK_MODE["own"]:
        mask = [[False] * blob["w"] for row_index in range(blob["h"])]
        for k in blob["pix"]:
            mask[k // blob["w"]][k % blob["w"]] = True
        try:
            pts = cloud_pts(mask_to_point_cloud(mask, cam, target_frame=BASE))
        except Exception as exc:
            log("own-mask projection failed", str(exc)[:200])
            MASK_MODE["own"] = False
            pts = []
    if len(pts) < 3:
        try:
            found = segment_points(cam, [[float(blob["u"]), float(blob["v"])]])
            for cand in seg_list(found)[:3]:
                box = cand_box(cand)
                if box is not None and (box[2] - box[0] > 4 * blob["bw"] + 10 or box[3] - box[1] > 4 * blob["bh"] + 10):
                    continue
                pts = cloud_of_cam(cand, cam)
                if len(pts) >= 3:
                    break
        except Exception as exc:
            log("segment_points for blob failed", str(exc)[:160])
    if len(pts) < 3:
        return None
    return (median([p[0] for p in pts]), median([p[1] for p in pts]), median([p[2] for p in pts]), len(pts))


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


def cloud_of_cam(cand, cam):
    try:
        pts = cloud_pts(mask_to_point_cloud(cand, cam, target_frame=BASE))
        if len(pts) > 0:
            return pts
    except Exception as exc:
        log("mask_to_point_cloud(cand) failed", str(exc)[:160])
    try:
        pts = cloud_pts(mask_to_point_cloud(cand.mask, cam, target_frame=BASE))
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
    out = {}
    for k in g:
        v = g[k]
        if v is not None and k != "n" and k != "ntop":
            try:
                v = round(v, 4)
            except Exception:
                pass
        out[k] = v
    return out


def text_candidates(cam, prompts, limit=12):
    out = []
    for prompt in prompts:
        try:
            found = segment_text(cam, prompt)
        except Exception as exc:
            log("segment_text failed", prompt, str(exc)[:120])
            continue
        cands = seg_list(found)
        for cand in cands[:limit]:
            g = geom(cloud_of_cam(cand, cam))
            if g is None:
                continue
            out.append({"prompt": prompt, "score": cand_score(cand), "box": cand_box(cand), "g": g})
        if len(out) > 0:
            break
    return out


# ----------------------------------------------------------------------------- task parsing

COLOR_WORDS = ("red", "green", "blue", "yellow", "orange", "purple", "pink", "black", "white", "gray", "grey", "brown", "cyan")


def parse_targets(text):
    low = text.lower()
    for ch in (",", ".", ";", ":"):
        low = low.replace(ch, " ")
    words = [w for w in low.split(" ") if len(w) > 0]
    targets = []
    for i in range(len(words)):
        w = words[i]
        if w not in COLOR_WORDS:
            continue
        nxt = words[i + 1] if i + 1 < len(words) else ""
        nxt2 = words[i + 2] if i + 2 < len(words) else ""
        if not (nxt.startswith("cube") or nxt2.startswith("cube")):
            continue
        plural = nxt == "cubes" or nxt2 == "cubes"
        back = words[max(0, i - 7):i]
        is_all = plural or ("all" in back) or ("every" in back) or ("each" in back)
        targets.append({"color": w, "all": is_all})
    return targets


LANG = str(get_task_context().language)
TARGETS = parse_targets(LANG)
NEED_BUTTON = "button" in LANG.lower()
REPORT["language"] = LANG
REPORT["targets"] = TARGETS
log("language:", LANG, "targets:", TARGETS)
try:
    log("controller:", str(cam_robomme.get_controller_metadata())[:900])
except Exception as exc:
    log("controller metadata failed", str(exc)[:120])
try:
    log("task meta:", str(cam_robomme.get_task_metadata())[:600])
except Exception as exc:
    log("task metadata failed", str(exc)[:120])
try:
    video = cam_robomme.get_conditioning_video()
    log("video repr:", str(video)[:300])
    vstreams = {}
    vorder = []
    collect(video, "video", 0, vstreams, vorder)
    for path in vorder:
        log("video stream", path, "frames", len(vstreams[path]))
except Exception as exc:
    log("conditioning video failed", str(exc)[:160])
try:
    obs0 = get_observation([WCAM])
    camobs = obs0.cameras[WCAM]
    text = str(camobs)
    keep = []
    for part in text.split(", "):
        if "array(" in part or "[" in part[:3]:
            continue
        keep.append(part[:80])
    log("wrist camobs fields:", " | ".join(keep)[:900])
except Exception as exc:
    log("obs repr failed", str(exc)[:160])



# ----------------------------------------------------------------------------- watching

# The button has a native deadline (an un-pressed episode terminated at step 89 in v01), so the press
# is made while later waves are still being revealed: watch wave 1 from the start pose, hover high
# over the button watching (wrist + static front camera), press, return to the start pose, watch on.

PRESS_BY = 60          # tick by which the press descent starts at the latest
HOVER = 0.25           # TCP height above the button top while waiting
QUIET = 24             # ticks without any visible new cube that end a watch

BASE_IMG = {WCAM: camera_image(WCAM), FCAM: camera_image(FCAM)}
for cam in (WCAM, FCAM):
    if BASE_IMG[cam] is not None:
        log(cam, "image", len(BASE_IMG[cam]), "x", len(BASE_IMG[cam][0]))
    else:
        log("no image for", cam)

CUBES = []   # {"color","n","xyz","views": {view: (u, v, n)}}
VIEW_BASE = {}


def same_cube(c, color, xyz, view, u, v):
    if c["color"] != color:
        return False
    if xyz is not None and c["xyz"] is not None:
        return math.hypot(c["xyz"][0] - xyz[0], c["xyz"][1] - xyz[1]) < 0.03
    if view in c["views"]:
        pu, pv, pn = c["views"][view]
        return math.hypot(pu - u, pv - v) < 10
    return False


def record(blob, cam, view):
    # cheap pixel match first (same view) to avoid re-projecting every scan
    for c in CUBES:
        if c["color"] == blob["color"] and view in c["views"]:
            pu, pv, pn = c["views"][view]
            if math.hypot(pu - blob["u"], pv - blob["v"]) < 8:
                if blob["n"] > pn * 1.3:
                    c["views"][view] = (blob["u"], blob["v"], blob["n"])
                c["last"] = STEPS["total"]
                return False
    xyz = blob_xyz(blob, cam)
    for c in CUBES:
        if same_cube(c, blob["color"], xyz, view, blob["u"], blob["v"]):
            if view not in c["views"] or blob["n"] > c["views"][view][2]:
                c["views"][view] = (blob["u"], blob["v"], blob["n"])
            if c["xyz"] is None or (cam == WCAM and c["xyz_src"] != WCAM):
                if xyz is not None:
                    c["xyz"] = xyz
                    c["xyz_src"] = cam
            c["last"] = STEPS["total"]
            return False
    entry = {"color": blob["color"], "xyz": xyz, "xyz_src": cam, "views": {view: (blob["u"], blob["v"], blob["n"])},
             "first": STEPS["total"], "last": STEPS["total"]}
    CUBES.append(entry)
    log("new cube", entry["color"], "view", view, "px", round(blob["u"], 1), round(blob["v"], 1), "n", blob["n"],
        "xyz", None if xyz is None else [round(val, 3) for val in xyz], "tick", STEPS["total"])
    return True


def scan(view):
    # view: "home" / "hover" for the wrist pose, plus the static front camera every time
    found_new = 0
    visible = 0
    wimg = camera_image(WCAM)
    wbase = VIEW_BASE.get(view)
    if wimg is not None and wbase is not None:
        blobs = find_blobs(wimg, wbase)
        visible += len(blobs)
        for b in blobs:
            if record(b, WCAM, view):
                found_new += 1
    fimg = camera_image(FCAM)
    if fimg is not None and BASE_IMG[FCAM] is not None:
        blobs = find_blobs(fimg, BASE_IMG[FCAM])
        visible += len(blobs)
        for b in blobs:
            if record(b, FCAM, "front"):
                found_new += 1
    return found_new, visible


VIEW_BASE["home"] = BASE_IMG[WCAM]


def watch_quiet(view, max_ticks, min_ticks, every=3):
    start = STEPS["total"]
    last_vis = None
    seen_any = False
    hist = []
    while STEPS["total"] - start < max_ticks:
        hold(every)
        new, vis = scan(view)
        hist.append((STEPS["total"], vis))
        if vis > 0:
            seen_any = True
            last_vis = STEPS["total"]
        elapsed = STEPS["total"] - start
        if elapsed >= min_ticks:
            if seen_any and STEPS["total"] - last_vis >= QUIET:
                break
            if not seen_any and elapsed >= QUIET:
                break
    log("watch", view, "done at tick", STEPS["total"], hist[-10:])


# ----------------------------------------------------------------------------- button

def locate_button():
    prompts = ("button", "push button", "round button", "white button")
    best = None
    for cam in (WCAM, FCAM):
        for prompt in prompts:
            for item in text_candidates(cam, (prompt,)):
                g = item["g"]
                if not compact(g, 0.08):
                    continue
                if g["top"] > 0.10:
                    continue
                if best is None or item["score"] > best["score"]:
                    best = item
            if best is not None:
                break
        if best is not None:
            log("button via", cam, best["prompt"], round(best["score"], 3), gsum(best["g"]))
            return best["g"]
    return None


BUTTON = None
if NEED_BUTTON:
    BUTTON = locate_button()
    REPORT["button"] = gsum(BUTTON)

# phase 1: first reveal from the start pose
t_first = None
while STEPS["total"] < PRESS_BY - 30:
    hold(2)
    new, vis = scan("home")
    if vis > 0 and t_first is None:
        t_first = STEPS["total"]
    if t_first is not None and STEPS["total"] - t_first >= 4:
        break
log("phase1 done tick", STEPS["total"], "cubes", len(CUBES))

# phase 2: hover over the button, watch, press
if NEED_BUTTON and BUTTON is not None:
    do_close()
    hover = (BUTTON["cx"], BUTTON["cy"], BUTTON["top"] + HOVER)
    t0 = STEPS["total"]
    move(hover, Q0, speed=0.025, label="hover-button")
    log("hover move took", STEPS["total"] - t0, "steps; tick", STEPS["total"])
    VIEW_BASE["hover"] = camera_image(WCAM)
    HOVER_JOINTS = HOLD_JOINTS["q"]
    n_before = len(CUBES)
    t_new = None
    while STEPS["total"] < PRESS_BY:
        hold(2, grip=0.0, joints=HOVER_JOINTS)
        new, vis = scan("hover")
        if len(CUBES) > n_before and t_new is None:
            t_new = STEPS["total"]
        if t_new is not None and STEPS["total"] - t_new >= 2:
            break
    log("hover watch done tick", STEPS["total"], "new cubes", len(CUBES) - n_before)
    t0 = STEPS["total"]
    move((BUTTON["cx"], BUTTON["cy"], BUTTON["top"] - 0.006), Q0, speed=0.015, label="press", settle_max=4)
    log("press move took", STEPS["total"] - t0, "steps; tick", STEPS["total"])
    move((BUTTON["cx"], BUTTON["cy"], BUTTON["top"] + 0.08), Q0, speed=0.02, label="release-button", tol=0.02)
elif NEED_BUTTON:
    log("button not found; skipping press")

move(tuple(float(v) for v in EE0.position), tuple(float(v) for v in EE0.quaternion_wxyz), speed=0.025, label="home", settle_max=10, tol=0.003)
HOLD_JOINTS["q"] = START_JOINTS
log("home again at tick", STEPS["total"], "total", STEPS["total"])
do_open()

# phase 3: anything revealed later, from the start pose again
watch_quiet("home", 220, QUIET)

REPORT["cubes"] = [{"color": c["color"], "xyz": None if c["xyz"] is None else [round(v, 3) for v in c["xyz"]],
                    "src": c["xyz_src"], "views": {k: (round(t[0]), round(t[1]), t[2]) for k, t in c["views"].items()},
                    "first": c["first"]} for c in CUBES]
log("cubes", REPORT["cubes"])


# ----------------------------------------------------------------------------- containers

def solve3(m, rhs):
    # Cramer's rule for a 3x3 system
    def det(a):
        return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
    d = det(m)
    if abs(d) < 1e-12:
        return None
    out = []
    for col in range(3):
        a = [[(rhs[r] if c == col else m[r][c]) for c in range(3)] for r in range(3)]
        out.append(det(a) / d)
    return out


def fit_home_map():
    # table-plane xy -> start-pose wrist pixel (affine; the camera looks straight down)
    pairs = []
    for c in CUBES:
        if c["xyz"] is not None and "home" in c["views"]:
            pairs.append((c["xyz"][0], c["xyz"][1], c["views"]["home"][0], c["views"]["home"][1]))
    if len(pairs) < 3:
        return None
    m = [[0.0] * 3 for r in range(3)]
    ru = [0.0, 0.0, 0.0]
    rv = [0.0, 0.0, 0.0]
    for (x, y, u, v) in pairs:
        f = (x, y, 1.0)
        for r in range(3):
            for c in range(3):
                m[r][c] += f[r] * f[c]
            ru[r] += f[r] * u
            rv[r] += f[r] * v
    a = solve3(m, ru)
    b = solve3(m, rv)
    if a is None or b is None:
        return None
    return (a, b)


HOME_MAP = fit_home_map()
log("home map", HOME_MAP)

CONTAINER_PROMPTS = ("white box", "white container", "box", "container")
TEXT_CACHE = {}


def text_containers():
    if "all" not in TEXT_CACHE:
        out = []
        for item in text_candidates(WCAM, CONTAINER_PROMPTS, 25):
            g = item["g"]
            if not compact(g, 0.09):
                continue
            dup = False
            for other in out:
                if math.hypot(other["cx"] - g["cx"], other["cy"] - g["cy"]) < 0.025:
                    dup = True
            if not dup:
                out.append(g)
        TEXT_CACHE["all"] = out
        log("text containers", len(out))
    return TEXT_CACHE["all"]


def point_container(cam, u, v, xyz, color):
    best = None
    try:
        cands = seg_list(segment_points(cam, [[float(u), float(v)]]))
    except Exception as exc:
        log("segment_points failed", str(exc)[:160])
        cands = []
    for cand in cands[:5]:
        g = geom(cloud_of_cam(cand, cam))
        if not compact(g, 0.09):
            continue
        if xyz is not None:
            if math.hypot(g["cx"] - xyz[0], g["cy"] - xyz[1]) > 0.04:
                continue
            if g["top"] < xyz[2] + 0.01:
                continue
        if best is None or g["n"] > best["n"]:
            best = g
    log("point container", color, cam, round(u, 1), round(v, 1), gsum(best))
    return best


def container_for(cube):
    xyz = cube["xyz"]
    if "home" in cube["views"]:
        u, v, n = cube["views"]["home"]
        g = point_container(WCAM, u, v, xyz, cube["color"])
        if g is not None:
            return g
    if xyz is not None and HOME_MAP is not None:
        a, b = HOME_MAP
        u = a[0] * xyz[0] + a[1] * xyz[1] + a[2]
        v = b[0] * xyz[0] + b[1] * xyz[1] + b[2]
        if 0 <= u < 256 and 0 <= v < 256:
            g = point_container(WCAM, u, v, xyz, cube["color"])
            if g is not None:
                return g
    if xyz is not None:
        near = None
        near_d = None
        for g in text_containers():
            d = math.hypot(g["cx"] - xyz[0], g["cy"] - xyz[1])
            if d < 0.04 and g["top"] > xyz[2] + 0.01 and (near_d is None or d < near_d):
                near = g
                near_d = d
        if near is not None:
            log("container via text", cube["color"], gsum(near))
            return near
    if "front" in cube["views"]:
        u, v, n = cube["views"]["front"]
        g = point_container(FCAM, u, v, xyz, cube["color"])
        if g is not None:
            return g
    return None


def grasp_container(g, label):
    quat = grip_quat(g["yaw"])
    top = g["top"]
    do_open()
    move((g["cx"], g["cy"], top + 0.08), quat, speed=0.02, label=label + "-above", tol=0.005)
    move((g["cx"], g["cy"], top - 0.008), quat, speed=0.01, label=label + "-descend", tol=0.004)
    do_close()
    width = gripper_reading()
    move((g["cx"], g["cy"], top + 0.11), quat, speed=0.01, label=label + "-lift", tol=0.01)
    log(label, "gripper reading after close", width, "steps", STEPS["total"])
    return width


def place_back(g, label):
    quat = grip_quat(g["yaw"])
    top = g["top"]
    move((g["cx"], g["cy"], top - 0.006), quat, speed=0.01, label=label + "-putback", tol=0.005)
    do_open()
    move((g["cx"], g["cy"], top + 0.08), quat, speed=0.015, label=label + "-retreat", tol=0.01)


# ordered pick list (a target colour that was never seen gets a placeholder entry)
PLAN = []
used = []
for t in TARGETS:
    cands = [c for c in CUBES if c["color"] == t["color"] and c not in used]
    ranked = sorted([(-max(view[2] for view in cands[k]["views"].values()), k) for k in range(len(cands))])
    cands = [cands[pair[1]] for pair in ranked]
    if len(cands) == 0:
        log("no cube seen for", t["color"], "- will use an unexplained container")
        PLAN.append({"color": t["color"], "cube": None})
        continue
    if t["all"]:
        for c in cands:
            PLAN.append({"color": t["color"], "cube": c})
            used.append(c)
    else:
        PLAN.append({"color": t["color"], "cube": cands[0]})
        used.append(cands[0])
log("plan", [(p["color"], p["cube"] is not None) for p in PLAN])

GEOMS = []
for p in PLAN:
    g = None
    if p["cube"] is not None:
        try:
            g = container_for(p["cube"])
        except Exception as exc:
            log("container_for failed", str(exc)[:160])
    GEOMS.append(g)
    log("container for", p["color"], gsum(g))


def unexplained_container():
    # a container that no observed cube accounts for and no plan entry already uses
    try:
        pool = text_containers()
    except Exception as exc:
        log("text_containers failed", str(exc)[:160])
        return None
    for g in pool:
        taken = False
        for c in CUBES:
            if c["xyz"] is not None and math.hypot(g["cx"] - c["xyz"][0], g["cy"] - c["xyz"][1]) < 0.04:
                taken = True
        for other in GEOMS:
            if other is not None and math.hypot(g["cx"] - other["cx"], g["cy"] - other["cy"]) < 0.03:
                taken = True
        if not taken:
            return g
    return None


for index in range(len(PLAN)):
    if GEOMS[index] is None and START_JOINTS is not None:
        GEOMS[index] = unexplained_container()
        log("fallback container for", PLAN[index]["color"], gsum(GEOMS[index]))

EMPTY_MAX = 0.2   # normalized gripper reading at or below this after closing = nothing held

picked = []
for index in range(len(PLAN)):
    if END["done"]:
        break
    color = PLAN[index]["color"]
    g = GEOMS[index]
    last = index == len(PLAN) - 1
    label = "pick" + str(index) + "-" + color
    if g is None:
        log(label, "no container geometry; skipping")
        picked.append({"color": color, "skipped": True})
        continue
    width = grasp_container(g, label)
    if width is not None and width <= EMPTY_MAX and not END["done"]:
        log(label, "grasp looks empty (", width, ") - retrying slightly lower")
        do_open()
        g = dict(g)
        g["top"] = g["top"] - 0.006
        width = grasp_container(g, label + "-retry")
    picked.append({"color": color, "width": width, "container": gsum(g)})
    if not last:
        place_back(g, label)

REPORT["picked"] = picked
REPORT["steps"] = STEPS["total"]
log("done; steps", STEPS["total"], "ticks", STEPS["ticks"])
result = REPORT
