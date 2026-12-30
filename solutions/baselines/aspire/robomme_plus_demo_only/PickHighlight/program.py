# PickHighlight v05 (RoboMME-Plus): v04 + keeps the SAM button candidate as last resort when the cube-likeness check rejects it.
# press the button, pick up every highlighted cube one by one (putting
# each back), then press the button again.  Cubes are rearranged (pairs swap places) periodically, so the
# program tracks every cube from the front depth image every control tick: cube tops are found from a
# table-plane fit in inverse depth, mapped to the base frame by a homography fitted at t0 against SAM
# point clouds.  Highlight discs are read colour-agnostically as new white pixels vs the t0 frame.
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




# ============================================================================= v01 perception
def px_white(px):
    mn = min(px[0], px[1], px[2])
    mx = max(px[0], px[1], px[2])
    return mn >= 150 and mx - mn <= 40


def disc_mask(rows, base, box=None):
    """Pixels that turned white relative to `base` (highlight discs appear as new white)."""
    h = len(rows)
    w = len(rows[0])
    D = [[False] * w for y in range(h)]
    n = 0
    if box is None:
        box = (0, 0, w - 1, h - 1)
    for y in range(box[1], box[3] + 1):
        row = rows[y]
        brow = base[y]
        drow = D[y]
        for x in range(box[0], box[2] + 1):
            p = row[x]
            mn = min(p[0], p[1], p[2])
            if mn < 150:
                continue
            if max(p[0], p[1], p[2]) - mn > 40:
                continue
            b = brow[x]
            if max(abs(p[0] - b[0]), abs(p[1] - b[1]), abs(p[2] - b[2])) < 25:
                continue
            drow[x] = True
            n += 1
    return D, n


def components(M, conn8, region=None):
    h = len(M)
    w = len(M[0])
    if region is None:
        region = (0, 0, w - 1, h - 1)
    rx0, ry0, rx1, ry1 = region
    seen = {}
    comps = []
    for y in range(ry0, ry1 + 1):
        for x in range(rx0, rx1 + 1):
            if not M[y][x] or (y * w + x) in seen:
                continue
            stack = [(x, y)]
            seen[y * w + x] = True
            xs = []
            ys = []
            while stack:
                cx, cy = stack.pop()
                xs.append(cx)
                ys.append(cy)
                if conn8:
                    nbrs = ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1), (cx + 1, cy + 1), (cx - 1, cy - 1), (cx + 1, cy - 1), (cx - 1, cy + 1))
                else:
                    nbrs = ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1))
                for nx, ny in nbrs:
                    if rx0 <= nx <= rx1 and ry0 <= ny <= ry1 and M[ny][nx] and (ny * w + nx) not in seen:
                        seen[ny * w + nx] = True
                        stack.append((nx, ny))
            comps.append({
                "xs": xs,
                "ys": ys,
                "n": len(xs),
                "box": (min(xs), min(ys), max(xs), max(ys)),
                "center": (sum(xs) / float(len(xs)), sum(ys) / float(len(ys))),
            })
    return comps


def mask_bbox(M):
    h = len(M)
    w = len(M[0])
    x0, y0, x1, y1 = w, h, -1, -1
    for y in range(h):
        row = M[y]
        for x in range(w):
            if row[x]:
                if x < x0:
                    x0 = x
                if x > x1:
                    x1 = x
                if y < y0:
                    y0 = y
                if y > y1:
                    y1 = y
    if x1 < 0:
        return None
    return (x0, y0, x1, y1)


def strip_frac(D, x0, x1, y0, y1):
    h = len(D)
    w = len(D[0])
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(w - 1, x1)
    y1 = min(h - 1, y1)
    if x1 < x0 or y1 < y0:
        return 0.0
    tot = 0
    hit = 0
    for y in range(y0, y1 + 1):
        row = D[y]
        for x in range(x0, x1 + 1):
            tot += 1
            if row[x]:
                hit += 1
    return float(hit) / float(tot)


def find_holes(D, R, min_area, max_area):
    """Non-disc pixels enclosed by disc pixels to the left, right and below (cube inside a ring)."""
    h = len(D)
    w = len(D[0])
    bb = mask_bbox(D)
    if bb is None:
        return []
    bx0, by0, bx1, by1 = bb
    BIG = 100000
    left = [[BIG] * w for y in range(h)]
    right = [[BIG] * w for y in range(h)]
    below = [[BIG] * w for y in range(h)]
    for y in range(by0, by1 + 1):
        row = D[y]
        last = -BIG
        lrow = left[y]
        for x in range(bx0, bx1 + 1):
            if row[x]:
                last = x
            else:
                lrow[x] = x - last
        last = BIG * 2
        rrow = right[y]
        for x in range(bx1, bx0 - 1, -1):
            if row[x]:
                last = x
            else:
                rrow[x] = last - x
    for x in range(bx0, bx1 + 1):
        last = BIG * 2
        for y in range(by1, by0 - 1, -1):
            if D[y][x]:
                last = y
            else:
                below[y][x] = last - y
    E = [[False] * w for y in range(h)]
    for y in range(by0, by1 + 1):
        for x in range(bx0, bx1 + 1):
            if not D[y][x] and left[y][x] <= R and right[y][x] <= R and below[y][x] <= R:
                E[y][x] = True
    holes = []
    for comp in components(E, False, bb):
        if comp["n"] < min_area or comp["n"] > max_area:
            continue
        x0, y0, x1, y1 = comp["box"]
        gap = 1
        wid = max(2, int(round(3 * IMG["w"] / 256.0)))
        lf = strip_frac(D, x0 - gap - wid, x0 - gap, y0, y1)
        rf = strip_frac(D, x1 + gap, x1 + gap + wid, y0, y1)
        bf = strip_frac(D, x0, x1, y1 + gap, y1 + gap + wid)
        comp["ring"] = (round(lf, 2), round(rf, 2), round(bf, 2))
        comp["ring_min"] = min(lf, rf, bf)
        # representative pixel: the hole pixel closest to the hole centroid
        cx, cy = comp["center"]
        best = None
        for i in range(comp["n"]):
            d = (comp["xs"][i] - cx) ** 2 + (comp["ys"][i] - cy) ** 2
            if best is None or d < best[0]:
                best = (d, comp["xs"][i], comp["ys"][i])
        comp["rep"] = (best[1], best[2])
        holes.append(comp)
    return holes


def white_components(rows, min_n):
    h = len(rows)
    w = len(rows[0])
    M = [[False] * w for y in range(h)]
    for y in range(h):
        row = rows[y]
        for x in range(w):
            p = row[x]
            mn = min(p[0], p[1], p[2])
            if mn >= 165 and max(p[0], p[1], p[2]) - mn <= 30:
                M[y][x] = True
    return [c for c in components(M, True) if c["n"] >= min_n]


def best_cand_containing(cands, pt, pad, max_side):
    best = None
    for cand in cands:
        b = cand.get("box")
        if b is None:
            continue
        if b[2] - b[0] > max_side or b[3] - b[1] > max_side:
            continue
        if not inside(pt, b, pad):
            continue
        area = (b[2] - b[0]) * (b[3] - b[1])
        if best is None or area < best[0]:
            best = (area, cand)
    return best[1] if best is not None else None


def valid_cube_geo(g):
    if g is None:
        return False
    if g["edge"] < 0.015 or g["edge"] > 0.09:
        return False
    if g["top"] - g["bottom"] < 0.012:
        return False
    return True


def cube_from_point(u, v, max_side):
    for cand in seg_point(u, v):
        b = cand.get("box")
        if b is not None and (b[2] - b[0] > max_side or b[3] - b[1] > max_side):
            continue
        if b is not None and not inside((u, v), b, 2):
            continue
        g = cube_geometry(cloud_points(cand["mask"]))
        if valid_cube_geo(g):
            cand["geo"] = g
            return cand
    return None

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




# ============================================================================= v02: depth tracking
def dval(p):
    try:
        v = float(p)
    except Exception:
        try:
            v = float(p[0])
        except Exception:
            return -1.0
    if v != v or v <= 0.0 or v > 1e6:
        return -1.0
    return v


def depth_rows(d):
    rows = None
    try:
        rows = d.tolist()
    except Exception:
        try:
            rows = [list(r) for r in d]
        except Exception:
            return None
    try:
        h = len(rows)
        w = len(rows[0])
        if h < 32 or w < 32:
            return None
        v = rows[h // 2][w // 2]
        seq = False
        try:
            len(v)
            seq = True
        except Exception:
            seq = False
        if seq:
            rows = [[p[0] for p in r] for r in rows]
    except Exception:
        return None
    return rows


def depth_from_camera(cam):
    if cam is None:
        return None
    for attempt in range(7):
        d = None
        try:
            if attempt == 0:
                d = cam.depth
            elif attempt == 1:
                d = cam["depth"]
            elif attempt == 2:
                d = cam.depth_m
            elif attempt == 3:
                d = cam.depth_image
            elif attempt == 4:
                d = cam.depth_map
            elif attempt == 5:
                d = cam.depth_meters
            else:
                d = cam["depth_m"]
        except Exception:
            d = None
        if d is None:
            continue
        rows = depth_rows(d)
        if rows is not None:
            return rows
    return None


def get_frame(need_rgb):
    try:
        obs = get_observation([CAM])
    except Exception:
        try:
            obs = get_observation()
        except Exception as exc:
            log("get_observation failed:", str(exc)[:200])
            return None, None
    cam = camera_entry(obs, CAM)
    depth = depth_from_camera(cam)
    if depth is None:
        for attempt in range(4):
            d = None
            try:
                if attempt == 0:
                    d = obs.depth[CAM]
                elif attempt == 1:
                    d = obs.depths[CAM]
                elif attempt == 2:
                    d = obs["depth"][CAM]
                else:
                    d = obs.cameras[CAM + "_depth"]
            except Exception:
                d = None
            if d is not None:
                depth = depth_rows(d)
                if depth is None:
                    depth = depth_from_camera(d)
                if depth is not None:
                    break
    rgb = image_from_camera(cam) if need_rgb else None
    return rgb, depth


def solve3(A, b):
    # Gaussian elimination with partial pivoting, n x n
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = col
        for r in range(col + 1, n):
            if abs(M[r][col]) > abs(M[piv][col]):
                piv = r
        if abs(M[piv][col]) < 1e-15:
            return None
        M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col:
                fct = M[r][col] / M[col][col]
                if fct != 0.0:
                    for c in range(col, n + 1):
                        M[r][c] -= fct * M[col][c]
    return [M[i][n] / M[i][i] for i in range(n)]


def lsq_plane(pts):
    # fit z = a x + b y + c
    sxx = sxy = sx = syy = sy = n = 0.0
    sxz = syz = sz = 0.0
    for x, y, z in pts:
        sxx += x * x
        sxy += x * y
        sx += x
        syy += y * y
        sy += y
        n += 1.0
        sxz += x * z
        syz += y * z
        sz += z
    if n < 10:
        return None
    return solve3([[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, n]], [sxz, syz, sz])


def fit_table(depth):
    h = len(depth)
    w = len(depth[0])
    pts = []
    for y in range(0, h, 3):
        row = depth[y]
        for x in range(0, w, 3):
            d = dval(row[x])
            if d > 0:
                pts.append((float(x), float(y), 1.0 / d))
    if len(pts) < 100:
        return None
    keep = pts
    coef = None
    for thr in (0.05, 0.03, 0.015, 0.008, 0.005, 0.004):
        coef = lsq_plane(keep)
        if coef is None:
            return None
        nk = []
        for p in pts:
            pred = coef[0] * p[0] + coef[1] * p[1] + coef[2]
            if pred > 0 and abs(p[2] / pred - 1.0) < thr:
                nk.append(p)
        if len(nk) < 50:
            return None
        keep = nk
    return {"coef": coef, "frac": len(keep) / float(len(pts))}


def height_map_region(depth, coef, box):
    """h = 1 - d/d_table (0 on the table, grows with height above it)."""
    a, b, c = coef
    x0, y0, x1, y1 = box
    out = {}
    for y in range(y0, y1 + 1):
        row = depth[y]
        base = b * y + c
        hr = [0.0] * (x1 - x0 + 1)
        for x in range(x0, x1 + 1):
            d = row[x]
            try:
                d = float(d)
            except Exception:
                d = dval(d)
            if not (d > 0.0) or d > 1e6:
                hr[x - x0] = 0.0
                continue
            hr[x - x0] = 1.0 - d * (a * x + base)
        out[y] = hr
    return out


def top_blobs(depth, P, box):
    """Connected pixels at cube-top height inside box."""
    a, b, c = P["coef"]
    x0, y0, x1, y1 = box
    lo = P["htop"] * 0.88
    hi = P["htop"] * 1.09
    W = x1 - x0 + 1
    H = y1 - y0 + 1
    arm_lo = P["htop"] * 1.3
    M = [[False] * W for i in range(H)]
    A = [[False] * W for i in range(H)]
    n_arm = 0
    for y in range(y0, y1 + 1):
        row = depth[y]
        base = b * y + c
        mrow = M[y - y0]
        arow = A[y - y0]
        for x in range(x0, x1 + 1):
            d = row[x]
            if not (d > 0.0):
                continue
            hh = 1.0 - d * (a * x + base)
            if lo < hh < hi:
                mrow[x - x0] = True
            elif hh > arm_lo:
                arow[x - x0] = True
                n_arm += 1
    comps = components(M, True)
    out = []
    for cp in comps:
        partial = False
        if n_arm > 0:
            touch = 0
            for k in range(cp["n"]):
                px = cp["xs"][k]
                py = cp["ys"][k]
                for yy in range(max(0, py - 2), min(H - 1, py + 2) + 1):
                    arow = A[yy]
                    for xx in range(max(0, px - 2), min(W - 1, px + 2) + 1):
                        if arow[xx]:
                            touch += 1
                            break
                    if touch and touch >= 2:
                        break
                if touch >= 2:
                    partial = True
                    break
        xs = [v + x0 for v in cp["xs"]]
        ys = [v + y0 for v in cp["ys"]]
        out.append({"xs": xs, "ys": ys, "n": cp["n"], "u": sum(xs) / float(len(xs)), "v": sum(ys) / float(len(ys)),
                    "box": (min(xs), min(ys), max(xs), max(ys)), "partial": partial})
    return out


def kmeans_split(blob, k):
    xs = blob["xs"]
    ys = blob["ys"]
    n = len(xs)
    # init: spread along the longer axis
    if (blob["box"][2] - blob["box"][0]) >= (blob["box"][3] - blob["box"][1]):
        order = [i for kk, i in sorted([(xs[i] + 0.001 * ys[i], i) for i in range(n)])]
    else:
        order = [i for kk, i in sorted([(ys[i] + 0.001 * xs[i], i) for i in range(n)])]
    cents = [(float(xs[order[int((j + 0.5) * n / k)]]), float(ys[order[int((j + 0.5) * n / k)]])) for j in range(k)]
    assign = [0] * n
    for it in range(8):
        for i in range(n):
            best = 0
            bd = None
            for j in range(k):
                dd = (xs[i] - cents[j][0]) ** 2 + (ys[i] - cents[j][1]) ** 2
                if bd is None or dd < bd:
                    bd = dd
                    best = j
            assign[i] = best
        newc = []
        for j in range(k):
            px = [xs[i] for i in range(n) if assign[i] == j]
            py = [ys[i] for i in range(n) if assign[i] == j]
            if px:
                newc.append((sum(px) / float(len(px)), sum(py) / float(len(py))))
            else:
                newc.append(cents[j])
        cents = newc
    parts = []
    for j in range(k):
        px = [xs[i] for i in range(n) if assign[i] == j]
        py = [ys[i] for i in range(n) if assign[i] == j]
        if px:
            parts.append({"xs": px, "ys": py, "n": len(px), "u": sum(px) / float(len(px)), "v": sum(py) / float(len(py)),
                          "box": (min(px), min(py), max(px), max(py))})
    return parts


def cube_dets(depth, P):
    blobs = top_blobs(depth, P, P["roi"])
    med = P["top_n"]
    out = []
    for bl in blobs:
        if bl["n"] < 0.35 * med:
            continue
        if bl["n"] > 1.8 * med:
            k = int(round(bl["n"] / float(med)))
            if k > 4:
                continue
            for part in kmeans_split(bl, max(2, k)):
                part["partial"] = bl.get("partial", False)
                out.append(part)
        else:
            out.append(bl)
    for d in out:
        xy = homog_apply(P["H"], d["u"], d["v"])
        d["x"] = xy[0]
        d["y"] = xy[1]
    return out


# ----------------------------------------------------------------------------- homography
def homog_fit(pairs):
    # pairs: [((u, v), (x, y))]; normalised DLT with h33 = 1
    n = len(pairs)
    if n < 4:
        return None
    mu = sum(p[0][0] for p in pairs) / n
    mv = sum(p[0][1] for p in pairs) / n
    su = max(1e-6, sum(abs(p[0][0] - mu) + abs(p[0][1] - mv) for p in pairs) / n)
    mx = sum(p[1][0] for p in pairs) / n
    my = sum(p[1][1] for p in pairs) / n
    sx = max(1e-9, sum(abs(p[1][0] - mx) + abs(p[1][1] - my) for p in pairs) / n)
    AtA = [[0.0] * 8 for i in range(8)]
    Atb = [0.0] * 8
    for (u, v), (x, y) in pairs:
        u = (u - mu) / su
        v = (v - mv) / su
        x = (x - mx) / sx
        y = (y - my) / sx
        for row, rhs in (([u, v, 1.0, 0.0, 0.0, 0.0, -u * x, -v * x], x), ([0.0, 0.0, 0.0, u, v, 1.0, -u * y, -v * y], y)):
            for i in range(8):
                Atb[i] += row[i] * rhs
                ri = row[i]
                if ri != 0.0:
                    for j in range(8):
                        AtA[i][j] += ri * row[j]
    sol = solve3(AtA, Atb)
    if sol is None:
        return None
    return {"h": sol, "mu": mu, "mv": mv, "su": su, "mx": mx, "my": my, "sx": sx}


def homog_apply(Hm, u, v):
    h = Hm["h"]
    un = (u - Hm["mu"]) / Hm["su"]
    vn = (v - Hm["mv"]) / Hm["su"]
    den = h[6] * un + h[7] * vn + 1.0
    if abs(den) < 1e-9:
        den = 1e-9
    xn = (h[0] * un + h[1] * vn + h[2]) / den
    yn = (h[3] * un + h[4] * vn + h[5]) / den
    return (xn * Hm["sx"] + Hm["mx"], yn * Hm["sx"] + Hm["my"])


def homog_inverse_point(Hm, x, y, guess):
    # Newton iterations on the forward map (small, well-conditioned)
    u, v = guess
    for it in range(12):
        fx, fy = homog_apply(Hm, u, v)
        ex = fx - x
        ey = fy - y
        if abs(ex) + abs(ey) < 1e-5:
            break
        e = 0.5
        ax, ay = homog_apply(Hm, u + e, v)
        bx, by = homog_apply(Hm, u, v + e)
        j11 = (ax - fx) / e
        j21 = (ay - fy) / e
        j12 = (bx - fx) / e
        j22 = (by - fy) / e
        det = j11 * j22 - j12 * j21
        if abs(det) < 1e-12:
            break
        du = (j22 * ex - j12 * ey) / det
        dv = (-j21 * ex + j11 * ey) / det
        u -= du
        v -= dv
    return (u, v)


COLOR = {"on": True, "w": 0.0004, "gate": 60.0}


def blob_color(rgb, xs, ys):
    n = len(xs)
    if n == 0:
        return None
    stp = 1 if n < 40 else 2
    r = g = b = 0.0
    c = 0
    for k in range(0, n, stp):
        px = rgb[ys[k]][xs[k]]
        r += px[0]
        g += px[1]
        b += px[2]
        c += 1
    return [r / c, g / c, b / c]


def col_dist(a, b):
    if a is None or b is None:
        return 0.0
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)





# ============================================================================= program
TICK_BUDGET = 1500
ctx = get_task_context()
language = ""
try:
    language = str(ctx.language)
except Exception:
    language = ""
report["language"] = language
log("language:", language)
try:
    log("controller:", str(cam_robomme.get_controller_metadata())[:500])
except Exception as exc:
    log("controller metadata failed", str(exc)[:200])
lang_low = language.lower()
final_press_wanted = ("button" in lang_low) and (("finally" in lang_low) or ("stop" in lang_low) or lang_low.count("press") >= 2)
first_press_wanted = ("button" in lang_low) or (language == "")
log("first press:", first_press_wanted, "final press:", final_press_wanted)

state0 = robot_state()
EMB = None
try:
    EMB = state0.embodiment
except Exception:
    EMB = None
BASE = state0.base_frame
home_pose = state0.end_effector_poses[ARM]
home_quat = tuple(float(v) for v in home_pose.quaternion_wxyz)
home_pos = tuple(float(v) for v in home_pose.position)
log("home pos", [round(v, 3) for v in home_pos], "quat", [round(v, 3) for v in home_quat], "frame", BASE, "emb", EMB)
finger_axis = qrot(home_quat, (0.0, 1.0, 0.0))
home_axis_angle = math.atan2(finger_axis[1], finger_axis[0])
g_open = gripper_now()
log("gripper open reading", g_open)

# ---------------------------------------------------------------- 1. perception at t = 0
rows0, depth0 = get_frame(True)
pixels_ok = rows0 is not None
img_h = len(rows0) if pixels_ok else 256
img_w = len(rows0[0]) if pixels_ok else 256
IMG["w"] = img_w
IMG["h"] = img_h
scale = img_w / 256.0
MAX_CUBE_SIDE = 30 * scale
log("pixels:", pixels_ok, "depth:", depth0 is not None)

text_cubes = []
for prompt in ("cube", "block"):
    for cand in seg_text(prompt):
        if cand["box"] is None or cand["score"] < 0.15:
            continue
        bw = cand["box"][2] - cand["box"][0]
        bh = cand["box"][3] - cand["box"][1]
        if bw < 3 * scale or bh < 3 * scale or bw > MAX_CUBE_SIDE or bh > MAX_CUBE_SIDE:
            continue
        cand["prompt"] = prompt
        text_cubes.append(cand)
    if len(text_cubes) >= 4:
        break
log("text cube candidates:", len(text_cubes))

white0 = white_components(rows0, int(6 * scale * scale)) if pixels_ok else []
white0 = [c for nn, i, c in sorted([(-c["n"], i, c) for i, c in enumerate(white0)])]
log("white blobs at t0:", [(c["n"], c["box"]) for c in white0[:4]])


def button_from_cand(cand):
    pts = cloud_points(cand["mask"])
    if len(pts) < 15:
        return None
    zs = [p[2] for p in pts]
    top = quantile(zs, 0.98)
    bottom = quantile(zs, 0.02)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    upper = [p for p in pts if p[2] > bottom + 0.6 * (top - bottom)]
    if len(upper) >= 5 and top - bottom > 0.008:
        ux = sum(p[0] for p in upper) / len(upper)
        uy = sum(p[1] for p in upper) / len(upper)
    else:
        ux = (quantile(xs, 0.02) + quantile(xs, 0.98)) / 2.0
        uy = (quantile(ys, 0.02) + quantile(ys, 0.98)) / 2.0
    return {"x": ux, "y": uy, "top": top, "bottom": bottom, "n": len(pts)}


button = None
button_box = None
btn_cands = []
for prompt in ("button", "white button", "push button"):
    for cand in seg_text(prompt):
        if cand["box"] is None:
            continue
        cand["prompt"] = prompt
        btn_cands.append(cand)
    if btn_cands:
        break
chosen = None
# preferred: a SAM 'button' candidate that contains one of the white blobs (the button base is white)
for wb in white0:
    c = best_cand_containing(btn_cands, wb["center"], 3 * scale, 60 * scale)
    if c is not None:
        bb = button_from_cand(c)
        if bb is not None and bb["top"] - bb["bottom"] > 0.006:
            chosen = c
            button = bb
            button_box = c["box"]
            break
if button is not None:
    log("button via '%s':" % chosen.get("prompt"), {k: round(v, 4) for k, v in button.items()})


def button_fallback(topz):
    """No SAM button overlapping white: try SAM candidates by score, then white blobs by point prompt."""
    def cube_like(bb):
        return topz is not None and abs(bb["top"] - topz) < 0.004
    ranked = [c for sc, i, c in sorted([(-c["score"], i, c) for i, c in enumerate(btn_cands)])]
    for c in ranked:
        bb = button_from_cand(c)
        if bb is not None and bb["top"] - bb["bottom"] > 0.006 and not cube_like(bb):
            return c, bb
    for wb in white0[:5]:
        wc = wb["center"]
        for c in seg_point(wc[0], wc[1]):
            if c["box"] is None or not inside(wc, c["box"], 3 * scale):
                continue
            bb = button_from_cand(c)
            if bb is not None and bb["top"] - bb["bottom"] > 0.006 and not cube_like(bb):
                c["prompt"] = "point:white"
                return c, bb
    for c in ranked:
        bb = button_from_cand(c)
        if bb is not None:
            return c, bb
    return None, None


# ---------------------------------------------------------------- 2. depth tracking setup
P = None
setup_err = ""
blobs0 = []
TOPZ = 0.04
EDGE = 0.04
HEIGHT = 0.04
try:
    if depth0 is not None and len(depth0) == img_h and len(depth0[0]) == img_w:
        tf = fit_table(depth0)
        if tf is None:
            setup_err = "table fit failed"
        else:
            P = {"coef": tf["coef"]}
            log("table plane fit frac %.3f" % tf["frac"])
            full = (0, 0, img_w - 1, img_h - 1)
            hm = height_map_region(depth0, P["coef"], full)
            # cube-top height: histogram mode of elevated pixels inside SAM cube boxes (fallback: everywhere)
            vals = []
            for cand in text_cubes:
                bi = box_int(cand["box"])
                for y in range(max(0, bi[1]), min(img_h - 1, bi[3]) + 1):
                    for x in range(max(0, bi[0]), min(img_w - 1, bi[2]) + 1):
                        if hm[y][x] > 0.01:
                            vals.append(hm[y][x])
            if len(vals) < 50:
                vals = [hm[y][x] for y in range(0, img_h, 2) for x in range(0, img_w, 2) if hm[y][x] > 0.01]
            if len(vals) >= 30:
                hist = {}
                for v in vals:
                    k = int(v / 0.002)
                    hist[k] = hist.get(k, 0) + 1
                best_k = None
                for k in hist:
                    c3 = hist.get(k - 1, 0) + hist[k] + hist.get(k + 1, 0)
                    if best_k is None or c3 > best_k[0]:
                        best_k = (c3, k)
                P["htop"] = (best_k[1] + 0.5) * 0.002
                sel = [v for v in vals if abs(v - P["htop"]) < 0.004]
                if sel:
                    P["htop"] = sum(sel) / len(sel)
                log("cube-top height ratio %.4f from %d px" % (P["htop"], len(vals)))
                blobs0 = top_blobs(depth0, P, full)
                blobs0 = [b for b in blobs0 if b["n"] >= int(12 * scale * scale)]
                sizes = sorted([b["n"] for b in blobs0])
                if len(sizes) >= 3:
                    P["top_n"] = sizes[len(sizes) // 2]
                    blobs0 = [b for b in blobs0 if 0.35 * P["top_n"] <= b["n"] <= 3.5 * P["top_n"]]
                    if button is not None and button_box is not None:
                        blobs0 = [b for b in blobs0 if not inside((b["u"], b["v"]), button_box, 1)]
                    log("top blobs at t0:", len(blobs0), "median px", P["top_n"])
                else:
                    setup_err = "too few top blobs"
            else:
                setup_err = "no elevated pixels"
    else:
        setup_err = "no depth"

    cube_geos = []
    pairs = []
    if P is not None and not setup_err:
        # split merged top blobs, then 3D correspondences for the homography
        split0 = []
        for b in blobs0:
            if b["n"] > 1.8 * P["top_n"]:
                k = int(round(b["n"] / float(P["top_n"])))
                if 2 <= k <= 4:
                    split0.extend(kmeans_split(b, k))
                continue
            split0.append(b)
        blobs0 = split0
        for b in blobs0:
            cand = best_cand_containing(text_cubes, (b["u"], b["v"]), 1, MAX_CUBE_SIDE)
            g = None
            if cand is not None:
                if "geo" not in cand:
                    cand["geo"] = cube_geometry(cloud_points(cand["mask"]))
                if valid_cube_geo(cand["geo"]):
                    g = cand["geo"]
            if g is None:
                pc = cube_from_point(b["u"], b["v"], MAX_CUBE_SIDE)
                if pc is not None:
                    g = pc["geo"]
            b["geo"] = g
            if g is not None:
                cube_geos.append(g)
        if len(cube_geos) >= 4:
            tops = sorted([g["top"] for g in cube_geos])
            TOPZ = tops[len(tops) // 2]
            edges = sorted([g["edge"] for g in cube_geos])
            EDGE = edges[len(edges) // 2]
            hts = sorted([g["top"] - g["bottom"] for g in cube_geos])
            HEIGHT = hts[len(hts) // 2]
            for b in blobs0:
                g = b["geo"]
                if g is not None and abs(g["top"] - TOPZ) < 0.008:
                    pairs.append(((b["u"], b["v"]), (g["x"], g["y"])))
            Hm = None
            for it in range(3):
                Hm = homog_fit(pairs)
                if Hm is None:
                    break
                res = []
                for (uv, xy) in pairs:
                    px, py = homog_apply(Hm, uv[0], uv[1])
                    res.append(math.sqrt((px - xy[0]) ** 2 + (py - xy[1]) ** 2))
                rs = sorted(res)
                med = rs[len(rs) // 2]
                log("homography it %d: %d pairs, median resid %.4f max %.4f" % (it, len(pairs), med, rs[-1]))
                keep = [pairs[i] for i in range(len(pairs)) if res[i] < max(0.012, 3.0 * med)]
                if len(keep) == len(pairs):
                    break
                pairs = keep
            if Hm is None or len(pairs) < 5:
                setup_err = "homography failed"
            else:
                P["H"] = Hm
                rs = []
                for (uv, xy) in pairs:
                    px, py = homog_apply(Hm, uv[0], uv[1])
                    rs.append(math.sqrt((px - xy[0]) ** 2 + (py - xy[1]) ** 2))
                rs.sort()
                if rs[len(rs) // 2] > 0.01:
                    setup_err = "homography residual too large"
                log("cube top z %.4f edge %.4f height %.4f" % (TOPZ, EDGE, HEIGHT))
        else:
            setup_err = "too few cube geometries (%d)" % len(cube_geos)
except Exception as exc:
    setup_err = "setup exception: " + str(exc)[:200]

TRACK_OK = P is not None and not setup_err
rejected_button = None
if button is not None and cube_geos and abs(button["top"] - TOPZ) < 0.004 and button["top"] - button["bottom"] < 1.2 * HEIGHT:
    log("SAM button candidate looks like a cube (top %.3f); searching again" % button["top"])
    btn_cands = [c for c in btn_cands if c is not chosen]
    rejected_button = (chosen, button)
    button = None
if button is None:
    try:
        chosen, button = button_fallback(TOPZ if cube_geos else None)
        if chosen is not None:
            button_box = chosen["box"]
    except Exception as exc:
        log("button fallback failed:", str(exc)[:200])
if button is None and rejected_button is not None:
    # nothing better found: the rejected candidate is still the most likely button
    log("no alternative button; using the rejected SAM candidate")
    chosen, button = rejected_button
    button_box = chosen["box"] if chosen is not None else None
if button is not None:
    log("button:", {k: round(v, 4) for k, v in button.items()})
else:
    log("button NOT localized")
log("tracking setup:", "OK" if TRACK_OK else ("FAILED: " + setup_err))
report["tracking"] = "ok" if TRACK_OK else setup_err

# ---------------------------------------------------------------- tracker
TR = {"tracks": [], "last_motion": -1000, "swap_starts": [], "swap_ends": [], "in_swap": False,
      "moving_now": 0, "frames": 0, "fail": 0}

try:
    if TRACK_OK:
        us = [b["box"][0] for b in blobs0] + [b["box"][2] for b in blobs0]
        vs = [b["box"][1] for b in blobs0] + [b["box"][3] for b in blobs0]
        m = int(28 * scale)
        P["roi"] = (max(0, min(us) - m), max(0, min(vs) - m), min(img_w - 1, max(us) + m), min(img_h - 1, max(vs) + m))
        log("tracking roi", P["roi"])
        for i, b in enumerate(blobs0):
            x, y = homog_apply(P["H"], b["u"], b["v"])
            TR["tracks"].append({"id": i, "x": x, "y": y, "u": b["u"], "v": b["v"], "box": b["box"], "hl": False, "done": False,
                                 "inhand": False, "seen": 0, "moved": -1000, "xs": b["xs"], "ys": b["ys"], "attempts": 0,
                                 "rx": x, "ry": y, "still": 3, "xs0": list(b["xs"]), "ys0": list(b["ys"]), "u0": b["u"], "v0": b["v"],
                             "col": blob_color(rows0, b["xs"], b["ys"]) if pixels_ok else None})
except Exception as exc:
    log("track init failed:", str(exc)[:200])
    TRACK_OK = False

def eef_now():
    p = ee_pose_now()
    return [float(v) for v in p.position]


def track_update():
    """Read the front depth, detect cube tops and advance the tracks.  Never advances time."""
    if not TRACK_OK:
        return
    t = STATE["ticks"]
    want_rgb = COLOR["on"] and (TR["in_swap"] or t - TR["last_motion"] < 8 or t % 10 == 0)
    rgb, depth = get_frame(want_rgb)
    if depth is None:
        TR["fail"] += 1
        return
    try:
        dets = cube_dets(depth, P)
    except Exception as exc:
        TR["fail"] += 1
        if TR["fail"] < 5:
            log("cube_dets failed:", str(exc)[:200])
        return
    TR["frames"] += 1
    if rgb is not None and len(rgb) == len(depth):
        for d in dets:
            d["col"] = blob_color(rgb, d["xs"], d["ys"])
    e = eef_now()
    holding = False
    for tr in TR["tracks"]:
        if tr["inhand"]:
            holding = True
    usable = []
    for d in dets:
        # while a cube is in the gripper its top face rides along with the end-effector
        if holding and math.sqrt((d["x"] - e[0]) ** 2 + (d["y"] - e[1]) ** 2) < 0.04:
            continue
        usable.append(d)
    full_n = 0.6 * P["top_n"]
    tracks = TR["tracks"]
    cand = []
    for ti, tr in enumerate(tracks):
        if tr["inhand"]:
            continue
        gate = 0.035 + 0.012 * min(6, t - tr["seen"])
        for di, d in enumerate(usable):
            dd = math.sqrt((d["x"] - tr["x"]) ** 2 + (d["y"] - tr["y"]) ** 2)
            if d.get("partial") and dd > 0.015:
                continue
            if dd < gate:
                cand.append((dd + COLOR["w"] * col_dist(tr.get("col"), d.get("col")), ti, di))
    cand.sort()
    ut = {}
    ud = {}
    moving = 0
    strong = 0

    def accept(tr, d):
        prevx = tr["x"]
        prevy = tr["y"]
        tr["x"] = d["x"]
        tr["y"] = d["y"]
        tr["u"] = d["u"]
        tr["v"] = d["v"]
        tr["box"] = d["box"]
        tr["xs"] = d["xs"]
        tr["ys"] = d["ys"]
        tr["seen"] = t
        if d.get("col") is not None and d["n"] >= full_n and not d.get("partial"):
            if tr.get("col") is None:
                tr["col"] = d["col"]
            else:
                tr["col"] = [0.85 * tr["col"][k] + 0.15 * d["col"][k] for k in range(3)]
        disp = math.sqrt((d["x"] - tr["rx"]) ** 2 + (d["y"] - tr["ry"]) ** 2)
        step_d = math.sqrt((d["x"] - prevx) ** 2 + (d["y"] - prevy) ** 2)
        if step_d < 0.004 and d["n"] >= full_n and not d.get("partial"):
            tr["still"] += 1
        else:
            tr["still"] = 0
        if tr["still"] >= 3:
            tr["rx"] = d["x"]
            tr["ry"] = d["y"]
        return disp, d["n"] >= full_n

    for dd, ti, di in cand:
        if ti in ut or di in ud:
            continue
        ut[ti] = True
        ud[di] = True
        tr = tracks[ti]
        disp, full = accept(tr, usable[di])
        near_arm = math.sqrt((tr["x"] - e[0]) ** 2 + (tr["y"] - e[1]) ** 2) < 0.08 and e[2] < TOPZ + 0.12
        if usable[di].get("partial"):
            near_arm = True
        if not near_arm:
            if full and disp > 0.012:
                moving += 1
                tr["moved"] = t
            if disp > 0.03:
                strong += 1
                tr["moved"] = t
    # re-acquire lost tracks with unexplained detections (large jumps only while things are moving)
    active = TR["in_swap"] or (t - TR["last_motion"] < 10) or moving >= 2
    free = []
    for di in range(len(usable)):
        if di in ud:
            continue
        d = usable[di]
        if d["n"] < full_n or d.get("partial"):
            continue
        clash = False
        for tj in ut:
            tr = tracks[tj]
            if math.sqrt((tr["x"] - d["x"]) ** 2 + (tr["y"] - d["y"]) ** 2) < 0.03:
                clash = True
                break
        if not clash:
            free.append(di)
    lost = [ti for ti in range(len(tracks)) if ti not in ut and not tracks[ti]["inhand"] and t - tracks[ti]["seen"] >= 2]
    if free and lost:
        cand2 = []
        for di in free:
            d = usable[di]
            for ti in lost:
                tr = tracks[ti]
                # wide gate while things move, or for a track that went unseen through a rearrangement
                gate2 = 0.3 if (active or tr["seen"] < TR["last_motion"]) else 0.06
                dd = math.sqrt((d["x"] - tr["x"]) ** 2 + (d["y"] - tr["y"]) ** 2)
                cd = col_dist(tr.get("col"), d.get("col"))
                if dd < gate2 and (dd < 0.03 or cd < COLOR["gate"]):
                    cand2.append((dd + 2.0 * COLOR["w"] * cd, ti, di, dd))
        cand2.sort()
        for cost, ti, di, dd in cand2:
            if ti in ut or di in ud:
                continue
            ut[ti] = True
            ud[di] = True
            tr = tracks[ti]
            if dd > 0.02:
                log("t=%d reacquired track %d after %d ticks, jump %.3f" % (t, tr["id"], t - tr["seen"], dd))
            accept(tr, usable[di])
            if dd > 0.02:
                tr["moved"] = t
    TR["moving_now"] = moving + strong
    if moving >= 2 or strong >= 1:
        if t - TR["last_motion"] > 12:
            TR["swap_starts"].append(t)
            log("t=%d motion start (%d moving, %d strong)" % (t, moving, strong))
        TR["last_motion"] = t
        TR["in_swap"] = True
    elif TR["in_swap"] and t - TR["last_motion"] >= 3:
        TR["in_swap"] = False
        TR["swap_ends"].append(t)
        log("t=%d motion end" % t)


def swap_period():
    st = TR["swap_starts"]
    gaps = [st[i + 1] - st[i] for i in range(len(st) - 1) if st[i + 1] - st[i] >= 50]
    if not gaps:
        return None
    gaps.sort()
    return gaps[len(gaps) // 2]


def ticks_to_next_swap():
    """Conservative estimate of ticks until the next rearrangement starts (None = unknown)."""
    if TR["in_swap"]:
        return 0
    st = TR["swap_starts"]
    if not st:
        return None
    per = swap_period()
    if per is None:
        per = 72
    nxt = st[-1] + per
    t = STATE["ticks"]
    while nxt < t - 8:
        nxt += per
    return nxt - t


# ---------------------------------------------------------------- executor (one tick at a time, observing every tick)
GRIP = {"target": 1.0}
EXEC = {"mode": "step", "warned": False}


def joint_list(v):
    try:
        return [float(a) for a in v]
    except Exception:
        pass
    try:
        return [float(a) for a in v[ARM]]
    except Exception:
        return None


def ik_solve(pos, quat):
    pose = make_pose(pos, quat)
    seed = joints_now()
    res = None
    for attempt in range(2):
        try:
            if attempt == 0:
                res = solve_ik(pose, seed_joints=seed)
            else:
                res = solve_ik(pose)
        except Exception as exc:
            res = None
            if attempt == 1:
                log("solve_ik raised", str(exc)[:200])
        if res is None:
            continue
        ok = True
        try:
            ok = bool(res.ok)
        except Exception:
            ok = True
        if not ok:
            continue
        q = None
        for k in range(5):
            try:
                if k == 0:
                    q = joint_list(res.joint_positions)
                elif k == 1:
                    q = joint_list(res.solution)
                elif k == 2:
                    q = joint_list(res.joints)
                elif k == 3:
                    q = joint_list(res.joint_solution)
                else:
                    q = joint_list(res.q)
            except Exception:
                q = None
            if q is not None and len(q) >= 7:
                return q[:7]
        if not EXEC.get("ik_attr_warned"):
            EXEC["ik_attr_warned"] = True
            log("IK result without a recognised joint field:", str(res)[:300])
    # last resort: a planned trajectory's final waypoint
    try:
        pr = plan_motion(pose)
        if bool(pr.ok):
            traj = pr.trajectory
            wps = None
            try:
                wps = traj.joint_positions
            except Exception:
                wps = None
            if wps is not None and len(wps) > 0:
                q = joint_list(wps[len(wps) - 1])
                if q is not None and len(q) >= 7:
                    return q[:7]
    except Exception as exc:
        if not EXEC.get("plan_warned"):
            EXEC["plan_warned"] = True
            log("plan_motion fallback failed:", str(exc)[:200])
    return None


def tick(q):
    """Advance exactly one control tick toward joint target q, then observe."""
    if STATE["terminated"]:
        return False
    try:
        try:
            cmd = ArmCommand("joint_position", list(q)[:7], gripper_position=GRIP["target"], embodiment=EMB)
        except Exception:
            cmd = ArmCommand("joint_position", list(q)[:7], gripper_position=GRIP["target"])
        res = step(RobotAction(arms={ARM: cmd}))
    except Exception as exc:
        log("step failed:", str(exc)[:300])
        EXEC["mode"] = "blind"
        return False
    STATE["ticks"] += 1
    try:
        if bool(res.terminated) or bool(res.truncated):
            STATE["terminated"] = True
    except Exception:
        pass
    if STATE["ticks"] >= TICK_BUDGET:
        STATE["terminated"] = True
    track_update()
    return True


def wait_ticks(n):
    q = joints_now()
    for i in range(n):
        if STATE["terminated"] or EXEC["mode"] != "step":
            break
        tick(q)
    if EXEC["mode"] != "step" and not STATE["terminated"]:
        hold(n, GRIP["target"])
        track_update()


def drive_to(pos, quat, label, vmax=0.035, tol=0.012, abort_fn=None):
    """Joint-interpolated motion to a TCP pose, one observed tick at a time."""
    if STATE["terminated"]:
        return "terminated"
    if EXEC["mode"] == "step":
        qg = ik_solve(pos, quat)
        if qg is not None:
            q0 = joints_now()
            dmax = max(abs(qg[i] - q0[i]) for i in range(7))
            n = max(2, int(math.ceil(1.5708 * dmax / vmax)))
            for i in range(1, n + 1):
                s = 0.5 - 0.5 * math.cos(math.pi * i / float(n))
                q = [q0[j] + s * (qg[j] - q0[j]) for j in range(7)]
                if not tick(q):
                    break
                if abort_fn is not None and abort_fn():
                    log("[%s] aborted at tick %d" % (label, STATE["ticks"]))
                    return "abort"
            if EXEC["mode"] == "step":
                for k in range(14):
                    if STATE["terminated"]:
                        break
                    qm = joints_now()
                    if max(abs(qm[j] - qg[j]) for j in range(7)) < tol:
                        break
                    tick(qg)
                    if abort_fn is not None and abort_fn():
                        return "abort"
                return "ok"
        else:
            if not EXEC["warned"]:
                log("[%s] IK failed; using move_to_pose" % label)
                EXEC["warned"] = True
    ok = move(pos, quat, label, tolerance=0.01, max_steps=250)
    track_update()
    return "ok" if ok else "fail"


def set_grip(open_it, label, max_ticks=14):
    GRIP["target"] = 1.0 if open_it else 0.0
    if EXEC["mode"] == "step":
        q = joints_now()
        prev = gripper_now()
        n = 0
        stable = 0
        for i in range(max_ticks):
            if STATE["terminated"] or not tick(q):
                break
            n += 1
            g = gripper_now()
            if g is not None and prev is not None and abs(g - prev) < 0.002 * max(1.0, abs(g_open or 1.0)):
                stable += 1
            else:
                stable = 0
            prev = g
            if n >= 5 and stable >= 2:
                break
        if EXEC["mode"] == "step":
            return
    gripper_cmd(open_it, label)
    track_update()



# ---------------------------------------------------------------- 3. wait for the highlight discs (arm parked, observing)
def holes_from_disc_mask(D):
    R = int(round(15 * scale))
    holes = find_holes(D, R, int(10 * scale * scale), int(500 * scale * scale))
    log("holes:", [(h["n"], h["box"], h["rep"], h["ring"]) for h in holes])
    return [h for h in holes if h["ring_min"] >= 0.15]


D_best = None
D_from_t0 = False
det_tick = None
holes = []
try:
    if pixels_ok:
        min_disc_px = int(100 * scale * scale)
        dbox = P["roi"] if TRACK_OK else None
        q_park = joints_now()
        found_at = None
        for i in range(80):
            if STATE["terminated"]:
                break
            if TRACK_OK and EXEC["mode"] == "step":
                tick(q_park)
            else:
                hold(1, 1.0)
            rows = None
            if found_at is None or STATE["ticks"] >= found_at + 2:
                rows, dd = get_frame(True)
            if rows is None:
                continue
            D, n = disc_mask(rows, rows0, dbox)
            if found_at is None:
                if n >= min_disc_px:
                    found_at = STATE["ticks"]
                    D_best = D
                    log("t=%d discs appeared: %d new-white px" % (STATE["ticks"], n))
                    continue
                # discs that were already showing at t0 and have now gone
                Dr, nr = disc_mask(rows0, rows, dbox)
                if nr >= min_disc_px:
                    log("t=%d white present at t0 has vanished: %d px (discs were up at t0)" % (STATE["ticks"], nr))
                    D_best = Dr
                    D_from_t0 = True
                    det_tick = 0
                    break
            else:
                # second look two ticks later; keep the richer mask
                cnt_prev = sum(1 for row in D_best for v in row if v)
                if n >= cnt_prev:
                    D_best = D
                det_tick = STATE["ticks"]
                if not holes_from_disc_mask(D_best):
                    log("t=%d new white without disc-shaped holes; still waiting" % STATE["ticks"])
                    D_best = None
                    found_at = None
                    continue
                break
        if D_best is None and not STATE["terminated"]:
            frames = video_frames()
            best_n = 0
            for fr in frames:
                D, n = disc_mask(fr, rows0)
                if n > best_n:
                    best_n = n
                    D_best = D
            log("conditioning-video disc px:", best_n)
            if best_n < min_disc_px:
                D_best = None
            else:
                det_tick = -1
except Exception as exc:
    log("highlight wait failed:", str(exc)[:300])

highlighted_static = []
try:
    if D_best is not None:
        holes = holes_from_disc_mask(D_best)
        for hole in holes:
            u, v = hole["rep"]
            if TRACK_OK:
                # the track whose top face sits in / just above the hole
                best = None
                hx0, hy0, hx1, hy1 = hole["box"]
                for tr in TR["tracks"]:
                    cnt = 0
                    txs = tr["xs0"] if D_from_t0 else tr["xs"]
                    tys = tr["ys0"] if D_from_t0 else tr["ys"]
                    tu = tr["u0"] if D_from_t0 else tr["u"]
                    tv = tr["v0"] if D_from_t0 else tr["v"]
                    for k in range(len(txs)):
                        if hx0 - 2 <= txs[k] <= hx1 + 2 and hy0 - 4 <= tys[k] <= hy1 + 2:
                            cnt += 1
                    dpx = math.sqrt((tu - u) ** 2 + (tv - v) ** 2)
                    score = cnt - 0.5 * dpx
                    if (cnt > 0 or dpx < 10 * scale) and (best is None or score > best[0]):
                        best = (score, tr, cnt, dpx)
                if best is not None:
                    if best[1]["hl"]:
                        log("  hole", hole["box"], "-> track", best[1]["id"], "already highlighted")
                    else:
                        best[1]["hl"] = True
                        log("  hole", hole["box"], "-> track %d (overlap %d px, %.1f px away) xy=(%.3f,%.3f)" % (best[1]["id"], best[2], best[3], best[1]["x"], best[1]["y"]))
                else:
                    # a highlighted cube the depth blobs missed: start a track from a SAM point prompt
                    pc = cube_from_point(u, v, MAX_CUBE_SIDE)
                    if pc is not None and abs(pc["geo"]["top"] - TOPZ) < 0.012:
                        g = pc["geo"]
                        ntr = {"id": len(TR["tracks"]), "x": g["x"], "y": g["y"], "u": u, "v": v, "box": hole["box"], "hl": True,
                               "done": False, "inhand": False, "seen": STATE["ticks"], "moved": -1000, "xs": [], "ys": [],
                               "attempts": 0, "rx": g["x"], "ry": g["y"], "still": 3, "xs0": [], "ys0": [], "u0": u, "v0": v}
                        TR["tracks"].append(ntr)
                        log("  hole", hole["box"], "matched no track; new track %d at (%.3f,%.3f)" % (ntr["id"], g["x"], g["y"]))
                    else:
                        log("  hole", hole["box"], "matched no track")
            else:
                cand = best_cand_containing(text_cubes, (u, v), 1, MAX_CUBE_SIDE)
                geo = None
                if cand is not None:
                    if "geo" not in cand:
                        cand["geo"] = cube_geometry(cloud_points(cand["mask"]))
                    if valid_cube_geo(cand["geo"]):
                        geo = cand["geo"]
                if geo is None:
                    pc = cube_from_point(u, v, MAX_CUBE_SIDE)
                    if pc is not None:
                        geo = pc["geo"]
                if geo is not None:
                    dup = False
                    for o in highlighted_static:
                        if math.sqrt((o["x"] - geo["x"]) ** 2 + (o["y"] - geo["y"]) ** 2) < 0.02:
                            dup = True
                    if not dup:
                        highlighted_static.append(geo)
except Exception as exc:
    log("highlight mapping failed:", str(exc)[:300])

if TRACK_OK:
    n_hl = len([tr for tr in TR["tracks"] if tr["hl"]])
    log("highlighted tracks:", [(tr["id"], round(tr["x"], 3), round(tr["y"], 3)) for tr in TR["tracks"] if tr["hl"]])
    report["highlighted"] = n_hl
else:
    log("highlighted (static):", [(round(g["x"], 3), round(g["y"], 3)) for g in highlighted_static])
    report["highlighted"] = len(highlighted_static)

try:
    # keep the arm parked and watch the first rearrangement (unoccluded view)
    if TRACK_OK and EXEC["mode"] == "step" and not STATE["terminated"]:
        q_park = joints_now()
        t_start = STATE["ticks"]
        seen_motion = False
        while STATE["ticks"] - t_start < 95 and not STATE["terminated"]:
            tick(q_park)
            if TR["swap_starts"]:
                seen_motion = True
            if seen_motion and not TR["in_swap"] and STATE["ticks"] - TR["last_motion"] >= 5:
                break
        log("parked watch ended t=%d swaps=%s ends=%s" % (STATE["ticks"], TR["swap_starts"], TR["swap_ends"]))
except Exception as exc:
    log("parked watch failed:", str(exc)[:300])

# ---------------------------------------------------------------- 4. button presses
def wait_quiet(need, label, max_wait=170):
    """Hold still (observing) until no rearrangement is expected for `need` ticks."""
    waited = 0
    per = swap_period()
    while not STATE["terminated"] and waited < max_wait and TRACK_OK:
        nx = ticks_to_next_swap()
        if TR["in_swap"] or (nx is not None and -8 < nx < need):
            wait_ticks(2)
            waited += 2
            # never wait beyond ~1.5 periods for a window that does not come: go and rely on the abort check
            if per is not None and waited > 1.5 * per and not TR["in_swap"]:
                break
            continue
        break
    if waited:
        log("  [%s] waited %d ticks for a quiet window (t=%d)" % (label, waited, STATE["ticks"]))
    return waited


def press_button(label):
    if button is None:
        log("button not found; cannot press (%s)" % label)
        return False
    high = (button["x"], button["y"], button["top"] + HIGH_DZ)
    drive_to(high, home_quat, "above-button-" + label, vmax=0.045, tol=0.02)
    set_grip(False, "close-for-press-" + label, max_ticks=10)
    wait_quiet(34, "press-" + label)
    drive_to((button["x"], button["y"], button["top"] - 0.012), home_quat, "press-" + label, vmax=0.035, tol=0.006)
    wait_ticks(2)
    drive_to(high, home_quat, "lift-from-button-" + label, vmax=0.045, tol=0.03)
    log("pressed button (%s) t=%d" % (label, STATE["ticks"]))
    return True


HIGH_DZ = 0.13


if first_press_wanted:
    try:
        press_button("first")
    except Exception as exc:
        log("first press failed:", str(exc)[:300])
report["button"] = (round(button["x"], 3), round(button["y"], 3), round(button["top"], 3)) if button else None


# ---------------------------------------------------------------- 5. pick each highlighted cube (tracked), put it back
def yaw_of_track(tr):
    if not TRACK_OK or not tr.get("xs"):
        return 0.0
    pts = []
    for k in range(len(tr["xs"])):
        pts.append(homog_apply(P["H"], tr["xs"][k], tr["ys"][k]))
    if len(pts) < 6:
        return 0.0
    yaw, eu, ev = min_area_yaw(pts)
    return yaw


def grasp_quat_xy(x, y, yaw, others):
    geo = {"x": x, "y": y, "yaw": yaw}
    return grasp_quat(geo, others)


def uncertain(tr):
    return STATE["ticks"] - tr["seen"] > 3 and TR["last_motion"] >= tr["seen"]


def choose_target():
    e = eef_now()
    best = None
    for tr in TR["tracks"]:
        if not tr["hl"] or tr["done"] or tr["attempts"] >= 3:
            continue
        d = math.sqrt((tr["x"] - e[0]) ** 2 + (tr["y"] - e[1]) ** 2)
        key = (1 if uncertain(tr) else 0, d)
        if best is None or key < best[0]:
            best = (key, tr)
    return best[1] if best is not None else None


GRASP_T = {"max": 0}


def run_tracked_picks():
    picked = 0
    gz = max(TOPZ - 0.5 * min(max(EDGE, HEIGHT), 0.06), TOPZ - 0.03)
    gz = min(gz, TOPZ - 0.012)
    set_grip(True, "open-before-cubes", max_ticks=10)
    guard = 0
    while not STATE["terminated"] and guard < 40:
        guard += 1
        if STATE["ticks"] > TICK_BUDGET - 170:
            log("tick budget nearly spent; stopping picks at t=%d" % STATE["ticks"])
            break
        tr = choose_target()
        if tr is None:
            break
        # wait high (unoccluded view of the whole table) unless time is short
        wait_dz = HIGH_DZ if STATE["ticks"] < TICK_BUDGET - 450 else 0.08
        tx, ty = tr["x"], tr["y"]
        others = [{"x": o["x"], "y": o["y"]} for o in TR["tracks"] if o is not tr]
        quat, dyaw, clr = grasp_quat_xy(tx, ty, yaw_of_track(tr), others)
        log("target track %d at (%.3f,%.3f) t=%d stale=%d dyaw=%.0f clr=%.3f" % (tr["id"], tx, ty, STATE["ticks"], STATE["ticks"] - tr["seen"], math.degrees(dyaw), clr))
        drive_to((tx, ty, TOPZ + wait_dz), quat, "hover-%d" % tr["id"], vmax=0.045, tol=0.03)
        if STATE["terminated"]:
            break
        if math.sqrt((tr["x"] - tx) ** 2 + (tr["y"] - ty) ** 2) > 0.012:
            log("  target moved during transit to (%.3f,%.3f); re-aiming" % (tr["x"], tr["y"]))
            continue
        need = max(40, GRASP_T["max"] + 6)
        wait_quiet(need, "grasp-%d" % tr["id"])
        if math.sqrt((tr["x"] - tx) ** 2 + (tr["y"] - ty) ** 2) > 0.012:
            log("  target moved while waiting to (%.3f,%.3f); re-aiming" % (tr["x"], tr["y"]))
            continue
        if uncertain(tr):
            tr["peeks"] = tr.get("peeks", 0) + 1
            if tr["peeks"] <= 2:
                log("  target unseen for %d ticks with motion since; looking again" % (STATE["ticks"] - tr["seen"]))
                wait_ticks(3)
                continue
            log("  target still unseen; best guess at its last position (%.3f,%.3f)" % (tr["x"], tr["y"]))
            tr["peeks"] = 0
        tx, ty = tr["x"], tr["y"]
        quat, dyaw, clr = grasp_quat_xy(tx, ty, yaw_of_track(tr), others)

        def target_moved():
            dd = math.sqrt((tr["x"] - tx) ** 2 + (tr["y"] - ty) ** 2)
            if dd > 0.025 and STATE["ticks"] - tr["seen"] <= 1:
                return True
            # a rearrangement is under way: abort if the target shifts or we cannot see it
            if TR["in_swap"] and (STATE["ticks"] - tr["seen"] >= 2 or dd > 0.012):
                return True
            return False

        t_desc = STATE["ticks"]
        r = drive_to((tx, ty, gz), quat, "descend-%d" % tr["id"], vmax=0.04, tol=0.008, abort_fn=target_moved)
        if r == "abort":
            drive_to((tx, ty, TOPZ + wait_dz), quat, "abort-up-%d" % tr["id"], vmax=0.045, tol=0.03)
            continue
        tr["inhand"] = True
        set_grip(False, "grasp-%d" % tr["id"], max_ticks=14)
        GRASP_T["max"] = max(GRASP_T["max"], STATE["ticks"] - t_desc + 4)
        g_closed = gripper_now()
        drive_to((tx, ty, gz + 0.055), quat, "lift-%d" % tr["id"], vmax=0.035, tol=0.015)
        g_lift = gripper_now()
        held = True
        if g_open is not None and g_open > 0 and g_lift is not None and g_lift < 0.15 * g_open:
            held = False
        log("  gripper closed %s lifted %s held=%s t=%d" % (g_closed, g_lift, held, STATE["ticks"]))
        if STATE["terminated"]:
            tr["done"] = True
            picked += 1
            break
        tr["attempts"] += 1
        if held:
            tr["done"] = True
            picked += 1
        # put it back down where it came from, let go and get out of the camera's way
        drive_to((tx, ty, gz + 0.004), quat, "place-%d" % tr["id"], vmax=0.035, tol=0.012)
        set_grip(True, "release-%d" % tr["id"], max_ticks=8)
        tr["inhand"] = False
        tr["x"], tr["y"] = tx, ty
        tr["rx"], tr["ry"] = tx, ty
        tr["seen"] = STATE["ticks"]
        drive_to((tx, ty, gz + 0.06), quat, "retreat-%d" % tr["id"], vmax=0.04, tol=0.03)
    return picked


def run_static_picks(geos):
    picked = 0
    gripper_cmd(True, "open-before-cubes")
    for idx, geo in enumerate(geos):
        if STATE["terminated"] or STATE["ticks"] > TICK_BUDGET - 250:
            break
        others = [g for g in geos if g is not geo]
        quat, dyaw, clearance = grasp_quat(geo, others)
        height = geo["top"] - geo["bottom"]
        grasp_z = min(max(geo["bottom"] + 0.5 * height, geo["top"] - 0.03), geo["top"] - 0.012)
        hover_z = geo["top"] + 0.06
        move((geo["x"], geo["y"], hover_z), quat, "hover-%d" % idx, tolerance=0.012)
        move((geo["x"], geo["y"], grasp_z), quat, "descend-%d" % idx, tolerance=0.006, max_steps=150)
        gripper_cmd(False, "grasp-%d" % idx)
        move((geo["x"], geo["y"], grasp_z + 0.06), quat, "lift-%d" % idx, tolerance=0.012)
        picked += 1
        move((geo["x"], geo["y"], grasp_z + 0.002), quat, "place-%d" % idx, tolerance=0.01, max_steps=120)
        gripper_cmd(True, "release-%d" % idx)
        move((geo["x"], geo["y"], hover_z), quat, "retreat-%d" % idx, tolerance=0.02)
    return picked


picked = 0
if TRACK_OK:
    try:
        picked = run_tracked_picks()
    except Exception as exc:
        log("tracked picks failed:", str(exc)[:300])
else:
    order = []
    remaining = list(highlighted_static)
    cur = (button["x"], button["y"]) if button is not None else (home_pos[0], home_pos[1])
    while remaining:
        bi = 0
        bd = None
        for i, g in enumerate(remaining):
            d = (g["x"] - cur[0]) ** 2 + (g["y"] - cur[1]) ** 2
            if bd is None or d < bd:
                bd = d
                bi = i
        nxt = remaining.pop(bi)
        order.append(nxt)
        cur = (nxt["x"], nxt["y"])
    try:
        picked = run_static_picks(order)
    except Exception as exc:
        log("static picks failed:", str(exc)[:300])
report["picked"] = picked

# ---------------------------------------------------------------- 6. press the button again to stop
if final_press_wanted and not STATE["terminated"]:
    try:
        press_button("final")
        if not STATE["terminated"]:
            wait_ticks(4)
    except Exception as exc:
        log("final press failed:", str(exc)[:300])

report["ticks"] = STATE["ticks"]
report["terminated"] = STATE["terminated"]
report["swap_starts"] = TR["swap_starts"][:30]
report["track_frames"] = TR["frames"]
log("done: picked", picked, "ticks", STATE["ticks"], "terminated", STATE["terminated"])
result = {k: v for k, v in report.items() if k != "log"}
result["log_tail"] = report["log"][-80:]

