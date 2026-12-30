# v04_airclose_guard (v03_tool_push_fallback <- v02_hook_pocket <- v01_method_from_video): MoveCube -- imitate the demonstrated manner (pick-place / push / hook-tool).
#
# The conditioning video is a demonstration in a *different* layout, so only scene-independent
# evidence is used: the demo's gripper-width trace, its TCP trace, and the cube's 3D track
# (cube colour learnt from the current scene's mask, projected with each video frame's own
# depth + calibration).  The current scene is perceived with SAM3 + depth.
#   * gripper never holds anything                      -> push with the closed gripper
#   * gripper holds something at the cube / cube lifted -> pick and place
#   * gripper holds something away from the cube        -> grasp the L-hook tool, pull cube
import math

REPORT = {"errors": []}
STEPS = [0]


def short(x, n=400):
    try:
        s = str(x)
    except Exception:
        s = "<unprintable>"
    s = s.replace("\n", " ")
    if len(s) > n:
        s = s[:n] + "..."
    return s


def err(where, exc):
    msg = "%s: %s" % (where, short(exc, 300))
    print("ERROR", msg)
    REPORT["errors"].append(msg)


def quantile(values, fraction):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]


def wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a <= -math.pi:
        a += 2 * math.pi
    return a


def wrap_mod(a, period):
    while a > period / 2:
        a -= period
    while a <= -period / 2:
        a += period
    return a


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
    w, x, y, z = q
    vx, vy, vz = v
    tx = 2 * (y * vz - z * vy)
    ty = 2 * (z * vx - x * vz)
    tz = 2 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def qyaw(angle):
    return (math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2))


def qnorm(q):
    n = math.sqrt(sum(v * v for v in q))
    return tuple(v / n for v in q)


def finger_yaw(q):
    fy = qrot(q, (0.0, 1.0, 0.0))
    return math.atan2(fy[1], fy[0])


def as_rows(arr):
    try:
        return arr.tolist()
    except Exception:
        return arr


def fmt(d):
    out = {}
    for k in d.keys():
        v = d[k]
        try:
            out[k] = round(float(v), 4)
        except Exception:
            pass
    return out


# ------------------------------------------------------------------ identity and robot state
LANG = ""
try:
    LANG = str(get_task_context().language)
except Exception as exc:
    err("context", exc)
print("LANGUAGE", LANG)
REPORT["language"] = LANG

BASE = "robot_base"
HOME_Q = (0.0, 1.0, 0.0, 0.0)
try:
    st0 = get_robot_state()
    BASE = st0.base_frame
    HOME_Q = qnorm(tuple(float(v) for v in st0.end_effector_poses["primary"].quaternion_wxyz))
    zax = qrot(HOME_Q, (0.0, 0.0, 1.0))
    print("HOME_Q", HOME_Q, "tool z-axis", zax)
    if zax[2] > -0.9:
        # not pointing down: use a canonical top-down orientation with the same yaw
        HOME_Q = (0.0, 1.0, 0.0, 0.0)
except Exception as exc:
    err("state0", exc)
PSI0 = finger_yaw(HOME_Q)


def gripper_now():
    try:
        return float(get_robot_state().gripper_positions["primary"])
    except Exception:
        return None


def ee_now():
    try:
        p = get_robot_state().end_effector_poses["primary"].position
        return (float(p[0]), float(p[1]), float(p[2]))
    except Exception:
        return None


# ------------------------------------------------------------------ current-scene perception


def pts_of(pc, maxn=2500):
    raw = pc.points
    n = len(raw)
    stride = max(1, n // maxn)
    out = []
    for i in range(0, n, stride):
        p = raw[i]
        out.append((float(p[0]), float(p[1]), float(p[2])))
    return out


def min_rect(pts2):
    best = None
    for k in range(0, 90, 3):
        a = math.radians(k)
        c = math.cos(a)
        s = math.sin(a)
        us = [x * c + y * s for (x, y) in pts2]
        vs = [-x * s + y * c for (x, y) in pts2]
        u0 = quantile(us, 0.03)
        u1 = quantile(us, 0.97)
        v0 = quantile(vs, 0.03)
        v1 = quantile(vs, 0.97)
        area = (u1 - u0) * (v1 - v0)
        if best is None or area < best[0]:
            best = (area, a, u0, u1, v0, v1)
    area, a, u0, u1, v0, v1 = best
    c = math.cos(a)
    s = math.sin(a)
    uc = (u0 + u1) / 2
    vc = (v0 + v1) / 2
    return {"cx": uc * c - vc * s, "cy": uc * s + vc * c, "angle": a, "du": u1 - u0, "dv": v1 - v0}


def analyze(pts):
    zs = [p[2] for p in pts]
    top = quantile(zs, 0.95)
    bot = quantile(zs, 0.03)
    toppts = [(p[0], p[1]) for p in pts if p[2] > top - 0.01]
    if len(toppts) < 10:
        toppts = [(p[0], p[1]) for p in pts]
    r = min_rect(toppts)
    return {
        "n": len(pts), "top": top, "bot": bot, "zmed": quantile(zs, 0.5),
        "cx": r["cx"], "cy": r["cy"], "angle": r["angle"], "du": r["du"], "dv": r["dv"],
        "long": max(r["du"], r["dv"]), "short": min(r["du"], r["dv"]),
    }


SEG_CACHE = {}


def candidates(prompt, maxc=4, keep_pts=False):
    key = prompt + "|" + str(maxc) + "|" + str(keep_pts)
    res = []
    seg = segment_text("front", prompt)
    try:
        ok = bool(seg.ok)
    except Exception:
        ok = False
    if not ok:
        print("SEG", prompt, "not ok")
        return res
    segs = seg.segmentations
    for i in range(min(maxc, len(segs))):
        cand = segs[i]
        try:
            score = float(cand.score)
        except Exception:
            score = 0.0
        try:
            box = [float(v) for v in cand.box_xyxy]
        except Exception:
            box = None
        geo = None
        pts = None
        try:
            pc = mask_to_point_cloud(cand, "front", target_frame=BASE)
            pts = pts_of(pc)
            if len(pts) >= 15:
                geo = analyze(pts)
        except Exception as exc:
            err("cloud " + prompt, exc)
        item = {"prompt": prompt, "i": i, "score": score, "box": box, "geo": geo, "seg": cand}
        if keep_pts:
            item["pts"] = pts
        res.append(item)
        print("SEG", "'%s'" % prompt, i, "score", round(score, 3), "box",
              [round(v, 1) for v in box] if box else None, "geo", fmt(geo) if geo else None)
    return res


TABLE_Z = 0.0
try:
    tab = candidates("table", 1)
    if tab and tab[0]["geo"] is not None:
        TABLE_Z = tab[0]["geo"]["zmed"]
except Exception as exc:
    err("table", exc)
print("TABLE_Z", TABLE_Z)

ALLC = []


def cube_ok(g):
    if g is None:
        return False
    if g["long"] > 0.10 or g["long"] < 0.012:
        return False
    if g["long"] / max(1e-3, g["short"]) > 1.8:
        return False
    if g["top"] - TABLE_Z < 0.01 or g["top"] - TABLE_Z > 0.10:
        return False
    return True


def find_cube():
    best = None
    for prompt in ("cube", "small cube", "red cube", "block"):
        try:
            cs = candidates(prompt, 4)
        except Exception as exc:
            err("seg " + prompt, exc)
            continue
        ALLC.extend(cs)
        for c in cs:
            g = c["geo"]
            if not cube_ok(g):
                continue
            # cube: roughly as tall as it is wide
            hgt = g["top"] - TABLE_Z
            side = 0.5 * (g["du"] + g["dv"])
            shape = abs(hgt - side) / max(0.01, side)
            sc = c["score"] - 0.3 * shape
            if best is None or sc > best[0]:
                best = (sc, c)
    return best[1] if best else None


def find_target(cube):
    best = None
    for prompt in ("target", "circular target on the table", "purple target", "bullseye", "goal region"):
        try:
            cs = candidates(prompt, 4)
        except Exception as exc:
            err("seg " + prompt, exc)
            continue
        ALLC.extend(cs)
        for c in cs:
            g = c["geo"]
            if g is None:
                continue
            if g["top"] - TABLE_Z > 0.02 or g["long"] > 0.15 or g["long"] < 0.015:
                continue
            if g["long"] / max(1e-3, g["short"]) > 1.8:
                continue
            if cube is not None:
                if math.hypot(g["cx"] - cube["geo"]["cx"], g["cy"] - cube["geo"]["cy"]) < 0.03:
                    continue
            if best is None or c["score"] > best[0]:
                best = (c["score"], c)
    return best[1] if best else None


def tool_geometry(pts, table_z):
    """Handle centre, shaft direction and hook pocket of an elongated tool lying on the table."""
    pts = [p for p in pts if p[2] > table_z + 0.004]
    if len(pts) < 30:
        return None
    zs = [p[2] for p in pts]
    top = quantile(zs, 0.97)
    hpts = [p for p in pts if p[2] > top - 0.006]
    hx = quantile([p[0] for p in hpts], 0.5)
    hy = quantile([p[1] for p in hpts], 0.5)
    best = None
    for k in range(0, 360, 2):
        th = math.radians(k)
        c = math.cos(th)
        s = math.sin(th)
        n_in = 0
        for p in pts:
            dx = p[0] - hx
            dy = p[1] - hy
            if dx * c + dy * s > 0.03 and abs(-dx * s + dy * c) < 0.008:
                n_in += 1
        if best is None or n_in > best[0]:
            best = (n_in, th)
    th = best[1]
    ox = hx
    oy = hy
    for it in range(3):
        c = math.cos(th)
        s = math.sin(th)
        sel = []
        tl = []
        for p in pts:
            dx = p[0] - ox
            dy = p[1] - oy
            t = dx * c + dy * s
            n = -dx * s + dy * c
            tl.append(t)
            if t > 0.03 and abs(n) < (0.02 if it == 0 else 0.008):
                sel.append((p[0], p[1], t))
        if len(sel) < 10:
            break
        tmax = quantile([v[2] for v in sel], 0.98)
        sel = [v for v in sel if v[2] < tmax - 0.04]
        if len(sel) < 8:
            break
        mx = sum(v[0] for v in sel) / len(sel)
        my = sum(v[1] for v in sel) / len(sel)
        cxx = sum((v[0] - mx) * (v[0] - mx) for v in sel)
        cyy = sum((v[1] - my) * (v[1] - my) for v in sel)
        cxy = sum((v[0] - mx) * (v[1] - my) for v in sel)
        ang = 0.5 * math.atan2(2 * cxy, cxx - cyy)
        if math.cos(ang - th) < 0:
            ang += math.pi
        th = wrap(ang)
        # line passes through the shaft centroid; origin = handle centre projected on it
        c = math.cos(th)
        s = math.sin(th)
        t0 = (hx - mx) * c + (hy - my) * s
        ox = mx + t0 * c
        oy = my + t0 * s
    c = math.cos(th)
    s = math.sin(th)
    tn = []
    for p in pts:
        dx = p[0] - ox
        dy = p[1] - oy
        tn.append((dx * c + dy * s, -dx * s + dy * c, p[2]))
    shaft = [v for v in tn if v[0] > 0.02 and abs(v[1]) < 0.008]
    if len(shaft) < 10:
        return None
    t_end = quantile([v[0] for v in shaft], 0.98)
    shaft_top = quantile([v[2] for v in shaft], 0.9)
    width = max(0.006, 2.0 * quantile([abs(v[1]) for v in shaft], 0.9))
    far = [v for v in tn if v[0] > t_end - 0.07 and v[0] < t_end + 0.03 and abs(v[1]) > 0.012]
    side = 0.0
    reach = 0.0
    pos = [v for v in far if v[1] > 0]
    neg = [v for v in far if v[1] < 0]
    if len(far) >= 6:
        side = 1.0 if len(pos) >= len(neg) else -1.0
    sfar = [(v[0], v[1] * side, v[2]) for v in far if v[1] * side > 0]
    perp = [v for v in sfar if v[0] > t_end - 0.025]
    if len(perp) >= 4:
        reach = quantile([v[1] for v in perp], 0.95)
    # pocket between the shaft-side corner and the curl that some hooks have at the tip
    lo = 0.5 * width + 0.002
    corner = [v for v in sfar if t_end - 0.05 < v[0] < t_end - 0.015 and v[1] < 0.6 * reach]
    if len(corner) >= 3:
        lo = max(lo, quantile([v[1] for v in corner], 0.9) + 0.002)
    curl = [v for v in sfar if v[0] < t_end - 0.015 and v[1] >= 0.6 * reach]
    if len(curl) >= 3:
        hi = quantile([v[1] for v in curl], 0.1) - 0.002
    else:
        hi = reach - 0.008
    ret = curl
    lat = 0.5 * (lo + hi)
    band = [v for v in sfar if abs(v[1] - lat) < 0.012 and v[0] > t_end - 0.035]
    if len(band) >= 3:
        face = quantile([v[0] for v in band], 0.1)
    else:
        face = t_end - max(0.012, width)
    handle_len = 2.0 * quantile([abs(v[0]) for v in tn if v[2] > top - 0.006], 0.9)
    return {
        "hx": ox, "hy": oy, "top": top, "axis": th, "t_end": t_end, "side": side, "reach": reach,
        "pocket_lo": lo, "pocket_hi": hi, "lat": lat, "face": face, "n_ret": len(ret),
        "n_far": len(far), "n_shaft": len(shaft), "n": len(pts), "shaft_top": shaft_top,
        "shaft_width": width, "handle_len": handle_len, "handle_rise": top - shaft_top,
    }


def find_tool(cube):
    best = None
    seen = []
    for prompt in ("tool", "hook", "hook tool", "long stick", "stick"):
        try:
            cs = candidates(prompt, 3, keep_pts=True)
        except Exception as exc:
            err("seg " + prompt, exc)
            continue
        ALLC.extend(cs)
        for c in cs:
            if c["pts"] is None or c["box"] is None:
                continue
            dup = False
            for b in seen:
                if sum(abs(b[k] - c["box"][k]) for k in range(4)) < 6:
                    dup = True
            if dup:
                continue
            seen.append(c["box"])
            try:
                tg = tool_geometry(c["pts"], TABLE_Z)
            except Exception as exc:
                err("tool geometry", exc)
                tg = None
            if tg is None:
                continue
            print("TOOLCAND", "'%s'" % c["prompt"], c["i"], round(c["score"], 3), fmt(tg))
            if tg["t_end"] < 0.10 or tg["t_end"] > 0.6:
                continue
            if cube is not None and math.hypot(tg["hx"] - cube["geo"]["cx"], tg["hy"] - cube["geo"]["cy"]) < 0.03:
                continue
            hooked = 1.0 if (tg["reach"] > 0.03 and tg["pocket_hi"] - tg["pocket_lo"] > 0.02) else 0.0
            handled = 1.0 if tg["handle_rise"] > 0.003 else 0.0
            sc = c["score"] + 1.0 * hooked + 0.5 * handled
            if best is None or sc > best[0]:
                best = (sc, c, tg)
    if best is None:
        return None, None
    return best[1], best[2]


CUBE = None
TARGET = None
try:
    CUBE = find_cube()
    TARGET = find_target(CUBE)
except Exception as exc:
    err("find cube/target", exc)
print("CUBE", fmt(CUBE["geo"]) if CUBE else None)
print("TARGET", fmt(TARGET["geo"]) if TARGET else None)

# ------------------------------------------------------------------ the demonstration
VID = None
try:
    VID = cam_robomme.get_conditioning_video()
    print("VIDEO frames", len(VID))
except Exception as exc:
    err("video", exc)

GS = []
EES = []
try:
    for i in range(len(VID)):
        rs = VID[i].robot_state
        try:
            g = float(rs.gripper_positions["primary"])
        except Exception:
            g = None
        try:
            p = rs.end_effector_poses["primary"].position
            e = (float(p[0]), float(p[1]), float(p[2]))
        except Exception:
            e = None
        GS.append(g)
        EES.append(e)
except Exception as exc:
    err("video states", exc)


def cube_chroma():
    """Chromaticity statistics of the cube's pixels in the current front image."""
    rgb = as_rows(get_observation().cameras["front"].rgb)
    mask = as_rows(CUBE["seg"].mask)
    x1, y1, x2, y2 = [int(v) for v in CUBE["box"]]
    rs = []
    gs = []
    br = []
    for y in range(max(0, y1), min(len(mask), y2 + 1)):
        mrow = mask[y]
        prow = rgb[y]
        for x in range(max(0, x1), min(len(mrow), x2 + 1)):
            if mrow[x]:
                px = prow[x]
                r = float(px[0])
                g = float(px[1])
                b = float(px[2])
                tot = r + g + b
                if tot < 30:
                    continue
                rs.append(r / tot)
                gs.append(g / tot)
                br.append(tot)
    if len(rs) < 10:
        return None
    return {"r": quantile(rs, 0.5), "g": quantile(gs, 0.5), "min_br": 0.5 * quantile(br, 0.1),
            "n": len(rs)}


def video_cube(i, chroma, stride=2):
    """3D median of cube-coloured pixels in video frame i (front camera)."""
    cam = VID[i].cameras["front"]
    rgb = as_rows(cam.rgb)
    dep = as_rows(cam.depth_m)
    K = cam.intrinsics
    fx = float(K[0][0])
    fy = float(K[1][1])
    cx = float(K[0][2])
    cy = float(K[1][2])
    pose = cam.camera_pose
    cp = [float(v) for v in pose.position]
    cq = qnorm(tuple(float(v) for v in pose.quaternion_wxyz))
    pts = []
    h = len(rgb)
    for v in range(0, h, stride):
        row = rgb[v]
        drow = dep[v]
        for u in range(0, len(row), stride):
            px = row[u]
            r = float(px[0])
            g = float(px[1])
            b = float(px[2])
            tot = r + g + b
            if tot < chroma["min_br"] or tot <= 0:
                continue
            if abs(r / tot - chroma["r"]) > 0.08 or abs(g / tot - chroma["g"]) > 0.06:
                continue
            z = float(drow[u])
            if z <= 0.01 or z > 5.0:
                continue
            xc = (u + 0.5 - cx) / fx * z
            yc = (v + 0.5 - cy) / fy * z
            wv = qrot(cq, (xc, yc, z))
            pts.append((cp[0] + wv[0], cp[1] + wv[1], cp[2] + wv[2]))
    if len(pts) < 4:
        return None
    mx = quantile([p[0] for p in pts], 0.5)
    my = quantile([p[1] for p in pts], 0.5)
    near = [p for p in pts if math.hypot(p[0] - mx, p[1] - my) < 0.05]
    if len(near) < 4:
        return None
    return (quantile([p[0] for p in near], 0.5), quantile([p[1] for p in near], 0.5),
            quantile([p[2] for p in near], 0.5), len(near))


def classify():
    feats = {}
    series = [g for g in GS if g is not None]
    if len(series) < 10:
        return None, feats
    gmax = max(series)
    closed_idx = [i for i in range(len(GS)) if GS[i] is not None and GS[i] < 0.85 * gmax]
    feats["n_closed"] = len(closed_idx)
    if len(closed_idx) < 10:
        feats["why"] = "gripper never closed"
        return "push", feats
    held = quantile([GS[i] for i in closed_idx], 0.5)
    feats["held"] = held
    if held < 0.12 * gmax:
        feats["why"] = "closed on nothing"
        return "push", feats
    tg = closed_idx[0]
    # settle: first index where the width stops changing
    for i in closed_idx:
        if GS[i] is not None and abs(GS[i] - held) < 0.03:
            tg = i
            break
    feats["t_grasp"] = tg
    grasp_ee = EES[tg]
    feats["grasp_ee"] = grasp_ee
    if grasp_ee is not None and grasp_ee[2] - TABLE_Z > 0.07:
        # anything lying on the table is grasped near table height; closing in the air is a push setup
        feats["why"] = "gripper closed in the air"
        return "push", feats
    last_closed = closed_idx[len(closed_idx) - 1]
    reopened = GS[len(GS) - 1] is not None and GS[len(GS) - 1] > 0.85 * gmax
    feats["reopened"] = reopened
    # holding-phase kinematics
    low_travel = 0.0
    max_rise = 0.0
    prev = None
    for i in range(tg, last_closed + 1):
        e = EES[i]
        if e is None or grasp_ee is None:
            continue
        max_rise = max(max_rise, e[2] - grasp_ee[2])
        if prev is not None and e[2] < grasp_ee[2] + 0.03:
            low_travel += math.hypot(e[0] - prev[0], e[1] - prev[1])
        prev = e
    feats["low_travel"] = low_travel
    feats["max_rise"] = max_rise
    # cube track in the demonstration
    d_grasp = None
    cube_rise = None
    try:
        chroma = cube_chroma()
        feats["chroma"] = chroma
        if chroma is not None:
            c0 = None
            for i in (max(0, tg - 15), max(0, tg - 40), 0):
                c0 = video_cube(i, chroma)
                if c0 is not None:
                    break
            feats["cube_before"] = c0
            if c0 is not None and grasp_ee is not None:
                d_grasp = math.hypot(c0[0] - grasp_ee[0], c0[1] - grasp_ee[1])
                zs = []
                k = tg + 10
                while k <= last_closed and len(zs) < 12:
                    cc = video_cube(k, chroma)
                    if cc is not None:
                        zs.append(cc[2])
                    k += max(10, (last_closed - tg) // 12)
                if zs:
                    cube_rise = max(zs) - c0[2]
    except Exception as exc:
        err("video cube track", exc)
    feats["d_grasp"] = d_grasp
    feats["cube_rise"] = cube_rise
    votes_pick = 0.0
    votes_tool = 0.0
    if d_grasp is not None:
        if d_grasp < 0.04:
            votes_pick += 2.0
        elif d_grasp > 0.07:
            votes_tool += 2.0
    if cube_rise is not None:
        if cube_rise > 0.03:
            votes_pick += 1.5
        else:
            votes_tool += 0.5
    if low_travel > 0.10:
        votes_tool += 1.0
    else:
        votes_pick += 0.5
    if reopened:
        votes_pick += 0.5
    else:
        votes_tool += 0.5
    feats["votes"] = (votes_pick, votes_tool)
    return ("pick" if votes_pick >= votes_tool else "hook"), feats


METHOD = "pick"
try:
    m, feats = classify()
    print("CLASSIFY", m, short(feats, 1200))
    REPORT["features"] = short(feats, 800)
    if m is not None:
        METHOD = m
except Exception as exc:
    err("classify", exc)
TOOL = None
TOOLG = None
if METHOD == "hook":
    try:
        TOOL, TOOLG = find_tool(CUBE)
    except Exception as exc:
        err("find tool", exc)
    print("TOOL", fmt(TOOLG) if TOOLG else None)
    if TOOLG is None:
        METHOD = "push"
        print("no tool found -> push")
print("METHOD", METHOD)
REPORT["method"] = METHOD

# ------------------------------------------------------------------ motion helpers


def count(r):
    try:
        STEPS[0] += int(r.steps_executed)
    except Exception:
        pass


def move(pos, quat, label, tol=0.01, steps=250):
    target = Pose((float(pos[0]), float(pos[1]), float(pos[2])), qnorm(tuple(quat)), BASE)
    r = move_to_pose(target, tolerance=tol, max_steps=steps)
    count(r)
    ee = ee_now()
    print("MOVE", label, "ok", r.ok, "steps", r.steps_executed, "target",
          [round(float(v), 4) for v in pos], "ee", [round(v, 4) for v in ee] if ee else None,
          "total", STEPS[0], "" if r.ok else short(r.error, 200))
    return r


def ended(r):
    try:
        return "TERMINATED" in str(r.status) or "ended" in str(r.error)
    except Exception:
        return False


def do_close(label):
    r = close_gripper()
    count(r)
    print("CLOSE", label, r.ok, short(r.status, 60), r.steps_executed, "grip", gripper_now())
    return r


def do_open(label):
    r = open_gripper()
    count(r)
    print("OPEN", label, r.ok, short(r.status, 60), r.steps_executed)
    return r


def relocalize_cube(near):
    best = None
    prompts = [CUBE["prompt"]]
    if CUBE["prompt"] != "cube":
        prompts.append("cube")
    for prompt in prompts:
        try:
            cs = candidates(prompt, 4)
        except Exception as exc:
            err("relocalize", exc)
            continue
        for c in cs:
            g = c["geo"]
            if not cube_ok(g):
                continue
            d = math.hypot(g["cx"] - near[0], g["cy"] - near[1])
            if d > 0.12:
                continue
            sc = c["score"] - 3.0 * d
            if best is None or sc > best[0]:
                best = (sc, g)
    return best[1] if best else None


def yaw_quat(delta):
    return qnorm(qmul(qyaw(delta), HOME_Q))


def scene_top():
    top = 0.06
    for c in ALLC:
        g = c["geo"]
        if g is None or g["n"] < 30:
            continue
        if math.hypot(g["cx"], g["cy"]) < 0.25:
            continue  # robot base / arm
        if g["top"] < 0.4:
            top = max(top, g["top"])
    return top


# ------------------------------------------------------------------ methods
CG = CUBE["geo"] if CUBE else None
TGEO = TARGET["geo"] if TARGET else None


def cube_dims():
    h = max(0.01, CG["top"] - TABLE_Z)
    s = max(0.015, min(0.08, 0.5 * (CG["du"] + CG["dv"])))
    return s, h


def method_pick():
    s, h = cube_dims()
    fy = PSI0
    delta = wrap_mod(CG["angle"] - fy, math.pi / 2)
    q = yaw_quat(delta)
    gz = CG["top"] - max(0.01, min(0.02, 0.5 * h))
    hover = max(CG["top"] + 0.10, TABLE_Z + 0.13)
    do_open("pre")
    move((CG["cx"], CG["cy"], hover), q, "above cube", tol=0.015)
    move((CG["cx"], CG["cy"], gz + 0.04), q, "near cube", tol=0.01, steps=150)
    r = move((CG["cx"], CG["cy"], gz), q, "grasp", tol=0.008, steps=150)
    if ended(r):
        return
    do_close("grasp")
    move((CG["cx"], CG["cy"], hover), q, "lift", tol=0.015)
    g = gripper_now()
    if g is not None and g < 0.05:
        print("PICK grasp seems empty, retrying")
        do_open("retry")
        newg = relocalize_cube((CG["cx"], CG["cy"]))
        if newg is not None:
            move((newg["cx"], newg["cy"], hover), q, "above cube 2", tol=0.015)
            move((newg["cx"], newg["cy"], gz), q, "grasp 2", tol=0.008, steps=150)
            do_close("grasp 2")
            move((newg["cx"], newg["cy"], hover), q, "lift 2", tol=0.015)
    carry = max(hover, scene_top() + 0.05)
    tz = TGEO["top"]
    move((TGEO["cx"], TGEO["cy"], carry), q, "above target", tol=0.012)
    place = max(tz, TABLE_Z) + (gz - TABLE_Z) + 0.012
    move((TGEO["cx"], TGEO["cy"], place + 0.04), q, "pre place", tol=0.01, steps=150)
    move((TGEO["cx"], TGEO["cy"], place), q, "place", tol=0.008, steps=150)
    do_open("release")
    move((TGEO["cx"], TGEO["cy"], place + 0.10), q, "retreat", tol=0.02)


def line_moves(start, end, z, q, label, step_len=0.02):
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    dist = math.hypot(dx, dy)
    n = max(1, int(math.ceil(dist / step_len)))
    for k in range(1, n + 1):
        f = k / float(n)
        r = move((start[0] + dx * f, start[1] + dy * f, z), q, "%s %d/%d" % (label, k, n), tol=0.008, steps=120)
        if ended(r):
            return False
        if STEPS[0] > 1380:
            print("STEP BUDGET STOP")
            return False
    return True


def method_push():
    s, h = cube_dims()
    g = CG
    do_close("push prep")
    pz = TABLE_Z + max(0.018, min(0.03, 0.45 * h))
    for attempt in range(3):
        dx = TGEO["cx"] - g["cx"]
        dy = TGEO["cy"] - g["cy"]
        dist = math.hypot(dx, dy)
        print("PUSH attempt", attempt, "remaining", round(dist, 4))
        if dist < 0.01:
            return
        ux = dx / dist
        uy = dy / dist
        # finger axis perpendicular to the push direction: flat side of the closed fingers leads
        delta = wrap_mod(math.atan2(uy, ux) + math.pi / 2 - PSI0, math.pi)
        q = yaw_quat(delta)
        back = s / 2 + 0.04
        sx = g["cx"] - ux * back
        sy = g["cy"] - uy * back
        move((sx, sy, g["top"] + 0.07), q, "above push start", tol=0.012)
        r = move((sx, sy, pz), q, "push start", tol=0.008, steps=150)
        if ended(r):
            return
        stop = s / 2 + 0.011
        ex = TGEO["cx"] - ux * stop
        ey = TGEO["cy"] - uy * stop
        if attempt == 0 and dist > 0.06:
            # stop short, look, then finish
            ex -= ux * 0.02
            ey -= uy * 0.02
        if not line_moves((sx, sy), (ex, ey), pz, q, "push"):
            return
        move((ex - ux * 0.025, ey - uy * 0.025, pz), q, "push back off", tol=0.012, steps=100)
        move((ex - ux * 0.025, ey - uy * 0.025, g["top"] + 0.08), q, "push lift", tol=0.02, steps=150)
        if STEPS[0] > 1150:
            return
        newg = relocalize_cube((ex + ux * stop, ey + uy * stop))
        if newg is None:
            return
        g = newg
        print("PUSH cube now", fmt(g))


def method_hook():
    s, h = cube_dims()
    tg = TOOLG
    C = (CG["cx"], CG["cy"])
    T = (TGEO["cx"], TGEO["cy"])
    dx = T[0] - C[0]
    dy = T[1] - C[1]
    D = math.hypot(dx, dy)
    ux = dx / max(1e-6, D)
    uy = dy / max(1e-6, D)
    wx = -ux
    wy = -uy
    side = tg["side"] if tg["side"] != 0 else 1.0
    # pocket lateral axis after rotation: side * rot90(w)
    bx = -wy * side
    by = wx * side
    hooked = tg["reach"] > 0.03 and tg["pocket_hi"] - tg["pocket_lo"] > 0.02
    gap = 0.045
    if hooked:
        # pull: shaft trails away from the target, hook face behind the cube's far side
        lat = tg["lat"]
        face = tg["face"]
        G0 = (C[0] + wx * (s / 2 + gap - face) - bx * lat, C[1] + wy * (s / 2 + gap - face) - by * lat)
        G1 = (T[0] + wx * (s / 2 - face) - bx * lat, T[1] + wy * (s / 2 - face) - by * lat)
        aw = math.atan2(wy, wx)
    else:
        # no hook: push the cube with the tool tip, shaft pointing along the push direction
        lat = 0.0
        face = tg["t_end"]
        G0 = (C[0] - ux * (s / 2 + gap + face), C[1] - uy * (s / 2 + gap + face))
        G1 = (T[0] - ux * (s / 2 + face + 0.003), T[1] - uy * (s / 2 + face + 0.003))
        aw = math.atan2(uy, ux)
    a = tg["axis"]
    d0 = wrap(aw - a)
    # gripper yaw at the grasp: fingers perpendicular to the shaft (two choices, pi apart)
    dg = wrap_mod(a + math.pi / 2 - PSI0, math.pi)
    best = None
    for dgo in (dg, dg - math.pi if dg > 0 else dg + math.pi):
        for dd in (d0, d0 - 2 * math.pi if d0 > 0 else d0 + 2 * math.pi):
            excursion = max(abs(dgo), abs(dgo + dd))
            # prefer sweeping the tool over the robot side rather than out over the table
            base_dir = math.atan2(-tg["hy"], -tg["hx"])
            far_pen = 0.0
            for k in range(1, 8):
                ang = a + dd * k / 8.0
                far_pen += math.cos(ang - base_dir)
            cost = excursion - 0.15 * far_pen
            if best is None or cost < best[0]:
                best = (cost, dgo, dd)
    dg = best[1]
    dd = best[2]
    hang = 0.0
    gz = max(TABLE_Z + 0.015, tg["top"] - 0.008)
    hang = gz - TABLE_Z
    lift = max(0.15, min(0.30, scene_top() + 0.05 + hang))
    pull_z = gz + 0.005
    print("HOOK hooked", hooked, "C", C, "T", T, "D", round(D, 4), "G0", G0, "G1", G1, "lat", lat, "face", face,
          "grasp yaw", round(math.degrees(dg), 1), "rotation", round(math.degrees(dd), 1),
          "gz", gz, "lift", lift)
    qg = yaw_quat(dg)
    H = (tg["hx"], tg["hy"])
    do_open("tool pre")
    move((H[0], H[1], gz + 0.10), qg, "above handle", tol=0.012)
    move((H[0], H[1], gz + 0.03), qg, "near handle", tol=0.01, steps=150)
    r = move((H[0], H[1], gz), qg, "handle", tol=0.006, steps=150)
    if ended(r):
        return
    do_close("handle")
    gw = gripper_now()
    if gw is not None and gw < 0.06:
        print("HOOK grasp looks empty (%.3f)" % gw)
    r = move((H[0], H[1], gz + 0.04), qg, "tool lift a", tol=0.012, steps=150)
    if ended(r):
        return
    move((H[0], H[1], lift), qg, "tool lift b", tol=0.015)
    # rotate the tool in small increments at the lifted height
    n = max(1, int(math.ceil(abs(dd) / math.radians(30))))
    cur = dg
    done = 0
    for k in range(1, n + 1):
        nxt = dg + dd * k / float(n)
        r = move((H[0], H[1], lift), yaw_quat(nxt), "rotate %d/%d" % (k, n), tol=0.015, steps=150)
        if ended(r):
            return
        try:
            moved = int(r.steps_executed)
        except Exception:
            moved = 0
        if not r.ok and moved == 0:
            print("rotation step failed; trying the other way round")
            break
        cur = nxt
        done = k
    if done < n:
        # rotate the remaining angle the other way round
        remaining = (dg + dd) - cur
        other = remaining - 2 * math.pi if remaining > 0 else remaining + 2 * math.pi
        m2 = max(1, int(math.ceil(abs(other) / math.radians(30))))
        base = cur
        for k in range(1, m2 + 1):
            nxt = base + other * k / float(m2)
            r = move((H[0], H[1], lift), yaw_quat(nxt), "rotate back %d/%d" % (k, m2), tol=0.015, steps=150)
            if ended(r):
                return
            cur = nxt
    qf = yaw_quat(dg + dd)
    move((G0[0], G0[1], lift), qf, "above pull start", tol=0.012)
    move((G0[0], G0[1], pull_z + 0.04), qf, "pull start high", tol=0.01, steps=150)
    r = move((G0[0], G0[1], pull_z), qf, "pull start", tol=0.008, steps=150)
    if ended(r):
        return
    # main pull, stopping 2 cm short to re-observe
    short_by = 0.02 if D > 0.05 else 0.0
    E1 = (G1[0] - ux * short_by, G1[1] - uy * short_by)
    if not line_moves(G0, E1, pull_z, qf, "pull"):
        return
    endp = E1
    if short_by > 0 and STEPS[0] < 1300:
        guess = (T[0] - ux * short_by, T[1] - uy * short_by)
        cg = relocalize_cube(guess)
        if cg is not None:
            rem = (T[0] - cg["cx"]) * ux + (T[1] - cg["cy"]) * uy
            print("HOOK cube", fmt(cg), "remaining along pull", round(rem, 4))
            rem = max(0.0, min(0.05, rem))
        else:
            rem = short_by
        if rem > 0.004:
            E2 = (E1[0] + ux * rem, E1[1] + uy * rem)
            if not line_moves(E1, E2, pull_z, qf, "pull finish", step_len=0.015):
                return
            endp = E2
    # disengage: hook face moves away from the cube, then lift
    move((endp[0] + wx * 0.015, endp[1] + wy * 0.015, pull_z), qf, "disengage", tol=0.012, steps=100)
    move((endp[0] + wx * 0.015, endp[1] + wy * 0.015, pull_z + 0.08), qf, "raise tool", tol=0.02, steps=150)


try:
    if CUBE is None or TARGET is None:
        raise ValueError("cube or target not found")
    if METHOD == "push":
        method_push()
    elif METHOD == "hook":
        method_hook()
    else:
        method_pick()
except Exception as exc:
    err("method " + METHOD, exc)

REPORT["steps"] = STEPS[0]
print("REPORT", short(REPORT, 2000))
result = REPORT
