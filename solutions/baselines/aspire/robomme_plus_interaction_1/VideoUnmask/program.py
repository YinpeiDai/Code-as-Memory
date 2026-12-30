import math

# VideoUnmask v00: locate the target cube in the conditioning video (pixels of the
# target hue that later disappear), match it to the container now covering it in the
# current front image, and lift that container with a staged top-down grasp.

CAM = "front"
report = {"log": []}


def log(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    if len(report["log"]) < 400:
        report["log"].append(text[:600])


def short(x, n=400):
    try:
        return str(x)[:n]
    except Exception:
        return "<unprintable>"


# ----------------------------------------------------------------- generic helpers
def shape_of(x):
    try:
        return tuple(int(d) for d in x.shape)
    except Exception:
        return None


def keys_of(x):
    try:
        ks = list(x.keys())
        return ks
    except Exception:
        return None


def is_string(x):
    try:
        return x == str(x)
    except Exception:
        return False


def is_list_frame(x):
    try:
        return len(x) >= 16 and len(x[0]) >= 16 and len(x[0][0]) in (3, 4) and float(x[0][0][0]) >= 0.0
    except Exception:
        return False


def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[int((len(ordered) - 1) * fraction)]


def to_points(cloud):
    try:
        pts = cloud.points
    except Exception:
        return []
    try:
        pts = pts.tolist()
    except Exception:
        pass
    out = []
    try:
        n = len(pts)
    except Exception:
        return []
    stride = max(1, n // 2500)
    for i in range(0, n, stride):
        p = pts[i]
        try:
            out.append((float(p[0]), float(p[1]), float(p[2])))
        except Exception:
            pass
    return out


# ----------------------------------------------------------------- language
COLOR_WORDS = ["red", "green", "blue", "yellow", "orange", "purple", "violet", "pink",
               "magenta", "cyan", "black", "white", "gray", "grey", "brown"]


def words_of(text):
    out = []
    cur = ""
    for ch in text.lower():
        if "a" <= ch <= "z":
            cur += ch
        else:
            if cur:
                out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return out


def target_colors(text):
    ws = words_of(text)
    colors = []
    for i, w in enumerate(ws):
        if w in COLOR_WORDS:
            # keep colours that describe a cube (or anything, if no cube word nearby)
            colors.append(w)
    uniq = []
    for c in colors:
        if c not in uniq:
            uniq.append(c)
    return uniq


# ----------------------------------------------------------------- colour classifier
HUE_RANGES = {
    "red": [(0.0, 15.0), (340.0, 360.1)],
    "orange": [(15.0, 42.0)],
    "brown": [(10.0, 45.0)],
    "yellow": [(42.0, 75.0)],
    "green": [(75.0, 165.0)],
    "cyan": [(165.0, 200.0)],
    "blue": [(200.0, 258.0)],
    "purple": [(258.0, 300.0)],
    "violet": [(258.0, 300.0)],
    "pink": [(300.0, 345.0)],
    "magenta": [(295.0, 340.0)],
}


def make_classifier(color, scale):
    ranges = HUE_RANGES.get(color)

    def chromatic(px):
        r = px[0] * scale
        g = px[1] * scale
        b = px[2] * scale
        mx = max(r, g, b)
        mn = min(r, g, b)
        d = mx - mn
        if mx < 45.0 or d < 0.38 * mx or d < 30.0:
            return False
        if mx == r:
            h = 60.0 * (((g - b) / d) % 6.0)
        elif mx == g:
            h = 60.0 * ((b - r) / d + 2.0)
        else:
            h = 60.0 * ((r - g) / d + 4.0)
        if color == "brown" and mx > 170.0:
            return False
        for lo, hi in ranges:
            if lo <= h < hi:
                return True
        return False

    def black(px):
        return max(px[0], px[1], px[2]) * scale < 45.0

    def white(px):
        r = px[0] * scale
        g = px[1] * scale
        b = px[2] * scale
        return min(r, g, b) > 200.0 and max(r, g, b) - min(r, g, b) < 25.0

    def gray(px):
        r = px[0] * scale
        g = px[1] * scale
        b = px[2] * scale
        return 60.0 < max(r, g, b) < 190.0 and max(r, g, b) - min(r, g, b) < 15.0

    if ranges is not None:
        return chromatic
    if color == "black":
        return black
    if color == "white":
        return white
    return gray


# ----------------------------------------------------------------- video extraction
def frame_rows(frame):
    try:
        rows = frame.tolist()
        if is_list_frame(rows):
            return rows
    except Exception:
        pass
    if is_list_frame(frame):
        return frame
    return None


def attr_children(x):
    res = []
    try:
        res.append(("frames", x.frames))
    except Exception:
        pass
    try:
        res.append(("cameras", x.cameras))
    except Exception:
        pass
    try:
        res.append(("images", x.images))
    except Exception:
        pass
    try:
        res.append(("rgb", x.rgb))
    except Exception:
        pass
    try:
        res.append(("observations", x.observations))
    except Exception:
        pass
    try:
        res.append(("video", x.video))
    except Exception:
        pass
    try:
        res.append(("image", x.image))
    except Exception:
        pass
    try:
        res.append(("color", x.color))
    except Exception:
        pass
    try:
        res.append(("data", x.data))
    except Exception:
        pass
    return res


def collect(x, path, out, depth):
    """Append (path, [frames]) sequences found anywhere inside x."""
    if depth > 6 or len(out) > 30 or x is None:
        return
    shp = shape_of(x)
    if shp is not None:
        if len(shp) == 4 and shp[-1] in (3, 4) and shp[1] >= 16:
            out.append((path, [x[i] for i in range(shp[0])]))
        elif len(shp) == 3 and shp[-1] in (3, 4) and shp[0] >= 16:
            out.append((path, [x]))
        return
    if is_string(x):
        return
    ks = keys_of(x)
    if ks is not None:
        for k in ks:
            sk = str(k).lower()
            if "depth" in sk or "seg" in sk or "mask" in sk:
                continue
            try:
                collect(x[k], path + "/" + str(k), out, depth + 1)
            except Exception:
                pass
        return
    if is_list_frame(x):
        out.append((path, [x]))
        return
    kids = attr_children(x)
    if kids:
        for name, child in kids:
            collect(child, path + "." + name, out, depth + 1)
        return
    try:
        n = len(x)
    except Exception:
        return
    if n == 0:
        return
    # sequence of frame containers: merge per relative path, in order
    merged = {}
    order = []
    for i in range(n):
        try:
            item = x[i]
        except Exception:
            break
        sub = []
        collect(item, "", sub, depth + 1)
        for p, frames in sub:
            if p not in merged:
                merged[p] = []
                order.append(p)
            merged[p].extend(frames)
    for p in order:
        out.append((path + "[]" + p, merged[p]))


def get_video():
    video = None
    try:
        video = cam_robomme.get_conditioning_video()
    except Exception as exc:
        log("get_conditioning_video() failed:", short(exc))
        try:
            video = cam_robomme.get_conditioning_video(CAM)
        except Exception as exc2:
            log("get_conditioning_video(front) failed:", short(exc2))
    log("video repr:", short(video, 600))
    ks = keys_of(video)
    if ks is not None:
        log("video keys:", ks)
    seqs = []
    collect(video, "video", seqs, 0)
    for p, frames in seqs:
        log("video sequence", p, "frames=", len(frames), "frame0 shape=", shape_of(frames[0]))
    return seqs


# ----------------------------------------------------------------- current image
def current_rgb():
    try:
        obs = get_observation([CAM])
    except Exception as exc:
        log("get_observation failed", short(exc))
        return None
    cams = None
    try:
        cams = obs.cameras
    except Exception:
        try:
            cams = obs["cameras"]
        except Exception:
            cams = None
    cam = None
    if cams is not None:
        try:
            cam = cams[CAM]
        except Exception:
            cam = None
    if cam is None:
        log("current camera not found; obs:", short(obs, 300))
        return None
    for getter in ("rgb", "image", "color"):
        try:
            if getter == "rgb":
                img = cam.rgb
            elif getter == "image":
                img = cam.image
            else:
                img = cam.color
            if shape_of(img) is not None or is_list_frame(img):
                return img
        except Exception:
            pass
    try:
        img = cam["rgb"]
        return img
    except Exception:
        pass
    log("current rgb not found; cam:", short(cam, 300))
    return None


def frame_size(rows):
    return len(rows[0]), len(rows)  # (W, H)


def value_scale(rows):
    mx = 0.0
    h = len(rows)
    w = len(rows[0])
    for v in range(0, h, 16):
        for u in range(0, w, 16):
            px = rows[v][u]
            mx = max(mx, float(px[0]), float(px[1]), float(px[2]))
    return 255.0 if mx <= 1.0 else 1.0


def mean_abs_diff(rows_a, rows_b):
    wa, ha = frame_size(rows_a)
    wb, hb = frame_size(rows_b)
    sa = value_scale(rows_a)
    sb = value_scale(rows_b)
    tot = 0.0
    cnt = 0
    for j in range(0, 32):
        for i in range(0, 32):
            ua = int((i + 0.5) * wa / 32)
            va = int((j + 0.5) * ha / 32)
            ub = int((i + 0.5) * wb / 32)
            vb = int((j + 0.5) * hb / 32)
            pa = rows_a[va][ua]
            pb = rows_b[vb][ub]
            for c in range(3):
                tot += abs(float(pa[c]) * sa - float(pb[c]) * sb)
            cnt += 3
    return tot / max(cnt, 1)


def color_grid(rows, classify, stride):
    w, h = frame_size(rows)
    cells = set()
    for v in range(0, h, stride):
        row = rows[v]
        for u in range(0, w, stride):
            if classify(row[u]):
                cells.add((u // stride, v // stride))
    return cells


def dilate(cells, radius):
    out = set()
    for (i, j) in cells:
        for di in range(-radius, radius + 1):
            for dj in range(-radius, radius + 1):
                out.add((i + di, j + dj))
    return out


def components(cells):
    remaining = set(cells)
    comps = []
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        comp = [seed]
        while stack:
            ci, cj = stack.pop()
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    nb = (ci + di, cj + dj)
                    if nb in remaining:
                        remaining.remove(nb)
                        stack.append(nb)
                        comp.append(nb)
        comps.append(comp)
    comps.sort(key=lambda c: -len(c))
    return comps


def locate_cube_pixel(seq_frames, color, cur_w, cur_h):
    """Return (u, v, evidence) of the target cube in current-image pixel coordinates."""
    n = len(seq_frames)
    final_rows = frame_rows(seq_frames[n - 1])
    if final_rows is None:
        return None
    w, h = frame_size(final_rows)
    scale = value_scale(final_rows)
    classify = make_classifier(color, scale)
    stride = max(1, w // 128)
    final_cells = color_grid(final_rows, classify, stride)
    final_dil = dilate(final_cells, 1)
    count = min(n - 1, 18)
    idxs = []
    for k in range(count):
        idx = int(k * (n - 1) / max(count, 1))
        if idx not in idxs:
            idxs.append(idx)
    best = None
    counts = []
    for idx in idxs:
        rows = frame_rows(seq_frames[idx])
        if rows is None:
            continue
        if frame_size(rows) != (w, h):
            continue
        cells = color_grid(rows, classify, stride)
        diff = set(c for c in cells if c not in final_dil)
        counts.append((idx, len(cells), len(diff)))
        if diff:
            comp = components(diff)[0]
            if best is None or len(comp) > best[1]:
                best = (idx, len(comp), comp)
    log("color", color, "per-frame (idx, colored, vanished):", counts, "final colored:", len(final_cells))
    source = "vanished"
    if best is None or best[1] < 4:
        if final_cells:
            comp = components(final_cells)[0]
            best = (n - 1, len(comp), comp)
            source = "still-visible"
        else:
            return None
    comp = best[2]
    us = [(c[0] + 0.5) * stride for c in comp]
    vs = [(c[1] + 0.5) * stride for c in comp]
    u = sum(us) / len(us)
    v = sum(vs) / len(vs)
    sx = float(cur_w) / float(w)
    sy = float(cur_h) / float(h)
    ev = {"frame": best[0], "cells": best[1], "source": source, "u_vid": round(u, 1),
          "v_vid": round(v, 1), "v_max_vid": max(vs), "video_size": (w, h)}
    return (u * sx, v * sy, ev)


# ----------------------------------------------------------------- containers
def box_of(seg):
    try:
        b = seg.box_xyxy
        return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    except Exception:
        return None


def score_of(seg):
    try:
        return float(seg.score)
    except Exception:
        return 0.0


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def cloud_of(seg, base_frame):
    try:
        pc = mask_to_point_cloud(seg, CAM, target_frame=base_frame)
        pts = to_points(pc)
        if pts:
            return pts
    except Exception as exc:
        log("mask_to_point_cloud(seg) failed:", short(exc, 200))
    try:
        pc = mask_to_point_cloud(seg.mask, CAM, target_frame=base_frame)
        return to_points(pc)
    except Exception as exc:
        log("mask_to_point_cloud(mask) failed:", short(exc, 200))
    return []


def min_area_rect(xy):
    best = None
    for k in range(0, 90, 3):
        a = math.radians(k)
        ca = math.cos(a)
        sa = math.sin(a)
        p = [x * ca + y * sa for x, y in xy]
        q = [-x * sa + y * ca for x, y in xy]
        ext_p = quantile(p, 0.97) - quantile(p, 0.03)
        ext_q = quantile(q, 0.97) - quantile(q, 0.03)
        area = ext_p * ext_q
        if best is None or area < best[0]:
            best = (area, a, ext_p, ext_q)
    return best


def describe_cloud(pts):
    if len(pts) < 15:
        return None
    zs = [p[2] for p in pts]
    z_top = quantile(zs, 0.96)
    z_bot = quantile(zs, 0.03)
    height = z_top - z_bot
    body = [p for p in pts if p[2] > z_bot + 0.25 * height] if height > 0.01 else pts
    if len(body) < 10:
        body = pts
    xs = [p[0] for p in body]
    ys = [p[1] for p in body]
    cx = 0.5 * (quantile(xs, 0.05) + quantile(xs, 0.95))
    cy = 0.5 * (quantile(ys, 0.05) + quantile(ys, 0.95))
    top = [p for p in pts if p[2] > z_top - 0.012]
    if len(top) >= 10:
        txs = [p[0] for p in top]
        tys = [p[1] for p in top]
        tcx = 0.5 * (quantile(txs, 0.05) + quantile(txs, 0.95))
        tcy = 0.5 * (quantile(tys, 0.05) + quantile(tys, 0.95))
    else:
        tcx, tcy = cx, cy
    rect = min_area_rect([(p[0], p[1]) for p in body])
    return {"cx": cx, "cy": cy, "tcx": tcx, "tcy": tcy, "z_top": z_top, "z_bot": z_bot,
            "height": height, "rect_angle": rect[1], "ext_a": rect[2], "ext_b": rect[3],
            "n": len(pts), "n_top": len(top)}


CONTAINER_PROMPTS = ["container", "bin", "box", "cup"]


def find_containers(base_frame):
    cands = []
    for prompt in CONTAINER_PROMPTS:
        try:
            found = segment_text(CAM, prompt)
        except Exception as exc:
            log("segment_text", prompt, "raised", short(exc, 200))
            continue
        try:
            segs = list(found.segmentations)
        except Exception:
            segs = []
        ok = False
        try:
            ok = bool(found.ok)
        except Exception:
            pass
        log("segment_text", prompt, "ok=", ok, "n=", len(segs),
            "boxes/scores:", [(box_of(s), round(score_of(s), 3)) for s in segs[:8]])
        for s in segs[:10]:
            b = box_of(s)
            if b is None:
                continue
            area = (b[2] - b[0]) * (b[3] - b[1])
            if area < 20.0:
                continue
            dup = False
            for c in cands:
                if iou(c["box"], b) > 0.6:
                    dup = True
                    if score_of(s) > c["score"] and prompt == c["prompt"]:
                        c["seg"] = s
                        c["score"] = score_of(s)
                    break
            if dup:
                continue
            cands.append({"seg": s, "box": b, "score": score_of(s), "prompt": prompt})
        if len(cands) >= 2 and prompt in ("bin", "box"):
            break
    grouped = []
    for c in cands:
        b = c["box"]
        inner = 0
        for o in cands:
            if o is c:
                continue
            ob = o["box"]
            ocx = 0.5 * (ob[0] + ob[2])
            ocy = 0.5 * (ob[1] + ob[3])
            smaller = (ob[2] - ob[0]) * (ob[3] - ob[1]) < 0.7 * (b[2] - b[0]) * (b[3] - b[1])
            if smaller and b[0] <= ocx <= b[2] and b[1] <= ocy <= b[3]:
                inner += 1
        if inner >= 2:
            log("drop candidate (group box)", c["prompt"], b)
            continue
        grouped.append(c)
    kept = []
    for c in grouped:
        if c["score"] < 0.03:
            continue
        pts = cloud_of(c["seg"], base_frame)
        geo = describe_cloud(pts)
        c["geo"] = geo
        if geo is None:
            log("drop candidate (no cloud)", c["prompt"], c["box"])
            continue
        if geo["height"] < 0.012 or max(geo["ext_a"], geo["ext_b"]) > 0.30 or geo["height"] > 0.35:
            log("drop candidate (implausible geometry)", c["prompt"], c["box"], rounded(geo))
            continue
        kept.append(c)
    for c in kept:
        log("container", c["prompt"], "box", [round(v, 1) for v in c["box"]], "score", round(c["score"], 3),
            "geo", rounded(c["geo"]))
    return kept


def rounded(d):
    out = {}
    if d is None:
        return None
    for k in d:
        try:
            out[k] = round(float(d[k]), 4)
        except Exception:
            out[k] = d[k]
    return out


def point_probe(u, v, base_frame):
    try:
        sp = segment_points(CAM, [[float(u), float(v)]])
        segs = list(sp.segmentations)
    except Exception as exc:
        log("segment_points failed", short(exc, 200))
        return None
    if not segs:
        return None
    pts = cloud_of(segs[0], base_frame)
    geo = describe_cloud(pts)
    log("segment_points at", round(u, 1), round(v, 1), "box", box_of(segs[0]), "geo", rounded(geo))
    return geo


def plausible(geo):
    if geo is None:
        return False
    return (0.02 < geo["height"] < 0.2 and max(geo["ext_a"], geo["ext_b"]) < 0.14
            and min(geo["ext_a"], geo["ext_b"]) > 0.015 and geo["n"] >= 30)


def choose_container(conts, u, v, probe_geo):
    inside = []
    for c in conts:
        b = c["box"]
        mu = 0.08 * (b[2] - b[0])
        mv = 0.08 * (b[3] - b[1])
        if b[0] - mu <= u <= b[2] + mu and b[1] - mv <= v <= b[3] + mv:
            inside.append(c)

    def pix_score(c):
        b = c["box"]
        w = max(b[2] - b[0], 1.0)
        hgt = max(b[3] - b[1], 1.0)
        dx = max(b[0] - u, 0.0, u - b[2])
        dy = max(b[1] - v, 0.0, v - b[3])
        return (dx + dy) / max(w, hgt) + 0.5 * abs(u - 0.5 * (b[0] + b[2])) / w

    def xy_dist(c):
        g = c["geo"]
        return math.hypot(g["cx"] - probe_geo["cx"], g["cy"] - probe_geo["cy"])

    if len(inside) == 1:
        chosen = inside[0]
        how = "unique-box"
        if probe_geo is not None:
            best = min(conts, key=xy_dist)
            if best is not chosen and xy_dist(chosen) > 0.05 and xy_dist(best) < 0.025:
                chosen = best
                how = "probe-override"
        return chosen, how
    if probe_geo is not None and conts:
        pool = inside if inside else conts
        best = min(pool, key=xy_dist)
        if xy_dist(best) < 0.06:
            return best, "probe-xy"
    pool = inside if inside else conts
    if not pool:
        return None, "none"
    return min(pool, key=pix_score), "pixel-score"


# ----------------------------------------------------------------- orientation math
def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def qnorm(q):
    n = math.sqrt(sum(c * c for c in q))
    return tuple(c / n for c in q)


def axes_of(q):
    w, x, y, z = q
    yaxis = (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x))
    zaxis = (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))
    return yaxis, zaxis


def wrap90(a):
    while a > math.pi / 2:
        a -= math.pi
    while a < -math.pi / 2:
        a += math.pi
    return a


def grasp_quat(home_q, closing_angle):
    yaxis, zaxis = axes_of(home_q)
    if zaxis[2] < -0.9:
        phi0 = math.atan2(yaxis[1], yaxis[0])
        delta = wrap90(closing_angle - phi0)
        qz = (math.cos(delta / 2), 0.0, 0.0, math.sin(delta / 2))
        return qnorm(qmul(qz, home_q)), "home-rotated"
    yaw = closing_angle + math.pi / 2
    qz = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    return qnorm(qmul(qz, (0.0, 1.0, 0.0, 0.0))), "rpy-180"


# ----------------------------------------------------------------- robot helpers
FREE = MotionStrategy(trajectory_planner="curobo")
state_info = {"terminal": False}


def terminal_of(res):
    flags = []
    try:
        flags.append(bool(res.terminated))
    except Exception:
        pass
    try:
        flags.append(bool(res.truncated))
    except Exception:
        pass
    return any(flags)


def count_steps(res):
    try:
        state_info["steps"] = state_info.get("steps", 0) + int(res.steps_executed)
    except Exception:
        pass
    if terminal_of(res):
        state_info["terminal"] = True


def summarize(res):
    out = {}
    try:
        out["ok"] = bool(res.ok)
    except Exception:
        pass
    try:
        out["status"] = str(res.status)
    except Exception:
        pass
    try:
        out["steps"] = int(res.steps_executed)
    except Exception:
        pass
    try:
        out["error"] = short(res.error, 300)
    except Exception:
        pass
    return out


def legacy_move(pose, label, name, strat, tol, max_steps):
    try:
        if strat is None:
            res = move_to_pose(pose, tolerance=tol, max_steps=max_steps)
        else:
            res = move_to_pose(pose, tolerance=tol, max_steps=max_steps, strategy=strat)
    except Exception as exc:
        log("legacy move", label, name, "raised", short(exc, 300))
        return False
    sm = summarize(res)
    state_info["steps"] = state_info.get("steps", 0) + sm.get("steps", 0)
    log("legacy move", label, name, sm, "total_steps", state_info["steps"])
    if terminal_of(res):
        state_info["terminal"] = True
        return True
    try:
        return bool(res.ok)
    except Exception:
        return False


def make_action(joints, grip):
    emb = state_info.get("embodiment")
    cmd = None
    if emb is not None:
        try:
            cmd = ArmCommand("joint_position", joints, gripper_position=float(grip), embodiment=emb)
        except Exception:
            cmd = None
    if cmd is None:
        cmd = ArmCommand("joint_position", joints, gripper_position=float(grip))
    return RobotAction(arms={"primary": cmd})


def tick(joints, grip):
    sres = step(make_action(joints, grip))
    state_info["steps"] = state_info.get("steps", 0) + 1
    if terminal_of(sres):
        state_info["terminal"] = True
        log("episode terminal at step", state_info["steps"])
        return sres
    step_ok = True
    try:
        step_ok = bool(sres.ok)
    except Exception:
        step_ok = True
    if not step_ok:
        err = "unknown"
        try:
            err = short(sres.error, 300)
        except Exception:
            pass
        raise ValueError("step() rejected the action: " + err)
    return sres


def ee_error(pos):
    p = get_robot_state().end_effector_poses["primary"].position
    return math.sqrt(sum((float(p[i]) - float(pos[i])) ** 2 for i in range(3)))


def stream(pose, label, name, strat, grip, pos_tol, settle_max):
    """Plan, then stream the waypoints one control tick each; settle on Cartesian TCP error."""
    try:
        if strat is None:
            plan = plan_motion(pose)
        else:
            plan = plan_motion(pose, strategy=strat)
    except Exception as exc:
        log("plan", label, name, "raised", short(exc, 300))
        return "plan_failed"
    ok = False
    try:
        ok = bool(plan.ok)
    except Exception:
        ok = False
    if not ok:
        try:
            log("plan", label, name, "failed:", short(plan.error, 400))
        except Exception:
            log("plan", label, name, "failed")
        return "plan_failed"
    wps = plan.trajectory.joint_positions
    try:
        wps = wps.tolist()
    except Exception:
        wps = [list(w) for w in wps]
    if len(wps) > 400:
        log("plan", label, name, "too long:", len(wps))
        return "plan_failed"
    start_steps = state_info.get("steps", 0)
    last = None
    for wp in wps:
        last = [float(v) for v in wp]
        tick(last, grip)
        if state_info["terminal"]:
            return "terminal"
    err = ee_error(pose.position)
    settle = 0
    while err > pos_tol and settle < settle_max and last is not None:
        tick(last, grip)
        settle += 1
        if state_info["terminal"]:
            return "terminal"
        err = ee_error(pose.position)
    log("move", label, name, [round(float(c), 3) for c in pose.position], "waypoints", len(wps), "settle", settle,
        "err_mm", round(1000.0 * err, 1), "steps", state_info.get("steps", 0) - start_steps,
        "total_steps", state_info.get("steps", 0))
    return "ok" if err <= 2.5 * pos_tol else "far"


def move(pos, quat, base_frame, label, contact=False, tol=0.01, max_steps=250, grip=1.0, settle_max=15):
    pose = Pose((float(pos[0]), float(pos[1]), float(pos[2])), quat, base_frame)
    tries = [("interp", None)] if contact else [("curobo", FREE), ("interp", None)]
    for name, strat in tries:
        if state_info.get("legacy"):
            if legacy_move(pose, label, name, strat, tol, max_steps) or state_info["terminal"]:
                return True
            continue
        try:
            status = stream(pose, label, name, strat, grip, tol, settle_max)
        except Exception as exc:
            log("stream executor raised; switching to legacy move_to_pose:", short(exc, 400))
            state_info["legacy"] = True
            if legacy_move(pose, label, name, strat, tol, max_steps) or state_info["terminal"]:
                return True
            continue
        if status in ("ok", "terminal"):
            return True
        if status == "far":
            return False
    return False


def gripper_value():
    try:
        st = get_robot_state()
    except Exception:
        return None
    for which in range(4):
        try:
            if which == 0:
                g = st.gripper_positions["primary"]
            elif which == 1:
                g = st.grippers["primary"]
            elif which == 2:
                g = st.gripper_positions
            else:
                g = st.gripper_position
            try:
                return float(g)
            except Exception:
                try:
                    return float(g[0])
                except Exception:
                    pass
        except Exception:
            pass
    return None


def ee_pose():
    st = get_robot_state()
    return st.end_effector_poses["primary"]


def pick(target, base_frame, home_q, attempt_label):
    geo = target["geo"]
    narrow_is_a = geo["ext_a"] <= geo["ext_b"]
    narrow = min(geo["ext_a"], geo["ext_b"])
    wide = max(geo["ext_a"], geo["ext_b"])
    closing = geo["rect_angle"] if narrow_is_a else geo["rect_angle"] + math.pi / 2
    gx = geo["tcx"] if geo["n_top"] >= 10 else geo["cx"]
    gy = geo["tcy"] if geo["n_top"] >= 10 else geo["cy"]
    depth = min(0.03, max(0.012, 0.4 * geo["height"]))
    gz = geo["z_top"] - depth - target.get("extra_depth", 0.0)
    quat, how = grasp_quat(home_q, closing)
    log(attempt_label, "grasp at", round(gx, 4), round(gy, 4), round(gz, 4), "narrow", round(narrow, 4),
        "wide", round(wide, 4), "closing_deg", round(math.degrees(closing), 1), "quat", how)
    if narrow > 0.078:
        log("WARNING: container narrow extent exceeds gripper opening; trying anyway")
    open_res = open_gripper()
    count_steps(open_res)
    log("open_gripper", summarize(open_res))
    open_val = gripper_value()
    pre_z = geo["z_top"] + 0.10
    r = move((gx, gy, pre_z), quat, base_frame, attempt_label + ":pregrasp", tol=0.015, max_steps=300)
    if state_info["terminal"]:
        return True
    r = move((gx, gy, gz), quat, base_frame, attempt_label + ":descend", contact=True, tol=0.006, max_steps=200,
             settle_max=20)
    if state_info["terminal"]:
        return True
    close_res = close_gripper()
    count_steps(close_res)
    log("close_gripper", summarize(close_res))
    if terminal_of(close_res):
        state_info["terminal"] = True
        return True
    closed_val = gripper_value()
    lift_z = gz + 0.15
    r = move((gx, gy, lift_z), quat, base_frame, attempt_label + ":lift", contact=True, tol=0.015, max_steps=200,
             grip=0.0)
    if state_info["terminal"]:
        return True
    lifted_val = gripper_value()
    log("gripper open/closed/lifted:", open_val, closed_val, lifted_val)
    held = True
    if open_val is not None and lifted_val is not None and open_val > 0.0:
        frac = lifted_val / open_val
        held = frac > 0.06
        log("held fraction", round(frac, 3), "held", held)
    target["grasp_xyz"] = (gx, gy, gz)
    target["quat"] = quat
    return held


def put_back(target, base_frame):
    gx, gy, gz = target["grasp_xyz"]
    quat = target["quat"]
    move((gx, gy, gz + 0.012), quat, base_frame, "putback:lower", contact=True, tol=0.01, max_steps=200, grip=0.0)
    if state_info["terminal"]:
        return
    res = open_gripper()
    count_steps(res)
    log("putback open", summarize(res))
    move((gx, gy, gz + 0.10), quat, base_frame, "putback:retreat", contact=True, tol=0.02, max_steps=200,
         settle_max=3)


def refresh_target(target, base_frame):
    """Re-measure the target at its stored pixel; keep the old geometry unless the new one agrees."""
    pix = target.get("pixel")
    if pix is None:
        return target
    g = target["geo"]
    geo = point_probe(pix[0], pix[1], base_frame)
    if not plausible(geo):
        log("refresh: probe implausible, keeping stored geometry")
        return target
    d = math.hypot(geo["cx"] - g["cx"], geo["cy"] - g["cy"])
    log("refresh: moved", round(d, 4), "height", round(geo["height"], 4), "vs", round(g["height"], 4))
    if d < 0.04 and abs(geo["height"] - g["height"]) < 0.012:
        fresh = {"geo": geo, "box": None, "prompt": "point-probe", "score": 0.0, "pixel": pix,
                 "extra_depth": target.get("extra_depth", 0.0)}
        return fresh
    return target


# ----------------------------------------------------------------- main
ctx = get_task_context()
language = ""
try:
    language = str(ctx.language)
except Exception:
    language = short(ctx)
log("language:", language)
report["language"] = language
try:
    log("task metadata:", short(cam_robomme.get_task_metadata(), 800))
except Exception as exc:
    log("task metadata failed", short(exc))
try:
    log("controller metadata:", short(cam_robomme.get_controller_metadata(), 1200))
except Exception as exc:
    log("controller metadata failed", short(exc))

state0 = get_robot_state()
base_frame = state0.base_frame
try:
    state_info["embodiment"] = state0.embodiment
except Exception:
    state_info["embodiment"] = None
home_pose = state0.end_effector_poses["primary"]
home_q = tuple(float(c) for c in home_pose.quaternion_wxyz)
log("base_frame", base_frame, "ee frame", home_pose.frame, "ee pos", [round(float(c), 4) for c in home_pose.position],
    "ee quat", [round(c, 4) for c in home_q])
log("robot state:", short(state0, 700))
log("gripper value at start:", gripper_value())

colors = target_colors(language)
report["colors"] = colors
log("target colours:", colors)

cur_img = current_rgb()
cur_rows = frame_rows(cur_img) if cur_img is not None else None
cur_w, cur_h = (256, 256)
if cur_rows is not None:
    cur_w, cur_h = frame_size(cur_rows)
log("current front size", cur_w, cur_h)

seqs = get_video()
best_seq = None
best_seq_score = None
for p, frames in seqs:
    if len(frames) < 2:
        continue
    last = frame_rows(frames[len(frames) - 1])
    if last is None:
        continue
    lp = p.lower()
    score = 0.0
    if cur_rows is not None:
        score = mean_abs_diff(last, cur_rows)
    if "wrist" in lp or "hand" in lp:
        score += 1000.0
    if "front" in lp:
        score -= 5.0
    log("sequence", p, "last-vs-current diff", round(score, 2))
    if best_seq_score is None or score < best_seq_score:
        best_seq_score = score
        best_seq = (p, frames)
if best_seq is not None:
    log("using video sequence", best_seq[0], "with", len(best_seq[1]), "frames")
report["video_sequence"] = None if best_seq is None else best_seq[0]

containers = find_containers(base_frame)
report["n_containers"] = len(containers)

targets = []
for color in colors:
    loc = None
    if best_seq is not None:
        try:
            loc = locate_cube_pixel(best_seq[1], color, cur_w, cur_h)
        except Exception as exc:
            log("locate_cube_pixel raised", short(exc, 300))
    if loc is None:
        log("cube of colour", color, "not found in video")
        continue
    u, v, ev = loc
    log("cube", color, "pixel", round(u, 1), round(v, 1), ev)
    probe = point_probe(u, v, base_frame)
    chosen = None
    how = "none"
    if plausible(probe):
        chosen = {"geo": probe, "box": None, "prompt": "point-probe", "score": 0.0}
        how = "point-probe"
    else:
        log("point probe implausible; falling back to text-segmented containers")
        chosen, how = choose_container(containers, u, v, None)
    if chosen is not None:
        chosen["pixel"] = (u, v)
    log("colour", color, "-> container", None if chosen is None else chosen["box"], "via", how)
    if chosen is not None:
        targets.append({"color": color, "c": chosen, "how": how})

if not targets and containers:
    log("FALLBACK: no cube evidence; picking highest-score container")
    targets.append({"color": None, "c": max(containers, key=lambda c: c["score"]), "how": "fallback"})

report["targets"] = [{"color": t["color"], "how": t["how"], "box": t["c"]["box"],
                      "geo": rounded(t["c"]["geo"])} for t in targets]

picked = []
for ti, t in enumerate(targets):
    if state_info["terminal"]:
        break
    target = t["c"]
    if ti > 0:
        target = refresh_target(target, base_frame)
    held = False
    for attempt in range(3):
        held = pick(target, base_frame, home_q, "t" + str(ti) + "a" + str(attempt))
        if held or state_info["terminal"]:
            break
        if state_info.get("steps", 0) > 650:
            log("step budget nearly spent; no further retries")
            break
        log("grasp appears to have missed; re-localizing and retrying")
        open_res2 = open_gripper()
        pg = ee_pose()
        count_steps(open_res2)
        move((float(pg.position[0]), float(pg.position[1]), target["geo"]["z_top"] + 0.10), target.get("quat", home_q),
             base_frame, "retry:raise", contact=True, tol=0.02, max_steps=150)
        extra = target.get("extra_depth", 0.0) + 0.008
        target = refresh_target(target, base_frame)
        target["extra_depth"] = extra
    picked.append({"color": t["color"], "held": held})
    if ti < len(targets) - 1 and not state_info["terminal"]:
        put_back(target, base_frame)

if not state_info["terminal"]:
    # hold the final lifted container for a few ticks
    try:
        st = get_robot_state()
        hold = [float(v) for v in st.joint_positions["primary"]]
        for hold_tick in range(8):
            tick(hold, 0.0)
            if state_info["terminal"]:
                break
    except Exception as exc:
        log("hold step failed", short(exc, 300))

report["picked"] = picked
report["terminal"] = state_info["terminal"]
result = report
