"""VideoUnmask controller (blind-written: only one simulator attempt exists for this task).

Pipeline (transition table):
  INIT      -> observe, parse instruction/state, frame check           -> VIDEO
  VIDEO     -> collect front-camera frames of the conditioning video,
               locate each instructed colour's cube pixel              -> SCENE
  SCENE     -> back-project front grid, table height                   -> TARGET(i)
  TARGET(i) -> back-project fine grid around cube pixel, segment the
               covering container (fallback: guess a container)        -> GRASP(i)
  GRASP(i)  -> approach above, align yaw, wrist refine, descend, close,
               verify width, lift; on miss retry (<=3) with re-perception
            -> if task_complete: done; if more targets: PUTBACK(i) -> TARGET(i+1)
  END       -> hold lifted, lift higher, hold; return when episode ends or steps exhausted
Every phase is wrapped so that an exception is logged and the pipeline continues.
"""
import json
import math
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import um_parse as P  # noqa: E402
import um_perception as V  # noqa: E402
from um_robot import Robot, EpisodeOver, rotz  # noqa: E402

VERSION = "unmask-v1"
OUT_DIR = "/workspace/output"

# ---- tunables (untested on the real simulator: chosen from typical Panda/ManiSkill geometry)
OBJ_MIN_H = 0.012        # m above table counted as object
OBJ_MAX_H = 0.28         # m above table: higher points are arm/background
GRIPPER_MAX_W = 0.074    # m graspable width (Panda opens ~0.08)
APPROACH_CLEAR = 0.12    # m above container top for horizontal travel
GRASP_DEPTH_MAX = 0.028  # m below top at which fingers close (max)
GRASP_DEPTH_MIN = 0.012
LIFT_H = 0.15            # m lift above the original top
MAX_ATTEMPTS = 3

_LOG_F = None
FRAME_OFF = [0.0, 0.0]
CAM = [None]


def log(msg):
    global _LOG_F
    line = "[%s %.1f] %s" % (VERSION, time.time() - T0, msg)
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        if _LOG_F is None:
            os.makedirs(OUT_DIR, exist_ok=True)
            _LOG_F = open(os.path.join(OUT_DIR, "controller_log.txt"), "a")
        _LOG_F.write(line + "\n")
        _LOG_F.flush()
    except Exception:
        pass


T0 = time.time()


def save_img(arr, name, marks=()):
    try:
        from PIL import Image, ImageDraw
        img = Image.fromarray(np.asarray(arr, np.uint8)).convert("RGB")
        d = ImageDraw.Draw(img)
        for (u, v, col) in marks:
            d.line([(u - 6, v), (u + 6, v)], fill=col)
            d.line([(u, v - 6), (u, v + 6)], fill=col)
        img.save(os.path.join(OUT_DIR, name))
    except Exception as e:
        log("save_img failed %s" % e)


# --------------------------------------------------------------------------- back-projection

_BP_LOGGED = [False]


def backproject(robot, pix, camera="front", radius=0):
    pts = []
    sid = robot.step_id if robot.step_id is not None else 0
    for i in range(0, len(pix), 32):
        chunk = pix[i:i + 32]
        sel = [{"camera": camera, "u": float(u), "v": float(v)} for u, v in chunk]
        got = [None] * len(chunk)
        try:
            rep = robot.ctx.call("plus_pixel_to_position", observation_step_id=int(sid),
                                 selections=sel, depth_window_radius=int(radius))
            meta = P.reply_meta(rep)
            if not _BP_LOGGED[0]:
                _BP_LOGGED[0] = True
                log("pixel_to_position sample reply: %s" % json.dumps(P.strip_images(meta), default=str)[:1500])
            got = P.parse_points(meta, len(chunk))
        except Exception as e:
            log("backproject error: %s" % str(e)[:300])
            import re as _re
            m = _re.search(r"(?:step_id|step id|current step|latest)[^0-9]{0,40}(\d+)", str(e), _re.I)
            if m and int(m.group(1)) != sid:
                sid = int(m.group(1))
                robot.step_id = sid
                log("backproject: retrying with step id %d" % sid)
                try:
                    rep = robot.ctx.call("plus_pixel_to_position", observation_step_id=int(sid),
                                         selections=sel, depth_window_radius=int(radius))
                    got = P.parse_points(P.reply_meta(rep), len(chunk))
                except Exception as e2:
                    log("backproject retry error: %s" % str(e2)[:300])
        for p in got:
            if p is None or not all(math.isfinite(x) and abs(x) < 20 for x in p):
                pts.append(None)
            else:
                pts.append(p)
    return pts


def grid_points(robot, W, H, u_range, v_range, step, camera="front", radius=0):
    us = np.arange(u_range[0], u_range[1] + 1e-6, step)
    vs = np.arange(v_range[0], v_range[1] + 1e-6, step)
    us = us[(us >= 0) & (us <= W - 1)]
    vs = vs[(vs >= 0) & (vs <= H - 1)]
    pix = [(u, v) for v in vs for u in us]
    pts = backproject(robot, pix, camera, radius)
    G = np.full((len(vs), len(us), 3), np.nan)
    for idx, p in enumerate(pts):
        if p is not None:
            G[idx // len(us), idx % len(us)] = p
    return us, vs, G


def table_height(G):
    z = G[..., 2].ravel()
    z = z[np.isfinite(z)]
    if len(z) < 20:
        return None
    lo, hi = np.percentile(z, 1), np.percentile(z, 99)
    bins = np.arange(lo, hi + 0.004, 0.004)
    if len(bins) < 3:
        return float(np.median(z))
    h, e = np.histogram(z, bins=bins)
    m = (e[np.argmax(h)] + e[np.argmax(h) + 1]) / 2
    near = z[np.abs(z - m) < 0.008]
    return float(np.median(near)) if len(near) else float(m)


def segment(G, seed, obj, thr=0.03):
    """Region grow over grid cells (8-neighbourhood) with 3D continuity."""
    H, W = obj.shape
    comp = np.zeros_like(obj)
    stack = [seed]
    comp[seed] = True
    while stack:
        i, j = stack.pop()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                ii, jj = i + di, j + dj
                if (di or dj) and 0 <= ii < H and 0 <= jj < W and obj[ii, jj] and not comp[ii, jj]:
                    if np.linalg.norm(G[ii, jj] - G[i, j]) < thr:
                        comp[ii, jj] = True
                        stack.append((ii, jj))
    return comp


def describe_points(pts, table_z):
    top = float(np.percentile(pts[:, 2], 95))
    tp = pts[pts[:, 2] > top - 0.01]
    if len(tp) < 4:
        tp = pts
    cx, cy, th, a, b = V.min_area_rect(tp[:, :2])
    fx, fy, fth, fa, fb = V.min_area_rect(pts[:, :2])
    return {"cx": float(cx), "cy": float(cy), "top": top, "table": float(table_z), "theta": float(th),
            "a": float(a), "b": float(b), "foot_a": float(fa), "foot_b": float(fb),
            "height": top - table_z, "n": int(len(pts)), "n_top": int(len(tp))}


def locate_container(robot, W, H, cube_px, table_z, half=22, step=2, cube_xy=None):
    """Segment the object covering pixel cube_px (world xy cube_xy if known) in the current front view."""
    u0, v0 = cube_px
    if cube_xy is not None and CAM[0] is not None:
        try:
            uc, vc = V.project(CAM[0], [cube_xy[0], cube_xy[1], table_z + 0.03])
            if 0 <= uc < W and 0 <= vc < H:
                u0, v0 = uc, vc
        except Exception:
            pass
    for attempt in range(2):
        us, vs, G = grid_points(robot, W, H, (u0 - half, u0 + half), (v0 - half, v0 + half), step)
        z = G[..., 2]
        obj = np.isfinite(z) & (z > table_z + OBJ_MIN_H) & (z < table_z + OBJ_MAX_H)
        ee = robot.pos
        if ee is not None:
            ee = ee + np.array([FRAME_OFF[0], FRAME_OFF[1], 0.0])
            Gn = np.nan_to_num(G, nan=99.0)
            near_ee = (np.linalg.norm(Gn[..., :2] - ee[None, None, :2], axis=-1) < 0.07) & (Gn[..., 2] > ee[2] - 0.03)
            if (obj & near_ee).any():
                log("locate: excluding %d cells on the gripper" % int((obj & near_ee).sum()))
            obj &= ~near_ee
        if not obj.any():
            log("locate: no object cells near pixel (%.1f,%.1f)" % (u0, v0))
            return None, None
        ii, jj = np.nonzero(obj)
        ci = int(np.argmin(np.abs(vs - v0)))
        cj = int(np.argmin(np.abs(us - u0)))
        dd = (ii - ci) ** 2 + (jj - cj) ** 2
        k = int(np.argmin(dd))
        seed = (int(ii[k]), int(jj[k]))
        if dd[k] > 25:
            log("locate: nearest object cell %.1f cells from cube pixel" % math.sqrt(dd[k]))
        if cube_xy is not None:
            dxy = np.linalg.norm(G[ii, jj][:, :2] - np.asarray(cube_xy[:2])[None, :], axis=1)
            k2 = int(np.argmin(dxy))
            if dxy[k2] < 0.05:
                if (int(ii[k2]), int(jj[k2])) != seed:
                    log("locate: 3D seed (%.3f m from cube xy) replaces image seed (%.3f m)" % (dxy[k2], dxy[k]))
                seed = (int(ii[k2]), int(jj[k2]))
            else:
                log("locate: no object cell within 5cm of cube xy (min %.3f) - using image seed" % dxy[k2])
        comp = segment(G, seed, obj)
        border = comp[0, :].any() or comp[-1, :].any() or comp[:, 0].any() or comp[:, -1].any()
        if border and attempt == 0 and half < 60:
            half, step = int(half * 1.8), 3
            log("locate: component touches window border, enlarging to half=%d" % half)
            continue
        pts = G[comp]
        seedp = G[seed]
        ext = pts[:, :2].max(0) - pts[:, :2].min(0)
        if max(ext) > 0.16:
            log("locate: component too large %s, restricting to 5cm around seed" % np.round(ext, 3).tolist())
            near = np.linalg.norm(pts[:, :2] - seedp[:2], axis=1) < 0.05
            pts = pts[near]
            comp_mask = comp.copy()
            comp_mask[comp] = near
            comp = comp_mask
        if len(pts) < 5:
            log("locate: too few points (%d)" % len(pts))
            return None, None
        tgt = describe_points(pts, table_z)
        if max(tgt["foot_a"], tgt["foot_b"]) > 0.085:
            # probably merged with a neighbour: keep points near the cube (container encloses it)
            ctr = np.asarray(cube_xy[:2]) if cube_xy is not None else seedp[:2]
            near = np.linalg.norm(pts[:, :2] - ctr[None, :], axis=1) < 0.042
            if near.sum() >= 8:
                log("locate: footprint %.3fx%.3f too large -> restricting to 4.2cm around %s" %
                    (tgt["foot_a"], tgt["foot_b"], np.round(ctr, 3).tolist()))
                comp_mask = comp.copy()
                comp_mask[comp] = near
                comp = comp_mask
                pts = pts[near]
                tgt = describe_points(pts, table_z)
        others = G[obj & ~comp]
        tgt["seed"] = seedp.tolist()
        log("locate: container c=(%.3f,%.3f) top=%.3f h=%.3f top-rect a=%.3f b=%.3f th=%.0fdeg foot=(%.3f,%.3f) n=%d" %
            (tgt["cx"], tgt["cy"], tgt["top"], tgt["height"], tgt["a"], tgt["b"], math.degrees(tgt["theta"]),
             tgt["foot_a"], tgt["foot_b"], tgt["n"]))
        return tgt, others
    return None, None


def scene_objects(G, table_z, ee=None):
    """Coarse clusters of object cells in the full-image grid (fallback target choice)."""
    z = G[..., 2]
    obj = np.isfinite(z) & (z > table_z + OBJ_MIN_H) & (z < table_z + OBJ_MAX_H)
    if ee is not None:
        d = np.linalg.norm(G - ee[None, None, :], axis=-1)
        obj &= ~(np.nan_to_num(d, nan=9) < 0.12)
    seen = np.zeros_like(obj)
    out = []
    for i, j in zip(*np.nonzero(obj)):
        if seen[i, j]:
            continue
        comp = segment(G, (i, j), obj & ~seen, thr=0.04)
        seen |= comp
        pts = G[comp]
        if len(pts) < 3:
            continue
        ext = pts[:, :2].max(0) - pts[:, :2].min(0)
        if max(ext) > 0.25:
            continue
        out.append({"cx": float(pts[:, 0].mean()), "cy": float(pts[:, 1].mean()),
                    "top": float(pts[:, 2].max()), "n": int(len(pts)),
                    "u_idx": float(np.mean(np.nonzero(comp)[1])), "v_idx": float(np.mean(np.nonzero(comp)[0]))})
    out.sort(key=lambda o: -o["n"])
    return out


# --------------------------------------------------------------------------- grasp planning

def choose_finger_axis(robot, tgt, others, alt=False):
    """Return yaw change (rad) to apply so the fingers close across a graspable width."""
    fy = robot.finger_yaw()
    if fy is None or not robot.ori_ok:
        return 0.0, None
    cands = []
    for ang, w in ((tgt["theta"], tgt["a"]), (tgt["theta"] + math.pi / 2, tgt["b"])):
        dy = V.wrap(ang - fy, -math.pi / 2, math.pi)  # finger axis is symmetric mod pi
        # collision zone for open fingers along this axis
        coll = 0
        if others is not None and len(others):
            d = np.array([math.cos(ang), math.sin(ang)])
            n = np.array([-d[1], d[0]])
            rel = others[:, :2] - np.array([tgt["cx"], tgt["cy"]])
            along = np.abs(rel @ d)
            perp = np.abs(rel @ n)
            low = others[:, 2] < tgt["top"] + 0.05
            coll = int(np.sum((along > 0.03) & (along < 0.07) & (perp < 0.015) & low))
        cost = abs(dy) + (0 if w < GRIPPER_MAX_W else 3.0) + 0.5 * coll
        cands.append((cost, dy, w, coll))
    cands.sort()
    cost, dy, w, coll = cands[1] if alt else cands[0]
    if abs(dy) > math.radians(95):
        dy = 0.0
    log("finger axis: current yaw %.0fdeg, cands=%s -> rotate %.0fdeg (width %.3f, coll %d)" %
        (math.degrees(fy), [(round(c[0], 2), round(math.degrees(c[1])), round(c[2], 3), c[3]) for c in cands],
         math.degrees(dy), w, coll))
    return dy, w


def wrist_refine(robot, tgt):
    """Refine container centre/yaw/size from a top-down wrist view; returns dict or None."""
    try:
        robot.observe()
        imgs = robot.images
        W = H = 256
        rgbs = [im for _, im in imgs if V.is_rgb_like(im)]
        if len(rgbs) >= 2:
            W, H = rgbs[1].size
        us, vs, G = grid_points(robot, W, H, (4, W - 4), (4, H - 4), 8, camera="wrist")
        valid = np.isfinite(G).all(-1)
        if valid.sum() < 20:
            log("wrist: too few points %d" % int(valid.sum()))
            return None
        Gn = np.nan_to_num(G, nan=99.0)
        rad = min(0.06, max(0.03, 0.5 * math.hypot(tgt["a"], tgt["b"]) + 0.012))
        dxy = np.linalg.norm(Gn[..., :2] - np.array([tgt["cx"], tgt["cy"]])[None, None, :], axis=-1)
        topm = valid & (np.abs(Gn[..., 2] - tgt["top"]) < 0.012) & (dxy < rad)
        if not topm.any():
            log("wrist: no top-height cells near the target")
            return None
        cand = np.argwhere(topm)
        k = int(np.argmin(dxy[topm]))
        comp = segment(Gn, (int(cand[k][0]), int(cand[k][1])), topm, thr=0.02)
        sel = Gn[comp]
        if len(sel) < 12:
            log("wrist: only %d top points" % len(sel))
            return None
        cx, cy, th, a, b = V.min_area_rect(sel[:, :2])
        top = float(np.median(sel[:, 2]))
        sh = math.hypot(cx - tgt["cx"], cy - tgt["cy"])
        log("wrist: top pts=%d centre=(%.3f,%.3f) shift=%.3f a=%.3f b=%.3f th=%.0f top=%.3f" %
            (len(sel), cx, cy, sh, a, b, math.degrees(th), top))
        if sh > 0.03 or max(a, b) > 0.15:
            return None
        return {"cx": float(cx), "cy": float(cy), "top": top, "theta": float(th), "a": float(a), "b": float(b),
                "n": int(len(sel))}
    except EpisodeOver:
        raise
    except Exception as e:
        log("wrist refine error %s" % e)
        return None


def grasp_and_lift(robot, tgt, others, attempt, frame_off, alt=False):
    """Pick the container described by tgt. Returns dict(ok, why, z_grasp)."""
    off = np.array([frame_off[0], frame_off[1], 0.0])
    cx, cy, top = tgt["cx"], tgt["cy"], tgt["top"]
    h = max(0.01, tgt["height"])
    depth = min(GRASP_DEPTH_MAX, max(GRASP_DEPTH_MIN, 0.45 * h)) + 0.006 * attempt
    z_grasp = max(tgt["table"] + 0.008, top - depth)
    z_clear = top + APPROACH_CLEAR
    p = robot.pos
    log("grasp attempt %d: centre=(%.3f,%.3f) top=%.3f z_grasp=%.3f ee=%s" %
        (attempt, cx, cy, top, z_grasp, np.round(p, 3).tolist()))
    robot.grip_cmd = -1.0
    # 1. rise
    if p[2] < z_clear - off[2] - 0.01:
        r = robot.move_to([p[0], p[1], z_clear], speed=0.6, label="rise")
    # 2. travel
    r = robot.move_to(np.array([cx, cy, z_clear]) - off, speed=0.7, tol=0.004, label="travel")
    log("travel: %s" % r)
    robot.gripper(False, n=9)
    w_open = robot.grip_width()
    # 3. wrist refine (top-down view: uniform sampling of the top face)
    ref = wrist_refine(robot, tgt)
    geo = dict(tgt)
    if ref is not None:
        cx = 0.3 * cx + 0.7 * ref["cx"]
        cy = 0.3 * cy + 0.7 * ref["cy"]
        geo.update({"cx": cx, "cy": cy})
        if ref["n"] >= 20:
            geo.update({"theta": ref["theta"], "a": ref["a"], "b": ref["b"]})
        if abs(ref["top"] - top) < 0.01:
            top = 0.5 * top + 0.5 * ref["top"]
            z_grasp = max(tgt["table"] + 0.008, top - depth)
        r = robot.move_to(np.array([cx, cy, z_clear]) - off, speed=0.3, tol=0.003, label="recentre")
    # 4. yaw
    dy, w = choose_finger_axis(robot, geo, others, alt=alt)
    if abs(dy) > math.radians(3):
        robot.rotate_yaw(dy)
        r = robot.move_to(np.array([cx, cy, z_clear]) - off, speed=0.3, tol=0.003, label="recentre2")
    # 5. descend
    r = robot.move_to(np.array([cx, cy, top + 0.035]) - off, speed=0.5, tol=0.004, label="pre-grasp")
    r = robot.move_to(np.array([cx, cy, z_grasp]) - off, speed=0.2, tol=0.003, stall_check=True,
                      max_steps=60, label="descend")
    log("descend: %s" % r)
    pz = robot.pos[2] + off[2]
    if r.get("why") == "stall" and pz > z_grasp + 0.012:
        log("descend stalled %.3f above grasp height -> abort attempt" % (pz - z_grasp))
        robot.move_to([robot.pos[0], robot.pos[1], z_clear - off[2]], speed=0.4, label="abort-rise")
        return {"ok": False, "why": "blocked", "z_grasp": z_grasp, "cx": cx, "cy": cy}
    # 6. close
    w_closed = robot.gripper(True, n=15)
    log("gripper: open width=%s closed width=%s" % (w_open, w_closed))
    if robot.grasped(w_closed) is False:
        log("grasp missed (fingers closed fully)")
        robot.gripper(False, n=9)
        robot.move_to([robot.pos[0], robot.pos[1], z_clear - off[2]], speed=0.4, label="miss-rise")
        return {"ok": False, "why": "missed", "z_grasp": z_grasp, "cx": cx, "cy": cy}
    # 7. lift
    robot.hold(3)
    r = robot.move_to(np.array([cx, cy, top + LIFT_H]) - off, speed=0.25, tol=0.006, label="lift")
    log("lift: %s width=%s complete=%s" % (r, robot.grip_width(), robot.complete))
    w_lift = robot.grip_width()
    if robot.grasped(w_lift) is False:
        log("container dropped during lift")
        robot.gripper(False, n=9)
        return {"ok": False, "why": "dropped", "z_grasp": z_grasp, "cx": cx, "cy": cy}
    return {"ok": True, "why": "lifted", "z_grasp": z_grasp, "cx": cx, "cy": cy}


def put_back(robot, res, tgt, frame_off):
    off = np.array([frame_off[0], frame_off[1], 0.0])
    z = res["z_grasp"] + 0.004
    robot.move_to(np.array([res["cx"], res["cy"], z]) - off, speed=0.25, tol=0.004, stall_check=True,
                  max_steps=80, label="put-down")
    robot.gripper(False, n=9)
    robot.move_to(np.array([res["cx"], res["cy"], tgt["top"] + APPROACH_CLEAR]) - off, speed=0.5, label="retreat")


def pick_object(robot, W, H, px, table_z, objs, us, vs, picked, frame_off, label="", allow_fallback=True,
                cube_xy=None):
    """Locate the object covering/at pixel px and pick it, retrying with re-perception."""
    res, tgt = None, None
    alt = False
    for attempt in range(MAX_ATTEMPTS):
        robot.check_over()
        try:
            if attempt > 0:
                robot.observe()
            tgt, others = None, None
            if px is not None:
                tgt, others = locate_container(robot, W, H, px, table_z, cube_xy=cube_xy)
            if tgt is None and allow_fallback:
                cand = [o for o in objs if all(math.hypot(o["cx"] - q[0], o["cy"] - q[1]) > 0.04 for q in picked)]
                if not cand:
                    cand = objs
                if not cand:
                    log("[%s] no target and no fallback objects" % label)
                    return None, None
                o = cand[0]
                u = us[min(len(us) - 1, int(round(o["u_idx"])))]
                v = vs[min(len(vs) - 1, int(round(o["v_idx"])))]
                log("[%s] fallback guess: object at (%.3f,%.3f) pixel (%.0f,%.0f)" % (label, o["cx"], o["cy"], u, v))
                px = (float(u), float(v))
                tgt, others = locate_container(robot, W, H, px, table_z)
            if tgt is None:
                log("[%s] no target located" % label)
                return None, None
            tgt["px"] = px
            res = grasp_and_lift(robot, tgt, others, attempt, frame_off, alt=alt)
            log("[%s] attempt %d -> %s complete=%s" % (label, attempt, res, robot.complete))
            if robot.complete or res["ok"]:
                return res, tgt
            alt = (res.get("why") == "blocked") and not alt
        except EpisodeOver:
            raise
        except Exception:
            log("[%s] attempt error: %s" % (label, traceback.format_exc()[-1500:]))
            try:
                robot.observe()
            except EpisodeOver:
                raise
            except Exception:
                pass
    return res, tgt


def place_aside(robot, res, tgt, objs, frame_off):
    """Carry the held container to a free table spot ~14 cm away and release it."""
    off = np.array([frame_off[0], frame_off[1], 0.0])
    c = np.array([tgt["cx"], tgt["cy"]])
    pts = [np.array([o["cx"], o["cy"]]) for o in objs]
    best = None
    for k in range(12):
        a = 2 * math.pi * k / 12
        q = c + 0.14 * np.array([math.cos(a), math.sin(a)])
        dmin = min([np.linalg.norm(q - p) for p in pts] + [1.0])
        score = dmin - 0.3 * np.linalg.norm(q)  # stay near the workspace centre
        if best is None or score > best[0]:
            best = (score, q)
    q = best[1]
    log("place aside at (%.3f,%.3f)" % (q[0], q[1]))
    zc = tgt["top"] + LIFT_H
    robot.move_to(np.array([q[0], q[1], zc]) - off, speed=0.4, label="aside-travel")
    robot.move_to(np.array([q[0], q[1], res["z_grasp"] + 0.012]) - off, speed=0.25, stall_check=True,
                  max_steps=60, label="aside-lower")
    robot.gripper(False, n=9)
    robot.move_to(np.array([q[0], q[1], zc]) - off, speed=0.5, label="aside-retreat")


# --------------------------------------------------------------------------- main

def front_rgb(robot):
    rgbs = [im for _, im in robot.images if V.is_rgb_like(im)]
    if not rgbs:
        return None
    labels = None
    try:
        # try metadata naming the attachments in order
        for path, v in P.bfs(robot.meta):
            if isinstance(v, list) and len(v) == len(robot.images) and len(v) >= 2 and \
                    all(isinstance(e, (str, dict)) for e in v):
                s = [json.dumps(e).lower() if isinstance(e, dict) else e.lower() for e in v]
                if any("front" in x for x in s):
                    labels = s
                    break
    except Exception:
        labels = None
    if labels:
        for k, (i, im) in enumerate(robot.images):
            lab = labels[k]
            if "front" in lab and "depth" not in lab and V.is_rgb_like(im):
                return V.to_rgb_array(im)
    return V.to_rgb_array(rgbs[0])


def frame_check(robot):
    """Compare wrist-centre ground point with EE xy to detect a base-frame state."""
    try:
        rgbs = [im for _, im in robot.images if V.is_rgb_like(im)]
        W, H = rgbs[1].size if len(rgbs) >= 2 else (256, 256)
        pix = [(W / 2 + du, H / 2 + dv) for du in (-20, 0, 20) for dv in (-20, 0, 20)]
        pts = [p for p in backproject(robot, pix, "wrist", 1) if p is not None]
        if len(pts) < 3:
            log("frame check: no wrist points")
            return (0.0, 0.0)
        m = np.median(np.array(pts), axis=0)
        off = m[:2] - robot.pos[:2]
        log("frame check: wrist-centre ground point %s, ee %s, xy offset %s" %
            (np.round(m, 3).tolist(), np.round(robot.pos, 3).tolist(), np.round(off, 3).tolist()))
        if np.linalg.norm(off) > 0.2:
            log("frame check: large offset -> state assumed in another frame; applying offset")
            if np.linalg.norm(off - np.array([-0.615, 0.0])) < 0.06:
                off = np.array([-0.615, 0.0])  # ManiSkill Panda default base position
                log("frame check: snapped to Panda base offset %s" % off.tolist())
            return (float(off[0]), float(off[1]))
    except EpisodeOver:
        raise
    except Exception as e:
        log("frame check error %s" % e)
    return (0.0, 0.0)


def gripper_test(robot):
    """Free-air close/open: verifies the gripper sign and records empty/open finger widths."""
    p = robot.pos
    if p is None:
        return
    w0 = robot.grip_width()
    wc = robot.gripper(True, n=9)
    wo = robot.gripper(False, n=9)
    log("gripper test: start=%s closed=%s open=%s" % (w0, wc, wo))
    if wc is None or wo is None:
        return
    if wc > wo + 0.01:
        log("gripper test: closing increased width -> flipping gripper sign")
        robot.grip_sign = -1.0
        wc, wo = wo, wc
        robot.gripper(False, n=12)
    if wo - wc > 0.01:
        robot.w_empty, robot.w_open_ref = wc, wo
    else:
        log("gripper test: widths did not change; grasp checks disabled")
        robot.w_empty, robot.w_open_ref = None, None
        robot.grasped = lambda w: None


def run(ctx):
    robot = Robot(ctx, log)
    st_meta = {}
    try:
        st = ctx.call("plus_status")
        st_meta = P.reply_meta(st)
        log("plus_status: %s" % json.dumps(P.strip_images(st_meta), default=str)[:3000])
        L = P.layout_indices(st_meta)
        if L and (L["pos"] != [0, 1, 2] or L["rot"] != [3, 4, 5]):
            P.STATE_LAYOUT = L
        log("state layout: %s (applied=%s)" % (L, P.STATE_LAYOUT is not None))
    except Exception as e:
        log("plus_status error %s" % e)
    robot.observe()
    meta = robot.meta
    first_images = list(robot.images)
    log("observe meta: %s" % json.dumps(P.strip_images(meta), default=str)[:4000])
    log("observe: %d image blocks, modes=%s sizes=%s" %
        (len(robot.images), [im.mode for _, im in robot.images], [im.size for _, im in robot.images]))
    instr = P.find_instruction(meta) or P.find_instruction(st_meta)
    log("instruction: %r" % instr)
    log("state: %s step_id=%s remaining=%s" % (robot.state, robot.step_id, robot.remaining))
    # one zero step: gives a plain [front, wrist] reply (and a parsed state if observe lacked one)
    try:
        robot.step([[0, 0, 0, 0, 0, 0, -1]])
        log("after zero step: state=%s step_id=%s meta=%s" % (robot.state, robot.step_id,
            json.dumps(P.strip_images(robot.meta), default=str)[:2500]))
        robot.observe()
        log("observe#2: %d image blocks, modes=%s" % (len(robot.images), [im.mode for _, im in robot.images]))
    except EpisodeOver:
        raise
    except Exception as e:
        log("zero step error %s" % e)
    try:
        robot.init_orientation()
    except Exception as e:
        log("init_orientation error %s" % e)
    try:
        gripper_test(robot)
    except EpisodeOver:
        raise
    except Exception as e:
        log("gripper test error %s" % e)
    colors = [c for c in V.parse_colors(instr)]
    log("target colours: %s" % colors)

    cur = None
    try:
        cur = front_rgb(robot)
    except Exception as e:
        log("front_rgb error %s" % e)
    if cur is None:
        cur = np.zeros((256, 256, 3), np.uint8)
    H, W = cur.shape[:2]
    save_img(cur, "front_initial.png")

    # ---- video
    extra = [im for _, im in first_images]
    frames = []
    try:
        roots = [V.RUNS_ROOT] + V.roots_from_meta([meta, st_meta, robot.meta], log)
        frames = V.collect_front_frames(log, cur, extra_images=extra, roots=tuple(roots))
        if len(frames) <= len(extra):
            time.sleep(2.0)
            frames = V.collect_front_frames(log, cur, extra_images=extra, roots=tuple(roots))
    except Exception:
        log("video collect error %s" % traceback.format_exc()[-800:])
    try:
        V.all_color_blobs(frames, cur, log)
    except Exception:
        pass
    cube_px = {}
    for c in colors:
        try:
            r = V.locate_color_pixel(frames, cur, c, log)
            if r:
                cube_px[c] = (r["u"], r["v"])
                save_img(r["frame_arr"], "video_%s.png" % c, [(r["u"], r["v"], (255, 255, 255))])
        except Exception:
            log("locate colour error %s" % traceback.format_exc()[-800:])

    # ---- scene
    frame_off = frame_check(robot)
    FRAME_OFF[0], FRAME_OFF[1] = frame_off
    us, vs, G = grid_points(robot, W, H, (4, W - 4), (4, H - 4), 8)
    table_z = table_height(G)
    log("scene: table z=%s valid=%d/%d" % (table_z, int(np.isfinite(G[..., 2]).sum()), G[..., 2].size))
    if table_z is None:
        table_z = 0.0
    cube_xy = {}
    try:
        CAM[0] = V.fit_camera(us, vs, G, log)
        if CAM[0] is not None:
            for c, (u, v) in cube_px.items():
                X = V.ray_plane(CAM[0], u, v, table_z + 0.02)
                if X is not None and np.all(np.isfinite(X)):
                    cube_xy[c] = (float(X[0]), float(X[1]))
                    log("cube[%s] world xy from ray = (%.3f, %.3f)" % (c, X[0], X[1]))
    except Exception:
        log("camera fit error %s" % traceback.format_exc()[-600:])
    objs = []
    try:
        objs = scene_objects(G, table_z, robot.pos + np.array([frame_off[0], frame_off[1], 0]))
        log("scene objects: %s" % [(round(o["cx"], 3), round(o["cy"], 3), round(o["top"] - table_z, 3), o["n"]) for o in objs[:8]])
    except Exception:
        log("scene objects error %s" % traceback.format_exc()[-800:])
    if not colors:
        colors = ["?"]
    low = (instr or "").lower()
    import re as _re
    words = set(_re.findall(r"[a-z]+", low))
    container_words = {"container", "containers", "bin", "bins", "box", "boxes", "cup", "cups", "lid", "lids",
                       "bowl", "bowls", "mug", "mugs", "bucket", "buckets", "basket", "baskets", "can", "cans",
                       "cover", "covers", "jar", "jars", "pot", "pots"}
    cube_mode = bool(words & {"cube", "cubes", "block", "blocks"}) and not (words & container_words)
    log("mode: %s" % ("pick hidden cube (remove container first)" if cube_mode else "pick covering container"))
    picked = []
    picked_res = []
    for ti, c in enumerate(colors):
        robot.check_over()
        px = cube_px.get(c)
        res, tgt = pick_object(robot, W, H, px, table_z, objs, us, vs, picked, frame_off, label="%s-container" % c,
                               cube_xy=cube_xy.get(c))
        if robot.complete:
            return robot
        if res is None or not res.get("ok"):
            log("target %d (%s): container pick failed" % (ti, c))
            continue
        picked.append((tgt["cx"], tgt["cy"]))
        picked_res.append((res, tgt))
        robot.hold(6)
        if robot.complete:
            return robot
        if cube_mode and tgt.get("px") is not None:
            px = tgt["px"]
            place_aside(robot, res, tgt, objs, frame_off)
            robot.observe()
            res2, tgt2 = pick_object(robot, W, H, px, table_z, [], us, vs, [], frame_off, label="%s-cube" % c,
                                     allow_fallback=False, cube_xy=cube_xy.get(c))
            if robot.complete:
                return robot
            if res2 and res2.get("ok"):
                robot.hold(6)
                if robot.complete:
                    return robot
                if ti < len(colors) - 1:
                    put_back(robot, res2, tgt2, frame_off)
            continue
        if ti < len(colors) - 1:
            put_back(robot, res, tgt, frame_off)
            if robot.complete:
                return robot
    # ---- last resort: the identified container did not complete the task -> try the others
    try:
        if not robot.complete and not robot.ended and objs and not cube_mode:
            last_ok = picked_res[-1] if picked_res else None
            holding = last_ok is not None and robot.grasped(robot.grip_width()) is True
            log("last resort: holding=%s, trying other containers (picked=%s)" % (holding, picked))
            if holding:
                p = robot.pos
                robot.move_to([p[0], p[1], p[2] + 0.08], speed=0.2, label="lift-higher")
                for _ in range(3):
                    robot.hold(20)
                log("after lift-higher+hold: complete=%s" % robot.complete)
                if robot.complete:
                    return robot
                p = robot.pos
                robot.move_to([p[0], p[1], p[2] - 0.08], speed=0.3, label="lower-again")
            if holding and not robot.complete:
                put_back(robot, last_ok[0], last_ok[1], frame_off)
            tries = 0
            for o in objs:
                if robot.complete or tries >= 4:
                    break
                if any(math.hypot(o["cx"] - q[0], o["cy"] - q[1]) < 0.04 for q in picked):
                    continue
                tries += 1
                u = us[min(len(us) - 1, int(round(o["u_idx"])))]
                v = vs[min(len(vs) - 1, int(round(o["v_idx"])))]
                robot.observe()
                res, tgt = pick_object(robot, W, H, (float(u), float(v)), table_z, [], us, vs, [], frame_off,
                                       label="extra%d" % tries, allow_fallback=False)
                if robot.complete:
                    return robot
                if res and res.get("ok"):
                    picked.append((tgt["cx"], tgt["cy"]))
                    robot.hold(15)
                    if robot.complete:
                        return robot
                    put_back(robot, res, tgt, frame_off)
                elif tgt is not None:
                    picked.append((tgt["cx"], tgt["cy"]))
    except EpisodeOver:
        raise
    except Exception:
        log("last resort error %s" % traceback.format_exc()[-800:])
    # ---- end: hold lifted; lift higher; hold
    log("end phase: complete=%s steps=%d remaining=%s" % (robot.complete, robot.nsteps, robot.remaining))
    try:
        robot.hold(10)
        p = robot.pos
        robot.move_to([p[0], p[1], p[2] + 0.08], speed=0.2, label="lift-higher")
        for _ in range(10):
            robot.hold(20)
    except EpisodeOver:
        raise
    except Exception:
        log("end phase error %s" % traceback.format_exc()[-800:])
    return robot


def main(ctx):
    log("start %s" % VERSION)
    robot = None
    try:
        robot = run(ctx)
    except EpisodeOver as e:
        log("episode over: %s" % e)
    except Exception:
        log("fatal: %s" % traceback.format_exc()[-3000:])
    try:
        if robot is not None:
            log("final: complete=%s ended=%s steps=%d" % (robot.complete, robot.ended, robot.nsteps))
    except Exception:
        pass
    log("done")
