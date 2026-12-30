"""VideoRepick controller (blind-written; see memory/PROGRESS.md).

Pipeline (transition table):
  INIT      -> observe, status, instruction                      -> VIDEO
  VIDEO     -> find conditioning video frames (manifest / observe) -> DETECT (video may be None)
  DETECT    -> front depth-grid detection via pixel_to_position   -> CHOOSE | (no objects) wrist/retry -> CHOOSE
  CHOOSE    -> target = video events (states) | image disturbance | fallback  -> PICK
  PICK      -> hover, (wrist refine), yaw align, descend, close, verify -> LIFT | retry PICK (<=3) | END
  LIFT      -> lift, hold, check task_complete                     -> DONE | PLACE
  PLACE     -> lower, open, retreat, check                         -> DONE | PICK (next cycle) | END
Every robot reply is checked for episode_ended / task_complete; EpisodeOver ends main.
"""
import math
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from scipy.spatial.transform import Rotation as R

from util import (log, short, save_json, save_png, reply_json, get_instruction, image_blocks, pick_rgb,
                  parse_count, wrap_half_pi)
from robot import Robot, EpisodeOver, GRIP_OPEN, GRIP_CLOSE
import perception as P
import video as V

VERSION = "repick-v1"
HOVER_DZ = 0.12          # hover height above cube top (m)
LIFT_DZ = 0.15           # lift height above grasp (m)
MAX_GRASP_TRIES = 3
YAW_MIN_DEG = 8.0
WALL_LIMIT = 4500.0
T_START = time.time()


def elapsed():
    return time.time() - T_START


# ------------------------------------------------------------------ target choice
def choose_target(objs, vid, front_now, robot):
    """Return (index, method, info)."""
    n = len(objs)
    if n == 0:
        return None, "none", {}
    if n == 1:
        return 0, "single", {}
    info = {}
    # Plan A: per-frame robot states in the video
    if vid is not None and vid.get("states") and sum(s is not None for s in vid["states"]) >= 5:
        ev = V.grasp_events(vid["states"])
        log("video events:", [(k, np.round(p, 3).tolist(), i, round(f, 4)) for k, p, i, f in ev])
        txy = V.target_from_events(ev)
        info["events_target"] = None if txy is None else txy.tolist()
        if txy is not None:
            d = [float(np.linalg.norm(o["center"][:2] - txy)) for o in objs]
            k = int(np.argmin(d))
            log("events target xy", np.round(txy, 3), "nearest obj", k, "dist %.3f" % d[k])
            if d[k] < 0.05:
                return k, "events", info
    # Plan B: image disturbance of each object's pixel region
    if vid is not None and len(vid.get("front", [])) >= 3:
        frames = vid["front"]
        fin = frames[-1]
        # Check convention (rows=v, cols=u) with current front image contrast if available
        transpose = False
        if front_now is not None and front_now.shape[:2] == fin.shape[:2]:
            diff_now = float(np.abs(front_now.astype(np.float32) - fin.astype(np.float32)).mean())
            log("video last frame vs current front mean abs diff %.2f" % diff_now)
            transpose = pixel_convention_transposed(front_now, objs)
        scale_ok = fin.shape[0] == 256 and fin.shape[1] == 256
        pix_lists = []
        for o in objs:
            pl = o["pix"]
            if not scale_ok:
                sy, sx = fin.shape[0] / 256.0, fin.shape[1] / 256.0
                pl = [(int(u * sx), int(v * sy)) for u, v in pl]
            pix_lists.append(pl)
        dist = V.region_disturbance(frames, pix_lists, transpose=transpose)
        tl = V.region_tablelike(frames, pix_lists, transpose=transpose)
        log("disturbance:", dist)
        log("tablelike:", tl)
        info["disturbance"] = dist
        info["tablelike"] = tl
        if dist:
            nfr = float(len(frames))
            scores = [(tl[i]["cnt_table"] if tl else 0) + 0.3 * d["cnt"] + 0.0001 * d["total"]
                      for i, d in enumerate(dist)]
            order = np.argsort(scores)[::-1]
            k = int(order[0])
            if scores[k] > 0.5:
                k2 = int(order[1])
                log("disturbance target", k, "score %.2f vs runner-up %.2f" % (scores[k], scores[k2]))
                return k, "disturbance", info
    # Fallback: the object with highest saturation difference? choose nearest to robot TCP xy
    p = robot.pos()
    d = [float(np.linalg.norm(o["center"][:2] - p[:2])) for o in objs]
    k = int(np.argmin(d))
    log("FALLBACK target (nearest to TCP):", k)
    return k, "fallback", info


def pixel_convention_transposed(img, objs):
    """Decide whether pixel (u,v) maps to img[v,u] (False) or img[u,v] (True) by colour contrast."""
    try:
        im = img.astype(np.float32)
        Hh, Ww = im.shape[:2]

        def contrast(tr):
            tot = 0.0
            for o in objs:
                pix = o["pix"]
                if not pix:
                    continue
                us = np.array([p[0] for p in pix]); vs = np.array([p[1] for p in pix])
                rr, cc = (us, vs) if tr else (vs, us)
                rr = np.clip(rr, 0, Hh - 1); cc = np.clip(cc, 0, Ww - 1)
                inside = im[rr, cc].mean(0)
                # ring around bbox
                r0, r1, c0, c1 = max(0, rr.min() - 6), min(Hh - 1, rr.max() + 6), max(0, cc.min() - 6), min(Ww - 1, cc.max() + 6)
                ring = np.concatenate([im[r0, c0:c1 + 1], im[r1, c0:c1 + 1], im[r0:r1 + 1, c0], im[r0:r1 + 1, c1]])
                tot += float(np.abs(inside - ring.mean(0)).sum())
            return tot
        a, b = contrast(False), contrast(True)
        log("pixel convention contrast normal=%.1f transposed=%.1f" % (a, b))
        return b > 1.5 * a
    except Exception as e:
        log("convention check failed", e)
        return False


# ------------------------------------------------------------------ grasping
def finger_axis_yaw(robot):
    m = robot.rotm().as_matrix()
    y = m[:, 1]
    return math.atan2(y[1], y[0])


def choose_yaw_delta(robot, obj, objs):
    """Rotation about world z (rad) aligning finger axis with cube faces and avoiding neighbours."""
    yaw = obj.get("yaw")
    th = finger_axis_yaw(robot)
    base = 0.0 if yaw is None else wrap_half_pi(yaw - th)
    options = [base, base + math.pi / 2, base - math.pi / 2]
    c = obj["center"][:2]
    best, bscore = base, None
    for opt in options:
        ax = th + opt
        u = np.array([math.cos(ax), math.sin(ax)])
        risk = 0.0
        for o in objs:
            if o is obj:
                continue
            dv = o["center"][:2] - c
            r = float(np.linalg.norm(dv))
            if r > 0.12 or r < 0.02:
                continue
            along = abs(float(dv @ u))
            perp = abs(float(dv[0] * u[1] - dv[1] * u[0]))
            if along < 0.075 and perp < 0.04:
                risk += 1.0
            elif along < 0.09 and perp < 0.05:
                risk += 0.3
        score = risk * 10 + abs(opt)
        if bscore is None or score < bscore:
            best, bscore = opt, score
    return best


def go_hover(robot, xy, z):
    p = robot.pos()
    if p[2] < z - 0.01:
        robot.move_to([p[0], p[1], z], tol=0.01, vmax=0.02, label="rise")
    robot.move_to([xy[0], xy[1], z], tol=0.006, vmax=0.025, label="hover")


def grasp(robot, obj, objs, tz, attempt, use_wrist=True, wrist_radius=0.04):
    """Try to grasp obj. Returns dict ok, obj(updated)."""
    hover_z = obj["top"] + HOVER_DZ
    wrist_found = None
    fr = robot.finger_frac()
    if fr is None or fr < 0.9 or robot.grip_cmd != GRIP_OPEN:
        robot.set_gripper(GRIP_OPEN, n=6)
    go_hover(robot, obj["center"], hover_z)
    # refine with wrist camera
    if use_wrist and np.mean(robot.p2p_time[-50:] or [0]) < 1.5 and elapsed() < WALL_LIMIT * 0.6:
        try:
            robot.observe()
            w, dw, wobjs = P.detect_near(robot, "wrist", obj["center"], tz, stride=8, radius=wrist_radius,
                                         label="wrist")
            wrist_found = w is not None
            if w is not None:
                log("wrist refine: shift %.4f, new center %s yaw %s (front yaw %s)" % (
                    dw, np.round(w["center"], 4),
                    None if w["yaw"] is None else round(math.degrees(w["yaw"]), 1),
                    None if obj.get("yaw") is None else round(math.degrees(obj["yaw"]), 1)))
                if abs(w["top"] - obj["top"]) < 0.025:
                    obj = dict(obj)
                    obj["center"] = np.array([w["center"][0], w["center"][1], obj["center"][2]])
                    fy = obj.get("yaw")
                    if w["yaw"] is not None and w["npix"] >= 15:
                        if fy is None:
                            obj["yaw"] = w["yaw"]
                        elif abs(wrap_half_pi(w["yaw"] - fy)) < math.radians(15):
                            obj["yaw"] = wrap_half_pi(fy + 0.5 * wrap_half_pi(w["yaw"] - fy))
                go_hover(robot, obj["center"], hover_z)
            else:
                log("wrist refine: no object near expected (best dist %.3f)" % dw)
        except EpisodeOver:
            raise
        except Exception as e:
            log("wrist refine error", e, traceback.format_exc()[-500:])
    # yaw alignment
    goal_rot = None
    try:
        dyaw = choose_yaw_delta(robot, obj, objs)
        if attempt >= 3:
            dyaw = dyaw + math.radians(15)
        log("yaw delta %.1f deg (finger axis %.1f)" % (math.degrees(dyaw), math.degrees(finger_axis_yaw(robot))))
        if abs(dyaw) > math.radians(YAW_MIN_DEG) and robot.rot_ok:
            goal_rot = R.from_rotvec([0, 0, dyaw]) * robot.rotm()
            r = robot.move_to(robot.pos(), goal_rot=goal_rot, tol=0.01, vmax=0.01, max_calls=25, label="yaw")
            log("yaw align result", r, "finger axis now %.1f" % math.degrees(finger_axis_yaw(robot)))
            goal_rot = robot.rotm()  # hold this orientation
    except EpisodeOver:
        raise
    except Exception as e:
        log("yaw align error", e)
        goal_rot = None
    hold_rot = goal_rot if robot.rot_ok else None
    c = obj["center"]
    gz = max(tz + obj["h"] * 0.45, tz + 0.012)
    if attempt >= 3:
        gz = max(tz + 0.008, gz - 0.006)
    robot.move_to([c[0], c[1], obj["top"] + 0.03], goal_rot=hold_rot, tol=0.004, vmax=0.02, label="pre")
    r = robot.move_to([c[0], c[1], gz], goal_rot=hold_rot, tol=0.003, vmax=0.008, stall_ok=True,
                      max_calls=30, label="descend")
    log("descend", r, "tcp", np.round(robot.pos(), 4), "target z %.4f" % gz)
    f = robot.set_gripper(GRIP_CLOSE, n=10)
    fr = robot.finger_frac()
    log("closed: finger sum %.4f frac %s (f_open %s)" % (f, None if fr is None else round(fr, 3), robot.f_open))
    if not robot.fingers_informative() or fr is None:
        log("finger state uninformative: assume grasp ok")
        ok = True
    else:
        ok = 0.08 < fr < 0.93
    return {"ok": ok, "obj": obj, "fingers": f, "gz": gz, "wrist_found": wrist_found}


def lift(robot, gz, dz=LIFT_DZ):
    p = robot.pos()
    robot.move_to([p[0], p[1], gz + dz * 0.4], grip=GRIP_CLOSE, tol=0.008, vmax=0.01, label="lift1")
    p = robot.pos()
    robot.move_to([p[0], p[1], gz + dz], grip=GRIP_CLOSE, tol=0.008, vmax=0.02, label="lift2")
    f = robot.fingers()
    fr = robot.finger_frac()
    log("lifted to %s, finger sum %.4f frac %s, complete=%s" % (np.round(robot.pos(), 3), f, fr, robot.complete))
    if fr is None or not robot.fingers_informative():
        return True
    return fr > 0.08


def place(robot, gz):
    p = robot.pos()
    robot.move_to([p[0], p[1], gz + 0.03], grip=GRIP_CLOSE, tol=0.006, vmax=0.02, label="lower")
    robot.move_to([p[0], p[1], gz + 0.004], grip=GRIP_CLOSE, tol=0.003, vmax=0.006, stall_ok=True,
                  max_calls=15, label="lower2")
    robot.set_gripper(GRIP_OPEN, n=6)
    p = robot.pos()
    robot.move_to([p[0], p[1], gz + 0.12], grip=GRIP_OPEN, tol=0.01, vmax=0.02, label="retreat")


# ------------------------------------------------------------------ main
def main(ctx):
    log("controller", VERSION, "start")
    robot = Robot(ctx)
    try:
        run(robot)
    except EpisodeOver:
        log("episode over; complete=%s steps_used=%d" % (robot.complete, robot.steps_used))
    except Exception as e:
        log("FATAL", e, traceback.format_exc())
        # keep going: attempt nothing more risky; hold
    log("timing: step calls %d avg %.3fs; p2p calls %d avg %.3fs; elapsed %.1fs" % (
        robot.n_step_calls, np.mean(robot.step_time or [0]), len(robot.p2p_time),
        np.mean(robot.p2p_time or [0]), elapsed()))
    log("controller end; complete=%s ended=%s" % (robot.complete, robot.ended))


def run(robot):
    st = robot.status()
    log("STATUS:", short(st, 3000))
    save_json("status.json", st)
    res, j = robot.observe()
    log("OBSERVE JSON:", short(j, 3000))
    save_json("observe0.json", j)
    blocks = image_blocks(res)
    log("observe image blocks:", [(b["label"][:40], None if b["img"] is None else b["img"].shape, b["mode"])
                                  for b in blocks])
    instr = get_instruction(j) or get_instruction(st)
    log("INSTRUCTION:", instr)
    count = parse_count(instr)
    low = instr.lower()
    wants_place = any(w in low for w in ("put", "place", "down", "release", "drop", "back"))
    log("parsed count=%d wants_place=%s" % (count, wants_place))
    front_now = pick_rgb(res, j, "front")
    if front_now is not None:
        save_png("front0.png", front_now)
    wrist_now = pick_rgb(res, j, "wrist")
    if wrist_now is not None:
        save_png("wrist0.png", wrist_now)
    if robot.state is None:
        log("NO STATE PARSED; trying a zero step")
        robot.hold(1, GRIP_OPEN)
    if robot.state is None:
        log("STILL NO STATE: cannot run closed-loop control; giving up")
        return
    log("state:", {k: np.round(v, 4).tolist() for k, v in robot.state.items()})
    home = robot.pos().copy()

    # VIDEO
    vid = None
    try:
        hints = V.extra_paths_from_json([j, st])
        if hints:
            log("path hints in replies:", hints[:10])
        vid = V.find_conditioning_video(wait_s=15.0, hint_paths=hints)
    except Exception as e:
        log("video search error", e, traceback.format_exc()[-800:])
    if vid is None or len(vid.get("front", [])) < 3:
        rgb = [b["img"] for b in blocks if b["img"] is not None and b["img"].ndim == 3
               and "wrist" not in b["label"] and "depth" not in b["label"]]
        if len(rgb) >= 6:
            log("using observe image blocks as video frames:", len(rgb))
            vid = {"front": [a[:, :, :3] for a in rgb[0::2]] if "front" not in "".join(b["label"] for b in blocks) else
                   [b["img"][:, :, :3] for b in blocks if b["img"] is not None and "front" in b["label"]],
                   "states": []}
    if vid is not None and vid.get("front"):
        try:
            save_png("video_first.png", vid["front"][0])
            save_png("video_last.png", vid["front"][-1])
        except Exception:
            pass
    else:
        log("NO CONDITIONING VIDEO FOUND")

    # DETECT
    size = front_now.shape[1] if front_now is not None else 256
    tz, objs = None, []
    for trial in range(2):
        try:
            tz, objs = P.detect_objects(robot, "front", size=size, stride=4, label="front")
            break
        except EpisodeOver:
            raise
        except Exception as e:
            log("detect error", e, traceback.format_exc()[-1500:])
            robot.observe()
    if not objs:
        log("no objects at stride 4; retry stride 2 on lower 3/4")
        tz, objs = P.detect_objects(robot, "front", size=size, stride=2, roi=(0, size // 4, size - 1, size - 1),
                                    label="front2")
    if not objs:
        log("no objects detected from front; trying wrist")
        tz, objs = P.detect_objects(robot, "wrist", size=size, stride=4, label="wrist")
    if not objs:
        log("NO OBJECTS: giving up")
        return
    # prefer cube-like objects
    cubes = [o for o in objs if 0.015 <= o["h"] <= 0.09 and o["ext"].max() <= 0.12]
    if cubes:
        objs = cubes
    if len(objs) >= 3:
        mh = float(np.median([o["h"] for o in objs]))
        sim = [o for o in objs if abs(o["h"] - mh) <= 0.4 * mh and o["ext"].max() <= 2.5 * mh + 0.015]
        if len(sim) >= 2 and len(sim) < len(objs):
            log("dropping %d objects unlike the median cube (h=%.3f)" % (len(objs) - len(sim), mh))
            objs = sim
    log("candidate cubes:", [(np.round(o["center"], 3).tolist(), round(o["h"], 3)) for o in objs])
    try:
        k, method, info = choose_target(objs, vid, front_now, robot)
    except EpisodeOver:
        raise
    except Exception as e:
        log("choose_target error", e, traceback.format_exc()[-1500:])
        p = robot.pos()
        k = int(np.argmin([float(np.linalg.norm(o["center"][:2] - p[:2])) for o in objs]))
        method, info = "error-fallback", {}
    save_json("choice.json", {"k": k, "method": method, "info": info,
                              "objs": [{"center": o["center"].tolist(), "h": o["h"], "npix": o["npix"]} for o in objs]})
    target = objs[k]
    log("TARGET obj %d via %s: center %s h %.3f" % (k, method, np.round(target["center"], 4), target["h"]))
    log("phase DETECT done at %.1fs" % elapsed())

    cycles = count
    done_cycles = 0
    extra = 1
    total_fail = 0
    wrist_radius = 0.04
    while done_cycles < cycles + extra and total_fail < MAX_GRASP_TRIES + 1:
        g = None
        for attempt in range(1, MAX_GRASP_TRIES + 1):
            log("phase PICK cycle %d attempt %d at %.1fs, steps %d" % (done_cycles + 1, attempt, elapsed(),
                                                                       robot.steps_used))
            try:
                g = grasp(robot, target, objs, tz, attempt, wrist_radius=wrist_radius)
            except EpisodeOver:
                raise
            except Exception as e:
                log("grasp error", e, traceback.format_exc()[-1500:])
                g = {"ok": False, "fingers": -1.0, "wrist_found": False, "obj": target, "gz": None}
            if g["ok"]:
                break
            total_fail += 1
            log("grasp failed (fingers %.4f); reopen and retry" % g["fingers"])
            robot.set_gripper(GRIP_OPEN, n=6)
            p = robot.pos()
            robot.move_to([p[0], p[1], target["top"] + HOVER_DZ], grip=GRIP_OPEN, tol=0.01, label="up")
            if g.get("wrist_found") is False:
                # wrist could not see it: re-detect from the home pose with the front camera
                t2 = redetect_from_home(robot, home, target, size)
                if t2 is not None:
                    target, objs = t2
            wrist_radius = 0.07
            g = None
        if g is None or not g["ok"]:
            log("all grasp attempts failed")
            break
        target = g["obj"]
        held = lift(robot, g["gz"])
        if robot.complete:
            log("DONE after lift")
            return
        robot.hold(4, GRIP_CLOSE)
        if robot.complete:
            log("DONE after lift+hold")
            return
        if not held:
            log("object lost during lift")
            robot.set_gripper(GRIP_OPEN, n=4)
            t2 = redetect_from_home(robot, home, target, size, max_d=0.25)
            if t2 is not None:
                target, objs = t2
            total_fail += 1
            wrist_radius = 0.07
            continue
        done_cycles += 1
        if done_cycles >= cycles + extra and not wants_place:
            log("final cycle: keep holding")
            robot.hold(10, GRIP_CLOSE)
            return
        place(robot, g["gz"])
        if robot.complete:
            log("DONE after place")
            return
        robot.hold(3, GRIP_OPEN)
        if robot.complete:
            log("DONE after place+hold")
            return
        # cube is where we released it
        p = robot.pos()
        target = dict(target)
        target["center"] = np.array([p[0], p[1], target["center"][2]])
        wrist_radius = 0.05
    log("loop end: cycles %d fails %d complete %s" % (done_cycles, total_fail, robot.complete))
    robot.hold(5)


def redetect_from_home(robot, home, target, size, max_d=0.08):
    """Move the arm back to the start pose (clear view) and re-detect the target with the front camera."""
    try:
        p = robot.pos()
        robot.move_to([p[0], p[1], max(p[2], home[2])], tol=0.01, label="up-home")
        robot.move_to(home, tol=0.01, vmax=0.025, label="home")
        robot.observe()
        tz2, objs2 = P.detect_objects(robot, "front", size=size, stride=4, label="front-re")
        objs2 = [o for o in objs2 if 0.015 <= o["h"] <= 0.09] or objs2
        if objs2:
            d = [float(np.linalg.norm(o["center"][:2] - target["center"][:2])) for o in objs2]
            kk = int(np.argmin(d))
            if d[kk] < max_d:
                log("re-acquired target at %s (moved %.3f)" % (np.round(objs2[kk]["center"], 4), d[kk]))
                return objs2[kk], objs2
            log("target not re-acquired (nearest %.3f)" % d[kk])
    except EpisodeOver:
        raise
    except Exception as e:
        log("redetect error", e)
    return None
