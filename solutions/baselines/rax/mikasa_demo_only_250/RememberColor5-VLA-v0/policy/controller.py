"""RememberColor5: remember the cue cube's colour, wait, touch the same-coloured cube.

Observation-driven: colour blobs in the front camera give the phase (1 cube = cue,
0 = wait, >=4 = choose); target position comes from the fixed front calibration
(plane z = cube centre) cross-checked with mikasa_pixel_to_position; motion is a
P-controller on the measured TCP position from the proprioceptive state.
"""
import base64
import json
import math
import os
import sys
import time
import traceback
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perception import (decode_png, detect_cubes, front_score, pixel_to_plane)  # noqa: E402

OUT_DIR = "/workspace/output"
WALL_LIMIT_S = 3600.0
BASE_X_OFFSET = 0.615          # panda base in world for MIKASA tables (only if state is base-framed)
HOVER_Z = 0.085
TOUCH_Z = 0.015
XY_TOL = 0.012
GAIN = 1.3
MIN_BLOB_PX = 15


class EpisodeEnded(Exception):
    pass


class Log:
    def __init__(self):
        self.t0 = time.time()
        self.f = None
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            self.f = open(os.path.join(OUT_DIR, "controller_log.jsonl"), "a")
        except Exception:
            self.f = None

    def __call__(self, event, **kw):
        rec = {"t": round(time.time() - self.t0, 2), "event": event}
        rec.update(kw)
        try:
            line = json.dumps(rec, default=_jsonable)
        except Exception:
            line = json.dumps({"t": rec["t"], "event": event, "repr": repr(kw)[:2000]})
        print(line[:4000])
        if self.f:
            try:
                self.f.write(line + "\n"); self.f.flush()
            except Exception:
                pass


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return repr(o)


# ------------------------------------------------------------------ reply parsing
def parse_reply(reply):
    """-> (meta dict, list of (hint_text, image ndarray))."""
    meta = {}
    images = []
    content = reply.get("content", []) if isinstance(reply, dict) else []
    last_text = ""
    texts = []
    for blk in content:
        if not isinstance(blk, dict):
            continue
        typ = blk.get("type")
        if typ == "text":
            txt = blk.get("text", "")
            texts.append(txt)
            last_text = txt
            try:
                j = json.loads(txt)
                if isinstance(j, dict):
                    for k, v in j.items():
                        meta.setdefault(k, v)
                elif not meta:
                    meta = {"_list": j}
            except Exception:
                pass
        elif typ == "image":
            try:
                img = decode_png(base64.b64decode(blk.get("data", "")))
                hint = " ".join(str(blk.get(k, "")) for k in ("name", "label", "camera", "uri", "title"))
                hint = (hint + " " + (last_text if len(last_text) < 120 else "")).lower()
                images.append((hint, img))
            except Exception:
                pass
        elif typ == "resource":
            res = blk.get("resource", {})
            if isinstance(res, dict) and res.get("blob") and "png" in str(res.get("mimeType", "")):
                try:
                    images.append(((res.get("uri", "") + " " + (last_text if len(last_text) < 120 else "")).lower(),
                                   decode_png(base64.b64decode(res["blob"]))))
                except Exception:
                    pass
    if isinstance(reply, dict) and isinstance(reply.get("structuredContent"), dict):
        for k, v in reply["structuredContent"].items():
            meta.setdefault(k, v)
    meta["_texts"] = texts
    return meta, images


def walk(o, path=()):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, path + (str(k).lower(),))
    elif isinstance(o, list):
        if o and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in o):
            yield path, o
        else:
            for i, v in enumerate(o):
                yield from walk(v, path + (str(i),))
    else:
        yield path, o


def walk_dicts(o, path=()):
    if isinstance(o, dict):
        yield path, o
        for k, v in o.items():
            yield from walk_dicts(v, path + (str(k).lower(),))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from walk_dicts(v, path + (str(i),))


def find_front_image(images):
    rgb = [(h, im) for h, im in images if im.ndim == 3 and im.shape[2] in (3, 4) and im.dtype == np.uint8]
    if not rgb:
        return None
    scored = sorted(rgb, key=lambda x: -front_score(x[1]))
    if front_score(scored[0][1]) > 1.2:
        return scored[0][1][..., :3]
    for h, im in rgb:
        if "front" in h and "depth" not in h and "wrist" not in h:
            return im[..., :3]
    return scored[0][1][..., :3]


BAD_POS_WORDS = ("orient", "axis", "rot", "quat", "angle", "camera", "extrinsic", "intrinsic", "calib",
                 "target", "goal", "limit", "layout", "action", "velocity", "vel", "finger", "gripper",
                 "joint", "qpos", "point", "world_point", "selection", "depth", "k", "cam")


def extract_state(meta):
    """-> (pos np.array(3) or None, fingers list or None, source path)."""
    cands8, cands3, fing = [], [], None
    for path, v in walk(meta):
        if not isinstance(v, list):
            continue
        p = "/".join(path)
        if len(v) == 8 and "layout" not in p and "limit" not in p and "action" not in p:
            pri = 0 if any(w in p for w in ("state", "proprio", "robot", "obs")) else 1
            if pri == 0 or all(-0.01 <= float(x) <= 0.05 for x in v[6:8]):
                cands8.append((pri, p, v))
        if len(v) in (6, 7) and any(w in p for w in ("tcp", "pose", "eef", "end_effector")) and \
                "camera" not in p and "calib" not in p and "target" not in p and "action" not in p:
            cands3.append((p, v[:3]))
        if len(v) == 3:
            last = path[-1] if path else ""
            if any(w in p for w in ("pos", "xyz", "tcp", "ee", "eef", "end_effector", "translation")) and \
                    not any(w in last for w in BAD_POS_WORDS[:-3]) and "camera" not in p and "calib" not in p \
                    and "point" not in p and "target" not in p:
                cands3.append((p, v))
        if len(v) == 2 and ("finger" in p or "gripper" in p):
            fing = v
    for path, d in walk_dicts(meta):
        p = "/".join(path)
        if all(k in d for k in ("x", "y", "z")) and any(w in p for w in ("tcp", "ee", "pos", "end_effector", "state")):
            try:
                cands3.append((p + "/xyz", [float(d["x"]), float(d["y"]), float(d["z"])]))
            except Exception:
                pass
    cands8.sort(key=lambda c: c[0])
    for _, p, v in cands8:
        pos = np.array(v[:3], float)
        if np.all(np.isfinite(pos)) and abs(pos[0]) < 1.5 and abs(pos[1]) < 1.5 and -0.2 < pos[2] < 1.2:
            return pos, list(v[6:8]), p
    cands3.sort(key=lambda pv: (0 if ("tcp" in pv[0] or "ee" in pv[0] or "end_effector" in pv[0]) else 1, len(pv[0])))
    for p, v in cands3:
        pos = np.array(v, float)
        if np.all(np.isfinite(pos)) and abs(pos[0]) < 1.5 and abs(pos[1]) < 1.5 and -0.2 < pos[2] < 1.2:
            return pos, fing, p
    return None, fing, None


def find_key(meta, names):
    for path, v in walk(meta):
        if path and path[-1] in names:
            return v
    return None


def is_ended(meta):
    for path, v in walk(meta):
        if not path or v is not True:
            continue
        k = path[-1]
        parents = "/".join(path[:-1])
        if k in ("episode_ended", "task_complete"):
            return True, k
        if k in ("success", "terminated", "truncated", "done", "ended") and \
                any(w in parents for w in ("info", "episode", "env", "native", "task")):
            return True, "/".join(path)
    return False, None


def find_step_id(meta):
    for key in ("step_id", "observation_step_id", "step", "steps_taken", "elapsed_steps"):
        for path, v in walk(meta):
            if path and path[-1] == key and isinstance(v, int) and not isinstance(v, bool):
                return v
    return None


# demo initial TCP (world) range: x[-.089,-.043] y[-.023,.024] z[.278,.351]
INIT_LO = np.array([-0.089, -0.023, 0.278]) - 0.04
INIT_HI = np.array([-0.043, 0.024, 0.351]) + 0.04
INIT_MEAN = np.array([-0.066, 0.005, 0.315])


def initial_frame_offset(pos):
    """Offset that maps the reported EE position into the demo/front-camera world frame."""
    def ok(p):
        return bool(np.all(p >= INIT_LO) and np.all(p <= INIT_HI))
    if ok(pos):
        return np.zeros(3)
    base = np.array([-BASE_X_OFFSET, 0.0, 0.0])
    if ok(pos + base):
        return base
    return INIT_MEAN - pos


# ------------------------------------------------------------------ robot wrapper
class Robot:
    def __init__(self, ctx, log):
        self.ctx, self.log = ctx, log
        self.ended = False
        self.success = False
        self.nsteps = 0
        self.frame_offset = np.zeros(3)
        self.frame_checked = False
        self.est_pos = np.array([-0.066, 0.005, 0.315])   # open-loop fallback estimate
        self.state_source = None
        self.last_meta = {}
        self.prev_cmd = np.zeros(3)
        self.logged_raw = 0
        # logical gripper: +1 = open, -1 = close. open_val maps "open" to the wire value.
        self.open_val = 1.0       # replayed demos: wire +1 -> fingers 0.04 (open)
        self.active = False       # True once the choice phase started (commands execute)
        self.open_run = 0
        self.conv_fixed = False

    def _check_end(self, meta, where):
        e, k = is_ended(meta)
        if find_key(meta, ("task_complete",)) is True:
            self.success = True
        if e:
            self.ended = True
            self.log("episode_ended", where=where, key=k, success=self.success)
            raise EpisodeEnded()

    def observe(self):
        reply = self.ctx.call("mikasa_observe")
        meta, images = parse_reply(reply)
        if self.logged_raw < 2:
            self.logged_raw += 1
            raw = {k: v for k, v in meta.items() if k != "_texts"}
            self.log("raw_observe_meta", meta=json.dumps(raw, default=_jsonable)[:6000],
                     n_images=len(images), shapes=[(h[:60], list(im.shape), str(im.dtype)) for h, im in images])
        self.last_meta = meta
        self._check_end(meta, "observe")
        front = find_front_image(images)
        pos, fingers, src = extract_state(meta)
        if pos is not None:
            if not self.frame_checked:
                self.frame_checked = True
                self.frame_offset = initial_frame_offset(pos)
                self.log("state_frame", raw_pos=pos, offset=self.frame_offset, source=src)
            pos = pos + self.frame_offset
            self.est_pos = pos.copy()
            self.state_source = src
        self._check_gripper(fingers)
        return {"meta": meta, "front": front, "pos": pos, "fingers": fingers,
                "step_id": find_step_id(meta)}

    def _check_gripper(self, fingers):
        if self.conv_fixed or fingers is None or self.open_run < 4:
            return
        try:
            fm = float(np.mean([float(x) for x in fingers]))
        except Exception:
            return
        if fm < 0.008:
            self.open_val = -self.open_val
            self.conv_fixed = True
            self.log("gripper_convention_flipped", fingers=fingers, open_val=self.open_val)
        elif fm > 0.03:
            self.conv_fixed = True
            self.log("gripper_convention_confirmed", fingers=fingers, open_val=self.open_val)

    def step(self, row):
        row = [float(np.clip(x, -1, 1)) for x in row]
        if self.active:
            self.open_run = self.open_run + 1 if row[6] > 0 else 0
        row[6] = row[6] * self.open_val
        reply = self.ctx.call("mikasa_step", actions=[row])
        self.nsteps += 1
        meta, _ = parse_reply(reply)
        if self.nsteps <= 1:
            raw = {k: v for k, v in meta.items() if k != "_texts"}
            self.log("raw_step_meta", meta=json.dumps(raw, default=_jsonable)[:4000])
        # open-loop estimate (used only if no state): ~0.04 m per unit command per step, lagged
        cmd = np.array(row[:3])
        self.est_pos = self.est_pos + 0.022 * cmd + 0.018 * self.prev_cmd
        self.prev_cmd = cmd
        self.last_meta = meta
        self._check_end(meta, "step")
        return meta


# ------------------------------------------------------------------ task logic
def cubes_in(front):
    if front is None:
        return []
    return [c for c in detect_cubes(front) if c["n"] >= MIN_BLOB_PX]


def wait_and_choose(robot, log, grip_open):
    """Watch the cue, wait, return (cue_color, cue_rgb, cubes, obs) when the choice appears."""
    votes = Counter()
    rgbs = []
    many_seen = 0
    for it in range(80):
        obs = robot.observe()
        cubes = cubes_in(obs["front"])
        log("watch", it=it, n=len(cubes), colors=[c["color"] for c in cubes], step_id=obs["step_id"],
            pos=obs["pos"], fingers=obs["fingers"])
        if len(cubes) == 1:
            votes[cubes[0]["color"]] += 1
            rgbs.append(cubes[0]["rgb"])
        elif len(cubes) >= 5 or (len(cubes) >= 3 and votes):
            many_seen += 1
            if len(cubes) >= 5 or many_seen >= 3:
                cue = votes.most_common(1)[0][0] if votes else None
                cue_rgb = np.mean(rgbs, axis=0) if rgbs else None
                return cue, cue_rgb, cubes, obs
        robot.step([0, 0, 0, 0, 0, 0, grip_open])
    obs = robot.observe()
    return (votes.most_common(1)[0][0] if votes else None,
            np.mean(rgbs, axis=0) if rgbs else None, cubes_in(obs["front"]), obs)


def choose_target(cue, cue_rgb, cubes, log):
    if not cubes:
        return None
    same = [c for c in cubes if c["color"] == cue]
    if same:
        tgt = max(same, key=lambda c: c["n"])
        how = "color_name"
    elif cue_rgb is not None:
        tgt = min(cubes, key=lambda c: float(np.linalg.norm(np.array(c["rgb"]) - cue_rgb)))
        how = "nearest_rgb"
    else:
        tgt = cubes[0]
        how = "guess_no_cue"
    log("target_choice", cue=cue, how=how, color=tgt["color"], u=tgt["u"], v=tgt["v"], n=tgt["n"])
    return tgt


def tool_point(robot, obs, u, v, log):
    """World point from mikasa_pixel_to_position (or None)."""
    sid = obs.get("step_id")
    if sid is None:
        return None
    try:
        reply = robot.ctx.call("mikasa_pixel_to_position", observation_step_id=int(sid),
                               selections=[{"camera": "front", "u": float(u), "v": float(v)}],
                               depth_window_radius=1)
        meta, _ = parse_reply(reply)
        log("pixel_to_position_raw", meta=json.dumps({k: v for k, v in meta.items() if k != "_texts"},
                                                       default=_jsonable)[:2000])
        for path, val in walk(meta):
            p = "/".join(path)
            if isinstance(val, list) and len(val) == 3 and ("world" in p or "position" in p or "point" in p
                                                             or "xyz" in p) and "camera" not in p.split("/")[-1]:
                return np.array(val, float)
        for path, val in walk(meta):
            if isinstance(val, list) and len(val) == 3:
                return np.array(val, float)
    except Exception as e:  # noqa: BLE001
        log("pixel_to_position_error", err=str(e)[:500])
    return None


def locate(robot, obs, tgt, log):
    est = pixel_to_plane(tgt["u"], tgt["v"])
    tp = tool_point(robot, obs, tgt["u"], tgt["v"], log)
    use = est.copy()
    if tp is not None and np.all(np.isfinite(tp)):
        dxy = float(np.linalg.norm(tp[:2] - est[:2]))
        log("locate_crosscheck", plane=est, tool=tp, dxy=dxy)
        # trust own calibration unless the tool clearly disagrees while looking at a cube top/side
        if dxy > 0.035 and -0.01 < tp[2] < 0.07:
            use = np.array([tp[0], tp[1], 0.02])
            log("locate_use_tool", reason="calibration mismatch")
    use[0] = float(np.clip(use[0], -0.45, 0.35))
    use[1] = float(np.clip(use[1], -0.45, 0.45))
    log("target_world", xyz=use)
    return use


def current_pos(robot, obs):
    return obs["pos"] if obs["pos"] is not None else robot.est_pos


def move_to(robot, log, goal, grip, max_steps, tol=0.01, z_floor_until_xy=None, stall_steps=4):
    """P-control to goal. Returns (reached, obs)."""
    obs = robot.observe()
    hist = []
    for k in range(max_steps):
        pos = current_pos(robot, obs)
        g = np.array(goal, float)
        if z_floor_until_xy is not None:
            exy = float(np.linalg.norm(g[:2] - pos[:2]))
            if exy > z_floor_until_xy:
                g[2] = max(g[2], HOVER_Z)
        err = g - pos
        if float(np.linalg.norm(err)) < tol:
            return True, obs
        hist.append(pos.copy())
        if len(hist) > stall_steps and float(np.linalg.norm(hist[-1] - hist[-1 - stall_steps])) < 0.003:
            log("stall", pos=pos, goal=g)
            return False, obs
        cmd = np.clip(GAIN * err / 0.1, -1, 1)
        robot.step([cmd[0], cmd[1], cmd[2], 0, 0, 0, grip])
        obs = robot.observe()
        if k % 3 == 0:
            log("move", k=k, pos=pos, goal=g, fingers=obs["fingers"])
    return False, obs


def hold(robot, n, grip, log, tag):
    obs = None
    for _ in range(n):
        robot.step([0, 0, 0, 0, 0, 0, grip])
    obs = robot.observe()
    log(tag, pos=obs["pos"], fingers=obs["fingers"])
    return obs


def run(ctx, log):
    try:
        st = ctx.call("mikasa_status")
        meta, _ = parse_reply(st)
        log("mikasa_status", meta=json.dumps({k: v for k, v in meta.items() if k != "_texts"},
                                             default=_jsonable)[:4000])
    except Exception as e:  # noqa: BLE001
        log("mikasa_status_error", err=str(e)[:500])
    robot = Robot(ctx, log)
    grip_open = 1.0     # logical open (Robot maps to wire value)
    t_start = time.time()

    cue, cue_rgb, cubes, obs = wait_and_choose(robot, log, grip_open)
    robot.active = True
    grip_close = -grip_open

    tgt = choose_target(cue, cue_rgb, cubes, log)
    if tgt is None:
        log("no_cubes_detected")
        # still try something: wait a bit more and re-detect
        obs = hold(robot, 3, grip_open, log, "redetect_wait")
        cubes = cubes_in(obs["front"])
        tgt = choose_target(cue, cue_rgb, cubes, log)
        if tgt is None:
            return
    target = locate(robot, obs, tgt, log)
    tgt_color = tgt["color"]

    attempts = [
        # (xy offset, logical gripper during descent, close-at-bottom)
        (np.zeros(2), grip_open, True),            # expert-like: straddle with open fingers, then close
        (np.zeros(2), grip_close, False),          # closed fingers press on the top face
        (np.array([0.015, 0.0]), grip_open, True),
        (np.array([-0.015, 0.0]), grip_open, True),
        (np.array([0.0, 0.015]), grip_close, False),
        (np.array([0.0, -0.015]), grip_close, False),
    ]
    for ai, (off, grip, close_bottom) in enumerate(attempts):
        if time.time() - t_start > WALL_LIMIT_S:
            break
        goal_xy = target[:2] + off
        log("attempt", i=ai, goal_xy=goal_xy, grip=grip, steps=robot.nsteps)
        if grip < 0:
            hold(robot, 3, grip, log, "pre_close")
        # 1) travel at hover height (descending while far), 2) descend
        move_to(robot, log, [goal_xy[0], goal_xy[1], HOVER_Z], grip, 30, tol=0.012)
        move_to(robot, log, [goal_xy[0], goal_xy[1], TOUCH_Z], grip, 14, tol=0.006,
                z_floor_until_xy=0.02)
        obs = hold(robot, 2, grip, log, "bottom")
        if close_bottom:
            obs = hold(robot, 4, grip_close, log, "close_at_bottom")
        # nudge sideways a little at the bottom to make contact
        g2 = grip_close if close_bottom else grip
        for d in ([0.1, 0], [-0.2, 0], [0.1, 0.1], [0, -0.2]):
            robot.step([d[0], d[1], -0.05, 0, 0, 0, g2])
        # lift back to hover before the next attempt
        pos = current_pos(robot, robot.observe())
        move_to(robot, log, [pos[0], pos[1], HOVER_Z + 0.03], grip_open, 10, tol=0.015)
    log("attempts_exhausted", steps=robot.nsteps)


def main(ctx):
    log = Log()
    log("start", version="v1")
    try:
        run(ctx, log)
    except EpisodeEnded:
        log("done_episode_ended")
    except Exception as e:  # noqa: BLE001
        log("controller_exception", err=str(e)[:1000], tb=traceback.format_exc()[-3000:])
        # if the episode is over, stop; otherwise fall through quietly
    log("exit")
